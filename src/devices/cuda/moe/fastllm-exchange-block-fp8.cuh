#pragma once

#include "devices/cuda/fastllm-prefill-workspace.h"

namespace fastllm::exchange_fp8 {

// Weights stay in canonical E4M3 layout in the cache and on the host. Only
// the current wave of experts needs half weights for the two batched GEMMs.
struct Pair {
    const uint8_t *gate, *down;
    const float *gateScale, *downScale;
};

struct Wave {
    int first, count, rows, offset;
};

// Apply the exponent bias correction before narrowing to half. Each
// contiguous vector lies entirely within one scale block.
static __global__ void unpack(const Pair *pairs, half *weights, int hidden, int inter) {
    int e = blockIdx.y;
    size_t matrix = size_t(hidden) * inter;
    size_t p = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (p >= 3 * matrix) return;
    bool down = p >= 2 * matrix;
    int width = down ? inter : hidden;
    size_t at = down ? p - 2 * matrix : p;
    Pair w = pairs[e];
    auto *codes = down ? w.down : w.gate;
    auto *scales = down ? w.downScale : w.gateScale;
    float scale = scales[(at / width / 128) * (width / 128) + (at % width) / 128] * 256.f;
    uint2 src = *reinterpret_cast<const uint2 *>(codes + at);
    uint4 dst;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        unsigned code = reinterpret_cast<const uint8_t *>(&src)[c];
        half val = __ushort_as_half(((code & 128) << 8) | ((code & 127) << 7));
        reinterpret_cast<half *>(&dst)[c] = __float2half(__half2float(val) * scale);
    }
    size_t off = down ? (2 * gridDim.y + e) * matrix : e * 2 * matrix;
    *reinterpret_cast<uint4 *>(weights + off + at) = dst;
}

// A single lookup per route covers the gather and the final reduction.
// Negative entries belong to the CPU or another EP rank.
template<class T, bool gather>
__global__ void routeRows(const int *lookup, const float *scores, const T *input,
                          half *rows, T *output, int top, int h) {
    int token = blockIdx.x;
    int c = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (c >= h) return;
    float acc[4]{};
    uint2 v;
    if constexpr (gather) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<half *>(&v)[j] = __float2half(float(input[size_t(token) * h + c + j]));
    }
    for (int r = token * top; r < (token + 1) * top; ++r) {
        int pos = lookup[r];
        if (pos < 0) continue;
        auto *ptr = reinterpret_cast<uint2 *>(rows + size_t(pos) * h + c);
        if constexpr (gather) {
            *ptr = v;
        } else {
            v = *ptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += scores[r] * __half2float(reinterpret_cast<half *>(&v)[j]);
        }
    }
    if constexpr (!gather) {
#pragma unroll
        for (int j = 0; j < 4; ++j) output[size_t(token) * h + c + j] = T(acc[j]);
    }
}

static __global__ void activate(const half *gate, half *mid, int i, int count) {
    int pos = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (pos >= count) return;
    const half *src = gate + size_t(pos / i) * i + pos;
    uint2 out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float x = __half2float(src[j]);
        reinterpret_cast<half *>(&out)[j] = __float2half((x / (1.f + __expf(-x))) * __half2float(src[i + j]));
    }
    *reinterpret_cast<uint2 *>(mid + pos) = out;
}

struct Expert {
    const Data *gate, *down;
    const std::vector<int> *routes;
};

template<class Copy>
bool run(const Data &input, const Data &scores, Data &output, std::vector<Expert> &order, int resident,
         cudaStream_t transfer, cudaEvent_t *ready, cudaEvent_t *consumed, Copy copy) {
    if (order.empty() || unsigned(resident) > order.size()) return false;
    const int h = input.dims[1], i = order.front().down->dims[1], tokens = input.dims[0], top = scores.dims[1];
    const int experts = int(order.size()), cold = experts - resident;
    if (h <= 0 || i <= 0 || h % 128 || i % 128 || top <= 0 || int64_t(tokens) * top > INT_MAX ||
        (input.dataType != FLOAT16 && input.dataType != FLOAT32)) return false;
    const size_t matrix = size_t(h) * i, stride = 3 * matrix;
    const int device = FastllmCudaGetDevice();
    auto byRows = [](const Expert &a, const Expert &b) { return a.routes->size() > b.routes->size(); };
    std::sort(order.begin(), order.begin() + resident, byRows);
    std::sort(order.begin() + resident, order.end(), byRows);
    // Pad only within a wave. Group similarly sized experts, without mixing
    // resident weights with weights that need a transfer.
    // Bound both compact upload slots and the half expansion. If the prefill
    // arena cannot lend this much, reduce the wave before declining the path.
    constexpr size_t targetBytes = 24u << 20;
    int batch = std::min<size_t>(experts, std::max<size_t>(1, targetBytes / stride));
    const int routes = tokens * top;
    const size_t tableBytes = ((sizeof(Pair) * experts + sizeof(int) * routes + 255) / 256) * 256;
    std::vector<Wave> waves;
    auto release = [](void *p) { TryFreeCudaWorkspace(p); };
    std::unique_ptr<void, decltype(release)> lease(nullptr, release);
    size_t padded, maxRows;
    for (;;) {
        waves.clear();
        padded = maxRows = 0;
        for (int first = 0; first < experts;) {
            int count = std::min(batch, (first < resident ? resident : experts) - first);
            int rows = int(order[first].routes->size());
            if (padded + size_t(count) * rows > INT_MAX) return false;
            waves.push_back({first, count, rows, int(padded)});
            padded += count * rows;
            maxRows = std::max(maxRows, size_t(count) * rows);
            first += count;
        }
        if (maxRows * i > INT_MAX - 1023) return false;
        size_t bytes = tableBytes + (padded * h + maxRows * 3 * i + batch * stride) * sizeof(half)
                       + std::min(cold, 2 * batch) * stride;
        void *p = TryAllocatePrefillTemporary(device, bytes);
        const auto &arena = CurrentPrefillWorkspace();
        if (!p && arena && arena->Device() == device) p = AllocateCudaWorkspace(arena, bytes, false);
        if (p) { lease.reset(p); break; }
        if (batch == 1) return false;
        batch /= 2;
    }
    auto *pairs = static_cast<Pair *>(lease.get());
    auto *lookup = reinterpret_cast<int *>(pairs + experts);
    auto *rows = reinterpret_cast<half *>(static_cast<uint8_t *>(lease.get()) + tableBytes);
    half *gu = rows + padded * h, *mid = gu + maxRows * 2 * i, *weights = mid + maxRows * i;
    auto *stage = reinterpret_cast<uint8_t *>(weights + batch * stride);
    auto stagedPair = [&](int e) { return stage + ((e - resident) % (2 * batch)) * stride; };
    std::vector<int> map(routes, -1);
    std::vector<Pair> bindings(experts);
    for (auto wave : waves) for (int j = 0; j < wave.count; ++j) {
        int e = wave.first + j;
        const Expert &x = order[e];
        int pos = wave.offset + j * wave.rows;
        for (int r : *x.routes) map[r] = pos++;
        auto *buf = e < resident ? nullptr : stagedPair(e);
        bindings[e] = {buf ? buf : static_cast<const uint8_t *>(x.gate->cudaData),
                       buf ? buf + 2 * matrix : static_cast<const uint8_t *>(x.down->cudaData),
                       static_cast<const float *>(x.gate->extraCudaData[0]),
                       static_cast<const float *>(x.down->extraCudaData[0])};
    }
    auto stream = cudaStreamPerThread;
    auto handle = getFastllmCublasHandle();
    auto check = [](cudaError_t err) {
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    auto enqueue = [&](int first, int slot) {
        for (int e = first; e < std::min(experts, first + batch); ++e) {
            check(copy(stagedPair(e), order[e].gate->cpuData, 2 * matrix, transfer));
            check(copy(stagedPair(e) + 2 * matrix, order[e].down->cpuData, matrix, transfer));
        }
        check(cudaEventRecord(ready[slot], transfer));
    };
    auto process = [&](auto gather) {
        auto launch = [&](auto *src) {
            using T = std::remove_pointer_t<decltype(src)>;
            routeRows<T, decltype(gather)::value><<<dim3(tokens, (h + 1023) / 1024), 256, 0, stream>>>(
                lookup, static_cast<const float *>(scores.cudaData), src, rows, static_cast<T *>(output.cudaData), top, h);
        };
        if (input.dataType == FLOAT32) launch(static_cast<float *>(input.cudaData));
        else launch(static_cast<half *>(input.cudaData));
    };
    try {
        check(cudaMemcpyAsync(pairs, bindings.data(), sizeof(Pair) * experts, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(lookup, map.data(), sizeof(int) * routes, cudaMemcpyHostToDevice, stream));
        if (cold) {
            // The transfer stream must also wait for earlier users of the lease.
            check(cudaEventRecord(consumed[0], stream));
            check(cudaStreamWaitEvent(transfer, consumed[0], 0));
            enqueue(resident, 0);
            if (cold > batch) enqueue(resident + batch, 1);
        }
        check(cudaMemsetAsync(rows, 0, padded * h * sizeof(half), stream));
        process(std::true_type{});
        for (auto wave : waves) {
            int slot = wave.first < resident ? -1 : (wave.first - resident) / batch % 2;
            if (slot >= 0) check(cudaStreamWaitEvent(stream, ready[slot], 0));
            unpack<<<dim3((stride + 2047) / 2048, wave.count), 256, 0, stream>>>(pairs + wave.first, weights, h, i);
            // The slot can be refilled as soon as unpack finishes. Both GEMMs
            // read only the half weights on the compute stream.
            if (slot >= 0 && wave.first + 2 * batch < experts) {
                check(cudaEventRecord(consumed[slot], stream));
                check(cudaStreamWaitEvent(transfer, consumed[slot], 0));
                enqueue(wave.first + 2 * batch, slot);
            }
            auto project = [&](half *w, half *a, half *b, int n, int k) {
                const float alpha = 1.f, beta = 0.f;
                auto status = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, wave.rows, k,
                    &alpha, w, CUDA_R_16F, k, int64_t(n) * k, a, CUDA_R_16F, k, int64_t(wave.rows) * k,
                    &beta, b, CUDA_R_16F, n, int64_t(wave.rows) * n, wave.count, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("Exchange FP8 grouped projection failed");
            };
            auto *group = rows + size_t(wave.offset) * h;
            project(weights, group, gu, 2 * i, h);
            int count = wave.count * wave.rows * i;
            activate<<<(count + 1023) / 1024, 256, 0, stream>>>(gu, mid, i, count);
            project(weights + 2 * matrix * wave.count, mid, group, h, i);
        }
        process(std::false_type{});
        check(cudaStreamSynchronize(stream));
    } catch (...) {
        cudaStreamSynchronize(transfer);
        cudaStreamSynchronize(stream);
        throw;
    }
    return true;
}
} // namespace fastllm::exchange_fp8
