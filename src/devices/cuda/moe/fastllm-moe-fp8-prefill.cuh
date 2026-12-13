#pragma once

// CUDA side of FastllmCudaMoePrefillCache. Keep the canonical expert cache
// intact. A miss has interleaved gate/up rows with one scale per 128 bytes,
// whereas a hit supplies planar rows and a separate block-scale array.
namespace fastllm_prefill {
constexpr int fp8Batch = 8;
struct Fp8BatchWeights {
    const uint8_t *gate[fp8Batch], *down[fp8Batch];
    const float *gateScales[fp8Batch], *downScales[fp8Batch];
};

// Each CTA either expands a contiguous weight tile or gathers tokens for
// this expert. The GEMMs consume both buffers on the same stream.
__global__ void PrepareFp8Batch(Fp8BatchWeights w, half *gate, half *down, int hidden, int inter,
        const float4 *x, const int *indices, half2 *activations, int stride) {
    const int e = blockIdx.y, part = hidden * inter;
    const int weightBlocks = gate ? 3 * part / 512 : 0;
    if (blockIdx.x >= weightBlocks) {
        const int i = e * (stride * (hidden / 4)) + (blockIdx.x - weightBlocks) * 128 + threadIdx.x;
        const int src = indices[i / (hidden / 4)];
        const float4 v = src < 0 ? make_float4(0.f, 0.f, 0.f, 0.f)
                                 : x[src * (hidden / 4) + i % (hidden / 4)];
        activations[2 * i] = __floats2half2_rn(v.x, v.y);
        activations[2 * i + 1] = __floats2half2_rn(v.z, v.w);
        return;
    }
    const int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const bool first = tile < 2 * part / 128;
    const int block = tile - (first ? 0 : 2 * part / 128);
    const auto *data = first ? w.gate[e] : w.down[e];
    const float *scales = first ? w.gateScales[e] : w.downScales[e];
    const int pitch = (first ? hidden : inter) / 128;
    const int row = block / pitch;
    const int srcRow = first && scales ? (row / 2 + (row & 1) * inter) : row;
    const int src = srcRow * pitch + block % pitch;
    const uint8_t *p = data + src * (scales ? 128 : 132);
    const float scale = scales ? scales[(srcRow / 128) * pitch + block % pitch]
                               : *reinterpret_cast<const float *>(p + 128);
    const uint32_t packed = reinterpret_cast<const uint32_t *>(p)[lane];
    // E4M3's exponent bias differs from FP16's by eight. Defer the
    // compensating factor to GEMM's FP32 epilogue, as in the linear kernel.
    uint2 converted{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned v = (packed >> (i * 8)) & 255;
        const float x = __half2float(__ushort_as_half(((v & 128) << 8) | ((v & 127) << 7)));
        (i < 2 ? converted.x : converted.y) |= unsigned(__half_as_ushort(__float2half(x * scale))) << (16 * (i & 1));
    }
    auto *dst = first ? gate + e * (2 * part) : down + e * part;
    reinterpret_cast<uint2 *>(dst)[block * 32 + lane] = converted;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// Each byte has already been replicated to a 16-bit lane. Convert E4M3
// to half at 1/256 scale, exactly as in PrepareFp8Batch.
__device__ __forceinline__ unsigned DequantFp8Pair(unsigned p, float scale) {
    const unsigned bits = ((p & 0x00800080u) << 8) | ((p & 0x007f007fu) << 7);
    const float2 f = __half22float2(*reinterpret_cast<const half2 *>(&bits));
    const half2 v = __floats2half2_rn(f.x * scale, f.y * scale);
    return *reinterpret_cast<const unsigned *>(&v);
}

// A warp owns 16 output channels and 8 * Tiles tokens. For the first
// projection the two halves of A are gate and up, so each lane can finish
// SwiGLU without a global intermediate. Four contiguous K values per lane
// give the same permutation to A and B in the two MMA instructions.
template<bool Gate, int Tiles>
__global__ void Fp8BatchMma(Fp8BatchWeights w, const half *x, half *dst, int n, int k, int stride) {
#if __CUDA_ARCH__ >= 750
    const int lane = threadIdx.x % 32, e = blockIdx.y;
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * (Gate ? 8 : 16) + lane / 4;
    const int tok = blockIdx.z * Tiles * 8;
    const float *sc = Gate ? w.gateScales[e] : w.downScales[e];
    const uint8_t *p = Gate ? w.gate[e] : w.down[e];
    const int pitch = k / 128;
    const int aRow = Gate && !sc ? 2 * row : row;
    const int bRow = Gate ? (sc ? row + n : 2 * row + 1) : row + 8;
    const int line = sc ? k : k + pitch * 4;
    const uint8_t *a = p + aRow * line, *b = p + bRow * line;
    float d[Tiles][4] = {};
    for (int off = 0; off < k; off += 128) {
        const int idx = sc ? off : off + off / 32;
        const float aScale = sc ? sc[aRow / 128 * pitch + off / 128]
                                : *reinterpret_cast<const float *>(a + idx + 128);
        const float bScale = sc ? sc[bRow / 128 * pitch + off / 128]
                                : *reinterpret_cast<const float *>(b + idx + 128);
#pragma unroll
        for (int base = 0; base < 128; base += 16) {
            const int col = base + (lane % 4) * 4;
            const unsigned qa = *reinterpret_cast<const unsigned *>(a + idx + col);
            const unsigned qb = *reinterpret_cast<const unsigned *>(b + idx + col);
            const unsigned al = DequantFp8Pair(__byte_perm(qa, qa, 0x5140), aScale);
            const unsigned ah = DequantFp8Pair(__byte_perm(qa, qa, 0x7362), aScale);
            const unsigned bl = DequantFp8Pair(__byte_perm(qb, qb, 0x5140), bScale);
            const unsigned bh = DequantFp8Pair(__byte_perm(qb, qb, 0x7362), bScale);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int at = tok + t * 8 + lane / 4;
                const uint2 v = (Tiles == 1 || at < stride)
                    ? *reinterpret_cast<const uint2 *>(x + (e * stride + at) * k + off + col)
                    : make_uint2(0, 0);
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                             : "r"(al), "r"(bl), "r"(v.x));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                             : "r"(ah), "r"(bh), "r"(v.y));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        const int at = tok + t * 8 + (lane % 4) * 2;
        if (at >= stride) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const half lo = __float2half(d[t][j] * 256.f), hi = __float2half(d[t][j + 2] * 256.f);
            half *out = dst + (e * stride + at + j) * n + row;
            if (Gate) {
                const float v = __half2float(lo);
                *out = __float2half((v / (1.f + expf(-v))) * __half2float(hi));
            } else {
                out[0] = lo;
                out[8] = hi;
            }
        }
    }
#endif
}

template<int Tiles>
static void RunFp8BatchMma(Fp8BatchWeights w, const half *x, half *act, half *out,
                           int hidden, int inter, int stride, int count, cudaStream_t stream) {
    const int blocks = (stride + Tiles * 8 - 1) / (Tiles * 8);
    Fp8BatchMma<true, Tiles><<<dim3(inter / 32, count, blocks), 128, 0, stream>>>(w, x, act, inter, hidden, stride);
    Fp8BatchMma<false, Tiles><<<dim3(hidden / 64, count, blocks), 128, 0, stream>>>(w, act, out, hidden, inter, stride);
}
#endif

__global__ void Fp8BatchSwiGLU(const half2 *in, half *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float2 v = __half22float2(in[i]);
        out[i] = __float2half((v.x / (1.f + expf(-v.x))) * v.y);
    }
}

struct Fp8Route { int row; float score; };

__global__ void ReduceFp8Batch(const half *parts, const Fp8Route *map, float *out, int topk, int hidden) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0;
    for (int r = 0; r < topk; ++r) {
        const Fp8Route item = map[blockIdx.y * topk + r];
        if (item.row < 0) break;
        sum += item.score * __half2float(parts[item.row * hidden + col]);
    }
    out[blockIdx.y * hidden + col] = sum;
}
} // namespace fastllm_prefill

bool FastllmCudaMoePrefillCache::TryFp8Batch(const fastllm::Data &input, fastllm::Data &output,
        int topk, const std::vector<std::vector<std::pair<int, float>>> &tasks,
        const std::unordered_set<int> &selected) {
#if CUDART_VERSION >= 11000 && !defined(CUDA_NO_TENSOR_CORE) && !defined(USE_ROCM)
    using namespace fastllm_prefill;
    auto &s = *state;
    if (!s.group || !s.cache || !s.source || tasks.size() > s.weights.size() / 2 ||
        !input.cudaData || !output.cudaData) return false;
    const auto &layout = s.group->LayerLayout(s.table);
    if (layout.weightType != fastllm::FP8_E4M3 || s.resident.nativeWeights ||
        input.dataType != fastllm::FLOAT32 || output.dataType != fastllm::FLOAT32 ||
        input.dims.size() != 2 || input.dims != output.dims || input.dims[0] < 32 ||
        reinterpret_cast<uintptr_t>(input.cudaData) % alignof(float4) ||
        input.dims[0] > 65535 || input.dims[1] != layout.hidden || topk < 1 ||
        layout.gateBlockK != 128 || layout.gateBlockM != 128 ||
        layout.downBlockK != 128 || layout.downBlockM != 128 ||
        layout.hidden % 128 || layout.inter % 128 || FastllmCudaRuntimeArch() < 70 ||
        FastllmCudaGraphIsCapturingFast()) return false;
    const int rows = input.dims[0], hidden = layout.hidden, inter = layout.inter;
    std::vector<int> order;
    for (int e = 1; e < int(tasks.size()); ++e) {
        if (tasks[e].empty() || !selected.count(e)) continue;
        for (int i : {e * 2, e * 2 + 1}) {
            if (!s.source[i] || s.source[i]->dataType != fastllm::FP8_E4M3_BLOCK_128) return false;
        }
        order.push_back(e);
    }
    if (order.size() < 2 || size_t(rows) * topk > (1u << 21) ||
        size_t(hidden) * inter > (1u << 26)) return false;
    // Sort by M to bound padding. Cap each group's total tile count, even
    // when a long prompt routes almost every token to one expert.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return tasks[a].size() > tasks[b].size(); });
    struct Group { int first, count, stride, base; };
    std::vector<Group> groups;
    int total = 0, peak = 0;
    std::vector<int> starts(tasks.size());
    for (int i = 0; i < int(order.size()); ) {
        const int stride = (int(tasks[order[i]].size()) + 7) & ~7;
        if (stride > 65535) return false;
        int n = 1;
        while (n < fp8Batch && i + n < int(order.size()) && (n + 1) * stride <= 4096 &&
               (stride == 8 || tasks[order[i + n]].size() * 2 >= size_t(stride))) ++n;
        groups.push_back({i, n, stride, total});
        for (int j = 0; j < n; ++j) starts[order[i + j]] = total + stride * j;
        peak = std::max(peak, stride * n);
        total += stride * n;
        i += n;
    }
    const size_t weights = size_t(fp8Batch) * hidden * inter;
    const size_t bytes = sizeof(half) * (3 * weights + size_t(peak) * (hidden + 3 * inter) +
                                         size_t(total) * hidden) +
                         sizeof(int) * total + sizeof(Fp8Route) * rows * topk;
    constexpr size_t workspaceLimit = size_t(512) << 20;
    if (bytes > workspaceLimit) return false;
    auto handle = getFastllmCublasFp32ReductionHandle();
    if (!handle) return false;
    void *memory = nullptr;
    // Reserve a normal partition even for a sparse first layer. Otherwise
    // successively larger route lists leave several large pool blocks idle.
    const size_t nominal = size_t(rows) * topk / std::max(s.resident.ownerCount, 1);
    const size_t unit = 64ULL << 20;
    const size_t hint = sizeof(half) * (3 * weights + nominal * hidden +
        size_t(std::min(rows, 4096)) * (hidden + 3 * inter));
    const size_t reserve = std::max(bytes, std::min(hint, workspaceLimit));
    if (FastllmCudaTryMalloc(&memory, (reserve + unit - 1) / unit * unit) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    std::unique_ptr<void, decltype(&FastllmCudaFree)> scratch(memory, FastllmCudaFree);
    auto *gate = static_cast<half *>(memory), *down = gate + 2 * weights;
    auto *x = down + weights, *mid = x + peak * hidden, *act = mid + peak * 2 * inter;
    auto *parts = act + peak * inter;
    auto *indices = reinterpret_cast<int *>(parts + total * hidden);
    auto *map = reinterpret_cast<Fp8Route *>(indices + total);
    std::vector<int> tokens(total, -1), used(rows);
    std::vector<Fp8Route> reduction(size_t(rows) * topk, {-1, 0.f});
    // Preserve the serial expert order in each FP32 sum, independent of grouping.
    for (int e = 1; e < int(tasks.size()); ++e) {
        if (!selected.count(e)) continue;
        int pos = starts[e];
        for (const auto &task : tasks[e]) {
            if (task.first < 0 || task.first >= rows || used[task.first] >= topk) return false;
            tokens[pos] = task.first;
            reduction[task.first * topk + used[task.first]++] = {pos++, task.second};
        }
    }
    auto stream = cudaStreamPerThread;
    checkCudaErrors("FP8 token map", cudaMemcpyAsync(indices, tokens.data(), sizeof(int) * total, cudaMemcpyHostToDevice, stream));
    checkCudaErrors("FP8 reduction map", cudaMemcpyAsync(map, reduction.data(), sizeof(Fp8Route) * reduction.size(), cudaMemcpyHostToDevice, stream));
    auto gemm = [&](const half *w, const half *a, half *y, int n, int k, const Group &g) {
        const float alpha = 256.f, beta = 0.f;
        const auto status = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n, g.stride, k, &alpha, w, CUDA_R_16F, k, k * n, a, CUDA_R_16F, k, g.stride * k,
            &beta, y, CUDA_R_16F, n, g.stride * n, g.count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        fastllm::AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "FP8 prefill grouped GEMM failed.");
    };
    // The copy stream only handles missing records. Keep two batches in flight
    // and release borrowed host weights after their last compute event.
    std::unique_ptr<void, decltype(&FastllmCudaStreamDestroy)> copy(FastllmCudaStreamCreate(true), FastllmCudaStreamDestroy);
    struct Pending {
        Fp8BatchWeights w{};
        std::vector<int> misses;
        std::unique_ptr<void, decltype(&FastllmCudaEventDestroy)> ready{FastllmCudaEventCreate(), FastllmCudaEventDestroy};
        std::unique_ptr<void, decltype(&FastllmCudaEventDestroy)> done{FastllmCudaEventCreate(), FastllmCudaEventDestroy};
    } pending[2];
    auto retire = [&](Pending &p) {
        if (p.misses.empty()) return;
        FastllmCudaEventSynchronize(p.done.get());
        for (int e : p.misses) { Release(2 * e); Release(2 * e + 1); }
        p.misses.clear();
    };
    auto stage = [&](int i) {
        const Group &g = groups[i];
        auto &p = pending[i % 2];
        retire(p);
        p.w = {};
        for (int j = 0; j < g.count; ++j) {
            const int e = order[g.first + j];
            const int at = 2 * (e - 1);
            if (s.resident.weights[at]) {
                p.w.gate[j] = static_cast<const uint8_t *>(s.resident.weights[at]);
                p.w.down[j] = static_cast<const uint8_t *>(s.resident.weights[at + 1]);
                const auto *scales = p.w.gate[j] + layout.scalesOffset;
                p.w.gateScales[j] = reinterpret_cast<const float *>(scales);
                p.w.downScales[j] = reinterpret_cast<const float *>(scales + layout.gateScaleBytes);
            } else {
                Upload(2 * e, copy.get());
                Upload(2 * e + 1, copy.get());
                p.misses.push_back(e);
                p.w.gate[j] = static_cast<const uint8_t *>(s.weights[2 * e]->cudaData);
                p.w.down[j] = static_cast<const uint8_t *>(s.weights[2 * e + 1]->cudaData);
            }
        }
        if (!p.misses.empty())
            checkCudaErrors("FP8 batch upload", cudaEventRecord(static_cast<cudaEvent_t>(p.ready.get()),
                                                                static_cast<cudaStream_t>(copy.get())));
    };
    // PTX generated for an older SM may run on Turing via JIT but
    // cannot contain the m16n8k8 instruction.
    cudaFuncAttributes attr{};
    const bool direct = FastllmCudaRuntimeArch() == 75 &&
        cudaFuncGetAttributes(&attr, Fp8BatchMma<true, 1>) == cudaSuccess && attr.ptxVersion >= 75;
    stage(0);
    for (int i = 0; i < int(groups.size()); ++i) {
        const Group &g = groups[i];
        auto &p = pending[i % 2];
        const int count = g.count * g.stride;
        const bool fused = direct && g.stride <= 64;
        if (!fused && !p.misses.empty()) FastllmCudaCurrentThreadStreamWaitEvent(p.ready.get());
        const int blocks = (fused ? 0 : 3 * hidden * inter / 512) + g.stride * hidden / 512;
        PrepareFp8Batch<<<dim3(blocks, g.count), 128, 0, stream>>>(
            p.w, fused ? nullptr : gate, down, hidden, inter, static_cast<const float4 *>(input.cudaData),
            indices + g.base, reinterpret_cast<half2 *>(x), g.stride);
        auto *out = parts + g.base * hidden;
        if (fused) {
            if (!p.misses.empty()) FastllmCudaCurrentThreadStreamWaitEvent(p.ready.get());
            auto run = g.stride == 8 ? RunFp8BatchMma<1> :
                       g.stride == 16 ? RunFp8BatchMma<2> : RunFp8BatchMma<4>;
            run(p.w, x, act, out, hidden, inter, g.stride, g.count, stream);
        }
        // Direct MMA reads the uploaded weights through the down projection.
        for (int e : p.misses) Store(e - 1);
        if (!p.misses.empty()) FastllmCudaEventRecord(p.done.get());
        if (!fused) {
            gemm(gate, x, mid, 2 * inter, hidden, g);
            Fp8BatchSwiGLU<<<(count * inter + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const half2 *>(mid), act, count * inter);
            gemm(down, act, out, hidden, inter, g);
        }
        if (i + 1 < int(groups.size())) stage(i + 1);
    }
    ReduceFp8Batch<<<dim3((hidden + 255) / 256, rows), 256, 0, stream>>>(
        parts, map, static_cast<float *>(output.cudaData), topk, hidden);
    checkCudaErrors("FP8 prefill batch", cudaGetLastError());
    for (auto &p : pending) retire(p);
    FastllmCudaSyncCurrentThreadStream();
    return true;
#else
    return false;
#endif
}
