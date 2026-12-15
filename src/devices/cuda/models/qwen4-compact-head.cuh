#pragma once

// Included in fastllm::qwen4 by qwen4-fusion-kernels.cu.
struct CudaHeadStorage {
    int device = -1;
    int vocab = 0;
    void *source = nullptr;
    void *metadata = nullptr;
    const half *scales = nullptr;
    bool compact = false;
    bool tiled = false;
    bool captured = false;

    ~CudaHeadStorage() {
        if (!metadata) return;
        int previous = -1;
        cudaGetDevice(&previous);
        if (previous != device) cudaSetDevice(device);
        cudaFree(metadata);
        if (previous >= 0 && previous != device) cudaSetDevice(previous);
    }
};

namespace {
constexpr int kHeadWidth = 2048;
constexpr int kHeadBlock = kHeadWidth / 8;
constexpr int kHeadGroup = 64;

// One allocation, in order: Q8 screening bytes, 4-bit residuals, one escape
// offset per 256 values, then the original half bits for each escape.
// Only screening reads the whole matrix. Candidate rows use all four parts.
struct CompactHead {
    uint8_t *q;
    uint32_t *delta;
    uint32_t *offset;
    uint16_t *escapes;
    const half *scales;
};

static CompactHead HeadLayout(void *base, int vocab, const half *scales) {
    const size_t n = size_t(vocab) * kHeadWidth;
    auto *q = static_cast<uint8_t *>(base);
    auto *delta = reinterpret_cast<uint32_t *>(q + n);
    auto *offset = delta + n / 8;
    return {q, delta, offset, reinterpret_cast<uint16_t *>(offset + n / 256), scales};
}

__device__ __forceinline__ int HeadScaleIndex(int row, int k) {
    return ((row / 8) * (kHeadWidth / kHeadGroup) + k / kHeadGroup) * 8 + row % 8;
}

__device__ __forceinline__ int HeadPrediction(int q, half scale128) {
    // Most checkpoint weights came from BF16 and have three trailing
    // zero bits. Round the prediction to that grid, never the source.
    const float x = __half2float(scale128) * float(q) * (1.0f / 128.0f);
    return (__half_as_ushort(__float2half_rn(x)) + 4) & 0xfff8;
}

__device__ __forceinline__ unsigned HeadPrefix(unsigned n) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const unsigned add = __shfl_up_sync(0xffffffffu, n, d);
        if ((threadIdx.x & 31) >= d) n += add;
    }
    return n;
}

__global__ void PackHeadKernel(const half *src, CompactHead dst, const float *inverse,
                               unsigned *count, unsigned capacity) {
    const int row = blockIdx.x, k = threadIdx.x * 8, index = row * kHeadWidth + k;
    const int group = HeadScaleIndex(row, k);
    const uint4 raw = *reinterpret_cast<const uint4 *>(src + index);
    const auto *values = reinterpret_cast<const half *>(&raw);
    uint2 q8;
    unsigned delta = 0, n = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = max(-127, min(127, __float2int_rn(__half2float(values[i]) * inverse[group])));
        reinterpret_cast<uint8_t *>(&q8)[i] = q + 128;
        const int d = int(__half_as_ushort(values[i])) - HeadPrediction(q, dst.scales[group]);
        const bool fits = (d & 7) == 0 && abs(d) <= 56;
        delta |= unsigned(fits ? d / 8 + 7 : 15) << (4 * i);
        n += !fits;
    }
    *reinterpret_cast<uint2 *>(dst.q + index) = q8;
    dst.delta[index / 8] = delta;
    const unsigned end = HeadPrefix(n);
    unsigned base = 0;
    if (threadIdx.x % 32 == 31) {
        base = atomicAdd(count, end);
        dst.offset[index / 256] = base;
    }
    unsigned pos = __shfl_sync(0xffffffffu, base, 31) + end - n;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (((delta >> (4 * i)) & 15) == 15 && pos < capacity)
            dst.escapes[pos++] = __half_as_ushort(values[i]);
    }
}

__device__ __forceinline__ uint4 LoadHeadEight(const CompactHead &p, int row, int k) {
    const int index = row * kHeadWidth + k;
    const uint2 q8 = __ldg(reinterpret_cast<const uint2 *>(p.q + index));
    const unsigned delta = __ldg(p.delta + index / 8);
    // One set bit in each nibble whose value is 15.
    const unsigned pairs = delta & (delta >> 1);
    const unsigned mask = pairs & (pairs >> 2) & 0x11111111u;
    const unsigned n = __popc(mask);
    const unsigned base = __ldg(p.offset + index / 256) + HeadPrefix(n) - n;
    const half scale = __ldg(p.scales + HeadScaleIndex(row, k));
    uint4 result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned v = (delta >> (4 * i)) & 15;
        const int q = int(reinterpret_cast<const uint8_t *>(&q8)[i]) - 128;
        const unsigned prior = __popc(mask & ((1u << (4 * i)) - 1));
        reinterpret_cast<uint16_t *>(&result)[i] = v == 15 ? __ldg(p.escapes + base + prior)
            : HeadPrediction(q, scale) + (int(v) - 7) * 8;
    }
    return result;
}

__global__ void UnpackHeadKernel(CompactHead src, int first, half *dst) {
    reinterpret_cast<uint4 *>(dst)[blockIdx.x * kHeadBlock + threadIdx.x] =
        LoadHeadEight(src, first + blockIdx.x, threadIdx.x * 8);
}

static bool HeadCandidate(const Data &w) {
    return w.isModelWeight && w.name == "lm_head.weight" && w.dataType == FLOAT16 &&
           w.dataDevice == CUDA && w.cudaData && !w.isFake && !w.cudaDataBorrowed &&
           !w.multiDeviceData && !w.cudaWorkspace && !w.IsRepacked && w.tpLayout == TP_LAYOUT_NONE &&
           w.dataDeviceIds.size() == 1 && w.dims.size() == 2 && w.dims[1] == kHeadWidth &&
           w.dims[0] >= 8192 && w.dims[0] <= INT_MAX / kHeadWidth && w.dims[0] % 8 == 0 &&
           w.strides.size() == 2 && w.strides[0] == kHeadWidth && w.strides[1] == 1 &&
           w.GetBytes() == size_t(w.dims[0]) * kHeadWidth * sizeof(half) &&
           (reinterpret_cast<uintptr_t>(w.cudaData) & 15) == 0;
}

static bool TryPackHead(const Data &weight, const half *scales, const float *inverse, cudaStream_t stream) {
    // Keep the source intact until the escape count proves the encoding fits.
    // Full-precision checkpoints with many off-grid weights stay row major.
    const int vocab = weight.dims[0];
    const size_t bytes = weight.GetBytes();
    void *staging = nullptr;
    const cudaError_t status = cudaMalloc(&staging, bytes + sizeof(unsigned));
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    std::unique_ptr<void, decltype(&cudaFree)> scratch(staging, cudaFree);
    const auto dst = HeadLayout(staging, vocab, scales);
    auto *count = reinterpret_cast<unsigned *>(dst.q + bytes);
    const unsigned capacity = unsigned(reinterpret_cast<uint16_t *>(count) - dst.escapes);
    unsigned n = 0;
    if (cudaMemsetAsync(count, 0, sizeof(n), stream) != cudaSuccess)
        throw std::runtime_error("Failed to initialize Qwen4 head packing");
    PackHeadKernel<<<vocab, kHeadBlock, 0, stream>>>(
        static_cast<const half *>(weight.cudaData), dst, inverse, count, capacity);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n, count, sizeof(n), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("Failed to pack Qwen4 output weights");
    if (n > capacity) return false;
    const size_t used = bytes - size_t(capacity - n) * sizeof(half);
    if (cudaMemcpyAsync(weight.cudaData, staging, used, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("Failed to install compact Qwen4 output weights");
    return true;
}

} // namespace

namespace {

static std::mutex headSetupMutex;

static bool CapturingHead() {
    if (FastllmCudaGraphIsCapturingFast()) return true;
    cudaStreamCaptureStatus state;
    return cudaStreamIsCapturing(cudaStreamPerThread, &state) != cudaSuccess ||
           state != cudaStreamCaptureStatusNone;
}

static CompactHead PackedRows(const Data &weight) {
    const auto &state = *weight.cudaHeadStorage;
    return HeadLayout(state.source, state.vocab, state.scales);
}

} // namespace

void UnpackHeadRows(const Data &weight, int first, int count, void *dst) {
    UnpackHeadKernel<<<count, kHeadBlock, 0, cudaStreamPerThread>>>(
        PackedRows(weight), first, static_cast<half *>(dst));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

bool IsCompactHead(const Data &weight) {
    const auto &state = weight.cudaHeadStorage;
    return state && state->compact;
}

// A captured dense graph may be replayed after later prewarm calls. Never
// change its weight layout. Conversely, a packed graph must keep its metadata.
bool UseCompactHeadForProjection(const Data &weight) {
    if (!weight.cudaHeadStorage && !HeadCandidate(weight)) return false;
    std::lock_guard<std::mutex> guard(headSetupMutex);
    auto &state = weight.cudaHeadStorage;
    // A graph can outlive the Data view that supplied a dense pointer.
    // The shared state must remember captures through either handle.
    if (CapturingHead()) {
        if (!state) state = std::make_shared<CudaHeadStorage>();
        state->captured = true;
    }
    return state && state->compact;
}

void CopyCompactHead(const Data &weight, void *dense) {
    UnpackHeadRows(weight, 0, weight.cudaHeadStorage->vocab, dense);
}

void RestoreCompactHead(const Data &weight) {
    auto &state = weight.cudaHeadStorage;
    if (IsCompactHead(weight)) {
        CudaDeviceScope scope(weight.dataDeviceIds);
        if (CapturingHead()) throw std::runtime_error("Cannot restore a Qwen4 head during graph capture");
        const size_t bytes = weight.GetBytes();
        void *tmp = nullptr;
        const auto status = cudaMalloc(&tmp, bytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        std::unique_ptr<void, decltype(&cudaFree)> scratch(tmp, cudaFree);
        CopyCompactHead(weight, tmp);
        if (cudaMemcpyAsync(weight.cudaData, tmp, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread) != cudaSuccess ||
            cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
            throw std::runtime_error("Failed to restore Qwen4 output weights");
    }
    // A view can only hold a dense layout. Keep its alias token across
    // reshapes, but retire bounds computed for the old shape.
    if (state.use_count() == 1) {
        state.reset();
    } else if (state && state->metadata) {
        CudaDeviceScope scope({state->device});
        cudaFree(state->metadata);
        state->metadata = nullptr;
    }
}

void ShareHeadStorage(const Data &source, Data &view) {
    std::lock_guard<std::mutex> guard(headSetupMutex);
    auto &state = source.cudaHeadStorage;
    if (!state && !HeadCandidate(source)) return;
    if (IsCompactHead(source)) {
        if (state->captured)
            throw std::runtime_error("Cannot alias a captured compact Qwen4 head. Use CopyFrom for an FP16 copy.");
        RestoreCompactHead(source);
    }
    if (!state) state = std::make_shared<CudaHeadStorage>();
    view.cudaHeadStorage = state;
}
