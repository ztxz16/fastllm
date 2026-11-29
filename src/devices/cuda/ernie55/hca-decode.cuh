// Included in the DeepSeek V4 CUDA unit to reuse its RoPE and sparse attention kernels.
namespace fastllm::ernie55 {
namespace {
// One CTA appends the token; at a block boundary the same threads compress it in place.
__global__ void UpdateHca(const GraphStep *step, int layer, const __nv_bfloat16 *kv, const float *values,
                          const float *scores, const float *ape, const float *norm, bool realFp8) {
    step += blockIdx.x;
    kv += blockIdx.x * 512;
    values += blockIdx.x * 512;
    scores += blockIdx.x * 512;
    const auto &cache = step->layers[layer];
    const int pos = step->position, rawSlot = pos & 127, windowSlot = (pos - cache.windowOrigin) & 127;
    auto *window = static_cast<__nv_bfloat16 *>(cache.ptr[0]);
    auto *rawKv = static_cast<float *>(cache.ptr[2]);
    auto *rawScores = static_cast<float *>(cache.ptr[3]);
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        window[windowSlot * 512 + d] = kv[d];
        rawKv[rawSlot * 512 + d] = values[d];
        rawScores[rawSlot * 512 + d] = scores[d];
    }
    if (rawSlot != 127)
        return;
    __syncthreads();
    // The binder reserved this row before submitting the graph.
    const int block = pos / 128;
    auto *outRow = static_cast<__nv_bfloat16 *>(cache.ptr[1]) + block * 512;
    DeepSeekV4CompressGraphBlock(rawKv, rawScores, ape, norm, outRow, 128, block, 128, 512, 512, 64,
                                 160000.f, 65536, 16.f, 32, 1, realFp8);
}
__device__ __forceinline__ const __nv_bfloat16 *HcaRow(const GraphLayerKV &cache, int first, int window, int slot) {
    return slot < window ? static_cast<const __nv_bfloat16 *>(cache.ptr[0]) + ((first + slot) & 127) * 512 :
                        static_cast<const __nv_bfloat16 *>(cache.ptr[1]) + (slot - window) * 512;
}
__global__ void HcaScores(const GraphStep *step, int layer, const __nv_bfloat16 *q, float *scores, int stride) {
    step += blockIdx.z;
    q += size_t(blockIdx.z) * gridDim.x * 512;
    scores += size_t(blockIdx.z) * gridDim.x * stride;
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, pos = step->position;
    const auto &cache = step->layers[layer];
    const int window = min(128, pos + 1);
    const int first = pos + 1 - window - cache.windowOrigin;
    const int count = window + (pos + 1) / 128;
    for (int slot = blockIdx.y * 8 + tid / 32; slot < count; slot += gridDim.y * 8) {
        const auto *row = HcaRow(cache, first, window, slot);
        float dot = 0.f;
        for (int d = lane; d < 512; d += 32)
            dot = fmaf(float(q[h * 512 + d]), float(row[d]), dot);
        for (int offset = 16; offset; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        if (!lane)
            scores[h * stride + slot] = dot * (1.f / sqrtf(512.f));
    }
}
template<bool ShortSingle>
__global__ void HcaValuesRotary(const GraphStep *step, int layer, const float *scores, const float *sink,
                                std::conditional_t<ShortSingle, float, __nv_bfloat16> *out, int stride, bool bf16Prob) {
    extern __shared__ float prob[];
    __shared__ float maxima[8], scale, partial[4][64];
    step += blockIdx.z;
    scores += size_t(blockIdx.z) * gridDim.x * stride;
    out += size_t(blockIdx.z) * gridDim.x * 512;
    const int h = blockIdx.x, tile = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int pos = step->position, windowCount = min(128, pos + 1), count = windowCount + (pos + 1) / 128;
    const auto &cache = step->layers[layer];
    const int first = pos + 1 - windowCount - cache.windowOrigin;
    float mx = -INFINITY;
    for (int k = tid; k < count; k += 256)
        mx = fmaxf(mx, scores[h * stride + k]);
    for (int i = 16; i; i >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, i));
    if (!lane) maxima[tid / 32] = mx;
    __syncthreads();
    if (tid < 32) {
        mx = lane < 8 ? maxima[lane] : -INFINITY;
        for (int i = 16; i; i >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, i));
        if (!lane) scale = mx;
    }
    __syncthreads();
    for (int k = tid; k < count; k += 256)
        prob[k] = expf(scores[h * stride + k] - scale);
    __syncthreads();
    if (!tid) {
        float denom = expf(sink[h] - scale);
        for (int k = 0; k < count; ++k) denom += prob[k];
        scale = fmaxf(denom, 1e-30f);
    }
    __syncthreads();
    // Round only the paths whose eager PV consumes BF16 probabilities.
    for (int k = tid; k < count; k += 256) {
        const float p = prob[k] / scale;
        prob[k] = bf16Prob ? __bfloat162float(__float2bfloat16_rn(p)) : p;
    }
    __syncthreads();
    const int group = tid / 64, d = tile * 64 + (tid & 63);
    const auto *window = static_cast<const __nv_bfloat16 *>(cache.ptr[0]) + d;
    const auto *compressed = static_cast<const __nv_bfloat16 *>(cache.ptr[1]);
    float sum = 0.f;
    if constexpr (ShortSingle) {
        // Preserve the short B1 graph's FP32 probabilities and chronological PV sum.
        if (group) return;
        for (int k = 0; k < windowCount; ++k)
            sum = fmaf(prob[k], float(window[((first + k) & 127) * 512]), sum);
        for (int k = 0; k < count - windowCount; ++k)
            sum = fmaf(prob[windowCount + k], float(compressed[k * 512 + d]), sum);
        out[h * 512 + d] = sum;
    } else {
        // Four chronological accumulation chains for batched and long-context decode.
#pragma unroll 4
        for (int k = group; k < windowCount; k += 4)
            sum = fmaf(prob[k], float(window[((first + k) & 127) * 512]), sum);
#pragma unroll 4
        for (int k = group; k < count - windowCount; k += 4)
            sum = fmaf(prob[windowCount + k], float(compressed[k * 512 + d]), sum);
        partial[group][tid & 63] = sum;
        __syncthreads();
        if (group) return;
        sum = (sum + partial[1][tid]) + (partial[2][tid] + partial[3][tid]);
        if (tile == 7) {
            const float angle = pos * DeepSeekV4InvFreq(tid / 2, 64, 160000.f, 65536, 16.f, 32, 1);
            const float other = __shfl_xor_sync(0xffffffff, sum, 1);
            const float sine = -sinf(angle), cosine = cosf(angle);
            sum = tid & 1 ? other * sine + sum * cosine : sum * cosine - other * sine;
        }
        out[h * 512 + d] = __float2bfloat16_rn(sum);
    }
}
} // namespace
void BatchHcaRope(const GraphStep *steps, Data &q, Data &kv) {
    const int rows = q.dims[1], heads = q.dims[2];
    constexpr int stride = sizeof(GraphStep) / sizeof(int);
    const int *positions = &steps->position;
    DeepSeekV4ScaleQRotaryBlockKernel<<<rows * heads, 256, 256 * sizeof(float)>>>(
        (__nv_bfloat16 *)q.cudaData, rows * heads, 1, heads, 512, 64, 160000.f, 0,
        65536, 16.f, 32, 1, 1e-6f, positions, stride);
    DeepSeekV4RotaryQuantBlockKernel<<<rows, 256, 256 * sizeof(float)>>>(
        (__nv_bfloat16 *)kv.cudaData, rows, 1, 1, 512, 64, 160000.f, 0,
        65536, 16.f, 32, 1, 448, 64, 1, positions, DeepSeekV4SparseMlaSm120RuntimeEnabled(), stride);
}
void GraphHcaDecode(const GraphStep *step, int layer, int blocks, const Data &q, const Data &sink,
                    Data &scratch, Data &output, bool shortSingle) {
    const int heads = q.dims[2];
    const bool useBf16 = !shortSingle && DeepSeekV4Bf16SparsePrefillEnabled();
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (heads == 16 && q.dims[1] >= 24 && blocks <= 128 && FastllmCudaRuntimeArch() == 120 &&
        useBf16) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, HcaPrefill<true>) == cudaSuccess && attr.ptxVersion >= 80) {
            HcaPrefill<true><<<q.dims[1], 256, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(q.cudaData), nullptr, static_cast<const float *>(sink.cudaData),
                static_cast<__nv_bfloat16 *>(output.cudaData), q.dims[1], 0, 0, 0, 1.f / sqrtf(512.f),
                160000.f, 65536, 16.f, 32, 1, step, layer);
            return;
        }
    }
#endif
    const int stride = 128 + blocks;
    const int tiles = std::min(64, (stride + 15) / 16);
    HcaScores<<<dim3(heads, tiles, q.dims[1]), 256>>>(step, layer, (const __nv_bfloat16 *)q.cudaData,
        (float *)scratch.cudaData, stride);
    const dim3 grid(heads, 8, q.dims[1]);
    const auto *sinkData = static_cast<const float *>(sink.cudaData);
    auto *scores = static_cast<float *>(scratch.cudaData);
    auto *out = static_cast<__nv_bfloat16 *>(output.cudaData);
    if (shortSingle) {
        // Preserve both FP32 PV and the existing inverse-RoPE rounding at BF16 ties.
        if (q.dims[1] != 1 || scratch.Count(0) < size_t(heads) * (stride + 512))
            throw std::invalid_argument("ERNIE short HCA graph requires scores and one FP32 output row per head");
        float *pv = scores + heads * stride;
        HcaValuesRotary<true><<<grid, 256, stride * sizeof(float)>>>(step, layer, scores, sinkData, pv, stride, false);
        constexpr int rotaryWork = 512 - 64 / 2;
        DeepSeekV4SparseDecodeRotaryCastKernel<<<(heads * rotaryWork + 127) / 128, 128>>>(
            pv, out, heads, 0, 1, heads, 512, 64, 160000.f, 0, 65536, 16.f, 32, 1, &step->position);
    } else {
        HcaValuesRotary<false><<<grid, 256, stride * sizeof(float)>>>(step, layer, scores, sinkData, out, stride,
            useBf16);
    }
}
} // namespace fastllm::ernie55

void fastllm::ernie55::GraphUpdateHca(const GraphStep *step, int layer, const Data &kv, const Data &values,
                                      const Data &scores, const Data &ape, const Data &norm) {
    constexpr int threads = 256;
    UpdateHca<<<kv.dims[1], threads, (512 + threads) * sizeof(float)>>>(step, layer,
        static_cast<const __nv_bfloat16 *>(kv.cudaData), static_cast<const float *>(values.cudaData),
        static_cast<const float *>(scores.cudaData), static_cast<const float *>(ape.cudaData),
        static_cast<const float *>(norm.cudaData), DeepSeekV4SparseMlaSm120RuntimeEnabled());
}
