#include <math_constants.h>

// Fixed graph topology over FlashInfer's DFlash prefill math. Only the active
// splits execute. Both the cache address and logical length are replay inputs.
namespace fastllm_dflash_attention {
__global__ void WriteProposalKv(const uint4 *k, const uint4 *v, const FastllmDFlashKvView *cache,
                                int rows, int kvHeads) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * kvHeads * 16) return;
    const int request = blockIdx.y;
    const auto view = cache[request];
    int head = i / (rows * 16), offset = view.tokens * 16 + i % (rows * 16);
    static_cast<uint4 *>(view.key)[size_t(head) * (view.keyStride / 8) + offset] = k[(size_t(head) * gridDim.y + request) * rows * 16 + i % (rows * 16)];
    static_cast<uint4 *>(view.value)[size_t(head) * (view.valueStride / 8) + offset] = v[(size_t(head) * gridDim.y + request) * rows * 16 + i % (rows * 16)];
}

// Each warp reduces its own subsequence of keys. Read cache views at replay
// time so the graph survives both a request change and growth of the KV cache.
__global__ void SimtGraphAttention(const half *q, const FastllmDFlashKvView *cache,
        __nv_bfloat16 *out, int heads, int kvHeads, int rows, int active, int window, float scale) {
    constexpr int warps = 8;
    const int request = blockIdx.z, head = blockIdx.x, row = blockIdx.y;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto view = cache[request];
    const int kvHead = head / (heads / kvHeads);
    const half *k = static_cast<const half *>(view.key) + size_t(kvHead) * view.keyStride;
    const half *v = static_cast<const half *>(view.value) + size_t(kvHead) * view.valueStride;
    const int first = max(0, view.tokens + row - window + 1);
    const int end = view.tokens + active; // window >= rows, including the final proposal
    q += ((size_t(head) * gridDim.z + request) * rows + row) * 128;
    float query[4], acc[4] = {};
    #pragma unroll
    for (int d = 0; d < 4; ++d) query[d] = __half2float(q[lane + 32 * d]);
    float hi = -CUDART_INF_F, mass = 0.f;
    for (int t = first + warp; t < end; t += warps) {
        float dot = 0.f;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            dot = fmaf(query[d], __half2float(k[size_t(t) * 128 + lane + 32 * d]), dot);
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) dot += __shfl_xor_sync(0xffffffff, dot, delta);
        const float score = dot * scale, next = fmaxf(hi, score);
        const float old = __expf(hi - next), weight = __expf(score - next);
        mass = mass * old + weight;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            acc[d] = fmaf(weight, __half2float(v[size_t(t) * 128 + lane + 32 * d]), old * acc[d]);
        hi = next;
    }
    __shared__ float partial[warps][128], maxima[warps], masses[warps];
    if (lane == 0) { maxima[warp] = hi; masses[warp] = mass; }
    #pragma unroll
    for (int d = 0; d < 4; ++d) partial[warp][lane + 32 * d] = acc[d];
    __syncthreads();
    if (threadIdx.x < 128) {
        float maxScore = maxima[0];
        for (int w = 1; w < warps; ++w) maxScore = fmaxf(maxScore, maxima[w]);
        float sum = 0.f, den = 0.f;
        for (int w = 0; w < warps; ++w) {
            const float f = __expf(maxima[w] - maxScore);
            sum = fmaf(partial[w][threadIdx.x], f, sum);
            den = fmaf(masses[w], f, den);
        }
        out[((size_t(request) * rows + row) * heads + head) * 128 + threadIdx.x] =
            __float2bfloat16_rn(__half2float(__float2half_rn(sum / den)));
    }
}

#ifdef FASTLLM_ENABLE_FLASHINFER
template <class Traits>
__global__ __launch_bounds__(Traits::NUM_THREADS) void GraphAttention(
        Params p, const FastllmDFlashKvView *cache, int maxStates, int queryTiles) {
    // The capability check bounds rows * GQA at 64. Turing may need two
    // Q32 tiles for one request; the Q64 kernel always needs only one.
    const int tiles = Traits::CTA_TILE_Q == 32 ? queryTiles : 1;
    const int request = blockIdx.x / tiles;
    const int queryTile = blockIdx.x % tiles;
    const auto view = cache[request];
    p.q += size_t(request) * p.qo_len * 128;
    p.o += size_t(request) * maxStates * 128;
    p.lse += size_t(request) * maxStates;
    const int trim = max(0, view.tokens - p.slidingWindow + 1);
    p.kv_len = view.tokens - trim + p.qo_len;
    const int splits = SplitCount(p.kv_len);
    if (blockIdx.y >= splits) return;
    p.partition_kv = splits > 1;
    if (splits == 1) p.lse = nullptr;
    p.k = static_cast<half *>(view.key) + trim * 128;
    p.v = static_cast<half *>(view.value) + trim * 128;
    p.k_stride_h = view.keyStride;
    p.v_stride_h = view.valueStride;
    extern __shared__ uint8_t smem[];
    auto &shared = *reinterpret_cast<typename Traits::SharedStorageSingle *>(smem);
    flashinfer::SinglePrefillWithKVCacheDevice<Traits>(p, shared, threadIdx, queryTile,
                                blockIdx.y, blockIdx.z, splits, gridDim.z);
}

template <int TileQ>
static void LaunchGraphAttention(Params params, const FastllmDFlashKvView *cache, int states,
                                 int batch, int splits, int kvHeads, int groupedRows) {
    using Traits = DraftTraits<TileQ>;
    const int tiles = (groupedRows + TileQ - 1) / TileQ;
    GraphAttention<Traits><<<dim3(batch * tiles, splits, kvHeads),
        dim3(32, Traits::NUM_WARPS_Q, Traits::NUM_WARPS_KV),
        sizeof(typename Traits::SharedStorageSingle), cudaStreamPerThread>>>(params, cache, states, tiles);
}

// Merge in FlashInfer's order and retain the FP16 -> BF16 rounding boundary
// of the O projection. The projection consumes token-major rows.
__global__ void MergeDraftRows(const half *partials, const float *lse, __nv_bfloat16 *out,
        const FastllmDFlashKvView *cache, int heads, int rows, int window, int maxStates) {
    const int request = blockIdx.z;
    partials += size_t(request) * maxStates * 128;
    lse += size_t(request) * maxStates;
    out += size_t(request) * rows * heads * 128;
    const int splits = SplitCount(min(cache[request].tokens, window - 1) + rows);
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    flashinfer::vec_t<float, 4> value;
    if (splits == 1) {
        value.cast_load(partials + (row * heads + head) * 128 + lane * 4);
    } else {
        flashinfer::state_t<4> state;
        for (int split = 0; split < splits; ++split) {
            int i = (row * splits + split) * heads + head;
            value.cast_load(partials + i * 128 + lane * 4);
            state.merge(value, lse[i], 1.f);
        }
        state.normalize();
        value = state.o;
    }
    flashinfer::vec_t<__nv_bfloat16, 4> rounded;
    for (int d = 0; d < 4; ++d)
        rounded[d] = __float2bfloat16_rn(__half2float(__float2half_rn(value[d])));
    rounded.store(out + (row * heads + head) * 128 + lane * 4);
}
#endif
} // namespace fastllm_dflash_attention

bool FastllmCudaDFlashGraphAttentionSupported(int heads, int kvHeads, int rows, int window) {
    if (!fastllm_dflash_attention::FusedAttentionEnabled() || rows <= 0 || rows > 16 ||
        kvHeads <= 0 || kvHeads > 65535 || heads <= 0 || heads > INT_MAX / 128 ||
        heads % kvHeads != 0 || window < rows || window > INT_MAX - rows)
        return false;
    if (FastllmCudaRuntimeArch() == 70) return true;
#ifdef FASTLLM_ENABLE_FLASHINFER
    return heads / kvHeads <= 64 / rows && int64_t(rows) * heads *
               fastllm_dflash_attention::SplitCount(window - 1 + rows) * 260 <= INT_MAX &&
           FastllmCudaRuntimeArch() >= 75 && FastllmCudaFlashInferSupported();
#else
    return false;
#endif
}

void FastllmCudaDFlashGraphAttention(const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const FastllmDFlashKvView *cache, fastllm::Data &scratch,
        fastllm::Data &output, int activeRows, int window, float scale, int batch) {
    using namespace fastllm_dflash_attention;
    const int rows = q.dims[1] / batch, heads = q.dims[0], kvHeads = k.dims[0];
    output.dataType = fastllm::BFLOAT16;
    output.Resize({1, batch * rows, heads * 128});
    output.Allocate(false);
    WriteProposalKv<<<dim3((rows * kvHeads * 16 + 127) / 128, batch), 128, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(k.cudaData), static_cast<const uint4 *>(v.cudaData), cache, rows, kvHeads);
    if (FastllmCudaRuntimeArch() == 70) {
        SimtGraphAttention<<<dim3(heads, rows, batch), 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(q.cudaData), cache, static_cast<__nv_bfloat16 *>(output.cudaData),
            heads, kvHeads, rows, activeRows, window, scale);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash SIMT graph attention launch failed");
        return;
    }
#ifdef FASTLLM_ENABLE_FLASHINFER
    const int maxSplits = SplitCount(window - 1 + rows);
    const int states = rows * heads * maxSplits;
    scratch.dataType = fastllm::INT8;
    scratch.Resize({batch, states * (128 * int(sizeof(half)) + int(sizeof(float)))});
    scratch.Allocate(false);
    auto *partials = static_cast<half *>(scratch.cudaData);
    auto *lse = reinterpret_cast<float *>(partials + size_t(batch) * states * 128);
    Params params;
    static_cast<flashinfer::SinglePrefillParams<half, half, half> &>(params) =
        flashinfer::SinglePrefillParams<half, half, half>(
            static_cast<half *>(q.cudaData), nullptr, nullptr, nullptr, partials, lse, nullptr,
            heads, kvHeads, rows, rows, 128, q.dims[1] * 128, 128, 0, 128, window - 1, 0, scale, 1, 10000);
    params.runtimeBlockSize = activeRows;
    params.slidingWindow = window;
    const int groupedRows = rows * (heads / kvHeads);
    if (FastllmCudaRuntimeArch() == 75) {
        LaunchGraphAttention<32>(params, cache, states, batch, maxSplits, kvHeads, groupedRows);
    } else {
        LaunchGraphAttention<64>(params, cache, states, batch, maxSplits, kvHeads, groupedRows);
    }
    MergeDraftRows<<<dim3(heads, rows, batch), 32, 0, cudaStreamPerThread>>>(
        partials, lse, static_cast<__nv_bfloat16 *>(output.cudaData), cache, heads, rows, window, states);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash graph attention launch failed");
#else
    throw std::runtime_error("DFlash graph attention requires FlashInfer");
#endif
}
