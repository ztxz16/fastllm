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
// GqaTile query heads sharing one KV head reuse coalesced uint2 K/V loads.
template <int GqaTile>
__global__ void SimtGraphAttentionTiled(const half * __restrict__ q, const FastllmDFlashKvView * __restrict__ cache,
        __nv_bfloat16 * __restrict__ out, int heads, int kvHeads, int rows, int active, int window, float scale) {
    constexpr int warps = 8;
    constexpr float kLog2E = 1.4426950408889634f;
    const int request = blockIdx.z, headBase = blockIdx.x * GqaTile, row = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const auto view = cache[request];
    const int kvHead = headBase / (heads / kvHeads);
    const uint2 * __restrict__ kVec = reinterpret_cast<const uint2 *>(
        static_cast<const half *>(view.key) + size_t(kvHead) * view.keyStride);
    const uint2 * __restrict__ vVec = reinterpret_cast<const uint2 *>(
        static_cast<const half *>(view.value) + size_t(kvHead) * view.valueStride);
    const int first = max(0, view.tokens + row - window + 1);
    const int end = view.tokens + active; // window >= rows, including the final proposal
    const float scaleLog2 = scale * kLog2E;

    float4 query[GqaTile];
    float4 acc[GqaTile];
    float hi[GqaTile], mass[GqaTile];
    #pragma unroll
    for (int g = 0; g < GqaTile; ++g) {
        const half *qg = q + ((size_t(headBase + g) * gridDim.z + request) * rows + row) * 128;
        const uint2 qv = reinterpret_cast<const uint2 *>(qg)[lane];
        const float2 q0 = __half22float2(*reinterpret_cast<const half2 *>(&qv.x));
        const float2 q1 = __half22float2(*reinterpret_cast<const half2 *>(&qv.y));
        query[g] = make_float4(q0.x * scaleLog2, q0.y * scaleLog2, q1.x * scaleLog2, q1.y * scaleLog2);
        acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
        hi[g] = -CUDART_INF_F;
        mass[g] = 0.f;
    }

    for (int t = first + warp; t < end; t += warps) {
        const uint2 kv = kVec[size_t(t) * 32 + lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
        const uint2 vv = vVec[size_t(t) * 32 + lane];
        const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
        #pragma unroll
        for (int g = 0; g < GqaTile; ++g) {
            float dot = fmaf(query[g].x, k0.x, fmaf(query[g].y, k0.y,
                        fmaf(query[g].z, k1.x, query[g].w * k1.y)));
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, delta);
            const float next = fmaxf(hi[g], dot);
            const float old = exp2f(hi[g] - next);
            const float weight = exp2f(dot - next);
            mass[g] = fmaf(mass[g], old, weight);
            acc[g].x = fmaf(weight, v0.x, old * acc[g].x);
            acc[g].y = fmaf(weight, v0.y, old * acc[g].y);
            acc[g].z = fmaf(weight, v1.x, old * acc[g].z);
            acc[g].w = fmaf(weight, v1.y, old * acc[g].w);
            hi[g] = next;
        }
    }

    __shared__ float4 partial[warps][32];
    __shared__ float maxima[warps], masses[warps], factors[warps], invDen;
    #pragma unroll
    for (int g = 0; g < GqaTile; ++g) {
        if (g > 0) __syncthreads();
        if (lane == 0) { maxima[warp] = hi[g]; masses[warp] = mass[g]; }
        partial[warp][lane] = acc[g];
        __syncthreads();
        if (threadIdx.x < 32) {
            if (threadIdx.x == 0) {
                float maxScore = maxima[0];
                #pragma unroll
                for (int w = 1; w < warps; ++w) maxScore = fmaxf(maxScore, maxima[w]);
                float den = 0.f;
                #pragma unroll
                for (int w = 0; w < warps; ++w) {
                    const float f = exp2f(maxima[w] - maxScore);
                    factors[w] = f;
                    den = fmaf(masses[w], f, den);
                }
                invDen = 1.f / den;
            }
            __syncwarp();
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                const float f = factors[w];
                const float4 p = partial[w][lane];
                sum.x = fmaf(p.x, f, sum.x);
                sum.y = fmaf(p.y, f, sum.y);
                sum.z = fmaf(p.z, f, sum.z);
                sum.w = fmaf(p.w, f, sum.w);
            }
            const float inv = invDen;
            __nv_bfloat16 *dst = out + ((size_t(request) * rows + row) * heads + (headBase + g)) * 128 + lane * 4;
            uint2 packed;
            __nv_bfloat16 b[4] = {
                __float2bfloat16_rn(__half2float(__float2half_rn(sum.x * inv))),
                __float2bfloat16_rn(__half2float(__float2half_rn(sum.y * inv))),
                __float2bfloat16_rn(__half2float(__float2half_rn(sum.z * inv))),
                __float2bfloat16_rn(__half2float(__float2half_rn(sum.w * inv)))
            };
            memcpy(&packed, b, sizeof(packed));
            *reinterpret_cast<uint2 *>(dst) = packed;
        }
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
template <typename OutT = __nv_bfloat16>
__global__ void MergeDraftRows(const half *partials, const float *lse, OutT *out,
        const FastllmDFlashKvView *cache, int heads, int rows, int window, int maxStates) {
    const int request = blockIdx.z;
    partials += size_t(request) * maxStates * 128;
    lse += size_t(request) * maxStates;
    out += size_t(request) * rows * heads * 128;
    const int splits = SplitCount(min(cache[request].tokens, window - 1) + rows);
    // MergeStatesDispatched<128> uses 16 lanes of eight FP16 values and
    // eight groups of splits once the split count reaches the query length.
    constexpr int elements = 8, lanes = 128 / elements, groups = 128 / lanes;
    const int head = blockIdx.x, row = blockIdx.y, offset = threadIdx.x * elements;
    const bool grouped = splits > 1 && splits >= rows;
    if (!grouped && threadIdx.y != 0) return;
    flashinfer::vec_t<float, elements> value;
    if (splits == 1) {
        value.cast_load(partials + (row * heads + head) * 128 + offset);
    } else {
        flashinfer::state_t<elements> state;
        for (int split = threadIdx.y; split < splits; split += grouped ? groups : 1) {
            int i = (row * splits + split) * heads + head;
            value.cast_load(partials + i * 128 + offset);
            state.merge(value, lse[i], 1.f);
        }
        state.normalize();
        if (grouped) {
            __shared__ half partialValues[groups * 128];
            __shared__ float partialLse[groups];
            flashinfer::threadblock_sync_state<lanes, groups, elements>(state, partialValues, partialLse);
            if (threadIdx.y != 0) return;
            state.normalize();
        }
        value = state.o;
    }
    flashinfer::vec_t<OutT, elements> rounded;
    for (int d = 0; d < elements; ++d) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(__half2float(__float2half_rn(value[d])));
        if constexpr (std::is_same_v<OutT, half>) rounded[d] = __float2half_rn(__bfloat162float(bf));
        else rounded[d] = bf;
    }
    rounded.store(out + (row * heads + head) * 128 + offset);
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
    const bool outHalf = (output.dataType == fastllm::FLOAT16) && (FastllmCudaRuntimeArch() >= 75);
    output.dataType = outHalf ? fastllm::FLOAT16 : fastllm::BFLOAT16;
    output.UpdateUnitSize();
    output.Resize({1, batch * rows, heads * 128});
    output.Allocate(false);
    WriteProposalKv<<<dim3((rows * kvHeads * 16 + 127) / 128, batch), 128, 0, cudaStreamPerThread>>>(
        static_cast<const uint4 *>(k.cudaData), static_cast<const uint4 *>(v.cudaData), cache, rows, kvHeads);
    if (FastllmCudaRuntimeArch() == 70) {
        const int gqa = heads / kvHeads;
        if (gqa % 2 == 0) {
            SimtGraphAttentionTiled<2><<<dim3(heads / 2, rows, batch), 256, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(q.cudaData), cache, static_cast<__nv_bfloat16 *>(output.cudaData),
                heads, kvHeads, rows, activeRows, window, scale);
        } else {
            SimtGraphAttentionTiled<1><<<dim3(heads, rows, batch), 256, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(q.cudaData), cache, static_cast<__nv_bfloat16 *>(output.cudaData),
                heads, kvHeads, rows, activeRows, window, scale);
        }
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
    if (outHalf) {
        MergeDraftRows<half><<<dim3(heads, rows, batch), dim3(16, 8), 0, cudaStreamPerThread>>>(
            partials, lse, static_cast<half *>(output.cudaData), cache, heads, rows, window, states);
    } else {
        MergeDraftRows<__nv_bfloat16><<<dim3(heads, rows, batch), dim3(16, 8), 0, cudaStreamPerThread>>>(
            partials, lse, static_cast<__nv_bfloat16 *>(output.cudaData), cache, heads, rows, window, states);
    }
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash graph attention launch failed");
#else
    throw std::runtime_error("DFlash graph attention requires FlashInfer");
#endif
}
