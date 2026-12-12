// Portable SM75+ block-128 FP8_E4M3 W8A16 fused kernels for:
// - Two to four concurrent projections with row-major or Marlin-packed weights
// - Standalone GDN A/B narrow projection merge (+ optional fused Sigmoid / MambaSoftplus)
// - GDN 4-way input projection + 4-tap causal depthwise conv1d + SiLU + capture/rollback
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-activation.cuh"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-fp8-fused-primitives.cuh"
#include "sm75-linear.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace fastllm {
namespace {

using namespace fastllm::fp8_fused;

struct Fp8MultiSpec {
    int count;
    const void *w[4];
    const float *scales[4];
    half *out[4];
    int k[4];
    int blockK[4];
    int isMarlin[4];
    int tileOff[5];
};

__device__ __forceinline__ half ApplyGdnBetaGate(float v) {
    const half one = __float2half(1.0f);
    const half x = __float2half_rn(v);
    return __hdiv(one, __hadd(one, hexp(__hneg(x))));
}

__device__ __forceinline__ half ApplyGdnAlphaGate(float v, float aLogVal, float dtBiasVal) {
    const float a = __half2float(__float2half_rn(v));
    const double negExp = -exp(static_cast<double>(aLogVal));
    return __float2half(static_cast<float>(negExp * FastllmSoftplus(a + dtBiasVal)));
}

// Portable SM75+ block-128 FP8 MultiLinear (2..4 outputs)
template <int KW, int MTiles, int SubsW, bool HasMarlin, bool FuseGdnGates, bool Stream2048 = false, bool PackedSingle = false>
__global__ __launch_bounds__(KW * 32, (Stream2048 && KW == 4 && SubsW == 1 ? 8 : 2))
void Fp8Block128MultiLinearKernel(
    const half *__restrict__ x, Fp8MultiSpec spec,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    int n, int m)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // blockIdx.x = row tile (innermost) so sibling row-chunks execute together and share weight tiles in L2!
    if constexpr (Stream2048) m = 2048;
    const int tileId = blockIdx.y;
    int job = 0;
    if constexpr (PackedSingle) {
        static_assert(SubsW == 1 && KW == 16 && MTiles == 1 && Stream2048);
        n = 8;
    } else {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
        }
    }
    const int baseRow = (PackedSingle ? tileId : tileId - spec.tileOff[job]) * (SubsW * 16);
    const int k = spec.k[job];
    if (baseRow >= k) return;

    const float *scales = spec.scales[job];
    half *output = spec.out[job];
    const int blockK = PackedSingle ? 128 : spec.blockK[job];
    // Single-projection verification is dispatched from the packed Marlin path.
    const int isMarlin = PackedSingle || (HasMarlin && spec.isMarlin[job]);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;
    const int rowBase = blockIdx.x * (MTiles * 8);
    if (rowBase >= n) return;

    const int numKBlocks = m >> 7;
    const int scaleRowOff = (baseRow / blockK) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + g, n - 1);
    }

    float sum[SubsW][MTiles][4]{};

    // SM75 output projection: cover all four 8-byte pieces of each
    // 32-byte Marlin sector in one warp. Only permute weight columns,
    // leaving the activation rows and FP32 reduction order unchanged.
    const int subBase = PackedSingle ? (g & 3) : ((baseRow >> 4) & 3);
    const int weightGroup = PackedSingle ? ((g >> 2) | ((baseRow >> 3) & 6)) : g;
    if (isMarlin) {
        const uint32_t *wMarlin = static_cast<const uint32_t *>(spec.w[job]);
        const int nTiles = k >> 6;
        const int nTile = baseRow >> 6;
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[SubsW][MTiles][4]{};
            DotMarlinBlock128Half<half, MTiles, SubsW>(
                wMarlin, nTiles, nTile, subBase, x, tok, m, kb, weightGroup, t, acc);
#pragma unroll
            for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                    }
                }
            }
        }
    } else {
        const uint8_t *weight = static_cast<const uint8_t *>(spec.w[job]);
        const uint8_t *w0[SubsW], *w1[SubsW];
        bool valid0[SubsW], valid1[SubsW];
#pragma unroll
        for (int s = 0; s < SubsW; ++s) {
            const int r0 = baseRow + s * 16 + g;
            const int r1 = r0 + 8;
            valid0[s] = (r0 < k);
            valid1[s] = (r1 < k);
            w0[s] = weight + size_t(valid0[s] ? r0 : 0) * m;
            w1[s] = weight + size_t(valid1[s] ? r1 : 0) * m;
        }
        if (!Stream2048 && warp < numKBlocks) {
#pragma unroll
            for (int s = 0; s < SubsW; ++s) {
                if (valid0[s]) {
                    PrefetchGlobalL1(w0[s] + warp * 128 + offset);
                    PrefetchGlobalL1(w0[s] + warp * 128 + 64 + offset);
                }
                if (valid1[s]) {
                    PrefetchGlobalL1(w1[s] + warp * 128 + offset);
                    PrefetchGlobalL1(w1[s] + warp * 128 + 64 + offset);
                }
            }
        }
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            if (!Stream2048 && kb + KW < numKBlocks) {
#pragma unroll
                for (int s = 0; s < SubsW; ++s) {
                    if (valid0[s]) {
                        PrefetchGlobalL1(w0[s] + (kb + KW) * 128 + offset);
                        PrefetchGlobalL1(w0[s] + (kb + KW) * 128 + 64 + offset);
                    }
                    if (valid1[s]) {
                        PrefetchGlobalL1(w1[s] + (kb + KW) * 128 + offset);
                        PrefetchGlobalL1(w1[s] + (kb + KW) * 128 + 64 + offset);
                    }
                }
            }
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[SubsW][MTiles][4]{};
            DotRowMajorBlock128Half<half, MTiles, SubsW, Stream2048>(
                w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
#pragma unroll
            for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                    }
                }
            }
        }
    }

    // Use compact 2-MTiles SMEM slab (<= 8 KB) so MTiles=4 + SubsW=2 keeps full occupancy with 0 spills.
    constexpr int SlabMT = (MTiles > 2) ? 2 : MTiles;
    __shared__ float4 scratch[SubsW][SlabMT][KW][32];
    for (int mtOff = 0; mtOff < MTiles; mtOff += SlabMT) {
        if (mtOff > 0) __syncthreads();
#pragma unroll
        for (int s = 0; s < SubsW; ++s) {
#pragma unroll
            for (int lm = 0; lm < SlabMT; ++lm) {
                const int mt = mtOff + lm;
                scratch[s][lm][warp][lane] = {sum[s][mt][0], sum[s][mt][1], sum[s][mt][2], sum[s][mt][3]};
            }
        }
        __syncthreads();

        constexpr int totalTasks = SubsW * SlabMT;
        for (int task = warp; task < totalTasks; task += KW) {
            const int s = task / SlabMT;
            const int lm = task - s * SlabMT;
            const int mt = mtOff + lm;
            const int feat0 = PackedSingle ?
                (baseRow & ~63) + subBase * 16 + weightGroup :
                baseRow + s * 16 + g;
            const int feat1 = feat0 + 8;
            if (feat0 >= k) continue;

            float4 v = scratch[s][lm][0][lane];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 tmp = scratch[s][lm][w][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }

            const int token0 = rowBase + mt * 8 + t * 2;
            auto emit = [&](int tokIdx, int featIdx, float val) {
                if constexpr (FuseGdnGates) {
                    if (job == 2) {
                        output[size_t(tokIdx) * k + featIdx] = ApplyGdnBetaGate(val);
                        return;
                    }
                    if (job == 3) {
                        output[size_t(tokIdx) * k + featIdx] =
                            ApplyGdnAlphaGate(val, __ldg(aLog + featIdx), __ldg(dtBias + featIdx));
                        return;
                    }
                }
                output[size_t(tokIdx) * k + featIdx] = __float2half_rn(val);
            };
            if (token0 < n) {
                emit(token0, feat0, v.x);
                if (feat1 < k) emit(token0, feat1, v.z);
            }
            if (token0 + 1 < n) {
                emit(token0 + 1, feat0, v.y);
                if (feat1 < k) emit(token0 + 1, feat1, v.w);
            }
        }
    }
#else
    (void)x; (void)spec; (void)aLog; (void)dtBias; (void)n; (void)m;
#endif
}

// Standalone GDN A/B narrow projection merge (+ optional fused gates)
struct Fp8GdnAbSpec {
    const void *w[2];      // [0] = beta, [1] = alpha
    const float *scales[2];
    half *out[2];
    int k[2];
    int blockK[2];
    int isMarlin[2];
    int tileOff[3];
};

// Small-row Split-K kernel (rows <= 32): saturates all SMs on narrow k=16/32 projections.
template <int KW, int MTiles, int SplitK>
__global__ __launch_bounds__(KW * 32)
void Fp8GdnAbSplitKPartialsKernel(
    const half *__restrict__ x, Fp8GdnAbSpec spec,
    float *__restrict__ partials, int n, int m, int totalCols)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int tileId = blockIdx.x;
    const int sk = blockIdx.y;
    const int job = (tileId >= spec.tileOff[1]) ? 1 : 0;
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const int k = spec.k[job];
    if (baseRow >= k) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;

    const int numKBlocks = m >> 7;
    const int kbStart = (numKBlocks * sk) / SplitK;
    const int kbEnd = (numKBlocks * (sk + 1)) / SplitK;
    const float *scales = spec.scales[job];
    const int scaleRowOff = (baseRow / spec.blockK[job]) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(mt * 8 + g, n - 1);
    }

    float sum[1][MTiles][4]{};
    if (spec.isMarlin[job]) {
        const uint32_t *wMarlin = static_cast<const uint32_t *>(spec.w[job]);
        const int nTiles = k >> 6;
        const int nTile = baseRow >> 6;
        const int subBase = (baseRow >> 4) & 3;
        for (int kb = kbStart + warp; kb < kbEnd; kb += KW) {
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[1][MTiles][4]{};
            DotMarlinBlock128Half<half, MTiles, 1>(
                wMarlin, nTiles, nTile, subBase, x, tok, m, kb, g, t, acc);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[0][mt][i] = fmaf(acc[0][mt][i], sc, sum[0][mt][i]);
            }
        }
    } else {
        const uint8_t *weight = static_cast<const uint8_t *>(spec.w[job]);
        const int r0 = baseRow + g;
        const int r1 = r0 + 8;
        const bool valid0[1] = {r0 < k};
        const bool valid1[1] = {r1 < k};
        const uint8_t *w0[1] = {weight + size_t(valid0[0] ? r0 : 0) * m};
        const uint8_t *w1[1] = {weight + size_t(valid1[0] ? r1 : 0) * m};
        for (int kb = kbStart + warp; kb < kbEnd; kb += KW) {
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[1][MTiles][4]{};
            DotRowMajorBlock128Half<half, MTiles, 1>(
                w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[0][mt][i] = fmaf(acc[0][mt][i], sc, sum[0][mt][i]);
            }
        }
    }

    const int colBase = (job == 0 ? 0 : spec.k[0]) + baseRow;
    if constexpr (KW == 1) {
        const int feat0 = baseRow + g;
        const int feat1 = feat0 + 8;
        if (feat0 < k) {
            const size_t plane = size_t(sk) * n * totalCols;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const int token0 = mt * 8 + t * 2;
                if (token0 < n) {
                    partials[plane + size_t(token0) * totalCols + colBase + g] = sum[0][mt][0];
                    if (feat1 < k) partials[plane + size_t(token0) * totalCols + colBase + g + 8] = sum[0][mt][2];
                }
                if (token0 + 1 < n) {
                    partials[plane + size_t(token0 + 1) * totalCols + colBase + g] = sum[0][mt][1];
                    if (feat1 < k) partials[plane + size_t(token0 + 1) * totalCols + colBase + g + 8] = sum[0][mt][3];
                }
            }
        }
    } else {
        __shared__ float4 scratch[MTiles][KW][32];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[mt][warp][lane] = {sum[0][mt][0], sum[0][mt][1], sum[0][mt][2], sum[0][mt][3]};
        }
        __syncthreads();
        for (int mt = warp; mt < MTiles; mt += KW) {
            const int feat0 = baseRow + g;
            const int feat1 = feat0 + 8;
            if (feat0 >= k) continue;
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 tmp = scratch[mt][w][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            const size_t plane = size_t(sk) * n * totalCols;
            const int token0 = mt * 8 + t * 2;
            if (token0 < n) {
                partials[plane + size_t(token0) * totalCols + colBase + g] = v.x;
                if (feat1 < k) partials[plane + size_t(token0) * totalCols + colBase + g + 8] = v.z;
            }
            if (token0 + 1 < n) {
                partials[plane + size_t(token0 + 1) * totalCols + colBase + g] = v.y;
                if (feat1 < k) partials[plane + size_t(token0 + 1) * totalCols + colBase + g + 8] = v.w;
            }
        }
    }
#else
    (void)x; (void)spec; (void)partials; (void)n; (void)m; (void)totalCols;
#endif
}

template <int SplitK, bool FuseGates>
__global__ __launch_bounds__(256)
void Fp8GdnAbSplitKFinishKernel(
    const float *__restrict__ partials,
    half *__restrict__ betaOut, half *__restrict__ alphaOut,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    int n, int kBeta, int kAlpha)
{
    const int totalCols = kBeta + kAlpha;
    const int total = n * totalCols;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float acc = partials[idx];
#pragma unroll
    for (int s = 1; s < SplitK; ++s) {
        acc += partials[size_t(s) * total + idx];
    }

    const int row = idx / totalCols;
    const int col = idx - row * totalCols;
    if (col < kBeta) {
        betaOut[size_t(row) * kBeta + col] = FuseGates ? ApplyGdnBetaGate(acc) : __float2half_rn(acc);
    } else {
        const int aCol = col - kBeta;
        alphaOut[size_t(row) * kAlpha + aCol] = FuseGates
            ? ApplyGdnAlphaGate(acc, __ldg(aLog + aCol), __ldg(dtBias + aCol))
            : __float2half_rn(acc);
    }
}

// Single-pass shared-input prefill / zero-workspace kernel for narrow GDN A/B (kBeta, kAlpha <= 32).
// One CTA reads input tile ONCE and computes BOTH beta and alpha (+ optional fused gates).
template <int KW, int MTiles, int BetaSubs, int AlphaSubs, bool FuseGates>
__global__ __launch_bounds__(KW * 32, KW == 8 ? 1 : 2)
void Fp8GdnAbJointKernel(
    const half *__restrict__ x, Fp8GdnAbSpec spec,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    int n, int m)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TotalSubs = BetaSubs + AlphaSubs;
    const int rowBase = blockIdx.x * (MTiles * 8);
    if (rowBase >= n) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;
    const int numKBlocks = m >> 7;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + g, n - 1);
    }

    const uint8_t *w0[TotalSubs], *w1[TotalSubs];
    bool valid0[TotalSubs], valid1[TotalSubs];
#pragma unroll
    for (int s = 0; s < TotalSubs; ++s) {
        const int job = (s < BetaSubs) ? 0 : 1;
        const int localSub = (s < BetaSubs) ? s : (s - BetaSubs);
        const int r0 = localSub * 16 + g;
        const int r1 = r0 + 8;
        const int k = spec.k[job];
        valid0[s] = (r0 < k);
        valid1[s] = (r1 < k);
        const uint8_t *baseW = static_cast<const uint8_t *>(spec.w[job]);
        w0[s] = baseW + size_t(valid0[s] ? r0 : 0) * m;
        w1[s] = baseW + size_t(valid1[s] ? r1 : 0) * m;
    }

    float sum[TotalSubs][MTiles][4]{};
    const float *scalesB = spec.scales[0];
    const float *scalesA = spec.scales[1];

    for (int kb = warp; kb < numKBlocks; kb += KW) {
        const float scB = __ldg(scalesB + kb) * scaleMult;
        const float scA = __ldg(scalesA + kb) * scaleMult;
        float acc[TotalSubs][MTiles][4]{};
        DotRowMajorBlock128Half<half, MTiles, TotalSubs>(
            w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
#pragma unroll
        for (int s = 0; s < TotalSubs; ++s) {
            const float sc = (s < BetaSubs) ? scB : scA;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
            }
        }
    }

    __shared__ float4 scratch[TotalSubs][MTiles][KW][32];
#pragma unroll
    for (int s = 0; s < TotalSubs; ++s) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[s][mt][warp][lane] = {sum[s][mt][0], sum[s][mt][1], sum[s][mt][2], sum[s][mt][3]};
        }
    }
    __syncthreads();

    constexpr int totalTasks = TotalSubs * MTiles;
    for (int task = warp; task < totalTasks; task += KW) {
        const int s = task / MTiles;
        const int mt = task - s * MTiles;
        const int job = (s < BetaSubs) ? 0 : 1;
        const int localSub = (s < BetaSubs) ? s : (s - BetaSubs);
        const int k = spec.k[job];
        const int feat0 = localSub * 16 + g;
        const int feat1 = feat0 + 8;
        if (feat0 >= k) continue;

        float4 v = scratch[s][mt][0][lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 tmp = scratch[s][mt][w][lane];
            v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
        }
        half *output = spec.out[job];
        const int token0 = rowBase + mt * 8 + t * 2;
        auto emit = [&](int tokIdx, int featIdx, float val) {
            if constexpr (FuseGates) {
                output[size_t(tokIdx) * k + featIdx] = (job == 0)
                    ? ApplyGdnBetaGate(val)
                    : ApplyGdnAlphaGate(val, __ldg(aLog + featIdx), __ldg(dtBias + featIdx));
            } else {
                output[size_t(tokIdx) * k + featIdx] = __float2half_rn(val);
            }
        };
        if (token0 < n) {
            emit(token0, feat0, v.x);
            if (feat1 < k) emit(token0, feat1, v.z);
        }
        if (token0 + 1 < n) {
            emit(token0 + 1, feat0, v.y);
            if (feat1 < k) emit(token0 + 1, feat1, v.w);
        }
    }
#else
    (void)x; (void)spec; (void)aLog; (void)dtBias; (void)n; (void)m;
#endif
}

// Portable SM75+ Fused GDN 4-way FP8 Projection + 4-tap Conv1D + SiLU
//         + history update / speculative rollback capture
struct Fp8GdnSeqConvSpecVal {
    static constexpr int MAX_REQS = 32;
    FastllmCudaGdnSeqConvItem items[MAX_REQS];
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ FastllmCudaGdnSeqConvItem Item(int i) const { return items[i]; }
};

struct Fp8GdnSeqConvSpecPtr {
    const FastllmCudaGdnSeqConvItem *items;
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ FastllmCudaGdnSeqConvItem Item(int i) const { return items[i]; }
};

template <int KW, int MTiles, bool HasMarlin, typename ConvSpecArg, bool Verify8 = false>
__global__ __launch_bounds__(KW * 32, Verify8 ? 8 : 2)
void Fp8Block128GdnFusedConvSeqKernel(
    const half *__restrict__ x, Fp8MultiSpec spec,
    const float *__restrict__ convWeight, ConvSpecArg convSpec,
    float *__restrict__ convOut, int n, int m)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (Verify8) { n = 8; m = 2048; }
    const int tileId = blockIdx.x;
    int job = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    }
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const int k = spec.k[job];
    if (baseRow >= k) return;

    const float *scales = spec.scales[job];
    half *output = spec.out[job];
    const int blockK = spec.blockK[job];
    const int isMarlin = HasMarlin ? spec.isMarlin[job] : 0;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;
    const int numKBlocks = m >> 7;
    const int scaleRowOff = (baseRow / blockK) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(mt * 8 + g, n - 1);
    }

    float sum[1][MTiles][4]{};
    if (isMarlin) {
        const uint32_t *wMarlin = static_cast<const uint32_t *>(spec.w[job]);
        const int nTiles = k >> 6;
        const int nTile = baseRow >> 6;
        const int subBase = (baseRow >> 4) & 3;
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[1][MTiles][4]{};
            DotMarlinBlock128Half<half, MTiles, 1>(
                wMarlin, nTiles, nTile, subBase, x, tok, m, kb, g, t, acc);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[0][mt][i] = fmaf(acc[0][mt][i], sc, sum[0][mt][i]);
            }
        }
    } else {
        const uint8_t *weight = static_cast<const uint8_t *>(spec.w[job]);
        const int r0 = baseRow + g;
        const int r1 = r0 + 8;
        const bool valid0[1] = {r0 < k};
        const bool valid1[1] = {r1 < k};
        const uint8_t *w0[1] = {weight + size_t(valid0[0] ? r0 : 0) * m};
        const uint8_t *w1[1] = {weight + size_t(valid1[0] ? r1 : 0) * m};
        if (!Verify8 && warp < numKBlocks) {
            if (valid0[0]) {
                PrefetchGlobalL1(w0[0] + warp * 128 + offset);
                PrefetchGlobalL1(w0[0] + warp * 128 + 64 + offset);
            }
            if (valid1[0]) {
                PrefetchGlobalL1(w1[0] + warp * 128 + offset);
                PrefetchGlobalL1(w1[0] + warp * 128 + 64 + offset);
            }
        }
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            if (!Verify8 && kb + KW < numKBlocks) {
                if (valid0[0]) {
                    PrefetchGlobalL1(w0[0] + (kb + KW) * 128 + offset);
                    PrefetchGlobalL1(w0[0] + (kb + KW) * 128 + 64 + offset);
                }
                if (valid1[0]) {
                    PrefetchGlobalL1(w1[0] + (kb + KW) * 128 + offset);
                    PrefetchGlobalL1(w1[0] + (kb + KW) * 128 + 64 + offset);
                }
            }
            const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
            float acc[1][MTiles][4]{};
            DotRowMajorBlock128Half<half, MTiles, 1, Verify8>(
                w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[0][mt][i] = fmaf(acc[0][mt][i], sc, sum[0][mt][i]);
            }
        }
    }

    __shared__ float4 scratch[MTiles][KW][32];
    __shared__ half sQkv[MTiles * 8][16];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[0][mt][0], sum[0][mt][1], sum[0][mt][2], sum[0][mt][3]};
    }
    __syncthreads();

    if (job == 0) {
        for (int mt = warp; mt < MTiles; mt += KW) {
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 tmp = scratch[mt][w][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            const int r0 = mt * 8 + t * 2;
            const int c0 = g;
            if (r0 < n) {
                sQkv[r0][c0] = __float2half_rn(v.x);
                sQkv[r0][c0 + 8] = __float2half_rn(v.z);
            }
            if (r0 + 1 < n) {
                sQkv[r0 + 1][c0] = __float2half_rn(v.y);
                sQkv[r0 + 1][c0 + 8] = __float2half_rn(v.w);
            }
        }
        __syncthreads();

        if constexpr (Verify8) {
            // One CTA owns all eight samples for 16 channels. Load the old
            // history before any thread publishes its replacement.
            static_assert(KW == 4 && MTiles == 1);
            const auto it = convSpec.Item(0);
            const int c = threadIdx.x & 15, step = threadIdx.x >> 4;
            const int ch = baseRow + c;
            float4 *history = reinterpret_cast<float4 *>(it.state) + ch;
            __shared__ float samples[12][16];
            if (step == 0) {
                const float4 prev = *history;
                samples[0][c] = prev.x; samples[1][c] = prev.y;
                samples[2][c] = prev.z; samples[3][c] = prev.w;
            }
            if (step < it.seqLen) {
                const half raw = sQkv[it.startRow + step][c];
                if (it.captureOut) static_cast<half *>(it.captureOut)[step * k + ch] = raw;
                samples[4 + step][c] = __half2float(raw);
            }
            __syncthreads();
            if (step >= it.seqLen) return;
            const float4 w = __ldg(reinterpret_cast<const float4 *>(convWeight) + ch);
            float v = fastllm::cuda_conv::Accumulate<half, false>(0.f, samples[step + 1][c], w.x);
            v = fastllm::cuda_conv::Accumulate<half, false>(v, samples[step + 2][c], w.y);
            v = fastllm::cuda_conv::Accumulate<half, false>(v, samples[step + 3][c], w.z);
            v = fastllm::cuda_conv::Accumulate<half, false>(v, samples[step + 4][c], w.w);
            convOut[(it.startRow + step) * k + ch] = fastllm::cuda_conv::SiluPromoted(v);
            if (step == 0) {
                const int nvalid = it.seqLen;
                *history = make_float4(samples[nvalid][c], samples[nvalid + 1][c],
                                       samples[nvalid + 2][c], samples[nvalid + 3][c]);
            }
            return;
        }
        const int reqCount = convSpec.Count();
        const int totalWork = reqCount * 16;
        for (int work = threadIdx.x; work < totalWork; work += KW * 32) {
            const int req = work >> 4;
            const int localCh = work & 15;
            const int ch = baseRow + localCh;
            if (ch >= k) continue;
            const FastllmCudaGdnSeqConvItem it = convSpec.Item(req);
            const int seqLen = it.seqLen;
            const int rowBase = it.startRow;
            if (seqLen <= 0 || !it.state || rowBase < 0 || rowBase + seqLen > n) continue;
            const float4 wv = reinterpret_cast<const float4 *>(convWeight)[ch];
            float4 *hPtr = reinterpret_cast<float4 *>(it.state) + ch;
            const float4 hv = *hPtr;
            float s0 = hv.x, s1 = hv.y, s2 = hv.z, s3 = hv.w;
            half *capBase = static_cast<half *>(it.captureOut);
            half *cap = capBase ? (capBase + ch) : nullptr;
            float *outBase = convOut + size_t(rowBase) * k + ch;
            for (int step = 0; step < seqLen; ++step) {
                const half raw = sQkv[rowBase + step][localCh];
                if (cap) cap[size_t(step) * k] = raw;
                const float d = __half2float(raw);
                float value = fastllm::cuda_conv::Accumulate<half, false>(0.f, s1, wv.x);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, s2, wv.y);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, s3, wv.z);
                value = fastllm::cuda_conv::Accumulate<half, false>(value, d, wv.w);
                outBase[size_t(step) * k] = fastllm::cuda_conv::SiluPromoted(value);
                s0 = s1; s1 = s2; s2 = s3; s3 = d;
            }
            *hPtr = make_float4(s0, s1, s2, s3);
        }
    } else {
        for (int mt = warp; mt < MTiles; mt += KW) {
            const int feat0 = baseRow + g;
            const int feat1 = feat0 + 8;
            if (feat0 >= k) continue;
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                const float4 tmp = scratch[mt][w][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            const int token0 = mt * 8 + t * 2;
            if (token0 < n) {
                output[size_t(token0) * k + feat0] = __float2half_rn(v.x);
                if (feat1 < k) output[size_t(token0) * k + feat1] = __float2half_rn(v.z);
            }
            if (token0 + 1 < n) {
                output[size_t(token0 + 1) * k + feat0] = __float2half_rn(v.y);
                if (feat1 < k) output[size_t(token0 + 1) * k + feat1] = __float2half_rn(v.w);
            }
        }
    }
#else
    (void)x; (void)spec; (void)convWeight; (void)convSpec; (void)convOut; (void)n; (void)m;
#endif
}

} // namespace

bool TryFastllmCudaFp8MultiLinear(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data *aLog, const Data *dtBias, bool *fusedGatesDone)
{
    if (fusedGatesDone) *fusedGatesDone = false;
    if (!Fp8FusedImageSupports()) return false;
    if (!weights || !outputs || count < 1 || count > 4 ||
        input.dataType != DataType::FLOAT16 || input.dims.empty()) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    const int m = input.dims.back();
    if (m < 128 || (m % 128) != 0 || !cuda::low_latency::DenseData(input, device)) {
        return false;
    }
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > 64) return false;
    const int n = static_cast<int>(n64);

    if (count == 1 && (n != 8 || m != 2048 || FastllmCudaRuntimeArch() != 75 ||
                       !weights[0] || weights[0]->dims != std::vector<int>({2048, 2048}))) return false;

    constexpr int subtiles = 2;
    constexpr int tileRows = 16 * subtiles;

    Fp8MultiSpec spec{};
    spec.count = count;
    spec.tileOff[0] = 0;
    bool anyMarlin = false;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || weights[i]->dims.size() != 2) return false;
        const int k = weights[i]->dims[0];
        bool isMarlin = false;
        if (k <= 0 || k > 65536 || !ValidBlock128Fp8Weight(*weights[i], device, m, k, isMarlin)) {
            return false;
        }
        if (outputs[i]->dataType != DataType::FLOAT16 ||
            !cuda::low_latency::DenseData(*outputs[i], device) ||
            outputs[i]->Count(0) != uint64_t(n) * k ||
            cuda::low_latency::DataOverlap(*outputs[i], input) ||
            cuda::low_latency::DataOverlap(*outputs[i], *weights[i])) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (cuda::low_latency::DataOverlap(*outputs[i], *outputs[j])) return false;
        }
        const float *sc = FastllmCudaBlockFp8Scales(*weights[i]);
        if (!sc) return false;
        spec.w[i] = weights[i]->cudaData;
        spec.scales[i] = sc;
        spec.out[i] = static_cast<half *>(outputs[i]->cudaData);
        spec.k[i] = k;
        spec.blockK[i] = weights[i]->blockK;
        spec.isMarlin[i] = isMarlin ? 1 : 0;
        spec.tileOff[i + 1] = spec.tileOff[i] + (k + tileRows - 1) / tileRows;
        anyMarlin = anyMarlin || isMarlin;
    }

    if (spec.tileOff[count] <= 0 || spec.tileOff[count] > 65535) return false;

    const bool fuseGates = (count == 4 && aLog && dtBias && fusedGatesDone &&
                            spec.k[2] == spec.k[3] &&
                            aLog->dataType == DataType::FLOAT32 && dtBias->dataType == DataType::FLOAT32 &&
                            cuda::low_latency::DenseData(*aLog, device) &&
                            cuda::low_latency::DenseData(*dtBias, device) &&
                            aLog->Count(0) == uint64_t(spec.k[3]) &&
                            dtBias->Count(0) == uint64_t(spec.k[3]));
    const float *aLogPtr = fuseGates ? static_cast<const float *>(aLog->cudaData) : nullptr;
    const float *dtBiasPtr = fuseGates ? static_cast<const float *>(dtBias->cudaData) : nullptr;

    cudaStream_t stream = cudaStreamPerThread;
    if (count == 1) {
        if (!anyMarlin) return false;
        // 16 columns per CTA, one 128-wide K group per warp.
        Fp8Block128MultiLinearKernel<16, 1, 1, true, false, true, true>
            <<<dim3(1, spec.k[0] / 16), 512, 0, stream>>>(
                static_cast<const half *>(input.cudaData), spec, nullptr, nullptr, n, m);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    auto dispatchKernel = [&](auto mtTag, auto marlinTag, auto fuseTag) -> bool {
        constexpr int MT = decltype(mtTag)::value;
        constexpr bool HM = decltype(marlinTag)::value;
        constexpr bool FG = decltype(fuseTag)::value;
        const dim3 grid((n + MT * 8 - 1) / (MT * 8), spec.tileOff[count]);
        if constexpr (!HM && !FG) {
            // Reserve L1 for activations when the weight tiles are read only once.
            if (n <= 32 && m == 2048 && FastllmCudaRuntimeArch() == 75) {
                // For one row tile, halve the per-warp weight footprint. Keep the same
                // four-way K reduction, including for narrow side projections.
                if constexpr (MT == 1) {
                    if (n == 8 && spec.tileOff[count] >= 128 && FastllmCudaGraphIsCapturingFast()) {
                        for (int j = 0; j < count; ++j)
                            spec.tileOff[j + 1] = spec.tileOff[j] + (spec.k[j] + 15) / 16;
                        Fp8Block128MultiLinearKernel<4, 1, 1, false, false, true>
                            <<<dim3(1, spec.tileOff[count]), 128, 0, stream>>>(
                                static_cast<const half *>(input.cudaData), spec, nullptr, nullptr, n, m);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
                Fp8Block128MultiLinearKernel<4, MT, subtiles, false, false, true><<<grid, 128, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), spec, nullptr, nullptr, n, m);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        Fp8Block128MultiLinearKernel<4, MT, subtiles, HM, FG><<<grid, 128, 0, stream>>>(
            static_cast<const half *>(input.cudaData), spec, aLogPtr, dtBiasPtr, n, m);
        const bool ok = cudaGetLastError() == cudaSuccess;
        if (ok && FG && fusedGatesDone) *fusedGatesDone = true;
        return ok;
    };
    auto dispatchFuse = [&](auto mtTag, auto marlinTag) -> bool {
        if (fuseGates) return dispatchKernel(mtTag, marlinTag, std::true_type{});
        return dispatchKernel(mtTag, marlinTag, std::false_type{});
    };
    auto dispatchMarlin = [&](auto mtTag) -> bool {
        if (anyMarlin) return dispatchFuse(mtTag, std::true_type{});
        return dispatchFuse(mtTag, std::false_type{});
    };

    if (n <= 8) return dispatchMarlin(std::integral_constant<int, 1>{});
    if (n <= 16) return dispatchMarlin(std::integral_constant<int, 2>{});
    return dispatchMarlin(std::integral_constant<int, 4>{});
}

bool TryFastllmCudaFp8GdnProjAb(
    const Data &input, Data &betaWeight, Data &alphaWeight,
    Data &betaOut, Data &alphaOut,
    const Data *aLog, const Data *dtBias, bool *fusedGatesDone)
{
    if (fusedGatesDone) *fusedGatesDone = false;
    const auto &devices = input.dataDeviceIds;
    if (devices.size() != 1 || input.dataType != DataType::FLOAT16 || input.dims.size() < 2) return false;
    CudaDeviceScope scope(devices);
    if (!Fp8FusedImageSupports()) return false;
    const int device = devices.front();
    if (device != FastllmCudaGetDevice() || !cuda::low_latency::DenseData(input, device)) {
        return false;
    }
    const int m = input.dims.back();
    if (m < 128 || (m % 128) != 0) return false;
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > 65535) return false;
    const int n = static_cast<int>(n64);

    if (betaWeight.dims.size() != 2 || alphaWeight.dims.size() != 2 ||
        betaWeight.dims[1] != m || alphaWeight.dims[1] != m) {
        return false;
    }
    const int kB = betaWeight.dims[0];
    const int kA = alphaWeight.dims[0];
    if (kB <= 0 || kA <= 0 || kB > 128 || kA > 128) return false;

    bool marlinB = false, marlinA = false;
    if (!ValidBlock128Fp8Weight(betaWeight, device, m, kB, marlinB) ||
        !ValidBlock128Fp8Weight(alphaWeight, device, m, kA, marlinA)) {
        return false;
    }
    if (betaOut.isFake || betaOut.multiDeviceData || alphaOut.isFake || alphaOut.multiDeviceData ||
        &betaOut == &alphaOut) {
        return false;
    }
    for (const Data *out : std::initializer_list<const Data *>{&betaOut, &alphaOut}) {
        for (const Data *in : std::initializer_list<const Data *>{&input, &betaWeight, &alphaWeight}) {
            if (cuda::low_latency::DataOverlap(*out, *in)) return false;
        }
    }
    if (cuda::low_latency::DataOverlap(betaOut, alphaOut)) return false;

    const float *scB = FastllmCudaBlockFp8Scales(betaWeight);
    const float *scA = FastllmCudaBlockFp8Scales(alphaWeight);
    if (!scB || !scA) return false;

    auto dimsB = input.dims; dimsB.back() = kB;
    auto dimsA = input.dims; dimsA.back() = kA;
    if (!qwen4::PrepareOutput(betaOut, DataType::FLOAT16, dimsB, device) ||
        !qwen4::PrepareOutput(alphaOut, DataType::FLOAT16, dimsA, device)) {
        return false;
    }

    const bool fuseGates = (aLog && dtBias && fusedGatesDone && kB == kA &&
                            aLog->dataType == DataType::FLOAT32 && dtBias->dataType == DataType::FLOAT32 &&
                            cuda::low_latency::DenseData(*aLog, device) &&
                            cuda::low_latency::DenseData(*dtBias, device) &&
                            aLog->Count(0) == uint64_t(kA) && dtBias->Count(0) == uint64_t(kA));
    const float *aLogPtr = fuseGates ? static_cast<const float *>(aLog->cudaData) : nullptr;
    const float *dtBiasPtr = fuseGates ? static_cast<const float *>(dtBias->cudaData) : nullptr;

    Fp8GdnAbSpec spec{};
    spec.w[0] = betaWeight.cudaData; spec.w[1] = alphaWeight.cudaData;
    spec.scales[0] = scB;            spec.scales[1] = scA;
    spec.out[0] = static_cast<half *>(betaOut.cudaData);
    spec.out[1] = static_cast<half *>(alphaOut.cudaData);
    spec.k[0] = kB;                  spec.k[1] = kA;
    spec.blockK[0] = betaWeight.blockK; spec.blockK[1] = alphaWeight.blockK;
    spec.isMarlin[0] = marlinB ? 1 : 0; spec.isMarlin[1] = marlinA ? 1 : 0;
    spec.tileOff[0] = 0;
    spec.tileOff[1] = (kB + 15) / 16;
    spec.tileOff[2] = spec.tileOff[1] + (kA + 15) / 16;

    cudaStream_t stream = cudaStreamPerThread;
    const int numKBlocks = m >> 7;

    // Regime A: Small rows (n <= 32) use Split-K to saturate SMs on narrow k=16/32 weights.
    if (n <= 32 && numKBlocks >= 8) {
        const int splitK = (numKBlocks >= 16) ? 16 : 8;
        const int totalCols = kB + kA;
        fastllm_sm75::SplitPartials partials;
        if (partials.Allocate(size_t(splitK) * n * totalCols)) {
            auto launchSplit = [&](auto mtTag, auto skTag) -> bool {
                constexpr int MT = decltype(mtTag)::value;
                constexpr int SK = decltype(skTag)::value;
                constexpr int KW = (SK == 16) ? 1 : 2;
                const dim3 grid(spec.tileOff[2], SK);
                Fp8GdnAbSplitKPartialsKernel<KW, MT, SK><<<grid, KW * 32, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), spec, partials.Get(), n, m, totalCols);
                const int total = n * totalCols;
                if (fuseGates) {
                    Fp8GdnAbSplitKFinishKernel<SK, true><<<(total + 255) / 256, 256, 0, stream>>>(
                        partials.Get(), spec.out[0], spec.out[1], aLogPtr, dtBiasPtr, n, kB, kA);
                } else {
                    Fp8GdnAbSplitKFinishKernel<SK, false><<<(total + 255) / 256, 256, 0, stream>>>(
                        partials.Get(), spec.out[0], spec.out[1], nullptr, nullptr, n, kB, kA);
                }
                const bool ok = cudaGetLastError() == cudaSuccess;
                if (ok && fuseGates && fusedGatesDone) *fusedGatesDone = true;
                return ok;
            };
            auto launchMt = [&](auto skTag) -> bool {
                if (n <= 8) return launchSplit(std::integral_constant<int, 1>{}, skTag);
                if (n <= 16) return launchSplit(std::integral_constant<int, 2>{}, skTag);
                return launchSplit(std::integral_constant<int, 4>{}, skTag);
            };
            return (splitK == 16) ? launchMt(std::integral_constant<int, 16>{})
                                  : launchMt(std::integral_constant<int, 8>{});
        }
    }

    // Regime B: Zero-workspace single-pass joint kernel for row-major narrow A/B (prefill or capture fallback).
    if (!marlinB && !marlinA && kB <= 32 && kA <= 32) {
        auto launchJoint = [&](auto kwTag, auto mtTag, auto bSubsTag, auto aSubsTag) -> bool {
            constexpr int KW = decltype(kwTag)::value;
            constexpr int MT = decltype(mtTag)::value;
            constexpr int BS = decltype(bSubsTag)::value;
            constexpr int AS = decltype(aSubsTag)::value;
            const dim3 grid((n + MT * 8 - 1) / (MT * 8));
            if (fuseGates) {
                Fp8GdnAbJointKernel<KW, MT, BS, AS, true><<<grid, KW * 32, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), spec, aLogPtr, dtBiasPtr, n, m);
            } else {
                Fp8GdnAbJointKernel<KW, MT, BS, AS, false><<<grid, KW * 32, 0, stream>>>(
                    static_cast<const half *>(input.cudaData), spec, nullptr, nullptr, n, m);
            }
            const bool ok = cudaGetLastError() == cudaSuccess;
            if (ok && fuseGates && fusedGatesDone) *fusedGatesDone = true;
            return ok;
        };
        if (kB <= 16 && kA <= 16) {
            if (n <= 8) return launchJoint(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{},
                                           std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            if (n <= 16) return launchJoint(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{},
                                            std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            return launchJoint(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                               std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        }
        if (n <= 8) return launchJoint(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{},
                                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        return launchJoint(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                           std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }

    // General fallback for wider k (33..128) or Marlin-packed A/B: tile over both outputs and rows.
    Fp8MultiSpec mspec{};
    mspec.count = 2;
    mspec.w[0] = betaWeight.cudaData;  mspec.w[1] = alphaWeight.cudaData;
    mspec.scales[0] = scB;             mspec.scales[1] = scA;
    mspec.out[0] = spec.out[0];        mspec.out[1] = spec.out[1];
    mspec.k[0] = kB;                   mspec.k[1] = kA;
    mspec.blockK[0] = betaWeight.blockK; mspec.blockK[1] = alphaWeight.blockK;
    mspec.isMarlin[0] = marlinB ? 1 : 0; mspec.isMarlin[1] = marlinA ? 1 : 0;
    mspec.tileOff[0] = 0;
    mspec.tileOff[1] = (kB + 15) / 16;
    mspec.tileOff[2] = mspec.tileOff[1] + (kA + 15) / 16;
    const dim3 grid(mspec.tileOff[2], (n + 31) / 32);
    if (marlinB || marlinA) {
        Fp8Block128MultiLinearKernel<4, 4, 1, true, false><<<grid, 128, 0, stream>>>(
            static_cast<const half *>(input.cudaData), mspec, nullptr, nullptr, n, m);
    } else {
        Fp8Block128MultiLinearKernel<4, 4, 1, false, false><<<grid, 128, 0, stream>>>(
            static_cast<const half *>(input.cudaData), mspec, nullptr, nullptr, n, m);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool TryFastllmCudaFp8GdnFusedConvSeq(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
    Data &convOutput, const void *indirectSpec, int indirectCount)
{
    if (!Fp8FusedImageSupports()) return false;
    if (count != 4 || !weights || !outputs || input.dataType != DataType::FLOAT16 ||
        input.dims.size() != 3 || input.dims[0] != 1) {
        return false;
    }
    const int n = input.dims[1];
    const int m = input.dims[2];
    if (n < 1 || n > 32 || m < 128 || (m % 128) != 0) return false;
    const int reqCount = indirectSpec ? indirectCount : int(items.size());
    if (reqCount < 1 || reqCount > Fp8GdnSeqConvSpecVal::MAX_REQS) return false;

    const int device = FastllmCudaGetDevice();
    if (!cuda::low_latency::DenseData(input, device)) return false;

    Fp8MultiSpec spec{};
    spec.count = 4;
    spec.tileOff[0] = 0;
    bool anyMarlin = false;
    for (int i = 0; i < 4; ++i) {
        if (!weights[i] || weights[i]->dims.size() != 2) return false;
        const int k = weights[i]->dims[0];
        bool isMarlin = false;
        if (k <= 0 || k > 65536 || !ValidBlock128Fp8Weight(*weights[i], device, m, k, isMarlin)) {
            return false;
        }
        const float *sc = FastllmCudaBlockFp8Scales(*weights[i]);
        if (!sc) return false;
        spec.w[i] = weights[i]->cudaData;
        spec.scales[i] = sc;
        spec.k[i] = k;
        spec.blockK[i] = weights[i]->blockK;
        spec.isMarlin[i] = isMarlin ? 1 : 0;
        spec.tileOff[i + 1] = spec.tileOff[i] + (k + 15) / 16;
        anyMarlin = anyMarlin || isMarlin;
        if (i > 0) {
            if (!outputs[i] || outputs[i]->dataType != DataType::FLOAT16 ||
                !cuda::low_latency::DenseData(*outputs[i], device) ||
                outputs[i]->Count(0) != uint64_t(n) * k ||
                cuda::low_latency::DataOverlap(*outputs[i], input) ||
                cuda::low_latency::DataOverlap(*outputs[i], *weights[i])) {
                return false;
            }
            for (int j = 1; j < i; ++j) {
                if (cuda::low_latency::DataOverlap(*outputs[i], *outputs[j])) return false;
            }
            spec.out[i] = static_cast<half *>(outputs[i]->cudaData);
        } else {
            spec.out[0] = nullptr;
        }
    }

    const int channels = spec.k[0];
    if (convWeight.dataType != DataType::FLOAT32 || !cuda::low_latency::DenseData(convWeight, device) ||
        convWeight.Count(0) != uint64_t(channels) * 4 ||
        convOutput.dataType != DataType::FLOAT32 || !cuda::low_latency::DenseData(convOutput, device) ||
        convOutput.Count(0) != uint64_t(n) * channels ||
        cuda::low_latency::DataOverlap(convOutput, input)) {
        return false;
    }
    for (int i = 1; i < 4; ++i) {
        if (cuda::low_latency::DataOverlap(convOutput, *outputs[i])) return false;
    }

    Fp8GdnSeqConvSpecVal directSpec{};
    if (!indirectSpec) {
        directSpec.count = reqCount;
        for (int i = 0; i < reqCount; ++i) {
            const auto &it = items[i];
            if (!it.state || !AlignedBytes(it.state, 16) || it.seqLen <= 0 ||
                it.startRow < 0 || it.startRow + it.seqLen > n) {
                return false;
            }
            for (int j = 0; j < i; ++j) {
                if (it.state == items[j].state) return false;
            }
            directSpec.items[i] = it;
        }
    }

    cudaStream_t stream = cudaStreamPerThread;
    if (indirectSpec && reqCount == 1 && n == 8 && m == 2048 && !anyMarlin &&
        channels % 16 == 0 && FastllmCudaRuntimeArch() == 75) {
        Fp8GdnSeqConvSpecPtr specPtr{static_cast<const FastllmCudaGdnSeqConvItem *>(indirectSpec), 1};
        Fp8Block128GdnFusedConvSeqKernel<4, 1, false, Fp8GdnSeqConvSpecPtr, true>
            <<<spec.tileOff[4], 128, 0, stream>>>(static_cast<const half *>(input.cudaData), spec,
                static_cast<const float *>(convWeight.cudaData), specPtr,
                static_cast<float *>(convOutput.cudaData), n, m);
        return cudaGetLastError() == cudaSuccess;
    }
    auto launchSpec = [&](auto convArg) -> bool {
        using CArg = decltype(convArg);
        auto launchMt = [&](auto mtTag, auto marlinTag) -> bool {
            constexpr int MT = decltype(mtTag)::value;
            constexpr bool HM = decltype(marlinTag)::value;
            Fp8Block128GdnFusedConvSeqKernel<4, MT, HM, CArg><<<dim3(spec.tileOff[4]), dim3(128), 0, stream>>>(
                static_cast<const half *>(input.cudaData), spec,
                static_cast<const float *>(convWeight.cudaData), convArg,
                static_cast<float *>(convOutput.cudaData), n, m);
            return cudaGetLastError() == cudaSuccess;
        };
        auto dispatchMarlin = [&](auto mtTag) -> bool {
            if (anyMarlin) return launchMt(mtTag, std::true_type{});
            return launchMt(mtTag, std::false_type{});
        };
        if (n <= 8) return dispatchMarlin(std::integral_constant<int, 1>{});
        if (n <= 16) return dispatchMarlin(std::integral_constant<int, 2>{});
        return dispatchMarlin(std::integral_constant<int, 4>{});
    };

    if (indirectSpec) {
        return launchSpec(Fp8GdnSeqConvSpecPtr{
            static_cast<const FastllmCudaGdnSeqConvItem *>(indirectSpec), reqCount});
    }
    return launchSpec(directSpec);
}

} // namespace fastllm
