#include "../models/qwen4-kernel-image.cuh"
#include "devices/cuda/fastllm-mma16816.cuh"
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

__device__ __forceinline__ float DFlashFastExp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint16_t DFlashFloatToBf16BitsRne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void DFlashMma884(
        float acc[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

// Warp-Local Zero-CTA-Sync Volta Mma884 DFlash Graph Attention (heads=16, kvHeads=8, rows<=8, D=128).
// Adaptive inside fixed CUDA Graph: totalTiles <= 16 runs single-pass directly on split 0 (zero partials/atomic/merge);
// longer contexts use all 5 splits across 80 CTAs (1 CTA/SM, -61 us at ctx=550 vs SimtGraphAttentionTiled!).
template <int Warps = 8, int kSplits = 5>
__global__ __launch_bounds__(Warps * 32)
void Sm70DFlashMmaAttn128(
        const half * __restrict__ q,
        const FastllmDFlashKvView * __restrict__ cache,
        float * __restrict__ partials,
        int * __restrict__ counters,
        __nv_bfloat16 * __restrict__ out,
        int heads, int kvHeads, int rows, int active, int window, float scale, bool asHalf) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    auto encode = [=](float x) {
        const half y = __float2half_rn(x);
        return asHalf ? __half_as_ushort(y) : DFlashFloatToBf16BitsRne(__half2float(y));
    };
    constexpr float kLog2E = 1.4426950408889634f;
    const int head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    const int qp = lane & 3;
    const int rLane = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int rLane = (lane & 3) | ((lane & 16) >> 2);
#endif
    const auto view = cache[blockIdx.z];
    out += size_t(blockIdx.z) * rows * heads * 128;
    partials += size_t(blockIdx.z) * heads * kSplits * 1040;
    counters += blockIdx.z * heads;
    const int kvHead = head / (heads / kvHeads);
    const int minFirst = max(0, view.tokens - window + 1);
    const int end = view.tokens + active;
    const int totalTiles = (end > minFirst) ? ((end - minFirst + 7) >> 3) : 0;
    const bool singlePass = (totalTiles <= 16);
    if (singlePass && split > 0) return;

    const int tileBegin = singlePass ? 0 : (totalTiles * split) / kSplits;
    const int tileEnd   = singlePass ? totalTiles : (totalTiles * (split + 1)) / kSplits;
    const float scaleLog2 = scale * kLog2E;

    __shared__ float sM[Warps][8];
    __shared__ float sL[Warps][8];
    __shared__ float sAlpha[Warps][8];
    __shared__ alignas(16) union {
        struct {
            half sP[Warps][8][8];
            half sV[Warps][8][136];
            float sScore[Warps][8][8];
        } loop;
        float sOut[Warps][8][128];
        struct {
            float sW[8][kSplits];
            float sInvDen[8];
        } merge;
    } sm;

    constexpr int kSplitStride = 1040;
    float *myBase = partials + (size_t(head) * kSplits + split) * kSplitStride;

    if (tileBegin < tileEnd) {
        const half *kH = static_cast<const half *>(view.key) + size_t(kvHead) * view.keyStride;
        const half *vH = static_cast<const half *>(view.value) + size_t(kvHead) * view.valueStride;
        const half *qRow = q + ((size_t(head) * gridDim.z + blockIdx.z) * rows + rLane) * 128 + qp * 32;
        const uint4 q0 = (rLane < rows) ? __ldg(reinterpret_cast<const uint4 *>(qRow + 0))  : make_uint4(0,0,0,0);
        const uint4 q1 = (rLane < rows) ? __ldg(reinterpret_cast<const uint4 *>(qRow + 8))  : make_uint4(0,0,0,0);
        const uint4 q2 = (rLane < rows) ? __ldg(reinterpret_cast<const uint4 *>(qRow + 16)) : make_uint4(0,0,0,0);
        const uint4 q3 = (rLane < rows) ? __ldg(reinterpret_cast<const uint4 *>(qRow + 24)) : make_uint4(0,0,0,0);

        if (lane < 8) { sM[warp][lane] = -CUDART_INF_F; sL[warp][lane] = 0.f; }
        __syncwarp();

        float accO[4][8] = {};
        for (int tile = tileBegin + warp; tile < tileEnd; tile += Warps) {
            const int tBase = minFirst + tile * 8;
            const int tRow = tBase + rLane;
            const bool okK = (tRow < end);
            const half *kRow = kH + size_t(tRow) * 128 + qp * 32;
            const uint4 k0 = okK ? __ldg(reinterpret_cast<const uint4 *>(kRow + 0))  : make_uint4(0,0,0,0);
            const uint4 k1 = okK ? __ldg(reinterpret_cast<const uint4 *>(kRow + 8))  : make_uint4(0,0,0,0);
            const uint4 k2 = okK ? __ldg(reinterpret_cast<const uint4 *>(kRow + 16)) : make_uint4(0,0,0,0);
            const uint4 k3 = okK ? __ldg(reinterpret_cast<const uint4 *>(kRow + 24)) : make_uint4(0,0,0,0);

            const int vTok = lane >> 2;
            const int vSeg = (lane & 3) * 32;
            const bool okV = (tBase + vTok < end);
            const half *vSrc = vH + size_t(tBase + vTok) * 128 + vSeg;
            const uint4 v0 = okV ? __ldg(reinterpret_cast<const uint4 *>(vSrc + 0))  : make_uint4(0,0,0,0);
            const uint4 v1 = okV ? __ldg(reinterpret_cast<const uint4 *>(vSrc + 8))  : make_uint4(0,0,0,0);
            const uint4 v2 = okV ? __ldg(reinterpret_cast<const uint4 *>(vSrc + 16)) : make_uint4(0,0,0,0);
            const uint4 v3 = okV ? __ldg(reinterpret_cast<const uint4 *>(vSrc + 24)) : make_uint4(0,0,0,0);

            float sAcc[8] = {};
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
            fastllm::mma16816::mma(sAcc,k0.x,0,k0.y,0,q0.x,q0.y);
            fastllm::mma16816::mma(sAcc,k0.z,0,k0.w,0,q0.z,q0.w);
            fastllm::mma16816::mma(sAcc,k1.x,0,k1.y,0,q1.x,q1.y);
            fastllm::mma16816::mma(sAcc,k1.z,0,k1.w,0,q1.z,q1.w);
            fastllm::mma16816::mma(sAcc,k2.x,0,k2.y,0,q2.x,q2.y);
            fastllm::mma16816::mma(sAcc,k2.z,0,k2.w,0,q2.z,q2.w);
            fastllm::mma16816::mma(sAcc,k3.x,0,k3.y,0,q3.x,q3.y);
            fastllm::mma16816::mma(sAcc,k3.z,0,k3.w,0,q3.z,q3.w);
#else
            DFlashMma884(sAcc, q0.x, q0.y, k0.x, k0.y); DFlashMma884(sAcc, q0.z, q0.w, k0.z, k0.w);
            DFlashMma884(sAcc, q1.x, q1.y, k1.x, k1.y); DFlashMma884(sAcc, q1.z, q1.w, k1.z, k1.w);
            DFlashMma884(sAcc, q2.x, q2.y, k2.x, k2.y); DFlashMma884(sAcc, q2.z, q2.w, k2.z, k2.w);
            DFlashMma884(sAcc, q3.x, q3.y, k3.x, k3.y); DFlashMma884(sAcc, q3.z, q3.w, k3.z, k3.w);
#endif

            *reinterpret_cast<uint4 *>(&sm.loop.sV[warp][vTok][vSeg + 0])  = v0;
            *reinterpret_cast<uint4 *>(&sm.loop.sV[warp][vTok][vSeg + 8])  = v1;
            *reinterpret_cast<uint4 *>(&sm.loop.sV[warp][vTok][vSeg + 16]) = v2;
            *reinterpret_cast<uint4 *>(&sm.loop.sV[warp][vTok][vSeg + 24]) = v3;

#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
            sm.loop.sScore[warp][2*qp][rLane] = sAcc[0] * scaleLog2;
            sm.loop.sScore[warp][2*qp+1][rLane] = sAcc[1] * scaleLog2;
#else
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sAcc[i] += __shfl_xor_sync(0xffffffffu, sAcc[i], 4);
                sAcc[i] += __shfl_xor_sync(0xffffffffu, sAcc[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                    sm.loop.sScore[warp][rr][cc] = sAcc[i] * scaleLog2;
                }
            }
#endif
            __syncwarp();

#pragma unroll
            for (int pHalf = 0; pHalf < 2; ++pHalf) {
                const int r = pHalf * 4 + (lane >> 3);
                const int k = lane & 7;
                const int tIdx = tBase + k;
                const int rFirst = max(0, view.tokens + r - window + 1);
                const bool vld = (r < rows) && (tIdx >= rFirst) && (tIdx < end);
                const float sc = vld ? sm.loop.sScore[warp][r][k] : -CUDART_INF_F;
                float mTile = sc;
                mTile = fmaxf(mTile, __shfl_xor_sync(0xffffffffu, mTile, 1));
                mTile = fmaxf(mTile, __shfl_xor_sync(0xffffffffu, mTile, 2));
                mTile = fmaxf(mTile, __shfl_xor_sync(0xffffffffu, mTile, 4));
                const float mPrev = sM[warp][r];
                const float mNew = fmaxf(mPrev, mTile);
                const float alpha = (mPrev == -CUDART_INF_F || mNew == -CUDART_INF_F) ? 0.f : DFlashFastExp2(mPrev - mNew);
                const float pv = (vld && mNew != -CUDART_INF_F) ? DFlashFastExp2(sc - mNew) : 0.f;
                sm.loop.sP[warp][r][k] = __float2half_rn(pv);
                float lTile = pv;
                lTile += __shfl_xor_sync(0xffffffffu, lTile, 1);
                lTile += __shfl_xor_sync(0xffffffffu, lTile, 2);
                lTile += __shfl_xor_sync(0xffffffffu, lTile, 4);
                if (k == 0) {
                    sAlpha[warp][r] = alpha;
                    sL[warp][r] = fmaf(sL[warp][r], alpha, lTile);
                    sM[warp][r] = mNew;
                }
            }
            __syncwarp();

#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
            const unsigned prob = *reinterpret_cast<const unsigned *>(&sm.loop.sP[warp][rLane][2*qp]);
#pragma unroll
            for (int nt=0; nt<8; ++nt) {
                const int c = nt*16 + rLane;
                const half *v = &sm.loop.sV[warp][qp*2][c];
                const half2 a = __halves2half2(v[0],v[136]);
                const half2 b = __halves2half2(v[8],v[144]);
                float *d = &accO[nt/2][(nt&1)*4];
#pragma unroll
                for(int i=0;i<4;i++) d[i] *= sAlpha[warp][2*qp+(i&1)];
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                    : "r"(*reinterpret_cast<const unsigned *>(&a)), "r"(*reinterpret_cast<const unsigned *>(&b)), "r"(prob));
            }
#else
            const uint4 pReg = *reinterpret_cast<const uint4 *>(&sm.loop.sP[warp][rLane][0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const float al = sAlpha[warp][rr];
                accO[0][i] *= al; accO[1][i] *= al; accO[2][i] *= al; accO[3][i] *= al;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dCol = nt * 32 + qp * 8 + rLane;
                const half2 vb0 = __halves2half2(sm.loop.sV[warp][0][dCol], sm.loop.sV[warp][1][dCol]);
                const half2 vb1 = __halves2half2(sm.loop.sV[warp][2][dCol], sm.loop.sV[warp][3][dCol]);
                const half2 vb2 = __halves2half2(sm.loop.sV[warp][4][dCol], sm.loop.sV[warp][5][dCol]);
                const half2 vb3 = __halves2half2(sm.loop.sV[warp][6][dCol], sm.loop.sV[warp][7][dCol]);
                DFlashMma884(accO[nt], pReg.x, pReg.y, *reinterpret_cast<const uint32_t *>(&vb0), *reinterpret_cast<const uint32_t *>(&vb1));
                DFlashMma884(accO[nt], pReg.z, pReg.w, *reinterpret_cast<const uint32_t *>(&vb2), *reinterpret_cast<const uint32_t *>(&vb3));
            }
#endif
            __syncwarp();
        }
        __syncthreads();

        float mCta[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float mx = sM[0][r];
#pragma unroll
            for (int w = 1; w < Warps; ++w) mx = fmaxf(mx, sM[w][r]);
            mCta[r] = mx;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
                const int rr = qp*2 + (i&1);
                const int cc = nt*32 + (i>>1)*8 + rLane;
#else
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = nt * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
#endif
                const float wSc = (sM[warp][rr] == -CUDART_INF_F) ? 0.f : DFlashFastExp2(sM[warp][rr] - mCta[rr]);
                sm.sOut[warp][rr][cc] = accO[nt][i] * wSc;
            }
        }
        __syncthreads();

        if (singlePass) {
            for (int idx4 = tid; idx4 < rows * 32; idx4 += Warps * 32) {
                const int r = idx4 >> 5, d4 = (idx4 & 31) * 4;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    const float4 p = *reinterpret_cast<const float4 *>(&sm.sOut[w][r][d4]);
                    sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
                }
                float den = 0.f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    if (sM[w][r] != -CUDART_INF_F) den = fmaf(sL[w][r], DFlashFastExp2(sM[w][r] - mCta[r]), den);
                }
                const float inv = den > 0.f ? (1.f / den) : 0.f;
                uint16_t b[4] = {
                    encode(sum.x * inv),
                    encode(sum.y * inv),
                    encode(sum.z * inv),
                    encode(sum.w * inv)
                };
                uint2 packed;
                memcpy(&packed, b, sizeof(packed));
                *reinterpret_cast<uint2 *>(out + (size_t(r) * heads + head) * 128 + d4) = packed;
            }
            return;
        }

        float4 *myBase4 = reinterpret_cast<float4 *>(myBase);
        for (int idx4 = tid; idx4 < rows * 32; idx4 += Warps * 32) {
            const int r = idx4 >> 5, d4 = (idx4 & 31) * 4;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                const float4 p = *reinterpret_cast<const float4 *>(&sm.sOut[w][r][d4]);
                sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
            }
            myBase4[idx4] = sum;
        }
        if (tid < rows) {
            const int r = tid;
            float den = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                if (sM[w][r] != -CUDART_INF_F) den = fmaf(sL[w][r], DFlashFastExp2(sM[w][r] - mCta[r]), den);
            }
            myBase[1024 + r] = mCta[r];
            myBase[1032 + r] = den;
        }
    } else {
        if (singlePass) {
            for (int idx4 = tid; idx4 < rows * 32; idx4 += Warps * 32) {
                const int r = idx4 >> 5, d4 = (idx4 & 31) * 4;
                *reinterpret_cast<uint2 *>(out + (size_t(r) * heads + head) * 128 + d4) = make_uint2(0u, 0u);
            }
            return;
        }
        if (tid < rows) { myBase[1024 + tid] = -CUDART_INF_F; myBase[1032 + tid] = 0.f; }
    }

    __syncthreads();
    __shared__ int sIsLast;
    if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const int arr = atomicAdd(&counters[head], 1) + 1;
        sIsLast = (arr == kSplits) ? 1 : 0;
        if (sIsLast) atomicExch(&counters[head], 0);
    }
    __syncthreads();
    if (!sIsLast) return;

    const float *hBase = partials + size_t(head) * kSplits * kSplitStride;
    if (tid < rows) {
        const int r = tid;
        float mx = -CUDART_INF_F, ms[kSplits], ls[kSplits];
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
            ms[s] = hBase[s * kSplitStride + 1024 + r];
            ls[s] = hBase[s * kSplitStride + 1032 + r];
            mx = fmaxf(mx, ms[s]);
        }
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
            const float w = (ms[s] == -CUDART_INF_F) ? 0.f : DFlashFastExp2(ms[s] - mx);
            sm.merge.sW[r][s] = w;
            sum = fmaf(ls[s], w, sum);
        }
        sm.merge.sInvDen[r] = sum > 0.f ? (1.f / sum) : 0.f;
    }
    __syncthreads();

    for (int idx4 = tid; idx4 < rows * 32; idx4 += Warps * 32) {
        const int r = idx4 >> 5, d4 = (idx4 & 31) * 4;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
            const float w = sm.merge.sW[r][s];
            if (w != 0.f) {
                const float4 p = reinterpret_cast<const float4 *>(hBase + s * kSplitStride)[idx4];
                acc.x = fmaf(p.x, w, acc.x); acc.y = fmaf(p.y, w, acc.y);
                acc.z = fmaf(p.z, w, acc.z); acc.w = fmaf(p.w, w, acc.w);
            }
        }
        const float inv = sm.merge.sInvDen[r];
        uint16_t b[4] = {
            encode(acc.x * inv),
            encode(acc.y * inv),
            encode(acc.z * inv),
            encode(acc.w * inv)
        };
        uint2 packed;
        memcpy(&packed, b, sizeof(packed));
        *reinterpret_cast<uint2 *>(out + (size_t(r) * heads + head) * 128 + d4) = packed;
    }
#endif
}

// Each warp reduces its own subsequence of keys. Read cache views at replay
// time so the graph survives both a request change and growth of the KV cache.
// GqaTile query heads sharing one KV head reuse coalesced uint2 K/V loads.
template <int GqaTile, int Warps = 8>
__global__ __launch_bounds__(Warps * 32)
void SimtGraphAttentionTiled(const half * __restrict__ q, const FastllmDFlashKvView * __restrict__ cache,
        __nv_bfloat16 * __restrict__ out, int heads, int kvHeads, int rows, int active, int window, float scale) {
    constexpr int warps = Warps;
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
        const uint2 qv = __ldg(reinterpret_cast<const uint2 *>(qg) + lane);
        const float2 q0 = __half22float2(*reinterpret_cast<const half2 *>(&qv.x));
        const float2 q1 = __half22float2(*reinterpret_cast<const half2 *>(&qv.y));
        query[g] = make_float4(q0.x * scaleLog2, q0.y * scaleLog2, q1.x * scaleLog2, q1.y * scaleLog2);
        acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
        hi[g] = -CUDART_INF_F;
        mass[g] = 0.f;
    }

    for (int t = first + warp; t < end; t += warps) {
        const uint2 kv = __ldg(&kVec[size_t(t) * 32 + lane]);
        const float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&kv.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&kv.y));
        const uint2 vv = __ldg(&vVec[size_t(t) * 32 + lane]);
        const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vv.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vv.y));
        #pragma unroll
        for (int g = 0; g < GqaTile; ++g) {
            float dot = fmaf(query[g].x, k0.x, fmaf(query[g].y, k0.y,
                        fmaf(query[g].z, k1.x, query[g].w * k1.y)));
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, delta);
            const float next = fmaxf(hi[g], dot);
            const float old = (hi[g] == -CUDART_INF_F) ? 0.f : DFlashFastExp2(hi[g] - next);
            const float weight = DFlashFastExp2(dot - next);
            mass[g] = fmaf(mass[g], old, weight);
            acc[g].x = fmaf(weight, v0.x, old * acc[g].x);
            acc[g].y = fmaf(weight, v0.y, old * acc[g].y);
            acc[g].z = fmaf(weight, v1.x, old * acc[g].z);
            acc[g].w = fmaf(weight, v1.y, old * acc[g].w);
            hi[g] = next;
        }
    }

    __shared__ float4 partial[warps][32];
    __shared__ float maxima[warps], masses[warps];
    #pragma unroll
    for (int g = 0; g < GqaTile; ++g) {
        if (g > 0) __syncthreads();
        if (lane == 0) { maxima[warp] = hi[g]; masses[warp] = mass[g]; }
        partial[warp][lane] = acc[g];
        __syncthreads();
        if (threadIdx.x < 32) {
            float maxScore = maxima[0];
            #pragma unroll
            for (int w = 1; w < warps; ++w) maxScore = fmaxf(maxScore, maxima[w]);
            float den = 0.f;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                const float f = (maxima[w] == -CUDART_INF_F) ? 0.f : DFlashFastExp2(maxima[w] - maxScore);
                den = fmaf(masses[w], f, den);
                const float4 p = partial[w][lane];
                sum.x = fmaf(p.x, f, sum.x);
                sum.y = fmaf(p.y, f, sum.y);
                sum.z = fmaf(p.z, f, sum.z);
                sum.w = fmaf(p.w, f, sum.w);
            }
            const float inv = den > 0.f ? (1.f / den) : 0.f;
            __nv_bfloat16 *dst = out + ((size_t(request) * rows + row) * heads + (headBase + g)) * 128 + lane * 4;
            uint16_t b[4] = {
                DFlashFloatToBf16BitsRne(__half2float(__float2half_rn(sum.x * inv))),
                DFlashFloatToBf16BitsRne(__half2float(__float2half_rn(sum.y * inv))),
                DFlashFloatToBf16BitsRne(__half2float(__float2half_rn(sum.z * inv))),
                DFlashFloatToBf16BitsRne(__half2float(__float2half_rn(sum.w * inv)))
            };
            uint2 packed;
            memcpy(&packed, b, sizeof(packed));
            *reinterpret_cast<uint2 *>(dst) = packed;
        }
    }
}

#ifdef FASTLLM_ENABLE_FLASHINFER
template <class Traits, bool Fixed8 = false>
__global__ __launch_bounds__(Traits::NUM_THREADS) void GraphAttention(
        Params p, const FastllmDFlashKvView *cache, int maxStates, int queryTiles) {
    // The capability check bounds rows * GQA at 64. Turing may need two
    // Q32 tiles for one request; the Q64 kernel always needs only one.
    if constexpr (Fixed8) {
        // TP2 DFlash2 has eight queries and two KV heads. Keep the same
        // FlashInfer tiles, mask, split boundaries and reduction order.
        p.qo_len = 8;
        p.runtimeBlockSize = 8;
        p.slidingWindow = 2048;
        p.window_left = 2047;
        p.num_qo_heads = 16;
        p.q_stride_h = 8 * 128;
        p.q_stride_n = p.k_stride_n = p.v_stride_n = 128;
        queryTiles = 2;
    }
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
                                blockIdx.y, blockIdx.z, splits, Fixed8 ? 2 : gridDim.z);
}

template <int TileQ, bool Fixed8 = false>
static void LaunchGraphAttention(Params params, const FastllmDFlashKvView *cache, int states,
                                 int batch, int splits, int kvHeads, int groupedRows) {
    using Traits = DraftTraits<TileQ>;
    const int tiles = (groupedRows + TileQ - 1) / TileQ;
    GraphAttention<Traits, Fixed8><<<dim3(batch * tiles, splits, kvHeads),
        dim3(32, Traits::NUM_WARPS_Q, Traits::NUM_WARPS_KV),
        sizeof(typename Traits::SharedStorageSingle), cudaStreamPerThread>>>(params, cache, states, tiles);
}

// Merge in FlashInfer's order and retain the FP16 -> BF16 rounding boundary
// of the O projection. The projection consumes token-major rows.
template <typename OutT = __nv_bfloat16, bool Fixed8 = false>
__global__ void MergeDraftRows(const half *partials, const float *lse, OutT *out,
        const FastllmDFlashKvView *cache, int heads, int rows, int window, int maxStates) {
    if constexpr (Fixed8) { heads = 16; rows = 8; window = 2048; }
    const int request = Fixed8 ? 0 : blockIdx.z;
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
#pragma unroll (Fixed8 ? 3 : 1)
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
static bool UseAdaAttention(int heads, int kvHeads, int rows) {
    return heads == 16 && kvHeads == 2 && rows == 8 && FastllmCudaRuntimeArch() == 89 &&
           Qwen4HasKernelImage<Sm70DFlashMmaAttn128<8, 5>, 89>();
}
} // namespace fastllm_dflash_attention

bool FastllmCudaDFlashGraphAttentionSupported(int heads, int kvHeads, int rows, int window) {
    if (!fastllm_dflash_attention::FusedAttentionEnabled() || rows <= 0 || rows > 16 ||
        kvHeads <= 0 || kvHeads > 65535 || heads <= 0 || heads > INT_MAX / 128 ||
        heads % kvHeads != 0 || window < rows || window > INT_MAX - rows)
        return false;
    if (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120 ||
        fastllm_dflash_attention::UseAdaAttention(heads, kvHeads, rows)) return true;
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
        fastllm::Data &output, int activeRows, int window, float scale, int batch, bool skipWriteKv) {
    using namespace fastllm_dflash_attention;
    const int rows = q.dims[1] / batch, heads = q.dims[0], kvHeads = k.dims[0];
    const bool outHalf = (output.dataType == fastllm::FLOAT16) && (FastllmCudaRuntimeArch() >= 75);
    output.dataType = outHalf ? fastllm::FLOAT16 : fastllm::BFLOAT16;
    output.UpdateUnitSize();
    output.Resize({1, batch * rows, heads * 128});
    output.Allocate(false);
    if (!skipWriteKv) {
        WriteProposalKv<<<dim3((rows * kvHeads * 16 + 127) / 128, batch), 128, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(k.cudaData), static_cast<const uint4 *>(v.cudaData), cache, rows, kvHeads);
    }
    if (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120 ||
        (batch == 1 && UseAdaAttention(heads, kvHeads, rows))) {
        const int gqa = heads / kvHeads;
        if ((batch == 1 || FastllmCudaRuntimeArch() == 120) && heads == 16 &&
            kvHeads >= 1 && (heads % kvHeads == 0) && rows >= 1 && rows <= 8) {
            constexpr int splits = 5, stride = 1040;
            const int states = heads * splits * stride;
            scratch.dataType = fastllm::INT8;
            scratch.Resize({batch, int((states + heads) * sizeof(float))});
            scratch.Allocate(false);
            auto *partials = static_cast<float *>(scratch.cudaData);
            auto *counters = reinterpret_cast<int *>(partials + size_t(batch) * states);
            cudaMemsetAsync(counters, 0, size_t(batch) * heads * sizeof(int), cudaStreamPerThread);
            Sm70DFlashMmaAttn128<8, splits><<<dim3(heads, splits, batch), 256, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(q.cudaData), cache, partials, counters,
                static_cast<__nv_bfloat16 *>(output.cudaData),
                heads, kvHeads, rows, activeRows, window, scale, outHalf);
            if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash MMA graph attention launch failed");
            return;
        }
        if (batch == 1 && heads * rows <= 128) {
            SimtGraphAttentionTiled<1, 16><<<dim3(heads, rows, batch), 512, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(q.cudaData), cache, static_cast<__nv_bfloat16 *>(output.cudaData),
                heads, kvHeads, rows, activeRows, window, scale);
        } else if (gqa % 4 == 0) {
            SimtGraphAttentionTiled<4><<<dim3(heads / 4, rows, batch), 256, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(q.cudaData), cache, static_cast<__nv_bfloat16 *>(output.cudaData),
                heads, kvHeads, rows, activeRows, window, scale);
        } else if (gqa % 2 == 0) {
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
    if (FastllmCudaRuntimeArch() == 75 && batch == 1 && heads == 16 && kvHeads == 2 &&
        rows == 8 && activeRows == 8 && window == 2048 && outHalf) {
        LaunchGraphAttention<32, true>(params, cache, states, batch, maxSplits, kvHeads, groupedRows);
        MergeDraftRows<half, true><<<dim3(heads, rows), dim3(16, 8), 0, cudaStreamPerThread>>>(
            partials, lse, static_cast<half *>(output.cudaData), cache, heads, rows, window, states);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash graph attention launch failed");
        return;
    }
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
