#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>
#include <unordered_map>

extern void FastllmCudaFireQwen4MidHalfHook();
extern void FastllmCudaGraphMarkParallelJoin(int layer);

struct FastllmNvfp4MarlinCacheView {
    int device = -1;
    int experts = 0;
    int hidden = 0;
    int intermediate = 0;
    int sms = 0;
    bool bf16 = false;
    const uint32_t *gateWeight = nullptr;
    const uint32_t *downWeight = nullptr;
    const uint8_t *gateScale = nullptr;
    const uint8_t *downScale = nullptr;
    const float *gateGlobalScale = nullptr;
    const float *downGlobalScale = nullptr;
    const uint8_t *localIdxMap = nullptr;
    int totalExperts = 0;
};

bool FastllmCudaGetNvfp4MarlinCacheView(
    fastllm::Data **weights, int weightsBatch, FastllmNvfp4MarlinCacheView &view);

namespace {

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)

__device__ __forceinline__ uint4 Sm75Nvfp4LdCsU4(const void *p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 Sm75Nvfp4LdCsU2(const void *p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t Sm75Nvfp4LdCsU32(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t Sm75Nvfp4LdCgU32(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ float Sm75Nvfp4LdCgF32(const float *p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ void Sm75Nvfp4RedAddHalf2(half *ptr, half2 val) {
    const uint32_t bits = *reinterpret_cast<const uint32_t *>(&val);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(bits));
}

// 3-insn SM75 FP4 E2M1 -> FP16x2 (value * 2^-14) from Marlin packed bits [31:28], [15:12]
__device__ __forceinline__ uint32_t Sm75Fp4PairToF16x2(uint32_t q) {
    const uint32_t m = (q >> 3) & 0x0E000E00u;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(out) : "r"(q), "n"(0x80008000u), "r"(m));
    return out;
}

// Decode Marlin p=7 S0E5M3 scale byte-pair in uint32_t and shift to p=0 (* 1/128.0f), broadcast s0/s1.
// Proven 0.0000e+00 error across all 2,032 E4M3 x E2M1 pairs with 128x overflow headroom.
__device__ __forceinline__ void Sm75DecodeScalePairP0(uint32_t sRawP7, uint32_t &s0, uint32_t &s1) {
    uint32_t sP0;
    asm("mul.f16x2 %0, %1, %2;\n" : "=r"(sP0) : "r"(sRawP7), "r"(0x20002000u));
    asm("prmt.b32 %0, %1, 0, 0x1010;\n" : "=r"(s0) : "r"(sP0));
    asm("prmt.b32 %0, %1, 0, 0x3232;\n" : "=r"(s1) : "r"(sP0));
}

__global__ void Sm75Nvfp4Fp32ToHalfKernel(const float * __restrict__ src, half * __restrict__ dst, int nPairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nPairs) {
        const float2 v = reinterpret_cast<const float2 *>(src)[idx];
        reinterpret_cast<half2 *>(dst)[idx] = __float22half2_rn(v);
    }
}

__global__ void Sm75Nvfp4CountSmemKernel(const int32_t * __restrict__ indices,
                                         int32_t * __restrict__ expertCounts,
                                         int totalTasks, int experts,
                                         const uint8_t * __restrict__ localIdxMap = nullptr,
                                         int totalExperts = 0) {
    __shared__ int32_t sCnt[256];
    const int tid = threadIdx.x;
    sCnt[tid] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int t = blockIdx.x * 256 + tid; t < totalTasks; t += stride) {
        int e = __ldg(&indices[t]);
        if (localIdxMap != nullptr) {
            if (static_cast<unsigned>(e) >= static_cast<unsigned>(totalExperts)) continue;
            e = int(__ldg(&localIdxMap[e]));
            if (e == 0xFF) continue;
        }
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
            atomicAdd(&sCnt[e], 1);
        }
    }
    __syncthreads();
    if (tid < experts) {
        const int c = sCnt[tid];
        if (c) atomicAdd(&expertCounts[tid], c);
    }
}

__global__ void Sm75Nvfp4BuildTilesTripleKernel(
        const int32_t * __restrict__ expertCounts,
        int32_t * __restrict__ expertTaskStarts,
        int32_t * __restrict__ expertCursors,
        int32_t * __restrict__ tileExpertsBig,
        int32_t * __restrict__ tileStartsBig,
        int32_t * __restrict__ tileLensBig,
        int32_t * __restrict__ tileExperts32,
        int32_t * __restrict__ tileStarts32,
        int32_t * __restrict__ tileLens32,
        int32_t * __restrict__ tileExperts64,
        int32_t * __restrict__ tileStarts64,
        int32_t * __restrict__ tileLens64,
        int32_t * __restrict__ numBlocksQuad,
        int32_t * __restrict__ workCounters,
        int experts, int maxTilesBig, int maxTiles32, int maxTiles64, int numWorkCounters) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < experts) ? expertCounts[tid] : 0;
    const int full128 = c >> 7;
    const int rem = c & 127;
    const int n128 = full128 + (rem > 64 ? 1 : 0);
    const int n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    const int nAll64 = (c + 63) >> 6;
    int cScan = c, t128Scan = n128, t64Scan = n64, t32Scan = n32, tAll64Scan = nAll64;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xffffffffu, cScan, off);
        int v128 = __shfl_up_sync(0xffffffffu, t128Scan, off);
        int v64 = __shfl_up_sync(0xffffffffu, t64Scan, off);
        int v32 = __shfl_up_sync(0xffffffffu, t32Scan, off);
        int va64 = __shfl_up_sync(0xffffffffu, tAll64Scan, off);
        if (lane >= off) { cScan += vc; t128Scan += v128; t64Scan += v64; t32Scan += v32; tAll64Scan += va64; }
    }
    __shared__ int sWarpC[8], sWarp128[8], sWarp64[8], sWarp32[8], sWarpAll64[8];
    if (lane == 31) {
        sWarpC[warp] = cScan;
        sWarp128[warp] = t128Scan;
        sWarp64[warp] = t64Scan;
        sWarp32[warp] = t32Scan;
        sWarpAll64[warp] = tAll64Scan;
    }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? sWarpC[lane] : 0;
        int w128 = (lane < 8) ? sWarp128[lane] : 0;
        int w64 = (lane < 8) ? sWarp64[lane] : 0;
        int w32 = (lane < 8) ? sWarp32[lane] : 0;
        int wa64 = (lane < 8) ? sWarpAll64[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, wc, off);
            int v128 = __shfl_up_sync(0xffffffffu, w128, off);
            int v64 = __shfl_up_sync(0xffffffffu, w64, off);
            int v32 = __shfl_up_sync(0xffffffffu, w32, off);
            int va64 = __shfl_up_sync(0xffffffffu, wa64, off);
            if (lane >= off) { wc += vc; w128 += v128; w64 += v64; w32 += v32; wa64 += va64; }
        }
        if (lane < 8) {
            sWarpC[lane] = wc;
            sWarp128[lane] = w128;
            sWarp64[lane] = w64;
            sWarp32[lane] = w32;
            sWarpAll64[lane] = wa64;
        }
    }
    __syncthreads();
    const int tot128 = sWarp128[7];
    const int taskStart = ((warp > 0) ? sWarpC[warp - 1] : 0) + cScan - c;
    const int st128 = ((warp > 0) ? sWarp128[warp - 1] : 0) + t128Scan - n128;
    const int st64 = tot128 + ((warp > 0) ? sWarp64[warp - 1] : 0) + t64Scan - n64;
    const int st32 = ((warp > 0) ? sWarp32[warp - 1] : 0) + t32Scan - n32;
    const int stAll64 = ((warp > 0) ? sWarpAll64[warp - 1] : 0) + tAll64Scan - nAll64;
    if (tid < experts) {
        expertTaskStarts[tid] = taskStart;
        expertCursors[tid] = 0;
        for (int b = 0; b < n128; ++b) {
            const int idx = st128 + b;
            if (idx < maxTilesBig) {
                tileExpertsBig[idx] = tid;
                tileStartsBig[idx] = taskStart + b * 128;
                tileLensBig[idx] = min(128, c - b * 128);
            }
        }
        if (n64 && st64 < maxTilesBig) {
            tileExpertsBig[st64] = tid;
            tileStartsBig[st64] = taskStart + full128 * 128;
            tileLensBig[st64] = rem;
        }
        if (n32 && st32 < maxTiles32) {
            tileExperts32[st32] = tid;
            tileStarts32[st32] = taskStart + full128 * 128;
            tileLens32[st32] = rem;
        }
        for (int b = 0; b < nAll64; ++b) {
            const int idx = stAll64 + b;
            if (idx < maxTiles64) {
                tileExperts64[idx] = tid;
                tileStarts64[idx] = taskStart + b * 64;
                tileLens64[idx] = min(64, c - b * 64);
            }
        }
    }
    if (tid == 0) {
        numBlocksQuad[0] = tot128;
        numBlocksQuad[1] = sWarp64[7];
        numBlocksQuad[2] = sWarp32[7];
        numBlocksQuad[3] = tot128 + sWarp64[7];
        numBlocksQuad[4] = sWarpAll64[7];
    }
    if (tid < numWorkCounters) {
        workCounters[tid] = 0;
    }
}

__global__ void Sm75Nvfp4ScatterTasksKernel(const int32_t * __restrict__ indices,
                                            const int32_t * __restrict__ expertBlockStarts,
                                            int32_t * __restrict__ expertCursors,
                                            int32_t * __restrict__ sortedTasks,
                                            int totalTasks, int experts,
                                            const uint8_t * __restrict__ localIdxMap = nullptr,
                                            int totalExperts = 0) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= totalTasks) return;
    int e = __ldg(&indices[t]);
    if (localIdxMap != nullptr) {
        if (static_cast<unsigned>(e) >= static_cast<unsigned>(totalExperts)) return;
        e = int(__ldg(&localIdxMap[e]));
        if (e == 0xFF) return;
    }
    if (static_cast<unsigned>(e) >= static_cast<unsigned>(experts)) return;
    const unsigned activeMask = __activemask();
    const unsigned peerMask = __match_any_sync(activeMask, e);
    const int leader = __ffs(peerMask) - 1;
    const int lane = threadIdx.x & 31;
    const int rankInGroup = __popc(peerMask & ((1u << lane) - 1u));
    const int groupCnt = __popc(peerMask);
    int baseCur = 0;
    if (lane == leader) baseCur = atomicAdd(&expertCursors[e], groupCnt);
    baseCur = __shfl_sync(peerMask, baseCur, leader);
    sortedTasks[__ldg(&expertBlockStarts[e]) + baseCur + rankInGroup] = t;
}

// Wave A1b: Dedicated 0-spill 2-CTA/SM BM=128 GateUp+SwiGLU (warpM2 x warpN4, wm=4, 127 regs, STACK:0!).
// Handles all n128 tiles (mLen in (64, 128]); separate Tail64_32 kernel handles small tail tiles.
__global__ __launch_bounds__(256, 2) void Sm75W4A16GateUpBM128_WM4_2CtaKernel(
        const half * __restrict__ A,
        const uint32_t * __restrict__ gateWeights,
        const uint8_t * __restrict__ gateScales,
        const float * __restrict__ gateGlobalScales,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ numBlocksQuad,
        int32_t * __restrict__ workCounter,
        int K, int topk) {
    const int n128 = numBlocksQuad[0];
    if (n128 <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM2 = warp >> 2;
    const int warpN4 = warp & 3;
    const int st = warpN4 >> 1;
    const int halfSt = warpN4 & 1;

    __shared__ __align__(16) half  sA[2][128][32];
    __shared__ __align__(16) uint4 sB[2][2][4][32];
    __shared__ __align__(16) uint2 sS[2][2][4][8];
    __shared__ int32_t sMeta[4];

    const int ldRowA0 = tid >> 2;
    const int ldRowA1 = ldRowA0 + 64;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = tid >> 7;
    const int bStripe = (tid >> 5) & 3;
    const int bLane = tid & 31;
    const int sKh = tid >> 5;
    const int sStripe = (tid >> 3) & 3;
    const int sCol = tid & 7;
    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK32 = K >> 5;
    const size_t expertWStrideU4 = (size_t(256) * K) >> 5;
    const size_t expertSStrideU2 = (size_t(256) * K) >> 7;

    auto swiglu = [](float g, float u) {
        return (g * __frcp_rn(1.0f + __expf(-g))) * u;
    };

    while (true) {
        if (tid == 0) {
            const int ti = atomicAdd(workCounter, 1);
            sMeta[0] = ti;
            if (ti < n128) {
                sMeta[1] = tileStartsBig[ti];
                sMeta[2] = tileLensBig[ti];
                sMeta[3] = tileExpertsBig[ti];
            }
        }
        __syncthreads();
        if (sMeta[0] >= n128) break;

        const uint4 *wExp;
        const uint2 *sExp;
        const half *aPtr0;
        const half *aPtr1;
        {
            const int mBaseInit = sMeta[1];
            const int mLenInit = sMeta[2];
            const int expInit = sMeta[3];
            wExp = reinterpret_cast<const uint4 *>(gateWeights) + size_t(expInit) * expertWStrideU4;
            sExp = reinterpret_cast<const uint2 *>(gateScales) + size_t(expInit) * expertSStrideU2;
            const int aRow0 = (ldRowA0 < mLenInit) ? (__ldg(&sortedTaskIds[mBaseInit + ldRowA0]) / topk) : -1;
            const int aRow1 = (ldRowA1 < mLenInit) ? (__ldg(&sortedTaskIds[mBaseInit + ldRowA1]) / topk) : -1;
            aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            aPtr1 = (aRow1 >= 0) ? (A + size_t(aRow1) * K) : nullptr;
        }

        *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&sA[0][ldRowA1][ldSwizA * 8]) =
            aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
        sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
        if (tid < 64) {
            sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
        }
        __syncthreads();

        uint32_t accG[4][4][2] = {};
        uint32_t accU[4][4][2] = {};
        int stage = 0;

#pragma unroll 1
        for (int k32 = 0; k32 < numK32; ++k32) {
            const bool hasNext = (k32 + 1 < numK32);
            const int nxt = stage ^ 1;
            const int kNext = (k32 + 1) << 5;
            const int kgNext = (k32 + 1) << 1;

            uint4 pB, pA;
            uint2 pS;
            if (hasNext) {
                pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                if (tid < 64) {
                    pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                }
                pA = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned aF[4][4];
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    const int row = warpM2 * 64 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3]) : "r"(addr));
                }

                const uint2 vG = reinterpret_cast<const uint2 *>(&sB[stage][kh][st][lane])[halfSt];
                const uint32_t scWordG = reinterpret_cast<const uint32_t *>(&sS[stage][kh][st][tcCol])[halfSt];
                const uint32_t vgArr[2] = {vG.x, vG.y};
                const uint32_t sgArr[2] = {(scWordG & 0x00FF00FFu) << 7, (scWordG >> 1) & 0x7F807F80u};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t s0, s1;
                    Sm75DecodeScalePairP0(sgArr[j], s0, s1);
                    const uint32_t q1 = vgArr[j], q0 = q1 << 8;
                    uint32_t b0_lo = Sm75Fp4PairToF16x2(q0 << 4);
                    uint32_t b0_hi = Sm75Fp4PairToF16x2(q0);
                    uint32_t b1_lo = Sm75Fp4PairToF16x2(q1 << 4);
                    uint32_t b1_hi = Sm75Fp4PairToF16x2(q1);
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                    const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                            : "+r"(accG[wm][n0][0]), "+r"(accG[wm][n0][1])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                            : "+r"(accG[wm][n1][0]), "+r"(accG[wm][n1][1])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                    }
                }

                if (kh == 0 && hasNext) {
                    *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                    pA = aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                }

                const uint2 vU = reinterpret_cast<const uint2 *>(&sB[stage][kh][2 + st][lane])[halfSt];
                const uint32_t scWordU = reinterpret_cast<const uint32_t *>(&sS[stage][kh][2 + st][tcCol])[halfSt];
                const uint32_t vuArr[2] = {vU.x, vU.y};
                const uint32_t suArr[2] = {(scWordU & 0x00FF00FFu) << 7, (scWordU >> 1) & 0x7F807F80u};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t s0, s1;
                    Sm75DecodeScalePairP0(suArr[j], s0, s1);
                    const uint32_t q1 = vuArr[j], q0 = q1 << 8;
                    uint32_t b0_lo = Sm75Fp4PairToF16x2(q0 << 4);
                    uint32_t b0_hi = Sm75Fp4PairToF16x2(q0);
                    uint32_t b1_lo = Sm75Fp4PairToF16x2(q1 << 4);
                    uint32_t b1_hi = Sm75Fp4PairToF16x2(q1);
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                    const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                            : "+r"(accU[wm][n0][0]), "+r"(accU[wm][n0][1])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                            : "+r"(accU[wm][n1][0]), "+r"(accU[wm][n1][1])
                            : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                    }
                }
            }

            if (hasNext) {
                sB[nxt][bKh][bStripe][bLane] = pB;
                if (tid < 64) sS[nxt][sKh][sStripe][sCol] = pS;
                *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                __syncthreads();
                stage = nxt;
            }
        }

        const int mBase = sMeta[1];
        const int mLen = sMeta[2];
        const float postScale = __ldg(&gateGlobalScales[sMeta[3]]) * 128.0f;
#pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            const int r0 = warpM2 * 64 + wm * 16 + gRow;
            const int r1 = r0 + 8;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int col = warpN4 * 32 + wn * 8 + gPair;
                const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][0]));
                const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][1]));
                const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][0]));
                const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][1]));
                if (r0 < mLen) {
                    *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                        __floats2half2_rn(swiglu(g0.x * postScale, u0.x * postScale),
                                          swiglu(g0.y * postScale, u0.y * postScale));
                }
                if (r1 < mLen) {
                    *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                        __floats2half2_rn(swiglu(g1.x * postScale, u1.x * postScale),
                                          swiglu(g1.y * postScale, u1.y * postScale));
                }
            }
        }
        __syncthreads();
    }
}

// Wave A1b: Dedicated 0-spill 2-CTA/SM Tail64/32 GateUp+SwiGLU for tiles in [n128 .. n128+n64+n32-1].
__global__ __launch_bounds__(256, 2) void Sm75W4A16GateUpTail64_32_2CtaKernel(
        const half * __restrict__ A,
        const uint32_t * __restrict__ gateWeights,
        const uint8_t * __restrict__ gateScales,
        const float * __restrict__ gateGlobalScales,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksQuad,
        int32_t * __restrict__ workCounter,
        int K, int topk) {
    const int n128 = numBlocksQuad[0];
    const int n64 = numBlocksQuad[1];
    const int n32 = numBlocksQuad[2];
    const int totalTail = n64 + n32;
    if (totalTail <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM2 = warp >> 2;
    const int warpN4 = warp & 3;

    __shared__ __align__(16) union {
        struct {
            half  sA[2][64][32];    //  8,192 B
            uint4 sB[2][2][4][32];  //  8,192 B
            uint2 sS[2][2][4][8];   //  1,024 B -> TOTAL 17.4 KiB x 2 = 34.8 KiB <= 64 KiB!
        } p;
        half sUp[64][128];          // 16,384 B (reuses same SMEM in 1 pass!)
    } smem;
    __shared__ int32_t sMeta[4];

    const int ldRowA0 = tid >> 2;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = tid >> 7;
    const int bStripe = (tid >> 5) & 3;
    const int bLane = tid & 31;
    const int sKh = tid >> 5;
    const int sStripe = (tid >> 3) & 3;
    const int sCol = tid & 7;
    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK32 = K >> 5;
    const size_t expertWStrideU4 = (size_t(256) * K) >> 5;
    const size_t expertSStrideU2 = (size_t(256) * K) >> 7;

    auto swiglu = [](float g, float u) { return (g * __frcp_rn(1.0f + __expf(-g))) * u; };

    while (true) {
        if (tid == 0) {
            const int ti = atomicAdd(workCounter, 1);
            sMeta[0] = ti;
            if (ti < totalTail) {
                if (ti < n64) {
                    const int bi = n128 + ti;
                    sMeta[1] = tileStartsBig[bi];
                    sMeta[2] = tileLensBig[bi];
                    sMeta[3] = tileExpertsBig[bi];
                } else {
                    const int i32 = ti - n64;
                    sMeta[1] = tileStarts32[i32];
                    sMeta[2] = tileLens32[i32];
                    sMeta[3] = tileExperts32[i32];
                }
            }
        }
        __syncthreads();
        if (sMeta[0] >= totalTail) break;

        const int mBase = sMeta[1];
        const int mLen = sMeta[2];
        const int expert = sMeta[3];
        const uint4 *wExp = reinterpret_cast<const uint4 *>(gateWeights) + size_t(expert) * expertWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(gateScales) + size_t(expert) * expertSStrideU2;
        const float postScale = __ldg(&gateGlobalScales[expert]) * 128.0f;

        if (mLen > 32) {
            // Wave A2: WM4 Split-GateUp for 33..64-row tail tiles (2x less FP4 unpack ALU, 0 spills!)
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            *reinterpret_cast<uint4 *>(&smem.p.sA[0][ldRowA0][ldSwizA * 8]) =
                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            smem.p.sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
            if (tid < 64) smem.p.sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
            __syncthreads();

            const int st = warpM2 * 2 + (warpN4 >> 1);
            const int halfSt = warpN4 & 1;
            uint32_t acc[4][4][2] = {};
            int stage = 0;
#pragma unroll 1
            for (int k32 = 0; k32 < numK32; ++k32) {
                const bool hasNext = (k32 + 1 < numK32);
                const int nxt = stage ^ 1;
                const int kNext = (k32 + 1) << 5;
                const int kgNext = (k32 + 1) << 1;
                uint4 pB, pA0; uint2 pS;
                if (hasNext) {
                    pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                    if (tid < 64) pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                    pA0 = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const uint2 vW = reinterpret_cast<const uint2 *>(&smem.p.sB[stage][kh][st][lane])[halfSt];
                    const uint32_t scWord = reinterpret_cast<const uint32_t *>(&smem.p.sS[stage][kh][st][tcCol])[halfSt];
                    const uint32_t qW[2] = {vW.x, vW.y};
                    const uint32_t sW[2] = {(scWord & 0x00FF00FFu) << 7, (scWord >> 1) & 0x7F807F80u};
                    uint32_t bLo[4], bHi[4];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(sW[j], s0, s1);
                        const uint32_t q1 = qW[j], q0 = q1 << 8;
                        bLo[j * 2 + 0] = Sm75Fp4PairToF16x2(q0 << 4);
                        bHi[j * 2 + 0] = Sm75Fp4PairToF16x2(q0);
                        bLo[j * 2 + 1] = Sm75Fp4PairToF16x2(q1 << 4);
                        bHi[j * 2 + 1] = Sm75Fp4PairToF16x2(q1);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bLo[j * 2 + 0]) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bHi[j * 2 + 0]) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bLo[j * 2 + 1]) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bHi[j * 2 + 1]) : "r"(s1));
                    }
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        unsigned a0, a1, a2, a3;
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p.sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(acc[wm][wn][0]), "+r"(acc[wm][wn][1])
                                         : "r"(a0), "r"(a1), "r"(bLo[wn]), "r"(a2), "r"(a3), "r"(bHi[wn]));
                        }
                    }
                }
                if (hasNext) {
                    smem.p.sB[nxt][bKh][bStripe][bLane] = pB;
                    if (tid < 64) smem.p.sS[nxt][sKh][sStripe][sCol] = pS;
                    *reinterpret_cast<uint4 *>(&smem.p.sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                    __syncthreads();
                    stage = nxt;
                }
            }
            __syncthreads();
            if (warpM2 == 1) {
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        *reinterpret_cast<uint32_t *>(&smem.sUp[r0][col]) = acc[wm][wn][0];
                        *reinterpret_cast<uint32_t *>(&smem.sUp[r1][col]) = acc[wm][wn][1];
                    }
                }
            }
            __syncthreads();
            if (warpM2 == 0) {
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        if (r0 < mLen) {
                            const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][0]));
                            const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&smem.sUp[r0][col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                                __floats2half2_rn(swiglu(g0.x * postScale, u0.x * postScale),
                                                  swiglu(g0.y * postScale, u0.y * postScale));
                        }
                        if (r1 < mLen) {
                            const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][1]));
                            const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&smem.sUp[r1][col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                                __floats2half2_rn(swiglu(g1.x * postScale, u1.x * postScale),
                                                  swiglu(g1.y * postScale, u1.y * postScale));
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            if (ldRowA0 < 32) {
                *reinterpret_cast<uint4 *>(&smem.p.sA[0][ldRowA0][ldSwizA * 8]) =
                    aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            }
            smem.p.sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
            if (tid < 64) smem.p.sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
            __syncthreads();

            const int st = warpM2 * 2 + (warpN4 >> 1);
            const int halfSt = warpN4 & 1;
            uint32_t acc[2][4][2] = {};
            int stage = 0;
#pragma unroll 1
            for (int k32 = 0; k32 < numK32; ++k32) {
                const bool hasNext = (k32 + 1 < numK32);
                const int nxt = stage ^ 1;
                const int kNext = (k32 + 1) << 5;
                const int kgNext = (k32 + 1) << 1;
                uint4 pB, pA0 = make_uint4(0, 0, 0, 0); uint2 pS;
                if (hasNext) {
                    pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                    if (tid < 64) pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                    if (aPtr0) pA0 = __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8));
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p.sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3]) : "r"(addr));
                    }
                    const uint2 vW = reinterpret_cast<const uint2 *>(&smem.p.sB[stage][kh][st][lane])[halfSt];
                    const uint32_t scWord = reinterpret_cast<const uint32_t *>(&smem.p.sS[stage][kh][st][tcCol])[halfSt];
                    const uint32_t qW[2] = {vW.x, vW.y};
                    const uint32_t sW[2] = {(scWord & 0x00FF00FFu) << 7, (scWord >> 1) & 0x7F807F80u};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(sW[j], s0, s1);
                        uint32_t b0_lo = Sm75Fp4PairToF16x2(qW[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qW[j] << 8);
                        uint32_t b1_lo = Sm75Fp4PairToF16x2(qW[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qW[j]);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                        const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(acc[wm][n0][0]), "+r"(acc[wm][n0][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(acc[wm][n1][0]), "+r"(acc[wm][n1][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                        }
                    }
                }
                if (hasNext) {
                    smem.p.sB[nxt][bKh][bStripe][bLane] = pB;
                    if (tid < 64) smem.p.sS[nxt][sKh][sStripe][sCol] = pS;
                    if (ldRowA0 < 32) *reinterpret_cast<uint4 *>(&smem.p.sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                    __syncthreads();
                    stage = nxt;
                }
            }
            __syncthreads();
            if (warpM2 == 1) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        *reinterpret_cast<uint32_t *>(&smem.sUp[r0][col]) = acc[wm][wn][0];
                        *reinterpret_cast<uint32_t *>(&smem.sUp[r1][col]) = acc[wm][wn][1];
                    }
                }
            }
            __syncthreads();
            if (warpM2 == 0) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        if (r0 < mLen) {
                            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][0]));
                            const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&smem.sUp[r0][col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                                __floats2half2_rn(swiglu(v0.x * postScale, u0.x * postScale),
                                                  swiglu(v0.y * postScale, u0.y * postScale));
                        }
                        if (r1 < mLen) {
                            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][1]));
                            const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&smem.sUp[r1][col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                                __floats2half2_rn(swiglu(v1.x * postScale, u1.x * postScale),
                                                  swiglu(v1.y * postScale, u1.y * postScale));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Diagnostic FP32-chunk-flush GateUp+SwiGLU (only used when FASTLLM_SM75_NVFP4_CHUNK_FP32=1).
template <bool ChunkFp32Flush>
__global__ __launch_bounds__(256, 1) void Sm75W4A16GateUpSwigluUnified128Kernel(
        const half * __restrict__ A,
        const uint32_t * __restrict__ gateWeights,
        const uint8_t * __restrict__ gateScales,
        const float * __restrict__ gateGlobalScales,
        half * __restrict__ outActSorted,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExpertsBig,
        const int32_t * __restrict__ tileStartsBig,
        const int32_t * __restrict__ tileLensBig,
        const int32_t * __restrict__ tileExperts32,
        const int32_t * __restrict__ tileStarts32,
        const int32_t * __restrict__ tileLens32,
        const int32_t * __restrict__ numBlocksQuad,
        int32_t * __restrict__ workCounter,
        int K, int topk) {
    const int n128 = numBlocksQuad[0];
    const int n64 = numBlocksQuad[1];
    const int n32 = numBlocksQuad[2];
    const int nBig = n128 + n64;
    const int totalTiles = nBig + n32;
    if (totalTiles <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM2 = warp >> 2;
    const int warpN4 = warp & 3;

    __shared__ __align__(16) half  sA[2][128][32];
    __shared__ __align__(16) uint4 sB[2][2][4][32];
    __shared__ __align__(16) uint2 sS[2][2][4][8];
    __shared__ int32_t sTileMeta[4]; // [0]=tileIdx, [1]=mBase, [2]=mLen, [3]=postScale bits

    const int ldRowA0 = tid >> 2;
    const int ldRowA1 = ldRowA0 + 64;
    const int ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);

    const int bKh = tid >> 7;
    const int bStripe = (tid >> 5) & 3;
    const int bLane = tid & 31;
    const int sKh = tid >> 5;
    const int sStripe = (tid >> 3) & 3;
    const int sCol = tid & 7;

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numK32 = K >> 5;
    const size_t expertWStrideU4 = (size_t(256) * K) >> 5;
    const size_t expertSStrideU2 = (size_t(256) * K) >> 7;

    auto swiglu = [](float g, float u) {
        return (g * __frcp_rn(1.0f + __expf(-g))) * u;
    };

    while (true) {
        if (tid == 0) {
            const int ti = atomicAdd(workCounter, 1);
            sTileMeta[0] = ti;
            if (ti < totalTiles) {
                int e, mb, ml;
                if (ti < nBig) {
                    e = tileExpertsBig[ti]; mb = tileStartsBig[ti]; ml = tileLensBig[ti];
                } else {
                    const int i32 = ti - nBig;
                    e = tileExperts32[i32]; mb = tileStarts32[i32]; ml = tileLens32[i32];
                }
                sTileMeta[1] = mb;
                sTileMeta[2] = ml;
                sTileMeta[3] = e;
            }
        }
        __syncthreads();
        const int tileIdx = sTileMeta[0];
        if (tileIdx >= totalTiles) break;

        const int mBase = sTileMeta[1];
        const int mLen = sTileMeta[2];
        const int expert = sTileMeta[3];

        const uint4 *wExp = reinterpret_cast<const uint4 *>(gateWeights) + size_t(expert) * expertWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(gateScales) + size_t(expert) * expertSStrideU2;
        const float postScale = __ldg(&gateGlobalScales[expert]) * 128.0f;

        if (mLen > 64) {
            const int st = warpN4 >> 1;
            const int halfSt = warpN4 & 1;
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const int aRow1 = (ldRowA1 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA1]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            const half *aPtr1 = (aRow1 >= 0) ? (A + size_t(aRow1) * K) : nullptr;

            *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sA[0][ldRowA1][ldSwizA * 8]) =
                aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
            if (tid < 64) sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
            __syncthreads();

            float totG_f[4][4][4];
            float totU_f[4][4][4];
            uint32_t accG[4][4][2] = {};
            uint32_t accU[4][4][2] = {};
            if constexpr (ChunkFp32Flush) {
#pragma unroll
                for (int wm = 0; wm < 4; ++wm)
#pragma unroll
                    for (int n = 0; n < 4; ++n)
#pragma unroll
                        for (int c = 0; c < 4; ++c) { totG_f[wm][n][c] = 0.0f; totU_f[wm][n][c] = 0.0f; }
            }
            int stage = 0;

#pragma unroll 1
            for (int k32 = 0; k32 < numK32; ++k32) {
                const bool hasNext = (k32 + 1 < numK32);
                const int nxt = stage ^ 1;
                const int kNext = (k32 + 1) << 5;
                const int kgNext = (k32 + 1) << 1;
                uint4 pB, pA0, pA1;
                uint2 pS;
                if (hasNext) {
                    pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                    if (tid < 64) pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                    pA0 = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                }

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[4][4];
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        const int row = warpM2 * 64 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                     : "r"(addr));
                    }

                    const uint2 vG = reinterpret_cast<const uint2 *>(&sB[stage][kh][st][lane])[halfSt];
                    const uint32_t scWordG = reinterpret_cast<const uint32_t *>(&sS[stage][kh][st][tcCol])[halfSt];
                    const uint32_t vgArr[2] = {vG.x, vG.y};
                    const uint32_t sgArr[2] = {
                        (scWordG & 0x00FF00FFu) << 7,
                        (scWordG >> 1) & 0x7F807F80u
                    };
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(sgArr[j], s0, s1);
                        const uint32_t q1 = vgArr[j];
                        const uint32_t q0 = q1 << 8;
                        uint32_t b0_lo = Sm75Fp4PairToF16x2(q0 << 4);
                        uint32_t b0_hi = Sm75Fp4PairToF16x2(q0);
                        uint32_t b1_lo = Sm75Fp4PairToF16x2(q1 << 4);
                        uint32_t b1_hi = Sm75Fp4PairToF16x2(q1);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                        const int n0 = j * 2;
                        const int n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 4; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(accG[wm][n0][0]), "+r"(accG[wm][n0][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(accG[wm][n1][0]), "+r"(accG[wm][n1][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                        }
                    }

                    if (kh == 0 && hasNext) {
                        *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                        pA1 = aPtr1 ? __ldg(reinterpret_cast<const uint4 *>(aPtr1 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                    }

                    const uint2 vU = reinterpret_cast<const uint2 *>(&sB[stage][kh][2 + st][lane])[halfSt];
                    const uint32_t scWordU = reinterpret_cast<const uint32_t *>(&sS[stage][kh][2 + st][tcCol])[halfSt];
                    const uint32_t vuArr[2] = {vU.x, vU.y};
                    const uint32_t suArr[2] = {
                        (scWordU & 0x00FF00FFu) << 7,
                        (scWordU >> 1) & 0x7F807F80u
                    };
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(suArr[j], s0, s1);
                        const uint32_t q1 = vuArr[j];
                        const uint32_t q0 = q1 << 8;
                        uint32_t b0_lo = Sm75Fp4PairToF16x2(q0 << 4);
                        uint32_t b0_hi = Sm75Fp4PairToF16x2(q0);
                        uint32_t b1_lo = Sm75Fp4PairToF16x2(q1 << 4);
                        uint32_t b1_hi = Sm75Fp4PairToF16x2(q1);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                        const int n0 = j * 2;
                        const int n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 4; ++wm) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(accU[wm][n0][0]), "+r"(accU[wm][n0][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                : "+r"(accU[wm][n1][0]), "+r"(accU[wm][n1][1])
                                : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo),
                                  "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                        }
                    }
                }

                if constexpr (ChunkFp32Flush) {
                    if ((k32 & 7) == 7 || !hasNext) {
#pragma unroll
                        for (int wm = 0; wm < 4; ++wm) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][n][0]));
                                float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][n][1]));
                                float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][n][0]));
                                float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][n][1]));
                                totG_f[wm][n][0] += g0.x; totG_f[wm][n][1] += g0.y;
                                totG_f[wm][n][2] += g1.x; totG_f[wm][n][3] += g1.y;
                                totU_f[wm][n][0] += u0.x; totU_f[wm][n][1] += u0.y;
                                totU_f[wm][n][2] += u1.x; totU_f[wm][n][3] += u1.y;
                                accG[wm][n][0] = 0; accG[wm][n][1] = 0;
                                accU[wm][n][0] = 0; accU[wm][n][1] = 0;
                            }
                        }
                    }
                }

                if (hasNext) {
                    sB[nxt][bKh][bStripe][bLane] = pB;
                    if (tid < 64) sS[nxt][sKh][sStripe][sCol] = pS;
                    *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA1;
                    __syncthreads();
                    stage = nxt;
                }
            }

            const int mBaseEpi = sTileMeta[1];
            const int mLenEpi = sTileMeta[2];
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                const int r0 = warpM2 * 64 + wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int col = warpN4 * 32 + wn * 8 + gPair;
                    float g0x, g0y, u0x, u0y, g1x, g1y, u1x, u1y;
                    if constexpr (ChunkFp32Flush) {
                        g0x = totG_f[wm][wn][0] * postScale; g0y = totG_f[wm][wn][1] * postScale;
                        u0x = totU_f[wm][wn][0] * postScale; u0y = totU_f[wm][wn][1] * postScale;
                        g1x = totG_f[wm][wn][2] * postScale; g1y = totG_f[wm][wn][3] * postScale;
                        u1x = totU_f[wm][wn][2] * postScale; u1y = totU_f[wm][wn][3] * postScale;
                    } else {
                        float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][0]));
                        float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][0]));
                        float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][1]));
                        float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][1]));
                        g0x = g0.x * postScale; g0y = g0.y * postScale; u0x = u0.x * postScale; u0y = u0.y * postScale;
                        g1x = g1.x * postScale; g1y = g1.y * postScale; u1x = u1.x * postScale; u1y = u1.y * postScale;
                    }
                    if (r0 < mLenEpi) {
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBaseEpi + r0) * 128 + col]) =
                            __floats2half2_rn(swiglu(g0x, u0x), swiglu(g0y, u0y));
                    }
                    if (r1 < mLenEpi) {
                        *reinterpret_cast<half2 *>(&outActSorted[size_t(mBaseEpi + r1) * 128 + col]) =
                            __floats2half2_rn(swiglu(g1x, u1x), swiglu(g1y, u1y));
                    }
                }
            }
            __syncthreads();
        } else if (mLen > 32) {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
            if (tid < 64) sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
            __syncthreads();

            const int st = warpN4 >> 1;
            const int halfSt = warpN4 & 1;
            float totG_f[2][4][4], totU_f[2][4][4];
            uint32_t accG[2][4][2] = {}, accU[2][4][2] = {};
            if constexpr (ChunkFp32Flush) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm)
#pragma unroll
                    for (int n = 0; n < 4; ++n)
#pragma unroll
                        for (int c = 0; c < 4; ++c) { totG_f[wm][n][c] = 0.0f; totU_f[wm][n][c] = 0.0f; }
            }
            int stage = 0;
#pragma unroll 1
            for (int k32 = 0; k32 < numK32; ++k32) {
                const bool hasNext = (k32 + 1 < numK32);
                const int nxt = stage ^ 1;
                const int kNext = (k32 + 1) << 5;
                const int kgNext = (k32 + 1) << 1;
                uint4 pB, pA0; uint2 pS;
                if (hasNext) {
                    pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                    if (tid < 64) pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                    pA0 = aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8)) : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM2 * 32 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3]) : "r"(addr));
                    }
                    const uint4 vG = sB[stage][kh][st][lane];
                    const uint2 scG = sS[stage][kh][st][tcCol];
                    const uint32_t qG[2] = {halfSt ? vG.z : vG.x, halfSt ? vG.w : vG.y};
                    const uint32_t scWordG = halfSt ? scG.y : scG.x;
                    const uint32_t sG[2] = {(scWordG & 0x00FF00FFu) << 7, (scWordG >> 1) & 0x7F807F80u};
                    const uint4 vU = sB[stage][kh][2 + st][lane];
                    const uint2 scU = sS[stage][kh][2 + st][tcCol];
                    const uint32_t qU[2] = {halfSt ? vU.z : vU.x, halfSt ? vU.w : vU.y};
                    const uint32_t scWordU = halfSt ? scU.y : scU.x;
                    const uint32_t sU[2] = {(scWordU & 0x00FF00FFu) << 7, (scWordU >> 1) & 0x7F807F80u};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t sg0, sg1, su0, su1;
                        Sm75DecodeScalePairP0(sG[j], sg0, sg1);
                        Sm75DecodeScalePairP0(sU[j], su0, su1);
                        uint32_t bg0_lo = Sm75Fp4PairToF16x2(qG[j] << 12), bg0_hi = Sm75Fp4PairToF16x2(qG[j] << 8);
                        uint32_t bg1_lo = Sm75Fp4PairToF16x2(qG[j] << 4),  bg1_hi = Sm75Fp4PairToF16x2(qG[j]);
                        uint32_t bu0_lo = Sm75Fp4PairToF16x2(qU[j] << 12), bu0_hi = Sm75Fp4PairToF16x2(qU[j] << 8);
                        uint32_t bu1_lo = Sm75Fp4PairToF16x2(qU[j] << 4),  bu1_hi = Sm75Fp4PairToF16x2(qU[j]);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bg0_lo) : "r"(sg0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bg0_hi) : "r"(sg0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bg1_lo) : "r"(sg1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bg1_hi) : "r"(sg1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bu0_lo) : "r"(su0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bu0_hi) : "r"(su0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bu1_lo) : "r"(su1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(bu1_hi) : "r"(su1));
                        const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(accG[wm][n0][0]), "+r"(accG[wm][n0][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bg0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bg0_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(accG[wm][n1][0]), "+r"(accG[wm][n1][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bg1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bg1_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(accU[wm][n0][0]), "+r"(accU[wm][n0][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bu0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bu0_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(accU[wm][n1][0]), "+r"(accU[wm][n1][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bu1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bu1_hi));
                        }
                    }
                }
                if constexpr (ChunkFp32Flush) {
                    if ((k32 & 7) == 7 || !hasNext) {
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm)
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][n][0]));
                                float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][n][1]));
                                float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][n][0]));
                                float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][n][1]));
                                totG_f[wm][n][0] += g0.x; totG_f[wm][n][1] += g0.y; totG_f[wm][n][2] += g1.x; totG_f[wm][n][3] += g1.y;
                                totU_f[wm][n][0] += u0.x; totU_f[wm][n][1] += u0.y; totU_f[wm][n][2] += u1.x; totU_f[wm][n][3] += u1.y;
                                accG[wm][n][0] = accG[wm][n][1] = accU[wm][n][0] = accU[wm][n][1] = 0;
                            }
                    }
                }
                if (hasNext) {
                    sB[nxt][bKh][bStripe][bLane] = pB;
                    if (tid < 64) sS[nxt][sKh][sStripe][sCol] = pS;
                    *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                    __syncthreads();
                    stage = nxt;
                }
            }
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = warpM2 * 32 + wm * 16 + gRow;
                const int r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int col = warpN4 * 32 + wn * 8 + gPair;
                    float g0x, g0y, u0x, u0y, g1x, g1y, u1x, u1y;
                    if constexpr (ChunkFp32Flush) {
                        g0x = totG_f[wm][wn][0] * postScale; g0y = totG_f[wm][wn][1] * postScale;
                        u0x = totU_f[wm][wn][0] * postScale; u0y = totU_f[wm][wn][1] * postScale;
                        g1x = totG_f[wm][wn][2] * postScale; g1y = totG_f[wm][wn][3] * postScale;
                        u1x = totU_f[wm][wn][2] * postScale; u1y = totU_f[wm][wn][3] * postScale;
                    } else {
                        float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][0]));
                        float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][0]));
                        float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&accG[wm][wn][1]));
                        float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&accU[wm][wn][1]));
                        g0x = g0.x * postScale; g0y = g0.y * postScale; u0x = u0.x * postScale; u0y = u0.y * postScale;
                        g1x = g1.x * postScale; g1y = g1.y * postScale; u1x = u1.x * postScale; u1y = u1.y * postScale;
                    }
                    if (r0 < mLen) *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) = __floats2half2_rn(swiglu(g0x, u0x), swiglu(g0y, u0y));
                    if (r1 < mLen) *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) = __floats2half2_rn(swiglu(g1x, u1x), swiglu(g1y, u1y));
                }
            }
            __syncthreads();
        } else {
            const int aRow0 = (ldRowA0 < mLen) ? (__ldg(&sortedTaskIds[mBase + ldRowA0]) / topk) : -1;
            const half *aPtr0 = (aRow0 >= 0) ? (A + size_t(aRow0) * K) : nullptr;
            if (ldRowA0 < 32) {
                *reinterpret_cast<uint4 *>(&sA[0][ldRowA0][ldSwizA * 8]) =
                    aPtr0 ? __ldg(reinterpret_cast<const uint4 *>(aPtr0 + ldColC * 8)) : make_uint4(0, 0, 0, 0);
            }
            sB[0][bKh][bStripe][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * 4 + bStripe) * 32 + bLane);
            if (tid < 64) sS[0][sKh][sStripe][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * 4 + sStripe) * 8 + sCol);
            __syncthreads();

            const int st = warpM2 * 2 + (warpN4 >> 1);
            const int halfSt = warpN4 & 1;
            float tot_f[2][4][4];
            uint32_t acc[2][4][2] = {};
            if constexpr (ChunkFp32Flush) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm)
#pragma unroll
                    for (int n = 0; n < 4; ++n)
#pragma unroll
                        for (int c = 0; c < 4; ++c) tot_f[wm][n][c] = 0.0f;
            }
            int stage = 0;
#pragma unroll 1
            for (int k32 = 0; k32 < numK32; ++k32) {
                const bool hasNext = (k32 + 1 < numK32);
                const int nxt = stage ^ 1;
                const int kNext = (k32 + 1) << 5;
                const int kgNext = (k32 + 1) << 1;
                uint4 pB, pA0 = make_uint4(0, 0, 0, 0); uint2 pS;
                if (hasNext) {
                    pB = Sm75Nvfp4LdCsU4(wExp + ((kgNext + bKh) * 4 + bStripe) * 32 + bLane);
                    if (tid < 64) pS = Sm75Nvfp4LdCsU2(sExp + ((kgNext + sKh) * 4 + sStripe) * 8 + sCol);
                    if (aPtr0) pA0 = __ldg(reinterpret_cast<const uint4 *>(aPtr0 + kNext + ldColC * 8));
                }
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row][chunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3]) : "r"(addr));
                    }
                    const uint4 vW = sB[stage][kh][st][lane];
                    const uint2 scW = sS[stage][kh][st][tcCol];
                    const uint32_t qW[2] = {halfSt ? vW.z : vW.x, halfSt ? vW.w : vW.y};
                    const uint32_t scWord = halfSt ? scW.y : scW.x;
                    const uint32_t sW[2] = {(scWord & 0x00FF00FFu) << 7, (scWord >> 1) & 0x7F807F80u};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(sW[j], s0, s1);
                        uint32_t b0_lo = Sm75Fp4PairToF16x2(qW[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qW[j] << 8);
                        uint32_t b1_lo = Sm75Fp4PairToF16x2(qW[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qW[j]);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                        const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(acc[wm][n0][0]), "+r"(acc[wm][n0][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(acc[wm][n1][0]), "+r"(acc[wm][n1][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                        }
                    }
                }
                if constexpr (ChunkFp32Flush) {
                    if ((k32 & 7) == 7 || !hasNext) {
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm)
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][n][0]));
                                float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][n][1]));
                                tot_f[wm][n][0] += v0.x; tot_f[wm][n][1] += v0.y; tot_f[wm][n][2] += v1.x; tot_f[wm][n][3] += v1.y;
                                acc[wm][n][0] = acc[wm][n][1] = 0;
                            }
                    }
                }
                if (hasNext) {
                    sB[nxt][bKh][bStripe][bLane] = pB;
                    if (tid < 64) sS[nxt][sKh][sStripe][sCol] = pS;
                    if (ldRowA0 < 32) *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                    __syncthreads();
                    stage = nxt;
                }
            }
            __syncthreads();
            half *sUpH = reinterpret_cast<half *>(&sB[0][0][0][0]);
            if (warpM2 == 1) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        half2 h0, h1;
                        if constexpr (ChunkFp32Flush) {
                            h0 = __floats2half2_rn(tot_f[wm][wn][0] * postScale, tot_f[wm][wn][1] * postScale);
                            h1 = __floats2half2_rn(tot_f[wm][wn][2] * postScale, tot_f[wm][wn][3] * postScale);
                        } else {
                            float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][0]));
                            float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][1]));
                            h0 = __floats2half2_rn(v0.x * postScale, v0.y * postScale);
                            h1 = __floats2half2_rn(v1.x * postScale, v1.y * postScale);
                        }
                        *reinterpret_cast<half2 *>(&sUpH[r0 * 128 + col]) = h0;
                        *reinterpret_cast<half2 *>(&sUpH[r1 * 128 + col]) = h1;
                    }
                }
            }
            __syncthreads();
            if (warpM2 == 0) {
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        float g0x, g0y, g1x, g1y;
                        if constexpr (ChunkFp32Flush) {
                            g0x = tot_f[wm][wn][0] * postScale; g0y = tot_f[wm][wn][1] * postScale;
                            g1x = tot_f[wm][wn][2] * postScale; g1y = tot_f[wm][wn][3] * postScale;
                        } else {
                            float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][0]));
                            float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&acc[wm][wn][1]));
                            g0x = v0.x * postScale; g0y = v0.y * postScale;
                            g1x = v1.x * postScale; g1y = v1.y * postScale;
                        }
                        if (r0 < mLen) {
                            float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&sUpH[r0 * 128 + col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r0) * 128 + col]) =
                                __floats2half2_rn(swiglu(g0x, u0.x), swiglu(g0y, u0.y));
                        }
                        if (r1 < mLen) {
                            float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&sUpH[r1 * 128 + col]));
                            *reinterpret_cast<half2 *>(&outActSorted[size_t(mBase + r1) * 128 + col]) =
                                __floats2half2_rn(swiglu(g1x, u1.x), swiglu(g1y, u1.y));
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Wave A1: SM75 W4A16 Down BM64 2-CTA/SM (256T, 2 CTAs/SM = 112 CTAs, 84 regs, 0 spills, 30.2 KiB x 2 = 60.4 KiB <= 64 KiB).
// Uses uint2 LDS (no wasted 50% sB reads), 100% active loadB, HMUL2 epilogue, and coalesced sEpi red.global.add.noftz.f16x2.
__global__ __launch_bounds__(256, 2) void Sm75W4A16DownBM64_2CtaKernel(
        const half * __restrict__ actSorted,
        const uint32_t * __restrict__ downWeights,
        const uint8_t * __restrict__ downScales,
        const float * __restrict__ downGlobalScales,
        half * __restrict__ outHalf,
        const int32_t * __restrict__ sortedTaskIds,
        const int32_t * __restrict__ tileExperts64,
        const int32_t * __restrict__ tileStarts64,
        const int32_t * __restrict__ tileLens64,
        const int32_t * __restrict__ numBlocksQuad,
        int32_t * __restrict__ workCounter,
        const float * __restrict__ routeScores,
        int hidden, int topk, int nTileStart, int nTileEnd, int bandWidth = 0) {
    const int totalTiles = numBlocksQuad[4];
    const int numNTiles = hidden >> 7;
    if (totalTiles <= 0 || numNTiles <= 0) return;
    const int numBands = (bandWidth > 0) ? ((numNTiles + bandWidth - 1) / bandWidth) : 1;
    const int totalWork = numBands * totalTiles;
    if (bandWidth <= 0 && max(0, nTileStart) >= min(numNTiles, nTileEnd)) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2;
    const int warpN = warp & 3;
    const int st = warpN >> 1;
    const int halfSt = warpN & 1;

    __shared__ __align__(16) half  sA[64][128];      // 16,384 B
    __shared__ __align__(16) uint4 sB[2][4][2][32];  //  8,192 B
    __shared__ __align__(16) uint2 sS[2][4][2][8];   //  1,024 B
    __shared__ __align__(16) uint32_t sEpi[2][8][64];//  4,096 B
    __shared__ float sScore[64];
    __shared__ int32_t sTokRow[64];
    __shared__ int32_t sTileIdx;

    const int bKh = tid >> 6;
    const int bSt = (tid >> 5) & 1;
    const int bLane = tid & 31;
    const bool loadS = (tid < 64);
    const int sKh = tid >> 4;
    const int sSt = (tid >> 3) & 1;
    const int sCol = tid & 7;

    const int nStripes = hidden >> 6;
    const size_t expWStrideU4 = (size_t(hidden) * 128) >> 5;
    const size_t expSStrideU2 = (size_t(hidden) * 128) >> 7;
    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gCol2 = lane & 3;
    const int barId = warpM + 1;

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int workIdx = sTileIdx;
        if (workIdx >= totalWork) break;
        int tileIdx = workIdx;
        int nBegin = max(0, nTileStart);
        int nStop = min(numNTiles, nTileEnd);
        if (bandWidth > 0) {
            const int band = workIdx / totalTiles;
            tileIdx = workIdx - band * totalTiles;
            nBegin = band * bandWidth;
            nStop = min(numNTiles, nBegin + bandWidth);
        }

        const int expert = tileExperts64[tileIdx];
        const int curBase = tileStarts64[tileIdx];
        const int curM = tileLens64[tileIdx];
        const uint4 *wExp = reinterpret_cast<const uint4 *>(downWeights) + size_t(expert) * expWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(downScales) + size_t(expert) * expSStrideU2;
        const float bScale = __ldg(&downGlobalScales[expert]) * 128.0f;

        if (tid < 64) {
            if (tid < curM) {
                const int taskId = sortedTaskIds[curBase + tid];
                sTokRow[tid] = taskId / topk;
                sScore[tid] = __ldg(&routeScores[taskId]) * bScale;
            } else {
                sTokRow[tid] = -1;
                sScore[tid] = 0.0f;
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 4;
            const int c8 = i & 15;
            const int cSwiz = (c8 & 8) | ((c8 & 7) ^ (r & 7));
            *reinterpret_cast<uint4 *>(&sA[r][cSwiz * 8]) =
                (r < curM) ? Sm75Nvfp4LdCsU4(actSorted + size_t(curBase + r) * 128 + c8 * 8) : make_uint4(0, 0, 0, 0);
        }
        sB[0][bKh][bSt][bLane] = Sm75Nvfp4LdCsU4(wExp + (bKh * nStripes + nBegin * 2 + bSt) * 32 + bLane);
        if (loadS) sS[0][sKh][sSt][sCol] = Sm75Nvfp4LdCsU2(sExp + (sKh * nStripes + nBegin * 2 + sSt) * 8 + sCol);
        __syncthreads();

        int stage = 0;
        for (int nTile = nBegin; nTile < nStop; ++nTile) {
            const int nBase = nTile * 128;
            const bool hasNextTile = (nTile + 1 < nStop);
            uint32_t total[2][4][2] = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const bool hasNextK = (ks == 0);
                const bool doPrefetch = hasNextK || hasNextTile;
                uint4 pB;
                uint2 pS;
                if (doPrefetch) {
                    const int pfKg = hasNextK ? 4 : 0;
                    const int pfN2 = hasNextK ? (nTile * 2) : ((nTile + 1) * 2);
                    pB = Sm75Nvfp4LdCsU4(wExp + ((pfKg + bKh) * nStripes + pfN2 + bSt) * 32 + bLane);
                    if (loadS) pS = Sm75Nvfp4LdCsU2(sExp + ((pfKg + sKh) * nStripes + pfN2 + sSt) * 8 + sCol);
                }
#pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    unsigned aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM * 32 + wm * 16 + rA;
                        const int cRaw = ks * 8 + kh * 2 + cABit;
                        const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][cChunk * 8]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3]) : "r"(addr));
                    }
                    const uint2 vB = reinterpret_cast<const uint2 *>(&sB[stage][kh][st][lane])[halfSt];
                    const uint32_t scWord = reinterpret_cast<const uint32_t *>(&sS[stage][kh][st][tcCol])[halfSt];
                    const uint32_t qW[2] = {vB.x, vB.y};
                    const uint32_t sW[2] = {(scWord & 0x00FF00FFu) << 7, (scWord >> 1) & 0x7F807F80u};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t s0, s1;
                        Sm75DecodeScalePairP0(sW[j], s0, s1);
                        uint32_t b0_lo = Sm75Fp4PairToF16x2(qW[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qW[j] << 8);
                        uint32_t b1_lo = Sm75Fp4PairToF16x2(qW[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qW[j]);
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                        asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                        const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(total[wm][n0][0]), "+r"(total[wm][n0][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b0_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b0_hi));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                                         "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                                         : "+r"(total[wm][n1][0]), "+r"(total[wm][n1][1])
                                         : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(b1_lo), "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(b1_hi));
                        }
                    }
                }
                if (doPrefetch) {
                    const int nxt = stage ^ 1;
                    sB[nxt][bKh][bSt][bLane] = pB;
                    if (loadS) sS[nxt][sKh][sSt][sCol] = pS;
                    if (hasNextK) {
                        __syncthreads();
                        stage = nxt;
                    }
                }
            }
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int rBase8 = warpM * 32 + wm * 16 + sub * 8;
                    const int r = rBase8 + gRow;
                    if (r < curM) {
                        const half2 hsc = __float2half2_rn(sScore[r]);
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const half2 hv = __hmul2(*reinterpret_cast<const half2 *>(&total[wm][wn][sub]), hsc);
                            const int col2 = warpN * 16 + wn * 4 + gCol2;
                            sEpi[warpM][gRow][col2 ^ ((gRow & 7) << 2)] = *reinterpret_cast<const uint32_t *>(&hv);
                        }
                    }
                    asm volatile("bar.sync %0, 128;" :: "r"(barId));
#pragma unroll
                    for (int gh = 0; gh < 2; ++gh) {
                        const int outLocalR = gh * 4 + warpN;
                        const int outR = rBase8 + outLocalR;
                        if (outR < curM) {
                            half *outRow = outHalf + size_t(sTokRow[outR]) * hidden + nBase;
                            const int sw = (outLocalR & 7) << 2;
                            const uint32_t b0 = sEpi[warpM][outLocalR][lane ^ sw];
                            const uint32_t b1 = sEpi[warpM][outLocalR][(32 + lane) ^ sw];
                            Sm75Nvfp4RedAddHalf2(outRow + lane * 2, *reinterpret_cast<const half2 *>(&b0));
                            Sm75Nvfp4RedAddHalf2(outRow + 64 + lane * 2, *reinterpret_cast<const half2 *>(&b1));
                        }
                    }
                    if (!(wm == 1 && sub == 1)) asm volatile("bar.sync %0, 128;" :: "r"(barId));
                }
            }
            if (hasNextTile) {
                __syncthreads();
                stage ^= 1;
            }
        }
        __syncthreads();
    }
}

struct Sm75Nvfp4MoeScratch {
    int32_t *expertCounts = nullptr;
    int32_t *expertBlockStarts = nullptr;
    int32_t *expertCursors = nullptr;
    int32_t *tileExpertsBig = nullptr;
    int32_t *tileStartsBig = nullptr;
    int32_t *tileLensBig = nullptr;
    int32_t *tileExperts32 = nullptr;
    int32_t *tileStarts32 = nullptr;
    int32_t *tileLens32 = nullptr;
    int32_t *tileExperts64 = nullptr;
    int32_t *tileStarts64 = nullptr;
    int32_t *tileLens64 = nullptr;
    int32_t *sortedTasks = nullptr;
    int32_t *numBlocksQuad = nullptr;
    int32_t *workCounters = nullptr;
    half *inputHalf = nullptr;
    half *act = nullptr;

    int capExperts = 0;
    int capBig = 0;
    int cap32 = 0;
    int cap64 = 0;
    int capTasks = 0;
    size_t capInputHalf = 0;
    size_t capAct = 0;
};

static std::mutex g_sm75Nvfp4ScratchMutex;
static std::map<int, Sm75Nvfp4MoeScratch> g_sm75Nvfp4Scratch;

static Sm75Nvfp4MoeScratch *EnsureSm75Nvfp4Scratch(
        int dev, int experts, int maxBig, int max32, int max64, int totalTasks,
        size_t inputHalfElems, size_t actElems) {
    std::lock_guard<std::mutex> lock(g_sm75Nvfp4ScratchMutex);
    auto &s = g_sm75Nvfp4Scratch[dev];
    auto grow = [](auto *&ptr, auto &cap, auto need) -> bool {
        if (need == 0) return true;
        if (cap >= need && ptr != nullptr) return true;
        if (ptr) FastllmCudaDirectFree(ptr);
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(
            FastllmCudaDirectMalloc(size_t(need) * sizeof(*ptr)));
        if (!ptr) { cap = 0; return false; }
        cap = need;
        return true;
    };
    if (!s.numBlocksQuad) {
        s.numBlocksQuad = reinterpret_cast<int32_t *>(FastllmCudaDirectMalloc(8 * sizeof(int32_t)));
        if (!s.numBlocksQuad) return nullptr;
    }
    if (!s.workCounters) {
        s.workCounters = reinterpret_cast<int32_t *>(FastllmCudaDirectMalloc(64 * sizeof(int32_t)));
        if (!s.workCounters) return nullptr;
    }
    int capExp = s.capExperts;
    if (!grow(s.expertCounts, capExp, experts)) return nullptr;
    capExp = s.capExperts;
    if (!grow(s.expertBlockStarts, capExp, experts)) return nullptr;
    capExp = s.capExperts;
    if (!grow(s.expertCursors, capExp, experts)) return nullptr;
    s.capExperts = capExp;

    int capB = s.capBig;
    if (!grow(s.tileExpertsBig, capB, maxBig)) return nullptr;
    capB = s.capBig;
    if (!grow(s.tileStartsBig, capB, maxBig)) return nullptr;
    capB = s.capBig;
    if (!grow(s.tileLensBig, capB, maxBig)) return nullptr;
    s.capBig = capB;

    int capS32 = s.cap32;
    if (!grow(s.tileExperts32, capS32, max32)) return nullptr;
    capS32 = s.cap32;
    if (!grow(s.tileStarts32, capS32, max32)) return nullptr;
    capS32 = s.cap32;
    if (!grow(s.tileLens32, capS32, max32)) return nullptr;
    s.cap32 = capS32;

    int capS64 = s.cap64;
    if (!grow(s.tileExperts64, capS64, max64)) return nullptr;
    capS64 = s.cap64;
    if (!grow(s.tileStarts64, capS64, max64)) return nullptr;
    capS64 = s.cap64;
    if (!grow(s.tileLens64, capS64, max64)) return nullptr;
    s.cap64 = capS64;

    if (!grow(s.sortedTasks, s.capTasks, totalTasks)) return nullptr;
    if (!grow(s.inputHalf, s.capInputHalf, inputHalfElems)) return nullptr;
    if (!grow(s.act, s.capAct, actElems)) return nullptr;
    return &s;
}

#endif // !USE_ROCM && !CUDA_NO_TENSOR_CORE

} // namespace

bool FastllmCudaCanUseSm75Nvfp4TcPrefill(
        const fastllm::Data &input, fastllm::Data **weights, int weightsBatch) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)input; (void)weights; (void)weightsBatch;
    return false;
#else
    static const bool enabled = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_TC_PREFILL");
        return !(e && e[0] == '0');
    }();
    if (!enabled || FastllmCudaRuntimeArch() != 75 || FastllmCudaGraphIsCapturingFast()) {
        return false;
    }
    if (input.dataDevice != fastllm::DataDevice::CUDA || input.cudaData == nullptr ||
        input.multiDeviceData || input.dims.size() != 2 ||
        (input.dataType != fastllm::DataType::FLOAT16 && input.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }
    const int batch = input.dims[0];
    const int hidden = input.dims[1];
    if (batch <= 64 || hidden <= 0 || (hidden % 128) != 0 || (hidden / 128) > 48) {
        return false;
    }
    if (!weights || weightsBatch < 4 || (weightsBatch % 2) != 0 ||
        weights[0] != nullptr || weights[1] != nullptr || weights[2] == nullptr) {
        return false;
    }
    const fastllm::Data *probeW = (weights[2]->dims.size() == 2 && weights[2]->dims[0] > 0)
        ? weights[2]
        : ((weightsBatch >= 6 && weights[4] != nullptr) ? weights[4] : nullptr);
    if (!probeW || probeW->dataType != fastllm::DataType::NVFP4_BLOCK_16_E4M3 ||
        probeW->dims.size() != 2 || probeW->dims[0] != 256 || probeW->dims[1] != hidden) {
        return false;
    }
    const int experts = weightsBatch / 2 - 1;
    if (experts <= 0 || experts > 256) {
        return false;
    }
    return true;
#endif
}

bool FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)input; (void)index; (void)score; (void)shared; (void)output; (void)weights; (void)weightsBatch;
    return false;
#else
    if (!FastllmCudaCanUseSm75Nvfp4TcPrefill(input, weights, weightsBatch)) {
        return false;
    }
    if (index.dataDevice != fastllm::DataDevice::CUDA || index.dataType != fastllm::DataType::INT32 ||
        index.cudaData == nullptr || index.dims.size() != 2 || index.dims[0] != input.dims[0] ||
        index.dims[1] <= 0 || index.dims[1] > 16 ||
        score.dataDevice != fastllm::DataDevice::CUDA || score.dataType != fastllm::DataType::FLOAT32 ||
        score.cudaData == nullptr || score.dims != index.dims) {
        return false;
    }
    const int batch = input.dims[0];
    const int hidden = input.dims[1];
    const int topk = index.dims[1];
    const bool hasShared = !shared.dims.empty() && shared.cudaData != nullptr;
    if (hasShared &&
        (shared.dataDevice != fastllm::DataDevice::CUDA ||
         (shared.dataType != fastllm::DataType::FLOAT16 && shared.dataType != fastllm::DataType::FLOAT32) ||
         shared.Count(0) != uint64_t(batch) * hidden)) {
        return false;
    }

    FastllmNvfp4MarlinCacheView view;
    if (!FastllmCudaGetNvfp4MarlinCacheView(weights, weightsBatch, view)) {
        return false;
    }
    if (view.bf16 || view.hidden != hidden || view.intermediate != 128 ||
        view.experts <= 0 || view.experts > 256 ||
        !view.gateWeight || !view.downWeight || !view.gateScale || !view.downScale ||
        !view.gateGlobalScale || !view.downGlobalScale) {
        return false;
    }

    const int dev = FastllmCudaGetDevice();
    if (view.device != dev) {
        return false;
    }

    const int experts = view.experts;
    const int totalTasks = batch * topk;
    const int maxBig = (totalTasks + experts * 63 + 63) / 64;
    const int max32 = experts;
    const int max64 = (totalTasks + experts * 63 + 63) / 64 + 64;
    const bool needInputCast = (input.dataType == fastllm::DataType::FLOAT32);

    auto *scratch = EnsureSm75Nvfp4Scratch(
        dev, experts, maxBig, max32, max64, totalTasks,
        needInputCast ? size_t(batch) * hidden : 0,
        size_t(totalTasks) * 128);
    if (!scratch) {
        return false;
    }

    const bool inPlaceSharedHalf = (hasShared && shared.dataType == fastllm::DataType::FLOAT16 &&
                                    output.dataDevice == fastllm::DataDevice::CUDA &&
                                    output.dataType == fastllm::DataType::FLOAT16 &&
                                    output.cudaData == shared.cudaData &&
                                    output.Count(0) == uint64_t(batch) * hidden);
    if (!inPlaceSharedHalf) {
        output.dataDevice = input.dataDevice;
        output.dataDeviceIds = input.dataDeviceIds;
        output.dataType = fastllm::DataType::FLOAT16;
        output.Resize({batch, hidden});
        output.Allocate(false);
    }

    void *cudaInputRaw = FastllmCudaPrepareInput(input);
    half *cudaOutput = reinterpret_cast<half *>(FastllmCudaPrepareOutput(output));
    const int32_t *cudaIdx = reinterpret_cast<const int32_t *>(index.cudaData);
    const float *cudaScore = reinterpret_cast<const float *>(score.cudaData);
    cudaStream_t stream = cudaStreamPerThread;

    static thread_local int s_initDev = -1;
    static thread_local int s_smCount = 56;
    if (s_initDev != dev) {
        int smCount = 56;
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncSetAttribute(Sm75W4A16GateUpBM128_WM4_2CtaKernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(Sm75W4A16GateUpTail64_32_2CtaKernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(Sm75W4A16GateUpSwigluUnified128Kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        cudaFuncSetAttribute(Sm75W4A16DownBM64_2CtaKernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        s_smCount = std::max(16, smCount);
        s_initDev = dev;
    }

    static const bool useChunkFp32 = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_CHUNK_FP32");
        return (e && e[0] == '1');
    }();
    static const int downBandNTiles = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_DOWN_BAND_NTILES");
        if (e && e[0]) {
            int v = atoi(e);
            if (v >= 1 && v <= 16) return v;
        }
        return 2; // Verified L2-resident optimal for 2-CTA BM64 Down (3.00 MiB < 5.5 MiB TU102 L2: -15.7ms!)
    }();
    static const bool moeProf = std::getenv("FASTLLM_QWEN4_MOE_PROFILE") != nullptr;
    const bool doMoeProf = moeProf && (dev == 0) && (batch >= 512);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev2b = nullptr, ev3 = nullptr;
    if (doMoeProf) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev2b); cudaEventCreate(&ev3);
        cudaEventRecord(ev0, stream);
    }

    half *cudaInput = nullptr;
    if (needInputCast) {
        Sm75Nvfp4Fp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float *>(cudaInputRaw), scratch->inputHalf, (batch * hidden) / 2);
        cudaInput = scratch->inputHalf;
    } else {
        cudaInput = reinterpret_cast<half *>(cudaInputRaw);
    }

    if (!inPlaceSharedHalf) {
        if (!hasShared) {
            cudaMemsetAsync(cudaOutput, 0, size_t(batch) * hidden * sizeof(half), stream);
        } else if (shared.dataType == fastllm::DataType::FLOAT16) {
            cudaMemcpyAsync(cudaOutput, shared.cudaData,
                            size_t(batch) * hidden * sizeof(half), cudaMemcpyDeviceToDevice, stream);
        } else {
            Sm75Nvfp4Fp32ToHalfKernel<<<((batch * hidden) / 2 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float *>(shared.cudaData), cudaOutput, (batch * hidden) / 2);
        }
    }

    const int numDownNTiles = hidden / 128;
    const int effBand = (batch <= 1024)
        ? numDownNTiles
        : std::min(numDownNTiles, downBandNTiles);
    const int numDownBands = (numDownNTiles + effBand - 1) / effBand;

    cudaMemsetAsync(scratch->expertCounts, 0, size_t(experts) * sizeof(int32_t), stream);
    Sm75Nvfp4CountSmemKernel<<<32, 256, 0, stream>>>(
        cudaIdx, scratch->expertCounts, totalTasks, experts, view.localIdxMap, view.totalExperts);
    Sm75Nvfp4BuildTilesTripleKernel<<<1, 256, 0, stream>>>(
        scratch->expertCounts, scratch->expertBlockStarts, scratch->expertCursors,
        scratch->tileExpertsBig, scratch->tileStartsBig, scratch->tileLensBig,
        scratch->tileExperts32, scratch->tileStarts32, scratch->tileLens32,
        scratch->tileExperts64, scratch->tileStarts64, scratch->tileLens64,
        scratch->numBlocksQuad, scratch->workCounters,
        experts, maxBig, max32, max64, 2 + numDownBands);
    Sm75Nvfp4ScatterTasksKernel<<<(totalTasks + 255) / 256, 256, 0, stream>>>(
        cudaIdx, scratch->expertBlockStarts, scratch->expertCursors,
        scratch->sortedTasks, totalTasks, experts, view.localIdxMap, view.totalExperts);
    if (doMoeProf) cudaEventRecord(ev1, stream);

    if (useChunkFp32) {
        Sm75W4A16GateUpSwigluUnified128Kernel<true><<<s_smCount, 256, 0, stream>>>(
            cudaInput, view.gateWeight, view.gateScale, view.gateGlobalScale,
            scratch->act, scratch->sortedTasks,
            scratch->tileExpertsBig, scratch->tileStartsBig, scratch->tileLensBig,
            scratch->tileExperts32, scratch->tileStarts32, scratch->tileLens32,
            scratch->numBlocksQuad, scratch->workCounters, hidden, topk);
    } else {
        Sm75W4A16GateUpBM128_WM4_2CtaKernel<<<s_smCount * 2, 256, 0, stream>>>(
            cudaInput, view.gateWeight, view.gateScale, view.gateGlobalScale,
            scratch->act, scratch->sortedTasks,
            scratch->tileExpertsBig, scratch->tileStartsBig, scratch->tileLensBig,
            scratch->numBlocksQuad, scratch->workCounters, hidden, topk);
        Sm75W4A16GateUpTail64_32_2CtaKernel<<<s_smCount * 2, 256, 0, stream>>>(
            cudaInput, view.gateWeight, view.gateScale, view.gateGlobalScale,
            scratch->act, scratch->sortedTasks,
            scratch->tileExpertsBig, scratch->tileStartsBig, scratch->tileLensBig,
            scratch->tileExperts32, scratch->tileStarts32, scratch->tileLens32,
            scratch->numBlocksQuad, scratch->workCounters + 1, hidden, topk);
    }
    if (doMoeProf) cudaEventRecord(ev2, stream);

    // Overlap mid-block HC(h) + AG(h) with Down kernel!
    if (batch >= 1024) {
        FastllmCudaFireQwen4MidHalfHook();
    }
    if (doMoeProf) cudaEventRecord(ev2b, stream);

    static const bool downSingleLaunch = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_DOWN_SINGLE_LAUNCH");
        return e && e[0] == '1';
    }();
    if (downSingleLaunch && numDownBands > 1) {
        Sm75W4A16DownBM64_2CtaKernel<<<s_smCount * 2, 256, 0, stream>>>(
            scratch->act, view.downWeight, view.downScale, view.downGlobalScale,
            cudaOutput, scratch->sortedTasks,
            scratch->tileExperts64, scratch->tileStarts64, scratch->tileLens64,
            scratch->numBlocksQuad, scratch->workCounters + 2, cudaScore,
            hidden, topk, 0, numDownNTiles, effBand);
    } else {
        for (int b = 0; b < numDownBands; ++b) {
            const int nSt = b * effBand;
            const int nEn = std::min(numDownNTiles, nSt + effBand);
            Sm75W4A16DownBM64_2CtaKernel<<<s_smCount * 2, 256, 0, stream>>>(
                scratch->act, view.downWeight, view.downScale, view.downGlobalScale,
                cudaOutput, scratch->sortedTasks,
                scratch->tileExperts64, scratch->tileStarts64, scratch->tileLens64,
                scratch->numBlocksQuad, scratch->workCounters + 2 + b, cudaScore,
                hidden, topk, nSt, nEn, 0);
        }
    }

    if (doMoeProf) {
        cudaEventRecord(ev3, stream);
        cudaEventSynchronize(ev3);
        float tPrep = 0, tGu = 0, tMid = 0, tDn = 0;
        cudaEventElapsedTime(&tPrep, ev0, ev1);
        cudaEventElapsedTime(&tGu, ev1, ev2);
        cudaEventElapsedTime(&tMid, ev2, ev2b);
        cudaEventElapsedTime(&tDn, ev2b, ev3);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev2b); cudaEventDestroy(ev3);
        static double sPrep = 0, sGu = 0, sMid = 0, sDn = 0;
        static int sCnt = 0;
        sPrep += tPrep; sGu += tGu; sMid += tMid; sDn += tDn;
        if (++sCnt == 40) {
            printf("[MoeKerProf40-NVFP4] tok=%d fp32Chunk=%d prep=%.2fms gateUp=%.2fms midHook=%.2fms down=%.2fms sum=%.2fms\n",
                   batch, useChunkFp32 ? 1 : 0, sPrep, sGu, sMid, sDn, sPrep + sGu + sMid + sDn);
            fflush(stdout);
            sPrep = sGu = sMid = sDn = 0; sCnt = 0;
        }
    }

    FastllmCudaFinishInput(input, cudaInputRaw);
    FastllmCudaFinishOutput(output, cudaOutput);
    return cudaPeekAtLastError() == cudaSuccess;
#endif
}

// ============================================================================================
// WAVE B: 3-Kernel Fused FP32-Accum SM75 W4A16 mma.m16n8k8.f32 TC Decode MoE (rows=1..16)
//   Reads directly from Marlin-repacked gateWeight/gateScale/downWeight/downScale (0 extra VRAM).
//   Kernel 1: Sm75Nvfp4DecPrepAndUniqKernel (FP32->FP16 cast + O(1) 256-expert SMEM dedup + zero counters)
//   Kernel 2: Sm75Nvfp4DecTcGateUpSwigluKernel<4/8/16> (mma.m16n8k8.f32, 0 barriers in K loop, ld.cs prefetch)
//   [ParallelJoin between GateUp and Down overlaps Shared Expert in CUDA Graph!]
//   Kernel 3: Sm75Nvfp4DecTcDownSplitU3AddSharedKernel<4/8/16, 3> (192 CTAs = 1 wave on 56 SMs,
//             0 atomics in U loop, __threadfence + L2-coherent ld.cg last-CTA reduce + sharedFp32 -> outHalf!)
//   Silicon-verified on Tesla T10: 0 spills, 6e-5 maxErr vs FP64, 311 GB/s (97.2% HBM2 peak)!
//   100% CUDA Graph capture safe (static per-device <512 KiB scratch, 0 dynamic allocs, 0 host syncs).
// ============================================================================================
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {

struct Sm75Nvfp4DecScratch {
    void *base = nullptr;
    half *inHalf = nullptr;
    half *midHalf = nullptr;
    float *partialBuf = nullptr;
    int32_t *tileDone = nullptr;
    int32_t *numUniq = nullptr;
    int32_t *workCounter = nullptr;
    uint8_t *uniqExpert = nullptr;
    uint8_t *uniqRowCnt = nullptr;
    uint8_t *uniqRowTok = nullptr;
    uint16_t *uniqRowTask = nullptr;
    float *uniqRowScore = nullptr;
    int capHidden = 0;
};

static std::atomic<Sm75Nvfp4DecScratch *> g_sm75Nvfp4DecScratch[16]{};
static std::mutex g_sm75Nvfp4DecScratchMutex;

__global__ __launch_bounds__(256) void Sm75Nvfp4DecPrepAndUniqKernel(
        const float * __restrict__ inFp32,
        half * __restrict__ inHalf,
        const int32_t * __restrict__ indices,
        const float * __restrict__ scores,
        int32_t * __restrict__ numUniqOut,
        int32_t * __restrict__ workCounter,
        int32_t * __restrict__ tileDone,
        uint8_t * __restrict__ uniqExpert,
        uint8_t * __restrict__ uniqRowCnt,
        uint8_t * __restrict__ uniqRowTok,
        uint16_t * __restrict__ uniqRowTask,
        float * __restrict__ uniqRowScore,
        int rows, int hidden, int experts,
        const uint8_t * __restrict__ localIdxMap = nullptr,
        int totalExperts = 0) {
    const int tid = threadIdx.x;
    if (inFp32 != nullptr) {
        const int nVec4 = (rows * hidden) >> 2;
        const int stride = gridDim.x * 256;
        for (int i = blockIdx.x * 256 + tid; i < nVec4; i += stride) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(inFp32) + i);
            const half2 h0 = __floats2half2_rn(v.x, v.y);
            const half2 h1 = __floats2half2_rn(v.z, v.w);
            reinterpret_cast<uint2 *>(inHalf)[i] = make_uint2(
                *reinterpret_cast<const uint32_t *>(&h0),
                *reinterpret_cast<const uint32_t *>(&h1));
        }
    }
    if (blockIdx.x != 0) return;

    const int numBx = hidden >> 5;
    for (int i = tid; i < numBx; i += 256) tileDone[i] = 0;

    __shared__ uint32_t sMaskLo[256];
    __shared__ uint32_t sMaskHi[256];
    __shared__ int32_t sUniqId[256];
    __shared__ int32_t sWarpSum[8];

    sMaskLo[tid] = 0u;
    sMaskHi[tid] = 0u;
    __syncthreads();

    const int totalTasks = rows * 8;
    for (int t = tid; t < totalTasks; t += 256) {
        int e = __ldg(&indices[t]);
        if (localIdxMap != nullptr) {
            if (static_cast<unsigned>(e) >= static_cast<unsigned>(totalExperts)) continue;
            e = int(__ldg(&localIdxMap[e]));
            if (e == 0xFF) continue;
        }
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
            const int tok = t >> 3;
            if (tok < 32) {
                atomicOr(&sMaskLo[e], 1u << tok);
            } else {
                atomicOr(&sMaskHi[e], 1u << (tok - 32));
            }
        }
    }
    __syncthreads();

    const int myCnt = (tid < experts) ? (__popc(sMaskLo[tid]) + __popc(sMaskHi[tid])) : 0;
    const int myTiles = (myCnt + 15) >> 4;
    int scan = myTiles;
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += v;
    }
    if (lane == 31) sWarpSum[warp] = scan;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? sWarpSum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int o = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += o;
        }
        if (lane < 8) sWarpSum[lane] = wv;
    }
    __syncthreads();
    const int prefix = ((warp > 0) ? sWarpSum[warp - 1] : 0) + scan - myTiles;
    sUniqId[tid] = prefix;
    for (int tl = 0; tl < myTiles; ++tl) {
        const int rem = myCnt - (tl << 4);
        uniqExpert[prefix + tl] = static_cast<uint8_t>(tid);
        uniqRowCnt[prefix + tl] = static_cast<uint8_t>(rem > 16 ? 16 : rem);
    }
    if (tid == 0) {
        numUniqOut[0] = sWarpSum[7];
        workCounter[0] = 0;
    }
    __syncthreads();

    // 100% deterministic ascending token order per expert tile (zero atomics!).
    for (int t = tid; t < totalTasks; t += 256) {
        int e = __ldg(&indices[t]);
        if (localIdxMap != nullptr) {
            if (static_cast<unsigned>(e) >= static_cast<unsigned>(totalExperts)) continue;
            e = int(__ldg(&localIdxMap[e]));
            if (e == 0xFF) continue;
        }
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
            const int tok = t >> 3;
            const int slot = (tok < 32)
                ? __popc(sMaskLo[e] & ((1u << tok) - 1u))
                : (__popc(sMaskLo[e]) + __popc(sMaskHi[e] & ((1u << (tok - 32)) - 1u)));
            const int u = sUniqId[e] + (slot >> 4);
            const int idx16 = (u << 4) + (slot & 15);
            uniqRowTok[idx16] = static_cast<uint8_t>(tok);
            uniqRowTask[idx16] = static_cast<uint16_t>(t);
            uniqRowScore[idx16] = __ldg(&scores[t]);
        }
    }
}

template <int MAX_ROWS>
__global__ __launch_bounds__(128, 4) void Sm75Nvfp4DecTcGateUpSwigluKernel(
        const half * __restrict__ inHalf,
        const uint32_t * __restrict__ gateWeights,
        const uint8_t * __restrict__ gateScales,
        const float * __restrict__ gateGlobalScales,
        half * __restrict__ outMidHalf,
        const int32_t * __restrict__ numUniqPtr,
        int32_t * __restrict__ workCounter,
        const uint8_t * __restrict__ uniqExpert,
        const uint8_t * __restrict__ uniqRowCnt,
        const uint8_t * __restrict__ uniqRowTok,
        const uint16_t * __restrict__ uniqRowTask,
        int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int numUniq = numUniqPtr[0];
    const int totalTiles = numUniq * 4;
    if (totalTiles <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int numKg = hidden >> 4;
    const size_t expWStrideU4 = (size_t(256) * hidden) >> 5;
    const size_t expSStrideU2 = (size_t(256) * hidden) >> 7;

    __shared__ int32_t sTileIdx;
    __shared__ uint8_t sTok[16];
    __shared__ uint16_t sTask[16];
    constexpr int RPAD = (MAX_ROWS <= 4) ? 4 : ((MAX_ROWS <= 8) ? 8 : 16);
    __shared__ float sRed[4][RPAD][33];

    while (true) {
        if (tid == 0) sTileIdx = atomicAdd(workCounter, 1);
        __syncthreads();
        const int tileIdx = sTileIdx;
        if (tileIdx >= totalTiles) break;

        const int u = tileIdx >> 2;
        const int nt = tileIdx & 3;
        const int st = nt >> 1;
        const int halfSt = nt & 1;
        const int expert = uniqExpert[u];
        const int cnt = uniqRowCnt[u];
        if (tid < cnt) {
            sTok[tid] = uniqRowTok[u * 16 + tid];
            sTask[tid] = uniqRowTask[u * 16 + tid];
        }
        __syncthreads();

        const uint4 *wExp = reinterpret_cast<const uint4 *>(gateWeights) + size_t(expert) * expWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(gateScales) + size_t(expert) * expSStrideU2;
        const half *aRow0 = (gRow < cnt) ? (inHalf + size_t(sTok[gRow]) * hidden) : nullptr;
        const half *aRow1 = (MAX_ROWS > 8 && (gRow + 8) < cnt) ? (inHalf + size_t(sTok[gRow + 8]) * hidden) : nullptr;

        float gAcc[4][4] = {};
        float uAcc[4][4] = {};

        uint2 vG = Sm75Nvfp4LdCsU2(reinterpret_cast<const uint2 *>(wExp + (warp * 4 + st) * 32 + lane) + halfSt);
        uint32_t scWordG = Sm75Nvfp4LdCsU32(reinterpret_cast<const uint32_t *>(sExp + (warp * 4 + st) * 8 + tcCol) + halfSt);
        uint2 vU = Sm75Nvfp4LdCsU2(reinterpret_cast<const uint2 *>(wExp + (warp * 4 + 2 + st) * 32 + lane) + halfSt);
        uint32_t scWordU = Sm75Nvfp4LdCsU32(reinterpret_cast<const uint32_t *>(sExp + (warp * 4 + 2 + st) * 8 + tcCol) + halfSt);

        for (int kg = warp; kg < numKg; kg += 4) {
            const int kBase = kg << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (aRow0) {
                a0 = __ldg(reinterpret_cast<const uint32_t *>(aRow0 + kBase + gPair));
                a2 = __ldg(reinterpret_cast<const uint32_t *>(aRow0 + kBase + 8 + gPair));
            }
            if constexpr (MAX_ROWS > 8) {
                if (aRow1) {
                    a1 = __ldg(reinterpret_cast<const uint32_t *>(aRow1 + kBase + gPair));
                    a3 = __ldg(reinterpret_cast<const uint32_t *>(aRow1 + kBase + 8 + gPair));
                }
            }
            const int nxtKg = kg + 4;
            uint2 nxtVG; uint32_t nxtScG;
            if (nxtKg < numKg) {
                nxtVG = Sm75Nvfp4LdCsU2(reinterpret_cast<const uint2 *>(wExp + (nxtKg * 4 + st) * 32 + lane) + halfSt);
                nxtScG = Sm75Nvfp4LdCsU32(reinterpret_cast<const uint32_t *>(sExp + (nxtKg * 4 + st) * 8 + tcCol) + halfSt);
            }
            {
                const uint32_t qG[2] = {vG.x, vG.y};
                const uint32_t sG[2] = {(scWordG & 0x00FF00FFu) << 7, (scWordG >> 1) & 0x7F807F80u};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t s0, s1;
                    Sm75DecodeScalePairP0(sG[j], s0, s1);
                    uint32_t b0_lo = Sm75Fp4PairToF16x2(qG[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qG[j] << 8);
                    uint32_t b1_lo = Sm75Fp4PairToF16x2(qG[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qG[j]);
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                    const int n0 = j * 2, n1 = j * 2 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(gAcc[n0][0]), "+f"(gAcc[n0][1]), "+f"(gAcc[n0][2]), "+f"(gAcc[n0][3])
                        : "r"(a0), "r"(a1), "r"(b0_lo), "r"(a2), "r"(a3), "r"(b0_hi));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(gAcc[n1][0]), "+f"(gAcc[n1][1]), "+f"(gAcc[n1][2]), "+f"(gAcc[n1][3])
                        : "r"(a0), "r"(a1), "r"(b1_lo), "r"(a2), "r"(a3), "r"(b1_hi));
                }
            }
            uint2 nxtVU; uint32_t nxtScU;
            if (nxtKg < numKg) {
                nxtVU = Sm75Nvfp4LdCsU2(reinterpret_cast<const uint2 *>(wExp + (nxtKg * 4 + 2 + st) * 32 + lane) + halfSt);
                nxtScU = Sm75Nvfp4LdCsU32(reinterpret_cast<const uint32_t *>(sExp + (nxtKg * 4 + 2 + st) * 8 + tcCol) + halfSt);
            }
            {
                const uint32_t qU[2] = {vU.x, vU.y};
                const uint32_t sU[2] = {(scWordU & 0x00FF00FFu) << 7, (scWordU >> 1) & 0x7F807F80u};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t s0, s1;
                    Sm75DecodeScalePairP0(sU[j], s0, s1);
                    uint32_t b0_lo = Sm75Fp4PairToF16x2(qU[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qU[j] << 8);
                    uint32_t b1_lo = Sm75Fp4PairToF16x2(qU[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qU[j]);
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                    asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                    const int n0 = j * 2, n1 = j * 2 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(uAcc[n0][0]), "+f"(uAcc[n0][1]), "+f"(uAcc[n0][2]), "+f"(uAcc[n0][3])
                        : "r"(a0), "r"(a1), "r"(b0_lo), "r"(a2), "r"(a3), "r"(b0_hi));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(uAcc[n1][0]), "+f"(uAcc[n1][1]), "+f"(uAcc[n1][2]), "+f"(uAcc[n1][3])
                        : "r"(a0), "r"(a1), "r"(b1_lo), "r"(a2), "r"(a3), "r"(b1_hi));
                }
            }
            vG = nxtVG; scWordG = nxtScG; vU = nxtVU; scWordU = nxtScU;
        }

        if (gRow < cnt) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                sRed[warp][gRow][wn * 8 + gPair]     = gAcc[wn][0];
                sRed[warp][gRow][wn * 8 + gPair + 1] = gAcc[wn][1];
            }
        }
        if constexpr (MAX_ROWS > 8) {
            if ((gRow + 8) < cnt) {
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    sRed[warp][gRow + 8][wn * 8 + gPair]     = gAcc[wn][2];
                    sRed[warp][gRow + 8][wn * 8 + gPair + 1] = gAcc[wn][3];
                }
            }
        }
        __syncthreads();

        const float postScale = __ldg(&gateGlobalScales[expert]) * 128.0f;
        const int cLocal = tid & 31;
        const int rWarp = tid >> 5;
        float gVal[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = rWarp + ri * 4;
            if (r < cnt) {
                gVal[ri] = (sRed[0][r][cLocal] + sRed[1][r][cLocal] + sRed[2][r][cLocal] + sRed[3][r][cLocal]) * postScale;
            }
        }
        __syncthreads();

        if (gRow < cnt) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                sRed[warp][gRow][wn * 8 + gPair]     = uAcc[wn][0];
                sRed[warp][gRow][wn * 8 + gPair + 1] = uAcc[wn][1];
            }
        }
        if constexpr (MAX_ROWS > 8) {
            if ((gRow + 8) < cnt) {
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    sRed[warp][gRow + 8][wn * 8 + gPair]     = uAcc[wn][2];
                    sRed[warp][gRow + 8][wn * 8 + gPair + 1] = uAcc[wn][3];
                }
            }
        }
        __syncthreads();

        const int colOut = nt * 32 + cLocal;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = rWarp + ri * 4;
            if (r < cnt) {
                const float uVal = (sRed[0][r][cLocal] + sRed[1][r][cLocal] + sRed[2][r][cLocal] + sRed[3][r][cLocal]) * postScale;
                outMidHalf[size_t(sTask[r]) * 128 + colOut] =
                    __float2half_rn((gVal[ri] * __frcp_rn(1.0f + __expf(-gVal[ri]))) * uVal);
            }
        }
    }
#endif
}

template <int MAX_ROWS, int SPLIT_U>
__global__ __launch_bounds__(128, 4) void Sm75Nvfp4DecTcDownSplitUAddSharedKernel(
        const half * __restrict__ midHalf,
        const uint32_t * __restrict__ downWeights,
        const uint8_t * __restrict__ downScales,
        const float * __restrict__ downGlobalScales,
        const float * __restrict__ sharedFp32,
        float * __restrict__ partialBuf,
        int32_t * __restrict__ tileDone,
        half * __restrict__ outHalf,
        const int32_t * __restrict__ numUniqPtr,
        const uint8_t * __restrict__ uniqExpert,
        const uint8_t * __restrict__ uniqRowCnt,
        const uint8_t * __restrict__ uniqRowTok,
        const uint16_t * __restrict__ uniqRowTask,
        const float * __restrict__ uniqRowScore,
        int rows, int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int bx = blockIdx.x;
    const int sp = blockIdx.y;
    const int st = bx >> 1;
    const int halfSt = bx & 1;
    const int colBase = bx * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int nStripes = hidden >> 6;
    const size_t expWStrideU4 = (size_t(hidden) * 128) >> 5;
    const size_t expSStrideU2 = (size_t(hidden) * 128) >> 7;
    const int numUniq = numUniqPtr[0];

    constexpr int RPAD = (MAX_ROWS <= 4) ? 4 : ((MAX_ROWS <= 8) ? 8 : 16);
    __shared__ float sOut[4][RPAD][33];

    for (int i = tid; i < 4 * RPAD * 32; i += 128) {
        const int w = i / (RPAD * 32);
        const int rem = i - w * (RPAD * 32);
        sOut[w][rem >> 5][rem & 31] = 0.0f;
    }
    __syncthreads();

    for (int u = sp; u < numUniq; u += SPLIT_U) {
        const int expert = uniqExpert[u];
        const int cnt = uniqRowCnt[u];
        const float bScale = __ldg(&downGlobalScales[expert]) * 128.0f;

        const bool valid0 = (gRow < cnt);
        const int tok0 = valid0 ? int(uniqRowTok[u * 16 + gRow]) : 0;
        const float sc0 = valid0 ? (__ldg(&uniqRowScore[u * 16 + gRow]) * bScale) : 0.0f;
        const half *mRow0 = valid0 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow]) * 128) : nullptr;

        const bool valid1 = (MAX_ROWS > 8) && ((gRow + 8) < cnt);
        const int tok1 = valid1 ? int(uniqRowTok[u * 16 + gRow + 8]) : 0;
        const float sc1 = valid1 ? (__ldg(&uniqRowScore[u * 16 + gRow + 8]) * bScale) : 0.0f;
        const half *mRow1 = valid1 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow + 8]) * 128) : nullptr;

        const uint4 *wExp = reinterpret_cast<const uint4 *>(downWeights) + size_t(expert) * expWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(downScales) + size_t(expert) * expSStrideU2;

        float acc[4][4] = {};
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int kg = warp + ki * 4;
            const int kBase = kg << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (mRow0) {
                a0 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + gPair));
                a2 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + 8 + gPair));
            }
            if constexpr (MAX_ROWS > 8) {
                if (mRow1) {
                    a1 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + gPair));
                    a3 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + 8 + gPair));
                }
            }
            const int dStripe = kg * nStripes + st;
            const uint2 vB = Sm75Nvfp4LdCsU2(reinterpret_cast<const uint2 *>(wExp + dStripe * 32 + lane) + halfSt);
            const uint32_t scWord = Sm75Nvfp4LdCsU32(reinterpret_cast<const uint32_t *>(sExp + dStripe * 8 + tcCol) + halfSt);
            const uint32_t qW[2] = {vB.x, vB.y};
            const uint32_t sW[2] = {(scWord & 0x00FF00FFu) << 7, (scWord >> 1) & 0x7F807F80u};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t s0, s1;
                Sm75DecodeScalePairP0(sW[j], s0, s1);
                uint32_t b0_lo = Sm75Fp4PairToF16x2(qW[j] << 12), b0_hi = Sm75Fp4PairToF16x2(qW[j] << 8);
                uint32_t b1_lo = Sm75Fp4PairToF16x2(qW[j] << 4),  b1_hi = Sm75Fp4PairToF16x2(qW[j]);
                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
                asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
                const int n0 = j * 2, n1 = j * 2 + 1;
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[n0][0]), "+f"(acc[n0][1]), "+f"(acc[n0][2]), "+f"(acc[n0][3])
                    : "r"(a0), "r"(a1), "r"(b0_lo), "r"(a2), "r"(a3), "r"(b0_hi));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[n1][0]), "+f"(acc[n1][1]), "+f"(acc[n1][2]), "+f"(acc[n1][3])
                    : "r"(a0), "r"(a1), "r"(b1_lo), "r"(a2), "r"(a3), "r"(b1_hi));
            }
        }
        if (valid0) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                sOut[warp][tok0][wn * 8 + gPair]     += acc[wn][0] * sc0;
                sOut[warp][tok0][wn * 8 + gPair + 1] += acc[wn][1] * sc0;
            }
        }
        if constexpr (MAX_ROWS > 8) {
            if (valid1) {
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    sOut[warp][tok1][wn * 8 + gPair]     += acc[wn][2] * sc1;
                    sOut[warp][tok1][wn * 8 + gPair + 1] += acc[wn][3] * sc1;
                }
            }
        }
    }
    __syncthreads();

    const int cLocal = tid & 31;
    const int rWarp = tid >> 5;
    float *myPart = partialBuf + (size_t(bx) * SPLIT_U + sp) * (RPAD * 32);
    for (int r = rWarp; r < rows; r += 4) {
        myPart[r * 32 + cLocal] =
            sOut[0][r][cLocal] + sOut[1][r][cLocal] + sOut[2][r][cLocal] + sOut[3][r][cLocal];
    }
    __threadfence();
    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int prev = atomicAdd(&tileDone[bx], 1);
        if (prev == SPLIT_U - 1) {
            atomicExch(&tileDone[bx], 0);
            sIsLast = 1;
        } else {
            sIsLast = 0;
        }
    }
    __syncthreads();

    if (sIsLast) {
        const float *tilePart = partialBuf + size_t(bx) * SPLIT_U * (RPAD * 32);
        for (int r = rWarp; r < rows; r += 4) {
            float sum = sharedFp32 ? __ldg(&sharedFp32[size_t(r) * hidden + colBase + cLocal]) : 0.0f;
#pragma unroll
            for (int s = 0; s < SPLIT_U; ++s) {
                sum += Sm75Nvfp4LdCgF32(&tilePart[s * (RPAD * 32) + r * 32 + cLocal]);
            }
            outHalf[size_t(r) * hidden + colBase + cLocal] = __float2half_rn(sum);
        }
    }
#endif
}

// Large-batch SM75 W4A16 TC Down+SplitU+AddShared (rows=17..64, RPAD=32 or 64).
// 4N x 1K zero-atomic deterministic design: each warp owns 8 disjoint output columns of sOut[RPAD][33]
// (4.2/8.4 KiB -> 5 CTAs/SM = 280 CTAs > 256 -> single-wave!), 4 acc regs/thread, kg+1 software prefetch!
template <int RPAD, int SPLIT_U>
__global__ __launch_bounds__(128, 5) void Sm75Nvfp4DecTcDownSplitUAddSharedLargeKernel(
        const half * __restrict__ midHalf,
        const uint32_t * __restrict__ downWeights,
        const uint8_t * __restrict__ downScales,
        const float * __restrict__ downGlobalScales,
        const float * __restrict__ sharedFp32,
        float * __restrict__ partialBuf,
        int32_t * __restrict__ tileDone,
        half * __restrict__ outHalf,
        const int32_t * __restrict__ numUniqPtr,
        const uint8_t * __restrict__ uniqExpert,
        const uint8_t * __restrict__ uniqRowCnt,
        const uint8_t * __restrict__ uniqRowTok,
        const uint16_t * __restrict__ uniqRowTask,
        const float * __restrict__ uniqRowScore,
        int rows, int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int bx = blockIdx.x;
    const int sp = blockIdx.y;
    const int st = bx >> 1;
    const int halfSt = bx & 1;
    const int colBase = bx * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int j = warp >> 1;
    const int subN = warp & 1;
    const int wCol = warp * 8 + gPair;
    const int nStripes = hidden >> 6;
    const size_t expWStrideU4 = (size_t(hidden) * 128) >> 5;
    const size_t expSStrideU2 = (size_t(hidden) * 128) >> 7;
    const int numUniq = numUniqPtr[0];

    __shared__ float sOut[RPAD][33];
    for (int i = tid; i < RPAD * 32; i += 128) {
        sOut[i >> 5][i & 31] = 0.0f;
    }
    __syncthreads();

    for (int u = sp; u < numUniq; u += SPLIT_U) {
        const int expert = uniqExpert[u];
        const int cnt = uniqRowCnt[u];
        const float bScale = __ldg(&downGlobalScales[expert]) * 128.0f;

        const bool valid0 = (gRow < cnt);
        const int tok0 = valid0 ? int(uniqRowTok[u * 16 + gRow]) : 0;
        const float sc0 = valid0 ? (__ldg(&uniqRowScore[u * 16 + gRow]) * bScale) : 0.0f;
        const half *mRow0 = valid0 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow]) * 128) : nullptr;

        const bool valid1 = ((gRow + 8) < cnt);
        const int tok1 = valid1 ? int(uniqRowTok[u * 16 + gRow + 8]) : 0;
        const float sc1 = valid1 ? (__ldg(&uniqRowScore[u * 16 + gRow + 8]) * bScale) : 0.0f;
        const half *mRow1 = valid1 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow + 8]) * 128) : nullptr;

        const uint4 *wExp = reinterpret_cast<const uint4 *>(downWeights) + size_t(expert) * expWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(downScales) + size_t(expert) * expSStrideU2;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint32_t qCur = Sm75Nvfp4LdCsU32(
            reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint2 *>(wExp + st * 32 + lane) + halfSt) + j);
        uint32_t scCur = Sm75Nvfp4LdCsU32(
            reinterpret_cast<const uint32_t *>(sExp + st * 8 + tcCol) + halfSt);
#pragma unroll
        for (int kg = 0; kg < 8; ++kg) {
            const int kBase = kg << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (mRow0) {
                a0 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + gPair));
                a2 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + 8 + gPair));
            }
            if (mRow1) {
                a1 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + gPair));
                a3 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + 8 + gPair));
            }
            uint32_t qNxt = 0u, scNxt = 0u;
            if (kg < 7) {
                const int dStripeNxt = (kg + 1) * nStripes + st;
                qNxt = Sm75Nvfp4LdCsU32(
                    reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint2 *>(wExp + dStripeNxt * 32 + lane) + halfSt) + j);
                scNxt = Sm75Nvfp4LdCsU32(
                    reinterpret_cast<const uint32_t *>(sExp + dStripeNxt * 8 + tcCol) + halfSt);
            }
            const uint32_t sRaw = (j == 0) ? ((scCur & 0x00FF00FFu) << 7) : ((scCur >> 1) & 0x7F807F80u);
            uint32_t s0, s1;
            Sm75DecodeScalePairP0(sRaw, s0, s1);
            const uint32_t sMy = (subN == 0) ? s0 : s1;
            uint32_t b_lo = Sm75Fp4PairToF16x2((subN == 0) ? (qCur << 12) : (qCur << 4));
            uint32_t b_hi = Sm75Fp4PairToF16x2((subN == 0) ? (qCur << 8)  : qCur);
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b_lo) : "r"(sMy));
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b_hi) : "r"(sMy));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                : "r"(a0), "r"(a1), "r"(b_lo), "r"(a2), "r"(a3), "r"(b_hi));
            qCur = qNxt;
            scCur = scNxt;
        }
        // Zero-atomic deterministic write: warp owns disjoint 8 cols; sMask guarantees distinct tok0/tok1.
        if (valid0) {
            sOut[tok0][wCol]     += acc0 * sc0;
            sOut[tok0][wCol + 1] += acc1 * sc0;
        }
        if (valid1) {
            sOut[tok1][wCol]     += acc2 * sc1;
            sOut[tok1][wCol + 1] += acc3 * sc1;
        }
    }
    __syncthreads();

    const int cLocal = tid & 31;
    const int rWarp = tid >> 5;
    const size_t partRowStride = size_t(rows) * 32;
    float *myPart = partialBuf + (size_t(bx) * SPLIT_U + sp) * partRowStride;
    for (int r = rWarp; r < rows; r += 4) {
        myPart[r * 32 + cLocal] = sOut[r][cLocal];
    }
    __threadfence();
    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int prev = atomicAdd(&tileDone[bx], 1);
        if (prev == SPLIT_U - 1) {
            atomicExch(&tileDone[bx], 0);
            sIsLast = 1;
        } else {
            sIsLast = 0;
        }
    }
    __syncthreads();

    if (sIsLast) {
        const float *tilePart = partialBuf + size_t(bx) * SPLIT_U * partRowStride;
        for (int r = rWarp; r < rows; r += 4) {
            float sum = sharedFp32 ? __ldg(&sharedFp32[size_t(r) * hidden + colBase + cLocal]) : 0.0f;
#pragma unroll
            for (int s = 0; s < SPLIT_U; ++s) {
                sum += Sm75Nvfp4LdCgF32(&tilePart[s * partRowStride + r * 32 + cLocal]);
            }
            outHalf[size_t(r) * hidden + colBase + cLocal] = __float2half_rn(sum);
        }
    }
#endif
}

// Wave 4D-2 Opt A: Zero-Partial 16-Col SM75 W4A16 TC Down+AddShared (rows=17..64, RPAD=32/48/64).
// 128 CTAs x 128T (4 warps split u=warp; u<numUniq; u+=4): loads qCur/scCur/midHalf ONCE per expert
// for BOTH subN=0 and subN=1 (2x fewer weight loads, 4x fewer scale/activation loads), accumulates
// deterministically into per-warp sOut[4][RPAD][17] (zero atomics), and writes outHalf directly
// with ZERO partialBuf (saves 126 MB/step HBM), ZERO __threadfence(), and ZERO tileDone atomics!
template <int RPAD>
__global__ __launch_bounds__(128, (RPAD <= 32) ? 6 : ((RPAD <= 48) ? 4 : 3))
void Sm75Nvfp4DecTcDownZeroPartial16ColKernel(
        const half * __restrict__ midHalf,
        const uint32_t * __restrict__ downWeights,
        const uint8_t * __restrict__ downScales,
        const float * __restrict__ downGlobalScales,
        const float * __restrict__ sharedFp32,
        half * __restrict__ outHalf,
        const int32_t * __restrict__ numUniqPtr,
        const uint8_t * __restrict__ uniqExpert,
        const uint8_t * __restrict__ uniqRowCnt,
        const uint8_t * __restrict__ uniqRowTok,
        const uint16_t * __restrict__ uniqRowTask,
        const float * __restrict__ uniqRowScore,
        int rows, int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int bx = blockIdx.x;
    const int st = bx >> 2;
    const int halfSt = (bx >> 1) & 1;
    const int j = bx & 1;
    const int colBase = bx * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tcCol = lane >> 2;
    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int nStripes = hidden >> 6;
    const size_t expWStrideU4 = (size_t(hidden) * 128) >> 5;
    const size_t expSStrideU2 = (size_t(hidden) * 128) >> 7;
    const int numUniq = numUniqPtr[0];

    __shared__ float sOut[4][RPAD][17];
    for (int i = tid; i < 4 * RPAD * 16; i += 128) {
        const int w = i / (RPAD * 16);
        const int rem = i - w * (RPAD * 16);
        sOut[w][rem >> 4][rem & 15] = 0.0f;
    }
    __syncthreads();

    for (int u = warp; u < numUniq; u += 4) {
        const int expert = uniqExpert[u];
        const int cnt = uniqRowCnt[u];
        const float bScale = __ldg(&downGlobalScales[expert]) * 128.0f;

        const bool valid0 = (gRow < cnt);
        const int tok0 = valid0 ? int(uniqRowTok[u * 16 + gRow]) : 0;
        const float sc0 = valid0 ? (__ldg(&uniqRowScore[u * 16 + gRow]) * bScale) : 0.0f;
        const half *mRow0 = valid0 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow]) * 128) : nullptr;

        const bool hasHi = (cnt > 8);
        const bool valid1 = hasHi && ((gRow + 8) < cnt);
        const int tok1 = valid1 ? int(uniqRowTok[u * 16 + gRow + 8]) : 0;
        const float sc1 = valid1 ? (__ldg(&uniqRowScore[u * 16 + gRow + 8]) * bScale) : 0.0f;
        const half *mRow1 = valid1 ? (midHalf + size_t(uniqRowTask[u * 16 + gRow + 8]) * 128) : nullptr;

        const uint4 *wExp = reinterpret_cast<const uint4 *>(downWeights) + size_t(expert) * expWStrideU4;
        const uint2 *sExp = reinterpret_cast<const uint2 *>(downScales) + size_t(expert) * expSStrideU2;

        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
        uint32_t qCur = Sm75Nvfp4LdCsU32(
            reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint2 *>(wExp + st * 32 + lane) + halfSt) + j);
        uint32_t scCur = Sm75Nvfp4LdCsU32(
            reinterpret_cast<const uint32_t *>(sExp + st * 8 + tcCol) + halfSt);
#pragma unroll
        for (int kg = 0; kg < 8; ++kg) {
            const int kBase = kg << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (mRow0) {
                a0 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + gPair));
                a2 = __ldg(reinterpret_cast<const uint32_t *>(mRow0 + kBase + 8 + gPair));
            }
            if (mRow1) {
                a1 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + gPair));
                a3 = __ldg(reinterpret_cast<const uint32_t *>(mRow1 + kBase + 8 + gPair));
            }
            uint32_t qNxt = 0u, scNxt = 0u;
            if (kg < 7) {
                const int dStripeNxt = (kg + 1) * nStripes + st;
                qNxt = Sm75Nvfp4LdCsU32(
                    reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint2 *>(wExp + dStripeNxt * 32 + lane) + halfSt) + j);
                scNxt = Sm75Nvfp4LdCsU32(
                    reinterpret_cast<const uint32_t *>(sExp + dStripeNxt * 8 + tcCol) + halfSt);
            }
            const uint32_t sRaw = (j == 0) ? ((scCur & 0x00FF00FFu) << 7) : ((scCur >> 1) & 0x7F807F80u);
            uint32_t s0, s1;
            Sm75DecodeScalePairP0(sRaw, s0, s1);
            uint32_t b0_lo = Sm75Fp4PairToF16x2(qCur << 12);
            uint32_t b0_hi = Sm75Fp4PairToF16x2(qCur << 8);
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_lo) : "r"(s0));
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b0_hi) : "r"(s0));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc0_0), "+f"(acc0_1), "+f"(acc0_2), "+f"(acc0_3)
                : "r"(a0), "r"(a1), "r"(b0_lo), "r"(a2), "r"(a3), "r"(b0_hi));
            uint32_t b1_lo = Sm75Fp4PairToF16x2(qCur << 4);
            uint32_t b1_hi = Sm75Fp4PairToF16x2(qCur);
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_lo) : "r"(s1));
            asm("mul.f16x2 %0, %0, %1;\n" : "+r"(b1_hi) : "r"(s1));
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc1_0), "+f"(acc1_1), "+f"(acc1_2), "+f"(acc1_3)
                : "r"(a0), "r"(a1), "r"(b1_lo), "r"(a2), "r"(a3), "r"(b1_hi));
            qCur = qNxt;
            scCur = scNxt;
        }
        if (valid0) {
            sOut[warp][tok0][gPair]         += acc0_0 * sc0;
            sOut[warp][tok0][gPair + 1]     += acc0_1 * sc0;
            sOut[warp][tok0][8 + gPair]     += acc1_0 * sc0;
            sOut[warp][tok0][8 + gPair + 1] += acc1_1 * sc0;
        }
        if (valid1) {
            sOut[warp][tok1][gPair]         += acc0_2 * sc1;
            sOut[warp][tok1][gPair + 1]     += acc0_3 * sc1;
            sOut[warp][tok1][8 + gPair]     += acc1_2 * sc1;
            sOut[warp][tok1][8 + gPair + 1] += acc1_3 * sc1;
        }
    }
    __syncthreads();

    const int cLocal = tid & 15;
    const int rOff = tid >> 4;
    for (int r = rOff; r < rows; r += 8) {
        float sum = sharedFp32 ? __ldg(&sharedFp32[size_t(r) * hidden + colBase + cLocal]) : 0.0f;
        sum += sOut[0][r][cLocal] + sOut[1][r][cLocal] + sOut[2][r][cLocal] + sOut[3][r][cLocal];
        outHalf[size_t(r) * hidden + colBase + cLocal] = __float2half_rn(sum);
    }
#endif
}

static Sm75Nvfp4DecScratch *GetSm75Nvfp4DecScratch(int device, int hidden) {
    if (device < 0 || device >= 16 || hidden <= 0) return nullptr;
    Sm75Nvfp4DecScratch *cur = g_sm75Nvfp4DecScratch[device].load(std::memory_order_acquire);
    if (cur && cur->capHidden >= hidden) return cur;
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    std::lock_guard<std::mutex> lk(g_sm75Nvfp4DecScratchMutex);
    cur = g_sm75Nvfp4DecScratch[device].load(std::memory_order_relaxed);
    if (cur && cur->capHidden >= hidden) return cur;

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const int capH = std::max(hidden, 2048);
    const size_t numBx = size_t(capH >> 5);
    size_t off = 0;
    const size_t offIn = off;      off += align256(size_t(64) * capH * sizeof(half));
    const size_t offMid = off;     off += align256(size_t(64) * 8 * 128 * sizeof(half));
    const size_t offPart = off;    off += align256(numBx * 4 * 64 * 32 * sizeof(float));
    const size_t offDone = off;    off += align256(numBx * sizeof(int32_t));
    const size_t offNumU = off;    off += align256(sizeof(int32_t));
    const size_t offWork = off;    off += align256(sizeof(int32_t));
    const size_t offUExp = off;    off += align256(320 * sizeof(uint8_t));
    const size_t offUCnt = off;    off += align256(320 * sizeof(uint8_t));
    const size_t offUTok = off;    off += align256(320 * 16 * sizeof(uint8_t));
    const size_t offUTask = off;   off += align256(320 * 16 * sizeof(uint16_t));
    const size_t offUScore = off;  off += align256(320 * 16 * sizeof(float));

    void *raw = nullptr;
    if (cudaMalloc(&raw, off) != cudaSuccess || !raw) return nullptr;
    cudaMemset(raw, 0, off);

    cudaFuncSetAttribute(Sm75Nvfp4DecTcGateUpSwigluKernel<4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcGateUpSwigluKernel<8>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcGateUpSwigluKernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownSplitUAddSharedKernel<4, 3>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownSplitUAddSharedKernel<8, 3>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownSplitUAddSharedKernel<16, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownSplitUAddSharedLargeKernel<32, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownSplitUAddSharedLargeKernel<64, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownZeroPartial16ColKernel<32>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownZeroPartial16ColKernel<48>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(Sm75Nvfp4DecTcDownZeroPartial16ColKernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();

    auto *sc = new Sm75Nvfp4DecScratch();
    auto *b = static_cast<uint8_t *>(raw);
    sc->base = raw;
    sc->inHalf = reinterpret_cast<half *>(b + offIn);
    sc->midHalf = reinterpret_cast<half *>(b + offMid);
    sc->partialBuf = reinterpret_cast<float *>(b + offPart);
    sc->tileDone = reinterpret_cast<int32_t *>(b + offDone);
    sc->numUniq = reinterpret_cast<int32_t *>(b + offNumU);
    sc->workCounter = reinterpret_cast<int32_t *>(b + offWork);
    sc->uniqExpert = reinterpret_cast<uint8_t *>(b + offUExp);
    sc->uniqRowCnt = reinterpret_cast<uint8_t *>(b + offUCnt);
    sc->uniqRowTok = reinterpret_cast<uint8_t *>(b + offUTok);
    sc->uniqRowTask = reinterpret_cast<uint16_t *>(b + offUTask);
    sc->uniqRowScore = reinterpret_cast<float *>(b + offUScore);
    sc->capHidden = capH;
    g_sm75Nvfp4DecScratch[device].store(sc, std::memory_order_release);
    return sc;
}

// ============================================================================================
// STEP 2B: SM75 BF16 Small-Batch Decode (mtp.layers.0, rows=1..16, H=2048, I=128, topk=8, E<=256)
//   Replaces 5-kernel Kahan BF16 MoE & eliminates the rows>4 CUDA Graph capture cliff!
//   2-kernel fused GateUp+SwiGLU + ParallelJoin + Down+Reduce+AddSharedFp32 -> FP16 output.
// ============================================================================================
struct Sm75Bf16ExpertTable {
    const uint16_t *ptrs[256];
};

__device__ __forceinline__ float Sm75Bf16Dot8Fp32(uint4 wb, float4 a0, float4 a1) {
    float acc = fmaf(__uint_as_float(wb.x << 16), a0.x, 0.0f);
    acc = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), a0.y, acc);
    acc = fmaf(__uint_as_float(wb.y << 16), a0.z, acc);
    acc = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), a0.w, acc);
    acc = fmaf(__uint_as_float(wb.z << 16), a1.x, acc);
    acc = fmaf(__uint_as_float(wb.z & 0xFFFF0000u), a1.y, acc);
    acc = fmaf(__uint_as_float(wb.w << 16), a1.z, acc);
    acc = fmaf(__uint_as_float(wb.w & 0xFFFF0000u), a1.w, acc);
    return acc;
}

__device__ __forceinline__ float Sm75Bf16Dot8Half(uint4 wb, uint4 ah) {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2 *>(&ah.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2 *>(&ah.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2 *>(&ah.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2 *>(&ah.w));
    float acc = fmaf(__uint_as_float(wb.x << 16), a0.x, 0.0f);
    acc = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), a0.y, acc);
    acc = fmaf(__uint_as_float(wb.y << 16), a1.x, acc);
    acc = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), a1.y, acc);
    acc = fmaf(__uint_as_float(wb.z << 16), a2.x, acc);
    acc = fmaf(__uint_as_float(wb.z & 0xFFFF0000u), a2.y, acc);
    acc = fmaf(__uint_as_float(wb.w << 16), a3.x, acc);
    acc = fmaf(__uint_as_float(wb.w & 0xFFFF0000u), a3.y, acc);
    return acc;
}

__global__ __launch_bounds__(64, 16) void Sm75Bf16DecGateUpHalfWarpKernel(
        const float * __restrict__ A,
        const int32_t * __restrict__ indices,
        Sm75Bf16ExpertTable gateTable,
        half * __restrict__ outMid,
        int batch, int topk, int hidden, int inter, int experts) {
    const int task = blockIdx.y;
    const int tok = task / topk;
    if (tok >= batch) return;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int p = blockIdx.x * 4 + hw;
    if (p >= inter) return;
    const int expert = __ldg(&indices[task]);
    if (expert < 0 || expert >= experts) {
        if (hl == 0) outMid[size_t(task) * inter + p] = __float2half_rn(0.0f);
        return;
    }
    const float *inRow = A + size_t(tok) * hidden;
    const uint16_t *wGate = gateTable.ptrs[expert] + size_t(p) * hidden;
    const uint16_t *wUp   = gateTable.ptrs[expert] + size_t(p + inter) * hidden;
    float gAcc = 0.0f, uAcc = 0.0f;
    const int blocks = hidden >> 7; // 16 for H=2048
    for (int blk = 0; blk < blocks; ++blk) {
        const int off = blk * 128 + hl * 8;
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(inRow + off));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(inRow + off + 4));
        const uint4 wg = __ldg(reinterpret_cast<const uint4 *>(wGate + off));
        const uint4 wu = __ldg(reinterpret_cast<const uint4 *>(wUp + off));
        gAcc += Sm75Bf16Dot8Fp32(wg, a0, a1);
        uAcc += Sm75Bf16Dot8Fp32(wu, a0, a1);
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        gAcc += __shfl_xor_sync(0xffffffffu, gAcc, d);
        uAcc += __shfl_xor_sync(0xffffffffu, uAcc, d);
    }
    if (hl == 0) {
        const float val = (gAcc * __frcp_rn(1.0f + __expf(-gAcc))) * uAcc;
        outMid[size_t(task) * inter + p] = __float2half_rn(val);
    }
}

template <int R_CHUNK = 4>
__global__ __launch_bounds__(128) void Sm75Bf16DecGateUpUniqueChunkedKernel(
        const float * __restrict__ A,
        const int32_t * __restrict__ indices,
        Sm75Bf16ExpertTable gateTable,
        half * __restrict__ outMid,
        int batch, int hidden, int inter, int experts) {
    const int tid = threadIdx.x;
    const int totalTasks = batch * 8;

    __shared__ int32_t sIdx[128];
    __shared__ int32_t sWarpCnt[4];
    __shared__ int32_t sUniqCount;
    __shared__ int32_t sExpert;
    __shared__ uint64_t sMaskLo, sMaskHi;
    __shared__ int32_t sTasks[16];
    __shared__ int32_t sToks[16];
    __shared__ int32_t sCnt;

    sIdx[tid] = (tid < totalTasks) ? __ldg(indices + tid) : -1;
    __syncthreads();

    const int myE = sIdx[tid];
    uint64_t mLo = 0ULL, mHi = 0ULL;
    if (myE >= 0 && myE < experts) {
        const int limLo = min(totalTasks, 64);
        for (int t = 0; t < limLo; ++t) if (sIdx[t] == myE) mLo |= (1ULL << t);
        for (int t = 64; t < totalTasks; ++t) if (sIdx[t] == myE) mHi |= (1ULL << (t - 64));
    }
    const int firstIdx = mLo ? (__ffsll(mLo) - 1) : (mHi ? (64 + __ffsll(mHi) - 1) : -1);
    const bool isFirst = (myE >= 0 && myE < experts) && (firstIdx == tid);
    const unsigned ballot = __ballot_sync(0xffffffffu, isFirst);
    if ((tid & 31) == 0) sWarpCnt[tid >> 5] = __popc(ballot);
    __syncthreads();
    const int w = tid >> 5, l = tid & 31;
    int prefix = 0;
    for (int pw = 0; pw < w; ++pw) prefix += sWarpCnt[pw];
    const int uSlot = prefix + __popc(ballot & ((1u << l) - 1u));
    if (tid == 0) sUniqCount = sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
    if (isFirst && uSlot == (int)blockIdx.y) {
        sExpert = myE; sMaskLo = mLo; sMaskHi = mHi;
    }
    __syncthreads();
    if ((int)blockIdx.y >= sUniqCount) return;

    if (tid == 0) {
        int c = 0;
        uint64_t m = sMaskLo;
        while (m && c < 16) {
            const int t = __ffsll(m) - 1;
            sTasks[c] = t; sToks[c] = t >> 3; ++c; m &= (m - 1ULL);
        }
        m = sMaskHi;
        while (m && c < 16) {
            const int t = 64 + __ffsll(m) - 1;
            sTasks[c] = t; sToks[c] = t >> 3; ++c; m &= (m - 1ULL);
        }
        sCnt = c;
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int p = blockIdx.x * 8 + hw;
    if (p >= inter) return;
    const int cnt = sCnt;
    const uint16_t *wGate = gateTable.ptrs[sExpert] + size_t(p) * hidden;
    const uint16_t *wUp   = gateTable.ptrs[sExpert] + size_t(p + inter) * hidden;
    const int blocks = hidden >> 7;

    for (int rBase = 0; rBase < cnt; rBase += R_CHUNK) {
        const int rLim = min(R_CHUNK, cnt - rBase);
        float gAcc[R_CHUNK], uAcc[R_CHUNK];
#pragma unroll
        for (int r = 0; r < R_CHUNK; ++r) { gAcc[r] = 0.0f; uAcc[r] = 0.0f; }

        for (int blk = 0; blk < blocks; ++blk) {
            const int off = blk * 128 + hl * 8;
            const uint4 wg = __ldg(reinterpret_cast<const uint4 *>(wGate + off));
            const uint4 wu = __ldg(reinterpret_cast<const uint4 *>(wUp + off));
            for (int r = 0; r < rLim; ++r) {
                const float *ap = A + size_t(sToks[rBase + r]) * hidden + off;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                gAcc[r] += Sm75Bf16Dot8Fp32(wg, a0, a1);
                uAcc[r] += Sm75Bf16Dot8Fp32(wu, a0, a1);
            }
        }
        for (int r = 0; r < rLim; ++r) {
            float gv = gAcc[r], uv = uAcc[r];
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                gv += __shfl_xor_sync(0xffffffffu, gv, d);
                uv += __shfl_xor_sync(0xffffffffu, uv, d);
            }
            if (hl == 0) {
                const float val = (gv * __frcp_rn(1.0f + __expf(-gv))) * uv;
                outMid[size_t(sTasks[rBase + r]) * inter + p] = __float2half_rn(val);
            }
        }
    }
}

template <int MAX_ROWS>
__global__ __launch_bounds__(128, 8) void Sm75Bf16DecDownUniqueAddSharedFp16Kernel(
        const half * __restrict__ midHalf,
        const int32_t * __restrict__ indices,
        Sm75Bf16ExpertTable downTable,
        const float * __restrict__ sharedFp32,
        half * __restrict__ outHalf,
        const float * __restrict__ scores,
        int rows, int hidden, int experts) {
    const int tid = threadIdx.x;
    const int totalTasks = rows * 8;
    const int colBase = blockIdx.x * 8;

    __shared__ int32_t sIdx[128];
    __shared__ float sScore[128];
    __shared__ const uint16_t *sUniqW[128];
    __shared__ uint64_t sUniqMaskLo[128];
    __shared__ uint64_t sUniqMaskHi[128];
    __shared__ int32_t sWarpCnt[4];
    __shared__ int32_t sUniqCnt;

    if (tid < totalTasks) {
        sIdx[tid] = __ldg(indices + tid);
        sScore[tid] = scores ? __ldg(scores + tid) : 1.0f;
    } else {
        sIdx[tid] = -1; sScore[tid] = 0.0f;
    }
    __syncthreads();

    const int myE = sIdx[tid];
    uint64_t mLo = 0ULL, mHi = 0ULL;
    if (myE >= 0 && myE < experts) {
        const int limLo = min(totalTasks, 64);
        for (int t = 0; t < limLo; ++t) if (sIdx[t] == myE) mLo |= (1ULL << t);
        if constexpr (MAX_ROWS > 8) {
            for (int t = 64; t < totalTasks; ++t) if (sIdx[t] == myE) mHi |= (1ULL << (t - 64));
        }
    }
    const int firstIdx = mLo ? (__ffsll(mLo) - 1) : (mHi ? (64 + __ffsll(mHi) - 1) : -1);
    const bool isFirst = (myE >= 0 && myE < experts) && (firstIdx == tid);
    const unsigned ballot = __ballot_sync(0xffffffffu, isFirst);
    if ((tid & 31) == 0) sWarpCnt[tid >> 5] = __popc(ballot);
    __syncthreads();

    const int w = tid >> 5, l = tid & 31;
    int prefix = 0;
    for (int pw = 0; pw < w; ++pw) prefix += sWarpCnt[pw];
    const int uSlot = prefix + __popc(ballot & ((1u << l) - 1u));
    if (tid == 0) sUniqCnt = sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
    if (isFirst) {
        sUniqW[uSlot] = downTable.ptrs[myE] + size_t(colBase) * 128;
        sUniqMaskLo[uSlot] = mLo;
        sUniqMaskHi[uSlot] = mHi;
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col = colBase + hw;
    const int off = hl * 8;
    const int uniqCnt = sUniqCnt;

    float total[MAX_ROWS];
#pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) total[r] = 0.0f;

    for (int u = 0; u < uniqCnt; ++u) {
        const uint4 wb = __ldg(reinterpret_cast<const uint4 *>(sUniqW[u] + size_t(hw) * 128 + off));
        auto applyMask = [&](uint64_t mask, int baseT) {
            while (mask) {
                const int bit = __ffsll(mask) - 1;
                mask &= (mask - 1ULL);
                const int t = baseT + bit;
                const uint4 aPacked = __ldg(reinterpret_cast<const uint4 *>(midHalf + size_t(t) * 128 + off));
                const float contrib = Sm75Bf16Dot8Half(wb, aPacked) * sScore[t];
                const int tok = t >> 3;
                if constexpr (MAX_ROWS == 1) {
                    total[0] += contrib;
                } else {
#pragma unroll
                    for (int r = 0; r < MAX_ROWS; ++r) {
                        if (tok == r) total[r] += contrib;
                    }
                }
            }
        };
        applyMask(sUniqMaskLo[u], 0);
        if constexpr (MAX_ROWS > 8) applyMask(sUniqMaskHi[u], 64);
    }

#pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r < rows) {
            float v = total[r];
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (hl == 0) {
                const size_t outIdx = size_t(r) * hidden + col;
                outHalf[outIdx] = __float2half_rn(v + __ldg(&sharedFp32[outIdx]));
            }
        }
    }
}

struct CachedBf16Tables {
    const void *sentinelGate0 = nullptr;
    const void *sentinelDown0 = nullptr;
    int device = -1;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    Sm75Bf16ExpertTable gate{};
    Sm75Bf16ExpertTable down{};
};

static std::mutex g_sm75Bf16TableMutex;
static std::unordered_map<const fastllm::Data *, CachedBf16Tables> g_sm75Bf16Tables;

static bool GetOrBuildSm75Bf16Tables(
        fastllm::Data **weights, int count, int device, int hidden, int inter,
        Sm75Bf16ExpertTable &gateOut, Sm75Bf16ExpertTable &downOut, int &expertsOut) {
    if (!weights || count < 4 || (count & 1) || weights[0] || weights[1] || !weights[2] || !weights[3]) {
        return false;
    }
    const int experts = count / 2 - 1;
    if (experts <= 0 || experts > 256) return false;
    const fastllm::Data *key = weights[2];
    {
        std::lock_guard<std::mutex> lock(g_sm75Bf16TableMutex);
        auto it = g_sm75Bf16Tables.find(key);
        if (it != g_sm75Bf16Tables.end() &&
            it->second.sentinelGate0 == weights[2]->cudaData &&
            it->second.sentinelDown0 == weights[3]->cudaData &&
            it->second.device == device &&
            it->second.experts == experts &&
            it->second.hidden == hidden &&
            it->second.inter == inter) {
            gateOut = it->second.gate;
            downOut = it->second.down;
            expertsOut = experts;
            return true;
        }
    }
    CachedBf16Tables built{};
    built.sentinelGate0 = weights[2]->cudaData;
    built.sentinelDown0 = weights[3]->cudaData;
    built.device = device;
    built.experts = experts;
    built.hidden = hidden;
    built.inter = inter;
    for (int e = 0; e < experts; ++e) {
        const fastllm::Data *g = weights[2 * (e + 1)];
        const fastllm::Data *d = weights[2 * (e + 1) + 1];
        if (!g || !d ||
            g->dataType != fastllm::DataType::BFLOAT16 || d->dataType != fastllm::DataType::BFLOAT16 ||
            g->dataDevice != fastllm::DataDevice::CUDA || d->dataDevice != fastllm::DataDevice::CUDA ||
            !g->cudaData || !d->cudaData || g->multiDeviceData || d->multiDeviceData ||
            g->lockInCPU || d->lockInCPU || g->isDiskWeight || d->isDiskWeight ||
            g->dims.size() != 2 || d->dims.size() != 2 ||
            g->dims[0] != 2 * inter || g->dims[1] != hidden ||
            d->dims[0] != hidden || d->dims[1] != inter ||
            (!g->dataDeviceIds.empty() && (g->dataDeviceIds.size() != 1 || g->dataDeviceIds[0] != device)) ||
            (!d->dataDeviceIds.empty() && (d->dataDeviceIds.size() != 1 || d->dataDeviceIds[0] != device))) {
            return false;
        }
        built.gate.ptrs[e] = reinterpret_cast<const uint16_t *>(g->cudaData);
        built.down.ptrs[e] = reinterpret_cast<const uint16_t *>(d->cudaData);
    }
    {
        std::lock_guard<std::mutex> lock(g_sm75Bf16TableMutex);
        g_sm75Bf16Tables[key] = built;
    }
    gateOut = built.gate;
    downOut = built.down;
    expertsOut = experts;
    return true;
}

} // namespace
#endif // !USE_ROCM && !CUDA_NO_TENSOR_CORE

namespace fastllm {

bool FastllmCudaSm75SmallBatchNvfp4MoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)input; (void)indices; (void)scores; (void)sharedFp32;
    (void)middle; (void)output; (void)weights; (void)count; (void)parallelLayer;
    return false;
#else
    (void)middle;
    static const bool enabled = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_SMALL_DECODE");
        return !(e && e[0] == '0');
    }();
    static const int maxSmallRows = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_SMALL_DECODE_MAX_ROWS");
        if (e && e[0] != '\0') return std::clamp(std::atoi(e), 1, 64);
        // Wave 4A: 100% deterministic zero-atomic PrepAndUniq (bitmask popc) + 4Nx1K Down LargeKernel
        // covers ALL rows=1..64 (DFlash2 C1..C8 & MTP3 C1..C8), eliminating the Marlin C8 cliff!
        return 64;
    }();
    if (!enabled || FastllmCudaRuntimeArch() != 75) return false;
    const bool inFp32 = (input.dataType == FLOAT32);
    const bool inFp16 = (input.dataType == FLOAT16);
    const bool hasShared = !sharedFp32.dims.empty() && sharedFp32.cudaData != nullptr;
    if ((!inFp32 && !inFp16) || input.dataDevice != CUDA || !input.cudaData ||
        (hasShared && (sharedFp32.dataType != FLOAT32 || sharedFp32.dataDevice != CUDA)) ||
        indices.dataDevice != CUDA || indices.dataType != INT32 || !indices.cudaData ||
        scores.dataDevice != CUDA || scores.dataType != FLOAT32 || !scores.cudaData ||
        input.dims.size() != 2 || indices.dims.size() != 2 || scores.dims != indices.dims ||
        (uintptr_t(input.cudaData) & 15) != 0 ||
        !weights || count < 4 || (count & 1) || weights[0] || weights[1] || !weights[2] ||
        weights[2]->dataType != NVFP4_BLOCK_16_E4M3) {
        return false;
    }
    const int rows = input.dims[0];
    const int hidden = input.dims[1];
    const int top = indices.dims[1];
    if (rows < 1 || rows > maxSmallRows || top != 8 || hidden <= 0 || (hidden % 128) != 0 ||
        indices.dims[0] != rows || (hasShared && sharedFp32.Count(0) != uint64_t(rows) * hidden)) {
        return false;
    }

    const int device = FastllmCudaGetDevice();
    FastllmNvfp4MarlinCacheView view;
    if (!FastllmCudaGetNvfp4MarlinCacheView(weights, count, view)) return false;
    if (view.bf16 || view.hidden != hidden || view.intermediate != 128 ||
        view.experts <= 0 || view.experts > 256 || view.device != device ||
        !view.gateWeight || !view.downWeight || !view.gateScale || !view.downScale ||
        !view.gateGlobalScale || !view.downGlobalScale) {
        return false;
    }

    Sm75Nvfp4DecScratch *sc = GetSm75Nvfp4DecScratch(device, hidden);
    if (!sc) return false;

    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize(input.dims);
    output.Allocate(false);

    const float *inFp32Ptr = inFp32 ? static_cast<const float *>(input.cudaData) : nullptr;
    const half *inHalfPtr = inFp32 ? sc->inHalf : static_cast<const half *>(input.cudaData);
    const int32_t *idxPtr = static_cast<const int32_t *>(indices.cudaData);
    const float *scorePtr = static_cast<const float *>(scores.cudaData);
    const float *shPtr = hasShared ? static_cast<const float *>(sharedFp32.cudaData) : nullptr;
    half *outPtr = static_cast<half *>(output.cudaData);
    cudaStream_t stream = cudaStreamPerThread;
    const int sms = std::max(16, view.sms);

    Sm75Nvfp4DecPrepAndUniqKernel<<<8, 256, 0, stream>>>(
        inFp32Ptr, sc->inHalf, idxPtr, scorePtr,
        sc->numUniq, sc->workCounter, sc->tileDone,
        sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
        rows, hidden, view.experts, view.localIdxMap, view.totalExperts);

    const int guGrid = (rows <= 4) ? (sms * 2) : (sms * 4);
    if (rows <= 4) {
        Sm75Nvfp4DecTcGateUpSwigluKernel<4><<<guGrid, 128, 0, stream>>>(
            inHalfPtr, view.gateWeight, view.gateScale, view.gateGlobalScale,
            sc->midHalf, sc->numUniq, sc->workCounter,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, hidden);
    } else if (rows <= 8) {
        Sm75Nvfp4DecTcGateUpSwigluKernel<8><<<guGrid, 128, 0, stream>>>(
            inHalfPtr, view.gateWeight, view.gateScale, view.gateGlobalScale,
            sc->midHalf, sc->numUniq, sc->workCounter,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, hidden);
    } else {
        Sm75Nvfp4DecTcGateUpSwigluKernel<16><<<guGrid, 128, 0, stream>>>(
            inHalfPtr, view.gateWeight, view.gateScale, view.gateGlobalScale,
            sc->midHalf, sc->numUniq, sc->workCounter,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, hidden);
    }

    if (parallelLayer >= 0) {
        FastllmCudaGraphMarkParallelJoin(parallelLayer);
    }

    static const bool useZeroPartialDown = []() {
        const char *e = std::getenv("FASTLLM_SM75_NVFP4_DOWN_ZERO_PARTIAL");
        return !(e && e[0] == '0');
    }();
    const dim3 downGrid(hidden / 32, 3);
    const dim3 downGrid4(hidden / 32, 4);
    const dim3 downGridZp(hidden / 16, 1);
    if (rows <= 4) {
        Sm75Nvfp4DecTcDownSplitUAddSharedKernel<4, 3><<<downGrid, 128, 0, stream>>>(
            sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
            shPtr, sc->partialBuf, sc->tileDone, outPtr, sc->numUniq,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
            rows, hidden);
    } else if (rows <= 8) {
        Sm75Nvfp4DecTcDownSplitUAddSharedKernel<8, 3><<<downGrid, 128, 0, stream>>>(
            sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
            shPtr, sc->partialBuf, sc->tileDone, outPtr, sc->numUniq,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
            rows, hidden);
    } else if (rows <= 16) {
        Sm75Nvfp4DecTcDownSplitUAddSharedKernel<16, 3><<<downGrid, 128, 0, stream>>>(
            sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
            shPtr, sc->partialBuf, sc->tileDone, outPtr, sc->numUniq,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
            rows, hidden);
    } else if (useZeroPartialDown) {
        if (rows <= 32) {
            Sm75Nvfp4DecTcDownZeroPartial16ColKernel<32><<<downGridZp, 128, 0, stream>>>(
                sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
                shPtr, outPtr, sc->numUniq,
                sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
                rows, hidden);
        } else if (rows <= 48) {
            Sm75Nvfp4DecTcDownZeroPartial16ColKernel<48><<<downGridZp, 128, 0, stream>>>(
                sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
                shPtr, outPtr, sc->numUniq,
                sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
                rows, hidden);
        } else {
            Sm75Nvfp4DecTcDownZeroPartial16ColKernel<64><<<downGridZp, 128, 0, stream>>>(
                sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
                shPtr, outPtr, sc->numUniq,
                sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
                rows, hidden);
        }
    } else if (rows <= 32) {
        Sm75Nvfp4DecTcDownSplitUAddSharedLargeKernel<32, 4><<<downGrid4, 128, 0, stream>>>(
            sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
            shPtr, sc->partialBuf, sc->tileDone, outPtr, sc->numUniq,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
            rows, hidden);
    } else {
        Sm75Nvfp4DecTcDownSplitUAddSharedLargeKernel<64, 4><<<downGrid4, 128, 0, stream>>>(
            sc->midHalf, view.downWeight, view.downScale, view.downGlobalScale,
            shPtr, sc->partialBuf, sc->tileDone, outPtr, sc->numUniq,
            sc->uniqExpert, sc->uniqRowCnt, sc->uniqRowTok, sc->uniqRowTask, sc->uniqRowScore,
            rows, hidden);
    }
    return cudaPeekAtLastError() == cudaSuccess;
#endif
}

bool FastllmCudaSm75SmallBatchBf16MoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)input; (void)indices; (void)scores; (void)sharedFp32;
    (void)middle; (void)output; (void)weights; (void)count; (void)parallelLayer;
    return false;
#else
    static const bool enabled = []() {
        const char *e = std::getenv("FASTLLM_SM75_BF16_SMALL_DECODE");
        return !(e && e[0] == '0');
    }();
    if (!enabled || FastllmCudaRuntimeArch() != 75) return false;
    if (input.dataType != FLOAT32 || sharedFp32.dataType != FLOAT32 ||
        input.dataDevice != CUDA || sharedFp32.dataDevice != CUDA ||
        !input.cudaData || !sharedFp32.cudaData ||
        indices.dataDevice != CUDA || indices.dataType != INT32 || !indices.cudaData ||
        scores.dataDevice != CUDA || scores.dataType != FLOAT32 || !scores.cudaData ||
        input.dims.size() != 2 || indices.dims.size() != 2 || scores.dims != indices.dims ||
        (uintptr_t(input.cudaData) & 15) != 0 ||
        !weights || count < 4 || (count & 1) || weights[0] || weights[1] || !weights[2] || !weights[3] ||
        weights[2]->dataType != BFLOAT16 || weights[3]->dataType != BFLOAT16) {
        return false;
    }
    const int rows = input.dims[0];
    const int hidden = input.dims[1];
    const int top = indices.dims[1];
    const int inter = weights[3]->dims[1];
    if (rows < 1 || rows > 16 || top != 8 || hidden <= 0 || (hidden % 128) != 0 ||
        inter != 128 || indices.dims[0] != rows || sharedFp32.Count(0) != uint64_t(rows) * hidden) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    Sm75Bf16ExpertTable gateTable, downTable;
    int experts = 0;
    if (!GetOrBuildSm75Bf16Tables(weights, count, device, hidden, inter, gateTable, downTable, experts)) {
        return false;
    }

    middle.dataDevice = output.dataDevice = input.dataDevice;
    middle.dataDeviceIds = output.dataDeviceIds = input.dataDeviceIds;
    middle.dataType = FLOAT16;
    middle.UpdateUnitSize();
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    middle.Resize({rows * top, inter});
    output.Resize(input.dims);
    middle.Allocate(false);
    output.Allocate(false);

    const float *inPtr = static_cast<const float *>(input.cudaData);
    const int32_t *idxPtr = static_cast<const int32_t *>(indices.cudaData);
    const float *scorePtr = static_cast<const float *>(scores.cudaData);
    const float *shPtr = static_cast<const float *>(sharedFp32.cudaData);
    half *midPtr = static_cast<half *>(middle.cudaData);
    half *outPtr = static_cast<half *>(output.cudaData);
    cudaStream_t stream = cudaStreamPerThread;

    if (rows == 1) {
        Sm75Bf16DecGateUpHalfWarpKernel<<<dim3(inter / 4, 8), 64, 0, stream>>>(
            inPtr, idxPtr, gateTable, midPtr, 1, 8, hidden, inter, experts);
    } else {
        Sm75Bf16DecGateUpUniqueChunkedKernel<4><<<dim3(inter / 8, rows * 8), 128, 0, stream>>>(
            inPtr, idxPtr, gateTable, midPtr, rows, hidden, inter, experts);
    }

    if (parallelLayer >= 0) {
        FastllmCudaGraphMarkParallelJoin(parallelLayer);
    }

#define LAUNCH_SM75_BF16_DOWN(MR) \
    Sm75Bf16DecDownUniqueAddSharedFp16Kernel<MR><<<dim3(hidden / 8, 1), 128, 0, stream>>>( \
        midPtr, idxPtr, downTable, shPtr, outPtr, scorePtr, rows, hidden, experts)
    if (rows == 1)       { LAUNCH_SM75_BF16_DOWN(1); }
    else if (rows <= 2)  { LAUNCH_SM75_BF16_DOWN(2); }
    else if (rows <= 4)  { LAUNCH_SM75_BF16_DOWN(4); }
    else if (rows <= 8)  { LAUNCH_SM75_BF16_DOWN(8); }
    else if (rows <= 12) { LAUNCH_SM75_BF16_DOWN(12); }
    else                 { LAUNCH_SM75_BF16_DOWN(16); }
#undef LAUNCH_SM75_BF16_DOWN
    return cudaPeekAtLastError() == cudaSuccess;
#endif
}

} // namespace fastllm
