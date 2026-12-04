#pragma once
// Hopper SM90a warp-specialized Stream-K BF16 TMA+WGMMA GEMM for shapes where
// output tile count underfills SMs (e.g., O_proj N=4096 K=8192, DraftQKV,
// Draft_O, and non-64-multiple M on medium N). Uses register-direct coalesced
// float4 partial reduction and padded BF16 SMEM transpose.
#include "devices/cuda/fastllm-cuda.cuh"
#include "../linear/fastllm-bf16-lt.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace fastllm_streamk_sm90 {

using BF16 = __nv_bfloat16;
constexpr int kTileN = 128;
constexpr int kTileK = 64;
constexpr int kOutStride = kTileN + 8;

__device__ __forceinline__ unsigned SmemAddr(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t Desc128(const void *p) {
    return ((static_cast<uint64_t>(SmemAddr(p)) >> 4) & 0x3fffull) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void TmaLoad2D(void *dst, const CUtensorMap *map, int k, int row, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(SmemAddr(dst)), "l"(map), "r"(k), "r"(row), "r"(SmemAddr(bar)) : "memory");
}
__device__ __forceinline__ void MbarInit(uint64_t *bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(SmemAddr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void MbarArrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(SmemAddr(bar)) : "memory");
}
__device__ __forceinline__ void MbarExpectTx(uint64_t *bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(SmemAddr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void MbarWait(uint64_t *bar, int parity) {
    asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra wait_loop; }"
                 :: "r"(SmemAddr(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void StoreRel(int *ptr, int val) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ int LoadAcq(const int *ptr) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int BN> __device__ __forceinline__ void WgmmaBf16(float (&c)[BN / 2], uint64_t a, uint64_t b);

template <> __device__ __forceinline__ void WgmmaBf16<8>(float (&c)[4], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<16>(float (&c)[8], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<24>(float (&c)[12], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<32>(float (&c)[16], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<40>(float (&c)[20], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<48>(float (&c)[24], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<56>(float (&c)[28], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<64>(float (&c)[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<72>(float (&c)[36], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35}, %36, %37, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),
                   "+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<80>(float (&c)[40], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),
                   "+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<88>(float (&c)[44], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, %44, %45, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),
                   "+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),
                   "+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43])
                 : "l"(a), "l"(b));
}
template <> __device__ __forceinline__ void WgmmaBf16<96>(float (&c)[48], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
                   "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
                   "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
                   "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),
                   "+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),
                   "+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47])
                 : "l"(a), "l"(b));
}
#endif

template <int BN, int STAGES>
constexpr size_t SmemBytes() {
    size_t pipe = STAGES * (kTileN + BN) * kTileK * sizeof(BF16);
    size_t epil = BN * kOutStride * sizeof(BF16);
    return (((pipe + 1023) & ~size_t(1023)) + epil + 1023) & ~size_t(1023);
}

template <int BN, int STAGES>
__global__ __launch_bounds__(288, 1) void StreamKBf16Kernel(
        const __grid_constant__ CUtensorMap mapW,
        const __grid_constant__ CUtensorMap mapX,
        BF16 *__restrict__ out,
        float *__restrict__ partials,
        int *__restrict__ peerDone,
        int M, int N, int K) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char rawSmem[];
    constexpr int kStageElem = (kTileN + BN) * kTileK;
    constexpr int kStageBytes = kStageElem * sizeof(BF16);
    constexpr size_t kPipeBytes = (STAGES * kStageBytes + 1023) & ~size_t(1023);
    BF16 *smemPipe = reinterpret_cast<BF16 *>(rawSmem);
    BF16 *sOut = reinterpret_cast<BF16 *>(rawSmem + kPipeBytes);
    __shared__ uint64_t fullBar[STAGES];
    __shared__ uint64_t emptyBar[STAGES];

    const int tid = threadIdx.x;
    const int cid = blockIdx.x;
    const int numCTAs = gridDim.x;
    const int numN = N / kTileN;
    const int numK = K / kTileK;
    const int totalIters = numN * numK;

    auto ctaBeg = [&](int id) { return (id * totalIters) / numCTAs; };
    const int iterBeg = ctaBeg(cid);
    const int iterEnd = ctaBeg(cid + 1);
    if (iterBeg >= iterEnd) return;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            MbarInit(&fullBar[s], 1);
            MbarInit(&emptyBar[s], 2);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid >= 256) {
        if (tid == 256) {
            int stage = 0;
            int emptyParity = 1;
            int issued = 0;
            for (int iter = iterBeg; iter < iterEnd; ++iter) {
                const int nTile = iter / numK;
                const int kTile = iter - nTile * numK;
                if (issued >= STAGES) {
                    MbarWait(&emptyBar[stage], emptyParity);
                }
                BF16 *dst = smemPipe + stage * kStageElem;
                MbarExpectTx(&fullBar[stage], kStageBytes);
                TmaLoad2D(dst, &mapW, kTile * kTileK, nTile * kTileN, &fullBar[stage]);
                TmaLoad2D(dst + kTileN * kTileK, &mapX, kTile * kTileK, 0, &fullBar[stage]);
                ++issued;
                ++stage;
                if (stage == STAGES) { stage = 0; emptyParity ^= 1; }
            }
        }
        return;
    }

    const int wg = tid >> 7;
    const int lt = tid & 127;
    const int warp = lt >> 5, lane = lt & 31;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int cBase = (lane & 3) * 2;
    constexpr int kChunks = BN / 8;

    int stage = 0;
    int fullParity = 0;
    int curIter = iterBeg;

    while (curIter < iterEnd) {
        const int nTile = curIter / numK;
        const int kBeg = curIter - nTile * numK;
        const int kEnd = min(numK, iterEnd - nTile * numK);
        const int steps = kEnd - kBeg;
        curIter += steps;

        float acc[BN / 2] = {};
        int prevStage = -1;
        for (int s = 0; s < steps; ++s) {
            MbarWait(&fullBar[stage], fullParity);
            const BF16 *wPtr = smemPipe + stage * kStageElem + wg * 64 * kTileK;
            const BF16 *xPtr = smemPipe + stage * kStageElem + kTileN * kTileK;

            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int kk = 0; kk < kTileK; kk += 16) {
                WgmmaBf16<BN>(acc, Desc128(wPtr + kk), Desc128(xPtr + kk));
            }
            asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (prevStage >= 0 && lt == 0) MbarArrive(&emptyBar[prevStage]);
            prevStage = stage;
            ++stage;
            if (stage == STAGES) { stage = 0; fullParity ^= 1; }
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if (prevStage >= 0 && lt == 0) MbarArrive(&emptyBar[prevStage]);

        if (kBeg > 0) {
            float4 *dst4 = reinterpret_cast<float4 *>(partials + size_t(cid) * kChunks * 256 * 4);
#pragma unroll
            for (int n = 0; n < kChunks; ++n) {
                dst4[n * 256 + tid] = make_float4(acc[n * 4 + 0], acc[n * 4 + 1], acc[n * 4 + 2], acc[n * 4 + 3]);
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (tid == 0) StoreRel(&peerDone[cid], 1);
        } else {
            if (kEnd < numK) {
                const int tileEndIter = (nTile + 1) * numK;
                if (tid == 0) {
                    for (int p = cid + 1; p < numCTAs && ctaBeg(p) < tileEndIter; ++p) {
                        if (ctaBeg(p) == ctaBeg(p + 1)) continue;
                        while (LoadAcq(&peerDone[p]) == 0) {}
                        StoreRel(&peerDone[p], 0);
                    }
                }
                asm volatile("bar.sync 1, 256;" ::: "memory");
                for (int p = cid + 1; p < numCTAs && ctaBeg(p) < tileEndIter; ++p) {
                    if (ctaBeg(p) == ctaBeg(p + 1)) continue;
                    const float4 *src4 = reinterpret_cast<const float4 *>(partials + size_t(p) * kChunks * 256 * 4);
#pragma unroll
                    for (int n = 0; n < kChunks; ++n) {
                        const float4 v = src4[n * 256 + tid];
                        acc[n * 4 + 0] += v.x;
                        acc[n * 4 + 1] += v.y;
                        acc[n * 4 + 2] += v.z;
                        acc[n * 4 + 3] += v.w;
                    }
                }
            }
            const int nColBase = wg * 64;
#pragma unroll
            for (int n = 0; n < kChunks; ++n) {
                const int m0 = n * 8 + cBase;
                sOut[(m0 + 0) * kOutStride + nColBase + r0] = __float2bfloat16_rn(acc[n * 4 + 0]);
                sOut[(m0 + 1) * kOutStride + nColBase + r0] = __float2bfloat16_rn(acc[n * 4 + 1]);
                sOut[(m0 + 0) * kOutStride + nColBase + r1] = __float2bfloat16_rn(acc[n * 4 + 2]);
                sOut[(m0 + 1) * kOutStride + nColBase + r1] = __float2bfloat16_rn(acc[n * 4 + 3]);
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int nRow = nTile * kTileN;
            for (int i = tid; i < M * (kTileN / 8); i += 256) {
                const int m = i >> 4;
                const int c8 = (i & 15) << 3;
                *reinterpret_cast<uint4 *>(out + size_t(m) * N + nRow + c8) =
                    *reinterpret_cast<const uint4 *>(sOut + m * kOutStride + c8);
            }
            if (curIter < iterEnd) asm volatile("bar.sync 1, 256;" ::: "memory");
        }
    }
#endif
}

template <int BN, int STAGES>
constexpr size_t SplitKSmem64() {
    size_t pipe = STAGES * (64 + BN) * kTileK * sizeof(BF16);
    size_t epil = BN * 72 * sizeof(BF16);
    return (((pipe + 1023) & ~size_t(1023)) + epil + 1023) & ~size_t(1023);
}

// Single-kernel zero-memset, zero-spin Split-K TMA+WGMMA BF16 GEMM for small M (1..24)
// and narrow N (2048..5120, e.g. O_proj, dspark.fc, DraftQKV, DraftO, IndexerProj).
// Runs 2 CTAs/SM with 1 WG compute + 1 DMA warp; the last arriving split reduces and
// self-resets tileDone[nTile] to 0, combining partials inside the GEMM kernel.
template <int BN, int STAGES, int SPLIT_K>
__global__ __launch_bounds__(160, SPLIT_K == 1 ? 1 : 2) void SplitK64Bf16Kernel(
        const __grid_constant__ CUtensorMap mapW,
        const __grid_constant__ CUtensorMap mapX,
        BF16 *__restrict__ out,
        float *__restrict__ partials,
        unsigned *__restrict__ tileDone,
        int M, int N, int K) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char rawSmem[];
    constexpr int kSubN = 64;
    constexpr int kSubOutStride = 72;
    constexpr int kStageElem = (kSubN + BN) * kTileK;
    constexpr int kStageBytes = kStageElem * sizeof(BF16);
    constexpr size_t kPipeBytes = (STAGES * kStageBytes + 1023) & ~size_t(1023);
    BF16 *smemPipe = reinterpret_cast<BF16 *>(rawSmem);
    BF16 *sOut = reinterpret_cast<BF16 *>(rawSmem + kPipeBytes);
    __shared__ uint64_t fullBar[STAGES];
    __shared__ uint64_t emptyBar[STAGES];

    const int tid = threadIdx.x;
    const int nTile = blockIdx.x;
    const int sp = blockIdx.y;
    const int numK = K / kTileK;
    const int kBeg = (sp * numK) / SPLIT_K;
    const int kEnd = ((sp + 1) * numK) / SPLIT_K;
    const int steps = kEnd - kBeg;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            MbarInit(&fullBar[s], 1);
            MbarInit(&emptyBar[s], 1);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (tid >= 128) {
        if (tid == 128) {
            int stage = 0, emptyParity = 1;
            for (int s = 0; s < steps; ++s) {
                if (s >= STAGES) MbarWait(&emptyBar[stage], emptyParity);
                BF16 *dst = smemPipe + stage * kStageElem;
                MbarExpectTx(&fullBar[stage], kStageBytes);
                TmaLoad2D(dst, &mapW, (kBeg + s) * kTileK, nTile * kSubN, &fullBar[stage]);
                TmaLoad2D(dst + kSubN * kTileK, &mapX, (kBeg + s) * kTileK, 0, &fullBar[stage]);
                if (++stage == STAGES) { stage = 0; emptyParity ^= 1; }
            }
        }
        return;
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int cBase = (lane & 3) * 2;
    constexpr int kChunks = BN / 8;

    float acc[BN / 2] = {};
    int stage = 0, fullParity = 0, prevStage = -1;
    for (int s = 0; s < steps; ++s) {
        MbarWait(&fullBar[stage], fullParity);
        const BF16 *wPtr = smemPipe + stage * kStageElem;
        const BF16 *xPtr = wPtr + kSubN * kTileK;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < kTileK; kk += 16) {
            WgmmaBf16<BN>(acc, Desc128(wPtr + kk), Desc128(xPtr + kk));
        }
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (prevStage >= 0 && tid == 0) MbarArrive(&emptyBar[prevStage]);
        prevStage = stage;
        if (++stage == STAGES) { stage = 0; fullParity ^= 1; }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

    if constexpr (SPLIT_K > 1) {
        float4 *dst4 = reinterpret_cast<float4 *>(partials + (size_t(nTile) * SPLIT_K + sp) * kChunks * 128 * 4);
#pragma unroll
        for (int n = 0; n < kChunks; ++n) {
            dst4[n * 128 + tid] = make_float4(acc[n * 4 + 0], acc[n * 4 + 1], acc[n * 4 + 2], acc[n * 4 + 3]);
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
        __shared__ int isLast;
        if (tid == 0) {
            unsigned oldVal;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(oldVal) : "l"(tileDone + nTile) : "memory");
            isLast = (oldVal == SPLIT_K - 1u);
            if (isLast) {
                asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(tileDone + nTile) : "memory");
            }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (!isLast) return;
#pragma unroll
        for (int p = 0; p < SPLIT_K; ++p) {
            if (p == sp) continue;
            const float4 *src4 = reinterpret_cast<const float4 *>(partials + (size_t(nTile) * SPLIT_K + p) * kChunks * 128 * 4);
#pragma unroll
            for (int n = 0; n < kChunks; ++n) {
                const float4 v = src4[n * 128 + tid];
                acc[n * 4 + 0] += v.x;
                acc[n * 4 + 1] += v.y;
                acc[n * 4 + 2] += v.z;
                acc[n * 4 + 3] += v.w;
            }
        }
    }

#pragma unroll
    for (int n = 0; n < kChunks; ++n) {
        const int m0 = n * 8 + cBase;
        sOut[(m0 + 0) * kSubOutStride + r0] = __float2bfloat16_rn(acc[n * 4 + 0]);
        sOut[(m0 + 1) * kSubOutStride + r0] = __float2bfloat16_rn(acc[n * 4 + 1]);
        sOut[(m0 + 0) * kSubOutStride + r1] = __float2bfloat16_rn(acc[n * 4 + 2]);
        sOut[(m0 + 1) * kSubOutStride + r1] = __float2bfloat16_rn(acc[n * 4 + 3]);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int nRow = nTile * kSubN;
    for (int i = tid; i < M * (kSubN / 8); i += 128) {
        const int m = i >> 3;
        const int c8 = (i & 7) << 3;
        *reinterpret_cast<uint4 *>(out + size_t(m) * N + nRow + c8) =
            *reinterpret_cast<const uint4 *>(sOut + m * kSubOutStride + c8);
    }
#endif
}

inline bool MakeTmaMap(CUtensorMap &map, const void *ptr, int rows, int K, int boxRows,
                       CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
    cuuint64_t dims[] = {uint64_t(K), uint64_t(rows)};
    cuuint64_t stride[] = {uint64_t(K) * sizeof(BF16)};
    cuuint32_t box[] = {uint32_t(kTileK), uint32_t(boxRows)}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr),
        dims, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int BN, int STAGES>
inline bool PrepareAttr() {
    return cudaFuncSetAttribute(StreamKBf16Kernel<BN, STAGES>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<BN, STAGES>()) == cudaSuccess;
}

template <int BN, int STAGES, int SPLIT_K>
inline bool PrepareSplitKAttr() {
    return cudaFuncSetAttribute(SplitK64Bf16Kernel<BN, STAGES, SPLIT_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SplitKSmem64<BN, STAGES>()) == cudaSuccess;
}

inline int PreparedSmCount() {
    const int dev = FastllmCudaGetDevice();
    static thread_local std::unordered_map<int, int> counts;
    auto found = counts.find(dev);
    if (found != counts.end()) return found->second;
    if (FastllmCudaGraphIsCapturingFast()) return 0;
    int sms = 0, cooperative = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess ||
        !cooperative || sms <= 0) return 0;
    if (!PrepareAttr<8, 10>() || !PrepareAttr<16, 9>() || !PrepareAttr<24, 9>() ||
        !PrepareAttr<32, 8>() || !PrepareAttr<40, 7>() || !PrepareAttr<48, 7>() ||
        !PrepareAttr<56, 7>() || !PrepareAttr<64, 7>() || !PrepareAttr<72, 7>() ||
        !PrepareAttr<80, 7>() || !PrepareAttr<88, 6>() || !PrepareAttr<96, 6>() ||
        !PrepareSplitKAttr<8, 14, 1>() || !PrepareSplitKAttr<16, 12, 1>() ||
        !PrepareSplitKAttr<8, 10, 2>() || !PrepareSplitKAttr<16, 9, 2>() || !PrepareSplitKAttr<24, 8, 2>()) {
        cudaGetLastError();
        return 0;
    }
    return counts.emplace(dev, std::min(sms, 256)).first->second;
}

template <int BN, int STAGES, int SPLIT_K>
inline bool LaunchSplitK64(const BF16 *input, const BF16 *weight, BF16 *output,
                           int M, int K, int N, cudaStream_t stream) {
    CUtensorMap mapW, mapX;
    if (!MakeTmaMap(mapW, weight, N, K, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !MakeTmaMap(mapX, input, M, K, BN, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
    constexpr size_t smem = SplitKSmem64<BN, STAGES>();
    float *partials = nullptr;
    unsigned *done = nullptr;
    if constexpr (SPLIT_K > 1) {
        const int tiles = N / 64;
        const size_t elements = size_t(tiles) * SPLIT_K * (BN / 8) * 128 * 4;
        partials = static_cast<float *>(fastllm_bf16_lt::BorrowWorkspace(
            elements * sizeof(float) + tiles * sizeof(unsigned)));
        if (!partials) return false;
        done = reinterpret_cast<unsigned *>(partials + elements);
        fastllm_bf16_lt::CheckCuda(cudaMemsetAsync(done, 0, tiles * sizeof(unsigned), stream));
    }
    SplitK64Bf16Kernel<BN, STAGES, SPLIT_K><<<dim3(N / 64, SPLIT_K), 160, smem, stream>>>(
        mapW, mapX, output, partials, done, M, N, K);
    return cudaGetLastError() == cudaSuccess;
}

template <int BN, int STAGES>
inline bool LaunchTyped(const BF16 *input, const BF16 *weight, BF16 *output,
                        int M, int K, int N, int sms, cudaStream_t stream,
                        CUtensorMapL2promotion wL2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
    CUtensorMap mapW, mapX;
    if (!MakeTmaMap(mapW, weight, N, K, kTileN, wL2) || !MakeTmaMap(mapX, input, M, K, BN)) return false;
    const int totalIters = (N / kTileN) * (K / kTileK);
    const int numCtas = std::min(sms, totalIters);
    if (numCtas <= 0) return false;
    constexpr size_t smem = SmemBytes<BN, STAGES>();
    const size_t elements = size_t(numCtas) * (BN / 8) * 256 * 4;
    auto *partials = static_cast<float *>(fastllm_bf16_lt::BorrowWorkspace(
        elements * sizeof(float) + numCtas * sizeof(int)));
    if (!partials) return false;
    auto *done = reinterpret_cast<int *>(partials + elements);
    fastllm_bf16_lt::CheckCuda(cudaMemsetAsync(done, 0, numCtas * sizeof(int), stream));
    // A CTA can wait for a peer's partial tile, so the whole grid must be resident.
    void *args[] = {&mapW, &mapX, &output, &partials, &done, &M, &N, &K};
    return cudaLaunchCooperativeKernel((const void *)StreamKBf16Kernel<BN, STAGES>,
        numCtas, 288, args, smem, stream) == cudaSuccess;
}

inline bool TryLaunch(const BF16 *input, const BF16 *weight, BF16 *output,
                      int M, int K, int N, cudaStream_t stream) {
    if (FastllmCudaRuntimeArch() != 90 || (stream && stream != cudaStreamPerThread)) return false;
    if (M < 1 || M > 96 || N < 2048 || K < 2048 || (K % kTileK) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(input) & 15) ||
        (reinterpret_cast<uintptr_t>(weight) & 15) ||
        (reinterpret_cast<uintptr_t>(output) & 15)) return false;
    // Small-M (1..24) narrow-N (2048..5120) projections (O_proj, dspark.fc, DraftQKV, DraftO, IndexerProj):
    // - N > 4096 && K <= 8192 (e.g., DraftQKV N=5120, K=4096): 80*2=160 CTAs spills a 2nd wave on 78 SMs;
    //   StreamK128 (78 CTAs, L2_NONE) runs 1 balanced wave (-2.2 us/layer).
    // - N == 4096 && K <= 8192 && M <= 16 (O_proj, DraftO): SPLIT_K=1 (64 CTAs, STAGES=14/12) avoids
    //   partials/fence/atomic overhead.
    // - Otherwise (incl. dspark.fc K=32768, M <= 24): SplitK64 SPLIT_K=2 beats cuBLASLt.
    if (M <= 24 && N <= 5120 && K >= 4096 && K <= 32768 && (N % 64) == 0) {
        const int sms = PreparedSmCount();
        if (!sms) return false;
        if (N > 4096 && K <= 8192 && (N % kTileN) == 0) {
            if (M <= 8)  return LaunchTyped<8, 10>(input, weight, output, M, K, N, sms, stream, CU_TENSOR_MAP_L2_PROMOTION_NONE);
            if (M <= 16) return LaunchTyped<16, 9>(input, weight, output, M, K, N, sms, stream, CU_TENSOR_MAP_L2_PROMOTION_NONE);
            return LaunchTyped<24, 9>(input, weight, output, M, K, N, sms, stream, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        }
        if (M <= 16 && N == 4096 && K <= 8192) {
            if (M <= 8) return LaunchSplitK64<8, 14, 1>(input, weight, output, M, K, N, stream);
            return LaunchSplitK64<16, 12, 1>(input, weight, output, M, K, N, stream);
        }
        if (M <= 8)  return LaunchSplitK64<8, 10, 2>(input, weight, output, M, K, N, stream);
        if (M <= 16) return LaunchSplitK64<16, 9, 2>(input, weight, output, M, K, N, stream);
        return LaunchSplitK64<24, 8, 2>(input, weight, output, M, K, N, stream);
    }
    if (M < 24 || (N % kTileN) != 0) return false;
    // Medium-M (24..96) Stream-K dispatch where Stream-K beats cuBLASLt / GemmEx on Hopper:
    // - Very large-K projections (K >= 16384, e.g., dspark.fc K=32768, N=4096) across M in [24..96].
    // - Large-K projections (K >= 8192, e.g., O_proj K=8192, N=4096) on M != 64 (cuBLASLt wins at M==64).
    // - Wide-N projections (N in [12288..14336], e.g., FullQKV N=13568) on M >= 40, non-64-multiple M.
    if (!(K >= 16384 || (K >= 8192 && M != 64) ||
          (N >= 12288 && N <= 14336 && M >= 40 && (M % 64) != 0))) return false;
    const int sms = PreparedSmCount();
    if (!sms) return false;
    if (M <= 32) return LaunchTyped<32, 8>(input, weight, output, M, K, N, sms, stream);
    if (M <= 40) return LaunchTyped<40, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 48) return LaunchTyped<48, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 56) return LaunchTyped<56, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 64) return LaunchTyped<64, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 72) return LaunchTyped<72, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 80) return LaunchTyped<80, 7>(input, weight, output, M, K, N, sms, stream);
    if (M <= 88) return LaunchTyped<88, 6>(input, weight, output, M, K, N, sms, stream);
    return LaunchTyped<96, 6>(input, weight, output, M, K, N, sms, stream);
}

} // namespace fastllm_streamk_sm90
