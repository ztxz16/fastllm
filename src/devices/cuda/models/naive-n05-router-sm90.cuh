#pragma once
// Hopper SM90a on-the-fly 3-term BF16-split WGMMA exact FP32 Router + fused Top-8 selection.
// Achieves 21-bit mantissa accuracy (maxAbs < 1e-6 vs FP32 dot product) at Hopper BF16 WGMMA
// throughput while reading the 4 MB FP32 router weight matrix only once for rows <= 96.
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <cooperative_groups.h>
#include "../linear/fastllm-bf16-lt.cuh"

namespace naive_router_sm90 {

using BF16 = __nv_bfloat16;
constexpr int kHidden = 4096;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kSplitK = 16;

namespace detail {

__device__ __forceinline__ int Swiz64(int row, int col) {
    return row * 64 + ((col & 63) ^ ((row & 7) << 3));
}

__device__ __forceinline__ unsigned long long DescK(const void *p) {
    return (((unsigned)__cvta_generic_to_shared(p) >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void cp_async16(void *dst, const void *src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(a), "l"(src), "r"(valid ? 16 : 0) : "memory");
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void Wgmma64x8(float (&c)[4], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x16(float (&c)[8], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x32(float (&c)[16], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x48(float (&c)[24], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
                   "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x64(float (&c)[32], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
                   "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
                   "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x72(float (&c)[36], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35}, %36, %37, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
                   "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
                   "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
                   "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x80(float (&c)[40], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
                   "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
                   "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
                   "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
                 : "l"(a), "l"(b));
}
__device__ __forceinline__ void Wgmma64x96(float (&c)[48], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
                   "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
                   "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
                   "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
                   "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
                   "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47])
                 : "l"(a), "l"(b));
}
#endif

template <int BN>
constexpr size_t SmemBytes() {
    return (2 * 3 * 4096 + 2 * BN * 64) * sizeof(BF16);
}

template <int BN>
__global__ __launch_bounds__(128, 3) void RouterWgmmaSplit3Kernel(
        const BF16 *__restrict__ input, const float *__restrict__ weight,
        float *__restrict__ partial, int rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int BM = 64, BK = 64;
    constexpr int kPerSplit = kHidden / kSplitK;
    constexpr int kIters = kPerSplit / BK;
    const int tid = threadIdx.x;
    const int firstExpert = blockIdx.x * BM;
    const int firstRow = blockIdx.y * BN;
    const int split = blockIdx.z;
    const int kStart = split * kPerSplit;

    extern __shared__ __align__(1024) unsigned char smem[];
    BF16 *sWbf = reinterpret_cast<BF16 *>(smem); // [2][3][4096]
    BF16 *sX   = sWbf + 2 * 3 * 4096;            // [2][BN * 64]

    auto loadAndSplitW = [&](int st, int kBase) {
        BF16 *w0 = sWbf + (st * 3 + 0) * 4096;
        BF16 *w1 = sWbf + (st * 3 + 1) * 4096;
        BF16 *w2 = sWbf + (st * 3 + 2) * 4096;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int idx = g * 128 + tid;
            const int e = idx >> 3;
            const int c = (idx & 7) << 3;
            const float *src = weight + size_t(firstExpert + e) * kHidden + kBase + c;
            const float4 a = __ldg(reinterpret_cast<const float4 *>(src));
            const float4 b = __ldg(reinterpret_cast<const float4 *>(src + 4));

            __nv_bfloat162 p0[4], p1[4], p2[4];
            auto split2 = [&](float x, float y, __nv_bfloat162 &t0, __nv_bfloat162 &t1, __nv_bfloat162 &t2) {
                t0 = __floats2bfloat162_rn(x, y);
                float2 f0 = __bfloat1622float2(t0);
                float rx = x - f0.x, ry = y - f0.y;
                t1 = __floats2bfloat162_rn(rx, ry);
                float2 f1 = __bfloat1622float2(t1);
                t2 = __floats2bfloat162_rn(rx - f1.x, ry - f1.y);
            };
            split2(a.x, a.y, p0[0], p1[0], p2[0]);
            split2(a.z, a.w, p0[1], p1[1], p2[1]);
            split2(b.x, b.y, p0[2], p1[2], p2[2]);
            split2(b.z, b.w, p0[3], p1[3], p2[3]);

            const int off = Swiz64(e, c);
            *reinterpret_cast<uint4 *>(w0 + off) = *reinterpret_cast<const uint4 *>(p0);
            *reinterpret_cast<uint4 *>(w1 + off) = *reinterpret_cast<const uint4 *>(p1);
            *reinterpret_cast<uint4 *>(w2 + off) = *reinterpret_cast<const uint4 *>(p2);
        }
    };

    auto loadX = [&](int st, int kBase) {
        BF16 *dst = sX + st * BN * 64;
        #pragma unroll
        for (int i = tid; i < BN * 8; i += 128) {
            const int r = i >> 3, c = (i & 7) << 3;
            const int gr = firstRow + r;
            cp_async16(dst + Swiz64(r, c), input + size_t(gr < rows ? gr : 0) * kHidden + kBase + c, gr < rows);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    loadX(0, kStart);
    loadAndSplitW(0, kStart);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    constexpr int kAcc = BN / 2;
    float acc[kAcc] = {};

    for (int it = 0; it < kIters; ++it) {
        const int st = it & 1;
        const int nxt = st ^ 1;
        const bool hasNext = (it + 1 < kIters);

        const BF16 *xTile = sX + st * BN * 64;
        asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int term = 0; term < 3; ++term) {
            const BF16 *wTile = sWbf + (st * 3 + term) * 4096;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                if constexpr (BN == 32)      Wgmma64x32(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 48) Wgmma64x48(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 64) Wgmma64x64(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 72) Wgmma64x72(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 80) Wgmma64x80(acc, DescK(wTile + k), DescK(xTile + k));
                else                         Wgmma64x96(acc, DescK(wTile + k), DescK(xTile + k));
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

        if (hasNext) {
            loadX(nxt, kStart + (it + 1) * BK);
            loadAndSplitW(nxt, kStart + (it + 1) * BK);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if (hasNext) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }

    constexpr int kOutStride = 68;
    float *sOut = reinterpret_cast<float *>(smem); // [BN][68] (bank-conflict-free)
    const int warp = tid >> 5, lane = tid & 31;
    const int e0 = warp * 16 + (lane >> 2), e1 = e0 + 8;
    const int colBase = (lane & 3) * 2;
    #pragma unroll
    for (int n = 0; n < BN / 8; ++n) {
        const int r0 = n * 8 + colBase;
        sOut[(r0 + 0) * kOutStride + e0] = acc[n * 4 + 0];
        sOut[(r0 + 1) * kOutStride + e0] = acc[n * 4 + 1];
        sOut[(r0 + 0) * kOutStride + e1] = acc[n * 4 + 2];
        sOut[(r0 + 1) * kOutStride + e1] = acc[n * 4 + 3];
    }
    __syncthreads();

    // Store partial[row][split][expert] so each row's 16 splits are contiguous in L2!
    for (int i = tid; i < BN * 16; i += 128) {
        const int r = i >> 4, c4 = (i & 15) << 2;
        const int gr = firstRow + r;
        if (gr < rows) {
            float4 v = *reinterpret_cast<const float4 *>(sOut + r * kOutStride + c4);
            *reinterpret_cast<float4 *>(partial + (size_t(gr) * kSplitK + split) * kExperts + firstExpert + c4) = v;
        }
    }
#endif
}

// Single-kernel co-resident Router WGMMA + cooperative grid sync + 1-warp-per-row Top-8.
// Uses SPLIT_K=32 (128 CTAs, 2 CTAs/SM) for rows <= 32 and SPLIT_K=16 (64 CTAs) for rows 33..96.
template <int BN, int SPLIT_K = kSplitK, int MIN_BLOCKS = (SPLIT_K > 16 ? 2 : 1)>
__global__ __launch_bounds__(128, MIN_BLOCKS) void RouterWgmmaSplit3FusedKernel(
        const BF16 *__restrict__ input, const float *__restrict__ weight, const float *__restrict__ bias,
        float *__restrict__ partial,
        int *__restrict__ indices, float *__restrict__ scores,
        int rows, bool normalize, float scale) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int BM = 64, BK = 64;
    constexpr int kPerSplit = kHidden / SPLIT_K;
    constexpr int kIters = kPerSplit / BK;
    constexpr int kNumCtas = 4 * SPLIT_K;
    const int tid = threadIdx.x;
    const int firstExpert = blockIdx.x * BM;
    const int split = blockIdx.z;
    const int ctaId = blockIdx.x + split * 4;
    const int kStart = split * kPerSplit;

    extern __shared__ __align__(1024) unsigned char smem[];
    BF16 *sWbf = reinterpret_cast<BF16 *>(smem);
    BF16 *sX   = sWbf + 2 * 3 * 4096;

    auto loadAndSplitW = [&](int st, int kBase) {
        BF16 *w0 = sWbf + (st * 3 + 0) * 4096;
        BF16 *w1 = sWbf + (st * 3 + 1) * 4096;
        BF16 *w2 = sWbf + (st * 3 + 2) * 4096;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int idx = g * 128 + tid;
            const int e = idx >> 3;
            const int c = (idx & 7) << 3;
            const float *src = weight + size_t(firstExpert + e) * kHidden + kBase + c;
            const float4 a = __ldg(reinterpret_cast<const float4 *>(src));
            const float4 b = __ldg(reinterpret_cast<const float4 *>(src + 4));
            __nv_bfloat162 p0[4], p1[4], p2[4];
            auto split2 = [&](float x, float y, __nv_bfloat162 &t0, __nv_bfloat162 &t1, __nv_bfloat162 &t2) {
                t0 = __floats2bfloat162_rn(x, y);
                float2 f0 = __bfloat1622float2(t0);
                float rx = x - f0.x, ry = y - f0.y;
                t1 = __floats2bfloat162_rn(rx, ry);
                float2 f1 = __bfloat1622float2(t1);
                t2 = __floats2bfloat162_rn(rx - f1.x, ry - f1.y);
            };
            split2(a.x, a.y, p0[0], p1[0], p2[0]);
            split2(a.z, a.w, p0[1], p1[1], p2[1]);
            split2(b.x, b.y, p0[2], p1[2], p2[2]);
            split2(b.z, b.w, p0[3], p1[3], p2[3]);
            const int off = Swiz64(e, c);
            *reinterpret_cast<uint4 *>(w0 + off) = *reinterpret_cast<const uint4 *>(p0);
            *reinterpret_cast<uint4 *>(w1 + off) = *reinterpret_cast<const uint4 *>(p1);
            *reinterpret_cast<uint4 *>(w2 + off) = *reinterpret_cast<const uint4 *>(p2);
        }
    };

    auto loadX = [&](int st, int kBase) {
        BF16 *dst = sX + st * BN * 64;
        #pragma unroll
        for (int i = tid; i < BN * 8; i += 128) {
            const int r = i >> 3, c = (i & 7) << 3;
            cp_async16(dst + Swiz64(r, c), input + size_t(r < rows ? r : 0) * kHidden + kBase + c, r < rows);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    loadX(0, kStart);
    loadAndSplitW(0, kStart);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    constexpr int kAcc = BN / 2;
    float acc[kAcc] = {};

    for (int it = 0; it < kIters; ++it) {
        const int st = it & 1;
        const int nxt = st ^ 1;
        const bool hasNext = (it + 1 < kIters);
        const BF16 *xTile = sX + st * BN * 64;
        asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int term = 0; term < 3; ++term) {
            const BF16 *wTile = sWbf + (st * 3 + term) * 4096;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                if constexpr (BN == 8)       Wgmma64x8(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 16) Wgmma64x16(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 32) Wgmma64x32(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 48) Wgmma64x48(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 64) Wgmma64x64(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 72) Wgmma64x72(acc, DescK(wTile + k), DescK(xTile + k));
                else if constexpr (BN == 80) Wgmma64x80(acc, DescK(wTile + k), DescK(xTile + k));
                else                         Wgmma64x96(acc, DescK(wTile + k), DescK(xTile + k));
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        if (hasNext) {
            loadX(nxt, kStart + (it + 1) * BK);
            loadAndSplitW(nxt, kStart + (it + 1) * BK);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if (hasNext) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }

    constexpr int kOutStride = 68;
    float *sOut = reinterpret_cast<float *>(smem);
    const int warp = tid >> 5, lane = tid & 31;
    const int e0 = warp * 16 + (lane >> 2), e1 = e0 + 8;
    const int colBase = (lane & 3) * 2;
    #pragma unroll
    for (int n = 0; n < BN / 8; ++n) {
        const int r0 = n * 8 + colBase;
        sOut[(r0 + 0) * kOutStride + e0] = acc[n * 4 + 0];
        sOut[(r0 + 1) * kOutStride + e0] = acc[n * 4 + 1];
        sOut[(r0 + 0) * kOutStride + e1] = acc[n * 4 + 2];
        sOut[(r0 + 1) * kOutStride + e1] = acc[n * 4 + 3];
    }
    __syncthreads();
    for (int i = tid; i < rows * 16; i += 128) {
        const int r = i >> 4, c4 = (i & 15) << 2;
        *reinterpret_cast<float4 *>(partial + (size_t(r) * SPLIT_K + split) * kExperts + firstExpert + c4) =
            *reinterpret_cast<const float4 *>(sOut + r * kOutStride + c4);
    }

    cooperative_groups::this_grid().sync();

    // 1 warp per row across all co-resident CTAs (zero SMEM/sync in epilogue).
    const int row = warp * kNumCtas + ctaId;
    if (row >= rows) return;
    const float *rowBase = partial + size_t(row) * SPLIT_K * kExperts;
    const int eLo = lane * 4, eHi = 128 + lane * 4;
    float sLo[4] = {}, sHi[4] = {};
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        const float *sp = rowBase + s * kExperts;
        const float4 v0 = *reinterpret_cast<const float4 *>(sp + eLo);
        const float4 v1 = *reinterpret_cast<const float4 *>(sp + eHi);
        sLo[0] += v0.x; sLo[1] += v0.y; sLo[2] += v0.z; sLo[3] += v0.w;
        sHi[0] += v1.x; sHi[1] += v1.y; sHi[2] += v1.z; sHi[3] += v1.w;
    }
    const float4 bLo = bias ? __ldg(reinterpret_cast<const float4 *>(bias + eLo)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 bHi = bias ? __ldg(reinterpret_cast<const float4 *>(bias + eHi)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float bArr[8] = {bLo.x, bLo.y, bLo.z, bLo.w, bHi.x, bHi.y, bHi.z, bHi.w};
    const float sums[8] = {sLo[0], sLo[1], sLo[2], sLo[3], sHi[0], sHi[1], sHi[2], sHi[3]};
    const int   eIds[8] = {eLo, eLo + 1, eLo + 2, eLo + 3, eHi, eHi + 1, eHi + 2, eHi + 3};
    float probs[8], keys[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = 1.0f / (1.0f + expf(-sums[i]));
        probs[i] = isfinite(p) ? p : 0.f;
        const float k = probs[i] + bArr[i];
        keys[i] = isfinite(k) ? k : -FLT_MAX;
    }
    int myId = 0;
    float myProb = 0.f, totalProb = 0.f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bestV = -FLT_MAX;
        int bestI = kExperts;
        float bestP = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (keys[i] > bestV || (keys[i] == bestV && eIds[i] < bestI)) {
                bestV = keys[i]; bestI = eIds[i]; bestP = probs[i];
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bestV, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bestI, d);
            const float op = __shfl_xor_sync(0xffffffffu, bestP, d);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov; bestI = oi; bestP = op;
            }
        }
        if (lane == k) { myId = bestI; myProb = bestP; }
        totalProb += bestP;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (eIds[i] == bestI) keys[i] = -FLT_MAX;
        }
    }
    if (lane < kTopK) {
        const float denom = (normalize && totalProb > 1.e-20f) ? totalProb : 1.f;
        indices[row * kTopK + lane] = myId;
        scores[row * kTopK + lane] = myProb / denom * scale;
    }
#endif
}

// 4 warps/CTA (1 warp per row), zero SMEM, zero __syncthreads(), zero local spills!
// Each lane owns 8 experts (2 float4 loads per split, 100% coalesced across the warp!).
__global__ __launch_bounds__(128) void ReduceSigmoidTopK8WarpKernel(
        const float *__restrict__ partial, const float *__restrict__ bias,
        int *__restrict__ indices, float *__restrict__ scores,
        int rows, bool normalize, float scale) {
    const int warpGlobal = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warpGlobal >= rows) return;
    const int lane = threadIdx.x & 31;
    const float *rowBase = partial + size_t(warpGlobal) * kSplitK * kExperts;

    // Interleaved layout across lanes: lane l owns experts (l*4 .. l*4+3) and (128 + l*4 .. 128 + l*4+3).
    // That makes EVERY split load a 100% coalesced 128B warp transaction (2x float4 per lane)!
    const int eLo = lane * 4;
    const int eHi = 128 + lane * 4;
    float sLo[4] = {}, sHi[4] = {};
    #pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
        const float *sp = rowBase + s * kExperts;
        const float4 v0 = *reinterpret_cast<const float4 *>(sp + eLo);
        const float4 v1 = *reinterpret_cast<const float4 *>(sp + eHi);
        sLo[0] += v0.x; sLo[1] += v0.y; sLo[2] += v0.z; sLo[3] += v0.w;
        sHi[0] += v1.x; sHi[1] += v1.y; sHi[2] += v1.z; sHi[3] += v1.w;
    }

    const float4 bLo = bias ? __ldg(reinterpret_cast<const float4 *>(bias + eLo)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 bHi = bias ? __ldg(reinterpret_cast<const float4 *>(bias + eHi)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float bArr[8] = {bLo.x, bLo.y, bLo.z, bLo.w, bHi.x, bHi.y, bHi.z, bHi.w};
    const float sums[8] = {sLo[0], sLo[1], sLo[2], sLo[3], sHi[0], sHi[1], sHi[2], sHi[3]};
    const int   eIds[8] = {eLo, eLo + 1, eLo + 2, eLo + 3, eHi, eHi + 1, eHi + 2, eHi + 3};

    float probs[8], keys[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = 1.0f / (1.0f + expf(-sums[i]));
        probs[i] = isfinite(p) ? p : 0.f;
        const float k = probs[i] + bArr[i];
        keys[i] = isfinite(k) ? k : -FLT_MAX;
    }

    // Lane k (for k < 8) captures the k-th winner directly in scalar registers (0 stack spills!).
    int myId = 0;
    float myProb = 0.f;
    float totalProb = 0.f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bestV = -FLT_MAX;
        int bestI = kExperts;
        float bestP = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (keys[i] > bestV || (keys[i] == bestV && eIds[i] < bestI)) {
                bestV = keys[i];
                bestI = eIds[i];
                bestP = probs[i];
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bestV, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bestI, d);
            const float op = __shfl_xor_sync(0xffffffffu, bestP, d);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov; bestI = oi; bestP = op;
            }
        }
        if (lane == k) {
            myId = bestI;
            myProb = bestP;
        }
        totalProb += bestP;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (eIds[i] == bestI) keys[i] = -FLT_MAX;
        }
    }

    if (lane < kTopK) {
        const float denom = (normalize && totalProb > 1.e-20f) ? totalProb : 1.f;
        indices[warpGlobal * kTopK + lane] = myId;
        scores[warpGlobal * kTopK + lane] = myProb / denom * scale;
    }
}

struct RouterDeviceState {
    bool cooperative = false;
    int smCount = 0;
    bool ready = false;
};

inline RouterDeviceState *GetDeviceState(int dev) {
    static std::mutex mu;
    static std::unordered_map<int, RouterDeviceState> table;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = table.find(dev);
        if (it != table.end()) return it->second.ready ? &it->second : nullptr;
    }
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;
    std::lock_guard<std::mutex> lock(mu);
    auto &st = table[dev];
    if (st.ready) return &st;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
        return nullptr;
    if (cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<32>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<48>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<48>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<64>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<72>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<72>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<80>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<80>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3Kernel<96>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<96>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<8, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<8>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<16, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<16>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<32, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<32>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<48>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<48>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<64>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<72>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<72>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<80>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<80>()) != cudaSuccess ||
        cudaFuncSetAttribute(RouterWgmmaSplit3FusedKernel<96>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes<96>()) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    int cooperative = 0;
    st.cooperative = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && cooperative;
    st.smCount = sms;
    st.ready = true;
    return &st;
}

template <int BN, int Splits = kSplitK>
inline bool LaunchFused(const BF16 *input, const float *weight, const float *bias,
                        float *partials, int *indices, float *scores, int rows, bool normalize, float scale) {
    void *args[] = {&input, &weight, &bias, &partials, &indices, &scores, &rows, &normalize, &scale};
    auto status = cudaLaunchCooperativeKernel((const void *)RouterWgmmaSplit3FusedKernel<BN, Splits>,
        dim3(4, 1, Splits), 128, args, SmemBytes<BN>(), cudaStreamPerThread);
    if (status == cudaErrorCooperativeLaunchTooLarge) {
        cudaGetLastError();
        return false;
    }
    fastllm_bf16_lt::CheckCuda(status);
    return true;
}

inline bool PrepareKernels() {
    return GetDeviceState(FastllmCudaGetDevice()) != nullptr;
}

} // namespace detail

inline bool Prepare() {
    if (FastllmCudaRuntimeArch() != 90) return false;
    return detail::PrepareKernels();
}

inline size_t PartialBytes(int rows) {
    const int splits = rows <= 32 ? 32 : kSplitK;
    return size_t(rows) * splits * kExperts * sizeof(float);
}

inline bool LaunchVerifyRouter(const BF16 *input, const float *weight, const float *bias,
                               float *partialScratch, int *indices, float *scores,
                               int rows, bool normalize, float scale) {
    if (rows < 1 || !input || !weight || !indices || !scores ||
        FastllmCudaRuntimeArch() != 90) return false;
    if (!partialScratch) {
        partialScratch = static_cast<float *>(fastllm_bf16_lt::BorrowWorkspace(PartialBytes(rows)));
        if (!partialScratch) return false;
    }
    if ((uintptr_t(input) & 15) != 0 || (uintptr_t(weight) & 15) != 0 || (uintptr_t(partialScratch) & 15) != 0)
        return false;
    auto *st = detail::GetDeviceState(FastllmCudaGetDevice());
    if (!st) return false;

    if (rows <= 96 && st->cooperative && st->smCount >= 4 * kSplitK) {
        bool launched;
        if (rows <= 8) launched = detail::LaunchFused<8, 32>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 16) launched = detail::LaunchFused<16, 32>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 32) launched = detail::LaunchFused<32, 32>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 48) launched = detail::LaunchFused<48>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 64) launched = detail::LaunchFused<64>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 72) launched = detail::LaunchFused<72>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else if (rows <= 80) launched = detail::LaunchFused<80>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        else launched = detail::LaunchFused<96>(input, weight, bias, partialScratch, indices, scores, rows, normalize, scale);
        if (launched) return true;
    }

    if (rows <= 32) {
        detail::RouterWgmmaSplit3Kernel<32><<<dim3(4, 1, kSplitK), 128, detail::SmemBytes<32>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    } else if (rows <= 48) {
        detail::RouterWgmmaSplit3Kernel<48><<<dim3(4, 1, kSplitK), 128, detail::SmemBytes<48>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    } else if (rows <= 64) {
        detail::RouterWgmmaSplit3Kernel<64><<<dim3(4, 1, kSplitK), 128, detail::SmemBytes<64>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    } else if (rows <= 72) {
        detail::RouterWgmmaSplit3Kernel<72><<<dim3(4, 1, kSplitK), 128, detail::SmemBytes<72>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    } else if (rows <= 80) {
        detail::RouterWgmmaSplit3Kernel<80><<<dim3(4, 1, kSplitK), 128, detail::SmemBytes<80>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    } else {
        detail::RouterWgmmaSplit3Kernel<96><<<dim3(4, (rows + 95) / 96, kSplitK), 128, detail::SmemBytes<96>(), cudaStreamPerThread>>>(
            input, weight, partialScratch, rows);
    }
    detail::ReduceSigmoidTopK8WarpKernel<<<(rows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
        partialScratch, bias, indices, scores, rows, normalize, scale);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace naive_router_sm90
