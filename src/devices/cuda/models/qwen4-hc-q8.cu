#ifndef USE_ROCM
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-launch.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#define GGML_COMMON_DECL_CUDA
#include "../fastllm-gguf-dequant.cuh"
#include "../low_latency/data_layout.h"
#ifdef FASTLLM_ENABLE_CUTLASS_FP8
#include <cuda_fp8.h>
#include "devices/cuda/fastllm-cuda.cuh"
#endif
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
#include "devices/cuda/qwen4-hc-prefill-sm120.h"
#endif
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

extern const void *FastllmCudaLookupDualFp16Weight(int dev, const void *fp8Src, int k, int m);

// Q8_0 HC projections. Keeps exact target int8 codes and FP16 scales unchanged.
// On SM80+, TryPackedHyperRead uses bit-identical tiled planar Q8_0 layouts with
// FP16 Tensor Core MMA (exact lossless int8 -> fp16 unpack) and PDL overlap across
// rows 1..32, while retaining the generic SIMT HcQ8Project/HcQ8Mix fallback.
namespace {
__device__ __forceinline__ float HcQ8Dot8(const float *x, const block_q8_0 &w, int octet) {
    const float4 a = reinterpret_cast<const float4 *>(x)[2 * octet];
    const float4 b = reinterpret_cast<const float4 *>(x)[2 * octet + 1];
    const char2 *q = reinterpret_cast<const char2 *>(w.qs + octet * 8);
    const char2 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    float dot = a.x * q0.x;
    dot = fmaf(a.y, q0.y, dot); dot = fmaf(a.z, q1.x, dot); dot = fmaf(a.w, q1.y, dot);
    dot = fmaf(b.x, q2.x, dot); dot = fmaf(b.y, q2.y, dot);
    dot = fmaf(b.z, q3.x, dot); dot = fmaf(b.w, q3.y, dot);
    return dot * __half2float(w.d);
}

__device__ __forceinline__ float HcWarpSum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}

__device__ __forceinline__ float HcWarpSumXor(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float4 HcI8x4ToFloat4(uint32_t q) {
    const uint32_t u = q ^ 0x80808080u;
    return make_float4(
        __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - 8388736.0f,
        __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - 8388736.0f,
        __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - 8388736.0f,
        __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - 8388736.0f);
}

__device__ __forceinline__ uint32_t HcI8x2ToHalf2Lo(uint32_t q) {
    const uint32_t v = __byte_perm(q ^ 0x80808080u, 0x64646464u, 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&v),
                              __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ float4 HcLoadBlockVec4(const void *ptr, int blockType, size_t vecIdx) {
    if (blockType == static_cast<int>(fastllm::DataType::FLOAT32)) {
        return reinterpret_cast<const float4 *>(ptr)[vecIdx];
    } else if (blockType == static_cast<int>(fastllm::DataType::FLOAT16)) {
        const ushort4 raw = reinterpret_cast<const ushort4 *>(ptr)[vecIdx];
        return make_float4(
            __half2float(__ushort_as_half(raw.x)),
            __half2float(__ushort_as_half(raw.y)),
            __half2float(__ushort_as_half(raw.z)),
            __half2float(__ushort_as_half(raw.w)));
    } else {
        const ushort4 raw = reinterpret_cast<const ushort4 *>(ptr)[vecIdx];
        return make_float4(
            __bfloat162float(__ushort_as_bfloat16(raw.x)),
            __bfloat162float(__ushort_as_bfloat16(raw.y)),
            __bfloat162float(__ushort_as_bfloat16(raw.z)),
            __bfloat162float(__ushort_as_bfloat16(raw.w)));
    }
}

#if !defined(CUDA_NO_TENSOR_CORE)
__device__ __forceinline__ void HcMmaM16N8K16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void HcCpAsync16(void *sm, const void *g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(sm));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(g));
#else
    *reinterpret_cast<uint4 *>(sm) = *reinterpret_cast<const uint4 *>(g);
#endif
}

__device__ __forceinline__ void HcCpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void HcCpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Bit-exact layout repacking kernels (preserve every int8 code and FP16 scale bit).
__global__ void HcRepackDown16x32Kernel(const block_q8_0 *src, int8_t *dstQ, half *dstD, int M, int K) {
    const int nBlks = K >> 5;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(M) * nBlks) return;
    const int r = static_cast<int>(idx / nBlks);
    const int blk = static_cast<int>(idx - size_t(r) * nBlks);
    const int rt = r >> 4, rr = r & 15;
    const size_t tileIdx = size_t(rt) * nBlks + blk;
    dstD[tileIdx * 16 + rr] = src[idx].d;
    int8_t *q = dstQ + (tileIdx * 16 + rr) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = src[idx].qs[i];
}

__global__ void HcRepackUp8x2Kernel(const block_q8_0 *src, int8_t *dstQ, half *dstD, int W, int R) {
    const int nBlks = R >> 5;
    const size_t total = size_t(4) * W * nBlks;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int feat = static_cast<int>(idx / nBlks);
    const int blk = static_cast<int>(idx - size_t(feat) * nBlks);
    const int h = feat / W, col = feat - h * W;
    const int cTile8 = col >> 3, cSub = col & 7;
    const int pairP = h >> 1, hSub = h & 1;
    const int rr = hSub * 8 + cSub;
    const size_t tileIdx = (size_t(cTile8) * 2 + pairP) * nBlks + blk;
    dstD[tileIdx * 16 + rr] = src[idx].d;
    int8_t *q = dstQ + (tileIdx * 16 + rr) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = src[idx].qs[i];
}

__global__ void HcRepackPlanarKernel(const block_q8_0 *src, int8_t *dstQ, half *dstD, size_t nBlocks) {
    const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nBlocks) return;
    dstD[b] = src[b].d;
    int8_t *q = dstQ + b * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = src[b].qs[i];
}

// Kernel 1 (256 or 272 CTAs x 128T): Fused Combine + quarter-stream RMS + Down/Inject TC.
// Specialized for Qwen4-35B-A3B geometry (groups=4, width=2048, channels=8192, rank=256).
template <int NTiles>
__global__ void __launch_bounds__(128, NTiles <= 2 ? 4 : 2) HcTcDownKernel(
        const float * __restrict__ input,
        const void * __restrict__ blkOut,
        int blkType,
        const float * __restrict__ oldInj,
        const float * __restrict__ nw,
        const int8_t * __restrict__ downQ, const half * __restrict__ downD,
        const int8_t * __restrict__ injQ,  const half * __restrict__ injD,
        float * __restrict__ res,
        float * __restrict__ cnp,
        float * __restrict__ cns,
        int rows, float eps) {
    constexpr int TileR = NTiles * 8;
    constexpr int W = 2048, G = 4, CH = 8192, R = 256, TOT_OUT = 260, QS = 16, CN_W = 512;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int item = blockIdx.x;
    const int row0 = blockIdx.y * TileR;
    const int curR = (rows - row0 < TileR) ? (rows - row0) : TileR;
    const int rg = item >> 4, qs = item & 15;
    const int streamG = qs >> 2, qOff = (qs & 3) * CN_W;
    const bool isFirstRg = (rg == 0), isGate = (rg == 16);

    extern __shared__ char smemRaw[];
    uint8_t *wBuf = reinterpret_cast<uint8_t *>(smemRaw);
    half2 *Xh = reinterpret_cast<half2 *>(smemRaw + 4096);
    float *tcRed = reinterpret_cast<float *>(smemRaw + 4096 + curR * CN_W * 2);
    float *hsNorm = tcRed + 4 * 16 * TileR;
    float *partSq = hsNorm + TileR;

    uint8_t *mySm0 = wBuf + warp * 1024;
    uint8_t *mySm1 = mySm0 + 512;
    const size_t baseTile = size_t(rg) * 256 + qs * 16 + warp * 4;
    const int mRow0 = lane >> 2, mRow1 = mRow0 + 8;
    float sc0Arr[4], sc1Arr[4];
    if (!isGate) {
        HcCpAsync16(mySm0 + lane * 16, downQ + baseTile * 512 + lane * 16);
        HcCpCommit();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if (lane < 12) {
            const int bOff = 1 + (lane >> 2);
            const int cOff = (lane & 3) * 128;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(downQ + (baseTile + bOff) * 512 + cOff));
        }
#endif
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            sc0Arr[b] = __half2float(__ldg(&downD[(baseTile + b) * 16 + mRow0]));
            sc1Arr[b] = __half2float(__ldg(&downD[(baseTile + b) * 16 + mRow1]));
        }
    }
    const float4 gW = __ldg(reinterpret_cast<const float4 *>(nw + qs * CN_W) + tid);
    fastllm::cuda_launch::DependencyStart();
    if constexpr (NTiles <= 2) {
        float4 vals[TileR];
        for (int t = 0; t < curR; ++t) {
            const int gr = row0 + t;
            float4 v = reinterpret_cast<const float4 *>(input + size_t(gr) * CH + qs * CN_W)[tid];
            if (blkOut) {
                const float injS = oldInj[size_t(gr) * G + streamG];
                const float4 b = HcLoadBlockVec4(blkOut, blkType, (size_t(gr) * W + qOff) / 4 + tid);
                v.x = fmaf(b.x, injS, v.x); v.y = fmaf(b.y, injS, v.y);
                v.z = fmaf(b.z, injS, v.z); v.w = fmaf(b.w, injS, v.w);
                if (isFirstRg && res) reinterpret_cast<float4 *>(res + size_t(gr) * CH + qs * CN_W)[tid] = v;
            }
            vals[t] = v;
            float sq = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            sq = HcWarpSumXor(sq);
            if (lane == 0) partSq[t * 4 + warp] = sq;
        }
        __syncthreads();
        if (tid < curR) {
            float totSq = partSq[tid * 4 + 0] + partSq[tid * 4 + 1] + partSq[tid * 4 + 2] + partSq[tid * 4 + 3];
            if (isFirstRg) cns[(row0 + tid) * QS + qs] = totSq;
            hsNorm[tid] = sqrtf(totSq * (1.f / float(CN_W)) + eps);
        }
        __syncthreads();
        for (int t = 0; t < curR; ++t) {
            const float invRms = 1.f / hsNorm[t];
            const float4 v = vals[t];
            Xh[t * 256 + tid * 2]     = __floats2half2_rn(v.x * invRms * gW.x, v.y * invRms * gW.y);
            Xh[t * 256 + tid * 2 + 1] = __floats2half2_rn(v.z * invRms * gW.z, v.w * invRms * gW.w);
        }
        __syncthreads();
    } else {
        for (int t0 = 0; t0 < curR; t0 += 4) {
            const int chunk = (curR - t0 < 4) ? (curR - t0) : 4;
            float4 vals[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < chunk) {
                    const int t = t0 + c;
                    const int gr = row0 + t;
                    float4 v = reinterpret_cast<const float4 *>(input + size_t(gr) * CH + qs * CN_W)[tid];
                    if (blkOut) {
                        const float injS = oldInj[size_t(gr) * G + streamG];
                        const float4 b = HcLoadBlockVec4(blkOut, blkType, (size_t(gr) * W + qOff) / 4 + tid);
                        v.x = fmaf(b.x, injS, v.x); v.y = fmaf(b.y, injS, v.y);
                        v.z = fmaf(b.z, injS, v.z); v.w = fmaf(b.w, injS, v.w);
                        if (isFirstRg && res) reinterpret_cast<float4 *>(res + size_t(gr) * CH + qs * CN_W)[tid] = v;
                    }
                    vals[c] = v;
                    float sq = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
                    sq = HcWarpSumXor(sq);
                    if (lane == 0) partSq[c * 4 + warp] = sq;
                }
            }
            __syncthreads();
            if (tid < chunk) {
                const int t = t0 + tid;
                float totSq = partSq[tid * 4 + 0] + partSq[tid * 4 + 1] + partSq[tid * 4 + 2] + partSq[tid * 4 + 3];
                if (isFirstRg) cns[(row0 + t) * QS + qs] = totSq;
                hsNorm[t] = sqrtf(totSq * (1.f / float(CN_W)) + eps);
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < chunk) {
                    const int t = t0 + c;
                    const float invRms = 1.f / hsNorm[t];
                    const float4 v = vals[c];
                    Xh[t * 256 + tid * 2]     = __floats2half2_rn(v.x * invRms * gW.x, v.y * invRms * gW.y);
                    Xh[t * 256 + tid * 2 + 1] = __floats2half2_rn(v.z * invRms * gW.z, v.w * invRms * gW.w);
                }
            }
        }
        __syncthreads();
    }

    if (!isGate) {
        const int kSub = (lane & 3) * 2, tok = lane >> 2;
        float acc[NTiles][4];
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const size_t curTile = baseTile + b;
            if (b + 1 < 4) {
                uint8_t *nxtSm = (b & 1) ? mySm0 : mySm1;
                HcCpAsync16(nxtSm + lane * 16, downQ + (curTile + 1) * 512 + lane * 16);
                HcCpCommit();
                HcCpWait<1>();
            } else {
                HcCpWait<0>();
            }
            __syncwarp();
            const uint8_t *curSm = (b & 1) ? mySm1 : mySm0;
            const float sc0 = sc0Arr[b];
            const float sc1 = sc1Arr[b];
            uint32_t a0[4], a1[4];
            {
                const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub);
                const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub);
                const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub + 8);
                const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub + 8);
                a0[0] = HcI8x2ToHalf2Lo(q00); a0[1] = HcI8x2ToHalf2Lo(q10);
                a0[2] = HcI8x2ToHalf2Lo(q01); a0[3] = HcI8x2ToHalf2Lo(q11);
            }
            {
                const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub);
                const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub);
                const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub + 8);
                const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub + 8);
                a1[0] = HcI8x2ToHalf2Lo(q00); a1[1] = HcI8x2ToHalf2Lo(q10);
                a1[2] = HcI8x2ToHalf2Lo(q01); a1[3] = HcI8x2ToHalf2Lo(q11);
            }
            const int k0 = (warp * 4 + b) * 32;
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tIdx = nt * 8 + tok;
                float blkAcc[4] = {0.f, 0.f, 0.f, 0.f};
                uint32_t b0[2] = {0u, 0u}, b1[2] = {0u, 0u};
                if (tIdx < curR) {
                    b0[0] = *reinterpret_cast<const uint32_t *>(Xh + tIdx * 256 + ((k0 + kSub) >> 1));
                    b0[1] = *reinterpret_cast<const uint32_t *>(Xh + tIdx * 256 + ((k0 + kSub + 8) >> 1));
                    b1[0] = *reinterpret_cast<const uint32_t *>(Xh + tIdx * 256 + ((k0 + 16 + kSub) >> 1));
                    b1[1] = *reinterpret_cast<const uint32_t *>(Xh + tIdx * 256 + ((k0 + 16 + kSub + 8) >> 1));
                }
                HcMmaM16N8K16(blkAcc, a0, b0);
                HcMmaM16N8K16(blkAcc, a1, b1);
                acc[nt][0] = fmaf(blkAcc[0], sc0, acc[nt][0]);
                acc[nt][1] = fmaf(blkAcc[1], sc0, acc[nt][1]);
                acc[nt][2] = fmaf(blkAcc[2], sc1, acc[nt][2]);
                acc[nt][3] = fmaf(blkAcc[3], sc1, acc[nt][3]);
            }
        }
        const int cRow0 = lane >> 2, cCol0 = (lane & 3) * 2;
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int tc = nt * 8 + cCol0;
            tcRed[(warp * 16 + cRow0) * TileR + tc]          = acc[nt][0];
            tcRed[(warp * 16 + cRow0) * TileR + tc + 1]      = acc[nt][1];
            tcRed[(warp * 16 + cRow0 + 8) * TileR + tc]      = acc[nt][2];
            tcRed[(warp * 16 + cRow0 + 8) * TileR + tc + 1]  = acc[nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < 16 * curR; idx += 128) {
            const int rr = idx / curR, t = idx - rr * curR;
            float s = tcRed[(0 * 16 + rr) * TileR + t] + tcRed[(1 * 16 + rr) * TileR + t]
                    + tcRed[(2 * 16 + rr) * TileR + t] + tcRed[(3 * 16 + rr) * TileR + t];
            cnp[(size_t(row0 + t) * QS + qs) * TOT_OUT + rg * 16 + rr] = s * hsNorm[t];
        }
    } else if (injQ) {
        float acc[TileR];
#pragma unroll
        for (int t = 0; t < TileR; ++t) acc[t] = 0.f;
        const int8_t *qRow = injQ + size_t(warp) * CH + qs * CN_W;
        const half   *dRow = injD + size_t(warp) * (CH / 32) + qs * (CN_W / 32);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int j = lane + 32 * q;
            const uint2 wq = *reinterpret_cast<const uint2 *>(qRow + j * 8);
            const float sc = __half2float(dRow[j >> 2]);
            const float4 w0 = HcI8x4ToFloat4(wq.x), w1 = HcI8x4ToFloat4(wq.y);
            for (int t = 0; t < curR; ++t) {
                const half2 *hp = Xh + t * 256 + j * 4;
                float2 h0 = __half22float2(hp[0]), h1 = __half22float2(hp[1]);
                float2 h2 = __half22float2(hp[2]), h3 = __half22float2(hp[3]);
                float d = w0.x*h0.x + w0.y*h0.y + w0.z*h1.x + w0.w*h1.y
                        + w1.x*h2.x + w1.y*h2.y + w1.z*h3.x + w1.w*h3.y;
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
        for (int t = 0; t < curR; ++t) {
            float v = HcWarpSumXor(acc[t]);
            if (lane == 0) cnp[(size_t(row0 + t) * QS + qs) * TOT_OUT + R + warp] = v * hsNorm[t];
        }
    }
    }

// Kernel 2 (rows CTAs x 256T): Reduce cnp -> scaled lo_h + loScale + rs + injOut.
__global__ void HcTcActLoKernel(
        const float * __restrict__ cnp,
        const float * __restrict__ cns,
        half * __restrict__ lo_h,
        float * __restrict__ loScaleOut,
        float * __restrict__ rsOut,
        float * __restrict__ injOut,
        int width, float eps) {
    fastllm::cuda_launch::DependencyStart();
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int QS = 16, TOT_OUT = 260, R = 256, G = 4;
    __shared__ float rs_s[4];
    __shared__ float max_s[8];
    if (tid < 4) {
        float s = cns[t * QS + 4*tid] + cns[t * QS + 4*tid+1] + cns[t * QS + 4*tid+2] + cns[t * QS + 4*tid+3];
        float rsv = rsqrtf(s / float(width) + eps);
        rs_s[tid] = rsv;
        rsOut[t * G + tid] = rsv;
    }
    __syncthreads();
    float v = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float s = cnp[(size_t(t)*QS + 4*g+0)*TOT_OUT + tid] + cnp[(size_t(t)*QS + 4*g+1)*TOT_OUT + tid]
                + cnp[(size_t(t)*QS + 4*g+2)*TOT_OUT + tid] + cnp[(size_t(t)*QS + 4*g+3)*TOT_OUT + tid];
        v = fmaf(rs_s[g], s, v);
    }
    float z = v * 0.25f;
    float l = z / (1.f + expf(-z));
    // Per-row max scaling prevents FP16 underflow/overflow on lo_h.
    float amax = fabsf(l);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    if (lane == 0) max_s[warp] = amax;
    __syncthreads();
    float gmax = max_s[lane & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, d));
    const float sc = (gmax > 0.f) ? (gmax * (1.f / 16.f)) : 1.f;
    const float invSc = 1.f / sc;
    if (tid == 0) loScaleOut[t] = sc;
    lo_h[size_t(t) * R + tid] = __float2half_rn(l * invSc);

    if (tid < 4 && injOut) {
        float vi = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float s = cnp[(size_t(t)*QS + 4*g+0)*TOT_OUT + R + tid] + cnp[(size_t(t)*QS + 4*g+1)*TOT_OUT + R + tid]
                    + cnp[(size_t(t)*QS + 4*g+2)*TOT_OUT + R + tid] + cnp[(size_t(t)*QS + 4*g+3)*TOT_OUT + R + tid];
            vi = fmaf(rs_s[g], s, vi);
        }
        injOut[size_t(t) * G + tid] = 2.f / (1.f + expf(-(vi * 0.25f)));
    }
    }

// Kernel 3 (256 CTAs x 128T): Up TC + Sigmoid + Grouped Mix (optionally inlining ActLo for rows <= 4).
template <int NTiles, class Out, bool InlineAct>
__global__ void __launch_bounds__(128, NTiles <= 2 ? 4 : 2) HcTcUp256Kernel(
        const float * __restrict__ res,
        const float * __restrict__ nw,
        const float * __restrict__ rsIn,
        const half * __restrict__ loIn,
        const float * __restrict__ loScaleIn,
        const float * __restrict__ cnp,
        const float * __restrict__ cns,
        float * __restrict__ injOut,
        const int8_t * __restrict__ upQ, const half * __restrict__ upD,
        Out * __restrict__ mixed,
        int rows, float eps) {
    constexpr int TileR = NTiles * 8;
    constexpr int W = 2048, G = 4, CH = 8192, R = 256, TOT_OUT = 260, QS = 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cTile8 = blockIdx.x;
    const int row0 = blockIdx.y * TileR;
    const int curR = (rows - row0 < TileR) ? (rows - row0) : TileR;
    const int pairP = warp >> 1;
    const int kHalf = warp & 1;
    const size_t baseTile = (size_t(cTile8) * 2 + pairP) * 8 + kHalf * 4;

    extern __shared__ char smemRaw[];
    uint8_t *wBuf = reinterpret_cast<uint8_t *>(smemRaw);
    half2 *lo_h = reinterpret_cast<half2 *>(smemRaw + 4096);
    float *red = reinterpret_cast<float *>(smemRaw + 4096 + curR * 132 * 4);
    float *rs_s = red + 4 * 16 * TileR;     // [TileR * 4] (used when InlineAct)
    float *loSc_s = rs_s + TileR * 4;       // [TileR] (used when InlineAct)
    uint8_t *mySm0 = wBuf + warp * 1024;
    uint8_t *mySm1 = mySm0 + 512;

    const int mRow0 = lane >> 2, mRow1 = mRow0 + 8;
    const int epiH = lane >> 3, epiC = lane & 7;
    HcCpAsync16(mySm0 + lane * 16, upQ + baseTile * 512 + lane * 16);
    HcCpCommit();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if (lane < 12) {
        const int bOff = 1 + (lane >> 2);
        const int cOff = (lane & 3) * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(upQ + (baseTile + bOff) * 512 + cOff));
    }
#endif
    float sc0Arr[4], sc1Arr[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        sc0Arr[b] = __half2float(__ldg(&upD[(baseTile + b) * 16 + mRow0]));
        sc1Arr[b] = __half2float(__ldg(&upD[(baseTile + b) * 16 + mRow1]));
    }
    const float nwEpi = __ldg(&nw[epiH * W + cTile8 * 8 + epiC]);
    fastllm::cuda_launch::DependencyStart();

    if constexpr (InlineAct) {
        if (tid < curR * G) {
            const int t = tid >> 2, g = tid & 3;
            const int gr = row0 + t;
            float s = cns[gr * QS + 4*g] + cns[gr * QS + 4*g+1] + cns[gr * QS + 4*g+2] + cns[gr * QS + 4*g+3];
            rs_s[tid] = rsqrtf(s / float(W) + eps);
        }
        __syncthreads();
        float l0Arr[2], l1Arr[2];
        for (int t = 0; t < curR; ++t) {
            const int gr = row0 + t;
            const float *cnpRow = cnp + size_t(gr) * QS * TOT_OUT + tid * 2;
            float v0 = 0.f, v1 = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float rs = rs_s[t * G + g];
                const float2 p0 = *reinterpret_cast<const float2 *>(cnpRow + (4*g + 0) * TOT_OUT);
                const float2 p1 = *reinterpret_cast<const float2 *>(cnpRow + (4*g + 1) * TOT_OUT);
                const float2 p2 = *reinterpret_cast<const float2 *>(cnpRow + (4*g + 2) * TOT_OUT);
                const float2 p3 = *reinterpret_cast<const float2 *>(cnpRow + (4*g + 3) * TOT_OUT);
                v0 = fmaf(rs, (p0.x + p1.x) + (p2.x + p3.x), v0);
                v1 = fmaf(rs, (p0.y + p1.y) + (p2.y + p3.y), v1);
            }
            const float z0 = v0 * 0.25f, z1 = v1 * 0.25f;
            const float l0 = z0 / (1.f + expf(-z0)), l1 = z1 / (1.f + expf(-z1));
            l0Arr[t] = l0; l1Arr[t] = l1;
            float amax = fmaxf(fabsf(l0), fabsf(l1));
#pragma unroll
            for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            if (lane == 0) red[t * 4 + warp] = amax;
        }
        __syncthreads();
        for (int t = 0; t < curR; ++t) {
            float gmax = red[t * 4 + (lane & 3)];
#pragma unroll
            for (int d = 2; d; d >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, d));
            const float sc = (gmax > 0.f) ? (gmax * (1.f / 16.f)) : 1.f;
            const float invSc = 1.f / sc;
            if (tid == 0) loSc_s[t] = sc;
            lo_h[t * 132 + tid] = __floats2half2_rn(l0Arr[t] * invSc, l1Arr[t] * invSc);
        }
        if (cTile8 == 0 && injOut && tid < curR * G) {
            const int t = tid >> 2, h = tid & 3;
            const int gr = row0 + t;
            float vi = 0.f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float s = cnp[(size_t(gr)*QS + 4*g+0)*TOT_OUT + R + h] + cnp[(size_t(gr)*QS + 4*g+1)*TOT_OUT + R + h]
                        + cnp[(size_t(gr)*QS + 4*g+2)*TOT_OUT + R + h] + cnp[(size_t(gr)*QS + 4*g+3)*TOT_OUT + R + h];
                vi = fmaf(rs_s[t * G + g], s, vi);
            }
            injOut[size_t(gr) * G + h] = 2.f / (1.f + expf(-(vi * 0.25f)));
        }
        __syncthreads();
    } else {
        for (int t = 0; t < curR; ++t) {
            lo_h[t * 132 + tid] = reinterpret_cast<const half2 *>(loIn + size_t(row0 + t) * R)[tid];
        }
        __syncthreads();
    }

    const int kSub = (lane & 3) * 2, tok = lane >> 2;
    float acc[NTiles][4];
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const size_t curTile = baseTile + b;
        if (b + 1 < 4) {
            uint8_t *nxtSm = (b & 1) ? mySm0 : mySm1;
            HcCpAsync16(nxtSm + lane * 16, upQ + (curTile + 1) * 512 + lane * 16);
            HcCpCommit();
            HcCpWait<1>();
        } else {
            HcCpWait<0>();
        }
        __syncwarp();
        const uint8_t *curSm = (b & 1) ? mySm1 : mySm0;
        const float sc0 = sc0Arr[b];
        const float sc1 = sc1Arr[b];
        uint32_t a0[4], a1[4];
        {
            const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub);
            const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub);
            const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub + 8);
            const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub + 8);
            a0[0] = HcI8x2ToHalf2Lo(q00); a0[1] = HcI8x2ToHalf2Lo(q10);
            a0[2] = HcI8x2ToHalf2Lo(q01); a0[3] = HcI8x2ToHalf2Lo(q11);
        }
        {
            const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub);
            const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub);
            const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub + 8);
            const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub + 8);
            a1[0] = HcI8x2ToHalf2Lo(q00); a1[1] = HcI8x2ToHalf2Lo(q10);
            a1[2] = HcI8x2ToHalf2Lo(q01); a1[3] = HcI8x2ToHalf2Lo(q11);
        }
        const int k0 = (kHalf * 4 + b) * 32;
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int tIdx = nt * 8 + tok;
            float blkAcc[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t b0[2] = {0u, 0u}, b1[2] = {0u, 0u};
            if (tIdx < curR) {
                b0[0] = *reinterpret_cast<const uint32_t *>(lo_h + tIdx * 132 + ((k0 + kSub) >> 1));
                b0[1] = *reinterpret_cast<const uint32_t *>(lo_h + tIdx * 132 + ((k0 + kSub + 8) >> 1));
                b1[0] = *reinterpret_cast<const uint32_t *>(lo_h + tIdx * 132 + ((k0 + 16 + kSub) >> 1));
                b1[1] = *reinterpret_cast<const uint32_t *>(lo_h + tIdx * 132 + ((k0 + 16 + kSub + 8) >> 1));
            }
            HcMmaM16N8K16(blkAcc, a0, b0);
            HcMmaM16N8K16(blkAcc, a1, b1);
            acc[nt][0] = fmaf(blkAcc[0], sc0, acc[nt][0]);
            acc[nt][1] = fmaf(blkAcc[1], sc0, acc[nt][1]);
            acc[nt][2] = fmaf(blkAcc[2], sc1, acc[nt][2]);
            acc[nt][3] = fmaf(blkAcc[3], sc1, acc[nt][3]);
        }
    }
    const int cRow0 = lane >> 2, cCol0 = (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int tc = nt * 8 + cCol0;
        red[(warp * 16 + cRow0) * TileR + tc]          = acc[nt][0];
        red[(warp * 16 + cRow0) * TileR + tc + 1]      = acc[nt][1];
        red[(warp * 16 + cRow0 + 8) * TileR + tc]      = acc[nt][2];
        red[(warp * 16 + cRow0 + 8) * TileR + tc + 1]  = acc[nt][3];
    }
    __syncthreads();
    const int cBase = cTile8 * 8;
    const int col = cBase + epiC;
    const int epiP = epiH >> 1, epiHs = epiH & 1;
    const int epiRr = epiHs * 8 + epiC;
    for (int t = warp; t < curR; t += 4) {
        const int gr = row0 + t;
        const float lSc = InlineAct ? loSc_s[t] : loScaleIn[gr];
        const float dot = (red[((epiP * 2 + 0) * 16 + epiRr) * TileR + t]
                         + red[((epiP * 2 + 1) * 16 + epiRr) * TileR + t]) * lSc;
        const float rsVal = InlineAct ? rs_s[t * G + epiH] : rsIn[size_t(gr) * G + epiH];
        const float xv = res[size_t(gr) * CH + epiH * W + col] * rsVal * nwEpi;
        float m = xv * (1.f / (1.f + expf(-dot)));
        m += __shfl_down_sync(0xffffffffu, m, 16);
        m += __shfl_down_sync(0xffffffffu, m, 8);
        if (epiH == 0) {
            const float outVal = m * 0.25f;
            if constexpr (std::is_same_v<Out, half>) mixed[size_t(gr) * W + col] = __float2half_rz(outVal);
            else mixed[size_t(gr) * W + col] = outVal;
        }
    }
}


// ============================================================================
// SM120 1-Wave Q8_0 HC Pipeline (rows >= 1, no 32-row cap, zero register spill)
// 1. HcQ8CombineNormFastKernel: 1 CTA per (row, stream), computes res, rs, Xh (L2-hot FP16).
// 2. HcQ8DownTcFastKernel: 17x8 = 136 CTAs (1 wave on 170 SMs), reads Xh from L2, writes 8 splits.
// 3. HcQ8UpTcFastKernel: 128 CTAs (1 wave on 170 SMs, 16 cols/CTA), fuses ActLo inline from 8 splits.
// ============================================================================
__global__ void __launch_bounds__(256) HcQ8CombineNormFastKernel(
        const float * __restrict__ input,
        const void * __restrict__ blkOut,
        int blkType,
        const float * __restrict__ oldInj,
        const float * __restrict__ nw,
        float * __restrict__ res,
        float * __restrict__ rsOut,
        half * __restrict__ xhOut,
        int rows, float eps) {
    constexpr int W = 2048, G = 4, CH = 8192;
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    fastllm::cuda_launch::DependencyStart();

    const size_t base = size_t(r) * CH + size_t(g) * W;
    float4 v0 = reinterpret_cast<const float4 *>(input + base)[tid];
    float4 v1 = reinterpret_cast<const float4 *>(input + base)[tid + 256];
    if (blkOut) {
        const float inj = __ldg(&oldInj[size_t(r) * G + g]);
        const float4 b0 = HcLoadBlockVec4(blkOut, blkType, size_t(r) * (W / 4) + tid);
        const float4 b1 = HcLoadBlockVec4(blkOut, blkType, size_t(r) * (W / 4) + tid + 256);
        v0.x = fmaf(b0.x, inj, v0.x); v0.y = fmaf(b0.y, inj, v0.y);
        v0.z = fmaf(b0.z, inj, v0.z); v0.w = fmaf(b0.w, inj, v0.w);
        v1.x = fmaf(b1.x, inj, v1.x); v1.y = fmaf(b1.y, inj, v1.y);
        v1.z = fmaf(b1.z, inj, v1.z); v1.w = fmaf(b1.w, inj, v1.w);
        if (res) {
            reinterpret_cast<float4 *>(res + base)[tid] = v0;
            reinterpret_cast<float4 *>(res + base)[tid + 256] = v1;
        }
    }
    float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sq = HcWarpSumXor(sq);
    __shared__ float wSq[8];
    if (lane == 0) wSq[warp] = sq;
    __syncthreads();
    float tot = wSq[lane & 7];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
    const float rs = rsqrtf(tot * (1.f / float(W)) + eps);
    if (tid == 0) rsOut[size_t(r) * G + g] = rs;

    const float4 nw0 = __ldg(reinterpret_cast<const float4 *>(nw + g * W) + tid);
    const float4 nw1 = __ldg(reinterpret_cast<const float4 *>(nw + g * W) + tid + 256);
    const half2 h0 = __floats2half2_rn(v0.x * rs * nw0.x, v0.y * rs * nw0.y);
    const half2 h1 = __floats2half2_rn(v0.z * rs * nw0.z, v0.w * rs * nw0.w);
    const half2 h2 = __floats2half2_rn(v1.x * rs * nw1.x, v1.y * rs * nw1.y);
    const half2 h3 = __floats2half2_rn(v1.z * rs * nw1.z, v1.w * rs * nw1.w);
    reinterpret_cast<uint2 *>(xhOut + base)[tid] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
    reinterpret_cast<uint2 *>(xhOut + base)[tid + 256] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int NTiles, int SK>
__global__ void __launch_bounds__(128, 4) HcQ8DownTcFastKernel(
        const half * __restrict__ xh,
        const int8_t * __restrict__ downQ, const half * __restrict__ downD,
        const int8_t * __restrict__ injQ,  const half * __restrict__ injD,
        float * __restrict__ cnp,
        int rows) {
    constexpr int TileR = NTiles * 8;
    constexpr int CH = 8192, R = 256, G = 4, TOT_OUT = 260;
    constexpr int BLOCKS_PER_WARP = (256 / SK) / 4; // 8 for SK=8, 4 for SK=16
    constexpr int K_PER_SPLIT = CH / SK;            // 1024 for SK=8, 512 for SK=16
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rg = blockIdx.x;
    const int sp = blockIdx.y;
    const int row0 = blockIdx.z * TileR;
    if (row0 >= rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int curR = (rows - row0 < TileR) ? (rows - row0) : TileR;
    const bool isGate = (rg == 16);

    __shared__ __align__(16) uint8_t wBuf[4 * 1024];
    __shared__ float tcRed[4 * 16 * TileR];

    uint8_t *mySm0 = wBuf + warp * 1024;
    uint8_t *mySm1 = mySm0 + 512;
    const size_t baseTile = size_t(rg) * 256 + sp * (256 / SK) + warp * BLOCKS_PER_WARP;
    const int mRow0 = lane >> 2, mRow1 = mRow0 + 8;

    if (!isGate) {
        HcCpAsync16(mySm0 + lane * 16, downQ + baseTile * 512 + lane * 16);
        HcCpCommit();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if (lane < 12) {
            const int bOff = 1 + (lane >> 2);
            if (bOff < BLOCKS_PER_WARP) {
                const int cOff = (lane & 3) * 128;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(downQ + (baseTile + bOff) * 512 + cOff));
            }
        }
#endif
    }
    fastllm::cuda_launch::DependencyStart();

    float sc0Arr[BLOCKS_PER_WARP], sc1Arr[BLOCKS_PER_WARP];
    if (!isGate) {
#pragma unroll
        for (int b = 0; b < BLOCKS_PER_WARP; ++b) {
            sc0Arr[b] = __half2float(__ldg(&downD[(baseTile + b) * 16 + mRow0]));
            sc1Arr[b] = __half2float(__ldg(&downD[(baseTile + b) * 16 + mRow1]));
        }
    }
    if (!isGate) {
        const int kSub = (lane & 3) * 2, tok = lane >> 2;
        float acc[NTiles][4];
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

#pragma unroll
        for (int b = 0; b < BLOCKS_PER_WARP; ++b) {
            const size_t curTile = baseTile + b;
            if (b + 1 < BLOCKS_PER_WARP) {
                uint8_t *nxtSm = (b & 1) ? mySm0 : mySm1;
                HcCpAsync16(nxtSm + lane * 16, downQ + (curTile + 1) * 512 + lane * 16);
                HcCpCommit();
                HcCpWait<1>();
            } else {
                HcCpWait<0>();
            }
            __syncwarp();
            const uint8_t *curSm = (b & 1) ? mySm1 : mySm0;
            const float sc0 = sc0Arr[b];
            const float sc1 = sc1Arr[b];
            uint32_t a0[4], a1[4];
            {
                const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub);
                const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub);
                const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub + 8);
                const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub + 8);
                a0[0] = HcI8x2ToHalf2Lo(q00); a0[1] = HcI8x2ToHalf2Lo(q10);
                a0[2] = HcI8x2ToHalf2Lo(q01); a0[3] = HcI8x2ToHalf2Lo(q11);
            }
            {
                const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub);
                const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub);
                const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub + 8);
                const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub + 8);
                a1[0] = HcI8x2ToHalf2Lo(q00); a1[1] = HcI8x2ToHalf2Lo(q10);
                a1[2] = HcI8x2ToHalf2Lo(q01); a1[3] = HcI8x2ToHalf2Lo(q11);
            }
            const int k0 = sp * K_PER_SPLIT + (warp * BLOCKS_PER_WARP + b) * 32;
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tIdx = nt * 8 + tok;
                float blkAcc[4] = {0.f, 0.f, 0.f, 0.f};
                uint32_t b0[2] = {0u, 0u}, b1[2] = {0u, 0u};
                if (tIdx < curR) {
                    const uint32_t *xhRow = reinterpret_cast<const uint32_t *>(xh + size_t(row0 + tIdx) * CH + k0);
                    const int s0 = kSub >> 1;
                    b0[0] = __ldg(xhRow + s0);
                    b0[1] = __ldg(xhRow + s0 + 4);
                    b1[0] = __ldg(xhRow + s0 + 8);
                    b1[1] = __ldg(xhRow + s0 + 12);
                }
                HcMmaM16N8K16(blkAcc, a0, b0);
                HcMmaM16N8K16(blkAcc, a1, b1);
                acc[nt][0] = fmaf(blkAcc[0], sc0, acc[nt][0]);
                acc[nt][1] = fmaf(blkAcc[1], sc0, acc[nt][1]);
                acc[nt][2] = fmaf(blkAcc[2], sc1, acc[nt][2]);
                acc[nt][3] = fmaf(blkAcc[3], sc1, acc[nt][3]);
            }
        }
        const int cRow0 = lane >> 2, cCol0 = (lane & 3) * 2;
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int tc = nt * 8 + cCol0;
            tcRed[(warp * 16 + cRow0) * TileR + tc]          = acc[nt][0];
            tcRed[(warp * 16 + cRow0) * TileR + tc + 1]      = acc[nt][1];
            tcRed[(warp * 16 + cRow0 + 8) * TileR + tc]      = acc[nt][2];
            tcRed[(warp * 16 + cRow0 + 8) * TileR + tc + 1]  = acc[nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < 16 * curR; idx += 128) {
            const int rr = idx / curR, t = idx - rr * curR;
            float s = tcRed[(0 * 16 + rr) * TileR + t] + tcRed[(1 * 16 + rr) * TileR + t]
                    + tcRed[(2 * 16 + rr) * TileR + t] + tcRed[(3 * 16 + rr) * TileR + t];
            cnp[(size_t(row0 + t) * SK + sp) * TOT_OUT + rg * 16 + rr] = s;
        }
    } else if (injQ) {
        float acc[TileR];
#pragma unroll
        for (int t = 0; t < TileR; ++t) acc[t] = 0.f;
        constexpr int ITERS = K_PER_SPLIT / 256; // 4 for SK=8, 2 for SK=16
        const int8_t *qRow = injQ + size_t(warp) * CH + sp * K_PER_SPLIT;
        const half   *dRow = injD + size_t(warp) * (CH / 32) + sp * (K_PER_SPLIT / 32);
#pragma unroll
        for (int q = 0; q < ITERS; ++q) {
            const int j = lane + 32 * q;
            const uint2 wq = *reinterpret_cast<const uint2 *>(qRow + j * 8);
            const float sc = __half2float(__ldg(&dRow[j >> 2]));
            const float4 w0 = HcI8x4ToFloat4(wq.x), w1 = HcI8x4ToFloat4(wq.y);
            const int kOff = sp * K_PER_SPLIT + j * 8;
            for (int t = 0; t < curR; ++t) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(xh + size_t(row0 + t) * CH + kOff));
                const half2 *hp = reinterpret_cast<const half2 *>(&raw);
                float2 h0 = __half22float2(hp[0]), h1 = __half22float2(hp[1]);
                float2 h2 = __half22float2(hp[2]), h3 = __half22float2(hp[3]);
                float d = w0.x*h0.x + w0.y*h0.y + w0.z*h1.x + w0.w*h1.y
                        + w1.x*h2.x + w1.y*h2.y + w1.z*h3.x + w1.w*h3.y;
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
        for (int t = 0; t < curR; ++t) {
            float v = HcWarpSumXor(acc[t]);
            if (lane == 0) cnp[(size_t(row0 + t) * SK + sp) * TOT_OUT + R + warp] = v;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int SK>
__global__ void __launch_bounds__(256) HcQ8ActLoFastKernel(
        const float * __restrict__ cnp,
        half * __restrict__ lo_h,
        float * __restrict__ loScaleOut,
        float * __restrict__ injOut) {
    fastllm::cuda_launch::DependencyStart();
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int TOT_OUT = 260, R = 256, G = 4;
    __shared__ float max_s[8];

    const float *base = cnp + size_t(t) * SK * TOT_OUT + tid;
    float v = 0.f;
#pragma unroll
    for (int sp = 0; sp < SK; ++sp) v += base[sp * TOT_OUT];
    const float z = v * 0.25f;
    const float l = z / (1.f + expf(-z));
    float amax = fabsf(l);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    if (lane == 0) max_s[warp] = amax;
    __syncthreads();
    float gmax = max_s[lane & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, d));
    const float sc = (gmax > 0.f) ? (gmax * (1.f / 16.f)) : 1.f;
    lo_h[size_t(t) * R + tid] = __float2half_rn(l * (1.f / sc));
    if (tid == 0) loScaleOut[t] = sc;
    if (injOut && tid < G) {
        const float *ib = cnp + size_t(t) * SK * TOT_OUT + R + tid;
        float vi = 0.f;
#pragma unroll
        for (int sp = 0; sp < SK; ++sp) vi += ib[sp * TOT_OUT];
        injOut[size_t(t) * G + tid] = 1.f / (1.f + expf(-(vi * 0.25f)));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int NTiles, class Out>
__global__ void __launch_bounds__(128, 4) HcQ8UpTc256FastKernel(
        const float * __restrict__ res,
        const float * __restrict__ normW,
        const float * __restrict__ rsIn,
        const half * __restrict__ loHIn,
        const float * __restrict__ loScaleIn,
        const int8_t * __restrict__ upQ,
        const half * __restrict__ upD,
        Out * __restrict__ mixed,
        int rows) {
    constexpr int TileR = NTiles * 8;
    constexpr int W = 2048, G = 4, CH = 8192, R = 256;
    const int cTile8 = blockIdx.x, rowTile = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = rowTile * TileR;
    if (row0 >= rows) return;
    const int curR = (rows - row0 < TileR) ? (rows - row0) : TileR;

    const int pair = warp >> 1, kHalf = warp & 1;
    const int mRow0 = lane >> 2, mRow1 = mRow0 + 8;
    const int kSub = (lane & 3) * 2, tok = lane >> 2;
    const size_t baseTile = (size_t(cTile8) * 2 + pair) * 8 + kHalf * 4;

    __shared__ __align__(16) uint8_t wBuf[4 * 1024];
    __shared__ float red[4 * 16 * TileR];

    uint8_t *mySm0 = wBuf + warp * 1024;
    uint8_t *mySm1 = mySm0 + 512;

    HcCpAsync16(mySm0 + lane * 16, upQ + baseTile * 512 + lane * 16);
    HcCpCommit();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if (lane < 12) {
        const int bOff = 1 + (lane >> 2);
        const int cOff = (lane & 3) * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(upQ + (baseTile + bOff) * 512 + cOff));
    }
#endif
    float sc0Arr[4], sc1Arr[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        sc0Arr[b] = __half2float(__ldg(&upD[(baseTile + b) * 16 + mRow0]));
        sc1Arr[b] = __half2float(__ldg(&upD[(baseTile + b) * 16 + mRow1]));
    }
    const int epiH = lane >> 3, epiC = lane & 7;
    const int col = cTile8 * 8 + epiC;
    const float nwEpi = __ldg(&normW[epiH * W + col]);

    fastllm::cuda_launch::DependencyStart();

    float acc[NTiles][4];
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const size_t curTile = baseTile + b;
        if (b + 1 < 4) {
            uint8_t *nxtSm = (b & 1) ? mySm0 : mySm1;
            HcCpAsync16(nxtSm + lane * 16, upQ + (curTile + 1) * 512 + lane * 16);
            HcCpCommit();
            HcCpWait<1>();
        } else {
            HcCpWait<0>();
        }
        __syncwarp();
        const uint8_t *curSm = (b & 1) ? mySm1 : mySm0;
        const float sc0 = sc0Arr[b];
        const float sc1 = sc1Arr[b];
        uint32_t a0[4], a1[4];
        {
            const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub);
            const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub);
            const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + kSub + 8);
            const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + kSub + 8);
            a0[0] = HcI8x2ToHalf2Lo(q00); a0[1] = HcI8x2ToHalf2Lo(q10);
            a0[2] = HcI8x2ToHalf2Lo(q01); a0[3] = HcI8x2ToHalf2Lo(q11);
        }
        {
            const uint16_t q00 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub);
            const uint16_t q10 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub);
            const uint16_t q01 = *reinterpret_cast<const uint16_t *>(curSm + mRow0 * 32 + 16 + kSub + 8);
            const uint16_t q11 = *reinterpret_cast<const uint16_t *>(curSm + mRow1 * 32 + 16 + kSub + 8);
            a1[0] = HcI8x2ToHalf2Lo(q00); a1[1] = HcI8x2ToHalf2Lo(q10);
            a1[2] = HcI8x2ToHalf2Lo(q01); a1[3] = HcI8x2ToHalf2Lo(q11);
        }
        const int k0 = (kHalf * 4 + b) * 32;
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int tIdx = nt * 8 + tok;
            float blkAcc[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t b0[2] = {0u, 0u}, b1[2] = {0u, 0u};
            if (tIdx < curR) {
                const uint32_t *loRow = reinterpret_cast<const uint32_t *>(loHIn + size_t(row0 + tIdx) * R + k0);
                const int s0 = kSub >> 1;
                b0[0] = __ldg(loRow + s0);
                b0[1] = __ldg(loRow + s0 + 4);
                b1[0] = __ldg(loRow + s0 + 8);
                b1[1] = __ldg(loRow + s0 + 12);
            }
            HcMmaM16N8K16(blkAcc, a0, b0);
            HcMmaM16N8K16(blkAcc, a1, b1);
            acc[nt][0] = fmaf(blkAcc[0], sc0, acc[nt][0]);
            acc[nt][1] = fmaf(blkAcc[1], sc0, acc[nt][1]);
            acc[nt][2] = fmaf(blkAcc[2], sc1, acc[nt][2]);
            acc[nt][3] = fmaf(blkAcc[3], sc1, acc[nt][3]);
        }
    }
    const int cRow0 = lane >> 2, cCol0 = (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int tc = nt * 8 + cCol0;
        red[(warp * 16 + cRow0) * TileR + tc]          = acc[nt][0];
        red[(warp * 16 + cRow0) * TileR + tc + 1]      = acc[nt][1];
        red[(warp * 16 + cRow0 + 8) * TileR + tc]      = acc[nt][2];
        red[(warp * 16 + cRow0 + 8) * TileR + tc + 1]  = acc[nt][3];
    }
    __syncthreads();
    const int epiP = epiH >> 1, epiHs = epiH & 1;
    const int epiRr = epiHs * 8 + epiC;
    for (int t = warp; t < curR; t += 4) {
        const int gr = row0 + t;
        const float lSc = __ldg(&loScaleIn[gr]);
        const float dot = (red[((epiP * 2 + 0) * 16 + epiRr) * TileR + t]
                         + red[((epiP * 2 + 1) * 16 + epiRr) * TileR + t]) * lSc;
        const float rsVal = __ldg(&rsIn[size_t(gr) * G + epiH]);
        const float xv = __ldg(&res[size_t(gr) * CH + epiH * W + col]) * rsVal * nwEpi;
        float m = xv * (1.f / (1.f + expf(-dot)));
        m += __shfl_down_sync(0xffffffffu, m, 16);
        m += __shfl_down_sync(0xffffffffu, m, 8);
        if (epiH == 0) {
            const float outVal = m * 0.25f;
            if constexpr (std::is_same_v<Out, half>) mixed[size_t(gr) * W + col] = __float2half_rz(outVal);
            else mixed[size_t(gr) * W + col] = outVal;
        }
    }
}

enum class HcQ8Role : int { Down16x32 = 0, Up8x2 = 1, Planar = 2 };

struct HcQ8PackedKey {
    const fastllm::Data *owner;
    int device;
    const void *src;
    int role;
    int dim0;
    int dim1;
    bool operator==(const HcQ8PackedKey &o) const {
        return owner == o.owner && device == o.device && src == o.src && role == o.role && dim0 == o.dim0 && dim1 == o.dim1;
    }
};

struct HcQ8PackedKeyHash {
    size_t operator()(const HcQ8PackedKey &k) const {
        size_t h = std::hash<const void *>{}(k.src);
        h ^= size_t(k.device) * 0x9e3779b97f4a7c15ULL + size_t(k.role) * 0xbf58476d1ce4e5b9ULL;
        h ^= (size_t(k.dim0) << 16) ^ size_t(k.dim1);
        return h;
    }
};

struct HcQ8PackedBuf {
    int8_t *q = nullptr;
    half *d = nullptr;
};

struct HcQ8Scratch {
    void *buffer = nullptr;
    float *cnp, *cns, *rs, *loScale;
    half *lo, *xh;
    ~HcQ8Scratch() { if (buffer) FastllmCudaFree(buffer); }
    bool Prepare(size_t rows) {
        size_t floats = rows * (16 * 260 + 16 + 4 + 1);
        if (FastllmCudaTryMalloc(&buffer, floats * sizeof(float) + rows * 256 * sizeof(half)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        cnp = static_cast<float *>(buffer);
        cns = cnp + rows * 16 * 260;
        rs = cns + rows * 16;
        loScale = rs + rows * 4;
        lo = reinterpret_cast<half *>(loScale + rows);
        xh = nullptr;
        return true;
    }
    bool PrepareFast(size_t rows, int sk = 8) {
        const size_t cnpFloats = rows * (size_t(sk) * 260);
        const size_t rsFloats = rows * 4;
        const size_t loScaleFloats = rows;
        const size_t floatBytes = ((cnpFloats + rsFloats + loScaleFloats) * sizeof(float) + 15) & ~size_t(15);
        const size_t loBytes = ((rows * 256) * sizeof(half) + 15) & ~size_t(15);
        const size_t xhBytes = rows * 8192 * sizeof(half);
        if (FastllmCudaTryMalloc(&buffer, floatBytes + loBytes + xhBytes) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        cnp = static_cast<float *>(buffer);
        rs = cnp + cnpFloats;
        loScale = rs + rsFloats;
        cns = nullptr;
        lo = reinterpret_cast<half *>(static_cast<uint8_t *>(buffer) + floatBytes);
        xh = reinterpret_cast<half *>(static_cast<uint8_t *>(buffer) + floatBytes + loBytes);
        return true;
    }
};

static std::mutex gHcQ8CacheMu;
static std::unordered_map<HcQ8PackedKey, HcQ8PackedBuf, HcQ8PackedKeyHash> gHcQ8Cache;

static bool GetOrRepackHcQ8Weight(int device, const fastllm::Data &w, HcQ8Role role, HcQ8PackedBuf &out) {
    if (!w.isModelWeight || w.isFake || w.cudaDataBorrowed) return false;
    const HcQ8PackedKey key{&w, device, w.cudaData, static_cast<int>(role), w.dims[0], w.dims[1]};
    {
        std::lock_guard<std::mutex> lock(gHcQ8CacheMu);
        auto it = gHcQ8Cache.find(key);
        if (it != gHcQ8Cache.end()) {
            out = it->second;
            return true;
        }
    }
    if (FastllmCudaGraphIsCapturingFast()) return false;
    const size_t nBlocks = size_t(w.dims[0]) * (w.dims[1] >> 5);
    HcQ8PackedBuf buf{};
    bool ok = cudaMalloc(&buf.q, nBlocks * 32) == cudaSuccess &&
              cudaMalloc(&buf.d, nBlocks * sizeof(half)) == cudaSuccess;
    if (ok) {
        const int blocks = static_cast<int>((nBlocks + 255) / 256);
        const auto *src = static_cast<const block_q8_0 *>(w.cudaData);
        if (role == HcQ8Role::Down16x32) {
            HcRepackDown16x32Kernel<<<blocks, 256, 0, cudaStreamPerThread>>>(src, buf.q, buf.d, w.dims[0], w.dims[1]);
        } else if (role == HcQ8Role::Up8x2) {
            HcRepackUp8x2Kernel<<<blocks, 256, 0, cudaStreamPerThread>>>(src, buf.q, buf.d, w.dims[0] / 4, w.dims[1]);
        } else {
            HcRepackPlanarKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(src, buf.q, buf.d, nBlocks);
        }
        ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    }
    if (!ok) {
        cudaGetLastError();
        if (buf.q) cudaFree(buf.q);
        if (buf.d) cudaFree(buf.d);
    }
    if (!ok) return false;

    std::lock_guard<std::mutex> lock(gHcQ8CacheMu);
    auto [it, inserted] = gHcQ8Cache.emplace(key, buf);
    if (!inserted) {
        cudaFree(buf.q);
        cudaFree(buf.d);
    }
    out = it->second;
    return true;
}
#endif


__global__ void HcQ8Project(const float *x, const block_q8_0 *down, const block_q8_0 *inject,
                            float *activated, float *injection, int channels, int rank, int groups) {
    const int row = blockIdx.y, out = blockIdx.x, blocks = channels / 32;
    const bool gate = out >= rank;
    const auto *w = gate ? inject + size_t(out-rank) * blocks : down + size_t(out) * blocks;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    for (int b = threadIdx.x * 4; b < blocks; b += blockDim.x * 4)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + b));
#endif
    fastllm::cuda_launch::DependencyStart();
    x += size_t(row) * channels;
    float sum = 0;
    for (int g = threadIdx.x / 4; g < blocks; g += blockDim.x / 4)
        sum += HcQ8Dot8(x + g * 32, w[g], threadIdx.x % 4);
    __shared__ float partial[8];
    sum = HcWarpSum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float z = HcWarpSum(threadIdx.x < 8 ? partial[threadIdx.x] : 0.f) / groups;
        if (threadIdx.x == 0) {
            const float s = 1.f / (1.f + expf(-z));
            if (gate) injection[size_t(row) * groups + out - rank] = 2.f * s;
            else activated[size_t(row) * rank + out] = z * s;
        }
    }
}

template<class Out>
__global__ void HcQ8Mix(const float *x, const float *activated, const block_q8_0 *up, Out *output,
                        int width, int rank, int groups) {
    const int row = blockIdx.y, lane = threadIdx.x % 32;
    const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if (col < width) {
        for (int h = 0; h < groups; ++h) {
            const auto *w = up + size_t(h * width + col) * (rank / 32);
            for (int b = lane * 4; b < rank / 32; b += 128)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w + b));
        }
    }
#endif
    fastllm::cuda_launch::DependencyStart();
    if (col >= width) return;
    activated += size_t(row) * rank;
    x += size_t(row) * groups * width;
    float mixed = 0.f;
    for (int h = 0; h < groups; ++h) {
        const int feature = h * width + col;
        const auto *w = up + size_t(feature) * (rank / 32);
        float sum = 0;
        for (int g = lane / 4; g < rank / 32; g += 8)
            sum += HcQ8Dot8(activated + g * 32, w[g], lane % 4);
        sum = HcWarpSum(sum);
        if (!lane) mixed = fmaf(x[feature], 1.f / (1.f + expf(-sum)), mixed);
    }
    if (!lane) {
        mixed /= groups;
        if constexpr (std::is_same_v<Out, half>) output[size_t(row) * width + col] = __float2half_rz(mixed);
        else output[size_t(row) * width + col] = mixed;
    }
}
}

#ifndef CUDA_NO_TENSOR_CORE
void FastllmCudaReleasePackedHcQ8(const fastllm::Data *weight) {
    std::lock_guard<std::mutex> lock(gHcQ8CacheMu);
    for (auto it = gHcQ8Cache.begin(); it != gHcQ8Cache.end();) {
        if (it->first.owner == weight) {
            cudaFree(it->second.q);
            cudaFree(it->second.d);
            it = gHcQ8Cache.erase(it);
        } else {
            ++it;
        }
    }
}
#endif

namespace fastllm::qwen4 {
bool TryPackedHyperRead(const Data &input, const Data *block, const Data *previousInjection,
                        Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
                        Data *injection, DataType mixedType, int groups, float eps) {
#if defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
    if (down.dataType == FP8_E4M3 && up.dataType == FP8_E4M3 && (!inject || inject->dataType == FP8_E4M3) &&
        groups == 4 && input.dataDevice == CUDA && input.dataDeviceIds.size() == 1 &&
        !input.dims.empty() && input.dims.back() == 8192 && (mixedType == FLOAT16 || mixedType == FLOAT32) &&
        bool(inject) == bool(injection) && bool(block) == bool(residual) && bool(block) == bool(previousInjection)) {
        using cuda::low_latency::DataOverlap;
        bool overlap = false;
        for (const Data *read : std::array<const Data *, 7>{&input, block, previousInjection, &norm, &down, &up, inject}) {
            if (read && (DataOverlap(mixed, *read) || (residual && DataOverlap(*residual, *read)) ||
                         (injection && DataOverlap(*injection, *read)))) {
                overlap = true;
                break;
            }
        }
        if (!overlap &&
            !((injection && DataOverlap(*injection, mixed)) || (residual && DataOverlap(*residual, mixed)) ||
              (injection && residual && DataOverlap(*injection, *residual)))) {
            const int device = input.dataDeviceIds.front();
            CudaDeviceScope guard(input.dataDeviceIds);
            if (FastllmCudaRuntimeArch() == 120) {
                auto dims = input.dims;
                dims.back() /= groups;
                if (PrepareOutput(mixed, mixedType, dims, device) &&
                    (!residual || PrepareOutput(*residual, FLOAT32, input.dims, device))) {
                    dims.back() = groups;
                    if ((!injection || PrepareOutput(*injection, FLOAT32, dims, device)) &&
                        TrySm120HcPrefill(input, block, previousInjection, norm, down, up, inject,
                                          groups, eps, residual ? *residual : mixed, mixed, injection)) {
                        return true;
                    }
                }
            }
        }
    }
#endif
    if (down.dataType == FP8_E4M3 && up.dataType == FP8_E4M3 && (!inject || inject->dataType == FP8_E4M3)) {
        if (TryFastllmCudaFp8HyperRead(input, block, previousInjection, norm, down, up, inject,
                                       residual, mixed, injection, mixedType, groups, eps)) {
            return true;
        }
    }
    if (GetLowMemMode() || FastllmCudaRuntimeArch() < 80) return false;
    auto packed = [](const Data &w) {
        return w.dataType == DATA_GGUF_FORMAT && w.ggmlType == GGML_TYPE_Q8_0 && !w.IsRepacked &&
               !w.multiDeviceData && w.dims.size() == 2;
    };
    if (!packed(down) || !packed(up) || bool(inject) != bool(injection) || (inject && !packed(*inject)) ||
        bool(block) != bool(previousInjection) || bool(block) != bool(residual) ||
        input.dataType != FLOAT32 || norm.dataType != FLOAT32 ||
        (mixedType != FLOAT32 && mixedType != FLOAT16) ||
        groups != 4 || !std::isfinite(eps) || eps < 0.0f ||
        input.dataDeviceIds.size() != 1 || !DenseOn(input, input.dataDeviceIds) ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15)) return false;

    const int channels = input.dims.back(), rank = down.dims[0], width = channels / groups;
    const uint64_t rows = input.Count(0) / channels;
    const uint64_t maxPackedRows = (FastllmCudaRuntimeArch() >= 120) ? 64 : 32;
    if (rows == 0 || rows > maxPackedRows || width != 2048 || channels != 8192 || rank != 256 ||
        down.dims[1] != channels || up.dims != std::vector<int>({channels, rank}) ||
        (inject && inject->dims != std::vector<int>({groups, channels})) ||
        norm.Count(0) != uint64_t(channels)) return false;

    if (block) {
        if ((block->dataType != FLOAT32 && block->dataType != FLOAT16 && block->dataType != BFLOAT16) ||
            !DenseOn(*block, input.dataDeviceIds) || block->Count(0) != rows * width ||
            previousInjection->dataType != FLOAT32 ||
            !DenseOn(*previousInjection, input.dataDeviceIds) ||
            previousInjection->Count(0) != rows * groups) return false;
        const size_t blkAlign = (block->dataType == FLOAT32) ? 15 : 7;
        if (reinterpret_cast<uintptr_t>(block->cudaData) & blkAlign) return false;
    }

    CudaDeviceScope guard(input.dataDeviceIds);
    for (Data *w : {&norm, &down, &up, inject})
        if (w) w->ToDevice(CUDA, input.dataDeviceIds);
    if (!DenseOn(norm, input.dataDeviceIds) || (reinterpret_cast<uintptr_t>(norm.cudaData) & 15))
        return false;

    const int device = input.dataDeviceIds[0];
    auto mixedDims = input.dims; mixedDims.back() = width;
    auto injectDims = input.dims; injectDims.back() = groups;
    if (!PrepareOutput(mixed, mixedType, mixedDims, device)) return false;
    if (residual && !PrepareOutput(*residual, FLOAT32, input.dims, device)) return false;
    if (injection && !PrepareOutput(*injection, FLOAT32, injectDims, device)) return false;

    using cuda::low_latency::DataOverlap;
    for (const Data *read : std::array<const Data *, 6>{&input, &norm, &down, &up, inject, block}) {
        if (!read) continue;
        if (DataOverlap(mixed, *read)) return false;
        if (injection && DataOverlap(*injection, *read)) return false;
        if (residual && DataOverlap(*residual, *read)) return false;
    }
    if (residual && DataOverlap(*residual, mixed)) return false;
    if (injection && DataOverlap(*injection, mixed)) return false;
    if (residual && injection && DataOverlap(*residual, *injection)) return false;

    HcQ8PackedBuf pDown{}, pUp{}, pInj{};
    if (!GetOrRepackHcQ8Weight(device, down, HcQ8Role::Down16x32, pDown)) return false;
    if (!GetOrRepackHcQ8Weight(device, up, HcQ8Role::Up8x2, pUp)) return false;
    if (inject && !GetOrRepackHcQ8Weight(device, *inject, HcQ8Role::Planar, pInj)) return false;

    const float *resForUp = residual ? static_cast<const float *>(residual->cudaData)
                                     : static_cast<const float *>(input.cudaData);

    // SM120 1-wave Q8_0 HC fast path: eliminates 17x redundant Combine+RMSNorm, register spill,
    // second wave on Down/Up, HcTcActLoKernel launch, and 32-row ceiling.
    if (FastllmCudaRuntimeArch() >= 120 && rows > 8) {
        const int gy = static_cast<int>((rows + 15) / 16);
        const int fastSK = (gy == 1) ? 16 : 8;
        HcQ8Scratch sc;
        if (!sc.PrepareFast(rows, fastSK)) return false;
        const bool ok1 = cuda_launch::Launch<HcQ8CombineNormFastKernel>(
            dim3(4, static_cast<unsigned>(rows)), dim3(256), 0, cudaStreamPerThread,
            static_cast<const float *>(input.cudaData),
            block ? block->cudaData : nullptr,
            block ? static_cast<int>(block->dataType) : 0,
            previousInjection ? static_cast<const float *>(previousInjection->cudaData) : nullptr,
            static_cast<const float *>(norm.cudaData),
            residual ? static_cast<float *>(residual->cudaData) : nullptr,
            sc.rs, sc.xh, static_cast<int>(rows), eps);
        AssertInFastLLM(ok1, "HC Q8 SM120 combine+norm launch failed.");

        const int downGridX = inject ? 17 : 16;
        float *injPtr = injection ? static_cast<float *>(injection->cudaData) : nullptr;
        bool ok2 = false, okAct = false;
        if (fastSK == 16) {
            ok2 = cuda_launch::Launch<HcQ8DownTcFastKernel<2, 16>>(
                dim3(downGridX, 16, gy), dim3(128), 0, cudaStreamPerThread,
                sc.xh, pDown.q, pDown.d, pInj.q, pInj.d, sc.cnp, static_cast<int>(rows));
            okAct = cuda_launch::Launch<HcQ8ActLoFastKernel<16>>(
                dim3(static_cast<unsigned>(rows)), dim3(256), 0, cudaStreamPerThread,
                sc.cnp, sc.lo, sc.loScale, injPtr);
        } else {
            ok2 = cuda_launch::Launch<HcQ8DownTcFastKernel<2, 8>>(
                dim3(downGridX, 8, gy), dim3(128), 0, cudaStreamPerThread,
                sc.xh, pDown.q, pDown.d, pInj.q, pInj.d, sc.cnp, static_cast<int>(rows));
            okAct = cuda_launch::Launch<HcQ8ActLoFastKernel<8>>(
                dim3(static_cast<unsigned>(rows)), dim3(256), 0, cudaStreamPerThread,
                sc.cnp, sc.lo, sc.loScale, injPtr);
        }
        AssertInFastLLM(ok2, "HC Q8 SM120 down launch failed.");
        AssertInFastLLM(okAct, "HC Q8 SM120 act launch failed.");

        auto launchUpFast = [&](auto *outPtr) -> bool {
            using OutT = std::remove_pointer_t<decltype(outPtr)>;
            return cuda_launch::Launch<HcQ8UpTc256FastKernel<2, OutT>>(
                dim3(256, gy), dim3(128), 0, cudaStreamPerThread,
                resForUp, static_cast<const float *>(norm.cudaData),
                sc.rs, sc.lo, sc.loScale, pUp.q, pUp.d, outPtr, static_cast<int>(rows));
        };
        const bool ok3 = (mixedType == FLOAT16)
            ? launchUpFast(static_cast<half *>(mixed.cudaData))
            : launchUpFast(static_cast<float *>(mixed.cudaData));
        AssertInFastLLM(ok3, "HC Q8 SM120 up launch failed.");
        return true;
    }

    if (rows > 32) return false;
    HcQ8Scratch sc;
    if (!sc.Prepare((rows + 7) / 8 * 8)) return false;

    const int nt = (rows <= 8) ? 1 : (FastllmCudaRuntimeArch() < 80 || rows <= 16) ? 2 : (rows <= 24) ? 3 : 4;
    const int tr = nt * 8;
    const int gy = static_cast<int>((rows + tr - 1) / tr);
    const int maxCurR = static_cast<int>(rows < uint64_t(tr) ? rows : uint64_t(tr));
    constexpr int inlineMaxRows = 2;
    const size_t smD = 4096 + size_t(maxCurR) * 512 * 2 + 4 * 16 * size_t(tr) * sizeof(float) +
                       (nt <= 2 ? size_t(tr) * 20 : (size_t(tr) + 16) * sizeof(float));
    const bool inlineAct = (rows <= uint64_t(inlineMaxRows));
    const size_t smU = 4096 + size_t(maxCurR) * 132 * 4 + 4 * 16 * size_t(tr) * sizeof(float) +
                       (inlineAct ? size_t(tr) * 5 * sizeof(float) : 0);
    const int downGridX = inject ? 272 : 256;



    auto launchDown = [&](auto tag) -> bool {
        constexpr int N = decltype(tag)::value;
        return cuda_launch::Launch<HcTcDownKernel<N>>(
            dim3(downGridX, gy), dim3(128), smD, cudaStreamPerThread,
            static_cast<const float *>(input.cudaData),
            block ? block->cudaData : nullptr,
            block ? static_cast<int>(block->dataType) : 0,
            previousInjection ? static_cast<const float *>(previousInjection->cudaData) : nullptr,
            static_cast<const float *>(norm.cudaData),
            pDown.q, pDown.d, pInj.q, pInj.d,
            residual ? static_cast<float *>(residual->cudaData) : nullptr,
            sc.cnp, sc.cns, static_cast<int>(rows), eps);
    };
    bool ok = false;
    if (nt == 1) ok = launchDown(std::integral_constant<int, 1>{});
    else if (nt == 2) ok = launchDown(std::integral_constant<int, 2>{});
    else if (nt == 3) ok = launchDown(std::integral_constant<int, 3>{});
    else ok = launchDown(std::integral_constant<int, 4>{});
    AssertInFastLLM(ok, "HC Q8 TC down launch failed.");

    if (!inlineAct) {
        ok = cuda_launch::Launch<HcTcActLoKernel>(
            dim3(static_cast<unsigned>(rows)), dim3(256), 0, cudaStreamPerThread,
            sc.cnp, sc.cns, sc.lo, sc.loScale, sc.rs,
            injection ? static_cast<float *>(injection->cudaData) : nullptr,
            width, eps);
        AssertInFastLLM(ok, "HC Q8 TC act launch failed.");
    }

    auto launchUp = [&](auto *outPtr) -> bool {
        using OutT = std::remove_pointer_t<decltype(outPtr)>;
        float *injPtr = injection ? static_cast<float *>(injection->cudaData) : nullptr;
        if (inlineAct) {
            return cuda_launch::Launch<HcTcUp256Kernel<1, OutT, true>>(
                dim3(256, gy), dim3(128), smU, cudaStreamPerThread,
                resForUp, static_cast<const float *>(norm.cudaData),
                sc.rs, sc.lo, sc.loScale, sc.cnp, sc.cns, injPtr,
                pUp.q, pUp.d, outPtr, static_cast<int>(rows), eps);
        }
        if (nt == 1) {
            return cuda_launch::Launch<HcTcUp256Kernel<1, OutT, false>>(
                dim3(256, gy), dim3(128), smU, cudaStreamPerThread,
                resForUp, static_cast<const float *>(norm.cudaData),
                sc.rs, sc.lo, sc.loScale, sc.cnp, sc.cns, injPtr,
                pUp.q, pUp.d, outPtr, static_cast<int>(rows), eps);
        }
        if (nt == 2) {
            return cuda_launch::Launch<HcTcUp256Kernel<2, OutT, false>>(
                dim3(256, gy), dim3(128), smU, cudaStreamPerThread,
                resForUp, static_cast<const float *>(norm.cudaData),
                sc.rs, sc.lo, sc.loScale, sc.cnp, sc.cns, injPtr,
                pUp.q, pUp.d, outPtr, static_cast<int>(rows), eps);
        }
        if (nt == 3) {
            return cuda_launch::Launch<HcTcUp256Kernel<3, OutT, false>>(
                dim3(256, gy), dim3(128), smU, cudaStreamPerThread,
                resForUp, static_cast<const float *>(norm.cudaData),
                sc.rs, sc.lo, sc.loScale, sc.cnp, sc.cns, injPtr,
                pUp.q, pUp.d, outPtr, static_cast<int>(rows), eps);
        }
        return cuda_launch::Launch<HcTcUp256Kernel<4, OutT, false>>(
            dim3(256, gy), dim3(128), smU, cudaStreamPerThread,
            resForUp, static_cast<const float *>(norm.cudaData),
            sc.rs, sc.lo, sc.loScale, sc.cnp, sc.cns, injPtr,
            pUp.q, pUp.d, outPtr, static_cast<int>(rows), eps);
    };
    ok = (mixedType == FLOAT16)
        ? launchUp(static_cast<half *>(mixed.cudaData))
        : launchUp(static_cast<float *>(mixed.cudaData));
    AssertInFastLLM(ok, "HC Q8 TC up launch failed.");
    return true;
#endif
}

DataType HyperPrefillMixType(const Data &weight, DataType preferred) {
    // The generic FP8 HC materializes its normalized mix in FP32. Preserve
    // this boundary for downstream projections and the shared MoE branch.
    return weight.dataType == FP8_E4M3 ? FLOAT32 : preferred;
}

Data *HyperPrefillWeight(Data &w, Data &scratch, int device) {
    if (w.dataDevice != CUDA || !w.cudaData || w.dataDeviceIds.size() != 1 ||
        w.dataDeviceIds[0] != device) return nullptr;
    if (w.dataType == FLOAT16) return &w;
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
    if (w.dataType == FP8_E4M3 && FastllmCudaRuntimeArch() == 120 &&
        w.blockM == 128 && !w.IsRepacked && !FastllmCudaHasFp8MarlinLayout(w)) return &w;
#endif
#ifdef CUDA_NO_TENSOR_CORE
    return nullptr;
#else
    if (FastllmCudaRuntimeArch() < 70) return nullptr;
    if (w.dataType == FP8_E4M3_BLOCK_128 && w.dims.size() == 2 &&
        w.dims[0] > 0 && w.dims[1] > 0 && (w.dims[1] % 128) == 0) {
        if (const void *persistPtr = ::FastllmCudaLookupDualFp16Weight(device, w.cudaData, w.dims[0], w.dims[1])) {
            scratch.FreeSpace();
            scratch.isFake = false;
            scratch.cudaDataBorrowed = true;
            scratch.multiDeviceData = false;
            scratch.dataDevice = DataDevice::CUDA;
            scratch.dataDeviceIds = {device};
            scratch.dataType = DataType::FLOAT16;
            scratch.UpdateUnitSize();
            scratch.dims = w.dims;
            scratch.strides = {size_t(w.dims[1]), 1};
            scratch.expansionDims.clear();
            scratch.expansionSize = size_t(w.dims[0]) * size_t(w.dims[1]);
            scratch.expansionBytes = scratch.expansionSize * sizeof(half);
            scratch.cudaData = const_cast<void *>(persistPtr);
            return &scratch;
        }
        if (PrepareOutput(scratch, FLOAT16, w.dims, device)) {
            FastllmCudaFP8E4M3Block128ToHalfScaled(
                static_cast<const uint8_t *>(w.cudaData), scratch.cudaData,
                w.dims[0], w.dims[1]);
            checkCudaErrors("HC FP8B128 prefill weights", cudaGetLastError());
            return &scratch;
        }
    }
    if (w.dataType != DATA_GGUF_FORMAT || w.ggmlType != GGML_TYPE_Q8_0 || w.dims.size() != 2 ||
        w.dims[0] <= 0 || w.dims[1] <= 0 || w.dims[1] % 32 ||
        !PrepareOutput(scratch, FLOAT16, w.dims, device)) return nullptr;
    ggml_get_to_fp16_cuda(GGML_TYPE_Q8_0)(w.cudaData, (half *)scratch.cudaData,
                                            w.dims[0], w.dims[1], cudaStreamPerThread);
    checkCudaErrors("HC Q8 prefill weights", cudaGetLastError());
    return &scratch;
#endif
}

#ifdef FASTLLM_ENABLE_CUTLASS_FP8
// The injection has only one output per HC group. Compute it directly to
// avoid padding the matrix or materializing a dequantized weight.
static __global__ void BlockFp8Injection(const float *x, const __nv_fp8_e4m3 *w,
                                         const float *scales, float *out, int channels,
                                         int groups, int scaleRows) {
    const int row = blockIdx.x / groups, group = blockIdx.x % groups;
    x += size_t(row) * channels;
    w += size_t(group) * channels;
    scales += size_t(group / scaleRows) * (channels / 128);
    float sum = 0;
    for (int k = threadIdx.x; k < channels; k += blockDim.x)
        sum = fmaf(x[k], float(w[k]) * scales[k / 128], sum);
    __shared__ float partial[8];
    sum = HcWarpSum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = HcWarpSum(threadIdx.x < 8 ? partial[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) out[blockIdx.x] = 2.f / (1.f + expf(-sum / groups));
    }
}

static bool TryBlockFp8HyperMix(const Data &x, Data &down, Data &up, Data *inject,
                                int groups, DataType type, Data &mixed, Data *injection) {
    using cuda::low_latency::DataOverlap;
    if (down.dataType != FP8_E4M3 || up.dataType != FP8_E4M3 || x.dataType != FLOAT32 ||
        x.dims.empty() || x.dataDeviceIds.size() != 1 || groups <= 0 || bool(inject) != bool(injection) ||
        (type != FLOAT32 && type != FLOAT16) || down.dims.size() != 2) return false;
    const int channels = x.dims.back(), device = x.dataDeviceIds.front();
    if (channels <= 0 || channels % 128 || channels % groups || down.dims[1] != channels ||
        up.dims != std::vector<int>({channels, down.dims[0]}) ||
        (inject && (inject->dims != std::vector<int>({groups, channels}) ||
                    !cuda::low_latency::DenseData(*inject, device) ||
                    !FastllmCudaCanUnpackBlockFp8LinearWeight(*inject)))) return false;
    for (const Data *read : std::array<const Data *, 4>{&x, &down, &up, inject})
        if (read && (DataOverlap(mixed, *read) || (injection && DataOverlap(*injection, *read)))) return false;
    if (injection && DataOverlap(mixed, *injection)) return false;
    const auto rows = x.Count(0) / channels;
    if (rows > INT_MAX / groups || rows > INT_MAX / (channels / groups)) return false;
    CudaDeviceScope scope(x.dataDeviceIds);
    Data lowRank, logits, floatMix;
    if (!TryBlockFp8Projection(x, down, lowRank) ||
        !FastllmCudaQwen4HyperPrepare(lowRank, lowRank, groups) ||
        !TryBlockFp8Projection(lowRank, up, logits)) return false;
    auto dims = x.dims;
    dims.back() /= groups;
    Data &dst = type == FLOAT32 ? mixed : floatMix;
    if (!PrepareOutput(dst, FLOAT32, dims, device) || !FastllmCudaQwen4HyperMix(x, logits, dst, groups)) return false;
    if (type == FLOAT16 && (!PrepareOutput(mixed, type, dims, device) ||
        !FastllmFloatToHalf(dst.cudaData, mixed.cudaData, int(dst.Count(0))))) return false;
    if (inject) {
        dims.back() = groups;
        if (!PrepareOutput(*injection, FLOAT32, dims, device)) return false;
        const float *scales = FastllmCudaBlockFp8Scales(*inject);
        if (!scales) return false;
        BlockFp8Injection<<<int(rows) * groups, 256, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(x.cudaData), static_cast<const __nv_fp8_e4m3 *>(inject->cudaData),
            scales, static_cast<float *>(injection->cudaData),
            channels, groups, inject->blockK);
        checkCudaErrors("block FP8 HC injection", cudaGetLastError());
    }
    return true;
}
#endif

bool TryPackedHyperMix(const Data &x, Data &down, Data &up, Data *inject, int groups,
                       DataType type, Data &mixed, Data *injection) {
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
    if (!inject && !injection && down.dataType == FP8_E4M3 && up.dataType == FP8_E4M3 &&
        x.dims.size() == 3 && x.dims[0] == 1 && x.dataType == FLOAT32 && x.dataDevice == CUDA &&
        x.dataDeviceIds.size() == 1 && (type == FLOAT16 || type == FLOAT32) &&
        CanUseSm120HcPrefill(x.dims[1], x.dims[2], groups, x.dataDeviceIds[0])) {
        using cuda::low_latency::DataOverlap;
        if (DataOverlap(x, mixed) || DataOverlap(down, mixed) || DataOverlap(up, mixed)) return false;
        CudaDeviceScope scope(x.dataDeviceIds);
        down.ToDevice(CUDA, x.dataDeviceIds);
        up.ToDevice(CUDA, x.dataDeviceIds);
        if (PrepareOutput(mixed, type, {1, x.dims[1], x.dims[2] / groups}, x.dataDeviceIds[0]) &&
            TrySm120HcNormalizedMix(x, down, up, groups, mixed)) return true;
    }
#endif
#ifdef FASTLLM_ENABLE_CUTLASS_FP8
    if (TryBlockFp8HyperMix(x, down, up, inject, groups, type, mixed, injection)) return true;
#endif
#ifndef CUDA_NO_TENSOR_CORE
    if (down.dataType == FP8_E4M3 && up.dataType == FP8_E4M3 && (!inject || inject->dataType == FP8_E4M3)) {
        if (TryFastllmCudaFp8HyperMix(x, down, up, inject, groups, type, mixed, injection)) return true;
    }
#endif
    auto packed = [](const Data &w) {
        return w.dataType == DATA_GGUF_FORMAT && w.ggmlType == GGML_TYPE_Q8_0 && !w.IsRepacked &&
               !w.multiDeviceData && w.dims.size() == 2;
    };
    if (!packed(down) || !packed(up) || bool(inject) != bool(injection) || (inject && !packed(*inject)) ||
        x.dataType != FLOAT32 || (type != FLOAT32 && type != FLOAT16) || groups <= 0 ||
        x.dataDeviceIds.size() != 1 || !DenseOn(x, x.dataDeviceIds) ||
        (reinterpret_cast<uintptr_t>(x.cudaData) & 15)) return false;
    using cuda::low_latency::DataOverlap;
    for (const Data *read : std::array<const Data *, 4>{&x, &down, &up, inject})
        if (read && (DataOverlap(mixed, *read) || (injection && DataOverlap(*injection, *read)))) return false;
    if (injection && DataOverlap(*injection, mixed)) return false;
    const int channels = x.dims.back(), rank = down.dims[0], width = channels / groups;
    const auto rows = x.Count(0) / channels;
    if (!rows || rows > INT_MAX || !width || channels % groups || channels % 32 || rank <= 0 || rank > INT_MAX - groups || rank % 32 ||
        down.dims[1] != channels || up.dims != std::vector<int>({channels,rank}) ||
        (inject && inject->dims != std::vector<int>({groups,channels}))) return false;
    CudaDeviceScope guard(x.dataDeviceIds);
    for (Data *w : {&down, &up, inject}) if (w) w->ToDevice(CUDA, x.dataDeviceIds);
    const int device = x.dataDeviceIds[0];
    if (rows > 8) {
        if (!inject) return false;
        Data wd, wu, wi;
        auto *d = HyperPrefillWeight(down, wd, device);
        auto *u = HyperPrefillWeight(up, wu, device);
        auto *j = HyperPrefillWeight(*inject, wi, device);
        return d && u && j && TryHyperMix(true, x, nullptr, *d, *j, *u, groups, type, mixed, *injection);
    }
    auto dims = x.dims;
    dims.back() = width;
    if (!PrepareOutput(mixed, type, dims, device)) return false;
    dims.back() = groups;
    if (injection && !PrepareOutput(*injection, FLOAT32, dims, device)) return false;
    Data activated(FLOAT32, {int(rows), rank});
    activated.ToDevice(CUDA, x.dataDeviceIds, false);
    activated.Allocate(false);
    AssertInFastLLM(cuda_launch::Launch<HcQ8Project>(dim3(rank + (inject ? groups : 0), rows),
        256, 0, cudaStreamPerThread,
        (const float *)x.cudaData, (const block_q8_0 *)down.cudaData,
        inject ? (const block_q8_0 *)inject->cudaData : nullptr, (float *)activated.cudaData,
        injection ? (float *)injection->cudaData : nullptr, channels, rank, groups), "HC Q8 project launch failed.");
    auto launch = [&](auto *out) {
        using Out = std::remove_pointer_t<decltype(out)>;
        return cuda_launch::Launch<HcQ8Mix<Out>>(dim3(1 + (width - 1) / 8, rows), 256, 0, cudaStreamPerThread,
            (const float *)x.cudaData, (const float *)activated.cudaData, (const block_q8_0 *)up.cudaData,
            out, width, rank, groups);
    };
    AssertInFastLLM(type == FLOAT16 ? launch((half *)mixed.cudaData) : launch((float *)mixed.cudaData),
                    "HC Q8 mix launch failed.");
    return true;
}
}
#endif
