// Native SM120 TMA W8A16 (FP16 activation x FP8 block-128 weight, FP32 MMA acc)
// prefill kernels for Qwen4 shared MoE branch and GDN a/b gate projections.
#include "devices/cuda/qwen4-w8a16-prefill-sm120.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/fastllm-cuda-activation.cuh"
#include "fastllm-cuda.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

namespace fastllm::qwen4 {
namespace {

struct W8A16BlockScales {
    float v[128];
};

__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t *b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, int parity) {
    asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_2d(void *dst, const CUtensorMap *map, int x, int y, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(smem)));
}
__device__ __forceinline__ void mma_f32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t E4m3PairU32(unsigned short codes) {
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(codes));
    return pair;
}
__device__ __forceinline__ half2 E4m3PairH2(unsigned short codes) {
    uint32_t pair = E4m3PairU32(codes);
    return *reinterpret_cast<const half2 *>(&pair);
}

template <typename Kernel, typename... Args>
static inline void LaunchW8A16Pdl(Kernel fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
#if CUDART_VERSION >= 12000
    if (pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#else
    (void)pdl;
#endif
    fn<<<grid, block, smem, stream>>>(args...);
}

// 1. FP8 block-128 N=1 GEMV (shared_expert_gate): A[M, K] half x W[1, K] fp8 -> out[M, 1] half
__global__ __launch_bounds__(128)
void Fp8GemvN1Kernel(const half *__restrict__ x, const uint8_t *__restrict__ w,
                     const __grid_constant__ W8A16BlockScales scales,
                     half *__restrict__ out, int M, int K, bool waitPrev = false) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row < M) {
        const int lane = threadIdx.x & 31;
        const int halfLane = lane & 15;
        const int blkOff = lane >> 4;
        const uint4 *xRow = reinterpret_cast<const uint4 *>(x + size_t(row) * K);
        const uint2 *wVec = reinterpret_cast<const uint2 *>(w);
        float acc = 0.f;
        const int numPairs = K / 256;
        for (int p = 0; p < numPairs; ++p) {
            const int blk = p * 2 + blkOff;
            const int vIdx = blk * 16 + halfLane;
            const uint4 xv = xRow[vIdx];
            const uint2 wv = __ldg(wVec + vIdx);
            const half2 *xh = reinterpret_cast<const half2 *>(&xv);
            float2 d = __ffma2_rn(__half22float2(xh[0]), __half22float2(E4m3PairH2(wv.x)), {0.f, 0.f});
            d = __ffma2_rn(__half22float2(xh[1]), __half22float2(E4m3PairH2(wv.x >> 16)), d);
            d = __ffma2_rn(__half22float2(xh[2]), __half22float2(E4m3PairH2(wv.y)), d);
            d = __ffma2_rn(__half22float2(xh[3]), __half22float2(E4m3PairH2(wv.y >> 16)), d);
            acc = fmaf(d.x + d.y, scales.v[blk], acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) out[row] = __float2half_rn(acc);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if (waitPrev) {
        __syncthreads();
        cudaGridDependencySynchronize();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        cudaTriggerProgrammaticLaunchCompletion();
    }
#else
    (void)waitPrev;
#endif
}

// 2. Fused W8A16 GateUp + SwiGLU: A[M, K] half x W[2*Inner, K] fp8 -> hidden[M, Inner] half
// Rounds gate and up to FP16 before SwiGLU to match the exact rounding boundary of the split path.
template<int BM, int BNHalf, int BK, int WM, int WN, int Stages, int MinBlocks>
__global__ __launch_bounds__((WM * WN + 1) * 32, MinBlocks)
void SharedGateUpSwigluTmaKernel(
    const __grid_constant__ CUtensorMap aMap, const __grid_constant__ CUtensorMap bMap,
    const __grid_constant__ W8A16BlockScales scales, half *__restrict__ out, int M, int Inner, int K) {
    constexpr int AM = BM / WM / 16, ANh = BNHalf / WN / 8;
    struct Storage {
        alignas(128) half a[Stages][BM][BK];
        alignas(128) uint8_t bg[Stages][BNHalf][BK];
        alignas(128) uint8_t bu[Stages][BNHalf][BK];
        alignas(8) uint64_t full[Stages], empty[Stages];
    };
    extern __shared__ __align__(128) char storage[];
    auto &sm = *reinterpret_cast<Storage *>(storage);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BNHalf;
    const int steps = K / BK, kBlocks = K / 128;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) { mbar_init(&sm.full[s], 1); mbar_init(&sm.empty[s], WM * WN); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == WM * WN) {
        if (lane != 0) return;
        for (int step = 0; step < steps; ++step) {
            const int st = step % Stages, k = step * BK;
            if (step >= Stages) mbar_wait(&sm.empty[st], ((step / Stages) - 1) & 1);
            mbar_expect(&sm.full[st], BK * (BM * 2 + 2 * BNHalf));
            tma_2d(sm.a[st], &aMap, k, m0, &sm.full[st]);
            tma_2d(sm.bg[st], &bMap, k, n0, &sm.full[st]);
            tma_2d(sm.bu[st], &bMap, k, Inner + n0, &sm.full[st]);
        }
        return;
    }
    const int wm = warp / WN, wn = warp % WN;
    float accG[AM][ANh][4]{}, blkG[AM][ANh][4]{};
    float accU[AM][ANh][4]{}, blkU[AM][ANh][4]{};
    const int sgRow = (n0 / 128) * kBlocks;
    const int suRow = ((Inner + n0) / 128) * kBlocks;
    for (int step = 0; step < steps; ++step) {
        const int st = step % Stages;
        mbar_wait(&sm.full[st], (step / Stages) & 1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[AM][4];
#pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = (wm * AM + m) * 16 + (lane & 15);
                const int ch = (kk / 8 + (lane >> 4)) ^ ((row / (64 / BK)) & (BK / 8 - 1));
                ldsm4(af[m], sm.a[st][row] + ch * 8);
            }
#pragma unroll
            for (int n = 0; n < ANh; ++n) {
                const int col = (wn * ANh + n) * 8 + (lane >> 2);
                const int chunk = (kk / 16) ^ ((col / (128 / BK)) & (BK / 16 - 1));
                const uint8_t *wg = sm.bg[st][col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t bg0 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(wg));
                const uint32_t bg1 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(wg + 8));
#pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(blkG[m][n], af[m], bg0, bg1);

                const uint8_t *wu = sm.bu[st][col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t bu0 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(wu));
                const uint32_t bu1 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(wu + 8));
#pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(blkU[m][n], af[m], bu0, bu1);
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
        if ((step + 1) % (128 / BK) == 0) {
            const int kb = (step * BK) / 128;
            const float sg = scales.v[sgRow + kb];
            const float su = scales.v[suRow + kb];
#pragma unroll
            for (int m = 0; m < AM; ++m)
#pragma unroll
                for (int n = 0; n < ANh; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        accG[m][n][e] = fmaf(blkG[m][n][e], sg, accG[m][n][e]);
                        blkG[m][n][e] = 0.f;
                        accU[m][n][e] = fmaf(blkU[m][n][e], su, accU[m][n][e]);
                        blkU[m][n][e] = 0.f;
                    }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
#pragma unroll
    for (int m = 0; m < AM; ++m)
#pragma unroll
        for (int n = 0; n < ANh; ++n) {
            const int col = n0 + (wn * ANh + n) * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                if (row < M) {
                    const float2 gf = __half22float2(__floats2half2_rn(accG[m][n][2 * h], accG[m][n][2 * h + 1]));
                    const float2 uf = __half22float2(__floats2half2_rn(accU[m][n][2 * h], accU[m][n][2 * h + 1]));
                    const float o0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                    const float o1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                    *reinterpret_cast<half2 *>(out + size_t(row) * Inner + col) = __floats2half2_rn(o0, o1);
                }
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
}

// 3. W8A16 Down + optional sigmoid(sharedGate) -> coalesced FP32 output (or FP16 output).
template<int BM, int BN, int BK, int WM, int WN, int Stages, bool FusedGateToF32>
__global__ __launch_bounds__((WM * WN + 1) * 32)
void SharedDownTmaKernel(
    const __grid_constant__ CUtensorMap aMap, const __grid_constant__ CUtensorMap bMap,
    const __grid_constant__ W8A16BlockScales scales, const half *__restrict__ sharedGate,
    void *__restrict__ out, int M, int N, int K) {
    constexpr int AM = BM / WM / 16, AN = BN / WN / 8;
    struct Storage {
        alignas(128) half a[Stages][BM][BK];
        alignas(128) uint8_t b[Stages][BN][BK];
        alignas(8) uint64_t full[Stages], empty[Stages];
    };
    extern __shared__ __align__(128) char storage[];
    auto &sm = *reinterpret_cast<Storage *>(storage);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int steps = K / BK, kBlocks = K / 128;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) { mbar_init(&sm.full[s], 1); mbar_init(&sm.empty[s], WM * WN); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (warp == WM * WN) {
        if (lane != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
        for (int step = 0; step < steps; ++step) {
            const int st = step % Stages, k = step * BK;
            if (step >= Stages) mbar_wait(&sm.empty[st], ((step / Stages) - 1) & 1);
            mbar_expect(&sm.full[st], BK * (BM * 2 + BN));
            tma_2d(sm.a[st], &aMap, k, m0, &sm.full[st]);
            tma_2d(sm.b[st], &bMap, k, n0, &sm.full[st]);
        }
        return;
    }
    const int wm = warp / WN, wn = warp % WN;
    float acc[AM][AN][4]{}, blk[AM][AN][4]{};
    const int sRow = (n0 / 128) * kBlocks;
    for (int step = 0; step < steps; ++step) {
        const int st = step % Stages;
        mbar_wait(&sm.full[st], (step / Stages) & 1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[AM][4];
#pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = (wm * AM + m) * 16 + (lane & 15);
                const int ch = (kk / 8 + (lane >> 4)) ^ ((row / (64 / BK)) & (BK / 8 - 1));
                ldsm4(af[m], sm.a[st][row] + ch * 8);
            }
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = (wn * AN + n) * 8 + (lane >> 2);
                const int chunk = (kk / 16) ^ ((col / (128 / BK)) & (BK / 16 - 1));
                const uint8_t *w = sm.b[st][col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t b0 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(w));
                const uint32_t b1 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(w + 8));
#pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(blk[m][n], af[m], b0, b1);
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
        if ((step + 1) % (128 / BK) == 0) {
            const float sc = scales.v[sRow + (step * BK) / 128];
#pragma unroll
            for (int m = 0; m < AM; ++m)
#pragma unroll
                for (int n = 0; n < AN; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[m][n][e] = fmaf(blk[m][n][e], sc, acc[m][n][e]);
                        blk[m][n][e] = 0.f;
                    }
        }
    }
    if constexpr (FusedGateToF32) {
        asm volatile("bar.sync 1, %0;\n" :: "n"(WM * WN * 32) : "memory");
        float *fSmem = reinterpret_cast<float *>(storage);
#pragma unroll
        for (int m = 0; m < AM; ++m) {
            const int lr0 = (wm * AM + m) * 16 + (lane >> 2);
            const int lr1 = lr0 + 8;
            const float p0 = (m0 + lr0 < M) ? (1.0f / (1.0f + expf(-__half2float(__ldg(sharedGate + m0 + lr0))))) : 0.f;
            const float p1 = (m0 + lr1 < M) ? (1.0f / (1.0f + expf(-__half2float(__ldg(sharedGate + m0 + lr1))))) : 0.f;
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int lc = (wn * AN + n) * 8 + (lane & 3) * 2;
                const float2 v0 = __half22float2(__floats2half2_rn(acc[m][n][0], acc[m][n][1]));
                const float2 v1 = __half22float2(__floats2half2_rn(acc[m][n][2], acc[m][n][3]));
                *reinterpret_cast<float2 *>(fSmem + lr0 * BN + lc) = {v0.x * p0, v0.y * p0};
                *reinterpret_cast<float2 *>(fSmem + lr1 * BN + lc) = {v1.x * p1, v1.y * p1};
            }
        }
        asm volatile("bar.sync 1, %0;\n" :: "n"(WM * WN * 32) : "memory");
        constexpr int totalF4 = BM * BN / 4;
        for (int idx = threadIdx.x; idx < totalF4; idx += WM * WN * 32) {
            const int lr = idx / (BN / 4), lc4 = idx % (BN / 4);
            if (m0 + lr < M) {
                const float4 v = reinterpret_cast<const float4 *>(fSmem + lr * BN)[lc4];
                float4 *dst = reinterpret_cast<float4 *>(static_cast<float *>(out) + size_t(m0 + lr) * N + n0) + lc4;
                if (M >= 4096) {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                } else {
                    *dst = v;
                }
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < AM; ++m)
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = n0 + (wn * AN + n) * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                    if (row < M)
                        *reinterpret_cast<half2 *>(static_cast<half *>(out) + size_t(row) * N + col) =
                            __floats2half2_rn(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                }
            }
    }
}

// 4. Fused GDN in_proj_b + in_proj_a (W8A16): A[M, K] half x (W_b[32, K], W_a[32, K]) fp8 -> beta[M, 32], alpha[M, 32] half
// Optional FuseGates=true applies exact Sigmoid(beta) and MambaSoftplus(alpha, aLog, dtBias) after FP16 rounding.
template<int BM, int BK, int WM, int Stages, bool FuseGates>
__global__ __launch_bounds__((WM * 2 + 1) * 32)
void GdnProjAbTmaKernel(
    const __grid_constant__ CUtensorMap aMap,
    const __grid_constant__ CUtensorMap bbMap, const __grid_constant__ CUtensorMap baMap,
    const __grid_constant__ W8A16BlockScales scales,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    half *__restrict__ betaOut, half *__restrict__ alphaOut, int M, int K) {
    constexpr int AM = BM / WM / 16, AN = 4;
    struct Storage {
        alignas(128) half a[Stages][BM][BK];
        alignas(128) uint8_t b[Stages][64][BK];
        alignas(8) uint64_t full[Stages], empty[Stages];
    };
    extern __shared__ __align__(128) char storage[];
    auto &sm = *reinterpret_cast<Storage *>(storage);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.x * BM, steps = K / BK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) { mbar_init(&sm.full[s], 1); mbar_init(&sm.empty[s], WM * 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == WM * 2) {
        if (lane != 0) return;
        for (int step = 0; step < steps; ++step) {
            const int st = step % Stages, k = step * BK;
            if (step >= Stages) mbar_wait(&sm.empty[st], ((step / Stages) - 1) & 1);
            mbar_expect(&sm.full[st], BK * (BM * 2 + 64));
            tma_2d(sm.a[st], &aMap, k, m0, &sm.full[st]);
            tma_2d(sm.b[st], &bbMap, k, 0, &sm.full[st]);
            tma_2d(sm.b[st] + 32, &baMap, k, 0, &sm.full[st]);
        }
        return;
    }
    const int wm = warp / 2, wn = warp % 2;
    const int scBase = wn * 64;
    float acc[AM][AN][4]{}, blk[AM][AN][4]{};
    for (int step = 0; step < steps; ++step) {
        const int st = step % Stages;
        mbar_wait(&sm.full[st], (step / Stages) & 1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[AM][4];
#pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = (wm * AM + m) * 16 + (lane & 15);
                const int ch = (kk / 8 + (lane >> 4)) ^ ((row / (64 / BK)) & (BK / 8 - 1));
                ldsm4(af[m], sm.a[st][row] + ch * 8);
            }
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = n * 8 + (lane >> 2);
                const int chunk = (kk / 16) ^ ((col / (128 / BK)) & (BK / 16 - 1));
                const uint8_t *w = sm.b[st][wn * 32 + col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t b0 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(w));
                const uint32_t b1 = E4m3PairU32(*reinterpret_cast<const uint16_t *>(w + 8));
#pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(blk[m][n], af[m], b0, b1);
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
        if ((step + 1) % (128 / BK) == 0) {
            const float sc = scales.v[scBase + (step * BK) / 128];
#pragma unroll
            for (int m = 0; m < AM; ++m)
#pragma unroll
                for (int n = 0; n < AN; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[m][n][e] = fmaf(blk[m][n][e], sc, acc[m][n][e]);
                        blk[m][n][e] = 0.f;
                    }
        }
    }
    half *dst = (wn == 0) ? betaOut : alphaOut;
    if constexpr (FuseGates) {
        if (wn == 0) {
            const half one = __float2half(1.0f);
#pragma unroll
            for (int m = 0; m < AM; ++m)
#pragma unroll
                for (int n = 0; n < AN; ++n) {
                    const int col = n * 8 + (lane & 3) * 2;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                        if (row < M) {
                            const half x0 = __float2half_rn(acc[m][n][2 * h]);
                            const half x1 = __float2half_rn(acc[m][n][2 * h + 1]);
                            const half s0 = __hdiv(one, __hadd(one, hexp(__hneg(x0))));
                            const half s1 = __hdiv(one, __hadd(one, hexp(__hneg(x1))));
                            *reinterpret_cast<half2 *>(dst + size_t(row) * 32 + col) = __halves2half2(s0, s1);
                        }
                    }
                }
        } else {
            double negExp[AN][2];
            float dtb[AN][2];
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = n * 8 + (lane & 3) * 2;
                negExp[n][0] = -exp((double)__ldg(aLog + col));
                negExp[n][1] = -exp((double)__ldg(aLog + col + 1));
                dtb[n][0] = __ldg(dtBias + col);
                dtb[n][1] = __ldg(dtBias + col + 1);
            }
#pragma unroll
            for (int m = 0; m < AM; ++m)
#pragma unroll
                for (int n = 0; n < AN; ++n) {
                    const int col = n * 8 + (lane & 3) * 2;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                        if (row < M) {
                            const float2 a = __half22float2(__floats2half2_rn(acc[m][n][2 * h], acc[m][n][2 * h + 1]));
                            const half d0 = __float2half(negExp[n][0] * FastllmSoftplus(a.x + dtb[n][0]));
                            const half d1 = __float2half(negExp[n][1] * FastllmSoftplus(a.y + dtb[n][1]));
                            *reinterpret_cast<half2 *>(dst + size_t(row) * 32 + col) = __halves2half2(d0, d1);
                        }
                    }
                }
        }
    } else {
#pragma unroll
        for (int m = 0; m < AM; ++m)
#pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = n * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                    if (row < M)
                        *reinterpret_cast<half2 *>(dst + size_t(row) * 32 + col) =
                            __floats2half2_rn(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                }
            }
    }
}

bool EncodeTma(CUtensorMap &map, const void *ptr, uint64_t cols, uint64_t rows,
               uint32_t boxCols, uint32_t boxRows, bool fp8, CUtensorMapSwizzle swz) {
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols * (fp8 ? 1u : 2u)};
    uint32_t box[2] = {boxCols, boxRows};
    uint32_t elemStride[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                  const_cast<void *>(ptr), dims, strides, box, elemStride,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct WeightMapKey {
    const void *ptr;
    int rows, cols, boxRows;
    bool operator<(const WeightMapKey &o) const {
        if (ptr != o.ptr) return ptr < o.ptr;
        if (rows != o.rows) return rows < o.rows;
        if (cols != o.cols) return cols < o.cols;
        return boxRows < o.boxRows;
    }
};

std::mutex gW8A16Mutex;
std::map<WeightMapKey, CUtensorMap> gW8A16Maps[64];

bool GetCachedFp8WeightMap(int dev, const void *ptr, int cols, int rows, int boxRows, CUtensorMap &out) {
    std::lock_guard<std::mutex> lock(gW8A16Mutex);
    auto &cache = gW8A16Maps[dev];
    WeightMapKey key{ptr, rows, cols, boxRows};
    auto it = cache.find(key);
    if (it != cache.end()) {
        out = it->second;
        return true;
    }
    if (!EncodeTma(out, ptr, cols, rows, 64, boxRows, true, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    cache.emplace(key, out);
    return true;
}

bool LoadBlockScales(const Data &w, int outRows, int inCols, W8A16BlockScales &table, int dstOffset = 0, int maxCount = 128) {
    const size_t count = size_t((outRows + 127) / 128) * size_t(inCols / 128);
    if (w.dataType != FP8_E4M3 || w.blockM != 128 ||
        (outRows > 128 ? w.blockK != 128 : (w.blockK != 128 && w.blockK != outRows)) ||
        w.IsRepacked || FastllmCudaHasFp8MarlinLayout(w) ||
        w.scales.size() != count || int(count) > maxCount) return false;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(w.scales[i]) || w.scales[i] < 0.f) return false;
        table.v[dstOffset + i] = w.scales[i];
    }
    return true;
}

inline bool Aligned16(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool SharesStorage(const Data &a, const Data &b) {
    return &a == &b || (a.cudaData != nullptr && a.cudaData == b.cudaData);
}

} // namespace

bool TrySm120Fp8SharedExpert(const Data &activation, const Data &gateUp, const Data &down,
                             const Data &gate, Data &scalarOut, Data &out, bool fuseGateToF32) {
    if (FastllmCudaRuntimeArch() != 120 || FastllmCudaGraphIsCapturingFast()) return false;
    const auto &devices = activation.dataDeviceIds;
    if (devices.size() != 1 || devices.front() != FastllmCudaGetDevice() ||
        activation.dataType != FLOAT16 || activation.dims.size() != 2 || !DenseOn(activation, devices)) return false;
    const int dev = devices.front();
    if (dev < 0 || dev >= 64) return false;
    const int rows = activation.dims[0], width = activation.dims[1];
    if (rows < 32 || (width % 256) != 0) return false;
    if (!DenseOn(gateUp, devices) || !DenseOn(down, devices) || !DenseOn(gate, devices)) return false;
    if (gateUp.dims.size() != 2 || down.dims.size() != 2 || gate.dims != std::vector<int>{1, width}) return false;
    const int inner = down.dims[1];
    if (inner <= 0 || (inner % 128) != 0 || down.dims[0] != width ||
        gateUp.dims != std::vector<int>{2 * inner, width}) return false;
    if (!Aligned16(activation.cudaData) || !Aligned16(gateUp.cudaData) || !Aligned16(down.cudaData) ||
        (reinterpret_cast<uintptr_t>(gate.cudaData) & 7u) != 0u) return false;

    const DataType expectedOutType = fuseGateToF32 ? FLOAT32 : FLOAT16;
    if (scalarOut.dataType != FLOAT16 || !DenseOn(scalarOut, devices) || scalarOut.dims != std::vector<int>{rows, 1} ||
        out.dataType != expectedOutType || !DenseOn(out, devices) || out.dims != std::vector<int>{rows, width} ||
        !Aligned16(out.cudaData)) return false;

    W8A16BlockScales scGate{}, scGateUp{}, scDown{};
    if (!LoadBlockScales(gate, 1, width, scGate) ||
        !LoadBlockScales(gateUp, 2 * inner, width, scGateUp) ||
        !LoadBlockScales(down, width, inner, scDown)) return false;

    Data hidden;
    if (!PrepareOutput(hidden, FLOAT16, {rows, inner}, dev) || !Aligned16(hidden.cudaData)) return false;

    CUtensorMap aMapGU{}, bMapGU{}, aMapDn{}, bMapDn{};
    if (!EncodeTma(aMapGU, activation.cudaData, width, rows, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !GetCachedFp8WeightMap(dev, gateUp.cudaData, width, 2 * inner, 32, bMapGU) ||
        !EncodeTma(aMapDn, hidden.cudaData, inner, rows, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !GetCachedFp8WeightMap(dev, down.cudaData, inner, width, 64, bMapDn)) return false;

    cudaStream_t stream = cudaStreamPerThread;
    constexpr int smGU = (2 * 64 * (64 * 2 + 64) + 32 + 127) / 128 * 128;
    static_assert(smGU <= 48 * 1024);
    SharedGateUpSwigluTmaKernel<64, 32, 64, 2, 2, 2, 3><<<dim3(inner / 32, (rows + 63) / 64), 160, smGU, stream>>>(
        aMapGU, bMapGU, scGateUp, static_cast<half *>(hidden.cudaData), rows, inner, width);

    LaunchW8A16Pdl(Fp8GemvN1Kernel, dim3((rows + 3) / 4), dim3(128), 0, stream, true,
        static_cast<const half *>(activation.cudaData),
        static_cast<const uint8_t *>(gate.cudaData),
        scGate, static_cast<half *>(scalarOut.cudaData), rows, width, true);

    constexpr int smDn = (2 * 64 * (64 * 2 + 64) + 32 + 127) / 128 * 128;
    static_assert(smDn >= 64 * 64 * sizeof(float) && smDn <= 48 * 1024);
    if (fuseGateToF32) {
        LaunchW8A16Pdl(SharedDownTmaKernel<64, 64, 64, 2, 2, 2, true>,
            dim3(width / 64, (rows + 63) / 64), dim3(160), smDn, stream, true,
            aMapDn, bMapDn, scDown, static_cast<const half *>(scalarOut.cudaData), out.cudaData, rows, width, inner);
    } else {
        LaunchW8A16Pdl(SharedDownTmaKernel<64, 64, 64, 2, 2, 2, false>,
            dim3(width / 64, (rows + 63) / 64), dim3(160), smDn, stream, true,
            aMapDn, bMapDn, scDown, static_cast<const half *>(nullptr), out.cudaData, rows, width, inner);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool TrySm120Fp8GdnProjAb(const Data &input, const Data &betaWeight, const Data &alphaWeight,
                          Data &betaOut, Data &alphaOut,
                          const Data *aLog, const Data *dtBias, bool *fusedGatesDone) {
    if (fusedGatesDone) *fusedGatesDone = false;
    if (FastllmCudaRuntimeArch() != 120 ||
        (FastllmCudaGraphIsCapturingFast() && !FastllmCudaGraphMemoryPoolActive())) return false;
    const auto &devices = input.dataDeviceIds;
    if (devices.size() != 1 || devices.front() != FastllmCudaGetDevice() ||
        input.dataType != FLOAT16 || input.dims.size() < 2 || !DenseOn(input, devices)) return false;
    const int dev = devices.front();
    if (dev < 0 || dev >= 64) return false;
    const int width = input.dims.back();
    const uint64_t rows64 = input.Count(0) / width;
    if (rows64 < 32 || rows64 > 65535 || (width % 128) != 0) return false;
    const int rows = static_cast<int>(rows64);
    if (!DenseOn(betaWeight, devices) || !DenseOn(alphaWeight, devices)) return false;
    if (betaWeight.dims != std::vector<int>{32, width} || alphaWeight.dims != std::vector<int>{32, width}) return false;
    if (!Aligned16(input.cudaData) || !Aligned16(betaWeight.cudaData) || !Aligned16(alphaWeight.cudaData)) return false;
    if (betaOut.isFake || betaOut.multiDeviceData || alphaOut.isFake || alphaOut.multiDeviceData ||
        &betaOut == &alphaOut || SharesStorage(betaOut, alphaOut)) return false;
    for (const Data *out : {&betaOut, &alphaOut}) {
        for (const Data *in : {&input, &betaWeight, &alphaWeight}) {
            if (SharesStorage(*out, *in)) return false;
        }
    }

    W8A16BlockScales scales{};
    if (!LoadBlockScales(betaWeight, 32, width, scales, 0, 64) ||
        !LoadBlockScales(alphaWeight, 32, width, scales, 64, 64)) return false;

    auto outDims = input.dims;
    outDims.back() = 32;
    CudaDeviceScope scope(devices);
    if (!PrepareOutput(betaOut, FLOAT16, outDims, dev) || !PrepareOutput(alphaOut, FLOAT16, outDims, dev)) return false;

    CUtensorMap aMap{}, bbMap{}, baMap{};
    if (!EncodeTma(aMap, input.cudaData, width, rows, 64, 64, false, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !GetCachedFp8WeightMap(dev, betaWeight.cudaData, width, 32, 32, bbMap) ||
        !GetCachedFp8WeightMap(dev, alphaWeight.cudaData, width, 32, 32, baMap)) return false;

    constexpr int smBytes = (3 * 64 * (64 * 2 + 64) + 48 + 127) / 128 * 128;
    static_assert(smBytes <= 48 * 1024);
    const bool fuseGates = (aLog && dtBias && fusedGatesDone &&
                            aLog->dataType == FLOAT32 && dtBias->dataType == FLOAT32 &&
                            DenseOn(*aLog, devices) && DenseOn(*dtBias, devices) &&
                            aLog->Count(0) == 32 && dtBias->Count(0) == 32);
    if (fuseGates) {
        GdnProjAbTmaKernel<64, 64, 2, 3, true><<<(rows + 63) / 64, 160, smBytes, cudaStreamPerThread>>>(
            aMap, bbMap, baMap, scales,
            static_cast<const float *>(aLog->cudaData), static_cast<const float *>(dtBias->cudaData),
            static_cast<half *>(betaOut.cudaData), static_cast<half *>(alphaOut.cudaData), rows, width);
        if (cudaPeekAtLastError() == cudaSuccess) {
            *fusedGatesDone = true;
            return true;
        }
        return false;
    }
    GdnProjAbTmaKernel<64, 64, 2, 3, false><<<(rows + 63) / 64, 160, smBytes, cudaStreamPerThread>>>(
        aMap, bbMap, baMap, scales, nullptr, nullptr,
        static_cast<half *>(betaOut.cudaData), static_cast<half *>(alphaOut.cudaData), rows, width);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace fastllm::qwen4
