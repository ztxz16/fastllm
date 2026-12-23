// Block-128 FP8 linear operators for SM75+:
// - FP32 input/output Linear with exact activation fragments and a scalar fallback
// - Linear -> Add (single kernel, FP16 + SM80+ BF16, row-major & Marlin)
// - Linear -> SwiGLU (single kernel, FP16 + SM80+ BF16, row-major & Marlin)
// - SwiGLU -> Linear (+ optional residual Add) (single kernel for n<=32, L2-tiled for n>32)
// - RMSNorm -> Linear (+ optional norm materialization) (zero-[n,m] scratch when !Materialize & n<=64)
// - RMSNormSmallLinear for block-128 FP8 weights (single kernel preserving norm output y + linear o)
// - GDN OutputGate (head-major 128-ch RMSNorm+SiLU) -> Linear (+ optional residual Add)
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "fastllm-fp8-float-tile.cuh"
#include "../fastllm-split-workspace.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace fastllm {
namespace {

using namespace fastllm::fp8_fused;

template <typename T>
__device__ __forceinline__ float ToFloatElem(T v) {
    if constexpr (std::is_same_v<T, half>) {
        return __half2float(v);
    } else {
        const uint16_t bits = *reinterpret_cast<const uint16_t *>(&v);
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    }
}

template <typename T>
__device__ __forceinline__ T FromFloatElem(float v) {
    if constexpr (std::is_same_v<T, half>) {
        return __float2half_rn(v);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __float2bfloat16_rn(v);
#else
        uint32_t bits = __float_as_uint(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
        return *reinterpret_cast<const __nv_bfloat16 *>(&bf);
#endif
    }
}

template <typename T>
__device__ __forceinline__ uint32_t Pack2FromFloats(float a, float b) {
    if constexpr (std::is_same_v<T, half>) {
        const half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
#else
        const T lo = FromFloatElem<T>(a);
        const T hi = FromFloatElem<T>(b);
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(&lo)) |
               (static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(&hi)) << 16);
#endif
    }
}

template <typename T>
__device__ __forceinline__ float2 Unpack2ToFloats(uint32_t raw) {
    if constexpr (std::is_same_v<T, half>) {
        return __half22float2(*reinterpret_cast<const half2 *>(&raw));
    } else {
        return make_float2(
            __uint_as_float((raw & 0xFFFFu) << 16),
            __uint_as_float(raw & 0xFFFF0000u));
    }
}

static inline bool Fp8FusedImageSupportsDtype(DataType dtype) {
    return (dtype == DataType::FLOAT16 || dtype == DataType::BFLOAT16) &&
           Fp8FusedImageSupports(dtype == DataType::BFLOAT16 ? 80 : 75);
}

struct ScratchGuard {
    void *ptr = nullptr;
    ~ScratchGuard() {
        if (ptr) FastllmCudaFree(ptr);
    }
};

// Core Kernel 1: Portable Block-128 FP8 Linear (+ optional bias, + optional Add)
template <typename T, int KW, int MTiles, int SubsW, bool IsMarlin>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8Block128LinearKernel(
    const T *__restrict__ x,
    const void *__restrict__ wPtr,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ output,
    int n, int m, int k, int blockK, bool addResidual)
{
    constexpr bool IsBf16 = std::is_same_v<T, __nv_bfloat16>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IsBf16 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        const int rowBase = blockIdx.x * (MTiles * 8);
        const int baseRow = blockIdx.y * (SubsW * 16);
        if (baseRow >= k || rowBase >= n) return;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int offset = t * 16;

        const int numKBlocks = m >> 7;
        const float scaleMult = IsBf16 ? 1.0f : Fp8HalfScaleMultiplier();

        int tok[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            tok[mt] = min(rowBase + mt * 8 + g, n - 1);
        }

        const int scaleRowOff = (baseRow / blockK) * numKBlocks;
        float sum[SubsW][MTiles][4]{};

        if constexpr (IsMarlin) {
            const uint32_t *wMarlin = static_cast<const uint32_t *>(wPtr);
            const int nTiles = k >> 6;
            const int nTile = baseRow >> 6;
            const int subBase = (baseRow >> 4) & 3;
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[SubsW][MTiles][4]{};
                if constexpr (IsBf16) {
                    DotMarlinBlock128Bf16<MTiles, SubsW>(
                        wMarlin, nTiles, nTile, subBase, x, tok, m, kb, g, t, acc);
                } else {
                    DotMarlinBlock128Half<half, MTiles, SubsW>(
                        wMarlin, nTiles, nTile, subBase, x, tok, m, kb, g, t, acc);
                }
#pragma unroll
                for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                    }
                }
            }
        } else {
            const uint8_t *weight = static_cast<const uint8_t *>(wPtr);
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
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[SubsW][MTiles][4]{};
                if constexpr (IsBf16) {
                    DotRowMajorBlock128Bf16<MTiles, SubsW>(
                        w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
                } else {
                    DotRowMajorBlock128Half<half, MTiles, SubsW>(
                        w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
                }
#pragma unroll
                for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                    }
                }
            }
        }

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
                const int feat0 = baseRow + s * 16 + g;
                const int feat1 = feat0 + 8;
                if (feat0 >= k) continue;
                float4 v = scratch[s][lm][0][lane];
#pragma unroll
                for (int w = 1; w < KW; ++w) {
                    const float4 tmp = scratch[s][lm][w][lane];
                    v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
                }
                if (bias != nullptr) {
                    const float b0 = __ldg(bias + feat0);
                    v.x += b0; v.y += b0;
                    if (feat1 < k) {
                        const float b1 = __ldg(bias + feat1);
                        v.z += b1; v.w += b1;
                    }
                }
                const int token0 = rowBase + mt * 8 + t * 2;
                auto emit = [&](int tokIdx, float a, float b) {
                    T *dst = output + size_t(tokIdx) * k;
                    if (addResidual) {
                        dst[feat0] = FromFloatElem<T>(ToFloatElem<T>(dst[feat0]) + a);
                        if (feat1 < k) dst[feat1] = FromFloatElem<T>(ToFloatElem<T>(dst[feat1]) + b);
                    } else {
                        dst[feat0] = FromFloatElem<T>(a);
                        if (feat1 < k) dst[feat1] = FromFloatElem<T>(b);
                    }
                };
                if (token0 < n) emit(token0, v.x, v.z);
                if (token0 + 1 < n) emit(token0 + 1, v.y, v.w);
            }
        }
    }
#else
    (void)x; (void)wPtr; (void)scales; (void)bias; (void)output;
    (void)n; (void)m; (void)k; (void)blockK; (void)addResidual;
#endif
}

template <typename T>
static bool LaunchBlock128Linear(
    const T *x, const void *wPtr, const float *scales, const float *bias,
    T *output, int n, int m, int k, int blockK, bool isMarlin, bool addResidual, cudaStream_t stream)
{
    auto launch = [&](auto mtTag, auto subsTag, auto marlinTag) -> bool {
        constexpr int KW = 4;
        constexpr int MT = decltype(mtTag)::value;
        constexpr int SW = decltype(subsTag)::value;
        constexpr bool HM = decltype(marlinTag)::value;
        const int numTiles = (k + SW * 16 - 1) / (SW * 16);
        if (numTiles <= 0 || numTiles > 65535) return false;
        const dim3 grid((n + MT * 8 - 1) / (MT * 8), numTiles);
        Fp8Block128LinearKernel<T, KW, MT, SW, HM><<<grid, KW * 32, 0, stream>>>(
            x, wPtr, scales, bias, output, n, m, k, blockK, addResidual);
        return cudaGetLastError() == cudaSuccess;
    };
    auto dMarlin = [&](auto mtTag, auto subsTag) -> bool {
        if (isMarlin) return launch(mtTag, subsTag, std::true_type{});
        return launch(mtTag, subsTag, std::false_type{});
    };
    auto dSubs = [&](auto mtTag) -> bool {
        const bool canSubs2 = ((k % 32) == 0 && (blockK % 32) == 0 && (k / 32) >= 32);
        if (canSubs2) return dMarlin(mtTag, std::integral_constant<int, 2>{});
        return dMarlin(mtTag, std::integral_constant<int, 1>{});
    };
    if (n <= 8) return dSubs(std::integral_constant<int, 1>{});
    if (n <= 16) return dSubs(std::integral_constant<int, 2>{});
    return dSubs(std::integral_constant<int, 4>{});
}

template<int Rows, bool Marlin>
__global__ void BlockFp8FloatLinear(const float *input, FloatProjectionWeight w, const float *bias,
                                    float *output, int n) {
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    if (col >= w.columns) return;
    const int row = blockIdx.y * Rows;
    const int count = min(Rows, n - row);
    float sum[Rows]{};
    FloatWarpProjection<Rows, Marlin>(w, input + size_t(row) * w.inner, col, count, sum);
    if ((threadIdx.x & 31) == 0) {
        const float b = bias ? bias[col] : 0.f;
        for (int r = 0; r < count; ++r) output[size_t(row + r) * w.columns + col] = sum[r] + b;
    }
}

// Decompose the K dimension into the same four ordered sums as the decode kernel.
// Consecutive CTAs cover nearby tokens for a small stripe of gate/up rows, so
// the FP8 weights stay resident in L2 across token tiles.
__global__ __launch_bounds__(128, 2) void Fp8GateUpPrefill(
        const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ w,
        const float *__restrict__ scales, __nv_bfloat16 *__restrict__ out,
        int rows, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MT = 4, NT = 4, Group = 8;
    constexpr int width = 6656;
    constexpr int blocks = width / 128;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int col = (blockIdx.y * Group + blockIdx.x % Group) * (NT * 8);
    const int row = blockIdx.x / Group * (MT * 8);
    const int c = lane / 4, t = lane % 4;
    const uint8_t *gate[NT], *up[NT];
    bool valid[NT];
    int tok[MT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        valid[j] = true;
        gate[j] = w + (col + j * 8 + c) * width;
        up[j] = gate[j] + inter * width;
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) tok[i] = min(row + i * 8 + c, rows - 1);
    float sum[NT][MT][4] = {};
    const float *sc = scales + (col / 128) * blocks;
#pragma unroll 1
    for (int k = warp; k < blocks; k += 4) {
        const float sg = sc[k], su = sc[k + (inter / 128) * blocks];
        float acc[NT][MT][4] = {};
        DotRowMajorBlock128Bf16<MT, NT, true>(gate, up, valid, valid, x, tok, width, k * 128, t * 16, acc);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    sum[j][i][q] = fmaf(acc[j][i][q], q < 2 ? sg : su, sum[j][i][q]);
            }
        }
    }
    __shared__ float4 scratch[NT * MT][4][32];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const auto &a = sum[j][i];
            scratch[j * MT + i][warp][lane] = {a[0], a[1], a[2], a[3]};
        }
    }
    __syncthreads();
    for (int tile = warp; tile < NT * MT; tile += 4) {
        float4 v = scratch[tile][0][lane];
#pragma unroll
        for (int r = 1; r < 4; ++r) {
            float4 a = scratch[tile][r][lane];
            v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
        }
        int i = row + tile % MT * 8 + 2 * t;
        int j = col + tile / MT * 8 + c;
        if (i < rows) out[size_t(i) * inter + j] = __float2bfloat16_rn((v.x / (1.f + expf(-v.x))) * v.z);
        if (i + 1 < rows) out[size_t(i + 1) * inter + j] = __float2bfloat16_rn((v.y / (1.f + expf(-v.y))) * v.w);
    }
#endif
}

#if !defined(USE_ROCM) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
__device__ __forceinline__ uint32_t Fp8TmaDecodeHmul(uint32_t raw, int shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t lanes = __byte_perm(raw, 0u, shift == 0 ? 0x4140u : 0x4342u);
    uint32_t b = ((lanes & 0x007F007Fu) << 4) | ((lanes & 0x00800080u) << 8);
    constexpr uint32_t kScale = 0x7B807B80u;
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(b), "r"(kScale));
    return out;
#else
    (void)raw; (void)shift;
    return 0;
#endif
}

__device__ __forceinline__ uint32_t Fp8TmaPackFp8x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
    return 0;
#endif
}

__device__ __forceinline__ void Fp8TmaMbarInit(uint64_t *bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
#else
    (void)bar; (void)count;
#endif
}

__device__ __forceinline__ void Fp8TmaMbarExpectTx(uint64_t *bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
#else
    (void)bar; (void)bytes;
#endif
}

__device__ __forceinline__ void Fp8TmaMbarArrive(uint64_t *bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
#else
    (void)bar;
#endif
}

__device__ __forceinline__ void Fp8TmaMbarWait(uint64_t *bar, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n\t"
        :: "r"(addr), "r"(phase) : "memory");
#else
    (void)bar; (void)phase;
#endif
}

__device__ __forceinline__ void Fp8TmaLoad2d(void *dst, const CUtensorMap *tmap, uint64_t *bar, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t dAddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t bAddr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];"
        :: "r"(dAddr), "l"(tmap), "r"(bAddr), "r"(c0), "r"(c1) : "memory");
#else
    (void)dst; (void)tmap; (void)bar; (void)c0; (void)c1;
#endif
}

__device__ __forceinline__ int Fp8TmaMapKb4(int linKb) {
    int r = linKb / 13;
    int j = linKb - r * 13;
    return r + j * 4;
}

__device__ __forceinline__ int Fp8TmaMapStage4(int s) {
    return (Fp8TmaMapKb4(s >> 1) << 1) | (s & 1);
}

__device__ __forceinline__ void Fp8TmaStoreLocalF4(float4 *ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_local(ptr));
    asm volatile("st.local.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float4 Fp8TmaLoadLocalF4(const float4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_local(ptr));
    float4 v;
    asm volatile("ld.local.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

// SM120 4-stage zero-syncthreads TMA 64x128 GateUp + SwiGLU kernel (K=6656, BN=128).
// Preserves exact W8A16 BF16 activation precision, FP32 block-128 weight scaling,
// and the exact 4-way K-split accumulation order of Fp8GateUpPrefill / decode.
// When FUSE_FP8_QUANT is true, directly emits bit-exact CUTLASS block-128 FP8 + scales.
template<bool FUSE_FP8_QUANT>
__global__ __launch_bounds__(256, 1)
void Fp8GateUpTma64x128S4Kernel(
        const __grid_constant__ CUtensorMap tmapX,
        const __grid_constant__ CUtensorMap tmapW,
        const float *__restrict__ scales,
        __nv_bfloat16 *__restrict__ outBf16,
        uint8_t *__restrict__ outFp8,
        float *__restrict__ outScales,
        int rows, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int K = 6656, K_BLOCKS = K / 128, K_STAGES = K / 64;
    constexpr int BM = 64, BN = 128, BK = 64, MT = 8, STAGES = 4, SWIZZLE_G = 4;
    constexpr int X_BYTES = BM * BK * 2;
    constexpr int W_BYTES = BN * BK;
    constexpr int STAGE_BYTES = X_BYTES + 2 * W_BYTES;

    extern __shared__ uint8_t smem[];
    uint64_t *bars = reinterpret_cast<uint64_t *>(smem + STAGES * STAGE_BYTES);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = lane >> 2, t = lane & 3;
    const int warpColBase = warp * 16;

    const int tilesM = (rows + BM - 1) / BM;
    const int tilesN = inter / BN;
    const int groupTiles = tilesM * SWIZZLE_G;
    const int swGroup = blockIdx.x / groupTiles;
    const int rem = blockIdx.x - swGroup * groupTiles;
    const int nWidth = min(SWIZZLE_G, tilesN - swGroup * SWIZZLE_G);
    const int tileM = rem / nWidth;
    const int tileN = swGroup * SWIZZLE_G + (rem - tileM * nWidth);
    const int rowBase = tileM * BM;
    const int colBase = tileN * BN;

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            Fp8TmaMbarInit(&bars[s], 1);
            Fp8TmaMbarInit(&bars[STAGES + s], 8);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issueStage = [&](int stIdx, int linStage) {
        const int kOff = Fp8TmaMapStage4(linStage) * BK;
        uint8_t *dstX = smem + stIdx * STAGE_BYTES;
        uint8_t *dstWg = dstX + X_BYTES;
        uint8_t *dstWu = dstWg + W_BYTES;
        Fp8TmaMbarExpectTx(&bars[stIdx], STAGE_BYTES);
        Fp8TmaLoad2d(dstX, &tmapX, &bars[stIdx], kOff, rowBase);
        Fp8TmaLoad2d(dstWg, &tmapW, &bars[stIdx], kOff, colBase);
        Fp8TmaLoad2d(dstWu, &tmapW, &bars[stIdx], kOff, inter + colBase);
    };

    if (tid == 0) {
        issueStage(0, 0);
        issueStage(1, 1);
        issueStage(2, 2);
    }

    const uint32_t xBase0 = (c << 7) + (((t << 1) ^ c) << 4);
    const int wRow0 = warpColBase + c;
    const uint32_t wOff0 = (wRow0 << 6) + ((t ^ ((wRow0 >> 1) & 3)) << 4);
    const uint32_t wOff1 = ((wRow0 + 8) << 6) + ((t ^ (((wRow0 + 8) >> 1) & 3)) << 4);

    float4 totalBuf[2 * MT];
    float sumG[MT][4] = {}, sumU[MT][4] = {};
    const float *scBase = scales + size_t(colBase >> 7) * K_BLOCKS;
    const int upScaleOff = (inter >> 7) * K_BLOCKS;
    uint32_t phFull = 0, phEmpty = 0;

    auto runStage = [&](int stIdx, int linStage, float (&accG)[MT][4], float (&accU)[MT][4]) {
        Fp8TmaMbarWait(&bars[stIdx], (phFull >> stIdx) & 1u);
        phFull ^= (1u << stIdx);

        if (tid == 0) {
            const int nextStage = linStage + 3;
            if (nextStage < K_STAGES) {
                const int nextSlot = (stIdx + 3) & 3;
                if (nextStage >= 4) {
                    Fp8TmaMbarWait(&bars[STAGES + nextSlot], (phEmpty >> nextSlot) & 1u);
                    phEmpty ^= (1u << nextSlot);
                }
                issueStage(nextSlot, nextStage);
            }
        }

        const uint8_t *curX = smem + stIdx * STAGE_BYTES;
        const uint8_t *curWg = curX + X_BYTES, *curWu = curWg + W_BYTES;

        uint4 wg0 = *reinterpret_cast<const uint4 *>(curWg + wOff0);
        uint4 wg1 = *reinterpret_cast<const uint4 *>(curWg + wOff1);
        uint4 wu0 = *reinterpret_cast<const uint4 *>(curWu + wOff0);
        uint4 wu1 = *reinterpret_cast<const uint4 *>(curWu + wOff1);

#pragma unroll
        for (int halfK = 0; halfK < 2; ++halfK) {
            const uint32_t xb = xBase0 ^ (halfK * 16);
            uint4 xv[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                xv[mt] = *reinterpret_cast<const uint4 *>(curX + xb + mt * 1024);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = halfK * 2 + q;
                const uint32_t g0 = (p == 0) ? wg0.x : (p == 1 ? wg0.y : (p == 2 ? wg0.z : wg0.w));
                const uint32_t g1 = (p == 0) ? wg1.x : (p == 1 ? wg1.y : (p == 2 ? wg1.z : wg1.w));
                const uint32_t u0 = (p == 0) ? wu0.x : (p == 1 ? wu0.y : (p == 2 ? wu0.z : wu0.w));
                const uint32_t u1 = (p == 0) ? wu1.x : (p == 1 ? wu1.y : (p == 2 ? wu1.z : wu1.w));
                const uint32_t wfg[4] = {
                    Fp8TmaDecodeHmul(g0, 0), Fp8TmaDecodeHmul(g1, 0),
                    Fp8TmaDecodeHmul(g0, 16), Fp8TmaDecodeHmul(g1, 16)
                };
                const uint32_t wfu[4] = {
                    Fp8TmaDecodeHmul(u0, 0), Fp8TmaDecodeHmul(u1, 0),
                    Fp8TmaDecodeHmul(u0, 16), Fp8TmaDecodeHmul(u1, 16)
                };
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t x0 = (q == 0) ? xv[mt].x : xv[mt].z;
                    const uint32_t x1 = (q == 0) ? xv[mt].y : xv[mt].w;
                    MmaBf16F32(accG[mt], wfg, x0, x1);
                    MmaBf16F32(accU[mt], wfu, x0, x1);
                }
            }
        }
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (lane == 0) Fp8TmaMbarArrive(&bars[STAGES + stIdx]);
    };

    auto flushSum = [&](bool isFirst) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float4 g = {sumG[mt][0], sumG[mt][1], sumG[mt][2], sumG[mt][3]};
            float4 u = {sumU[mt][0], sumU[mt][1], sumU[mt][2], sumU[mt][3]};
            if (!isFirst) {
                float4 prevG = Fp8TmaLoadLocalF4(&totalBuf[mt]);
                float4 prevU = Fp8TmaLoadLocalF4(&totalBuf[MT + mt]);
                g.x = prevG.x + g.x; g.y = prevG.y + g.y; g.z = prevG.z + g.z; g.w = prevG.w + g.w;
                u.x = prevU.x + u.x; u.y = prevU.y + u.y; u.z = prevU.z + u.z; u.w = prevU.w + u.w;
            }
            Fp8TmaStoreLocalF4(&totalBuf[mt], g);
            Fp8TmaStoreLocalF4(&totalBuf[MT + mt], u);
            sumG[mt][0] = sumG[mt][1] = sumG[mt][2] = sumG[mt][3] = 0.f;
            sumU[mt][0] = sumU[mt][1] = sumU[mt][2] = sumU[mt][3] = 0.f;
        }
    };

#pragma unroll 1
    for (int linKb = 0; linKb < K_BLOCKS; linKb += 2) {
        {
            const int physKb = Fp8TmaMapKb4(linKb);
            const float sg = __ldg(scBase + physKb), su = __ldg(scBase + upScaleOff + physKb);
            float accG[MT][4] = {}, accU[MT][4] = {};
            runStage(0, linKb * 2 + 0, accG, accU);
            runStage(1, linKb * 2 + 1, accG, accU);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sumG[mt][q] = fmaf(accG[mt][q], sg, sumG[mt][q]);
                    sumU[mt][q] = fmaf(accU[mt][q], su, sumU[mt][q]);
                }
            if (linKb == 12 || linKb == 38) flushSum(linKb == 12);
        }
        {
            const int physKb = Fp8TmaMapKb4(linKb + 1);
            const float sg = __ldg(scBase + physKb), su = __ldg(scBase + upScaleOff + physKb);
            float accG[MT][4] = {}, accU[MT][4] = {};
            runStage(2, linKb * 2 + 2, accG, accU);
            runStage(3, linKb * 2 + 3, accG, accU);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sumG[mt][q] = fmaf(accG[mt][q], sg, sumG[mt][q]);
                    sumU[mt][q] = fmaf(accU[mt][q], su, sumU[mt][q]);
                }
            if (linKb == 24) flushSum(false);
        }
    }

    __syncthreads();
    constexpr int EPI_STRIDE = 136;
    __nv_bfloat16 *epi = reinterpret_cast<__nv_bfloat16 *>(smem);
    const int lc0 = warpColBase + c, lc1 = lc0 + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = mt * 8 + 2 * t;
        float4 pg = Fp8TmaLoadLocalF4(&totalBuf[mt]);
        float4 pu = Fp8TmaLoadLocalF4(&totalBuf[MT + mt]);
        float g0 = pg.x + sumG[mt][0], u0 = pu.x + sumU[mt][0];
        float g1 = pg.y + sumG[mt][1], u1 = pu.y + sumU[mt][1];
        float g2 = pg.z + sumG[mt][2], u2 = pu.z + sumU[mt][2];
        float g3 = pg.w + sumG[mt][3], u3 = pu.w + sumU[mt][3];
        epi[lr0 * EPI_STRIDE + lc0]       = __float2bfloat16_rn((g0 / (1.f + expf(-g0))) * u0);
        epi[lr0 * EPI_STRIDE + lc1]       = __float2bfloat16_rn((g2 / (1.f + expf(-g2))) * u2);
        epi[(lr0 + 1) * EPI_STRIDE + lc0] = __float2bfloat16_rn((g1 / (1.f + expf(-g1))) * u1);
        epi[(lr0 + 1) * EPI_STRIDE + lc1] = __float2bfloat16_rn((g3 / (1.f + expf(-g3))) * u3);
    }
    __syncthreads();

    if constexpr (FUSE_FP8_QUANT) {
        const int qGroup = colBase >> 7;
#pragma unroll
        for (int dr = 0; dr < 8; ++dr) {
            const int lr = warp * 8 + dr, gr = rowBase + lr;
            if (gr >= rows) continue;
            uint2 packed = *reinterpret_cast<const uint2 *>(epi + lr * EPI_STRIDE + lane * 4);
            float v0 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(packed.x & 0xffffu)));
            float v1 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(packed.x >> 16)));
            float v2 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(packed.y & 0xffffu)));
            float v3 = __bfloat162float(__ushort_as_bfloat16((uint16_t)(packed.y >> 16)));
            float maxAbs = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffffu, maxAbs, off));
            maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
            float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
            if (lane == 0) outScales[size_t(qGroup) * rows + gr] = scale;
            float inv = 1.0f / scale;
            reinterpret_cast<uint32_t *>(outFp8 + size_t(gr) * inter + colBase)[lane] =
                Fp8TmaPackFp8x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
        }
    } else {
#pragma unroll
        for (int idx = tid; idx < BM * 16; idx += 256) {
            const int r = idx >> 4, ch = idx & 15;
            if (rowBase + r < rows)
                *reinterpret_cast<uint4 *>(outBf16 + size_t(rowBase + r) * inter + colBase + ch * 8) =
                    *reinterpret_cast<const uint4 *>(epi + r * EPI_STRIDE + ch * 8);
        }
    }
#else
    (void)tmapX; (void)tmapW; (void)scales; (void)outBf16; (void)outFp8; (void)outScales;
    (void)rows; (void)inter;
#endif
}

template<bool FUSE_FP8_QUANT>
static bool LaunchFp8GateUpTma64x128S4(
        int device, const void *xPtr, const void *wPtr, const float *scales,
        __nv_bfloat16 *outBf16, uint8_t *outFp8, float *outScales,
        int rows, int inter, cudaStream_t stream) {
    constexpr int K = 6656;
    constexpr int smemBytes = 4 * 24576 + 64;
    if (device < 0 || device >= 64) return false;
    static std::atomic<uint64_t> sConfiguredMask{0};
    const uint64_t bit = uint64_t(1) << device;
    if ((sConfiguredMask.load(std::memory_order_acquire) & bit) == 0) {
        if (cudaFuncSetAttribute(Fp8GateUpTma64x128S4Kernel<FUSE_FP8_QUANT>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes) != cudaSuccess) {
            return false;
        }
        sConfiguredMask.fetch_or(bit, std::memory_order_release);
    }
    CUtensorMap tmapX, tmapW;
    cuuint64_t gDimX[2] = {uint64_t(K), uint64_t(rows)};
    cuuint64_t gStrX[1] = {uint64_t(K) * 2};
    cuuint32_t bDimX[2] = {64, 64};
    cuuint32_t eStr[2] = {1, 1};
    if (cuTensorMapEncodeTiled(&tmapX, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(xPtr),
            gDimX, gStrX, bDimX, eStr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    cuuint64_t gDimW[2] = {uint64_t(K), uint64_t(2) * uint64_t(inter)};
    cuuint64_t gStrW[1] = {uint64_t(K)};
    cuuint32_t bDimW[2] = {64, 128};
    if (cuTensorMapEncodeTiled(&tmapW, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(wPtr),
            gDimW, gStrW, bDimW, eStr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    const int gridN = ((rows + 63) / 64) * (inter / 128);
    Fp8GateUpTma64x128S4Kernel<FUSE_FP8_QUANT><<<gridN, 256, smemBytes, stream>>>(
        tmapX, tmapW, scales, outBf16, outFp8, outScales, rows, inter);
    return cudaGetLastError() == cudaSuccess;
}

__device__ __forceinline__ uint4 Fp8DecodeLdCsU4(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4 *>(p);
#endif
}

__device__ __forceinline__ float2 Fp8DecodeHmulFloat2(uint32_t raw, int shift) {
    uint32_t bf = Fp8TmaDecodeHmul(raw, shift);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bf));
}

// SM120 128-bit .cs prefetched BF16xFP8 GateUp+SwiGLU decode kernel for B=1,2,4.
template<int B>
__global__ __launch_bounds__(128, 4)
void Fp8GateUpDecodeSimt128CsKernel(
        const __nv_bfloat16 *__restrict__ x,
        const uint8_t *__restrict__ w,
        const float *__restrict__ scales,
        __nv_bfloat16 *__restrict__ outBf16,
        int K, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int baseCol = blockIdx.x * 4;
    if (baseCol >= inter) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const int col = baseCol + sg;
    const int numKBlocks = K >> 7;
    const uint8_t *wG = w + size_t(col) * K;
    const uint8_t *wU = w + size_t(inter + col) * K;
    const float *sG = scales + size_t(col >> 7) * numKBlocks;
    const float *sU = scales + size_t((inter + col) >> 7) * numKBlocks;

    float sumG[B] = {}, sumU[B] = {};
    int kOff0 = warp * 128 + sl * 16;
    uint4 wgCur = Fp8DecodeLdCsU4(wG + kOff0);
    uint4 wuCur = Fp8DecodeLdCsU4(wU + kOff0);
    float scGCur = __ldg(sG + warp);
    float scUCur = __ldg(sU + warp);

#pragma unroll 1
    for (int kb = warp; kb < numKBlocks; kb += 4) {
        const int nextKb = kb + 4;
        uint4 wgNext, wuNext;
        float scGNext = 0.f, scUNext = 0.f;
        if (nextKb < numKBlocks) {
            int kOffN = nextKb * 128 + sl * 16;
            wgNext = Fp8DecodeLdCsU4(wG + kOffN);
            wuNext = Fp8DecodeLdCsU4(wU + kOffN);
            scGNext = __ldg(sG + nextKb);
            scUNext = __ldg(sU + nextKb);
        }
        const int kOff = kb * 128 + sl * 16;
        float2 g0 = Fp8DecodeHmulFloat2(wgCur.x, 0), g1 = Fp8DecodeHmulFloat2(wgCur.x, 16);
        float2 g2 = Fp8DecodeHmulFloat2(wgCur.y, 0), g3 = Fp8DecodeHmulFloat2(wgCur.y, 16);
        float2 g4 = Fp8DecodeHmulFloat2(wgCur.z, 0), g5 = Fp8DecodeHmulFloat2(wgCur.z, 16);
        float2 g6 = Fp8DecodeHmulFloat2(wgCur.w, 0), g7 = Fp8DecodeHmulFloat2(wgCur.w, 16);
        float2 u0 = Fp8DecodeHmulFloat2(wuCur.x, 0), u1 = Fp8DecodeHmulFloat2(wuCur.x, 16);
        float2 u2 = Fp8DecodeHmulFloat2(wuCur.y, 0), u3 = Fp8DecodeHmulFloat2(wuCur.y, 16);
        float2 u4 = Fp8DecodeHmulFloat2(wuCur.z, 0), u5 = Fp8DecodeHmulFloat2(wuCur.z, 16);
        float2 u6 = Fp8DecodeHmulFloat2(wuCur.w, 0), u7 = Fp8DecodeHmulFloat2(wuCur.w, 16);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(x + size_t(b) * K + kOff);
            const uint4 x1 = *reinterpret_cast<const uint4 *>(x + size_t(b) * K + kOff + 8);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x0.w));
            float2 a4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.x));
            float2 a5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.y));
            float2 a6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.z));
            float2 a7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x1.w));
            float dg = a0.x*g0.x + a0.y*g0.y + a1.x*g1.x + a1.y*g1.y +
                       a2.x*g2.x + a2.y*g2.y + a3.x*g3.x + a3.y*g3.y +
                       a4.x*g4.x + a4.y*g4.y + a5.x*g5.x + a5.y*g5.y +
                       a6.x*g6.x + a6.y*g6.y + a7.x*g7.x + a7.y*g7.y;
            float du = a0.x*u0.x + a0.y*u0.y + a1.x*u1.x + a1.y*u1.y +
                       a2.x*u2.x + a2.y*u2.y + a3.x*u3.x + a3.y*u3.y +
                       a4.x*u4.x + a4.y*u4.y + a5.x*u5.x + a5.y*u5.y +
                       a6.x*u6.x + a6.y*u6.y + a7.x*u7.x + a7.y*u7.y;
            sumG[b] = fmaf(dg, scGCur, sumG[b]);
            sumU[b] = fmaf(du, scUCur, sumU[b]);
        }
        wgCur = wgNext; wuCur = wuNext; scGCur = scGNext; scUCur = scUNext;
    }
    __shared__ float smG[4][4][B];
    __shared__ float smU[4][4][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        sumG[b] += __shfl_down_sync(0xffffffffu, sumG[b], 4);
        sumU[b] += __shfl_down_sync(0xffffffffu, sumU[b], 4);
        sumG[b] += __shfl_down_sync(0xffffffffu, sumG[b], 2);
        sumU[b] += __shfl_down_sync(0xffffffffu, sumU[b], 2);
        sumG[b] += __shfl_down_sync(0xffffffffu, sumG[b], 1);
        sumU[b] += __shfl_down_sync(0xffffffffu, sumU[b], 1);
        if (sl == 0) { smG[warp][sg][b] = sumG[b]; smU[warp][sg][b] = sumU[b]; }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 4 * B; idx += 128) {
        int f = idx / B, b = idx % B;
        float g = smG[0][f][b] + smG[1][f][b] + smG[2][f][b] + smG[3][f][b];
        float u = smU[0][f][b] + smU[1][f][b] + smU[2][f][b] + smU[3][f][b];
        outBf16[size_t(b) * inter + baseCol + f] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
    }
#else
    (void)x; (void)w; (void)scales; (void)outBf16; (void)K; (void)inter;
#endif
}

// SM120 coalesced prefetched MMA GateUp+SwiGLU + self-resetting SplitK=4 + fused FP8 quant for B=8..16.
template<int MT, int MIN_BLKS>
__global__ __launch_bounds__(256, MIN_BLKS)
void Fp8GateUpDecodeMmaSplitK4Fp8Kernel(
        const __nv_bfloat16 *__restrict__ x,
        const uint8_t *__restrict__ w,
        const float *__restrict__ scales,
        uint8_t *__restrict__ outFp8,
        float *__restrict__ outScales,
        float2 *__restrict__ partialBuf,
        int *__restrict__ doneCnt,
        int B, int K, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int groups = inter >> 7;
    const int group = blockIdx.x % groups;
    const int split = blockIdx.x / groups;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const int baseCol = group * 128 + warp * 16;
    const int numKBlocks = K >> 7;
    const float *sG = scales + size_t(group) * numKBlocks;
    const float *sU = scales + size_t(groups + group) * numKBlocks;

    __shared__ uint8_t sWg[8][16][128];
    __shared__ uint8_t sWu[8][16][128];

    int tok[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) tok[mt] = min(mt * 8 + g, B - 1);

    float sumG[MT][4] = {}, sumU[MT][4] = {};
    uint4 pWg[4], pWu[4];
    {
        const int kBase = split * 128 + sl * 16;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = p * 4 + sg;
            pWg[p] = Fp8DecodeLdCsU4(w + size_t(baseCol + r) * K + kBase);
            pWu[p] = Fp8DecodeLdCsU4(w + size_t(inter + baseCol + r) * K + kBase);
        }
    }
#pragma unroll 1
    for (int kb = split; kb < numKBlocks; kb += 4) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = p * 4 + sg;
            *reinterpret_cast<uint4 *>(&sWg[warp][r][sl * 16]) = pWg[p];
            *reinterpret_cast<uint4 *>(&sWu[warp][r][sl * 16]) = pWu[p];
        }
        __syncwarp();
        const int nextKb = kb + 4;
        if (nextKb < numKBlocks) {
            const int kBaseN = nextKb * 128 + sl * 16;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                int r = p * 4 + sg;
                pWg[p] = Fp8DecodeLdCsU4(w + size_t(baseCol + r) * K + kBaseN);
                pWu[p] = Fp8DecodeLdCsU4(w + size_t(inter + baseCol + r) * K + kBaseN);
            }
        }
        const float scG = __ldg(sG + kb);
        const float scU = __ldg(sU + kb);
        float accG[MT][4] = {}, accU[MT][4] = {};
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int kOff = kh * 64 + t * 16;
            uint4 wg0 = *reinterpret_cast<const uint4 *>(&sWg[warp][g][kOff]);
            uint4 wg1 = *reinterpret_cast<const uint4 *>(&sWg[warp][g + 8][kOff]);
            uint4 wu0 = *reinterpret_cast<const uint4 *>(&sWu[warp][g][kOff]);
            uint4 wu1 = *reinterpret_cast<const uint4 *>(&sWu[warp][g + 8][kOff]);
            uint4 x0[MT], x1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                x0[mt] = *reinterpret_cast<const uint4 *>(x + size_t(tok[mt]) * K + kb * 128 + kOff);
                x1[mt] = *reinterpret_cast<const uint4 *>(x + size_t(tok[mt]) * K + kb * 128 + kOff + 8);
            }
            uint32_t wg0a[4] = {wg0.x, wg0.y, wg0.z, wg0.w};
            uint32_t wg1a[4] = {wg1.x, wg1.y, wg1.z, wg1.w};
            uint32_t wu0a[4] = {wu0.x, wu0.y, wu0.z, wu0.w};
            uint32_t wu1a[4] = {wu1.x, wu1.y, wu1.z, wu1.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t ag[4] = {Fp8TmaDecodeHmul(wg0a[s], 0), Fp8TmaDecodeHmul(wg1a[s], 0),
                                  Fp8TmaDecodeHmul(wg0a[s], 16), Fp8TmaDecodeHmul(wg1a[s], 16)};
                uint32_t au[4] = {Fp8TmaDecodeHmul(wu0a[s], 0), Fp8TmaDecodeHmul(wu1a[s], 0),
                                  Fp8TmaDecodeHmul(wu0a[s], 16), Fp8TmaDecodeHmul(wu1a[s], 16)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0 = (s == 0) ? x0[mt].x : (s == 1) ? x0[mt].z : (s == 2) ? x1[mt].x : x1[mt].z;
                    uint32_t b1 = (s == 0) ? x0[mt].y : (s == 1) ? x0[mt].w : (s == 2) ? x1[mt].y : x1[mt].w;
                    MmaBf16F32(accG[mt], ag, b0, b1);
                    MmaBf16F32(accU[mt], au, b0, b1);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                sumG[mt][q] = fmaf(accG[mt][q], scG, sumG[mt][q]);
                sumU[mt][q] = fmaf(accU[mt][q], scU, sumU[mt][q]);
            }
        __syncwarp();
    }
    const size_t groupBase = size_t(group) * 4 * B * 128;
    float2 *myDst = partialBuf + groupBase + size_t(split) * B * 128;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int tok0 = mt * 8 + t * 2;
        if (tok0 < B) {
            myDst[size_t(tok0) * 128 + warp * 16 + g]     = {sumG[mt][0], sumU[mt][0]};
            myDst[size_t(tok0) * 128 + warp * 16 + g + 8] = {sumG[mt][2], sumU[mt][2]};
        }
        if (tok0 + 1 < B) {
            myDst[size_t(tok0 + 1) * 128 + warp * 16 + g]     = {sumG[mt][1], sumU[mt][1]};
            myDst[size_t(tok0 + 1) * 128 + warp * 16 + g + 8] = {sumG[mt][3], sumU[mt][3]};
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ bool isLast;
    if (threadIdx.x == 0) {
        int prev = atomicAdd(&doneCnt[group], 1);
        isLast = (prev == 3);
        if (isLast) doneCnt[group] = 0;
    }
    __syncthreads();
    if (!isLast) return;

    for (int b = warp; b < B; b += 8) {
        float vals[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = lane * 4 + i;
            float2 p0 = partialBuf[groupBase + size_t(0 * B + b) * 128 + c];
            float2 p1 = partialBuf[groupBase + size_t(1 * B + b) * 128 + c];
            float2 p2 = partialBuf[groupBase + size_t(2 * B + b) * 128 + c];
            float2 p3 = partialBuf[groupBase + size_t(3 * B + b) * 128 + c];
            float gv = p0.x + p1.x + p2.x + p3.x, uv = p0.y + p1.y + p2.y + p3.y;
            vals[i] = __bfloat162float(__float2bfloat16_rn((gv / (1.0f + expf(-gv))) * uv));
        }
        float m = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        m = __shfl_sync(0xffffffffu, m, 0);
        float qScale = fmaxf(m, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) outScales[size_t(group) * B + b] = qScale;
        float inv = 1.0f / qScale;
        reinterpret_cast<uint32_t *>(outFp8 + size_t(b) * inter + group * 128)[lane] =
            Fp8TmaPackFp8x4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
    }
#else
    (void)x; (void)w; (void)scales; (void)outFp8; (void)outScales;
    (void)partialBuf; (void)doneCnt; (void)B; (void)K; (void)inter;
#endif
}

static bool LaunchFp8GateUpDecodeToFp8(
        Data &workspace, const void *xPtr, const void *wPtr, const float *scales,
        uint8_t *outFp8, float *outScales, int rows, int m, int inter, cudaStream_t stream) {
    if (rows < 1 || rows > 16 || (m % 512) != 0 || (inter % 128) != 0) return false;
    const int groups = inter >> 7;
    int *done;
    if (!PrepareSplitWorkspace(workspace, size_t(groups) * 4 * rows * 128 * sizeof(float2), groups, done))
        return false;
    auto *partial = static_cast<float2 *>(workspace.cudaData);
    if (rows <= 8) {
        Fp8GateUpDecodeMmaSplitK4Fp8Kernel<1, 2><<<groups * 4, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(xPtr), static_cast<const uint8_t *>(wPtr), scales,
            outFp8, outScales, partial, done, rows, m, inter);
    } else {
        Fp8GateUpDecodeMmaSplitK4Fp8Kernel<2, 1><<<groups * 4, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(xPtr), static_cast<const uint8_t *>(wPtr), scales,
            outFp8, outScales, partial, done, rows, m, inter);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

// Core Kernel 2: Single-kernel Linear -> SwiGLU (row-major & Marlin)
template <typename T, int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8LinearSwigluRowMajorKernel(
    const T *__restrict__ x,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ output,
    int n, int m, int inter, int blockK)
{
    constexpr bool IsBf16 = std::is_same_v<T, __nv_bfloat16>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IsBf16 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        const int baseCol = blockIdx.x * 8;
        const int rowBase = blockIdx.y * (MTiles * 8);
        if (baseCol >= inter || rowBase >= n) return;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int offset = t * 16;
        const int numKBlocks = m >> 7;
        const float scaleMult = IsBf16 ? 1.0f : Fp8HalfScaleMultiplier();

        const int scaleRowG = (baseCol / blockK) * numKBlocks;
        const int scaleRowU = ((inter + baseCol) / blockK) * numKBlocks;

        int tok[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            tok[mt] = min(rowBase + mt * 8 + g, n - 1);
        }

        const bool valid0[1] = {baseCol + g < inter};
        const bool valid1[1] = {baseCol + g < inter};
        const uint8_t *w0[1] = {w + size_t(valid0[0] ? (baseCol + g) : 0) * m};
        const uint8_t *w1[1] = {w + size_t(valid1[0] ? (inter + baseCol + g) : 0) * m};

        float sum[1][MTiles][4]{};
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float scG = __ldg(scales + scaleRowG + kb) * scaleMult;
            const float scU = __ldg(scales + scaleRowU + kb) * scaleMult;
            float acc[1][MTiles][4]{};
            if constexpr (IsBf16) {
                DotRowMajorBlock128Bf16<MTiles, 1>(w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
            } else {
                DotRowMajorBlock128Half<half, MTiles, 1>(w0, w1, valid0, valid1, x, tok, m, kb * 128, offset, acc);
            }
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                sum[0][mt][0] = fmaf(acc[0][mt][0], scG, sum[0][mt][0]);
                sum[0][mt][1] = fmaf(acc[0][mt][1], scG, sum[0][mt][1]);
                sum[0][mt][2] = fmaf(acc[0][mt][2], scU, sum[0][mt][2]);
                sum[0][mt][3] = fmaf(acc[0][mt][3], scU, sum[0][mt][3]);
            }
        }

        __shared__ float4 scratch[MTiles][KW][32];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[mt][warp][lane] = {sum[0][mt][0], sum[0][mt][1], sum[0][mt][2], sum[0][mt][3]};
        }
        __syncthreads();

        for (int mt = warp; mt < MTiles; mt += KW) {
            const int feat = baseCol + g;
            if (feat >= inter) continue;
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int wIdx = 1; wIdx < KW; ++wIdx) {
                const float4 tmp = scratch[mt][wIdx][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            if (bias != nullptr) {
                const float bg = __ldg(bias + feat);
                const float bu = __ldg(bias + inter + feat);
                v.x += bg; v.y += bg;
                v.z += bu; v.w += bu;
            }
            const int token0 = rowBase + mt * 8 + t * 2;
            if (token0 < n) {
                output[size_t(token0) * inter + feat] = FromFloatElem<T>((v.x / (1.0f + expf(-v.x))) * v.z);
            }
            if (token0 + 1 < n) {
                output[size_t(token0 + 1) * inter + feat] = FromFloatElem<T>((v.y / (1.0f + expf(-v.y))) * v.w);
            }
        }
    }
#else
    (void)x; (void)w; (void)scales; (void)bias; (void)output; (void)n; (void)m; (void)inter; (void)blockK;
#endif
}

template <typename T, int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8LinearSwigluMarlinKernel(
    const T *__restrict__ x,
    const uint32_t *__restrict__ wMarlin,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ output,
    int n, int m, int inter, int blockK)
{
    constexpr bool IsBf16 = std::is_same_v<T, __nv_bfloat16>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IsBf16 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        const int baseCol = blockIdx.x * 16;
        const int rowBase = blockIdx.y * (MTiles * 8);
        if (baseCol >= inter || rowBase >= n) return;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int numKBlocks = m >> 7;
        const float scaleMult = IsBf16 ? 1.0f : Fp8HalfScaleMultiplier();

        const int nTiles = (2 * inter) >> 6;
        const int nTileG = baseCol >> 6;
        const int subG = (baseCol >> 4) & 3;
        const int nTileU = (inter + baseCol) >> 6;
        const int subU = ((inter + baseCol) >> 4) & 3;
        const int scaleRowG = (baseCol / blockK) * numKBlocks;
        const int scaleRowU = ((inter + baseCol) / blockK) * numKBlocks;

        int tok[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            tok[mt] = min(rowBase + mt * 8 + g, n - 1);
        }

        float sumG[1][MTiles][4]{};
        float sumU[1][MTiles][4]{};
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float scG = __ldg(scales + scaleRowG + kb) * scaleMult;
            const float scU = __ldg(scales + scaleRowU + kb) * scaleMult;
            float accG[1][MTiles][4]{};
            float accU[1][MTiles][4]{};
            if constexpr (IsBf16) {
                DotMarlinBlock128Bf16<MTiles, 1>(wMarlin, nTiles, nTileG, subG, x, tok, m, kb, g, t, accG);
                DotMarlinBlock128Bf16<MTiles, 1>(wMarlin, nTiles, nTileU, subU, x, tok, m, kb, g, t, accU);
            } else {
                DotMarlinBlock128Half<half, MTiles, 1>(wMarlin, nTiles, nTileG, subG, x, tok, m, kb, g, t, accG);
                DotMarlinBlock128Half<half, MTiles, 1>(wMarlin, nTiles, nTileU, subU, x, tok, m, kb, g, t, accU);
            }
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sumG[0][mt][i] = fmaf(accG[0][mt][i], scG, sumG[0][mt][i]);
                    sumU[0][mt][i] = fmaf(accU[0][mt][i], scU, sumU[0][mt][i]);
                }
            }
        }

        __shared__ float4 sG[MTiles][KW][32];
        __shared__ float4 sU[MTiles][KW][32];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            sG[mt][warp][lane] = {sumG[0][mt][0], sumG[0][mt][1], sumG[0][mt][2], sumG[0][mt][3]};
            sU[mt][warp][lane] = {sumU[0][mt][0], sumU[0][mt][1], sumU[0][mt][2], sumU[0][mt][3]};
        }
        __syncthreads();

        for (int mt = warp; mt < MTiles; mt += KW) {
            float4 vg = sG[mt][0][lane];
            float4 vu = sU[mt][0][lane];
#pragma unroll
            for (int wIdx = 1; wIdx < KW; ++wIdx) {
                const float4 tg = sG[mt][wIdx][lane];
                const float4 tu = sU[mt][wIdx][lane];
                vg.x += tg.x; vg.y += tg.y; vg.z += tg.z; vg.w += tg.w;
                vu.x += tu.x; vu.y += tu.y; vu.z += tu.z; vu.w += tu.w;
            }
            const int feat0 = baseCol + g;
            const int feat1 = feat0 + 8;
            if (bias != nullptr) {
                const float bg0 = __ldg(bias + feat0), bg1 = __ldg(bias + feat1);
                const float bu0 = __ldg(bias + inter + feat0), bu1 = __ldg(bias + inter + feat1);
                vg.x += bg0; vg.y += bg0; vg.z += bg1; vg.w += bg1;
                vu.x += bu0; vu.y += bu0; vu.z += bu1; vu.w += bu1;
            }
            const int token0 = rowBase + mt * 8 + t * 2;
            if (token0 < n) {
                output[size_t(token0) * inter + feat0] = FromFloatElem<T>((vg.x / (1.0f + expf(-vg.x))) * vu.x);
                output[size_t(token0) * inter + feat1] = FromFloatElem<T>((vg.z / (1.0f + expf(-vg.z))) * vu.z);
            }
            if (token0 + 1 < n) {
                output[size_t(token0 + 1) * inter + feat0] = FromFloatElem<T>((vg.y / (1.0f + expf(-vg.y))) * vu.y);
                output[size_t(token0 + 1) * inter + feat1] = FromFloatElem<T>((vg.w / (1.0f + expf(-vg.w))) * vu.w);
            }
        }
    }
#else
    (void)x; (void)wMarlin; (void)scales; (void)bias; (void)output; (void)n; (void)m; (void)inter; (void)blockK;
#endif
}

// Core Kernel 3: Single-kernel SwiGLU -> Block-128 FP8 Linear (+ bias + Add)
// Computes exact SwiGLU(gate, up) on-the-fly in registers during MMA K-loop!
template <typename T, int MTiles>
__device__ __forceinline__ void LoadSwigluBRegs(
    const T *__restrict__ gateUp, const int (&tok)[MTiles], int m, int kOff, int t,
    uint32_t (&b0)[MTiles], uint32_t (&b1)[MTiles])
{
    const int kBase = kOff + t * 2;
    const int stride = 2 * m;
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const T *rowG = gateUp + size_t(tok[mt]) * stride;
        const T *rowU = rowG + m;
        const uint32_t gLo = *reinterpret_cast<const uint32_t *>(rowG + kBase);
        const uint32_t uLo = *reinterpret_cast<const uint32_t *>(rowU + kBase);
        const uint32_t gHi = *reinterpret_cast<const uint32_t *>(rowG + kBase + 8);
        const uint32_t uHi = *reinterpret_cast<const uint32_t *>(rowU + kBase + 8);
        const float2 gf0 = Unpack2ToFloats<T>(gLo);
        const float2 uf0 = Unpack2ToFloats<T>(uLo);
        const float2 gf1 = Unpack2ToFloats<T>(gHi);
        const float2 uf1 = Unpack2ToFloats<T>(uHi);
        b0[mt] = Pack2FromFloats<T>((gf0.x / (1.0f + expf(-gf0.x))) * uf0.x,
                                    (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y);
        b1[mt] = Pack2FromFloats<T>((gf1.x / (1.0f + expf(-gf1.x))) * uf1.x,
                                    (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y);
    }
}

template <typename T, int MTiles>
__device__ __forceinline__ void LoadSwigluBRegs4(
    const T *__restrict__ gateUp, const int (&tok)[MTiles], int m, int kBase,
    uint32_t (&b0)[MTiles], uint32_t (&b1)[MTiles])
{
    const int stride = 2 * m;
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const T *rowG = gateUp + size_t(tok[mt]) * stride + kBase;
        const T *rowU = rowG + m;
        const uint2 gRaw = __ldg(reinterpret_cast<const uint2 *>(rowG));
        const uint2 uRaw = __ldg(reinterpret_cast<const uint2 *>(rowU));
        const float2 gf0 = Unpack2ToFloats<T>(gRaw.x);
        const float2 uf0 = Unpack2ToFloats<T>(uRaw.x);
        const float2 gf1 = Unpack2ToFloats<T>(gRaw.y);
        const float2 uf1 = Unpack2ToFloats<T>(uRaw.y);
        b0[mt] = Pack2FromFloats<T>((gf0.x / (1.0f + expf(-gf0.x))) * uf0.x,
                                    (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y);
        b1[mt] = Pack2FromFloats<T>((gf1.x / (1.0f + expf(-gf1.x))) * uf1.x,
                                    (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y);
    }
}

template <typename T, int KW, int MTiles, bool IsMarlin>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8SwigluLinearFusedKernel(
    const T *__restrict__ gateUp,
    const void *__restrict__ wPtr,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ output,
    int n, int m, int k, int blockK, bool addResidual)
{
    constexpr bool IsBf16 = std::is_same_v<T, __nv_bfloat16>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IsBf16 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        const int baseRow = blockIdx.x * 16;
        const int rowBase = blockIdx.y * (MTiles * 8);
        if (baseRow >= k || rowBase >= n) return;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int offset = t * 16;
        const int numKBlocks = m >> 7;
        const float scaleMult = IsBf16 ? 1.0f : Fp8HalfScaleMultiplier();
        const int scaleRowOff = (baseRow / blockK) * numKBlocks;

        int tok[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            tok[mt] = min(rowBase + mt * 8 + g, n - 1);
        }

        float sum[MTiles][4]{};

        if constexpr (IsMarlin) {
            const uint32_t *wMarlin = static_cast<const uint32_t *>(wPtr);
            const int nTiles = k >> 6;
            const int nTile = baseRow >> 6;
            const int sub = (baseRow >> 4) & 3;
            const int slot0 = sub * 2;
            const int slot1 = slot0 + 1;
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[MTiles][4]{};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int kTile = kb * 8 + ks;
                    const uint32_t *tile = wMarlin + (size_t(kTile) * nTiles + nTile) * 256 + g * 32 + t * 8;
                    const uint32_t q0 = __ldg(tile + slot0);
                    const uint32_t q1 = __ldg(tile + slot1);
                    uint32_t a[4];
                    if constexpr (IsBf16) {
                        a[0] = DecodeE4m3PairBf16U32(q0 & 0xFFu, (q0 >> 16) & 0xFFu);
                        a[1] = DecodeE4m3PairBf16U32(q1 & 0xFFu, (q1 >> 16) & 0xFFu);
                        a[2] = DecodeE4m3PairBf16U32((q0 >> 8) & 0xFFu, (q0 >> 24) & 0xFFu);
                        a[3] = DecodeE4m3PairBf16U32((q1 >> 8) & 0xFFu, (q1 >> 24) & 0xFFu);
                    } else {
                        a[0] = DecodeMarlinLowPairU32(q0);
                        a[1] = DecodeMarlinLowPairU32(q1);
                        a[2] = DecodeMarlinHighPairU32(q0);
                        a[3] = DecodeMarlinHighPairU32(q1);
                    }
                    uint32_t b0[MTiles], b1[MTiles];
                    LoadSwigluBRegs<T, MTiles>(gateUp, tok, m, kb * 128 + ks * 16, t, b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        if constexpr (IsBf16) {
                            MmaBf16F32(acc[mt], a, b0[mt], b1[mt]);
                        } else {
                            MmaHalfF32(acc[mt], a, b0[mt], b1[mt]);
                        }
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
                }
            }
        } else {
            const uint8_t *weight = static_cast<const uint8_t *>(wPtr);
            const int r0 = baseRow + g;
            const int r1 = r0 + 8;
            const bool valid0 = (r0 < k);
            const bool valid1 = (r1 < k);
            const uint8_t *w0 = weight + size_t(valid0 ? r0 : 0) * m;
            const uint8_t *w1 = weight + size_t(valid1 ? r1 : 0) * m;
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[MTiles][4]{};
                const int kbCol = kb * 128;
#pragma unroll
                for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
                    const int base = kbCol + halfIdx * 64 + offset;
                    const uint4 q0 = valid0 ? __ldg(reinterpret_cast<const uint4 *>(w0 + base)) : make_uint4(0, 0, 0, 0);
                    const uint4 q1 = valid1 ? __ldg(reinterpret_cast<const uint4 *>(w1 + base)) : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t wr0 = (p == 0) ? q0.x : (p == 1 ? q0.y : (p == 2 ? q0.z : q0.w));
                        const uint32_t wr1 = (p == 0) ? q1.x : (p == 1 ? q1.y : (p == 2 ? q1.z : q1.w));
                        uint32_t b0[MTiles], b1[MTiles];
                        LoadSwigluBRegs4<T, MTiles>(gateUp, tok, m, base + p * 4, b0, b1);
                        uint32_t a[4];
                        if constexpr (IsBf16) {
                            a[0] = DecodeE4m3PairBf16U32(wr0 & 0xFFu, (wr0 >> 8) & 0xFFu);
                            a[1] = DecodeE4m3PairBf16U32(wr1 & 0xFFu, (wr1 >> 8) & 0xFFu);
                            a[2] = DecodeE4m3PairBf16U32((wr0 >> 16) & 0xFFu, wr0 >> 24);
                            a[3] = DecodeE4m3PairBf16U32((wr1 >> 16) & 0xFFu, wr1 >> 24);
                        } else {
                            a[0] = DecodeE4m3LowPairU32(wr0);
                            a[1] = DecodeE4m3LowPairU32(wr1);
                            a[2] = DecodeE4m3HighPairU32(wr0);
                            a[3] = DecodeE4m3HighPairU32(wr1);
                        }
#pragma unroll
                        for (int mt = 0; mt < MTiles; ++mt) {
                            if constexpr (IsBf16) {
                                MmaBf16F32(acc[mt], a, b0[mt], b1[mt]);
                            } else {
                                MmaHalfF32(acc[mt], a, b0[mt], b1[mt]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
                }
            }
        }

        __shared__ float4 scratch[MTiles][KW][32];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
        }
        __syncthreads();

        for (int mt = warp; mt < MTiles; mt += KW) {
            const int feat0 = baseRow + g;
            const int feat1 = feat0 + 8;
            if (feat0 >= k) continue;
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int wIdx = 1; wIdx < KW; ++wIdx) {
                const float4 tmp = scratch[mt][wIdx][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            if (bias != nullptr) {
                const float b0 = __ldg(bias + feat0);
                v.x += b0; v.y += b0;
                if (feat1 < k) {
                    const float b1 = __ldg(bias + feat1);
                    v.z += b1; v.w += b1;
                }
            }
            const int token0 = rowBase + mt * 8 + t * 2;
            auto emit = [&](int tokIdx, float a, float b) {
                T *dst = output + size_t(tokIdx) * k;
                if (addResidual) {
                    dst[feat0] = FromFloatElem<T>(ToFloatElem<T>(dst[feat0]) + a);
                    if (feat1 < k) dst[feat1] = FromFloatElem<T>(ToFloatElem<T>(dst[feat1]) + b);
                } else {
                    dst[feat0] = FromFloatElem<T>(a);
                    if (feat1 < k) dst[feat1] = FromFloatElem<T>(b);
                }
            };
            if (token0 < n) emit(token0, v.x, v.z);
            if (token0 + 1 < n) emit(token0 + 1, v.y, v.w);
        }
    }
#else
    (void)gateUp; (void)wPtr; (void)scales; (void)bias; (void)output;
    (void)n; (void)m; (void)k; (void)blockK; (void)addResidual;
#endif
}

template <typename T>
__global__ __launch_bounds__(256)
void Fp8BlockSwigluKernel(const T *__restrict__ gateUp, T *__restrict__ out, int rows, int m) {
    const size_t total2 = size_t(rows) * (m >> 1);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total2) return;
    const int row = static_cast<int>(idx / (m >> 1));
    const int col2 = static_cast<int>(idx - size_t(row) * (m >> 1));
    const size_t gOff = size_t(row) * (2 * m) + col2 * 2;
    const uint32_t gRaw = *reinterpret_cast<const uint32_t *>(gateUp + gOff);
    const uint32_t uRaw = *reinterpret_cast<const uint32_t *>(gateUp + gOff + m);
    const float2 gf = Unpack2ToFloats<T>(gRaw);
    const float2 uf = Unpack2ToFloats<T>(uRaw);
    const uint32_t packed = Pack2FromFloats<T>(
        (gf.x / (1.0f + expf(-gf.x))) * uf.x,
        (gf.y / (1.0f + expf(-gf.y))) * uf.y);
    reinterpret_cast<uint32_t *>(out)[idx] = packed;
}

// Core Kernel 4: RMSNorm -> Block-128 FP8 Linear (with & without Materialize)
template <typename T, bool WriteNorm>
__global__ __launch_bounds__(512)
void Fp8RMSNormGenericKernel(
    const T *__restrict__ input,
    const float *__restrict__ normWeight,
    T *__restrict__ normOut,
    float *__restrict__ invRmsOut,
    int rows, int cols, float eps)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t *in2 = reinterpret_cast<const uint32_t *>(input + size_t(row) * cols);
    const int cols2 = cols >> 1;

    // Preserve virtual-1024 reduction order (matching FastllmRMSNormHalfVirtual1024Kernel for cols==5120).
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = tid; i < cols2; i += 1024) {
        const float2 v = Unpack2ToFloats<T>(in2[i]);
        sum0 += v.x * v.x + v.y * v.y;
    }
    for (int i = tid + 512; i < cols2; i += 1024) {
        const float2 v = Unpack2ToFloats<T>(in2[i]);
        sum1 += v.x * v.x + v.y * v.y;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, o);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, o);
    }
    __shared__ float sWarp[32];
    __shared__ float sInvRms;
    if (lane == 0) {
        sWarp[warp] = sum0;
        sWarp[warp + 16] = sum1;
    }
    __syncthreads();
    if (warp == 0) {
        float val = sWarp[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
        if (lane == 0) {
            sInvRms = rsqrtf(val / static_cast<float>(cols) + eps);
            if (invRmsOut) invRmsOut[row] = sInvRms;
        }
    }
    if constexpr (WriteNorm) {
        __syncthreads();
        const float invRms = sInvRms;
        uint32_t *out2 = reinterpret_cast<uint32_t *>(normOut + size_t(row) * cols);
        for (int i = tid; i < cols2; i += 512) {
            const float2 v = Unpack2ToFloats<T>(in2[i]);
            const float nw0 = __ldg(normWeight + i * 2);
            const float nw1 = __ldg(normWeight + i * 2 + 1);
            out2[i] = Pack2FromFloats<T>(v.x * invRms * nw0, v.y * invRms * nw1);
        }
    }
}

template <typename T, int MTiles>
__device__ __forceinline__ void LoadScaledBRegs(
    const T *__restrict__ input, const float *__restrict__ invRms, const float *__restrict__ normW,
    const int (&tok)[MTiles], int m, int kOff, int t,
    uint32_t (&b0)[MTiles], uint32_t (&b1)[MTiles])
{
    const int kBase = kOff + t * 2;
    const float nw0 = __ldg(normW + kBase);
    const float nw1 = __ldg(normW + kBase + 1);
    const float nw2 = __ldg(normW + kBase + 8);
    const float nw3 = __ldg(normW + kBase + 9);
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const float ir = __ldg(invRms + tok[mt]);
        const T *rowPtr = input + size_t(tok[mt]) * m;
        const float2 v0 = Unpack2ToFloats<T>(*reinterpret_cast<const uint32_t *>(rowPtr + kBase));
        const float2 v1 = Unpack2ToFloats<T>(*reinterpret_cast<const uint32_t *>(rowPtr + kBase + 8));
        b0[mt] = Pack2FromFloats<T>(v0.x * ir * nw0, v0.y * ir * nw1);
        b1[mt] = Pack2FromFloats<T>(v1.x * ir * nw2, v1.y * ir * nw3);
    }
}

template <typename T, int MTiles>
__device__ __forceinline__ void LoadScaledBRegs4(
    const T *__restrict__ input, const float *__restrict__ invRms, const float *__restrict__ normW,
    const int (&tok)[MTiles], int m, int kBase,
    uint32_t (&b0)[MTiles], uint32_t (&b1)[MTiles])
{
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(normW + kBase));
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const float ir = __ldg(invRms + tok[mt]);
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(input + size_t(tok[mt]) * m + kBase));
        const float2 v0 = Unpack2ToFloats<T>(raw.x);
        const float2 v1 = Unpack2ToFloats<T>(raw.y);
        b0[mt] = Pack2FromFloats<T>(v0.x * ir * nw.x, v0.y * ir * nw.y);
        b1[mt] = Pack2FromFloats<T>(v1.x * ir * nw.z, v1.y * ir * nw.w);
    }
}

// On-the-fly RMSNorm-scaled Block-128 FP8 Linear (zero [n, m] scratch when !Materialize!)
template <typename T, int KW, int MTiles, bool IsMarlin>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8InvRmsLinearKernel(
    const T *__restrict__ input,
    const float *__restrict__ invRms,
    const float *__restrict__ normWeight,
    const void *__restrict__ wPtr,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ output,
    int n, int m, int k, int blockK)
{
    constexpr bool IsBf16 = std::is_same_v<T, __nv_bfloat16>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (IsBf16 && __CUDA_ARCH__ < 800) {
        return;
    } else {
        const int baseRow = blockIdx.x * 16;
        const int rowBase = blockIdx.y * (MTiles * 8);
        if (baseRow >= k || rowBase >= n) return;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int offset = t * 16;
        const int numKBlocks = m >> 7;
        const float scaleMult = IsBf16 ? 1.0f : Fp8HalfScaleMultiplier();
        const int scaleRowOff = (baseRow / blockK) * numKBlocks;

        int tok[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            tok[mt] = min(rowBase + mt * 8 + g, n - 1);
        }

        float sum[MTiles][4]{};

        if constexpr (IsMarlin) {
            const uint32_t *wMarlin = static_cast<const uint32_t *>(wPtr);
            const int nTiles = k >> 6;
            const int nTile = baseRow >> 6;
            const int sub = (baseRow >> 4) & 3;
            const int slot0 = sub * 2;
            const int slot1 = slot0 + 1;
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[MTiles][4]{};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int kTile = kb * 8 + ks;
                    const uint32_t *tile = wMarlin + (size_t(kTile) * nTiles + nTile) * 256 + g * 32 + t * 8;
                    const uint32_t q0 = __ldg(tile + slot0);
                    const uint32_t q1 = __ldg(tile + slot1);
                    uint32_t a[4];
                    if constexpr (IsBf16) {
                        a[0] = DecodeE4m3PairBf16U32(q0 & 0xFFu, (q0 >> 16) & 0xFFu);
                        a[1] = DecodeE4m3PairBf16U32(q1 & 0xFFu, (q1 >> 16) & 0xFFu);
                        a[2] = DecodeE4m3PairBf16U32((q0 >> 8) & 0xFFu, (q0 >> 24) & 0xFFu);
                        a[3] = DecodeE4m3PairBf16U32((q1 >> 8) & 0xFFu, (q1 >> 24) & 0xFFu);
                    } else {
                        a[0] = DecodeMarlinLowPairU32(q0);
                        a[1] = DecodeMarlinLowPairU32(q1);
                        a[2] = DecodeMarlinHighPairU32(q0);
                        a[3] = DecodeMarlinHighPairU32(q1);
                    }
                    uint32_t b0[MTiles], b1[MTiles];
                    LoadScaledBRegs<T, MTiles>(input, invRms, normWeight, tok, m, kb * 128 + ks * 16, t, b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        if constexpr (IsBf16) MmaBf16F32(acc[mt], a, b0[mt], b1[mt]);
                        else MmaHalfF32(acc[mt], a, b0[mt], b1[mt]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
                }
            }
        } else {
            const uint8_t *weight = static_cast<const uint8_t *>(wPtr);
            const int r0 = baseRow + g;
            const int r1 = r0 + 8;
            const bool valid0 = (r0 < k);
            const bool valid1 = (r1 < k);
            const uint8_t *w0 = weight + size_t(valid0 ? r0 : 0) * m;
            const uint8_t *w1 = weight + size_t(valid1 ? r1 : 0) * m;
            for (int kb = warp; kb < numKBlocks; kb += KW) {
                const float sc = __ldg(scales + scaleRowOff + kb) * scaleMult;
                float acc[MTiles][4]{};
                const int kbCol = kb * 128;
#pragma unroll
                for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
                    const int base = kbCol + halfIdx * 64 + offset;
                    const uint4 q0 = valid0 ? __ldg(reinterpret_cast<const uint4 *>(w0 + base)) : make_uint4(0, 0, 0, 0);
                    const uint4 q1 = valid1 ? __ldg(reinterpret_cast<const uint4 *>(w1 + base)) : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t wr0 = (p == 0) ? q0.x : (p == 1 ? q0.y : (p == 2 ? q0.z : q0.w));
                        const uint32_t wr1 = (p == 0) ? q1.x : (p == 1 ? q1.y : (p == 2 ? q1.z : q1.w));
                        uint32_t b0[MTiles], b1[MTiles];
                        LoadScaledBRegs4<T, MTiles>(input, invRms, normWeight, tok, m, base + p * 4, b0, b1);
                        uint32_t a[4];
                        if constexpr (IsBf16) {
                            a[0] = DecodeE4m3PairBf16U32(wr0 & 0xFFu, (wr0 >> 8) & 0xFFu);
                            a[1] = DecodeE4m3PairBf16U32(wr1 & 0xFFu, (wr1 >> 8) & 0xFFu);
                            a[2] = DecodeE4m3PairBf16U32((wr0 >> 16) & 0xFFu, wr0 >> 24);
                            a[3] = DecodeE4m3PairBf16U32((wr1 >> 16) & 0xFFu, wr1 >> 24);
                        } else {
                            a[0] = DecodeE4m3LowPairU32(wr0);
                            a[1] = DecodeE4m3LowPairU32(wr1);
                            a[2] = DecodeE4m3HighPairU32(wr0);
                            a[3] = DecodeE4m3HighPairU32(wr1);
                        }
#pragma unroll
                        for (int mt = 0; mt < MTiles; ++mt) {
                            if constexpr (IsBf16) MmaBf16F32(acc[mt], a, b0[mt], b1[mt]);
                            else MmaHalfF32(acc[mt], a, b0[mt], b1[mt]);
                        }
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
                }
            }
        }

        __shared__ float4 scratch[MTiles][KW][32];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
        }
        __syncthreads();

        for (int mt = warp; mt < MTiles; mt += KW) {
            const int feat0 = baseRow + g;
            const int feat1 = feat0 + 8;
            if (feat0 >= k) continue;
            float4 v = scratch[mt][0][lane];
#pragma unroll
            for (int wIdx = 1; wIdx < KW; ++wIdx) {
                const float4 tmp = scratch[mt][wIdx][lane];
                v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
            }
            if (bias != nullptr) {
                const float b0 = __ldg(bias + feat0);
                v.x += b0; v.y += b0;
                if (feat1 < k) {
                    const float b1 = __ldg(bias + feat1);
                    v.z += b1; v.w += b1;
                }
            }
            const int token0 = rowBase + mt * 8 + t * 2;
            if (token0 < n) {
                output[size_t(token0) * k + feat0] = FromFloatElem<T>(v.x);
                if (feat1 < k) output[size_t(token0) * k + feat1] = FromFloatElem<T>(v.z);
            }
            if (token0 + 1 < n) {
                output[size_t(token0 + 1) * k + feat0] = FromFloatElem<T>(v.y);
                if (feat1 < k) output[size_t(token0 + 1) * k + feat1] = FromFloatElem<T>(v.w);
            }
        }
    }
#else
    (void)input; (void)invRms; (void)normWeight; (void)wPtr; (void)scales; (void)bias; (void)output;
    (void)n; (void)m; (void)k; (void)blockK;
#endif
}

// Core Kernel 5: Single-kernel RMSNormSmallLinear for Block-128 FP8 (row-major)
// Preserves norm output y[row, D] AND computes o[row, N] in ONE launch!
template <typename T>
__global__ __launch_bounds__(256)
void Fp8RMSNormSmallLinearKernel(
    const T *__restrict__ x,
    const float *__restrict__ gamma,
    const uint8_t *__restrict__ w,
    const float *__restrict__ scales,
    const float *__restrict__ bias,
    T *__restrict__ y,
    T *__restrict__ o,
    int D, int N, int blockK, float eps)
{
    const int row = blockIdx.y;
    const int c0 = blockIdx.x * 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const T *xRow = x + size_t(row) * D;
    const int D2 = D >> 1;
    const uint32_t *xRow2 = reinterpret_cast<const uint32_t *>(xRow);

    float sumSq = 0.0f;
    for (int i = tid; i < D2; i += 256) {
        const float2 v = Unpack2ToFloats<T>(__ldg(xRow2 + i));
        sumSq = fmaf(v.x, v.x, fmaf(v.y, v.y, sumSq));
    }
    __shared__ float sWarp[8];
    __shared__ float sInvRms;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumSq += __shfl_xor_sync(0xffffffffu, sumSq, off);
    if (lane == 0) sWarp[warp] = sumSq;
    __syncthreads();
    if (tid == 0) {
        const float tot = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                          ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]));
        sInvRms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    const int numKBlocks = D >> 7;
    const float scaleMult = Fp8HalfScaleMultiplier();
    const bool writeY = (blockIdx.x == 0);
    uint32_t *yRow2 = writeY ? reinterpret_cast<uint32_t *>(y + size_t(row) * D) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cValid[4] = {c0 < N, c0 + 1 < N, c0 + 2 < N, c0 + 3 < N};
    const uint8_t *wRow[4] = {
        w + size_t(cValid[0] ? c0 : 0) * D,
        w + size_t(cValid[1] ? c0 + 1 : 0) * D,
        w + size_t(cValid[2] ? c0 + 2 : 0) * D,
        w + size_t(cValid[3] ? c0 + 3 : 0) * D,
    };
    const int scRow[4] = {
        (cValid[0] ? (c0 / blockK) : 0) * numKBlocks,
        (cValid[1] ? ((c0 + 1) / blockK) : 0) * numKBlocks,
        (cValid[2] ? ((c0 + 2) / blockK) : 0) * numKBlocks,
        (cValid[3] ? ((c0 + 3) / blockK) : 0) * numKBlocks,
    };

    // Process 4 elements (2 pairs) per step; each 128-element K-block is 32 steps.
    for (int col = tid * 4; col < D; col += 1024) {
        const int kb = col >> 7;
        const uint2 xRaw = __ldg(reinterpret_cast<const uint2 *>(xRow + col));
        const float2 x0 = Unpack2ToFloats<T>(xRaw.x);
        const float2 x1 = Unpack2ToFloats<T>(xRaw.y);
        const float4 gw = __ldg(reinterpret_cast<const float4 *>(gamma + col));
        const float n0 = ToFloatElem<T>(FromFloatElem<T>(x0.x * invRms * gw.x));
        const float n1 = ToFloatElem<T>(FromFloatElem<T>(x0.y * invRms * gw.y));
        const float n2 = ToFloatElem<T>(FromFloatElem<T>(x1.x * invRms * gw.z));
        const float n3 = ToFloatElem<T>(FromFloatElem<T>(x1.y * invRms * gw.w));
        if (writeY) {
            yRow2[(col >> 1)]     = Pack2FromFloats<T>(n0, n1);
            yRow2[(col >> 1) + 1] = Pack2FromFloats<T>(n2, n3);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!cValid[j]) continue;
            const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t *>(wRow[j] + col));
            const uint32_t u0 = DecodeE4m3LowPairU32(w4);
            const uint32_t u1 = DecodeE4m3HighPairU32(w4);
            const float2 wf0 = __half22float2(*reinterpret_cast<const half2 *>(&u0));
            const float2 wf1 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
            const float sc = __ldg(scales + scRow[j] + kb) * scaleMult;
            const float d = fmaf(n0, wf0.x, fmaf(n1, wf0.y, fmaf(n2, wf1.x, n3 * wf1.y)));
            acc[j] = fmaf(d, sc, acc[j]);
        }
    }

    __shared__ float sOut[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sOut[j][warp] = v;
    }
    __syncthreads();
    if (tid < 4 && cValid[tid]) {
        float tot = ((sOut[tid][0] + sOut[tid][1]) + (sOut[tid][2] + sOut[tid][3])) +
                    ((sOut[tid][4] + sOut[tid][5]) + (sOut[tid][6] + sOut[tid][7]));
        if (bias) tot += __ldg(bias + c0 + tid);
        o[size_t(row) * N + c0 + tid] = FromFloatElem<T>(tot);
    }
}

// Core Kernel 6: GDN OutputGate (Head-Major 128-ch RMSNorm + SiLU) -> Half
// Matches FastllmRMSNormSiluMulHalf128HeadMajorCombinedGateExactKernel exactly!
template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(256)
void Fp8GdnOutputGateToHalfKernel(
    const half *__restrict__ headMajorInput,
    const float *__restrict__ normWeight,
    const half *__restrict__ combinedGateInput,
    half *__restrict__ gatedOut,
    int firstRow, int tileRows, int seqLen, int paddedSeqLen,
    int gateStride, int gateOffset, int gateHeads, float eps)
{
    constexpr int channels = 128;
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int task = blockIdx.x * WARPS_PER_BLOCK + warpId;
    const int totalTasks = tileRows * gateHeads;
    if (task >= totalTasks) return;

    const int localRow = task / gateHeads;
    const int head = task - localRow * gateHeads;
    const int row = firstRow + localRow;
    const int batch = row / seqLen;
    const int tokenInBatch = row - batch * seqLen;

    const half *input = headMajorInput +
        (((size_t)batch * gateHeads + head) * paddedSeqLen + tokenInBatch) * channels;
    const half *gate = combinedGateInput + size_t(row) * gateStride + gateOffset + head * channels;

    const half2 *input2 = reinterpret_cast<const half2 *>(input);
    const float2 value0 = __half22float2(input2[laneId]);
    const float2 value1 = __half22float2(input2[laneId + 32]);
    float sum0 = value0.x * value0.x + value0.y * value0.y;
    float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
    }
    float rowScale = 0.0f;
    if (laneId == 0) rowScale = rsqrtf((sum0 + sum1) / channels + eps);
    rowScale = __shfl_sync(0xffffffffu, rowScale, 0);

    const int col = laneId * 4;
    const uint2 packedInput = *reinterpret_cast<const uint2 *>(input + col);
    const uint2 packedGate = *reinterpret_cast<const uint2 *>(gate + col);
    const half inputValues[4] = {
        __ushort_as_half(static_cast<uint16_t>(packedInput.x & 0xFFFFu)),
        __ushort_as_half(static_cast<uint16_t>(packedInput.x >> 16)),
        __ushort_as_half(static_cast<uint16_t>(packedInput.y & 0xFFFFu)),
        __ushort_as_half(static_cast<uint16_t>(packedInput.y >> 16)),
    };
    const half gateValues[4] = {
        __ushort_as_half(static_cast<uint16_t>(packedGate.x & 0xFFFFu)),
        __ushort_as_half(static_cast<uint16_t>(packedGate.x >> 16)),
        __ushort_as_half(static_cast<uint16_t>(packedGate.y & 0xFFFFu)),
        __ushort_as_half(static_cast<uint16_t>(packedGate.y >> 16)),
    };
    half rounded[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        const float gf = __half2float(gateValues[item]);
        const half siluGate = __float2half_rn(gf / (1.0f + expf(-gf)));
        const half rms = __float2half_rn(__half2float(inputValues[item]) * rowScale * __ldg(normWeight + col + item));
        rounded[item] = __float2half_rn(__half2float(rms) * __half2float(siluGate));
    }
    uint2 outPacked;
    outPacked.x = static_cast<uint32_t>(__half_as_ushort(rounded[0])) |
                  (static_cast<uint32_t>(__half_as_ushort(rounded[1])) << 16);
    outPacked.y = static_cast<uint32_t>(__half_as_ushort(rounded[2])) |
                  (static_cast<uint32_t>(__half_as_ushort(rounded[3])) << 16);
    half *dst = gatedOut + size_t(localRow) * (gateHeads * channels) + head * channels + col;
    *reinterpret_cast<uint2 *>(dst) = outPacked;
}

} // namespace

// Public Entry Points

bool TryFastllmCudaBlockFp8LinearAdd(
    const Data &input, Data &weight, const Data &bias, Data &output)
{
    if (output.dataType != input.dataType) return false;
    if (input.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dims.empty() || output.dims.empty() || weight.dims.size() != 2) {
        return false;
    }
    const int m = input.dims.back();
    const int k = weight.dims[0];
    if (m < 128 || (m % 128) != 0 || k <= 0 || weight.dims[1] != m || output.dims.back() != k) {
        return false;
    }
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > INT_MAX || output.Count(0) != n64 * k) return false;
    const int n = static_cast<int>(n64);

    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupportsDtype(input.dataType)) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, k, isMarlin)) return false;
    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || bias.Count(0) != uint64_t(k) ||
            !cuda::low_latency::DenseData(bias, device)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }
    if (cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    if (input.dataType == DataType::FLOAT16) {
        return LaunchBlock128Linear<half>(
            static_cast<const half *>(input.cudaData), weight.cudaData, scales, biasPtr,
            static_cast<half *>(output.cudaData), n, m, k, weight.blockK, isMarlin, true, cudaStreamPerThread);
    }
    return LaunchBlock128Linear<__nv_bfloat16>(
        static_cast<const __nv_bfloat16 *>(input.cudaData), weight.cudaData, scales, biasPtr,
        static_cast<__nv_bfloat16 *>(output.cudaData), n, m, k, weight.blockK, isMarlin, true, cudaStreamPerThread);
}

// Two vocabulary tiles per block amortize the FP32 activation tile loads.
// Keep the exact four-warp K order, including the FP32 outlier correction.
static __global__ __launch_bounds__(256) void Sm75FloatVocab(
        const float *x, const FloatTile *tiles, FloatProjectionWeight w, float *out) {
    const int group = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int warp = tid / 32, lane = tid % 32;
    const int cb = (blockIdx.x * 2 + group) * 16;
    w.inner = 2048;
    float sum[4] = {};
    for (int kb = warp; kb < 16; kb += 4)
        FloatTileDot<false>(w, x, tiles[kb], 0, cb, kb, 8, sum);
    __shared__ float4 partial[2][4][32];
    partial[group][warp][lane] = {sum[0], sum[1], sum[2], sum[3]};
    __syncthreads();
    const int r = tid / 16, c = tid % 16;
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        y += reinterpret_cast<const float *>(&partial[group][i][(c & 7) * 4 + r / 2])[(c / 8) * 2 + r % 2];
    out[r * w.columns + cb + c] = y;
}

bool TryFastllmCudaBlockFp8FloatLinear(
    const Data &input, Data &weight, const Data &bias, Data &output)
{
    if (input.dataType != DataType::FLOAT32 || output.dataType != DataType::FLOAT32 ||
        input.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dims.empty() || output.dims.empty() || weight.dims.size() != 2) {
        return false;
    }
    const int m = input.dims.back();
    const int k = weight.dims[0];
    if (m < 128 || (m % 128) != 0 || k < 256 || (k > 65536 && k != 124160) ||
        weight.dims[1] != m || output.dims.back() != k) {
        return false;
    }
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > 64 || output.Count(0) != n64 * k) return false;
    const int n = static_cast<int>(n64);

    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupports()) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, k, isMarlin)) return false;

    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.Count(0) != uint64_t(k)) return false;
        if (bias.dataDevice == DataDevice::CUDA && bias.dataType == DataType::FLOAT32 &&
            cuda::low_latency::DenseData(bias, device)) {
            biasPtr = static_cast<const float *>(bias.cudaData);
        } else if (weight.extraCudaData.size() >= 2 && weight.extraCudaData[1] != nullptr) {
            biasPtr = static_cast<const float *>(weight.extraCudaData[1]);
        } else {
            return false;
        }
    }
    if (cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    const auto w = FloatWeight(weight, scales);
    ScratchGuard scratch;
    if (n >= 2 && m / 128 <= 65535 &&
        FastllmCudaTryMalloc(&scratch.ptr, sizeof(FloatTile) * FloatTileCount(n, m)) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        auto *tiles = static_cast<FloatTile *>(scratch.ptr);
        const auto *x = static_cast<const float *>(input.cudaData);
        PackFloatInput(x, tiles, n, m, isMarlin);
        if (n == 8 && m == 2048 && k >= 65536 && k % 32 == 0 && !isMarlin && !biasPtr &&
            FastllmCudaRuntimeArch() == 75) {
            Sm75FloatVocab<<<k / 32, 256, 0, cudaStreamPerThread>>>(x, tiles, w, static_cast<float *>(output.cudaData));
        } else {
            LaunchFloatTileLinear(x, tiles, w, isMarlin, static_cast<float *>(output.cudaData), n, biasPtr);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    auto launch = [&](auto rowCount, auto marlinTag) {
        constexpr int rows = decltype(rowCount)::value;
        const dim3 grid((k + 3) / 4, (n + rows - 1) / rows);
        BlockFp8FloatLinear<rows, decltype(marlinTag)::value><<<grid, 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(input.cudaData), w, biasPtr, static_cast<float *>(output.cudaData), n);
    };
    auto dispatch = [&](auto marlinTag) {
        if (n == 1) launch(std::integral_constant<int, 1>{}, marlinTag);
        else launch(std::integral_constant<int, 4>{}, marlinTag);
    };
    if (isMarlin) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    return cudaGetLastError() == cudaSuccess;
}

bool TryFastllmCudaBlockFp8LinearSwiglu(
    const Data &input, Data &weight, const Data &bias, Data &output)
{
    if (output.dataType != input.dataType) return false;
    if (input.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dims.empty() || output.dims.empty() || weight.dims.size() != 2) {
        return false;
    }
    const int m = input.dims.back();
    const int twoInter = weight.dims[0];
    if (m < 128 || (m % 128) != 0 || twoInter < 32 || (twoInter % 32) != 0 ||
        weight.dims[1] != m) {
        return false;
    }
    const int inter = twoInter >> 1;
    if (output.dims.back() != inter) return false;
    const uint64_t n64 = input.Count(0) / m;
    if (n64 == 0 || n64 > INT_MAX || output.Count(0) != n64 * inter) return false;
    const int n = static_cast<int>(n64);

    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupportsDtype(input.dataType)) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, twoInter, isMarlin)) return false;
    if ((inter % weight.blockK) != 0) return false;

    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || bias.Count(0) != uint64_t(twoInter) ||
            !cuda::low_latency::DenseData(bias, device)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }
    if (cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    cudaStream_t stream = cudaStreamPerThread;
    // Muse Glimmer FP8, including contiguous TP shards.
    if (input.dataType == DataType::BFLOAT16 && !isMarlin && !biasPtr &&
        m == 6656 && inter % 128 == 0 && weight.blockK == 128 &&
        FastllmCudaRuntimeArch() == 120) {
#if !defined(USE_ROCM) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if ((n == 1 || n == 2 || n == 4) &&
            AlignedBytes(input.cudaData, 16) && AlignedBytes(weight.cudaData, 16)) {
            if (n == 1) {
                Fp8GateUpDecodeSimt128CsKernel<1><<<inter / 4, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16 *>(input.cudaData),
                    static_cast<const uint8_t *>(weight.cudaData), scales,
                    static_cast<__nv_bfloat16 *>(output.cudaData), m, inter);
            } else if (n == 2) {
                Fp8GateUpDecodeSimt128CsKernel<2><<<inter / 4, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16 *>(input.cudaData),
                    static_cast<const uint8_t *>(weight.cudaData), scales,
                    static_cast<__nv_bfloat16 *>(output.cudaData), m, inter);
            } else {
                Fp8GateUpDecodeSimt128CsKernel<4><<<inter / 4, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16 *>(input.cudaData),
                    static_cast<const uint8_t *>(weight.cudaData), scales,
                    static_cast<__nv_bfloat16 *>(output.cudaData), m, inter);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (n >= 24 && AlignedBytes(input.cudaData, 16) && AlignedBytes(weight.cudaData, 16) &&
            AlignedBytes(output.cudaData, 16) &&
            LaunchFp8GateUpTma64x128S4<false>(
                device, input.cudaData, weight.cudaData, scales,
                static_cast<__nv_bfloat16 *>(output.cudaData), nullptr, nullptr, n, inter, stream)) {
            return true;
        }
#endif
        if (n >= 24 && inter % 256 == 0 && AlignedBytes(input.cudaData, 32)) {
            Fp8GateUpPrefill<<<dim3(8 * ((n + 31) / 32), inter / 256), 128, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData),
                static_cast<const uint8_t *>(weight.cudaData), scales,
                static_cast<__nv_bfloat16 *>(output.cudaData), n, inter);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    auto launch = [&](auto typeTag, auto mtTag) -> bool {
        using T = typename decltype(typeTag)::type;
        constexpr int MT = decltype(mtTag)::value;
        constexpr int KW = 4;
        const int mBlocks = (n + MT * 8 - 1) / (MT * 8);
        if (isMarlin) {
            Fp8LinearSwigluMarlinKernel<T, KW, MT><<<dim3(inter >> 4, mBlocks), KW * 32, 0, stream>>>(
                static_cast<const T *>(input.cudaData),
                static_cast<const uint32_t *>(weight.cudaData), scales, biasPtr,
                static_cast<T *>(output.cudaData), n, m, inter, weight.blockK);
        } else {
            Fp8LinearSwigluRowMajorKernel<T, KW, MT><<<dim3((inter + 7) >> 3, mBlocks), KW * 32, 0, stream>>>(
                static_cast<const T *>(input.cudaData),
                static_cast<const uint8_t *>(weight.cudaData), scales, biasPtr,
                static_cast<T *>(output.cudaData), n, m, inter, weight.blockK);
        }
        return cudaGetLastError() == cudaSuccess;
    };
    auto dMt = [&](auto typeTag) {
        if (n <= 8) return launch(typeTag, std::integral_constant<int, 1>{});
        if (n <= 16) return launch(typeTag, std::integral_constant<int, 2>{});
        return launch(typeTag, std::integral_constant<int, 4>{});
    };
    if (input.dataType == DataType::FLOAT16) return dMt(std::common_type<half>{});
    return dMt(std::common_type<__nv_bfloat16>{});
}

bool TryFastllmCudaBlockFp8LinearSwigluToFp8(
    const Data &input, Data &weight, void *quantOut, float *scalesOut, Data &workspace)
{
#if !defined(USE_ROCM) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (!quantOut || !scalesOut || input.dataType != DataType::BFLOAT16) return false;
    if (input.dims.empty() || weight.dims.size() != 2) return false;
    const int m = input.dims.back();
    const int twoInter = weight.dims[0];
    if (m != 6656 || twoInter < 256 || (twoInter & 1) != 0 || weight.dims[1] != m) return false;
    const int inter = twoInter >> 1;
    if ((inter % 128) != 0) return false;
    const uint64_t n64 = input.Count(0) / m;
    if (n64 < 8 || (n64 > 16 && n64 < 24) || n64 > INT_MAX) return false;
    const int n = static_cast<int>(n64);

    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (device != FastllmCudaGetDevice() || FastllmCudaRuntimeArch() != 120 ||
        !Fp8FusedImageSupportsDtype(DataType::BFLOAT16) ||
        !cuda::low_latency::DenseData(input, device)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, twoInter, isMarlin) || isMarlin ||
        weight.blockK != 128) {
        return false;
    }
    if (!AlignedBytes(input.cudaData, 16) || !AlignedBytes(weight.cudaData, 16) ||
        !AlignedBytes(quantOut, 4)) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;
    if (n <= 16) {
        return LaunchFp8GateUpDecodeToFp8(
            workspace, input.cudaData, weight.cudaData, scales,
            static_cast<uint8_t *>(quantOut), scalesOut, n, m, inter, cudaStreamPerThread);
    }
    return LaunchFp8GateUpTma64x128S4<true>(
        device, input.cudaData, weight.cudaData, scales,
        nullptr, static_cast<uint8_t *>(quantOut), scalesOut,
        n, inter, cudaStreamPerThread);
#else
    (void)input; (void)weight; (void)quantOut; (void)scalesOut; (void)workspace;
    return false;
#endif
}

bool CanFastllmCudaBlockFp8SwigluLinear(
    const Data &input, const Data &weight, const Data &bias, const Data &output)
{
    if (output.dataType != input.dataType) return false;
    if (input.dims.empty() || output.dims.empty() || weight.dims.size() != 2) return false;
    const int gateUp = input.dims.back();
    if (gateUp < 256 || (gateUp % 256) != 0) return false;
    const int m = gateUp >> 1;
    const int k = weight.dims[0];
    if (k <= 0 || weight.dims[1] != m || output.dims.back() != k) return false;
    if (weight.dataType != DataType::FP8_E4M3 || weight.blockM != 128 || weight.blockK <= 0 ||
        weight.IsRepacked || weight.scales.empty()) {
        return false;
    }
    if (!bias.dims.empty() && bias.dataType != DataType::FLOAT32) return false;
    CudaDeviceScope guard(input.dataDeviceIds);
    return Fp8FusedImageSupportsDtype(input.dataType);
}

bool TryFastllmCudaBlockFp8SwigluLinear(
    const Data &input, Data &weight, const Data &bias, Data &output,
    int n, int m, int k, bool addResidual)
{
    if (output.dataType != input.dataType) return false;
    if (n <= 0 || m < 128 || (m % 128) != 0 || k <= 0 ||
        input.dataDevice != DataDevice::CUDA || output.dataDevice != DataDevice::CUDA ||
        input.dims.empty() || input.dims.back() != 2 * m ||
        input.Count(0) != uint64_t(n) * (2 * m) ||
        output.Count(0) != uint64_t(n) * k) {
        return false;
    }
    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupportsDtype(input.dataType)) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, k, isMarlin)) return false;
    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || bias.Count(0) != uint64_t(k) ||
            !cuda::low_latency::DenseData(bias, device)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }
    if (cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    cudaStream_t stream = cudaStreamPerThread;

    // Single-kernel zero-scratch path for small batches (decode/verify graphs).
    if (n <= 32) {
        auto launchFused = [&](auto typeTag, auto mtTag, auto marlinTag) -> bool {
            using T = typename decltype(typeTag)::type;
            constexpr int MT = decltype(mtTag)::value;
            constexpr bool HM = decltype(marlinTag)::value;
            constexpr int KW = 4;
            const dim3 grid((k + 15) >> 4, (n + MT * 8 - 1) / (MT * 8));
            Fp8SwigluLinearFusedKernel<T, KW, MT, HM><<<grid, KW * 32, 0, stream>>>(
                static_cast<const T *>(input.cudaData), weight.cudaData, scales, biasPtr,
                static_cast<T *>(output.cudaData), n, m, k, weight.blockK, addResidual);
            return cudaGetLastError() == cudaSuccess;
        };
        auto dMarlin = [&](auto typeTag, auto mtTag) {
            if (isMarlin) return launchFused(typeTag, mtTag, std::true_type{});
            return launchFused(typeTag, mtTag, std::false_type{});
        };
        auto dMt = [&](auto typeTag) {
            if (n <= 8) return dMarlin(typeTag, std::integral_constant<int, 1>{});
            if (n <= 16) return dMarlin(typeTag, std::integral_constant<int, 2>{});
            return dMarlin(typeTag, std::integral_constant<int, 4>{});
        };
        if (input.dataType == DataType::FLOAT16) return dMt(std::common_type<half>{});
        return dMt(std::common_type<__nv_bfloat16>{});
    }

    // L2-tiled 2-stage path for larger batches: avoids recomputing SwiGLU across k/16 CTAs
    // while keeping bounded scratch and fusing bias + residual Add.
    const int tileRows = std::min(n, 256);
    ScratchGuard sg;
    if (FastllmCudaTryMalloc(&sg.ptr, size_t(tileRows) * m * 2) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }
    for (int first = 0; first < n; first += tileRows) {
        const int cnt = std::min(tileRows, n - first);
        const size_t total2 = size_t(cnt) * (m >> 1);
        if (input.dataType == DataType::FLOAT16) {
            const half *inTile = static_cast<const half *>(input.cudaData) + size_t(first) * (2 * m);
            half *outTile = static_cast<half *>(output.cudaData) + size_t(first) * k;
            Fp8BlockSwigluKernel<half><<<(total2 + 255) / 256, 256, 0, stream>>>(
                inTile, static_cast<half *>(sg.ptr), cnt, m);
            if (!LaunchBlock128Linear<half>(
                    static_cast<const half *>(sg.ptr), weight.cudaData, scales, biasPtr,
                    outTile, cnt, m, k, weight.blockK, isMarlin, addResidual, stream)) {
                return false;
            }
        } else {
            const __nv_bfloat16 *inTile = static_cast<const __nv_bfloat16 *>(input.cudaData) + size_t(first) * (2 * m);
            __nv_bfloat16 *outTile = static_cast<__nv_bfloat16 *>(output.cudaData) + size_t(first) * k;
            Fp8BlockSwigluKernel<__nv_bfloat16><<<(total2 + 255) / 256, 256, 0, stream>>>(
                inTile, static_cast<__nv_bfloat16 *>(sg.ptr), cnt, m);
            if (!LaunchBlock128Linear<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16 *>(sg.ptr), weight.cudaData, scales, biasPtr,
                    outTile, cnt, m, k, weight.blockK, isMarlin, addResidual, stream)) {
                return false;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool TryFastllmCudaBlockFp8RMSNormLinear(
    const Data &input, const Data &normWeight, float eps,
    Data *normOutput, Data &weight, const Data &bias,
    Data &output, int n, int m, int k)
{
    if (output.dataType != input.dataType) return false;
    if (n <= 0 || m < 128 || (m % 128) != 0 || k <= 0 || !std::isfinite(eps) || eps < 0.0f ||
        input.dataDevice != DataDevice::CUDA || normWeight.dataDevice != DataDevice::CUDA ||
        output.dataDevice != DataDevice::CUDA || input.dims.empty() || input.dims.back() != m ||
        input.Count(0) != uint64_t(n) * m || normWeight.dataType != DataType::FLOAT32 ||
        normWeight.Count(0) != uint64_t(m) || output.Count(0) != uint64_t(n) * k) {
        return false;
    }
    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupportsDtype(input.dataType)) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device) ||
        !cuda::low_latency::DenseData(normWeight, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    if (normOutput != nullptr) {
        if (normOutput->dataType != input.dataType || normOutput->dims != input.dims ||
            !cuda::low_latency::DenseData(*normOutput, device) ||
            cuda::low_latency::DataOverlap(*normOutput, input) ||
            cuda::low_latency::DataOverlap(*normOutput, normWeight) ||
            cuda::low_latency::DataOverlap(*normOutput, weight) ||
            cuda::low_latency::DataOverlap(*normOutput, output)) {
            return false;
        }
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, k, isMarlin)) return false;
    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || bias.Count(0) != uint64_t(k) ||
            !cuda::low_latency::DenseData(bias, device)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }
    if (cuda::low_latency::DataOverlap(output, input) ||
        cuda::low_latency::DataOverlap(output, normWeight) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    cudaStream_t stream = cudaStreamPerThread;

    // Case A: Materialize normOutput -> write normOutput once, then run W8A16 block-128 Linear from L2-hot normOutput.
    if (normOutput != nullptr) {
        if (input.dataType == DataType::FLOAT16) {
            Fp8RMSNormGenericKernel<half, true><<<n, 512, 0, stream>>>(
                static_cast<const half *>(input.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<half *>(normOutput->cudaData), nullptr, n, m, eps);
            return LaunchBlock128Linear<half>(
                static_cast<const half *>(normOutput->cudaData), weight.cudaData, scales, biasPtr,
                static_cast<half *>(output.cudaData), n, m, k, weight.blockK, isMarlin, false, stream);
        } else {
            Fp8RMSNormGenericKernel<__nv_bfloat16, true><<<n, 512, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(input.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<__nv_bfloat16 *>(normOutput->cudaData), nullptr, n, m, eps);
            return LaunchBlock128Linear<__nv_bfloat16>(
                static_cast<const __nv_bfloat16 *>(normOutput->cudaData), weight.cudaData, scales, biasPtr,
                static_cast<__nv_bfloat16 *>(output.cudaData), n, m, k, weight.blockK, isMarlin, false, stream);
        }
    }

    // Reuse up to 256 normalized rows across output tiles.
    const int tileRows = std::min(n, 256);
    ScratchGuard sg;
    if (FastllmCudaTryMalloc(&sg.ptr, size_t(tileRows) * m * 2) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        // Fallback to tiny invRms[n] scratch under extreme VRAM pressure when n <= 64.
        if (n <= 64 && FastllmCudaTryMalloc(&sg.ptr, size_t(n) * sizeof(float)) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            float *invRms = static_cast<float *>(sg.ptr);
            auto launchOnFly = [&](auto typeTag, auto mtTag, auto marlinTag) -> bool {
                using T = typename decltype(typeTag)::type;
                constexpr int MT = decltype(mtTag)::value;
                constexpr bool HM = decltype(marlinTag)::value;
                constexpr int KW = 4;
                Fp8RMSNormGenericKernel<T, false><<<n, 512, 0, stream>>>(
                    static_cast<const T *>(input.cudaData), nullptr, nullptr, invRms, n, m, eps);
                const dim3 grid((k + 15) >> 4, (n + MT * 8 - 1) / (MT * 8));
                Fp8InvRmsLinearKernel<T, KW, MT, HM><<<grid, KW * 32, 0, stream>>>(
                    static_cast<const T *>(input.cudaData), invRms,
                    static_cast<const float *>(normWeight.cudaData),
                    weight.cudaData, scales, biasPtr, static_cast<T *>(output.cudaData),
                    n, m, k, weight.blockK);
                return cudaGetLastError() == cudaSuccess;
            };
            auto dMarlin = [&](auto typeTag, auto mtTag) {
                if (isMarlin) return launchOnFly(typeTag, mtTag, std::true_type{});
                return launchOnFly(typeTag, mtTag, std::false_type{});
            };
            auto dMt = [&](auto typeTag) {
                if (n <= 8) return dMarlin(typeTag, std::integral_constant<int, 1>{});
                return dMarlin(typeTag, std::integral_constant<int, 2>{});
            };
            if (input.dataType == DataType::FLOAT16) return dMt(std::common_type<half>{});
            return dMt(std::common_type<__nv_bfloat16>{});
        }
        return false;
    }
    for (int first = 0; first < n; first += tileRows) {
        const int cnt = std::min(tileRows, n - first);
        if (input.dataType == DataType::FLOAT16) {
            const half *inTile = static_cast<const half *>(input.cudaData) + size_t(first) * m;
            half *outTile = static_cast<half *>(output.cudaData) + size_t(first) * k;
            Fp8RMSNormGenericKernel<half, true><<<cnt, 512, 0, stream>>>(
                inTile, static_cast<const float *>(normWeight.cudaData),
                static_cast<half *>(sg.ptr), nullptr, cnt, m, eps);
            if (!LaunchBlock128Linear<half>(
                    static_cast<const half *>(sg.ptr), weight.cudaData, scales, biasPtr,
                    outTile, cnt, m, k, weight.blockK, isMarlin, false, stream)) {
                return false;
            }
        } else {
            const __nv_bfloat16 *inTile = static_cast<const __nv_bfloat16 *>(input.cudaData) + size_t(first) * m;
            __nv_bfloat16 *outTile = static_cast<__nv_bfloat16 *>(output.cudaData) + size_t(first) * k;
            Fp8RMSNormGenericKernel<__nv_bfloat16, true><<<cnt, 512, 0, stream>>>(
                inTile, static_cast<const float *>(normWeight.cudaData),
                static_cast<__nv_bfloat16 *>(sg.ptr), nullptr, cnt, m, eps);
            if (!LaunchBlock128Linear<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16 *>(sg.ptr), weight.cudaData, scales, biasPtr,
                    outTile, cnt, m, k, weight.blockK, isMarlin, false, stream)) {
                return false;
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaBlockFp8RMSNormSmallLinearCanRun(
    const Data &input, const Data &normWeight, const Data &weight,
    const Data &bias, const Data &normOutput, const Data &output)
{
    if (!Fp8FusedImageSupportsDtype(input.dataType)) return false;
    if (weight.dataType != DataType::FP8_E4M3 || normWeight.dataType != DataType::FLOAT32 ||
        weight.dims.size() != 2 || input.dims.empty()) {
        return false;
    }
    const int D = weight.dims[1];
    const int N = weight.dims[0];
    if (D < 128 || (D % 128) != 0 || N < 1 || N > 256 || input.dims.back() != D ||
        (input.Count(0) % D) != 0 || normWeight.dims != std::vector<int>{D}) {
        return false;
    }
    const uint64_t rows = input.Count(0) / D;
    if (rows < 1 || rows > 64) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!cuda::low_latency::DenseData(input, dev) ||
        !cuda::low_latency::DenseData(normWeight, dev)) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, dev, D, N, isMarlin)) return false;
    if (!bias.dims.empty() &&
        (bias.dataType != DataType::FLOAT32 || bias.dims != std::vector<int>{N} ||
         !cuda::low_latency::DenseData(bias, dev))) {
        return false;
    }
    for (const Data *out : std::initializer_list<const Data *>{&normOutput, &output}) {
        if (out->multiDeviceData ||
            (out->cudaData && (!out->dataDeviceIds.empty() &&
                               (out->dataDeviceIds.size() != 1 || out->dataDeviceIds[0] != dev)))) {
            return false;
        }
        for (const Data *in : std::initializer_list<const Data *>{&input, &normWeight, &weight, &bias}) {
            if (out == in) return false;
            if (out->cudaData && in->cudaData && cuda::low_latency::DataOverlap(*out, *in)) return false;
        }
    }
    if (&normOutput == &output) return false;
    if (normOutput.cudaData && output.cudaData && cuda::low_latency::DataOverlap(normOutput, output)) {
        return false;
    }
    // Check scales are ready on device if capturing a CUDA graph.
    if (FastllmCudaGraphIsCapturingFast() &&
        (weight.extraCudaData.empty() || weight.extraCudaData[0] == nullptr)) {
        return false;
    }
    return true;
}

bool FastllmCudaBlockFp8RMSNormSmallLinear(
    const Data &input, const Data &normWeight, Data &weight,
    const Data &bias, Data &normOutput, Data &output, float eps)
{
    if (!FastllmCudaBlockFp8RMSNormSmallLinearCanRun(input, normWeight, weight, bias, normOutput, output)) {
        return false;
    }
    const int D = weight.dims[1];
    const int N = weight.dims[0];
    const int rows = static_cast<int>(input.Count(0) / D);
    const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, dev, D, N, isMarlin)) return false;
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;
    const float *biasPtr = bias.dims.empty() ? nullptr : static_cast<const float *>(bias.cudaData);

    // If weight was Marlin-packed (N >= 64 and N % 64 == 0), reuse RMSNormMaterialize + Marlin Linear!
    if (isMarlin) {
        return TryFastllmCudaBlockFp8RMSNormLinear(
            input, normWeight, eps, &normOutput, weight, bias, output, rows, D, N);
    }

    // Single-launch fused RMSNorm + Small Linear for row-major block-128 FP8 (e.g. N=16/32/64/128/256).
    const dim3 grid((N + 3) / 4, rows);
    cudaStream_t stream = cudaStreamPerThread;
    if (input.dataType == DataType::FLOAT16) {
        Fp8RMSNormSmallLinearKernel<half><<<grid, 256, 0, stream>>>(
            static_cast<const half *>(input.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            static_cast<const uint8_t *>(weight.cudaData), scales, biasPtr,
            static_cast<half *>(normOutput.cudaData), static_cast<half *>(output.cudaData),
            D, N, weight.blockK, eps);
    } else {
        Fp8RMSNormSmallLinearKernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(input.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            static_cast<const uint8_t *>(weight.cudaData), scales, biasPtr,
            static_cast<__nv_bfloat16 *>(normOutput.cudaData), static_cast<__nv_bfloat16 *>(output.cudaData),
            D, N, weight.blockK, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool TryFastllmCudaBlockFp8GdnOutputGateLinear(
    const Data &headMajorInput, const Data &normWeight,
    const Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    Data &weight, const Data &bias, Data &output,
    int n, int m, int k, bool addResidual)
{
    if (batch <= 0 || seqLen <= 0 || gateOffset < 0 || gateHeads <= 0 ||
        n != batch * seqLen || m != gateHeads * 128 || m <= 0 || k <= 0 ||
        (m % 128) != 0 || !std::isfinite(eps) || eps < 0.0f ||
        headMajorInput.dataDevice != DataDevice::CUDA ||
        combinedGateInput.dataDevice != DataDevice::CUDA ||
        normWeight.dataDevice != DataDevice::CUDA ||
        output.dataDevice != DataDevice::CUDA ||
        headMajorInput.dataType != DataType::FLOAT16 ||
        combinedGateInput.dataType != DataType::FLOAT16 ||
        normWeight.dataType != DataType::FLOAT32 ||
        output.dataType != DataType::FLOAT16 ||
        normWeight.Count(0) != 128 ||
        headMajorInput.dims.size() != 4 ||
        headMajorInput.dims[0] != batch || headMajorInput.dims[1] != gateHeads ||
        headMajorInput.dims[2] < seqLen || headMajorInput.dims[3] != 128 ||
        combinedGateInput.dims.empty() ||
        output.dims.empty() || output.dims.back() != k ||
        output.Count(0) != uint64_t(n) * k) {
        return false;
    }
    const int gateStride = combinedGateInput.dims.back();
    if (gateOffset > gateStride || m > gateStride - gateOffset ||
        combinedGateInput.Count(0) != uint64_t(n) * gateStride) {
        return false;
    }
    const int device = headMajorInput.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : headMajorInput.dataDeviceIds[0];
    CudaDeviceScope guard(headMajorInput.dataDeviceIds);
    if (!Fp8FusedImageSupports()) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(headMajorInput, device) ||
        !cuda::low_latency::DenseData(combinedGateInput, device) ||
        !cuda::low_latency::DenseData(normWeight, device) ||
        !cuda::low_latency::DenseData(output, device)) {
        return false;
    }
    if ((gateStride & 3) != 0 || (gateOffset & 3) != 0) {
        return false;
    }
    bool isMarlin = false;
    if (!ValidBlock128Fp8Weight(weight, device, m, k, isMarlin)) return false;
    const float *biasPtr = nullptr;
    if (!bias.dims.empty()) {
        if (bias.dataType != DataType::FLOAT32 || bias.Count(0) != uint64_t(k) ||
            !cuda::low_latency::DenseData(bias, device)) {
            return false;
        }
        biasPtr = static_cast<const float *>(bias.cudaData);
    }
    if (cuda::low_latency::DataOverlap(output, headMajorInput) ||
        cuda::low_latency::DataOverlap(output, combinedGateInput) ||
        cuda::low_latency::DataOverlap(output, normWeight) ||
        cuda::low_latency::DataOverlap(output, weight) ||
        (!bias.dims.empty() && cuda::low_latency::DataOverlap(output, bias))) {
        return false;
    }
    const float *scales = FastllmCudaBlockFp8Scales(weight);
    if (!scales) return false;

    const int tileRows = std::min(n, 256);
    ScratchGuard sg;
    if (FastllmCudaTryMalloc(&sg.ptr, size_t(tileRows) * m * sizeof(half)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }

    cudaStream_t stream = cudaStreamPerThread;
    constexpr int WARPS = 8;
    for (int first = 0; first < n; first += tileRows) {
        const int cnt = std::min(tileRows, n - first);
        const int tasks = cnt * gateHeads;
        Fp8GdnOutputGateToHalfKernel<WARPS><<<(tasks + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(
            static_cast<const half *>(headMajorInput.cudaData),
            static_cast<const float *>(normWeight.cudaData),
            static_cast<const half *>(combinedGateInput.cudaData),
            static_cast<half *>(sg.ptr),
            first, cnt, seqLen, headMajorInput.dims[2],
            gateStride, gateOffset, gateHeads, eps);
        half *outTile = static_cast<half *>(output.cudaData) + size_t(first) * k;
        if (!LaunchBlock128Linear<half>(
                static_cast<const half *>(sg.ptr), weight.cudaData, scales, biasPtr,
                outTile, cnt, m, k, weight.blockK, isMarlin, addResidual, stream)) {
            return false;
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace fastllm
