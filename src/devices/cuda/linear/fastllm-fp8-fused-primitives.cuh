#pragma once

#include "fastllm.h"
#include "fastllm-cuda.cuh"
#include "../low_latency/data_layout.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace fastllm::fp8_fused {

static inline bool AlignedBytes(const void *ptr, size_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1u)) == 0u;
}

static inline bool ValidBlock128Fp8Weight(const Data &w, int device, int m, int k, bool &isMarlin) {
    if (w.dataType != DataType::FP8_E4M3 || w.dims.size() != 2 || w.dims[0] != k || w.dims[1] != m ||
        m <= 0 || m % 128 != 0 || k <= 0 || w.blockM != 128 || w.blockK <= 0 ||
        !cuda::low_latency::DenseData(w, device)) return false;

    isMarlin = FastllmCudaHasFp8MarlinLayout(w);
    if (isMarlin) {
        if (k % 64 != 0 || w.blockK != 128) return false;
    } else if (w.blockK != 128 && !(k < 128 && w.blockK >= k)) {
        return false;
    }
    const size_t scaleRows = (size_t(k) + w.blockK - 1) / w.blockK;
    return w.scales.size() == scaleRows * (m / 128);
}

static inline bool ValidBlock128Fp8RowMajor(const Data &w, int device, int m, int k) {
    bool isMarlin;
    return ValidBlock128Fp8Weight(w, device, m, k, isMarlin) && !isMarlin;
}

// The probe shares the translation unit's CUDA image with the fused kernels.
// JIT on a newer GPU cannot enable code omitted by its original __CUDA_ARCH__.
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
static __global__ void Fp8FusedImageProbe() {}
#endif

static inline bool Fp8FusedImageSupports(int minimumArch = 75) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    const int device = FastllmCudaGetDevice();
    static thread_local int cachedDevice = -1, imageArch = 0;
    if (device != cachedDevice) {
        cudaFuncAttributes image{};
        if (cudaFuncGetAttributes(&image, Fp8FusedImageProbe) != cudaSuccess) return false;
        imageArch = image.ptxVersion;
        cachedDevice = device;
    }
    return imageArch >= minimumArch;
#endif
}

// Compile-time scale multiplier for E4M3 -> FP16 decoding:
// - SM89+: hardware `cvt.rn.f16x2.e4m3x2` produces exact FP16 values (scale = 1.0f).
// - SM75/80/86: bit-exact E4M3 -> FP16 * 2^-8 shift decode (scale = 256.0f).
//   Verified exact for all 254 finite E4M3fn values (normal, subnormal, and zero).
__device__ __forceinline__ float Fp8HalfScaleMultiplier() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return 1.0f;
#else
    return 256.0f;
#endif
}

__device__ __forceinline__ uint32_t DecodeE4m3LowPairU32(uint32_t w4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t pair;
    const uint16_t lo = static_cast<uint16_t>(w4);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(lo));
    return pair;
#else
    const uint32_t q = __byte_perm(w4, 0u, 0x1404u);
    return (q & 0x80008000u) | ((q & 0x7F007F00u) >> 1);
#endif
}

__device__ __forceinline__ uint32_t DecodeE4m3HighPairU32(uint32_t w4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t pair;
    const uint16_t hi = static_cast<uint16_t>(w4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(hi));
    return pair;
#else
    const uint32_t q = __byte_perm(w4, 0u, 0x3424u);
    return (q & 0x80008000u) | ((q & 0x7F007F00u) >> 1);
#endif
}

// Marlin packed word holds (byte0: k=2t, byte1: k=2t+8, byte2: k=2t+1, byte3: k=2t+9).
// Low returns pair (byte0, byte2) = (2t, 2t+1); High returns pair (byte1, byte3) = (2t+8, 2t+9).
__device__ __forceinline__ uint32_t DecodeMarlinLowPairU32(uint32_t q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t codes = static_cast<uint16_t>(__byte_perm(q, 0u, 0x0020u));
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(codes));
    return pair;
#else
    const uint32_t x = (q & 0x00FF00FFu) << 8;
    return (x & 0x80008000u) | ((x & 0x7F007F00u) >> 1);
#endif
}

__device__ __forceinline__ uint32_t DecodeMarlinHighPairU32(uint32_t q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t codes = static_cast<uint16_t>(__byte_perm(q, 0u, 0x0031u));
    uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(codes));
    return pair;
#else
    const uint32_t y = q & 0xFF00FF00u;
    return (y & 0x80008000u) | ((y & 0x7F007F00u) >> 1);
#endif
}

// FP32 activation paths never round the multiplicand to a Tensor Core input.
// A warp reads one full 128-weight scale group and reuses it across Rows tokens.
struct FloatProjectionWeight {
    const uint32_t *words;
    const float *scales;
    int inner, columns, blockK;
};

inline FloatProjectionWeight FloatWeight(const Data &w, const float *scales) {
    return {static_cast<const uint32_t *>(w.cudaData), scales, w.dims[1], w.dims[0], w.blockK};
}

__device__ __forceinline__ float E4m3Float(uint32_t byte) {
    const unsigned mag = byte & 127u;
    const unsigned bits = mag == 127 ? 0x7fc00000u : 0x3c000000u + (mag << 20);
    const unsigned value = mag < 8 ? __float_as_uint(float(mag) * 0x1p-9f) : bits;
    return __uint_as_float(((byte & 128u) << 24) | value);
}

template<int Rows, bool Marlin>
__device__ __forceinline__ void FloatWarpProjection(
        const FloatProjectionWeight &w, const float *x, int col, int validRows, float (&sum)[Rows],
        int firstBlock = 0, int blockStride = 1) {
    const int lane = threadIdx.x & 31;
    const int blocks = w.inner / 128;
    const float *scales = w.scales + size_t(col / w.blockK) * blocks;
    for (int kb = firstBlock; kb < blocks; kb += blockStride) {
        uint32_t packed;
        int offset;
        if constexpr (Marlin) {
            const size_t tile = size_t(kb * 8 + lane / 4) * (w.columns / 64) + col / 64;
            const int word = (col % 8) * 32 + (lane % 4) * 8 + ((col % 64) / 16) * 2 + (col / 8) % 2;
            packed = __ldg(w.words + tile * 256 + word);
            offset = kb * 128 + (lane / 4) * 16 + (lane % 4) * 2;
        } else {
            packed = __ldg(w.words + size_t(col) * (w.inner / 4) + kb * 32 + lane);
            offset = kb * 128 + lane * 4;
        }
        const float scale = __ldg(scales + kb);
        const float4 weights = {E4m3Float(packed) * scale, E4m3Float(packed >> 8) * scale,
                                E4m3Float(packed >> 16) * scale, E4m3Float(packed >> 24) * scale};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float *src = x + size_t(min(r, validRows - 1)) * w.inner + offset;
            float4 a;
            if constexpr (Marlin) {
                const float2 lo = __ldg(reinterpret_cast<const float2 *>(src));
                const float2 hi = __ldg(reinterpret_cast<const float2 *>(src + 8));
                a = {lo.x, hi.x, lo.y, hi.y};
            } else {
                a = __ldg(reinterpret_cast<const float4 *>(src));
            }
            sum[r] = fmaf(a.x, weights.x, sum[r]);
            sum[r] = fmaf(a.y, weights.y, sum[r]);
            sum[r] = fmaf(a.z, weights.z, sum[r]);
            sum[r] = fmaf(a.w, weights.w, sum[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 16; i; i >>= 1) sum[r] += __shfl_down_sync(0xffffffffu, sum[r], i);
    }
}

// Exact zero-underflow E4M3 -> BF16 decode (scale multiplier = 1.0f) for SM80+ BF16 MMA.
__device__ __forceinline__ uint16_t DecodeE4m3ToBf16Bits(uint32_t code) {
    const uint32_t mag = code & 127u;
    const uint32_t sign = (code & 128u) << 8;
    if (mag >= 8u) {
        return static_cast<uint16_t>(sign | (0x3C00u + (mag << 4)));
    }
    if (mag == 0u) return static_cast<uint16_t>(sign);
    // Subnormal E4M3: mag * 2^-9 -> exact BF16 float bits top 16 bits.
    const float v = static_cast<float>(mag) * 0x1p-9f;
    return static_cast<uint16_t>(sign | (__float_as_uint(v) >> 16));
}

__device__ __forceinline__ uint32_t DecodeE4m3PairBf16U32(uint32_t b0, uint32_t b1) {
    return static_cast<uint32_t>(DecodeE4m3ToBf16Bits(b0)) |
           (static_cast<uint32_t>(DecodeE4m3ToBf16Bits(b1)) << 16);
}

__device__ __forceinline__ void MmaHalfF32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void MmaBf16F32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void PrefetchGlobalL1(const void *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

// Compute 128-K block dot product for SubsW * 16 output rows x MTiles * 8 input rows
// from row-major FP8 weight pointers w0[s] (rows base+s*16+g) and w1[s] (rows base+s*16+g+8).
template <typename InT, int MTiles, int SubsW, bool StreamWeights = false>
__device__ __forceinline__ void DotRowMajorBlock128Half(
    const uint8_t *const (&w0)[SubsW],
    const uint8_t *const (&w1)[SubsW],
    const bool (&valid0)[SubsW],
    const bool (&valid1)[SubsW],
    const InT *xBase,
    const int (&tok)[MTiles],
    int m, int kBlockOff, int offset,
    float (&acc)[SubsW][MTiles][4])
{
    static_assert(std::is_same_v<InT, half>, "FP16 MMA requires FP16 activations");
    auto loadWeight = [](const uint8_t *p) {
        const auto *v = reinterpret_cast<const uint4 *>(p);
        if constexpr (StreamWeights) return __ldcg(v);
        else return __ldg(v);
    };
    uint4 aw0[SubsW], bw0[SubsW], aw1[SubsW], bw1[SubsW];
#pragma unroll
    for (int s = 0; s < SubsW; ++s) {
        aw0[s] = valid0[s] ? loadWeight(w0[s] + kBlockOff + offset) : make_uint4(0, 0, 0, 0);
        bw0[s] = valid1[s] ? loadWeight(w1[s] + kBlockOff + offset) : make_uint4(0, 0, 0, 0);
        aw1[s] = valid0[s] ? loadWeight(w0[s] + kBlockOff + 64 + offset) : make_uint4(0, 0, 0, 0);
        bw1[s] = valid1[s] ? loadWeight(w1[s] + kBlockOff + 64 + offset) : make_uint4(0, 0, 0, 0);
    }

#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int kBase = kBlockOff + ki * 64 + offset;
#pragma unroll
        for (int halfK = 0; halfK < 2; ++halfK) {
            uint4 xv[MTiles];
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                xv[mt] = __ldg(reinterpret_cast<const uint4 *>(xBase + size_t(tok[mt]) * m + kBase + halfK * 8));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = halfK * 2 + q;
#pragma unroll
                for (int s = 0; s < SubsW; ++s) {
                    const uint4 &aVec = (ki == 0) ? aw0[s] : aw1[s];
                    const uint4 &bVec = (ki == 0) ? bw0[s] : bw1[s];
                    const uint32_t wr0 = (p == 0) ? aVec.x : (p == 1 ? aVec.y : (p == 2 ? aVec.z : aVec.w));
                    const uint32_t wr1 = (p == 0) ? bVec.x : (p == 1 ? bVec.y : (p == 2 ? bVec.z : bVec.w));
                    const uint32_t wf[4] = {
                        DecodeE4m3LowPairU32(wr0),
                        DecodeE4m3LowPairU32(wr1),
                        DecodeE4m3HighPairU32(wr0),
                        DecodeE4m3HighPairU32(wr1)
                    };
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        const uint32_t x0 = (q == 0) ? xv[mt].x : xv[mt].z;
                        const uint32_t x1 = (q == 0) ? xv[mt].y : xv[mt].w;
                        MmaHalfF32(acc[s][mt], wf, x0, x1);
                    }
                }
            }
        }
    }
}

// Compute 128-K block dot product for SubsW * 16 output rows (SubsW = 1 or 2)
// from Marlin-packed FP8 weight. Requires baseRow % (SubsW * 16) == 0, k % 64 == 0, m % 128 == 0.
template <typename InT, int MTiles, int SubsW, bool Streaming = false>
__device__ __forceinline__ void DotMarlinBlock128Half(
    const uint32_t *wMarlin,
    int nTiles, int nTile, int subBase,
    const InT *xBase,
    const int (&tok)[MTiles],
    int m, int kb, int g, int t,
    float (&acc)[SubsW][MTiles][4])
{
    static_assert(std::is_same_v<InT, half>, "FP16 MMA requires FP16 activations");
    static_assert(SubsW == 1 || SubsW == 2, "DotMarlinBlock128Half supports SubsW == 1 or 2");
    const size_t kTileStride = size_t(nTiles) * 256;
    const int wordBase = g * 32 + t * 8 + subBase * 2;
    size_t tileOff = (size_t(kb * 8) * nTiles + nTile) * 256 + wordBase;

#pragma unroll
    for (int t8 = 0; t8 < 8; ++t8) {
        const int kBase = kb * 128 + t8 * 16;
        uint32_t x0v[MTiles], x1v[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const InT *xr = xBase + size_t(tok[mt]) * m + kBase + t * 2;
            x0v[mt] = __ldg(reinterpret_cast<const uint32_t *>(xr));
            x1v[mt] = __ldg(reinterpret_cast<const uint32_t *>(xr + 8));
        }
        if constexpr (SubsW == 1) {
            const uint2 wq = __ldg(reinterpret_cast<const uint2 *>(wMarlin + tileOff));
            const uint32_t wf[4] = {
                DecodeMarlinLowPairU32(wq.x),
                DecodeMarlinLowPairU32(wq.y),
                DecodeMarlinHighPairU32(wq.x),
                DecodeMarlinHighPairU32(wq.y)
            };
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                MmaHalfF32(acc[0][mt], wf, x0v[mt], x1v[mt]);
            }
        } else {
            const auto *words = reinterpret_cast<const uint4 *>(wMarlin + tileOff);
            const uint4 wq = Streaming ? __ldcs(words) : __ldg(words);
            const uint32_t wf0[4] = {
                DecodeMarlinLowPairU32(wq.x),
                DecodeMarlinLowPairU32(wq.y),
                DecodeMarlinHighPairU32(wq.x),
                DecodeMarlinHighPairU32(wq.y)
            };
            const uint32_t wf1[4] = {
                DecodeMarlinLowPairU32(wq.z),
                DecodeMarlinLowPairU32(wq.w),
                DecodeMarlinHighPairU32(wq.z),
                DecodeMarlinHighPairU32(wq.w)
            };
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                MmaHalfF32(acc[0][mt], wf0, x0v[mt], x1v[mt]);
                MmaHalfF32(acc[1][mt], wf1, x0v[mt], x1v[mt]);
            }
        }
        tileOff += kTileStride;
    }
}

// Compute 128-K block dot product for SubsW * 16 output rows x MTiles * 8 BF16 input rows (SM80+).
// Expand two bytes from E4M3 to BF16 lanes. The power-of-two multiply
// normalizes FP8 subnormals and preserves the scalar decoder's signed zeros.
template<bool Packed, int Shift>
__device__ __forceinline__ uint32_t DecodeE4m3Bf16Pair(uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Packed) {
        unsigned bytes = __byte_perm(word, 0, Shift == 0 ? 0x4140 : 0x4342);
        unsigned bits = ((bytes & 0x007f007fu) << 4) | ((bytes & 0x00800080u) << 8);
        unsigned result;
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(bits), "r"(0x7b807b80u));
        return result;
    }
#endif
    return DecodeE4m3PairBf16U32((word >> Shift) & 255u, (word >> (Shift + 8)) & 255u);
}

template <int MTiles, int SubsW, bool Packed = false>
__device__ __forceinline__ void DotRowMajorBlock128Bf16(
    const uint8_t *const (&w0)[SubsW],
    const uint8_t *const (&w1)[SubsW],
    const bool (&valid0)[SubsW],
    const bool (&valid1)[SubsW],
    const __nv_bfloat16 *xBase,
    const int (&tok)[MTiles],
    int m, int kBlockOff, int offset,
    float (&acc)[SubsW][MTiles][4])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 aw0[SubsW], bw0[SubsW], aw1[SubsW], bw1[SubsW];
#pragma unroll
    for (int s = 0; s < SubsW; ++s) {
        aw0[s] = valid0[s] ? __ldg(reinterpret_cast<const uint4 *>(w0[s] + kBlockOff + offset)) : make_uint4(0, 0, 0, 0);
        bw0[s] = valid1[s] ? __ldg(reinterpret_cast<const uint4 *>(w1[s] + kBlockOff + offset)) : make_uint4(0, 0, 0, 0);
        aw1[s] = valid0[s] ? __ldg(reinterpret_cast<const uint4 *>(w0[s] + kBlockOff + 64 + offset)) : make_uint4(0, 0, 0, 0);
        bw1[s] = valid1[s] ? __ldg(reinterpret_cast<const uint4 *>(w1[s] + kBlockOff + 64 + offset)) : make_uint4(0, 0, 0, 0);
    }

#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int kBase = kBlockOff + ki * 64 + offset;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && CUDART_VERSION >= 13000
        // The packed prefill path guarantees 32-byte-aligned rows and offsets.
        // Fetch both halves together without changing the MMA reduction order.
        uint4 pair[MTiles][2];
        if constexpr (Packed) {
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                const auto *src = xBase + size_t(tok[mt]) * m + kBase;
                auto &lo = pair[mt][0], &hi = pair[mt][1];
                asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                    : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                      "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w) : "l"(src));
            }
        }
#endif
#pragma unroll
        for (int halfK = 0; halfK < 2; ++halfK) {
            uint4 xv[MTiles];
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && CUDART_VERSION >= 13000
                if constexpr (Packed) {
                    xv[mt] = pair[mt][halfK];
                    continue;
                }
#endif
                xv[mt] = __ldg(reinterpret_cast<const uint4 *>(xBase + size_t(tok[mt]) * m + kBase + halfK * 8));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = halfK * 2 + q;
#pragma unroll
                for (int s = 0; s < SubsW; ++s) {
                    const uint4 &aVec = (ki == 0) ? aw0[s] : aw1[s];
                    const uint4 &bVec = (ki == 0) ? bw0[s] : bw1[s];
                    const uint32_t wr0 = (p == 0) ? aVec.x : (p == 1 ? aVec.y : (p == 2 ? aVec.z : aVec.w));
                    const uint32_t wr1 = (p == 0) ? bVec.x : (p == 1 ? bVec.y : (p == 2 ? bVec.z : bVec.w));
                    const uint32_t wf[4] = {
                        DecodeE4m3Bf16Pair<Packed, 0>(wr0), DecodeE4m3Bf16Pair<Packed, 0>(wr1),
                        DecodeE4m3Bf16Pair<Packed, 16>(wr0), DecodeE4m3Bf16Pair<Packed, 16>(wr1)
                    };
#pragma unroll
                    for (int mt = 0; mt < MTiles; ++mt) {
                        const uint32_t x0 = (q == 0) ? xv[mt].x : xv[mt].z;
                        const uint32_t x1 = (q == 0) ? xv[mt].y : xv[mt].w;
                        MmaBf16F32(acc[s][mt], wf, x0, x1);
                    }
                }
            }
        }
    }
#else
    (void)w0; (void)w1; (void)valid0; (void)valid1; (void)xBase; (void)tok; (void)m; (void)kBlockOff; (void)offset; (void)acc;
#endif
}

template <int MTiles, int SubsW>
__device__ __forceinline__ void DotMarlinBlock128Bf16(
    const uint32_t *wMarlin,
    int nTiles, int nTile, int subBase,
    const __nv_bfloat16 *xBase,
    const int (&tok)[MTiles],
    int m, int kb, int g, int t,
    float (&acc)[SubsW][MTiles][4])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(SubsW == 1 || SubsW == 2, "DotMarlinBlock128Bf16 supports SubsW == 1 or 2");
    const size_t kTileStride = size_t(nTiles) * 256;
    const int wordBase = g * 32 + t * 8 + subBase * 2;
    size_t tileOff = (size_t(kb * 8) * nTiles + nTile) * 256 + wordBase;

#pragma unroll
    for (int t8 = 0; t8 < 8; ++t8) {
        const int kBase = kb * 128 + t8 * 16;
        uint32_t x0v[MTiles], x1v[MTiles];
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            const __nv_bfloat16 *xr = xBase + size_t(tok[mt]) * m + kBase + t * 2;
            x0v[mt] = __ldg(reinterpret_cast<const uint32_t *>(xr));
            x1v[mt] = __ldg(reinterpret_cast<const uint32_t *>(xr + 8));
        }
        auto decodeWord = [](uint32_t q, uint32_t &lo, uint32_t &hi) {
            lo = DecodeE4m3PairBf16U32(q & 255u, (q >> 16) & 255u);
            hi = DecodeE4m3PairBf16U32((q >> 8) & 255u, q >> 24);
        };
        if constexpr (SubsW == 1) {
            const uint2 wq = __ldg(reinterpret_cast<const uint2 *>(wMarlin + tileOff));
            uint32_t wf[4];
            decodeWord(wq.x, wf[0], wf[2]);
            decodeWord(wq.y, wf[1], wf[3]);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                MmaBf16F32(acc[0][mt], wf, x0v[mt], x1v[mt]);
            }
        } else {
            const uint4 wq = __ldg(reinterpret_cast<const uint4 *>(wMarlin + tileOff));
            uint32_t wf0[4], wf1[4];
            decodeWord(wq.x, wf0[0], wf0[2]);
            decodeWord(wq.y, wf0[1], wf0[3]);
            decodeWord(wq.z, wf1[0], wf1[2]);
            decodeWord(wq.w, wf1[1], wf1[3]);
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                MmaBf16F32(acc[0][mt], wf0, x0v[mt], x1v[mt]);
                MmaBf16F32(acc[1][mt], wf1, x0v[mt], x1v[mt]);
            }
        }
        tileOff += kTileStride;
    }
#else
    (void)wMarlin; (void)nTiles; (void)nTile; (void)subBase; (void)xBase; (void)tok; (void)m; (void)kb; (void)g; (void)t; (void)acc;
#endif
}

} // namespace fastllm::fp8_fused
