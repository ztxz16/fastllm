#include "fastllm-block16-experts.cuh"
#include "devices/cuda/fastllm-kernel-benchmark.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
#include <cuda_fp8.h>
#endif

namespace fastllm::cuda::block16 {
namespace {
struct Packed {
    unsigned *codes;
    unsigned char *scales;
    float *row;
};

#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
__device__ float warpMax(float x) {
    for (int d = 16; d; d /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}
template <bool Gate> __device__ float inputValue(const half *x, int row, int col, int width, float limit) {
    if constexpr (!Gate)
        return __half2float(x[size_t(row) * width + col]);
    const half *pair = x + size_t(row) * 2 * width + col;
    float a = __half2float(pair[0]), b = __half2float(pair[width]);
    if (limit > 0) {
        a = fminf(a, limit);
        b = fminf(fmaxf(b, -limit), limit);
    }
    return __half2float(__float2half_rn(a / (1.f + expf(-a)) * b));
}
// Store the four K values of each FP8 MMA lane consecutively in Marlin's K permutation.
template <bool Eight, bool Gate>
__device__ void quantizeRow(const void *input, Packed out, int width, float limit, bool floatInput = false) {
#if __CUDA_ARCH__ >= 1200
    const int row = blockIdx.x, tid = threadIdx.x, groups = width / 16;
    extern __shared__ float values[];
    __shared__ float peaks[8];
    float peak = 0;
    for (int col = tid; col < width; col += blockDim.x) {
        const float x =
            (!Gate && floatInput)
                ? __half2float(__float2half_rz(static_cast<const float *>(input)[size_t(row) * width + col]))
                : inputValue<Gate>(static_cast<const half *>(input), row, col, width, limit);
        values[col] = x;
        peak = fmaxf(peak, fabsf(x));
    }
    peak = warpMax(peak);
    if (!(tid % 32))
        peaks[tid / 32] = peak;
    __syncthreads();
    const int nWarps = blockDim.x >> 5;
    float maxPeak = peaks[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w < nWarps) maxPeak = fmaxf(maxPeak, peaks[w]);
    }
    const float outer = maxPeak / (Eight ? 448.f : 1536.f);
    if (!tid)
        out.row[row] = outer;
    const float inv = outer > 0 ? 1.f / outer : 0.f;
    for (int i = tid; i < (Eight ? width / 4 : width / 8); i += blockDim.x) {
        unsigned word = 0;
        if constexpr (Eight) {
            const int col = (i / 4) * 16 + (i % 4) * 2;
            const float *x = values + col;
            unsigned short lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(lo) : "f"(x[0] * inv), "f"(x[8] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(hi) : "f"(x[1] * inv), "f"(x[9] * inv));
            word = unsigned(lo) | (unsigned(hi) << 16);
        } else {
            const int col = i * 8;
            float m = 0;
            for (int j = 0; j < 8; ++j)
                m = fmaxf(m, fabsf(values[col + j]));
            m = fmaxf(m, __shfl_xor_sync(__activemask(), m, 1));
            __nv_fp8_e4m3 scale(fminf(448.f, m * inv / 6.f));
            const float mul = scale.__x ? inv / float(scale) : 0.f;
            if (!(i & 1))
                out.scales[size_t(row) * groups + i / 2] = scale.__x;
            for (int j = 0; j < 8; j += 2) {
                unsigned pair;
                asm("{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%2,%1; cvt.u32.u8 %0,p;}"
                    : "=r"(pair)
                    : "f"(values[col + j] * mul), "f"(values[col + j + 1] * mul));
                word |= pair << (4 * j);
            }
        }
        out.codes[size_t(row) * (Eight ? width / 4 : width / 8) + i] = word;
    }
#endif
}
template <bool Eight, bool Gate>
__global__ void quantize(const void *input, Packed out, int width, float limit, const int *ids, int experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
    // Launch dependent down-projection CTAs immediately so they prefetch down weights into L2
    // while quantize computes SwiGLU + activation quantization. Their cudaGridDependencySynchronize()
    // still waits for all quantize CTAs to exit and flush writes.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (unsigned(ids[blockIdx.x]) < unsigned(experts))
        quantizeRow<Eight, Gate>(input, out, width, limit);
}
template <bool Eight>
__global__ void prepare(const void *input, Packed q, int width, bool fp32, const int *ids, Routes r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (blockIdx.x < unsigned(r.rows)) {
        quantizeRow<Eight, false>(input, q, width, 0.f, fp32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int tid = threadIdx.x, nThreads = blockDim.x, warp = tid >> 5, lane = tid & 31, total = r.rows * r.top;
    extern __shared__ float values[];
    auto *counts = reinterpret_cast<int *>(values), *rank = counts + r.expertCount;
    __shared__ int prefix[8], offset;
    if (!tid)
        offset = 0;
    for (int e = tid; e < r.expertCount; e += nThreads)
        counts[e] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += nThreads) {
        const int e = ids[i];
        if (unsigned(e) < unsigned(r.expertCount))
            rank[i] = atomicAdd(counts + e, 1);
    }
    __syncthreads();
    for (int first = 0; first < r.expertCount; first += nThreads) {
        const int e = first + tid, count = e < r.expertCount ? counts[e] : 0, padded = (count + 7) & ~7;
        int v = padded;
#pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            int n = __shfl_up_sync(0xffffffff, v, d);
            if (lane >= d)
                v += n;
        }
        // Every warp must read the current tile base before the last warp advances it.
        int start = offset + v - padded;
        if (lane == 31)
            prefix[warp] = v;
        __syncthreads();
        for (int w = 0; w < warp; ++w)
            start += prefix[w];
        if (tid == nThreads - 1)
            offset = start + padded;
        if (e < r.expertCount) {
            counts[e] = start;
            for (int j = count; j < padded; ++j)
                r.sorted[start + j] = total;
            for (int j = 0; j < count; j += 8)
                r.experts[(start + j) / 8] = e;
        }
        __syncthreads();
    }
    for (int i = tid; i < total; i += nThreads) {
        int e = ids[i];
        if (unsigned(e) < unsigned(r.expertCount))
            r.sorted[counts[e] + rank[i]] = i;
    }
    if (!tid)
        *r.padded = offset;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ unsigned gatherFp8(unsigned selector) {
    const unsigned pos = __byte_perm(0x3c383000U, 0x4c484440U, selector & 0x7777);
    return pos | ((selector & 8) << 4) | ((selector & 0x80) << 8) | ((selector & 0x800) << 12) |
           ((selector & 0x8000) << 16);
}
__device__ __forceinline__ void mma8(float *v, unsigned a, unsigned b, unsigned x) {
#if __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
        : "r"(a), "r"(b), "r"(x), "f"(0.f));
#endif
}
__device__ __forceinline__ void mma4(float *v, const unsigned *a, unsigned x, unsigned y, unsigned sa,
                                     unsigned sb) {
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||       \
                              defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    const unsigned short z = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%12},{%11,%11};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y), "r"(sa), "h"(z), "r"(sb));
#endif
}
__device__ __forceinline__ unsigned unpackEight(const unsigned *w, int shift) {
    unsigned lo = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned a = w[i] >> shift;
        lo |= ((a & 15) | ((a >> 12) & 0xf0)) << (i * 8);
    }
    return lo;
}
__device__ __forceinline__ unsigned scaleAt(uint2 scales, int panel, bool upper) {
    const int pos = (panel / 2) * 4 + (panel % 2) + 2 * upper;
    return ((pos < 4 ? scales.x : scales.y) >> (8 * (pos % 4))) & 255;
}
__device__ __forceinline__ float normalScale(unsigned encoded) {
    return __half2float(__ushort_as_half(encoded << 7)) * (1.f / 128.f);
}
__device__ __forceinline__ float normalScaleUnscaled(unsigned encoded) {
    return __half2float(__ushort_as_half(encoded << 7));
}

__device__ __forceinline__ uint4 ldWeightStreaming(const uint4 *ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#else
    v = __ldg(ptr);
#endif
    return v;
}
__device__ __forceinline__ uint2 ldScaleStreaming(const uint2 *ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
#else
    v = __ldg(ptr);
#endif
    return v;
}

template <bool Eight, int Warps, int Stripes = 1, int DownPrefetch = 4>
__global__ __launch_bounds__(Warps * Stripes * 32, 4)
void project(Projection weights, Packed x, Routes r, half *output, int n, int k, int divisor,
                        bool down) {
#if __CUDA_ARCH__ >= 1200
    const int tile = blockIdx.y;
#if CUDART_VERSION >= 12000
    // For down projection, r.padded and r.experts[] were already finalized by prepare() two
    // kernels ago. Exit empty tiles immediately before waiting on quantize() to free SM slots!
    if (down) {
        if (tile * 8 >= *r.padded) {
            cudaTriggerProgrammaticLaunchCompletion();
            return;
        }
        if constexpr (DownPrefetch != 0) {
            const int expert = r.experts[tile];
            const int lane = threadIdx.x & 31;
            const int warp = (threadIdx.x >> 5) % Warps;
            const int stripeInBlock = threadIdx.x / (32 * Warps);
            const int stripe = blockIdx.x * Stripes + stripeInBlock;
            const auto *wBytes = reinterpret_cast<const uint8_t *>(weights.weights + size_t(expert) * n * k / 8);
            const auto *sBytes = reinterpret_cast<const uint8_t *>(weights.scales + size_t(expert) * n * k / 16);
            const int kGroups = k / 16;
            const int pfLimit = (DownPrefetch < 0) ? kGroups : min(kGroups, warp + DownPrefetch * Warps);
            for (int kg = warp; kg < pfLimit; kg += Warps) {
                const int stripeId = kg * (n / 64) + stripe;
                if ((lane & 7) == 0) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(wBytes + size_t(stripeId) * 512 + (lane >> 3) * 128));
                }
                if (lane == 0) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(sBytes + size_t(stripeId) * 64));
                }
            }
        }
    }
    cudaGridDependencySynchronize();
#endif
    if (!down && tile * 8 >= *r.padded) {
#if CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int expert = r.experts[tile], lane = threadIdx.x % 32, warp = threadIdx.x / 32 % Warps;
    const int stripeInBlock = threadIdx.x / (32 * Warps), stripe = blockIdx.x * Stripes + stripeInBlock;
    const int slot = r.sorted[tile * 8 + lane / 4], row = slot < r.rows * r.top ? slot / divisor : 0;
    const auto *weight = reinterpret_cast<const uint4 *>(weights.weights + size_t(expert) * n * k / 8);
    const auto *sf = reinterpret_cast<const uint2 *>(weights.scales + size_t(expert) * n * k / 16);
    constexpr int groupStep = Eight ? 1 : 4;
    const int kGroups = k / 16;
    const int nStripes = n / 64;
    float acc[4][4]{};
    if constexpr (Eight) {
        const unsigned *aRow = x.codes + size_t(row) * (k / 4) + (lane & 3);
        const int sfLane = lane >> 2;
        int kg = warp;
        if (kg < kGroups) {
            int stripeId = kg * nStripes + stripe;
            uint4 vCur = ldWeightStreaming(weight + stripeId * 32 + lane);
            uint2 sCur = ldScaleStreaming(sf + stripeId * 8 + sfLane);
            unsigned aCur = aRow[kg * 4];
            for (; kg < kGroups; kg += Warps) {
                uint4 vNext;
                uint2 sNext;
                unsigned aNext;
                const int kgNext = kg + Warps;
                if (kgNext < kGroups) {
                    const int nextStripeId = kgNext * nStripes + stripe;
                    vNext = ldWeightStreaming(weight + nextStripeId * 32 + lane);
                    sNext = ldScaleStreaming(sf + nextStripeId * 8 + sfLane);
                    aNext = aRow[kgNext * 4];
                }
                const unsigned words[4] = {vCur.x, vCur.y, vCur.z, vCur.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const unsigned word = words[p];
                    float dot[4];
                    mma8(dot, gatherFp8(__byte_perm(word, 0, 0x4420)), gatherFp8(__byte_perm(word, 0, 0x4431)), aCur);
                    const float scLo = normalScaleUnscaled(scaleAt(sCur, p, false));
                    const float scHi = normalScaleUnscaled(scaleAt(sCur, p, true));
                    acc[p][0] = fmaf(dot[0], scLo, acc[p][0]);
                    acc[p][1] = fmaf(dot[1], scLo, acc[p][1]);
                    acc[p][2] = fmaf(dot[2], scHi, acc[p][2]);
                    acc[p][3] = fmaf(dot[3], scHi, acc[p][3]);
                }
                vCur = vNext;
                sCur = sNext;
                aCur = aNext;
            }
        }
    } else for (int kg = warp * groupStep; kg < kGroups; kg += Warps * groupStep) {
        const int stripeId = kg * nStripes + stripe;
        if constexpr (false) {
        } else {
            // K64 has four independent K16 weight scales. Reassemble the MMA
            // registers from the same 16x64 panels used by the FP16 fallback.
            uint4 words[2][4];
            uint2 scales[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scales[i] = sf[(stripeId + i * (n / 64)) * 8 + lane / 4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int panel = stripeId + (2 * h + (lane % 4) / 2) * (n / 64);
                    words[h][i] = weight[panel * 32 + (lane / 4) * 4 + i];
                }
            }
            const unsigned *a = x.codes + size_t(row) * (k / 8) + kg * 2;
            const unsigned sb = *reinterpret_cast<const unsigned *>(x.scales + size_t(row) * (k / 16) + kg);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                unsigned w[4], sa = 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned q[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        q[j] = reinterpret_cast<const unsigned *>(&words[h][j])[p];
                    w[h * 2] = unpackEight(q, (lane & 1) * 4);
                    w[h * 2 + 1] = unpackEight(q, (lane & 1) * 4 + 8);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sa |= unsigned(__nv_fp8_e4m3(normalScale(scaleAt(scales[i], p, lane & 1))).__x) << (8 * i);
                mma4(acc[p], w, a[lane % 4], a[4 + lane % 4], sa, sb);
            }
        }
    }
    __shared__ float partial[Stripes][Warps][32][4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        for (int j = 0; j < 4; ++j)
            partial[stripeInBlock][warp][lane][p][j] = acc[p][j];
    __syncthreads();
#if CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    for (int p = warp; p < 4; p += Warps) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int route = r.sorted[tile * 8 + 2 * (lane % 4) + (j & 1)];
            if (route >= r.rows * r.top)
                continue;
            float sum = partial[stripeInBlock][0][lane][p][j];
#pragma unroll
            for (int z = 1; z < Warps; ++z)
                sum += partial[stripeInBlock][z][lane][p][j];
            float outer = x.row[route / divisor] * (weights.global[expert] * (Eight ? (1.f / 16384.f) : (1.f / 128.f)));
            if (down)
                outer *= r.scores[route];
            output[size_t(route) * n + stripe * 64 + p * 16 + (j / 2) * 8 + lane / 4] =
                __float2half_rn(sum * outer);
        }
    }
#endif
}
template <class T>
__global__ void reduce(const half * __restrict__ x, const T * __restrict__ addend, T * __restrict__ y,
                       int total, int n, int top, const int * __restrict__ ids, int experts) {
    const int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int total2 = total >> 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (i2 < total2) {
        const int n2 = n >> 1;
        const int row = i2 / n2;
        const int col2 = i2 - row * n2;
        const half2 *src2 = reinterpret_cast<const half2 *>(x) + size_t(row) * top * n2 + col2;
        const int *rowIds = ids + row * top;
        float sum0 = 0.f, sum1 = 0.f;
        for (int s = 0; s < top; ++s) {
            if (unsigned(rowIds[s]) < unsigned(experts)) {
                const float2 fv = __half22float2(src2[size_t(s) * n2]);
                sum0 += fv.x;
                sum1 += fv.y;
            }
        }
        if (addend) {
            if constexpr (std::is_same_v<T, float>) {
                const float2 av = reinterpret_cast<const float2 *>(addend)[i2];
                sum0 += av.x;
                sum1 += av.y;
            } else {
                const float2 av = __half22float2(reinterpret_cast<const half2 *>(addend)[i2]);
                sum0 += av.x;
                sum1 += av.y;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        if constexpr (std::is_same_v<T, float>) {
            reinterpret_cast<float2 *>(y)[i2] = make_float2(sum0, sum1);
        } else {
            reinterpret_cast<half2 *>(y)[i2] = __float22half2_rn(make_float2(sum0, sum1));
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}
#endif

#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
__device__ __forceinline__ void cpAsync16(void *smemPtr, const void *gmemPtr, bool valid) {
#if __CUDA_ARCH__ >= 800
    uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    int srcBytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smemAddr), "l"(gmemPtr), "r"(srcBytes));
#endif
}

__device__ __forceinline__ void cpAsync8(void *smemPtr, const void *gmemPtr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smemAddr), "l"(gmemPtr));
#endif
}

__device__ __forceinline__ void cpAsync4(void *smemPtr, const void *gmemPtr, bool valid) {
#if __CUDA_ARCH__ >= 800
    uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    int srcBytes = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smemAddr), "l"(gmemPtr), "r"(srcBytes));
#endif
}

__device__ __forceinline__ unsigned marlin4ScalesToUe4m3(unsigned raw4) {
    // Exact branchless SM89+/SM120 hardware FP16x2 -> E4M3x2 conversion (0/256 mismatches vs normalScale).
    // Eliminates warp divergence into the scalar conversion loop when any scale byte is < 0x80.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned h01 = ((raw4 & 0x000000ffu) << 7) | ((raw4 & 0x0000ff00u) << 15);
    const unsigned h23 = ((raw4 & 0x00ff0000u) >> 9) | ((raw4 & 0xff000000u) >> 1);
    const half2 scale = __halves2half2(__ushort_as_half(0x2000u), __ushort_as_half(0x2000u)); // exact 2^-7 = 1/128
    const half2 v01 = __hmul2(*reinterpret_cast<const half2 *>(&h01), scale);
    const half2 v23 = __hmul2(*reinterpret_cast<const half2 *>(&h23), scale);
    unsigned short p01, p23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(p01) : "r"(*reinterpret_cast<const unsigned *>(&v01)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(p23) : "r"(*reinterpret_cast<const unsigned *>(&v23)));
    return unsigned(p01) | (unsigned(p23) << 16);
#else
    if (((raw4 & 0x80808080u) == 0x80808080u) &&
        ((((raw4 & 0x7f7f7f7fu) + 0x09090909u) & 0x80808080u) == 0u)) {
        return raw4 - 0x78787878u;
    }
    unsigned sa = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned b = (raw4 >> (8 * i)) & 255u;
        sa |= unsigned(__nv_fp8_e4m3(normalScale(b)).__x) << (8 * i);
    }
    return sa;
#endif
}

__device__ __forceinline__ void unpackEightPair(const unsigned q[4], int shiftBit, unsigned &wLo, unsigned &wHi) {
    // Bit-exact pair unpack for shiftBit in {0, 4}: extracts shiftBit and shiftBit+8 in 16 ops via __byte_perm.
    unsigned t0, t1, t2, t3;
    { const unsigned v = q[0] >> shiftBit; t0 = (v & 0x0f0fu) | ((v >> 12) & 0xf0f0u); }
    { const unsigned v = q[1] >> shiftBit; t1 = (v & 0x0f0fu) | ((v >> 12) & 0xf0f0u); }
    { const unsigned v = q[2] >> shiftBit; t2 = (v & 0x0f0fu) | ((v >> 12) & 0xf0f0u); }
    { const unsigned v = q[3] >> shiftBit; t3 = (v & 0x0f0fu) | ((v >> 12) & 0xf0f0u); }
    const unsigned t01 = __byte_perm(t0, t1, 0x5140u);
    const unsigned t23 = __byte_perm(t2, t3, 0x5140u);
    wLo = __byte_perm(t01, t23, 0x5410u);
    wHi = __byte_perm(t01, t23, 0x7632u);
}

__device__ __forceinline__ uint2 quantizeBlock16Fp4(const float v[16], float inv, unsigned char &outScale) {
#if __CUDA_ARCH__ >= 1200
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        m = fmaxf(m, fabsf(v[j]));
    __nv_fp8_e4m3 scale(fminf(448.f, m * inv * (1.f / 6.f)));
    outScale = scale.__x;
    const float mul = scale.__x ? inv / float(scale) : 0.f;
    unsigned w0 = 0, w1 = 0;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        unsigned pair;
        asm("{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%2,%1; cvt.u32.u8 %0,p;}"
            : "=r"(pair) : "f"(v[j] * mul), "f"(v[j + 1] * mul));
        w0 |= pair << (4 * j);
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        unsigned pair;
        asm("{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%2,%1; cvt.u32.u8 %0,p;}"
            : "=r"(pair) : "f"(v[8 + j] * mul), "f"(v[8 + j + 1] * mul));
        w1 |= pair << (4 * j);
    }
    return make_uint2(w0, w1);
#else
    outScale = 0;
    return make_uint2(0, 0);
#endif
}

template <bool FloatInput>
__global__ void quantizeInputFp4Fast(const void *__restrict__ input, Packed out, int rows, int hidden) {
#if __CUDA_ARCH__ >= 1200
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int groups = hidden >> 4;
    if (groups == 128 && blockDim.x == 128) {
        // Specialized fast path for hidden=2048: 1 block-16 per thread, zero value smem.
        float v[16];
        const size_t base = size_t(row) * hidden + size_t(tid) * 16;
        if constexpr (FloatInput) {
            const float4 *src = reinterpret_cast<const float4 *>(static_cast<const float *>(input) + base);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 f = src[k];
                v[k * 4 + 0] = __half2float(__float2half_rz(f.x));
                v[k * 4 + 1] = __half2float(__float2half_rz(f.y));
                v[k * 4 + 2] = __half2float(__float2half_rz(f.z));
                v[k * 4 + 3] = __half2float(__float2half_rz(f.w));
            }
        } else {
            const uint4 *src = reinterpret_cast<const uint4 *>(static_cast<const half *>(input) + base);
            uint4 u0 = src[0], u1 = src[1];
            const half2 *h0 = reinterpret_cast<const half2 *>(&u0);
            const half2 *h1 = reinterpret_cast<const half2 *>(&u1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __half22float2(h0[k]);
                float2 f1 = __half22float2(h1[k]);
                v[k * 2 + 0] = f0.x; v[k * 2 + 1] = f0.y;
                v[8 + k * 2 + 0] = f1.x; v[8 + k * 2 + 1] = f1.y;
            }
        }
        float peak = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
        peak = warpMax(peak);
        __shared__ float peaks[4];
        if ((tid & 31) == 0) peaks[tid >> 5] = peak;
        __syncthreads();
        float rowPeak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
        const float outer = rowPeak * (1.f / 1536.f);
        if (tid == 0) out.row[row] = outer;
        const float inv = outer > 0.f ? 1.f / outer : 0.f;
        unsigned char sc;
        uint2 codes = quantizeBlock16Fp4(v, inv, sc);
        reinterpret_cast<uint2 *>(out.codes)[size_t(row) * 128 + tid] = codes;
        out.scales[size_t(row) * 128 + tid] = sc;
        return;
    }
    // General fallback for other hidden sizes (multiple of 64).
    float peak = 0.f;
    for (int col = tid; col < hidden; col += blockDim.x) {
        float x = FloatInput
            ? __half2float(__float2half_rz(static_cast<const float *>(input)[size_t(row) * hidden + col]))
            : __half2float(static_cast<const half *>(input)[size_t(row) * hidden + col]);
        peak = fmaxf(peak, fabsf(x));
    }
    peak = warpMax(peak);
    __shared__ float peaks[8];
    if ((tid & 31) == 0) peaks[tid >> 5] = peak;
    __syncthreads();
    const int nWarps = blockDim.x >> 5;
    float rowPeak = peaks[0];
    for (int w = 1; w < nWarps; ++w) rowPeak = fmaxf(rowPeak, peaks[w]);
    const float outer = rowPeak * (1.f / 1536.f);
    if (tid == 0) out.row[row] = outer;
    const float inv = outer > 0.f ? 1.f / outer : 0.f;
    for (int g = tid; g < groups; g += blockDim.x) {
        float v[16];
        const size_t base = size_t(row) * hidden + size_t(g) * 16;
        for (int j = 0; j < 16; ++j) {
            v[j] = FloatInput
                ? __half2float(__float2half_rz(static_cast<const float *>(input)[base + j]))
                : __half2float(static_cast<const half *>(input)[base + j]);
        }
        unsigned char sc;
        uint2 codes = quantizeBlock16Fp4(v, inv, sc);
        reinterpret_cast<uint2 *>(out.codes)[size_t(row) * groups + g] = codes;
        out.scales[size_t(row) * groups + g] = sc;
    }
#endif
}

__global__ void quantizeSwigluFp4Fast(const half *__restrict__ gateUp, Packed out, int routes, int inter, float limit) {
#if __CUDA_ARCH__ >= 1200
    const int groups = inter >> 4;
    if (groups == 32 && blockDim.x == 128) {
        // Specialized fast path for intermediate=512: 1 warp per route, 4 routes per CTA, zero smem.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int route = blockIdx.x * 4 + warp;
        if (route >= routes) return;
        const half *rowPtr = gateUp + size_t(route) * (2 * inter);
        const uint4 *gSrc = reinterpret_cast<const uint4 *>(rowPtr + lane * 16);
        const uint4 *uSrc = reinterpret_cast<const uint4 *>(rowPtr + inter + lane * 16);
        uint4 g0 = gSrc[0], g1 = gSrc[1];
        uint4 u0 = uSrc[0], u1 = uSrc[1];
        const half2 *gh0 = reinterpret_cast<const half2 *>(&g0);
        const half2 *gh1 = reinterpret_cast<const half2 *>(&g1);
        const half2 *uh0 = reinterpret_cast<const half2 *>(&u0);
        const half2 *uh1 = reinterpret_cast<const half2 *>(&u1);
        float v[16];
        float peak = 0.f;
        auto siluMul = [limit](float a, float b) {
            if (limit > 0.f) {
                a = fminf(a, limit);
                b = fminf(fmaxf(b, -limit), limit);
            }
            return (a / (1.f + __expf(-a))) * b;
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 ga = __half22float2(gh0[k]), ua = __half22float2(uh0[k]);
            float2 gb = __half22float2(gh1[k]), ub = __half22float2(uh1[k]);
            v[k * 2 + 0] = siluMul(ga.x, ua.x);
            v[k * 2 + 1] = siluMul(ga.y, ua.y);
            v[8 + k * 2 + 0] = siluMul(gb.x, ub.x);
            v[8 + k * 2 + 1] = siluMul(gb.y, ub.y);
            peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v[k * 2 + 0]), fabsf(v[k * 2 + 1])),
                                     fmaxf(fabsf(v[8 + k * 2 + 0]), fabsf(v[8 + k * 2 + 1]))));
        }
        peak = warpMax(peak);
        const float outer = peak * (1.f / 1536.f);
        if (lane == 0) out.row[route] = outer;
        const float inv = outer > 0.f ? 1.f / outer : 0.f;
        unsigned char sc;
        uint2 codes = quantizeBlock16Fp4(v, inv, sc);
        reinterpret_cast<uint2 *>(out.codes)[size_t(route) * 32 + lane] = codes;
        out.scales[size_t(route) * 32 + lane] = sc;
        return;
    }
    // General fallback: 1 CTA per route.
    const int route = blockIdx.x;
    if (route >= routes) return;
    const int tid = threadIdx.x;
    const half *rowPtr = gateUp + size_t(route) * (2 * inter);
    float peak = 0.f;
    for (int col = tid; col < inter; col += blockDim.x) {
        float a = __half2float(rowPtr[col]), b = __half2float(rowPtr[inter + col]);
        if (limit > 0.f) {
            a = fminf(a, limit);
            b = fminf(fmaxf(b, -limit), limit);
        }
        float y = (a / (1.f + __expf(-a))) * b;
        peak = fmaxf(peak, fabsf(y));
    }
    peak = warpMax(peak);
    __shared__ float peaks[8];
    if ((tid & 31) == 0) peaks[tid >> 5] = peak;
    __syncthreads();
    const int nWarps = blockDim.x >> 5;
    float rowPeak = peaks[0];
    for (int w = 1; w < nWarps; ++w) rowPeak = fmaxf(rowPeak, peaks[w]);
    const float outer = rowPeak * (1.f / 1536.f);
    if (tid == 0) out.row[route] = outer;
    const float inv = outer > 0.f ? 1.f / outer : 0.f;
    for (int g = tid; g < groups; g += blockDim.x) {
        float v[16];
        for (int j = 0; j < 16; ++j) {
            float a = __half2float(rowPtr[g * 16 + j]), b = __half2float(rowPtr[inter + g * 16 + j]);
            if (limit > 0.f) {
                a = fminf(a, limit);
                b = fminf(fmaxf(b, -limit), limit);
            }
            v[j] = (a / (1.f + __expf(-a))) * b;
        }
        unsigned char sc;
        uint2 codes = quantizeBlock16Fp4(v, inv, sc);
        reinterpret_cast<uint2 *>(out.codes)[size_t(route) * groups + g] = codes;
        out.scales[size_t(route) * groups + g] = sc;
    }
#endif
}

__device__ __forceinline__ int swizzleW32(int u) {
    return (u & ~3) | ((u ^ (u >> 3)) & 3);
}

template <int TileM, bool Down>
__global__ __launch_bounds__(128, 3)
void prefillProjectFp4(Projection weights, Packed x,
                       const int *__restrict__ sorted,
                       const int *__restrict__ tileExperts,
                       const int *__restrict__ numPadded,
                       const float *__restrict__ scores,
                       half *__restrict__ output,
                       int routes, int n, int k, int divisor) {
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||       \
                              defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    const int tile = blockIdx.y;
    if (tile * TileM >= *numPadded) return;
    const int firstRoute = sorted[tile * TileM];
    if (firstRoute >= routes) return;

    const int expert = tileExperts[tile];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1; // 0..1
    const int warpN = warp & 1;  // 0..1
    constexpr int MR = TileM / 16; // 4 for TileM=64, 2 for TileM=32
    constexpr int Stages = 3;

    // Shared memory layout: 3-stage cp.async pipeline + 16B-aligned epilogue staging union.
    struct PipeStorage {
        uint4 w[Stages][2][4][32];       // 3 * 2 * 4 * 32 * 16B = 12288 B
        uint2 s[Stages][2][4][8];        // 3 * 2 * 4 * 8 * 8B   = 1536 B
        uint4 xCodes[Stages][TileM][2];  // 3 * 64 * 2 * 16B     = 6144 B (or 3072 B)
        uint32_t xScales[Stages][TileM]; // 3 * 64 * 4B          = 768 B  (or 384 B)
    };
    union SharedBuf {
        PipeStorage pipe;
        alignas(16) half epilogue[4][8][72]; // 72*2 = 144B (16B aligned per row, bank-conflict-free)
    };
    __shared__ SharedBuf smem;
    __shared__ int sRoute[TileM];
    __shared__ int sRowIdx[TileM];
    __shared__ float sRowOuter[TileM];

    const float expertGlobal = weights.global[expert] * (1.f / 128.f);
    if (tid < TileM) {
        const int rt = sorted[tile * TileM + tid];
        sRoute[tid] = rt;
        if (rt < routes) {
            const int rIdx = Down ? rt : (rt / divisor);
            sRowIdx[tid] = rIdx;
            float sc = x.row[rIdx] * expertGlobal;
            if constexpr (Down) sc *= scores[rt];
            sRowOuter[tid] = sc;
        } else {
            sRowIdx[tid] = -1;
            sRowOuter[tid] = 0.f;
        }
    }
    __syncthreads();

    const int nStripes = n >> 6;
    const int stripeBase = blockIdx.x * 2;
    const auto *wGlobal = reinterpret_cast<const uint4 *>(weights.weights + size_t(expert) * n * k / 8);
    const auto *sGlobal = reinterpret_cast<const uint2 *>(weights.scales + size_t(expert) * n * k / 16);
    const auto *xCodesGlobal = reinterpret_cast<const uint4 *>(x.codes);
    const auto *xScalesGlobal = reinterpret_cast<const uint32_t *>(x.scales);
    const int xCodeStride = k >> 5;   // in uint4 (k/8 uint32 = k/32 uint4)
    const int xScaleStride = k >> 6;  // in uint32 (k/16 bytes = k/64 uint32)
    const int kTiles = k >> 6;

    auto issueStage = [&](int kt, int st) {
        const int kg = kt << 2;
        const int pk = tid >> 5;
        const int u = tid & 31;
        const int uSw = swizzleW32(u);
        // Load stripe 0 and stripe 1 (each 4 K-panels x 32 uint4 = 2048 B)
        const int panel0 = (kg + pk) * nStripes + stripeBase;
        cpAsync16(&smem.pipe.w[st][0][pk][uSw], wGlobal + size_t(panel0) * 32 + u, true);
        cpAsync16(&smem.pipe.w[st][1][pk][uSw], wGlobal + size_t(panel0 + 1) * 32 + u, true);
        // Load scales for both stripes (64 uint2)
        if (tid < 64) {
            const int sIdx = tid >> 5;
            const int spk = (tid >> 3) & 3;
            const int su = tid & 7;
            cpAsync8(&smem.pipe.s[st][sIdx][spk][su],
                     sGlobal + size_t((kg + spk) * nStripes + stripeBase + sIdx) * 8 + su);
        }
        // Load activation codes (TileM * 2 uint4) with bank-conflict-free swizzle
        if constexpr (TileM == 64) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const int hSw = h ^ ((r >> 2) & 1);
            const int row = sRowIdx[r];
            const bool valid = row >= 0;
            const uint4 *src = valid ? (xCodesGlobal + size_t(row) * xCodeStride + kt * 2 + h) : xCodesGlobal;
            cpAsync16(&smem.pipe.xCodes[st][r][hSw], src, valid);
        } else {
            if (tid < 64) {
                const int r = tid >> 1;
                const int h = tid & 1;
                const int hSw = h ^ ((r >> 2) & 1);
                const int row = sRowIdx[r];
                const bool valid = row >= 0;
                const uint4 *src = valid ? (xCodesGlobal + size_t(row) * xCodeStride + kt * 2 + h) : xCodesGlobal;
                cpAsync16(&smem.pipe.xCodes[st][r][hSw], src, valid);
            }
        }
        // Load activation scales (TileM uint32)
        if (tid < TileM) {
            const int row = sRowIdx[tid];
            const bool valid = row >= 0;
            const uint32_t *src = valid ? (xScalesGlobal + size_t(row) * xScaleStride + kt) : xScalesGlobal;
            cpAsync4(&smem.pipe.xScales[st][tid], src, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Prologue: prefetch first 2 K-tiles
    if (kTiles > 0) issueStage(0, 0);
    if (kTiles > 1) issueStage(1, 1);

    float acc[4][MR][4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int m = 0; m < MR; ++m)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[p][m][j] = 0.f;

    const int laneGroup = lane >> 2;
    const int laneSub = lane & 3;
    const int panelBit = laneSub >> 1;
    const int shiftBit = (lane & 1) * 4;
    const int xHalfSw0 = (laneGroup >> 2) & 1;
    const int xHalfSw1 = xHalfSw0 ^ 1;

    for (int kt = 0; kt < kTiles; ++kt) {
        if (kt + 1 < kTiles) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (kt + 2 < kTiles) {
            issueStage(kt + 2, (kt + 2) % Stages);
        }

        const int st = kt % Stages;
        // Load MR activation groups into registers once per K-tile
        unsigned b0[MR], b1[MR], sb[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const int r = warpM * (MR * 8) + m * 8 + laneGroup;
            const uint32_t *xc0 = reinterpret_cast<const uint32_t *>(&smem.pipe.xCodes[st][r][xHalfSw0]);
            const uint32_t *xc1 = reinterpret_cast<const uint32_t *>(&smem.pipe.xCodes[st][r][xHalfSw1]);
            b0[m] = xc0[laneSub];
            b1[m] = xc1[laneSub];
            sb[m] = smem.pipe.xScales[st][r];
        }

        // Load 4 K-16 weight scale pairs for this warp's stripe
        uint2 scales[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            scales[i] = smem.pipe.s[st][warpN][i][laneGroup];
        }

        // Load all 4 N-panels via 8 coalesced LDS.128 (uint4) loads with zero spill, then unpack via __byte_perm.
        const int wIdx0 = swizzleW32(laneGroup * 4 + 0);
        const int wIdx1 = swizzleW32(laneGroup * 4 + 1);
        const int wIdx2 = swizzleW32(laneGroup * 4 + 2);
        const int wIdx3 = swizzleW32(laneGroup * 4 + 3);
        uint4 wd[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int pk = 2 * h + panelBit;
            wd[h][0] = smem.pipe.w[st][warpN][pk][wIdx0];
            wd[h][1] = smem.pipe.w[st][warpN][pk][wIdx1];
            wd[h][2] = smem.pipe.w[st][warpN][pk][wIdx2];
            wd[h][3] = smem.pipe.w[st][warpN][pk][wIdx3];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned w[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned q[4];
                q[0] = reinterpret_cast<const unsigned *>(&wd[h][0])[p];
                q[1] = reinterpret_cast<const unsigned *>(&wd[h][1])[p];
                q[2] = reinterpret_cast<const unsigned *>(&wd[h][2])[p];
                q[3] = reinterpret_cast<const unsigned *>(&wd[h][3])[p];
                unpackEightPair(q, shiftBit, w[h * 2], w[h * 2 + 1]);
            }
            unsigned raw4 = scaleAt(scales[0], p, lane & 1) |
                            (scaleAt(scales[1], p, lane & 1) << 8) |
                            (scaleAt(scales[2], p, lane & 1) << 16) |
                            (scaleAt(scales[3], p, lane & 1) << 24);
            const unsigned sa = marlin4ScalesToUe4m3(raw4);
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                mma4(acc[p][m], w, b0[m], b1[m], sa, sb[m]);
            }
        }
    }

    // Coalesced epilogue reusing shared memory (8 rows x 64 cols per warp per m-step)
    __syncthreads();
    const int colBase = blockIdx.x * 128 + warpN * 64;
    const int epRow = lane >> 3;     // 0..3
    const int epVec = lane & 7;      // 0..7 (each uint4 = 8 halfs -> 64 halfs total)
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        const int rBase = warpM * (MR * 8) + m * 8;
        const float sc0 = sRowOuter[rBase + 2 * laneSub + 0];
        const float sc1 = sRowOuter[rBase + 2 * laneSub + 1];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            smem.epilogue[warp][2 * laneSub + 0][p * 16 + laneGroup]     = __float2half_rn(acc[p][m][0] * sc0);
            smem.epilogue[warp][2 * laneSub + 1][p * 16 + laneGroup]     = __float2half_rn(acc[p][m][1] * sc1);
            smem.epilogue[warp][2 * laneSub + 0][p * 16 + 8 + laneGroup] = __float2half_rn(acc[p][m][2] * sc0);
            smem.epilogue[warp][2 * laneSub + 1][p * 16 + 8 + laneGroup] = __float2half_rn(acc[p][m][3] * sc1);
        }
        __syncwarp();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int rr = pass * 4 + epRow;
            const int rt = sRoute[rBase + rr];
            if (rt < routes) {
                const uint4 vals = reinterpret_cast<const uint4 *>(&smem.epilogue[warp][rr][epVec * 8])[0];
                reinterpret_cast<uint4 *>(output + size_t(rt) * n + colBase)[epVec] = vals;
            }
        }
        __syncwarp();
    }
#endif
}
#endif

} // namespace
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
static __device__ const int nativeImage =
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||                                 \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
    1;
#else
    0;
#endif
#endif
bool supported() {
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        return false;
    static thread_local int last = -1;
    static thread_local bool available = false;
    if (last != device) {
        if (FastllmCudaGraphIsCapturingFast())
            return false;
        int image = 0;
        cudaDeviceProp prop{};
        available = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major == 12 &&
                    cudaMemcpyFromSymbol(&image, nativeImage, sizeof(image)) == cudaSuccess && image != 0;
        last = device;
    }
    return available;
#else
    return false;
#endif
}
size_t workspaceBytes(int rows, int top, int hidden, int intermediate) {
    const size_t values = std::max(size_t(rows) * hidden, size_t(rows) * top * intermediate);
    return values + (values / 16 + 3) / 4 * 4 + size_t(rows) * top * sizeof(float);
}
void execute(const Operation &op, Arithmetic arithmetic) {
    const auto &[gate, down, r, ids, input, gateOutput, quantized, output, hidden, intermediate, floatInput,
                 limit, addend, beforeReduce] = op;
    const bool floatOutput = floatInput;
    const auto stream = cudaStreamPerThread;
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
    const int routes = r.rows * r.top;
    const size_t values = std::max(size_t(r.rows) * hidden, size_t(routes) * intermediate);
    unsigned char *bytes = static_cast<unsigned char *>(quantized);
    Packed q{reinterpret_cast<unsigned *>(bytes), bytes + values,
             reinterpret_cast<float *>(bytes + values + (values / 16 + 3) / 4 * 4)};
    const int tiles = std::min(routes, (routes + 7 * std::min(routes, r.expertCount)) / 8);
    auto launchPdl = [&](dim3 grid, dim3 block, size_t smem, auto kernel, auto &&...args) {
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
        auto status = cudaLaunchKernelEx(&cfg, kernel, args...);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    };
    const size_t prepSmem = std::max(hidden, routes + r.expertCount) * sizeof(int);
    const size_t quantSmem = intermediate * sizeof(float);
    const int prepThreads = (r.expertCount >= 256 && hidden >= 256) ? 256 : 128;
    if (arithmetic == Arithmetic::W4A8) {
        launchPdl(dim3(r.rows + 1), dim3(prepThreads), prepSmem, prepare<true>, input, q, hidden, floatInput, ids, r);
        launchPdl(dim3(2 * intermediate / 64, tiles), dim3(128), 0, project<true, 4, 1, 0>,
                      gate, q, r, gateOutput, 2 * intermediate, hidden, r.top, false);
        launchPdl(dim3(routes), dim3(128), quantSmem, quantize<true, true>,
                  gateOutput, q, intermediate, limit, ids, r.expertCount);
        launchPdl(dim3(hidden / 64, tiles), dim3(128), 0, project<true, 4, 1, 4>,
                  down, q, r, gateOutput, hidden, intermediate, 1, true);
    } else {
        launchPdl(dim3(r.rows + 1), dim3(prepThreads), prepSmem, prepare<false>, input, q, hidden, floatInput, ids, r);
        launchPdl(dim3(2 * intermediate / 64, tiles), dim3(128), 0, project<false, 4, 1, 0>,
                  gate, q, r, gateOutput, 2 * intermediate, hidden, r.top, false);
        launchPdl(dim3(routes), dim3(128), quantSmem, quantize<false, true>,
                  gateOutput, q, intermediate, limit, ids, r.expertCount);
        launchPdl(dim3(hidden / 64, tiles), dim3(128), 0, project<false, 4, 1, 4>,
                  down, q, r, gateOutput, hidden, intermediate, 1, true);
    }
    if (beforeReduce)
        beforeReduce();
    const int count = r.rows * hidden;
    const int count2 = count >> 1;
    if (floatOutput)
        launchPdl(dim3((count2 + 255) / 256), dim3(256), 0, reduce<float>,
                  gateOutput, static_cast<const float *>(addend), static_cast<float *>(output),
                  count, hidden, r.top, ids, r.expertCount);
    else
        launchPdl(dim3((count2 + 255) / 256), dim3(256), 0, reduce<half>,
                  gateOutput, static_cast<const half *>(addend), static_cast<half *>(output),
                  count, hidden, r.top, ids, r.expertCount);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    throw std::runtime_error("Block-16 FP4 experts require an SM120 family image.");
#endif
}
namespace {
const kernels::Family family{
    16,
    "moe.nvfp4.e4m3.grouped",
    __DATE__ " " __TIME__,
    {{"cuda.moe.block16.marlin", json11::Json::object{{"activation", "fp16"}}},
     {"cuda.moe.block16.sm120.w4a4",
      json11::Json::object{{"activation", "block16 e2m1"}, {"weight", "e2m1 with e4m3 block16 scales"}}},
     {"cuda.moe.block16.sm120.w4a8",
      json11::Json::object{{"activation", "per-row e4m3"}, {"weight", "e2m1 with e4m3 block16 scales"}}}}};
const bool registered = [] {
    kernels::Register(&family);
    return true;
}();
} // namespace
int choose(const Operation &op, const std::function<bool()> &ref) {
    const int selected = kernels::UntunedChoice(family, 2); // W4A8 for supported SM120 batched experts.
    if (selected >= 0) return selected;
    struct Trial {
        const Operation &op;
        const std::function<bool()> &ref;
    } trial{op, ref};
    auto run = [](void *ptr, int mode) {
        auto &t = *static_cast<Trial *>(ptr);
        if (!mode)
            return t.ref();
        execute(t.op, mode == 1 ? Arithmetic::W4A4 : Arithmetic::W4A8);
        return true;
    };
    kernels::CudaOutputsCase c{
        {&trial, run, [](void *, int) { return std::string{}; }, nullptr, 0, false},
        {{op.output, size_t(op.routes.rows) * op.hidden, op.floatInput ? FLOAT32 : FLOAT16}}};
    uint32_t limitBits = 0;
    if (op.limit > 0)
        std::memcpy(&limitBits, &op.limit, sizeof(limitBits));
    kernels::Signature sig{{family.id, FastllmCudaRuntimeArch(), FastllmCudaGetDevice(), op.routes.rows, op.hidden,
                            op.intermediate, op.routes.top, op.routes.expertCount, op.floatInput, limitBits}};
    auto validate = [](void *ptr, int impl, double &l2, std::string &reason) {
        auto &c = *static_cast<kernels::CudaOutputsCase *>(ptr);
        return kernels::ValidateCudaOutputs(c.operation, c.outputs.data(), c.outputs.size(), impl, l2, reason,
                                            impl != 0);
    };
    return kernels::Select({&family, sig, &c, FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
                            kernels::CudaOutputsUnsupported, kernels::CudaOutputsMeasure, validate,
                            kernels::CudaHardware});
}
size_t prefillFp4WorkspaceBytes(int rows, int top, int hidden, int intermediate) {
    const int routes = rows * top;
    const size_t gateCodes = (size_t(rows) * (hidden / 2) + 15) & ~size_t(15);
    const size_t gateScales = (size_t(rows) * (hidden / 16) + 15) & ~size_t(15);
    const size_t gateRows = size_t(rows) * sizeof(float);
    const size_t downCodes = (size_t(routes) * (intermediate / 2) + 15) & ~size_t(15);
    const size_t downScales = (size_t(routes) * (intermediate / 16) + 15) & ~size_t(15);
    const size_t downRows = size_t(routes) * sizeof(float);
    return std::max(gateCodes + gateScales + gateRows, downCodes + downScales + downRows) + 64;
}

bool executePrefillFp4(const Projection &gate, const Projection &down,
                       const int *sorted, const int *gateExperts, const int *downExperts,
                       const int *padded, const float *scores,
                       const void *input, bool floatInput,
                       half *gateOutput, void *quantized,
                       int rows, int top, int expertCount, int hidden, int intermediate,
                       int tileM, float limit, cudaStream_t stream) {
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
    if ((tileM != 32 && tileM != 64) || hidden % 128 != 0 || intermediate % 64 != 0 || (2 * intermediate) % 128 != 0)
        return false;
    const int routes = rows * top;
    const int maxPadded = routes + expertCount * (tileM - 1);
    const int mTiles = (maxPadded + tileM - 1) / tileM;
    unsigned char *bytes = static_cast<unsigned char *>(quantized);

    // 1. Quantize input [rows, hidden] -> FP4
    const size_t gateCodesBytes = (size_t(rows) * (hidden / 2) + 15) & ~size_t(15);
    const size_t gateScalesBytes = (size_t(rows) * (hidden / 16) + 15) & ~size_t(15);
    Packed xGate{reinterpret_cast<unsigned *>(bytes),
                 bytes + gateCodesBytes,
                 reinterpret_cast<float *>(bytes + gateCodesBytes + gateScalesBytes)};
    const int qInThreads = (hidden / 16 == 128) ? 128 : 256;
    if (floatInput) {
        quantizeInputFp4Fast<true><<<rows, qInThreads, 0, stream>>>(input, xGate, rows, hidden);
    } else {
        quantizeInputFp4Fast<false><<<rows, qInThreads, 0, stream>>>(input, xGate, rows, hidden);
    }

    // 2. Gate/Up GEMM [routes, 2*intermediate]
    const dim3 gateGrid((2 * intermediate) / 128, mTiles);
    if (tileM == 64) {
        prefillProjectFp4<64, false><<<gateGrid, 128, 0, stream>>>(
            gate, xGate, sorted, gateExperts, padded, scores, gateOutput,
            routes, 2 * intermediate, hidden, top);
    } else {
        prefillProjectFp4<32, false><<<gateGrid, 128, 0, stream>>>(
            gate, xGate, sorted, gateExperts, padded, scores, gateOutput,
            routes, 2 * intermediate, hidden, top);
    }

    // 3. Fused SwiGLU + FP4 quantize [routes, intermediate]
    const size_t downCodesBytes = (size_t(routes) * (intermediate / 2) + 15) & ~size_t(15);
    const size_t downScalesBytes = (size_t(routes) * (intermediate / 16) + 15) & ~size_t(15);
    Packed xDown{reinterpret_cast<unsigned *>(bytes),
                 bytes + downCodesBytes,
                 reinterpret_cast<float *>(bytes + downCodesBytes + downScalesBytes)};
    if (intermediate / 16 == 32) {
        quantizeSwigluFp4Fast<<<(routes + 3) / 4, 128, 0, stream>>>(gateOutput, xDown, routes, intermediate, limit);
    } else {
        quantizeSwigluFp4Fast<<<routes, 128, 0, stream>>>(gateOutput, xDown, routes, intermediate, limit);
    }

    // 4. Down GEMM [routes, hidden] (with router score scaling)
    const dim3 downGrid(hidden / 128, mTiles);
    if (tileM == 64) {
        prefillProjectFp4<64, true><<<downGrid, 128, 0, stream>>>(
            down, xDown, sorted, downExperts, padded, scores, gateOutput,
            routes, hidden, intermediate, 1);
    } else {
        prefillProjectFp4<32, true><<<downGrid, 128, 0, stream>>>(
            down, xDown, sorted, downExperts, padded, scores, gateOutput,
            routes, hidden, intermediate, 1);
    }
    return cudaPeekAtLastError() == cudaSuccess;
#else
    return false;
#endif
}

} // namespace fastllm::cuda::block16
