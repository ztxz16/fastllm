#pragma once

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace fastllm_compact_gemv {

constexpr int Warps = 8;
constexpr int Channels = 8;

__device__ __forceinline__ unsigned LoadWeight(const unsigned *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Each weight bundle is streamed once; keep the shared activation row in L1.
    unsigned word;
    asm("ld.global.L1::evict_first.u32 %0, [%1];" : "=r"(word) : "l"(p));
    return word;
#else
    return *p;
#endif
}

__device__ __forceinline__ half2 BlockScale(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Rebase the normal exponent from E4M3 to FP16. The eight subnormal
    // magnitudes are all exact FP16 values with a zero low byte.
    unsigned mag = code & 127;
    unsigned bits = mag >= 8 ? 0x2000 + (mag << 7) :
        (__byte_perm(0x1e1c1800u, 0x23222120u, mag) & 255) << 8;
    return __half2half2(__ushort_as_half(bits | ((code & 128u) << 8)));
#else
    __nv_fp8_e4m3 fp8;
    fp8.__x = code;
    // Compact GGUF uses the finite extension of E4M3 at both reserved codes.
    const half value = (code & 127) == 127 ? __float2half_rn(code & 128 ? -480.f : 480.f)
                                           : static_cast<half>(fp8);
    return __half2half2(value);
#endif
}

__device__ __forceinline__ unsigned WeightPair(uint8_t codes, half2 scale) {
    // The eight unsigned E2M1 values have zero low bytes in FP16.
    // Select both high bytes and insert their signs before scaling.
    unsigned selectors = ((codes & 7u) << 4) | ((codes & 0x70u) << 8);
    unsigned bits = __byte_perm(0x3e3c3800u, 0x46444240u, selectors) |
                    ((codes & 8u) << 12) | ((codes & 0x80u) << 24);
    half2 values;
    memcpy(&values, &bits, sizeof(bits));
    const half2 product = __hmul2(values, scale);
    return __half_as_ushort(__low2half(product)) | (unsigned(__half_as_ushort(__high2half(product))) << 16);
}

__device__ __forceinline__ void Dot16(float (&sum)[4], unsigned x0, unsigned x1,
                                      unsigned w0, unsigned w1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Duplicate the single activation row in the A fragment. Only row zero
    // of C is consumed. The warp computes eight different output channels.
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(x0), "r"(x1), "r"(w0), "r"(w1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%4}, {%5}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]) : "r"(x0), "r"(w0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%4}, {%5}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]) : "r"(x1), "r"(w1));
#endif
}

__device__ __forceinline__ void DotHalfBlock(float (&sum)[4], uint4 x, unsigned codes, half2 scale) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)
    // Convert a packed word together. Separate byte casts in NVCC 12.9
    // otherwise introduce permutations around each native FP4 conversion.
    uint4 w;
    asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b; "
        "cvt.rn.f16x2.e2m1x2 %2,c; cvt.rn.f16x2.e2m1x2 %3,d; }"
        : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(codes));
    unsigned s;
    memcpy(&s, &scale, sizeof(s));
    asm("mul.f16x2 %0,%0,%4; mul.f16x2 %1,%1,%4; mul.f16x2 %2,%2,%4; mul.f16x2 %3,%3,%4;"
        : "+r"(w.x), "+r"(w.y), "+r"(w.z), "+r"(w.w) : "r"(s));
    Dot16(sum, x.x, x.y, w.x, w.y);
    Dot16(sum, x.z, x.w, w.z, w.w);
#else
    Dot16(sum, x.x, x.y, WeightPair(codes, scale), WeightPair(codes >> 8, scale));
    Dot16(sum, x.z, x.w, WeightPair(codes >> 16, scale), WeightPair(codes >> 24, scale));
#endif
}

// One CTA reduces K for adjacent outputs directly from the compact
// [FP32 row scale, {8 bytes of E2M1, 1 byte of E4M3} ...] representation.
template <bool AddResidual = false, bool GroupedHeads = false, int Partitions = 1, bool SwiGLU = false,
          bool OutputTail = false>
static __global__ void CompactNvfp4Gemv(const half *__restrict__ input, const uint8_t *__restrict__ weights,
                                        const half *bias, half *output, int width,
                                        int headShift = 0, int keyShift = 0, int groups = 1, int mid = 0,
                                        int columns = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    static_assert(!SwiGLU || (!AddResidual && !GroupedHeads && Partitions == 1), "SwiGLU needs four gate/up pairs");
    static_assert(!OutputTail || (!SwiGLU && !AddResidual));
    constexpr int outputs = Channels / Partitions;
    const int part = lane % 4, fragment = lane / 4;
    const int channel = SwiGLU ? blockIdx.x * 4 + fragment % 4 + (fragment / 4) * mid
                               : blockIdx.x * outputs + fragment / Partitions;
    const int pitch = sizeof(float) + 9 * (width / 16);
    const uint8_t *row = weights + size_t(OutputTail ? min(channel, columns - 1) : channel) * pitch;
    float sum[4] = {};

    // Four lanes read four nine-byte blocks. The 36-byte bundle is aligned
    // to four bytes; the three overlapping word loads stay inside it.
    #pragma unroll 2
    for (int tile = warp * Partitions + fragment % Partitions; tile < width / 64; tile += Warps * Partitions) {
        const unsigned *bundle = reinterpret_cast<const unsigned *>(row + sizeof(float) + 36 * tile);
        const unsigned a = LoadWeight(bundle + 2 * part);
        const unsigned b = LoadWeight(bundle + 2 * part + 1);
        const unsigned c = LoadWeight(bundle + 2 * part + 2);
        const unsigned shift = 8 * part;
        const half2 scale = BlockScale(static_cast<uint8_t>(c >> shift));
        int sourceTile = tile;
        if constexpr (GroupedHeads) {
            // Weight columns are [group,key,channel]; recurrent output is [key,group,channel].
            const int head = tile >> headShift;
            const int key = head & ((1 << keyShift) - 1);
            sourceTile = ((key * groups + (head >> keyShift)) << headShift) + (tile & ((1 << headShift) - 1));
        }
        const uint4 *x = reinterpret_cast<const uint4 *>(input + sourceTile * 64 + part * 16);
        DotHalfBlock(sum, x[0], __funnelshift_r(a, b, shift), scale);
        DotHalfBlock(sum, x[1], __funnelshift_r(b, c, shift), scale);
    }
    __shared__ float partial[Warps][Channels];
    if constexpr (Partitions != 1) {
        // Diagonal of C: the activation and weight fragments use the same K stripe.
        if (part == fragment / 2) partial[warp][fragment] = sum[fragment & 1];
    } else if (lane < 4) {
        partial[warp][2 * lane] = sum[0];
        partial[warp][2 * lane + 1] = sum[1];
    }
    __syncthreads();
    if (threadIdx.x < outputs) {
        const int out = SwiGLU ? blockIdx.x * 4 + threadIdx.x % 4 + (threadIdx.x / 4) * mid
                               : blockIdx.x * outputs + threadIdx.x;
        if constexpr (OutputTail) {
            if (out >= columns) return;
        }
        float total = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) {
            #pragma unroll
            for (int i = 0; i < Partitions; ++i) total += partial[w][threadIdx.x * Partitions + i];
        }
        const float outer = *reinterpret_cast<const float *>(weights + size_t(out) * pitch);
        const half value = __float2half_rn(total * outer + (bias ? __half2float(bias[out]) : 0.f));
        if constexpr (SwiGLU) {
            const half up = __ushort_as_half(__shfl_xor_sync(0xffu, unsigned(__half_as_ushort(value)), 4));
            if (threadIdx.x < 4) output[out] = __hmul(__hdiv(value, __hadd(__float2half(1.f), hexp(-value))), up);
        } else if constexpr (AddResidual) output[out] = __hadd(output[out], value);
        else output[out] = value;
    }
}
} // namespace fastllm_compact_gemv
