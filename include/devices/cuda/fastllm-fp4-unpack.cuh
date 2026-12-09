#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace fastllm_fp4 {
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

__device__ __forceinline__ uint4 ExpandWord(unsigned codes, half2 scale) {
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
    return w;
#else
    return make_uint4(WeightPair(codes, scale), WeightPair(codes >> 8, scale),
                      WeightPair(codes >> 16, scale), WeightPair(codes >> 24, scale));
#endif
}

}  // namespace fastllm_fp4
