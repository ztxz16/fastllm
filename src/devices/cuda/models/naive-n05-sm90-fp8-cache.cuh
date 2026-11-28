#pragma once
#include "devices/cuda/naive-n05-kv.cuh"

namespace naive_fp8_cache {
// K fragments keep pairs of adjacent E4M3 columns together. Convert only
// the four pairs consumed by this lane's BF16 MMA.
template<int Pitch>
__device__ __forceinline__ void KeyRegisters(unsigned (&a)[4], const uint8_t (*tile)[Pitch],
                                              int first, int d, int lane) {
    const int row = first + lane / 4, col = d + lane % 4 * 2;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const auto *p = tile[row + half * 8] + col;
        a[half] = FastllmNaiveKVRow::ConvertPair(*reinterpret_cast<const unsigned short *>(p));
        a[half + 2] = FastllmNaiveKVRow::ConvertPair(*reinterpret_cast<const unsigned short *>(p + 8));
    }
}

// Transpose pairs of FP8 columns as 16-bit words. Regroup the bytes by
// column to feed adjacent tokens to MMA, preserving the FP32 reduction order.
template<int Pitch>
__device__ __forceinline__ void ValueRegisters(unsigned (&a)[4], const uint8_t (*tile)[Pitch],
                                                int first, int col, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned raw[2];
    unsigned addr = unsigned(__cvta_generic_to_shared(&tile[first + (lane & 15)][col]));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(raw[0]), "=r"(raw[1]) : "r"(addr));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned pairs = __byte_perm(raw[half], 0, 0x3120);
        a[2 * half] = FastllmNaiveKVRow::ConvertPair(pairs);
        a[2 * half + 1] = FastllmNaiveKVRow::ConvertPair(pairs >> 16);
    }
#endif
}
} // namespace naive_fp8_cache
