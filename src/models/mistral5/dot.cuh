#pragma once
#include "experts.cuh"

namespace fastllm::mistral5 {

__device__ __forceinline__ void expandRowWeight(uint2 q, unsigned scale, float *weight) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned short pair = (k < 2 ? q.x : q.y) >> ((k % 2) * 16);
#if CUDART_VERSION >= 13050 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ / 10 == 120
        // ExpandDense checks this conversion against the original BF16
        // weights before the packed plane can become resident.
        float2 v = bfPair(scaledPair(pair, scale));
        weight[2 * k] = v.x;
        weight[2 * k + 1] = v.y;
#elif FASTLLM_NANO_SM7X == 75 && __CUDA_ARCH__ == 750
        float2 v = expandPair(pair, scale);
        weight[2 * k] = v.x;
        weight[2 * k + 1] = v.y;
#else
        float factor = __uint_as_float(scale << 23);
        __half2 h = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
        float2 v = __half22float2(h);
        weight[2 * k] = v.x * factor;
        weight[2 * k + 1] = v.y * factor;
#endif
    }
}

template<int Dim, bool Packed>
__device__ __forceinline__ void rowWeight(const BF *matrix, const unsigned char *packed, int row, int rows,
                                        int i, float *weight) {
    if constexpr (Packed) {
        // Reuse the MXFP8 plane built for Prefill. Expanding E4M3 by
        // its original power of two is exact in FP32.
        uint2 q = *reinterpret_cast<const uint2 *>(packed + row * Dim + i);
        unsigned scale = packed[rows * Dim + scaleIndex(row, i, Dim)];
        expandRowWeight(q, scale, weight);
    } else {
        Vec8 v = *reinterpret_cast<const Vec8 *>(matrix + i);
        #pragma unroll
        for (int k = 0; k < 8; ++k) weight[k] = float(v.a[k]);
    }
}

// Reuse each BF16 weight vector across requests or draft verification rows.
// The lane layout, FMA sequence and warp tree match the single-row GEMV.
template<int N, int Dim, bool Activate = false, bool Packed = false, class T>
__device__ inline void dotRows(const BF *matrix, const BF *x, int stride, T *out, int pitch,
                               const unsigned char *packed = nullptr, int row = 0, int rows = 0) {
    if constexpr (N == 1 && !Packed) {
        float s = dot<Dim>(matrix, x);
        if (!(threadIdx.x & 31)) *out = Activate ? T(clampRelu2(s)) : T(s);
        return;
    }
    float sum[N] = {};
    int lane = threadIdx.x & 31;
    #pragma unroll (N >= 8 ? 1 : 2)
    for (int i = lane * 8; i < Dim; i += 256) {
        float weight[8];
        rowWeight<Dim, Packed>(matrix, packed, row, rows, i, weight);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 input = *reinterpret_cast<const Vec8 *>(x + j * stride + i);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sum[j] = fmaf(weight[k], float(input.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float s = warpSum(sum[j]);
        if (!lane) out[j * pitch] = Activate ? T(clampRelu2(s)) : T(s);
    }
}


} // namespace fastllm::mistral5
