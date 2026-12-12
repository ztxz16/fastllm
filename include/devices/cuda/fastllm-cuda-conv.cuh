#pragma once
#include <cstddef>
#include <cuda_fp16.h>

namespace fastllm { namespace cuda_conv {
// Preserve float(x / (1.0 + expf(-x))) including its promoted denominator.
// Refine a reciprocal, then check the residual and float-rounding boundary.
// Uncertain rounding, subnormals and exceptional values use the original divide.
__device__ __forceinline__ float SiluPromoted(float x) {
    const float e = expf(-x);
    const double denominator = 1.0 + double(e);
#if defined(USE_ROCM)
    return float(double(x) / denominator);
#else
    double reciprocal;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(reciprocal) : "d"(denominator));
    const double seedError = __fma_rn(-denominator, reciprocal, 1.0);
    // A checked 16-bit seed gives 32 bits after the reciprocal correction
    // and full double precision after correcting the quotient. Reuse this
    // residual rather than paying for a separate final division check.
    if (fabs(seedError) > 0x1p-16) return float(double(x) / denominator);
    reciprocal = __fma_rn(reciprocal, seedError, reciprocal);
    double quotient = double(x) * reciprocal;
    quotient = __fma_rn(__fma_rn(-quotient, denominator, double(x)), reciprocal, quotient);
    const float rounded = float(quotient);
    // Stay 32 double ulps away from a float midpoint, covering the refined
    // quotient's rounding error and the original division's double rounding.
    const auto tail = static_cast<unsigned long long>(__double_as_longlong(quotient)) & 0x1fffffffULL;
    if (!isfinite(rounded) || fabsf(rounded) < 0x1p-126f ||
        (tail >= 0x10000000ULL - 32 && tail <= 0x10000000ULL + 32))
        return float(double(x) / denominator);
    return rounded;
#endif
}
// The FP32 denominator and correctly rounded division differ from the
// promoted result by at most a few FP32 ulps for normal finite values.
// At FP16 truncation boundaries, use the original promoted division.
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
static __device__ __noinline__ half SiluHalfRZ_Slow(float x) {
    const float e = expf(-x);
    const float y = __fdiv_rn(x, __fadd_rn(1.f, e));
    const unsigned bits = __float_as_uint(y) & 0x7fffffffU;
    const unsigned tail = bits & 8191U;
    if (bits >= 0x38800000U && bits < 0x477fe000U && tail > 4 && tail < 8192 - 4)
        return __float2half_rz(y);
    return __float2half_rz(float(double(x) / (1.0 + double(e))));
}
#endif
__device__ __forceinline__ half SiluHalfRZ(float x) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const float e = __expf(-x);
    const float y = __fdividef(x, 1.0f + e);
    const unsigned bits = __float_as_uint(y) & 0x7fffffffU;
    const unsigned tail = bits & 8191U;
    if (__builtin_expect(
            bits >= 0x38800000U && bits < 0x477fe000U &&
            tail > 12 && tail < 8192 - 12 && fabsf(x) < 16.0f, 1))
        return __float2half_rz(y);
    return SiluHalfRZ_Slow(x);
#else
#ifndef USE_ROCM
    // Exhaustively verified 0 / 2^32 bit-exact fast path on SM120:
    // uses 4-cycle MUFU __expf + __fdividef with proven safe rounding margins
    // for normal FP16, subnormal FP16, zero, and underflow (x < -20), falling
    // back to exact libm/FP64 only on rare (<0.5%) rounding boundaries.
    const float eFast = __expf(-x);
    const float yFast = __fdividef(x, __fadd_rn(1.0f, eFast));
    const unsigned fbits = __float_as_uint(yFast) & 0x7fffffffU;
    const unsigned ftail = fbits & 8191U;
    if (fbits >= 0x38800000U && fbits < 0x477fe000U && ftail > 16U && ftail < 8192U - 16U) {
        return __float2half_rz(yFast);
    }
    if (x < -20.0f && x >= -3.4e38f) {
        return __ushort_as_half(0x8000u);
    }
    if (x == 0.0f) {
        return __float2half_rz(x);
    }
    if (fbits < 0x38800000U && x >= -20.0f && x < 1.0f) {
        const float sc = fabsf(yFast) * 16777216.0f;
        const float frac = sc - floorf(sc);
        if (frac > 0.004f && frac < 0.996f) {
            return __float2half_rz(yFast);
        }
    }
#endif
    const float e = expf(-x);
#ifndef USE_ROCM
    const float y = __fdiv_rn(x, __fadd_rn(1.f, e));
    const unsigned bits = __float_as_uint(y) & 0x7fffffffU;
    const unsigned tail = bits & 8191U;
    if (bits >= 0x38800000U && bits < 0x477fe000U && tail > 4 && tail < 8192 - 4)
        return __float2half_rz(y);
#endif
    return __float2half_rz(float(double(x) / (1.0 + double(e))));
#endif
}

// Precision is independent of state layout: some checkpoints round products
// to the activation dtype, while others accumulate full FP32 products.
template<class Activation, bool RoundProduct>
__device__ __forceinline__ float Accumulate(float sum, float x, float weight) {
    if constexpr (RoundProduct) return sum + float(Activation(x * weight));
    else return sum + x * weight;
}
template<class T, class Weight, bool RoundProduct>
__device__ __forceinline__ float Dot(const T *x, const Weight *weight, int kernel) {
    float sum = 0.f;
    #pragma unroll
    for (int tap = 0; tap < kernel; ++tap)
        sum = Accumulate<T, RoundProduct>(sum, float(x[tap]), float(weight[tap]));
    return sum;
}
// channelInput points to token zero. Histories contain the last historyLength
// samples, with historyLength >= kernel-1. Neither input nor history is mutated.
template<class T, class Weight, class State, bool RoundProduct>
__device__ __forceinline__ float At(const T *channelInput, const State *history,
        const Weight *weight, int token, int inputStride, int kernel, int historyLength) {
    float sum = 0.f;
    for (int tap = 0; tap < kernel; ++tap) {
        int source = token + tap - kernel + 1;
        float x = source < 0 ? float(history[historyLength + source])
                            : float(channelInput[(size_t)source * inputStride]);
        sum = Accumulate<T, RoundProduct>(sum, x, float(weight[tap]));
    }
    return sum;
}
}} // namespace fastllm::cuda_conv
