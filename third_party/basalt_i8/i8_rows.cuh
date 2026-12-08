// include/basalt/prefill/i8_rows.cuh - device helpers that write activation rows straight into an i8_gemm plane, for
// the kernel that produces the rows (its epilogue), in place of a separate quantize pass over them.
//
// A plane row is one token's K values: codes q = rint(x / s) clamped to +-127, s = amax / 127 over the whole row (0 when
// the row is all zeros, every code 0). Max is exact in any order, so any reduction over the row gives the bits of
// i8::quantize; the rows' codes go to plane + t * K and the scales to i8::plane_scales(plane, T, K)[t] (i8_gemm.hpp).
// A producer whose block holds a whole row calls emit_row; a producer that owns a row with one warp calls warp_amax and
// then codes4. Gemm::i8_multi with X null then reads the bound plane as it is.
//
// The values are what the product should see: a producer that used to store FP16 for the quantize pass to read rounds
// them to FP16 first (round_f16) to keep that pass's bits; otherwise the FP32 values go in as they are.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace fastllm::basalt_i8 {

__device__ __forceinline__ float round_f16(float v) { return __half2float(__float2half_rn(v)); }

/// The row's scale and the factor its values are multiplied by before rounding.
__device__ __forceinline__ float row_scale(float amax) { return amax / 127.0f; }
__device__ __forceinline__ float row_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
__device__ __forceinline__ signed char code(float v, float inv) {
    return (signed char) max(-127, min(127, __float2int_rn(v * inv)));
}
/// Four consecutive values' codes, stored with one 4-byte write at `dst` (4-byte aligned).
__device__ __forceinline__ void codes4(int8_t* dst, float a, float b, float c, float d, float inv) {
    *reinterpret_cast<char4*>(dst) = char4{code(a, inv), code(b, inv), code(c, inv), code(d, inv)};
}

__device__ __forceinline__ float warp_amax(float a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}
/// The amax of a block of NT threads (each passing its own values' amax), on every thread. `red`: NT / 32 floats of
/// shared memory; the block's threads all call it (it synchronizes).
template <int NT>
__device__ __forceinline__ float block_amax(float a, float* red) {
    static_assert(NT % 32 == 0 && NT <= 1024);
    a = warp_amax(a);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = red[0];
#pragma unroll
    for (int i = 1; i < NT / 32; ++i) a = fmaxf(a, red[i]);
    __syncthreads();   // red may be reused
    return a;
}

/// One row from a block of NT threads, thread i holding the V values at columns col[i] .. col[i] + V - 1 (V a multiple
/// of 4, col 4-aligned; a thread with no values passes v all zero and any col with live = false): the codes into
/// `codes_row` (the row's start in the plane), the scale into *scale by thread 0.
template <int NT, int V>
__device__ __forceinline__ void emit_row(const float (&v)[V], int col, bool live, int8_t* codes_row, float* scale, float* red) {
    static_assert(V % 4 == 0);
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < V; ++j) a = fmaxf(a, fabsf(v[j]));
    const float amax = block_amax<NT>(a, red), inv = row_inv(amax);
    if (live)
#pragma unroll
        for (int j = 0; j < V; j += 4) codes4(codes_row + col + j, v[j], v[j + 1], v[j + 2], v[j + 3], inv);
    if (threadIdx.x == 0) *scale = row_scale(amax);
}

}  // namespace fastllm::basalt_i8
