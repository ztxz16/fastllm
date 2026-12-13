#pragma once

#include "devices/cuda/fastllm-mma16816.cuh"
#include "../linear/fastllm-fp8-fused-primitives.cuh"

// W8A16 expert projection for the local Qwen4 verification graph.
// Keep the checkpoint's row-major E4M3 bytes and FP32 block scales. Each
// warp computes 32 channels by up to eight rows in one expert group.
namespace fastllm::mma16816 {
__device__ __forceinline__ void fp8Mma(float *d, unsigned a, unsigned b, unsigned x, unsigned y) {
    using fp8_fused::DecodeE4m3LowPairU32;
    using fp8_fused::DecodeE4m3HighPairU32;
    mma(d, DecodeE4m3LowPairU32(a), DecodeE4m3LowPairU32(b),
        DecodeE4m3HighPairU32(a), DecodeE4m3HighPairU32(b), x, y);
}

template<int K, int Splits>
__device__ __forceinline__ void fp8Expert(float *acc, const uint8_t *weights, const float *scales,
                                         int tile, const half *x, int split) {
    static_assert(K % (128 * Splits) == 0);
    const int lane = threadIdx.x & 31;
    const int ch = lane >> 2, seg = (lane & 3) * 16;
    constexpr int blocks = K / 128;
    const uint8_t *w = weights + (tile * 32 + ch) * K;
#pragma unroll 2
    for (int group = split; group < blocks; group += Splits) {
        const float scale = __ldg(scales + (tile >> 2) * blocks + group);
        float frag[8] = {};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            // Permute K identically in A and B to coalesce a quad's reads.
            const int k = group * 128 + part * 64 + seg;
            const uint4 a = x ? __ldg(reinterpret_cast<const uint4 *>(x + k)) : make_uint4(0, 0, 0, 0);
            const uint4 b = x ? __ldg(reinterpret_cast<const uint4 *>(x + k + 8)) : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto *p = w + i * 16 * K + k;
                const uint4 lo = __ldg(reinterpret_cast<const uint4 *>(p));
                const uint4 hi = __ldg(reinterpret_cast<const uint4 *>(p + 8 * K));
                fp8Mma(frag + i * 4, lo.x, hi.x, a.x, a.y);
                fp8Mma(frag + i * 4, lo.y, hi.y, a.z, a.w);
                fp8Mma(frag + i * 4, lo.z, hi.z, b.x, b.y);
                fp8Mma(frag + i * 4, lo.w, hi.w, b.z, b.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(frag[i], scale, acc[i]);
    }
}
} // namespace fastllm::mma16816
