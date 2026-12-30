#pragma once

// Shared warp MMA and FP32 reduction for quantized projections. Input
// tiles cover eight tokens and each output tile contains 16 channels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fastllm::cuda::packed {
template <int W, int R, class Store>
__device__ __forceinline__ void finishMma(float4 (&acc)[R], int rows, Store put) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float4 partial[R][W][32];
#pragma unroll
    for (int t = 0; t < R; t++)
        partial[t][warp][lane] = acc[t];
    __syncthreads();
    for (int t = warp; t < R; t += W) {
        float4 d = partial[t][0][lane];
#pragma unroll
        for (int w = 1; w < W; ++w) {
            auto v = partial[t][w][lane];
            d.x += v.x;
            d.y += v.y;
            d.z += v.z;
            d.w += v.w;
        }
        int row = (blockIdx.y * R + t) * 8 + 2 * (lane % 4);
        int col = blockIdx.x * 16 + lane / 4;
        if (row < rows) {
            put(row, col, d.x);
            put(row, col + 8, d.z);
        }
        if (row + 1 < rows) {
            put(row + 1, col, d.y);
            put(row + 1, col + 8, d.w);
        }
    }
}


__device__ __forceinline__ void mmaBF16(float4 &d, unsigned a, unsigned b, unsigned c, unsigned e, unsigned x,
                                        unsigned y) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
#endif
}
} // namespace fastllm::cuda::packed
