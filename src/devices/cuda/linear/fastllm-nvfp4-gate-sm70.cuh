// SPDX-License-Identifier: Apache-2.0
// Volta quad-pair mapping references: dnv2003/v100-skinny (MIT) and
// 1CatAI/1Cat-vLLM, csrc/sm70_turbomind/ops/nvfp4_qpn4_sm70.cu (Apache-2.0).
// See third_party/licenses/v100-skinny.txt for the upstream notice.
#pragma once

#include <cstdint>
#include "fastllm-nvfp4-s884.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fastllm {
namespace sm70gate {

constexpr int kSplitWarps = 8;
constexpr int kThreads = 2 * kSplitWarps * 32;

__device__ __forceinline__ void Accumulate(uint2 a, unsigned b0, unsigned b1, float (&acc)[8]) {
#if __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
          "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
        : "r"(a.x), "r"(a.y), "r"(b0), "r"(b1));
#endif
}

// Each CTA produces 32 gated channels. Two teams of warps read corresponding
// gate and up tiles. Volta's four quad pairs each compute eight output columns.
// A row tile shares every weight load, including when its last rows are masked.
template<int Rows>
__global__ void GateUpSwiglu(const uint32_t *__restrict__ weights, const half *__restrict__ scales,
                             const half *__restrict__ input, half *__restrict__ output,
                             int k, int n, int rows) {
#if __CUDA_ARCH__ >= 700
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int side = warp / kSplitWarps, split = warp % kSplitWarps;
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const int tile = blockIdx.x + side * (n / 64), groups = k / 16;
    const int row = blockIdx.y * Rows + owner;
    const uint32_t *words = weights + size_t(tile) * groups * 64 + col;
    const half *groupScales = scales + tile * 32 + col;
    float acc[8] = {};
    #pragma unroll 1
    for (int g = split; g < groups; g += kSplitWarps) {
        const uint32_t lo = words[g * 64], hi = words[g * 64 + 32];
        const half2 scale = __half2half2(groupScales[size_t(g) * n]);
        uint4 a{}, b{};
        if (owner < Rows && row < rows) {
            const uint4 *x = reinterpret_cast<const uint4 *>(input + size_t(row) * k + g * 16);
            a = x[0];
            b = x[1];
        }
        Accumulate(make_uint2(a.x, a.y), DecodePair<0>(lo, scale), DecodePair<1>(lo, scale), acc);
        Accumulate(make_uint2(a.z, a.w), DecodePair<2>(lo, scale), DecodePair<3>(lo, scale), acc);
        Accumulate(make_uint2(b.x, b.y), DecodePair<0>(hi, scale), DecodePair<1>(hi, scale), acc);
        Accumulate(make_uint2(b.z, b.w), DecodePair<2>(hi, scale), DecodePair<3>(hi, scale), acc);
    }
    __shared__ float partial[2][kSplitWarps][Rows][32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
        if (r < Rows) partial[side][split][r][c] = acc[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Rows * 32; i += blockDim.x) {
        const int r = i / 32, c = i % 32;
        float gate = 0.f, up = 0.f;
        #pragma unroll
        for (int j = 0; j < kSplitWarps; ++j) {
            gate += partial[0][j][r][c];
            up += partial[1][j][r][c];
        }
        if (blockIdx.y * Rows + r < rows) {
            // Preserve the projection rounding of the two-kernel path.
            gate = float(__float2half_rn(gate));
            up = float(__float2half_rn(up));
            output[size_t(blockIdx.y * Rows + r) * (n / 2) + blockIdx.x * 32 + c] =
                __float2half_rn(gate / (1.f + __expf(-gate)) * up);
        }
    }
#endif
}
} // namespace sm70gate
} // namespace fastllm
