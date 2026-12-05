// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cstring>
#include <cstdint>
#include <mma.h>

namespace fastllm { namespace sm70gate {
// TurboMind's s884 layout packs adjacent K elements four nibbles apart.
// Construct two FP16 operands at once, then apply the existing FP16 scale.
template<int Pair>
__device__ __forceinline__ unsigned DecodePair(unsigned word, half2 scale) {
    const unsigned pair = word >> (4 * Pair);
    const unsigned bits = ((pair << 12) & 0x80008000u) | ((pair << 9) & 0x0e000e00u);
    half2 weights;
    memcpy(&weights, &bits, sizeof(weights));
    weights = __hmul2(__hmul2(weights, __float2half2_rn(16384.f)), scale);
    unsigned packed;
    memcpy(&packed, &weights, sizeof(packed));
    return packed;
}

// A CTA reads 64 channels of packed weights once for up to 32 rows.
// For SwiGLU the two halves of the tile come from corresponding gate/up
// channels. The projection is rounded to FP16 before the activation.
template<int Step, bool Gate>
__global__ void TiledS884(const uint32_t *codes, const half *scales, const half *x, half *y,
                          int rows, int inner, int cols) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int tileRows = 32, tileCols = 64, pitch = Step + 8;
    constexpr int outputCols = Gate ? tileCols / 2 : tileCols;
    __shared__ __align__(32) union Stage {
        struct { half input[tileRows][pitch], weight[tileCols][pitch]; } operands;
        float output[tileRows][tileCols];
    } stage;
    const int warp = threadIdx.x / 32, warpRow = warp / 4, warpCol = warp % 4;
    const int firstRow = blockIdx.y * tileRows, firstCol = blockIdx.x * outputCols;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    for (int base = 0; base < inner; base += Step) {
        for (int i = threadIdx.x; i < tileRows * Step / 8; i += blockDim.x) {
            const int row = i / (Step / 8), pack = i % (Step / 8);
            uint4 values = {};
            if (firstRow + row < rows)
                values = *reinterpret_cast<const uint4 *>(x + size_t(firstRow + row) * inner + base + pack * 8);
            *reinterpret_cast<uint4 *>(&stage.operands.input[row][pack * 8]) = values;
        }
        for (int i = threadIdx.x; i < tileCols * Step / 8; i += blockDim.x) {
            const int col = i % tileCols, pack = i / tileCols;
            int channel = firstCol + col;
            if (Gate && col >= outputCols) channel += cols / 2 - outputCols;
            const int group8 = base / 8 + pack;
            const uint32_t word = codes[(size_t(channel / 32) * (inner / 8) + group8) * 32 + channel % 32];
            const half2 scale = __half2half2(scales[size_t(group8 / 2) * cols + channel]);
            *reinterpret_cast<uint4 *>(&stage.operands.weight[col][8 * pack]) =
                make_uint4(DecodePair<0>(word, scale), DecodePair<1>(word, scale),
                           DecodePair<2>(word, scale), DecodePair<3>(word, scale));
        }
        __syncthreads();
        #pragma unroll
        for (int offset = 0; offset < Step; offset += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &stage.operands.input[warpRow * 16][offset], pitch);
            wmma::load_matrix_sync(b, &stage.operands.weight[warpCol * 16][offset], pitch);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&stage.output[warpRow * 16][warpCol * 16], acc, tileCols, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < tileRows * outputCols; i += blockDim.x) {
        const int row = i / outputCols, col = i % outputCols;
        if (firstRow + row >= rows) continue;
        half value = __float2half_rn(stage.output[row][col]);
        if constexpr (Gate) {
            const float gate = float(value);
            const float up = float(__float2half_rn(stage.output[row][col + outputCols]));
            value = __float2half_rn(gate / (1.f + __expf(-gate)) * up);
        }
        y[size_t(firstRow + row) * (Gate ? cols / 2 : cols) + firstCol + col] = value;
    }
#endif
}

// For short matrices, a CTA can reuse one packed weight tile across 32 rows.
inline bool UseTiledS884(int rows, int k, int n) {
    return rows > 8 && rows <= 128 && k % 64 == 0 && n % 64 == 0;
}

template<bool Gate>
inline void LaunchTiledS884(const uint32_t *weights, const half *scales, const half *x, half *y,
                            int rows, int k, int n, cudaStream_t stream) {
    const dim3 grid(n / 64, (rows + 31) / 32);
    if (k % 128 == 0 && (!Gate || rows <= 32))
        TiledS884<128, Gate><<<grid, 256, 0, stream>>>(weights, scales, x, y, rows, k, n);
    else
        TiledS884<64, Gate><<<grid, 256, 0, stream>>>(weights, scales, x, y, rows, k, n);
}
}}
