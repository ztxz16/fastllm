// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "devices/cuda/fastllm-fp8-sm70.cuh"
#include <mma.h>

namespace fastllm { namespace fp8sm70 {

// One CTA owns sixteen channels. Its warps reduce disjoint 128-wide scale
// groups and share each decoded fragment across up to sixteen input rows.
static __global__ void BlockScaledSmall(const half *input, const uint8_t *codes,
                                       const float *scales, Output output, int rows, int inner) {
#if __CUDA_ARCH__ >= 700 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace nvcuda;
    constexpr int warps = 4, tile = 16, step = 32, pitch = step + 8;
    __shared__ __align__(32) union {
        struct { half weight[warps][tile][pitch], input[warps][tile][pitch]; } panel;
        float partial[warps][tile][tile];
    } scratch;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int firstCol = blockIdx.x * tile;
    using Accumulator = wmma::fragment<wmma::accumulator, tile, tile, 16, float>;
    Accumulator sum;
    wmma::fill_fragment(sum, 0.f);
    for (int group = warp; group < inner / 128; group += warps) {
        Accumulator part;
        wmma::fill_fragment(part, 0.f);
        #pragma unroll
        for (int slice = 0; slice < 128; slice += step) {
            const int base = group * 128 + slice;
            #pragma unroll
            for (int i = lane; i < tile * step / 8; i += 32) {
                const int row = i / (step / 8), offset = (i % (step / 8)) * 8;
                const uint2 bytes = *reinterpret_cast<const uint2 *>(
                    codes + size_t(firstCol + row) * inner + base + offset);
                half2 pairs[4];
                fp8_decode_quad(bytes.x, pairs[0], pairs[1]);
                fp8_decode_quad(bytes.y, pairs[2], pairs[3]);
                uint4 values;
                memcpy(&values, pairs, sizeof(values));
                *reinterpret_cast<uint4 *>(&scratch.panel.weight[warp][row][offset]) = values;
                if (rows < tile) {
                    uint4 activation = {};
                    if (row < rows)
                        activation = *reinterpret_cast<const uint4 *>(input + size_t(row) * inner + base + offset);
                    *reinterpret_cast<uint4 *>(&scratch.panel.input[warp][row][offset]) = activation;
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < step; j += 16) {
                wmma::fragment<wmma::matrix_a, tile, tile, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, tile, tile, 16, half, wmma::col_major> b;
                if (rows == tile) wmma::load_matrix_sync(a, input + base + j, inner);
                else wmma::load_matrix_sync(a, &scratch.panel.input[warp][0][j], pitch);
                wmma::load_matrix_sync(b, &scratch.panel.weight[warp][0][j], pitch);
                wmma::mma_sync(part, a, b, part);
            }
            __syncwarp();
        }
        const float scale = scales[size_t(firstCol / 128) * (inner / 128) + group];
        #pragma unroll
        for (int i = 0; i < sum.num_elements; ++i)
            sum.x[i] = fmaf(part.x[i] * 256.f, scale, sum.x[i]);
    }
    __syncthreads();
    wmma::store_matrix_sync(&scratch.partial[warp][0][0], sum, tile, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < rows * tile; i += blockDim.x) {
        const int row = i / tile, col = i % tile;
        float value = 0.f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) value += scratch.partial[w][row][col];
        output.store(firstCol + col, row, value);
    }
#endif
}
}}
