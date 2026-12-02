#pragma once
#include <cassert>
#include "graph-step.h"
#include <cstdint>
#include <math_constants.h>
#include <cuda_bf16.h>
#include "../../../../third_party/flashinfer/mma.cuh"

namespace fastllm::ernie55::dsa {
using Bf16 = __nv_bfloat16;
constexpr int Heads = 16, Latent = 512, Rope = 64, Candidates = 2176;
constexpr int Keys = 32, Warps = 4, Width = Latent + Rope;

__device__ __forceinline__ int TileOffset(int row, int column) {
    return row * Width + ((column / 8) ^ (row & 7)) * 8;
}
__device__ __forceinline__ unsigned Pair(const Bf16 *p) {
    return *reinterpret_cast<const unsigned *>(p);
}

// One CTA owns all 16 local heads of one query. Four warps split the QK
// reduction, then each warp keeps 128 output channels for the full KV loop.
constexpr int DecodeTile = 128;
template <bool Decode>
__global__ void SparseAttention(const Bf16 *query, const Bf16 *queryPe, const Bf16 *latent,
                                const Bf16 *rope, const int *selected, const float *sink,
                                int start, int denseRows, Bf16 *output,
                                const GraphStep *steps, int layer, float *lse) {
#if __CUDA_ARCH__ >= 800
    using namespace flashinfer::mma;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, pair = lane % 4;
    const int length = Decode ? steps[row].length : start + row + 1;
    const int count = min(length, Candidates);
    const int begin = Decode ? int(blockIdx.y) * DecodeTile : 0;
    const int end = Decode ? min(count, begin + DecodeTile) : count;
    const size_t slot = Decode ? size_t(row) * gridDim.y + blockIdx.y : size_t(row);
    if (Decode && begin >= end) {
        if (tid < Heads) lse[slot * Heads + tid] = -CUDART_INF_F;
        return;
    }
    const int *ids;
    if constexpr (Decode) {
        ids = length > Candidates ? selected + size_t(row) * Candidates : nullptr;
        latent = static_cast<const Bf16 *>(steps[row].layers[layer].ptr[0]);
        rope = static_cast<const Bf16 *>(steps[row].layers[layer].ptr[1]);
    } else {
        ids = row < denseRows ? nullptr : selected + size_t(row - denseRows) * Candidates;
    }
    const Bf16 *q = query + size_t(row) * Heads * Latent;
    const Bf16 *qp = queryPe + size_t(row) * Heads * Rope;
    Bf16 *dst = output + slot * Heads * Latent;
    __shared__ __align__(16) Bf16 kv[Keys * Width], prob[Heads][Keys];
    __shared__ float dots[Warps][Heads][Keys], rescale[Heads], invSum[Heads];
    unsigned qr[9][4];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int d = (warp * 9 + k) * 16;
        const int stride = d < Latent ? Latent : Rope;
        const Bf16 *v = (d < Latent ? q + d : qp + (d - Latent)) + group * stride + 2 * pair;
        qr[k][0] = Pair(v);
        qr[k][1] = Pair(v + 8 * stride);
        qr[k][2] = Pair(v + 8);
        qr[k][3] = Pair(v + 8 * stride + 8);
    }
    float acc[8][8] = {};
    // Each warp normalizes four heads, one lane per key.
    float maximum[4], denominator[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        maximum[i] = begin == 0 ? sink[warp * 4 + i] : -CUDART_INF_F;
        denominator[i] = maximum[i] == -CUDART_INF_F ? 0.f : 1.f;
    }
    for (int first = begin; first < end; first += Keys) {
        int key = ids && first + lane < end ? ids[first + lane] : first + lane;
        const bool valid = first + lane < end && key >= 0;
        key = valid ? key : 0;
        #pragma unroll
        for (int j = warp; j < Keys; j += Warps) {
            const int id = __shfl_sync(0xffffffff, key, j);
            for (int v = lane; v < Width / 8; v += 32) {
                Bf16 *to = kv + TileOffset(j, v * 8);
                const Bf16 *src = v < Latent / 8 ?
                    latent + size_t(id) * Latent + v * 8 :
                    rope + size_t(id) * Rope + (v * 8 - Latent);
                const unsigned sm = __cvta_generic_to_shared(to);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src));
            }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float c[8] = {};
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                unsigned b[4];
                ldmatrix_m8n8x4(b, kv + TileOffset(n * 16 + lane % 8 + lane / 16 * 8,
                                                   (warp * 9 + k) * 16 + ((lane / 8) & 1) * 8));
                mma_sync_m16n16k16_row_col_f16f16f32<Bf16>(c, qr[k], b);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                dots[warp][group + ((i / 2) & 1) * 8][16 * n + i / 4 * 8 + pair * 2 + (i & 1)] = c[i];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = warp * 4 + i;
            float s = (dots[0][h][lane] + dots[1][h][lane] + dots[2][h][lane] + dots[3][h][lane]) * .0625f;
            if (!valid) s = -CUDART_INF_F;
            float m = s;
            #pragma unroll
            for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
            m = fmaxf(maximum[i], m);
            const float safeMax = m == -CUDART_INF_F ? 0.f : m;
            const float alpha = __expf(maximum[i] - safeMax);
            float p = __expf(s - safeMax);
            prob[h][lane] = Bf16(p);
            #pragma unroll
            for (int d = 16; d; d /= 2) p += __shfl_xor_sync(0xffffffff, p, d);
            denominator[i] = denominator[i] * alpha + p;
            maximum[i] = m;
            if (!lane) {
                rescale[h] = alpha;
                if (first + Keys >= end) {
                    invSum[h] = denominator[i] > 0.f ? 1.f / denominator[i] : 0.f;
                    if constexpr (Decode) lse[slot * Heads + h] = m + logf(denominator[i]);
                }
            }
        }
        __syncthreads();
        unsigned a[2][4];
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            ldmatrix_m8n8x4(a[k], &prob[lane % 16][16 * k + lane / 16 * 8]);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][i] *= rescale[group + ((i / 2) & 1) * 8];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                unsigned b[4];
                ldmatrix_m8n8x4_trans(b, kv + TileOffset(k * 16 + lane % 16, warp * 128 + n * 16 + lane / 16 * 8));
                mma_sync_m16n16k16_row_col_f16f16f32<Bf16>(acc[n], a[k], b);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int h = group + ((i / 2) & 1) * 8;
            const int col = warp * 128 + n * 16 + i / 4 * 8 + pair * 2;
            *reinterpret_cast<__nv_bfloat162 *>(dst + h * Latent + col) =
                __floats2bfloat162_rn(acc[n][i] * invSum[h], acc[n][i + 1] * invSum[h]);
        }
    }
#endif
}
} // namespace fastllm::ernie55::dsa
