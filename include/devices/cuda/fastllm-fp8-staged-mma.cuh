#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fastllm::fp8small {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template<bool CacheInL1>
__device__ __forceinline__ void Stage16Bytes(void *destination, const void *source, bool valid) {
    const unsigned shared = __cvta_generic_to_shared(destination);
    if constexpr (CacheInL1)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(shared), "l"(source), "r"(valid ? 16 : 0) : "memory");
    else
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(shared), "l"(source), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ unsigned WidenFp8Pair(const uint8_t *codes) {
    unsigned halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(*reinterpret_cast<const uint16_t*>(codes)));
    return halves;
}
#endif

// Each CTA streams sixteen output channels once for all its token fragments.
// Wider token tiles split K across fewer warps to keep both stages in shared memory.
template<class Bias, bool Add, int Fragments, int Warps>
__global__ __launch_bounds__(Warps * 32) void StagedMma16(const half *__restrict__ x, const uint8_t *__restrict__ weights,
        const float *__restrict__ scales, const Bias *__restrict__ bias, half *__restrict__ out,
        int k, int n, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int warps = Warps, tileK = 64, panelK = warps * tileK, tileRows = 8 * Fragments;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = lane / 4, pair = lane % 4;
    const int firstChannel = blockIdx.x * 16, firstToken = blockIdx.y * tileRows;
    union Tile {
        struct {
            uint8_t weights[2][16][warps][tileK];
            half activations[warps][2][tileRows][tileK];
        } staged;
        float partial[warps][Fragments][128];
    };
    __shared__ __align__(16) Tile tile;
    auto stage = [&](int panel) {
        const int slot = panel % 2;
        for (int item = tid; item < 16 * panelK / 16; item += warps * 32) {
            const int channel = item / (panelK / 16), stripe = item / 4 % warps, segment = item % 4;
            const int column = panel * panelK + stripe * tileK + segment * 16;
            const bool valid = firstChannel + channel < n && column < k;
            Stage16Bytes<false>(&tile.staged.weights[slot][channel][stripe][(segment ^ (channel % 4)) * 16],
                weights + (valid ? size_t(firstChannel + channel) * k + column : 0), valid);
        }
        for (int item = lane; item < tileRows * tileK / 8; item += 32) {
            const int token = item / 8, segment = item % 8;
            const int column = panel * panelK + warp * tileK + segment * 8;
            const bool valid = firstToken + token < tokens && column < k;
            Stage16Bytes<true>(&tile.staged.activations[warp][slot][token][(segment ^ (token % 8)) * 8],
                x + (valid ? size_t(firstToken + token) * k + column : 0), valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int panels = (k + panelK - 1) / panelK;
    float acc[Fragments][4]{};
    stage(0);
    if (panels > 1) stage(1);
    for (int panel = 0; panel < panels; ++panel) {
        if (panel + 1 < panels) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads(); // Other warps supplied part of our weight stripe.
        const int slot = panel % 2;
        #pragma unroll
        for (int step = 0; step < tileK / 16; ++step) {
            const int pos = (step ^ (row % 4)) * 16 + pair * 2;
            const auto *lo = &tile.staged.weights[slot][row][warp][pos];
            const auto *hi = &tile.staged.weights[slot][row + 8][warp][pos];
            const unsigned w0 = WidenFp8Pair(lo), w1 = WidenFp8Pair(hi);
            const unsigned w2 = WidenFp8Pair(lo + 8), w3 = WidenFp8Pair(hi + 8);
            #pragma unroll
            for (int f = 0; f < Fragments; ++f) {
                const int token = f * 8 + lane % 8, segment = step * 2 + (lane / 8) % 2;
                const unsigned address = __cvta_generic_to_shared(
                    &tile.staged.activations[warp][slot][token][(segment ^ (token % 8)) * 8]);
                unsigned x0, x1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" :
                    "=r"(x0), "=r"(x1) : "r"(address));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :
                    "+f"(acc[f][0]), "+f"(acc[f][1]), "+f"(acc[f][2]), "+f"(acc[f][3]) :
                    "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(x1));
            }
        }
        __syncthreads(); // All consumers must release the slot before the next copy or reduction.
        if (panel + 2 < panels) stage(panel + 2);
    }
    #pragma unroll
    for (int f = 0; f < Fragments; ++f) {
        const int index = row * 8 + pair * 2;
        tile.partial[warp][f][index] = acc[f][0];
        tile.partial[warp][f][index + 1] = acc[f][1];
        tile.partial[warp][f][index + 64] = acc[f][2];
        tile.partial[warp][f][index + 65] = acc[f][3];
    }
    __syncthreads();
    for (int item = tid; item < tileRows * 16; item += warps * 32) {
        const int channel = item % 16, token = item / 16;
        if (firstChannel + channel >= n || firstToken + token >= tokens) continue;
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) sum += tile.partial[w][token / 8][channel * 8 + token % 8];
        const int c = firstChannel + channel;
        half result = __float2half_rn(sum * scales[c] + (bias ? float(bias[c]) : 0.f));
        half &dest = out[size_t(firstToken + token) * n + c];
        if constexpr (Add) result = __hadd(dest, result);
        dest = result;
    }
#endif
}
} // namespace fastllm::fp8small
