#pragma once

#include "models/qwen4-kernel-image.cuh"

namespace fastllm_gguf_sm75 {

__device__ __forceinline__ int2 Dot16(int a, int b) {
    int2 result{};
#if __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{0,0};"
        : "=r"(result.x), "=r"(result.y) : "r"(a), "r"(b));
#endif
    return result;
}

// Q6_K blocks are 210 bytes. Aligned 32-bit reads with a funnel shift
// assemble both alignments without splitting every word into two halfwords.
// The ql/qh payload is followed by scales, so the lookahead stays in-block.
__device__ __forceinline__ unsigned LoadQ6(const void *data, int offset) {
    const auto addr = reinterpret_cast<uintptr_t>(data);
    const auto *p = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3)) + offset;
    return __funnelshift_r(__ldg(p), __ldg(p + 1), 8 * (addr & 2));
}

// One group of four lanes decodes one output channel. The MMA B fragment
// uses the lane group as input row, but D returns two input rows per lane.
// Consume the GGUF blocks in place, including the unaligned Q6_K payload.
template<ggml_type Type, typename T, int Tiles>
static __device__ __forceinline__ void KQuantTile(const void *__restrict__ weights,
                                 const block_q8_1 *__restrict__ input,
                                 T *__restrict__ output, int blocks, int stride, int pitch, int tokens, int block) {
    if constexpr (Tiles == 4) {
        // Only the large contiguous 2048-wide Q6_K head uses four tiles.
        static_assert(Type == GGML_TYPE_Q6_K);
        blocks = 8;
        stride = 64;
    }
    const int col = threadIdx.x % 4, group = (threadIdx.x % 32) / 4;
    const int base = (block * 4 + threadIdx.x / 32) * (8 * Tiles) + group;
    float2 sums[Tiles] = {};
    // Alias a valid activation for unused MMA columns and suppress their stores.
    const auto *x = input + min(group, tokens - 1) * stride;
    const auto *even = input + min(2 * col, tokens - 1) * stride;
    const auto *odd = input + min(2 * col + 1, tokens - 1) * stride;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int idx = (base + 8 * tile) * blocks + b;
            float2 &acc = sums[tile];
            if constexpr (Type == GGML_TYPE_Q6_K) {
                const auto &w = static_cast<const block_q6_K *>(weights)[idx];
                const float d = __half2float(w.d);
                float2 tmp{};
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unsigned lo[2], hi[2], high[2];
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int off = t * 4 + col;
                        high[t] = LoadQ6(w.qh, i * 8 + off);
                        lo[t] = LoadQ6(w.ql, i * 16 + off);
                        hi[t] = LoadQ6(w.ql, i * 16 + off + 8);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = i * 4 + j;
                        int2 dots[2];
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            unsigned v = ((((j & 1) ? hi[t] : lo[t]) >> ((j / 2) * 4)) & 0x0f0f0f0fu) |
                                         (((high[t] >> (2 * j)) & 0x03030303u) << 4);
                            // Each byte is in [0, 63], so the addition cannot carry.
                            v = (v + 0x60606060u) ^ 0x80808080u;
                            dots[t] = Dot16(v, get_int_b4(x[b * 8 + k].qs, t * 4 + col));
                        }
                        // Both groups of 16 share the activation scale.
                        const int scales = reinterpret_cast<const int16_t *>(w.scales)[k];
                        const int u = int(int8_t(scales)), v = scales >> 8;
                        tmp.x += __low2float(even[b * 8 + k].ds) * float(u * dots[0].x + v * dots[1].x);
                        tmp.y += __low2float(odd[b * 8 + k].ds) * float(u * dots[0].y + v * dots[1].y);
                    }
                }
                acc.x += d * tmp.x;
                acc.y += d * tmp.y;
            } else {
                const auto &w = static_cast<const block_q5_K *>(weights)[idx];
                const float2 d = __half22float2(w.dm);
                const unsigned h0 = get_int_b4(w.qh, col), h1 = get_int_b4(w.qh, col + 4);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned x0 = get_int_b4(w.qs, (k / 2) * 8 + col);
                    const unsigned x1 = get_int_b4(w.qs, (k / 2) * 8 + col + 4);
                    const unsigned v0 = ((x0 >> (4 * (k & 1))) & 0x0f0f0f0f) | (((h0 >> k) & 0x01010101) << 4);
                    const unsigned v1 = ((x1 >> (4 * (k & 1))) & 0x0f0f0f0f) | (((h1 >> k) & 0x01010101) << 4);
                    const int a = get_int_b4(x[b * 8 + k].qs, col), b1 = get_int_b4(x[b * 8 + k].qs, col + 4);
                    const int2 z = Dot16(v0, a), y = Dot16(v1, b1);
                    // The minimum term needs the exact integer sum, not the rounded half in ds.y.
                    const int2 g = Dot16(0x01010101, a), f = Dot16(0x01010101, b1);
                    const int sc = k < 4 ? (w.scales[k] & 63)
                                         : ((w.scales[k + 4] & 15) | ((w.scales[k - 4] >> 6) << 4));
                    const int mn = k < 4 ? (w.scales[k + 4] & 63)
                                         : ((w.scales[k + 4] >> 4) | ((w.scales[k] >> 6) << 4));
                    acc.x += __low2float(even[b * 8 + k].ds) * (d.x * (sc * (z.x + y.x)) - d.y * (mn * (g.x + f.x)));
                    acc.y += __low2float(odd[b * 8 + k].ds) * (d.x * (sc * (z.y + y.y)) - d.y * (mn * (g.y + f.y)));
                }
            }
        }
    }
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int row = base + 8 * tile;
        if (2 * col < tokens) output[row + 2 * col * pitch] = T(sums[tile].x);
        if (2 * col + 1 < tokens) output[row + (2 * col + 1) * pitch] = T(sums[tile].y);
    }
}

template<ggml_type Type, typename T, int Tiles>
static __global__ void KQuantMma8(const void *__restrict__ weights,
                                 const block_q8_1 *__restrict__ input,
                                 T *__restrict__ output, int blocks, int stride, int pitch, int tokens) {
    KQuantTile<Type, T, Tiles>(weights, input, output, blocks, stride, pitch, tokens, blockIdx.x);
}

template<ggml_type Type, typename T, int Tiles>
static bool Launch(const void *w, const void *x, T *out, int cols, int rows, int stride,
                   int pitch, int tokens, cudaStream_t stream) {
    if (Type == GGML_TYPE_Q6_K && (reinterpret_cast<uintptr_t>(w) & 3)) return false;
    if (!Qwen4HasKernelImage<KQuantMma8<Type, T, Tiles>, 75>()) return false;
    KQuantMma8<Type, T, Tiles><<<rows / (32 * Tiles), 128, 0, stream>>>(
        w, static_cast<const block_q8_1 *>(x), out, cols / 256, stride / 32, pitch, tokens);
    return true;
}

} // namespace fastllm_gguf_sm75
