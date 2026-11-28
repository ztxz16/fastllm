#pragma once
#include "naive-n05-attention-bulk.cuh"
#include "naive-n05-sm90-fp8-cache.cuh"

namespace naive_dsa_gather_sm90 {
using B = __nv_bfloat16;
template <int Heads, int Tile, bool Fp8 = false> struct Storage {
    __align__(16) B query[Heads][200];
    B prob[Heads][2056];
    using Element = std::conditional_t<Fp8, uint8_t, B>;
    union {
        Element key[2][Tile][Fp8 ? 208 : 200];
        Element value[2][Tile][Fp8 ? 144 : 136];
    } tile;
    int keyIndex[2048], valueIndex[2048];
};

template <int Width, int Threads, typename Element, int Tile, int Pitch>
__device__ __forceinline__ void Stage(Element (&tile)[Tile][Pitch], const void *src, int stride,
                                      const int *indices, int first, int kvHead) {
    constexpr int elements = 16 / sizeof(Element);
    constexpr int vectors = Width / elements;
    for (int i = threadIdx.x; i < Tile * vectors; i += Threads) {
        const int slot = i / vectors, col = i % vectors * elements;
        const int idx = indices[first + slot];
        const size_t at = size_t(max(idx, 0)) * stride + kvHead * Width + col;
        naive_dsa_decode::Copy<true>(&tile[slot][col], static_cast<const Element *>(src) + at, idx >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Adjacent GQA heads share a gather. Keep K and V page translations distinct,
// and retain the same per-head MMA order and BF16 softmax boundaries as DecodeRow.
template <int Heads, int Tile, class Batch, class Writer, bool Fp8KV = false>
__device__ __forceinline__ void GatherRow(const Batch &batch, const B *query, const float *sink, B *out, Writer write) {
#if __CUDA_ARCH__ == 900
    using namespace naive_attention_bulk;
    static_assert((Heads == 8 || Heads == 16) && (Tile == 64 || Tile == 128));
    constexpr int threads = Heads * 32;
    extern __shared__ __align__(16) unsigned char shared[];
    auto &s = *reinterpret_cast<Storage<Heads, Tile, Fp8KV> *>(shared);
    const int t = threadIdx.x, l = t % 32, warp = t / 32, row = blockIdx.x;
    const int head = blockIdx.y * Heads, kh = head / 16;
    const int length = naive_dsa_decode::Length(batch.rows[row]);
    if (!length) {
        for (int i = t; i < Heads * 16; i += threads)
            write.zero(out, row, head * 128 + i * 8);
        return;
    }
    const auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    for (int i = t; i < 2048; i += threads) {
        const int k = r.indices[i];
        const bool valid = k >= 0 && k < length;
        s.keyIndex[i] = valid ? FastllmNaivePhysicalRow(r, k) : -1;
        s.valueIndex[i] = valid ? FastllmNaivePhysicalRow(r, k, true) : -1;
    }
    if (l < 24)
        *reinterpret_cast<uint4 *>(&s.query[warp][l * 8]) =
            reinterpret_cast<const uint4 *>(query + (size_t(row) * 64 + head + warp) * 192)[l];
    __syncthreads();
    Stage<192, threads>(s.tile.key[0], r.key, r.keyStride, s.keyIndex, 0, kh);
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
    constexpr bool registerQuery = Fp8KV && Heads == 16;
    uint32_t savedQ[registerQuery ? 12 : 1][2];
    if constexpr (registerQuery) {
        const int part = warp / (Tile / 16) * 8;
        if (part < Heads) {
#pragma unroll
            for (int d = 0; d < 192; d += 16)
                ld2(savedQ[d / 16], &s.query[part + (l & 7)][d + ((l >> 3) & 1) * 8]);
        }
    }
    for (int first = 0; first < 2048; first += Tile) {
        const int bank = first / Tile % 2;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + Tile < 2048)
            Stage<192, threads>(s.tile.key[1 - bank], r.key, r.keyStride, s.keyIndex,
                                           first + Tile, kh);
        if (warp < (Tile / 16) * (Heads / 8)) {
            const int part = warp / (Tile / 16) * 8, base = (warp % (Tile / 16)) * 16;
            float scores[4]{};
#pragma unroll
            for (int d = 0; d < 192; d += 16) {
                uint32_t a[4], b[2];
                if constexpr (Fp8KV) naive_fp8_cache::KeyRegisters(a, s.tile.key[bank], base, d, l);
                else ld4(a, &s.tile.key[bank][base + ar][d + ac]);
                if constexpr (registerQuery) {
                    b[0] = savedQ[d / 16][0];
                    b[1] = savedQ[d / 16][1];
                }
                else ld2(b, &s.query[part + (l & 7)][d + ((l >> 3) & 1) * 8]);
                mma(scores, a, b);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = first + base + l / 4 + j / 2 * 8;
                s.prob[part + (l % 4) * 2 + j % 2][k] = __float2bfloat16(
                    s.keyIndex[k] < 0
                        ? -INFINITY
                        : naive_dsa_decode::Round(naive_dsa_decode::Round(scores[j]) * rsqrtf(192.f)));
            }
        }
    }
    __syncthreads();
    Stage<128, threads>(s.tile.value[0], r.value, 512, s.valueIndex, 0, kh);
    Normalize<2048, false>(&s.prob[0][0], sink, head, 2048, warp, l);
    float acc[4]{};
    for (int first = 0; first < 2048; first += Tile) {
        const int bank = first / Tile % 2;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + Tile < 2048)
            Stage<128, threads>(s.tile.value[1 - bank], r.value, 512, s.valueIndex,
                                           first + Tile, kh);
#pragma unroll
        for (int k = 0; k < Tile; k += 16) {
            uint32_t a[4], b[2];
            if constexpr (Fp8KV) naive_fp8_cache::ValueRegisters(a, s.tile.value[bank], k, (warp % 8) * 16, l);
            else ldt4(a, &s.tile.value[bank][k + (l & 7) + (l >> 4) * 8][(warp % 8) * 16 + ((l >> 3) & 1) * 8]);
            ld2(b, &s.prob[(warp / 8) * 8 + (l & 7)][first + k + ((l >> 3) & 1) * 8]);
            mma(acc, a, b);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = Fp8KV ? l / 4 * 2 + j / 2 : l / 4 + j / 2 * 8;
        s.query[warp / 8 * 8 + l % 4 * 2 + j % 2][warp % 8 * 16 + col] = __float2bfloat16_rn(acc[j]);
    }
    __syncthreads();
    for (int i = t; i < Heads * 16; i += threads)
        write(out, row, head * 128 + i * 8, *reinterpret_cast<const uint4 *>(&s.query[i / 16][i % 16 * 8]));
#endif
}
template <int Heads, int Tile, class Batch, class Writer, bool Fp8KV = false>
__global__ __launch_bounds__(Heads * 32) void GatherAttention32(const __grid_constant__ Batch batch,
        const B *query, const float *sink, B *out, Writer write) {
    GatherRow<Heads, Tile, Batch, Writer, Fp8KV>(batch, query, sink, out, write);
}
} // namespace naive_dsa_gather_sm90
