#pragma once
#include "devices/cuda/fastllm-mxfp8-activation.cuh"
#include "naive-n05-prefill-mma.cuh"
#include "naive-n05-sm90-fp8-cache.cuh"
#include "devices/cuda/naive-n05-swa-prefill.cuh"
namespace naive_prefill_mma {
// The Hopper block32 GEMM uses the standalone quantizer's 1e-4 floor and FP32 scale.
template<bool Pair = false>
__device__ __forceinline__ void StoreSwaBlock32(FastllmMxfp8Activation dst, int row, int col, uint4 word) {
    const auto *values = reinterpret_cast<const __nv_bfloat16 *>(&word);
    float maximum = 1.e-4f;
#pragma unroll
    for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, fabsf(__bfloat162float(values[i])));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1, 4));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2, 4));
    if constexpr (Pair) {
        const unsigned exponent = isinf(maximum) ? 255u : fastllm_mxfp8::ScaleExponent(maximum);
        const float inv = __uint_as_float(exponent == 255 ? 0u : (254u - exponent) << 23);
        if (col % 32 == 0) dst.scales[fastllm_mxfp8::ScaleIndex(dst, row, col)] = exponent;
        // Preserve an all-zero vector explicitly on masked graph replays.
        if ((word.x | word.y | word.z | word.w) == 0) {
            *reinterpret_cast<uint2 *>(dst.values + size_t(row) * dst.width + col) = make_uint2(0, 0);
            return;
        }
        auto encode = [inv](unsigned bits) -> unsigned {
            const float a = __uint_as_float(bits << 16) * inv;
            const float b = __uint_as_float(bits & 0xffff0000u) * inv;
            return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
        };
        const uint2 bytes = make_uint2(encode(word.x) | (encode(word.y) << 16),
                                       encode(word.z) | (encode(word.w) << 16));
        *reinterpret_cast<uint2 *>(dst.values + size_t(row) * dst.width + col) = bytes;
        return;
    }
    const float scale = exp2f(ceilf(log2f(maximum / 448.f)));
    if (col % 32 == 0) dst.scales[fastllm_mxfp8::ScaleIndex(dst, row, col)] = __float_as_uint(scale) >> 23;
    alignas(8) __nv_fp8_e4m3 packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) packed[i] = __nv_fp8_e4m3(__bfloat162float(values[i]) / scale);
    *reinterpret_cast<uint2 *>(dst.values + size_t(row) * dst.width + col) = *reinterpret_cast<uint2 *>(packed);
}
template <int Queries, bool Compact = false> struct SwaQueryStorage {
    using Element = std::conditional_t<Compact, uint8_t, BF>;
    static constexpr int ValuePitch = Compact ? 144 : 136;
    using ValueRow = Element[ValuePitch];
    BF q[Queries][8][200];
    union {
        Element k[128 + Queries - 1][Compact ? 208 : 200];
        ValueRow v[128 + Queries - 1];
    } tile;
    BF prob[Queries][8][136];
    int selected[128 + Queries - 1];

    // The independent V tile follows the aligned end of the score storage.
    static constexpr size_t ValueOffset() { return (sizeof(SwaQueryStorage) + 15) & ~size_t(15); }
    static constexpr size_t VerifyBytes() { return ValueOffset() + (128 + Queries - 1) * sizeof(ValueRow); }
    __device__ ValueRow *Values() { return reinterpret_cast<ValueRow *>(reinterpret_cast<char *>(this) + ValueOffset()); }
};
template <int Width, int Pitch, int Rows, int Threads = 256, bool Wait = true, class KV>
__device__ void LoadSwaUnion(BF (*dst)[Pitch], int *selected, KV kv, int first, int keys, int stride,
                             int head) {
    int t = threadIdx.x;
    for (int row = t; row < Rows; row += Threads) {
        int logical = first + row;
        selected[row] = logical >= 0 && logical < keys ? kv.PhysicalRow(logical) : -1;
    }
    __syncthreads();
    for (int i = t; i < Rows * (Width / 8); i += Threads) {
        int row = i / (Width / 8), d = i % (Width / 8) * 8, k = selected[row];
        naive_dsa_decode::Copy<true>(
            &dst[row][d],
            FastllmNaiveKVRow(kv.base, kv.fp8) + ((size_t)max(0, k) * stride + kv.offset + head * Width + d), k >= 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr (Wait) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
}
template <int Teams = 1, bool DenseWindow = false, int Queries, bool Compact>
__device__ __forceinline__ void SwaQueryScores(SwaQueryStorage<Queries, Compact> &s, const int *offsets,
        const int *lengths, int count, const float *sink, int head, int w, int l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    const int team = Teams == 1 ? 0 : threadIdx.x / 256;
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
#pragma unroll
    for (int base = 0; base < Queries; base += Teams) if (int r = base + team; r < count) {
        float scores[4] = {};
#pragma unroll
        for (int d = 0; d < 192; d += 16) {
            uint32_t a[4], b[2];
            if constexpr (Compact) naive_fp8_cache::KeyRegisters(a, s.tile.k, offsets[r] + w * 16, d, l);
            else ld4(a, &s.tile.k[offsets[r] + w * 16 + ar][d + ac]);
            ld2(b, &s.q[r][l & 7][d + ((l >> 3) & 1) * 8]);
            mma(scores, a, b);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = (l % 4) * 2 + i % 2, k = w * 16 + l / 4 + (i / 2) * 8;
            s.prob[r][h][k] = __float2bfloat16(
                k < lengths[r] && (DenseWindow || s.selected[offsets[r] + k] >= 0) ? naive_dsa_decode::Round(naive_dsa_decode::Round(scores[i]) * rsqrtf(192.f))
                                       : -INFINITY);
        }
    }
    __syncthreads();
#pragma unroll
    for (int base = 0; base < Queries; base += Teams) if (int r = base + team; r < count)
        // Every masked slot in the resident window was set to -INFINITY.
        Normalize<128, false>(&s.prob[r][0][0], sink, head, DenseWindow ? 128 : lengths[r], w, l);
    __syncthreads();
#endif
}
template <bool Pack = false, int Teams = 1, bool Block32 = false, bool Paired = false, int Queries, bool Compact>
__device__ __forceinline__ void SwaQueryValues(SwaQueryStorage<Queries, Compact> &s, const int *offsets,
        BF *out, int row, int count, int heads, int head, int w, int l, const int *lengths = nullptr,
        FastllmMxfp8Activation packed = {}, typename SwaQueryStorage<Queries, Compact>::ValueRow *valueTile = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    const auto values = valueTile ? valueTile : s.tile.v;
    const int team = Teams == 1 ? 0 : threadIdx.x / 256;
    float acc[(Queries + Teams - 1) / Teams][4] = {};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
#pragma unroll
        for (int base = 0; base < Queries; base += Teams) if (int r = base + team; r < count) {
            uint32_t a[4], b[2];
            if constexpr (Compact) naive_fp8_cache::ValueRegisters(a, values, offsets[r] + k, w * 16, l);
            else ldt4(a, &values[offsets[r] + k + (l & 7) + (l >> 4) * 8][w * 16 + ((l >> 3) & 1) * 8]);
            ld2(b, &s.prob[r][l & 7][k + ((l >> 3) & 1) * 8]);
            mma(acc[base / Teams], a, b);
        }
    }
#pragma unroll
    for (int base = 0; base < Queries; base += Teams)
        if (int r = base + team; r < count) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h = (l % 4) * 2 + i % 2, col = w * 16 + (Compact ? l / 4 * 2 + i / 2 : l / 4 + (i / 2) * 8);
                const BF value = __float2bfloat16(lengths && !lengths[r] ? 0.f : acc[base / Teams][i]);
                if constexpr (Pack) s.q[r][h][col] = value;
                else out[((size_t)(row + r) * heads + head + h) * 128 + col] = value;
            }
        }
    if constexpr (Pack) {
        // Q is dead after the score MMA. Transpose the PV fragments there so
        // adjacent lanes can write BF16 and quantize the same rounded values.
        __syncthreads();
        for (int i = threadIdx.x; i < count * 128; i += 256 * Teams) {
            const int r = i / 128, h = i / 16 % 8, col = i % 16 * 8;
            const uint4 value = *reinterpret_cast<const uint4 *>(&s.q[r][h][col]);
            const int offset = (head + h) * 128 + col;
            *reinterpret_cast<uint4 *>(out + size_t(row + r) * heads * 128 + offset) = value;
            if constexpr (Block32) StoreSwaBlock32<Paired>(packed, row + r, offset, value);
            else fastllm_mxfp8::Store8(packed, row + r, offset, value);
        }
    }
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// Each warp owns 16 tokens (or output columns) by eight query heads.
// Publish an MMA fragment in head-major order in a single transposed store.
__device__ __forceinline__ void SwaStoreFragment(BF *dst, int pitch, int tile, int lane, float (&v)[4]) {
    unsigned pairs[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto pair = __floats2bfloat162_rn(v[2*i], v[2*i+1]);
        memcpy(&pairs[i], &pair, sizeof(pair));
    }
    const unsigned addr = __cvta_generic_to_shared(dst + (lane & 7) * pitch + tile * 16 + ((lane >> 3) & 1) * 8);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                 :: "r"(addr), "r"(pairs[0]), "r"(pairs[1]) : "memory");
}
#endif
// Exactly four keys per lane for the 128-token sliding window.
__device__ __forceinline__ void NormalizeSwaWindow(BF *prob, const float *sink, int head, int n, int lane) {
    float value[4], mx = sink ? sink[head] : -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        value[j] = lane + j*32 < n ? float(prob[lane + j*32]) : -INFINITY;
        mx = fmaxf(mx, value[j]);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    #pragma unroll
    for (int j = 0; j < 4; ++j) value[j] = lane + j*32 < n ? __expf(value[j] - mx) : 0.f;
    float first = value[0];
    if (lane == 0 && sink) first += __expf(sink[head] - mx);
    float den = naive_dsa_decode::WarpSum((first + value[2]) + (value[1] + value[3]));
    den = __shfl_sync(0xffffffff, den, 0);
    const float inv = den > 0.f ? __fdividef(1.f, den) : 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) prob[lane + j*32] = __float2bfloat16(den > 0.f ? value[j] * inv : 0.f);
}
template <bool Window = false, bool Partial = false, int Queries>
__device__ __forceinline__ void SwaWindowScores(SwaQueryStorage<Queries> &s, const int *offsets,
        const int *lengths, int count, const float *sink, int head, int w, int l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
#pragma unroll
    for (int r = 0; r < Queries; ++r) if (r < count) {
        float scores[4] = {};
#pragma unroll
        for (int d = 0; d < 192; d += 16) {
            uint32_t a[4], b[2];
            ld4(a, &s.tile.k[offsets[r] + w * 16 + ar][d + ac]);
            ld2(b, &s.q[r][l & 7][d + ((l >> 3) & 1) * 8]);
            mma(scores, a, b);
        }
#if __CUDA_ARCH__ >= 900
        if constexpr (Window) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = w * 16 + l / 4 + (i / 2) * 8;
                scores[i] = k < lengths[r] ? naive_dsa_decode::Round(scores[i]) * rsqrtf(192.f) : -INFINITY;
            }
            SwaStoreFragment(&s.prob[r][0][0], 136, w, l, scores);
        } else
#endif
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = (l % 4) * 2 + i % 2, k = w * 16 + l / 4 + (i / 2) * 8;
            s.prob[r][h][k] = __float2bfloat16(
                k < lengths[r] && s.selected[offsets[r] + k] >= 0 ? naive_dsa_decode::Round(naive_dsa_decode::Round(scores[i]) * rsqrtf(192.f))
                                       : -INFINITY);
        }
    }
    if constexpr (Partial) asm volatile("bar.sync 2, 512;" ::: "memory");
    else __syncthreads();
#pragma unroll
    for (int r = 0; r < Queries; ++r) if (r < count) {
        if constexpr (Window) NormalizeSwaWindow(&s.prob[r][w][0], sink, head + w, lengths[r], l);
        else Normalize<128, false>(&s.prob[r][0][0], sink, head, lengths[r], w, l);
    }
    if constexpr (!Partial) __syncthreads();
#endif
}
template <bool Pack = false, bool Window = false, int Queries>
__device__ __forceinline__ void SwaWindowValues(SwaQueryStorage<Queries> &s, const int *offsets,
        BF *out, int row, int count, int heads, int head, int w, int l, const int *lengths = nullptr,
        FastllmMxfp8Activation packed = {}, BF (*valueTile)[136] = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    const auto values = valueTile ? valueTile : s.tile.v;
    float acc[Queries][4] = {};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
#pragma unroll
        for (int r = 0; r < Queries; ++r) if (r < count) {
            uint32_t a[4], b[2];
            ldt4(a, &values[offsets[r] + k + (l & 7) + (l >> 4) * 8][w * 16 + ((l >> 3) & 1) * 8]);
            ld2(b, &s.prob[r][l & 7][k + ((l >> 3) & 1) * 8]);
            mma(acc[r], a, b);
        }
    }
#pragma unroll
    for (int r = 0; r < Queries; ++r)
        if (r < count) {
#if __CUDA_ARCH__ >= 900
            if constexpr (Window) {
                SwaStoreFragment(out, 128, w, l, acc[r]);
            } else
#endif
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h = (l % 4) * 2 + i % 2, col = w * 16 + l / 4 + (i / 2) * 8;
                const BF value = __float2bfloat16(lengths && !lengths[r] ? 0.f : acc[r][i]);
                if constexpr (Pack) s.q[r][h][col] = value;
                else out[((size_t)(row + r) * heads + head + h) * 128 + col] = value;
            }
        }
    if constexpr (Pack) {
        // Q is dead after the score MMA. Transpose the PV fragments there so
        // adjacent lanes can write BF16 and quantize the same rounded values.
        __syncthreads();
        for (int i = threadIdx.x; i < count * 128; i += 256) {
            const int r = i / 128, h = i / 16 % 8, col = i % 16 * 8;
            const uint4 value = *reinterpret_cast<const uint4 *>(&s.q[r][h][col]);
            const int offset = (head + h) * 128 + col;
            *reinterpret_cast<uint4 *>(out + size_t(row + r) * heads * 128 + offset) = value;
            fastllm_mxfp8::Store8(packed, row + r, offset, value);
        }
    }
#endif
}
template <int Queries>
__global__ __launch_bounds__(256) void SwaQueryTile(const BF *q, FastllmNaiveKV key, FastllmNaiveKV value,
                                                    const float *sink, BF *out, int rows, int heads, int kvHeads,
                                                    int stride, int keys, int past) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    extern __shared__ __align__(16) char memory[];
    auto &s = *(SwaQueryStorage<Queries> *)memory;
    int row = blockIdx.x * Queries, head = blockIdx.y * 8, kh = head / (heads / kvHeads);
    int t = threadIdx.x, l = t % 32, w = t / 32;
    for (int i = t; i < Queries * 8 * 24; i += 256) {
        int r = i / (8 * 24), h = i / 24 % 8, d = i % 24 * 8;
        *(uint4 *)&s.q[r][h][d] = row + r < rows
                                      ? *(const uint4 *)(q + ((size_t)(row + r) * heads + head + h) * 192 + d)
                                      : make_uint4(0, 0, 0, 0);
    }
    int offsets[Queries], lengths[Queries];
#pragma unroll
    for (int r = 0; r < Queries; ++r) { offsets[r] = r; lengths[r] = 128; }
    LoadSwaUnion<192, 200, 128 + Queries - 1>(s.tile.k, s.selected, key, past + row + 1 - 128, keys, stride, kh);
    SwaQueryScores(s, offsets, lengths, min(Queries, rows - row), sink, head, w, l);
    LoadSwaUnion<128, 136, 128 + Queries - 1>(s.tile.v, s.selected, value, past + row + 1 - 128, keys, kvHeads * 128,
                                              kh);
    SwaQueryValues(s, offsets, out, row, min(Queries, rows - row), heads, head, w, l);
#endif
}
// One warp owns a query. Keep its Q fragments in registers across all key
// tiles and reuse each probability fragment across all output columns. The
// Q/K and P/V MMA order and BF16 boundaries match SwaQueryTile. Once Q is in
// registers, its shared storage becomes K/V storage; prefetch V while the
// unchanged softmax runs. The existing kernel remains the small-shape fallback.
template <int Queries> struct SwaRegisterStorage {
    union {
        BF q[Queries][8][200];
        BF k[128 + Queries - 1][200];
        BF v[128 + Queries - 1][136];
    } tile;
    BF prob[Queries][8][136];
    int selected[128 + Queries - 1];
};
template <int Queries>
__global__ __launch_bounds__(Queries * 32) void SwaRegisterTile(const BF *q, FastllmNaiveKV key,
                                                                FastllmNaiveKV value, const float *sink,
                                                                BF *out, int rows, int heads, int kvHeads,
                                                                int stride, int keys, int past) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_attention_bulk;
    constexpr int Threads = Queries * 32;
    extern __shared__ __align__(16) char memory[];
    auto &s = *(SwaRegisterStorage<Queries> *)memory;
    const int row = blockIdx.x * Queries, head = blockIdx.y * 8, kh = head / (heads / kvHeads), t = threadIdx.x,
              l = t % 32, r = t / 32;
    for (int i = t; i < Queries * 8 * 24; i += Threads) {
        int rr = i / (8 * 24), h = i / 24 % 8, d = i % 24 * 8;
        *(uint4 *)&s.tile.q[rr][h][d] =
            row + rr < rows ? *(const uint4 *)(q + ((size_t)(row + rr) * heads + head + h) * 192 + d)
                            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    uint32_t query[12][2];
#pragma unroll
    for (int d = 0; d < 12; ++d)
        ld2(query[d], &s.tile.q[r][l & 7][d * 16 + ((l >> 3) & 1) * 8]);
    __syncthreads();
    LoadSwaUnion<192, 200, 128 + Queries - 1, Threads, true>(s.tile.k, s.selected, key, past + row + 1 - 128,
                                                             keys, stride, kh);
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
    if (row + r < rows) {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float scores[4] = {};
#pragma unroll
            for (int d = 0; d < 12; ++d) {
                uint32_t a[4];
                ld4(a, &s.tile.k[r + kb * 16 + ar][d * 16 + ac]);
                mma(scores, a, query[d]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int h = (l % 4) * 2 + i % 2, k = kb * 16 + l / 4 + (i / 2) * 8;
                s.prob[r][h][k] = __float2bfloat16(
                    s.selected[r + k] >= 0
                        ? naive_dsa_decode::Round(naive_dsa_decode::Round(scores[i]) * rsqrtf(192.f))
                        : -INFINITY);
            }
        }
    }
    __syncthreads();
    LoadSwaUnion<128, 136, 128 + Queries - 1, Threads, false>(s.tile.v, s.selected, value, past + row + 1 - 128,
                                                              keys, kvHeads * 128, kh);
    for (int h = r; h < 8; h += Queries) {
#pragma unroll
        for (int rr = 0; rr < Queries; ++rr)
            if (row + rr < rows)
                Normalize<128, false>(&s.prob[rr][0][0], sink, head, 128, h, l);
    }
    __syncthreads();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (row + r < rows) {
        float acc[8][4] = {};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            uint32_t b[2];
            ld2(b, &s.prob[r][l & 7][k + ((l >> 3) & 1) * 8]);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t a[4];
                ldt4(a, &s.tile.v[r + k + (l & 7) + (l >> 4) * 8][w * 16 + ((l >> 3) & 1) * 8]);
                mma(acc[w], a, b);
            }
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                out[((size_t)(row + r) * heads + head + (l % 4) * 2 + i % 2) * 128 + w * 16 + l / 4 +
                    (i / 2) * 8] = __float2bfloat16(acc[w][i]);
        }
    }
#endif
}
// One warp per query shares the overlapping chronological K/V windows.
template <int R> struct ContigWindow {
    union {
        BF k[127 + R][200];
        BF v[127 + R][136];
    } tile;
    BF prob[R][8][136];
};
template <int R, int Width, int Pitch>
__device__ __forceinline__ void LoadContiguousWindow(BF (*smem)[Pitch], const BF *base, int first, int keys, int stride,
                                                     int kh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int i = threadIdx.x; i < (127 + R) * (Width / 8); i += R * 32) {
        const int key = first + i / (Width / 8), d = i % (Width / 8) * 8;
        naive_dsa_decode::Copy<true>(&smem[i / (Width / 8)][d],
                                     base + (size_t)max(0, min(key, keys - 1)) * stride + kh * Width + d,
                                     key >= 0 && key < keys);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> struct StagedSwaBatch { FastllmNaiveStagedSwa entries[N]; };
static_assert(sizeof(StagedSwaBatch<32>) + 64 <= 4096);

template <int R, int N>
__global__ __launch_bounds__(R * 32) void SwaContiguous(StagedSwaBatch<N> batch, const float *sink,
                                                        int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int entry = 0, firstTile = 0;
    if constexpr (N > 1) {
        while (blockIdx.x >= batch.entries[entry].endTile) firstTile = batch.entries[entry++].endTile;
    }
    const auto &item = batch.entries[entry];
    const auto *q = (const BF *)item.query, *k = (const BF *)item.key, *v = (const BF *)item.value;
    auto *out = (BF *)item.output;
    const int rows = item.rows, keys = item.keys, stride = item.stride, past = item.past;
    using namespace naive_attention_bulk;
    extern __shared__ __align__(16) char buffer[];
    auto &s = *reinterpret_cast<ContigWindow<R> *>(buffer);
    const int row = (blockIdx.x - firstTile) * R, h = blockIdx.y * 8, kh = h / (heads / kvHeads), r = threadIdx.x / 32,
              l = threadIdx.x % 32;
    const int first = past + row - 127;
    LoadContiguousWindow<R, 192, 200>(s.tile.k, k, first, keys, stride, kh);
    const int qrow = min(row + r, rows - 1);
    const BF *src = q + ((size_t)qrow * heads + h + l / 4) * 192 + 2 * (l % 4);
    uint32_t qr[12][2];
#pragma unroll
    for (int d = 0; d < 12; ++d) {
        qr[d][0] = *(const uint32_t *)(src + d * 16);
        qr[d][1] = *(const uint32_t *)(src + d * 16 + 8);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
    BF logits[16][2];
    if (row + r < rows) {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float dots[4] = {};
#pragma unroll
            for (int d = 0; d < 12; ++d) {
                uint32_t a[4];
                ld4(a, &s.tile.k[r + kb * 16 + ar][d * 16 + ac]);
                mma(dots, a, qr[d]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = kb * 2 + i / 2;
                BF score = __float2bfloat16(naive_dsa_decode::Round(naive_dsa_decode::Round(dots[i]) * rsqrtf(192.f)));
                logits[j][i % 2] = score;
            }
        }
    }
    __syncthreads();
    LoadContiguousWindow<R, 128, 136>(s.tile.v, v, first, keys, kvHeads * 128, kh);
    if (row + r < rows) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int head = (l % 4) * 2 + half;
            float mx = sink ? sink[h + head] : -INFINITY;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                mx = fmaxf(mx, (float)logits[j][half]);
#pragma unroll
            for (int d = 16; d >= 4; d /= 2)
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, d));
            float ex[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) ex[j] = expf((float)logits[j][half] - mx);
            float p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float left = ex[j];
                if (j == 0 && sink && l / 4 == 0) left += expf(sink[h + head] - mx);
                p[j] = left + ex[j + 8];
            }
            // Spell out the 8-4-2-1 tree. Indexing its live registers with a
            // variable stride makes nvcc put the normalization array in local memory.
            float den = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
#pragma unroll
            for (int d = 16; d >= 4; d /= 2)
                den += __shfl_down_sync(~0u, den, d);
            den = __shfl_sync(~0u, den, l % 4);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                s.prob[r][head][j * 8 + l / 4] = __float2bfloat16(den > 0 ? ex[j] / den : 0.f);
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (row + r < rows) {
        float acc[8][4] = {};
#pragma unroll
        for (int j = 0; j < 128; j += 16) {
            uint32_t b[2];
            ld2(b, &s.prob[r][l & 7][j + ((l >> 3) & 1) * 8]);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t a[4];
                ldt4(a, &s.tile.v[r + j + (l & 7) + (l >> 4) * 8][w * 16 + ((l >> 3) & 1) * 8]);
                mma(acc[w], a, b);
            }
        }
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        // Transpose the MMA accumulator fragments in the now-dead probability
        // tile. Each lane can then write eight adjacent BF16 output channels.
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t pairs[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                auto pair = __floats2bfloat162_rn(acc[w][2 * i], acc[w][2 * i + 1]);
                memcpy(&pairs[i], &pair, sizeof(pair));
            }
            const unsigned addr = __cvta_generic_to_shared(&s.prob[r][l & 7][w * 16 + ((l >> 3) & 1) * 8]);
            asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                :: "r"(addr), "r"(pairs[0]), "r"(pairs[1]) : "memory");
        }
        __syncwarp();
#pragma unroll
        for (int slot = l; slot < 8 * 16; slot += 32) {
            auto *dst = out + ((size_t)(row + r) * heads + h + slot / 16) * 128 + (slot % 16) * 8;
            *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(&s.prob[r][slot / 16][(slot % 16) * 8]);
        }
#else
#pragma unroll
        for (int w = 0; w < 8; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                out[((size_t)(row + r) * heads + h + (l % 4) * 2 + i % 2) * 128 + w * 16 + l / 4 + (i / 2) * 8] =
                    __float2bfloat16(acc[w][i]);
        }
#endif
    }
#endif
}
// Verification keeps committed keys in the ring and candidates after slot128.
// A group contains up to four adjacent queries from the same request; grouping
// never changes the trained draft block or the number of proposed tokens.
struct SwaVerifyGroup { FastllmNaiveDSARow row; int first, count; };
constexpr int SwaVerifyLimit = ((CUDART_VERSION >= 12010 ? 32764 : 4096) - 128) / sizeof(SwaVerifyGroup);
struct SwaVerifyBatch { SwaVerifyGroup groups[SwaVerifyLimit]; };
static_assert(sizeof(SwaVerifyBatch) + 128 <= (CUDART_VERSION >= 12010 ? 32764 : 4096));
__device__ __forceinline__ int SwaVerifyPhysicalRow(int logical, int prefix) {
    return logical >= prefix ? 128 + logical - prefix : logical & 127;
}
struct SwaRingKV {
    const BF *base;
    bool fp8;
    int prefix;
    size_t offset = 0;
    __device__ int PhysicalRow(int logical) const {
        return SwaVerifyPhysicalRow(logical, prefix);
    }
};
// Each pair of warps handles one query. The queries share the BF16 KV
// tiles. Packed FP8 values are staged while the warps compute QK.
__device__ __forceinline__ int SwaKeySwizzle(int row, int col) {
    return col ^ ((row & 7) << 3);
}
template<int Queries> struct SwaFP8VerifyStorage {
    union {
        BF key[128 + Queries - 1][192];
        BF value[128 + Queries - 1][136];
    };
    union {
        __align__(16) unsigned char packedValue[128 + Queries - 1][128];
        BF output[Queries][8][136];
    };
    BF prob[Queries][8][136];
};
static_assert(sizeof(SwaFP8VerifyStorage<4>) <= 76800, "SwaFP8VerifyStorage<4> must fit 3 CTAs/SM on SM100/SM103");

// Compact 8-query FP8 verify storage: unions history K with history V + packed V
// so 3 CTAs/SM fit in 232 KiB SMEM on SM100/SM103 (444 CTAs/wave on 148 SMs).
struct SwaFP8VerifyCompactStorage {
    union {
        BF key[128 + 8 - 1][192];
        struct {
            BF value[128 + 8 - 1][136];
            __align__(16) unsigned char packedValue[128 + 8 - 1][128];
        } v;
    };
    BF prob[8][8][136];
};
static_assert(sizeof(SwaFP8VerifyCompactStorage) + 1024 <= 77482,
              "SwaFP8VerifyCompactStorage must fit 3 CTAs/SM on SM100/SM103");

template<bool Pack, int Queries>
__device__ __forceinline__ void SwaVerifyFP8(const BF *q, const FastllmNaiveDSARow &row,
        int startRow, int count, const int (&lengths)[Queries], const int (&offsets)[Queries], int first, int end,
        int prefix, const float *sink, BF *out, int heads, int kvHeads, int blockHead, FastllmMxfp8Activation packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    using namespace naive_attention_bulk;
    extern __shared__ __align__(16) char buffer[];
    auto &s = *reinterpret_cast<SwaFP8VerifyStorage<Queries> *>(buffer);
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int query = warp / 2, half = warp % 2;
    const int head = blockHead * 8, kvHead = head / (heads / kvHeads);
    const int used = end - first;
    // An MMA reads a full 16-row tile. At the window limit it can start
    // up to Queries - 1 positions later for subsequent queries in the group.
    const int loadRows = used > 112 ? (128 + Queries - 1) : ((used + 15) & ~15);
    for (int i = t; i < loadRows * 8; i += Queries * 64) {
        const int pos = first + i / 8;
        const int physical = SwaVerifyPhysicalRow(pos, prefix);
        const auto *src = reinterpret_cast<const unsigned char *>(row.value) +
            (size_t(pos < end ? physical : 0) * kvHeads + kvHead) * 128;
        const int col = (i % 8) * 16;
        naive_dsa_decode::Copy<true>(&s.packedValue[i / 8][col], src + col, pos < end);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = t; i < loadRows * 12; i += Queries * 64) {
        const int rowIdx = i / 12, pos = first + rowIdx, col = (i % 12) * 16;
        const int physical = SwaVerifyPhysicalRow(pos, prefix);
        const auto *src = reinterpret_cast<const unsigned char *>(row.key) +
            size_t(pos < end ? physical : 0) * row.keyStride + kvHead * 192 + col;
        naive_dsa_decode::Copy<true>(&s.key[rowIdx][SwaKeySwizzle(rowIdx, col)], src, pos < end);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const BF *srcQ = q + (size_t(startRow + min(query, count - 1)) * heads + head + lane / 4) * 192 +
        2 * (lane % 4);
    uint32_t queryFragment[12][2];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        queryFragment[k][0] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16);
        queryFragment[k][1] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16 + 8);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    for (int i = t; i < loadRows * 12; i += Queries * 64) {
        const int rowIdx = i / 12, col = (i % 12) * 16;
        auto *dst0 = reinterpret_cast<uint4 *>(&s.key[rowIdx][SwaKeySwizzle(rowIdx, col)]);
        auto *dst1 = reinterpret_cast<uint4 *>(&s.key[rowIdx][SwaKeySwizzle(rowIdx, col + 8)]);
        const uint4 raw = *dst0;
        *dst0 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                           FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
        *dst1 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.z), FastllmNaiveKVRow::ConvertPair(raw.z >> 16),
                           FastllmNaiveKVRow::ConvertPair(raw.w), FastllmNaiveKVRow::ConvertPair(raw.w >> 16));
    }
    __syncthreads();
    int myLen = 0, myOff = 0;
#pragma unroll
    for (int r = 0; r < Queries; ++r) {
        if (r == query) { myLen = lengths[r]; myOff = offsets[r]; }
    }
    const int mmaRow = (lane & 7) + ((lane >> 3) & 1) * 8, mmaCol = (lane >> 4) * 8;
    if (query < count) {
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int key = (half * 4 + tile) * 16;
            if (key >= myLen) break;
            float dot[4]{};
#pragma unroll
            for (int k = 0; k < 12; ++k) {
                uint32_t a[4];
                const int kr = myOff + key + mmaRow;
                ld4(a, &s.key[kr][SwaKeySwizzle(kr, k * 16 + mmaCol)]);
                mma(dot, a, queryFragment[k]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = key + lane / 4 + (i / 2) * 8;
                dot[i] = slot < myLen ? naive_dsa_decode::Round(dot[i]) * rsqrtf(192.f) : -INFINITY;
            }
            SwaStoreFragment(&s.prob[query][0][0], 136, key / 16, lane, dot);
        }
    }
    __syncthreads();
    for (int i = t; i < loadRows * 16; i += Queries * 64) {
        const int col = (i % 16) * 8;
        *reinterpret_cast<uint4 *>(&s.value[i / 16][col]) =
            FastllmNaiveKVRow(&s.packedValue[i / 16][col], true).Load8();
    }
    if constexpr (Queries == 4) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < count) NormalizeSwaWindow(&s.prob[r][warp][0], sink, head + warp, lengths[r], lane);
        }
    } else {
        const int halfGroup = warp / 8;
#pragma unroll
        for (int k = 0; k < Queries / 2; ++k) {
            const int r = k * 2 + halfGroup;
            const int rLen = halfGroup == 0 ? lengths[k * 2] : lengths[k * 2 + 1];
            if (r < count) NormalizeSwaWindow(&s.prob[r][warp % 8][0], sink, head + warp % 8, rLen, lane);
        }
    }
    __syncthreads();
    if (query >= count) return;
    float acc[4][4]{};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        if (k >= myLen) break;
        uint32_t b[2];
        ld2(b, &s.prob[query][lane & 7][k + ((lane >> 3) & 1) * 8]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a[4];
            ldt4(a, &s.value[myOff + k + (lane & 7) + (lane >> 4) * 8]
                             [(half * 4 + j) * 16 + ((lane >> 3) & 1) * 8]);
            mma(acc[j], a, b);
        }
    }
    // Reuse the packed V buffer after the CTA finishes unpacking. Each warp
    // transposes its own 64 output channels for contiguous global stores.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t pairs[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto pair = __floats2bfloat162_rn(acc[j][2 * i], acc[j][2 * i + 1]);
            memcpy(&pairs[i], &pair, sizeof(pair));
        }
        const unsigned addr = __cvta_generic_to_shared(
            &s.output[query][lane & 7][(half * 4 + j) * 16 + ((lane >> 3) & 1) * 8]);
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                     :: "r"(addr), "r"(pairs[0]), "r"(pairs[1]) : "memory");
    }
    __syncwarp();
    for (int i = lane; i < 64; i += 32) {
        const int col = half * 64 + (i % 8) * 8;
        BF *dst = out + (size_t(startRow + query) * heads + head + i / 8) * 128 + col;
        const uint4 values = *reinterpret_cast<const uint4 *>(&s.output[query][i / 8][col]);
        *reinterpret_cast<uint4 *>(dst) = values;
        if constexpr (Pack) fastllm_mxfp8::Store8(packed, startRow + query, (head + i / 8) * 128 + col, values);
    }
#endif
}

// The large descriptor argument and grid-constant ABI require SM70.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
template <int Queries, bool FP8, bool BlackwellFP8 = false, bool Pack = false>
__global__ __launch_bounds__(BlackwellFP8 ? Queries * 64 : 256, (BlackwellFP8 && Queries == 4) ? 3 : (BlackwellFP8 && Queries == 8) ? 2 : 1) void SwaVerifyQueries(const BF *q,
#if CUDART_VERSION >= 12010
        const __grid_constant__
#endif
        SwaVerifyBatch batch, const float *sink, BF *out, int heads, int kvHeads, FastllmMxfp8Activation packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(!BlackwellFP8 || (FP8 && (Queries == 4 || Queries == 8)));
    const auto &group = batch.groups[blockIdx.x];
    auto row = FastllmNaiveResolveDSARow(group.row);
    int prefix = -1, end = 0, lengths[Queries]{}, offsets[Queries]{};
    bool compatible = group.count > 1 && row.key && row.value;
#pragma unroll
    for (int r = 0; r < Queries; ++r) if (r < group.count) {
        const int length = row.liveKeys ? row.liveKeys[r] : row.length + r;
        lengths[r] = min(max(length, 0), 128);
        if (length > 0) {
            end = max(end, length);
            const int past = length - row.verifyOffset - r - 1;
            compatible = compatible && past >= 0 && (prefix < 0 || past == prefix);
            prefix = past;
        }
    }
    if constexpr (BlackwellFP8 || Pack) {
        if (end == 0) {
            for (int i = threadIdx.x; i < group.count * 128; i += blockDim.x) {
                BF *dst = out + (size_t(group.first + i / 128) * heads + blockIdx.y * 8) * 128;
                const auto zero = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(dst)[i % 128] = zero;
                if constexpr (Pack) fastllm_mxfp8::StoreZero8(packed, group.first + i / 128,
                    blockIdx.y * 1024 + (i % 128) * 8);
            }
            return;
        }
    }
    // Inactive/padded or independently changed dynamic lengths need not form
    // one window. Reuse the unchanged single-query implementation in that case.
    if constexpr (BlackwellFP8) {
        const bool fast = compatible && prefix >= 0;
        const int passes = fast ? 1 : group.count;
        for (int pass = 0; pass < passes; ++pass) {
            auto activeRow = row;
            int activeFirst = group.first, activeCount = group.count;
            int activePrefix = prefix, activeEnd = end, activeFirstKey = 0;
            int activeLengths[Queries]{}, activeOffsets[Queries]{};
            if (fast) {
                activeFirstKey = max(0, prefix + row.verifyOffset + 1 - 128);
#pragma unroll
                for (int r = 0; r < Queries; ++r) {
                    activeLengths[r] = lengths[r];
                    activeOffsets[r] = max(0, prefix + row.verifyOffset + r + 1 - 128) - activeFirstKey;
                }
            } else {
                if (activeRow.liveKeys) activeRow.liveKeys += pass;
                activeRow.length += pass; activeRow.verifyOffset += pass;
                const int len = max(0, activeRow.liveKeys ? *activeRow.liveKeys : activeRow.length);
                const int keys = min(len, 128);
                activeFirst = group.first + pass;
                activeCount = 1;
                activeLengths[0] = keys;
                activeOffsets[0] = 0;
                activeFirstKey = len - keys;
                activeEnd = len;
                activePrefix = len - activeRow.verifyOffset - 1;
            }
            SwaVerifyFP8<Pack, Queries>(q, activeRow, activeFirst, activeCount, activeLengths, activeOffsets,
                activeFirstKey, activeEnd, activePrefix, sink, out, heads, kvHeads, blockIdx.y, packed);
            if (passes > 1) __syncthreads();
        }
        return;
    } else {
    if (!compatible || prefix < 0) {
#pragma unroll
        for (int r = 0; r < Queries; ++r) if (r < group.count) {
            auto single = row;
            if (single.liveKeys) single.liveKeys += r;
            single.length += r; single.verifyOffset += r;
            naive_attention_bulk::DecodeRow<128, true, FP8>(q, single, sink, out,
                heads, kvHeads, group.first + r, blockIdx.y);
            __syncthreads();
            if constexpr (Pack) {
                // Singletons and rebound pages can select this path on any replay.
                if (threadIdx.x < 128) {
                    const int col = blockIdx.y * 1024 + threadIdx.x * 8;
                    const auto *v = out + size_t(group.first + r) * heads * 128 + col;
                    fastllm_mxfp8::Store8(packed, group.first + r, col, *reinterpret_cast<const uint4 *>(v));
                }
            }
        }
        return;
    }
    const int first = max(0, prefix + row.verifyOffset + 1 - 128);
#pragma unroll
    for (int r = 0; r < Queries; ++r)
        offsets[r] = max(0, prefix + row.verifyOffset + r + 1 - 128) - first;
        extern __shared__ __align__(16) char memory[];
        auto &s = *(SwaQueryStorage<Queries> *)memory;
        const int head = blockIdx.y * 8, kh = head / (heads / kvHeads);
        const int t = threadIdx.x, w = t / 32, l = t % 32;
        for (int i = t; i < Queries * 8 * 24; i += 256) {
            const int r = i / (8 * 24), h = i / 24 % 8, d = i % 24 * 8;
            *(uint4 *)&s.q[r][h][d] = r < group.count
                ? *(const uint4 *)(q + ((size_t)(group.first + r) * heads + head + h) * 192 + d)
                : make_uint4(0, 0, 0, 0);
        }
        SwaRingKV key{(const BF *)row.key, FP8, prefix}, value{(const BF *)row.value, FP8, prefix};
        LoadSwaUnion<192, 200, 128 + Queries - 1>(s.tile.k, s.selected, key, first, end, row.keyStride, kh);
        SwaQueryScores(s, offsets, lengths, group.count, sink, head, w, l);
        LoadSwaUnion<128, 136, 128 + Queries - 1>(s.tile.v, s.selected, value, first, end, kvHeads * 128, kh);
        SwaQueryValues<Pack>(s, offsets, out, group.first, group.count, heads, head, w, l, lengths, packed);
    }
#endif
}

// Compact FP8-KV SWA kernels for small/medium batches (rows <= 32) on SM90:
// Stage packed FP8 K/V asynchronously into shared memory (~48-50 KB -> 4 CTAs/SM),
// overlap V loads with QK MMA, convert FP8->BF16 directly into MMA registers via
// naive_fp8_cache::KeyRegisters / ValueRegisters (zero SMEM unpack pass), and match
// SwaVerifyFP8 bit-for-bit.
template <int Queries> struct SwaCompactFP8Storage {
    __align__(16) uint8_t k[128 + Queries - 1][208];
    __align__(16) uint8_t v[128 + Queries - 1][144];
    BF prob[Queries][8][136];
};

__device__ __forceinline__ void SwaCompactFP8SingleRow(
        const BF *q, const FastllmNaiveDSARow &row, int rowIdx,
        const float *sink, BF *out, int heads, int kvHeads, int blockHead,
        SwaCompactFP8Storage<1> &s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    using namespace naive_attention_bulk;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int head = blockHead * 8, kvHead = head / (heads / kvHeads);
    const int length = row.liveKeys ? *row.liveKeys : row.length;
    const int n = min(max(length, 0), 128);
    if (n <= 0 || !row.key || !row.value) {
        for (int i = t; i < 128; i += 256) {
            *reinterpret_cast<uint4 *>(out + ((size_t)rowIdx * heads + head) * 128 + i * 8) = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    const int first = max(0, length - 128);
    const int prefix = length - row.verifyOffset - 1;
    const bool hasVerify = row.verifyOffset >= 0;
    const int loadRows = (n + 15) & ~15;
    for (int i = t; i < loadRows * 12; i += 256) {
        const int r = i / 12, col = (i % 12) * 16;
        const int pos = first + r;
        const bool valid = r < n;
        const int phys = hasVerify && pos >= prefix ? (128 + pos - prefix) : (pos & 127);
        const auto *src = reinterpret_cast<const uint8_t *>(row.key) +
            size_t(valid ? phys : 0) * row.keyStride + kvHead * 192 + col;
        naive_dsa_decode::Copy<true>(&s.k[r][col], src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = t; i < loadRows * 8; i += 256) {
        const int r = i / 8, col = (i % 8) * 16;
        const int pos = first + r;
        const bool valid = r < n;
        const int phys = hasVerify && pos >= prefix ? (128 + pos - prefix) : (pos & 127);
        const auto *src = reinterpret_cast<const uint8_t *>(row.value) +
            (size_t(valid ? phys : 0) * kvHeads + kvHead) * 128 + col;
        naive_dsa_decode::Copy<true>(&s.v[r][col], src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    const BF *srcQ = q + (size_t(rowIdx) * heads + head + lane / 4) * 192 + 2 * (lane % 4);
    uint32_t qf[12][2];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        qf[k][0] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16);
        qf[k][1] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16 + 8);
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    if (warp * 16 < n) {
        float dot[4]{};
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            uint32_t a[4];
            naive_fp8_cache::KeyRegisters(a, s.k, warp * 16, k * 16, lane);
            mma(dot, a, qf[k]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = warp * 16 + lane / 4 + (i / 2) * 8;
            dot[i] = slot < n ? naive_dsa_decode::Round(dot[i]) * rsqrtf(192.f) : -INFINITY;
        }
        SwaStoreFragment(&s.prob[0][0][0], 136, warp, lane, dot);
    }
    __syncthreads();
    NormalizeSwaWindow(&s.prob[0][warp][0], sink, head + warp, n, lane);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float acc[4]{};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        if (k >= n) break;
        uint32_t b[2], a[4];
        ld2(b, &s.prob[0][lane & 7][k + ((lane >> 3) & 1) * 8]);
        naive_fp8_cache::ValueRegisters(a, s.v, k, warp * 16, lane);
        mma(acc, a, b);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = (lane % 4) * 2 + (i & 1);
        const int col = warp * 16 + (lane / 4) * 2 + (i / 2);
        s.prob[0][h][col] = __float2bfloat16_rn(acc[i]);
    }
    __syncwarp();
    if (lane < 16) {
        const int h = lane >> 1, col = warp * 16 + (lane & 1) * 8;
        *reinterpret_cast<uint4 *>(out + (size_t(rowIdx) * heads + head + h) * 128 + col) =
            *reinterpret_cast<const uint4 *>(&s.prob[0][h][col]);
    }
#endif
}

__global__ __launch_bounds__(256, 4) void SwaCompactFP8Single(
        const BF *q,
#if CUDART_VERSION >= 12010
        const __grid_constant__
#endif
        FastllmNaiveDSABatch batch, const float *sink, BF *out, int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    extern __shared__ __align__(16) char buffer[];
    auto &s = *reinterpret_cast<SwaCompactFP8Storage<1> *>(buffer);
    const auto row = FastllmNaiveResolveDSARow(batch.rows[blockIdx.x]);
    SwaCompactFP8SingleRow(q, row, blockIdx.x, sink, out, heads, kvHeads, blockIdx.y, s);
#endif
}

__global__ __launch_bounds__(256, 4) void SwaCompactFP8Pair(
        const BF *q,
#if CUDART_VERSION >= 12010
        const __grid_constant__
#endif
        SwaVerifyBatch batch, const float *sink, BF *out, int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    using namespace naive_attention_bulk;
    extern __shared__ __align__(16) char buffer[];
    const auto &group = batch.groups[blockIdx.x];
    const auto row = FastllmNaiveResolveDSARow(group.row);
    int prefix = -1, end = 0, lengths[2]{}, offsets[2]{};
    bool compatible = group.count == 2 && row.key && row.value && row.verifyOffset >= 0;
#pragma unroll
    for (int r = 0; r < 2; ++r) if (r < group.count) {
        const int length = row.liveKeys ? row.liveKeys[r] : row.length + r;
        lengths[r] = min(max(length, 0), 128);
        if (length > 0) {
            end = max(end, length);
            const int past = length - row.verifyOffset - r - 1;
            compatible = compatible && past >= 0 && (prefix < 0 || past == prefix);
            prefix = past;
        } else {
            compatible = false;
        }
    }
    if (end == 0) {
        for (int i = threadIdx.x; i < group.count * 128; i += 256) {
            BF *dst = out + (size_t(group.first + i / 128) * heads + blockIdx.y * 8) * 128;
            reinterpret_cast<uint4 *>(dst)[i % 128] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    if (!compatible || prefix < 0) {
        auto &s1 = *reinterpret_cast<SwaCompactFP8Storage<1> *>(buffer);
#pragma unroll
        for (int r = 0; r < 2; ++r) if (r < group.count) {
            auto single = row;
            if (single.liveKeys) single.liveKeys += r;
            single.length += r;
            single.verifyOffset += r;
            SwaCompactFP8SingleRow(q, single, group.first + r, sink, out, heads, kvHeads, blockIdx.y, s1);
            __syncthreads();
        }
        return;
    }
    auto &s = *reinterpret_cast<SwaCompactFP8Storage<2> *>(buffer);
    const int first = max(0, prefix + row.verifyOffset + 1 - 128);
    offsets[0] = 0;
    offsets[1] = max(0, prefix + row.verifyOffset + 2 - 128) - first;
    const int used = end - first;
    const int loadRows = used > 112 ? 129 : ((used + 15) & ~15);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int query = warp >> 2, part = warp & 3;
    const int head = blockIdx.y * 8, kvHead = head / (heads / kvHeads);
    for (int i = t; i < loadRows * 12; i += 256) {
        const int r = i / 12, col = (i % 12) * 16;
        const int pos = first + r;
        const bool valid = pos < end;
        const int phys = SwaVerifyPhysicalRow(pos, prefix);
        const auto *src = reinterpret_cast<const uint8_t *>(row.key) +
            size_t(valid ? phys : 0) * row.keyStride + kvHead * 192 + col;
        naive_dsa_decode::Copy<true>(&s.k[r][col], src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = t; i < loadRows * 8; i += 256) {
        const int r = i / 8, col = (i % 8) * 16;
        const int pos = first + r;
        const bool valid = pos < end;
        const int phys = SwaVerifyPhysicalRow(pos, prefix);
        const auto *src = reinterpret_cast<const uint8_t *>(row.value) +
            (size_t(valid ? phys : 0) * kvHeads + kvHead) * 128 + col;
        naive_dsa_decode::Copy<true>(&s.v[r][col], src, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const BF *srcQ = q + (size_t(group.first + query) * heads + head + lane / 4) * 192 + 2 * (lane % 4);
    uint32_t qf[12][2];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        qf[k][0] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16);
        qf[k][1] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16 + 8);
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    const int qLen = lengths[query];
    const int qOff = offsets[query];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int key = (part * 2 + tile) * 16;
        if (key >= qLen) break;
        float dot[4]{};
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            uint32_t a[4];
            naive_fp8_cache::KeyRegisters(a, s.k, qOff + key, k * 16, lane);
            mma(dot, a, qf[k]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = key + lane / 4 + (i / 2) * 8;
            dot[i] = slot < qLen ? naive_dsa_decode::Round(dot[i]) * rsqrtf(192.f) : -INFINITY;
        }
        SwaStoreFragment(&s.prob[query][0][0], 136, part * 2 + tile, lane, dot);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        NormalizeSwaWindow(&s.prob[r][warp][0], sink, head + warp, lengths[r], lane);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float acc[2][4]{};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        if (k >= qLen) break;
        uint32_t b[2];
        ld2(b, &s.prob[query][lane & 7][k + ((lane >> 3) & 1) * 8]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t a[4];
            naive_fp8_cache::ValueRegisters(a, s.v, qOff + k, (part * 2 + j) * 16, lane);
            mma(acc[j], a, b);
        }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(query + 1) : "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = (lane % 4) * 2 + (i & 1);
            const int col = (part * 2 + j) * 16 + (lane / 4) * 2 + (i / 2);
            s.prob[query][h][col] = __float2bfloat16_rn(qLen > 0 ? acc[j][i] : 0.f);
        }
    }
    __syncwarp();
    const int h = lane >> 2, col = part * 32 + (lane & 3) * 8;
    *reinterpret_cast<uint4 *>(out + (size_t(group.first + query) * heads + head + h) * 128 + col) =
        *reinterpret_cast<const uint4 *>(&s.prob[query][h][col]);
#endif
}
#endif
} // namespace naive_prefill_mma
