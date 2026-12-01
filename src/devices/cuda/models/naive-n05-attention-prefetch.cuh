#pragma once
// Batched single-query attention, QK=192/V=128. Eight GQA heads share each
// KV tile; the 16-head specialization gives each eight-warp group the same
// arithmetic while reusing a single KV load. This path requires SM80 and aligned
// caches and a GQA group divisible by eight. Unsupported shapes retain the
// existing attention kernels.
// No global score or partial-output workspace is required.
#include "naive-n05-attention-batch.cuh"
#include "naive-n05-dsa-decode.cuh"
#include "naive-n05-sm90-fp8-cache.cuh"
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace pipeline_bulk {
using BF = __nv_bfloat16;
using naive_attention_bulk::BatchLimit;
constexpr int MaxBatchLimit =
    ((CUDART_VERSION >= 12010 ? 32764 : 4096) - 128) / sizeof(FastllmNaiveDSARow);
// FP4 specialization for QK=192/V=128 with up to 2048 keys.
// Omit unused TMA fields and fixed layout fields to keep a serving batch in
// one CUDA parameter block. Retain the device binding table for graph replay.
struct FP4Row {
    const void *key = nullptr, *value = nullptr;
    const int *indices = nullptr, *liveKeys = nullptr;
    const void *const *cache = nullptr;
    const int *keyPages = nullptr, *valuePages = nullptr;
    int length = 0, capacity = 0, pageLen = 0;
    FP4Row() = default;
    __host__ FP4Row(const FastllmNaiveDSARow &r)
        : key(r.key), value(r.value), indices(r.indices), liveKeys(r.liveKeys),
          cache(r.cache), keyPages(r.keyPages), valuePages(r.valuePages),
          length(r.length), capacity(r.capacity), pageLen(r.pageLen) {}
    __device__ operator FastllmNaiveDSARow() const {
        FastllmNaiveDSARow r{};
        r.key = key; r.value = value; r.indices = indices; r.liveKeys = liveKeys;
        r.cache = cache; r.keyPages = keyPages; r.valuePages = valuePages;
        r.length = length; r.capacity = capacity; r.pageLen = pageLen;
        r.selectedCount = 2048; r.fp4 = true; // The FP4 kernel knows its physical head count and stride.
        return r;
    }
};
constexpr int FP4BatchLimit = CUDART_VERSION >= 12010
    ? 448 : (4096 - 128) / sizeof(FP4Row);
template<int Limit, class Row = FastllmNaiveDSARow> struct BatchT {
    Row rows[Limit];
};
static_assert(sizeof(BatchT<FP4BatchLimit, FP4Row>) + 128 <=
    (CUDART_VERSION >= 12010 ? 32764 : 4096));
using Batch = BatchT<BatchLimit>;
static_assert(sizeof(BatchT<MaxBatchLimit>) + 128 <=
    (CUDART_VERSION >= 12010 ? 32764 : 4096));
static_assert(sizeof(Batch) + 128 <= (CUDART_VERSION >= 12010 ? 32764 : 4096),
              "Attention arguments exceed CUDA parameter space");
__device__ inline int index(const FastllmNaiveDSARow &r, int i, int length, bool ring) {
    if (ring)
        return i < min(length, 128) ? ((max(0, length - 128) + i) & 127) : -1;
    int k = i < (r.indices ? r.selectedCount : length) ? (r.indices ? r.indices[i] : i) : -1;
    return k >= 0 && k < length ? k : -1;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ inline void ld4(uint32_t (&r)[4], const void *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ inline void ldt4(uint32_t (&r)[4], const void *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ inline void ld2(uint32_t (&r)[2], const void *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}
__device__ inline void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif
// A warp emulates the previous 256-lane softmax tree. Keep logits and
// normalized probabilities in BF16; MMA changes FP32 accumulation order.
template <int Max, bool FastMath>
__device__ inline void Normalize(BF *prob, const float *sink, int head, int n, int w, int l) {
    using naive_dsa_decode::WarpSum;
    constexpr int Parts = (Max + 255) / 256;
    float e[8][Parts];
    float mx = sink ? sink[head + w] : -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int i = 0; i < Parts; i++) {
            int slot = l + j * 32 + i * 256;
            e[j][i] = slot < n ? (float)prob[w * (Max + 8) + slot] : -INFINITY;
            mx = fmaxf(mx, e[j][i]);
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int i = 0; i < Parts; i++) {
            e[j][i] = l + j * 32 + i * 256 < n
                          ? (FastMath ? __expf(e[j][i] - mx) : expf(e[j][i] - mx))
                          : 0;
            sums[j] += e[j][i];
        }
    }
    if (l == 0 && sink)
        sums[0] += (FastMath ? __expf(sink[head + w] - mx) : expf(sink[head + w] - mx));
    float den = WarpSum(((sums[0] + sums[4]) + (sums[2] + sums[6])) +
                        ((sums[1] + sums[5]) + (sums[3] + sums[7])));
    den = __shfl_sync(0xffffffff, den, 0);
    const float inv = den > 0 ? __fdividef(1.f, den) : 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int i = 0; i < Parts; i++) {
            int slot = l + j * 32 + i * 256;
            if (slot < Max)
                prob[w * (Max + 8) + slot] =
                    __float2bfloat16(den > 0 ? (FastMath ? e[j][i] * inv : e[j][i] / den) : 0);
        }
    }
}
template<bool Packed, bool FP4> struct PackedStorage {};
template<bool FP4> struct PackedStorage<true, FP4> {
    __align__(16) unsigned char packed[128][FP4 ? 128 : 192];
};
template <int Max, bool Packed = false, int Heads = 8, bool FP4 = false>
struct Storage : PackedStorage<Packed, FP4> {
    BF qs[Heads][200];
    union {
        BF keys[128][200];
        BF values[128][136];
    } tile;
    BF prob[Heads][Max + 8];
    int selected[2][128];
};

// Reuse the packed byte buffer after every thread has expanded its current
// tile. The next global load then overlaps MMA on the separate BF16 tile.
// Two small index arrays keep current validity flags stable until QK stores.
template<bool Ring, bool Value, int Threads = 256, int FP4KVHeads = 0, class Shared>
__device__ __forceinline__ void Prefetch(const FastllmNaiveDSARow &r, Shared &s,
        int stage, int first, int len, int kh, int kvHeads, int t) {
    if (t < 128) {
        int k = index(r, first + t, len, Ring);
        if constexpr (!Ring)
            if (k >= 0) k = FastllmNaivePhysicalRow(r, k, Value);
        s.selected[stage][t] = k;
    }
    __syncthreads();
    if constexpr (FP4KVHeads > 1) {
        // The scales follow all heads' packed values. Gather one head into the shared tile.
        constexpr int Width = Value ? 128 : 192;
        constexpr int Payload = Width / 2, Scales = Width / 16;
        const auto *base = static_cast<const unsigned char *>(Value ? r.value : r.key);
        constexpr int Segments = Payload / 16 + Scales / 4;
        for (int i = t; i < 128 * Segments; i += Threads) {
            const int row = i / Segments, segment = i % Segments;
            const int k = s.selected[stage][row];
            const auto *physical = base + size_t(max(k, 0)) * FP4KVHeads * (Payload + Scales);
            if (segment < Payload / 16) {
                const int d = segment * 16;
                auto *dst = &s.packed[row][d];
                const auto *src = physical + kh * Payload + d;
                // Two K heads occupy 216 bytes. Odd physical rows start eight bytes
                // off the 16-byte boundary; V and four-head K rows stay aligned.
                if constexpr (FP4KVHeads == 2 && !Value) {
                    if (k >= 0 && (k & 1)) {
                        const unsigned address = (unsigned)__cvta_generic_to_shared(dst);
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                                     "cp.async.ca.shared.global [%0+8], [%1+8], 8;"
                                     :: "r"(address), "l"(src) : "memory");
                        continue;
                    }
                }
                naive_dsa_decode::Copy<true>(dst, src, k >= 0);
            } else {
                const int d = (segment - Payload / 16) * 4;
                const auto *src = physical + FP4KVHeads * Payload + kh * Scales + d;
                const unsigned dst = (unsigned)__cvta_generic_to_shared(&s.packed[row][Payload + d]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                             :: "r"(dst), "l"(src), "r"(k >= 0 ? 4 : 0) : "memory");
            }
        }
    } else if constexpr (FP4KVHeads == 1) {
        // Packed rows are 108/72 bytes, so their starts need not be aligned.
        // Copy aligned 16-byte segments, zero-filling the final partial segment.
        // The preceding bytes remain inside the pool and are never decoded.
        constexpr int Units = Value ? 5 : 8, RowBytes = Value ? 72 : 108;
        for (int i = t; i < 128 * Units; i += Threads) {
            const int row = i / Units, d = i % Units * 16;
            const int k = s.selected[stage][row];
            const size_t rowOffset = size_t(max(k, 0)) * RowBytes;
            const int offset = rowOffset & 15;
            const unsigned char *source = (const unsigned char *)(Value ? r.value : r.key) +
                rowOffset - offset + d;
            unsigned destination = (unsigned)__cvta_generic_to_shared(&s.packed[row][d]);
            const int validBytes = k >= 0 ? max(0, min(16, offset + RowBytes - d)) : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(destination), "l"(source), "r"(validBytes) : "memory");
        }
    } else {
        constexpr int Columns = Value ? 128 : 192;
        for (int i = t; i < 128 * (Columns / 16); i += Threads) {
            const int row = i / (Columns / 16), d = i % (Columns / 16) * 16;
            const int k = s.selected[stage][row];
            const unsigned char *source;
            if constexpr (Value)
                source = (const unsigned char *)r.value + ((size_t)max(k, 0) * kvHeads + kh) * 128 + d;
            else
                source = (const unsigned char *)r.key + (size_t)max(k, 0) * r.keyStride + kh * 192 + d;
            naive_dsa_decode::Copy<true>(&s.packed[row][d], source, k >= 0);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// K and V use the same block16 decoder with different row widths.
// The packed tile is complete before entry; its row offset is 4-byte aligned.
template<int Width, int Threads, bool MultiKV, int Stride, class Shared>
__device__ __forceinline__ void UnpackFP4Tile(Shared &s, BF (*tile)[Stride], const int *selected) {
    constexpr int Blocks = Width / 16, RowBytes = Blocks * 9;
    for (int i = threadIdx.x; i < 128 * Blocks; i += Threads) {
        const int row = i / Blocks, d = i % Blocks * 16;
        const int offset = MultiKV ? 0 : (size_t(max(selected[row], 0)) * RowBytes) & 15;
        FastllmNaiveKVRow source(s.packed[row] + offset, false,
            s.packed[row] + offset + Width / 2, d);
        uint4 parts[2];
        source.LoadFP4Pairs<8>((unsigned *)parts);
        *(uint4 *)&tile[row][d] = parts[0];
        *(uint4 *)&tile[row][d + 8] = parts[1];
    }
}

template <int Max, bool Ring, bool FP8, bool AsyncFP8 = true,
          bool PrefetchQK = true, bool PrefetchPV = true, bool HeadAdjacent = false,
          int DescriptorLimit = BatchLimit, bool Share16Heads = false, int FP4KVHeads = 0>
__global__ __launch_bounds__(Share16Heads ? 512 : 256) void Decode(const BF *q,
        BatchT<DescriptorLimit, typename std::conditional<(FP4KVHeads > 0), FP4Row, FastllmNaiveDSARow>::type> batch,
        const float *sink, BF *out, int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool FP4 = FP4KVHeads > 0;
    static_assert(!FP4 || (!FP8 && !Ring && AsyncFP8 && PrefetchQK && PrefetchPV),
                  "FP4 requires prefetched K/V tiles");
    using namespace naive_dsa_decode;
    extern __shared__ __align__(16) char buffer[];
    constexpr int GroupHeads = Share16Heads ? 16 : 8;
    constexpr int Threads = Share16Heads ? 512 : 256;
    auto &s = *(Storage<Max, (FP8 || FP4) && AsyncFP8, GroupHeads, FP4> *)buffer;
    const int row = HeadAdjacent ? blockIdx.y : blockIdx.x,
              group = HeadAdjacent ? blockIdx.x : blockIdx.y, head = group * GroupHeads, t = threadIdx.x, l = t % 32,
              w = (t / 32) % 8, g = Share16Heads ? t / 256 : 0, kh = head / (heads / kvHeads);
    auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    if (ZeroInactive(r, out + ((size_t)row * heads + head) * 128, GroupHeads * 128)) return;
    r.fp8 = FP8;
    int len = Ring ? (r.liveKeys ? *r.liveKeys : r.length) : Length(r);
    int n = Ring ? min(len, 128) : (r.indices ? r.selectedCount : len);
    for (int i = t; i < GroupHeads * 24; i += Threads) {
        int h = i / 24, d = i % 24 * 8;
        *(uint4 *)&s.qs[h][d] = *(const uint4 *)(q + ((size_t)row * heads + head + h) * 192 + d);
    }
    const int ar = (l & 7) + ((l >> 3) & 1) * 8, ac = (l >> 4) * 8;
    if constexpr ((FP8 || FP4) && AsyncFP8 && PrefetchQK)
        if (n > 0) Prefetch<Ring, false, Threads, FP4KVHeads>(r, s, 0, 0, len, kh, kvHeads, t);
    for (int first = 0; first < n; first += 128) {
        int *selected = s.selected[(first / 128) & 1];
        if constexpr (!((FP8 || FP4) && AsyncFP8 && PrefetchQK)) {
        if (t < 128) {
            int k = index(r, first + t, len, Ring);
            if constexpr (!Ring)
                if (k >= 0) k = FastllmNaivePhysicalRow(r, k);
            selected[t] = k;
        }
        __syncthreads();
        }
        if constexpr ((FP8 || FP4) && AsyncFP8) {
            if constexpr (!PrefetchQK) {
            // Stage packed bytes asynchronously; expand only this shared tile.
            for (int i = t; i < 128 * 12; i += Threads) {
                int k = selected[i / 12], d = i % 12 * 16;
                Copy<true>(&s.packed[i / 12][d],
                    (const unsigned char *)r.key + (size_t)max(k, 0) * r.keyStride + kh * 192 + d, k >= 0);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (FP4) {
                UnpackFP4Tile<192, Threads, (FP4KVHeads > 1)>(s, s.tile.keys, selected);
            } else {
                for (int i = t; i < 128 * 24; i += Threads) {
                    int row = i / 24, d = i % 24 * 8;
                    *(uint4 *)&s.tile.keys[row][d] = FastllmNaiveKVRow(&s.packed[row][d], true).Load8();
                }
            }
        } else {
            for (int i = t; i < 128 * 24; i += Threads) {
                int k = selected[i / 24], d = i % 24 * 8;
                Copy<true>(&s.tile.keys[i / 24][d],
                           FastllmNaiveKVRow(r.key, r.fp8) + (size_t)max(k, 0) * r.keyStride + kh * 192 + d, k >= 0);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;");
        }
        if constexpr ((FP8 || FP4) && AsyncFP8 && PrefetchQK) {
            if (first + 128 < n)
                Prefetch<Ring, false, Threads, FP4KVHeads>(r, s, ((first / 128) & 1) ^ 1,
                    first + 128, len, kh, kvHeads, t);
            else __syncthreads();
        } else __syncthreads();
        float acc[4] = {};
#pragma unroll
        for (int d = 0; d < 192; d += 16) {
            uint32_t a[4], b[2];
            ld4(a, &s.tile.keys[w * 16 + ar][d + ac]);
            ld2(b, &s.qs[g * 8 + (l & 7)][d + ((l >> 3) & 1) * 8]);
            mma(acc, a, b);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int h = g * 8 + (l % 4) * 2 + i % 2, k = w * 16 + l / 4 + (i / 2) * 8;
            if (first + k < Max)
                s.prob[h][first + k] = __float2bfloat16(
                    selected[k] >= 0 ? Round(Round(acc[i]) * rsqrtf(192.f)) : -INFINITY);
        }
        __syncthreads();
    }
    // One warp owns a head; reproduce the virtual 256-lane softmax tree.
    Normalize<Max, false>(&s.prob[g * 8][0], sink, head + g * 8, n, w, l);
    __syncthreads();
    float acc[4] = {};
    if constexpr ((FP8 || FP4) && AsyncFP8 && PrefetchPV)
        if (n > 0) Prefetch<Ring, true, Threads, FP4KVHeads>(r, s, 0, 0, len, kh, kvHeads, t);
    for (int first = 0; first < n; first += 128) {
        int *selected = s.selected[(first / 128) & 1];
        if constexpr (!((FP8 || FP4) && AsyncFP8 && PrefetchPV)) {
        if (t < 128) {
            int k = index(r, first + t, len, Ring);
            if constexpr (!Ring)
                if (k >= 0) k = FastllmNaivePhysicalRow(r, k, true);
            selected[t] = k;
        }
        __syncthreads();
        }
        if constexpr ((FP8 || FP4) && AsyncFP8) {
            if constexpr (!PrefetchPV) {
            // Stage packed bytes asynchronously; expand only this shared tile.
            for (int i = t; i < 128 * 8; i += Threads) {
                int k = selected[i / 8], d = i % 8 * 16;
                Copy<true>(&s.packed[i / 8][d],
                    (const unsigned char *)r.value + ((size_t)max(k, 0) * kvHeads + kh) * 128 + d, k >= 0);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if constexpr (FP4) {
                UnpackFP4Tile<128, Threads, (FP4KVHeads > 1)>(s, s.tile.values, selected);
            } else {
                for (int i = t; i < 128 * 16; i += Threads) {
                    int row = i / 16, d = i % 16 * 8;
                    *(uint4 *)&s.tile.values[row][d] = FastllmNaiveKVRow(&s.packed[row][d], true).Load8();
                }
            }
        } else {
            for (int i = t; i < 128 * 16; i += Threads) {
                int k = selected[i / 16], d = i % 16 * 8;
                Copy<true>(&s.tile.values[i / 16][d],
                           FastllmNaiveKVRow(r.value, r.fp8) + ((size_t)max(k, 0) * kvHeads + kh) * 128 + d, k >= 0);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;");
        }
        if constexpr ((FP8 || FP4) && AsyncFP8 && PrefetchPV) {
            if (first + 128 < n)
                Prefetch<Ring, true, Threads, FP4KVHeads>(r, s, ((first / 128) & 1) ^ 1,
                    first + 128, len, kh, kvHeads, t);
            else __syncthreads();
        } else __syncthreads();
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            uint32_t a[4], b[2];
            ldt4(a, &s.tile.values[k + (l & 7) + (l >> 4) * 8][w * 16 + ((l >> 3) & 1) * 8]);
            ld2(b, &s.prob[g * 8 + (l & 7)][first + k + ((l >> 3) & 1) * 8]);
            mma(acc, a, b);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        out[((size_t)row * heads + head + g * 8 + (l % 4) * 2 + i % 2) * 128 + w * 16 + l / 4 +
            (i / 2) * 8] = __float2bfloat16(acc[i]);

#endif
}

// Compact SM90 FP8 attention: direct register FP8->BF16 conversion via
// naive_fp8_cache eliminates the 50 KB BF16 KV staging tile and halves shared
// memory to ~104.5 KB (2 CTAs/SM on Hopper), while sharing V dequant across
// both 8-head groups and overlapping V[0] prefetch with softmax.
template <int Max, int Tile = 64, int Heads = 16>
struct CompactFP8Storage {
    __align__(16) BF qs[Heads][200];
    __align__(16) BF prob[Heads][Max + 8];
    union {
        __align__(16) uint8_t key[2][Tile][208];
        __align__(16) uint8_t value[2][Tile][144];
    } tile;
    int physIdx[Max];
};

template <int Max, int DescriptorLimit = MaxBatchLimit>
__global__ __launch_bounds__(256, 2) void DecodeCompactFP8(const BF *q,
        BatchT<DescriptorLimit, FastllmNaiveDSARow> batch,
        const float *sink, BF *out, int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace naive_dsa_decode;
    constexpr int Tile = 64, Heads = 16, Threads = 256;
    extern __shared__ __align__(16) char buffer[];
    auto &s = *reinterpret_cast<CompactFP8Storage<Max, Tile, Heads> *>(buffer);
    const int group = blockIdx.x, row = blockIdx.y;
    const int head = group * Heads, t = threadIdx.x, l = t & 31, w = t >> 5;
    const int kh = head / (heads / kvHeads);
    auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    if (ZeroInactive(r, out + ((size_t)row * heads + head) * 128, Heads * 128)) return;
    r.fp8 = true;
    const int len = Length(r);
    const int n = min(Max, r.indices ? r.selectedCount : len);
    for (int i = t; i < Heads * 24; i += Threads) {
        const int h = i / 24, d = (i % 24) * 8;
        *reinterpret_cast<uint4 *>(&s.qs[h][d]) =
            *reinterpret_cast<const uint4 *>(q + ((size_t)row * heads + head + h) * 192 + d);
    }
    for (int i = t; i < n; i += Threads) {
        const int k = index(r, i, len, false);
        s.physIdx[i] = k >= 0 ? FastllmNaivePhysicalRow(r, k, false) : -1;
    }
    __syncthreads();
    auto stageTile = [&](auto isVal, int bank, int first) {
        constexpr bool Value = decltype(isVal)::value;
        constexpr int Width = Value ? 128 : 192;
        constexpr int Vecs = Width / 16;
        for (int i = t; i < Tile * Vecs; i += Threads) {
            const int slot = i / Vecs, col = (i % Vecs) * 16;
            const int k = first + slot < n ? s.physIdx[first + slot] : -1;
            const uint8_t *src = Value
                ? static_cast<const uint8_t *>(r.value) + ((size_t)max(k, 0) * kvHeads + kh) * 128 + col
                : static_cast<const uint8_t *>(r.key) + (size_t)max(k, 0) * r.keyStride + kh * 192 + col;
            uint8_t *dst = Value ? &s.tile.value[bank][slot][col] : &s.tile.key[bank][slot][col];
            Copy<true>(dst, src, k >= 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (n > 0) stageTile(std::false_type{}, 0, 0);
    const int part = (w >> 2) * 8, base = (w & 3) * 16;
    uint32_t savedQ[12][2];
#pragma unroll
    for (int d = 0; d < 192; d += 16)
        ld2(savedQ[d / 16], &s.qs[part + (l & 7)][d + ((l >> 3) & 1) * 8]);
    for (int first = 0; first < n; first += Tile) {
        const int bank = (first / Tile) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + Tile < n) stageTile(std::false_type{}, bank ^ 1, first + Tile);
        float scores[4]{};
#pragma unroll
        for (int d = 0; d < 192; d += 16) {
            uint32_t a[4];
            naive_fp8_cache::KeyRegisters(a, s.tile.key[bank], base, d, l);
            mma(scores, a, savedQ[d / 16]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = first + base + (l >> 2) + (j >> 1) * 8;
            if (k < Max)
                s.prob[part + (l & 3) * 2 + (j & 1)][k] = __float2bfloat16(
                    k < n && s.physIdx[k] >= 0 ? Round(Round(scores[j]) * rsqrtf(192.f)) : -INFINITY);
        }
    }
    __syncthreads();
    if (n > 0 && r.valuePages != r.keyPages) {
        for (int i = t; i < n; i += Threads) {
            const int k = index(r, i, len, false);
            s.physIdx[i] = k >= 0 ? FastllmNaivePhysicalRow(r, k, true) : -1;
        }
        __syncthreads();
    }
    if (n > 0) stageTile(std::true_type{}, 0, 0);
    Normalize<Max, false>(&s.prob[0][0], sink, head, n, w, l);
    Normalize<Max, false>(&s.prob[8][0], sink, head + 8, n, w, l);
    float acc[2][4]{};
    for (int first = 0; first < n; first += Tile) {
        const int bank = (first / Tile) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + Tile < n) stageTile(std::true_type{}, bank ^ 1, first + Tile);
#pragma unroll
        for (int k = 0; k < Tile; k += 16) {
            uint32_t a[4], b0[2], b1[2];
            naive_fp8_cache::ValueRegisters(a, s.tile.value[bank], k, w * 16, l);
            ld2(b0, &s.prob[(l & 7)][first + k + ((l >> 3) & 1) * 8]);
            ld2(b1, &s.prob[8 + (l & 7)][first + k + ((l >> 3) & 1) * 8]);
            mma(acc[0], a, b0);
            mma(acc[1], a, b1);
        }
    }
    // Reuse s.qs to transpose ValueRegisters output into coalesced uint4 global stores.
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = g * 8 + (l & 3) * 2 + (j & 1);
            const int col = w * 16 + (l >> 2) * 2 + (j >> 1);
            s.qs[h][col] = __float2bfloat16(acc[g][j]);
        }
    }
    __syncthreads();
    for (int i = t; i < Heads * 16; i += Threads) {
        *reinterpret_cast<uint4 *>(out + ((size_t)row * heads + head + i / 16) * 128 + (i % 16) * 8) =
            *reinterpret_cast<const uint4 *>(&s.qs[i / 16][(i % 16) * 8]);
    }
#endif
}

// High-occupancy online-softmax SM90 FP8 DSA attention (Tile=64, 128 threads,
// ~31.2 KB SMEM -> 6 CTAs/SM). Eliminates the 66 KB global prob matrix, halves
// FP8->BF16 K dequantization (each of 4 warps owns 16 keys across all 16 heads),
// halves prob SMEM loads in PV, and overlaps V[t] with QK and K[t+1] with PV.
struct FlashFP8Storage {
    __align__(16) BF qs[16][200];
    __align__(16) uint8_t key[64][208];
    __align__(16) uint8_t val[64][144];
    __align__(16) BF prob[16][72];
    int phys[64];
    float reduce[16][4];
    float runningMax[16];
    float runningSum[16];
    float tileScale[16];
};

template <int DescriptorLimit = MaxBatchLimit>
__global__ __launch_bounds__(128, 6) void DecodeFlashFP8(const BF *q,
        BatchT<DescriptorLimit, FastllmNaiveDSARow> batch,
        const float *sink, BF *out, int heads, int kvHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using namespace naive_dsa_decode;
    constexpr int Tile = 64, Heads = 16, Threads = 128;
    extern __shared__ __align__(16) char buffer[];
    auto &s = *reinterpret_cast<FlashFP8Storage *>(buffer);
    const int group = blockIdx.x, row = blockIdx.y;
    const int head = group * Heads, t = threadIdx.x, l = t & 31, w = t >> 5;
    const int kh = head / (heads / kvHeads);
    auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    if (ZeroInactive(r, out + ((size_t)row * heads + head) * 128, Heads * 128)) return;
    r.fp8 = true;
    const int len = Length(r);
    const int n = r.indices ? r.selectedCount : len;
    for (int i = t; i < Heads * 24; i += Threads) {
        const int h = i / 24, d = (i % 24) * 8;
        *reinterpret_cast<uint4 *>(&s.qs[h][d]) =
            *reinterpret_cast<const uint4 *>(q + ((size_t)row * heads + head + h) * 192 + d);
    }
    if (t < Heads) {
        s.runningMax[t] = sink ? sink[head + t] : -INFINITY;
        s.runningSum[t] = sink ? 1.f : 0.f;
    }
    auto fillPhys = [&](int first, bool forValue) {
        if (t < Tile) {
            const int idx = first + t;
            const int k = idx < n ? index(r, idx, len, false) : -1;
            s.phys[t] = k >= 0 ? FastllmNaivePhysicalRow(r, k, forValue) : -1;
        }
    };
    auto stageK = [&]() {
        for (int i = t; i < Tile * 12; i += Threads) {
            const int slot = i / 12, col = (i % 12) * 16;
            const int k = s.phys[slot];
            const uint8_t *src = static_cast<const uint8_t *>(r.key) +
                (size_t)max(k, 0) * r.keyStride + kh * 192 + col;
            Copy<true>(&s.key[slot][col], src, k >= 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto stageV = [&]() {
        for (int i = t; i < Tile * 8; i += Threads) {
            const int slot = i / 8, col = (i % 8) * 16;
            const int k = s.phys[slot];
            const uint8_t *src = static_cast<const uint8_t *>(r.value) +
                ((size_t)max(k, 0) * kvHeads + kh) * 128 + col;
            Copy<true>(&s.val[slot][col], src, k >= 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (n > 0) fillPhys(0, false);
    __syncthreads();
    if (n > 0) stageK();

    float acc[2][2][4]{};
    const int base = w * 16;
    const int k0 = base + (l >> 2), k1 = k0 + 8;
    const int h0 = (l & 3) * 2, h1 = h0 + 1;
    const float invSqrt = rsqrtf(192.f);
    for (int first = 0; first < n; first += Tile) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (r.valuePages != r.keyPages) {
            fillPhys(first, true);
            __syncthreads();
        }
        stageV();
        float sc0[4]{}, sc1[4]{};
#pragma unroll
        for (int d = 0; d < 192; d += 16) {
            uint32_t a[4], q0[2], q1[2];
            naive_fp8_cache::KeyRegisters(a, s.key, base, d, l);
            ld2(q0, &s.qs[l & 7][d + ((l >> 3) & 1) * 8]);
            ld2(q1, &s.qs[8 + (l & 7)][d + ((l >> 3) & 1) * 8]);
            mma(sc0, a, q0);
            mma(sc1, a, q1);
        }
        const bool v0 = (first + k0 < n) && (s.phys[k0] >= 0);
        const bool v1 = (first + k1 < n) && (s.phys[k1] >= 0);
        sc0[0] = v0 ? sc0[0] * invSqrt : -INFINITY;
        sc0[1] = v0 ? sc0[1] * invSqrt : -INFINITY;
        sc0[2] = v1 ? sc0[2] * invSqrt : -INFINITY;
        sc0[3] = v1 ? sc0[3] * invSqrt : -INFINITY;
        sc1[0] = v0 ? sc1[0] * invSqrt : -INFINITY;
        sc1[1] = v0 ? sc1[1] * invSqrt : -INFINITY;
        sc1[2] = v1 ? sc1[2] * invSqrt : -INFINITY;
        sc1[3] = v1 ? sc1[3] * invSqrt : -INFINITY;
        float m00 = fmaxf(sc0[0], sc0[2]), m01 = fmaxf(sc0[1], sc0[3]);
        float m10 = fmaxf(sc1[0], sc1[2]), m11 = fmaxf(sc1[1], sc1[3]);
#pragma unroll
        for (int d = 4; d <= 16; d <<= 1) {
            m00 = fmaxf(m00, __shfl_xor_sync(0xffffffffu, m00, d));
            m01 = fmaxf(m01, __shfl_xor_sync(0xffffffffu, m01, d));
            m10 = fmaxf(m10, __shfl_xor_sync(0xffffffffu, m10, d));
            m11 = fmaxf(m11, __shfl_xor_sync(0xffffffffu, m11, d));
        }
        if (l < 4) {
            s.reduce[h0][w] = m00;
            s.reduce[h1][w] = m01;
            s.reduce[8 + h0][w] = m10;
            s.reduce[8 + h1][w] = m11;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + Tile < n) fillPhys(first + Tile, false);
        if (t < Heads) {
            const float mt = fmaxf(fmaxf(s.reduce[t][0], s.reduce[t][1]),
                                   fmaxf(s.reduce[t][2], s.reduce[t][3]));
            const float mo = s.runningMax[t], mn = fmaxf(mo, mt);
            s.tileScale[t] = (mo > -INFINITY && mn > -INFINITY) ? __expf(mo - mn) : 0.f;
            s.runningMax[t] = mn;
        }
        __syncthreads();
        if (first + Tile < n) stageK();
        const float rm00 = s.runningMax[h0], rm01 = s.runningMax[h1];
        const float rm10 = s.runningMax[8 + h0], rm11 = s.runningMax[8 + h1];
        auto probExp = [](float x, float m) { return (x > -INFINITY && m > -INFINITY) ? __expf(x - m) : 0.f; };
        const float p00 = probExp(sc0[0], rm00), p01 = probExp(sc0[1], rm01);
        const float p02 = probExp(sc0[2], rm00), p03 = probExp(sc0[3], rm01);
        const float p10 = probExp(sc1[0], rm10), p11 = probExp(sc1[1], rm11);
        const float p12 = probExp(sc1[2], rm10), p13 = probExp(sc1[3], rm11);
        s.prob[h0][k0] = __float2bfloat16(p00);
        s.prob[h1][k0] = __float2bfloat16(p01);
        s.prob[h0][k1] = __float2bfloat16(p02);
        s.prob[h1][k1] = __float2bfloat16(p03);
        s.prob[8 + h0][k0] = __float2bfloat16(p10);
        s.prob[8 + h1][k0] = __float2bfloat16(p11);
        s.prob[8 + h0][k1] = __float2bfloat16(p12);
        s.prob[8 + h1][k1] = __float2bfloat16(p13);
        float s00 = p00 + p02, s01 = p01 + p03, s10 = p10 + p12, s11 = p11 + p13;
#pragma unroll
        for (int d = 4; d <= 16; d <<= 1) {
            s00 += __shfl_xor_sync(0xffffffffu, s00, d);
            s01 += __shfl_xor_sync(0xffffffffu, s01, d);
            s10 += __shfl_xor_sync(0xffffffffu, s10, d);
            s11 += __shfl_xor_sync(0xffffffffu, s11, d);
        }
        if (l < 4) {
            s.reduce[h0][w] = s00;
            s.reduce[h1][w] = s01;
            s.reduce[8 + h0][w] = s10;
            s.reduce[8 + h1][w] = s11;
        }
        const float ts00 = s.tileScale[h0], ts01 = s.tileScale[h1];
        const float ts10 = s.tileScale[8 + h0], ts11 = s.tileScale[8 + h1];
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            acc[0][dh][0] *= ts00; acc[0][dh][2] *= ts00;
            acc[0][dh][1] *= ts01; acc[0][dh][3] *= ts01;
            acc[1][dh][0] *= ts10; acc[1][dh][2] *= ts10;
            acc[1][dh][1] *= ts11; acc[1][dh][3] *= ts11;
        }
        __syncthreads();
        if (t < Heads) {
            s.runningSum[t] = s.runningSum[t] * s.tileScale[t] +
                ((s.reduce[t][0] + s.reduce[t][1]) + (s.reduce[t][2] + s.reduce[t][3]));
        }
#pragma unroll
        for (int k = 0; k < Tile; k += 16) {
            uint32_t a0[4], a1[4], b0[2], b1[2];
            ld2(b0, &s.prob[l & 7][k + ((l >> 3) & 1) * 8]);
            ld2(b1, &s.prob[8 + (l & 7)][k + ((l >> 3) & 1) * 8]);
            naive_fp8_cache::ValueRegisters(a0, s.val, k, w * 32, l);
            mma(acc[0][0], a0, b0);
            mma(acc[1][0], a0, b1);
            naive_fp8_cache::ValueRegisters(a1, s.val, k, w * 32 + 16, l);
            mma(acc[0][1], a1, b0);
            mma(acc[1][1], a1, b1);
        }
    }
    __syncthreads();
    const float inv00 = s.runningSum[h0] > 0.f ? __fdividef(1.f, s.runningSum[h0]) : 0.f;
    const float inv01 = s.runningSum[h1] > 0.f ? __fdividef(1.f, s.runningSum[h1]) : 0.f;
    const float inv10 = s.runningSum[8 + h0] > 0.f ? __fdividef(1.f, s.runningSum[8 + h0]) : 0.f;
    const float inv11 = s.runningSum[8 + h1] > 0.f ? __fdividef(1.f, s.runningSum[8 + h1]) : 0.f;
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        const int col0 = w * 32 + dh * 16 + (l >> 2) * 2;
        s.qs[h0][col0 + 0] = __float2bfloat16(acc[0][dh][0] * inv00);
        s.qs[h1][col0 + 0] = __float2bfloat16(acc[0][dh][1] * inv01);
        s.qs[h0][col0 + 1] = __float2bfloat16(acc[0][dh][2] * inv00);
        s.qs[h1][col0 + 1] = __float2bfloat16(acc[0][dh][3] * inv01);
        s.qs[8 + h0][col0 + 0] = __float2bfloat16(acc[1][dh][0] * inv10);
        s.qs[8 + h1][col0 + 0] = __float2bfloat16(acc[1][dh][1] * inv11);
        s.qs[8 + h0][col0 + 1] = __float2bfloat16(acc[1][dh][2] * inv10);
        s.qs[8 + h1][col0 + 1] = __float2bfloat16(acc[1][dh][3] * inv11);
    }
    __syncthreads();
    for (int i = t; i < Heads * 16; i += Threads) {
        *reinterpret_cast<uint4 *>(out + ((size_t)row * heads + head + i / 16) * 128 + (i % 16) * 8) =
            *reinterpret_cast<const uint4 *>(&s.qs[i / 16][(i % 16) * 8]);
    }
#endif
}
} // namespace pipeline_bulk
