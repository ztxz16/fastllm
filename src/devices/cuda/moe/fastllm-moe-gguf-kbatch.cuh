#pragma once

// Resident K/IQ experts. Group routes on the device, reuse each packed
// weight tile across tokens, and feed SwiGLU directly to the Q8_1 down path.
namespace kbatch_moe {

static __device__ __forceinline__ uint4 load_u4_b4(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 15u) == 0u) {
        return __ldg(reinterpret_cast<const uint4 *>(p));
    }
    if ((addr & 7u) == 0u) {
        const uint2 *a = reinterpret_cast<const uint2 *>(p);
        const uint2 v0 = __ldg(a);
        const uint2 v1 = __ldg(a + 1);
        return make_uint4(v0.x, v0.y, v1.x, v1.y);
    }
    const uint32_t *a = reinterpret_cast<const uint32_t *>(p);
    return make_uint4(__ldg(a), __ldg(a + 1), __ldg(a + 2), __ldg(a + 3));
}

static __device__ __forceinline__ uint4 load_u4_b2(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) {
        return make_uint4(__ldg(a), __ldg(a + 1), __ldg(a + 2), __ldg(a + 3));
    }
    const uint32_t w0 = __ldg(a);
    const uint32_t w1 = __ldg(a + 1);
    const uint32_t w2 = __ldg(a + 2);
    const uint32_t w3 = __ldg(a + 3);
    const uint32_t w4 = __ldg(a + 4);
    return make_uint4(
        __funnelshift_r(w0, w1, 16),
        __funnelshift_r(w1, w2, 16),
        __funnelshift_r(w2, w3, 16),
        __funnelshift_r(w3, w4, 16));
}

static __device__ __forceinline__ uint2 load_u2_b2(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) {
        return make_uint2(__ldg(a), __ldg(a + 1));
    }
    const uint32_t w0 = __ldg(a);
    const uint32_t w1 = __ldg(a + 1);
    const uint32_t w2 = __ldg(a + 2);
    return make_uint2(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16));
}

static __device__ __forceinline__ uint32_t load_u1_b2(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) return __ldg(a);
    return __funnelshift_r(__ldg(a), __ldg(a + 1), 16);
}

static __device__ __forceinline__ uint4 load_u4_b8(const uint8_t *p) {
    const uint2 *a = reinterpret_cast<const uint2 *>(p);
    const uint2 v0 = __ldg(a);
    const uint2 v1 = __ldg(a + 1);
    return make_uint4(v0.x, v0.y, v1.x, v1.y);
}

// Constexpr PRMT unpack of 4 packed IQ4 bytes -> 8 signed int8 kvalues_iq4nl entries (zero LUT loads).
static __device__ __forceinline__ int2 UnpackIQ4Const(int q4) {
    constexpr uint32_t t0 = 0xBFAD9881u; // -127, -104, -83, -65
    constexpr uint32_t t1 = 0xF6EADDCFu; //  -49,  -35, -22, -10
    constexpr uint32_t t2 = 0x26190D01u; //    1,   13,  25,  38
    constexpr uint32_t t3 = 0x71594535u; //   53,   69,  89, 113
    const uint32_t mask = (0x32103210u | ((uint32_t(q4) & 0x88888888u) >> 1));
    uint32_t v1 = __byte_perm(t0, t1, q4);
    uint32_t v2 = __byte_perm(t2, t3, q4);
    const uint32_t v3 = __byte_perm(v1, v2, mask);
    v1 = __byte_perm(t0, t1, uint32_t(q4) >> 16);
    v2 = __byte_perm(t2, t3, uint32_t(q4) >> 16);
    const uint32_t v4 = __byte_perm(v1, v2, mask >> 16);
    return make_int2(__byte_perm(v3, v4, 0x6420), __byte_perm(v3, v4, 0x7531));
}

// Decode one 32-element sub-block of an IQ superblock.
template<ggml_type Type>
struct IQBlock32 {
    int values[8];
    float scale;

    __device__ __forceinline__ IQBlock32(const void *weight, int blk, int sub, const uint32_t *sGrid) {
        using namespace gguf_cache_q8;
        static_assert(Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS || Type == GGML_TYPE_IQ4_XS);
        if constexpr (Type == GGML_TYPE_IQ3_S) {
            const auto &q = static_cast<const block_iq3_s *>(weight)[blk];
            const uint2 idx2 = load_u2_b2(q.qs + 8 * sub);
            const uint32_t signs = load_u1_b2(q.signs + 4 * sub);
            const uint32_t high = uint32_t(__ldg(&q.qh[sub]));
            const int lo = 1 + 2 * ((__ldg(&q.scales[sub >> 1]) >> (4 * (sub & 1))) & 15);
            scale = __half2float(__ldg(&q.d)) * float(lo);
            const uint32_t *g = sGrid ? sGrid : iq3s_grid;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t i0 = ((idx2.x >> (8 * j)) & 0xFFu) | ((high << (8 - j)) & 0x100u);
                const uint32_t m0 = SignMask4(signs >> (4 * j));
                values[j] = int((g[i0] ^ m0) + (m0 & 0x01010101u));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t i1 = ((idx2.y >> (8 * j)) & 0xFFu) | ((high << (4 - j)) & 0x100u);
                const uint32_t m1 = SignMask4(signs >> (4 * (j + 4)));
                values[j + 4] = int((g[i1] ^ m1) + (m1 & 0x01010101u));
            }
        } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
            const auto &q = static_cast<const block_iq3_xxs *>(weight)[blk];
            const uint2 idx2 = load_u2_b2(q.qs + 8 * sub);
            const uint32_t aux = load_u1_b2(q.qs + 64 + 4 * sub);
            scale = __half2float(__ldg(&q.d)) * (0.5f + float(aux >> 28)) * 0.5f;
            const uint32_t *g = sGrid ? sGrid : iq3xxs_grid;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7 = (aux >> (7 * l)) & 0x7Fu;
                const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);
                const uint32_t m0 = SignMask4(signs);
                const uint32_t m1 = SignMask4(signs >> 4);
                const uint32_t word = (l < 2) ? idx2.x : idx2.y;
                const int sh = (l & 1) * 16;
                values[2 * l + 0] = int((g[(word >> sh) & 0xFFu] ^ m0) + (m0 & 0x01010101u));
                values[2 * l + 1] = int((g[(word >> (sh + 8)) & 0xFFu] ^ m1) + (m1 & 0x01010101u));
            }
        } else if constexpr (Type == GGML_TYPE_IQ4_XS) {
            const auto &q = static_cast<const block_iq4_xs *>(weight)[blk];
            const int sc = (((__ldg(&q.scales_l[sub >> 1]) >> (4 * (sub & 1))) & 15) |
                            (((__ldg(&q.scales_h) >> (2 * sub)) & 3) << 4)) - 32;
            scale = __half2float(__ldg(&q.d)) * float(sc);
            const uint4 qv = load_u4_b8(q.qs + 16 * sub);
            const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 v = UnpackIQ4Const(int(w[j]));
                values[j] = v.x;
                values[j + 4] = v.y;
            }
        }
    }
};

// These formats already have a 32-element dot in the resident Q8 path.
// Keep its fractional scales and IQ1_M offsets, including for mixed pairs.
static constexpr bool IsLowIQ(int type) {
    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS ||
           type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ1_M;
}

// Decode a 32-value IQ2 sub-block once for all tokens routed to this expert.
// Keep the two half-block integer sums separate until scaling, as in DotS/XS.
template<ggml_type Type>
struct IQ2Lane {
    int part, values[8];
    float d, lo, hi;

    __device__ __forceinline__ IQ2Lane(const void *w, int b, int lane, const uint32_t *table) : part(lane) {
        using namespace gguf_cache_q8;
        const auto *grid = table ? reinterpret_cast<const uint64_t *>(table) :
            (Type == GGML_TYPE_IQ2_S ? iq2s_grid : Type == GGML_TYPE_IQ2_XS ? iq2xs_grid : iq2xxs_grid);
        uint32_t idx, aux, high, scales;
        if constexpr (Type == GGML_TYPE_IQ2_S) {
            const auto &q = static_cast<const block_iq2_s *>(w)[b];
            idx = get_int_b2(q.qs, lane);
            aux = get_int_b2(q.qs, lane + 8);
            high = q.qh[lane];
            scales = q.scales[lane];
            d = __half2float(q.d);
        } else if constexpr (Type == GGML_TYPE_IQ2_XS) {
            const auto &q = static_cast<const block_iq2_xs *>(w)[b];
            idx = get_int_b2(q.qs, 2 * lane);
            aux = get_int_b2(q.qs, 2 * lane + 1);
            scales = q.scales[lane];
            d = __half2float(q.d);
        } else {
            const auto &q = static_cast<const block_iq2_xxs *>(w)[b];
            idx = get_int_b2(q.qs, 2 * lane);
            aux = get_int_b2(q.qs, 2 * lane + 1);
            scales = aux >> 28;
            d = __half2float(q.d);
        }
        lo = (scales & 15) + 0.5f;
        hi = (scales >> 4) + 0.5f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned code, signs;
            if constexpr (Type == GGML_TYPE_IQ2_S) {
                code = ((idx >> (8*j)) & 255) | ((high << (8 - 2*j)) & 768);
                signs = aux >> (8*j);
            } else {
                if constexpr (Type == GGML_TYPE_IQ2_XS) {
                    const unsigned v = (j < 2 ? idx : aux) >> (16 * (j & 1));
                    code = v & 511;
                    signs = (v >> 9) & 127;
                } else {
                    code = (idx >> (8*j)) & 255;
                    signs = (aux >> (7*j)) & 127;
                }
                signs |= (__popc(signs) & 1) << 7;
            }
            const uint64_t pair = grid[code];
            const unsigned m0 = SignMask4(signs), m1 = SignMask4(signs >> 4);
            values[2*j] = (uint32_t(pair) ^ m0) + (m0 & 0x01010101u);
            values[2*j+1] = (uint32_t(pair >> 32) ^ m1) + (m1 & 0x01010101u);
        }
    }

    __device__ __forceinline__ float Dot(const block_q8_1 *x) const {
        using namespace gguf_cache_q8;
        const int *q = reinterpret_cast<const int *>(x[part].qs);
        int a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a = ggml_cuda_dp4a(values[i], __ldg(q + i), a);
            b = ggml_cuda_dp4a(values[i + 4], __ldg(q + i + 4), b);
        }
        const float scaled = (Type == GGML_TYPE_IQ2_XXS ? lo * (a + b) : lo * a + hi * b) * 0.25f;
        return (d * __low2float(x[part].ds)) * scaled;
    }
};

struct IQ1MLane {
    const void *weight;
    int block, part;
    const uint64_t *grid;

    __device__ __forceinline__ IQ1MLane(const void *w, int b, int lane, const uint32_t *table)
        : weight(w), block(b), part(lane),
          grid(table ? reinterpret_cast<const uint64_t *>(table) : iq1s_grid) {}

    __device__ __forceinline__ float Dot(const block_q8_1 *x) const {
        return gguf_cache_q8::DotIQ1M(weight, x, block, part, grid);
    }
};

// Eight lanes cooperate on each 256-element weight block.
template<ggml_type Type>
struct KBlockLane {
    int lo[4];
    int hi[4];
    float dLo, dHi;
    float mLo, mHi;
    int subLo, subHi, half16;

    __device__ __forceinline__ KBlockLane(const void *weight, int blk, int lane, const uint32_t *sGrid = nullptr) {
        using namespace gguf_cache_q8;
        if constexpr (Type == GGML_TYPE_Q4_K || Type == GGML_TYPE_Q5_K) {
            using Block = std::conditional_t<Type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
            const auto &q = static_cast<const Block *>(weight)[blk];
            // Both formats start with the same 16-byte header. Decode the
            // scales/minima for two adjacent sub-blocks in parallel.
            static_assert(offsetof(Block, scales) == 4);
            const uint4 header = load_u4_b4(reinterpret_cast<const uint8_t *>(&q));
            const float2 dm = __half22float2(__halves2half2(__ushort_as_half(header.x & 0xffffu),
                                                            __ushort_as_half(header.x >> 16)));
            half16 = lane & 1;
            subLo = lane & 6;
            subHi = subLo + 1;
            const int shift = (lane & 2) * 8;
            const uint32_t loS = header.y >> shift, loM = header.z >> shift, high = header.w >> shift;
            const uint32_t scales = lane < 4 ? loS & 0x3f3fu :
                (high & 0x0f0fu) | ((loS >> 2) & 0x3030u);
            const uint32_t mins = lane < 4 ? loM & 0x3f3fu :
                ((high >> 4) & 0x0f0fu) | ((loM >> 2) & 0x3030u);
            dLo = dm.x * float(scales & 63);
            dHi = dm.x * float(scales >> 8);
            mLo = half16 ? 0.0f : dm.y * float(mins & 63);
            mHi = half16 ? 0.0f : dm.y * float(mins >> 8);
            const uint4 qv = load_u4_b4(q.qs + lane * 16);
            const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
            uint4 hv{};
            if constexpr (Type == GGML_TYPE_Q5_K) hv = load_u4_b4(q.qh + half16 * 16);
            const uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo[j] = int((w[j] & 0x0F0F0F0Fu) | (((h[j] >> subLo) & 0x01010101u) << 4));
                hi[j] = int(((w[j] >> 4) & 0x0F0F0F0Fu) | (((h[j] >> subHi) & 0x01010101u) << 4));
            }
        } else if constexpr (Type == GGML_TYPE_Q6_K) {
            const auto &q = static_cast<const block_q6_K *>(weight)[blk];
            const int h128 = lane >> 2;
            const int loc = lane & 3;
            const int pair = loc >> 1;
            half16 = loc & 1;
            subLo = (h128 << 2) + pair;
            subHi = subLo + 2;
            const float d = __half2float(__ldg(&q.d));
            dLo = d * float(__ldg(&q.scales[2 * subLo + half16]));
            dHi = d * float(__ldg(&q.scales[2 * subHi + half16]));
            mLo = 0.0f;
            mHi = 0.0f;
            const uint4 qlv = load_u4_b2(q.ql + h128 * 64 + loc * 16);
            const uint4 qhv = load_u4_b2(q.qh + h128 * 32 + half16 * 16);
            const uint32_t wl[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
            const uint32_t wh[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
            const int qhShiftLo = pair * 2;
            const int qhShiftHi = (pair + 2) * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v0 = (wl[j] & 0x0F0F0F0Fu) | (((wh[j] >> qhShiftLo) & 0x03030303u) << 4);
                const uint32_t v1 = ((wl[j] >> 4) & 0x0F0F0F0Fu) | (((wh[j] >> qhShiftHi) & 0x03030303u) << 4);
                lo[j] = __vsubss4(int(v0), 0x20202020);
                hi[j] = __vsubss4(int(v1), 0x20202020);
            }
        } else {
            IQBlock32<Type> dec(weight, blk, lane, sGrid);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo[j] = dec.values[j];
                hi[j] = dec.values[j + 4];
            }
            dLo = dec.scale;
            dHi = 0.0f;
            mLo = 0.0f;
            mHi = 0.0f;
            subLo = lane;
            subHi = lane;
            half16 = 0;
        }
    }

    __device__ __forceinline__ float Dot(const block_q8_1 *xBase) const {
        using namespace gguf_cache_q8;
        if constexpr (Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS || Type == GGML_TYPE_IQ4_XS) {
            const block_q8_1 &x0 = xBase[subLo];
            const int *xq = reinterpret_cast<const int *>(x0.qs);
            int a = 0, b = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a = ggml_cuda_dp4a(lo[j], __ldg(xq + j), a);
                b = ggml_cuda_dp4a(hi[j], __ldg(xq + 4 + j), b);
            }
            return (dLo * __low2float(__ldg(&x0.ds))) * float(a + b);
        } else {
            const block_q8_1 &x0 = xBase[subLo];
            const block_q8_1 &x1 = xBase[subHi];
            const int *xq0 = reinterpret_cast<const int *>(x0.qs) + half16 * 4;
            const int *xq1 = reinterpret_cast<const int *>(x1.qs) + half16 * 4;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s0 = ggml_cuda_dp4a(lo[j], __ldg(xq0 + j), s0);
                s1 = ggml_cuda_dp4a(hi[j], __ldg(xq1 + j), s1);
            }
            if constexpr (Type == GGML_TYPE_Q6_K) {
                return (dLo * __low2float(__ldg(&x0.ds))) * float(s0)
                     + (dHi * __low2float(__ldg(&x1.ds))) * float(s1);
            } else {
                const float2 ds0 = __half22float2(__ldg(&x0.ds));
                const float2 ds1 = __half22float2(__ldg(&x1.ds));
                float r = (dLo * ds0.x) * float(s0) + (dHi * ds1.x) * float(s1);
                if (half16 == 0) r -= (mLo * ds0.y + mHi * ds1.y);
                return r;
            }
        }
    }
};

template<ggml_type Type>
using GroupedLane = std::conditional_t<Type == GGML_TYPE_IQ1_M, IQ1MLane,
                    std::conditional_t<IsLowIQ(Type), IQ2Lane<Type>, KBlockLane<Type>>>;

struct SharedDown {
    const half *hidden, *weight;
    float *output;
    const float *gate;
    int width;
};

// Resident weights have dense expert IDs. Build the entire CSR map in one
// CTA alongside the independent input quantization CTAs. The two consumers
// scatter by route ID, so reduction still runs in the original top-k order.
template<typename T, bool WithShared = false>
__global__ void KBatchPrepare(const T *input, block_q8_1 *qInput, ResidentView view,
                              float *partial, fastllm::moe_routes::Plan plan, int routes, int tileLog2, SharedDown shared = {}) {
    constexpr int Threads = fastllm::moe_routes::GroupThreads;
    const int i = threadIdx.x;
    if constexpr (WithShared) {
        const int first = gridDim.x - view.hidden / 16;
        if (blockIdx.x >= first) {
            Qwen4SharedDownTile<8, 1>(shared.hidden, shared.weight, shared.output, shared.gate, routes / 8, shared.width,
                                      view.hidden, blockIdx.x - first, i & 31, i >> 5);
            return;
        }
    }
    if (blockIdx.x) {
        const int tile = blockIdx.x - 1;
        const int width = (view.hidden + Threads - 1) / Threads;
        QuantizeQ8Tile(input, qInput, view.hidden, tile / width, tile % width * Threads + i);
        return;
    }

    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int offsets[Threads];
    offsets[i] = 0;
    const int id = i < routes && ExpertWeight<true>(view, i) ? view.indices[i] : -1;
    __syncthreads();
    // Only the destination route index determines the final sum order.
    const int rank = id >= 0 ? atomicAdd(offsets + id, 1) : 0;
    __syncthreads();
    // Assign one CTA per token tile instead of serializing all tiles of a
    // hot expert. Dispatch repeated experts before the cheaper singletons.
    // The scan packs three disjoint counters, each bounded by GroupThreads.
    constexpr int bits = 9, mask = (1 << bits) - 1;
    static_assert(Threads <= mask);
    const int count = offsets[i];
    const int repeated = count > 1 ? count : 0;
    const int tileSize = 1 << tileLog2;
    const int tiles = (repeated + tileSize - 1) >> tileLog2;
    int prefix, total;
    Scan(scan).ExclusiveSum(repeated | (tiles << bits) | ((count == 1) << (2 * bits)), prefix, total);
    const int groupedRows = total & mask, groupedTiles = (total >> bits) & mask;
    const int priorSingles = prefix >> (2 * bits);
    const int offset = count == 1 ? groupedRows + priorSingles : (prefix & mask);
    const int tile = count == 1 ? groupedTiles + priorSingles : ((prefix >> bits) & mask);
    offsets[i] = offset;
    for (int j = 0; j < count; j += tileSize) {
        plan.starts[tile + (j >> tileLog2)] = offset + j;
        plan.records[tile + (j >> tileLog2)] = reinterpret_cast<uintptr_t>(view.weights[2 * i]);
    }
    if (!i) {
        const int singles = total >> (2 * bits);
        *plan.groups = groupedTiles + singles;
        plan.starts[groupedTiles + singles] = groupedRows + singles;
    }
    __syncthreads();
    // Compact plans skip the key sort. Reuse its storage for the fused
    // down kernel, indexed by original route even when an expert is absent.
    if (!partial && i < routes) plan.keys[i] = reinterpret_cast<uintptr_t>(ExpertWeight<false>(view, i));
    if (id >= 0) {
        plan.entries[offsets[id] + rank] = i;
    } else if (partial && i < routes) {
        for (int c = 0; c < view.hidden; ++c) partial[size_t(i) * view.hidden + c] = 0.0f;
    }
}

template<typename T>
static void PrepareCompact(const T *input, block_q8_1 *qInput, ResidentView view, float *partial,
                           fastllm::moe_routes::Plan plan, int rows, int routes, int tileLog2, SharedDown branch) {
    constexpr int threads = fastllm::moe_routes::GroupThreads;
    const int blocks = 1 + rows * ((view.hidden + threads - 1) / threads);
    if constexpr (std::is_same_v<T, float>) {
        if (branch.output) {
            KBatchPrepare<T, true><<<blocks + view.hidden / 16, threads, 0, cudaStreamPerThread>>>(
                input, qInput, view, partial, plan, routes, tileLog2, branch);
            return;
        }
    }
    KBatchPrepare<T><<<blocks, threads, 0, cudaStreamPerThread>>>(input, qInput, view, partial, plan, routes, tileLog2);
}

template<typename View>
__global__ void BindKBatchGroups(View view, float *partial, uint64_t *keys, int *entries, int first) {
    const int r = first + blockIdx.x;
    const uint8_t *weight = ActiveRoute(view, r) ? ExpertWeight<true>(view, r) : nullptr;
    if (!threadIdx.x) {
        keys[r] = reinterpret_cast<uintptr_t>(weight);
        entries[r] = r;
    }
    if (!weight && partial && ActiveRoute(view, r)) {
        for (int col = threadIdx.x; col < view.hidden; col += blockDim.x)
            partial[size_t(OriginalRoute(view, r)) * view.hidden + col] = 0.0f;
    }
}

// Parallel Gate||Up (512 threads = 16 threads/row: lanes 0..7 do gate, lanes 8..15 do up).
// Uses direct L1/L2 __ldg on Q8_1 inputs (<=72 KB across all 32 tokens), KBlockLane
// coalesced loads, dedicated nTok==1 fast path, and zero stack frame (REG<=52, STK=0).
template<ggml_type Type, typename T, typename View, int Tile>
__global__ void KBatchGroupedGateQuant(
        const block_q8_1 *__restrict__ input,
        block_q8_1 *__restrict__ qGate,
        View view, int topk, fastllm::moe_routes::Plan plan,
        size_t rowBytes, int firstGroup) {
    const int group = firstGroup + blockIdx.y;
    if (group >= *plan.groups) return;

    constexpr int gridSize = gguf_cache_q8::Format<Type>::gridSize;
    __shared__ uint64_t table[gridSize ? gridSize : 1];
    gguf_cache_q8::StageGrid<Type>(table);
    const auto *gridPtr = gridSize ? reinterpret_cast<const uint32_t *>(table) : nullptr;

    __shared__ int sRoutes[Tile];
    __shared__ int sToks[Tile];
    __shared__ float actTile[Tile * 32];

    const int blocksPerRow = view.hidden >> 5;
    const int localRow = threadIdx.x >> 4;
    const int isUp = (threadIdx.x >> 3) & 1;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + localRow;
    const int start = plan.starts[group];
    const int end = plan.starts[group + 1];
    const uint8_t *record = reinterpret_cast<const uint8_t *>(plan.records[group]);
    const uint8_t *wPtr = record + size_t(row + isUp * view.inter) * rowBytes;
    const int kBlocks = view.hidden >> 8;
    const int interBlocks = view.inter >> 5;

    for (int first = start; first < end; first += Tile) {
        const int nTok = min(Tile, end - first);
        if (threadIdx.x < nTok) {
            const int r = plan.entries[first + threadIdx.x];
            sRoutes[threadIdx.x] = r;
            sToks[threadIdx.x] = OriginalRoute(view, r) / topk;
        }
        __syncthreads();

        if (nTok == 1) {
            float acc = 0.0f;
            const block_q8_1 *x0 = input + size_t(sToks[0]) * blocksPerRow;
            for (int b = 0; b < kBlocks; ++b) {
                GroupedLane<Type> dw(wPtr, b, lane, gridPtr);
                acc += dw.Dot(x0 + (b << 3));
            }
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, offset, 8);
            }
            const float partner = __shfl_xor_sync(0xffffffffu, acc, 8, 16);
            if (isUp == 0 && lane == 0 && row < view.inter) {
                const float gv = float(DequantizeCast<T>::cast(acc));
                const float uv = float(DequantizeCast<T>::cast(partner));
                actTile[localRow] = float(DequantizeCast<T>::cast(ExpertSwiglu(gv, uv, view)));
            }
        } else {
            float acc[Tile]{};
            for (int b = 0; b < kBlocks; ++b) {
                const int bOff = b << 3;
                GroupedLane<Type> dw(wPtr, b, lane, gridPtr);
#pragma unroll
                for (int j = 0; j < Tile; ++j) {
                    if (j < nTok) acc[j] += dw.Dot(input + size_t(sToks[j]) * blocksPerRow + bOff);
                }
            }
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
#pragma unroll
                for (int j = 0; j < Tile; ++j) {
                    if (j < nTok) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], offset, 8);
                }
            }
#pragma unroll
            for (int j = 0; j < Tile; ++j) {
                const float partner = __shfl_xor_sync(0xffffffffu, acc[j], 8, 16);
                if (j < nTok && isUp == 0 && lane == 0 && row < view.inter) {
                    const float gv = float(DequantizeCast<T>::cast(acc[j]));
                    const float uv = float(DequantizeCast<T>::cast(partner));
                    actTile[j * 32 + localRow] = float(DequantizeCast<T>::cast(ExpertSwiglu(gv, uv, view)));
                }
            }
        }
        __syncthreads();

        const int warpId = threadIdx.x >> 5;
        const int wLane = threadIdx.x & 31;
        if (warpId < nTok) {
            const float x = actTile[warpId * 32 + wLane];
            float amax = fabsf(x), sum = x;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                sum += __shfl_xor_sync(0xffffffffu, sum, mask);
            }
            const float sc = amax / 127.0f;
            auto &dst = qGate[size_t(sRoutes[warpId]) * interBlocks + blockIdx.x];
            dst.qs[wLane] = amax == 0.0f ? int8_t(0) : int8_t(roundf(x / sc));
            if (wLane == 0) dst.ds = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, sc)), fmaxf(-65504.0f, fminf(65504.0f, sum)));
        }
        if (first + Tile < end) __syncthreads();
    }
}

template<ggml_type Type, typename T, typename View, int Tile>
__global__ void KBatchGroupedDown(
        const block_q8_1 *__restrict__ qGate,
        float *__restrict__ partial,
        View view, fastllm::moe_routes::Plan plan,
        size_t rowBytes, int firstGroup) {
    const int group = firstGroup + blockIdx.y;
    if (group >= *plan.groups) return;

    // KBatchGroupedDown typically has small kBlocks (e.g. inter=512 -> kBlocks=2);
    // skipping the 512-entry IQ3_S smem table copy avoids SMEM/barrier overhead and keeps REG<=40 (6 blk/SM).
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_XXS) ? 256 : 1;
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
    }
    const uint32_t *gridPtr = (Type == GGML_TYPE_IQ3_XXS) ? sGrid : nullptr;

    __shared__ int sRoutes[Tile];
    const int blocksPerRow = view.inter >> 5;
    const int localRow = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + localRow;
    const int start = plan.starts[group];
    const int end = plan.starts[group + 1];
    const uint8_t *record = ExpertWeight<false>(view, plan.entries[start]);
    const uint8_t *downPtr = record + size_t(row) * rowBytes;
    const int kBlocks = view.inter >> 8;

    for (int first = start; first < end; first += Tile) {
        const int nTok = min(Tile, end - first);
        if (threadIdx.x < nTok) {
            sRoutes[threadIdx.x] = plan.entries[first + threadIdx.x];
        }
        __syncthreads();

        float acc[Tile]{};
        if (nTok == 1) {
            float a0 = 0.0f;
            const block_q8_1 *x0 = qGate + size_t(sRoutes[0]) * blocksPerRow;
            for (int b = 0; b < kBlocks; ++b) {
                GroupedLane<Type> dd(downPtr, b, lane, gridPtr);
                a0 += dd.Dot(x0 + (b << 3));
            }
            acc[0] = a0;
        } else {
            for (int b = 0; b < kBlocks; ++b) {
                const int bOff = b << 3;
                GroupedLane<Type> dd(downPtr, b, lane, gridPtr);
#pragma unroll
                for (int j = 0; j < Tile; ++j) {
                    if (j < nTok) acc[j] += dd.Dot(qGate + size_t(sRoutes[j]) * blocksPerRow + bOff);
                }
            }
        }

#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
#pragma unroll
            for (int j = 0; j < Tile; ++j) {
                if (j < nTok) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], offset, 8);
            }
        }

        if (lane == 0 && row < view.hidden) {
            for (int j = 0; j < nTok; ++j) {
                partial[size_t(OriginalRoute(view, sRoutes[j])) * view.hidden + row] =
                    float(DequantizeCast<T>::cast(acc[j]));
            }
        }
        if (first + Tile < end) __syncthreads();
    }
}

// One warp per expert and four output columns. Each lane group keeps
// the grouped down dot order; lane 0 of each group publishes the partial.
// Avoid a global partial matrix and preserve the exact top-8 sum order.
template<ggml_type Type, bool ExactWarp = false>
__global__ void KBatchDownTop8(const block_q8_1 *__restrict__ input, ResidentView view,
                               const float *scores, const float *shared, float *output, size_t rowBytes,
                               const uint64_t *down = nullptr) {
    const int route = threadIdx.x >> 5;
    const int lane = threadIdx.x & 7;
    const int col = (threadIdx.x & 31) >> 3;
    const int token = blockIdx.y;
    const int strip = blockIdx.x;
    // Random codebook reads from eight independent experts otherwise compete
    // with the weights and activations in L1. Stage once per block on Turing.
    const uint32_t *grid = nullptr;
#if __CUDA_ARCH__ == 750
    constexpr int gridSize = gguf_cache_q8::Format<Type>::gridSize;
    if constexpr (!ExactWarp && gridSize != 0) {
        __shared__ uint64_t table[gridSize];
        gguf_cache_q8::StageGrid<Type>(table);
        __syncthreads();
        grid = reinterpret_cast<const uint32_t *>(table);
    }
#endif
    const int id = 8 * token + route;
    const auto *weight = down ? reinterpret_cast<const uint8_t *>(down[id]) : ExpertWeight<false>(view, id);
    float dot = 0;
    if constexpr (ExactWarp) {
        // Mixed IQ layers use the resident projection's 32-lane sum order.
        // A warp computes four columns without materializing route partials.
        __shared__ uint64_t exactGrid[gguf_cache_q8::Format<Type>::gridSize];
        gguf_cache_q8::StageGrid<Type>(exactGrid);
        __syncthreads();
        if (weight)
            dot = ProjectionDot<Type, 8, true>(weight, strip * 4 + col, rowBytes,
                                               -1, input + id * 16, 512, exactGrid);
    } else if (weight) {
        const auto *w = weight + size_t(strip * 4 + col) * rowBytes;
        const auto *x = input + id * 16;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            GroupedLane<Type> block(w, b, lane, grid);
            dot += block.Dot(x + b * 8);
        }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d, 8);
    }
    __shared__ float partial[8][4];
    if (!lane) partial[route][col] = dot;
    __syncthreads();
    if (threadIdx.x < 4) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += partial[k][threadIdx.x] * scores[token * 8 + k];
        const int dst = token * view.hidden + strip * 4 + threadIdx.x;
        output[dst] = sum + shared[dst];
    }
}

// Fast single-token (rows == 1) parallel Gate||Up+SwiGLU+QuantizeQ8 (512 threads)
template<ggml_type Type, typename T, typename View>
__global__ void KBatchSingleGateQuant(
        const block_q8_1 *__restrict__ input,
        block_q8_1 *__restrict__ qGate,
        View view, size_t rowBytes) {
    // Start the dependent expert lookup while the CTA stages the IQ codebook.
    const int route = blockIdx.y;
    const uint8_t *record = ExpertWeight<true>(view, route);
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_S) ? 512 : ((Type == GGML_TYPE_IQ3_XXS) ? 256 : 1);
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_S) {
        sGrid[threadIdx.x] = __ldg(&iq3s_grid[threadIdx.x]);
        __syncthreads();
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        if (threadIdx.x < 256) sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
        __syncthreads();
    }
    const uint32_t *gridPtr = (Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS) ? sGrid : nullptr;

    __shared__ float actTile[32];
    const int localRow = threadIdx.x >> 4;
    const int isUp = (threadIdx.x >> 3) & 1;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + localRow;
    const int interBlocks = view.inter >> 5;
    float acc = 0.0f;
    if (record) {
        const uint8_t *wPtr = record + size_t(row + isUp * view.inter) * rowBytes;
        const int kBlocks = view.hidden >> 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
        // Overlap independent IQ3 loads without changing the accumulation order.
        constexpr int kUnroll = kGridElems > 1 ? 4 : 1;
#pragma unroll kUnroll
#endif
        for (int b = 0; b < kBlocks; ++b) {
            KBlockLane<Type> dw(wPtr, b, lane, gridPtr);
            acc += dw.Dot(input + (b << 3));
        }
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, offset, 8);
        }
    }
    const float partner = __shfl_xor_sync(0xffffffffu, acc, 8, 16);
    if (isUp == 0 && lane == 0 && row < view.inter) {
        const float gv = float(DequantizeCast<T>::cast(acc));
        const float uv = float(DequantizeCast<T>::cast(partner));
        actTile[localRow] = record ? float(DequantizeCast<T>::cast(ExpertSwiglu(gv, uv, view))) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float val = actTile[threadIdx.x];
        float amax = fabsf(val), sum = val;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        }
        const float sc = amax / 127.0f;
        auto &dst = qGate[size_t(route) * interBlocks + blockIdx.x];
        dst.qs[threadIdx.x] = amax == 0.0f ? int8_t(0) : int8_t(roundf(val / sc));
        if (threadIdx.x == 0) dst.ds = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, sc)), fmaxf(-65504.0f, fminf(65504.0f, sum)));
    }
}

template<ggml_type Type, typename T, typename View>
__global__ void KBatchSingleDown(
        const block_q8_1 *__restrict__ qGate,
        float *__restrict__ partial,
        View view, size_t rowBytes) {
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_XXS) ? 256 : 1;
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
        __syncthreads();
    }
    const uint32_t *gridPtr = (Type == GGML_TYPE_IQ3_XXS) ? sGrid : nullptr;

    const int route = blockIdx.y;
    const int blocksPerRow = view.inter >> 5;
    const block_q8_1 *x = qGate + size_t(route) * blocksPerRow;
    const int localRow = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + localRow;
    const uint8_t *record = ExpertWeight<false>(view, route);
    float acc = 0.0f;
    if (record) {
        const uint8_t *downPtr = record + size_t(row) * rowBytes;
        const int kBlocks = view.inter >> 8;
        for (int b = 0; b < kBlocks; ++b) {
            KBlockLane<Type> dd(downPtr, b, lane, gridPtr);
            acc += dd.Dot(x + (b << 3));
        }
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, offset, 8);
        }
    }
    if (lane == 0 && row < view.hidden) {
        partial[size_t(OriginalRoute(view, route)) * view.hidden + row] =
            float(DequantizeCast<T>::cast(acc));
    }
}

template<class Fn>
static bool DispatchKBatchType(int type, Fn fn) {
    switch (type) {
        case GGML_TYPE_Q4_K: fn(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); return true;
        case GGML_TYPE_Q5_K: fn(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); return true;
        case GGML_TYPE_Q6_K: fn(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); return true;
        case GGML_TYPE_IQ3_S: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{}); return true;
        case GGML_TYPE_IQ3_XXS: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_XS: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); return true;
        default: return false;
    }
}

template<class Fn>
static bool DispatchLowIQ(int type, Fn fn) {
    switch (type) {
        case GGML_TYPE_IQ2_S: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{}); return true;
        case GGML_TYPE_IQ2_XS: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{}); return true;
        case GGML_TYPE_IQ2_XXS: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ1_M: fn(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{}); return true;
        default: return false;
    }
}

static bool IsKBatchType(int type) {
    return DispatchKBatchType(type, [](auto) {});
}

static bool IsKBatchSupported(int gateType, int downType, int hidden, int inter, bool allowLowIQ = false) {
    auto supported = [=](int type) { return IsKBatchType(type) || (allowLowIQ && IsLowIQ(type)); };
    return supported(gateType) && supported(downType) &&
           hidden > 0 && inter > 0 && (hidden % 256) == 0 && (inter % 256) == 0;
}

static bool CanFuseSharedTop8(int rows, int hidden, int inter, int topk, const float *shared) {
    return shared && rows >= 1 && rows <= 8 && topk == 8 && hidden == 2048 && inter == 512 &&
           FastllmCudaRuntimeArch() == 120;
}

// The fused down projection reduces all routes in the CTA. Only the
// general path needs one FP32 partial per route and hidden channel.
static size_t KBatchPlanOffset(int rows, int hidden, int inter, int topk, bool direct) {
    const size_t bytes = direct ? Q8Bytes(rows, hidden) + Q8Bytes(rows * topk, inter)
                                : Q8WorkspaceBytes(rows, hidden, inter, topk);
    return (bytes + 255) & ~size_t(255);
}

static size_t KBatchWorkspaceBytes(int rows, int hidden, int inter, int topk, bool direct) {
    const size_t base = KBatchPlanOffset(rows, hidden, inter, topk, direct);
    if (rows <= 1) return base;
    const size_t plan = fastllm::moe_routes::Plan::WorkspaceBytes(rows * topk);
    return plan ? base + plan : 0;
}

template<typename T, typename View>
bool TryRunKBatch(const fastllm::Data &input, fastllm::Data &output,
                  const View &view, const float *scores, int rows, int topk, bool direct,
                  const float *shared = nullptr, int region = -1, SharedDown branch = {}) {
    const bool lowIQ = std::is_same_v<View, ResidentView> && std::is_same_v<T, float> &&
                       rows >= 2 && rows <= 8 && topk == 8 && view.experts == 256 && FastllmCudaRuntimeArch() == 75;
    if (!IsKBatchSupported(view.gateType, view.downType, view.hidden, view.inter, lowIQ) || !view.workspace)
        return false;
    const int routes = rows * topk;
    const size_t needed = KBatchWorkspaceBytes(rows, view.hidden, view.inter, topk, direct);
    if (!needed || needed > view.workspaceBytes) return false;

    const auto stream = cudaStreamPerThread;
    auto *qInput = static_cast<block_q8_1 *>(view.workspace);
    auto *qGate = reinterpret_cast<block_q8_1 *>(static_cast<uint8_t *>(view.workspace) + Q8Bytes(rows, view.hidden));
    auto *partial = direct ? nullptr : reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(qGate) + Q8Bytes(routes, view.inter));

    constexpr int threads = fastllm::moe_routes::GroupThreads;
    const bool compact = rows > 1 && routes <= threads && view.experts <= threads;
    if (direct && ((!compact && rows != 1) || topk != 8 || view.inter != 512 ||
                   !std::is_same_v<T, float> || !(shared || branch.output))) return false;
    if (!compact) {
        QuantizeQ8<<<dim3((view.hidden + 255) / 256, rows), 256, 0, stream>>>(
            static_cast<const T *>(input.cudaData), qInput, view.hidden);
    }

    auto reduce = [&] {
        if (shared) FastllmCudaGraphMarkParallelJoin(region);
        Q8Reduce<<<dim3((view.hidden + 255) / 256, rows), 256, 0, stream>>>(
            partial, static_cast<T *>(output.cudaData), scores, view.hidden, topk, shared);
        return cudaGetLastError() == cudaSuccess;
    };
    const size_t gateRowBytes = ggml_row_size(static_cast<ggml_type>(view.gateType), view.hidden);
    const size_t downRowBytes = ggml_row_size(static_cast<ggml_type>(view.downType), view.inter);

    auto finishTop8 = [&](const uint64_t *down) {
        if (shared) FastllmCudaGraphMarkParallelJoin(region);
        auto launch = [&](auto type) {
            KBatchDownTop8<decltype(type)::value><<<dim3(view.hidden / 4, rows), 256, 0, stream>>>(
                qGate, view, scores, shared ? shared : branch.output, static_cast<float *>(output.cudaData), downRowBytes, down);
        };
        if (!DispatchKBatchType(view.downType, launch) && !DispatchLowIQ(view.downType, launch)) return false;
        return cudaGetLastError() == cudaSuccess;
    };

    if (rows == 1) {
        const dim3 gGrid(view.inter / 32, routes);
        const dim3 dGrid(view.hidden / 32, routes);
        DispatchKBatchType(view.gateType, [&](auto type) {
            KBatchSingleGateQuant<decltype(type)::value, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes);
        });
        if (direct) return finishTop8(nullptr);
        DispatchKBatchType(view.downType, [&](auto type) {
            KBatchSingleDown<decltype(type)::value, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes);
        });
        return reduce();
    }

    const size_t offset = KBatchPlanOffset(rows, view.hidden, view.inter, topk, direct);
    const size_t temp = fastllm::moe_routes::Plan::TemporaryBytes(routes);
    fastllm::moe_routes::Plan plan(static_cast<uint8_t *>(view.workspace) + offset, routes, temp);
    // Small tiles limit IQ register pressure. Larger K tiles amortize weight
    // loads when many tokens select the same expert. Preserve the original
    // tiling of the general route planner.
    auto isIQ = [](int type) {
        return type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS;
    };
    const bool gateT4 = rows <= 8 || (compact && isIQ(view.gateType));
    const bool downT4 = gateT4 || isIQ(view.downType);
    const int tileLog2 = lowIQ && IsLowIQ(view.gateType) ? 1 : (gateT4 ? 2 : 3);
    if (compact) {
        PrepareCompact(static_cast<const T *>(input.cudaData), qInput, view, partial, plan,
                       rows, routes, tileLog2, branch);
    } else {
        for (int first = 0; first < routes; first += 65535)
            BindKBatchGroups<<<std::min(routes - first, 65535), 128, 0, stream>>>(
                view, partial, plan.keys, plan.routes, first);
        if (!plan.Build(stream)) return false;
    }

    const int maxGroups = compact ? routes : std::min(routes, view.experts);
    auto grouped = [&](int type, bool tile4, auto launch) {
        if constexpr (std::is_same_v<View, ResidentView> && std::is_same_v<T, float>) {
            if (lowIQ && DispatchLowIQ(type, [&](auto tag) {
                    launch(tag, std::integral_constant<int, 2>{}, 0, maxGroups);
                })) return cudaGetLastError() == cudaSuccess;
        }
        DispatchKBatchType(type, [&](auto tag) {
            for (int first = 0; first < maxGroups; first += 65535) {
                const int count = std::min(maxGroups - first, 65535);
                if (tile4) launch(tag, std::integral_constant<int, 4>{}, first, count);
                else launch(tag, std::integral_constant<int, 8>{}, first, count);
            }
        });
        return cudaGetLastError() == cudaSuccess;
    };
    if (!grouped(view.gateType, gateT4, [&](auto type, auto tile, int first, int count) {
        KBatchGroupedGateQuant<decltype(type)::value, T, View, decltype(tile)::value>
            <<<dim3(view.inter / 32, count), 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first);
    })) return false;

    if (direct) return finishTop8(plan.keys);
    return grouped(view.downType, downT4, [&](auto type, auto tile, int first, int count) {
        KBatchGroupedDown<decltype(type)::value, T, View, decltype(tile)::value>
            <<<dim3(view.hidden / 32, count), 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first);
    }) && reduce();
}

} // namespace kbatch_moe
