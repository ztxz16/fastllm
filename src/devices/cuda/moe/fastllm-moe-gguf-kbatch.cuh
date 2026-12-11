#pragma once

// Grouped small-batch (rows 1..32) Q4_K / Q5_K / Q6_K / IQ3_S / IQ4_XS MoE kernels
// with cross-route expert weight reuse and fused Gate+Up+SwiGLU -> Q8_1 output.
// Uses coalesced 128-bit weight loads (KBlockDecoded32V2, zero smem copy) for
// SingleGateQuant, SingleDown, and GroupedDown (REG<=64, STACK=0), and
// shared-memory broadcast + compact decoder for GroupedGateQuant.
// 100% device-side & CUDA-Graph capture safe; preserves original GGUF buffers.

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

// Compact 10-register decoder for multi-token GroupedGateQuant with shared Q8_1 inputs.
template<ggml_type Type>
struct KBlockDecoded32 {
    int values[8];
    float scale;
    float extra;

    __device__ __forceinline__ KBlockDecoded32(const void *weight, int k, const uint32_t *sGrid = nullptr) {
        using namespace gguf_cache_q8;
        const int blk = k >> 3;
        const int sub = k & 7;
        if constexpr (Type == GGML_TYPE_Q4_K) {
            const auto &q = static_cast<const block_q4_K *>(weight)[blk];
            const int chunk = sub >> 1;
            const int shift = (sub & 1) * 4;
            const uint8_t *qs = q.qs + chunk * 32;
            uint8_t sc, m;
            get_scale_min_k4(sub, q.scales, sc, m);
            const float2 dm = __half22float2(__ldg(&q.dm));
            scale = dm.x * float(sc);
            extra = dm.y * float(m);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                values[j] = (get_int_b4(qs, j) >> shift) & 0x0F0F0F0Fu;
            }
        } else if constexpr (Type == GGML_TYPE_Q5_K) {
            const auto &q = static_cast<const block_q5_K *>(weight)[blk];
            const int chunk = sub >> 1;
            const int shift = (sub & 1) * 4;
            const uint8_t *qs = q.qs + chunk * 32;
            uint8_t sc, m;
            get_scale_min_k4(sub, q.scales, sc, m);
            const float2 dm = __half22float2(__ldg(&q.dm));
            scale = dm.x * float(sc);
            extra = dm.y * float(m);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lo = (get_int_b4(qs, j) >> shift) & 0x0F0F0F0Fu;
                const uint32_t hi = ((get_int_b4(q.qh, j) >> sub) & 0x01010101u) << 4;
                values[j] = int(lo | hi);
            }
        } else if constexpr (Type == GGML_TYPE_Q6_K) {
            const auto &q = static_cast<const block_q6_K *>(weight)[blk];
            const int half128 = sub >> 2;
            const int quarter = sub & 3;
            const uint8_t *qlSrc = q.ql + half128 * 64 + (quarter & 1) * 32;
            const uint8_t *qhSrc = q.qh + half128 * 32;
            const int qlShift = (quarter & 2) * 2;
            const int qhShift = quarter * 2;
            const float d = __half2float(__ldg(&q.d));
            scale = d * float(__ldg(&q.scales[2 * sub + 0]));
            extra = d * float(__ldg(&q.scales[2 * sub + 1]));
            const uint4 ql0 = load_u4_b2(qlSrc);
            const uint4 ql1 = load_u4_b2(qlSrc + 16);
            const uint4 qh0 = load_u4_b2(qhSrc);
            const uint4 qh1 = load_u4_b2(qhSrc + 16);
            const uint32_t wl[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
            const uint32_t wh[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t vl = (wl[j] >> qlShift) & 0x0F0F0F0Fu;
                const uint32_t vh = ((wh[j] >> qhShift) & 0x03030303u) << 4;
                values[j] = __vsubss4(int(vl | vh), 0x20202020);
            }
        } else if constexpr (Type == GGML_TYPE_IQ3_S) {
            const auto &q = static_cast<const block_iq3_s *>(weight)[blk];
            const uint2 idx2 = load_u2_b2(q.qs + 8 * sub);
            const uint32_t signs = load_u1_b2(q.signs + 4 * sub);
            const uint32_t high = uint32_t(__ldg(&q.qh[sub]));
            const int lo = 1 + 2 * ((__ldg(&q.scales[sub >> 1]) >> (4 * (sub & 1))) & 15);
            scale = __half2float(__ldg(&q.d)) * float(lo);
            extra = 0.0f;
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
            extra = 0.0f;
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
            extra = 0.0f;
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

    __device__ __forceinline__ float Dot(const block_q8_1 &x) const {
        using namespace gguf_cache_q8;
        if constexpr (Type == GGML_TYPE_Q6_K) {
            int a = 0, b = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) a = ggml_cuda_dp4a(values[j], get_int_b4(x.qs, j), a);
#pragma unroll
            for (int j = 4; j < 8; ++j) b = ggml_cuda_dp4a(values[j], get_int_b4(x.qs, j), b);
            return __low2float(x.ds) * (scale * float(a) + extra * float(b));
        } else if constexpr (Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS || Type == GGML_TYPE_IQ4_XS) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(values[j], get_int_b4(x.qs, j), sumi);
            return (scale * __low2float(x.ds)) * float(sumi);
        } else {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(values[j], get_int_b4(x.qs, j), sumi);
            const float2 ds = __half22float2(x.ds);
            return (scale * ds.x) * float(sumi) - extra * ds.y;
        }
    }
};

// Coalesced 8-lane 128-bit superblock decoder (zero redundant nibble loads,
// 100% coalesced 128B transactions) for Down & Single kernels.
template<ggml_type Type>
struct KBlockDecoded32V2 {
    int lo[4];
    int hi[4];
    float dLo, dHi;
    float mLo, mHi;
    int subLo, subHi, half16;

    __device__ __forceinline__ KBlockDecoded32V2(const void *weight, int blk, int lane, const uint32_t *sGrid = nullptr) {
        using namespace gguf_cache_q8;
        if constexpr (Type == GGML_TYPE_Q4_K) {
            const auto &q = static_cast<const block_q4_K *>(weight)[blk];
            const int chunk = lane >> 1;
            half16 = lane & 1;
            subLo = chunk << 1;
            subHi = subLo + 1;
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(subLo, q.scales, sc0, mn0);
            get_scale_min_k4(subHi, q.scales, sc1, mn1);
            const float2 dm = __half22float2(__ldg(&q.dm));
            dLo = dm.x * float(sc0);
            dHi = dm.x * float(sc1);
            mLo = half16 == 0 ? (dm.y * float(mn0)) : 0.0f;
            mHi = half16 == 0 ? (dm.y * float(mn1)) : 0.0f;
            const uint4 qv = load_u4_b4(q.qs + lane * 16);
            const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo[j] = int(w[j] & 0x0F0F0F0Fu);
                hi[j] = int((w[j] >> 4) & 0x0F0F0F0Fu);
            }
        } else if constexpr (Type == GGML_TYPE_Q5_K) {
            const auto &q = static_cast<const block_q5_K *>(weight)[blk];
            const int chunk = lane >> 1;
            half16 = lane & 1;
            subLo = chunk << 1;
            subHi = subLo + 1;
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(subLo, q.scales, sc0, mn0);
            get_scale_min_k4(subHi, q.scales, sc1, mn1);
            const float2 dm = __half22float2(__ldg(&q.dm));
            dLo = dm.x * float(sc0);
            dHi = dm.x * float(sc1);
            mLo = half16 == 0 ? (dm.y * float(mn0)) : 0.0f;
            mHi = half16 == 0 ? (dm.y * float(mn1)) : 0.0f;
            const uint4 qv = load_u4_b4(q.qs + lane * 16);
            const uint4 hv = load_u4_b4(q.qh + half16 * 16);
            const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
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
            // IQ3_S and IQ4_XS are already 100% coalesced across lane 0..7 in KBlockDecoded32.
            KBlockDecoded32<Type> dec(weight, (blk << 3) + lane, sGrid);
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
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = ggml_cuda_dp4a(lo[j], __ldg(xq + j), sumi);
                sumi = ggml_cuda_dp4a(hi[j], __ldg(xq + 4 + j), sumi);
            }
            return (dLo * __low2float(__ldg(&x0.ds))) * float(sumi);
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
// Uses direct L1/L2 __ldg on Q8_1 inputs (<=72 KB across all 32 tokens), KBlockDecoded32V2
// coalesced loads, dedicated nTok==1 fast path, and zero stack frame (REG<=52, STK=0).
template<ggml_type Type, typename T, typename View, int Tile>
__global__ void KBatchGroupedGateQuant(
        const block_q8_1 *__restrict__ input,
        block_q8_1 *__restrict__ qGate,
        View view, int topk, fastllm::moe_routes::Plan plan,
        size_t rowBytes, int firstGroup) {
    const int group = firstGroup + blockIdx.y;
    if (group >= *plan.groups) return;

    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_S) ? 512 : ((Type == GGML_TYPE_IQ3_XXS) ? 256 : 1);
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_S) {
        sGrid[threadIdx.x] = __ldg(&iq3s_grid[threadIdx.x]);
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        if (threadIdx.x < 256) sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
    }
    const uint32_t *gridPtr = (Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ3_XXS) ? sGrid : nullptr;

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
    const uint8_t *record = ExpertWeight<true>(view, plan.entries[start]);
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
                KBlockDecoded32V2<Type> dw(wPtr, b, lane, gridPtr);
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
                KBlockDecoded32V2<Type> dw(wPtr, b, lane, gridPtr);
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
                KBlockDecoded32V2<Type> dd(downPtr, b, lane, gridPtr);
                a0 += dd.Dot(x0 + (b << 3));
            }
            acc[0] = a0;
        } else {
            for (int b = 0; b < kBlocks; ++b) {
                const int bOff = b << 3;
                KBlockDecoded32V2<Type> dd(downPtr, b, lane, gridPtr);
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

// Fast single-token (rows == 1) parallel Gate||Up+SwiGLU+QuantizeQ8 (512 threads)
template<ggml_type Type, typename T, typename View>
__global__ void KBatchSingleGateQuant(
        const block_q8_1 *__restrict__ input,
        block_q8_1 *__restrict__ qGate,
        View view, size_t rowBytes) {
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
    const int route = blockIdx.y;
    const int localRow = threadIdx.x >> 4;
    const int isUp = (threadIdx.x >> 3) & 1;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + localRow;
    const uint8_t *record = ExpertWeight<true>(view, route);
    const int interBlocks = view.inter >> 5;
    float acc = 0.0f;
    if (record) {
        const uint8_t *wPtr = record + size_t(row + isUp * view.inter) * rowBytes;
        const int kBlocks = view.hidden >> 8;
        for (int b = 0; b < kBlocks; ++b) {
            KBlockDecoded32V2<Type> dw(wPtr, b, lane, gridPtr);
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
            KBlockDecoded32V2<Type> dd(downPtr, b, lane, gridPtr);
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

static bool IsKBatchType(int type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS;
}

static bool IsKBatchSupported(int gateType, int downType, int hidden, int inter) {
    return IsKBatchType(gateType) && IsKBatchType(downType) &&
           hidden > 0 && inter > 0 && (hidden % 256) == 0 && (inter % 256) == 0;
}

static size_t KBatchWorkspaceBytes(int rows, int hidden, int inter, int topk) {
    const int routes = rows * topk;
    const size_t base = (Q8WorkspaceBytes(rows, hidden, inter, topk) + 255) & ~size_t(255);
    if (rows <= 1) return base;
    const size_t temp = fastllm::moe_routes::Plan::TemporaryBytes(routes);
    if (!temp) return 0;
    const size_t planBytes = fastllm::moe_routes::Plan(nullptr, routes, temp).bytes;
    return base + planBytes;
}

template<typename T, typename View>
bool TryRunKBatch(const fastllm::Data &input, fastllm::Data &output,
                  const View &view, const float *scores, int rows, int topk) {
    if (!IsKBatchSupported(view.gateType, view.downType, view.hidden, view.inter) || !view.workspace)
        return false;
    const int routes = rows * topk;
    const size_t needed = KBatchWorkspaceBytes(rows, view.hidden, view.inter, topk);
    if (!needed || needed > view.workspaceBytes) return false;

    const auto stream = cudaStreamPerThread;
    auto *qInput = static_cast<block_q8_1 *>(view.workspace);
    auto *qGate = reinterpret_cast<block_q8_1 *>(static_cast<uint8_t *>(view.workspace) + Q8Bytes(rows, view.hidden));
    auto *partial = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(qGate) + Q8Bytes(routes, view.inter));

    QuantizeQ8<<<dim3((view.hidden + 255) / 256, rows), 256, 0, stream>>>(
        static_cast<const T *>(input.cudaData), qInput, view.hidden);

    const size_t gateRowBytes = ggml_row_size(static_cast<ggml_type>(view.gateType), view.hidden);
    const size_t downRowBytes = ggml_row_size(static_cast<ggml_type>(view.downType), view.inter);

    if (rows == 1) {
        const dim3 gGrid(view.inter / 32, routes);
        const dim3 dGrid(view.hidden / 32, routes);
        switch (view.gateType) {
            case GGML_TYPE_Q4_K:   KBatchSingleGateQuant<GGML_TYPE_Q4_K, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            case GGML_TYPE_Q5_K:   KBatchSingleGateQuant<GGML_TYPE_Q5_K, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            case GGML_TYPE_Q6_K:   KBatchSingleGateQuant<GGML_TYPE_Q6_K, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            case GGML_TYPE_IQ3_S:   KBatchSingleGateQuant<GGML_TYPE_IQ3_S, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            case GGML_TYPE_IQ3_XXS: KBatchSingleGateQuant<GGML_TYPE_IQ3_XXS, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            case GGML_TYPE_IQ4_XS:  KBatchSingleGateQuant<GGML_TYPE_IQ4_XS, T><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, gateRowBytes); break;
            default: return false;
        }
        switch (view.downType) {
            case GGML_TYPE_Q4_K:   KBatchSingleDown<GGML_TYPE_Q4_K, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            case GGML_TYPE_Q5_K:   KBatchSingleDown<GGML_TYPE_Q5_K, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            case GGML_TYPE_Q6_K:   KBatchSingleDown<GGML_TYPE_Q6_K, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            case GGML_TYPE_IQ3_S:   KBatchSingleDown<GGML_TYPE_IQ3_S, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            case GGML_TYPE_IQ3_XXS: KBatchSingleDown<GGML_TYPE_IQ3_XXS, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            case GGML_TYPE_IQ4_XS:  KBatchSingleDown<GGML_TYPE_IQ4_XS, T><<<dGrid, 256, 0, stream>>>(qGate, partial, view, downRowBytes); break;
            default: return false;
        }
        Q8Reduce<<<dim3((view.hidden + 255) / 256, rows), 256, 0, stream>>>(
            partial, static_cast<T *>(output.cudaData), scores, view.hidden, topk);
        return cudaGetLastError() == cudaSuccess;
    }

    const size_t offset = (Q8WorkspaceBytes(rows, view.hidden, view.inter, topk) + 255) & ~size_t(255);
    const size_t temp = fastllm::moe_routes::Plan::TemporaryBytes(routes);
    fastllm::moe_routes::Plan plan(static_cast<uint8_t *>(view.workspace) + offset, routes, temp);
    for (int first = 0; first < routes; first += 65535)
        BindKBatchGroups<<<std::min(routes - first, 65535), 128, 0, stream>>>(
            view, partial, plan.keys, plan.routes, first);
    if (!plan.Build(stream)) return false;

    const int maxGroups = std::min(routes, view.experts);
    auto launchGate = [&](auto tileTag) -> bool {
        constexpr int Tile = decltype(tileTag)::value;
        for (int first = 0; first < maxGroups; first += 65535) {
            const dim3 gGrid(view.inter / 32, std::min(maxGroups - first, 65535));
            switch (view.gateType) {
                case GGML_TYPE_Q4_K:    KBatchGroupedGateQuant<GGML_TYPE_Q4_K, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                case GGML_TYPE_Q5_K:    KBatchGroupedGateQuant<GGML_TYPE_Q5_K, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                case GGML_TYPE_Q6_K:    KBatchGroupedGateQuant<GGML_TYPE_Q6_K, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                case GGML_TYPE_IQ3_S:   KBatchGroupedGateQuant<GGML_TYPE_IQ3_S, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                case GGML_TYPE_IQ3_XXS: KBatchGroupedGateQuant<GGML_TYPE_IQ3_XXS, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                case GGML_TYPE_IQ4_XS:  KBatchGroupedGateQuant<GGML_TYPE_IQ4_XS, T, View, Tile><<<gGrid, 512, 0, stream>>>(qInput, qGate, view, topk, plan, gateRowBytes, first); break;
                default: return false;
            }
        }
        return true;
    };
    auto launchDown = [&](auto tileTag) -> bool {
        constexpr int Tile = decltype(tileTag)::value;
        for (int first = 0; first < maxGroups; first += 65535) {
            const dim3 dGrid(view.hidden / 32, std::min(maxGroups - first, 65535));
            switch (view.downType) {
                case GGML_TYPE_Q4_K:    KBatchGroupedDown<GGML_TYPE_Q4_K, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                case GGML_TYPE_Q5_K:    KBatchGroupedDown<GGML_TYPE_Q5_K, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                case GGML_TYPE_Q6_K:    KBatchGroupedDown<GGML_TYPE_Q6_K, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                case GGML_TYPE_IQ3_S:   KBatchGroupedDown<GGML_TYPE_IQ3_S, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                case GGML_TYPE_IQ3_XXS: KBatchGroupedDown<GGML_TYPE_IQ3_XXS, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                case GGML_TYPE_IQ4_XS:  KBatchGroupedDown<GGML_TYPE_IQ4_XS, T, View, Tile><<<dGrid, 256, 0, stream>>>(qGate, partial, view, plan, downRowBytes, first); break;
                default: return false;
            }
        }
        return true;
    };

    // IQ3_S/IQ3_XXS/IQ4_XS Down (small kBlocks) gain 1.5x-2.0x SM120 occupancy at Tile=4 (REG<=40, 100% occ);
    // keep Gate at Tile=8 for rows>8 so skewed hot experts reuse kBlocks=8 weights.
    const bool gateT4 = (rows <= 8);
    const bool downT4 = (rows <= 8) || (view.downType == GGML_TYPE_IQ3_S ||
                                        view.downType == GGML_TYPE_IQ3_XXS ||
                                        view.downType == GGML_TYPE_IQ4_XS);
    const bool ok = (gateT4 ? launchGate(std::integral_constant<int, 4>{})
                            : launchGate(std::integral_constant<int, 8>{})) &&
                    (downT4 ? launchDown(std::integral_constant<int, 4>{})
                            : launchDown(std::integral_constant<int, 8>{}));
    if (!ok) return false;
    Q8Reduce<<<dim3((view.hidden + 255) / 256, rows), 256, 0, stream>>>(
        partial, static_cast<T *>(output.cudaData), scores, view.hidden, topk);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace kbatch_moe
