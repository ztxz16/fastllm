#pragma once

#include "fastllm-moe-gguf-reduce.cuh"
#include <stdexcept>

namespace fastllm_moe_soa_sm75 {

// LPT-sorted deduplicated expert group descriptor (all 1..8 tokens per expert in one group)
struct alignas(16) MoeSoaLptGroups {
    int32_t count;        // U <= 64 unique active experts
    int32_t expert[64];   // expert IDs sorted descending by n[g]
    uint8_t n[64];        // token count in [1..8]
    uint8_t slot[64][8];  // route index in [0..rows*8-1]
    int32_t work_ctr;     // persistent work-stealing atomic counter (zeroed by prepare)
};

// DEVICE HELPERS (SWAR sign negation, DP4A, BFE)
__device__ __forceinline__ int SoaDp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t BfeU32(uint32_t val, uint32_t pos, uint32_t len) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(val), "r"(pos), "r"(len));
    return out;
#else
    return (val >> pos) & ((1u << len) - 1u);
#endif
}

// IQ3_S and IQ3_XXS grids contain strictly non-zero bytes -> zero inter-byte carry.
__device__ __forceinline__ int SwarSign4(uint32_t grid4, uint32_t nib) {
    const uint32_t s_exp = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t mask = s_exp * 0xFFu;
    return int((grid4 ^ mask) + s_exp);
}

// IQ2 grids contain 0x00 bytes -> __vsub4 guarantees zero inter-byte carry.
__device__ __forceinline__ int SwarSign4Vsub(uint32_t grid4, uint32_t nib) {
    const uint32_t s_exp = (nib * 0x00204081u) & 0x01010101u;
    const uint32_t mask = s_exp * 0xFFu;
    return int(__vsub4(grid4 ^ mask, mask));
}

__device__ __forceinline__ uint32_t IqParitySigns8(uint32_t idx7) {
    return idx7 | (uint32_t(__popc(idx7) & 1) << 7);
}

__device__ __forceinline__ float WarpSumF(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float WarpMaxF(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float SwigluOptClamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

template <int T> struct MoeSoaTraits;
template <> struct MoeSoaTraits<kTypeIQ3S> : ExpertTiles<kTypeIQ3S> {
    static constexpr size_t kBlkBytes = 110u;
    static constexpr int kGridWords = 512;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq3s_grid); }
};
template <> struct MoeSoaTraits<kTypeIQ3XXS> : ExpertTiles<kTypeIQ3XXS> {
    static constexpr size_t kBlkBytes = 98u;
    static constexpr int kGridWords = 256;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq3xxs_grid); }
};
template <> struct MoeSoaTraits<kTypeIQ2XXS> : ExpertTiles<kTypeIQ2XXS> {
    static constexpr size_t kBlkBytes = 66u;
    static constexpr int kGridWords = 512;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq2xxs_grid); }
};
template <> struct MoeSoaTraits<kTypeIQ2XS> : ExpertTiles<kTypeIQ2XS> {
    static constexpr size_t kBlkBytes = 74u;
    static constexpr int kGridWords = 1024;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq2xs_grid); }
};
template <> struct MoeSoaTraits<kTypeIQ2S> : ExpertTiles<kTypeIQ2S> {
    static constexpr size_t kBlkBytes = 82u;
    static constexpr int kGridWords = 2048;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq2s_grid); }
};
template <> struct MoeSoaTraits<kTypeIQ1M> : ExpertTiles<kTypeIQ1M> {

    static constexpr size_t kBlkBytes = 56u;
    static constexpr int kGridWords = 4096;
    __device__ __forceinline__ static const uint4 *GridSrc4() { return reinterpret_cast<const uint4 *>(iq1s_grid); }
};
template <> struct MoeSoaTraits<kTypeQ4K> : ExpertTiles<kTypeQ4K> {
    static constexpr size_t kBlkBytes = 144u;
    static constexpr int kGridWords = 4; // Q4_K needs no LUT in shared memory
    __device__ __forceinline__ static const uint4 *GridSrc4() { return nullptr; }
};

template <int T, int NThreads = 128>
__device__ __forceinline__ void LoadGrid128(uint32_t *__restrict__ s_grid, int tid) {
    if constexpr (T == kTypeQ4K) return;
    constexpr int kVec4 = MoeSoaTraits<T>::kGridWords / 4;
    const uint4 *src = MoeSoaTraits<T>::GridSrc4();
    uint4 *dst = reinterpret_cast<uint4 *>(s_grid);
    if constexpr (kVec4 <= NThreads) {
        if (tid < kVec4) dst[tid] = __ldg(src + tid);
    } else {
        for (int i = tid; i < kVec4; i += NThreads) dst[i] = __ldg(src + i);
    }
}

// SUBBLOCK DP4A EVALUATORS (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S)
__device__ __forceinline__ int SubblockIq3sM1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t *__restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu) | ((qh8 << qsh) & 0x100u)];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8) | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8) | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24) | ((qh8 << (qsh - 3)) & 0x100u)];
        s = SoaDp4a(SwarSign4(g0, BfeU32(sgn32, sh + 0, 4)), xv[base_j + 0], s);
        s = SoaDp4a(SwarSign4(g1, BfeU32(sgn32, sh + 4, 4)), xv[base_j + 1], s);
        s = SoaDp4a(SwarSign4(g2, BfeU32(sgn32, sh + 8, 4)), xv[base_j + 2], s);
        s = SoaDp4a(SwarSign4(g3, BfeU32(sgn32, sh + 12, 4)), xv[base_j + 3], s);
    };
    step4(qs_lo, 0, 0, 8);
    step4(qs_hi, 4, 16, 4);
    return s;
}

template <int M>
__device__ __forceinline__ void SubblockIq3sGuSmem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t *__restrict__ s_grid, const int *__restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu) | ((qh8 << qsh) & 0x100u)];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8) | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8) | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24) | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = SwarSign4(g0, BfeU32(sgn32, sh + 0, 4));
        const int w1 = SwarSign4(g1, BfeU32(sgn32, sh + 4, 4));
        const int w2 = SwarSign4(g2, BfeU32(sgn32, sh + 8, 4));
        const int w3 = SwarSign4(g3, BfeU32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            sumi[t] = SoaDp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0, 0, 8);
    step4(qs_hi, 4, 16, 4);
}

template <int M>
__device__ __forceinline__ void SubblockIq3sU4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t sgn32, uint32_t qh8,
    const uint32_t *__restrict__ s_grid, const int4 *__restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh, uint32_t qsh) {
        const uint32_t g0 = s_grid[(qw & 0xFFu) | ((qh8 << qsh) & 0x100u)];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8) | ((qh8 << (qsh - 1)) & 0x100u)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8) | ((qh8 << (qsh - 2)) & 0x100u)];
        const uint32_t g3 = s_grid[(qw >> 24) | ((qh8 << (qsh - 3)) & 0x100u)];
        const int w0 = SwarSign4(g0, BfeU32(sgn32, sh + 0, 4));
        const int w1 = SwarSign4(g1, BfeU32(sgn32, sh + 4, 4));
        const int w2 = SwarSign4(g2, BfeU32(sgn32, sh + 8, 4));
        const int w3 = SwarSign4(g3, BfeU32(sgn32, sh + 12, 4));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = SoaDp4a(w0, xv.x, sumi[t]);
            sumi[t] = SoaDp4a(w1, xv.y, sumi[t]);
            sumi[t] = SoaDp4a(w2, xv.z, sumi[t]);
            sumi[t] = SoaDp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0, 0, 8);
    step4(qs_hi, 1, 16, 4);
}

__device__ __forceinline__ int SubblockIq3xxsM1(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t *__restrict__ s_grid, const int (&xv)[8]) {
    int s = 0;
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = IqParitySigns8(BfeU32(aux32, sh7, 7));
        const uint32_t sg1 = IqParitySigns8(BfeU32(aux32, sh7 + 7, 7));
        s = SoaDp4a(SwarSign4(g0, sg0 & 0xFu), xv[base_j + 0], s);
        s = SoaDp4a(SwarSign4(g1, sg0 >> 4), xv[base_j + 1], s);
        s = SoaDp4a(SwarSign4(g2, sg1 & 0xFu), xv[base_j + 2], s);
        s = SoaDp4a(SwarSign4(g3, sg1 >> 4), xv[base_j + 3], s);
    };
    step4(qs_lo, 0, 0);
    step4(qs_hi, 4, 14);
    return s;
}

template <int M>
__device__ __forceinline__ void SubblockIq3xxsGuSmem(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t *__restrict__ s_grid, const int *__restrict__ s_xq, int lane, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int base_j, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = IqParitySigns8(BfeU32(aux32, sh7, 7));
        const uint32_t sg1 = IqParitySigns8(BfeU32(aux32, sh7 + 7, 7));
        const int w0 = SwarSign4(g0, sg0 & 0xFu);
        const int w1 = SwarSign4(g1, sg0 >> 4);
        const int w2 = SwarSign4(g2, sg1 & 0xFu);
        const int w3 = SwarSign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            sumi[t] = SoaDp4a(w0, base[(base_j + 0) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w1, base[(base_j + 1) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w2, base[(base_j + 2) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w3, base[(base_j + 3) * 32], sumi[t]);
        }
    };
    step4(qs_lo, 0, 0);
    step4(qs_hi, 4, 14);
}

template <int M>
__device__ __forceinline__ void SubblockIq3xxsU4(
    uint32_t qs_lo, uint32_t qs_hi, uint32_t aux32,
    const uint32_t *__restrict__ s_grid, const int4 *__restrict__ s_xq4,
    int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step4 = [&](uint32_t qw, int u4_off, uint32_t sh7) {
        const uint32_t g0 = s_grid[qw & 0xFFu];
        const uint32_t g1 = s_grid[BfeU32(qw, 8, 8)];
        const uint32_t g2 = s_grid[BfeU32(qw, 16, 8)];
        const uint32_t g3 = s_grid[qw >> 24];
        const uint32_t sg0 = IqParitySigns8(BfeU32(aux32, sh7, 7));
        const uint32_t sg1 = IqParitySigns8(BfeU32(aux32, sh7 + 7, 7));
        const int w0 = SwarSign4(g0, sg0 & 0xFu);
        const int w1 = SwarSign4(g1, sg0 >> 4);
        const int w2 = SwarSign4(g2, sg1 & 0xFu);
        const int w3 = SwarSign4(g3, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = SoaDp4a(w0, xv.x, sumi[t]);
            sumi[t] = SoaDp4a(w1, xv.y, sumi[t]);
            sumi[t] = SoaDp4a(w2, xv.z, sumi[t]);
            sumi[t] = SoaDp4a(w3, xv.w, sumi[t]);
        }
    };
    step4(qs_lo, 0, 0);
    step4(qs_hi, 1, 14);
}

__device__ __forceinline__ int SubblockIq2xxsM1(
    uint32_t idx4, uint32_t aux32, const uint2 *__restrict__ s_grid2, const int (&xv)[8]) {
    int s = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 g = s_grid2[BfeU32(idx4, 8 * l, 8)];
        const uint32_t sg8 = IqParitySigns8(BfeU32(aux32, 7 * l, 7));
        s = SoaDp4a(SwarSign4Vsub(g.x, sg8 & 0xFu), xv[2 * l + 0], s);
        s = SoaDp4a(SwarSign4Vsub(g.y, sg8 >> 4), xv[2 * l + 1], s);
    }
    return s;
}

template <int M>
__device__ __forceinline__ void SubblockIq2xxsGuSmem(
    uint32_t idx4, uint32_t aux32, const uint2 *__restrict__ s_grid2,
    const int *__restrict__ s_xq, int lane, int (&sumi)[M]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 g = s_grid2[BfeU32(idx4, 8 * l, 8)];
        const uint32_t sg8 = IqParitySigns8(BfeU32(aux32, 7 * l, 7));
        const int w0 = SwarSign4Vsub(g.x, sg8 & 0xFu);
        const int w1 = SwarSign4Vsub(g.y, sg8 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            sumi[t] = SoaDp4a(w0, base[(2 * l + 0) * 32], sumi[t]);
            sumi[t] = SoaDp4a(w1, base[(2 * l + 1) * 32], sumi[t]);
        }
    }
}

template <int M>
__device__ __forceinline__ void SubblockIq2xxsU4(
    uint32_t idx4, uint32_t aux32, const uint2 *__restrict__ s_grid2,
    const int4 *__restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&sumi)[M]) {
    auto step2 = [&](int l_start, int u4_off) {
        const uint2 g0 = s_grid2[BfeU32(idx4, 8 * (l_start + 0), 8)];
        const uint2 g1 = s_grid2[BfeU32(idx4, 8 * (l_start + 1), 8)];
        const uint32_t sg0 = IqParitySigns8(BfeU32(aux32, 7 * (l_start + 0), 7));
        const uint32_t sg1 = IqParitySigns8(BfeU32(aux32, 7 * (l_start + 1), 7));
        const int w0 = SwarSign4Vsub(g0.x, sg0 & 0xFu);
        const int w1 = SwarSign4Vsub(g0.y, sg0 >> 4);
        const int w2 = SwarSign4Vsub(g1.x, sg1 & 0xFu);
        const int w3 = SwarSign4Vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            sumi[t] = SoaDp4a(w0, xv.x, sumi[t]);
            sumi[t] = SoaDp4a(w1, xv.y, sumi[t]);
            sumi[t] = SoaDp4a(w2, xv.z, sumi[t]);
            sumi[t] = SoaDp4a(w3, xv.w, sumi[t]);
        }
    };
    step2(0, 0);
    step2(2, 1);
}

__device__ __forceinline__ void SubblockIq2xsM1(
    uint32_t qs_lo, uint32_t qs_hi, const uint2 *__restrict__ s_grid2,
    const int (&xv)[8], int &s_lo, int &s_hi) {
    auto half_step = [&](uint32_t qw, int base_j) -> int {
        int s = 0;
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = IqParitySigns8(c0 >> 9);
        const uint32_t sg1 = IqParitySigns8(c1 >> 9);
        s = SoaDp4a(SwarSign4Vsub(g0.x, sg0 & 0xFu), xv[base_j + 0], s);
        s = SoaDp4a(SwarSign4Vsub(g0.y, sg0 >> 4), xv[base_j + 1], s);
        s = SoaDp4a(SwarSign4Vsub(g1.x, sg1 & 0xFu), xv[base_j + 2], s);
        s = SoaDp4a(SwarSign4Vsub(g1.y, sg1 >> 4), xv[base_j + 3], s);
        return s;
    };
    s_lo = half_step(qs_lo, 0);
    s_hi = half_step(qs_hi, 4);
}

template <int M>
__device__ __forceinline__ void SubblockIq2xsGuSmem(
    uint32_t qs_lo, uint32_t qs_hi, const uint2 *__restrict__ s_grid2,
    const int *__restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int base_j, int (&dst)[M]) {
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = IqParitySigns8(c0 >> 9);
        const uint32_t sg1 = IqParitySigns8(c1 >> 9);
        const int w0 = SwarSign4Vsub(g0.x, sg0 & 0xFu);
        const int w1 = SwarSign4Vsub(g0.y, sg0 >> 4);
        const int w2 = SwarSign4Vsub(g1.x, sg1 & 0xFu);
        const int w3 = SwarSign4Vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            dst[t] = SoaDp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = SoaDp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = SoaDp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = SoaDp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    half_step(qs_lo, 0, s_lo);
    half_step(qs_hi, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void SubblockIq2xsU4(
    uint32_t qs_lo, uint32_t qs_hi, const uint2 *__restrict__ s_grid2,
    const int4 *__restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](uint32_t qw, int u4_off, int (&dst)[M]) {
        const uint32_t c0 = qw & 0xFFFFu;
        const uint32_t c1 = qw >> 16;
        const uint2 g0 = s_grid2[c0 & 0x1FFu];
        const uint2 g1 = s_grid2[c1 & 0x1FFu];
        const uint32_t sg0 = IqParitySigns8(c0 >> 9);
        const uint32_t sg1 = IqParitySigns8(c1 >> 9);
        const int w0 = SwarSign4Vsub(g0.x, sg0 & 0xFu);
        const int w1 = SwarSign4Vsub(g0.y, sg0 >> 4);
        const int w2 = SwarSign4Vsub(g1.x, sg1 & 0xFu);
        const int w3 = SwarSign4Vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = SoaDp4a(w0, xv.x, dst[t]);
            dst[t] = SoaDp4a(w1, xv.y, dst[t]);
            dst[t] = SoaDp4a(w2, xv.z, dst[t]);
            dst[t] = SoaDp4a(w3, xv.w, dst[t]);
        }
    };
    half_step(qs_lo, 0, s_lo);
    half_step(qs_hi, 1, s_hi);
}

__device__ __forceinline__ void SubblockIq2sM1(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2 *__restrict__ s_grid2,
    const int (&xv)[8], int &s_lo, int &s_hi) {
    auto half_step = [&](int l0, int base_j) -> int {
        int s = 0;
        const uint32_t gidx0 = BfeU32(qs32, 8 * (l0 + 0), 8) | ((qh8 << (8 - 2 * (l0 + 0))) & 0x300u);
        const uint32_t gidx1 = BfeU32(qs32, 8 * (l0 + 1), 8) | ((qh8 << (8 - 2 * (l0 + 1))) & 0x300u);
        const uint2 g0 = s_grid2[gidx0];
        const uint2 g1 = s_grid2[gidx1];
        const uint32_t sg0 = BfeU32(sgn32, 8 * (l0 + 0), 8);
        const uint32_t sg1 = BfeU32(sgn32, 8 * (l0 + 1), 8);
        s = SoaDp4a(SwarSign4Vsub(g0.x, sg0 & 0xFu), xv[base_j + 0], s);
        s = SoaDp4a(SwarSign4Vsub(g0.y, sg0 >> 4), xv[base_j + 1], s);
        s = SoaDp4a(SwarSign4Vsub(g1.x, sg1 & 0xFu), xv[base_j + 2], s);
        s = SoaDp4a(SwarSign4Vsub(g1.y, sg1 >> 4), xv[base_j + 3], s);
        return s;
    };
    s_lo = half_step(0, 0);
    s_hi = half_step(2, 4);
}

template <int M>
__device__ __forceinline__ void SubblockIq2sGuSmem(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2 *__restrict__ s_grid2,
    const int *__restrict__ s_xq, int lane, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](int l0, int base_j, int (&dst)[M]) {
        const uint32_t gidx0 = BfeU32(qs32, 8 * (l0 + 0), 8) | ((qh8 << (8 - 2 * (l0 + 0))) & 0x300u);
        const uint32_t gidx1 = BfeU32(qs32, 8 * (l0 + 1), 8) | ((qh8 << (8 - 2 * (l0 + 1))) & 0x300u);
        const uint2 g0 = s_grid2[gidx0];
        const uint2 g1 = s_grid2[gidx1];
        const uint32_t sg0 = BfeU32(sgn32, 8 * (l0 + 0), 8);
        const uint32_t sg1 = BfeU32(sgn32, 8 * (l0 + 1), 8);
        const int w0 = SwarSign4Vsub(g0.x, sg0 & 0xFu);
        const int w1 = SwarSign4Vsub(g0.y, sg0 >> 4);
        const int w2 = SwarSign4Vsub(g1.x, sg1 & 0xFu);
        const int w3 = SwarSign4Vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            dst[t] = SoaDp4a(w0, base[(base_j + 0) * 32], dst[t]);
            dst[t] = SoaDp4a(w1, base[(base_j + 1) * 32], dst[t]);
            dst[t] = SoaDp4a(w2, base[(base_j + 2) * 32], dst[t]);
            dst[t] = SoaDp4a(w3, base[(base_j + 3) * 32], dst[t]);
        }
    };
    half_step(0, 0, s_lo);
    half_step(2, 4, s_hi);
}

template <int M>
__device__ __forceinline__ void SubblockIq2sU4(
    uint32_t qs32, uint32_t sgn32, uint32_t qh8, const uint2 *__restrict__ s_grid2,
    const int4 *__restrict__ s_xq4, int sb_idx, int sb_stride_u4, int (&s_lo)[M], int (&s_hi)[M]) {
    auto half_step = [&](int l0, int u4_off, int (&dst)[M]) {
        const uint32_t gidx0 = BfeU32(qs32, 8 * (l0 + 0), 8) | ((qh8 << (8 - 2 * (l0 + 0))) & 0x300u);
        const uint32_t gidx1 = BfeU32(qs32, 8 * (l0 + 1), 8) | ((qh8 << (8 - 2 * (l0 + 1))) & 0x300u);
        const uint2 g0 = s_grid2[gidx0];
        const uint2 g1 = s_grid2[gidx1];
        const uint32_t sg0 = BfeU32(sgn32, 8 * (l0 + 0), 8);
        const uint32_t sg1 = BfeU32(sgn32, 8 * (l0 + 1), 8);
        const int w0 = SwarSign4Vsub(g0.x, sg0 & 0xFu);
        const int w1 = SwarSign4Vsub(g0.y, sg0 >> 4);
        const int w2 = SwarSign4Vsub(g1.x, sg1 & 0xFu);
        const int w3 = SwarSign4Vsub(g1.y, sg1 >> 4);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 xv = s_xq4[t * sb_stride_u4 + sb_idx * 2 + u4_off];
            dst[t] = SoaDp4a(w0, xv.x, dst[t]);
            dst[t] = SoaDp4a(w1, xv.y, dst[t]);
            dst[t] = SoaDp4a(w2, xv.z, dst[t]);
            dst[t] = SoaDp4a(w3, xv.w, dst[t]);
        }
    };
    half_step(0, 0, s_lo);
    half_step(2, 1, s_hi);
}

__device__ __forceinline__ void SubblockIq1mM1(
    uint32_t idx32, uint32_t qh16, const uint2 *__restrict__ s_grid2,
    const int (&xv)[8], int &s0, int &s1, int &o0, int &o1) {
    s0 = 0; s1 = 0; o0 = 0; o1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t high = BfeU32(qh16, 4 * i, 4);
        const uint32_t gidx = BfeU32(idx32, 8 * i, 8) | ((high & 7u) << 8);
        const uint2 gv = s_grid2[gidx];
        const int x0 = xv[2 * i + 0];
        const int x1 = xv[2 * i + 1];
        const int sumX = SoaDp4a(0x01010101, x1, SoaDp4a(0x01010101, x0, 0));
        const int dX = (high & 8u) ? -sumX : sumX;
        if (i < 2) {
            s0 = SoaDp4a(int(gv.x), x0, s0);
            s0 = SoaDp4a(int(gv.y), x1, s0);
            o0 += dX;
        } else {
            s1 = SoaDp4a(int(gv.x), x0, s1);
            s1 = SoaDp4a(int(gv.y), x1, s1);
            o1 += dX;
        }
    }
}

template <int M>
__device__ __forceinline__ void SubblockIq1mGuSmem(
    uint32_t idx32, uint32_t qh16, const uint2 *__restrict__ s_grid2,
    const int *__restrict__ s_xq, int lane,
    int (&s0)[M], int (&s1)[M], int (&o0)[M], int (&o1)[M]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t high = BfeU32(qh16, 4 * i, 4);
        const uint32_t gidx = BfeU32(idx32, 8 * i, 8) | ((high & 7u) << 8);
        const uint2 gv = s_grid2[gidx];
        const int w0 = int(gv.x), w1 = int(gv.y);
        const bool neg = (high & 8u) != 0u;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *base = s_xq + t * 512 + lane;
            const int x0 = base[(2 * i + 0) * 32];
            const int x1 = base[(2 * i + 1) * 32];
            const int sumX = SoaDp4a(0x01010101, x1, SoaDp4a(0x01010101, x0, 0));
            const int dX = neg ? -sumX : sumX;
            if (i < 2) {
                s0[t] = SoaDp4a(w0, x0, s0[t]);
                s0[t] = SoaDp4a(w1, x1, s0[t]);
                o0[t] += dX;
            } else {
                s1[t] = SoaDp4a(w0, x0, s1[t]);
                s1[t] = SoaDp4a(w1, x1, s1[t]);
                o1[t] += dX;
            }
        }
    }
}

// ============================================================================
// 4. TILE PAIR EVALUATORS (GU M=1, GU M=2..8, DN LOAD & EVAL M=1..8)
//    Exact FastLLM FP32 scale formulas (zero integer truncation error!).
// ============================================================================
template <int T>
struct RawBlock {
    uint4 qv;
    uint2 sv;
    uint16_t qh;
    uint16_t sc;
    uint16_t dv;
};

template <>
struct RawBlock<kTypeQ4K> {
    uint4 q0;
    uint4 q1;
    uint32_t dm;
    uint16_t sc_lo;
    uint8_t sc_hi;
};

template <int T>
__device__ __forceinline__ RawBlock<T> LoadGuRaw(
    const typename MoeSoaTraits<T>::GuTile *Tile, int lr, int lane) {
    RawBlock<T> r{};
    const int ti = lr * 32 + lane;
    if constexpr (T == kTypeQ4K) {
        r.q0 = __ldcs(Tile->qs0 + ti);
        r.q1 = __ldcs(Tile->qs1 + ti);
        r.sc_lo = __ldcs(Tile->sc_lo + ti);
        r.sc_hi = __ldcs(Tile->sc_hi + ti);
        r.dm = (lane < 8) ? __ldcs(Tile->dm + lr * 8 + lane) : 0u;
    } else {
        if constexpr (T != kTypeIQ1M) {
            r.dv = (lane < 8) ? __ldcs(Tile->d + lr * 8 + lane) : 0;
        }
        if constexpr (T == kTypeIQ3S) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + ti);
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->signs) + ti);
            r.qh = __ldcs(Tile->qh + ti);
            r.sc = __ldcs(Tile->scales + ti);
        } else if constexpr (T == kTypeIQ3XXS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + ti);
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->ss) + ti);
        } else if constexpr (T == kTypeIQ2XXS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + ti);
        } else if constexpr (T == kTypeIQ2XS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + ti);
            r.sc = __ldcs(Tile->scales + ti);
        } else if constexpr (T == kTypeIQ1M) {
            const uint2 qs2 = __ldcs(reinterpret_cast<const uint2 *>(Tile->qs) + ti);
            r.qv.x = qs2.x;
            r.qv.y = qs2.y;
            r.sv.x = __ldcs(Tile->qh + ti);
            r.sc = __ldcs(Tile->sc + ti);
        } else {
            const uint2 qs2 = __ldcs(reinterpret_cast<const uint2 *>(Tile->qs) + ti);
            r.qv.x = qs2.x;
            r.qv.y = qs2.y;
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->signs) + ti);
            r.qh = __ldcs(Tile->qh + ti);
            r.sc = __ldcs(Tile->scales + ti);
        }
    }
    return r;
}

template <int T>
__device__ __forceinline__ float EvalGuRawM1(
    const RawBlock<T> &r, int sb, const uint32_t *__restrict__ s_grid,
    const int (&rx0)[8], const int (&rx1)[8], float rdx0, float rdx1,
    float rsx0 = 0.0f, float rsx1 = 0.0f) {
    if constexpr (T == kTypeQ4K) {
        const uint32_t dm_bits = __shfl_sync(0xffffffffu, r.dm, sb);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_bits));
        const uint32_t p = uint32_t(r.sc_lo) | (uint32_t(r.sc_hi) << 16);
        const float sc0 = float(p & 63u), m0 = float((p >> 6) & 63u);
        const float sc1 = float((p >> 12) & 63u), m1 = float((p >> 18) & 63u);
        int s0 = 0, s1 = 0;
        s0 = SoaDp4a(int(r.q0.x & 0x0F0F0F0Fu), rx0[0], s0);
        s0 = SoaDp4a(int(r.q0.y & 0x0F0F0F0Fu), rx0[1], s0);
        s0 = SoaDp4a(int(r.q0.z & 0x0F0F0F0Fu), rx0[2], s0);
        s0 = SoaDp4a(int(r.q0.w & 0x0F0F0F0Fu), rx0[3], s0);
        s0 = SoaDp4a(int(r.q1.x & 0x0F0F0F0Fu), rx0[4], s0);
        s0 = SoaDp4a(int(r.q1.y & 0x0F0F0F0Fu), rx0[5], s0);
        s0 = SoaDp4a(int(r.q1.z & 0x0F0F0F0Fu), rx0[6], s0);
        s0 = SoaDp4a(int(r.q1.w & 0x0F0F0F0Fu), rx0[7], s0);
        s1 = SoaDp4a(int((r.q0.x >> 4) & 0x0F0F0F0Fu), rx1[0], s1);
        s1 = SoaDp4a(int((r.q0.y >> 4) & 0x0F0F0F0Fu), rx1[1], s1);
        s1 = SoaDp4a(int((r.q0.z >> 4) & 0x0F0F0F0Fu), rx1[2], s1);
        s1 = SoaDp4a(int((r.q0.w >> 4) & 0x0F0F0F0Fu), rx1[3], s1);
        s1 = SoaDp4a(int((r.q1.x >> 4) & 0x0F0F0F0Fu), rx1[4], s1);
        s1 = SoaDp4a(int((r.q1.y >> 4) & 0x0F0F0F0Fu), rx1[5], s1);
        s1 = SoaDp4a(int((r.q1.z >> 4) & 0x0F0F0F0Fu), rx1[6], s1);
        s1 = SoaDp4a(int((r.q1.w >> 4) & 0x0F0F0F0Fu), rx1[7], s1);
        return fmaf(dmf.x, sc0 * rdx0 * float(s0) + sc1 * rdx1 * float(s1),
                    -dmf.y * (m0 * rsx0 + m1 * rsx1));
    } else if constexpr (T == kTypeIQ1M) {
        const uint32_t n0 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 0);
        const uint32_t n1 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 1);
        const uint32_t n2 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 2);
        const uint32_t n3 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 3);
        const uint16_t d_bits = uint16_t(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
        const float d_sb = __half2float(__ushort_as_half(d_bits));
        const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
        int s00, s01, o00, o01, s10, s11, o10, o11;
        SubblockIq1mM1(r.qv.x, r.sv.x & 0xFFFFu, g2, rx0, s00, s01, o00, o01);
        SubblockIq1mM1(r.qv.y, r.sv.x >> 16,     g2, rx1, s10, s11, o10, o11);
        const int sc0 = int(r.sc & 63u), sc1 = int((r.sc >> 6) & 63u);
        const float v0 = (float(s00) + 0.125f * float(o00)) * float(2 * (sc0 & 7) + 1) +
                         (float(s01) + 0.125f * float(o01)) * float(2 * (sc0 >> 3) + 1);
        const float v1 = (float(s10) + 0.125f * float(o10)) * float(2 * (sc1 & 7) + 1) +
                         (float(s11) + 0.125f * float(o11)) * float(2 * (sc1 >> 3) + 1);
        return d_sb * (rdx0 * v0 + rdx1 * v1);
    } else {
        const float d_sb = __half2float(__ushort_as_half(uint16_t(__shfl_sync(0xffffffffu, int(r.dv), sb))));
        if constexpr (T == kTypeIQ3S) {
            const uint8_t sc = uint8_t(r.sc);
            const int s0 = SubblockIq3sM1(r.qv.x, r.qv.y, r.sv.x, r.qh & 0xFFu, s_grid, rx0);
            const int s1 = SubblockIq3sM1(r.qv.z, r.qv.w, r.sv.y, r.qh >> 8, s_grid, rx1);
            return d_sb * (float(1 + 2 * int(sc & 0xFu)) * rdx0 * float(s0) +
                           float(1 + 2 * int(sc >> 4)) * rdx1 * float(s1));
        } else if constexpr (T == kTypeIQ3XXS) {
            const int s0 = SubblockIq3xxsM1(r.qv.x, r.qv.y, r.sv.x, s_grid, rx0);
            const int s1 = SubblockIq3xxsM1(r.qv.z, r.qv.w, r.sv.y, s_grid, rx1);
            return d_sb * 0.25f * (float(1 + 2 * int(r.sv.x >> 28)) * rdx0 * float(s0) +
                                   float(1 + 2 * int(r.sv.y >> 28)) * rdx1 * float(s1));
        } else if constexpr (T == kTypeIQ2XXS) {
            const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
            const int s0 = SubblockIq2xxsM1(r.qv.x, r.qv.y, g2, rx0);
            const int s1 = SubblockIq2xxsM1(r.qv.z, r.qv.w, g2, rx1);
            const float ls0 = float(int(r.qv.y >> 27) | 1);
            const float ls1 = float(int(r.qv.w >> 27) | 1);
            return d_sb * 0.125f * (rdx0 * ls0 * float(s0) + rdx1 * ls1 * float(s1));
        } else if constexpr (T == kTypeIQ2XS) {
            const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
            int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
            SubblockIq2xsM1(r.qv.x, r.qv.y, g2, rx0, s0_lo, s0_hi);
            SubblockIq2xsM1(r.qv.z, r.qv.w, g2, rx1, s1_lo, s1_hi);
            const int sc0 = int(r.sc & 0xFFu), sc1 = int(r.sc >> 8);
            const int q0 = s0_lo * (2 * (sc0 & 0xF) + 1) + s0_hi * (2 * (sc0 >> 4) + 1);
            const int q1 = s1_lo * (2 * (sc1 & 0xF) + 1) + s1_hi * (2 * (sc1 >> 4) + 1);
            return d_sb * 0.125f * (rdx0 * float(q0) + rdx1 * float(q1));
        } else {
            const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
            int s0_lo = 0, s0_hi = 0, s1_lo = 0, s1_hi = 0;
            SubblockIq2sM1(r.qv.x, r.sv.x, r.qh & 0xFFu, g2, rx0, s0_lo, s0_hi);
            SubblockIq2sM1(r.qv.y, r.sv.y, r.qh >> 8, g2, rx1, s1_lo, s1_hi);
            const int sc0 = int(r.sc & 0xFFu), sc1 = int(r.sc >> 8);
            const int q0 = s0_lo * (2 * (sc0 & 0xF) + 1) + s0_hi * (2 * (sc0 >> 4) + 1);
            const int q1 = s1_lo * (2 * (sc1 & 0xF) + 1) + s1_hi * (2 * (sc1 >> 4) + 1);
            return d_sb * 0.125f * (rdx0 * float(q0) + rdx1 * float(q1));
        }
    }
}

template <int T, int M>
__device__ __forceinline__ void EvalGuRawSmem(
    const RawBlock<T> &r, int lane, int sb, int b0, int b1,
    const uint32_t *__restrict__ s_grid, const int *__restrict__ s_xq, const half *__restrict__ s_dx,
    int dx_stride, float (&out)[M], const half *__restrict__ s_sx = nullptr) {
    if constexpr (T == kTypeQ4K) {
        const uint32_t dm_bits = __shfl_sync(0xffffffffu, r.dm, sb);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_bits));
        const uint32_t p = uint32_t(r.sc_lo) | (uint32_t(r.sc_hi) << 16);
        const float sc0 = float(p & 63u), m0 = float((p >> 6) & 63u);
        const float sc1 = float((p >> 12) & 63u), m1 = float((p >> 18) & 63u);
        const int l0 = int(r.q0.x & 0x0F0F0F0Fu), l1 = int(r.q0.y & 0x0F0F0F0Fu);
        const int l2 = int(r.q0.z & 0x0F0F0F0Fu), l3 = int(r.q0.w & 0x0F0F0F0Fu);
        const int l4 = int(r.q1.x & 0x0F0F0F0Fu), l5 = int(r.q1.y & 0x0F0F0F0Fu);
        const int l6 = int(r.q1.z & 0x0F0F0F0Fu), l7 = int(r.q1.w & 0x0F0F0F0Fu);
        const int h0 = int((r.q0.x >> 4) & 0x0F0F0F0Fu), h1 = int((r.q0.y >> 4) & 0x0F0F0F0Fu);
        const int h2 = int((r.q0.z >> 4) & 0x0F0F0F0Fu), h3 = int((r.q0.w >> 4) & 0x0F0F0F0Fu);
        const int h4 = int((r.q1.x >> 4) & 0x0F0F0F0Fu), h5 = int((r.q1.y >> 4) & 0x0F0F0F0Fu);
        const int h6 = int((r.q1.z >> 4) & 0x0F0F0F0Fu), h7 = int((r.q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int *p0 = s_xq + (t * 2) * 256 + lane;
            const int *p1 = s_xq + (t * 2 + 1) * 256 + lane;
            int s0 = 0, s1 = 0;
            s0 = SoaDp4a(l0, p0[0 * 32], s0); s0 = SoaDp4a(l1, p0[1 * 32], s0);
            s0 = SoaDp4a(l2, p0[2 * 32], s0); s0 = SoaDp4a(l3, p0[3 * 32], s0);
            s0 = SoaDp4a(l4, p0[4 * 32], s0); s0 = SoaDp4a(l5, p0[5 * 32], s0);
            s0 = SoaDp4a(l6, p0[6 * 32], s0); s0 = SoaDp4a(l7, p0[7 * 32], s0);
            s1 = SoaDp4a(h0, p1[0 * 32], s1); s1 = SoaDp4a(h1, p1[1 * 32], s1);
            s1 = SoaDp4a(h2, p1[2 * 32], s1); s1 = SoaDp4a(h3, p1[3 * 32], s1);
            s1 = SoaDp4a(h4, p1[4 * 32], s1); s1 = SoaDp4a(h5, p1[5 * 32], s1);
            s1 = SoaDp4a(h6, p1[6 * 32], s1); s1 = SoaDp4a(h7, p1[7 * 32], s1);
            const float dx0 = __half2float(s_dx[t * dx_stride + b0]);
            const float dx1 = __half2float(s_dx[t * dx_stride + b1]);
            const float sx0 = __half2float(s_sx[t * dx_stride + b0]);
            const float sx1 = __half2float(s_sx[t * dx_stride + b1]);
            out[t] = fmaf(dmf.x, sc0 * dx0 * float(s0) + sc1 * dx1 * float(s1),
                          -dmf.y * (m0 * sx0 + m1 * sx1));
        }
        return;
    } else if constexpr (T == kTypeIQ1M) {
        const uint32_t n0 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 0);
        const uint32_t n1 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 1);
        const uint32_t n2 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 2);
        const uint32_t n3 = __shfl_sync(0xffffffffu, uint32_t(r.sc) >> 12, sb * 4 + 3);
        const uint16_t d_bits = uint16_t(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
        const float d_sb = __half2float(__ushort_as_half(d_bits));
        const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
        const int sc0 = int(r.sc & 63u), sc1 = int((r.sc >> 6) & 63u);
        const float f00 = float(2 * (sc0 & 7) + 1), f01 = float(2 * (sc0 >> 3) + 1);
        const float f10 = float(2 * (sc1 & 7) + 1), f11 = float(2 * (sc1 >> 3) + 1);
        {
            int s0[M] = {}, s1[M] = {}, o0[M] = {}, o1[M] = {};
            SubblockIq1mGuSmem<M>(r.qv.x, r.sv.x & 0xFFFFu, g2, s_xq, lane, s0, s1, o0, o1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float v0 = (float(s0[t]) + 0.125f * float(o0[t])) * f00 +
                                 (float(s1[t]) + 0.125f * float(o1[t])) * f01;
                out[t] = d_sb * __half2float(s_dx[t * dx_stride + b0]) * v0;
            }
        }
        {
            int s0[M] = {}, s1[M] = {}, o0[M] = {}, o1[M] = {};
            SubblockIq1mGuSmem<M>(r.qv.y, r.sv.x >> 16, g2, s_xq + 256, lane, s0, s1, o0, o1);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float v1 = (float(s0[t]) + 0.125f * float(o0[t])) * f10 +
                                 (float(s1[t]) + 0.125f * float(o1[t])) * f11;
                out[t] += d_sb * __half2float(s_dx[t * dx_stride + b1]) * v1;
            }
        }
        return;
    } else {
        const float d_sb = __half2float(__ushort_as_half(uint16_t(__shfl_sync(0xffffffffu, int(r.dv), sb))));
        if constexpr (T == kTypeIQ3S || T == kTypeIQ3XXS || T == kTypeIQ2XXS) {
            float dw0, dw1;
            int s0[M] = {}, s1[M] = {};
            if constexpr (T == kTypeIQ3S) {
                const uint8_t sc = uint8_t(r.sc);
                dw0 = d_sb * float(1 + 2 * int(sc & 0xFu));
                dw1 = d_sb * float(1 + 2 * int(sc >> 4));
                SubblockIq3sGuSmem<M>(r.qv.x, r.qv.y, r.sv.x, r.qh & 0xFFu, s_grid, s_xq, lane, s0);
                SubblockIq3sGuSmem<M>(r.qv.z, r.qv.w, r.sv.y, r.qh >> 8, s_grid, s_xq + 256, lane, s1);
            } else if constexpr (T == kTypeIQ3XXS) {
                dw0 = d_sb * 0.25f * float(1 + 2 * int(r.sv.x >> 28));
                dw1 = d_sb * 0.25f * float(1 + 2 * int(r.sv.y >> 28));
                SubblockIq3xxsGuSmem<M>(r.qv.x, r.qv.y, r.sv.x, s_grid, s_xq, lane, s0);
                SubblockIq3xxsGuSmem<M>(r.qv.z, r.qv.w, r.sv.y, s_grid, s_xq + 256, lane, s1);
            } else {
                const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
                dw0 = d_sb * 0.125f * float(int(r.qv.y >> 27) | 1);
                dw1 = d_sb * 0.125f * float(int(r.qv.w >> 27) | 1);
                SubblockIq2xxsGuSmem<M>(r.qv.x, r.qv.y, g2, s_xq, lane, s0);
                SubblockIq2xxsGuSmem<M>(r.qv.z, r.qv.w, g2, s_xq + 256, lane, s1);
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = dw0 * __half2float(s_dx[t * dx_stride + b0]) * float(s0[t]) +
                         dw1 * __half2float(s_dx[t * dx_stride + b1]) * float(s1[t]);
            }
        } else {
            const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
            const int sc0 = int(r.sc & 0xFFu), sc1 = int(r.sc >> 8);
            const int ls00 = 2 * (sc0 & 0xF) + 1, ls01 = 2 * (sc0 >> 4) + 1;
            const int ls10 = 2 * (sc1 & 0xF) + 1, ls11 = 2 * (sc1 >> 4) + 1;
            const float d8 = d_sb * 0.125f;
            if constexpr (T == kTypeIQ2XS) {
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2xsGuSmem<M>(r.qv.x, r.qv.y, g2, s_xq, lane, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] = d8 * __half2float(s_dx[t * dx_stride + b0]) * float(slo[t] * ls00 + shi[t] * ls01);
                    }
                }
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2xsGuSmem<M>(r.qv.z, r.qv.w, g2, s_xq + 256, lane, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] += d8 * __half2float(s_dx[t * dx_stride + b1]) * float(slo[t] * ls10 + shi[t] * ls11);
                    }
                }
            } else {
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2sGuSmem<M>(r.qv.x, r.sv.x, r.qh & 0xFFu, g2, s_xq, lane, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] = d8 * __half2float(s_dx[t * dx_stride + b0]) * float(slo[t] * ls00 + shi[t] * ls01);
                    }
                }
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2sGuSmem<M>(r.qv.y, r.sv.y, r.qh >> 8, g2, s_xq + 256, lane, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] += d8 * __half2float(s_dx[t * dx_stride + b1]) * float(slo[t] * ls10 + shi[t] * ls11);
                    }
                }
            }
        }
    }
}

template <int T>
struct DnRaw {
    uint4 qv;
    uint2 sv;
    uint16_t qh;
    uint16_t sc;
    uint16_t dv;
};

template <>
struct DnRaw<kTypeQ4K> {
    uint4 q0;
    uint4 q1;
    uint32_t dm;
    uint16_t sc_lo;
    uint8_t sc_hi;
};

template <int T>
__device__ __forceinline__ DnRaw<T> LoadDnRaw(
    const typename MoeSoaTraits<T>::DnTile *Tile, int lr64, const void *d_ptr, int d_off) {
    DnRaw<T> r{};
    if constexpr (T == kTypeQ4K) {
        r.dm = __ldcs(static_cast<const uint32_t *>(d_ptr) + d_off);
        r.q0 = __ldcs(Tile->qs0 + lr64);
        r.q1 = __ldcs(Tile->qs1 + lr64);
        r.sc_lo = __ldcs(Tile->sc_lo + lr64);
        r.sc_hi = __ldcs(Tile->sc_hi + lr64);
    } else {
        r.dv = __ldcs(static_cast<const uint16_t *>(d_ptr) + d_off);
        if constexpr (T == kTypeIQ3S) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + lr64);
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->signs) + lr64);
            r.qh = __ldcs(Tile->qh + lr64);
            r.sc = __ldcs(Tile->scales + lr64);
        } else if constexpr (T == kTypeIQ3XXS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + lr64);
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->ss) + lr64);
        } else if constexpr (T == kTypeIQ2XXS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + lr64);
        } else if constexpr (T == kTypeIQ2XS) {
            r.qv = __ldcs(reinterpret_cast<const uint4 *>(Tile->qs) + lr64);
            r.sc = __ldcs(Tile->scales + lr64);
        } else {
            r.sv = __ldcs(reinterpret_cast<const uint2 *>(Tile->signs) + lr64);
            const uint2 qs2 = __ldcs(reinterpret_cast<const uint2 *>(Tile->qs) + lr64);
            r.qv.x = qs2.x;
            r.qv.y = qs2.y;
            r.qh = __ldcs(Tile->qh + lr64);
            r.sc = __ldcs(Tile->scales + lr64);
        }
    }
    return r;
}

template <int T, int M>
__device__ __forceinline__ void EvalDnRaw(
    const DnRaw<T> &r, const uint32_t *__restrict__ s_grid,
    const int4 *__restrict__ s_xq4, const float *__restrict__ s_dx,
    int b0, int b1, int sb_stride_u4, int dx_stride, float (&out)[M],
    const float *__restrict__ s_hs = nullptr) {
    if constexpr (T == kTypeQ4K) {
        const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&r.dm));
        const uint32_t p = uint32_t(r.sc_lo) | (uint32_t(r.sc_hi) << 16);
        const float sc0 = float(p & 63u), m0 = float((p >> 6) & 63u);
        const float sc1 = float((p >> 12) & 63u), m1 = float((p >> 18) & 63u);
        const int l0 = int(r.q0.x & 0x0F0F0F0Fu), l1 = int(r.q0.y & 0x0F0F0F0Fu);
        const int l2 = int(r.q0.z & 0x0F0F0F0Fu), l3 = int(r.q0.w & 0x0F0F0F0Fu);
        const int l4 = int(r.q1.x & 0x0F0F0F0Fu), l5 = int(r.q1.y & 0x0F0F0F0Fu);
        const int l6 = int(r.q1.z & 0x0F0F0F0Fu), l7 = int(r.q1.w & 0x0F0F0F0Fu);
        const int h0 = int((r.q0.x >> 4) & 0x0F0F0F0Fu), h1 = int((r.q0.y >> 4) & 0x0F0F0F0Fu);
        const int h2 = int((r.q0.z >> 4) & 0x0F0F0F0Fu), h3 = int((r.q0.w >> 4) & 0x0F0F0F0Fu);
        const int h4 = int((r.q1.x >> 4) & 0x0F0F0F0Fu), h5 = int((r.q1.y >> 4) & 0x0F0F0F0Fu);
        const int h6 = int((r.q1.z >> 4) & 0x0F0F0F0Fu), h7 = int((r.q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int4 x0a = s_xq4[t * sb_stride_u4 + b0 * 2 + 0];
            const int4 x0b = s_xq4[t * sb_stride_u4 + b0 * 2 + 1];
            const int4 x1a = s_xq4[t * sb_stride_u4 + b1 * 2 + 0];
            const int4 x1b = s_xq4[t * sb_stride_u4 + b1 * 2 + 1];
            int s0 = 0, s1 = 0;
            s0 = SoaDp4a(l0, x0a.x, s0); s0 = SoaDp4a(l1, x0a.y, s0);
            s0 = SoaDp4a(l2, x0a.z, s0); s0 = SoaDp4a(l3, x0a.w, s0);
            s0 = SoaDp4a(l4, x0b.x, s0); s0 = SoaDp4a(l5, x0b.y, s0);
            s0 = SoaDp4a(l6, x0b.z, s0); s0 = SoaDp4a(l7, x0b.w, s0);
            s1 = SoaDp4a(h0, x1a.x, s1); s1 = SoaDp4a(h1, x1a.y, s1);
            s1 = SoaDp4a(h2, x1a.z, s1); s1 = SoaDp4a(h3, x1a.w, s1);
            s1 = SoaDp4a(h4, x1b.x, s1); s1 = SoaDp4a(h5, x1b.y, s1);
            s1 = SoaDp4a(h6, x1b.z, s1); s1 = SoaDp4a(h7, x1b.w, s1);
            out[t] = fmaf(dmf.x,
                          sc0 * s_dx[t * dx_stride + b0] * float(s0) +
                          sc1 * s_dx[t * dx_stride + b1] * float(s1),
                          -dmf.y * (m0 * s_hs[t * dx_stride + b0] +
                                    m1 * s_hs[t * dx_stride + b1]));
        }
        return;
    } else {
        const float d_sb = __half2float(__ushort_as_half(r.dv));
        if constexpr (T == kTypeIQ3S || T == kTypeIQ3XXS || T == kTypeIQ2XXS) {
            float dw0, dw1;
            int s0[M] = {}, s1[M] = {};
            if constexpr (T == kTypeIQ3S) {
                const uint8_t sc = uint8_t(r.sc);
                dw0 = d_sb * float(1 + 2 * int(sc & 0xFu));
                dw1 = d_sb * float(1 + 2 * int(sc >> 4));
                SubblockIq3sU4<M>(r.qv.x, r.qv.y, r.sv.x, r.qh & 0xFFu, s_grid, s_xq4, b0, sb_stride_u4, s0);
                SubblockIq3sU4<M>(r.qv.z, r.qv.w, r.sv.y, r.qh >> 8, s_grid, s_xq4, b1, sb_stride_u4, s1);
            } else if constexpr (T == kTypeIQ3XXS) {
                dw0 = d_sb * 0.25f * float(1 + 2 * int(r.sv.x >> 28));
                dw1 = d_sb * 0.25f * float(1 + 2 * int(r.sv.y >> 28));
                SubblockIq3xxsU4<M>(r.qv.x, r.qv.y, r.sv.x, s_grid, s_xq4, b0, sb_stride_u4, s0);
                SubblockIq3xxsU4<M>(r.qv.z, r.qv.w, r.sv.y, s_grid, s_xq4, b1, sb_stride_u4, s1);
            } else {
                const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
                dw0 = d_sb * 0.125f * float(int(r.qv.y >> 27) | 1);
                dw1 = d_sb * 0.125f * float(int(r.qv.w >> 27) | 1);
                SubblockIq2xxsU4<M>(r.qv.x, r.qv.y, g2, s_xq4, b0, sb_stride_u4, s0);
                SubblockIq2xxsU4<M>(r.qv.z, r.qv.w, g2, s_xq4, b1, sb_stride_u4, s1);
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                out[t] = dw0 * s_dx[t * dx_stride + b0] * float(s0[t]) +
                         dw1 * s_dx[t * dx_stride + b1] * float(s1[t]);
            }
        } else {
            const uint2 *g2 = reinterpret_cast<const uint2 *>(s_grid);
            const int sc0 = int(r.sc & 0xFFu), sc1 = int(r.sc >> 8);
            const int ls00 = 2 * (sc0 & 0xF) + 1, ls01 = 2 * (sc0 >> 4) + 1;
            const int ls10 = 2 * (sc1 & 0xF) + 1, ls11 = 2 * (sc1 >> 4) + 1;
            const float d8 = d_sb * 0.125f;
            if constexpr (T == kTypeIQ2XS) {
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2xsU4<M>(r.qv.x, r.qv.y, g2, s_xq4, b0, sb_stride_u4, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] = d8 * s_dx[t * dx_stride + b0] * float(slo[t] * ls00 + shi[t] * ls01);
                    }
                }
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2xsU4<M>(r.qv.z, r.qv.w, g2, s_xq4, b1, sb_stride_u4, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] += d8 * s_dx[t * dx_stride + b1] * float(slo[t] * ls10 + shi[t] * ls11);
                    }
                }
            } else {
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2sU4<M>(r.qv.x, r.sv.x, r.qh & 0xFFu, g2, s_xq4, b0, sb_stride_u4, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] = d8 * s_dx[t * dx_stride + b0] * float(slo[t] * ls00 + shi[t] * ls01);
                    }
                }
                {
                    int slo[M] = {}, shi[M] = {};
                    SubblockIq2sU4<M>(r.qv.y, r.sv.y, r.qh >> 8, g2, s_xq4, b1, sb_stride_u4, slo, shi);
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        out[t] += d8 * s_dx[t * dx_stride + b1] * float(slo[t] * ls10 + shi[t] * ls11);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t PackQ4KPairScaleMin(const uint8_t *sc12, int pair) {
    auto get_sm = [&](int kc, uint32_t &sc, uint32_t &mn) {
        if (kc < 4) {
            sc = uint32_t(sc12[kc] & 63u);
            mn = uint32_t(sc12[kc + 4] & 63u);
        } else {
            sc = uint32_t((sc12[kc + 4] & 15u) | ((sc12[kc - 4] >> 6) << 4));
            mn = uint32_t((sc12[kc + 4] >> 4) | ((sc12[kc] >> 6) << 4));
        }
    };
    uint32_t sc0, m0, sc1, m1;
    get_sm(pair * 2, sc0, m0);
    get_sm(pair * 2 + 1, sc1, m1);
    return sc0 | (m0 << 6) | (sc1 << 12) | (m1 << 18);
}

// ============================================================================
// 5. GPU STREAMING IN-PLACE REPACK KERNELS (AoS -> Tile-Local SoA, 0 B padding)
//    Note: FastLLM stores gate (rows 0..511) and up (rows 512..1023) contiguously
//    inside each expert's gateup buffer, and down (2048x512) in a separate buffer.
// ============================================================================
template <int T>
__global__ void __launch_bounds__(256) RepackExpertGateUpKernel(
    const uint8_t *__restrict__ src_gateup,
    uint8_t *__restrict__ dst_gateup) {
    constexpr size_t kBlkBytes = MoeSoaTraits<T>::kBlkBytes;
    constexpr size_t kRowBytes = kNbGU * kBlkBytes;
    constexpr size_t kHalfBytes = size_t(kDFf) * kRowBytes;
    using TileT = typename MoeSoaTraits<T>::GuTile;

    const int tile_idx = int(blockIdx.x); // 0..63
    const int s8 = tile_idx >> 3;
    const int in_s8 = tile_idx & 7;
    const bool is_up = (in_s8 >= 4);
    const int r0 = s8 * 64 + (in_s8 & 3) * 16;

    const uint8_t *src_mat = src_gateup + (is_up ? kHalfBytes : 0u);
    TileT *dst = reinterpret_cast<TileT *>(dst_gateup) + tile_idx;

    auto ld_u32 = [](const uint8_t *p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };

    const int tid = int(threadIdx.x);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 256;
        const int lr = idx >> 5;
        const int lane = idx & 31;
        const int sb = lane >> 2;
        const int pair = lane & 3;
        const uint8_t *blk = src_mat + size_t(r0 + lr) * kRowBytes + size_t(sb) * kBlkBytes;

        if constexpr (T == kTypeIQ3S || T == kTypeIQ3XXS || T == kTypeIQ2XXS || T == kTypeIQ2XS) {
            const uint8_t *qs_p = blk + 2 + pair * 16;
            reinterpret_cast<uint4 *>(dst->qs)[idx] = make_uint4(
                ld_u32(qs_p + 0), ld_u32(qs_p + 4), ld_u32(qs_p + 8), ld_u32(qs_p + 12));
        }
        if constexpr (T == kTypeIQ3S) {
            const uint8_t *sg_p = blk + 74 + pair * 8;
            reinterpret_cast<uint2 *>(dst->signs)[idx] = make_uint2(ld_u32(sg_p), ld_u32(sg_p + 4));
            const uint8_t *qh_p = blk + 66 + pair * 2;
            dst->qh[idx] = uint16_t(qh_p[0]) | (uint16_t(qh_p[1]) << 8);
            dst->scales[idx] = blk[106 + pair];
        } else if constexpr (T == kTypeIQ3XXS) {
            const uint8_t *ss_p = blk + 66 + pair * 8;
            reinterpret_cast<uint2 *>(dst->ss)[idx] = make_uint2(ld_u32(ss_p), ld_u32(ss_p + 4));
        } else if constexpr (T == kTypeIQ2XS) {
            const uint8_t *sc_p = blk + 66 + pair * 2;
            dst->scales[idx] = uint16_t(sc_p[0]) | (uint16_t(sc_p[1]) << 8);
        } else if constexpr (T == kTypeIQ2S) {
            const uint8_t *qs_p = blk + 2 + pair * 8;
            const uint8_t *sg_p = blk + 34 + pair * 8;
            const uint8_t *qh_p = blk + 66 + pair * 2;
            const uint8_t *sc_p = blk + 74 + pair * 2;
            reinterpret_cast<uint2 *>(dst->qs)[idx] = make_uint2(ld_u32(qs_p), ld_u32(qs_p + 4));
            reinterpret_cast<uint2 *>(dst->signs)[idx] = make_uint2(ld_u32(sg_p), ld_u32(sg_p + 4));
            dst->qh[idx] = uint16_t(qh_p[0]) | (uint16_t(qh_p[1]) << 8);
            dst->scales[idx] = uint16_t(sc_p[0]) | (uint16_t(sc_p[1]) << 8);
        } else if constexpr (T == kTypeIQ1M) {
            const uint8_t *qs_p = blk + pair * 8;
            const uint8_t *qh_p = blk + 32 + pair * 4;
            const uint8_t *sc_p = blk + 48 + pair * 2;
            reinterpret_cast<uint2 *>(dst->qs)[idx] = make_uint2(ld_u32(qs_p), ld_u32(qs_p + 4));
            dst->qh[idx] = ld_u32(qh_p);
            dst->sc[idx] = uint16_t(sc_p[0]) | (uint16_t(sc_p[1]) << 8);
        } else if constexpr (T == kTypeQ4K) {
            const uint8_t *qs_p = blk + 16 + pair * 32;
            dst->qs0[idx] = make_uint4(ld_u32(qs_p + 0), ld_u32(qs_p + 4), ld_u32(qs_p + 8), ld_u32(qs_p + 12));
            dst->qs1[idx] = make_uint4(ld_u32(qs_p + 16), ld_u32(qs_p + 20), ld_u32(qs_p + 24), ld_u32(qs_p + 28));
            const uint32_t packed = PackQ4KPairScaleMin(blk + 4, pair);
            dst->sc_lo[idx] = uint16_t(packed & 0xFFFFu);
            dst->sc_hi[idx] = uint8_t(packed >> 16);
            if (pair == 0) dst->dm[lr * 8 + sb] = ld_u32(blk);
        }
        if constexpr (T != kTypeIQ1M && T != kTypeQ4K) {
            if (pair == 0) {
                dst->d[lr * 8 + sb] = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) RepackExpertDownKernel(
    const uint8_t *__restrict__ src_down,
    uint8_t *__restrict__ dst_down) {
    constexpr size_t kBlkBytes = MoeSoaTraits<T>::kBlkBytes;
    constexpr size_t kRowBytes = kNbDown * kBlkBytes;
    using TileT = typename MoeSoaTraits<T>::DnTile;

    const int t64 = int(blockIdx.x); // 0..31
    const int tid = int(threadIdx.x);
    const int lr = tid & 63;
    const int q = tid >> 6; // 0..3
    const int row = t64 * 64 + lr;

    TileT *dst_slices = reinterpret_cast<TileT *>(dst_down);
    uint16_t *dst_d = reinterpret_cast<uint16_t *>(dst_slices + 8 * 32);

    auto ld_u32 = [](const uint8_t *p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    };

#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const uint8_t *blk = src_down + size_t(row) * kRowBytes + size_t(sb) * kBlkBytes;
        const int s8 = sb * 4 + q;
        TileT &dst = dst_slices[s8 * 32 + t64];

        if constexpr (T == kTypeIQ3S || T == kTypeIQ3XXS || T == kTypeIQ2XXS || T == kTypeIQ2XS) {
            const uint8_t *qs_p = blk + 2 + q * 16;
            reinterpret_cast<uint4 *>(dst.qs)[lr] = make_uint4(
                ld_u32(qs_p + 0), ld_u32(qs_p + 4), ld_u32(qs_p + 8), ld_u32(qs_p + 12));
        }
        if constexpr (T == kTypeIQ3S) {
            const uint8_t *sg_p = blk + 74 + q * 8;
            reinterpret_cast<uint2 *>(dst.signs)[lr] = make_uint2(ld_u32(sg_p), ld_u32(sg_p + 4));
            const uint8_t *qh_p = blk + 66 + q * 2;
            dst.qh[lr] = uint16_t(qh_p[0]) | (uint16_t(qh_p[1]) << 8);
            dst.scales[lr] = blk[106 + q];
        } else if constexpr (T == kTypeIQ3XXS) {
            const uint8_t *ss_p = blk + 66 + q * 8;
            reinterpret_cast<uint2 *>(dst.ss)[lr] = make_uint2(ld_u32(ss_p), ld_u32(ss_p + 4));
        } else if constexpr (T == kTypeIQ2XS) {
            const uint8_t *sc_p = blk + 66 + q * 2;
            dst.scales[lr] = uint16_t(sc_p[0]) | (uint16_t(sc_p[1]) << 8);
        } else if constexpr (T == kTypeIQ2S) {
            const uint8_t *qs_p = blk + 2 + q * 8;
            const uint8_t *sg_p = blk + 34 + q * 8;
            const uint8_t *qh_p = blk + 66 + q * 2;
            const uint8_t *sc_p = blk + 74 + q * 2;
            reinterpret_cast<uint2 *>(dst.qs)[lr] = make_uint2(ld_u32(qs_p), ld_u32(qs_p + 4));
            reinterpret_cast<uint2 *>(dst.signs)[lr] = make_uint2(ld_u32(sg_p), ld_u32(sg_p + 4));
            dst.qh[lr] = uint16_t(qh_p[0]) | (uint16_t(qh_p[1]) << 8);
            dst.scales[lr] = uint16_t(sc_p[0]) | (uint16_t(sc_p[1]) << 8);
        } else if constexpr (T == kTypeQ4K) {
            const uint8_t *qs_p = blk + 16 + q * 32;
            dst.qs0[lr] = make_uint4(ld_u32(qs_p + 0), ld_u32(qs_p + 4), ld_u32(qs_p + 8), ld_u32(qs_p + 12));
            dst.qs1[lr] = make_uint4(ld_u32(qs_p + 16), ld_u32(qs_p + 20), ld_u32(qs_p + 24), ld_u32(qs_p + 28));
            const uint32_t packed = PackQ4KPairScaleMin(blk + 4, q);
            dst.sc_lo[lr] = uint16_t(packed & 0xFFFFu);
            dst.sc_hi[lr] = uint8_t(packed >> 16);
        }
        if (q == 0) {
            if constexpr (T == kTypeQ4K) {
                reinterpret_cast<uint32_t *>(dst_slices + 8 * 32)[sb * kDModel + row] = ld_u32(blk);
            } else {
                dst_d[sb * kDModel + row] = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
            }
        }
    }
}

inline bool RepackLayerInplace(int gateType, int downType, uint8_t *const *hostPtrs, int experts, cudaStream_t st) {
    if (!IsSoaMoePair(gateType, downType) || experts <= 0) return false;
    const size_t guBytes = size_t(2 * kDFf) * kNbGU * SoaMoeBlockBytes(gateType);
    const size_t dnBytes = size_t(kDModel) * kNbDown * SoaMoeBlockBytes(downType);
    const size_t scratchBytes = std::max(guBytes, dnBytes);
    void *d_scratch = nullptr;
    if (cudaMalloc(&d_scratch, scratchBytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    auto *scratch = static_cast<uint8_t *>(d_scratch);
    bool ok = true;
    for (int e = 0; e < experts && ok; ++e) {
        uint8_t *gu = hostPtrs[2 * e];
        uint8_t *dn = hostPtrs[2 * e + 1];
        if (!gu || !dn) continue;
        switch (gateType) {
            case kTypeIQ3S: RepackExpertGateUpKernel<kTypeIQ3S><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeIQ3XXS: RepackExpertGateUpKernel<kTypeIQ3XXS><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeIQ2XXS: RepackExpertGateUpKernel<kTypeIQ2XXS><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeIQ2XS: RepackExpertGateUpKernel<kTypeIQ2XS><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeIQ2S: RepackExpertGateUpKernel<kTypeIQ2S><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeIQ1M: RepackExpertGateUpKernel<kTypeIQ1M><<<64, 256, 0, st>>>(gu, scratch); break;
            case kTypeQ4K: RepackExpertGateUpKernel<kTypeQ4K><<<64, 256, 0, st>>>(gu, scratch); break;
            default: ok = false; break;
        }
        if (!ok || cudaMemcpyAsync(gu, scratch, guBytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            ok = false;
            break;
        }
        switch (downType) {
            case kTypeIQ3S: RepackExpertDownKernel<kTypeIQ3S><<<32, 256, 0, st>>>(dn, scratch); break;
            case kTypeIQ3XXS: RepackExpertDownKernel<kTypeIQ3XXS><<<32, 256, 0, st>>>(dn, scratch); break;
            case kTypeIQ2XXS: RepackExpertDownKernel<kTypeIQ2XXS><<<32, 256, 0, st>>>(dn, scratch); break;
            case kTypeIQ2XS: RepackExpertDownKernel<kTypeIQ2XS><<<32, 256, 0, st>>>(dn, scratch); break;
            case kTypeIQ2S: RepackExpertDownKernel<kTypeIQ2S><<<32, 256, 0, st>>>(dn, scratch); break;
            case kTypeQ4K: RepackExpertDownKernel<kTypeQ4K><<<32, 256, 0, st>>>(dn, scratch); break;
            default: ok = false; break;
        }
        if (!ok || cudaMemcpyAsync(dn, scratch, dnBytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (ok) ok = (cudaStreamSynchronize(st) == cudaSuccess);
    cudaFree(d_scratch);
    // A partially converted layer must never be interpreted as ordinary GGUF.
    if (!ok || cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("SM75 GGUF expert weight conversion failed");
    return true;
}

// LPT ROUTE GROUP BUILDER (fused into Prepare CTA 0, descending n=8..1)
__device__ __forceinline__ void BuildMoeSoaLptGroups(
    const uint8_t *const *__restrict__ table,
    const int32_t *__restrict__ indices,
    int experts, int routes,
    MoeSoaLptGroups *__restrict__ grp) {
    const int tid = int(threadIdx.x); // 0..255
    // Two masks cover eight tokens with eight distinct top-k routes each.
    // Keep each expert's tail tile independent of warp arrival order.
    __shared__ unsigned sRoutes[2][256];
    __shared__ int sRouteExp[64];
    __shared__ int sPosInBucket[256];
    __shared__ int sExpToGroup[256];
    __shared__ int sBucketCount[9];
    __shared__ int sBucketOff[9];

    sRoutes[0][tid] = sRoutes[1][tid] = 0;
    if (tid < 9) sBucketCount[tid] = 0;
    if (tid < 64) {
        int e = -1;
        if (tid < routes) {
            const int raw = indices[tid];
            if (raw >= 0 && raw < experts && table[2 * raw] != nullptr && table[2 * raw + 1] != nullptr) {
                e = raw;
            }
        }
        sRouteExp[tid] = e;
    }
    __syncthreads();

    if (tid < routes) {
        const int e = sRouteExp[tid];
        if (e >= 0) atomicOr(&sRoutes[tid >> 5][e], 1u << (tid & 31));
    }
    __syncthreads();

    const int c = __popc(sRoutes[0][tid]) + __popc(sRoutes[1][tid]);
    if (c >= 1 && c <= 8) {
        sPosInBucket[tid] = atomicAdd(&sBucketCount[c], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int b = 8; b >= 1; --b) {
            sBucketOff[b] = off;
            off += sBucketCount[b];
        }
        grp->count = off;
        grp->work_ctr = 0;
    }
    __syncthreads();

    if (c >= 1 && c <= 8) {
        const int g = sBucketOff[c] + sPosInBucket[tid];
        grp->expert[g] = tid;
        grp->n[g] = uint8_t(c);
        sExpToGroup[tid] = g;
    }
    __syncthreads();

    if (tid < routes) {
        const int e = sRouteExp[tid];
        if (e >= 0) {
            const int g = sExpToGroup[e];
            const unsigned earlier = (1u << (tid & 31)) - 1;
            const int k = __popc(sRoutes[tid >> 5][e] & earlier) +
                          (tid >= 32 ? __popc(sRoutes[0][e]) : 0);
            if (k < 8) grp->slot[g][k] = uint8_t(tid);
        }
    }
}

// ============================================================================
// 7a. SINGLE-TOKEN (M=1, MTP0) 16-WARP SLICE-FUSED MoE KERNEL (64 CTAs x 512T)
//     16 warps/SM across 64 SMs, software-pipelined Gate/Up (8 iters) and Down (4 iters)
// ============================================================================
template<bool Ordered>
__device__ __forceinline__ void StoreSlice(float *dest, int route, int slice, int col, float value) {
    if constexpr (Ordered) dest[(route * 8 + slice) * kDModel + col] = value;
    else atomicAdd(dest + (route >> 3) * kDModel + col, value);
}

template <int GU_T, int DN_T, bool Ordered = true>
__global__ void __launch_bounds__(512, 1) Sm75SingleRowSliceMoeKernel(
    const uint8_t *const *__restrict__ table,
    const int32_t *__restrict__ indices,
    const float *__restrict__ scores,
    const block_q8_1 *__restrict__ x_tok,
    float clamp_limit,
    float *__restrict__ partials) {
    static_assert(IsSoaMoeType(GU_T) && IsSoaMoeType(DN_T));
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int kGridGu = MoeSoaTraits<GU_T>::kGridWords;
    constexpr int kGridDn = kSameFmt ? 4 : MoeSoaTraits<DN_T>::kGridWords;
    constexpr int kSliceSb = 2;

    using GuTileT = typename MoeSoaTraits<GU_T>::GuTile;
    using DnTileT = typename MoeSoaTraits<DN_T>::DnTile;

    const int route = int(blockIdx.x) >> 3;
    const int sl = int(blockIdx.x) & 7;
    const int cur_e = indices[route];
    if (cur_e < 0 || cur_e >= kMaxExperts) return;
    const uint8_t *gu_raw = table[2 * cur_e];
    const uint8_t *dn_raw = table[2 * cur_e + 1];
    if (!gu_raw || !dn_raw) return;

    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ float s_gu[2][64];
    __shared__ alignas(16) int4 s_hq4[kSliceSb * 2];
    __shared__ float s_hd[kSliceSb];
    __shared__ float s_hs[DN_T == kTypeQ4K ? kSliceSb : 1];

    const int warp = int(threadIdx.y); // 0..15
    const int lane = int(threadIdx.x); // 0..31
    const int tid = warp * 32 + lane;

    LoadGrid128<GU_T, 512>(s_grid_gu, tid);
    if constexpr (!kSameFmt) {
        LoadGrid128<DN_T, 512>(s_grid_dn, tid);
    }

    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;
    const half2 ds0 = __ldg(&x_tok[b0].ds);
    const half2 ds1 = __ldg(&x_tok[b1].ds);
    const float rdx0 = __low2float(ds0);
    const float rdx1 = __low2float(ds1);
    const float rsx0 = (GU_T == kTypeQ4K) ? __high2float(ds0) : 0.0f;
    const float rsx1 = (GU_T == kTypeQ4K) ? __high2float(ds1) : 0.0f;
    int rx0[8], rx1[8];
    const int *p0 = reinterpret_cast<const int *>(x_tok[b0].qs);
    const int *p1 = reinterpret_cast<const int *>(x_tok[b1].qs);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rx0[j] = __ldg(p0 + j);
        rx1[j] = __ldg(p1 + j);
    }
    __syncthreads();

    const uint32_t *s_gu_grid = s_grid_gu;
    const uint32_t *s_dn_grid = kSameFmt ? s_grid_gu : s_grid_dn;

    // Phase 1: 16 warps process 8 tiles (4 Gate + 4 Up), 2 warps/tile (8 rows each), pipelined
    const int is_up = (warp >> 3) & 1;
    const int tile4 = (warp >> 1) & 3;
    const int lr_base = (warp & 1) * 8;
    const GuTileT *gu_tiles = reinterpret_cast<const GuTileT *>(gu_raw);
    const GuTileT *Tptr = gu_tiles + sl * 8 + is_up * 4 + tile4;

    RawBlock<GU_T> cur_gu = LoadGuRaw<GU_T>(Tptr, lr_base, lane);
#pragma unroll 1
    for (int i = 0; i < 7; ++i) {
        const RawBlock<GU_T> nxt_gu = LoadGuRaw<GU_T>(Tptr, lr_base + i + 1, lane);
        const float val = WarpSumF(EvalGuRawM1<GU_T>(cur_gu, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
        if (lane == 0) s_gu[is_up][tile4 * 16 + lr_base + i] = val;
        cur_gu = nxt_gu;
    }
    {
        const float val = WarpSumF(EvalGuRawM1<GU_T>(cur_gu, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
        if (lane == 0) s_gu[is_up][tile4 * 16 + lr_base + 7] = val;
    }
    __syncthreads();

    // Phase 1b: Warps 0..1 compute SwiGLU + in-SMEM Q8 quant for the 2 subblocks of 32
    if (warp < 2) {
        const int idx64 = warp * 32 + lane;
        const float h = SwigluOptClamp(s_gu[0][idx64], s_gu[1][idx64], clamp_limit);
        const float amax = WarpMaxF(fabsf(h));
        [[maybe_unused]] float hsum = 0.0f;
        if constexpr (DN_T == kTypeQ4K) hsum = WarpSumF(h);
        const float d_raw = amax * (1.0f / 127.0f);
        const float d = __half2float(__float2half(d_raw));
        const int qi = (amax == 0.0f) ? 0 : __float2int_rn(h * (127.0f / amax));
        const uint32_t qb = uint32_t(qi) & 0xFFu;
        const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
        const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
        const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
        const int packed = int(qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
        if ((lane & 3) == 0) {
            reinterpret_cast<int *>(s_hq4)[warp * 8 + (lane >> 2)] = packed;
        }
        if (lane == 0) {
            s_hd[warp] = d;
            if constexpr (DN_T == kTypeQ4K) s_hs[warp] = hsum;
        }
    }
    __syncthreads();

    // Phase 2: 16 warps process 32 t64 tiles (2 warps/t64 -> 8 t64/iter x 4 iters), pipelined
    const float rw = scores[route];
    const DnTileT *dn_all = reinterpret_cast<const DnTileT *>(dn_raw);
    const DnTileT *dn_base = dn_all + sl * 32;
    const void *d_ptr = (DN_T == kTypeQ4K)
        ? static_cast<const void *>(reinterpret_cast<const uint32_t *>(dn_all + 8 * 32) + (sl >> 2) * kDModel)
        : static_cast<const void *>(reinterpret_cast<const uint16_t *>(dn_all + 8 * 32) + (sl >> 2) * kDModel);
    const int lr64 = (warp & 1) * 32 + lane;
    const int w_grp = warp >> 1; // 0..7
    const int it_shift = sl;     // slice-rotated across 4 iters

    int t64_0 = ((it_shift & 3) * 8 + w_grp);
    int row_0 = t64_0 * 64 + lr64;
    DnRaw<DN_T> cur_dn = LoadDnRaw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0);
#pragma unroll 1
    for (int it_raw = 0; it_raw < 3; ++it_raw) {
        const int t64_1 = (((it_raw + 1 + it_shift) & 3) * 8 + w_grp);
        const int row_1 = t64_1 * 64 + lr64;
        const DnRaw<DN_T> nxt_dn = LoadDnRaw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1);
        float acc[1];
        EvalDnRaw<DN_T, 1>(cur_dn, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc, s_hs);
        StoreSlice<Ordered>(partials, route, sl, row_0, rw * acc[0]);
        row_0 = row_1;
        cur_dn = nxt_dn;
    }
    {
        float acc[1];
        EvalDnRaw<DN_T, 1>(cur_dn, s_dn_grid, s_hq4, s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc, s_hs);
        StoreSlice<Ordered>(partials, route, sl, row_0, rw * acc[0]);
    }
}

// Persistent MoE uses 16 warps for two rows and 8 warps for 3..8 rows.
template <int GU_T, int DN_T, int WARPS, int MAX_M, bool Ordered = true>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 8 ? 2 : 1))
Sm75PersistentSliceMoeNWKernel(
    const uint8_t *const *__restrict__ table,
    MoeSoaLptGroups *__restrict__ grp,
    const float *__restrict__ scores,
    const block_q8_1 *__restrict__ x_tok,
    float clamp_limit,
    float *__restrict__ partials) {
    static_assert(IsSoaMoeType(GU_T) && IsSoaMoeType(DN_T));
    static_assert(WARPS == 8 || WARPS == 16);
    static_assert(MAX_M == 2 || MAX_M == 4);
    constexpr bool kSameFmt = (GU_T == DN_T);
    constexpr int kGridGu = MoeSoaTraits<GU_T>::kGridWords;
    constexpr int kGridDn = kSameFmt ? 4 : MoeSoaTraits<DN_T>::kGridWords;
    constexpr int kSliceSb = 2;

    using GuTileT = typename MoeSoaTraits<GU_T>::GuTile;
    using DnTileT = typename MoeSoaTraits<DN_T>::DnTile;

    __shared__ uint32_t s_grid_gu[kGridGu];
    __shared__ uint32_t s_grid_dn[kGridDn];
    __shared__ union {
        struct {
            int s_xq[MAX_M * 512];
            half s_dx[MAX_M * 64];
            half s_sx[GU_T == kTypeQ4K ? MAX_M * 64 : 1];
        } p1;
        struct {
            alignas(16) int4 s_hq4[MAX_M * kSliceSb * 2];
            float s_hd[MAX_M * kSliceSb];
            float s_hs[DN_T == kTypeQ4K ? MAX_M * kSliceSb : 1];
        } p2;
    } smem;
    __shared__ float s_gu[MAX_M][2][64];
    __shared__ int s_task;

    const int warp = int(threadIdx.y);
    const int lane = int(threadIdx.x);
    const int tid = warp * 32 + lane;

    LoadGrid128<GU_T, WARPS * 32>(s_grid_gu, tid);
    if constexpr (!kSameFmt) {
        LoadGrid128<DN_T, WARPS * 32>(s_grid_dn, tid);
    }
    __syncthreads();

    const uint32_t *s_gu_grid = s_grid_gu;
    const uint32_t *s_dn_grid = kSameFmt ? s_grid_gu : s_grid_dn;
    const int U = grp->count;
    const int total_tasks = U * 8;
    const int sb = lane >> 2;
    const int b0 = lane * 2;
    const int b1 = b0 + 1;

    const int is_up = (WARPS == 8) ? (warp >> 2) : ((warp >> 3) & 1);
    const int tile4 = (WARPS == 8) ? (warp & 3) : ((warp >> 1) & 3);
    const int lr_base = (WARPS == 8) ? 0 : ((warp & 1) * 8);
    constexpr int LR_N = (WARPS == 8) ? 16 : 8;
    const int lr64 = (warp & 1) * 32 + lane;
    const int w_grp = warp >> 1;
    constexpr int N_GROUPS = WARPS / 2;
    constexpr int N_ITERS = 32 / N_GROUPS;

    // Reserve the first wave without atomics. Claim a further slice while
    // the rest of the block computes the current down projection.
    int task = int(blockIdx.x);
    while (task < total_tasks) {
        const int g_idx = task >> 3;
        const int sl = task & 7;
        const int cur_e = grp->expert[g_idx];
        const int total_m = int(grp->n[g_idx]);

        const GuTileT *gu_tiles = reinterpret_cast<const GuTileT *>(table[2 * cur_e]);
        const DnTileT *dn_all = reinterpret_cast<const DnTileT *>(table[2 * cur_e + 1]);
        const DnTileT *dn_base = dn_all + sl * 32;
        const void *d_ptr = (DN_T == kTypeQ4K)
            ? static_cast<const void *>(reinterpret_cast<const uint32_t *>(dn_all + 8 * 32) + (sl >> 2) * kDModel)
            : static_cast<const void *>(reinterpret_cast<const uint16_t *>(dn_all + 8 * 32) + (sl >> 2) * kDModel);
        const GuTileT *Tptr = gu_tiles + sl * 8 + is_up * 4 + tile4;

        for (int m_off = 0; m_off < total_m; m_off += MAX_M) {
            const int chunk_m = (total_m - m_off < MAX_M) ? (total_m - m_off) : MAX_M;

            auto run_chunk = [&](auto m_tag) {
                constexpr int M_TOK = decltype(m_tag)::value;
                const int active_m = (M_TOK >= 4) ? chunk_m : M_TOK;

                if constexpr (M_TOK == 1) {
                    const int tok0 = int(grp->slot[g_idx][m_off]) >> 3;
                    const block_q8_1 *xe = x_tok + size_t(tok0) * 64u;
                    const half2 ds0 = __ldg(&xe[b0].ds);
                    const half2 ds1 = __ldg(&xe[b1].ds);
                    const float rdx0 = __low2float(ds0);
                    const float rdx1 = __low2float(ds1);
                    const float rsx0 = (GU_T == kTypeQ4K) ? __high2float(ds0) : 0.0f;
                    const float rsx1 = (GU_T == kTypeQ4K) ? __high2float(ds1) : 0.0f;
                    int rx0[8], rx1[8];
                    const int *p0 = reinterpret_cast<const int *>(xe[b0].qs);
                    const int *p1 = reinterpret_cast<const int *>(xe[b1].qs);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rx0[j] = __ldg(p0 + j);
                        rx1[j] = __ldg(p1 + j);
                    }
                    RawBlock<GU_T> cur_gu = LoadGuRaw<GU_T>(Tptr, lr_base, lane);
#pragma unroll 1
                    for (int i = 0; i < LR_N - 1; ++i) {
                        const RawBlock<GU_T> nxt_gu = LoadGuRaw<GU_T>(Tptr, lr_base + i + 1, lane);
                        const float val = WarpSumF(EvalGuRawM1<GU_T>(cur_gu, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                        if (lane == 0) s_gu[0][is_up][tile4 * 16 + lr_base + i] = val;
                        cur_gu = nxt_gu;
                    }
                    {
                        const float val = WarpSumF(EvalGuRawM1<GU_T>(cur_gu, sb, s_gu_grid, rx0, rx1, rdx0, rdx1, rsx0, rsx1));
                        if (lane == 0) s_gu[0][is_up][tile4 * 16 + lr_base + LR_N - 1] = val;
                    }
                } else {
                    for (int idx = tid; idx < active_m * 64; idx += WARPS * 32) {
                        const int t = idx >> 6, b = idx & 63, l = b >> 1, h = b & 1;
                        const int tok_t = int(grp->slot[g_idx][m_off + t]) >> 3;
                        const block_q8_1 &blk = x_tok[size_t(tok_t) * 64u + b];
                        const half2 ds = __ldg(&blk.ds);
                        smem.p1.s_dx[idx] = __low2half(ds);
                        if constexpr (GU_T == kTypeQ4K) smem.p1.s_sx[idx] = __high2half(ds);
                        const int *p = reinterpret_cast<const int *>(blk.qs);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            smem.p1.s_xq[(t * 2 + h) * 256 + j * 32 + l] = __ldg(p + j);
                        }
                    }
                    __syncthreads();

                    RawBlock<GU_T> cur_gu = LoadGuRaw<GU_T>(Tptr, lr_base, lane);
                    auto emit_gu = [&](const RawBlock<GU_T> &rb, int lr_idx) {
                        float acc[M_TOK];
                        EvalGuRawSmem<GU_T, M_TOK>(rb, lane, sb, b0, b1, s_gu_grid, smem.p1.s_xq, smem.p1.s_dx, 64, acc, smem.p1.s_sx);
#pragma unroll
                        for (int t = 0; t < M_TOK; ++t) {
                            if (M_TOK < 4 || t < active_m) {
                                const float val = WarpSumF(acc[t]);
                                if (lane == 0) s_gu[t][is_up][tile4 * 16 + lr_idx] = val;
                            }
                        }
                    };
#pragma unroll 1
                    for (int i = 0; i < LR_N - 1; ++i) {
                        const RawBlock<GU_T> nxt_gu = LoadGuRaw<GU_T>(Tptr, lr_base + i + 1, lane);
                        emit_gu(cur_gu, lr_base + i);
                        cur_gu = nxt_gu;
                    }
                    emit_gu(cur_gu, lr_base + LR_N - 1);
                }
                __syncthreads();

                // Phase 1b: parallel SwiGLU + in-SMEM Q8 quantization across active_m * 2 warps
                if (warp < active_m * 2) {
                    const int t = warp >> 1;
                    const int sb_loc = warp & 1;
                    const int idx64 = sb_loc * 32 + lane;
                    const float h = SwigluOptClamp(s_gu[t][0][idx64], s_gu[t][1][idx64], clamp_limit);
                    const float amax = WarpMaxF(fabsf(h));
                    [[maybe_unused]] float hsum = 0.0f;
                    if constexpr (DN_T == kTypeQ4K) hsum = WarpSumF(h);
                    const float d_raw = amax * (1.0f / 127.0f);
                    const float d = __half2float(__float2half(d_raw));
                    const int qi = (amax == 0.0f) ? 0 : __float2int_rn(h * (127.0f / amax));
                    const uint32_t qb = uint32_t(qi) & 0xFFu;
                    const uint32_t b_1 = __shfl_down_sync(0xffffffffu, qb, 1);
                    const uint32_t b_2 = __shfl_down_sync(0xffffffffu, qb, 2);
                    const uint32_t b_3 = __shfl_down_sync(0xffffffffu, qb, 3);
                    const int packed = int(qb | (b_1 << 8) | (b_2 << 16) | (b_3 << 24));
                    if ((lane & 3) == 0) {
                        reinterpret_cast<int *>(smem.p2.s_hq4)[(t * kSliceSb + sb_loc) * 8 + (lane >> 2)] = packed;
                    }
                    if (lane == 0) {
                        smem.p2.s_hd[t * kSliceSb + sb_loc] = d;
                        if constexpr (DN_T == kTypeQ4K) {
                            smem.p2.s_hs[t * kSliceSb + sb_loc] = hsum;
                        }
                    }
                }
                __syncthreads();

                // Phase 2: pipelined slice-rotated Down projection
                if (tid == 0 && m_off + MAX_M >= total_m)
                    s_task = int(gridDim.x) + atomicAdd(&grp->work_ctr, 1);
                int route_r[M_TOK];
                float rw_r[M_TOK];
#pragma unroll
                for (int t = 0; t < M_TOK; ++t) {
                    if (M_TOK < 4 || t < active_m) {
                        const int slot_t = int(grp->slot[g_idx][m_off + t]);
                        route_r[t] = slot_t;
                        rw_r[t] = scores[slot_t];
                    } else {
                        route_r[t] = 0;
                        rw_r[t] = 0.0f;
                    }
                }
                int it0 = sl & (N_ITERS - 1);
                int t64_0 = it0 * N_GROUPS + w_grp;
                int row_0 = t64_0 * 64 + lr64;
                DnRaw<DN_T> cur = LoadDnRaw<DN_T>(dn_base + t64_0, lr64, d_ptr, row_0);
                auto emit_dn = [&](int row_out, const DnRaw<DN_T> &raw) {
                    float acc[M_TOK];
                    EvalDnRaw<DN_T, M_TOK>(raw, s_dn_grid, smem.p2.s_hq4, smem.p2.s_hd, 0, 1, kSliceSb * 2, kSliceSb, acc, smem.p2.s_hs);
#pragma unroll
                    for (int t = 0; t < M_TOK; ++t) {
                        if (M_TOK < 4 || t < active_m) {
                            StoreSlice<Ordered>(partials, route_r[t], sl, row_out, rw_r[t] * acc[t]);
                        }
                    }
                };
#pragma unroll 1
                for (int it_raw = 0; it_raw < N_ITERS - 1; ++it_raw) {
                    const int it1 = (it_raw + 1 + sl) & (N_ITERS - 1);
                    const int t64_1 = it1 * N_GROUPS + w_grp;
                    const int row_1 = t64_1 * 64 + lr64;
                    const DnRaw<DN_T> nxt = LoadDnRaw<DN_T>(dn_base + t64_1, lr64, d_ptr, row_1);
                    emit_dn(row_0, cur);
                    row_0 = row_1;
                    cur = nxt;
                }
                emit_dn(row_0, cur);
                __syncthreads();
            };

            if (chunk_m == 1) {
                run_chunk(std::integral_constant<int, 1>{});
            } else if (chunk_m == 2 || MAX_M == 2) {
                run_chunk(std::integral_constant<int, 2>{});
            } else {
                if constexpr (MAX_M == 4) {
                    run_chunk(std::integral_constant<int, 4>{});
                }
            }
        }
        // The final barrier in run_chunk publishes the next slice index.
        task = s_task;
    }
}

inline int GetSmCount() {
    static thread_local int cachedDev = -1;
    static thread_local int cachedSms = 68;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != cachedDev) {
        int sms = 68;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cachedSms = sms;
        }
        cachedDev = dev;
    }
    return cachedSms;
}

template <int GU_T, int DN_T, int WARPS, int MAX_M, bool Ordered = true>
inline void LaunchPersistentNWTyped(
    const uint8_t *const *table, MoeSoaLptGroups *grp,
    const float *scores, const block_q8_1 *x_tok,
    float clamp_limit, float *partials, int rows, cudaStream_t st) {
    static thread_local int carvedDevice = -1;
    auto k = Sm75PersistentSliceMoeNWKernel<GU_T, DN_T, WARPS, MAX_M, Ordered>;
    const int device = FastllmCudaGetDevice();
    if (carvedDevice != device) {
        (void)cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carvedDevice = device;
    }
    const int sms = GetSmCount();
    const int max_tasks = rows * 64;
    const int ctasPerSm = (WARPS == 16) ? 1 : 2;
    const int grid = std::min(sms * ctasPerSm, max_tasks);
    k<<<unsigned(grid), dim3(32, WARPS), 0, st>>>(table, grp, scores, x_tok, clamp_limit, partials);
}

// Instantiate the valid gate/down combinations once, independently of the
// number of tokens. IQ1_M and Q4_K each have only one valid partner.
template<class Launch>
inline bool DispatchIq(int type, const Launch &launch) {
    switch (type) {
        case kTypeIQ3S:   return launch(std::integral_constant<int, kTypeIQ3S>{});
        case kTypeIQ3XXS: return launch(std::integral_constant<int, kTypeIQ3XXS>{});
        case kTypeIQ2XXS: return launch(std::integral_constant<int, kTypeIQ2XXS>{});
        case kTypeIQ2XS:  return launch(std::integral_constant<int, kTypeIQ2XS>{});
        case kTypeIQ2S:   return launch(std::integral_constant<int, kTypeIQ2S>{});
        default: return false;
    }
}

// A route has eight down-projection slices. Reducing floating-point
// contributions in CTA completion order perturbs later Q8 rounding and top-k.
// Use the original top-k slot, independent of the persistent scheduling order.
inline size_t SlicePartialBytes(int rows) {
    return size_t(rows) * 8 * 8 * kDModel * sizeof(float);
}

__global__ void ReduceMoeSlices(const uint8_t *const *__restrict__ table,
                               const int32_t *__restrict__ indices,
                               const float *__restrict__ partials, float *output) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int route = threadIdx.y;
    const int col = blockIdx.x * 32 + lane;
    const int slot = row * 8 + route;
    const SliceInput input{table, indices, partials, output};
    __shared__ float sums[8][32];
    sums[route][lane] = input.routeSum(slot, col);
    __syncthreads();
    if (!route) input.finish(row * kDModel + col, sums, lane);
}

inline bool LaunchPersistentSliceMoe(
    int gateType, int downType, const uint8_t *const *table, MoeSoaLptGroups *grp,
    const int32_t *indices, const float *scores, const block_q8_1 *x_tok,
    float clamp_limit, float *partials, float *output, int rows, cudaStream_t st) {
    auto launch = [&](auto gate, auto down) {
        constexpr int G = decltype(gate)::value;
        constexpr int D = decltype(down)::value;
        auto run = [&](auto policy) {
            constexpr bool ordered = decltype(policy)::value;
            float *dest = ordered ? partials : output;
            if (rows == 1) {
                Sm75SingleRowSliceMoeKernel<G, D, ordered><<<64, dim3(32, 16), 0, st>>>(
                    table, indices, scores, x_tok, clamp_limit, dest);
            } else if (rows == 2) {
                LaunchPersistentNWTyped<G, D, 16, 2, ordered>(table, grp, scores, x_tok, clamp_limit, dest, rows, st);
            } else {
                LaunchPersistentNWTyped<G, D, 8, 4, ordered>(table, grp, scores, x_tok, clamp_limit, dest, rows, st);
            }
        };
        if (!partials) {
            run(std::false_type{});
        } else {
            run(std::true_type{});
            ReduceMoeSlices<<<dim3(kDModel / 32, rows), dim3(32, 8), 0, st>>>(table, indices, partials, output);
        }
        return true;
    };
    if (gateType == kTypeIQ1M)
        return downType == kTypeIQ2XXS && launch(std::integral_constant<int, kTypeIQ1M>{},
                                                std::integral_constant<int, kTypeIQ2XXS>{});
    if (gateType == kTypeQ4K)
        return downType == kTypeQ4K && launch(std::integral_constant<int, kTypeQ4K>{},
                                             std::integral_constant<int, kTypeQ4K>{});
    return DispatchIq(gateType, [&](auto gate) {
        return DispatchIq(downType, [&](auto down) { return launch(gate, down); });
    });
}

} // namespace fastllm_moe_soa_sm75
