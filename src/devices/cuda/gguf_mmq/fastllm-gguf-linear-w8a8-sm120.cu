// SM120 (Blackwell) TMA Warp-Specialized W8A8 INT8 Tensor-Core Dense GGUF Linear Prefill
// On-the-fly GGUF (Q8_0 / Q5_K / Q4_K / Q6_K / IQ4_XS) -> W8 decode + shared A8 quant across multi-linear
// jobs (e.g. qkv+z, q+k+v) + 3-stage 2D TMA IMMA.16832.S8.S8 GEMM.
// Zero extra persistent GPU memory; uses one scale per 256 values.

#include "fastllm-gguf-w8a8.h"
#include "fastllm-cuda.cuh"
#include "fastllm-cuda-gguf-projections.h"
#include "fastllm-gguf-mmq-common.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace fastllm_gguf_mmq {
namespace dense_w8a8_sm120 {

static constexpr int BK = 128;

static __device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
static __device__ __forceinline__ int8_t q8_clamp(float v) {
    int q = __float2int_rn(v);
    return int8_t(max(-127, min(127, q)));
}

static __global__ void __launch_bounds__(256)
quant_act_dense(const half * __restrict__ src, int8_t * __restrict__ dst, float * __restrict__ scales, int M, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blkId = size_t(blockIdx.x) * 8 + warp;
    const size_t totalBlks = size_t(M) * (K >> 8);
    if (blkId >= totalBlks) return;
    const uint4 v = reinterpret_cast<const uint4 *>(src)[blkId * 32 + lane];
    const half2 *h2 = reinterpret_cast<const half2 *>(&v);
    float f[8];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __half22float2(h2[j]);
        f[j * 2] = p.x; f[j * 2 + 1] = p.y;
        mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    mx = warp_max(mx);
    const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) scales[blkId] = sc;
    const uint32_t p0 = uint32_t(uint8_t(q8_clamp(f[0] * inv))) |
                        (uint32_t(uint8_t(q8_clamp(f[1] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(f[2] * inv))) << 16) |
                        (uint32_t(uint8_t(q8_clamp(f[3] * inv))) << 24);
    const uint32_t p1 = uint32_t(uint8_t(q8_clamp(f[4] * inv))) |
                        (uint32_t(uint8_t(q8_clamp(f[5] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(f[6] * inv))) << 16) |
                        (uint32_t(uint8_t(q8_clamp(f[7] * inv))) << 24);
    reinterpret_cast<uint2 *>(dst)[blkId * 32 + lane] = make_uint2(p0, p1);
}

static __global__ void __launch_bounds__(256)
decode_q8_0_w8_blk(const void * __restrict__ srcRaw, int8_t * __restrict__ dst, float * __restrict__ scales, size_t totalBlocks256) {
    __shared__ uint32_t sRaw[8][68];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t blk256 = size_t(blockIdx.x) * 8 + warp;
    if (blk256 >= totalBlocks256) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(srcRaw) + blk256 * 68;
    sRaw[warp][lane]      = __ldg(src + lane);
    sRaw[warp][lane + 32] = __ldg(src + lane + 32);
    if (lane < 4) sRaw[warp][lane + 64] = __ldg(src + lane + 64);
    __syncwarp();
    const block_q8_0 *blks = reinterpret_cast<const block_q8_0 *>(sRaw[warp]);
    const int sub = lane >> 2;
    const int k   = lane & 3;
    const float d = __half2float(*reinterpret_cast<const half *>(&blks[sub].d));
    const int8_t *q = blks[sub].qs + k * 8;
    float v[8];
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = float(q[i]) * d;
        mx = fmaxf(mx, fabsf(v[i]));
    }
    mx = warp_max(mx);
    const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) scales[blk256] = sc;
    const uint32_t p0 = uint32_t(uint8_t(q8_clamp(v[0] * inv))) | (uint32_t(uint8_t(q8_clamp(v[1] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(v[2] * inv))) << 16) | (uint32_t(uint8_t(q8_clamp(v[3] * inv))) << 24);
    const uint32_t p1 = uint32_t(uint8_t(q8_clamp(v[4] * inv))) | (uint32_t(uint8_t(q8_clamp(v[5] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(v[6] * inv))) << 16) | (uint32_t(uint8_t(q8_clamp(v[7] * inv))) << 24);
    reinterpret_cast<uint2 *>(dst)[blk256 * 32 + lane] = make_uint2(p0, p1);
}

template <ggml_type T>
static __device__ __forceinline__ void decode_kquant_8elems(const void *srcRaw, size_t gid, int lane, float v[8]) {
    if constexpr (T == GGML_TYPE_IQ4_XS) {
        const auto *b = reinterpret_cast<const block_iq4_xs *>(srcRaw) + gid;
        const int sub = lane / 4, k = lane % 4;
        const int ls = ((b->scales_l[sub / 2] >> (4 * (sub & 1))) & 15) |
                       (((b->scales_h >> (2 * sub)) & 3) << 4);
        const float d = __half2float(b->d) * float(ls - 32);
        const uint8_t *q = b->qs + 16 * sub + (k & 1) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            v[i] = d * float(kvalues_iq4nl[(q[i] >> (4 * (k / 2))) & 15]);
    } else if constexpr (T == GGML_TYPE_Q4_K) {
        const block_q4_K *b = reinterpret_cast<const block_q4_K *>(srcRaw) + gid;
        const int sub = lane >> 2, k = lane & 3;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const half2 *>(b)));
        uint32_t sc, m;
        if (sub < 4) { sc = __ldg(&b->scales[sub]) & 63u; m = __ldg(&b->scales[sub + 4]) & 63u; }
        else { const uint32_t sHi = __ldg(&b->scales[sub + 4]); sc = (sHi & 0xFu) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4); m = (sHi >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4); }
        const float d = dm.x * float(sc), minv = dm.y * float(m);
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + (sub >> 1) * 32);
        const int shift = (sub & 1) * 4;
        const uint32_t q0 = __ldg(qs32 + k * 2 + 0), q1 = __ldg(qs32 + k * 2 + 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]     = __fmaf_rn(d, float((q0 >> (i * 8 + shift)) & 0xFu), -minv);
            v[i + 4] = __fmaf_rn(d, float((q1 >> (i * 8 + shift)) & 0xFu), -minv);
        }
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        const block_q5_K *b = reinterpret_cast<const block_q5_K *>(srcRaw) + gid;
        const int sub = lane >> 2, k = lane & 3;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const half2 *>(b)));
        uint32_t sc, m;
        if (sub < 4) { sc = __ldg(&b->scales[sub]) & 63u; m = __ldg(&b->scales[sub + 4]) & 63u; }
        else { const uint32_t sHi = __ldg(&b->scales[sub + 4]); sc = (sHi & 0xFu) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4); m = (sHi >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4); }
        const float d = dm.x * float(sc), minv = dm.y * float(m);
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + (sub >> 1) * 32);
        const uint32_t *qh32 = reinterpret_cast<const uint32_t *>(b->qh);
        const int shift = (sub & 1) * 4;
        const uint32_t q0 = __ldg(qs32 + k * 2 + 0), q1 = __ldg(qs32 + k * 2 + 1);
        const uint32_t h0 = __ldg(qh32 + k * 2 + 0), h1 = __ldg(qh32 + k * 2 + 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x0 = ((q0 >> (i * 8 + shift)) & 0xFu) | (((h0 >> (i * 8 + sub)) & 1u) << 4);
            const uint32_t x1 = ((q1 >> (i * 8 + shift)) & 0xFu) | (((h1 >> (i * 8 + sub)) & 1u) << 4);
            v[i]     = __fmaf_rn(d, float(x0), -minv);
            v[i + 4] = __fmaf_rn(d, float(x1), -minv);
        }
    } else {
        const block_q6_K *b = reinterpret_cast<const block_q6_K *>(srcRaw) + gid;
        const float d = __half2float(__ldg(reinterpret_cast<const half *>(&b->d)));
        const int half128 = lane >> 4, qtr = (lane >> 2) & 3, k = (lane & 3) * 8;
        const uint8_t *ql = b->ql + half128 * 64 + ((qtr & 1) * 32);
        const uint8_t *qh = b->qh + half128 * 32;
        const int qlShift = (qtr >> 1) * 4, qhShift = qtr * 2, is = k >> 4;
        const float dsc = d * float(__ldg(&b->scales[half128 * 8 + qtr * 2 + is]));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int l = k + i;
            const int q = int(((__ldg(&ql[l]) >> qlShift) & 0xF) | (((__ldg(&qh[l]) >> qhShift) & 3) << 4)) - 32;
            v[i] = dsc * float(q);
        }
    }
}

template <ggml_type T>
static __global__ void __launch_bounds__(256)
decode_kquant_w8_blk(const void * __restrict__ srcRaw, int8_t * __restrict__ dst, float * __restrict__ scales, size_t totalBlocks256) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t gid = size_t(blockIdx.x) * 8 + warp;
    if (gid >= totalBlocks256) return;
    float v[8];
    decode_kquant_8elems<T>(srcRaw, gid, lane, v);
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = warp_max(mx);
    const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) scales[gid] = sc;
    const uint32_t p0 = uint32_t(uint8_t(q8_clamp(v[0] * inv))) | (uint32_t(uint8_t(q8_clamp(v[1] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(v[2] * inv))) << 16) | (uint32_t(uint8_t(q8_clamp(v[3] * inv))) << 24);
    const uint32_t p1 = uint32_t(uint8_t(q8_clamp(v[4] * inv))) | (uint32_t(uint8_t(q8_clamp(v[5] * inv))) << 8) |
                        (uint32_t(uint8_t(q8_clamp(v[6] * inv))) << 16) | (uint32_t(uint8_t(q8_clamp(v[7] * inv))) << 24);
    reinterpret_cast<uint2 *>(dst)[gid * 32 + lane] = make_uint2(p0, p1);
}

static __device__ __forceinline__ void mb_init(uint64_t *m, int c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(m)), "r"(c));
}
static __device__ __forceinline__ void mb_expect(uint64_t *m, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(m)), "r"(bytes));
}
static __device__ __forceinline__ void mb_arrive(uint64_t *m) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared(m)));
}
static __device__ __forceinline__ void mb_wait(uint64_t *m, unsigned phase) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(m);
    asm volatile("{\n.reg .pred p;\nL1:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L1;\n}" :: "r"(a), "r"(phase));
}
static __device__ __forceinline__ void tma2d(void *dst, const CUtensorMap *tm, int x, int y, uint64_t *m) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(tm), "r"(x), "r"(y), "r"((unsigned)__cvta_generic_to_shared(m)) : "memory");
}
static __device__ __forceinline__ void ldsm4(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
static __device__ __forceinline__ void imma(int &d0, int &d1, int &d2, int &d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1,
    int c0, int c1, int c2, int c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
static __device__ __forceinline__ unsigned swz(int row, int col) {
    return (unsigned)(row * 128 + (col ^ ((row & 7) << 4)));
}

template <int BT_, int BR_, int WT_, int WR_, int ST_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int MT = BT / (WT * 16), MR = BR / (WR * 8);
    static constexpr int NT = (WT * WR + 1) * 32;
    static constexpr int SMEM = ST * (BT + BR) * BK + 2 * ST * 8 + 64;
};

template <class C>
static __global__ void __launch_bounds__(C::NT, 1)
tma_dense_w8a8_kernel(const __grid_constant__ CUtensorMap tmA,
                      const __grid_constant__ CUtensorMap tmW,
                      const float * __restrict__ sA,
                      const float * __restrict__ sW,
                      half * __restrict__ out,
                      int M, int N, int K) {
    extern __shared__ __align__(128) unsigned char sm[];
    unsigned char *act = sm;
    unsigned char *wt  = sm + C::ST * C::BT * BK;
    uint64_t *full  = reinterpret_cast<uint64_t *>(sm + C::ST * (C::BT + C::BR) * BK);
    uint64_t *empty = full + C::ST;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < C::ST; ++s) { mb_init(full + s, 1); mb_init(empty + s, C::WT * C::WR); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int tilesM = (M + C::BT - 1) / C::BT;
    const int tilesN = (N + C::BR - 1) / C::BR;
    const int numTiles = tilesM * tilesN;
    const int kTiles = K / BK;
    const int nBlocks256 = kTiles >> 1;

    auto decode_tile = [&](int idx, int &bm, int &bn) {
        constexpr int G = 8;
        const int groupTiles = tilesM * G;
        const int g = idx / groupTiles;
        const int firstN = g * G;
        const int gWidth = min(G, tilesN - firstN);
        const int inG = idx % groupTiles;
        bm = inG / gWidth;
        bn = firstN + (inG % gWidth);
    };

    if (threadIdx.x < 32) {
        if (threadIdx.x == 0) {
            int n = 0;
            for (int ti = int(blockIdx.x); ti < numTiles; ti += int(gridDim.x)) {
                int bm, bn; decode_tile(ti, bm, bn);
                const int m0 = bm * C::BT, n0 = bn * C::BR;
                for (int kt = 0; kt < kTiles; ++kt, ++n) {
                    const int st = n % C::ST;
                    mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                    mb_expect(full + st, (C::BT + C::BR) * BK);
                    tma2d(act + st * C::BT * BK, &tmA, kt * BK, m0, full + st);
                    tma2d(wt  + st * C::BR * BK, &tmW, kt * BK, n0, full + st);
                }
            }
        }
        return;
    }

    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / C::WR, wrw = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);

    int n = 0;
    for (int ti = int(blockIdx.x); ti < numTiles; ti += int(gridDim.x)) {
        int bm, bn; decode_tile(ti, bm, bn);
        const int m0 = bm * C::BT, n0 = bn * C::BR;

        float fAcc[C::MT][C::MR][4] = {};
        for (int kb = 0; kb < nBlocks256; ++kb) {
            int iAcc[C::MT][C::MR][4] = {};
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub, ++n) {
                const int st = n % C::ST;
                mb_wait(full + st, (n / C::ST) & 1u);
                const unsigned char *as = act + st * C::BT * BK, *ws = wt + st * C::BR * BK;
                unsigned af[2][C::MT][4], bf[2][C::MR][2];
                #pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(af[0][mt][0], af[0][mt][1], af[0][mt][2], af[0][mt][3], as + swz(wtk * (C::BT / C::WT) + mt * 16 + a_row, a_col));
                #pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2)
                    ldsm4(bf[0][mr][0], bf[0][mr][1], bf[0][mr + 1][0], bf[0][mr + 1][1], ws + swz(wrw * (C::BR / C::WR) + mr * 8 + b_row, b_col));
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int cur = ks & 1, nxt = cur ^ 1;
                    if (ks < 3) {
                        const int kc = (ks + 1) * 32;
                        #pragma unroll
                        for (int mt = 0; mt < C::MT; ++mt)
                            ldsm4(af[nxt][mt][0], af[nxt][mt][1], af[nxt][mt][2], af[nxt][mt][3], as + swz(wtk * (C::BT / C::WT) + mt * 16 + a_row, kc + a_col));
                        #pragma unroll
                        for (int mr = 0; mr < C::MR; mr += 2)
                            ldsm4(bf[nxt][mr][0], bf[nxt][mr][1], bf[nxt][mr + 1][0], bf[nxt][mr + 1][1], ws + swz(wrw * (C::BR / C::WR) + mr * 8 + b_row, kc + b_col));
                    }
                    #pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt)
                        #pragma unroll
                        for (int mr = 0; mr < C::MR; ++mr)
                            imma(iAcc[mt][mr][0], iAcc[mt][mr][1], iAcc[mt][mr][2], iAcc[mt][mr][3],
                                 af[cur][mt][0], af[cur][mt][1], af[cur][mt][2], af[cur][mt][3],
                                 bf[cur][mr][0], bf[cur][mr][1],
                                 iAcc[mt][mr][0], iAcc[mt][mr][1], iAcc[mt][mr][2], iAcc[mt][mr][3]);
                }
                if (lane == 0) mb_arrive(empty + st);
            }
            float sa0[C::MT], sa1[C::MT];
            #pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int r0 = m0 + wtk * (C::BT / C::WT) + mt * 16 + g;
                sa0[mt] = (r0     < M) ? __ldg(sA + size_t(r0) * nBlocks256 + kb)     : 0.0f;
                sa1[mt] = (r0 + 8 < M) ? __ldg(sA + size_t(r0 + 8) * nBlocks256 + kb) : 0.0f;
            }
            #pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int col = n0 + wrw * (C::BR / C::WR) + mr * 8 + c2;
                const float sw0 = (col     < N) ? __ldg(sW + size_t(col) * nBlocks256 + kb)     : 0.0f;
                const float sw1 = (col + 1 < N) ? __ldg(sW + size_t(col + 1) * nBlocks256 + kb) : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    fAcc[mt][mr][0] = __fmaf_rn(float(iAcc[mt][mr][0]), sa0[mt] * sw0, fAcc[mt][mr][0]);
                    fAcc[mt][mr][1] = __fmaf_rn(float(iAcc[mt][mr][1]), sa0[mt] * sw1, fAcc[mt][mr][1]);
                    fAcc[mt][mr][2] = __fmaf_rn(float(iAcc[mt][mr][2]), sa1[mt] * sw0, fAcc[mt][mr][2]);
                    fAcc[mt][mr][3] = __fmaf_rn(float(iAcc[mt][mr][3]), sa1[mt] * sw1, fAcc[mt][mr][3]);
                }
            }
        }
        #pragma unroll
        for (int mr = 0; mr < C::MR; ++mr) {
            const int col = n0 + wrw * (C::BR / C::WR) + mr * 8 + c2;
            if (col >= N) continue;
            #pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int r0 = m0 + wtk * (C::BT / C::WT) + mt * 16 + g, r1 = r0 + 8;
                if (r0 < M) *reinterpret_cast<half2 *>(out + size_t(r0) * N + col) = __floats2half2_rn(fAcc[mt][mr][0], fAcc[mt][mr][1]);
                if (r1 < M) *reinterpret_cast<half2 *>(out + size_t(r1) * N + col) = __floats2half2_rn(fAcc[mt][mr][2], fAcc[mt][mr][3]);
            }
        }
    }
}

static bool encode_tmap(CUtensorMap &tm, void *ptr, int rows, int cols, int boxR, int boxC) {
    uint64_t gdim[2] = {uint64_t(cols), uint64_t(rows)};
    uint64_t gstr[1] = {uint64_t(cols)};
    uint32_t bdim[2] = {uint32_t(boxC), uint32_t(boxR)};
    uint32_t estr[2] = {1, 1};
    return cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr,
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class C>
static void launch_dense_tma(const CUtensorMap &tmA, const CUtensorMap &tmW,
                             const float *sA, const float *sW, half *out,
                             int M, int N, int K, int device, int smCount, cudaStream_t stream) {
    static std::once_flag initFlags[GGML_CUDA_MAX_DEVICES];
    auto *fn = tma_dense_w8a8_kernel<C>;
    std::call_once(initFlags[device], [fn]() {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    });
    const int totalTiles = ((M + C::BT - 1) / C::BT) * ((N + C::BR - 1) / C::BR);
    const int grid = std::min(totalTiles, smCount);
    fn<<<grid, C::NT, C::SMEM, stream>>>(tmA, tmW, sA, sW, out, M, N, K);
}

static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} // namespace dense_w8a8_sm120

bool TryRunDenseLinearW8A8Sm120(
        const half *input, const void *const *weights, half *const *outputs,
        const int *types, const int *widths, int jobs,
        int rows, int cols, size_t maxScratchBytes,
        const FastllmCudaGGUFProjectionHooks *hooks, cudaStream_t stream) {
    using namespace dense_w8a8_sm120;
    if (jobs <= 0 || jobs > 8 || rows < 256 || cols < 256 || (cols % 256) != 0) return false;
    if (FastllmCudaGraphIsCapturing()) return false;
    if ((reinterpret_cast<uintptr_t>(input) & 15u) != 0u) return false;

    const int device = ggml_cuda_get_device();
    const auto &devInfo = ggml_cuda_info().devices[device];
    if (devInfo.cc != 1200 || devInfo.smpbo < 98 * 1024) return false;

    int maxN = 0;
    for (int j = 0; j < jobs; ++j) {
        const int t = types[j];
        if (t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q5_K &&
            t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q6_K && t != GGML_TYPE_IQ4_XS) return false;
        if (!weights[j] || !outputs[j]) return false;
        if ((reinterpret_cast<uintptr_t>(weights[j]) & 3u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(outputs[j]) & 15u) != 0u) return false;
        if (widths[j] < 512 || (widths[j] % 128) != 0) return false;
        maxN = std::max(maxN, widths[j]);
    }
    if (maxN < 1024 && rows < 4096) return false;

    const int nScaleCols = (cols / 256);

    const size_t bytesAq = align256(size_t(rows) * cols);
    const size_t bytesAs = align256(size_t(rows) * nScaleCols * sizeof(float));
    const size_t bytesWq = align256(size_t(maxN) * cols);
    const size_t bytesWs = align256(size_t(maxN) * nScaleCols * sizeof(float));
    const size_t totalBytes = bytesAq + bytesAs + bytesWq + bytesWs;
    if (totalBytes > maxScratchBytes) return false;

    uint8_t *scratch = nullptr;
    if (FastllmCudaTryMalloc(reinterpret_cast<void **>(&scratch), totalBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        return false;
    }

    int8_t *dAq = reinterpret_cast<int8_t *>(scratch);
    float  *dAs = reinterpret_cast<float *>(scratch + bytesAq);
    int8_t *dWq = reinterpret_cast<int8_t *>(scratch + bytesAq + bytesAs);
    float  *dWs = reinterpret_cast<float *>(scratch + bytesAq + bytesAs + bytesWq);

    CUtensorMap tmA{}, weightMaps[8];
    bool valid = encode_tmap(tmA, dAq, rows, cols, 64, BK);
    for (int j = 0; j < jobs && valid; ++j)
        valid = encode_tmap(weightMaps[j], dWq, widths[j], cols, 128, BK);
    if (!valid) {
        FastllmCudaFree(scratch);
        return false;
    }

    const bool hasHooks = hooks && (hooks->preparing || hooks->prepared || hooks->projected);
    if (hasHooks && hooks->preparing) hooks->preparing();

    const size_t nb = size_t(rows) * (cols / 256);
    quant_act_dense<<<static_cast<unsigned int>((nb + 7) / 8), 256, 0, stream>>>(input, dAq, dAs, rows, cols);
    if (hasHooks && hooks->prepared) hooks->prepared();

    for (int j = 0; j < jobs; ++j) {
        const int N = widths[j];
        const int t = types[j];
        const size_t nb256 = size_t(N) * (cols / 256);
        if (t == GGML_TYPE_Q8_0) {
            decode_q8_0_w8_blk<<<static_cast<unsigned int>((nb256 + 7) / 8), 256, 0, stream>>>(weights[j], dWq, dWs, nb256);
        } else if (t == GGML_TYPE_IQ4_XS) {
            decode_kquant_w8_blk<GGML_TYPE_IQ4_XS><<<static_cast<unsigned int>((nb256 + 7) / 8), 256, 0, stream>>>(weights[j], dWq, dWs, nb256);
        } else if (t == GGML_TYPE_Q5_K) {
            decode_kquant_w8_blk<GGML_TYPE_Q5_K><<<static_cast<unsigned int>((nb256 + 7) / 8), 256, 0, stream>>>(weights[j], dWq, dWs, nb256);
        } else if (t == GGML_TYPE_Q4_K) {
            decode_kquant_w8_blk<GGML_TYPE_Q4_K><<<static_cast<unsigned int>((nb256 + 7) / 8), 256, 0, stream>>>(weights[j], dWq, dWs, nb256);
        } else {
            decode_kquant_w8_blk<GGML_TYPE_Q6_K><<<static_cast<unsigned int>((nb256 + 7) / 8), 256, 0, stream>>>(weights[j], dWq, dWs, nb256);
        }

        const auto &tmW = weightMaps[j];

        using C64  = Cfg<64,  128, 2, 4, 3>;
        launch_dense_tma<C64>(tmA, tmW, dAs, dWs, outputs[j], rows, N, cols, device, devInfo.nsm, stream);
        if (hasHooks && hooks->projected) hooks->projected(j);
    }

    FastllmCudaFree(scratch);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace fastllm_gguf_mmq
