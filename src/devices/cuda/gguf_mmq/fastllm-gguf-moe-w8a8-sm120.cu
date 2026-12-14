// SM120 (Blackwell) TMA Warp-Specialized Hybrid W8A8 INT8 Tensor-Core GGUF MoE Prefill
// Hot experts (count >= hotThresh): on-the-fly chunked GGUF -> W8 decode overlapped with
//   SM120 2D TMA + IMMA.16832.S8.S8 grouped GEMM with block-256 scales.
// Cold experts (0 < count < hotThresh): asynchronous vectorized Q8_1 quant/SwiGLU +
//   compact Stream-K MMQ on a disjoint partition of the shared workspace.
// Zero extra persistent GPU memory; uses one scale per 256 values.

#include "fastllm-gguf-w8a8.h"
#include "fastllm-cuda.cuh"
#include "fastllm-gguf-mmq-common.cuh"
#include "fastllm-gguf-mmq-io.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace fastllm_gguf_mmq {
#include "mmq.cuh"
} // namespace fastllm_gguf_mmq

namespace fastllm_gguf_mmq {
namespace w8a8_sm120 {

static constexpr int BK = 128;
static constexpr int kTileRows = 32;
static constexpr int kMmqTile = 16; // must match grouped_moe::kTile
static constexpr int kMaxExp = 1024;
static constexpr int kMaxChunkTiles = 20480;
static constexpr int kMaxChunks = 64;
static constexpr int kHostTileSlots = 32;

static inline size_t Align256(size_t n) { return (n + 255) & ~size_t(255); }

static constexpr bool IsLowBitIQ(int t) {
    return t == GGML_TYPE_IQ1_M || t == GGML_TYPE_IQ2_XXS ||
           t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S;
}

static bool IsKQuantType(int t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static bool IsSupportedWeightType(int t) {
    return IsKQuantType(t) || IsLowBitIQ(t) || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS;
}

static bool NeedsDs4Type(int t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K;
}

static int DefaultHotThresh(int gt, int dt) {
    return IsLowBitIQ(gt) || IsLowBitIQ(dt) || (IsKQuantType(gt) && IsKQuantType(dt)) ? 64 : 128;
}

static void ChooseChunkPlan(int rows, int &chunk0, int &chunkSize) {
    if (rows >= 4096) { chunk0 = 8; chunkSize = 32; }
    else { chunk0 = 8; chunkSize = 16; }
}

struct alignas(64) TmaDesc { unsigned long long w[16]; };
using EncodeFn = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
                              const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                              const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static bool encode_tmap(TmaDesc *out, const void *base, int64_t rows, int64_t cols, int boxRows) {
    static EncodeFn fn = []() -> EncodeFn {
        void *fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    if (!fn) return false;
    CUtensorMap m{};
    const cuuint64_t dim[2] = {cuuint64_t(cols), cuuint64_t(rows)};
    const cuuint64_t str[1] = {cuuint64_t(cols)};
    const cuuint32_t box[2] = {cuuint32_t(BK), cuuint32_t(boxRows)};
    const cuuint32_t es[2] = {1, 1};
    CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(base), dim, str, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    memcpy(out, &m, sizeof(m));
    return true;
}

__device__ __forceinline__ unsigned su(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(unsigned long long *b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long *b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 :: "r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long *b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void *dst, const TmaDesc *map, int k, int row, unsigned long long *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(su(dst)), "l"(map), "r"(k), "r"(row), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ int sw128(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

struct TmaTile {
    int tok0;
    int tokEnd;
    int wRow0;
    int outCol0;
    int slot;
};

template<int BT_, int BR_, int WT_, int WR_, int ST_, int OCC_ = 1>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_, OCC = OCC_;
    static constexpr int NT = WT * WR * 32 + 32;
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int SMEM = ACT + WGT + 2 * ST * 8;
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && MR % 2 == 0 && SMEM <= 99 * 1024);
};

using CfgSm64   = Cfg<64,  128, 2, 4, 3, 1>;
using CfgTiny32 = Cfg<32,  128, 1, 4, 2, 2>;

struct GemmParams {
    TmaDesc tmA;
    TmaDesc tmW;
    const TmaTile *tiles;
    const float *aScale;
    const float *wScale;
    half *dst;
    int numTiles;
    int kTiles;
    int outCols;
    int capacity;
};

template<class C>
__global__ void __launch_bounds__(C::NT, C::OCC)
tma_grouped_w8a8_kernel(const __grid_constant__ GemmParams p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char *act = raw, *wt = raw + C::ACT;
    unsigned long long *full = reinterpret_cast<unsigned long long *>(raw + C::ACT + C::WGT);
    unsigned long long *empty = full + C::ST;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < C::ST; ++s) { mb_init(full + s, 1); mb_init(empty + s, C::WT * C::WR); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        if (threadIdx.x == 0) {
            int n = 0;
            for (int ti = int(blockIdx.x); ti < p.numTiles; ti += int(gridDim.x)) {
                const TmaTile t = p.tiles[ti];
                for (int kt = 0; kt < p.kTiles; ++kt, ++n) {
                    const int st = n % C::ST;
                    mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                    mb_expect(full + st, (C::BT + C::BR) * BK);
                    tma2d(act + st * C::BT * BK, &p.tmA, kt * BK, t.tok0,  full + st);
                    tma2d(wt  + st * C::BR * BK, &p.tmW, kt * BK, t.wRow0, full + st);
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
    const int nBlocks256 = p.kTiles >> 1;

    int n = 0;
    for (int ti = int(blockIdx.x); ti < p.numTiles; ti += int(gridDim.x)) {
        const TmaTile tile = p.tiles[ti];
        float fAcc[C::MT][C::MR][4] = {};
        for (int b256 = 0; b256 < nBlocks256; ++b256) {
            int iAcc[C::MT][C::MR][4] = {};
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub, ++n) {
                const int st = n % C::ST;
                mb_wait(full + st, (n / C::ST) & 1u);
                const unsigned char *as = act + st * C::BT * BK, *ws = wt + st * C::BR * BK;
                unsigned af[2][C::MT][4], bf[2][C::MR][2];
                auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
                    #pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt)
                        ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                              su(as + sw128(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
                    #pragma unroll
                    for (int mr = 0; mr < C::MR; mr += 2)
                        ldsm4(b[mr][0], b[mr][1], b[mr+1][0], b[mr+1][1],
                              su(ws + sw128(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
                };
                load(0, af[0], bf[0]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int s = ks & 1;
                    if (ks + 1 < 4) load(ks + 1, af[s ^ 1], bf[s ^ 1]);
                    #pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt)
                        #pragma unroll
                        for (int mr = 0; mr < C::MR; ++mr)
                            mma_s8(iAcc[mt][mr], af[s][mt][0], af[s][mt][1], af[s][mt][2], af[s][mt][3],
                                   bf[s][mr][0], bf[s][mr][1]);
                }
                __syncwarp();
                if (lane == 0) mb_arrive(empty + st);
            }
            const float *wsPtr = p.wScale + size_t(tile.slot * nBlocks256 + b256) * p.outCols + tile.outCol0 + wrw * C::WROW + c2;
            float2 swv[C::MR];
            #pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) swv[mr] = __ldg(reinterpret_cast<const float2 *>(wsPtr + mr * 8));
            const float *asPtr = p.aScale + size_t(b256) * p.capacity;
            #pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int t0 = tile.tok0 + wtk * C::WTOK + mt * 16 + g, t1 = t0 + 8;
                const float sa0 = (t0 < tile.tokEnd) ? __ldg(asPtr + t0) : 0.0f;
                const float sa1 = (t1 < tile.tokEnd) ? __ldg(asPtr + t1) : 0.0f;
                #pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    fAcc[mt][mr][0] = __fmaf_rn(float(iAcc[mt][mr][0]), sa0 * swv[mr].x, fAcc[mt][mr][0]);
                    fAcc[mt][mr][1] = __fmaf_rn(float(iAcc[mt][mr][1]), sa0 * swv[mr].y, fAcc[mt][mr][1]);
                    fAcc[mt][mr][2] = __fmaf_rn(float(iAcc[mt][mr][2]), sa1 * swv[mr].x, fAcc[mt][mr][2]);
                    fAcc[mt][mr][3] = __fmaf_rn(float(iAcc[mt][mr][3]), sa1 * swv[mr].y, fAcc[mt][mr][3]);
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
            const int t0 = tile.tok0 + wtk * C::WTOK + mt * 16 + g, t1 = t0 + 8;
            const bool v0 = (t0 < tile.tokEnd), v1 = (t1 < tile.tokEnd);
            #pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int col = tile.outCol0 + wrw * C::WROW + mr * 8 + c2;
                if (v0) *reinterpret_cast<half2 *>(p.dst + size_t(t0) * p.outCols + col) =
                            __floats2half2_rn(fAcc[mt][mr][0], fAcc[mt][mr][1]);
                if (v1) *reinterpret_cast<half2 *>(p.dst + size_t(t1) * p.outCols + col) =
                            __floats2half2_rn(fAcc[mt][mr][2], fAcc[mt][mr][3]);
            }
        }
    }
}

template<class C>
static void launch_tma(const GemmParams &p, int device, int smCount, cudaStream_t stream) {
    if (p.numTiles <= 0) return;
    static std::once_flag initFlags[GGML_CUDA_MAX_DEVICES];
    auto *fn = tma_grouped_w8a8_kernel<C>;
    std::call_once(initFlags[device], [fn]() {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    });
    const int grid = std::min(p.numTiles, smCount * C::OCC);
    fn<<<grid, C::NT, C::SMEM, stream>>>(p);
}

// ---------- Direct SIMD Integer-Max GGUF -> W8 Decoders ----------
static __device__ __forceinline__ uint32_t load_u1_b2(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) return __ldg(a);
    return __funnelshift_r(__ldg(a), __ldg(a + 1), 16);
}
static __device__ __forceinline__ uint2 load_u2_b2(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) return make_uint2(__ldg(a), __ldg(a + 1));
    const uint32_t w0 = __ldg(a), w1 = __ldg(a + 1), w2 = __ldg(a + 2);
    return make_uint2(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16));
}
static __device__ __forceinline__ uint32_t max_u8x8(uint32_t a, uint32_t b) {
    uint32_t m4 = __vmaxu4(a, b);
    uint32_t m2 = __vmaxu4(m4, m4 >> 16);
    return __vmaxu4(m2, m2 >> 8) & 0xFFu;
}
static __device__ __forceinline__ uint32_t sign_mask4(uint32_t s4) {
    return (((s4 & 1u) ? 0x000000FFu : 0u) |
            ((s4 & 2u) ? 0x0000FF00u : 0u) |
            ((s4 & 4u) ? 0x00FF0000u : 0u) |
            ((s4 & 8u) ? 0xFF000000u : 0u));
}

template<ggml_type Type>
struct FastDecoded8 {
    static constexpr bool kIntPacked = IsLowBitIQ(Type) || Type == GGML_TYPE_IQ3_XXS ||
                                       Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ4_XS;
    uint32_t q0, q1;
    float dSub;
    float v[8];
    float amax;

    __device__ __forceinline__ void decode(const uint8_t *wBase, int row, int blocksPerRow, int blk,
                                           int sub, int k, const uint32_t *sGrid, float &outD) {
        if constexpr (Type == GGML_TYPE_IQ1_M) {
            const auto *b = reinterpret_cast<const block_iq1_m *>(wBase) + size_t(row) * blocksPerRow + blk;
            const auto *sc = reinterpret_cast<const uint16_t *>(b->scales);
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
            outD = __half2float(scale.f16) * 0.125f;
            dSub = float(1 + 2 * ((sc[sub / 2] >> (6 * (sub & 1) + 3 * (k / 2))) & 7));
            const int high = b->qh[2 * sub + k / 2] >> (4 * (k & 1));
            const uint64_t grid = iq1s_grid[b->qs[4 * sub + k] | ((high & 7) << 8)];
            // Keep the signed 1/8 offset exact until the block-wide W8 rounding.
            const uint32_t delta = (high & 8) ? 0xffffffffu : 0x01010101u;
            q0 = __vadd4((uint32_t(grid) << 3) & 0xf8f8f8f8u, delta);
            q1 = __vadd4((uint32_t(grid >> 32) << 3) & 0xf8f8f8f8u, delta);
            amax = float(max_u8x8(__vabs4(q0), __vabs4(q1))) * dSub;
        } else if constexpr (Type == GGML_TYPE_IQ2_XXS || Type == GGML_TYPE_IQ2_XS || Type == GGML_TYPE_IQ2_S) {
            const size_t offset = size_t(row) * blocksPerRow + blk;
            const int i = sub * 4 + k;
            uint64_t grid;
            uint32_t signs;
            if constexpr (Type == GGML_TYPE_IQ2_XXS) {
                const auto *b = reinterpret_cast<const block_iq2_xxs *>(wBase) + offset;
                const auto *qs = reinterpret_cast<const uint8_t *>(b->qs + 4 * sub);
                const uint32_t aux = load_u1_b2(qs + 4);
                grid = iq2xxs_grid[qs[k]];
                signs = ksigns_iq2xs[(aux >> (7 * k)) & 127];
                outD = __half2float(b->d) * 0.25f;
                dSub = 0.5f + float(aux >> 28);
            } else {
                using Block = std::conditional_t<Type == GGML_TYPE_IQ2_XS, block_iq2_xs, block_iq2_s>;
                const auto *b = reinterpret_cast<const Block *>(wBase) + offset;
                if constexpr (Type == GGML_TYPE_IQ2_XS) {
                    grid = iq2xs_grid[b->qs[i] & 511];
                    signs = ksigns_iq2xs[b->qs[i] >> 9];
                } else {
                    grid = iq2s_grid[b->qs[i] | ((b->qh[sub] << (8 - 2 * k)) & 0x300)];
                    signs = b->qs[QK_K / 8 + i];
                }
                outD = __half2float(b->d) * 0.25f;
                dSub = 0.5f + float((b->scales[sub] >> (4 * (k / 2))) & 15);
            }
            const uint32_t lo = uint32_t(grid), hi = uint32_t(grid >> 32);
            const uint32_t m0 = sign_mask4(signs), m1 = sign_mask4(signs >> 4);
            q0 = (lo ^ m0) + (m0 & 0x01010101u);
            q1 = (hi ^ m1) + (m1 & 0x01010101u);
            amax = float(max_u8x8(lo, hi)) * dSub;
        } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
            const block_iq3_xxs *b = reinterpret_cast<const block_iq3_xxs *>(wBase) + size_t(row) * blocksPerRow + blk;
            const uint8_t *qs = b->qs, *scAndSgn = b->qs + QK_K / 4;
            const uint32_t aux32 = load_u1_b2(scAndSgn + 4 * sub);
            outD = __half2float(__ldg(&b->d)) * 0.5f;
            dSub = 0.5f + float(aux32 >> 28);
            const uint16_t qPair = __ldg(reinterpret_cast<const uint16_t *>(qs + 8 * sub + 2 * k));
            const uint32_t g0 = sGrid[qPair & 0xFFu], g1 = sGrid[qPair >> 8];
            const uint32_t sgn = __ldg(&ksigns_iq2xs[(aux32 >> (7 * k)) & 0x7Fu]);
            const uint32_t m0 = sign_mask4(sgn), m1 = sign_mask4(sgn >> 4);
            q0 = (g0 ^ m0) + (m0 & 0x01010101u);
            q1 = (g1 ^ m1) + (m1 & 0x01010101u);
            amax = float(max_u8x8(g0, g1)) * dSub;
        } else if constexpr (Type == GGML_TYPE_IQ3_S) {
            const block_iq3_s *b = reinterpret_cast<const block_iq3_s *>(wBase) + size_t(row) * blocksPerRow + blk;
            const uint16_t qPair = __ldg(reinterpret_cast<const uint16_t *>(b->qs + 8 * sub + 2 * k));
            const uint32_t qh = uint32_t(__ldg(&b->qh[sub]));
            const uint32_t signs = uint32_t(__ldg(&b->signs[4 * sub + k]));
            const uint32_t g0 = sGrid[(qPair & 0xFFu) | ((qh << (8 - 2 * k)) & 0x100u)];
            const uint32_t g1 = sGrid[(qPair >> 8)    | ((qh << (7 - 2 * k)) & 0x100u)];
            const int ls = 1 + 2 * int((__ldg(&b->scales[sub >> 1]) >> ((sub & 1) * 4)) & 0xFu);
            outD = __half2float(__ldg(&b->d));
            dSub = float(ls);
            const uint32_t m0 = sign_mask4(signs), m1 = sign_mask4(signs >> 4);
            q0 = (g0 ^ m0) + (m0 & 0x01010101u);
            q1 = (g1 ^ m1) + (m1 & 0x01010101u);
            amax = float(max_u8x8(g0, g1)) * dSub;
        } else if constexpr (Type == GGML_TYPE_IQ4_XS) {
            const block_iq4_xs *b = reinterpret_cast<const block_iq4_xs *>(wBase) + size_t(row) * blocksPerRow + blk;
            const int ls = int((__ldg(&b->scales_l[sub >> 1]) >> ((sub & 1) * 4)) & 0xFu)
                         | (int((__ldg(&b->scales_h) >> (2 * sub)) & 3u) << 4);
            outD = __half2float(__ldg(&b->d));
            dSub = float(ls - 32);
            const uint8_t *q = b->qs + 16 * sub;
            const uint2 q8 = load_u2_b2(q + (k & 1) * 8);
            const int sh = (k >> 1) * 4;
            auto map4 = [&](uint32_t w) -> uint32_t {
                uint32_t r = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    r |= (uint32_t(uint8_t(kvalues_iq4nl[(w >> (8 * i + sh)) & 0xFu])) << (8 * i));
                return r;
            };
            q0 = map4(q8.x);
            q1 = map4(q8.y);
            amax = float(max_u8x8(__vabs4(q0), __vabs4(q1))) * fabsf(dSub);
        } else if constexpr (Type == GGML_TYPE_Q4_K) {
            outD = 1.0f; dSub = 1.0f;
            const block_q4_K *b = reinterpret_cast<const block_q4_K *>(wBase) + size_t(row) * blocksPerRow + blk;
            const int chunk64 = sub >> 1, shift = (sub & 1) * 4;
            const unsigned sc = sub < 4 ? (__ldg(&b->scales[sub]) & 63u)
                : ((__ldg(&b->scales[sub + 4]) & 15u) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4));
            const unsigned m = sub < 4 ? (__ldg(&b->scales[sub + 4]) & 63u)
                : ((__ldg(&b->scales[sub + 4]) >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4));
            const float2 dm = __half22float2(__ldg(&b->dm));
            const float d = dm.x * float(sc), minv = dm.y * float(m);
            const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
            const uint32_t w0 = __ldg(qs32 + k * 2 + 0), w1 = __ldg(qs32 + k * 2 + 1);
            amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]     = __fmaf_rn(d, float((w0 >> (i * 8 + shift)) & 0xFu), -minv);
                v[i + 4] = __fmaf_rn(d, float((w1 >> (i * 8 + shift)) & 0xFu), -minv);
                amax = fmaxf(amax, fmaxf(fabsf(v[i]), fabsf(v[i + 4])));
            }
        } else if constexpr (Type == GGML_TYPE_Q5_K) {
            outD = 1.0f; dSub = 1.0f;
            const block_q5_K *b = reinterpret_cast<const block_q5_K *>(wBase) + size_t(row) * blocksPerRow + blk;
            const int chunk64 = sub >> 1, shift = (sub & 1) * 4;
            const unsigned sc = sub < 4 ? (__ldg(&b->scales[sub]) & 63u)
                : ((__ldg(&b->scales[sub + 4]) & 15u) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4));
            const unsigned m = sub < 4 ? (__ldg(&b->scales[sub + 4]) & 63u)
                : ((__ldg(&b->scales[sub + 4]) >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4));
            const float2 dm = __half22float2(__ldg(&b->dm));
            const float d = dm.x * float(sc), minv = dm.y * float(m);
            const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
            const uint32_t *qh32 = reinterpret_cast<const uint32_t *>(b->qh);
            const uint32_t w0 = __ldg(qs32 + k * 2 + 0), w1 = __ldg(qs32 + k * 2 + 1);
            const uint32_t h0 = __ldg(qh32 + k * 2 + 0), h1 = __ldg(qh32 + k * 2 + 1);
            amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]     = __fmaf_rn(d, float(((w0 >> (i * 8 + shift)) & 0xFu) | (((h0 >> (i * 8 + sub)) & 1u) << 4)), -minv);
                v[i + 4] = __fmaf_rn(d, float(((w1 >> (i * 8 + shift)) & 0xFu) | (((h1 >> (i * 8 + sub)) & 1u) << 4)), -minv);
                amax = fmaxf(amax, fmaxf(fabsf(v[i]), fabsf(v[i + 4])));
            }
        } else if constexpr (Type == GGML_TYPE_Q6_K) {
            const block_q6_K *b = reinterpret_cast<const block_q6_K *>(wBase) + size_t(row) * blocksPerRow + blk;
            outD = __half2float(__ldg(&b->d));
            const int h128 = sub >> 2, qtr = sub & 3;
            const uint8_t *qlSrc = b->ql + h128 * 64 + (qtr & 1) * 32 + k * 8;
            const uint8_t *qhSrc = b->qh + h128 * 32 + k * 8;
            const int qlShift = (qtr & 2) * 2, qhShift = qtr * 2;
            const float dSc = outD * float(__ldg(&b->scales[2 * sub + (k >> 1)]));
            const uint2 ql = load_u2_b2(qlSrc), qh = load_u2_b2(qhSrc);
            amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int x0 = int(((ql.x >> (i * 8 + qlShift)) & 0xFu) | (((qh.x >> (i * 8 + qhShift)) & 3u) << 4)) - 32;
                int x1 = int(((ql.y >> (i * 8 + qlShift)) & 0xFu) | (((qh.y >> (i * 8 + qhShift)) & 3u) << 4)) - 32;
                v[i] = dSc * float(x0); v[i + 4] = dSc * float(x1);
                amax = fmaxf(amax, fmaxf(fabsf(v[i]), fabsf(v[i + 4])));
            }
            outD = 1.0f; dSub = 1.0f;
        }
    }

    __device__ __forceinline__ uint2 quantize(float invS) const {
        uint2 pk;
        int8_t *pb = reinterpret_cast<int8_t *>(&pk);
        if constexpr (kIntPacked) {
            const float f = dSub * invS;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int a = __float2int_rn(float(int8_t((q0 >> (8 * i)) & 0xFFu)) * f);
                int b = __float2int_rn(float(int8_t((q1 >> (8 * i)) & 0xFFu)) * f);
                pb[i]     = int8_t(max(-127, min(127, a)));
                pb[i + 4] = int8_t(max(-127, min(127, b)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                pb[i] = int8_t(max(-127, min(127, __float2int_rn(v[i] * invS))));
        }
        return pk;
    }
};

template<ggml_type Type>
__global__ void __launch_bounds__(256, 4)
DecodeFastW8Blk(const uint8_t *const * __restrict__ weights, int part,
                int8_t * __restrict__ dstQ, float * __restrict__ dstScale,
                const int * __restrict__ expertIds, int numExperts, int rowsPerExpert, int cols) {
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_S) ? 512 : ((Type == GGML_TYPE_IQ3_XXS) ? 256 : 1);
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_S) {
        sGrid[threadIdx.x] = __ldg(&iq3s_grid[threadIdx.x]);
        sGrid[threadIdx.x + 256] = __ldg(&iq3s_grid[threadIdx.x + 256]);
        __syncthreads();
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blocksPerRow = cols >> 8, blocksPerExp = rowsPerExpert * blocksPerRow;
    const int gid = blockIdx.x * 8 + warp;
    if (gid >= numExperts * blocksPerExp) return;
    const int slot = gid / blocksPerExp, rem = gid - slot * blocksPerExp;
    const int row = rem / blocksPerRow, blk = rem - row * blocksPerRow;
    const int e = __ldg(&expertIds[slot]);
    const uint8_t *wBase = weights[2 * e + part];
    const int sub = lane >> 2, k = lane & 3;

    FastDecoded8<Type> dec;
    float outD = 1.0f;
    dec.decode(wBase, row, blocksPerRow, blk, sub, k, sGrid, outD);
    float amax = dec.amax;
    #pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    if (lane == 0)
        dstScale[size_t(slot * blocksPerRow + blk) * rowsPerExpert + row] =
            (FastDecoded8<Type>::kIntPacked ? outD : 1.0f) * (amax / 127.0f);
    const float invS = amax > 0.0f ? (127.0f / amax) : 0.0f;
    *reinterpret_cast<uint2 *>(dstQ + (size_t(slot) * rowsPerExpert + row) * cols + blk * 256 + sub * 32 + k * 8) =
        dec.quantize(invS);
}

static void launch_decode(int type, const uint8_t *const *weights, int part,
                          int8_t *dstQ, float *dstScale, const int *expertIds,
                          int numExperts, int rowsPerExpert, int cols, cudaStream_t stream) {
    if (numExperts <= 0) return;
    auto dispatch = [&](auto tag) {
        constexpr ggml_type T = decltype(tag)::value;
        const int grid = (numExperts * rowsPerExpert * (cols >> 8) + 7) / 8;
        DecodeFastW8Blk<T><<<grid, 256, 0, stream>>>(
            weights, part, dstQ, dstScale, expertIds, numExperts, rowsPerExpert, cols);
    };
    switch (type) {
        case GGML_TYPE_IQ1_M:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{}); break;
        case GGML_TYPE_IQ2_XXS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); break;
        case GGML_TYPE_IQ2_XS:  dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{}); break;
        case GGML_TYPE_IQ2_S:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{}); break;
        case GGML_TYPE_IQ3_XXS: dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); break;
        case GGML_TYPE_IQ3_S:   dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{}); break;
        case GGML_TYPE_IQ4_XS:  dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); break;
        case GGML_TYPE_Q4_K:    dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q5_K:    dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
        case GGML_TYPE_Q6_K:    dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); break;
    }
}

// ---------- Partitioned Routing (Hot [0..hotTotal), Cold [hotTotal..activeRows)) ----------
__global__ void RouteCount(const int *indices, const uint8_t *const *weights, int *counts, int routes, int experts) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    int e = indices[r];
    if (e >= 0 && e < experts && weights[2 * e] && weights[2 * e + 1]) atomicAdd(counts + e, 1);
}

__global__ void RoutePrefixPartition(const int *counts, int *offsets, int *coldOffsets, int experts, int hotThresh) {
    __shared__ int sHot[kMaxExp], sCold[kMaxExp];
    const int e = threadIdx.x;
    const int c = (e < experts) ? counts[e] : 0;
    const int pad = (c > 0) ? ((c + kTileRows - 1) / kTileRows) * kTileRows : 0;
    const bool isHot = (c > 0 && c >= hotThresh);
    const bool isCold = (c > 0 && c < hotThresh);
    sHot[e]  = isHot  ? pad : 0;
    sCold[e] = isCold ? pad : 0;
    __syncthreads();
    for (int step = 1; step < int(blockDim.x); step <<= 1) {
        int ph = (e >= step) ? sHot[e - step] : 0;
        int pc = (e >= step) ? sCold[e - step] : 0;
        __syncthreads();
        sHot[e]  += ph;
        sCold[e] += pc;
        __syncthreads();
    }
    const int hotTotal  = sHot[experts - 1];
    const int coldTotal = sCold[experts - 1];
    if (e < experts) {
        if (isHot) {
            offsets[e] = sHot[e] - pad;
            coldOffsets[e] = 0;
        } else if (isCold) {
            const int cOff = sCold[e] - pad;
            offsets[e] = hotTotal + cOff;
            coldOffsets[e] = cOff;
        } else {
            offsets[e] = 0;
            coldOffsets[e] = 0;
        }
        if (e == experts - 1) {
            offsets[experts]     = hotTotal + coldTotal;
            offsets[experts + 1] = hotTotal;
            offsets[experts + 2] = coldTotal;
        }
    }
}

__global__ void RouteScatter(const int *indices, const uint8_t *const *weights, const int *offsets,
                             int *cursors, int *groupRoutes, int *routeGroups, int routes, int experts) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    int e = indices[r];
    int pos = -1;
    if (e >= 0 && e < experts && weights[2 * e] && weights[2 * e + 1]) {
        pos = offsets[e] + atomicAdd(cursors + e, 1);
        groupRoutes[pos] = r;
    }
    routeGroups[r] = pos;
}

// ---------- Activation Quant, Gather, SwiGLU, Reduce ----------
__global__ void QuantTok(const half * __restrict__ input, int8_t * __restrict__ qTok,
                         float * __restrict__ sTok, int rows, int hidden) {
    const int row = blockIdx.x; if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nB = hidden >> 8;
    for (int b = warp; b < nB; b += 8) {
        const int col = b * 256 + lane * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(input + size_t(row) * hidden + col));
        const half *h = reinterpret_cast<const half *>(&raw);
        float vf[8]; float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { vf[i] = __half2float(h[i]); amax = fmaxf(amax, fabsf(vf[i])); }
        #pragma unroll
        for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        if (lane == 0) sTok[size_t(row) * nB + b] = amax / 127.0f;
        const float invS = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint2 pk; int8_t *pb = reinterpret_cast<int8_t *>(&pk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) pb[i] = int8_t(max(-127, min(127, __float2int_rn(vf[i] * invS))));
        *reinterpret_cast<uint2 *>(qTok + size_t(row) * hidden + col) = pk;
    }
}

__global__ void GatherHot(const int8_t * __restrict__ qTok, const float * __restrict__ sTok,
                          int8_t * __restrict__ dstQ, float * __restrict__ dstS,
                          const int * __restrict__ groupRoutes, int row0, int hotTotal,
                          int hidden, int scaleCap, int topk) {
    const int row = row0 + blockIdx.x;
    if (row >= hotTotal) return;
    const int route = groupRoutes[row];
    const int h16 = hidden >> 4;
    const int nS = (hidden >> 8);
    uint4 *dst = reinterpret_cast<uint4 *>(dstQ + size_t(row) * hidden);
    if (route < 0) {
        for (int s = threadIdx.x; s < nS; s += blockDim.x) dstS[size_t(s) * scaleCap + row] = 0.0f;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int c = threadIdx.x; c < h16; c += blockDim.x) dst[c] = z;
        return;
    }
    const int tok = route / topk;
    for (int s = threadIdx.x; s < nS; s += blockDim.x) dstS[size_t(s) * scaleCap + row] = sTok[size_t(tok) * nS + s];
    const uint4 *src = reinterpret_cast<const uint4 *>(qTok + size_t(tok) * hidden);
    for (int c = threadIdx.x; c < h16; c += blockDim.x) dst[c] = __ldg(src + c);
}

template<bool Ds4>
__global__ void QuantGatherColdVec(const half * __restrict__ input, block_q8_1_mmq * __restrict__ outQ,
                                   const int * __restrict__ groupRoutes, int row0, int hotTotal, int coldTotal,
                                   int hidden, int topk) {
    const int cRow = row0 + blockIdx.x;
    if (cRow >= coldTotal) return;
    const int route = groupRoutes[hotTotal + cRow];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 3, sl = lane & 7;
    const int numB128 = hidden >> 7;
    const half *srcRow = (route >= 0) ? (input + size_t(route / topk) * hidden) : nullptr;
    for (int b = warp; b < numB128; b += 4) {
        auto &q = outQ[size_t(b) * coldTotal + cRow];
        float xf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (srcRow) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(srcRow + b * 128 + sb * 32 + sl * 4));
            const half *h = reinterpret_cast<const half *>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) xf[i] = __half2float(h[i]);
        }
        float mx = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
        float sm = (xf[0] + xf[1]) + (xf[2] + xf[3]);
        #pragma unroll
        for (int m = 4; m; m >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
            if constexpr (Ds4) sm += __shfl_xor_sync(0xffffffffu, sm, m);
        }
        const float scale = mx / 127.0f;
        const float invS = mx > 0.0f ? (127.0f / mx) : 0.0f;
        uint32_t pk = 0; int8_t *pb = reinterpret_cast<int8_t *>(&pk);
        #pragma unroll
        for (int i = 0; i < 4; ++i) pb[i] = mx > 0.0f ? int8_t(roundf(xf[i] * invS)) : 0;
        *reinterpret_cast<uint32_t *>(q.qs + sb * 32 + sl * 4) = pk;
        if (sl == 0) {
            if constexpr (Ds4) {
                const float sc = fmaxf(-65504.0f, fminf(65504.0f, scale));
                const float s2 = fmaxf(-65504.0f, fminf(65504.0f, sm));
                q.ds4[sb] = make_half2(__float2half(sc), __float2half(s2));
            } else {
                q.d4[sb] = __half2float(__float2half_rn(scale));
            }
        }
    }
}

__global__ void SwigluQuantHot(const half * __restrict__ gateUp, int8_t * __restrict__ actQ,
                               float * __restrict__ sAct, const int * __restrict__ groupRoutes,
                               int row0, int hotTotal, int inter, int scaleCap) {
    const int row = row0 + blockIdx.x;
    if (row >= hotTotal) return;
    const int route = groupRoutes[row];
    const int nS = (inter >> 8);
    if (route < 0) {
        for (int s = threadIdx.x; s < nS; s += blockDim.x) sAct[size_t(s) * scaleCap + row] = 0.0f;
        for (int c = threadIdx.x; c < (inter >> 4); c += blockDim.x)
            reinterpret_cast<uint4 *>(actQ + size_t(row) * inter)[c] = make_uint4(0, 0, 0, 0);
        return;
    }
    const half *gRow = gateUp + size_t(row) * 2 * inter;
    const half *uRow = gRow + inter;
    // Block256: 4 warps = 2 blocks of 256 per iteration (general for any inter % 256 == 0)
    __shared__ float sW[4];
    const int warp = threadIdx.x >> 5;
    for (int baseCol = 0; baseCol < inter; baseCol += 512) {
        const int col = baseCol + threadIdx.x * 4;
        float vf[4] = {0.f, 0.f, 0.f, 0.f};
        float amax = 0.0f;
        if (col < inter) {
            const uint2 gRaw = __ldg(reinterpret_cast<const uint2 *>(gRow + col));
            const uint2 uRaw = __ldg(reinterpret_cast<const uint2 *>(uRow + col));
            const half *gH = reinterpret_cast<const half *>(&gRaw), *uH = reinterpret_cast<const half *>(&uRaw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g = __half2float(gH[i]), u = __half2float(uH[i]);
                vf[i] = (g / (1.0f + __expf(-g))) * u; amax = fmaxf(amax, fabsf(vf[i]));
            }
        }
        for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        if ((threadIdx.x & 31) == 0) sW[warp] = amax;
        __syncthreads();
        if (col < inter) {
            const int localBlk = warp >> 1;
            const int blk = (baseCol >> 8) + localBlk;
            const float bMax = fmaxf(sW[localBlk * 2], sW[localBlk * 2 + 1]);
            if ((threadIdx.x & 63) == 0) sAct[size_t(blk) * scaleCap + row] = bMax / 127.0f;
            const float invS = bMax > 0.0f ? (127.0f / bMax) : 0.0f;
            uint32_t pk; int8_t *pb = reinterpret_cast<int8_t *>(&pk);
            #pragma unroll
            for (int i = 0; i < 4; ++i) pb[i] = int8_t(max(-127, min(127, __float2int_rn(vf[i] * invS))));
            *reinterpret_cast<uint32_t *>(actQ + size_t(row) * inter + col) = pk;
        }
        __syncthreads();
    }
}

template<bool Ds4>
__global__ void ActivateColdVec(const half * __restrict__ coldGateUp, block_q8_1_mmq * __restrict__ outQ,
                                const int * __restrict__ groupRoutes, int row0, int hotTotal, int coldTotal, int inter) {
    const int cRow = row0 + blockIdx.x;
    if (cRow >= coldTotal) return;
    const int route = groupRoutes[hotTotal + cRow];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 3, sl = lane & 7;
    const int numB128 = inter >> 7;
    const half *gRow = coldGateUp + size_t(cRow) * 2 * inter;
    for (int b = warp; b < numB128; b += 4) {
        const int col = b * 128 + sb * 32 + sl * 4;
        float xf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (route >= 0) {
            const uint2 gRaw = __ldg(reinterpret_cast<const uint2 *>(gRow + col));
            const uint2 uRaw = __ldg(reinterpret_cast<const uint2 *>(gRow + inter + col));
            const half *gH = reinterpret_cast<const half *>(&gRaw), *uH = reinterpret_cast<const half *>(&uRaw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g = __half2float(gH[i]), u = __half2float(uH[i]);
                xf[i] = __half2float(__float2half((g / (1.0f + __expf(-g))) * u));
            }
        }
        float mx = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
        float sm = (xf[0] + xf[1]) + (xf[2] + xf[3]);
        #pragma unroll
        for (int m = 4; m; m >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
            if constexpr (Ds4) sm += __shfl_xor_sync(0xffffffffu, sm, m);
        }
        auto &q = outQ[size_t(b) * coldTotal + cRow];
        const float scale = mx / 127.0f;
        const float invS = mx > 0.0f ? (127.0f / mx) : 0.0f;
        uint32_t pk = 0; int8_t *pb = reinterpret_cast<int8_t *>(&pk);
        #pragma unroll
        for (int i = 0; i < 4; ++i) pb[i] = mx > 0.0f ? int8_t(roundf(xf[i] * invS)) : 0;
        *reinterpret_cast<uint32_t *>(q.qs + sb * 32 + sl * 4) = pk;
        if (sl == 0) {
            if constexpr (Ds4) {
                const float sc = fmaxf(-65504.0f, fminf(65504.0f, scale));
                const float s2 = fmaxf(-65504.0f, fminf(65504.0f, sm));
                q.ds4[sb] = make_half2(__float2half(sc), __float2half(s2));
            } else {
                q.d4[sb] = __half2float(__float2half_rn(scale));
            }
        }
    }
}

__global__ void ReduceHalf(const half * __restrict__ products, half * __restrict__ output,
                           const int * __restrict__ routeGroups, const float * __restrict__ scores,
                           int rows, int hidden, int topk) {
    const int row = blockIdx.x; if (row >= rows) return;
    __shared__ int sG[32]; __shared__ float sS[32];
    if (threadIdx.x < topk) { int r = row * topk + threadIdx.x; sG[threadIdx.x] = routeGroups[r]; sS[threadIdx.x] = scores[r]; }
    __syncthreads();
    const int h8 = hidden >> 3;
    for (int c8 = threadIdx.x; c8 < h8; c8 += blockDim.x) {
        float acc[8] = {};
        for (int k = 0; k < topk; ++k) {
            int g = sG[k]; if (g < 0) continue;
            float sc = sS[k];
            uint4 raw = __ldg(reinterpret_cast<const uint4 *>(products + size_t(g) * hidden) + c8);
            const half *vals = reinterpret_cast<const half *>(&raw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) acc[u] = __fmaf_rn(__half2float(vals[u]), sc, acc[u]);
        }
        uint4 outRaw; half *outH = reinterpret_cast<half *>(&outRaw);
        #pragma unroll
        for (int u = 0; u < 8; ++u) outH[u] = __float2half(acc[u]);
        reinterpret_cast<uint4 *>(output + size_t(row) * hidden)[c8] = outRaw;
    }
}

// ---------- Host Pinned Scratch & Per-Device Aux Streams ----------
struct HostMeta {
    int counts[kMaxExp];
    int offsets[kMaxExp + 4];
    int expertIds[kMaxExp];
    int coldMeta[4];
    int coldTileBuf[16384];
    int coldCursors[kMaxExp];
    TmaTile chunkTiles[kHostTileSlots][kMaxChunkTiles];
};

struct PinnedHostMeta {
    HostMeta *ptr = nullptr;
    cudaEvent_t uploadsDone = nullptr;
    cudaStream_t previousStream = nullptr;

    HostMeta *get() {
        if (ptr) return ptr;
        if (cudaHostAlloc(&ptr, sizeof(HostMeta), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&uploadsDone, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(ptr);
            ptr = nullptr;
        }
        return ptr;
    }
    ~PinnedHostMeta() {
        if (uploadsDone) {
            cudaEventSynchronize(uploadsDone);
            cudaEventDestroy(uploadsDone);
        }
        if (ptr) cudaFreeHost(ptr);
    }
};

struct AuxStreams {
    cudaStream_t deq = nullptr, cold = nullptr, tail = nullptr;
    cudaEvent_t evMeta = nullptr, evDeq[2] = {}, evGemm[2] = {};
    cudaEvent_t evColdStart = nullptr, evColdDone = nullptr;
    cudaEvent_t evTailStart = nullptr, evTailDone = nullptr;
    std::mutex submission;
    bool initialized = false, ready = false;
    bool ensure() {
        if (initialized) return ready;
        initialized = true;
        cudaStream_t *streams[] = {&deq, &cold, &tail};
        cudaEvent_t *events[] = {&evMeta, &evDeq[0], &evDeq[1], &evGemm[0], &evGemm[1],
                                 &evColdStart, &evColdDone, &evTailStart, &evTailDone};
        auto create = [&] {
            for (auto s : streams)
                if (cudaStreamCreateWithFlags(s, cudaStreamNonBlocking) != cudaSuccess) return false;
            for (auto e : events)
                if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return false;
            return true;
        };
        ready = create();
        if (!ready) {
            for (auto e : events) if (*e) cudaEventDestroy(*e);
            for (auto s : streams) if (*s) cudaStreamDestroy(*s);
            cudaGetLastError();
        }
        return ready;
    }
};

static AuxStreams &get_aux(int device) {
    static AuxStreams streams[GGML_CUDA_MAX_DEVICES];
    return streams[device];
}

struct Layout {
    int capacity, mmqCapTiles, maxChunk, guSc, dnSc;
    size_t oCounts, oOffsets, oColdOffsets, oCursors, oGrpRoutes, oRouteGrps, oExpIds, oTiles;
    size_t oColdTileBuf, oColdCursors, oColdMeta;
    size_t oQuantPool, oProdHalf, oActS, oWScratch, oWScale, oTokQ, oTokS;
    size_t wBufStride, wScStride, totalBytes;

    Layout(int rows, int hidden, int inter, int experts, int topk) {
        const int routes = rows * topk;
        capacity = ((routes + experts * (kTileRows - 1) + kTileRows - 1) / kTileRows) * kTileRows;
        mmqCapTiles = capacity / kMmqTile;
        int c0 = 8, cs = 32;
        ChooseChunkPlan(rows, c0, cs);
        maxChunk = std::max(c0, cs);
        guSc = (hidden / 256);
        dnSc = (inter  / 256);

        size_t off = 0;
        auto take = [&](size_t n) -> size_t { size_t r = off; off += Align256(n); return r; };
        oCounts      = take(experts * sizeof(int));
        oOffsets     = take((experts + 4) * sizeof(int));
        oColdOffsets = take(experts * sizeof(int));
        oCursors     = take(experts * sizeof(int));
        oGrpRoutes   = take(capacity * sizeof(int));
        oRouteGrps   = take(routes * sizeof(int));
        oExpIds      = take(experts * sizeof(int));
        oTiles       = take(2 * kMaxChunkTiles * sizeof(TmaTile));
        oColdTileBuf = take(mmqCapTiles * sizeof(int));
        oColdCursors = take(experts * sizeof(int));
        oColdMeta    = take(4 * sizeof(int));

        const int maxK = std::max(hidden, inter);
        oQuantPool   = take(size_t(capacity) * (maxK / 128) * sizeof(block_q8_1_mmq) + 512);
        oProdHalf    = take(size_t(capacity) * std::max(2 * inter, hidden) * sizeof(half));
        oActS        = take(size_t(capacity) * std::max(guSc, dnSc) * sizeof(float));

        const size_t guWB   = Align256(size_t(maxChunk) * 2 * inter * hidden);
        const size_t dnWB   = Align256(size_t(maxChunk) * hidden * inter);
        const size_t guWScB = Align256(size_t(maxChunk) * guSc * 2 * inter * sizeof(float));
        const size_t dnWScB = Align256(size_t(maxChunk) * dnSc * hidden * sizeof(float));
        wBufStride = std::max(guWB, dnWB);
        wScStride  = std::max(guWScB, dnWScB);
        oWScratch  = take(2 * wBufStride);
        oWScale    = take(2 * wScStride);
        oTokQ      = take(size_t(rows) * hidden);
        oTokS      = take(size_t(rows) * guSc * sizeof(float));
        totalBytes = off;
    }
};

struct TileSplit { int n64 = 0, n32 = 0, o32 = 0; };

static int estimate_expert_tiles(int c, int N) {
    const int nTiles = N / 128;
    int full64 = c / 64, rem = c - full64 * 64;
    if (rem > 32) { full64++; rem = 0; }
    return (full64 + (rem > 0 ? 1 : 0)) * nTiles;
}

static TileSplit build_tiles(HostMeta *hm, int chunkOff, int cnt, int N, TmaTile *outTiles) {
    const int nTiles = N / 128;
    int n64 = 0, n32 = 0;
    for (int s = 0; s < cnt; ++s) {
        const int c = hm->counts[hm->expertIds[chunkOff + s]];
        int full64 = c / 64, rem = c - full64 * 64;
        if (rem > 32) { full64++; rem = 0; }
        n64 += full64 * nTiles;
        if (rem > 0) n32 += nTiles;
    }
    TileSplit d{};
    d.n64 = n64;
    d.o32 = n64; d.n32 = n32;
    int i64 = 0, i32 = d.o32;
    auto push = [&](int slot, int tokBase, int tokCnt, int BT, int &idx) {
        const int mTiles = (tokCnt + BT - 1) / BT;
        constexpr int kGrp = 4;
        for (int mg = 0; mg < mTiles; mg += kGrp) {
            const int mEnd = std::min(mTiles, mg + kGrp);
            for (int nt = 0; nt < nTiles; ++nt) {
                for (int mt = mg; mt < mEnd; ++mt) {
                    outTiles[idx++] = {tokBase + mt * BT, tokBase + tokCnt, slot * N + nt * 128, nt * 128, slot};
                }
            }
        }
    };
    for (int s = 0; s < cnt; ++s) {
        const int e = hm->expertIds[chunkOff + s];
        const int c = hm->counts[e], base = hm->offsets[e];
        int full64 = c / 64, rem = c - full64 * 64;
        if (rem > 32) { full64++; rem = 0; }
        if (full64 > 0)  push(s, base, std::min(c, full64 * 64), 64, i64);
        if (rem > 0)     push(s, base + full64 * 64, rem, 32, i32);
    }
    return d;
}

static bool run_impl(const half *input, half *output, const uint8_t *const *weights,
                     const int *indices, const float *scores, void *workspace, size_t wsBytes,
                     int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
                     cudaEvent_t downWeightsReady, cudaStream_t stream, int device, int smCount) {
    Layout L(rows, hidden, inter, experts, topk);
    if (L.totalBytes > wsBytes || L.mmqCapTiles > 16384) return false;

    static thread_local PinnedHostMeta pinnedMeta[GGML_CUDA_MAX_DEVICES];
    auto &metadata = pinnedMeta[device];
    HostMeta *hm = metadata.get();
    if (!hm) return false;
    AuxStreams &aux = get_aux(device);
    std::lock_guard<std::mutex> submission(aux.submission);
    if (!aux.ensure()) return false;

    char *base = static_cast<char *>(workspace);
    int *dCounts      = reinterpret_cast<int *>(base + L.oCounts);
    int *dOffsets     = reinterpret_cast<int *>(base + L.oOffsets);
    int *dColdOffsets = reinterpret_cast<int *>(base + L.oColdOffsets);
    int *dCursors     = reinterpret_cast<int *>(base + L.oCursors);
    int *dGrpRoutes   = reinterpret_cast<int *>(base + L.oGrpRoutes);
    int *dRouteGrps   = reinterpret_cast<int *>(base + L.oRouteGrps);
    int *dExpIds      = reinterpret_cast<int *>(base + L.oExpIds);
    TmaTile *dTilesBuf[2] = {
        reinterpret_cast<TmaTile *>(base + L.oTiles),
        reinterpret_cast<TmaTile *>(base + L.oTiles + kMaxChunkTiles * sizeof(TmaTile))
    };
    int *dColdTileBuf = reinterpret_cast<int *>(base + L.oColdTileBuf);
    int *dColdCursors = reinterpret_cast<int *>(base + L.oColdCursors);
    int *dColdMeta    = reinterpret_cast<int *>(base + L.oColdMeta);

    char   *dQuantPool = base + L.oQuantPool;
    int8_t *dActQ      = reinterpret_cast<int8_t *>(dQuantPool);
    half   *dProdHalf  = reinterpret_cast<half *>(base + L.oProdHalf);
    float  *dActS      = reinterpret_cast<float *>(base + L.oActS);
    int8_t *dWBuf[2]   = {
        reinterpret_cast<int8_t *>(base + L.oWScratch),
        reinterpret_cast<int8_t *>(base + L.oWScratch + L.wBufStride)
    };
    float  *dWScBuf[2] = {
        reinterpret_cast<float *>(base + L.oWScale),
        reinterpret_cast<float *>(base + L.oWScale + L.wScStride)
    };
    int8_t *dTokQ = reinterpret_cast<int8_t *>(base + L.oTokQ);
    float  *dTokS = reinterpret_cast<float *>(base + L.oTokS);

    TmaDesc tmGuA64, tmGuA32, tmDnA64, tmDnA32;
    TmaDesc tmGuW[2], tmDnW[2];
    if (!encode_tmap(&tmGuA64,  dActQ, L.capacity, hidden, 64)  ||
        !encode_tmap(&tmGuA32,  dActQ, L.capacity, hidden, 32)  ||
        !encode_tmap(&tmDnA64,  dActQ, L.capacity, inter,  64)  ||
        !encode_tmap(&tmDnA32,  dActQ, L.capacity, inter,  32)) return false;
    for (int b = 0; b < 2; ++b) {
        if (!encode_tmap(&tmGuW[b], dWBuf[b], int64_t(L.maxChunk) * 2 * inter, hidden, 128) ||
            !encode_tmap(&tmDnW[b], dWBuf[b], int64_t(L.maxChunk) * hidden,    inter,  128)) return false;
    }

    const int routes = rows * topk;
    const int hotThresh = DefaultHotThresh(gt, dt);
    int chunk0 = 8, chunkSize = 32;
    ChooseChunkPlan(rows, chunk0, chunkSize);

    // 1. Route & Hot-First / Cold-Second Partition
    CUDA_CHECK(cudaMemsetAsync(dCounts, 0, experts * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(dCursors, 0, experts * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(dGrpRoutes, 0xff, L.capacity * sizeof(int), stream));
    RouteCount<<<(routes + 255) / 256, 256, 0, stream>>>(indices, weights, dCounts, routes, experts);
    int prefThreads = 32;
    while (prefThreads < experts) prefThreads <<= 1;
    RoutePrefixPartition<<<1, prefThreads, 0, stream>>>(dCounts, dOffsets, dColdOffsets, experts, hotThresh);
    RouteScatter<<<(routes + 255) / 256, 256, 0, stream>>>(indices, weights, dOffsets, dCursors, dGrpRoutes, dRouteGrps, routes, experts);
    // The stream sync below must also cover the previous uploads from this host buffer.
    if (stream != metadata.previousStream)
        CUDA_CHECK(cudaStreamWaitEvent(stream, metadata.uploadsDone, 0));
    CUDA_CHECK(cudaMemcpyAsync(hm->counts, dCounts, experts * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hm->offsets, dOffsets, (experts + 3) * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int hotTotal  = hm->offsets[experts + 1];
    const int coldTotal = hm->offsets[experts + 2];
    const int coldCapTiles = coldTotal / kMmqTile;
    int nHot = 0, nCold = 0;
    int nC128 = 0, nC64 = 0, nC32 = 0;
    const int maxN = std::max(2 * inter, hidden);
    for (int e = 0; e < experts; ++e) {
        const int c = hm->counts[e];
        if (c <= 0) continue;
        if (c >= hotThresh) {
            if (estimate_expert_tiles(c, maxN) > kMaxChunkTiles) return false;
            hm->expertIds[nHot++] = e;
        } else {
            nCold++;
            const int full128 = c / 128, tail = c - full128 * 128;
            const int add128 = full128 + (tail > 64 ? 1 : 0);
            for (int t = 0; t < add128; ++t) hm->coldTileBuf[nC128++] = (e << 16) | (t * 8);
            if (tail > 32 && tail <= 64) hm->coldCursors[nC64++] = (e << 16) | (full128 * 8);
            else if (tail > 0 && tail <= 32) hm->coldTileBuf[coldCapTiles - 1 - (nC32++)] = (e << 16) | (full128 * 8);
        }
    }
    std::sort(hm->expertIds, hm->expertIds + nHot, [&](int a, int b) { return hm->counts[a] > hm->counts[b]; });

    // Build greedy tile-budgeted chunk schedule (guarantees <= kMaxChunkTiles even under extreme skew!)
    int chunkOffs[kMaxChunks], chunkCnts[kMaxChunks], nChunks = 0;
    {
        int pos = 0;
        while (pos < nHot) {
            if (nChunks >= kMaxChunks) return false;
            const int lim = (nChunks == 0) ? chunk0 : chunkSize;
            int cnt = 0, estT = 0;
            while (pos + cnt < nHot && cnt < lim) {
                int et = estimate_expert_tiles(hm->counts[hm->expertIds[pos + cnt]], maxN);
                if (cnt > 0 && estT + et > kMaxChunkTiles) break;
                estT += et;
                cnt++;
            }
            chunkOffs[nChunks] = pos;
            chunkCnts[nChunks++] = cnt;
            pos += cnt;
        }
    }
    if (nChunks * 2 > kHostTileSlots) return false;

    if (nHot > 0) CUDA_CHECK(cudaMemcpyAsync(dExpIds, hm->expertIds, nHot * sizeof(int), cudaMemcpyHostToDevice, stream));

    // Decode the first gate/up chunk while the main stream quantizes the input.
    if (nHot > 0) {
        CUDA_CHECK(cudaEventRecord(aux.evMeta, stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux.deq, aux.evMeta, 0));
        launch_decode(gt, weights, 0, dWBuf[0], dWScBuf[0], dExpIds, chunkCnts[0], 2 * inter, hidden, aux.deq);
        CUDA_CHECK(cudaEventRecord(aux.evDeq[0], aux.deq));
    }

    // Cold experts use a separate scratch range and run concurrently with the hot experts.
    if (nCold > 0) {
        hm->coldMeta[0] = nC128; hm->coldMeta[1] = nC64; hm->coldMeta[2] = nC32; hm->coldMeta[3] = 0;
        CUDA_CHECK(cudaEventRecord(aux.evColdStart, stream));
        CUDA_CHECK(cudaStreamWaitEvent(aux.cold, aux.evColdStart, 0));
        CUDA_CHECK(cudaMemcpyAsync(dColdMeta, hm->coldMeta, 4 * sizeof(int), cudaMemcpyHostToDevice, aux.cold));
        if (nC128 > 0 || nC32 > 0)
            CUDA_CHECK(cudaMemcpyAsync(dColdTileBuf, hm->coldTileBuf, coldCapTiles * sizeof(int), cudaMemcpyHostToDevice, aux.cold));
        if (nC64 > 0)
            CUDA_CHECK(cudaMemcpyAsync(dColdCursors, hm->coldCursors, nC64 * sizeof(int), cudaMemcpyHostToDevice, aux.cold));

        block_q8_1_mmq *dColdQ = reinterpret_cast<block_q8_1_mmq *>(dQuantPool + Align256(size_t(hotTotal) * hidden));
        half *dColdProdBase = dProdHalf + size_t(hotTotal) * std::max(2 * inter, hidden);

        for (int r0 = 0; r0 < coldTotal; r0 += 32768) {
            int ch = std::min(32768, coldTotal - r0);
            if (NeedsDs4Type(gt))
                QuantGatherColdVec<true> <<<ch, 128, 0, aux.cold>>>(input, dColdQ, dGrpRoutes, r0, hotTotal, coldTotal, hidden, topk);
            else
                QuantGatherColdVec<false><<<ch, 128, 0, aux.cold>>>(input, dColdQ, dGrpRoutes, r0, hotTotal, coldTotal, hidden, topk);
        }
        LaunchColdMmqStreamKCompactHalf(gt, weights, 0, dColdQ, dColdProdBase, dCounts, dColdOffsets,
                                        dColdTileBuf, dColdCursors, dColdMeta, experts, routes, coldCapTiles,
                                        hidden, 2 * inter, coldTotal, hotThresh, aux.cold);
        for (int r0 = 0; r0 < coldTotal; r0 += 32768) {
            int ch = std::min(32768, coldTotal - r0);
            if (NeedsDs4Type(dt))
                ActivateColdVec<true> <<<ch, 128, 0, aux.cold>>>(dColdProdBase, dColdQ, dGrpRoutes, r0, hotTotal, coldTotal, inter);
            else
                ActivateColdVec<false><<<ch, 128, 0, aux.cold>>>(dColdProdBase, dColdQ, dGrpRoutes, r0, hotTotal, coldTotal, inter);
        }
        if (downWeightsReady) CUDA_CHECK(cudaStreamWaitEvent(aux.cold, downWeightsReady, 0));
        LaunchColdMmqStreamKCompactHalf(dt, weights, 1, dColdQ, dColdProdBase, dCounts, dColdOffsets,
                                        dColdTileBuf, dColdCursors, dColdMeta, experts, routes, coldCapTiles,
                                        inter, hidden, coldTotal, hotThresh, aux.cold);
        CUDA_CHECK(cudaEventRecord(aux.evColdDone, aux.cold));
    }

    // Hot Pre
    if (nHot > 0) {
        QuantTok<<<rows, 256, 0, stream>>>(input, dTokQ, dTokS, rows, hidden);
        for (int r0 = 0; r0 < hotTotal; r0 += 32768) {
            int ch = std::min(32768, hotTotal - r0);
            GatherHot<<<ch, 256, 0, stream>>>(dTokQ, dTokS, dActQ, dActS, dGrpRoutes, r0, hotTotal, hidden, L.capacity, topk);
        }
    }

    auto launchBucketed = [&](const TileSplit &disp, const TmaTile *dTiles,
                              const TmaDesc &tmA64, const TmaDesc &tmA32,
                              const TmaDesc &tmW, float *wSc, int N, int kTiles) {
        bool usedTail = false;
        if (disp.n64 > 0 && disp.n64 < smCount * 2 && disp.n32 > 0) {
            CUDA_CHECK(cudaEventRecord(aux.evTailStart, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux.tail, aux.evTailStart, 0));
            usedTail = true;
        }
        if (disp.n64) launch_tma<CfgSm64>({tmA64, tmW, dTiles, dActS, wSc, dProdHalf, disp.n64, kTiles, N, L.capacity}, device, smCount, stream);
        cudaStream_t ts = usedTail ? aux.tail : stream;
        if (disp.n32) launch_tma<CfgTiny32>({tmA32, tmW, dTiles + disp.o32, dActS, wSc, dProdHalf, disp.n32, kTiles, N, L.capacity}, device, smCount, ts);
        if (usedTail) {
            CUDA_CHECK(cudaEventRecord(aux.evTailDone, aux.tail));
            CUDA_CHECK(cudaStreamWaitEvent(stream, aux.evTailDone, 0));
        }
    };

    auto runHotPhase = [&](int part, int wType, int N, int K,
                           const TmaDesc &tmA64, const TmaDesc &tmA32,
                           const TmaDesc tmW[2]) {
        if (nHot <= 0) return;
        const int kTiles = K / 128;
        for (int c = 0; c < nChunks; ++c) {
            const int b = c & 1;
            const int offE = chunkOffs[c], cnt = chunkCnts[c];
            const int hSlot = part * nChunks + c;
            const TileSplit disp = build_tiles(hm, offE, cnt, N, hm->chunkTiles[hSlot]);
            const int totalT = disp.n64 + disp.n32;
            CUDA_CHECK(cudaMemcpyAsync(dTilesBuf[b], hm->chunkTiles[hSlot], totalT * sizeof(TmaTile), cudaMemcpyHostToDevice, stream));

            if (c + 1 < nChunks) {
                const int nb = (c + 1) & 1, nOff = chunkOffs[c + 1], nCnt = chunkCnts[c + 1];
                if (c >= 1) CUDA_CHECK(cudaStreamWaitEvent(aux.deq, aux.evGemm[nb], 0));
                launch_decode(wType, weights, part, dWBuf[nb], dWScBuf[nb], dExpIds + nOff, nCnt, N, K, aux.deq);
                CUDA_CHECK(cudaEventRecord(aux.evDeq[nb], aux.deq));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, aux.evDeq[b], 0));
            launchBucketed(disp, dTilesBuf[b], tmA64, tmA32, tmW[b], dWScBuf[b], N, kTiles);
            CUDA_CHECK(cudaEventRecord(aux.evGemm[b], stream));
        }
    };

    // Hot Gate+Up
    runHotPhase(0, gt, 2 * inter, hidden, tmGuA64, tmGuA32, tmGuW);

    // Decode the first down chunk in parallel with SwiGLU.
    if (nHot > 0) {
        CUDA_CHECK(cudaStreamWaitEvent(aux.deq, aux.evGemm[0], 0));
        if (nChunks > 1) CUDA_CHECK(cudaStreamWaitEvent(aux.deq, aux.evGemm[1], 0));
        if (downWeightsReady) CUDA_CHECK(cudaStreamWaitEvent(aux.deq, downWeightsReady, 0));
        launch_decode(dt, weights, 1, dWBuf[0], dWScBuf[0], dExpIds, chunkCnts[0], hidden, inter, aux.deq);
        CUDA_CHECK(cudaEventRecord(aux.evDeq[0], aux.deq));

        for (int r0 = 0; r0 < hotTotal; r0 += 32768) {
            int ch = std::min(32768, hotTotal - r0);
            SwigluQuantHot<<<ch, 128, 0, stream>>>(dProdHalf, dActQ, dActS, dGrpRoutes, r0, hotTotal, inter, L.capacity);
        }
    }

    // Hot Down
    runHotPhase(1, dt, hidden, inter, tmDnA64, tmDnA32, tmDnW);

    // Join both streams before reducing the expert outputs.
    if (nCold > 0) CUDA_CHECK(cudaStreamWaitEvent(stream, aux.evColdDone, 0));
    CUDA_CHECK(cudaEventRecord(metadata.uploadsDone, stream));
    metadata.previousStream = stream;
    // The shape check guarantees the cold output uses the same stride as ReduceHalf.
    ReduceHalf<<<rows, 256, 0, stream>>>(dProdHalf, output, dRouteGrps, scores, rows, hidden, topk);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace w8a8_sm120

size_t PrefillW8A8Sm120WorkspaceBytes(int gt, int dt, int rows, int hidden, int inter, int experts, int topk) {
    if (rows < 512 || rows > 65535 || experts <= 0 || experts > w8a8_sm120::kMaxExp ||
        topk <= 0 || topk > 32 || (hidden & 255) != 0 || (inter & 255) != 0 ||
        hidden < 2 * inter || !w8a8_sm120::IsSupportedWeightType(gt) || !w8a8_sm120::IsSupportedWeightType(dt)) {
        return 0;
    }
    return w8a8_sm120::Layout(rows, hidden, inter, experts, topk).totalBytes;
}

bool RunPrefillW8A8Sm120(const half *input, half *output, const uint8_t *const *weights,
                         const int *indices, const float *scores, void *workspace, size_t workspaceBytes,
                         int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
                         cudaEvent_t downWeightsReady, cudaStream_t stream) {
    if (FastllmCudaGraphIsCapturing()) return false;
    const int device = ggml_cuda_get_device();
    const auto &dev = ggml_cuda_info().devices[device];
    if (dev.cc != 1200 || !PrefillW8A8Sm120WorkspaceBytes(gt, dt, rows, hidden, inter, experts, topk) ||
        (reinterpret_cast<uintptr_t>(input) & 15) != 0 || (reinterpret_cast<uintptr_t>(output) & 15) != 0) {
        return false;
    }
    const int smCount = dev.nsm;
    return w8a8_sm120::run_impl(input, output, weights, indices, scores, workspace, workspaceBytes,
                                   gt, dt, rows, hidden, inter, experts, topk, downWeightsReady, stream, device, smCount);
}

} // namespace fastllm_gguf_mmq
