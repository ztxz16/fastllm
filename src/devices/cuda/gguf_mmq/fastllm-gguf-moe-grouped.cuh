#pragma once
// Packed MoE prefill on the existing MMQ tile machinery. Included inside
// fastllm_gguf_mmq after mmq_io, the Q8 helpers and imported MMQ definitions.

#include "fastllm-gguf-moe-v41-mmq.cuh"
#include "fastllm-gguf-moe-hybrid-q4.cuh"
#include "fastllm-gguf-moe-hybrid-q2.cuh"

#include "fastllm-gguf-mmq-q2.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include <vector>

namespace grouped_moe {
constexpr int kTile = FastllmCudaGGUFExpertGroups::tileRows;

// MTP and TP shards can have a Q8_0 K dimension that ends inside a 256-value
// MMA tile. The ordinary loader assumes complete tiles; zero the tail here.
template<int Y, int Warps, bool Check>
__device__ void LoadQ8(const char *x, int *tile, const int &kb0,
                       const int &imax, const int &stride) {
#ifdef INT8_MMA_AVAILABLE
    constexpr int Pitch = MMQ_MMA_TILE_X_K_Q8_0;
    auto *scales = reinterpret_cast<float *>(tile+2*WARP_SIZE);
    const int lane = threadIdx.x, blocks = stride/int(sizeof(block_q8_0));
    for (int row0 = 0; row0 < Y; row0 += Warps) {
        const int row = row0+threadIdx.y;
        const int srcRow = Check ? min(row, imax) : row;
        const auto *weight = reinterpret_cast<const block_q8_0 *>(x+srcRow*stride);
        for (int half = 0; half < 2; ++half) {
            const int block = kb0+lane/8+half*4;
            tile[row*Pitch+lane+half*32] = block < blocks
                ? get_int_b2(weight[block].qs, lane%8) : 0;
        }
        if (lane < 8) scales[row*Pitch+lane] = kb0+lane < blocks
            ? __half2float(weight[kb0+lane].d) : 0.0f;
    }
#else
    NO_DEVICE_CODE;
#endif
}
template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct StreamTraits : mmq_type_traits<X, Y, Warps, Check, Type> {};
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_Q8_0>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q8_0> {
    static constexpr load_tiles_mmq_t load_tiles = LoadQ8<Y, Warps, Check>;
};

// Resident rows can end inside the last 256-column MMA tile.
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_Q5_0>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q5_0> {
    static constexpr load_tiles_mmq_t load_tiles = load_tiles_q5_0<Y, Warps, Check, true>;
};
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_MXFP4>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_MXFP4> {
    static constexpr load_tiles_mmq_t load_tiles = load_tiles_mxfp4<Y, Warps, Check, true>;
};

// Streaming K-slice INT8 MMA for Q4_K/Q5_K (DS4 layout) and Q6_K (D4 layout).
// Streams one 32-element K-slice per outer iteration to cut register pressure by
// ~48 registers/thread compared to full-preload vec_dot, eliminating stack spills
// at Tile=128 and enabling 2 blocks/SM at Tile=64 on SM120.
template <int mmq_x, int mmq_y, int nwarps>
static __device__ __forceinline__ void StreamQ81Mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int & k00) {
#ifdef INT8_MMA_AVAILABLE
    typedef mma_int_A_I16K8 mma_A;
    typedef mma_int_B_J8K8  mma_B;
    typedef mma_int_C_I16J8 mma_C;

    constexpr int granularity = mmq_get_granularity_device(mmq_x);
    constexpr int rows_per_warp = 2 * granularity;
    constexpr int ntx = rows_per_warp / mma_C::I;

    y += (threadIdx.y % ntx) * (mma_B::J * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2 * WARP_SIZE;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    #pragma unroll 1
    for (int k01 = 0; k01 < WARP_SIZE; k01 += QI8_1) {
        const int k0 = k00 + k01;
        mma_A  A[ntx];
        float2 dmA[ntx][mma_C::ne / 2];
        #pragma unroll
        for (int n = 0; n < ntx; ++n) {
            A[n].load(x_qs + (i0 + n * mma_A::I) * MMQ_MMA_TILE_X_K_Q8_1 + k0, MMQ_MMA_TILE_X_K_Q8_1);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int i = i0 + n * mma_A::I + mma_C::get_i(2 * l);
                dmA[n][l] = __half22float2(x_dm[i * MMQ_MMA_TILE_X_K_Q8_1 + k0 / QI8_1]);
            }
        }
        #pragma unroll
        for (int j0 = 0; j0 < mmq_x; j0 += ntx * mma_C::J) {
            mma_B  B;
            float2 dsB[mma_C::ne / 2];
            B.load(y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int j = j0 + mma_C::get_j(l);
                dsB[l] = __half22float2(y_dm[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
            #pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mma_C C;
                C.mma_K8(A[n], B);
                #pragma unroll
                for (int l = 0; l < mma_C::ne; ++l) {
                    auto &v = sum[(j0 / mma_C::J + n) * mma_C::ne + l];
                    v = __fmaf_rn(dmA[n][l / 2].x * dsB[l % 2].x, float(C.x[l]), v);
                    v = __fmaf_rn(dmA[n][l / 2].y, dsB[l % 2].y, v);
                }
            }
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(sum); GGML_UNUSED(k00);
    NO_DEVICE_CODE;
#endif
}

template <int mmq_x, int mmq_y, int nwarps>
static __device__ __forceinline__ void StreamQ6KMma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int & k00) {
#ifdef INT8_MMA_AVAILABLE
    typedef mma_int_A_I16K4 mma_A;
    typedef mma_int_B_J8K4  mma_B;
    typedef mma_int_C_I16J8 mma_C;

    constexpr int granularity = mmq_get_granularity_device(mmq_x);
    constexpr int rows_per_warp = 2 * granularity;
    constexpr int ntx = rows_per_warp / mma_C::I;

    y += (threadIdx.y % ntx) * (mma_B::J * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + WARP_SIZE * 2;
    const int   * x_sc = (const int   *) x_df + WARP_SIZE / QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx * mma_A::I);

    float dA[ntx][mma_C::ne / 2];
    #pragma unroll
    for (int n = 0; n < ntx; ++n) {
        #pragma unroll
        for (int l = 0; l < mma_C::ne / 2; ++l) {
            const int i = i0 + n * mma_C::I + mma_C::get_i(2 * l);
            dA[n][l] = x_df[i * MMQ_MMA_TILE_X_K_Q6_K];
        }
    }

    #pragma unroll 1
    for (int k01 = 0; k01 < WARP_SIZE; k01 += 4) {
        const int k0 = k00 + k01;
        mma_A A[ntx];
        float dAsc[ntx][mma_C::ne / 2];
        const int scShift = ((k0 / 4) & 3) * 8;
        #pragma unroll
        for (int n = 0; n < ntx; ++n) {
            A[n].load(x_qs + (i0 + n * mma_A::I) * MMQ_MMA_TILE_X_K_Q6_K + k0, MMQ_MMA_TILE_X_K_Q6_K);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int i = i0 + n * mma_C::I + mma_C::get_i(2 * l);
                const int sc_packed = x_sc[i * MMQ_MMA_TILE_X_K_Q6_K + k0 / 16];
                dAsc[n][l] = dA[n][l] * float(int(int8_t((sc_packed >> scShift) & 0xFF)));
            }
        }
        #pragma unroll
        for (int j0 = 0; j0 < mmq_x; j0 += ntx * mma_C::J) {
            mma_B B;
            float dB[mma_C::ne / 2];
            B.load(y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int j = j0 + mma_C::get_j(l);
                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
            #pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mma_C C;
                C.mma_K4(A[n], B);
                #pragma unroll
                for (int l = 0; l < mma_C::ne; ++l) {
                    const int index = (j0 / mma_C::J + n) * mma_C::ne + l;
                    sum[index] = __fmaf_rn(float(C.x[l]), dAsc[n][l / 2] * dB[l % 2], sum[index]);
                }
            }
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(sum); GGML_UNUSED(k00);
    NO_DEVICE_CODE;
#endif
}

template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct StreamKTraits : mmq_type_traits<X, Y, Warps, Check, Type> {};
static __device__ __forceinline__ uint2 load_u2_b2_stream(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) return make_uint2(__ldg(a), __ldg(a + 1));
    const uint32_t w0 = __ldg(a), w1 = __ldg(a + 1), w2 = __ldg(a + 2);
    return make_uint2(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16));
}

static __device__ __forceinline__ uint32_t load_u1_b2_stream(const uint8_t *p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t *a = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
    if ((addr & 3u) == 0u) return __ldg(a);
    return __funnelshift_r(__ldg(a), __ldg(a + 1), 16);
}

// Pipelined IQ3_S tile loader: batches row __ldg loads up front before grid lookups
// and STS stores, using SignMask4 instead of __vcmpne4+__vsub4.
template <int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void StreamLoadTilesIQ3S(
        const char * __restrict__ x, int * __restrict__ x_tile,
        const int & kbx0, const int & i_max, const int & stride) {
#ifdef INT8_MMA_AVAILABLE
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + WARP_SIZE * 2);
    const int kqsx = threadIdx.x & 7;
    constexpr int kStep = nwarps * (WARP_SIZE / 8); // 32 rows per iteration when nwarps==8
    constexpr int kRows = mmq_y / kStep;
    constexpr int kPipe = (kRows % 2 == 0) ? 2 : 1;

    #pragma unroll 1
    for (int r0 = 0; r0 < kRows; r0 += kPipe) {
        int rowIdx[kPipe];
        uint2 qs2[kPipe];
        uint32_t sgn[kPipe];
        uint32_t qhArr[kPipe];
        float dArr[kPipe];
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            int i = (r0 + p) * kStep + threadIdx.y * 4 + (threadIdx.x >> 3);
            if (need_check) i = min(i, i_max);
            rowIdx[p] = i;
            const block_iq3_s * bxi = (const block_iq3_s *)(x + size_t(i) * stride) + kbx0;
            qs2[p]   = load_u2_b2_stream(bxi->qs + 8 * kqsx);
            sgn[p]   = load_u1_b2_stream(bxi->signs + 4 * kqsx);
            qhArr[p] = uint32_t(__ldg(&bxi->qh[kqsx]));
            const int ls = 1 + 2 * int((__ldg(&bxi->scales[kqsx >> 1]) >> ((kqsx & 1) * 4)) & 0xFu);
            dArr[p]  = __half2float(__ldg(&bxi->d)) * float(ls);
        }
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            const int i = rowIdx[p];
            const uint2 idx2 = qs2[p];
            const uint32_t signs = sgn[p];
            const uint32_t high = qhArr[p];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t i0 = ((idx2.x >> (8 * j)) & 0xFFu) | ((high << (8 - j)) & 0x100u);
                const uint32_t m0 = gguf_cache_q8::SignMask4(signs >> (4 * j));
                const uint32_t g0 = __ldg(&iq3s_grid[i0]);
                x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + 8 * kqsx + j] = int((g0 ^ m0) + (m0 & 0x01010101u));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t i1 = ((idx2.y >> (8 * j)) & 0xFFu) | ((high << (4 - j)) & 0x100u);
                const uint32_t m1 = gguf_cache_q8::SignMask4(signs >> (4 * (j + 4)));
                const uint32_t g1 = __ldg(&iq3s_grid[i1]);
                x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + 8 * kqsx + j + 4] = int((g1 ^ m1) + (m1 & 0x01010101u));
            }
            x_df[i * MMQ_MMA_TILE_X_K_Q8_0 + kqsx] = dArr[p];
        }
    }
#else
    load_tiles_iq3_s<mmq_y, nwarps, need_check>(x, x_tile, kbx0, i_max, stride);
#endif
}

template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_Q4_K>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q4_K> {
    static constexpr vec_dot_mmq_t vec_dot_mma = StreamQ81Mma<X, Y, Warps>;
};
template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_Q5_K>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q5_K> {
    static constexpr vec_dot_mmq_t vec_dot_mma = StreamQ81Mma<X, Y, Warps>;
};
template <int mmq_x, int mmq_y, int nwarps>
static __device__ __forceinline__ void StreamQ80D4Mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int & k00) {
#ifdef INT8_MMA_AVAILABLE
    typedef mma_int_A_I16K8 mma_A;
    typedef mma_int_B_J8K8  mma_B;
    typedef mma_int_C_I16J8 mma_C;

    constexpr int granularity = mmq_get_granularity_device(mmq_x);
    constexpr int rows_per_warp = 2 * granularity;
    constexpr int ntx = rows_per_warp / mma_C::I;

    y += (threadIdx.y % ntx) * (mma_B::J * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2 * WARP_SIZE;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    #pragma unroll 1
    for (int k01 = 0; k01 < WARP_SIZE; k01 += QI8_0) {
        const int k0 = k00 + k01;
        mma_A A[ntx];
        float dA[ntx][mma_C::ne / 2];
        #pragma unroll
        for (int n = 0; n < ntx; ++n) {
            A[n].load(x_qs + (i0 + n * mma_A::I) * MMQ_MMA_TILE_X_K_Q8_0 + k0, MMQ_MMA_TILE_X_K_Q8_0);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int i = i0 + n * mma_A::I + mma_C::get_i(2 * l);
                dA[n][l] = x_df[i * MMQ_MMA_TILE_X_K_Q8_0 + k0 / QI8_0];
            }
        }
        #pragma unroll
        for (int j0 = 0; j0 < mmq_x; j0 += ntx * mma_C::J) {
            mma_B B;
            float dB[mma_C::ne / 2];
            B.load(y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
            #pragma unroll
            for (int l = 0; l < mma_C::ne / 2; ++l) {
                const int j = j0 + mma_C::get_j(l);
                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
            #pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mma_C C;
                C.mma_K8(A[n], B);
                #pragma unroll
                for (int l = 0; l < mma_C::ne; ++l) {
                    const int index = (j0 / mma_C::J + n) * mma_C::ne + l;
                    sum[index] = __fmaf_rn(float(C.x[l]), dA[n][l / 2] * dB[l % 2], sum[index]);
                }
            }
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(sum); GGML_UNUSED(k00);
    NO_DEVICE_CODE;
#endif
}

template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_Q6_K>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q6_K> {
    static constexpr vec_dot_mmq_t vec_dot_mma = StreamQ6KMma<X, Y, Warps>;
};
// Pipelined IQ3_XXS tile loader: batches row __ldg loads up front, uses
// bit-exact parity-bit sign reconstruction (zero ksigns64 table lookup) and SignMask4.
template <int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void StreamLoadTilesIQ3XXS(
        const char * __restrict__ x, int * __restrict__ x_tile,
        const int & kbx0, const int & i_max, const int & stride) {
#ifdef INT8_MMA_AVAILABLE
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + WARP_SIZE * 2);
    const int kqsx = threadIdx.x & 7;
    constexpr int kStep = nwarps * (WARP_SIZE / 8);
    constexpr int kRows = mmq_y / kStep;
    constexpr int kPipe = (kRows % 2 == 0) ? 2 : 1;

    #pragma unroll 1
    for (int r0 = 0; r0 < kRows; r0 += kPipe) {
        int rowIdx[kPipe];
        uint2 qs2[kPipe];
        uint32_t auxArr[kPipe];
        float dArr[kPipe];
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            int i = (r0 + p) * kStep + threadIdx.y * 4 + (threadIdx.x >> 3);
            if (need_check) i = min(i, i_max);
            rowIdx[p] = i;
            const block_iq3_xxs * bxi = (const block_iq3_xxs *)(x + size_t(i) * stride) + kbx0;
            qs2[p]    = load_u2_b2_stream(bxi->qs + 8 * kqsx);
            auxArr[p] = load_u1_b2_stream(bxi->qs + 64 + 4 * kqsx);
            dArr[p]   = __half2float(__ldg(&bxi->d)) * (0.5f + float(auxArr[p] >> 28)) * 0.5f;
        }
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            const int i = rowIdx[p];
            const uint2 idx2 = qs2[p];
            const uint32_t aux = auxArr[p];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7 = (aux >> (7 * l)) & 0x7Fu;
                const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);
                const uint32_t m0 = gguf_cache_q8::SignMask4(signs);
                const uint32_t m1 = gguf_cache_q8::SignMask4(signs >> 4);
                const uint32_t word = (l < 2) ? idx2.x : idx2.y;
                const int sh = (l & 1) * 16;
                const uint32_t g0 = __ldg(&iq3xxs_grid[(word >> sh) & 0xFFu]);
                const uint32_t g1 = __ldg(&iq3xxs_grid[(word >> (sh + 8)) & 0xFFu]);
                x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + 8 * kqsx + 2 * l + 0] = int((g0 ^ m0) + (m0 & 0x01010101u));
                x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + 8 * kqsx + 2 * l + 1] = int((g1 ^ m1) + (m1 & 0x01010101u));
            }
            x_df[i * MMQ_MMA_TILE_X_K_Q8_0 + kqsx] = dArr[p];
        }
    }
#else
    load_tiles_iq3_xxs<mmq_y, nwarps, need_check>(x, x_tile, kbx0, i_max, stride);
#endif
}

template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_IQ3_S>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_IQ3_S> {
    static constexpr load_tiles_mmq_t load_tiles  = StreamLoadTilesIQ3S<Y, Warps, Check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma = StreamQ80D4Mma<X, Y, Warps>;
};
template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_IQ3_XXS>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_IQ3_XXS> {
    static constexpr load_tiles_mmq_t load_tiles  = StreamLoadTilesIQ3XXS<Y, Warps, Check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma = StreamQ80D4Mma<X, Y, Warps>;
};
// Pipelined single-pass IQ4_XS tile loader: batches 4 rows of __ldg qs + 8B headers
// simultaneously to break generic LD/STS aliasing serialization (4x MLP per warp),
// eliminates the second uncoalesced scale pass, and uses constexpr PRMT codebook.
template <int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void StreamLoadTilesIQ4XS(
        const char * __restrict__ x, int * __restrict__ x_tile,
        const int & kbx0, const int & i_max, const int & stride) {
#ifdef INT8_MMA_AVAILABLE
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + WARP_SIZE * 2);
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    const int lane = threadIdx.x;
    const int k0 = 8 * (lane >> 2) + (lane & 3);
    constexpr int kRows = mmq_y / nwarps;
    constexpr int kPipe = (kRows % 4 == 0) ? 4 : 1;

    #pragma unroll 1
    for (int r0 = 0; r0 < kRows; r0 += kPipe) {
        int rowIdx[kPipe];
        int q4[kPipe];
        uint2 hdr[kPipe];
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            int i = (r0 + p) * nwarps + threadIdx.y;
            if (need_check) i = min(i, i_max);
            rowIdx[p] = i;
            const block_iq4_xs * bxi = (const block_iq4_xs *)(x + size_t(i) * stride) + kbx0;
            q4[p] = __ldg(reinterpret_cast<const int *>(bxi->qs) + lane);
            hdr[p] = (lane == 0) ? __ldg(reinterpret_cast<const uint2 *>(bxi)) : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < kPipe; ++p) {
            const int i = rowIdx[p];
            const uint32_t hx = __shfl_sync(0xffffffffu, hdr[p].x, 0);
            const uint32_t hy = __shfl_sync(0xffffffffu, hdr[p].y, 0);
            if (lane < 8) {
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(hx & 0xFFFFu)));
                const uint32_t sh = hx >> 16;
                const int ls = int((hy >> (4 * lane)) & 0xFu) | (int((sh >> (2 * lane)) & 3u) << 4);
                x_df[i * MMQ_MMA_TILE_X_K_Q8_0 + lane] = d * float(ls - 32);
            }
            const int q = q4[p];
            const uint32_t mask = (0x32103210u | ((uint32_t(q) & 0x88888888u) >> 1));
            uint32_t v1 = __byte_perm(t0, t1, q);
            uint32_t v2 = __byte_perm(t2, t3, q);
            const uint32_t v3 = __byte_perm(v1, v2, mask);
            v1 = __byte_perm(t0, t1, uint32_t(q) >> 16);
            v2 = __byte_perm(t2, t3, uint32_t(q) >> 16);
            const uint32_t v4 = __byte_perm(v1, v2, mask >> 16);
            x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + k0 + 0] = int(__byte_perm(v3, v4, 0x6420));
            x_qs[i * MMQ_MMA_TILE_X_K_Q8_0 + k0 + 4] = int(__byte_perm(v3, v4, 0x7531));
        }
    }
#else
    load_tiles_iq4_xs<mmq_y, nwarps, need_check>(x, x_tile, kbx0, i_max, stride);
#endif
}

template<int X, int Y, int Warps, bool Check>
struct StreamKTraits<X, Y, Warps, Check, GGML_TYPE_IQ4_XS>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_IQ4_XS> {
    static constexpr load_tiles_mmq_t load_tiles  = StreamLoadTilesIQ4XS<Y, Warps, Check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma = StreamQ80D4Mma<X, Y, Warps>;
};

static bool StreamKType(int type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS;
}

static bool MatrixType(int type, int columns) {
    if (columns <= 0) return false;
    if (type == GGML_TYPE_Q2_0) return columns%64 == 0;
    if (type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0) return columns%32 == 0;
    return columns%256 == 0 && (type == GGML_TYPE_IQ2_XXS ||
        type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
        type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
        type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K ||
        type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K);
}
static bool NeedsDs4(int type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
}
static size_t Align(size_t x) { return (x+255)&~size_t(255); }
struct Workspace {
    int capacity, inputRows, activeRows;
    int *counts, *offsets, *cursors, *tileExperts, *groupRoutes, *routeGroups, *tileMeta;
    block_q8_1_mmq *quantized;
    float *products;
    size_t bytes;
    Workspace(void *base, int rows, int hidden, int inter, int experts, int topk) : inputRows(rows) {
        const int routes = rows*topk;
        capacity = ((routes+experts*(kTile-1)+kTile-1)/kTile)*kTile;
        activeRows = capacity;
        size_t used = 0;
        auto take = [&](size_t n) -> void * {
            void *p = base ? static_cast<char *>(base)+used : nullptr;
            used += Align(n);
            return p;
        };
        counts = static_cast<int *>(take(experts*sizeof(int)));
        offsets = static_cast<int *>(take((experts+1)*sizeof(int)));
        cursors = static_cast<int *>(take(experts*sizeof(int)));
        tileExperts = static_cast<int *>(take((capacity/kTile)*sizeof(int)));
        groupRoutes = static_cast<int *>(take(capacity*sizeof(int)));
        routeGroups = static_cast<int *>(take(routes*sizeof(int)));
        tileMeta = static_cast<int *>(take(4*sizeof(int)));
        const int padded = ((std::max(hidden, inter)+255)/256)*256;
        quantized = static_cast<block_q8_1_mmq *>(take(
            size_t(capacity)*(padded/128)*sizeof(block_q8_1_mmq)));
        // Gate/up and down are sequential: reuse one product buffer.
        products = static_cast<float *>(take(
            size_t(capacity)*std::max(2*inter, hidden)*sizeof(float)));
        bytes = used;
    }
};

__global__ void Count(const int *indices, const uint8_t *const *weights,
                      int *counts, int routes, int experts) {
    const int r = blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= routes) return;
    const int e = indices[r];
    if (e >= 0 && e < experts && weights[2*e] && weights[2*e+1]) atomicAdd(counts+e, 1);
}
__global__ void Prefix(const int *counts, int *offsets, int *tileExperts, int experts) {
    __shared__ int sums[1024];
    const int e = threadIdx.x;
    const int count = e < experts ? ((counts[e]+kTile-1)/kTile)*kTile : 0;
    sums[e] = count;
    __syncthreads();
    for (int step = 1; step < blockDim.x; step *= 2) {
        const int previous = e >= step ? sums[e-step] : 0;
        __syncthreads();
        sums[e] += previous;
        __syncthreads();
    }
    if (e < experts) {
        const int begin = sums[e]-count;
        offsets[e] = begin;
        for (int tile = begin/kTile; tile < sums[e]/kTile; ++tile) tileExperts[tile] = e;
        if (e == experts-1) offsets[experts] = sums[e];
    }
}
__global__ void Scatter(const int *indices, const uint8_t *const *weights,
                        const int *offsets, int *cursors, int *groupRoutes,
                        int *routeGroups, int routes, int experts) {
    const int r = blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= routes) return;
    const int e = indices[r];
    int position = -1;
    if (e >= 0 && e < experts && weights[2*e] && weights[2*e+1]) {
        position = offsets[e] + atomicAdd(cursors+e, 1);
        groupRoutes[position] = r;
    }
    routeGroups[r] = position;
}

// Use the same 32-value activation quantizer as the small-batch path. D4
// stores its FP16-rounded scale in float; this avoids changing the Q8 oracle.
template<class T> struct RouteInput {
    const T *input;
    __device__ float get(int, int route, int col, int width) const {
        return mmq_io<T>::to_float(input[size_t(route) * width + col]);
    }
};
template<class Source, bool Ds4 = false>
__global__ void Quantize(Source input, block_q8_1_mmq *output,
                         const int *groupRoutes, const int *activeRows,
                         int columns, int capacity, int rowOffset = 0) {
    const int row = rowOffset + blockIdx.y;
    if (row >= *activeRows) return;
    const int col = blockIdx.x*blockDim.x+threadIdx.x;
    const int padded = ((columns+255)/256)*256;
    if (col >= padded) return;
    const int route = groupRoutes ? groupRoutes[row] : row;
    const float x = route >= 0 && col < columns ? input.get(row, route, col, columns) : 0.0f;
    float maximum = fabsf(x), sum = x;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, m));
        if constexpr (Ds4) sum += __shfl_xor_sync(0xffffffff, sum, m);
    }
    const float scale = maximum/127.0f;
    auto &q = output[size_t(col/128)*capacity + row];
    q.qs[col%128] = maximum == 0 ? 0 : int8_t(roundf(x/scale));
    if (col%32 == 0) {
        if constexpr (Ds4) {
            const float sc = fmaxf(-65504.0f, fminf(65504.0f, scale));
            const float sm = fmaxf(-65504.0f, fminf(65504.0f, sum));
            q.ds4[(col%128)/32] = make_half2(__float2half(sc), __float2half(sm));
        } else {
            q.d4[(col%128)/32] = __half2float(__float2half_rn(scale));
        }
    }
}

template<class T, bool Ds4, class ProdT = float>
__global__ void ActivateAndQuantize(const ProdT *products, block_q8_1_mmq *output,
                                    const int *groupRoutes, const int *activeRows,
                                    int inter, int capacity, int rowOffset) {
    const int row = rowOffset + blockIdx.y;
    if (row >= *activeRows) return;
    const int col = blockIdx.x*blockDim.x+threadIdx.x;
    const int padded = ((inter+255)/256)*256;
    if (col >= padded) return;
    const int route = groupRoutes[row];
    float x = 0.0f;
    if (route >= 0 && col < inter) {
        float g, u;
        if constexpr (std::is_same_v<ProdT, T>) {
            g = mmq_io<T>::to_float(products[size_t(row)*2*inter+col]);
            u = mmq_io<T>::to_float(products[size_t(row)*2*inter+inter+col]);
        } else {
            g = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row)*2*inter+col]));
            u = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row)*2*inter+inter+col]));
        }
        x = mmq_io<T>::to_float(mmq_io<T>::from_float(g/(1.0f+expf(-g))*u));
    }
    float maximum = fabsf(x), sum = x;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, m));
        if constexpr (Ds4) sum += __shfl_xor_sync(0xffffffff, sum, m);
    }
    const float scale = maximum/127.0f;
    auto &q = output[size_t(col/128)*capacity + row];
    q.qs[col%128] = maximum == 0 ? 0 : int8_t(roundf(x/scale));
    if (col%32 == 0) {
        if constexpr (Ds4) {
            const float sc = fmaxf(-65504.0f, fminf(65504.0f, scale));
            const float sm = fmaxf(-65504.0f, fminf(65504.0f, sum));
            q.ds4[(col%128)/32] = make_half2(__float2half(sc), __float2half(sm));
        } else {
            q.d4[(col%128)/32] = __half2float(__float2half_rn(scale));
        }
    }
}

template<ggml_type Type, int Tile = kTile, bool SelectRows = false, bool NativeV41 = false, bool StandardMmq = false>
__global__ void Matmul(const uint8_t *const *weights, int part,
                       const block_q8_1_mmq *input, float *output,
                       const int *counts, const int *offsets, const int *tileExperts,
                       int experts, int columns, int width, int capacity, int stride) {
    if (blockIdx.y*kTile >= offsets[experts]) return;
    const int e = tileExperts[blockIdx.y], begin = offsets[e];
    // Hybrid streaming can contain tiny and busy experts in the same upload.
    // Each expert is handled by exactly one tile width; routing stays padded
    // to 16 rows; Q2_K uses its separate integer-scaled accumulation.
    if constexpr (SelectRows) {
        const int rows = counts[e];
        if constexpr (Tile == 16) { if (rows > 16) return; }
        if constexpr (Tile == 32) { if (rows <= 16 || rows > 32) return; }
        if constexpr (Tile == 64) { if (rows <= 32) return; }
    }
    const int packedTile = blockIdx.y-begin/kTile;
    // Keep the 16-row routing/workspace layout. Only the first CTA of each
    // wider tile computes; this avoids padding every expert to 64 rows.
    if (packedTile%(Tile/kTile)) return;
    const int localTile = packedTile/(Tile/kTile);
    const int padded = ((columns+255)/256)*256;
    if constexpr (StandardMmq) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, StreamTraits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, (Type == GGML_TYPE_Q2_0 ? columns : padded)/ggml_cuda_type_traits<Type>::qk);
    } else if constexpr (SelectRows && !NativeV41 && Type == GGML_TYPE_Q2_K) {
        hybrid_q2_mmq::Compute<Tile>(weights[2*e+part], input+begin,
            output+size_t(begin)*width, padded, width, stride, counts[e], capacity, localTile);
    } else if constexpr (SelectRows && !NativeV41 && Type == GGML_TYPE_Q4_K) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, hybrid_q4_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else if constexpr (NativeV41 && (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q4_K || Type == GGML_TYPE_IQ1_S)) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, native_v41_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else if constexpr (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q4_K) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, v41_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, StreamTraits, (Tile > kTile)>(
        reinterpret_cast<const char *>(weights[2*e+part]),
        reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
        nullptr, padded, width, stride, padded, counts[e], capacity, width,
        blockIdx.x, localTile, 0, (Type == GGML_TYPE_Q2_0 ? columns : padded)/ggml_cuda_type_traits<Type>::qk);
}

template<class T>
__global__ void Activate(const float *products, T *gate, const int *routeGroups,
                         int routes, int inter) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= routes*inter) return;
    const int row = routeGroups[i/inter], col = i%inter;
    float g = 0, u = 0;
    if (row >= 0) {
        g = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row)*2*inter+col]));
        u = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row)*2*inter+inter+col]));
    }
    gate[i] = mmq_io<T>::from_float(g/(1.0f+expf(-g))*u);
}
template<class T, class ProdT = float>
__global__ void Reduce(const ProdT *products, T *output, const int *routeGroups,
                       const float *scores, int rows, int hidden, int topk) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= rows*hidden) return;
    float sum = 0;
    for (int k = 0; k < topk; ++k) {
        const int route = (i/hidden)*topk+k, group = routeGroups[route];
        float v = 0.0f;
        if (group >= 0) {
            if constexpr (std::is_same_v<ProdT, T>)
                v = mmq_io<T>::to_float(products[size_t(group)*hidden+i%hidden]);
            else
                v = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(group)*hidden+i%hidden]));
        }
        sum += v*scores[route];
    }
    output[i] = mmq_io<T>::from_float(sum);
}

// Vectorized 128-bit coalesced reduction over T-typed grouped products (half/bf16).
// One block per token row caches topk routeGroups & scores once in shared memory.
template<class T>
__global__ void ReduceVec8(const T * __restrict__ products, T * __restrict__ output,
                           const int * __restrict__ routeGroups, const float * __restrict__ scores,
                           int rows, int hidden, int topk) {
    static_assert(sizeof(T) == 2, "ReduceVec8 requires 16-bit elements");
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ int sGroups[32];
    __shared__ float sScores[32];
    if (threadIdx.x < topk && threadIdx.x < 32) {
        const int route = row * topk + threadIdx.x;
        sGroups[threadIdx.x] = routeGroups[route];
        sScores[threadIdx.x] = scores[route];
    }
    __syncthreads();
    const int hidden8 = hidden >> 3;
    for (int col8 = threadIdx.x; col8 < hidden8; col8 += blockDim.x) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < topk; ++k) {
            const int g = k < 32 ? sGroups[k] : routeGroups[row * topk + k];
            if (g < 0) continue;
            const float sc = k < 32 ? sScores[k] : scores[row * topk + k];
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(products + size_t(g) * hidden) + col8);
            const T *vals = reinterpret_cast<const T *>(&raw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) acc[u] = __fmaf_rn(mmq_io<T>::to_float(vals[u]), sc, acc[u]);
        }
        uint4 outRaw;
        T *outVals = reinterpret_cast<T *>(&outRaw);
        #pragma unroll
        for (int u = 0; u < 8; ++u) outVals[u] = mmq_io<T>::from_float(acc[u]);
        reinterpret_cast<uint4 *>(output + size_t(row) * hidden)[col8] = outRaw;
    }
}

__global__ void BuildStreamKTiles(const int * __restrict__ counts,
                                  int * __restrict__ tileExperts,
                                  int * __restrict__ cursors,
                                  int * __restrict__ tileMeta,
                                  int experts, int capTiles, int wideTile = 128) {
    __shared__ int sNum[3];
    if (threadIdx.x < 3) sNum[threadIdx.x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const int rows = counts[e];
        if (rows <= 0) continue;
        const int full = rows / wideTile;
        const int tail = rows % wideTile;
        const int count = full + (tail > wideTile / 2);
        if (count) {
            const int base = atomicAdd(&sNum[0], count);
            for (int t = 0; t < count; ++t)
                tileExperts[base + t] = (e << 16) | (t * (wideTile / kTile));
        }
        if (tail && tail <= wideTile / 2) {
            const int item = (e << 16) | (full * (wideTile / kTile));
            if (tail > 32) cursors[atomicAdd(&sNum[1], 1)] = item;
            else tileExperts[capTiles - 1 - atomicAdd(&sNum[2], 1)] = item;
        }
    }
    __syncthreads();
    if (threadIdx.x < 3) tileMeta[threadIdx.x] = sNum[threadIdx.x];
}

// MMA and DP4A dot products consume different shared-memory weight layouts.
template<int X, int Y, int Warps, bool Check, ggml_type Type>
#ifdef INT8_MMA_AVAILABLE
using GroupedStreamTraits = StreamKTraits<X, Y, Warps, Check, Type>;
#else
using GroupedStreamTraits = mmq_type_traits<X, Y, Warps, Check, Type>;
#endif

template<ggml_type Type, int Tile, class OutputT, int Bucket>
__global__ void __launch_bounds__(MMQ_NWARPS * 32, (Tile <= 32) ? 2 : 1)
MatmulStreamKCompact(const uint8_t *const *weights, int part,
                     const block_q8_1_mmq *input, OutputT *output,
                     const int *counts, const int *offsets,
                     const int *tileExperts, const int *cursors, const int *tileMeta,
                     int capTiles, int columns, int width, int capacity, int stride) {
    if (int(blockIdx.y) >= tileMeta[Bucket]) return;
    const uint32_t item = (Bucket == 0) ? uint32_t(tileExperts[blockIdx.y])
        : (Bucket == 1) ? uint32_t(cursors[blockIdx.y])
        : uint32_t(tileExperts[capTiles - 1 - int(blockIdx.y)]);
    const int e = int(item >> 16);
    const int localRow = int(item & 0xFFFFu) * kTile;
    const int begin = offsets[e];
    int tileRows = counts[e] - localRow;
    if (tileRows > Tile) tileRows = Tile;
    const int padded = ((columns + 255) / 256) * 256;
    mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, GroupedStreamTraits, (Tile > kTile), OutputT>(
        reinterpret_cast<const char *>(weights[2 * e + part]),
        reinterpret_cast<const char *>(input + begin + localRow),
        output + size_t(begin + localRow) * width,
        nullptr, padded, width, stride, padded, tileRows, capacity, width,
        blockIdx.x, 0, 0, padded / ggml_cuda_type_traits<Type>::qk);
}

#include "fastllm-gguf-moe-soa-sm75.cuh"

// Keep device-dependent MMA/DP4A traits out of the CUDA kernel symbol.
template<bool Soa> struct MatrixLayout {
    template<int X, int Y, int Warps, bool Check, ggml_type Type>
    using Traits = GroupedStreamTraits<X, Y, Warps, Check, Type>;
};
template<> struct MatrixLayout<true> {
    template<int X, int Y, int Warps, bool Check, ggml_type Type>
    using Traits = SoaStreamTraits<X, Y, Warps, Check, Type>;
};

template<ggml_type Type, int Tile, class OutputT, bool Soa = false>
__global__ void __launch_bounds__(MMQ_NWARPS * 32, (Tile <= 32) ? 2 : 1)
MatmulStreamK(const uint8_t *const *weights, int part,
              const block_q8_1_mmq *input, OutputT *output,
              const int *counts, const int *offsets, const int *tileExperts,
              int experts, int columns, int width, int capacity, int stride) {
    if (blockIdx.y * kTile >= offsets[experts]) return;
    const int e = tileExperts[blockIdx.y], begin = offsets[e];
    const int packedTile = blockIdx.y - begin / kTile;
    if (packedTile % (Tile / kTile)) return;
    const int localRow = packedTile * kTile;
    int tileRows = counts[e] - localRow;
    if (tileRows > Tile) tileRows = Tile;
    const int padded = ((columns + 255) / 256) * 256;
    mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, MatrixLayout<Soa>::template Traits, (Tile > kTile), OutputT>(
        reinterpret_cast<const char *>(weights[2 * e + part]),
        reinterpret_cast<const char *>(input + begin + localRow),
        output + size_t(begin + localRow) * width,
        nullptr, padded, width, stride, padded, tileRows, capacity, width,
        blockIdx.x, 0, 0, padded / ggml_cuda_type_traits<Type>::qk);
}

template<ggml_type Type, int Tile, class OutputT, int Bucket>
static void LaunchMatrixStreamKCompact(const uint8_t *const *weights, int part, Workspace &w, OutputT *products,
                                       int gridY, int columns, int width, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int outputTile = get_mmq_y_host(cc);
    const int shared = mmq_get_shmem<Type>(Tile, outputTile, cc);
    static std::once_flag initialized[GGML_CUDA_MAX_DEVICES];
    std::call_once(initialized[device], [shared]() {
        CUDA_CHECK(cudaFuncSetAttribute(MatmulStreamKCompact<Type, Tile, OutputT, Bucket>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
    MatmulStreamKCompact<Type, Tile, OutputT, Bucket><<<dim3((width + outputTile - 1) / outputTile, gridY),
        dim3(32, MMQ_NWARPS), shared, stream>>>(weights, part, w.quantized, products,
            w.counts, w.offsets, w.tileExperts, w.cursors, w.tileMeta,
            w.capacity / kTile, columns, width, w.capacity,
            int(ggml_row_size(Type, columns)));
}

template<ggml_type Type, int Tile, class OutputT, bool Soa = false>
static void LaunchMatrixStreamK(const uint8_t *const *weights, int part, Workspace &w, OutputT *products,
                                int experts, int columns, int width, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int outputTile = get_mmq_y_host(cc);
    const int shared = mmq_get_shmem<Type>(Tile, outputTile, cc);
    static std::once_flag initialized[GGML_CUDA_MAX_DEVICES];
    std::call_once(initialized[device], [shared]() {
        CUDA_CHECK(cudaFuncSetAttribute(MatmulStreamK<Type, Tile, OutputT, Soa>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
    MatmulStreamK<Type, Tile, OutputT, Soa><<<dim3((width + outputTile - 1) / outputTile, w.activeRows / kTile),
        dim3(32, MMQ_NWARPS), shared, stream>>>(weights, part, w.quantized, products,
            w.counts, w.offsets, w.tileExperts, experts, columns, width, w.capacity,
            int(ggml_row_size(Type, columns)));
}

// L2-resident on-the-fly K-quant -> FP16 dequantizer + cublasGemmGroupedBatchedEx
// for large prefill batches (rows >= 4096) on SM120. Zero extra VRAM (reuses Workspace).
__global__ void GatherHalfVec8(const half * __restrict__ input, half * __restrict__ output,
                               const int * __restrict__ groupRoutes, const int * __restrict__ activeRows,
                               int hidden, int topk) {
    const int row = blockIdx.x;
    if (row >= *activeRows) return;
    const int route = groupRoutes[row];
    const int hidden8 = hidden >> 3;
    uint4 *dst = reinterpret_cast<uint4 *>(output + size_t(row) * hidden);
    if (route < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int c = threadIdx.x; c < hidden8; c += blockDim.x) dst[c] = z;
        return;
    }
    const uint4 *src = reinterpret_cast<const uint4 *>(input + size_t(route / topk) * hidden);
    for (int c = threadIdx.x; c < hidden8; c += blockDim.x) dst[c] = __ldg(src + c);
}

__global__ void ActivateHalfSwiGLU(const half * __restrict__ gateUp, half * __restrict__ actOut,
                                   const int * __restrict__ groupRoutes, const int * __restrict__ activeRows,
                                   int inter) {
    const int row = blockIdx.x;
    if (row >= *activeRows) return;
    const int route = groupRoutes[row];
    const int inter8 = inter >> 3;
    uint4 *dst = reinterpret_cast<uint4 *>(actOut + size_t(row) * inter);
    if (route < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int c = threadIdx.x; c < inter8; c += blockDim.x) dst[c] = z;
        return;
    }
    const uint4 *gSrc = reinterpret_cast<const uint4 *>(gateUp + size_t(row) * 2 * inter);
    const uint4 *uSrc = reinterpret_cast<const uint4 *>(gateUp + size_t(row) * 2 * inter + inter);
    for (int c = threadIdx.x; c < inter8; c += blockDim.x) {
        const uint4 gRaw = __ldg(gSrc + c);
        const uint4 uRaw = __ldg(uSrc + c);
        const half *gH = reinterpret_cast<const half *>(&gRaw);
        const half *uH = reinterpret_cast<const half *>(&uRaw);
        uint4 outRaw;
        half *oH = reinterpret_cast<half *>(&outRaw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __half2float(gH[i]);
            const float u = __half2float(uH[i]);
            oH[i] = __float2half(g / (1.0f + __expf(-g)) * u);
        }
        dst[c] = outRaw;
    }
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

template<ggml_type Type>
__global__ void __launch_bounds__(256, 4)
DequantExpertChunkToHalf(const uint8_t *const * __restrict__ weights, int part,
                         half * __restrict__ dst, const int * __restrict__ expertIds,
                         int numExperts, int rowsPerExpert, int cols,
                         int log2BlocksPerRow, int log2BlocksPerExpert) {
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_S) ? 512 : ((Type == GGML_TYPE_IQ3_XXS) ? 256 : 1);
    __shared__ uint32_t sGrid[kGridElems];
    if constexpr (Type == GGML_TYPE_IQ3_S) {
        sGrid[threadIdx.x]       = __ldg(&iq3s_grid[threadIdx.x]);
        sGrid[threadIdx.x + 256] = __ldg(&iq3s_grid[threadIdx.x + 256]);
        __syncthreads();
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        sGrid[threadIdx.x] = __ldg(&iq3xxs_grid[threadIdx.x]);
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t blocksPerRow = uint32_t(cols >> 8);
    const uint32_t blocksPerExpert = uint32_t(rowsPerExpert) * blocksPerRow;
    const uint32_t totalBlocks = uint32_t(numExperts) * blocksPerExpert;
    const uint32_t gid = uint32_t(blockIdx.x) * 8u + uint32_t(warp);
    if (gid >= totalBlocks) return;

    uint32_t slot, rem, row, blk;
    if (log2BlocksPerExpert >= 0) {
        slot = gid >> log2BlocksPerExpert;
        rem = gid & (blocksPerExpert - 1u);
    } else {
        slot = gid / blocksPerExpert;
        rem = gid - slot * blocksPerExpert;
    }
    if (log2BlocksPerRow >= 0) {
        row = rem >> log2BlocksPerRow;
        blk = rem & (blocksPerRow - 1u);
    } else {
        row = rem / blocksPerRow;
        blk = rem - row * blocksPerRow;
    }
    const int e = __ldg(&expertIds[slot]);
    const uint8_t *wBase = weights[2 * e + part];

    const int sub = lane >> 2; // 0..7 (32-elem sub-block)
    const int k = lane & 3;    // 0..3 (8-elem group inside sub-block)

    uint4 outRaw;
    half *oH = reinterpret_cast<half *>(&outRaw);

    if constexpr (Type == GGML_TYPE_Q4_K) {
        const block_q4_K *b = reinterpret_cast<const block_q4_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int chunk64 = sub >> 1;
        const int shift = (sub & 1) * 4;
        const unsigned sc = sub < 4 ? (__ldg(&b->scales[sub]) & 63u)
            : ((__ldg(&b->scales[sub + 4]) & 15u) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4));
        const unsigned m = sub < 4 ? (__ldg(&b->scales[sub + 4]) & 63u)
            : ((__ldg(&b->scales[sub + 4]) >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4));
        const float2 dm = __half22float2(__ldg(&b->dm));
        const float d = dm.x * float(sc);
        const float minv = dm.y * float(m);
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
        const uint32_t q0 = __ldg(qs32 + k * 2 + 0);
        const uint32_t q1 = __ldg(qs32 + k * 2 + 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oH[i]     = __float2half(__fmaf_rn(d, float((q0 >> (i * 8 + shift)) & 0xFu), -minv));
            oH[i + 4] = __float2half(__fmaf_rn(d, float((q1 >> (i * 8 + shift)) & 0xFu), -minv));
        }
    } else if constexpr (Type == GGML_TYPE_Q5_K) {
        const block_q5_K *b = reinterpret_cast<const block_q5_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int chunk64 = sub >> 1;
        const int shift = (sub & 1) * 4;
        const unsigned sc = sub < 4 ? (__ldg(&b->scales[sub]) & 63u)
            : ((__ldg(&b->scales[sub + 4]) & 15u) | ((__ldg(&b->scales[sub - 4]) >> 6) << 4));
        const unsigned m = sub < 4 ? (__ldg(&b->scales[sub + 4]) & 63u)
            : ((__ldg(&b->scales[sub + 4]) >> 4) | ((__ldg(&b->scales[sub]) >> 6) << 4));
        const float2 dm = __half22float2(__ldg(&b->dm));
        const float d = dm.x * float(sc);
        const float minv = dm.y * float(m);
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
        const uint32_t *qh32 = reinterpret_cast<const uint32_t *>(b->qh);
        const uint32_t q0 = __ldg(qs32 + k * 2 + 0);
        const uint32_t q1 = __ldg(qs32 + k * 2 + 1);
        const uint32_t h0 = __ldg(qh32 + k * 2 + 0);
        const uint32_t h1 = __ldg(qh32 + k * 2 + 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v0 = ((q0 >> (i * 8 + shift)) & 0xFu) | (((h0 >> (i * 8 + sub)) & 1u) << 4);
            const uint32_t v1 = ((q1 >> (i * 8 + shift)) & 0xFu) | (((h1 >> (i * 8 + sub)) & 1u) << 4);
            oH[i]     = __float2half(__fmaf_rn(d, float(v0), -minv));
            oH[i + 4] = __float2half(__fmaf_rn(d, float(v1), -minv));
        }
    } else if constexpr (Type == GGML_TYPE_Q6_K) {
        const block_q6_K *b = reinterpret_cast<const block_q6_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int h128 = sub >> 2;
        const int qtr = sub & 3;
        const uint8_t *qlSrc = b->ql + h128 * 64 + (qtr & 1) * 32 + k * 8;
        const uint8_t *qhSrc = b->qh + h128 * 32 + k * 8;
        const int qlShift = (qtr & 2) * 2;
        const int qhShift = qtr * 2;
        const float dSc = __half2float(__ldg(&b->d)) * float(__ldg(&b->scales[2 * sub + (k >> 1)]));
        const uint2 ql = load_u2_b2(qlSrc);
        const uint2 qh = load_u2_b2(qhSrc);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v0 = int(((ql.x >> (i * 8 + qlShift)) & 0xFu) | (((qh.x >> (i * 8 + qhShift)) & 3u) << 4)) - 32;
            const int v1 = int(((ql.y >> (i * 8 + qlShift)) & 0xFu) | (((qh.y >> (i * 8 + qhShift)) & 3u) << 4)) - 32;
            oH[i]     = __float2half(dSc * float(v0));
            oH[i + 4] = __float2half(dSc * float(v1));
        }
    } else if constexpr (Type == GGML_TYPE_IQ3_S) {
        const block_iq3_s *b = reinterpret_cast<const block_iq3_s *>(wBase) + size_t(row) * blocksPerRow + blk;
        const uint16_t qPair = __ldg(reinterpret_cast<const uint16_t *>(b->qs + 8 * sub + 2 * k));
        const uint32_t qh = uint32_t(__ldg(&b->qh[sub]));
        const uint32_t signs = uint32_t(__ldg(&b->signs[4 * sub + k]));
        const uint32_t g0 = sGrid[(qPair & 0xFFu) | ((qh << (8 - 2 * k)) & 0x100u)];
        const uint32_t g1 = sGrid[(qPair >> 8) | ((qh << (7 - 2 * k)) & 0x100u)];
        const int sc = 1 + 2 * int((__ldg(&b->scales[sub >> 1]) >> ((sub & 1) * 4)) & 0xFu);
        const float d = __half2float(__ldg(&b->d)) * float(sc);
        const uint32_t m0 = gguf_cache_q8::SignMask4(signs);
        const uint32_t m1 = gguf_cache_q8::SignMask4(signs >> 4);
        const int v0 = int((g0 ^ m0) + (m0 & 0x01010101u));
        const int v1 = int((g1 ^ m1) + (m1 & 0x01010101u));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oH[i]     = __float2half(d * float(int(int8_t((v0 >> (i * 8)) & 0xFF))));
            oH[i + 4] = __float2half(d * float(int(int8_t((v1 >> (i * 8)) & 0xFF))));
        }
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs *b = reinterpret_cast<const block_iq3_xxs *>(wBase) + size_t(row) * blocksPerRow + blk;
        const uint16_t qPair = __ldg(reinterpret_cast<const uint16_t *>(b->qs + 8 * sub + 2 * k));
        const uint32_t aux = load_u1_b2_stream(b->qs + 64 + 4 * sub);
        const uint32_t s7 = (aux >> (7 * k)) & 0x7Fu;
        const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);
        const uint32_t g0 = sGrid[qPair & 0xFFu];
        const uint32_t g1 = sGrid[qPair >> 8];
        const float d = __half2float(__ldg(&b->d)) * (0.5f + float(aux >> 28)) * 0.5f;
        const uint32_t m0 = gguf_cache_q8::SignMask4(signs);
        const uint32_t m1 = gguf_cache_q8::SignMask4(signs >> 4);
        const int v0 = int((g0 ^ m0) + (m0 & 0x01010101u));
        const int v1 = int((g1 ^ m1) + (m1 & 0x01010101u));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oH[i]     = __float2half(d * float(int(int8_t((v0 >> (i * 8)) & 0xFF))));
            oH[i + 4] = __float2half(d * float(int(int8_t((v1 >> (i * 8)) & 0xFF))));
        }
    } else if constexpr (Type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs *b = reinterpret_cast<const block_iq4_xs *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int ls = int((__ldg(&b->scales_l[sub >> 1]) >> ((sub & 1) * 4)) & 0xFu)
                     | (int((__ldg(&b->scales_h) >> (2 * sub)) & 3u) << 4);
        const float d = __half2float(__ldg(&b->d)) * float(ls - 32);
        const uint2 q = __ldg(reinterpret_cast<const uint2 *>(b->qs + 16 * sub + (k & 1) * 8));
        auto unpackIQ4 = [](int q4) -> int2 {
            constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
            const uint32_t mask = (0x32103210u | ((uint32_t(q4) & 0x88888888u) >> 1));
            uint32_t a = __byte_perm(t0, t1, q4), b = __byte_perm(t2, t3, q4);
            const uint32_t v3 = __byte_perm(a, b, mask);
            a = __byte_perm(t0, t1, uint32_t(q4) >> 16); b = __byte_perm(t2, t3, uint32_t(q4) >> 16);
            const uint32_t v4 = __byte_perm(a, b, mask >> 16);
            return make_int2(__byte_perm(v3, v4, 0x6420), __byte_perm(v3, v4, 0x7531));
        };
        const int2 v0 = unpackIQ4(int(q.x));
        const int2 v1 = unpackIQ4(int(q.y));
        const int p0 = (k < 2) ? v0.x : v0.y;
        const int p1 = (k < 2) ? v1.x : v1.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oH[i]     = __float2half(d * float(int(int8_t((p0 >> (i * 8)) & 0xFF))));
            oH[i + 4] = __float2half(d * float(int(int8_t((p1 >> (i * 8)) & 0xFF))));
        }
    }

    reinterpret_cast<uint4 *>(dst)[size_t(gid) * 32 + lane] = outRaw;
}

static inline int ExactLog2Pow2(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}

static void LaunchDequantChunk(int type, const uint8_t *const *weights, int part, half *dst,
                               const int *expertIds, int numExperts, int rowsPerExpert, int cols,
                               cudaStream_t stream) {
    const int blocksPerRow = cols >> 8;
    const int log2Bpr = ExactLog2Pow2(blocksPerRow);
    const int log2Bpe = ExactLog2Pow2(rowsPerExpert * blocksPerRow);
    const size_t totalBlocks = size_t(numExperts) * rowsPerExpert * blocksPerRow;
    const unsigned int grid = static_cast<unsigned int>((totalBlocks + 7) / 8);
    if (type == GGML_TYPE_Q4_K)
        DequantExpertChunkToHalf<GGML_TYPE_Q4_K><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
    else if (type == GGML_TYPE_Q5_K)
        DequantExpertChunkToHalf<GGML_TYPE_Q5_K><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
    else if (type == GGML_TYPE_Q6_K)
        DequantExpertChunkToHalf<GGML_TYPE_Q6_K><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
    else if (type == GGML_TYPE_IQ3_S)
        DequantExpertChunkToHalf<GGML_TYPE_IQ3_S><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
    else if (type == GGML_TYPE_IQ3_XXS)
        DequantExpertChunkToHalf<GGML_TYPE_IQ3_XXS><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
    else if (type == GGML_TYPE_IQ4_XS)
        DequantExpertChunkToHalf<GGML_TYPE_IQ4_XS><<<grid, 256, 0, stream>>>(
            weights, part, dst, expertIds, numExperts, rowsPerExpert, cols, log2Bpr, log2Bpe);
}

struct CublasMoePinnedMeta {
    static constexpr int kMaxExp = 1024;
    struct HostBuf {
        int counts[kMaxExp];
        int offsets[kMaxExp + 1];
        // Contiguous H2D payload (copied in one cudaMemcpyAsync):
        const void *guA[kMaxExp];
        const void *guB[kMaxExp];
        void *guC[kMaxExp];
        const void *dnA[kMaxExp];
        const void *dnB[kMaxExp];
        void *dnC[kMaxExp];
        int expertIds[kMaxExp];
    };
    HostBuf *h = nullptr;
    bool tried = false;
    HostBuf *Get() {
        if (!tried) {
            tried = true;
            if (cudaHostAlloc(&h, sizeof(HostBuf), cudaHostAllocDefault) != cudaSuccess) {
                h = nullptr;
            }
        }
        return h;
    }
};

static bool RunPrefillCublasHalf(
        const half *input, half *output, const uint8_t *const *weights,
        const float *scores, Workspace &w,
        int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
        cudaEvent_t downWeightsReady, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc < 1200 || rows < 4096 || (hidden & 255) != 0 || (inter & 255) != 0 ||
        experts <= 0 || experts > CublasMoePinnedMeta::kMaxExp || FastllmCudaGraphIsCapturing()) return false;
    auto isDequantHalfType = [](int t) {
        return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
               t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ4_XS;
    };
    if (!isDequantHalfType(gt) || !isDequantHalfType(dt)) return false;
    if ((reinterpret_cast<uintptr_t>(input) & 15) != 0 || (reinterpret_cast<uintptr_t>(output) & 15) != 0)
        return false;

    const int padded = ((std::max(hidden, inter) + 255) / 256) * 256;
    const size_t quantBytes = size_t(w.capacity) * (padded / 128) * sizeof(block_q8_1_mmq);
    const size_t prodBytes = size_t(w.capacity) * std::max(2 * inter, hidden) * sizeof(float);

    constexpr int kGuChunk = 16;  // 16 * 1024 * 2048 * 2 = 64 MiB (L2-resident on 96 MiB SM120, sequential)
    constexpr int kDnChunk = 16;  // 16 * 2048 * 512 * 2 = 32 MiB (L2-resident, proven optimal)
    const size_t gatheredBytes = Align(size_t(w.capacity) * hidden * sizeof(half));
    const size_t gateUpBytes = Align(size_t(w.capacity) * 2 * inter * sizeof(half));
    const size_t actBytes = Align(size_t(w.capacity) * inter * sizeof(half));
    const size_t guBufBytes = Align(size_t(kGuChunk) * (2 * inter) * hidden * sizeof(half));
    const size_t dnBufBytes = Align(size_t(kDnChunk) * hidden * inter * sizeof(half));
    const size_t payloadBytes = Align(sizeof(CublasMoePinnedMeta::HostBuf) - offsetof(CublasMoePinnedMeta::HostBuf, guA));

    // Verify all scratch buffers fit strictly inside existing Workspace with zero extra VRAM allocation.
    if (gateUpBytes > quantBytes || dnBufBytes > quantBytes) return false;
    if (gatheredBytes + guBufBytes + payloadBytes > prodBytes) return false;
    if (gatheredBytes + actBytes + payloadBytes > prodBytes) return false;

    static thread_local CublasMoePinnedMeta pinnedMeta;
    static thread_local CublasMoePinnedMeta::HostBuf fallbackMeta;
    auto *hm = pinnedMeta.Get();
    if (!hm) hm = &fallbackMeta;

    // Fetch counts & offsets via pinned D2H (~2 KB, eager prefill only).
    CUDA_CHECK(cudaMemcpyAsync(hm->counts, w.counts, experts * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hm->offsets, w.offsets, (experts + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int nActive = 0;
    for (int e = 0; e < experts; ++e) {
        if (hm->counts[e] > 0) hm->expertIds[nActive++] = e;
    }
    if (nActive == 0) {
        CUDA_CHECK(cudaMemsetAsync(output, 0, size_t(rows) * hidden * sizeof(half), stream));
        return true;
    }
    // Sort active experts by token count descending to balance tile density across chunks
    // and minimize wave-quantization tail cost on small trailing experts.
    std::sort(hm->expertIds, hm->expertIds + nActive, [&](int a, int b) {
        return hm->counts[a] > hm->counts[b];
    });

    char *pBase = reinterpret_cast<char *>(w.products);
    char *qBase = reinterpret_cast<char *>(w.quantized);

    half *gatheredHalf = reinterpret_cast<half *>(pBase);
    half *guScratch = reinterpret_cast<half *>(pBase + gatheredBytes);
    half *gateUpHalf = reinterpret_cast<half *>(qBase);
    half *actHalf = reinterpret_cast<half *>(pBase + gatheredBytes);
    half *downHalf = reinterpret_cast<half *>(pBase);
    half *dnScratch = reinterpret_cast<half *>(qBase);

    char *dMetaBase = pBase + std::max(gatheredBytes + guBufBytes, gatheredBytes + actBytes);
    constexpr size_t kOffGuA = 0;
    constexpr size_t kOffGuB = offsetof(CublasMoePinnedMeta::HostBuf, guB) - offsetof(CublasMoePinnedMeta::HostBuf, guA);
    constexpr size_t kOffGuC = offsetof(CublasMoePinnedMeta::HostBuf, guC) - offsetof(CublasMoePinnedMeta::HostBuf, guA);
    constexpr size_t kOffDnA = offsetof(CublasMoePinnedMeta::HostBuf, dnA) - offsetof(CublasMoePinnedMeta::HostBuf, guA);
    constexpr size_t kOffDnB = offsetof(CublasMoePinnedMeta::HostBuf, dnB) - offsetof(CublasMoePinnedMeta::HostBuf, guA);
    constexpr size_t kOffDnC = offsetof(CublasMoePinnedMeta::HostBuf, dnC) - offsetof(CublasMoePinnedMeta::HostBuf, guA);
    constexpr size_t kOffIds = offsetof(CublasMoePinnedMeta::HostBuf, expertIds) - offsetof(CublasMoePinnedMeta::HostBuf, guA);

    const void **dGuA = reinterpret_cast<const void **>(dMetaBase + kOffGuA);
    const void **dGuB = reinterpret_cast<const void **>(dMetaBase + kOffGuB);
    void **dGuC       = reinterpret_cast<void **>(dMetaBase + kOffGuC);
    const void **dDnA = reinterpret_cast<const void **>(dMetaBase + kOffDnA);
    const void **dDnB = reinterpret_cast<const void **>(dMetaBase + kOffDnB);
    void **dDnC       = reinterpret_cast<void **>(dMetaBase + kOffDnC);
    int *dExpertIds   = reinterpret_cast<int *>(dMetaBase + kOffIds);

    // Phase 1: Gather FP16 activations
    GatherHalfVec8<<<w.capacity, 256, 0, stream>>>(
        input, gatheredHalf, w.groupRoutes, w.offsets + experts, hidden, topk);

    // Populate ALL gate_up and down pointer tables on pinned host and upload in ONE H2D copy.
    for (int i = 0; i < nActive; ++i) {
        const int e = hm->expertIds[i];
        const int guSlot = i % kGuChunk;
        const int dnSlot = i % kDnChunk;
        const int offTok = hm->offsets[e];
        hm->guA[i] = guScratch + size_t(guSlot) * (2 * inter) * hidden;
        hm->guB[i] = gatheredHalf + size_t(offTok) * hidden;
        hm->guC[i] = gateUpHalf + size_t(offTok) * (2 * inter);
        hm->dnA[i] = dnScratch + size_t(dnSlot) * hidden * inter;
        hm->dnB[i] = actHalf + size_t(offTok) * inter;
        hm->dnC[i] = downHalf + size_t(offTok) * hidden;
    }
    const size_t copyBytes = kOffIds + size_t(nActive) * sizeof(int);
    CUDA_CHECK(cudaMemcpyAsync(dMetaBase, hm->guA, copyBytes, cudaMemcpyHostToDevice, stream));

    cublasHandle_t handle = getFastllmCublasHandle();
    cudaStream_t prevStream = nullptr;
    const bool savedStream = (cublasGetStream(handle, &prevStream) == CUBLAS_STATUS_SUCCESS);
    if (savedStream && prevStream != stream) cublasSetStream(handle, stream);

    constexpr int kMaxGrp = kGuChunk > kDnChunk ? kGuChunk : kDnChunk;
    cublasOperation_t opA[kMaxGrp], opB[kMaxGrp];
    int mArr[kMaxGrp], nArr[kMaxGrp], kArr[kMaxGrp], ldaArr[kMaxGrp], ldbArr[kMaxGrp], ldcArr[kMaxGrp], gSize[kMaxGrp];
    float alphaArr[kMaxGrp], betaArr[kMaxGrp];
    for (int i = 0; i < kMaxGrp; ++i) {
        opA[i] = CUBLAS_OP_T;
        opB[i] = CUBLAS_OP_N;
        alphaArr[i] = 1.0f;
        betaArr[i] = 0.0f;
        gSize[i] = 1;
    }

    // Phase 1b: Gate+Up chunked L2-resident sequential dequant + cuBLAS FP16 TC
    bool ok = true;
    const int nGuChunks = (nActive + kGuChunk - 1) / kGuChunk;
    for (int c = 0; c < nGuChunks && ok; ++c) {
        const int off = c * kGuChunk;
        const int cnt = std::min(kGuChunk, nActive - off);
        LaunchDequantChunk(gt, weights, 0, guScratch, dExpertIds + off, cnt, 2 * inter, hidden, stream);
        for (int i = 0; i < cnt; ++i) {
            mArr[i] = 2 * inter;
            nArr[i] = hm->counts[hm->expertIds[off + i]];
            kArr[i] = hidden;
            ldaArr[i] = hidden;
            ldbArr[i] = hidden;
            ldcArr[i] = 2 * inter;
        }
        if (cublasGemmGroupedBatchedEx(
                handle, opA, opB, mArr, nArr, kArr,
                alphaArr, dGuA + off, CUDA_R_16F, ldaArr,
                dGuB + off, CUDA_R_16F, ldbArr,
                betaArr, dGuC + off, CUDA_R_16F, ldcArr,
                cnt, gSize, CUBLAS_COMPUTE_32F) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        }
    }
    if (!ok) {
        if (savedStream && prevStream != stream) cublasSetStream(handle, prevStream);
        return false;
    }

    // Phase 2: SwiGLU activation (gateUpHalf in qBase -> actHalf in pBase + gatheredBytes)
    ActivateHalfSwiGLU<<<w.capacity, 256, 0, stream>>>(
        gateUpHalf, actHalf, w.groupRoutes, w.offsets + experts, inter);

    if (downWeightsReady) CUDA_CHECK(cudaStreamWaitEvent(stream, downWeightsReady, 0));

    // Phase 3: Down projection (chunk=16 L2-resident sequential dequant in qBase -> downHalf in pBase)
    const int nDnChunks = (nActive + kDnChunk - 1) / kDnChunk;
    for (int c = 0; c < nDnChunks && ok; ++c) {
        const int off = c * kDnChunk;
        const int cnt = std::min(kDnChunk, nActive - off);
        LaunchDequantChunk(dt, weights, 1, dnScratch, dExpertIds + off, cnt, hidden, inter, stream);
        for (int i = 0; i < cnt; ++i) {
            mArr[i] = hidden;
            nArr[i] = hm->counts[hm->expertIds[off + i]];
            kArr[i] = inter;
            ldaArr[i] = inter;
            ldbArr[i] = inter;
            ldcArr[i] = hidden;
        }
        if (cublasGemmGroupedBatchedEx(
                handle, opA, opB, mArr, nArr, kArr,
                alphaArr, dDnA + off, CUDA_R_16F, ldaArr,
                dDnB + off, CUDA_R_16F, ldbArr,
                betaArr, dDnC + off, CUDA_R_16F, ldcArr,
                cnt, gSize, CUBLAS_COMPUTE_32F) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        }
    }
    if (savedStream && prevStream != stream) cublasSetStream(handle, prevStream);
    if (!ok) return false;

    // Phase 4: Vectorized 128-bit reduction
    ReduceVec8<half><<<rows, 256, 0, stream>>>(downHalf, output, w.routeGroups, scores, rows, hidden, topk);
    return cudaGetLastError() == cudaSuccess;
}

#include "fastllm-gguf-moe-hmma.cuh"

static int CompactTileWidth(int type, const ggml_cuda_device_info::cuda_device_info &dev) {
    const auto ggmlType = static_cast<ggml_type>(type);
    const int y = get_mmq_y_host(dev.cc);
    if (dev.cc >= 800 && mmq_get_shmem(ggmlType, 128, y, dev.cc) <= dev.smpbo) return 128;
    if (mmq_get_shmem(ggmlType, 64, y, dev.cc) <= dev.smpbo) return 64;
    return 0;
}

template<class OutputT>
static void MatrixStreamK(int type, const uint8_t *const *weights, int part, Workspace &w, OutputT *products,
                          int experts, int routes, int columns, int width, int compactWidth, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const auto &dev = ggml_cuda_info().devices[device];
    const int cc = dev.cc;
    const int outputTile = get_mmq_y_host(cc);
    const int capTiles = w.capacity / kTile;
    auto dispatch = [&](auto typeTag) {
        constexpr ggml_type T = decltype(typeTag)::value;
        if (compactWidth) {
            const int maxWide = std::min(capTiles, routes / compactWidth + experts);
            auto &pool = GetFusedHmmaStreamPool(device);
            std::unique_lock<std::mutex> submission(pool.submissionMutex, std::defer_lock);
            if (!FastllmCudaGraphIsCapturing()) submission.lock();
            const bool overlap = submission.owns_lock() && pool.Ensure();
            if (overlap) {
                CUDA_CHECK(cudaEventRecord(pool.ev0, stream));
                if (compactWidth == 128) CUDA_CHECK(cudaStreamWaitEvent(pool.s1, pool.ev0, 0));
                CUDA_CHECK(cudaStreamWaitEvent(pool.s2, pool.ev0, 0));
            }
            if (compactWidth == 128) {
                LaunchMatrixStreamKCompact<T, 128, OutputT, 0>(weights, part, w, products, maxWide, columns, width, stream);
                LaunchMatrixStreamKCompact<T, 64, OutputT, 1>(weights, part, w, products, experts, columns, width, overlap ? pool.s1 : stream);
            } else {
                LaunchMatrixStreamKCompact<T, 64, OutputT, 0>(weights, part, w, products, maxWide, columns, width, stream);
            }
            LaunchMatrixStreamKCompact<T, 32, OutputT, 2>(weights, part, w, products, experts, columns, width, overlap ? pool.s2 : stream);
            if (overlap) {
                if (compactWidth == 128) {
                    CUDA_CHECK(cudaEventRecord(pool.ev1, pool.s1));
                    CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev1, 0));
                }
                CUDA_CHECK(cudaEventRecord(pool.ev2, pool.s2));
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool.ev2, 0));
            }
        } else if (w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows && mmq_get_shmem<T>(64, outputTile, cc) <= dev.smpbo) {
            LaunchMatrixStreamK<T, 64, OutputT>(weights, part, w, products, experts, columns, width, stream);
        } else if (w.inputRows >= 256 && mmq_get_shmem<T>(32, outputTile, cc) <= dev.smpbo) {
            LaunchMatrixStreamK<T, 32, OutputT>(weights, part, w, products, experts, columns, width, stream);
        } else {
            LaunchMatrixStreamK<T, kTile, OutputT>(weights, part, w, products, experts, columns, width, stream);
        }
    };
    if (type == GGML_TYPE_Q4_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else if (type == GGML_TYPE_Q5_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    else if (type == GGML_TYPE_Q6_K) dispatch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    else if (type == GGML_TYPE_IQ3_S) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
    else if (type == GGML_TYPE_IQ3_XXS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
    else if (type == GGML_TYPE_IQ4_XS) dispatch(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
}

// Quantize each token once, then gather its packed Q8 values for each expert.
// A warp copies one 128-value D4 block; padded expert rows are explicitly zero.
template<bool Ds4 = false>
__global__ void GatherQuantized(const block_q8_1 *input, block_q8_1_mmq *output,
                                const int *groupRoutes, const int *activeRows,
                                int columns, int capacity, int topk) {
    const int row = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (row >= *activeRows) return;
    const int route = groupRoutes[row], firstBlock = blockIdx.y*4;
    auto *destination = reinterpret_cast<uint32_t *>(output+size_t(blockIdx.y)*capacity+row);
    for (int word = threadIdx.x%32; word < sizeof(block_q8_1_mmq)/sizeof(uint32_t); word += 32) {
        const int block = firstBlock+(word < 4 ? word : (word-4)/8);
        uint32_t value = 0;
        if (route >= 0 && block < columns/32) {
            const auto &q = input[size_t(route/topk)*(columns/32)+block];
            if (word < 4) {
                if constexpr (Ds4) {
                    const float2 ds = __half22float2(q.ds);
                    const half2 clamped = make_half2(__float2half(fmaxf(-65504.0f, fminf(65504.0f, ds.x))),
                                                     __float2half(fmaxf(-65504.0f, fminf(65504.0f, ds.y))));
                    value = *reinterpret_cast<const uint32_t *>(&clamped);
                } else {
                    value = __float_as_uint(__low2float(q.ds));
                }
            } else {
                value = reinterpret_cast<const uint32_t *>(q.qs)[(word-4)%8];
            }
        }
        destination[word] = value;
    }
}
// Bit-exact vectorized GatherQuantized (1 block = 1 row, 8 warps, coalesced uint32 stores).
template<bool Ds4 = false>
__global__ void GatherQuantizedVec(const block_q8_1 * __restrict__ input, block_q8_1_mmq * __restrict__ output,
                                   const int * __restrict__ groupRoutes, const int * __restrict__ activeRows,
                                   int columns, int capacity, int topk, int rowOffset = 0) {
    const int row = rowOffset + blockIdx.x;
    if (row >= *activeRows) return;
    const int route = groupRoutes[row];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int numB128 = columns >> 7;
    const block_q8_1 *tokBase = (route >= 0) ? (input + size_t(route / topk) * (columns >> 5)) : nullptr;
    for (int b = warp; b < numB128; b += 8) {
        auto &dst = output[size_t(b) * capacity + row];
        uint32_t qv = 0;
        if (tokBase) {
            const int sb = lane >> 3;
            const auto &src = tokBase[b * 4 + sb];
            qv = __ldg(reinterpret_cast<const uint32_t *>(src.qs) + (lane & 7));
            if ((lane & 7) == 0) {
                if constexpr (Ds4) {
                    const float2 ds = __half22float2(__ldg(&src.ds));
                    dst.ds4[sb] = make_half2(__float2half(fmaxf(-65504.f, fminf(65504.f, ds.x))),
                                             __float2half(fmaxf(-65504.f, fminf(65504.f, ds.y))));
                } else {
                    dst.d4[sb] = __low2float(__ldg(&src.ds));
                }
            }
        } else if ((lane & 7) == 0) {
            if constexpr (Ds4) dst.ds4[lane >> 3] = make_half2(__float2half(0.f), __float2half(0.f));
            else dst.d4[lane >> 3] = 0.0f;
        }
        reinterpret_cast<uint32_t *>(dst.qs)[lane] = qv;
    }
}

// Bit-exact vectorized SwiGLU + Q8_1_MMQ quantize for half Gate+Up output (uint2 loads + uint32 packed stores).
template<bool Ds4 = false>
__global__ void ActivateAndQuantizeVecHalf(const half * __restrict__ products, block_q8_1_mmq * __restrict__ output,
                                           const int * __restrict__ groupRoutes, const int * __restrict__ activeRows,
                                           int inter, int capacity, int rowOffset = 0) {
    const int row = rowOffset + blockIdx.x;
    if (row >= *activeRows) return;
    const int route = groupRoutes[row];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sb   = lane >> 3;
    const int numB128 = inter >> 7;
    for (int b = warp; b < numB128; b += 4) {
        const int col = b * 128 + lane * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (route >= 0) {
            const uint2 gRaw = __ldg(reinterpret_cast<const uint2 *>(products + size_t(row) * 2 * inter + col));
            const uint2 uRaw = __ldg(reinterpret_cast<const uint2 *>(products + size_t(row) * 2 * inter + inter + col));
            const half *gH = reinterpret_cast<const half *>(&gRaw);
            const half *uH = reinterpret_cast<const half *>(&uRaw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float g = __half2float(gH[i]), u = __half2float(uH[i]);
                v[i] = __half2float(__float2half(g / (1.0f + expf(-g)) * u));
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int m = 4; m; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        }
        float sum = 0.0f;
        if constexpr (Ds4) {
            // Match the scalar warp tree over the 32 consecutive channels.
            float partial[4] = {v[0], v[1], v[2], v[3]};
            #pragma unroll
            for (int m = 4; m; m >>= 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    partial[i] += __shfl_xor_sync(0xffffffffu, partial[i], m);
            }
            sum = (partial[0] + partial[2]) + (partial[1] + partial[3]);
        }
        const float scale = amax / 127.0f;
        uint32_t pk;
        int8_t *pb = reinterpret_cast<int8_t *>(&pk);
        #pragma unroll
        for (int i = 0; i < 4; ++i) pb[i] = (amax == 0.0f) ? 0 : int8_t(roundf(v[i] / scale));
        auto &q = output[size_t(b) * capacity + row];
        reinterpret_cast<uint32_t *>(q.qs)[lane] = pk;
        if ((lane & 7) == 0) {
            if constexpr (Ds4) {
                const float sc = fmaxf(-65504.0f, fminf(65504.0f, scale));
                const float sm = fmaxf(-65504.0f, fminf(65504.0f, sum));
                q.ds4[sb] = make_half2(__float2half(sc), __float2half(sm));
            } else {
                q.d4[sb] = __half2float(__float2half_rn(scale));
            }
        }
    }
}

// IQ1_M retains its existing Q8 dot arithmetic until an MMQ tile loader is
// available. This is only the gate/up fallback; its down still uses MMQ.
template<class T>
__global__ void IQ1Gate(const block_q8_1 *input, T *gate,
                        const uint8_t *const *weights, const int *indices,
                        int experts, int hidden, int inter, int topk, int stride) {
    __shared__ uint64_t grid[2048];
    extern __shared__ uint32_t activation[];
    gguf_cache_q8::StageGrid<GGML_TYPE_IQ1_M>(grid);
    const int route = blockIdx.y;
    const auto *x = input + size_t(route/topk)*(hidden/32);
    for (int i = threadIdx.x; i < hidden/32*int(sizeof(block_q8_1))/4; i += blockDim.x)
        activation[i] = reinterpret_cast<const uint32_t *>(x)[i];
    __syncthreads();
    const int row = blockIdx.x*8+threadIdx.x/32;
    if (row >= inter) return;
    const int e = indices[route];
    float value = 0;
    if (e >= 0 && e < experts && weights[2*e] && weights[2*e+1]) {
        const auto *w = weights[2*e]+size_t(row)*stride;
        const auto *qx = reinterpret_cast<const block_q8_1 *>(activation);
        const float g = mmq_io<T>::to_float(mmq_io<T>::from_float(
            gguf_cache_q8::RowDot<GGML_TYPE_IQ1_M>(w, qx, hidden, grid)));
        const float u = mmq_io<T>::to_float(mmq_io<T>::from_float(
            gguf_cache_q8::RowDot<GGML_TYPE_IQ1_M>(w+size_t(inter)*stride, qx, hidden, grid)));
        value = g/(1.0f+expf(-g))*u;
    }
    if (threadIdx.x%32 == 0) gate[size_t(route)*inter+row] = mmq_io<T>::from_float(value);
}

template<ggml_type Type, int Tile = kTile, bool SelectRows = false, bool NativeV41 = false, bool StandardMmq = false>
static void LaunchMatrix(const uint8_t *const *weights, int part, Workspace &w,
                          int experts, int columns, int width, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    constexpr ggml_type SharedType = Type == GGML_TYPE_Q2_0 ? GGML_TYPE_Q8_0 :
        (!StandardMmq && (Type == GGML_TYPE_Q4_K || (NativeV41 && Type == GGML_TYPE_IQ1_S))) ? GGML_TYPE_Q2_K : Type;
    constexpr bool packedQ2 = !StandardMmq && SelectRows && !NativeV41 && Type == GGML_TYPE_Q2_K;
    const int shared = packedQ2 ? (Tile*MMQ_TILE_Y_K + hybrid_q2_mmq::kOutputTile*MMQ_MMA_TILE_X_K_Q2_K)*sizeof(int)
        : mmq_get_shmem<SharedType>(Tile, get_mmq_y_host(cc), cc);
    static std::once_flag initialized[GGML_CUDA_MAX_DEVICES];
    std::call_once(initialized[device], [shared]() {
        CUDA_CHECK(cudaFuncSetAttribute(Matmul<Type, Tile, SelectRows, NativeV41, StandardMmq>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
    const int outputTile = packedQ2 ? hybrid_q2_mmq::kOutputTile : get_mmq_y_host(cc);
    Matmul<Type, Tile, SelectRows, NativeV41, StandardMmq><<<dim3((width+outputTile-1)/outputTile, w.activeRows/kTile),
        dim3(32, packedQ2 ? hybrid_q2_mmq::kWarps : MMQ_NWARPS), shared, stream>>>(weights, part, w.quantized, w.products,
            w.counts, w.offsets, w.tileExperts, experts, columns, width, w.capacity,
            int(ggml_row_size(Type, columns)));
}
static void Matrix(int type, const uint8_t *const *weights, int part, Workspace &w,
                    int experts, int columns, int width, cudaStream_t stream, bool hybridStream = false, bool standardMmq = false) {
    // Short expert batches waste half of a 64-row tile on Turing. Use a
    // narrower tile based on the routed batch, independent of model dimensions.
    const bool compactTuring = w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows &&
        int64_t(w.activeRows) <= int64_t(experts) * 48 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == CC_TURING;
    if (hybridStream && w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc == CC_TURING) {
#define HYBRID_MATRIX(T) case GGML_TYPE_##T: \
        LaunchMatrix<GGML_TYPE_##T, 16, true>(weights, part, w, experts, columns, width, stream); \
        LaunchMatrix<GGML_TYPE_##T, 32, true>(weights, part, w, experts, columns, width, stream); \
        LaunchMatrix<GGML_TYPE_##T, 64, true>(weights, part, w, experts, columns, width, stream); return;
        switch (type) {
            HYBRID_MATRIX(Q2_K) HYBRID_MATRIX(Q3_K) HYBRID_MATRIX(Q4_K)
            default: break;
        }
#undef HYBRID_MATRIX
    }
    if (standardMmq && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)) {
        switch (type) {
#define STD_GROUPED_CASE(T) case GGML_TYPE_##T: \
            if (w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows) \
                LaunchMatrix<GGML_TYPE_##T, 64, false, false, true>(weights, part, w, experts, columns, width, stream); \
            else if (w.inputRows >= 256) \
                LaunchMatrix<GGML_TYPE_##T, 32, false, false, true>(weights, part, w, experts, columns, width, stream); \
            else \
                LaunchMatrix<GGML_TYPE_##T, kTile, false, false, true>(weights, part, w, experts, columns, width, stream); \
            return;
            STD_GROUPED_CASE(Q4_K) STD_GROUPED_CASE(Q5_K) STD_GROUPED_CASE(Q6_K)
#undef STD_GROUPED_CASE
            default: break;
        }
    }
    switch (type) {
#define GROUPED_CASE(T) case GGML_TYPE_##T: \
        if (compactTuring) LaunchMatrix<GGML_TYPE_##T, 32>(weights, part, w, experts, columns, width, stream); \
        else if (w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows) LaunchMatrix<GGML_TYPE_##T, 64>(weights, part, w, experts, columns, width, stream); \
        else LaunchMatrix<GGML_TYPE_##T>(weights, part, w, experts, columns, width, stream); break;
        GROUPED_CASE(Q2_0) GROUPED_CASE(IQ2_XXS) GROUPED_CASE(IQ2_XS) GROUPED_CASE(IQ2_S)
        GROUPED_CASE(IQ3_XXS) GROUPED_CASE(IQ3_S) GROUPED_CASE(IQ4_NL) GROUPED_CASE(IQ4_XS)
        GROUPED_CASE(Q8_0) GROUPED_CASE(Q2_K) GROUPED_CASE(Q3_K) GROUPED_CASE(Q4_K)
        GROUPED_CASE(Q5_0) GROUPED_CASE(MXFP4) GROUPED_CASE(Q5_K) GROUPED_CASE(Q6_K)
#undef GROUPED_CASE
    }
}
static void PrepareRoutes(const uint8_t *const *weights, const int *indices,
                          Workspace &w, int routes, int experts, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(w.counts, 0, experts*sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(w.cursors, 0, experts*sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(w.groupRoutes, 0xff, w.capacity*sizeof(int), stream));
    Count<<<(routes+255)/256, 256, 0, stream>>>(indices, weights, w.counts, routes, experts);
    int threads = 32;
    while (threads < experts) threads *= 2;
    Prefix<<<1, threads, 0, stream>>>(w.counts, w.offsets, w.tileExperts, experts);
    Scatter<<<(routes+255)/256, 256, 0, stream>>>(indices, weights, w.offsets, w.cursors,
        w.groupRoutes, w.routeGroups, routes, experts);
}
#include "fastllm-gguf-moe-v41.cuh"
#include "fastllm-gguf-moe-glm5.cuh"
template<class T>
static void MatrixSoa(int type, const uint8_t *const *weights, int part, Workspace &w, T *out,
                      int experts, int columns, int width, cudaStream_t stream) {
    auto launch = [&](auto t) {
        constexpr ggml_type ty = decltype(t)::value;
        LaunchMatrixStreamK<ty, 64, T, true>(weights, part, w, out, experts, columns, width, stream);
    };
    switch (type) {
        case GGML_TYPE_IQ3_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        case GGML_TYPE_IQ3_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ2_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        default: GGML_ABORT("Unsupported SM75 packed expert type");
    }
}

template<class T>
static bool Run(const T *input, T *gate, T *output, const uint8_t *const *weights,
                 const int *indices, const float *scores, void *workspace, size_t workspaceBytes,
                 int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
                 bool deepSeekV41, float swigluLimit, cudaEvent_t downWeightsReady, bool soa = false) {
    const auto stream = cudaStreamPerThread;
#ifdef FASTLLM_HAS_GGUF_W8A8_SM120
    if constexpr (std::is_same<T, half>::value) {
        if (!deepSeekV41 && swigluLimit <= 0.0f && fastllm_gguf_mmq::GgufW8A8Enabled() &&
            fastllm_gguf_mmq::RunPrefillW8A8Sm120(input, output, weights, indices, scores,
                workspace, workspaceBytes, gt, dt, rows, hidden, inter, experts, topk,
                downWeightsReady, stream)) {
            return true;
        }
    }
#endif
    Workspace w(workspace, rows, hidden, inter, experts, topk);
    const int routes = rows*topk;
    PrepareRoutes(weights, indices, w, routes, experts, stream);
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if (deepSeekV41) {
            RunV41(input, gate, output, weights, indices, scores, w,
                rows, hidden, inter, experts, topk, swigluLimit, downWeightsReady);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if constexpr (std::is_same<T, half>::value) {
        if (!soa && !deepSeekV41 && RunPrefillFusedHmma(input, output, weights, scores, w,
                gt, dt, rows, hidden, inter, experts, topk, swigluLimit, downWeightsReady, stream)) {
            return true;
        }
        if (!soa && !deepSeekV41 && RunPrefillCublasHalf(input, output, weights, scores, w,
                gt, dt, rows, hidden, inter, experts, topk, downWeightsReady, stream)) {
            return true;
        }
    }
    // Gate input uses the same Q8 quantizer as Dense MMVQ. Matrix is the
    // first consumer of products, so this scratch reuse adds no allocation.
    auto *q = reinterpret_cast<block_q8_1 *>(w.products);
    quantize_mmvq_q8_1<<<dim3((hidden+255)/256, rows), 256, 0, stream>>>(input, q, hidden);
    if (gt == GGML_TYPE_IQ1_M) {
        IQ1Gate<<<dim3((inter+7)/8, routes), 256, hidden/32*sizeof(block_q8_1), stream>>>(
            q, gate, weights, indices, experts, hidden, inter, topk,
            int(ggml_row_size(GGML_TYPE_IQ1_M, hidden)));
        for (int row0 = 0; row0 < w.capacity; row0 += 32768) {
            const int chunk = std::min(32768, w.capacity - row0);
            if (NeedsDs4(dt))
                Quantize<RouteInput<T>, true><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                    RouteInput<T>{gate}, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
            else
                Quantize<RouteInput<T>, false><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                    RouteInput<T>{gate}, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
        }
    }
    const bool gtStreamK = StreamKType(gt);
    const bool dtStreamK = StreamKType(dt);
    const bool canCompact = !soa && w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows &&
        experts < 65536 && w.capacity / kTile < 65536;
    const auto &dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    int compactDown = canCompact && dtStreamK ? CompactTileWidth(dt, dev) : 0;
    // Both projections share tileExperts. Only replace ordinary IDs when every
    // remaining consumer can use the same packed list.
    const int compactGate = compactDown && gtStreamK ?
        std::min(compactDown, CompactTileWidth(gt, dev)) : 0;
    if (compactGate) compactDown = compactGate;
    if (compactGate) {
        BuildStreamKTiles<<<1, 256, 0, stream>>>(
            w.counts, w.tileExperts, w.cursors, w.tileMeta, experts, w.capacity / kTile, compactGate);
    }
    if (gt != GGML_TYPE_IQ1_M) {
        if ((hidden & 255) == 0) {
            for (int row0 = 0; row0 < w.capacity; row0 += 32768) {
                const int chunk = std::min(32768, w.capacity - row0);
                if (NeedsDs4(gt))
                    GatherQuantizedVec<true> <<<chunk, 256, 0, stream>>>(
                        q, w.quantized, w.groupRoutes, w.offsets+experts, hidden, w.capacity, topk, row0);
                else
                    GatherQuantizedVec<false><<<chunk, 256, 0, stream>>>(
                        q, w.quantized, w.groupRoutes, w.offsets+experts, hidden, w.capacity, topk, row0);
            }
        } else if (NeedsDs4(gt)) {
            GatherQuantized<true><<<dim3((w.capacity+7)/8, ((hidden+255)/256)*2), 256, 0, stream>>>(
                q, w.quantized, w.groupRoutes, w.offsets+experts, hidden, w.capacity, topk);
        } else {
            GatherQuantized<false><<<dim3((w.capacity+7)/8, ((hidden+255)/256)*2), 256, 0, stream>>>(
                q, w.quantized, w.groupRoutes, w.offsets+experts, hidden, w.capacity, topk);
        }
        if (gtStreamK) {
            T *tProducts = reinterpret_cast<T *>(w.products);
            if (soa) MatrixSoa(gt, weights, 0, w, tProducts, experts, hidden, 2*inter, stream);
            else MatrixStreamK<T>(gt, weights, 0, w, tProducts, experts, routes, hidden, 2*inter, compactGate, stream);
            for (int row0 = 0; row0 < w.capacity; row0 += 32768) {
                const int chunk = std::min(32768, w.capacity - row0);
                if constexpr (std::is_same<T, half>::value) {
                    if ((inter & 255) == 0 && (reinterpret_cast<uintptr_t>(tProducts) & 7) == 0) {
                        if (NeedsDs4(dt))
                            ActivateAndQuantizeVecHalf<true> <<<chunk, 128, 0, stream>>>(
                                tProducts, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
                        else
                            ActivateAndQuantizeVecHalf<false><<<chunk, 128, 0, stream>>>(
                                tProducts, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
                        continue;
                    }
                }
                if (NeedsDs4(dt))
                    ActivateAndQuantize<T, true, T><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                        tProducts, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
                else
                    ActivateAndQuantize<T, false, T><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                        tProducts, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
            }
        } else {
            if (soa) MatrixSoa(gt, weights, 0, w, w.products, experts, hidden, 2*inter, stream);
            else Matrix(gt, weights, 0, w, experts, hidden, 2*inter, stream, false, true);
            for (int row0 = 0; row0 < w.capacity; row0 += 32768) {
                const int chunk = std::min(32768, w.capacity - row0);
                if (NeedsDs4(dt))
                    ActivateAndQuantize<T, true, float><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                        w.products, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
                else
                    ActivateAndQuantize<T, false, float><<<dim3((inter+255)/256, chunk), 256, 0, stream>>>(
                        w.products, w.quantized, w.groupRoutes, w.offsets+experts, inter, w.capacity, row0);
            }
        }
    }
    if (downWeightsReady) CUDA_CHECK(cudaStreamWaitEvent(stream, downWeightsReady, 0));
    if (dtStreamK) {
        if (compactDown && !compactGate) {
            BuildStreamKTiles<<<1, 256, 0, stream>>>(
                w.counts, w.tileExperts, w.cursors, w.tileMeta, experts, w.capacity / kTile, compactDown);
        }
        T *tProducts = reinterpret_cast<T *>(w.products);
        if (soa) MatrixSoa(dt, weights, 1, w, tProducts, experts, inter, hidden, stream);
        else MatrixStreamK<T>(dt, weights, 1, w, tProducts, experts, routes, inter, hidden, compactDown, stream);
        if constexpr (sizeof(T) == 2) {
            if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(output) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(tProducts) & 15) == 0) {
                ReduceVec8<T><<<rows, 256, 0, stream>>>(tProducts, output,
                    w.routeGroups, scores, rows, hidden, topk);
            } else {
                Reduce<T, T><<<(rows*hidden+255)/256, 256, 0, stream>>>(tProducts, output,
                    w.routeGroups, scores, rows, hidden, topk);
            }
        } else {
            Reduce<T, T><<<(rows*hidden+255)/256, 256, 0, stream>>>(tProducts, output,
                w.routeGroups, scores, rows, hidden, topk);
        }
    } else {
        if (soa) MatrixSoa(dt, weights, 1, w, w.products, experts, inter, hidden, stream);
        else Matrix(dt, weights, 1, w, experts, inter, hidden, stream, false, true);
        Reduce<T, float><<<(rows*hidden+255)/256, 256, 0, stream>>>(w.products, output,
            w.routeGroups, scores, rows, hidden, topk);
    }
    return cudaGetLastError() == cudaSuccess;
}

#include "fastllm-gguf-moe-v41-native.cuh"

// A bounded compute workspace is shared by all streamed groups. Only the
// per-route products survive between groups, so final reduction keeps the
// original top-k order and activation rounding without atomic accumulation.
struct StreamedWorkspace {
    block_q8_1 *input;
    block_q8_1_mmq *quantized;
    float *products, *routes;
    uint8_t *valid = nullptr;
    size_t bytes;
    StreamedWorkspace(void *base, int rows, int hidden, int inter, int topk, int capacity, bool nativeV41 = false, bool compactScratch = false) {
        size_t used = 0;
        auto take = [&](size_t n) -> void * {
            void *p = base ? static_cast<char *>(base) + used : nullptr;
            used += Align(n); return p;
        };
        // GLM uses Q8_K with FP32 scale and 16-value sums; it is slightly
        // larger than eight ordinary Q8_1 blocks. Reuse the same allocation.
        input = static_cast<block_q8_1 *>(take(std::max(
            size_t(rows) * (hidden / 32) * sizeof(block_q8_1),
            size_t(rows) * (hidden / 256) * sizeof(block_q8_K))));
        quantized = static_cast<block_q8_1_mmq *>(take(size_t(capacity) *
            (((std::max(hidden, inter) + 255) / 256) * 2) * sizeof(block_q8_1_mmq)));
        products = static_cast<float *>(take(size_t(capacity) * std::max(2 * inter, hidden) * sizeof(float)));
        // Native V4.1 rounds every down projection to BF16 before reduction.
        routes = static_cast<float *>(take(size_t(rows) * topk * hidden *
            (nativeV41 ? sizeof(__nv_bfloat16) : sizeof(float))));
        if (compactScratch) valid = static_cast<uint8_t *>(take(size_t(rows) * topk));
        bytes = used;
    }
};

// Preserve the projection and activation rounding, then quantize the value
// still in registers. Padding participates as zero in the same 32-value max.
__global__ void DiskIQ1MStreamedGate(const block_q8_1 *input, float *products,
        const uint8_t *const *weights, const int *routes, const int *tiles,
        int hidden, int inter, int topk) {
    const int row = blockIdx.y, route = routes[row];
    if (route < 0) return;
    __shared__ uint64_t grid[gguf_cache_q8::Format<GGML_TYPE_IQ1_M>::gridSize];
    extern __shared__ uint32_t activation[];
    gguf_cache_q8::StageGrid<GGML_TYPE_IQ1_M>(grid);
    const auto *source = input + size_t(route / topk) * (hidden / 32);
    for (int i = threadIdx.x; i < hidden / 32 * int(sizeof(block_q8_1)) / 4; i += blockDim.x)
        activation[i] = reinterpret_cast<const uint32_t *>(source)[i];
    __syncthreads();
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    if (col >= inter) return;
    const int expert = tiles[row / 16];
    const auto *record = weights[2 * expert];
    const size_t rowBytes = size_t(hidden / QK_K) * sizeof(block_iq1_m);
    const auto *x = reinterpret_cast<const block_q8_1 *>(activation);
    const float g = gguf_cache_q8::RowDot<GGML_TYPE_IQ1_M>(record + size_t(col) * rowBytes, x, hidden, grid);
    const float u = gguf_cache_q8::RowDot<GGML_TYPE_IQ1_M>(record + size_t(col + inter) * rowBytes, x, hidden, grid);
    if (threadIdx.x % 32 == 0) {
        products[size_t(row) * 2 * inter + col] = g;
        products[size_t(row) * 2 * inter + inter + col] = u;
    }
}

template<bool Ds4 = false, class T>
__global__ void ActivateQuantizeStreamed(const float *products,
        block_q8_1_mmq *output, T *gate, const int *routes,
        int inter, int capacity) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ((inter + 255) / 256) * 256) return;
    const int route = routes[row];
    T value = mmq_io<T>::from_float(0);
    if (route >= 0 && col < inter) {
        const float g = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row) * 2 * inter + col]));
        const float u = mmq_io<T>::to_float(mmq_io<T>::from_float(products[size_t(row) * 2 * inter + inter + col]));
        value = mmq_io<T>::from_float(g / (1 + expf(-g)) * u);
        if (gate) gate[size_t(route) * inter + col] = value;
    }
    const float x = mmq_io<T>::to_float(value);
    float maximum = fabsf(x), sum = x;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, m));
        if constexpr (Ds4) sum += __shfl_xor_sync(0xffffffff, sum, m);
    }
    const float scale = maximum / 127.0f;
    auto &q = output[size_t(col / 128) * capacity + row];
    q.qs[col % 128] = maximum == 0 ? 0 : int8_t(roundf(x / scale));
    if (col % 32 == 0) {
        const int block = (col % 128) / 32;
        if constexpr (Ds4)
            q.ds4[block] = __floats2half2_rn(fminf(65504.f, scale), fminf(65504.f, fmaxf(-65504.f, sum)));
        else q.d4[block] = __half2float(__float2half_rn(scale));
    }
}

template<class T, bool Compact = false>
__global__ void ScatterStreamed(const float *products, float *output,
        const int *routes, int rows, int hidden, uint8_t *valid = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    const int route = routes[i / hidden];
    if (route >= 0) {
        output[size_t(route) * hidden + i % hidden] =
            mmq_io<T>::to_float(mmq_io<T>::from_float(products[i]));
        // Each top-k slot has exactly one producer; the final reduction follows
        // all groups on this stream, including slices of heavily routed experts.
        if constexpr (Compact) {
            if (i % hidden == 0) valid[route] = 1;
        }
    }
}

template<class T, bool Compact>
__global__ void ReduceStreamed(const float *products, T *output,
        const float *scores, int rows, int hidden, int topk, const uint8_t *valid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    float sum = 0;
    for (int k = 0; k < topk; ++k) {
        const int route = (i / hidden) * topk + k;
        const float value = !Compact || valid[route] ? products[size_t(route) * hidden + i % hidden] : 0.f;
        sum += value * scores[route];
    }
    output[i] = mmq_io<T>::from_float(sum);
}

#include "fastllm-gguf-moe-glm5-stream.cuh"
#include "fastllm-gguf-moe-v41-stream.cuh"

template<class T>
static bool RunStreamed(StreamedMoePhase phase, const T *input, T *gate, T *output,
        void *workspace, int capacity, int rows, int hidden, int inter, int topk,
        int gt, int dt, const StreamedMoeBatch &batch, const float *scores,
        bool glm5, float swigluLimit, const int32_t *indices, bool nativeV41) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if (nativeV41) return RunNativeV41Streamed(phase, input, output, workspace,
            capacity, rows, hidden, inter, topk, gt, dt, batch, scores, indices, swigluLimit);
        if (glm5) return RunGlm5Streamed(phase, input, gate, output, workspace,
            capacity, rows, hidden, inter, topk, gt, dt, batch, scores, indices, swigluLimit);
    }
    const auto stream = cudaStreamPerThread;
    StreamedWorkspace s(workspace, rows, hidden, inter, topk, capacity, false, batch.compactScratch);
    if (batch.compactScratch) gate = nullptr; // Activated values are consumed directly by quantization.
    if (phase == StreamedMoePhase::Prepare) {
        if (s.valid) CUDA_CHECK(cudaMemsetAsync(s.valid, 0, size_t(rows) * topk, stream));
        else CUDA_CHECK(cudaMemsetAsync(s.routes, 0, size_t(rows) * topk * hidden * sizeof(float), stream));
        if (gate) CUDA_CHECK(cudaMemsetAsync(gate, 0, size_t(rows) * topk * inter * sizeof(T), stream));
        quantize_mmvq_q8_1<<<dim3((hidden + 255) / 256, rows), 256, 0, stream>>>(input, s.input, hidden);
    } else if (phase == StreamedMoePhase::Finish) {
        if (batch.compactScratch)
            ReduceStreamed<T, true><<<(rows * hidden + 255) / 256, 256, 0, stream>>>(s.routes, output, scores, rows, hidden, topk, s.valid);
        else
            ReduceStreamed<T, false><<<(rows * hidden + 255) / 256, 256, 0, stream>>>(s.routes, output, scores, rows, hidden, topk, nullptr);
    } else {
        Workspace w(nullptr, rows, hidden, inter, batch.experts, topk);
        w.capacity = capacity; w.activeRows = batch.rows;
        w.counts = const_cast<int *>(batch.counts); w.offsets = const_cast<int *>(batch.offsets);
        w.tileExperts = const_cast<int *>(batch.tileExperts); w.groupRoutes = const_cast<int *>(batch.routes);
        w.quantized = s.quantized; w.products = s.products;
        const auto &device = ggml_cuda_info().devices[ggml_cuda_get_device()];
        const bool dp4a = !int8_mma_available(device.cc);
        auto project = [&](int type, int part, int columns, int width) {
            if (dp4a)
                MatrixStreamK(type, batch.weights, part, w, w.products, batch.experts,
                              w.activeRows, columns, width, 0, stream);
            else Matrix(type, batch.weights, part, w, batch.experts, columns, width, stream);
        };
        if (batch.diskIQ1M && gt == GGML_TYPE_IQ1_M) {
            DiskIQ1MStreamedGate<<<dim3((inter + 7) / 8, batch.rows), 256,
                size_t(hidden / 32) * sizeof(block_q8_1), stream>>>(s.input, s.products,
                    batch.weights, batch.routes, batch.tileExperts, hidden, inter, topk);
        } else {
            const dim3 grid((batch.rows + 7) / 8, ((hidden + 255) / 256) * 2);
            if (dp4a && NeedsDs4(gt))
                GatherQuantized<true><<<grid, 256, 0, stream>>>(s.input, s.quantized, batch.routes, batch.offsets + batch.experts, hidden, capacity, topk);
            else
                GatherQuantized<false><<<grid, 256, 0, stream>>>(s.input, s.quantized, batch.routes, batch.offsets + batch.experts, hidden, capacity, topk);
            project(gt, 0, hidden, 2 * inter);
        }
        const dim3 activationGrid((inter + 255) / 256, batch.rows);
        if (dp4a && NeedsDs4(dt))
            ActivateQuantizeStreamed<true><<<activationGrid, 256, 0, stream>>>(s.products, s.quantized, gate, batch.routes, inter, capacity);
        else
            ActivateQuantizeStreamed<false><<<activationGrid, 256, 0, stream>>>(s.products, s.quantized, gate, batch.routes, inter, capacity);
        project(dt, 1, inter, hidden);
        if (batch.compactScratch)
            ScatterStreamed<T, true><<<(batch.rows * hidden + 255) / 256, 256, 0, stream>>>(
                s.products, s.routes, batch.routes, batch.rows, hidden, s.valid);
        else
            ScatterStreamed<T><<<(batch.rows * hidden + 255) / 256, 256, 0, stream>>>(
                s.products, s.routes, batch.routes, batch.rows, hidden);
    }
    return cudaGetLastError() == cudaSuccess;
}
} // namespace grouped_moe
