#pragma once
// MMA fragment mapping adapted from mmq.cuh (GGML / Iwan Kawrakow, MIT).
// V4.1 Q8_K must keep its FP32 signed scale. The ordinary MMQ half scale/sum
// metadata can amplify cancellation enough to cross the model's FP8 boundary.
// Reuse MMQ's tiled loop, MMA fragments and write-back with FP32 weight scales
// and integer activation sums computed by MMA instead of rounded half sums.
namespace v41_mmq {
template<int Y, int Warps, bool Check, ggml_type Type>
__device__ void Load(const char *x, int *tile, const int &block,
                    const int &imax, const int &stride) {
#ifdef INT8_MMA_AVAILABLE
    constexpr int Pitch = MMQ_MMA_TILE_X_K_Q2_K;
    auto *scales = reinterpret_cast<float2 *>(tile+64);
    for (int row0 = 0; row0 < Y; row0 += Warps) {
        const int row = row0+threadIdx.y, sourceRow = Check ? min(row, imax) : row;
        using Block = typename std::conditional<Type == GGML_TYPE_Q2_K, block_q2_K, block_q4_K>::type;
        const auto &w = reinterpret_cast<const Block *>(x+sourceRow*stride)[block];
        for (int word = threadIdx.x; word < 64; word += 32) {
            unsigned values = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = word*4+j;
                unsigned q;
                if constexpr (Type == GGML_TYPE_Q2_K)
                    q = (w.qs[(c/128)*32+c%32] >> (2*((c%128)/32))) & 3;
                else q = (w.qs[(c/64)*32+c%32] >> (4*((c%64)/32))) & 15;
                values |= q << (8*j);
            }
            tile[row*Pitch+word] = values;
        }
        if (threadIdx.x < 16) {
            const int group = threadIdx.x;
            unsigned s, m;
            if constexpr (Type == GGML_TYPE_Q2_K) {
                s = w.scales[group]&15; m = w.scales[group]>>4;
            } else {
                const int g = group/2;
                s = g < 4 ? w.scales[g]&63 : (w.scales[g+4]&15) | ((w.scales[g-4]>>6)<<4);
                m = g < 4 ? w.scales[g+4]&63 : (w.scales[g+4]>>4) | ((w.scales[g]>>6)<<4);
            }
            const float2 dm = __half22float2(w.dm);
            scales[row*(Pitch/2)+group] = make_float2(dm.x*s, dm.y*m);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// IQ1_S needs eight (scale, delta) pairs per row rather than Q2_K's
// sixteen. Preserve the MMA bank padding and reuse the space for the grid.
constexpr int kIQ1Pitch = MMQ_MMA_TILE_X_K_Q2_K - 2*QI1_S;
static_assert(kIQ1Pitch >= 2*WARP_SIZE + 2*QI1_S && kIQ1Pitch%8 == 4);

template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void LoadIQ1S(
    const char * __restrict__ x, int * __restrict__ x_tile, const int & kbx0, const int & i_max, const int & stride) {

    const uint32_t *grid_table = iq1s_grid_gpu;
    if constexpr (mmq_y*(MMQ_MMA_TILE_X_K_Q2_K - kIQ1Pitch) >= NGRID_IQ1S) {
        auto *table = reinterpret_cast<uint32_t *>(x_tile + mmq_y*kIQ1Pitch);
        // Native V4.1 Matmul owns the complete K range, starting at zero.
        if (kbx0 == 0) {
#pragma unroll
            for (int i = threadIdx.y*WARP_SIZE+threadIdx.x; i < NGRID_IQ1S; i += nwarps*WARP_SIZE)
                table[i] = iq1s_grid_gpu[i];
            __syncthreads();
        }
        grid_table = table;
    }

    // Issue independent block reads before the dependent IQ1 grid lookups.
    // Only clamp the source: each lane must still own its padded destination.
    constexpr int step = nwarps*WARP_SIZE/QI1_S;
    static_assert(mmq_y%step == 0);
    constexpr int groups = mmq_y/step;
    const int lane = threadIdx.x%QI1_S;
    const int first = threadIdx.y*(WARP_SIZE/QI1_S)+threadIdx.x/QI1_S;
    uint32_t packed[groups];
    int high[groups];
    float base[groups];
#pragma unroll
    for (int n = 0; n < groups; ++n) {
        const int i = first+n*step;
        const auto &w = reinterpret_cast<const block_iq1_s *>(x+(need_check ? min(i, i_max) : i)*stride)[kbx0];
        packed[n] = get_int_b2(w.qs, lane);
        high[n] = w.qh[lane];
        base[n] = __half2float(w.d);
    }
#pragma unroll
    for (int n = 0; n < groups; ++n) {
        const int i = first+n*step;
        const int qh = high[n];
        int *out = x_tile+i*kIQ1Pitch;
#pragma unroll
        for (int l = 0; l < QR1_S/2; ++l) {
            const int grid = grid_table[((packed[n] >> (8*l)) & 255) | (((qh >> (3*l)) & 7) << 8)];
            out[8*lane+2*l] = grid & 0x0f0f0f0f;
            out[8*lane+2*l+1] = (grid>>4) & 0x0f0f0f0f;
        }
        const float scale = base[n]*(((qh>>11)&14)+1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000)*(2.0f*IQ1S_DELTA/0x8000);
        reinterpret_cast<float2 *>(out+2*WARP_SIZE)[lane] = make_float2(scale, delta);
    }
}

template <int mmq_x, int mmq_y, int nwarps, bool Block32 = false>
static __device__ __forceinline__ void DotV41(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int & k00) {
#ifdef INT8_MMA_AVAILABLE

    typedef mma_int_A_I16K4 mma_A;
    typedef mma_int_A_I16K8 mma_A_K8;
    typedef mma_int_B_J8K4  mma_B;
    typedef mma_int_C_I16J8 mma_C;

    constexpr int granularity = mmq_get_granularity_device(mmq_x);
    constexpr int rows_per_warp = 2 * granularity;
    constexpr int ntx = rows_per_warp/mma_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (mma_B::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float2 * x_dm = reinterpret_cast<const float2 *>(x_qs + WARP_SIZE*2);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = reinterpret_cast<const float *>(y);

    const int i0 = (threadIdx.y / ntx) * (ntx*mma_A::I);

    mma_A   A[ntx][8];
    float  dA[ntx][mma_C::ne/2][8];
    float  mA[ntx][mma_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < WARP_SIZE; k01 += QI8_1) {
            const int k0 = k00 + k01;

            ((mma_A_K8 *) A[n])[k01/QI8_1].load(x_qs + (i0 + n*mma_A::I)*MMQ_MMA_TILE_X_K_Q2_K + k0, MMQ_MMA_TILE_X_K_Q2_K);
        }
    }

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int l = 0; l < mma_C::ne/2; ++l) {
            const int i = i0 + n*mma_C::I + mma_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < WARP_SIZE; k01 += QI8_1/2) {
                const int k0 = k00 + k01;

                const float2 dm = x_dm[i*(MMQ_MMA_TILE_X_K_Q2_K/2) + k0/(QI8_1/2)];

                dA[n][l][k01/(QI8_1/2)] = dm.x;
                mA[n][l][k01/(QI8_1/2)] = dm.y;
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < mmq_x; j0 += ntx*mma_C::J) {
        float dB[mma_C::ne/2];

#pragma unroll
        for (int l = 0; l < mma_C::ne/2; ++l) {
            const int j = j0 + mma_C::get_j(l);

            dB[l] = y_df[j*MMQ_TILE_Y_K];
        }

#pragma unroll
        for (int k01 = 0; k01 < WARP_SIZE; k01 += QI8_1) {
            // Native CUDA Q8_1 has an independent FP16-rounded scale per
            // 32 values. NUMA Q8_K retains one FP32 scale for the whole block.
            if constexpr (Block32) {
#pragma unroll
                for (int l = 0; l < mma_C::ne/2; ++l) {
                    const int j = j0 + mma_C::get_j(l);
                    dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                }
            }
            mma_B B[2];

            B[0].load(y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),        MMQ_TILE_Y_K);
            B[1].load(y_qs + j0*MMQ_TILE_Y_K + (k01 + mma_B::K), MMQ_TILE_Y_K);

            mma_C Cm[2];
            mma_A A1;
            A1.x[0] = 0x01010101;
            A1.x[1] = 0x01010101;
            Cm[0].mma_K4(A1, B[0]);
            Cm[1].mma_K4(A1, B[1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mma_C Cd[2];

                Cd[0].mma_K4(A[n][k01/4 + 0], B[0]);
                Cd[1].mma_K4(A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < mma_C::ne; ++l) {
                    float tmp = Cd[0].x[l]*dA[n][l/2][k01/4 + 0] + Cd[1].x[l]*dA[n][l/2][k01/4 + 1];
                    tmp -= Cm[0].x[l]*mA[n][l/2][k01/4 + 0] + Cm[1].x[l]*mA[n][l/2][k01/4 + 1];
                    sum[(j0/mma_C::J + n)*mma_C::ne + l] += tmp*dB[l%2];
                }
            }
        }

    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(sum);
    NO_DEVICE_CODE;
#endif // INT8_MMA_AVAILABLE
}

// IQ1_S uses one weight scale and delta per 32 elements. Accumulate
// both K16 halves in integer MMA before applying the scale once. mma_K8
// falls back to K16 instructions on Turing. Keep the original FP32 order
// and the FP16-rounded activation sum; do not fold delta into the weights.
template<int X>
static __device__ __forceinline__ void DotIQ1S(
        const int *__restrict__ x, const int *__restrict__ y, float *__restrict__ sum, const int &k00) {
#ifdef INT8_MMA_AVAILABLE
    using A = mma_int_A_I16K8;
    using B = mma_int_B_J8K8;
    using C = mma_int_C_I16J8;
    constexpr int pitch = kIQ1Pitch;
    constexpr int groups = 2*mmq_get_granularity_device(X)/C::I;
    const int base = (threadIdx.y/groups)*groups*C::I;
    y += (threadIdx.y%groups)*C::J*MMQ_TILE_Y_K;
    const auto *scales = reinterpret_cast<const float2 *>(x+2*WARP_SIZE);
#pragma unroll
    for (int k = 0; k < WARP_SIZE; k += QI8_1) {
        A a[groups];
        float2 dm[groups][2];
#pragma unroll
        for (int n = 0; n < groups; ++n) {
            const int i = base + n*C::I;
            a[n].load(x+i*pitch+k00+k, pitch);
#pragma unroll
            for (int l = 0; l < 2; ++l)
                dm[n][l] = scales[(i+C::get_i(2*l))*(pitch/2)+(k00+k)/QI8_1];
        }
#pragma unroll
        for (int j = 0; j < X; j += groups*C::J) {
            B b;
            b.load(y+j*MMQ_TILE_Y_K+4+k, MMQ_TILE_Y_K);
            float2 ds[2];
#pragma unroll
            for (int l = 0; l < 2; ++l)
                ds[l] = __half22float2(reinterpret_cast<const half2 *>(y)[(j+C::get_j(l))*MMQ_TILE_Y_K+k/QI8_1]);
#pragma unroll
            for (int n = 0; n < groups; ++n) {
                C dot;
                dot.mma_K8(a[n], b);
#pragma unroll
                for (int l = 0; l < C::ne; ++l) {
                    const auto w = dm[n][l/2], q = ds[l%2];
                    sum[(j/C::J+n)*C::ne+l] += w.x*(q.x*dot.x[l] + q.y*w.y);
                }
            }
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(sum); GGML_UNUSED(k00);
    NO_DEVICE_CODE;
#endif
}
} // namespace v41_mmq

template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct v41_mmq_type_traits {
    static_assert(Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q4_K, "V4.1 MMQ format");
    static constexpr load_tiles_mmq_t load_tiles = v41_mmq::Load<Y, Warps, Check, Type>;
    static constexpr vec_dot_mmq_t vec_dot_mma = v41_mmq::DotV41<X, Y, Warps>;
    // Host admission requires INT8 MMA; retain a well-formed device template.
    static constexpr vec_dot_mmq_t vec_dot_dp4a = v41_mmq::DotV41<X, Y, Warps>;
};

// Use the same integer bias sums as the native GEMV K-format reference,
// avoiding the rounded real-input sums used by generic MMQ's DS4 format.
template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct native_v41_mmq_type_traits : v41_mmq_type_traits<X,Y,Warps,Check,Type> {
    static constexpr vec_dot_mmq_t vec_dot_mma = v41_mmq::DotV41<X,Y,Warps,true>;
    static constexpr vec_dot_mmq_t vec_dot_dp4a = v41_mmq::DotV41<X,Y,Warps,true>;
};

template<int X, int Y, int Warps, bool Check>
struct native_v41_mmq_type_traits<X,Y,Warps,Check,GGML_TYPE_IQ1_S> {
    static constexpr load_tiles_mmq_t load_tiles = v41_mmq::LoadIQ1S<Y,Warps,Check>;
    static constexpr vec_dot_mmq_t vec_dot_mma = v41_mmq::DotIQ1S<X>;
    static constexpr vec_dot_mmq_t vec_dot_dp4a = v41_mmq::DotIQ1S<X>;
};
