#pragma once
// Fused on-the-fly GGUF dequant-to-FP16 + HMMA.16816 grouped MoE prefill backend
// for Ampere+ (SM >= 80). Included inside namespace fastllm_gguf_mmq::grouped_moe
// after Workspace, BuildStreamKTiles, ReduceVec8, and load_u2_b2.

struct FusedHmmaStreamPool {
    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev2 = nullptr;
    std::mutex submissionMutex;
    bool initialized = false;
    bool ok = false;

    bool Ensure() {
        if (!initialized) {
            initialized = true;
            if (cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
                cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming) == cudaSuccess) {
                ok = true;
            } else {
                if (ev2) cudaEventDestroy(ev2);
                if (ev1) cudaEventDestroy(ev1);
                if (ev0) cudaEventDestroy(ev0);
                if (s2) cudaStreamDestroy(s2);
                if (s1) cudaStreamDestroy(s1);
                cudaGetLastError();
            }
        }
        return ok;
    }
};

static inline FusedHmmaStreamPool &GetFusedHmmaStreamPool(int device) {
    static FusedHmmaStreamPool pools[GGML_CUDA_MAX_DEVICES];
    return pools[device];
}

static __device__ __forceinline__ uint32_t HmmaSmemU32Addr(const void *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ int HmmaSwizzle64(int r, int c) {
    return c ^ (r & 7);
}

// Branchless 2-byte aligned 32-bit/64-bit loads (avoids warp divergence on 98B/210B blocks
// and never reads past block boundaries).
static __device__ __forceinline__ uint32_t HmmaLoadU32B2(const uint8_t *p) {
    const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
    return uint32_t(__ldg(p16)) | (uint32_t(__ldg(p16 + 1)) << 16);
}

static __device__ __forceinline__ uint2 HmmaLoadU64B2(const uint8_t *p) {
    const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
    return make_uint2(
        uint32_t(__ldg(p16 + 0)) | (uint32_t(__ldg(p16 + 1)) << 16),
        uint32_t(__ldg(p16 + 2)) | (uint32_t(__ldg(p16 + 3)) << 16));
}

// IEEE-754 bit-exact FP16 sign flip: (-g) * d == -(g * d) for non-negative g.
static __device__ __forceinline__ half2 HmmaFlipH2Signs(half2 v, uint32_t s2bits) {
    uint32_t u = *reinterpret_cast<uint32_t *>(&v);
    u ^= ((s2bits & 1u) << 15) | ((s2bits & 2u) << 30);
    return *reinterpret_cast<half2 *>(&u);
}

template <ggml_type Type>
struct HmmaRawWeight {};

template <>
struct HmmaRawWeight<GGML_TYPE_IQ3_XXS> {
    uint16_t qp;
    uint32_t aux;
    half d;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_iq3_xxs *b = reinterpret_cast<const block_iq3_xxs *>(wBase) + size_t(row) * blocksPerRow + blk;
        HmmaRawWeight r;
        r.qp  = __ldg(reinterpret_cast<const uint16_t *>(b->qs + 8 * sub + 2 * k));
        r.aux = HmmaLoadU32B2(b->qs + 64 + 4 * sub);
        r.d   = __ldg(&b->d);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int /*sub*/, int k, const uint32_t *sGrid) const {
        const uint32_t s7 = (aux >> (7 * k)) & 0x7Fu;
        const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);
        const uint32_t g0 = sGrid ? sGrid[qp & 0xFFu] : __ldg(&iq3xxs_grid[qp & 0xFFu]);
        const uint32_t g1 = sGrid ? sGrid[qp >> 8]    : __ldg(&iq3xxs_grid[qp >> 8]);
        const float df = __half2float(d) * (0.5f + float(aux >> 28)) * 0.5f;
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = HmmaFlipH2Signs(__floats2half2_rn(df * float(g0 & 0xFFu),         df * float((g0 >> 8) & 0xFFu)),  signs);
        oH2[1] = HmmaFlipH2Signs(__floats2half2_rn(df * float((g0 >> 16) & 0xFFu), df * float(g0 >> 24)),           signs >> 2);
        oH2[2] = HmmaFlipH2Signs(__floats2half2_rn(df * float(g1 & 0xFFu),         df * float((g1 >> 8) & 0xFFu)),  signs >> 4);
        oH2[3] = HmmaFlipH2Signs(__floats2half2_rn(df * float((g1 >> 16) & 0xFFu), df * float(g1 >> 24)),           signs >> 6);
        return outRaw;
    }
};

template <>
struct HmmaRawWeight<GGML_TYPE_IQ3_S> {
    uint16_t qp;
    uint32_t qh;
    uint32_t signs;
    uint8_t scb;
    half d;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_iq3_s *b = reinterpret_cast<const block_iq3_s *>(wBase) + size_t(row) * blocksPerRow + blk;
        HmmaRawWeight r;
        r.qp    = __ldg(reinterpret_cast<const uint16_t *>(b->qs + 8 * sub + 2 * k));
        r.qh    = uint32_t(__ldg(&b->qh[sub]));
        r.signs = uint32_t(__ldg(&b->signs[4 * sub + k]));
        r.scb   = __ldg(&b->scales[sub >> 1]);
        r.d     = __ldg(&b->d);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int sub, int k, const uint32_t *sGrid) const {
        const uint32_t i0 = (qp & 0xFFu) | ((qh << (8 - 2 * k)) & 0x100u);
        const uint32_t i1 = (qp >> 8)    | ((qh << (7 - 2 * k)) & 0x100u);
        const uint32_t g0 = sGrid ? sGrid[i0] : __ldg(&iq3s_grid[i0]);
        const uint32_t g1 = sGrid ? sGrid[i1] : __ldg(&iq3s_grid[i1]);
        const int sc = 1 + 2 * int((scb >> ((sub & 1) * 4)) & 0xFu);
        const float df = __half2float(d) * float(sc);
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = HmmaFlipH2Signs(__floats2half2_rn(df * float(g0 & 0xFFu),         df * float((g0 >> 8) & 0xFFu)),  signs);
        oH2[1] = HmmaFlipH2Signs(__floats2half2_rn(df * float((g0 >> 16) & 0xFFu), df * float(g0 >> 24)),           signs >> 2);
        oH2[2] = HmmaFlipH2Signs(__floats2half2_rn(df * float(g1 & 0xFFu),         df * float((g1 >> 8) & 0xFFu)),  signs >> 4);
        oH2[3] = HmmaFlipH2Signs(__floats2half2_rn(df * float((g1 >> 16) & 0xFFu), df * float(g1 >> 24)),           signs >> 6);
        return outRaw;
    }
};

template <>
struct HmmaRawWeight<GGML_TYPE_IQ4_XS> {
    uint2 q;
    uint8_t scl;
    uint16_t sch;
    half d;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_iq4_xs *b = reinterpret_cast<const block_iq4_xs *>(wBase) + size_t(row) * blocksPerRow + blk;
        HmmaRawWeight r;
        r.q   = __ldg(reinterpret_cast<const uint2 *>(b->qs + 16 * sub + (k & 1) * 8));
        r.scl = __ldg(&b->scales_l[sub >> 1]);
        r.sch = __ldg(&b->scales_h);
        r.d   = __ldg(&b->d);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int sub, int k, const uint32_t *) const {
        const int ls = int((scl >> ((sub & 1) * 4)) & 0xFu) | (int((sch >> (2 * sub)) & 3u) << 4);
        const float df = __half2float(d) * float(ls - 32);
        constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        auto unpackIQ4 = [](int q4) -> int2 {
            const uint32_t mask = (0x32103210u | ((uint32_t(q4) & 0x88888888u) >> 1));
            uint32_t a = __byte_perm(t0, t1, q4), b = __byte_perm(t2, t3, q4);
            const uint32_t v3 = __byte_perm(a, b, mask);
            a = __byte_perm(t0, t1, uint32_t(q4) >> 16);
            b = __byte_perm(t2, t3, uint32_t(q4) >> 16);
            const uint32_t v4 = __byte_perm(a, b, mask >> 16);
            return make_int2(__byte_perm(v3, v4, 0x6420), __byte_perm(v3, v4, 0x7531));
        };
        const int2 v0 = unpackIQ4(int(q.x));
        const int2 v1 = unpackIQ4(int(q.y));
        const int p0 = (k < 2) ? v0.x : v0.y;
        const int p1 = (k < 2) ? v1.x : v1.y;
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = __floats2half2_rn(df * float(int(int8_t(p0))),       df * float(int(int8_t(p0 >> 8))));
        oH2[1] = __floats2half2_rn(df * float(int(int8_t(p0 >> 16))), df * float(int(int8_t(p0 >> 24))));
        oH2[2] = __floats2half2_rn(df * float(int(int8_t(p1))),       df * float(int(int8_t(p1 >> 8))));
        oH2[3] = __floats2half2_rn(df * float(int(int8_t(p1 >> 16))), df * float(int(int8_t(p1 >> 24))));
        return outRaw;
    }
};

template <>
struct HmmaRawWeight<GGML_TYPE_Q4_K> {
    uint32_t q0, q1;
    uint8_t scA, scB, scC;
    half2 dm;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_q4_K *b = reinterpret_cast<const block_q4_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int chunk64 = sub >> 1;
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
        HmmaRawWeight r;
        r.q0  = __ldg(qs32 + k * 2 + 0);
        r.q1  = __ldg(qs32 + k * 2 + 1);
        r.scA = __ldg(&b->scales[sub < 4 ? sub : (sub - 4)]);
        r.scB = __ldg(&b->scales[sub]);
        r.scC = __ldg(&b->scales[sub + 4]);
        r.dm  = __ldg(&b->dm);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int sub, int /*k*/, const uint32_t *) const {
        const int shift = (sub & 1) * 4;
        const unsigned sc = (sub < 4) ? (scA & 63u) : ((scC & 15u) | ((scA >> 6) << 4));
        const unsigned m  = (sub < 4) ? (scC & 63u) : ((scC >> 4)  | ((scB >> 6) << 4));
        const float2 dmf = __half22float2(dm);
        const float d = dmf.x * float(sc);
        const float minv = dmf.y * float(m);
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = __floats2half2_rn(__fmaf_rn(d, float((q0 >> shift) & 0xFu), -minv),
                                   __fmaf_rn(d, float((q0 >> (8 + shift)) & 0xFu), -minv));
        oH2[1] = __floats2half2_rn(__fmaf_rn(d, float((q0 >> (16 + shift)) & 0xFu), -minv),
                                   __fmaf_rn(d, float((q0 >> (24 + shift)) & 0xFu), -minv));
        oH2[2] = __floats2half2_rn(__fmaf_rn(d, float((q1 >> shift) & 0xFu), -minv),
                                   __fmaf_rn(d, float((q1 >> (8 + shift)) & 0xFu), -minv));
        oH2[3] = __floats2half2_rn(__fmaf_rn(d, float((q1 >> (16 + shift)) & 0xFu), -minv),
                                   __fmaf_rn(d, float((q1 >> (24 + shift)) & 0xFu), -minv));
        return outRaw;
    }
};

template <>
struct HmmaRawWeight<GGML_TYPE_Q5_K> {
    uint32_t q0, q1, h0, h1;
    uint8_t scA, scB, scC;
    half2 dm;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_q5_K *b = reinterpret_cast<const block_q5_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int chunk64 = sub >> 1;
        const uint32_t *qs32 = reinterpret_cast<const uint32_t *>(b->qs + chunk64 * 32);
        const uint32_t *qh32 = reinterpret_cast<const uint32_t *>(b->qh);
        HmmaRawWeight r;
        r.q0  = __ldg(qs32 + k * 2 + 0);
        r.q1  = __ldg(qs32 + k * 2 + 1);
        r.h0  = __ldg(qh32 + k * 2 + 0);
        r.h1  = __ldg(qh32 + k * 2 + 1);
        r.scA = __ldg(&b->scales[sub < 4 ? sub : (sub - 4)]);
        r.scB = __ldg(&b->scales[sub]);
        r.scC = __ldg(&b->scales[sub + 4]);
        r.dm  = __ldg(&b->dm);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int sub, int /*k*/, const uint32_t *) const {
        const int shift = (sub & 1) * 4;
        const unsigned sc = (sub < 4) ? (scA & 63u) : ((scC & 15u) | ((scA >> 6) << 4));
        const unsigned m  = (sub < 4) ? (scC & 63u) : ((scC >> 4)  | ((scB >> 6) << 4));
        const float2 dmf = __half22float2(dm);
        const float d = dmf.x * float(sc);
        const float minv = dmf.y * float(m);
        auto v5 = [](uint32_t q, uint32_t h, int i, int sh, int sb) -> float {
            return float(((q >> (i * 8 + sh)) & 0xFu) | (((h >> (i * 8 + sb)) & 1u) << 4));
        };
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = __floats2half2_rn(__fmaf_rn(d, v5(q0, h0, 0, shift, sub), -minv),
                                   __fmaf_rn(d, v5(q0, h0, 1, shift, sub), -minv));
        oH2[1] = __floats2half2_rn(__fmaf_rn(d, v5(q0, h0, 2, shift, sub), -minv),
                                   __fmaf_rn(d, v5(q0, h0, 3, shift, sub), -minv));
        oH2[2] = __floats2half2_rn(__fmaf_rn(d, v5(q1, h1, 0, shift, sub), -minv),
                                   __fmaf_rn(d, v5(q1, h1, 1, shift, sub), -minv));
        oH2[3] = __floats2half2_rn(__fmaf_rn(d, v5(q1, h1, 2, shift, sub), -minv),
                                   __fmaf_rn(d, v5(q1, h1, 3, shift, sub), -minv));
        return outRaw;
    }
};

template <>
struct HmmaRawWeight<GGML_TYPE_Q6_K> {
    uint2 ql, qh;
    int8_t sc;
    half d;
    static __device__ __forceinline__ HmmaRawWeight fetch(
            const uint8_t *wBase, int row, int blocksPerRow, int blk, int sub, int k) {
        const block_q6_K *b = reinterpret_cast<const block_q6_K *>(wBase) + size_t(row) * blocksPerRow + blk;
        const int h128 = sub >> 2;
        const int qtr = sub & 3;
        HmmaRawWeight r;
        r.ql = HmmaLoadU64B2(b->ql + h128 * 64 + (qtr & 1) * 32 + k * 8);
        r.qh = HmmaLoadU64B2(b->qh + h128 * 32 + k * 8);
        r.sc = __ldg(&b->scales[(sub << 1) + (k >> 1)]);
        r.d  = __ldg(&b->d);
        return r;
    }
    __device__ __forceinline__ uint4 unpack(int sub, int /*k*/, const uint32_t *) const {
        const int qtr = sub & 3;
        const int qlShift = (qtr & 2) * 2;
        const int qhShift = qtr * 2;
        const float dSc = __half2float(d) * float(sc);
        auto v6 = [](uint32_t l, uint32_t h, int i, int qls, int qhs) -> float {
            return float(int(((l >> (i * 8 + qls)) & 0xFu) | (((h >> (i * 8 + qhs)) & 3u) << 4)) - 32);
        };
        uint4 outRaw;
        half2 *oH2 = reinterpret_cast<half2 *>(&outRaw);
        oH2[0] = __floats2half2_rn(dSc * v6(ql.x, qh.x, 0, qlShift, qhShift), dSc * v6(ql.x, qh.x, 1, qlShift, qhShift));
        oH2[1] = __floats2half2_rn(dSc * v6(ql.x, qh.x, 2, qlShift, qhShift), dSc * v6(ql.x, qh.x, 3, qlShift, qhShift));
        oH2[2] = __floats2half2_rn(dSc * v6(ql.y, qh.y, 0, qlShift, qhShift), dSc * v6(ql.y, qh.y, 1, qlShift, qhShift));
        oH2[3] = __floats2half2_rn(dSc * v6(ql.y, qh.y, 2, qlShift, qhShift), dSc * v6(ql.y, qh.y, 3, qlShift, qhShift));
        return outRaw;
    }
};

// 3-bucket (128 / 64 / 32) on-the-fly dequant-to-FP16 + HMMA.16816 grouped MoE kernel.
// - Reuses BuildStreamKTiles compact tile layout (0=128, 1=64, 2=32) with zero extra workspace.
// - DirectGather=true gathers FP16 tokens directly via cp.async using groupRoutes (zero gather kernel).
// - FusedSwiGLU=true computes paired Gate & Up channels inside each warp and writes SiLU(g)*u directly
//   to [capacity, inter] (zero intermediate gateUp buffer, zero ActivateHalfSwiGLU launch).
// - Rounds g, u to FP16 before SiLU to match existing FP16 GateUp + ActivateHalfSwiGLU semantics.
template <ggml_type Type, int BM_tok, int Bucket, bool DirectGather, bool FusedSwiGLU>
__global__ void __launch_bounds__(256, (BM_tok <= 32) ? 3 : 2)
MatmulFusedHmmaCompact(const uint8_t *const * __restrict__ weights, int part,
                       const half * __restrict__ input, half * __restrict__ output,
                       const int * __restrict__ counts, const int * __restrict__ offsets,
                       const int * __restrict__ groupRoutes,
                       const int * __restrict__ tileExperts, const int * __restrict__ cursors,
                       const int * __restrict__ tileMeta,
                       int capTiles, int columns, int outWidth, int topk, float swigluLimit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (int(blockIdx.y) >= tileMeta[Bucket]) return;
    const uint32_t item = (Bucket == 0) ? uint32_t(tileExperts[blockIdx.y])
        : (Bucket == 1) ? uint32_t(cursors[blockIdx.y])
        : uint32_t(tileExperts[capTiles - 1 - int(blockIdx.y)]);
    const int e = int(item >> 16);
    const int localRow = int(item & 0xFFFFu) * kTile;
    const int begin = offsets[e];
    int tileRows = counts[e] - localRow;
    if (tileRows > BM_tok) tileRows = BM_tok;

    constexpr int BN_w = 64, BK = 64, kC = 8;
    const uint8_t *wBase = weights[2 * e + part];
    const int blocksPerRow = columns >> 8;

    constexpr int kAElems = BM_tok * BK;
    constexpr int kBElems = BN_w * BK;
    constexpr int kBaseSmemB = (2 * kAElems + 2 * kBElems) * sizeof(half);
    // Keep total smem <= 50176 B so BM=128 sustains 2 CTAs/SM on 100 KiB SM120/SM89/SM80.
    constexpr int kGridElems = (Type == GGML_TYPE_IQ3_S && kBaseSmemB + 2048 <= 50176) ? 512
                             : ((Type == GGML_TYPE_IQ3_XXS) ? 256 : 0);

    extern __shared__ char smemRaw[];
    half *sA0 = reinterpret_cast<half *>(smemRaw);
    half *sA1 = sA0 + kAElems;
    half *sB0 = sA1 + kAElems;
    half *sB1 = sB0 + kBElems;
    uint32_t *sGrid = reinterpret_cast<uint32_t *>(sB1 + kBElems);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        sGrid[tid] = __ldg(&iq3xxs_grid[tid]);
    } else if constexpr (Type == GGML_TYPE_IQ3_S && kGridElems == 512) {
        sGrid[tid]       = __ldg(&iq3s_grid[tid]);
        sGrid[tid + 256] = __ldg(&iq3s_grid[tid + 256]);
    }
    if constexpr (kGridElems > 0) __syncthreads();

    constexpr int kAChunks = (BM_tok * kC) / 256; // 4 for 128, 2 for 64, 1 for 32
    int aSrcRow[kAChunks], aDstOff[kAChunks], aCol8[kAChunks];
    #pragma unroll
    for (int i = 0; i < kAChunks; ++i) {
        const int u = tid + i * 256;
        const int r = u >> 3;
        const int c = u & 7;
        aCol8[i] = c;
        aDstOff[i] = (r * 8 + HmmaSwizzle64(r, c)) * 8;
        if (r < tileRows) {
            if constexpr (DirectGather) {
                const int rt = __ldg(&groupRoutes[begin + localRow + r]);
                aSrcRow[i] = (rt >= 0) ? (rt / topk) : -1;
            } else {
                aSrcRow[i] = begin + localRow + r;
            }
        } else {
            aSrcRow[i] = -1;
        }
    }

    constexpr int kWarpM = (BM_tok >= 128) ? 4 : 2;
    constexpr int kWarpN = 8 / kWarpM;
    constexpr int kMTiles = (BM_tok / kWarpM) / 16; // 2 for 128/64, 1 for 32
    constexpr int kNTiles = (BN_w / kWarpN) / 8;    // 4 for 128, 2 for 64/32
    constexpr int kHalfN  = (kNTiles / 2) * 8;      // 16 for 128, 8 for 64/32

    constexpr int kBChunks = (BN_w * kC) / 256; // 2
    int bRow[kBChunks], bDstOff[kBChunks], bCol8[kBChunks];
    #pragma unroll
    for (int i = 0; i < kBChunks; ++i) {
        const int u = tid + i * 256;
        const int r = u >> 3;
        const int c = u & 7;
        bCol8[i] = c;
        bDstOff[i] = (r * 8 + HmmaSwizzle64(r, c)) * 8;
        int gr;
        if constexpr (FusedSwiGLU) {
            const int grp = r / (2 * kHalfN);
            const int inGrp = r - grp * (2 * kHalfN);
            const int isUp = (inGrp >= kHalfN) ? 1 : 0;
            const int outCol = blockIdx.x * 32 + grp * kHalfN + (inGrp - isUp * kHalfN);
            const int clampedCol = (outCol < outWidth) ? outCol : (outWidth - 1);
            gr = isUp * outWidth + clampedCol;
        } else {
            const int outCol = blockIdx.x * BN_w + r;
            gr = (outCol < outWidth) ? outCol : (outWidth - 1);
        }
        bRow[i] = gr;
    }

    auto issueLoadA = [&](half *sA, int kBase) {
        #pragma unroll
        for (int i = 0; i < kAChunks; ++i) {
            const int sr = aSrcRow[i];
            const uint32_t dstAddr = HmmaSmemU32Addr(sA + aDstOff[i]);
            const int bytes = (sr >= 0) ? 16 : 0;
            const half *srcPtr = (sr >= 0) ? (input + size_t(sr) * columns + kBase + aCol8[i] * 8) : input;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dstAddr), "l"(srcPtr), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto fetchRawB = [&](int kBase, HmmaRawWeight<Type> *raw) {
        #pragma unroll
        for (int i = 0; i < kBChunks; ++i) {
            const int kElem = kBase + bCol8[i] * 8;
            raw[i] = HmmaRawWeight<Type>::fetch(
                wBase, bRow[i], blocksPerRow, kElem >> 8, (kElem >> 5) & 7, bCol8[i] & 3);
        }
    };

    auto storeRawB = [&](half *sB, int kBase, const HmmaRawWeight<Type> *raw) {
        #pragma unroll
        for (int i = 0; i < kBChunks; ++i) {
            const int kElem = kBase + bCol8[i] * 8;
            const uint4 v = raw[i].unpack((kElem >> 5) & 7, bCol8[i] & 3, (kGridElems > 0) ? sGrid : nullptr);
            *reinterpret_cast<uint4 *>(sB + bDstOff[i]) = v;
        }
    };

    const int warpM = warp / kWarpN;
    const int warpN = warp - warpM * kWarpN;
    const int mWarpBase = warpM * (kMTiles * 16);
    const int nWarpBase = warpN * (kNTiles * 8);

    float acc[kMTiles][kNTiles][4];
    #pragma unroll
    for (int m = 0; m < kMTiles; ++m)
        #pragma unroll
        for (int n = 0; n < kNTiles; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int numK = columns / BK;
    HmmaRawWeight<Type> rawBuf[kBChunks];

    issueLoadA(sA0, 0);
    fetchRawB(0, rawBuf);
    storeRawB(sB0, 0, rawBuf);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int ki = 0; ki < numK; ++ki) {
        half *sACur = (ki & 1) ? sA1 : sA0;
        half *sBCur = (ki & 1) ? sB1 : sB0;
        half *sANxt = (ki & 1) ? sA0 : sA1;
        half *sBNxt = (ki & 1) ? sB0 : sB1;
        const bool hasNext = (ki + 1 < numK);

        if (hasNext) {
            issueLoadA(sANxt, (ki + 1) * BK);
            fetchRawB((ki + 1) * BK, rawBuf);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kBaseC = ks * 2;
            uint32_t aReg[kMTiles][4];
            #pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r = mWarpBase + m * 16 + (lane & 15);
                const int c = kBaseC + (lane >> 4);
                const uint32_t addr = HmmaSmemU32Addr(sACur + (r * 8 + HmmaSwizzle64(r, c)) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aReg[m][0]), "=r"(aReg[m][1]), "=r"(aReg[m][2]), "=r"(aReg[m][3]) : "r"(addr));
            }
            #pragma unroll
            for (int np = 0; np < kNTiles / 2; ++np) {
                const int n = nWarpBase + np * 16 + (lane & 7) + ((lane >> 4) * 8);
                const int c = kBaseC + ((lane >> 3) & 1);
                const uint32_t addr = HmmaSmemU32Addr(sBCur + (n * 8 + HmmaSwizzle64(n, c)) * 8);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                #pragma unroll
                for (int m = 0; m < kMTiles; ++m) {
                    const int n0 = np * 2;
                    const int n1 = np * 2 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][n0][0]), "+f"(acc[m][n0][1]), "+f"(acc[m][n0][2]), "+f"(acc[m][n0][3])
                        : "r"(aReg[m][0]), "r"(aReg[m][1]), "r"(aReg[m][2]), "r"(aReg[m][3]), "r"(b0), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[m][n1][0]), "+f"(acc[m][n1][1]), "+f"(acc[m][n1][2]), "+f"(acc[m][n1][3])
                        : "r"(aReg[m][0]), "r"(aReg[m][1]), "r"(aReg[m][2]), "r"(aReg[m][3]), "r"(b2), "r"(b3));
                }
            }
        }

        if (hasNext) {
            storeRawB(sBNxt, (ki + 1) * BK, rawBuf);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    const int gId = lane >> 2;
    const int tInG = lane & 3;
    if constexpr (FusedSwiGLU) {
        half *dstBase = output + size_t(begin + localRow) * outWidth + blockIdx.x * 32;
        constexpr int kHalfTiles = kNTiles / 2;
        auto swiglu = [&](float g, float u) -> float {
            g = __half2float(__float2half(g));
            u = __half2float(__float2half(u));
            if (swigluLimit > 0.0f) {
                g = fminf(g, swigluLimit);
                u = fmaxf(-swigluLimit, fminf(u, swigluLimit));
            }
            return (g / (1.0f + __expf(-g))) * u;
        };
        #pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = mWarpBase + m * 16 + gId;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n = 0; n < kHalfTiles; ++n) {
                const int c0 = warpN * kHalfN + n * 8 + tInG * 2;
                if (blockIdx.x * 32 + c0 + 1 < outWidth) {
                    if (r0 < tileRows) {
                        *reinterpret_cast<half2 *>(dstBase + size_t(r0) * outWidth + c0) =
                            __floats2half2_rn(swiglu(acc[m][n][0], acc[m][n + kHalfTiles][0]),
                                              swiglu(acc[m][n][1], acc[m][n + kHalfTiles][1]));
                    }
                    if (r1 < tileRows) {
                        *reinterpret_cast<half2 *>(dstBase + size_t(r1) * outWidth + c0) =
                            __floats2half2_rn(swiglu(acc[m][n][2], acc[m][n + kHalfTiles][2]),
                                              swiglu(acc[m][n][3], acc[m][n + kHalfTiles][3]));
                    }
                }
            }
        }
    } else {
        half *dstBase = output + size_t(begin + localRow) * outWidth + blockIdx.x * BN_w;
        #pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = mWarpBase + m * 16 + gId;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n = 0; n < kNTiles; ++n) {
                const int c0 = nWarpBase + n * 8 + tInG * 2;
                if (blockIdx.x * BN_w + c0 + 1 < outWidth) {
                    if (r0 < tileRows) {
                        *reinterpret_cast<half2 *>(dstBase + size_t(r0) * outWidth + c0) =
                            __floats2half2_rn(acc[m][n][0], acc[m][n][1]);
                    }
                    if (r1 < tileRows) {
                        *reinterpret_cast<half2 *>(dstBase + size_t(r1) * outWidth + c0) =
                            __floats2half2_rn(acc[m][n][2], acc[m][n][3]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(weights); GGML_UNUSED(part); GGML_UNUSED(input); GGML_UNUSED(output);
    GGML_UNUSED(counts); GGML_UNUSED(offsets); GGML_UNUSED(groupRoutes);
    GGML_UNUSED(tileExperts); GGML_UNUSED(cursors); GGML_UNUSED(tileMeta);
    GGML_UNUSED(capTiles); GGML_UNUSED(columns); GGML_UNUSED(outWidth);
    GGML_UNUSED(topk); GGML_UNUSED(swigluLimit);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type Type, int BM_tok, int Bucket, bool DirectGather, bool FusedSwiGLU>
static void LaunchFusedHmmaBucket(const uint8_t *const *weights, int part,
                                  const half *input, half *output, Workspace &w,
                                  int gridY, int columns, int outWidth, int topk,
                                  float swigluLimit, int device, cudaStream_t stream) {
    constexpr int BN_w = 64;
    constexpr int kBaseSmemB = (2 * BM_tok * 64 + 2 * BN_w * 64) * sizeof(half);
    constexpr int kGridB = (Type == GGML_TYPE_IQ3_S && kBaseSmemB + 2048 <= 50176) ? 2048
                         : ((Type == GGML_TYPE_IQ3_XXS) ? 1024 : 0);
    const int shared = kBaseSmemB + kGridB;
    static std::once_flag initialized[GGML_CUDA_MAX_DEVICES];
    std::call_once(initialized[device], [shared]() {
        CUDA_CHECK(cudaFuncSetAttribute(
            MatmulFusedHmmaCompact<Type, BM_tok, Bucket, DirectGather, FusedSwiGLU>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
    const int gridX = FusedSwiGLU ? ((outWidth + 31) / 32) : ((outWidth + 63) / 64);
    MatmulFusedHmmaCompact<Type, BM_tok, Bucket, DirectGather, FusedSwiGLU>
        <<<dim3(gridX, gridY), 256, shared, stream>>>(
            weights, part, input, output, w.counts, w.offsets, w.groupRoutes,
            w.tileExperts, w.cursors, w.tileMeta, w.capacity / kTile,
            columns, outWidth, topk, swigluLimit);
}

static void DispatchFusedHmmaProj(int type, const uint8_t *const *weights, int part,
                                  const half *input, half *output, Workspace &w,
                                  int experts, int routes, int columns, int outWidth,
                                  int topk, float swigluLimit,
                                  bool directGather, bool fusedSwiGLU, bool overlap,
                                  int device, cudaStream_t stream) {
    const int capTiles = w.capacity / kTile;
    const int max128 = std::min(capTiles, routes / 128 + experts);
    FusedHmmaStreamPool *pool = nullptr;
    // Event record/wait submissions must be paired when two callers share a device.
    std::unique_lock<std::mutex> submission;
    if (overlap) {
        auto &p = GetFusedHmmaStreamPool(device);
        submission = std::unique_lock<std::mutex>(p.submissionMutex);
        if (p.Ensure()) pool = &p;
    }
    auto runType = [&](auto typeTag) {
        constexpr ggml_type T = decltype(typeTag)::value;
        auto runMode = [&](auto dgTag, auto swTag) {
            constexpr bool DG = decltype(dgTag)::value;
            constexpr bool SW = decltype(swTag)::value;
            if (!pool) {
                LaunchFusedHmmaBucket<T, 128, 0, DG, SW>(weights, part, input, output, w, max128,  columns, outWidth, topk, swigluLimit, device, stream);
                LaunchFusedHmmaBucket<T,  64, 1, DG, SW>(weights, part, input, output, w, experts, columns, outWidth, topk, swigluLimit, device, stream);
                LaunchFusedHmmaBucket<T,  32, 2, DG, SW>(weights, part, input, output, w, experts, columns, outWidth, topk, swigluLimit, device, stream);
            } else {
                CUDA_CHECK(cudaEventRecord(pool->ev0, stream));
                CUDA_CHECK(cudaStreamWaitEvent(pool->s1, pool->ev0, 0));
                CUDA_CHECK(cudaStreamWaitEvent(pool->s2, pool->ev0, 0));
                LaunchFusedHmmaBucket<T, 128, 0, DG, SW>(weights, part, input, output, w, max128,  columns, outWidth, topk, swigluLimit, device, stream);
                LaunchFusedHmmaBucket<T,  64, 1, DG, SW>(weights, part, input, output, w, experts, columns, outWidth, topk, swigluLimit, device, pool->s1);
                LaunchFusedHmmaBucket<T,  32, 2, DG, SW>(weights, part, input, output, w, experts, columns, outWidth, topk, swigluLimit, device, pool->s2);
                CUDA_CHECK(cudaEventRecord(pool->ev1, pool->s1));
                CUDA_CHECK(cudaEventRecord(pool->ev2, pool->s2));
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool->ev1, 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream, pool->ev2, 0));
            }
        };
        if (directGather && fusedSwiGLU) runMode(std::true_type{}, std::true_type{});
        else runMode(std::false_type{}, std::false_type{});
    };
    if (type == GGML_TYPE_IQ3_XXS) runType(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
    else if (type == GGML_TYPE_IQ3_S) runType(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
    else if (type == GGML_TYPE_IQ4_XS) runType(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
    else if (type == GGML_TYPE_Q4_K) runType(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else if (type == GGML_TYPE_Q5_K) runType(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    else if (type == GGML_TYPE_Q6_K) runType(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
}

static bool RunPrefillFusedHmma(
        const half *input, half *output, const uint8_t *const *weights,
        const float *scores, Workspace &w,
        int gt, int dt, int rows, int hidden, int inter, int experts, int topk,
        float swigluLimit, cudaEvent_t downWeightsReady, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const auto &dev = ggml_cuda_info().devices[device];
    const int cc = dev.cc;
    if (cc < 800 || cc >= CC_OFFSET_AMD || dev.smpbo < 51200) return false;
    if (rows < 512 || topk <= 0 || hidden <= 0 || inter <= 0) return false;
    if ((hidden & 255) != 0 || (inter & 255) != 0) return false;
    if (experts <= 0 || experts >= 65536 || (w.capacity / kTile) >= 65536) return false;
    auto isFusedHmmaType = [](int t) {
        return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS ||
               t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
    };
    if (!isFusedHmmaType(gt) || !isFusedHmmaType(dt)) return false;
    if ((reinterpret_cast<uintptr_t>(input) & 15) != 0 || (reinterpret_cast<uintptr_t>(output) & 15) != 0)
        return false;

    const int padded = ((std::max(hidden, inter) + 255) / 256) * 256;
    const size_t quantBytes = size_t(w.capacity) * (padded / 128) * sizeof(block_q8_1_mmq);
    const size_t prodBytes = size_t(w.capacity) * std::max(2 * inter, hidden) * sizeof(float);
    const size_t actBytes = size_t(w.capacity) * inter * sizeof(half);
    const size_t dnBytes = size_t(w.capacity) * hidden * sizeof(half);
    if (actBytes > quantBytes || dnBytes > prodBytes) return false;

    // PTX compiled for an older virtual architecture has no MMA implementation,
    // even when the driver JITs that image for a newer device.
    static thread_local int checkedDevice = -1;
    static thread_local bool hasMmaImage = false;
    if (checkedDevice != device) {
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr,
            MatmulFusedHmmaCompact<GGML_TYPE_Q4_K, 32, 2, true, true>);
        hasMmaImage = status == cudaSuccess && attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
        if (status != cudaSuccess) cudaGetLastError();
        checkedDevice = device;
    }
    if (!hasMmaImage) return false;

    const int routes = rows * topk;
    BuildStreamKTiles<<<1, 256, 0, stream>>>(
        w.counts, w.tileExperts, w.cursors, w.tileMeta, experts, w.capacity / kTile);

    half *actHalf = reinterpret_cast<half *>(w.quantized);
    half *downHalf = reinterpret_cast<half *>(w.products);

    // Concurrent 3-bucket overlap helps wave-tail fill at 512..2048 when eager;
    // at >=4096 Bucket 0 saturates all SMs so single-stream avoids L2 contention.
    const bool useOverlap = (rows < 4096) && !FastllmCudaGraphIsCapturing();

    DispatchFusedHmmaProj(gt, weights, 0, input, actHalf, w, experts, routes,
                          hidden, inter, topk, swigluLimit, true, true, useOverlap, device, stream);
    if (downWeightsReady) CUDA_CHECK(cudaStreamWaitEvent(stream, downWeightsReady, 0));
    DispatchFusedHmmaProj(dt, weights, 1, actHalf, downHalf, w, experts, routes,
                          inter, hidden, topk, 0.0f, false, false, useOverlap, device, stream);
    ReduceVec8<half><<<rows, 256, 0, stream>>>(downHalf, output, w.routeGroups, scores, rows, hidden, topk);
    return cudaGetLastError() == cudaSuccess;
}
