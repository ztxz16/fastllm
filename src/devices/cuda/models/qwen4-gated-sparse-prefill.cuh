namespace qwen4_prefill {
constexpr int Dim = 256, Warps = 16;

template <typename T>
struct PrefillElem;

template <>
struct PrefillElem<half> {
    using Vec2 = half2;
    static __device__ __forceinline__ half FromFloat(float x) { return __float2half_rn(x); }
    static __device__ __forceinline__ float ToFloat(half x) { return __half2float(x); }
    static __device__ __forceinline__ half2 Floats2Vec2(float a, float b) { return __floats2half2_rn(a, b); }
    static __device__ __forceinline__ half2 MakeVec2(half a, half b) { return __halves2half2(a, b); }
    static __device__ __forceinline__ half Lo(half2 v) { return __low2half(v); }
    static __device__ __forceinline__ half Hi(half2 v) { return __high2half(v); }
    static __device__ __forceinline__ void Mma(float *c, const unsigned *a, const unsigned *b) {
#if __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
    }
    static __device__ __forceinline__ void MmaFull(float d[4], const unsigned a[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
    }
};

template <>
struct PrefillElem<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    static __device__ __forceinline__ __nv_bfloat16 FromFloat(float x) { return __float2bfloat16_rn(x); }
    static __device__ __forceinline__ float ToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }
    static __device__ __forceinline__ __nv_bfloat162 Floats2Vec2(float a, float b) { return __floats2bfloat162_rn(a, b); }
    static __device__ __forceinline__ __nv_bfloat162 MakeVec2(__nv_bfloat16 a, __nv_bfloat16 b) { return __halves2bfloat162(a, b); }
    static __device__ __forceinline__ __nv_bfloat16 Lo(__nv_bfloat162 v) { return __low2bfloat16(v); }
    static __device__ __forceinline__ __nv_bfloat16 Hi(__nv_bfloat162 v) { return __high2bfloat16(v); }
    static __device__ __forceinline__ void Mma(float *c, const unsigned *a, const unsigned *b) {
#if __CUDA_ARCH__ >= 800
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
    }
    static __device__ __forceinline__ void MmaFull(float d[4], const unsigned a[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
    }
};

template <typename T = half>
__device__ __forceinline__ void Mma(float *c, const unsigned *a, const unsigned *b) {
    PrefillElem<T>::Mma(c, a, b);
}

__device__ __forceinline__ void LdMatrixX4(unsigned *a, const void *smemPtr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void LdMatrixX2(unsigned *b, const void *smemPtr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void LdMatrixX2Trans(unsigned *b, const void *smemPtr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1])
                 : "r"(addr));
#endif
}

template <bool FP8>
__device__ __forceinline__ unsigned LoadKvPair(const Qwen4CacheAddress &address, const void *base, uint64_t elemOffset) {
    if constexpr (FP8) {
        if (address.fp4Blocks) {
            const auto row = address.Fp4Row(base, elemOffset & ~uint64_t(7));
            const uint4 v = row.Load8(0);
            return reinterpret_cast<const unsigned *>(&v)[(elemOffset & 7) >> 1];
        }
        const unsigned short packed = *reinterpret_cast<const unsigned short *>(
            static_cast<const uint8_t *>(base) + elemOffset);
        return Qwen4Fp8Pair(packed);
    } else {
        return *reinterpret_cast<const unsigned *>(static_cast<const uint16_t *>(base) + elemOffset);
    }
}

// One CTA owns one query row and one KV head. Supports both FP16 and FP8 KV,
// fused gate or raw [heads, rows, Dim] output, and optional skip of groups
// already handled by UnionPage4Sm80 (planCounts[row >> 3] >= 0).
template <bool FP8 = false, bool FusedGate = true, bool QuantFp8 = false, typename T = half>
__global__ __launch_bounds__(Warps * 32, 1) void PagedGated(const T *query, const void *key, const void *value,
        const int *indices, const T *gate, T *output, int rows, int heads, int groups,
        int length, int width, uint64_t keyStride, uint64_t valueStride,
        float scale, Qwen4CacheAddress address, const int32_t *planCounts = nullptr,
        int gateHeadStride = Dim, int gateHeadOffset = 0,
        const int32_t *overflowGroups = nullptr, const int32_t *overflowCount = nullptr,
        uint8_t *quantOut = nullptr, float *scalesOut = nullptr) {
#if __CUDA_ARCH__ >= 800
    const int kvHead = blockIdx.y, firstHead = kvHead * groups;
    int totalWork = rows;
    if (overflowCount != nullptr) {
        const int nOv = *overflowCount;
        if (nOv <= 0) return;
        totalWork = nOv * 8;
    }
    extern __shared__ __align__(16) char storage[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, pair = (lane % 4) * 2;
    const int pitch = (width + 15) / 16 * 16;
    using E = PrefillElem<T>;
    using Vec2 = typename E::Vec2;
    T *scores = reinterpret_cast<T *>(storage);
    int *valueRows = reinterpret_cast<int *>(scores + groups * pitch);
    for (int work = blockIdx.x; work < totalWork; work += gridDim.x) {
    int row;
    if (overflowCount != nullptr) {
        const int g = overflowGroups[work >> 3];
        row = (g << 3) + (work & 7);
        if (row >= rows) continue;
    } else {
        row = work;
        if (planCounts && planCounts[row >> 3] >= 0) continue;
    }
    const int *selected = indices + uint64_t(row) * width;
    for (int col = threadIdx.x; col < pitch; col += blockDim.x) {
        const int token = col < width ? selected[col] : -1;
        if (unsigned(token) < unsigned(length)) {
            valueRows[col] = address.pageLen > 0
                ? address.valuePages[token / address.pageLen] * address.pageLen + token % address.pageLen
                : token;
        } else {
            valueRows[col] = -1;
        }
    }
    unsigned q[Dim / 16][4];
#pragma unroll
    for (int d = 0; d < Dim / 16; ++d) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = group + (i % 2) * 8;
            q[d][i] = h < groups ? *reinterpret_cast<const unsigned *>(query +
                (uint64_t(firstHead + h) * rows + row) * Dim + d * 16 + pair + (i / 2) * 8) : 0;
        }
    }
    for (int tile = warp; tile < pitch / 16; tile += Warps) {
        const int col = tile * 16 + lane;
        const int token = lane < 16 && col < width ? selected[col] : -1;
        const bool valid = unsigned(token) < unsigned(length);
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        const uint64_t kOff = valid ? address.Offset(false, kvHead, token, keyStride) : 0;
        float dot[2][4] = {};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int slot = group + n * 8;
            const uint64_t off = __shfl_sync(0xffffffff, kOff, slot);
#pragma unroll
            for (int d = 0; d < Dim / 16; ++d) {
                unsigned b[2] = {};
                if (mask & (1u << slot)) {
                    b[0] = LoadKvPair<FP8>(address, key, off + d * 16 + pair);
                    b[1] = LoadKvPair<FP8>(address, key, off + d * 16 + pair + 8);
                }
                Mma<T>(dot[n], q[d], b);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int localHead = group + h * 8;
            if (localHead >= groups) continue;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int slot = n * 8 + pair, col0 = tile * 16 + slot;
                const Vec2 s = E::Floats2Vec2(
                    mask & (1u << slot) ? dot[n][2*h] * scale : (col0 < width ? -10000.f : -INFINITY),
                    mask & (2u << slot) ? dot[n][2*h+1] * scale : (col0+1 < width ? -10000.f : -INFINITY));
                *reinterpret_cast<Vec2 *>(scores + localHead * pitch + col0) = s;
            }
        }
    }
    __syncthreads();
    for (int h = warp; h < groups; h += Warps) {
        T *p = scores + h * pitch;
        float high = -1e10f;
        for (int col = lane; col < pitch; col += 32) high = fmaxf(high, E::ToFloat(p[col]));
        for (int d = 16; d; d /= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d));
        float sum[8] = {};
        for (int col = lane; col < pitch; col += 256) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (col + 32*i < pitch) sum[i] += expf(E::ToFloat(p[col + 32*i]) - high);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] += sum[i+4];
        sum[0] += sum[2];
        sum[1] += sum[3];
        float total = sum[0] + sum[1];
        for (int d = 16; d; d /= 2) total += __shfl_down_sync(0xffffffff, total, d);
        total = __shfl_sync(0xffffffff, total, 0);
        const float inverse = 1.0 / (fabsf(total) < 1e-6f ? 0.0001f : total);
        for (int col = lane; col < pitch; col += 32)
            p[col] = E::FromFloat(expf(E::ToFloat(p[col]) - high) * inverse);
    }
    __syncthreads();
    constexpr int cols = Dim / Warps;
    const int offset = warp * cols + pair;
    float acc[cols / 8][4] = {};
    for (int k = 0; k < pitch; k += 16) {
        unsigned a[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = group + i % 2 * 8;
            if (h < groups) a[i] = *reinterpret_cast<const unsigned *>(scores + h * pitch + k + i / 2 * 8 + pair);
        }
        const int v0 = valueRows[k + group], v1 = valueRows[k + group + 8];
        const uint64_t vOff0 = v0 >= 0
            ? (address.TokenMajorRows() ? (uint64_t(v0) * address.heads + kvHead) * Dim : uint64_t(kvHead) * valueStride + uint64_t(v0) * Dim)
            : 0;
        const uint64_t vOff1 = v1 >= 0
            ? (address.TokenMajorRows() ? (uint64_t(v1) * address.heads + kvHead) * Dim : uint64_t(kvHead) * valueStride + uint64_t(v1) * Dim)
            : 0;
#pragma unroll
        for (int n = 0; n < cols / 8; ++n) {
            unsigned b[2] = {};
            if (v0 >= 0) b[0] = LoadKvPair<FP8>(address, value, vOff0 + offset + n * 8);
            if (v1 >= 0) b[1] = LoadKvPair<FP8>(address, value, vOff1 + offset + n * 8);
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b[0]) : "r"(b[0]));
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b[1]) : "r"(b[1]));
            Mma<T>(acc[n], a, b);
        }
    }
    if constexpr (QuantFp8 && FusedGate) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const int t = lane & 3;
        const int hb = warp >> 3;
        const int wInHb = warp & 7;
        float gVals[2][cols / 8][2];
        float wMax[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int localHead = group + h * 8;
            const bool active = (localHead < groups);
            float m = 0.0f;
            if (active) {
                const uint64_t headIdx = uint64_t(row) * heads + firstHead + localHead;
                const uint64_t gateBase = headIdx * uint64_t(gateHeadStride) + uint64_t(gateHeadOffset) + offset;
#pragma unroll
                for (int n = 0; n < cols / 8; ++n) {
                    const Vec2 g = *reinterpret_cast<const Vec2 *>(gate + gateBase + n * 8);
                    const float v0 = E::ToFloat(Qwen4AttentionGate(E::FromFloat(acc[n][2 * h]), E::Lo(g)));
                    const float v1 = E::ToFloat(Qwen4AttentionGate(E::FromFloat(acc[n][2 * h + 1]), E::Hi(g)));
                    gVals[h][n][0] = v0;
                    gVals[h][n][1] = v1;
                    m = fmaxf(m, fmaxf(fabsf(v0), fabsf(v1)));
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            wMax[h] = m;
        }
        __syncthreads();
        float *shMax = reinterpret_cast<float *>(storage);
        if (t == 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int localHead = group + h * 8;
                if (localHead < groups) {
                    shMax[(localHead * 2 + hb) * 8 + wInHb] = wMax[h];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int localHead = group + h * 8;
            if (localHead >= groups) continue;
            float maxAbs = 0.0f;
            const float *mPtr = shMax + (localHead * 2 + hb) * 8;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                maxAbs = fmaxf(maxAbs, mPtr[w]);
            }
            const float sc = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
            if (wInHb == 0 && t == 0) {
                scalesOut[size_t((firstHead + localHead) * 2 + hb) * rows + row] = sc;
            }
            const float invSc = 1.0f / sc;
            const uint64_t headIdx = uint64_t(row) * heads + firstHead + localHead;
            const uint64_t base = headIdx * Dim + offset;
#pragma unroll
            for (int n = 0; n < cols / 8; ++n) {
                uint16_t packed;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                    : "=h"(packed)
                    : "f"(gVals[h][n][1] * invSc), "f"(gVals[h][n][0] * invSc));
                *reinterpret_cast<uint16_t *>(quantOut + base + n * 8) = packed;
            }
        }
#endif
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int localHead = group + h * 8;
            if (localHead >= groups) continue;
            const uint64_t headIdx = uint64_t(row) * heads + firstHead + localHead;
            const uint64_t base = FusedGate
                ? headIdx * Dim + offset
                : (uint64_t(firstHead + localHead) * rows + row) * Dim + offset;
            const uint64_t gateBase = FusedGate
                ? headIdx * uint64_t(gateHeadStride) + uint64_t(gateHeadOffset) + offset
                : 0ULL;
#pragma unroll
            for (int n = 0; n < cols / 8; ++n) {
                const uint64_t dst = base + n * 8;
                if constexpr (FusedGate) {
                    const Vec2 g = *reinterpret_cast<const Vec2 *>(gate + gateBase + n * 8);
                    *reinterpret_cast<Vec2 *>(output + dst) = E::MakeVec2(
                        Qwen4AttentionGate(E::FromFloat(acc[n][2*h]), E::Lo(g)),
                        Qwen4AttentionGate(E::FromFloat(acc[n][2*h+1]), E::Hi(g)));
                } else {
                    *reinterpret_cast<Vec2 *>(output + dst) = E::Floats2Vec2(acc[n][2*h], acc[n][2*h+1]);
                }
            }
        }
    }
    if (work + gridDim.x < totalWork) {
        __syncthreads();
    }
    }
#endif
}

// SM80/SM120 multi-query union page-4 sparse FlashAttention (Bq=8, G=8 -> M=64, Bn=16, D=256).
// Loads each unioned 4-token KV block ONCE for all 8 queries x 8 Q-heads = 64 Q rows,
// using ldmatrix + mma.sync.m16n8k16, supporting both FP16 and FP8_E4M3 KV caches
// and optional fused Qwen4AttentionGate output. 45.5 KB SMEM -> 2 CTAs/SM = 512 threads/SM.
__device__ __forceinline__ int SwizzleCol8(int row, int col8) {
    return col8 ^ (row & 7);
}

template <bool FP8, bool FusedGate, typename T = half>
__global__ __launch_bounds__(256, 2) void UnionPage4Sm80(
        const T * __restrict__ query,
        const void * __restrict__ key,
        const void * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        const T * __restrict__ gate,
        T * __restrict__ output,
        int sequence, int heads, int keyLen, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride, float scale,
        Qwen4CacheAddress address, int gateHeadStride = 256, int gateHeadOffset = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g = blockIdx.x;
    const int kvHead = blockIdx.y;
    const int numActivePages = planCounts[g];
    if (numActivePages < 0) return;

    const int qStart = g * 8;
    const int activeQ = min(8, sequence - qStart);
    if (activeQ <= 0) return;
    const int firstHead = kvHead * 8;

    // Padded shKV[16][264] gives single-base-pointer immediate offsets for K/V ldmatrix (zero register bloat).
    // XOR-swizzled shQ[64][256] and shP[64][16] eliminate bank conflicts without padding.
    using E = PrefillElem<T>;
    using Vec2 = typename E::Vec2;
    __shared__ __align__(16) T shQ[64][256];             // 32,768 B
    __shared__ __align__(16) union {
        T kv[16][264];                                   // 8,448 B (16B aligned per row, 0 bank conflicts)
        float qkPartF32[2][64][16];                      // 8,192 B
        T outStage[64][32];                              // 4,096 B (epilogue only)
    } shBuf;
    __shared__ __align__(16) T shP[64][16];              // 2,048 B (XOR-swizzled)
    __shared__ float shAlpha[64];                        // 256 B (reused for shRowSum in epilogue)
    __shared__ uint32_t shOffK[2][16];                   // 128 B (token offset >> 8; D=256)
    __shared__ uint32_t shOffV[2][16];                   // 128 B
    __shared__ uint8_t shTokMask[2][16];                 // 32 B

    const int32_t *myPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *myMasks = planMasks + size_t(g) * maxPlanPages;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rTile = warp >> 1;      // 0..3
    const int kHalf = warp & 1;       // 0..1
    const int rBase = rTile * 16;     // 0, 16, 32, 48
    const int cBase = kHalf * 128;    // 0 or 128
    const int group = lane >> 2;      // 0..7
    const int pair = (lane & 3) * 2;  // 0, 2, 4, 6
    const int accR0 = rBase + group;
    const int accR1 = rBase + 8 + group;

    const int kvR0 = tid >> 5;        // 0..7
    const int kvR1 = kvR0 + 8;        // 8..15
    const int kvC = (tid & 31) << 3;  // 0, 8, ..., 248
    const bool page4Contig = (address.pageLen == 0) || ((address.pageLen & 3) == 0);
    const uint32_t tokStepRow = address.TokenMajorRows() ? uint32_t(address.heads) : 1u;

    // Load Q[64, 256] once into XOR-swizzled shQ[q*8 + h][col].
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = tid + s * 256;
        const int r = i >> 5;
        const int col8 = i & 31;
        const int c = col8 << 3;
        const int q = r >> 3;
        const int h = r & 7;
        uint4 qVec = (q < activeQ)
            ? *reinterpret_cast<const uint4 *>(
                  query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + c)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(&shQ[r][SwizzleCol8(r, col8) << 3]) = qVec;
    }

    auto loadTileMeta = [&](int pBase, int slot) {
        if (page4Contig) {
            if (tid < 4) {
                const int pIdx = pBase + tid;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const int tok0 = myPages[pIdx] * 4;
                    const uint32_t offK0 = static_cast<uint32_t>(address.Offset(false, kvHead, tok0, keyStride) >> 8);
                    const uint32_t offV0 = static_cast<uint32_t>(address.Offset(true, kvHead, tok0, valueStride) >> 8);
#pragma unroll
                    for (int si = 0; si < 4; ++si) {
                        shTokMask[slot][tid * 4 + si] = static_cast<uint8_t>((m4 >> (si * 8)) & 0xffu);
                        shOffK[slot][tid * 4 + si] = offK0 + uint32_t(si) * tokStepRow;
                        shOffV[slot][tid * 4 + si] = offV0 + uint32_t(si) * tokStepRow;
                    }
                } else {
#pragma unroll
                    for (int si = 0; si < 4; ++si) shTokMask[slot][tid * 4 + si] = 0;
                }
            }
        } else {
            if (tid < 16) {
                const int pi = tid >> 2;
                const int si = tid & 3;
                const int pIdx = pBase + pi;
                if (pIdx < numActivePages) {
                    const uint32_t m4 = myMasks[pIdx];
                    const uint8_t tm = static_cast<uint8_t>((m4 >> (si * 8)) & 0xffu);
                    shTokMask[slot][tid] = tm;
                    if (tm) {
                        const int tok = myPages[pIdx] * 4 + si;
                        shOffK[slot][tid] = static_cast<uint32_t>(address.Offset(false, kvHead, tok, keyStride) >> 8);
                        shOffV[slot][tid] = static_cast<uint32_t>(address.Offset(true, kvHead, tok, valueStride) >> 8);
                    }
                } else {
                    shTokMask[slot][tid] = 0;
                }
            }
        }
    };

    float accO[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        accO[j][0] = 0.0f; accO[j][1] = 0.0f; accO[j][2] = 0.0f; accO[j][3] = 0.0f;
    }

    const int myHalfWarp = tid >> 4;
    const int myCol16 = tid & 15;
    const int myQBit = myHalfWarp >> 1;
    const int pStoreCol = myCol16 ^ ((myHalfWarp & 1) << 3);
    constexpr float LOG2E = 1.4426950408889634f;
    const float scaleLog2 = scale * LOG2E;
    float rowMax[4] = {-1.0e38f, -1.0e38f, -1.0e38f, -1.0e38f};
    float rowSum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (numActivePages > 0) loadTileMeta(0, 0);
    __syncthreads();

    uint4 kReg0 = make_uint4(0, 0, 0, 0), kReg1 = make_uint4(0, 0, 0, 0);
    if (numActivePages > 0) {
        if (shTokMask[0][kvR0]) kReg0 = address.LoadVector8<FP8>(key, (uint64_t(shOffK[0][kvR0]) << 8) + kvC);
        if (shTokMask[0][kvR1]) kReg1 = address.LoadVector8<FP8>(key, (uint64_t(shOffK[0][kvR1]) << 8) + kvC);
    }

    const int qLdRow = rBase + (lane & 15);
    const int qLdCol8Off = lane >> 4;
    const int pLdCol8 = qLdCol8Off ^ ((qLdRow >> 2) & 1);
    const int kLdRow0 = lane & 7;
    const int kLdRow1 = 8 + kLdRow0;
    const int kLdColOff = ((lane >> 3) & 1) * 8;
    const int vLdRow = lane & 15;

    for (int pBase = 0, slot = 0; pBase < numActivePages; pBase += 4, slot ^= 1) {
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = kReg0;
        *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = kReg1;
        __syncthreads(); // Barrier 1: K ready in shKV

        const int nextPBase = pBase + 4;

        {
            float qc0[4] = {0.f, 0.f, 0.f, 0.f};
            float qc1[4] = {0.f, 0.f, 0.f, 0.f};
            const int qSwMask = qLdRow & 7;
            const int cBase8 = kHalf * 16;
#pragma unroll 2
            for (int d8 = 0; d8 < 16; d8 += 2) {
                unsigned qa[4], kb0[2], kb1[2];
                const int qCol = ((cBase8 + d8 + qLdCol8Off) ^ qSwMask) << 3;
                const int kCol = cBase + (d8 << 3) + kLdColOff;
                LdMatrixX4(qa, &shQ[qLdRow][qCol]);
                LdMatrixX2(kb0, &shBuf.kv[kLdRow0][kCol]);
                LdMatrixX2(kb1, &shBuf.kv[kLdRow1][kCol]);
                Mma<T>(qc0, qa, kb0);
                Mma<T>(qc1, qa, kb1);
            }
            uint4 vReg0 = shTokMask[slot][kvR0] ? address.LoadVector8<FP8>(value, (uint64_t(shOffV[slot][kvR0]) << 8) + kvC) : make_uint4(0, 0, 0, 0);
            uint4 vReg1 = shTokMask[slot][kvR1] ? address.LoadVector8<FP8>(value, (uint64_t(shOffV[slot][kvR1]) << 8) + kvC) : make_uint4(0, 0, 0, 0);
            if (nextPBase < numActivePages) loadTileMeta(nextPBase, slot ^ 1);
            __syncthreads();
            shBuf.qkPartF32[kHalf][accR0][pair + 0]     = qc0[0];
            shBuf.qkPartF32[kHalf][accR0][pair + 1]     = qc0[1];
            shBuf.qkPartF32[kHalf][accR1][pair + 0]     = qc0[2];
            shBuf.qkPartF32[kHalf][accR1][pair + 1]     = qc0[3];
            shBuf.qkPartF32[kHalf][accR0][8 + pair + 0] = qc1[0];
            shBuf.qkPartF32[kHalf][accR0][8 + pair + 1] = qc1[1];
            shBuf.qkPartF32[kHalf][accR1][8 + pair + 0] = qc1[2];
            shBuf.qkPartF32[kHalf][accR1][8 + pair + 1] = qc1[3];
            __syncthreads();

            const bool active = ((shTokMask[slot][myCol16] >> myQBit) & 1u) != 0u;
            const uint32_t halfBallot = __ballot_sync(0xffffffffu, active) >> (lane & 16);
            const bool anyAct = (halfBallot & 0xffffu) != 0u;
            const int r0 = myHalfWarp * 4;
            if (!anyAct) {
                if (myCol16 == 0) {
                    shAlpha[r0 + 0] = 1.0f; shAlpha[r0 + 1] = 1.0f;
                    shAlpha[r0 + 2] = 1.0f; shAlpha[r0 + 3] = 1.0f;
                }
                shP[r0 + 0][pStoreCol] = E::FromFloat(0.0f);
                shP[r0 + 1][pStoreCol] = E::FromFloat(0.0f);
                shP[r0 + 2][pStoreCol] = E::FromFloat(0.0f);
                shP[r0 + 3][pStoreCol] = E::FromFloat(0.0f);
            } else {
#pragma unroll
                for (int rg = 0; rg < 4; rg += 2) {
                    const float dot0 = shBuf.qkPartF32[0][r0 + rg + 0][myCol16] +
                                       shBuf.qkPartF32[1][r0 + rg + 0][myCol16];
                    const float dot1 = shBuf.qkPartF32[0][r0 + rg + 1][myCol16] +
                                       shBuf.qkPartF32[1][r0 + rg + 1][myCol16];
                    const float s0 = active ? (dot0 * scaleLog2) : -1.0e38f;
                    const float s1 = active ? (dot1 * scaleLog2) : -1.0e38f;
                    float tm0 = s0, tm1 = s1;
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1) {
                        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, d));
                        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, d));
                    }
                    const float nm0 = fmaxf(rowMax[rg + 0], tm0);
                    const float nm1 = fmaxf(rowMax[rg + 1], tm1);
                    const float al0 = (rowMax[rg + 0] <= -1.0e30f) ? 0.0f : exp2f(rowMax[rg + 0] - nm0);
                    const float al1 = (rowMax[rg + 1] <= -1.0e30f) ? 0.0f : exp2f(rowMax[rg + 1] - nm1);
                    const float p0 = active ? exp2f(s0 - nm0) : 0.0f;
                    const float p1 = active ? exp2f(s1 - nm1) : 0.0f;
                    float ts0 = p0, ts1 = p1;
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1) {
                        ts0 += __shfl_xor_sync(0xffffffffu, ts0, d);
                        ts1 += __shfl_xor_sync(0xffffffffu, ts1, d);
                    }
                    rowSum[rg + 0] = rowSum[rg + 0] * al0 + ts0;
                    rowSum[rg + 1] = rowSum[rg + 1] * al1 + ts1;
                    rowMax[rg + 0] = nm0;
                    rowMax[rg + 1] = nm1;
                    if (myCol16 == 0) {
                        shAlpha[r0 + rg + 0] = al0;
                        shAlpha[r0 + rg + 1] = al1;
                    }
                    shP[r0 + rg + 0][pStoreCol] = E::FromFloat(p0);
                    shP[r0 + rg + 1][pStoreCol] = E::FromFloat(p1);
                }
            }
            __syncthreads();
            *reinterpret_cast<uint4 *>(&shBuf.kv[kvR0][kvC]) = vReg0;
            *reinterpret_cast<uint4 *>(&shBuf.kv[kvR1][kvC]) = vReg1;
            if (nextPBase < numActivePages) {
                kReg0 = shTokMask[slot ^ 1][kvR0] ? address.LoadVector8<FP8>(key, (uint64_t(shOffK[slot ^ 1][kvR0]) << 8) + kvC) : make_uint4(0, 0, 0, 0);
                kReg1 = shTokMask[slot ^ 1][kvR1] ? address.LoadVector8<FP8>(key, (uint64_t(shOffK[slot ^ 1][kvR1]) << 8) + kvC) : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            const float a0 = shAlpha[accR0];
            const float a1 = shAlpha[accR1];
            unsigned pa[4];
            LdMatrixX4(pa, &shP[qLdRow][pLdCol8 << 3]);
            const T *vBasePtr = &shBuf.kv[vLdRow][cBase];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                accO[j][0] *= a0; accO[j][1] *= a0;
                accO[j][2] *= a1; accO[j][3] *= a1;
                unsigned vb[2];
                LdMatrixX2Trans(vb, vBasePtr + j * 8);
                Mma<T>(accO[j], pa, vb);
            }
            __syncthreads();
        }
    }

    // Epilogue: normalize accO[0..15] (reusing shAlpha for rowSum) and write coalesced uint4.
    if (myCol16 == 0) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            shAlpha[myHalfWarp * 4 + rr] = rowSum[rr];
        }
    }
    __syncthreads();

    const float inv0 = shAlpha[accR0] > 0.0f ? (1.0f / shAlpha[accR0]) : 0.0f;
    const float inv1 = shAlpha[accR1] > 0.0f ? (1.0f / shAlpha[accR1]) : 0.0f;
    const int outR = tid >> 2;        // 0..63
    const int outChunk = tid & 3;     // 0..3 -> 8 halfs each (0,8 for kHalf=0; 16,24 for kHalf=1)
    const int outQ = outR >> 3;       // 0..7
    const int outH = outR & 7;        // 0..7
    const int stageCol = outChunk * 8;
    const int halfBlock = (outChunk >> 1) * 128 + (outChunk & 1) * 8;

#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int j0 = pass * 2;
        const int j1 = j0 + 1;
        *reinterpret_cast<Vec2 *>(&shBuf.outStage[accR0][kHalf * 16 + pair]) =
            E::Floats2Vec2(accO[j0][0] * inv0, accO[j0][1] * inv0);
        *reinterpret_cast<Vec2 *>(&shBuf.outStage[accR1][kHalf * 16 + pair]) =
            E::Floats2Vec2(accO[j0][2] * inv1, accO[j0][3] * inv1);
        *reinterpret_cast<Vec2 *>(&shBuf.outStage[accR0][kHalf * 16 + 8 + pair]) =
            E::Floats2Vec2(accO[j1][0] * inv0, accO[j1][1] * inv0);
        *reinterpret_cast<Vec2 *>(&shBuf.outStage[accR1][kHalf * 16 + 8 + pair]) =
            E::Floats2Vec2(accO[j1][2] * inv1, accO[j1][3] * inv1);
        __syncthreads();
        if (outQ < activeQ) {
            const int col = halfBlock + pass * 16;
            const uint4 oVec = *reinterpret_cast<const uint4 *>(&shBuf.outStage[outR][stageCol]);
            if constexpr (FusedGate) {
                const uint64_t hIdx = uint64_t(qStart + outQ) * heads + firstHead + outH;
                const uint64_t dst = hIdx * 256 + col;
                const uint4 gVec = *reinterpret_cast<const uint4 *>(gate + hIdx * uint64_t(gateHeadStride) + uint64_t(gateHeadOffset) + col);
                const T *oH = reinterpret_cast<const T *>(&oVec);
                const T *gH = reinterpret_cast<const T *>(&gVec);
                uint4 res;
                T *rH = reinterpret_cast<T *>(&res);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    rH[k] = Qwen4AttentionGate(oH[k], gH[k]);
                }
                *reinterpret_cast<uint4 *>(output + dst) = res;
            } else {
                const uint64_t dst = (uint64_t(firstHead + outH) * sequence + (qStart + outQ)) * 256 + col;
                *reinterpret_cast<uint4 *>(output + dst) = oVec;
            }
        }
        __syncthreads();
    }
#endif
}

__device__ __forceinline__ void CpAsync16Cg(void *smemPtr, const void *gmemPtr, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    const int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmemPtr), "r"(bytes));
#endif
}

__device__ __forceinline__ void CpAsyncCommitGroup() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void CpAsyncWaitGroup() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void LdMatrixX4Trans(unsigned r[4], const void *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#endif
}

template <typename T = half>
__device__ __forceinline__ void MmaF32Full(float d[4], const unsigned a[4], unsigned b0, unsigned b1) {
    PrefillElem<T>::MmaFull(d, a, b0, b1);
}

// SM80/SM120 Full-D-in-registers FlashAttention-2 sparse UnionPage4 kernel:
// 4 warps (128 threads), M=64 (Bq=8 x G=8, 16 rows/warp), Bn=32 (8 page4 blocks), D=256.
// Eliminates cross-warp qkPartF32 & shP shared memory, reduces barriers 4x, overlaps V cp.async
// behind in-register online softmax, skips accO rescaling when alpha==1, and uses ldmatrix.x4.
// Exact 49,152 B static SMEM (2 CTAs/SM on SM120) with 0 local spills.
template <bool FP8, bool FusedGate, bool QuantFp8 = false, typename T = half, bool Pipeline = false>
__global__ __launch_bounds__(128, 2) void UnionPage4FullDSm80(
        const T * __restrict__ query,
        const void * __restrict__ key,
        const void * __restrict__ value,
        const int32_t * __restrict__ planPages,
        const uint32_t * __restrict__ planMasks,
        const int32_t * __restrict__ planCounts,
        const T * __restrict__ gate,
        T * __restrict__ output,
        int sequence, int heads, int keyLen, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride, float scale,
        Qwen4CacheAddress address, int gateHeadStride = 256, int gateHeadOffset = 0,
        uint8_t * __restrict__ quantOut = nullptr, float * __restrict__ scalesOut = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if __CUDA_ARCH__ == 1200
    constexpr bool warpPlan = FusedGate && std::is_same_v<T, half>;
#else
    constexpr bool warpPlan = Pipeline;
#endif
    // Longest-job-first scheduling on causal prefill avoids heavy tail waves.
    const int g = warpPlan ? ((gridDim.x - 1) - blockIdx.x) : blockIdx.x;
    const int kvHead = blockIdx.y;
    const int pageCount = planCounts[g];
    if (pageCount < 0) return;

    const int qStart = g * 8;
    const int activeQ = min(8, sequence - qStart);
    if (activeQ <= 0) return;
    const int firstHead = kvHead * 8;

    using E = PrefillElem<T>;
    using Vec2 = typename E::Vec2;
    __shared__ __align__(16) T shQ[64][256];        // 32,768 B (XOR-swizzled)
    __shared__ __align__(16) T shKV[32][256];       // 16,384 B (XOR-swizzled)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;                      // 0..3 (2 queries x 8 heads per warp)
    const int lane = tid & 31;
    const int group = lane >> 2;                    // 0..7 (Q-head within group)
    const int t = lane & 3;                         // 0..3 (pair index)
    const int pair = t * 2;
    const int rBase = warp * 16;
    const int qBit0 = warp * 2;
    const int qBit1 = warp * 2 + 1;

    // On SM89 put the two K128 halves of Q in separate 16 KiB regions.
    // Once the upper half is in registers, its region can be reused for V.
    auto qAt = [&](int r, int col8) {
        if constexpr (Pipeline) {
            return &shQ[(r >> 1) + (col8 >> 4) * 32][((r & 1) * 16 + (col8 & 15)) << 3];
        }
        return &shQ[r][col8 << 3];
    };
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int i = tid + s * 128;
        const int r = i >> 5;
        const int col8 = i & 31;
        const int q = r >> 3;
        const int h = r & 7;
        const uint4 qVec = (q < activeQ)
            ? *reinterpret_cast<const uint4 *>(
                  query + (uint64_t(firstHead + h) * sequence + (qStart + q)) * 256 + (col8 << 3))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(qAt(r, SwizzleCol8(r, col8))) = qVec;
    }

    float accO[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        accO[j][0] = 0.f; accO[j][1] = 0.f; accO[j][2] = 0.f; accO[j][3] = 0.f;
    }
    float rowMax0 = -1.0e38f, rowMax1 = -1.0e38f;
    float rowSum0 = 0.f, rowSum1 = 0.f;
    const float scaleLog2 = scale * 1.4426950408889634f;

    const int qLdRow = rBase + (lane & 15);
    const int qLdCol8Off = lane >> 4;
    const int qSwMask = qLdRow & 7;

    const int kLdRow01 = ((lane >> 4) << 3) + (lane & 7);
    const int kLdRow23 = 16 + kLdRow01;
    const int kLdCol8Off = (lane >> 3) & 1;
    const int kSwMask = kLdRow01 & 7;

    const int vLdRow = lane & 15;
    const int vLdCol8Off = lane >> 4;
    const int vSwMask = vLdRow & 7;

    const int kvRowOff = tid >> 5;                  // 0..3
    const int kvCol8 = tid & 31;                    // 0..31
    const int kvCol = kvCol8 << 3;

    const int32_t *gPages = planPages + size_t(g) * maxPlanPages;
    const uint32_t *gMasks = planMasks + size_t(g) * maxPlanPages;

    const bool fastPow2Paged = (address.keyPages != nullptr && address.pageLen > 0 &&
                                (address.pageLen & (address.pageLen - 1)) == 0);
    const int pageShift = fastPow2Paged ? (__ffs(address.pageLen) - 1) : 0;
    const int pageMask = address.pageLen - 1;
    const uint64_t headStridePaged = uint64_t(address.heads) * 256ULL;
    const uint64_t headOffPaged = uint64_t(kvHead) * 256ULL;

    auto resolveOff = [&](bool isVal, int tok) -> uint64_t {
        if (fastPow2Paged) {
            const int32_t *pages = isVal ? address.valuePages : address.keyPages;
            const uint64_t physTok = (uint64_t(pages[tok >> pageShift]) << pageShift) + uint64_t(tok & pageMask);
            return physTok * headStridePaged + headOffPaged;
        }
        return address.Offset(isVal, kvHead, tok, isVal ? valueStride : keyStride);
    };

    __syncthreads();

    // Eight lanes resolve independent union pages before the next QK iteration.
    struct LanePage { uint32_t mask; uint64_t key, value; bool valid; };
    auto readPage = [&](int base) {
        const bool inPlan = lane < 8 && base + lane < pageCount;
        const uint32_t mask = inPlan ? __ldg(gMasks + base + lane) : 0;
        const int pg = inPlan ? __ldg(gPages + base + lane) : -1;
        const int tok = pg < 0 || !(mask & (0xffu << (kvRowOff * 8))) ? -1 : pg * 4 + kvRowOff;
        const bool valid = static_cast<unsigned>(tok) < static_cast<unsigned>(keyLen);
        return LanePage{mask, valid ? resolveOff(false,tok) : 0, valid ? resolveOff(true,tok) : 0, valid};
    };
    if constexpr (warpPlan) {
        unsigned cachedQ[8][4];
        if constexpr (Pipeline) {
#pragma unroll
            for (int d = 0; d < 8; ++d)
                LdMatrixX4(cachedQ[d], qAt(qLdRow, (16 + d * 2 + qLdCol8Off) ^ qSwMask));
        }
        auto *shV = Pipeline ? shQ + 32 : shKV;
        const uint32_t warpBitMask = 0x03030303u << (warp * 2);
        auto stagePages = [&](bool isVal, int sStart, uint64_t laneOff, unsigned validPages) {
            const void *base = isVal ? value : key;
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                const int s = sStart + ds;
                const int r = s * 4 + kvRowOff;
                const bool valid = (validPages & (1u << s)) != 0;
                const uint64_t off = __shfl_sync(0xffffffffu, laneOff, s) + kvCol;
                T *dst = &(isVal ? shV : shKV)[r][SwizzleCol8(r, kvCol8) << 3];
                if constexpr (FP8) {
                    // Expand packed KV before publishing it to the MMA readers.
                    *reinterpret_cast<uint4 *>(dst) = valid ? address.LoadVector8<true>(base, off)
                                                            : make_uint4(0, 0, 0, 0);
                } else {
                    const T *src = static_cast<const T *>(base);
                    CpAsync16Cg(dst, valid ? src + off : src, valid);
                }
            }
            if constexpr (!FP8) CpAsyncCommitGroup();
        };
        LanePage current = readPage(0);
        if (pageCount > 0) {
            const unsigned v0 = __ballot_sync(0xffffffffu, current.valid);
            stagePages(false, 0, current.key, v0);
            stagePages(false, 4, current.key, v0);
        }
        for (int pBase = 0; pBase < pageCount; pBase += 8) {
            const uint32_t laneMask = current.mask;
            const uint64_t laneVal = current.value;
            const unsigned validPages = __ballot_sync(0xffffffffu, current.valid);
            const unsigned warpAct = __ballot_sync(0xffffffffu, (laneMask & warpBitMask) != 0u);
            const bool hasLo = (warpAct & 0x0fu) != 0u;
            const bool hasHi = (warpAct & 0xf0u) != 0u;

            float qk[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                qk[nt][0] = 0.f; qk[nt][1] = 0.f; qk[nt][2] = 0.f; qk[nt][3] = 0.f;
            }
            // Stage V while computing QK. Each wait and CTA barrier also
            // protects the previous tile from reuse by the next copy.
            if constexpr (Pipeline) CpAsyncWaitGroup<0>();
            else if constexpr (!FP8) CpAsyncWaitGroup<1>();
            __syncthreads();
            if constexpr (Pipeline) {
                stagePages(true, 0, laneVal, validPages);
                stagePages(true, 4, laneVal, validPages);
            }
            if (Pipeline || hasLo) {
                constexpr int Unroll = Pipeline ? 16 : 2;
#pragma unroll Unroll
                for (int d8 = 0; d8 < 32; d8 += 2) {
                    unsigned qa[4], kb01[4], kb23[4];
                    if (Pipeline && d8 >= 16) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) qa[j] = cachedQ[d8 / 2 - 8][j];
                    } else {
                        LdMatrixX4(qa, qAt(qLdRow, (d8 + qLdCol8Off) ^ qSwMask));
                    }
                    LdMatrixX4(kb01, &shKV[kLdRow01][((d8 + kLdCol8Off) ^ kSwMask) << 3]);
                    if constexpr (Pipeline)
                        LdMatrixX4(kb23, &shKV[kLdRow23][((d8 + kLdCol8Off) ^ kSwMask) << 3]);
                    MmaF32Full<T>(qk[0], qa, kb01[0], kb01[1]);
                    MmaF32Full<T>(qk[1], qa, kb01[2], kb01[3]);
                    if constexpr (Pipeline) {
                        MmaF32Full<T>(qk[2], qa, kb23[0], kb23[1]);
                        MmaF32Full<T>(qk[3], qa, kb23[2], kb23[3]);
                    }
                }
            }
            if constexpr (!Pipeline) {
                __syncthreads();
                stagePages(true, 0, laneVal, validPages);
                if constexpr (!FP8) CpAsyncWaitGroup<1>();
                __syncthreads();
                if (hasHi) {
#pragma unroll 2
                    for (int d8 = 0; d8 < 32; d8 += 2) {
                        unsigned qa[4], kb23[4];
                        LdMatrixX4(qa, &shQ[qLdRow][((d8 + qLdCol8Off) ^ qSwMask) << 3]);
                        LdMatrixX4(kb23, &shKV[kLdRow23][((d8 + kLdCol8Off) ^ kSwMask) << 3]);
                        MmaF32Full<T>(qk[2], qa, kb23[0], kb23[1]);
                        MmaF32Full<T>(qk[3], qa, kb23[2], kb23[3]);
                    }
                }
                __syncthreads();
                stagePages(true, 4, laneVal, validPages);
            }

            const bool hasNext = (pBase + 8 < pageCount);
            if (hasNext) current = readPage(pBase + 8);
            const unsigned nextValid = hasNext ? __ballot_sync(0xffffffffu, current.valid) : 0u;

            unsigned pa[2][4];
            bool any0 = false, any1 = false;
            if (Pipeline || hasLo || hasHi) {
                float s0[8], s1[8];
                float tm0 = -1.0e38f, tm1 = -1.0e38f;
                uint32_t m0Bits = 0u, m1Bits = 0u;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int pIdx = nt * 2 + (t >> 1);
                    const uint32_t pm = __shfl_sync(0xffffffffu, laneMask, pIdx);
                    const unsigned bits = pm >> ((t & 1) * 16 + qBit0);
                    const bool a00 = bits & 1u, a01 = bits & 256u;
                    const bool a10 = bits & 2u, a11 = bits & 512u;
                    if constexpr (!Pipeline) {
                        m0Bits |= (uint32_t(a00) << (nt * 2)) | (uint32_t(a01) << (nt * 2 + 1));
                        m1Bits |= (uint32_t(a10) << (nt * 2)) | (uint32_t(a11) << (nt * 2 + 1));
                    }
                    s0[nt * 2 + 0] = a00 ? (qk[nt][0] * scaleLog2) : -1.0e38f;
                    s0[nt * 2 + 1] = a01 ? (qk[nt][1] * scaleLog2) : -1.0e38f;
                    s1[nt * 2 + 0] = a10 ? (qk[nt][2] * scaleLog2) : -1.0e38f;
                    s1[nt * 2 + 1] = a11 ? (qk[nt][3] * scaleLog2) : -1.0e38f;
                    tm0 = fmaxf(tm0, fmaxf(s0[nt * 2 + 0], s0[nt * 2 + 1]));
                    tm1 = fmaxf(tm1, fmaxf(s1[nt * 2 + 0], s1[nt * 2 + 1]));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                any0 = (tm0 > -1.0e30f);
                any1 = (tm1 > -1.0e30f);
                const float nm0 = any0 ? fmaxf(rowMax0, tm0) : rowMax0;
                const float nm1 = any1 ? fmaxf(rowMax1, tm1) : rowMax1;
                const float al0 = (!any0) ? 1.0f : ((rowMax0 <= -1.0e30f) ? 0.0f : exp2f(rowMax0 - nm0));
                const float al1 = (!any1) ? 1.0f : ((rowMax1 <= -1.0e30f) ? 0.0f : exp2f(rowMax1 - nm1));

                // Masked scores underflow to zero. On an entirely masked
                // row subtract zero so that two sentinel values never cancel.
                const float shift0 = Pipeline && !any0 ? 0.f : nm0;
                const float shift1 = Pipeline && !any1 ? 0.f : nm1;
                float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float p00 = (Pipeline || (m0Bits & (1u << (nt * 2 + 0)))) ? exp2f(s0[nt * 2 + 0] - shift0) : 0.f;
                    const float p01 = (Pipeline || (m0Bits & (1u << (nt * 2 + 1)))) ? exp2f(s0[nt * 2 + 1] - shift0) : 0.f;
                    const float p10 = (Pipeline || (m1Bits & (1u << (nt * 2 + 0)))) ? exp2f(s1[nt * 2 + 0] - shift1) : 0.f;
                    const float p11 = (Pipeline || (m1Bits & (1u << (nt * 2 + 1)))) ? exp2f(s1[nt * 2 + 1] - shift1) : 0.f;
                    ts0 += p00 + p01;
                    ts1 += p10 + p11;
                    const Vec2 h0 = E::Floats2Vec2(p00, p01);
                    const Vec2 h1 = E::Floats2Vec2(p10, p11);
                    pa[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const unsigned *>(&h0);
                    pa[nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const unsigned *>(&h1);
                }
                ts0 += __shfl_xor_sync(0xffffffffu, ts0, 1);
                ts0 += __shfl_xor_sync(0xffffffffu, ts0, 2);
                ts1 += __shfl_xor_sync(0xffffffffu, ts1, 1);
                ts1 += __shfl_xor_sync(0xffffffffu, ts1, 2);
                rowSum0 = rowSum0 * al0 + ts0;
                rowSum1 = rowSum1 * al1 + ts1;
                rowMax0 = nm0;
                rowMax1 = nm1;
                if (al0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 32; ++j) { accO[j][0] *= al0; accO[j][1] *= al0; }
                }
                if (al1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 32; ++j) { accO[j][2] *= al1; accO[j][3] *= al1; }
                }
            }

            if constexpr (Pipeline) CpAsyncWaitGroup<0>();
            else if constexpr (!FP8) CpAsyncWaitGroup<1>();
            __syncthreads();
            if (Pipeline && hasNext) {
                stagePages(false, 0, current.key, nextValid);
                stagePages(false, 4, current.key, nextValid);
            }
            if (Pipeline || ((any0 || any1) && hasLo)) {
                const int vr = vLdRow;
                unsigned vbCur[4];
                LdMatrixX4Trans(vbCur, &shV[vr][(vLdCol8Off ^ vSwMask) << 3]);
#pragma unroll
                for (int j = 0; j < 32; j += 2) {
                    unsigned vbNext[4];
                    if (j + 2 < 32) {
                        LdMatrixX4Trans(vbNext, &shV[vr][(((j + 2) + vLdCol8Off) ^ vSwMask) << 3]);
                    }
                    MmaF32Full<T>(accO[j + 0], pa[0], vbCur[0], vbCur[1]);
                    MmaF32Full<T>(accO[j + 1], pa[0], vbCur[2], vbCur[3]);
                    if (j + 2 < 32) {
                        vbCur[0] = vbNext[0]; vbCur[1] = vbNext[1];
                        vbCur[2] = vbNext[2]; vbCur[3] = vbNext[3];
                    }
                }
            }
            if constexpr (!Pipeline) {
                __syncthreads();
                if (hasNext) {
                    stagePages(false, 0, current.key, nextValid);
                    if constexpr (!FP8) CpAsyncWaitGroup<1>();
                } else if constexpr (!FP8) {
                    CpAsyncWaitGroup<0>();
                }
                __syncthreads();
            }
            if (Pipeline || ((any0 || any1) && hasHi)) {
                const int vr = 16 + vLdRow;
                unsigned vbCur[4];
                LdMatrixX4Trans(vbCur, &shV[vr][(vLdCol8Off ^ vSwMask) << 3]);
#pragma unroll
                for (int j = 0; j < 32; j += 2) {
                    unsigned vbNext[4];
                    if (j + 2 < 32) {
                        LdMatrixX4Trans(vbNext, &shV[vr][(((j + 2) + vLdCol8Off) ^ vSwMask) << 3]);
                    }
                    MmaF32Full<T>(accO[j + 0], pa[1], vbCur[0], vbCur[1]);
                    MmaF32Full<T>(accO[j + 1], pa[1], vbCur[2], vbCur[3]);
                    if (j + 2 < 32) {
                        vbCur[0] = vbNext[0]; vbCur[1] = vbNext[1];
                        vbCur[2] = vbNext[2]; vbCur[3] = vbNext[3];
                    }
                }
            }
            if constexpr (!Pipeline) {
                __syncthreads();
                if (hasNext) stagePages(false, 4, current.key, nextValid);
            }
        }
    } else {
        for (int pBase = 0; pBase < pageCount; pBase += 8) {
            int tokIds[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int r = s * 4 + kvRowOff;
                const bool inPlan = pBase + s < pageCount;
                const uint32_t mask = inPlan ? __ldg(gMasks + pBase + s) : 0;
                const int page = inPlan ? __ldg(gPages + pBase + s) : -1;
                const int tok = page < 0 || !(mask & (0xffu << (kvRowOff * 8))) ? -1 : page * 4 + kvRowOff;
                tokIds[s] = tok;
                const bool valid = unsigned(tok) < unsigned(keyLen);
                const uint64_t kOff = valid ? resolveOff(false, tok) + kvCol : 0;
                if constexpr (FP8) {
                    const uint4 kVec = valid ? address.LoadVector8<true>(key, kOff) : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&shKV[r][SwizzleCol8(r, kvCol8) << 3]) = kVec;
                } else {
                    const T *kPtr = valid ? (static_cast<const T *>(key) + kOff)
                                          : static_cast<const T *>(key);
                    CpAsync16Cg(&shKV[r][SwizzleCol8(r, kvCol8) << 3], kPtr, valid);
                }
            }
            if constexpr (!FP8) {
                CpAsyncCommitGroup();
                CpAsyncWaitGroup<0>();
            }
            __syncthreads();

            auto lookupValue = [&](int s, bool &valid) -> uint64_t {
                const int tok = tokIds[s];
                valid = unsigned(tok) < unsigned(keyLen);
                return valid ? resolveOff(true, tok) + kvCol : 0;
            };
            float qk[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                qk[nt][0] = 0.f; qk[nt][1] = 0.f; qk[nt][2] = 0.f; qk[nt][3] = 0.f;
            }
#pragma unroll 2
            for (int d8 = 0; d8 < 32; d8 += 2) {
                unsigned qa[4], kb01[4], kb23[4];
                LdMatrixX4(qa, &shQ[qLdRow][((d8 + qLdCol8Off) ^ qSwMask) << 3]);
                LdMatrixX4(kb01, &shKV[kLdRow01][((d8 + kLdCol8Off) ^ kSwMask) << 3]);
                LdMatrixX4(kb23, &shKV[kLdRow23][((d8 + kLdCol8Off) ^ kSwMask) << 3]);
                MmaF32Full<T>(qk[0], qa, kb01[0], kb01[1]);
                MmaF32Full<T>(qk[1], qa, kb01[2], kb01[3]);
                MmaF32Full<T>(qk[2], qa, kb23[0], kb23[1]);
                MmaF32Full<T>(qk[3], qa, kb23[2], kb23[3]);
            }

            if constexpr (!FP8) {
                __syncthreads();
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int r = s * 4 + kvRowOff;
                    bool valid;
                    const uint64_t vOff = lookupValue(s, valid);
                    const T *vPtr = valid ? (static_cast<const T *>(value) + vOff)
                                          : static_cast<const T *>(value);
                    CpAsync16Cg(&shKV[r][SwizzleCol8(r, kvCol8) << 3], vPtr, valid);
                }
                CpAsyncCommitGroup();
            }

            float s0[8], s1[8];
            float tm0 = -1.0e38f, tm1 = -1.0e38f;
            uint32_t m0Bits = 0u, m1Bits = 0u;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int pIdx = nt * 2 + (t >> 1);
                const uint32_t pm = pBase + pIdx < pageCount ? __ldg(gMasks + pBase + pIdx) : 0u;
                const int shift0 = (t & 1) * 16;
                const uint8_t mk0 = static_cast<uint8_t>((pm >> shift0) & 0xffu);
                const uint8_t mk1 = static_cast<uint8_t>((pm >> (shift0 + 8)) & 0xffu);
                const bool a00 = ((mk0 >> qBit0) & 1u) != 0u;
                const bool a01 = ((mk1 >> qBit0) & 1u) != 0u;
                const bool a10 = ((mk0 >> qBit1) & 1u) != 0u;
                const bool a11 = ((mk1 >> qBit1) & 1u) != 0u;
                m0Bits |= (uint32_t(a00) << (nt * 2)) | (uint32_t(a01) << (nt * 2 + 1));
                m1Bits |= (uint32_t(a10) << (nt * 2)) | (uint32_t(a11) << (nt * 2 + 1));
                s0[nt * 2 + 0] = a00 ? (qk[nt][0] * scaleLog2) : -1.0e38f;
                s0[nt * 2 + 1] = a01 ? (qk[nt][1] * scaleLog2) : -1.0e38f;
                s1[nt * 2 + 0] = a10 ? (qk[nt][2] * scaleLog2) : -1.0e38f;
                s1[nt * 2 + 1] = a11 ? (qk[nt][3] * scaleLog2) : -1.0e38f;
                tm0 = fmaxf(tm0, fmaxf(s0[nt * 2 + 0], s0[nt * 2 + 1]));
                tm1 = fmaxf(tm1, fmaxf(s1[nt * 2 + 0], s1[nt * 2 + 1]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const bool any0 = (tm0 > -1.0e30f);
            const bool any1 = (tm1 > -1.0e30f);
            const float nm0 = any0 ? fmaxf(rowMax0, tm0) : rowMax0;
            const float nm1 = any1 ? fmaxf(rowMax1, tm1) : rowMax1;
            const float al0 = (!any0) ? 1.0f : ((rowMax0 <= -1.0e30f) ? 0.0f : exp2f(rowMax0 - nm0));
            const float al1 = (!any1) ? 1.0f : ((rowMax1 <= -1.0e30f) ? 0.0f : exp2f(rowMax1 - nm1));

            unsigned pa[2][4];
            float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float p00 = (m0Bits & (1u << (nt * 2 + 0))) ? exp2f(s0[nt * 2 + 0] - nm0) : 0.f;
                const float p01 = (m0Bits & (1u << (nt * 2 + 1))) ? exp2f(s0[nt * 2 + 1] - nm0) : 0.f;
                const float p10 = (m1Bits & (1u << (nt * 2 + 0))) ? exp2f(s1[nt * 2 + 0] - nm1) : 0.f;
                const float p11 = (m1Bits & (1u << (nt * 2 + 1))) ? exp2f(s1[nt * 2 + 1] - nm1) : 0.f;
                ts0 += p00 + p01;
                ts1 += p10 + p11;
                const Vec2 h0 = E::Floats2Vec2(p00, p01);
                const Vec2 h1 = E::Floats2Vec2(p10, p11);
                pa[nt >> 1][(nt & 1) * 2 + 0] = *reinterpret_cast<const unsigned *>(&h0);
                pa[nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const unsigned *>(&h1);
            }
            ts0 += __shfl_xor_sync(0xffffffffu, ts0, 1);
            ts0 += __shfl_xor_sync(0xffffffffu, ts0, 2);
            ts1 += __shfl_xor_sync(0xffffffffu, ts1, 1);
            ts1 += __shfl_xor_sync(0xffffffffu, ts1, 2);
            rowSum0 = rowSum0 * al0 + ts0;
            rowSum1 = rowSum1 * al1 + ts1;
            rowMax0 = nm0;
            rowMax1 = nm1;

            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { accO[j][0] *= al0; accO[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 32; ++j) { accO[j][2] *= al1; accO[j][3] *= al1; }
            }

            if constexpr (FP8) {
                __syncthreads();
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int r = s * 4 + kvRowOff;
                    bool valid;
                    const uint64_t vOff = lookupValue(s, valid);
                    const uint4 vVec = valid ? address.LoadVector8<true>(value, vOff) : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&shKV[r][SwizzleCol8(r, kvCol8) << 3]) = vVec;
                }
                __syncthreads();
            } else {
                CpAsyncWaitGroup<0>();
                __syncthreads();
            }

            if (any0 || any1) {
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int vr = kp * 16 + vLdRow;
#pragma unroll
                    for (int j = 0; j < 32; j += 2) {
                        unsigned vb[4];
                        LdMatrixX4Trans(vb, &shKV[vr][((j + vLdCol8Off) ^ vSwMask) << 3]);
                        MmaF32Full<T>(accO[j + 0], pa[kp], vb[0], vb[1]);
                        MmaF32Full<T>(accO[j + 1], pa[kp], vb[2], vb[3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const float inv0 = (rowSum0 > 0.f) ? (1.f / rowSum0) : 0.f;
    const float inv1 = (rowSum1 > 0.f) ? (1.f / rowSum1) : 0.f;
    if constexpr (QuantFp8 && FusedGate) {
        if (pageCount == 0) __syncthreads();
    }
    auto writeRow = [&](int qBit, float inv, int idxOff) {
        if (qBit >= activeQ) return;
        const uint64_t hIdx = uint64_t(qStart + qBit) * heads + firstHead + group;
        const T *gRow = FusedGate ? (gate + hIdx * uint64_t(gateHeadStride) + uint64_t(gateHeadOffset)) : nullptr;
        if constexpr (QuantFp8 && FusedGate) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            uint8_t *shOut = reinterpret_cast<uint8_t *>(shQ);
            uint8_t *shRow = shOut + (qBit * 8 + group) * 256;
#pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                const int jBase = hb * 16;
                float maxAbs = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) {
                    const int j = jBase + jj;
                    const int col = j * 8 + pair;
                    const Vec2 oVal = E::Floats2Vec2(accO[j][idxOff + 0] * inv, accO[j][idxOff + 1] * inv);
                    const Vec2 gVal = *reinterpret_cast<const Vec2 *>(gRow + col);
                    const float v0 = E::ToFloat(Qwen4AttentionGate(E::Lo(oVal), E::Lo(gVal)));
                    const float v1 = E::ToFloat(Qwen4AttentionGate(E::Hi(oVal), E::Hi(gVal)));
                    accO[j][idxOff + 0] = v0;
                    accO[j][idxOff + 1] = v1;
                    maxAbs = fmaxf(maxAbs, fmaxf(fabsf(v0), fabsf(v1)));
                }
                maxAbs = fmaxf(maxAbs, __shfl_xor_sync(0xffffffffu, maxAbs, 1));
                maxAbs = fmaxf(maxAbs, __shfl_xor_sync(0xffffffffu, maxAbs, 2));
                const float sc = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
                if (t == 0) {
                    scalesOut[size_t((firstHead + group) * 2 + hb) * sequence + (qStart + qBit)] = sc;
                }
                const float invSc = 1.0f / sc;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) {
                    const int j = jBase + jj;
                    const int col = j * 8 + pair;
                    uint16_t packed;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                        : "=h"(packed)
                        : "f"(accO[j][idxOff + 1] * invSc), "f"(accO[j][idxOff + 0] * invSc));
                    *reinterpret_cast<uint16_t *>(shRow + col) = packed;
                }
            }
            __syncwarp();
            uint4 *shOut4 = reinterpret_cast<uint4 *>(shOut + (qBit * 8) * 256);
            uint4 *gOut4 = reinterpret_cast<uint4 *>(
                quantOut + (uint64_t(qStart + qBit) * heads + firstHead) * 256ULL);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                gOut4[i * 32 + lane] = shOut4[i * 32 + lane];
            }
#endif
            return;
        }
        const uint64_t rowBase = FusedGate
            ? hIdx * 256ULL
            : (uint64_t(firstHead + group) * sequence + (qStart + qBit)) * 256ULL;
        T *dst = output + rowBase;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int col = j * 8 + pair;
            const Vec2 oVal = E::Floats2Vec2(accO[j][idxOff + 0] * inv, accO[j][idxOff + 1] * inv);
            if constexpr (FusedGate) {
                const Vec2 gVal = *reinterpret_cast<const Vec2 *>(gRow + col);
                *reinterpret_cast<Vec2 *>(dst + col) = E::MakeVec2(
                    Qwen4AttentionGate(E::Lo(oVal), E::Lo(gVal)),
                    Qwen4AttentionGate(E::Hi(oVal), E::Hi(gVal)));
            } else {
                *reinterpret_cast<Vec2 *>(dst + col) = oVal;
            }
        }
    };
    writeRow(qBit0, inv0, 0);
    writeRow(qBit1, inv1, 2);
#endif
}

template <bool FP8, bool FusedGate, typename T = half>
static void LaunchUnionPrefill(const T *query, const void *key, const void *value,
        const int *indices, const T *gate, T *output,
        const int32_t *planPages, const uint32_t *planMasks, const int32_t *planCounts,
        int rows, int heads, int kvHeads, int groups, int keyLength, int width, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride, float scale, Qwen4CacheAddress address, size_t fallbackShared,
        int gateHeadStride = 256, int gateHeadOffset = 0,
        const int32_t *overflowGroups = nullptr, const int32_t *overflowCount = nullptr) {
    const dim3 grid((rows + 7) / 8, kvHeads);
    if ((FusedGate || !FP8) && !address.residentSlots) {
        auto launch = [&](auto pipeline) {
            UnionPage4FullDSm80<FP8, FusedGate, false, T, decltype(pipeline)::value>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                    query, key, value, planPages, planMasks, planCounts, gate, output,
                    rows, heads, keyLength, maxPlanPages, keyStride, valueStride, scale, address, gateHeadStride, gateHeadOffset);
        };
        if constexpr (!FP8 && FusedGate && std::is_same_v<T, half>) {
            const bool pipeline = rows == 8192 && heads == 16 && kvHeads == 2 &&
                                  FastllmCudaRuntimeArch() == 89;
            if (pipeline) launch(std::true_type{});
            else launch(std::false_type{});
        } else launch(std::false_type{});
    } else {
        UnionPage4Sm80<FP8, FusedGate, T><<<grid, 256, 0, cudaStreamPerThread>>>(
            query, key, value, planPages, planMasks, planCounts, gate, output,
            rows, heads, keyLength, maxPlanPages, keyStride, valueStride, scale, address, gateHeadStride, gateHeadOffset);
    }
    // A negative plan count leaves that query group to the per-row kernel.
    // When overflowGroups/overflowCount are provided, use a compact persistent grid so the common
    // zero-overflow case exits in a single wave instead of launching rows * kvHeads no-op CTAs.
    const int fallbackGridX = overflowCount
        ? std::max(1, std::min(rows, std::max(1, 110 / std::max(1, kvHeads))))
        : rows;
    PagedGated<FP8, FusedGate, false, T><<<dim3(fallbackGridX, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
        query, key, value, indices, gate, output, rows, heads, groups, keyLength, width,
        keyStride, valueStride, scale, address, planCounts, gateHeadStride, gateHeadOffset,
        overflowGroups, overflowCount);
}

template <bool FP8>
static void LaunchUnionPrefillQuantFp8(const half *query, const void *key, const void *value,
        const int *indices, const half *gate, uint8_t *quantOut, float *scalesOut,
        const int32_t *planPages, const uint32_t *planMasks, const int32_t *planCounts,
        int rows, int heads, int kvHeads, int groups, int keyLength, int width, int maxPlanPages,
        uint64_t keyStride, uint64_t valueStride, float scale, Qwen4CacheAddress address, size_t fallbackShared,
        int gateHeadStride, int gateHeadOffset,
        const int32_t *overflowGroups, const int32_t *overflowCount) {
    const dim3 grid((rows + 7) / 8, kvHeads);
    UnionPage4FullDSm80<FP8, true, true, half><<<grid, 128, 0, cudaStreamPerThread>>>(
        query, key, value, planPages, planMasks, planCounts, gate, static_cast<half *>(nullptr),
        rows, heads, keyLength, maxPlanPages, keyStride, valueStride, scale, address,
        gateHeadStride, gateHeadOffset, quantOut, scalesOut);
    const int fallbackGridX = std::max(1, std::min(rows, std::max(1, 110 / std::max(1, kvHeads))));
    PagedGated<FP8, true, true, half><<<dim3(fallbackGridX, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
        query, key, value, indices, gate, nullptr, rows, heads, groups, keyLength, width,
        keyStride, valueStride, scale, address, planCounts, gateHeadStride, gateHeadOffset,
        overflowGroups, overflowCount, quantOut, scalesOut);
}

} // namespace qwen4_prefill
