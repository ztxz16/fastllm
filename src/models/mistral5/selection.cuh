#pragma once
#include "kernels.cuh"
#include "storage.cuh"

namespace fastllm::mistral5 {

// The greedy draft reads the same int8 prefix as before. Only the target
// filter reads the five-bit suffix. Activation planes follow both regions.
__host__ __device__ constexpr int headCodeWords(int rows, int dense = DraftCommon) {
    int prefix = rows < dense ? rows : dense;
    return prefix * (Hidden / 4) + (rows - prefix) * (Hidden * 5 / 32);
}

// Eliminate rows that cannot reach the requested top k. All contenders,
// including ties, use the original dot product. Never filter exported
// logits, unbounded sampling distributions or MTP proposals.
struct HeadBounds {
    static constexpr int Rows = MaxDecodeBatch, Stripes = 256, MaxK = 32;
    static constexpr int GroupWords = 32 * 16 * 5 / 32; // 16 five-bit codes per lane.
    static constexpr int Words = headCodeWords(Vocab) + 2 * Rows * (Hidden / 4);
    static constexpr size_t Bytes = size_t(Words) * sizeof(int) +
                                    size_t(Vocab + Rows) * sizeof(float4) +
                                    Rows * Stripes * sizeof(unsigned) + size_t(Vocab) * Hidden / 256 * sizeof(unsigned);
    bool tiled = false;
    int *codes = nullptr;
    float4 *stats = nullptr;
    unsigned *best = nullptr;
    uint2 *delta = nullptr;
    unsigned *starts = nullptr;
    // Three aligned words cover up to eight consecutive exception
    // bytes at any alignment, including the last or an empty group.
    static constexpr unsigned Padding = 12;
    unsigned char *high = nullptr;
    void init(Storage &gpu, VocabHead &head);
};

// Each lane packs 16 magnitudes as four-bit selectors, followed by
// one sign bit per value. Use finer spacing around zero where most
// weights fall. The error bound uses the actual decoded integer.
__host__ __device__ constexpr int headLevel(int i) {
    constexpr int levels[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 25, 32, 40};
    return levels[i];
}

__device__ constexpr unsigned levelBytes(int i) {
    return headLevel(i) | (headLevel(i + 1) << 8) | (headLevel(i + 2) << 16) | (headLevel(i + 3) << 24);
}

__device__ inline int encodeMagnitude(float x, int &q) {
    int index = 0;
    q = 0;
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        if (fabsf(x) > .5f * (headLevel(i - 1) + headLevel(i))) {
            index = i;
            q = headLevel(i);
        }
    }
    if (x < 0) q = -q;
    return index | (q < 0 ? 16 : 0);
}

__device__ inline void storeCodes5(unsigned *p, uint4 v, int lane) {
    unsigned signs = 0;
    auto pack = [&](unsigned x, int shift) {
        unsigned n = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            n |= ((x >> (8 * j)) & 15) << (4 * j);
            signs |= ((x >> (8 * j + 4)) & 1) << (shift + j);
        }
        return n;
    };
    unsigned a = pack(v.x, 0), b = pack(v.y, 4), c = pack(v.z, 8), d = pack(v.w, 12);
    reinterpret_cast<uint2 *>(p)[lane] = make_uint2(a | (b << 16), c | (d << 16));
    reinterpret_cast<unsigned short *>(p + 64)[lane] = signs;
}

__device__ inline int decodeCodes5(unsigned n, unsigned signs) {
    unsigned lo = __byte_perm(levelBytes(0), levelBytes(4), n);
    unsigned hi = __byte_perm(levelBytes(8), levelBytes(12), n);
    // Generic PRMT sign-replicates for selectors 8..15, mapping
    // each nibble to 1 (low table) or 0 (high table).
    unsigned low;
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(low) : "r"(0x01010101), "r"(n));
    unsigned mask = low * 255;
    unsigned q = (lo & mask) | (hi & ~mask);
    // Spread the four sign bits to byte lanes. Zero has no sign.
    unsigned neg = (((signs & 15) * 0x10204080u) >> 7) & 0x01010101;
    return (q ^ (neg * 255)) + neg;
}

__device__ inline int4 loadCodes5(const unsigned *p, int lane) {
    uint2 codes = reinterpret_cast<const uint2 *>(p)[lane];
    unsigned signs = reinterpret_cast<const unsigned short *>(p + 64)[lane];
    return make_int4(decodeCodes5(codes.x, signs), decodeCodes5(codes.x >> 16, signs >> 4),
                     decodeCodes5(codes.y, signs >> 8), decodeCodes5(codes.y >> 16, signs >> 12));
}

// For v and its integer approximation u, store the scale, an upper
// estimate of max(||v||, ||u||) and a padded estimate of ||v-u||.
// Use the same procedure for the head and each final hidden vector.
template<int Dense = DraftCommon>
__global__ void BoundVectors(const BF *src, HeadBounds b, int offset) {
    static_assert(Hidden == 3072);
    constexpr int Threads = 256, Items = Hidden / Threads;
    int row = blockIdx.x, t = threadIdx.x;
    __shared__ float maxima[Threads / 32];
    float x[Items], m = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        x[i] = float(src[row * Hidden + t + Threads * i]);
        m = isfinite(x[i]) ? fmaxf(m, fabsf(x[i])) : CUDART_INF_F;
    }
    m = warpMax(m);
    if (!(t & 31)) maxima[t / 32] = m;
    __syncthreads();
    m = warpMax((t & 31) < Threads / 32 ? maxima[t & 31] : 0.f);
    // Outside this range use an unbounded interval. No integer cast of a
    // NaN or an infinity, and no dependence on denormal handling.
    bool invalid = m < 1.e-12f || m > 1.e12f;
    bool narrow = !offset && row >= Dense;
    float scale = invalid ? 1.f : m / (narrow ? float(headLevel(15)) : 127.f);
    float inv = 1.f / scale, norm = 0, error = 0;
    __shared__ uint4 codes[Hidden / 16];
    const bool tile = b.tiled && !offset;
    auto *dst = (narrow || tile) ? reinterpret_cast<signed char *>(codes)
                       : reinterpret_cast<signed char *>(b.codes + headCodeWords(offset, Dense)) + row * Hidden;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        float value = invalid ? 0.f : x[i] * inv;
        int q = __float2int_rn(value);
        int stored = narrow ? encodeMagnitude(value, q) : q;
        dst[t + Threads * i] = static_cast<signed char>(stored);
        // A second plane for the few activation rows tightens the bound
        // without reading any additional vocabulary weights. Both codes
        // combine exactly in FP32 before evaluating the residual.
        float code = q;
        if (offset) {
            float residual = fmaf(-float(q), scale, x[i]);
            int lo = invalid ? 0 : __float2int_rn(residual * (inv * 128));
            dst[t + Threads * i + gridDim.x * Hidden] = static_cast<signed char>(lo);
            code += lo * (1.f / 128);
        }
        float y = code * scale;
        float d = fmaf(code, scale, -x[i]);
        norm += fmaxf(x[i] * x[i], y * y);
        error += d * d;
    }
    if (narrow || tile) {
        __syncthreads();
        if (t < Hidden / 16) {
            // Interleave eight weights over 64 consecutive hidden values
            // for one warp-wide load per integer MMA operand.
            int block = tile ? t / 4 : t / 32;
            int lane = tile ? (row % 8) * 4 + t % 4 : t % 32;
            auto *p = reinterpret_cast<unsigned *>(b.codes) + headCodeWords(tile ? row & ~7 : row, Dense);
            if (narrow) storeCodes5(p + block * HeadBounds::GroupWords, codes[t], lane);
            else reinterpret_cast<uint4 *>(p)[block * 32 + lane] = codes[t];
        }
    }
    norm = sqrtf(blockSum(norm));
    error = sqrtf(blockSum(error));
    // 96 serial FP32 FMAs and five butterfly adds in dot<Hidden> give
    // gamma(101) < 6.1e-6. Reserve 5e-5 per vector for dot rounding,
    // reductions and scaling, plus 0.1% on the residual norms.
    if (!t) b.stats[offset + row] = make_float4(scale, norm,
        invalid ? CUDART_INF_F : error * 1.001f + norm * 5.e-5f, 0);
}

__device__ inline int dotBytes(int4 w, int4 x, int sum) {
    sum = __dp4a(w.x, x.x, sum);
    sum = __dp4a(w.y, x.y, sum);
    sum = __dp4a(w.z, x.z, sum);
    return __dp4a(w.w, x.w, sum);
}

__device__ inline int warpIntegerSum(int x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffff, x);
#else
    for (int d = 16; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
#endif
}

// Store the vocabulary once, split into integer codes and a lossless
// remainder. For q != 0 the BF16 bit pattern is near BF16(q * scale).
// For q == 0 even the sign and exponent are unknown. Store its high
// byte in a side stream, with one start offset per 256 weights.
template<int Dense>
__device__ inline uint2 headCodes(HeadBounds b, int row, int first) {
    int t = first / 16;
    int block = b.tiled ? t / 4 : t / 32;
    int lane = b.tiled ? (row % 8) * 4 + t % 4 : t % 32;
    auto *base = reinterpret_cast<const unsigned *>(b.codes) + headCodeWords(b.tiled ? row & ~7 : row, Dense);
    if (row >= Dense) {
        int4 v = loadCodes5(base + block * HeadBounds::GroupWords, lane);
        return (first & 8) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
    }
    return reinterpret_cast<const uint2 *>(base)[(block * 32 + lane) * 2 + ((first / 8) % 2)];
}

__device__ inline int zeroBytes(uint2 code) {
    return (__popc(__vcmpeq4(code.x, 0)) + __popc(__vcmpeq4(code.y, 0))) / 8;
}

__device__ inline int zeroPrefix(uint2 code) {
    int count = zeroBytes(code);
    int sum = count, lane = threadIdx.x % 32;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += x;
    }
    return sum - count;
}

template<int Dense, bool Size>
__global__ void PackRemainder(HeadBounds b, const BF *weights, unsigned *total) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / (Hidden / 8), first = tid * 8 % Hidden;
    uint2 code = headCodes<Dense>(b, row, first);
    if constexpr (Size) {
        int count = warpIntegerSum(zeroBytes(code));
        if (!(tid % 32)) b.starts[tid / 32] = atomicAdd(total, count);
    } else {
        unsigned at = b.starts[tid / 32] + zeroPrefix(code);
        Vec8 x = reinterpret_cast<const Vec8 *>(weights)[tid];
        uint2 residual;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = reinterpret_cast<signed char *>(&code)[k];
            unsigned bits = __bfloat16_as_ushort(x.a[k]);
            int center = __bfloat16_as_ushort(BF(float(q) * b.stats[row].x));
            reinterpret_cast<unsigned char *>(&residual)[k] = bits - center;
            if (!q) b.high[at++] = bits >> 8;
        }
        b.delta[tid] = residual;
    }
}

template<int Dense>
__device__ inline Vec8 headValues(HeadBounds b, int row, int first) {
    int i = row * (Hidden / 8) + first / 8;
    uint2 code = headCodes<Dense>(b, row, first);
    uint2 residual = b.delta[i];
    unsigned at = b.starts[i / 32] + zeroPrefix(code);
    auto *p = reinterpret_cast<const unsigned *>(b.high + (at & ~3u));
    unsigned shift = (at % 4) * 8;
    unsigned lo = __funnelshift_r(p[0], p[1], shift);
    unsigned hi = __funnelshift_r(p[1], p[2], shift);
    unsigned zeros = 0;
    Vec8 x;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int q = reinterpret_cast<signed char *>(&code)[k];
        int d = reinterpret_cast<signed char *>(&residual)[k];
        int bits = __bfloat16_as_ushort(BF(float(q) * b.stats[row].x)) + d;
        // Each zero code consumes one of the eight aligned bytes.
        if (!q) bits = ((__byte_perm(lo, hi, zeros) & 255) << 8) | (d & 255);
        zeros += !q;
        x.a[k] = __ushort_as_bfloat16(bits);
    }
    return x;
}

template<int Dense>
__global__ void CheckRemainder(HeadBounds b, const BF *weights, unsigned *failed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Vec8 x = headValues<Dense>(b, tid / (Hidden / 8), tid * 8 % Hidden);
    Vec8 ref = reinterpret_cast<const Vec8 *>(weights)[tid];
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        if (__bfloat16_as_ushort(x.a[k]) != __bfloat16_as_ushort(ref.a[k])) atomicExch(failed, 1u);
}

inline void HeadBounds::init(Storage &gpu, VocabHead &head) {
    constexpr size_t count = size_t(Vocab) * Hidden;
    constexpr int blocks = count / (8 * 256);
    Storage scratch;
    auto *status = scratch.make<unsigned>(1);
    codes = gpu.make<int>(Words);
    stats = gpu.make<float4>(Vocab + Rows);
    best = gpu.make<unsigned>(Rows * Stripes);
    starts = gpu.make<unsigned>(count / 256);
    BoundVectors<<<Vocab, 256>>>(head.plain, *this, 0);
    check(cudaMemset(status, 0, sizeof(unsigned)));
    PackRemainder<DraftCommon, true><<<blocks, 256>>>(*this, head.plain, status);
    unsigned size;
    check(cudaMemcpy(&size, status, sizeof(unsigned), cudaMemcpyDeviceToHost));
    size += Padding;
    if (Bytes + count + size <= count * sizeof(BF)) {
        delta = gpu.make<uint2>(count / 8);
        high = gpu.make<unsigned char>(size);
        check(cudaMemset(high + size - Padding, 0, Padding));
        PackRemainder<DraftCommon, false><<<blocks, 256>>>(*this, head.plain, nullptr);
        check(cudaMemset(status, 0, sizeof(unsigned)));
        CheckRemainder<DraftCommon><<<blocks, 256>>>(*this, head.plain, status);
        unsigned failed;
        check(cudaMemcpy(&failed, status, sizeof(unsigned), cudaMemcpyDeviceToHost));
        if (!failed) {
            gpu.release(head.plain, count);
            return;
        }
        gpu.release(high, size);
        gpu.release(delta, count / 8);
    }
    // An atypical distribution can make the remainder too large.
    gpu.release(starts, count / 256);
    gpu.release(best, Rows * Stripes);
    gpu.release(stats, Vocab + Rows);
    gpu.release(codes, Words);
}

template<int N, int Dense = DraftCommon>
__device__ inline void headDot(const BF *input, HeadBounds b, int row, float *out, int stride) {
    int lane = threadIdx.x & 31;
    float sum[N] = {};
    #pragma unroll (N == 1 ? 2 : 1)
    for (int i = lane * 8; i < Hidden; i += 256) {
        Vec8 w = headValues<Dense>(b, row, i);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 x = *reinterpret_cast<const Vec8 *>(input + j * Hidden + i);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[j] = fmaf(float(w.a[k]), float(x.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float v = warpSum(sum[j]);
        if (!lane) out[j * stride] = v;
    }
}

template<int N, int Dense = DraftCommon>
__global__ void SplitVocabulary(Work w, HeadBounds b, int stride) {
    int row = rowId();
    headDot<N, Dense>(w.input, b, row, w.logits + row, stride);
}

template<int Count, bool Proposal>
__device__ inline void storeBound(HeadBounds b, float *scores, int row, int j, float dot) {
    constexpr int Stripes = HeadBounds::Stripes;
    float4 w = b.stats[row], x = b.stats[Count + j];
    float center = dot * w.x * x.x;
    if constexpr (Proposal) {
        // Only the auxiliary greedy draft may use the estimate.
        scores[j * Vocab + row] = center;
        return;
    }
    // Cauchy-Schwarz on (w-wq).x + wq.(x-xq).
    float radius = w.y * x.z + x.y * w.z + 1.e-20f;
    if (!isfinite(radius)) radius = CUDART_INF_F;
    scores[j * Vocab + row] = center + radius;
    atomicMax(b.best + j * Stripes + row % Stripes, orderedScore(center - radius));
}

template<int N, int Count = Vocab, bool Proposal = false, int Dense = DraftCommon>
__global__ void BoundScores(HeadBounds b, float *scores) {
    int row = rowId(), lane = threadIdx.x & 31;
    int sum[N] = {}, residual[N] = {};
    static_assert(Hidden * 127 * 127 < (1 << 26));
    #pragma unroll (Proposal && N <= 4 ? 6 : 1)
    for (int k = 0; k < Hidden / 512; ++k) {
        int4 w;
        if (!Proposal && row >= Dense) {
            auto *p = reinterpret_cast<const unsigned *>(b.codes) + headCodeWords(row, Dense);
            w = loadCodes5(p + k * HeadBounds::GroupWords, lane);
        } else {
            w = reinterpret_cast<const int4 *>(b.codes)[row * (Hidden / 16) + k * 32 + lane];
        }
        auto *input = reinterpret_cast<const int4 *>(b.codes + headCodeWords(Count, Dense)) + k * 32 + lane;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            sum[j] = dotBytes(w, input[j * (Hidden / 16)], sum[j]);
            residual[j] = dotBytes(w, input[(N + j) * (Hidden / 16)], residual[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float dot = float(warpIntegerSum(sum[j])) + warpIntegerSum(residual[j]) * (1.f / 128);
        if (!lane) {
            storeBound<Count, Proposal>(b, scores, row, j, dot);
        }
    }
}

// Permute the hidden dimension identically for both operands. All partial
// dot products fit in signed 32 bits, so MMA and DP4A give identical sums.
__device__ inline void headMma(int (&sum)[4], int4 a, int x, int y) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
#endif
}

template<int N, int Count, bool Proposal, int Dense>
__global__ void TiledScores(HeadBounds b, float *scores) {
    static_assert(Count % 64 == 0 && Dense % 16 == 0);
    constexpr int groups = (N + 7) / 8;
    int row = rowId() * 16, lane = threadIdx.x & 31;
    int i = lane / 4, part = lane % 4;
    int sums[groups][2][4] = {};
    auto *input = reinterpret_cast<const int4 *>(b.codes + headCodeWords(Count, Dense));
    // Limit live unpacked operands for the wider two-group MMA.
    #pragma unroll (groups == 1 ? 6 : 3)
    for (int k = 0; k < Hidden / 64; ++k) {
        int4 w[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto *src = reinterpret_cast<const unsigned *>(b.codes) + headCodeWords(row + j * 8, Dense);
            if (row >= Dense) w[j] = loadCodes5(src + k * HeadBounds::GroupWords, lane);
            else w[j] = reinterpret_cast<const int4 *>(src)[k * 32 + lane];
        }
        int4 lo = make_int4(w[0].x, w[1].x, w[0].y, w[1].y);
        int4 hi = make_int4(w[0].z, w[1].z, w[0].w, w[1].w);
        #pragma unroll
        for (int g = 0; g < groups; ++g) {
            int col = min(i + 8 * g, N - 1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int4 v = input[(col + j * N) * (Hidden / 16) + k * 4 + part];
                headMma(sums[g][j], lo, v.x, v.y);
                headMma(sums[g][j], hi, v.z, v.w);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < groups; ++g) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int index = row + i + (t / 2) * 8;
            int col = g * 8 + part * 2 + t % 2;
            float dot = float(sums[g][0][t]) + sums[g][1][t] * (1.f / 128);
            if (col < N) storeBound<Count, Proposal>(b, scores, index, col, dot);
        }
    }
}

template<int N, int Count, bool Proposal, int Dense = DraftCommon>
inline void scoreBounds(HeadBounds b, float *scores, int rows, cudaStream_t s) {
    if (b.tiled) TiledScores<N, Count, Proposal, Dense><<<rows / 64, 128, 0, s>>>(b, scores);
    else BoundScores<N, Count, Proposal, Dense><<<rows / 4, 128, 0, s>>>(b, scores);
}

// Each stripe contributes a different vocabulary ID. The kth largest
// stripe maximum is a lower bound even when several winners share a stripe.
static __global__ void KthLowerBound(unsigned *best, int k) {
    constexpr int Warps = HeadBounds::Stripes / 32;
    __shared__ unsigned partial[Warps];
    int t = threadIdx.x, lane = t & 31;
    best += blockIdx.x * HeadBounds::Stripes;
    unsigned x = best[t];
    for (int i = 0; i < k; ++i) {
        unsigned top = warpMaxKey(x);
        if (!lane) partial[t / 32] = top;
        __syncthreads();
        unsigned v = lane < Warps ? partial[lane] : 0;
        unsigned high = warpMaxKey(v);
        if (i + 1 == k) {
            if (!t) *best = high;
            break;
        }
        int warp = __ffs(__ballot_sync(0xffffffff, high == v)) - 1;
        int winner = __ffs(__ballot_sync(0xffffffff, top == x)) - 1;
        if (t == warp * 32 + winner) x = 0;
        __syncthreads();
    }
}

// Bounds and remainders are installed together. Plain and packed heads
// always run the full vocabulary path and never enter this kernel.
template<int Dense>
__global__ void ExactScores(Work w, HeadBounds b) {
    int row = rowId() * 32, lane = threadIdx.x & 31, j = blockIdx.y;
    auto *out = w.logits + j * Vocab + row;
    auto *input = w.input + j * Hidden;
    float value = -CUDART_INF_F;
    unsigned candidates = __ballot_sync(0xffffffff,
        orderedScore(out[lane]) >= b.best[j * HeadBounds::Stripes]);
    for (; candidates; candidates &= candidates - 1) {
        int i = __ffs(candidates) - 1;
        float v = 0;
        headDot<1, Dense>(input, b, row + i, &v, 1);
        v = __shfl_sync(0xffffffff, v, 0);
        if (lane == i) value = v;
    }
    out[lane] = value;
}

template<int N, int Count = Vocab, int Dense = DraftCommon>
inline void boundedScores(Work w, HeadBounds b, int k, cudaStream_t s) {
    static_assert(N >= 1 && N <= HeadBounds::Rows);
    static_assert(Count % 128 == 0 && Count <= Vocab);
    constexpr int stripes = HeadBounds::Stripes;
    BoundVectors<Dense><<<N, 256, 0, s>>>(w.input, b, Count);
    check(cudaMemsetAsync(b.best, 0, N * stripes * sizeof(unsigned), s));
    scoreBounds<N, Count, false, Dense>(b, w.logits, Count, s);
    KthLowerBound<<<N, stripes, 0, s>>>(b.best, k);
    ExactScores<Dense><<<dim3(Count / 128, N), 128, 0, s>>>(w, b);
}

} // namespace fastllm::mistral5
