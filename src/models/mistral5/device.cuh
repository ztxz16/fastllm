#pragma once

#include "shape.h"
#include "nano.h"
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace fastllm::mistral5 {

using BF = __nv_bfloat16;
struct Gains {
    float read[Streams], write[Streams], keep[Streams];
};

struct Connection {
    BF *read = nullptr, *norm = nullptr, *write = nullptr, *retain = nullptr;
    Gains gains{};
};

// Interleave complete experts in the original slot namespace. Only the
// storage address changes. A negative return value encodes a peer record.
struct Placement {
    int local = 0, total = 0;
    // Loaned slots follow all permanent records, interleaved by layer.
    int firstLoan = 0, stride = 0;
    __host__ __device__ int locate(int slot) const {
        if (slot >= total) return firstLoan + (slot - total) * stride;
        int before = slot * local / total;
        return (slot + 1) * local >= (before + 1) * total ? before : ~(slot - before);
    }
};

// Temporary decode cache borrowed from the unused FFN rows. The host
// remains authoritative. Only the last 'rows' positions may use a slot,
// hence two different selected positions can never claim the same row.
struct RecentKV {
    BF *data = nullptr;
    int *tags = nullptr;
    int rows = 0;
    __device__ BF *row(int pos) const { return data + size_t(pos % rows) * 2 * Head; }
};

// A warp reads 256 BF16 values at a time. The main plane holds
// the sign, all seven mantissa bits and a four-bit exponent offset.
// A block outside the common range also stores four correction bits
// per value, preserving the original bits even for signed zeros.
struct PackedRows {
    static constexpr unsigned MinExponent = 108; // Biased exponents 108..123.
    static constexpr int Blocks = Hidden / 256;
    static_assert(Hidden % 256 == 0 && Blocks <= 32);
    struct Row {
        unsigned exceptions, offset; // Mask and starting offset in 128-byte units.
        // All blocks have a 12-bit plane at a fixed stride. Only blocks
        // with exceptions need corrections, stored at the end of the row.
        __device__ unsigned start(int block) const { return 32 * (offset + 3 * block); }
        __device__ unsigned correction(int block) const {
            return start(Blocks) + 32 * __popc(exceptions & ((1u << block) - 1));
        }
        unsigned place(unsigned units) {
            offset = units;
            for (unsigned mask = exceptions; mask; mask &= mask - 1) ++units;
            return units + 3 * Blocks;
        }
    };
    const BF *plain = nullptr;
    const Row *rows = nullptr;
    const unsigned *data = nullptr;
};

using VocabHead = PackedRows;

struct VerifyPlan {
    int offsets[MaxDecodeBatch + 1];
    int owner[MaxVerifyRows];
    bool compact = false;
    __host__ __device__ int size(int lane) const { return offsets[lane + 1] - offsets[lane]; }
    // With one proposal per lane, offsets[lane] - lane counts preceding
    // proposals. A lane without a proposal needs no rollback storage.
    __host__ __device__ int snapshot(int lane) const { return compact ? offsets[lane] - lane : lane; }
};

struct Layer {
    PackedRows packedProject{}, packedKeys{};
    RecentKV recent{};
    bool draft = false;
    bool pairDown = false; // W2 bytes grouped across output rows for zero skipping.
    unsigned char *out8 = nullptr, *up8 = nullptr, *down8 = nullptr;
    unsigned char *peerUp8 = nullptr, *peerDown8 = nullptr;
    Connection mixer, shortcut, ffn;
    BF *peerKeys = nullptr, *peerUp = nullptr, *peerDown = nullptr;
    BF *project, *output, *filter, *aLog, *bias, *oNorm;
    BF *indexQNorm, *indexQBias, *indexKNorm, *indexKBias;
    BF *gateDown, *raise, *latentNorm, *up, *down;
    float *routerBias;
    Expert *records, *peerRecords;
    Placement placement{};
    Expert *backing;
    int residentSlots = 0;
    int expertStride;
    float *state;
    BF *history, *kv;
    BF *cold, *index;
    int hot, kvStride;
    bool hasFFN() const { return up || up8; }
    bool splitFFN() const { return peerUp || peerUp8; }
    bool splitGDP() const { return peerKeys || packedKeys.data; }
    __device__ BF *kvRow(int pos) const {
        return pos < hot ? kv - size_t(pos) * kvStride : cold + size_t(pos - hot) * 2 * Head;
    }
    __host__ __device__ Expert &expert(int id) const { return records[id * expertStride]; }
};

struct Job;
struct Work {
    // Indirection keeps captured graphs independent of each request's image buffer.
    const BF **images;
    BF *stage;
    Job *jobs;
    int *numJobs, *order, *sorted;
    int *tokens, *position, *routes, *indices;
    BF *residual, *input, *shortcut, *indexQ, *projected, *mix, *update, *extra;
    short *corrections = nullptr;
    BF *latent, *expertUp, *expertDown, *sharedUp;
    float *router, *weights, *parts, *logits;
    unsigned *scores;
    int capacity;

    // One row of the chunk workspace. The recurrent and KV state is stored
    // once per layer, while projections and routing scratch are per token.
    __host__ __device__ __forceinline__ Work row(int i) const {
        if (!i) return *this;
        Work r = *this;
        r.routes += i * Selected;
        r.indices += i * Top;
        r.residual += i * Streams * Hidden;
        r.input += i * Hidden;
        r.shortcut += i * Hidden * 2;
        r.indexQ += i * Hidden;
        r.projected += i * GDP;
        r.mix += i * Queries;
        r.update += i * Hidden;
        r.extra += i * Hidden;
        r.latent += i * Latent;
        r.expertUp += i * Selected * ExpertDim;
        r.expertDown += i * Selected * Latent;
        r.sharedUp += i * DenseDim;
        r.router += i * Experts;
        r.weights += i * Selected;
        // Attention scratch is recycled between sequential projection tiles.
        r.scores += (i % ProjectionRows) * capacity;
        r.parts += (i % ProjectionRows) * AttnHeads * Splits * (Head + 2);
        return r;
    }
};

__device__ inline float warpSum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Reduce one result per lane or pair of lanes. At each stage keep the lower or upper
// half of the partial sums and exchange the other half with the XOR partner.
// All outputs follow the same 16, 8, 4, 2, 1 addition tree as warpSum.
template<int N>
__device__ __forceinline__ float scatterSum(float (&sum)[N]) {
    static_assert(N >= 8 && N <= 32);
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 16; d > (N > 16 ? 0 : 1); d >>= 1) {
        #pragma unroll
        for (int i = 0; i < (N > 16 ? d : d / 2); ++i) {
            int j = i + (N > 16 ? d : d / 2);
            float a = sum[i], b = j < N ? sum[j] : 0.f;
            float other = __shfl_xor_sync(-1u, lane & d ? a : b, d);
            sum[i] = (lane & d ? b : a) + other;
        }
    }
    if constexpr (N > 16) return sum[0];
    return sum[0] + __shfl_xor_sync(-1u, sum[0], 1);
}

__device__ inline float warpMax(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

// Every thread sees the same result. Independent reductions may reuse the storage.
__device__ inline float blockSum(float x) {
    __shared__ float partial[32];
    x = warpSum(x);
    __syncthreads();
    if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = x;
    __syncthreads();
    return warpSum((threadIdx.x & 31) < blockDim.x / 32 ? partial[threadIdx.x & 31] : 0.f);
}

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float rounded(float x) { return float(BF(x)); }

__device__ inline float scale8(float maximum) {
    unsigned bits = __float_as_uint(maximum / 448.f);
    return __uint_as_float((bits + 0x7fffff) & 0x7f800000);
}

__device__ inline BF fp8(float x, float scale) {
    if (scale == 0.f) return BF(0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // CUDA emulates the E4M3 conversion on older GPUs. Round
    // directly to its FP32 reconstruction, including ties and saturation.
    float v = x / scale;
    unsigned bits = __float_as_uint(fabsf(v));
    if (bits > 0x7f800000u) return BF(CUDART_NAN_F);
    bits = min(bits, __float_as_uint(448.f));
    // A 2^14 bias gives subnormals the E4M3 spacing of 2^-9.
    float small = __fsub_rn(__fadd_rn(fabsf(v), 0x1p14f), 0x1p14f);
    unsigned rounded = (bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u;
    float mag = bits < __float_as_uint(0x1p-6f) ? small : __uint_as_float(rounded);
    return BF(copysignf(mag, v) * scale);
#else
    return BF(float(__nv_fp8_e4m3(x / scale)) * scale);
#endif
}

__device__ inline BF activation8(float x) {
    return fp8(x, scale8(warpMax(fabsf(x))));
}

__device__ inline void mma16x8(float *acc, uint2 a, uint2 b, unsigned u, unsigned v) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(u), "r"(v));
#endif
}

struct alignas(16) Vec8 { BF a[8]; };

__device__ inline int scaleIndex(int row, int col, int cols) {
    return (row / 128 * (cols / 128) + col / 128) * 512 +
           row % 32 * 16 + row % 128 / 32 * 4 + col % 128 / 32;
}

// E4M3 and half have the same denormal transition after a shift of
// eight exponents. Expand two values together, including signed zeros.
#if CUDART_VERSION >= 13050 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ / 10 == 120
__device__ __forceinline__ unsigned scaledPair(unsigned short bits, unsigned scale) {
    unsigned short scales = scale * 0x101u;
    unsigned pair;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0,%1,%2;"
        : "=r"(pair) : "h"(bits), "h"(scales));
    return pair;
}
#endif

__device__ inline float2 expandPair(unsigned q, unsigned scale) {
    unsigned u = (q & 255) | ((q & 0xff00) << 8);
    u = ((u & 0x007f007fu) << 7) | ((u & 0x00800080u) << 8);
    float2 v = __half22float2(__half2(__half2_raw{(unsigned short)u, (unsigned short)(u >> 16)}));
    float factor = __uint_as_float((scale + 8) << 23);
    return make_float2(v.x * factor, v.y * factor);
}

template<int Dim>
__device__ inline float dot(const BF *weight, const BF *input) {
    float sum = 0;
    #pragma unroll 4
    for (int i = (threadIdx.x & 31) * 8; i < Dim; i += 256) {
        Vec8 a = *reinterpret_cast<const Vec8 *>(weight + i);
        Vec8 b = *reinterpret_cast<const Vec8 *>(input + i);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(float(a.a[j]), float(b.a[j]), sum);
    }
    return warpSum(sum);
}

__device__ inline int rowId() { return (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }

// Monotone unsigned keys let warp reductions and atomicMax compare
// negative and positive scores. In particular, both zeros must tie.
__device__ inline unsigned orderedScore(float x) {
    unsigned bits = x == 0.f ? 0 : __float_as_uint(x);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

__device__ inline unsigned warpMaxKey(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffff, x);
#else
    for (int d = 16; d; d >>= 1) x = max(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
#endif
}

// Dedicated CTA of the recurrent/cache launch. Sort by corrected probability,
// then normalize the *uncorrected* probabilities of the ten winners.
__device__ inline void route(Work w, const float *bias) {
    constexpr int Warps = Experts / 32;
    __shared__ int bestId[2][Warps];
    __shared__ unsigned bestScore[2][Warps];
    __shared__ float selected[Selected];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float prob = sigmoid(w.router[t]);
    float score = prob + bias[t];
    unsigned key = isfinite(score) ? orderedScore(score) : 0;
    for (int n = 0; n < Selected; ++n) {
        // Alternate buffers so another warp can start the next round
        // while this one is still reading the current winner.
        int slot = n & 1;
        unsigned maxKey = warpMaxKey(key);
        int id = __ffs(__ballot_sync(0xffffffff, key == maxKey)) - 1;
        if (!lane) {
            bestId[slot][warp] = 32 * warp + id;
            bestScore[slot][warp] = maxKey;
        }
        __syncthreads();
        unsigned candidate = lane < Warps ? bestScore[slot][lane] : 0;
        unsigned top = warpMaxKey(candidate);
        int winner = bestId[slot][__ffs(__ballot_sync(0xffffffff, candidate == top)) - 1];
        if (winner == t) {
            w.routes[n] = t;
            selected[n] = prob;
            key = 0;
        }
    }
    __syncthreads();
    if (!warp) {
        float p = lane < Selected ? selected[lane] : 0.f;
        float total = warpSum(p);
        if (lane < Selected) w.weights[lane] = total > 0.f ? p * (3.16f / total) : 0.f;
    }
}

} // namespace fastllm::mistral5
