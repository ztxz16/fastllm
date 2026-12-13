// Packed QSA requests. Attention chunk/merge is adapted from Strata's
// qsa_decode_attn.cu, commit dbb2d168cffa8cf793d9325358809d5263c7c6b0.
// Copyright (c) 2026 Niko1221 and the Strata contributors, MIT license.
// See third_party/strata/{LICENSE,README.md}. No Strata runtime is used.
#pragma once
#include <set>

bool FastllmCudaCustomPairExchangeQ4Ready(int deviceId);
bool FastllmCudaCustomPairExchangeQ4(const void *localQ, void *fullQ, int rows, int deviceId);
bool FastllmCudaCustomPairMergeOLseGate4(const void *localO, const void *localML,
                                         const void *qgate, void *output, int rows, int deviceId);

namespace fastllm_qsa_batch {
template<typename T>
struct QsaElem;

template<>
struct QsaElem<half> {
    using Vec2 = half2;
    __device__ __forceinline__ static float ToFloat(half v) { return __half2float(v); }
    __device__ __forceinline__ static half FromFloat(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float2 ToFloat2(half2 v) { return __half22float2(v); }
    __device__ __forceinline__ static half2 FromFloat2(float2 v) { return __float22half2_rn(v); }
    __device__ __forceinline__ static half2 FromFloats(float a, float b) { return __floats2half2_rn(a, b); }
    __device__ __forceinline__ static half2 MakeVec2(half a, half b) { return __halves2half2(a, b); }
    __device__ __forceinline__ static half Lo(half2 v) { return __low2half(v); }
    __device__ __forceinline__ static half Hi(half2 v) { return __high2half(v); }
    __device__ __forceinline__ static void Mma16x8x16(
            float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
            uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#endif
    }
};

template<>
struct QsaElem<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    __device__ __forceinline__ static float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 FromFloat(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float2 ToFloat2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
    __device__ __forceinline__ static __nv_bfloat162 FromFloat2(float2 v) { return __float22bfloat162_rn(v); }
    __device__ __forceinline__ static __nv_bfloat162 FromFloats(float a, float b) { return __floats2bfloat162_rn(a, b); }
    __device__ __forceinline__ static __nv_bfloat162 MakeVec2(__nv_bfloat16 a, __nv_bfloat16 b) { return __halves2bfloat162(a, b); }
    __device__ __forceinline__ static __nv_bfloat16 Lo(__nv_bfloat162 v) { return __low2bfloat16(v); }
    __device__ __forceinline__ static __nv_bfloat16 Hi(__nv_bfloat162 v) { return __high2bfloat16(v); }
    __device__ __forceinline__ static void Mma16x8x16(
            float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
            uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
    }
};

struct Request {
    half *key, *value;
    float *tail, *tailPositions, *blocks;
    const float *positions;
    const int32_t *meta, *valid;
    float *scores;
    int32_t *selected;
    float *capture;
    uint64_t keyStride, valueStride;
    int start, rows, capacity;
    Qwen4CacheAddress address;
    Qwen4IndexPages indexPages;
};
struct Requests {
    // CUDA kernel argument storage is bounded; logical batches are not.
    // Large batches are submitted in physical packs without changing math.
    static constexpr int capacity = (3072 - 3 * sizeof(int)) / sizeof(Request);
    Request items[capacity];
    int count, first, rows;
    int RowCount() const { return rows; }
    __device__ const Request &Find(int row) const {
        int i = 0;
        while (i + 1 < count && row >= items[i + 1].start) ++i;
        return items[i];
    }
};
static_assert(sizeof(Requests) < 3500, "QSA descriptors must fit CUDA arguments");
// One token per request. Descriptor transport may need several launch
// arguments, but attention and selection share one logical batch per KV pool.
struct IndirectRequests {
    const Request *items;
    int count, first, rows;
    int RowCount() const { return rows; }
    __device__ const Request &Find(int row) const {
        int lo = 0, hi = count - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (row >= items[mid].start) lo = mid; else hi = mid - 1;
        }
        return items[lo];
    }
};
struct DecodeRequests {
    const Request *items;
    int first, count;
    int RowCount() const { return count; }
    __device__ const Request &Find(int row) const { return items[row - first]; }
};
__global__ void StoreDecodeRequests(Requests pack, Request *dst) {
    const int i = threadIdx.x;
    if (i < pack.count) dst[pack.first + i] = pack.items[i];
}

__global__ void DecodePageOffsets(DecodeRequests batch, int *qptr) {
    constexpr int threads = 128;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage shared;
    int *pptr = qptr + batch.count + 1, *last = pptr + batch.count + 1;
    int carry = 0;
    for (int first = 0; first < batch.count; first += threads) {
        const int row = first + threadIdx.x;
        const auto *meta = row < batch.count
            ? reinterpret_cast<const FastllmQwen4PagedDecodeMeta*>(batch.items[row].meta) : nullptr;
        int offset, total;
        Scan(shared).ExclusiveSum(meta ? meta->pages[1] : 0, offset, total);
        if (meta) {
            qptr[row] = row;
            pptr[row] = carry + offset;
            last[row] = meta->last;
        }
        carry += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        qptr[batch.count] = batch.count;
        pptr[batch.count] = carry;
    }
}
struct Geometry {
    int heads, keyHeads, dim, indexHeads, indexDim, ratio, budget, rotary;
    float theta, eps;
    bool pagedDecode;
};
struct QsaInvFreq {
    float inv[64];
    int count;
};
inline QsaInvFreq MakeQsaInvFreq(int rotaryDim, float theta) {
    QsaInvFreq out{};
    out.count = std::min(64, rotaryDim / 2);
    for (int k = 0; k < out.count; ++k) {
        const float exponent = float(2 * k) / float(rotaryDim);
        out.inv[k] = float(1.0 / std::pow(double(theta), double(exponent)));
    }
    return out;
}
__device__ __forceinline__ float QsaRopeAngle(
        float pos, int k, int rotary, float theta, const QsaInvFreq &freqs) {
    if (k < freqs.count) return __fmul_rn(pos, freqs.inv[k]);
    return FastllmPreciseRopeAngle(pos, k, rotary, theta);
}

__device__ float Sum(float x) {
    for (int n = 16; n; n >>= 1) x += __shfl_xor_sync(0xffffffffu, x, n);
    return x;
}
__device__ float Max(float x) {
    for (int n = 16; n; n >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, n));
    return x;
}

// Read strided projection fields directly, normalize/rotate Q, K and index Q,
// and publish K/V in each request's cache. No Split/Permute/Pack copies.
template<bool Index, class Batch, typename T = half>
__global__ void Prepare(Batch batch, Geometry g, QsaInvFreq freqs, const T *qgate,
        const T *key, const T *value, const T *index,
        const float *qn, const float *kn, const float *iqn,
        T *query, T *indexQuery, int firstRow) {
    using E = QsaElem<T>;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int token = row - r.start, role = blockIdx.x, tid = threadIdx.x;
    const bool isIndex = Index, isQ = !Index && role < g.heads;
    const int h = isIndex || isQ ? role : role - g.heads;
    const int dim = isIndex ? g.indexDim : g.dim;
    const T *src = isQ ? qgate + (uint64_t(row) * g.heads + h) * 2 * dim :
        isIndex ? index + uint64_t(row) * (g.indexHeads + 1) * dim + h * dim :
        key + (uint64_t(row) * g.keyHeads + h) * dim;
    const float *weight = isQ ? qn : isIndex ? iqn : kn;
    const bool valid = !r.valid || token < *r.valid;
    if (!valid) return;
    if (!isQ && !isIndex && !r.address.OwnsToken(r.meta[0] + token)) return;
    __shared__ float values[256], sums[2], scale;
    float sum = 0;
    if (Index || !g.pagedDecode) {
        for (int d = tid; d < dim; d += 64) {
            const float v = E::ToFloat(src[d]);
            sum += v * v;
        }
    } else {
        for (int d = tid * 2; d < dim; d += 128) {
            const float x = E::ToFloat(src[d]), y = E::ToFloat(src[d + 1]);
            sum += x * x + y * y;
        }
    }
    sum = Sum(sum);
    if (!(tid & 31)) sums[tid / 32] = sum;
    __syncthreads();
    if (!tid) scale = rsqrtf((sums[0] + sums[1]) / dim + g.eps);
    __syncthreads();
    for (int d = tid; d < dim; d += 64)
        values[d] = E::ToFloat(E::FromFloat(E::ToFloat(src[d]) * scale * weight[d]));
    __syncthreads();
    T *rKey = reinterpret_cast<T*>(r.key);
    T *rVal = reinterpret_cast<T*>(r.value);
    T *dst = isQ ? query + (uint64_t(row) * g.heads + h) * dim :
        isIndex ? indexQuery + (uint64_t(row) * g.indexHeads + h) * dim :
        nullptr;
    const int halfRot = g.rotary >> 1;
    const float pos = float(int(r.positions[token]));
    for (int pair = tid; pair < halfRot; pair += blockDim.x) {
        const float angle = QsaRopeAngle(pos, pair, g.rotary, g.theta, freqs);
        float si, co;
        sincosf(angle, &si, &co);
        const float a = values[pair], b = values[pair + halfRot];
        const T outA = E::FromFloat(a * co - b * si);
        const T outB = E::FromFloat(a * si + b * co);
        if (dst) {
            dst[pair] = outA;
            dst[pair + halfRot] = outB;
        } else if (r.address.fp4Blocks) {
            values[pair] = E::ToFloat(outA);
            values[pair + halfRot] = E::ToFloat(outB);
        } else {
            const int cachePos = r.meta[0] + token;
            r.address.Store(false, rKey, h, cachePos, r.keyStride, pair, outA);
            r.address.Store(false, rKey, h, cachePos, r.keyStride, pair + halfRot, outB);
        }
    }
    for (int d = g.rotary + tid; d < dim; d += 64) {
        const T outV = E::FromFloat(values[d]);
        if (dst) dst[d] = outV;
        else if (!r.address.fp4Blocks) r.address.Store(false, rKey, h, r.meta[0] + token, r.keyStride, d, outV);
    }
    if (!dst) {
        const T *vSrc = value + (uint64_t(row) * g.keyHeads + h) * dim;
        const int cachePos = r.meta[0] + token;
        if (r.address.fp4Blocks) {
            if constexpr (std::is_same_v<T, half>) {
                __syncthreads();
                for (int col = 16 * tid; col < dim; col += 16 * blockDim.x) {
                    r.address.StoreBlock(false, r.key, h, cachePos, r.keyStride, col, values + col);
                    r.address.StoreBlock(true, r.value, h, cachePos, r.valueStride, col, vSrc + col);
                }
            }
            return;
        }
        for (int d = tid; d < dim; d += 64)
            r.address.Store(true, rVal, h, cachePos, r.valueStride, d, vSrc[d]);
    }
}

// A CTA owns one request's mutable tail. It can commit any number of groups;
// padded verifier/draft rows never update persistent state.

template<class Batch, typename T = half>
__global__ __launch_bounds__(128) void Prepare256Fast(
        Batch batch, Geometry g, QsaInvFreq freqs,
        const T * __restrict__ qgate, const T * __restrict__ key,
        const T * __restrict__ value, const float * __restrict__ qn,
        const float * __restrict__ kn, T * __restrict__ query, int firstRow) {
    using E = QsaElem<T>;
    using Vec2 = typename E::Vec2;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    if (r.valid && token >= *r.valid) return;
    const int role = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const bool isQ = role < g.heads;
    const int h = isQ ? role : role - g.heads;
    const T *src = isQ ? qgate + (uint64_t(row) * g.heads + h) * 512
                       : key + (uint64_t(row) * g.keyHeads + h) * 256;
    const float *weight = isQ ? qn : kn;

    const Vec2 h2 = reinterpret_cast<const Vec2 *>(src)[tid];
    const float2 fv = E::ToFloat2(h2);
    float sum = Sum(fv.x * fv.x + fv.y * fv.y);
    __shared__ float sums[4];
    __shared__ float values[256];
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    const float tot = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    const float scale = rsqrtf(tot * (1.0f / 256.0f) + g.eps);
    const float2 w2 = __ldg(reinterpret_cast<const float2 *>(weight) + tid);
    const T n0 = E::FromFloat(fv.x * scale * w2.x);
    const T n1 = E::FromFloat(fv.y * scale * w2.y);
    values[tid * 2 + 0] = E::ToFloat(n0);
    values[tid * 2 + 1] = E::ToFloat(n1);
    __syncthreads();

    const int halfRot = g.rotary >> 1;
    if (isQ) {
        T *dst = query + (uint64_t(row) * g.heads + h) * 256;
        if (tid < halfRot) {
            const float pos = float(int(r.positions[token]));
            const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
            float si, co;
            sincosf(angle, &si, &co);
            const float a = values[tid], b = values[tid + halfRot];
            dst[tid] = E::FromFloat(a * co - b * si);
            dst[tid + halfRot] = E::FromFloat(a * si + b * co);
        }
        if (tid * 2 >= g.rotary) {
            reinterpret_cast<Vec2 *>(dst)[tid] = E::MakeVec2(n0, n1);
        }
    } else {
        const int cachePos = r.meta[0] + token;
        if (!r.address.OwnsToken(cachePos)) return;
        const Vec2 v2 = reinterpret_cast<const Vec2 *>(value + (uint64_t(row) * g.keyHeads + h) * 256)[tid];
        T *rKey = reinterpret_cast<T *>(r.key);
        T *rVal = reinterpret_cast<T *>(r.value);
        if (r.address.fp4Blocks) {
            if constexpr (std::is_same_v<T, half>) {
                if (tid < halfRot) {
                    const float angle = QsaRopeAngle(float(int(r.positions[token])), tid, g.rotary, g.theta, freqs);
                    float si, co;
                    sincosf(angle, &si, &co);
                    const float a = values[tid], b = values[tid + halfRot];
                    values[tid] = a * co - b * si;
                    values[tid + halfRot] = a * si + b * co;
                }
                __syncthreads();
                const half2 k2 = __floats2half2_rn(values[2 * tid], values[2 * tid + 1]);
                r.address.StoreFp4Vector<2>(r.key, r.address.Offset(false, h, cachePos, r.keyStride) + tid * 2,
                                           reinterpret_cast<const half *>(&k2));
                r.address.StoreFp4Vector<2>(r.value, r.address.Offset(true, h, cachePos, r.valueStride) + tid * 2,
                                           reinterpret_cast<const half *>(&v2));
            }
        } else if (!r.address.fp8 && !r.address.residentSlots) {
            T *kDst = rKey + r.address.Offset(false, h, cachePos, r.keyStride);
            T *vDst = rVal + r.address.Offset(true, h, cachePos, r.valueStride);
            if (tid < halfRot) {
                const float pos = float(int(r.positions[token]));
                const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = values[tid], b = values[tid + halfRot];
                kDst[tid] = E::FromFloat(a * co - b * si);
                kDst[tid + halfRot] = E::FromFloat(a * si + b * co);
            }
            if (tid * 2 >= g.rotary) {
                reinterpret_cast<Vec2 *>(kDst)[tid] = E::MakeVec2(n0, n1);
            }
            reinterpret_cast<Vec2 *>(vDst)[tid] = v2;
        } else {
            if (tid < halfRot) {
                const float pos = float(int(r.positions[token]));
                const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = values[tid], b = values[tid + halfRot];
                r.address.Store(false, rKey, h, cachePos, r.keyStride, tid, E::FromFloat(a * co - b * si));
                r.address.Store(false, rKey, h, cachePos, r.keyStride, tid + halfRot, E::FromFloat(a * si + b * co));
            }
            if (tid * 2 >= g.rotary) {
                r.address.Store(false, rKey, h, cachePos, r.keyStride, tid * 2 + 0, n0);
                r.address.Store(false, rKey, h, cachePos, r.keyStride, tid * 2 + 1, n1);
            }
            r.address.Store(true, rVal, h, cachePos, r.valueStride, tid * 2 + 0, E::Lo(v2));
            r.address.Store(true, rVal, h, cachePos, r.valueStride, tid * 2 + 1, E::Hi(v2));
        }
    }
}

template<class Batch, typename T = half>
__global__ void Compress(Batch batch, Geometry g, QsaInvFreq freqs, const T *index, const float *norm) {
    using E = QsaElem<T>;
    const Request &r = batch.items[blockIdx.x];
    const int tid = threadIdx.x, dim = g.indexDim;
    const int valid = r.valid ? min(r.rows, *r.valid) : r.rows;
    __shared__ float values[256], sums[2], scale;
    for (int token = 0; token < r.rows; ++token) {
        const T *raw = index + uint64_t(r.start + token) * (g.indexHeads + 1) * dim + g.indexHeads * dim;
        for (int d = tid; d < dim; d += 64) {
            if (r.capture) r.capture[uint64_t(token) * dim + d] = E::ToFloat(raw[d]);
            if (token < valid) r.tail[uint64_t((r.meta[0] + token) % g.ratio) * dim + d] = E::ToFloat(raw[d]);
        }
        if (!tid && token < valid) r.tailPositions[(r.meta[0] + token) % g.ratio] = r.positions[token];
        __syncthreads();
        if (token >= valid || (r.meta[0] + token + 1) % g.ratio) continue;
        float sum = 0;
        for (int d = tid; d < dim; d += 64) {
            float v = r.tail[d];
            for (int j = 1; j < g.ratio; ++j) v += r.tail[uint64_t(j) * dim + d];
            values[d] = v / g.ratio;
            sum += values[d] * values[d];
        }
        sum = Sum(sum);
        if (!(tid & 31)) sums[tid / 32] = sum;
        __syncthreads();
        if (!tid) scale = rsqrtf((sums[0] + sums[1]) / dim + g.eps);
        __syncthreads();
        for (int d = tid; d < dim; d += 64) values[d] = values[d] * scale * norm[d];
        __syncthreads();
        const int block = (r.meta[0] + token) / g.ratio;
        if (block >= r.capacity) continue;
        const int halfRot = g.rotary >> 1;
        if (dim == 128 && r.indexPages.dtypeMode == 2) {
            float rot0 = 0.0f, rot1 = 0.0f;
            if (tid < halfRot) {
                const float angle = QsaRopeAngle(float(int(r.tailPositions[0])), tid, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = values[tid], b = values[tid + halfRot];
                rot0 = a * co - b * si;
                rot1 = a * si + b * co;
            }
            __syncthreads();
            if (tid < halfRot) {
                values[tid] = rot0;
                values[tid + halfRot] = rot1;
            }
            __syncthreads();
            r.indexPages.StoreRow128<64>(r.blocks, r.indexPages.Row(block), values, sums, tid);
        } else {
            const uint64_t dstBase = uint64_t(r.indexPages.Row(block)) * dim;
            for (int pair = tid; pair < halfRot; pair += blockDim.x) {
                const float angle = QsaRopeAngle(float(int(r.tailPositions[0])), pair, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = values[pair], b = values[pair + halfRot];
                r.indexPages.Store(r.blocks, dstBase + pair, a * co - b * si);
                r.indexPages.Store(r.blocks, dstBase + pair + halfRot, a * si + b * co);
            }
            for (int d = g.rotary + tid; d < dim; d += 64) r.indexPages.Store(r.blocks, dstBase + d, values[d]);
        }
        __syncthreads();
    }
}

// Fused 128-thread register-cached Compress (blockIdx.x == 0) + Prepare<true> (blockIdx.x >= 1)
// for indexDim == 128, ratio == 4: eliminates global r.tail round-trips and overlaps indexQuery prep.
template<class Batch, typename T = half>
__global__ __launch_bounds__(128)
void CompressAndIndexQuery128(Batch batch, Geometry g, QsaInvFreq freqs,
        const T * __restrict__ index, const float * __restrict__ indexKeyNorm,
        const float * __restrict__ indexQueryNorm, T * __restrict__ indexQuery) {
    using E = QsaElem<T>;
    const Request &r = batch.items[blockIdx.y];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int halfRot = g.rotary >> 1;
    __shared__ float values[128];
    __shared__ float sums[4];

    if (blockIdx.x == 0) {
        __shared__ float sPos0;
        const int valid = r.valid ? min(r.rows, *r.valid) : r.rows;
        const int basePos = r.meta[0];
        const int preSlots = basePos & 3;
        float tailReg[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tailReg[j] = (j < preSlots) ? r.tail[uint64_t(j) * 128 + tid] : 0.0f;
        }
        if (tid == 0) {
            sPos0 = (preSlots > 0) ? r.tailPositions[0] : 0.0f;
        }
        const float normVal = indexKeyNorm[tid];
        uint32_t dirtyMask = 0u;
        const int stride = (g.indexHeads + 1) * 128;

        for (int token = 0; token < r.rows; ++token) {
            const T *raw = index + uint64_t(r.start + token) * stride + g.indexHeads * 128;
            const float rawVal = E::ToFloat(raw[tid]);
            if (r.capture) r.capture[uint64_t(token) * 128 + tid] = rawVal;
            if (token >= valid) continue;
            const int posIdx = basePos + token;
            const int slot = posIdx & 3;
            if (slot == 0) tailReg[0] = rawVal;
            else if (slot == 1) tailReg[1] = rawVal;
            else if (slot == 2) tailReg[2] = rawVal;
            else tailReg[3] = rawVal;
            dirtyMask |= (1u << slot);
            if (tid == 0) {
                const float posVal = r.positions[token];
                r.tailPositions[slot] = posVal;
                if (slot == 0) sPos0 = posVal;
            }
            if (slot != 3) continue;

            const float avg = (((tailReg[0] + tailReg[1]) + tailReg[2]) + tailReg[3]) * 0.25f;
            float sum = Sum(avg * avg);
            if (lane == 0) sums[warp] = sum;
            __syncthreads();
            const float scale = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / 128.0f + g.eps);
            values[tid] = avg * scale * normVal;
            __syncthreads();

            const int block = posIdx >> 2;
            if (block < r.capacity) {
                if (r.indexPages.dtypeMode == 2) {
                    float rot0 = 0.0f, rot1 = 0.0f;
                    if (tid < halfRot) {
                        const float angle = QsaRopeAngle(float(int(sPos0)), tid, g.rotary, g.theta, freqs);
                        float si, co;
                        sincosf(angle, &si, &co);
                        const float a = values[tid], b = values[tid + halfRot];
                        rot0 = a * co - b * si;
                        rot1 = a * si + b * co;
                    }
                    __syncthreads();
                    if (tid < halfRot) {
                        values[tid] = rot0;
                        values[tid + halfRot] = rot1;
                    }
                    __syncthreads();
                    r.indexPages.StoreRow128<128>(r.blocks, r.indexPages.Row(block), values, sums, tid);
                } else {
                    const uint64_t dstBase = uint64_t(r.indexPages.Row(block)) * 128;
                    if (tid < halfRot) {
                        const float angle = QsaRopeAngle(float(int(sPos0)), tid, g.rotary, g.theta, freqs);
                        float si, co;
                        sincosf(angle, &si, &co);
                        const float a = values[tid], b = values[tid + halfRot];
                        r.indexPages.Store(r.blocks, dstBase + tid, a * co - b * si);
                        r.indexPages.Store(r.blocks, dstBase + tid + halfRot, a * si + b * co);
                    }
                    if (tid >= g.rotary) r.indexPages.Store(r.blocks, dstBase + tid, values[tid]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (dirtyMask & (1u << j)) {
                r.tail[uint64_t(j) * 128 + tid] = tailReg[j];
            }
        }
        return;
    }

    const int idx = blockIdx.x - 1;
    const int h = idx % g.indexHeads;
    const int token = idx / g.indexHeads;
    if (token >= r.rows) return;
    if (r.valid && token >= *r.valid) return;
    const int row = r.start + token;
    const T *src = index + uint64_t(row) * (g.indexHeads + 1) * 128 + h * 128;
    const float rawVal = E::ToFloat(src[tid]);
    float sum = Sum(rawVal * rawVal);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    const float scale = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / 128.0f + g.eps);
    values[tid] = E::ToFloat(E::FromFloat(rawVal * scale * indexQueryNorm[tid]));
    __syncthreads();

    T *dst = indexQuery + (uint64_t(row) * g.indexHeads + h) * 128;
    if (tid < halfRot) {
        const float pos = float(int(r.positions[token]));
        const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
        float si, co;
        sincosf(angle, &si, &co);
        const float a = values[tid], b = values[tid + halfRot];
        dst[tid] = E::FromFloat(a * co - b * si);
        dst[tid + halfRot] = E::FromFloat(a * si + b * co);
    }
    if (tid >= g.rotary) {
        dst[tid] = E::FromFloat(values[tid]);
    }
}

#include "qwen4-qsa-decode-prepare.cuh"

template<class Batch, typename T = half>
__global__ __launch_bounds__(64) void ScoresFast128(Batch batch, Geometry g, const T * __restrict__ query, int firstRow) {
    using E = QsaElem<T>;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int blocks = (r.meta[0] + token + 1) / g.ratio;
    if ((r.valid && token >= *r.valid) || blocks <= g.budget / g.ratio ||
        blockIdx.x * 8 >= blocks || blockIdx.x * 8 >= r.capacity) return;

    __shared__ __align__(16) float sq[8 * 128];
    const int totalQ = g.indexHeads * 128;
    const T *qBase = query + uint64_t(row) * totalQ;
    for (int i = threadIdx.x; i < totalQ; i += 64) sq[i] = E::ToFloat(qBase[i]);
    __syncthreads();

    const int subwarp = threadIdx.x >> 3;
    const int sublane = threadIdx.x & 7;
    const int block = blockIdx.x * 8 + subwarp;
    if (block >= blocks || block >= r.capacity) return;

    const float *bp = r.blocks + uint64_t(r.indexPages.Row(block)) * 128;
    float4 kv0, kv1, kv2, kv3;
    if ((uintptr_t(r.blocks) & 15) == 0) {
        const float4 *bv = reinterpret_cast<const float4 *>(bp);
        kv0 = __ldg(bv + sublane);
        kv1 = __ldg(bv + 8 + sublane);
        kv2 = __ldg(bv + 16 + sublane);
        kv3 = __ldg(bv + 24 + sublane);
    } else {
        auto ld4 = [&](int o) { return make_float4(bp[o], bp[o+1], bp[o+2], bp[o+3]); };
        kv0 = ld4(sublane * 4); kv1 = ld4((8 + sublane) * 4);
        kv2 = ld4((16 + sublane) * 4); kv3 = ld4((24 + sublane) * 4);
    }
    const unsigned submask = 0xffu << (threadIdx.x & 24);
    float score = 0.0f;
    for (int h = 0; h < g.indexHeads; ++h) {
        const float4 *qh = reinterpret_cast<const float4 *>(sq + h * 128);
        const float4 q0 = qh[sublane], q1 = qh[8 + sublane], q2 = qh[16 + sublane], q3 = qh[24 + sublane];
        float dot = q0.x * kv0.x + q0.y * kv0.y + q0.z * kv0.z + q0.w * kv0.w;
        dot = fmaf(q1.x, kv1.x, dot); dot = fmaf(q1.y, kv1.y, dot);
        dot = fmaf(q1.z, kv1.z, dot); dot = fmaf(q1.w, kv1.w, dot);
        dot = fmaf(q2.x, kv2.x, dot); dot = fmaf(q2.y, kv2.y, dot);
        dot = fmaf(q2.z, kv2.z, dot); dot = fmaf(q2.w, kv2.w, dot);
        dot = fmaf(q3.x, kv3.x, dot); dot = fmaf(q3.y, kv3.y, dot);
        dot = fmaf(q3.z, kv3.z, dot); dot = fmaf(q3.w, kv3.w, dot);
        dot += __shfl_xor_sync(submask, dot, 4);
        dot += __shfl_xor_sync(submask, dot, 2);
        dot += __shfl_xor_sync(submask, dot, 1);
        score += fmaxf(dot, 0.f);
    }
    if (sublane == 0) r.scores[uint64_t(token) * r.capacity + block] = score * rsqrtf(128.0f);
}

inline bool QsaDecodeFp16ScoresEnabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("FASTLLM_QWEN4_QSA_DECODE_FP16");
        if (!env || !*env) return true;
        return std::atoi(env) != 0;
    }();
    return enabled;
}

__device__ __forceinline__ uint16_t QsaFloatToOrderedFp16(float v) {
    return __half_as_ushort(__float2half_rn(fminf(fmaxf(v, 0.0f), 65504.0f))) & 0x7FFFu;
}

// 0-spill 2-Pass FP16 TopK for decode SelectExpand (4 B/block instead of 24 B/block at 256K/512K/1M).
__device__ __forceinline__ void Qwen4QSADecodeHalfTopK2PassRow(
        const uint16_t * __restrict__ row, int32_t * __restrict__ output, int rowBlocks, int selectedK) {
    const int tid = threadIdx.x;
    if (rowBlocks <= selectedK) {
        for (int b = tid; b < selectedK; b += 256) {
            output[b] = b < rowBlocks ? b : -1;
        }
        return;
    }

    constexpr int NBINS = 2048;
    __shared__ uint32_t hist[NBINS];
    __shared__ int32_t shOut[512];
    __shared__ uint32_t subHist[16];
    __shared__ uint32_t shPivotBin;
    __shared__ uint32_t shGreaterCount;
    __shared__ uint32_t shWritePos;
    __shared__ uint32_t shPivotVal;
    __shared__ uint32_t shCandCount;
    __shared__ typename cub::BlockScan<uint32_t, 256>::TempStorage scan;

#pragma unroll
    for (int i = tid; i < NBINS; i += 256) hist[i] = 0u;
    if (tid < 16) subHist[tid] = 0u;
    if (tid == 0) {
        shPivotBin = 0u; shGreaterCount = 0u; shWritePos = 0u;
        shPivotVal = 0u; shCandCount = 0u;
    }
    __syncthreads();

    // Align to 16B boundary so rowVec uint4 loads are always 16B-aligned regardless of r.capacity parity.
    const int lead = min(rowBlocks, int((8u - ((reinterpret_cast<uintptr_t>(row) >> 1) & 7u)) & 7u));
    const int bodyBlocks = rowBlocks - lead;
    const int vecCount = bodyBlocks >> 3;
    const uint4 *rowVec = reinterpret_cast<const uint4 *>(row + lead);
    const int tailStart = lead + (vecCount << 3);

    uint32_t nzCount = 0u;
    if (tid < lead) {
        const uint32_t val = row[tid] & 0x7FFFu;
        if (val > 0u) { atomicAdd(&hist[val >> 4], 1u); nzCount++; }
    }
    for (int vi = tid; vi < vecCount; vi += 256) {
        const uint4 v = rowVec[vi];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = words[k] & 0x7FFFu;
            const uint32_t hi = (words[k] >> 16) & 0x7FFFu;
            if (lo > 0u) { atomicAdd(&hist[lo >> 4], 1u); nzCount++; }
            if (hi > 0u) { atomicAdd(&hist[hi >> 4], 1u); nzCount++; }
        }
    }
    for (int i = tailStart + tid; i < rowBlocks; i += 256) {
        const uint32_t val = row[i] & 0x7FFFu;
        if (val > 0u) { atomicAdd(&hist[val >> 4], 1u); nzCount++; }
    }
    uint32_t totNz = 0u;
    cub::BlockScan<uint32_t, 256>(scan).InclusiveSum(nzCount, totNz);
    __syncthreads();
    if (tid == 255) {
        hist[0] += uint32_t(rowBlocks) - totNz;
    }
    __syncthreads();

    uint32_t chunkSum = 0u;
    const int bStart = (255 - tid) * 8;
#pragma unroll
    for (int k = 7; k >= 0; --k) chunkSum += hist[bStart + k];
    uint32_t excl = 0u;
    cub::BlockScan<uint32_t, 256>(scan).ExclusiveSum(chunkSum, excl);
    if (excl < uint32_t(selectedK) && excl + chunkSum >= uint32_t(selectedK)) {
        uint32_t acc = excl;
        for (int k = 7; k >= 0; --k) {
            const uint32_t c = hist[bStart + k];
            if (acc + c >= uint32_t(selectedK)) {
                shPivotBin = uint32_t(bStart + k);
                shGreaterCount = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t pivotBin = shPivotBin;
    const uint32_t pivotThresh = pivotBin << 4;
    const uint32_t pivotEnd = pivotThresh + 16u;
    const uint32_t pivotBinCount = hist[pivotBin];
    const uint32_t remInBin = uint32_t(selectedK) - shGreaterCount;
    const bool exactBin = (remInBin == pivotBinCount);
    const bool canBuffer = (!exactBin) && (pivotBinCount <= 1024u);
    const bool useSmemOut = (selectedK <= 512);
    int32_t *dstOut = useSmemOut ? shOut : output;
    int32_t *candIdx = reinterpret_cast<int32_t *>(hist);
    uint32_t *candSub = hist + 1024;
    __syncthreads();

    auto handlePass2 = [&](uint32_t val, int idx) {
        if (val >= pivotEnd || (exactBin && val >= pivotThresh)) {
            const uint32_t pos = atomicAdd(&shWritePos, 1u);
            if (pos < uint32_t(selectedK)) dstOut[pos] = idx;
        } else if (!exactBin && val >= pivotThresh) {
            const uint32_t sub = val & 15u;
            atomicAdd(&subHist[sub], 1u);
            if (canBuffer) {
                const uint32_t cpos = atomicAdd(&shCandCount, 1u);
                if (cpos < 1024u) { candIdx[cpos] = idx; candSub[cpos] = sub; }
            }
        }
    };

    if (tid < lead) {
        handlePass2(row[tid] & 0x7FFFu, tid);
    }
    for (int vi = tid; vi < vecCount; vi += 256) {
        const uint4 v = rowVec[vi];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        const int base = lead + (vi << 3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            handlePass2(words[k] & 0x7FFFu, base + k * 2);
            handlePass2((words[k] >> 16) & 0x7FFFu, base + k * 2 + 1);
        }
    }
    for (int i = tailStart + tid; i < rowBlocks; i += 256) {
        handlePass2(row[i] & 0x7FFFu, i);
    }
    __syncthreads();

    if (!exactBin) {
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int s = 15; s >= 0; --s) {
                const uint32_t c = subHist[s];
                if (acc + c >= remInBin) {
                    shPivotVal = pivotThresh + uint32_t(s);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();

        const uint32_t pivotVal = shPivotVal;
        const uint32_t pivotSub = pivotVal & 15u;

        if (canBuffer) {
            const uint32_t nCand = min(shCandCount, 1024u);
            for (uint32_t i = tid; i < nCand; i += 256) {
                if (candSub[i] > pivotSub) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < uint32_t(selectedK)) dstOut[pos] = candIdx[i];
                }
            }
            __syncthreads();
            for (uint32_t i = tid; i < nCand; i += 256) {
                if (candSub[i] == pivotSub) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < uint32_t(selectedK)) dstOut[pos] = candIdx[i];
                }
            }
        } else {
            auto handlePass3Gt = [&](uint32_t val, int idx) {
                if (val > pivotVal && val < pivotEnd) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < uint32_t(selectedK)) dstOut[pos] = idx;
                }
            };
            if (tid < lead) handlePass3Gt(row[tid] & 0x7FFFu, tid);
            for (int vi = tid; vi < vecCount; vi += 256) {
                const uint4 v = rowVec[vi];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                const int base = lead + (vi << 3);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    handlePass3Gt(words[k] & 0x7FFFu, base + k * 2);
                    handlePass3Gt((words[k] >> 16) & 0x7FFFu, base + k * 2 + 1);
                }
            }
            for (int i = tailStart + tid; i < rowBlocks; i += 256) {
                handlePass3Gt(row[i] & 0x7FFFu, i);
            }
            __syncthreads();
            volatile uint32_t *vWritePos = &shWritePos;
            if (tid < lead && *vWritePos < uint32_t(selectedK) && (row[tid] & 0x7FFFu) == pivotVal) {
                const uint32_t pos = atomicAdd(&shWritePos, 1u);
                if (pos < uint32_t(selectedK)) dstOut[pos] = tid;
            }
            for (int vi = tid; vi < vecCount; vi += 256) {
                if (*vWritePos >= uint32_t(selectedK)) break;
                const uint4 v = rowVec[vi];
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                const int base = lead + (vi << 3);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if ((words[k] & 0x7FFFu) == pivotVal) {
                        const uint32_t pos = atomicAdd(&shWritePos, 1u);
                        if (pos < uint32_t(selectedK)) dstOut[pos] = base + k * 2;
                    }
                    if (((words[k] >> 16) & 0x7FFFu) == pivotVal) {
                        const uint32_t pos = atomicAdd(&shWritePos, 1u);
                        if (pos < uint32_t(selectedK)) dstOut[pos] = base + k * 2 + 1;
                    }
                }
            }
            for (int i = tailStart + tid; i < rowBlocks; i += 256) {
                if (*vWritePos >= uint32_t(selectedK)) break;
                if ((row[i] & 0x7FFFu) == pivotVal) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < uint32_t(selectedK)) dstOut[pos] = i;
                }
            }
        }
        __syncthreads();
    }

    if (useSmemOut) {
        if (tid >= selectedK) shOut[tid] = 0x7fffffff;
        if (tid + 256 >= selectedK) shOut[tid + 256] = 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int lowMask = j - 1;
                const int lo = ((tid & ~lowMask) << 1) | (tid & lowMask);
                const int hi = lo | j;
                const bool asc = ((lo & k) == 0);
                const int32_t a = shOut[lo];
                const int32_t b = shOut[hi];
                if (asc ? (a > b) : (a < b)) {
                    shOut[lo] = b;
                    shOut[hi] = a;
                }
                __syncthreads();
            }
        }
        if (tid < selectedK) output[tid] = shOut[tid];
        if (tid + 256 < selectedK) output[tid + 256] = shOut[tid + 256];
    }
}

template<class Batch, bool Fp16Scores = false, typename T = half>
__global__ void Scores(Batch batch, Geometry g, const T *query, int firstRow) {
    using E = QsaElem<T>;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int blocks = (r.meta[0] + token + 1) / g.ratio;
    const int limit = min(blocks, r.capacity);
    if ((r.valid && token >= *r.valid) || blocks <= g.budget / g.ratio ||
        blockIdx.x * 8 >= limit) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int strideBlocks = gridDim.x * 8;

    if (g.indexDim == 128 && g.indexHeads <= 8 && (uintptr_t(r.blocks) & 15) == 0) {
        __shared__ __align__(16) float sq[8][128];
        const int totalQ = g.indexHeads * 128;
        const T *qBase = query + uint64_t(row) * totalQ;
        for (int i = threadIdx.x; i < totalQ; i += 256)
            sq[i >> 7][i & 127] = E::ToFloat(qBase[i]);
        __syncthreads();
        for (int blockBase = blockIdx.x * 8; blockBase < limit; blockBase += strideBlocks) {
            const int block = blockBase + warp;
            if (block >= limit) break;
            const float4 kv = r.indexPages.Load4(r.blocks, uint64_t(r.indexPages.Row(block)) * 128, lane);
            float score = 0.0f;
            for (int h = 0; h < g.indexHeads; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(&sq[h][lane * 4])[0];
                float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                score += fmaxf(Sum(dot), 0.f);
            }
            if (!lane) {
                const float outVal = score * rsqrtf(128.0f);
                if constexpr (Fp16Scores) {
                    (reinterpret_cast<uint16_t *>(r.scores) + uint64_t(token) * r.capacity)[block] =
                        QsaFloatToOrderedFp16(outVal);
                } else {
                    r.scores[uint64_t(token) * r.capacity + block] = outVal;
                }
            }
        }
        return;
    }

    for (int blockBase = blockIdx.x * 8; blockBase < limit; blockBase += strideBlocks) {
        const int block = blockBase + warp;
        if (block >= limit) break;
        float score = 0;
        for (int h = 0; h < g.indexHeads; ++h) {
            float dot = 0;
            for (int d = lane; d < g.indexDim; d += 32)
                dot += E::ToFloat(query[(uint64_t(row) * g.indexHeads + h) * g.indexDim + d]) *
                    r.indexPages.Load(r.blocks, uint64_t(r.indexPages.Row(block)) * g.indexDim + d);
            score += fmaxf(Sum(dot), 0.f);
        }
        if (!lane) {
            const float outVal = score * rsqrtf(float(g.indexDim));
            if constexpr (Fp16Scores) {
                (reinterpret_cast<uint16_t *>(r.scores) + uint64_t(token) * r.capacity)[block] =
                    QsaFloatToOrderedFp16(outVal);
            } else {
                r.scores[uint64_t(token) * r.capacity + block] = outVal;
            }
        }
    }
}

template<class Batch, typename T = half>
static void LaunchScores(Batch batch, Geometry g, const T *query, int first, int count, int capacity,
                         bool useFp16Scores = false, bool allFp32Index = true) {
    if (!useFp16Scores && allFp32Index && g.indexDim == 128 && g.indexHeads <= 8 &&
        (capacity + 7) / 8 <= 65535) {
        const dim3 grid((capacity + 7) / 8, count);
        ScoresFast128<Batch, T><<<grid, 64, 0, cudaStreamPerThread>>>(batch, g, query, first);
    } else {
        const int scoreGridX = std::min((capacity + 7) / 8, 224);
        const dim3 grid(scoreGridX, count);
        if (useFp16Scores) {
            Scores<Batch, true, T><<<grid, 256, 0, cudaStreamPerThread>>>(batch, g, query, first);
        } else {
            Scores<Batch, false, T><<<grid, 256, 0, cudaStreamPerThread>>>(batch, g, query, first);
        }
    }
}

template<int MAX_HEADS, class Batch = Requests, bool Fp16Scores = false, int THREADS = 256, typename T = half>
__global__ __launch_bounds__(THREADS) void ScoresMultiRow(Batch batch, Geometry g, const T * __restrict__ query) {
    using E = QsaElem<T>;
    constexpr int BLOCKS_PER_CTA = THREADS >> 3;
    const Request &r = batch.items[blockIdx.y];
    const int validRows = min(8, r.valid ? min(r.rows, max(0, *r.valid)) : r.rows);
    if (validRows <= 0) return;
    const int baseLen = r.meta[0];
    const int maxBlocks = (baseLen + validRows) / g.ratio;
    const int budgetBlocks = g.budget / g.ratio;
    const int limit = min(maxBlocks, r.capacity);
    if (maxBlocks <= budgetBlocks || blockIdx.x * BLOCKS_PER_CTA >= limit) return;

    __shared__ __align__(16) float sq[8 * MAX_HEADS * 128];
    const int hCount = g.indexHeads;
    const int totalPerRow = hCount * 128;
    const T *qBase = query + uint64_t(r.start) * totalPerRow;

    const int subwarp = threadIdx.x >> 3;
    const int sublane = threadIdx.x & 7;  // 0..7 -> 16 elems per lane
    const int strideBlocks = gridDim.x * BLOCKS_PER_CTA;
    const float invSqrtDim = rsqrtf(128.0f);

    if constexpr (std::is_same_v<T, half>) {
        // Fast SM75 INT8 __dp4a path for planar-per-page INT8 index cache (dtypeMode == 2):
        if (r.indexPages.dtypeMode == 2 && (r.indexPages.rowsPerPage & 3) == 0 &&
            (uintptr_t(r.blocks) & 15u) == 0 && (uintptr_t(qBase) & 7u) == 0) {
            __shared__ float sqSc[8 * MAX_HEADS];
            int8_t *sq8 = reinterpret_cast<int8_t *>(sq);
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int numTH = validRows * hCount;
            for (int th = warp; th < numTH; th += (THREADS >> 5)) {
                const uint2 raw = reinterpret_cast<const uint2 *>(qBase + uint64_t(th) * 128)[lane];
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                }
                const float qSc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float invSc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
                if (lane == 0) sqSc[th] = qSc;
                const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, f0.x * invSc)))));
                const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, f0.y * invSc)))));
                const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, f1.x * invSc)))));
                const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, f1.y * invSc)))));
                reinterpret_cast<uint32_t *>(sq8)[th * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            __syncthreads();

            const int8_t *baseBytes = reinterpret_cast<const int8_t *>(r.blocks);
            const unsigned submask = 0xffu << (threadIdx.x & 24);
            for (int blockBase = blockIdx.x * BLOCKS_PER_CTA; blockBase < limit; blockBase += strideBlocks) {
                const int block = blockBase + subwarp;
                if (block >= limit) break;
                const uint64_t pRow = uint64_t(r.indexPages.Row(block));
                const uint4 kPacked = __ldg(reinterpret_cast<const uint4 *>(
                    baseBytes + r.indexPages.Int8RowByteOff(pRow)) + sublane);
                const float kScale = __ldg(reinterpret_cast<const float *>(
                    baseBytes + r.indexPages.Int8ScaleByteOff(pRow))) * invSqrtDim;

                for (int token = 0; token < validRows; ++token) {
                    const int blocksT = (baseLen + token + 1) / g.ratio;
                    if (blocksT <= budgetBlocks || block >= blocksT) continue;
                    float score = 0.0f;
                    const int baseTH = token * hCount;
#pragma unroll
                    for (int h = 0; h < MAX_HEADS; ++h) {
                        if (h >= hCount) break;
                        const uint4 qPacked = reinterpret_cast<const uint4 *>(sq8 + (baseTH + h) * 128)[sublane];
                        int acc = 0;
                        acc = __dp4a(int(qPacked.x), int(kPacked.x), acc);
                        acc = __dp4a(int(qPacked.y), int(kPacked.y), acc);
                        acc = __dp4a(int(qPacked.z), int(kPacked.z), acc);
                        acc = __dp4a(int(qPacked.w), int(kPacked.w), acc);
                        acc += __shfl_xor_sync(submask, acc, 4);
                        acc += __shfl_xor_sync(submask, acc, 2);
                        acc += __shfl_xor_sync(submask, acc, 1);
                        if (acc > 0) score = fmaf(float(acc), sqSc[baseTH + h], score);
                    }
                    if (sublane == 0) {
                        const float outVal = score * kScale;
                        if constexpr (Fp16Scores) {
                            (reinterpret_cast<uint16_t *>(r.scores) + uint64_t(token) * r.capacity)[block] =
                                QsaFloatToOrderedFp16(outVal);
                        } else {
                            r.scores[uint64_t(token) * r.capacity + block] = outVal;
                        }
                    }
                }
            }
            return;
        }
    }

    const int totalElems = validRows * totalPerRow;
    for (int i = threadIdx.x; i < totalElems; i += THREADS) {
        sq[i] = E::ToFloat(qBase[i]);
    }
    __syncthreads();

    for (int blockBase = blockIdx.x * BLOCKS_PER_CTA; blockBase < limit; blockBase += strideBlocks) {
        const int block = blockBase + subwarp;
        if (block >= limit) break;

        const uint64_t rowBase = uint64_t(r.indexPages.Row(block)) * 128;
        float4 kv0, kv1, kv2, kv3;
        if ((uintptr_t(r.blocks) & 15) == 0) {
            kv0 = r.indexPages.Load4(r.blocks, rowBase, sublane);
            kv1 = r.indexPages.Load4(r.blocks, rowBase, 8 + sublane);
            kv2 = r.indexPages.Load4(r.blocks, rowBase, 16 + sublane);
            kv3 = r.indexPages.Load4(r.blocks, rowBase, 24 + sublane);
        } else {
            auto ld4 = [&](int o) {
                return make_float4(r.indexPages.Load(r.blocks, rowBase + o),
                                   r.indexPages.Load(r.blocks, rowBase + o + 1),
                                   r.indexPages.Load(r.blocks, rowBase + o + 2),
                                   r.indexPages.Load(r.blocks, rowBase + o + 3));
            };
            kv0 = ld4(sublane * 4);
            kv1 = ld4((8 + sublane) * 4);
            kv2 = ld4((16 + sublane) * 4);
            kv3 = ld4((24 + sublane) * 4);
        }

        for (int token = 0; token < validRows; ++token) {
            const int blocksT = (baseLen + token + 1) / g.ratio;
            if (blocksT <= budgetBlocks || block >= blocksT) continue;
            float score = 0.0f;
            const float4 *qTok = reinterpret_cast<const float4*>(sq + token * totalPerRow);
#pragma unroll
            for (int h = 0; h < MAX_HEADS; ++h) {
                if (h >= hCount) break;
                const float4 *qh = qTok + h * 32;
                const float4 q0 = qh[sublane];
                const float4 q1 = qh[8 + sublane];
                const float4 q2 = qh[16 + sublane];
                const float4 q3 = qh[24 + sublane];
                float dot = q0.x * kv0.x + q0.y * kv0.y + q0.z * kv0.z + q0.w * kv0.w;
                dot = fmaf(q1.x, kv1.x, dot); dot = fmaf(q1.y, kv1.y, dot);
                dot = fmaf(q1.z, kv1.z, dot); dot = fmaf(q1.w, kv1.w, dot);
                dot = fmaf(q2.x, kv2.x, dot); dot = fmaf(q2.y, kv2.y, dot);
                dot = fmaf(q2.z, kv2.z, dot); dot = fmaf(q2.w, kv2.w, dot);
                dot = fmaf(q3.x, kv3.x, dot); dot = fmaf(q3.y, kv3.y, dot);
                dot = fmaf(q3.z, kv3.z, dot); dot = fmaf(q3.w, kv3.w, dot);
                const unsigned submask = 0xffu << (threadIdx.x & 24);
                dot += __shfl_xor_sync(submask, dot, 4);
                dot += __shfl_xor_sync(submask, dot, 2);
                dot += __shfl_xor_sync(submask, dot, 1);
                score += fmaxf(dot, 0.f);
            }
            if (sublane == 0) {
                const float outVal = score * invSqrtDim;
                if constexpr (Fp16Scores) {
                    (reinterpret_cast<uint16_t *>(r.scores) + uint64_t(token) * r.capacity)[block] =
                        QsaFloatToOrderedFp16(outVal);
                } else {
                    r.scores[uint64_t(token) * r.capacity + block] = outVal;
                }
            }
        }
    }
}

// SM80+ TF32 Tensor Core multi-row QSA indexer scoring (indexDim=128, indexHeads=4, <=8 rows/req).
// Losslessly converts FP16 queries and rounds FP32 compressed keys to TF32 (preserving full FP32 exponent
// range and FP32 accumulation), applying exact per-token causal mask and paged/non-paged block mapping.
template<class Batch = Requests, int WARPS = 4, typename T = half>
__global__ __launch_bounds__(WARPS * 32, 4)
void ScoresMultiRowMmaTf32(Batch batch, Geometry g, const T * __restrict__ query) {
    using E = QsaElem<T>;
    using Vec2 = typename E::Vec2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    constexpr int THREADS = WARPS * 32;
    constexpr int BLOCKS_PER_CTA = WARPS * 8;
    const Request &r = batch.items[blockIdx.y];
    const int validRows = r.valid ? min(r.rows, max(0, *r.valid)) : r.rows;
    if (validRows <= 0 || validRows > 8) return;
    const int baseLen = r.meta[0];
    const int maxBlocks = min((baseLen + validRows) / g.ratio, r.capacity);
    const int budgetBlocks = g.budget / g.ratio;
    const int ctaBlkBase = blockIdx.x * BLOCKS_PER_CTA;
    if (maxBlocks <= budgetBlocks || ctaBlkBase >= maxBlocks) return;

    __shared__ __align__(16) uint4 sQ[32][16]; // 8 KB: up to 8 tokens x 4 heads x 128 half
    const uint4 *qSrc = reinterpret_cast<const uint4 *>(query + uint64_t(r.start) * 4 * 128);
    const int totalU4 = validRows * 4 * 16;
    for (int i = threadIdx.x; i < 512; i += THREADS) {
        reinterpret_cast<uint4 *>(sQ)[i] = (i < totalU4) ? __ldg(qSrc + i) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2; // 0..7
    const int tid4 = lane & 3;   // 0..3
    const int blkBase = ctaBlkBase + warp * 8;
    if (blkBase >= maxBlocks) return;

    const int myBlk = min(blkBase + group, maxBlocks - 1);
    const float *bp = r.blocks + uint64_t(r.indexPages.Row(myBlk)) * 128;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(r.blocks) & 15u) == 0u;

    auto toTf32 = [](float x) -> uint32_t {
        uint32_t out;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
        return out;
    };
    auto mmaTf32 = [](float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    };

    float acc0[4]{}, acc1[4]{};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int kOff4 = c * 8 + tid4 * 2;
        float4 f0, f1;
        if (aligned16) {
            const float4 *bv = reinterpret_cast<const float4 *>(bp);
            f0 = __ldg(bv + kOff4 + 0);
            f1 = __ldg(bv + kOff4 + 1);
        } else {
            const int o0 = kOff4 * 4, o1 = (kOff4 + 1) * 4;
            f0 = make_float4(bp[o0], bp[o0 + 1], bp[o0 + 2], bp[o0 + 3]);
            f1 = make_float4(bp[o1], bp[o1 + 1], bp[o1 + 2], bp[o1 + 3]);
        }
        // Split each FP32 key into kHi + kLo in TF32 (21-bit combined mantissa; FP16 query is lossless in TF32).
        auto splitLo = [&](float f, uint32_t hi) -> uint32_t {
            const float rem = ((hi & 0x7f800000u) == 0x7f800000u) ? 0.0f : (f - __uint_as_float(hi));
            return toTf32(rem);
        };
        const uint32_t b0Hi[4] = {toTf32(f0.x), toTf32(f0.z), toTf32(f1.x), toTf32(f1.z)};
        const uint32_t b1Hi[4] = {toTf32(f0.y), toTf32(f0.w), toTf32(f1.y), toTf32(f1.w)};
        const uint32_t b0Lo[4] = {splitLo(f0.x, b0Hi[0]), splitLo(f0.z, b0Hi[1]),
                                  splitLo(f1.x, b0Hi[2]), splitLo(f1.z, b0Hi[3])};
        const uint32_t b1Lo[4] = {splitLo(f0.y, b1Hi[0]), splitLo(f0.w, b1Hi[1]),
                                  splitLo(f1.y, b1Hi[2]), splitLo(f1.w, b1Hi[3])};
        const int u4Off = c * 4 + tid4;
        auto doTile = [&](float (&acc)[4], int rBase) {
            const uint4 q0 = sQ[rBase + group][u4Off];
            const uint4 q1 = sQ[rBase + group + 8][u4Off];
            const uint32_t q0w[4] = {q0.x, q0.y, q0.z, q0.w};
            const uint32_t q1w[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 a0f = E::ToFloat2(*reinterpret_cast<const Vec2 *>(&q0w[p]));
                const float2 a1f = E::ToFloat2(*reinterpret_cast<const Vec2 *>(&q1w[p]));
                const uint32_t a[4] = {__float_as_uint(a0f.x), __float_as_uint(a1f.x),
                                       __float_as_uint(a0f.y), __float_as_uint(a1f.y)};
                mmaTf32(acc, a, b0Hi[p], b1Hi[p]);
                mmaTf32(acc, a, b0Lo[p], b1Lo[p]);
            }
        };
        doTile(acc0, 0);
        if (validRows > 4) doTile(acc1, 16);
    }

    const float invS = rsqrtf(128.0f);
    auto reduceEmit = [&](float (&acc)[4], int tokBase) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = fmaxf(acc[j], 0.0f);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            const int tok = tokBase + (group >> 2) + (j >= 2 ? 2 : 0);
            const int blk = blkBase + tid4 * 2 + (j & 1);
            if ((group & 3) == 0 && tok < validRows) {
                const int blocksT = (baseLen + tok + 1) / g.ratio;
                if (blocksT > budgetBlocks && blk < blocksT && blk < r.capacity) {
                    r.scores[uint64_t(tok) * r.capacity + blk] = v * invS;
                }
            }
        }
    };
    reduceEmit(acc0, 0);
    if (validRows > 4) reduceEmit(acc1, 4);
#endif
}

template<class Batch>
__device__ __forceinline__ void WriteSelectedIndices(const Batch &batch, Geometry g, const Request &r,
        int row, int length, const int32_t *blocks, int32_t *indices, const int32_t *pagedBatchMeta) {
    const int complete = length / g.ratio, selected = g.budget / g.ratio;
    const int width = g.budget + g.ratio - 1;
    const int chosen = min(complete, selected) * g.ratio;
    if (g.pagedDecode) {
        const int pageCount = (chosen + length % g.ratio + g.ratio - 1) / g.ratio;
        uint64_t base = uint64_t(row) * (selected + 1);
        if (pagedBatchMeta && batch.count > 1) {
            const int *qptr = pagedBatchMeta + size_t(batch.first) * FastllmQwen4PagedDecodeMeta::batchStride;
            base = uint64_t(batch.first) * (selected + 1) + qptr[batch.count + 1 + row - batch.first];
        }
        for (int i = threadIdx.x; i < pageCount; i += blockDim.x) {
            const int tok = (i < chosen / g.ratio ? blocks[i] : complete) * g.ratio;
            const int physical = r.address.keyPages[tok / r.address.pageLen];
            indices[base + i] = physical * (r.address.pageLen / g.ratio) + tok % r.address.pageLen / g.ratio;
        }
        return;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        indices[uint64_t(row) * width + i] = i < chosen ? blocks[i / g.ratio] * g.ratio + i % g.ratio :
            i - chosen < length % g.ratio ? complete * g.ratio + i - chosen : -1;
}

template<bool Fast, class Batch, bool Fp16Scores = false>
__global__ __launch_bounds__((Fast ? 512 : 256), (Fast ? 2 : 1)) void SelectExpand(Batch batch, Geometry g, int32_t *indices, int32_t *pagedBatchMeta, int firstRow) {
    const int row = firstRow + blockIdx.x;
    const Request &r = batch.Find(row);
    const int token = row - r.start, selected = g.budget / g.ratio;
    const int width = g.budget + g.ratio - 1;
    const int length = r.valid && token >= *r.valid ? 0 : r.meta[0] + token + 1;
    const int complete = length / g.ratio;
    int32_t *blocks = r.selected + uint64_t(token) * selected;
    if (!g.pagedDecode && complete <= selected) {
        for (int i = threadIdx.x; i < selected; i += blockDim.x) blocks[i] = i < complete ? i : -1;
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            indices[uint64_t(row) * width + i] = i < length ? i : -1;
        return;
    }
    if constexpr (Fp16Scores) {
        Qwen4QSADecodeHalfTopK2PassRow(
            reinterpret_cast<const uint16_t *>(r.scores) + uint64_t(token) * r.capacity,
            blocks, complete, selected);
    } else if constexpr (Fast) {
        Qwen4QSARadixSelectFast2PassRow<512, 2048>(r.scores + uint64_t(token) * r.capacity, blocks, complete, selected);
    } else if (complete <= 2048) {
        Qwen4QSARadixSelectRow<8>(r.scores + uint64_t(token) * r.capacity, blocks, complete, selected);
    } else if (complete <= 4096) {
        Qwen4QSARadixSelectRow<16>(r.scores + uint64_t(token) * r.capacity, blocks, complete, selected);
    } else {
        Qwen4QSARadixSelectRow<0>(r.scores + uint64_t(token) * r.capacity, blocks, complete, selected);
    }
    __syncthreads();
    WriteSelectedIndices(batch, g, r, row, length, blocks, indices, pagedBatchMeta);
}

// Zero-sort 11-bit early-exit order-preserving register-cached TopK + fused expand (ratio=4, complete<=8192).
// Eliminates 0.0f atomic contention via warp-reduced zero counting, early-exits on zero/unique pivots,
// compacts Pass-0 pivot bin into smem (<= 1024 candidates) for fast 128-bin sub-passes, and emits in
// a single packed scan for complete <= 4096 (MAX_CHUNKS=1).
// Exact ascending index order and smallest-index tie-breaking identical to SelectExpand.
template<class Batch, int THREADS = 512, int MAX_CHUNKS = 1>
__global__ __launch_bounds__(THREADS, 2) void SelectExpandZeroSort(
        Batch batch, Geometry g, int32_t * __restrict__ indices, int32_t * __restrict__ pagedBatchMeta, int firstRow) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int row = firstRow + blockIdx.x;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int selected = g.budget / g.ratio;
    const int width = g.budget + g.ratio - 1;
    const int length = r.valid && token >= *r.valid ? 0 : r.meta[0] + token + 1;
    const int complete = length / g.ratio;
    int32_t *blocks = r.selected + uint64_t(token) * selected;
    const int tid = threadIdx.x;

    if (complete <= selected) {
        for (int i = tid; i < selected; i += THREADS) blocks[i] = i < complete ? i : -1;
        if (!g.pagedDecode) {
            for (int i = tid; i < width; i += THREADS)
                indices[uint64_t(row) * width + i] = i < length ? i : -1;
            return;
        }
        __syncthreads();
        WriteSelectedIndices(batch, g, r, row, length, blocks, indices, pagedBatchMeta);
        return;
    }

    constexpr int ITEMS = 8;
    constexpr int CHUNK_ELEMS = THREADS * ITEMS; // 4096
    if (complete > CHUNK_ELEMS * MAX_CHUNKS || selected > 512 || g.ratio != 4) {
        Qwen4QSARadixSelectFast2PassRow<512, 2048>(r.scores + uint64_t(token) * r.capacity, blocks, complete, selected);
        __syncthreads();
        WriteSelectedIndices(batch, g, r, row, length, blocks, indices, pagedBatchMeta);
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int WARPS = THREADS / 32;
    const float *inRow = r.scores + uint64_t(token) * r.capacity;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(inRow) & 15u) == 0u;
    const int numChunks = (complete + CHUNK_ELEMS - 1) / CHUNK_ELEMS;

    uint32_t keys[MAX_CHUNKS][ITEMS];
    uint32_t localZero = 0u;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warpSums[WARPS];
    __shared__ uint32_t cand[1024];
    __shared__ uint32_t shPrefix, shRem, shStrictHi, shBucketCnt, shZeroCnt, shCandCnt;

    hist[tid] = 0u;
    hist[tid + 512] = 0u;
    hist[tid + 1024] = 0u;
    hist[tid + 1536] = 0u;
    if (tid == 0) {
        shPrefix = 0u; shRem = (uint32_t)selected; shStrictHi = 0u;
        shBucketCnt = 0u; shZeroCnt = 0u; shCandCnt = 0u;
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        if (c < numChunks) {
            const int base = c * CHUNK_ELEMS + tid * ITEMS;
            if (aligned16 && base + 7 < complete) {
                const float4 v0 = *reinterpret_cast<const float4 *>(inRow + base);
                const float4 v1 = *reinterpret_cast<const float4 *>(inRow + base + 4);
                keys[c][0] = Qwen4QSAOrderedFloatBits(v0.x);
                keys[c][1] = Qwen4QSAOrderedFloatBits(v0.y);
                keys[c][2] = Qwen4QSAOrderedFloatBits(v0.z);
                keys[c][3] = Qwen4QSAOrderedFloatBits(v0.w);
                keys[c][4] = Qwen4QSAOrderedFloatBits(v1.x);
                keys[c][5] = Qwen4QSAOrderedFloatBits(v1.y);
                keys[c][6] = Qwen4QSAOrderedFloatBits(v1.z);
                keys[c][7] = Qwen4QSAOrderedFloatBits(v1.w);
#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    const uint32_t k = keys[c][j];
                    if (k == 0x80000000u) ++localZero;
                    else atomicAdd(&hist[k >> 21], 1u);
                }
            } else {
#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    if (base + j < complete) {
                        const uint32_t k = Qwen4QSAOrderedFloatBits(inRow[base + j]);
                        keys[c][j] = k;
                        if (k == 0x80000000u) ++localZero;
                        else atomicAdd(&hist[k >> 21], 1u);
                    } else {
                        keys[c][j] = 0u;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        localZero += __shfl_down_sync(0xffffffffu, localZero, off);
    }
    if (lane == 0 && localZero > 0u) {
        atomicAdd(&hist[0x400u], localZero);
        atomicAdd(&shZeroCnt, localZero);
    }
    __syncthreads();

    // Pass 0 descending prefix sum over 2048 bins (4 bins per thread).
    {
        const int baseBin = 2047 - tid * 4;
        const uint32_t v0 = hist[baseBin];
        const uint32_t v1 = hist[baseBin - 1];
        const uint32_t v2 = hist[baseBin - 2];
        const uint32_t v3 = hist[baseBin - 3];
        const uint32_t localSum = v0 + v1 + v2 + v3;
        uint32_t wScan = localSum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
            if (lane >= off) wScan += t;
        }
        if (lane == 31) warpSums[warp] = wScan;
        __syncthreads();
        if (tid < WARPS) {
            uint32_t ws = warpSums[tid];
#pragma unroll
            for (int off = 1; off < WARPS; off <<= 1) {
                const uint32_t t = __shfl_up_sync(0xffffu, ws, off);
                if (tid >= off) ws += t;
            }
            warpSums[tid] = ws;
        }
        __syncthreads();
        const uint32_t curRem = (uint32_t)selected;
        const uint32_t exclT = (wScan - localSum) + (warp > 0 ? warpSums[warp - 1] : 0u);
        if (exclT < curRem && exclT + localSum >= curRem) {
            const uint32_t vs[4] = {v0, v1, v2, v3};
            uint32_t acc = exclT;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (acc < curRem && acc + vs[j] >= curRem) {
                    const uint32_t bin = (uint32_t)(baseBin - j);
                    shPrefix = bin << 21;
                    shRem = curRem - acc;
                    shStrictHi = acc;
                    shBucketCnt = vs[j];
                    break;
                }
                acc += vs[j];
            }
        }
        __syncthreads();
    }

    bool done = (shPrefix == 0x80000000u && shBucketCnt == shZeroCnt);

    if (!done && shBucketCnt == 1u) {
        const uint32_t p0 = shPrefix;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (c < numChunks) {
                const int base = c * CHUNK_ELEMS + tid * ITEMS;
#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    if (base + j < complete && (keys[c][j] & 0xffe00000u) == p0) shPrefix = keys[c][j];
                }
            }
        }
        __syncthreads();
        done = true;
    }

    if (!done && shBucketCnt <= 1024u) {
        const uint32_t p0 = shPrefix;
#pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (c < numChunks) {
                const int base = c * CHUNK_ELEMS + tid * ITEMS;
#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    if (base + j < complete && (keys[c][j] & 0xffe00000u) == p0) {
                        cand[atomicAdd(&shCandCnt, 1u)] = keys[c][j];
                    }
                }
            }
        }
        __syncthreads();
        const uint32_t nCand = shCandCnt;
        constexpr int cShifts[3] = {14, 7, 0};
        constexpr uint32_t cPmasks[3] = {0xffe00000u, 0xffffc000u, 0xffffff80u};
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            if (tid < 128) hist[tid] = 0u;
            __syncthreads();
            const uint32_t curP = shPrefix;
            const uint32_t curRem = shRem;
            for (uint32_t i = tid; i < nCand; i += THREADS) {
                const uint32_t k = cand[i];
                if (pass == 0 || (k & cPmasks[pass]) == curP) {
                    atomicAdd(&hist[(k >> cShifts[pass]) & 0x7fu], 1u);
                }
            }
            __syncthreads();
            if (tid < 128) {
                const uint32_t bin = 127u - tid;
                const uint32_t cnt = hist[bin];
                uint32_t wScan = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
                    if (lane >= off) wScan += t;
                }
                if (lane == 31) warpSums[warp] = wScan;
            }
            __syncthreads();
            if (tid < 4) {
                uint32_t ws = warpSums[tid];
                const uint32_t t1 = __shfl_up_sync(0xfu, ws, 1); if (tid >= 1) ws += t1;
                const uint32_t t2 = __shfl_up_sync(0xfu, ws, 2); if (tid >= 2) ws += t2;
                warpSums[tid] = ws;
            }
            __syncthreads();
            if (tid < 128) {
                const uint32_t bin = 127u - tid;
                const uint32_t cnt = hist[bin];
                uint32_t wScan = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
                    if (lane >= off) wScan += t;
                }
                const uint32_t excl = (wScan - cnt) + (warp > 0 ? warpSums[warp - 1] : 0u);
                if (excl < curRem && excl + cnt >= curRem) {
                    shPrefix = curP | (bin << cShifts[pass]);
                    shRem = curRem - excl;
                    shStrictHi += excl;
                    shBucketCnt = cnt;
                }
            }
            __syncthreads();
            if (pass < 2 && shBucketCnt == 1u) {
                const uint32_t pNow = shPrefix;
                const uint32_t mNow = cPmasks[pass + 1];
                for (uint32_t i = tid; i < nCand; i += THREADS) {
                    const uint32_t k = cand[i];
                    if ((k & mNow) == pNow) shPrefix = k;
                }
                __syncthreads();
                break;
            }
        }
        done = true;
    }

    if (!done) {
        constexpr int shifts[2] = {10, 0};
        constexpr uint32_t bmasks[2] = {0x7ffu, 0x3ffu};
        constexpr uint32_t pmasks[2] = {0xffe00000u, 0xfffffc00u};
        constexpr int nbins[2] = {2048, 1024};
        for (int pass = 0; pass < 2; ++pass) {
            const int nb = nbins[pass];
            for (int i = tid; i < nb; i += THREADS) hist[i] = 0u;
            __syncthreads();
            const uint32_t curP = shPrefix;
            const uint32_t curRem = shRem;
#pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) {
                if (c < numChunks) {
                    const int base = c * CHUNK_ELEMS + tid * ITEMS;
#pragma unroll
                    for (int j = 0; j < ITEMS; ++j) {
                        if (base + j < complete) {
                            const uint32_t k = keys[c][j];
                            if ((k & pmasks[pass]) == curP) {
                                atomicAdd(&hist[(k >> shifts[pass]) & bmasks[pass]], 1u);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            const int bpt = nb / THREADS;
            const int baseBin = (nb - 1) - tid * bpt;
            uint32_t v[4];
            uint32_t localSum = 0u;
            for (int j = 0; j < bpt; ++j) { v[j] = hist[baseBin - j]; localSum += v[j]; }
            uint32_t wScan = localSum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
                if (lane >= off) wScan += t;
            }
            if (lane == 31) warpSums[warp] = wScan;
            __syncthreads();
            if (tid < WARPS) {
                uint32_t ws = warpSums[tid];
#pragma unroll
                for (int off = 1; off < WARPS; off <<= 1) {
                    const uint32_t t = __shfl_up_sync(0xffffu, ws, off);
                    if (tid >= off) ws += t;
                }
                warpSums[tid] = ws;
            }
            __syncthreads();
            const uint32_t exclT = (wScan - localSum) + (warp > 0 ? warpSums[warp - 1] : 0u);
            if (exclT < curRem && exclT + localSum >= curRem) {
                uint32_t acc = exclT;
                for (int j = 0; j < bpt; ++j) {
                    if (acc < curRem && acc + v[j] >= curRem) {
                        const uint32_t bin = (uint32_t)(baseBin - j);
                        shPrefix = curP | (bin << shifts[pass]);
                        shRem = curRem - acc;
                        shStrictHi += acc;
                        shBucketCnt = v[j];
                        break;
                    }
                    acc += v[j];
                }
            }
            __syncthreads();
            if (pass == 0 && shBucketCnt == 1u) {
                const uint32_t pNow = shPrefix;
#pragma unroll
                for (int c = 0; c < MAX_CHUNKS; ++c) {
                    if (c < numChunks) {
                        const int base = c * CHUNK_ELEMS + tid * ITEMS;
#pragma unroll
                        for (int j = 0; j < ITEMS; ++j) {
                            if (base + j < complete && (keys[c][j] & 0xfffffc00u) == pNow) shPrefix = keys[c][j];
                        }
                    }
                }
                __syncthreads();
                break;
            }
        }
    }

    const uint32_t pivot = shPrefix;
    const uint32_t tiesNeeded = (uint32_t)selected - shStrictHi;

    uint64_t pagedBase = 0;
    int32_t *idxOut = nullptr;
    if (g.pagedDecode) {
        pagedBase = uint64_t(row) * (selected + 1);
        if (pagedBatchMeta && batch.count > 1) {
            const int *qptr = pagedBatchMeta + size_t(batch.first) * FastllmQwen4PagedDecodeMeta::batchStride;
            pagedBase = uint64_t(batch.first) * (selected + 1) + qptr[batch.count + 1 + row - batch.first];
        }
    } else {
        idxOut = indices + uint64_t(row) * width;
    }

    uint32_t carryHi = 0u, carryEq = 0u;
#pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        if (c < numChunks) {
            const int base = c * CHUNK_ELEMS + tid * ITEMS;
            uint32_t hiMask = 0u, eqMask = 0u;
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                if (base + j < complete) {
                    if (keys[c][j] > pivot) hiMask |= (1u << j);
                    else if (keys[c][j] == pivot) eqMask |= (1u << j);
                }
            }
            const uint32_t packed = (__popc(hiMask) << 16) | __popc(eqMask);
            uint32_t wScan = packed;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
                if (lane >= off) wScan += t;
            }
            if (lane == 31) warpSums[warp] = wScan;
            __syncthreads();
            if (tid < WARPS) {
                uint32_t ws = warpSums[tid];
#pragma unroll
                for (int off = 1; off < WARPS; off <<= 1) {
                    const uint32_t t = __shfl_up_sync(0xffffu, ws, off);
                    if (tid >= off) ws += t;
                }
                warpSums[tid] = ws;
            }
            __syncthreads();
            const uint32_t excl = (wScan - packed) + (warp > 0 ? warpSums[warp - 1] : 0u);
            uint32_t curHi = carryHi + (excl >> 16);
            uint32_t curEq = carryEq + (excl & 0xffffu);
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int32_t emitPos = -1;
                if (hiMask & (1u << j)) {
                    emitPos = (int32_t)(curHi + min(curEq, tiesNeeded));
                    ++curHi;
                } else if (eqMask & (1u << j)) {
                    if (curEq < tiesNeeded) emitPos = (int32_t)(curHi + curEq);
                    ++curEq;
                }
                if (emitPos >= 0) {
                    const int32_t bIdx = base + j;
                    blocks[emitPos] = bIdx;
                    if (g.pagedDecode) {
                        const int tok = bIdx * 4;
                        const int physical = r.address.keyPages[tok / r.address.pageLen];
                        indices[pagedBase + emitPos] = physical * (r.address.pageLen / 4) + (tok % r.address.pageLen) / 4;
                    } else {
                        const int32_t t0 = bIdx * 4;
                        idxOut[emitPos * 4 + 0] = t0;
                        idxOut[emitPos * 4 + 1] = t0 + 1;
                        idxOut[emitPos * 4 + 2] = t0 + 2;
                        idxOut[emitPos * 4 + 3] = t0 + 3;
                    }
                }
            }
            const uint32_t tot = warpSums[WARPS - 1];
            carryHi += (tot >> 16);
            carryEq += (tot & 0xffffu);
            if (c + 1 < numChunks) __syncthreads();
        }
    }

    const int tail = length & 3;
    if (g.pagedDecode) {
        if (tid == 0 && tail > 0) {
            const int tok = complete * 4;
            const int physical = r.address.keyPages[tok / r.address.pageLen];
            indices[pagedBase + selected] = physical * (r.address.pageLen / 4) + (tok % r.address.pageLen) / 4;
        }
    } else if (tid < 3) {
        idxOut[selected * 4 + tid] = (tid < tail) ? (complete * 4 + tid) : -1;
    }
#endif
}

// SM80+ single-chunk 1-pass exponent-anchored replicated-histogram TopK + coalesced expand
// (ratio=4, selected<=512, complete <= 256*ITEMS).
// A coarse histogram finds the cutoff bin. Rank small boundary bins directly and
// use exact radix selection for larger bins. Ties prefer the lowest block index.
template<class Batch, int ITEMS = 10>
__global__ __launch_bounds__(256, 3) void SelectExpandFast1Pass(
        Batch batch, Geometry g, int32_t * __restrict__ indices, int32_t * __restrict__ pagedBatchMeta, int firstRow) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int THREADS = 256;
    constexpr int WARPS = THREADS / 32; // 8
    constexpr int COPIES = 4;

    const int row = firstRow + blockIdx.x;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int selected = g.budget / g.ratio;
    const int width = g.budget + g.ratio - 1;
    const int length = r.valid && token >= *r.valid ? 0 : r.meta[0] + token + 1;
    const int complete = min(length / g.ratio, r.capacity);
    int32_t *blocks = r.selected + uint64_t(token) * selected;
    const int tid = threadIdx.x;

    if (complete <= selected) {
        for (int i = tid; i < selected; i += THREADS) blocks[i] = i < complete ? i : -1;
        if (!g.pagedDecode) {
            for (int i = tid; i < width; i += THREADS)
                indices[uint64_t(row) * width + i] = i < length ? i : -1;
            return;
        }
        __syncthreads();
        WriteSelectedIndices(batch, g, r, row, length, blocks, indices, pagedBatchMeta);
        return;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int copy = warp & (COPIES - 1);
    const float *inRow = r.scores + uint64_t(token) * r.capacity;
    const int perT = (complete + 255) >> 8; // <= ITEMS
    const int base = tid * perT;
    const int myCnt = max(0, min(perT, complete - base));

    __shared__ __align__(8) uint32_t hist[COPIES][256]; // 4 KB (reused for bKeys[256] and sBlocks[512])
    __shared__ uint32_t warpBuf[WARPS];
    __shared__ uint32_t warpPos[WARPS];
    __shared__ uint32_t warpZero[WARPS];
    __shared__ uint32_t shMax, shPosCnt, shZeroCnt;
    __shared__ uint32_t shCutoff, shRem, shBoundary, shBCnt;
    __shared__ uint32_t shSubBin, shSubExcl;
    __shared__ uint64_t shPivotKey;

#pragma unroll
    for (int i = 0; i < COPIES; ++i) hist[i][tid] = 0u;

    uint32_t keys[ITEMS];
    uint32_t localMax = 0u;
    uint32_t localPos = 0u;
    uint32_t localZero = 0u;

#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (j < myCnt) {
            const uint32_t k = Qwen4QSAOrderedFloatBits(__ldg(inRow + base + j));
            keys[j] = k;
            localMax = max(localMax, k);
            if (k > 0x80000000u) ++localPos;
            else if (k == 0x80000000u) ++localZero;
        } else {
            keys[j] = 0u;
        }
    }

    localMax = __reduce_max_sync(0xffffffffu, localMax);
    localPos = __reduce_add_sync(0xffffffffu, localPos);
    localZero = __reduce_add_sync(0xffffffffu, localZero);
    if (lane == 0) {
        warpBuf[warp] = localMax;
        warpPos[warp] = localPos;
        warpZero[warp] = localZero;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t m = __reduce_max_sync(0xffffffffu, tid < WARPS ? warpBuf[tid] : 0u);
        const uint32_t pCnt = __reduce_add_sync(0xffffffffu, tid < WARPS ? warpPos[tid] : 0u);
        const uint32_t zCnt = __reduce_add_sync(0xffffffffu, tid < WARPS ? warpZero[tid] : 0u);
        if (tid == 0) {
            shMax = m;
            shPosCnt = pCnt;
            shZeroCnt = zCnt;
            shBCnt = 0u;
        }
    }
    __syncthreads();

    auto scan256Desc = [&](uint32_t &outExcl, uint32_t &outCnt) {
        const uint32_t myBin = 255u - uint32_t(tid);
        const uint32_t cnt = hist[0][myBin] + hist[1][myBin] + hist[2][myBin] + hist[3][myBin];
        uint32_t wScan = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, o);
            if (lane >= o) wScan += t;
        }
        if (lane == 31) warpBuf[warp] = wScan;
        __syncthreads();
        if (tid < WARPS) {
            uint32_t ws = warpBuf[tid];
#pragma unroll
            for (int o = 1; o < WARPS; o <<= 1) {
                const uint32_t t = __shfl_up_sync(0xffu, ws, o);
                if (tid >= o) ws += t;
            }
            warpBuf[tid] = ws;
        }
        __syncthreads();
        outCnt = cnt;
        outExcl = (wScan - cnt) + (warp > 0 ? warpBuf[warp - 1] : 0u);
    };

    const uint32_t posCnt = shPosCnt;
    const uint32_t zeroCnt = shZeroCnt;
    const uint32_t maxKey = shMax;
    const uint32_t baseKey = (maxKey > (0x80000000u + (4u << 23))) ? (maxKey - (4u << 23)) : 0x80000000u;
    auto posBinOf = [baseKey](uint32_t k) -> uint32_t {
        return (k <= baseKey) ? 0u : min(255u, (k - baseKey) >> 17);
    };

    bool usePivot32 = false;
    bool takeAllCutoff = false;
    uint32_t cutoff = 0u;
    uint64_t pivotKey64 = 0ull;
    uint32_t pivot32 = 0u;
    uint32_t tiesNeeded = 0u;

    bool radix = false;
    uint32_t radixRank = uint32_t(selected);
    if (posCnt <= uint32_t(selected) && posCnt + zeroCnt >= uint32_t(selected)) {
        usePivot32 = true;
        pivot32 = 0x80000000u;
        tiesNeeded = uint32_t(selected) - posCnt;

    } else if (posCnt > uint32_t(selected)) {
        uint32_t localBin0 = 0u;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (j < myCnt) {
                const uint32_t k = keys[j];
                if (k > 0x80000000u) {
                    const uint32_t b = posBinOf(k);
                    if (b == 0u) ++localBin0;
                    else atomicAdd(&hist[copy][b], 1u);
                }
            }
        }
        localBin0 = __reduce_add_sync(0xffffffffu, localBin0);
        if (lane == 0 && localBin0) atomicAdd(&hist[copy][0], localBin0);
        __syncthreads();

        uint32_t excl = 0u, cnt = 0u;
        scan256Desc(excl, cnt);
        if (excl < uint32_t(selected) && excl + cnt >= uint32_t(selected)) {
            shCutoff = 255u - uint32_t(tid);
            shRem = uint32_t(selected) - excl;
            shBoundary = cnt;
        }
        __syncthreads();

        cutoff = shCutoff;
        const uint32_t rem = shRem;
        const uint32_t boundary = shBoundary;
        takeAllCutoff = (rem == boundary);

        if (!takeAllCutoff && boundary <= 256u) {
            uint64_t *bKeys = reinterpret_cast<uint64_t *>(&hist[0][0]);
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                if (j < myCnt) {
                    const uint32_t k = keys[j];
                    if (k > 0x80000000u && posBinOf(k) == cutoff) {
                        const uint32_t pos = atomicAdd(&shBCnt, 1u);
                        bKeys[pos] = (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(base + j));
                    }
                }
            }
            __syncthreads();
            if (uint32_t(tid) < boundary) {
                const uint64_t my = bKeys[tid];
                uint32_t better = 0u;
                for (uint32_t p = 0; p < boundary; ++p) better += uint32_t(bKeys[p] > my);
                if (better == rem - 1u) shPivotKey = my;
            }
            __syncthreads();
            pivotKey64 = shPivotKey;
        } else if (!takeAllCutoff) {
            radix = true;
            radixRank = rem;
        }
    } else {
        radix = true;
    }

    if (radix) {
        usePivot32 = true;
        uint32_t prefix = 0u;
        uint32_t curRem = radixRank;
        const bool restrictBin = posCnt > uint32_t(selected);
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t pmask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
#pragma unroll
            for (int i = 0; i < COPIES; ++i) hist[i][tid] = 0u;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                if (j < myCnt) {
                    const uint32_t k = keys[j];
                    if ((k & pmask) == prefix &&
                        (!restrictBin || (k > 0x80000000u && posBinOf(k) == cutoff))) {
                        atomicAdd(&hist[copy][(k >> shift) & 255u], 1u);
                    }
                }
            }
            __syncthreads();
            uint32_t exclSub = 0u, cntSub = 0u;
            scan256Desc(exclSub, cntSub);
            if (exclSub < curRem && exclSub + cntSub >= curRem) {
                shSubBin = 255u - uint32_t(tid);
                shSubExcl = exclSub;
            }
            __syncthreads();
            prefix |= (shSubBin << shift);
            curRem -= shSubExcl;
        }
        pivot32 = prefix;
        tiesNeeded = curRem;
    }

    uint32_t hiMask = 0u, eqMask = 0u;
    if (!usePivot32) {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (j < myCnt) {
                const uint32_t k = keys[j];
                if (k > 0x80000000u) {
                    const uint32_t b = posBinOf(k);
                    bool take = (b > cutoff);
                    if (b == cutoff) {
                        if (takeAllCutoff) take = true;
                        else {
                            const uint64_t k64 = (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(base + j));
                            take = (k64 >= pivotKey64);
                        }
                    }
                    if (take) hiMask |= (1u << j);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            if (j < myCnt) {
                const uint32_t k = keys[j];
                if (k > pivot32) hiMask |= (1u << j);
                else if (k == pivot32) eqMask |= (1u << j);
            }
        }
    }

    const uint32_t packed = (__popc(hiMask) << 16) | __popc(eqMask);
    uint32_t wScan = packed;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, wScan, off);
        if (lane >= off) wScan += t;
    }
    if (lane == 31) warpBuf[warp] = wScan;
    __syncthreads();
    if (tid < WARPS) {
        uint32_t ws = warpBuf[tid];
#pragma unroll
        for (int off = 1; off < WARPS; off <<= 1) {
            const uint32_t t = __shfl_up_sync(0xffu, ws, off);
            if (tid >= off) ws += t;
        }
        warpBuf[tid] = ws;
    }
    __syncthreads();

    int32_t *sBlocks = reinterpret_cast<int32_t *>(&hist[0][0]); // 2 KB inside 4 KB hist
    const uint32_t excl = (wScan - packed) + (warp > 0 ? warpBuf[warp - 1] : 0u);
    uint32_t curHi = excl >> 16;
    uint32_t curEq = excl & 0xffffu;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int32_t emitPos = -1;
        if (hiMask & (1u << j)) {
            emitPos = (int32_t)(curHi + min(curEq, tiesNeeded));
            ++curHi;
        } else if (eqMask & (1u << j)) {
            if (curEq < tiesNeeded) emitPos = (int32_t)(curHi + curEq);
            ++curEq;
        }
        if (emitPos >= 0) {
            const int32_t bIdx = base + j;
            sBlocks[emitPos] = bIdx;
            blocks[emitPos] = bIdx;
        }
    }
    __syncthreads();

    const int tail = length & 3;
    if (g.pagedDecode) {
        uint64_t pagedBase = uint64_t(row) * (selected + 1);
        if (pagedBatchMeta && batch.count > 1) {
            const int *qptr = pagedBatchMeta + size_t(batch.first) * FastllmQwen4PagedDecodeMeta::batchStride;
            pagedBase = uint64_t(batch.first) * (selected + 1) + qptr[batch.count + 1 + row - batch.first];
        }
        for (int i = tid; i < selected; i += THREADS) {
            const int tok = sBlocks[i] * 4;
            const int physical = r.address.keyPages[tok / r.address.pageLen];
            indices[pagedBase + i] = physical * (r.address.pageLen / 4) + (tok % r.address.pageLen) / 4;
        }
        if (tid == 0 && tail > 0) {
            const int tok = complete * 4;
            const int physical = r.address.keyPages[tok / r.address.pageLen];
            indices[pagedBase + selected] = physical * (r.address.pageLen / 4) + (tok % r.address.pageLen) / 4;
        }
    } else {
        int32_t *idxOut = indices + uint64_t(row) * width;
        const int totalIdx = selected * 4;
        for (int i = tid; i < totalIdx; i += THREADS) {
            idxOut[i] = sBlocks[i >> 2] * 4 + (i & 3);
        }
        if (tid < 3) {
            idxOut[totalIdx + tid] = (tid < tail) ? (complete * 4 + tid) : -1;
        }
    }
#endif
}

template<class Batch>
static void LaunchSelectExpand(Batch batch, Geometry g, int32_t *indices, int32_t *meta,
                               int first, int count, int capacity, bool useFp16Scores = false) {
    if (useFp16Scores) {
        SelectExpand<false, Batch, true><<<count, 256, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
        return;
    }
    if (g.ratio == 4 && g.budget / g.ratio <= 512) {
        if (capacity <= 2560 && Qwen4HasKernelImage<SelectExpandFast1Pass<Batch, 10>, 80>()) {
            SelectExpandFast1Pass<Batch, 10><<<count, 256, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
            return;
        }
        if (capacity <= 4096 && Qwen4HasKernelImage<SelectExpandFast1Pass<Batch, 16>, 80>()) {
            SelectExpandFast1Pass<Batch, 16><<<count, 256, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
            return;
        }
        if (capacity <= 4096 && Qwen4HasKernelImage<SelectExpandZeroSort<Batch, 512, 1>, 70>()) {
            SelectExpandZeroSort<Batch, 512, 1><<<count, 512, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
            return;
        }
        if (capacity <= 8192 && Qwen4HasKernelImage<SelectExpandZeroSort<Batch, 512, 2>, 70>()) {
            SelectExpandZeroSort<Batch, 512, 2><<<count, 512, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
            return;
        }
    }
    if (capacity > 2048 && g.budget / g.ratio <= 512 &&
        Qwen4HasKernelImage<SelectExpand<true, Batch>, 70>()) {
        SelectExpand<true><<<count, 512, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
    } else {
        SelectExpand<false><<<count, 256, 0, cudaStreamPerThread>>>(batch, g, indices, meta, first);
    }
}

template<int D>
__device__ __forceinline__ void WriteEmptyPartials(float *partials, int heads) {
    // MergeGate skips all D value entries whenever m == -FLT_MAX; only write (m, sum).
    if (threadIdx.x < heads) {
        float *dst = partials + threadIdx.x * (D + 2);
        dst[D] = -FLT_MAX;
        dst[D + 1] = 0.0f;
    }
}

// Strata chunked attention, generalized to independent cache strides, ragged
// rows and head groups. Each KV tile is reused across query heads. The merge
// also applies the existing FastLLM FP16 output/sigmoid rounding boundaries.
template<int D, int H, int Chunk, class Batch, bool UseFp8Lookup, bool Fp4 = false, typename T = half, bool Tiered = false>
__global__ __launch_bounds__(256) void AttentionReference(Batch batch, Geometry g,
        const T *query, const int32_t *indices, float *partials, int firstRow) {
    using E = QsaElem<T>;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int groups = g.heads / g.keyHeads, tiles = (groups + H - 1) / H;
    const int kvh = blockIdx.z / tiles, firstHead = (blockIdx.z % tiles) * H;
    const int heads = min(H, groups - firstHead), width = g.budget + g.ratio - 1;
    const int splits = (width + Chunk - 1) / Chunk, chunk = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int token = row - r.start, length = r.meta[0] + token + 1;
    const bool valid = !r.valid || token < *r.valid;
    __shared__ float fp8ToFloat[256];
    if constexpr (UseFp8Lookup) {
        if (!valid || chunk * Chunk >= length) {
            const uint64_t head = (uint64_t(row) * splits + chunk) * g.heads + kvh * groups + firstHead;
            WriteEmptyPartials<D>(partials + head * (D + 2), heads);
            return;
        }
        // One entry per thread. The barrier after loading query and indices also publishes this table.
        __nv_fp8_e4m3 value;
        value.__x = static_cast<uint8_t>(tid);
        fp8ToFloat[tid] = float(value);
    }
    auto loadKV = [&](const half *base, uint64_t offset) {
        if constexpr (Tiered) {
            return fp8ToFloat[*reinterpret_cast<const uint8_t *>(offset)];
        } else if constexpr (UseFp8Lookup) {
            return fp8ToFloat[reinterpret_cast<const uint8_t *>(base)[offset]];
        } else {
            return r.address.LoadFloat(reinterpret_cast<const T *>(base), offset);
        }
    };
    __shared__ float q[H][D], probabilities[H][Chunk];
    __shared__ int ids[Chunk];
    __shared__ uint64_t keyOffsets[Chunk], valueOffsets[Chunk];
    for (int i = tid; i < H * D; i += 256)
        q[i / D][i % D] = valid && i / D < heads ? E::ToFloat(query[
            (uint64_t(row) * g.heads + kvh * groups + firstHead + i / D) * D + i % D]) : 0;
    for (int i = tid; i < Chunk; i += 256) {
        const int id = valid && chunk * Chunk + i < width ? indices[uint64_t(row) * width + chunk * Chunk + i] : -1;
        ids[i] = id >= 0 && id < length && r.address.OwnsToken(id) ? id : -1;
        if (ids[i] >= 0) {
            if constexpr (Tiered) {
                keyOffsets[i] = reinterpret_cast<uintptr_t>(r.address.Read(false,
                    reinterpret_cast<const uint8_t *>(r.key), kvh, id, r.keyStride));
                valueOffsets[i] = reinterpret_cast<uintptr_t>(r.address.Read(true,
                    reinterpret_cast<const uint8_t *>(r.value), kvh, id, r.valueStride));
            } else {
                keyOffsets[i] = r.address.Offset(false,kvh,id,r.keyStride);
                valueOffsets[i] = r.address.Offset(true,kvh,id,r.valueStride);
            }
        }
    }
    __syncthreads();
    // Resolve scale and value planes once per selected row, including non-contiguous physical pages.
    __shared__ Qwen4CacheAddress::PackedRow kRows[Fp4 ? Chunk : 1], vRows[Fp4 ? Chunk : 1];
    if constexpr (Fp4) {
        if (tid < Chunk && ids[tid] >= 0) {
            kRows[tid] = r.address.Fp4Row(r.key, keyOffsets[tid]);
            vRows[tid] = r.address.Fp4Row(r.value, valueOffsets[tid]);
        }
        __syncthreads();
    }
    for (int c = warp; c < Chunk; c += 8) {
        float k[D / 32];
        if constexpr (Fp4) {
            if (ids[c] >= 0) {
                const auto at = kRows[c];
                FastllmReadFP4KVVector<D/32>(at.data + lane * (D / 64),
                    at.scales + lane * (D / 32) / 16, k, fp8ToFloat);
            } else {
#pragma unroll
                for (float &v : k) v = 0;
            }
        } else
#pragma unroll
        for (int i = 0; i < D / 32; ++i)
            k[i] = ids[c] < 0 ? 0 : loadKV(r.key, keyOffsets[c] + i * 32 + lane);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < D / 32; ++i) dot += k[i] * q[h][i * 32 + lane];
            dot = Sum(dot);
            if (!lane) probabilities[h][c] = ids[c] < 0 ? -FLT_MAX : dot * rsqrtf(float(D));
        }
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 8) {
        float maximum = -FLT_MAX;
#pragma unroll
        for (int c = lane; c < Chunk; c += 32) maximum = fmaxf(maximum, probabilities[h][c]);
        maximum = Max(maximum);
        float sum = 0;
#pragma unroll
        for (int c = lane; c < Chunk; c += 32) {
            const float p = ids[c] < 0 ? 0 : __expf(probabilities[h][c] - maximum);
            probabilities[h][c] = p; sum += p;
        }
        sum = Sum(sum);
        if (!lane) {
            float *dst = partials + ((uint64_t(row) * splits + chunk) * g.heads + kvh * groups + firstHead + h) * (D + 2);
            dst[D] = maximum; dst[D + 1] = sum;
        }
    }
    __syncthreads();
    if (tid < D) {
        float acc[H] = {};
        for (int c = 0; c < Chunk; ++c) {
            if (ids[c] < 0) continue;
            float v;
            if constexpr (Fp4) {
                const auto at = vRows[c];
                v = FastllmFP4KVDecode(__ldg(at.data + tid / 2) >> (4 * (tid & 1))) *
                    fp8ToFloat[__ldg(at.scales + tid / 16)];
            } else v = loadKV(r.value, valueOffsets[c] + tid);
#pragma unroll
            for (int h = 0; h < H; ++h) acc[h] = fmaf(probabilities[h][c], v, acc[h]);
        }
        for (int h = 0; h < heads; ++h)
            partials[((uint64_t(row) * splits + chunk) * g.heads + kvh * groups + firstHead + h) * (D + 2) + tid] = acc[h];
    }
}

// Strata's portable score reduce-scatter and cell-major value folding,
// generalized to this entry's head tiles and 128/256-dimensional FP16 queries.
__device__ __forceinline__ float ReduceHeads(const float (&part)[16], int lane) {
    float a[8], b[4], c[2];
#pragma unroll
    for (int i=0;i<8;++i) {
        const bool high=lane&16;
        a[i]=(high?part[i+8]:part[i])+__shfl_xor_sync(0xffffffffu,high?part[i]:part[i+8],16);
    }
#pragma unroll
    for (int i=0;i<4;++i) {
        const bool high=lane&8;
        b[i]=(high?a[i+4]:a[i])+__shfl_xor_sync(0xffffffffu,high?a[i]:a[i+4],8);
    }
#pragma unroll
    for (int i=0;i<2;++i) {
        const bool high=lane&4;
        c[i]=(high?b[i+2]:b[i])+__shfl_xor_sync(0xffffffffu,high?b[i]:b[i+2],4);
    }
    const bool high=lane&2;
    const float v=(high?c[1]:c[0])+__shfl_xor_sync(0xffffffffu,high?c[0]:c[1],2);
    return v+__shfl_xor_sync(0xffffffffu,v,1);
}
template<int D, typename T = half>
__device__ __forceinline__ void LoadKey(const T *p, float (&out)[D/32]) {
    using E = QsaElem<T>;
    using Vec2 = typename E::Vec2;
    using Vector=typename std::conditional<D==256,uint4,uint2>::type;
    if (reinterpret_cast<uintptr_t>(p) % sizeof(Vector)) {
#pragma unroll
        for (int j=0;j<D/32;++j) out[j]=E::ToFloat(p[j]);
        return;
    }
    const Vector raw=*reinterpret_cast<const Vector*>(p);
    const Vec2 *h=reinterpret_cast<const Vec2*>(&raw);
#pragma unroll
    for (int j=0;j<D/64;++j) {
        const float2 f=E::ToFloat2(h[j]);out[2*j]=f.x;out[2*j+1]=f.y;
    }
}
template<int H>
__device__ __forceinline__ void FoldCell(float (&acc)[H], const float *weights, float value) {
#pragma unroll
    for (int i=0;i<H/4;++i) {
        const float4 p=reinterpret_cast<const float4*>(weights)[i];
        acc[4*i]=fmaf(p.x,value,acc[4*i]);acc[4*i+1]=fmaf(p.y,value,acc[4*i+1]);
        acc[4*i+2]=fmaf(p.z,value,acc[4*i+2]);acc[4*i+3]=fmaf(p.w,value,acc[4*i+3]);
    }
}
// A tiered row may live in a hot slot or in mapped backing. Resolve its
// address once per tile, then share it across all heads and both QK/PV.
template<bool Tiered, typename T>
__device__ __forceinline__ const T *TileRow(const T *base, uint64_t offset) {
    if constexpr (Tiered) return reinterpret_cast<const T *>(offset);
    return base + offset;
}

// Eight query heads per KV head on Turing. Two warps share each 16-key
// tile. The FP32 accumulators cover disjoint 128-channel halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE)
template<bool Tiered>
__device__ __forceinline__ void Sm75Qk8(const Request &r, const half *qbase0,
        const int *ids, const uint64_t *ko, float (*scores)[64]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float qk[2][8][64];
    const int pair = lane & 3, gid = lane >> 2;
    const int cell = (warp >> 1) * 16 + gid;
    const int halfD = warp & 1;
    const int offset = halfD * 128 + pair * 8;
    const auto *kbase = reinterpret_cast<const half *>(r.key);
    const auto *qbase = qbase0 + gid * 256;
    float dot[4]{};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j = offset + t * 32;
        auto load = [&](const half *src) {
            if (!(reinterpret_cast<uintptr_t>(src) & 15)) return *reinterpret_cast<const uint4 *>(src);
            uint4 dst;
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<half *>(&dst)[i] = src[i];
            return dst;
        };
        const uint4 a = ids[cell] < 0 ? uint4{} : load(TileRow<Tiered>(kbase, ko[cell]) + j);
        const uint4 b = ids[cell + 8] < 0 ? uint4{} : load(TileRow<Tiered>(kbase, ko[cell + 8]) + j);
        const uint4 qv = load(qbase + j);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                         : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                         : "r"(reinterpret_cast<const unsigned *>(&a)[i]),
                           "r"(reinterpret_cast<const unsigned *>(&b)[i]),
                           "r"(reinterpret_cast<const unsigned *>(&qv)[i]));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) qk[halfD][pair * 2 + i % 2][cell + (i / 2) * 8] = dot[i];
    __syncthreads();
#pragma unroll
    for (int c = lane; c < 64; c += 32)
        scores[warp][c] = ids[c] < 0 ? -FLT_MAX : (qk[0][warp][c] + qk[1][warp][c]) * 0.0625f;
    __syncwarp();
}
#endif

template<int D,int H,int Chunk, class Batch = Requests, typename T = half, bool Dense = false, bool Tiered = false>
__device__ __forceinline__ void AttentionTile(Batch batch,Geometry g,
        const T *query,const int32_t *indices,float *partials,int firstRow) {
    using E = QsaElem<T>;
    const int row=firstRow+blockIdx.y;
    const Request &r=batch.Find(row);
    const int groups=g.heads/g.keyHeads,tiles=(groups+H-1)/H;
    const int kvh=blockIdx.z/tiles,firstHead=(blockIdx.z%tiles)*H,heads=min(H,groups-firstHead);
    const int width = Dense ? g.budget : g.budget + g.ratio - 1;
    const int splits = (width + Chunk - 1) / Chunk, chunk = blockIdx.x;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,token=row-r.start,length=r.meta[0]+token+1;
    const bool valid=!r.valid || token<*r.valid;
    __shared__ __align__(16) float q[H][D];
    __shared__ float scores[H][Chunk];
    __shared__ int ids[Chunk];
    __shared__ uint64_t ko[Chunk],vo[Chunk];
    // SelectExpand packs at most length valid positions at the start of each
    // row. Keep the graph grid fixed while skipping fully masked splits.
    if (!valid || chunk * Chunk >= length) {
        const uint64_t head = (uint64_t(row) * splits + chunk) * g.heads + kvh * groups + firstHead;
        WriteEmptyPartials<D>(partials + head * (D + 2), heads);
        return;
    }
    // Query storage is dead before the cell-major probabilities are written.
    float (*prob)[H]=reinterpret_cast<float (*)[H]>(&q[0][0]);
    static_assert(Chunk<=D && H<=16 && H%4==0,"QSA tile storage");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE)
    constexpr bool tcQk = D == 256 && H == 8 && Chunk == 64 && std::is_same_v<T, half>;
#else
    constexpr bool tcQk = false;
#endif
    if constexpr (!tcQk) {
        for(int i=tid;i<H*D;i+=256)
            q[i/D][i%D]=valid&&i/D<heads ? E::ToFloat(query[(uint64_t(row)*g.heads+kvh*groups+firstHead+i/D)*D+i%D]):0;
    }
    for(int i=tid;i<Chunk;i+=256) {
        const int id = Dense ? chunk * Chunk + i :
            (valid && chunk * Chunk + i < width ? indices[uint64_t(row)*width + chunk*Chunk + i] : -1);
        ids[i]=id>=0&&id<length&&r.address.OwnsToken(id)?id:-1;
        if (ids[i] >= 0) {
            if constexpr (Tiered) {
                ko[i] = reinterpret_cast<uintptr_t>(r.address.Read(false, r.key, kvh, id, r.keyStride));
                vo[i] = reinterpret_cast<uintptr_t>(r.address.Read(true, r.value, kvh, id, r.valueStride));
            } else {
                ko[i] = r.address.Offset(false, kvh, id, r.keyStride);
                vo[i] = r.address.Offset(true, kvh, id, r.valueStride);
            }
        }
    }
    __syncthreads();
    if constexpr (tcQk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE)
        Sm75Qk8<Tiered>(r, query + (uint64_t(row) * g.heads + kvh * groups + firstHead) * D, ids, ko, scores);
#endif
    } else {
        // Two cells share each query read. Masked tails use zero keys, with the
        // exact same reduction and explicit invalid-score mask.
        for(int first=warp;first<Chunk;first+=16) {
            float keys[2][D/32],parts[2][16];
#pragma unroll
            for(int j=0;j<2;++j) {
                const int c=first+j*8;
                if(c<Chunk&&ids[c]>=0)LoadKey<D, T>(TileRow<Tiered>(reinterpret_cast<const T*>(r.key), ko[c])+lane*(D/32),keys[j]);
                else {
#pragma unroll
                    for(int d=0;d<D/32;++d)keys[j][d]=0;
                }
            }
#pragma unroll
            for(int h=0;h<16;++h) {
                float sum[2]={};
                if(h<H) {
#pragma unroll
                    for(int v=0;v<D/128;++v) {
                        const float4 a=*reinterpret_cast<const float4*>(&q[h][lane*(D/32)+v*4]);
#pragma unroll
                        for(int j=0;j<2;++j) {
                            sum[j]+=keys[j][v*4]*a.x+keys[j][v*4+1]*a.y+keys[j][v*4+2]*a.z+keys[j][v*4+3]*a.w;
                        }
                    }
                }
                parts[0][h]=sum[0];parts[1][h]=sum[1];
            }
#pragma unroll
            for(int j=0;j<2;++j) {
                const int c=first+j*8,h=lane/2;
                const float score=ReduceHeads(parts[j],lane);
                if(!(lane&1)&&h<H&&c<Chunk)scores[h][c]=ids[c]<0?-FLT_MAX:score*rsqrtf(float(D));
            }
        }
        __syncthreads();
    }
    for(int h=warp;h<H;h+=8) {
        float maximum=-FLT_MAX;
#pragma unroll
        for(int c=lane;c<Chunk;c+=32)maximum=fmaxf(maximum,scores[h][c]);
        maximum=Max(maximum);
        float sum=0;
#pragma unroll
        for(int c=lane;c<Chunk;c+=32) {
            const float p=ids[c]<0||h>=heads?0:__expf(scores[h][c]-maximum);
            prob[c][h]=p;sum+=p;
        }
        sum=Sum(sum);
        if(!lane&&h<heads) {
            float *dst=partials+((uint64_t(row)*splits+chunk)*g.heads+kvh*groups+firstHead+h)*(D+2);
            dst[D]=maximum;dst[D+1]=sum;
        }
    }
    __syncthreads();
    if(tid<D) {
        float acc[H]={};
        constexpr int cells = tcQk ? 8 : 4;
        for(int first=0;first<Chunk;first+=cells) {
            float values[cells];
#pragma unroll
            for(int j=0;j<cells;++j)values[j]=ids[first+j]<0?0:E::ToFloat(TileRow<Tiered>(reinterpret_cast<const T*>(r.value), vo[first+j])[tid]);
#pragma unroll
            for(int j=0;j<cells;++j)FoldCell<H>(acc,prob[first+j],values[j]);
        }
        for(int h=0;h<heads;++h)partials[((uint64_t(row)*splits+chunk)*g.heads+kvh*groups+firstHead+h)*(D+2)+tid]=acc[h];
    }
}

template<int D,int H,int Chunk,class Batch,typename T>
__global__ __launch_bounds__(256) void Attention(Batch batch,Geometry g,
        const T *query,const int32_t *indices,float *partials,int firstRow) {
    AttentionTile<D,H,Chunk>(batch,g,query,indices,partials,firstRow);
}

// The eight-head Turing tile has enough registers for its QK and PV
// accumulators. Leave the compiler free to overlap the two cell loads.
template<bool Tiered, class Batch>
__global__ __launch_bounds__(256, 1) void AttentionSm75x8(Batch batch, Geometry g,
        const half *query, const int32_t *indices, float *partials, int firstRow) {
    AttentionTile<256,8,64,Batch,half,false,Tiered>(batch,g,query,indices,partials,firstRow);
}

template<int D, int Chunk, typename T = half>
__global__ void MergeGate(Geometry g, const float *partials, const T *qgate, T *output, int firstRow) {
    using E = QsaElem<T>;
    const int row = firstRow + blockIdx.y, head = blockIdx.x, d = threadIdx.x;
    const int splits = (g.budget + g.ratio - 2 + Chunk) / Chunk;
    const uint64_t stride = uint64_t(g.heads) * (D + 2);
    const float *src = partials + (uint64_t(row) * splits * g.heads + head) * (D + 2);
    float maximum = -FLT_MAX;
    for (int c = 0; c < splits; ++c) maximum = fmaxf(maximum, src[c * stride + D]);
    float sum = 0, value = 0;
    for (int first = 0; first < splits; first += 8) {
        float m[8], l[8], a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool valid = first + i < splits;
            m[i] = valid ? src[(first + i) * stride + D] : -FLT_MAX;
            l[i] = (valid && m[i] != -FLT_MAX) ? src[(first + i) * stride + D + 1] : 0;
            a[i] = (valid && m[i] != -FLT_MAX) ? src[(first + i) * stride + d] : 0;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = __expf(m[i] - maximum);
            if (m[i] != -FLT_MAX) { sum = fmaf(l[i], w, sum); value = fmaf(a[i], w, value); }
        }
    }
    const T context = E::FromFloat(sum > 0 ? value / sum : 0);
    const T gate = qgate[(uint64_t(row) * g.heads + head) * 2 * D + D + d];
    output[(uint64_t(row) * g.heads + head) * D + d] = Qwen4AttentionGate(context, gate);
}

template<typename T = half>
__global__ void GatePaged(T *context, const T *queryGate, int dim) {
    const size_t head = blockIdx.x, col = threadIdx.x;
    const size_t i = head * dim + col;
    context[i] = Qwen4AttentionGate(context[i], queryGate[(2 * head + 1) * dim + col]);
}

// A short dense row has at most 32 active splits. The last CTA for
// each row merges its eight heads without a second pass over inactive splits.
template<bool Tiered = false, class Batch>
__global__ __launch_bounds__(256) void Sm75QsaDenseMerge8(
        Batch batch, Geometry g, const half *query, const half *gate,
        float *partials, int *counters, half *out) {
    const int row = blockIdx.y, tid = threadIdx.x;
    const auto &r = batch.items[0];
    if (r.valid && row >= *r.valid) {
        if (blockIdx.x == 0) {
            for (int h = 0; h < 8; ++h) out[(row * 8 + h) * 256 + tid] = __float2half(0.f);
        }
        return;
    }
    const int active = (r.meta[0] + row + 64) / 64;
    if (blockIdx.x >= active) return;
    AttentionTile<256, 8, 64, Batch, half, true, Tiered>(batch, g, query, nullptr, partials, 0);
    __syncthreads();
    __shared__ int last;
    if (!tid) {
        __threadfence();
        last = atomicInc(reinterpret_cast<unsigned *>(counters + row), active - 1) == active - 1;
        __threadfence();
    }
    __syncthreads();
    if (!last) return;

    constexpr int stride = 8 * 258;
    const int warp = tid >> 5, lane = tid & 31;
    const int splits = (g.budget + 63) / 64;
    const int h = row * 8 + warp;
    const float *base = partials + (row * splits * 8 + warp) * 258;
    const float mx = lane < active ? base[lane * stride + 256] : -FLT_MAX;
    const float mass = lane < active ? base[lane * stride + 257] : 0.f;
    const float w = __expf(mx - Max(mx));
    float den = 0.f;
    float2 acc[4] = {};
#pragma unroll 4
    for (int i = 0; i < active; ++i) {
        const float weight = __shfl_sync(0xffffffffu, w, i);
        den = fmaf(__shfl_sync(0xffffffffu, mass, i), weight, den);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = reinterpret_cast<const float2 *>(base + i * stride)[j * 32 + lane];
            acc[j].x = fmaf(v.x, weight, acc[j].x);
            acc[j].y = fmaf(v.y, weight, acc[j].y);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 2 * (j * 32 + lane);
        const half x = __float2half_rn(den > 0.f ? acc[j].x / den : 0.f);
        const half y = __float2half_rn(den > 0.f ? acc[j].y / den : 0.f);
        out[h * 256 + d] = Qwen4AttentionGate(x, gate[h * 512 + 256 + d]);
        out[h * 256 + d + 1] = Qwen4AttentionGate(y, gate[h * 512 + 257 + d]);
    }
}

// SM70 fused Compress (blockIdx.x == 0) + Prepare256Fast (blockIdx.x >= 1) for single-request
// short-context dense verification (rows <= 8, headDim == 256, indexDim == 128, ratio == 4).
// Updates r.tail, r.tailPositions, r.blocks, r.capture identically to CompressAndIndexQuery128.
template<class Batch, bool ForMma, bool Tiered = false>
__global__ __launch_bounds__(128)
void Sm70QsaPrepCompress256(
        Batch batch, Geometry g, QsaInvFreq freqs,
        const half * __restrict__ qgate, const half * __restrict__ key,
        const half * __restrict__ value, const half * __restrict__ index,
        const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ indexKeyNorm, half * __restrict__ query,
        int32_t * __restrict__ denseIndices) {
    const Request &r = batch.items[blockIdx.y];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int halfRot = g.rotary >> 1;
    auto rotate = [](float angle, float *si, float *co) {
        if constexpr (ForMma) sincosf(angle, si, co);
        else __sincosf(angle, si, co);
    };

    if (blockIdx.x < 2) {
        const int nValid = r.valid ? min(r.rows, *r.valid) : r.rows;
        const int basePos = r.meta[0];
        const int preSlots = basePos & 3;
        const int totalSlots = preSlots + nValid;
        const int numBlocks = totalSlots >> 2;
        const int stride = (g.indexHeads + 1) * 128;

        if (blockIdx.x == 0) {
            float raw[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < r.rows) {
                    const half *srcRaw = index + uint64_t(r.start + t) * stride + g.indexHeads * 128;
                    const float rv = __half2float(__ldg(&srcRaw[tid]));
                    raw[t] = rv;
                    if (r.capture) r.capture[uint64_t(t) * 128 + tid] = rv;
                }
            }
            float preTail[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                preTail[j] = (j < preSlots) ? r.tail[uint64_t(j) * 128 + tid] : 0.0f;
            }
            // The same CTA replaces the tail below. Read the old position
            // on its writer thread and publish it at the norm barrier.
            __shared__ float prePos0;
            if (tid == 0) prePos0 = preSlots > 0 ? r.tailPositions[0] : (nValid > 0 ? r.positions[0] : 0.f);

            // All lanes must read slot zero's old position before it is
            // overwritten. Keep all four ring slots coherent for the
            // direct tiered and MMA paths, as in CompressAndIndexQuery128.
            __syncthreads();
            const int count = (ForMma || Tiered) ? min(nValid, 4) : min(nValid, totalSlots & 3);
            for (int i = nValid - count; i < nValid; ++i) {
                const int slot = (preSlots + i) & 3;
                r.tail[uint64_t(slot) * 128 + tid] = raw[i];
                if (tid == 0) r.tailPositions[slot] = r.positions[i];
            }
            if (numBlocks >= 1) {
                const float v0 = (0 < preSlots) ? preTail[0] : raw[0 - preSlots];
                const float v1 = (1 < preSlots) ? preTail[1] : raw[1 - preSlots];
                const float v2 = (2 < preSlots) ? preTail[2] : raw[2 - preSlots];
                const float v3 = raw[3 - preSlots];
                const float avg = (((v0 + v1) + v2) + v3) * 0.25f;
                __shared__ float values[128];
                __shared__ float sums[4];
                float sum = Sum(avg * avg);
                if (lane == 0) sums[warp] = sum;
                __syncthreads();
                const float scale = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / 128.0f + g.eps);
                values[tid] = avg * scale * __ldg(&indexKeyNorm[tid]);
                __syncthreads();
                const int block = basePos >> 2;
                if (block < r.capacity) {
                    float *dst = r.blocks + uint64_t(r.indexPages.Row(block)) * 128;
                    if (tid < halfRot) {
                        const float angle = QsaRopeAngle(float(int(prePos0)), tid, g.rotary, g.theta, freqs);
                        float si, co;
                        rotate(angle, &si, &co);
                        const float a = values[tid], b = values[tid + halfRot];
                        dst[tid] = a * co - b * si;
                        dst[tid + halfRot] = a * si + b * co;
                    }
                    if (tid >= g.rotary) dst[tid] = values[tid];
                }
            }
        } else if (numBlocks >= 2) {
            const int t0 = 4 - preSlots;
            const float v0 = __half2float(__ldg(&index[uint64_t(r.start + t0 + 0) * stride + g.indexHeads * 128 + tid]));
            const float v1 = __half2float(__ldg(&index[uint64_t(r.start + t0 + 1) * stride + g.indexHeads * 128 + tid]));
            const float v2 = __half2float(__ldg(&index[uint64_t(r.start + t0 + 2) * stride + g.indexHeads * 128 + tid]));
            const float v3 = __half2float(__ldg(&index[uint64_t(r.start + t0 + 3) * stride + g.indexHeads * 128 + tid]));
            const float avg = (((v0 + v1) + v2) + v3) * 0.25f;
            __shared__ float values[128];
            __shared__ float sums[4];
            float sum = Sum(avg * avg);
            if (lane == 0) sums[warp] = sum;
            __syncthreads();
            const float scale = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / 128.0f + g.eps);
            values[tid] = avg * scale * __ldg(&indexKeyNorm[tid]);
            __syncthreads();
            const int block = (basePos >> 2) + 1;
            if (block < r.capacity) {
                const float pos0 = r.positions[t0];
                float *dst = r.blocks + uint64_t(r.indexPages.Row(block)) * 128;
                if (tid < halfRot) {
                    const float angle = QsaRopeAngle(float(int(pos0)), tid, g.rotary, g.theta, freqs);
                    float si, co;
                    rotate(angle, &si, &co);
                    const float a = values[tid], b = values[tid + halfRot];
                    dst[tid] = a * co - b * si;
                    dst[tid + halfRot] = a * si + b * co;
                }
                if (tid >= g.rotary) dst[tid] = values[tid];
            }
        }
        return;
    }

    const int roles = g.heads + g.keyHeads;
    const int idx = blockIdx.x - 2;
    const int token = idx / roles;
    const int role = idx - token * roles;
    if (token >= r.rows) return;
    const bool valid = !r.valid || token < *r.valid;
    if constexpr (Tiered) {
        // Direct QSA also publishes the selected blocks for the caller.
        // All complete groups are selected while the prefix fits.
        const int width = g.budget / 4;
        const int complete = valid ? (r.meta[0] + token + 1) / 4 : 0;
        const int i = role * blockDim.x + tid;
        if (i < width) r.selected[uint64_t(token) * width + i] = i < complete ? i : -1;
    }
    if (!valid) return;
    const int row = r.start + token;
    if constexpr (ForMma) {
        // The whole prefix fits. Keep logical token order here; the MMA
        // kernel performs the normal paged address translation.
        const int width = g.budget + g.ratio - 1;
        const int length = r.meta[0] + token + 1;
        for (int i = role * blockDim.x + tid; i < width; i += roles * blockDim.x)
            denseIndices[uint64_t(row) * width + i] = i < length ? i : -1;
    }
    const bool isQ = role < g.heads;
    const int h = isQ ? role : role - g.heads;
    const half *src = isQ ? qgate + (uint64_t(row) * g.heads + h) * 512
                          : key + (uint64_t(row) * g.keyHeads + h) * 256;
    const float *weight = isQ ? qn : kn;

    const half2 h2 = reinterpret_cast<const half2 *>(src)[tid];
    const float2 fv = __half22float2(h2);
    float sum = Sum(fv.x * fv.x + fv.y * fv.y);
    __shared__ float sums[4];
    __shared__ __align__(8) float values[256];
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    const float tot = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    const float scale = rsqrtf(tot * (1.0f / 256.0f) + g.eps);
    const float2 w2 = __ldg(reinterpret_cast<const float2 *>(weight) + tid);
#if __CUDA_ARCH__ == 1200
    const float2 norm = __fmul2_rn(__fmul2_rn(fv,make_float2(scale,scale)),w2);
    const half2 pair = __float22half2_rn(norm);
    const half n0 = __low2half(pair), n1 = __high2half(pair);
    reinterpret_cast<float2 *>(values)[tid] = __half22float2(pair);
#else
    const half n0 = __float2half_rn(fv.x * scale * w2.x);
    const half n1 = __float2half_rn(fv.y * scale * w2.y);
    values[tid * 2 + 0] = __half2float(n0);
    values[tid * 2 + 1] = __half2float(n1);
#endif
    __syncthreads();

    if (isQ) {
        half *dst = query + (uint64_t(row) * g.heads + h) * 256;
        if (tid < halfRot) {
            const float pos = float(int(r.positions[token]));
            const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
            float si, co;
            rotate(angle, &si, &co);
            const float a = values[tid], b = values[tid + halfRot];
            dst[tid] = __float2half_rn(a * co - b * si);
            dst[tid + halfRot] = __float2half_rn(a * si + b * co);
        }
        if (tid * 2 >= g.rotary) {
            reinterpret_cast<half2 *>(dst)[tid] = __halves2half2(n0, n1);
        }
    } else {
        const int cachePos = r.meta[0] + token;
        const half2 v2 = reinterpret_cast<const half2 *>(value + (uint64_t(row) * g.keyHeads + h) * 256)[tid];
        auto store = [&](bool isValue, int col, auto data) {
            auto *base = isValue ? r.value : r.key;
            const auto stride = isValue ? r.valueStride : r.keyStride;
            if constexpr (Tiered) {
                r.address.StorePrefillPack<half>(isValue, base, h, cachePos, stride, col, data);
            } else {
                const auto offset = r.address.Offset(isValue, h, cachePos, stride) + col;
                *reinterpret_cast<decltype(data) *>(base + offset) = data;
            }
        };
        if (tid < halfRot) {
            const float pos = float(int(r.positions[token]));
            const float angle = QsaRopeAngle(pos, tid, g.rotary, g.theta, freqs);
            float si, co;
            rotate(angle, &si, &co);
            const float a = values[tid], b = values[tid + halfRot];
            store(false, tid, __float2half_rn(a * co - b * si));
            store(false, tid + halfRot, __float2half_rn(a * si + b * co));
        }
        if (tid * 2 >= g.rotary) store(false, tid * 2, __halves2half2(n0, n1));
        store(true, tid * 2, v2);
    }
}

// SM70 fused Dense Attention + Split-Merge + Sigmoid Gate for short contexts (kvLen + rows <= budget),
// heads in {4, 8, 16}, keyHeads in {1, 2}, headDim == 256, non-paged FP16 KV cache.
// Grid: dim3(kSplits, heads, rows), Block: 256 threads (8 warps).
// 1 head/CTA with Q pinned in registers (ZERO sQ smem, exp2f + kScaleLog2) -> ~1.7x faster!
__device__ __forceinline__ float Sm70QsaFastExp2(float x) {
    float r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

template<class Batch, int kSplits = 10>
__global__ __launch_bounds__(256, 4)
void Sm70QsaDenseAttnMerge256(
        Batch batch, Geometry g,
        const half * __restrict__ query,
        const half * __restrict__ qgate,
        float * __restrict__ partials,
        int * __restrict__ grpCounters,
        half * __restrict__ output) {
    const int split = blockIdx.x;  // 0..kSplits-1
    const int head = blockIdx.y;   // 0..g.heads-1
    const int row = blockIdx.z;    // 0..rows-1
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int length = r.meta[0] + token + 1;
    const bool valid = (!r.valid || token < *r.valid);

    const int kvHead = (g.keyHeads > 1) ? (head / (g.heads / g.keyHeads)) : 0;
    const int grpId = row * g.heads + head;
    float *myPartial = partials + (uint64_t(grpId) * kSplits + split) * 258;

    __shared__ float sWarpM[8];
    __shared__ float sWarpL[8];
    __shared__ float sReduce[8][256];

    if (!valid) {
        if (tid == 0) {
            myPartial[256] = -FLT_MAX;
            myPartial[257] = 0.0f;
        }
    } else {
        const int tBegin = (length * split) / kSplits;
        const int tEnd = (length * (split + 1)) / kSplits;
        const int dBase = lane * 8;

        const uint4 qRaw = __ldg(reinterpret_cast<const uint4 *>(
            query + (uint64_t(row) * g.heads + head) * 256 + dBase));
        const half2 *qh = reinterpret_cast<const half2 *>(&qRaw);
        const half2 s2 = __float2half2_rn(0.0625f);
        const half2 qh0 = __hmul2(qh[0], s2), qh1 = __hmul2(qh[1], s2);
        const half2 qh2 = __hmul2(qh[2], s2), qh3 = __hmul2(qh[3], s2);
        constexpr float kLog2E = 1.4426950408889634f;

        float m = -FLT_MAX;
        float l = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int t = tBegin + warp; t < tEnd; t += 8) {
            const uint4 kRaw = __ldg(reinterpret_cast<const uint4 *>(
                r.key + r.address.Offset(false, kvHead, t, r.keyStride) + dBase));
            const uint4 vRaw = __ldg(reinterpret_cast<const uint4 *>(
                r.value + r.address.Offset(true, kvHead, t, r.valueStride) + dBase));
            const half2 *kh = reinterpret_cast<const half2 *>(&kRaw);
            half2 d2 = __hmul2(kh[0], qh0);
            d2 = __hfma2(kh[1], qh1, d2);
            d2 = __hfma2(kh[2], qh2, d2);
            d2 = __hfma2(kh[3], qh3, d2);
            const float2 df = __half22float2(d2);
            float sc = (df.x + df.y) * kLog2E;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, d);

            const half2 *vh = reinterpret_cast<const half2 *>(&vRaw);
            const float2 v0 = __half22float2(vh[0]);
            const float2 v1 = __half22float2(vh[1]);
            const float2 v2 = __half22float2(vh[2]);
            const float2 v3 = __half22float2(vh[3]);

            const float mNew = fmaxf(m, sc);
            const float alpha = (m == -FLT_MAX) ? 0.0f : Sm70QsaFastExp2(m - mNew);
            const float p = Sm70QsaFastExp2(sc - mNew);
            l = fmaf(l, alpha, p);
            m = mNew;
#if __CUDA_ARCH__ == 1200
            const float2 decay2 = make_float2(alpha,alpha), p2 = make_float2(p,p);
            const float2 c0 = __ffma2_rn(make_float2(a0,a1),decay2,__fmul2_rn(v0,p2));
            a0=c0.x; a1=c0.y;
            const float2 c1 = __ffma2_rn(make_float2(a2,a3),decay2,__fmul2_rn(v1,p2));
            a2=c1.x; a3=c1.y;
            const float2 c2 = __ffma2_rn(make_float2(a4,a5),decay2,__fmul2_rn(v2,p2));
            a4=c2.x; a5=c2.y;
            const float2 c3 = __ffma2_rn(make_float2(a6,a7),decay2,__fmul2_rn(v3,p2));
            a6=c3.x; a7=c3.y;
#else
            a0 = fmaf(a0, alpha, p * v0.x); a1 = fmaf(a1, alpha, p * v0.y);
            a2 = fmaf(a2, alpha, p * v1.x); a3 = fmaf(a3, alpha, p * v1.y);
            a4 = fmaf(a4, alpha, p * v2.x); a5 = fmaf(a5, alpha, p * v2.y);
            a6 = fmaf(a6, alpha, p * v3.x); a7 = fmaf(a7, alpha, p * v3.y);
#endif
        }

        if (lane == 0) {
            sWarpM[warp] = m;
            sWarpL[warp] = l;
        }
        __syncthreads();

        float mCta = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) mCta = fmaxf(mCta, sWarpM[w]);
        const float scaleW = (m == -FLT_MAX) ? 0.0f : Sm70QsaFastExp2(m - mCta);
        sReduce[warp][dBase + 0] = a0 * scaleW; sReduce[warp][dBase + 1] = a1 * scaleW;
        sReduce[warp][dBase + 2] = a2 * scaleW; sReduce[warp][dBase + 3] = a3 * scaleW;
        sReduce[warp][dBase + 4] = a4 * scaleW; sReduce[warp][dBase + 5] = a5 * scaleW;
        sReduce[warp][dBase + 6] = a6 * scaleW; sReduce[warp][dBase + 7] = a7 * scaleW;
        __syncthreads();

        float sumVal = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sumVal += sReduce[w][tid];
        myPartial[tid] = sumVal;
        if (tid == 0) {
            float lCta = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpM[w] != -FLT_MAX) lCta = fmaf(sWarpL[w], Sm70QsaFastExp2(sWarpM[w] - mCta), lCta);
            }
            myPartial[256] = mCta;
            myPartial[257] = lCta;
        }
    }

    __syncthreads();

    __shared__ int sIsLast;
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
        __threadfence();
#endif
        const int arr = atomicAdd(&grpCounters[grpId], 1) + 1;
        sIsLast = (arr == kSplits) ? 1 : 0;
        if (sIsLast) atomicExch(&grpCounters[grpId], 0);
    }
    __syncthreads();
    if (!sIsLast) return;

    const float *grpPartials = partials + uint64_t(grpId) * kSplits * 258;
    float maximum = -FLT_MAX;
    float ms[kSplits], ls[kSplits], as[kSplits];
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float *p = grpPartials + s * 258;
        ms[s] = p[256];
        ls[s] = p[257];
        as[s] = p[tid];
        maximum = fmaxf(maximum, ms[s]);
    }
    float sum = 0.0f, value = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        if (ms[s] != -FLT_MAX) {
            const float w = Sm70QsaFastExp2(ms[s] - maximum);
            sum = fmaf(ls[s], w, sum);
            value = fmaf(as[s], w, value);
        }
    }
    const half context = __float2half_rn(sum > 0.0f ? (value / sum) : 0.0f);
    const half gate = qgate[(uint64_t(row) * g.heads + head) * 512 + 256 + tid];
    output[(uint64_t(row) * g.heads + head) * 256 + tid] = Qwen4AttentionGate(context, gate);
}

bool PagedDecode(const FastllmCudaQwen4QSARequest &r, Geometry g, fastllm::Data &query,
        fastllm::Data &pages, fastllm::Data &output, const fastllm::Data *meta, int row, int count) {
    using namespace fastllm;
    Data key(r.key->dataType, r.key->dims), value(r.value->dataType, r.value->dims);
    key.pagedKVCacheData = r.key->pagedKVCacheData;
    value.pagedKVCacheData = r.value->pagedKVCacheData;
    key.pageLen = value.pageLen = g.ratio;
    Data qptr, pptr, last;
    const int capacity = g.budget / g.ratio + 1;
    if (count == 1) {
        qptr.FakeFrom(*r.meta, offsetof(FastllmQwen4PagedDecodeMeta, queries));
        pptr.FakeFrom(*r.meta, offsetof(FastllmQwen4PagedDecodeMeta, pages));
        last.FakeFrom(*r.meta, offsetof(FastllmQwen4PagedDecodeMeta, last));
    } else {
        const size_t base = size_t(row) * FastllmQwen4PagedDecodeMeta::batchStride;
        qptr.FakeFrom(*meta, base * sizeof(int32_t));
        pptr.FakeFrom(*meta, (base + count + 1) * sizeof(int32_t));
        last.FakeFrom(*meta, (base + 2 * (count + 1)) * sizeof(int32_t));
    }
    qptr.Resize({count+1}); pptr.Resize({count+1}); last.Resize({count});
    for (int i = 0; i <= count; ++i) {
        qptr.cpuIntDatas.push_back(i);
        pptr.cpuIntDatas.push_back(i * capacity);
    }
    Data q, o, selected;
    const size_t offset = size_t(row) * g.heads * g.dim * sizeof(half);
    q.FakeFrom(query,offset); q.Resize({count*g.heads,1,g.dim});
    q.strides[1] = g.heads * g.dim; // packed token-major Q
    o.FakeFrom(output,offset); o.Resize(q.dims);
    selected.FakeFrom(pages,size_t(row) * capacity * sizeof(int32_t)); selected.Resize({count*capacity});
    return FastllmCudaHalfPagedAttentionBatch(q,key,value,qptr,pptr,selected,last,o,
            g.heads/g.keyHeads,1.f/std::sqrt(float(g.dim)),1,false,false,true,1);
}

#include "qwen4-qsa-mma.cuh"

struct AttentionCase {
    const std::vector<Requests> *packs;
    Geometry g;
    const void *query, *gate;
    const int32_t *indices;
    float *scratch;
    void *output;
    int totalRows;
    bool allowTC;
    const std::vector<IndirectRequests> *indirectPacks = nullptr;
    fastllm::DataType kvType = fastllm::FLOAT16;
    fastllm::DataType actType = fastllm::FLOAT16;
};
enum class SimtKernel { Chunked, Reference, Fp8Lookup, Fp4Lookup, TieredFp8Lookup, TieredHalf };

constexpr int QsaTcHeadTile(int groups) {
    return groups <= 8 || (groups % 8 == 0 && groups != 16) ? 8 : 16;
}
constexpr int QsaTcChunk(int headTile, fastllm::DataType kvType) {
    return headTile == 8 && kvType != fastllm::FP4_E2M1 ? 128 : 64;
}
int QsaScratchSplits(int width, int groups, fastllm::DataType kvType, bool fixedTc) {
    // SIMT and autotune candidates can use 64 keys per split. A fixed MMA
    // dispatch can reserve exactly the partials consumed by its merge.
    const int chunk = fixedTc ? QsaTcChunk(QsaTcHeadTile(groups), kvType) : 64;
    return 1 + (width - 1) / chunk;
}

template<int D, int H, int Chunk, SimtKernel kernel = SimtKernel::Chunked>
void LaunchAttention(const AttentionCase &c) {
    static_assert(Chunk >= 64, "Update the QSA scratch bound for a smaller SIMT tile");
    const int splits = (c.g.budget + c.g.ratio - 2 + Chunk) / Chunk;
    const int tiles = (c.g.heads / c.g.keyHeads + H - 1) / H;
    auto runTyped = [&](auto typeTag) {
        using T = decltype(typeTag);
        const auto *qPtr = static_cast<const T *>(c.query);
        const auto *gPtr = static_cast<const T *>(c.gate);
        auto *oPtr = static_cast<T *>(c.output);
        auto runOne = [&](const auto &pack) {
            using PackT = std::decay_t<decltype(pack)>;
            for (int first = pack.first; first < pack.first + pack.rows;) {
                const int count = std::min(65535, pack.first + pack.rows - first);
                const dim3 grid(splits, count, c.g.keyHeads * tiles);
                if constexpr (kernel == SimtKernel::Chunked || kernel == SimtKernel::TieredHalf) {
                    if constexpr (D == 256 && H == 8 && Chunk == 64 && std::is_same_v<T, half>) {
                        AttentionSm75x8<kernel == SimtKernel::TieredHalf><<<grid,256,0,cudaStreamPerThread>>>(
                            pack,c.g,qPtr,c.indices,c.scratch,first);
                    } else {
                        Attention<D,H,Chunk,PackT,T><<<grid,256,0,cudaStreamPerThread>>>(
                            pack,c.g,qPtr,c.indices,c.scratch,first);
                    }
                } else if constexpr (std::is_same_v<T, half>) {
                    AttentionReference<D,H,Chunk,PackT,kernel == SimtKernel::Fp8Lookup || kernel == SimtKernel::Fp4Lookup ||
                                       kernel == SimtKernel::TieredFp8Lookup,
                                       kernel == SimtKernel::Fp4Lookup,half,kernel == SimtKernel::TieredFp8Lookup><<<grid,256,0,cudaStreamPerThread>>>(
                        pack,c.g,qPtr,c.indices,c.scratch,first);
                } else {
                    AttentionReference<D,H,Chunk,PackT,false,false,__nv_bfloat16><<<grid,256,0,cudaStreamPerThread>>>(
                        pack,c.g,qPtr,c.indices,c.scratch,first);
                }
                MergeGate<D,Chunk,T><<<dim3(c.g.heads,count),D,0,cudaStreamPerThread>>>(
                    c.g,c.scratch,gPtr,oPtr,first);
                first += count;
            }
        };
        if (c.indirectPacks) {
            for (const auto &pack : *c.indirectPacks) runOne(pack);
        } else {
            for (const auto &pack : *c.packs) runOne(pack);
        }
    };
    if (c.actType == fastllm::BFLOAT16) runTyped(__nv_bfloat16{});
    else runTyped(half{});
}
template<int D, int H, int Chunk>
void LaunchAttentionTC(const AttentionCase &c) {
    const int splits = (c.g.budget + c.g.ratio - 2 + Chunk) / Chunk;
    const int tiles = (c.g.heads / c.g.keyHeads + H - 1) / H;
    float *partialO = c.scratch;
    float2 *partialML = reinterpret_cast<float2*>(c.scratch + uint64_t(c.totalRows) * c.g.heads * splits * D);
    auto runTyped = [&](auto typeTag) {
        using T = decltype(typeTag);
        const auto *qPtr = static_cast<const T *>(c.query);
        const auto *gPtr = static_cast<const T *>(c.gate);
        auto *oPtr = static_cast<T *>(c.output);
        auto runOne = [&](const auto &pack) {
            using PackT = std::decay_t<decltype(pack)>;
            for (int first = pack.first; first < pack.first + pack.rows;) {
                const int count = std::min(65535, pack.first + pack.rows - first);
                auto attend = [&](auto fp8) {
                    AttentionTC<D, H, Chunk, PackT, decltype(fp8)::value, T>
                        <<<dim3(splits, count, c.g.keyHeads * tiles), 128, 0, cudaStreamPerThread>>>(
                            pack, c.g, qPtr, c.indices, partialO, partialML, first);
                };
                if constexpr (std::is_same_v<T, half>) {
                    if (c.kvType == fastllm::FP4_E2M1) attend(std::integral_constant<int, 2>{});
                    else if (c.kvType == fastllm::FP8_E4M3) attend(std::true_type{});
                    else attend(std::false_type{});
                } else {
                    attend(std::false_type{});
                }
                bool launchedMerge = false;
                if (splits <= 128 && (uintptr_t(partialO) & 15) == 0) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                    if (FastllmCudaRuntimeArch() >= 90) {
                        cudaLaunchAttribute attr{};
                        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                        attr.val.programmaticStreamSerializationAllowed = 1;
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim = dim3(c.g.heads, count);
                        cfg.blockDim = dim3(256);
                        cfg.dynamicSmemBytes = 0;
                        cfg.stream = cudaStreamPerThread;
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                        launchedMerge = (cudaLaunchKernelEx(&cfg, MergeGateVec4Kernel<D, Chunk, true, T>,
                            c.g, partialO, partialML, gPtr, oPtr, first) == cudaSuccess);
                    }
#endif
                    if (!launchedMerge) {
                        MergeGateVec4Kernel<D, Chunk, false, T><<<dim3(c.g.heads, count), 256, 0, cudaStreamPerThread>>>(
                            c.g, partialO, partialML, gPtr, oPtr, first);
                        launchedMerge = true;
                    }
                }
                if (!launchedMerge) {
                    MergeGateParallel<D, Chunk, T><<<dim3(c.g.heads * (D / 32), count), 256, 0, cudaStreamPerThread>>>(
                        c.g, partialO, partialML, gPtr, oPtr, first);
                }
                first += count;
            }
        };
        if (c.indirectPacks) {
            for (const auto &pack : *c.indirectPacks) runOne(pack);
        } else {
            for (const auto &pack : *c.packs) runOne(pack);
        }
    };
    if (c.actType == fastllm::BFLOAT16) runTyped(__nv_bfloat16{});
    else runTyped(half{});
}
template<int D, int H, int Chunk>
void LaunchAttentionTCPairSplit(const AttentionCase &c, half *localO, float2 *localML) {
    const int splits = (c.g.budget + c.g.ratio - 2 + Chunk) / Chunk;
    const int tiles = (c.g.heads / c.g.keyHeads + H - 1) / H;
    float *partialO = c.scratch;
    float2 *partialML = reinterpret_cast<float2*>(c.scratch + uint64_t(c.totalRows) * c.g.heads * splits * D);
    auto runOne = [&](const auto &pack) {
        using PackT = std::decay_t<decltype(pack)>;
        for (int first = pack.first; first < pack.first + pack.rows;) {
            const int count = std::min(65535, pack.first + pack.rows - first);
            auto attend = [&](auto fp8) {
                AttentionTC<D, H, Chunk, PackT, decltype(fp8)::value>
                    <<<dim3(splits, count, c.g.keyHeads * tiles), 128, 0, cudaStreamPerThread>>>(
                        pack, c.g, static_cast<const half*>(c.query), c.indices, partialO, partialML, first);
            };
            if (c.kvType == fastllm::FP4_E2M1) attend(std::integral_constant<int, 2>{});
            else if (c.kvType == fastllm::FP8_E4M3) attend(std::true_type{});
            else attend(std::false_type{});
            MergeLocalMLVec4Kernel<D, Chunk><<<dim3(c.g.heads, count), 256, 0, cudaStreamPerThread>>>(
                c.g, partialO, partialML, localO, localML, first);
            first += count;
        }
    };
    if (c.indirectPacks) {
        for (const auto &pack : *c.indirectPacks) runOne(pack);
    } else {
        for (const auto &pack : *c.packs) runOne(pack);
    }
}
bool RunAttention(void *opaque, int impl) {
    const auto &c = *static_cast<AttentionCase*>(opaque);
    const int groups = c.g.heads / c.g.keyHeads;
    // TP2 has eight query heads per KV head. Avoid computing eight padded
    // QK/PV heads while retaining the same 64-token splits and FP32 softmax.
    if (impl == 0 && groups == 8 && c.g.dim == 256 && c.kvType == fastllm::FLOAT16 &&
        c.actType == fastllm::FLOAT16 && FastllmCudaRuntimeArch() == 75) {
        LaunchAttention<256, 8, 64>(c);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (impl == 2 && c.kvType == fastllm::FP4_E2M1 && c.g.dim == 256 && groups <= 8) {
        LaunchAttention<256, 8, 64, SimtKernel::Fp4Lookup>(c);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (impl == 2 && c.kvType == fastllm::FP8_E4M3 && c.g.dim == 256 && groups == 8 && FastllmCudaRuntimeArch() == 75) {
        LaunchAttention<256, 8, 64, SimtKernel::Fp8Lookup>(c);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (impl == 3) {
        if (!c.allowTC) return false;
        const int headTile = QsaTcHeadTile(groups);
        auto launchMma = [&](auto dTag) {
            constexpr int D = decltype(dTag)::value;
            // Packed FP4 expands in registers; SM75 also prefers shorter splits for CTA occupancy.
            if (QsaTcChunk(headTile, c.kvType) == 128 && FastllmCudaRuntimeArch() != 75) LaunchAttentionTC<D, 8, 128>(c);
            else if (headTile == 8) LaunchAttentionTC<D, 8, 64>(c);
            else LaunchAttentionTC<D, 16, 64>(c);
        };
        if (c.g.dim == 256) launchMma(std::integral_constant<int, 256>{});
        else launchMma(std::integral_constant<int, 128>{});
        return cudaPeekAtLastError() == cudaSuccess;
    }
    auto launch = [&](auto dimension, auto heads, auto chunk) {
        if (impl==2) LaunchAttention<decltype(dimension)::value,decltype(heads)::value,decltype(chunk)::value,SimtKernel::Reference>(c);
        else LaunchAttention<decltype(dimension)::value,decltype(heads)::value,decltype(chunk)::value>(c);
    };
    auto geometry = [&](auto chunk) {
        if (c.g.dim == 256) {
            if (groups == 12) launch(std::integral_constant<int,256>{},std::integral_constant<int,12>{},chunk);
            else launch(std::integral_constant<int,256>{},std::integral_constant<int,16>{},chunk);
        } else {
            if (groups == 12) launch(std::integral_constant<int,128>{},std::integral_constant<int,12>{},chunk);
            else launch(std::integral_constant<int,128>{},std::integral_constant<int,16>{},chunk);
        }
    };
    if (impl!=1) geometry(std::integral_constant<int,64>{});
    else geometry(std::integral_constant<int,128>{});
    return cudaPeekAtLastError() == cudaSuccess;
}
const fastllm::kernels::Family family{15,"attention.qsa.requests.fp16","3",{
    {"cuda.qsa.requests.chunk64",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, dbb2d168"},{"architecture","portable CUDA SIMT"},{"head_dim","128 or 256"},{"rows","arbitrary ragged requests"},{"fusion","indexed QK/softmax/PV; merge/output gate"},{"chunk",64}}},
    {"cuda.qsa.requests.chunk128",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, dbb2d168"},{"architecture","portable CUDA SIMT"},{"head_dim","128 or 256"},{"rows","arbitrary ragged requests"},{"fusion","indexed QK/softmax/PV; merge/output gate"},{"chunk",128}}},
    {"cuda.qsa.requests.reference64",json11::Json::object{{"backend","cuda"},{"architecture","portable CUDA SIMT"},{"rows","arbitrary ragged requests"},{"source","basic chunked reference"}}},
    {"cuda.qsa.requests.mma32",json11::Json::object{{"backend","cuda"},{"architecture","SM80+"},{"head_dim","128 or 256"},{"chunk",32}}}
}};
const bool registered = [] {fastllm::kernels::Register(&family);return true;}();
}

static bool SupportsSparseDecodeMma(int headDim, int64_t selectedWidth) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if ((headDim != 128 && headDim != 256) || selectedWidth <= 0 || selectedWidth > 4096 ||
        FastllmCudaRuntimeArch() < 75) return false;
    const int device = FastllmCudaGetDevice();
    static thread_local int previous = -1;
    static thread_local bool available = false;
    if (device != previous) {
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr, fastllm_qsa_batch::AttentionTC<128,8,32>);
        available = status == cudaSuccess && attr.binaryVersion >= 75 && attr.ptxVersion >= 75;
        if (status != cudaSuccess) cudaGetLastError();
        previous = device;
    }
    return available;
#endif
}

bool fastllm::qwen4::PreferIndexedQsaDecode(size_t requests, int headDim, int64_t selectedWidth) {
    return requests == 1 && SupportsSparseDecodeMma(headDim, selectedWidth);
}

// Both inline graph arguments and indirect request packs use the same KV layout.
template<class OnDevice>
static bool Qwen4ValidBatchKV(const FastllmCudaQwen4QSARequest &request, fastllm::DataType type,
                              int heads, int dim, const OnDevice &onDevice, std::set<const void *> &owners, bool tiered = false) {
    using namespace fastllm;
    if (type != FLOAT16 && type != BFLOAT16 && !Qwen4IsQuantizedKV(type)) return false;
    for (const Data *kv : {request.key, request.value}) {
        if (!onDevice(*kv, type) || bool(Qwen4GetKvMem(*kv)) != tiered || kv->dims.size() != 3 ||
            kv->dims[0] != heads || kv->dims[1] < 0 || kv->dims[2] != dim ||
            kv->strides.size() != 3 || kv->strides[1] != dim || kv->strides[2] != 1 ||
            kv->strides[0] < uint64_t(kv->dims[1]) * dim || !owners.insert(kv->cudaData).second)
            return false;
        if (kv->isPagedKVCache && (!kv->pagedKVCacheData || !onDevice(*kv->pagedKVCacheData, type)))
            return false;
    }
    return request.key->isPagedKVCache == request.value->isPagedKVCache &&
           (!request.key->isPagedKVCache ||
            (request.key->pageLen > 0 && request.key->pageLen == request.value->pageLen));
}

static bool AlignedFp16QsaDecodeRequests(const std::vector<FastllmCudaQwen4QSARequest> &requests) {
    const auto kvType = requests.front().key->dataType;
    if (kvType != fastllm::FLOAT16 && kvType != fastllm::BFLOAT16) return false;
    return std::all_of(requests.begin(), requests.end(), [](const auto &r) {
        return ((uintptr_t(Qwen4CachePayload(*r.key)) | uintptr_t(Qwen4CachePayload(*r.value)) |
                 uintptr_t(r.tailKeys->cudaData) | uintptr_t(r.rawKeyCapture ? r.rawKeyCapture->cudaData : nullptr) |
                 r.key->strides[0] * sizeof(half) | r.value->strides[0] * sizeof(half)) & 7) == 0;
    });
}

template<class Batch, typename T = half>
static void PrepareQsaRequestsTyped(const std::vector<Batch> &batches,
        const std::vector<FastllmCudaQwen4QSARequest> &requests,
        fastllm_qsa_batch::Geometry g, const fastllm_qsa_batch::QsaInvFreq &invFreqs,
        const fastllm::Data &queryGate, const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indexProjection, const fastllm::Data &queryNorm, const fastllm::Data &keyNorm,
        const fastllm::Data &indexQueryNorm, const fastllm::Data &indexKeyNorm,
        fastllm::Data &query, fastllm::Data &indexQuery, fastllm::Data &indices, fastllm::Data *pagedBatchMeta,
        int capacity, int maxRequestRows, bool enableFused,
        const std::function<void()> &projectIndex = {}, const std::function<void()> &projectQkv = {}) {
    using namespace fastllm_qsa_batch;
    const bool canFusedDecodePrep = !projectIndex && !projectQkv && enableFused && maxRequestRows == 1 && (g.dim == 128 || g.dim == 256) &&
        (g.indexDim == 128 || g.indexDim == 256) && g.rotary <= 128 && g.rotary % 4 == 0 &&
        AlignedFp16QsaDecodeRequests(requests) &&
        ((uintptr_t(queryGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) | uintptr_t(indexProjection.cudaData)) & 7) == 0 &&
        ((uintptr_t(queryNorm.cudaData) | uintptr_t(keyNorm.cudaData) | uintptr_t(indexQueryNorm.cudaData)) & 15) == 0;
    const bool useFp16Scores = QsaDecodeFp16ScoresEnabled() && !requests.empty() &&
        requests.front().scores && requests.front().scores->dataType == fastllm::FLOAT16;
    const bool allFp32Index = std::all_of(requests.begin(), requests.end(), [](const auto &r) {
        return r.blocks && Qwen4IndexMapping(*r.blocks).dtypeMode == 0;
    });
    if (canFusedDecodePrep) {
        for (const auto &p : batches) {
            const int n = p.RowCount();
            for (int i = 0; i < n;) {
                const int count = std::min(65535, n - i), first = p.first + i;
                PrepareDecodeFused<Batch, T><<<dim3(g.heads + g.keyHeads + g.indexHeads + 1, count), 64, 0, cudaStreamPerThread>>>(
                    p, g, invFreqs,
                    static_cast<const T*>(queryGate.cudaData), static_cast<const T*>(key.cudaData),
                    static_cast<const T*>(value.cudaData), static_cast<const T*>(indexProjection.cudaData),
                    (const float*)queryNorm.cudaData, (const float*)keyNorm.cudaData,
                    (const float*)indexQueryNorm.cudaData, (const float*)indexKeyNorm.cudaData,
                    static_cast<T*>(query.cudaData), static_cast<T*>(indexQuery.cudaData), first);
                LaunchScores<Batch, T>(p, g, static_cast<const T *>(indexQuery.cudaData), first, count, capacity,
                                       useFp16Scores, allFp32Index);
                LaunchSelectExpand(p, g, (int32_t*)indices.cudaData,
                    pagedBatchMeta ? (int32_t*)pagedBatchMeta->cudaData : nullptr, first, count, capacity,
                    useFp16Scores);
                i += count;
            }
        }
        return;
    }
    const int region = FastllmCudaGraphBeginIndependentRegion();
    if (projectIndex) projectIndex();

    for (const auto &p : batches) {
        const int n = p.RowCount();
        const bool useFusedCompress = g.indexDim == 128 && g.ratio == 4 &&
            maxRequestRows >= 1 && maxRequestRows <= 16 && p.count > 0 && n <= 65535 &&
            (1 + g.indexHeads * maxRequestRows) <= 65535;
        if (useFusedCompress) {
            CompressAndIndexQuery128<Batch, T><<<dim3(1 + g.indexHeads * maxRequestRows, p.count), 128, 0, cudaStreamPerThread>>>(
                p, g, invFreqs, static_cast<const T*>(indexProjection.cudaData),
                (const float*)indexKeyNorm.cudaData, (const float*)indexQueryNorm.cudaData,
                static_cast<T*>(indexQuery.cudaData));
        } else {
            Compress<Batch, T><<<p.count,64,0,cudaStreamPerThread>>>(p,g,invFreqs,static_cast<const T*>(indexProjection.cudaData),(const float*)indexKeyNorm.cudaData);
        }
        for (int i = 0; i < n;) {
            const int count = std::min(65535,n-i), first = p.first+i;
            if (!useFusedCompress) {
                Prepare<true, Batch, T><<<dim3(g.indexHeads,count),64,0,cudaStreamPerThread>>>(p,g,invFreqs,
                    nullptr,nullptr,nullptr,static_cast<const T*>(indexProjection.cudaData),nullptr,nullptr,
                    (const float*)indexQueryNorm.cudaData,nullptr,static_cast<T*>(indexQuery.cudaData),first);
            }
            bool launchedMulti = false;
            if constexpr (std::is_same_v<Batch, Requests> || std::is_same_v<Batch, IndirectRequests>) {
                const bool useWideMulti = useFp16Scores || !allFp32Index || FastllmCudaRuntimeArch() < 80;
                const int gridX = useWideMulti
                    ? std::min((capacity + 31) / 32, 224)
                    : (capacity + 15) / 16;
                const int minMultiRows = (useFp16Scores || !allFp32Index) ? 1 : 2;
                if (i == 0 && count == n && p.count > 0 && gridX > 0 && gridX <= 65535 &&
                    g.indexDim == 128 && g.indexHeads > 0 && g.indexHeads <= 8 &&
                    maxRequestRows >= minMultiRows && maxRequestRows <= 8) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                    if (!useFp16Scores && allFp32Index && g.indexHeads == 4 &&
                        ((uintptr_t(indexQuery.cudaData) & 15u) == 0u) &&
                        Qwen4HasKernelImage<ScoresMultiRowMmaTf32<Batch, 4, T>, 80>()) {
                        const int gridMma = (capacity + 31) / 32;
                        ScoresMultiRowMmaTf32<Batch, 4, T><<<dim3(gridMma, p.count), 128, 0, cudaStreamPerThread>>>(
                            p, g, static_cast<const T*>(indexQuery.cudaData));
                    } else
#endif
                    if (g.indexHeads <= 4) {
                        if (useFp16Scores) {
                            ScoresMultiRow<4, Batch, true, 256, T><<<dim3(gridX, p.count), 256, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        } else if (useWideMulti) {
                            ScoresMultiRow<4, Batch, false, 256, T><<<dim3(gridX, p.count), 256, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        } else {
                            ScoresMultiRow<4, Batch, false, 128, T><<<dim3(gridX, p.count), 128, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        }
                    } else {
                        if (useFp16Scores) {
                            ScoresMultiRow<8, Batch, true, 256, T><<<dim3(gridX, p.count), 256, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        } else if (useWideMulti) {
                            ScoresMultiRow<8, Batch, false, 256, T><<<dim3(gridX, p.count), 256, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        } else {
                            ScoresMultiRow<8, Batch, false, 128, T><<<dim3(gridX, p.count), 128, 0, cudaStreamPerThread>>>(
                                p, g, static_cast<const T*>(indexQuery.cudaData));
                        }
                    }
                    launchedMulti = true;
                }
            }
            if (!launchedMulti) {
                LaunchScores<Batch, T>(p, g, static_cast<const T *>(indexQuery.cudaData), first, count, capacity,
                                       useFp16Scores, allFp32Index);
            }
            LaunchSelectExpand(p, g, (int32_t*)indices.cudaData,
                pagedBatchMeta ? (int32_t*)pagedBatchMeta->cudaData : nullptr, first, count, capacity,
                useFp16Scores);
            i+=count;
        }
    }
    if (region) {FastllmCudaGraphMarkParallelFirstDone(region);FastllmCudaGraphMarkParallelSecondBegin(region);}
    if (projectQkv) projectQkv();
    for (const auto &p : batches) {
        const int n = p.RowCount();
        for (int i = 0; i < n;) {
            const int count = std::min(65535,n-i);
            if (g.dim == 256 && g.rotary <= 128 && (g.rotary & 1) == 0 &&
                ((uintptr_t(queryGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) | uintptr_t(query.cudaData)) & 3u) == 0u) {
                Prepare256Fast<Batch, T><<<dim3(g.heads+g.keyHeads,count),128,0,cudaStreamPerThread>>>(p,g,invFreqs,
                    static_cast<const T*>(queryGate.cudaData),static_cast<const T*>(key.cudaData),static_cast<const T*>(value.cudaData),
                    (const float*)queryNorm.cudaData,(const float*)keyNorm.cudaData,static_cast<T*>(query.cudaData),p.first+i);
            } else {
                Prepare<false, Batch, T><<<dim3(g.heads+g.keyHeads,count),64,0,cudaStreamPerThread>>>(p,g,invFreqs,
                    static_cast<const T*>(queryGate.cudaData),static_cast<const T*>(key.cudaData),static_cast<const T*>(value.cudaData),nullptr,
                    (const float*)queryNorm.cudaData,(const float*)keyNorm.cudaData,nullptr,static_cast<T*>(query.cudaData),nullptr,p.first+i);
            }
            i+=count;
        }
    }
    if (region) FastllmCudaGraphMarkParallelJoin(region);
}

template<class Batch>
static void PrepareQsaRequests(const std::vector<Batch> &batches,
        const std::vector<FastllmCudaQwen4QSARequest> &requests,
        fastllm_qsa_batch::Geometry g, const fastllm_qsa_batch::QsaInvFreq &invFreqs,
        const fastllm::Data &queryGate, const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indexProjection, const fastllm::Data &queryNorm, const fastllm::Data &keyNorm,
        const fastllm::Data &indexQueryNorm, const fastllm::Data &indexKeyNorm,
        fastllm::Data &query, fastllm::Data &indexQuery, fastllm::Data &indices, fastllm::Data *pagedBatchMeta,
        int capacity, int maxRequestRows, bool enableFused,
        const std::function<void()> &projectIndex = {}, const std::function<void()> &projectQkv = {}) {
    if (query.dataType == fastllm::BFLOAT16) {
        PrepareQsaRequestsTyped<Batch, __nv_bfloat16>(batches, requests, g, invFreqs, queryGate, key, value,
            indexProjection, queryNorm, keyNorm, indexQueryNorm, indexKeyNorm, query, indexQuery, indices,
            pagedBatchMeta, capacity, maxRequestRows, enableFused, projectIndex, projectQkv);
    } else {
        PrepareQsaRequestsTyped<Batch, half>(batches, requests, g, invFreqs, queryGate, key, value,
            indexProjection, queryNorm, keyNorm, indexQueryNorm, indexKeyNorm, query, indexQuery, indices,
            pagedBatchMeta, capacity, maxRequestRows, enableFused, projectIndex, projectQkv);
    }
}

bool FastllmCudaQwen4QSABatchGraph(
        const std::vector<FastllmCudaQwen4QSARequest> &requests,
        const fastllm::Data &queryGate, const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indexProjection, const fastllm::Data &queryNorm,
        const fastllm::Data &keyNorm, const fastllm::Data &indexQueryNorm,
        const fastllm::Data &indexKeyNorm, fastllm::Data &output,
        int heads, int keyHeads, int headDim, int indexHeads, int indexDim,
        int ratio, int budget, int rotaryDim, float theta, float eps, fastllm::Data *pagedBatchMeta) {
    using namespace fastllm;
    using namespace fastllm_qsa_batch;
    if (requests.empty() || heads <= 0 || keyHeads <= 0 || heads % keyHeads ||
        (headDim != 128 && headDim != 256) || indexHeads <= 0 || indexHeads > 32 ||
        indexDim <= 0 || indexDim > 256 || indexDim % 32 || ratio <= 0 || budget <= 0 ||
        budget % ratio || int64_t(budget) + ratio > INT_MAX - 128 || rotaryDim <= 0 || rotaryDim % 2 ||
        heads > INT_MAX / headDim / 2 || int64_t(keyHeads) * ((heads / keyHeads + 15) / 16) > 65535 ||
        rotaryDim > std::min(headDim,indexDim) || !std::isfinite(theta) || !std::isfinite(eps) ||
        !(theta > 0) || !(eps > 0)) return false;
    const int device = FastllmCudaGetDevice();
    auto onDevice = [&](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.cudaData && d.dataType == type && !d.multiDeviceData &&
            (d.dataDeviceIds.empty() || d.dataDeviceIds == std::vector<int>{device});
    };
    auto dense = [](const Data &d) {
        uint64_t stride = 1;
        if (d.dims.empty() || d.strides.size() != d.dims.size()) return false;
        for (int i = int(d.dims.size()) - 1; i >= 0; --i) {
            if (d.dims[i] <= 0 || (d.dims[i] > 1 && d.strides[i] != stride)) return false;
            stride *= d.dims[i];
        }
        return true;
    };
    const DataType actType = queryGate.dataType;
    if (actType != FLOAT16 && actType != BFLOAT16) return false;
    for (const Data *d : {&queryGate,&key,&value,&indexProjection})
        if (!onDevice(*d,actType) || !dense(*d) || &output == d) return false;
    for (const Data *d : {&queryNorm,&keyNorm,&indexQueryNorm,&indexKeyNorm})
        if (!onDevice(*d,FLOAT32) || !dense(*d)) return false;
    if (queryNorm.Count(0) != headDim || keyNorm.Count(0) != headDim ||
        indexQueryNorm.Count(0) != indexDim || indexKeyNorm.Count(0) != indexDim) return false;
    std::vector<Requests> packs;
    const bool tiered = requests.front().key && Qwen4GetKvMem(*requests.front().key);
    if (tiered && (pagedBatchMeta || FastllmCudaRuntimeArch() != 75 || headDim != 256 ||
                   heads != 8 * keyHeads ||
                   (requests.front().key->dataType != FP8_E4M3 && requests.front().key->dataType != FLOAT16))) return false;
    int rows = 0, capacity = 0, cacheLayouts = 0, maxPageLength = 0, maxRequestRows = 0;
    std::set<const void*> owners, pagedBlockOwners;
    for (const auto &r : requests) {
        if (!r.key || !r.value || !r.tailKeys || !r.tailPositions || !r.blocks || !r.positions ||
            !r.meta || !r.scores || !r.selected || r.rows <= 0 || r.rows > INT_MAX - rows) return false;
        if (r.key == &output || r.value == &output ||
            !Qwen4ValidBatchKV(r, requests.front().key->dataType, keyHeads, headDim, onDevice, owners, tiered)) return false;
        for (const Data *d : std::vector<const Data*>{r.tailKeys,r.tailPositions,r.positions})
            if (!onDevice(*d,FLOAT32)) return false;
        if (r.scores->dataType != requests.front().scores->dataType ||
            (!onDevice(*r.scores, FLOAT32) &&
             !(QsaDecodeFp16ScoresEnabled() && onDevice(*r.scores, FLOAT16)))) return false;
        if (!onDevice(*r.blocks, r.blocks->dataType) || !Qwen4ValidIndexDataType(*r.blocks)) return false;
        for (const Data *d : {r.tailKeys,r.tailPositions,r.blocks,r.scores,r.selected}) {
            if (&output == d) return false;
            if (d == r.blocks && Qwen4HasIndexPages(*r.blocks)) {
                if (!r.blocks->pagedKVCacheData || !r.blocks->pagedKVCacheData->auxiliaryPages ||
                    !onDevice(*r.blocks->pagedKVCacheData->auxiliaryPages,
                              r.blocks->pagedKVCacheData->auxiliaryPages->dataType) ||
                    !Qwen4ValidIndexDataType(*r.blocks->pagedKVCacheData->auxiliaryPages) ||
                    !pagedBlockOwners.insert(r.blocks->cudaData).second) return false;
            } else if (!owners.insert(d->cudaData).second) {
                return false;
            }
        }
        const auto &tailCapacity = r.tailKeys->expansionDims.empty() ? r.tailKeys->dims : r.tailKeys->expansionDims;
        const auto &positionCapacity = r.tailPositions->expansionDims.empty() ? r.tailPositions->dims : r.tailPositions->expansionDims;
        if (!onDevice(*r.meta,INT32) || r.meta->Count(0) < 1 || !onDevice(*r.selected,INT32) ||
            !dense(*r.positions) || r.positions->Count(0) != r.rows ||
            !dense(*r.scores) || !dense(*r.selected) ||
            tailCapacity.size() != 2 || tailCapacity[0] < ratio || tailCapacity[1] != indexDim ||
            positionCapacity.size() != 1 || positionCapacity[0] < ratio ||
            r.blocks->dims.size() != 2 || r.blocks->dims[1] != indexDim ||
            r.tailKeys->strides != std::vector<uint64_t>{uint64_t(indexDim),1} ||
            r.blocks->strides != std::vector<uint64_t>{uint64_t(indexDim),1}) return false;
        const int cap = r.blocks->expansionDims.size() == 2 ? r.blocks->expansionDims[0] : r.blocks->dims[0];
        if (cap <= 0 || cap < (int64_t(r.key->dims[1]) + r.rows) / ratio ||
            r.scores->Count(0) < uint64_t(r.rows) * cap ||
            r.selected->dims != std::vector<int>{r.rows,budget/ratio} ||
            (r.rawKeyCapture && (!onDevice(*r.rawKeyCapture,FLOAT32) ||
                !dense(*r.rawKeyCapture) || r.rawKeyCapture->Count(0) != uint64_t(r.rows)*indexDim ||
                !owners.insert(r.rawKeyCapture->cudaData).second || &output == r.rawKeyCapture))) return false;
        bool startPack = packs.empty() || packs.back().count == Requests::capacity;
        if (!startPack && pagedBatchMeta) {
            const auto &previous = packs.back().items[packs.back().count - 1];
            startPack = previous.key != Qwen4CachePayload(*r.key) ||
                previous.value != Qwen4CachePayload(*r.value) || previous.address.pageLen != r.key->pageLen;
        }
        if (startPack) {
            packs.emplace_back(Requests{});packs.back().first = rows;
        }
        auto &p = packs.back();
        p.items[p.count++] = {(half*)Qwen4CachePayload(*r.key),(half*)Qwen4CachePayload(*r.value),
            (float*)r.tailKeys->cudaData,(float*)r.tailPositions->cudaData,Qwen4IndexPayload(*r.blocks),
            (const float*)r.positions->cudaData,(const int32_t*)r.meta->cudaData,
            r.meta->Count(0)>1 ? (const int32_t*)r.meta->cudaData+1 : nullptr,
            (float*)r.scores->cudaData,(int32_t*)r.selected->cudaData,
            r.rawKeyCapture ? (float*)r.rawKeyCapture->cudaData : nullptr,
            r.key->strides[0],r.value->strides[0],rows,r.rows,cap,Qwen4GetCacheAddress(*r.key,*r.value),Qwen4IndexMapping(*r.blocks)};
        p.rows += r.rows;rows += r.rows;capacity = std::max(capacity,cap);
        cacheLayouts |= r.key->isPagedKVCache ? 2 : 1;
        maxPageLength = std::max(maxPageLength,r.key->isPagedKVCache ? r.key->pageLen : 0);
        maxRequestRows = std::max(maxRequestRows,r.rows);
    }
    if (queryGate.Count(0) != uint64_t(rows)*heads*headDim*2 ||
        key.Count(0) != uint64_t(rows)*keyHeads*headDim || value.Count(0) != key.Count(0) ||
        indexProjection.Count(0) != uint64_t(rows)*(indexHeads+1)*indexDim) return false;
    const bool pagedDecode = requests.front().key->dataType != FP4_E2M1 && std::all_of(requests.begin(),requests.end(),[ratio](const auto &r) {
        return r.rows == 1 && r.meta->Count(0) == FastllmQwen4PagedDecodeMeta::words &&
            r.key->isPagedKVCache && r.key->pageLen % ratio == 0 && r.key->pageIndex == r.value->pageIndex &&
            (!r.key->pagedKVCacheData || r.key->pagedKVCacheData->kvShardHalf < 0);
    }) && FastllmCudaFlashInferSupported();
    if (pagedBatchMeta && (!onDevice(*pagedBatchMeta, INT32) || !dense(*pagedBatchMeta) ||
        pagedBatchMeta->Count(0) < uint64_t(rows) * FastllmQwen4PagedDecodeMeta::batchStride)) return false;
    const int width = budget + ratio - 1;
    const auto kvType = requests.front().key->dataType;
    const bool allowTC = !tiered && !pagedDecode && SupportsSparseDecodeMma(headDim, width) &&
        (reinterpret_cast<uintptr_t>(queryGate.cudaData) % 16 == 0) &&
        std::all_of(requests.begin(), requests.end(), [](const auto &r) {
            return (reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.key)) % 16 == 0) &&
                   (reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.value)) % 16 == 0) &&
                   (r.key->strides[0] % 8 == 0 && r.value->strides[0] % 8 == 0);
        });
    if (actType == BFLOAT16 && kvType != BFLOAT16) return false;
    if (actType == FLOAT16 && kvType == BFLOAT16) return false;
    const bool isPairShardedKv = requests.front().key->isPagedKVCache && requests.front().key->pagedKVCacheData &&
        requests.front().key->pagedKVCacheData->kvShardHalf >= 0;
    const bool pairSplit = !pagedDecode && allowTC && actType == FLOAT16 && heads == 4 && keyHeads == 1 && headDim == 256 &&
        rows > 0 && rows <= 120 &&
        isPairShardedKv &&
        FastllmCudaCustomPairExchangeQ4Ready(device);
    if (isPairShardedKv && !pairSplit) return false;
    const int attnHeads = pairSplit ? (heads * 2) : heads;
    const bool tune = !pairSplit && actType == FLOAT16 && kvType == FLOAT16 && kernels::Enabled();
    const int splits = pairSplit
        ? (width + 31) / 32
        : ((FastllmCudaRuntimeArch() == 75 && allowTC && !tune)
               ? (width + 31) / 32
               : QsaScratchSplits(width, heads / keyHeads, kvType, allowTC && !tune));
    Data query(actType,{rows,heads,headDim}), indexQuery(actType,{rows,indexHeads,indexDim}),
        indices(INT32,{rows,pagedDecode ? budget/ratio+1 : width}), scratch(FLOAT32,{rows,splits,attnHeads,headDim+2});
    output.dataType = actType;output.UpdateUnitSize();output.Resize({1,rows,heads*headDim});
    for (Data *d : {&query,&indexQuery,&indices,&scratch,&output}) {
        if (pagedDecode && d == &scratch) continue;
        d->ToDevice(CUDA,std::vector<int>{device},false);d->Allocate(false);
    }
    Geometry g{heads,keyHeads,headDim,indexHeads,indexDim,ratio,budget,rotaryDim,theta,eps,pagedDecode};
    Data table(INT32);
    std::vector<DecodeRequests> decode;
    if (pagedDecode && pagedBatchMeta) {
        static_assert(sizeof(Request) % sizeof(int32_t) == 0);
        const int words = sizeof(Request) / sizeof(int32_t);
        if (rows > INT_MAX / words || rows > INT_MAX / (budget / ratio + 1)) return false;
        table.Resize({rows, words}); table.ToDevice(CUDA, {device}, false); table.Allocate(false);
        auto *items = static_cast<Request*>(table.cudaData);
        for (const auto &p : packs)
            StoreDecodeRequests<<<1, Requests::capacity, 0, cudaStreamPerThread>>>(p, items);
        for (int first = 0; first < rows;) {
            const auto &r = requests[first];
            int end = first + 1;
            while (end < rows && requests[end].key->pagedKVCacheData == r.key->pagedKVCacheData &&
                   requests[end].value->pagedKVCacheData == r.value->pagedKVCacheData &&
                   requests[end].key->pageLen == r.key->pageLen) ++end;
            decode.push_back({items + first, first, end - first});
            if (end - first > 1)
                DecodePageOffsets<<<1,128,0,cudaStreamPerThread>>>(decode.back(),
                    static_cast<int*>(pagedBatchMeta->cudaData) + size_t(first) * FastllmQwen4PagedDecodeMeta::batchStride);
            first = end;
        }
    }
    const QsaInvFreq invFreqs = MakeQsaInvFreq(rotaryDim, theta);
    // The block capacity is part of the direct graph signature. Require the
    // entire reservation to fit, so replay cannot cross into sparse selection.
    if (tiered && kvType == FLOAT16 && requests.size() == 1 && rows == 8 &&
        keyHeads == 1 && indexDim == 128 && ratio == 4 && rotaryDim <= 128 &&
        budget <= 2048 && capacity <= budget / ratio &&
        qwen4::QsaFitsIndexBudget(requests.front().key->dims[1], rows, budget) &&
        ((uintptr_t(queryGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) |
          uintptr_t(query.cudaData)) & 15u) == 0u) {
        int *counters = FastllmCudaSplitKGraphCounters::Scope::Take(rows);
        if (!counters) {
            // Dense attention needs no selection array.
            counters = static_cast<int *>(indices.cudaData);
            if (cudaMemsetAsync(counters, 0, rows * sizeof(int), cudaStreamPerThread) != cudaSuccess)
                return false;
        }
        Sm70QsaPrepCompress256<Requests, false, true><<<2 + (heads + keyHeads) * rows, 128, 0, cudaStreamPerThread>>>(
            packs.front(), g, invFreqs, (const half *)queryGate.cudaData, (const half *)key.cudaData,
            (const half *)value.cudaData, (const half *)indexProjection.cudaData,
            (const float *)queryNorm.cudaData, (const float *)keyNorm.cudaData,
            (const float *)indexKeyNorm.cudaData, (half *)query.cudaData, nullptr);
        Sm75QsaDenseMerge8<true><<<dim3((budget + 63) / 64, rows), 256, 0, cudaStreamPerThread>>>(
            packs.front(), g, (const half *)query.cudaData, (const half *)queryGate.cudaData,
            (float *)scratch.cudaData, counters, (half *)output.cudaData);
        AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen tiered dense QSA launch failed");
        return true;
    }
    auto prepare = [&](const auto &batches) {
        PrepareQsaRequests(batches, requests, g, invFreqs, queryGate, key, value, indexProjection,
            queryNorm, keyNorm, indexQueryNorm, indexKeyNorm, query, indexQuery, indices,
            pagedBatchMeta, capacity, maxRequestRows, !tiered);
    };
    if (decode.empty()) prepare(packs); else prepare(decode);
    if (pagedDecode) {
        auto run = [&](int first, int count) {
            AssertInFastLLM(PagedDecode(requests[first],g,query,indices,output,pagedBatchMeta,first,count),
                "Qwen paged decode graph attention failed");
        };
        if (decode.empty()) {
            for (int row = 0; row < rows; ++row) run(row,1);
        } else {
            for (const auto &group : decode) run(group.first,group.count);
        }
        if (actType == BFLOAT16) {
            GatePaged<__nv_bfloat16><<<size_t(rows)*heads,headDim,0,cudaStreamPerThread>>>(
                static_cast<__nv_bfloat16*>(output.cudaData),
                static_cast<const __nv_bfloat16*>(queryGate.cudaData),headDim);
        } else {
            GatePaged<half><<<size_t(rows)*heads,headDim,0,cudaStreamPerThread>>>(
                static_cast<half*>(output.cudaData),
                static_cast<const half*>(queryGate.cudaData),headDim);
        }
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (pairSplit) {
        Data fullQuery(FLOAT16, {rows, 8, headDim}), localO(FLOAT16, {rows, 8, headDim}),
            localML(FLOAT32, {rows, 8, 2});
        for (Data *d : {&fullQuery, &localO, &localML}) {
            d->ToDevice(CUDA, std::vector<int>{device}, false);
            d->Allocate(false);
        }
        AssertInFastLLM(FastllmCudaCustomPairExchangeQ4(query.cudaData, fullQuery.cudaData, rows, device),
            "Qwen pair-split Q exchange failed");
        Geometry gFull = g;
        gFull.heads = 8;
        AttentionCase opPair{&packs, gFull, (const half*)fullQuery.cudaData, (const half*)queryGate.cudaData,
            (const int32_t*)indices.cudaData, (float*)scratch.cudaData, (half*)output.cudaData, rows, true, nullptr, kvType};
        static const bool useQsaDecC32 = []() {
            const char *e = std::getenv("FASTLLM_SM75_QSA_DEC_C32");
            return !(e && e[0] == '0');
        }();
        if (useQsaDecC32 && rows <= 2 && FastllmCudaRuntimeArch() == 75) {
            LaunchAttentionTCPairSplit<256, 8, 32>(opPair, (half*)localO.cudaData, (float2*)localML.cudaData);
        } else {
            LaunchAttentionTCPairSplit<256, 8, 64>(opPair, (half*)localO.cudaData, (float2*)localML.cudaData);
        }
        AssertInFastLLM(cudaGetLastError() == cudaSuccess &&
            FastllmCudaCustomPairMergeOLseGate4(localO.cudaData, localML.cudaData,
                queryGate.cudaData, output.cudaData, rows, device),
            "Qwen pair-split O/LSE merge failed");
        DeviceSync();
        return true;
    }
    // Only stateless attention is benchmarked: mutable KV/tails above execute
    // once, while every candidate reads the same frozen state and selection.
    AttentionCase operation{&packs,g,query.cudaData,queryGate.cudaData,
        (const int32_t*)indices.cudaData,(float*)scratch.cudaData,output.cudaData,rows,allowTC,nullptr,kvType,actType};
    if (tiered) {
        int start = 0;
        for (const auto &r : requests) {
            Qwen4GetKvMem(*r.key)->Prepare(indices, start, r.rows, r.key->dims[1],
                static_cast<const int32_t *>(r.meta->cudaData), r.rows);
            start += r.rows;
        }
        if (kvType == FLOAT16)
            LaunchAttention<256, 8, 64, SimtKernel::TieredHalf>(operation);
        else
            LaunchAttention<256, 8, 64, SimtKernel::TieredFp8Lookup>(operation);
        AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen tiered QSA graph launch failed");
        return true;
    }
    int selected = allowTC ? 3 : (Qwen4IsQuantizedKV(kvType) ? 2 : 0);
    if (tune) {
        kernels::Signature signature{{15,FastllmCudaRuntimeArch(),device,rows,heads,keyHeads,headDim,width,
            int64_t(requests.size()),cacheLayouts | (allowTC ? 4 : 0),maxPageLength,maxRequestRows}};
        kernels::CudaOutputsCase trial{{&operation,RunAttention,[](void *ctx,int impl) {
            return impl == 3 && !static_cast<AttentionCase*>(ctx)->allowTC
                ? std::string("requires aligned SM80+ sparse decode MMA") : std::string{};
        },nullptr,0,false},
            {{output.cudaData,output.Count(0),FLOAT16}}};
        selected = kernels::SelectCudaOutputs(family,signature,trial,selected);
    }
    AssertInFastLLM(RunAttention(&operation,std::max(0,selected)) && cudaGetLastError() == cudaSuccess,
        "Qwen packed QSA graph launch failed");
    DeviceSync();
    return true;
}

namespace fastllm::qwen4 {

size_t BatchQsaPackBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(fastllm_qsa_batch::Request);
    return (raw + 255u) & ~size_t(255u);
}

int BatchQsaPackCapacity() {
    return 65535;
}

// Use exactly the same predicate for graph identity and graph construction:
// a single long or differently backed request needs the sparse path.
static bool CanFuseShortQsa(const std::vector<FastllmCudaQwen4QSARequest> &requests, int budget) {
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if (arch != 120 && (requests.size() != 1 || (arch != 70 && arch != 75))) return false;
    if (arch == 75 && (requests.front().rows != 8 || budget > 2048)) return false;
    for (const auto &r : requests) {
        if (r.rows <= 0 || r.rows > 8 || r.key->dataType != FLOAT16 ||
            !QsaFitsIndexBudget(r.key->dims[1], r.rows, budget)) return false;
        const auto addr = Qwen4GetCacheAddress(*r.key, *r.value);
        if (addr.fp8 || addr.fp4Blocks || addr.residentSlots ||
            ((uintptr_t(Qwen4CachePayload(*r.key)) | uintptr_t(Qwen4CachePayload(*r.value))) & 15u)) return false;
    }
    return true;
}
bool FillBatchQsaPack(void *hostOut, const std::vector<FastllmCudaQwen4QSARequest> &requests,
                      int keyHeads, int headDim, int indexDim, int ratio, int budget, int device,
                      int &maxCap, int &cacheLayouts, int &maxPageLen, bool &allowTC) {
    using namespace fastllm;
    using namespace fastllm_qsa_batch;
    if (!hostOut || requests.empty() || requests.size() > 65535 ||
        keyHeads <= 0 || headDim <= 0 || indexDim <= 0 || ratio <= 0 || budget <= 0 || budget % ratio)
        return false;
    auto onDevice = [device](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.cudaData && !d.multiDeviceData && d.dataType == type &&
            (d.dataDeviceIds.empty() || (d.dataDeviceIds.size() == 1 && d.dataDeviceIds[0] == device));
    };
    auto dense = [](const Data &d) {
        if (d.dims.empty() || d.strides.size() != d.dims.size()) return false;
        uint64_t expected = 1;
        for (int i = int(d.dims.size()) - 1; i >= 0; --i) {
            if (d.strides[i] != expected) return false;
            expected *= uint64_t(d.dims[i]);
        }
        return true;
    };
    auto *dstItems = static_cast<Request *>(hostOut);
    int itemCount = 0;
    maxCap = 0;
    cacheLayouts = 0;
    maxPageLen = 0;
    allowTC = SupportsSparseDecodeMma(headDim, budget + ratio - 1);
    std::set<const void*> owners;
    int rows = 0;
    for (const auto &r : requests) {
        if (!r.key || !r.value || !r.tailKeys || !r.tailPositions || !r.blocks ||
            !r.positions || !r.meta || !r.scores || !r.selected || r.rows <= 0) return false;
        if (!Qwen4ValidBatchKV(r, requests.front().key->dataType, keyHeads, headDim, onDevice, owners)) return false;
        const Data *fp32Check[3] = {r.tailKeys, r.tailPositions, r.positions};
        for (const Data *d : fp32Check)
            if (!onDevice(*d, FLOAT32)) return false;
        if (r.scores->dataType != requests.front().scores->dataType ||
            (!onDevice(*r.scores, FLOAT32) &&
             !(QsaDecodeFp16ScoresEnabled() && onDevice(*r.scores, FLOAT16)))) return false;
        if (!onDevice(*r.blocks, r.blocks->dataType) || !Qwen4ValidIndexDataType(*r.blocks)) return false;
        if (!onDevice(*r.meta, INT32) || r.meta->Count(0) < 1 || !onDevice(*r.selected, INT32) ||
            !dense(*r.positions) || r.positions->Count(0) != uint64_t(r.rows) ||
            !dense(*r.scores) || !dense(*r.selected) ||
            r.blocks->dims.size() != 2 || r.blocks->dims[1] != indexDim ||
            r.tailKeys->strides.size() != 2 || r.tailKeys->strides[0] != uint64_t(indexDim) || r.tailKeys->strides[1] != 1 ||
            r.blocks->strides.size() != 2 || r.blocks->strides[0] != uint64_t(indexDim) || r.blocks->strides[1] != 1) return false;
        const int cap = r.blocks->expansionDims.size() == 2 ? r.blocks->expansionDims[0] : r.blocks->dims[0];
        if (cap <= 0 || cap < (int64_t(r.key->dims[1]) + r.rows) / ratio ||
            r.scores->Count(0) < uint64_t(r.rows) * cap ||
            r.selected->dims.size() != 2 || r.selected->dims[0] != r.rows || r.selected->dims[1] != budget / ratio) return false;
        if (r.rawKeyCapture && (!onDevice(*r.rawKeyCapture, FLOAT32) || !dense(*r.rawKeyCapture) ||
            r.rawKeyCapture->Count(0) != uint64_t(r.rows) * indexDim ||
            !owners.insert(r.rawKeyCapture->cudaData).second)) return false;
        if ((reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.key)) % 16 != 0) ||
            (reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.value)) % 16 != 0) ||
            (r.key->strides[0] % 8 != 0) || (r.value->strides[0] % 8 != 0)) {
            allowTC = false;
        }
        dstItems[itemCount++] = {
            (half*)Qwen4CachePayload(*r.key), (half*)Qwen4CachePayload(*r.value),
            (float*)r.tailKeys->cudaData, (float*)r.tailPositions->cudaData, Qwen4IndexPayload(*r.blocks),
            (const float*)r.positions->cudaData, (const int32_t*)r.meta->cudaData,
            r.meta->Count(0) > 1 ? (const int32_t*)r.meta->cudaData + 1 : nullptr,
            (float*)r.scores->cudaData, (int32_t*)r.selected->cudaData,
            r.rawKeyCapture ? (float*)r.rawKeyCapture->cudaData : nullptr,
            r.key->strides[0], r.value->strides[0], rows, r.rows, cap,
            Qwen4GetCacheAddress(*r.key, *r.value), Qwen4IndexMapping(*r.blocks)
        };
        rows += r.rows;
        maxCap = std::max(maxCap, cap);
        cacheLayouts |= r.key->isPagedKVCache ? 2 : 1;
        maxPageLen = std::max(maxPageLen, r.key->isPagedKVCache ? r.key->pageLen : 0);
    }
    // Graph replay embeds the MMA storage specialization as well as the page layout.
    if (requests.front().key->dataType == FP8_E4M3) cacheLayouts |= 8;
    if (requests.front().key->dataType == FP4_E2M1) cacheLayouts |= 16;
    if (requests.front().key->dataType == BFLOAT16) cacheLayouts |= 32;
    // A replacement request can change the alignment required by the captured SM75 decode kernel.
    constexpr int alignedDecodeLayout = 1 << 2;
    if (rows == int(requests.size()) && FastllmCudaRuntimeArch() == 75 && AlignedFp16QsaDecodeRequests(requests))
        cacheLayouts |= alignedDecodeLayout;
    // Encode SM7x short-context dense QSA fast-path eligibility so graphs automatically
    // re-capture with sparse selection the first step a request crosses indexerBudget.
    constexpr int denseShortLayout = 1 << 6;
    if (CanFuseShortQsa(requests, budget) &&
        headDim == 256 && indexDim == 128 && ratio == 4) {
        cacheLayouts |= denseShortLayout;
    }
    return true;
}

bool RunQsaBatchGraphIndirect(const std::vector<FastllmCudaQwen4QSARequest> &requests,
                              const Data &queryGate, const Data &key, const Data &value,
                              const Data &indexProjection, const Data &queryNorm,
                              const Data &keyNorm, const Data &indexQueryNorm,
                              const Data &indexKeyNorm, Data &output,
                              int heads, int keyHeads, int headDim, int indexHeads, int indexDim,
                              int ratio, int budget, int rotaryDim, float theta, float eps,
                              Data *pagedBatchMeta, const void *devicePack, int overrideCapacity,
                              const std::function<void()> &projectIndex,
                              const std::function<void()> &projectQkv) {
    using namespace fastllm;
    using namespace fastllm_qsa_batch;
    if (!devicePack || requests.empty() || requests.size() > 65535 ||
        heads <= 0 || keyHeads <= 0 || heads % keyHeads ||
        (headDim != 128 && headDim != 256) || indexHeads <= 0 || indexDim <= 0 || indexDim > 256 ||
        ratio <= 0 || ratio > 256 || budget <= 0 || budget % ratio ||
        rotaryDim <= 0 || rotaryDim > headDim || rotaryDim > indexDim || (rotaryDim & 1))
        return false;
    const int device = FastllmCudaGetDevice();
    auto onDevice = [device](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.cudaData && !d.multiDeviceData && d.dataType == type &&
            (d.dataDeviceIds.empty() || (d.dataDeviceIds.size() == 1 && d.dataDeviceIds[0] == device));
    };
    const auto kvType = requests.front().key->dataType;
    const bool deferredProj = bool(projectIndex) || bool(projectQkv);
    const DataType actType = deferredProj ? (kvType == BFLOAT16 ? BFLOAT16 : FLOAT16) : queryGate.dataType;
    if (actType != FLOAT16 && actType != BFLOAT16) return false;
    if (actType == BFLOAT16 && kvType != BFLOAT16) return false;
    if (actType == FLOAT16 && kvType == BFLOAT16) return false;
    auto projectionsReady = [&] {
        return onDevice(queryGate, actType) && onDevice(key, actType) &&
               onDevice(value, actType) && onDevice(indexProjection, actType);
    };
    if (!deferredProj && !projectionsReady()) return false;
    for (const Data *d : {&queryNorm, &keyNorm, &indexQueryNorm, &indexKeyNorm})
        if (!onDevice(*d, FLOAT32)) return false;
    int rows = 0, maxRequestRows = 0, capacity = overrideCapacity;
    for (const auto &r : requests) {
        rows += r.rows;
        maxRequestRows = std::max(maxRequestRows, r.rows);
        const int cap = r.blocks->expansionDims.size() == 2 ? r.blocks->expansionDims[0] : r.blocks->dims[0];
        capacity = std::max(capacity, cap);
    }
    if (!deferredProj) {
        if (queryGate.Count(0) != uint64_t(rows) * heads * headDim * 2 ||
            key.Count(0) != uint64_t(rows) * keyHeads * headDim || value.Count(0) != key.Count(0) ||
            indexProjection.Count(0) != uint64_t(rows) * (indexHeads + 1) * indexDim) return false;
    }
    const int width = budget + ratio - 1;
    const bool kvSupportsTC = SupportsSparseDecodeMma(headDim, width) &&
        std::all_of(requests.begin(), requests.end(), [](const auto &r) {
            return (reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.key)) % 16 == 0) &&
                   (reinterpret_cast<uintptr_t>(Qwen4CachePayload(*r.value)) % 16 == 0) &&
                   (r.key->strides[0] % 8 == 0 && r.value->strides[0] % 8 == 0);
        });
    const bool isPairShardedKv = requests.front().key->isPagedKVCache && requests.front().key->pagedKVCacheData &&
        requests.front().key->pagedKVCacheData->kvShardHalf >= 0;
    const bool pairSplitCandidate = kvSupportsTC && actType == FLOAT16 && heads == 4 && keyHeads == 1 && headDim == 256 &&
        rows > 0 && rows <= 120 &&
        isPairShardedKv &&
        FastllmCudaCustomPairExchangeQ4Ready(device);
    if (isPairShardedKv && !pairSplitCandidate) return false;
    Data query(actType, {rows, heads, headDim}), indexQuery(actType, {rows, indexHeads, indexDim}),
        indices(INT32, {rows, width});
    output.dataType = actType; output.UpdateUnitSize(); output.Resize({1, rows, heads * headDim});
    for (Data *d : {&query, &indexQuery, &indices, &output}) {
        d->ToDevice(CUDA, std::vector<int>{device}, false);
        d->Allocate(false);
    }
    Geometry g{heads, keyHeads, headDim, indexHeads, indexDim, ratio, budget, rotaryDim, theta, eps};
    const QsaInvFreq invFreqs = MakeQsaInvFreq(rotaryDim, theta);

    const auto *dItems = static_cast<const Request *>(devicePack);
    std::vector<IndirectRequests> indirectPacks{IndirectRequests{dItems, int(requests.size()), 0, rows}};

    // Dense eligibility is part of the graph key. Preserve the index cache
    // and rollback capture even when scoring and selection can be skipped.
    const bool shortQsa = actType == FLOAT16 && kvType == FLOAT16 &&
        (FastllmCudaRuntimeArch() != 75 || (heads == 8 && keyHeads == 1)) &&
        (heads == 4 || heads == 8 || heads == 16) && (keyHeads == 1 || keyHeads == 2) &&
        headDim == 256 && indexDim == 128 && ratio == 4 &&
        rotaryDim <= 128 && (rotaryDim & 1) == 0 && CanFuseShortQsa(requests, budget);
    const bool wideDense = shortQsa && kvSupportsTC && rows > 32 && projectIndex && projectQkv &&
        FastllmCudaRuntimeArch() == 120;
    if (wideDense) {
        projectIndex();
        projectQkv();
    }
    const bool alignedDense = shortQsa && (!deferredProj || (wideDense && projectionsReady())) &&
        ((uintptr_t(queryGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) |
          uintptr_t(query.cudaData)) & 15u) == 0u;
    auto prepareDense = [&](auto forMma) {
        constexpr bool mma = decltype(forMma)::value;
        int32_t *denseIndices = mma ? static_cast<int32_t *>(indices.cudaData) : nullptr;
        const dim3 prep(2 + (heads + keyHeads) * maxRequestRows, requests.size());
        Sm70QsaPrepCompress256<IndirectRequests, mma><<<prep, 128, 0, cudaStreamPerThread>>>(
            indirectPacks.front(), g, invFreqs,
            (const half *)queryGate.cudaData, (const half *)key.cudaData,
            (const half *)value.cudaData, (const half *)indexProjection.cudaData,
            (const float *)queryNorm.cudaData, (const float *)keyNorm.cudaData,
            (const float *)indexKeyNorm.cudaData, (half *)query.cudaData, denseIndices);
    };
    if (alignedDense && !wideDense) {
        const int numCounters = rows * heads;
        int *rowCounters = FastllmCudaSplitKGraphCounters::Scope::Take(numCounters);
        Data fallbackCounters;
        if (!rowCounters) {
            fallbackCounters.dataType = INT32;
            fallbackCounters.UpdateUnitSize();
            fallbackCounters.Resize({numCounters});
            fallbackCounters.ToDevice(CUDA, std::vector<int>{device}, false);
            fallbackCounters.Allocate(false);
            if (cudaMemsetAsync(fallbackCounters.cudaData, 0, size_t(numCounters) * sizeof(int), cudaStreamPerThread) == cudaSuccess) {
                rowCounters = static_cast<int *>(fallbackCounters.cudaData);
            }
        }
        if (rowCounters) {
            const bool sm75 = FastllmCudaRuntimeArch() == 75;
            const int denseSplits = sm75 ? ((budget + 63) / 64) : ((heads == 4) ? 10 : 5);
            Data denseScratch(FLOAT32, {rows, denseSplits, heads, headDim + 2});
            denseScratch.ToDevice(CUDA, std::vector<int>{device}, false);
            denseScratch.Allocate(false);
            prepareDense(std::false_type{});
            const auto &pack = indirectPacks.front();
            if (sm75) {
                Sm75QsaDenseMerge8<<<dim3(denseSplits, rows), 256, 0, cudaStreamPerThread>>>(
                    pack, g, (const half *)query.cudaData, (const half *)queryGate.cudaData,
                    (float *)denseScratch.cudaData, rowCounters, (half *)output.cudaData);
            } else if (heads == 4) {
                Sm70QsaDenseAttnMerge256<IndirectRequests, 10><<<dim3(10, 4, rows), 256, 0, cudaStreamPerThread>>>(
                    pack, g, (const half *)query.cudaData, (const half *)queryGate.cudaData,
                    (float *)denseScratch.cudaData, rowCounters, (half *)output.cudaData);
            } else {
                Sm70QsaDenseAttnMerge256<IndirectRequests, 5><<<dim3(5, heads, rows), 256, 0, cudaStreamPerThread>>>(
                    pack, g, (const half *)query.cudaData, (const half *)queryGate.cudaData,
                    (float *)denseScratch.cudaData, rowCounters, (half *)output.cudaData);
            }
            AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen SM7x dense QSA launch failed");
            DeviceSync();
            return true;
        }
    }

    if (wideDense && alignedDense) {
        prepareDense(std::true_type{});
    } else {
        PrepareQsaRequests(indirectPacks, requests, g, invFreqs, queryGate, key, value, indexProjection,
                queryNorm, keyNorm, indexQueryNorm, indexKeyNorm, query, indexQuery, indices,
                pagedBatchMeta, capacity, maxRequestRows, FastllmCudaRuntimeArch() == 75,
                wideDense ? nullptr : projectIndex, wideDense ? nullptr : projectQkv);
    }

    const bool allowTC = kvSupportsTC && (reinterpret_cast<uintptr_t>(queryGate.cudaData) % 16 == 0);
    const bool pairSplit = pairSplitCandidate && allowTC;
    if (isPairShardedKv && !pairSplit) return false;
    const int attnHeads = pairSplit ? (heads * 2) : heads;
    const int splits = pairSplit
        ? (width + 31) / 32
        : ((FastllmCudaRuntimeArch() == 75 && allowTC)
               ? (width + 31) / 32
               : QsaScratchSplits(width, heads / keyHeads, kvType, allowTC));
    Data scratch(FLOAT32, {rows, splits, attnHeads, headDim + 2});
    scratch.ToDevice(CUDA, std::vector<int>{device}, false); scratch.Allocate(false);

    if (pairSplit) {
        Data fullQuery(FLOAT16, {rows, 8, headDim}), localO(FLOAT16, {rows, 8, headDim}),
            localML(FLOAT32, {rows, 8, 2});
        for (Data *d : {&fullQuery, &localO, &localML}) {
            d->ToDevice(CUDA, std::vector<int>{device}, false);
            d->Allocate(false);
        }
        AssertInFastLLM(FastllmCudaCustomPairExchangeQ4(query.cudaData, fullQuery.cudaData, rows, device),
            "Qwen indirect pair-split Q exchange failed");
        Geometry gFull = g;
        gFull.heads = 8;
        AttentionCase opPair{nullptr, gFull, fullQuery.cudaData, queryGate.cudaData,
            (const int32_t*)indices.cudaData, (float*)scratch.cudaData, output.cudaData,
            rows, true, &indirectPacks, kvType, actType};
        static const bool useQsaDecC32 = []() {
            const char *e = std::getenv("FASTLLM_SM75_QSA_DEC_C32");
            return !(e && e[0] == '0');
        }();
        if (useQsaDecC32 && rows <= 2 && FastllmCudaRuntimeArch() == 75) {
            LaunchAttentionTCPairSplit<256, 8, 32>(opPair, (half*)localO.cudaData, (float2*)localML.cudaData);
        } else {
            LaunchAttentionTCPairSplit<256, 8, 64>(opPair, (half*)localO.cudaData, (float2*)localML.cudaData);
        }
        AssertInFastLLM(cudaGetLastError() == cudaSuccess &&
            FastllmCudaCustomPairMergeOLseGate4(localO.cudaData, localML.cudaData,
                queryGate.cudaData, output.cudaData, rows, device),
            "Qwen indirect pair-split O/LSE merge failed");
        DeviceSync();
        return true;
    }

    AttentionCase operation{nullptr, g, query.cudaData, queryGate.cudaData,
        (const int32_t*)indices.cudaData, (float*)scratch.cudaData, output.cudaData,
        rows, allowTC, &indirectPacks, kvType, actType};
    const int selected = allowTC ? 3 : (Qwen4IsQuantizedKV(kvType) ? 2 : 0);
    AssertInFastLLM(RunAttention(&operation, selected) && cudaGetLastError() == cudaSuccess,
        "Qwen indirect QSA graph launch failed");
    DeviceSync();
    return true;
}

} // namespace fastllm::qwen4
