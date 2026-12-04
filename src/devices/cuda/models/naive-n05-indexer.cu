#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-indexer-attention.cuh"
#include "naive-n05-indexer.cuh"
#include "naive-n05-dsa-flash-sm90.cuh"
#include "naive-n05-router-sm90.cuh"
#include <unordered_set>

namespace naive_indexer {
namespace {
using BF = __nv_bfloat16;
constexpr int kQueries = 8, kThreads = 256;
constexpr int kSharedBytes = (128 + 64) * 256 + 128 * 8;

// K-major 128-byte swizzle. Each 64-column slab spans all matrix rows.
__device__ __forceinline__ int offset(int row, int col, int rows) {
    return col / 64 * rows * 64 + row * 64 + ((col % 64) ^ ((row % 8) * 8));
}
__device__ __forceinline__ unsigned long long descriptor(const BF *p) {
    return ((unsigned)__cvta_generic_to_shared(p) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void mma(float (&c)[32], unsigned long long a, unsigned long long b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{ .reg .pred p; setp.ne.u32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
                 "%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
                   "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]),
                   "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]),
                   "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
                   "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
                 : "l"(a), "l"(b));
#endif
}
// Fold sixteen heads into the MMA M dimension. Q keeps its original E4M3
// values/scales, K keeps its storage precision, and weighted heads accumulate
// in ascending order. Reuse Q storage for dot products after both groups finish.
__global__ __launch_bounds__(256) void IndexerScores(const BF *q, FastllmNaiveKV k, const float *qscale,
                                                     const BF *weights, float *scores, int rows, int keys,
                                                     int past, int stride) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int Queries = kQueries, Threads = kThreads, M = Queries * 16;
    extern __shared__ __align__(1024) unsigned char buffer[];
    BF *sq = (BF *)buffer, *sk = sq + M * 128;
    float *sc = (float *)(sk + 64 * 128), *w = sc + M;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wg = tid / 128;
    int firstQ = blockIdx.y * Queries, firstK = blockIdx.x * 64;
    if (firstK > past + min(rows - 1, firstQ + Queries - 1)) {
        for (int i = tid; i < Queries * 64; i += Threads) {
            int row = firstQ + i / 64, col = firstK + i % 64;
            if (row < rows && col < keys)
                scores[(size_t)row * keys + col] = -INFINITY;
        }
        return;
    }
    for (int i = tid; i < M * 16; i += Threads) {
        int row = i / 16, d = i % 16 * 8;
        const BF *src = q + ((size_t)min(firstQ + row / 16, rows - 1) * 16 + row % 16) * 128 + d;
        unsigned dst = (unsigned)__cvta_generic_to_shared(sq + offset(row, d, M));
        int valid = firstQ + row / 16 < rows ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid)
                     : "memory");
    }
    for (int i = tid; i < 64 * 16; i += Threads) {
        int row = i / 16, d = i % 16 * 8;
        auto src = k.IndexRow(min(firstK + row, keys - 1), stride) + d;
        if (stride % 8 == 0 && !src.fp8) {
            unsigned dst = (unsigned)__cvta_generic_to_shared(sk + offset(row, d, 64));
            int valid = firstK + row < keys ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src.data), "r"(valid)
                         : "memory");
        } else if (stride % 8 == 0)
            *(uint4 *)(sk + offset(row, d, 64)) = firstK + row < keys ? src.Load8() : make_uint4(0, 0, 0, 0);
        else
            for (int j = 0; j < 8; ++j)
                sk[offset(row, d + j, 64)] = firstK + row < keys ? src[j] : __float2bfloat16(0.f);
    }
    if (tid < M) {
        int row = firstQ + tid / 16, h = tid % 16;
        sc[tid] = row < rows ? qscale[row * 16 + h] : 0.f;
        w[tid] = row < rows ? (float)weights[row * 16 + h] : 0.f;
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float dot[32] = {};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int d = 0; d < 128; d += 16)
        mma(dot, descriptor(sq + offset(wg * 64, d, M)), descriptor(sk + offset(0, d, 64)));
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
    {
        __syncthreads(); // Every warp group must finish reading the swizzled Q storage.
        float *partial = (float *)sq;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int m = warp * 16 + lane / 4 + half * 8, col = n * 8 + (lane % 4) * 2;
                *(float2 *)(partial + m * 64 + (col ^ ((m & 7) * 8))) =
                    make_float2(dot[n * 4 + half * 2], dot[n * 4 + half * 2 + 1]);
            }
        }
        __syncthreads();
        for (int i = tid; i < Queries * 64; i += Threads) {
            int row = i / 64, col = i % 64;
            float total = 0;
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                int m = row * 16 + h;
                float scaled = partial[m * 64 + (col ^ ((m & 7) * 8))] * sc[m];
                total += fmaxf(scaled, 0.f) * w[m];
            }
            if (firstQ + row < rows && firstK + col < keys)
                scores[(size_t)(firstQ + row) * keys + firstK + col] =
                    firstK + col <= past + firstQ + row ? total * k.IndexScale(firstK + col, stride) : -INFINITY;
        }
    }
#endif
}
} // namespace

bool Prepare() {
    if (FastllmCudaRuntimeArch() != 90)
        return false;
    static thread_local std::unordered_set<int> initialized;
    int device = FastllmCudaGetDevice();
    if (initialized.count(device))
        return true;
    if (FastllmCudaGraphIsCapturingFast())
        return false;
    if (cudaFuncSetAttribute(IndexerScores, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes) !=
        cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    initialized.insert(device);
    naive_dsa_sm90::PrepareFlashDecode();
    naive_router_sm90::Prepare();
    return true;
}

void Launch(const BF *q, FastllmNaiveKV keys, const float *scales, const BF *weights, float *scores,
            int queries, int keyCount, int past, int stride) {
    IndexerScores<<<dim3((past + queries + 63) / 64, (queries + kQueries - 1) / kQueries), kThreads,
                    kSharedBytes>>>(q, keys, scales, weights, scores, queries, keyCount, past, stride);
}
} // namespace naive_indexer

#include "naive-n05-indexer-fp8.cuh"

#include "naive-n05-sm90-replicated-dsa.cuh"

namespace naive_indexer {
namespace {
constexpr int kWgmmaGroupLimit = 90;
constexpr int kWgmmaSmallLimit = 24;

template <int Queries>
struct WgmmaCompactGroup {
    FastllmNaiveKV key;
    const void *const *cache;
    int stride;
    const __nv_bfloat16 *query[Queries];
    const float *scale[Queries];
    unsigned *scores[Queries];
    const int *live[Queries];
    int sequence[Queries];
};

template <int Queries, int MaxGroups>
struct WgmmaCompactBatch {
    int count;
    WgmmaCompactGroup<Queries> groups[MaxGroups];
};
static_assert(sizeof(WgmmaCompactBatch<8, kWgmmaGroupLimit>) + 128 <= 32764);
static_assert(sizeof(WgmmaCompactBatch<6, kWgmmaGroupLimit>) + 128 <= 32764);
static_assert(sizeof(WgmmaCompactBatch<4, kWgmmaGroupLimit>) + 128 <= 32764);

template <int Threads>
__device__ __forceinline__ void LoadWgmmaKeyTileSlow(const FastllmNaiveKV &keyRef, const void *const *cache, int stride,
                                                     int first, int n, int t,
                                                     unsigned char *dst, float *scaleDst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    FastllmNaiveKV keyKv = keyRef;
    keyKv.Bind(cache);
    constexpr int kKeys = 64, kDim = 128;
    const size_t rowBytes = (size_t)stride * (keyKv.fp8 ? 1 : 2);
    const bool onePage = !keyKv.pages || keyKv.pageLen % kKeys == 0;
    const auto tile = onePage ? keyKv.IndexRow(first, stride) : FastllmNaiveKVRow{};
    const int maxLocal = n - 1 - first;
    for (int i = t; i < kKeys * (kDim / 16); i += Threads) {
        const int key = i >> 3, d = (i & 7) << 4;
        const auto base = onePage
            ? FastllmNaiveKVRow((const char *)tile.data + (size_t)min(key, maxLocal) * rowBytes, true)
            : keyKv.IndexRow(min(first + key, n - 1), stride);
        const unsigned smemAddr = (unsigned)__cvta_generic_to_shared(dst + native_fp8::storageOffset(key, d));
        const int valid = (first + key < n) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(smemAddr), "l"((const unsigned char *)base.data + d), "r"(valid) : "memory");
    }
    if (t < kKeys && keyKv.scaledIndexer) {
        const auto base = onePage
            ? FastllmNaiveKVRow((const char *)tile.data + (size_t)min(t, maxLocal) * rowBytes, true)
            : keyKv.IndexRow(min(first + t, n - 1), stride);
        const unsigned smemAddr = (unsigned)__cvta_generic_to_shared(&scaleDst[t]);
        const int valid = (first + t < n) ? 4 : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
            :: "r"(smemAddr), "l"((const unsigned char *)base.data + 128), "r"(valid) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned OrderedScoreBitsFast(float v) {
    const int s = __float_as_int(v);
    return static_cast<unsigned>(s) ^ (static_cast<unsigned>(s >> 31) | 0x80000000u);
}

// Persistent, length-balanced 1D Hopper FP8 WGMMA scorer.
// Supports Queries = 4 (DSpark 3), 6 (DSpark 5), and 8 (DSpark 7).
// Uses packed 2-step warp reduction (2x fewer SHFL+FADD), hoisted cp.async/WGMMA descriptors,
// direct coalesced global score stores (no sOut staging), and zero stack spills at 4/8 CTAs/SM.
template <int Queries, int MaxGroups>
__global__ __launch_bounds__(Queries > 4 ? 256 : 128, Queries > 4 ? 4 : 8)
void HopperWgmmaScoresKernel(const __nv_bfloat16 *weights,
                             const __grid_constant__ WgmmaCompactBatch<Queries, MaxGroups> batch) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static_assert(Queries == 4 || Queries == 6 || Queries == 8);
    constexpr int kKeys = 64, kHeads = 16, kDim = 128, kStages = 2;
    constexpr int kQSlots = (Queries > 4) ? 8 : 4;
    constexpr int Threads = (Queries > 4) ? 256 : 128;
    const int t = threadIdx.x;
    const int wg = (Queries > 4) ? (t >> 7) : 0;
    const int groupCount = batch.count;

    struct UniformGroupState {
        const unsigned char *poolIdxBase;
        const int *pages;
        size_t rowBytes;
        int pageShift, pageMask, scaled, fastPaged, stride;
        int n, localStart, localCount, fullTiles;
        int curTile, tileEnd, gIdx;
    };

    __shared__ int sGroupEnd[MaxGroups];
    __shared__ int sPrefix[MaxGroups + 1];
    __shared__ int sEnds[Queries];
    __shared__ unsigned *sScorePtr[Queries];
    __shared__ UniformGroupState sSt;
    __shared__ __align__(1024) unsigned char qs[kQSlots * kHeads * kDim];
    __shared__ __align__(1024) unsigned char buffers[kStages][kKeys * kDim];
    __shared__ __align__(16) float keyScales[kStages][kKeys];
    __shared__ __align__(16) float4 sSW4[Queries][4];

    if (t < groupCount) {
        int m = 0;
#pragma unroll
        for (int q = 0; q < Queries; ++q) m = max(m, *batch.groups[t].live[q]);
        sGroupEnd[t] = m;
        sPrefix[t + 1] = m > 0 ? ((m + kKeys - 1) >> 6) : 0;
    }
    __syncthreads();
    if (t == 0) {
        sPrefix[0] = 0;
        for (int g = 0; g < groupCount; ++g) sPrefix[g + 1] += sPrefix[g];
        const int totalTiles = sPrefix[groupCount];
        const int tb = totalTiles > 0 ? (int)((int64_t)totalTiles * blockIdx.x / gridDim.x) : 0;
        const int te = totalTiles > 0 ? (int)((int64_t)totalTiles * (blockIdx.x + 1) / gridDim.x) : 0;
        int lo = 0, hi = groupCount - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sPrefix[mid + 1] <= tb) lo = mid + 1;
            else hi = mid;
        }
        sSt.curTile = tb;
        sSt.tileEnd = te;
        sSt.gIdx = lo;
    }
    __syncthreads();
    if (sSt.curTile >= sSt.tileEnd) return;

    const int localT = t & 127;
    const int warp = localT >> 5, lane = localT & 31;
    const int sub = lane & 3;
    const int myKey = warp * 16 + (lane >> 2) + ((sub & 1) << 3);
    const unsigned sDstKBase = (unsigned)__cvta_generic_to_shared(
        buffers[0] + native_fp8::storageOffset(t >> 3, (t & 7) << 4));

    while (sSt.curTile < sSt.tileEnd && sSt.gIdx < groupCount) {
        if (t == 0) {
            int gIdx = sSt.gIdx;
            while (gIdx < groupCount && sPrefix[gIdx + 1] <= sSt.curTile) ++gIdx;
            sSt.gIdx = gIdx;
            if (gIdx < groupCount) {
                const int segEnd = min(sSt.tileEnd, sPrefix[gIdx + 1]);
                sSt.localStart = sSt.curTile - sPrefix[gIdx];
                sSt.localCount = segEnd - sSt.curTile;
                sSt.curTile = segEnd;
                const auto &g = batch.groups[gIdx];
                FastllmNaiveKV keyKv = g.key;
                keyKv.Bind(g.cache);
                const int n = sGroupEnd[gIdx];
                const int scaled = keyKv.scaledIndexer ? 1 : 0;
                const size_t rb = (size_t)g.stride * (keyKv.fp8 ? 1 : 2);
                const int fp = (keyKv.fp8 && !keyKv.fp4 && (!keyKv.pages || (keyKv.pageShift >= 0 && keyKv.pageLen >= kKeys))) ? 1 : 0;
                sSt.n = n;
                sSt.stride = g.stride;
                sSt.rowBytes = rb;
                sSt.scaled = scaled;
                sSt.pages = keyKv.pages;
                sSt.pageShift = keyKv.pageShift;
                sSt.pageMask = keyKv.pageLen - 1;
                sSt.fastPaged = fp;
                sSt.poolIdxBase = reinterpret_cast<const unsigned char *>(keyKv.base) + (size_t)keyKv.offset +
                                  rb - (scaled ? FastllmNaiveIndexerBytes : 128);
                int minLive = n;
#pragma unroll
                for (int q = 0; q < Queries; ++q) {
                    const int ev = *g.live[q];
                    sEnds[q] = ev;
                    sScorePtr[q] = ev > 0 ? g.scores[q] : nullptr;
                    if (ev > 0 && ev < minLive) minLive = ev;
                }
                sSt.fullTiles = fp ? min(sSt.localCount, max(0, (minLive >> 6) - sSt.localStart)) : 0;
            }
        }
        __syncthreads();
        if (sSt.gIdx >= groupCount) break;
        if (sSt.localCount <= 0) {
            if (t == 0) ++sSt.gIdx;
            __syncthreads();
            continue;
        }

        // Vectorized 8-BF16 -> 8-FP8 query packing into 128B-swizzled SMEM.
        {
            const auto &g = batch.groups[sSt.gIdx];
            for (int i = t; i < kQSlots * kHeads * (kDim / 8); i += Threads) {
                const int rowIdx = i >> 4, d = (i & 15) * 8;
                const int q = rowIdx >> 4, h = rowIdx & 15;
                uint2 packed = make_uint2(0u, 0u);
                if (q < Queries && sEnds[q] > 0) {
                    const uint4 raw = *reinterpret_cast<const uint4 *>(g.query[q] + h * kDim + d);
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
                    const unsigned p0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
                    const unsigned p1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
                    const unsigned p2 = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
                    const unsigned p3 = __nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3);
                    packed = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
                }
                *reinterpret_cast<uint2 *>(qs + native_fp8::storageOffset(rowIdx, d)) = packed;
            }
            if (t < Queries * 4) {
                const int q = t >> 2, sIdx = t & 3;
                const bool live = sEnds[q] > 0;
                const float *sc = g.scale[q];
                const __nv_bfloat16 *wt = weights + size_t(g.sequence[q]) * kHeads;
                sSW4[q][sIdx] = live
                    ? make_float4(sc[sIdx * 2 + 0] * (float)wt[sIdx * 2 + 0],
                                  sc[sIdx * 2 + 1] * (float)wt[sIdx * 2 + 1],
                                  sc[8 + sIdx * 2 + 0] * (float)wt[8 + sIdx * 2 + 0],
                                  sc[8 + sIdx * 2 + 1] * (float)wt[8 + sIdx * 2 + 1])
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }

        auto loadTileFast = [&](int first, int st) {
            const int *pages = sSt.pages;
            const int ps = sSt.pageShift;
            const size_t rb = sSt.rowBytes;
            const int physRow = pages ? ((pages[first >> ps] << ps) | (first & sSt.pageMask)) : first;
            const unsigned char *basePtr = sSt.poolIdxBase + (size_t)(physRow + (t >> 3)) * rb + ((t & 7) << 4);
            const unsigned sK0 = sDstKBase + (st ? 8192u : 0u);
            if constexpr (Threads == 256) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0), "l"(basePtr) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0 + 4096u), "l"(basePtr + 32 * rb) : "memory");
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0), "l"(basePtr) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0 + 2048u), "l"(basePtr + 16 * rb) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0 + 4096u), "l"(basePtr + 32 * rb) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sK0 + 6144u), "l"(basePtr + 48 * rb) : "memory");
            }
            if (t < kKeys && sSt.scaled) {
                const unsigned char *scPtr = sSt.poolIdxBase + (size_t)(physRow + t) * rb + 128;
                const unsigned sSc = (unsigned)__cvta_generic_to_shared(&keyScales[st][t]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sSc), "l"(scPtr) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        // Hot fast-path loop: 100% full tiles, zero slow fallback, minimal live registers -> 0 spills!
        if (sSt.fullTiles > 0) {
            int first = sSt.localStart * kKeys;
            const int endFirst = (sSt.localStart + sSt.fullTiles) * kKeys;
            loadTileFast(first, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            int stage = 0;
            for (; first < endFirst; first += kKeys) {
                const float myKs = sSt.scaled ? keyScales[stage][myKey] : 1.f;
                const unsigned long long kDesc = native_fp8::descriptor(buffers[stage]);
                const unsigned long long qDesc = native_fp8::descriptor(qs + wg * 64 * kDim);
                float dot[32];
                asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
                native_fp8::mmaFp8Init(dot, kDesc + 0, qDesc + 0);
                native_fp8::mmaFp8(dot, kDesc + 2, qDesc + 2);
                native_fp8::mmaFp8(dot, kDesc + 4, qDesc + 4);
                native_fp8::mmaFp8(dot, kDesc + 6, qDesc + 6);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

                const bool hasNext = (first + kKeys < endFirst);
                if (hasNext) {
                    loadTileFast(first + kKeys, stage ^ 1);
                }
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

#pragma unroll
                for (int ql = 0; ql < 4; ++ql) {
                    const int q = wg * 4 + ql;
                    if (q < Queries) {
                        const float4 sw = sSW4[q][sub];
                        float p0 = fmaxf(dot[ql * 8 + 0], 0.f) * sw.x;
                        p0 = fmaf(fmaxf(dot[ql * 8 + 1], 0.f), sw.y, p0);
                        p0 = fmaf(fmaxf(dot[ql * 8 + 4], 0.f), sw.z, p0);
                        p0 = fmaf(fmaxf(dot[ql * 8 + 5], 0.f), sw.w, p0);
                        float p1 = fmaxf(dot[ql * 8 + 2], 0.f) * sw.x;
                        p1 = fmaf(fmaxf(dot[ql * 8 + 3], 0.f), sw.y, p1);
                        p1 = fmaf(fmaxf(dot[ql * 8 + 6], 0.f), sw.z, p1);
                        p1 = fmaf(fmaxf(dot[ql * 8 + 7], 0.f), sw.w, p1);
                        const float send = (sub & 1) ? p0 : p1;
                        float keep = (sub & 1) ? p1 : p0;
                        keep += __shfl_xor_sync(0xffffffffu, send, 1);
                        keep += __shfl_xor_sync(0xffffffffu, keep, 2);
                        if (sub < 2) {
                            unsigned *const dst = sScorePtr[q];
                            if (dst) {
                                dst[first + myKey] = OrderedScoreBitsFast(keep * myKs);
                            }
                        }
                    }
                }
                if (hasNext) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                }
                stage ^= 1;
            }
        }
        // Cold tail / generic paged fallback (at most 1 tile per request on standard pow2 pages).
        // Deliberately non-overlapped so LoadWgmmaKeyTileSlow never shares live registers with dot[32].
        if (sSt.fullTiles < sSt.localCount) {
            for (int iter = sSt.fullTiles; iter < sSt.localCount; ++iter) {
                const int first = (sSt.localStart + iter) * kKeys;
                if (sSt.fastPaged && first + kKeys <= sSt.n) {
                    loadTileFast(first, 0);
                } else {
                    const auto &g = batch.groups[sSt.gIdx];
                    LoadWgmmaKeyTileSlow<Threads>(g.key, g.cache, sSt.stride, first, sSt.n, t, buffers[0], keyScales[0]);
                }
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();

                const float myKs = sSt.scaled ? keyScales[0][myKey] : 1.f;
                const unsigned long long kDesc = native_fp8::descriptor(buffers[0]);
                const unsigned long long qDesc = native_fp8::descriptor(qs + wg * 64 * kDim);
                float dot[32];
                asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
                native_fp8::mmaFp8Init(dot, kDesc + 0, qDesc + 0);
                native_fp8::mmaFp8(dot, kDesc + 2, qDesc + 2);
                native_fp8::mmaFp8(dot, kDesc + 4, qDesc + 4);
                native_fp8::mmaFp8(dot, kDesc + 6, qDesc + 6);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

#pragma unroll
                for (int ql = 0; ql < 4; ++ql) {
                    const int q = wg * 4 + ql;
                    if (q < Queries) {
                        const float4 sw = sSW4[q][sub];
                        float p0 = fmaxf(dot[ql * 8 + 0], 0.f) * sw.x;
                        p0 = fmaf(fmaxf(dot[ql * 8 + 1], 0.f), sw.y, p0);
                        p0 = fmaf(fmaxf(dot[ql * 8 + 4], 0.f), sw.z, p0);
                        p0 = fmaf(fmaxf(dot[ql * 8 + 5], 0.f), sw.w, p0);
                        float p1 = fmaxf(dot[ql * 8 + 2], 0.f) * sw.x;
                        p1 = fmaf(fmaxf(dot[ql * 8 + 3], 0.f), sw.y, p1);
                        p1 = fmaf(fmaxf(dot[ql * 8 + 6], 0.f), sw.z, p1);
                        p1 = fmaf(fmaxf(dot[ql * 8 + 7], 0.f), sw.w, p1);
                        const float send = (sub & 1) ? p0 : p1;
                        float keep = (sub & 1) ? p1 : p0;
                        keep += __shfl_xor_sync(0xffffffffu, send, 1);
                        keep += __shfl_xor_sync(0xffffffffu, keep, 2);
                        if (sub < 2) {
                            unsigned *const dst = sScorePtr[q];
                            if (dst && first + myKey < sEnds[q]) {
                                dst[first + myKey] = OrderedScoreBitsFast(keep * myKs);
                            }
                        }
                    }
                }
                if (iter + 1 < sSt.localCount) {
                    __syncthreads();
                }
            }
        }

        if (t == 0) ++sSt.gIdx;
        __syncthreads();
    }
#endif
}

template <int Queries, int MaxGroups>
bool LaunchWgmmaCompact(const WgmmaGroup *groups, int count, int numCTAs, const __nv_bfloat16 *weights) {
    WgmmaCompactBatch<Queries, MaxGroups> batch{};
    batch.count = count;
    for (int i = 0; i < count; ++i) {
        const auto &src = groups[i];
        auto &dst = batch.groups[i];
        dst.key = src.key;
        dst.cache = src.cache;
        dst.stride = src.stride;
        for (int q = 0; q < Queries; ++q) {
            dst.query[q] = src.query[q];
            dst.scale[q] = src.scale[q];
            dst.scores[q] = src.scores[q];
            dst.live[q] = src.live[q];
            dst.sequence[q] = src.sequence[q];
        }
    }
    constexpr int Threads = (Queries > 4) ? 256 : 128;
    HopperWgmmaScoresKernel<Queries, MaxGroups><<<numCTAs, Threads, 0, cudaStreamPerThread>>>(weights, batch);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace

bool LaunchWgmmaScores(const WgmmaGroup *groups, int groupCount, int queries,
                       int scoreBlocks, const __nv_bfloat16 *weights) {
    if (!groups || groupCount <= 0 || (queries != 4 && queries != 6 && queries != 8) || scoreBlocks <= 0)
        return false;
    // This translation unit is built exclusively for sm_90a.
    if (FastllmCudaRuntimeArch() != 90) return false;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, FastllmCudaGetDevice());
    if (sms <= 0) return false;
    const int targetCTAs = sms * (queries > 4 ? 4 : 8);
    for (int start = 0; start < groupCount; start += kWgmmaGroupLimit) {
        const int n = std::min(kWgmmaGroupLimit, groupCount - start);
        const int maxTiles = std::min<int64_t>(targetCTAs, int64_t(n) * scoreBlocks);
        const int numCTAs = std::max(1, maxTiles);
        bool ok = false;
        if (queries == 8) {
            ok = n <= kWgmmaSmallLimit
                ? LaunchWgmmaCompact<8, kWgmmaSmallLimit>(groups + start, n, numCTAs, weights)
                : LaunchWgmmaCompact<8, kWgmmaGroupLimit>(groups + start, n, numCTAs, weights);
        } else if (queries == 6) {
            ok = n <= kWgmmaSmallLimit
                ? LaunchWgmmaCompact<6, kWgmmaSmallLimit>(groups + start, n, numCTAs, weights)
                : LaunchWgmmaCompact<6, kWgmmaGroupLimit>(groups + start, n, numCTAs, weights);
        } else {
            ok = n <= kWgmmaSmallLimit
                ? LaunchWgmmaCompact<4, kWgmmaSmallLimit>(groups + start, n, numCTAs, weights)
                : LaunchWgmmaCompact<4, kWgmmaGroupLimit>(groups + start, n, numCTAs, weights);
        }
        if (!ok) return false;
    }
    return true;
}
} // namespace naive_indexer

bool FastllmCudaTrySm90FlashDsaPrefill(const std::vector<FastllmNaivePrefillAttentionItem> &items,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim) {
    using namespace fastllm;
    if (items.empty() || FastllmCudaRuntimeArch() != 90) return false;
    if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0 || (heads / kvHeads) % 16 != 0 ||
        dim != 192 || valueDim != 128) return false;
    const float *sinkPtr = nullptr;
    if (!sink.dims.empty()) {
        if (sink.dataType != FLOAT32 || sink.dataDevice != DataDevice::CUDA || !sink.cudaData ||
            sink.Count(0) < (uint64_t)heads) return false;
        sinkPtr = (const float *)sink.cudaData;
    }
    const DataType kvType = items.front().key ? items.front().key->dataType : DATA_AUTO_NONE;
    if (kvType != FP8_E4M3 && kvType != BFLOAT16) return false;
    for (const auto &item : items) {
        if (!item.query || !item.key || !item.value || !item.indices || !item.output || item.past < 0 ||
            item.packed.completedRows != nullptr) return false;
        const auto &q = *item.query, &k = *item.key, &v = *item.value, &ids = *item.indices;
        if (q.dims.size() != 3 || q.dims[0] != 1 || q.dims[1] <= 0 || q.dims[2] != (int64_t)heads * 192 ||
            k.dims.size() != 3 || k.dims[0] != 1 || k.dims[1] <= 0 || k.dims[2] < (int64_t)kvHeads * 192 ||
            k.dims[2] % 8 != 0 ||
            v.dims.size() != 3 || v.dims[0] != 1 || v.dims[1] != k.dims[1] || v.dims[2] != (int64_t)kvHeads * 128 ||
            q.dataType != BFLOAT16 || k.dataType != kvType || v.dataType != kvType ||
            q.dataDevice != DataDevice::CUDA || k.dataDevice != DataDevice::CUDA || v.dataDevice != DataDevice::CUDA ||
            q.dataDeviceIds != k.dataDeviceIds || q.dataDeviceIds != v.dataDeviceIds ||
            !q.cudaData || !k.cudaData || !v.cudaData ||
            (size_t)q.cudaData % 16 != 0 ||
            ids.dataType != INT32 || ids.dims.size() != 2 || ids.dims[0] != q.dims[1] || ids.dims[1] <= 0 ||
            ids.dataDevice != DataDevice::CUDA || ids.dataDeviceIds != q.dataDeviceIds || !ids.cudaData)
            return false;
        if (q.dataDeviceIds.size() != 1 || q.dataDeviceIds.front() != FastllmCudaGetDevice() ||
            (sinkPtr && sink.dataDeviceIds != q.dataDeviceIds)) return false;
        if ((k.isPagedKVCache && (!k.pagedKVCacheData || k.pageLen <= 0)) ||
            (v.isPagedKVCache && (!v.pagedKVCacheData || v.pageLen <= 0))) return false;
        FastllmNaiveKV kvK(k), kvV(v);
        if (!kvK.base || !kvV.base || kvK.fp4 || kvV.fp4 ||
            (size_t)kvK.base % 16 != 0 || (size_t)kvV.base % 16 != 0) return false;
    }
    const bool fp8 = (kvType == FP8_E4M3);
    naive_dsa_sm90::Batch batch{};
    auto flush = [&]() -> bool {
        if (!batch.count) return true;
        bool ok = naive_dsa_sm90::LaunchFlashPrefill(batch, fp8, sinkPtr, heads, kvHeads);
        batch.count = 0;
        batch.rows = 0;
        return ok;
    };
    for (const auto &item : items) {
        const auto &q = *item.query, &k = *item.key, &v = *item.value, &ids = *item.indices;
        const int rows = q.dims[1];
        auto &out = *item.output;
        out.dataType = BFLOAT16; out.UpdateUnitSize();
        out.Resize({1, rows, heads * 128});
        out.ToDevice(DataDevice::CUDA, q.dataDeviceIds, false);
        out.Allocate(false);
        if (batch.count == naive_dsa_sm90::kMaxBatchEntries) {
            if (!flush()) return false;
        }
        auto &e = batch.entries[batch.count++];
        e.query = (const __nv_bfloat16 *)q.cudaData;
        e.key = FastllmNaiveKV(k);
        e.value = FastllmNaiveKV(v);
        e.indices = (const int *)ids.cudaData;
        e.output = (__nv_bfloat16 *)out.cudaData;
        e.rowOffset = batch.rows;
        e.keys = k.dims[1];
        e.topK = ids.dims[1];
        e.past = item.past;
        e.keyStride = k.dims[2];
        batch.rows += rows;
    }
    return flush();
}

int FastllmCudaSm90FlashDsaDecodeSplits(int numRows, int heads) {
    return naive_dsa_sm90::FlashDecodeSplits(numRows, heads);
}

int FastllmCudaSm90FlashDsaDecodeBatchLimit() {
    return naive_dsa_sm90::kDecodeBatchLimit;
}

bool FastllmCudaTrySm90FlashDsaDecodeFp8(const __nv_bfloat16 *query, const float *sink,
                                         const FastllmNaiveDSARow *rows, int numRows,
                                         int heads, int kvHeads, __nv_bfloat16 *output,
                                         float *splitScratch, int splits) {
    return naive_dsa_sm90::LaunchFlashDecodeFp8(query, sink, rows, numRows, heads, kvHeads,
                                                output, splitScratch, splits);
}

size_t FastllmCudaSm90VerifyRouterPartialBytes(int rows) {
    return naive_router_sm90::PartialBytes(rows);
}

bool FastllmCudaTrySm90VerifyRouter(const __nv_bfloat16 *input, const float *weight,
                                    const float *bias, float *partialScratch,
                                    int *indices, float *scores,
                                    int rows, bool normalize, float scale) {
    return naive_router_sm90::LaunchVerifyRouter(input, weight, bias, partialScratch,
                                                 indices, scores, rows, normalize, scale);
}
