#pragma once
#include <type_traits>
#include "naive-n05-indexer-topk-common.cuh"
namespace naive_indexer_ordered_topk {
using namespace naive_indexer_batch;
using naive_topk::kTopK;

union SortStorage {
    RadixSort<1>::TempStorage one;
    RadixSort<2>::TempStorage two;
    RadixSort<4>::TempStorage four;
    RadixSort<8>::TempStorage eight;
};
struct Candidates {
    unsigned keys[2 * kTopK];
    int positions[2 * kTopK];
};
static_assert(sizeof(SortStorage) >= Buckets * sizeof(unsigned), "Histogram must fit in SortStorage");
constexpr size_t SharedBytes = sizeof(Candidates) + sizeof(SortStorage);
static_assert(SharedBytes >= naive_indexer_sortpack::SortBytes<256, 5, true, false>());

__noinline__ __device__ void OrderedTopKFallback(const Row &row) {
    SelectRow(row);
    __syncthreads();
    naive_indexer_sortpack::SortRow<256, 5, true, false>(row);
}

__device__ __forceinline__ void WriteSortedRun(const Candidates &candidates, int start, int count, int keep,
                                                int bits, SortStorage &sort, int *output) {
    if (count <= Threads) WriteRun<1>(candidates, start, count, keep, bits, sort, output);
    else if (count <= 2 * Threads) WriteRun<2>(candidates, start, count, keep, bits, sort, output);
    else if (count <= 4 * Threads) WriteRun<4>(candidates, start, count, keep, bits, sort, output);
    else WriteRun<8>(candidates, start, count, keep, bits, sort, output);
}

// Collapse a warp of equal buckets into one shared-memory atomic.
__device__ __forceinline__ void HistAdd4(unsigned *hist, int b0, int b1, int b2, int b3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int ref = __shfl_sync(0xffffffffu, b0, 0);
    if (__all_sync(0xffffffffu, b0 == ref && b1 == ref && b2 == ref && b3 == ref)) {
        if (!(threadIdx.x & 31)) atomicAdd(hist + ref, 128u);
        return;
    }
#endif
    atomicAdd(hist + b0, 1u);
    atomicAdd(hist + b1, 1u);
    atomicAdd(hist + b2, 1u);
    atomicAdd(hist + b3, 1u);
}

// All lanes participate in HistAdd4 on full tiles. The tail handles unaligned rows and partial warps.
__device__ __forceinline__ unsigned HistogramRange(const Row &row, int begin, int end, unsigned *hist) {
    const int t = threadIdx.x;
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    unsigned localMax = 0;
    const int alignedFullEnd = aligned ? begin + (end - begin) / (Threads * 4) * (Threads * 4) : begin;
    for (int base = begin; base < alignedFullEnd; base += Threads * 4) {
        const uint4 v = *reinterpret_cast<const uint4 *>(row.scores + base + t * 4);
        localMax = max(localMax, max(max(v.x, v.y), max(v.z, v.w)));
        HistAdd4(hist, Bucket(v.x), Bucket(v.y), Bucket(v.z), Bucket(v.w));
    }
    for (int base = alignedFullEnd; base < end; base += Threads * 4) {
        const int idx = base + t * 4;
        const uint4 v = LoadFour(row.scores, idx, end, aligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (idx + j < end) {
                localMax = max(localMax, keys[j]);
                atomicAdd(hist + Bucket(keys[j]), 1u);
            }
        }
    }
    return naive_topk::WarpMax(localMax);
}

// One CTA owns one complete logical score row. Items above the cutoff bucket
// precede every item inside it, so the two stable sorts write disjoint ranks.
__device__ void OrderedTopKRow(const Row &row) {
    const int t = threadIdx.x, n = row.Count(), top = min(n, kTopK);
    if (n <= 0) {
        for (int i = t; i < kTopK; i += Threads) row.indices[i] = -1;
        return;
    }
    extern __shared__ __align__(16) unsigned char shared_storage[];
    auto &candidates = *reinterpret_cast<Candidates *>(shared_storage);
    auto &sort = *reinterpret_cast<SortStorage *>(shared_storage + sizeof(Candidates));
    auto *hist = reinterpret_cast<unsigned *>(shared_storage + sizeof(Candidates));
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned maximum;
    __shared__ int cutoff, higher, boundary;
    if (!t) maximum = 0;
    for (int i = t; i < Buckets; i += Threads) hist[i] = 0;
    __syncthreads();
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    const unsigned localMax = HistogramRange(row, 0, n, hist);
    if (!(t & 31)) atomicMax(&maximum, localMax);
    __syncthreads();
    constexpr int Items = Buckets / Threads;
    unsigned counts[Items], before[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) counts[j] = hist[Buckets - 1 - (t * Items + j)];
    Scan(scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < Items; ++j) if (before[j] < top && before[j] + counts[j] >= top) {
        cutoff = Buckets - 1 - (t * Items + j);
        higher = before[j];
        boundary = counts[j];
    }
    __syncthreads();
    if (boundary > kTopK) {
        OrderedTopKFallback(row);
        return;
    }

    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    // Each half of the scan counts at most kTopK elements. Position-ordered
    // compaction with 4 elements/thread keeps uint4 loads 100% coalesced across warps.
    unsigned offset = 0;
    for (int tile = 0; tile < n; tile += Threads * 4) {
        const int first = tile + t * 4;
        const uint4 v = LoadFour(row.scores, first, n, aligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
        unsigned count = 0;
        bool above[4], take[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            take[j] = first + j < n && keys[j] >= low;
            above[j] = take[j] && keys[j] > last;
            count += above[j] ? 1u << 16 : unsigned(take[j]);
        }
        if (!__syncthreads_or(count)) continue;
        unsigned cursor, total;
        Scan(scan).ExclusiveSum(count, cursor, total);
        __syncthreads();
        cursor += offset;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (take[j]) {
            const int dest = above[j] ? int(cursor >> 16) : kTopK + int(cursor & 0xffffu);
            candidates.keys[dest] = keys[j] - (above[j] ? last + 1 : low);
            candidates.positions[dest] = first + j;
            cursor += above[j] ? 1u << 16 : 1u;
        }
        offset += total;
    }
    __syncthreads();
    if (higher) WriteSortedRun(candidates, 0, higher, higher, max(1, 32 - __clz(maximum - (last + 1))), sort, row.indices);
    __syncthreads();
    const int bits = max(1, 32 - __clz(min(last, maximum) - low));
    const int keep = top - higher;
    int *output = row.indices + higher;
    WriteSortedRun(candidates, kTopK, boundary, keep, bits, sort, output);
    for (int i = top + t; i < kTopK; i += Threads) row.indices[i] = -1;
}

constexpr int kCompactTopKLimit = 96;
template <int Limit>
struct CompactTopKBatch {
    int rank, ranks, page;
    LocalTopKRow rows[Limit];
};
template <int Limit>
__device__ __forceinline__ Row TopKRow(const CompactTopKBatch<Limit> &batch, int i) {
    const auto &x = batch.rows[i];
    Row row{};
    row.live = x.live; row.scores = x.scores;
    row.workspace = x.workspace; row.indices = x.indices;
    row.cpRank = batch.rank; row.cpRanks = batch.ranks; row.contextPageLen = batch.page;
    return row;
}

__global__ void OrderedTopK(const __grid_constant__ LocalTopKBatch batch) {
    OrderedTopKRow(TopKRow(batch, blockIdx.x));
}
__global__ void OrderedTopKCompact(const __grid_constant__ CompactTopKBatch<kCompactTopKLimit> batch) {
    OrderedTopKRow(TopKRow(batch, blockIdx.x));
}

// Multi-CTA exact ordered TopK: splits long rows (> kSingleCtaMax) across up to
// kMaxSplits CTAs in parallel using ws->partials (eight histograms and split offsets) and ws->candidates, then reassembles splits in strict
// split order for 100% bit-exact tie-breaking. Short rows (<= kSingleCtaMax) bypass
// Hist/Cutoff/Compact and run directly in OrderedTopKMultiSort via OrderedTopKRow.
constexpr int kMaxSplits = 8;
constexpr int kSingleCtaMax = 16384;
constexpr int kHistStride = Buckets;
constexpr int kMetaBase = kMaxSplits * kHistStride;
constexpr int kMetaSplitMax = 0;
constexpr int kMetaAboveBase = 8;
constexpr int kMetaAboveCount = 16;
constexpr int kMetaBoundBase = 24;
constexpr int kMetaBoundCount = 32;
constexpr int kMetaCutoff = 40;
constexpr int kMetaHigher = 41;
constexpr int kMetaBoundary = 42;
constexpr int kMetaMaximum = 43;
constexpr int kMetaWords = kMetaMaximum + 1;
static_assert(kMetaBase + kMetaWords <= int(sizeof(naive_topk::Workspace::partials) / sizeof(int)),
              "Multi-CTA OrderedTopK metadata must fit in Workspace::partials");

__device__ __forceinline__ int ActiveSplits(int n, int maxSplits) {
    if (n <= kSingleCtaMax) return 1;
    return max(1, min(maxSplits, (n + 8191) >> 13));
}

__device__ __forceinline__ void SplitRange(int n, int activeSplits, int split, int &begin, int &end) {
    const int chunk = (((n + activeSplits - 1) / activeSplits) + 3) & ~3;
    begin = min(n, split * chunk);
    end = min(n, begin + chunk);
}

template <class BatchT>
__global__ __launch_bounds__(Threads)
void OrderedTopKMultiHist(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax) return;
    const int activeSplits = ActiveSplits(n, maxSplits);
    const int split = blockIdx.x;
    if (split >= activeSplits) return;
    const int t = threadIdx.x;

    __shared__ unsigned hist[Buckets];
    __shared__ unsigned maximum;
    if (!t) maximum = 0;
    for (int i = t; i < Buckets; i += Threads) hist[i] = 0;
    __syncthreads();

    int begin, end;
    SplitRange(n, activeSplits, split, begin, end);
    const unsigned localMax = HistogramRange(row, begin, end, hist);
    if (!(t & 31)) atomicMax(&maximum, localMax);
    __syncthreads();

    auto *dst = reinterpret_cast<unsigned *>(row.workspace->partials + split * kHistStride);
    for (int i = t; i < Buckets; i += Threads) dst[i] = hist[i];
    if (!t) row.workspace->partials[kMetaBase + kMetaSplitMax + split] = static_cast<int>(maximum);
}

template <class BatchT>
__global__ __launch_bounds__(Threads)
void OrderedTopKMultiCutoff(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.x);
    const int n = row.Count();
    if (n <= kSingleCtaMax) return;
    const int activeSplits = ActiveSplits(n, maxSplits);
    const int t = threadIdx.x;
    const int top = min(n, kTopK);
    constexpr int Items = Buckets / Threads;
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[Buckets];
    __shared__ int sCutoff, sBoundary;
    __shared__ int sAbove[kMaxSplits], sBound[kMaxSplits];

    const auto *partials = reinterpret_cast<const unsigned *>(row.workspace->partials);
    for (int i = t; i < Buckets; i += Threads) {
        unsigned sum = 0;
        for (int s = 0; s < activeSplits; ++s) sum += partials[s * kHistStride + i];
        hist[i] = sum;
    }
    __syncthreads();

    unsigned counts[Items], before[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) counts[j] = hist[Buckets - 1 - (t * Items + j)];
    Scan(scan).ExclusiveSum(counts, before);

    auto *meta = row.workspace->partials + kMetaBase;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (before[j] < unsigned(top) && before[j] + counts[j] >= unsigned(top)) {
            const int cut = Buckets - 1 - (t * Items + j);
            sCutoff = cut;
            sBoundary = int(counts[j]);
            meta[kMetaCutoff] = cut;
            meta[kMetaHigher] = int(before[j]);
            meta[kMetaBoundary] = int(counts[j]);
        }
    }
    if (!t) {
        unsigned maximum = 0;
        for (int s = 0; s < activeSplits; ++s)
            maximum = max(maximum, static_cast<unsigned>(meta[kMetaSplitMax + s]));
        meta[kMetaMaximum] = static_cast<int>(maximum);
    }
    __syncthreads();

    // Compute exact per-split above/boundary prefix offsets in parallel (1 warp per split).
    // This lets OrderedTopKMultiCompact write directly to ws->candidates in final sorted-split
    // order with zero SMEM candidate staging, zero global atomics, empty-split skip, and early exit.
    if (sBoundary <= kTopK) {
        const int w = t >> 5, lane = t & 31;
        const int cut = sCutoff;
        if (w < activeSplits) {
            const unsigned *p = partials + w * kHistStride;
            unsigned localAbove = 0;
            for (int b = cut + 1 + lane; b < Buckets; b += 32) localAbove += p[b];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) localAbove += __shfl_down_sync(0xffffffffu, localAbove, d);
            if (!lane) {
                sAbove[w] = int(localAbove);
                sBound[w] = int(p[cut]);
            }
        }
        __syncthreads();
        if (!t) {
            int aPref = 0, bPref = 0;
            for (int s = 0; s < activeSplits; ++s) {
                meta[kMetaAboveBase + s] = aPref;
                meta[kMetaAboveCount + s] = sAbove[s];
                meta[kMetaBoundBase + s] = bPref;
                meta[kMetaBoundCount + s] = sBound[s];
                aPref += sAbove[s];
                bPref += sBound[s];
            }
        }
    }
}

template <class BatchT>
__global__ __launch_bounds__(Threads, 6)
void OrderedTopKMultiCompact(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax) return;
    const int activeSplits = ActiveSplits(n, maxSplits);
    const int split = blockIdx.x;
    if (split >= activeSplits) return;
    const auto *meta = row.workspace->partials + kMetaBase;
    const int boundary = meta[kMetaBoundary];
    if (boundary > kTopK) return;
    const int myAbove = meta[kMetaAboveCount + split];
    const int myBound = meta[kMetaBoundCount + split];
    if ((myAbove | myBound) == 0) return;

    const int cutoff = meta[kMetaCutoff];
    const int aBase = meta[kMetaAboveBase + split];
    const int bBase = meta[kMetaBoundBase + split];
    const unsigned target = (unsigned(myAbove) << 16) | unsigned(myBound);

    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    __shared__ unsigned sWarpTot[Threads / 32];

    int begin, end;
    SplitRange(n, activeSplits, split, begin, end);
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    auto &gCand = row.workspace->candidates;

    unsigned offset = 0;
    constexpr int tileSize = Threads * 8;
    const int alignedEnd = aligned ? begin + (end - begin) / tileSize * tileSize : begin;
    auto compactTile = [&](int tile, auto full) {
        const int p0 = tile + (w << 8) + (lane << 2);
        const int p1 = p0 + 128;
        const uint4 v0 = full ? *reinterpret_cast<const uint4 *>(row.scores + p0) : LoadFour(row.scores, p0, end, aligned);
        const uint4 v1 = full ? *reinterpret_cast<const uint4 *>(row.scores + p1) : LoadFour(row.scores, p1, end, aligned);
        // Fast-path: skip empty 2048-element tiles BEFORE running 10x warp shuffles & bitpacking!
        const unsigned mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                                max(max(v1.x, v1.y), max(v1.z, v1.w)));
        if (!__syncthreads_or(mx >= low)) return;

        const unsigned k0[4] = {v0.x, v0.y, v0.z, v0.w};
        const unsigned k1[4] = {v1.x, v1.y, v1.z, v1.w};
        unsigned c0 = 0, c1 = 0;
        if (mx >= low) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p0 + j < end) && k0[j] >= low) c0 += (k0[j] > last) ? (1u << 16) : 1u;
                if ((full || p1 + j < end) && k1[j] >= low) c1 += (k1[j] > last) ? (1u << 16) : 1u;
            }
        }
        unsigned s0 = c0, s1 = c1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned u0 = __shfl_up_sync(0xffffffffu, s0, d);
            const unsigned u1 = __shfl_up_sync(0xffffffffu, s1, d);
            if (lane >= d) { s0 += u0; s1 += u1; }
        }
        const unsigned tot0 = __shfl_sync(0xffffffffu, s0, 31);
        const unsigned warpTot = tot0 + __shfl_sync(0xffffffffu, s1, 31);
        if (lane == 31) sWarpTot[w] = warpTot;
        __syncthreads();
        unsigned warpBase = offset;
        unsigned tileTotal = 0;
#pragma unroll
        for (int k = 0; k < Threads / 32; ++k) {
            const unsigned wt = sWarpTot[k];
            if (k < w) warpBase += wt;
            tileTotal += wt;
        }
        offset += tileTotal;
        if (c0) {
            unsigned cur0 = warpBase + (s0 - c0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p0 + j < end) && k0[j] >= low) {
                    const bool ab = k0[j] > last;
                    const int dest = ab ? (aBase + int(cur0 >> 16)) : (kTopK + bBase + int(cur0 & 0xffffu));
                    gCand.keys[dest] = k0[j] - (ab ? last + 1 : low);
                    gCand.positions[dest] = p0 + j;
                    cur0 += ab ? (1u << 16) : 1u;
                }
            }
        }
        if (c1) {
            unsigned cur1 = warpBase + tot0 + (s1 - c1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p1 + j < end) && k1[j] >= low) {
                    const bool ab = k1[j] > last;
                    const int dest = ab ? (aBase + int(cur1 >> 16)) : (kTopK + bBase + int(cur1 & 0xffffu));
                    gCand.keys[dest] = k1[j] - (ab ? last + 1 : low);
                    gCand.positions[dest] = p1 + j;
                    cur1 += ab ? (1u << 16) : 1u;
                }
            }
        }
    };
    for (int tile = begin; tile < alignedEnd; tile += tileSize) {
        compactTile(tile, std::true_type{});
        if (offset == target) return;
    }
    for (int tile = alignedEnd; tile < end; tile += tileSize) {
        compactTile(tile, std::false_type{});
        if (offset == target) return;
    }
}

template <class BatchT>
__global__ __launch_bounds__(Threads)
void OrderedTopKMultiSort(const __grid_constant__ BatchT batch) {
    const Row row = TopKRow(batch, blockIdx.x);
    const int n = row.Count();
    if (n <= kSingleCtaMax) {
        OrderedTopKRow(row);
        return;
    }
    const auto *meta = row.workspace->partials + kMetaBase;
    const int boundary = meta[kMetaBoundary];
    if (boundary > kTopK) {
        OrderedTopKFallback(row);
        return;
    }
    const int t = threadIdx.x;
    const int top = min(n, kTopK);
    const int cutoff = meta[kMetaCutoff];
    const int higher = meta[kMetaHigher];
    const unsigned maximum = static_cast<unsigned>(meta[kMetaMaximum]);

    extern __shared__ __align__(16) unsigned char shared_storage[];
    auto &candidates = *reinterpret_cast<Candidates *>(shared_storage);
    auto &sort = *reinterpret_cast<SortStorage *>(shared_storage + sizeof(Candidates));

    // ws->candidates is already compacted in exact ascending position order across all splits.
    const auto &gCand = row.workspace->candidates;
    for (int i = t; i < higher; i += Threads) {
        candidates.keys[i] = gCand.keys[i];
        candidates.positions[i] = gCand.positions[i];
    }
    for (int i = t; i < boundary; i += Threads) {
        candidates.keys[kTopK + i] = gCand.keys[kTopK + i];
        candidates.positions[kTopK + i] = gCand.positions[kTopK + i];
    }
    __syncthreads();

    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    if (higher) WriteSortedRun(candidates, 0, higher, higher, max(1, 32 - __clz(maximum - (last + 1))), sort, row.indices);
    __syncthreads();
    const int bits = max(1, 32 - __clz(min(last, maximum) - low));
    const int keep = top - higher;
    int *output = row.indices + higher;
    WriteSortedRun(candidates, kTopK, boundary, keep, bits, sort, output);
    for (int i = top + t; i < kTopK; i += Threads) row.indices[i] = -1;
}

// 16-split uint16_t Multi-CTA exact ordered TopK + 512-thread Cutoff + 2-CTA parallel
// direct-L2 RadixSort (sorts higher and boundary runs simultaneously without SMEM candidate copy).
// Valid up to kMaxKeys16 = 16 * 65532 = 1,048,512 keys (chunk <= 65532 < 65535 -> zero uint16 overflow).
constexpr int kMaxSplits16 = 16;
constexpr int kMaxKeys16 = kMaxSplits16 * 65532;
constexpr int kHist16U32Stride = Buckets / 2; // 1024 uint32_t = 2048 uint16_t
constexpr int kMeta16Base = kMaxSplits16 * kHist16U32Stride; // 16384
constexpr int kMeta16SplitMax = 0;    // [0..15]
constexpr int kMeta16AboveBase = 16;  // [16..31]
constexpr int kMeta16AboveCount = 32; // [32..47]
constexpr int kMeta16Cutoff = 48;
constexpr int kMeta16Higher = 49;
constexpr int kMeta16Boundary = 50;
constexpr int kMeta16Maximum = 51;
constexpr int kMeta16Words = kMeta16Maximum + 1;
static_assert(kMeta16Base + kMeta16Words <= int(sizeof(naive_topk::Workspace::partials) / sizeof(int)),
              "16-split OrderedTopK metadata must fit in Workspace::partials");
static_assert(2 * kMaxSplits16 <= int(sizeof(naive_topk::Workspace::ties) / sizeof(int)),
              "16-split OrderedTopK boundary offsets must fit in Workspace::ties");

__device__ __forceinline__ int ActiveSplits16(int n, int maxSplits) {
    if (n <= kSingleCtaMax) return 1;
    return max(1, min(maxSplits, (n + 4095) >> 12));
}

template <class BatchT>
__global__ __launch_bounds__(Threads, 4)
void OrderedTopKMultiHist16(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax || n > kMaxKeys16) return;
    const int activeSplits = ActiveSplits16(n, maxSplits);
    const int split = blockIdx.x;
    if (split >= activeSplits) return;
    const int t = threadIdx.x;

    __shared__ unsigned hist[Buckets];
    __shared__ unsigned maximum;
    if (!t) maximum = 0;
    for (int i = t; i < Buckets; i += Threads) hist[i] = 0;
    __syncthreads();

    int begin, end;
    SplitRange(n, activeSplits, split, begin, end);
    const unsigned localMax = HistogramRange(row, begin, end, hist);
    if (!(t & 31)) atomicMax(&maximum, localMax);
    __syncthreads();

    auto *dst32 = reinterpret_cast<unsigned *>(row.workspace->partials + split * kHist16U32Stride);
#pragma unroll
    for (int i = t; i < kHist16U32Stride; i += Threads) {
        dst32[i] = (hist[2 * i] & 0xffffu) | (hist[2 * i + 1] << 16);
    }
    if (!t) row.workspace->partials[kMeta16Base + kMeta16SplitMax + split] = static_cast<int>(maximum);
}

template <class BatchT>
__global__ __launch_bounds__(512)
void OrderedTopKMultiCutoff16(const __grid_constant__ BatchT batch, int maxSplits) {
    constexpr int CT = 512;
    const Row row = TopKRow(batch, blockIdx.x);
    const int n = row.Count();
    if (n <= kSingleCtaMax || n > kMaxKeys16) return;
    const int activeSplits = ActiveSplits16(n, maxSplits);
    const int t = threadIdx.x;
    const int top = min(n, kTopK);
    constexpr int Items = Buckets / CT; // 4
    using Scan = cub::BlockScan<unsigned, CT>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[Buckets];
    __shared__ int sCutoff, sBoundary;
    __shared__ int sAbove[kMaxSplits16], sBound[kMaxSplits16];

    const auto *p32 = reinterpret_cast<const unsigned *>(row.workspace->partials);
    const auto *p2 = reinterpret_cast<const uint2 *>(row.workspace->partials);
    constexpr int kU2Stride = Buckets / 4; // 512
    unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int s = 0; s < activeSplits; ++s) {
        const uint2 v = p2[s * kU2Stride + t];
        s0 += v.x & 0xffffu;
        s1 += v.x >> 16;
        s2 += v.y & 0xffffu;
        s3 += v.y >> 16;
    }
    hist[4 * t + 0] = s0;
    hist[4 * t + 1] = s1;
    hist[4 * t + 2] = s2;
    hist[4 * t + 3] = s3;
    __syncthreads();

    unsigned counts[Items], before[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) counts[j] = hist[Buckets - 1 - (t * Items + j)];
    Scan(scan).ExclusiveSum(counts, before);

    auto *meta = row.workspace->partials + kMeta16Base;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (before[j] < unsigned(top) && before[j] + counts[j] >= unsigned(top)) {
            const int cut = Buckets - 1 - (t * Items + j);
            sCutoff = cut;
            sBoundary = int(counts[j]);
            meta[kMeta16Cutoff] = cut;
            meta[kMeta16Higher] = int(before[j]);
            meta[kMeta16Boundary] = int(counts[j]);
        }
    }
    if (t < 32) {
        unsigned m = t < activeSplits ? static_cast<unsigned>(meta[kMeta16SplitMax + t]) : 0u;
        m = naive_topk::WarpMax(m);
        if (!t) meta[kMeta16Maximum] = static_cast<int>(m);
    }
    __syncthreads();

    if (sBoundary <= kTopK) {
        const int w = t >> 5, lane = t & 31;
        const int cut = sCutoff;
        if (w < activeSplits) {
            const unsigned *pw32 = p32 + w * kHist16U32Stride;
            const uint16_t *p16 = reinterpret_cast<const uint16_t *>(pw32);
            unsigned localAbove = 0;
            const int start = cut + 1;
            if ((start & 1) && lane == 0) localAbove += p16[start];
            const int pStart = (start + 1) >> 1;
            for (int p = pStart + lane; p < kHist16U32Stride; p += 32) {
                const unsigned v = pw32[p];
                localAbove += (v & 0xffffu) + (v >> 16);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) localAbove += __shfl_down_sync(0xffffffffu, localAbove, d);
            if (!lane) {
                sAbove[w] = int(localAbove);
                sBound[w] = int(p16[cut]);
            }
        }
        __syncthreads();
        if (t < 32) {
            const int a = t < activeSplits ? sAbove[t] : 0;
            const int b = t < activeSplits ? sBound[t] : 0;
            int ap = a, bp = b;
#pragma unroll
            for (int d = 1; d < kMaxSplits16; d <<= 1) {
                const int ua = __shfl_up_sync(0xffffffffu, ap, d);
                const int ub = __shfl_up_sync(0xffffffffu, bp, d);
                if (t >= d) { ap += ua; bp += ub; }
            }
            if (t < activeSplits) {
                meta[kMeta16AboveBase + t] = ap - a;
                meta[kMeta16AboveCount + t] = a;
                row.workspace->ties[t] = bp - b;
                row.workspace->ties[kMaxSplits16 + t] = b;
            }
        }
    }
}

template <class BatchT>
__global__ __launch_bounds__(Threads, 6)
void OrderedTopKMultiCompact16(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax || n > kMaxKeys16) return;
    const int activeSplits = ActiveSplits16(n, maxSplits);
    const int split = blockIdx.x;
    if (split >= activeSplits) return;
    const auto *meta = row.workspace->partials + kMeta16Base;
    const int boundary = meta[kMeta16Boundary];
    if (boundary > kTopK) return;
    const int myAbove = meta[kMeta16AboveCount + split];
    const int myBound = row.workspace->ties[kMaxSplits16 + split];
    if ((myAbove | myBound) == 0) return;

    const int cutoff = meta[kMeta16Cutoff];
    const int aBase = meta[kMeta16AboveBase + split];
    const int bBase = row.workspace->ties[split];
    const unsigned target = (unsigned(myAbove) << 16) | unsigned(myBound);

    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    __shared__ unsigned sWarpTot[Threads / 32];

    int begin, end;
    SplitRange(n, activeSplits, split, begin, end);
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    auto &gCand = row.workspace->candidates;

    unsigned offset = 0;
    constexpr int tileSize = Threads * 8;
    const int alignedEnd = aligned ? begin + (end - begin) / tileSize * tileSize : begin;
    auto compactTile = [&](int tile, auto full) {
        const int p0 = tile + (w << 8) + (lane << 2);
        const int p1 = p0 + 128;
        const uint4 v0 = full ? *reinterpret_cast<const uint4 *>(row.scores + p0) : LoadFour(row.scores, p0, end, aligned);
        const uint4 v1 = full ? *reinterpret_cast<const uint4 *>(row.scores + p1) : LoadFour(row.scores, p1, end, aligned);
        const unsigned mx = max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                                max(max(v1.x, v1.y), max(v1.z, v1.w)));
        if (!__syncthreads_or(mx >= low)) return;

        const unsigned k0[4] = {v0.x, v0.y, v0.z, v0.w};
        const unsigned k1[4] = {v1.x, v1.y, v1.z, v1.w};
        unsigned c0 = 0, c1 = 0;
        if (mx >= low) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p0 + j < end) && k0[j] >= low) c0 += (k0[j] > last) ? (1u << 16) : 1u;
                if ((full || p1 + j < end) && k1[j] >= low) c1 += (k1[j] > last) ? (1u << 16) : 1u;
            }
        }
        unsigned s0 = c0, s1 = c1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned u0 = __shfl_up_sync(0xffffffffu, s0, d);
            const unsigned u1 = __shfl_up_sync(0xffffffffu, s1, d);
            if (lane >= d) { s0 += u0; s1 += u1; }
        }
        const unsigned tot0 = __shfl_sync(0xffffffffu, s0, 31);
        const unsigned warpTot = tot0 + __shfl_sync(0xffffffffu, s1, 31);
        if (lane == 31) sWarpTot[w] = warpTot;
        __syncthreads();
        unsigned warpBase = offset;
        unsigned tileTotal = 0;
#pragma unroll
        for (int k = 0; k < Threads / 32; ++k) {
            const unsigned wt = sWarpTot[k];
            if (k < w) warpBase += wt;
            tileTotal += wt;
        }
        offset += tileTotal;
        if (c0) {
            unsigned cur0 = warpBase + (s0 - c0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p0 + j < end) && k0[j] >= low) {
                    const bool ab = k0[j] > last;
                    const int dest = ab ? (aBase + int(cur0 >> 16)) : (kTopK + bBase + int(cur0 & 0xffffu));
                    gCand.keys[dest] = k0[j] - (ab ? last + 1 : low);
                    gCand.positions[dest] = p0 + j;
                    cur0 += ab ? (1u << 16) : 1u;
                }
            }
        }
        if (c1) {
            unsigned cur1 = warpBase + tot0 + (s1 - c1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p1 + j < end) && k1[j] >= low) {
                    const bool ab = k1[j] > last;
                    const int dest = ab ? (aBase + int(cur1 >> 16)) : (kTopK + bBase + int(cur1 & 0xffffu));
                    gCand.keys[dest] = k1[j] - (ab ? last + 1 : low);
                    gCand.positions[dest] = p1 + j;
                    cur1 += ab ? (1u << 16) : 1u;
                }
            }
        }
    };
    for (int tile = begin; tile < alignedEnd; tile += tileSize) {
        compactTile(tile, std::true_type{});
        if (offset == target) return;
    }
    for (int tile = alignedEnd; tile < end; tile += tileSize) {
        compactTile(tile, std::false_type{});
        if (offset == target) return;
    }
}

template <class BatchT>
__global__ __launch_bounds__(Threads)
void OrderedTopKMultiSortParallel(const __grid_constant__ BatchT batch) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax || n > kMaxKeys16) {
        if (blockIdx.x == 0) OrderedTopKRow(row);
        return;
    }
    const auto *meta = row.workspace->partials + kMeta16Base;
    const int boundary = meta[kMeta16Boundary];
    if (boundary > kTopK) {
        if (blockIdx.x == 0) OrderedTopKFallback(row);
        return;
    }
    const int t = threadIdx.x;
    const int top = min(n, kTopK);
    const int cutoff = meta[kMeta16Cutoff];
    const int higher = meta[kMeta16Higher];
    const unsigned maximum = static_cast<unsigned>(meta[kMeta16Maximum]);
    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;

    extern __shared__ __align__(16) unsigned char shared_storage[];
    auto &sort = *reinterpret_cast<SortStorage *>(shared_storage);
    const auto &gCand = row.workspace->candidates;
    auto writeDirect = [&](int start, int count, int keep, int bits, int *output) {
        if (count <= Threads) WriteRun<1>(gCand, start, count, keep, bits, sort, output);
        else if (count <= 2 * Threads) WriteRun<2>(gCand, start, count, keep, bits, sort, output);
        else if (count <= 4 * Threads) WriteRun<4>(gCand, start, count, keep, bits, sort, output);
        else WriteRun<8>(gCand, start, count, keep, bits, sort, output);
    };
    if (blockIdx.x == 0) {
        if (higher > 0)
            writeDirect(0, higher, higher, max(1, 32 - __clz(maximum - (last + 1))), row.indices);
        for (int i = top + t; i < kTopK; i += Threads) row.indices[i] = -1;
    } else {
        const int keep = top - higher;
        if (keep > 0 && boundary > 0)
            writeDirect(kTopK, boundary, keep, max(1, 32 - __clz(min(last, maximum) - low)), row.indices + higher);
    }
}
} // namespace naive_indexer_ordered_topk
