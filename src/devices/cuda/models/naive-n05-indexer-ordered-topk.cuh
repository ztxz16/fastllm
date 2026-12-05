#pragma once
#include <cooperative_groups.h>
#include <type_traits>
#include "naive-n05-indexer-topk-common.cuh"
namespace naive_indexer_ordered_topk {
using namespace naive_indexer_batch;
using naive_topk::kTopK;

constexpr int kMaxBalancedBlocks = 512;
constexpr int kMaxStripesPerRow = 8;
constexpr unsigned kPosZeroKey = 0x80000000u;

union SortStorage {
    RadixSort<1>::TempStorage one;
    RadixSort<2>::TempStorage two;
    RadixSort<4>::TempStorage four;
    RadixSort<8>::TempStorage eight;
    unsigned hist[Buckets];
};
using Candidates = naive_topk::Candidates;
static_assert(sizeof(Candidates::keys) == 2 * kTopK * sizeof(unsigned), "Candidates capacity must match 2*kTopK");
static_assert(sizeof(SortStorage) >= Buckets * sizeof(unsigned), "Histogram must fit in SortStorage");
static_assert(kMaxStripesPerRow * Buckets <= naive_topk::kMaxBlocks * (naive_topk::kBuckets + 1),
              "Balanced TopK per-stripe private histograms must fit in workspace->partials");
static_assert(2 * kMaxStripesPerRow + 2 <= naive_topk::kMaxBlocks - 2,
              "Balanced TopK per-stripe metadata must fit in workspace->ties");
constexpr size_t SharedBytes = sizeof(Candidates) + sizeof(SortStorage);
static_assert(SharedBytes >= naive_indexer_sortpack::SortBytes<256, 5, true, false>());

__noinline__ __device__ void WriteRun8Cold(const Candidates &candidates, int start, int count, int keep,
                                           int bits, SortStorage &sort, int *output) {
    WriteRun<8>(candidates, start, count, keep, bits, sort, output);
}

__device__ __forceinline__ void WriteSortedRun(const Candidates &candidates, int start, int count, int keep,
                                               int bits, SortStorage &sort, int *output) {
    if (count <= Threads) WriteRun<1>(candidates, start, count, keep, bits, sort, output);
    else if (count <= 2 * Threads) WriteRun<2>(candidates, start, count, keep, bits, sort, output);
    else if (count <= 4 * Threads) WriteRun<4>(candidates, start, count, keep, bits, sort, output);
    else WriteRun8Cold(candidates, start, count, keep, bits, sort, output);
}

__device__ __forceinline__ unsigned WarpSumU32(unsigned v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

// One CTA owns one complete logical score row.
// Exact-zero fast path handles Layer-0 ReLU zero floods in 1 pass; any other
// oversized bucket is refined in-place via 11-bit sub-histograms (zero fallback).
template <bool SortHigher = false>
__device__ void OrderedTopKRow(const Row &row) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n = row.Count(), top = min(n, kTopK);
    if constexpr (!SortHigher) {
        if (n <= kTopK) {
            for (int i = t; i < kTopK; i += Threads) row.indices[i] = i < n ? i : -1;
            return;
        }
    } else if (n <= 0) {
        for (int i = t; i < kTopK; i += Threads) row.indices[i] = -1;
        return;
    }
    constexpr int BoundBase = SortHigher ? kTopK : 0;
    constexpr int HistItems = Buckets / Threads;
    extern __shared__ __align__(16) unsigned char shared_storage[];
    auto &candidates = *reinterpret_cast<Candidates *>(shared_storage);
    auto &sort = *reinterpret_cast<SortStorage *>(shared_storage + sizeof(Candidates));
    unsigned *hist = sort.hist;
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned warpMax[Threads / 32], warpZeros[Threads / 32];
    __shared__ unsigned maximum;
    __shared__ int sTotalZeros, sCutoff, sHigher, sBoundary;
    for (int i = t; i < Buckets; i += Threads) hist[i] = 0;
    __syncthreads();

    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    unsigned localMax = 0, localZeros = 0;
    for (int base = 0; base < n; base += Threads * 4) {
        const int first = base + t * 4;
        const uint4 v = LoadFour(row.scores, first, n, aligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (first + j < n) {
                const bool isZero = keys[j] == kPosZeroKey;
                if (!isZero) atomicAdd(hist + Bucket(keys[j]), 1);
                localMax = max(localMax, keys[j]);
                localZeros += unsigned(isZero);
            }
        }
    }
    localMax = naive_topk::WarpMax(localMax);
    localZeros = WarpSumU32(localZeros);
    if (!lane) {
        warpMax[warp] = localMax;
        warpZeros[warp] = localZeros;
    }
    __syncthreads();
    if (!t) {
        unsigned mx = 0, zs = 0;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) {
            mx = max(mx, warpMax[w]);
            zs += warpZeros[w];
        }
        maximum = mx;
        sTotalZeros = int(zs);
        hist[HalfBuckets] += zs;
    }
    __syncthreads();

    unsigned counts[HistItems], before[HistItems];
#pragma unroll
    for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
    Scan(scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < HistItems; ++j) if (before[j] < unsigned(top) && before[j] + counts[j] >= unsigned(top)) {
        sCutoff = Buckets - 1 - (t * HistItems + j);
        sHigher = int(before[j]);
        sBoundary = int(counts[j]);
    }
    __syncthreads();

    const int totalZeros = sTotalZeros;
    int cutoff = sCutoff, higher = sHigher, boundary = sBoundary;
    unsigned low = LowerBound(cutoff);
    unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    if (last > maximum) last = maximum;

    if (boundary > kTopK && cutoff == HalfBuckets) {
        const int posInBucket = boundary - totalZeros;
        if (higher + posInBucket < top) {
            higher += posInBucket;
            boundary = totalZeros;
            low = kPosZeroKey;
            last = kPosZeroKey;
        } else {
            low = kPosZeroKey + 1u;
            boundary = posInBucket;
        }
    }

    while (boundary > kTopK && last > low) {
        const unsigned span = last - low;
        const int spanBits = 32 - __clz(span);
        const int shift = spanBits > 11 ? spanBits - 11 : 0;
        const int need = top - higher;
        for (int i = t; i < Buckets; i += Threads) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < n; base += Threads * 4) {
            const int first = base + t * 4;
            const uint4 v = LoadFour(row.scores, first, n, aligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (first + j < n && keys[j] >= low && keys[j] <= last)
                    atomicAdd(hist + int((keys[j] - low) >> shift), 1);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
        Scan(scan).ExclusiveSum(counts, before);
#pragma unroll
        for (int j = 0; j < HistItems; ++j) if (before[j] < unsigned(need) && before[j] + counts[j] >= unsigned(need)) {
            sCutoff = Buckets - 1 - (t * HistItems + j);
            sHigher = higher + int(before[j]);
            sBoundary = int(counts[j]);
        }
        __syncthreads();
        cutoff = sCutoff;
        higher = sHigher;
        boundary = sBoundary;
        const unsigned subLow = low + (unsigned(cutoff) << shift);
        const unsigned mask = (1u << shift) - 1u;
        const unsigned subLast = (last - subLow) <= mask ? last : subLow + mask;
        low = subLow;
        last = subLast;
    }

    const bool exactTie = (low == last);
    const int keep = top - higher;
    unsigned offset = 0;
    int tiesTaken = 0;
    for (int tile = 0; tile < n; tile += Threads * 4) {
        const int first = tile + t * 4;
        const uint4 v = LoadFour(row.scores, first, n, aligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
        bool above[4], bound[4];
        unsigned count = 0;
        const bool takeTies = !(exactTie && tiesTaken >= keep);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool valid = first + j < n;
            above[j] = valid && keys[j] > last;
            bound[j] = valid && takeTies && keys[j] >= low && keys[j] <= last;
            count += above[j] ? (1u << 16) : (bound[j] ? 1u : 0u);
        }
        if (!__syncthreads_or(count)) continue;
        unsigned cursor, total;
        Scan(scan).ExclusiveSum(count, cursor, total);
        __syncthreads();
        unsigned hiPos = (offset >> 16) + (cursor >> 16);
        unsigned loPos = (exactTie ? unsigned(tiesTaken) : (offset & 0xffffu)) + (cursor & 0xffffu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (above[j]) {
                if constexpr (SortHigher) {
                    candidates.keys[hiPos] = keys[j] - (last + 1);
                    candidates.positions[hiPos] = first + j;
                } else {
                    row.indices[hiPos] = first + j;
                }
                ++hiPos;
            } else if (bound[j]) {
                if (exactTie) {
                    if (loPos < unsigned(keep)) row.indices[higher + loPos] = first + j;
                } else {
                    candidates.keys[BoundBase + loPos] = keys[j] - low;
                    candidates.positions[BoundBase + loPos] = first + j;
                }
                ++loPos;
            }
        }
        offset += (total & 0xffff0000u) + (exactTie ? 0u : (total & 0xffffu));
        if (exactTie) tiesTaken += int(total & 0xffffu);
    }
    __syncthreads();
    if constexpr (SortHigher) {
        if (higher) {
            WriteSortedRun(candidates, 0, higher, higher, max(1, 32 - __clz(maximum - (last + 1))), sort, row.indices);
            __syncthreads();
        }
    }
    if (!exactTie && keep > 0) {
        const int bits = max(1, 32 - __clz(min(last, maximum) - low));
        WriteSortedRun(candidates, BoundBase, boundary, keep, bits, sort, row.indices + higher);
    }
    for (int i = top + t; i < kTopK; i += Threads) row.indices[i] = -1;
}

template <bool SortHigher = false>
__global__ __launch_bounds__(Threads) void OrderedTopK(const __grid_constant__ LocalTopKBatch batch) {
    OrderedTopKRow<SortHigher>(TopKRow(batch, blockIdx.x));
}

// Cooperative lock-free <=8-way striped TopK for low-batch long-context shapes
// (count < 64 && localCapacity > 16384), saturating all GPU SMs with zero dynamic SMEM.
template <bool SortHigher = false>
__global__ __launch_bounds__(Threads, 3) void BalancedOrderedTopK(
    const __grid_constant__ LocalTopKBatch batch, int count) {
    constexpr int HistItems = Buckets / Threads;
    constexpr int BoundBase = SortHigher ? kTopK : 0;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int cta = int(blockIdx.x), gridN = int(gridDim.x);

    using Scan = cub::BlockScan<unsigned, Threads>;
    using IntScan = cub::BlockScan<int, Threads>;
    __shared__ SortStorage sort;
    __shared__ union {
        typename Scan::TempStorage u;
        typename IntScan::TempStorage i;
    } scanMem;
    __shared__ unsigned warpMax[Threads / 32], warpZeros[Threads / 32];
    __shared__ int sTotalTiles, sActiveRows, sMaxLen, sMyRow, sMyStripe, sMyStripes;
    __shared__ unsigned sCtaMax, sHiBase, sLoBase;
    __shared__ int sCtaZeros, sCutoff, sHigher, sBoundary;

    int tiles[2] = {0, 0}, active[2] = {0, 0};
    unsigned localMaxLen = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int r = t * 2 + k;
        if (r < count) {
            const int rn = TopKRow(batch, r).Count();
            localMaxLen = max(localMaxLen, unsigned(max(rn, 0)));
            const bool act = SortHigher ? (rn > 0) : (rn > kTopK);
            active[k] = act ? 1 : 0;
            tiles[k] = act ? max(1, (rn + 1023) >> 10) : 0;
        }
    }
    localMaxLen = naive_topk::WarpMax(localMaxLen);
    if (!lane) warpMax[warp] = localMaxLen;
    int tileBefore[2], actDummy[2], totalTiles = 0, activeRows = 0;
    IntScan(scanMem.i).ExclusiveSum(tiles, tileBefore, totalTiles);
    __syncthreads();
    IntScan(scanMem.i).ExclusiveSum(active, actDummy, activeRows);
    if (!t) {
        unsigned mxLen = 0;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) mxLen = max(mxLen, warpMax[w]);
        sMaxLen = int(mxLen);
        sTotalTiles = totalTiles;
        sActiveRows = activeRows;
        sMyRow = -1;
        sMyStripe = 0;
        sMyStripes = 1;
    }
    __syncthreads();

    if (sActiveRows <= 0) {
        for (int r = cta; r < count; r += gridN) {
            const Row row = TopKRow(batch, r);
            const int rn = row.Count();
            for (int i = t; i < kTopK; i += Threads) row.indices[i] = i < rn ? i : -1;
        }
        return;
    }

    // Short live contexts (<= 16K) inside a 200K graph run 1 CTA/row with zero
    // grid.sync() and zero L2 partials overhead; long contexts (> 16K) use
    // cooperative proportional striping to eliminate cross-GPU straggler skew.
    const bool coopMode = (sMaxLen > 16384);
    const int extra = coopMode ? max(0, gridN - sActiveRows) : 0;
    int rowStripes[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (active[k]) {
            if (!coopMode) {
                rowStripes[k] = 1;
            } else {
                const int s = 1 + int((int64_t(tiles[k]) * extra) / sTotalTiles);
                rowStripes[k] = min(kMaxStripesPerRow, s);
            }
        }
    }
    int ctaStart[2], usedCtas = 0;
    IntScan(scanMem.i).ExclusiveSum(rowStripes, ctaStart, usedCtas);
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int r = t * 2 + k;
        if (r < count && rowStripes[k] > 0) {
            if (cta >= ctaStart[k] && cta < ctaStart[k] + rowStripes[k]) {
                sMyRow = r;
                sMyStripe = cta - ctaStart[k];
                sMyStripes = rowStripes[k];
            }
        }
    }
    __syncthreads();

    auto grid = cooperative_groups::this_grid();
    volatile int *refineFlags = reinterpret_cast<volatile int *>(&batch.rows[0].workspace->ties[naive_topk::kMaxBlocks - 2]);

    for (int r = cta; r < count; r += gridN) {
        const Row row = TopKRow(batch, r);
        const int rn = row.Count();
        const bool act = SortHigher ? (rn > 0) : (rn > kTopK);
        if (!act) {
            for (int i = t; i < kTopK; i += Threads) row.indices[i] = i < rn ? i : -1;
        }
    }
    if (!coopMode && sMyRow < 0) return;
    if (coopMode && cta == 0 && t == 0) {
        refineFlags[0] = 0;
        refineFlags[1] = 0;
    }

    const int myRow = sMyRow;
    const int myStripe = sMyStripe;
    const int myStripes = sMyStripes;
    unsigned *smemHist = sort.hist;
    int n = 0, top = 0, sBegin = 0, sEnd = 0;
    bool aligned = false;
    Row row{};
    naive_topk::Workspace *ws = nullptr;

    if (myRow >= 0) {
        row = TopKRow(batch, myRow);
        n = row.Count();
        top = min(n, kTopK);
        ws = row.workspace;
        const int quads = (n + 3) >> 2;
        sBegin = int((int64_t(quads) * myStripe) / myStripes) << 2;
        sEnd = min(n, int((int64_t(quads) * (myStripe + 1)) / myStripes) << 2);
        aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;

        if (myStripes > 1 && myStripe == 0 && !t) {
            ws->state.selected = 0;
        }
        for (int i = t; i < Buckets; i += Threads) smemHist[i] = 0;
        __syncthreads();

        unsigned localMax = 0, localZeros = 0;
        for (int base = sBegin; base < sEnd; base += Threads * 4) {
            const int first = base + t * 4;
            const uint4 v = LoadFour(row.scores, first, sEnd, aligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (first + j < sEnd) {
                    atomicAdd(smemHist + Bucket(keys[j]), 1);
                    localMax = max(localMax, keys[j]);
                    localZeros += unsigned(keys[j] == kPosZeroKey);
                }
            }
        }
        localMax = naive_topk::WarpMax(localMax);
        localZeros = WarpSumU32(localZeros);
        if (!lane) {
            warpMax[warp] = localMax;
            warpZeros[warp] = localZeros;
        }
        __syncthreads();
        if (!t) {
            unsigned mx = 0, zs = 0;
#pragma unroll
            for (int w = 0; w < Threads / 32; ++w) {
                mx = max(mx, warpMax[w]);
                zs += warpZeros[w];
            }
            sCtaMax = mx;
            sCtaZeros = int(zs);
            if (myStripes > 1) {
                ws->ties[myStripe] = int(zs);
                ws->ties[kMaxStripesPerRow + myStripe] = int(mx);
            }
        }
        if (myStripes > 1) {
            uint4 *dst4 = reinterpret_cast<uint4 *>(ws->partials + myStripe * Buckets);
            const uint4 *src4 = reinterpret_cast<const uint4 *>(smemHist);
            for (int i = t; i < Buckets / 4; i += Threads) dst4[i] = src4[i];
        }
    }

    if (coopMode) grid.sync(); else __syncthreads();

    unsigned maximum = 0, low = 0, last = 0;
    int higher = 0, boundary = 0;
    bool exactZeroPath = false, excludeZeroFromBucket = false, myRefine = false;

    if (myRow >= 0) {
        if (myStripes > 1) {
            const unsigned *p = reinterpret_cast<const unsigned *>(ws->partials);
            for (int i = t; i < Buckets; i += Threads) {
                unsigned sum = p[i];
                for (int s = 1; s < myStripes; ++s) sum += p[s * Buckets + i];
                smemHist[i] = sum;
            }
            __syncthreads();
            unsigned mx = 0;
            for (int s = 0; s < myStripes; ++s)
                mx = max(mx, static_cast<unsigned>(ws->ties[kMaxStripesPerRow + s]));
            maximum = mx;
        } else {
            maximum = sCtaMax;
        }
        unsigned counts[HistItems], before[HistItems];
#pragma unroll
        for (int j = 0; j < HistItems; ++j) counts[j] = smemHist[Buckets - 1 - (t * HistItems + j)];
        Scan(scanMem.u).ExclusiveSum(counts, before);
#pragma unroll
        for (int j = 0; j < HistItems; ++j) if (before[j] < unsigned(top) && before[j] + counts[j] >= unsigned(top)) {
            sCutoff = Buckets - 1 - (t * HistItems + j);
            sHigher = int(before[j]);
            sBoundary = int(counts[j]);
        }
        __syncthreads();

        int totalZeros = sCtaZeros;
        if (myStripes > 1) {
            totalZeros = 0;
            for (int s = 0; s < myStripes; ++s) totalZeros += ws->ties[s];
        }
        higher = sHigher;
        boundary = sBoundary;
        low = LowerBound(sCutoff);
        last = sCutoff == Buckets - 1 ? ~0u : LowerBound(sCutoff + 1) - 1;
        if (last > maximum) last = maximum;

        if (boundary > kTopK && sCutoff == HalfBuckets) {
            const int posInBucket = boundary - totalZeros;
            if (higher + posInBucket < top) {
                higher += posInBucket;
                boundary = totalZeros;
                low = kPosZeroKey;
                last = kPosZeroKey;
                exactZeroPath = true;
            } else {
                excludeZeroFromBucket = true;
                low = kPosZeroKey + 1u;
                boundary = posInBucket;
            }
        }
        myRefine = (boundary > kTopK && last > low);
        if (coopMode && myRefine && myStripe == 0 && !t)
            atomicOr(const_cast<int *>(&refineFlags[0]), 1);
    }

    if (coopMode) grid.sync(); else __syncthreads();

    int iter = 0;
    while (coopMode ? (refineFlags[iter & 1] != 0) : myRefine) {
        if (coopMode && cta == 0 && t == 0) refineFlags[(iter + 1) & 1] = 0;
        if (myRow >= 0 && myRefine) {
            const unsigned span = last - low;
            const int spanBits = 32 - __clz(span);
            const int shift = spanBits > 11 ? spanBits - 11 : 0;
            for (int i = t; i < Buckets; i += Threads) smemHist[i] = 0;
            __syncthreads();
            for (int base = sBegin; base < sEnd; base += Threads * 4) {
                const int first = base + t * 4;
                const uint4 v = LoadFour(row.scores, first, sEnd, aligned);
                const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (first + j < sEnd && keys[j] >= low && keys[j] <= last)
                        atomicAdd(smemHist + int((keys[j] - low) >> shift), 1);
            }
            __syncthreads();
            if (myStripes > 1) {
                uint4 *dst4 = reinterpret_cast<uint4 *>(ws->partials + myStripe * Buckets);
                const uint4 *src4 = reinterpret_cast<const uint4 *>(smemHist);
                for (int i = t; i < Buckets / 4; i += Threads) dst4[i] = src4[i];
            }
        }
        if (coopMode) grid.sync(); else __syncthreads();

        if (myRow >= 0 && myRefine) {
            const unsigned span = last - low;
            const int spanBits = 32 - __clz(span);
            const int shift = spanBits > 11 ? spanBits - 11 : 0;
            excludeZeroFromBucket = false;
            const int need = top - higher;
            if (myStripes > 1) {
                const unsigned *p = reinterpret_cast<const unsigned *>(ws->partials);
                for (int i = t; i < Buckets; i += Threads) {
                    unsigned sum = p[i];
                    for (int s = 1; s < myStripes; ++s) sum += p[s * Buckets + i];
                    smemHist[i] = sum;
                }
                __syncthreads();
            }
            unsigned counts[HistItems], before[HistItems];
#pragma unroll
            for (int j = 0; j < HistItems; ++j) counts[j] = smemHist[Buckets - 1 - (t * HistItems + j)];
            Scan(scanMem.u).ExclusiveSum(counts, before);
#pragma unroll
            for (int j = 0; j < HistItems; ++j) if (before[j] < unsigned(need) && before[j] + counts[j] >= unsigned(need)) {
                sCutoff = Buckets - 1 - (t * HistItems + j);
                sHigher = higher + int(before[j]);
                sBoundary = int(counts[j]);
            }
            __syncthreads();
            higher = sHigher;
            boundary = sBoundary;
            const unsigned subLow = low + (unsigned(sCutoff) << shift);
            const unsigned mask = (1u << shift) - 1u;
            const unsigned subLast = (last - subLow) <= mask ? last : subLow + mask;
            low = subLow;
            last = subLast;
            myRefine = (boundary > kTopK && last > low);
            if (coopMode && myRefine && myStripe == 0 && !t)
                atomicOr(const_cast<int *>(&refineFlags[(iter + 1) & 1]), 1);
        }
        if (coopMode) grid.sync(); else __syncthreads();
        ++iter;
    }

    const bool exactTie = (low == last);
    const int keep = top - higher;
    if (myRow >= 0) {
        // Contiguous stripes publish their cutoff candidates in token order so
        // equal scores at the boundary select the same tokens as the stable reference.
        unsigned boundaryOffset = 0;
        for (int stripe = 0; stripe < myStripe; ++stripe) {
            if (exactZeroPath) boundaryOffset += ws->ties[stripe];
            else {
                boundaryOffset += ws->partials[stripe * Buckets + sCutoff];
                if (excludeZeroFromBucket) boundaryOffset -= ws->ties[stripe];
            }
        }
        unsigned higherOffset = 0;
        for (int tile = sBegin; tile < sEnd; tile += Threads * 4) {
            const int first = tile + t * 4;
            const uint4 v = LoadFour(row.scores, first, sEnd, aligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
            bool above[4], bound[4];
            unsigned cnt = 0;
            const bool takeTies = !exactTie || boundaryOffset < unsigned(keep);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool valid = first + j < sEnd;
                above[j] = valid && keys[j] > last;
                bound[j] = valid && takeTies && keys[j] >= low && keys[j] <= last;
                cnt += above[j] ? (1u << 16) : (bound[j] ? 1u : 0u);
            }
            if (!__syncthreads_or(cnt)) continue;
            unsigned cursor, total;
            Scan(scanMem.u).ExclusiveSum(cnt, cursor, total);
            const unsigned tileAbove = total >> 16;
            const unsigned tileBound = total & 0xffffu;
            if (!t) {
                sHiBase = higherOffset;
                if (myStripes > 1 && tileAbove)
                    sHiBase = atomicAdd(reinterpret_cast<unsigned *>(&ws->state.selected), tileAbove);
                sLoBase = (exactTie ? unsigned(higher) : 0u) + boundaryOffset;
            }
            __syncthreads();
            unsigned hiPos = sHiBase + (cursor >> 16);
            unsigned loPos = sLoBase + (cursor & 0xffffu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (above[j]) {
                    if constexpr (SortHigher) {
                        ws->candidates.keys[hiPos] = keys[j] - (last + 1);
                        ws->candidates.positions[hiPos] = first + j;
                    } else {
                        row.indices[hiPos] = first + j;
                    }
                    ++hiPos;
                } else if (bound[j]) {
                    if (exactTie) {
                        if (loPos < unsigned(top)) row.indices[loPos] = first + j;
                    } else {
                        ws->candidates.keys[BoundBase + loPos] = keys[j] - low;
                        ws->candidates.positions[BoundBase + loPos] = first + j;
                    }
                    ++loPos;
                }
            }
            higherOffset += tileAbove;
            boundaryOffset += tileBound;
        }
    }

    if (coopMode) grid.sync(); else __syncthreads();

    if (myRow >= 0 && myStripe == 0) {
        if constexpr (SortHigher) {
            if (higher) {
                WriteSortedRun(ws->candidates, 0, higher, higher,
                               max(1, 32 - __clz(maximum - (last + 1))), sort, row.indices);
                __syncthreads();
            }
        }
        if (!exactTie && keep > 0) {
            const int bits = max(1, 32 - __clz(min(last, maximum) - low));
            WriteSortedRun(ws->candidates, BoundBase, boundary, keep, bits, sort, row.indices + higher);
        }
        for (int i = top + t; i < kTopK; i += Threads) row.indices[i] = -1;
    }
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

__global__ void OrderedTopKCompact(const __grid_constant__ CompactTopKBatch<kCompactTopKLimit> batch) {
    OrderedTopKRow<true>(TopKRow(batch, blockIdx.x));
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
constexpr int kMetaCandidateCount = kMetaMaximum + 1;
constexpr int kMetaWords = kMetaCandidateCount + 1;
// Once the cutoff is known, candidates + split histograms form a contiguous
// 24576-word refine buffer (12288 score/position pairs) without growing Workspace.
constexpr int kRefineBaseWords = int(sizeof(naive_topk::Candidates) / sizeof(int));
constexpr int kRefineCapacity = (kRefineBaseWords + kMetaBase) / 2;
static_assert(offsetof(naive_topk::Workspace, partials) == sizeof(naive_topk::Candidates),
              "Multi-CTA refine buffer requires contiguous Workspace::candidates and Workspace::partials");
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

template <class BatchT, bool SortHigher = true>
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
    __shared__ __align__(16) unsigned hist[Buckets];
    __shared__ int sCutoff, sBoundary, sMaxBucket;
    __shared__ unsigned sMaximum;
    __shared__ int sAbove[kMaxSplits], sBound[kMaxSplits];

    const auto *partials = reinterpret_cast<const unsigned *>(row.workspace->partials);
    if ((reinterpret_cast<uintptr_t>(partials) & 15) == 0) {
        const auto *partials4 = reinterpret_cast<const uint4 *>(partials);
        auto *hist4 = reinterpret_cast<uint4 *>(hist);
        for (int i = t; i < Buckets / 4; i += Threads) {
            uint4 sum = make_uint4(0u, 0u, 0u, 0u);
            for (int s = 0; s < activeSplits; ++s) {
                const uint4 v = partials4[s * (kHistStride / 4) + i];
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            hist4[i] = sum;
        }
    } else {
        for (int i = t; i < Buckets; i += Threads) {
            unsigned sum = 0;
            for (int s = 0; s < activeSplits; ++s) sum += partials[s * kHistStride + i];
            hist[i] = sum;
        }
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
            if constexpr (!SortHigher) meta[kMetaCandidateCount] = int(before[j] + counts[j]);
        }
    }
    if (!t) {
        unsigned maximum = 0;
        for (int s = 0; s < activeSplits; ++s)
            maximum = max(maximum, static_cast<unsigned>(meta[kMetaSplitMax + s]));
        meta[kMetaMaximum] = static_cast<int>(maximum);
        sMaximum = maximum;
        sMaxBucket = Bucket(maximum);
    }
    __syncthreads();

    const int cut = sCutoff;
    const unsigned low = LowerBound(cut);
    const unsigned rawLast = cut == Buckets - 1 ? ~0u : LowerBound(cut + 1) - 1;
    const unsigned last = min(rawLast, sMaximum);
    const bool exactTie = (!SortHigher) && sBoundary > kTopK && (low == last);

    // Compute exact per-split above/boundary prefix offsets in parallel (1 warp per split).
    // Bound the above scan by Bucket(maximum): all higher buckets are guaranteed empty.
    if (sBoundary <= kTopK || (!SortHigher && (meta[kMetaCandidateCount] <= kRefineCapacity || exactTie))) {
        const int w = t >> 5, lane = t & 31;
        const int maxBucket = sMaxBucket;
        if (w < activeSplits) {
            const unsigned *p = partials + w * kHistStride;
            unsigned localAbove = 0;
            for (int b = cut + 1 + lane; b <= maxBucket; b += 32) localAbove += p[b];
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

template <class BatchT, bool SortHigher = true>
__global__ __launch_bounds__(Threads, SortHigher ? 6 : 1)
void OrderedTopKMultiCompact(const __grid_constant__ BatchT batch, int maxSplits) {
    const Row row = TopKRow(batch, blockIdx.y);
    const int n = row.Count();
    if (n <= kSingleCtaMax) return;
    const int activeSplits = ActiveSplits(n, maxSplits);
    const int split = blockIdx.x;
    if (split >= activeSplits) return;
    const auto *meta = row.workspace->partials + kMetaBase;
    const int boundary = meta[kMetaBoundary];
    const int cutoff = meta[kMetaCutoff];
    const unsigned low = LowerBound(cutoff);
    const unsigned rawLast = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    const unsigned maximum = static_cast<unsigned>(meta[kMetaMaximum]);
    const unsigned last = min(rawLast, maximum);
    const bool exactTie = (!SortHigher) && boundary > kTopK && (low == last);
    if (boundary > kTopK && (SortHigher || (!exactTie && meta[kMetaCandidateCount] > kRefineCapacity))) return;
    const int myAbove = meta[kMetaAboveCount + split];
    const int myBound = meta[kMetaBoundCount + split];
    if ((myAbove | myBound) == 0) return;

    const int higher = meta[kMetaHigher];
    const int keep = min(n, kTopK) - higher;
    const int aBase = meta[kMetaAboveBase + split];
    const int bBase = meta[kMetaBoundBase + split];
    if (exactTie && myAbove == 0 && bBase >= keep) return;
    const int boundTarget = exactTie ? max(0, min(myBound, keep - bBase)) : myBound;

    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    __shared__ unsigned sWarpTot[Threads / 32];

    int begin, end;
    SplitRange(n, activeSplits, split, begin, end);
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    auto &gCand = row.workspace->candidates;
    auto *refineKeys = reinterpret_cast<unsigned *>(row.workspace);
    auto *refinePos = reinterpret_cast<int *>(row.workspace) + kRefineCapacity;

    int aboveOff = 0, boundOff = 0;
    auto writeCandidate = [&](unsigned localCur, bool above, unsigned key, int position) {
        const int aboveIndex = aBase + aboveOff + int(localCur >> 16);
        const int boundIndex = bBase + boundOff + int(localCur & 0xffffu);
        if constexpr (!SortHigher) {
            if (exactTie) {
                if (above) row.indices[aboveIndex] = position;
                else if (boundIndex < keep) row.indices[higher + boundIndex] = position;
                return;
            }
            if (boundary > kTopK) {
                // Gather in original token order. Refining this smaller row must preserve every tie.
                const int i = aboveIndex + boundIndex;
                refineKeys[i] = key;
                refinePos[i] = position;
                return;
            }
            if (above) {
                row.indices[aboveIndex] = position;
                return;
            }
        }
        const int i = above ? aboveIndex : kTopK + boundIndex;
        gCand.keys[i] = key - (above ? rawLast + 1 : low);
        gCand.positions[i] = position;
    };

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
                if ((full || p0 + j < end) && k0[j] >= low) c0 += (k0[j] > rawLast) ? (1u << 16) : 1u;
                if ((full || p1 + j < end) && k1[j] >= low) c1 += (k1[j] > rawLast) ? (1u << 16) : 1u;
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
        unsigned warpBase = 0;
        unsigned tileTotal = 0;
#pragma unroll
        for (int k = 0; k < Threads / 32; ++k) {
            const unsigned wt = sWarpTot[k];
            if (k < w) warpBase += wt;
            tileTotal += wt;
        }
        if (c0) {
            unsigned cur0 = warpBase + (s0 - c0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p0 + j < end) && k0[j] >= low) {
                    const bool ab = k0[j] > rawLast;
                    writeCandidate(cur0, ab, k0[j], p0 + j);
                    cur0 += ab ? (1u << 16) : 1u;
                }
            }
        }
        if (c1) {
            unsigned cur1 = warpBase + tot0 + (s1 - c1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((full || p1 + j < end) && k1[j] >= low) {
                    const bool ab = k1[j] > rawLast;
                    writeCandidate(cur1, ab, k1[j], p1 + j);
                    cur1 += ab ? (1u << 16) : 1u;
                }
            }
        }
        aboveOff += int(tileTotal >> 16);
        boundOff += int(tileTotal & 0xffffu);
    };
    for (int tile = begin; tile < alignedEnd; tile += tileSize) {
        compactTile(tile, std::true_type{});
        if (aboveOff == myAbove && boundOff >= boundTarget) return;
    }
    for (int tile = alignedEnd; tile < end; tile += tileSize) {
        compactTile(tile, std::false_type{});
        if (aboveOff == myAbove && boundOff >= boundTarget) return;
    }
}

template <class BatchT, bool SortHigher = true>
__global__ __launch_bounds__(Threads)
void OrderedTopKMultiSort(const __grid_constant__ BatchT batch) {
    const Row row = TopKRow(batch, blockIdx.x);
    const int n = row.Count();
    const auto *meta = row.workspace->partials + kMetaBase;
    if (n <= kSingleCtaMax || meta[kMetaBoundary] > kTopK) {
        if constexpr (!SortHigher) {
            if (n > kSingleCtaMax) {
                const int cut = meta[kMetaCutoff];
                const unsigned low = LowerBound(cut);
                const unsigned rawLast = cut == Buckets - 1 ? ~0u : LowerBound(cut + 1) - 1;
                const unsigned last = min(rawLast, static_cast<unsigned>(meta[kMetaMaximum]));
                if (low == last) {
                    const int top = min(n, kTopK);
                    for (int i = top + threadIdx.x; i < kTopK; i += Threads) row.indices[i] = -1;
                    return;
                }
                if (meta[kMetaCandidateCount] <= kRefineCapacity) {
                    Row compact = row;
                    compact.live = meta + kMetaCandidateCount;
                    compact.scores = reinterpret_cast<unsigned *>(row.workspace);
                    OrderedTopKRow<false>(compact);
                    __syncthreads();
                    const int *positions = reinterpret_cast<const int *>(row.workspace) + kRefineCapacity;
                    for (int i = threadIdx.x; i < kTopK; i += Threads) row.indices[i] = positions[row.indices[i]];
                    return;
                }
            }
        }
        OrderedTopKRow<SortHigher>(row);
        return;
    }
    const int t = threadIdx.x;
    const int top = min(n, kTopK);
    const int boundary = meta[kMetaBoundary];
    const int cutoff = meta[kMetaCutoff];
    const int higher = meta[kMetaHigher];
    const unsigned maximum = static_cast<unsigned>(meta[kMetaMaximum]);

    extern __shared__ __align__(16) unsigned char shared_storage[];
    auto &candidates = *reinterpret_cast<Candidates *>(shared_storage);
    auto &sort = *reinterpret_cast<SortStorage *>(shared_storage + sizeof(Candidates));

    // ws->candidates is already compacted in exact ascending position order across all splits.
    const auto &gCand = row.workspace->candidates;
    if constexpr (SortHigher) {
        for (int i = t; i < higher; i += Threads) {
            candidates.keys[i] = gCand.keys[i];
            candidates.positions[i] = gCand.positions[i];
        }
    }
    for (int i = t; i < boundary; i += Threads) {
        candidates.keys[kTopK + i] = gCand.keys[kTopK + i];
        candidates.positions[kTopK + i] = gCand.positions[kTopK + i];
    }
    __syncthreads();

    const unsigned low = LowerBound(cutoff);
    const unsigned last = cutoff == Buckets - 1 ? ~0u : LowerBound(cutoff + 1) - 1;
    if constexpr (SortHigher) {
        if (higher) WriteSortedRun(candidates, 0, higher, higher, max(1, 32 - __clz(maximum - (last + 1))), sort, row.indices);
        __syncthreads();
    }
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
        if (blockIdx.x == 0) OrderedTopKRow<true>(row);
        return;
    }
    const auto *meta = row.workspace->partials + kMeta16Base;
    const int boundary = meta[kMeta16Boundary];
    if (boundary > kTopK) {
        if (blockIdx.x == 0) OrderedTopKRow<true>(row);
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

// Rank blocks by their maximum, then select individual keys from the winning
// blocks. Equal maxima retain block order so ties at the token cutoff stay stable.
template <int HThreads>
__device__ __forceinline__ unsigned HierFastPrefix(unsigned c, unsigned *sWarpTot, unsigned &tileTot) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    unsigned s = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, s, d);
        if (lane >= d) s += u;
    }
    if (lane == 31) sWarpTot[w] = s;
    __syncthreads();
    unsigned wBase = 0, tot = 0;
#pragma unroll
    for (int k = 0; k < HThreads / 32; ++k) {
        const unsigned wt = sWarpTot[k];
        if (k < w) wBase += wt;
        tot += wt;
    }
    tileTot = tot;
    return wBase + (s - c);
}

template <int HThreads, bool BoundOnly>
__noinline__ __device__ void HierRefineArrayCold(const unsigned *m, int M, int top, int limit,
        unsigned &outLow, unsigned &outLast, int &outHigher, int &outBoundary,
        unsigned *hist, typename cub::BlockScan<unsigned, HThreads>::TempStorage &scan,
        int &sCutoff, int &sHigher, int &sBoundary) {
    const int t = threadIdx.x;
    constexpr int HistItems = Buckets / HThreads;
    const bool aligned = (reinterpret_cast<uintptr_t>(m) & 15) == 0;
    while ((BoundOnly ? outBoundary : (outHigher + outBoundary)) > limit && outLast > outLow) {
        const unsigned span = outLast - outLow;
        const int spanBits = 32 - __clz(span);
        const int shift = spanBits > 11 ? spanBits - 11 : 0;
        for (int i = t; i < Buckets; i += HThreads) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < M; base += HThreads * 4) {
            const int first = base + t * 4;
            const uint4 v = LoadFour(m, first, M, aligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (first + j < M && keys[j] >= outLow && keys[j] <= outLast)
                    atomicAdd(hist + int((keys[j] - outLow) >> shift), 1u);
        }
        __syncthreads();
        const int need = top - outHigher;
        unsigned counts[HistItems], before[HistItems];
#pragma unroll
        for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
        cub::BlockScan<unsigned, HThreads>(scan).ExclusiveSum(counts, before);
#pragma unroll
        for (int j = 0; j < HistItems; ++j) {
            if (before[j] < unsigned(need) && before[j] + counts[j] >= unsigned(need)) {
                sCutoff = Buckets - 1 - (t * HistItems + j);
                sHigher = int(before[j]);
                sBoundary = int(counts[j]);
            }
        }
        __syncthreads();
        outHigher += sHigher;
        outBoundary = sBoundary;
        const unsigned newLow = outLow + (unsigned(sCutoff) << shift);
        const unsigned bucketSpan = (1u << shift) - 1u;
        const unsigned newLast = (newLow > ~bucketSpan) ? ~0u : min(outLast, newLow + bucketSpan);
        outLow = newLow;
        outLast = newLast;
    }
}

template <int BlockSize, int HThreads>
__noinline__ __device__ void HierRefineWinCold(const unsigned *scores, int n, bool sAligned,
        const int *sWinBlocks, int numWin, int top,
        unsigned &outLow, unsigned &outLast, int &outHigher, int &outBoundary,
        unsigned *hist, typename cub::BlockScan<unsigned, HThreads>::TempStorage &scan,
        int &sCutoff, int &sHigher, int &sBoundary) {
    const int t = threadIdx.x;
    constexpr int HistItems = Buckets / HThreads;
    constexpr int QuadsPerBlk = BlockSize / 4;
    constexpr int BlksPerIter = HThreads / QuadsPerBlk;
    const int blkInIter = t / QuadsPerBlk, quadInBlk = t & (QuadsPerBlk - 1);
    while (outBoundary > kTopK && outLast > outLow) {
        const unsigned span = outLast - outLow;
        const int spanBits = 32 - __clz(span);
        const int shift = spanBits > 11 ? spanBits - 11 : 0;
        for (int i = t; i < Buckets; i += HThreads) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < numWin; base += BlksPerIter) {
            const int wi = base + blkInIter;
            if (wi < numWin) {
                const int bId = sWinBlocks[wi];
                const int tokBase = bId * BlockSize + quadInBlk * 4;
                const uint4 v = (sAligned && tokBase + 3 < n)
                    ? *reinterpret_cast<const uint4 *>(scores + tokBase)
                    : LoadFour(scores, tokBase, n, sAligned);
                const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (tokBase + j < n && keys[j] >= outLow && keys[j] <= outLast)
                        atomicAdd(hist + int((keys[j] - outLow) >> shift), 1u);
            }
        }
        __syncthreads();
        const int need = top - outHigher;
        unsigned counts[HistItems], before[HistItems];
#pragma unroll
        for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
        cub::BlockScan<unsigned, HThreads>(scan).ExclusiveSum(counts, before);
#pragma unroll
        for (int j = 0; j < HistItems; ++j) {
            if (before[j] < unsigned(need) && before[j] + counts[j] >= unsigned(need)) {
                sCutoff = Buckets - 1 - (t * HistItems + j);
                sHigher = int(before[j]);
                sBoundary = int(counts[j]);
            }
        }
        __syncthreads();
        outHigher += sHigher;
        outBoundary = sBoundary;
        const unsigned newLow = outLow + (unsigned(sCutoff) << shift);
        const unsigned bucketSpan = (1u << shift) - 1u;
        const unsigned newLast = (newLow > ~bucketSpan) ? ~0u : min(outLast, newLow + bucketSpan);
        outLow = newLow;
        outLast = newLast;
    }
}

template <int HThreads>
__forceinline__ __device__ void WriteHierBoundary(const unsigned *bKeys, const int *bPos,
        int boundary, int keep, unsigned span, int *output,
        typename cub::BlockRadixSort<unsigned, HThreads, kTopK / HThreads, int>::TempStorage &radix) {
    const int t = threadIdx.x;
    constexpr int Items = kTopK / HThreads;
    unsigned keys[Items]; int pos[Items];
    const int bits = span ? (32 - __clz(span)) : 1;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int idx = t * Items + j;
        keys[j] = idx < boundary ? bKeys[idx] : 0u;
        pos[j] = idx < boundary ? bPos[idx] : -1;
    }
    cub::BlockRadixSort<unsigned, HThreads, Items, int>(radix).SortDescending(keys, pos, 0, bits);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int idx = t * Items + j;
        if (idx < keep) output[idx] = pos[j];
    }
}

template <int HThreads>
__noinline__ __device__ void HierDirectTopKRow(const Row &row, unsigned *hist, unsigned *bKeys, int *bPos,
        typename cub::BlockScan<unsigned, HThreads>::TempStorage &scan,
        typename cub::BlockRadixSort<unsigned, HThreads, kTopK / HThreads, int>::TempStorage &radix,
        unsigned *warpMax, unsigned *sWarpTot, unsigned &sMax, int &sCutoff, int &sHigher, int &sBoundary) {
    const int n = row.Count(), t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n <= kTopK) {
        for (int i = t; i < kTopK; i += HThreads) row.indices[i] = i < n ? i : -1;
        return;
    }
    for (int i = t; i < Buckets; i += HThreads) hist[i] = 0;
    __syncthreads();
    const bool aligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;
    unsigned localMax = 0;
    const int fullEnd = aligned ? (n & ~(HThreads * 4 - 1)) : 0;
    for (int base = 0; base < fullEnd; base += HThreads * 4) {
        const uint4 v = *reinterpret_cast<const uint4 *>(row.scores + base + t * 4);
        localMax = max(localMax, max(max(v.x, v.y), max(v.z, v.w)));
        HistAdd4(hist, Bucket(v.x), Bucket(v.y), Bucket(v.z), Bucket(v.w));
    }
    for (int base = fullEnd; base < n; base += HThreads * 4) {
        const int first = base + t * 4;
        const uint4 v = LoadFour(row.scores, first, n, aligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) if (first + j < n) {
            atomicAdd(hist + Bucket(keys[j]), 1u);
            localMax = max(localMax, keys[j]);
        }
    }
    localMax = naive_topk::WarpMax(localMax);
    if (!lane) warpMax[warp] = localMax;
    __syncthreads();
    if (!t) {
        unsigned mx = 0;
#pragma unroll
        for (int w = 0; w < HThreads / 32; ++w) mx = max(mx, warpMax[w]);
        sMax = mx;
    }
    constexpr int HistItems = Buckets / HThreads;
    unsigned counts[HistItems], before[HistItems];
#pragma unroll
    for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
    cub::BlockScan<unsigned, HThreads>(scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < HistItems; ++j) {
        if (before[j] < unsigned(kTopK) && before[j] + counts[j] >= unsigned(kTopK)) {
            sCutoff = Buckets - 1 - (t * HistItems + j);
            sHigher = int(before[j]);
            sBoundary = int(counts[j]);
        }
    }
    __syncthreads();
    unsigned low = LowerBound(sCutoff);
    unsigned last = sCutoff == Buckets - 1 ? ~0u : LowerBound(sCutoff + 1) - 1;
    if (last > sMax) last = sMax;
    int higher = sHigher, boundary = sBoundary;
    if (boundary > kTopK && last > low) {
        HierRefineArrayCold<HThreads, true>(row.scores, n, kTopK, kTopK, low, last, higher, boundary,
                                            hist, scan, sCutoff, sHigher, sBoundary);
    }
    const int keep = kTopK - higher;
    const bool exactTie = (low == last);
    int aOff = 0, bOff = 0;
    for (int base = 0; base < n; base += HThreads * 4) {
        const int first = base + t * 4;
        const uint4 v = (aligned && first + 3 < n)
            ? *reinterpret_cast<const uint4 *>(row.scores + first)
            : LoadFour(row.scores, first, n, aligned);
        const unsigned k[4] = {v.x, v.y, v.z, v.w};
        unsigned c = 0; bool tk[4], ab[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tk[j] = first + j < n && k[j] >= low;
            ab[j] = tk[j] && k[j] > last;
            c += ab[j] ? (1u << 16) : unsigned(tk[j]);
        }
        if (__syncthreads_or(c)) {
            unsigned tileTot = 0;
            unsigned cur = HierFastPrefix<HThreads>(c, sWarpTot, tileTot);
#pragma unroll
            for (int j = 0; j < 4; ++j) if (tk[j]) {
                const int ai = aOff + int(cur >> 16);
                const int bi = bOff + int(cur & 0xffffu);
                if (ab[j]) row.indices[ai] = first + j;
                else if (exactTie) { if (bi < keep) row.indices[higher + bi] = first + j; }
                else { bKeys[bi] = k[j] - low; bPos[bi] = first + j; }
                cur += ab[j] ? (1u << 16) : 1u;
            }
            aOff += int(tileTot >> 16);
            bOff += int(tileTot & 0xffffu);
            if (aOff == higher && bOff >= (exactTie ? keep : boundary)) break;
        }
    }
    __syncthreads();
    if (!exactTie && keep > 0) {
        WriteHierBoundary<HThreads>(bKeys, bPos, boundary, keep, last - low, row.indices + higher, radix);
    }
}

template <int HThreads, int MaxWinBlocks>
struct HierFastSmem {
    unsigned bKeys[kTopK];
    int bPos[kTopK];
    int winBlocks[MaxWinBlocks];
    union {
        unsigned hist[Buckets];
        typename cub::BlockRadixSort<unsigned, HThreads, kTopK / HThreads, int>::TempStorage radix;
    };
    typename cub::BlockScan<unsigned, HThreads>::TempStorage scan;
};

template <int BlockSize = 8, int HThreads = 256, int MaxWinBlocks = 3072>
constexpr size_t HierBlockSmemBytes() {
    return sizeof(HierFastSmem<HThreads, MaxWinBlocks>);
}

template <int BlockSize = 8, int HThreads = 256, int MaxWinBlocks = 3072, class BatchT = naive_indexer_batch::LocalTopKBatch>
__global__ __launch_bounds__(HThreads, HThreads <= 256 ? 4 : 2)
void HierBlockTopK(const __grid_constant__ BatchT batch, const unsigned *tileMaxBase, int tileStride) {
    const int r = blockIdx.x;
    const auto row = naive_indexer_batch::TopKRow(batch, r);
    const int n = row.Count();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    extern __shared__ __align__(16) unsigned char smemRaw[];
    auto &sm = *reinterpret_cast<HierFastSmem<HThreads, MaxWinBlocks> *>(smemRaw);
    __shared__ unsigned warpMax[HThreads / 32], sWarpTot[HThreads / 32];
    __shared__ unsigned sMax;
    __shared__ int sCutoff, sHigher, sBoundary;

    if (n <= kTopK * BlockSize) {
        HierDirectTopKRow<HThreads>(row, sm.hist, sm.bKeys, sm.bPos, sm.scan, sm.radix,
                                    warpMax, sWarpTot, sMax, sCutoff, sHigher, sBoundary);
        return;
    }
    const int M = (n + BlockSize - 1) / BlockSize;
    const unsigned *m = tileMaxBase + size_t(r) * tileStride;
    unsigned *hist = sm.hist;
    int *sWinBlocks = sm.winBlocks;
    constexpr int HistItems = Buckets / HThreads;

    // PHASE 1: Histogram over M block maxima -> ascending superset of <= MaxWinBlocks blocks (zero sorting).
    for (int i = t; i < Buckets; i += HThreads) hist[i] = 0;
    __syncthreads();
    const bool mAligned = (reinterpret_cast<uintptr_t>(m) & 15) == 0;
    unsigned localMax = 0;
    const int mFullEnd = mAligned ? (M & ~(HThreads * 8 - 1)) : 0;
    for (int base = 0; base < mFullEnd; base += HThreads * 8) {
        const uint4 v0 = *reinterpret_cast<const uint4 *>(m + base + t * 4);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(m + base + HThreads * 4 + t * 4);
        localMax = max(localMax, max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                                     max(max(v1.x, v1.y), max(v1.z, v1.w))));
        HistAdd4(hist, Bucket(v0.x), Bucket(v0.y), Bucket(v0.z), Bucket(v0.w));
        HistAdd4(hist, Bucket(v1.x), Bucket(v1.y), Bucket(v1.z), Bucket(v1.w));
    }
    for (int base = mFullEnd; base < M; base += HThreads * 4) {
        const int first = base + t * 4;
        const uint4 v = LoadFour(m, first, M, mAligned);
        const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) if (first + j < M) {
            atomicAdd(hist + Bucket(keys[j]), 1u);
            localMax = max(localMax, keys[j]);
        }
    }
    localMax = naive_topk::WarpMax(localMax);
    if (!lane) warpMax[warp] = localMax;
    __syncthreads();
    if (!t) {
        unsigned mx = 0;
#pragma unroll
        for (int w = 0; w < HThreads / 32; ++w) mx = max(mx, warpMax[w]);
        sMax = mx;
    }
    unsigned counts[HistItems], before[HistItems];
#pragma unroll
    for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
    cub::BlockScan<unsigned, HThreads>(sm.scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < HistItems; ++j) {
        if (before[j] < unsigned(kTopK) && before[j] + counts[j] >= unsigned(kTopK)) {
            sCutoff = Buckets - 1 - (t * HistItems + j);
            sHigher = int(before[j]);
            sBoundary = int(counts[j]);
        }
    }
    __syncthreads();

    unsigned low = LowerBound(sCutoff);
    unsigned last = sCutoff == Buckets - 1 ? ~0u : LowerBound(sCutoff + 1) - 1;
    if (last > sMax) last = sMax;
    int higher = sHigher, boundary = sBoundary;
    if (higher + boundary > MaxWinBlocks && last > low) {
        HierRefineArrayCold<HThreads, false>(m, M, kTopK, MaxWinBlocks, low, last, higher, boundary,
                                             hist, sm.scan, sCutoff, sHigher, sBoundary);
    }

    int numWin = 0;
    if (low == last) {
        const int keep1 = kTopK - higher;
        int wOff = 0, tieOff = 0;
        for (int base = 0; base < M; base += HThreads * 4) {
            const int first = base + t * 4;
            const uint4 v = (mAligned && first + 3 < M)
                ? *reinterpret_cast<const uint4 *>(m + first)
                : LoadFour(m, first, M, mAligned);
            const unsigned k[4] = {v.x, v.y, v.z, v.w};
            unsigned c = 0; bool ab[4], eq[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ab[j] = first + j < M && k[j] > last;
                eq[j] = first + j < M && k[j] == low;
                c += ab[j] ? (1u << 16) : unsigned(eq[j]);
            }
            if (__syncthreads_or(c)) {
                unsigned tileTot = 0;
                unsigned cur = HierFastPrefix<HThreads>(c, sWarpTot, tileTot);
                unsigned wC = 0; bool take[4];
                int localEq = tieOff + int(cur & 0xffffu);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    take[j] = ab[j] || (eq[j] && localEq < keep1);
                    if (eq[j]) ++localEq;
                    wC += unsigned(take[j]);
                }
                // All warps must finish reading the first scan before its scratch is reused.
                __syncthreads();
                unsigned wTot = 0;
                unsigned wCur = HierFastPrefix<HThreads>(wC, sWarpTot, wTot);
#pragma unroll
                for (int j = 0; j < 4; ++j) if (take[j]) sWinBlocks[wOff + wCur++] = first + j;
                wOff += int(wTot);
                tieOff += int(tileTot & 0xffffu);
                if (wOff == kTopK) break;
            }
        }
        numWin = wOff;
    } else {
        const int targetWin = higher + boundary;
        int wOff = 0;
        for (int base = 0; base < M; base += HThreads * 4) {
            const int first = base + t * 4;
            const uint4 v = (mAligned && first + 3 < M)
                ? *reinterpret_cast<const uint4 *>(m + first)
                : LoadFour(m, first, M, mAligned);
            const unsigned k[4] = {v.x, v.y, v.z, v.w};
            unsigned c = 0; bool tk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { tk[j] = first + j < M && k[j] >= low; c += unsigned(tk[j]); }
            if (__syncthreads_or(c)) {
                unsigned wTot = 0;
                unsigned cur = HierFastPrefix<HThreads>(c, sWarpTot, wTot);
#pragma unroll
                for (int j = 0; j < 4; ++j) if (tk[j]) sWinBlocks[wOff + cur++] = first + j;
                wOff += int(wTot);
                if (wOff == targetWin) break;
            }
        }
        numWin = wOff;
    }
    __syncthreads();

    // PHASE 2: Exact Top-K over ONLY the numWin winning blocks (<= 24K tokens for ANY context length).
    constexpr int QuadsPerBlk = BlockSize / 4;
    constexpr int BlksPerIter = HThreads / QuadsPerBlk;
    const int blkInIter = t / QuadsPerBlk, quadInBlk = t & (QuadsPerBlk - 1);
    const bool sAligned = (reinterpret_cast<uintptr_t>(row.scores) & 15) == 0;

    for (int i = t; i < Buckets; i += HThreads) hist[i] = 0;
    __syncthreads();
    unsigned p2Max = 0;
    const int fullWin2 = sAligned ? ((numWin > 1 ? numWin - 1 : 0) & ~(BlksPerIter * 2 - 1)) : 0;
    for (int base = 0; base < fullWin2; base += BlksPerIter * 2) {
        const int bId0 = sWinBlocks[base + blkInIter];
        const int bId1 = sWinBlocks[base + BlksPerIter + blkInIter];
        const uint4 v0 = *reinterpret_cast<const uint4 *>(row.scores + bId0 * BlockSize + quadInBlk * 4);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(row.scores + bId1 * BlockSize + quadInBlk * 4);
        p2Max = max(p2Max, max(max(max(v0.x, v0.y), max(v0.z, v0.w)),
                               max(max(v1.x, v1.y), max(v1.z, v1.w))));
        HistAdd4(hist, Bucket(v0.x), Bucket(v0.y), Bucket(v0.z), Bucket(v0.w));
        HistAdd4(hist, Bucket(v1.x), Bucket(v1.y), Bucket(v1.z), Bucket(v1.w));
    }
    for (int base = fullWin2; base < numWin; base += BlksPerIter) {
        const int wi = base + blkInIter;
        const bool inWin = wi < numWin;
        const int bId = inWin ? sWinBlocks[wi] : 0;
        const int tokBase = bId * BlockSize + quadInBlk * 4;
        const bool fullQuad = sAligned && inWin && (tokBase + 3 < n);
        if (__all_sync(0xffffffffu, fullQuad)) {
            const uint4 v = *reinterpret_cast<const uint4 *>(row.scores + tokBase);
            p2Max = max(p2Max, max(max(v.x, v.y), max(v.z, v.w)));
            HistAdd4(hist, Bucket(v.x), Bucket(v.y), Bucket(v.z), Bucket(v.w));
        } else if (inWin) {
            const uint4 v = LoadFour(row.scores, tokBase, n, sAligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) if (tokBase + j < n) {
                atomicAdd(hist + Bucket(keys[j]), 1u);
                p2Max = max(p2Max, keys[j]);
            }
        }
    }
    p2Max = naive_topk::WarpMax(p2Max);
    if (!lane) warpMax[warp] = p2Max;
    __syncthreads();
    if (!t) {
        unsigned mx = 0;
#pragma unroll
        for (int w = 0; w < HThreads / 32; ++w) mx = max(mx, warpMax[w]);
        sMax = mx;
    }
#pragma unroll
    for (int j = 0; j < HistItems; ++j) counts[j] = hist[Buckets - 1 - (t * HistItems + j)];
    cub::BlockScan<unsigned, HThreads>(sm.scan).ExclusiveSum(counts, before);
#pragma unroll
    for (int j = 0; j < HistItems; ++j) {
        if (before[j] < unsigned(kTopK) && before[j] + counts[j] >= unsigned(kTopK)) {
            sCutoff = Buckets - 1 - (t * HistItems + j);
            sHigher = int(before[j]);
            sBoundary = int(counts[j]);
        }
    }
    __syncthreads();

    low = LowerBound(sCutoff);
    last = sCutoff == Buckets - 1 ? ~0u : LowerBound(sCutoff + 1) - 1;
    if (last > sMax) last = sMax;
    higher = sHigher; boundary = sBoundary;
    if (boundary > kTopK && last > low) {
        HierRefineWinCold<BlockSize, HThreads>(row.scores, n, sAligned, sWinBlocks, numWin, kTopK,
                                               low, last, higher, boundary, hist, sm.scan, sCutoff, sHigher, sBoundary);
    }

    const int keep = kTopK - higher;
    const bool exactTie = (low == last);
    int aOff = 0, bOff = 0;
    for (int base = 0; base < numWin; base += BlksPerIter) {
        const int wi = base + blkInIter;
        const bool inWin = wi < numWin;
        const int bId = inWin ? sWinBlocks[wi] : 0;
        const int tokBase = bId * BlockSize + quadInBlk * 4;
        const uint4 v = inWin
            ? ((sAligned && tokBase + 3 < n) ? *reinterpret_cast<const uint4 *>(row.scores + tokBase)
                                             : LoadFour(row.scores, tokBase, n, sAligned))
            : make_uint4(0, 0, 0, 0);
        const unsigned k[4] = {v.x, v.y, v.z, v.w};
        unsigned c = 0; bool tk[4], ab[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tk[j] = inWin && tokBase + j < n && k[j] >= low;
            ab[j] = tk[j] && k[j] > last;
            c += ab[j] ? (1u << 16) : unsigned(tk[j]);
        }
        if (__syncthreads_or(c)) {
            unsigned tileTot = 0;
            unsigned cur = HierFastPrefix<HThreads>(c, sWarpTot, tileTot);
#pragma unroll
            for (int j = 0; j < 4; ++j) if (tk[j]) {
                const int ai = aOff + int(cur >> 16);
                const int bi = bOff + int(cur & 0xffffu);
                if (ab[j]) row.indices[ai] = tokBase + j;
                else if (exactTie) { if (bi < keep) row.indices[higher + bi] = tokBase + j; }
                else { sm.bKeys[bi] = k[j] - low; sm.bPos[bi] = tokBase + j; }
                cur += ab[j] ? (1u << 16) : 1u;
            }
            aOff += int(tileTot >> 16);
            bOff += int(tileTot & 0xffffu);
            if (aOff == higher && bOff >= (exactTie ? keep : boundary)) break;
        }
    }
    __syncthreads();
    if (!exactTie && keep > 0) {
        WriteHierBoundary<HThreads>(sm.bKeys, sm.bPos, boundary, keep, last - low, row.indices + higher, sm.radix);
    }
}

} // namespace naive_indexer_ordered_topk
