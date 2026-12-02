#pragma once
#include <cooperative_groups.h>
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
                atomicAdd(hist + Bucket(keys[j]), 1);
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
        maximum = mx;
        sTotalZeros = int(zs);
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
            ws->state.candidates = 0;
            ws->ties[2 * kMaxStripesPerRow] = 0;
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
    bool exactZeroPath = false, myRefine = false;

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
        int tieBase = higher, tieQuota = keep;
        if (exactTie && exactZeroPath && myStripes > 1) {
            int prevZeros = 0;
            for (int s = 0; s < myStripe; ++s) prevZeros += ws->ties[s];
            tieBase = higher + prevZeros;
            tieQuota = max(0, min(sCtaZeros, keep - prevZeros));
        }
        unsigned localOffset = 0;
        int tiesWritten = 0;
        for (int tile = sBegin; tile < sEnd; tile += Threads * 4) {
            const int first = tile + t * 4;
            const uint4 v = LoadFour(row.scores, first, sEnd, aligned);
            const unsigned keys[4] = {v.x, v.y, v.z, v.w};
            bool above[4], bound[4];
            unsigned cnt = 0;
            const bool takeTies = !(exactTie && (exactZeroPath || myStripes == 1) && tiesWritten >= tieQuota);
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
                if (myStripes == 1) {
                    sHiBase = localOffset >> 16;
                    sLoBase = exactTie ? unsigned(higher + tiesWritten) : (localOffset & 0xffffu);
                } else {
                    if (tileAbove) sHiBase = atomicAdd(reinterpret_cast<unsigned *>(&ws->state.selected), tileAbove);
                    if (tileBound) {
                        if (!exactTie) sLoBase = atomicAdd(reinterpret_cast<unsigned *>(&ws->state.candidates), tileBound);
                        else if (exactZeroPath) sLoBase = unsigned(tieBase + tiesWritten);
                        else sLoBase = unsigned(higher) + atomicAdd(reinterpret_cast<unsigned *>(&ws->ties[2 * kMaxStripesPerRow]), tileBound);
                    }
                }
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
            localOffset += (total & 0xffff0000u) + (exactTie ? 0u : tileBound);
            if (exactTie) tiesWritten += int(tileBound);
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

} // namespace naive_indexer_ordered_topk
