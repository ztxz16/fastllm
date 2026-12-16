#pragma once

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace fastllm {
namespace cuda {

// Payload-independent, GPU-resident LRU metadata. All updates of one view must
// be ordered on a CUDA stream (or by graph dependencies). Initialize maps to -1
// and ages/step/statistics to zero before first use. Query/output storage belongs
// to the caller, as do the expert records and their quantization-specific layout.
struct ExpertCacheView {
    int32_t *keyToSlot;
    int32_t *slotKeys;
    unsigned long long *lastUsed;
    unsigned long long *step;
    unsigned long long *hitCount;
    unsigned long long *missCount;
    int slots;
    // Optional mapped host mirror. Read on the CPU only after synchronizing
    // the stream that updates this view; graph replay updates it as well.
    int32_t *hostKeyToSlot = nullptr;
    // Zero count selects the entire cache (legacy callers).
    int slotBegin = 0, slotCount = 0;
    // Replay reads the current [begin,end) for this table. Binding the
    // elastic tail can change the slot IDs of later format partitions.
    const int *liveSlots = nullptr;
    __device__ void RefreshSpan() {
        if (liveSlots) {
            slotBegin = liveSlots[0];
            slotCount = liveSlots[1] - slotBegin;
        }
    }
};

namespace expert_cache_detail {

struct AlwaysAdmit { static constexpr bool selective = false; };

struct Candidate {
    unsigned long long age;
    int slot;
};

__device__ __forceinline__ Candidate Earlier(Candidate a, Candidate b) {
    return b.age < a.age || (b.age == a.age && b.slot < a.slot) ? b : a;
}

__device__ __forceinline__ Candidate WarpMin(Candidate value) {
    for (int delta = 16; delta; delta >>= 1) {
        Candidate other = {
            __shfl_down_sync(0xffffffffu, value.age, delta),
            __shfl_down_sync(0xffffffffu, value.slot, delta)};
        if ((threadIdx.x & 31) + delta < 32) value = Earlier(value, other);
    }
    return value;
}

template<int Threads>
__device__ __forceinline__ Candidate BlockMin(Candidate value,
                                             Candidate *warps) {
    value = WarpMin(value);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < Threads / 32
            ? warps[threadIdx.x] : Candidate{ULLONG_MAX, INT_MAX};
        value = WarpMin(value);
        if (threadIdx.x == 0) warps[0] = value;
    }
    __syncthreads();
    return warps[0];
}

// CachedItems == 0 scans metadata in tiles instead of imposing a maximum cache
// size or allocating an array proportional to capacity in shared memory.
template<int Threads, int CachedItems, int MaxQueries, class Admission, int ScanSlots = 0>
__device__ __forceinline__ void LruEnsureBlock(
        ExpertCacheView cache, const int32_t *indices, int keyBase,
        int numExperts, int queries, int32_t *routeSlots,
        int32_t *missingExperts, int32_t *missingSlots, int32_t *numMissing,
        Admission admission) {
    __shared__ int keys[MaxQueries];
    __shared__ int resident[MaxQueries];
    __shared__ int firstMissing[MaxQueries];
    __shared__ int missingRank[MaxQueries];
    __shared__ int incoming[MaxQueries];
    __shared__ int victims[MaxQueries];
    __shared__ int misses;
    __shared__ unsigned long long tick;
    __shared__ Candidate warps[Threads / 32];
    const int tid = threadIdx.x;
    cache.RefreshSpan();
    const int end = cache.slotBegin + (cache.slotCount ? cache.slotCount : cache.slots);
    if (tid == 0) {
        tick = *cache.step + 1;
        *cache.step = tick;
    }
    for (int q = tid; q < queries; q += Threads) {
        int expert = indices[q];
        int key = expert >= 0 && expert < numExperts ? keyBase + expert : -1;
        keys[q] = key;
        int slot = key >= 0 ? cache.keyToSlot[key] : -1;
        resident[q] = slot >= cache.slotBegin && slot < end && cache.slotKeys[slot] == key
            ? slot : -1;
    }
    __syncthreads();
    for (int q = tid; q < queries; q += Threads) {
        bool first = keys[q] >= 0;
        for (int p = 0; p < q; ++p) first &= keys[p] != keys[q];
        firstMissing[q] = first && resident[q] < 0;
        // Dedup hit stores as well as copies; no concurrent idempotent writes.
        if (first && resident[q] >= 0) cache.lastUsed[resident[q]] = tick;
        routeSlots[q] = resident[q];
    }
    __syncthreads();
    if (tid == 0) {
        int valid = 0;
        misses = 0;
        for (int q = 0; q < queries; ++q) {
            misses += firstMissing[q];
            valid += keys[q] >= 0;
        }
        *numMissing = misses;
        if (cache.hitCount) *cache.hitCount += valid - misses;
        if (cache.missCount) *cache.missCount += misses;
    }
    for (int q = tid; q < queries; q += Threads) {
        int rank = 0;
        for (int p = 0; p < queries; ++p)
            rank += firstMissing[p] && keys[p] < keys[q];
        missingRank[q] = rank;
        if (firstMissing[q]) incoming[rank] = keys[q];
    }
    __syncthreads();
    if (misses == 0) return;

    // A selective caller provides at least 2 * queries slots. The last
    // queries slots are reusable scratch. Prefill may have populated some
    // of them, so a hit in this batch must still be honored and protected.
    const int scratch = end - queries;
    int nextScratch = scratch;
    static_assert(!ScanSlots || (Admission::selective && !CachedItems && ScanSlots >= MaxQueries),
                  "rotating eviction windows need space for the full request");
    // A bounded rotating window affects victim selection only. Hit lookup
    // still consults the whole partition, including any protected scratch hit.
    int scanBegin = cache.slotBegin;
    int scanEnd = Admission::selective ? scratch : end;
    if constexpr (ScanSlots > 0) {
        const int regular = scratch - cache.slotBegin;
        if (regular > ScanSlots) {
            const int windows = 1 + (regular - 1) / ScanSlots;
            scanBegin += min(int(unsigned(tick) % windows) * ScanSlots, regular - ScanSlots);
            scanEnd = scanBegin + ScanSlots;
        }
    }
    unsigned long long ages[CachedItems > 0 ? CachedItems : 1];
    if constexpr (CachedItems > 0) {
        #pragma unroll
        for (int i = 0; i < CachedItems; ++i) {
            int slot = cache.slotBegin + tid + i * Threads;
            unsigned long long age = slot < end ? cache.lastUsed[slot] : ULLONG_MAX;
            ages[i] = age == tick ? ULLONG_MAX : age;
            if constexpr (Admission::selective) {
                if (slot >= scratch) ages[i] = ULLONG_MAX;
                else if (age != tick) ages[i] = admission.Rank(cache.slotKeys[slot], age, tick);
            }
        }
    }
    for (int m = 0; m < misses; ++m) {
        Candidate best{ULLONG_MAX, INT_MAX};
        if constexpr (CachedItems > 0) {
            #pragma unroll
            for (int i = 0; i < CachedItems; ++i) {
                int slot = cache.slotBegin + tid + i * Threads;
                if (slot < end) best = Earlier(best, Candidate{ages[i], slot});
            }
        } else {
            // Large partitions cannot keep all ages in registers. Apply
            // the same protection and admission rules during each scan.
            for (int slot = scanBegin + tid; slot < scanEnd; slot += Threads) {
                unsigned long long age = cache.lastUsed[slot];
                if (age == tick) continue;
                if constexpr (Admission::selective)
                    age = admission.Rank(cache.slotKeys[slot], age, tick);
                best = Earlier(best, Candidate{age, slot});
            }
        }
        best = BlockMin<Threads>(best, warps);
        if (tid == 0) {
            victims[m] = best.slot;
            if constexpr (Admission::selective) {
                if (!admission.Keep(incoming[m], cache.slotKeys[best.slot], tick)) {
                    // At most queries - misses slots can be current hits.
                    while (cache.lastUsed[nextScratch] == tick) ++nextScratch;
                    victims[m] = nextScratch++;
                    admission.Bypass();
                }
            }
            // A bypass consumes scratch only. Its proposed victim must
            // remain eligible for a subsequent admission in this batch.
            if constexpr (CachedItems == 0) cache.lastUsed[victims[m]] = tick;
        }
        if constexpr (Admission::selective) __syncthreads();
        if constexpr (CachedItems > 0) {
            #pragma unroll
            for (int i = 0; i < CachedItems; ++i)
                if (cache.slotBegin + tid + i * Threads ==
                    (Admission::selective ? victims[m] : best.slot)) ages[i] = ULLONG_MAX;
        }
        __syncthreads();
    }
    for (int m = tid; m < misses; m += Threads) {
        int slot = victims[m];
        int oldKey = cache.slotKeys[slot];
        if (oldKey >= 0) {
            cache.keyToSlot[oldKey] = -1;
            if (cache.hostKeyToSlot) cache.hostKeyToSlot[oldKey] = -1;
        }
        int key = incoming[m];
        if (Admission::selective && slot >= scratch) {
            cache.slotKeys[slot] = -1;
            cache.lastUsed[slot] = 0;
        } else {
            cache.slotKeys[slot] = key;
            cache.keyToSlot[key] = slot;
            if (cache.hostKeyToSlot) cache.hostKeyToSlot[key] = slot;
            cache.lastUsed[slot] = tick;
        }
        missingExperts[m] = key - keyBase;
        missingSlots[m] = slot;
    }
    __syncthreads();
    for (int q = tid; q < queries; q += Threads)
        if (keys[q] >= 0 && resident[q] < 0)
            routeSlots[q] = victims[missingRank[q]];
}

template<int Threads, int CachedItems, int MaxQueries, class Admission, int ScanSlots = 0>
__global__ void LruEnsureKernel(
        ExpertCacheView cache, const int32_t *indices, int keyBase,
        int numExperts, int queries, int32_t *routeSlots,
        int32_t *missingExperts, int32_t *missingSlots, int32_t *numMissing,
        Admission admission) {
    LruEnsureBlock<Threads, CachedItems, MaxQueries, Admission, ScanSlots>(
        cache, indices, keyBase, numExperts, queries, routeSlots,
        missingExperts, missingSlots, numMissing, admission);
}

template<int Threads, int MaxQueries>
inline void Launch(ExpertCacheView cache, const int32_t *indices,
                   int keyBase, int numExperts, int queries,
                   int32_t *routes, int32_t *experts, int32_t *slots,
                   int32_t *missing, cudaStream_t stream) {
    if (!cache.liveSlots && (cache.slotCount ? cache.slotCount : cache.slots) <= Threads * 16)
        LruEnsureKernel<Threads, 16, MaxQueries><<<1, Threads, 0, stream>>>(
            cache, indices, keyBase, numExperts, queries, routes, experts, slots, missing, AlwaysAdmit{});
    else
        LruEnsureKernel<Threads, 0, MaxQueries><<<1, Threads, 0, stream>>>(
            cache, indices, keyBase, numExperts, queries, routes, experts, slots, missing, AlwaysAdmit{});
}
} // namespace expert_cache_detail

// Select once during cache creation. Dispatch depends on capacity and the
// device's thread limit, never on a model name, data precision, or SM number.
inline int ExpertCacheThreads(int slots, int maxThreadsPerBlock) {
    int threads = slots <= 2048 ? 128 : 256;
    while (threads > maxThreadsPerBlock && threads > 32) threads /= 2;
    return threads;
}

// Caller guarantees 0 <= keyBase, keyBase + numExperts <= map allocation,
// queries <= slots, and output buffers with at least queries entries.
// Larger query batches can instantiate another MaxQueries without changing the
// metadata representation. Invalid expert IDs map to -1; duplicates copy once.
template<int MaxQueries = 64>
inline bool EnsureExpertCache(ExpertCacheView cache, const int32_t *indices,
                              int keyBase, int numExperts, int queries,
                              int32_t *routes, int32_t *experts, int32_t *slots,
                              int32_t *missing, int threads, cudaStream_t stream) {
    const int count = cache.slotCount ? cache.slotCount : cache.slots;
    if (cache.slotBegin < 0 || count < queries || cache.slotBegin > cache.slots - count ||
        queries < 1 || queries > MaxQueries || cache.slots < queries ||
        keyBase < 0 || numExperts < 1 || numExperts > INT_MAX - keyBase) return false;
    #define FASTLLM_LRU_LAUNCH(T) \
        expert_cache_detail::Launch<T, MaxQueries>(cache, indices, keyBase, numExperts, \
                                                  queries, routes, experts, slots, missing, stream)
    switch (threads) {
        case 32: FASTLLM_LRU_LAUNCH(32); break;
        case 64: FASTLLM_LRU_LAUNCH(64); break;
        case 128: FASTLLM_LRU_LAUNCH(128); break;
        case 256: FASTLLM_LRU_LAUNCH(256); break;
        default: return false;
    }
    #undef FASTLLM_LRU_LAUNCH
    return true;
}
} // namespace cuda
} // namespace fastllm
