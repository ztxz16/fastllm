#pragma once

#include "shape.h"
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace fastllm::mistral5 {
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
    // Graph replay must observe the current capacity after a KV loan.
    const int *liveSlots = nullptr;
    __device__ int active() const { return liveSlots ? *liveSlots : slots; }
};

namespace expert_cache_detail {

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

// Every layer has at most Experts slots. Load the ages once and keep
// current hits and earlier victims out of all subsequent reductions.
// indices is also the output: first read the entire tile, then write slots.
template<int Threads, int MaxQueries>
__device__ __forceinline__ void LruEnsureBlock(
        ExpertCacheView cache, int *indices, int queries,
        int *missingExperts, int *missingSlots, int *numMissing) {
    static_assert(Experts % Threads == 0 && Threads % 32 == 0);
    constexpr int Items = Experts / Threads;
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
    const int end = cache.active();
    if (tid == 0) {
        tick = *cache.step + 1;
        *cache.step = tick;
    }
    for (int q = tid; q < queries; q += Threads) {
        int expert = indices[q];
        int key = unsigned(expert) < Experts ? expert : -1;
        keys[q] = key;
        int slot = key >= 0 ? cache.keyToSlot[key] : -1;
        resident[q] = slot >= 0 && slot < end && cache.slotKeys[slot] == key
            ? slot : -1;
    }
    __syncthreads();
    for (int q = tid; q < queries; q += Threads) {
        bool first = keys[q] >= 0;
        for (int p = 0; p < q; ++p) first &= keys[p] != keys[q];
        firstMissing[q] = first && resident[q] < 0;
        // Dedup hit stores as well as copies; no concurrent idempotent writes.
        if (first && resident[q] >= 0) cache.lastUsed[resident[q]] = tick;
        indices[q] = resident[q];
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

    unsigned long long ages[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int slot = tid + i * Threads;
        unsigned long long age = slot < end ? cache.lastUsed[slot] : ULLONG_MAX;
        ages[i] = age == tick ? ULLONG_MAX : age;
    }
    for (int m = 0; m < misses; ++m) {
        Candidate best{ULLONG_MAX, INT_MAX};
        #pragma unroll
        for (int i = 0; i < Items; ++i)
            best = Earlier(best, Candidate{ages[i], tid + i * Threads});
        best = BlockMin<Threads>(best, warps);
        if (!tid) victims[m] = best.slot;
        #pragma unroll
        for (int i = 0; i < Items; ++i)
            if (tid + i * Threads == best.slot) ages[i] = ULLONG_MAX;
        __syncthreads();
    }
    for (int m = tid; m < misses; m += Threads) {
        int slot = victims[m];
        int oldKey = cache.slotKeys[slot];
        if (oldKey >= 0) cache.keyToSlot[oldKey] = -1;
        int key = incoming[m];
        cache.slotKeys[slot] = key;
        cache.keyToSlot[key] = slot;
        cache.lastUsed[slot] = tick;
        missingExperts[m] = key;
        missingSlots[m] = slot;
    }
    __syncthreads();
    for (int q = tid; q < queries; q += Threads)
        if (keys[q] >= 0 && resident[q] < 0)
            indices[q] = victims[missingRank[q]];
}

} // namespace expert_cache_detail
} // namespace cuda
} // namespace fastllm::mistral5
