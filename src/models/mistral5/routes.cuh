#pragma once
#include "jobs.cuh"

namespace fastllm::mistral5 {

// Keep each expert's tokens contiguous in both projections. Consume or
// protect hits before admitting misses so later tiles never lose their hits.
// All writes still use the original token and rank, including split batches.
// Compact mode emits one key per bucket for the LRU, rather than one key
// per route. The permutation still spans every token and top-k position.
template<bool Compact = false>
__global__ void SortRoutes(Work w, int n, const int *keyToSlot, unsigned long long *hitCount = nullptr,
                           unsigned long long *age = nullptr, int wave = 0, int keep = 0) {
    __shared__ int offsets[Experts], hits, misses, total;
    __shared__ int last[Compact ? Experts : 1];
    int e = threadIdx.x;
    offsets[e] = 0;
    if constexpr (Compact) last[e] = -1;
    if (!e) hits = misses = total = 0;
    __syncthreads();
    for (int i = e; i < n; i += Experts) {
        int id = w.routes[i];
        atomicAdd(offsets + id, 1);
        if constexpr (Compact) atomicMax(last + id, i);
    }
    __syncthreads();
    bool hit = !keyToSlot || keyToSlot[e] >= 0;
    int count = offsets[e];
    if constexpr (Compact) {
        // Defer hits in the last wave to keep the suffix hot for decode.
        // The regular LRU hit restores their age when that wave runs.
        if (!keep && age && hit && count && last[e] >= n - wave) {
            age[keyToSlot[e]] = ~0ull;
            hit = false;
        }
        if (hit) last[e] = -1;
        else if (keep && count) last[e] += (last[e] >= n - 2 * Selected ? MaxPrefill + 1 : count) * n;
    }
    int at = count ? atomicAdd(hit ? &hits : &misses, Compact || keyToSlot ? 1 : count) : 0;
    int start = keyToSlot && count ? atomicAdd(&total, count) : 0;
    __syncthreads();
    if (!hit) at += hits;
    offsets[e] = keyToSlot ? start : at;
    if (!Compact && !keyToSlot && count) appendJobs(w.jobs, &total, e, at, count);
    __syncthreads();
    if (!Compact && !keyToSlot && !e) *w.numJobs = total;
    for (int i = e; i < n; i += Experts) {
        int id = w.routes[i];
        int j = atomicAdd(offsets + id, 1);
        w.order[j] = i;
    }
    if constexpr (Compact) {
        // Reuse routes only after the last scatter has read its input.
        __syncthreads();
        // Last-use positions give every deferred key a unique rank.
        if (!hit && count) {
            at = hits;
            for (int i = 0; i < Experts; ++i)
                at += last[i] >= 0 && last[i] < last[e];
        }
        if (count) {
            // The first hits cover the first transfer. Weave subsequent
            // hits through temporary misses, leaving real evictions last.
            int transient = keep ? max(0, misses - keep) : 0;
            bool staged = !hit && at < hits + transient;
            if (transient && hits > wave && at >= wave && (hit || staged)) {
                int rest = hits - wave, span = rest + transient;
                at = wave + (hit ? (at - wave) * span / rest : ((at - hits + 1) * span - 1) / transient);
            }
            w.routes[at] = e + (staged ? Experts : 0);
            w.sorted[at] = start;
            w.sorted[Experts + at] = count;
        }
        if (e >= hits + misses) w.routes[e] = -1;
        // The LRU itself accounts for the first access to every key.
        if (!e && hitCount) *hitCount += n - hits - misses;
    } else if (keyToSlot) {
        if (count) {
            w.sorted[at] = e;
            w.sorted[Experts + at] = start;
            w.sorted[2 * Experts + at] = count;
        }
        if (e >= hits + misses) w.sorted[e] = -1;
        if (!e && hitCount) *hitCount += n - hits - misses;
    }
}

// plan() rewrites each key to its GPU slot. Both projections consume the
// same jobs, including the tail of an expert with more than 32 routes.
__global__ void ExpertJobs(Work w, int first, int n) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    int i = first + threadIdx.x;
    if (threadIdx.x < n && w.routes[i] >= 0)
        appendJobs(w.jobs, &total, w.routes[i], w.sorted[i], w.sorted[Experts + i]);
    __syncthreads();
    if (!threadIdx.x) *w.numJobs = total;
}

// The LRU replaced the first plane of keys with physical slot IDs.
__global__ void GroupRoutes(const int *tile, int n, Job *jobs, int *numJobs) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    int i = threadIdx.x;
    if (i < n && tile[i] >= 0)
        appendJobs(jobs, &total, tile[i], tile[Experts + i], tile[2 * Experts + i]);
    __syncthreads();
    if (!threadIdx.x) *numJobs = total;
}


} // namespace fastllm::mistral5
