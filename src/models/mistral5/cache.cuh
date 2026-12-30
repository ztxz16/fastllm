#pragma once
#include "tensor_parallel.cuh"
#include "lru.cuh"
#include <algorithm>

namespace fastllm::mistral5 {

__global__ void SetSpan(int *span, int n) {
    *span = n;
}

// Permanent GPU slots and host rows are disjoint. The original LRU owns
// hit lookup, victim selection and the common route IDs for both ranks.
// Keep a shadow of the permanent occupants to recover each evicted ID.
__global__ void SeedExperts(cuda::ExpertCacheView view, int *hostRow, int base, const int *order) {
    int i = threadIdx.x;
    int key = order ? order[i] : i;
    if (i < base) {
        view.slotKeys[i] = key;
        view.keyToSlot[key] = i;
        hostRow[Experts + i] = key;
    } else {
        hostRow[key] = i - base;
    }
}

__device__ void MapMisses(int *hostRow, int base, int *missing, const int *dest, int count) {
    // The LRU deduplicates misses and protects hits, so incoming keys
    // and the evicted occupants are unique and disjoint.
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        int key = missing[i], slot = dest[i];
        int from = hostRow[key];
        missing[i] = from;
        if (slot < base) {
            int &owner = hostRow[Experts + slot];
            hostRow[owner] = from;
            owner = key;
        }
    }
}

template <int Threads, int Queries>
__global__ void PlanExperts(cuda::ExpertCacheView view, int *ids, int n, int *missing, int *dest, int *count,
                            int *hostRow, int base, int stage = -1) {
    // Temporary rows have no persistent owner. The LRU skips their
    // out-of-range keys and appends only permanent exchanges to the plan.
    int i = threadIdx.x;
    int temp = stage >= 0 && i < n ? ids[i] - Experts : -1;
    cuda::expert_cache_detail::LruEnsureBlock<Threads, Queries>(view, ids, n, missing, dest, count);
    if (hostRow) {
        __syncthreads();
        MapMisses(hostRow, base, missing, dest, *count);
        if (stage >= 0) {
            __syncthreads();
            if (temp >= 0) {
                int j = atomicAdd(count, 1);
                missing[j] = hostRow[temp];
                ids[i] = dest[j] = Experts + stage + i;
                if (view.missCount) atomicAdd(view.missCount, 1ull);
            }
        }
    }
}

// With at least half of all experts resident, one swap pass is sufficient.
// Consume victims first, then overlap the unaffected working set with the swap.
// Per-key metadata aliases the route sort scratch, dead during these passes.
__global__ void Partition(Work w, int n, cuda::ExpertCacheView v, int *map, int *source, int *dest, int *length,
                          int base, Placement placement) {
    __shared__ int count[Experts], offset[Experts], score[Experts], victims[Experts], miss[Experts];
    __shared__ bool peer[Experts];
    __shared__ int total, missing;
    int k = threadIdx.x;
    count[k] = 0;
    if (!k) total = missing = 0;
    __syncthreads();
    for (int i = k; i < n; i += Experts) atomicAdd(count + w.routes[i], 1);
    __syncthreads();
    // CUDA graph replay can have a different number of KV-backed slots.
    // Empty borrowed slots precede occupied slots in victim order.
    int active = v.active();
    int old = v.keyToSlot[k];
    int occupant = k < active ? v.slotKeys[k] : -1;
    score[k] = occupant >= 0 ? count[occupant] : -1;
    peer[k] = k < active && placement.locate(k) < 0;
    int size = count[k];
    int id = old < 0 && size ? atomicAdd(&missing, 1) : -1;
    if (id >= 0) miss[id] = k;
    int start = size ? atomicAdd(&total, size) : 0;
    offset[k] = start;
    __syncthreads();
    if (k < active) {
        // Split large exchanges across the two PCIe links. Keep the original
        // global order for small plans and when KV lends temporary slots.
        bool split = active == base && placement.total == active && missing >= 64;
        int rank = 0;
        for (int i = 0; i < active; ++i)
            rank += (!split || peer[i] == peer[k]) && (score[i] < score[k] || (score[i] == score[k] && i < k));
        if (split) {
            // Order: selected local, selected peer, remaining local, remaining peer.
            int local = min(placement.local, max((missing + 1) / 2, missing - (active - placement.local)));
            if (peer[k]) rank += rank < missing - local ? local : placement.local;
            else if (rank >= local) rank += missing - local;
        }
        victims[rank] = k;
    }
    for (int i = k; i < n; i += Experts) w.order[atomicAdd(offset + w.routes[i], 1)] = i;
    __syncthreads();
    // slot -> victim rank. All old mappings above have been consumed.
    if (k < active) score[victims[k]] = k;
    if (!k) {
        *length = missing;
        *v.hitCount += n - missing;
        *v.missCount += missing;
        *v.step += n + 1;
    }
    __syncthreads();
    if (k < missing) {
        dest[k] = victims[k];
        source[k] = miss[k];
    }
    if (k < active) {
        int incoming = score[k] < missing ? miss[score[k]] : occupant;
        v.slotKeys[k] = incoming;
        v.lastUsed[k] = incoming < 0 ? 0 : *v.step - n + count[incoming];
    }
    int phase = id >= 0 ? 2 : old >= 0 && score[old] >= missing ? 1 : 0;
    int slot = id >= 0 ? victims[id] : old;
    v.keyToSlot[k] = phase == 0 ? -1 : slot;
    w.sorted[k] = start;
    w.sorted[Experts + k] = size;
    w.sorted[2 * Experts + k] = phase * Experts + slot;
    __syncthreads();
    MapMisses(map, base, source, dest, missing);
}

// Swap each 16-byte word in place. Each mapped host record is
// transferred by a single rank without an expert-sized scratch buffer.
__device__ inline void transferExpert(uint4 *dst, uint4 *src, int words, bool swap) {
    // Issue several independent mapped reads before waiting on the
    // first one. A partial final group must stay inside the record.
    constexpr int group = 4;
    int first = blockIdx.x * blockDim.x * group + threadIdx.x;
    for (int off = first; off < words; off += gridDim.x * blockDim.x * group) {
        uint4 incoming[group], outgoing[group];
#pragma unroll
        for (int k = 0; k < group; ++k) {
            int i = off + k * blockDim.x;
            if (i < words) {
                incoming[k] = src[i];
                if (swap) outgoing[k] = dst[i];
            }
        }
#pragma unroll
        for (int k = 0; k < group; ++k) {
            int i = off + k * blockDim.x;
            if (i < words) {
                if (swap) src[i] = outgoing[k];
                dst[i] = incoming[k];
            }
        }
    }
}

__global__ void FillExperts(Layer l, const int *missing, const int *dest, const int *count, bool peer,
                            Expert *stage = nullptr) {
    for (int i = blockIdx.y; i < *count; i += gridDim.y) {
        auto src = reinterpret_cast<uint4 *>(l.backing + missing[i]);
        int slot = dest[i];
        if (slot >= Experts) {
            transferExpert(reinterpret_cast<uint4 *>(stage + (slot - Experts)), src, ExpertBytes / sizeof(uint4), false);
            continue;
        }
        bool swap = slot < l.residentSlots;
        int id = l.placement.total ? l.placement.locate(slot) : slot * l.expertStride;
        if ((id < 0) != peer) continue;
        auto *dst = id < 0 ? l.peerRecords + ~id : l.records + id;
        transferExpert(reinterpret_cast<uint4 *>(dst), src, ExpertBytes / sizeof(uint4), swap);
    }
}

// Retire the overlapping suffix before KV writes. At full residency restore
// identity slot IDs so the regular GPU graph needs no replay or indirection.
__global__ void ResizeCache(cuda::ExpertCacheView view, int active,
                            int *missing, int *dest, int *count) {
    int i = threadIdx.x;
    if (active == Experts) {
        __shared__ int total;
        if (!i) total = 0;
        __syncthreads();
        if (view.slotKeys[i] != i) {
            int j = atomicAdd(&total, 1);
            missing[j] = dest[j] = i;
        }
        __syncthreads();
        if (!i) *count = total;
        view.keyToSlot[i] = view.slotKeys[i] = i;
        view.lastUsed[i] = 0;
    } else if (i >= active && i < view.slots) {
        int key = view.slotKeys[i];
        if (key >= 0) view.keyToSlot[key] = -1;
        view.slotKeys[i] = -1;
        view.lastUsed[i] = 0;
    }
}

// Rank the initial permanent slots from the gate weights themselves.
// A component parallel to the mean gate is shared by the alternatives.
// Negative alignment is a proxy for a larger margin on the common input.
// Only placement changes. Routing and checkpoint key order stay untouched.
inline void initialOrder(const Layer &l, int *order) {
    std::vector<BF> rows(Experts * Hidden);
    check(cudaMemcpy(rows.data(), l.gateDown, rows.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    float mean[Hidden]{}, score[Experts]{};
    for (int i = 0; i < Experts; ++i)
        for (int j = 0; j < Hidden; ++j) mean[j] += float(rows[i * Hidden + j]);
    for (int i = 0; i < Experts; ++i) {
        order[i] = i;
        for (int j = 0; j < Hidden; ++j) score[i] += float(rows[i * Hidden + j]) * mean[j];
    }
    std::stable_sort(order, order + Experts, [&](int i, int j) { return score[i] < score[j]; });
    // Read permanent slots in file order to avoid unnecessary seeks.
    std::sort(order, order + l.residentSlots);
    std::sort(order + l.residentSlots, order + Experts);
}

struct Cache {
    cuda::ExpertCacheView view{};
    int *missing = nullptr, *dest = nullptr, *count = nullptr;
    int *hostRow = nullptr;

    void init(Storage &gpu, int slots, unsigned long long *stats, int base, const int *order) {
        view.slots = slots;
        view.keyToSlot = gpu.make<int>(Experts);
        view.slotKeys = gpu.make<int>(slots);
        view.lastUsed = gpu.make<unsigned long long>(slots + 1);
        view.step = view.lastUsed + slots;
        view.hitCount = stats;
        view.missCount = stats + 1;
        check(cudaMemset(view.keyToSlot, -1, Experts * sizeof(int)));
        check(cudaMemset(view.slotKeys, -1, slots * sizeof(int)));
        check(cudaMemset(view.lastUsed, 0, (slots + 1) * sizeof(unsigned long long)));
        missing = gpu.make<int>(slots * 2 + 1);
        dest = missing + slots;
        count = dest + slots;
        if (base) {
            hostRow = gpu.make<int>(Experts + base);
            SeedExperts<<<1, Experts>>>(view, hostRow, base, order);
            check(cudaGetLastError());
        }
    }

    TensorParallel *transport = nullptr;

    void fillRank(Layer l, dim3 grid, bool peer, cudaStream_t s, Expert *stage = nullptr) const {
        int *plan = peer ? transport->cachePlan : missing;
        if (peer && !transport->staged) {
            int words = 2 * view.slots + 1;
            PullTile<<<(words + 255) / 256, 256, 0, s>>>(plan, missing, words, words);
        }
        FillExperts<<<grid, 256, 0, s>>>(l, plan, plan + view.slots, plan + 2 * view.slots, peer, stage);
    }

    void fill(Layer l, dim3 grid, cudaStream_t s) const {
        if (!transport) return fillRank(l, grid, false, s);
        // Share only the replacement plan. Both GPUs fetch their experts
        // directly from the same portable, mapped host expert records.
        auto &tp = *transport;
        tp.begin(s);
        if (tp.staged)
            tp.exchange(s, {{missing, tp.cachePlan, size_t(2 * view.slots + 1) * sizeof(int)}});
        fillRank(l, grid, false, s);
        {
            DeviceGuard guard(tp.peer);
            fillRank(l, grid, true, tp.stream);
        }
        tp.finish(s);
    }

    void plan(Layer l, int *ids, int n, cudaStream_t s, int stage = -1) const {
        require(n > 0 && n <= view.slots, "invalid expert tile");
        if (n == Selected && stage < 0)
            PlanExperts<128, Selected>
                <<<1, 128, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots);
        else
            PlanExperts<256, Experts>
                <<<1, 256, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots, stage);
    }

    // Protect the whole decode or verification tile before either rank
    // replaces a slot. Only expert evaluation waits for both transfers.
    void startDecode(Work w, Layer l, int rows, bool fill, cudaStream_t s) const {
        if (fill) plan(l, w.routes, rows * Selected, s);
        dispatch(w, l, rows, fill, transport->overlapDecode, s);
    }

    void dispatch(Work w, Layer l, int rows, bool fill, bool overlap, cudaStream_t s) const {
        auto &tp = *transport;
        // Both schedules group repeated routes. Splitting the jobs adds a
        // second W1/W2 launch even when the entire tile hits in the cache.
        tp.onExpertStreams(s, [&](bool peer, cudaStream_t lane) {
            if (fill && overlap && rows >= 4 && rows * Selected <= DecodeRoutes) {
                int routes = rows * Selected;
                auto row = peer ? tp.work : w;
                auto *records = peer ? l.peerRecords : l.records;
                if (peer) {
                    PullRoutes<<<(rows * (Latent / 8) + 127) / 128, 128, 0, lane>>>(row, w, rows);
                    row.expertDown = w.expertDown;
                }
                auto &hits = tp.resident[peer];
                hits.fork(lane, [&](cudaStream_t stream) {
                    if (peer) DecodeJobs<true><<<1, DecodeRoutes, 0, stream>>>(row, l.placement, routes, dest, count);
                    else DecodeJobs<false><<<1, DecodeRoutes, 0, stream>>>(row, l.placement, routes, dest, count);
                    runDecodeJobs(row, records, routes, stream);
                });
                fillRank(l, dim3(tp.splitDense ? 6 : 32), peer, lane);
                hits.join(lane);
                runDecodeJobs(row, records, routes, lane, true);
                return;
            }
            if (fill) fillRank(l, dim3(tp.splitDense ? 6 : 32), peer, lane);
            if (peer) tp.owned<true, false>(w, l, rows, rows * Selected, true, lane);
            else tp.owned<false, false>(w, l, rows, rows * Selected, true, lane);
        });
    }

    bool canPipeline(const Layer &l, int n) const {
        // Borrowed slots can disappear between graph replays. Only
        // permanent slots count towards the single-pass guarantee.
        if (!l.placement.total || transport->staged) return false;
        if (!l.backing) return true;
        return hostRow && l.residentSlots >= Experts / 2 &&
               n * Selected >= 3 * Experts;
    }

    template <class Mixer>
    void pipeline(Work w, Layer l, int n, cudaStream_t s, Mixer mixer) const {
        auto &tp = *transport;
        int jobs = maxJobs(n * Selected);
        if (l.backing) {
            Partition<<<1, Experts, 0, s>>>(w, n * Selected, view, hostRow, missing, dest, count, l.residentSlots,
                                            l.placement);
            EmitJobs<<<1, Experts, 0, s>>>(w, 0);
            tp.experts<true>(w, l, n, jobs, s);
            tp.onExpertStreams(s, [&](bool peer, cudaStream_t lane) {
                // Keep mapped reads in flight without starving the concurrent
                // recurrent kernel on the primary or the peer's expert tiles.
                int blocks = tp.splitDense ? (peer ? 2 : 1) : 12;
                fillRank(l, dim3(blocks), peer, lane);
            });
        } else SortRoutes<<<1, Experts, 0, s>>>(w, n * Selected, nullptr);
        tp.begin(s);
        mixer();
        // Each stream owns its job storage. Phase zero already copied
        // latent and order. Only wait for this rank's transfers before
        // consuming misses, then join once before the shared FFN.
        auto run = [&]<bool Peer>(cudaStream_t lane) {
            if (!l.backing) return tp.owned<Peer, true>(w, l, n, jobs, true, lane);
            tp.owned<Peer, true>(w, l, n, jobs, false, lane, 1);
            tp.transfers[Peer].join(lane);
            tp.owned<Peer, true>(w, l, n, jobs, false, lane, 2);
        };
        {
            DeviceGuard guard(tp.peer);
            run.template operator()<true>(tp.stream);
        }
        run.template operator()<false>(s);
        tp.finish(s);
    }

    void resize(Layer l, int active, cudaStream_t s) const {
        ResizeCache<<<1, Experts, 0, s>>>(view, active, missing, dest, count);
        if (active == Experts) fill(l, dim3(32, Experts), s);
    }

    void ensure(Layer l, int *ids, int n, cudaStream_t s) const {
        plan(l, ids, n, s);
        // Small decode tiles have few misses to hide PCIe latency.
        int blocks = transport && transport->splitDense ? (n == Selected ? 8 : 4) : (n == Selected ? 128 : 16);
        fill(l, dim3(blocks, n), s);
    }
};

} // namespace fastllm::mistral5
