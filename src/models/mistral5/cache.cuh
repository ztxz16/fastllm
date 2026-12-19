#pragma once
#include "tensor_parallel.cuh"
#include "devices/cuda/fastllm-cuda-expert-cache.cuh"

namespace fastllm::mistral5 {

__global__ void SetSpan(int *span, int n) {
    span[0] = 0;
    span[1] = n;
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
                            int *hostRow, int base) {
    using namespace cuda::expert_cache_detail;
    LruEnsureBlock<Threads, Experts / Threads, Queries>(view, ids, 0, Experts, n, ids, missing, dest, count,
                                                        AlwaysAdmit{});
    __syncthreads();
    MapMisses(hostRow, base, missing, dest, *count);
}

// With at least half of all experts resident, one swap pass is sufficient.
// Consume victims first, then overlap the unaffected working set with the swap.
// Per-key metadata aliases the route sort scratch, dead during these passes.
__global__ void Partition(Work w, int n, cuda::ExpertCacheView v, int *map, int *source, int *dest, int *length,
                          int base) {
    __shared__ int count[Experts], offset[Experts], score[Experts], victims[Experts], miss[Experts];
    __shared__ int total, missing;
    int k = threadIdx.x;
    count[k] = 0;
    if (!k) total = missing = 0;
    __syncthreads();
    for (int i = k; i < n; i += Experts) atomicAdd(count + w.routes[i], 1);
    __syncthreads();
    // CUDA graph replay can have a different number of KV-backed slots.
    // Empty borrowed slots precede occupied slots in victim order.
    v.RefreshSpan();
    int active = v.slotCount ? v.slotCount : v.slots;
    int old = v.keyToSlot[k];
    int occupant = k < active ? v.slotKeys[k] : -1;
    score[k] = occupant >= 0 ? count[occupant] : -1;
    int size = count[k];
    int id = old < 0 && size ? atomicAdd(&missing, 1) : -1;
    if (id >= 0) miss[id] = k;
    int start = size ? atomicAdd(&total, size) : 0;
    offset[k] = start;
    __syncthreads();
    if (k < active) {
        int rank = 0;
        for (int i = 0; i < active; i++) rank += score[i] < score[k] || (score[i] == score[k] && i < k);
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

__global__ void EmitJobs(Work w, int phase) {
    int i = threadIdx.x;
    __shared__ int total;
    if (!i) total = 0;
    __syncthreads();
    int slot = w.sorted[2 * Experts + i] - phase * Experts;
    if ((unsigned)slot < Experts && w.sorted[Experts + i])
        appendJobs(w.jobs, &total, slot, w.sorted[i], w.sorted[Experts + i]);
    __syncthreads();
    if (!i) *w.numJobs = total;
}

// Swap each 16-byte word in place. Both TP ranks read and write disjoint
// ranges of a single mapped host record; no expert-sized scratch buffer.
__device__ inline void transferExpert(uint4 *dst, uint4 *src, int words, bool swap) {
    for (int off = blockIdx.x * blockDim.x + threadIdx.x; off < words; off += gridDim.x * blockDim.x) {
        uint4 incoming = src[off];
        if (swap) src[off] = dst[off];
        dst[off] = incoming;
    }
}

__global__ void FillExperts(Layer l, const int *missing, const int *dest, const int *count, int rank = -1) {
    for (int i = blockIdx.y; i < *count; i += gridDim.y) {
        auto src = reinterpret_cast<uint4 *>(l.backing + missing[i]);
        int slot = dest[i];
        bool swap = slot < l.residentSlots;
        if (!l.localShard.data) {
            transferExpert(reinterpret_cast<uint4 *>(&l.expert(slot)), src, ExpertBytes / sizeof(uint4), swap);
            continue;
        }
        // Plain P2P uses the owner for both halves. With separate
        // loaders each rank touches only its own contiguous region.
        int index = slot * l.expertStride;
        int local = l.localShard.bytes() / sizeof(uint4);
        if (rank != 1)
            transferExpert(reinterpret_cast<uint4 *>(l.localShard.at(index)), src, local, swap);
        if (rank != 0)
            transferExpert(reinterpret_cast<uint4 *>(l.peerShard.at(index)), src + local,
                           l.peerShard.bytes() / sizeof(uint4), swap);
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

    void init(Storage &gpu, int slots, unsigned long long *stats, int base, const int *order = nullptr) {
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

    void pullPlan(int *plan, cudaStream_t s) const {
        int words = 2 * view.slots + 1;
        PullTile<<<(words + 255) / 256, 256, 0, s>>>(plan, missing, words, words);
    }

    void fill(Layer l, dim3 grid, cudaStream_t s) const {
        if (!transport) {
            FillExperts<<<grid, 256, 0, s>>>(l, missing, dest, count);
            return;
        }
        // Share only the replacement plan. Both GPUs fetch their rows
        // directly from the same portable, mapped host expert records.
        auto &tp = *transport;
        int *plan = tp.cachePlan;
        tp.begin(s);
        size_t bytes = size_t(2 * view.slots + 1) * sizeof(int);
        if (tp.nccl)
            tp.exchange(s, {{missing, plan, bytes}});
        else {
            DeviceGuard guard(tp.peer);
            pullPlan(plan, tp.stream);
        }
        FillExperts<<<grid, 256, 0, s>>>(l, missing, dest, count, 0);
        {
            DeviceGuard guard(tp.peer);
            FillExperts<<<grid, 256, 0, tp.stream>>>(l, plan, plan + view.slots, plan + 2 * view.slots, 1);
        }
        tp.finish(s);
    }

    void startFill(TensorParallel &tp, Layer l, cudaStream_t s, dim3 grid) const {
        check(cudaEventRecord(tp.ready, s));
        for (int d = 0; d < 2; ++d) {
            DeviceGuard guard(d ? tp.peer : tp.main);
            auto &lane = tp.transfers[d];
            check(cudaStreamWaitEvent(lane.stream, tp.ready));
            int *plan = d ? tp.cachePlan : missing;
            if (d) pullPlan(plan, lane.stream);
            FillExperts<<<grid, 256, 0, lane.stream>>>(l, plan, plan + view.slots, plan + 2 * view.slots, d);
            check(cudaEventRecord(lane.done, lane.stream));
        }
    }

    void plan(Layer l, int *ids, int n, cudaStream_t s) const {
        require(n > 0 && n <= view.slots, "invalid expert tile");
        if (n == Selected)
            PlanExperts<128, Selected>
                <<<1, 128, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots);
        else
            PlanExperts<256, Experts>
                <<<1, 256, 0, s>>>(view, ids, n, missing, dest, count, hostRow, l.residentSlots);
    }

    // Protect the whole decode or verification tile before either rank
    // replaces a slot. Only expert evaluation waits for both transfers.
    void startDecode(Work w, Layer l, int rows, cudaStream_t s) const {
        plan(l, w.routes, rows * Selected, s);
        startFill(*transport, l, s, dim3(rows == 1 ? 6 : 4, rows * Selected));
    }

    void finishFill(cudaStream_t s) const {
        for (auto &lane : transport->transfers) check(cudaStreamWaitEvent(s, lane.done));
    }

    bool canPipeline(const Layer &l, int n) const {
        // Borrowed slots can disappear between graph replays. Only
        // permanent slots count towards the single-pass guarantee.
        return transport && transport->splitDense && hostRow && l.residentSlots >= Experts / 2 &&
               n * Selected >= 3 * Experts;
    }

    template <class Mixer>
    void pipeline(Work w, Layer l, int n, cudaStream_t s, Mixer mixer) const {
        auto &tp = *transport;
        Partition<<<1, Experts, 0, s>>>(w, n * Selected, view, hostRow, missing, dest, count, l.residentSlots);
        int jobs = maxJobs(n * Selected);
        auto run = [&](int phase) {
            EmitJobs<<<1, Experts, 0, s>>>(w, phase);
            tp.experts<true>(w, l, n, jobs, s, false, phase == 0);
        };
        run(0);
        startFill(tp, l, s, dim3(4));
        mixer();
        run(1);
        finishFill(s);
        run(2);
    }

    void resize(Layer l, int active, cudaStream_t s) const {
        ResizeCache<<<1, Experts, 0, s>>>(view, active, missing, dest, count);
        if (active == Experts) fill(l, dim3(32, Experts), s);
    }

    // The common LRU resolves duplicate requests once and protects every hit.
    // All route IDs have been read into shared memory before slot writeback.
    void ensure(Layer l, int *ids, int n, cudaStream_t s) const {
        if (hostRow) {
            plan(l, ids, n, s);
            // A few CTAs already saturate mapped PCIe transfers. Too many
            // concurrent read/write pairs slow down the in-place exchange.
            fill(l, dim3(n == Selected ? 8 : 4, n), s);
            return;
        }
        bool ok = n == Selected
            ? cuda::EnsureExpertCache<Selected>(view, ids, 0, Experts, n, ids, missing, dest, count, 128, s)
            : cuda::EnsureExpertCache<Experts>(view, ids, 0, Experts, n, ids, missing, dest, count, 256, s);
        require(ok, "invalid expert tile");
        fill(l, dim3(n == Selected ? 128 : 16, n), s);
    }
};

} // namespace fastllm::mistral5
