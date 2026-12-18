#pragma once
#include "tensor_parallel.cuh"
#include "devices/cuda/fastllm-cuda-expert-cache.cuh"

namespace fastllm::mistral5 {

__global__ void SetSpan(int *span, int n) {
    span[0] = 0;
    span[1] = n;
}

// Resolve misses on the same stream as the consumer, including graph replay.
__global__ void FillExperts(Layer l, const int *missing, const int *dest, const int *count, int rank = -1) {
    int i = blockIdx.y;
    if (i >= *count) return;
    auto src = reinterpret_cast<const uint4 *>(l.backing + missing[i]);
    if (l.localShard) {
        int index = dest[i] * l.expertStride;
        auto local = reinterpret_cast<uint4 *>(l.localShard + index);
        auto peer = reinterpret_cast<uint4 *>(l.peerShard + index);
        constexpr int size = sizeof(Shard) / sizeof(uint4);
        for (int off = blockIdx.x * blockDim.x + threadIdx.x; off < size; off += gridDim.x * blockDim.x) {
            if (rank != 1) local[off] = src[off];
            if (rank != 0) peer[off] = src[size + off];
        }
        return;
    }
    auto dst = reinterpret_cast<uint4 *>(&l.expert(dest[i]));
    for (int off = blockIdx.x * blockDim.x + threadIdx.x; off < ExpertBytes / sizeof(uint4);
         off += gridDim.x * blockDim.x) dst[off] = src[off];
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

struct Cache {
    cuda::ExpertCacheView view{};
    int *missing = nullptr, *dest = nullptr, *count = nullptr;

    void init(Storage &gpu, int slots, unsigned long long *stats) {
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
    }

    TensorParallel *transport = nullptr;

    void fill(Layer l, dim3 grid, cudaStream_t s) const {
        if (!transport) {
            FillExperts<<<grid, 256, 0, s>>>(l, missing, dest, count);
            return;
        }
        // Share only the replacement plan. Both GPUs fetch their half
        // directly from the same portable, mapped host expert records.
        auto &tp = *transport;
        int *plan = tp.cachePlan;
        tp.begin(s);
        tp.exchange(s, {{missing, plan, size_t(2 * view.slots + 1) * sizeof(int)}});
        FillExperts<<<grid, 256, 0, s>>>(l, missing, dest, count, 0);
        {
            DeviceGuard guard(tp.peer);
            FillExperts<<<grid, 256, 0, tp.stream>>>(l, plan, plan + view.slots, plan + 2 * view.slots, 1);
        }
        tp.finish(s);
    }

    void resize(Layer l, int active, cudaStream_t s) const {
        ResizeCache<<<1, Experts, 0, s>>>(view, active, missing, dest, count);
        if (active == Experts) fill(l, dim3(32, Experts), s);
    }

    // The common LRU resolves duplicate requests once and protects every hit.
    // All route IDs have been read into shared memory before slot writeback.
    void ensure(Layer l, int *ids, int n, cudaStream_t s) const {
        bool ok = n == Selected
            ? cuda::EnsureExpertCache<Selected>(view, ids, 0, Experts, n, ids, missing, dest, count, 128, s)
            : cuda::EnsureExpertCache<Experts>(view, ids, 0, Experts, n, ids, missing, dest, count, 256, s);
        require(ok, "invalid expert tile");
        fill(l, dim3(n == Selected ? 128 : 16, n), s);
    }
};

} // namespace fastllm::mistral5
