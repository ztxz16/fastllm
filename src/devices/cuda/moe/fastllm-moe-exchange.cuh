#pragma once

// Included after OffloadGroup. The cache has exactly one serial producer.
// LRU has already assigned distinct destinations and protected all hits.
// Keep the OLD owners separately until all CTAs finish moving the payload.
struct ExchangeView {
    int32_t *homes = nullptr, *owners = nullptr;
    int exclusive = 0;
    // One device counter follows the exclusive owners. A cache serializes
    // foreground refills and graph-tail promotions, even across streams.
    __host__ __device__ unsigned *Arrivals() const {
        return reinterpret_cast<unsigned *>(owners + exclusive);
    }
};

__device__ __forceinline__ void CommitExpertExchange(ExchangeView view, int base, const int32_t *experts,
                                                     const int32_t *slots, const int32_t *count) {
    int i = threadIdx.x;
    if (i >= *count || slots[i] >= view.exclusive) return;
    int slot = slots[i], key = base + experts[i], victim = view.owners[slot];
    view.homes[victim] = view.homes[key];
    view.homes[key] = ~slot;
    view.owners[slot] = key;
}

// A prompt runs all its rows in one layer before advancing to the next.
// Save just the suffix covered by the decode reuse window. The cache step
// identifies which layers actually belong to the same pass.
struct ExpertExchange {
    int device, topk, limit;
    bool numa, seeded = false, active = false, discard = false;
    fastllm::MoeExchangePlan plan;
    fastllm::MoeExchangeLoad *load = nullptr; // valid only until Seed commits
    ExchangeView view;
    std::vector<fastllm::Data *> tensors;
    std::unordered_set<const fastllm::Data *> managed;
    std::vector<std::unique_ptr<uint8_t[]>> payloads;

    ExpertExchange(int d, int k, int n, bool placement)
        : device(d), topk(k), limit(n), numa(placement) {}
    ~ExpertExchange() {
        if (view.homes) cudaFree(view.homes);
        if (view.owners) cudaFree(view.owners);
    }

    bool Plan(const OffloadGroup &group, DeviceCache &cache) {
        if (cache.slotOffsets || !group.layerLayouts.empty() ||
            !plan.Init(int(group.tableKeys.size()), group.layout.experts, cache.slots, topk, limit))
            return false;
        view.exclusive = int(plan.owners.size());
        if (load && (load->plan.homes != plan.homes || load->plan.owners != plan.owners)) return false;
        payloads.resize(tensors.size());
#ifdef USE_NUMAS
        if (numa) {
            for (size_t i = 0; i < tensors.size(); ++i) {
                if (plan.homes[i/2] >= 0 && !fastllm::PlaceMoeExchangePages(
                        tensors[i]->cpuData, tensors[i]->GetBytes())) return false;
            }
        }
#endif
        return true;
    }

    // Free the verified GPU seeds BEFORE asking the OS for its pinning budget.
    // Until every copy is complete Data still owns the full source. Afterwards
    // Restore can recover the seeds if even one remaining mapping fails.
    bool Seed(const OffloadGroup &group, DeviceCache &cache) {
        const auto &l = group.layout;
        const size_t keyBytes = plan.homes.size() * sizeof(int32_t);
        const size_t slotBytes = plan.owners.size() * sizeof(int32_t);
        std::vector<int32_t> slots(plan.homes.size(), -1);
        if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
            cudaMalloc(&view.homes, keyBytes) != cudaSuccess ||
            cudaMalloc(&view.owners, slotBytes + sizeof(unsigned)) != cudaSuccess ||
            cudaMemset(view.Arrivals(), 0, sizeof(unsigned)) != cudaSuccess) return false;
        for (int slot = 0; slot < view.exclusive; ++slot) {
            int key = plan.owners[slot];
            auto *dst = cache.records + size_t(slot) * l.recordStride;
            const auto &gate = *tensors[2 * key], &down = *tensors[2 * key + 1];
            const float scales[3] = {gate.scales[0], gate.scales[1], down.scales[0]};
            if ((gate.cpuData && cudaMemcpy(dst, gate.cpuData, l.gateBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (down.cpuData && cudaMemcpy(dst + l.downOffset, down.cpuData, l.downBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                cudaMemcpy(dst + l.scalesOffset, scales, sizeof(scales), cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
            slots[key] = slot;
        }
        if (cudaMemcpy(view.homes, plan.homes.data(), keyBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(view.owners, plan.owners.data(), slotBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(cache.slotKeys, plan.owners.data(), slotBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(cache.keyToSlot, slots.data(), keyBytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
        if (cache.hostKeyToSlot) std::copy(slots.begin(), slots.end(), cache.hostKeyToSlot);
        if (load) {
            cache.borrowedRecords = false;
            load->records = nullptr;
            load->offsets.clear();
            load->disabled = true;
            load = nullptr;
        }
        for (int key : plan.owners) {
            for (int part : {0, 1}) {
                auto *w = tensors[2 * size_t(key) + part];
                delete[] w->cpuData;
                w->cpuData = nullptr;
            }
        }
        seeded = true;
        return true;
    }

    void Publish(const OffloadGroup &group, const DeviceCache &cache) {
        const auto &l = group.layout;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (plan.homes[i/2] < 0) continue;
            payloads[i].reset(tensors[i]->cpuData);
            tensors[i]->cpuData = nullptr;
        }
        active = true;
        std::fprintf(stderr, "[Fastllm] Expert exchange cuda:%d: %d exclusive, %d replaceable, "
            "%zu %s homes, released %.2f MiB of host payload.\n", device, view.exclusive,
            cache.slots - view.exclusive, plan.homes.size() - view.exclusive,
            numa ? "NUMA" : "CPU", double(view.exclusive) * (l.gateBytes + l.downBytes) / (1u << 20));
    }

    // Explicit cache release can be followed by CPU reuse. Model destruction
    // instead drops the pool without allocating the missing host payloads.
    void Restore(const OffloadGroup &group, const DeviceCache &cache) {
        if (!seeded || discard) return;
        std::vector<int32_t> homes(plan.homes.size()), owners(plan.owners.size());
        checkCudaErrors("expert exchange homes", cudaMemcpy(homes.data(), view.homes,
            homes.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        checkCudaErrors("expert exchange owners", cudaMemcpy(owners.data(), view.owners,
            owners.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (!plan.Valid(homes, owners)) throw std::runtime_error("Invalid expert exchange ownership");
        std::vector<std::unique_ptr<uint8_t[]>> restored(tensors.size());
        const auto &l = group.layout;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const int home = homes[i/2];
            if (home >= 0) continue;
            auto *w = tensors[i];
            restored[i].reset(new uint8_t[std::max<uint64_t>(w->expansionBytes, w->GetBytes())]);
            auto *src = cache.records + size_t(~home) * l.recordStride + (i % 2 ? l.downOffset : 0);
            checkCudaErrors("restore GPU-only expert", cudaMemcpy(restored[i].get(), src,
                w->GetBytes(), cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            int home = homes[i/2];
            if (home < 0) tensors[i]->cpuData = restored[i].release();
            else if (active) tensors[i]->cpuData = payloads[2 * size_t(home) + i%2].release();
        }
        seeded = active = false;
    }
};
