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
    for (int i = threadIdx.x; i < *count; i += blockDim.x) {
        const int slot = slots[i];
        if (slot >= view.exclusive) continue;
        const int key = base + experts[i], victim = view.owners[slot];
        if (view.homes[key] < 0) continue;
        view.homes[victim] = view.homes[key];
        view.homes[key] = ~slot;
        view.owners[slot] = key;
    }
}

// A prompt runs all its rows in one layer before advancing to the next.
// Save just the suffix covered by the decode reuse window. The cache step
// identifies which layers actually belong to the same pass.
struct NVFP4PromptTable {
    static constexpr int window = sizeof(fastllm::NVFP4Reuse::Mask) * 8;
    unsigned long long end;
    int rows;
    int32_t ids[window * kMaxTopK];
};

__global__ void RecordNVFP4Prompt(NVFP4PromptTable *table, unsigned long long *step,
                                  const int32_t *ids, int rows, int topk, bool borrowed) {
    if (!threadIdx.x) {
        // Borrowed grouped weights bypass the per-row LRU update. Advance
        // its token clock here so all layers agree on the prompt suffix.
        if (borrowed) *step += rows;
        table->end = *step;
        table->rows = rows;
    }
    const int n = min(rows, NVFP4PromptTable::window) * topk;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        table->ids[i] = ids[size_t(rows) * topk - n + i];
}

__global__ void SeedNVFP4Reuse(const NVFP4PromptTable *prompt, fastllm::NVFP4Reuse *history,
                               int layers, int experts, int topk) {
    const int layer = blockIdx.x, first = blockIdx.y * blockDim.x;
    const auto &table = prompt[layer], &last = prompt[layers - 1];
    const int rows = last.rows;
    if (table.rows != rows || last.end - table.end != size_t(layers - 1 - layer) * rows) return;
    __shared__ unsigned long long touches[256];
    const int lane = threadIdx.x;
    touches[lane] = 0;
    __syncthreads();
    const int n = min(rows, NVFP4PromptTable::window);
    for (int i = lane; i < n * topk; i += blockDim.x) {
        const unsigned expert = unsigned(table.ids[i]) - unsigned(first);
        if (expert < blockDim.x) atomicOr(touches + expert, 1ull << (n - 1 - i / topk));
    }
    __syncthreads();
    if (first + lane >= experts || !touches[lane]) return;
    auto &key = history[layer * experts + first + lane];
    const auto epoch = fastllm::NVFP4Reuse::Sweep(last.end, layers);
    key = {epoch, key.Recent(epoch) | touches[lane]};
}

bool HostExchangeProjectionSupported(const fastllm::Data &weight) {
    using namespace fastllm;
    return weight.dataType == FLOAT16 || weight.dataType == FP8_E4M3 ||
           (weight.dataType == DATA_GGUF_FORMAT && ggml_type_to_float(static_cast<ggml_type>(weight.ggmlType)));
}

struct ExpertExchange {
    int device, topk, limit;
    bool numa, seeded = false, active = false, discard = false;
    fastllm::MoeExchangePlan plan;
    fastllm::MoeExchangeLoad *load = nullptr; // valid only until Seed commits
    ExchangeView view;
    fastllm::NVFP4Reuse *history = nullptr;
    NVFP4PromptTable *prompt = nullptr;
    unsigned long long *step = nullptr;
    std::vector<fastllm::Data *> tensors;
    std::vector<const fastllm::Data *> managed;
    fastllm::cuda::MappedHostBuffer prefillHost;
    size_t prefillBytes = 0;
    bool prefillChecked = false;
    int prefillArch = 0;
    double prefillCpuUnitUs = 0, prefillGpuResUnitUs = 0, prefillGpuStageUnitUs = 0;
    double prefillCpuOverheadUs = 75.0, prefillSuffixUs = 190.0;
    int prefillCpuSamples = 0, prefillGpuResSamples = 0, prefillGpuStageSamples = 0, prefillSuffixSamples = 0;
    bool prefillPendingTiming = false;
    bool prefillPendingHasRes = false, prefillPendingHasStage = false, prefillPendingHasSuffix = false;
    double prefillPendingResUnits = 0.0, prefillPendingStageUnits = 0.0;
    int prefillNumaNodes = 0;
    std::vector<std::vector<int>> prefillNumaWorkers;
    cudaStream_t prefillCopyStream = nullptr, prefillD2hStream = nullptr;
    cudaEvent_t prefillStart = nullptr, prefillEnd = nullptr, prefillSuffixEnd = nullptr;
    cudaEvent_t prefillInputReady = nullptr, prefillMetaDone = nullptr, prefillInputDone = nullptr;
    cudaEvent_t prefillResEnd = nullptr;
    cudaEvent_t prefillStageReady[4]{}, prefillComputeDone[4]{};
    std::vector<std::unique_ptr<uint8_t[]>> payloads;
    std::vector<fastllm::Data> prefillViews;
    std::vector<fastllm::Data *> prefillWeights;
    std::vector<int> prefillHomes;
    struct CanonicalCost { double cpu = 0, gpu = 0; };
    CanonicalCost bulkCost, verifyCost;

    ExpertExchange(int d, int k, int n, bool placement)
        : device(d), topk(k), limit(n), numa(placement) {}
    ~ExpertExchange() {
        int prev = -1;
        cudaGetDevice(&prev);
        if (device >= 0) cudaSetDevice(device);
        if (prefillPendingTiming || prefillCopyStream || prefillD2hStream) {
            cudaStreamSynchronize(cudaStreamPerThread);
            prefillPendingTiming = false;
        }
        if (prefillCopyStream) {
            cudaStreamSynchronize(prefillCopyStream);
            cudaStreamDestroy(prefillCopyStream);
        }
        if (prefillD2hStream) {
            cudaStreamSynchronize(prefillD2hStream);
            cudaStreamDestroy(prefillD2hStream);
        }
        for (int i = 0; i < 4; ++i) {
            if (prefillStageReady[i]) cudaEventDestroy(prefillStageReady[i]);
            if (prefillComputeDone[i]) cudaEventDestroy(prefillComputeDone[i]);
        }
        if (prefillResEnd) cudaEventDestroy(prefillResEnd);
        if (prefillInputReady) cudaEventDestroy(prefillInputReady);
        if (prefillMetaDone) cudaEventDestroy(prefillMetaDone);
        if (prefillInputDone) cudaEventDestroy(prefillInputDone);
        if (prefillStart) cudaEventDestroy(prefillStart);
        if (prefillEnd) cudaEventDestroy(prefillEnd);
        if (prefillSuffixEnd) cudaEventDestroy(prefillSuffixEnd);
        if (history) cudaFree(history);
        if (view.homes) cudaFree(view.homes);
        if (view.owners) cudaFree(view.owners);
        if (prev >= 0) cudaSetDevice(prev);
    }

    void ObservePrompt(int table, const int32_t *ids, int rows, int experts, int layers, bool borrowed = false) const {
        RecordNVFP4Prompt<<<1, 256, 0, cudaStreamPerThread>>>(prompt + table, step, ids, rows, topk, borrowed);
        checkCudaErrors("NVFP4 prompt routes", cudaGetLastError());
        if (table + 1 != layers) return;
        const dim3 grid(layers, (experts + 255) / 256);
        SeedNVFP4Reuse<<<grid, 256, 0, cudaStreamPerThread>>>(prompt, history, layers, experts, topk);
        checkCudaErrors("NVFP4 prompt history", cudaGetLastError());
    }

    bool Plan(const OffloadGroup &group, DeviceCache &cache) {
        if (cache.slotOffsets ||
            !plan.Init(int(group.tableKeys.size()), group.layout.experts, cache.slots, topk, limit))
            return false;
        view.exclusive = int(plan.owners.size());
        if (load && (load->plan.homes != plan.homes || load->plan.owners != plan.owners)) return false;
        payloads.resize(tensors.size());
#ifdef USE_NUMAS
        if (numa) {
            const int nodes = fastllm::GetNumasMoeShardCount();
            prefillNumaNodes = nodes;
            for (size_t i = 0; i < tensors.size(); ++i) {
                const int home = plan.homes[i/2];
                if (home >= 0 && !fastllm::PlaceMoeExchangePages(
                        tensors[i]->cpuData, tensors[i]->GetBytes(),
                        nodes > 0 ? home % nodes : -1)) return false;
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
        InitHistory(group, cache);
        for (int slot = 0; slot < view.exclusive; ++slot) {
            int key = plan.owners[slot];
            auto *dst = cache.records + size_t(slot) * l.recordStride;
            const auto &gate = *tensors[2 * key], &down = *tensors[2 * key + 1];

            if ((gate.cpuData && cudaMemcpy(dst, gate.cpuData, l.gateBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (down.cpuData && cudaMemcpy(dst + l.downOffset, down.cpuData, l.downBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (l.gateScaleBytes && cudaMemcpy(dst + l.scalesOffset, gate.scales.data(), l.gateScaleBytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
                (l.downScaleBytes && cudaMemcpy(dst + l.scalesOffset + l.gateScaleBytes, down.scales.data(), l.downScaleBytes, cudaMemcpyHostToDevice) != cudaSuccess))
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
#ifdef __GLIBC__
        // Large GGUF matrices may be allocated in separate heap arenas.
        // Return freed seed pages before sizing the remaining CPU mappings.
        if (l.weightType == fastllm::DATA_GGUF_FORMAT && view.exclusive) malloc_trim(0);
#endif
        seeded = true;
        return true;
    }

    void InitHistory(const OffloadGroup &group, const DeviceCache &cache) {
        // Prefill may precede graph construction. Keep this optional state
        // with the exchange so captured and eager calls see the same history.
        if (topk > 1 && cache.slots >= 2 * topk && NVFP4CpuSplitEnabled()) {
            const size_t bytes = group.totalRecords * sizeof(*history) + group.tableKeys.size() * sizeof(*prompt);
            if (cudaMalloc(&history, bytes) == cudaSuccess &&
                cudaMemsetAsync(history, 0, bytes, cudaStreamPerThread) == cudaSuccess) {
                prompt = reinterpret_cast<NVFP4PromptTable *>(history + group.totalRecords);
                step = cache.step;
            } else {
                cudaGetLastError();
                if (history) cudaFree(history);
                history = nullptr;
            }
        }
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
        if (prefillPendingTiming) {
            cudaStreamSynchronize(cudaStreamPerThread);
            prefillPendingTiming = false;
        }
        if (cache.admissionDone) {
            checkCudaErrors("expert exchange admission sync", cudaEventSynchronize(cache.admissionDone));
        }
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
