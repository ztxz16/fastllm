#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"

// A KV pool is backed in full. Its low page IDs have a second mapping at
// the end of the expert allocation. KV takes pages from high IDs downwards.
// Interleave equal-size blocks across layers so one growing layer revokes
// one round, not the entire cache. Ownership changes only at a stream fence.
namespace {
using ExpertStorage = fastllm::cuda::MoeCacheStorage;
using SlotSpan = fastllm::cuda::CacheSlotSpan;

struct ElasticExpertCache {
    OffloadGroup &group;
    DeviceCache &cache;
    struct Partition {
        int begin, minimum, maximum;
        size_t stride;
    };
    std::vector<Partition> parts;
    std::vector<size_t> freeBlocks;
    size_t roundBytes = 0, rounds = 0, live = 0, fixedBytes = 0;
    ElasticExpertCache(OffloadGroup &group, DeviceCache &cache)
        : group(group), cache(cache), fixedBytes(cache.recordBytes) {}

    // The model's CPU tensors stay untouched. Only the complete-cache
    // view may use a resident backend's in-place layout.
    using Table = std::vector<fastllm::Data *>;
    uint64_t generation = 0;
    std::vector<Table> tables;
    std::vector<std::unique_ptr<fastllm::Data>> views;
    std::vector<ggml_tensor> descriptors;
    bool complete = false;

    bool SupportsResidentView() const {
        const auto &layout = group.layout;
        const int owned = cache.OwnedExperts(layout.experts);
        if (group.tensorParallelRequested || !group.expertDevices.empty() ||
            layout.deepSeekV41 || layout.glm5 || layout.swigluLimit != 0 ||
            !owned || size_t(cache.LiveCount()) < group.tableKeys.size() * owned) return false;
        // Borrowed NVFP4 records have no dense Linear fallback. Unsupported
        // shapes may still borrow KV pages for the ordinary hybrid cache.
        if (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3)
            return layout.gateBlockK == 1 && layout.downBlockK == 1 &&
                layout.gateBlockM == 16 && layout.downBlockM == 16 &&
                fastllm::cuda::nvfp4_tma_moe::SupportsResident(cache.device, layout.hidden, layout.inter, owned);
        return layout.weightType == fastllm::DATA_GGUF_FORMAT ||
               layout.weightType == fastllm::FP8_E4M3_BLOCK_128 ||
               layout.weightType == fastllm::FP8_E4M3;
    }

    ~ElasticExpertCache() { ClearViews(); }

    void ClearViews() {
        generation = 0;
        for (auto &table : tables) {
            if (table.size() <= 2 || !table[2]) continue;
            const auto type = table[2]->dataType;
            if (type == fastllm::FP8_E4M3 || type == fastllm::FP8_E4M3_BLOCK_128 || type == fastllm::FP8_E4M3_MARLIN)
                fastllm::ReleaseCudaIndexedMoeWeights(table.data());
        }
        tables.clear();
        // NVFP4 Data destructors retire the non-owning backend entries.
        views.clear();
        descriptors.clear();
    }

    void RetireViews() {
        if (tables.empty()) return;
        ClearViews();
        // Native NVFP4 readers leave codes, scales and slot ownership intact.
        if (group.layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3) return;
        // Some GPU kernels transform weights in place. Restore only live
        // slots, once on the full -> partial transition. Original NUMA
        // buffers are authoritative and no second GPU model is retained.
        std::vector<fastllm::MoeFrequencyPolicy::Admission> restore;
        for (int key = 0; key < int(group.totalRecords); ++key) {
            const int slot = cache.hostKeyToSlot[key];
            if (slot >= 0 && slot < cache.LiveEnd(cache.layerSlots[key / group.layout.experts]))
                restore.push_back({key, slot});
        }
        if (!restore.empty()) {
            UploadCacheAdmissions(group, cache, restore, nullptr);
            checkCudaErrors("elastic expert restore", cudaEventSynchronize(cache.admissionDone));
        }
        cache.frequencyResidencyDirty = true;
    }

    bool BindViews(const std::vector<Table *> &sources, int topk) {
        const bool nvfp4 = group.layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3;
        if (nvfp4 && topk != 8) return false;
        if (generation) return true;
        if (!complete || !CacheStorageAvailable(cache)) return false;
        // While a peer was short on slots the ordinary shared-table
        // prefill path could evict some of this rank's experts. Reconcile
        // once on re-entry, before changing any record layout in place.
        if (cache.prefillOwnerCount > 1) {
            WaitCacheAdmission(cache);
            checkCudaErrors("resident expert re-entry", cudaStreamSynchronize(cudaStreamPerThread));
            FillCompleteRank();
            if (!complete) return false;
        }
        const bool native = NativeStandardGGUFRecords(group);
        if (native) {
            auto &tmp = cache.frequencyUpload;
            if (tmp.expansionBytes < group.layout.recordStride) {
                tmp.dataType = fastllm::INT8;
                tmp.Resize({int(group.layout.recordStride)});
                tmp.ToDevice(fastllm::CUDA, {cache.device}, false);
                tmp.Allocate(false);
            }
        }
        tables.resize(sources.size());
        if (group.layout.weightType == fastllm::DATA_GGUF_FORMAT)
            descriptors.resize(2 * sources.size());
        const auto stream = cudaStreamPerThread;
        for (int t = 0; t < int(sources.size()); ++t) {
            const auto &l = group.LayerLayout(t);
            auto &table = tables[t];
            // Shared TP tables use global keys in the cache, but only the
            // local expert pairs are exposed to ordinary GPU kernels.
            table.resize(2 * (cache.OwnedExperts(l.experts) + 1));
            for (int e = cache.prefillOwnerRank; e < l.experts; e += cache.prefillOwnerCount) {
                const int slot = cache.hostKeyToSlot[t*l.experts + e];
                if (slot < 0 || slot >= cache.slots) { complete = false; RetireViews(); return false; }
                auto *record = cache.records + cache.hostSlotOffsets[slot];
                if (nvfp4 && cache.hostSlotOffsets[slot] != size_t(slot) * l.recordStride) {
                    RetireViews();
                    return false;
                }
                if (native) {
                    auto *raw = static_cast<uint8_t *>(cache.frequencyUpload.cudaData);
                    checkCudaErrors("elastic packed source", cudaMemcpyAsync(raw, record,
                        l.recordStride, cudaMemcpyDeviceToDevice, stream));
                    checkCudaErrors("elastic canonical expert", fastllm_gguf_restore::CopyRecords(
                        group.ggufSources[t], nullptr, record, stream, nullptr, nullptr, nullptr,
                        nullptr, 0, nullptr, -1, raw));
                }
                for (int part = 0; part < 2; ++part) {
                    const int at = 2*(e+1) + part;
                    const auto &src = *(*sources[t])[at];
                    const bool gguf = l.weightType == fastllm::DATA_GGUF_FORMAT;
                    auto v = std::make_unique<fastllm::Data>(gguf ? src.dataType : l.weightType);
                    v->isModelWeight = true;
                    v->dataDevice = fastllm::CUDA;
                    v->dataDeviceIds = {cache.device};
                    v->cudaData = record + (part ? l.downOffset : 0);
                    v->cudaDataBorrowed = true;
                    v->blockK = part ? l.downBlockK : l.gateBlockK;
                    v->blockM = part ? l.downBlockM : l.gateBlockM;
                    if (v->dataType == fastllm::DATA_GGUF_FORMAT) {
                        v->isGGUFData = true;
                        v->ggmlType = part ? l.downGgmlType : l.gateGgmlType;
                        v->ggmlTensor = &descriptors[2*t + part];
                        v->disableGGUFRepack = true;
                        v->forceGGUFFp32Dequant = src.forceGGUFFp32Dequant;
                    }
                    v->Resize(src.dims);
                    v->expansionSize = v->Count(0);
                    v->expansionBytes = part ? l.downBytes : l.gateBytes;
                    if (l.weightType == fastllm::FP8_E4M3) {
                        const size_t scales = part ? l.downScaleBytes : l.gateScaleBytes;
                        const size_t offset = part ? l.gateScaleBytes : 0;
                        if (group.hostRecords) {
                            const auto *host = group.hostRecords + group.layerHostOffsets[t];
                            host += group.sharedLayout.shards ? e * group.sharedLayout.auxiliaryBytes
                                                             : e * l.recordStride + l.scalesOffset;
                            v->scales.resize(scales / sizeof(float));
                            std::memcpy(v->scales.data(), host + offset, scales);
                        } else {
                            v->scales = src.scales;
                        }
                        v->extraCudaData = {record + l.scalesOffset + offset, nullptr};
                    }
                    if (v->GetBytes() != v->expansionBytes) { RetireViews(); return false; }
                    table[2 * (e / cache.prefillOwnerCount + 1) + part] = v.get();
                    views.push_back(std::move(v));
                }
            }
            if (nvfp4) {
                // Admissions publish both the records and the GPU slot map.
                // KV reclamation fences readers before invalidating either.
                const auto *gate = cache.records, *down = gate + l.downOffset;
                const auto *globals = reinterpret_cast<const float *>(gate + l.scalesOffset);
                const int *slots = cache.keyToSlot + t * l.experts + cache.prefillOwnerRank;
                if (!fastllm::cuda::nvfp4_tma_moe::BindResident(*table[2], {
                        gate, gate + fastllm::GetNVFP4WeightBytes(2 * l.inter, l.hidden), globals, globals + 1,
                        down, down + fastllm::GetNVFP4WeightBytes(l.hidden, l.inter), globals + 2,
                        cache.OwnedExperts(l.experts), l.hidden, l.inter,
                        {slots, l.recordStride, cache.slots, cache.prefillOwnerCount}})) {
                    RetireViews();
                    return false;
                }
            }
            if (table[2]->dataType == fastllm::DATA_GGUF_FORMAT &&
                !FastllmCudaPrepareResidentGGUF(table.data(), table.size(), topk)) {
                RetireViews();
                return false;
            }
        }
        checkCudaErrors("elastic resident views", cudaStreamSynchronize(stream));
        static std::atomic<uint64_t> serial{0};
        generation = ++serial;
        std::fprintf(stderr, "[Fastllm] Elastic KV cuda:%d: %zu resident expert tables, %d slots.\n",
                     cache.device, tables.size(), cache.slots);
        return true;
    }

    // Seed only a complete rank. Partial caches must still choose their
    // residents by demand. Preserve all hits when pages are lent again.
    void FillCompleteRank() {
        complete = false;
        if (!SupportsResidentView() || !CacheStorageAvailable(cache) || cache.LiveCount() != cache.slots) return;
        const int experts = group.layout.experts;
        std::vector<bool> used(cache.slots);
        for (size_t key = 0; key < group.totalRecords; ++key) {
            const int slot = cache.hostKeyToSlot[key];
            if (slot < 0) continue;
            // Warmup may admit experts before EP ownership is known. The
            // assignment restarts at each layer even for uneven shards.
            const auto span = cache.layerSlots[key / experts];
            if ((key % experts) % cache.prefillOwnerCount != size_t(cache.prefillOwnerRank) ||
                slot < span.begin || slot >= span.begin + span.count || used[slot]) {
                ResetEpResidency(cache);
                ResetWarmupSlots(cache, group.totalRecords, cache.slots);
                cache.frequencyResidencyDirty = true;
                std::fill(used.begin(), used.end(), false);
                break;
            }
            used[slot] = true;
        }
        std::vector<fastllm::MoeFrequencyPolicy::Admission> pending;
        std::map<int, int> cursor;
        for (int table = 0; table < int(cache.layerSlots.size()); ++table) {
            const auto span = cache.layerSlots[table];
            if (!span.count) continue;
            int &i = cursor[span.begin];
            for (int e = cache.prefillOwnerRank; e < experts; e += cache.prefillOwnerCount) {
                const int key = table * experts + e;
                if (cache.hostKeyToSlot[key] >= 0) continue;
                while (i < span.count && used[span.begin + i]) ++i;
                if (i == span.count) return;
                pending.push_back({key, span.begin + i++});
            }
        }
        if (!pending.empty()) {
            UploadCacheAdmissions(group, cache, pending, nullptr);
            checkCudaErrors("elastic expert preload", cudaEventSynchronize(cache.admissionDone));
            cache.frequencyResidencyDirty = true;
        }
        complete = true;
    }

    void Resize(size_t next) {
        if (next == live) return;
        fastllm::CudaDeviceScope device(std::vector<int>{cache.device});
        // A slot may have been read by a replay, or written on the async
        // admission stream. Do not publish a KV page until both retire.
        checkCudaErrors("elastic KV readers", cudaDeviceSynchronize());
        ResetEpResidency(cache);
        // The VMM allocation is rounded up. With no loan, respect the
        // original budget even if its alignment padding fits more records.
        const size_t limit = next ? std::min(cache.storage->Mapped(),
            cache.storage->Committed() + next * roundBytes) : fixedBytes;
        cache.activeBytes = fixedBytes;
        cache.activeSlots = 0;
        for (const auto &p : parts) {
            const auto first = cache.hostSlotOffsets.begin() + p.begin + p.minimum;
            const auto last = cache.hostSlotOffsets.begin() + p.begin + p.maximum;
            const int end = int(std::upper_bound(first, last, limit - p.stride) -
                                cache.hostSlotOffsets.begin());
            auto &activeEnd = cache.activeEnds.at(p.begin);
            const int old = activeEnd;
            if (end < old) {
                const int n = old - end;
                InvalidateWorkspaceSlots<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    end, n, cache.slotKeys, cache.keyToSlot, cache.mappedKeyToSlot);
                checkCudaErrors("elastic KV eviction", cudaGetLastError());
                checkCudaErrors("elastic KV ages", cudaMemsetAsync(cache.lastUsed + end, 0,
                    n * sizeof(unsigned long long), cudaStreamPerThread));
            }
            if (cache.frequency) {
                for (int i = std::min(old, end); i < std::max(old, end); ++i)
                    cache.frequency->SetSlotAvailable(i, end > old);
            }
            activeEnd = end;
            cache.activeSlots += end - p.begin;
            cache.activeBytes += (end - p.begin - p.minimum) * p.stride;
        }
        cache.PublishSpans();
        if (next < live) {
            complete = false;
            RetireViews();
        } else FillCompleteRank();
        live = next;
    }
};

struct ExpertPageLoan final : fastllm::PagedCacheManager::PageLoan {
    ExpertStorage storage;
    size_t pageBytes = 0, blockBytes = 0, index = 0, free = 0;
    std::weak_ptr<ElasticExpertCache> owner;
    void Reclaim(int page) override {
        size_t blocks = size_t(page) * pageBytes / blockBytes;
        if (blocks >= free) return;
        if (auto state = owner.lock()) {
            std::lock_guard<std::mutex> lock(state->group.mutex);
            if (blocks < state->live) state->Resize(blocks);
            state->freeBlocks[index] = blocks;
        }
        free = blocks;
    }
    void Relend(int pages) override {
        size_t blocks = size_t(pages) * pageBytes / blockBytes;
        if (blocks <= free) return;
        if (auto state = owner.lock()) {
            std::lock_guard<std::mutex> lock(state->group.mutex);
            state->freeBlocks[index] = blocks;
            state->Resize(std::min(state->rounds, *std::min_element(
                state->freeBlocks.begin(), state->freeBlocks.end())));
        }
        free = blocks;
    }
};

constexpr size_t kKvBlock = ExpertStorage::kvBlockBytes;
} // namespace

bool FastllmCudaAllocateMoePages(fastllm::PagedCacheManager &pool) {
    if (pool.dataDeviceIds.size() != 1 || pool.dims.size() != 4 ||
        FastllmCudaGraphIsCapturingFast() || FastllmCudaGraphMemoryPoolActive()) return false;
    uint64_t reserve;
    const int device = pool.dataDeviceIds.front();
    const size_t bytes = pool.GetBytes();
    int current;
    if (pool.dims[0] <= 0 || bytes < 2 * kKvBlock || bytes % pool.dims[0] ||
        !fastllm::GetMoeCudaCacheReserve(device, reserve) || fastllm::HasCudaReservation(device) ||
        cudaGetDevice(&current) != cudaSuccess || current != device) return false;
    auto loan = std::make_unique<ExpertPageLoan>();
    auto ptr = loan->storage.Init(device, bytes, bytes, kKvBlock);
    if (!ptr) return false;
    FastllmCudaMemset0(ptr, bytes);
    loan->pageBytes = bytes / pool.dims[0];
    loan->blockBytes = loan->storage.BlockBytes();
    pool.cudaData = ptr;
    pool.cudaDataBorrowed = true;
    pool.expansionSize = pool.Count(0);
    pool.expansionBytes = bytes;
    pool.pageLoan = std::move(loan);
    return true;
}

namespace {
using ExpertPagePools = std::map<fastllm::PagedCacheManager *, ExpertPageLoan *>;

bool CanBindExpertCache(const OffloadGroup &group, const DeviceCache &cache) {
    return cache.ready && !cache.elastic && CacheStorageAvailable(cache) &&
        cache.layerSlots.size() == group.tableKeys.size();
}

// Fixed and borrowed storage share the same slot validation, backend views
// and generation lifetime. A full rank needs no KV pools or VMM aliases.
bool BindFixedExperts(OffloadGroup &group, DeviceCache &cache) {
    auto state = std::make_shared<ElasticExpertCache>(group, cache);
    if (!state->SupportsResidentView()) return false;
    fastllm::CudaDeviceScope device(std::vector<int>{cache.device});
    checkCudaErrors("resident expert startup fence", cudaDeviceSynchronize());
    state->FillCompleteRank();
    if (!state->complete) return false;
    cache.activeSlots = cache.slots;
    cache.activeBytes = cache.recordBytes;
    cache.fixedLayerSlots = cache.layerSlots;
    for (auto span : cache.layerSlots)
        cache.activeEnds[span.begin] = span.begin + span.count;
    cache.elastic = std::move(state);
    return true;
}

// Preserve each format's original physical offsets. Group the extra records
// by slot ID, but distribute their payload across rounds in proportion to
// layer ownership so that shrinking also works for mixed GGUF layouts.
void BindExpertPages(OffloadGroup &group, DeviceCache &cache, const ExpertPagePools &pools) {
    if (!CanBindExpertCache(group, cache) || !cache.storage || !cache.liveSpans ||
        cache.storage->Mapped() != cache.storage->Committed()) return;
    // A rank may already fit all its experts after warmup. It still
    // participates in the collective choice of resident vs hybrid MoE,
    // even if only its peers need to borrow physical pages.
    const int owned = cache.OwnedExperts(group.layout.experts);
    if (!owned) return;
    if (size_t(cache.slots) >= owned * group.tableKeys.size()) {
        if (cache.prefillOwnerCount > 1) BindFixedExperts(group, cache);
        return;
    }
    if (cache.slots >= cache.metadataSlots) return;
    std::vector<ExpertPageLoan *> loans;
    size_t rounds = SIZE_MAX;
    for (auto [pool, loan] : pools) {
        if (pool->dataDeviceIds.front() != cache.device || !loan->owner.expired() ||
            pool->maxPages != pool->dims[0]) continue;
        const size_t available = size_t(pool->FreePagePrefixLocked()) * loan->pageBytes;
        const size_t block = loan->blockBytes;
        // Leave at least one full block of headroom per pool for KV.
        if (available < 2 * block) continue;
        loan->free = available / block;
        rounds = std::min(rounds, loan->free - 1);
        loans.push_back(loan);
    }
    if (loans.empty()) return;
    fastllm::CudaDeviceScope device(std::vector<int>{cache.device});
    auto state = std::make_shared<ElasticExpertCache>(group, cache);
    struct PartitionPlan {
        int records = 0;
        SlotSpan span;
        size_t stride = 0;
        std::vector<uint64_t> offsets;
    };
    std::map<int, PartitionPlan> plan;
    for (auto span : cache.layerSlots) {
        if (!span.count) continue;
        auto &part = plan[span.begin];
        part.records += owned;
        part.span = span;
    }
    if (plan.empty() || (plan.size() > 1 && !cache.slotOffsets)) return;
    size_t extra = 0;
    for (auto &[id, part] : plan) {
        const int next = id + part.span.count;
        part.offsets.assign(cache.hostSlotOffsets.begin() + id, cache.hostSlotOffsets.begin() + next);
        const size_t end = next == cache.slots ? cache.recordBytes : cache.hostSlotOffsets[next];
        part.stride = end - part.offsets.back();
        if (part.records > part.span.count)
            extra += size_t(part.records - part.span.count) * part.stride;
    }
    if (!extra) return;
    for (auto *loan : loans) state->roundBytes += loan->blockBytes;
    rounds = std::min(rounds, 1 + (extra - 1) / state->roundBytes);
    auto &storage = *cache.storage;
    const size_t required = cache.recordBytes + extra;
    for (; state->rounds < rounds; ++state->rounds) {
        const size_t start = storage.Mapped();
        // The final round can be shorter than the number of pools.
        for (auto *loan : loans) {
            if (!storage.Alias(loan->storage, state->rounds) || storage.Mapped() >= required) break;
        }
        if (storage.Mapped() >= required) {
            ++state->rounds;
            break;
        }
        if (storage.Mapped() - start != state->roundBytes) {
            storage.RollbackAliases(start);
            break;
        }
    }
    if (!state->rounds) return;
    const size_t limit = storage.Mapped();
    size_t used = cache.recordBytes;
    int slots = cache.slots;
    while (slots < cache.metadataSlots) {
        PartitionPlan *best = nullptr;
        for (auto &[id, part] : plan) {
            if (part.offsets.size() >= size_t(part.records) || part.stride > limit - used) continue;
            if (!best || part.offsets.size() * best->records < best->offsets.size() * part.records)
                best = &part;
        }
        if (!best) break;
        best->offsets.push_back(used);
        used += best->stride;
        ++slots;
    }
    if (slots == cache.slots) {
        storage.RollbackAliases(storage.Committed());
        return;
    }
    checkCudaErrors("elastic cache startup fence", cudaDeviceSynchronize());
    std::vector<uint64_t> positions;
    positions.reserve(slots);
    for (auto &[id, part] : plan) {
        const int begin = int(positions.size()), count = int(part.offsets.size());
        state->parts.push_back({begin, part.span.count, count, part.stride});
        cache.activeEnds.emplace(begin, begin + part.span.count);
        part.span = {begin, count};
        positions.insert(positions.end(), part.offsets.begin(), part.offsets.end());
    }
    if (plan.size() > 1) ResetWarmupSlots(cache, group.totalRecords, slots);
    if (cache.slotOffsets) checkCudaErrors("elastic offsets", cudaMemcpy(cache.slotOffsets,
        positions.data(), slots * sizeof(uint64_t), cudaMemcpyHostToDevice));
    cache.fixedLayerSlots = cache.layerSlots;
    for (size_t i = 0; i < cache.layerSlots.size(); ++i) {
        auto &span = cache.layerSlots[i];
        if (!span.count) { span.begin = slots; continue; }
        span = plan.at(span.begin).span;
        cache.fixedLayerSlots[i].begin = span.begin;
    }
    cache.slots = slots;
    cache.recordBytes = used;
    cache.hostSlotOffsets = std::move(positions);
    cache.frequency.reset();
    cache.frequencyResidencyDirty = true;
    cache.decode.reset();
    for (auto *loan : loans) {
        loan->owner = state;
        loan->index = state->freeBlocks.size();
        state->freeBlocks.push_back(loan->free);
    }
    cache.elastic = state;
    state->Resize(state->rounds);
    std::fprintf(stderr, "[Fastllm] Elastic KV cuda:%d: %zu pools, %zu rounds, %.1f -> %.1f MiB expert cache (%d slots).\n",
        cache.device, loans.size(), state->rounds, state->fixedBytes / 1048576., used / 1048576., slots);
}
} // namespace

void FastllmCudaShareMoePages(const fastllm::WeightMap &weights,
                             const std::vector<fastllm::PagedCacheManager *> &pools) {
    // A page claim takes pageIndexLocker before the expert group lock.
    // Bind under the same ordering, before the scheduler starts serving.
    ExpertPagePools unique;
    for (auto *pool : pools) {
        if (!pool || pool->dataDeviceIds.size() != 1) continue;
        auto *loan = dynamic_cast<ExpertPageLoan *>(pool->pageLoan.get());
        if (loan) unique.emplace(pool, loan);
    }
    std::vector<std::unique_lock<std::mutex>> pageLocks;
    for (auto entry : unique) pageLocks.emplace_back(entry.first->pageIndexLocker);
    if (pageLocks.empty()) return;
    std::lock_guard<std::mutex> registry(RegistryMutex());
    std::unordered_set<OffloadGroup *> owned;
    for (const auto &item : weights.weight) {
        auto it = TableRegistry().find(&item.second);
        if (it != TableRegistry().end()) owned.insert(it->second.group);
    }
    for (auto *group : owned) {
        std::lock_guard<std::mutex> guard(group->mutex);
        if (!CanShareExpertStorage(*group) || (group->layout.deepSeekV41 && Dsv41GpuCacheRequested())) continue;
        // TP ranks sharing a host table own disjoint, whole experts. Each
        // cache borrows only local KV pages and publishes its own slot bounds.
        for (auto &entry : group->deviceCaches) {
            auto *cache = entry.second.get();
            if (!cache || (group->deviceCaches.size() > 1 && cache->prefillOwnerCount == 1)) continue;
            BindExpertPages(*group, *cache, unique);
        }
    }
}

namespace {
OffloadGroup *FirstHostGroup(const std::vector<std::vector<fastllm::Data *>> &layers, int count) {
    if (count < 1 || count > int(layers.size())) return nullptr;
    for (int i = 0; i < count; ++i) {
        const auto &layer = layers[i];
        if (layer.size() < 4 || !layer[2]) return nullptr;
        if (layer[2]->dataDevice != fastllm::CUDA)
            return FindGroup(layer.data(), int(layer.size()));
    }
    return nullptr;
}

// The caller holds group.mutex. A probe must never allocate a new cache.
DeviceCache *FindResidentCache(OffloadGroup &group) {
    auto it = group.deviceCaches.find(FastllmCudaGetDevice());
    return it == group.deviceCaches.end() ? nullptr : it->second.get();
}
} // namespace

bool FastllmCudaPrepareFixedExperts(const std::vector<std::vector<fastllm::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return false;
    std::lock_guard<std::mutex> guard(group->mutex);
    if (!CanShareExpertStorage(*group)) return false;
    auto *cache = FindResidentCache(*group);
    if (!cache) return false;
    if (cache->elastic) return !cache->elastic->rounds && cache->elastic->complete;
    return CanBindExpertCache(*group, *cache) && BindFixedExperts(*group, *cache);
}

bool FastllmCudaResidentExpertsReady(const std::vector<std::vector<fastllm::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return false;
    std::lock_guard<std::mutex> guard(group->mutex);
    const auto *cache = FindResidentCache(*group);
    return cache && cache->elastic && cache->elastic->complete;
}

void FastllmCudaRestoreHybridExperts(const std::vector<std::vector<fastllm::Data *>> &layers, int count) {
    auto *group = FirstHostGroup(layers, count);
    if (!group) return;
    std::lock_guard<std::mutex> guard(group->mutex);
    for (auto &entry : group->deviceCaches) {
        auto &cache = entry.second;
        if (cache && cache->elastic && cache->elastic->generation) {
            fastllm::CudaDeviceScope guard(std::vector<int>{entry.first});
            checkCudaErrors("elastic expert readers", cudaDeviceSynchronize());
            cache->elastic->RetireViews();
        }
    }
}

bool FastllmCudaGetResidentExperts(std::vector<std::vector<fastllm::Data *>> &layers,
                                  int count, int topk, FastllmCudaResidentExperts &result, int rank, int world) {
    // A failed lookup must never leave a previous generation available to the caller.
    result.generation = 0;
    result.layers.clear();
    if (count < 1 || count > int(layers.size()) || FastllmCudaGraphIsCapturingFast()) return false;
    const int device = FastllmCudaGetDevice();
    OffloadGroup *owner = nullptr;
    std::vector<std::vector<fastllm::Data *> *> sources;
    result.layers.resize(count);
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        for (int i = 0; i < count; ++i) {
            auto &layer = layers[i];
            if (layer.size() < 4 || !layer[2]) return false;
            if (layer[2]->dataDevice == fastllm::CUDA) {
                if (!layer[2]->cudaData || layer[2]->dataDeviceIds.size() != 1 ||
                    layer[2]->dataDeviceIds[0] != device) return false;
                result.layers[i] = &layer;
                continue;
            }
            auto it = TableRegistry().find(layer[2]);
            if (it == TableRegistry().end()) return false;
            auto *group = it->second.group;
            if (owner && owner != group) return false;
            if (!owner) { owner = group; sources.resize(group->tableKeys.size()); }
            if (layer.size() != 2 * size_t(group->layout.experts + 1)) return false;
            sources[it->second.layer] = &layer;
        }
    }
    if (!owner || std::find(sources.begin(), sources.end(), nullptr) != sources.end()) return false;
    std::lock_guard<std::mutex> lock(owner->mutex);
    auto *cache = FindResidentCache(*owner);
    if (!cache || !cache->elastic) return false;
    auto &state = *cache->elastic;
    if (state.cache.prefillOwnerRank != rank || state.cache.prefillOwnerCount != world ||
        !state.BindViews(sources, topk)) return false;
    for (int t = 0; t < int(sources.size()); ++t)
        result.layers[sources[t] - layers.data()] = &state.tables[t];
    result.generation = state.generation;
    return true;
}
