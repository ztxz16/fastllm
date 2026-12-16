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

    void Resize(size_t next) {
        if (next == live) return;
        fastllm::CudaDeviceScope device(std::vector<int>{cache.device});
        // A slot may have been read by a replay, or written on the async
        // admission stream. Do not publish a KV page until both retire.
        checkCudaErrors("elastic KV readers", cudaDeviceSynchronize());
        ResetEpResidency(cache);
        // The VMM allocation is rounded up. With no loan, respect the
        // original budget even if its alignment padding fits more records.
        const size_t limit = next ? cache.storage->Committed() + next * roundBytes : fixedBytes;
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

constexpr size_t kKvBlock = size_t(8) << 20;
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
    auto loan = std::make_shared<ExpertPageLoan>();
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

// Preserve each format's original physical offsets. Group the extra records
// by slot ID, but distribute their payload across rounds in proportion to
// layer ownership so that shrinking also works for mixed GGUF layouts.
void BindExpertPages(OffloadGroup &group, DeviceCache &cache, const ExpertPagePools &pools) {
    if (!CacheStorageAvailable(cache) || !cache.ready || !cache.storage ||
        cache.elastic || !cache.liveSpans || cache.slots + 1 >= cache.metadataSlots ||
        cache.storage->Mapped() != cache.storage->Committed() ||
        cache.layerSlots.size() != group.tableKeys.size()) return;
    // Only the rank that owns an expert can make use of its slot. Keep
    // devices with a complete local cache out of the page-loan protocol.
    const int owned = cache.OwnedExperts(group.layout.experts);
    if (size_t(cache.slots) >= owned * group.tableKeys.size()) return;
    std::vector<ExpertPageLoan *> loans;
    size_t rounds = SIZE_MAX;
    for (auto [pool, loan] : pools) {
        if (pool->dataDeviceIds.front() != cache.device || !loan->owner.expired() ||
            pool->maxPages != pool->dims[0]) continue;
        int first = 0;
        while (first < pool->maxPages && pool->freePageFlags[first]) ++first;
        const size_t available = size_t(first) * loan->pageBytes;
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
    rounds = std::min(rounds, storage.AliasCapacity() / state->roundBytes);
    for (; state->rounds < rounds; ++state->rounds) {
        const size_t start = storage.Mapped();
        for (auto *loan : loans)
            if (!storage.Alias(loan->storage, state->rounds)) break;
        if (storage.Mapped() - start != state->roundBytes) {
            storage.RollbackAliases(start);
            break;
        }
    }
    if (!state->rounds) return;
    const size_t limit = storage.Committed() + state->rounds * state->roundBytes;
    size_t used = cache.recordBytes;
    int slots = cache.slots;
    // Stay on the partial-cache scheduler even when the entire model fits.
    while (slots + 1 < cache.metadataSlots) {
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
