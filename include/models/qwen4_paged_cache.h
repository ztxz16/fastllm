#pragma once

#include "fastllm.h"
#include "utils.h"
#include <climits>
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/cudaworkspace.h"
#include "models/qwen4_kvmem.h"
#endif

namespace fastllm {
#ifdef USE_CUDA
    using Qwen4CudaDeviceGuard = CudaDeviceScope;
#endif
    inline bool Qwen4IsPagedKV(const Data &cache) {
        return cache.isPagedKVCache && !cache.isLinearAttention &&
               cache.pagedKVCacheData != nullptr;
    }

    inline bool Qwen4IsPagedIndex(const Data &blocks) {
        return blocks.isFake && blocks.pagedKVCacheData && !blocks.isPagedKVCache &&
               blocks.pagedKVCacheData->auxiliaryPages;
    }

    // A non-owning logical [blocks, dim] view. The K tensor owns the table
    // and page references. CUDA consumers translate block rows through it.
    inline void Qwen4BindPagedIndex(const Data &key, int tokens, int64_t contextLimit,
                                     std::shared_ptr<Data> &blocks) {
        auto &pool = *key.pagedKVCacheData;
        auto &storage = *pool.auxiliaryPages;
        const int rowsPerPage = storage.dims[1];
        const int dim = (storage.dataType == DataType::INT8 && (storage.dims[2] == 132 || storage.dims[2] == 144))
            ? 128 : storage.dims[2];
        const int ratio = pool.pageLen / rowsPerPage;
        if (!blocks || !Qwen4IsPagedIndex(*blocks)) blocks = std::make_shared<Data>();
        auto &view = *blocks;
        view.isFake = true;
        view.cudaDataBorrowed = true;
        view.cudaData = key.cudaData;
        view.dataDevice = key.dataDevice;
        view.dataDeviceIds = key.dataDeviceIds;
        view.pagedKVCacheData = &pool;
        view.pageLen = rowsPerPage;
        view.dataType = storage.dataType;
        view.UpdateUnitSize();
        const int capacity = std::min(int64_t(pool.maxPages) * rowsPerPage,
            (std::max<int64_t>(tokens, contextLimit) + ratio - 1) / ratio);
        view.strides = {uint64_t(dim), 1};
        view.expansionDims = {capacity, dim};
        view.expansionSize = uint64_t(capacity) * dim;
        view.expansionBytes = view.expansionSize * view.unitSize;
        view.Resize({tokens / ratio, dim});
    }

#ifdef USE_CUDA
    inline void Qwen4BindIndexTail(std::shared_ptr<Data> &tail, float *ptr, const Data &storage,
                                   int rows, int width, int ratio, bool copyExisting) {
        if (tail && tail->cudaData == ptr) return;
        auto view = std::make_shared<Data>(FLOAT32);
        view->isFake = view->cudaDataBorrowed = true;
        view->cudaData = ptr;
        view->dataDevice = CUDA;
        view->dataDeviceIds = storage.dataDeviceIds;
        auto shape = width == 1 ? std::vector<int>{ratio} : std::vector<int>{ratio, width};
        view->Resize(shape);
        view->expansionDims = shape;
        view->expansionSize = view->Count(0);
        view->expansionBytes = view->GetBytes();
        shape[0] = rows;
        view->Resize(shape);
        if (rows && copyExisting) {
            AssertInFastLLM(tail && tail->dims == shape, "Qwen4 prefix tail shape mismatch.");
            FastllmCudaCopyFromDeviceToDevice(ptr, tail->cudaData, view->GetBytes());
        }
        tail = std::move(view);
    }
#endif

    inline void Qwen4ReleasePagedReference(Data &cache) {
        if (cache.isPagedKVCache && cache.pagedKVCacheData != nullptr) {
            cache.pagedKVCacheData->ReleasePageIndices(cache.pageIndex);
        }
        cache.pageIndex.clear();
        cache.pagedKVCacheData = nullptr;
        cache.isPagedKVCache = false;
        cache.lastPageLen = 0;
    }

    inline void Qwen4UpdatePageTable(Data &cache) {
#ifdef USE_CUDA
        if (!Qwen4IsPagedKV(cache) || cache.dataDevice != DataDevice::CUDA) return;
        Qwen4CudaDeviceGuard deviceGuard(cache.dataDeviceIds);
        // Paged cache payload lives in pagedKVCacheData. Its otherwise unused
        // cudaData points to the slot's table, or owns a table for standalone callers.
        if (!cache.cudaData) {
            cache.cudaData = FastllmCudaMalloc(cache.pagedKVCacheData->maxPages * sizeof(int));
            cache.cudaDataBorrowed = false;
        }
        if (!cache.pageIndex.empty()) {
            FastllmCudaCopyFromHostToDevice(cache.cudaData, cache.pageIndex.data(),
                                           cache.pageIndex.size() * sizeof(int));
        }
#endif
    }

    inline void Qwen4AttachPagedCache(PagedCacheManager &pool, Data &cache, void *table = nullptr) {
        if (Qwen4IsPagedKV(cache) && cache.pagedKVCacheData == &pool) return;
        AssertInFastLLM(cache.dims.empty() || cache.dims[1] == 0,
                        "Qwen4 paged cache attachment requires an empty cache.\n");
        Qwen4ReleasePagedReference(cache);
        cache.FreeSpace();
        cache.dataType = pool.dataType;
        cache.UpdateUnitSize();
        cache.isFake = false;
        cache.directMemory = false;
        cache.isKVCache = cache.isPagedKVCache = true;
        cache.isLinearAttention = false;
        cache.pagedKVCacheData = &pool;
        cache.pageLen = pool.pageLen;
        cache.dataDevice = pool.dataDevice;
        cache.dataDeviceIds = pool.dataDeviceIds;
        // Logical dimensions remain compatible with QSA, MTP and the scheduler.
        cache.expansionDims.clear();
        cache.Resize({pool.dims[2], pool.maxPages * pool.pageLen, pool.dims[3]});
        cache.expansionDims = cache.dims;
        cache.expansionSize = pool.Count(0);
        cache.expansionBytes = pool.GetBytes();
        cache.Resize({pool.dims[2], 0, pool.dims[3]});
        if (table) {
            cache.cudaData = table;
            cache.cudaDataBorrowed = true;
        }
        Qwen4UpdatePageTable(cache);
    }

    inline void Qwen4SharePagedCache(const Data &source, Data &destination, bool uploadTable = true) {
        AssertInFastLLM(source.isPagedKVCache && source.pagedKVCacheData,
                        "Qwen4 paged cache share requires a pool.\n");
        if (&source == &destination) return;
        Qwen4ReleasePagedReference(destination);
        destination.FreeSpace();
        destination.isFake = false;
        destination.directMemory = false;
        destination.dataType = source.dataType;
        destination.UpdateUnitSize();
        destination.dataDevice = source.dataDevice;
        destination.dataDeviceIds = source.dataDeviceIds;
        destination.isKVCache = destination.isPagedKVCache = true;
        destination.isLinearAttention = source.isLinearAttention;
        destination.isLinearAttentionTransposed = source.isLinearAttentionTransposed;
        destination.pagedKVCacheData = source.pagedKVCacheData;
        destination.pageLen = source.pageLen;
        destination.pageIndex = source.pageIndex;
        if (!source.isLinearAttention) {
            destination.pageIndex.resize((source.dims[1] + source.pageLen - 1) / source.pageLen);
        }
        destination.lastPageLen = source.lastPageLen;
        destination.pagedKVCacheData->Pick(destination.pageIndex);
        destination.expansionDims = source.expansionDims;
        destination.expansionSize = source.expansionSize;
        destination.expansionBytes = source.expansionBytes;
        destination.Resize(source.dims);
        destination.strides = source.strides;
#ifdef USE_CUDA
        if (source.isLinearAttention) {
            destination.cudaData = source.cudaData;
            destination.cudaDataBorrowed = true;
        } else if (uploadTable) {
            Qwen4UpdatePageTable(destination);
        }
#endif
    }

    // A batch belongs to one rank and its current stream. Flush on all graph
    // preparation exits, including an eager fallback after partial reservation.
    class Qwen4PageTableBatch {
    public:
#ifdef USE_CUDA
        std::vector<FastllmPageTableEntry> entries;
        ~Qwen4PageTableBatch() {
            if (!entries.empty() && !FastllmCudaWritePageTableEntries(entries.data(), entries.size())) {
                for (auto &entry : entries)
                    FastllmCudaCopyFromHostToDevice(entry.destination, &entry.value, sizeof(int));
            }
        }
#endif
    };

    inline void Qwen4ReservePagedAppend(Data &cache, int end, Qwen4PageTableBatch *updates = nullptr,
                                        std::vector<int> *batchGrant = nullptr) {
        auto &pool = *cache.pagedKVCacheData;
        const int previous = cache.dims[1];
        if (end < previous || int64_t(end) > int64_t(pool.maxPages) * cache.pageLen) {
#ifdef USE_CUDA
            throw CudaWorkspaceExhausted("Qwen4 paged cache capacity exceeded.");
#else
            throw std::length_error("Qwen4 paged cache capacity exceeded.");
#endif
        }
        size_t firstChanged = cache.pageIndex.size();
        const bool newTable = cache.cudaData == nullptr;
        // Snapshots share committed pages. Only the partially filled last page
        // can be overwritten by append; detach that one page, not the history.
        int sharedTail = -1;
        if (end > previous && previous % cache.pageLen != 0) {
            const int last = (previous - 1) / cache.pageLen;
            std::lock_guard<std::mutex> lock(pool.pageIndexLocker);
            if (pool.pageRefCount[cache.pageIndex[last]] > 1) sharedTail = last;
        }
        const int pages = end > 0 ? 1 + (end - 1) / cache.pageLen : 0;
        const int needed = std::max(0, pages - int(cache.pageIndex.size())) + (sharedTail >= 0);
        if (needed == 0) {
            if (newTable) Qwen4UpdatePageTable(cache);
            return;
        }

        // Eager appends also acquire the whole grant before changing a shared tail or page table.
        std::vector<int> eagerGrant;
        if (!batchGrant) {
#ifdef USE_CUDA
            try {
                pool.ExtendPageIndices(eagerGrant, needed);
            } catch (const std::length_error &error) {
                throw CudaWorkspaceExhausted(error.what());
            }
#else
            pool.ExtendPageIndices(eagerGrant, needed);
#endif
            std::reverse(eagerGrant.begin(), eagerGrant.end());
        }
        auto &grant = batchGrant ? *batchGrant : eagerGrant;
        AssertInFastLLM(grant.size() >= size_t(needed), "Qwen4 reserved KV page count changed.");
        auto takePage = [&] {
            const int page = grant.back();
            grant.pop_back();
            return page;
        };
        if (sharedTail >= 0) {
            const int old = cache.pageIndex[sharedTail];
            const int page = takePage();
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard deviceGuard(cache.dataDeviceIds);
            const size_t bytes = pool.GetBytes() / pool.maxPages;
            FastllmCudaCopyFromDeviceToDevice(
                (uint8_t*)pool.cudaData + page * bytes,
                (uint8_t*)pool.cudaData + old * bytes, bytes);
            if (pool.auxiliaryPages) {
                auto &aux = *pool.auxiliaryPages;
                const size_t bytes = aux.GetBytes() / pool.maxPages;
                FastllmCudaCopyFromDeviceToDevice((uint8_t*)aux.cudaData + page * bytes,
                    (uint8_t*)aux.cudaData + old * bytes, bytes);
            }
#endif
            cache.pageIndex[sharedTail] = page;
            pool.ReleasePageIndex(old);
            firstChanged = sharedTail;
        }
        while (int(cache.pageIndex.size()) < pages) cache.pageIndex.push_back(takePage());
#ifdef USE_CUDA
        if (updates && !newTable) {
            auto *table = static_cast<int*>(cache.cudaData);
            for (size_t i = firstChanged; i < cache.pageIndex.size(); ++i)
                updates->entries.push_back({table + i, cache.pageIndex[i]});
            return;
        }
#endif
        Qwen4UpdatePageTable(cache);
    }

    // Only changed tables participate. Uncommitted physical pages have one owner
    // here and are returned even if another pool or TP rank rejects the batch.
    class Qwen4PagedAppendBatch {
        struct Write { Data *cache; int end; };
        struct PoolWrites {
            std::vector<Write> writes;
            std::vector<int> granted;
        };
        std::map<PagedCacheManager *, PoolWrites> pools;
        bool fits = true;
    public:
        bool FitsCapacity() const { return fits; }
        Qwen4PagedAppendBatch() = default;
        Qwen4PagedAppendBatch(const Qwen4PagedAppendBatch &) = delete;
        ~Qwen4PagedAppendBatch() { Release(); }

        void Add(Data &cache, int count) {
            if (count <= 0 || !Qwen4IsPagedKV(cache)) return;
            auto &pool = *cache.pagedKVCacheData;
            const int previous = cache.dims[1];
            const int64_t requested = int64_t(previous) + count;
            if (requested > int64_t(pool.maxPages) * pool.pageLen || requested > INT_MAX) {
                fits = false;
                return;
            }
            const int end = int(requested);
            if (int64_t(end) <= int64_t(cache.pageIndex.size()) * pool.pageLen) {
                if (!(previous % pool.pageLen)) return;
                std::lock_guard<std::mutex> lock(pool.pageIndexLocker);
                if (pool.pageRefCount[cache.pageIndex[previous / pool.pageLen]] == 1) return;
            }
            pools[&pool].writes.push_back({&cache, end});
        }

        void Release() {
            for (auto &entry : pools) {
                auto &pages = entry.second.granted;
                if (!pages.empty()) entry.first->ReleasePageIndices(pages);
                pages.clear();
            }
        }

        bool TryReserve() {
            if (!fits) return false;
            for (auto &[pool, plan] : pools) {
                int64_t needed = 0;
                {
                    std::lock_guard<std::mutex> lock(pool->pageIndexLocker);
                    std::map<int, int> writers;
                    for (const auto &[cache, end] : plan.writes) {
                        needed += std::max(0, (end - 1) / pool->pageLen + 1 - int(cache->pageIndex.size()));
                        const int previous = cache->dims[1];
                        if (previous % pool->pageLen) {
                            const int tail = cache->pageIndex[previous / pool->pageLen];
                            // If every holder will write, the final writer keeps the original.
                            if (++writers[tail] < pool->pageRefCount[tail]) ++needed;
                        }
                    }
                }
                if (needed > pool->maxPages) {
                    Release();
                    return false;
                }
                try {
                    pool->ExtendPageIndices(plan.granted, int(needed));
                } catch (const std::length_error &) {
                    Release();
                    return false;
                }
            }
            return true;
        }

        void Commit() {
            // Page table uploads use the owning device's stream, including
            // layer-split serving. Every address captured by the graph stays fixed.
            std::map<int, Qwen4PageTableBatch> updates;
            for (auto &[pool, plan] : pools) {
                const int device = pool->dataDeviceIds.empty() ? 0 : pool->dataDeviceIds.front();
                for (auto &[cache, end] : plan.writes) {
                    Qwen4ReservePagedAppend(*cache, end, &updates[device], &plan.granted);
                }
            }
#ifdef USE_CUDA
            for (auto it = updates.begin(); it != updates.end();) {
                Qwen4CudaDeviceGuard guard({it->first});
                it = updates.erase(it);
            }
#endif
        }
    };

#ifdef USE_CUDA
    // Publish all page IDs before the first attention read. The layers still
    // advance their logical lengths only after writing K/V.
    inline void Qwen4ReservePrefillPages(std::vector<std::pair<Data, Data>> &layers,
                                         int firstLayer, int endLayer, int tokens) {
        std::map<int, std::vector<Data *>> byDevice;
        for (int layer = firstLayer; layer < endLayer; ++layer) {
            for (Data *cache : {&layers[layer].first, &layers[layer].second}) {
                if (Qwen4IsPagedKV(*cache) && cache->dataDevice == DataDevice::CUDA &&
                    cache->dataDeviceIds.size() == 1) {
                    byDevice[cache->dataDeviceIds.front()].push_back(cache);
                }
            }
        }
        for (const auto &group : byDevice) {
            Qwen4CudaDeviceGuard guard(group.second.front()->dataDeviceIds);
            Qwen4PageTableBatch updates;
            for (Data *cache : group.second)
                Qwen4ReservePagedAppend(*cache, cache->dims[1] + tokens, &updates);
        }
    }
#endif

    inline void Qwen4ResizeKVCache(Data &cache, int length) {
#ifdef USE_CUDA
        if (auto *tiered = Qwen4GetKvMem(cache)) tiered->SetLength(length);
#endif
        if (Qwen4IsPagedKV(cache)) {
            const int pages = (length + cache.pageLen - 1) / cache.pageLen;
            AssertInFastLLM(pages <= (int)cache.pageIndex.size(),
                            "Qwen4 KV resize exceeds reserved pages.\n");
            if (pages < (int)cache.pageIndex.size()) {
                std::vector<int> released(cache.pageIndex.begin() + pages, cache.pageIndex.end());
                cache.pagedKVCacheData->ReleasePageIndices(released);
                cache.pageIndex.resize(pages);
            }
            cache.lastPageLen = length == 0 ? 0 : (length - 1) % cache.pageLen + 1;
        }
        auto dims = cache.dims;
        dims[1] = length;
        cache.Resize(dims);
    }

    inline void Qwen4AttachLinearSlot(PagedCacheManager &pool, Data &cache,
                                      const std::vector<int> &dims, bool transposed) {
#ifdef USE_CUDA
        if (cache.isPagedKVCache && cache.pagedKVCacheData == &pool) return;
        Qwen4CudaDeviceGuard deviceGuard(pool.dataDeviceIds);
        const int slot = pool.GetUnusedPageIndex(true);
        const size_t bytes = pool.GetBytes() / pool.maxPages;
        void *pointer = (uint8_t*)pool.cudaData + slot * bytes;
        if (cache.dataDevice == DataDevice::CUDA && cache.cudaData && cache.dims == dims) {
            FastllmCudaCopyFromDeviceToDevice(pointer, cache.cudaData, bytes);
        } else {
            FastllmCudaMemset0AsyncCurrentThread(pointer, bytes);
        }
        Qwen4ReleasePagedReference(cache);
        cache.FreeSpace();
        cache.isFake = false;
        cache.dataType = pool.dataType;
        cache.UpdateUnitSize();
        cache.dataDevice = DataDevice::CUDA;
        cache.dataDeviceIds = pool.dataDeviceIds;
        cache.isKVCache = cache.isPagedKVCache = cache.isLinearAttention = true;
        cache.isLinearAttentionTransposed = transposed;
        cache.pagedKVCacheData = &pool;
        cache.pageIndex = {slot};
        cache.pageLen = cache.lastPageLen = 1;
        cache.expansionDims.clear();
        cache.Resize(dims);
        cache.expansionDims = dims;
        cache.expansionSize = cache.Count(0);
        cache.expansionBytes = bytes;
        cache.cudaData = pointer;
        cache.cudaDataBorrowed = true;
#endif
    }

    inline void Qwen4CopyLinearState(const Data &source, Data &destination) {
#ifdef USE_CUDA
        if (destination.isPagedKVCache && destination.isLinearAttention) {
            Qwen4CudaDeviceGuard deviceGuard(destination.dataDeviceIds);
            AssertInFastLLM(source.dataDevice == DataDevice::CUDA &&
                            source.dataType == destination.dataType && source.dims == destination.dims,
                            "Qwen4 fixed linear slot shape mismatch.\n");
            FastllmCudaCopyFromDeviceToDevice(destination.cudaData, source.cudaData, source.GetBytes());
            destination.isLinearAttentionTransposed = source.isLinearAttentionTransposed;
            return;
        }
#endif
        destination.CopyFrom(source);
    }
}
