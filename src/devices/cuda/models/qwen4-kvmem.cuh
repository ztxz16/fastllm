// Included once by qwen4-kernels.cu. The cache policy is independent of QSA
// ranking: retain requested hits, then use unrequested slots for missing pages.
// Overflow reads the host backing directly, never drops an attention token.
#include "models/qwen4_paged_cache.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-cuda-mapped-host.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
namespace {
    void Qwen4KvMemCheck(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(
            std::string("Qwen4 KVMem: ") + cudaGetErrorString(status));
    }

    struct Qwen4IndexBacking {
        fastllm::cuda::MappedHostBuffer storage;
        fastllm::Data view{fastllm::FLOAT32};
        ~Qwen4IndexBacking() {
            if (storage.Device()) {
                fastllm::Qwen4CudaDeviceGuard guard(view.dataDeviceIds);
                cudaDeviceSynchronize();
                storage.Reset();
            }
        }
    };

    __global__ void Qwen4CopyIndex(const uint4 *src, uint4 *dst, size_t count) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
            dst[i] = src[i];
    }

    __global__ void Qwen4StageSelected(const int *ids, int count, int length, int *table,
                                       const uint4 *srcK, const uint4 *srcV,
                                       uint4 *dstK, uint4 *dstV, int vectors) {
        // One warp claims a logical token. The consumer runs on the same
        // stream after all claims and both payload copies have completed.
        const int lane = threadIdx.x % 32;
        for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < count;
             i += blockDim.x * gridDim.x / 32) {
            const int id = ids[i];
            if (id < 0 || id >= length) continue;
            int won = 0;
            if (!lane) won = atomicCAS(table + id, -1, i) == -1;
            if (!__shfl_sync(0xffffffff, won, 0)) continue;
            for (int j = lane; j < vectors; j += 32) {
                dstK[size_t(i) * vectors + j] = srcK[size_t(id) * vectors + j];
                dstV[size_t(i) * vectors + j] = srcV[size_t(id) * vectors + j];
            }
        }
    }

    __global__ void Qwen4KvMemMark(const int *indices, int count, int *needed, int *counts,
                                  int length, const int *decodeMeta, int appended) {
        if (blockIdx.x == 0 && threadIdx.x < 2) counts[threadIdx.x] = 0;
        if (decodeMeta) length = decodeMeta[0] + appended;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += blockDim.x * gridDim.x) {
            const int token = indices[i];
            if (token >= 0 && token < length) atomicExch(needed + token / 4, 1);
        }
    }

    __device__ void Qwen4KvMemEnqueue(bool take, int item, int *queue, int *count) {
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        if (!mask) return;
        const int lane = threadIdx.x % 32, leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(count, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (take) queue[base + __popc(mask & ((1u << lane) - 1))] = item;
    }

    __global__ void Qwen4KvMemFind(int *needed, const int *pageSlots, int *misses,
                                  int *available, int *counts, int pages) {
        // Each slot has exactly one owner. Enumerating by logical page also
        // makes this thread the only reader of its mark, so it can clear the
        // mark for the next round without a separate graph memset.
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int slot = i < pages ? pageSlots[i] : -1;
        const bool requested = i < pages && needed[i];
        if (requested) needed[i] = 0;
        Qwen4KvMemEnqueue(requested && slot < 0, i, misses, counts);
        Qwen4KvMemEnqueue(!requested && slot >= 0, slot, available, counts + 1);
    }

    __global__ void Qwen4KvMemRefill(const uint4 *hostKey, const uint4 *hostValue,
                                    uint4 *deviceKey, uint4 *deviceValue,
                                    int *pageSlots, int *slotPages,
                                    const int *misses, const int *available,
                                    const int *counts, unsigned long long *metrics, int vectors) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            // All slots start mapped to the resident prefix and remain mapped,
            // so every refill both replaces an old page and restores a new one.
            const int loaded = min(counts[0], counts[1]);
            metrics[0] += loaded;
            metrics[1] += loaded;
        }
        for (int i = blockIdx.x; i < min(counts[0], counts[1]); i += gridDim.x) {
            const int page = misses[i], slot = available[i];
            for (int j = threadIdx.x; j < vectors; j += blockDim.x) {
                deviceKey[size_t(slot) * vectors + j] = hostKey[size_t(page) * vectors + j];
                deviceValue[size_t(slot) * vectors + j] = hostValue[size_t(page) * vectors + j];
            }
            if (threadIdx.x == 0) {
                const int old = slotPages[slot];
                if (old >= 0) pageSlots[old] = -1;
                slotPages[slot] = page;
                pageSlots[page] = slot;
            }
        }
    }
}

namespace fastllm {
    enum class Qwen4IndexPlacement { Host, PreferDevice, DeviceOnly };

    static std::shared_ptr<Data> CreateQwen4Index(int device, int blocks, int dim, Qwen4IndexPlacement placement,
                                                  const std::shared_ptr<CudaWorkspace> &workspace,
                                                  const std::shared_ptr<CudaWorkspace> &indexArena = {}) {
        const bool preferDevice = placement != Qwen4IndexPlacement::Host;
        Qwen4CudaDeviceGuard guard({device});
        auto backing = std::make_shared<Qwen4IndexBacking>();
        auto &view = backing->view;
        view.dataDevice = CUDA;
        view.dataDeviceIds = {device};
        view.Resize({blocks, dim});
        view.expansionDims = view.dims;
        view.expansionSize = view.Count(0);
        view.expansionBytes = view.GetBytes();
        // Verification scans every compressed key on every round. Prefer
        // device storage when the entire layer fits without spending the
        // configured reserve or the runtime workspace. Keep a stable address
        // for both backings for the lifetime of the captured graph.
        uint64_t free = 0, total = 0;
        if (preferDevice && indexArena && indexArena->Device() == device)
            view.cudaData = AllocateCudaWorkspace(indexArena, view.expansionBytes, false);
        if (preferDevice && !view.cudaData && FastllmCudaGetMemoryInfo(device, free, total)) {
            const uint64_t reserve = uint64_t(total * (1.0 - std::clamp(GetGpuMemRatio(), 0.f, 1.f)));
            const uint64_t headroom = std::max<uint64_t>(128ULL << 20, view.expansionBytes);
            if (free > reserve + headroom + view.expansionBytes) {
                // Persistent indices may borrow only through the capped
                // workspace path below, not through the eager allocator.
                CudaPrefillReservationScope noImplicitBorrow(nullptr);
                // Expanded prefix indices must return their bytes to the driver.
                // The eager pool cannot reuse a smaller block for a larger index.
                const auto result = placement == Qwen4IndexPlacement::DeviceOnly
                    ? FastllmCudaTryDirectMalloc(&view.cudaData, view.expansionBytes)
                    : FastllmCudaTryMalloc(&view.cudaData, view.expansionBytes);
                view.directMemory = view.cudaData && placement == Qwen4IndexPlacement::DeviceOnly;
                AssertInFastLLM(result != FASTLLM_CUDA_TRY_MALLOC_ERROR, "Qwen4 KVMem index allocation failed.");
            }
        }
        // cudaMemGetInfo excludes reclaimed warmup storage. A workspace
        // allocation retains its owner until the last graph user releases
        // the index. Leave at least half the arena for prefill temporaries.
        if (preferDevice && !view.cudaData && workspace && workspace->Device() == device &&
            workspace->LiveBytes() + view.expansionBytes <= workspace->Capacity() / 2) {
            view.cudaData = AllocateCudaWorkspace(workspace, view.expansionBytes, false);
        }
        if (!view.cudaData) {
            if (placement == Qwen4IndexPlacement::DeviceOnly) return {};
            Qwen4KvMemCheck(backing->storage.Allocate(view.expansionBytes));
            view.cudaData = backing->storage.Device();
            view.cudaDataBorrowed = true;
        }
        view.Resize({0, dim});
        return std::shared_ptr<Data>(backing, &view);
    }

    std::shared_ptr<Data> Qwen4KvMem::CreateIndex(int device, int blocks, int dim, bool preferDevice,
                                                  const std::shared_ptr<CudaWorkspace> &workspace) {
        const auto placement = preferDevice ? Qwen4IndexPlacement::PreferDevice : Qwen4IndexPlacement::Host;
        return CreateQwen4Index(device, blocks, dim, placement, workspace);
    }

    std::shared_ptr<Data> Qwen4KvMem::TryCreateDeviceIndex(int device, int blocks, int dim,
                                                           const std::shared_ptr<CudaWorkspace> &workspace,
                                                           const std::shared_ptr<CudaWorkspace> &indexArena) {
        return CreateQwen4Index(device, blocks, dim, Qwen4IndexPlacement::DeviceOnly, workspace, indexArena);
    }

    void *Qwen4KvMem::HostIndex(const Data &index) {
        if (!index.cudaDataBorrowed) return nullptr;
        cudaPointerAttributes attributes{};
        Qwen4KvMemCheck(cudaPointerGetAttributes(&attributes, index.cudaData));
        return attributes.hostPointer;
    }

    void Qwen4KvMem::StageIndex(const Data &index, void *destination) {
        const size_t bytes = index.GetBytes();
        if (!bytes || bytes % sizeof(uint4) || !index.cudaData || !destination ||
            ((uintptr_t(index.cudaData) | uintptr_t(destination)) & 15))
            throw std::invalid_argument("Qwen4 KVMem: invalid index staging shape");
        // A single mapped address can span several host registrations.
        const int grid = int(std::min<size_t>(512, (bytes + 4095) / 4096));
        Qwen4CopyIndex<<<grid, 256, 0, cudaStreamPerThread>>>(
            (const uint4 *)index.cudaData, (uint4 *)destination, bytes / sizeof(uint4));
        Qwen4KvMemCheck(cudaGetLastError());
    }

    void Qwen4KvMem::StageSelected(const int *ids, int count, const Data &key, const Data &value) const {
        // SparsePrefill bounds the tile by the number of physical rows.
        // Duplicated token IDs share the first writer's row.
        auto *table = static_cast<int *>(key.cudaData);
        const int length = key.dims[1];
        Qwen4KvMemCheck(cudaMemsetAsync(table, 0xff, size_t(length) * sizeof(int), cudaStreamPerThread));
        Qwen4StageSelected<<<std::min(2048, (count + 3) / 4), 128, 0, cudaStreamPerThread>>>(
            ids, count, length, table, static_cast<const uint4 *>(mappedKey), static_cast<const uint4 *>(mappedValue),
            static_cast<uint4 *>(key.pagedKVCacheData->cudaData), static_cast<uint4 *>(value.pagedKVCacheData->cudaData),
            pageBytes / pageTokens / sizeof(uint4));
        Qwen4KvMemCheck(cudaGetLastError());
    }

    Qwen4KvMem::Qwen4KvMem(const KvMemConfig &config, DataType type, int heads,
                          int dim, int device)
        : device(device), heads(heads), dim(dim), type(type), config(config) {
        if (heads <= 0 || dim <= 0 || dim % 8 || config.maxTokens <= 0 ||
            config.maxTokens > std::numeric_limits<int>::max() - pageTokens ||
            config.residentTokens <= 0 || config.residentTokens > std::numeric_limits<int>::max() - pageTokens ||
            (type != FLOAT16 && type != BFLOAT16 && type != FLOAT32 && type != FP8_E4M3 && type != FP4_E2M1) ||
            (type == FP4_E2M1 && dim != 128 && dim != 256))
            throw std::invalid_argument("Qwen4 KVMem: invalid storage shape or type");
        logicalPages = (config.maxTokens + pageTokens - 1) / pageTokens;
        residentPages = std::min(logicalPages,
            (config.residentTokens + pageTokens - 1) / pageTokens);
        capacity = logicalPages * pageTokens;
        resident = residentPages * pageTokens;
        const size_t rowHeadBytes = GetDataBytes(type, pageTokens, dim);
        if (size_t(heads) > config.hostBytes / 2 / logicalPages / rowHeadBytes)
            throw std::invalid_argument("Qwen4 KVMem: host budget exceeded");
        pageBytes = rowHeadBytes * heads;
        stats.hostBytes = 2 * size_t(logicalPages) * pageBytes;
        int previous;
        Qwen4KvMemCheck(cudaGetDevice(&previous));
        Qwen4KvMemCheck(cudaSetDevice(device));
        try {
            const size_t bytes = size_t(logicalPages) * pageBytes;
            keyStorage = std::make_unique<cuda::MappedHostBuffer>();
            valueStorage = std::make_unique<cuda::MappedHostBuffer>();
            Qwen4KvMemCheck(keyStorage->Allocate(bytes));
            Qwen4KvMemCheck(valueStorage->Allocate(bytes));
            hostKey = keyStorage->Host(); mappedKey = keyStorage->Device();
            hostValue = valueStorage->Host(); mappedValue = valueStorage->Device();
            if (keyStorage->Registrations() || valueStorage->Registrations())
                std::fprintf(stderr, "[Fastllm] Qwen4 KV backing uses bounded host registrations: key=%zu value=%zu bytes=%zu.\n",
                    keyStorage->Registrations(), valueStorage->Registrations(), bytes);
            for (auto p : {&deviceKey, &deviceValue})
                Qwen4KvMemCheck(cudaMalloc(p, size_t(residentPages) * pageBytes));
            const size_t words = (3 * size_t(logicalPages) + 2 * size_t(residentPages) + 3) & ~size_t(1);
            const size_t metadataBytes = words * sizeof(int) + 2 * sizeof(unsigned long long);
            Qwen4KvMemCheck(cudaMalloc(&metadata, metadataBytes));
            pageSlots = metadata;
            slotPages = pageSlots + logicalPages;
            needed = slotPages + residentPages;
            misses = needed + logicalPages;
            available = misses + logicalPages;
            counts = available + residentPages;
            metrics = reinterpret_cast<unsigned long long *>(metadata + words);
            InitializeSlots();
            gpuBytes = 2 * size_t(residentPages) * pageBytes + metadataBytes;
        } catch (...) {
            Release();
            cudaSetDevice(previous);
            throw;
        }
        Qwen4KvMemCheck(cudaSetDevice(previous));
    }

    void Qwen4KvMem::Release() noexcept {
        int previous = 0;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        // Requests can be destroyed by another host thread. All graph launches
        // referencing the backing store must finish before unpinning its pages.
        cudaDeviceSynchronize();
        if (metadata) cudaFree(metadata);
        if (deviceKey) cudaFree(deviceKey);
        if (deviceValue) cudaFree(deviceValue);
        keyStorage.reset(); valueStorage.reset();
        metadata = nullptr; deviceKey = deviceValue = nullptr;
        hostKey = hostValue = mappedKey = mappedValue = nullptr;
        cudaSetDevice(previous);
    }
    Qwen4KvMem::~Qwen4KvMem() { Release(); }

    bool Qwen4KvMem::StagePrefix(void *key, void *value, int length, void *stream) const {
        if (!keyStorage || !valueStorage || !key || !value || length < 0 || length > capacity)
            return false;
        const size_t bytes = size_t(length) * pageBytes / pageTokens;
        auto copy = stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread;
        return keyStorage->CopyToDeviceAsync(key, hostKey, bytes, copy) == cudaSuccess &&
               valueStorage->CopyToDeviceAsync(value, hostValue, bytes, copy) == cudaSuccess;
    }

    bool Qwen4KvMem::CanStageAppend(int previous, int count) const {
        return prefixResident && previous >= resident && count > 0 && previous <= capacity - count &&
               type != FP4_E2M1 && !keyStorage->Registrations() && !valueStorage->Registrations();
    }

    bool Qwen4KvMem::StoreStagedAppend(const void *key, const void *value, int previous, int count) const {
        if (!key || !value || !CanStageAppend(previous, count)) return false;
        const size_t offset = size_t(previous) * (pageBytes / pageTokens);
        const size_t bytes = size_t(count) * (pageBytes / pageTokens);
        auto write = [&](void *host, const void *source) {
            return cudaMemcpyAsync(static_cast<uint8_t *>(host) + offset,
                                   static_cast<const uint8_t *>(source) + offset,
                                   bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread) == cudaSuccess;
        };
        return write(hostKey, key) && write(hostValue, value);
    }

    void Qwen4KvMem::SetLength(int tokens) {
        if (tokens < 0 || tokens > capacity)
            throw std::invalid_argument("Qwen4 KVMem logical length exceeds capacity");
        stats.tokens = tokens;
        stats.residentPages = std::min(residentPages, (tokens + pageTokens - 1) / pageTokens);
    }

    const KvMemStats &Qwen4KvMem::Stats() const {
        Qwen4CudaDeviceGuard guard({device});
        Qwen4KvMemCheck(cudaDeviceSynchronize());
        unsigned long long values[2];
        Qwen4KvMemCheck(cudaMemcpy(values, metrics, sizeof(values), cudaMemcpyDeviceToHost));
        stats.restoredPages = values[0];
        stats.evictedPages = values[1];
        return stats;
    }

    void Qwen4KvMem::Reset() {
        Qwen4CudaDeviceGuard guard({device});
        // One admitted request owns this slot. Abort/reuse may arrive from a
        // different worker stream; finish old launches before recycling it.
        Qwen4KvMemCheck(cudaDeviceSynchronize());
        prefixIndex.reset();
        InitializeSlots();
    }

    void Qwen4KvMem::InitializeSlots() {
        Qwen4KvMemCheck(cudaMemset(pageSlots, 0xff, logicalPages * sizeof(int)));
        Qwen4KvMemCheck(cudaMemset(needed, 0, logicalPages * sizeof(int)));
        Qwen4KvMemCheck(cudaMemset(metrics, 0, 2 * sizeof(unsigned long long)));
        // The initial prefix is written directly into both tiers. Until
        // the first eviction, short prefill needs no selection/refill pass.
        std::vector<int> initial(residentPages);
        for (int page = 0; page < residentPages; ++page) initial[page] = page;
        Qwen4KvMemCheck(cudaMemcpy(pageSlots, initial.data(), initial.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
        Qwen4KvMemCheck(cudaMemcpy(slotPages, initial.data(), initial.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
        prefixResident = true;
        SetLength(0);
    }

    void Qwen4KvMem::Attach(Data &key, Data &value, const std::shared_ptr<Qwen4KvMem> &owner) {
        auto empty = [&](const Data &tensor) {
            return tensor.dims.empty() || tensor.dims == std::vector<int>({heads, 0, dim});
        };
        if (owner.get() != this || !empty(key) || !empty(value))
            throw std::invalid_argument("Qwen4 KVMem must attach to empty request tensors");
        auto sharedConfig = std::make_shared<KvMemConfig>(config);
        for (Data *tensor : {&key, &value}) {
            tensor->FreeSpace();
            tensor->dataType = type;
            tensor->UpdateUnitSize();
            tensor->dataDevice = CUDA;
            tensor->dataDeviceIds = {device};
            tensor->isKVCache = true;
            tensor->isPagedKVCache = false;
            tensor->isFake = false;
            tensor->expansionDims.clear();
            tensor->Resize({heads, capacity, dim});
            tensor->expansionDims = tensor->dims;
            // Strides address the logical sequence. The borrowed allocation holds only hot slots.
            tensor->expansionSize = size_t(resident) * heads * dim;
            tensor->Resize({heads, 0, dim});
            tensor->cudaData = tensor == &key ? deviceKey : deviceValue;
            tensor->cudaDataBorrowed = true;
            tensor->kvMemConfig = sharedConfig;
            tensor->kvMemCache = owner;
        }
        SetLength(0);
    }

    void Qwen4KvMem::Prepare(const Data &indices, int rowStart, int rows, int length,
                             const int32_t *decodeMeta, int appended) {
        // A fully resident request cannot evict a page, including on replay.
        if (residentPages == logicalPages || (!decodeMeta && HasResidentPrefix(length))) return;
        // A captured call has a dynamic length. Conservatively retire this
        // host-side shortcut before capture; replay always resolves residency.
        prefixResident = false;
        const int count = rows * indices.dims[1];
        Qwen4KvMemMark<<<std::min(1024, (count + 255) / 256), 256, 0, cudaStreamPerThread>>>(
            (const int *)indices.cudaData + size_t(rowStart) * indices.dims[1], count,
            needed, counts, length, decodeMeta, appended);
        Qwen4KvMemFind<<<(logicalPages + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            needed, pageSlots, misses, available, counts, logicalPages);
        Qwen4KvMemRefill<<<std::min(residentPages, 1024), 128, 0, cudaStreamPerThread>>>(
            (const uint4 *)mappedKey, (const uint4 *)mappedValue,
            (uint4 *)deviceKey, (uint4 *)deviceValue, pageSlots, slotPages,
            misses, available, counts, metrics, pageBytes / sizeof(uint4));
        Qwen4KvMemCheck(cudaGetLastError());
    }

    // Qwen4's MTP already rolls back absolute logical lengths. Writes update
    // host and resident copies, so rejected rows are simply overwritten before
    // any later attention can see them; no cache-map rollback is necessary.
    void Qwen4KvMem::BeginTransaction(int) {
        throw std::logic_error("Qwen4 KVMem uses the model's absolute-length transactions");
    }
    void Qwen4KvMem::FinishTransaction(int, Data &, Data &) {
        throw std::logic_error("Qwen4 KVMem uses the model's absolute-length transactions");
    }
    void Qwen4KvMem::Append(const Data &, const Data &, const Data &, const Data &, Data &, Data &) {
        throw std::logic_error("Qwen4 KVMem requires Qwen4 CUDA append kernels");
    }
}
