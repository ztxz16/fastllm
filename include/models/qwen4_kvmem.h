#pragma once

#include "fastllm.h"
#include "kvmem.h"

namespace fastllm {
#ifdef USE_CUDA
namespace cuda { class MappedHostBuffer; }
// One rank of one request. Each layer keeps its own reference to the
// allocation so prefix snapshots can outlive the request or its allocator.
struct Qwen4KvHostBatch {
    explicit Qwen4KvHostBatch(int layers) : remaining(layers) {}
    int remaining, device = -1;
    size_t stride = 0;
    std::shared_ptr<cuda::MappedHostBuffer> storage;
};
// Exact QSA storage: logical positions never change. The complete KV is backed
// by pinned host memory; the device cache contains a bounded subset of pages.
// All selection and refill operations use the current CUDA stream, including
// graph replay. This object is owned jointly by a request's key/value tensors.
class Qwen4KvMem final : public KvMemCache {
public:
    static constexpr int pageTokens = 4;
    // Small indices use the regular CUDA cache. Larger reservations can
    // spill individual layers to a mapped FP32 index if device space is tight.
    static constexpr int deviceIndexTokens = 32768;
    static constexpr int stageTokens = 131072;
    // Slot-backed prefill needs the distinct pages of a query tile, not
    // a full contiguous staging plane. PreparePrefill splits on overflow.
    static constexpr int minPrefillResident = 65536;
    static std::shared_ptr<Data> CreateIndex(int device, int blocks, int dim, bool preferDevice = false,
                                             const std::shared_ptr<CudaWorkspace> &workspace = {});
    // Optional reservation. Only borrow prefill scratch when explicitly supplied.
    static std::shared_ptr<Data> TryCreateDeviceIndex(int device, int blocks, int dim,
                                                      const std::shared_ptr<CudaWorkspace> &workspace = {},
                                                      const std::shared_ptr<CudaWorkspace> &indexArena = {},
                                                      int slotBlocks = 0);
    static void StageIndex(const Data &index, void *destination);
    // Borrow the host alias of a mapped index for an exact checkpoint copy.
    static void *HostIndex(const Data &index);
    Qwen4KvMem(const KvMemConfig &config, DataType type, int heads, int dim, int device,
               Qwen4KvHostBatch *batch = nullptr);
    ~Qwen4KvMem() override;
    Qwen4KvMem(const Qwen4KvMem &) = delete;
    Qwen4KvMem &operator=(const Qwen4KvMem &) = delete;

    void Attach(Data &key, Data &value, const std::shared_ptr<Qwen4KvMem> &owner);
    void Reset();
    bool HasDeviceStorage() const { return deviceKey != nullptr && deviceValue != nullptr && metadata != nullptr; }
    // Idle in-place prefix backings keep their mapped host planes but release
    // resident device pages and page maps so the next cold prefill keeps its
    // index/workspace budget. Restore rehydrates the first resident prefix
    // from the host planes before Attach().
    void ParkDevice(bool sync = true) noexcept;
    bool RehydrateDevice(int rows);
    int Device() const { return device; }
    // Copy the token-major prefix on the given stream (default: current
    // thread), respecting host registration boundaries.
    bool StagePrefix(void *key, void *value, int length, void *stream = nullptr) const;
    // A fresh append beyond the initial hot window has no device slot until
    // the first refill. Copy the packed rows straight from the prefill view.
    bool CanStageAppend(int previous, int count) const;
    bool StoreStagedAppend(const void *key, const void *value, int previous, int count) const;
    // A non-null source can refill hot pages or stage selected rows per tile.
    static bool SparsePrefill(const Data &query, const Data &key, const Data &value,
                              const Data &indices, Data &output, int groups, float scale,
                              Qwen4KvMem *source);
    void Prepare(const Data &indices, int rowStart, int rows, int length,
                 const int32_t *decodeMeta = nullptr, int appended = 1);
    bool HasResidentPrefix(int length) const { return prefixResident && length <= resident; }
    // A replay can run the captured refill kernels after Reset(), without
    // entering Prepare() on the host.
    void NoteGraphAppend(int length) { if (length > resident) prefixResident = false; }
    // Explicit stats reads synchronize; the inference path only updates the
    // logical length and device-local counters.
    const KvMemStats &Stats() const override;
    void SetLength(int tokens);
    void BeginTransaction(int tokens) override;
    void FinishTransaction(int accepted, Data &key, Data &value) override;
    void Append(const Data &, const Data &, const Data &, const Data &, Data &, Data &) override;

    // Single-lane snapshots rewind the same KV backing. Keep its current
    // compressed index here so an expansion replaces it for every checkpoint.
    std::shared_ptr<Data> prefixIndex;
    void *hostKey = nullptr, *hostValue = nullptr;
    void *mappedKey = nullptr, *mappedValue = nullptr;
    void *deviceKey = nullptr, *deviceValue = nullptr;
    int *pageSlots = nullptr;
    int capacity = 0, resident = 0, heads = 0, dim = 0;
    size_t gpuBytes = 0;

private:
    void SelectPages(const int *ids, int count, int length, const int32_t *decodeMeta, int appended);
    void RefillPages(unsigned *plan = nullptr, int pages = 0, int group = 0);
    static constexpr int planGroups = 32, planCounts = 5;
    int PreparePrefill(const int *ids, int rows, int width, int length);
    void StageSelected(const int *ids, int count, const Data &key, const Data &value) const;
    std::shared_ptr<cuda::MappedHostBuffer> keyStorage, valueStorage;
    void AllocateDevice();
    void InitializeSlots();
    void Release() noexcept;
    int device, logicalPages, residentPages;
    size_t pageBytes;
    DataType type;
    KvMemConfig config;
    mutable KvMemStats stats;
    int *slotPages = nullptr, *needed = nullptr, *misses = nullptr,
        *available = nullptr, *counts = nullptr;
    int *metadata = nullptr;
    unsigned long long *metrics = nullptr;
    bool prefixResident = true;
};

inline Qwen4KvMem *Qwen4GetKvMem(const Data &cache) {
    return cache.kvMemCache ? dynamic_cast<Qwen4KvMem *>(cache.kvMemCache.get()) : nullptr;
}
#endif
}
