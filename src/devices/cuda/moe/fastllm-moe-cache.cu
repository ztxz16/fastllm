#include "devices/cuda/fastllm-kernel-benchmark.cuh"
//
// Graph-capturable GGUF, FP8 and compact NVFP4 expert cache.
//
// Host records retain quantized weights and their format-specific scales.
// A device LRU cache stores complete expert records in that same compact
// representation. Misses are pulled directly from mapped pinned host memory
// by a CUDA kernel. Eager hybrid decode can leave selected experts on NUMA
// when their estimated CPU completion is earlier than a cache refill.
//

#include "fastllm-cuda.cuh"
#include "utils/host_nvfp4.h"
#if !defined(USE_ROCM) && CUDART_VERSION >= 12030
#include "devices/cuda/fastllm-cuda-launch.cuh"
#endif
#include "fastllm-cuda-v41-gguf.h"
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
#include "devices/cuda/fastllm-moe-graph-timing.cuh"
#endif
#include "devices/cuda/fastllm-cuda-moe-cache-stats.h"
#include "fastllm-cuda-expert-cache.cuh"
#include "fastllm-cuda-cache-layout.h"
#include "fastllm-cuda-record-copy.cuh"
#include "fastllm-cuda-shared-weight.cuh"
#include "fastllm.h"
#include "moe_cache_config.h"
#include "utils.h"
#include "exl3.h"
#include "devices/cuda/fastllm-cuda-mapped-host.h"
#include "gguf.h"
#include "fastllm-moe-gguf-restore.cuh"
#include "fastllm-moe-stages.cuh"
#include "devices/moe_decode_scheduler.h"
#include "devices/moe_exchange.h"
#include "devices/cuda/fastllm-nvfp4-split-policy.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/moe_frequency_policy.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/cudaworkspace.h"
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <memory>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>
#include <tuple>
#include <system_error>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <cuda_bf16.h>
#include <cub/device/device_radix_sort.cuh>
#ifndef USE_ROCM
#include <cuda.h>
#include <mma.h>
#include "devices/cuda/fastllm-fp4-unpack.cuh"
#endif
#include "fastllm-moe-deepseekv41-cache.cuh"
#include "fastllm-moe-mxfp4-batch.cuh"
#include "fastllm-moe-cache-storage.cuh"
#include "fastllm-moe-cache-publication.cuh"
#include "fastllm-moe-glm5-cache.cuh"
#include "fastllm-moe-fp8-scored.cuh"
#include "fastllm-moe-prefill-restore.cuh"

#ifndef USE_ROCM
namespace fastllm {
void DoCudaMergeMOEFromCPU(Data &, Data &, Data &, Data &, Data &, Data &, Data &, Data **, Data **,
        float, bool, const std::unordered_set<int> &, bool, MoeGateType, bool, float, int, bool, bool);
struct MoeExchangeLoad {
    int device, experts, topk, limit, tables = 0, slots = 0;
    size_t stride = 0, downOffset = 0;
    bool disabled = false;
    uint8_t *records = nullptr;
    std::vector<int> tableIds;
    MoeExchangePlan plan;
    std::unordered_map<Data *, size_t> offsets;
    std::vector<bool> occupied;
    ~MoeExchangeLoad() {
        if (records) {
            CudaDeviceScope scope(std::vector<int>{device});
            cudaFree(records);
        }
    }
};
}
#endif

namespace {

using fastllm::cuda::moe_admission::InvalidateCacheAdmissions;
using fastllm::cuda::moe_admission::PublishCacheAdmissions;

constexpr int kMaxTopK = fastllm::MoeDecodeScheduler::maxExperts;
constexpr int kPureBatchRows = 8;
constexpr int kPureBatchRoutes = kPureBatchRows * kMaxTopK;
constexpr size_t kMinDeviceMemoryReserveBytes = 256ULL << 20;
constexpr size_t kMaxDeviceMemoryReserveBytes = 2ULL << 30;
constexpr size_t kDeviceMemoryReserveDivisor = 16;

bool Dsv41GpuCacheRequested() {
    const char *mode = std::getenv("FASTLLM_DSV41_MOE_CACHE_MODE");
    return mode && std::strcmp(mode, "gpu") == 0;
}

bool PackedCacheRows(const fastllm::Data &data) {
    return data.dims.size() == 2 && data.strides.size() == 2 &&
           data.strides[1] == 1 &&
           (data.dims[0] == 1 || data.strides[0] == data.dims[1]);
}

bool SupportedCacheInput(const fastllm::Data &input, int maxRows = FASTLLM_CUDA_MOE_CACHE_MAX_BATCH) {
    return PackedCacheRows(input) && input.dims[0] > 0 &&
           input.dims[0] <= maxRows &&
           input.dataDevice == fastllm::DataDevice::CUDA &&
           input.cudaData != nullptr &&
           (input.dataType == fastllm::DataType::FLOAT32 ||
            input.dataType == fastllm::DataType::FLOAT16 ||
            input.dataType == fastllm::DataType::BFLOAT16);
}

size_t AlignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

struct OffloadLayout {
    bool deepSeekV41 = false;
    bool planarMxfp4 = false;
    bool glm5 = false;
    float swigluLimit = 0.0f;
    bool standardFp8Graph = false;
    fastllm::DataType weightType = fastllm::DataType::NVFP4_BLOCK_16_E4M3;
    int gateGgmlType = -1, downGgmlType = -1;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    int gateBlockK = 0;
    int gateBlockM = 0;
    int downBlockK = 0;
    int downBlockM = 0;
    int gateScaleCols = 0;
    int downScaleCols = 0;
    size_t gateBytes = 0;
    size_t downBytes = 0;
    size_t downOffset = 0;
    size_t scalesOffset = 0;
    size_t gateScaleBytes = 0;
    size_t downScaleBytes = 0;
    size_t recordStride = 0;
};

bool Is16BitProjectionPair(const OffloadLayout &layout) {
    return layout.weightType == fastllm::DATA_GGUF_FORMAT &&
           layout.gateGgmlType == layout.downGgmlType &&
           (layout.gateGgmlType == GGML_TYPE_F16 || layout.gateGgmlType == GGML_TYPE_BF16);
}

const char *FormatName(const OffloadLayout &layout) {
    if (Is16BitProjectionPair(layout)) return layout.gateGgmlType == GGML_TYPE_F16 ? "FP16" : "BF16";
    const auto type = layout.weightType;
    if (type == fastllm::DataType::EXL3) return "EXL3";
    if (type == fastllm::DataType::DATA_GGUF_FORMAT) return "GGUF";
    if (type == fastllm::DataType::NVFP4_BLOCK_32_E8M0) return "DeepSeek-V4.1 NVFP4 block32";
    if (type == fastllm::DataType::FP8_E4M3) return "FP8 E4M3";
    if (type == fastllm::DataType::FP8_E4M3_BLOCK_128) return "FP8 block128";
    return "NVFP4";
}

int Fp8PointerTableCount(fastllm::DataType type) {
    return type == fastllm::DataType::FP8_E4M3 ? 4 :
        type == fastllm::DataType::FP8_E4M3_BLOCK_128 ? 2 : 0;
}

thread_local FastllmMoeRoutePhase routePhase = FastllmMoeRoutePhase::Unspecified;

struct OffloadGroup;

struct DecodeOverlapWorkspace {
    cudaStream_t copyStream = nullptr;
    cudaEvent_t copyStart = nullptr, copyDone = nullptr;
    cudaEvent_t metadataReady = nullptr;
    cudaEvent_t decodeSubmit = nullptr;
    double decodeSubmitHostUs = -1;
    cudaEvent_t residentStart = nullptr, residentDone = nullptr;
    std::vector<cudaEvent_t> expertReady, stagedStart, stagedDone;
    std::vector<cudaEvent_t> gateReady, gateDone, downStart;
    uint8_t *records = nullptr, *upload = nullptr;
    uint8_t *sharedUpload = nullptr;
    void **fp8Pointers = nullptr;
    int32_t *slots = nullptr, *hostSlots = nullptr;
    std::vector<fastllm::MoeDecodeOverlapScheduler> layers;
    int previousLayer = -1, previousHits = 0, previousMisses = 0, previousStagedRoutes = 0;
    int numaGateType = -1, numaDownType = -1;
    bool splitStages = false, previousSplitStages = false;

    void ConfigureLayout(const OffloadGroup &group, int table, int rows);
    void SetLayout(FastllmCudaMoeGGUFCacheView &view) const {
        view.numaGateType = numaGateType;
        view.numaDownType = numaDownType;
    }

    bool Init(size_t stride, int layerCount, int capacity = kMaxTopK, bool restore = false,
              bool split = false) {
        expertReady.resize(capacity); stagedStart.resize(capacity); stagedDone.resize(capacity);
        if (split) { gateReady.resize(capacity); gateDone.resize(capacity); downStart.resize(capacity); }
        const size_t recordBytes = (capacity + int(restore)) * stride;
        if (cudaStreamCreateWithFlags(&copyStream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&records, recordBytes + capacity * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&hostSlots, capacity * sizeof(int32_t)) != cudaSuccess) return false;
        slots = reinterpret_cast<int32_t *>(records + recordBytes);
        if (restore) upload = records + capacity * stride;
        if (cudaEventCreateWithFlags(&metadataReady, cudaEventDisableTiming) != cudaSuccess) return false;
        for (auto *event : {&copyStart, &copyDone, &residentStart, &residentDone, &decodeSubmit})
            if (cudaEventCreate(event) != cudaSuccess) return false;
        for (int i = 0; i < capacity; ++i) {
            if (cudaEventCreateWithFlags(&expertReady[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreate(&stagedStart[i]) != cudaSuccess ||
                cudaEventCreate(&stagedDone[i]) != cudaSuccess) return false;
            if (split && (cudaEventCreate(&gateReady[i]) != cudaSuccess ||
                cudaEventCreate(&gateDone[i]) != cudaSuccess ||
                cudaEventCreate(&downStart[i]) != cudaSuccess)) return false;
        }
        layers.resize(layerCount);
        return true;
    }
    void PrepareCopy(int slotCount) {
        // Small routing uploads on the compute stream must land before bulk
        // DMA can monopolize the copy engine. Otherwise even resident experts
        // wait for every staged record, despite using independent streams.
        checkCudaErrors("MoE metadata ready", cudaEventRecord(metadataReady, cudaStreamPerThread));
        checkCudaErrors("MoE DMA metadata", cudaStreamWaitEvent(copyStream, metadataReady, 0));
        if (slotCount) checkCudaErrors("MoE staged slots", cudaMemcpyAsync(slots, hostSlots,
            slotCount * sizeof(int32_t), cudaMemcpyHostToDevice, copyStream));
    }
    // Publish each record separately. Callers may submit its computation
    // before queuing the next DMA, without waiting on the host.
    void CopyExpert(const OffloadGroup &group, int table, int expert, int i, int count);
    // Sources are immutable pinned weights; hostSlots stays alive until done.
    void CopyExperts(const OffloadGroup &group, int table, const int *experts,
                     int count, int slotCount) {
        PrepareCopy(slotCount);
        for (int i = 0; i < count; ++i) {
            CopyExpert(group, table, experts[i], i, count);
        }
    }
    // Called only after the compute completion event (which also joins DMA).
    void Observe() {
        if (previousLayer < 0) return;
        auto &timing = layers[previousLayer];
        float ms;
        if (previousHits > 0) {
            checkCudaErrors("Decode resident timing", cudaEventElapsedTime(&ms, residentStart, residentDone));
            timing.residentExpert.Observe(ms * 1000 / previousHits);
        }
        if (previousMisses > 0) {
            checkCudaErrors("Decode PCIe timing", cudaEventElapsedTime(&ms, copyStart, copyDone));
            timing.copiedExpert.Observe(ms * 1000 / previousMisses);
            // Exclude waits for the next expert's DMA from compute cost.
            double computeMs = 0, gateMs = 0;
            for (int i = 0; i < previousMisses; ++i) {
                checkCudaErrors("Decode staged timing", cudaEventElapsedTime(
                    &ms, stagedStart[i], previousSplitStages ? gateDone[i] : stagedDone[i]));
                computeMs += ms;
                if (previousSplitStages) {
                    gateMs += ms;
                    checkCudaErrors("Decode down timing", cudaEventElapsedTime(&ms, downStart[i], stagedDone[i]));
                    computeMs += ms;
                }
            }
            timing.stagedExpert.Observe(computeMs * 1000 / previousStagedRoutes);
            if (decodeSubmitHostUs >= 0) {
                checkCudaErrors("Decode launch timing", cudaEventElapsedTime(&ms, decodeSubmit, copyStart));
                timing.decodeLaunch.Observe(decodeSubmitHostUs + ms * 1000);
                if (previousSplitStages) {
                    checkCudaErrors("Decode gate DMA timing", cudaEventElapsedTime(&ms, copyStart, gateReady[0]));
                    timing.gateCopy.Observe(ms * 1000);
                    timing.gateCompute.Observe(gateMs * 1000 / previousStagedRoutes);
                }
            }
        }
        decodeSubmitHostUs = -1;
        previousLayer = -1;
    }
    ~DecodeOverlapWorkspace() {
        if (copyStream) cudaStreamSynchronize(copyStream);
        cudaFree(records);
        cudaFree(sharedUpload);
        cudaFree(fp8Pointers);
        cudaFreeHost(hostSlots);
        for (auto event : {copyStart, copyDone, residentStart, residentDone, metadataReady, decodeSubmit})
            if (event) cudaEventDestroy(event);
        for (size_t i = 0; i < expertReady.size(); ++i)
            for (auto event : {expertReady[i], stagedStart[i], stagedDone[i]})
                if (event) cudaEventDestroy(event);
        for (size_t i = 0; i < gateReady.size(); ++i)
            for (auto event : {gateReady[i], gateDone[i], downStart[i]})
                if (event) cudaEventDestroy(event);
        if (copyStream) cudaStreamDestroy(copyStream);
    }
};

struct PureBatchWorkspace {
    fastllm::Data quantized, gate, partial, slots, routeMap, scratch;
    uint64_t calls = 0, routes = 0;
    cudaEvent_t done = nullptr;
    ~PureBatchWorkspace() {
        if (done) { cudaEventSynchronize(done); cudaEventDestroy(done); }
    }
};

struct HybridWorkspace {
    fastllm::Data gateOutput, quantizedInput;
    float *host = nullptr, *device = nullptr;
    cudaEvent_t start = nullptr, copied = nullptr, computed = nullptr, done = nullptr;
    cudaEvent_t prefetchStart = nullptr, prefetchDone = nullptr;
    cudaStream_t cpuOutputStream = nullptr;
    cudaEvent_t cpuOutputReady = nullptr;
    fastllm::MoeDecodeScheduler scheduler;
    fastllm::MoeDecodeScheduler::Estimate prefetchCost;
    std::vector<unsigned> routeHeat;
    std::vector<uint64_t> routeLastSeen;
    int previousGpu = 0, previousMisses = 0;
    uint64_t cpuRoutes = 0, gpuRoutes = 0, residentRoutes = 0, allResidentRoutes = 0;
    uint64_t prefetchedExperts = 0;
    uint64_t pureCalls = 0, pureRoutes = 0, pureBaseHits = 0, pureBaseMisses = 0;
    bool pureActive = false;
    bool previousPrefetch = false;
    bool previousFrequency = false;
    bool pending = false;
    bool overlapAttempted = false;
    std::unique_ptr<DecodeOverlapWorkspace> overlap;
    ~HybridWorkspace() {
        if (pending) cudaEventSynchronize(done);
        overlap.reset();
        cudaFreeHost(host);
        cudaFree(device);
        if (start) cudaEventDestroy(start);
        if (copied) cudaEventDestroy(copied);
        if (computed) cudaEventDestroy(computed);
        if (done) cudaEventDestroy(done);
        if (prefetchStart) cudaEventDestroy(prefetchStart);
        if (prefetchDone) cudaEventDestroy(prefetchDone);
        if (cpuOutputReady) cudaEventDestroy(cpuOutputReady);
        if (cpuOutputStream) cudaStreamDestroy(cpuOutputStream);
    }
};

struct DecodePolicyState {
    fastllm::MoeDecodePolicy policy;
    int layers, topk;
    double startUs = 0;
    DecodePolicyState(int records, int slots, int layers, int topk,
                      const std::vector<fastllm::cuda::CacheSlotSpan> &spans)
        : policy(records, slots), layers(layers), topk(topk) {
        if (spans.empty()) return;
        std::unordered_map<int, int> ids;
        std::vector<int> keys(records), capacities;
        const int experts = records / layers;
        for (int layer = 0; layer < layers; ++layer) {
            auto inserted = ids.emplace(spans[layer].begin, capacities.size());
            if (inserted.second) capacities.push_back(spans[layer].count);
            std::fill_n(keys.begin() + layer * experts, experts, inserted.first->second);
        }
        policy = fastllm::MoeDecodePolicy(keys, capacities);
    }
};

struct NativeMoeMailbox;
struct PageableExpertSource;
struct ElasticExpertCache;
struct NVFP4Split;
void FinishNativeMoeMailbox(struct DeviceCache &cache, bool observe);

struct DeviceCache {
    std::vector<DeviceCache *> decodePeers;
    const OffloadGroup *recordGroup = nullptr;
    OffloadGroup *tensorParallelOwner = nullptr;
    bool attempted = false;
    bool ready = false;
    bool completeNative = false;
    int device = -1;
    int slots = 0;
    fastllm::cuda::RecordCopyLaunch copyLaunch{0, 0};
    int ensureThreads = 0;
    uint8_t *records = nullptr;
    size_t recordBytes = 0;
    bool borrowedRecords = false;
    std::unique_ptr<fastllm::cuda::MoeCacheStorage> storage;
    std::shared_ptr<ElasticExpertCache> elastic;
    // Table IDs and pitch stay constant across warmup, binding and replay.
    int *liveSpans = nullptr;
    std::map<int, int> activeEnds; // One entry per elastic format partition.
    const int *LiveSpan(int table) const {
        return liveSpans && !layerSlots.empty() ? liveSpans + 2 * table : nullptr;
    }
    void PublishSpans() {
        if (!liveSpans || layerSlots.empty()) return;
        std::vector<int> bounds;
        bounds.reserve(2 * layerSlots.size());
        for (auto span : layerSlots) {
            bounds.push_back(span.begin);
            bounds.push_back(LiveEnd(span));
        }
        checkCudaErrors("MoE slot bounds", cudaMemcpyAsync(liveSpans, bounds.data(),
            bounds.size() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
        checkCudaErrors("MoE slot publication", cudaStreamSynchronize(cudaStreamPerThread));
    }
    int LiveEnd(fastllm::cuda::CacheSlotSpan span) const {
        return elastic && span.count ? activeEnds.at(span.begin) : span.begin + span.count;
    }
    int activeSlots = 0;
    // A full loan is revocable. Keep the replacement policy and graph
    // metadata alive even when every expert fits right now.
    bool NeedsReplacement(size_t records) const { return elastic || size_t(slots) < records; }
    int LiveCount() const { return elastic ? activeSlots : slots; }
    uint64_t activeBytes = 0;
    uint64_t LiveBytes() const { return elastic ? activeBytes : recordBytes; }
    uint64_t reserveBytes = 0;
    // Graphs and FP8 views retain pointers into these tables. Their pitch
    // remains fixed even when a later mapping makes more slots usable.
    int metadataSlots = 0;
    int PointerStride() const { return metadataSlots ? metadataSlots : slots; }
    uint64_t *slotOffsets = nullptr;
    std::vector<fastllm::cuda::CacheSlotSpan> layerSlots;
    std::vector<fastllm::cuda::CacheSlotSpan> fixedLayerSlots;
    const auto &FixedSlots() const { return elastic ? fixedLayerSlots : layerSlots; }
    int MinimumSlots(int table) const { return layerSlots.empty() ? slots : FixedSlots()[table].count; }
    std::vector<uint64_t> hostSlotOffsets;
    std::unique_ptr<fastllm::MoeFrequencyPolicy> frequency;
    OffloadGroup *frequencyGroup = nullptr;
    fastllm::Data frequencyChanges, frequencyUpload;
    int32_t *frequencyHostChanges = nullptr;
    size_t frequencyChangeCapacity = 0;
    cudaEvent_t frequencyReadersDone = nullptr;
    cudaStream_t admissionStream = nullptr;
    cudaEvent_t admissionDone = nullptr;
    std::unique_ptr<fastllm::MoeFrequencyPolicy::RuntimeBudget> frequencyRuntime;
    cudaEvent_t frequencyUploadBegin = nullptr, frequencyUploadEnd = nullptr;
    fastllm::MoeDecodeScheduler::Estimate frequencyUploadRate;
    double frequencyStepUs = 0, frequencyCreditUs = 0;
    uint64_t frequencyUploadBytes = 0;
    int admissionCopyBlocks = 64;
    bool frequencyActive = false;
    bool frequencyResidencyDirty = true;
    std::weak_ptr<fastllm::CudaWorkspace> prefillWorkspace;
    bool prefillWorkspaceReported = false;
    // EP plans from a CPU-owned snapshot while cache admissions run. Pending
    // slots are unavailable until their payload-completion event succeeds.
    std::vector<int32_t> epKeySlots, epSlotKeys;
    std::vector<fastllm::MoeFrequencyPolicy::Admission> epPending;
    int prefillOwnerRank = 0, prefillOwnerCount = 1;
    int OwnedExperts(int experts) const {
        return (experts + prefillOwnerCount - 1 - prefillOwnerRank) / prefillOwnerCount;
    }
    uint64_t uploadedExpertBytes = 0;
    fastllm::Data prefillChanges;
    uint64_t prefillStats[8]{};
    int32_t *keyToSlot = nullptr;
    int32_t *hostKeyToSlot = nullptr, *mappedKeyToSlot = nullptr;
    int32_t *slotKeys = nullptr;
    unsigned long long *lastUsed = nullptr;
    unsigned long long *step = nullptr;
    int32_t *routeSlots = nullptr;
    int32_t *missExperts = nullptr;
    int32_t *missSlots = nullptr;
    int32_t *missCount = nullptr;
    unsigned long long *hitCount = nullptr;
    unsigned long long *totalMissCount = nullptr;
    // Contiguous slot pointer tables: gate/down weights, then external scales
    // for native E4M3. Packed block128 needs only the two weight tables.
    void **fp8Pointers = nullptr;
    void **numaPointers = nullptr;
    void *ggufWorkspace = nullptr;
    size_t ggufWorkspaceBytes = 0;
    std::unique_ptr<HybridWorkspace> hybrid;
    std::unique_ptr<PureBatchWorkspace> pureBatch;
    std::shared_ptr<NativeMoeMailbox> nativeMailbox;
    std::shared_ptr<PageableExpertSource> pageableSource;
    std::shared_ptr<NVFP4Split> nvfp4Split;
    std::shared_ptr<FastllmCudaMoeExpertParallel> batchHybrid;
    std::shared_ptr<void> ordinaryPrefill;
    std::array<uint64_t, 8> cooperativeStats{};
    std::array<std::array<uint64_t, 8>, 4> phaseStats{};
    std::unique_ptr<DecodePolicyState> decode;
};

struct CooperativeMoe;
struct MailboxMoe;
struct Glm5TensorParallel;
struct ExpertExchange;
using MoeCacheFamily = std::vector<const fastllm::Data *>;
struct OffloadGroup {
    // Keys are looked up through the lifetime-managed registry before use.
    // Identity of the shared family also prevents a reused Data address from
    // joining an unrelated model after a member has been released.
    std::shared_ptr<const MoeCacheFamily> family;
    std::vector<fastllm::Data *> scopeWeights;
    OffloadLayout layout;
    // GGUF layers keep their actual record size in host storage and share
    // GPU slot partitions with other layers of the same size.
    std::vector<OffloadLayout> layerLayouts;
    std::vector<int> cacheDevices;
    std::vector<size_t> layerHostOffsets;
    size_t totalRecords = 0;
    fastllm::cuda::MappedHostBuffer hostStorage;
    uint8_t *hostRecords = nullptr;
    uint8_t *deviceHostRecords = nullptr;
    std::vector<const fastllm::Data *> tableKeys;
    // When NUMA storage is shared, hostRecords contains only original metadata.
    // The weight shards are borrowed from the model's prefill backend.
    // Canonical opaque CPU matrices: borrowed, never duplicated or repacked.
    std::vector<const fastllm::Data *> rawHostWeights;
    std::vector<const fastllm::Data *> compactHostWeights;
    std::shared_ptr<ExpertExchange> exchange;
    std::vector<void *> numaPointers;
    bool mappedWeights = true;
    bool cpuDecodeReady = false;
    bool nativeStandardGGUF = false;
    bool qwen38FlashNext = false;
    bool allowStreaming = false;
    double budgetFraction = 1.0;
    std::map<int, uint64_t> deviceBudgets;
    bool fullyResident = false;
    fastllm::cuda::SharedExpertLayout sharedLayout;
    // Ordinary GGUF kernels receive canonical records restored on the GPU
    // from these borrowed CPU layouts, without a second full host snapshot.
    std::vector<fastllm_gguf_restore::Record> ggufSources;
    std::unordered_map<int, std::unique_ptr<DeviceCache> > deviceCaches;
    std::shared_ptr<CooperativeMoe> cooperativeHybrid;
    std::shared_ptr<MailboxMoe> mailboxHybrid;
    bool tensorParallelRequested = false;
    std::shared_ptr<Glm5TensorParallel> tensorParallel;
    std::vector<int> expertDevices;
    std::mutex mutex;

    const OffloadLayout &LayerLayout(int tableId) const {
        return layerLayouts.empty() ? layout : layerLayouts[tableId];
    }
};

// This source adapter is format-independent: the cache owns only GPU copies.
void CopyRawHostExpert(const OffloadGroup &group, int table, int expert,
                      uint8_t *destination, cudaStream_t stream) {
    const auto &l=group.LayerLayout(table);
    const size_t key=(size_t(table)*l.experts+expert)*2;
    const bool compact = !group.compactHostWeights.empty();
    const auto &weights = compact ? group.compactHostWeights : group.rawHostWeights;
    checkCudaErrors("Opaque expert gate upload",fastllm::cuda::UploadImmutableHostWeight(
        destination,weights[key]->cpuData,l.gateBytes,false,stream));
    checkCudaErrors("Opaque expert down upload",fastllm::cuda::UploadImmutableHostWeight(
        destination+l.downOffset,weights[key+1]->cpuData,l.downBytes,false,stream));
    if (compact) {
        checkCudaErrors("Compact expert gate scales", cudaMemcpyAsync(destination + l.scalesOffset,
            weights[key]->scales.data(), l.gateScaleBytes, cudaMemcpyHostToDevice, stream));
        checkCudaErrors("Compact expert down scales", cudaMemcpyAsync(destination + l.scalesOffset + l.gateScaleBytes,
            weights[key+1]->scales.data(), l.downScaleBytes, cudaMemcpyHostToDevice, stream));
    }
}
bool PrepareCacheInput(const OffloadLayout &layout, const fastllm::Data &input, fastllm::Data &output) {
    if (layout.weightType==fastllm::EXL3) {
        if (!output.isFake) output.FreeSpace();
        output.FakeFrom(input,0); output.Resize(input.dims); return true;
    }
    return FastllmCudaDeepSeekV41QuantizeActivation(input,output);
}

// A native record can be copied by DMA directly from the sole NUMA owner.
// Layouts that gather columns, scales or row groups retain their adapters.
bool NativeSharedRecords(const OffloadGroup &group) {
    const auto &plan = group.sharedLayout;
    if (!plan.shards || plan.auxiliaryBytes) return false;
    for (const auto &view : plan.weights) {
        if (view.block32Planar || view.rowGroups != 1 || view.sourceOffset || view.tileRows != 1 ||
            view.tileStride != view.rowBytes || view.rowStride != view.rowBytes ||
            view.blockBytes != view.rowBytes || view.blockStride != view.rowBytes) return false;
    }
    return true;
}

// Expert-distributed GLM GGUF caches keep the registered NUMA layout intact.
// Both decode kernels and prefill aliases consume these same complete records.
bool NativeGlmGGUFRecords(const OffloadGroup &group) {
    return !group.expertDevices.empty() && group.layout.glm5 &&
        group.layout.weightType == fastllm::DATA_GGUF_FORMAT && !group.ggufSources.empty();
}

bool NativeStandardGGUFRecords(const OffloadGroup &group) {
    return group.nativeStandardGGUF;
}

void SetStandardGGUFLayout(const OffloadGroup &group, int table, FastllmCudaMoeGGUFCacheView &view) {
    if (!NativeStandardGGUFRecords(group)) return;
    view.numaGateType = group.ggufSources[table].weights[0].type;
    view.numaDownType = group.ggufSources[table].weights[1].type;
}

// Ordinary rows and the IQ R4 layouts read by ProjectionDot/RowDot are valid.
// K-quant R4 and multi-shard quantized rows retain canonical admission.
bool StandardNativeGGUFSupported(const OffloadGroup &group) {
    if (group.layout.deepSeekV41 || group.layout.glm5 || group.ggufSources.empty() || !group.cpuDecodeReady)
        return false;
    auto packed = [](int type) {
        return fastllm_gguf_restore::Ordinary(type) == type ||
            type == GGML_TYPE_IQ2_XXS_R4 || type == GGML_TYPE_IQ2_XS_R4 ||
            type == GGML_TYPE_IQ2_S_R4 || type == GGML_TYPE_IQ3_XXS_R4;
    };
    for (size_t i = 0; i < group.ggufSources.size(); ++i) {
        const auto &source = group.ggufSources[i];
        const auto &layout = group.LayerLayout(i);
        // NUMA partitions FP16 and BF16 by whole rows after interleaving gate/up.
        // Concatenating the shards reproduces the GPU projection layout byte for byte.
        if ((source.shards != 1 && !Is16BitProjectionPair(layout)) || !packed(source.weights[0].type) || !packed(source.weights[1].type) ||
            !FastllmCudaMoeGGUFCacheNumaSupported(source.weights[0].type, source.weights[1].type,
                layout.hidden, layout.inter, 1) ||
            !FastllmCudaMoeGGUFCacheNumaSupported(source.weights[0].type, source.weights[1].type,
                layout.hidden, layout.inter, 32)) return false;
    }
    return true;
}

// The source adapter also serves graph-selected cache misses without CUDA calls on its CPU producer.
#ifndef USE_ROCM
bool NVFP4CpuSplitEnabled() {
    const char *value = std::getenv("FASTLLM_NVFP4_CPU_SPLIT");
    return !value || std::strcmp(value, "0") != 0;
}
#include "fastllm-moe-exchange.cuh"
#endif
#include "fastllm-moe-pageable-source.cuh"

void CopyNativeGGUFExpert(const OffloadGroup &group, int table, int expert,
                          uint8_t *destination, cudaStream_t stream) {
    const auto &source = group.ggufSources[table];
    const size_t base = (size_t(table) * group.layout.experts + expert) * 2 * source.shards;
    for (int part = 0; part < 2; ++part) {
        const auto &weight = source.weights[part];
        const size_t bytes = weight.Bytes() / source.shards;
        for (int node = 0; node < source.shards; ++node)
            checkCudaErrors("MoE native GGUF admission", fastllm::cuda::UploadImmutableHostWeight(
                destination + (part ? group.LayerLayout(table).downOffset : 0) + node * bytes,
                group.numaPointers[base + part * source.shards + node], bytes, group.mappedWeights, stream));
    }
}

void CopyNativeSharedExpert(const OffloadGroup &group, int table, int expert,
                            uint8_t *destination, cudaStream_t stream) {
    const auto &plan = group.sharedLayout;
    const size_t base = (size_t(table) * group.layout.experts + expert) * 2 * plan.shards;
    for (int part = 0; part < 2; ++part) {
        const auto &view = plan.weights[part];
        const size_t bytes = size_t(view.rowsPerShard) * view.rowBytes;
        for (unsigned node = 0; node < plan.shards; ++node)
            checkCudaErrors("MoE native expert DMA", fastllm::cuda::UploadImmutableHostWeight(
                destination + view.destinationOffset + node * bytes,
                group.numaPointers[base + part * plan.shards + node],
                bytes, group.mappedWeights, stream));
    }
}

void DecodeOverlapWorkspace::ConfigureLayout(const OffloadGroup &group, int table, int rows) {
    numaGateType = numaDownType = -1;
    const auto &layout = group.LayerLayout(table);
    if (group.ggufSources.empty() || layout.weightType != fastllm::DATA_GGUF_FORMAT) return;
    const auto &source = group.ggufSources[table];
    // Keep native NUMA records when the projection can decode their packing
    // directly, including IQ2 R4; persistent cache admission stays canonical.
    const bool supported = layout.deepSeekV41
        ? FastllmCudaV41GGUFNumaSupported(layout.gateGgmlType, layout.downGgmlType,
            source.weights[0].type, source.weights[1].type)
        : layout.glm5
        ? FastllmCudaMoeGlm5GGUFCacheNumaSupported(source.weights[0].type,
            source.weights[1].type, layout.hidden, layout.inter)
        : FastllmCudaMoeGGUFCacheNumaSupported(source.weights[0].type,
            source.weights[1].type, layout.hidden, layout.inter, rows);
    if (supported) {
        numaGateType = source.weights[0].type;
        numaDownType = source.weights[1].type;
    }
}

void DecodeOverlapWorkspace::CopyExpert(const OffloadGroup &group, int table,
        int expert, int i, int count) {
    const auto &layout = group.LayerLayout(table);
    auto *destination = records + size_t(i) * layout.recordStride;
    if (i == 0) checkCudaErrors("MoE PCIe start", cudaEventRecord(copyStart, copyStream));
    if (!group.rawHostWeights.empty()) {
        CopyRawHostExpert(group,table,expert,destination,copyStream);
    } else if (NativeSharedRecords(group)) {
        CopyNativeSharedExpert(group, table, expert, destination, copyStream);
    } else if (group.sharedLayout.shards) {
        auto shared = group.sharedLayout;
        size_t bytes[2];
        for (int part = 0; part < 2; ++part) {
            auto &view = shared.weights[part];
            view.shardBytes = view.rowsPerShard / view.tileRows * view.tileStride;
            bytes[part] = size_t(view.shardBytes) * shared.shards;
        }
        auto *auxiliary = sharedUpload + bytes[0] + bytes[1];
        const size_t key = size_t(table) * layout.experts + expert;
        if (shared.auxiliaryBytes) checkCudaErrors("MoE metadata DMA", group.hostStorage.CopyToDeviceAsync(auxiliary,
            group.hostRecords + key * shared.auxiliaryBytes, shared.auxiliaryBytes, copyStream));
        for (int part = 0; part < 2; ++part) {
            const auto &view = shared.weights[part];
            auto *target = sharedUpload + (part ? bytes[0] : 0);
            for (unsigned node = 0; node < shared.shards; ++node)
                checkCudaErrors("MoE shared weight DMA", fastllm::cuda::UploadImmutableHostWeight(target + size_t(node) * view.shardBytes,
                    group.numaPointers[(key * 2 + part) * shared.shards + node], view.shardBytes,
                    group.mappedWeights, copyStream));
            if (splitStages || part == 1)
                fastllm::AssertInFastLLM(fastllm::cuda::CopySharedExpertRecord(shared, nullptr,
                    sharedUpload, sharedUpload + bytes[0], auxiliary, destination, copyStream,
                    splitStages ? part : -1), "MoE shared weight restore failed.");
            if (splitStages && part == 0)
                checkCudaErrors("MoE gate ready", cudaEventRecord(gateReady[i], copyStream));
        }
    } else if (group.ggufSources.empty()) {
        const auto *source = group.hostRecords + group.layerHostOffsets[table] + size_t(expert) * layout.recordStride;
        if (splitStages) {
            const size_t downEnd = layout.weightType == fastllm::DATA_GGUF_FORMAT
                ? layout.recordStride : layout.scalesOffset;
            // Native formats can keep gate scales after the down matrix.
            // They must precede gateReady and must not be rewritten while
            // gate computation reads them on the other stream.
            if (downEnd < layout.recordStride)
                checkCudaErrors("MoE native scales DMA", group.hostStorage.CopyToDeviceAsync(destination + downEnd,
                    source + downEnd, layout.recordStride - downEnd, copyStream));
            checkCudaErrors("MoE gate DMA", group.hostStorage.CopyToDeviceAsync(destination, source,
                layout.downOffset, copyStream));
            checkCudaErrors("MoE gate ready", cudaEventRecord(gateReady[i], copyStream));
            checkCudaErrors("MoE down DMA", group.hostStorage.CopyToDeviceAsync(destination + layout.downOffset,
                source + layout.downOffset, downEnd - layout.downOffset, copyStream));
        } else checkCudaErrors("MoE expert DMA", group.hostStorage.CopyToDeviceAsync(destination, source,
            layout.recordStride, copyStream));
    } else {
        const auto &source = group.ggufSources[table];
        // Direct kernels consume CPU packing in registers. Other formats
        // retain the lossless restore path and its separate upload scratch.
        auto *target = numaGateType >= 0 ? destination : upload;
        // Leave bulk PCIe traffic on the DMA engine so resident expert
        // kernels can occupy the SMs while this expert is in flight.
        const size_t base = (size_t(table) * layout.experts + expert) * 2 * source.shards;
        for (int part = 0; part < 2; ++part) {
            const auto &weight = source.weights[part];
            const size_t bytes = weight.Bytes() / source.shards;
            for (int node = 0; node < source.shards; ++node)
                checkCudaErrors("MoE NUMA expert DMA", fastllm::cuda::UploadImmutableHostWeight(
                    target + (part ? source.downOffset : 0) + node * bytes,
                    group.numaPointers[base + part * source.shards + node],
                    bytes, group.mappedWeights, copyStream));
            if (splitStages && part == 0)
                checkCudaErrors("MoE gate ready", cudaEventRecord(gateReady[i], copyStream));
        }
        if (numaGateType < 0) checkCudaErrors("MoE restore expert", fastllm_gguf_restore::CopyRecords(
            source, nullptr, destination, copyStream, nullptr, nullptr, nullptr, nullptr,
            0, nullptr, -1, upload));
    }
    if (i + 1 == count) checkCudaErrors("MoE PCIe done", cudaEventRecord(copyDone, copyStream));
    checkCudaErrors("MoE expert ready", cudaEventRecord(expertReady[i], copyStream));
}

struct CachedTable {
    OffloadGroup *group;
    int layer;
};

// A new weight encoding supplies a compute adapter and its shape capability;
// the policy, cache admission, CPU overlap and result merge stay unchanged.
// perExpert requests FP32 [topk, hidden] results. Generic adapters leave them
// unweighted; V4.1 includes scores before quantization and uses its own reducer.
// A negative route slot is inactive and must never dereference a weight pointer.
struct SharedCacheStorage {
    bool (*plan)(const OffloadLayout &, fastllm::cuda::SharedExpertLayout &);
    void (*snapshot)(const OffloadLayout &, const fastllm::Data &, const fastllm::Data &, uint8_t *);
    bool (*bind)(const OffloadLayout &, const fastllm::Data &, int, fastllm::cuda::SharedWeightView &);
};

bool RunExl3CachedPrefill(const fastllm::Data &, const fastllm::Data &,
    const fastllm::Data &, fastllm::Data &, fastllm::Data **, int,
    const std::function<void()> &);

struct ExpertCacheBackend {
    fastllm::DataType type;
    bool (*supportsHybrid)(const OffloadLayout &);
    const SharedCacheStorage *storage;
    bool (*compute)(const fastllm::Data &, fastllm::Data &, fastllm::Data &,
                    const OffloadLayout &, const DeviceCache &, const float *, int, float *);
    bool (*prefill)(const fastllm::Data &, const fastllm::Data &, const fastllm::Data &,
                    fastllm::Data &, fastllm::Data **, int, const std::function<void()> &) = nullptr;
};
const ExpertCacheBackend *FindExpertCacheBackend(fastllm::DataType type);

bool PlanSharedNVFP4(const OffloadLayout &l, fastllm::cuda::SharedExpertLayout &plan) {
    if (l.gateBlockK != 1 || l.downBlockK != 1 || l.gateBlockM != 16 ||
        l.downBlockM != 16) return false;
    const uint32_t gate = l.gateBytes - fastllm::GetNVFP4WeightBytes(l.inter * 2, l.hidden);
    const uint32_t down = l.downBytes - fastllm::GetNVFP4WeightBytes(l.hidden, l.inter);
    plan.auxiliary[0] = {0, uint32_t(fastllm::GetNVFP4WeightBytes(l.inter * 2, l.hidden)), gate};
    plan.auxiliary[1] = {gate, uint32_t(l.downOffset + fastllm::GetNVFP4WeightBytes(l.hidden, l.inter)), down};
    // Include zero padding in the final span to retain aligned 16-byte loads.
    plan.auxiliary[2] = {gate + down, uint32_t(l.scalesOffset), 16};
    plan.auxiliaryBytes = gate + down + 16;
    return true;
}

void SnapshotNVFP4Metadata(const OffloadLayout &l, const fastllm::Data &gate,
                          const fastllm::Data &down, uint8_t *record) {
    const size_t gateBytes = l.gateBytes - fastllm::GetNVFP4WeightBytes(l.inter * 2, l.hidden);
    const size_t downBytes = l.downBytes - fastllm::GetNVFP4WeightBytes(l.hidden, l.inter);
    memcpy(record, fastllm::GetNVFP4ScaleData(gate), gateBytes);
    memcpy(record + gateBytes, fastllm::GetNVFP4ScaleData(down), downBytes);
    memcpy(record + gateBytes + downBytes, gate.scales.data(), 2 * sizeof(float));
    memcpy(record + gateBytes + downBytes + 2 * sizeof(float), down.scales.data(), sizeof(float));
    memset(record + gateBytes + downBytes + 3 * sizeof(float), 0, sizeof(float));
}

bool BindSharedNVFP4(const OffloadLayout &l, const fastllm::Data &w, int part,
                     fastllm::cuda::SharedWeightView &view) {
    const int columns = part == 0 ? l.hidden : l.inter;
    if (w.blockK != 1 || w.blockM != 16) return false;
    view.rowBytes = (columns + 1) / 2;
    if (w.dataType == fastllm::DataType::NVFP4_BLOCK_16_PLANAR) {
        view.tileRows = fastllm::NVFP4_PLANAR_TILE_ROWS;
        view.tileStride = view.tileRows * ((columns + 15) / 16) * 12;
        view.rowStride = ((columns + 15) / 16) * 8;
        view.blockBytes = view.blockStride = view.rowStride;
    } else if (w.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
        view.tileStride = view.rowStride = fastllm::GetDataBytes(w.dataType, 1, columns);
        view.sourceOffset = sizeof(float);
        view.blockBytes = 8;
        view.blockStride = 9;
    } else if (w.dataType == fastllm::DataType::NVFP4_BLOCK_16) {
        view.tileStride = view.rowStride = ((columns + 15) / 16) * 12;
        view.blockBytes = 8; view.blockStride = 12;
    } else return false;
    return true;
}

bool PlanSharedV41(const OffloadLayout &l, fastllm::cuda::SharedExpertLayout &) {
    return l.deepSeekV41 && !(l.hidden % 32) && !(l.inter % 32);
}

bool PlanSharedGlm5(const OffloadLayout &l, fastllm::cuda::SharedExpertLayout &) {
    return l.glm5 && l.weightType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
        l.hidden % 128 == 0 && l.inter % 128 == 0;
}
bool BindSharedGlm5(const OffloadLayout &l, const fastllm::Data &w, int,
                   fastllm::cuda::SharedWeightView &view) {
    if (w.dataType != fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
        w.numasData.empty() || l.inter % (128 * w.numasData.size())) return false;
    view.rowBytes = fastllm::GetDataBytes(w.dataType, 1, w.dims[1]);
    // The GLM adapter reads gate/up pairs in NUMA order, including in resident
    // cache records. No canonical-row restoration or host snapshot is needed.
    view.rowGroups = 1;
    view.rowStride = view.tileStride = view.blockBytes = view.blockStride = view.rowBytes;
    return true;
}
void SnapshotV41(const OffloadLayout &, const fastllm::Data &, const fastllm::Data &, uint8_t *) {}
bool BindSharedV41(const OffloadLayout &l, const fastllm::Data &w, int,
                   fastllm::cuda::SharedWeightView &view) {
    // CPU activation tasks must not split one block across NUMA shards.
    if (w.dataType != fastllm::DataType::NVFP4_BLOCK_32_E8M0 || w.numasData.empty() ||
        l.inter % (32 * w.numasData.size())) return false;
    view.rowBytes = fastllm::GetDataBytes(w.dataType, 1, w.dims[1]);
    view.tileStride = view.rowStride = view.blockBytes = view.blockStride = view.rowBytes;
    return true;
}

bool PlanSharedV41GGUF(const OffloadLayout &l, fastllm::cuda::SharedExpertLayout &) {
    return l.deepSeekV41 && l.gateGgmlType == GGML_TYPE_Q2_K_R4 &&
        l.downGgmlType == GGML_TYPE_Q4_K_R4 && !(l.hidden % 256) && !(l.inter % 256);
}
void SnapshotV41GGUF(const OffloadLayout &, const fastllm::Data &, const fastllm::Data &, uint8_t *) {}
bool BindSharedV41GGUF(const OffloadLayout &l, const fastllm::Data &w, int part,
                       fastllm::cuda::SharedWeightView &view) {
    if (w.dataType != fastllm::DATA_GGUF_FORMAT || w.numasData.empty() ||
        w.ggmlType != (part ? l.downGgmlType : l.gateGgmlType) ||
        w.dims[0] % (4 * w.numasData.size())) return false;
    // Copy R4 bytes as a contiguous blob. Row-group restoration would corrupt
    // its four-row packing; the V4.1 GPU kernel reads the cross-interleaved rows.
    view.rowGroups = 1;
    view.rowBytes = fastllm::GetDataBytes(static_cast<fastllm::DataType>(
        int(fastllm::DATA_GGUF_FORMAT) + w.ggmlType), 1, w.dims[1]);
    view.tileStride = view.rowStride = view.blockBytes = view.blockStride = view.rowBytes;
    return true;
}

bool PlanSharedFP8(const OffloadLayout &l, fastllm::cuda::SharedExpertLayout &plan) {
    if (l.weightType == fastllm::DataType::FP8_E4M3) {
        if ((l.gateBlockM != 128 && l.gateBlockM != l.hidden) ||
            (l.downBlockM != 128 && l.downBlockM != l.inter)) return false;
        plan.auxiliaryBytes = AlignUp(l.gateScaleBytes + l.downScaleBytes, 16);
        plan.auxiliary[0] = {0, uint32_t(l.scalesOffset), plan.auxiliaryBytes};
    }
    return true;
}

void SnapshotFP8Metadata(const OffloadLayout &l, const fastllm::Data &gate,
                        const fastllm::Data &down, uint8_t *record) {
    if (!l.gateScaleBytes) return;
    memcpy(record, gate.scales.data(), l.gateScaleBytes);
    memcpy(record + l.gateScaleBytes, down.scales.data(), l.downScaleBytes);
    const size_t bytes = l.gateScaleBytes + l.downScaleBytes;
    memset(record + bytes, 0, AlignUp(bytes, 16) - bytes);
}

bool BindSharedFP8(const OffloadLayout &l, const fastllm::Data &w, int part,
                   fastllm::cuda::SharedWeightView &view) {
    const uint32_t columns = part == 0 ? l.hidden : l.inter;
    if (l.weightType == fastllm::DataType::FP8_E4M3_BLOCK_128) {
        // Identical packed row payload; generic math restores gate/up halves.
        if (w.dataType != l.weightType) return false;
        view.rowBytes = fastllm::GetDataBytes(w.dataType, 1, columns);
        view.tileStride = view.rowStride = view.blockBytes = view.blockStride = view.rowBytes;
        // Scored BF16 kernels read native gate/up pairs. Ordinary FP8 retains
        // its canonical [gate, up] adapter and unchanged arithmetic.
        if (l.glm5 || l.deepSeekV41) view.rowGroups = 1;
    } else {
        const int block = part == 0 ? l.gateBlockM : l.downBlockM;
        const auto expected = block == 128 ? fastllm::DataType::FP8_E4M3_BLOCK_128
                                         : fastllm::DataType::FP8_E4M3_PERCHANNEL;
        if (w.dataType != expected) return false;
        view.rowBytes = columns;
        view.blockBytes = block;
        view.blockStride = block + sizeof(float);
        view.tileStride = view.rowStride = fastllm::GetDataBytes(w.dataType, 1, columns);
    }
    return true;
}

bool AppendNumaPointers(const fastllm::Data &weight, std::vector<void *> &pointers, bool &allMapped) {
    for (uint8_t *source : weight.numasData) {
        void *mapped = nullptr;
        if (!source || (reinterpret_cast<uintptr_t>(source) & 15)) return false;
        if (!weight.isPinned) allMapped = false;
        else if (cudaHostGetDevicePointer(&mapped, source, 0) != cudaSuccess || !mapped) {
            cudaGetLastError();
            allMapped = false;
        }
        pointers.push_back(source);
    }
    return true;
}

bool BindNumaWeights(OffloadGroup &group, const std::vector<fastllm::Data *> &weights,
                     const SharedCacheStorage &storage) {
    const OffloadLayout &layout = group.layout;
    const int nodes = weights.front()->numasData.size();
    if (nodes <= 0 || (layout.inter * 2) % nodes || layout.hidden % nodes) return false;
    auto &plan = group.sharedLayout;
    plan.shards = nodes;
    plan.recordBytes = layout.recordStride;
    for (int part = 0; part < 2; ++part) {
        auto &view = plan.weights[part];
        view.rows = part == 0 ? layout.inter * 2 : layout.hidden;
        view.rowsPerShard = view.rows / nodes;
        view.rowGroups = part == 0 ? 2 : 1;
        view.destinationOffset = part == 0 ? 0 : layout.downOffset;
        if (!storage.bind(layout, *weights[part], part, view)) return false;
        view.block32Planar = layout.planarMxfp4;
    }
    if (!plan.Prepare()) return false;
    std::vector<void *> pointers;
    pointers.reserve(weights.size() * nodes);
    for (size_t index = 0; index < weights.size(); ++index) {
        const fastllm::Data &weight = *weights[index];
        const int part = index % 2;
        const int rows = part == 0 ? 2 * layout.inter : layout.hidden;
        const int columns = part == 0 ? layout.hidden : layout.inter;
        if (weight.dataType != weights[part]->dataType ||
            weight.blockK != weights[part]->blockK || weight.blockM != weights[part]->blockM ||
            weight.dims.size() != 2 || weight.dims[0] != rows || weight.dims[1] != columns ||
            weight.dataDevice != fastllm::DataDevice::CPU ||
            weight.cpuData != nullptr ||
            weight.numasData.size() != size_t(nodes)) return false;
        if (!AppendNumaPointers(weight, pointers, group.mappedWeights)) return false;
    }
    group.numaPointers = std::move(pointers);
    return true;
}

int GGUFCacheType(const fastllm::Data *weight) {
    if (!weight) return -1;
    if (weight->dataType == fastllm::DataType::DATA_GGUF_FORMAT) return weight->ggmlType;
    // Native 16-bit experts use the matching GGUF row kernel without conversion.
    if (weight->dataType == fastllm::FLOAT16) return GGML_TYPE_F16;
    if (weight->dataType == fastllm::BFLOAT16) return GGML_TYPE_BF16;
    if (weight->isGGUFData && weight->dataType == fastllm::FLOAT32) return GGML_TYPE_F32;
    return -1;
}

bool CanShareGGUFWeights(const FastllmCudaMoeCacheLayer *layers, int count) {
#ifdef USE_NUMAS
    for (int layer = 0; layer < count; ++layer) {
        for (int index = 2; index < layers[layer].weightsBatch; ++index) {
            const auto &weight = *layers[layer].weights[index];
            const int original = GGUFCacheType(&weight);
            if (original < 0) return false;
            if (weight.dataType != fastllm::DATA_GGUF_FORMAT) continue;
            int type = original;
            if (!weight.IsRepacked && !weight.disableGGUFRepack &&
                !fastllm::GetEnableAMX()) {
                if (auto *repack = get_repack_info(static_cast<ggml_type>(type))) type = repack->new_type;
            }
            // Unsupported CPU packing keeps the existing snapshot fallback.
            if (fastllm_gguf_restore::Ordinary(type) != original) return false;
        }
    }
    return true;
#else
    return false;
#endif
}

bool BindPackedHostWeights(OffloadGroup &group, const std::vector<fastllm::Data *> &weights) {
    const int nodes = weights.front()->numasData.size();
    if (nodes <= 0) return false;
    group.numaPointers.reserve(weights.size() * nodes);
    for (int layer = 0; layer < int(group.layerLayouts.size()); ++layer) {
        const auto &layout = group.LayerLayout(layer);
        fastllm_gguf_restore::Record source;
        source.shards = nodes;
        source.downOffset = layout.downOffset;
        source.stride = layout.recordStride;
        for (int expert = 0; expert < layout.experts; ++expert) {
            for (int part = 0; part < 2; ++part) {
                const auto &weight = *weights[(size_t(layer) * layout.experts + expert) * 2 + part];
                const int rows = part ? layout.hidden : 2 * layout.inter;
                const int columns = part ? layout.inter : layout.hidden;
                const size_t bytes = part ? layout.downBytes : layout.gateBytes;
                if (weight.dataType == fastllm::EXL3) {
                    if (weight.numasData.size() != size_t(nodes) || weight.cpuData ||
                        weight.GetBytes() != bytes || weight.dims != std::vector<int>({rows, columns}) ||
                        weight.blockM != (part ? 1 : 2) || rows / weight.blockM % (16 * nodes) ||
                        columns % (16 * nodes)) return false;
                    if (!expert) source.weights[part] = {-1, rows, columns, 0, weight.blockK, weight.blockM};
                    else if (source.weights[part].exl3Bits != weight.blockK) return false;
                    if (!AppendNumaPointers(weight, group.numaPointers, group.mappedWeights)) return false;
                    continue;
                }
                const int sourceType = weight.dataType == fastllm::NVFP4_BLOCK_32_E8M0
                    ? fastllm_gguf_restore::kNativeMxfp4 : GGUFCacheType(&weight);
                if (weight.numasData.size() != size_t(nodes) || rows % nodes ||
                    weight.cpuData || weight.GetBytes() != bytes ||
                    weight.dims.size() != 2 || weight.dims[0] != rows || weight.dims[1] != columns ||
                    fastllm_gguf_restore::Ordinary(sourceType) !=
                        (part ? layout.downGgmlType : layout.gateGgmlType)) return false;
                if (sourceType != fastllm_gguf_restore::kNativeMxfp4 &&
                    fastllm_gguf_restore::Ordinary(sourceType) != sourceType &&
                    (rows % (4 * nodes) || columns % 256)) return false;
                if (!expert) source.weights[part] = {sourceType, rows, columns, bytes / rows};
                else if (source.weights[part].type != sourceType) return false;
                if (!AppendNumaPointers(weight, group.numaPointers, group.mappedWeights)) return false;
            }
        }
        group.ggufSources.push_back(source);
    }
    return true;
}

std::mutex &RegistryMutex() {
    static auto *mutex = new std::mutex();
    return *mutex;
}

std::vector<std::unique_ptr<OffloadGroup> > &Groups() {
    // CUDA may already be unloading when ordinary static destructors run.
    // Process-lifetime ownership mirrors the other CUDA MoE registries.
    static auto *groups =
        new std::vector<std::unique_ptr<OffloadGroup> >();
    return *groups;
}

std::unordered_map<const fastllm::Data *, CachedTable> &TableRegistry() {
    static auto *registry =
        new std::unordered_map<const fastllm::Data *, CachedTable>();
    return *registry;
}

bool ValidateV41GGUFPair(fastllm::Data *gate, fastllm::Data *down,
                         const OffloadLayout *expected, OffloadLayout &observed) {
    if (!gate || !down || gate->dataType != fastllm::DATA_GGUF_FORMAT ||
        down->dataType != fastllm::DATA_GGUF_FORMAT ||
        gate->ggmlType != GGML_TYPE_Q2_K_R4 || down->ggmlType != GGML_TYPE_Q4_K_R4 ||
        !gate->IsRepacked || !down->IsRepacked || gate->numasData.empty() || down->numasData.empty() ||
        gate->dataDevice != fastllm::DataDevice::CPU || down->dataDevice != fastllm::DataDevice::CPU ||
        gate->dims.size() != 2 || down->dims.size() != 2 ||
        down->dims[0] <= 0 || down->dims[1] <= 0 || down->dims[1] > INT_MAX / 2 ||
        gate->dims[0] != 2 * down->dims[1] || gate->dims[1] != down->dims[0] ||
        gate->dims[1] % 256 || down->dims[1] % 256) return false;
    observed.weightType = fastllm::DATA_GGUF_FORMAT;
    observed.deepSeekV41 = true;
    observed.gateGgmlType = gate->ggmlType;
    observed.downGgmlType = down->ggmlType;
    observed.hidden = gate->dims[1]; observed.inter = down->dims[1];
    observed.gateBytes = gate->GetBytes(); observed.downBytes = down->GetBytes();
    observed.downOffset = AlignUp(observed.gateBytes, 16);
    observed.scalesOffset = AlignUp(observed.downOffset + observed.downBytes, 16);
    observed.recordStride = AlignUp(observed.scalesOffset, 128);
    return !expected || (expected->weightType == observed.weightType && expected->deepSeekV41 &&
        expected->gateGgmlType == observed.gateGgmlType && expected->downGgmlType == observed.downGgmlType &&
        expected->hidden == observed.hidden && expected->inter == observed.inter &&
        expected->gateBytes == observed.gateBytes && expected->downBytes == observed.downBytes);
}

// The cache format is independent of the host representation of either
// projection. Native block32 FP4 is losslessly restored to GGUF MXFP4 on admission.
int V41CanonicalGGUFType(const fastllm::Data *weight) {
    if (!weight) return -1;
    if (weight->dataType == fastllm::DATA_GGUF_FORMAT)
        return fastllm_gguf_restore::Ordinary(weight->ggmlType);
    if (weight->dataType == fastllm::NVFP4_BLOCK_32_E8M0 &&
        weight->blockK == 1 && weight->blockM == 32) return GGML_TYPE_MXFP4;
    return -1;
}

// NUMA may repack K-quants and interleave gate/up rows. Restore their original
// quantized bytes on cache admission; no duplicate host weights or FP16 expansion.
bool ValidateV41CanonicalGGUFPair(fastllm::Data *gate, fastllm::Data *down,
                                  const OffloadLayout *expected, OffloadLayout &observed) {
    const int gateType = V41CanonicalGGUFType(gate), downType = V41CanonicalGGUFType(down);
    if (gateType < 0 || downType < 0 ||
        gate->dataDevice != fastllm::CPU || down->dataDevice != fastllm::CPU ||
        gate->numasData.empty() || down->numasData.empty() ||
        gate->dims.size() != 2 || down->dims.size() != 2 ||
        down->dims[0] <= 0 || down->dims[1] <= 0 || down->dims[1] > INT_MAX/2 ||
        gate->dims[0] != 2*down->dims[1] || gate->dims[1] != down->dims[0] ||
        gate->dims[1]%256 || down->dims[1]%256) return false;
    observed.weightType = fastllm::DATA_GGUF_FORMAT;
    observed.deepSeekV41 = true;
    observed.gateGgmlType = gateType;
    observed.downGgmlType = downType;
    if (!FastllmCudaV41GGUFSupported(observed.gateGgmlType, observed.downGgmlType)) return false;
    observed.hidden = gate->dims[1]; observed.inter = down->dims[1];
    observed.gateBytes = size_t(gate->dims[0])*ggml_row_size(ggml_type(observed.gateGgmlType), observed.hidden);
    observed.downBytes = size_t(down->dims[0])*ggml_row_size(ggml_type(observed.downGgmlType), observed.inter);
    if (gate->GetBytes() != observed.gateBytes || down->GetBytes() != observed.downBytes) return false;
    observed.downOffset = AlignUp(observed.gateBytes, 16);
    observed.scalesOffset = AlignUp(observed.downOffset + observed.downBytes, 16);
    observed.recordStride = AlignUp(observed.scalesOffset, 128);
    return !expected || (expected->weightType == observed.weightType && expected->deepSeekV41 &&
        expected->gateGgmlType == observed.gateGgmlType && expected->downGgmlType == observed.downGgmlType &&
        expected->hidden == observed.hidden && expected->inter == observed.inter &&
        expected->gateBytes == observed.gateBytes && expected->downBytes == observed.downBytes);
}

bool ValidateWeightPair(fastllm::Data *gate, fastllm::Data *down,
                        const OffloadLayout *expected,
                        OffloadLayout &observed, bool exchangeValidated = false, bool shareNative16 = false) {
    if (gate && gate->dataType==fastllm::EXL3) {
        if (!down || down->dataType!=fastllm::EXL3 || gate->isDiskWeight || down->isDiskWeight ||
            (!gate->cpuData && gate->numasData.empty()) || (!down->cpuData && down->numasData.empty()) ||
            gate->dataDevice!=fastllm::CPU || down->dataDevice!=fastllm::CPU ||
            gate->dims.size()!=2 || down->dims.size()!=2 || gate->blockM!=2 || down->blockM!=1 ||
            gate->dims[0]!=2*down->dims[1] || gate->dims[1]!=down->dims[0] ||
            gate->dims[1]<=0 || down->dims[1]<=0 || gate->dims[1]%128 || down->dims[1]%128 ||
            gate->dims[1]>8192 || down->dims[1]>8192 ||
            !fastllm::Exl3BitRateSupported(gate->blockK) || !fastllm::Exl3BitRateSupported(down->blockK)) return false;
        observed.weightType=fastllm::EXL3; observed.hidden=gate->dims[1]; observed.inter=down->dims[1];
        observed.gateBlockK=gate->blockK; observed.downBlockK=down->blockK;
        observed.gateBlockM=2; observed.downBlockM=1;
        observed.gateBytes=gate->GetBytes(); observed.downBytes=down->GetBytes();
        observed.downOffset=AlignUp(observed.gateBytes,16);
        observed.scalesOffset=observed.downOffset+observed.downBytes;
        observed.recordStride=AlignUp(observed.scalesOffset,128);
        return !expected || (expected->weightType==observed.weightType && expected->hidden==observed.hidden &&
            expected->inter==observed.inter && expected->gateBlockK==observed.gateBlockK &&
            expected->downBlockK==observed.downBlockK && expected->recordStride==observed.recordStride);
    }
    auto isNative16 = [](const fastllm::Data *w) {
        return w && !w->isGGUFData && (w->dataType == fastllm::FLOAT16 || w->dataType == fastllm::BFLOAT16);
    };
    const bool native16 = isNative16(gate) || isNative16(down);
    if (native16 && (!shareNative16 || !gate || !down ||
        gate->dataType != down->dataType || (exchangeValidated && gate->dataType != fastllm::FLOAT16))) return false;
    const int gateType = GGUFCacheType(gate), downType = GGUFCacheType(down);
    if (gateType >= 0 && downType >= 0) {
        if (gate->dataDevice != fastllm::DataDevice::CPU ||
            down->dataDevice != fastllm::DataDevice::CPU ||
            (!gate->cpuData && !(native16 && !gate->numasData.empty())) ||
            (!down->cpuData && !(native16 && !down->numasData.empty())) ||
            (gate->dataType == fastllm::DataType::DATA_GGUF_FORMAT && !gate->ggmlTensor) ||
            (down->dataType == fastllm::DataType::DATA_GGUF_FORMAT && !down->ggmlTensor) ||
            gate->IsRepacked || down->IsRepacked ||
            gate->dims.size() != 2 || down->dims.size() != 2 ||
            down->dims[0] <= 0 || down->dims[1] <= 0 || down->dims[1] > INT_MAX / 2 ||
            gate->dims[0] != 2 * down->dims[1] || gate->dims[1] != down->dims[0] ||
            !FastllmCudaMoeGGUFCacheSupported(gateType, gate->dims[1]) ||
            !FastllmCudaMoeGGUFCacheSupported(downType, down->dims[1])) return false;
        observed.weightType = fastllm::DataType::DATA_GGUF_FORMAT;
        observed.gateGgmlType = gateType;
        observed.downGgmlType = downType;
        observed.hidden = gate->dims[1];
        observed.inter = down->dims[1];
        observed.gateBytes = gate->GetBytes();
        observed.downBytes = down->GetBytes();
        observed.downOffset = AlignUp(observed.gateBytes, 16);
        observed.scalesOffset = AlignUp(observed.downOffset + observed.downBytes, 16);
        observed.recordStride = AlignUp(observed.scalesOffset, 128);
        return observed.gateBytes == size_t(gate->dims[0]) * ggml_row_size(static_cast<ggml_type>(gateType), gate->dims[1]) &&
            observed.downBytes == size_t(down->dims[0]) * ggml_row_size(static_cast<ggml_type>(downType), down->dims[1]) &&
            (!expected || (expected->weightType == observed.weightType &&
             expected->gateGgmlType == observed.gateGgmlType &&
             expected->downGgmlType == observed.downGgmlType &&
             expected->hidden == observed.hidden && expected->inter == observed.inter &&
             expected->gateBytes == observed.gateBytes && expected->downBytes == observed.downBytes));
    }
    if (gate == nullptr || down == nullptr ||
        (gate->dataType != fastllm::DataType::NVFP4_BLOCK_16_E4M3 &&
         gate->dataType != fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
         gate->dataType != fastllm::DataType::FP8_E4M3 &&
         gate->dataType != fastllm::DataType::FP8_E4M3_BLOCK_128 &&
         gate->dataType != fastllm::DataType::NVFP4_BLOCK_32_E8M0) ||
        down->dataType != gate->dataType ||
        gate->dataDevice != fastllm::DataDevice::CPU ||
        down->dataDevice != fastllm::DataDevice::CPU ||
        (!exchangeValidated && (gate->cpuData == nullptr || down->cpuData == nullptr) &&
         ((gate->dataType != fastllm::DataType::NVFP4_BLOCK_32_E8M0 &&
           gate->dataType != fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
           gate->dataType != fastllm::DataType::FP8_E4M3_BLOCK_128) ||
          gate->numasData.empty() || down->numasData.empty())) ||
        gate->dims.size() != 2 || down->dims.size() != 2 ||
        gate->dims[0] <= 0 || gate->dims[1] <= 0 ||
        down->dims[0] <= 0 || down->dims[1] <= 0 ||
        down->dims[1] > INT_MAX / 2 ||
        gate->dims[0] != down->dims[1] * 2 ||
        gate->dims[1] != down->dims[0]) {
        return false;
    }

    observed.weightType = gate->dataType;
    if (gate->dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0 &&
        ((gate->dims[1] % 32) || (down->dims[1] % 32) ||
         gate->blockM != 32 || down->blockM != 32)) return false;
    const bool block128 = gate->dataType == fastllm::DataType::FP8_E4M3_BLOCK_128;
    if (!block128 && (gate->blockK <= 0 || gate->blockM <= 0 ||
                     down->blockK <= 0 || down->blockM <= 0)) return false;
    if (gate->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3 &&
        (gate->scales.size() != 2 || down->scales.size() != 1)) return false;
    observed.hidden = gate->dims[1];
    observed.inter = down->dims[1];
    observed.gateBlockK = block128 ? 1 : gate->blockK;
    observed.gateBlockM = block128 ? 128 : gate->blockM;
    observed.downBlockK = block128 ? 1 : down->blockK;
    observed.downBlockM = block128 ? 128 : down->blockM;
    // Existing indexed FP8 kernels load four weights at a time. Keep their
    // alignment and scale-block assumptions explicit; unsupported layouts
    // retain the configured backend rather than issuing misaligned reads.
    if (observed.weightType != fastllm::DataType::NVFP4_BLOCK_16_E4M3 &&
        ((observed.hidden & 3) || (observed.inter & 3) ||
         (observed.gateBlockM & 3) || (observed.downBlockM & 3))) return false;
    // The existing packed block128 indexed kernels expect complete blocks.
    if (block128 && ((observed.hidden & 127) || (observed.inter & 127))) return false;
    observed.gateScaleCols =
        (observed.hidden + observed.gateBlockM - 1) /
        observed.gateBlockM;
    observed.downScaleCols =
        (observed.inter + observed.downBlockM - 1) /
        observed.downBlockM;
    observed.gateBytes = gate->GetBytes();
    observed.downBytes = down->GetBytes();
    observed.downOffset = AlignUp(observed.gateBytes, 16);
    observed.scalesOffset =
        AlignUp(observed.downOffset + observed.downBytes, 16);
    if (gate->dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3) {
        observed.gateScaleBytes = 2 * sizeof(float);
        observed.downScaleBytes = sizeof(float);
    } else if (gate->dataType == fastllm::DataType::FP8_E4M3) {
        const size_t gateScaleCount =
            ((size_t(gate->dims[0]) - 1) / gate->blockK + 1) * observed.gateScaleCols;
        const size_t downScaleCount =
            ((size_t(down->dims[0]) - 1) / down->blockK + 1) * observed.downScaleCols;
        if (gate->scales.size() != gateScaleCount || down->scales.size() != downScaleCount)
            return false;
        observed.gateScaleBytes = gateScaleCount * sizeof(float);
        observed.downScaleBytes = downScaleCount * sizeof(float);
    }
    // All formats retain 128-byte alignment at every host record boundary.
    observed.recordStride = AlignUp(observed.scalesOffset +
        observed.gateScaleBytes + observed.downScaleBytes, 128);
    if (observed.gateBytes == 0 || observed.downBytes == 0) {
        return false;
    }
    if (expected == nullptr) {
        return true;
    }
    return expected->weightType == observed.weightType &&
           expected->hidden == observed.hidden &&
           expected->inter == observed.inter &&
           expected->gateBlockK == observed.gateBlockK &&
           expected->gateBlockM == observed.gateBlockM &&
           expected->downBlockK == observed.downBlockK &&
           expected->downBlockM == observed.downBlockM &&
           expected->gateBytes == observed.gateBytes &&
           expected->downBytes == observed.downBytes &&
           expected->downOffset == observed.downOffset &&
           expected->scalesOffset == observed.scalesOffset &&
           expected->gateScaleBytes == observed.gateScaleBytes &&
           expected->downScaleBytes == observed.downScaleBytes &&
           expected->recordStride == observed.recordStride;
}

uint64_t DeviceCacheBudgetBytes(int device) {
    const std::string name = "FASTLLM_MOE_CUDA_CACHE_BYTES_" + std::to_string(device);
    const char *value = std::getenv(name.c_str());
    if (!value || !*value) return fastllm::GetMoeCudaCacheDeviceBytes(device);
    uint64_t bytes = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9' || bytes > (UINT64_MAX - uint64_t(*p - '0')) / 10) {
            std::fprintf(stderr, "[Fastllm] Invalid %s: expected unsigned decimal bytes; "
                "disabling expert cache on CUDA device %d.\n", name.c_str(), device);
            return 0;
        }
        bytes = bytes * 10 + uint64_t(*p - '0');
    }
    return bytes;
}

size_t RequestedSlots(size_t recordStride, size_t totalRecords,
                      uint64_t bytes = fastllm::GetMoeCudaCacheBytes()) {
    if (bytes == 0 || recordStride == 0) {
        return 0;
    }
    const uint64_t slots = bytes / recordStride;
    return slots >= totalRecords
        ? totalRecords : static_cast<size_t>(slots);
}

size_t DeviceMemoryReserveBytes(size_t totalBytes) {
    // Keep enough room for activations, CUDA Graph pools, and allocator
    // bookkeeping without imposing a fixed multi-GiB penalty on small GPUs.
    return std::min(
        kMaxDeviceMemoryReserveBytes,
        std::max(kMinDeviceMemoryReserveBytes,
                 totalBytes / kDeviceMemoryReserveDivisor));
}

void ReleaseDeviceCache(DeviceCache &cache) {
    fastllm::AssertInFastLLM(cache.prefillWorkspace.expired(), "releasing an active MoE workspace owner");
    if (cache.device >= 0) {
        cudaSetDevice(cache.device);
    }
    if (cache.admissionStream) cudaStreamSynchronize(cache.admissionStream);
    cache.ordinaryPrefill.reset();
    cache.nativeMailbox.reset();
    cache.hybrid.reset();
    cache.batchHybrid.reset();
    cache.decode.reset();
    cache.pageableSource.reset();
    cache.elastic.reset();
    cudaFree(cache.liveSpans);
    if (cache.storage) cache.storage.reset();
    else if (!cache.borrowedRecords) cudaFree(cache.records);
    cudaFree(cache.slotOffsets);
    cudaFree(cache.keyToSlot);
    cudaFreeHost(cache.hostKeyToSlot);
    cudaFree(cache.slotKeys);
    cudaFree(cache.lastUsed);
    cudaFree(cache.step);
    cudaFree(cache.routeSlots);
    cudaFree(cache.missExperts);
    cudaFree(cache.missSlots);
    cudaFree(cache.missCount);
    cudaFree(cache.hitCount);
    cudaFree(cache.totalMissCount);
    cudaFree(cache.fp8Pointers);
    cudaFree(cache.numaPointers);
    cudaFree(cache.ggufWorkspace);
    if (cache.admissionDone) cudaEventDestroy(cache.admissionDone);
    if (cache.frequencyUploadBegin) cudaEventDestroy(cache.frequencyUploadBegin);
    if (cache.frequencyUploadEnd) cudaEventDestroy(cache.frequencyUploadEnd);
    if (cache.frequencyReadersDone) cudaEventDestroy(cache.frequencyReadersDone);
    cudaFreeHost(cache.frequencyHostChanges);
    if (cache.admissionStream) cudaStreamDestroy(cache.admissionStream);
    cache = DeviceCache();
}

void PrintDeviceCacheStats(const DeviceCache &cache, const OffloadLayout &layout) {
    if (!cache.ready || cache.hitCount == nullptr ||
        cache.totalMissCount == nullptr) {
        return;
    }
    cudaSetDevice(cache.device);
    unsigned long long hits = 0;
    unsigned long long misses = 0;
    const cudaError_t hitState = cudaMemcpy(
        &hits, cache.hitCount, sizeof(hits), cudaMemcpyDeviceToHost);
    const cudaError_t missState = cudaMemcpy(
        &misses, cache.totalMissCount, sizeof(misses),
        cudaMemcpyDeviceToHost);
    if (hitState != cudaSuccess || missState != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const unsigned long long routes = hits + misses;
    const double hitRate = routes == 0 ? 0.0 :
        100.0 * static_cast<double>(hits) /
            static_cast<double>(routes);
    std::fprintf(
        stderr,
        "[Fastllm] %s GPU expert cache stats cuda:%d: "
        "%llu hits, %llu misses, %.3f%% hit rate, %d slots.\n",
        FormatName(layout), cache.device, hits, misses, hitRate, cache.LiveCount());
    // The device counters above exclude experts dispatched to the host.
    static constexpr const char *names[] = {"decode", "verify", "draft", "small prefill"};
    for (size_t i = 0; i < cache.phaseStats.size(); ++i) {
        const auto &s = cache.phaseStats[i];
        if (!s[1]) continue;
        std::fprintf(stderr, "[Fastllm] MoE %s cuda:%d: %llu routes, %.2f%% resident, %.2f%% CPU.\n",
                     names[i], cache.device, (unsigned long long)s[1], 100.0*s[2]/s[1], 100.0*s[5]/s[1]);
    }
    if (cache.decode) {
        const auto &policy = cache.decode->policy;
        std::fprintf(stderr, "[Fastllm] MoE decode policy: %llu hybrid steps, %llu GPU steps.\n",
            (unsigned long long)policy.hybridSteps, (unsigned long long)policy.gpuSteps);
    }
}

bool AllocateOne(void **pointer, size_t bytes) {
    *pointer = nullptr;
    return bytes > 0 && cudaMalloc(pointer, bytes) == cudaSuccess &&
           *pointer != nullptr;
}

bool PrepareFp8SlotPointers(DeviceCache &cache, const OffloadLayout &layout) {
    const int tables = Fp8PointerTableCount(layout.weightType);
    if (tables == 0 || cache.slots == 0) return true;
    const size_t slots = cache.PointerStride();
    std::vector<void *> pointers(slots * tables);
    for (size_t slot = 0; slot < slots; ++slot) {
        uint8_t *record = cache.records + size_t(slot) * layout.recordStride;
        pointers[slot] = record;
        pointers[slots + slot] = record + layout.downOffset;
        if (tables == 4) {
            pointers[2 * slots + slot] = record + layout.scalesOffset;
            pointers[3 * slots + slot] = record + layout.scalesOffset + layout.gateScaleBytes;
        }
    }
    const size_t bytes = pointers.size() * sizeof(void *);
    return AllocateOne(reinterpret_cast<void **>(&cache.fp8Pointers), bytes) &&
        cudaMemcpy(cache.fp8Pointers, pointers.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

std::unique_ptr<DecodeOverlapWorkspace> MakeDecodeOverlap(const OffloadGroup &group,
        int layerCount, int capacity, bool split = false) {
    size_t stride = group.layout.recordStride;
    for (const auto &layout : group.layerLayouts) stride = std::max(stride, layout.recordStride);
    auto work = std::make_unique<DecodeOverlapWorkspace>();
    if (!work->Init(stride, layerCount, capacity, !group.ggufSources.empty(), split)) return nullptr;
    if (group.sharedLayout.shards && !NativeSharedRecords(group)) {
        size_t bytes = group.sharedLayout.auxiliaryBytes;
        for (const auto &view : group.sharedLayout.weights)
            bytes += size_t(view.rows / view.tileRows) * view.tileStride;
        if (cudaMalloc(&work->sharedUpload, bytes) != cudaSuccess) return nullptr;
    }
    DeviceCache scratch;
    scratch.slots = capacity; scratch.records = work->records;
    const bool pointersReady = PrepareFp8SlotPointers(scratch, group.layout);
    work->fp8Pointers = scratch.fp8Pointers;
    if (!pointersReady) return nullptr;
    for (int i = 0; i < capacity; ++i) work->hostSlots[i] = i;
    if (cudaMemcpy(work->slots, work->hostSlots, capacity * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;
    return work;
}

void ResetEpResidency(DeviceCache &cache) {
    cache.epKeySlots.clear(); cache.epSlotKeys.clear(); cache.epPending.clear();
}

void FinishEpAdmissions(DeviceCache &cache, bool wait = false) {
    if (cache.epPending.empty()) return;
    const auto status = wait ? cudaEventSynchronize(cache.admissionDone) : cudaEventQuery(cache.admissionDone);
    if (!wait && status == cudaErrorNotReady) { (void)cudaGetLastError(); return; }
    checkCudaErrors("EP admission snapshot", status);
    for (const auto &a : cache.epPending) {
        cache.epKeySlots[a.key] = a.slot;
        cache.epSlotKeys[a.slot] = a.key;
    }
    cache.epPending.clear();
}

void PrepareEpResidency(OffloadGroup &group, DeviceCache &cache) {
    if (cache.epKeySlots.empty()) {
        checkCudaErrors("EP initial residency", cudaEventSynchronize(cache.admissionDone));
        cache.epKeySlots.assign(cache.hostKeyToSlot, cache.hostKeyToSlot + group.totalRecords);
        cache.epSlotKeys.assign(cache.slots, -1);
        for (int key = 0; key < int(cache.epKeySlots.size()); ++key) {
            const int slot = cache.epKeySlots[key];
            if (slot >= 0) cache.epSlotKeys[slot] = key;
        }
    } else FinishEpAdmissions(cache);
}

bool NativeMailboxOwnsLayer(const OffloadGroup &group, const DeviceCache &cache, int table) {
    if (!group.expertDevices.empty() || group.tensorParallelRequested || cache.prefillOwnerCount != 1)
        return false;
    if (group.deviceCaches.size() == 1 &&
        std::none_of(group.cacheDevices.begin(), group.cacheDevices.end(),
            [&](int d) { return d >= 0 && d != cache.device; })) return true;
    // Serial PP: each complete layer has one immutable owner. It never borrows
    // another device's expert cache (unlike EP/cooperative GGUF execution).
    return (group.layout.deepSeekV41 || group.qwen38FlashNext || group.layout.standardFp8Graph) &&
        table >= 0 && table < int(group.cacheDevices.size()) && group.cacheDevices[table] == cache.device;
}

bool CanOverlapNativeAdmissions(const OffloadGroup &group, const DeviceCache &cache) {
    if (group.exchange) return false;
    if (group.layout.deepSeekV41 && Dsv41GpuCacheRequested()) return false;
    // A mailbox can outlive its active mode. Never extend its acquire/release
    // protocol to another cache owner or an unpartitioned multi-GPU group.
    if (!cache.nativeMailbox || !group.expertDevices.empty() || group.tensorParallelRequested ||
        cache.prefillOwnerCount != 1) return false;
    if (group.deviceCaches.size() == 1) return true;
    if ((!group.layout.deepSeekV41 && !group.qwen38FlashNext && !group.layout.standardFp8Graph) ||
        group.cacheDevices.size() != group.tableKeys.size() || cache.layerSlots.size() != group.tableKeys.size())
        return false;
    for (int l = 0; l < int(group.tableKeys.size()); ++l)
        if (cache.layerSlots[l].count && group.cacheDevices[l] != cache.device) return false;
    return true;
}

void WaitCacheAdmission(const DeviceCache &cache) {
    if (!cache.admissionDone) return;
    cudaStreamCaptureStatus capture;
    checkCudaErrors("MoE cache update capture", cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    checkCudaErrors("MoE cache update dependency", cudaStreamWaitEvent(
        cudaStreamPerThread, cache.admissionDone,
        capture == cudaStreamCaptureStatusActive ? cudaEventWaitExternal : cudaEventWaitDefault));
}

// Populate a complete uniform native group before publishing residency.
// Allocating slots alone leaves cold experts on the CPU until admitted.
void PreloadCompleteNativeCache(OffloadGroup &group, DeviceCache &cache) {
    if (!group.layout.planarMxfp4 || !group.cpuDecodeReady || !cache.admissionDone ||
        size_t(cache.slots) != group.totalRecords || !group.layerLayouts.empty() ||
        !group.expertDevices.empty() || !group.sharedLayout.shards || group.sharedLayout.auxiliaryBytes)
        return;
    const auto &shared = group.sharedLayout;
    const size_t bytes = size_t(shared.sourceBytes[0]) + shared.sourceBytes[1];
    auto &scratch = cache.frequencyUpload;
    scratch.dataType = fastllm::INT8;
    scratch.Resize({int(bytes)});
    scratch.ToDevice(fastllm::CUDA, {cache.device}, false);
    scratch.Allocate(false);
    std::vector<int32_t> changes(2 * cache.slots);
    for (int key = 0; key < cache.slots; ++key) {
        fastllm::AssertInFastLLM(fastllm::cuda::UploadSharedExpertRecord(shared,
            group.numaPointers.data() + size_t(key) * 2 * shared.shards,
            static_cast<uint8_t *>(scratch.cudaData), scratch.expansionBytes,
            cache.records + size_t(key) * group.layout.recordStride, cudaStreamPerThread,
            nullptr, nullptr, group.mappedWeights),
            "MoE full-resident initial upload failed.");
        changes[key] = changes[cache.slots + key] = key;
    }
    auto &metadata = cache.prefillChanges;
    metadata.dataType = fastllm::INT32;
    metadata.Resize({2, cache.slots});
    metadata.ToDevice(fastllm::CUDA, {cache.device}, false);
    metadata.Allocate(false);
    checkCudaErrors("MoE full-resident metadata", cudaMemcpyAsync(metadata.cudaData,
        changes.data(), changes.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
    PublishCacheAdmissions<<<(cache.slots + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        cache.keyToSlot, cache.slotKeys, cache.mappedKeyToSlot, cache.lastUsed, cache.step,
        static_cast<int32_t *>(metadata.cudaData), cache.slots);
    checkCudaErrors("MoE full-resident publication", cudaGetLastError());
    checkCudaErrors("MoE full-resident fence", cudaEventRecord(cache.admissionDone, cudaStreamPerThread));
    checkCudaErrors("MoE full-resident completion", cudaEventSynchronize(cache.admissionDone));
    cache.uploadedExpertBytes += cache.recordBytes;
    cache.completeNative = true;
}

// Initial allocation and post-warmup growth must use the same layer and expert ownership.
fastllm::cuda::CacheSlotPlan PlanExpertSlots(const OffloadGroup &group, const DeviceCache &cache,
                                            int device, uint64_t budget, int minimumSlots) {
    std::vector<size_t> strides;
    strides.reserve(group.tableKeys.size());
    for (size_t layer = 0; layer < group.tableKeys.size(); ++layer)
        strides.push_back(group.LayerLayout(layer).recordStride);
    const int owned = cache.OwnedExperts(group.layout.experts);
    if (!group.expertDevices.empty())
        return fastllm::cuda::PlanCacheSlots(strides, owned, budget, minimumSlots);
    return fastllm::cuda::PlanDeviceCacheSlots(strides, group.cacheDevices, device, owned, budget, minimumSlots);
}

DeviceCache *GetDeviceCache(OffloadGroup &group, bool waitForAdmission = true) {
    if (group.tensorParallelRequested) return nullptr;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
        return nullptr;
    }
#ifndef USE_ROCM
    if (group.exchange && group.exchange->device != device) return nullptr;
#endif
    if (group.layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 &&
        !FastllmCudaBFloat16SiluTable()) return nullptr;
    std::lock_guard<std::mutex> guard(group.mutex);
    std::unique_ptr<DeviceCache> &entry = group.deviceCaches[device];
    if (!entry) {
        entry.reset(new DeviceCache());
        entry->device = device;
        entry->recordGroup = &group;
    }
    DeviceCache &cache = *entry;
    if (cache.ready || cache.attempted) {
        // Cache payload and metadata become visible together. An external
        // event dependency also makes later captured cache users wait safely.
        if (waitForAdmission) WaitCacheAdmission(cache);
        return cache.ready ? &cache : nullptr;
    }
    cache.attempted = true;

    if (!group.expertDevices.empty()) {
        const auto it = std::find(group.expertDevices.begin(), group.expertDevices.end(), device);
        if (it == group.expertDevices.end()) return nullptr;
        cache.prefillOwnerRank = it - group.expertDevices.begin();
        cache.prefillOwnerCount = group.expertDevices.size();
    }
    const auto explicitBudget = group.deviceBudgets.find(device);
    const uint64_t budgetBytes = explicitBudget == group.deviceBudgets.end()
        ? uint64_t(DeviceCacheBudgetBytes(device) * group.budgetFraction) : explicitBudget->second;
    if (group.fullyResident && !budgetBytes) return nullptr; // This is not the draft's executing device.
    const bool ppPlacement = group.expertDevices.empty() &&
        std::any_of(group.cacheDevices.begin(), group.cacheDevices.end(), [](int d) { return d >= 0; });
    const bool v41LocalCache = group.layout.deepSeekV41 && group.cpuDecodeReady &&
        group.expertDevices.empty() && !group.tensorParallelRequested;
    const bool smallHybridCache = v41LocalCache && !Dsv41GpuCacheRequested();
    // A small draft share can be below one expert record. Keep its mailbox
    // and staging metadata without allocating any resident payload.
    bool streamOnly = budgetBytes == 0 && group.cpuDecodeReady &&
        (smallHybridCache || (group.layout.weightType == fastllm::DataType::DATA_GGUF_FORMAT &&
          group.sharedLayout.shards == 0) || (group.layout.glm5 && NativeSharedRecords(group)));
    if (budgetBytes == 0 && !streamOnly) return nullptr;
    size_t slots = RequestedSlots(
        group.layout.recordStride, group.totalRecords, budgetBytes);
    // A layer owner also sends absent routes to CPU/staging. Plan any
    // resident records that fit, then retain streaming when none fit.
    // Pure V4.1 checks the actual top-k against its layer partition at launch.
    // A small draft can serve top-3 with fewer than the maximum sixteen slots.
    const size_t minimumSlots = v41LocalCache ? 1 : kMaxTopK;
    if (!streamOnly && !ppPlacement && !smallHybridCache && slots < minimumSlots) {
        std::fprintf(stderr,
            "[Fastllm] CUDA expert cache needs at least %d slots; "
            "requested %zu.\n", int(minimumSlots), slots);
        return nullptr;
    }

    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
        fastllm::AssertInFastLLM(!group.fullyResident, "--draft-gpu-resident 1: CUDA memory query failed");
        return nullptr;
    }
    // Compact Qwen4 uses a bounded refill workspace and a single shared
    // cache. Leave headroom for graph capture even with a small GPU budget.
    const size_t reserveBytes = std::min(freeBytes, group.compactHostWeights.empty()
        ? DeviceMemoryReserveBytes(totalBytes)
        : std::min(DeviceMemoryReserveBytes(totalBytes), size_t(512) << 20));
    if (group.layout.weightType == fastllm::DataType::DATA_GGUF_FORMAT) {
        // Allocate before capture; heterogeneous layers share the largest workspace.
        for (const auto &layout : group.layerLayouts) {
            cache.ggufWorkspaceBytes = std::max(cache.ggufWorkspaceBytes,
                FastllmCudaMoeGGUFCacheWorkspaceBytes(layout.hidden, layout.inter));
        }
    }
    const size_t metadataBytes =
        group.totalRecords * sizeof(int32_t) +
        group.numaPointers.size() * sizeof(void *) +
        group.totalRecords * (sizeof(int32_t) + sizeof(unsigned long long) + sizeof(uint64_t) +
            Fp8PointerTableCount(group.layout.weightType) * sizeof(void *)) + 4096 +
        cache.ggufWorkspaceBytes;
    size_t usableBytes = freeBytes > reserveBytes
        ? freeBytes - reserveBytes : 0;
    usableBytes = usableBytes > metadataBytes
        ? usableBytes - metadataBytes : 0;
#ifndef USE_ROCM
    if (group.exchange && group.exchange->load) {
        auto &load = *group.exchange->load;
        if (load.stride != group.layout.recordStride || load.downOffset != group.layout.downOffset ||
            slots != size_t(load.slots) || freeBytes < reserveBytes + metadataBytes) return nullptr;
        // The final cache allocation is already reflected in cudaMemGetInfo.
        usableBytes += load.stride * slots;
        cache.records = load.records;
        cache.borrowedRecords = true;
    }
#endif
    fastllm::cuda::CacheSlotPlan slotPlan;
    if (streamOnly) {
        cache.layerSlots.resize(group.layerLayouts.size(), {0, 0});
    } else if ((!group.layerLayouts.empty() && !group.exchange) || ppPlacement) {
        slotPlan = PlanExpertSlots(group, cache, device, std::min(uint64_t(usableBytes), budgetBytes), minimumSlots);
        slots = slotPlan.offsets.size();
        cache.recordBytes = slotPlan.bytes;
        cache.layerSlots = slotPlan.layers;
        cache.hostSlotOffsets = slotPlan.offsets;
    } else {
        slots = std::min(slots, usableBytes / group.layout.recordStride);
        cache.recordBytes = slots * group.layout.recordStride;
        cache.layerSlots.assign(group.tableKeys.size(), {0, int(slots)});
        cache.hostSlotOffsets.resize(slots);
        for (size_t slot = 0; slot < slots; ++slot)
            cache.hostSlotOffsets[slot] = slot * group.layout.recordStride;
    }
    fastllm::AssertInFastLLM(!group.fullyResident || slots == group.totalRecords,
        "--draft-gpu-resident 1: insufficient free GPU memory for the complete draft expert cache");
    if (!streamOnly && smallHybridCache && slots < minimumSlots) {
        streamOnly = true;
        slots = cache.recordBytes = 0;
        slotPlan = {};
        cache.hostSlotOffsets.clear();
        cache.layerSlots.assign(group.tableKeys.size(), {0, 0});
    }
    if (!streamOnly && slots < minimumSlots) {
        std::fprintf(stderr,
            "[Fastllm] CUDA expert cache has insufficient free GPU "
            "memory after reserving %.3f GiB for runtime allocations.\n",
            static_cast<double>(reserveBytes) /
                (1024.0 * 1024.0 * 1024.0));
        return nullptr;
    }
    cache.slots = static_cast<int>(slots);

    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        fastllm::AssertInFastLLM(!group.fullyResident, "--draft-gpu-resident 1: CUDA device query failed");
        return nullptr;
    }
    cache.ensureThreads = fastllm::cuda::ExpertCacheThreads(
        cache.slots, properties.maxThreadsPerBlock);
    cache.copyLaunch = fastllm::cuda::RecordCopyConfiguration(
        group.layout.recordStride, kMaxTopK, properties);

    // Exchange stores the only copy of some experts on the GPU. Its home
    // directory cannot be resized as an ordinary host-backed cache.
    if (slots && slots < group.totalRecords && !group.exchange &&
        !cache.borrowedRecords && !group.fullyResident && group.budgetFraction == 1.0 &&
        fastllm::GetMoeCudaCacheReserve(device, cache.reserveBytes)) {
        auto storage = std::make_unique<fastllm::cuda::MoeCacheStorage>();
        // The last KV block can extend past the last record. Reserve only
        // virtual address space for its tail, never another physical block.
        cache.records = storage->Init(device, cache.recordBytes,
            group.totalRecords * group.layout.recordStride + fastllm::cuda::MoeCacheStorage::kvBlockBytes);
        if (cache.records) {
            cache.storage = std::move(storage);
            cache.metadataSlots = int(group.totalRecords);
            if (!AllocateOne(reinterpret_cast<void **>(&cache.liveSpans), 2 * group.tableKeys.size() * sizeof(int))) {
                cudaGetLastError();
                cache.liveSpans = nullptr;
            }
        }
    }
    const size_t metadataSlots = cache.PointerStride();
    const int cacheRoutes = group.layout.deepSeekV41 ? kPureBatchRoutes : kMaxTopK;
    bool initialized =
        (cache.ggufWorkspaceBytes == 0 ||
            AllocateOne(&cache.ggufWorkspace, cache.ggufWorkspaceBytes)) &&
        (streamOnly || cache.records || AllocateOne(reinterpret_cast<void **>(&cache.records),
                    cache.recordBytes)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.keyToSlot),
                    group.totalRecords * sizeof(int32_t)) &&
        (streamOnly || AllocateOne(reinterpret_cast<void **>(&cache.slotKeys),
                    metadataSlots * sizeof(int32_t))) &&
        (streamOnly || AllocateOne(reinterpret_cast<void **>(&cache.lastUsed),
                    metadataSlots * sizeof(unsigned long long))) &&
        AllocateOne(reinterpret_cast<void **>(&cache.step),
                    sizeof(unsigned long long)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.routeSlots),
                    cacheRoutes * sizeof(int32_t)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.missExperts),
                    cacheRoutes * sizeof(int32_t)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.missSlots),
                    cacheRoutes * sizeof(int32_t)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.missCount),
                    sizeof(int32_t)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.hitCount),
                    sizeof(unsigned long long)) &&
        AllocateOne(reinterpret_cast<void **>(&cache.totalMissCount),
                    sizeof(unsigned long long)) &&
        cudaMemsetAsync(cache.keyToSlot, 0xff,
            group.totalRecords * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess &&
        (streamOnly || cudaMemsetAsync(cache.slotKeys, 0xff,
            metadataSlots * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess) &&
        (streamOnly || cudaMemsetAsync(cache.lastUsed, 0,
            metadataSlots * sizeof(unsigned long long), cudaStreamPerThread) == cudaSuccess) &&
        cudaMemsetAsync(cache.step, 0,
            sizeof(unsigned long long), cudaStreamPerThread) == cudaSuccess &&
        cudaMemsetAsync(cache.hitCount, 0,
            sizeof(unsigned long long), cudaStreamPerThread) == cudaSuccess &&
        cudaMemsetAsync(cache.totalMissCount, 0,
            sizeof(unsigned long long), cudaStreamPerThread) == cudaSuccess &&
        PrepareFp8SlotPointers(cache, group.layout);
    if (initialized && !slotPlan.offsets.empty()) {
        const size_t bytes = slots * sizeof(uint64_t);
        initialized = AllocateOne(reinterpret_cast<void **>(&cache.slotOffsets), metadataSlots * sizeof(uint64_t)) &&
            cudaMemcpy(cache.slotOffsets, slotPlan.offsets.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (initialized && !group.numaPointers.empty() && group.mappedWeights) {
        std::vector<void *> pointers(group.numaPointers.size());
        for (size_t i = 0; initialized && i < pointers.size(); ++i) {
            initialized = cudaHostGetDevicePointer(
                &pointers[i], group.numaPointers[i], 0) == cudaSuccess;
        }
        const size_t bytes = pointers.size() * sizeof(void *);
        initialized = initialized &&
            AllocateOne(reinterpret_cast<void **>(&cache.numaPointers), bytes) &&
            cudaMemcpy(cache.numaPointers, pointers.data(), bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (initialized && !group.mappedWeights) {
        cache.pageableSource = std::make_shared<PageableExpertSource>(group);
#ifndef USE_ROCM
        if (group.exchange) initialized = group.exchange->Plan(group, cache);
#endif
        // Exchange sources are mapped by PrepareMoeExchange after it frees
        // the GPU-only seeds. All ordinary caches map at allocation time.
        if (initialized && !group.exchange) initialized = cache.pageableSource->Init(device);
    }
    if (initialized && group.cpuDecodeReady) {
        // Create the fence before any graph can capture this cache. A graph
        // captured before the first asynchronous admission must wait on later
        // admissions too, rather than retaining a fence-free cache path.
        initialized = cudaEventCreateWithFlags(&cache.admissionDone, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventRecord(cache.admissionDone, cudaStreamPerThread) == cudaSuccess;
    }
    if (!initialized) {
        std::fprintf(stderr,
            "[Fastllm] CUDA expert cache allocation or initialization failed: "
            "%s.\n", cudaGetErrorString(cudaGetLastError()));
        ReleaseDeviceCache(cache);
        cache.attempted = true;
        cache.device = device;
        fastllm::AssertInFastLLM(!group.fullyResident, "--draft-gpu-resident 1: complete draft cache allocation failed");
        return nullptr;
    }

    cache.PublishSpans();
    // Keep residency coherent for eager CPU planning, including mutations by
    // ordinary cache calls and captured graphs. Failure only disables this
    // optimization; the device lookup path remains available.
    if (properties.canMapHostMemory &&
        cudaHostAlloc(&cache.hostKeyToSlot, group.totalRecords * sizeof(int32_t),
                      cudaHostAllocMapped) == cudaSuccess &&
        cudaHostGetDevicePointer(&cache.mappedKeyToSlot, cache.hostKeyToSlot, 0) == cudaSuccess) {
        std::fill_n(cache.hostKeyToSlot, group.totalRecords, -1);
    } else {
        cudaGetLastError();
        cudaFreeHost(cache.hostKeyToSlot);
        cache.hostKeyToSlot = cache.mappedKeyToSlot = nullptr;
    }
    // SM75 reaches host-link bandwidth with fewer background restore CTAs.
    // Leave room for the output head and the next token's foreground kernels.
    if (properties.major == 7 && properties.minor == 5) cache.admissionCopyBlocks = 16;
    if (!ppPlacement || group.fullyResident) PreloadCompleteNativeCache(group, cache);
    fastllm::AssertInFastLLM(!group.fullyResident || cache.completeNative,
        "--draft-gpu-resident 1: failed to populate the complete draft expert cache");
    cache.ready = true;

    std::fprintf(stderr,
        "[Fastllm] %s GPU expert cache: %d slots, %.3f GiB, "
        "%zu records in %s; refill grid %d x %d.\n",
        FormatName(group.layout), cache.slots,
        static_cast<double>(cache.recordBytes) /
            (1024.0 * 1024.0 * 1024.0),
        group.totalRecords, group.exchange ? "the exchange plan" :
            (group.compactHostWeights.empty() ? "host storage" : "model-owned CPU weights"),
        cache.copyLaunch.blocks, cache.copyLaunch.threads);
    return &cache;
}

OffloadGroup *FindGroup(fastllm::Data *const *weights, int weightsBatch,
                        int *tableId = nullptr) {
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> guard(RegistryMutex());
    auto it = TableRegistry().find(weights[2]);
    if (it == TableRegistry().end()) {
        return nullptr;
    }
    OffloadGroup *group = it->second.group;
    if (weightsBatch != (group->layout.experts + 1) * 2) {
        return nullptr;
    }
    if (tableId != nullptr) {
        *tableId = it->second.layer;
    }
    return group;
}

OffloadGroup *FindHybridGroup(fastllm::Data **weights, int weightsBatch,
                             int *tableId = nullptr) {
#ifdef USE_NUMAS
    auto *group = FindGroup(weights, weightsBatch, tableId);
    if (!group || !group->cpuDecodeReady ||
        (!FastllmCudaMoeCacheRequested() && !group->allowStreaming)) return nullptr;
    const auto *backend = FindExpertCacheBackend(group->layout.weightType);
    return backend && backend->supportsHybrid(group->layout) ? group : nullptr;
#else
    return nullptr;
#endif
}

template <typename T>
struct ActivationTraits;

template <>
struct ActivationTraits<float> {
    __device__ static float ToFloat(float value) { return value; }
    __device__ static float FromFloat(float value) { return value; }
    __device__ static float E4M3ToFloat(uint8_t value) {
        return __half2float(__ushort_as_half(
            ((value & 0x80) << 8) | ((value & 0x7f) << 7))) *
            exp2f(8.0f);
    }
};

template <>
struct ActivationTraits<half> : ActivationTraits<float> {
    __device__ static float ToFloat(half value) { return __half2float(value); }
    __device__ static half FromFloat(float value) { return __float2half(value); }
};

template <>
struct ActivationTraits<__nv_bfloat16> {
    __device__ static float ToFloat(__nv_bfloat16 value) {
        return __bfloat162float(value);
    }
    __device__ static __nv_bfloat16 FromFloat(float value) {
        return __float2bfloat16_rn(value);
    }
    __device__ static float E4M3ToFloat(uint8_t value) {
        const uint16_t bits =
            ((value & 0x80) << 8) | ((value & 0x7f) << 4);
        return __bfloat162float(
            *reinterpret_cast<const __nv_bfloat16 *>(&bits)) *
            exp2f(120.0f);
    }
};

__device__ __forceinline__ float NVFP4PseudoToFloat(uint8_t value) {
    const uint32_t bits =
        (static_cast<uint32_t>(value & 0x8) << 28) |
        (static_cast<uint32_t>(value & 0x7) << 22);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float NVFP4MagicScale() {
    return __uint_as_float(253u << 23);
}

template <typename T>
__device__ __forceinline__ float CompactE4M3Scale(
        const uint8_t *scaleData, int scaleRow, int scaleCols,
        int column, int blockM, float globalScale) {
    const uint8_t scaleByte = scaleData[
        static_cast<size_t>(scaleRow) * scaleCols + column / blockM];
    return ActivationTraits<T>::E4M3ToFloat(scaleByte) * globalScale;
}

template <typename T>
__device__ __forceinline__ void AccumulateCompactE4M3(
        const T *activation, int offset, const uint8_t *weight, int row,
        int rows, int columns, int blockK, int blockM, int scaleCols,
        float globalScale, float &sum) {
    const int remaining = min(4, columns - offset);
    if (remaining <= 0) {
        return;
    }
    const int packedPerRow = (columns + 1) >> 1;
    const uint8_t *rowData = weight +
        static_cast<size_t>(row) * packedPerRow;
    const uint8_t *scaleData = weight +
        static_cast<size_t>(rows) * packedPerRow;
    const int scaleRow = row / blockK;
    if (blockK == 1 && blockM == 16 && (columns & 127) == 0 &&
        remaining == 4) {
        // Adjacent lanes consume the low/high halves of the same eight-code
        // word. Let the even lane issue one aligned 32-bit load and broadcast
        // it to its partner. Four neighboring lanes similarly share one
        // block-16 scale. The per-thread accumulation and the later two-warp
        // reduction stay unchanged, preserving the established decode
        // numerics while reducing weight/scale load instructions.
        const int lane = threadIdx.x & 31;
        uint32_t packedWord = 0;
        if ((lane & 1) == 0) {
            packedWord = *reinterpret_cast<const uint32_t *>(
                rowData + (offset >> 1));
        }
        packedWord = __shfl_sync(
            0xffffffffu, packedWord, lane & ~1);
        int scaleByte = 0;
        if ((lane & 3) == 0) {
            scaleByte = scaleData[
                static_cast<size_t>(scaleRow) * scaleCols +
                offset / blockM];
        }
        scaleByte = __shfl_sync(
            0xffffffffu, scaleByte, lane & ~3);
        const uint16_t packedHalf = (lane & 1)
            ? static_cast<uint16_t>(packedWord >> 16)
            : static_cast<uint16_t>(packedWord);
        const uint8_t packed01 = static_cast<uint8_t>(packedHalf);
        const uint8_t packed23 = static_cast<uint8_t>(packedHalf >> 8);
        const float blockSum =
            ActivationTraits<T>::ToFloat(activation[offset]) *
                NVFP4PseudoToFloat(packed01 & 0xf) +
            ActivationTraits<T>::ToFloat(activation[offset + 1]) *
                NVFP4PseudoToFloat(packed01 >> 4) +
            ActivationTraits<T>::ToFloat(activation[offset + 2]) *
                NVFP4PseudoToFloat(packed23 & 0xf) +
            ActivationTraits<T>::ToFloat(activation[offset + 3]) *
                NVFP4PseudoToFloat(packed23 >> 4);
        sum += (blockSum * NVFP4MagicScale()) *
            (ActivationTraits<T>::E4M3ToFloat(
                 static_cast<uint8_t>(scaleByte)) * globalScale);
        return;
    }
    if (remaining == 4 && offset / blockM == (offset + 3) / blockM) {
        const uint8_t packed01 = rowData[offset >> 1];
        const uint8_t packed23 = rowData[(offset + 2) >> 1];
        const float blockSum =
            ActivationTraits<T>::ToFloat(activation[offset]) *
                NVFP4PseudoToFloat(packed01 & 0xf) +
            ActivationTraits<T>::ToFloat(activation[offset + 1]) *
                NVFP4PseudoToFloat(packed01 >> 4) +
            ActivationTraits<T>::ToFloat(activation[offset + 2]) *
                NVFP4PseudoToFloat(packed23 & 0xf) +
            ActivationTraits<T>::ToFloat(activation[offset + 3]) *
                NVFP4PseudoToFloat(packed23 >> 4);
        sum += (blockSum * NVFP4MagicScale()) *
            CompactE4M3Scale<T>(scaleData, scaleRow, scaleCols, offset,
                                blockM, globalScale);
        return;
    }
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        if (item < remaining) {
            const int column = offset + item;
            const uint8_t packed = rowData[column >> 1];
            const uint8_t fp4 = (column & 1) ? packed >> 4 : packed & 0xf;
            const float product =
                ActivationTraits<T>::ToFloat(activation[column]) *
                NVFP4PseudoToFloat(fp4);
            sum += (product * NVFP4MagicScale()) *
                CompactE4M3Scale<T>(scaleData, scaleRow, scaleCols,
                                    column, blockM, globalScale);
        }
    }
}

// Extract directly from the source word. The pseudo-float keeps the
// original sign bit and magnitude, including negative zero and subnormals.
template<int N>
__device__ __forceinline__ float NVFP4WordValue(uint32_t word) {
    static_assert(N >= 0 && N < 8);
    constexpr int shift = 22 - 4 * N;
    uint32_t magnitude;
    if constexpr (shift >= 0) magnitude = word << shift;
    else magnitude = word >> -shift;
    const uint32_t sign = (word << (28 - 4 * N)) & 0x80000000u;
    return __uint_as_float(sign | (magnitude & 0x01c00000u));
}

struct CompactNVFP4Activations {
    float4 low, high;
};

template <bool VectorInput, typename T>
__device__ __forceinline__ CompactNVFP4Activations LoadCompactNVFP4Activations(
        const T *activation, int word) {
    const int offset = word << 3;
    float4 a, b;
    if constexpr (VectorInput) {
        static_assert(std::is_same_v<T, float>);
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12090
        // LaunchNVFP4Cache checks both bases. Each word advances by 32 bytes.
        // Keep the Down read after cudaGridDependencySynchronize.
        asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w),
              "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w)
            : "l"(activation + offset) : "memory");
#else
        const auto *p = reinterpret_cast<const float4 *>(activation + offset);
        a = p[0];
        b = p[1];
#endif
    } else {
        a = make_float4(ActivationTraits<T>::ToFloat(activation[offset]),
                        ActivationTraits<T>::ToFloat(activation[offset + 1]),
                        ActivationTraits<T>::ToFloat(activation[offset + 2]),
                        ActivationTraits<T>::ToFloat(activation[offset + 3]));
        b = make_float4(ActivationTraits<T>::ToFloat(activation[offset + 4]),
                        ActivationTraits<T>::ToFloat(activation[offset + 5]),
                        ActivationTraits<T>::ToFloat(activation[offset + 6]),
                        ActivationTraits<T>::ToFloat(activation[offset + 7]));
    }
    return {a, b};
}

template <typename T>
__device__ __forceinline__ void AccumulateCompactE4M3Values(
        CompactNVFP4Activations values, int word, const uint8_t *weight, int row,
        int rows, int columns, int scaleCols, float globalScale,
        float &lowSum, float &highSum) {
    const int packedPerRow = columns >> 1;
    const uint8_t *rowData = weight +
        static_cast<size_t>(row) * packedPerRow;
    const uint8_t *scaleData = weight +
        static_cast<size_t>(rows) * packedPerRow;
    const uint32_t packed = reinterpret_cast<const uint32_t *>(
        rowData)[word];
    const float scale = ActivationTraits<T>::E4M3ToFloat(
        scaleData[static_cast<size_t>(row) * scaleCols + (word >> 1)]) *
        globalScale;
    const float4 a = values.low, b = values.high;
    const float low =
        a.x * NVFP4WordValue<0>(packed) +
        a.y * NVFP4WordValue<1>(packed) +
        a.z * NVFP4WordValue<2>(packed) +
        a.w * NVFP4WordValue<3>(packed);
    const float high =
        b.x * NVFP4WordValue<4>(packed) +
        b.y * NVFP4WordValue<5>(packed) +
        b.z * NVFP4WordValue<6>(packed) +
        b.w * NVFP4WordValue<7>(packed);
    lowSum += (low * NVFP4MagicScale()) * scale;
    highSum += (high * NVFP4MagicScale()) * scale;
}

template <bool VectorInput = false, typename T>
__device__ __forceinline__ void AccumulateCompactE4M3WordPair(
        const T *activation, int word, const uint8_t *weight, int row,
        int rows, int columns, int scaleCols, float globalScale,
        float &lowSum, float &highSum) {
    AccumulateCompactE4M3Values<T>(LoadCompactNVFP4Activations<VectorInput>(activation, word),
        word, weight, row, rows, columns, scaleCols, globalScale, lowSum, highSum);
}

__device__ __forceinline__ float ReduceVirtual64(
        float low, float high) {
    // One physical lane represents two adjacent lanes from the established
    // 64-thread kernel. Half-warp shuffles reproduce its 16/8/4/2 stages;
    // adding low+high is the final offset-1 stage. Lanes 0 and 16 therefore
    // hold the two original warp partials.
    for (int offset = 8; offset > 0; offset >>= 1) {
        low += __shfl_down_sync(0xffffffffu, low, offset, 16);
        high += __shfl_down_sync(0xffffffffu, high, offset, 16);
    }
    const float half = low + high;
    return half + __shfl_sync(0xffffffffu, half, 16);
}

template <typename T, int RowPairsPerBlock, bool Vector2048x512 = false, int RoutesPerToken = 0>
__global__ void FastllmNVFP4OffloadGateExactWideKernel(
        const T *input, const int32_t *routeSlots,
        const uint8_t *records, T *output, int routes, int hidden, int inter,
        int scaleCols, size_t recordStride, size_t scalesOffset, const uint64_t *slotOffsets = nullptr) {
    if constexpr (Vector2048x512) {
        hidden = 2048;
        inter = 512;
        scaleCols = 128;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12030
        // Signal even for blocks skipped by the CPU routing mask. Only a
        // programmatically dependent Down may start before Gate/Up ends.
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * RowPairsPerBlock + warp;
    const int route = blockIdx.y;
    if (warp >= RowPairsPerBlock || row >= inter || route >= routes) {
        return;
    }
    const int slot = routeSlots[route];
    if (slot < 0) {
        return;
    }
    // The scalar launch has one input vector. A dense verifier has one
    // input per top-k group and may use a cache with nonuniform slot offsets.
    size_t offset = size_t(slot) * recordStride;
    if constexpr (RoutesPerToken > 0) {
        input += size_t(route / RoutesPerToken) * hidden;
        if (slotOffsets) offset = slotOffsets[slot];
    }
    const uint8_t *record = records + offset;
    const float *globalScales = reinterpret_cast<const float *>(
        record + scalesOffset);
    float gateLow = 0.0f, gateHigh = 0.0f;
    float upLow = 0.0f, upHigh = 0.0f;
    const int words = hidden >> 3;
    auto accumulate = [&](int word) {
        const auto values = LoadCompactNVFP4Activations<Vector2048x512>(input, word);
        AccumulateCompactE4M3Values<T>(
            values, word, record, row, inter * 2, hidden, scaleCols,
            globalScales[0], gateLow, gateHigh);
        AccumulateCompactE4M3Values<T>(
            values, word, record, row + inter, inter * 2, hidden,
            scaleCols, globalScales[1], upLow, upHigh);
    };
    if constexpr (Vector2048x512) {
        // Overlap two iterations' loads without reordering the FP32 sums.
#pragma unroll 2
        for (int word = lane; word < words; word += 32) accumulate(word);
    } else {
        for (int word = lane; word < words; word += 32) accumulate(word);
    }
    const float gate = ReduceVirtual64(gateLow, gateHigh);
    const float up = ReduceVirtual64(upLow, upHigh);
    if (lane == 0) {
        const float gateValue = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(gate));
        const float upValue = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(up));
        output[static_cast<size_t>(route) * inter + row] =
            ActivationTraits<T>::FromFloat(
                (gateValue / (1.0f + expf(-gateValue))) * upValue);
    }
}

template <typename T, int Threads>
__global__ void FastllmNVFP4OffloadGateKernel(
        const T *input, const int32_t *routeSlots,
        const uint8_t *records, T *output, int topk, int hidden, int inter,
        int blockK, int blockM, int scaleCols, size_t recordStride,
        size_t scalesOffset) {
    static_assert(Threads == 64, "gate reduction expects two warps");
    __shared__ float gateWarp[2];
    __shared__ float upWarp[2];
    const int row = blockIdx.x;
    const int route = blockIdx.y;
    if (route >= topk || routeSlots[route] < 0) {
        return;
    }
    const int local = threadIdx.x;
    const uint8_t *record = records +
        static_cast<size_t>(routeSlots[route]) * recordStride;
    const float *globalScales = reinterpret_cast<const float *>(
        record + scalesOffset);
    float gate = 0.0f;
    float up = 0.0f;
    for (int column = local * 4; column < hidden;
         column += Threads * 4) {
        AccumulateCompactE4M3(
            input, column, record, row, inter * 2, hidden,
            blockK, blockM, scaleCols, globalScales[0], gate);
        AccumulateCompactE4M3(
            input, column, record, row + inter, inter * 2, hidden,
            blockK, blockM, scaleCols, globalScales[1], up);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate += __shfl_down_sync(0xffffffffu, gate, offset);
        up += __shfl_down_sync(0xffffffffu, up, offset);
    }
    if ((local & 31) == 0) {
        gateWarp[local >> 5] = gate;
        upWarp[local >> 5] = up;
    }
    __syncthreads();
    if (local == 0) {
        const float gateValue = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(gateWarp[0] + gateWarp[1]));
        const float upValue = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(upWarp[0] + upWarp[1]));
        output[static_cast<size_t>(route) * inter + row] =
            ActivationTraits<T>::FromFloat(
                (gateValue / (1.0f + expf(-gateValue))) * upValue);
    }
}

template <typename T, int GroupThreads, int MaxTopK>
__global__ void FastllmNVFP4OffloadDownKernel(
        const T *input, const int32_t *routeSlots,
        const uint8_t *records, T *output, const float *scores,
        int topk, int inter, int hidden, int blockK, int blockM,
        int scaleCols, size_t recordStride, size_t downOffset,
        size_t scalesOffset) {
    __shared__ float warpPartials[MaxTopK * 2];
    __shared__ float expertOutputs[MaxTopK];
    const int route = threadIdx.x / GroupThreads;
    const int local = threadIdx.x % GroupThreads;
    const int row = blockIdx.x;
    const int slot = routeSlots[route];
    const size_t safeSlot = slot >= 0 ? static_cast<size_t>(slot) : 0;
    const uint8_t *record = records + safeSlot * recordStride;
    const uint8_t *weight = record + downOffset;
    const float *globalScales = reinterpret_cast<const float *>(
        record + scalesOffset);
    const T *expertInput = input + static_cast<size_t>(route) * inter;
    float value = 0.0f;
    if (route < topk && slot >= 0) {
        for (int column = local * 4; column < inter;
             column += GroupThreads * 4) {
            AccumulateCompactE4M3(
                expertInput, column, weight, row, hidden, inter,
                blockK, blockM, scaleCols, globalScales[2], value);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if ((local & 31) == 0) {
        warpPartials[route * 2 + (local >> 5)] = value;
    }
    __syncthreads();
    if (local == 0) {
        const float rounded = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(
                warpPartials[route * 2] + warpPartials[route * 2 + 1]));
        expertOutputs[route] = rounded * scores[route];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int item = 0; item < topk; ++item) {
            sum += expertOutputs[item];
        }
        output[row] = ActivationTraits<T>::FromFloat(sum);
    }
}

template <typename T, int MaxTopK>
__global__ void FastllmNVFP4OffloadDownExactWideKernel(
        const T *input, const int32_t *routeSlots,
        const uint8_t *records, T *output, const float *scores,
        int topk, int inter, int hidden, int scaleCols,
        size_t recordStride, size_t downOffset, size_t scalesOffset,
        float *perExpert = nullptr) {
    __shared__ float expertOutputs[MaxTopK];
    const int route = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    float low = 0.0f, high = 0.0f;
    if (route < topk) {
        const int slot = routeSlots[route];
        if (slot >= 0) {
            const uint8_t *record = records +
                static_cast<size_t>(slot) * recordStride;
            const uint8_t *weight = record + downOffset;
            const T *expertInput = input +
                static_cast<size_t>(route) * inter;
            const int words = inter >> 3;
            const float globalScale = reinterpret_cast<const float *>(
                record + scalesOffset)[2];
            for (int word = lane; word < words; word += 32) {
                AccumulateCompactE4M3WordPair(
                    expertInput, word, weight, row, hidden, inter,
                    scaleCols, globalScale, low, high);
            }
        }
        const float value = ReduceVirtual64(low, high);
        if (lane == 0) {
            const float rounded = ActivationTraits<T>::ToFloat(
                ActivationTraits<T>::FromFloat(value));
            if (perExpert != nullptr) perExpert[route * hidden + row] = rounded;
            expertOutputs[route] = rounded * scores[route];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && perExpert == nullptr) {
        float sum = 0.0f;
        for (int item = 0; item < topk; ++item) {
            sum += expertOutputs[item];
        }
        output[row] = ActivationTraits<T>::FromFloat(sum);
    }
}

// Hybrid execution publishes each expert independently; its final router
// reduction is a separate operator. Map a half-warp to an output, without
// allocating inactive expert warps or synchronizing unrelated routes.
template <typename T, int Rows = 16, bool Vector2048x512 = false, bool Dependent = false>
__global__ void FastllmNVFP4DownExpertsKernel(const T *input,
        const int32_t *routeSlots, const uint8_t *records, float *output,
        int inter, int hidden, int scaleCols, size_t recordStride,
        size_t downOffset, size_t scalesOffset,
        const int32_t *routeMap = nullptr, const uint64_t *slotOffsets = nullptr,
        const int32_t *activeRouteCount = nullptr, int firstRoute = 0) {
    if constexpr (Vector2048x512) {
        hidden = 2048;
        inter = 512;
        scaleCols = 32;
    }
    const int row = blockIdx.x * Rows + threadIdx.x / 16;
    const int lane = threadIdx.x & 15;
    const int route = firstRoute + blockIdx.y;
    if (row >= hidden || (activeRouteCount && route >= *activeRouteCount)) return;
    const int slot = routeSlots[route];
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12030
    // The routing table was committed before Gate/Up. Its output activation
    // is the first dependent read and must wait for all producing blocks.
    // The split join can stage scores while Down computes the GPU rows.
    // Trigger before returning for a route that was assigned to the CPU.
    if constexpr (Dependent) fastllm::cuda_launch::DependencyStart();
#endif
    // A CPU route still needs a zero GPU row on every replay.
    if (slot < 0) {
        if (lane == 0) output[size_t(routeMap ? routeMap[route] : route) * hidden + row] = 0.0f;
        return;
    }
    float low0 = 0, high0 = 0, low1 = 0, high1 = 0;
    const uint8_t *record = records + (slotOffsets ? slotOffsets[slot] : size_t(slot) * recordStride);
    const float scale = reinterpret_cast<const float *>(record + scalesOffset)[2];
    for (int word = lane; word < (inter >> 3); word += 32) {
        AccumulateCompactE4M3WordPair<Vector2048x512>(input + size_t(route) * inter, word,
            record + downOffset, row, hidden, inter, scaleCols, scale, low0, high0);
        if (word + 16 < (inter >> 3))
            AccumulateCompactE4M3WordPair<Vector2048x512>(input + size_t(route) * inter, word + 16,
                record + downOffset, row, hidden, inter, scaleCols, scale, low1, high1);
    }
    const unsigned mask = __activemask();
    for (int offset = 8; offset > 0; offset >>= 1) {
        low0 += __shfl_down_sync(mask, low0, offset, 16);
        high0 += __shfl_down_sync(mask, high0, offset, 16);
        low1 += __shfl_down_sync(mask, low1, offset, 16);
        high1 += __shfl_down_sync(mask, high1, offset, 16);
    }
    if (lane == 0) {
        const float value = (low0 + high0) + (low1 + high1);
        output[size_t(routeMap ? routeMap[route] : route) * hidden + row] = ActivationTraits<T>::ToFloat(
            ActivationTraits<T>::FromFloat(value));
    }
}

bool SupportsNVFP4WideDecode(const OffloadLayout &l) {
    return l.gateBlockK == 1 && l.downBlockK == 1 && l.gateBlockM == 16 &&
        l.downBlockM == 16 && l.hidden % 128 == 0 && l.inter % 128 == 0;
}

bool CanBorrowCompactPair(const fastllm::Data &gate, const fastllm::Data &down, const OffloadLayout &layout) {
    const auto contiguousHost = [](const fastllm::Data &w) {
        return w.cpuData && !w.isDiskWeight && !w.multiDeviceData && w.numasData.empty() &&
            w.strides.size() == 2 && w.strides[0] == w.dims[1] && w.strides[1] == 1;
    };
    return layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 && SupportsNVFP4WideDecode(layout) &&
        contiguousHost(gate) && contiguousHost(down);
}

#include "fastllm-moe-nvfp4-batch.cuh"

template <typename T, typename Cache>
bool LaunchNVFP4Cache(const fastllm::Data &input, fastllm::Data &gateOutput,
                       fastllm::Data &output, const OffloadLayout &layout,
                       const Cache &cache, const float *scores, int topk,
                       float *perExpert = nullptr, const FastllmCudaMoeStageEvents &events = {},
                       bool *dependentDown = nullptr) {
    if (dependentDown) *dependentDown = false;
    if (SupportsNVFP4WideDecode(layout)) {
        if constexpr (std::is_same_v<T, float>) {
            if (perExpert && layout.hidden == 2048 && layout.inter == 512 &&
                layout.gateScaleCols == 128 && layout.downScaleCols == 32 &&
                !((uintptr_t(input.cudaData) | uintptr_t(gateOutput.cudaData)) & 31)) {
                constexpr int pairs = 8, rows = 8;
                FastllmNVFP4OffloadGateExactWideKernel<float, pairs, true>
                    <<<dim3(512 / pairs, topk), pairs * 32, 0, cudaStreamPerThread>>>(
                        static_cast<const float *>(input.cudaData), cache.routeSlots, cache.records,
                        static_cast<float *>(gateOutput.cudaData), topk, 2048, 512, 128,
                        layout.recordStride, layout.scalesOffset);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12030
                if (!events.downReady && !events.gateDone && !events.downStart && FastllmCudaRuntimeArch() >= 90) {
                    if (dependentDown) *dependentDown = true;
                    return fastllm::cuda_launch::Launch<FastllmNVFP4DownExpertsKernel<float, rows, true, true>>(
                        dim3(2048 / rows, topk), dim3(rows * 16), 0, cudaStreamPerThread,
                        static_cast<const float *>(gateOutput.cudaData), cache.routeSlots, cache.records,
                        perExpert, 512, 2048, 32, layout.recordStride, layout.downOffset, layout.scalesOffset,
                        static_cast<const int32_t *>(nullptr), static_cast<const uint64_t *>(nullptr),
                        static_cast<const int32_t *>(nullptr), 0);
                }
#endif
                if (!FastllmMoeWaitDown(events)) return false;
                FastllmNVFP4DownExpertsKernel<float, rows, true>
                    <<<dim3(2048 / rows, topk), rows * 16, 0, cudaStreamPerThread>>>(
                        static_cast<const float *>(gateOutput.cudaData), cache.routeSlots, cache.records,
                        perExpert, 512, 2048, 32, layout.recordStride, layout.downOffset, layout.scalesOffset);
                return cudaGetLastError() == cudaSuccess;
            }
        }
        constexpr int rowPairsPerBlock = 4;
        const dim3 gateGrid(
            (layout.inter + rowPairsPerBlock - 1) / rowPairsPerBlock,
            topk);
        FastllmNVFP4OffloadGateExactWideKernel<T, rowPairsPerBlock>
            <<<gateGrid, rowPairsPerBlock * 32, 0,
               cudaStreamPerThread>>>(
            reinterpret_cast<const T *>(input.cudaData), cache.routeSlots,
            cache.records, reinterpret_cast<T *>(gateOutput.cudaData), topk,
            layout.hidden, layout.inter, layout.gateScaleCols,
            layout.recordStride, layout.scalesOffset);
        if (!FastllmMoeWaitDown(events)) return false;
        if (perExpert != nullptr) {
            constexpr int outputRows = 16;
            FastllmNVFP4DownExpertsKernel<T, outputRows>
                <<<dim3((layout.hidden + outputRows - 1) / outputRows, topk),
                   outputRows * 16, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const T *>(gateOutput.cudaData), cache.routeSlots,
                cache.records, perExpert, layout.inter, layout.hidden,
                layout.downScaleCols, layout.recordStride, layout.downOffset,
                layout.scalesOffset);
        } else {
            FastllmNVFP4OffloadDownExactWideKernel<T, kMaxTopK>
                <<<layout.hidden, topk * 32, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const T *>(gateOutput.cudaData),
                cache.routeSlots, cache.records,
                reinterpret_cast<T *>(output.cudaData), scores, topk,
                layout.inter, layout.hidden, layout.downScaleCols,
                layout.recordStride, layout.downOffset,
                layout.scalesOffset);
        }
    } else {
        const dim3 gateGrid(layout.inter, topk);
        FastllmNVFP4OffloadGateKernel<T, 64>
            <<<gateGrid, 64, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const T *>(input.cudaData), cache.routeSlots,
            cache.records, reinterpret_cast<T *>(gateOutput.cudaData), topk,
            layout.hidden, layout.inter, layout.gateBlockK,
            layout.gateBlockM, layout.gateScaleCols, layout.recordStride,
            layout.scalesOffset);
        if (!FastllmMoeWaitDown(events)) return false;
        FastllmNVFP4OffloadDownKernel<T, 64, kMaxTopK>
            <<<layout.hidden, topk * 64, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const T *>(gateOutput.cudaData),
            cache.routeSlots, cache.records,
            reinterpret_cast<T *>(output.cudaData), scores, topk,
            layout.inter, layout.hidden, layout.downBlockK,
            layout.downBlockM, layout.downScaleCols,
            layout.recordStride, layout.downOffset,
            layout.scalesOffset);
    }
    return cudaGetLastError() == cudaSuccess;
}

void ResetWarmupSlots(DeviceCache &cache, size_t records, int slots) {
    checkCudaErrors("MoE reset warmup slots", cudaMemset(cache.slotKeys, 0xff, slots * sizeof(int32_t)));
    checkCudaErrors("MoE reset warmup keys", cudaMemset(cache.keyToSlot, 0xff, records * sizeof(int32_t)));
    checkCudaErrors("MoE reset warmup ages", cudaMemset(cache.lastUsed, 0, slots * sizeof(unsigned long long)));
    if (cache.hostKeyToSlot) std::fill_n(cache.hostKeyToSlot, records, -1);
}

} // namespace

void FastllmCudaGrowMoeCache(const std::vector<std::vector<fastllm::Data *>> &weights,
                            int device, uint64_t extraBytes, uint64_t headroom) {
    // This is a startup-only operation. Restrict it to this model, never
    // iterate the global cache registry or charge one GPU's slack twice.
    for (const auto &table : weights) {
        auto *group = FindGroup(table.data(), int(table.size()));
        if (!group) continue;
        std::lock_guard<std::mutex> guard(group->mutex);
        auto it = group->deviceCaches.find(device);
        if (it == group->deviceCaches.end() || !it->second || !it->second->storage) continue;
        auto &cache = *it->second;
        if (!cache.ready || cache.elastic || cache.frequencyActive || !cache.prefillWorkspace.expired()) return;
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free <= cache.reserveBytes ||
            free - cache.reserveBytes <= headroom) return;
        const uint64_t limit = cache.storage->Limit(std::min(extraBytes, free - cache.reserveBytes - headroom));
        if (limit <= cache.recordBytes) return;

        auto plan = PlanExpertSlots(*group, cache, device, limit, kMaxTopK);
        const int slots = int(plan.offsets.size());
        if (slots <= cache.slots || slots > cache.metadataSlots || plan.bytes <= cache.recordBytes) return;
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess || !cache.storage->Grow(plan.bytes)) return;

        // Uniform layouts append slots without moving any records. Different
        // GGUF strides can move partition boundaries, invalidating warmup keys.
        bool preserve = std::equal(cache.hostSlotOffsets.begin(), cache.hostSlotOffsets.end(), plan.offsets.begin());
        for (size_t i = 0; preserve && i < cache.layerSlots.size(); ++i) {
            const auto old = cache.layerSlots[i], next = plan.layers[i];
            if (old.count && (old.begin != next.begin || old.count > next.count)) preserve = false;
        }
        if (!preserve) ResetWarmupSlots(cache, group->totalRecords, slots);
        if (cache.slotOffsets)
            checkCudaErrors("MoE expanded offsets", cudaMemcpy(cache.slotOffsets, plan.offsets.data(),
                            slots * sizeof(uint64_t), cudaMemcpyHostToDevice));
        checkCudaErrors("MoE growth fence", cudaDeviceSynchronize());
        std::printf("[Fastllm] GPU %d MoE cache after warmup: %d -> %d slots, %.2f -> %.2f MiB.\n",
            device, cache.slots, slots, cache.recordBytes / 1048576.0, plan.bytes / 1048576.0);
        cache.slots = slots;
        cache.recordBytes = plan.bytes;
        cache.layerSlots = std::move(plan.layers);
        cache.hostSlotOffsets = std::move(plan.offsets);
        cache.PublishSpans();
        cache.ensureThreads = fastllm::cuda::ExpertCacheThreads(slots, prop.maxThreadsPerBlock);
        cache.decode.reset();
        cache.frequency.reset();
        cache.frequencyResidencyDirty = true;
        ResetEpResidency(cache);
        return;
    }
}

bool FastllmCudaMoeCacheRequested() {
    return fastllm::GetMoeCudaCacheBytes() > 0;
}

bool FastllmCudaGlm5DiskExpert(const fastllm::Data &input, const fastllm::Data &scores,
        const fastllm::Data &gate, const fastllm::Data &down, fastllm::Data &activation,
        fastllm::Data &output, float limit) {
    using namespace fastllm;
    if (input.dataType != BFLOAT16 || input.dims.size() != 2 || input.dims[0] <= 0 ||
        gate.dataType != NVFP4_BLOCK_16_E4M3_PACKED || down.dataType != gate.dataType ||
        gate.dims.size() != 2 || down.dims.size() != 2 ||
        !input.cudaData || !scores.cudaData || !gate.cudaData || !down.cudaData) return false;
    const int rows = input.dims[0], hidden = input.dims[1], inter = down.dims[1];
    if (hidden % 128 || inter % 128 || gate.dims != std::vector<int>({2 * inter, hidden}) ||
        down.dims[0] != hidden || scores.dataType != FLOAT32 || scores.Count(0) != rows) return false;
    activation.dataType = BFLOAT16;
    activation.Resize({rows, inter});
    activation.ToDevice(CUDA, input.dataDeviceIds, false); activation.Allocate(false);
    output.dataType = FLOAT32;
    output.Resize({rows, hidden});
    output.ToDevice(CUDA, input.dataDeviceIds, false); output.Allocate(false);
    fastllm::cuda::glm5_cache::Gate<<<dim3(inter / 128, rows), 1024, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16*)input.cudaData, nullptr, (const uint8_t*)gate.cudaData,
        (const float*)scores.cudaData, (__nv_bfloat16*)activation.cudaData, hidden, inter, 0, limit, 1);
    fastllm::cuda::glm5_cache::Down<<<dim3(hidden / 16, rows), 128, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16*)activation.cudaData, nullptr, (const uint8_t*)down.cudaData,
        (float*)output.cudaData, hidden, inter, 0, 0);
    checkCudaErrors("Disk compact GLM experts", cudaGetLastError());
    return true;
}

bool FastllmCudaPrepareMoeCache(
        const FastllmCudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights, bool allowStreaming) {
    return FastllmCudaPrepareMoeCacheWithBudgets(layers, layerCount, registerNumaWeights,
        allowStreaming, {}, false);
}

bool FastllmCudaCanBorrowHostMoeLayer(const FastllmCudaMoeCacheLayer &layer) {
    if (!layer.weights || layer.weightsBatch < 4 || layer.weightsBatch % 2 ||
        layer.deepSeekV41 || layer.glm5 || layer.swigluLimit != 0.0f) return false;
    OffloadLayout first;
    for (int i = 2; i < layer.weightsBatch; i += 2) {
        auto *gate = layer.weights[i], *down = layer.weights[i + 1];
        OffloadLayout layout;
        if (!gate || gate->dataType != fastllm::NVFP4_BLOCK_16_E4M3 ||
            !ValidateWeightPair(gate, down, i == 2 ? nullptr : &first, layout) ||
            !CanBorrowCompactPair(*gate, *down, layout)) return false;
        if (i == 2) first = layout;
    }
    return true;
}

bool FastllmCudaPrepareMoeCacheWithBudgets(
        const FastllmCudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights, bool allowStreaming,
        const std::map<int, uint64_t> &deviceBudgets, bool fullyResident) {
    return FastllmCudaPrepareMoeCacheWithBudgets(layers, layerCount, registerNumaWeights, allowStreaming,
        deviceBudgets, fullyResident, FastllmCompactHostWeights::Snapshot);
}

static bool PrepareMoeCacheImpl(
        const FastllmCudaMoeCacheLayer *layers, int layerCount,
        const std::function<void()> &registerNumaWeights, bool allowStreaming,
        const std::map<int, uint64_t> &deviceBudgets, bool fullyResident, FastllmCompactHostWeights hostWeights,
        const std::shared_ptr<ExpertExchange> &exchange,
        const std::shared_ptr<const MoeCacheFamily> &family = {}) {
    if (!FastllmCudaMoeCacheRequested() && !(allowStreaming && registerNumaWeights)) {
        return false;
    }
    if (layers == nullptr || layerCount <= 0 ||
        layers[0].weights == nullptr || layers[0].weightsBatch < 4 ||
        (layers[0].weightsBatch & 1)) {
        return false;
    }
    const int experts = layers[0].weightsBatch / 2 - 1;
    if (experts <= 0) {
        return false;
    }

    std::lock_guard<std::mutex> registryGuard(RegistryMutex());
    if (layers[0].weights[2] != nullptr &&
        TableRegistry().count(layers[0].weights[2]) != 0) {
        return true;
    }

    // Shared compact layouts come from NUMA registration. Ordinary GLM GGUF
    // must instead be snapshotted before NUMA repacks the original blocks.
    const bool canonicalGlmGGUF = layers[0].glm5 && layers[0].weights[2] &&
        layers[0].weights[2]->dataType == fastllm::DataType::DATA_GGUF_FORMAT;
    if ((layers[0].deepSeekV41 || layers[0].glm5) && !registerNumaWeights) return false;
    if (!layers[0].weights[2]) return false;
    const bool opaqueFormat = layers[0].weights[2]->dataType==fastllm::EXL3;
    const bool registerBeforeSnapshot = opaqueFormat || layers[0].deepSeekV41 ||
        (layers[0].glm5 && !canonicalGlmGGUF);
    if (registerBeforeSnapshot) {
        if (!registerNumaWeights) return false;
        registerNumaWeights();
    }
    const bool rawHost = opaqueFormat && layers[0].weights[2]->numasData.empty();
    // Preserve the native R4 fast path for its original uniform Q2_K/Q4_K
    // group. Mixed V4.1 groups use canonical records with per-layer layouts.
    bool canonicalV41GGUF = false;
    if (layers[0].deepSeekV41) for (int layer = 0; layer < layerCount; ++layer) {
        if (!layers[layer].weights || layers[layer].weightsBatch != (experts+1)*2) return false;
        for (int position = 2; position < layers[layer].weightsBatch; position += 2) {
            const auto *gate = layers[layer].weights[position], *down = layers[layer].weights[position+1];
            if (gate && down && (gate->dataType == fastllm::DATA_GGUF_FORMAT ||
                    down->dataType == fastllm::DATA_GGUF_FORMAT) &&
                (gate->dataType != fastllm::DATA_GGUF_FORMAT || down->dataType != fastllm::DATA_GGUF_FORMAT ||
                 gate->ggmlType != GGML_TYPE_Q2_K_R4 || down->ggmlType != GGML_TYPE_Q4_K_R4))
                canonicalV41GGUF = true;
        }
    }
    const auto validateV41 = canonicalV41GGUF ? ValidateV41CanonicalGGUFPair : ValidateV41GGUFPair;
    OffloadLayout layout;
    layout.experts = experts;
    std::vector<OffloadLayout> layerLayouts;
    layerLayouts.reserve(layerCount);
    bool first = true;
    for (int layer = 0; layer < layerCount; ++layer) {
        if (layers[layer].weights == nullptr ||
            layers[layer].weightsBatch != (experts + 1) * 2 ||
            layers[layer].deepSeekV41 != layers[0].deepSeekV41 ||
            layers[layer].glm5 != layers[0].glm5 ||
            layers[layer].qwen38FlashNext != layers[0].qwen38FlashNext ||
            layers[layer].standardFp8Graph != layers[0].standardFp8Graph ||
            layers[layer].swigluLimit != layers[0].swigluLimit) {
            return false;
        }
        OffloadLayout layerLayout;
        for (int expert = 0; expert < experts; ++expert) {
            const int position = (expert + 1) * 2;
            OffloadLayout observed;
            const bool v41GGUF = layers[0].deepSeekV41 && layers[layer].weights[position] &&
                layers[layer].weights[position+1] &&
                (layers[layer].weights[position]->dataType == fastllm::DATA_GGUF_FORMAT ||
                 layers[layer].weights[position+1]->dataType == fastllm::DATA_GGUF_FORMAT);
            auto validate = [&](const OffloadLayout *expected, OffloadLayout &result) {
                auto *gate = layers[layer].weights[position], *down = layers[layer].weights[position + 1];
                return v41GGUF ? validateV41(gate, down, expected, result)
                               : ValidateWeightPair(gate, down, expected, result, bool(exchange),
                                     (registerNumaWeights || exchange) && !layers[0].deepSeekV41 && !layers[0].glm5);
            };
            if (!validate(expert == 0 ? nullptr : &layerLayout, observed)) {
                const fastllm::Data *gate =
                    layers[layer].weights[position];
                const fastllm::Data *down =
                    layers[layer].weights[position + 1];
                std::fprintf(stderr,
                    "[Fastllm] CUDA expert cache rejected layer %d expert %d: "
                    "requires supported host-resident GGUF, FP16, BF16, NVFP4 or FP8 weights "
                    "with matching layer layouts (gate dtype=%d, down dtype=%d).\n",
                    layer, expert,
                    gate == nullptr ? -1 : static_cast<int>(gate->dataType),
                    down == nullptr ? -1 : static_cast<int>(down->dataType));
                return false;
            }
            const bool scoredFp8 = (layers[0].deepSeekV41 || layers[0].glm5) &&
                observed.weightType == fastllm::DataType::FP8_E4M3_BLOCK_128;
            if (layers[0].deepSeekV41 !=
                (observed.weightType == fastllm::DataType::NVFP4_BLOCK_32_E8M0 || observed.weightType == fastllm::EXL3 || v41GGUF ||
                 (layers[0].deepSeekV41 && scoredFp8))) return false;
            const bool glmGGUF = layers[0].glm5 &&
                observed.weightType == fastllm::DataType::DATA_GGUF_FORMAT;
            if (layers[0].glm5 !=
                (observed.weightType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED || glmGGUF ||
                 (layers[0].glm5 && scoredFp8))) return false;
            if (glmGGUF && !FastllmCudaMoeGlm5GGUFCacheSupported(
                    observed.gateGgmlType, observed.downGgmlType, observed.hidden, observed.inter)) return false;
            if (expert == 0) {
                layerLayout = observed;
                layerLayout.experts = experts;
                layerLayout.deepSeekV41 = layers[0].deepSeekV41;
                layerLayout.glm5 = layers[0].glm5;
                layerLayout.swigluLimit = layers[0].swigluLimit;
                layerLayout.standardFp8Graph = layers[0].standardFp8Graph;
            }
            if (first) {
                observed.experts = experts;
                observed.deepSeekV41 = layers[0].deepSeekV41;
                observed.glm5 = layers[0].glm5;
                observed.swigluLimit = layers[0].swigluLimit;
                observed.standardFp8Graph = layers[0].standardFp8Graph;
                layout = observed;
                first = false;
            } else if (opaqueFormat || (observed.weightType == fastllm::DataType::DATA_GGUF_FORMAT &&
                       (!layers[0].deepSeekV41 || canonicalV41GGUF))) {
                if (layout.weightType != observed.weightType || ((canonicalV41GGUF || opaqueFormat) &&
                    (layout.hidden != observed.hidden || layout.inter != observed.inter))) return false;
                layout.recordStride = std::max(layout.recordStride, observed.recordStride);
            } else {
                OffloadLayout checked;
                if (!validate(&layout, checked)) return false;
            }
        }
        layerLayouts.push_back(layerLayout);
    }

    // The destination format is immutable for the lifetime of this group.
    // Every CUDA fallback and prefill restore explicitly consumes the tag.
    layout.planarMxfp4 = layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 &&
        bool(registerNumaWeights) &&
        (fastllm::CudaTritonMxfp4GroupedEnabled() || (fullyResident && layout.deepSeekV41));
    if (fullyResident && !layout.planarMxfp4) return false;
    for (const auto &budget : deviceBudgets)
        if (budget.first < 0 || budget.first >= FastllmCudaGetDeviceCount() ||
            budget.second > DeviceCacheBudgetBytes(budget.first)) return false;
    std::unique_ptr<OffloadGroup> group(new OffloadGroup());
    group->exchange = exchange;
    group->family = family;
    group->scopeWeights.assign(layers[0].weights, layers[0].weights + layers[0].weightsBatch);
    group->qwen38FlashNext = layers[0].qwen38FlashNext || (exchange != nullptr);
    group->layout = layout;
    group->deviceBudgets = deviceBudgets;
    group->fullyResident = fullyResident;
    for (int layer = 0; layer < layerCount; ++layer)
        group->cacheDevices.push_back(layers[layer].cacheDevice);
    group->allowStreaming = allowStreaming && registerNumaWeights &&
        (opaqueFormat || layout.weightType == fastllm::DATA_GGUF_FORMAT ||
         (layout.glm5 && (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3_PACKED ||
                         layout.weightType == fastllm::FP8_E4M3_BLOCK_128)));
    if (opaqueFormat || layout.weightType == fastllm::DataType::DATA_GGUF_FORMAT) {
        group->layerLayouts = std::move(layerLayouts);
    }
    if (static_cast<size_t>(layerCount) >
            static_cast<size_t>(INT_MAX) /
                static_cast<size_t>(experts)) {
        return false;
    }
    group->totalRecords = static_cast<size_t>(layerCount) * experts;
    if (group->totalRecords > SIZE_MAX / layout.recordStride) {
        return false;
    }
    const size_t requestedSlots = RequestedSlots(
        layout.recordStride, group->totalRecords);
    // V4.1 has registered host experts and separate staging for misses.
    // Admit its small hybrid budgets; each device still validates the actual
    // minimum for its execution mode before allocating resident records.
    const int registrationMinimumSlots = layout.deepSeekV41 ? 0 : kMaxTopK;
    if (requestedSlots < registrationMinimumSlots &&
        !(fastllm::GetMoeCudaCacheBytes() == 0 && group->allowStreaming)) {
        std::fprintf(
            stderr,
            "[Fastllm] CUDA expert cache needs at least %d slots; "
            "the configured budget holds %zu.\n",
            registrationMinimumSlots, requestedSlots);
        return false;
    }
    // A registered backend supplies byte layouts and only the metadata that
    // its CPU representation cannot preserve. Never snapshot shared weights,
    // including transiently during load; registration retains sole ownership.
    const auto *backend = FindExpertCacheBackend(layout.weightType);
    const auto *storage = backend ? backend->storage : nullptr;
    const bool borrowCompact = hostWeights == FastllmCompactHostWeights::BorrowImmutable && !registerNumaWeights &&
        layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 &&
        std::all_of(layers, layers + layerCount, FastllmCudaCanBorrowHostMoeLayer);
    // Borrow supported NUMA layouts; snapshot only formats whose CPU packing
    // cannot yet be restored. GPU records always retain canonical GGUF bytes.
    const bool shareNuma = !opaqueFormat && bool(registerNumaWeights) &&
                          (layout.weightType != fastllm::DataType::DATA_GGUF_FORMAT ||
                           (layout.deepSeekV41 && !canonicalV41GGUF));
    const bool compactSource = borrowCompact || bool(exchange);
    const bool shareGGUF = bool(registerNumaWeights) &&
        ((opaqueFormat && !rawHost) || (layout.weightType == fastllm::DATA_GGUF_FORMAT &&
        (canonicalV41GGUF || (!layout.deepSeekV41 && CanShareGGUFWeights(layers, layerCount)))));
    if (shareNuma && (!storage || layout.recordStride > UINT32_MAX / kMaxTopK ||
                      !storage->plan(layout, group->sharedLayout))) return false;
    const size_t hostStride = shareNuma ? group->sharedLayout.auxiliaryBytes : layout.recordStride;
    size_t hostBytes = 0;
    for (int layer = 0; layer < layerCount; ++layer) {
        group->layerHostOffsets.push_back(hostBytes);
        hostBytes += size_t(experts) * ((rawHost || shareGGUF || compactSource) ? 0 :
            (shareNuma ? hostStride : group->LayerLayout(layer).recordStride));
    }
    void *host = nullptr;
    if (hostBytes) {
        bool mapMetadata = true;
#ifdef USE_NUMAS
        mapMetadata = !shareNuma || fastllm::NumasMoeWeightsArePinned();
#endif
        cudaError_t state = group->hostStorage.Allocate(hostBytes, mapMetadata);
        if (state != cudaSuccess && shareNuma) {
            cudaGetLastError();
            state = group->hostStorage.Allocate(hostBytes, false);
        }
        host = group->hostStorage.Host();
        if (state != cudaSuccess || !host) {
            std::fprintf(stderr, "[Fastllm] CUDA expert cache could not allocate %.3f GiB "
                         "of mapped host metadata: %s.\n", double(hostBytes) / (1ULL << 30),
                         cudaGetErrorString(state));
            cudaGetLastError();
            return false;
        }
        group->hostRecords = static_cast<uint8_t *>(host);
        group->deviceHostRecords = static_cast<uint8_t *>(group->hostStorage.Device());
        if (!group->deviceHostRecords) group->mappedWeights = false;
        if (group->hostStorage.Registrations()) {
            std::fprintf(stderr, "[Fastllm] CUDA expert metadata uses %zu bounded host registrations.\n",
                         group->hostStorage.Registrations());
        }
    }
    group->tableKeys.reserve(layerCount);
    std::vector<fastllm::Data *> expertWeights;
    if (compactSource) {
        group->compactHostWeights.reserve(group->totalRecords * 2);
        group->mappedWeights = false;
    }
    if (shareNuma || shareGGUF) expertWeights.reserve(group->totalRecords * 2);
    for (int layer = 0; layer < layerCount; ++layer) {
        group->tableKeys.push_back(layers[layer].weights[2]);
        const auto &recordLayout = group->LayerLayout(layer);
        for (int expert = 0; expert < experts; ++expert) {
            const int position = (expert + 1) * 2;
            fastllm::Data *gate = layers[layer].weights[position];
            fastllm::Data *down = layers[layer].weights[position + 1];
            uint8_t *record = hostBytes ? group->hostRecords +
                group->layerHostOffsets[layer] + size_t(expert) *
                    (shareNuma ? hostStride : recordLayout.recordStride) : nullptr;
            if (compactSource) {
                group->compactHostWeights.push_back(gate);
                group->compactHostWeights.push_back(down);
            } else if (rawHost) {
                group->rawHostWeights.push_back(gate); group->rawHostWeights.push_back(down);
                gate->hostMoeUnbound = gate->numasData.empty();
                down->hostMoeUnbound = down->numasData.empty();
            } else if (shareNuma || shareGGUF) {
                expertWeights.push_back(gate);
                expertWeights.push_back(down);
                if (shareNuma) storage->snapshot(layout, *gate, *down, record);
            } else {
                if (!group->layerLayouts.empty()) memset(record, 0, recordLayout.recordStride);
                memcpy(record, gate->cpuData, recordLayout.gateBytes);
                memcpy(record + recordLayout.downOffset, down->cpuData, recordLayout.downBytes);
                if (layout.gateScaleBytes) {
                    memcpy(record + layout.scalesOffset, gate->scales.data(), layout.gateScaleBytes);
                    memcpy(record + layout.scalesOffset + layout.gateScaleBytes,
                           down->scales.data(), layout.downScaleBytes);
                }
            }
        }
    }
    if (shareGGUF) {
        if (!registerBeforeSnapshot) registerNumaWeights();
        if (!BindPackedHostWeights(*group, expertWeights)) return false;
        size_t sharedBytes = 0;
        for (const auto &l : group->layerLayouts) sharedBytes += size_t(experts) * l.recordStride;
        std::fprintf(stderr, "[Fastllm] Packed expert cache shares %d NUMA shards per weight; "
            "avoiding a %.3f GiB host weight snapshot.\n",
            group->ggufSources.front().shards, double(sharedBytes) / (1ULL << 30));
    }
    if (rawHost) {
        group->mappedWeights=false;
        fprintf(stderr,"[Fastllm] Opaque expert cache borrows %zu CPU matrices; bounded upload staging, no host weight snapshot.\n",group->rawHostWeights.size());
    }
    if (shareNuma) {
        if (!registerBeforeSnapshot) registerNumaWeights();
        if (!BindNumaWeights(*group, expertWeights, *storage)) {
            std::fprintf(stderr, "[Fastllm] CUDA expert cache requires matching NUMA "
                         "shards after registration; using the configured MoE backend.\n");
            return false;
        }
        std::fprintf(stderr, "[Fastllm] %s expert cache shares %d NUMA shards per weight; "
                     "metadata uses %.3f GiB, avoiding a %.3f GiB host weight snapshot.\n",
                     FormatName(layout), group->sharedLayout.shards, double(hostBytes) / (1ULL << 30),
                     double(group->totalRecords * (layout.recordStride - hostStride)) / (1ULL << 30));
    }
#ifdef USE_NUMAS
    // Both shared shards and snapshot fallbacks must be ready before hybrid lookup.
    if (registerNumaWeights) {
        if (!shareNuma && !shareGGUF && layout.weightType == fastllm::DataType::DATA_GGUF_FORMAT)
            registerNumaWeights();
        group->cpuDecodeReady = true;
        for (int layer = 0; layer < layerCount; ++layer)
            group->cpuDecodeReady &= fastllm::CanRunNumasMoeDecodeExperts(
                layers[layer].weights, layers[layer].weightsBatch);
#ifndef USE_ROCM
    } else if (exchange) {
        // Exchange owns canonical payloads, including F16 pairs represented
        // by the GGUF backend. CPU tasks resolve the current home at replay.
        const bool hostGGUF = layout.weightType == fastllm::DATA_GGUF_FORMAT && NVFP4CpuSplitEnabled() &&
            HostExchangeProjectionSupported(*layers[0].weights[2]) &&
            HostExchangeProjectionSupported(*layers[0].weights[3]);
        group->cpuDecodeReady = (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 ||
                                 layout.standardFp8Graph || hostGGUF) &&
                                fastllm::HostNVFP4DecodeSupported(fastllm::FLOAT32);
#endif
    }
#endif
    group->nativeStandardGGUF = (Is16BitProjectionPair(layout) || group->qwen38FlashNext || (layout.standardFp8Graph &&
        layout.weightType == fastllm::DATA_GGUF_FORMAT)) &&
        StandardNativeGGUFSupported(*group);
    if (group->nativeStandardGGUF)
        std::fprintf(stderr, "[Fastllm] %s expert cache retains native NUMA records.\n",
                     Is16BitProjectionPair(layout) ? FormatName(layout) : "Standard GGUF");
    OffloadGroup *rawGroup = group.get();
    for (int layer = 0; layer < layerCount; ++layer) {
        TableRegistry()[group->tableKeys[layer]] = {rawGroup, layer};
    }
    Groups().push_back(std::move(group));
    if (compactSource) {
        std::fprintf(stderr, "[Fastllm] %s cache uses %d x %d experts from %s, avoiding %.3f GiB of host copies.\n",
            FormatName(layout), layerCount, experts, exchange ? "the exchange plan" : "immutable CPU weights",
            double(rawGroup->totalRecords * layout.recordStride) / (1ULL << 30));
    } else {
        std::fprintf(stderr,
            "[Fastllm] Prepared %d x %d %s experts in %.3f GiB of %s host storage (record %zu bytes).\n",
            layerCount, experts, FormatName(layout), double(hostBytes) / (1ULL << 30),
            rawGroup->deviceHostRecords ? "mapped" : "ordinary", layout.recordStride);
    }
    return true;
}

bool FastllmCudaPrepareMoeCacheWithBudgets(const FastllmCudaMoeCacheLayer *layers, int count,
        const std::function<void()> &registerNumaWeights, bool allowStreaming,
        const std::map<int, uint64_t> &budgets, bool fullyResident, FastllmCompactHostWeights hostWeights) {
    return PrepareMoeCacheImpl(layers, count, registerNumaWeights, allowStreaming, budgets, fullyResident, hostWeights, {});
}

#ifndef USE_ROCM
namespace fastllm {
#include "fastllm-moe-exchange-load.cuh"
static bool TryPrepareMoeExchange(const std::vector<std::vector<Data *>> &tables,
                        const std::vector<std::string> &placements, int device, int topk, MoeExchangeLoad *load,
                        uint64_t groupBudget = 0, int exclusiveLimit = INT_MAX,
                        const std::shared_ptr<const MoeCacheFamily> &family = {}) {
    const int limit = ExchangeLimit();
    if (!limit || tables.empty() ||
        tables.size() != placements.size() || device < 0 || topk < 1 || topk > kMaxTopK ||
        !FastllmCudaMoeCacheRequested() || FastllmCudaGraphIsCapturingFast()) return false;
    if (load && (load->device != device || load->topk != topk || load->limit != limit ||
                 load->tableIds.size() != tables.size())) return false;
    size_t matched = 0;
    std::vector<FastllmCudaMoeCacheLayer> layers;
    std::unordered_set<void *> allocations;
    bool numa = false;
    auto exchange = std::make_shared<ExpertExchange>(device, topk, std::min(limit, exclusiveLimit), false);
    exchange->load = load;
    for (size_t t = 0; t < tables.size(); ++t) {
        const auto &p = placements[t];
        if (p == "cuda" || p == "cuda:" + std::to_string(device)) continue;
        const bool bound = p == "numa" || p.rfind("numa:", 0) == 0;
        if ((!bound && p != "cpu") || (!layers.empty() && numa != bound)) return false;
        numa = bound;
#ifndef USE_NUMAS
        if (numa) return false;
#endif
        const auto &table = tables[t];
        if (load && (load->tableIds[t] != int(layers.size()) ||
                     table.size() != 2 * (size_t(load->experts) + 1))) return false;
        if (table.size() < 4 || table.size() % 2 || table[0] || table[1] ||
            table.size() > INT_MAX || FindGroup(table.data(), int(table.size()))) return false;
        for (size_t i = 2; i < table.size(); ++i) {
            auto *w = table[i];
            if (!w || !ExchangeMatrix(*w)) return false;
            if (w->cpuData) {
                if (!allocations.insert(w->cpuData).second) return false;
            } else {
                if (!load) return false;
                const int home = load->plan.homes[exchange->tensors.size()/2];
                auto part = load->offsets.find(w);
                if (home >= 0 || part == load->offsets.end() ||
                    part->second != size_t(~home) * load->stride + (i % 2 ? load->downOffset : 0)) return false;
                ++matched;
            }
            exchange->tensors.push_back(w);
        }
        layers.push_back({table.data(), int(table.size())});
        layers.back().standardFp8Graph = table[2]->dataType == FP8_E4M3 && NVFP4CpuSplitEnabled();
    }
    if (layers.empty() || (load && matched != load->offsets.size())) return false;
    exchange->managed.assign(exchange->tensors.begin(), exchange->tensors.end());
    std::sort(exchange->managed.begin(), exchange->managed.end(), std::less<const Data *>());
    if (std::adjacent_find(exchange->managed.begin(), exchange->managed.end()) != exchange->managed.end()) return false;
    exchange->numa = numa;
    CudaDeviceScope scope(std::vector<int>{device});
    std::map<int, uint64_t> budgets;
    if (groupBudget) budgets[device] = groupBudget;
    if (!PrepareMoeCacheImpl(layers.data(), int(layers.size()), {}, false, budgets, false,
                             FastllmCompactHostWeights::Snapshot, exchange, family)) return false;
    const auto &first = layers.front();
    auto *group = FindGroup(first.weights, first.weightsBatch);
    if (!group || group->exchange != exchange) return false;
    try {
        auto *cache = GetDeviceCache(*group);
        if (cache && cache->pageableSource && exchange->Seed(*group, *cache) &&
            cache->pageableSource->Init(device)) {
            exchange->Publish(*group, *cache);
            return true;
        }
    } catch (const std::bad_alloc &) {
        // Release below also restores seeds after a partial mapping.
    }
    cudaGetLastError();
    FastllmCudaReleaseMoeCache(const_cast<Data **>(first.weights), first.weightsBatch);
    std::fprintf(stderr, "[Fastllm] Expert exchange unavailable, keeping the original host weights.\n");
    return false;
}

bool PrepareMoeExchange(const std::vector<std::vector<Data *>> &tables,
                        const std::vector<std::string> &placements, int device, int topk,
                        MoeExchangeLoad *load) {
    // An exclusive eviction reuses the incoming expert's physical host home.
    // Only records with identical gate/down sizes and scale layouts can trade places.
    if (!load || !load->records) {
        if (!ExchangeLimit() || tables.size() != placements.size() || device < 0) return false;
        struct Pool { std::vector<std::vector<Data *>> tables; std::vector<std::string> placements; size_t bytes = 0; };
        using Key = std::tuple<int, int, int, int, int, int, int, int, int>;
        std::map<Key, Pool> pools;
        size_t total = 0;
        for (size_t t = 0; t < tables.size(); ++t) {
            if (placements[t] == "cuda" || placements[t] == "cuda:" + std::to_string(device)) continue;
            const auto &w = tables[t];
            OffloadLayout layout;
            if (w.size() < 4 || !w[2] || !w[3] || !ExchangeMatrix(*w[2]) || !ExchangeMatrix(*w[3]) ||
                !ValidateWeightPair(w[2], w[3], nullptr, layout, true, true)) return false;
            Key key{layout.weightType, layout.gateGgmlType, layout.downGgmlType, layout.hidden,
                    layout.inter, layout.gateBlockK, layout.gateBlockM, layout.downBlockK, layout.downBlockM};
            auto &pool = pools[key];
            pool.tables.push_back(w); pool.placements.push_back(placements[t]);
            const size_t bytes = layout.recordStride * (w.size()/2 - 1);
            pool.bytes += bytes; total += bytes;
        }
        if (pools.size() > 1) {
            const uint64_t budget = DeviceCacheBudgetBytes(device);
            // One decode scope per device must start every format pool before
            // a graph containing their expert children can be replayed.
            auto family = std::make_shared<MoeCacheFamily>();
            for (const auto &entry : pools) family->push_back(entry.second.tables.front()[2]);
            std::vector<Pool *> completed;
            for (auto &entry : pools) {
                auto &pool = entry.second;
                const double fraction = double(pool.bytes) / total;
                const auto bytes = uint64_t(budget * fraction);
                const int limit = int(ExchangeLimit() * fraction);
                if (!bytes || !limit || !TryPrepareMoeExchange(pool.tables, pool.placements, device, topk,
                                                               nullptr, bytes, limit, family)) {
                    for (auto *p : completed) FastllmCudaReleaseMoeCache(p->tables.front().data(), int(p->tables.front().size()));
                    return false;
                }
                completed.push_back(&pool);
            }
            return true;
        }
    }
    if (TryPrepareMoeExchange(tables, placements, device, topk, load && load->records ? load : nullptr))
        return true;
    if (load) CancelMoeExchangeLoad(*load);
    return false;
}

bool IsMoeExchangeWeight(const Data *weight) {
    if (!weight || weight->dataDevice != CPU || weight->cpuData || !weight->numasData.empty() ||
        !ExchangeType(weight->dataType)) return false;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups())
        if (group->exchange && std::binary_search(group->exchange->managed.begin(),
                group->exchange->managed.end(), weight, std::less<const Data *>())) return true;
    return false;
}

void DiscardMoeExchange(const std::vector<std::vector<Data *>> &tables) {
    for (const auto &table : tables) {
        auto *group = FindGroup(table.data(), int(table.size()));
        if (group && group->exchange) group->exchange->discard = true;
    }
}
}
#endif

bool FastllmCudaSetMoeCacheBudgetFraction(fastllm::Data **weights, int count, double fraction) {
    if (!std::isfinite(fraction) || fraction <= 0 || fraction > 1) return false;
    auto *group = FindGroup(weights, count);
    if (!group) return false;
    std::lock_guard<std::mutex> lock(group->mutex);
    if (fraction == group->budgetFraction) return true;
    if (!group->deviceCaches.empty()) return false;
    group->budgetFraction = fraction;
    return true;
}

bool FastllmCudaLinkMoeCacheGroups(const std::vector<const fastllm::Data *> &keys) {
    std::lock_guard<std::mutex> guard(RegistryMutex());
    std::vector<OffloadGroup *> members;
    for (const auto *key : keys) {
        const auto it = TableRegistry().find(key);
        if (it == TableRegistry().end()) return false;
        if (std::find(members.begin(), members.end(), it->second.group) == members.end())
            members.push_back(it->second.group);
    }
    if (members.empty()) return false;
    // Repeated preparation must preserve the family used by existing graphs.
    // Only a change of membership requires uninitialized device caches.
    const auto &existing = members.front()->family;
    if (existing && existing->size() == members.size() &&
        std::all_of(members.begin(), members.end(), [&](const OffloadGroup *group) {
            return group->family == existing;
        })) return true;
    for (const auto *group : members) if (!group->deviceCaches.empty()) return false;
    auto family = std::make_shared<MoeCacheFamily>();
    for (const auto *group : members) family->push_back(group->tableKeys.front());
    for (auto *group : members) group->family = family;
    return true;
}

bool FastllmCudaMoeCacheIsQwen38(fastllm::Data **weights, int weightsBatch) {
    std::lock_guard<std::mutex> lock(RegistryMutex());
    if (!weights || weightsBatch < 4) return false;
    auto found = TableRegistry().find(weights[2]);
    return found != TableRegistry().end() && found->second.group->qwen38FlashNext;
}

bool FastllmCudaMoeCacheBorrowsCompactWeights(fastllm::Data *const *weights, int count) {
    if (!weights || count < 4 || !weights[2] || weights[2]->dataType != fastllm::NVFP4_BLOCK_16_E4M3)
        return false;
    std::lock_guard<std::mutex> lock(RegistryMutex());
    const auto it = TableRegistry().find(weights[2]);
    return it != TableRegistry().end() && !it->second.group->compactHostWeights.empty();
}

bool FastllmCudaCanRunMoeCache(
        fastllm::Data **weights, int weightsBatch) {
    if (!FastllmCudaMoeCacheRequested()) {
        return false;
    }
    OffloadGroup *group = FindGroup(weights, weightsBatch);
    if (!group || group->layout.deepSeekV41 || group->layout.glm5) return false;
    auto *cache = GetDeviceCache(*group, false);
    return cache && cache->slots > 0;
}

bool FastllmCudaCanRunMoeHybrid(fastllm::Data **weights, int weightsBatch) {
    return FindHybridGroup(weights, weightsBatch) != nullptr;
}

bool FastllmCudaCanRunMoeHybridPrefill(fastllm::Data **weights, int weightsBatch) {
    const auto *group = FindHybridGroup(weights, weightsBatch);
    const auto *backend = group ? FindExpertCacheBackend(group->layout.weightType) : nullptr;
    return backend && backend->prefill;
}

static bool SharedMoePrefillSupported(const OffloadGroup &group) {
    if (!group.rawHostWeights.empty() || (group.layout.weightType == fastllm::EXL3 && !group.ggufSources.empty()) || NativeSharedRecords(group) || NativeGlmGGUFRecords(group)) return true;
    if (!group.sharedLayout.shards) return false;
    return group.layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 ||
           group.layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 ||
           group.layout.weightType == fastllm::FP8_E4M3 ||
           group.layout.weightType == fastllm::FP8_E4M3_BLOCK_128;
}

static bool MoePrefillCacheEnabled() {
    const char *enabled = std::getenv("FASTLLM_MOE_PREFILL_CACHE");
    return !enabled || std::strcmp(enabled, "0") != 0;
}

bool FastllmCudaGetMoePrefillResidents(fastllm::Data **weights, int experts,
                                  FastllmCudaMoePrefillResidents &view, bool create) {
    view = {};
    if (!MoePrefillCacheEnabled()) return false;
    if (!weights || experts <= 0 || !weights[2]) return false;
    OffloadGroup *group = nullptr;
    int table = -1;
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        auto it = TableRegistry().find(weights[2]);
        if (it == TableRegistry().end()) return false;
        group = it->second.group;
        table = it->second.layer;
    }
    const auto &layout = group->LayerLayout(table);
    const bool supported = SharedMoePrefillSupported(*group) ||
        (layout.weightType == fastllm::DATA_GGUF_FORMAT &&
         (!layout.deepSeekV41 || !group->ggufSources.empty()));
    if (!supported || experts > layout.experts) return false;
    if (create && !GetDeviceCache(*group)) return false;
    const int device = FastllmCudaGetDevice();
    std::lock_guard<std::mutex> lock(group->mutex);
    const auto it = group->deviceCaches.find(device);
    if (it == group->deviceCaches.end() || !it->second) return false;
    const auto &cache = *it->second;
    if (!cache.ready || !cache.slots || !cache.hostKeyToSlot) return false;
    // Both the mapped residency mirror and its payload must be visible to
    // the host planner. The owning model has drained its preceding kernels.
    if (cache.admissionDone) checkCudaErrors("MoE prefill cache residency",
        cudaEventSynchronize(cache.admissionDone));
    view.weights.assign(2*experts, nullptr);
    view.weightType = layout.weightType;
    view.gateType = layout.gateGgmlType; view.downType = layout.downGgmlType;
    view.hidden = layout.hidden; view.inter = layout.inter;
    view.ownerRank = cache.prefillOwnerRank; view.ownerCount = cache.prefillOwnerCount;
    const bool native16 = NativeStandardGGUFRecords(*group) && Is16BitProjectionPair(layout);
    view.nativeWeights = native16 || layout.weightType == fastllm::EXL3 || !group->rawHostWeights.empty() || NativeSharedRecords(*group) || NativeGlmGGUFRecords(*group);
    view.sharedWeights = native16 || SharedMoePrefillSupported(*group);
    view.nativeGlm = layout.glm5 && view.nativeWeights;
    view.nativeGGUF = view.nativeGlm || NativeStandardGGUFRecords(*group);
    const auto span = cache.layerSlots.empty() ?
        fastllm::cuda::CacheSlotSpan{0, cache.slots} : cache.layerSlots[table];
    const int end = cache.LiveEnd(span);
    for (int e = 0; e < experts; ++e) {
        const int slot = cache.hostKeyToSlot[table*layout.experts+e];
        if (slot < span.begin || slot >= end) continue;
        const auto *record = cache.records + (cache.hostSlotOffsets.empty() ?
            size_t(slot) * layout.recordStride : cache.hostSlotOffsets[slot]);
        view.weights[2*e] = record;
        view.weights[2*e+1] = record+layout.downOffset;
    }
    return true;
}

bool FastllmCudaUseMoeHybrid(fastllm::Data **weights, int weightsBatch) {
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group) return false;
    auto *cache = GetDeviceCache(*group, false);
    return cache && (cache->frequency || !cache->decode || !cache->decode->policy.UseGpu());
}

bool FastllmCudaCanRunMoeCacheSmallBatch(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, fastllm::Data **weights,
        int weightsBatch, fastllm::MoeGateType gateType) {
    const bool supportedInput = gateType == fastllm::MoeGateSwiglu && SupportedCacheInput(input) &&
           index.dims.size() == 2 && index.dims[0] == input.dims[0] &&
           index.dims[1] > 0 && index.dims[1] <= kMaxTopK &&
           index.dataDevice == fastllm::DataDevice::CUDA &&
           index.dataType == fastllm::DataType::INT32 &&
           index.cudaData != nullptr && score.dims == index.dims &&
           score.dataDevice == fastllm::DataDevice::CUDA &&
           score.dataType == fastllm::DataType::FLOAT32 &&
           score.cudaData != nullptr &&
           PackedCacheRows(index) && PackedCacheRows(score);
    if (!supportedInput) {
        return false;
    }
    int tableId = -1;
    OffloadGroup *group = FindGroup(weights, weightsBatch, &tableId);
    if (!group || (!FastllmCudaMoeCacheRequested() && !group->allowStreaming)) return false;
    const auto &layout = group->LayerLayout(tableId);
    if (layout.weightType == fastllm::EXL3 && index.dims[1] > 8) return false;
    // Reject incompatible arithmetic before allocating or changing a cache.
    if (input.dims[1] != layout.hidden ||
        ((layout.deepSeekV41 || layout.glm5) &&
         (input.dims[0] != 1 || input.dataType != fastllm::DataType::BFLOAT16))) return false;
    auto *cache = GetDeviceCache(*group);
    return cache && (cache->slots > 0 ||
           (cache->frequencyActive && group->cpuDecodeReady && input.dims[0] == 1));
}

void FastllmCudaReleaseMoeCache(
        fastllm::Data **weights, int weightsBatch) {
    if (weights == nullptr || weightsBatch < 4 || weights[2] == nullptr) {
        return;
    }

    std::unique_ptr<OffloadGroup> released;
    {
        std::lock_guard<std::mutex> registryGuard(RegistryMutex());
        auto table = TableRegistry().find(weights[2]);
        if (table == TableRegistry().end()) {
            return;
        }
        OffloadGroup *group = table->second.group;
        if (weightsBatch != (group->layout.experts + 1) * 2) {
            return;
        }
#ifndef USE_ROCM
        if (auto &x = group->exchange; x && x->seeded) {
            fastllm::CudaDeviceScope scope(std::vector<int>{x->device});
            checkCudaErrors("drain expert exchange", cudaDeviceSynchronize());
            auto &cache = *group->deviceCaches.at(x->device);
            if (!x->active) cache.pageableSource.reset();
            x->Restore(*group, cache);
        }
#endif
        for (const fastllm::Data *key : group->tableKeys) {
            auto entry = TableRegistry().find(key);
            if (entry != TableRegistry().end() && entry->second.group == group) {
                TableRegistry().erase(entry);
            }
        }
        auto entry = std::find_if(
            Groups().begin(), Groups().end(),
            [group](const std::unique_ptr<OffloadGroup> &candidate) {
                return candidate.get() == group;
            });
        if (entry != Groups().end()) {
            released = std::move(*entry);
            Groups().erase(entry);
        }
    }
    if (!released) {
        return;
    }

    int originalDevice = -1;
    cudaGetDevice(&originalDevice);
    released->mailboxHybrid.reset();
    released->cooperativeHybrid.reset();
    released->tensorParallel.reset();
    for (auto &cache : released->deviceCaches) {
        PrintDeviceCacheStats(*cache.second, released->layout);
        ReleaseDeviceCache(*cache.second);
    }
    released->deviceCaches.clear();
    released->exchange.reset();
    if (released->hostRecords != nullptr) {
        released->hostStorage.Reset();
        released->hostRecords = nullptr;
        released->deviceHostRecords = nullptr;
    }
    if (originalDevice >= 0) {
        cudaSetDevice(originalDevice);
    }
}

namespace {
// Both scored models use the shared packed-FP8 cache, with their own
// activation block and input preparation. No model-name dispatch in kernels.
bool ComputeScoredFP8Experts(const fastllm::Data &input, fastllm::Data &activation,
        const OffloadLayout &layout, const uint8_t *records, const int32_t *slots,
        const float *scores, int topk, float *perExpert,
        const int32_t *routeMap = nullptr, int routeCount = 0) {
    if (layout.weightType != fastllm::FP8_E4M3_BLOCK_128 ||
        !(layout.glm5 || layout.deepSeekV41) || input.dataType != fastllm::BFLOAT16 ||
        !records || !scores || !perExpert || topk <= 0 ||
        layout.hidden % 128 || layout.inter % 128) return false;
    const int routes = routeCount ? routeCount : topk;
    const int block = layout.glm5 ? 128 : 32;
    using namespace fastllm::cuda::fp8_cache;
    if (block == 128)
        GateScored<128><<<dim3(layout.inter / 128, routes), 1024, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, slots, records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, true, topk, routeMap);
    else
        GateScored<32><<<dim3(layout.inter / 32, routes), 256, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, slots, records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, true, topk, routeMap);
    DownScored<<<dim3(layout.hidden / 16, routes), 128, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16 *)activation.cudaData, slots, records, perExpert,
        layout.hidden, layout.inter, layout.recordStride, layout.downOffset, routeMap);
    return cudaGetLastError() == cudaSuccess;
}
bool Glm5HybridShape(const OffloadLayout &l) {
    return l.glm5 && l.hidden % 128 == 0 && l.inter % 128 == 0;
}
bool ComputeGlm5Experts(const fastllm::Data &input, fastllm::Data &gateOutput,
        const OffloadLayout &layout, const uint8_t *records, const int32_t *slots,
        const float *scores, int topk, float *perExpert,
        const int32_t *routeMap = nullptr, int routeCount = 0) {
    if (!Glm5HybridShape(layout) || input.dataType != fastllm::DataType::BFLOAT16 || !perExpert)
        return false;
    if (layout.weightType == fastllm::FP8_E4M3_BLOCK_128)
        return ComputeScoredFP8Experts(input, gateOutput, layout, records, slots,
            scores, topk, perExpert, routeMap, routeCount);
    const int routes = routeCount ? routeCount : topk;
    fastllm::cuda::glm5_cache::Gate<<<dim3(layout.inter / 128, routes), 1024, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16 *)input.cudaData, slots, records, scores,
        (__nv_bfloat16 *)gateOutput.cudaData, layout.hidden, layout.inter, layout.recordStride, layout.swigluLimit,
        topk, routeMap);
    fastllm::cuda::glm5_cache::Down<<<dim3(layout.hidden / 16, routes), 128, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16 *)gateOutput.cudaData, slots, records, perExpert,
        layout.hidden, layout.inter, layout.recordStride, layout.downOffset, routeMap);
    return cudaGetLastError() == cudaSuccess;
}
bool ComputeGlm5Cache(const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert) {
    return ComputeGlm5Experts(input, gateOutput, layout, cache.records, cache.routeSlots,
                              scores, topk, perExpert);
}
bool ComputeNVFP4Cache(const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert) {
    switch (input.dataType) {
        case fastllm::DataType::FLOAT32:
            return LaunchNVFP4Cache<float>(input, gateOutput, output, layout, cache, scores, topk, perExpert);
        case fastllm::DataType::FLOAT16:
            return LaunchNVFP4Cache<half>(input, gateOutput, output, layout, cache, scores, topk, perExpert);
        case fastllm::DataType::BFLOAT16:
            return LaunchNVFP4Cache<__nv_bfloat16>(input, gateOutput, output, layout, cache, scores, topk, perExpert);
        default:
            return false;
    }
}

FastllmCudaMoeFP8CacheView FP8CacheView(const OffloadLayout &layout, void **pointers, size_t slots) {
    const bool externalScales = layout.weightType == fastllm::DataType::FP8_E4M3;
    return {
        layout.weightType,
        reinterpret_cast<uint8_t **>(pointers),
        reinterpret_cast<uint8_t **>(pointers + slots),
        externalScales ? reinterpret_cast<float **>(pointers + 2 * slots) : nullptr,
        externalScales ? reinterpret_cast<float **>(pointers + 3 * slots) : nullptr,
        layout.gateBlockM, layout.gateBlockK,
        layout.downBlockM, layout.downBlockK};
}

bool ComputeFP8Cache(const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert) {
    if (layout.glm5 || layout.deepSeekV41)
        return ComputeScoredFP8Experts(input, gateOutput, layout, cache.records,
            cache.routeSlots, scores, topk, perExpert);
    const auto view = FP8CacheView(layout, cache.fp8Pointers, cache.PointerStride());
    return FastllmCudaMoeFP8CacheComputeLimited(input, gateOutput, output, view, cache.routeSlots,
        scores, topk, perExpert, {}, layout.standardFp8Graph ? layout.swigluLimit : 0.f);
}

bool ComputeV41Cache(const fastllm::Data &input, fastllm::Data &activation,
        fastllm::Data &output, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert);

bool ComputeStagedNativeExpert(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &output, const OffloadLayout &layout, const DecodeOverlapWorkspace &work,
        int32_t *slot, const float *score, float *perExpert, const FastllmCudaMoeStageEvents &events) {
    if (layout.weightType==fastllm::EXL3)
        return FastllmCudaExl3Cache(input,work.records,slot,nullptr,layout.recordStride,
            layout.downOffset,layout.inter,layout.gateBlockK,layout.downBlockK,score,1,layout.swigluLimit,perExpert);

    const bool v41 = layout.deepSeekV41 &&
        layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 && input.dataType == fastllm::BFLOAT16;
    const bool scoredFp8 = (layout.glm5 || layout.deepSeekV41) &&
        layout.weightType == fastllm::FP8_E4M3_BLOCK_128 && input.dataType == fastllm::BFLOAT16;
    if (!v41 && !scoredFp8 && input.dataType != fastllm::FLOAT32) return false;
    fastllm::Data gateRow;
    gateRow.FakeFrom(gate, 0); gateRow.Resize({1, layout.inter});
    gateRow.dataDeviceIds = gate.dataDeviceIds;
    // The caller supplies the same block32-quantized BF16 activation used by
    // resident V4.1 experts. Temporary records must keep that arithmetic too.
    if (scoredFp8) return ComputeScoredFP8Experts(input, gateRow, layout, work.records,
        slot, score, 1, perExpert);
    if (v41 || layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3) {
        DeviceCache temporary;
        temporary.slots = work.expertReady.size(); temporary.records = work.records;
        temporary.routeSlots = slot;
        if (v41) return ComputeV41Cache(input, gateRow, output, layout, temporary, score, 1, perExpert);
        return LaunchNVFP4Cache<float>(input, gateRow, output, layout, temporary, score, 1, perExpert, events);
    }
    const auto view = FP8CacheView(layout, work.fp8Pointers, work.expertReady.size());
    return FastllmCudaMoeFP8CacheComputeLimited(input, gateRow, output, view, slot, score, 1,
        perExpert, events, layout.standardFp8Graph ? layout.swigluLimit : 0.f);
}

bool ComputeV41Cache(const fastllm::Data &input, fastllm::Data &activation,
        fastllm::Data &, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert) {
    if (!perExpert || input.dataType != fastllm::DataType::BFLOAT16) return false;
    using namespace fastllm::cuda::dsv41_cache;
    Gate<><<<dim3(layout.inter / 32, topk), 512, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16*)input.cudaData, cache.routeSlots, cache.records, scores,
        (__nv_bfloat16*)activation.cudaData, layout.hidden, layout.inter, layout.recordStride, layout.swigluLimit, 1, nullptr, layout.planarMxfp4, nullptr, FastllmCudaBFloat16SiluTable());
    Down<<<dim3(layout.hidden / 8, topk), 128, 0, cudaStreamPerThread>>>(
        (const __nv_bfloat16*)activation.cudaData, cache.routeSlots, cache.records, perExpert,
        layout.hidden, layout.inter, layout.recordStride, layout.downOffset, nullptr, layout.planarMxfp4);
    return cudaGetLastError() == cudaSuccess;
}

bool FP8HybridShape(const OffloadLayout &) { return true; }
bool GGUFHybridShape(const OffloadLayout &layout) {
    if (layout.glm5)
        return FastllmCudaMoeGlm5GGUFCacheSupported(
            layout.gateGgmlType, layout.downGgmlType, layout.hidden, layout.inter);
    if (layout.deepSeekV41) {
        fastllm::cuda::SharedExpertLayout plan;
        return PlanSharedV41GGUF(layout, plan) ||
            (FastllmCudaV41GGUFSupported(layout.gateGgmlType, layout.downGgmlType) &&
             FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(layout.hidden, layout.inter) != 0);
    }
    return FastllmCudaMoeGGUFCacheSupported(layout.gateGgmlType, layout.hidden) &&
           FastllmCudaMoeGGUFCacheSupported(layout.downGgmlType, layout.inter);
}

bool ComputeGGUFExperts(const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const OffloadLayout &layout, const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert,
        const FastllmCudaMoeStageEvents &events = {}) {
    if (layout.deepSeekV41)
        return FastllmCudaMoeV41GGUFCacheCompute(input, gateOutput, view,
            scores, topk, layout.swigluLimit, perExpert);
    if (layout.glm5)
        return FastllmCudaMoeGlm5GGUFCacheComputeStaged(input, gateOutput, view,
            scores, topk, layout.swigluLimit, perExpert, events);
    auto standardView = view;
    if (layout.standardFp8Graph) standardView.swigluLimit = layout.swigluLimit;
    return FastllmCudaMoeGGUFCacheComputeStaged(input, gateOutput, output, standardView,
        scores, topk, perExpert, events);
}

bool ComputeGGUFCache(const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, const OffloadLayout &layout, const DeviceCache &cache,
        const float *scores, int topk, float *perExpert) {
    FastllmCudaMoeGGUFCacheView view{
        cache.records, cache.routeSlots, layout.recordStride, layout.downOffset,
        layout.gateGgmlType, layout.downGgmlType, layout.hidden, layout.inter,
        cache.ggufWorkspace, cache.ggufWorkspaceBytes, cache.slotOffsets};
    if (cache.frequencyGroup && NativeGlmGGUFRecords(*cache.frequencyGroup)) {
        const auto &group = *cache.frequencyGroup;
        for (size_t table = 0; table < group.layerLayouts.size(); ++table) {
            if (&group.layerLayouts[table] != &layout) continue;
            view.numaGateType = group.ggufSources[table].weights[0].type;
            view.numaDownType = group.ggufSources[table].weights[1].type;
            break;
        }
    }
    if (cache.recordGroup && NativeStandardGGUFRecords(*cache.recordGroup)) {
        const auto &group = *cache.recordGroup;
        bool found = false;
        for (size_t table = 0; table < group.layerLayouts.size(); ++table) {
            if (&group.layerLayouts[table] != &layout) continue;
            SetStandardGGUFLayout(group, table, view); found = true; break;
        }
        if (!found) return false;
    }
    return ComputeGGUFExperts(input, gateOutput, output, layout, view, scores, topk, perExpert);
}

bool Exl3HybridShape(const OffloadLayout &layout) {
    return layout.deepSeekV41 && layout.hidden%128==0 && layout.inter%128==0;
}
bool ComputeExl3Cache(const fastllm::Data &input, fastllm::Data &, fastllm::Data &,
    const OffloadLayout &layout, const DeviceCache &cache, const float *scores, int topk, float *perExpert) {
    return FastllmCudaExl3Cache(input,cache.records,cache.routeSlots,cache.slotOffsets,
        layout.recordStride,layout.downOffset,layout.inter,layout.gateBlockK,layout.downBlockK,
        scores,topk,layout.swigluLimit,perExpert);
}

const ExpertCacheBackend *FindExpertCacheBackend(fastllm::DataType type) {
    static const SharedCacheStorage nvfp4{PlanSharedNVFP4, SnapshotNVFP4Metadata, BindSharedNVFP4};
    static const SharedCacheStorage v41{PlanSharedV41, SnapshotV41, BindSharedV41};
    static const SharedCacheStorage glm5{PlanSharedGlm5, SnapshotV41, BindSharedGlm5};
    static const SharedCacheStorage fp8{PlanSharedFP8, SnapshotFP8Metadata, BindSharedFP8};
    static const SharedCacheStorage v41GGUF{PlanSharedV41GGUF, SnapshotV41GGUF, BindSharedV41GGUF};
    static const ExpertCacheBackend backends[] = {
        {fastllm::EXL3, Exl3HybridShape, nullptr, ComputeExl3Cache, RunExl3CachedPrefill},
        {fastllm::DataType::DATA_GGUF_FORMAT, GGUFHybridShape, &v41GGUF, ComputeGGUFCache},
        {fastllm::DataType::NVFP4_BLOCK_32_E8M0, FP8HybridShape, &v41, ComputeV41Cache},
        {fastllm::DataType::NVFP4_BLOCK_16_E4M3, SupportsNVFP4WideDecode, &nvfp4, ComputeNVFP4Cache},
        {fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED, Glm5HybridShape, &glm5, ComputeGlm5Cache},
        {fastllm::DataType::FP8_E4M3, FP8HybridShape, &fp8, ComputeFP8Cache},
        {fastllm::DataType::FP8_E4M3_BLOCK_128, FP8HybridShape, &fp8, ComputeFP8Cache},
    };
    for (const auto &backend : backends) if (backend.type == type) return &backend;
    return nullptr;
}

template<int MaxQueries = kMaxTopK>
bool EnsureCachedExperts(OffloadGroup *group, DeviceCache *cache, int tableId,
                         const int32_t *indices, int topk, cudaStream_t stream = cudaStreamPerThread,
                         const uint8_t *stagedRecord = nullptr, int stagedExpert = -1,
                         bool stagedNuma = false) {
    if (cache->slots == 0) return false;
#ifndef USE_ROCM
    if (group->exchange && (topk != group->exchange->topk || !group->exchange->active ||
                            !cache->pageableSource || stagedRecord)) return false;
#endif
    cache->frequencyResidencyDirty = true;
    ResetEpResidency(*cache);
    const auto &layout = group->layout;
    const auto span = cache->layerSlots.empty() ? fastllm::cuda::CacheSlotSpan{0, cache->slots} :
        cache->layerSlots[tableId];
    if (topk < 1 || cache->MinimumSlots(tableId) < topk) return false;
    const fastllm::cuda::ExpertCacheView metadata{
        cache->keyToSlot, cache->slotKeys, cache->lastUsed, cache->step,
        cache->hitCount, cache->totalMissCount, cache->slots, cache->mappedKeyToSlot,
        span.begin, span.count, cache->LiveSpan(tableId)};
    if (!fastllm::cuda::EnsureExpertCache<MaxQueries>(
            metadata, indices, tableId * layout.experts, layout.experts, topk,
            cache->routeSlots, cache->missExperts, cache->missSlots, cache->missCount,
            cache->ensureThreads, stream)) return false;
    if (cache->pageableSource) return cache->pageableSource->Copy(tableId, cache->records,
        cache->missExperts, cache->missSlots, cache->missCount, cache->slotOffsets,
        topk, cache->copyLaunch, stream);
    const auto &shared = group->sharedLayout;
    if (!group->ggufSources.empty()) {
        const auto &source = group->ggufSources[tableId];
        if (NativeStandardGGUFRecords(*group))
            return fastllm_gguf_restore::CopyNativeRecords(source,
                cache->numaPointers + size_t(tableId) * layout.experts * 2 * source.shards,
                cache->records, stream, cache->missExperts, cache->missSlots, cache->missCount,
                cache->slotOffsets, 0, stagedNuma ? stagedRecord : nullptr, stagedExpert) == cudaSuccess;
        return fastllm_gguf_restore::CopyRecords(source,
            cache->numaPointers + size_t(tableId) * layout.experts * 2 * source.shards,
            cache->records, stream, cache->missExperts, cache->missSlots,
            cache->missCount, cache->slotOffsets, 0, stagedRecord, stagedExpert, nullptr, stagedNuma) == cudaSuccess;
    }
    if (shared.shards > 0) {
        void *const *pointers = cache->numaPointers +
            size_t(tableId) * layout.experts * 2 * shared.shards;
        const uint8_t *metadata = shared.auxiliaryBytes ? group->deviceHostRecords +
            size_t(tableId) * layout.experts * shared.auxiliaryBytes : nullptr;
        return fastllm::cuda::CopySharedExpertRecords(shared, pointers, metadata,
            cache->records, cache->missExperts, cache->missSlots, cache->missCount,
            topk, cache->copyLaunch, stream);
    }
    const auto &recordLayout = group->LayerLayout(tableId);
    const uint8_t *sourceTable = group->deviceHostRecords + group->layerHostOffsets[tableId];
    if (!fastllm::cuda::CopyRecords(
            {sourceTable, cache->records, recordLayout.recordStride,
             layout.recordStride, recordLayout.recordStride, cache->slotOffsets, stagedRecord, stagedExpert},
            cache->missExperts, cache->missSlots, cache->missCount, topk,
            cache->copyLaunch, stream)) return false;
    return cudaGetLastError() == cudaSuccess;
}

__global__ void LookupHybridRoutes(const int32_t *indices, const int32_t *keys,
        const int32_t *slotKeys, int32_t *result, int base, int experts, int topk,
        int resultStride = kMaxTopK) {
    for (int r = threadIdx.x; r < topk; r += blockDim.x) {
        const int expert = indices[r];
        const int key = base + expert;
        const int slot = expert >= 0 && expert < experts ? keys[key] : -1;
        result[r] = expert;
        result[resultStride + r] = slot >= 0 && slotKeys[slot] == key ? slot : -1;
    }
}

// Residency is resolved on the GPU; CPU misses never demand-fill a slot.
// Non-nested mutex protecting only CPU thread-pool calls when multiple GPU
// owners (e.g. TP2 EP2 ranks) execute routed MoE concurrently on the same layer.
// Never held across GPU kernel launches, DMA submissions, mailbox waits, or NCCL.
static std::mutex &HostMoePoolMutex() {
    static std::mutex m;
    return m;
}

__global__ void LookupFrequencyRoutes(const int32_t *indices, const int32_t *keys,
        const int32_t *slotKeys, int32_t *result, int32_t *gpuIndices, int32_t *routeSlots,
        unsigned long long *hits, unsigned long long *misses, int base, int experts, int topk) {
    const int r = threadIdx.x;
    const int expert = r < topk ? indices[r] : -1;
    const bool valid = r < topk && expert >= 0 && expert < experts;
    const int key = base + expert;
    const int slot = valid ? keys[key] : -1;
    const bool resident = valid && slot >= 0 && slotKeys[slot] == key;
    const unsigned validMask = __ballot_sync(0xffffffff, valid);
    const unsigned mask = __ballot_sync(0xffffffff, resident);
    if (r == 0) {
        *hits += __popc(mask);
        *misses += __popc(validMask & ~mask);
    }
    if (r < topk) {
        result[r] = expert;
        result[kMaxTopK + r] = resident ? slot : -1;
        gpuIndices[r] = !valid ? -2 : (resident ? expert : -1);
        routeSlots[r] = resident ? slot : -1;
    }
}

// Host residency was synchronized before planning. Touch the compact hit list
// without a demand-fill lookup or an empty record-copy launch for each row.
// Row-ordered ages preserve LRU ordering even for repeated expert slots.
__global__ void TouchResidentRoutes(const int32_t *slots, const int32_t *routes,
        unsigned long long *lastUsed, unsigned long long *step,
        unsigned long long *hitCount, int hits, int rows, int topk,
        unsigned long long *missCount = nullptr, int misses = 0) {
    __shared__ unsigned long long base;
    if (threadIdx.x == 0) {
        base = *step;
        *step = base + rows;
        *hitCount += hits;
        if (missCount) *missCount += misses;
    }
    __syncthreads();
    for (int r = threadIdx.x; r < hits; r += blockDim.x)
        atomicMax(lastUsed + slots[r], base + routes[r] / topk + 1);
}

// Decode metadata is tiny and already pinned. One mapped read also updates
// residency, replacing four graph memcpy nodes and a separate touch kernel.
__global__ void UploadExpertParallelRoutes(const int32_t *host, int stride,
        float *scores, int32_t *owners, int32_t *slots, int32_t *routes,
        unsigned long long *lastUsed, unsigned long long *step,
        unsigned long long *hitCount, int rows, int topk, int gpuCount, int hits,
        int32_t *activeRoutes, unsigned long long *missCount) {
    __shared__ unsigned long long base;
    __shared__ int gpuRoutes, residentRoutes;
    if (threadIdx.x == 0) {
        gpuRoutes = activeRoutes ? host[8 * stride] : gpuCount;
        residentRoutes = activeRoutes ? host[8 * stride + 1] : hits;
        if (activeRoutes) *activeRoutes = residentRoutes;
        if (missCount) *missCount += host[8 * stride + 2];
        if (residentRoutes || missCount) {
            base = *step;
            *step = base + rows;
            *hitCount += residentRoutes;
        }
    }
    for (int i = threadIdx.x; i < rows * topk; i += blockDim.x) {
        scores[i] = reinterpret_cast<const float *>(host + 2 * stride)[i];
        owners[i] = host[4 * stride + i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < gpuRoutes; i += blockDim.x) {
        const int slot = host[6 * stride + i];
        slots[i] = slot;
        routes[i] = host[7 * stride + i];
        if (i < residentRoutes) atomicMax(lastUsed + slot, base + routes[i] / topk + 1);
    }
}

__global__ void TouchSparseResidentRoutes(const int32_t *ids, const int32_t *slots,
        unsigned long long *lastUsed, unsigned long long *step,
        unsigned long long *hits, unsigned long long *misses, int rows, int topk) {
    __shared__ unsigned long long base;
    if (threadIdx.x == 0) base = atomicAdd(step, (unsigned long long)rows);
    __syncthreads();
    for (int r = threadIdx.x; r < rows * topk; r += blockDim.x) {
        if (ids[r] < 0) continue;
        if (slots[r] >= 0) {
            atomicMax(lastUsed + slots[r], base + r / topk + 1);
            atomicAdd(hits, 1ULL);
        } else atomicAdd(misses, 1ULL);
    }
}

// Run after current GPU experts finish reading their slots. Protect/touch
// every still-resident current route and admit at most one cold CPU route.
// Residency is checked here because current GPU refills may have evicted a
// route that was resident at the earlier host lookup.
__global__ void BuildHybridPrefetchRoutes(const int32_t *indices, const int32_t *keys,
        const int32_t *slotKeys, int32_t *requests, int base, int experts, int topk, int candidate) {
    const int r = threadIdx.x;
    if (r >= topk) return;
    const int expert = indices[r];
    const int key = base + expert;
    const int slot = expert >= 0 && expert < experts ? keys[key] : -1;
    requests[r] = (r == candidate || (slot >= 0 && slotKeys[slot] == key)) ? expert : -1;
}

__global__ void ReduceHybridExperts(const float *cpu, const float *gpu,
        const int32_t *gpuIndices, const float *scores, float *output, int hidden, int topk) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0;
    for (int r = 0; r < topk; ++r) {
        if (gpuIndices[r] == -2) continue;
        const float value = (gpuIndices[r] == -1 ? cpu : gpu)[r * hidden + col];
        sum = __fadd_rn(sum, __fmul_rn(value, scores[r]));
    }
    output[col] = sum;
}

__global__ void ReduceExpertParallel(const float *cpu, const float *gpu,
        const int32_t *owners, const float *scores, float *output,
        int hidden, int topk, int rank, int routingRank) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    const int row = blockIdx.y;
    cpu += size_t(row) * topk * hidden;
    gpu += size_t(row) * topk * hidden;
    owners += row * topk;
    scores += row * topk;
    output += row * hidden;
    float sum = 0;
    for (int r = 0; r < topk; ++r) {
        if (owners[r] == rank || (owners[r] == -1 && rank == routingRank)) {
            const float value = (owners[r] < 0 ? cpu : gpu)[r * hidden + col];
            // Preserve NUMA's fused FP32 weighted accumulation. Splitting the
            // product and sum adds a rounding even when every route is on CPU.
            sum = __fmaf_rn(value, scores[r], sum);
        }
    }
    output[col] = sum;
}

double HybridNowUs() {
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

static void PrepareFrequencyPolicy(OffloadGroup *group, DeviceCache *cache) {
    const int managedSlots = group->exchange ? group->exchange->view.exclusive : cache->slots;
    if (!cache->frequency) {
        std::vector<int> keys(group->totalRecords), slots(managedSlots);
        std::vector<uint64_t> recordBytes(group->totalRecords);
        std::unordered_map<int, int> partitions;
        for (int layer = 0; layer < int(group->tableKeys.size()); ++layer) {
            auto span = cache->layerSlots.empty() ?
                fastllm::cuda::CacheSlotSpan{0, managedSlots} : cache->layerSlots[layer];
            if (group->exchange && span.begin + span.count > managedSlots) {
                span.count = std::max(0, managedSlots - span.begin);
            }
            const auto bytes = group->LayerLayout(layer).recordStride;
            const int id = partitions.emplace(span.begin, partitions.size()).first->second;
            std::fill_n(recordBytes.begin() + layer * group->layout.experts, group->layout.experts, bytes);
            std::fill_n(keys.begin() + layer * group->layout.experts, group->layout.experts, id);
            std::fill_n(slots.begin() + span.begin, span.count, id);
        }
        const auto config = fastllm::GetMoeCacheConfig();
        cache->frequency = std::make_unique<fastllm::MoeFrequencyPolicy>(
            std::move(keys), std::move(slots), group->tableKeys.size(), config, std::move(recordBytes));
        if (cache->elastic) {
            for (auto span : cache->layerSlots) {
                if (!span.count || !partitions.erase(span.begin)) continue;
                for (int s = cache->LiveEnd(span); s < span.begin + span.count; ++s)
                    cache->frequency->SetSlotAvailable(s, false);
            }
        }
        cache->frequencyGroup = group;
        for (int layer = 0; layer < int(cache->layerSlots.size()); ++layer)
            if (cache->layerSlots[layer].count == 0)
                for (int e = 0; e < group->layout.experts; ++e)
                    cache->frequency->SetCandidateEligible(layer * group->layout.experts + e, false);
        if (!group->expertDevices.empty() || (cache->elastic && cache->prefillOwnerCount > 1)) {
            for (int key = 0; key < int(group->totalRecords); ++key) {
                const int expert = key % group->layout.experts;
                if (expert % cache->prefillOwnerCount != cache->prefillOwnerRank)
                    cache->frequency->SetCandidateEligible(key, false);
            }
        }
        std::fprintf(stderr, "[Fastllm] MoE global frequency cuda:%d: half-life %.3g, interval %d, "
            "max replacements %d, max bytes %llu, min heat %.3g, margin %.3g, factor %.3g, "
            "residence %d, prefill prior %.3g, rank by bytes %d.\n",
            cache->device, config.halfLife, config.updateInterval, config.maxReplacements,
            (unsigned long long)config.maxBytes, config.minHeat, config.replacementMargin,
            config.replacementFactor, config.minimumResidence, config.prefillPrior, int(config.rankByBytes));
    }
    if (cache->frequencyResidencyDirty) {
        // A native decode may overlap admissions on another stream. A host
        // snapshot must observe the complete payload/residency publication,
        // including when the caller deliberately skipped the ordinary wait.
        WaitCacheAdmission(*cache);
        std::vector<int> owners(managedSlots);
        if (!owners.empty()) checkCudaErrors("MoE frequency residency", cudaMemcpyAsync(owners.data(), cache->slotKeys,
            owners.size() * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        checkCudaErrors("MoE frequency residency", cudaStreamSynchronize(cudaStreamPerThread));
        cache->frequency->SetResidents(owners.data());
        cache->frequencyResidencyDirty = false;
    }
}


namespace {
// Only host-backed, whole experts can be evicted independently on each GPU.
bool CanShareExpertStorage(const OffloadGroup &group) {
    return !group.exchange && !group.fullyResident && !group.tensorParallelRequested;
}

bool CacheStorageAvailable(const DeviceCache &cache) {
    return !cache.frequencyActive && cache.prefillWorkspace.expired() && cache.mappedKeyToSlot;
}

__global__ void InvalidateWorkspaceSlots(int first, int count, int *slotKeys,
        int *keyToSlot, int *hostKeyToSlot) {
    int slot = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= first + count) return;
    int key = slotKeys[slot];
    if (key >= 0) {
        if (keyToSlot[key] == slot) keyToSlot[key] = -1;
        if (hostKeyToSlot[key] == slot) hostKeyToSlot[key] = -1;
    }
    slotKeys[slot] = -1;
}
}

static int UploadCacheAdmissions(OffloadGroup &group, DeviceCache &cache,
        const std::vector<fastllm::MoeFrequencyPolicy::Admission> &admissions,
        const fastllm::MoeFrequencyPolicy::RuntimeBudget *budget);

#include "fastllm-moe-elastic.cuh"

std::shared_ptr<fastllm::CudaWorkspace> FastllmCudaGetMoeWorkspace(const fastllm::Data *gate) {
    OffloadGroup *group = nullptr;
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        auto it = TableRegistry().find(gate);
        if (it == TableRegistry().end()) return {};
        group = it->second.group;
    }
    std::lock_guard<std::mutex> lock(group->mutex);
    auto it = group->deviceCaches.find(FastllmCudaGetDevice());
    return it == group->deviceCaches.end() || !it->second ? nullptr :
        it->second->prefillWorkspace.lock();
}

std::shared_ptr<fastllm::CudaWorkspace> FastllmCudaBorrowMoeWorkspace(
        fastllm::Data **weights, int weightsBatch, size_t bytes) {
    if (!bytes || FastllmCudaGraphIsCapturingFast()) return {};
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group || !CanShareExpertStorage(*group) || !group->expertDevices.empty()) return {};
    auto *cache = GetDeviceCache(*group);
    if (!cache) return {};
    std::lock_guard<std::mutex> lock(group->mutex);
    // Prefill scratch can outlive the launch. Keep its single-owner contract.
    if (group->deviceCaches.size() != 1 || cache->prefillOwnerCount != 1 ||
        !CacheStorageAvailable(*cache) || (cache->elastic && cache->LiveCount() == int(group->totalRecords)) ||
        cache->slots < 2 * kMaxTopK) return {};
    bytes = (bytes + 255) / 256 * 256;
    // Prefer a contiguous tail from the largest format partition. Splitting a
    // small loan proportionally can leave no region large enough for an MMQ
    // ring even when total free bytes suffice. Spill into further partitions
    // only when necessary; every partition retains its minimum cache.
    struct Extent { int begin, end; size_t endOffset, available; };
    std::map<int, Extent> extents;
    size_t totalAvailable = 0;
    for (auto span : cache->FixedSlots()) {
        if (span.count <= kMaxTopK || extents.count(span.begin)) continue;
        const int end = span.begin + span.count;
        // Extra slots are interleaved in physical memory across formats.
        // The next logical slot need not follow the last fixed slot.
        const size_t last = cache->hostSlotOffsets[end - 1];
        const size_t endOffset = (last + (last - cache->hostSlotOffsets[end - 2])) / 256 * 256;
        const size_t startOffset = (cache->hostSlotOffsets[span.begin + kMaxTopK] + 255) / 256 * 256;
        if (endOffset <= startOffset) continue;
        extents.emplace(span.begin, Extent{span.begin + kMaxTopK, end, endOffset, endOffset - startOffset});
        totalAvailable += endOffset - startOffset;
    }
    if (totalAvailable < bytes) return {};
    std::vector<fastllm::CudaWorkspace::Region> regions;
    std::vector<std::pair<int, int>> leased;
    size_t capacity = 0;
    int count = 0;
    std::vector<Extent> ordered;
    for (const auto &entry : extents) ordered.push_back(entry.second);
    std::sort(ordered.begin(), ordered.end(), [](const Extent &a, const Extent &b) {
        return a.available != b.available ? a.available > b.available : a.begin < b.begin;
    });
    for (const auto &extent : ordered) {
        if (capacity >= bytes) break;
        const size_t wanted = std::min(bytes - capacity, extent.available);
        int first = extent.end;
        size_t offset = 0, available = 0;
        while (first > extent.begin && available < wanted) {
            --first;
            offset = (cache->hostSlotOffsets[first] + 255) / 256 * 256;
            available = extent.endOffset - offset;
        }
        if (!available) continue;
        regions.push_back({cache->records + offset, available});
        leased.emplace_back(first, extent.end);
        capacity += available; count += extent.end - first;
    }
    if (capacity < bytes) return {};
    if (cache->admissionDone) checkCudaErrors("MoE workspace upload fence", cudaEventSynchronize(cache->admissionDone));
    checkCudaErrors("MoE workspace reader fence", cudaStreamSynchronize(cudaStreamPerThread));
    PrepareFrequencyPolicy(group, cache);
    // Construct before mutating residency, so allocation failure leaves the
    // old cache valid. No client can see the arena until invalidation completes.
    auto workspace = std::make_shared<fastllm::CudaWorkspace>(cache->device,
        std::move(regions),
        [group, cache, leased] {
            std::lock_guard<std::mutex> lock(group->mutex);
            for (const auto &span : leased) for (int slot = span.first; slot < span.second; ++slot)
                cache->frequency->SetSlotAvailable(slot, true);
        });
    for (const auto &span : leased) {
        for (int slot = span.first; slot < span.second; ++slot)
            cache->frequency->SetSlotAvailable(slot, false);
        const int slots = span.second - span.first;
        InvalidateWorkspaceSlots<<<(slots + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            span.first, slots, cache->slotKeys, cache->keyToSlot, cache->mappedKeyToSlot);
    }
    checkCudaErrors("MoE workspace invalidate", cudaStreamSynchronize(cudaStreamPerThread));
    cache->prefillWorkspace = workspace;
    if (!cache->prefillWorkspaceReported) {
        std::fprintf(stderr, "[Fastllm] MoE prefill workspace cuda:%d: borrowing %d/%d slots, %.3f GiB; decode capacity unchanged.\n",
            cache->device, count, cache->slots, capacity / double(size_t(1) << 30));
        cache->prefillWorkspaceReported = true;
    }
    return workspace;
}

void FastllmCudaPlanMoePrefill(fastllm::Data **weights, int experts,
        const int32_t *indices, const float *scores, int rows, int topk,
        const std::unordered_set<int> &selected, FastllmCudaMoePrefillPlan &plan) {
    plan = {};
    if (!MoePrefillCacheEnabled()) return;
    if (!weights || experts <= 0 || !weights[2] || !indices || !scores || rows <= 0 || topk <= 0) return;
    OffloadGroup *group = nullptr;
    int table = -1;
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        const auto it = TableRegistry().find(weights[2]);
        if (it == TableRegistry().end()) return;
        group = it->second.group; table = it->second.layer;
    }
    const auto &layout = group->LayerLayout(table);
    const bool supported = SharedMoePrefillSupported(*group) ||
        (layout.weightType == fastllm::DATA_GGUF_FORMAT &&
         (!layout.deepSeekV41 || !group->ggufSources.empty()));
    if (!supported || experts > layout.experts) return;
    std::lock_guard<std::mutex> lock(group->mutex);
    const auto it = group->deviceCaches.find(FastllmCudaGetDevice());
    if (it == group->deviceCaches.end() || !it->second) return;
    auto *cache = it->second.get();
    if (!cache->ready || !cache->slots || !cache->hostKeyToSlot) return;
    if (cache->admissionDone) checkCudaErrors("MoE prefill previous admission",
        cudaEventSynchronize(cache->admissionDone));
    PrepareFrequencyPolicy(group, cache);
    const int base = table * layout.experts;
    std::vector<int> counts(layout.experts, 0), active(layout.experts, 0), lastRow(layout.experts, -1);
    for (int row = 0; row < rows; ++row) for (int k = 0; k < topk; ++k) {
        const int r = row * topk + k, e = indices[r];
        if (e < 0 || e >= experts) continue;
        active[e] = 1;
        if (scores[r] == 0 || lastRow[e] == row ||
            e % cache->prefillOwnerCount != cache->prefillOwnerRank) continue;
        lastRow[e] = row; ++counts[e];
    }
    auto &policy = *cache->frequency;
    const bool preserveDecode = (layout.weightType != fastllm::DATA_GGUF_FORMAT ||
        Is16BitProjectionPair(layout)) && policy.HasDecodeHistory();
    policy.ObservePrefill(base, counts, rows, preserveDecode);
    std::vector<int> candidates;
    for (int e : selected) {
        --e;
        // EP decode reads each expert on its designated rank. A dynamic
        // prefill worker may compute another rank's miss, but must not fill
        // a cache slot that subsequent decode cannot find.
        if (e >= 0 && e < experts && counts[e] &&
            e % cache->prefillOwnerCount == cache->prefillOwnerRank)
            candidates.push_back(e);
    }
    std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        const float left = preserveDecode ? counts[a] : policy.Score(base + a);
        const float right = preserveDecode ? counts[b] : policy.Score(base + b);
        return left != right ? left > right : a < b;
    });
    plan.weights.assign(2 * experts, nullptr);
    plan.cache = cache;
    plan.table = table;
    for (int e : candidates) {
        const auto admission = policy.SelectPrefill(base + e, base, active, preserveDecode);
        if (admission.key < 0) continue;
        policy.Admit(table, admission);
        auto *record = cache->records + (cache->hostSlotOffsets.empty() ?
            size_t(admission.slot) * layout.recordStride : cache->hostSlotOffsets[admission.slot]);
        plan.weights[2 * e] = record;
        plan.weights[2 * e + 1] = record + layout.downOffset;
        plan.keys.push_back(admission.key); plan.slots.push_back(admission.slot);
    }
}

void FastllmCudaStoreMoePrefillExpert(const FastllmCudaMoePrefillPlan &plan,
        int expert, const fastllm::Data &gate, const fastllm::Data &down) {
    if (expert < 0 || size_t(2 * expert) >= plan.weights.size() || !plan.weights[2 * expert]) return;
    auto &cache = *static_cast<DeviceCache *>(plan.cache);
    auto &group = *cache.frequencyGroup;
    auto shared = group.sharedLayout;
    fastllm::AssertInFastLLM(shared.shards && gate.numasData.size() == shared.shards &&
        down.numasData.size() == shared.shards && !gate.cpuData && !down.cpuData,
        "MoE prefill cache source no longer matches its NUMA layout.");
    // ToCudaTemporary concatenates the real allocation of each shard. The
    // generic mapped view may conservatively include a leading scale offset
    // in its source extent; that is not extra padding between uploaded shards.
    shared.weights[0].shardBytes = gate.GetBytes() / shared.shards;
    shared.weights[1].shardBytes = down.GetBytes() / shared.shards;
    const size_t auxiliaryOffset = (size_t(plan.table) * group.layout.experts + expert) * shared.auxiliaryBytes;
    const uint8_t *auxiliary = nullptr;
    if (shared.auxiliaryBytes) {
        if (group.deviceHostRecords) auxiliary = group.deviceHostRecords + auxiliaryOffset;
        else {
            auto &scratch = cache.frequencyUpload;
            if (scratch.expansionBytes < shared.auxiliaryBytes) {
                scratch.dataType = fastllm::INT8;
                scratch.Resize({int(shared.auxiliaryBytes)});
                scratch.ToDevice(fastllm::CUDA, {cache.device}, false);
                scratch.Allocate(false);
            }
            auxiliary = static_cast<const uint8_t *>(scratch.cudaData);
            checkCudaErrors("MoE prefill pageable metadata", group.hostStorage.CopyToDeviceAsync(
                scratch.cudaData, group.hostRecords + auxiliaryOffset, shared.auxiliaryBytes, cudaStreamPerThread));
        }
    }
    fastllm::AssertInFastLLM(fastllm::cuda::CopySharedExpertRecord(shared, nullptr,
        static_cast<const uint8_t *>(gate.cudaData), static_cast<const uint8_t *>(down.cudaData),
        auxiliary, static_cast<uint8_t *>(plan.weights[2 * expert]), cudaStreamPerThread),
        "MoE prefill cache conversion failed.");
}

void FastllmCudaPublishMoePrefill(const FastllmCudaMoePrefillPlan &plan) {
    if (plan.keys.empty()) return;
    auto &cache = *static_cast<DeviceCache *>(plan.cache);
    ResetEpResidency(cache);
    auto &buffer = cache.prefillChanges;
    const int count = plan.keys.size();
    buffer.dataType = fastllm::INT32;
    buffer.Resize({2, count}); buffer.ToDevice(fastllm::CUDA, {cache.device}, false); buffer.Allocate(false);
    auto *changes = static_cast<int32_t *>(buffer.cudaData);
    checkCudaErrors("MoE prefill admission keys", cudaMemcpyAsync(changes, plan.keys.data(),
        count * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    checkCudaErrors("MoE prefill admission slots", cudaMemcpyAsync(changes + count, plan.slots.data(),
        count * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    PublishCacheAdmissions<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        cache.keyToSlot, cache.slotKeys, cache.mappedKeyToSlot, cache.lastUsed, cache.step, changes, count);
    checkCudaErrors("MoE prefill admission", cudaGetLastError());
    for (int key : plan.keys) {
        const auto &layout = cache.frequencyGroup->LayerLayout(key / cache.frequencyGroup->layout.experts);
        cache.uploadedExpertBytes += layout.gateBytes + layout.downBytes;
    }
    if (cache.admissionDone) checkCudaErrors("MoE prefill admission fence",
        cudaEventRecord(cache.admissionDone, cudaStreamPerThread));
}

struct FastllmCudaMoePrefillCache::State {
    fastllm::Data **source = nullptr;
    std::vector<fastllm::Data *> weights;
    std::vector<std::unique_ptr<fastllm::Data>> aliases;
    FastllmCudaMoePrefillResidents resident;
    FastllmCudaMoePrefillPlan admission;
    OffloadGroup *group = nullptr;
    DeviceCache *cache = nullptr;
    int table = -1;
    bool finished = false;
    ~State() {
        // Data owns its payload but not the legacy linear auxiliary vectors.
        // These aliases are scope-local; retain neither bias allocations nor
        // other kernel scratch after their last compute fence.
        std::unordered_set<void *> auxiliary;
        for (const auto &alias : aliases) if (alias) {
            for (void *pointer : alias->extraCudaData) if (pointer) auxiliary.insert(pointer);
            for (void *pointer : alias->extraCudaHalfData) if (pointer) auxiliary.insert(pointer);
        }
        for (void *pointer : auxiliary) FastllmCudaForceFree(pointer);
    }
};

FastllmCudaMoePrefillCache::FastllmCudaMoePrefillCache() : state(new State) {}
FastllmCudaMoePrefillCache::~FastllmCudaMoePrefillCache() = default;

bool FastllmCudaMoePrefillCache::Begin(fastllm::Data **weights, int experts,
        const int32_t *indices, const float *scores, int rows, int topk,
        const std::unordered_set<int> &selected, bool admit) {
    auto &s = *state;
    if (!FastllmCudaGetMoePrefillResidents(weights, experts, s.resident, admit) ||
        !s.resident.sharedWeights) return false;
    {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        const auto found = TableRegistry().find(weights[2]);
        if (found == TableRegistry().end()) return false;
        s.group = found->second.group; s.table = found->second.layer;
    }
    s.cache = GetDeviceCache(*s.group, false);
    if (!s.cache) return false;
    s.source = weights;
    // A worker may read resident records, but only the owning deployment may
    // allocate/admit. Whole-expert EP uses each worker's explicit owner rank.
    if (admit || s.resident.ownerCount > 1)
        FastllmCudaPlanMoePrefill(weights, experts, indices, scores, rows, topk, selected, s.admission);
    s.weights.assign(weights, weights + 2 * (experts + 1));
    s.aliases.resize(s.weights.size());
    std::vector<int> counts(experts, 0);
    for (int i = 0; i < rows * topk; ++i)
        if (indices[i] >= 0 && indices[i] < experts) ++counts[indices[i]];
    ++s.cache->prefillStats[0];
    for (int selectedExpert : selected) {
        const int e = selectedExpert - 1;
        if (e < 0 || e >= experts || !counts[e]) continue;
        ++s.cache->prefillStats[1]; s.cache->prefillStats[2] += counts[e];
        const bool hit = s.resident.weights[2 * e] && s.resident.weights[2 * e + 1];
        if (hit) {
            ++s.cache->prefillStats[3]; s.cache->prefillStats[4] += counts[e];
            s.cache->prefillStats[5] += weights[2 * selectedExpert]->GetBytes() +
                                      weights[2 * selectedExpert + 1]->GetBytes();
        }
        for (int part = 0; part < 2; ++part) {
            const int at = 2 * e + part, slot = at + 2;
            const void *pointer = s.resident.weights[at];
            if (!pointer && s.resident.nativeWeights && at < int(s.admission.weights.size()))
                pointer = s.admission.weights[at];
            if (!pointer) continue;
            const auto &source = *weights[slot];
            auto alias = std::make_unique<fastllm::Data>(source.dataType);
            // This view has the source's exact shape. Borrow its GGUF metadata
            // without Resize using an unset ggmlType or rewriting the source.
            alias->dims = source.dims; alias->strides = source.strides;
            alias->ggmlType = source.ggmlType; alias->ggmlTensor = source.ggmlTensor;
            alias->isBasaltWeight = source.isBasaltWeight;
            alias->isGGUFData = source.isGGUFData; alias->IsRepacked = source.IsRepacked;
            alias->disableGGUFRepack = source.disableGGUFRepack;
            alias->forceGGUFFp32Dequant = source.forceGGUFFp32Dequant;
            alias->blockK = source.blockK; alias->blockM = source.blockM;
            alias->dataDevice = fastllm::CUDA; alias->dataDeviceIds = {s.cache->device};
            if (s.resident.nativeWeights) {
                // Own auxiliary kernel buffers, while borrowing only payload.
                alias->cudaData = const_cast<void *>(pointer); alias->cudaDataBorrowed = true;
                alias->expansionSize = source.Count(0); alias->expansionBytes = source.GetBytes();
            }
            s.weights[slot] = alias.get(); s.aliases[slot] = std::move(alias);
        }
    }
    return true;
}

fastllm::Data **FastllmCudaMoePrefillCache::Weights() {
    return state->source ? state->weights.data() : nullptr;
}

void FastllmCudaMoePrefillCache::Upload(int slot, void *streamPointer) {
    auto &s = *state;
    auto *weight = s.weights[slot];
    auto stream = streamPointer ? static_cast<cudaStream_t>(streamPointer) : cudaStreamPerThread;
    const int at = slot - 2;
    if (weight == s.source[slot]) {
        if (weight->cpuData || !weight->numasData.empty()) {
            if (slot >= 2) s.cache->prefillStats[6] += weight->GetBytes();
            if (weight->isPinned) weight->ToCudaTemporary({}, true, streamPointer);
            else {
                weight->ToCudaTemporary({}, false);
                if (weight->cpuData) {
                    checkCudaErrors("MoE prefill pageable upload", fastllm::cuda::UploadImmutableHostWeight(
                        weight->cudaData, weight->cpuData, weight->GetBytes(), false, stream));
                } else if (weight->dataType == fastllm::EXL3) {
                    FastllmCudaRestoreExl3Weight(*weight, weight->cudaData, stream);
                } else {
                    const size_t bytes = weight->GetBytes() / weight->numasData.size();
                    for (size_t node = 0; node < weight->numasData.size(); ++node)
                        checkCudaErrors("MoE prefill pageable shard", fastllm::cuda::UploadImmutableHostWeight(
                            static_cast<uint8_t *>(weight->cudaData) + node * bytes,
                            weight->numasData[node], bytes, false, stream));
                }
            }
        }
        return;
    }
    if (s.resident.nativeWeights) {
        if (at < int(s.admission.weights.size()) && s.admission.weights[at]) {
            const auto &source = *s.source[slot];
            if (!s.group->rawHostWeights.empty()) {
                checkCudaErrors("MoE prefill opaque upload", fastllm::cuda::UploadImmutableHostWeight(
                    weight->cudaData, source.cpuData, source.GetBytes(), false, stream));
                s.cache->prefillStats[6] += source.GetBytes();
                return;
            }
            if (source.dataType == fastllm::EXL3) {
                FastllmCudaRestoreExl3Weight(source, weight->cudaData, stream);
                s.cache->prefillStats[6] += source.GetBytes();
                return;
            }
            const size_t bytes = source.GetBytes() / source.numasData.size();
            for (size_t node = 0; node < source.numasData.size(); ++node)
                checkCudaErrors("MoE prefill native upload", fastllm::cuda::UploadImmutableHostWeight(
                    static_cast<uint8_t *>(weight->cudaData) + node * bytes,
                    source.numasData[node], bytes, source.isPinned, stream));
            s.cache->prefillStats[6] += source.GetBytes();
        }
        return;
    }
    // Canonical caches are converted on-device into exactly the layout that
    // the existing multi-row kernels consume. Materialized weights are bounded
    // by the copy/compute pipeline, independent of resident-cache capacity.
    weight->Allocate(false);
    const auto &layout = s.group->LayerLayout(s.table);
    const int part = at % 2, rows = weight->dims[0], columns = weight->dims[1];
    const size_t pitch = fastllm::GetDataBytes(weight->dataType, 1, columns);
    const auto *source = static_cast<const uint8_t *>(s.resident.weights[at]);
    auto *output = static_cast<uint8_t *>(weight->cudaData);
    const int blocks = int(std::min<size_t>(256, (size_t(rows) * pitch + 255) / 256));
    if (layout.weightType == fastllm::FP8_E4M3_BLOCK_128 ||
        layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0) {
        fastllm_prefill::RestorePackedRows<<<blocks, 256, 0, stream>>>(source, output, rows, pitch, part == 0, layout.planarMxfp4);
    } else if (layout.weightType == fastllm::FP8_E4M3) {
        const auto *record = static_cast<const uint8_t *>(s.resident.weights[at - part]);
        const auto *scales = reinterpret_cast<const float *>(record + layout.scalesOffset +
            (part ? layout.gateScaleBytes : 0));
        fastllm_prefill::RestoreFp8<<<blocks, 256, 0, stream>>>(source, scales, output,
            rows, columns, part ? layout.downBlockK : layout.gateBlockK,
            part ? layout.downBlockM : layout.gateBlockM, pitch, part == 0);
    } else {
        const auto *record = static_cast<const uint8_t *>(s.resident.weights[at - part]);
        const auto *globals = reinterpret_cast<const float *>(record + layout.scalesOffset) + (part ? 2 : 0);
        fastllm_prefill::RestoreNvfp4<<<blocks, 256, 0, stream>>>(source,
            source + fastllm::GetNVFP4WeightBytes(rows, columns), globals, output, rows, columns,
            pitch, part == 0, weight->dataType == fastllm::NVFP4_BLOCK_16_E4M3_PACKED,
            weight->dataType == fastllm::NVFP4_BLOCK_16_PLANAR);
    }
    checkCudaErrors("MoE prefill resident layout", cudaGetLastError());
}

void FastllmCudaMoePrefillCache::Release(int slot) {
    auto &s = *state;
    auto *weight = s.weights[slot];
    if (weight == s.source[slot]) {
        if (weight->cpuData || !weight->numasData.empty()) weight->FreeCudaTemporary({}, false);
    } else if (!s.resident.nativeWeights) weight->FreeSpace();
}

void FastllmCudaMoePrefillCache::Store(int expert) {
    if (!state->resident.nativeWeights)
        FastllmCudaStoreMoePrefillExpert(state->admission, expert,
            *state->weights[2 * (expert + 1)], *state->weights[2 * (expert + 1) + 1]);
}

void FastllmCudaMoePrefillCache::Finish() {
    auto &s = *state;
    if (!s.source || s.finished) return;
    FastllmCudaPublishMoePrefill(s.admission);
    if (!s.admission.keys.empty()) FastllmCudaSyncCurrentThreadStream();
    s.cache->prefillStats[7] += s.admission.keys.size();
    s.finished = true;
}

#include "fastllm-moe-fp8-prefill.cuh"

// The tiny decode activation and route arrays share one host readback fence.
// Write mapped pinned memory in one kernel instead of submitting three copies.
__global__ void MoeReadbackKernel(const void *input, int inputType, const int32_t *indices,
        const float *scores, float *deviceInput, float *hostInput, int32_t *hostIndices,
        float *hostScores, int width, int routes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const float value = inputType == fastllm::FLOAT32 ? static_cast<const float *>(input)[i]
            : inputType == fastllm::FLOAT16 ? __half2float(static_cast<const half *>(input)[i])
            : __bfloat162float(static_cast<const __nv_bfloat16 *>(input)[i]);
        hostInput[i] = value;
        if (deviceInput) deviceInput[i] = value;
    }
    if (i < routes) {
        hostIndices[i] = indices[i];
        hostScores[i] = scores[i];
    }
}

struct FastllmCudaMoeExpertParallel {
    static constexpr int maxRows = FASTLLM_CUDA_MOE_FP8_EP_MAX_ROWS;
    static constexpr int maxRoutes = maxRows * kMaxTopK;
    struct Rank {
        struct ResidentGraph {
            void *graph = nullptr, *exec = nullptr;
            bool warmed = false, disabled = false;
            ~ResidentGraph() {
                if (exec) FastllmCudaGraphExecDestroy(exec);
                if (graph) FastllmCudaGraphDestroy(graph);
            }
        };
        // Mapped route counts are graph inputs, so changing cache hits does
        // not consume another entry. Layouts and captured pointers stay keyed.
        using ResidentGraphKey = std::array<uint64_t, 26>;
        std::map<ResidentGraphKey, std::unique_ptr<ResidentGraph>> residentGraphs;

        template <class Compute>
        bool RunResidentGraph(const ResidentGraphKey &key, Compute &&compute) {
            auto found = residentGraphs.find(key);
            if (found == residentGraphs.end()) {
                // Bound retained graphs if a caller repeatedly changes shapes.
                if (residentGraphs.size() >= 128) return compute();
                found = residentGraphs.emplace(key, std::make_unique<ResidentGraph>()).first;
            }
            auto &entry = *found->second;
            if (entry.disabled) return compute();
            if (!entry.warmed) {
                entry.warmed = true;
                return compute();
            }
            if (!entry.exec) {
                bool ok = FastllmCudaGraphBeginCapture();
                if (ok) {
                    const bool computed = compute();
                    const bool failed = FastllmCudaGetThreadError() ||
                        FastllmCudaGetGraphError() || FastllmCudaGraphCaptureInvalidated();
                    ok = FastllmCudaGraphEndCapture(&entry.graph) && computed && !failed;
                }
                if (ok) ok = FastllmCudaGraphInstantiate(entry.graph, &entry.exec);
                if (!ok || !entry.exec) {
                    if (entry.exec) FastllmCudaGraphExecDestroy(entry.exec);
                    if (entry.graph) FastllmCudaGraphDestroy(entry.graph);
                    entry.exec = entry.graph = nullptr;
                    entry.disabled = true;
                    FastllmCudaClearThreadError();
                    FastllmCudaClearGraphError();
                    (void)cudaGetLastError();
                    return compute();
                }
            }
            // No collectives are captured here. Each rank can independently
            // fall back after capture failure without changing rendezvous order.
            return FastllmCudaGraphLaunch(entry.exec);
        }

        fastllm::Data ids, selected, scores, owners, lookup, gate, inputFloat, quantizedInput;
        fastllm::Data batchSlots, batchRoutes, batchWorkspace;
        float *host = nullptr, *device = nullptr;
        int32_t *routes = nullptr, *mappedRoutes = nullptr;
        float *mappedHost = nullptr;
        cudaEvent_t done = nullptr, copyStart = nullptr, copyEnd = nullptr, routesReady = nullptr;
        cudaStream_t cpuOutputStream = nullptr;
        cudaEvent_t cpuOutputReady = nullptr;
        int cudaDevice = -1, hidden = 0, rows = 0, topk = 0, table = -1, frequencyTable = -1;
        bool pending = false, ready = false, admitted = false;
        OffloadGroup *group = nullptr;
        DeviceCache *cache = nullptr;
        std::vector<unsigned> heat;
        fastllm::MoeDecodeScheduler::Estimate refill;
        uint64_t calls = 0, gpuRoutes = 0, admissions = 0, residentRoutes = 0;
        std::unique_ptr<DecodeOverlapWorkspace> overlap;
        int overlapAttempted = 0;
        std::vector<int> missedExperts, reuse;
        std::array<int, maxRoutes> stagedSlots;

        float *CpuOutput() { return host + maxRows * hidden; }
        float *GpuOutput() { return device + size_t(maxRoutes) * hidden; }
        int32_t *Indices() { return routes; }
        int32_t *Resident() { return Indices() + maxRoutes; }
        float *Scores() { return reinterpret_cast<float *>(Resident() + maxRoutes); }
        int32_t *Selected() { return reinterpret_cast<int32_t *>(Scores() + maxRoutes); }
        int32_t *Owners() { return Selected() + maxRoutes; }
        int32_t *PrefetchIds() { return Owners() + maxRoutes; }
        int32_t *BatchSlots() { return PrefetchIds() + maxRoutes; }
        int32_t *BatchRoutes() { return BatchSlots() + maxRoutes; }

        ~Rank() {
            int previous = 0;
            cudaGetDevice(&previous);
            if (cudaDevice >= 0) cudaSetDevice(cudaDevice);
            if (pending) {
                cudaEventSynchronize(done);
                if (admitted) cudaEventSynchronize(copyEnd);
            }
            residentGraphs.clear();
            overlap.reset();
            ids.FreeSpace(); selected.FreeSpace(); scores.FreeSpace();
            owners.FreeSpace(); lookup.FreeSpace(); gate.FreeSpace(); inputFloat.FreeSpace(); quantizedInput.FreeSpace();
            batchSlots.FreeSpace(); batchRoutes.FreeSpace(); batchWorkspace.FreeSpace();
            cudaFreeHost(host); cudaFreeHost(routes); cudaFree(device);
            if (done) cudaEventDestroy(done);
            if (routesReady) cudaEventDestroy(routesReady);
            if (copyStart) cudaEventDestroy(copyStart);
            if (copyEnd) cudaEventDestroy(copyEnd);
            if (cpuOutputReady) cudaEventDestroy(cpuOutputReady);
            if (cpuOutputStream) cudaStreamDestroy(cpuOutputStream);
            cudaSetDevice(previous);
        }

        bool Prepare(int width) {
            if (pending) {
                checkCudaErrors("EP completion", cudaEventSynchronize(done));
                if (overlap) overlap->Observe();
                if (admitted) {
                    checkCudaErrors("EP admission completion", cudaEventSynchronize(copyEnd));
                    float ms = 0;
                    checkCudaErrors("EP refill timing", cudaEventElapsedTime(&ms, copyStart, copyEnd));
                    refill.Observe(ms * 1000);
                }
                pending = false;
            }
            // Peers read Selected() until the next routing rendezvous. Keep
            // routing storage stable when activation workspaces change size.
            if (!routes) {
                if (cudaMallocHost(&routes, (8 * maxRoutes + 3) * sizeof(int32_t)) != cudaSuccess) return false;
                if (cudaHostGetDevicePointer(&mappedRoutes, routes, 0) != cudaSuccess) {
                    mappedRoutes = nullptr;
                    (void)cudaGetLastError();
                }
            }
#if !defined(USE_ROCM) && CUDART_VERSION >= 11010
            if (group->layout.weightType == fastllm::FP8_E4M3 && !routesReady)
                checkCudaErrors("EP routing event", cudaEventCreateWithFlags(&routesReady, cudaEventDisableTiming));
#endif
            if (hidden == width && host && device && done && copyStart && copyEnd) return true;
            cudaFreeHost(host); host = mappedHost = nullptr;
            cudaFree(device); device = nullptr;
            hidden = width;
            const bool allocated = cudaMallocHost(&host, (maxRoutes + maxRows) * size_t(hidden) * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&device, 2 * maxRoutes * size_t(hidden) * sizeof(float)) == cudaSuccess &&
                (done || cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess) &&
                (copyStart || cudaEventCreate(&copyStart) == cudaSuccess) &&
                (copyEnd || cudaEventCreate(&copyEnd) == cudaSuccess);
            if (allocated && cudaHostGetDevicePointer(&mappedHost, host, 0) != cudaSuccess) {
                mappedHost = nullptr;
                (void)cudaGetLastError();
            }
            return allocated;
        }
    };

    std::vector<std::unique_ptr<Rank>> ranks;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<unsigned> generation{0};
    int arrived = 0;
    uint64_t steps = 0, cpuRoutes = 0, multiGpuSteps = 0;
    fastllm::MoeDecodeScheduler::Estimate cpuTime;
    std::vector<fastllm::MoeDecodeScheduler::Estimate> cpuExpert;
    std::vector<fastllm::MoeDecodeOverlapScheduler::RankPlan> plans;

    explicit FastllmCudaMoeExpertParallel(int count) : plans(count) {
        for (int r = 0; r < count; ++r) ranks.emplace_back(new Rank());
    }
    template<class Complete>
    void Barrier(Complete complete) {
        std::unique_lock<std::mutex> lock(mutex);
        const unsigned previous = generation.load(std::memory_order_acquire);
        if (++arrived == (int)ranks.size()) {
            // Publish shared decisions before releasing any participant.
            complete();
            arrived = 0;
            generation.fetch_add(1, std::memory_order_release);
            cv.notify_all();
        } else {
            lock.unlock();
            for (int spin = 0; spin < 8192; ++spin) {
                if (generation.load(std::memory_order_acquire) != previous) return;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
            lock.lock();
            fastllm::AssertInFastLLM(cv.wait_for(lock, std::chrono::seconds(60),
                [&] { return generation.load(std::memory_order_acquire) != previous; }),
                "MoE expert-parallel rendezvous timed out.\n");
        }
    }
    void Barrier() { Barrier([] {}); }
};

std::shared_ptr<FastllmCudaMoeExpertParallel> FastllmCudaCreateMoeExpertParallel(int ranks) {
    return ranks > 1 ? std::make_shared<FastllmCudaMoeExpertParallel>(ranks) : nullptr;
}

FastllmCudaMoeExpertParallelStats FastllmCudaGetMoeExpertParallelStats(
        const FastllmCudaMoeExpertParallel &state) {
    FastllmCudaMoeExpertParallelStats result;
    result.steps = state.steps;
    result.cpuRoutes = state.cpuRoutes;
    result.multiGpuSteps = state.multiGpuSteps;
    for (const auto &rank : state.ranks) {
        result.gpuRoutes.push_back(rank->gpuRoutes);
        result.admissions.push_back(rank->admissions);
        result.residentRoutes.push_back(rank->residentRoutes);
    }
    return result;
}

bool FastllmCudaMoeExpertParallelReadback(FastllmCudaMoeExpertParallel &state, int rank,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score) {
    if (rank < 0 || rank >= int(state.ranks.size())) return false;
    auto &work = *state.ranks[rank];
    if (!work.ready || !work.group || work.group->layout.glm5 ||
        work.hidden <= 0 || work.cudaDevice != FastllmCudaGetDevice() ||
        !work.mappedHost || !work.mappedRoutes || !work.inputFloat.cudaData ||
        input.dataDevice != fastllm::CUDA || !input.cudaData || input.dims.empty() ||
        (input.dataType != fastllm::FLOAT32 && input.dataType != fastllm::FLOAT16 &&
         input.dataType != fastllm::BFLOAT16) ||
        input.dims.back() != work.hidden ||
        !PackedCacheRows(index) || !PackedCacheRows(score) || index.dims != score.dims ||
        index.dims[0] < 1 || index.dims[0] > FastllmCudaMoeExpertParallel::maxRows ||
        input.Count(0) != uint64_t(index.dims[0]) * work.hidden ||
        work.inputFloat.expansionBytes < input.Count(0) * sizeof(float) ||
        index.dims[1] <= 0 || index.dims[1] > kMaxTopK ||
        index.dataDevice != fastllm::CUDA || index.dataType != fastllm::INT32 || !index.cudaData ||
        score.dataDevice != fastllm::CUDA || score.dataType != fastllm::FLOAT32 || !score.cudaData)
        return false;
    // A width change replaces the mapped activation allocation. Graphs may
    // retain it only when every layer sharing this workspace has one width.
    if (std::any_of(work.group->layerLayouts.begin(), work.group->layerLayouts.end(),
            [&](const OffloadLayout &layout) { return layout.hidden != work.hidden; })) return false;
    constexpr int maxRoutes = FastllmCudaMoeExpertParallel::maxRoutes;
    const int width = index.dims[0] * work.hidden, routes = index.dims[0] * index.dims[1];
    MoeReadbackKernel<<<(std::max(width, routes) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        input.cudaData, input.dataType, static_cast<const int32_t *>(index.cudaData),
        static_cast<const float *>(score.cudaData), static_cast<float *>(work.inputFloat.cudaData),
        work.mappedHost, work.mappedRoutes, reinterpret_cast<float *>(work.mappedRoutes + 2 * maxRoutes),
        width, routes);
    checkCudaErrors("EP graph readback", cudaGetLastError());
    // A graph may continue with the shared expert after publishing the
    // mapped rows. Signal the host at that boundary, including on replay.
    return !work.routesReady || FastllmCudaEventRecordExternalCurrentThread(work.routesReady);
}

static bool Mxfp4BatchMmaSupported() {
#if defined(CUDA_NO_TENSOR_CORE) || defined(USE_ROCM)
    return false;
#else
    static thread_local std::map<int, bool> supported;
    const int device = FastllmCudaGetDevice();
    auto found = supported.find(device);
    if (found != supported.end()) return found->second;
    if (FastllmCudaGraphIsCapturingFast()) return false;
    cudaDeviceProp properties{};
    cudaFuncAttributes gate{}, down{};
    using namespace fastllm::cuda::dsv41_cache;
    const bool ok = cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
        properties.major >= 8 &&
        cudaFuncGetAttributes(&gate, GateMmaBatch) == cudaSuccess &&
        cudaFuncGetAttributes(&down, DownMmaBatch) == cudaSuccess &&
        gate.ptxVersion >= 80 && down.ptxVersion >= 80 &&
        gate.maxThreadsPerBlock >= 512 && down.maxThreadsPerBlock >= 256;
    if (!ok) (void)cudaGetLastError();
    supported.emplace(device, ok);
    return ok;
#endif
}

const fastllm::kernels::Family mxfp4Family{3,"moe.nvfp4.gate_swiglu_down",__DATE__ " " __TIME__,{
    {"cuda.moe.nvfp4.native",json11::Json::object{{"backend","cuda"},{"description","CUDA grouped fused expert block"},{"layout","interleaved or planar"},{"graph",true}}},
    {"cuda.moe.nvfp4.triton",json11::Json::object{{"backend","triton"},{"description","Triton grouped gate/SwiGLU/down block"},
        {"sm",json11::Json::array{120,121}},{"rows",json11::Json::array{2,8}},{"hidden",5120},{"intermediate",2304},
        {"topk",json11::Json::array{3,6}},{"layout","planar"},{"parameters",json11::Json::object{{"warps",4},{"stages",2}}},{"graph",true}}},
    {"cuda.moe.nvfp4.triton.batch",json11::Json::object{{"backend","triton"},{"description","Triton 16-route grouped expert block"},
        {"sm",json11::Json::array{120,121}},{"rows_min",2},{"max_routes",fastllm::kCudaTritonMxfp4GroupedMaxRoutes},
        {"row_limit","tensor indexing capacity; max_routes applies per launch"},{"hidden",5120},{"intermediate",2304},
        {"topk",json11::Json::array{3,6}},{"layout","planar"},
        {"parameters",json11::Json::object{{"route_tile",16},{"warps",4},{"stages",2}}},{"graph",true}}}
}};
const bool mxfp4Registered=[] {fastllm::kernels::Register(&mxfp4Family);return true;}();
fastllm::kernels::Signature Mxfp4Signature(const OffloadLayout &layout,int rows,int topk,int routes) {
    return {{3,FastllmCudaGetDevice(),FastllmCudaRuntimeArch(),rows,layout.hidden,layout.inter,topk,routes,
        int(layout.planarMxfp4),int(layout.weightType),int(layout.swigluLimit*1000),0}};
}
static bool ComputeBatchExperts(const fastllm::Data &,fastllm::Data &,fastllm::Data &,const OffloadLayout &,
        const FastllmCudaMoeGGUFCacheView &,const float *,int,float *,bool);
struct Mxfp4KernelContext {
    const fastllm::Data &input;fastllm::Data &activation,&output;
    const OffloadLayout &layout;const FastllmCudaMoeGGUFCacheView &view;
    const float *scores;int topk;float *perExpert;
    static bool Run(void *p,int impl) {
        auto &c=*static_cast<Mxfp4KernelContext *>(p);
        if(impl==1)return fastllm::TryCudaTritonMxfp4GroupedCandidate(c.input,c.activation,c.view.records,c.view.routeSlots,
            c.view.routeMap,c.scores,c.perExpert,c.view.workspace,c.view.routeCount,c.layout.hidden,c.layout.inter,
            c.topk,c.layout.recordStride,c.layout.downOffset,c.layout.swigluLimit,c.layout.planarMxfp4,true);
        if(impl==2)return fastllm::TryCudaTritonMxfp4GroupedBatchCandidate(c.input,c.activation,c.view.records,c.view.routeSlots,
            c.view.routeMap,c.scores,c.perExpert,c.view.workspace,c.view.routeCount,c.layout.hidden,c.layout.inter,
            c.topk,c.layout.recordStride,c.layout.downOffset,c.layout.swigluLimit,c.layout.planarMxfp4,true);
        return ComputeBatchExperts(c.input,c.activation,c.output,c.layout,c.view,c.scores,c.topk,c.perExpert,true);
    }
    static std::string Unsupported(void *p,int impl) {
        if(!impl)return "";
        auto &c=*static_cast<Mxfp4KernelContext *>(p);
        if(c.layout.hidden!=5120||c.layout.inter!=2304||!c.layout.planarMxfp4||c.layout.swigluLimit!=10||
           (c.topk!=3&&c.topk!=6)||c.view.routeCount<4||
           c.view.routeCount>(impl==1 ? 48 : fastllm::kCudaTritonMxfp4GroupedMaxRoutes))return "unsupported expert shape/layout";
        return fastllm::kernels::TritonSupport(c.input.dims[0],impl==1 ? 8 : INT_MAX,
            "FASTLLM_CUDA_TRITON_MXFP4_GROUPED");
    }
};

// Shared batch arithmetic adapter; scheduling and transport are independent
// of the model's activation boundary and ordered expert reduction.
static bool ComputeBatchExperts(const fastllm::Data &input, fastllm::Data &activation,
        fastllm::Data &output, const OffloadLayout &layout, const FastllmCudaMoeGGUFCacheView &view,
        const float *scores, int topk, float *perExpert, bool grouped = false) {
    if (layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3)
        return ComputeNVFP4Batch(input, activation, layout, view, topk, perExpert);
    if (layout.weightType == fastllm::EXL3)
        return FastllmCudaExl3Cache(input, view.records, view.routeSlots, view.slotOffsets,
            layout.recordStride, layout.downOffset, layout.inter, layout.gateBlockK, layout.downBlockK,
            scores, topk, layout.swigluLimit, perExpert, 0, view.routeMap, view.routeCount, true);
    if (layout.weightType == fastllm::DATA_GGUF_FORMAT)
        return ComputeGGUFExperts(input, activation, output, layout, view, scores, topk, perExpert);
    if (layout.glm5)
        return ComputeGlm5Experts(input, activation, layout, view.records, view.routeSlots,
            scores, topk, perExpert, view.routeMap, view.routeCount);
    if (layout.weightType == fastllm::FP8_E4M3_BLOCK_128)
        return ComputeScoredFP8Experts(input, activation, layout, view.records, view.routeSlots,
            scores, topk, perExpert, view.routeMap, view.routeCount);
    if (layout.weightType != fastllm::NVFP4_BLOCK_32_E8M0) return false;
    if(grouped && view.routeMap && fastllm::kernels::Enabled()) {
        Mxfp4KernelContext context{input,activation,output,layout,view,scores,topk,perExpert};
        auto signature=Mxfp4Signature(layout,input.dims[0],topk,view.routeCount);
        fastllm::kernels::CudaCase benchmark{&context,Mxfp4KernelContext::Run,Mxfp4KernelContext::Unsupported,
            perExpert,size_t(input.dims[0])*topk*layout.hidden,false};
        const int selected=fastllm::kernels::SelectCuda(mxfp4Family,signature,benchmark);
        if(selected>=0){fastllm::kernels::Bypass bypass;return fastllm::kernels::LaunchCuda(mxfp4Family,benchmark,selected);}
    }
    if (grouped && fastllm::TryCudaTritonMxfp4Grouped(input, activation,
            view.records, view.routeSlots, view.routeMap, scores, perExpert,
            view.workspace, view.routeCount, layout.hidden, layout.inter,
            topk, layout.recordStride, layout.downOffset, layout.swigluLimit, layout.planarMxfp4)) return true;
    using namespace fastllm::cuda::dsv41_cache;
    if (grouped && view.routeMap && layout.hidden % 32 == 0 && layout.inter % 32 == 0 &&
            Mxfp4BatchMmaSupported()) {
        // Planar block32 records can load eight adjacent scale/payload blocks
        // with cp.async. A CTA handles the whole group, including singletons.
        if (layout.planarMxfp4 && !(layout.recordStride % 16) && !(layout.downOffset % 16)) {
            GatePlanarBatch<<<dim3(layout.inter / 32, view.routeCount), 512, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16 *)input.cudaData, view.routeSlots, view.records, scores,
                (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter, layout.recordStride,
                layout.swigluLimit, topk, view.routeMap, view.routeCount, FastllmCudaBFloat16SiluTable());
            DownPlanarBatch<<<dim3(layout.hidden / 16, view.routeCount), 256, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16 *)activation.cudaData, view.routeSlots, view.records, perExpert,
                layout.hidden, layout.inter, layout.recordStride, layout.downOffset, view.routeMap, view.routeCount);
            return cudaGetLastError() == cudaSuccess;
        }
        // Select by actual expert reuse on device. One/two-route groups retain
        // the existing SIMT geometry; larger groups share decoded MMA fragments.
        const int tiles = (view.routeCount + batch_mma::Tokens - 1) / batch_mma::Tokens;
        GateReuse<true><<<dim3(layout.inter / 32, view.routeCount), 512, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, view.routeSlots, view.records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, topk, view.routeMap, view.routeCount, layout.planarMxfp4, FastllmCudaBFloat16SiluTable());
        GateMmaBatch<<<dim3(layout.inter / 32, tiles), 512, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, view.routeSlots, view.records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, topk, view.routeMap, view.routeCount, layout.planarMxfp4, FastllmCudaBFloat16SiluTable());
        DownReuse<true><<<dim3(layout.hidden / 8, view.routeCount), 128, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)activation.cudaData, view.routeSlots, view.records, perExpert,
            layout.hidden, layout.inter, layout.recordStride, layout.downOffset,
            view.routeMap, view.routeCount, layout.planarMxfp4);
        DownMmaBatch<<<dim3(layout.hidden / 16, tiles), 256, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)activation.cudaData, view.routeSlots, view.records, perExpert,
            layout.hidden, layout.inter, layout.recordStride, layout.downOffset,
            view.routeMap, view.routeCount, layout.planarMxfp4);
    } else if (grouped && view.routeMap) {
        GateReuse<<<dim3(layout.inter / 32, view.routeCount), 512, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, view.routeSlots, view.records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, topk, view.routeMap, view.routeCount, layout.planarMxfp4, FastllmCudaBFloat16SiluTable());
        DownReuse<<<dim3(layout.hidden / 8, view.routeCount), 128, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)activation.cudaData, view.routeSlots, view.records, perExpert,
            layout.hidden, layout.inter, layout.recordStride, layout.downOffset,
            view.routeMap, view.routeCount, layout.planarMxfp4);
    } else {
        Gate<true><<<dim3(layout.inter / 32, view.routeCount), 512, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)input.cudaData, view.routeSlots, view.records, scores,
            (__nv_bfloat16 *)activation.cudaData, layout.hidden, layout.inter,
            layout.recordStride, layout.swigluLimit, topk, view.routeMap, layout.planarMxfp4, nullptr, FastllmCudaBFloat16SiluTable());
        Down<<<dim3(layout.hidden / 8, view.routeCount), 128, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)activation.cudaData, view.routeSlots, view.records, perExpert,
            layout.hidden, layout.inter, layout.recordStride, layout.downOffset, view.routeMap, layout.planarMxfp4);
    }
    return cudaGetLastError() == cudaSuccess;
}

static int EndMoeFrequencyStep(DeviceCache &cache);

// Complete immutable native caches do not need a CPU routing round trip.
// Stable expert ordering groups weight reads while routeMap retains each
// original token/top-k slot for activation storage and the ordered reduction.
__global__ void InitCompleteNativeRouteOrder(int32_t *order, int routes) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < routes) order[r] = r;
}

__global__ void BindCompleteNativeRouteSlots(int32_t *experts, const int32_t *keys,
        int base, int count, int routes) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    const int expert = experts[r];
    experts[r] = expert >= 0 && expert < count ? keys[base + expert] : -1;
}

static bool RunCompleteNativeCache(OffloadGroup &group, DeviceCache &cache, int table,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, const std::function<void()> &parallel) {
    using namespace fastllm;
    const auto &layout = group.LayerLayout(table);
    if (!cache.completeNative || !layout.deepSeekV41 || !layout.planarMxfp4 ||
        cache.device != FastllmCudaGetDevice() || !group.expertDevices.empty() ||
        input.multiDeviceData || index.multiDeviceData || score.multiDeviceData || output.multiDeviceData ||
        &output == &input || &output == &index || &output == &score ||
        input.dataDeviceIds != std::vector<int>{cache.device} ||
        index.dataDeviceIds != input.dataDeviceIds || score.dataDeviceIds != input.dataDeviceIds ||
        input.dataDevice != CUDA || input.dataType != BFLOAT16 ||
        input.dims.size() != 2 || input.dims[0] < 1 || input.dims[1] != layout.hidden ||
        index.dims.size() != 2 || index.dims[0] != input.dims[0] || index.dims != score.dims ||
        index.dims[1] < 1 || index.dims[1] > kMaxTopK ||
        index.dataDevice != CUDA || index.dataType != INT32 || score.dataDevice != CUDA ||
        score.dataType != FLOAT32 || !input.cudaData || !index.cudaData || !score.cudaData ||
        !PackedCacheRows(input) || !PackedCacheRows(index) || !PackedCacheRows(score)) return false;
    auto aliases = [&](const Data &source) {
        if (!output.cudaData) return false;
        const uintptr_t out = reinterpret_cast<uintptr_t>(output.cudaData);
        const uintptr_t in = reinterpret_cast<uintptr_t>(source.cudaData);
        return out < in + source.GetBytes() && in < out + output.GetBytes();
    };
    if (aliases(input) || aliases(index) || aliases(score)) return false;
    auto allocate = [&](Data &data, DataType type, const std::vector<int> &shape) {
        data.dataType = type; data.Resize(shape);
        data.ToDevice(CUDA, {cache.device}, false); data.Allocate(false);
    };
    const int topk = index.dims[1], hidden = layout.hidden, rows = input.dims[0];
    const uint64_t routeCount = uint64_t(rows) * topk;
    if (routeCount > uint64_t(INT_MAX) / std::max(layout.hidden, layout.inter)) return false;
    allocate(output, BFLOAT16, input.dims);
    if (parallel) { parallel(); FastllmCudaSetDevice(cache.device); }
    // Group the complete logical batch once. The arithmetic backends tile
    // their own work without discarding expert reuse at adapter boundaries.
    const int routes = int(routeCount);
    Data quantized, gate, partial, slots, routeMap, order, sorting;
    allocate(quantized, BFLOAT16, {rows, hidden}); allocate(gate, BFLOAT16, {routes, layout.inter});
    allocate(partial, FLOAT32, {routes, hidden}); allocate(slots, INT32, {routes});
    allocate(routeMap, INT32, {routes});
    if (routes <= 64) {
        fastllm::cuda::dsv41_cache::SortBindCompleteNativeRoutes<64><<<1, 64, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(index.cudaData), cache.keyToSlot, table * layout.experts,
            layout.experts, routes, static_cast<int32_t *>(slots.cudaData), static_cast<int32_t *>(routeMap.cudaData));
    } else {
        allocate(order, INT32, {routes});
        InitCompleteNativeRouteOrder<<<(routes + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            static_cast<int32_t *>(order.cudaData), routes);
        size_t sortBytes = 0;
        auto sort = [&](void *workspace) {
            return cub::DeviceRadixSort::SortPairs(workspace, sortBytes,
                static_cast<const int32_t *>(index.cudaData), static_cast<int32_t *>(slots.cudaData),
                static_cast<const int32_t *>(order.cudaData), static_cast<int32_t *>(routeMap.cudaData),
                routes, 0, 32, cudaStreamPerThread);
        };
        checkCudaErrors("Complete MoE route sort workspace", sort(nullptr));
        if (sortBytes > INT_MAX) return false;
        allocate(sorting, INT8, {int(sortBytes)});
        checkCudaErrors("Complete MoE route sort", sort(sorting.cudaData));
        BindCompleteNativeRouteSlots<<<(routes + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            static_cast<int32_t *>(slots.cudaData), cache.keyToSlot, table * layout.experts, layout.experts, routes);
    }
    checkCudaErrors("Complete MoE partial reset", cudaMemsetAsync(partial.cudaData, 0,
        size_t(routes) * hidden * sizeof(float), cudaStreamPerThread));
    if (!FastllmCudaDeepSeekV41QuantizeActivation(input, quantized)) return false;
    // CUDA grid.y is bounded even when tensor indexing and storage can hold
    // more routes. Keep the global sort and route indices; split only launches.
    constexpr int maxRoutesPerLaunch = 65535;
    for (int first = 0; first < routes; first += maxRoutesPerLaunch) {
        FastllmCudaMoeGGUFCacheView view{};
        view.records = cache.records;
        view.routeSlots = static_cast<int32_t *>(slots.cudaData) + first;
        view.routeMap = static_cast<int32_t *>(routeMap.cudaData) + first;
        view.routeCount = std::min(maxRoutesPerLaunch, routes - first);
        if (!ComputeBatchExperts(quantized, gate, output, layout, view,
                static_cast<const float *>(score.cudaData), topk, static_cast<float *>(partial.cudaData), true)) return false;
    }
    fastllm::cuda::dsv41_cache::Reduce<true><<<((hidden + 255) / 256) * rows, 256, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(partial.cudaData), static_cast<const float *>(partial.cudaData),
        static_cast<const int32_t *>(index.cudaData), static_cast<const int32_t *>(index.cudaData),
        static_cast<__nv_bfloat16 *>(output.cudaData), hidden, topk);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMoeCacheFullyResident(fastllm::Data **weights, int weightsBatch) {
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group || !group->layout.deepSeekV41 || !group->layout.planarMxfp4 ||
        !group->expertDevices.empty()) return false;
    auto *cache = GetDeviceCache(*group, false);
    return cache && cache->completeNative;
}

bool FastllmCudaMergeMOEExpertParallel(FastllmCudaMoeExpertParallel &state, int rank,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel, int routingRank, bool preparedReadback) {
#ifdef USE_NUMAS
    using namespace fastllm;
    const int count = state.ranks.size();
    AssertInFastLLM(rank >= 0 && rank < count, "Invalid MoE EP rank.\n");
    auto &work = *state.ranks[rank];
    AssertInFastLLM(routingRank >= 0 && routingRank < count, "Invalid MoE routing rank.");
    auto &root = *state.ranks[routingRank];
    constexpr int maxRoutes = FastllmCudaMoeExpertParallel::maxRoutes;
    cudaStreamCaptureStatus capture;
    int device = -1;
    cudaGetDevice(&device);
    work.ready = SupportedCacheInput(input, FastllmCudaMoeExpertParallel::maxRows) &&
        cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
        capture == cudaStreamCaptureStatusNone;
    work.group = work.ready ? FindHybridGroup(weights, weightsBatch, &work.table) : nullptr;
    const bool v41Batch = work.group && work.group->layout.deepSeekV41;
    const bool scoredBatch = work.group && (work.group->layout.glm5 || v41Batch);
    work.ready = work.ready && work.group &&
        (!scoredBatch || (count == 1 && input.dataType == BFLOAT16 &&
            (v41Batch ? work.group->cpuDecodeReady : NativeSharedRecords(*work.group)))) &&
        input.dims[1] == work.group->LayerLayout(work.table).hidden &&
        (work.cudaDevice < 0 || work.cudaDevice == device);
    const bool batchFp8 = work.ready && !scoredBatch && input.dims[0] > 1 && [&] {
        const auto &l = work.group->LayerLayout(work.table);
        return l.weightType == FP8_E4M3 && !(l.standardFp8Graph && l.swigluLimit > 0) &&
               l.gateBlockM == 128 && l.gateBlockK == 128 && l.downBlockM == 128 && l.downBlockK == 128 &&
               l.hidden % 256 == 0 && l.inter % 256 == 0;
    }();
    if (work.ready && !batchFp8 && input.dims[0] > FASTLLM_CUDA_MOE_CACHE_MAX_BATCH)
        work.ready = false;
    if (work.ready) {
        work.cudaDevice = device;
        work.rows = input.dims[0];
        work.ready = work.Prepare(input.dims[1]);
    }
    // CPU experts and the per-expert reduction consume FP32. Convert the
    // small activation batch once per rank, retaining the buffer until its
    // completion event; both CPU and GPU experts then see the same values.
    const Data *expertInput = &input;
    const bool mappedReadback = work.ready && rank == routingRank && !scoredBatch &&
        work.mappedHost && work.mappedRoutes;
    const bool packedRoutes = work.ready && (work.group->layout.weightType == DATA_GGUF_FORMAT || batchFp8);
    const bool stableGraphInput = packedRoutes && GetFastllmEnv().cudaGraph;
    // PP may borrow the other device's activation when peer access is enabled.
    // Stage it directly into the local expert buffer, including the eager path.
    const bool remoteInput = input.dataDeviceIds.size() == 1 && input.dataDeviceIds[0] != device;
    if (work.ready && !scoredBatch && (input.dataType != FLOAT32 || stableGraphInput || remoteInput)) {
        // Verifier row counts alternate. Reserve every small-batch row once
        // so dense graphs may retain this readback destination across lengths.
        work.inputFloat.Resize({FastllmCudaMoeExpertParallel::maxRows, work.hidden});
        work.inputFloat.ToDevice(CUDA, std::vector<int>{device}, false);
        work.inputFloat.Allocate(false);
        work.inputFloat.Resize(input.dims);
        // Dense graphs own distinct inputs for every layer/request. Stage an
        // FP32 input too, so the resident graph cache is bounded by layouts
        // and route counts rather than temporary activation addresses.
        if (!mappedReadback) work.ready = input.dataType == FLOAT32
            ? FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                work.inputFloat.cudaData, input.cudaData, input.GetBytes())
            : input.dataType == FLOAT16
                ? FastllmHalfToFloat(input.cudaData, work.inputFloat.cudaData, input.Count(0))
                : FastllmBF16ToFloat(input.cudaData, work.inputFloat.cudaData, input.Count(0));
        expertInput = &work.inputFloat;
    }
    const bool overlapAdmissions = packedRoutes && !scoredBatch;
    work.cache = work.ready ? GetDeviceCache(*work.group, !overlapAdmissions) : nullptr;
    if (work.cache && overlapAdmissions && (!work.cache->hostKeyToSlot ||
            work.cache->frequencyResidencyDirty || work.cache->epKeySlots.empty()))
        WaitCacheAdmission(*work.cache);
    if (work.cache) {
        if (work.cache->prefillOwnerRank != rank || work.cache->prefillOwnerCount != count) {
            ResetEpResidency(*work.cache);
            WaitCacheAdmission(*work.cache);
            work.cache->frequency.reset();
            work.cache->frequencyActive = false;
            work.cache->frequencyResidencyDirty = true;
        }
        work.cache->prefillOwnerRank = rank;
        work.cache->prefillOwnerCount = count;
    }
    if (rank == routingRank && work.ready) {
        work.ready = PackedCacheRows(index) && PackedCacheRows(score) &&
            index.dims[0] == work.rows && index.dims == score.dims &&
            index.dims[1] > 0 && index.dims[1] <= kMaxTopK &&
            index.dataDevice == DataDevice::CUDA && index.dataType == INT32 && index.cudaData &&
            score.dataDevice == DataDevice::CUDA && score.dataType == FLOAT32 && score.cudaData;
        if (work.ready) {
            work.topk = index.dims[1];
            const int routes = work.rows * work.topk;
            if (mappedReadback) {
                if (!preparedReadback) MoeReadbackKernel<<<(std::max(work.rows * work.hidden, routes) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    input.cudaData, input.dataType,
                    static_cast<const int32_t *>(index.cudaData), static_cast<const float *>(score.cudaData),
                    expertInput == &input ? nullptr : static_cast<float *>(expertInput->cudaData),
                    work.mappedHost, work.mappedRoutes,
                    reinterpret_cast<float *>(work.mappedRoutes + 2 * maxRoutes), work.rows * work.hidden, routes);
                checkCudaErrors("EP mapped readback", cudaGetLastError());
            } else {
                checkCudaErrors("EP routes", cudaMemcpyAsync(work.Indices(), index.cudaData,
                    routes * sizeof(int32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                checkCudaErrors("EP scores", cudaMemcpyAsync(work.Scores(), score.cudaData,
                    routes * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                checkCudaErrors("EP input", cudaMemcpyAsync(work.host, expertInput->cudaData,
                    work.rows * work.hidden * (scoredBatch ? sizeof(uint16_t) : sizeof(float)), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            }
            checkCudaErrors("EP routing", mappedReadback && preparedReadback && work.routesReady
                ? cudaEventSynchronize(work.routesReady) : cudaStreamSynchronize(cudaStreamPerThread));
            for (int r = 0; r < routes; ++r)
                work.ready &= work.Indices()[r] >= -1 && work.Indices()[r] < work.group->layout.experts;
        }
    }
    if (rank != routingRank && work.cache && work.cache->hostKeyToSlot) {
        // An established CPU snapshot is changed only after its admission
        // event completes. It does not need to drain the peer input copy.
        // Prepare() already protects reused staging buffers with work.done.
        // Prefill/ordinary-cache mutations clear the snapshot, retaining the
        // original full-stream fence before its first reconstruction.
        const bool cpuSnapshot = overlapAdmissions && work.cache->frequency &&
            !work.cache->frequencyResidencyDirty && !work.cache->epKeySlots.empty();
        if (!cpuSnapshot)
            checkCudaErrors("EP host residency", cudaStreamSynchronize(cudaStreamPerThread));
    }
    state.Barrier();
    bool ready = root.ready, anyCache = false;
    for (int r = 0; r < count; ++r) {
        const auto &other = *state.ranks[r];
        ready &= other.ready && other.group == root.group && other.table == root.table &&
            other.hidden == root.hidden && other.rows == root.rows;
        anyCache |= other.cache != nullptr;
        for (int j = 0; j < r; ++j) ready &= other.cudaDevice != state.ranks[j]->cudaDevice;
    }
    // A second rendezvous protects the shared validation fields from the next
    // layer when one rank rejects before the others have inspected them.
    if (!ready || !anyCache) {
        // A peer or invalid route tensor can reject after this rank queued
        // its conversion. Finish it before fallback may recycle the input.
        if (expertInput != &input)
            checkCudaErrors("EP rejected input", cudaStreamSynchronize(cudaStreamPerThread));
        state.Barrier();
        return false;
    }
    // Routing is ready. Start independent GPU work while both ranks prepare
    // their CPU/GPU plans; the later rendezvous still precedes all NUMA jobs.
    if (launchParallel) launchParallel();
    checkCudaErrors("EP restore device", cudaSetDevice(device));
    const int topk = root.topk, hidden = root.hidden;
    const int rows = root.rows, routes = rows * topk;
    const bool mappedCpuOutput = rank == routingRank && !scoredBatch && work.mappedHost;
    const auto &layout = root.group->LayerLayout(root.table);
    const bool batchGGUF = layout.weightType == DATA_GGUF_FORMAT;
    const bool batchExperts = batchGGUF || scoredBatch || batchFp8;
    auto *frequency = scoredBatch && work.cache->frequencyActive ? work.cache->frequency.get() : nullptr;
    if (!scoredBatch && work.cache && work.cache->NeedsReplacement(work.group->totalRecords)) {
        // A repeated/earlier table also closes a partial forward (for example,
        // a caller exercising only a subset of registered layers).
        if (work.cache->frequencyActive && work.table <= work.frequencyTable) {
            work.admissions += EndMoeFrequencyStep(*work.cache);
            checkCudaErrors("EP partial forward admission", cudaEventSynchronize(work.cache->admissionDone));
        }
        PrepareFrequencyPolicy(work.group, work.cache);
        frequency = work.cache->frequency.get();
        if (!work.cache->frequencyActive) {
            frequency->BeginStep();
            work.cache->frequencyActive = true;
        }
        work.frequencyTable = work.table;
    }
    const double cpuBudget = state.cpuTime.us;
    auto allocate = [&](Data &tensor, DataType type, std::vector<int> shape) {
        tensor.dataType = type;
        tensor.Resize(shape);
        tensor.ToDevice(DataDevice::CUDA, {device}, false);
        tensor.Allocate(false);
    };
    allocate(work.ids, INT32, {rows, topk});
    if (!batchExperts) allocate(work.selected, INT32, {rows, topk});
    allocate(work.scores, FLOAT32, {rows, topk});
    allocate(work.owners, INT32, {rows, topk});
    allocate(work.lookup, INT32, {2 * maxRoutes});
    if (rank != routingRank) {
        std::copy(root.Scores(), root.Scores() + routes, work.Scores());
        std::copy(root.Indices(), root.Indices() + routes, work.Indices());
    }
    for (int r = 0; r < routes; ++r) {
        const int e = work.Indices()[r];
        work.Selected()[r] = (e >= 0 && e % count == rank) ? e : -1;
    }
    int candidate = -1;
    if (work.cache) {
        // Selected() is changed below as misses are assigned to the CPU.
        // Its upload used to be drained by the residency round trip; retain
        // a stable staging copy now that planning no longer waits for it.
        std::copy_n(work.Selected(), routes, work.PrefetchIds());
        if (frequency) frequency->Observe(work.table * layout.experts, work.PrefetchIds(), routes);
        if (scoredBatch || !batchExperts || !frequency || !work.cache->hostKeyToSlot)
            checkCudaErrors("EP route upload", cudaMemcpyAsync(work.ids.cudaData, work.PrefetchIds(),
                routes * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
        if (work.cache->hostKeyToSlot) {
            const int32_t *residency = work.cache->hostKeyToSlot;
            if (overlapAdmissions && frequency) {
                PrepareEpResidency(*work.group, *work.cache);
                residency = work.cache->epKeySlots.data();
            }
            for (int r = 0; r < routes; ++r) {
                const int expert = work.Selected()[r];
                work.Resident()[r] = expert < 0 ? -1 :
                    residency[work.table * layout.experts + expert];
            }
        } else {
            LookupHybridRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                static_cast<int32_t *>(work.ids.cudaData), work.cache->keyToSlot, work.cache->slotKeys,
                static_cast<int32_t *>(work.lookup.cudaData), work.table * layout.experts, layout.experts, routes, maxRoutes);
            checkCudaErrors("EP residency", cudaMemcpyAsync(work.Resident(),
                static_cast<int32_t *>(work.lookup.cudaData) + maxRoutes,
                routes * sizeof(int32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            checkCudaErrors("EP residency", cudaStreamSynchronize(cudaStreamPerThread));
        }
        if (!frequency && work.heat.size() != work.group->totalRecords)
            work.heat.assign(work.group->totalRecords, 0);
        unsigned bestHeat = 0;
        for (int r = 0; r < routes; ++r) {
            const int expert = work.Selected()[r];
            if (expert < 0) continue;
            if (!frequency) {
                unsigned &heat = work.heat[work.table * layout.experts + expert];
                heat = std::min(heat + 1, 65535u);
                if (work.Resident()[r] < 0 && heat >= 2 && heat > bestHeat) {
                    bestHeat = heat; candidate = r;
                }
            }
            if (work.Resident()[r] < 0) work.Selected()[r] = -1;
        }
        if (!frequency) {
            // Preserve the existing EP admission policy outside global frequency mode.
            int interval = 31;
            while (std::gcd(interval, int(work.group->tableKeys.size())) != 1) ++interval;
            if (work.refill.initialized && cpuBudget > 0 && work.refill.us > cpuBudget &&
                work.calls % interval != 0) candidate = -1;
        }
    } else {
        std::fill_n(work.Selected(), routes, -1);
        std::fill_n(work.Resident(), routes, -1);
    }
    // Verification borrows immutable pinned weights, restoring
    // CPU layouts during upload. Admission is separate from execution.
    // One decision per unique expert gives every row the same CPU/GPU owner.
    DecodeOverlapWorkspace *overlap = nullptr;
    const int capacity = std::min(routes, (layout.experts + count - 1 - rank) / count);
    if (capacity > 0 && work.cache) {
        if (work.overlapAttempted < capacity) {
            work.overlapAttempted = capacity;
            auto next = MakeDecodeOverlap(*work.group, work.group->tableKeys.size() *
                    FastllmCudaMoeExpertParallel::maxRows, capacity);
            if (next) {
                if (work.overlap) next->layers = std::move(work.overlap->layers);
                work.overlap = std::move(next);
            } else (void)cudaGetLastError(); // Retain resident GPU + CPU fallback.
        }
        if (work.overlap && int(work.overlap->expertReady.size()) >= capacity)
            overlap = work.overlap.get();
    }
    const int timingLayer = (rows - 1) * work.group->tableKeys.size() + work.table;
    if (overlap) overlap->ConfigureLayout(*work.group, work.table, rows);
    const int hits = std::count_if(work.Selected(), work.Selected() + routes,
        [](int expert) { return expert >= 0; });
    auto &missedExperts = work.missedExperts;
    auto &reuse = work.reuse;
    auto &stagedSlot = work.stagedSlots;
    missedExperts.clear(); reuse.clear();
    stagedSlot.fill(-1);
    for (int r = 0; r < routes; ++r) {
        if (work.Selected()[r] >= 0) continue;
        const int expert = work.Indices()[r];
        if (expert < 0 || expert % count != rank) continue;
        auto found = std::find(missedExperts.begin(), missedExperts.end(), expert);
        if (found == missedExperts.end()) { missedExperts.push_back(expert); reuse.push_back(1); }
        else ++reuse[found - missedExperts.begin()];
    }
    // Spend PCIe bytes first on experts reused by the most verifier rows.
    for (int i = 0; i < int(reuse.size()); ++i)
        for (int j = i + 1; j < int(reuse.size()); ++j)
            if (reuse[j] > reuse[i]) {
                std::swap(reuse[i], reuse[j]);
                std::swap(missedExperts[i], missedExperts[j]);
            }
    // Each rank publishes its own inputs; rank 0 fills selected after the
    // rendezvous. The fixed-size plan vector is also used for single-rank EP.
    auto &plan = state.plans[rank];
    plan = {overlap ? &overlap->layers[timingLayer] : nullptr,
        hits, int(reuse.size()), reuse.data(), 0};
    // The last arriving rank selects ownership from all completed plans.
    // One rendezvous both collects those plans and publishes the decision.
    state.Barrier([&] {
        if (count == 1) {
            if (overlap)
                plan.selected = overlap->layers[timingLayer].SelectMisses(reuse.size(), hits, reuse.data());
        } else {
            state.cpuExpert.resize(root.group->tableKeys.size() * FastllmCudaMoeExpertParallel::maxRows);
            fastllm::MoeDecodeOverlapScheduler::SelectParallelMisses(state.plans, state.cpuExpert[timingLayer]);
        }
        for (int owner = 0; owner < count; ++owner) {
            auto &other = *state.ranks[owner];
            for (int i = 0; i < state.plans[owner].selected; ++i)
                for (int r = 0; r < routes; ++r)
                    if (other.Indices()[r] == other.missedExperts[i]) other.stagedSlots[r] = i;
        }
    });
    const int staged = plan.selected;
    const int stagedRoutes = std::count_if(stagedSlot.begin(), stagedSlot.begin() + routes,
        [](int slot) { return slot >= 0; });
    int cpuCount = 0, activeRanks = 0;
    if (rank == routingRank) {
        for (const auto &other : state.plans)
            activeRanks += other.hits > 0 || other.selected > 0;
    }
    for (int r = 0; r < routes; ++r) {
        const int expert = work.Indices()[r];
        if (expert < 0) { work.Owners()[r] = -2; continue; }
        const int owner = expert % count;
        auto &assigned = *state.ranks[owner];
        work.Owners()[r] = assigned.Selected()[r] >= 0 || assigned.stagedSlots[r] >= 0 ? owner : -1;
        cpuCount += work.Owners()[r] == -1;
    }
    const int gpuCount = hits + stagedRoutes;
    const bool groupedEnabled = v41Batch && layout.weightType == NVFP4_BLOCK_32_E8M0 &&
        fastllm::CudaTritonMxfp4GroupedEnabled();
    int groupedResident = 0;
    std::array<int, maxRoutes + 1> stagedOffsets;
    stagedOffsets[0] = hits;
    if (batchExperts && gpuCount) {
        // Group resident routes by slot so neighboring CTAs reuse weight
        // cache lines. Staged routes are grouped by their individual DMA.
        int at = 0;
        for (int r = 0; r < routes; ++r)
            if (work.Selected()[r] >= 0) work.BatchRoutes()[at++] = r;
        std::sort(work.BatchRoutes(), work.BatchRoutes() + hits, [&](int a, int b) {
            const int left = work.Resident()[a], right = work.Resident()[b];
            return left != right ? left < right : a < b;
        });
        for (int i = 0; i < hits; ++i) work.BatchSlots()[i] = work.Resident()[work.BatchRoutes()[i]];
        if (groupedEnabled && hits >= 12) {
            // Larger resident batches amortize padded rows across enough
            // experts. Keep small singleton batches on the CUDA GEMV path.
            groupedResident = hits;
        } else if (groupedEnabled) {
            // Keep repeated slots together at the front. Singleton experts
            // retain GEMV instead of wasting a padded Tensor Core tile.
            std::array<int, maxRoutes> slots, maps;
            int target = 0;
            for (bool repeated : {true, false}) {
                for (int first = 0; first < hits;) {
                    int end = first + 1;
                    while (end < hits && work.BatchSlots()[end] == work.BatchSlots()[first]) ++end;
                    if ((end - first > 1) == repeated)
                        for (int i = first; i < end; ++i) {
                            slots[target] = work.BatchSlots()[i]; maps[target++] = work.BatchRoutes()[i];
                        }
                    first = end;
                }
                if (repeated) groupedResident = target;
            }
            std::copy_n(slots.data(), hits, work.BatchSlots());
            std::copy_n(maps.data(), hits, work.BatchRoutes());
        }
        for (int i = 0; i < staged; ++i) {
            for (int r = 0; r < routes; ++r) if (stagedSlot[r] == i) {
                work.BatchSlots()[at] = i;
                work.BatchRoutes()[at++] = r;
            }
            stagedOffsets[i + 1] = at;
        }
        // The final slot holds a dynamic resident count for graph replay.
        allocate(work.batchSlots, INT32, {maxRoutes + 1});
        allocate(work.batchRoutes, INT32, {routes});
        const size_t bytes = v41Batch
            ? FastllmCudaMoeGGUFCacheWorkspaceBytes(hidden, layout.inter)
            : FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, layout.inter, rows, topk);
        if (groupedEnabled && !layout.planarMxfp4) {
            const size_t rawBytes = size_t(routes) * 2 * layout.inter * sizeof(uint16_t);
            allocate(work.batchWorkspace, INT8, {int(std::max(bytes, rawBytes))});
        } else if (batchGGUF && bytes) allocate(work.batchWorkspace, INT8, {int(bytes)});
    }
    const int admissionSlots = work.cache ? work.cache->MinimumSlots(work.table) : 0;
    work.admitted = candidate >= 0 && admissionSlots >= topk && cpuCount + stagedRoutes > 0;
    if (work.admitted && !work.cache->admissionStream) {
        checkCudaErrors("EP admission stream", cudaStreamCreateWithFlags(
            &work.cache->admissionStream, cudaStreamNonBlocking));
    }
    const bool mappedUpload = batchExperts && !scoredBatch &&
        work.cache && work.mappedRoutes;
    const bool dynamicResident = GetFastllmEnv().cudaGraph && mappedUpload && hits;
    work.routes[8 * maxRoutes] = gpuCount;
    work.routes[8 * maxRoutes + 1] = hits;
    if (batchFp8) work.routes[8 * maxRoutes + 2] = std::accumulate(reuse.begin(), reuse.end(), 0);
    auto submitGpu = [&] {
        const double dispatchStart = HybridNowUs();
        allocate(output, scoredBatch ? BFLOAT16 : FLOAT32, {rows, hidden});
        const Data *gpuInput = expertInput;
        if (v41Batch && gpuCount) {
            allocate(work.quantizedInput, BFLOAT16, {rows, hidden});
            AssertInFastLLM(PrepareCacheInput(layout, input, work.quantizedInput),
                "Scored batch input quantization failed.");
            gpuInput = &work.quantizedInput;
        }
        if (!batchExperts)
            checkCudaErrors("EP resident slots", cudaMemcpyAsync(work.selected.cudaData, work.Resident(),
                routes * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
        FastllmCudaMoeGGUFCacheView batchView{};
        if (batchExperts && gpuCount) {
            // An EP rank without a usable cache contributes CPU routes only.
            batchView = {work.cache->records, static_cast<int32_t *>(work.batchSlots.cudaData),
                layout.recordStride, layout.downOffset,
                layout.gateGgmlType, layout.downGgmlType, hidden, layout.inter,
                work.batchWorkspace.cudaData, size_t(work.batchWorkspace.GetBytes()), work.cache->slotOffsets};
            SetStandardGGUFLayout(*work.group, work.table, batchView);
            batchView.routeMap = static_cast<int32_t *>(work.batchRoutes.cudaData);
            // At most two graph bounds per shape, instead of one per hit
            // count. The smaller bound avoids launching mostly empty grids.
            batchView.routeCount = dynamicResident ?
                (hits <= (routes + 1) / 2 ? (routes + 1) / 2 : routes) : hits;
            if (dynamicResident)
                batchView.activeRouteCount = static_cast<int32_t *>(work.batchSlots.cudaData) + maxRoutes;
        }
        // Allocate before starting DMA: a growing scratch buffer may call
        // cudaMalloc, which must not turn the first batch into a serial copy.
        if (gpuCount) allocate(work.gate, scoredBatch ? BFLOAT16 : FLOAT32, {batchExperts ? routes : topk, layout.inter});
        auto upload = [&] {
            if (mappedUpload) {
                UploadExpertParallelRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                    work.mappedRoutes, maxRoutes,
                    static_cast<float *>(work.scores.cudaData),
                    static_cast<int32_t *>(work.owners.cudaData),
                    static_cast<int32_t *>(work.batchSlots.cudaData),
                    static_cast<int32_t *>(work.batchRoutes.cudaData),
                    work.cache->lastUsed, work.cache->step, work.cache->hitCount,
                    rows, topk, gpuCount, hits,
                    dynamicResident ? static_cast<int32_t *>(work.batchSlots.cudaData) + maxRoutes : nullptr,
                    batchFp8 ? work.cache->totalMissCount : nullptr);
                checkCudaErrors("EP mapped route upload", cudaGetLastError());
                return;
            }
            checkCudaErrors("EP score upload", cudaMemcpyAsync(work.scores.cudaData, work.Scores(),
                routes * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
            checkCudaErrors("EP owner upload", cudaMemcpyAsync(work.owners.cudaData, work.Owners(),
                routes * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
            if (batchExperts && gpuCount) {
                checkCudaErrors("Verify slot upload", cudaMemcpyAsync(work.batchSlots.cudaData, work.BatchSlots(),
                    gpuCount * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
                checkCudaErrors("Verify row upload", cudaMemcpyAsync(work.batchRoutes.cudaData, work.BatchRoutes(),
                    gpuCount * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
            }
        };
        if (staged) overlap->PrepareCopy(0);
        if (scoredBatch) {
            upload();
            TouchResidentRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                batchView.routeSlots, batchView.routeMap, work.cache->lastUsed, work.cache->step,
                work.cache->hitCount, hits, rows, topk, work.cache->totalMissCount, routes - hits);
        } else if (batchFp8 && !mappedUpload && work.cache) {
            upload();
            TouchResidentRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                batchView.routeSlots, batchView.routeMap, work.cache->lastUsed, work.cache->step,
                work.cache->hitCount, hits, rows, topk, work.cache->totalMissCount, work.routes[8 * maxRoutes + 2]);
        } else if (!batchExperts && work.cache)
            TouchSparseResidentRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                static_cast<int32_t *>(work.ids.cudaData), static_cast<int32_t *>(work.selected.cudaData),
                work.cache->lastUsed, work.cache->step, work.cache->hitCount, work.cache->totalMissCount, rows, topk);
        if (hits) {
            if (overlap) checkCudaErrors("Verify resident start", cudaEventRecord(overlap->residentStart, cudaStreamPerThread));
            auto computeResident = [&]() {
                if (!scoredBatch && (!batchFp8 || mappedUpload)) upload();
                if (batchFp8)
                    return FastllmCudaMoeFP8CacheRoutes(*gpuInput, work.gate,
                        FP8CacheView(layout, work.cache->fp8Pointers, work.cache->PointerStride()),
                        batchView.routeSlots, batchView.routeMap, batchView.routeCount,
                        batchView.activeRouteCount, topk, work.GpuOutput());
                if (batchExperts) {
                    if (!scoredBatch && !mappedUpload) TouchResidentRoutes<<<1, 256, 0, cudaStreamPerThread>>>(
                        batchView.routeSlots, batchView.routeMap, work.cache->lastUsed,
                        work.cache->step, work.cache->hitCount, hits, rows, topk);
                    auto compute = [&](const FastllmCudaMoeGGUFCacheView &view, bool grouped) {
                        return ComputeBatchExperts(*gpuInput, work.gate, output, layout, view,
                            static_cast<float *>(work.scores.cudaData), topk, work.GpuOutput(), grouped);
                    };
                    if (groupedResident >= 4) {
                        auto repeated = batchView; repeated.routeCount = groupedResident;
                        if (!compute(repeated, true)) return false;
                        if (groupedResident < hits) {
                            auto singletons = batchView;
                            singletons.routeSlots += groupedResident;
                            singletons.routeMap += groupedResident;
                            singletons.routeCount = hits - groupedResident;
                            if (!compute(singletons, false)) return false;
                        }
                    } else if (!compute(batchView, false)) return false;
                } else {
                    // Snapshot residency for the entire verifier before any admission.
                    // Repeated experts consequently keep one owner across all rows and
                    // CPU rows can share weight reads in the grouped NUMA path.
                    DeviceCache residentView;
                    residentView.records = work.cache->records;
                    residentView.slots = work.cache->slots;
                    residentView.metadataSlots = work.cache->metadataSlots;
                    residentView.fp8Pointers = work.cache->fp8Pointers;
                    for (int row = 0; row < rows; ++row) {
                        if (std::none_of(work.Selected() + row * topk,
                                work.Selected() + (row + 1) * topk, [](int expert) { return expert >= 0; })) continue;
                        Data inputRow, outputRow;
                        inputRow.FakeFrom(*expertInput, size_t(row) * hidden * sizeof(float));
                        inputRow.Resize({1, hidden}); inputRow.dataDeviceIds = expertInput->dataDeviceIds;
                        outputRow.FakeFrom(output, size_t(row) * hidden * sizeof(float));
                        outputRow.Resize({1, hidden}); outputRow.dataDeviceIds = output.dataDeviceIds;
                        // Residency was resolved once for the whole batch. Reading
                        // that snapshot avoids a demand-fill/cache-copy launch per
                        // row and does not invalidate the global frequency policy.
                        residentView.routeSlots = static_cast<int32_t *>(work.selected.cudaData) + row * topk;
                        AssertInFastLLM(FindExpertCacheBackend(layout.weightType)->compute(inputRow, work.gate, outputRow,
                            layout, residentView, static_cast<float *>(work.scores.cudaData) + row * topk, topk,
                            work.GpuOutput() + size_t(row) * topk * hidden), "EP expert compute failed.\n");
                    }
                }
                return true;
            };
            bool computed;
            if (GetFastllmEnv().cudaGraph && (batchGGUF || (batchFp8 && mappedUpload)) &&
                !scoredBatch && (!staged || dynamicResident)) {
                auto ptr = [](const void *p) { return uint64_t(reinterpret_cast<uintptr_t>(p)); };
                const FastllmCudaMoeExpertParallel::Rank::ResidentGraphKey key{
                    uint64_t(rows), uint64_t(hidden), uint64_t(layout.inter), uint64_t(topk),
                    uint64_t(batchView.routeCount) | (uint64_t(dynamicResident) << 32),
                    uint64_t(layout.gateGgmlType), uint64_t(layout.downGgmlType),
                    uint64_t(layout.recordStride), uint64_t(layout.downOffset),
                    ptr(expertInput->cudaData), ptr(work.gate.cudaData),
                    ptr(work.scores.cudaData), ptr(work.owners.cudaData),
                    ptr(work.batchSlots.cudaData), ptr(work.batchRoutes.cudaData),
                    ptr(work.batchWorkspace.cudaData), uint64_t(work.batchWorkspace.GetBytes()),
                    ptr(work.cache->records), ptr(work.cache->slotOffsets),
                    ptr(work.cache->lastUsed), ptr(work.cache->step), ptr(work.cache->hitCount),
                    ptr(work.GpuOutput()), ptr(work.routes),
                    ptr(work.cache->fp8Pointers), ptr(work.cache->totalMissCount)};
                computed = work.RunResidentGraph(key, computeResident);
            } else computed = computeResident();
            AssertInFastLLM(computed, "Verify resident batch failed.\n");
        } else if (!scoredBatch && (!batchFp8 || mappedUpload || !work.cache)) upload();
        if (hits && overlap)
            checkCudaErrors("Verify resident done", cudaEventRecord(overlap->residentDone, cudaStreamPerThread));
        if (staged && batchExperts) {
            FastllmCudaMoeGGUFCacheView temporary{
                overlap->records, nullptr, layout.recordStride, layout.downOffset,
                layout.gateGgmlType, layout.downGgmlType, layout.hidden, layout.inter,
                batchView.workspace, batchView.workspaceBytes};
            // All calls retain the same input-row layout and Q8 prefix, even
            // when each expert serves a different number of verifier rows.
            temporary.q8InputPrepared = hits > 0;
            overlap->SetLayout(temporary);
            for (int i = 0; i < staged; ++i) {
                overlap->CopyExpert(*work.group, work.table, missedExperts[i], i, staged);
                checkCudaErrors("Verify wait expert", cudaStreamWaitEvent(cudaStreamPerThread, overlap->expertReady[i], 0));
                checkCudaErrors("Verify staged start", cudaEventRecord(overlap->stagedStart[i], cudaStreamPerThread));
                temporary.routeSlots = batchView.routeSlots + stagedOffsets[i];
                temporary.routeMap = batchView.routeMap + stagedOffsets[i];
                temporary.routeCount = stagedOffsets[i + 1] - stagedOffsets[i];
                const bool computed = batchFp8 ? FastllmCudaMoeFP8CacheRoutes(*gpuInput, work.gate,
                    FP8CacheView(layout, overlap->fp8Pointers, overlap->expertReady.size()),
                    temporary.routeSlots, temporary.routeMap, temporary.routeCount, nullptr, topk, work.GpuOutput())
                    : ComputeBatchExperts(*gpuInput, work.gate, output,
                    layout, temporary, static_cast<float *>(work.scores.cudaData), topk, work.GpuOutput(),
                    groupedEnabled && temporary.routeCount >= 4);
                AssertInFastLLM(computed, "Verify staged expert batch failed.\n");
                temporary.q8InputPrepared = true;
                checkCudaErrors("Verify staged done", cudaEventRecord(overlap->stagedDone[i], cudaStreamPerThread));
            }
            overlap->layers[timingLayer].dispatch.Observe(HybridNowUs() - dispatchStart);
        }
        if (staged && !batchExperts) {
            DeviceCache temporary;
            temporary.records = overlap->records;
            temporary.slots = overlap->expertReady.size();
            temporary.fp8Pointers = overlap->fp8Pointers;
            work.gate.Resize({1, layout.inter});
            for (int i = 0; i < staged; ++i) {
                overlap->CopyExpert(*work.group, work.table, missedExperts[i], i, staged);
                checkCudaErrors("Verify wait expert", cudaStreamWaitEvent(cudaStreamPerThread, overlap->expertReady[i], 0));
                checkCudaErrors("Verify staged start", cudaEventRecord(overlap->stagedStart[i], cudaStreamPerThread));
                temporary.routeSlots = overlap->slots + i;
                for (int r = 0; r < routes; ++r) if (stagedSlot[r] == i) {
                    const int row = r / topk;
                    Data inputRow, outputRow;
                    inputRow.FakeFrom(*expertInput, size_t(row) * hidden * sizeof(float));
                    inputRow.Resize({1, hidden}); inputRow.dataDeviceIds = expertInput->dataDeviceIds;
                    outputRow.FakeFrom(output, size_t(row) * hidden * sizeof(float));
                    outputRow.Resize({1, hidden}); outputRow.dataDeviceIds = output.dataDeviceIds;
                    AssertInFastLLM(FindExpertCacheBackend(layout.weightType)->compute(inputRow, work.gate, outputRow,
                        layout, temporary, static_cast<float *>(work.scores.cudaData) + r, 1,
                        work.GpuOutput() + size_t(r) * hidden), "Verify staged expert failed.");
                }
                checkCudaErrors("Verify staged done", cudaEventRecord(overlap->stagedDone[i], cudaStreamPerThread));
            }
            overlap->layers[timingLayer].dispatch.Observe(HybridNowUs() - dispatchStart);
        }
    };
    // Grouped GGUF/GLM submits GPU work from its grouped CPU queue. Native fallbacks
    // process verifier rows separately: time their CPU work after submission
    // so GPU dispatch cannot inflate the CPU estimate and cause over-offload.
    // Asynchronous DMA/GPU computation still overlaps those CPU rows.
    const bool overlapCpu = batchExperts && rank == routingRank && cpuCount > 0;
    double cpuStart = 0;
    double cpuElapsedUs = 0;
    if (overlapCpu) {
        submitGpu();
        cpuStart = HybridNowUs();
        std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
        if (scoredBatch)
            NumasMoeVerifyExpertsWithOverlap(reinterpret_cast<const uint16_t *>(root.host), root.CpuOutput(),
                rows, weights, weightsBatch, root.Indices(), root.Owners(), root.Scores(), topk, layer,
                layout.swigluLimit, true, v41Batch ? 32 : 128, {}, &cpuElapsedUs, work.group->cpuDecodeReady);
        else NumasMoeDecodeExpertsBatchWithOverlap(root.host, root.CpuOutput(), rows, weights, weightsBatch,
            root.Indices(), root.Owners(), root.Scores(), topk, layer, {}, &cpuElapsedUs);
    } else {
        submitGpu();
    }
    if (rank == routingRank) {
        const double start = HybridNowUs();
        if (cpuCount) {
            if (!overlapCpu) {
                std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
                NumasMoeDecodeExpertsBatch(root.host, root.CpuOutput(), rows, weights, weightsBatch,
                    root.Indices(), root.Owners(), root.Scores(), topk, layer);
            }
            const double cpuUs = cpuElapsedUs > 0 ? cpuElapsedUs :
                HybridNowUs() - (overlapCpu ? cpuStart : start);
            state.cpuTime.Observe(cpuUs);
            if (count > 1) state.cpuExpert[timingLayer].Observe(cpuUs / cpuCount);
            else if (overlap) overlap->layers[timingLayer].cpuExpert.Observe(cpuUs / cpuCount);
            // The reduction reads only CPU-owned routes. Mapping avoids uploading
            // every Top-K row when most experts are already resident on a GPU.
            // Prepare() waits for done before these host rows can be overwritten.
            if (!mappedCpuOutput) {
                auto stream = cudaStreamPerThread;
                const bool overlapOutput = v41Batch && count == 1 && gpuCount > 0;
                if (overlapOutput) {
                    if (!work.cpuOutputStream)
                        checkCudaErrors("CPU output stream", cudaStreamCreateWithFlags(
                            &work.cpuOutputStream, cudaStreamNonBlocking));
                    if (!work.cpuOutputReady)
                        checkCudaErrors("CPU output event", cudaEventCreateWithFlags(
                            &work.cpuOutputReady, cudaEventDisableTiming));
                    stream = work.cpuOutputStream;
                }
                // CPU computation has returned and Prepare() joined the prior
                // iteration before reusing either buffer. Upload beside the
                // already-submitted GPU experts, then join before reduction.
                checkCudaErrors("EP CPU output", cudaMemcpyAsync(work.device, root.CpuOutput(),
                    size_t(routes) * hidden * sizeof(float), cudaMemcpyHostToDevice, stream));
                if (overlapOutput) {
                    checkCudaErrors("CPU output ready", cudaEventRecord(work.cpuOutputReady, stream));
                    checkCudaErrors("CPU output join", cudaStreamWaitEvent(cudaStreamPerThread, work.cpuOutputReady, 0));
                }
            }
        }
        ++state.steps;
        state.cpuRoutes += cpuCount;
        state.multiGpuSteps += activeRanks > 1;
    }
    if (scoredBatch) fastllm::cuda::dsv41_cache::Reduce<<<dim3((hidden + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        work.device, work.GpuOutput(), static_cast<int32_t *>(work.owners.cudaData),
        static_cast<int32_t *>(work.ids.cudaData), static_cast<__nv_bfloat16 *>(output.cudaData), hidden, topk);
    else ReduceExpertParallel<<<dim3((hidden + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
        mappedCpuOutput ? work.mappedHost + FastllmCudaMoeExpertParallel::maxRows * hidden : work.device,
        work.GpuOutput(),
        static_cast<int32_t *>(work.owners.cudaData), static_cast<float *>(work.scores.cudaData),
        static_cast<float *>(output.cudaData), hidden, topk, rank, routingRank);
    checkCudaErrors("EP reduction", cudaGetLastError());
    checkCudaErrors("EP done", cudaEventRecord(work.done, cudaStreamPerThread));
    if (!scoredBatch && frequency && work.table + 1 == int(work.group->tableKeys.size()))
        work.admissions += EndMoeFrequencyStep(*work.cache);
    if (work.admitted) {
        // The decision is unchanged; execute it after this layer has finished
        // reading its slots, beside the following layer's attention/dense work.
        const auto stream = work.cache->admissionStream;
        checkCudaErrors("EP admission dependency", cudaStreamWaitEvent(stream, work.done, 0));
        checkCudaErrors("EP refill start", cudaEventRecord(work.copyStart, stream));
        BuildHybridPrefetchRoutes<<<1, 32, 0, stream>>>(
            static_cast<int32_t *>(work.ids.cudaData) + (candidate / topk) * topk,
            work.cache->keyToSlot, work.cache->slotKeys,
            static_cast<int32_t *>(work.lookup.cudaData), work.table * layout.experts,
            layout.experts, topk, candidate % topk);
        // Reuse the staged VRAM record for admission. NUMA records are restored
        // only when admitted, so persistent cache slots retain canonical bytes.
        const int stagedIndex = stagedSlot[candidate];
        const uint8_t *record = stagedIndex >= 0
            ? overlap->records + size_t(stagedIndex) * layout.recordStride : nullptr;
        AssertInFastLLM(EnsureCachedExperts(work.group, work.cache, work.table,
            static_cast<int32_t *>(work.lookup.cudaData), topk, stream,
            record, work.Indices()[candidate], record && overlap->numaGateType >= 0), "EP cache admission failed.\n");
        checkCudaErrors("EP refill end", cudaEventRecord(work.copyEnd, stream));
        checkCudaErrors("EP publish admission", cudaEventRecord(work.cache->admissionDone, stream));
        ++work.admissions;
    }
    work.pending = true;
    work.gpuRoutes += gpuCount;
    work.residentRoutes += hits;
    if (count == 1 && routePhase != FastllmMoeRoutePhase::Unspecified) {
        auto &stats = work.cache->phaseStats[int(routePhase)];
        const uint64_t delta[8] = {1, uint64_t(routes), uint64_t(hits), uint64_t(routes-hits),
            uint64_t(gpuCount), uint64_t(cpuCount), uint64_t(hits), uint64_t(work.admitted)};
        for (int i = 0; i < 8; ++i) stats[i] += delta[i];
    }
    if (overlap) {
        overlap->previousLayer = timingLayer;
        overlap->previousHits = hits;
        overlap->previousMisses = staged;
        overlap->previousStagedRoutes = stagedRoutes;
        ++overlap->layers[timingLayer].calls;
    }
    ++work.calls;
    // Each rank has its own copy of the authoritative routes. GPU decisions
    // are overwritten only after the next call's first rendezvous, so peers
    // may enqueue their TP collective while rank 0 finishes the CPU subset.
    return true;
#else
    return false;
#endif
}

#ifdef USE_NUMAS
#include "fastllm-moe-glm5-tp.cuh"
#endif

bool FastllmCudaPrepareMoeTensorParallel(fastllm::Data **weights, int weightsBatch,
                                       const std::vector<int> &devices) {
#ifdef USE_NUMAS
    if (devices != std::vector<int>({0,1}) || FastllmCudaGetDeviceCount() != 2) return false;
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group || !group->layout.glm5 || group->layout.weightType != fastllm::DATA_GGUF_FORMAT ||
        group->ggufSources.empty() || !group->cpuDecodeReady) return false;
    std::lock_guard<std::mutex> lock(group->mutex);
    if (group->tensorParallelRequested) return true;
    if (!group->deviceCaches.empty() || !group->expertDevices.empty()) return false;
    size_t maximum = 0;
    for (const auto &layout : group->layerLayouts) {
        if (layout.hidden != 4096 || layout.inter != 2048 ||
            layout.gateBytes % 64 || layout.downBytes % 32) return false;
        maximum = std::max(maximum, layout.gateBytes/2 + layout.downBytes/2);
    }
    for (int d : devices) {
        cudaDeviceProp prop;
        int peer = 0;
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.major != 7 || prop.minor != 5 ||
            cudaDeviceCanAccessPeer(&peer, d, 1-d) != cudaSuccess || !peer ||
            DeviceCacheBudgetBytes(d) < kMaxTopK * maximum) return false;
    }
    group->tensorParallelRequested = true;
    std::fprintf(stderr, "[GLM TP] NUMA expert cache uses paired tensor shards on both GPUs.\n");
    return true;
#else
    return false;
#endif
}

bool FastllmCudaPrepareMoeExpertCache(fastllm::Data **weights, int weightsBatch,
                                    const std::vector<int> &devices) {
    if (devices.size() < 2) return false;
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group || !group->layout.glm5 || group->layout.weightType != fastllm::DATA_GGUF_FORMAT ||
        group->ggufSources.empty() || !group->cpuDecodeReady) return false;
    std::lock_guard<std::mutex> lock(group->mutex);
    if (group->tensorParallelRequested) return true;
    if (!group->expertDevices.empty()) return group->expertDevices == devices;
    if (std::set<int>(devices.begin(), devices.end()).size() != devices.size()) return false;
    bool anyBudget = false;
    for (int device : devices) {
        if (device < 0 || device >= FastllmCudaGetDeviceCount()) return false;
        anyBudget |= DeviceCacheBudgetBytes(device) != 0;
        const auto it = group->deviceCaches.find(device);
        // Never reinterpret existing canonical records as native NUMA bytes.
        if (it != group->deviceCaches.end() && it->second && it->second->attempted) return false;
    }
    if (!anyBudget) return false;
    for (const auto &source : group->ggufSources)
        if (!FastllmCudaMoeGlm5GGUFCacheNumaSupported(source.weights[0].type,
                source.weights[1].type, source.weights[0].columns, source.weights[1].columns)) return false;
    group->expertDevices = devices;
    std::fprintf(stderr, "[Fastllm] GLM GGUF expert cache: %zu devices, whole experts, owner = expert_id %% devices; native NUMA storage.\n", devices.size());
    return true;
}

void *FastllmCudaBeginMoeDecode(fastllm::Data **weights, int weightsBatch, int topk) {
    return FastllmCudaBeginMoeDecode(weights, weightsBatch, topk, nullptr);
}

static void *BeginMoeDecodeGroup(fastllm::Data **weights, int weightsBatch, int topk,
                                const std::vector<int> *devices) {
    if (topk < 1 || topk > kMaxTopK) return nullptr;
    auto *group = FindHybridGroup(weights, weightsBatch);
    if (!group) return nullptr;
#ifdef USE_NUMAS
    if (group->tensorParallelRequested) return BeginGlm5Tp(*group);
#endif
    if (devices) FastllmCudaPrepareMoeExpertCache(weights, weightsBatch, *devices);
    auto *cache = GetDeviceCache(*group, false);
    if (!cache) return nullptr;
    if (cache->elastic && cache->elastic->generation) return nullptr;
    fastllm::AssertInFastLLM(cache->prefillWorkspace.expired(), "MoE decode started before prefill workspace was returned");
    const bool cooperativeFrequency = group->layout.deepSeekV41 &&
        group->layout.weightType == fastllm::DATA_GGUF_FORMAT && devices && devices->size() > 1;
    if (!group->expertDevices.empty() || cooperativeFrequency) {
        const int previous = cache->device;
        for (int device : cooperativeFrequency ? *devices : group->expertDevices) {
            checkCudaErrors("MoE EP begin device", cudaSetDevice(device));
            if (auto *local = GetDeviceCache(*group)) {
                PrepareFrequencyPolicy(group, local);
                local->frequencyStepUs = 0;
                local->frequency->BeginStep();
                local->frequencyActive = true;
            }
        }
        checkCudaErrors("MoE EP begin restore", cudaSetDevice(previous));
        return cache;
    }
    // Generic EP advances each rank's policy after its complete forward.
    if (!group->layout.glm5 && cache->prefillOwnerCount > 1) return nullptr;
    // Native single-GPU readers acquire completed admissions individually.
    // Generic/eager users still join at their first GetDeviceCache lookup.
    if (!CanOverlapNativeAdmissions(*group, *cache)) WaitCacheAdmission(*cache);
    // GLM GGUF verification also needs an active scope when all experts fit.
    // Both native V4.1 layouts support cached and temporary GPU experts.
    // Auto-configured caches must not require a separate environment opt-in.
    const bool v41FrequencyScope = group->layout.deepSeekV41 &&
        (group->layout.weightType == fastllm::EXL3 ||
         group->layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 ||
         group->layout.weightType == fastllm::FP8_E4M3_BLOCK_128 ||
         (group->layout.weightType == fastllm::DATA_GGUF_FORMAT &&
          !group->ggufSources.empty()));
    if (v41FrequencyScope && Dsv41GpuCacheRequested()) {
        // GPU demand refill owns residency for the whole step. A host
        // frequency plan made before replay would use stale slot ownership
        // and could admit a second copy of a key after the GPU moved it.
        WaitCacheAdmission(*cache);
        cache->frequencyGroup = group;
        cache->frequencyActive = false;
        return cache;
    }
    // Native mailbox replay needs a live step even when warmup filled the
    // cache before the first mailbox was created.
    const bool replace = cache->NeedsReplacement(group->totalRecords);
    const bool standardStep = !group->layout.deepSeekV41 && !group->layout.glm5 &&
        (replace || group->qwen38FlashNext || group->layout.standardFp8Graph);
    const bool glmStep = group->layout.glm5 && (group->layout.weightType == fastllm::DATA_GGUF_FORMAT ||
        (replace && NativeSharedRecords(*group)));
    if (v41FrequencyScope || standardStep || glmStep) {
        PrepareFrequencyPolicy(group, cache);
        cache->frequency->BeginStep();
        cache->frequencyActive = true;
        return cache;
    }
    // Model-specific arithmetic and full-resident caches retain their scheduler.
    if (group->layout.glm5) return nullptr;
    if (!cache->decode) {
        cache->decode = std::make_unique<DecodePolicyState>(
            group->totalRecords, cache->slots, group->tableKeys.size(), topk, cache->layerSlots);
    }
    cache->decode->startUs = HybridNowUs();
    return cache;
}

void *FastllmCudaBeginMoeDecode(fastllm::Data **weights, int weightsBatch, int topk,
                              const std::vector<int> *devices) {
    auto *cache = static_cast<DeviceCache *>(BeginMoeDecodeGroup(weights, weightsBatch, topk, devices));
    if (!cache) return nullptr;
    cache->decodePeers.clear();
    const auto *owner = cache->recordGroup;
    if (!owner || !owner->family) return cache;
    std::vector<OffloadGroup *> peers;
    {
        std::lock_guard<std::mutex> guard(RegistryMutex());
        for (const auto *key : *owner->family) {
            const auto it = TableRegistry().find(key);
            if (it != TableRegistry().end() && it->second.group != owner &&
                it->second.group->family == owner->family) peers.push_back(it->second.group);
        }
    }
    for (auto *group : peers) {
        auto *peer = static_cast<DeviceCache *>(BeginMoeDecodeGroup(group->scopeWeights.data(),
            int(group->scopeWeights.size()), topk, devices));
        if (peer) cache->decodePeers.push_back(peer);
    }
    return cache;
}

static int EndMoeFrequencyStep(DeviceCache &cache) {
    cache.frequencyActive = false;
    if (cache.frequencyResidencyDirty) return 0;
    auto &group = *cache.frequencyGroup;
    auto *budget = cache.frequencyStepUs > 0 ? cache.frequencyRuntime.get() : nullptr;
    if (budget) {
        if (cache.frequencyUploadBytes) {
            // This step's route publication waited for the previous admission.
            float ms = 0;
            checkCudaErrors("MoE admission cost",cudaEventElapsedTime(&ms,
                cache.frequencyUploadBegin,cache.frequencyUploadEnd));
            if(ms>0) cache.frequencyUploadRate.Observe(ms*1000/cache.frequencyUploadBytes);
            cache.frequencyUploadBytes=0;
        }
        budget->uploadUsPerByte = cache.frequencyUploadRate.initialized ?
            cache.frequencyUploadRate.us : 1.0/32768; // Bootstrap; replaced by measured DMA + restore.
        size_t largest=0;
        for(const auto &layout:group.layerLayouts) largest=std::max(largest,layout.recordStride);
        // Each device can spend 5% of measured MoE completion time. Carry
        // unused time across steps, bounded to four full records, so a large
        // expert is neither starved nor admitted in an unbounded burst.
        cache.frequencyCreditUs=std::min(cache.frequencyCreditUs+.05*cache.frequencyStepUs,
            4*largest*budget->uploadUsPerByte);
        budget->maxBytes=uint64_t(cache.frequencyCreditUs/budget->uploadUsPerByte);
    }
    return UploadCacheAdmissions(group, cache, cache.frequency->EndStep(budget), budget);
}

static int UploadCacheAdmissions(OffloadGroup &group, DeviceCache &cache,
        const std::vector<fastllm::MoeFrequencyPolicy::Admission> &admissions,
        const fastllm::MoeFrequencyPolicy::RuntimeBudget *budget) {
    if (admissions.empty()) return 0;
    int previousDevice = -1;
    checkCudaErrors("MoE admission device", cudaGetDevice(&previousDevice));
    checkCudaErrors("MoE admission device", cudaSetDevice(cache.device));
    if (!cache.admissionDone)
        checkCudaErrors("MoE admission fence", cudaEventCreateWithFlags(&cache.admissionDone, cudaEventDisableTiming));
    // Payload readers are ordered below; metadata and upload scratch also
    // need the preceding admission batch to finish before host-side reuse.
    if (!cache.epPending.empty()) FinishEpAdmissions(cache, true);
    else checkCudaErrors("MoE previous admission", cudaEventSynchronize(cache.admissionDone));
    if (!cache.epKeySlots.empty()) {
        // Remove every eviction before the upload can overwrite its slot.
        // Other resident slots remain safe to read during the transfer.
        for (const auto &a : admissions) {
            const int old = cache.epSlotKeys[a.slot];
            if (old >= 0) cache.epKeySlots[old] = -1;
            cache.epSlotKeys[a.slot] = -1;
        }
        cache.epPending = admissions;
    }
    if (!cache.admissionStream)
        checkCudaErrors("MoE admission stream", cudaStreamCreateWithFlags(
            &cache.admissionStream, cudaStreamNonBlocking));
    if (!cache.frequencyReadersDone)
        checkCudaErrors("MoE admission readers", cudaEventCreateWithFlags(
            &cache.frequencyReadersDone, cudaEventDisableTiming));
    const int count = admissions.size();
    if (cache.frequencyChangeCapacity < size_t(count)) {
        cudaFreeHost(cache.frequencyHostChanges);
        cache.frequencyHostChanges = nullptr;
        checkCudaErrors("MoE admission metadata", cudaHostAlloc(&cache.frequencyHostChanges,
            (2 * count + 1) * sizeof(int32_t), cudaHostAllocDefault));
        cache.frequencyChangeCapacity = count;
        cache.frequencyChanges.dataType = fastllm::INT32;
        cache.frequencyChanges.Resize({2 * count + 1});
        cache.frequencyChanges.ToDevice(fastllm::CUDA, {cache.device}, false);
        cache.frequencyChanges.Allocate(false);
    }
    const bool requestedDma = group.qwen38FlashNext && group.ggufSources.empty();
    const bool stagedShared = group.sharedLayout.shards &&
        (!group.mappedWeights || (group.layout.deepSeekV41 && group.layout.weightType == fastllm::NVFP4_BLOCK_32_E8M0 &&
          !group.sharedLayout.auxiliaryBytes) ||
         (!group.layout.deepSeekV41 && !group.layout.glm5 && requestedDma));
    // DMA and canonical restoration depend on the registered byte layout,
    // not on the model's activation arithmetic. Mixed Standard GGUF layers
    // use their own offsets and record strides just like V4.1 layers.
    const bool stagedGGUF = !group.ggufSources.empty() && !NativeStandardGGUFRecords(group) &&
        (!group.mappedWeights || group.layout.deepSeekV41 || (!group.layout.glm5 && requestedDma));
    if (stagedShared || stagedGGUF) {
        size_t bytes = group.layout.recordStride;
        for (const auto &layout : group.layerLayouts) bytes = std::max(bytes, layout.recordStride);
        if (stagedShared) bytes = std::max(bytes,
            size_t(group.sharedLayout.sourceBytes[0]) + group.sharedLayout.sourceBytes[1] +
            group.sharedLayout.auxiliaryBytes);
        auto &scratch = cache.frequencyUpload;
        if (scratch.expansionBytes < bytes) {
            scratch.dataType = fastllm::INT8;
            scratch.Resize({int(bytes)});
            scratch.ToDevice(fastllm::CUDA, {cache.device}, false);
            scratch.Allocate(false);
        }
    }
    if (budget) {
        if(!cache.frequencyUploadBegin) checkCudaErrors("MoE upload timing",cudaEventCreate(&cache.frequencyUploadBegin));
        if(!cache.frequencyUploadEnd) checkCudaErrors("MoE upload timing",cudaEventCreate(&cache.frequencyUploadEnd));
    }
    const bool concurrent = CanOverlapNativeAdmissions(group, cache);
    auto *changes = static_cast<int32_t *>(cache.frequencyChanges.cudaData);
    for (int i = 0; i < count; ++i) {
        cache.frequencyHostChanges[i] = admissions[i].key;
        cache.frequencyHostChanges[count + i] = admissions[i].slot;
    }
    const auto stream = cache.admissionStream;
    if (concurrent) {
        checkCudaErrors("MoE eviction metadata", cudaMemcpyAsync(changes, cache.frequencyHostChanges,
            2 * count * sizeof(int32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
        InvalidateCacheAdmissions<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            cache.keyToSlot, cache.slotKeys, cache.mappedKeyToSlot, changes, count);
        checkCudaErrors("MoE eviction", cudaGetLastError());
    }
    checkCudaErrors("MoE admission readers", cudaEventRecord(cache.frequencyReadersDone, cudaStreamPerThread));
    checkCudaErrors("MoE admission readers", cudaStreamWaitEvent(stream, cache.frequencyReadersDone, 0));
    if(budget) checkCudaErrors("MoE upload begin",cudaEventRecord(cache.frequencyUploadBegin,stream));
#ifndef USE_ROCM
    if (group.exchange) {
        const auto &l = group.layout;
        cache.frequencyHostChanges[2 * count] = count;
        checkCudaErrors("MoE exchange admission metadata", cudaMemcpyAsync(changes, cache.frequencyHostChanges,
            (2 * count + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CopyMappedNVFP4Experts<true, true><<<kMappedBlocks, kMappedThreads, 0, stream>>>(
            cache.pageableSource->compact.deviceTable, cache.records,
            changes, changes + count, changes + 2 * count,
            cache.slotOffsets, l.recordStride, l.downOffset, l.scalesOffset,
            unsigned(l.gateBytes / 16), unsigned(l.downBytes / 16), group.exchange->view, 0,
            cache.pageableSource->compact.blockScales, unsigned((l.gateScaleBytes + l.downScaleBytes) / sizeof(float)));
        checkCudaErrors("MoE exchange swap", cudaGetLastError());
        cache.uploadedExpertBytes += size_t(count) * (l.gateBytes + l.downBytes);
        if (budget) cache.frequencyUploadBytes += size_t(count) * l.recordStride;
    } else
#endif
    for (int i = 0; i < count; ++i) {
        const auto a = admissions[i];
        const int table = a.key / group.layout.experts, expert = a.key % group.layout.experts;
        const auto &layout = group.LayerLayout(table);
        auto *destination = cache.records + (cache.hostSlotOffsets.empty() ?
            size_t(a.slot) * layout.recordStride : cache.hostSlotOffsets[a.slot]);
        if (!group.rawHostWeights.empty() || !group.compactHostWeights.empty()) {
            CopyRawHostExpert(group,table,expert,destination,stream);
        } else if (NativeGlmGGUFRecords(group) || NativeStandardGGUFRecords(group)) {
            CopyNativeGGUFExpert(group, table, expert, destination, stream);
        } else if (NativeSharedRecords(group)) {
            CopyNativeSharedExpert(group, table, expert, destination, stream);
        } else if (group.sharedLayout.shards) {
            const auto &shared = group.sharedLayout;
            const size_t key = size_t(table) * layout.experts + expert;
            const bool copied = stagedShared ? fastllm::cuda::UploadSharedExpertRecord(shared,
                group.numaPointers.data() + key * 2 * shared.shards,
                static_cast<uint8_t *>(cache.frequencyUpload.cudaData),
                cache.frequencyUpload.expansionBytes, destination, stream,
                shared.auxiliaryBytes ? group.hostRecords + key * shared.auxiliaryBytes : nullptr,
                &group.hostStorage, group.mappedWeights) :
                fastllm::cuda::CopySharedExpertRecord(shared,
                cache.numaPointers + key * 2 * shared.shards, nullptr, nullptr,
                shared.auxiliaryBytes ? group.deviceHostRecords + key * shared.auxiliaryBytes : nullptr,
                destination, stream);
            fastllm::AssertInFastLLM(copied, "MoE shared global admission failed.");
        } else if (group.ggufSources.empty()) {
            checkCudaErrors("MoE global admission", group.hostStorage.CopyToDeviceAsync(destination,
                group.hostRecords + group.layerHostOffsets[table] + size_t(expert) * layout.recordStride,
                layout.recordStride, stream));
        } else {
            const auto &source = group.ggufSources[table];
            const uint8_t *uploaded = nullptr;
            if (stagedGGUF) {
                // Transfer packed NUMA shards with DMA, then restore entirely
                // in VRAM. Reading them through mapped PCIe memory ties up SMs
                // and is much slower when several hot experts are admitted.
                auto &scratch = cache.frequencyUpload;
                CopyNativeGGUFExpert(group, table, expert,
                    static_cast<uint8_t *>(scratch.cudaData), stream);
                uploaded = static_cast<const uint8_t *>(scratch.cudaData);
            }
            checkCudaErrors("MoE global admission", fastllm_gguf_restore::CopyRecords(source,
                cache.numaPointers ? cache.numaPointers + size_t(table) * layout.experts * 2 * source.shards : nullptr,
                destination, stream, nullptr, nullptr, nullptr, nullptr, expert,
                nullptr, -1, uploaded, false, cache.admissionCopyBlocks));
        }
        cache.uploadedExpertBytes += layout.gateBytes + layout.downBytes;
        if(budget) cache.frequencyUploadBytes += layout.recordStride;
    }
    if (!concurrent && !group.exchange) checkCudaErrors("MoE admission metadata", cudaMemcpyAsync(changes, cache.frequencyHostChanges,
        2 * count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    PublishCacheAdmissions<<<(count + 255) / 256, 256, 0, stream>>>(
        cache.keyToSlot, cache.slotKeys, cache.mappedKeyToSlot, cache.lastUsed, cache.step, changes, count, concurrent);
    checkCudaErrors("MoE global admission publish", cudaGetLastError());
    if(budget) {
        checkCudaErrors("MoE upload end",cudaEventRecord(cache.frequencyUploadEnd,stream));
        cache.frequencyCreditUs=std::max(0.0,cache.frequencyCreditUs-
            cache.frequencyUploadBytes*budget->uploadUsPerByte);
    }
    // GetDeviceCache also installs this dependency in captured cache users.
    checkCudaErrors("MoE global admission fence", cudaEventRecord(cache.admissionDone, stream));
    checkCudaErrors("MoE admission restore device", cudaSetDevice(previousDevice));
    return count;
}

static void EndDeviceMoeDecode(DeviceCache &cache) {
    int previous = 0;
    checkCudaErrors("MoE finish current device", cudaGetDevice(&previous));
    struct Restore { int device; ~Restore() { cudaSetDevice(device); } } restore{previous};
    checkCudaErrors("MoE finish owner device", cudaSetDevice(cache.device));
    FinishNativeMoeMailbox(cache, true);
    if (cache.frequencyGroup && cache.frequencyGroup->layout.deepSeekV41 &&
        cache.frequencyGroup->expertDevices.empty() && Dsv41GpuCacheRequested()) return;
    if (cache.frequency && cache.frequencyActive) {
        EndMoeFrequencyStep(cache);
        return;
    }
    if (!cache.decode) return;
    auto &decode = *cache.decode;
    auto &policy = decode.policy;
    const auto before = policy.GetMode();
    const auto *scheduler = cache.hybrid ? &cache.hybrid->scheduler : nullptr;
    policy.ObserveStep(HybridNowUs() - decode.startUs,
        scheduler ? scheduler->refill.us : 0,
        scheduler ? scheduler->compute[decode.topk].us : 0, decode.layers, decode.topk);
    const auto after = policy.GetMode();
    // Report completed decisions; warmup estimates are intentionally discarded.
    if (before != after && (after == fastllm::MoeDecodePolicy::Mode::Hybrid ||
                            after == fastllm::MoeDecodePolicy::Mode::Gpu)) {
        std::fprintf(stderr, "[Fastllm] MoE decode policy -> %s: hybrid %.3f ms, GPU %.3f ms, "
            "estimated full-route miss rate %.3f%%.\n", policy.UseGpu() ? "GPU cache" : "hybrid",
            policy.HybridUs() / 1000, policy.GpuUs() / 1000, policy.MissRate() * 100);
    }
}

#ifdef USE_NUMAS
namespace { void WaitCooperativeCpu(OffloadGroup &group); }
#endif

void FastllmCudaEndMoeDecodeOnDevice(void *state) {
    if (!state) return;
    auto &cache = *static_cast<DeviceCache *>(state);
    for (auto *peer : cache.decodePeers) EndDeviceMoeDecode(*peer);
    cache.decodePeers.clear();
    EndDeviceMoeDecode(cache);
}

static void EndMoeDecodeGroup(void *state) {
    if (!state) return;
    auto &cache = *static_cast<DeviceCache *>(state);
#ifdef USE_NUMAS
    if (cache.tensorParallelOwner) { EndGlm5Tp(*cache.tensorParallelOwner); return; }
#endif
    auto *group = cache.frequencyGroup;
#ifdef USE_NUMAS
    if (group) WaitCooperativeCpu(*group);
#endif
    if (group && !group->expertDevices.empty()) {
        for (int device : group->expertDevices) {
            const auto it = group->deviceCaches.find(device);
            if (it != group->deviceCaches.end() && it->second && it->second->frequencyActive)
                EndDeviceMoeDecode(*it->second);
        }
    } else if (group && group->layout.deepSeekV41 &&
               group->layout.weightType == fastllm::DATA_GGUF_FORMAT) {
        // PP observes each layer on its owner, but its decode scope spans all
        // participating caches. Publish every owner's hot misses after the
        // forward, independently of temporary CPU/GPU miss placement.
        const bool pure = Dsv41GpuCacheRequested();
        for (auto &entry : group->deviceCaches)
            if (entry.second && (entry.second->frequencyActive || pure)) EndDeviceMoeDecode(*entry.second);
    } else EndDeviceMoeDecode(cache);
}

void FastllmCudaEndMoeDecode(void *state) {
    if (!state) return;
    auto &cache = *static_cast<DeviceCache *>(state);
    for (auto *peer : cache.decodePeers) EndMoeDecodeGroup(peer);
    cache.decodePeers.clear();
    EndMoeDecodeGroup(state);
}

namespace {
int V41CacheOption(const char *name, int fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v)
        return fallback;
    char *end = nullptr;
    long n = std::strtol(v, &end, 10);
    return end != v && !*end && n >= 0 && n <= 1000000 ? int(n) : fallback;
}
} // namespace

#ifdef USE_NUMAS
namespace { void WaitMailboxMoe(OffloadGroup &group); }
#include "fastllm-moe-cooperative.cuh"
#include "fastllm-moe-mailbox.cuh"
#endif
// A graph cannot benchmark kernels. Prepare each new expert signature on private
// buffers before capture, using resident model records and deterministic, reused
// routes. This does not touch request KV, sampler state or expert-cache ownership.
static void WarmupMxfp4KernelPlan(const OffloadLayout &layout,DeviceCache &cache,int rows,int topk) {
    using namespace fastllm;
    if(!kernels::Enabled()||rows<2||layout.weightType!=NVFP4_BLOCK_32_E8M0||cache.slots<=0)return;
    const int routes=rows*topk;
    if(!kernels::NeedsPreparation(Mxfp4Signature(layout,rows,topk,routes)))return;
    std::vector<int> keys(cache.slots);
    kernels::CudaCheck(cudaMemcpyAsync(keys.data(),cache.slotKeys,keys.size()*sizeof(int),cudaMemcpyDeviceToHost,cudaStreamPerThread));
    kernels::CudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<int> available;
    for(int i=0;i<cache.slots&&available.size()<size_t(routes);++i)if(keys[i]>=0)available.push_back(i);
    if(available.empty())return;
    Data input(BFLOAT16,{rows,layout.hidden}),activation(BFLOAT16,{routes,layout.inter}),partial(FLOAT32,{routes,layout.hidden});
    Data slots(INT32,{routes}),mapping(INT32,{routes}),scores(FLOAT32,{routes});
    for(auto *d:{&input,&activation,&partial,&slots,&mapping,&scores}){d->dataDevice=CUDA;d->dataDeviceIds={cache.device};d->Allocate(false);}
    std::vector<uint16_t> x(input.Count(0));std::vector<float> weights(routes,1.0f/topk);
    std::vector<int> slot(routes),route(routes);
    for(size_t i=0;i<x.size();++i){float f=float(int((i*73)%257)-128)/64;uint32_t bits;memcpy(&bits,&f,4);x[i]=uint16_t(bits>>16);}
    // Mix repeated experts and distinct experts; sorted slots match the grouped contract.
    for(int i=0;i<routes;++i)route[i]=i;
    const int unique=std::min<int>(available.size(),std::max(topk,(routes+1)/2));
    std::stable_sort(route.begin(),route.end(),[&](int a,int b){return a%unique<b%unique;});
    for(int i=0;i<routes;++i)slot[i]=available[route[i]%unique];
    auto upload=[&](void *dst,const void *src,size_t bytes){kernels::CudaCheck(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,cudaStreamPerThread));};
    upload(input.cudaData,x.data(),x.size()*2);upload(slots.cudaData,slot.data(),routes*4);
    upload(mapping.cudaData,route.data(),routes*4);upload(scores.cudaData,weights.data(),routes*4);
    FastllmCudaMoeGGUFCacheView view{};view.records=cache.records;view.routeSlots=(int32_t*)slots.cudaData;
    view.routeMap=(int32_t*)mapping.cudaData;view.routeCount=routes;
    Data dummy;
    if(!ComputeBatchExperts(input,activation,dummy,layout,view,(float*)scores.cudaData,topk,(float*)partial.cudaData,true))
        throw std::runtime_error("kernel warmup expert plan rejected");
    kernels::CudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
}

#include "fastllm-moe-native-mailbox.cuh"

void FastllmCudaWarmupElasticMoe(std::vector<std::vector<fastllm::Data *>> &layers,
                               int count, int topk, int maxRows) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!fastllm::kernels::Enabled() || topk < 1 || topk > kMaxTopK || maxRows < 1 ||
        FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive()) return;
    auto *group = FirstHostGroup(layers, count);
    if (!group || group->layout.weightType != fastllm::DATA_GGUF_FORMAT) return;
    std::lock_guard<std::mutex> guard(group->mutex);
    const auto found = group->deviceCaches.find(FastllmCudaGetDevice());
    if (found == group->deviceCaches.end() || !found->second) return;
    auto &cache = *found->second;
    if (!cache.elastic || cache.elastic->generation || !cache.elastic->complete) return;
    // The fallback can be first exercised many tokens into a live request.
    // Prepare each distinct GGUF signature once while all records are valid.
    for (int rows = 1; rows <= std::min(maxRows, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH); ++rows) {
        NativeMoeMailbox::Layer scratch;
        for (int table = 0; table < int(group->tableKeys.size()); ++table) {
            const auto &layout = group->LayerLayout(table);
            if (!scratch.compute && !scratch.Init(layout, topk, cache.device, rows)) return;
            if (layout.hidden != scratch.hidden || layout.inter != scratch.compute->gate.dims.back()) continue;
            scratch.table = table;
            NativeMoeMailbox::WarmupGGUF(*group, cache, scratch, layout, false);
        }
    }
#endif
}

void FastllmCudaWaitMoeDecodeCpu(void *state) {
#ifdef USE_NUMAS
    if (!state) return;
    for (auto *peer : static_cast<DeviceCache *>(state)->decodePeers) FastllmCudaWaitMoeDecodeCpu(peer);
    auto *group = static_cast<DeviceCache *>(state)->frequencyGroup;
    if (group) WaitCooperativeCpu(*group);
    FinishNativeMoeMailbox(*static_cast<DeviceCache *>(state), false);
#endif
}

// Keep refill and execution on the device for verifier/draft batches too.
// Sort the bounded route list by cache slot, retaining original row/top-k
// indices for score-before-quantization and the ordered BF16 reduction.
__global__ void SortPureBatchRoutes(const int32_t *routes, int32_t *slots,
        int32_t *mapping, int count) {
    const int r = threadIdx.x;
    if (r >= count) return;
    const int slot = routes[r];
    int rank = 0;
    for (int j = 0; j < count; ++j)
        rank += routes[j] < slot || (routes[j] == slot && j < r);
    slots[rank] = slot;
    mapping[rank] = r;
}

static bool PureV41BatchSupported(const OffloadLayout &layout,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        const fastllm::Data &output) {
    using namespace fastllm;
    if (!layout.deepSeekV41 || !PackedCacheRows(input) || input.dims[0] < 1 ||
        input.dataDevice != CUDA || !input.cudaData || input.dataType != BFLOAT16 ||
        input.dims[1] != layout.hidden || !PackedCacheRows(index) || !PackedCacheRows(score) ||
        index.dims[0] != input.dims[0] || index.dims != score.dims ||
        index.dims[1] < 1 || index.dims[1] > kMaxTopK ||
        index.dataDevice != CUDA || index.dataType != INT32 || !index.cudaData ||
        score.dataDevice != CUDA || score.dataType != FLOAT32 || !score.cudaData ||
        &output == &input || &output == &index || &output == &score) return false;
    if (layout.weightType != DATA_GGUF_FORMAT && layout.weightType != NVFP4_BLOCK_32_E8M0 &&
        layout.weightType != FP8_E4M3_BLOCK_128 && layout.weightType != EXL3) return false;
    if (layout.weightType == EXL3 && index.dims[1] > 8) return false;
    auto aliases = [&](const Data &source) {
        if (!output.cudaData) return false;
        const auto out = reinterpret_cast<uintptr_t>(output.cudaData);
        const auto in = reinterpret_cast<uintptr_t>(source.cudaData);
        return out < in + source.GetBytes() && in < out + output.GetBytes();
    };
    if (aliases(input) || aliases(index) || aliases(score)) return false;
    return true;
}

static int PureV41BatchCapacity(const OffloadGroup &group, const DeviceCache &cache, int table, int topk) {
    // EnsureExpertCache pins every queried slot until this chunk finishes.
    // Replay must still fit the layer's partition after KV takes back its pages.
    int capacity = std::min(kPureBatchRows, cache.MinimumSlots(table) / topk);
    if (group.sharedLayout.shards > 0 && group.sharedLayout.recordBytes)
        capacity = std::min(capacity, int(UINT32_MAX / group.sharedLayout.recordBytes / topk));
    if (cache.pageableSource && !cache.pageableSource->directPointers)
        capacity = std::min(capacity, cache.pageableSource->capacity / topk);
    return capacity;
}

static void AllocatePureV41Batch(PureBatchWorkspace &work, const OffloadLayout &layout,
        int device, int capacity, int topk) {
    using namespace fastllm;
    const int hidden = layout.hidden;
    auto allocate = [&](Data &data, DataType type, const std::vector<int> &shape) {
        data.dataType = type; data.Resize(shape);
        data.ToDevice(CUDA, {device}, false); data.Allocate(false);
    };
    const int capacityRoutes = capacity * topk;
    if (layout.weightType != EXL3) allocate(work.quantized, BFLOAT16, {capacity, hidden});
    allocate(work.gate, BFLOAT16, {capacityRoutes, layout.inter});
    allocate(work.partial, FLOAT32, {capacityRoutes, hidden});
    allocate(work.slots, INT32, {capacityRoutes});
    allocate(work.routeMap, INT32, {capacityRoutes});
    if (layout.weightType == NVFP4_BLOCK_32_E8M0 && !layout.planarMxfp4)
        allocate(work.scratch, INT8, {capacityRoutes * 2 * layout.inter * int(sizeof(uint16_t))});
}

static void LaunchPureV41Batch(OffloadGroup &group, DeviceCache &cache, int table,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, PureBatchWorkspace &work, int capacity, bool warmup = false) {
    using namespace fastllm;
    const auto &layout = group.LayerLayout(table);
    const int rows = input.dims[0], topk = index.dims[1], hidden = layout.hidden;
    for (int first = 0; first < rows; first += capacity) {
        const int count = std::min(capacity, rows - first), routes = count * topk;
        Data x, y;
        x.FakeFrom(input, size_t(first) * hidden * sizeof(uint16_t)); x.Resize({count, hidden});
        y.FakeFrom(output, size_t(first) * hidden * sizeof(uint16_t)); y.Resize({count, hidden});
        const auto *indices = static_cast<const int32_t *>(index.cudaData) + first * topk;
        const auto *scores = static_cast<const float *>(score.cudaData) + first * topk;
        // EXL3 keeps its established BF16 input contract; native V4.1
        // and GGUF experts use the block-32 activation quantization boundary.
        const Data *prepared = &x;
        if (layout.weightType != EXL3) {
            work.quantized.Resize({count, hidden});
            AssertInFastLLM(PrepareCacheInput(layout, x, work.quantized),
                "Pure V4.1 batch input quantization failed.");
            prepared = &work.quantized;
        }
        if (warmup) {
            checkCudaErrors("Pure graph warmup slots", cudaMemsetAsync(work.slots.cudaData, 255, routes * sizeof(int32_t), cudaStreamPerThread));
            // Missing slots disable weight reads, but route IDs still address
            // scores and partial outputs in the GGUF adapters.
            InitCompleteNativeRouteOrder<<<(routes + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                static_cast<int32_t *>(work.routeMap.cudaData), routes);
            checkCudaErrors("Pure graph warmup mapping", cudaGetLastError());
        } else {
            AssertInFastLLM(EnsureCachedExperts<kPureBatchRoutes>(&group, &cache, table, indices, routes),
                "Pure V4.1 batch cache refill failed.");
            SortPureBatchRoutes<<<1, kPureBatchRoutes, 0, cudaStreamPerThread>>>(cache.routeSlots,
                static_cast<int32_t *>(work.slots.cudaData), static_cast<int32_t *>(work.routeMap.cudaData), routes);
            checkCudaErrors("Pure V4.1 batch route grouping", cudaGetLastError());
        }
        checkCudaErrors("Pure V4.1 batch partial reset", cudaMemsetAsync(work.partial.cudaData, 0,
            size_t(routes) * hidden * sizeof(float), cudaStreamPerThread));
        FastllmCudaMoeGGUFCacheView view{cache.records, static_cast<int32_t *>(work.slots.cudaData),
            layout.recordStride, layout.downOffset, layout.gateGgmlType, layout.downGgmlType,
            hidden, layout.inter, cache.ggufWorkspace, cache.ggufWorkspaceBytes, cache.slotOffsets};
        SetStandardGGUFLayout(group, table, view);
        view.preserveMissing = true; // partials were explicitly zeroed above
        view.routeMap = static_cast<int32_t *>(work.routeMap.cudaData);
        view.routeCount = routes;
        if (layout.weightType == NVFP4_BLOCK_32_E8M0 && !layout.planarMxfp4) {
            view.workspace = work.scratch.cudaData; view.workspaceBytes = work.scratch.GetBytes();
        }
        AssertInFastLLM(ComputeBatchExperts(*prepared, work.gate, y, layout, view,
            scores, topk, static_cast<float *>(work.partial.cudaData), true),
            "Pure V4.1 batch experts failed.");
        if (!warmup) fastllm::cuda::dsv41_cache::Reduce<<<dim3((hidden + 255) / 256, count), 256, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(work.partial.cudaData), static_cast<const float *>(work.partial.cudaData),
            indices, indices, static_cast<__nv_bfloat16 *>(y.cudaData), hidden, topk);
        checkCudaErrors("Pure V4.1 batch reduction", cudaGetLastError());
    }
}

static bool RunPureV41Batch(OffloadGroup &group, DeviceCache &cache, int table,
        const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, const std::function<void()> &parallel) {
    const auto &layout = group.LayerLayout(table);
    if (!PureV41BatchSupported(layout, input, index, score, output)) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    const int rows = input.dims[0], topk = index.dims[1];
    const int capacity = PureV41BatchCapacity(group, cache, table, topk);
    if (capacity < 1) return false;
    FinishNativeMoeMailbox(cache, true);
    if (!cache.pureBatch) cache.pureBatch = std::make_unique<PureBatchWorkspace>();
    auto &work = *cache.pureBatch;
    if (work.done) checkCudaErrors("Pure V4.1 batch dependency",
        cudaStreamWaitEvent(cudaStreamPerThread, work.done, 0));
    else checkCudaErrors("Pure V4.1 batch fence", cudaEventCreateWithFlags(&work.done, cudaEventDisableTiming));
    output.dataType = fastllm::BFLOAT16; output.Resize(input.dims);
    output.ToDevice(fastllm::CUDA, {cache.device}, false); output.Allocate(false);
    AllocatePureV41Batch(work, layout, cache.device, capacity, topk);
    if (parallel) { parallel(); FastllmCudaSetDevice(cache.device); }
    LaunchPureV41Batch(group, cache, table, input, index, score, output, work, capacity);
    checkCudaErrors("Pure V4.1 batch completion", cudaEventRecord(work.done, cudaStreamPerThread));
    ++work.calls; work.routes += uint64_t(rows) * topk;
    if (V41CacheOption("FASTLLM_DSV41_MOE_CACHE_TRACE", 0) &&
        (work.calls == 1 || work.calls % 1024 == 0))
        std::fprintf(stderr, "[Fastllm] V4.1 pure batch cache: %llu layers, %llu GPU routes, "
            "0 CPU routes; rows %d, chunk %d, slots %d, device %d.\n",
            (unsigned long long)work.calls, (unsigned long long)work.routes,
            rows, capacity, cache.layerSlots.empty() ? cache.slots : cache.layerSlots[table].count, cache.device);
    return true;
}

#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
NativeMoeMailbox::Layer *NativeMoeMailbox::CreatePureFull(int table, const fastllm::Data &input,
        const fastllm::Data &index, const fastllm::Data &score, fastllm::Data &output, int layer,
        cudaGraph_t sharedGraph) {
    std::lock_guard<std::recursive_mutex> lifecycle(lifecycleMutex);
    const auto &layout = group.LayerLayout(table);
    if (!PureV41BatchSupported(layout, input, index, score, output)) return nullptr;
    const int topk = index.dims[1], capacity = PureV41BatchCapacity(group, cache, table, topk);
    if (capacity < 1) return nullptr;
    Finish(true);
    if (cache.pureBatch && cache.pureBatch->done)
        checkCudaErrors("Pure graph eager dependency", cudaEventSynchronize(cache.pureBatch->done));
    // All layers and verifier lengths of this bounded shape share storage.
    // Handles retain it until their graphs are retired; eager buffers remain
    // separate because their Data allocations may grow on a later request.
    const ScratchKey key{layout.hidden, layout.inter, capacity, topk,
        int(layout.weightType), int(layout.planarMxfp4), 0};
    auto fresh = std::make_unique<Layer>();
    auto &w = *fresh;
    w.pure = pureFullScratch[key].lock();
    if (!w.pure) {
        w.pure = std::make_shared<PureBatchWorkspace>();
        AllocatePureV41Batch(*w.pure, layout, cache.device, capacity, topk);
        pureFullScratch[key] = w.pure;
    }
    w.owner = this; w.table = table; w.modelLayer = layer;
    w.rows = input.dims[0]; w.hidden = layout.hidden; w.topk = topk; w.routes = w.rows * topk;
    output.dataType = fastllm::BFLOAT16; output.Resize(input.dims);
    output.ToDevice(fastllm::CUDA, {cache.device}, false); output.Allocate(false);
    if (cudaEventCreateWithFlags(&w.completed, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    // A parent graph may supply addresses owned by allocation nodes: these
    // are valid during replay, not necessarily during this eager preparation.
    // Warm every full/tail shape on private live buffers, never on request or
    // captured input/output addresses. Invalid routes leave residency intact.
    {
        fastllm::Data x(fastllm::BFLOAT16, {capacity, layout.hidden});
        fastllm::Data ids(fastllm::INT32, {capacity, topk});
        fastllm::Data scores(fastllm::FLOAT32, {capacity, topk});
        fastllm::Data y(fastllm::BFLOAT16, {capacity, layout.hidden});
        for (auto *data : {&x, &ids, &scores, &y}) {
            data->directMemory = true;
            data->ToDevice(fastllm::CUDA, {cache.device}, false); data->Allocate(false);
            checkCudaErrors("Pure graph private input", cudaMemsetAsync(data->cudaData, 0,
                data->GetBytes(), cudaStreamPerThread));
        }
        auto warmShape = [&](int rows) {
            x.Resize({rows, layout.hidden}); y.Resize(x.dims);
            ids.Resize({rows, topk}); scores.Resize(ids.dims);
            LaunchPureV41Batch(group, cache, table, x, ids, scores, y, *w.pure, capacity, true);
        };
        warmShape(std::min(w.rows, capacity));
        if (w.rows > capacity && w.rows % capacity) warmShape(w.rows % capacity);
        checkCudaErrors("Pure graph kernel preparation", cudaStreamSynchronize(cudaStreamPerThread));
    }
    if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;
    bool ok = true;
    try {
        LaunchPureV41Batch(group, cache, table, input, index, score, output, *w.pure, capacity);
        if (sharedGraph) {
            cudaStreamCaptureStatus status;
            cudaGraph_t graph = nullptr;
            const cudaGraphNode_t *deps = nullptr;
            size_t count = 0;
            cudaGraphNode_t shared = nullptr;
            ok = FastllmCudaStreamGetCaptureDependencies(cudaStreamPerThread, &status, &graph, &deps, &count) == cudaSuccess &&
                cudaGraphAddChildGraphNode(&shared, graph, nullptr, 0, sharedGraph) == cudaSuccess &&
                FastllmCudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &shared, 1, cudaStreamAddCaptureDependencies) == cudaSuccess;
        }
        if (ok) ok = cudaEventRecordWithFlags(w.completed, cudaStreamPerThread, cudaEventRecordExternal) == cudaSuccess;
    } catch (...) {
        cudaGraph_t abandoned = nullptr;
        cudaStreamEndCapture(cudaStreamPerThread, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
        throw;
    }
    const auto end = cudaStreamEndCapture(cudaStreamPerThread, &w.fullGraph);
    if (!ok || end != cudaSuccess || !w.fullGraph) { cudaGetLastError(); return nullptr; }
    if (V41CacheOption("FASTLLM_DSV41_CUDA_GRAPH_DEBUG", 0))
        std::fprintf(stderr, "[Fastllm] V4.1 pure GPU MoE graph: device=%d layer=%d rows=%d topk=%d tile=%d.\n",
                     cache.device, layer, w.rows, topk, capacity);
    auto *handle = fresh.get();
    fullLayers.push_back(std::move(fresh));
    return handle;
}
#endif

static bool RunOrdinaryNVFP4Prefill(OffloadGroup &group, DeviceCache &cache, int table,
                                    const fastllm::Data &input, const fastllm::Data &index,
                                    const fastllm::Data &score, fastllm::Data &output,
                                    fastllm::Data **weights, int weightsBatch,
                                    const std::function<void()> &launchParallel);

static bool MergeMOEHybrid(const fastllm::Data &input,
        const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel, const std::vector<int> *devices) {
#ifndef USE_ROCM
    if (weights && weightsBatch >= 4 && fastllm::IsMoeExchangeWeight(weights[2])) {
        if (devices && devices->size() > 1) return false;
        if (launchParallel) launchParallel();
        return fastllm::RunMoeExchange(input, index, score, output, weights, weightsBatch);
    }
#endif
#if defined(USE_NUMAS) && !defined(USE_ROCM)
    if ((!devices || devices->size() <= 1) && input.dims.size() == 2 && input.dims[0] >= 8 &&
        input.dataType == fastllm::FLOAT32 && weights && weightsBatch >= 4 && weights[2]) {
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        if (group && !group->exchange && group->layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3) {
            auto *cache = GetDeviceCache(*group);
            if (cache && RunOrdinaryNVFP4Prefill(*group, *cache, table, input, index, score, output,
                                                 weights, weightsBatch, launchParallel))
                return true;
        }
    }
#endif
#ifdef USE_NUMAS
    if (!devices || devices->size() <= 1) {
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        if (group && group->layout.deepSeekV41 && group->layout.planarMxfp4) {
            auto *cache = GetDeviceCache(*group, false);
            if (cache && RunCompleteNativeCache(*group, *cache, table, input, index, score, output, launchParallel))
                return true;
        }
    }
    {
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        if (group && group->tensorParallelRequested)
            return RunGlm5Tp(*group, table, input, index, score, output, weights, weightsBatch, layer, launchParallel);
    }
    if (input.dims.size() == 2 && input.dims[0] >= 1 && Dsv41GpuCacheRequested()) {
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        if (group && group->layout.deepSeekV41 && group->expertDevices.empty()) {
            auto *cache = GetDeviceCache(*group);
            return cache && RunPureV41Batch(*group, *cache, table, input, index, score, output, launchParallel);
        }
    }
    if (devices && devices->size() > 1 && SupportedCacheInput(input) &&
        input.dataType == fastllm::BFLOAT16) {
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        cudaStreamCaptureStatus capture;
        if (group && SupportsCooperativeMoe(group->LayerLayout(table)) &&
            cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
            capture == cudaStreamCaptureStatusNone) {
            auto *origin = GetDeviceCache(*group);
            if (origin && TryMailboxMoe(*group, *origin, table, input, index, score,
                    output, weights, layer, launchParallel, devices)) return true;
            WaitMailboxMoe(*group);
            if (origin && TryCooperativeMoe(*group, *origin, table, input, index, score,
                    output, weights, weightsBatch, layer, launchParallel, devices)) return true;
        }
    }
    if (input.dims.size() == 2 && input.dims[0] > 1) {
        // The one-rank EP adapter checks the registered FP8 block layout before
        // launching either branch. Keep other formats on their existing limit.
        const bool packedVerify = !devices && routePhase == FastllmMoeRoutePhase::Verify &&
            input.dataType == fastllm::FLOAT32 && weights && weightsBatch >= 4 && weights[2] &&
            (weights[2]->dataType == fastllm::FP8_E4M3 || weights[2]->dataType == fastllm::FP8_E4M3_BLOCK_128);
        if (!SupportedCacheInput(input, packedVerify ? FastllmCudaMoeExpertParallel::maxRows :
                                                     FASTLLM_CUDA_MOE_CACHE_MAX_BATCH)) return false;
        int table = -1;
        auto *group = FindHybridGroup(weights, weightsBatch, &table);
        if (!group || (group->layout.weightType==fastllm::EXL3 && (input.dims[0]>8 || index.dims.back()>8))) return false;
        if (group->layout.glm5 && group->layout.weightType == fastllm::DATA_GGUF_FORMAT) {
            auto *cache = GetDeviceCache(*group);
            return cache && TryCooperativeMoe(*group, *cache, table,
                input, index, score, output, weights, weightsBatch, layer, launchParallel, devices);
        }
        if (group->layout.deepSeekV41 ? input.dataType != fastllm::DataType::BFLOAT16 :
            (group->layout.glm5 ? input.dataType != fastllm::DataType::BFLOAT16 || !NativeSharedRecords(*group) :
             input.dataType != fastllm::DataType::FLOAT32)) return false;
        auto *cache = GetDeviceCache(*group);
        if (!cache || (cache->slots < kMaxTopK && !cache->frequencyActive)) return false;
        if (!devices && group->layout.glm5 && TryCooperativeMoe(*group, *cache, table,
                input, index, score, output, weights, weightsBatch, layer, launchParallel)) return true;
        // Keep resident experts on GPU and dynamically split quantized misses
        // between NUMA and streamed GPU execution, deduplicating weight DMA
        // across verifier rows. Other layouts retain the resident/NUMA path.
        if (!cache->batchHybrid)
            cache->batchHybrid = std::make_shared<FastllmCudaMoeExpertParallel>(1);
        return FastllmCudaMergeMOEExpertParallel(*cache->batchHybrid, 0,
            input, index, score, output, weights, weightsBatch, layer, launchParallel);
    }
    cudaStreamCaptureStatus capturing;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capturing) != cudaSuccess ||
        capturing != cudaStreamCaptureStatusNone) return false;
    if ((input.dataType != fastllm::DataType::FLOAT32 && input.dataType != fastllm::DataType::BFLOAT16) ||
        input.dims.size() != 2 ||
        input.dims[0] != 1 || !FastllmCudaCanRunMoeHybrid(weights, weightsBatch) ||
        !FastllmCudaCanRunMoeCacheSmallBatch(
            input, index, score, weights, weightsBatch, fastllm::MoeGateSwiglu)) return false;
    int tableId;
    auto *group = FindGroup(weights, weightsBatch, &tableId);
    auto *cache = GetDeviceCache(*group);
    const auto &layout = group->LayerLayout(tableId);
    auto *frequency = cache->frequencyActive ? cache->frequency.get() : nullptr;
    // The legacy demand-refill path needs a complete route-sized cache. A
    // smaller hybrid cache is valid only with its separate staging policy.
    // Heterogeneous records have separate slot partitions. A large total
    // cache does not guarantee enough slots for this table's top-k refill.
    if (!frequency && (cache->slots < kMaxTopK || cache->MinimumSlots(tableId) < index.dims[1])) return false;
    if (!frequency && cache->decode && cache->decode->policy.UseGpu()) return false;
    const bool scoredBfloat = layout.deepSeekV41 || layout.glm5;
    if (scoredBfloat != (input.dataType == fastllm::DataType::BFLOAT16)) return false;
    const int hidden = layout.hidden, topk = index.dims[1];
    if (TryNativeMoeMailbox(*group, *cache, tableId, input, index, score, output,
            weights, weightsBatch, layer, launchParallel, devices)) return true;
    FinishNativeMoeMailbox(*cache, true);
    if (!cache->hybrid) {
        auto work = std::make_unique<HybridWorkspace>();
        // GGUF layers can have different hidden widths in the same pool.
        // Each call uses its layer's offsets within this maximum-sized buffer.
        int workspaceHidden = hidden;
        for (const auto &layerLayout : group->layerLayouts)
            workspaceHidden = std::max(workspaceHidden, layerLayout.hidden);
        const size_t metaBytes = 4 * kMaxTopK * sizeof(int32_t);
        if (cudaMallocHost(&work->host, (kMaxTopK + 1) * workspaceHidden * sizeof(float) + metaBytes) != cudaSuccess ||
            cudaMalloc(&work->device, 2 * kMaxTopK * workspaceHidden * sizeof(float) + metaBytes) != cudaSuccess ||
            cudaEventCreate(&work->start) != cudaSuccess ||
            cudaEventCreate(&work->copied) != cudaSuccess ||
            cudaEventCreate(&work->computed) != cudaSuccess ||
            cudaEventCreate(&work->done) != cudaSuccess ||
            cudaEventCreate(&work->prefetchStart) != cudaSuccess ||
            cudaEventCreate(&work->prefetchDone) != cudaSuccess) return false;
        cache->hybrid = std::move(work);
    }
    auto &work = *cache->hybrid;
    if (layout.deepSeekV41 && Dsv41GpuCacheRequested()) {
        // Keep routing, demand refill and expert execution on the same CUDA
        // stream. In particular, do not copy activations/routes to NUMA or
        // synchronize each layer merely to decide a CPU/GPU split.
        auto snapshot = [&]() {
            auto *counts = reinterpret_cast<unsigned long long *>(work.host);
            checkCudaErrors("Pure MoE hits", cudaMemcpyAsync(counts, cache->hitCount,
                sizeof(*counts), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            checkCudaErrors("Pure MoE misses", cudaMemcpyAsync(counts + 1, cache->totalMissCount,
                sizeof(*counts), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            checkCudaErrors("Pure MoE statistics", cudaStreamSynchronize(cudaStreamPerThread));
            return std::array<uint64_t, 2>{counts[0], counts[1]};
        };
        if (!work.pureActive) {
            // This also finishes any hybrid work using the pinned buffer.
            const auto counts = snapshot();
            work.pureBaseHits = counts[0];
            work.pureBaseMisses = counts[1];
            work.pureCalls = work.pureRoutes = 0;
            work.previousGpu = work.previousMisses = 0;
            work.previousPrefetch = false;
            work.pureActive = true;
        }
        output.dataType = input.dataType;
        output.Resize({1, hidden});
        output.ToDevice(fastllm::DataDevice::CUDA, {cache->device}, false);
        output.Allocate(false);
        work.quantizedInput.dataType = input.dataType;
        work.quantizedInput.dataDevice = input.dataDevice;
        work.quantizedInput.dataDeviceIds = input.dataDeviceIds;
        work.quantizedInput.Resize(input.dims);
        fastllm::AssertInFastLLM(PrepareCacheInput(layout, input, work.quantizedInput),
                               "Pure V4.1 cache input quantization failed.\n");
        auto &gateOutput = work.gateOutput;
        gateOutput.dataType = input.dataType;
        gateOutput.dataDevice = input.dataDevice;
        gateOutput.dataDeviceIds = input.dataDeviceIds;
        gateOutput.Resize({topk, layout.inter});
        gateOutput.Allocate(false);
        const auto *indices = static_cast<const int32_t *>(index.cudaData);
        fastllm::AssertInFastLLM(EnsureCachedExperts(group, cache, tableId, indices, topk),
                               "Pure V4.1 cache refill failed.\n");
        float *gpuOutput = work.device + kMaxTopK * hidden;
        fastllm::AssertInFastLLM(FindExpertCacheBackend(layout.weightType)->compute(
            work.quantizedInput, gateOutput, output, layout, *cache,
            static_cast<const float *>(score.cudaData), topk, gpuOutput),
            "Pure V4.1 cache CUDA experts failed.\n");
        fastllm::cuda::dsv41_cache::Reduce<<<(hidden + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            work.device, gpuOutput, indices, indices,
            (__nv_bfloat16*)output.cudaData, hidden, topk);
        checkCudaErrors("Pure MoE reduction", cudaGetLastError());
        checkCudaErrors("Pure MoE completion", cudaEventRecord(work.done, cudaStreamPerThread));
        work.pending = true;
        ++work.pureCalls;
        work.pureRoutes += topk;
        if (V41CacheOption("FASTLLM_DSV41_MOE_CACHE_TRACE", 0) &&
            (work.pureCalls == 1 || work.pureCalls % 1024 == 0)) {
            const auto counts = snapshot();
            std::fprintf(stderr, "[Fastllm] V4.1 pure expert cache: %llu layers, %llu GPU routes, "
                "%llu hits, %llu misses; %d slots; device %d.\n",
                (unsigned long long)work.pureCalls, (unsigned long long)work.pureRoutes,
                (unsigned long long)(counts[0] - work.pureBaseHits),
                (unsigned long long)(counts[1] - work.pureBaseMisses), cache->slots, cache->device);
        }
        if (launchParallel) {
            launchParallel();
            checkCudaErrors("Pure MoE restore device", cudaSetDevice(cache->device));
        }
        return true;
    }
    work.pureActive = false;
    if (work.pending) {
        fastllm::AssertInFastLLM(cudaEventSynchronize(work.done) == cudaSuccess,
                               "Hybrid MoE completion failed.\n");
        if (work.overlap) work.overlap->Observe();
        if (!work.previousFrequency && work.previousGpu > 0) {
            float copyMs, computeMs;
            checkCudaErrors("Hybrid MoE", cudaEventElapsedTime(&copyMs, work.start, work.copied));
            checkCudaErrors("Hybrid MoE", cudaEventElapsedTime(&computeMs, work.copied, work.computed));
            if (work.previousMisses > 0)
                work.scheduler.refill.Observe(copyMs * 1000 / work.previousMisses);
            else work.scheduler.ensure.Observe(copyMs * 1000);
            work.scheduler.compute[work.previousGpu].Observe(computeMs * 1000);
        }
        if (work.previousPrefetch) {
            float elapsedMs;
            checkCudaErrors("Hybrid MoE prefetch", cudaEventElapsedTime(&elapsedMs, work.prefetchStart, work.prefetchDone));
            work.prefetchCost.Observe(elapsedMs * 1000);
        }
    }
    // Stream experts from pinned canonical records or the sole NUMA copy.
    // Scratch allocation failure retains the resident GPU + CPU fallback.
    if (frequency && !work.overlapAttempted) {
        work.overlapAttempted = true;
        auto stream = MakeDecodeOverlap(*group, group->tableKeys.size(), kMaxTopK, true);
        if (stream)
            work.overlap = std::move(stream);
        else (void)cudaGetLastError();
    }
    auto *overlap = frequency ? work.overlap.get() : nullptr;
    if (overlap) overlap->ConfigureLayout(*group, tableId, 1);
    work.previousPrefetch = false;
    auto *hostIndices = reinterpret_cast<int32_t *>(work.host + (kMaxTopK + 1) * hidden);
    auto *resident = hostIndices + kMaxTopK;
    auto *gpuIndices = resident + kMaxTopK;
    auto *hostScores = reinterpret_cast<float *>(gpuIndices + kMaxTopK);
    auto *deviceMeta = reinterpret_cast<int32_t *>(work.device + 2 * kMaxTopK * hidden);
    auto *deviceGpuIndices = deviceMeta + 2 * kMaxTopK;
    float *cpuOutput = work.host + hidden;
    float *deviceCpuOutput = work.device;
    float *deviceGpuOutput = work.device + kMaxTopK * hidden;
    if (frequency) {
        LookupFrequencyRoutes<<<1, 32, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(index.cudaData), cache->keyToSlot, cache->slotKeys,
            deviceMeta, deviceGpuIndices, cache->routeSlots, cache->hitCount, cache->totalMissCount,
            tableId * layout.experts, layout.experts, topk);
    } else LookupHybridRoutes<<<1, 32, 0, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(index.cudaData), cache->keyToSlot, cache->slotKeys,
        deviceMeta, tableId * layout.experts, layout.experts, topk);
    checkCudaErrors("Hybrid MoE", cudaMemcpyAsync(hostIndices, deviceMeta, 2 * kMaxTopK * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, cudaStreamPerThread));
    checkCudaErrors("Hybrid MoE", cudaMemcpyAsync(work.host, input.cudaData, hidden * input.unitSize,
                    cudaMemcpyDeviceToHost, cudaStreamPerThread));
    if (scoredBfloat) {
        checkCudaErrors("Hybrid MoE scores", cudaMemcpyAsync(hostScores, score.cudaData, topk * sizeof(float),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    fastllm::AssertInFastLLM(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess,
                           "Hybrid MoE routing copy failed.\n");
    if (scoredBfloat) {
        // Expand backwards in the same pinned allocation.
        const uint16_t *bits = reinterpret_cast<const uint16_t *>(work.host);
        for (int col = hidden - 1; col >= 0; --col) {
            const uint32_t value = uint32_t(bits[col]) << 16;
            memcpy(work.host + col, &value, sizeof(value));
        }
    }
    int hits = 0, active = 0;
    std::array<int, kMaxTopK> order;
    for (int r = 0; r < topk; ++r) {
        fastllm::AssertInFastLLM(hostIndices[r] >= -1 && hostIndices[r] < layout.experts,
                               "Hybrid MoE received an invalid expert index.\n");
        if (hostIndices[r] < 0) {
            gpuIndices[r] = -2;
            continue;
        }
        ++active;
        hits += resident[r] >= 0;
        gpuIndices[r] = -1;
    }
    if (frequency) {
        frequency->Observe(tableId * layout.experts, hostIndices, topk);
    } else if (cache->decode) {
        cache->decode->policy.ObserveRoutes(tableId * layout.experts, hostIndices, topk);
    }
    int next = 0;
    for (int r = 0; r < topk; ++r) if (hostIndices[r] >= 0 && resident[r] >= 0) order[next++] = r;
    for (int r = 0; r < topk; ++r) if (hostIndices[r] >= 0 && resident[r] < 0) order[next++] = r;
    const int activeMisses = active - hits;
    const int staged = overlap ? std::min(activeMisses, overlap->layers[tableId].SelectDecodeMisses(activeMisses, hits)) : 0;
    int gpu = frequency ? hits + staged : std::min(active, work.scheduler.SelectGpuCount(active, hits, group->tableKeys.size()));
    if (scoredBfloat && !frequency) {
        // Optional calibration override; unset uses the measured scheduler.
        const int count = V41CacheOption(layout.glm5 ? "FASTLLM_GLM5_MOE_CACHE_GPU_EXPERTS" :
                                         "FASTLLM_DSV41_MOE_CACHE_GPU_EXPERTS", topk + 1);
        if (count <= topk) gpu = count;
    }
    for (int i = 0; i < gpu; ++i) gpuIndices[order[i]] = hostIndices[order[i]];
    if (staged) {
        std::fill_n(overlap->hostSlots, topk, -1);
        for (int i = 0; i < staged; ++i) overlap->hostSlots[order[hits + i]] = i;
    }
    int prefetchRoute = -1;
    if (scoredBfloat && !frequency) {
        const int requested = V41CacheOption(layout.glm5 ? "FASTLLM_GLM5_MOE_CACHE_PREFETCH" :
                                             "FASTLLM_DSV41_MOE_CACHE_PREFETCH", 31);
        if (requested > 0) {
            const int layers = group->tableKeys.size();
            int interval = requested;
            // A fixed stride must not keep visiting only the same layers.
            while (std::gcd(interval, layers) != 1) ++interval;
            if (work.routeHeat.empty()) {
                work.routeHeat.resize(group->totalRecords, 0);
                work.routeLastSeen.resize(group->totalRecords, 0);
            }
            unsigned bestHeat = 1;
            const uint64_t now = work.scheduler.calls + 1;
            for (int r = 0; r < topk; ++r) {
                bool duplicate = false;
                for (int k = 0; k < r; ++k) duplicate |= hostIndices[k] == hostIndices[r];
                if (duplicate) continue;
                const int key = tableId * layout.experts + hostIndices[r];
                unsigned &heat = work.routeHeat[key];
                if (now - work.routeLastSeen[key] > uint64_t(layers) * 64) heat = 0;
                heat = std::min(heat + 1, 65535u);
                work.routeLastSeen[key] = now;
                bool onGpu = false;
                for (int k = 0; k < topk; ++k) onGpu |= gpuIndices[k] == hostIndices[r];
                if (now % interval == 0 && !onGpu && resident[r] < 0 && heat > bestHeat) {
                    prefetchRoute = r;
                    bestHeat = heat;
                }
            }
        }
    }
    output.dataType = input.dataType;
    output.Resize({1, hidden});
    // The model reuses this tensor across layer-partition boundaries. Move
    // its allocation before launching kernels; relabeling the device alone
    // would leave a pointer owned by the previous GPU. No old output is used.
    output.ToDevice(fastllm::DataDevice::CUDA, {cache->device}, false);
    output.Allocate(false);
    if (!frequency || staged) checkCudaErrors("Hybrid MoE", cudaMemcpyAsync(deviceGpuIndices, gpuIndices, topk * sizeof(int32_t),
                    cudaMemcpyHostToDevice, cudaStreamPerThread));
    auto submitGpu = [&]() {
        const double submitStart = overlap && staged ? HybridNowUs() : 0;
        if (staged) {
            checkCudaErrors("Decode submission timing", cudaEventRecord(overlap->decodeSubmit, cudaStreamPerThread));
            overlap->decodeSubmitHostUs = HybridNowUs() - submitStart;
            // The NUMA gate/up workers are already running when this callback
            // executes. DMA starts before resident kernels and does not wait
            // for them. The packed temporary records do not alter residency.
            std::array<int, kMaxTopK> experts;
            for (int i = 0; i < staged; ++i) experts[i] = hostIndices[order[hits + i]];
            // GGUF can consume gate/up before down DMA completes, including
            // GLM's scored arithmetic. Whole-record restores and native GLM
            // keep their existing complete-record dependency.
            overlap->splitStages = !layout.deepSeekV41 &&
                (!layout.glm5 || layout.weightType == fastllm::DATA_GGUF_FORMAT) &&
                (group->ggufSources.empty() || overlap->numaGateType >= 0);
            overlap->CopyExperts(*group, tableId, experts.data(), staged, topk);
        }
        // The frequency path has already started NUMA workers and staged DMA.
        // Launch the shared expert before waiting for any staged expert.
        // All rejection and host routing reads precede this callback. It may
        // submit a TP graph on another device, so restore our device afterward.
        if (launchParallel) {
            launchParallel();
            checkCudaErrors("Hybrid MoE restore device", cudaSetDevice(cache->device));
        }
        auto &gateOutput = work.gateOutput;
        if ((frequency ? hits : gpu) > 0 || staged > 0) {
            if (layout.deepSeekV41) {
                work.quantizedInput.dataType = input.dataType;
                work.quantizedInput.dataDevice = input.dataDevice;
                work.quantizedInput.dataDeviceIds = input.dataDeviceIds;
                work.quantizedInput.Resize(input.dims);
                fastllm::AssertInFastLLM(PrepareCacheInput(layout, input, work.quantizedInput),
                                       "V4.1 cache input quantization failed.\n");
            }
            const double dispatchStart = frequency ? 0 : HybridNowUs();
            gateOutput.dataType = input.dataType;
            gateOutput.dataDevice = input.dataDevice;
            gateOutput.dataDeviceIds = input.dataDeviceIds;
            gateOutput.Resize({topk, layout.inter});
            gateOutput.Allocate(false);
            if (!frequency) {
                checkCudaErrors("Hybrid MoE", cudaEventRecord(work.start, cudaStreamPerThread));
                fastllm::AssertInFastLLM(EnsureCachedExperts(group, cache, tableId, deviceGpuIndices, topk),
                                       "Hybrid MoE refill failed.\n");
                checkCudaErrors("Hybrid MoE", cudaEventRecord(work.copied, cudaStreamPerThread));
            }
            if (!frequency || hits > 0) {
                if (overlap) checkCudaErrors("Decode resident start", cudaEventRecord(overlap->residentStart, cudaStreamPerThread));
                fastllm::AssertInFastLLM(FindExpertCacheBackend(layout.weightType)->compute(
                    layout.deepSeekV41 ? work.quantizedInput : input, gateOutput, output, layout, *cache,
                    static_cast<const float *>(score.cudaData), topk, deviceGpuOutput),
                    "Hybrid MoE CUDA experts failed.\n");
                if (overlap) checkCudaErrors("Decode resident end", cudaEventRecord(overlap->residentDone, cudaStreamPerThread));
            }
            if (!frequency) checkCudaErrors("Hybrid MoE", cudaEventRecord(work.computed, cudaStreamPerThread));
            if (!frequency) work.scheduler.dispatch.Observe(HybridNowUs() - dispatchStart);
        }
        if (prefetchRoute >= 0) {
            int32_t *prefetchIndices = deviceGpuIndices + kMaxTopK;
            checkCudaErrors("Hybrid MoE prefetch", cudaEventRecord(work.prefetchStart, cudaStreamPerThread));
            BuildHybridPrefetchRoutes<<<1, 32, 0, cudaStreamPerThread>>>(
                (const int32_t*)index.cudaData, cache->keyToSlot, cache->slotKeys, prefetchIndices,
                tableId * layout.experts, layout.experts, topk, prefetchRoute);
            fastllm::AssertInFastLLM(EnsureCachedExperts(group, cache, tableId, prefetchIndices, topk),
                                   "Hybrid MoE prefetch failed.\n");
            checkCudaErrors("Hybrid MoE prefetch", cudaEventRecord(work.prefetchDone, cudaStreamPerThread));
            work.previousPrefetch = true;
            ++work.prefetchedExperts;
        }
        if (staged) {
            FastllmCudaMoeGGUFCacheView temporary{
                overlap->records, nullptr, layout.recordStride, layout.downOffset,
                layout.gateGgmlType, layout.downGgmlType, layout.hidden, layout.inter,
                cache->ggufWorkspace, cache->ggufWorkspaceBytes};
            // A resident call, if present, has already prepared this input.
            // All staged calls use the same prefix and disjoint output rows.
            temporary.q8InputPrepared = hits > 0;
            overlap->SetLayout(temporary);
            for (int i = 0; i < staged; ++i) {
                const int route = order[hits + i];
                checkCudaErrors("Decode wait expert", cudaStreamWaitEvent(cudaStreamPerThread,
                    overlap->splitStages ? overlap->gateReady[i] : overlap->expertReady[i], 0));
                checkCudaErrors("Decode staged start", cudaEventRecord(overlap->stagedStart[i], cudaStreamPerThread));
                // The compute stream reuses activation scratch serially, while
                // the copy stream fills disjoint records for subsequent experts.
                // Write each result in original route order for the final sum.
                temporary.routeSlots = overlap->slots + route;
                const auto *routeScore = static_cast<const float *>(score.cudaData) + route;
                auto *routeOutput = deviceGpuOutput + size_t(route) * hidden;
                const FastllmCudaMoeStageEvents events = overlap->splitStages ?
                    FastllmCudaMoeStageEvents{overlap->expertReady[i], overlap->gateDone[i], overlap->downStart[i]} :
                    FastllmCudaMoeStageEvents{};
                const bool computed = layout.glm5 && NativeSharedRecords(*group) ?
                    ComputeGlm5Experts(input, gateOutput, layout, overlap->records,
                        temporary.routeSlots, routeScore, 1, routeOutput) :
                    layout.weightType == fastllm::DATA_GGUF_FORMAT ?
                    ComputeGGUFExperts(input, gateOutput, output, layout, temporary,
                        routeScore, 1, routeOutput, events) :
                    ComputeStagedNativeExpert(layout.deepSeekV41 ? work.quantizedInput : input,
                        gateOutput, output, layout, *overlap,
                        overlap->slots + route, routeScore, routeOutput, events);
                fastllm::AssertInFastLLM(computed, "Staged decode CUDA expert failed.\n");
                temporary.q8InputPrepared = true;
                checkCudaErrors("Decode staged end", cudaEventRecord(overlap->stagedDone[i], cudaStreamPerThread));
            }
            overlap->layers[tableId].dispatch.Observe(HybridNowUs() - submitStart);
        }
    };
    submitGpu();
    const double cpuStart = HybridNowUs();
    double cpuElapsedUs = 0;
    if (gpu < active) {
        std::lock_guard<std::mutex> cpuPoolLock(HostMoePoolMutex());
        if (frequency) {
            fastllm::NumasMoeDecodeExpertsWithOverlap(work.host, cpuOutput, weights,
                hostIndices, gpuIndices, topk, layer, {},
                scoredBfloat ? hostScores : nullptr, layout.swigluLimit, layout.glm5 ? 128 : 32,
                overlap ? &cpuElapsedUs : nullptr);
        } else {
            fastllm::NumasMoeDecodeExperts(work.host, cpuOutput, weights,
                hostIndices, gpuIndices, topk, layer,
                scoredBfloat ? hostScores : nullptr, layout.swigluLimit, layout.glm5 ? 128 : 32);
        }
    }
    if (gpu < active) {
        if (!frequency) work.scheduler.cpu[active - gpu].Observe(HybridNowUs() - cpuStart);
        if (overlap) overlap->layers[tableId].ObserveDecodeCpu(active - gpu, cpuElapsedUs);
        // The prior completion protects both buffers, and the CPU workers
        // have finished producing this result. Upload beside the GPU expert
        // kernels already queued on the compute stream, then join at Reduce.
        const bool overlapOutput = group->qwen38FlashNext && gpu > 0;
        auto outputStream = cudaStreamPerThread;
        if (overlapOutput) {
            if (!work.cpuOutputStream)
                checkCudaErrors("Hybrid CPU output stream", cudaStreamCreateWithFlags(
                    &work.cpuOutputStream, cudaStreamNonBlocking));
            if (!work.cpuOutputReady)
                checkCudaErrors("Hybrid CPU output event", cudaEventCreateWithFlags(
                    &work.cpuOutputReady, cudaEventDisableTiming));
            outputStream = work.cpuOutputStream;
        }
        checkCudaErrors("Hybrid MoE", cudaMemcpyAsync(deviceCpuOutput, cpuOutput,
            topk * hidden * sizeof(float), cudaMemcpyHostToDevice, outputStream));
        if (overlapOutput) {
            checkCudaErrors("Hybrid CPU output ready", cudaEventRecord(work.cpuOutputReady, outputStream));
            checkCudaErrors("Hybrid CPU output join", cudaStreamWaitEvent(
                cudaStreamPerThread, work.cpuOutputReady, 0));
        }
    }
    if (scoredBfloat) {
        fastllm::cuda::dsv41_cache::Reduce<<<(hidden + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            deviceCpuOutput, deviceGpuOutput, deviceGpuIndices, (const int32_t*)index.cudaData,
            (__nv_bfloat16*)output.cudaData, hidden, topk);
    } else ReduceHybridExperts<<<(hidden + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        deviceCpuOutput, deviceGpuOutput, deviceGpuIndices,
        static_cast<const float *>(score.cudaData), static_cast<float *>(output.cudaData), hidden, topk);
    checkCudaErrors("Hybrid MoE reduction", cudaGetLastError());
    checkCudaErrors("Hybrid MoE completion", cudaEventRecord(work.done, cudaStreamPerThread));
    work.pending = true;
    work.previousFrequency = frequency != nullptr;
    if (overlap) {
        overlap->previousLayer = tableId;
        overlap->previousHits = hits;
        overlap->previousMisses = staged;
        overlap->previousStagedRoutes = staged;
        overlap->previousSplitStages = overlap->splitStages;
        ++overlap->layers[tableId].calls;
    }
    work.previousGpu = gpu;
    work.previousMisses = std::max(0, gpu - hits);
    ++work.scheduler.calls;
    work.cpuRoutes += active - gpu;
    work.gpuRoutes += gpu;
    work.residentRoutes += std::min(gpu, hits);
    work.allResidentRoutes += hits;
    if (routePhase != FastllmMoeRoutePhase::Unspecified) {
        auto &stats = cache->phaseStats[int(routePhase)];
        const uint64_t delta[8] = {1, uint64_t(topk), uint64_t(hits), uint64_t(topk-hits),
            uint64_t(gpu), uint64_t(topk-gpu), uint64_t(std::min(gpu, hits)), uint64_t(work.previousPrefetch)};
        for (int i = 0; i < 8; ++i) stats[i] += delta[i];
    }
    if (scoredBfloat && V41CacheOption(layout.glm5 ? "FASTLLM_GLM5_MOE_CACHE_TRACE" :
                                                 "FASTLLM_DSV41_MOE_CACHE_TRACE", 0) &&
        (work.scheduler.calls == 1 || work.scheduler.calls % 1024 == 0 ||
         (work.previousPrefetch && work.prefetchedExperts == 1))) {
        std::fprintf(stderr, "[Fastllm] %s expert cache: %llu layers, %llu CPU routes, %llu GPU routes, "
            "%llu resident GPU routes, %d slots; current GPU split %d/%d; device %d; "
            "%llu all resident routes; %llu prefetched experts, %.3f us/prefetch.\n",
            layout.glm5 ? "GLM" : "V4.1",
            (unsigned long long)work.scheduler.calls, (unsigned long long)work.cpuRoutes,
            (unsigned long long)work.gpuRoutes, (unsigned long long)work.residentRoutes, cache->slots, gpu, topk, cache->device,
            (unsigned long long)work.allResidentRoutes, (unsigned long long)work.prefetchedExperts, work.prefetchCost.us);
    }
    return true;
#else
    return false;
#endif
}

#include "fastllm-moe-exl3-prefill.cuh"

bool FastllmCudaMergeMOEHybrid(const fastllm::Data &input,
        const fastllm::Data &index, const fastllm::Data &score,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch, int layer,
        const std::function<void()> &launchParallel) {
    if (weights && weightsBatch >= 4 && weights[2] && input.dims.size() == 2 && input.dims[0] > 1 &&
        (routePhase != FastllmMoeRoutePhase::Verify && routePhase != FastllmMoeRoutePhase::Draft)) {
        const auto *backend = FindExpertCacheBackend(weights[2]->dataType);
        if (backend && backend->prefill)
            return backend->prefill(input, index, score, output, weights, weightsBatch, launchParallel);
    }
    // Tile the eager adapter's bounded math workspace without imposing a
    // scheduling limit on the logical batch. Full graphs group all rows once
    // through their dynamically sized mailbox and tile only GPU computation.
    const bool fp8Verify = routePhase == FastllmMoeRoutePhase::Verify &&
        input.dataType == fastllm::FLOAT32 && weights && weightsBatch >= 4 && weights[2] &&
        (weights[2]->dataType == fastllm::FP8_E4M3 || weights[2]->dataType == fastllm::FP8_E4M3_BLOCK_128);
    const auto *fp8Group = fp8Verify && input.dims.size() == 2 && input.dims[0] > 8
        ? FindHybridGroup(weights, weightsBatch) : nullptr;
    const bool standardFp8Verify = fp8Group && fp8Group->layout.standardFp8Graph;
    if (input.dims.size() == 2 && input.dims[0] > 8 &&
        !FastllmCudaMoeCacheFullyResident(weights, weightsBatch) &&
        input.dataDevice == fastllm::DataDevice::CUDA && index.dataDevice == fastllm::DataDevice::CUDA &&
        score.dataDevice == fastllm::DataDevice::CUDA && (input.dataType == fastllm::BFLOAT16 || standardFp8Verify) &&
        index.dims.size() == 2 && index.dims == score.dims && index.dims[0] == input.dims[0] &&
        FastllmCudaCanRunMoeHybrid(weights, weightsBatch)) {
        cudaStreamCaptureStatus capture;
        auto *group = FindHybridGroup(weights, weightsBatch);
        if (!group || (!standardFp8Verify && !group->layout.deepSeekV41) || input.dims[1] != group->layout.hidden ||
            !input.cudaData || !index.cudaData || !score.cudaData ||
            !PackedCacheRows(input) || !PackedCacheRows(index) || !PackedCacheRows(score) ||
            index.dataType != fastllm::INT32 || score.dataType != fastllm::FLOAT32 || index.dims[1] < 1 || index.dims[1] > kMaxTopK ||
            cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) return false;
        output.dataType = input.dataType;
        output.Resize(input.dims);
        output.ToDevice(fastllm::DataDevice::CUDA, input.dataDeviceIds, false);
        output.Allocate(false);
        for (int offset = 0; offset < input.dims[0]; offset += 8) {
            const int rows = std::min(8, input.dims[0] - offset);
            fastllm::Data x, ids, scores, result;
            x.FakeFrom(input, size_t(offset) * input.dims[1] * input.unitSize);
            ids.FakeFrom(index, size_t(offset) * index.dims[1] * index.unitSize);
            scores.FakeFrom(score, size_t(offset) * score.dims[1] * score.unitSize);
            result.FakeFrom(output, size_t(offset) * input.dims[1] * output.unitSize);
            x.Resize({rows, input.dims[1]}); result.Resize(x.dims);
            ids.Resize({rows, index.dims[1]}); scores.Resize(ids.dims);
            if (!FastllmCudaMergeMOEHybrid(x, ids, scores, result, weights, weightsBatch,
                    layer, offset == 0 ? launchParallel : std::function<void()>{})) return false;
        }
        return true;
    }
    return MergeMOEHybrid(input, index, score, output, weights, weightsBatch, layer, launchParallel, nullptr);
}

bool FastllmCudaMergeMOEHybridOnDevices(const fastllm::Data &input,
        const fastllm::Data &index, const fastllm::Data &score, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch, int layer,
        const std::vector<int> &devices, const std::function<void()> &launchParallel) {
    if (!devices.empty() &&
        std::find(devices.begin(), devices.end(), FastllmCudaGetDevice()) == devices.end()) return false;
    // Explicit subsets also constrain fallback: never borrow a cached GPU
    // outside the caller's stream handoff, including the single-device case.
    return MergeMOEHybrid(input, index, score, output, weights, weightsBatch, layer,
        launchParallel, devices.empty() ? nullptr : &devices);
}

bool FastllmCudaMergeMOECache(
        const fastllm::Data &input, fastllm::Data &gateOutput,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores, int topk) {
    if (!SupportedCacheInput(input) || indices == nullptr || scores == nullptr ||
        topk <= 0 || topk > kMaxTopK) {
        return false;
    }
    int tableId = -1;
    OffloadGroup *group = FindGroup(weights, weightsBatch, &tableId);
    if (group == nullptr || group->layout.deepSeekV41 || group->layout.glm5) return false;
    const auto &layout = group->LayerLayout(tableId);
    if (input.dims.back() != layout.hidden) return false;
    DeviceCache *cache = GetDeviceCache(*group);
    if (cache == nullptr) {
        return false;
    }
    gateOutput.dataType = input.dataType;
    gateOutput.dataDevice = input.dataDevice;
    gateOutput.dataDeviceIds = input.dataDeviceIds;
    const int rows = input.dims[0];
    gateOutput.Resize({rows * topk, layout.inter});
    output.dataType = input.dataType;
    output.dataDevice = input.dataDevice;
    output.dataDeviceIds = input.dataDeviceIds;
    output.Resize({rows, layout.hidden});
    gateOutput.Allocate(false);
    output.Allocate(false);
    if (gateOutput.cudaData == nullptr || output.cudaData == nullptr) {
        return false;
    }

    auto computeRow = [&](const fastllm::Data &input, fastllm::Data &gateOutput,
                          fastllm::Data &output, const int32_t *indices,
                          const float *scores) {
        if (!EnsureCachedExperts(group, cache, tableId, indices, topk)) return false;
        const auto *backend = FindExpertCacheBackend(layout.weightType);
        return backend && backend->compute(input, gateOutput, output, layout, *cache, scores, topk, nullptr);
    };
    if (rows == 1) {
        return computeRow(input, gateOutput, output, indices, scores);
    }

    // Each row completes lookup, refill and compute on the same stream
    // before the next row reuses route metadata or evicts an expert. This
    // also preserves the single-token kernels' reduction order in a graph.
    fastllm::Data inputRow, gateRow, outputRow;
    for (int row = 0; row < rows; ++row) {
        inputRow.FakeFrom(input, size_t(row) * layout.hidden * input.unitSize);
        inputRow.Resize({1, layout.hidden});
        inputRow.dataDeviceIds = input.dataDeviceIds;
        gateRow.FakeFrom(gateOutput, size_t(row) * topk * layout.inter * input.unitSize);
        gateRow.Resize({topk, layout.inter});
        gateRow.dataDeviceIds = input.dataDeviceIds;
        outputRow.FakeFrom(output, size_t(row) * layout.hidden * input.unitSize);
        outputRow.Resize({1, layout.hidden});
        outputRow.dataDeviceIds = input.dataDeviceIds;
        if (!computeRow(inputRow, gateRow, outputRow,
                        indices + row * topk, scores + row * topk)) {
            return false;
        }
    }
    return true;
}

#ifndef USE_ROCM
#include "fastllm-moe-exchange-prefill.cuh"
#include "fastllm-moe-ordinary-nvfp4-prefill.cuh"

// Preserve each rank's cache ownership when a grouped prefill cannot run.
bool fastllm::RunCachedMoeRows(const Data &input, const Data &ids, const Data &scores,
                               Data &output, Data **weights, int count, int first) {
    if (!PackedCacheRows(input) || !PackedCacheRows(ids) || !PackedCacheRows(scores) ||
        ids.dims != scores.dims || input.dims[0] != ids.dims[0] ||
        first < 0 || first > input.dims[0] || ids.dims[1] <= 0 ||
        (ids.dataType != INT32 && ids.dataType != INT32PARAM) || scores.dataType != FLOAT32 ||
        !input.cudaData || !ids.cudaData || !scores.cudaData || ids.dataDeviceIds != input.dataDeviceIds ||
        scores.dataDeviceIds != input.dataDeviceIds) return false;
    if (!first) {
        output.dataType = input.dataType;
        output.UpdateUnitSize();
        output.Resize(input.dims);
        output.ToDevice(CUDA, input.dataDeviceIds, false);
        output.Allocate(false);
    }
    Data gate;
    const auto *index = static_cast<const int32_t *>(ids.cudaData);
    const auto *score = static_cast<const float *>(scores.cudaData);
    const int topk = ids.dims[1];
    for (int i = first; i < input.dims[0]; i += FASTLLM_CUDA_MOE_CACHE_MAX_BATCH) {
        const int n = std::min(input.dims[0] - i, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH);
        const size_t offset = size_t(i) * input.dims[1] * input.unitSize;
        Data a, b;
        a.FakeFrom(input, offset); a.Resize({n, input.dims[1]});
        b.FakeFrom(output, offset); b.Resize(a.dims);
        if (!FastllmCudaMergeMOECache(a, gate, b, weights, count, index + size_t(i) * topk,
                                      score + size_t(i) * topk, topk))
            return false;
    }
    return true;
}

bool fastllm::RunMoeExchange(const Data &input, const Data &ids, const Data &scores, Data &output,
                              Data **weights, int count) {
    if (!weights || count < 4 || !weights[2] || weights[2]->cpuData) return false;
    int table = -1;
    auto *group = FindGroup(weights, count, &table);
    if (!group || !group->exchange || !group->exchange->active) return false;
    // Cache-only weights cannot fall through to an unrelated CPU operator.
    // Validate before writing output, then tile prefill on the decode stream.
    const auto &x = *group->exchange;
    const std::vector<int> owner{x.device};
    if (FastllmCudaGetDevice() != x.device || input.dataDeviceIds != owner ||
        ids.dataDeviceIds != owner || scores.dataDeviceIds != owner ||
        !PackedCacheRows(input) || !PackedCacheRows(ids) ||
        !PackedCacheRows(scores) || ids.dims != scores.dims || input.dims[0] != ids.dims[0] ||
        input.dims[0] < 1 || input.dims[1] != group->layout.hidden || ids.dims[1] != x.topk ||
        !input.cudaData || !scores.cudaData || !ids.cudaData || input.dataDevice != CUDA ||
        ids.dataDevice != CUDA || scores.dataDevice != CUDA || scores.dataType != FLOAT32 ||
        (ids.dataType != INT32 && ids.dataType != INT32PARAM) ||
        (input.dataType != FLOAT16 && input.dataType != BFLOAT16 && input.dataType != FLOAT32))
        throw std::runtime_error("Expert exchange requires contiguous CUDA activations and routes on the owner");
    output.dataType = input.dataType;
    output.UpdateUnitSize();
    output.Resize(input.dims);
    output.ToDevice(CUDA, input.dataDeviceIds, false);
    output.Allocate(false);
    Data gate;
    const auto *index = static_cast<const int32_t *>(ids.cudaData);
    const auto *score = static_cast<const float *>(scores.cudaData);
    int first = 0;
    if (group->layout.weightType != NVFP4_BLOCK_16_E4M3 && input.dims[0] > 1 &&
        !FastllmCudaGraphIsCapturingFast()) {
        cudaStreamCaptureStatus capture;
        checkCudaErrors("exchange prefill capture status", cudaStreamIsCapturing(cudaStreamPerThread, &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            auto *cache = GetDeviceCache(*group);
            if (!cache) throw std::runtime_error("Mounted expert exchange lost its device cache");
            RunCanonicalExchangePrefill(*group, *cache, table, input, ids, scores, output);
            if (x.history && routePhase != FastllmMoeRoutePhase::Verify)
                x.ObservePrompt(table, index, input.dims[0], group->layout.experts, int(group->tableKeys.size()), true);
            return true;
        }
    }
    if (group->layout.weightType == NVFP4_BLOCK_16_E4M3 && input.dims[0] > FASTLLM_CUDA_MOE_CACHE_MAX_BATCH &&
        (routePhase == FastllmMoeRoutePhase::Unspecified || routePhase == FastllmMoeRoutePhase::SmallPrefill) &&
        !FastllmCudaGraphIsCapturingFast()) {
        // Keep the suffix on demand admission so a completed prompt leaves hot
        // decode experts in the cache even when no decode graph existed yet.
        const int bulk = input.dims[0] - 1;
        auto *cache = GetDeviceCache(*group);
        cudaStreamCaptureStatus capture;
        if (cache && cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
            capture == cudaStreamCaptureStatusNone) {
            auto runSuffix = [&]() {
                const size_t offset = size_t(bulk) * input.dims[1] * input.unitSize;
                Data a, b;
                a.FakeFrom(input, offset); a.Resize({1, input.dims[1]});
                b.FakeFrom(output, offset); b.Resize(a.dims);
                if (!FastllmCudaMergeMOECache(a, gate, b, weights, count,
                                              index + size_t(bulk) * x.topk,
                                              score + size_t(bulk) * x.topk, x.topk))
                    throw std::runtime_error("Failed to run the mounted expert exchange");
            };
            first = RunExchangePrefill(*group, *cache, table, input, index, score, output, bulk, runSuffix);
        }
    }
    if (first < input.dims[0] && !RunCachedMoeRows(input, ids, scores, output, weights, count, first))
        throw std::runtime_error("Failed to run the mounted expert exchange");
    if (input.dims[0] > 1 && x.history)
        x.ObservePrompt(table, index, input.dims[0], group->layout.experts, int(group->tableKeys.size()));
    return true;
}
#endif

FastllmMoeRoutePhase FastllmCudaSetMoeRoutePhase(FastllmMoeRoutePhase phase) {
    const auto previous = routePhase;
    routePhase = phase;
    return previous;
}

extern "C" bool fastllm_moe_cuda_cache_phase_stats(int device, int phase, uint64_t *values) {
    if (!values || device < 0 || phase < 0 || phase >= 4) return false;
    std::fill_n(values, 8, uint64_t(0));
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups()) {
        std::lock_guard<std::mutex> lock(group->mutex);
        auto it = group->deviceCaches.find(device);
        if (it == group->deviceCaches.end() || !it->second || !it->second->ready) continue;
        for (int i = 0; i < 8; ++i) values[i] += it->second->phaseStats[phase][i];
    }
    ok &= cudaSetDevice(previous) == cudaSuccess;
    return ok;
}

extern "C" bool fastllm_moe_cuda_cache_route_stats(int device, uint64_t *values) {
    if (!values || device < 0) return false;
    std::fill_n(values, 8, uint64_t(0));
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups()) {
        std::lock_guard<std::mutex> lock(group->mutex);
#ifdef USE_NUMAS
        if (group->tensorParallel && device < 2) {
            const auto &tp = *group->tensorParallel;
            values[0] += tp.calls;
            values[1] += tp.residentRoutes + tp.streamedRoutes + tp.cpuRoutes;
            values[2] += tp.residentRoutes;
            values[3] += tp.streamedRoutes + tp.cpuRoutes;
            values[4] += tp.residentRoutes + tp.streamedRoutes;
            values[5] += tp.cpuRoutes;
            values[6] += tp.residentRoutes;
            values[7] += tp.admissions;
            continue;
        }
#endif
        auto it = group->deviceCaches.find(device);
        if (it == group->deviceCaches.end() || !it->second || !it->second->ready) continue;
        for (int i = 0; i < 8; ++i) values[i] += it->second->cooperativeStats[i];
        if (it->second->batchHybrid) {
            const auto &batch = *it->second->batchHybrid;
            const auto &rank = *batch.ranks[0];
            const uint64_t routes = batch.cpuRoutes + rank.gpuRoutes;
            values[0] += batch.steps;
            values[1] += routes;
            values[2] += rank.residentRoutes;
            values[3] += routes - rank.residentRoutes;
            values[4] += rank.gpuRoutes;
            values[5] += batch.cpuRoutes;
            values[6] += rank.residentRoutes;
            values[7] += rank.admissions;
        }
        if (!it->second->hybrid) continue;
        const auto &work = *it->second->hybrid;
        const uint64_t routes = work.cpuRoutes + work.gpuRoutes;
        values[0] += work.scheduler.calls;
        values[1] += routes;
        values[2] += work.allResidentRoutes;
        values[3] += routes - work.allResidentRoutes;
        values[4] += work.gpuRoutes;
        values[5] += work.cpuRoutes;
        values[6] += work.residentRoutes;
        values[7] += work.prefetchedExperts;
    }
    ok &= cudaSetDevice(previous) == cudaSuccess;
    return ok;
}

extern "C" bool fastllm_moe_cuda_cache_stats(int device, uint64_t *values, bool reset) {
    if (!values || device < 0) return false;
    std::fill_n(values, 5, uint64_t(0));
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups()) {
        std::lock_guard<std::mutex> lock(group->mutex);
        auto it = group->deviceCaches.find(device);
        if (it == group->deviceCaches.end() || !it->second || !it->second->ready) continue;
        const auto &cache = *it->second;
        unsigned long long counts[2] = {};
        ok &= cudaMemcpy(counts, cache.hitCount, sizeof(counts[0]), cudaMemcpyDeviceToHost) == cudaSuccess;
        ok &= cudaMemcpy(counts + 1, cache.totalMissCount, sizeof(counts[1]), cudaMemcpyDeviceToHost) == cudaSuccess;
        values[0] += counts[0]; values[1] += counts[1];
        values[2] += cache.LiveBytes();
        values[3] += cache.LiveCount(); values[4] += group->totalRecords;
        if (reset) {
            ok &= cudaMemset(cache.hitCount, 0, sizeof(counts[0])) == cudaSuccess;
            ok &= cudaMemset(cache.totalMissCount, 0, sizeof(counts[1])) == cudaSuccess;
        }
    }
    ok &= cudaSetDevice(previous) == cudaSuccess;
    return ok;
}

extern "C" bool fastllm_moe_cuda_cache_ep_stats(int device, uint64_t *values) {
    if (!values || device < 0) return false;
    std::fill_n(values, 6, uint64_t(0));
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups()) {
        std::lock_guard<std::mutex> lock(group->mutex);
        if (group->expertDevices.empty()) continue;
        const auto found = group->deviceCaches.find(device);
        if (found == group->deviceCaches.end() || !found->second) continue;
        const auto &cache = *found->second;
        values[0] = std::max(values[0], uint64_t(group->expertDevices.size()));
        values[1] += cache.LiveCount();
        if (cache.frequency) for (size_t key = 0; key < group->totalRecords; ++key)
            values[2] += cache.frequency->Slot(key) >= 0;
        values[3] += cache.LiveBytes();
        values[4] += cache.cooperativeStats[6];
        values[5] += cache.uploadedExpertBytes;
    }
    ok &= cudaSetDevice(previous) == cudaSuccess;
    return ok;
}

extern "C" bool fastllm_moe_cuda_cache_prefill_stats(int device, uint64_t *values) {
    if (!values || device < 0) return false;
    std::fill_n(values, 8, uint64_t(0));
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return false;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::lock_guard<std::mutex> guard(RegistryMutex());
    for (const auto &group : Groups()) {
        std::lock_guard<std::mutex> lock(group->mutex);
        const auto it = group->deviceCaches.find(device);
        if (it == group->deviceCaches.end() || !it->second) continue;
        for (int i = 0; i < 8; ++i) values[i] += it->second->prefillStats[i];
    }
    ok &= cudaSetDevice(previous) == cudaSuccess;
    return ok;
}

__global__ void FastllmFilterExpertParallelRoutesKernel(int32_t *ids, float *scores, int count, int rank, int worldSize) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int e = ids[i];
        if (e >= 0 && e % worldSize == rank) {
            ids[i] = e / worldSize;
        } else {
            // Resident kernels can gather unconditionally. Supply a valid
            // index and zero contribution without renormalizing local scores.
            ids[i] = scores ? 0 : -1;
            if (scores) scores[i] = 0.0f;
        }
    }
}

extern "C" void FastllmCudaFilterExpertParallelRoutes(int32_t *ids, int count, int rank, int worldSize) {
    if (!ids || count <= 0 || worldSize <= 1 || rank < 0 || rank >= worldSize) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    FastllmFilterExpertParallelRoutesKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        ids, nullptr, count, rank, worldSize);
    checkCudaErrors("FastllmCudaFilterExpertParallelRoutes", cudaGetLastError());
}

void FastllmCudaLocalizeExpertRoutes(fastllm::Data &indices, fastllm::Data &scores, int rank, int world) {
    fastllm::AssertInFastLLM(indices.dataType == fastllm::INT32 && scores.dataType == fastllm::FLOAT32 &&
        indices.cudaData && scores.cudaData && scores.Count(0) == indices.Count(0),
        "Invalid CUDA expert-parallel routing tensors.");
    const int n = int(indices.Count(0));
    if (!n) return;
    FastllmFilterExpertParallelRoutesKernel<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        static_cast<int32_t *>(indices.cudaData), static_cast<float *>(scores.cudaData), n, rank, world);
    checkCudaErrors("FastllmCudaLocalizeExpertRoutes", cudaGetLastError());
}

void *FastllmCudaNativeMoeGraphOwner(fastllm::Data **weights, int weightsBatch, int rows) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (rows < 1 || rows > std::numeric_limits<int>::max() / kMaxTopK ||
        FastllmCudaGraphIsCapturingFast()) return nullptr;
    int table = -1;
    auto *group = FindHybridGroup(weights, weightsBatch, &table);
    if (!group || !group->cpuDecodeReady || !group->expertDevices.empty() ||
        group->tensorParallelRequested) return nullptr;
    const auto &layout = group->LayerLayout(table);
    // Math kernels use signed 32-bit element offsets. Check that capacity from
    // the actual weight dimensions rather than choosing a scheduling row limit.
    const int width = std::max(layout.hidden, layout.inter);
    if (width <= 0 || rows > std::numeric_limits<int>::max() / kMaxTopK / width / 2) return nullptr;
    const bool supportedGGUF = layout.weightType == fastllm::DATA_GGUF_FORMAT &&
        FastllmCudaV41GGUFSupported(layout.gateGgmlType, layout.downGgmlType) &&
        FastllmCudaV41CanonicalGGUFCacheWorkspaceBytes(layout.hidden, layout.inter) != 0;
    const bool standardFp8 = layout.standardFp8Graph &&
        (layout.weightType == fastllm::FP8_E4M3 || layout.weightType == fastllm::FP8_E4M3_BLOCK_128);
    const bool standardGGUF = rows == 1 && layout.standardFp8Graph &&
        layout.weightType == fastllm::DATA_GGUF_FORMAT && GGUFHybridShape(layout);
    // Standard FP8 and GGUF graphs follow their registered expert placement.
    if (!layout.deepSeekV41 && !standardFp8 && !standardGGUF && Dsv41GpuCacheRequested()) return nullptr;
    const bool standard = standardFp8 || standardGGUF || (group->qwen38FlashNext && !layout.deepSeekV41 && !layout.glm5 &&
        ((layout.weightType == fastllm::NVFP4_BLOCK_16_E4M3 && SupportsNVFP4WideDecode(layout)) ||
         (layout.weightType == fastllm::DATA_GGUF_FORMAT && GGUFHybridShape(layout))));
    if (!standard && (!layout.deepSeekV41 ||
        (layout.weightType != fastllm::NVFP4_BLOCK_32_E8M0 &&
         layout.weightType != fastllm::FP8_E4M3_BLOCK_128 &&
         !(layout.weightType==fastllm::EXL3 && Exl3HybridShape(layout)) && !supportedGGUF))) return nullptr;
    // Preserve the existing readiness fence for non-Qwen models.
    auto *cache = GetDeviceCache(*group, !standard);
    if (!cache || (group->exchange && !cache->frequency)) return nullptr;
    if (layout.deepSeekV41 && Dsv41GpuCacheRequested()) {
        // Pure caches have independent device residency and no host dispatcher.
        // PP placement is still enforced by the layer's local slot partition.
        if (!layout.deepSeekV41 || cache->prefillOwnerCount != 1 ||
            PureV41BatchCapacity(*group, *cache, table, 1) < 1) return nullptr;
    } else if (!NativeMailboxOwnsLayer(*group, *cache, table)) return nullptr;
    // Qwen's native readers acquire published slots individually. Skip the
    // all-upload fence only while that protocol owns this cache.
    if (standard && !CanOverlapNativeAdmissions(*group, *cache)) WaitCacheAdmission(*cache);
    return cache;
#else
    return nullptr;
#endif
}

void FastllmCudaReleaseNativeMoeFullGraph(void *handle) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!handle) return;
    auto *layer = static_cast<NativeMoeMailbox::Layer *>(handle);
    layer->owner->ReleaseFull(layer);
#endif
}

void FastllmCudaPrepareNativeMoeKernelPlan(fastllm::Data **weights, int count, int rows, int topk) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!fastllm::kernels::Enabled() || rows < 2 || topk < 1 || topk > kMaxTopK ||
        FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive()) return;
    auto *cache = static_cast<DeviceCache *>(FastllmCudaNativeMoeGraphOwner(weights, count, rows));
    int table = -1;
    auto *group = cache ? FindHybridGroup(weights, count, &table) : nullptr;
    if (!group) return;
    const auto &layout = group->LayerLayout(table);
    const int tileRows = layout.deepSeekV41 && Dsv41GpuCacheRequested() ?
        PureV41BatchCapacity(*group, *cache, table, topk) : NativeBatchTileRows(layout, rows);
    if (tileRows < 1) return;
    // Match the compute adapter's launch tiles, including a final partial tile.
    for (int first = 0; first < rows; first += tileRows)
        WarmupMxfp4KernelPlan(layout, *cache, std::min(tileRows, rows - first), topk);
#endif
}

void *FastllmCudaCreateNativeMoeFullGraph(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
        int layer, const void *sharedGraph, void **graph) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!graph) return nullptr;
    *graph = nullptr;
    const std::vector<int> device{FastllmCudaGetDevice()};
    if (FastllmCudaGraphIsCapturingFast() ||
        !PackedCacheRows(input) || !PackedCacheRows(index) || !PackedCacheRows(score) ||
        !input.cudaData || input.dataDevice != fastllm::CUDA ||
        index.dataDevice != fastllm::CUDA || score.dataDevice != fastllm::CUDA ||
        input.dataDeviceIds != device || index.dataDeviceIds != device || score.dataDeviceIds != device ||
        input.multiDeviceData || index.multiDeviceData || score.multiDeviceData || output.multiDeviceData ||
        &output == &input || &output == &index || &output == &score ||
        input.dims[0] < 1 || input.dims[0] > std::numeric_limits<int>::max() / kMaxTopK ||
        (input.dataType != fastllm::BFLOAT16 && input.dataType != fastllm::FLOAT16 && input.dataType != fastllm::FLOAT32) ||
        index.dims[0] != input.dims[0] || index.dataType != fastllm::INT32 ||
        score.dims != index.dims || score.dataType != fastllm::FLOAT32 ||
        !index.cudaData || !score.cudaData ||
        index.dims.back() < 1 || index.dims.back() > kMaxTopK) return nullptr;
    auto *cache = static_cast<DeviceCache *>(FastllmCudaNativeMoeGraphOwner(weights, weightsBatch, input.dims[0]));
    if (!cache) return nullptr;
    int table = -1;
    auto *group = FindHybridGroup(weights, weightsBatch, &table);
    if (group && group->LayerLayout(table).weightType==fastllm::EXL3 && index.dims.back()>8) return nullptr;
    const bool pure = group && group->layout.deepSeekV41 && Dsv41GpuCacheRequested();
    if (!group || (!pure && !cache->frequency) || input.dims[1] != group->LayerLayout(table).hidden ||
        (group->layout.deepSeekV41 && input.dataType != fastllm::BFLOAT16)) return nullptr;
    if (!cache->nativeMailbox) cache->nativeMailbox = std::make_shared<NativeMoeMailbox>(*group, *cache);
    auto *handle = pure ? cache->nativeMailbox->CreatePureFull(table, input, index, score, output,
        layer, reinterpret_cast<cudaGraph_t>(const_cast<void *>(sharedGraph))) :
        cache->nativeMailbox->CreateFull(table, input, index, score, output,
        weights, weightsBatch, layer, reinterpret_cast<cudaGraph_t>(const_cast<void *>(sharedGraph)));
    if (handle) *graph = handle->fullGraph;
    return handle;
#else
    return nullptr;
#endif
}

bool FastllmCudaLaunchNativeMoeFullGraph(void *exec, void *const *handles, int count, bool timed) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!handles || count <= 0 || !handles[0]) return false;
    auto *first = static_cast<NativeMoeMailbox::Layer *>(handles[0]);
    return first->owner->LaunchFull(exec, handles, count, timed);
#else
    return false;
#endif
}

bool FastllmCudaCreateNativeMoeReplayGraph(void *graph, void *const *handles, int count, void **exec) {
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (!graph || !exec || !handles || count <= 0 || !handles[0]) return false;
    *exec = nullptr;
    auto *first = static_cast<NativeMoeMailbox::Layer *>(handles[0]);
    return first->owner->CreateReplay(reinterpret_cast<cudaGraph_t>(graph), handles, count, exec);
#else
    return false;
#endif
}

#ifndef USE_ROCM
#include "fastllm-nvfp4-split.cuh"
#include "fastllm-host-nvfp4-graph.cuh"
#endif
