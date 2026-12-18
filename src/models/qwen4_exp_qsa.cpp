#include "qwen4_exp_execution.h"
#include "utils.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_graph.h"
#include "models/qwen4_paged_cache.h"
#include "devices/cpu/alivethreadpool.h"
#ifdef USE_CUDA
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "fastllm-cuda.cuh"
#include "utils/cuda_cache_budget.h"
#include "moe_cache_config.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace fastllm {
#ifdef USE_CUDA
    // Optional KV allocations must leave both the configured reserve and
    // the normal runtime headroom available to the rest of the model.
    int64_t Qwen4KvAvailableBytes(int device) {
        uint64_t free = 0, total = 0;
        if (!FastllmCudaGetMemoryInfo(device, free, total)) return 0;
        uint64_t reserve = 0;
        GetMoeCudaCacheReserve(device, reserve);
        const int64_t available = int64_t(free) - int64_t(std::max(reserve,
            uint64_t(total * (1.0 - std::clamp(GetGpuMemRatio(), 0.f, 1.f)))));
        return available - CudaCacheRuntimeHeadroom(total, available);
    }

    std::shared_ptr<CudaWorkspace> Qwen4ExpModel::ServingCache::KvPrefillWorkspace(const Data &key) {
        if (key.dataDeviceIds.size() != 1) return nullptr;
        std::lock_guard<std::mutex> lock(qsaMutex);
        auto it = kvPrefillWorkspaces.find(key.dataDeviceIds.front());
        return it == kvPrefillWorkspaces.end() ? nullptr : it->second.workspace;
    }

    void Qwen4KvPrefetch::Start(const Data &key, int rows, const std::shared_ptr<CudaWorkspace> &arena) {
        auto *storage = Qwen4GetKvMem(key);
        if (!storage || key.dims.size() != 3 || !storage->CanStageAppend(key.dims[1], rows)) return;
        page = std::max(1, GetPageLen());
        previous = key.dims[1];
        length = previous + rows;
        const int64_t padded = (int64_t(length) + page - 1) / page * page;
        plane = GetDataBytes(key.dataType, padded, storage->heads * storage->dim);
        if (plane > arena->Capacity() / 2) return;
        lease = arena->Allocate(2 * plane);
        if (!lease) return;
        workspace = arena;
        stream = FastllmCudaAcquireLowPriorityStream(arena->Device());
        if (!stream) return;
        owner = key.kvMemCache;
        event = FastllmCudaEventCreate();
        FastllmCudaEventRecordCurrentThread(event);
        FastllmCudaStreamWaitEvent(stream, event);
        const bool copied = storage->StagePrefix(lease, static_cast<uint8_t *>(lease) + plane, previous, stream);
        FastllmCudaEventRecord(event, stream);
        AssertInFastLLM(copied, "Qwen4 KV prefetch failed.");
    }

    void Qwen4KvPrefetch::Wait() {
        if (!stream) return;
        FastllmCudaCurrentThreadStreamWaitEvent(event);
        FastllmCudaReleaseLowPriorityStream(workspace->Device(), stream);
        stream = nullptr;
    }

    Qwen4KvPrefetch::~Qwen4KvPrefetch() {
        if (!lease) return;
        Qwen4CudaDeviceGuard guard({workspace->Device()});
        Wait();
        if (event) FastllmCudaEventDestroy(event);
        workspace->FreeAfterStream(lease, nullptr, true);
    }

    static void *Qwen4PrefillValueTail(size_t bytes) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
        return nullptr;
#else
        const int arch = FastllmCudaRuntimeArch();
        if (arch != 70 && arch < 75) return nullptr;
        size_t capacity = 0;
        void *arena = FastllmCudaTryGetFlashInferFloatWorkspace(&capacity);
        return qwen4::QsaValueTail(arena, capacity, bytes);
#endif
    }

    // Workspace planning and both prefill entry points must agree on whether
    // sparse attention can address the resident slots directly.
    static bool Qwen4CanUsePrefillSlots(int resident, int headDim) {
        return resident >= Qwen4KvMem::minPrefillResident && headDim == 256 && FastllmCudaRuntimeArch() >= 75;
    }

    void Qwen4ExpModel::ReserveKvMemPrefill(int device, int tokens) {
        if (tokens <= kvMemConfig.residentTokens || kvCacheDataType == FP4_E2M1) return;
        const int page = std::max(1, GetPageLen());
        const int64_t rows = ((int64_t)tokens + page - 1) / page * page;
        Qwen4CudaDeviceGuard deviceGuard({device});
        // Sparse prefill resolves the resident page table directly. There is
        // no contiguous copy to prefetch or keep alongside the QSA indices.
        if (Qwen4CanUsePrefillSlots(kvMemConfig.residentTokens, head_dim)) return;
        const auto stagingBytes = [&](int64_t count) {
            const size_t plane = GetDataBytes(kvCacheDataType, count, num_key_value_heads * head_dim);
            const size_t required = Qwen4PrefillValueTail(plane) ? plane : 2 * plane;
            return (required + 255) & ~size_t(255);
        };
        const size_t bytes = stagingBytes(rows);
        const size_t minimum = rows > Qwen4KvMem::stageTokens ? stagingBytes(Qwen4KvMem::stageTokens) : bytes;
        std::unique_lock<std::mutex> guard(servingCache->qsaMutex);
        auto &slot = servingCache->kvPrefillWorkspaces[device];
        if (slot.requested == bytes || (slot.workspace && slot.workspace->Capacity() >= bytes)) return;
        if (slot.resizing || slot.workspace.use_count() > 1) return;
        // CUDA allocation/free may wait for another TP rank using qsaMutex.
        // Release the old buffer first to avoid a second layer at peak usage.
        auto workspace = std::move(slot.workspace);
        slot.resizing = true;
        slot.requested = bytes;
        guard.unlock();
        workspace.reset();
        try {
            size_t target = minimum;
            if (bytes > minimum) {
                // Staging is optional. Leave space for the compressed index, the
                // serving workspace and hot KV of other admitted requests.
                const int64_t pool = KvMemPoolTokens(kvMemConfig);
                int64_t layers = 1;  // Include the optional MTP layer.
                for (int i = 0; i < block_cnt; ++i) layers += !IsLinearAttentionLayer(i);
                const int64_t index = layers * ((pool + indexerCompressRatio - 1) / indexerCompressRatio) *
                    indexerHeadDim * sizeof(float);
                const int64_t hot = maxBatch > 1 ? 2 * layers * GetDataBytes(kvCacheDataType,
                    std::min<int64_t>(pool, int64_t(maxBatch) * kvMemConfig.residentTokens),
                    num_key_value_heads * head_dim) : 0;
                if (Qwen4KvAvailableBytes(device) >= int64_t(bytes) + index + hot)
                    target = bytes;
            }
            workspace = std::make_shared<CudaWorkspace>(device, target, minimum);
        } catch (const CudaWorkspaceExhausted &) {
            // The current live prefix may still fit in the eager allocator.
        }
        guard.lock();
        slot.workspace = std::move(workspace);
        slot.resizing = false;
    }
#endif

    namespace {
        constexpr int kQwen4SparsePrefillMinContext = 2048;

#ifdef USE_CUDA
        // QSA stores hot and host-backed FP16/E4M3 rows in token-major order.
        // Present those rows to the same paged prefill kernels as device KV.
        struct Qwen4TieredPrefillView {
            PagedCacheManager pools[2];
            Data kv[2];
            std::shared_ptr<CudaWorkspace> workspace;
            void *lease = nullptr;
            bool borrowsFlash = false;
            Qwen4KvMem *tileSource = nullptr;
            Data rowTable{INT32};

            // Lease the entire per-device slot when sharing the attention
            // arena. Prefer a single contiguous transfer per plane. Only
            // degrade to per-tile gathers when the full prefix cannot fit.
            void TryStage(Qwen4KvMem &storage, DataType type, int64_t rows, bool sparse) {
                if (!workspace) return;
                const bool large = rows > Qwen4KvMem::stageTokens;
                const int width = storage.heads * storage.dim;
                size_t bytes = GetDataBytes(type, rows, width);
                void *tail = large && sparse ? Qwen4PrefillValueTail(2 * bytes) : nullptr;
                const bool both = tail != nullptr;
                if (sparse && !both) tail = Qwen4PrefillValueTail(bytes);
                const bool tiled = !both && bytes > workspace->Capacity() / (tail ? 1 : 2);
                if (tiled) {
                    if (!large || !sparse) return;
                    bytes = GetDataBytes(type, Qwen4KvMem::stageTokens, width);
                    tail = Qwen4PrefillValueTail(bytes);
                    if (bytes > workspace->Capacity() / (tail ? 1 : 2)) return;
                }
                lease = workspace->Allocate(tail ? workspace->Capacity() : 2 * bytes);
                if (!lease) return;
                pools[0].cudaData = both ? static_cast<uint8_t *>(tail) + bytes : lease;
                pools[1].cudaData = tail ? tail : static_cast<uint8_t *>(lease) + bytes;
                pools[0].cudaDataBorrowed = pools[1].cudaDataBorrowed = true;
                borrowsFlash = tail != nullptr;
                if (tiled) tileSource = &storage;
            }

            void Bind(Qwen4KvMem &storage, const Data &source, bool sparse = false,
                      Qwen4KvPrefetch *prefetch = nullptr) {
                Qwen4CudaDeviceGuard guard(source.dataDeviceIds);
                int pageLen = prefetch ? prefetch->page : std::max(1, GetPageLen());
                const int length = prefetch ? prefetch->length : source.dims[1];
                int pages = (length - 1) / pageLen + 1;
                const bool hot = storage.HasResidentPrefix(length) &&
                                 pages * int64_t(pageLen) <= storage.resident;
                const int64_t rows = int64_t(pages) * pageLen;
                // Capture retires the contiguous-prefix shortcut even when all
                // selected pages are resident. Reuse the live slot table on a
                // suffix too, including turns without a prefill staging lease.
                const bool refill = !hot && !prefetch && sparse &&
                    Qwen4CanUsePrefillSlots(storage.resident, source.dims[2]);
                if (refill) {
                    tileSource = &storage;
                    pools[0].cudaData = storage.deviceKey;
                    pools[1].cudaData = storage.deviceValue;
                    pools[0].cudaDataBorrowed = pools[1].cudaDataBorrowed = true;
                } else if (prefetch) {
                    pools[0].cudaData = prefetch->lease;
                    pools[1].cudaData = static_cast<uint8_t *>(prefetch->lease) + prefetch->plane;
                    pools[0].cudaDataBorrowed = pools[1].cudaDataBorrowed = true;
                } else if (!hot) TryStage(storage, source.dataType, rows, sparse);
                int allocatedPages = pages;
                bool staged = lease != nullptr || prefetch;
                if (refill) {
                    pageLen = Qwen4KvMem::pageTokens;
                    allocatedPages = storage.resident / pageLen;
                } else if (tileSource) {
                    pageLen = 1;
                    allocatedPages = Qwen4KvMem::stageTokens;
                    rowTable.dataDevice = CUDA;
                    rowTable.dataDeviceIds = source.dataDeviceIds;
                    rowTable.Resize({storage.capacity});
                    rowTable.Allocate(false);
                } else if (!hot && !staged && rows <= Qwen4KvMem::stageTokens) {
                    const int step = std::max(1, 32768 / pageLen);
                    allocatedPages = std::min((storage.capacity - 1) / pageLen + 1,
                                              (pages - 1) / step * step + step);
                    const size_t bytes = GetDataBytes(source.dataType, uint64_t(allocatedPages) * pageLen,
                                                      storage.heads * storage.dim);
                    staged = true;
                    for (auto &pool : pools) {
                        pool.dataDevice = CUDA;
                        pool.dataDeviceIds = source.dataDeviceIds;
                        const auto result = FastllmCudaTryMalloc(&pool.cudaData, bytes);
                        if (result == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) { staged = false; break; }
                        AssertInFastLLM(result == FASTLLM_CUDA_TRY_MALLOC_SUCCESS, "Qwen4 prefill workspace allocation failed.");
                    }
                    if (!staged) for (auto &pool : pools) pool.FreeSpace();
                }
                if (!hot && !staged && !refill) {
                    // Mapped fallback must not address beyond the final page.
                    if (rows > storage.capacity) pageLen = std::gcd(pageLen, storage.capacity);
                    allocatedPages = pages = (length - 1) / pageLen + 1;
                }
                for (int i = 0; i < 2; ++i) {
                    auto &pool = pools[i];
                    pool.dataType = source.dataType;
                    pool.UpdateUnitSize();
                    pool.dataDevice = CUDA;
                    pool.dataDeviceIds = source.dataDeviceIds;
                    pool.pageLen = pageLen;
                    pool.maxPages = allocatedPages;
                    pool.Resize({allocatedPages, pageLen, storage.heads, storage.dim});
                    if (!staged && !refill) {
                        pool.cudaData = hot ? (i == 0 ? storage.deviceKey : storage.deviceValue)
                                            : (i == 0 ? storage.mappedKey : storage.mappedValue);
                        pool.cudaDataBorrowed = true;
                    }
                    auto &view = kv[i];
                    Qwen4AttachPagedCache(pool, view, refill ? storage.pageSlots :
                                          (i == 0 ? rowTable.cudaData : kv[0].cudaData));
                    view.Resize({storage.heads, length, storage.dim});
                    if (tileSource) continue;  // Each tile builds its own device table.
                    view.pageIndex.resize(pages);
                    std::iota(view.pageIndex.begin(), view.pageIndex.end(), 0);
                    view.lastPageLen = length - (pages - 1) * pageLen;
                    if (i == 0) Qwen4UpdatePageTable(view);
                }
                if (staged && !tileSource && !prefetch)
                    AssertInFastLLM(storage.StagePrefix(pools[0].cudaData, pools[1].cudaData, length),
                                    "Qwen4 KVMem prefill staging failed.");
            }

            ~Qwen4TieredPrefillView() {
                // The page IDs describe borrowed rows, without a page lease.
                for (auto &view : kv) view.pageIndex.clear();
                if (lease) {
                    Qwen4CudaDeviceGuard guard({workspace->Device()});
                    workspace->FreeAfterStream(lease, nullptr, true);
                }
            }
        };
#endif

        class Qwen4RangeTask final : public MultiThreadBaseOp {
        public:
            Qwen4RangeTask(int start, int end,
                           const std::function<void(int, int)> &function)
                : start(start), end(end), function(function) {}

            void Run() override {
                function(start, end);
            }

        private:
            int start;
            int end;
            std::function<void(int, int)> function;
        };

        void Qwen4ParallelFor(int count,
                              const std::function<void(int, int)> &function) {
            if (count <= 0) {
                return;
            }
            // The process-wide CPU pool has one producer. Independent TP
            // workers must not overwrite one another's fallback tasks.
            if (qwen4ThreadTpExecution) {
                function(0, count);
                return;
            }
            AliveThreadPool *pool = GetAlivePool();
            const int firstThread = pool->curActivateThreadInterval.first;
            const int availableThreads = std::max(
                1, pool->curActivateThreadInterval.second - firstThread);
            const int threadCount = std::min(count, availableThreads);
            if (threadCount == 1) {
                function(0, count);
                return;
            }

            std::vector<Qwen4RangeTask*> tasks;
            tasks.reserve(threadCount);
            for (int thread = 0; thread < threadCount; thread++) {
                const int start = (int)((int64_t)count * thread / threadCount);
                const int end = (int)((int64_t)count * (thread + 1) /
                                      threadCount);
                tasks.push_back(new Qwen4RangeTask(start, end, function));
                pool->PushOp(firstThread + thread, tasks.back());
            }
            for (int thread = 0; thread < threadCount; thread++) {
                pool->Wait(firstThread + thread);
                delete tasks[thread];
            }
        }
    }

    std::shared_ptr<Qwen4ExpModel::QsaHostMirrorTransfer> &
    Qwen4ExpModel::GetQsaHostMirror(RequestState &state, int layer) {
        auto &mirror = state.indexerHostMirrorTransfers[layer];
        if (!mirror && servingCache) {
            std::lock_guard<std::mutex> guard(servingCache->qsaMutex);
            auto &spares = servingCache->qsaHostMirrors;
            const auto found = spares.find(layer);
            if (found != spares.end()) {
                mirror = std::move(found->second);
                spares.erase(found);
            } else {
                auto &extras = servingCache->qsaHostMirrorExtras;
                const auto ef = extras.find(layer);
                if (ef != extras.end() && !ef->second.empty()) {
                    mirror = std::move(ef->second.back());
                    ef->second.pop_back();
                }
            }
        }
        if (!mirror) mirror = std::make_shared<QsaHostMirrorTransfer>(kvMemConfig.enabled);
        return mirror;
    }

#ifdef USE_CUDA
    void Qwen4ExpModel::RecycleQsaHostMirrors(const Data *key) {
        if (!servingCache) return;
        const auto state = requestStates.find(key);
        if (state == requestStates.end()) return;
        Qwen4CudaDeviceGuard deviceGuard;
        // A single KVMem slot already retains this allocation across requests.
        // Switching to device-only pages can park it in the same one-entry pool.
        const int mirrorMaxReuseRows = kvMemConfig.enabled && maxBatch == 1 && state->second.servingSlot
            ? Qwen4RoundUpCacheCapacity(kvMemConfig.maxTokens + KvMemLookahead(), 4096)
            : std::min(std::max(kQwen4DenseCacheMaxGrowth, 65536),
                       Qwen4RoundUpCacheCapacity(std::max(1, max_positions), 4096));
        for (auto &item : state->second.indexerHostMirrorTransfers) {
            auto &mirror = item.second;
            if (!mirror || mirror.use_count() != 1 || !mirror->CanReuse(mirrorMaxReuseRows)) continue;
            // Rollback waits for this mirror's producer, including writes
            // issued by another worker. Do not hold the pool lock while waiting.
            mirror->Rollback(0);
            constexpr int maxMirrorPool = 255;
            const size_t extraLimit = maxBatch > 1
                ? size_t(std::min(maxMirrorPool, maxBatch - 1)) : 0;
            std::lock_guard<std::mutex> guard(servingCache->qsaMutex);
            if (!servingCache->qsaHostMirrors.count(item.first)) {
                servingCache->qsaHostMirrors.emplace(item.first, std::move(mirror));
            } else if (extraLimit > 0) {
                auto &vec = servingCache->qsaHostMirrorExtras[item.first];
                if (vec.size() < extraLimit) vec.push_back(std::move(mirror));
            }
        }
    }
#endif

    void Qwen4ExpModel::MaterializeQsaHostHistory(
            int layer, int length, RequestState &state) {
        AssertInFastLLM(
            length >= 0 && this->indexerCompressRatio > 0,
            "Qwen4-Exp QSA host history received an invalid length.");
        std::vector<float> &rawKeys = state.indexerRawKeys[layer];
        std::vector<float> &positions = state.indexerPositions[layer];
        const size_t fullRawCount =
            (size_t)length * this->indexerHeadDim;
        const auto hasFullPositions = [&]() {
            return positions.size() == (size_t)length ||
                positions.size() == (size_t)length * 3;
        };
        if (rawKeys.size() == fullRawCount && hasFullPositions()) {
            return;
        }
#ifdef USE_CUDA
        const auto transfer =
            state.indexerHostMirrorTransfers.find(layer);
        if (transfer != state.indexerHostMirrorTransfers.end() &&
            transfer->second != nullptr) {
            transfer->second->Materialize(rawKeys, positions);
        }
#endif
        if (rawKeys.size() == fullRawCount && hasFullPositions()) {
            return;
        }

        const int tailCount = length % this->indexerCompressRatio;
        const int completedLength = length - tailCount;
        AssertInFastLLM(
            rawKeys.size() ==
                    (size_t)completedLength * this->indexerHeadDim &&
                positions.size() == (size_t)completedLength &&
                tailCount > 0,
            "Qwen4-Exp QSA host history is missing completed rows.");
        const auto tailKeys = state.indexerTailKeyTensors.find(layer);
        const auto tailPositions =
            state.indexerTailPositionTensors.find(layer);
        AssertInFastLLM(
            tailKeys != state.indexerTailKeyTensors.end() &&
                tailKeys->second != nullptr &&
                tailKeys->second->dataType == DataType::FLOAT32 &&
                tailKeys->second->dims ==
                    std::vector<int>({tailCount,
                                      this->indexerHeadDim}) &&
                tailPositions !=
                    state.indexerTailPositionTensors.end() &&
                tailPositions->second != nullptr &&
                tailPositions->second->dataType == DataType::FLOAT32 &&
                tailPositions->second->dims ==
                    std::vector<int>({tailCount}),
            "Qwen4-Exp QSA device tail cannot restore its host history.");

        Data rawTail, positionTail;
#ifdef USE_CUDA
        if (tailKeys->second->dataDevice == DataDevice::CUDA) {
            Qwen4BorrowCudaStorage(rawTail, *tailKeys->second);
        } else
#endif
        {
            rawTail.CopyFrom(*tailKeys->second);
        }
#ifdef USE_CUDA
        if (tailPositions->second->dataDevice == DataDevice::CUDA) {
            Qwen4BorrowCudaStorage(positionTail,
                                   *tailPositions->second);
        } else
#endif
        {
            positionTail.CopyFrom(*tailPositions->second);
        }
        rawTail.ToDevice(DataDevice::CPU);
        positionTail.ToDevice(DataDevice::CPU);
        const float *rawValues =
            reinterpret_cast<const float *>(rawTail.cpuData);
        const float *positionValues =
            reinterpret_cast<const float *>(positionTail.cpuData);
        rawKeys.insert(
            rawKeys.end(), rawValues,
            rawValues + (size_t)tailCount * this->indexerHeadDim);
        positions.insert(positions.end(), positionValues,
                         positionValues + tailCount);
    }

    void Qwen4ExpModel::BuildQSAMask(int layer,
                                      const std::string &attentionPrefix,
                                      const Data &input,
                                      const Data &baseMask,
                                      const Data &positionIds,
                                      int previousLength,
                                      bool deviceCompatibleMask,
                                      RequestState &state,
                                      Data &qsaMask,
                                      Data &qsaIndices,
                                      Data *rawKeyCapture,
                                      bool fixedCausalWidth,
                                      const Data *preprojectedIndexQk) {
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        AssertInFastLLM(batch == 1 && sequence > 0,
                        "Qwen4-Exp QSA currently expects one non-empty request.");

        const std::string indexer = attentionPrefix + "indexer.";
        Data typedInput, projected, query, currentRawKeys;
        if (preprojectedIndexQk && preprojectedIndexQk->cudaData) {
            projected.FakeFrom(*preprojectedIndexQk, 0);
            projected.Resize(preprojectedIndexQk->dims);
        } else {
            Qwen4AttentionInput(input, typedInput, this->dataType);
            Linear(typedInput,
                   this->weight[indexer + "index_qk_proj.weight"],
                   Data(), projected);
        }
        const int queryColumns =
            this->indexerHeads * this->indexerHeadDim;
        Data &indexNorm = this->weight[indexer + "q_layernorm.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
        bool prepared = false;
        if (projected.dataDevice == DataDevice::CUDA && sequence > 1 && this->indexerKvHeads == 1) {
            Qwen4CudaDeviceGuard guard(projected.dataDeviceIds);
            prepared = qwen4::TryPrepareIndexer(projected, indexNorm, positionIds,
                this->indexerHeads, this->indexerHeadDim, this->rotary_dim,
                this->rms_norm_eps, this->rope_base, query, currentRawKeys);
        }
        if (!prepared)
#endif
        {
            Split(projected, -1, 0, queryColumns, query);
            Split(projected, -1, queryColumns,
                  queryColumns +
                      this->indexerKvHeads * this->indexerHeadDim,
                  currentRawKeys);
            query.Reshape({batch, sequence, this->indexerHeads,
                           this->indexerHeadDim});
            currentRawKeys.Reshape(
                {batch, sequence, this->indexerHeadDim});
            RMSNorm(query, indexNorm,
                    this->rms_norm_eps, query);
            ApplyTextRotary(query, positionIds);
        }

        qsaIndices = Data();
        const int keyLength = previousLength + sequence;
        const int completeKeyBlocks = keyLength /
                                      this->indexerCompressRatio;

        // Preserve the raw history needed by the generic mask path: completed
        // groups are mirrored asynchronously and the unfinished group stays
        // in the device tail. Arbitrary visible-token regrouping cannot be
        // reconstructed from compressed block keys alone.
        std::vector<float> &rawKeyCache = state.indexerRawKeys[layer];
        std::vector<float> &positionCache = state.indexerPositions[layer];
        std::vector<float> &blockKeys = state.indexerBlockKeys[layer];
        auto normIt = this->qsaKeyNormValues.find(layer);
        AssertInFastLLM(normIt != this->qsaKeyNormValues.end() &&
                        normIt->second.size() ==
                            (size_t)this->indexerHeadDim,
                        "Qwen4-Exp QSA key norm host cache is unavailable.");
        const float *keyNorm = normIt->second.data();
        AssertInFastLLM(this->rotary_dim > 0 && this->rotary_dim % 2 == 0 &&
                        this->rotary_dim <= this->indexerHeadDim,
                        "Qwen4-Exp QSA received invalid rotary dimensions.");
        auto rotaryAngle = [&](int position, int column) {
            const float inverse = (float)(1.0 / ::pow((double)this->rope_base,
                (double)((float)(2 * column) / this->rotary_dim)));
            return (float)position * inverse;
        };
        const int rotaryHalf = this->rotary_dim / 2;

        auto updateHostBlockCache = [&](int hostKeyLength) {
            const int hostCompleteKeyBlocks =
                hostKeyLength / this->indexerCompressRatio;
            const bool mropePositions =
                positionCache.size() == (size_t)hostKeyLength * 3;
            AssertInFastLLM(
                rawKeyCache.size() ==
                        (size_t)hostKeyLength * this->indexerHeadDim &&
                    (positionCache.size() == (size_t)hostKeyLength ||
                     mropePositions),
                "Qwen4-Exp QSA host mirror is inconsistent with the attention cache.");
            AssertInFastLLM(
                blockKeys.size() % this->indexerHeadDim == 0,
                "Qwen4-Exp compressed QSA cache has an invalid shape.");
            const int cachedBlocks = (int)(blockKeys.size() /
                                           this->indexerHeadDim);
            AssertInFastLLM(
                cachedBlocks <= hostCompleteKeyBlocks,
                "Qwen4-Exp compressed QSA cache is ahead of raw keys.");
            blockKeys.resize((size_t)hostCompleteKeyBlocks *
                             this->indexerHeadDim);
            Qwen4ParallelFor(hostCompleteKeyBlocks - cachedBlocks,
                             [&](int start, int end) {
                std::vector<float> pooled(this->indexerHeadDim);
                for (int relative = start; relative < end; relative++) {
                    const int block = cachedBlocks + relative;
                    std::fill(pooled.begin(), pooled.end(), 0.0f);
                    const int groupStart =
                        block * this->indexerCompressRatio;
                    for (int member = 0;
                         member < this->indexerCompressRatio; member++) {
                        const float *source = rawKeyCache.data() +
                            (size_t)(groupStart + member) *
                                this->indexerHeadDim;
                        for (int column = 0;
                             column < this->indexerHeadDim; column++) {
                            pooled[column] += source[column];
                        }
                    }
                    float squareSum = 0.0f;
                    for (float value : pooled) {
                        const float averaged = value /
                            (float)this->indexerCompressRatio;
                        squareSum += averaged * averaged;
                    }
                    const float inverseRms = 1.0f / std::sqrt(
                        squareSum / this->indexerHeadDim +
                        this->rms_norm_eps);
                    for (int column = 0;
                         column < this->indexerHeadDim; column++) {
                        pooled[column] = pooled[column] /
                            (float)this->indexerCompressRatio * inverseRms *
                            keyNorm[column];
                    }
                    float *destination = blockKeys.data() +
                        (size_t)block * this->indexerHeadDim;
                    std::copy(pooled.begin(), pooled.end(), destination);
                    for (int column = 0; column < rotaryHalf; column++) {
                        int positionAxis = 0;
                        if (mropePositions && column % 3 == 1 &&
                            column < this->mropeSections[1] * 3) {
                            positionAxis = 1;
                        } else if (mropePositions && column % 3 == 2 &&
                                   column < this->mropeSections[2] * 3) {
                            positionAxis = 2;
                        }
                        const int position = (int)(
                            positionCache[mropePositions
                                ? (size_t)groupStart * 3 + positionAxis
                                : (size_t)groupStart] + 0.01f);
                        AssertInFastLLM(position >= 0, "Qwen4-Exp QSA received a negative position.");
                        const float angle = rotaryAngle(position, column);
                        const float sine = ::sin(angle);
                        const float cosine = ::cos(angle);
                        destination[column] =
                            pooled[column] * cosine -
                            pooled[column + rotaryHalf] * sine;
                        destination[column + rotaryHalf] =
                            pooled[column + rotaryHalf] * cosine +
                            pooled[column] * sine;
                    }
                }
            });
        };

        // The ordinary single-request CUDA path keeps QSA construction on
        // the execution device. Only the incomplete compression group is
        // retained there as raw keys; completed groups are pooled, normalized
        // and rotated immediately. A pinned host mirror preserves the raw
        // fallback history without synchronizing between attention layers.
        auto existingIndex = state.indexerBlockKeyTensors.find(layer);
        const bool paged = existingIndex != state.indexerBlockKeyTensors.end() && existingIndex->second &&
            Qwen4IsPagedIndex(*existingIndex->second);
        // Causal serving keeps completed, rotated groups and the unfinished
        // tail, including all three position axes for media requests.
        const bool directIndex = paged || UsesDirectKvMemIndex(state);
        const int axes = directIndex && state.UsesMediaPositions() ? 3 : 1;
        const bool useDeviceQsa =
            deviceCompatibleMask &&
            query.dataDevice == DataDevice::CUDA &&
            currentRawKeys.dataDevice == DataDevice::CUDA &&
            positionIds.dataDevice == DataDevice::CUDA &&
            (directIndex || (!state.hasMultimodalInput && !(previousLength > 0 &&
              positionCache.size() == (size_t)previousLength * 3) &&
            !(positionIds.dims.size() == 2 && positionIds.dims[0] == 3)));
        if (useDeviceQsa) {
            const int ratio = this->indexerCompressRatio;
            AssertInFastLLM(ratio > 0,
                            "Qwen4-Exp QSA compression ratio must be positive.");
            const int oldTailCount = previousLength % ratio;
            const int cachedBlocks = previousLength / ratio;
#ifdef USE_CUDA
            std::shared_ptr<QsaHostMirrorTransfer> hostTransfer;
            if (!directIndex) {
                hostTransfer = GetQsaHostMirror(state, layer);
                hostTransfer->Prepare(rawKeyCache, positionCache,
                    previousLength - oldTailCount, this->indexerHeadDim);
            }
#endif

            Data currentKeysFloat, currentPositionsFloat;
            ToDataType(currentRawKeys, currentKeysFloat,
                       DataType::FLOAT32);
            currentKeysFloat.Reshape(
                {sequence, this->indexerHeadDim});
            if (rawKeyCapture != nullptr) {
                if (rawKeyCapture->dims.empty() ||
                    rawKeyCapture->dims[0] == 0) {
                    if (rawKeyCapture->dims.empty()) {
                        rawKeyCapture->CopyFrom(currentKeysFloat);
                        const int capacity = std::max(
                            sequence, Qwen4MtpDraftsPerStep() + 1);
                        if (capacity > sequence) {
                            rawKeyCapture->Expansion(
                                {capacity, this->indexerHeadDim});
                        } else {
                            // CatDirect needs capacity metadata when this
                            // buffer is reset to zero rows and reused.
                            rawKeyCapture->expansionDims = rawKeyCapture->dims;
                        }
                        rawKeyCapture->Resize(
                            {sequence, this->indexerHeadDim});
                    } else {
                        CatDirect(
                            *rawKeyCapture, currentKeysFloat, 0);
                    }
                } else {
                    CatDirect(*rawKeyCapture, currentKeysFloat, 0);
                }
            }
            if (positionIds.dataType == DataType::FLOAT32) {
                currentPositionsFloat.FakeFrom(positionIds, 0);
                currentPositionsFloat.Resize(positionIds.dims);
            } else {
                ToDataType(positionIds, currentPositionsFloat,
                           DataType::FLOAT32);
            }
            if (axes == 1) currentPositionsFloat.Reshape({sequence});

            auto sameDevice = [&](const Data &data) {
                if (data.dataDevice != DataDevice::CUDA ||
                    data.cudaData == nullptr) {
                    return false;
                }
                if (data.dataDeviceIds.empty() ||
                    currentKeysFloat.dataDeviceIds.empty()) {
                    return true;
                }
                return data.dataDeviceIds[0] ==
                    currentKeysFloat.dataDeviceIds[0];
            };
            auto reserveFirstAxis = [](Data &data, int capacity) {
                if (data.dims.empty() || capacity <= Qwen4AxisCapacity(data, 0)) {
                    return;
                }
                std::vector<int> expanded = data.dims;
                expanded[0] = capacity;
                data.Expansion(expanded);
            };

            std::shared_ptr<Data> &tailKeys =
                state.indexerTailKeyTensors[layer];
            std::shared_ptr<Data> &tailPositions =
                state.indexerTailPositionTensors[layer];
            std::shared_ptr<Data> &blockCache =
                state.indexerBlockKeyTensors[layer];
#ifdef USE_CUDA
            const int indexTokens = state.kvMemTokens > 0 ? state.kvMemTokens : kvMemConfig.maxTokens;
            if (!paged && !previousLength && kvMemConfig.enabled &&
                indexerHeadDim % 4 == 0 && currentKeysFloat.dataDeviceIds.size() == 1 &&
                !FastllmCudaGraphIsCapturingFast()) {
                const bool warming = autoWarmupRunning.load();
                if (!warming && maxBatch == 1 && servingCache) {
                    auto it = servingCache->kvMemIndices.find(layer);
                    if (it != servingCache->kvMemIndices.end() && sameDevice(*it->second)) {
                        blockCache = it->second;
                        blockCache->Resize({0, indexerHeadDim});
                    }
                }
                if (indexTokens > Qwen4KvMem::deviceIndexTokens) {
                    const int blocks = KvMemIndexBlocks(indexTokens);
                    if (!blockCache || !sameDevice(*blockCache) || Qwen4AxisCapacity(*blockCache, 0) < blocks) {
                        const int device = currentKeysFloat.dataDeviceIds.front();
                        if (!warming) {
                            // MTP reads its index on every proposal. Give it priority on its own device.
                            if (state.mtpState && servingCache && !servingCache->kvMemIndices.count(block_cnt)) {
                                auto it = servingCache->kvMemStorage.find(block_cnt);
                                if (servingCache->kvIndexArena || KvMemIndexOwner(layer, indexTokens) >= 0 ||
                                    (it != servingCache->kvMemStorage.end() && it->second->Device() == device)) {
                                    auto &draft = state.mtpState->attentionState.indexerBlockKeyTensors[block_cnt];
                                    if (!draft) draft = AllocateKvMemIndex(block_cnt, device, indexTokens);
                                }
                            }
                            blockCache = AllocateKvMemIndex(layer, device, indexTokens);
                        } else {
                            blockCache = Qwen4KvMem::CreateIndex(device, blocks, indexerHeadDim);
                        }
                    }
                } else if (blockCache && blockCache->cudaDataBorrowed) {
                    blockCache.reset();
                }
            }
#endif
            const bool validTailKeys = oldTailCount == 0 ||
                (tailKeys != nullptr && sameDevice(*tailKeys) &&
                 tailKeys->dataType == DataType::FLOAT32 &&
                 tailKeys->dims ==
                     std::vector<int>({oldTailCount,
                                       this->indexerHeadDim}));
            const bool validTailPositions = oldTailCount == 0 ||
                (tailPositions != nullptr && sameDevice(*tailPositions) &&
                 tailPositions->dataType == DataType::FLOAT32 &&
                 tailPositions->dims ==
                     (axes == 3 ? std::vector<int>{oldTailCount, 3} : std::vector<int>{oldTailCount}));
            const bool validBlocks = cachedBlocks == 0 ||
                (blockCache != nullptr && sameDevice(*blockCache) &&
                 blockCache->dataType == DataType::FLOAT32 &&
                 blockCache->dims ==
                     std::vector<int>({cachedBlocks,
                                       this->indexerHeadDim}));

            // Device changes and snapshots created by an older runtime can
            // still materialize from the established host representation.
            // Normal CUDA requests never enter this compatibility branch.
            if (!validTailKeys || !validTailPositions || !validBlocks) {
                AssertInFastLLM(!directIndex, "QSA lost its device tail or compressed index.");
                MaterializeQsaHostHistory(
                    layer, previousLength, state);
                updateHostBlockCache(previousLength);
                const auto raw = state.indexerRawKeys.find(layer);
                const auto positions = state.indexerPositions.find(layer);
                const auto blocks = state.indexerBlockKeys.find(layer);
                const size_t expectedRaw = (size_t)previousLength *
                    this->indexerHeadDim;
                const size_t expectedBlocks = (size_t)cachedBlocks *
                    this->indexerHeadDim;
                AssertInFastLLM(
                    raw != state.indexerRawKeys.end() &&
                    raw->second.size() == expectedRaw &&
                    positions != state.indexerPositions.end() &&
                    positions->second.size() == (size_t)previousLength &&
                    blocks != state.indexerBlockKeys.end() &&
                    blocks->second.size() == expectedBlocks,
                    "Qwen4-Exp QSA device cache is inconsistent with the attention cache.");

                if (oldTailCount > 0) {
                    const size_t rawOffset =
                        (size_t)(previousLength - oldTailCount) *
                        this->indexerHeadDim;
                    std::vector<float> rawTail(
                        raw->second.begin() + rawOffset,
                        raw->second.end());
                    std::vector<float> positionTail(
                        positions->second.end() - oldTailCount,
                        positions->second.end());
                    tailKeys = std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({oldTailCount,
                                          this->indexerHeadDim}),
                        rawTail);
                    tailPositions = std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({oldTailCount}),
                        positionTail);
                    tailKeys->ToDevice(
                        DataDevice::CUDA, currentKeysFloat.dataDeviceIds);
                    tailPositions->ToDevice(
                        DataDevice::CUDA, currentKeysFloat.dataDeviceIds);
                } else {
                    tailKeys.reset();
                    tailPositions.reset();
                }
                if (cachedBlocks > 0) {
                    blockCache = std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({cachedBlocks,
                                          this->indexerHeadDim}),
                        blocks->second);
                    blockCache->ToDevice(
                        DataDevice::CUDA, currentKeysFloat.dataDeviceIds);
                } else {
                    blockCache.reset();
                }
            }

            // Prefix snapshots store compact tails. Restore append capacity
            // before either the fused or generic path reuses those tensors.
            // A recycled TP lane can switch between scalar text and T/H/W
            // positions. An empty scalar buffer cannot hold a three-axis tail.
            if (!oldTailCount && tailPositions && !tailPositions->dims.empty() &&
                tailPositions->dims.size() != (axes == 3 ? 2u : 1u))
                tailPositions.reset();
            if (tailKeys != nullptr) reserveFirstAxis(*tailKeys, ratio);
            if (tailPositions != nullptr) reserveFirstAxis(*tailPositions, ratio);

            auto finishDeviceQsa = [&]() {
                const int completeKeyBlocks = keyLength / ratio;
                AssertInFastLLM(
                    completeKeyBlocks == 0 ||
                    (blockCache != nullptr &&
                     blockCache->dims ==
                         std::vector<int>({completeKeyBlocks,
                                           this->indexerHeadDim})),
                    "Qwen4-Exp QSA compressed device cache is incomplete.");

                if (keyLength <= this->indexerBudget) {
                    if (baseMask.dims.empty()) {
                        qsaMask = Data();
                    } else {
                        // CUDA Attention interprets the mask in the Q/K/V
                        // activation type.  MTP builds its compact causal
                        // mask in float32, so cast it before handing it to the
                        // fp16 attention kernel.
                        ToDataType(baseMask, qsaMask, input.dataType);
                    }
                    return;
                }

                const int sparsePrefillMinContext = std::max(
                    this->indexerBudget,
                    kQwen4SparsePrefillMinContext);
                const bool useSparseAttention = sequence == 1 ||
                    (sequence > 1 &&
                     keyLength > sparsePrefillMinContext);
                const int qsaQueryStart = (fixedCausalWidth || sequence > 1)
                    ? previousLength : -1;
                bool shardedSelected = false;
                Data *scoreKeys = blockCache.get();
#ifdef USE_CUDA
                // Long prefill already splits query rows. For short queries
                // only the owner scans the history; each rank keeps its own KV.
                const int owner = !paged && kvMemConfig.enabled && sequence < 64 &&
                    !qwen4IndependentDecode ? KvMemIndexOwner(layer, state.kvMemTokens) : -1;
                if (owner >= 0 && owner != threadTpRank) {
                    const int width = indexerBudget + (qsaQueryStart >= 0 ? ratio - 1 : keyLength % ratio);
                    qsaIndices.dataType = INT32;
                    qsaIndices.UpdateUnitSize();
                    qsaIndices.Resize({sequence, width});
                    qsaIndices.ToDevice(CUDA, query.dataDeviceIds, false);
                    qsaIndices.Allocate(false);
                    shardedSelected = true;
                }
                Data stagedIndex;
                if (!shardedSelected && !paged && kvMemConfig.enabled && sequence >= 32 && blockCache &&
                    blockCache->cudaDataBorrowed && !FastllmCudaGraphIsCapturingFast()) {
                    Qwen4CudaDeviceGuard guard(blockCache->dataDeviceIds);
                    // Selection finishes on this stream before attention borrows
                    // the same arena for V. Decode graphs retain the mapped address.
                    if (void *dst = Qwen4PrefillValueTail(blockCache->GetBytes())) {
                        stagedIndex.FakeFrom(*blockCache, 0);
                        stagedIndex.Resize(blockCache->dims);
                        stagedIndex.cudaData = dst;
                        Qwen4KvMem::StageIndex(*blockCache, dst);
                        scoreKeys = &stagedIndex;
                    }
                }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
                const int tpSize = ThreadTpWorldSize();
                if (tpSize >= 2 && tpSize <= sequence &&
                    sequence >= 64 && qsaQueryStart >= 0 && keyLength / ratio >= this->indexerBudget / ratio &&
                    query.dataDevice == DataDevice::CUDA &&
                    blockCache != nullptr && blockCache->dataDevice == DataDevice::CUDA &&
                    !FastllmCudaGraphIsCapturingFast() &&
                    !qwen4MtpDecodeEquivalentTarget && !qwen4IndependentDecode) {
                    const int selectedK = this->indexerBudget / ratio;
                    // Balance causal work across TP ranks: work(0..m) ~ m*(2*prev + m).
                    std::vector<int> rowStarts(tpSize, 0), rowCounts(tpSize, 0);
                    const double p = (double)qsaQueryStart;
                    const double totalWork = (double)sequence * (2.0 * p + (double)sequence);
                    int prevCut = 0;
                    for (int r = 0; r < tpSize; ++r) {
                        int cut = sequence;
                        if (r + 1 < tpSize) {
                            const double frac = (double)(r + 1) / (double)tpSize;
                            double m = std::sqrt(p * p + frac * totalWork) - p;
                            cut = (int)std::llround(m);
                            if (sequence >= tpSize * 64) {
                                cut = ((cut + 8) / 16) * 16;
                            }
                            cut = std::max(prevCut + 1, std::min(sequence - (tpSize - 1 - r), cut));
                        }
                        rowStarts[r] = prevCut;
                        rowCounts[r] = cut - prevCut;
                        prevCut = cut;
                    }
                    Data selected(DataType::INT32, {sequence, selectedK});
                    Qwen4PrefillTemporaries({&selected});
                    selected.ToDevice(DataDevice::CUDA, query.dataDeviceIds, false);
                    selected.Allocate(false);
                    const bool localOk = FastllmCudaQwen4QSASelectBlocksRange(
                        query, *scoreKeys, selected, keyLength,
                        this->indexerHeads, this->indexerHeadDim,
                        this->indexerBudget, ratio, qsaQueryStart,
                        rowStarts[threadTpRank], rowCounts[threadTpRank]);
                    if (ThreadTpAllTrue(localOk) &&
                        ThreadTpExchangeQsaSlices(selected, rowStarts, rowCounts) &&
                        FastllmCudaQwen4ExpandSelectedBlocks(
                            selected, keyLength, qsaQueryStart, ratio, qsaIndices, nullptr, 0)) {
                        shardedSelected = true;
                    }
                }
#endif
                if (!shardedSelected) {
                    Qwen4QSASelect(
                        query, *scoreKeys, keyLength,
                        this->indexerHeads, this->indexerHeadDim,
                        this->indexerBudget, ratio, qsaIndices,
                        qsaQueryStart);
                }
#ifdef USE_CUDA
                if (owner >= 0) ThreadTpBroadcastFromRank(qsaIndices, owner);
#endif
                if (useSparseAttention) {
                    qsaMask = Data();
                } else {
                    Qwen4QSABuildMask(
                        qsaIndices, input, keyLength, qsaMask);
                    // Data assignment does not release owned storage. The
                    // dense fallback no longer needs these selected indices.
                    qsaIndices.FreeSpace();
                    qsaIndices = Data();
                }
            };

#ifdef USE_CUDA
            if (directIndex) {
                if (!paged) {
                    // The same append kernel addresses a flat KVMem index when
                    // there is no page table. Keep room for padded graph TopK.
                    const int capacity = std::max(indexTokens, indexerBudget);
                    if (!blockCache || Qwen4AxisCapacity(*blockCache, 0) < KvMemIndexBlocks(capacity))
                        blockCache = AllocateKvMemIndex(layer, FastllmCudaGetDevice(), capacity, blockCache);
                    AssertInFastLLM(keyLength / ratio <= Qwen4AxisCapacity(*blockCache, 0),
                                    "Qwen4 KVMem index capacity exceeded.");
                }
                auto prepareTail = [&](std::shared_ptr<Data> &tail, const std::vector<int> &capacity) {
                    if (!tail) tail = std::make_shared<Data>(FLOAT32);
                    if (!tail->cudaData) {
                        tail->dataDevice = CUDA;
                        tail->dataDeviceIds = currentKeysFloat.dataDeviceIds;
                        tail->Expansion(capacity);
                    }
                };
                prepareTail(tailKeys, {ratio, indexerHeadDim});
                prepareTail(tailPositions, axes == 3 ? std::vector<int>{ratio, 3} : std::vector<int>{ratio});
                auto &norm = this->weight[indexer + "k_layernorm.weight"];
                if (!sameDevice(norm)) norm.ToDevice(CUDA, currentKeysFloat.dataDeviceIds);
                AssertInFastLLM(sameDevice(norm) && norm.dataType == FLOAT32 && norm.Count(0) == indexerHeadDim,
                                "Qwen4 direct QSA requires a device FP32 key norm.");
                FastllmCudaQwen4AppendPagedIndex(currentKeysFloat, currentPositionsFloat,
                    norm, previousLength, axes,
                    mropeSections[1], mropeSections[2], rms_norm_eps, rope_base, *tailKeys, *tailPositions, *blockCache);
                const int remaining = keyLength % ratio;
                tailKeys->Resize({remaining, indexerHeadDim});
                tailPositions->Resize(axes == 3 ? std::vector<int>{remaining, 3} : std::vector<int>{remaining});
                blockCache->Resize({keyLength / ratio, indexerHeadDim});
                finishDeviceQsa();
                return;
            }
            // Decode and small verification batches append at most one
            // group. Reuse its tail storage and compress directly when the
            // incoming rows complete it, keeping the exact CUDA arithmetic.
            if (qwen4::CanCompressQsa(sequence, ratio, indexerHeadDim, rotary_dim)) {
                const int device = currentKeysFloat.dataDeviceIds.empty()
                    ? FastllmCudaGetDevice()
                    : currentKeysFloat.dataDeviceIds[0];
                auto allocateCache = [&](std::shared_ptr<Data> &cache,
                                         const std::vector<int> &capacity,
                                         const std::vector<int> &logical) {
                    cache = std::make_shared<Data>();
                    cache->dataType = DataType::FLOAT32;
                    cache->UpdateUnitSize();
                    cache->dataDevice = DataDevice::CUDA;
                    cache->dataDeviceIds = {device};
                    cache->Expansion(capacity);
                    cache->Resize(logical);
                };
                if (oldTailCount == 0 && tailKeys == nullptr) {
                    allocateCache(
                        tailKeys, {ratio, this->indexerHeadDim},
                        {0, this->indexerHeadDim});
                }
                if (oldTailCount == 0 && tailPositions == nullptr) {
                    allocateCache(tailPositions, {ratio}, {0});
                }
                if (cachedBlocks == 0 && blockCache == nullptr) {
                    allocateCache(
                        blockCache, {256, this->indexerHeadDim},
                        {0, this->indexerHeadDim});
                }

                const int completedBlocks = (oldTailCount + sequence) / ratio;
                const int remainingRows = (oldTailCount + sequence) % ratio;
                const int requiredBlocks = cachedBlocks + completedBlocks;
                if (blockCache != nullptr && sameDevice(*blockCache) &&
                    blockCache->dataType == DataType::FLOAT32 &&
                    blockCache->dims.size() == 2 &&
                    blockCache->dims[1] == this->indexerHeadDim &&
                    Qwen4AxisCapacity(*blockCache, 0) < requiredBlocks) {
                    const int capacity =
                        ((requiredBlocks + 255) / 256) * 256;
                    blockCache->Expansion(
                        {capacity, this->indexerHeadDim});
                }

                Data &normWeight =
                    this->weight[indexer + "k_layernorm.weight"];
                const bool canFuse =
                    tailKeys != nullptr && tailPositions != nullptr &&
                    blockCache != nullptr && sameDevice(*tailKeys) &&
                    sameDevice(*tailPositions) && sameDevice(*blockCache) &&
                    sameDevice(normWeight) &&
                    tailKeys->dataType == DataType::FLOAT32 &&
                    tailPositions->dataType == DataType::FLOAT32 &&
                    blockCache->dataType == DataType::FLOAT32 &&
                    normWeight.dataType == DataType::FLOAT32 &&
                    Qwen4AxisCapacity(*tailKeys, 0) >= ratio &&
                    Qwen4AxisCapacity(*tailPositions, 0) >= ratio &&
                    Qwen4AxisCapacity(*blockCache, 0) >= requiredBlocks &&
                    tailKeys->strides.size() == 2 &&
                    tailKeys->strides[0] == this->indexerHeadDim &&
                    blockCache->strides.size() == 2 &&
                    blockCache->strides[0] == this->indexerHeadDim;
                if (canFuse) {
                    // Preserve rows before rotation only when a new partial
                    // group will overwrite them. If no rows remain, the
                    // completed group stays in the tail and can be mirrored
                    // in two contiguous copies after the kernel.
                    int mirroredRows = previousLength - oldTailCount;
                    if (completedBlocks > 0 && remainingRows > 0 && oldTailCount > 0) {
                        Data oldKeys, oldPositions;
                        oldKeys.FakeFrom(*tailKeys, 0);
                        oldKeys.Resize(
                            {oldTailCount, this->indexerHeadDim});
                        oldPositions.FakeFrom(*tailPositions, 0);
                        oldPositions.Resize({oldTailCount});
                        hostTransfer->Queue(
                            oldKeys, oldPositions, mirroredRows,
                            oldTailCount, this->indexerHeadDim);
                        mirroredRows += oldTailCount;
                    }
                    if (completedBlocks > 0 && remainingRows > 0) {
                        const int newRows = ratio - oldTailCount;
                        Data newKeys, newPositions;
                        newKeys.FakeFrom(currentKeysFloat, 0);
                        newKeys.Resize({newRows, this->indexerHeadDim});
                        newPositions.FakeFrom(currentPositionsFloat, 0);
                        newPositions.Resize({newRows});
                        hostTransfer->Queue(
                            newKeys, newPositions, mirroredRows,
                            newRows, this->indexerHeadDim);
                    }

                    const bool fused =
                        FastllmCudaQwen4QSAAppendCompress4(
                            currentKeysFloat, currentPositionsFloat,
                            normWeight, this->rope_base,
                            previousLength, *tailKeys, *tailPositions,
                            *blockCache, this->rms_norm_eps);
                    AssertInFastLLM(
                        fused,
                        "Qwen4-Exp exact QSA compression rejected a validated input.");
                    if (completedBlocks > 0 && remainingRows == 0) {
                        hostTransfer->Queue(
                            *tailKeys, *tailPositions, mirroredRows,
                            ratio, this->indexerHeadDim);
                    }
                    tailKeys->Resize({remainingRows, this->indexerHeadDim});
                    tailPositions->Resize({remainingRows});
                    blockCache->Resize(
                        {requiredBlocks, this->indexerHeadDim});
                    finishDeviceQsa();
                    return;
                }
            }
#endif

            // Most decode steps merely extend the incomplete group. Reuse
            // its small reserved buffer directly; constructing and then
            // splitting a temporary concatenation would add four D2D copies
            // per full-attention layer without producing a compressed row.
            if (oldTailCount + sequence < ratio) {
                if (tailKeys == nullptr) {
                    tailKeys = std::make_shared<Data>();
                    tailKeys->CopyFrom(currentKeysFloat);
                    reserveFirstAxis(*tailKeys, ratio);
                } else {
                    CatDirect(*tailKeys, currentKeysFloat, 0);
                }
                if (tailPositions == nullptr) {
                    tailPositions = std::make_shared<Data>();
                    tailPositions->CopyFrom(currentPositionsFloat);
                    reserveFirstAxis(*tailPositions, ratio);
                } else {
                    CatDirect(*tailPositions,
                              currentPositionsFloat, 0);
                }
                finishDeviceQsa();
                return;
            }

            Data combinedKeysStorage, combinedPositionsStorage;
            Data *combinedKeys = &currentKeysFloat;
            Data *combinedPositions = &currentPositionsFloat;
            if (oldTailCount > 0) {
                Cat(*tailKeys, currentKeysFloat, 0,
                    combinedKeysStorage);
                Cat(*tailPositions, currentPositionsFloat, 0,
                    combinedPositionsStorage);
                combinedKeys = &combinedKeysStorage;
                combinedPositions = &combinedPositionsStorage;
            }

            const int combinedCount = oldTailCount + sequence;
            const int newBlockCount = combinedCount / ratio;
            const int tailCount = combinedCount % ratio;
            if (newBlockCount > 0) {
                Data normalized;
                bool compressed = false;
#ifdef USE_CUDA
                if (sequence > 1 && combinedKeys->dataDevice == DataDevice::CUDA) {
                    Qwen4CudaDeviceGuard guard(combinedKeys->dataDeviceIds);
                    compressed = FastllmCudaQwen4CompressPrefillGroups(*combinedKeys, *combinedPositions,
                        this->weight[indexer + "k_layernorm.weight"], ratio, this->rotary_dim,
                        this->rms_norm_eps, this->rope_base, normalized);
                }
#endif
                if (!compressed) {
                    Data completeKeys;
                    Split(*combinedKeys, 0, 0,
                          newBlockCount * ratio, completeKeys);
                    completeKeys.Reshape(
                        {newBlockCount, ratio, this->indexerHeadDim});

                    Data pooled;
                    Split(completeKeys, 1, 0, 1, pooled);
                    pooled.Reshape(
                        {newBlockCount, this->indexerHeadDim});
                    for (int member = 1; member < ratio; member++) {
                        Data memberKeys;
                        Split(completeKeys, 1, member, member + 1,
                              memberKeys);
                        memberKeys.Reshape(
                            {newBlockCount, this->indexerHeadDim});
                        AddTo(pooled, memberKeys);
                    }

                    Data averaged;
                    Mul(pooled, 1.0f / (float)ratio, averaged);
                    RMSNorm(
                        averaged,
                        this->weight[indexer + "k_layernorm.weight"],
                        this->rms_norm_eps, normalized);

                    Data completePositions;
                    Data firstPositions;
                    Split(*combinedPositions, 0, 0,
                          newBlockCount * ratio, completePositions);
                    completePositions.Reshape({newBlockCount, ratio});
                    Split(completePositions, 1, 0, 1,
                          firstPositions);
                    firstPositions.Reshape({1, newBlockCount});
                    normalized.Reshape(
                        {1, newBlockCount, 1, this->indexerHeadDim});
                    RopeEncoding(normalized, firstPositions,
                        this->rotary_dim, this->rope_base, 1.0f, true);
                    normalized.Reshape(
                        {newBlockCount, this->indexerHeadDim});
                }
#ifdef USE_CUDA
                // Both compression paths commit the same complete raw prefix.
                hostTransfer->Queue(*combinedKeys, *combinedPositions, previousLength - oldTailCount,
                    newBlockCount * ratio, this->indexerHeadDim);
#endif
                AssertInFastLLM(
                    cachedBlocks == 0 ||
                    (blockCache != nullptr &&
                     blockCache->dims ==
                         std::vector<int>({cachedBlocks,
                                           this->indexerHeadDim})),
                    "Qwen4-Exp QSA compressed cache append is inconsistent.");
                const bool reusableEmptyBlocks = (kvMemConfig.enabled || threadTpRank >= 0 ||
                    state.reusableGraphRequest) &&
                    blockCache != nullptr && sameDevice(*blockCache) &&
                    blockCache->dataType == DataType::FLOAT32 &&
                    blockCache->dims == std::vector<int>({0, this->indexerHeadDim}) &&
                    Qwen4AxisCapacity(*blockCache, 0) >= newBlockCount;
#ifdef USE_CUDA
                if (kvMemConfig.enabled && blockCache && blockCache->cudaDataBorrowed &&
                    sameDevice(normalized) && sameDevice(*blockCache)) {
                    // The mapped destination is CUDA-accessible, but it is
                    // not device memory. Avoid CatDirect's placement check.
                    AssertInFastLLM(cachedBlocks + newBlockCount <= Qwen4AxisCapacity(*blockCache, 0),
                                    "Qwen4 KVMem index reservation exceeded.");
                    Qwen4CudaDeviceGuard guard(blockCache->dataDeviceIds);
                    Qwen4KvMem::StageIndex(normalized,
                        static_cast<float *>(blockCache->cudaData) + size_t(cachedBlocks) * indexerHeadDim);
                    blockCache->Resize({cachedBlocks + newBlockCount, indexerHeadDim});
                } else
#endif
                if (reusableEmptyBlocks) {
                    CatDirect(*blockCache, normalized, 0);
                } else if (blockCache == nullptr || blockCache->dims.empty() ||
                           blockCache->dims[0] == 0) {
                    AssertInFastLLM(
                        cachedBlocks == 0,
                        "Qwen4-Exp QSA lost a committed compressed block.");
                    blockCache = std::make_shared<Data>();
                    blockCache->CopyFrom(normalized);
                } else {
                    const int requiredBlocks =
                        cachedBlocks + newBlockCount;
                    if (blockCache->expansionDims.empty() ||
                        blockCache->expansionDims[0] < requiredBlocks) {
                        const int capacity =
                            ((requiredBlocks + 255) / 256) * 256;
                        blockCache->Expansion(
                            {capacity, this->indexerHeadDim});
                    }
                    CatDirect(*blockCache, normalized, 0);
                }
            }

            auto storeTail = [&](Data &source,
                                 std::shared_ptr<Data> &cache,
                                 const std::vector<int> &emptyShape) {
                if (tailCount == 0) {
                    if (cache != nullptr) {
                        cache->Resize(emptyShape);
                    }
                    return;
                }
                Data newTail;
                Split(source, 0, newBlockCount * ratio,
                      combinedCount, newTail);
                if (cache == nullptr || !sameDevice(*cache) ||
                    cache->dataType != DataType::FLOAT32) {
                    cache = std::make_shared<Data>();
                    cache->CopyFrom(newTail);
                    reserveFirstAxis(*cache, ratio);
                } else {
                    cache->Resize(emptyShape);
                    CatDirect(*cache, newTail, 0);
                }
            };
            storeTail(*combinedKeys, tailKeys,
                      {0, this->indexerHeadDim});
            storeTail(*combinedPositions, tailPositions, {0});

            const int completeKeyBlocks = keyLength / ratio;
            AssertInFastLLM(
                completeKeyBlocks == cachedBlocks + newBlockCount &&
                (completeKeyBlocks == 0 ||
                 (blockCache != nullptr &&
                  blockCache->dims ==
                      std::vector<int>({completeKeyBlocks,
                                        this->indexerHeadDim}))),
                "Qwen4-Exp QSA compressed device cache is incomplete.");

            finishDeviceQsa();
            return;
        }

        MaterializeQsaHostHistory(layer, previousLength, state);
#ifdef USE_CUDA
        // Host appends invalidate this mirror. A startup reservation keeps its
        // storage alive; the next CUDA step imports the complete host prefix.
        state.indexerHostMirrorTransfers.erase(layer);
#endif

        Data rawKeysCpu, positionsCpu;
        ToDataType(currentRawKeys, rawKeysCpu, DataType::FLOAT32);
        ToDataType(positionIds, positionsCpu, DataType::FLOAT32);
        rawKeysCpu.ToDevice(DataDevice::CPU);
        positionsCpu.ToDevice(DataDevice::CPU);
        const float *rawKeyValues =
            reinterpret_cast<const float *>(rawKeysCpu.cpuData);
        const float *currentPositions =
            reinterpret_cast<const float *>(positionsCpu.cpuData);

        const bool cachedMrope = previousLength > 0 &&
            positionCache.size() == (size_t)previousLength * 3;
        const bool currentMrope = positionsCpu.dims.size() == 2 &&
            positionsCpu.dims[0] == 3;
        AssertInFastLLM(
            rawKeyCache.size() % this->indexerHeadDim == 0 &&
                (int)(rawKeyCache.size() / this->indexerHeadDim) ==
                    previousLength &&
                (positionCache.size() == (size_t)previousLength ||
                 cachedMrope) &&
                (!currentMrope || previousLength == 0 || cachedMrope),
            "Qwen4-Exp QSA cache is inconsistent with the attention cache.");
        rawKeyCache.insert(rawKeyCache.end(), rawKeyValues,
                           rawKeyValues + (size_t)sequence *
                                              this->indexerHeadDim);
        if (currentMrope) {
            for (int token = 0; token < sequence; token++) {
                for (int axis = 0; axis < 3; axis++) {
                    positionCache.push_back(
                        currentPositions[(size_t)axis * sequence + token]);
                }
            }
        } else if (cachedMrope) {
            for (int token = 0; token < sequence; token++) {
                for (int axis = 0; axis < 3; axis++) {
                    positionCache.push_back(currentPositions[token]);
                }
            }
        } else {
            positionCache.insert(positionCache.end(), currentPositions,
                                 currentPositions + sequence);
        }

        // vLLM's QSA cache writes one compressed row only when a group is
        // completed. Keep the same invariant here: old rows are immutable and
        // a decode step computes at most one new 4-token row.
        updateHostBlockCache(keyLength);

        // Up to the configured token budget every complete block is selected,
        // so QSA is exactly the caller's ordinary causal/padding mask.  We
        // still ran the projection above because raw index keys must be cached
        // for a later decode step that crosses the budget.
        if (keyLength <= this->indexerBudget) {
            if (baseMask.dims.empty()) {
                qsaMask = Data();
            } else {
                qsaMask.CopyFrom(baseMask);
            }
            return;
        }

        // Compatibility path for callers that execute QSA projection on CUDA
        // but provide host-side position IDs (or otherwise cannot retain the
        // incremental device cache). Keep selection and mask construction on
        // CUDA after building the snapshot-safe host representation.
        const bool useLegacyDeviceQsa =
            baseMask.dims.empty() &&
            query.dataDevice == DataDevice::CUDA;
        if (useLegacyDeviceQsa) {
            std::shared_ptr<Data> &cacheTensor =
                state.indexerBlockKeyTensors[layer];
            bool rebuild = cacheTensor == nullptr ||
                cacheTensor->dataDevice != query.dataDevice ||
                cacheTensor->dataType != DataType::FLOAT32 ||
                cacheTensor->dims.size() != 2 ||
                cacheTensor->dims[1] != this->indexerHeadDim ||
                cacheTensor->dims[0] > completeKeyBlocks;
            if (rebuild) {
                cacheTensor = std::make_shared<Data>(
                    DataType::FLOAT32,
                    std::vector<int>({completeKeyBlocks,
                                      this->indexerHeadDim}),
                    blockKeys);
                cacheTensor->ToDevice(
                    query.dataDevice, query.dataDeviceIds);
                if (completeKeyBlocks > 0) {
                    const int capacity =
                        ((completeKeyBlocks + 255) / 256) * 256;
                    if (capacity > completeKeyBlocks) {
                        cacheTensor->Expansion(
                            {capacity, this->indexerHeadDim});
                    }
                }
            } else if (cacheTensor->dims[0] < completeKeyBlocks) {
                const int tensorBlocks = cacheTensor->dims[0];
                std::vector<float> deltaValues(
                    blockKeys.begin() +
                        (size_t)tensorBlocks *
                            this->indexerHeadDim,
                    blockKeys.end());
                Data delta(
                    DataType::FLOAT32,
                    {completeKeyBlocks - tensorBlocks,
                     this->indexerHeadDim},
                    deltaValues);
                delta.ToDevice(
                    query.dataDevice, query.dataDeviceIds);
                if (cacheTensor->expansionDims.empty() ||
                    cacheTensor->expansionDims[0] <
                        completeKeyBlocks) {
                    const int capacity =
                        ((completeKeyBlocks + 255) / 256) * 256;
                    cacheTensor->Expansion(
                        {capacity, this->indexerHeadDim});
                }
                CatDirect(*cacheTensor, delta, 0);
            }
            const int sparsePrefillMinContext = std::max(
                this->indexerBudget,
                kQwen4SparsePrefillMinContext);
            const bool useSparseAttention = sequence == 1 ||
                (sequence > 1 &&
                 keyLength > sparsePrefillMinContext);
            Qwen4QSASelect(
                query, *cacheTensor, keyLength,
                this->indexerHeads, this->indexerHeadDim,
                this->indexerBudget,
                this->indexerCompressRatio, qsaIndices,
                sequence > 1 ? previousLength : -1);
            if (useSparseAttention) {
                qsaMask = Data();
            } else {
                Qwen4QSABuildMask(
                    qsaIndices, input, keyLength, qsaMask);
                qsaIndices.FreeSpace();
                qsaIndices = Data();
            }
            return;
        }

        Data maskCpu;
        const float *baseMaskValues = nullptr;
        if (!baseMask.dims.empty()) {
            ToDataType(baseMask, maskCpu, DataType::FLOAT32);
            maskCpu.ToDevice(DataDevice::CPU);
            baseMaskValues = reinterpret_cast<const float *>(maskCpu.cpuData);
            AssertInFastLLM(baseMask.dims.back() == keyLength,
                            "Qwen4-Exp QSA mask length differs from its KV cache.");
        }

        Data queryCpu;
        ToDataType(query, queryCpu, DataType::FLOAT32);
        queryCpu.ToDevice(DataDevice::CPU);
        const float *queryValues =
            reinterpret_cast<const float *>(queryCpu.cpuData);

        auto isVisible = [&](int queryIndex, int keyIndex) {
            if (baseMaskValues == nullptr) {
                return keyIndex <= previousLength + queryIndex;
            }
            int maskOffset = keyIndex;
            if (maskCpu.Count(0) >= sequence * keyLength) {
                maskOffset += queryIndex * keyLength;
            }
            return std::fabs(baseMaskValues[maskOffset]) < 0.5f;
        };

        const int blockTopK = this->indexerBudget /
                              this->indexerCompressRatio;
        const float inverseSqrtIndex =
            1.0f / std::sqrt((float)this->indexerHeadDim);
        std::vector<float> maskValues((size_t)sequence * keyLength, 1.0f);

        // An ordinary single-request prefill has a contiguous causal mask.
        // The compressed block key is independent of the query, but the
        // original reference rebuilt it inside every query/block pair and ran
        // the whole QSA scorer serially.  Past the 2048-token budget that made
        // index construction quadratic on one CPU core and dominated the
        // complete forward.  Build every block key once, then score independent
        // query rows across FastLLM's CPU pool.  The arithmetic and TopK
        // tie-break remain identical to the reference path below.
        if (baseMaskValues == nullptr) {
            AssertInFastLLM(
                blockKeys.size() == (size_t)completeKeyBlocks *
                                        this->indexerHeadDim,
                "Qwen4-Exp incremental compressed cache is incomplete.");

            Qwen4ParallelFor(sequence, [&](int start, int end) {
                std::vector<std::pair<float, int>> blockScores;
                blockScores.reserve(completeKeyBlocks);
                for (int taskIndex = start; taskIndex < end; taskIndex++) {
                    // Pair early cheap rows with late expensive rows so every
                    // worker receives a similar number of scored blocks.
                    const int queryIndex = (taskIndex & 1) == 0
                        ? taskIndex / 2
                        : sequence - 1 - taskIndex / 2;
                    const int visibleTokens = previousLength + queryIndex + 1;
                    const int completeBlocks = visibleTokens /
                                               this->indexerCompressRatio;
                    float *maskRow = maskValues.data() +
                                     (size_t)queryIndex * keyLength;
                    if (completeBlocks <= blockTopK) {
                        std::fill(maskRow, maskRow + visibleTokens, 0.0f);
                        continue;
                    }

                    blockScores.clear();
                    for (int block = 0; block < completeBlocks; block++) {
                        const float *blockKey = blockKeys.data() +
                            (size_t)block * this->indexerHeadDim;
                        float score = 0.0f;
                        for (int head = 0; head < this->indexerHeads; head++) {
                            const float *headQuery = queryValues +
                                ((size_t)queryIndex * this->indexerHeads + head) *
                                    this->indexerHeadDim;
                            float headScore = 0.0f;
                            for (int column = 0;
                                 column < this->indexerHeadDim; column++) {
                                headScore += headQuery[column] * blockKey[column];
                            }
                            score += std::max(headScore, 0.0f);
                        }
                        blockScores.push_back(
                            {score * inverseSqrtIndex, block});
                    }

                    std::partial_sort(
                        blockScores.begin(),
                        blockScores.begin() + blockTopK,
                        blockScores.end(),
                        [](const std::pair<float, int> &left,
                           const std::pair<float, int> &right) {
                            if (left.first != right.first) {
                                return left.first > right.first;
                            }
                            return left.second < right.second;
                        });
                    for (int rank = 0; rank < blockTopK; rank++) {
                        const int tokenStart =
                            blockScores[rank].second *
                            this->indexerCompressRatio;
                        std::fill(maskRow + tokenStart,
                                  maskRow + tokenStart +
                                      this->indexerCompressRatio,
                                  0.0f);
                    }
                    std::fill(maskRow +
                                  completeBlocks * this->indexerCompressRatio,
                              maskRow + visibleTokens, 0.0f);
                }
            });

            Data maskFloat(DataType::FLOAT32,
                           {batch, sequence, keyLength}, maskValues);
            ToDataType(maskFloat, qsaMask, input.dataType);
            return;
        }

        std::vector<int> visibleIndices;
        std::vector<float> pooled(this->indexerHeadDim);
        std::vector<float> rotated(this->indexerHeadDim);

        for (int queryIndex = 0; queryIndex < sequence; queryIndex++) {
            visibleIndices.clear();
            for (int keyIndex = 0; keyIndex < keyLength; keyIndex++) {
                if (isVisible(queryIndex, keyIndex)) {
                    visibleIndices.push_back(keyIndex);
                }
            }

            const int completeBlocks = (int)visibleIndices.size() /
                                       this->indexerCompressRatio;
            std::vector<std::pair<float, int>> blockScores;
            blockScores.reserve(completeBlocks);
            for (int block = 0; block < completeBlocks; block++) {
                std::fill(pooled.begin(), pooled.end(), 0.0f);
                for (int member = 0; member < this->indexerCompressRatio;
                     member++) {
                    const int token = visibleIndices[
                        block * this->indexerCompressRatio + member];
                    const float *source = rawKeyCache.data() +
                        (size_t)token * this->indexerHeadDim;
                    for (int column = 0; column < this->indexerHeadDim;
                         column++) {
                        pooled[column] += source[column];
                    }
                }
                float squareSum = 0.0f;
                for (float value : pooled) {
                    const float averaged = value /
                        (float)this->indexerCompressRatio;
                    squareSum += averaged * averaged;
                }
                const float inverseRms = 1.0f / std::sqrt(
                    squareSum / this->indexerHeadDim + this->rms_norm_eps);
                for (int column = 0; column < this->indexerHeadDim;
                     column++) {
                    rotated[column] = pooled[column] /
                        (float)this->indexerCompressRatio * inverseRms *
                        keyNorm[column];
                }

                const int groupStart = visibleIndices[
                    block * this->indexerCompressRatio];
                const int position = (int)(positionCache[groupStart] + 0.01f);
                AssertInFastLLM(position >= 0, "Qwen4-Exp QSA received a negative position.");
                std::copy(rotated.begin(), rotated.end(), pooled.begin());
                for (int column = 0; column < rotaryHalf; column++) {
                    const float angle = rotaryAngle(position, column);
                    const float sine = ::sin(angle), cosine = ::cos(angle);
                    rotated[column] = pooled[column] * cosine -
                        pooled[column + rotaryHalf] * sine;
                    rotated[column + rotaryHalf] =
                        pooled[column + rotaryHalf] * cosine + pooled[column] * sine;
                }

                float score = 0.0f;
                for (int head = 0; head < this->indexerHeads; head++) {
                    const float *headQuery = queryValues +
                        ((size_t)queryIndex * this->indexerHeads + head) *
                            this->indexerHeadDim;
                    float headScore = 0.0f;
                    for (int column = 0; column < this->indexerHeadDim;
                         column++) {
                        headScore += headQuery[column] * rotated[column];
                    }
                    score += std::max(headScore, 0.0f);
                }
                blockScores.push_back({score * inverseSqrtIndex, block});
            }

            const int selectedBlockCount = std::min(blockTopK, completeBlocks);
            std::partial_sort(
                blockScores.begin(),
                blockScores.begin() + selectedBlockCount,
                blockScores.end(),
                [](const std::pair<float, int> &left,
                   const std::pair<float, int> &right) {
                    if (left.first != right.first) {
                        return left.first > right.first;
                    }
                    return left.second < right.second;
                });
            for (int rank = 0; rank < selectedBlockCount; rank++) {
                const int block = blockScores[rank].second;
                for (int member = 0; member < this->indexerCompressRatio;
                     member++) {
                    const int token = visibleIndices[
                        block * this->indexerCompressRatio + member];
                    maskValues[(size_t)queryIndex * keyLength + token] = 0.0f;
                }
            }
            for (int index = completeBlocks * this->indexerCompressRatio;
                 index < (int)visibleIndices.size(); index++) {
                maskValues[(size_t)queryIndex * keyLength +
                           visibleIndices[index]] = 0.0f;
            }
        }

        Data maskFloat(DataType::FLOAT32,
                       {batch, sequence, keyLength}, maskValues);
        // CUDA Attention reads its mask in the Q/K/V activation type. Keep
        // the QSA fallback on that same contract; leaving this temporary
        // float32 buffer uncast makes the half kernel reinterpret each float
        // as two unrelated fp16 mask entries.
        ToDataType(maskFloat, qsaMask, input.dataType);
    }

    void Qwen4ExpModel::ProjectFullAttention(const std::string &attention, Data &input,
                                             FullAttentionProjections &projections) {
        auto &qGate = *projections.queryGate;
        auto &key = *projections.key;
        auto &value = *projections.value;
        Data &qWeight = this->weight[attention + "q_proj.weight"];
        Data &kWeight = this->weight[attention + "k_proj.weight"];
        Data &vWeight = this->weight[attention + "v_proj.weight"];
        bool fusedQkvProjections = false;
#ifdef USE_CUDA
        Data *weights[] = {&qWeight, &kWeight, &vWeight};
        Data *outputs[] = {&qGate, &key, &value};
        fusedQkvProjections = qwen4::TryProjectQsa(input, weights, outputs, qwen4MtpDecodeEquivalentTarget);
#endif
        if (!fusedQkvProjections) {
            Linear(input, qWeight, Data(), qGate);
            Linear(input, kWeight, Data(), key);
            Linear(input, vWeight, Data(), value);
        }
    }

    void Qwen4ExpModel::RunFullAttention(int layer,
                                          const Data &input,
                                          const Data &attentionMask,
                                          const Data &positionIds,
                                          bool qsaDeviceCompatibleMask,
                                          Data &pastKey,
                                          Data &pastValue,
                                          RequestState &state,
                                          Data &output,
                                          Data *qsaRawKeyCapture,
                                          int decodeReserveTokens,
                                          const FullAttentionProjections *projections,
                                          Data *outputProjectionInput,
                                          Qwen4KvPrefetch *prefetch) {
        RunFullAttentionWithPrefix(
            layer,
            languagePrefix + "layers." + std::to_string(layer) +
                ".self_attn.",
            input, attentionMask, positionIds,
            qsaDeviceCompatibleMask, pastKey, pastValue, state, output,
            qsaRawKeyCapture, decodeReserveTokens, projections, outputProjectionInput, prefetch);
    }

    void Qwen4ExpModel::RunFullAttentionWithPrefix(
                                          int stateLayer,
                                          const std::string &attention,
                                          const Data &input,
                                          const Data &attentionMask,
                                          const Data &positionIds,
                                          bool qsaDeviceCompatibleMask,
                                          Data &pastKey,
                                          Data &pastValue,
                                          RequestState &state,
                                          Data &output,
                                          Data *qsaRawKeyCapture,
                                          int decodeReserveTokens,
                                          const FullAttentionProjections *projections,
                                          Data *outputProjectionInput,
                                          Qwen4KvPrefetch *prefetch) {
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        const int previousLength = pastKey.dims.empty() ? 0 : pastKey.dims[1];
#ifdef USE_CUDA
        if (kvMemConfig.enabled && !previousLength && stateLayer == kvCacheId && !Qwen4IsPagedKV(pastKey))
            RetireKvMemSuffix(0);
#endif
        Data typedInput;
        Qwen4PrefillTemporaries({&typedInput});
        Qwen4AttentionInput(input, typedInput, this->dataType);
        Data qsaMask, qsaIndices;
        Qwen4PrefillTemporaries({&qsaMask, &qsaIndices});
#ifdef USE_CUDA
        if (state.causalServingCache && qsaDeviceCompatibleMask && Qwen4IsPagedKV(pastKey) &&
            pastKey.pagedKVCacheData->auxiliaryPages && typedInput.dataDevice == CUDA) {
            Qwen4ReservePagedAppend(pastKey, previousLength + sequence);
            Qwen4BindPagedIndex(pastKey, previousLength, PagedIndexTokenLimit(), state.indexerBlockKeyTensors[stateLayer]);
        }
#endif
        Data indexProjected, qGate, query, key, value, gate;
        Qwen4PrefillTemporaries({&indexProjected, &qGate, &query, &key, &value, &gate});
        bool preprojectedAll = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!projections && sequence > 1 && !qwen4MtpDecodeEquivalentTarget &&
            typedInput.dataDevice == DataDevice::CUDA && typedInput.dataType == DataType::FLOAT16) {
            const std::string indexKey = attention + "indexer.index_qk_proj.weight";
            auto itIdx = this->weight.weight.find(indexKey);
            if (itIdx != this->weight.weight.end()) {
                Data *qsaWeights[] = {
                    &itIdx->second,
                    &this->weight[attention + "q_proj.weight"],
                    &this->weight[attention + "k_proj.weight"],
                    &this->weight[attention + "v_proj.weight"]
                };
                Data *qsaOutputs[] = {&indexProjected, &qGate, &key, &value};
                preprojectedAll = qwen4::TryProjectQsaWithIndexer(typedInput, qsaWeights, qsaOutputs);
            }
        }
#endif
        BuildQSAMask(stateLayer, attention, typedInput,
                     attentionMask, positionIds,
                     previousLength, qsaDeviceCompatibleMask,
                     state, qsaMask, qsaIndices, qsaRawKeyCapture, false,
                     preprojectedAll ? &indexProjected : nullptr);
        indexProjected.FreeSpace();

        if (projections) {
            qGate.CopyFrom(*projections->queryGate);
            key.CopyFrom(*projections->key);
            value.CopyFrom(*projections->value);
        } else if (!preprojectedAll) {
            FullAttentionProjections prepared{&qGate, &key, &value};
            ProjectFullAttention(attention, typedInput, prepared);
        }
        // Reserve using the final head-major shape before preparing Q/K/V.
        // This lets the fused path write K/V directly into the existing cache.
        const bool quantizedKV = kvCacheDataType == FP8_E4M3 || kvCacheDataType == FP4_E2M1;
        AssertInFastLLM(!quantizedKV || (!GetKVCacheInCPU() && key.dataDevice == CUDA),
                        "Qwen4 quantized KV requires CUDA attention.");
        AssertInFastLLM(kvCacheDataType != FP4_E2M1 || head_dim == 128 || head_dim == 256,
                        "Qwen4 FP4 KV requires head_dim 128 or 256.");
        Data keyCacheDesc(quantizedKV ? kvCacheDataType : key.dataType);
        keyCacheDesc.Resize({batch * key.dims.back() / this->head_dim,
                             sequence, this->head_dim});
        keyCacheDesc.dataDevice = key.dataDevice;
        if (GetKVCacheInCPU()) {
            pastKey.lockInCPU = true;
            pastValue.lockInCPU = true;
        }
        if (pastKey.dims.empty() && pastKey.dataType != keyCacheDesc.dataType) {
            pastKey.dataType = keyCacheDesc.dataType;
            pastKey.UpdateUnitSize();
        }
        if (pastValue.dims.empty() && pastValue.dataType != keyCacheDesc.dataType) {
            pastValue.dataType = keyCacheDesc.dataType;
            pastValue.UpdateUnitSize();
        }
        if (kvMemConfig.enabled && previousLength == 0 && !Qwen4IsPagedKV(pastKey)) {
            const bool requestOwned = maxBatch > 1 || autoWarmupRunning.load();
            PrepareQsaKvMemCache(stateLayer, key, keyCacheDesc.dims[0],
                                 requestOwned ? KvMemPrefixCapacity(state.kvMemTokens) : 0, pastKey, pastValue);
        }
        const int unitLength = !GetKVCacheInCPU() &&
            keyCacheDesc.dataDevice == DataDevice::CUDA ? 128 : 64;
        const bool geometricGrowth =
            state.geometricCacheGrowthReadyLayers.count(stateLayer) != 0;
        // Reserve decode headroom during final prefill without changing the
        // logical cache length or attention shape.
        Qwen4EnsureAppendCapacity(
            pastKey, keyCacheDesc, 1, unitLength,
            kQwen4DenseCacheMaxGrowth, geometricGrowth, decodeReserveTokens);
        Qwen4EnsureAppendCapacity(
            pastValue, keyCacheDesc, 1, unitLength,
            kQwen4DenseCacheMaxGrowth, geometricGrowth, decodeReserveTokens);
        bool fusedPrepared = false;
#ifdef USE_CUDA
        std::unique_ptr<Qwen4TieredPrefillView> tieredView;
        if (!GetKVCacheInCPU() && key.dataDevice == DataDevice::CUDA &&
            value.dataDevice == DataDevice::CUDA) {
            pastKey.ToDevice(DataDevice::CUDA, key.dataDeviceIds, previousLength > 0);
            pastValue.ToDevice(DataDevice::CUDA, value.dataDeviceIds, previousLength > 0);
        }
        if (!GetKVCacheInCPU() && qGate.dataDevice == DataDevice::CUDA) {
            Qwen4CudaDeviceGuard deviceGuard(qGate.dataDeviceIds);
            Data &qNorm = this->weight[attention + "q_norm.weight"];
            Data &kNorm = this->weight[attention + "k_norm.weight"];
            qNorm.ToDevice(DataDevice::CUDA, qGate.dataDeviceIds);
            kNorm.ToDevice(DataDevice::CUDA, qGate.dataDeviceIds);
            const Data *positions = &positionIds;
            Data cudaPositions;
            if (positionIds.dataDevice != DataDevice::CUDA) {
                cudaPositions.CopyFrom(positionIds);
                cudaPositions.ToDevice(DataDevice::CUDA, qGate.dataDeviceIds);
                positions = &cudaPositions;
            }
            const bool skipGateCopy = batch == 1 && sequence >= 32 &&
                qsaDeviceCompatibleMask && !qsaIndices.dims.empty() && qGate.dataType == FLOAT16;
            auto *storage = Qwen4GetKvMem(pastKey);
            if (storage && prefetch && prefetch->stream && prefetch->owner == pastKey.kvMemCache &&
                pastKey.kvMemCache == pastValue.kvMemCache && prefetch->previous == previousLength &&
                prefetch->length == previousLength + sequence && qsaDeviceCompatibleMask &&
                storage->CanStageAppend(previousLength, sequence)) {
                tieredView = std::make_unique<Qwen4TieredPrefillView>();
                tieredView->Bind(*storage, pastKey, false, prefetch);
            }
            fusedPrepared = FastllmCudaQwen4AttentionPrepare(
                qGate, key, value, qNorm, kNorm, *positions,
                query, gate, tieredView ? tieredView->kv[0] : pastKey,
                tieredView ? tieredView->kv[1] : pastValue, this->head_dim, this->rotary_dim,
                this->mropeSections[1], this->mropeSections[2],
                this->rms_norm_eps, this->rope_base, previousLength, skipGateCopy);
            if (tieredView) {
                // The upload and append touch disjoint rows. The host backing
                // stays authoritative even when this layer takes a fallback.
                if (fusedPrepared) {
                    AssertInFastLLM(storage->StoreStagedAppend(tieredView->pools[0].cudaData,
                        tieredView->pools[1].cudaData, previousLength, sequence), "Qwen4 KV writeback failed.");
                } else tieredView.reset();
                prefetch->Wait();
            }
        }
#endif
        bool appendedWithStridedCudaCache = fusedPrepared;
        if (!fusedPrepared) {
            qGate.Reshape({batch, sequence, -1, this->head_dim * 2});
            Split(qGate, -1, 0, this->head_dim, query);
            Split(qGate, -1, this->head_dim, this->head_dim * 2, gate);
            gate.Reshape({batch, sequence, -1});

            key.Reshape({batch, sequence, -1, this->head_dim});
            value.Reshape({batch, sequence, -1, this->head_dim});

            RMSNorm(query, this->weight[attention + "q_norm.weight"],
                    this->rms_norm_eps, query);
            RMSNorm(key, this->weight[attention + "k_norm.weight"],
                    this->rms_norm_eps, key);
            ApplyTextRotary(query, positionIds);
            ApplyTextRotary(key, positionIds);

            PermuteSelf(query, {0, 2, 1, 3});
            PermuteSelf(key, {0, 2, 1, 3});
            PermuteSelf(value, {0, 2, 1, 3});
            query.Reshape({-1, sequence, this->head_dim});
            key.Reshape({-1, sequence, this->head_dim});
            value.Reshape({-1, sequence, this->head_dim});

#ifdef USE_CUDA
            if (!GetKVCacheInCPU() &&
                key.dataDevice == DataDevice::CUDA &&
                value.dataDevice == DataDevice::CUDA &&
                pastKey.dataDevice == DataDevice::CUDA &&
                pastValue.dataDevice == DataDevice::CUDA) {
                appendedWithStridedCudaCache = FastllmCudaQwen4KVAppend(
                    key, value, previousLength, pastKey, pastValue);
            }
#endif
        }
        if (appendedWithStridedCudaCache) {
            if (pastKey.dims.empty()) pastKey.Resize({keyCacheDesc.dims[0], 0, this->head_dim});
            if (pastValue.dims.empty()) pastValue.Resize({keyCacheDesc.dims[0], 0, this->head_dim});
            Qwen4ResizeKVCache(pastKey, previousLength + sequence);
            Qwen4ResizeKVCache(pastValue, previousLength + sequence);
        } else {
            AssertInFastLLM(!quantizedKV && !Qwen4IsPagedKV(pastKey) && !pastKey.kvMemCache, "Qwen4 KV append failed.\n");
            CatDirect(pastKey, key, 1);
            CatDirect(pastValue, value, 1);
        }
        if (sequence == 1) {
            state.geometricCacheGrowthReadyLayers.insert(stateLayer);
        }
        bool packedGate = fusedPrepared && gate.dims.empty() && !qGate.dims.empty();
        auto unpackGate = [&] {
            qGate.Reshape({batch, sequence, -1, this->head_dim * 2});
            Split(qGate, -1, this->head_dim, this->head_dim * 2, gate);
            gate.Reshape({batch, sequence, -1});
            qGate.FreeSpace();
            packedGate = false;
        };
        if (!packedGate) {
            qGate.FreeSpace();
        }
        key.FreeSpace();
        value.FreeSpace();

        Data context, gatedContext;
        Qwen4PrefillTemporaries({&context, &gatedContext});
        bool fusedOutput = false;
        bool fusedOutProj = false;
        const int attentionGroup = query.dims[0] / pastKey.dims[0];
        const float attentionScale =
            1.0f / std::sqrt((float)this->head_dim);
        Data *keyRows = &pastKey, *valueRows = &pastValue;
#ifdef USE_CUDA
        if (!tieredView && sequence > 1 && !qwen4MtpDecodeEquivalentTarget && qsaDeviceCompatibleMask &&
            pastKey.dataType != FP4_E2M1 && !FastllmCudaGraphIsCapturingFast()) {
            if (auto *storage = Qwen4GetKvMem(pastKey)) {
                tieredView = std::make_unique<Qwen4TieredPrefillView>();
                if (servingCache) tieredView->workspace = servingCache->KvPrefillWorkspace(pastKey);
                const bool slots = Qwen4CanUsePrefillSlots(storage->resident, head_dim);
                const bool sparse = batch == 1 && (sequence >= 32 || slots) && !qsaIndices.dims.empty() &&
                    query.dataDevice == CUDA && query.dataType == FLOAT16 &&
                    previousLength >= std::max(indexerBudget, kQwen4SparsePrefillMinContext);
                tieredView->Bind(*storage, pastKey, sparse);
            }
        }
        if (tieredView) {
            keyRows = &tieredView->kv[0];
            valueRows = &tieredView->kv[1];
        }
#endif
        // An empty mask on the dense path means bottom-right causal attention,
        // including when the suffix starts inside a restored prefix.
        const int denseMaskType = qsaDeviceCompatibleMask && qsaMask.dims.empty() &&
            (sequence > 1 || keyRows->kvMemCache) ? 0 : 1;
        if (!qsaIndices.dims.empty()) {
            bool contextReady = false;
#ifdef USE_CUDA
            if (batch == 1 && qsaDeviceCompatibleMask && query.dataDevice == DataDevice::CUDA) {
                Qwen4CudaDeviceGuard deviceGuard(query.dataDeviceIds);
                if (sequence > 1 && !(tieredView && tieredView->tileSource)) {
                    if (!outputProjectionInput) {
                        fusedOutProj = qwen4::TryGatedSparsePrefillOutProj(
                            query, *keyRows, *valueRows, qsaIndices, packedGate ? qGate : gate,
                            this->weight[attention + "o_proj.weight"], output, attentionScale);
                        fusedOutput = fusedOutProj;
                    }
                    if (!fusedOutput) {
                        fusedOutput = FastllmCudaQwen4GatedSparsePrefill(
                            query, *keyRows, *valueRows, qsaIndices, packedGate ? qGate : gate, gatedContext, attentionScale);
                    }
                }
                if (!fusedOutput && tieredView && (tieredView->borrowsFlash || tieredView->tileSource)) {
                    // The native sparse kernels protect V from their page plans.
                    // Generic attention may need the entire FlashInfer arena.
                    context.dataType = query.dataType;
                    context.UpdateUnitSize();
                    context.dataDevice = CUDA;
                    context.dataDeviceIds = query.dataDeviceIds;
                    contextReady = Qwen4KvMem::SparsePrefill(query, *keyRows, *valueRows,
                        qsaIndices, context, attentionGroup, attentionScale, tieredView->tileSource);
                    if (!contextReady) {
                        tieredView = std::make_unique<Qwen4TieredPrefillView>();
                        tieredView->Bind(*Qwen4GetKvMem(pastKey), pastKey);
                        keyRows = &tieredView->kv[0];
                        valueRows = &tieredView->kv[1];
                    }
                } else if (!fusedOutput) {
                    if (packedGate && !qwen4::KeepPackedQsaGate()) unpackGate();
                    contextReady = FastllmCudaQwen4CausalPrefill(
                        query, *keyRows, *valueRows, qsaIndices, context, attentionGroup,
                        attentionScale, previousLength,
                        std::max(this->indexerBudget, kQwen4SparsePrefillMinContext));
                }
            }
#endif
            if (!contextReady && !fusedOutput) {
                Qwen4SparseAttention(query, *keyRows, *valueRows,
                                     qsaIndices, attentionGroup,
                                     attentionScale, context);
            }
        } else if (Qwen4IsPagedKV(*keyRows) || keyRows->kvMemCache || quantizedKV) {
            Data &readKey = *keyRows, &readValue = *valueRows;
            const bool pagedDenseTypeOk =
                query.dataType == FLOAT16
#ifdef USE_CUDA
                || (query.dataType == BFLOAT16 && FastllmCudaFlashInferSupported())
#endif
                ;
            if (Qwen4IsPagedKV(readKey) && qsaDeviceCompatibleMask && qsaMask.dims.empty() &&
                readKey.pageIndex == readValue.pageIndex && pagedDenseTypeOk) {
                Data qs, ps, pages, last;
                GeneratePagedBatchParams(query, {&readKey}, 1, qs, ps, pages, last, {sequence});
                AttentionPagedBatch(query, readKey, readValue, qs, ps, pages, last,
                                    context, attentionGroup, attentionScale, 1);
                // Paged attention returns [tokens, heads, dim]; Qwen4's output
                // fusion consumes the same head-major layout as dense attention.
                PermuteSelf(context, {1, 0, 2});
            } else {
#ifdef USE_CUDA
                // Arbitrary masks and short masked QSA use the original dense
                // operation. Materialize logical rows, never the reserved capacity.
                Data indices(INT32, {1, readKey.dims[1]});
                indices.Allocate();
                std::iota((int*)indices.cpuData, (int*)indices.cpuData + readKey.dims[1], 0);
                indices.ToDevice(DataDevice::CUDA, readKey.dataDeviceIds);
                Data denseKey(query.dataType, readKey.dims), denseValue(query.dataType, readValue.dims);
                denseKey.ToDevice(DataDevice::CUDA, readKey.dataDeviceIds, false);
                denseValue.ToDevice(DataDevice::CUDA, readValue.dataDeviceIds, false);
                denseKey.Allocate();
                denseValue.Allocate();
                AssertInFastLLM(FastllmCudaQwen4GatherKV(readKey, readValue, indices, denseKey, denseValue),
                                "Qwen4 masked paged attention gather failed.\n");
                Attention(query, denseKey, denseValue, qsaMask, context, attentionGroup, attentionScale, denseMaskType);
#endif
            }
        } else {
            Attention(query, *keyRows, *valueRows, qsaMask, context,
                      attentionGroup, attentionScale, denseMaskType);
        }
#ifdef USE_CUDA
        if (!fusedOutput && context.dataDevice == DataDevice::CUDA) {
            Qwen4CudaDeviceGuard deviceGuard(context.dataDeviceIds);
            fusedOutput = FastllmCudaQwen4AttentionOutput(context, packedGate ? qGate : gate, gatedContext);
        }
#endif
        if (!fusedOutput) {
            if (packedGate) unpackGate();
            PermuteSelf(context, {1, 0, 2});
            context.Reshape({sequence, batch, -1});
            PermuteSelf(context, {1, 0, 2});
            SigmoidMulTo(context, gate);
        }
        qsaIndices.FreeSpace();
        qsaMask.FreeSpace();
        query.FreeSpace();
        if (packedGate) qGate.FreeSpace();
        gate.FreeSpace();
        if (outputProjectionInput) {
            outputProjectionInput->CopyFrom(fusedOutput ? gatedContext : context);
            return;
        }
        if (!fusedOutProj) {
            Linear(fusedOutput ? gatedContext : context,
                   this->weight[attention + "o_proj.weight"], Data(), output);
        }
        ThreadTpAllReduce(output);
    }

    void Qwen4ExpModel::RunBatchQsa(int layer, Data &input, const std::vector<AttentionBatchRow> &batch,
                                    Data *pagedMeta, Data &output,
                                    const void *indirectQsaPack, int indirectQsaMaxCap,
                                    Data *deferredOutProjInput) {
        const auto prefix = languagePrefix + "layers." + std::to_string(layer) + ".self_attn.";
        Data typed, qGate, key, value, localUnprojected;
        Data &unprojected = deferredOutProjInput ? *deferredOutProjInput : localUnprojected;
        Qwen4AttentionInput(input, typed, dataType);
        FullAttentionProjections projections{&qGate, &key, &value};
#ifdef USE_CUDA
        if (pagedMeta || (kvMemConfig.enabled && Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu &&
            std::all_of(batch.begin(), batch.end(), [](const auto &row) { return row.graph != nullptr; }))) {
            std::vector<FullAttentionGraphRequest> requests;
            requests.reserve(batch.size());
            for (const auto &row : batch) {
                auto &kv = row.cache[layer];
                requests.push_back({&kv.first, &kv.second, &row.state, row.graph,
                                    &row.graph->verification, row.length});
            }
            if (RunFullAttentionBatchGraph(layer, prefix, typed, requests, projections, unprojected,
                                           false, pagedMeta, indirectQsaPack, indirectQsaMaxCap)) {
                if (deferredOutProjInput && qwen4::DecodeFusion::deferredCoreReady(unprojected)) {
                    return;
                }
                if (!qwen4MtpDecodeEquivalentTarget ||
                    !qwen4::TryGdnVerifyLinear(unprojected, weight[prefix + "o_proj.weight"], output)) {
                    Linear(unprojected, weight[prefix + "o_proj.weight"], Data(), output);
                }
                ThreadTpAllReduce(output);
                return;
            }
        }
#endif
        ProjectFullAttention(prefix, typed, projections);
        std::vector<Data> contexts(batch.size());
        std::vector<Data*> parts;
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto &row = batch[i];
            auto &kv = row.cache[layer];
            Data part, q, k, v, unused;
            Qwen4BatchView(part, input, row.start, row.length);
            Qwen4BatchView(q, qGate, row.start, row.length);
            Qwen4BatchView(k, key, row.start, row.length);
            Qwen4BatchView(v, value, row.start, row.length);
            FullAttentionProjections sliced{&q, &k, &v};
#ifdef USE_CUDA
            if (row.graph) {
                AssertInFastLLM(RunFullAttentionGraph(layer, prefix, part, kv.first, kv.second,
                    row.state, row.graph, row.graphDevice, row.width, false, true,
                    &row.graph->verification, unused, &sliced, &contexts[i]),
                    "Qwen batch target graph attention failed");
            } else
#endif
            {
                Data positions;
                positions.CopyFrom(row.positions);
                positions.ToDevice(part.dataDevice, part.dataDeviceIds);
                RunFullAttention(layer, part, row.mask, positions, row.compatibleMask, kv.first, kv.second,
                    row.state, unused, row.capture ? &row.capture->qsaRawKeys[layer] : nullptr,
                    row.reserve, &sliced, &contexts[i]);
            }
            parts.push_back(&contexts[i]);
        }
        Qwen4BatchPack(parts, unprojected);
#ifdef USE_CUDA
        if (deferredOutProjInput && qwen4::DecodeFusion::deferredCoreReady(unprojected)) {
            return;
        }
#endif
        Linear(unprojected, weight[prefix + "o_proj.weight"], Data(), output);
        ThreadTpAllReduce(output);
    }
}
