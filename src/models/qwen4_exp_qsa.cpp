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
#include "qwen4_exp_tp.h"
#if !defined(USE_ROCM)
bool FastllmCudaQwen4PrepareIndexerVec8(
        const fastllm::Data &packed, const fastllm::Data &weight, const fastllm::Data &positions,
        int heads, int channels, int rotary, float eps, float theta,
        fastllm::Data &query, fastllm::Data &key);
bool FastllmCudaQwen4SplitIndexQkProjTp4(
        int rank, const int *devices4, int queryStart,
        const fastllm::Data &typedInput, const fastllm::Data &indexProjWeight,
        const fastllm::Data &qNormWeight, const fastllm::Data &positions,
        int heads, int channels, int rotary, float eps, float theta,
        fastllm::Data &query, fastllm::Data &key);
struct Qwen4MtpPrecomputedKv {
    fastllm::Data *key = nullptr;
    fastllm::Data *value = nullptr;
    fastllm::Data *rawIdxKeys = nullptr;
};
extern thread_local Qwen4MtpPrecomputedKv *g_qwen4MtpPrecomputedKv;
bool FastllmCudaQwen4QSASelectTp4(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart,
        void (*barrierFn)(void *), void *barrierCtx);
bool FastllmCudaQwen4QSASelectTp4Begin(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart);
bool FastllmCudaQwen4QSASelectTp4Finish(
        int rank, const int *devices4, fastllm::Data &indices,
        int rows, int keyLength, int tokenBudget, int compressRatio, int queryStart,
        void (*barrierFn)(void *), void *barrierCtx);
bool FastllmCudaQwen4QSASelectTp2(
        int rank, int peerRank, int localRank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart,
        void (*pairBarrierFn)(void *), void *barrierCtx);
bool FastllmCudaQwen4QSASelectTp2Begin(
        int rank, int peerRank, int localRank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart);
bool FastllmCudaQwen4GatherKVPairSplit(
        int rank, const int *devices4,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, fastllm::Data &denseKey, fastllm::Data &denseValue,
        void (*pairBarrierFn)(void *), void *pairBarrierCtx);
bool FastllmCudaQwen4PairSplitSparsePrefill(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        const fastllm::Data *gate, fastllm::Data &output, float scale,
        void (*pairBarrierFn)(void *), void *pairBarrierCtx);
bool FastllmCudaQwen4PairSplitDenseCausalPrefill(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data *gate,
        fastllm::Data &output, float scale, int previousLength,
        void (*pairBarrierFn)(void *), void *pairBarrierCtx);
bool FastllmCudaQwen4CausalPrefillPairSplit(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &output, int groups, float scale, int previousLength,
        int denseContextLimit, void (*pairBarrierFn)(void *), void *pairBarrierCtx);
bool FastllmCudaQwen4QSASelectTp2Finish(
        int rank, int peerRank, const int *devices4, fastllm::Data &indices,
        int rows, int keyLength, int tokenBudget, int compressRatio, int queryStart,
        void (*pairBarrierFn)(void *), void *barrierCtx);
#endif
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#if defined(USE_CUDA) && !defined(USE_ROCM)
void FastllmCudaQwen4Tp4P2PSpAllGatherWait(int rank, int slot);
bool FastllmCudaQwen4Tp4P2PArBeginOverlap(int rank, const int *devices4);
bool FastllmCudaQwen4Tp4P2PSpReduceScatterAsync(
        int rank, const int *devices4, void *blockBase,
        int spRows, int subRowOff, int subRows, int width, int slot,
        void (*barrierFn)(void *), void *barrierCtx);
bool FastllmCudaQwen4PairSplitSparsePrefillFromQsaAsync(
        int rank, const int *devices4,
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value,
        const fastllm::Data *gate, fastllm::Data &output, float scale,
        int rows, int keyLength, int tokenBudget, int compressRatio, int queryStart,
        void (*tp4BarrierFn)(void *), void *tp4BarrierCtx,
        void (*pairBarrierFn)(void *), void *pairBarrierCtx,
        void (*onHalf0ReadyFn)(void *) = nullptr, void *onHalf0ReadyCtx = nullptr,
        void (*onQuarter2ReadyFn)(void *) = nullptr, void *onQuarter2ReadyCtx = nullptr);
struct Qwen4SpHcPipeHook {
    int rank;
    const int *devs;
    void (*barrierFn)(void *);
    void *barrierCtx;
    int *pendingAgSlot;
    int *preStartedRs0Slot;
    int totalRows;
    int halfSpRows;
    bool canPreRs0;
    void (*runAttnHcH1Fn)(void *);
    void *runAttnHcH1Ctx;
    bool attnHcH1Done;
    void (*runMlpHcH0Fn)(void *);
    void *runMlpHcH0Ctx;
    bool mlpHcH0Done;
};
extern thread_local Qwen4SpHcPipeHook *g_qwen4SpHcPipe;
#endif

namespace fastllm {
#ifdef USE_CUDA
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

    void Qwen4ExpModel::ReserveKvMemPrefill(int device, int tokens) {
        if (tokens <= kvMemConfig.residentTokens || kvCacheDataType == FP4_E2M1) return;
        const int page = std::max(1, GetPageLen());
        const int64_t rows = std::min<int64_t>(Qwen4KvMem::stageTokens, ((int64_t)tokens + page - 1) / page * page);
        Qwen4CudaDeviceGuard deviceGuard({device});
        const size_t plane = GetDataBytes(kvCacheDataType, rows, num_key_value_heads * head_dim);
        // CudaWorkspace rounds capacity down to 256 bytes. An odd page
        // length and a single 128-wide FP8 head can leave a half block.
        const size_t required = Qwen4PrefillValueTail(plane) ? plane : 2 * plane;
        const size_t bytes = (required + 255) & ~size_t(255);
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
            workspace = std::make_shared<CudaWorkspace>(device, bytes, bytes);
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
            const Qwen4KvMem *tileSource = nullptr;
            Data rowTable{INT32};

            // Lease the entire per-device slot when sharing the attention
            // arena. Its page plan grows up to V, so place K after V when
            // both fit. Otherwise stage only the selected rows of long KV.
            void TryStage(const Qwen4KvMem &storage, DataType type, int64_t rows, bool sparse) {
                if (!workspace) return;
                const bool large = rows > Qwen4KvMem::stageTokens;
                if (large && !sparse) return;
                const int width = storage.heads * storage.dim;
                size_t bytes = GetDataBytes(type, rows, width);
                void *tail = large ? Qwen4PrefillValueTail(2 * bytes) : nullptr;
                const bool both = tail != nullptr;
                if (large && !both) bytes = GetDataBytes(type, Qwen4KvMem::stageTokens, width);
                if (sparse && !both) tail = Qwen4PrefillValueTail(bytes);
                if (!both && bytes > workspace->Capacity()) return;
                lease = workspace->Allocate(tail ? workspace->Capacity() : 2 * bytes);
                if (!lease) return;
                pools[0].cudaData = both ? static_cast<uint8_t *>(tail) + bytes : lease;
                pools[1].cudaData = tail ? tail : static_cast<uint8_t *>(lease) + bytes;
                pools[0].cudaDataBorrowed = pools[1].cudaDataBorrowed = true;
                borrowsFlash = tail != nullptr;
                if (large && !both) tileSource = &storage;
            }

            void Bind(Qwen4KvMem &storage, const Data &source, bool sparse = false) {
                Qwen4CudaDeviceGuard guard(source.dataDeviceIds);
                int pageLen = std::max(1, GetPageLen());
                const int length = source.dims[1];
                int pages = (length - 1) / pageLen + 1;
                const bool hot = storage.HasResidentPrefix(length) &&
                                 pages * int64_t(pageLen) <= storage.resident;
                const int64_t rows = int64_t(pages) * pageLen;
                if (!hot) TryStage(storage, source.dataType, rows, sparse);
                int allocatedPages = pages;
                bool staged = lease != nullptr;
                if (tileSource) {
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
                if (!hot && !staged) {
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
                    if (!staged) {
                        pool.cudaData = hot ? (i == 0 ? storage.deviceKey : storage.deviceValue)
                                            : (i == 0 ? storage.mappedKey : storage.mappedValue);
                        pool.cudaDataBorrowed = true;
                    }
                    auto &view = kv[i];
                    Qwen4AttachPagedCache(pool, view, i == 0 ? rowTable.cudaData : kv[0].cudaData);
                    view.Resize(source.dims);
                    if (tileSource) continue;  // Each tile builds its own device table.
                    view.pageIndex.resize(pages);
                    std::iota(view.pageIndex.begin(), view.pageIndex.end(), 0);
                    view.lastPageLen = length - (pages - 1) * pageLen;
                    if (i == 0) Qwen4UpdatePageTable(view);
                }
                if (staged && !tileSource)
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

#if defined(USE_CUDA) && !defined(USE_ROCM)
        struct PendingQsaAsync {
            bool active = false;
            bool isTp2 = false;
            int rank = -1;
            int peerRank = -1;
            int pairGroup = 0;
            const int *devices4 = nullptr;
            Data *indices = nullptr;
            int rows = 0;
            int keyLength = 0;
            int tokenBudget = 0;
            int compressRatio = 0;
            int queryStart = 0;
            void *tpOwner = nullptr;
        };
        thread_local PendingQsaAsync g_pendingQsaAsync;
        thread_local bool g_allowPendingQsaAsync = false;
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
        if (!mirror) mirror = std::make_shared<QsaHostMirrorTransfer>();
        return mirror;
    }

#ifdef USE_CUDA
    void Qwen4ExpModel::RecycleQsaHostMirrors(const Data *key) {
        if (!servingCache) return;
        const auto state = requestStates.find(key);
        if (state == requestStates.end()) return;
        Qwen4CudaDeviceGuard deviceGuard;
        const int mirrorMaxReuseRows = std::min(std::max(kQwen4DenseCacheMaxGrowth, 65536),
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
                                      const Data *preprojectedIndexQk,
                                      bool skipSelection) {
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        AssertInFastLLM(batch == 1 && sequence > 0,
                        "Qwen4-Exp QSA currently expects one non-empty request.");

        const std::string indexer = attentionPrefix + "indexer.";
        Data typedInput, projected, query, currentRawKeys;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (skipSelection && g_qwen4MtpPrecomputedKv && g_qwen4MtpPrecomputedKv->rawIdxKeys &&
            g_qwen4MtpPrecomputedKv->rawIdxKeys->cudaData != nullptr) {
            std::swap(currentRawKeys, *g_qwen4MtpPrecomputedKv->rawIdxKeys);
            currentRawKeys.Reshape({batch, sequence, this->indexerHeadDim});
        } else
#endif
        {
            Data &indexNorm = this->weight[indexer + "q_layernorm.weight"];
            bool splitPrepared = false;
            const bool hasPreprojected = preprojectedIndexQk && preprojectedIndexQk->cudaData;
            if (hasPreprojected) {
                projected.FakeFrom(*preprojectedIndexQk, 0);
                projected.Resize(preprojectedIndexQk->dims);
            } else {
                Qwen4AttentionInput(input, typedInput, this->dataType);
#if defined(USE_CUDA) && !defined(USE_ROCM)
                if (!skipSelection && deviceCompatibleMask && state.causalServingCache &&
                    sequence >= 256 && threadTpRank >= 0 && threadTpOwner != nullptr &&
                    threadTpOwner->AttnWidth() == 4 && !qsaLayerSplitTp4 &&
                    this->indexerKvHeads == 1 && this->indexerHeads == 4 && this->indexerHeadDim == 128 &&
                    ((previousLength + sequence) / this->indexerCompressRatio) >
                        (this->indexerBudget / this->indexerCompressRatio)) {
                    Qwen4CudaDeviceGuard guard(typedInput.dataDeviceIds);
                    splitPrepared = FastllmCudaQwen4SplitIndexQkProjTp4(
                        threadTpRank, threadTpOwner->devices.data(), previousLength,
                        typedInput, this->weight[indexer + "index_qk_proj.weight"],
                        indexNorm, positionIds,
                        this->indexerHeads, this->indexerHeadDim, this->rotary_dim,
                        this->rms_norm_eps, this->rope_base, query, currentRawKeys);
                }
#endif
                if (!splitPrepared) {
                    Linear(typedInput,
                           this->weight[indexer + "index_qk_proj.weight"],
                           Data(), projected);
                }
            }
            if (!splitPrepared) {
            const int queryColumns =
                this->indexerHeads * this->indexerHeadDim;
            if (skipSelection) {
                Split(projected, -1, queryColumns,
                      queryColumns +
                          this->indexerKvHeads * this->indexerHeadDim,
                      currentRawKeys);
                currentRawKeys.Reshape(
                    {batch, sequence, this->indexerHeadDim});
            } else {
#if defined(USE_CUDA) && !defined(USE_ROCM)
                bool prepared = false;
                if (projected.dataDevice == DataDevice::CUDA && sequence > 1 && this->indexerKvHeads == 1) {
                    Qwen4CudaDeviceGuard guard(projected.dataDeviceIds);
                    prepared = FastllmCudaQwen4PrepareIndexerVec8(projected, indexNorm, positionIds,
                        this->indexerHeads, this->indexerHeadDim, this->rotary_dim,
                        this->rms_norm_eps, this->rope_base, query, currentRawKeys);
                    if (!prepared) {
                        prepared = qwen4::TryPrepareIndexer(projected, indexNorm, positionIds,
                            this->indexerHeads, this->indexerHeadDim, this->rotary_dim,
                            this->rms_norm_eps, this->rope_base, query, currentRawKeys);
                    }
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
            }
            }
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
        const int axes = (paged && state.UsesMediaPositions()) ? 3 : 1;
        const bool useDeviceQsa =
            deviceCompatibleMask &&
            (skipSelection || query.dataDevice == DataDevice::CUDA) &&
            currentRawKeys.dataDevice == DataDevice::CUDA &&
            positionIds.dataDevice == DataDevice::CUDA &&
            (paged || (!state.hasMultimodalInput && !(previousLength > 0 &&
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
            if (!paged) {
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
            if (!paged && !previousLength && kvMemConfig.enabled && kvCacheDataType != FP4_E2M1 &&
                indexerHeadDim % 4 == 0 && currentKeysFloat.dataDeviceIds.size() == 1 &&
                !FastllmCudaGraphIsCapturingFast()) {
                if (indexTokens > Qwen4KvMem::deviceIndexTokens) {
                    const int blocks = (indexTokens + KvMemLookahead() + ratio - 1) / ratio;
                    if (!blockCache || !sameDevice(*blockCache) || !blockCache->cudaData ||
                        Qwen4AxisCapacity(*blockCache, 0) < blocks) {
                        // Warmup plans the whole logical window before serving allocations exist.
                        blockCache = Qwen4KvMem::CreateIndex(currentKeysFloat.dataDeviceIds.front(),
                            blocks, indexerHeadDim, state.kvMemTokens > 0 && !autoWarmupRunning.load(),
                            prefillReservation);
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
                 (blockCache->dataType == DataType::FLOAT32 ||
                  (paged && (blockCache->dataType == DataType::FLOAT16 || blockCache->dataType == DataType::INT8))) &&
                 blockCache->dims ==
                     std::vector<int>({cachedBlocks,
                                       this->indexerHeadDim}));

            // Device changes and snapshots created by an older runtime can
            // still materialize from the established host representation.
            // Normal CUDA requests never enter this compatibility branch.
            if (!validTailKeys || !validTailPositions || !validBlocks) {
                AssertInFastLLM(!paged, "Paged QSA lost its device tail or compressed pages.");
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

                if (skipSelection) {
                    qsaMask = Data();
                    return;
                }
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
                bool tp4Selected = false;
                bool shardedSelected = false;
                Data *scoreKeys = blockCache.get();
#ifdef USE_CUDA
                Data stagedIndex;
                if (!paged && kvMemConfig.enabled && sequence >= 32 && blockCache &&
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
                if (sequence >= 256 && qsaQueryStart >= 0 && threadTpRank >= 0 && threadTpOwner &&
                    threadTpOwner->AttnWidth() == 4 &&
                    completeKeyBlocks > (this->indexerBudget / ratio) &&
                    !FastllmCudaGraphIsCapturingFast()) {
                    const int outputWidth = this->indexerBudget + ratio - 1;
                    auto ensureQsaIndices = [&]() {
                        if (qsaIndices.dims != std::vector<int>({sequence, outputWidth}) ||
                            qsaIndices.dataDevice != DataDevice::CUDA || !qsaIndices.cudaData) {
                            qsaIndices.dataType = DataType::INT32;
                            qsaIndices.UpdateUnitSize();
                            qsaIndices.Resize({sequence, outputWidth});
                            qsaIndices.ToDevice(DataDevice::CUDA, query.dataDeviceIds, false);
                            qsaIndices.Allocate(false);
                        }
                    };
                    if (qsaLayerSplitTp4) {
                        ensureQsaIndices();
                        const int pairGroup = threadTpRank >> 1;
                        const int localRank = threadTpRank & 1;
                        const int peerRank = threadTpRank ^ 1;
                        if (g_allowPendingQsaAsync && useSparseAttention) {
                            tp4Selected = FastllmCudaQwen4QSASelectTp2Begin(
                                threadTpRank, peerRank, localRank, threadTpOwner->devices.data(),
                                query, *blockCache, qsaIndices, keyLength,
                                this->indexerHeads, this->indexerHeadDim,
                                this->indexerBudget, ratio, qsaQueryStart);
                            if (tp4Selected) {
                                g_pendingQsaAsync = {true, true, threadTpRank, peerRank, pairGroup,
                                    threadTpOwner->devices.data(), &qsaIndices, sequence, keyLength,
                                    this->indexerBudget, ratio, qsaQueryStart, threadTpOwner};
                            }
                        } else {
                            struct PairCtx { ThreadTpState *tp; int group; } pairCtx{threadTpOwner, pairGroup};
                            tp4Selected = FastllmCudaQwen4QSASelectTp2(
                                threadTpRank, peerRank, localRank, threadTpOwner->devices.data(),
                                query, *blockCache, qsaIndices, keyLength,
                                this->indexerHeads, this->indexerHeadDim,
                                this->indexerBudget, ratio, qsaQueryStart,
                                [](void *p) { auto *c = static_cast<PairCtx *>(p); c->tp->PairBarrier(c->group); }, &pairCtx);
                        }
                    } else if (g_allowPendingQsaAsync && useSparseAttention) {
                        // Wave 3D-B1: Lazy qsaIndices — PairSplitSparsePrefillFromQsaAsync consumes dQsaSel directly,
                        // saving 64.1 MiB at 8K and 96.1 MiB at 12K! Allocate only if fallback Finish runs.
                        tp4Selected = FastllmCudaQwen4QSASelectTp4Begin(
                            threadTpRank, threadTpOwner->devices.data(),
                            query, *blockCache, qsaIndices, keyLength,
                            this->indexerHeads, this->indexerHeadDim,
                            this->indexerBudget, ratio, qsaQueryStart);
                        if (tp4Selected) {
                            g_pendingQsaAsync = {true, false, threadTpRank, -1, 0,
                                threadTpOwner->devices.data(), &qsaIndices, sequence, keyLength,
                                this->indexerBudget, ratio, qsaQueryStart, threadTpOwner};
                        }
                    } else {
                        ensureQsaIndices();
                        tp4Selected = FastllmCudaQwen4QSASelectTp4(
                            threadTpRank, threadTpOwner->devices.data(),
                            query, *blockCache, qsaIndices, keyLength,
                            this->indexerHeads, this->indexerHeadDim,
                            this->indexerBudget, ratio, qsaQueryStart,
                            [](void *p) { static_cast<ThreadTpState *>(p)->AttnBarrier(); }, threadTpOwner);
                    }
                }
                const int tpSize = ThreadTpWorldSize();
                if (!tp4Selected && !qsaLayerSplitTp4 && tpSize >= 2 && tpSize <= sequence &&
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
                    if (ThreadTpAttnAllTrue(localOk) &&
                        ThreadTpExchangeQsaSlices(selected, rowStarts, rowCounts) &&
                        FastllmCudaQwen4ExpandSelectedBlocks(
                            selected, keyLength, qsaQueryStart, ratio, qsaIndices, nullptr, 0)) {
                        shardedSelected = true;
                    }
                }
#endif
                if (!tp4Selected && !shardedSelected) {
                    Qwen4QSASelect(
                        query, *scoreKeys, keyLength,
                        this->indexerHeads, this->indexerHeadDim,
                        this->indexerBudget, ratio, qsaIndices,
                        qsaQueryStart);
                }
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
            if (paged) {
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
                FastllmCudaQwen4AppendPagedIndex(currentKeysFloat, currentPositionsFloat,
                    this->weight[indexer + "k_layernorm.weight"], previousLength, axes,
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
        if (skipSelection || keyLength <= this->indexerBudget) {
            if (skipSelection || baseMask.dims.empty()) {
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
            bool tp4Selected = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (useSparseAttention && sequence >= 256 && threadTpRank >= 0 && threadTpOwner &&
                threadTpOwner->AttnWidth() == 4 &&
                completeKeyBlocks > (this->indexerBudget / this->indexerCompressRatio)) {
                const int outputWidth = this->indexerBudget + this->indexerCompressRatio - 1;
                qsaIndices.dataType = DataType::INT32;
                qsaIndices.UpdateUnitSize();
                qsaIndices.Resize({sequence, outputWidth});
                qsaIndices.ToDevice(DataDevice::CUDA, query.dataDeviceIds, false);
                qsaIndices.Allocate(false);
                if (qsaLayerSplitTp4) {
                    const int pairGroup = threadTpRank >> 1;
                    const int localRank = threadTpRank & 1;
                    const int peerRank = threadTpRank ^ 1;
                    if (g_allowPendingQsaAsync && useSparseAttention) {
                        tp4Selected = FastllmCudaQwen4QSASelectTp2Begin(
                            threadTpRank, peerRank, localRank, threadTpOwner->devices.data(),
                            query, *cacheTensor, qsaIndices, keyLength,
                            this->indexerHeads, this->indexerHeadDim,
                            this->indexerBudget, this->indexerCompressRatio, previousLength);
                        if (tp4Selected) {
                            g_pendingQsaAsync = {true, true, threadTpRank, peerRank, pairGroup,
                                threadTpOwner->devices.data(), &qsaIndices, sequence, keyLength,
                                this->indexerBudget, this->indexerCompressRatio, previousLength, threadTpOwner};
                        }
                    } else {
                        struct PairCtx { ThreadTpState *tp; int group; } pairCtx{threadTpOwner, pairGroup};
                        tp4Selected = FastllmCudaQwen4QSASelectTp2(
                            threadTpRank, peerRank, localRank, threadTpOwner->devices.data(),
                            query, *cacheTensor, qsaIndices, keyLength,
                            this->indexerHeads, this->indexerHeadDim,
                            this->indexerBudget, this->indexerCompressRatio, previousLength,
                            [](void *p) { auto *c = static_cast<PairCtx *>(p); c->tp->PairBarrier(c->group); }, &pairCtx);
                    }
                } else if (g_allowPendingQsaAsync && useSparseAttention) {
                    tp4Selected = FastllmCudaQwen4QSASelectTp4Begin(
                        threadTpRank, threadTpOwner->devices.data(),
                        query, *cacheTensor, qsaIndices, keyLength,
                        this->indexerHeads, this->indexerHeadDim,
                        this->indexerBudget, this->indexerCompressRatio, previousLength);
                    if (tp4Selected) {
                        g_pendingQsaAsync = {true, false, threadTpRank, -1, 0,
                            threadTpOwner->devices.data(), &qsaIndices, sequence, keyLength,
                            this->indexerBudget, this->indexerCompressRatio, previousLength, threadTpOwner};
                    }
                } else {
                    tp4Selected = FastllmCudaQwen4QSASelectTp4(
                        threadTpRank, threadTpOwner->devices.data(),
                        query, *cacheTensor, qsaIndices, keyLength,
                        this->indexerHeads, this->indexerHeadDim,
                        this->indexerBudget, this->indexerCompressRatio, previousLength,
                        [](void *p) { static_cast<ThreadTpState *>(p)->AttnBarrier(); }, threadTpOwner);
                }
            }
#endif
            if (!tp4Selected) {
                Qwen4QSASelect(
                    query, *cacheTensor, keyLength,
                    this->indexerHeads, this->indexerHeadDim,
                    this->indexerBudget,
                    this->indexerCompressRatio, qsaIndices,
                    sequence > 1 ? previousLength : -1);
            }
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
                                          Data *outputProjectionInput) {
        RunFullAttentionWithPrefix(
            layer,
            languagePrefix + "layers." + std::to_string(layer) +
                ".self_attn.",
            input, attentionMask, positionIds,
            qsaDeviceCompatibleMask, pastKey, pastValue, state, output,
            qsaRawKeyCapture, decodeReserveTokens, projections, outputProjectionInput);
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
                                          bool skipOutput) {
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        if (!IsActiveFullAttentionLayer(stateLayer)) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (g_qwen4SpHcPipe && g_qwen4SpHcPipe->runAttnHcH1Fn && !g_qwen4SpHcPipe->attnHcH1Done) {
                g_qwen4SpHcPipe->runAttnHcH1Fn(g_qwen4SpHcPipe->runAttnHcH1Ctx);
                g_qwen4SpHcPipe->attnHcH1Done = true;
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, 1);
            }
            if (g_qwen4SpHcPipe && g_qwen4SpHcPipe->pendingAgSlot && *g_qwen4SpHcPipe->pendingAgSlot >= 0) {
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, *g_qwen4SpHcPipe->pendingAgSlot);
                *g_qwen4SpHcPipe->pendingAgSlot = -1;
            }
#endif
            if (!skipOutput) {
#ifdef USE_CUDA
                const int device = threadTpOwner->devices[threadTpRank];
                AssertInFastLLM(qwen4::PrepareOutput(output, dataType, {batch, sequence, embed_dim}, device),
                    "Qwen4 QSA Layer-Split zero stub allocation failed.");
                FastllmCudaMemset0(output.cudaData, output.GetBytes());
#if !defined(USE_ROCM)
                if (g_qwen4SpHcPipe && g_qwen4SpHcPipe->canPreRs0 && !outputProjectionInput &&
                    batch == 1 && sequence == g_qwen4SpHcPipe->totalRows &&
                    dataType == DataType::FLOAT16) {
                    AssertInFastLLM(FastllmCudaQwen4Tp4P2PArBeginOverlap(g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs) &&
                        FastllmCudaQwen4Tp4P2PSpReduceScatterAsync(
                            g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs, output.cudaData,
                            g_qwen4SpHcPipe->halfSpRows, 0, g_qwen4SpHcPipe->halfSpRows, embed_dim, 0,
                            g_qwen4SpHcPipe->barrierFn, g_qwen4SpHcPipe->barrierCtx),
                        "Qwen4 SP-HC QSA inactive pre-RS H0 failed.");
                    *g_qwen4SpHcPipe->preStartedRs0Slot = 0;
                    deferredPrefillAllReduceData = &output;
                    return;
                }
#endif
#else
                output.dataType = dataType;
                output.UpdateUnitSize();
                output.Resize({batch, sequence, embed_dim});
                output.Allocate(0.0f);
#endif
#ifdef USE_CUDA
                if (threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
#endif
                ThreadTpAllReduce(output);
            }
            return;
        }
        const int previousLength = pastKey.dims.empty() ? 0 : pastKey.dims[1];
        static const bool subProf = std::getenv("FASTLLM_QWEN4_SUB_PROFILE") != nullptr;
        const bool doSub = subProf && (threadTpRank <= 0) && sequence >= 512 && !skipOutput && stateLayer < this->block_cnt;
        auto subNow = [&]() {
            if (doSub) ForceDeviceSync();
            return std::chrono::steady_clock::now();
        };
        auto subMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        static double sQsaMask = 0, sQsaQkv = 0, sQsaAttn = 0, sQsaOut = 0, sQsaAr = 0;
        static int sQsaLayers = 0;
        const auto qT0 = subNow();
        Data typedInput;
        Qwen4PrefillTemporaries({&typedInput});
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool hasPrecomputedKv = skipOutput && g_qwen4MtpPrecomputedKv &&
            g_qwen4MtpPrecomputedKv->key && g_qwen4MtpPrecomputedKv->value &&
            g_qwen4MtpPrecomputedKv->rawIdxKeys &&
            g_qwen4MtpPrecomputedKv->key->cudaData != nullptr &&
            g_qwen4MtpPrecomputedKv->value->cudaData != nullptr;
        if (hasPrecomputedKv) {
            typedInput.dataDevice = input.dataDevice;
            typedInput.dataDeviceIds = input.dataDeviceIds;
            typedInput.dataType = input.dataType;
            typedInput.dims = input.dims;
        } else
#endif
        {
            Qwen4AttentionInput(input, typedInput, this->dataType);
        }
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
        bool qkvProjectedH0 = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool hasDeferredAttnHcH1 = g_qwen4SpHcPipe && g_qwen4SpHcPipe->runAttnHcH1Fn && !g_qwen4SpHcPipe->attnHcH1Done;
        const bool hasPendingAg = g_qwen4SpHcPipe && g_qwen4SpHcPipe->pendingAgSlot && *g_qwen4SpHcPipe->pendingAgSlot >= 0;
        if ((hasDeferredAttnHcH1 || hasPendingAg) &&
            !skipOutput && !projections && batch == 1 && sequence == g_qwen4SpHcPipe->totalRows &&
            typedInput.dataDevice == DataDevice::CUDA && typedInput.dataType == DataType::FLOAT16 &&
            typedInput.dims.size() == 3 && typedInput.dims[0] == 1 && typedInput.dims[1] == sequence) {
            const int halfTotal = sequence / 2;
            const int dev = typedInput.dataDeviceIds.front();
            const int inW = typedInput.dims[2];
            const int qW = this->weight[attention + "q_proj.weight"].dims[0];
            const int kW = this->weight[attention + "k_proj.weight"].dims[0];
            const int vW = this->weight[attention + "v_proj.weight"].dims[0];
            auto prepHalfDst = [&](Data &d, int cols) {
                d.FreeSpace(); d.dataType = DataType::FLOAT16; d.UpdateUnitSize();
                d.Resize({1, sequence, cols}); d.ToDevice(DataDevice::CUDA, {dev}, false); d.Allocate(false);
            };
            prepHalfDst(qGate, qW);
            prepHalfDst(key, kW);
            prepHalfDst(value, vW);
            auto makeSlice = [&](Data &v, const Data &src, int rowOff, int cols) {
                v.isFake = false; v.cudaDataBorrowed = true; v.multiDeviceData = false;
                v.dataDevice = DataDevice::CUDA; v.dataDeviceIds = {dev};
                v.dataType = DataType::FLOAT16; v.UpdateUnitSize();
                v.dims = {1, halfTotal, cols}; v.strides = {size_t(halfTotal) * cols, size_t(cols), 1};
                v.expansionDims.clear(); v.expansionSize = size_t(halfTotal) * cols;
                v.expansionBytes = v.expansionSize * sizeof(uint16_t);
                v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(rowOff) * cols * sizeof(uint16_t);
            };
            Data in0, q0, k0, v0;
            makeSlice(in0, typedInput, 0, inW);
            makeSlice(q0, qGate, 0, qW);
            makeSlice(k0, key, 0, kW);
            makeSlice(v0, value, 0, vW);
            if (hasDeferredAttnHcH1) {
                // Wave 3C: q_proj(H0) hides prev MoE RS(H1) -> AttnHc(H1)+AG(1) -> k/v_proj(H0) hides AG(1)!
                Linear(in0, this->weight[attention + "q_proj.weight"], Data(), q0);
                g_qwen4SpHcPipe->runAttnHcH1Fn(g_qwen4SpHcPipe->runAttnHcH1Ctx);
                g_qwen4SpHcPipe->attnHcH1Done = true;
                Linear(in0, this->weight[attention + "k_proj.weight"], Data(), k0);
                Linear(in0, this->weight[attention + "v_proj.weight"], Data(), v0);
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, 1);
            } else {
                FullAttentionProjections prep0{&q0, &k0, &v0};
                // Overlap QKV(Half 0) with MLP-HC AG(Half 1)!
                ProjectFullAttention(attention, in0, prep0);
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, *g_qwen4SpHcPipe->pendingAgSlot);
                *g_qwen4SpHcPipe->pendingAgSlot = -1;
            }
            qkvProjectedH0 = true;
        } else {
            if (hasDeferredAttnHcH1) {
                g_qwen4SpHcPipe->runAttnHcH1Fn(g_qwen4SpHcPipe->runAttnHcH1Ctx);
                g_qwen4SpHcPipe->attnHcH1Done = true;
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, 1);
            }
            if (hasPendingAg) {
                FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, *g_qwen4SpHcPipe->pendingAgSlot);
                *g_qwen4SpHcPipe->pendingAgSlot = -1;
            }
        }
        if (!projections && !skipOutput && !qkvProjectedH0 && sequence > 1 && !qwen4MtpDecodeEquivalentTarget &&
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
        g_allowPendingQsaAsync = !skipOutput;
#endif
        BuildQSAMask(stateLayer, attention, typedInput,
                     attentionMask, positionIds,
                     previousLength, qsaDeviceCompatibleMask,
                     state, qsaMask, qsaIndices, qsaRawKeyCapture, false,
                     preprojectedAll ? &indexProjected : nullptr, skipOutput);
        indexProjected.FreeSpace();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        g_allowPendingQsaAsync = false;
#endif
        const auto qT1 = subNow();

        if (projections) {
            qGate.CopyFrom(*projections->queryGate);
            key.CopyFrom(*projections->key);
            value.CopyFrom(*projections->value);
        } else if (preprojectedAll) {
            // Q/K/V already projected alongside index_qk_proj via TryProjectQsaWithIndexer.
        } else if (skipOutput) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (hasPrecomputedKv) {
                std::swap(key, *g_qwen4MtpPrecomputedKv->key);
                std::swap(value, *g_qwen4MtpPrecomputedKv->value);
            } else
#endif
            {
                Linear(typedInput, this->weight[attention + "k_proj.weight"], Data(), key);
                Linear(typedInput, this->weight[attention + "v_proj.weight"], Data(), value);
            }
        } else if (qkvProjectedH0) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const int halfTotal = sequence / 2;
            const int dev = typedInput.dataDeviceIds.front();
            const int inW = typedInput.dims[2];
            const int qW = qGate.dims[2], kW = key.dims[2], vW = value.dims[2];
            auto makeSlice = [&](Data &v, const Data &src, int rowOff, int cols) {
                v.isFake = false; v.cudaDataBorrowed = true; v.multiDeviceData = false;
                v.dataDevice = DataDevice::CUDA; v.dataDeviceIds = {dev};
                v.dataType = DataType::FLOAT16; v.UpdateUnitSize();
                v.dims = {1, halfTotal, cols}; v.strides = {size_t(halfTotal) * cols, size_t(cols), 1};
                v.expansionDims.clear(); v.expansionSize = size_t(halfTotal) * cols;
                v.expansionBytes = v.expansionSize * sizeof(uint16_t);
                v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(rowOff) * cols * sizeof(uint16_t);
            };
            Data in1, q1, k1, v1;
            makeSlice(in1, typedInput, halfTotal, inW);
            makeSlice(q1, qGate, halfTotal, qW);
            makeSlice(k1, key, halfTotal, kW);
            makeSlice(v1, value, halfTotal, vW);
            FullAttentionProjections prep1{&q1, &k1, &v1};
            // Overlap QKV(Half 1) + AttentionPrepare with Async QSA P2P DMA!
            ProjectFullAttention(attention, in1, prep1);
#endif
        } else {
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
        if (kvMemConfig.enabled && previousLength == 0)
            PrepareQsaKvMemCache(stateLayer, key, keyCacheDesc.dims[0],
                                maxBatch > 1 ? state.kvMemTokens : 0, pastKey, pastValue);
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
        if (!GetKVCacheInCPU() && key.dataDevice == DataDevice::CUDA &&
            value.dataDevice == DataDevice::CUDA) {
            pastKey.ToDevice(DataDevice::CUDA, key.dataDeviceIds, previousLength > 0);
            pastValue.ToDevice(DataDevice::CUDA, value.dataDeviceIds, previousLength > 0);
        }
        if (!GetKVCacheInCPU() && (skipOutput ? key.dataDevice == DataDevice::CUDA : qGate.dataDevice == DataDevice::CUDA)) {
            const auto &devIds = skipOutput ? key.dataDeviceIds : qGate.dataDeviceIds;
            Qwen4CudaDeviceGuard deviceGuard(devIds);
            Data &qNorm = this->weight[attention + "q_norm.weight"];
            Data &kNorm = this->weight[attention + "k_norm.weight"];
            if (!qGate.dims.empty()) qNorm.ToDevice(DataDevice::CUDA, devIds);
            kNorm.ToDevice(DataDevice::CUDA, devIds);
            const Data *positions = &positionIds;
            Data cudaPositions;
            if (positionIds.dataDevice != DataDevice::CUDA) {
                cudaPositions.CopyFrom(positionIds);
                cudaPositions.ToDevice(DataDevice::CUDA, devIds);
                positions = &cudaPositions;
            }
            const bool skipGateCopy = batch == 1 && sequence >= 32 &&
                qsaDeviceCompatibleMask && !qsaIndices.dims.empty() && qGate.dataType == FLOAT16;
            fusedPrepared = FastllmCudaQwen4AttentionPrepare(
                qGate, key, value, qNorm, kNorm, *positions,
                query, gate, pastKey, pastValue, this->head_dim, this->rotary_dim,
                this->mropeSections[1], this->mropeSections[2],
                this->rms_norm_eps, this->rope_base, previousLength, skipGateCopy);
        }
#endif
        bool appendedWithStridedCudaCache = fusedPrepared;
        if (!fusedPrepared) {
            if (!qGate.dims.empty()) {
                qGate.Reshape({batch, sequence, -1, this->head_dim * 2});
                Split(qGate, -1, 0, this->head_dim, query);
                Split(qGate, -1, this->head_dim, this->head_dim * 2, gate);
                gate.Reshape({batch, sequence, -1});
            }

            key.Reshape({batch, sequence, -1, this->head_dim});
            value.Reshape({batch, sequence, -1, this->head_dim});

            if (!qGate.dims.empty()) {
                RMSNorm(query, this->weight[attention + "q_norm.weight"],
                        this->rms_norm_eps, query);
            }
            RMSNorm(key, this->weight[attention + "k_norm.weight"],
                    this->rms_norm_eps, key);
            if (!qGate.dims.empty()) {
                ApplyTextRotary(query, positionIds);
            }
            ApplyTextRotary(key, positionIds);

            if (!qGate.dims.empty()) {
                PermuteSelf(query, {0, 2, 1, 3});
            }
            PermuteSelf(key, {0, 2, 1, 3});
            PermuteSelf(value, {0, 2, 1, 3});
            if (!qGate.dims.empty()) {
                query.Reshape({-1, sequence, this->head_dim});
            }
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
        if (skipOutput) {
            if (packedGate) qGate.FreeSpace();
            return;
        }
        const auto qT2 = subNow();

        Data context, gatedContext;
        Qwen4PrefillTemporaries({&context, &gatedContext});
        bool fusedOutput = false;
        bool fusedOutProj = false;
        const int attentionGroup = query.dims[0] / pastKey.dims[0];
        const float attentionScale =
            1.0f / std::sqrt((float)this->head_dim);
        Data *keyRows = &pastKey, *valueRows = &pastValue;
#ifdef USE_CUDA
        std::unique_ptr<Qwen4TieredPrefillView> tieredView;
        if (sequence > 1 && !qwen4MtpDecodeEquivalentTarget && qsaDeviceCompatibleMask &&
            pastKey.dataType != FP4_E2M1 && !FastllmCudaGraphIsCapturingFast()) {
            if (auto *storage = Qwen4GetKvMem(pastKey)) {
                tieredView = std::make_unique<Qwen4TieredPrefillView>();
                if (servingCache && pastKey.dataDeviceIds.size() == 1) {
                    std::lock_guard<std::mutex> lock(servingCache->qsaMutex);
                    auto it = servingCache->kvPrefillWorkspaces.find(pastKey.dataDeviceIds.front());
                    if (it != servingCache->kvPrefillWorkspaces.end())
                        tieredView->workspace = it->second.workspace;
                }
                const bool sparse = batch == 1 && sequence >= 32 && !qsaIndices.dims.empty() &&
                    query.dataDevice == CUDA && query.dataType == FLOAT16 &&
                    previousLength >= std::max(indexerBudget, kQwen4SparsePrefillMinContext);
                tieredView->Bind(*storage, pastKey, sparse);
                keyRows = &tieredView->kv[0];
                valueRows = &tieredView->kv[1];
            }
        }
#endif
        const bool pairSplitKv = Qwen4IsPagedKV(pastKey) && pastKey.pagedKVCacheData &&
            pastKey.pagedKVCacheData->kvShardHalf >= 0 && threadTpRank >= 0 &&
            threadTpOwner && threadTpOwner->AttnWidth() == 4;
        bool fusedQsaAsync = false;
        bool qsaMidOProjH0Done = false;
        Data qsaMidOWScr;
        Data *qsaMidOWPtr = nullptr;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (g_pendingQsaAsync.active) {
            PendingQsaAsync p = g_pendingQsaAsync;
            g_pendingQsaAsync.active = false;
            auto *tp = static_cast<ThreadTpState *>(p.tpOwner);
            if (!p.isTp2 && pairSplitKv && batch == 1 && qsaDeviceCompatibleMask &&
                query.dataDevice == DataDevice::CUDA && p.compressRatio == 4 && p.queryStart >= 0 &&
                FastllmCudaRuntimeArch() == 75 && !FastllmCudaGraphIsCapturingFast()) {
                Qwen4CudaDeviceGuard deviceGuard(query.dataDeviceIds);
                struct PairCtx { ThreadTpState *tp; int group; } pairCtx{tp, p.rank >> 1};
                auto tp4Bar = [](void *c) { static_cast<ThreadTpState *>(c)->AttnBarrier(); };
                auto pairBar = [](void *c) { auto *x = static_cast<PairCtx *>(c); x->tp->PairBarrier(x->group); };
                Data &oWeightPre = this->weight[attention + "o_proj.weight"];
                const bool useMidQsaMlp = g_qwen4SpHcPipe && g_qwen4SpHcPipe->runMlpHcH0Fn &&
                    g_qwen4SpHcPipe->canPreRs0 && !outputProjectionInput &&
                    sequence == g_qwen4SpHcPipe->totalRows && (sequence % 2) == 0 &&
                    oWeightPre.dims.size() == 2 && gate.dataDevice == DataDevice::CUDA &&
                    gate.dataType == DataType::FLOAT16 &&
                    gate.Count(0) == size_t(sequence) * oWeightPre.dims[1];
                if (useMidQsaMlp) {
                    const int dev = query.dataDeviceIds.front();
                    const int halfTotal = sequence / 2;
                    const int oInW = oWeightPre.dims[1];
                    const int oOutW = oWeightPre.dims[0];
                    if (output.dataDevice != DataDevice::CUDA || output.dataType != DataType::FLOAT16 ||
                        output.dims != std::vector<int>({1, sequence, oOutW}) || !output.cudaData ||
                        output.expansionBytes < size_t(sequence) * oOutW * sizeof(uint16_t)) {
                        output.FreeSpace(); output.dataType = DataType::FLOAT16; output.UpdateUnitSize();
                        output.Resize({1, sequence, oOutW}); output.ToDevice(DataDevice::CUDA, {dev}, false); output.Allocate(false);
                    }
                    qsaMidOWPtr = &oWeightPre;
                    if (oWeightPre.dataType == DataType::FP8_E4M3_BLOCK_128) {
                        if (Data *d = qwen4::HyperPrefillWeight(oWeightPre, qsaMidOWScr, dev)) qsaMidOWPtr = d;
                    }
                    auto onHalf0Ready = [&]() {
                        auto makeSlice = [&](Data &v, const Data &src, int rowOff, int cols) {
                            v.isFake = false; v.cudaDataBorrowed = true; v.multiDeviceData = false;
                            v.dataDevice = DataDevice::CUDA; v.dataDeviceIds = {dev};
                            v.dataType = DataType::FLOAT16; v.UpdateUnitSize();
                            v.dims = {1, halfTotal, cols}; v.strides = {size_t(halfTotal) * cols, size_t(cols), 1};
                            v.expansionDims.clear(); v.expansionSize = size_t(halfTotal) * cols;
                            v.expansionBytes = v.expansionSize * sizeof(uint16_t);
                            v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(rowOff) * cols * sizeof(uint16_t);
                        };
                        Data oIn0, oOut0;
                        makeSlice(oIn0, gatedContext, 0, oInW);
                        makeSlice(oOut0, output, 0, oOutW);
                        Linear(oIn0, *qsaMidOWPtr, Data(), oOut0);
                        AssertInFastLLM(FastllmCudaQwen4Tp4P2PArBeginOverlap(g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs) &&
                            FastllmCudaQwen4Tp4P2PSpReduceScatterAsync(
                                g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs, output.cudaData,
                                g_qwen4SpHcPipe->halfSpRows, 0, g_qwen4SpHcPipe->halfSpRows, oOutW, 0,
                                g_qwen4SpHcPipe->barrierFn, g_qwen4SpHcPipe->barrierCtx),
                            "Qwen4 Mid-HC QSA pre-RS H0 failed.");
                        qsaMidOProjH0Done = true;
                    };
                    auto onQuarter2Ready = [&]() {
                        g_qwen4SpHcPipe->runMlpHcH0Fn(g_qwen4SpHcPipe->runMlpHcH0Ctx);
                        g_qwen4SpHcPipe->mlpHcH0Done = true;
                    };
                    fusedQsaAsync = FastllmCudaQwen4PairSplitSparsePrefillFromQsaAsync(
                        p.rank, p.devices4, query, pastKey, pastValue, &gate, gatedContext,
                        attentionScale, p.rows, p.keyLength, p.tokenBudget, p.compressRatio, p.queryStart,
                        tp4Bar, tp, pairBar, &pairCtx,
                        [](void *c) { (*static_cast<decltype(onHalf0Ready)*>(c))(); }, &onHalf0Ready,
                        [](void *c) { (*static_cast<decltype(onQuarter2Ready)*>(c))(); }, &onQuarter2Ready);
                } else {
                    fusedQsaAsync = FastllmCudaQwen4PairSplitSparsePrefillFromQsaAsync(
                        p.rank, p.devices4, query, pastKey, pastValue, &gate, gatedContext,
                        attentionScale, p.rows, p.keyLength, p.tokenBudget, p.compressRatio, p.queryStart,
                        tp4Bar, tp, pairBar, &pairCtx);
                }
                if (fusedQsaAsync) fusedOutput = true;
            }
            if (!fusedQsaAsync) {
                const int fallbackW = p.tokenBudget + p.compressRatio - 1;
                if (p.indices->dims != std::vector<int>({p.rows, fallbackW}) ||
                    p.indices->dataDevice != DataDevice::CUDA || !p.indices->cudaData) {
                    p.indices->dataType = DataType::INT32;
                    p.indices->UpdateUnitSize();
                    p.indices->Resize({p.rows, fallbackW});
                    p.indices->ToDevice(DataDevice::CUDA, query.dataDeviceIds, false);
                    p.indices->Allocate(false);
                }
                bool ok = false;
                if (p.isTp2) {
                    struct PairCtx { ThreadTpState *tp; int group; } pairCtx{tp, p.pairGroup};
                    ok = FastllmCudaQwen4QSASelectTp2Finish(
                        p.rank, p.peerRank, p.devices4, *p.indices,
                        p.rows, p.keyLength, p.tokenBudget, p.compressRatio, p.queryStart,
                        [](void *c) { auto *x = static_cast<PairCtx *>(c); x->tp->PairBarrier(x->group); }, &pairCtx);
                } else {
                    ok = FastllmCudaQwen4QSASelectTp4Finish(
                        p.rank, p.devices4, *p.indices,
                        p.rows, p.keyLength, p.tokenBudget, p.compressRatio, p.queryStart,
                        [](void *c) { static_cast<ThreadTpState *>(c)->AttnBarrier(); }, tp);
                }
                AssertInFastLLM(ok, "Qwen4 async TP QSA select finish failed.");
            }
        }
#endif
        if (fusedQsaAsync) {
            // Already computed directly from dQsaSel via PlanDirectBq4 + 4-quarter P2P G8Bq4Bn32V2!
        } else if (!qsaIndices.dims.empty()) {
            bool contextReady = false;
#ifdef USE_CUDA
            if (batch == 1 && qsaDeviceCompatibleMask && query.dataDevice == DataDevice::CUDA) {
                Qwen4CudaDeviceGuard deviceGuard(query.dataDeviceIds);
                if (pairSplitKv) {
#if !defined(USE_ROCM)
                    if (packedGate) unpackGate();
                    struct PairCtx { ThreadTpState *tp; int group; } pairCtx{threadTpOwner, threadTpRank >> 1};
                    auto pairBar = [](void *c) { auto *x = static_cast<PairCtx *>(c); x->tp->PairBarrier(x->group); };
                    // On SM75, PairSplitSparsePrefill already handles causal prefix rows directly in 130 TFLOP/s
                    // FlashAttention with fused gate and zero dense gather or 16MB CPU/GPU mask!
                    fusedOutput = FastllmCudaQwen4PairSplitSparsePrefill(
                        threadTpRank, threadTpOwner->devices.data(),
                        query, pastKey, pastValue, qsaIndices, &gate, gatedContext,
                        attentionScale, pairBar, &pairCtx);
                    if (!fusedOutput) {
                        contextReady = FastllmCudaQwen4CausalPrefillPairSplit(
                            threadTpRank, threadTpOwner->devices.data(),
                            query, pastKey, pastValue, qsaIndices, context, attentionGroup,
                            attentionScale, previousLength,
                            std::max(this->indexerBudget, kQwen4SparsePrefillMinContext),
                            pairBar, &pairCtx);
                    }
                    AssertInFastLLM(contextReady || fusedOutput,
                        "Qwen4 Pair-Split-KV sparse prefill failed.\n");
#endif
                } else {
                if (sequence > 1 && !(tieredView && tieredView->tileSource)) {
                    if (!outputProjectionInput) {
                        fusedOutProj = qwen4::TryGatedSparsePrefillOutProj(
                            query, *keyRows, *valueRows, qsaIndices, packedGate ? qGate : gate,
                            this->weight[attention + "o_proj.weight"], output, attentionScale);
                        fusedOutput = fusedOutProj;
                    }
                    if (!fusedOutput) {
                        if (packedGate && FastllmCudaRuntimeArch() == 75) unpackGate();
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
            if (!pairSplitKv && Qwen4IsPagedKV(readKey) && qsaDeviceCompatibleMask && qsaMask.dims.empty() &&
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
                bool ranDensePairFlash = false;
#if !defined(USE_ROCM)
                if (pairSplitKv && batch == 1 && sequence >= 32 && pastKey.dims[1] <= 2052 &&
                    qsaDeviceCompatibleMask && qsaMask.dims.empty() && query.dataDevice == DataDevice::CUDA) {
                    Qwen4CudaDeviceGuard deviceGuard(query.dataDeviceIds);
                    struct PairCtx { ThreadTpState *tp; int group; } pairCtx{threadTpOwner, threadTpRank >> 1};
                    auto pairBar = [](void *c) { auto *x = static_cast<PairCtx *>(c); x->tp->PairBarrier(x->group); };
                    if (FastllmCudaQwen4PairSplitDenseCausalPrefill(
                            threadTpRank, threadTpOwner->devices.data(),
                            query, pastKey, pastValue, &gate, gatedContext,
                            attentionScale, previousLength, pairBar, &pairCtx)) {
                        fusedOutput = true;
                        ranDensePairFlash = true;
                    }
                }
#endif
                if (!ranDensePairFlash) {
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
#if !defined(USE_ROCM)
                if (pairSplitKv) {
                    struct PairCtx { ThreadTpState *tp; int group; } pairCtx{threadTpOwner, threadTpRank >> 1};
                    auto pairBar = [](void *c) { auto *x = static_cast<PairCtx *>(c); x->tp->PairBarrier(x->group); };
                    AssertInFastLLM(FastllmCudaQwen4GatherKVPairSplit(
                                        threadTpRank, threadTpOwner->devices.data(),
                                        readKey, readValue, indices, denseKey, denseValue,
                                        pairBar, &pairCtx),
                                    "Qwen4 pair-split masked paged attention gather failed.\n");
                } else
#endif
                {
                    AssertInFastLLM(FastllmCudaQwen4GatherKV(readKey, readValue, indices, denseKey, denseValue),
                                    "Qwen4 masked paged attention gather failed.\n");
                }
                if (pairSplitKv && qsaMask.dims.empty() && sequence > 1 && qsaDeviceCompatibleMask) {
                    Data causal = Qwen4BuildCausalMask(previousLength, sequence);
                    causal.ToDevice(DataDevice::CUDA, query.dataDeviceIds);
                    ToDataType(causal, qsaMask, query.dataType);
                }
                const int maskType = !pairSplitKv && readKey.kvMemCache && qsaDeviceCompatibleMask && qsaMask.dims.empty() ? 0 : 1;
                Attention(query, denseKey, denseValue, qsaMask, context, attentionGroup, attentionScale, maskType);
                }
#endif
            }
        } else {
            Attention(query, *keyRows, *valueRows, qsaMask, context,
                      attentionGroup, attentionScale, 1);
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
        const auto qT3 = subNow();
        if (!fusedOutProj) {
            Data &oSrc = fusedOutput ? gatedContext : context;
            Data &oWeight = this->weight[attention + "o_proj.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (g_qwen4SpHcPipe && g_qwen4SpHcPipe->canPreRs0 && batch == 1 &&
                sequence == g_qwen4SpHcPipe->totalRows &&
                oSrc.dataDevice == DataDevice::CUDA && oSrc.dataType == DataType::FLOAT16 &&
                oWeight.dims.size() == 2 && oSrc.Count(0) == size_t(sequence) * oWeight.dims[1]) {
                const int halfTotal = sequence / 2;
                const int dev = oSrc.dataDeviceIds.front();
                const int oInW = oWeight.dims[1];
                const int oOutW = oWeight.dims[0];
                if (output.dataDevice != DataDevice::CUDA || output.dataType != DataType::FLOAT16 ||
                    output.dims != std::vector<int>({1, sequence, oOutW}) || !output.cudaData ||
                    output.expansionBytes < size_t(sequence) * oOutW * sizeof(uint16_t)) {
                    output.FreeSpace(); output.dataType = DataType::FLOAT16; output.UpdateUnitSize();
                    output.Resize({1, sequence, oOutW}); output.ToDevice(DataDevice::CUDA, {dev}, false); output.Allocate(false);
                }
                auto makeSlice = [&](Data &v, const Data &src, int rowOff, int cols) {
                    v.isFake = false; v.cudaDataBorrowed = true; v.multiDeviceData = false;
                    v.dataDevice = DataDevice::CUDA; v.dataDeviceIds = {dev};
                    v.dataType = DataType::FLOAT16; v.UpdateUnitSize();
                    v.dims = {1, halfTotal, cols}; v.strides = {size_t(halfTotal) * cols, size_t(cols), 1};
                    v.expansionDims.clear(); v.expansionSize = size_t(halfTotal) * cols;
                    v.expansionBytes = v.expansionSize * sizeof(uint16_t);
                    v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(rowOff) * cols * sizeof(uint16_t);
                };
                Data oIn0, oOut0, oIn1, oOut1, oWScr;
                makeSlice(oIn0, oSrc, 0, oInW);
                makeSlice(oOut0, output, 0, oOutW);
                makeSlice(oIn1, oSrc, halfTotal, oInW);
                makeSlice(oOut1, output, halfTotal, oOutW);
                Data *oWPtr = qsaMidOWPtr ? qsaMidOWPtr : &oWeight;
                if (!qsaMidOWPtr && oWeight.dataType == DataType::FP8_E4M3_BLOCK_128) {
                    if (Data *d = qwen4::HyperPrefillWeight(oWeight, oWScr, dev)) oWPtr = d;
                }
                if (qsaMidOProjH0Done && g_qwen4SpHcPipe->mlpHcH0Done) {
                    // Wave 3C: o_proj(H0), RS(H0), and MLP-HC(H0)+AG(H0) already completed during q=2 & q=3!
                    Linear(oIn1, *oWPtr, Data(), oOut1);
                    FastllmCudaQwen4Tp4P2PSpAllGatherWait(g_qwen4SpHcPipe->rank, 0);
                    uint8_t *outH1 = static_cast<uint8_t *>(output.cudaData) +
                        size_t(halfTotal) * oOutW * sizeof(uint16_t);
                    AssertInFastLLM(FastllmCudaQwen4Tp4P2PArBeginOverlap(g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs) &&
                        FastllmCudaQwen4Tp4P2PSpReduceScatterAsync(
                            g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs, outH1,
                            g_qwen4SpHcPipe->halfSpRows, 0, g_qwen4SpHcPipe->halfSpRows, oOutW, 1,
                            g_qwen4SpHcPipe->barrierFn, g_qwen4SpHcPipe->barrierCtx),
                        "Qwen4 Mid-HC QSA pre-RS H1 failed.");
                    deferredPrefillAllReduceData = nullptr;
                } else {
                    Linear(oIn0, *oWPtr, Data(), oOut0);
                    AssertInFastLLM(FastllmCudaQwen4Tp4P2PArBeginOverlap(g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs) &&
                        FastllmCudaQwen4Tp4P2PSpReduceScatterAsync(
                            g_qwen4SpHcPipe->rank, g_qwen4SpHcPipe->devs, output.cudaData,
                            g_qwen4SpHcPipe->halfSpRows, 0, g_qwen4SpHcPipe->halfSpRows, oOutW, 0,
                            g_qwen4SpHcPipe->barrierFn, g_qwen4SpHcPipe->barrierCtx),
                        "Qwen4 SP-HC QSA pre-RS H0 failed.");
                    *g_qwen4SpHcPipe->preStartedRs0Slot = 0;
                    Linear(oIn1, *oWPtr, Data(), oOut1);
                    deferredPrefillAllReduceData = &output;
                }
                const auto qT4 = subNow();
                if (doSub) {
                    sQsaMask += subMs(qT0, qT1);
                    sQsaQkv += subMs(qT1, qT2);
                    sQsaAttn += subMs(qT2, qT3);
                    sQsaOut += subMs(qT3, qT4);
                    sQsaLayers++;
                    if (sQsaLayers == 10) {
                        printf("[SubProf-QSA10] tok=%d mask=%.1f qkv=%.1f attn=%.1f oProj=%.1f allreduce=%.1f sum=%.1fms\n",
                               sequence, sQsaMask, sQsaQkv, sQsaAttn, sQsaOut, sQsaAr,
                               sQsaMask + sQsaQkv + sQsaAttn + sQsaOut + sQsaAr);
                        fflush(stdout);
                        sQsaMask = sQsaQkv = sQsaAttn = sQsaOut = sQsaAr = 0;
                        sQsaLayers = 0;
                    }
                }
                return;
            }
#endif
            Linear(oSrc, oWeight, Data(), output);
        }
        const auto qT4 = subNow();
#ifdef USE_CUDA
        if (qsaLayerSplitTp4 && threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
#endif
        ThreadTpAllReduce(output);
        if (doSub) {
            const auto qT5 = subNow();
            sQsaMask += subMs(qT0, qT1);
            sQsaQkv += subMs(qT1, qT2);
            sQsaAttn += subMs(qT2, qT3);
            sQsaOut += subMs(qT3, qT4);
            sQsaAr += subMs(qT4, qT5);
            sQsaLayers++;
            if (sQsaLayers == 10) {
                printf("[SubProf-QSA10] tok=%d prev=%d qsaMask=%.1f qkvPrep=%.1f attn=%.1f oProj=%.1f allreduce=%.1f sum=%.1fms\n",
                       sequence, previousLength, sQsaMask, sQsaQkv, sQsaAttn, sQsaOut, sQsaAr,
                       sQsaMask + sQsaQkv + sQsaAttn + sQsaOut + sQsaAr);
                fflush(stdout);
                sQsaMask = sQsaQkv = sQsaAttn = sQsaOut = sQsaAr = 0;
                sQsaLayers = 0;
            }
        }
    }

    void Qwen4ExpModel::RunBatchQsa(int layer, Data &input, const std::vector<AttentionBatchRow> &batch,
                                    Data *pagedMeta, Data &output,
                                    const void *indirectQsaPack, int indirectQsaMaxCap,
                                    Data *deferredOutProjInput) {
        if (!IsActiveFullAttentionLayer(layer)) {
#ifdef USE_CUDA
            const int device = threadTpOwner->devices[threadTpRank];
            AssertInFastLLM(qwen4::PrepareOutput(output, dataType, {1, input.dims[1], embed_dim}, device),
                "Qwen4 QSA Layer-Split batch zero stub allocation failed.");
            FastllmCudaMemset0(output.cudaData, output.GetBytes());
#else
            output.dataType = dataType;
            output.UpdateUnitSize();
            output.Resize({1, input.dims[1], embed_dim});
            output.Allocate(0.0f);
#endif
#ifdef USE_CUDA
            if (threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
#endif
            ThreadTpAllReduce(output);
            return;
        }
        const auto prefix = languagePrefix + "layers." + std::to_string(layer) + ".self_attn.";
        Data typed, qGate, key, value, localUnprojected;
        Data &unprojected = deferredOutProjInput ? *deferredOutProjInput : localUnprojected;
        Qwen4AttentionInput(input, typed, dataType);
        FullAttentionProjections projections{&qGate, &key, &value};
#ifdef USE_CUDA
        auto deferProjection = [&] {
            return deferredOutProjInput && qwen4::DecodeFusion::deferAttention(
                weight[prefix + "o_proj.weight"].dataType, &unprojected);
        };
        if (pagedMeta || (kvMemConfig.enabled && executionMode == ExecutionMode::Gpu &&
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
                if (deferProjection()) return;
                if (!qwen4MtpDecodeEquivalentTarget ||
                    !qwen4::TryGdnVerifyLinear(unprojected, weight[prefix + "o_proj.weight"], output)) {
                    Linear(unprojected, weight[prefix + "o_proj.weight"], Data(), output);
                }
                if (qsaLayerSplitTp4 && threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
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
                Data causal, positions;
                positions.CopyFrom(row.positions);
                positions.ToDevice(part.dataDevice, part.dataDeviceIds);
                const Data *mask = &row.mask;
                if (row.length > 1 && mask->dims.empty() &&
                    !(part.dataDevice == CUDA && row.previous >= indexerBudget)) {
                    causal.CopyFrom(Qwen4BuildCausalMask(row.previous, row.length));
                    mask = &causal;
                }
                RunFullAttention(layer, part, *mask, positions, row.compatibleMask, kv.first, kv.second,
                    row.state, unused, row.capture ? &row.capture->qsaRawKeys[layer] : nullptr,
                    row.reserve, &sliced, &contexts[i]);
            }
            parts.push_back(&contexts[i]);
        }
        Qwen4BatchPack(parts, unprojected);
#ifdef USE_CUDA
        if (deferProjection()) return;
#endif
        Linear(unprojected, weight[prefix + "o_proj.weight"], Data(), output);
#ifdef USE_CUDA
        if (qsaLayerSplitTp4 && threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
#endif
        ThreadTpAllReduce(output);
    }
}
