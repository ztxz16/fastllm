//
// Qwen4-Exp / Qwen3.8-Flash-Next text model.
//

#ifndef FASTLLM_QWEN4_EXP_H
#define FASTLLM_QWEN4_EXP_H

#include "qwen4_tp_sampling.h"
#include "qwen3_next.h"
#include "parallel/model.h"
#include "parallel/prefill_combine.h"
#include "utils/execution_mode.h"
#include "utils/moe_prefill_precision.h"
#include "utils/image_embedding_cache.h"
#include "devices/disk/diskdevice.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#ifdef USE_CUDA
struct FastllmMtpDraftOutput;
#endif
namespace fastllm {
    namespace qwen4 { struct PrefillL2Policy; }
    class CudaWorkspace;
    class Qwen4KvMem;
    struct Qwen4KvHostBatch;
    class Qwen4PageTableBatch;
    class Qwen4PagedAppendBatch;
    class QwenDFlashRuntime;
    struct QwenDFlashSession;
    class AdaptiveDraftWindow;
    class CudaChunkedPrefillPipeline;
    class HybridMoePeerRuntime;
    class HybridMoeBatch;
    struct HybridMoeRemoteWorkspace;
    struct MoeExchangeLoad;
    struct Qwen4ResidentExperts;
    struct Qwen4RuntimeTensorCopies;
    struct Qwen4RuntimeTensorTransfer;
    struct Qwen4TargetCommitPlan;
    struct Qwen4KvPrefetch;
    class Qwen4ExpModel : public Qwen3NextModel, public parallel::AttentionParallelModel {
    public:
        Qwen4ExpModel();
        ~Qwen4ExpModel() override;

        void InitParams() override;
        void SetMoeAtype(DataType type) override;
        void SetNvfp4PrefillMode(Nvfp4PrefillMode mode);
        void Prepare() override;
        static size_t EstimateVisionWorkspace(int patches, int hidden, int heads, int intermediate,
            int patchSize, int temporalPatchSize, bool fp32, int ranks, bool primaryRank);
        bool DeferDenseWeight(const std::string &name) const override;
        bool RetainCudaWorkspace() const override;
        bool CanRecoverCudaWorkspace() const override;
        ExecutionMode GetExecutionMode() const { return executionMode; }
        void ConfigureKvMem(const KvMemConfig &config) override;
        bool SupportsKvMemBatch() const override { return SupportsKvMem() && maxBatch > 1; }
        bool SupportsKvMemPrefixCache() const override { return true; }
        bool SupportsKvMemVision() const override {
            return SupportsKvMem() && SupportsDirectQsaIndex() && visionDepth > 0;
        }
        // KVMem has request-local refill tables, not a shared paged KV pool.
        bool SupportsSharedPagedKVPool() const override { return false; }
        bool DeferHistoryCacheRestore() const override { return kvMemConfig.enabled; }
        bool SupportsKvMem() const override { return executionMode == ExecutionMode::Gpu || executionMode == ExecutionMode::Hybrid; }
        void ValidateKvMemModel(const KvMemConfig &config) const override;

        std::map<std::string, std::vector<std::pair<std::string, DataType>>>
        GetTensorMap(const std::vector<std::string> &tensorNames) override;
        void OnWeightLoaded(const std::string &weightName,
                            const std::set<std::string> &finishedWeightNames) override;
        void OnModelWeightsLoaded() override;
        std::function<bool(const std::string &)> GetHalfProjectionFilter(DataType format) const override;
        int GetWeightLoadPriority(const std::string &tensorName,
                const std::vector<std::pair<std::string, DataType>> &mappedWeights) const override;
        bool ShouldLoadWeightSeriallyBeforeOthers(const std::string &tensorName,
                const std::vector<std::pair<std::string, DataType>> &mappedWeights) const override;
        void OnWeightLoadGroupStarted(const std::set<std::string> &weightNames) override;
        void OnWeightLoadGroupFinished() override;
        bool ShouldDelaySpecialWeightNumaRegistration(
                const std::string &weightName) const override;
        bool ShouldDelaySpecialWeightCudaMove(
                const std::string &weightName) const override;
        std::string SelectSpecialWeightDevice(const std::string &weightName,
                int layerId) const override;

        int Forward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<float> *logits = nullptr) override;

        std::vector<int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<std::vector<float> *> *logits = nullptr) override;

        bool PrepareMediaDecode(ResponseContext &context, Data &position) override;
        std::vector<int> ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const std::map<std::string, std::vector<Data *>> &multimodalInput,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<std::vector<float> *> *logits = nullptr) override;

        bool TryForwardChunkedPrefill(
                const Data &inputIds, const Data &attentionMask, const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                std::vector<float> *logits, int &outputToken) override;

        void WarmUp() override;
        void ConfigureAttentionParallel(int size) override;
        const char *AttentionParallelMediaError() const override;
        bool SetSaveHistoryChat(bool save) override;
        // QSA derives the causal boundary from the live KV length. Never build
        // a [suffix, full prompt] mask for ordinary single-request inputs.
        bool NeedAttentionMask(int, int) override { return false; }
        bool SupportsPrefillBatching() const override;
        void HintPrefillTokens(const Data *cacheKey, const Data &allInputIds, int chunkSize) override;
        PagedCacheManager *GetPagedKVCacheManager(int layerIndex, bool isKey) const override;
        void AppendAuxiliaryKVPagePools(std::vector<PagedCacheManager *> &pools) const override;
        void OnExpertPagesShared() override;
        std::vector<std::pair<int, PagedCacheManager *>> GetPagedKVCacheManagers(
                int layerIndex, bool isKey) const override;

        bool TryRestoreHistoryCache(std::vector<int> &inputTokens,
                                    int &cacheLen) override;
        bool TryRestoreMultimodalHistoryCache(ResponseContext *context) override;
        bool ManagesPagedKVAdmission() const override;
        bool SupportsKVReplay() const override;
        bool CanReplayKV(const ResponseContext &context) const override;
        void ReleaseKVForReplay(ResponseContext *context) override;
        bool HasKVForNextStep() const override;
        bool CanAdmitResponseContext(const ResponseContext *context) const override;
        bool TryAdmitResponseContext(ResponseContext *context) override;
        void OnResponseContextCreated(ResponseContext *context) override;
        std::vector<int> ForwardRequests(
                const Data &inputIds, const std::vector<Data*> &attentionMasks,
                const std::vector<Data*> &positionIds, const std::vector<int> &seqLens,
                const std::vector<std::vector<std::pair<Data, Data>>*> &caches,
                const std::vector<GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *logits);
        std::vector<int> ForwardBatch(int batch, const Data &inputIds,
                const std::vector<Data*> &attentionMasks, const std::vector<Data*> &positionIds,
                const std::vector<int> &seqLens, std::vector<std::pair<Data*, Data*>> &pastKeyValues,
                const std::vector<GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits) override;
        void OnResponseContextFinished(ResponseContext *context) override;
        void OnResponseContextRemoved(ResponseContext *context) override;
        bool PopPendingResponseToken(ResponseContext *context, int previousToken,
                                     int &token) override;
        bool UseGenericHistoryCache() const override { return false; }

    private:
        friend struct Qwen4PrefixCacheTestAccess;
        friend struct Qwen4MtpSamplingTestAccess;
        friend struct Qwen4GGUFTestAccess;
        struct PrefixSnapshot;
        struct KvMemPrefix;
        struct DecodeCudaGraphState;
        struct DecodeGraphExecution;
        struct DecodeGraphPolicy { bool hybridDense = false; bool eligible = false; };
        bool UseFullHybridGraph() const;
        std::vector<bool> stagedNVFP4Layers;
        std::shared_ptr<MoeExchangeLoad> moeExchangeLoad;
        DecodeGraphPolicy GpuDecodeGraphPolicy() const;
        DecodeGraphPolicy HybridDecodeGraphPolicy(const Data &hiddenStates, bool mtpTargetGraph);
        struct PinnedInputStaging;
        struct MtpDraftCudaGraphState;
        struct QsaHostMirrorTransfer;
        struct ServingCache;
        struct MtpRuntimeState;
        struct HybridTpState;
        struct ThreadTpState;
        struct DecodeServingSlot;
        struct RequestBatchState;
        struct RequestState;
        struct PrefillStageContext;
        std::map<const Data *, std::unique_ptr<DecodeServingSlot>> decodeServingSlots;
        std::vector<std::unique_ptr<DecodeServingSlot>> idleDecodeServingSlots;
        uint64_t nextDecodeServingSlot = 0;
        std::shared_ptr<RequestBatchState> servingBatchState;
        std::mutex decodeServingMutex;
        void ReleaseDecodeServingSlot(std::unique_ptr<DecodeServingSlot> &slot);
        void RemoveDecodeServingRequest(const Data *key, bool reusable);
        void InvalidateServingBatchGraphs(const Data *key);
        void ClearServingBatchGraphs();
        bool HasCapturedIndirectGraph(int batch, int rowsPerRequest, bool draft = false) const;
        bool HasPendingOutputTokens(const Data *cacheKey) const;
        void PreCaptureServingGraphs();
        std::vector<std::pair<Data, Data>> &BindDecodeServingCache(
            std::vector<std::pair<Data, Data>> &cache);
        void PublishDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
            std::vector<std::pair<Data, Data>> &source);
        void ResetDecodeServingState(RequestState &state, bool freezeGraphs = false);
        bool WithDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
                const std::function<bool(std::vector<std::pair<Data, Data>> &)> &forward);
        std::vector<int> ForwardPrepared(
                int batch, const Data &inputIds, const Data &attentionMask,
                const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                std::vector<std::vector<float> *> *retLogits,
                const Data *embedding);
        std::vector<int> ForwardBatchInternal(
                int batch, const Data &inputIds, const Data &attentionMask,
                const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                std::vector<std::vector<float> *> *retLogits,
                PrefillStageContext *prefill = nullptr, const Data *precomputedEmbedding = nullptr);
        std::unique_ptr<ThreadTpState> threadTpState;
        ThreadTpState *threadTpOwner = nullptr;
        std::map<std::pair<int, int>, uint32_t> prepackedPeerLayerRanges;
        int threadTpRank = -1;
        int hybridEpRank = -1;
        int hybridEpWorld = 0;
        ThreadTpState *attentionDpExpertGroup = nullptr;
        int attentionDpRank = -1;
        bool PrefixCacheEnabled() const;
        using DpCache = std::vector<std::pair<Data, Data>>;
        std::vector<int> ForwardDpRequests(const Data &ids, const std::vector<Data*> &masks,
            const std::vector<Data*> &positions, const std::vector<int> &lengths,
            const std::vector<DpCache*> &caches, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &last, std::vector<std::vector<float>*> *logits);
        void RunDpExperts(int layer, const Data *input, Data &output);
        void InitThreadTp();
        int StreamingThreadTpExpertLayer(const std::string &weightName) const;
        int StreamingThreadTpReplicaLayer(const std::string &weightName) const;
        bool IsStreamingHybridBackboneWeight(const std::string &weightName) const;
        Nvfp4PrefillMode nvfp4Prefill = Nvfp4PrefillMode::Disabled;
        bool loadingHybridBackbone = false;
        void FinishHybridBackboneLoad();
        std::vector<std::string> HybridNVFP4Placements() const;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        void PrepareHybridExpertLoad();
        void StageHybridExpert(const std::string &weightName);
#endif
        int SplitThreadTpWeight(const std::string &name, Data &source);
        void StreamHybridThreadTpWeight(const std::string &name, Data &source);
        void PrepareThreadTp();
        void ThreadTpAllReduce(Data &data);
        bool ThreadTpExchangeQsaSlices(Data &selected, const std::vector<int> &rowStarts,
                                       const std::vector<int> &rowCounts);
        bool ThreadTpReduceScatterRows(Data &data, const fastllm::TpPrefillCombine &combine = {});
        bool ThreadTpAllGatherRows(const Data &local, Data &full, int rows = 0);
        void ThreadTpBroadcastFromRank(Data &data, int rootRank);
        int ThreadTpWorldSize() const;
        bool ThreadTpAllTrue(bool value);
        void RemoveThreadTpRequest(const Data *key, bool completed = false, bool failed = false);
        std::vector<int> ForwardThreadTp(
                int batch, const Data &inputIds, const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float> *> *logits,
                const Data *precomputedEmbedding = nullptr);

        struct ForwardState;
        struct ForwardWorkspace;
        struct BatchedRequest;
        struct BatchGraph;
#ifdef USE_CUDA
        bool AgreeGraph(bool value);
        void BindDpGraphPair(BatchGraph &graph);
        void RunDpPeerExperts();
        bool TryThreadTpDecodeBatch(const std::vector<BatchedRequest*> &requests);
        bool PrepareBatchGraph(std::shared_ptr<BatchGraph> &graph,
            const std::vector<ForwardState*> &frames,
            const std::vector<BatchedRequest*> &drafts, const std::vector<Data*> &hidden,
            int firstLayer = 0, int endLayer = -1, const Data *packedHidden = nullptr,
            bool embedTokens = false, bool indirectVerify = false);
        void SampleIndependentTpBatch(BatchGraph &graph, const std::vector<ForwardState*> &frames);
        void FinishBatchGraph(BatchGraph &graph, const std::vector<ForwardState*> &frames,
                              const std::vector<BatchedRequest*> &drafts);
#endif
        struct PlePrefetch {
            std::vector<int> tokens;
            int chunkSize = 0;
            size_t cursor = 0;
            DiskEmbeddingRowReader::Ticket read;
        };

        struct RequestState {
            int kvMemTokens = 0;
            std::shared_ptr<Qwen4KvHostBatch> kvHostBatch;
            std::shared_ptr<RequestBatchState> batchState;
            // Non-owning scheduler cache vector; its lifetime spans Forward.
            std::vector<std::pair<Data, Data>> *cacheOwner = nullptr;
            bool reusableGraphRequest = false;
            bool causalServingCache = false;
            // Non-owning: the bounded serving pool outlives this request state.
            DecodeServingSlot *servingSlot = nullptr;
            bool decodeGraphsFrozen = false;
            // Keep the model's preallocated pools alive while this request uses them.
            std::shared_ptr<ServingCache> servingCache;
            std::shared_ptr<PinnedInputStaging> pleStaging;
            int previousToken1 = -1;
            int previousToken2 = -1;
            const void *activeDeviceProposalTokens = nullptr;
            int activeDeviceProposalAnchor = 0;
            bool deferredPinnedPleAdvance = false;
            std::vector<float> convHistory;
            // PLE's dilated short-convolution state stays on its execution
            // device between forwards.  Two tensors are used as a ping-pong
            // cache because the standard operation reads the old history and
            // writes the next history separately.  convHistory remains the
            // self-contained host representation used by CPU fallback and
            // prefix snapshots.
            std::shared_ptr<Data> pleConvHistoryTensors[2];
            int pleConvHistoryIndex = 0;
            std::map<int, std::vector<float>> indexerRawKeys;
            std::map<int, std::vector<float>> indexerPositions;
            // CPU/non-contiguous-mask fallback cache. CUDA appends completed
            // compression groups to a pinned host mirror and leaves fewer
            // than indexerCompressRatio raw rows in the device tail. The
            // vectors are materialized only at a fallback or snapshot boundary.
            std::map<int, std::vector<float>> indexerBlockKeys;
            std::map<int, std::shared_ptr<QsaHostMirrorTransfer>>
                indexerHostMirrorTransfers;
            std::map<int, std::shared_ptr<Data>> indexerTailKeyTensors;
            std::map<int, std::shared_ptr<Data>> indexerTailPositionTensors;
            std::map<int, std::shared_ptr<Data>> indexerBlockKeyTensors;
            // Geometric cache growth is enabled per full-attention layer only
            // after that request has completed its first single-token pass,
            // so CUDA Graph capture retains the established allocation order.
            std::set<int> geometricCacheGrowthReadyLayers;
            // TP dense graphs retain the legacy attention padding width even
            // when physical KV storage is reserved or reused across requests.
            int denseGraphWidth = 0;
            // Token IDs cannot identify image/video embeddings or M-RoPE state.
            // Keep this flag through decode, including direct C++ forwards.
            bool hasMultimodalInput = false;
            bool scalarMediaDecode = false;
            bool UsesMediaPositions() const { return hasMultimodalInput && !scalarMediaDecode; }
            std::vector<ResponseContext::PrefixImage> prefixImages;
            int mediaEnd = 0;
            int prefixPromptLength = 0; // Prompt whose last logit token was left out of the snapshot.
            std::vector<int> processedTokens;
            std::string prefixSessionKey;
            int prefixRequestId = 0;
            int lastPrefixSnapshotLen = 0;
            // Keeps snapshot storage alive while restoring fixed linear slots
            // and request-local QSA state. Nonlinear KV retains page references
            // and detaches only a shared partial page before append.
            std::shared_ptr<PrefixSnapshot> borrowedPrefixSnapshot;
            // The one-layer MTP cache is request-local. Prefix snapshots keep
            // a compact, independently owned copy only when it is aligned at
            // the token boundary immediately preceding the deferred target
            // hidden state.
            std::shared_ptr<MtpRuntimeState> mtpState;
            bool mtpDisabled = false;
#ifdef USE_CUDA
            // Double-buffered per-request GDN rank-one updates so the next
            // indirect verify graph commits the previous accepted prefix in
            // registers while writing the current round updates to the other slot.
            std::vector<Data> deferredLinearUpdates[2];
            int deferredLinearSlot = 0;
            int deferredLinearPendingSlot = 0;
            int deferredLinearCommitted = 0;
            int deferredLinearDevice = -1;
#endif
            PlePrefetch pleHint;
            std::shared_ptr<PinnedInputStaging> pleRawFp8Staging;
            // Peer convolution history is valid across consecutive parallel prefill chunks.
            size_t parallelPlePrefillLength = 0;
        };

        struct PrefillStageContext {
            int firstLayer = 0, endLayer = 0;
            bool sampleOutput = false;
            Data *hidden = nullptr;
            std::mutex *hostExpertMutex = nullptr;
            RequestState *state = nullptr;
        };
#ifdef USE_CUDA
        std::unique_ptr<CudaChunkedPrefillPipeline> prefillPipeline;
#ifndef USE_ROCM
        using HybridPeerState = HybridMoePeerRuntime;
        std::unique_ptr<HybridPeerState> hybridPeer;
        bool hybridOwnedPp = false;
        bool TryRunPipelineMoe(int layer, const Data &input, const Data &index,
                const Data &score, Data &output, std::vector<Data *> &moeWeights,
                const std::function<void()> &sharedExpert, Data **deferredPeer, bool preparedReadback);
        bool TryPipelineMoeReadback(const Data &input, const Data &index, const Data &score);
#endif
#endif
        std::map<int, Data> prefillLinearInvScales;

        // Fixed tables stay valid for every batch. Elastic tables must be
        // checked again after reserving the current request's KV pages.
        enum class ResidentPlan { None, Elastic, Fixed };
        struct ServingCache {
            using Pools = std::pair<std::shared_ptr<PagedCacheManager>,
                                    std::shared_ptr<PagedCacheManager>>;
            std::vector<Pools> layers;
            Pools mtp;
            // One lazily created rejection sampler per admitted lane when native MTP
            // can replay request-independent graphs. Host slots are stable after warmup.
            std::vector<std::shared_ptr<void>> nativeMtpVerifiers;
            size_t continuedPrefillBytes = 0;
            ResidentPlan residentPlan = ResidentPlan::None;
            // Exact graph sizes are the small remainders, multiples of the
            // stride and the maximum batch. Any other batch needs two distinct
            // graphs, so the first group's verification records survive both.
            int graphBatchStride = 0;
            // Rows per request, including the anchor. Zero outside graph preparation.
            int preCapturingRows = 0;
            // Exercise the indexed graph with real, short warmup KV. The
            // indexer selects all visible blocks until the budget is exceeded.
            bool preCapturingIndexedQsa = false;
            static int GraphBatchPrefix(int batch, int limit, int stride) {
                if (stride <= 1 || batch <= stride || batch == limit) return batch;
                return batch - batch % stride;
            }
            static long long GraphBatchLanes(int limit, int stride) {
                const long long groups = limit / stride;
                return int64_t(stride) * (stride - 1) / 2 +
                       stride * groups * (groups + 1) / 2 + (limit % stride ? limit : 0);
            }
            // K/V page tables and the unfinished QSA group, indexed by the
            // request's fixed recurrent slot. No new device storage on append.
            std::vector<std::shared_ptr<Data>> pageMetadata;
            // If nonzero, only this many recurrent checkpoints have their own
            // storage. Additional checkpoints may use idle paged KV space.
            int fixedPrefixRecords = 0;
#ifdef USE_CUDA
            std::vector<std::shared_ptr<void>> BorrowPrefixStorage(
                const std::vector<std::pair<Data, Data>> &cache, int chunkRows) const;
#endif
            // Single-request KVMem can retain the backing store after warmup.
            std::map<int, std::shared_ptr<Qwen4KvMem>> kvMemStorage;
            std::map<int, std::shared_ptr<Data>> kvMemIndices;
            // One layer per device. V can reuse the sparse prefill float arena.
            struct KvPrefillBuffer {
                size_t requested = 0;
                bool resizing = false;
                std::shared_ptr<CudaWorkspace> workspace;
            };
            std::map<int, KvPrefillBuffer> kvPrefillWorkspaces;
            std::shared_ptr<CudaWorkspace> KvPrefillWorkspace(const Data &key);
            // One idle pinned buffer pair per layer, exclusively owned by
            // its next request. The pool never retains logical history.
            std::map<int, std::shared_ptr<QsaHostMirrorTransfer>> qsaHostMirrors;
            std::map<int, std::vector<std::shared_ptr<QsaHostMirrorTransfer>>> qsaHostMirrorExtras;
            std::mutex qsaMutex;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            std::shared_ptr<const qwen4::PrefillL2Policy> prefillL2;
#endif
            // One request credit per physical GDN slot, shared across TP ranks.
            std::vector<const ResponseContext *> requestOwners;
            int verifyLookahead = 0;
            // Full-pool KVMem can rewind idle lanes without a second host
            // copy. Access to these owners and checkpoints uses prefixCacheMutex.
            std::vector<const Data *> kvPrefixOwners;
            std::shared_ptr<CudaWorkspace> kvIndexArena;
            int kvIndexSlotBlocks = 0;
        };
        std::shared_ptr<ServingCache> servingCache;
        int64_t PagedIndexTokenLimit() const {
            return int64_t(max_positions) + (servingCache ? servingCache->verifyLookahead : 0);
        }
        bool UsesNativeMtpServingGraphs() const;
        ServingCache *RequestAdmissionCache() const;
        // A continuation can hold four FP32 HyperConnection planes at once.
        int64_t HcPrefillScratchBytes(int64_t rows) const {
            return rows * hcCount * embed_dim * 4 * sizeof(float);
        }
        int KvMemLookahead() const;
#ifdef USE_CUDA
        int KvMemPrefixCapacity(int tokens) const;
        void PrepareQsaKvMemCache(int layer, const Data &key, int heads, RequestState &state,
                                  Data &pastKey, Data &pastValue);
        int KvMemIndexBlocks(int tokens) const;
        void ReserveKvMemIndices();
        int KvMemIndexOwner(int layer, int tokens) const;
        std::shared_ptr<Data> AllocateKvMemIndex(int layer, int device, int tokens,
                                                 const std::shared_ptr<Data> &previous = {});
#endif
        int ResidentKvTokens(int requestTokens) const;
        bool BindResidentPages(std::vector<std::pair<Data, Data>> &cache, int device, int resident) const;
        bool SupportsDirectQsaIndex() const {
            return indexerCompressRatio == 4 && indexerKvHeads == 1 &&
                   indexerHeadDim == 128 && rotary_dim == 64;
        }
        bool SupportsPagedQsaIndex(int page) const { return SupportsDirectQsaIndex() && page % 4 == 0; }
        bool UsesDirectKvMemIndex(const RequestState &state) const {
            // Causal CUDA requests never regroup completed keys. As with paged
            // QSA, only a partial group needs raw keys for append and rollback.
            return kvMemConfig.enabled && state.causalServingCache &&
                (state.hasMultimodalInput || (executionMode == ExecutionMode::Gpu && SupportsDirectQsaIndex()));
        }
        int64_t KvMemPoolTokens(const KvMemConfig &config) const;
        uint64_t CheckKvMemBudget(const KvMemConfig &config) const;
        bool HasServingCapacity(const ServingCache &cache, const ResponseContext *candidate, int horizon) const;
        bool CanUseResidentExperts() const;
        bool CanBatchKvMem() const;
        bool EnterResidentExperts(Qwen4ResidentExperts &resident);
        void PlanServingPages(Qwen4PagedAppendBatch &pages, std::vector<std::pair<Data, Data>> &cache,
                              RequestState &state, int appendTokens) const;
        void CommitServingPages(Qwen4PagedAppendBatch &pages);
        std::shared_ptr<CudaWorkspace> prefillReservation;
        void ClearWarmupCache(std::vector<std::pair<Data, Data>> &cache);
        void ReserveServingCache(std::vector<std::pair<Data, Data>> &warmupCache);
        void ReserveKvMemPrefill(int device, int tokens);
        size_t RetainQsaKvMemStorage(const std::vector<std::pair<Data, Data>> &cache,
                                      const std::shared_ptr<KvMemCache> &mtp,
                                      ServingCache &reserved) const;
        void FinishQsaKvMemWarmup();
        void AcquireServingCache(std::vector<std::pair<Data, Data>> &cache,
                                 RequestState &state, int appendTokens = 1, Qwen4PagedAppendBatch *batch = nullptr);
#ifdef USE_CUDA
        void RecycleQsaHostMirrors(const Data *key);
#endif
        std::shared_ptr<QsaHostMirrorTransfer> &GetQsaHostMirror(
                RequestState &state, int layer);

        struct RequestRuntimeCheckpoint {
            int previousToken1 = -1;
            int previousToken2 = -1;
            std::vector<float> convHistory;
            std::shared_ptr<Data> pleConvHistoryTensors[2];
            int pleConvHistoryIndex = 0;
            std::map<int, std::vector<float>> indexerRawKeys;
            std::map<int, std::vector<float>> indexerPositions;
            std::map<int, std::vector<float>> indexerBlockKeys;
            std::map<int, int> indexerLengths;
            std::map<int, std::shared_ptr<Data>> indexerTailKeyTensors;
            std::map<int, std::shared_ptr<Data>> indexerTailPositionTensors;
            std::map<int, std::shared_ptr<Data>> indexerBlockKeyTensors;
            std::set<int> geometricCacheGrowthReadyLayers;
            std::vector<int> processedTokens;
        };

        struct TargetRuntimeCheckpoint {
            std::vector<int> keyLengths;
            std::vector<int> valueLengths;
            std::vector<Data> linearFirst;
            std::vector<Data> linearSecond;
            bool deferredRecurrentStorage = false;
            RequestRuntimeCheckpoint request;
#ifdef USE_CUDA
            // Last member: outstanding copies finish before tensor destruction.
            std::shared_ptr<Qwen4RuntimeTensorTransfer> transfer;
#endif
        };

        struct TargetVerificationCapture {
            std::vector<Data> linearConvInputs;
            std::vector<Data> linearAlphas;
            std::vector<Data> linearBetas;
            // Per-token key, innovation and decay: O(rows * heads * head_dim).
            std::vector<Data> linearUpdates;
#ifdef USE_CUDA
            std::shared_ptr<Qwen4TargetCommitPlan> commitPlan;
#endif
            // Non-owning destination for verifier-time recurrent outputs.
            // The live caches remain the replay baseline while the existing
            // checkpoint buffers provide stable CUDA graph output pointers.
            TargetRuntimeCheckpoint *runtimeCheckpoint = nullptr;
            std::vector<Data> linearReplayOutputs;
            std::vector<Data> linearReplayCoreOutputs;
            struct LinearReplayWorkspace {
                Data pointers;
                std::vector<uint8_t> cache;
            };
            std::map<int, LinearReplayWorkspace> linearReplayWorkspaces;
            std::map<int, Data> qsaRawKeys;
            Data pleInput;
            Data pleNormalized;
            Data greedyTokenIds;
            Data greedyTokenValues;
            bool usedDeferredLinearCommit = false;
            int usedDeferredLinearSlot = 0;
        };

        std::unique_ptr<QwenDFlashRuntime> dflash;
        struct MtpRuntimeState {
            std::shared_ptr<QwenDFlashSession> dflashSession;
            // Pool ownership must outlive destruction of the KV page references.
            RequestState attentionState;
            Data key;
            Data value;
            // Keep sampling outputs resident on CUDA across verifier cycles;
            // the host reads only the compact token-id prefix.
            Data sampledTokenIds;
            Data sampledTokenValues;
            // Actual temperature-scaled draft distribution, as in Qwen3.5.
            Data proposalLogits;
            Data proposalLogsumexp;
            Data proposalPeakProbability;
            float proposalTemperature = 1.0f;
            bool collectDraftPeak = false;
            bool sampleProposal = false;
            int proposalCount = 0;
            std::shared_ptr<MtpDraftCudaGraphState> draftGraphState;
            std::shared_ptr<void> verificationSampler;
            std::vector<int> proposals;
            std::deque<int> pendingOutputTokens;
            Data deferredTargetHidden;
            std::vector<int> deferredPosition;
            bool hasDeferredTargetHidden = false;
            TargetRuntimeCheckpoint targetCheckpoint;
            bool targetCheckpointPrepared = false;
            TargetVerificationCapture targetCapture;
            struct DiskPlePrefetchBatch {
                DiskEmbeddingRowReader::Ticket ticket;
                size_t requests = 0;
            };
            std::shared_ptr<DiskPlePrefetchBatch> plePrefetchBatch;
            std::vector<int> plePrefetchTokens;
            int plePrefetchP1 = -1;
            int plePrefetchP2 = -1;
            size_t plePrefetchSlot = 0;
#ifdef USE_CUDA
            FastllmMtpDraftOutput PrepareDraftOutput(int vocab, int device, float *peak = nullptr);
            float LastProposalPeak() const;
            bool MatchesSampledPrefix(const std::vector<int> &inputTokens, int drafts, int vocab) const;
#endif
            qwen4_tp::FullDraftStreak greedyStreak;
            std::vector<float> draftPeaks;
        };

        struct PrefixLayerSnapshot {
            bool linear = false;
            Data first;
            Data second;
            DataDevice firstDevice = DataDevice::CPU;
            DataDevice secondDevice = DataDevice::CPU;
            std::vector<int> firstDeviceIds;
            std::vector<int> secondDeviceIds;
            bool qsaDeviceCache = false;
            bool pagedIndex = false;
            Data qsaTailKeys;
            Data qsaTailPositions;
            Data qsaBlockKeys;
        };

        struct PrefixSnapshot {
            std::shared_ptr<KvMemPrefix> tiered;
            enum class Priority { Intermediate, PreviousPrompt, AlternateBranch, LatestPrompt };
            Priority priority = Priority::Intermediate;
            // Several clients can finish at the same physical checkpoint.
            std::vector<std::string> promptOwners;
            Priority AfterExtension(const std::string &session) const;
            int cachedLen = 0;
            int requestId = 0;
            long long timestamp = 0;
            uint64_t tensorBytes = 0;
            uint64_t stateBytes = 0;
            std::vector<int> tokens;
            // Destroy page references before releasing their pool owner.
            RequestState state;
            std::vector<std::shared_ptr<void>> linearStorage;
            std::vector<PrefixLayerSnapshot> layers;
            // A TP hit pins the same token boundary on every rank. These
            // references survive rank-local eviction until restore completes.
            std::vector<std::shared_ptr<PrefixSnapshot>> ranks;

            bool MatchesPrefix(const std::vector<int> &input,
                               const std::vector<ResponseContext::PrefixImage> &images) const;
        };

        struct PrefixUpdate {
            std::shared_ptr<PrefixSnapshot> snapshot;
            std::string session;
            bool promptEnd = false;
            bool existing = false;
            std::vector<size_t> victims;
        };

        struct PendingPrefixRestore {
            int cachedLen = 0;
            std::vector<int> tokens;
            std::vector<ResponseContext::PrefixImage> images;
            std::shared_ptr<PrefixSnapshot> snapshot;
        };

        static const std::string languagePrefix;
        static const std::string visualPrefix;

        int hcCount = 4;
        int hcLowRank = 320;
        int linearConvKernel = 4;
        struct CachedQ8PleTable {
            std::once_flag initialized;
            int64_t rowsPerShard = 0;
            size_t rowBytes = 0;
            std::vector<const uint8_t *> shardPtrs;
        } q8PleTable;
        int pleLayer = 1;
        int pleEmbedDim = 2560;
        int pleConvKernel = 4;
        int ngramSize = 3;
        int headsPerNgram = 8;
        int ngramHeads = 16;
        int ngramHeadDim = 160;
        int ngramVocabBase = 20000000;
        int ngramShardCount = 128;
        int eosToken = 248044;
        int pleSeed = 1234;
        int indexerHeads = 4;
        int indexerKvHeads = 1;
        int indexerHeadDim = 128;
        int indexerBudget = 2048;
        int indexerCompressRatio = 4;
        std::vector<int> mropeSections = {11, 11, 10};

        bool visionPrepared = false;
        std::shared_ptr<CudaWorkspace> visionWorkspace;
        int visionWorkspaceMaxPatches = 0;
        bool visionCudaWarmed = false;
        void WarmVisionCudaWeights(int device);
        size_t VisionWorkspaceBytes(int patches, bool primaryRank = true) const;
        int visionDepth = 0;
        int visionHiddenSize = 0;
        int visionNumHeads = 0;
        int visionHeadDim = 0;
        int visionIntermediateSize = 0;
        int visionPatchSize = 16;
        int visionTemporalPatchSize = 2;
        int visionSpatialMergeSize = 2;
        int visionOutHiddenSize = 0;
        int visionNumPositionEmbeddings = 0;
        int visionNumGridPerSide = 0;
        std::unique_ptr<ImageEmbeddingCache> imageEmbeddingCache;
        int imageTokenId = -1;
        int videoTokenId = -1;
        std::vector<int> visionDeepstackIndexes;
        std::vector<float> visionImageMean = {0.5f, 0.5f, 0.5f};
        std::vector<float> visionImageStd = {0.5f, 0.5f, 0.5f};

        std::atomic<bool> preparedWeights{false};
        bool ggufWeightsRestored = false;
        void RestoreGgufWeights();
        void RestoreGdnOutputWeight(Data &weight, int tpSize);
        bool GdnOutputUsesTiledLayout(const Data &projection) const;
        void RunGdnOutputProjection(Data &input, Data &weight, Data &output);
        std::atomic<int> mtpWeightsStatus{-1};
        std::mutex prepareMutex;
        std::atomic<size_t> peakVerifyBatch{0};
        mutable std::mutex stateMutex;
        mutable std::map<const Data *, RequestState> requestStates;
        mutable std::map<const Data *, std::unique_ptr<DecodeCudaGraphState>>
            decodeCudaGraphStates;
        mutable std::mutex prefixCacheMutex;
        std::vector<std::shared_ptr<PrefixSnapshot>> prefixSnapshots;
        std::deque<PendingPrefixRestore> pendingPrefixRestores;
        long long prefixSnapshotTimestamp = 0;
        int prefixRequestCounter = 0;
        PrefixUpdate stagedTpPrompt;

        std::vector<uint64_t> pleMultipliers;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        void *pinnedPleCtx = nullptr;
        int pinnedPleDevice = -1;
        bool pinnedPleTried = false;
        bool EnsurePinnedPleContext(int device);
#endif
        std::vector<int64_t> pleHeadVocabSizes;
        std::vector<int64_t> pleHeadOffsets;
        std::vector<bool> linearLayers;
        // Shared Q/K L2-normalization scale. Keep one persistent tensor so
        // prefill does not rebuild and upload the same 128-float constant in
        // every linear-attention layer.
        Data linearInvScaleData;
        // Logical concatenation of the lazy shard metadata used by the
        // standard disk EmbeddingDirect operation.
        Data pleNgramDiskWeight;
        std::shared_ptr<DiskEmbeddingRowReader> pleDiskReader;
        // Host QSA compression must not move the device normalization weights.
        std::map<int, std::vector<float>> qsaKeyNormValues;
        std::vector<Data *> mtpMoeWeights;
        std::vector<Data *> mtpMoeBiass;
        // MTP only needs an approximate proposal distribution: target
        // verification still uses the original lm_head and therefore keeps
        // the generated token stream exact.  A packed FP8 copy cuts the three
        // bandwidth-bound draft head scans in half on supported CUDA models.
        Data mtpDraftLmHeadWeight;
        Data mtpDraftSubsetHead;
        Data mtpDraftSubsetRows;
        std::vector<int> mtpDraftSubsetIds;
        int mtpDraftSubsetOffset = 0;
        bool mtpDraftSubsetAttempted = false;
        bool mtpDraftLmHeadReady = false;
        bool mtpDraftLmHeadAttempted = false;

        void PrepareWeights();
        void PrepareMtpDraftLmHeadWeight();
        void ProjectMtpDraftLogits(Data &hidden, bool useSubset, Data &logits);
        void PrepareMtpDraftSubsetHead();
        bool IsLinearAttentionLayer(int layer) const;
        void PrepareVision();
        std::string VisionDevice() const;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        void PrepareVisionRanks();
#endif
        void RunVisionBlocks(std::unordered_map<std::string, Data> &weights, Data &hiddenStates,
                             const std::vector<float> &positionsH, const std::vector<float> &positionsW,
                             int temporalChunks, int spatialPatchCount, int heads, int rankDevice);
        void ApplyVisionRotary(Data &input, const Data &posX,
                               const Data &posY);
        void ApplyTextRotary(Data &input, const Data &positionIds);
        void EncodeVisualItems(
            const std::vector<Data *> &rawInputs,
            const Data *gridThwData,
            bool isVideo,
            Data &features,
            std::vector<std::vector<int>> &gridThwList,
            const Data *mediaKeys = nullptr, int cachedRows = 0, bool warming = false);
        void BuildMultimodalPositionData(
            const Data &inputIds,
            const std::vector<std::vector<int>> &imageGridThwList,
            const std::vector<std::vector<int>> &videoGridThwList,
            Data &mmTokenTypeIds,
            Data &mropePositionIds,
            Data &mropePositionDelta);
        void MergeMultimodalFeaturesIntoText(
            const Data &mmTokenTypeIds,
            const Data *imageEmbeds,
            const Data *videoEmbeds,
            Data &hiddenStates);
        void AdjustPositionIdsWithDelta(
            const Data &positionIds,
            const Data &mropePositionDelta,
            Data &adjustedPositionIds);

        void GroupedRMSNorm(const Data &input, Data &normWeight, Data &output);
        void HyperRead(const Data &input, const std::string &prefix,
                       Data &mixedInput, Data *injectionWeights,
                       const Data *blockOutput = nullptr,
                       const Data *previousInjection = nullptr,
                       Data *residual = nullptr, DataType mixedType = FLOAT32);
        void HyperMixNormalized(Data &normalized,
                                const std::string &prefix,
                                Data &mixedInput,
                                Data *injectionWeights,
                                const Data *projectionStorage = nullptr, Data *prefillResidual = nullptr,
                                DataType prefillOutputType = FLOAT32);
        void HyperCombine(const Data &hyperInput, const Data &blockOutput,
                          const Data &injectionWeights, Data &output);
        void HyperCombineRMSNorm(const Data &hyperInput,
                                 const Data &blockOutput,
                                 const Data &injectionWeights,
                                 Data &normWeight,
                                 Data &output,
                                 Data &normalized,
                                 Data *normalizedStorage = nullptr);

        void AppendPLEDiskRows(int token, int &previous1, int &previous2, std::vector<int32_t> &rows) const;
        int64_t PLEHashRow(const int *shifted, int head) const;
        void RunPLE(const Data &hyperInput, const Data &inputIds,
                    RequestState &state, Data &output,
                    const std::vector<int> *hostInputTokens = nullptr,
                    const DiskEmbeddingRowReader::Ticket *prefetched = nullptr,
                    Data *normalizedCapture = nullptr, Data *preparedEmbedding = nullptr);
        void PreparePLEEmbedding(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embedding, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched);
        bool TryPrepareDiskPrefillPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embedding, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, bool parallel);
        std::vector<float> PLEEmbeddingRows(const Data &inputIds, RequestState &state,
            const std::vector<int> *tokens, const DiskEmbeddingRowReader::Ticket *prefetched);
        void ProjectPLEInputs(const std::string &prefix, Data &embedding, const Data &residual,
                             Data &key, Data &query, Data &value);
        void RunPLEProjection(Data &embedding, const Data &hyperInput,
            RequestState &state, Data &output, Data *normalizedCapture = nullptr,
            bool stableHistory = false,
            Data *overrideHistoryIn = nullptr, Data *overrideHistoryOut = nullptr);
        void RunPLEFromProjected(Data &keyNormed, Data &queryNormed, Data &value,
            const Data &hyperInput, RequestState &state, Data &output,
            Data *normalizedCapture = nullptr, bool stableHistory = false,
            Data *overrideHistoryIn = nullptr, Data *overrideHistoryOut = nullptr);
        bool TryCommitPLEPrefix(RequestState &state, const Data &normalized,
                                const std::vector<int> &tokens, int count);
#ifdef USE_CUDA
        bool StagePackedPrefillPLE(const std::vector<int> &tokens, RequestState &state,
            std::shared_ptr<PinnedInputStaging> &staging, Data &embedding, int device);
        bool StagePackedPLE(const std::vector<std::array<int,3>> &keys, PinnedInputStaging &staging,
                            Data &destination, const std::vector<int> &dims, int device, bool overlapUpload = false);
#endif
        void RunThreadTpPLE(const Data &hyperInput, const Data &inputIds,
                    RequestState &state, Data &output,
                    const std::vector<int> *hostInputTokens,
                    const DiskEmbeddingRowReader::Ticket *prefetched, bool packedPrefill);
        void MaterializePLEHostHistory(RequestState &state);
        void BuildQSAMask(int layer, const std::string &attentionPrefix,
                          const Data &input,
                          const Data &baseMask, const Data &positionIds,
                          int previousLength, bool deviceCompatibleMask,
                          RequestState &state,
                          Data &qsaMask, Data &qsaIndices,
                          Data *rawKeyCapture = nullptr,
                          bool fixedCausalWidth = false,
                          const Data *preprojectedIndexQk = nullptr);
        void MaterializeQsaHostHistory(int layer, int length,
                                       RequestState &state);
        struct FullAttentionProjections { Data *queryGate, *key, *value; };
        struct LinearAttentionConvolution {
            Data values;
            bool mixedPrefill = false, sequential = false;
        };
        struct LinearAttentionProjections {
            Data *qkv, *z, *beta, *alpha;
            LinearAttentionConvolution *convolution = nullptr;
        };
        void ProjectFullAttention(const std::string &attention, Data &input,
                                  FullAttentionProjections &projections);
        void ProjectLinearAttention(int layer, Data &input,
                                    LinearAttentionProjections &projections,
                                    const std::function<void()> &qkvReady = {},
                                    bool fuseGateActivations = false,
                                    bool *fusedGatesDone = nullptr);
        void ConvolveLinearAttention(int layer, Data &qkv, Data &pastConv,
                                     LinearAttentionConvolution &convolution,
                                     Data *convInputCapture = nullptr);
        // Prepared projections allow unrelated request segments to share the
        // weight reads. Optional output captures defer only the final Linear;
        // cache updates and recurrent math still belong to each request.
        void RunFullAttention(int layer, const Data &input,
                              const Data &attentionMask,
                              const Data &positionIds,
                              bool qsaDeviceCompatibleMask,
                              Data &pastKey, Data &pastValue,
                              RequestState &state, Data &output,
                              Data *qsaRawKeyCapture = nullptr,
                              int decodeReserveTokens = 0,
                              const FullAttentionProjections *projections = nullptr,
                              Data *outputProjectionInput = nullptr,
                              Qwen4KvPrefetch *prefetch = nullptr);
#ifdef USE_CUDA
        // Shared by target decode/verification and the MTP draft. Storage
        // preparation never commits a token; graph replay owns all GPU work.
        bool PrepareFullAttentionGraphStorage(int layer, Data &pastKey, Data &pastValue,
            RequestState &requestState, int sequence, int device,
            TargetVerificationCapture *verificationCapture, std::vector<uint64_t> &signature,
            Qwen4PageTableBatch *pageTables = nullptr);
        bool RunFullAttentionGraph(int layer, const std::string &attention, const Data &input,
            Data &pastKey, Data &pastValue, RequestState &requestState,
            DecodeCudaGraphState *graphState, int device, int sparseWidth, bool dense,
            bool verification, TargetVerificationCapture *capture, Data &output,
            const FullAttentionProjections *projections = nullptr, Data *outputProjectionInput = nullptr);
        struct FullAttentionGraphRequest {
            Data *key, *value;
            RequestState *state;
            DecodeCudaGraphState *graph;
            TargetVerificationCapture *capture;
            int rows;
        };
        bool RunFullAttentionBatchGraph(int layer, const std::string &attention,
            const Data &input, const std::vector<FullAttentionGraphRequest> &requests,
            FullAttentionProjections projections, Data &unprojected, bool projectionsReady = true,
            Data *pagedBatchMeta = nullptr,
            const void *indirectQsaPack = nullptr, int indirectQsaMaxCap = 0);
#endif
        void RunFullAttentionWithPrefix(
                              int stateLayer,
                              const std::string &attentionPrefix,
                              const Data &input,
                              const Data &attentionMask,
                              const Data &positionIds,
                              bool qsaDeviceCompatibleMask,
                              Data &pastKey, Data &pastValue,
                              RequestState &state, Data &output,
                              Data *qsaRawKeyCapture = nullptr,
                              int decodeReserveTokens = 0,
                              const FullAttentionProjections *projections = nullptr,
                              Data *outputProjectionInput = nullptr,
                              Qwen4KvPrefetch *prefetch = nullptr);
        void RunLinearAttention(int layer, const Data &input, Data &pastConv, Data &pastRecurrent,
                                Data &output, TargetVerificationCapture *capture = nullptr,
                                bool saveRecurrentState = false,
                                const LinearAttentionProjections *projections = nullptr,
                                Data *outputProjectionInput = nullptr);
        // A row segment borrows the request's state. Device graphs own their
        // capture storage; eager and verification passes use the same layer math.
        struct AttentionBatchRow {
            int start, length;
            std::vector<std::pair<Data, Data>> &cache;
            RequestState &state;
            const Data &mask, &positions;
            bool compatibleMask;
            int reserve;
            TargetVerificationCapture *capture;
            DecodeCudaGraphState *graph = nullptr;
            int graphDevice = -1, width = 0;
        };
        void RunBatchGdn(int layer, Data &input, const std::vector<AttentionBatchRow> &batch,
                         bool independentDecode, Data &output,
                         const void *indirectConvSpec = nullptr, const void *indirectGdnSpec = nullptr,
                         Data *deferredOutProjInput = nullptr);
        void RunBatchQsa(int layer, Data &input, const std::vector<AttentionBatchRow> &batch,
                         Data *pagedMeta, Data &output,
                         const void *indirectQsaPack = nullptr, int indirectQsaMaxCap = 0,
                         Data *deferredOutProjInput = nullptr);
        struct MoEExecutionPlan {
            ExecutionMode backend = ExecutionMode::Cpu;
            int deviceLayer = 0;
            std::string mlpPrefix;
            // Borrow the original tables: caches key on their data() addresses.
            // Device shards and quantization remain in Data; graph capability
            // is checked for the current shape, format and TP configuration.
            std::vector<Data *> *weights = nullptr, *bias = nullptr;
        };
        std::vector<MoEExecutionPlan> targetMoePlans;
        MoEExecutionPlan draftMoePlan;
        void PrepareMoEExecutionPlans();
        bool UsesGpuMoE(const MoEExecutionPlan &plan);

        struct MoEResult {
            Data sharedOutput;
            // The backend has queued the peer completion wait on the consumer
            // stream. Consume this borrowed result before the next expert call
            // reuses the peer buffer; only the graph boundary performs the join.
            Data *peerOutput = nullptr;
            bool sharedDeferred = false;
            void Reset() { peerOutput = nullptr; sharedDeferred = false; }
            int JoinMask() const { return int(sharedDeferred) + 2 * int(peerOutput != nullptr); }
        };
        struct MoEPrepared {
            Data index, score;
            MoEResult result;
#ifdef USE_CUDA
            std::shared_ptr<HybridMoeRemoteWorkspace> remote;
#endif
            // Optional stable, graph-owned destination; never owned here.
            Data *outputTarget = nullptr;
            bool readbackPrepared = false;
        };
        void SelectMoEExperts(Data &routerLogits, Data &index, Data &score);
        void RunSharedExpert(const std::string &mlp, Data &input,
                             Data &gateUp, Data &hidden, Data &gate, Data &output,
                             bool deferGate = false);
        void PrepareMoERouting(int layer, const Data &input, MoEPrepared &prepared);
        void RunMoE(int layer, const Data &input, Data &output,
                   bool reduceOutput = true, PrefillStageContext *prefill = nullptr,
                   MoEPrepared *prepared = nullptr,
                   const std::function<void()> &sharedGraph = {}, HybridMoeBatch *batchWorkspace = nullptr,
                   const Data *precomputedHalfInput = nullptr);
        void RunMoE(const MoEExecutionPlan &plan, const Data &input, Data &output,
                    bool reduceOutput = true, PrefillStageContext *prefill = nullptr,
                    MoEPrepared *prepared = nullptr,
                    const std::function<void()> &sharedGraph = {}, HybridMoeBatch *batchWorkspace = nullptr,
                    const Data *precomputedHalfInput = nullptr);

        bool HasDFlashDraft() const;
        bool HasMtpWeights() const;
        bool MtpSupportsGenerationConfig(
            const GenerationConfig &generationConfig) const;
        bool CanCloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const;
        std::shared_ptr<MtpRuntimeState> CloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const;
#ifdef USE_CUDA
        int SampleMtpDraftLogits(MtpRuntimeState &state, const Data &logits,
            bool deviceSampling, int sampledTokenOffset, float *embeddingToken = nullptr, float *peak = nullptr);
        std::vector<int> SampleThreadTpMtpBatch(const std::vector<MtpRuntimeState*> &states, const Data &shard, float *peaks);
        bool TryRunMtpDraftFullGraph(MtpRuntimeState &state, const Data &targetHidden,
            const Data &inputEmbeds, const Data &positions, int segmentKey, bool deviceSampling,
            Data *sampledTokenIds, Data *sampledTokenValues, int sampledTokenOffset,
            Data *nextMultiHidden, float *topProbability, int &token,
            const Data *tokenIds = nullptr);
#endif
        int RunMtpDraft(MtpRuntimeState &state,
                        const Data &targetHiddenStates,
                        const std::vector<int> &inputTokens,
                        const std::vector<int> &positions,
                        Data *nextMultiHidden,
                        bool sampleToken,
                        const Data *deviceTokenIds = nullptr,
                        Data *sampledTokenIds = nullptr,
                        Data *sampledTokenValues = nullptr,
                        int sampledTokenOffset = 0,
                        float *topProbability = nullptr,
                        std::mutex *embeddingMutex = nullptr);
        void CaptureRequestRuntimeCheckpoint(
            RequestState &state,
            const std::map<int, int> &qsaLengths,
            RequestRuntimeCheckpoint &checkpoint,
            Qwen4RuntimeTensorCopies *pendingCopies = nullptr);
        enum class PositionLayout { Text, Media, CompactMedia };
        static void SetPositionLayout(RequestState &state, PositionLayout layout);
        bool PrepareMediaDecode(std::vector<std::pair<Data, Data>> &cache,
            const std::map<std::string, std::vector<Data *>> &media, Data &position);
        bool TruncateMultimodalHostQsa(RequestState &state, int layer, int length);
        void RestoreRequestRuntimeCheckpoint(
            RequestState &state,
            const RequestRuntimeCheckpoint &checkpoint,
            bool restoreQsa = true,
            bool synchronize = true);
        void PrepareTargetCommitPlan(std::vector<std::pair<Data, Data>> &pastKeyValues,
                                     TargetVerificationCapture &capture);
        void CaptureTargetRuntimeCheckpoint(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            TargetRuntimeCheckpoint &checkpoint,
            bool synchronize = true,
            bool captureLinearRecurrent = true,
            bool commitRecurrent = false);
        void EnsureTargetRecurrentStorage(std::vector<std::pair<Data, Data>> &cache,
                                          TargetRuntimeCheckpoint &checkpoint);
        void FlushDeferredLinearCommit(RequestState &state,
                                       std::vector<std::pair<Data, Data>> &pastKeyValues);
        void FinishTargetVerification(const Data &ids, const Data &positions,
            const std::vector<int> &tokens, int committed,
            std::vector<std::pair<Data, Data>> &cache, RequestState &state, bool synchronizeRollback);
        void CommitTargetVerificationPrefix(
            const Data &candidateIds,
            const Data &candidatePositionIds,
            const std::vector<int> &candidateTokens,
            int committedInputs,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            const TargetRuntimeCheckpoint &checkpoint,
            TargetVerificationCapture &capture,
            bool synchronize = true);
#ifdef USE_CUDA
        void VerifyNativeMtpLogits(const std::vector<ForwardWorkspace*> &lanes, Data &logits,
                                   const std::function<void()> &submitted = {});
#endif
        void ProjectTargetLogits(Data &hidden, Data &logits, bool verifying);
        std::vector<std::vector<int>> ForwardTargetBatch(const std::vector<ForwardState*> &frames,
            const std::function<void()> &publishKv);
        std::vector<int> RunMtpDraftBatch(const std::vector<BatchedRequest*> &requests,
                                        const std::vector<Data*> &hidden,
                                        std::vector<Data> &nextHidden, std::vector<float> &probabilities,
                                        const Data *deviceIds, float *nextEmbeddingIds, float *peaks,
                                        BatchGraph *&continuation);
        void ForwardMtpBatch(const std::vector<BatchedRequest*> &requests,
            const std::function<void()> &publishKv = {});
        bool TryForwardDecodeBatch(const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &cache,
            RequestState &state, const GenerationConfig &config,
            const LastTokensManager &lastTokens, std::vector<std::vector<float>*> *logits,
            int &token);
        void RunMtpEmbedding(const Data &tokenIds, Data &embeddings);
        float DraftMinProbability(bool *adaptive = nullptr, bool ignoreWarmup = false) const;
        AdaptiveDraftWindow *DraftWindow(int batch);
        int ConfidentDrafts(const MtpRuntimeState &mtp, int limit, float minProbability,
                            std::vector<float> *peaks = nullptr) const;
        void GenerateMtpProposals(MtpRuntimeState &mtp, const GenerationConfig &config, const Data &hidden,
            const std::vector<int> &tokens, const std::vector<int> &positions, AdaptiveDraftWindow *window = nullptr);
        void GenerateMtpProposalBatch(const std::vector<BatchedRequest*> &requests, AdaptiveDraftWindow *window = nullptr);
        ExecutionMode executionMode = ExecutionMode::Cpu;
        void InitExecutionMode();
        void PrepareForward(ForwardWorkspace &, Qwen4PagedAppendBatch *pages = nullptr);
        int BeginForwardLayer(ForwardWorkspace &, int &layer);
        bool RunForwardAttention(ForwardWorkspace &, int layer);
        void EndForwardLayer(ForwardWorkspace &, int layer);
        std::vector<int> FinishForward(ForwardWorkspace &);
        struct HybridExecutionScope;
        struct DraftGraphPolicy {
            bool device = false, tp = false, hybrid = false, placementCompatible = false;
        };
        DraftGraphPolicy GpuDraftGraphPolicy(int sequence) const;
        DraftGraphPolicy HybridDraftGraphPolicy(int sequence);
        std::vector<std::vector<int>> HybridWorkerCpuSets(const std::vector<int> &devices) const;
        void PrefetchHybridExperts(const Data &inputIds, bool pipelinedPrefill, int layer, int endLayer);
        void PrepareHybridExperts(bool hasMtpWeights);
        std::vector<int> ForwardGpu(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill);
        std::vector<int> ForwardHybrid(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill);
        void RunGpuMoE(const MoEExecutionPlan &plan,
            const Data &input, Data &output, bool reduceOutput, PrefillStageContext *prefill,
            MoEPrepared *prepared, const std::function<void()> &sharedGraph,
            const Data *precomputedHalfInput = nullptr);
        void RunHybridMoE(const MoEExecutionPlan &plan,
            const Data &input, Data &output, bool reduceOutput, PrefillStageContext *prefill,
            MoEPrepared *prepared, const std::function<void()> &sharedGraph, HybridMoeBatch *batchWorkspace);

        std::vector<int> ForwardTarget(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *logits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens = nullptr,
            bool materializeCausalMaskOnGraphFallback = false,
            const Data *precomputedEmbedding = nullptr,
            PrefillStageContext *prefill = nullptr);

        bool TryRunThreadTpPrefixCudaGraph(
            Data &hiddenStates,
            std::vector<std::pair<Data, Data>> &pastKeyValues);
        bool TryRunDecodeCudaGraphBackbone(
            ExecutionMode graphMode,
            int graphStartLayer,
            bool startBeforeAttention,
            const Data &hiddenStates,
            const Data &attentionOutput,
            const Data &attentionInjection,
            const Data &attentionMask,
            const Data &positionIds,
            bool qsaDeviceCompatibleMask,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &requestState,
            Data &logits,
            Data *targetMultiHidden,
            TargetVerificationCapture *verificationCapture,
            int graphEndLayer = -1, Data *stageOutput = nullptr, Data *pleEmbedding = nullptr);

        std::shared_ptr<PrefixSnapshot> FindPrefixSnapshotLocked(
            const std::vector<int> &tokens, int maxCachedLen,
            int exactLen = -1, const std::vector<ResponseContext::PrefixImage> &images = {}) const;
        static std::shared_ptr<PrefixSnapshot> FindCommonPrefixSnapshot(
            const std::vector<Qwen4ExpModel *> &models,
            const std::vector<int> &tokens, int maxCachedLen,
            const std::vector<ResponseContext::PrefixImage> &images = {});
        bool FindHistoryForRequest(std::vector<int> &tokens, int &cacheLen,
                                   const std::vector<ResponseContext::PrefixImage> &images);
        bool RestoreThreadTpPrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot);
        bool CanRecordPrefixSnapshot() const;
        void RetireKvMemSuffix(int length);
        bool ClaimKvMemPrefixLane(const Data *key, const std::shared_ptr<PrefixSnapshot> &snapshot);
        // 0 = copied snapshot, 1 = in-place snapshot without a lane
        // (maxBatch==1), 2+lane = in-place snapshot bound to one lane,
        // -1 = mixed/invalid layout (must not restore).
        int PrefixSnapshotLaneMode(const PrefixSnapshot &snapshot) const;
        void ReleaseKvMemPrefixLane(const Data *key, bool discard);
        void ParkIdlePrefixBackings();
        bool ClaimThreadTpColdPrefixLanes(const std::vector<const Data *> &keys);
        bool ClaimThreadTpPrefixLanes(const std::vector<const Data *> &keys,
                                      const std::shared_ptr<PrefixSnapshot> &snapshot, int lane, bool &copy);
        bool CanAdmitThreadTpPrefixLane(const Data *key);
        int MediaPrefixBoundary(const RequestState &state) const;
        bool ShouldRecordPrefixSnapshot(
            const std::vector<std::pair<Data, Data>> &pastKeyValues,
            const RequestState &state, int &cachedLen, int promptLength = 0, bool outputEnd = false) const;
        bool IsDecodeEnd(const GenerationConfig &config, int length, int token) const;
        bool FinishVerifiedOutput(const GenerationConfig &config, const MtpRuntimeState &mtp,
            const std::vector<int> &verified, const std::vector<unsigned char> &accepted,
            std::vector<int> &output, AdaptiveDraftWindow *window = nullptr) const;
        void RecordMtpBoundary(std::vector<std::pair<Data, Data>> &cache, RequestState &state,
                               const GenerationConfig &config, Data &hidden,
                               std::vector<int> &tokens, std::vector<int> &positions, bool outputEnd);
        PrefixSnapshot::Priority EvictionPriorityLocked(const PrefixSnapshot &snapshot) const;
        bool PlanPrefixUpdateLocked(PrefixUpdate &update) const;
        void ApplyPrefixUpdateLocked(const PrefixUpdate &update);
        void OfferPrefixSnapshotLocked(PrefixUpdate update);
        static void PublishTpPrompt(const std::vector<Qwen4ExpModel *> &models);
        void MaybeRecordPrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state, int promptLength = 0, bool outputEnd = false);
        bool RestorePrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot);
        bool RestorePrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const std::shared_ptr<PrefixSnapshot> &snapshot, int reservation = 0,
            bool copyBacking = false, bool hasMedia = false);

        void DumpTensorIfRequested(const std::string &name, const Data &data) const;

        // Shared by all TP ranks. Outlives the captured lookups, not the host weight.
        std::shared_ptr<void> embeddingRegistration;
        bool HasDeviceEmbedding() const {
            return !GetLowMemMode() && (GetCudaEmbedding() || embeddingRegistration);
        }
        void PrepareMappedEmbedding(const std::vector<int> &devices);
    };
}

#endif // FASTLLM_QWEN4_EXP_H
