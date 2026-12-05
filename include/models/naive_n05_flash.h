#ifndef FASTLLM_NAIVE_N05_FLASH_H
#define FASTLLM_NAIVE_N05_FLASH_H

#include "basellm.h"
#include "models/naive_draft_width.h"
#include "models/naive_indexer_compute.h"
#include "models/naive_moe_dispatch.h"
#include "parallel/model.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <map>
#include <deque>
#include <random>
#include "utils/persistent_worker_group.h"

struct FastllmCudaMimoEp8Mega;
struct FastllmDraftHeadCall;
struct FastllmNaiveTrimItem;
namespace fastkv { class HostCache; }

namespace fastllm {
    inline bool NaiveAllSpeculativeGraphBatches() {
        static const bool enabled = [] {
            const char *value = std::getenv("FASTLLM_NAIVE_ALL_SPECULATIVE_GRAPH_BATCHES");
            return value && value[0] == '1' && value[1] == 0;
        }();
        return enabled;
    }

    inline int NaiveSpeculativeGraphBucket(int count, int limit) {
        if (NaiveAllSpeculativeGraphBatches()) return std::max(1, count);
        int64_t bucket = 1;
        if (count <= 16) bucket = std::max(1, count);
        else if (count <= 32) bucket = ((count + 1) / 2) * 2;
        else if (count <= 48) bucket = ((count + 3) / 4) * 4;
        else if (count <= 128) bucket = ((count + 7) / 8) * 8;
        else while (bucket < count) bucket *= 2;
        return std::max(count, int(std::min<int64_t>(bucket, limit)));
    }

    struct FastllmTpExperts;
    class CudaWorkspace;
    class PDStateWriter;
    class PDStateReader;
    class NaiveN05FlashModel : public basellm, public parallel::AttentionParallelModel {
    protected:
        static constexpr int MaxTPDecodeBatch = 512;
        // Ordinary serving captures one token per request. Keep its shape
        // budget independent of speculative verification and KVMem admission.
        static constexpr int MaxServingDecodeBatch = 1024;
        struct TargetCapture;
        struct LogitsSelection;
        struct TargetBatch;
    public:
        NaiveN05FlashModel();
        ~NaiveN05FlashModel() override;
        void InitParams() override;
        void ConfigureAttentionParallel(int attentionDP) override;
        void ConfigureDraftParallel(int ranks, bool replicas);
        void SetIndexerDataType(DataType dataType) override;
        void SetIndexerComputeFP8(bool enabled);
        void SetIndexerCompute(NaiveIndexerCompute mode);
        void SetKVCacheDataType(DataType dataType) override;
        void SetIndexerTPStorage(bool shardByLayer, bool shardByContext = false);
        std::map<std::string, std::vector<std::pair<std::string, DataType>>>
        GetTensorMap(const std::vector<std::string> &names) override;
        int Forward(const Data &inputIds, const Data &attentionMask,
                    const Data &positionIds,
                    std::vector<std::pair<Data, Data>> &pastKeyValues,
                    const GenerationConfig &generationConfig = GenerationConfig(),
                    const LastTokensManager &lastTokens = LastTokensManager(),
                    std::vector<float> *logits = nullptr) override;
        std::vector<int> ForwardBatch(int batch, const Data &inputIds,
                    const std::vector<Data *> &attentionMask,
                    const std::vector<Data *> &positionIds, const std::vector<int> &seqLens,
                    std::vector<std::pair<Data *, Data *>> &pastKeyValues,
                    const std::vector<GenerationConfig> &generationConfigs,
                    const LastTokensManager &lastTokens = LastTokensManager(),
                    std::vector<std::vector<float> *> *logits = nullptr) override;
        Data ForwardSingleGPU(int rank, const Data &inputIds, const Data &positions,
                              std::vector<std::pair<Data, Data>> &kv,
                              const GenerationConfig &config, const Data *embedding = nullptr,
                              TargetCapture *capture = nullptr, float *candidateResult = nullptr,
                              const LogitsSelection *selection = nullptr, const TargetBatch *batch = nullptr);
        bool PopPendingResponseToken(ResponseContext *context, int previousToken,
                                     int &token) override;
        bool TakeVerifiedSuffixes(const std::vector<ResponseContext *> &contexts,
            const std::vector<int> &first, int totalLimit, std::vector<std::vector<int>> &suffixes) override;
        bool NeedAttentionMask(int, int) override { return false; }
        bool SupportsPrefillBatching() const override;
        bool SupportsKVReplay() const override {
            return attentionDP == 1 && !draftEnabled && !kvMemConfig.enabled && !tpPagedCaches.empty();
        }
        void ReleaseKVForReplay(ResponseContext *context) override;
        int GetPrefillBatchGroups() const override { return attentionDP; }
        bool SupportsChunkedPrefillScheduling() const override { return SupportsPrefillBatching(); }
        int GetPrefillBatchGroup(const ResponseContext *context) const override;
        // Bound idle TP prefill workspace with the shared pressure-aware pool.
        bool RetainCudaWorkspace() const override { return tpDevices.size() > 1; }
        // Prefix reuse requires both resident full-attention pages and a GPU SWA checkpoint.
        bool UseGenericHistoryCache() const override { return false; }
        bool TryRestoreHistoryCache(std::vector<int> &tokens, int &cacheLen) override;
        bool DeferHistoryCacheRestore() const override { return !tpPagedCaches.empty(); }
        PagedCacheManager *GetPagedKVCacheManager(int layer, bool key) const override;
        PagedCacheManager *GetPagedKVCacheBudgetManager(const ResponseContext *context) const override;
        std::vector<std::pair<int, PagedCacheManager *>> GetPagedKVCacheManagersForRequest(
            int layer, bool key, const ResponseContext *context) const override;
        std::vector<std::pair<int, PagedCacheManager *>> GetPagedKVCacheManagers(int layer, bool key) const override;
        bool TryRecordPagedPrefixCacheExtra(ResponseContext *context) override;
        int QueryPagedPrefixCacheExtra(ResponseContext *context, int length) const override;
        int PreviewPagedPrefixCacheExtra(ResponseContext *context, int length,
                                         PrefillPrefixPreview &preview) const override;
        bool RestorePagedPrefixCacheExtra(ResponseContext *context, int length) const override;
        void TryRecordResponseContext(ResponseContext *context) override;
        bool CanAdmitResponseContext(const ResponseContext *context) const override;
        bool TryAdmitResponseContext(ResponseContext *context) override;
        void OnResponseContextCreated(ResponseContext *context) override;
        void OnResponseContextRemoved(ResponseContext *context) override;
        void OnResponseContextFinished(ResponseContext *context) override;
        bool SetSaveHistoryChat(bool save) override;
        void ConfigureHostPrefixCache(size_t bytes, int64_t kvBytes = -1, int64_t swaBytes = -1);
        bool TryRestoreHostPrefix(ResponseContext &context, int gpuTokens, bool &requery) override;
        void PlanPDPrefillMemory(const PDPrefillLimits &limits) override;
        std::vector<std::shared_ptr<CudaMemoryReservation>> ActivatePDPrefillMemory(const PDPrefillLimits &limits) override;
        std::string PDLayout() const override;
        std::string PDAlternateLayout() const override;
        fastkv::Message PDAlternateState(const fastkv::Message &state) const override;
        bool SupportsPDFirstToken() const override { return attentionDP > 1 && !sparseKv; }
        bool SupportsPDKvMemDecode() const override { return true; }
        std::shared_ptr<PDReceiveState> PreparePDReceive(ResponseContext &context) override;
        std::vector<int> PDDevices() const override { return tpDevices; }
        std::vector<int> PDRequestDevices(const ResponseContext &context) const override;
        int PDGroupCount() const override { return attentionDP; }
        int PDRequestGroup(const ResponseContext &context) const override { return GetPrefillBatchGroup(&context); }
        bool SelectPDRequestGroup(ResponseContext &context, const std::vector<size_t> &available,
                                  size_t required) override;
        bool HasPDResidentPrefixCache() const override { return saveHistoryChat && !tpPagedCaches.empty(); }
        fastkv::Message ExportPDState(ResponseContext &context) override;
        std::function<fastkv::Message()> PreparePDExport(ResponseContext &context) override;
        void ReleasePDExportSources(ResponseContext &context) override;
        fastkv::CacheSnapshot DescribePDCache(ResponseContext &context, const fastkv::Message &state) override;
        void ImportPDState(ResponseContext &context, const fastkv::Message &state) override;
        void AddPromptCache(const std::vector<int> &tokens) override;
        int GetKVCacheRetainedTokens(int layer) const override;
        void WarmUp() override;
        int VerifiedDecodeWidth() const override;
        bool RunVerifiedDecode(const std::vector<ResponseContext *> &contexts, std::unique_lock<std::mutex> &lock,
            int limit, long long budget, long long *generated, std::chrono::system_clock::time_point *lastLog) override;
        bool SupportsDecodePipeline() const override;
        bool SupportsDecodePipelineHistory() const override { return true; }
        std::unique_ptr<DecodePipeline> CreateDecodePipeline(
            const std::vector<ResponseContext *> &contexts) override;
        void ConfigureKvMem(const KvMemConfig &config) override;
        bool SupportsKvMem() const override { return true; }
        bool SupportsKvMemBatch() const override { return true; }
        bool SupportsKvMemPrefixCache() const override { return true; }
        bool SupportsSharedPagedKVPool() const override { return !tpPagedCaches.empty(); }
        bool UsesPackedMoeSource() const { return tpPackedMoeSources; }
        int Ep8ExpertDevice(int expert, const std::vector<int> &loadDevices) const {
            AssertInFastLLM(tpEp8Mega && loadDevices == tpDevices && expert >= 0 && expert < num_experts,
                           "MiMo EP8 expert loading must use the same ordered devices as TP.");
            return tpDevices.at(expert / (num_experts / tpDevices.size()));
        }
        std::string MakeInput(const std::string &history, int,
                              const std::string &input) override { return history + input; }
        std::string MakeHistory(const std::string &history, int,
                                const std::string &input,
                                const std::string &output) override { return history + input + output; }

    protected:
        // Empty rows select deferred host inputs for mixed sampling paths.
        struct DraftVerifyInput {
            std::function<void()> materialize;
            std::vector<const float *> rows;
            std::vector<int> strides;
            // Per live request. A newly admitted row uses its prompt position.
            std::vector<const int *> continuationRows;
            std::vector<int> promptPositions;
            std::vector<void *> ready;
            // One reusable event per sampling device; inactive ranks leave a null slot.
            std::vector<void *> logitsReady;
        };
        // Batch-major request descriptors, borrowed only for one forward. KV
        // storage remains owned by each response; weights are shared by all rows.
        struct TargetBatch {
            const std::vector<std::pair<Data *, Data *>> &kv;
            const std::vector<GenerationConfig> &configs;
            const std::vector<int> &lengths;
            int layers;
            const DraftVerifyInput *proposals = nullptr;
            // DP groups borrow request sampling state for the duration of a forward.
            const std::vector<int> *configRows = nullptr;
            const GenerationConfig *paddingConfig = nullptr;
            const GenerationConfig &Config(int row) const {
                if (configRows) row = configRows->at(row);
                return paddingConfig && size_t(row) >= configs.size() ? *paddingConfig : configs.at(row);
            }
            int Size() const { return lengths.size(); }
            bool Decode() const {
                return std::all_of(lengths.begin(), lengths.end(), [](int n) { return n == 1; });
            }
            Data &Key(int sequence, int layer) const { return *kv[sequence * layers + layer].first; }
            Data &Value(int sequence, int layer) const { return *kv[sequence * layers + layer].second; }
        };
        // Only window payloads live here; full DSA/indexer KV stays in the page pool.
        static constexpr int MaxPrefillSnapshots = 3;
        static constexpr int PrefixSnapshotsPerRequest = MaxPrefillSnapshots + 1;
        // Interleaved logical IDs keep draft sharding stable. Only the local row
        // is materialized on the attention group's devices.
        struct WindowSlots {
            std::mutex mutex;
            std::vector<std::vector<int>> free;
            int spareRows = 0;
            void Init(int groups, int perGroup, int spare = 0) {
                spareRows = spare;
                free.resize(groups);
                for (int group = 0; group < groups; ++group) {
                    free[group].reserve(perGroup);
                    for (int row = perGroup - 1; row >= 0; --row)
                        free[group].push_back(row * groups + group);
                }
            }
            int Take(int group, bool request = true) {
                std::lock_guard<std::mutex> lock(mutex);
                auto &slots = free.at(group);
                if ((int)slots.size() <= (request ? spareRows : 0)) return -1;
                int slot = slots.back(); slots.pop_back();
                return slot;
            }
            void Return(int slot) {
                std::lock_guard<std::mutex> lock(mutex);
                free.at(slot % free.size()).push_back(slot);
            }
            bool Available(int group) {
                std::lock_guard<std::mutex> lock(mutex);
                return (int)free.at(group).size() > spareRows;
            }
            int Row(int slot) const { return slot / int(free.size()); }
        };
        struct PrefixPool {
            WindowSlots slots;
            std::vector<Data> storage;
            std::vector<size_t> offsets;
            size_t slotBytes = 0;
            size_t draftSlotBytes = 0;
            // Distribute complete normalized-input checkpoints across TP ranks.
            // Keeping a slot intact also supports peers without direct GPU access.
            std::vector<Data> draftStorage;
            static int DraftShardSlots(int slots, int rank, int ranks) {
                return (slots + ranks - 1 - rank) / ranks;
            }
            Data &DraftShard(int slot) { return draftStorage.at(slot % draftStorage.size()); }
            size_t DraftOffset(int slot) const { return size_t(slot / draftStorage.size()) * draftSlotBytes; }
            // Serialized by historyMutex. Metadata previews never own slots.
            uint64_t historyVersion = 0;
            uint64_t orphanWindows = 0, evictedWindows = 0, recycledWindows = 0, noWindowSlots = 0;
            // Optional rows are appended after the ordinary pool, one per DP group.
            int branchStart = -1;
            WindowSlots branchSlots;
            int SlotCount(int requests, int64_t budget) const {
                if (!slotBytes) return 0;
                // Reserve all active checkpoints before spending spare budget
                // on completed history. The caller must check the total fits.
                return (int)std::max<int64_t>((int64_t)requests * PrefixSnapshotsPerRequest,
                    std::min<int64_t>((int64_t)requests * 8,
                        std::max<int64_t>(0, budget) / 32 / (slotBytes + draftSlotBytes)));
            }
        };
        struct PrefixSnapshot {
            std::shared_ptr<PrefixPool> pool;
            int slot = -1, length = 0;
            int ownerDevice = -1;
            bool draftReady = false;
            bool branchOnly = false;
            std::vector<int> tokens;
            uint64_t tokenHash = 0; // Immutable with tokens after publication.
            // Observe the resident full-prefix endpoint without pinning KV.
            // Generation checks prevent a recycled physical page from reviving
            // a stale window checkpoint.
            PagedCacheManager *fullPool = nullptr;
            int fullPage = -1;
            long long fullGeneration = 0;
            struct CheckpointPage {
                PagedCacheManager *pool;
                int page;
                long long generation;
            };
            std::vector<CheckpointPage> checkpointPages;
            bool HasResidentPrefix() const {
                return fullPool && fullPool->IsCachedPage(fullPage, fullGeneration);
            }
            bool HasDedicatedSlot() const { return branchOnly && pool && pool->branchStart >= 0; }
            ~PrefixSnapshot() {
                for (const auto &entry : checkpointPages)
                    entry.pool->ReleasePrefixCheckpoint(entry.page, entry.generation);
                if (pool && slot >= 0) {
                    if (HasDedicatedSlot()) pool->branchSlots.Return(slot - pool->branchStart);
                    else pool->slots.Return(slot);
                }
            }
        };
        using PrefixSnapshots = std::vector<std::shared_ptr<PrefixSnapshot>>;
        void ReleaseRequestWindowStorage(ResponseContext *context, int threadLimit = GetThreads());
        struct HostPrefixTransfer;
        size_t hostPrefixBytes = 0;
        int64_t hostPrefixSwaBytes = -1;
        std::shared_ptr<fastkv::HostCache> hostPrefixCache;
        void PublishHostPrefix(ResponseContext &context, const std::shared_ptr<PrefixSnapshot> &snapshot);
        bool RestorePrefixWindow(ResponseContext *context, const std::shared_ptr<PrefixSnapshot> &snapshot) const;
        int TryTakePrefixSlot(int group, bool branchOnly);
        int TakeHistorySlot(int group);
        void RetirePrefixSnapshot(std::shared_ptr<PrefixSnapshot> &snapshot);
        PrefixSnapshots BeginPrefixSnapshots(const Data &key, int past, int length);
        void FinishPrefixSnapshots(const Data &key, const PrefixSnapshots &snapshots, bool prefill);
        struct PrefixWindowCopies {
            std::vector<void *> destinations;
            std::vector<const void *> sources;
            std::vector<size_t> bytes;
            void Submit() const;
        };
        void AppendPrefixWindowCopies(PrefixWindowCopies &copies, const PrefixSnapshot &snapshot,
                                      int rank, int layer, const Data &key, const Data &value,
                                      int first, bool ring);
        void CopyPrefixWindow(const PrefixSnapshot &snapshot, int rank, int layer,
                              const Data &key, const Data &value, int first, bool ring);

        struct LogitsOptions {
            int count = 0;
            bool greedy = false;
            bool cudaSampling = false;
            bool cudaLogits = false; // Keep full logits on device for rejection sampling.
            float invTemperature = 1.0f;
        };
        struct LogitsSelection : LogitsOptions {
            Data candidates; // CPU [rows, count * 2], (global token ID, score).
            std::vector<int> sampledTokens;
        };
        LogitsOptions GetLogitsOptions(const GenerationConfig &config, bool speculative) const;
        LogitsSelection SelectLogits(const GenerationConfig &config, bool speculative = false) const;
        bool SupportsCudaRejectionSampling(const GenerationConfig &config) const;
        std::vector<int> SampleCudaLogits(Data &logits,
                                        const std::vector<GenerationConfig> &configs,
                                        const LastTokensManager *lastTokens = nullptr);
        struct TargetCapture {
            LogitsSelection *selection = nullptr;
            bool verifying = false;
            bool collectHidden = true;
            // Internal consumers finish before the next target forward. Public
            // callers keep owning outputs unless they explicitly opt in.
            bool borrowOutputs = false;
            bool ringVerify = false; // Candidates are staged after the retained SWA ring.
            bool rawBf16Logits = false; // Gathered target logits stay raw BF16 in strided FP32 slots.
            std::vector<Data *> ownerDirectBf16Logits; // Replicated local logitsBf16 read directly without gather.
            std::map<int, Data> hidden;
            // Internal draft prefill consumes only these suffix lengths. Other
            // capture callers require all world rows.
            std::vector<int> tailRows;
            std::vector<int> tailDevices;
            struct FeatureSlice { int local, world, count, destRank = 0; };
            std::vector<FeatureSlice> featureSlices;
            const std::map<int, Data> *peerFeatures = nullptr;
            std::vector<const std::map<int, Data> *> peerFeaturesByRank;
            std::vector<std::map<int, Data>> ownerHidden;
            std::vector<int> ownerTailOffset;
            std::vector<std::map<int, Data>> rankHidden;
            std::vector<PrefixSnapshots> prefixes;
            struct DraftInput {
                const int64_t *tokens = nullptr;
                void *ready = nullptr;
                int position = 0;
                int anchor = 0;
                uint64_t seed = 0;
                float temperature = 1.f;
                const void *hidden = nullptr;
                void *inputReady = nullptr;
                void *fused = nullptr;
                int rows = 0; // Anchor plus this request's verification prefix.
                bool proposed = false;
            };
            // Root capture: rank-major requests. Rank capture: its own requests.
            // The proposal owner keeps tokens/events alive until verification joins.
            std::vector<DraftInput> draftInputs;
            bool deferOutputWait = false;
            std::vector<void *> outputReady;
            std::vector<void *> ownerLogitsReady; // Published only after the rank-local gathers have been enqueued.
            std::vector<void *> ownerFeaturesReady; // Published when each rank verify graph finishes.
            void *draftFused = nullptr;
            bool compositeDraft = false;
            // Synchronous fallback only; cleared before target submission.
            std::function<void()> prepareDraft;
            // Optional per-request CUDA destinations, consumed before the next forward.
            std::vector<Data *> logitsDestinations;
            // Graph-owned, token-major features. Each live request borrows its first row.
            Data *packedOutput = nullptr;
            bool consumePacked = false;
            struct FeatureRows {
                const uint16_t *data = nullptr;
                int device = -1;
                int *targetPair = nullptr;
                void *targetCommit = nullptr;
                int targetRows = 0, paddingAfter = 0;
                int *sparseTargetTable = nullptr;
                int sparseTargetRows = 0;
                std::shared_ptr<std::function<void(bool)>> bindTargetCommit;
            };
            std::vector<FeatureRows> packedRows;
            std::vector<int> ownerVerifySlots;
            uint64_t verifyLayoutEpoch = 0;
        };
        struct DraftTPState;
        std::shared_ptr<DraftTPState> draftTP;
        struct DraftExecution;
        const DraftExecution *draftExecution = nullptr;
        const DraftExecution &DraftOps() const;
        bool RankDraftFeatures() const;
        bool DraftDeviceVerification() const;
        bool draftSingleDeviceLogged = false;
        struct DraftWorkspace;
        struct DraftMoeScratch;
        void RunDraftMoe(int layer, int rank, const Data &input, Data &output,
                         DraftMoeScratch &scratch, int collectiveRows, bool communicate);
        // Startup graph variants plus a bounded eager LRU; inputs are refreshed at replay.
        std::vector<std::shared_ptr<DraftWorkspace>> draftBatchWorkspaces;
        // Graph variants execute serially and share their large activation buffers.
        std::shared_ptr<DraftWorkspace> draftBatchStorage, draftContextStorage;
        std::shared_ptr<DraftWorkspace> draftProposalStorage;
        std::vector<std::shared_ptr<DraftWorkspace>> draftSamplingRanks;
        // Single-device draft graphs execute serially, including request churn.
        std::map<int, std::shared_ptr<void>> draftLinearGraphWorkspaces;
        struct DraftContext {
            std::atomic<unsigned> retiringReaders{0};
            int committed = 0;
            struct VerifyContinuation {
                const int *deviceRow = nullptr;
                void *ready = nullptr;
                std::weak_ptr<void> lease;
                uint64_t round = 0;
                int anchor = -1, position = -1;
            } verifyContinuation;
            uint64_t continuationSerial = 0;
            int deviceRank = -1; // Stable draft DP owner; retained with reusable KV storage.
            Data prefixHidden; // Logical prefill tail; backing belongs to the request workspace.
            std::vector<std::pair<Data, Data>> kv;
            std::shared_ptr<DraftWorkspace> workspace;
            Data proposalProbs{FLOAT32}; // Actual GPU proposal distributions, retained until verification.
            std::deque<std::pair<int, int>> pending;
            std::mt19937_64 random{std::random_device{}()};
            uint64_t rounds = 0, proposed = 0, accepted = 0;
            std::vector<std::pair<Data, Data>> kvBacking;
            int kvOffset = 0;
            int SlidingCapacity(int reserve, int width) const;
            void BindKVView(int offset, int length, int width);
            void SlideKV(int count, int window, int reserve, int width);
            bool PrepareKVAppend(int maxCount, int window, int reserve, int width,
                                 std::vector<FastllmNaiveTrimItem> *pendingTrims = nullptr);
            double Uniform() { return std::generate_canonical<double, 53>(random); }
        };
        struct TargetWorkspace;
        std::vector<int> ForwardTargetBatch(int batch, const Data &inputIds,
            const std::vector<Data *> &attentionMask, const std::vector<Data *> &positionIds,
            const std::vector<int> &seqLens, std::vector<std::pair<Data *, Data *>> &pastKeyValues,
            const std::vector<GenerationConfig> &configs, const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits, TargetCapture *capture = nullptr);
        static void RunLocalPrefillRouter(Data &input, Data &weight,
            const std::vector<int> &rows, int worldRows, int ranks, Data &scratch, Data &output);
        Data RunTarget(const Data &inputIds, const Data &positions,
                       std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config,
                       TargetCapture *capture, int tpRank = -1, const Data *embedding = nullptr,
                       TargetWorkspace *workspace = nullptr, const TargetBatch *batch = nullptr, bool gatherBf16 = false);
        int CacheReserveCapacity(const GenerationConfig &config) const;
        void AppendCache(Data &cache, Data &input, DataType cacheType, int reserveCapacity = 0, bool usePool = true, bool expandFP8 = false);
        void ReserveCache(Data &cache, int capacity, int width, bool usePool = true, const Data *requestKey = nullptr);
        void ReserveCache(Data &cache, int capacity, int width, bool usePool, const Data *requestKey,
                          bool &invalidated);
        struct PageTableUpdate { Data *cache; size_t first; };
        void PreparePDPrefillTables(const std::vector<std::vector<PDPrefillPagePlan *>> &rows, int spare);
        bool PreparePagedCache(Data &cache, PagedCacheManager &manager, int end);
        bool PreparePagedCache(Data &cache, PagedCacheManager &manager, int end,
                               std::vector<PageTableUpdate> *pendingPageTables, const Data *requestKey = nullptr,
                               bool *requestInvalidated = nullptr, bool *descriptorChanged = nullptr);
        void UploadPagedCacheTables(const std::vector<PageTableUpdate> &pendingPageTables, bool sync = true);
        bool ExtendPrivateVerifyPages(const std::pair<Data, Data> &kv, int rank, int end,
                                      int spare, std::vector<PageTableUpdate> &updates);
        static void TrimCache(Data &cache, int length);
        int SampleTarget(Data &logits, std::vector<std::pair<Data, Data>> &kv,
                         const GenerationConfig &config, const LastTokensManager &lastTokens,
                         std::vector<float> *retLogits, LogitsSelection *selection = nullptr);
        void InitDraft();
        std::set<std::string> PDDraftContextWeightNames() const override;
        bool draftKVOnly = false;
        const char *DraftKVProjectionName() const {
            return draftKVOnly ? "mergekv.weight" : "mergeqkv.weight";
        }
        int DraftContextQueryHeads() const { return draftKVOnly ? 0 : draftHeads; }
        void AppendDraftContext(Data &hidden, int start, DraftContext &context);
        void RestoreDraftPrefix(const PrefixSnapshot &snapshot, int length, DraftContext &context);
        bool StageOwnerRestore(PDResidentRestore &job, std::function<void()> windowCopy,
                               const std::shared_ptr<PrefixSnapshot> &snapshot,
                               const std::shared_ptr<DraftContext> &context, int rank);
        bool AppendDraftContextFused(Data &hidden, int start, DraftContext &context);
        bool NeedsDraftPrefillHidden(const Data &key, int end, int promptLength) const;
        void CommitDraftContext(TargetCapture &capture, int tokens, DraftContext &context,
                                std::vector<std::pair<Data, Data>> &kv, int nextAnchor = -1, bool onOwner = false);
        bool CommitPackedDraftContext(TargetCapture &capture, int tokens, DraftContext &context,
                                      std::vector<std::pair<Data, Data>> &kv, int anchor, bool onOwner);
        void ProjectDraftContext(Data &combined, Data &projected, Data &hidden);
        std::shared_ptr<DraftContext> CreateDraftContext(const std::vector<int> &devices = {});
        bool PrepareDraftTP();
        void PrepareDraftContextTP(DraftContext &context);
        Data &PrepareDraftPrefixStorage(DraftContext &context, int rows);
        std::string DraftPDLayout(bool localReplica = false) const;
        std::string PDGroupLayout(int attentionRanks) const;
        struct PDExportPlan;
        fastkv::Message PackPDState(ResponseContext &context, const std::vector<int> &devices,
                                    PDExportPlan &plan, bool independent);
        void ExportDraftPDState(PDStateWriter &writer, const DraftContext &context, int length, bool planning = false);
        std::shared_ptr<DraftContext> ImportDraftPDState(PDStateReader &reader, int length, int device = -1);
        std::shared_ptr<DraftContext> ReservePDDraft(int length, int device, bool keepTail);
        bool AppendDraftKVOnRank(Data &input, int start, DraftContext &context, int rank, DraftWorkspace *body = nullptr);
        bool AppendDraftContextTP(Data &hidden, int start, DraftContext &context, int nextAnchor = -1, bool projectFeatures = false, bool onOwner = false);
        bool RunDraftGraph(int anchor, DraftContext &context, Data &output);
        bool RunDraftSamplingStep(int previous, int step, const Data &baseLogits,
            DraftContext &context, const GenerationConfig &config, int &token);
        bool RunDraftProposalGraph(int anchor, const Data &baseLogits,
                                   DraftContext &context, std::vector<int> &proposed);
        Data RunDraft(int anchor, DraftContext &context);
        // Request-local prefixes are packed into each vocabulary shard's existing input buffer.
        struct DraftHeadShards {
            const std::vector<int> &limits;
            std::vector<Data> &inputs, &logits;
            bool collectiveDynamicKV = false, ownerBodies = false;
            Data *ownerLogits = nullptr;
            std::vector<const void *> gatheredBuffers;
            // Row offsets in reusable vocabulary shards after admission or compaction.
            std::vector<int> sourceOffsets;
            int sourceRows = 0;
        };
        bool RepairDraftHeadRows(DraftHeadShards &head, const std::vector<std::vector<int>> &requests,
            const std::vector<void *> &done, const std::vector<int> &retained);
        void RunDraftShardedHead(DraftHeadShards &head, const std::vector<std::vector<int>> &requests,
                                 const std::vector<void *> &done, bool waitForOwner);
        bool RunDraftBatch(const std::vector<int> &anchors,
                           const std::vector<DraftContext *> &contexts, Data &normalized, int reserveRows = 0,
                           DraftHeadShards *headShards = nullptr, const FastllmDraftHeadCall *headCall = nullptr);
        bool RunLayerDraftBatch(const std::vector<int> &anchors,
                           const std::vector<DraftContext *> &contexts, Data &normalized, int reserveRows,
                           DraftHeadShards *headShards, const FastllmDraftHeadCall *headCall);
        void ApplyDraftDevice();
        Data &DraftWeight(const std::string &name);
        Data RunDraftHead(Data &hidden);
        void RunDraftHead(Data &hidden, Data &output);
        bool CanShardDraftHead() const;
        bool CanRunSingleOwnerProposal() const;
        bool CanSlideDraftKV() const;
        void UnpackDraftFeatures(TargetCapture &capture, const std::vector<int> &lengths);
        Data RunDraftTarget(const Data &inputIds, const Data &positions,
                            std::vector<std::pair<Data, Data>> &kv,
                            const GenerationConfig &config, TargetCapture &capture,
                            const TargetBatch *batch = nullptr);
        void CommitTargetCache(std::vector<std::pair<Data, Data>> &kv, int past, int count, bool ringVerify = false);
        bool CommitBoundVerifyCaches(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
            const std::vector<int> &past, const std::vector<int> &counts,
            const std::vector<char> *written = nullptr);
        void RememberVerifyCommit(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
            const std::vector<int> &past, const std::vector<int> &counts);
        void CommitTargetCaches(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
            const std::vector<int> &past, const std::vector<int> &counts, bool ringVerify,
            const std::vector<char> *written = nullptr);
        bool CommitPrefillDraftOwners(TargetCapture &capture, const std::vector<int> &lengths,
                                      const std::vector<bool> &collect,
                                      const std::vector<std::shared_ptr<DraftContext>> &owners);
        void SubmitTargetCacheUpdates(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
            const std::vector<int> &past, const std::vector<int> &counts, int device);
        void PublishTargetCacheLengths(const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
            const std::vector<int> &past, const std::vector<int> &counts);
        void JoinDraftHeadLookahead();
        void JoinDraftLookahead(DraftContext *context = nullptr);
        bool TargetWaitsForDraftOnDevice(const TargetCapture *capture, const TargetBatch *batch);
        bool CommitSpeculativeCaches(TargetCapture &capture, const std::vector<int> &lengths,
            const std::vector<int> &counts, const std::vector<DraftContext *> &contexts,
            const std::vector<std::vector<std::pair<Data, Data>> *> &caches, const std::vector<int> &past,
            const std::vector<int> &nextAnchors = {});
        bool TryCommitDraftContexts(TargetCapture &capture, const std::vector<int> &lengths,
            const std::vector<int> &counts, const std::vector<DraftContext *> &contexts, int nextAnchor = -1,
            const int *accepted = nullptr, const std::function<void(int)> &enqueueTarget = {},
            const std::function<void(int)> &enqueueNext = {});
        bool CommitRootDraftRows(TargetCapture &capture, const std::vector<int> &lengths,
            const std::vector<int> &counts, const std::vector<DraftContext *> &contexts, int nextAnchor,
            const int *accepted, const std::function<void(int)> &enqueueTarget,
            const std::function<void(int)> &enqueueNext);
        bool CommitRankDraftRows(TargetCapture &capture, const std::vector<int> &lengths,
            const std::vector<int> &counts, const std::vector<DraftContext *> &contexts, int nextAnchor,
            const int *accepted, const std::function<void(int)> &enqueueTarget,
            const std::function<void(int)> &enqueueNext);
        struct DraftContextFence;
        void DrainPendingDraftContext();
        bool CommitDraftContexts(TargetCapture &capture, const std::vector<int> &lengths,
            const std::vector<int> &counts, const std::vector<DraftContext *> &contexts, int nextAnchor = -1, int ownerRank = -1,
            const std::function<void()> &overlapTarget = {});
        struct DraftRound;
        Data *DraftOwnerLogits(const DraftRound &round, int steps);
        bool TryDraftProposal(DraftRound &round);
        bool TryDraftProposal(const std::vector<DraftRound *> &rounds, const Data &normalized);
        bool TryDraftProposal(const std::vector<std::unique_ptr<DraftRound>> &rounds, const Data &normalized);
        bool TryDraftHeadProposal(DraftRound &round);
        void PrepareDraftRound(DraftRound &round, const Data *preparedLogits = nullptr, const Data *preparedHidden = nullptr);
        bool PrepareDraftBatch(std::vector<std::unique_ptr<DraftRound>> &rounds, Data &logits,
                               int reserveRows = 0, bool *backboneReady = nullptr,
                               const std::function<void()> &prepareVerify = {});
        bool ProjectDraftKVWeights(Data &input, int device, int heads, int width, Data &raw, Data &pointers);
        bool ProjectVerifyDraftRows(const std::vector<DraftRound *> &rounds, const std::vector<int> &group,
                                    int rank, int rows);
        bool PrepareDraftBatchLocal(const std::vector<DraftRound *> &rounds, const Data &baseLogits, int rank);
        bool PrepareDraftBatchGraph(const std::vector<DraftRound *> &rounds, const Data &baseLogits,
                                   int rank, int reserveRows = 0, bool warmGrammar = false);
        bool PrepareFusedDraftProposal(const std::vector<DraftRound *> &rounds, const Data &hidden);
        void JoinDraftVerification(TargetCapture &capture);
        bool BorrowDraftLookahead(const std::vector<int> &anchors, const std::vector<DraftContext *> &contexts, Data &hidden);
        bool RunDraftLowLatencyBatch(const std::vector<int> &anchors, const std::vector<DraftContext *> &contexts,
                                     Data &normalized, int, DraftHeadShards *, const FastllmDraftHeadCall *);
        bool PrepareLowLatencyProposalGraph(const std::vector<DraftRound *> &rounds, const Data &logits, const Data *hidden = nullptr, int rank = -1);
        void PrepareLowLatencyDraftServingMemory(bool history);
        void PrepareLayerDraftServingMemory(bool history);
        void PrepareDraftSamplingMemory(int rows, int steps, int vocab, int latentWidth, int rank = -1);
        bool RepairDraftBodyRows(int rank, const std::vector<int> &requests,
            const std::vector<DraftContext *> &contexts, const std::vector<int> &anchors);
        bool SubmitAcceptedDraftBody(const std::vector<DraftRound *> &group, int rank, const void *descriptors,
            const int *prefix, const int *output, int rows, int vocab);
        bool AcceptDraftOnOwners(std::vector<std::unique_ptr<DraftRound>> &rounds, Data &logits,
            const std::vector<int> *verifyLengths, TargetCapture *capture);
        void PrepareDraftAcceptance(std::vector<std::unique_ptr<DraftRound>> &rounds, Data &logits,
            const std::vector<int> *verifyLengths = nullptr, TargetCapture *capture = nullptr);
        void PrepareDraftAcceptanceLocal(const std::vector<DraftRound *> &rounds, Data &logits, int rank,
            const std::vector<int> *verifyLengths = nullptr, TargetCapture *capture = nullptr,
            std::function<void()> *collect = nullptr, void *featureReady = nullptr, bool rawBf16Logits = false,
            bool directBf16Logits = false);
        int FinishDraftRound(DraftRound &round, Data &logits, TargetCapture &capture,
                             std::vector<std::pair<Data, Data>> &kv);
        bool DeviceContinuationEnabled() const;
        struct SubmittedDraftBatch;
        struct QueuedVerification;
        std::mutex queuedVerificationMutex;
        std::unordered_map<const Data *, std::shared_ptr<void>> retiringVerificationReads;
        std::shared_ptr<QueuedVerification> queuedVerification;
        void QueueContinuedVerification(const std::vector<std::unique_ptr<DraftRound>> &rounds,
                                        TargetCapture &capture);
        bool AdoptContinuedVerification(const std::vector<std::unique_ptr<DraftRound>> &rounds,
                                        const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
                                        TargetCapture &capture);
        void DrainContinuedVerification(const Data *key = nullptr);
        bool RetireVerifiedWindow(ResponseContext &context);
        void FinishVerificationRetirements();
        static std::shared_ptr<void> DetachWindowStorage(ResponseContext &context, std::vector<Data *> &leaves);
        bool HasQueuedVerification(std::set<const Data *> &arrivals);
        void AcceptSubmittedDraftBatch(SubmittedDraftBatch &state);
        std::vector<int> CollectDraftBatch(SubmittedDraftBatch &state);
        std::vector<int> ReceiveDraftBatch(const std::shared_ptr<SubmittedDraftBatch> &ticket);
        std::vector<int> SubmitDraftBatch(int batch, const Data &inputIds,
                const std::vector<Data *> &positions, const std::vector<int> &lengths,
                std::vector<std::pair<Data *, Data *>> &kv,
                const std::vector<GenerationConfig> &configs, const LastTokensManager &lastTokens,
                std::vector<std::vector<float> *> *retLogits,
                std::shared_ptr<SubmittedDraftBatch> &ticket,
                const std::vector<ResponseContext *> *roster = nullptr);
        std::vector<int> ForwardDraftBatch(int batch, const Data &inputIds,
                const std::vector<Data *> &positions, const std::vector<int> &lengths,
                std::vector<std::pair<Data *, Data *>> &kv,
                const std::vector<GenerationConfig> &configs, const LastTokensManager &lastTokens,
                std::vector<std::vector<float> *> *retLogits);
        int ForwardDraft(const Data &inputIds, const Data &positions,
                         std::vector<std::pair<Data, Data>> &kv,
                         const GenerationConfig &config, const LastTokensManager &lastTokens,
                         std::vector<float> *retLogits, bool allowOwnerProposal = true);
        std::string draftParallelLayout;
        // Set only by WarmUp. Serving may replay these graphs or execute eagerly,
        // but never captures a graph in response to a request or shape change.
        bool preparingGraphs = false, draftCapturing = false;
        int draftPrepareCapacity = 0;
        void PrepareTensorParallelVerification();
        static void UploadDraftVerifyInputs(const TargetCapture &capture, void *graph, Data &storage, int stride, int rows);
        static void *DraftVerificationExec(void *graph, const TargetCapture *capture);
        void PrepareDraftVerificationGraphs(void *fused,const std::vector<const void *> &hidden,
                                            const std::vector<void *> &ready);
        bool draftEnabled = false;
        int draftExperts = 0, draftTopK = 0, draftExpertWidth = 0;
        float draftRouteScale = 1.0f;
        int draftLayers = 0, draftBlock = 0, draftTokens = 0;
        bool adaptiveDraft = false;
        NaiveDraftWidth draftWidthPolicy;
        int MaxDraftTokens() const { return adaptiveDraft ? NaiveDraftWidth::wide : draftTokens; }
        uint64_t adaptiveRound = 0;
        void SelectDraftWidth(int batch);
        int draftHeads = 0, draftKvHeads = 0, draftHeadDim = 0, draftWindow = 0;
        float draftEps = 1e-5f, draftTheta = 10000;
        float draftConfidenceThreshold = 0.5f;
        std::vector<int> draftTargetLayers;
        std::map<const std::vector<std::pair<Data, Data>> *, std::shared_ptr<DraftContext>> draftContexts;
        std::shared_ptr<DraftContext> TakeIdleDraftContext(int rank);
        void RecycleDraftContext(std::shared_ptr<DraftContext> context, bool replaceWhenFull = true);
        void SetIdleDraftContexts(std::vector<std::shared_ptr<DraftContext>> contexts);
        void PrepareDraftServingMemory(bool history);

    private:
        friend struct NaiveN05PrefixCacheTestAccess;
        friend struct NaiveN05FP4KVTestAccess;
        friend struct NaiveN05GraphTestAccess;
        // Only request lifecycle callbacks (serialized by dictLocker) own this
        // single idle allocation set. No token contents are reused.
        std::vector<std::pair<Data, Data>> tpIdleCache;
        bool CanReuseTensorParallelCache(const ResponseContext *context) const;
        void RestoreTensorParallelCache(ResponseContext *context);
        void RecycleTensorParallelCache(ResponseContext *context);
        struct SparseKvState;
        struct SparsePDReceive;
        struct GpuPDReceive;
        std::shared_ptr<SparseKvState> sparseKv;
        struct WindowLease {
            std::shared_ptr<WindowSlots> slots;
            std::shared_ptr<SparseKvState> sparse; // Keeps borrowed sparse buffers alive after binding.
            int id = -1;
            ~WindowLease() { if (id >= 0) slots->Return(id); }
        };
        // Unconfigured library users may enable history after warmup. An explicit
        // startup opt-out gives that memory back to the fixed token pool.
        bool reserveWindowHistory = true;
        std::shared_ptr<WindowSlots> activeWindowSlots;
        // Affinity fixes the KV owner before admission. The global scheduler caps
        // total requests when the batch is not divisible by the number of groups.
        int RunningRequestsPerGroup(int batch) const { return 1 + (batch - 1) / attentionDP; }
        std::vector<int> LocalServingGraphBuckets(int maxRequests) const;
        int WindowRequestsPerGroup(int batch) const { return WindowRequestsPerGroup(batch, attentionDP); }
        static int WindowRequestsPerGroup(int batch, int groups) {
            const int mean = 1 + (batch - 1) / groups;
            return std::min(batch, mean + (mean + 3) / 4);
        }
        static std::vector<int> SpeculativeGraphBuckets(int maxRows) {
            std::vector<int> buckets;
            int rows = 0;
            while (rows < maxRows) {
                rows = NaiveSpeculativeGraphBucket(rows + 1, maxRows);
                buckets.push_back(rows);
            }
            return buckets;
        }
        int WindowGroup(const Data &key) const;
        bool ReserveWindow(Data &key, bool request = true) const;
        void InitSparseKv();
        void AttachSparseKv(const std::vector<std::pair<Data *, Data *>> &roots);
        Data SeparateIndexer(int layer, int rank, const Data &key) const;
        bool HasSeparateIndexer() const { return kvCacheDataType == FP4_E2M1 || sparseKv || !tpIndexerCaches.empty(); }
        PagedCacheManager &IndexerStorage(int layer, int rank) const {
            return *tpIndexerSidecars.at(tpPagedCaches[rank][layer * 2].get());
        }
        void StageSparseKv(int rank, int layer, const Data &key, const Data &value, Data &outKey, Data &outValue);
        // FP4 is limited to DSA K/V. SWA and the independent Indexer retain FP8.
        DataType AuxiliaryKVType() const { return kvCacheDataType == FP4_E2M1 ? FP8_E4M3 : kvCacheDataType; }
        DataType LayerKVType(int layer) const { return slidingLayers[layer] ? AuxiliaryKVType() : kvCacheDataType; }
        int PackedIndexerWidth() const { return HasSeparateIndexer() ? 0 : IndexerCacheWidth(AuxiliaryKVType()); }
        bool ResidentMoePlacement() const;
        bool InitTensorParallel();
        void PrepareTensorParallel();
        void InitTensorParallelKVPool();
        std::shared_ptr<CudaWorkspace> RequestKVPool(int device, size_t bytes) const;
        void PrepareSwaPrefillWorkspace(int rank, int length);
        struct TPDecodeState;
        std::shared_ptr<TPDecodeState> tpDecodeState, tpVerifyState, tpBatchState, tpBatchVerifyState;
        std::vector<std::shared_ptr<TPDecodeState>> tpBatchVerifyGraphs;
        std::shared_ptr<TPDecodeState> tpBatchVerifyStorage;
        Data tpSamplingLogits{FLOAT32};
        struct TPServingState;
        struct TargetDecodePipeline;
        // Only the forward owner installs this continuation, for the lifetime of one call.
        std::function<void()> *verifiedResultConsumer = nullptr;
        bool canQueueAnotherVerify = false;
        std::set<const Data *> deferredVerifyKeys;
        struct DraftArrival {
            const std::vector<std::pair<Data, Data>> *cache;
            std::shared_ptr<DraftContext> owner;
            std::shared_ptr<void> lease;
            int anchor, length;
            float temperature;
            std::shared_ptr<MimoToolGrammar> grammar;
            int grammarState = 0;
            int topK = -1;
        };
        // Private handoffs published while the preceding target is in flight. historyMutex protects this list.
        std::vector<std::vector<DraftArrival>> verifiedDraftArrivals;
        std::shared_ptr<TPServingState> tpServingState;
        std::atomic<uint64_t> tpCacheEpoch{0};
        // A fresh identity protects both request lifetime and owned KV layout.
        // Unknown/global changes still invalidate every plan through tpCacheEpoch.
        mutable std::mutex tpRequestMutex;
        std::unordered_map<const Data *, uint64_t> tpRequestIds;
        // Sampling identity follows request lifetime, independently of KV page
        // growth, graph fallback, or batch compaction/layout invalidation.
        std::unordered_map<const Data *, uint64_t> tpSamplingRequestIds;
        struct DPAssignment {
            int group;
            int64_t tokens;
        };
        std::unordered_map<const Data *, DPAssignment> dpAssignments;
        struct DPGroupLoad {
            int requests = 0;
            int64_t tokens = 0;
        };
        std::vector<DPGroupLoad> dpGroupLoads;
        uint64_t tpNextRequestId = 0;
        void InvalidateTensorParallelCache(const Data *requestKey = nullptr);
        bool CanReuseTensorParallelServingCache(const TargetBatch *batch, bool checkCapacity = true) const;
        std::vector<unsigned char> ReusableTensorParallelServingRows(const TargetBatch *batch,
                                                                    bool checkCapacity = true) const;
        void ReorderTensorParallelServingCache(const TargetBatch *batch);
        void PrepareTensorParallelServing();
        bool PrepareTensorParallelServingDecode(const Data &inputIds,
            const LogitsSelection &selection, std::vector<int *> &cacheLengths,
            const TargetBatch *batch, bool collectHidden,
            std::shared_ptr<TPDecodeState> *preview = nullptr);
        bool HasVerificationGraph(int sequences, int rows) const;
        bool PrepareTensorParallelDecode(const Data &inputIds,
                                        std::vector<std::pair<Data, Data>> &kv, bool verifying,
                                        const LogitsSelection &selection, std::vector<int *> &cacheLengths,
                                        const TargetBatch *batch = nullptr,
                                        bool collectHidden = false, bool reuseOnly = false);
        Data ForwardTensorParallelDecode(int rank, const Data &inputIds, const Data &positions,
                                        std::vector<std::pair<Data, Data>> &kv,
                                        const GenerationConfig &config, const Data *embedding, TargetCapture *capture,
                                        float *candidateResult, const TargetBatch *batch = nullptr,
                                        bool keepCudaLogits = false);
        Data ForwardTensorParallel(const Data &inputIds, const Data &positions,
                                   std::vector<std::pair<Data, Data>> &kv,
                                   const GenerationConfig &config, TargetCapture *capture = nullptr,
                                   LogitsSelection *selection = nullptr, const TargetBatch *batch = nullptr);
        struct AttentionParallelState;
        std::shared_ptr<AttentionParallelState> attentionParallel;
        int attentionDP = 1;
        void InitAttentionParallelCache(const std::vector<std::pair<Data *, Data *>> &roots, int group = -1);
        void PrepareAttentionParallelSampling();
        int AttentionTPSize() const { return tpDevices.size() / attentionDP; }
        Data ForwardAttentionParallel(const Data &inputIds, const Data &positions,
            std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config,
            TargetCapture *capture, LogitsSelection *selection, const TargetBatch *batch);
        std::shared_ptr<TPDecodeState> SelectAttentionServingGraph(const TargetBatch &batch,
            std::vector<int> &counts, std::vector<std::vector<int>> *samplingRows = nullptr) const;
        bool ForwardAttentionParallelServing(const Data &inputIds, const Data &positions,
            std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config,
            LogitsSelection *selection, const TargetBatch *batch, Data &output, TargetCapture *capture = nullptr);
        bool PrepareAttentionParallelServingDecode(const TargetBatch *batch);
        bool ReadServingCacheBindings(const Data &key, const Data &value, int rank, int layer, int past, int count,
                                      int paddedWidth, bool verifying, bool preparing, bool privateWrite, void **bindings);
        std::vector<int> tpDevices;
        std::map<int, std::shared_ptr<CudaWorkspace>> tpKVPool;
        int tpSwaCacheCapacity = 0;
        // Separate equal-sized request allocations so prefix restore and cold
        // prefill cannot fragment each other's page tables and SWA windows.
        std::map<std::pair<int, size_t>, std::shared_ptr<CudaWorkspace>> tpRequestKVPool;
        // One chronological prefill workspace per GPU, reused across layers
        // and requests. Request-owned SWA storage only holds the sliding window.
        std::vector<std::pair<Data, Data>> tpSwaPrefillWorkspaces;
        std::vector<std::vector<std::unique_ptr<PagedCacheManager>>> tpPagedCaches;
        std::vector<std::vector<std::unique_ptr<PagedCacheManager>>> tpIndexerCaches;
        std::map<PagedCacheManager *, PagedCacheManager *> tpIndexerSidecars;
        // Stable registrations borrow fixed pool storage; request leases own
        // the individual pages until transfer completion or cancellation.
        struct GpuPDPools;
        std::shared_ptr<GpuPDPools> pdReceivePools;
        bool tpPrepared = false;
        bool tpMoePreparationFailed = false; // Retired sources cannot be retried after a failed pack.
        // Fixed at TP preparation so toggling CUDA Graph cannot change live KV
        // layout. Prefill/eager fallback temporarily uses chronological rows.
        bool tpSwaRingCache = false;
        bool tpEp8Mega = false;
        NaiveMoeBackend tpMoeBackend = NaiveMoeBackend::LegacyTP;
        bool tpPackedMoeSources = false; // Hopper borrows its original layout.
        std::shared_ptr<FastllmCudaMimoEp8Mega> tpEp8MegaState;
        std::shared_ptr<FastllmTpExperts> tpExperts;
        std::vector<const Data *> tpPreparedRouterWeights;
        std::vector<std::shared_ptr<TargetWorkspace>> tpVerifyWorkspaces;
        std::vector<std::shared_ptr<TargetWorkspace>> tpBatchWorkspaces;
        std::vector<std::shared_ptr<TargetWorkspace>> tpPrefillWorkspaces;
        std::vector<Data> tpPrefillScores;
        PDPrefillLimits pdPrefillLimits{};
        std::vector<std::shared_ptr<CudaWorkspace>> pdPrefillArenas;
        void WarmPDPrefillMemory();
        void PrepareTensorParallelMemory();
        void WarmUnevenEpPrefillGather(int maxRows);
        std::vector<Data> tpDraftHeadInputs, tpDraftHeadLogits;
        Data tpDraftHeadOutput;
        struct DraftHeadState;
        std::shared_ptr<DraftHeadState> tpDraftHeadState;
        PersistentWorkerGroup tpWorkers;
        std::vector<std::vector<std::vector<Data *>>> tpMoeWeights, tpMoeBiases;
        std::vector<std::pair<int, int>> tpVocabRanges;
        std::vector<Data> tpReplicatedLmHead;
        struct ActivePrefixes {
            // One immutable SWA/draft checkpoint for a bounded queued hit.
            // This never owns full KV pages or request-private GPU storage.
            std::shared_ptr<PrefixSnapshot> queued;
            PrefixSnapshots prefill;
            std::shared_ptr<PrefixSnapshot> decode;
        };
        std::shared_ptr<PrefixPool> prefixPool;
        struct IdleDraft {
            uint64_t order;
            std::shared_ptr<DraftContext> context;
        };
        // This lock covers pool membership only. Never enter verification or CUDA while holding it.
        std::mutex draftPoolMutex;
        std::multimap<int, IdleDraft> idleDraftContexts;
        uint64_t draftPoolOrder = 0;

        mutable std::mutex historyMutex;
        PrefixSnapshots prefixHistory; // Oldest first, bounded by GPU pool slots.
        std::map<const Data *, ActivePrefixes> activePrefixes;

        struct AttentionConfig {
            int heads, kvHeads, headDim, valueDim;
            float theta;
        };
        AttentionConfig full, sliding;
        std::vector<int> slidingLayers, moeLayers;
        int window = 128, indexHeads = 16, indexDim = 128, indexTopK = 2048;
        float partialRotary = 0.334f, valueScale = 0.707f;
        bool indexFp8 = true;
        bool fp8IndexerCache = false;
        NaiveIndexerCompute indexerCompute = NaiveIndexerCompute::Auto;
        bool indexerLayerSharding = false;
        bool indexerContextSharding = false;
        bool tpIndexerPeerAccess = false;
        int IndexerOwnerRank(int layer) const {
            return std::count(slidingLayers.begin(), slidingLayers.begin() + layer, 0) % tpDevices.size();
        }
        bool HasLocalIndexer(int layer, int rank) const {
            return !slidingLayers[layer] &&
                (!indexerLayerSharding || rank < 0 || rank == IndexerOwnerRank(layer));
        }
        int IndexerCacheWidth(DataType type) const {
            return fp8IndexerCache ? 144 / (type == FP8_E4M3 ? 1 : 2) : indexDim;
        }
        int LocalIndexerCacheWidth(int layer, int rank) const {
            return !HasSeparateIndexer() && HasLocalIndexer(layer, rank) ? IndexerCacheWidth(AuxiliaryKVType()) : 0;
        }
        std::vector<std::vector<Data *>> moeWeights, moeBiases;
    };
}
#endif
