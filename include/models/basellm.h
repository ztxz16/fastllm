
#ifndef FASTLLM_BASELLM_H
#define FASTLLM_BASELLM_H

#include "fastllm.h"
#include "utils/paged_cache_batch.h"
#include "kvmem.h"
#include "contextconfig.h"
#include "baseblock.h"
#include "template.h"
#include "utils/multimodal_prefix_cache.h"
#include "utils/native_generation_metrics.h"
#include "utils/request_resource_ledger.h"
#include "utils/prefill_batch.h"

#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <utility>

#ifdef PY_API
#include "Python.h"
#include <pybind11/pytypes.h>
using RuntimeResult = std::function<void(int index, pybind11::bytes content)>;
using RuntimeResultBatch = std::function<void(int index, std::vector <pybind11::bytes> &contents)>;
#else
using RuntimeResult = std::function<void(int index, const char* content)>;
using RuntimeResultBatch = std::function<void(int index, std::vector <std::string> &contents)>;
#endif

namespace fastkv { struct Message; struct CacheSnapshot; class BufferPool; }

namespace fastllm {
    class CudaMemoryReservation;
    struct PDRuntime;
    struct PDPrefillLimits {
        int chunk, batchRequests, batchTokens, rankRequests, rankTokens;
        int workspaceLimitMiB = 0;
    };
    struct PDPending;
    class PDReceiveState;
    using ChatMessages = std::vector <std::pair <std::string, std::string> >;

    enum ResponseContextError {
        ResponseContextErrorNone = 0,
        ResponseContextErrorPromptTooLong,
        ResponseContextErrorCapacityUnavailable,
        ResponseContextErrorForwardFailed,
        ResponseContextErrorRuntime
    };

    class basellm;
    class MimoToolVocabulary;
    struct ResponseContext;

    struct PDPrefillPagePlan {
        ResponseContext *context = nullptr;
        int end = 0;
        struct Table { Data *cache; long long prefixGeneration; };
        std::vector<Table> tables;
        bool Valid(int past) const;
        void Trim(int end);
    };
    using PDPrefillPageBuilder = std::function<void(const std::vector<std::vector<PDPrefillPagePlan *>> &, int)>;

    // Owned by one attention group for a single PD admission pass.
    // Anchors are hints only. QueryPrefix validates their generation under the pool lock.
    struct PDResidentPrefixHints {
        std::vector<int> tokens;
        std::map<PagedCacheManager *, PagedPrefixMatch> matches;
    };

    // GPU work for one admitted resident hit. The PD scheduler drains these
    // jobs by owner before any request can enter its first forward.
    struct PDResidentRestore {
        std::function<void(const std::function<void(int)> &)> runRanks;
        std::function<void()> work;
    };

    struct PrefillPrefixPreview {
        // Query identity is checked once per request/pass, not once per layer.
        std::vector<int> tokens;
        std::map<int, std::vector<uint64_t>> pageHashes;
        std::vector<uint64_t> tokenHashes;
        std::map<PagedCacheManager *, PagedPrefixMatch> matches;
        PagedPrefixPath budgetPath;
        std::shared_ptr<void> modelState; // metadata only; never owns KV or checkpoints
        PDResidentRestore *restore = nullptr; // borrowed only during RestorePDResidentPrefix
        void Reset(const std::vector<int> &input) {
            if (tokens != input) {
                tokens = input;
                pageHashes.clear();
                tokenHashes.clear();
                matches.clear();
                budgetPath = {};
                modelState.reset();
            }
        }
        // One fingerprint per 128 tokens keeps the first scan linear in the
        // prompt, even when history contains many different checkpoint lengths.
        uint64_t TokenHash(size_t length) {
            AssertInFastLLM(length <= tokens.size(), "Prefix fingerprint exceeds query.");
            constexpr size_t stride = 128;
            static const uint64_t factor = [] {
                uint64_t value = 1;
                for (size_t i = 0; i < stride; ++i) value *= PagedCacheManager::TokenHashMultiplier;
                return value;
            }();
            if (tokenHashes.empty()) tokenHashes.push_back(0);
            while (tokenHashes.size() <= length / stride) {
                const size_t offset = (tokenHashes.size() - 1) * stride;
                tokenHashes.push_back(tokenHashes.back() * factor +
                    PagedCacheManager::HashTokenPage(tokens.data() + offset, stride));
            }
            uint64_t hash = tokenHashes[length / stride];
            for (size_t i = length / stride * stride; i < length; ++i)
                hash = hash * PagedCacheManager::TokenHashMultiplier + (uint64_t)tokens[i];
            return hash;
        }
        const std::vector<uint64_t> &Hashes(int pageLen) {
            auto it = pageHashes.find(pageLen);
            if (it == pageHashes.end()) {
                std::vector<uint64_t> hashes;
                for (size_t i = 0; i + pageLen <= tokens.size(); i += pageLen)
                    hashes.push_back(PagedCacheManager::HashTokenPage(tokens.data() + i, pageLen));
                it = pageHashes.emplace(pageLen, std::move(hashes)).first;
            }
            return it->second;
        }
    };

    // One prefix decision record for the three physical tiers. Readiness is
    // filled from a live tier query, not inferred from an old disk load or a
    // page that may already have been evicted. Only the scheduler updates it.
    struct PrefixCacheRecord {
        enum Component : unsigned { FullAttentionKV = 1, LinearState = 2, SpeculativeState = 4 };
        enum LoadState : unsigned { Unknown = 0, Loading = 1, Ready = 2,
                                    Resident = 3, Failed = 4 };
        enum RuntimeTier : unsigned { TierNone = 0, TierL1 = 1, TierL2 = 2,
                                      TierMigrating = 3 };
        enum RuntimeState : unsigned { RuntimeUnknown = 0, RuntimeResident = 1,
                                       RuntimeReclaimPending = 2,
                                       RuntimePromotePending = 3,
                                       RuntimeEvictPending = 4 };
        enum DurableState : unsigned { DurableNone = 0, DurableWritePending = 1,
                                       DurableReady = 2, DurableFailed = 3 };
        std::string key, identity, provenance;
        int length = 0;
        unsigned requiredComponents = FullAttentionKV;
        unsigned gpuComponents = 0, hostComponents = 0, ssdComponents = 0;
        RuntimeTier runtimeTier = TierNone;
        RuntimeState runtimeState = RuntimeUnknown;
        DurableState durableState = DurableNone;
        uint64_t runtimeLease = 0;
        LoadState loadingState = Unknown;
        bool gpuReady() const { return (gpuComponents & requiredComponents) == requiredComponents; }
        bool hostReady() const { return (hostComponents & requiredComponents) == requiredComponents; }
        bool ssdReady() const { return (ssdComponents & requiredComponents) == requiredComponents; }
    };

    struct PrefixCacheRestoreStatus : PrefixCacheRecord {
        enum Phase { Unqueried, Reading, Ready, Adopted, Miss, Failed, TimedOut };
        enum Tier { None, GPU, Host, SSD };
        Phase phase = Unqueried;
        Tier tier = None;
        uint64_t requestId = 0, loadedBytes = 0;
        int candidateTokens = 0, cachedTokens = 0;
        double lookupMs = 0, readMs = 0, restoreMs = 0, totalMs = 0;
        std::string reason;
    };

    // Request-visible cache accounting. A segment is one source interval;
    // promotion never creates a second effective hit for the same tokens.
    struct PrefixCacheObservationSegment {
        std::string sourceTier = "unknown";
        std::string promotedTo = "NONE";
        int sourceTokens = 0;
        int effectiveReusedTokens = 0;
        double lookupMs = -1.0;
        double restoreMs = -1.0;
        double readMiBS = -1.0;
        double restoreTokensS = -1.0;
    };

    struct ResponseObservation {
        uint64_t nativeHandle = 0;
        int cachedInputTokens = 0;
        int missedInputTokens = 0;
        int outputTokens = 0;
        std::vector<PrefixCacheObservationSegment> cacheSegments;
    };

    // A-3: per-request page-owner lease. ResponseContext itself is a raw
    // new/delete object and cannot own a shared lifetime, so this separate
    // shared object is the stable owner that keeps source pages alive until a
    // background spill copy reaches a terminal state. Its generation is a
    // request-lease generation, never a page or copy generation.
    struct PagedPageOwnerLease {
        uint64_t requestId = 0;
        uint64_t generation = 0;
        std::atomic<bool> cancelled{false};
    };

    struct RequestMetadata {
        // Routing hint only; never substitutes for exact prefix validation.
        std::string sessionKey;
    };

    struct ResponseContext {
        // Integer handle is the native request correlation id used by the
        // scheduler logs.  Python adds its public request id to the same
        // lifecycle, so concurrent requests remain distinguishable.
        uint64_t requestId = 0;
        // A-3 owner identity: created once per request, shared with every page
        // this request records, and held by save jobs until they terminate.
        std::shared_ptr<PagedPageOwnerLease> pagedPageOwnerLease;
        RequestMetadata requestMetadata;
        int pdPrefillGroup = -1; // Set only for a session admitted on a P replica.
        // Admission covers retained KV, not just pending transport/forward.
        // Declare before pdPending and pastKeyValues so their resources are
        // destroyed before returning slot/token credits to another request.
        std::shared_ptr<void> pdAdmission;
        std::shared_ptr<PDPending> pdPending;
        // A committed handoff retains its PD marker and leases for the request
        // lifetime, but no longer blocks decoding. Read under the context lock.
        bool HasPendingPD() const;
        int PDTransferLength() const;
        // An admitted transfer can progress independently of the model thread.
        // A ready result must return to the scheduler for atomic state import.
        bool IsPDTransferPending() const;
        bool NeedsPDSubmission() const;
        uint64_t generation = 0; // Distinguish a reused handle while a consumer waits.
        std::unique_ptr<PrefillPrefixPreview> prefillPreview;
        PrefillBatchPolicy::Clock::time_point queuedAt = PrefillBatchPolicy::Clock::now();
        // Consumed tokens in currentTokens while yielding between prefill chunks.
        int prefillOffset = 0;
        PrefillBatchPolicy::Clock::time_point prefillQueuedAt = queuedAt;
        bool isEnding = false; // 代表这个请求已经处理完成了，不需要再forward了，但生成的token可能还没有被fetch
        std::shared_ptr<std::atomic<bool>> persistentWriteFailed;
        std::atomic<int> persistentCheckpointState{0};
        bool finishAfterPersistentCheckpoint = false;
        // Lifetime hold is independent from the request's real terminal intent.
        bool persistentCheckpointLifetimeHold = false;
        bool persistentCheckpointTerminalIntent = false; // HOST: 1=Deferred,2=Queued,3=Failed,4=Cancelled
        std::shared_ptr<void> persistentCheckpointOwner; // HOST mutex protects immutable snapshot+Pages
        uint64_t persistentCheckpointGeneration = 0;
        int persistentCheckpointLength = 0;
        bool schedulerSlotReleased = false;
        // Rebuild model state from allTokens after KV pressure. Client output and sampler state stay live.
        bool replayingKV = false;
        bool NeedsPrefill() const { return curTokens == 0 || replayingKV; }
        std::atomic<bool> isAbort{false}; // 代表这个请求被中断了，也就是说不会再有人来fetch它了，那么推理完之后就可以删除这个请求了
        
        std::vector <int> allTokens;
        std::vector <std::pair <Data, Data> > pastKeyValues;
        std::vector <int> currentTokens;
        std::map <std::string, std::vector <Data*> > multimodalInput;
        std::vector<MultimodalPrefixSpan> multimodalPrefixSpans;
        // BP3: generated visual features remain request-owned across one-chunk rounds.
        uint64_t multimodalPrefillGeneration = 0;
        bool multimodalPrefillEmbeddingsOwned = false;
        std::vector<std::string> prefixCachePageKeys;
        // ---- SSD 持久前缀缓存所需字段（移植自源仓库 basellm.h:47-52）----
        std::vector<int> prefixCachePositionIds;
        std::vector<std::string> prefixCacheBasePageKeys;
        std::string prefixCacheProvenance;
        bool HasMultimodalPrefixIdentity() const {
            return !multimodalInput.empty() || !multimodalPrefixSpans.empty();
        }
        bool CanUsePagedPrefixCache() const {
            return !HasMultimodalPrefixIdentity() || !prefixCachePageKeys.empty();
        }
        const std::vector<std::string> *PrefixCachePageKeys() const {
            return HasMultimodalPrefixIdentity() ? &prefixCachePageKeys : nullptr;
        }
        std::queue <int> resultTokenQueue;
        std::queue <std::vector <float>*> resultLogits;
        GenerationConfig generationConfig;
        LastTokensUnit tokens;
        ResponseContextError error = ResponseContextErrorNone;
        std::string toolCallConstraintGeneratedText;

        int preTokens = 0;
        // FASTLLM_QWEN35_BATCH_PREFILL：尚未预填的 prompt token 数。
        // 仅在该开关打开时由 Qwen3.5 调度器使用；默认 0 时不参与任何判断。
        int prefillRemain = 0;
        // Scheduler-owned: true until the legacy media suffix commits its last chunk.
        bool legacyMultimodalPrefill = false;
        int curTokens = 0;
        int inputTokens = 0;
        std::map <std::string, int> intParams;

        int cacheLen = 0;
        PrefixCacheRestoreStatus prefixRestore;

        // One-second progress reporter state.  These counters are diagnostic
        // only and never participate in scheduling or cache identity.
        std::chrono::steady_clock::time_point progressLastReport;
        int progressPrefillTokens = 0;
        int progressDecodeTokens = 0;
        NativeGenerationMetrics nativeGeneration;
        // BP2 scheduler clocks are observation-only and are sampled under the
        // scheduler dictionary lock; they never participate in admission/cache identity.
        uint64_t observabilityArrivalNs = 0;
        uint64_t observabilityEnqueueNs = 0;
        uint64_t observabilityReadyNs = 0;
        uint64_t observabilitySafeBoundaryNs = 0;
        uint64_t observabilityAdmitNs = 0;
        // Shared so RemoveHandle can sample after this object is destroyed.
        std::shared_ptr<RequestResourceLedger> resourceLedger;
        uint64_t nativeRequestGeneration = 0;
        bool resourceObservationError = false;
        int progressL1Tokens = 0;
        int progressL2Tokens = 0;
        int progressL3Tokens = 0;
        double progressPrefixLookupMs = 0.0;
        double progressPrefixRestoreMs = 0.0;
        double progressSsdReadMiBS = 0.0;
        double progressSsdRestoreTokensS = 0.0;
        double progressVisionSsdMiBS = 0.0;
        std::vector<PrefixCacheObservationSegment> cacheSegments;
        int originalCachedInputTokens = -1; // Preserve client accounting across KV replay.
        int pdCachedInputTokens = -1; // Usage reported by P, independent of D's local prefix.

        // Native image preprocessing supplies SHA-256 over pixels, grid and processor.
        // Only models that can resume multimodal positions opt into paged publication.
        using PrefixImage = std::pair<int, std::array<int, 8>>;
        std::vector<PrefixImage> prefixImages;
        void SetImagePrefixKeys(int imageTokenId);
        uint64_t HashPrefixPage(const std::vector<int> &tokens, size_t offset, int pageLen) const;

        ~ResponseContext();

        void Init(int blocks, DataType dataType, DataType kvCacheDataType);
        void TryRecord(basellm *model);
        void TryRecordPagedCache(basellm *model);
        void PublishPagedCacheTables(basellm *model);
    };

    void RecordRequestNativeCommit(ResponseContext *context, bool prompt);
    void RecordRequestNativeStep(ResponseContext *context, bool prompt, bool partial,
                                 int tokens, uint64_t beginNs, uint64_t endNs,
                                 uint64_t visionNs = 0);
    void RecordRequestPrefillProgress(ResponseContext *context, int tokens);
    void RecordRequestDecodeProgress(ResponseContext *context, int tokens);
    void ReportRequestProgress(ResponseContext *context, const char *phase,
                               bool force = false);

    struct ResponseContextDict {
        std::mutex locker;
        std::map <int, ResponseContext*> dicts;
        int nextHandle = 0;
        uint64_t nextGeneration = 0;

        // Read under the model's dictLocker. The size detects removals and
        // the generation detects insertions, even when the size is unchanged.
        std::pair<uint64_t, size_t> MembershipStamp() const {
            return {nextGeneration, dicts.size()};
        }

        int CreateHandle();

        ResponseContext* GetHandle(int handleId);

        void RemoveHandle(int handleId);
    };

    struct PastKVCacheMemory {
        std::vector <int> inputToken;
        int tokens;
        int recordTimes = 0;
        long long flushTime;
        std::vector<std::pair<Data, Data> > kv;

        PastKVCacheMemory () {}

        PastKVCacheMemory (const std::vector <int> &prompt, int tokens, long long flushTime, std::vector<std::pair<Data, Data> > *kv);
    };

    struct PastKVCacheManager {
        std::mutex locker;
        int maxRecordNum = 5;
        long long flushTime = 0;
        std::map <std::vector <int>, PastKVCacheMemory*> memorys;

        // 设置最多保存的记录条数
        void SetMaxRecordNum(int maxRecordNum);

        // 插入一条记录，若已存在则增加引用计数
        void Record(const std::vector <int> &inputToken, int tokens, std::vector<std::pair<Data, Data> > *kv);

        // 尝试删除一条记录，若引用计数非0不会真的删除
        void Remove(const std::vector <int> &inputToken);

        // 获取最长匹配的Memory，并加锁
        std::pair <PastKVCacheMemory*, int> Get(const std::vector <int> &inputToken);

        // 解锁
        void Unlock();
    };

    enum RoPEType { // 位置编码外推类型
        BASE = 0,
        LINEAR_SCALE = 1,
        STATIC_NTK = 2,
        DYMAMIC_NTK = 3,
        YARN = 4
    };

    struct WeightMergeRuleSingle {
        std::vector <std::string> inputs;
        std::string output;
        std::string type;

        WeightMergeRuleSingle (const std::vector <std::string> &inputs, std::string output, std::string type) :
            inputs(inputs), output(output), type(type) {}
    };

    struct WeightMergeRule {
        // 权重合并的规则
        std::vector <WeightMergeRuleSingle> rules; 
        // 当rules涉及到的所有权重都被读取后，依此遍历rules中的每条规则，如果都满足合并条件，那么执行合并

        std::set <std::string> allInputs; // 所有涉及到的合并前的name

        WeightMergeRule (const std::vector <WeightMergeRuleSingle> &rules) : rules (rules) {
            for (auto &rule : rules) {
                for (auto &input : rule.inputs) {
                    allInputs.insert(input);
                }
            }
        }
    };

    // ForwardDataManager: 管理前向推理中的持久化Data对象，避免每次forward都重新创建
    class ForwardDataManager {
    public:
        // 通过名称获取持久化的Data引用，若不存在则自动创建
        Data& GetData(const std::string &name) {
            return dataMap[name];
        }

        // 通过名称获取持久化的Data vector，若不存在则自动创建
        std::vector<Data>& GetDataVector(const std::string &name) {
            return dataVectorMap[name];
        }

        // 通过名称获取持久化的Data* vector，若不存在则自动创建
        std::vector<Data*>& GetDataPtrVector(const std::string &name) {
            return dataPtrVectorMap[name];
        }

        // 清空所有持久化数据
        void Clear() {
            dataMap.clear();
            dataVectorMap.clear();
            dataPtrVectorMap.clear();
        }

    private:
        std::map<std::string, Data> dataMap;
        std::map<std::string, std::vector<Data>> dataVectorMap;
        std::map<std::string, std::vector<Data*>> dataPtrVectorMap;
    };

    // Asynchronous L1 publication: the forward thread snapshots the checkpoint
    // (token range + page indices + media keys) and a dedicated worker performs
    // the trie walk and page-ledger observation, so the next GPU chunk starts
    // immediately. Jobs are flushed before a request's pages are released.
    struct PagedPublishJobItem {
        PagedCacheManager *manager = nullptr;
        std::vector<int> pages;
        size_t tokenLen = 0;
    };
    struct PagedPublishJob {
        RequestResourceHold requestPending;
        std::vector<int> tokens;
        std::shared_ptr<std::vector<std::string> > extraKeys;
        std::vector<PagedPublishJobItem> items;
    };

    class basellm {
    public:
        basellm() {};

        virtual ~basellm();

    protected:
        // Stop the scheduler and release every request context.  The operation
        // is idempotent so a derived destructor can drop model-specific cache
        // managers only after no request Data object still references them.
        void ShutdownRuntime();

        struct ToolCallConstraintCache;
        std::shared_ptr<ToolCallConstraintCache> toolCallConstraintCache;
        std::mutex toolCallConstraintCacheMutex;

    public:

        virtual void LoadFromFile(const std::string &fileName); // 从文件读取 

        virtual void InitParams(); // 初始化参数信息
        virtual ModelContextSpec GetContextSpec() const { return {}; }
        void ConfigureContext(const ContextOptions &options);
        void InitContextParams(RoPEType &type, float &theta, float &factor, int &rotaryDim);
        void ValidateContextCapacity();
        const RopeConfig *YarnConfig() const {
            return contextPlan.configured && contextPlan.rope.IsYarn() ? &contextPlan.rope : nullptr;
        }
        int RopeReferenceLength() const {
            return contextPlan.configured && contextPlan.declaredLength > 0 ? contextPlan.declaredLength : max_positions;
        }
        ContextPlan contextPlan;

        // 根据原始的tensorNames获得映射表
        virtual std::map <std::string, std::vector <std::pair <std::string, DataType> > >
                GetTensorMap(const std::vector <std::string> &tensorNames);

        // Standalone dense safetensors may be deferred for optional model components.
        virtual bool DeferDenseWeight(const std::string &name) const { return false; }
        struct DeferredDenseWeight {
            DiskWeightPart file;
            DataType loadType;
        };
        std::map<std::string, DeferredDenseWeight> deferredDenseWeights;
        std::mutex deferredDenseWeightsMutex;
        void MaterializeDeferredWeights();
        // 所有权重占位创建完成、实际读入前，允许模型提前规划加载策略。
        virtual void OnWeightsCreated(const std::set<std::string> &allWeightNames) {}

        // 返回值越小越先读，供模型把需要二次合成的权重提前读入。
        virtual int GetWeightLoadPriority(const std::string &tensorName,
                                          const std::vector <std::pair <std::string, DataType> > &mappedWeights) const {
            return 0;
        }

        // 返回 true 时，loader 会在普通并行加载前先读取该 tensor，便于流式合成后立即释放源权重。
        virtual bool ShouldLoadWeightSeriallyBeforeOthers(
                const std::string &tensorName,
                const std::vector <std::pair <std::string, DataType> > &mappedWeights) const {
            return false;
        }

        // 一组提前读取的权重即将开始读取，模型可预分配目标权重空间。
        virtual void OnWeightLoadGroupStarted(const std::set<std::string> &weightNames) {}

        // 某个权重完成加载后，允许模型做额外处理（如拆分 fused MoE 权重）
        virtual void OnWeightLoaded(const std::string &weightName, const std::set<std::string> &finishedWeightNames) {}

        // 权重加载回调是否已经消费该源权重；若已消费，loader 会跳过后续 merge / cuda 移动。
        virtual bool IsWeightConsumedAfterLoad(const std::string &weightName) const { return false; }

        // 一组提前读取的权重读取结束，模型可统一删除已消费的源权重占位。
        virtual void OnWeightLoadGroupFinished() {}

        // Optional bounded source-tensor path. A model may ask the loader to
        // read a paired tensor in small byte ranges instead of calling the
        // whole-tensor CreateBuffer path. The default keeps every existing
        // model unchanged.
        virtual bool WantsChunkedWeight(const std::string &) const { return false; }
        virtual std::string ChunkedWeightPair(const std::string &) const { return {}; }
        virtual uint64_t ChunkedWeightBytes(const std::string &, uint64_t totalBytes) const {
            return totalBytes;
        }
        virtual bool ConsumeWeightChunk(const std::string &,
                const std::vector<uint64_t> &, const std::string &, uint64_t,
                const uint8_t *, size_t) { return false; }
        virtual void FinishChunkedWeight(const std::string &) {}

        // 所有权重完成加载后，允许模型做收尾合成。
        virtual void OnModelWeightsLoaded() {}

        // 模型可延迟部分 special weight 的 CUDA 加载，例如先在 CPU 上合成 fused 权重。
        virtual bool ShouldDelaySpecialWeightCudaMove(const std::string &weightName) const { return false; }

        // Models that need the original host representation for finalization
        // may defer eager NUMA packing performed by the weight loader. The
        // ordinary AutoWarmup/lazy NUMA paths remain available afterwards.
        virtual bool ShouldDelaySpecialWeightNumaRegistration(
                const std::string &weightName) const {
            (void)weightName;
            return false;
        }

        // special weight 默认跟随 MoE 设备映射；同时包含非 MoE TP 权重的模型可覆盖此选择。
        virtual std::string SelectSpecialWeightDevice(const std::string &weightName,
                                                      int layerId) const;

        // 推理
        virtual int Forward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <float> *logits = nullptr);

        // Called before the scheduler slices a single text prompt. Returning
        // false must leave request state untouched; true means all chunks have
        // completed and outputToken contains the first generated token.
        virtual bool TryForwardChunkedPrefill(
                const Data &inputIds, const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data>> &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<float> *logits, int &outputToken) {
            return false;
        }

        virtual std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector <int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector <int> ForwardV2(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector <int> ForwardGPU(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);
        
        virtual std::vector <int> ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const std::map <std::string, std::vector <Data*> > &multimodalInput,
                const GenerationConfig &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector<int> ForwardMultimodalContext(
                ResponseContext *context, const Data &inputIds,
                const Data &attentionMask, const Data &positionIds,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *logits);

        // 是否需要生成AttentionMask
        virtual bool NeedAttentionMask(int qlen, int klen);

        // 根据输入的tokens生成LLM推理的输入 
        virtual void FillLLMInputs(std::vector <std::vector <float> > &inputTokens,
                                   const std::map <std::string, int> &params,
                                   Data &inputIds, Data &attentionMask, Data &positionIds);

        // 根据输入的tokens生成LLM推理的输入 
        virtual void FillLLMInputsBatch(std::vector <std::vector <float> > &inputTokens,
                                        const std::vector <std::map <std::string, int> > &params,
                                        Data &inputIds, Data &attentionMask, Data &positionIds);

        virtual std::string Response(const std::string &input,
                                     RuntimeResult retCb,
                                     const GenerationConfig &generationConfig = GenerationConfig());

        virtual void ResponseBatch(const std::vector<std::string> &inputs,
                                   std::vector<std::string> &outputs,
                                   RuntimeResultBatch retCb = nullptr,
                                   const GenerationConfig &generationConfig = GenerationConfig()); // 批量根据给出的内容回复 

        virtual int LaunchResponseTokens(const std::vector <int> &inputTokens,
                                         const GenerationConfig &generationConfig = GenerationConfig(),
                                         const std::map <std::string, std::vector <Data*> > &multimodalInput = {},
                                         const RequestMetadata &metadata = {}); // 启动一个response任务，返回分配的handleId
        
        // A speculative forward may have already verified more than one token.
        // Publish these through the normal per-token stop/grammar/history path
        // before the next scheduling turn. Ordinary models have no pending block.
        virtual bool PopPendingResponseToken(ResponseContext *context, int previousToken,
                                              int &token) { return false; }

        // Take verified suffixes up to each request's first stop or length limit.
        // The caller still commits each token in order, including the terminal token.
        virtual bool TakeVerifiedSuffixes(const std::vector<ResponseContext *> &contexts,
            const std::vector<int> &first, int totalLimit, std::vector<std::vector<int>> &suffixes) {
            return false;
        }

        virtual int VerifiedDecodeWidth() const { return 0; }
        bool pollPDBeforeVerifiedDecode = false;
        virtual bool RunVerifiedDecode(const std::vector<ResponseContext *> &, std::unique_lock<std::mutex> &,
            int, long long, long long *, std::chrono::system_clock::time_point *) { return false; }

        // Submit may overlap the next GPU step with collection of the prior
        // token. A false submission must leave model/cache state untouched.
        struct DecodePipeline {
            virtual ~DecodePipeline() = default;
            virtual bool Submit(int outputSlot, int inputSlot = -1) = 0;
            virtual std::vector<int> Collect(int slot) = 0;
            virtual void Drain() = 0;
            // True once the last submitted model work that can read these
            // rows' KV has finished. Other rows may still be sampling.
            virtual bool WaitForRetiringRows(const std::vector<int> &) { return false; }
            virtual bool CanPreparePDReceive() const { return false; }
        };
        virtual bool SupportsDecodePipeline() const { return false; }
        // Adapters opting in must drain before cache snapshots or publication.
        virtual bool SupportsDecodePipelineHistory() const { return false; }
        virtual std::unique_ptr<DecodePipeline> CreateDecodePipeline(
            const std::vector<ResponseContext *> &) { return nullptr; }
        bool RunDecodePipeline(std::unique_lock<std::mutex> &dictLock, int batchLimit, int totalLimit,
                               long long *generatedTokens = nullptr,
                               std::chrono::system_clock::time_point *lastRecordTime = nullptr,
                               const std::set<int> *admittedPD = nullptr,
                               const std::set<int> *waitingPD = nullptr);

        virtual bool CanFetchResponse(int handleId); // 判断当前是否能fetch到，用于异步操作

        virtual int FetchResponseTokens(int handleId); // 获取指定handle的输出, -1代表输出结束了 

        // Drain several already-generated tokens under one scheduler lock.
        // Returns the number written, -1 on normal completion, or -2 when the
        // prompt is too long, or -3 after a native runtime failure.
        // Speculative decoders use this to publish an
        // accepted block without one Python/ASGI round trip per token.
        virtual int FetchResponseTokensBatch(int handleId, int *output,
                                             int maxTokens);
        // Atomically return {cached input, missed input, output} counters with
        // the tokens, including the terminal snapshot before releasing the
        // handle. Counters are -1 if the context no longer exists.
        int FetchResponseTokensBatch(int handleId, int *output,
                                     int maxTokens, int *statistics);

        // Cross-request output drain. Each record contains seven ints:
        // {request index, token offset, token count, status, cached, missed, generated}.
        // status is 0 while running, or the same negative terminal code as FetchResponseTokensBatch.
        // A terminal record may also contain the last tokens. Callers retain no context pointers.
        uint64_t GetResponseGeneration(int handleId);
        void AbortResponse(int handleId, uint64_t generation);
        int FetchResponses(const int *handles, const uint64_t *generations, int requests,
                           int maxTokensPerRequest, int *tokens, int tokenCapacity,
                           int *records, int recordCapacity, int timeoutMs, uint64_t &version);
        // Output/control notifications are separate from the legacy scheduler CV.
        void WakeResponseOutput();
        void NotifyResponseReady();

        virtual int FetchResponseLogits(int handleId, std::vector <float> &logits); // 获取指定handle的输出Logits

        virtual bool GetResponseStatistics(int handleId, int &cachedInputTokens,
                                           int &missedInputTokens, int &outputTokens);
        virtual bool GetResponseObservation(int handleId, ResponseObservation &observation);
        virtual std::map<std::string, std::string> GetCacheCapacityObservation() {
            return {{"l1_capacity_state", "unsupported"}, {"l2_capacity_state", "unsupported"},
                    {"ssd_capacity_state", "unsupported"}};
        }

        virtual void AbortResponse(int handleId); // 中断handleId的请求

        virtual void SaveLowBitModel(const std::string &fileName, int bit); // 存储成量化模型 

        virtual void SaveModel(const std::string &fileName); // 直接导出

        virtual void Prepare() {}; // 预处理（如补全缺失权重等），在 WarmUp/AutoWarmup 之前调用

        virtual void WarmUp() {}; // 预热

        virtual void OnAutoWarmupFinished() {};

        virtual long long GetAutoWarmupCudaRuntimeReserveBytes(int deviceId, int batch) const { return 0; }

        // Token-growing pools not present in the target-model warmup caches
        // (for example an MTP layer). Reserve these before choosing KV pages;
        // they are materialized only after the final capacity calibration.
        virtual long long GetAutoWarmupCudaAdditionalCacheBytesPerToken(int deviceId) const { return 0; }

        // Fixed per-device CUDA capacity that must still be available after
        // model-specific serving high-water warmup. Unlike runtime reserve,
        // this cost is not multiplied by the active request count.
        virtual long long GetAutoWarmupCudaServingReserveBytes(int deviceId) const { return 0; }

        // AutoWarmup 最多允许 linear-attention 固定状态和模型 runtime buffer
        // 占用多少比例的可用 KV 预算。其余空间优先留给 token-growing KV cache。
        virtual int GetAutoWarmupLinearAttentionBatchBudgetPercent() const { return 50; }

        // A non-negative value marks an ordinary attention layer whose KV
        // history is periodically compacted to a bounded tail.  AutoWarmup
        // treats that storage as a per-request fixed cost instead of charging
        // it once for every token in the advertised context length.
        virtual int GetKVCacheRetainedTokens(int layer) const {
            (void)layer;
            return -1;
        }

        // Some direct GPU paths keep the page ids of logically bounded caches
        // aligned with token-growing layers (for example during CUDA Graph
        // replay).  Such caches must be charged as token-growing storage even
        // though attention and the generic path still use a bounded tail.
        virtual bool BoundedKVCacheUsesTokenGrowingStorage() const { return false; }

        virtual bool ShouldEnforceAutoWarmupRuntimeBatchLimit() const { return false; }

        virtual void WarmupCudaRuntimeBuffers(int batch) {}

        // Preserve the default cleanup unless a model opts into bounded reuse.
        virtual bool RetainCudaWorkspace() const { return false; }

        // Materialize model-specific serving scratch before the final automatic
        // KV-cache calibration so its actual pool footprint is observable.
        virtual void WarmupCudaServingHighWaterBuffers() {}

        // Some serving resources (notably CUDA Graph objects) retain pointers
        // into the paged KV cache and therefore cannot be materialized by the
        // ordinary pre-calibration warmup.  Models may opt into a two-stage
        // calibration: build those resources against a provisional KV cache,
        // measure their real footprint, then rebuild them if KV sizing changes.
        virtual bool MaterializeCudaServingForFinalKvCalibration() { return false; }

        // Release every serving object that can retain a paged-KV address before
        // the provisional cache is destroyed and reallocated at its final size.
        virtual void ResetCudaServingForKvCacheResize() {}

        // 当前运行配置是否可以使用 ForwardGPU。
        // 默认仅在纯 GPU 设备映射下启用；有混合设备实现的模型可以覆盖此判断。
        virtual bool CanUseGPUForward() const;

        // AutoWarmup 时注册 NUMA MoE 专家；接入共用后端的模型可包含 CPU 专家，
        // 避免未命中的专家在正式解码路径中触发首次分配和拷贝。
        void WarmupNumaMoeWeights(bool includeCpu = false);

        KvMemConfig kvMemConfig;
        bool kvMemLocked = false;
        void WarmupKvMem();
        virtual void ConfigureKvMem(const KvMemConfig &config);
        virtual bool SupportsKvMem() const { return false; }
        virtual bool SupportsKvMemBatch() const { return false; }
        virtual bool SupportsKvMemPrefixCache() const { return false; }
        // Reserve remaining output against physical pages, counting a shared
        // prefix once. Models without a shared pool keep their existing budget.
        virtual bool SupportsSharedPagedKVPool() const {
            return kvMemConfig.enabled && SupportsKvMemBatch() && SupportsKvMemPrefixCache();
        }
        virtual bool KvMemLayerEligible(int layer) const { return GetKVCacheRetainedTokens(layer) < 0; }
        // Models provide the actual per-layer KV geometry; derived models may
        // shadow legacy head-count fields on basellm.
        virtual uint64_t KvMemLayerBytesPerToken(int layer) const { return 0; }
        virtual void ValidateKvMemModel(const KvMemConfig &config) const {}
        void PrepareKvMemCaches(int batch, int devices, const std::vector<std::pair<Data*, Data*>> &caches);

        void AutoWarmup(); // 自动预热：use_new_engine 时使用新引擎预热，否则调用 WarmUp

        virtual void AddPromptCache(const std::vector <int> &inputTokens);

        // 模型可覆盖这三个 hook 来管理不兼容通用 pair<Data, Data> 的历史缓存。
        virtual bool TryRestoreHistoryCache(std::vector<int> &inputTokens, int &cacheLen) { return false; }

        virtual bool TryRestoreRequestHistory(ResponseContext *context) {
            return TryRestoreHistoryCache(context->currentTokens, context->cacheLen);
        }

        // Opt-in only: implementations must include media content in cache matching.
        // Generic token-only history remains disabled for multimodal requests.
        virtual bool TryRestoreMultimodalHistoryCache(ResponseContext *context) { return false; }

        virtual void TryRecordHistoryCache(const std::vector<int> &allTokens) {}

        virtual void TryRecordResponseContext(ResponseContext *context);

        virtual PagedCacheManager* GetPagedKVCacheManager(int layerIndex, bool isKey) const;
        // Physical admission domain for one request. TP models share a domain;
        // attention DP models select the request's owning group.
        virtual PagedCacheManager *GetPagedKVCacheBudgetManager(const ResponseContext *) const {
            return GetPagedKVCacheManager(kvCacheId, true);
        }
        virtual std::vector<std::pair<int, PagedCacheManager*> > GetPagedKVCacheManagers(int layerIndex, bool isKey) const;
        virtual std::vector<std::pair<int, PagedCacheManager *>> GetPagedKVCacheManagersForRequest(
                int layer, bool key, const ResponseContext *) const {
            return GetPagedKVCacheManagers(layer, key);
        }
        virtual bool TryRecordPagedPrefixCacheExtra(ResponseContext *context);
        virtual void RecordPagedPrefixProducerEvents();
        virtual int QueryPagedPrefixCacheExtra(ResponseContext *context, int maxCachedLen) const;
        virtual bool RestorePagedPrefixCacheExtra(ResponseContext *context, int cachedLen) const;

        // A-3 page-owner registry. Identity is captured at Record time, when
        // the request that actually wrote the page is known; the recycle path
        // may only consume what was recorded here, never guess a request.
        void RegisterPagedPageOwners(PagedCacheManager *manager,
                                     const std::vector<int> &pages,
                                     const PagedCacheManager::RecycleRequestIdentity &identity);
        bool PeekPagedPageOwner(PagedCacheManager *manager, int pageIndex,
                                PagedCacheManager::RecycleRequestIdentity &identity);
        bool ErasePagedPageOwner(
            PagedCacheManager *manager, int pageIndex,
            const PagedCacheManager::RecycleRequestIdentity &expected);
        bool TakePagedPageOwner(PagedCacheManager *manager, int pageIndex,
                                PagedCacheManager::RecycleRequestIdentity &identity);
        struct PagedPageOwnerRecord {
            PagedCacheManager::RecycleRequestIdentity identity;
            long long pageTimestamp = 0;
        };
        std::mutex pagedPageOwnerMutex;
        std::map<std::pair<PagedCacheManager *, int>, PagedPageOwnerRecord>
            pagedPageOwners;

        // ---- asynchronous L1 publication (block-tail off the forward thread) ----
        void EnqueuePagedPublish(PagedPublishJob job);
        void FlushPagedPublish();
        void StopPagedPublish();
        void RunPagedPublish();

        std::thread pagedPublishThread;
        std::mutex pagedPublishMutex;
        std::condition_variable pagedPublishCv;
        std::condition_variable pagedPublishDrainedCv;
        std::deque<PagedPublishJob> pagedPublishQueue;
        uint64_t pagedPublishEnqueued = 0;
        uint64_t pagedPublishCompleted = 0;
        bool pagedPublishStop = false;

        // ---- SSD 持久前缀缓存虚接口（移植自源仓库；默认空实现，由 Qwen3.5 覆写）----
        virtual void InitializePersistentPrefixCache() {}
        virtual void PreparePersistentPrefixCache(ResponseContext *context) {}
        virtual bool PersistentPrefixRestorePending(const ResponseContext *context) const { return false; }
        virtual void ResetPersistentPrefixRestore(ResponseContext *context) {
            if (context) context->prefixRestore = PrefixCacheRestoreStatus{};
        }
        virtual void OnPersistentPrefixRestored(ResponseContext *context) {}
        virtual bool WaitPersistentPrefixCache(int timeoutMs) { return true; }
        // §13 第 2 条：关停时先关闭准入，再做排空，避免排空期间产生新检查点。
        virtual void ClosePersistentPrefixAdmission() {}
        virtual std::string PersistentPrefixCacheStatistics() const { return "{}"; }

        virtual void PrepareToolCallConstraint(ResponseContext *context, GenerationConfig &generationConfig);

        // Explicit opt-in: GPU-resident logits alone do not imply pure GPU inference.
        virtual bool UseGpuToolCallConstraints() const { return false; }

        void PrepareToolCallConstraint(GenerationConfig &generationConfig);
        void AdvanceToolCallConstraintText(std::string &text, int tokenId);
        void AdvanceToolCallGrammar(GenerationConfig &config, int tokenId);
        std::once_flag toolConstraintVocabularyOnce;
        std::shared_ptr<const MimoToolVocabulary> toolConstraintVocabulary;

        virtual void UpdateToolCallConstraintState(ResponseContext *context, int tokenId);

        virtual void OnResponseContextCreated(ResponseContext *context) {}

        virtual void OnResponseContextRemoved(ResponseContext *context) {}

        // Called under dictLocker after the final forward, before admitting
        // another request. Output queues remain available to slow consumers.
        virtual void OnResponseContextFinished(ResponseContext *context) {}

        // On a miss, requery is set if staging may have recycled pages in the GPU preview.
        virtual bool TryRestoreHostPrefix(ResponseContext &, int gpuTokens, bool &requery) { return false; }

        // Model-owned physical pools grant request capacity before native prefix restore.
        virtual bool ManagesPagedKVAdmission() const { return false; }
        // Check admission before touching cached state; reserve only for a selected request.
        virtual bool CanAdmitResponseContext(const ResponseContext *) const { return true; }
        // Only adapters that can detach all private KV/SWA without resetting sampling identity may opt in.
        virtual bool SupportsKVReplay() const { return false; }
        virtual void ReleaseKVForReplay(ResponseContext *context);
        // Model-owned page pools check all active rows, including speculative writes,
        // before the scheduler dispatches the next forward.
        virtual bool HasKVForNextStep() const { return true; }
        virtual bool CanReplayKV(const ResponseContext &context) const;
        int KVReservationTokens(const ResponseContext &context, int limit, int horizon = 0) const;
        bool SetKVAdmissionReserve(int tokens);
        int GetKVAdmissionWindow() const;
        virtual bool TryAdmitResponseContext(ResponseContext *context) { return true; }

        virtual bool UseGenericHistoryCache() const { return true; }

        virtual std::string MakeInput(const std::string &history, int round, const std::string &input) = 0; // 根据历史信息和当前输入生成prompt

        virtual std::string MakeHistory(const std::string &history, int round, const std::string &input, const std::string &output) = 0; // 根据当前回复更新history

        virtual void SetAdapter(const std::string &name);

        virtual void DisableAdapter();

        virtual bool SetSaveHistoryChat(bool save);

        virtual void SetMoeExperts(int experts);

        virtual void SetChunkedPrefillSize(int size);

        virtual int GetChunkedPrefillSize();
        virtual void HintPrefillTokens(const Data *cacheKey, const Data &allInputIds, int chunkSize) {}

        // Maximum aggregate token count when several independent short
        // prompts are combined into one prefill.  This is normally identical
        // to the per-request chunk size, but hybrid models may use smaller
        // per-request chunks for recurrent-state snapshots while retaining a
        // larger aggregate batching limit.
        virtual int GetBatchedPrefillTokenLimit();

        // Opt-in per model; configure before the first request. A zero token
        // target preserves the existing scheduler, and zero wait batches only
        // requests already queued. Unsupported models keep their old policy.
        virtual bool SupportsPrefillBatching() const { return false; }
        // A negative key or unequal keys keep the ordinary scheduler for this pass.
        virtual int GetPrefillBatchKey(const ResponseContext &, int chunkSize) const { return 0; }
        // Stable attention owner while queued; cache ownership is not migrated
        // by the scheduler. Models without DP keep the single FIFO group.
        virtual int GetPrefillBatchGroup(const ResponseContext *) const { return 0; }
        virtual int GetPrefillBatchGroups() const { return 1; }
        // Models resolve resident/session affinity, then bind KV to this group.
        // The allocator itself owns no request, cache, or device resources.
        PrefillDPAllocator prefillDPAllocator;
        int AllocatePrefillGroup(int affinity = -1) {
            return prefillDPAllocator.Assign(GetPrefillBatchGroups(), affinity);
        }
        // Requires absolute text positions and suppression of intermediate sampling.
        virtual bool SupportsChunkedPrefillScheduling() const { return false; }
        bool SetPrefillScheduling(bool balanceDP, int adaptiveRequests, bool chunked,
                                  int chunkWaitMs, int fairnessMs);
        bool SetPrefillBatching(int targetTokens, int maxWaitMs, int targetRequests = 0,
                               int maxRequests = 0, int minDecodeRequests = 0);
        virtual int PreviewPagedPrefixCacheExtra(ResponseContext *context, int length,
                                                 PrefillPrefixPreview &) const {
            return QueryPagedPrefixCacheExtra(context, length);
        }

        virtual void SetDataType(DataType dataType);

        virtual void SetKVCacheDataType(DataType dataType);

        virtual void SetIndexerDataType(DataType dataType);

        virtual void SetMoeAtype(DataType type);

        virtual void UpdateRotaryPtr(Data **sinDataPtr, Data **cosDataPtr, const std::string &device);

        // 模型可以覆盖自己的调度器。默认继续使用 basellm 的通用调度逻辑。
        virtual bool UseModelSpecificScheduler() const { return false; }

        virtual void RunModelSpecificScheduler() { NewMainLoop(); }

        // messages: [ (role, content) ... ]
        virtual std::string ApplyChatTemplate(const ChatMessages &messages);

        virtual std::vector <int> ApplyChatTemplateToTokens(const ChatMessages &messages);

        virtual std::string ApplyChatTemplate(const JinjaVar &var);

        virtual std::vector <int> ApplyChatTemplateToTokens(const JinjaVar &var);

        // 输出未满足最低长度时阻止产生EOS
        std::vector<int> GetMinOutputResetLengths(
            int batch,
            const std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const std::vector<GenerationConfig> &generationConfigs) const;
        virtual void ResetLogitsOfEOS(int batch, Data *logits, std::vector <std::pair <Data, Data> > &pastKeyValues, 
            const GenerationConfig &generationConfig);
        virtual void ResetLogitsOfEOS(int batch, Data *logits, std::vector <std::pair <Data*, Data*> > &pastKeyValues, 
            const std::vector <GenerationConfig> &generationConfigs); 
        
        std::string model_type;
        std::string model_struct;
        bool is_multi_modal = false; // 是否是多模态模型

        bool use_new_engine = false; // 是否使用新的推理引擎，这是一个过渡变量，未来会删除
        std::atomic<bool> autoWarmupRunning {false};

        std::string pre_prompt; // 最初对话的提示语
        std::string user_role, bot_role, history_sep; // 用于生成每一轮的prompt

        int bos_token_id;
        int eos_token_id;
        std::set <int> eos_token_ids;
        int embed_dim = 4096;
        int num_attention_heads = 32;
        int num_key_value_heads = num_attention_heads;
        float rms_norm_eps = 1e-6;
        int head_dim = embed_dim / num_attention_heads;
        int max_positions = 32768;
        int rotary_dim = 64;
        const float scale_attn = sqrt(head_dim);
        int block_cnt = 28;

        bool use_qk_norm = false;
        // 以下是moe相关参数
        float routed_scaling_factor = 1.0f;
        int n_shared_experts = 0;
        int num_experts_per_tok;
        int num_experts;
        bool norm_topk_prob;

        std::vector <WeightMergeRule> weightMergeRules;
        std::map <std::string, std::string> specialWeights; //一些特殊层，可以提前注册（一般用于TFACC）
        std::map <std::string, int> specialWeightLayerIds;
        std::set <std::string> cantQuantLinears; // 不能量化的Linear层
        std::set <std::string> moeLinears;
        // Model-declared ngram tables can follow an independent placement
        // policy.  Today they support resident host memory (cpu) or lazy
        // row-wise checkpoint reads (disk).
        std::set <std::string> ngramWeights;
        std::string ngramDevice = "cpu";

        std::vector<std::vector<float> > sin, cos;

        WeightMap weight; // 权重

        Data sinData, cosData;
        std::map <std::string, Data*> deviceSinDatas, deviceCosDatas; // deviceSinDatas[xxx]代表xxx设备上的sinData

        ResponseContextDict responseContextDict;

        PDPrefillLimits GetPDPrefillLimits(const json11::Json &config);
        virtual void PlanPDPrefillMemory(const PDPrefillLimits &) {}
        virtual std::vector<std::shared_ptr<CudaMemoryReservation>> ActivatePDPrefillMemory(const PDPrefillLimits &) { return {}; }

        // Empty selects the full external draft checkpoint.
        virtual std::set<std::string> PDDraftContextWeightNames() const { return {}; }
        void ConfigurePD(const json11::Json &config);
        void StopPD();
        bool IsPDDecode() const;
        void BeginPD(ResponseContext *context);
        bool PollPD(ResponseContext *context);
        void FlushPDAnnouncements();
        bool ReapPDReceivers();
        bool ReapPDReceiversLocked(); // forwardLocker is already held by the scheduler.
        bool PollPendingPD(ResponseContext *context, int maxTotalLens);
        bool CommitGeneratedToken(ResponseContext &context, int token, int maxTotalLens);
        // Submit an unstarted transfer under dictLocker and forwardLocker.
        // PollPD imports its result before admission to decode.
        void PreparePendingPD(ResponseContext *context);
        virtual std::string PDLayout() const;
        // Optional wire schema offered to receivers with a different placement.
        // Native caches stay in their original layout.
        virtual std::string PDAlternateLayout() const { return {}; }
        virtual fastkv::Message PDAlternateState(const fastkv::Message &state) const;
        virtual bool SupportsPDFirstToken() const { return false; }
        virtual bool SupportsPDKvMemDecode() const { return false; }
        virtual std::shared_ptr<PDReceiveState> PreparePDReceive(ResponseContext &context) { return {}; }
        virtual std::vector<int> PDDevices() const;
        // Wire ranks are relative to this request's state group, not the whole
        // instance. Return an immutable device map before transfer submission.
        virtual std::vector<int> PDRequestDevices(const ResponseContext &) const { return PDDevices(); }
        virtual int PDGroupCount() const { return 1; }
        virtual int PDRequestGroup(const ResponseContext &) const { return 0; }
        // Called on the model lane before admission. Never migrate live KV.
        virtual bool SelectPDRequestGroup(ResponseContext &context, const std::vector<size_t> &available,
                                          size_t required) {
            return available.at(PDRequestGroup(context)) >= required;
        }
        virtual bool HasPDResidentPrefixCache() const { return false; }
        // Opt in only if the completed request's FULL descriptors and cache
        // hooks are safe for a CPU publication worker until packing starts.
        void RunWithPDPrefillLookahead(const std::function<void()> &forward, const PDPrefillPageBuilder &build,
                                       bool independentFullPublication = false);
        int RestorePDResidentPrefix(ResponseContext *context);
        int RestorePDResidentPrefix(ResponseContext *context, int *fullMatch);
        int RestorePDResidentPrefix(ResponseContext *context, int *fullMatch, PDResidentPrefixHints *hints);
        int PDBranchCheckpointEnd(const Data &key) const;
        // Metadata-only routing hint; does not pin pages or restore GPU state.
        int PreviewPDResidentPrefix(const std::vector<int> &tokens);
        int PreviewPDResidentPrefix(const std::vector<int> &tokens, int group);
        fastkv::BufferPool *PDExportPool() const;
        virtual fastkv::Message ExportPDState(ResponseContext &context);
        // Called on the model lane after forward. An opt-in adapter fences the
        // producer and returns a retryable pack operation for the export lane.
        // The adapter must support DescribePDCache on that lane and terminal
        // release of its page/window leases before model-lane removal.
        virtual std::function<fastkv::Message()> PreparePDExport(ResponseContext &) { return {}; }
        virtual void ReleasePDExportSources(ResponseContext &) {}
        // Opaque immutable regions; policy, storage and transfers belong to FastKV.
        virtual fastkv::CacheSnapshot DescribePDCache(ResponseContext &context, const fastkv::Message &state);
        virtual void ImportPDState(ResponseContext &context, const fastkv::Message &state);
        std::shared_ptr<PDRuntime> pdRuntime;

        void RemoveResponseContext(int handleId);

        // Shared by publication/retirement; tasks finish before request ownership changes.
        PagedCacheBatchExecutor pagedCacheExecutor;
        std::thread *mainLoop = nullptr;
        std::mutex mainLoopLocker, dictLocker, forwardLocker;
        std::condition_variable dictCV;
        std::mutex responseOutputMutex;
        std::condition_variable responseOutputCV;
        uint64_t responseOutputVersion = 0;

        std::map <std::string, int> deviceMap;
        std::map <std::string, int> moeDeviceMap;
        std::map <std::string, int> layeredMoeDeviceMap;
        int moeDeviceLayers = -1;

        void AddSpecialWeight(const std::string &weightName, const std::string &weightType, int layerId = -1);
        bool UseLayeredMoeDevice(int layerId) const;
        std::string SelectMoeDeviceForLayer(int layerId) const;
        void ApplyMoeDeviceMapForLayer(int layerId) const;
        // Common model integration for the optional CUDA expert cache. A
        // model only supplies its standard MergeMOE tables and identifies
        // which source weights must remain on the host until preparation.
        bool MoeCudaCacheRequested() const;
        bool PrepareMoeCudaCache(
                const std::vector<std::vector<Data *>> &layerWeights);
        bool TryApplyMoeCudaCache(
                const Data &input, const Data &index, const Data &score,
                std::vector<Data *> &weights,
                const std::string &outputDevice,
                MoeGateType gateType = MoeGateSwiglu) const;
        bool MoeCudaCacheAvailable(std::vector<Data *> &weights) const;
        void ReleaseMoeCudaCache(
                std::vector<std::vector<Data *>> &layerWeights) const;
        bool ShouldRegisterSpecialWeightForDeviceType(const std::string &weightName, const std::string &deviceType) const;
        bool ShouldRegisterSpecialWeightForDeviceTypes(const std::string &weightName, const std::vector<std::string> &deviceTypes) const;
        virtual bool MoveSpecialWeightToCudaIfNeeded(const std::string &weightName, Data &data) const;

        std::string adapterName;

        int tokensLimit = -1;
        int promptLimit = -1;

        PastKVCacheManager pastKVCacheManager;
        ForwardDataManager forwardDataManager; // 前向推理中持久化Data管理器
        bool saveHistoryChat = false;

        std::string lastPrompt = "";
        std::vector<std::pair<Data, Data> > *lastKeyValues = nullptr;
        int lastPromptTokens = 0;
        
        long long elementsInKVCachePerToken = -1; // 每个token使用多少个元素的的KVCache
        long long kvCacheLimit = -1;
        int maxBatch = -1;
        bool verbose = false;

        DataType dataType = DataType::FLOAT32;
        DataType kvCacheDataType = DataType::FLOAT32;
        DataType moeAtype = DataType::FLOAT32; // MOE 层激活类型，可由 --moe_atype 设定
        bool isFree = false; // 是否释放
        bool useCustomKVCacheDataType = false;
        bool useCustomMoeAtype = false;

        int kvCacheId = 0; // 最早使用kv_cache的层编号 （因为有一些混合架构的模型，其中一些block是线性attention）
        bool canDoBatchForward = true; // 是否支持batch推理
        bool canDoConcurrentForward = false; // 不支持batch时是否支持多个上下文轮转推理

        // 分块 prefill 的切片大小（首块与后续块相同）；-1 表示使用模型默认
        int chunkedPrefillSize = -1;
        PrefillBatchPolicy prefillBatchPolicy;
        PrefillSchedulingOptions prefillScheduling;
        int kvAdmissionReserve = -1; // Unset selects the default window on replay-capable deployments.

        // 由调度器在 long-prefill 的非末切片前向期间设置。支持该优化的
        // 模型可据此只更新 KV/线性状态，省去不会被消费的 lm_head 和采样。
        bool pdPrefillOnly = false; // Dedicated P role, known before KV pool sizing.
        bool isIntermediateChunkedPrefill = false;

        int defaultChunkedPrefillSize = 8192;

        // 新推理引擎的主循环
        void NewMainLoop();
        void GPUMainLoop();
        void RunNewMainLoop(bool useGPUForward);

        // Paged models may try resident pages before restoring a host archive.
        virtual bool DeferHistoryCacheRestore() const { return false; }

        // Opt in only if routed gate/up/down sources can retire before a load
        // callback, and execution consumes the registered host layout.
        virtual bool SupportsDirectHostMoeImport(bool /*unbound*/) const { return false; }

        // True when consuming the entire media prefix on P leaves self-contained decode state.
        virtual bool SupportsPDMedia(const ResponseContext * = nullptr) const { return false; }

        // A model may normalize a generated text position and join ordinary decode batching.
        virtual bool PrepareMediaDecode(ResponseContext &, Data &) { return false; }

        // Checked before request ownership or scheduler state changes.
        const char *MultimodalRequestError() const;
    };
}

#endif //FASTLLM_BASELLM_H
