#pragma once
#include <chrono>
#include <cstdio>
#include "qwen4_exp.h"
#include "qwen4_exp_execution.h"
#include "qwen4_tp_sampling.h"
#include "qwen4_exp_hybrid.h"
#include "utils/persistent_worker_group.h"
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#if !defined(USE_ROCM)
bool FastllmCudaCustomPushAllReduceAttn4(void *data, void *dest, int count, int dataType, int deviceId);
bool FastllmCudaCustomPush16BReady4(int deviceId);
bool FastllmCudaCustomPush16BReady5to4(int deviceId);
bool FastllmCudaCustomPush16BCombineRmsNorm4(
        const void *blockIn, const void *hyperInput, const void *injection,
        const void *normWeight, void *residualOut, void *normalizedOut,
        void *normalizedHalfOut, int rows, int groups, int groupChannels,
        float eps, int shardRank, int deviceId);
bool FastllmCudaCustomPush16BCombineRmsNorm5to4(
        const void *blockIn, const void *hyperInput, const void *injection,
        const void *normWeight, void *residualOut, void *normalizedOut,
        void *normalizedHalfOut, int rows, int groups, int groupChannels,
        float eps, int shardRank, int deviceId);
bool FastllmCudaCustomPush16BMoeReduce5to4(void *blockInOut, int rows, int deviceId);
bool FastllmCudaCustomPush16BMoeRank4(const void *blockIn, int rows, int deviceId);
bool FastllmCudaCustomScatter4to1(const void *src, void *dstRank4, int rows, int cols,
                                  int dataType, int deviceId);
bool FastllmCudaCustomScatter4to1Fp32ToFp16(const void *srcFp32, void *dstRank4Fp16,
                                           int rows, int cols, int deviceId);
bool FastllmCudaCustomPushRoute0to4(const void *idxSrc, const void *scoreSrc,
                                    void *idxDstRank4, void *scoreDstRank4,
                                    int rows, int deviceId);
bool FastllmCudaCustomPushTop1Merge5Ready(int deviceId);
bool FastllmCudaCustomPushFastTop1Verify5(const float *logits, int width, int vocabOffset, int rows,
                                          void *partialsBuf, void *outTokenIds, int deviceId,
                                          void *outTokenFloats = nullptr);
bool FastllmCudaSplitPlaneAddFp16(void *dst, const void *src, size_t count);
bool FastllmCudaSplitPlaneMemcpyPeerAsync(
        int dstDev, void *dst, int srcDev, const void *src, size_t bytes, void *stream);
bool FastllmCudaSplitPlaneQuantGroup128(const void *srcFp16, void *dstPackedInt8, int rows, int hidden);
bool FastllmCudaSplitPlaneDequantGroup128(const void *srcPackedInt8, void *dstFp16, int rows, int hidden);
bool FastllmCudaSplitPlaneDequantInt8AddFp16(void *dstInOutFp16, const void *srcPackedInt8, int rows, int hidden);
#endif
#endif
namespace fastllm {
    struct Qwen4ExpModel::ThreadTpState {
        std::vector<int> devices;
        bool splitPlane5 = false;
        int AttnWidth() const { return splitPlane5 ? 4 : int(devices.size()); }
        HybridTpState hybrid;
        bool routedExpertEp2 = false;
        bool attentionDp2 = false;
        int nextDpOwner = 0;
        std::map<const Data *, int> dpOwners;
        int dpRows[2] = {};
        DataType dpInputType[2] = {};
        bool mtpGpuExperts = false;
        bool hasDFlash = false;
        int dflashLookahead = 0;
        bool bf16MoeReduce = false;
        bool bf16PrefillMoeReduce = false;
        int loadingExpertLayer = -1;
        std::vector<std::string> loadingReplicas;
        std::vector<int> votes;
        int vocabSize = 0;
        std::vector<std::vector<std::pair<int, float>>> topCandidates;
        std::vector<std::pair<float, float>> topProbabilities;
        struct DraftCandidate { int token, order; float score; };
        std::vector<DraftCandidate> draftCandidates;
        std::vector<const Data *> shardLogits;
        Data gatheredLogits;
        float *sharedProposalLogitsPtr = nullptr;
        float *sharedProposalLsePtr = nullptr;
        int32_t *sharedSampledTokPtr = nullptr;
        int32_t *sharedSparseIdsPtr = nullptr;
        float *sharedSparseProbsPtr = nullptr;
        std::vector<int> sharedProposals;
        std::vector<std::vector<int>> sharedVerifiedTokens;
        std::vector<std::vector<unsigned char>> sharedAcceptedFlags;
        std::vector<std::vector<int>> sharedBatchProposals;
        struct SharedAsyncProposal {
            bool pending = false;
            int slots = 0;
            const void *tokensCuda = nullptr;
            void *readyEvent = nullptr;
        };
        std::vector<SharedAsyncProposal> sharedAsyncProposals;
        std::vector<std::vector<int>> sharedMaterializedProposals;
        bool sharedAsyncActive = false;
        bool sharedProposalsSynced = false;
        bool sharedSplitPeerDraftReady = false;
        std::atomic<uint64_t> draftLaunchEpoch{0};
        uint64_t rankDraftEpoch[16] = {};
        std::atomic<bool> pendingDFlashActive{false};
        std::shared_ptr<void> pendingDFlashDraft;
        std::vector<const Data *> pendingDFlashRankKeys[8];
        void FlushPendingDFlash(int rank);
        void FlushPendingDFlashFromHost();
#ifdef USE_CUDA
        std::vector<const FastllmCudaTopKCandidate *> verifyTopKHostPtrs;
        std::vector<int> verifyTopKBaseOffsets;
#endif
        std::atomic<bool> rankFailed{false};
#ifdef USE_CUDA
        // Per-rank graph references are borrowed only for a synchronous draft chain.
        std::vector<BatchGraph *> draftGraphs;
        std::vector<FastllmMtpDraftShard> draftShards;
        std::vector<FastllmMtpVerifyShard> verifyShards;
        std::function<bool()> PrepareShardVerification(int rank, const ForwardWorkspace &f,
            BatchGraph *graph, const Data &logits, int rows);
        // One native chain can span two serialized TP calls. The scheduler
        // consumes only verified output while its proposal IDs are in flight.
        struct PendingDraft {
            struct Slot {
                void *done = nullptr;
                std::shared_ptr<MtpRuntimeState> owner;
            };
            std::vector<Slot> slots;
            int *tokens = nullptr;
            const void *deviceTokens = nullptr;
            bool Active() const { return !slots.empty() && slots.front().owner; }
            void Publish(int rank);
            void Resolve();
        } pendingDraft;
        bool TryDraftChain(Qwen4ExpModel &model, const std::vector<BatchedRequest*> &requests,
                           BatchGraph &first, int count);
        void GatherLogits(int rank, const Data &shard, const std::function<void()> &consume = {},
                          const std::function<bool()> &tryConsumeShards = {});
#endif
        int BroadcastToken(int rank, int token);
        void ShareVerification(int rank, std::vector<int> &tokens, std::vector<unsigned char> &accepted);
        bool TrySampleLogits(int rank, Data &logits,
                const GenerationConfig &config, int cacheLength, int &token,
                std::vector<int> *tokens = nullptr, float *topProbability = nullptr);
        int MergeDraftTop(int rank, int token, int order, float score,
                          float localProbability, float *probability) {
            draftCandidates[rank] = {token, order, score};
            topProbabilities[rank] = {score, localProbability};
            Barrier();
            auto best = draftCandidates.front();
            for (const auto &candidate : draftCandidates) {
                if (qwen4_tp::Top1Before(candidate.order, candidate.score,
                                         best.order, best.score)) best = candidate;
            }
            if (probability) *probability = qwen4_tp::MergeTopProbability(topProbabilities);
            Barrier(); // Peers must finish reading before the next proposal.
            return best.token;
        }
        std::vector<std::unique_ptr<Qwen4ExpModel>> ranks;
        using Cache = std::vector<std::pair<Data, Data>>;
        struct RequestCache {
            std::vector<Cache> ranks;
            bool ownsRankZero = false;
            bool failed = false;
            bool startupReserved = false;
            bool reuseMtpGraphs = false;
        };
        std::map<const Data *, std::unique_ptr<RequestCache>> caches;
        // Keep at most one completed request. Graphs and all buffers
        // whose addresses they capture share the same lifetime. Active
        // requests never share mutable storage with this idle slot.
        std::unique_ptr<RequestCache> idleCache;
        std::mutex forwardMutex, barrierMutex;
        std::condition_variable barrierCv;
        std::atomic<unsigned> generation{0};
        int arrived = 0;
        unsigned arrivedMask = 0;
        // Destroy workers before the rank models and synchronization state.
        PersistentWorkerGroup workers;

        void RunRanks(const std::function<void(int)> &run, bool syncStreams = true, bool consumeDraft = false);
        struct MtpOutput {
            int pendingToken = -1;
            bool hasProposals = false;
        };
        MtpOutput ReadMtpOutput(const Data *key, bool consumePending);
        void ReleaseCache(const Data *key, std::unique_ptr<RequestCache> &cache);

        ~ThreadTpState();

        void Barrier();
        bool AllTrue(int rank, bool value);
        std::vector<std::shared_ptr<PinnedInputStaging>> prefillPleUpload;
        const uint8_t *sharedPleRawPtr = nullptr;
        float sharedPleScale = 1.0f;
        std::atomic<int> attnArrived{0};
        std::atomic<unsigned> attnGen{0};
        int attnVotes[4] = {};
        void AttnBarrier() {
            if (!splitPlane5) {
                Barrier();
                return;
            }
            const unsigned g = attnGen.load(std::memory_order_acquire);
            if (attnArrived.fetch_add(1, std::memory_order_acq_rel) == 3) {
                attnArrived.store(0, std::memory_order_relaxed);
                attnGen.store(g + 1, std::memory_order_release);
            } else {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                unsigned spins = 0;
                while (attnGen.load(std::memory_order_acquire) == g) {
                    if (rankFailed.load(std::memory_order_acquire)) {
                        throw std::runtime_error("Qwen4 TP peer rank failed");
                    }
                    if ((++spins & 4095u) == 0 && std::chrono::steady_clock::now() >= deadline) {
                        std::fprintf(stderr,
                                     "Qwen4 TP attn barrier timed out (arrived=%d/4 rank=%d gen=%u).\n",
                                     attnArrived.load(std::memory_order_acquire), qwen4ThreadTpRank, g);
                        std::abort();
                    }
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#elif defined(__aarch64__)
                    asm volatile("yield");
#endif
                }
            }
        }
        bool AttnAllTrue(int rank, bool value) {
            if (!splitPlane5) return AllTrue(rank, value);
            attnVotes[rank] = value ? 1 : 0;
            AttnBarrier();
            const bool result = (attnVotes[0] && attnVotes[1] && attnVotes[2] && attnVotes[3]);
            AttnBarrier();
            return result;
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        struct SplitPlanePrefillSync {
            enum Cmd : int { NONE = 0, MOE = 1, LM_HEAD = 2, DONE = 3, MOE_INT8_2TILE = 4 };
            Cmd cmd = NONE;
            int layer = 0;
            int rows = 0;
            int dataType = 0;
            int topk = 8;
            int activeSlot = 0;
            bool verifying = false;
            int finalCacheLen = 0;
            void *dmaInStream[4]{};
            void *dmaOutStream = nullptr;
            void *quarterInBuf[4]{};
            size_t quarterInCap[4]{};
            void *quarterOutBuf[2][4]{};
            size_t quarterOutCap[2][4]{};
            void *evInQuant[4]{};
            void *evIn[2][4]{};
            void *evRouteReady[4]{};
            void *evRoute[2][4]{};
            void *evOutQuant[2][2]{};
            void *evOut[2][4]{};
            void *evInConsumed[2][2]{};
            void *evOutConsumed[2][4]{};
            bool inConsumedReady[2]{};
            bool outConsumedReady[2][4]{};
            // Per-rank deferred fold handoff into RunSpHcSingleHalf (after 4-GPU RS completes).
            int deferFoldSlot[4] = {-1, -1, -1, -1};
            const void *deferFoldParentPtr[4]{};
            const void *pendingFoldBlock[4][2]{};
            int pendingFoldRows[4][2]{};
            bool pendingFoldInt8[4][2]{};
            void *rank4InBuf = nullptr;
            size_t rank4InCap = 0;
            void *rank4OutBuf = nullptr;
            size_t rank4OutCap = 0;
            void *rank4InInt8[2][4]{};
            void *rank4OutInt8[2][4]{};
            size_t rank4Int8QuarterCap = 0;
            void *rank4IdxBuf[2]{};
            void *rank4ScoreBuf[2]{};
            size_t rank4RouteCap = 0;
            void *rank4FinalInBuf = nullptr;
            size_t rank4FinalInCap = 0;
            void *evFinalIn = nullptr;
            int finalRows = 0;
            int finalDataType = 0;
        } spPrefill;

        struct Rank4GraphEntry {
            void *exec = nullptr;
            void *graph = nullptr;
            std::vector<void *> reserved;
            std::vector<size_t> allocs;
            Data mlpIn;
            Data mlpOut;
            Data routeIdx;
            Data routeScore;
            Data headIn;
            Data logits;
            Data samplingTopK;
            Data samplingScratch;
            Data sparseScratch;
            Data sparseCandidates;
            int rows = 0;
            bool verifying = false;
            int warmups = 0;
            bool failed = false;
            ~Rank4GraphEntry() {
                if (exec) { FastllmCudaGraphExecDestroy(exec); exec = nullptr; }
                if (graph) { FastllmCudaGraphDestroy(graph); graph = nullptr; }
                if (!reserved.empty()) { FastllmCudaGraphMemoryPoolRelease(reserved); reserved.clear(); }
            }
        };
        std::map<std::pair<int, int>, std::unique_ptr<Rank4GraphEntry>> rank4Graphs;
        std::atomic<uint64_t> sp5RouteSeq{0};
#endif
        std::atomic<int> pairArrived[2] = {{0}, {0}};
        std::atomic<unsigned> pairGen[2] = {{0}, {0}};
        void PairBarrier(int group) {
            const unsigned g = pairGen[group].load(std::memory_order_acquire);
            if (pairArrived[group].fetch_add(1, std::memory_order_acq_rel) == 1) {
                pairArrived[group].store(0, std::memory_order_relaxed);
                pairGen[group].store(g + 1, std::memory_order_release);
            } else {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                unsigned spins = 0;
                while (pairGen[group].load(std::memory_order_acquire) == g) {
                    if (rankFailed.load(std::memory_order_acquire)) {
                        throw std::runtime_error("Qwen4 TP peer rank failed");
                    }
                    if ((++spins & 4095u) == 0 && std::chrono::steady_clock::now() >= deadline) {
                        std::fprintf(stderr,
                                     "Qwen4 TP pair barrier timed out (group=%d arrived=%d/2 rank=%d gen=%u).\n",
                                     group, pairArrived[group].load(std::memory_order_acquire),
                                     qwen4ThreadTpRank, g);
                        std::abort();
                    }
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#elif defined(__aarch64__)
                    asm volatile("yield");
#endif
                }
            }
        }
        uint64_t dpGraphClock = 0, dpGraphIds[2] = {};
        bool dpVerifyWave = false;
        bool parallelPrefill = false;
        bool fusedMtp = false;
        bool peerMtp = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        struct VisionRank {
            std::unordered_map<std::string, Data> weights;
            std::shared_ptr<CudaWorkspace> workspace;
        };
        std::vector<VisionRank> visionRanks;
#endif
        const uint8_t *sharedPleRawHost = nullptr;
    };
    extern thread_local const Data *g_qwen4MmPrecomputedEmbed;
    extern thread_local const Qwen4VisualPatch *g_qwen4MmVisualPatch;
    bool Qwen4MmMtpEnabled();
} // namespace fastllm
