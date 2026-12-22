#pragma once
#include "qwen4_exp.h"
#include "qwen4_tp_sampling.h"
#include "qwen4_exp_hybrid.h"
#include "utils/persistent_worker_group.h"
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#endif
namespace fastllm {
    struct Qwen4ExpModel::ThreadTpState {
        // The prefix snapshot can leave an odd number of prompt rows. Keep
        // consecutive shards and give the first ranks one extra row.
        static int RowStart(int rows, int world, int rank) {
            return (rows / world) * rank + std::min(rank, rows % world);
        }
        std::vector<int> devices;
        HybridTpState hybrid;
        bool routedExpertEp2 = false;
        bool attentionDp2 = false;
        // Immutable after warmup. All ranks must enqueue the same broadcasts.
        int replicatedIndexTokens = 0;
        std::vector<int> indexOwners;
        std::vector<std::shared_ptr<CudaWorkspace>> indexArenas;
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
#ifdef USE_CUDA
        static int64_t MtpLogitBytes(int vocab, int world, int rank, int64_t slots, int drafts) {
            if (vocab <= 0 || drafts <= 0) return 0;
            const auto shard = qwen4_tp::VocabRange(vocab, world, rank);
            const int64_t rows = slots * (drafts + 1LL);
            int64_t elements = rows * (shard.second - shard.first);
            if (rank == 0) {
                // Gathered target logits and proposals coexist until verification.
                // A wider shape can allocate two new distribution planes while
                // previous graphs still pin smaller pairs.
                const int64_t target = rows * vocab;
                elements += target + slots * drafts * vocab + 2 * FastllmMtpVerifierShapeLimit(target);
            }
            return elements * sizeof(float);
        }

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
            bool prefixLaneClaimed = false;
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
    };
} // namespace fastllm
