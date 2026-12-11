#pragma once
#include "qwen4_exp.h"
#include "qwen4_tp_sampling.h"
#include "qwen4_exp_hybrid.h"
#include "utils/persistent_worker_group.h"
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#endif
namespace fastllm {
    struct Qwen4ExpModel::ThreadTpState {
        std::vector<int> devices;
        HybridTpState hybrid;
        bool routedExpertEp2 = false;
        bool attentionDp2 = false;
        int nextDpOwner = 0;
        std::map<const Data *, int> dpOwners;
        int dpRows[2] = {};
        DataType dpInputType[2] = {};
        bool mtpGpuExperts = false;
        bool hasDFlash = false;
        bool hasPersistentPrefixCache = false;
        std::function<bool()> reclaimPersistentLeases;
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
#ifdef USE_CUDA
        std::vector<const FastllmCudaTopKCandidate *> verifyTopKHostPtrs;
        std::vector<int> verifyTopKBaseOffsets;
#endif
        std::atomic<bool> rankFailed{false};
#ifdef USE_CUDA
        void GatherLogits(int rank, const Data &shard, const std::function<void()> &consume = {});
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
        // Destroy workers before the rank models and synchronization state.
        PersistentWorkerGroup workers;

        void RunRanks(const std::function<void(int)> &run, bool syncStreams = true);
        struct MtpOutput {
            int pendingToken = -1;
            bool hasProposals = false;
        };
        MtpOutput ReadMtpOutput(const Data *key, bool consumePending);
        void ReleaseCache(const Data *key, std::unique_ptr<RequestCache> &cache);

        ~ThreadTpState();

        void Barrier();
        bool AllTrue(int rank, bool value);
        std::atomic<int> pairArrived[2] = {{0}, {0}};
        std::atomic<unsigned> pairGen[2] = {{0}, {0}};
        void PairBarrier(int group) {
            const unsigned g = pairGen[group].load(std::memory_order_acquire);
            if (pairArrived[group].fetch_add(1, std::memory_order_acq_rel) == 1) {
                pairArrived[group].store(0, std::memory_order_relaxed);
                pairGen[group].store(g + 1, std::memory_order_release);
            } else {
                while (pairGen[group].load(std::memory_order_acquire) == g) {}
            }
        }
        std::shared_ptr<PinnedInputStaging> prefillPleUpload;
        uint64_t dpGraphClock = 0, dpGraphIds[2] = {};
        bool dpVerifyWave = false;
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
