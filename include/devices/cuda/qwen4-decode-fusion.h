#pragma once
#include "fastllm.h"

namespace fastllm::qwen4 {

// Policy shared by graph preparation and execution. Query on the rank's device;
// this object owns no weights, scratch pointers or capture state. Individual
// Try... calls still validate the actual tensor layout and available kernels.
class DecodeFusion {
    int arch;
    explicit DecodeFusion(int arch) : arch(arch) {}
    static bool hasNativeFusionKernels(int arch);
public:
    static DecodeFusion Current();
    // A local HC cohort owns at most two M16 fragments. Grouped down
    // can reuse the routes of up to eight M8 tiles in one launch.
    static constexpr int fp8HcRows = 32;
    static constexpr int fp8SharedRows = 64;
    bool hasLocalKernels() const { return arch == 70 || arch == 75 || arch == 89 || arch == 120; }

    static bool NeedsHalfProjections(const std::vector<int> &devices, DataType format);
    bool peerDraftHead(int world) const { return arch == 70 && (world == 2 || world == 4); }
    bool parallelPrefill(int world) const;
    bool fusedMtp(int world) const;
    bool peerMtpSampling(int world) const {
        return (arch == 70 && world == 4) || (arch == 75 && world == 2);
    }
    // The SM75 peer mixer can produce nonfinite values from finite residuals
    // in native MTP verification with packed FP8 HyperConnection weights.
    bool deferMtpMoeReduce(DataType mixWeight) const {
        return arch != 75 || mixWeight != FP8_E4M3;
    }
    bool fusedFp8Projections() const { return arch == 70; }
    // All ranks must agree on the transport before launching.
    bool peerTransport() const { return arch == 70 || arch == 75; }
    bool peerPrepack(int rows, int hidden) const {
        return peerTransport() && rows > 0 && rows <= 8 && hidden == 2048;
    }
    bool privateGraphTemps() const { return arch == 70 || arch == 89 || arch == 120; }
    bool fusedDraftGraph(int rows, int heads, int kvHeads, int convKernel) const {
        return arch == 89 && rows == 8 && heads == 16 && kvHeads == 2 && convKernel == 2;
    }
    bool groupSingleDraft() const { return hasLocalKernels(); }
    bool separateDraftRegion() const { return !hasLocalKernels(); }
    int exactVerifyRows() const { return hasLocalKernels() ? 7 : 8; }
    bool peerTopK(int rows) const { return peerTransport() && rows > 0 && rows <= 8; }
    bool graphHead(int rows, bool local) const {
        return hasLocalKernels() && rows > 0 && (rows <= 8 || (local && arch == 120));
    }
    bool boundedHead() const;

    bool groupedPle(int width) const { return arch == 120 && width > 0 && width <= 8; }
    bool pleTail() const { return hasLocalKernels(); }
    bool groupedPleTail(DataType type) const { return pleTail() && type == FLOAT16; }
    bool shardedPle(DataType type, int rows, int groups, int kernel, int ngram, int dim) const {
        return peerTransport() && type == FLOAT16 && rows >= 1 && rows <= 8 &&
               groups == 4 && kernel == 4 && ngram == 3 && dim >= 128 && dim <= 4096 && dim % 64 == 0;
    }
    bool gdnVerifyConvolved(size_t requests, int rows) const {
        return (arch == 75 || arch == 89) && requests == 1 && rows == 8;
    }
    bool gdnVerify(DataType input, DataType activation, bool local, size_t requests,
                   int keys, int values, int keyDim, int valueDim) const {
        return hasLocalKernels() && (requests == 1 || (local && arch == 120)) &&
               input == FLOAT16 && activation == FLOAT16 && keys > 0 && keys <= 16 &&
               (values == 8 || values == 16 || values == 32) && values % keys == 0 &&
               keyDim == 128 && valueDim == 128;
    }
    bool hyperRead(int rows, bool localVerify) const {
        return hasLocalKernels() && (rows <= 8 || localVerify);
    }
    // Both the producer and consumer must agree before skipping o_proj.
    bool deferAttention(DataType weight, int rows, bool local) const {
        if (weight == FLOAT16) return true;
        if (weight != FP8_E4M3) return false;
        return arch == 75 || fusedFp8Projections() ||
               (local && arch == 120 && rows > 0 && rows <= fp8HcRows);
    }
    static bool deferredCoreReady(const Data &core) {
        return core.dataType == FLOAT16 && core.dataDevice == CUDA && core.cudaData;
    }
    bool halfExpertOutput(DataType activation, DataType input) const {
        return activation == FLOAT16 && (input == FLOAT32 || input == FLOAT16);
    }
    bool fusedMoe(DataType activation, const Data &input, bool localVerify) const {
        return hasLocalKernels() && activation == FLOAT16 && input.dims.size() == 2 && input.dims[0] > 0 &&
               (input.dims[0] <= 8 || (localVerify && arch == 120 &&
                (input.dataType == FLOAT16 || (input.dataType == FLOAT32 && input.dims[0] <= fp8SharedRows))));
    }
};

void PrepareTpExpert(Data &weight, const std::string &name, const std::vector<int> &devices,
                     bool expertParallel, bool directMemory);

#if defined(USE_CUDA) && !defined(USE_ROCM)
// Keep only the checkpoint layout while the GPU also hosts an expert cache.
// The CUDA backend chooses the applicable kernels; other devices are unchanged.
class DirectVerifyWeights {
    inline static thread_local bool active = false;
    const bool previous = active;
public:
    explicit DirectVerifyWeights(bool enabled) { active = enabled; }
    ~DirectVerifyWeights() { active = previous; }
    DirectVerifyWeights(const DirectVerifyWeights &) = delete;
    DirectVerifyWeights &operator=(const DirectVerifyWeights &) = delete;
    static bool Enabled() { return active; }
};

// Select the input precision before fusing the preceding HyperMix.
DataType SelectMoeInput(std::vector<Data *> *localWeights, DataType sharedGateUp, DataType activation, int hidden,
                        int rows, bool verifying, int device);

bool CanSampleMtpShards(const std::vector<int> &devices, int rank);
bool TryFusedMtpInput(const Data &token, const Data &table, const Data &hidden,
                      const Data &embedNorm, const Data &hiddenNorm, const Data &embedW,
                      const Data &hiddenW, float eps, Data &workspace, Data &output);

// Three kernels for Qwen4 decode/verify: router + shared gate/up, grouped
// expert gate/up + SwiGLU, and expert down + weighted and shared reduction.
bool TryFusedDecodeMoe(
    const Data &input,
    const Data &routerWeight,
    const Data &sharedGateUpWeight,
    const Data &sharedDownWeight,
    const Data &sharedGateWeight,
    Data **expertWeights,
    int expertWeightCount,
    int topK,
    bool normalize,
    float routeScale,
    Data &indexOut,
    Data &scoreOut,
    Data &output,
    Data &activationWorkspace,
    Data &metaWorkspace,
    bool fp16Output);

bool TryDecodeExpertsWithShared(const Data &input, const Data &index, const Data &score,
                                const Data &shared, Data &output, Data &gateUp, Data &middle, Data &metadata,
                                std::vector<Data *> &weights, int layer, bool halfReduction);

// Let W2 publish its output directly to the next HyperMix peer reduction.
void ArmExpertDownPush(bool enable);
bool ConsumeExpertDownPush();

bool PreferWideVerifyGemm(uint64_t rows);

// Check the local or peer HyperMix path before deferring the output projection
// and reduction to the fused residual, normalization and mixing kernel.
bool CanFuseDecodeHyperMix(int deviceId, DataType activation, int rows, int hcCount, int hidden, int rank, bool needsPeer,
                          const std::vector<Data *> *localWeights = nullptr);

bool TryFusedDecodeHyperMix(
    const Data &hyperInput,
    const Data *blockInput,       // nullptr -> GroupedRMSNorm+HyperProject+HyperMix only (no AllReduce/Combine)
    const Data *outProjWeight,    // non-null -> deferred [2048, K] output projection
    const Data *prevInjection,
    const Data &normWeight,
    const Data &downWeight,
    const Data &upWeight,
    const Data *injectWeight,     // nullptr -> final hyper_connection_mixer (no next injection)
    Data *residualOut,
    Data &mixedOut,
    Data *injectionOut,
    DataType mixedType,
    int hcCount,
    float eps,
    int deviceId,
    bool allowPeerShard = false,
    bool arPrepushed = false,
    const Data *sharedBlock = nullptr);

// Direct 2..4-output projection (writes directly to each output
// tensor without packed intermediate or SplitPackedRows kernel).
bool TryFusedDecodeProjections(
    const Data &input,
    const Data *const *weights,
    Data *const *outputs,
    int count, const void *convSpec = nullptr, const float *convWeight = nullptr, int width = 0);

// Single-kernel GDN verification: fuses Conv1D+SiLU + 8-token GDN Recurrence (with full rollback
// capture & pending commit support) + OutputGateExact4W into 1 kernel (64 CTAs x 128 threads).
bool TryFusedGdnVerify(
    const Data &qkv,
    const Data &z,
    const Data &beta,
    const Data &alpha,
    const Data &convWeight,
    const Data &aLog,
    const Data &dtBias,
    const Data &normWeight,
    const void *indirectConvSpec,
    const void *indirectGdnSpec,
    Data &coreOut,
    int keyHeads,
    int valueHeads,
    float recurrentEps,
    float normEps,
    int deviceId, int requests = 1);

// Single-kernel PLE tail: fuses GroupedRMSNorm(key) + GroupedRMSNorm(query) + PLEGate
// + GroupedRMSNorm(gated) + PLECausalConv + PLEUpdateHistory (+ optional AddTo hyperInput)
// into 1 kernel.
bool TryFusedPleTail(
    const Data &key,
    Data &hyperInput,
    const Data &value,
    const Data &normKey,
    const Data &normQuery,
    const Data &normConv,
    const Data &convWeight,
    const Data &historyIn,
    Data &historyOut,
    Data *normalizedCapture,
    Data *pleOut,        // if nullptr, adds PLE result directly into hyperInput in-place!
    int hcCount,
    int convKernel,
    int dilation,
    float eps,
    int deviceId, int requests = 1);

// Sharded PLE (key_proj + value_proj across ranks + NVLink gather +
// PleTailFused + direct NVLink P2P residual broadcast).
// Direct shards can consume a single request's embedding and leave a
// complete local residual for the following HyperMix on each rank.
enum class PleSharding { None, Staged, Direct };
PleSharding SelectPleSharding(const Data &key, const Data &value, const Data &residual,
                               int device, int rows, int embedding);
bool TryShardedPle(
    const Data *pleEmbeddings, // non-null on rank 0 only: [1, rows, 2560] FP32
    const Data &keyProjWeight, // [8192, 2560] FP16 on each rank
    const Data &valProjWeight, // [2048, 2560] FP16 on each rank
    Data &hyperInput,          // [1, rows, 8192] FP32 in-place on all 4 ranks
    Data *keyScratch,          // non-null on rank 0 only
    Data *valScratch,          // non-null on rank 0 only
    const Data *normKey,       // non-null on rank 0 only
    const Data *normQuery,     // non-null on rank 0 only
    const Data *normConv,      // non-null on rank 0 only
    const Data *convWeight,    // non-null on rank 0 only
    const Data *historyIn,     // non-null on rank 0 only
    Data *historyOut,          // non-null on rank 0 only
    Data *normalizedCapture,   // optional on rank 0 only
    int hcCount,
    int convKernel,
    int dilation,
    float eps,
    int deviceId);

// Optional bounded lm_head (FASTLLM_QWEN4_BOUNDED_HEAD=1). Candidates use the original FP16 weights.
// Slot 63 carries this rank's upper bound for omitted logits. The host checks the global top-k
// threshold against these bounds and falls back to the full head when it cannot certify the result.
bool IsBoundedHeadEnabled();
void PrewarmBoundedHead(const Data &weight, int deviceId);
bool TryBoundedExactHeadTopK(
    const Data &hidden,
    const Data &weight,
    void *outCandidates,
    int rows,
    int vocabShard,
    int certK,
    int deviceId);

// Peer broadcast of anchor + <=7 async proposal token IDs (replaces 3 serial P2P cudaMemcpyAsync + cross-GPU event waits).
bool TrySyncPeerProposals(
    int deviceId,
    int tpRank,
    int anchorToken,
    const void *tokensCudaOnRoot,
    void *dstTokensCuda,
    int slots);

// Prepack peer target workspaces & packed weight caches before entering multi-GPU P2P spin-wait loops,
// preventing cudaMalloc/cudaMemGetInfo on one rank from deadlocking against a peer GPU spin-waiting.
void PreparePeerDecodeWorkspace(int deviceId);
void PreparePeerHyperMixWeights(
    int deviceId,
    bool usePeerShard,
    const Data &downWeight,
    const Data &upWeight,
    const Data *injectWeight,
    const Data *outProjWeight);
void PreparePeerMoeWeights(
    int deviceId,
    const Data &routerWeight,
    const Data &sharedGateUpWeight,
    const Data &sharedDownWeight);
void PreparePeerProjectionWeights(
    int deviceId,
    const Data *const *weights,
    int count);

bool TryDraftFcPeerShard(int deviceId, int rows, const std::vector<Data> &features, const void *shard);
bool TryInitPeerDraftHead(const std::vector<int> &devices, size_t maxRows, int hiddenSize, int topK);
#endif

} // namespace fastllm::qwen4
