#pragma once
#include "fastllm.h"

namespace fastllm::qwen4 {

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

void ReleaseSm70PackedWeights(Data &owner);
void RetireSm70ScaleTables(uint8_t **gate, uint8_t **down);

// Select the input precision before fusing the preceding HyperMix.
bool CanUseHalfMoeInput(std::vector<Data *> *localWeights, int rows, bool verifying, int device);

// Three kernels for Qwen4 decode/verify: router + shared gate/up, grouped
// expert gate/up + SwiGLU, and expert down + weighted and shared reduction.
bool TrySm70FusedMoe3Kernel(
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

// Let W2 publish its output directly to the next HyperMix peer reduction.
void Sm70ArmW2DirectPush(bool enable);
bool Sm70ConsumeW2Prepushed();

bool PreferWideVerifyGemm(uint64_t rows);

// Check the local or peer HyperMix path before deferring the output projection
// and reduction to the fused residual, normalization and mixing kernel.
bool CanSm70FusedHyperMix(int deviceId, int rows, int hcCount, int hidden, int rank, bool needsPeer,
                          const std::vector<Data *> *localWeights = nullptr);

bool TrySm70FusedHyperMix(
    const Data &hyperInput,
    const Data *blockInput,       // nullptr -> GroupedRMSNorm+HyperProject+HyperMix only (no AllReduce/Combine)
    const Data *outProjWeight,    // non-null -> deferred [2048, K] FP16 o_proj before 1-hop TP4 push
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

// Direct 2..4-output SM70 Volta Tensor Core FP16 MultiLinear (writes directly to each output
// tensor without packed intermediate or SplitPackedRows kernel).
bool TrySm70MultiLinear4(
    const Data &input,
    const Data *const *weights,
    Data *const *outputs,
    int count, const void *convSpec = nullptr, const float *convWeight = nullptr, int width = 0);

// Single-kernel SM70 GDN Verify: fuses Conv1D+SiLU + 8-token GDN Recurrence (with full rollback
// capture & pending commit support) + OutputGateExact4W into 1 kernel (64 CTAs x 128 threads).
bool TrySm70GdnVerifyFused(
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

// 2-kernel SM70 DFlash PrecomputeAllKv: fuses BatchCopy + fc + Half2BF16 + RMSNorm + BF162Half
// into 1 kernel, and allKv + Half2BF16 into 1 kernel.
bool PrepareSm70DFlashFcTp4(int rootDevice, const Data &fcWeight, const void **peerShards);
bool TrySm70DFlashFcPeerShard(int deviceId, int rows, const std::vector<Data> &features, const void *shard);
bool TrySm70DFlashPrecomputeAllKv(
    int deviceId,
    int rows,
    const std::vector<Data> &features,
    const Data &fcWeight,
    const Data &normWeight,
    const Data &allKvWeight,
    float eps,
    Data &scHalf,
    Data &outAllKv,
    bool tp4FcSharded = false);

// Single-kernel SM70 PLE tail: fuses GroupedRMSNorm(key) + GroupedRMSNorm(query) + PLEGate
// + GroupedRMSNorm(gated) + PLECausalConv + PLEUpdateHistory (+ optional AddTo hyperInput)
// into 1 kernel.
bool TrySm70PleTailFused(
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

// SM70 TP4-sharded PLE (key_proj + value_proj across all 4 GPUs + NVLink gather +
// PleTailFused + direct NVLink P2P residual broadcast).
bool TrySm70PleShardedTp4(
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

// SM70 TP4 direct NVLink P2P ring-buffer transport for parallel Draft LM Head (2..4 ranks).
bool FastllmInitSm70Tp4DraftHead(const std::vector<int> &devices, size_t maxRows, int hiddenSize, int topK);
bool FastllmSm70Tp4DraftHeadSend(const void *hiddenData, size_t bytes);
bool FastllmSm70Tp4DraftHeadRecv(void *packedPeerDst, size_t perPeerBytes);
bool FastllmSm70Tp4DraftHeadPeerWaitLoad(int rank, void *hiddenDst, size_t bytes);
bool FastllmSm70Tp4DraftHeadPeerPublish(int rank, const void *packedSrc, size_t bytes);

// SM70 TP4 zero-event inline-tagged TagU64 NVLink sync for multi-GPU Draft CUDA Graph (4 ranks).
bool FastllmInitSm70Tp4DraftSync(const std::vector<int> &devices);
bool FastllmSm70Tp4DraftBroadcast(const void *src, size_t bytes);
bool FastllmSm70Tp4DraftPeerWaitLoad(int rank, void *dst, size_t bytes);
bool FastllmSm70Tp4DraftPeerPush(int rank, const void *src, size_t bytes);
bool FastllmSm70Tp4DraftRootWaitSumBf16(const void *localPartial, void *outBf16, size_t numBf16);
bool FastllmSm70Tp4DraftRootWaitRecv(void *peerDstBase, size_t perPeerBytes);
bool FastllmSm70Tp4DraftDynConvBroadcast(const Data &source, const Data &dynamicProjection,
                                         const Data &baseKernel, Data &output,
                                         int side, int blockSize, int groupSize, int kernelSize, int deviceId);
bool FastllmSm70Tp4DraftConvAddRmsNormBroadcast(const Data &source, const Data &dynamicProjection,
                                                const Data &baseKernel, Data &residualInOut,
                                                const Data &normWeight, Data &normOut,
                                                int blockSize, int groupSize, float eps,
                                                Data *headFp16Out = nullptr);
bool FastllmSm70Tp4DraftRootWaitSumConvAddRmsNorm(const Data &localPartial, Data &sumScratch,
                                                  const Data &dynamicProjection,
                                                  const Data &baseKernel, Data &residualInOut,
                                                  const Data &normWeight, Data &normOut,
                                                  int blockSize, int groupSize, float eps,
                                                  bool doHeadBroadcast,
                                                  Data *headFp16Out = nullptr);

// Single-kernel SM70 exact FP16 DFlash TopK (replaces Memset + RadixTopK + StableSort + GatherHalfScores).
bool TrySm70DFlashTopK1(const void *logitsHalf, int *outIds, float *outScores,
                        int rows, int channels, int topk, int globalIdOffset, int deviceId);

// Fused SM70 BF16 x (FP16|BF16) -> FP32 (BF16-rounded) small-row Linear for DFlash candidate selector projection.
bool TrySm70LinearBf16Fp16ToFp32(const Data &input, const Data &weight, Data &output, int deviceId);

// Fused SM70 Draft BF16 Embedding + Layer-0 RMSNorm (replaces EmbeddingToFloat + Float2Bf16 + RMSNorm).
bool FastllmSm70DraftEmbedRmsNormBf16(const Data &tokenIds, const Data &embedWeight,
                                      const Data &normWeight, float eps,
                                      Data &hiddenOut, Data &normOut);

// Optional bounded lm_head (FASTLLM_SM70_BOUNDED_HEAD=1). Candidates use the original FP16 weights.
// Slot 63 carries this rank's upper bound for omitted logits. The host checks the global top-k
// threshold against these bounds and falls back to the full head when it cannot certify the result.
bool IsSm70BoundedHeadEnabled();
void PrewarmSm70BoundedHead(const Data &weight, int deviceId);
bool TrySm70BoundedExactHeadTopK(
    const Data &hidden,
    const Data &weight,
    void *outCandidates,
    int rows,
    int vocabShard,
    int certK,
    int deviceId);

// SM70 TP4 1-hop NVLink broadcast of anchor + <=7 async proposal token IDs (replaces 3 serial P2P cudaMemcpyAsync + cross-GPU event waits).
bool TrySm70PeerProposalTokensSync(
    int deviceId,
    int tpRank,
    int anchorToken,
    const void *tokensCudaOnRoot,
    void *dstTokensCuda,
    int slots);

// Prepack SM70 target workspaces & packed weight caches before entering multi-GPU P2P spin-wait loops,
// preventing cudaMalloc/cudaMemGetInfo on one rank from deadlocking against a peer GPU spin-waiting.
void PrepackSm70TargetWorkspaces(int deviceId);
void PrepackSm70HyperMixWeights(
    int deviceId,
    bool usePeerShard,
    const Data &downWeight,
    const Data &upWeight,
    const Data *injectWeight,
    const Data *outProjWeight);
void PrepackSm70MoeWeights(
    int deviceId,
    const Data &routerWeight,
    const Data &sharedGateUpWeight,
    const Data &sharedDownWeight);
void PrepackSm70MultiLinear4Weights(
    int deviceId,
    const Data *const *weights,
    int count);
#endif

} // namespace fastllm::qwen4
