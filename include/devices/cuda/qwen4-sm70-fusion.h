#pragma once
#include "fastllm.h"

namespace fastllm::qwen4 {

#if defined(USE_CUDA) && !defined(USE_ROCM)
void ReleaseSm70PackedWeights(Data &owner);
void RetireSm70ScaleTables(uint8_t **gate, uint8_t **down);

// SM70 (Volta) fused 3-kernel MoE for small decode/verify batches (rows <= 8, 256 experts, top 8):
//   1. Fused Tensor Core router GEMM + shared expert gate + softmax/top8 + unique-expert grouping
//   2. Fused grouped skinny NVFP4 W13+SwiGLU + shared expert W13+SwiGLU
//   3. Fused grouped skinny NVFP4 W2 + weighted route reduction + gated shared expert down + add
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

// Check the local or peer HyperMix path before deferring the output projection
// and reduction to the fused residual, normalization and mixing kernel.
bool CanSm70FusedHyperMix(int deviceId, int rows, int hcCount, int hidden, int rank, bool needsPeer);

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
    bool arPrepushed = false);

// Direct 2..4-output SM70 Volta Tensor Core FP16 MultiLinear (writes directly to each output
// tensor without packed intermediate or SplitPackedRows kernel).
bool TrySm70MultiLinear4(
    const Data &input,
    const Data *const *weights,
    Data *const *outputs,
    int count);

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
    int deviceId);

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
    int deviceId);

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
