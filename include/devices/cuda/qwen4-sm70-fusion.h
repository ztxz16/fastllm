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
#endif

} // namespace fastllm::qwen4
