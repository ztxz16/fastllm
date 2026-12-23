#pragma once

#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <vector>

namespace fastllm {

// Portable SM75+ block-128 FP8_E4M3 W8A16 shared-input multi-linear (2..4 outputs).
// A single output is also supported for the SM75 8 x 2048 x 2048 verification tile.
// Supports both row-major and Marlin-packed block-128 FP8 weights per tensor.
// When count == 4 and aLog/dtBias/fusedGatesDone are provided, optionally fuses
// exact Sigmoid(beta) on output[2] and MambaSoftplus(alpha, aLog, dtBias) on output[3].
bool TryFastllmCudaFp8MultiLinear(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data *aLog = nullptr, const Data *dtBias = nullptr, bool *fusedGatesDone = nullptr);

// Portable SM75+ standalone GDN A/B narrow block-128 FP8 projection merge.
// Supports arbitrary valid rows >= 1 (including CUDA graph capture) and narrow k (e.g. 16, 32),
// with optional fused Sigmoid(beta) and MambaSoftplus(alpha, aLog, dtBias).
bool TryFastllmCudaFp8GdnProjAb(
    const Data &input, Data &betaWeight, Data &alphaWeight,
    Data &betaOut, Data &alphaOut,
    const Data *aLog = nullptr, const Data *dtBias = nullptr, bool *fusedGatesDone = nullptr);

// Portable SM75+ fused GDN 4-way block-128 FP8 input projection + 4-tap causal depthwise conv1d
// + SiLU + history update & speculative rollback capture (direct or indirect deviceSpec).
bool TryFastllmCudaFp8GdnFusedConvSeq(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
    Data &convOutput, const void *indirectSpec = nullptr, int indirectCount = 0);

// Portable SM75+ fused block-128 FP8 HyperConnection Read (optional combine + grouped RMSNorm
// + down + optional inject + up + grouped weighted mix) and Mix (normalized input -> down/inject/up/mix).
bool TryFastllmCudaFp8HyperRead(
    const Data &input, const Data *block, const Data *previousInjection,
    Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
    Data *injection, DataType mixedType, int groups, float eps);

bool TryFastllmCudaFp8HyperMix(
    const Data &normalized, Data &down, Data &up, Data *inject,
    int groups, DataType mixedType, Data &mixed, Data *injection);

// Portable SM75+ fused block-128 FP8 Shared Expert (decode/verify/graph & prefill).
bool TryFastllmCudaFp8SharedExpert(
    const Data &input, Data &gateUpWeight, Data &downWeight, Data &gateWeight,
    Data &gateUp, Data &hidden, Data &gate, Data &output);

bool TryFastllmCudaFp8SharedExpertPrefill(
    const Data &activation, Data &gateUpWeight, Data &downWeight, Data &gateWeight,
    Data &scalarOut, Data &out, bool fuseGateToF32);

// Portable SM75+ general block-128 FP8_E4M3 linear fusions.
bool TryFastllmCudaBlockFp8LinearAdd(
    const Data &input, Data &weight, const Data &bias, Data &output);

bool TryFastllmCudaBlockFp8FloatLinear(
    const Data &input, Data &weight, const Data &bias, Data &output);

bool TryFastllmCudaBlockFp8LinearSwiglu(
    const Data &input, Data &weight, const Data &bias, Data &output);

bool TryFastllmCudaBlockFp8LinearSwigluToFp8(
    const Data &input, Data &weight, void *quantOut, float *scalesOut, Data &workspace);

bool TryFastllmCudaBlockFp8SwigluLinear(
    const Data &input, Data &weight, const Data &bias, Data &output,
    int n, int m, int k, bool addResidual);

bool CanFastllmCudaBlockFp8SwigluLinear(
    const Data &input, const Data &weight, const Data &bias, const Data &output);

bool TryFastllmCudaBlockFp8RMSNormLinear(
    const Data &input, const Data &normWeight, float eps,
    Data *normOutput, Data &weight, const Data &bias,
    Data &output, int n, int m, int k);

bool FastllmCudaBlockFp8RMSNormSmallLinearCanRun(
    const Data &input, const Data &normWeight, const Data &weight,
    const Data &bias, const Data &normOutput, const Data &output);

bool FastllmCudaBlockFp8RMSNormSmallLinear(
    const Data &input, const Data &normWeight, Data &weight,
    const Data &bias, Data &normOutput, Data &output, float eps);

bool TryFastllmCudaBlockFp8GdnOutputGateLinear(
    const Data &headMajorInput, const Data &normWeight,
    const Data &combinedGateInput,
    int batch, int seqLen, int gateOffset, int gateHeads, float eps,
    Data &weight, const Data &bias, Data &output,
    int n, int m, int k, bool addResidual);

} // namespace fastllm
