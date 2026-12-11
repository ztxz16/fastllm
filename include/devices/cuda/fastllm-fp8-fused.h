#pragma once

#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <vector>

namespace fastllm {

// Portable SM75+ general block-128 FP8_E4M3 linear fusions.
bool TryFastllmCudaBlockFp8LinearAdd(
    const Data &input, Data &weight, const Data &bias, Data &output);

bool TryFastllmCudaBlockFp8FloatLinear(
    const Data &input, Data &weight, const Data &bias, Data &output);

bool TryFastllmCudaBlockFp8LinearSwiglu(
    const Data &input, Data &weight, const Data &bias, Data &output);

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
