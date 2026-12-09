#pragma once

#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <vector>

namespace fastllm {

bool TryFastllmCudaSm120SmallFp8Linear(const Data &input, Data &weight, const Data &bias,
                                       Data &output, int n, int m, int k);

bool TryFastllmCudaSm120SmallFp8MultiLinear(const Data &input, Data *const *weights,
                                            Data *const *outputs, int count);

bool TryFastllmCudaSm120SmallFp8GdnFusedConvSeq(
    const Data &input, Data *const *weights, Data *const *outputs, int count,
    const Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
    Data &convOutput, const void *indirectSpec, int indirectCount);

} // namespace fastllm
