#pragma once

#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"

namespace fastllm {
class Data;
namespace cuda::nvfp4_tma_moe {
bool TryPackedPrefill(const Data &input, const Data &ids, const Data &scores, const Data &shared,
                      const Data *gate, Data **weights, int count, Data &output, Data &workspace);
bool ExecutePackedPrefill(const PrefillParams &p, const uint8_t *const *gate, const uint8_t *const *down,
                          Data &workspace);
}
}
