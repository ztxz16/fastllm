#pragma once

#include "packed-half-weights.h"
#include "../sm75-weight-layout.cuh"

namespace fastllm::qwen4 {
template<bool Pack>
void ReorderProjection(const void *src, void *dst, size_t bytes, int width, cudaStream_t stream);
}
