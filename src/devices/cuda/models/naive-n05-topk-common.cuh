#pragma once
#include <cuda_runtime.h>

namespace naive_topk {
constexpr int kTopK = 2048;

// Canonicalize signed zero while retaining the existing Inf/NaN bit ordering.
__device__ inline unsigned OrderedScoreBits(float score) {
    unsigned bits = score == 0.0f ? 0u : __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ inline unsigned long long TopKOrder(unsigned scoreBits, int index) {
    return ((unsigned long long)scoreBits << 32) | (0xffffffffu - (unsigned)index);
}
} // namespace naive_topk
