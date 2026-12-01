#pragma once
#include <cuda_runtime.h>

namespace fastllm_native_layout {
__host__ __device__ inline size_t ScaleIndex(int row, int group, int groups) {
    return (size_t(row / 128) * (groups / 4) + group / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 +
           group % 4;
}
} // namespace fastllm_native_layout
