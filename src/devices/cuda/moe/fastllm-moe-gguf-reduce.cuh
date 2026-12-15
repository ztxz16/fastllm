#pragma once

#include "fastllm-moe-gguf-soa-layout.cuh"

namespace fastllm_moe_soa_sm75 {

// Each route has eight disjoint FP32 slices. Keep both reductions in the
// original order: slices within a route, then routes after the shared expert.
struct SliceInput {
    const uint8_t *const *table;
    const int32_t *indices;
    const float *partials;
    float *output;

    __device__ __forceinline__ float routeSum(int slot, int col) const {
        const int expert = indices[slot];
        float value = 0.0f;
        if (unsigned(expert) < kMaxExperts && table[2 * expert] && table[2 * expert + 1]) {
#pragma unroll
            for (int slice = 0; slice < 8; ++slice)
                value += partials[(slot * 8 + slice) * kDModel + col];
        }
        return value;
    }

    __device__ __forceinline__ float finish(int idx, const float sums[8][32], int lane) const {
        float total = output[idx];
#pragma unroll
        for (int r = 0; r < 8; ++r) total += sums[r][lane];
        output[idx] = total;
        return total;
    }
};

#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
struct CapturedReduction {
    cudaGraphNode_t node;
    SliceInput input;

    bool match(const void *block, int rows);
    bool read(cudaGraphNode_t candidate, const void *block, int rows);

    template <class Kernel, class... Args>
    bool replace(Kernel kernel, dim3 grid, dim3 threads, Args... args) const {
        void *params[] = {&args...};
        cudaKernelNodeParams p{};
        p.func = reinterpret_cast<void *>(kernel);
        p.gridDim = grid;
        p.blockDim = threads;
        p.kernelParams = params;
        return cudaGraphKernelNodeSetParams(node, &p) == cudaSuccess;
    }
};

// The two returned clones are owned by the graph composer.
bool FuseDraftBoundary(cudaGraph_t experts, cudaGraph_t tail, cudaGraph_t &first, cudaGraph_t &second);
#endif

} // namespace fastllm_moe_soa_sm75
