#pragma once
#include <cuda_runtime.h>

// Callers check for a pending CUDA error before scanning the graph. A driver-loaded
// kernel can replay without a runtime host symbol. Clear just that lookup error
// so the caller can fall back to the original graph.
inline bool FastllmCudaGraphInspectKernel(cudaGraphNode_t node, cudaKernelNodeParams &params) {
    const cudaError_t status = cudaGraphKernelNodeGetParams(node, &params);
    if (status == cudaErrorInvalidDeviceFunction)
        cudaGetLastError();
    return status == cudaSuccess;
}

// CUDA 13 adds an edge metadata argument to the ordinary graph APIs.
inline cudaError_t FastllmCudaGraphNodeGetDependencies(cudaGraphNode_t node,
        cudaGraphNode_t *dependencies, size_t *count) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, dependencies, nullptr, count);
#else
    return cudaGraphNodeGetDependencies(node, dependencies, count);
#endif
}

inline cudaError_t FastllmCudaGraphNodeGetDependentNodes(cudaGraphNode_t node,
        cudaGraphNode_t *dependents, size_t *count) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependentNodes(node, dependents, nullptr, count);
#else
    return cudaGraphNodeGetDependentNodes(node, dependents, count);
#endif
}

inline cudaError_t FastllmCudaGraphAddDependencies(cudaGraph_t graph,
        const cudaGraphNode_t *from, const cudaGraphNode_t *to, size_t count) {
#if CUDART_VERSION >= 13000
    return cudaGraphAddDependencies(graph, from, to, nullptr, count);
#else
    return cudaGraphAddDependencies(graph, from, to, count);
#endif
}
