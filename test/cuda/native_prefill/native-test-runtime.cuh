#pragma once
#include <cuda_runtime.h>

// Standalone CUDA oracles link the production projection code without the model runtime.
extern "C" int FastllmCudaGetLinearExactBatchThreshold() { return 0; }
extern "C" int FastllmCudaRuntimeArch() {
    int device, major, minor;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return 0;
    return major * 10 + minor;
}
extern "C" bool FastllmCudaGraphIsCapturingFast() {
    cudaStreamCaptureStatus status;
    return cudaStreamIsCapturing(cudaStreamPerThread, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}
// These tests run eager kernels and verify fallback during unmanaged capture.
// The full-model tests exercise graph preparation and the managed memory pool.
bool FastllmCudaGraphPreparationActive() { return false; }
extern "C" bool FastllmCudaGraphMemoryPoolActive() { return false; }
extern "C" void *FastllmCudaMalloc(size_t bytes) {
    void *ptr = nullptr;
    return cudaMalloc(&ptr, bytes) == cudaSuccess ? ptr : nullptr;
}
extern "C" void FastllmCudaFree(void *ptr) { cudaFree(ptr); }
extern "C" bool FastllmCudaGetNcclForceSync() { return true; }
extern "C" cudaError_t FastllmCudaCheckedMalloc(void **p, size_t bytes, const char *, int) {
    return cudaMalloc(p, bytes);
}
