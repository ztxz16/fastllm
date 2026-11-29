#pragma once
#include "devices/cuda/fastllm-cuda.cuh"

namespace fastllm {
    class CudaDeviceScope {
    public:
        CudaDeviceScope()
            : previousDevice(FastllmCudaGetDevice()), changed(true) {}

        explicit CudaDeviceScope(const std::vector<int> &deviceIds)
            : previousDevice(FastllmCudaGetDevice()), changed(false) {
            if (!deviceIds.empty() && deviceIds[0] != previousDevice) {
                FastllmCudaSetDevice(deviceIds[0]);
                changed = true;
            }
        }

        CudaDeviceScope(const CudaDeviceScope &) = delete;
        CudaDeviceScope &operator=(const CudaDeviceScope &) = delete;

        ~CudaDeviceScope() {
            if (changed) FastllmCudaSetDevice(previousDevice);
        }

    private:
        int previousDevice;
        bool changed;
    };
}
