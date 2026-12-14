#pragma once

#include "fastllm-cuda.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace fastllm {

// Local to one Linear invocation. A bias-free projection must not allocate
// anything, even when its weight is unpacked for the first time in capture.
class CudaLinearBias {
    struct PoolFree {
        void operator()(void *ptr) const { FastllmCudaFree(ptr); }
    };
    std::unique_ptr<void, PoolFree> staged, converted;

    static void Check(cudaError_t status) {
        if (status != cudaSuccess) {
            checkCudaErrors("CUDA Linear bias preparation failed", status);
            throw std::runtime_error("CUDA Linear bias preparation failed");
        }
    }

public:
    template<class T>
    T *Get(Data &weight, const Data &bias, int k) {
        if (bias.dims.empty() || k <= 0) return nullptr;

        // FP16 and BF16 are different encodings, including for the same GGUF
        // matrix. Keep the existing dense Linear cache slots separate.
        constexpr bool fp16 = std::is_same_v<T, half>;
        constexpr size_t slot = fp16 ? 0 : 1;
        auto &cache = fp16 ? weight.extraCudaHalfData : weight.extraCudaData;
        if constexpr (!std::is_same_v<T, float>) {
            if (cache.size() > slot && cache[slot]) return static_cast<T *>(cache[slot]);
        }

        float *src = static_cast<float *>(bias.cudaData);
        if (bias.dataDevice != CUDA) {
            if (FastllmCudaGraphIsCapturing())
                throw std::runtime_error("CUDA graph requires a device-resident Linear bias");
            staged.reset(FastllmCudaPrepareInput(bias));
            src = static_cast<float *>(staged.get());
        } else if (!bias.dataDeviceIds.empty() && bias.dataDeviceIds.front() != FastllmCudaGetDevice()) {
            staged.reset(FastllmCudaMalloc(k * sizeof(float)));
            if (!staged) throw std::bad_alloc();
            Check(cudaMemcpyAsync(staged.get(), src, k * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            src = static_cast<float *>(staged.get());
        }
        if (!src) throw std::runtime_error("Missing CUDA Linear bias data");

        if constexpr (std::is_same_v<T, float>) {
            return src;
        } else {
            // Graph-pinned pool storage cannot escape into the weight cache.
            const bool temporary = weight.isFake || FastllmCudaGraphIsCapturing();
            T *dst = nullptr;
            if (temporary) {
                converted.reset(FastllmCudaMalloc(k * sizeof(T)));
                if (!converted) throw std::bad_alloc();
                dst = static_cast<T *>(converted.get());
            } else {
                if (cache.size() <= slot) cache.resize(slot + 1, nullptr);
                Check(cudaMalloc(&dst, k * sizeof(T)));
            }
            const int threads = std::min(k, 256);
            const int blocks = (k - 1) / threads + 1;
            if constexpr (fp16)
                FastllmCudaFloat2HalfKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(src, dst, k);
            else
                FastllmCudaFloat2Bf16Kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(src, dst, k);
            const auto status = cudaGetLastError();
            if (!temporary && status != cudaSuccess) cudaFree(dst);
            Check(status);
            if (!temporary) cache[slot] = dst;
            return dst;
        }
    }
};

} // namespace fastllm
