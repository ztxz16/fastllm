#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

namespace fastllm::mistral5::cuda {

// Both allocation paths must expose one contiguous address range to CUDA.
class MappedHostBuffer {
    void *host_ = nullptr, *device_ = nullptr;
    size_t mappedBytes_ = 0, size_ = 0;
    std::vector<void *> registrations_;
    cudaError_t allocatePinned(size_t bytes);
public:
    MappedHostBuffer() = default;
    MappedHostBuffer(const MappedHostBuffer &) = delete;
    MappedHostBuffer &operator=(const MappedHostBuffer &) = delete;
    ~MappedHostBuffer() { Reset(); }
    void *Host() const { return host_; }
    void *Device() const { return device_; }
    size_t Size() const { return size_; }
    void Reset();
    cudaError_t Allocate(size_t bytes, int fd = -1, size_t fileOffset = 0, bool defer = false);
    cudaError_t Register(size_t limit = size_t(256) << 20);
};

} // namespace fastllm::mistral5::cuda
