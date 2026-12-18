#pragma once

#include "devices/cuda/fastllm-cuda-mapped-host.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastllm::mistral5 {

constexpr int Vocab = 262144;

inline void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

inline void require(bool value, const std::string &message) {
    if (!value) throw std::runtime_error("Mistral5 Nano: " + message);
}

class DeviceGuard {
    int original;
public:
    explicit DeviceGuard(int device) {
        check(cudaGetDevice(&original));
        check(cudaSetDevice(device));
    }
    ~DeviceGuard() { cudaSetDevice(original); }
};

struct Storage {
    std::vector<void *> allocations;
    std::vector<std::unique_ptr<cuda::MappedHostBuffer>> mapped;
    size_t bytes = 0, hostBytes = 0;

    cuda::MappedHostBuffer &host(size_t n) {
        mapped.emplace_back(new cuda::MappedHostBuffer);
        check(mapped.back()->Allocate(n));
        hostBytes += n;
        return *mapped.back();
    }

    template<class T>
    T *make(size_t count) {
        allocations.push_back(nullptr);
        check(cudaMalloc(&allocations.back(), count * sizeof(T)));
        bytes += count * sizeof(T);
        return static_cast<T *>(allocations.back());
    }

    Storage() = default;
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    void clear() {
        for (auto p : allocations) cudaFree(p);
        allocations.clear();
        mapped.clear();
    }
    ~Storage() { clear(); }
};

} // namespace fastllm::mistral5
