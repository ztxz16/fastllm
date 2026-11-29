#pragma once
#include "fastllm.h"
#include <memory>

namespace fastllm::ernie55 {
struct PhysicalPage;
using PageHandle = std::shared_ptr<PhysicalPage>;
class GpuPagePool {
public:
    static std::shared_ptr<GpuPagePool> Create(int device, size_t rowBytes);
    virtual ~GpuPagePool() = default;
    virtual int Rows() const = 0;
    virtual PageHandle Acquire() = 0;
};

// A virtually contiguous view keeps the existing prefill and CUDA Graph kernels'
// address arithmetic. Only mapped pages consume device memory.
class PagedRows {
public:
    virtual ~PagedRows() = default;
    static std::unique_ptr<PagedRows> Create(const std::shared_ptr<GpuPagePool> &pool);
    virtual void Reserve(Data &view, int length, int width, int device) = 0;
    virtual void Share(const PageHandle &page) = 0;
    virtual PageHandle Page(size_t index) const = 0;
};
}
