#pragma once
#include "fastllm.h"
#include <memory>

namespace fastllm::ernie55 {
struct PhysicalPage;
using PageHandle = std::shared_ptr<PhysicalPage>;
using PageBank = std::vector<PageHandle>;
class GpuPagePool {
public:
    static std::shared_ptr<GpuPagePool> Create(int device, size_t rowBytes);
    virtual ~GpuPagePool() = default;
    virtual int Rows() const = 0;
    virtual size_t PageBytes() const = 0;
    int RowsForWidth(int width) const { return PageBytes() / (width * sizeof(uint16_t)); }
    virtual size_t IdlePages() const = 0;
    virtual size_t PhysicalPages() const = 0;
    virtual PageHandle TryAcquire() = 0;
};

// A virtually contiguous view keeps the existing prefill and CUDA Graph kernels'
// address arithmetic. Only mapped pages consume device memory.
class PagedRows {
public:
    virtual ~PagedRows() = default;
    static std::unique_ptr<PagedRows> Create(const std::shared_ptr<GpuPagePool> &pool, std::shared_ptr<PageBank> bank = {});
    virtual int RowsForWidth(int width) const = 0;
    virtual size_t SharedPages() const = 0;
    virtual void Reserve(Data &view, int length, int width, int device) = 0;
    virtual void Share(const PageHandle &page) = 0;
    virtual PageHandle Page(size_t index) const = 0;
};
}
