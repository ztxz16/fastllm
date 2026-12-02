#include "pages.h"
#include "devices/cuda/fastllm-cuda.cuh"
#if defined(__linux__)
#include <cuda.h>
#include "devices/cuda/cudaworkspace.h"
#include <dlfcn.h>
#include <mutex>
#endif

namespace fastllm::ernie55 {
#if defined(__linux__)
namespace {
struct Driver {
    void *library = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
#define ERNIE_VMM(name) decltype(&name) name##Fn = library ? reinterpret_cast<decltype(&name)>(dlsym(library, #name)) : nullptr
    ERNIE_VMM(cuDeviceGetAttribute);
    ERNIE_VMM(cuMemGetAllocationGranularity);
    ERNIE_VMM(cuMemCreate);
    ERNIE_VMM(cuMemRelease);
    ERNIE_VMM(cuMemAddressReserve);
    ERNIE_VMM(cuMemAddressFree);
    ERNIE_VMM(cuMemMap);
    ERNIE_VMM(cuMemUnmap);
    ERNIE_VMM(cuMemSetAccess);
#undef ERNIE_VMM
};
Driver &Api() { static Driver d; return d; }
void Check(CUresult result, const char *op) {
    if (result == CUDA_ERROR_OUT_OF_MEMORY)
        throw CudaWorkspaceExhausted(std::string("ERNIE CUDA KV ") + op + " exhausted device memory");
    if (result != CUDA_SUCCESS) throw std::runtime_error(std::string("ERNIE CUDA KV ") + op + " failed (" + std::to_string(result) + ")");
}
class Pool;
}
struct PhysicalPage {
    std::shared_ptr<Pool> owner;
    CUmemGenericAllocationHandle handle = 0;
    ~PhysicalPage();
};
namespace {
class Pool final : public GpuPagePool, public std::enable_shared_from_this<Pool> {
public:
    CUmemAllocationProp prop{};
    CUmemAccessDesc access{};
    size_t bytes;
    int rows;
    Pool(int device, size_t rowBytes) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t granule;
        Check(Api().cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
        bytes = std::max(granule, 128 * rowBytes);
        if (bytes % granule || bytes % (128 * rowBytes)) throw std::runtime_error("Unsupported ERNIE CUDA KV page geometry");
        rows = bytes / rowBytes;
    }
    int Rows() const override { return rows; }
    size_t PageBytes() const override { return bytes; }
    size_t IdlePages() const override {
        std::lock_guard<std::mutex> lock(mutex);
        return idle.size();
    }
    size_t PhysicalPages() const override {
        std::lock_guard<std::mutex> lock(mutex);
        return physical;
    }
    PageHandle TryAcquire() override {
        auto page = std::make_shared<PhysicalPage>();
        page->owner = shared_from_this();
        std::lock_guard<std::mutex> lock(mutex);
        if (idle.empty()) {
            CUmemGenericAllocationHandle handle = 0;
            const auto rc = Api().cuMemCreateFn(&handle, bytes, &prop, 0);
            if (rc == CUDA_ERROR_OUT_OF_MEMORY) return {};
            Check(rc, "page allocation");
            page->handle = handle;
            ++physical;
        }
        else { page->handle = idle.back(); idle.pop_back(); }
        return page;
    }
    void Recycle(CUmemGenericAllocationHandle handle) {
        std::lock_guard<std::mutex> lock(mutex);
        // One pair per DSA layer suffices to reuse a retired TP request's tail.
        if (idle.size() < 12) idle.push_back(handle);
        else { Api().cuMemReleaseFn(handle); --physical; }
    }
    ~Pool() { for (auto handle : idle) Api().cuMemReleaseFn(handle); }
private:
    size_t physical = 0;
    mutable std::mutex mutex;
    std::vector<CUmemGenericAllocationHandle> idle;
};
class Mapping final : public PagedRows {
    std::shared_ptr<Pool> pool;
    std::shared_ptr<PageBank> bank;
    std::vector<PageHandle> pages;
    std::unique_ptr<Data> shortPage;
    CUdeviceptr base = 0;
    size_t reserved = 0, mapped = 0, shared = 0;
    void Bind(Data &x, void *ptr, int capacity, int length, int width, int device) {
        x.dataType = BFLOAT16;
        x.dataDevice = CUDA;
        x.dataDeviceIds = {device};
        x.cudaDataBorrowed = true;
        x.cudaData = ptr;
        x.expansionDims = {1, capacity, width};
        x.strides = {uint64_t(capacity) * width, uint64_t(width), 1};
        x.expansionSize = uint64_t(capacity) * width;
        x.Resize({1, length, width});
    }
    void Map(CUdeviceptr address, size_t index) {
        Check(Api().cuMemMapFn(address, pool->bytes, 0, pages[index]->handle, 0), "map");
        auto access = pool->access;
        if (index < shared) access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
        auto rc = Api().cuMemSetAccessFn(address, pool->bytes, &access, 1);
        if (rc != CUDA_SUCCESS) Api().cuMemUnmapFn(address, pool->bytes);
        Check(rc, "set access");
    }
    void Release(CUdeviceptr address, size_t count, size_t reservation) {
        for (size_t i = 0; i < count; ++i) Api().cuMemUnmapFn(address + i * pool->bytes, pool->bytes);
        if (address) Api().cuMemAddressFreeFn(address, reservation);
    }
public:
    Mapping(std::shared_ptr<Pool> p, std::shared_ptr<PageBank> b) : pool(std::move(p)), bank(std::move(b)) {}
    int RowsForWidth(int width) const override { return pool->RowsForWidth(width); }
    size_t SharedPages() const override { return shared; }
    ~Mapping() { Release(base, mapped, reserved); }
    void Share(const PageHandle &page) override {
        if (mapped || shortPage || page->owner != pool)
            throw std::logic_error("ERNIE KV prefix must bind before allocating a private tail on its rank");
        pages.push_back(page);
        ++shared;
    }
    PageHandle Page(size_t index) const override { return pages.at(index); }
    void Reserve(Data &x, int length, int width, int device) override {
        const int rowsPerPage = RowsForWidth(width);
        // Short private tails come from the device allocator's reusable blocks.
        // Sub-granule requests therefore need neither a driver mapping nor a full VMM page.
        if (length < rowsPerPage && length <= 128 && !base && pages.empty()) {
            if (!shortPage) {
                shortPage = std::make_unique<Data>(BFLOAT16, std::vector<int>{1, 128, width});
                shortPage->ToDevice(CUDA, {device}, false);
                shortPage->Allocate(false);
                Bind(x, shortPage->cudaData, 128, length, width, device);
            } else x.dims[1] = length;
            return;
        }
        const size_t count = (length + rowsPerPage - 1) / rowsPerPage;
        if (mapped >= count && x.cudaDataBorrowed && x.cudaData == reinterpret_cast<void *>(base)) {
            x.dims[1] = length;
            return;
        }
        const size_t bytes = count * pool->bytes;
        if (reserved < bytes) {
            const size_t next = std::max({bytes, 2 * reserved, 16 * pool->bytes});
            CUdeviceptr addr = 0;
            Check(Api().cuMemAddressReserveFn(&addr, next, 0, 0, 0), "reserve");
            size_t done = 0;
            try {
                for (; done < mapped; ++done) Map(addr + done * pool->bytes, done);
            } catch (...) { Release(addr, done, next); throw; }
            if (mapped) FastllmCudaSyncCurrentThreadStream();
            Release(base, mapped, reserved);
            base = addr;
            reserved = next;
        }
        while (mapped < count) {
            if (pages.size() == mapped) {
                if (bank) {
                    if (bank->empty()) throw std::logic_error("ERNIE admitted KV page reservation exhausted");
                    pages.push_back(std::move(bank->back()));
                    bank->pop_back();
                } else {
                    auto page = pool->TryAcquire();
                    if (!page) throw CudaWorkspaceExhausted("ERNIE CUDA KV page allocation exhausted device memory");
                    pages.push_back(std::move(page));
                }
            }
            Map(base + mapped * pool->bytes, mapped);
            ++mapped;
        }
        auto ptr = reinterpret_cast<void *>(base);
        if (shortPage || (x.cudaData && !x.cudaDataBorrowed)) {
            if (!FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(ptr, x.cudaData, size_t(x.dims[1]) * width * 2))
                throw std::runtime_error("ERNIE paged KV promotion failed");
            FastllmCudaSyncCurrentThreadStream();
            x.FreeSpace();
            shortPage.reset();
        }
        Bind(x, ptr, int(mapped) * rowsPerPage, length, width, device);
    }
};
}
PhysicalPage::~PhysicalPage() { if (handle) owner->Recycle(handle); }
std::shared_ptr<GpuPagePool> GpuPagePool::Create(int device, size_t width) {
    if (HasCudaReservation(device)) return {};
    auto &d = Api();
    int supported = 0;
    if (!d.cuDeviceGetAttributeFn || !d.cuMemGetAllocationGranularityFn || !d.cuMemCreateFn || !d.cuMemReleaseFn ||
        !d.cuMemAddressReserveFn || !d.cuMemAddressFreeFn || !d.cuMemMapFn || !d.cuMemUnmapFn || !d.cuMemSetAccessFn ||
        d.cuDeviceGetAttributeFn(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device) != CUDA_SUCCESS || !supported)
        return {};
    return std::make_shared<Pool>(device, width);
}
std::unique_ptr<PagedRows> PagedRows::Create(const std::shared_ptr<GpuPagePool> &p, std::shared_ptr<PageBank> bank) {
    return std::make_unique<Mapping>(std::static_pointer_cast<Pool>(p), std::move(bank));
}
#else
std::shared_ptr<GpuPagePool> GpuPagePool::Create(int, size_t) { return {}; }
std::unique_ptr<PagedRows> PagedRows::Create(const std::shared_ptr<GpuPagePool> &, std::shared_ptr<PageBank>) { return {}; }
#endif
}
