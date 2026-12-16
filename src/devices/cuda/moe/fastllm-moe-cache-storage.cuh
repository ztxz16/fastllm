#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace fastllm::cuda {

// Initial mapping, optional startup growth, then virtual aliases of KV blocks.
// Neither growth nor changing ownership moves a pointer held by a graph.
class MoeCacheStorage {
public:
    MoeCacheStorage() = default;
    MoeCacheStorage(const MoeCacheStorage &) = delete;
    MoeCacheStorage &operator=(const MoeCacheStorage &) = delete;

private:
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
    struct Driver {
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#define FASTLLM_MOE_DRIVER(fn) decltype(&fn) fn##Fn = lib ? reinterpret_cast<decltype(&fn)>(dlsym(lib, #fn)) : nullptr
        FASTLLM_MOE_DRIVER(cuMemGetAllocationGranularity);
        FASTLLM_MOE_DRIVER(cuMemAddressReserve);
        FASTLLM_MOE_DRIVER(cuMemAddressFree);
        FASTLLM_MOE_DRIVER(cuMemCreate);
        FASTLLM_MOE_DRIVER(cuMemRelease);
        FASTLLM_MOE_DRIVER(cuMemMap);
        FASTLLM_MOE_DRIVER(cuMemSetAccess);
        FASTLLM_MOE_DRIVER(cuMemUnmap);
#undef FASTLLM_MOE_DRIVER
        bool Available() const {
            return cuMemGetAllocationGranularityFn && cuMemAddressReserveFn && cuMemAddressFreeFn &&
                    cuMemCreateFn && cuMemReleaseFn && cuMemMapFn && cuMemSetAccessFn && cuMemUnmapFn;
        }
    };
    static const Driver &Api() { static Driver driver; return driver; }
    CUmemAllocationProp prop{};
    CUdeviceptr base = 0;
    size_t granule = 0, reserved = 0, initial = 0, extension = 0;

    struct Mapping { size_t offset, bytes; CUmemGenericAllocationHandle handle; };
    std::vector<Mapping> maps;
    bool Map(size_t offset, size_t bytes, CUmemGenericAllocationHandle shared = 0) {
        CUmemGenericAllocationHandle handle = shared;
        const auto &api = Api();
        if (!bytes || offset > reserved || bytes > reserved - offset) return false;
        if (!shared && api.cuMemCreateFn(&handle, bytes, &prop, 0) != CUDA_SUCCESS) return false;
        auto rc = api.cuMemMapFn(base + offset, bytes, 0, handle, 0);
        if (rc != CUDA_SUCCESS && !shared) api.cuMemReleaseFn(handle);
        if (rc != CUDA_SUCCESS) return false;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.cuMemSetAccessFn(base + offset, bytes, &access, 1) == CUDA_SUCCESS) {
            maps.push_back({offset, bytes, shared ? 0 : handle});
            return true;
        }
        api.cuMemUnmapFn(base + offset, bytes);
        if (!shared) api.cuMemReleaseFn(handle);
        return false;
    }
    size_t Round(size_t bytes) const { return ((bytes - 1) / granule + 1) * granule; }
public:
    ~MoeCacheStorage() {
        if (!base) return;
        for (auto &m : maps) {
            Api().cuMemUnmapFn(base + m.offset, m.bytes);
            if (m.handle) Api().cuMemReleaseFn(m.handle);
        }
        Api().cuMemAddressFreeFn(base, reserved);
    }
    uint8_t *Init(int device, size_t bytes, size_t maximum, size_t block = 0) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        const auto &api = Api();
        if (!bytes || bytes > maximum || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || maximum > SIZE_MAX - granule) return nullptr;
        reserved = Round(maximum);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
        initial = Round(bytes);
        block = block ? Round(block) : initial;
        maps.reserve((initial - 1) / block + 2);
        for (size_t offset = 0; offset < initial; offset += block)
            if (!Map(offset, std::min(block, initial - offset))) return nullptr;
        return reinterpret_cast<uint8_t *>(base);
    }
    size_t Committed() const { return initial + extension; }
    size_t AliasCapacity() const { return reserved - Committed(); }
    size_t Mapped() const { return maps.empty() ? 0 : maps.back().offset + maps.back().bytes; }
    void RollbackAliases(size_t end) {
        while (!maps.empty() && !maps.back().handle && maps.back().offset >= end) {
            const auto &m = maps.back();
            Api().cuMemUnmapFn(base + m.offset, m.bytes);
            maps.pop_back();
        }
    }
    bool Alias(const MoeCacheStorage &pool, size_t block) {
        if (block >= pool.maps.size() || pool.prop.location.id != prop.location.id) return false;
        const auto &m = pool.maps[block];
        return m.handle && Map(Mapped(), m.bytes, m.handle);
    }
    size_t BlockBytes() const { return maps.front().bytes; }
    size_t Limit(size_t extra) const {
        return initial + (std::min(extra, reserved - initial) / granule) * granule;
    }
    bool Grow(size_t bytes) {
        if (extension || bytes > reserved || Mapped() != initial) return false;
        if (bytes <= initial) return true;
        if (!Map(initial, Round(bytes) - initial)) return false;
        extension = Round(bytes) - initial;
        return true;
    }
#else
public:
    uint8_t *Init(int, size_t, size_t, size_t = 0) { return nullptr; }
    size_t Committed() const { return 0; }
    size_t AliasCapacity() const { return 0; }
    size_t Mapped() const { return 0; }
    void RollbackAliases(size_t) {}
    size_t BlockBytes() const { return 0; }
    bool Alias(const MoeCacheStorage &, size_t) { return false; }
    size_t Limit(size_t) const { return 0; }
    bool Grow(size_t) { return false; }
#endif
};

} // namespace fastllm::cuda
