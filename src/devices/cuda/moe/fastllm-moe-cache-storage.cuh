#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace fastllm::cuda {

// One initial mapping and one optional extension. Reserving virtual address
// space does not allocate expert payload. An unsuccessful extension leaves
// the original cache intact, including all warmed slot addresses.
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

    bool Map(size_t offset, size_t bytes) {
        CUmemGenericAllocationHandle handle;
        const auto &api = Api();
        if (!bytes || api.cuMemCreateFn(&handle, bytes, &prop, 0) != CUDA_SUCCESS) return false;
        auto rc = api.cuMemMapFn(base + offset, bytes, 0, handle, 0);
        api.cuMemReleaseFn(handle);
        if (rc != CUDA_SUCCESS) return false;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.cuMemSetAccessFn(base + offset, bytes, &access, 1) == CUDA_SUCCESS) return true;
        api.cuMemUnmapFn(base + offset, bytes);
        return false;
    }
    size_t Round(size_t bytes) const { return ((bytes - 1) / granule + 1) * granule; }
public:
    ~MoeCacheStorage() {
        if (!base) return;
        if (extension) Api().cuMemUnmapFn(base + initial, extension);
        if (initial) Api().cuMemUnmapFn(base, initial);
        Api().cuMemAddressFreeFn(base, reserved);
    }
    uint8_t *Init(int device, size_t bytes, size_t maximum) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        const auto &api = Api();
        if (!bytes || bytes >= maximum || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || maximum > SIZE_MAX - granule) return nullptr;
        reserved = Round(maximum);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
        if (!Map(0, Round(bytes))) return nullptr;
        initial = Round(bytes);
        return reinterpret_cast<uint8_t *>(base);
    }
    size_t Limit(size_t extra) const {
        return initial + (std::min(extra, reserved - initial) / granule) * granule;
    }
    bool Grow(size_t bytes) {
        if (extension || bytes > reserved) return false;
        if (bytes <= initial) return true;
        if (!Map(initial, Round(bytes) - initial)) return false;
        extension = Round(bytes) - initial;
        return true;
    }
#else
public:
    uint8_t *Init(int, size_t, size_t) { return nullptr; }
    size_t Limit(size_t) const { return 0; }
    bool Grow(size_t) { return false; }
#endif
};

} // namespace fastllm::cuda
