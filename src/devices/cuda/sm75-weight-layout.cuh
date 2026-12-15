#pragma once

#include "fastllm-cuda.cuh"
#include <mutex>
#include <unordered_map>

namespace fastllm::sm75 {

// Only metadata lives here. CUDA addresses can be recycled across model loads.
// Retire the entry together with the owning allocation, including on device moves.
enum class Layout { Plain, Dense, HcDown, HcUp, ExpertGateUp, ExpertDown, Fp8Projection };
struct LayoutRegistry {
    std::mutex mutex;
    std::unordered_map<const void *, Layout> packed;
};

inline LayoutRegistry &Layouts() {
    // Model destructors can retire allocations during static teardown.
    static auto *registry = new LayoutRegistry;
    return *registry;
}

// A transfer can start with a different device current on this thread.
inline Layout StoredLayout(const void *ptr) {
    if (!ptr) return Layout::Plain;
    auto &r = Layouts();
    std::lock_guard<std::mutex> lock(r.mutex);
    auto it = r.packed.find(ptr);
    return it == r.packed.end() ? Layout::Plain : it->second;
}

inline Layout WeightLayout(const void *ptr) {
    return FastllmCudaRuntimeArch() == 75 ? StoredLayout(ptr) : Layout::Plain;
}

inline void ReleaseWeight(const void *ptr) {
    auto &r = Layouts();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.packed.erase(ptr);
}

template<auto Kernel, bool CarveMaxShared = false>
inline bool LinearReady() {
    if (FastllmCudaRuntimeArch() != 75) return false;
    static thread_local int cachedDevice = -1;
    static thread_local bool ready = false;
    const int device = FastllmCudaGetDevice();
    if (device != cachedDevice) {
        cudaFuncAttributes attr{};
        int sms = 0;
        ready = cudaFuncGetAttributes(&attr, Kernel) == cudaSuccess &&
                attr.binaryVersion >= 75 && attr.ptxVersion >= 75 &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms >= 16;
        if (!ready) (void)cudaGetLastError();
        if (ready && CarveMaxShared)
            (void)cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cachedDevice = device;
    }
    return ready;
}

} // namespace fastllm::sm75
