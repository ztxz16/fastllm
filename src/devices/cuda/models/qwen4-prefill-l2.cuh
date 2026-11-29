// Host-side policy for the FP32 residual stores in Qwen4FactoredPrefillNorm.
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include <set>

namespace fastllm::qwen4 {
namespace {
std::mutex prefillL2Mutex;
std::set<int> prefillL2Devices;

bool L2Supported(cudaError_t status) {
    if (status == cudaSuccess) return true;
    if (status != cudaErrorUnsupportedLimit && status != cudaErrorNotSupported &&
        status != cudaErrorInvalidValue && status != cudaErrorNotPermitted)
        throw std::runtime_error(cudaGetErrorString(status));
    cudaGetLastError();
    return false;
}
}

bool PrefillL2Scope::Acquire(const PrefillL2Policy &choice) {
    std::lock_guard<std::mutex> lock(prefillL2Mutex);
    for (const auto &rank : choice.ranks)
        if (prefillL2Devices.count(rank.device)) return false;
    for (const auto &rank : choice.ranks) prefillL2Devices.insert(rank.device);
    policy = &choice;
    return true;
}

bool PrefillL2Scope::Apply() {
    CudaDeviceScope guard;
    for (const auto &rank : policy->ranks) {
        size_t current = 0;
        if (!L2Supported(cudaSetDevice(rank.device)) ||
            !L2Supported(cudaDeviceGetLimit(&current, cudaLimitPersistingL2CacheSize)) ||
            current != rank.original ||
            !L2Supported(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, rank.candidate))) {
            Restore();
            return false;
        }
        ++changed;
    }
    return true;
}

void PrefillL2Scope::Restore() {
    if (!changed) return;
    CudaDeviceScope guard;
    while (changed) {
        const auto &rank = policy->ranks[--changed];
        cudaError_t status = cudaSetDevice(rank.device);
        if (status == cudaSuccess) status = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, rank.original);
        if (status != cudaSuccess)
            std::fprintf(stderr, "[FastLLM] Cannot restore GPU %d prefill L2 limit: %s\n",
                         rank.device, cudaGetErrorString(status));
    }
}

void PrefillL2Scope::Enter(const PrefillL2Policy &choice) {
    if (Acquire(choice)) Apply();
}

PrefillL2Scope::~PrefillL2Scope() {
    if (!policy) return;
    Restore();
    std::lock_guard<std::mutex> lock(prefillL2Mutex);
    for (const auto &rank : policy->ranks) prefillL2Devices.erase(rank.device);
}

std::shared_ptr<const PrefillL2Policy> TunePrefillL2(const std::vector<int> &devices,
        int rows, int groups, int width, const std::function<double()> &measurePrefillMs) {
    // Match the layout and registration of the kernel carrying the store hint.
    if (devices.empty() || rows < 32 || groups != 4 || width <= 0 || width % 4 || width > 4096)
        return {};
    const size_t bytes = size_t(rows) * groups * width * sizeof(float);
    auto choice = std::make_shared<PrefillL2Policy>();
    choice->rows = rows;
    {
        CudaDeviceScope guard;
        for (int device : devices) {
            int major = 0, minor = 0, maximum = 0;
            size_t original = 0;
            if (!L2Supported(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) ||
                !L2Supported(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) ||
                major != 12 || minor != 0 ||
                !L2Supported(cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxPersistingL2CacheSize, device)) ||
                maximum <= 0 || !L2Supported(cudaSetDevice(device)) ||
                !L2Supported(cudaDeviceGetLimit(&original, cudaLimitPersistingL2CacheSize))) return {};
            const size_t target = std::min(bytes, size_t(maximum));
            if (target <= original) return {};
            choice->ranks.push_back({device, original, target});
        }
    }
    PrefillL2Scope scope;
    if (!scope.Acquire(*choice)) return {};
    measurePrefillMs(); // Prime shape-specific kernels and workspaces before timing.
    const double baseline1 = measurePrefillMs();
    if (!scope.Apply()) return {};
    {
        CudaDeviceScope guard;
        for (auto &rank : choice->ranks) {
            if (!L2Supported(cudaSetDevice(rank.device)) ||
                !L2Supported(cudaDeviceGetLimit(&rank.candidate, cudaLimitPersistingL2CacheSize)) ||
                rank.candidate <= rank.original) return {};
        }
    }
    const double candidate1 = measurePrefillMs();
    const double candidate2 = measurePrefillMs();
    scope.Restore();
    const double baseline2 = measurePrefillMs();
    const bool use = std::max(candidate1, candidate2) < std::min(baseline1, baseline2);
    for (const auto &rank : choice->ranks)
        std::printf("[FastLLM] HC prefill L2 GPU %d, %d rows: default %.1f MiB %.2f/%.2f ms, "
                    "candidate %.1f MiB %.2f/%.2f ms, selected %s.\n", rank.device, rows,
                    rank.original / 1048576., baseline1, baseline2, rank.candidate / 1048576.,
                    candidate1, candidate2, use ? "candidate" : "default");
    return use ? choice : nullptr;
}
}
