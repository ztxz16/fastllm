#include <linux/mempolicy.h>
#include "exl3.h"
#include "utils/bfloat16_silu.h"
//
// Created by huangyuyang on 10/15/24.
//

#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

#include "devices/numas/numasdevice.h"
#include "moeexpertpartition.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cpu/alivethreadpool.h"
#include "persistent_worker_group.h"
#include "utils/hostbufferreclaim.h"
#include "utils/hybrid_moe.h"
#include "devices/moe_prefill_policy.h"
#include "utils/autotune.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <array>
#include <algorithm>
#include <atomic>
#include <thread>
#include <mutex>
#include <memory>
#include <unordered_map>
#include <chrono>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#include <cfloat>
#include <climits>
#include <cmath>
#include <map>
#include <set>
#include <numeric>
#include <fstream>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#ifdef __aarch64__
#include <arm_neon.h>
#include "armMath.h"
#endif

#include "utils.h"
#include "computeutils.h"
#include "numas.h"
#include "mxfp4gemv.h"
#include "gguf.h"
#include "ggml-iq-batch.h"

#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#ifndef USE_ROCM
#include "../cuda/gguf_mmq/fastllm-gguf-moe-glm5.h"
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-moe-prefetch.h"
#endif
#endif

namespace fastllm {
    static thread_local bool hostMoeUnbound = false;
    HostMoePlacementScope::HostMoePlacementScope(bool unbound)
        : previous(hostMoeUnbound) { hostMoeUnbound = unbound; }
    HostMoePlacementScope::HostMoePlacementScope(const Data *weight)
        : HostMoePlacementScope(weight && weight->hostMoeUnbound) {}
    HostMoePlacementScope::~HostMoePlacementScope() { hostMoeUnbound = previous; }
    bool HostMoeIsUnbound() { return hostMoeUnbound; }

    static std::atomic<bool> numaPoolConfigured{false};
#ifdef __linux__
    static cpu_set_t hostMoeWorkerAffinity;
    static bool hostMoeWorkerAffinityValid = false;
#endif
    static AliveThreadPool *GetHostMoePool() {
        // CPU-only execution can share the normal, unbound workers. Creating
        // a second spinning pool would compete with activation/routing work.
        if (!HostMoeIsUnbound() || !numaPoolConfigured.load(std::memory_order_acquire))
            return GetAlivePool();
        // A process that also uses NUMA must never borrow its bound workers.
        // Retain a separate pool only for that mixed-placement case.
        static std::mutex mutex;
        static AliveThreadPool *pool = nullptr;
        std::lock_guard<std::mutex> lock(mutex);
        const int threads = std::max(1, GetAlivePool()->curActivateThreadInterval.second);
        if (!pool) pool = new AliveThreadPool(0);
        const int previousThreads = pool->threads.size();
        pool->ResizeThreads(threads);
#ifdef __linux__
        // A graph mailbox may create this pool from a coordinator pinned to
        // one CPU. Compute workers must retain the process CPU allowance,
        // including an outer taskset/numactl mask, rather than inherit that
        // temporary coordinator affinity.
        if (hostMoeWorkerAffinityValid) {
            for (int i = previousThreads; i < threads; ++i)
                pthread_setaffinity_np(pool->threads[i]->native_handle(),
                    sizeof(hostMoeWorkerAffinity), &hostMoeWorkerAffinity);
        }
#endif
        return pool;
    }

    extern CPUInstructInfo *GetCPUInstructInfo();
    extern bool LinearBFloat16Float16Decode_AVX512F_Kernel(
        uint16_t *inputData, uint16_t *weightData,
        float *biasData, float *outputData,
        int n, int m, int k, int st, int end);

    static double NumasProfileNowMs() {
        using Clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
    }

    static void CopyTensorToCPU(const Data &src, Data &dst, const char *name) {
        dst.dataType = src.dataType;
        dst.Resize(src.dims);
        dst.Allocate(false);

        if (src.dataDevice == DataDevice::CPU && src.cpuData != nullptr) {
            memcpy(dst.cpuData, src.cpuData, src.GetBytes());
            return;
        }

#ifdef USE_CUDA
        const Data *cudaSrc = &src;
        int deviceId = src.dataDeviceIds.empty() ? FastllmCudaGetDevice() : src.dataDeviceIds[0];
        if (src.multiDeviceData && !src.multiDeviceDatas.empty()) {
            auto it = src.multiDeviceDatas.begin();
            if (it->second != nullptr) {
                deviceId = it->first;
                cudaSrc = it->second;
            }
        }
        if (cudaSrc != nullptr && cudaSrc->cudaData != nullptr) {
            FastllmCudaSetDevice(deviceId);
            FastllmCudaCopyFromDeviceToHost(dst.cpuData, cudaSrc->cudaData, dst.GetBytes());
            return;
        }
#endif

        ErrorInFastLLM(std::string("NumasMergeMOE: tensor ") + name + " has no readable CPU/CUDA data.\n");
    }

    static Data *GetCpuTensor(Data &src, Data &scratch, const char *name) {
        if (src.dataDevice == DataDevice::CPU && src.cpuData != nullptr) {
            return &src;
        }
        CopyTensorToCPU(src, scratch, name);
        return &scratch;
    }

#ifdef USE_CUDA
    struct NumasMoeCudaInputReplica {
        int deviceId = -1;
        void *cudaData = nullptr;
    };

    static int GetNumasMoePreferredCudaDevice(const Data &input) {
        if (input.cudaData != nullptr) {
            int deviceId = GetPointerDeviceId(input.cudaData);
            if (deviceId >= 0) {
                return deviceId;
            }
        }
        if (!input.dataDeviceIds.empty() && input.dataDeviceIds[0] >= 0) {
            return input.dataDeviceIds[0];
        }
        return -1;
    }

    static void SortNumasMoeCudaInputReplicas(
            std::vector<NumasMoeCudaInputReplica> &replicas,
            int preferredDevice) {
        std::sort(
            replicas.begin(), replicas.end(),
            [preferredDevice](const NumasMoeCudaInputReplica &a,
                              const NumasMoeCudaInputReplica &b) {
                const bool aPreferred = a.deviceId == preferredDevice;
                const bool bPreferred = b.deviceId == preferredDevice;
                if (aPreferred != bPreferred) {
                    return aPreferred;
                }
                return a.deviceId < b.deviceId;
            });
    }

    static thread_local int numasMoePipelineWorkspace = -1;
    static thread_local std::unique_lock<std::mutex> *numasMoePipelineCpuLock = nullptr;

    NumasMoePipelineScope::NumasMoePipelineScope(
            int workspace, std::unique_lock<std::mutex> *cpuLock)
        : previousWorkspace(numasMoePipelineWorkspace), previousLock(numasMoePipelineCpuLock) {
        numasMoePipelineWorkspace = cpuLock ? workspace : -1;
        numasMoePipelineCpuLock = cpuLock;
    }

    NumasMoePipelineScope::~NumasMoePipelineScope() {
        numasMoePipelineWorkspace = previousWorkspace;
        numasMoePipelineCpuLock = previousLock;
    }

    static void LockNumasMoePipelineCpu() {
        if (numasMoePipelineCpuLock && numasMoePipelineCpuLock->mutex() &&
            !numasMoePipelineCpuLock->owns_lock()) numasMoePipelineCpuLock->lock();
    }

    static thread_local const std::vector<int> *numasMoeCudaAssistDevices = nullptr;

    NumasMoeCudaAssistScope::NumasMoeCudaAssistScope(const std::vector<int> *devices)
        : previous(numasMoeCudaAssistDevices) {
        numasMoeCudaAssistDevices = devices;
    }

    NumasMoeCudaAssistScope::~NumasMoeCudaAssistScope() {
        numasMoeCudaAssistDevices = previous;
    }

    static std::vector<int> GetNumasMoeCudaAssistDevices() {
        if (numasMoeCudaAssistDevices) return *numasMoeCudaAssistDevices;
        std::vector<int> devices;
        std::set<int> seen;
        auto appendDevice = [&](int device) {
            // ParseDeviceIds uses 99999 as the CPU sentinel in mixed specs.
            if (device >= 0 && device != 99999 && seen.insert(device).second) {
                devices.push_back(device);
            }
        };

        // Preserve the established tensor-parallel path.
        std::vector<int> tpDevices;
        std::map<int, int> tpRatios;
        FastllmGetMulticudaDeviceAndRatio(tpDevices, tpRatios, true);
        for (int device : tpDevices) {
            appendDevice(device);
        }

        // A serial CUDA device map (for example cudapp=2, expanded to
        // {'cuda:0': 1, 'cuda:1': 1}) does not populate MultiCUDA's rank set.
        // NUMA GPU-prefill can nevertheless use every CUDA device as an
        // independent expert worker because expert weights are streamed from
        // host memory rather than tensor-parallel shards.
        for (const auto &entry : GetDeviceMap()) {
            if (entry.second <= 0) {
                continue;
            }
            std::string deviceSpec = entry.first;
            std::transform(
                deviceSpec.begin(), deviceSpec.end(), deviceSpec.begin(),
                [](unsigned char c) { return (char)std::tolower(c); });
            if (deviceSpec == "cuda") {
                appendDevice(0);
                continue;
            }
            if (deviceSpec.rfind("cuda:", 0) != 0) {
                continue;
            }
            std::map<int, int> ratios;
            for (int device : ParseDeviceIds(entry.first, "cuda", ratios)) {
                appendDevice(device);
            }
        }

        // Extra MoE-assist GPUs.  The list above only ever contains the GPUs
        // that hold dense layers, so a machine whose model fits on cuda:0
        // leaves every other GPU idle during prefill even though routed
        // experts are streamed from host memory and need no tensor-parallel
        // shard.  FT_MOE_ASSIST_DEVICES=0,1 lets a deployment hand those GPUs
        // to the expert stream; each one adds its own PCIe link, which is the
        // actual limit for a chunk that has to pull every expert once.
        static const std::vector<int> extraDevices = []() {
            std::vector<int> parsed;
            const char *env = std::getenv("FT_MOE_ASSIST_DEVICES");
            if (env == nullptr) {
                return parsed;
            }
            std::string spec(env);
            std::string token;
            for (size_t i = 0; i <= spec.size(); i++) {
                if (i == spec.size() || spec[i] == ',' || spec[i] == ' ') {
                    if (!token.empty()) {
                        parsed.push_back(atoi(token.c_str()));
                        token.clear();
                    }
                    continue;
                }
                token.push_back(spec[i]);
            }
            return parsed;
        }();
        for (int device : extraDevices) {
            appendDevice(device);
        }

        std::sort(devices.begin(), devices.end());
        return devices;
    }

    static std::vector<NumasMoeCudaInputReplica>
    GetNumasMoeCudaInputReplicas(const Data &input) {
        std::vector<NumasMoeCudaInputReplica> replicas;
        if (input.multiDeviceData && input.IsTensorParallelReplicated()) {
            for (const auto &it : input.multiDeviceDatas) {
                const Data *local = it.second;
                if (local == nullptr || local->cudaData == nullptr ||
                    local->dataType != input.dataType ||
                    local->dims != input.dims ||
                    GetPointerDeviceId(local->cudaData) != it.first) {
                    continue;
                }
                replicas.push_back({it.first, local->cudaData});
            }
        }
        if (replicas.empty() && input.cudaData != nullptr) {
            int deviceId = GetPointerDeviceId(input.cudaData);
            if (deviceId < 0 && !input.dataDeviceIds.empty()) {
                deviceId = input.dataDeviceIds[0];
            }
            if (deviceId >= 0) {
                replicas.push_back({deviceId, input.cudaData});
            }
        }
        SortNumasMoeCudaInputReplicas(
            replicas, GetNumasMoePreferredCudaDevice(input));
        return replicas;
    }
#endif

    class MoeEnvConfig {
    public:
        static MoeEnvConfig& GetInstance() {
            static MoeEnvConfig instance;
            return instance;
        }

        int GetExpertLimit() const { return expertLimit; }
        bool HasExpertLimitOverride() const { return hasExpertLimitOverride; }
        bool GetGpuPrefill() const { return gpuPrefill; }
        bool GetPinnedWeight() const { return pinnedWeight; }

    private:
        MoeEnvConfig() {
            expertLimit = 128;
            hasExpertLimitOverride = false;
            gpuPrefill = true;
            pinnedWeight = true;

            const char *expertLimitEnv = std::getenv("FT_EXPERT_LIMIT");
            if (expertLimitEnv != nullptr) {
                expertLimit = std::atoi(expertLimitEnv);
                hasExpertLimitOverride = true;
            }

            const char *gpuPrefillEnv = std::getenv("FT_GPU_PREFILL");
            if (gpuPrefillEnv != nullptr) {
                std::string val(gpuPrefillEnv);
                std::transform(val.begin(), val.end(), val.begin(), ::tolower);
                if (val == "0" || val == "false" || val == "off") {
                    gpuPrefill = false;
                }
            }

            const char *pinnedWeightEnv = std::getenv("FT_PINNED_WEIGHT");
            if (pinnedWeightEnv != nullptr) {
                std::string val(pinnedWeightEnv);
                std::transform(val.begin(), val.end(), val.begin(), ::tolower);
                if (val == "0" || val == "false" || val == "off") {
                    pinnedWeight = false;
                }
            }

            if (gpuPrefill) {
                printf("Activate GPU Prefill\n");
            } else {
                printf("Disable GPU Prefill\n");
            }
            if (pinnedWeight) {
                printf("Activate Pinned Weight\n");
            }
        }

        MoeEnvConfig(const MoeEnvConfig&) = delete;
        MoeEnvConfig& operator=(const MoeEnvConfig&) = delete;

        int expertLimit;
        bool hasExpertLimitOverride;
        bool gpuPrefill;
        bool pinnedWeight;
    };

    // 普通/GLM/V4.1 GGUF 和 GLM 紧凑 NVFP4 prefill 默认使用实测反馈。
    // 以下开关为其他格式启用相同策略。
    //   FT_MOE_ASSIST_BALANCE=1  按各卡实测的每专家耗时分配 GPU 专家，而不是
    //                            固定按 route 数均分。
    //   FT_EXPERT_LIMIT_AUTO=1   用真实层反馈出的 CPU/GPU 速度算 expertLimit，
    //                            取代单专家合成 benchmark 的估计。
    struct NumasMoeAssistConfig {
        bool balance = false;
        bool autoExpertLimit = false;
    };

    static const NumasMoeAssistConfig &GetNumasMoeAssistConfig() {
        static const NumasMoeAssistConfig config = []() {
            auto readBool = [](const char *name) {
                const char *value = std::getenv(name);
                if (value == nullptr || value[0] == '\0') {
                    return false;
                }
                std::string lowered(value);
                std::transform(
                    lowered.begin(), lowered.end(), lowered.begin(),
                    [](unsigned char c) { return (char)std::tolower(c); });
                return lowered != "0" && lowered != "false" &&
                       lowered != "off" && lowered != "no";
            };
            NumasMoeAssistConfig parsed;
            parsed.balance = readBool("FT_MOE_ASSIST_BALANCE");
            parsed.autoExpertLimit = readBool("FT_EXPERT_LIMIT_AUTO");
            if (parsed.autoExpertLimit) {
                printf("Activate NUMA MoE measured expertLimit\n");
            }
            if (parsed.balance) {
                printf("Activate NUMA MoE assist bandwidth balance\n");
            }
            return parsed;
        }();
        return config;
    }

    // 自举用的「探针」阈值：让最小的 probeExperts 个活跃专家落到 CPU 上，
    // 其余全部上 GPU。代价有界（这几个专家本来 route 就最少），一层就能同时
    // 拿到 CPU 与 GPU 的耗时样本，不需要跑合成 benchmark。
    static int ComputeNumasMoeProbeExpertLimit(
            const std::vector<std::vector<std::pair<int, float> > >
                &expertTasks,
            Data **weights, int weightsBatch, int probeExperts,
            const std::vector<bool> &residents) {
        std::vector<int> sizes;
        for (int e = 0; e < (int)expertTasks.size(); e++) {
            if (e * 2 >= weightsBatch || weights[e * 2] == nullptr ||
                expertTasks[e].empty() || residents[e]) {
                continue;
            }
            sizes.push_back((int)expertTasks[e].size());
        }
        if ((int)sizes.size() <= probeExperts) {
            return 1;
        }
        std::sort(sizes.begin(), sizes.end());
        // +1 保证即使有并列也至少有一个专家落到 CPU 上，否则永远拿不到样本。
        return sizes[probeExperts - 1] + 1;
    }

    // 每张卡跑一个 GPU 专家的实测耗时（毫秒，EMA）。assist 卡与承载稠密层的卡
    // 共享同一条主存通路，实际吞吐不一定相同，按 route 数均分会让快卡空等慢卡。
    // 这里用真实层的耗时反馈，不做额外的合成 benchmark。
    class NumasMoeDeviceSpeedTracker {
        std::vector<int> tuningKey;
    public:
        static NumasMoeDeviceSpeedTracker &GetInstance(const std::vector<int> &key) {
            static std::mutex registryMutex;
            static std::map<std::vector<int>, std::unique_ptr<NumasMoeDeviceSpeedTracker>> profiles;
            std::lock_guard<std::mutex> guard(registryMutex);
            auto &profile = profiles[key];
            if (!profile) {
                profile.reset(new NumasMoeDeviceSpeedTracker());
                profile->tuningKey = key;
            }
            return *profile;
        }

        void RecordGpu(int device, int expertCount, double elapsedMs) {
            if (AutotuneRecording()) RecordAutotuneSample("numa_gpu", tuningKey, expertCount, elapsedMs, device);
            if (device < 0 || expertCount <= 0 || !std::isfinite(elapsedMs) || elapsedMs <= 0.0) {
                return;
            }
            const double sample = elapsedMs / expertCount;
            std::lock_guard<std::mutex> guard(locker);
            auto it = msPerExpert.find(device);
            if (it == msPerExpert.end()) {
                msPerExpert[device] = sample;
            } else {
                it->second = it->second * 0.7 + sample * 0.3;
            }
            gpuSamples[device]++;
        }

        // 没有样本时返回 0，调用方退回均分。
        double GetMsPerExpert(int device) {
            std::lock_guard<std::mutex> guard(locker);
            auto it = msPerExpert.find(device);
            return it == msPerExpert.end() ? 0.0 : it->second;
        }

        void RecordCpu(size_t routes, double elapsedMs) {
            if (routes == 0 || !std::isfinite(elapsedMs) || elapsedMs <= 0.0) {
                return;
            }
            const double sample = elapsedMs / (double)routes;
            std::lock_guard<std::mutex> guard(locker);
            cpuProbe.ObserveCpu(sample, cpuMsPerRoute);
            cpuMsPerRoute = cpuMsPerRoute <= 0.0 ? sample :
                cpuMsPerRoute * 0.7 + sample * 0.3;
            cpuSamples++;
        }

        std::vector<int> SelectCpuProbe(
                const std::vector<std::vector<std::pair<int, float>>> &expertTasks,
                Data **weights, int weightsBatch, const std::vector<bool> &residents,
                int measuredLimit) {
            std::vector<MoePrefillExpertCost> costs(expertTasks.size(), {0, false});
            for (int e = 0; e < int(expertTasks.size()); ++e)
                if (e * 2 < weightsBatch && weights[e * 2])
                    costs[e] = {int(expertTasks[e].size()), residents[e]};
            std::lock_guard<std::mutex> guard(locker);
            return cpuProbe.Select(costs, measuredLimit);
        }

        // 用真实层反馈出来的两个系数直接算 makespan 最优的 expertLimit。
        // 与合成 benchmark 的区别：per-expert 的 GPU 耗时来自流水线跑满时的
        // 实测均值（包含跨专家的 H2D/compute 重叠、以及两张卡并发时的互相
        // 干扰），不会像单专家 + 每轮 sync 的 benchmark 那样系统性高估 GPU。
        // 样本不足时返回 0，调用方沿用原有估计。
        int PredictExpertLimit(
                const std::vector<std::vector<std::pair<int, float> > >
                    &expertTasks,
                Data **weights, int weightsBatch,
                const std::vector<int> &gpuDevices,
                int minSamples,
                double *outCpuMs, double *outGpuMs,
                const std::vector<std::vector<uint8_t>> &residents,
                bool nativePrefill) {
            std::vector<double> unitCost;
            double cpuUnit = 0.0;
            {
                std::lock_guard<std::mutex> guard(locker);
                if (cpuSamples < minSamples || cpuMsPerRoute <= 0.0) {
                    return 0;
                }
                cpuUnit = cpuMsPerRoute;
                for (int device : gpuDevices) {
                    auto it = msPerExpert.find(device);
                    auto countIt = gpuSamples.find(device);
                    if (it == msPerExpert.end() || it->second <= 0.0 ||
                        countIt == gpuSamples.end() ||
                        countIt->second < minSamples) {
                        return 0;
                    }
                    unitCost.push_back(it->second);
                }
            }
            if (unitCost.empty()) {
                return 0;
            }

            if (gpuDevices.size() == 1) {
                std::vector<MoePrefillExpertCost> costs;
                costs.reserve(expertTasks.size());
                for (int e = 0; e < int(expertTasks.size()); ++e)
                    if (e * 2 < weightsBatch && weights[e * 2] && !expertTasks[e].empty())
                        costs.push_back({int(expertTasks[e].size()),
                            !nativePrefill && residents[0][e] != 0});
                const auto split = PredictSingleGpuPrefillSplit(costs, cpuUnit, unitCost[0]);
                if (outCpuMs) *outCpuMs = split.cpuMs;
                if (outGpuMs) *outGpuMs = split.gpuMs;
                return split.limit;
            }

            int bestLimit = 0;
            double bestMakespan = DBL_MAX;
            double bestCpuMs = 0.0, bestGpuMs = 0.0;
            std::vector<double> gpuLoads;
            std::vector<int> order;
            for (int e = 0; e < int(expertTasks.size()); ++e)
                if (e*2 < weightsBatch && weights[e*2] && !expertTasks[e].empty()) order.push_back(e);
            if (order.empty()) return 0;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return expertTasks[a].size() != expertTasks[b].size()
                    ? expertTasks[a].size() > expertTasks[b].size() : a < b;
            });
            std::set<int> candidates{1};
            for (int e : order) candidates.insert(expertTasks[e].size()+1);
            for (int t : candidates) {
                double cpuRoutes = 0.0;
                gpuLoads.assign(unitCost.size(), 0.0);
                for (int e : order) {
                    // Match placement's resident-affinity rule in the cost model.
                    bool pinnedResident = false;
                    if (!nativePrefill)
                        for (const auto &device : residents) pinnedResident |= device[e] != 0;
                    if (!pinnedResident && (int)expertTasks[e].size() < t) {
                        cpuRoutes += (double)expertTasks[e].size();
                    } else {
                        int worker = -1;
                        for (int i = 0; i < int(unitCost.size()); ++i) {
                            if (pinnedResident && !residents[i][e]) continue;
                            if (worker < 0 || gpuLoads[i] < gpuLoads[worker]) worker = i;
                        }
                        gpuLoads[worker] += unitCost[worker];
                    }
                }
                const double cpuMs = cpuRoutes * cpuUnit;
                const double gpuMs = gpuLoads.empty() ? 0.0 :
                    *std::max_element(gpuLoads.begin(), gpuLoads.end());
                const double makespan = std::max(cpuMs, gpuMs);
                if (makespan < bestMakespan) {
                    bestMakespan = makespan;
                    bestLimit = t;
                    bestCpuMs = cpuMs;
                    bestGpuMs = gpuMs;
                }
            }
            if (outCpuMs != nullptr) {
                *outCpuMs = bestCpuMs;
            }
            if (outGpuMs != nullptr) {
                *outGpuMs = bestGpuMs;
            }
            return bestLimit;
        }

    private:
        std::mutex locker;
        std::map<int, double> msPerExpert;
        std::map<int, int> gpuSamples;
        double cpuMsPerRoute = 0.0;
        int cpuSamples = 0;
        MoePrefillCpuProbe cpuProbe;
    };

    static MachineNumaInfo machineNumaInfo;
    NumaConfig *fastllmNumaConfig = nullptr;
    std::mutex numaConfigLocker;

    NumaConfig *GetNumaConfig() {
        if (HostMoeIsUnbound()) {
            static thread_local NumaConfig config;
            const int threads = GetHostMoePool()->curActivateThreadInterval.second;
            if (config.threads != threads) {
                config.threads = threads;
                config.numaCnt = 1;
                config.numaToCpuDict.assign(1, {});
                config.threadIdToNumaDict.assign(threads, 0);
                for (int i = 0; i < threads; ++i) config.numaToCpuDict[0].push_back({i, -1});
            }
            return &config;
        }
        std::lock_guard<std::mutex> lock(numaConfigLocker);
        static int configuredPoolThreads = -1;
        auto *pool = GetAlivePool();
        int activeThreads = pool->curActivateThreadInterval.second;
        if (fastllmNumaConfig == nullptr || configuredPoolThreads != activeThreads) {
            // NumaConfig uses worker ids from zero up to the configured
            // pool size. SetThreads() keeps allocated and active counts equal.
#ifdef __linux__
            // Remember the caller's allowance before graph scopes pin the
            // scheduler/coordinator. Publish it together with NUMA setup.
            if (!numaPoolConfigured.load(std::memory_order_relaxed))
                hostMoeWorkerAffinityValid = sched_getaffinity(0,
                    sizeof(hostMoeWorkerAffinity), &hostMoeWorkerAffinity) == 0;
#endif
            numaPoolConfigured.store(true, std::memory_order_release);
            if (fastllmNumaConfig == nullptr) fastllmNumaConfig = new NumaConfig();
            // Keep the config object's address stable, but refresh worker
            // assignments after a pool resize (including newly grown workers).
            *fastllmNumaConfig = NumaConfig(activeThreads, pool, &machineNumaInfo);
            configuredPoolThreads = activeThreads;
        }
        
        return fastllmNumaConfig;
    }

    std::vector<std::vector<int>> GetNumasCudaWorkerCpuSets(
            const std::vector<int> &devices) {
        std::vector<std::vector<int>> result(devices.size());
        if (devices.empty() || HostMoeIsUnbound()) return result;
#if defined(USE_CUDA) && defined(__linux__)
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return result;
        auto coreOf = [](int cpu, std::pair<int, int> &core) {
            const auto base = "/sys/devices/system/cpu/cpu" +
                std::to_string(cpu) + "/topology/";
            std::ifstream package(base + "physical_package_id");
            std::ifstream id(base + "core_id");
            return bool(package >> core.first) && bool(id >> core.second);
        };
        std::set<std::pair<int, int>> occupied;
        auto *pool = GetAlivePool();
        for (const auto &node : GetNumaConfig()->numaToCpuDict) {
            for (const auto &worker : node) {
                cpu_set_t workerCpus;
                if (worker.first < 0 || worker.first >= (int)pool->threads.size() ||
                    pthread_getaffinity_np(pool->threads[worker.first]->native_handle(),
                        sizeof(workerCpus), &workerCpus) != 0) return result;
                // A restricted container can reject the preferred expert pin.
                // Use the actual mask, including a NUMA-wide fallback, instead
                // of assuming that its requested single-core binding worked.
                for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                    if (!CPU_ISSET(cpu, &workerCpus)) continue;
                    std::pair<int, int> core;
                    if (!coreOf(cpu, core)) return result;
                    occupied.insert(core);
                }
            }
        }
        std::map<int, std::vector<int>> available;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            std::pair<int, int> core;
            if (!coreOf(cpu, core)) return result;
            // Keep one logical CPU per unused physical core. SMT siblings of
            // an expert worker must not compete with its vector kernels.
            if (occupied.insert(core).second) {
                const int node = numa_node_of_cpu(cpu);
                if (node >= 0) available[node].push_back(cpu);
            }
        }
        std::vector<int> nodes;
        std::map<int, int> ranksPerNode;
        for (int device : devices) {
            int node = FastllmCudaGetHostNumaNode(device);
            nodes.push_back(node);
            ++ranksPerNode[node];
        }
        std::map<int, int> nextRank;
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            const int node = nodes[rank];
            const int localRank = nextRank[node]++;
            if (node >= 0 && available[node].size() >= (size_t)ranksPerNode[node]) {
                // CUDA submitters on one NUMA node must not compete for the
                // same spare core while waiting for one another's work.
                const auto &cpus = available[node];
                for (size_t i = localRank; i < cpus.size(); i += ranksPerNode[node])
                    result[rank].push_back(cpus[i]);
            }
        }
#endif
        return result;
    }

    bool BindNumasWorkerCpuSet(const std::vector<int> &cpus) {
#ifdef __linux__
        cpu_set_t allowed, selected;
        if (cpus.empty() || sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return false;
        CPU_ZERO(&selected);
        for (int cpu : cpus) {
            if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed)) {
                CPU_SET(cpu, &selected);
            }
        }
        return CPU_COUNT(&selected) > 0 &&
            sched_setaffinity(0, sizeof(selected), &selected) == 0;
#else
        return false;
#endif
    }

    NumasDevice::NumasDevice() {
        this->deviceType = "numa";
        this->ops["Linear"] = (BaseOperator *) (new NumasLinearOp());
        this->ops["MergeMOE"] = (BaseOperator*)(new NumasMergeMOE());
        this->ops["DeepSeekV4WoA"] =
            (BaseOperator*)(new NumasDeepSeekV4WoAOp());
        this->ops["FusedMOE"] = (BaseOperator*)(new NumasFusedMOE());
        this->ops["KimiK3RoutedExperts"] =
            (BaseOperator*)(new NumasKimiK3RoutedExpertsOp());

        /*this->ops["CatDirect"] = (BaseOperator *) (new NumaCatDirectOp());
        this->ops["Attention"] = (BaseOperator *) (new NumaAttention());

        this->ops["AttentionBatch"] = (BaseOperator *) (new NumaAttentionBatchOp());
        this->ops["CatDirectBatch"] = (BaseOperator *) (new NumaCatDirectBatchOp());*/
    }

    bool NumasDevice::Malloc(void **ret, size_t size) {
        *ret = (void*)new uint8_t [size];
        return true;
    }

    bool NumasDevice::Free(void *ret) {
        delete[] (uint8_t *)ret;
        return true;
    }

    bool NumasDevice::CopyDataToCPU(void *dst, void *src, size_t size) {
        return true;
    }
    
    bool NumasDevice::CopyDataFromCPU(void *dst, void *src, size_t size) {
        return true;
    }

    extern void Float16ToFloat32(uint16_t *float16, float *float32, int len);
    extern void Float32ToFloat16(float *float32, uint16_t *float16, int len);
    extern void Float32ToBFloat16(float *float32, uint16_t *bfloat16, int len);

    static void BFloat16ToFloat32(uint16_t *bfloat16, float *float32, int len) {
        for (int i = 0; i < len; i++) {
            uint32_t x = (uint32_t)bfloat16[i] << 16;
            float32[i] = *(float*)&x;
        }
    }

    static bool IsDeepSeekV4QuantizedWeight(const Data &weight) {
        return weight.dataType == DataType::FP8_E4M3 ||
               weight.dataType == DataType::FP8_E4M3_BLOCK_128 ||
               weight.dataType == DataType::FP8_E4M3_PERCHANNEL ||
               weight.dataType == DataType::NVFP4 ||
               weight.dataType == DataType::NVFP4_BLOCK_16 ||
               weight.dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
               weight.dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
               weight.dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
               weight.dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
               weight.dataType == DataType::NVFP4_BLOCK_32_E8M0;
    }

    static void QuantizeDeepSeekV4FP8ActivationBFloat16(
        uint16_t *values, int len, int blockSize = 128
    ) {
        for (int start = 0; start < len; start += blockSize) {
            int end = std::min(start + blockSize, len);
            float amax = 1e-4f;
            for (int i = start; i < end; i++) {
                amax = std::max(
                    amax,
                    std::fabs(BFloat16BitsToFloat32(values[i])));
            }
            float normalized = amax / 448.0f;
            uint32_t bits;
            memcpy(&bits, &normalized, sizeof(bits));
            int exponent = (int)((bits >> 23) & 0xFF) - 127 +
                           ((bits & ((1u << 23) - 1)) != 0);
            const uint16_t *lookupRow =
                GetFP8E4M3BFloat16QuantizeLookupRow(exponent);
            if (lookupRow != nullptr) {
                for (int i = start; i < end; i++) {
                    values[i] = lookupRow[values[i]];
                }
            } else {
                static const FP8E4M3ToFP32Manager fp8;
                float scale = std::ldexp(1.0f, exponent);
                for (int i = start; i < end; i++) {
                    float value = BFloat16BitsToFloat32(values[i]);
                    float q = std::max(
                        -448.0f, std::min(448.0f, value / scale));
                    values[i] = Float32ToBFloat16RNEBits(
                        fp8.quantizeDequantize(q) * scale);
                }
            }
        }
    }

    static void QuantizeDeepSeekV4FP8Activation(float *values, int len, int blockSize) {
        // The existing scalar quantizer processes at most 128 values. Calling
        // it on each model-defined block preserves the block-32 V4.1 scales.
        for (int start = 0; start < len; start += blockSize) {
            QuantizeDequantizeFP8E4M3Block128(values + start, std::min(blockSize, len - start));
        }
    }

    static void QuantizeNumasV41Input(uint8_t *input, DataType type, int rows, int columns,
                                     const uint8_t *source = nullptr, DataType sourceType = DataType::FLOAT32) {
        if (type >= DataType::DATA_GGUF_FORMAT && type < DataType::DATA_GGUF_FORMAT_END) {
            // Q2/Q4 experts consume GGML's encoded activations. Apply the
            // original block-32 FP8 boundary before encoding those activations.
            AssertInFastLLM(source != nullptr, "V4.1 GGML activation requires its floating point source.\n");
            AssertInFastLLM(sourceType == DataType::BFLOAT16 || sourceType == DataType::FLOAT16 ||
                            sourceType == DataType::FLOAT32, "V4.1 GGML activation requires a floating point source type.\n");
            // Fuse source conversion, FP8 and GGML encoding per row on the
            // existing workers. Retain row scratch instead of allocating and
            // zero-filling a full FP32 batch on every MoE layer.
            struct QuantizeGgufOp : MultiThreadBaseOp {
                const uint8_t *source;
                uint8_t *output;
                DataType sourceType, type;
                int start, end, columns;
                size_t stride;
                std::vector<float> values;
                std::vector<uint16_t> bfloat;
                void Run() override {
                    values.resize(columns);
                    if (sourceType == DataType::BFLOAT16) bfloat.resize(columns);
                    for (int r = start; r < end; ++r) {
                        if (sourceType == DataType::BFLOAT16) {
                            memcpy(bfloat.data(), source + size_t(r)*columns*2, columns*2);
                            QuantizeDeepSeekV4FP8ActivationBFloat16(bfloat.data(), columns, 32);
                            BFloat16ToFloat32(bfloat.data(), values.data(), columns);
                        } else {
                            if (sourceType == DataType::FLOAT16)
                                Float16ToFloat32((uint16_t*)source + size_t(r)*columns, values.data(), columns);
                            else memcpy(values.data(), source + size_t(r)*columns*4, columns*4);
                            QuantizeDeepSeekV4FP8Activation(values.data(), columns, 32);
                        }
                        ConvertFromFloat32(output + r*stride, type, values.data(), 1, columns);
                    }
                }
            };
            const int threads = std::max(1, std::min(rows, GetNumaConfig()->threads));
            static thread_local std::vector<QuantizeGgufOp> ops;
            ops.resize(threads);
            auto *pool = GetHostMoePool();
            for (int t = 0; t < threads; ++t) {
                auto &op = ops[t];
                op.source = source; op.output = input; op.sourceType = sourceType; op.type = type;
                op.start = rows*t/threads; op.end = rows*(t+1)/threads; op.columns = columns;
                op.stride = GetDataBytes(type, 1, columns);
                if (threads == 1) op.Run(); else pool->PushOp(t, &op);
            }
            if (threads > 1) for (int t = 0; t < threads; ++t) pool->Wait(t);
            return;
        }
        AssertInFastLLM(type == DataType::BFLOAT16 || type == DataType::FLOAT32 || type == DataType::FLOAT16,
                        "V4.1 NUMA activation quantization requires floating point input.\n");
        if (type == DataType::BFLOAT16 && rows > 1 && columns >= 1024 &&
            (int64_t)rows * columns >= 8192 && columns % 32 == 0) {
            // Each block has its own scale. Split only at block boundaries so
            // verify rows keep exactly the scalar quantizer's BF16 results.
            // Small inputs stay serial to avoid worker dispatch overhead.
            struct QuantizeOp : MultiThreadBaseOp {
                uint16_t *values = nullptr;
                int count = 0;
                void Run() override {
                    QuantizeDeepSeekV4FP8ActivationBFloat16(values, count, 32);
                }
            };
            const int blocks = rows * columns / 32;
            const int threads = std::min(GetNumaConfig()->threads, blocks / 32);
            if (threads > 1) {
                static thread_local std::vector<QuantizeOp> ops;
                ops.resize(threads);
                const int per = (blocks + threads - 1) / threads;
                auto *pool = GetHostMoePool();
                for (int i = 0; i < threads; ++i) {
                    const int start = std::min(i * per, blocks);
                    const int end = std::min(start + per, blocks);
                    ops[i].values = (uint16_t*)input + start * 32;
                    ops[i].count = (end - start) * 32;
                    pool->PushOp(i, &ops[i]);
                }
                for (int i = 0; i < threads; ++i) pool->Wait(i);
                return;
            }
        }
        std::vector<float> row(type == DataType::BFLOAT16 ? 0 : columns);
        for (int r = 0; r < rows; ++r) {
            if (type == DataType::BFLOAT16) {
                QuantizeDeepSeekV4FP8ActivationBFloat16((uint16_t*)input + r * columns, columns, 32);
            } else {
                if (type == DataType::FLOAT32) memcpy(row.data(), (float*)input + r * columns, columns * sizeof(float));
                else Float16ToFloat32((uint16_t*)input + r * columns, row.data(), columns);
                for (float &value : row) value = RoundFloat32ToBFloat16RNE(value);
                QuantizeDeepSeekV4FP8Activation(row.data(), columns, 32);
                if (type == DataType::FLOAT32) memcpy((float*)input + r * columns, row.data(), columns * sizeof(float));
                else Float32ToFloat16(row.data(), (uint16_t*)input + r * columns, columns);
            }
        }
    }

    // NUMA gate-up weights are cross-reordered, so each pair is [gate, up].
    // Recreate inference/model.py::Expert.forward including all observable
    // BF16 boundaries before preparing the input for the down projection.
    static void PrepareDeepSeekV4DownInput(
        const float *gateUp, float *swiglu, uint8_t *downInput,
        DataType downInputType, const Data &downWeight,
        int interDim, bool routed, float routeWeight, float swigluLimit,
        int activationQuantBlock = 128, bool quantizeSharedExpert = false
    ) {
        for (int i = 0; i < interDim; i++) {
            float gate = RoundFloat32ToBFloat16RNE(gateUp[i * 2]);
            float up = RoundFloat32ToBFloat16RNE(gateUp[i * 2 + 1]);
            if ((routed || activationQuantBlock == 32) && swigluLimit > 0.0f) {
                gate = std::min(gate, swigluLimit);
                up = std::max(-swigluLimit, std::min(up, swigluLimit));
            }
            float h = (gate / (1.0f + std::exp(-gate))) * up;
            swiglu[i] = RoundFloat32ToBFloat16RNE(routeWeight * h);
        }
        if (IsDeepSeekV4QuantizedWeight(downWeight) || (!routed && quantizeSharedExpert) ||
            (routed && activationQuantBlock == 32)) {
            QuantizeDeepSeekV4FP8Activation(swiglu, interDim, activationQuantBlock);
        }

        if (downInputType == DataType::BFLOAT16) {
            uint16_t *dst = (uint16_t*)downInput;
            for (int i = 0; i < interDim; i++) {
                dst[i] = Float32ToBFloat16RNEBits(swiglu[i]);
            }
        } else if (downInputType == DataType::FLOAT32) {
            memcpy(downInput, swiglu, (size_t)interDim * sizeof(float));
        } else if (downInputType == DataType::FLOAT16) {
            Float32ToFloat16(swiglu, (uint16_t*)downInput, interDim);
        } else if (downInputType >= DataType::DATA_GGUF_FORMAT &&
                   downInputType < DataType::DATA_GGUF_FORMAT_END) {
            RunMultiThreadConvertFromFloat32(downInput, downInputType, swiglu, 1, interDim, GetHostMoePool());
        } else {
            ErrorInFastLLM("DeepSeek-V4 NUMA MoE requires a floating-point down activation type.\n");
        }
    }

    static bool IsQ8KActivationType(DataType type) {
        return type == static_cast<DataType>(DataType::DATA_GGUF_FORMAT + GGML_TYPE_Q8_K) ||
               type == static_cast<DataType>(DataType::DATA_GGUF_FORMAT + GGML_TYPE_Q8_K32);
    }

    static int DeepSeekV4QuantizedPrepareBlock(DataType type, int columns, int activationQuantBlock) {
        if (activationQuantBlock != 32 && activationQuantBlock != 128) return 0;
        const int block = IsQ8KActivationType(type) ? QK_K :
            type == static_cast<DataType>(DataType::DATA_GGUF_FORMAT + GGML_TYPE_Q8_0)
                ? std::max(QK8_0, activationQuantBlock) : 0;
        return block && columns % block == 0 ? block : 0;
    }

    struct MultiThreadDeepSeekV4NumasDownPrepareOp : MultiThreadBaseOp {
        const float *gateUpData;
        float *swigluData;
        uint8_t *downInputData;
        DataType downInputType;
        int st, end;
        bool routed, quantize;
        float routeWeight, swigluLimit;
        int activationQuantBlock;

        MultiThreadDeepSeekV4NumasDownPrepareOp(
            const float *gateUpData, float *swigluData,
            uint8_t *downInputData, DataType downInputType,
            int st, int end, bool routed, float routeWeight,
            float swigluLimit, bool quantize,
            int activationQuantBlock = 128
        ) : gateUpData(gateUpData), swigluData(swigluData),
            downInputData(downInputData), downInputType(downInputType),
            st(st), end(end), routed(routed), quantize(quantize),
            routeWeight(routeWeight), swigluLimit(swigluLimit),
            activationQuantBlock(activationQuantBlock) {}

        void Run() override {
            const auto &siluLookup = GetBFloat16SiluLookup();
            const bool prepareQ8K = IsQ8KActivationType(downInputType);
            // One complete Q8_K block per task, containing whole FP8 blocks.
            // Keep the model's BF16 boundary in bounded worker-local scratch.
            std::array<uint16_t, QK_K> q8Input;
            if (prepareQ8K) {
                AssertInFastLLM(st % QK_K == 0 && end - st == QK_K,
                               "DeepSeek-V4 Q8_K preparation requires complete blocks.");
            }
            uint16_t *directBFloat16Output = nullptr;
            if (prepareQ8K) {
                directBFloat16Output = q8Input.data();
            } else if (downInputType == DataType::BFLOAT16) {
                directBFloat16Output = (uint16_t*)downInputData + st;
            }
            for (int i = st; i < end; i++) {
                uint16_t gateBits =
                    Float32ToBFloat16RNEBits(gateUpData[i * 2]);
                float gate = BFloat16BitsToFloat32(gateBits);
                float up =
                    RoundFloat32ToBFloat16RNE(gateUpData[i * 2 + 1]);
                bool gateIsBFloat16 = true;
                if ((routed || activationQuantBlock == 32) && swigluLimit > 0.0f) {
                    if (gate > swigluLimit) {
                        gate = swigluLimit;
                        gateBits = Float32ToBFloat16RNEBits(gate);
                        gateIsBFloat16 =
                            BFloat16BitsToFloat32(gateBits) == gate;
                    }
                    up = std::max(
                        -swigluLimit, std::min(up, swigluLimit));
                }
                float silu = gateIsBFloat16 ? siluLookup[gateBits] :
                    gate / (1.0f + std::exp(-gate));
                float h = silu * up;
                uint16_t outputBits =
                    Float32ToBFloat16RNEBits(routeWeight * h);
                if (directBFloat16Output != nullptr) {
                    directBFloat16Output[i - st] = outputBits;
                } else {
                    swigluData[i] =
                        BFloat16BitsToFloat32(outputBits);
                }
            }
            if (directBFloat16Output != nullptr) {
                if (quantize) {
                    QuantizeDeepSeekV4FP8ActivationBFloat16(
                        directBFloat16Output, end - st, activationQuantBlock);
                }
                if (prepareQ8K) {
                    ConvertFromBFloat16(
                        downInputData + GetDataBytes(downInputType, 1, st),
                        downInputType, directBFloat16Output, 1, end - st);
                }
                return;
            }
            if (quantize) {
                // Task boundaries follow the official FP8 activation blocks,
                // so parallel quantization keeps the exact per-block scale.
                QuantizeDeepSeekV4FP8Activation(
                    swigluData + st, end - st, activationQuantBlock);
            }

            if (downInputType == DataType::FLOAT32) {
                memcpy(
                    (float*)downInputData + st, swigluData + st,
                    (size_t)(end - st) * sizeof(float));
            } else if (downInputType == DataType::FLOAT16) {
                Float32ToFloat16(
                    swigluData + st,
                    (uint16_t*)downInputData + st, end - st);
            } else if (downInputType == static_cast<DataType>(
                           DataType::DATA_GGUF_FORMAT + GGML_TYPE_Q8_0)) {
                // Own complete FP8 and Q8_0 blocks. Convert directly on this
                // worker, without recursively submitting to the same pool.
                ConvertFromFloat32(downInputData + GetDataBytes(downInputType, 1, st),
                    downInputType, swigluData + st, 1, end - st);
            } else {
                ErrorInFastLLM(
                    "Unsupported DeepSeek-V4 NUMA MoE down activation type.\n");
            }
        }
    };

    struct MultiThreadDeepSeekV4NumasRoundOutputOp : MultiThreadBaseOp {
        float *data;
        size_t st, end;

        MultiThreadDeepSeekV4NumasRoundOutputOp(
            float *data, size_t st, size_t end
        ) : data(data), st(st), end(end) {}

        void Run() override {
            for (size_t i = st; i < end; i++) {
                data[i] = RoundFloat32ToBFloat16RNE(data[i]);
            }
        }
    };

    struct MultiThreadDeepSeekV4NumasStoreOutputOp : MultiThreadBaseOp {
        const float *input;
        uint16_t *output;
        size_t st, end;

        MultiThreadDeepSeekV4NumasStoreOutputOp(
            const float *input, uint16_t *output, size_t st, size_t end
        ) : input(input), output(output), st(st), end(end) {}

        void Run() override {
            for (size_t i = st; i < end; i++) {
                output[i] = Float32ToBFloat16RNEBits(input[i]);
            }
        }
    };

    struct MultiThreadDeepSeekV4NumasReduceOp : MultiThreadBaseOp {
        float *downOutput;
        float *output;
        int expertCount, outputDim, st, end;

        MultiThreadDeepSeekV4NumasReduceOp(
            float *downOutput, float *output,
            int expertCount, int outputDim, int st, int end
        ) : downOutput(downOutput), output(output),
            expertCount(expertCount), outputDim(outputDim),
            st(st), end(end) {}

        void Run() override {
            if (expertCount <= 0) {
                return;
            }

            float *first = downOutput;
            for (int d = st; d < end; d++) {
                first[d] = RoundFloat32ToBFloat16RNE(first[d]);
                output[d] = first[d];
            }
            for (int expert = 1; expert < expertCount; expert++) {
                float *curOutput =
                    downOutput + (size_t)expert * outputDim;
                for (int d = st; d < end; d++) {
                    curOutput[d] =
                        RoundFloat32ToBFloat16RNE(curOutput[d]);
                }
                int d = st;
#ifdef __AVX2__
                for (; d + 7 < end; d += 8) {
                    __m256 cur = _mm256_loadu_ps(curOutput + d);
                    __m256 sum = _mm256_loadu_ps(output + d);
                    _mm256_storeu_ps(
                        output + d, _mm256_add_ps(sum, cur));
                }
#endif
                for (; d < end; d++) {
                    output[d] += curOutput[d];
                }
            }
        }
    };

    struct MultiThreadDeepSeekV4NumasTaskQueueOp : MultiThreadBaseOp {
        std::vector<MultiThreadBaseOp*> *tasks;
        std::atomic<int> *next;
        int firstTask;

        MultiThreadDeepSeekV4NumasTaskQueueOp(
            std::vector<MultiThreadBaseOp*> *tasks,
            std::atomic<int> *next, int firstTask
        ) : tasks(tasks), next(next), firstTask(firstTask) {}

        void Run() override {
            const int taskCount = (int)tasks->size();
            if (firstTask < taskCount) {
                (*tasks)[firstTask]->Run();
            }
            while (true) {
                int taskId =
                    next->fetch_add(1, std::memory_order_relaxed);
                if (taskId >= taskCount) {
                    break;
                }
                (*tasks)[taskId]->Run();
            }
        }
    };

    struct DeepSeekV4NumasSchedulerWorkspace {
        std::vector<std::unique_ptr<std::atomic<int>>> next;
        std::vector<MultiThreadDeepSeekV4NumasTaskQueueOp> workers;
        std::vector<int> workerThreadIds;
    };

    static void ScheduleDeepSeekV4NumasMoeTasks(
        std::vector<std::vector<MultiThreadBaseOp*>> &tasks,
        bool deleteTasks = true
    ) {
        auto *pool = GetHostMoePool();
        auto *numaConfig = GetNumaConfig();
        static thread_local DeepSeekV4NumasSchedulerWorkspace workspace;
        workspace.next.resize(numaConfig->numaCnt);
        auto &next = workspace.next;
        auto &workers = workspace.workers;
        auto &workerThreadIds = workspace.workerThreadIds;
        workers.clear();
        workerThreadIds.clear();
        workers.reserve(numaConfig->threads);
        workerThreadIds.reserve(numaConfig->threads);

        for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
            if (nid >= (int)tasks.size() || tasks[nid].empty()) {
                continue;
            }
            const auto &nodeThreads = numaConfig->numaToCpuDict[nid];
            int workerCount = std::min(
                (int)nodeThreads.size(), (int)tasks[nid].size());
            if (!next[nid]) {
                next[nid] =
                    std::make_unique<std::atomic<int>>(workerCount);
            } else {
                next[nid]->store(
                    workerCount, std::memory_order_relaxed);
            }
            for (int i = 0; i < workerCount; i++) {
                workers.emplace_back(
                    &tasks[nid], next[nid].get(), i);
                workerThreadIds.push_back(nodeThreads[i].first);
            }
        }

        for (int i = 0; i < (int)workers.size(); i++) {
            pool->PushOp(workerThreadIds[i], &workers[i]);
        }
        for (int i = 0; i < (int)workers.size(); i++) {
            pool->Wait(workerThreadIds[i]);
        }

        if (deleteTasks) {
            for (auto &nodeTasks : tasks) {
                for (auto *task : nodeTasks) {
                    delete task;
                }
            }
        }
    }

    // The compact block-32 NVFP4 layout used to be registered only when
    // AVX512-BF16 was available, because it was the only fused consumer.
    // The AVX2 kernel consumes the same layout, so keep it on those CPUs too;
    // otherwise they would fall back to block-16 and to the dequantise-then-
    // GEMM path.
    static bool NumasNvfp4Block32Available() {
        static const bool value =
            GetCPUInstructInfo()->hasAVX512BF16 ||
            (GetCPUInstructInfo()->hasAVX2 &&
             std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_AVX2") ==
                 nullptr);
        return value;
    }

    // The DeepSeek-V4 NUMA MoE fast path (direct GEMM queue, cached task
    // objects, BF16 activations end to end) was gated on AVX512-BF16 only
    // because its GEMM leaf had no other fused NVFP4 kernel.  With the AVX2
    // kernel in place the scheduling half is just as profitable there, and it
    // is what removes the per-layer prepare/dispatch overhead.
    static bool NumasDeepSeekV4FastPathAvailable() {
        static const bool value =
            GetCPUInstructInfo()->hasAVX512BF16 ||
            (NumasNvfp4Block32Available() &&
             std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_AVX2_FAST") ==
                 nullptr);
        return value;
    }

    // Optional routed-expert histogram for capacity planning (how skewed is
    // the routing, and would pinning the hottest experts in VRAM pay off).
    // Point FASTLLM_MOE_ROUTE_HISTOGRAM at a file to enable it; the counts are
    // written there at process exit as "layer expert count" lines.  Disabled
    // by default, in which case it costs one bool test per decode step.
    struct NumasMoeRouteHistogram {
        bool enabled = false;
        std::string path;
        std::mutex mutex;
        std::map<int, std::vector<uint64_t>> counts;

        NumasMoeRouteHistogram() {
            const char *env = std::getenv("FASTLLM_MOE_ROUTE_HISTOGRAM");
            if (env != nullptr && env[0] != '\0') {
                path = env;
                enabled = true;
            }
        }

        ~NumasMoeRouteHistogram() {
            Dump();
        }

        void Record(int layer, const int32_t *index, int rows, int topk,
                    int experts) {
            std::lock_guard<std::mutex> guard(mutex);
            auto &row = counts[layer];
            if ((int)row.size() < experts) {
                row.resize(experts, 0);
            }
            for (int i = 0; i < rows * topk; i++) {
                const int expert = index[i];
                if (expert >= 0 && expert < experts) {
                    row[expert]++;
                }
            }
        }

        void Dump() {
            std::lock_guard<std::mutex> guard(mutex);
            if (!enabled || counts.empty()) {
                return;
            }
            std::ofstream out(path);
            if (!out) {
                return;
            }
            out << "# layer expert count\n";
            for (const auto &entry : counts) {
                for (size_t expert = 0; expert < entry.second.size(); expert++) {
                    if (entry.second[expert] != 0) {
                        out << entry.first << ' ' << expert << ' '
                            << entry.second[expert] << '\n';
                    }
                }
            }
            counts.clear();
        }
    };

    static NumasMoeRouteHistogram &GetNumasMoeRouteHistogram() {
        static NumasMoeRouteHistogram instance;
        return instance;
    }

    // Enumerate nearby chunk counts so the selected experts form complete
    // worker waves. Round the corresponding width up to a small column tile;
    // deriving it from the count avoids the nearly empty last task produced
    // by keeping the original width. If no nearby partition fits, retain it.
    static int SelectNumasMoeBalancedColumnsPerTask(
        int columns, int experts, int workers, int preferredColumns
    ) {
        if (columns <= 0 || experts <= 0 || workers <= 0 || preferredColumns <= 0) {
            return preferredColumns;
        }
        constexpr int alignment = 8;
        const int minColumns = std::max(alignment, preferredColumns / 2);
        const int maxColumns = preferredColumns * 2;
        const int preferredChunks = (columns + preferredColumns - 1) / preferredColumns;
        const int maxChunks = (columns + minColumns - 1) / minColumns;
        int bestColumns = preferredColumns;
        int bestChunkDistance = INT_MAX;
        int bestWidthDistance = INT_MAX;
        for (int chunks = 1; chunks <= maxChunks; ++chunks) {
            if ((int64_t)experts * chunks % workers != 0) continue;
            const int width = ((columns + chunks - 1) / chunks + alignment - 1) /
                alignment * alignment;
            if (width < minColumns || width > maxColumns ||
                (columns + width - 1) / width != chunks) continue;
            const int chunkDistance = std::abs(chunks - preferredChunks);
            const int widthDistance = std::abs(width - preferredColumns);
            if (chunkDistance < bestChunkDistance ||
                (chunkDistance == bestChunkDistance && widthDistance < bestWidthDistance)) {
                bestColumns = width;
                bestChunkDistance = chunkDistance;
                bestWidthDistance = widthDistance;
            }
        }
        return bestColumns;
    }

    // Keep several tasks per worker for uneven expert groups. Column tiles
    // need not divide the matrix width; the queue handles the final tail.
    static int SelectNumasMoeGroupedColumnsPerTask(
        int columns, int experts, int workers, int alignment = 32
    ) {
        constexpr int minColumns = 64;
        constexpr int workerWaves = 8;
        if (columns <= minColumns || experts <= 0 || workers <= 0) {
            return minColumns;
        }
        const int64_t targetChunks = std::max<int64_t>(
            1, ((int64_t)workers * workerWaves + experts - 1) / experts);
        const int width = (columns + targetChunks - 1) / targetChunks;
        return std::max(minColumns, (width + alignment - 1) / alignment * alignment);
    }

    static bool IsNumasGroupedNVFP4Weight(Data *weight) {
        if (weight == nullptr) return false;
        const DataType type = weight->GetDataType();
        return type == DataType::NVFP4_BLOCK_16 ||
            type == DataType::NVFP4_BLOCK_16_E4M3 ||
            type == DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    }

    struct NumasMoeGroupedGemmExpert {
        int expert;
        int rowOffset;
        int rows;
    };

    struct NumasMoeGemmQueueContext {
        const std::vector<std::pair<int, float>> *experts;
        const std::vector<int> *expertOrder;
        const std::vector<NumasMoeGroupedGemmExpert>
            *groupedExperts;
        Data **weights;
        uint8_t *inputData;
        size_t inputStrideBytes;
        DataType inputDataType;
        float *outputData;
        int weightOffset;
        // Non-null only for gate/up tasks that can prepare their own
        // SwiGLU and converted down input within the same column partition.
        float *swigluOutput = nullptr;
        uint8_t *downInput = nullptr;
        DataType downInputType = DataType::BFLOAT16;
        int nid;
        int m, k, kPer;
        int rowsPerTask;
        int chunksPerExpert;
        bool useNvfp4FullBlocks;
        bool useNvfp4ScaleLookup;
        bool useNvfp4Avx2;

        NumasMoeGemmQueueContext(
            const std::vector<std::pair<int, float>> *experts,
            const std::vector<int> *expertOrder,
            Data **weights,
            uint8_t *inputData, size_t inputStrideBytes,
            DataType inputDataType, float *outputData,
            int weightOffset, int nid,
            int m, int k, int kPer, int rowsPerTask
        ) : experts(experts), expertOrder(expertOrder),
            groupedExperts(nullptr),
            weights(weights), inputData(inputData),
            inputStrideBytes(inputStrideBytes),
            inputDataType(inputDataType), outputData(outputData),
            weightOffset(weightOffset), nid(nid),
            m(m), k(k), kPer(kPer), rowsPerTask(rowsPerTask),
            chunksPerExpert(
                (kPer + rowsPerTask - 1) / rowsPerTask),
            // This removes bounds handling only when every activation block
            // is complete.  Keep the generic GEMM fallback on CPUs without
            // AVX512-BF16 and for every other dtype or shape.
            useNvfp4FullBlocks(
                GetCPUInstructInfo()->hasAVX512BF16 &&
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_FULL_BLOCKS") ==
                nullptr),
            useNvfp4ScaleLookup(
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_SCALE_LUT") ==
                nullptr),
            // Machines without AVX512-BF16 (Zen 2/3, older Xeon) fall back to
            // the AVX2 fused kernel, which still avoids the temporary BF16
            // tile that dominated the routed-expert decode there.
            useNvfp4Avx2(
                !GetCPUInstructInfo()->hasAVX512BF16 &&
                GetCPUInstructInfo()->hasAVX2 &&
                std::getenv(
                    "FASTLLM_DSV4_DISABLE_NUMAS_MOE_NVFP4_AVX2") == nullptr) {}

        NumasMoeGemmQueueContext(
            const std::vector<NumasMoeGroupedGemmExpert>
                *groupedExperts,
            Data **weights,
            uint8_t *inputData, size_t inputStrideBytes,
            DataType inputDataType, float *outputData,
            int weightOffset, int nid,
            int m, int k, int kPer, int rowsPerTask
        ) : NumasMoeGemmQueueContext(
                nullptr, nullptr, weights,
                inputData, inputStrideBytes, inputDataType, outputData,
                weightOffset, nid, m, k, kPer, rowsPerTask) {
            this->groupedExperts = groupedExperts;
        }

        int TaskCount() const {
            const int expertCount = groupedExperts == nullptr ?
                (int)experts->size() : (int)groupedExperts->size();
            return expertCount * chunksPerExpert;
        }
    };

    struct MultiThreadNumasMoeGemmQueueOp :
            MultiThreadBaseOp {
        NumasMoeGemmQueueContext *context;
        std::atomic<int> *next;
        int firstTask;

        MultiThreadNumasMoeGemmQueueOp(
            NumasMoeGemmQueueContext *context,
            std::atomic<int> *next, int firstTask
        ) : context(context), next(next), firstTask(firstTask) {}

        void RunTask(int taskId) {
            int orderIndex = taskId / context->chunksPerExpert;
            int chunk = taskId -
                orderIndex * context->chunksPerExpert;
            int expert = 0;
            int rowOffset = 0;
            int rows = 1;
            if (context->groupedExperts == nullptr) {
                int expertIdx =
                    (*context->expertOrder)[orderIndex];
                expert = (*context->experts)[expertIdx].first;
                rowOffset = expertIdx;
            } else {
                const auto &group =
                    (*context->groupedExperts)[orderIndex];
                expert = group.expert;
                rowOffset = group.rowOffset;
                rows = group.rows;
            }
            Data *weight =
                context->weights[expert * 2 + context->weightOffset];
            int st = chunk * context->rowsPerTask;
            int end = std::min(
                st + context->rowsPerTask, context->kPer);
            uint8_t *input =
                context->inputData +
                (size_t)rowOffset * context->inputStrideBytes;
            uint8_t *output = (uint8_t*)(
                context->outputData +
                (size_t)rowOffset * context->k +
                (size_t)context->nid * context->kPer);
            if (context->swigluOutput != nullptr) {
                const int interDim = context->k / 2;
                MultiThreadGemmAndCrossSwigluOp task(
                    input, context->inputDataType,
                    weight->numasData[context->nid], weight->GetDataType(),
                    output, DataType::FLOAT32,
                    context->swigluOutput + (size_t)rowOffset * interDim,
                    rows, context->m, context->k, st, end,
                    context->nid * context->kPer,
                    context->downInput ? context->downInput + (size_t)rowOffset *
                        GetDataBytes(context->downInputType, 1, interDim) : nullptr,
                    context->downInputType);
                task.Run();
                return;
            }
            const long inputStride = GetDataBytes(
                context->inputDataType, 1, context->m);
            const long weightStride = GetDataBytes(
                weight->GetDataType(), 1, context->m);
            const long outputStride = GetDataBytes(
                DataType::FLOAT32, 1, context->k);
            bool fullBlocks = false;
            if (context->useNvfp4FullBlocks &&
                context->inputDataType == DataType::BFLOAT16 &&
                weight->GetDataType() ==
                    DataType::NVFP4_BLOCK_32_E8M0 &&
                (context->m & 31) == 0) {
                fullBlocks =
                    FastllmGemmBFloat16NVFP4Block32E8M0FullBlocks_AVX512BF16(
                        input, inputStride,
                        weight->numasData[context->nid], weightStride,
                        output, outputStride,
                        rows, context->m, context->k, st, end,
                        context->useNvfp4ScaleLookup,
                        weight->numasNVFP4AllScalesFuseMagic);
            }
            if (!fullBlocks && context->useNvfp4Avx2 &&
                context->inputDataType == DataType::BFLOAT16 &&
                weight->GetDataType() ==
                    DataType::NVFP4_BLOCK_32_E8M0) {
                fullBlocks =
                    FastllmGemmBFloat16NVFP4Block32E8M0_AVX2(
                        input, inputStride,
                        weight->numasData[context->nid], weightStride,
                        output, outputStride,
                        rows, context->m, context->k, st, end);
            }
            if (!fullBlocks) {
                FastllmGemm(
                    rows, context->m, context->k,
                    input, inputStride,
                    weight->numasData[context->nid], weightStride,
                    output, outputStride, st, end,
                    context->inputDataType, weight->GetDataType(),
                    DataType::FLOAT32);
            }
        }

        void Run() override {
            int taskCount = context->TaskCount();
            if (firstTask < taskCount) {
                RunTask(firstTask);
            }
            while (true) {
                int taskId =
                    next->fetch_add(1, std::memory_order_relaxed);
                if (taskId >= taskCount) {
                    break;
                }
                RunTask(taskId);
            }
        }
    };

    struct NumasMoeGemmSchedulerWorkspace {
        std::vector<std::unique_ptr<std::atomic<int>>> next;
        std::vector<MultiThreadNumasMoeGemmQueueOp> workers;
        std::vector<int> workerThreadIds;
    };

    static void ScheduleNumasMoeGemmQueue(
        std::vector<NumasMoeGemmQueueContext> &contexts,
        const std::function<void()> *submitGpu = nullptr
    ) {
        auto *pool = GetHostMoePool();
        auto *numaConfig = GetNumaConfig();
        static thread_local NumasMoeGemmSchedulerWorkspace workspace;
        workspace.next.resize(numaConfig->numaCnt);
        auto &workers = workspace.workers;
        auto &workerThreadIds = workspace.workerThreadIds;
        workers.clear();
        workerThreadIds.clear();
        workers.reserve(numaConfig->threads);
        workerThreadIds.reserve(numaConfig->threads);

        for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
            auto &context = contexts[nid];
            const auto &nodeThreads =
                numaConfig->numaToCpuDict[nid];
            int workerCount = std::min(
                (int)nodeThreads.size(), context.TaskCount());
            if (!workspace.next[nid]) {
                workspace.next[nid] =
                    std::make_unique<std::atomic<int>>(workerCount);
            } else {
                workspace.next[nid]->store(
                    workerCount, std::memory_order_relaxed);
            }
            for (int i = 0; i < workerCount; i++) {
                workers.emplace_back(
                    &context, workspace.next[nid].get(), i);
                workerThreadIds.push_back(nodeThreads[i].first);
            }
        }

        for (int i = 0; i < (int)workers.size(); i++) {
            pool->PushOp(workerThreadIds[i], &workers[i]);
        }
        try {
            if (submitGpu) (*submitGpu)();
        } catch (...) {
            for (int id : workerThreadIds) pool->Wait(id);
            throw;
        }
        for (int i = 0; i < (int)workers.size(); i++) {
            pool->Wait(workerThreadIds[i]);
        }
    }

    static void PackHostFp8Row(int columns, int block, const uint8_t *src, const float *scales, uint8_t *dst) {
        for (size_t offset = 0; offset < size_t(columns); offset += block) {
            const size_t length = std::min(size_t(block), size_t(columns) - offset);
            memcpy(dst, src + offset, length);
            memcpy(dst + length, scales++, sizeof(float));
            dst += length + sizeof(float);
        }
    }

    static void PackHostFp8Matrix(const Data &weight, std::vector<uint8_t> &packed) {
        const int rows = weight.dims[0], columns = weight.dims[1];
        const size_t scaleCols = (columns - 1) / weight.blockM + 1;
        const size_t rowBytes = columns + scaleCols * sizeof(float);
        packed.resize(rows * rowBytes);
        for (int row = 0; row < rows; ++row)
            PackHostFp8Row(columns, weight.blockM, weight.cpuData + size_t(row) * columns,
                           weight.scales.data() + (row / weight.blockK) * scaleCols, packed.data() + row * rowBytes);
    }

    void Nvfp4ToFastllmNVFP4_BLOCK16(int experts, int k, int m, uint8_t *nvfp4, float *scales, uint8_t *scaleBytes,
                                     int blockK, int blockM, std::vector<uint8_t> &nvfp4Packed) {
        const int packBlockM = 16;
        const int fp4BytesPerBlock = packBlockM / 2;
        int scaleKs = (k - 1) / blockK + 1;
        int scaleMs = (m - 1) / blockM + 1;
        int packedBlocks = (m - 1) / packBlockM + 1;
        size_t rawBytesPerRow = GetDataBytes(DataType::NVFP4, 1, m);
        size_t packedBytesPerRow = GetDataBytes(DataType::NVFP4_BLOCK_16, 1, m);
        nvfp4Packed.assign((size_t)experts * k * packedBytesPerRow, 0);

        for (int e = 0; e < experts; e++) {
            for (int row = 0; row < k; row++) {
                uint8_t *dst = nvfp4Packed.data() + ((size_t)e * k + row) * packedBytesPerRow;
                uint8_t *src = nvfp4 + ((size_t)e * k + row) * rawBytesPerRow;
                for (int block = 0; block < packedBlocks; block++) {
                    int blockStart = block * packBlockM;
                    int blockElems = std::min(packBlockM, m - blockStart);
                    int blockBytes = blockElems / 2;
                    memcpy(dst, src + blockStart / 2, blockBytes);
                    dst += fp4BytesPerBlock;

                    int scaleCol = blockStart / blockM;
                    size_t scaleIdx = (size_t)e * scaleKs * scaleMs + (row / blockK) * scaleMs + scaleCol;
                    float scale = scales != nullptr ? scales[scaleIdx] : NVFP4E8M0ScaleToFloat(scaleBytes[scaleIdx]);
                    memcpy(dst, &scale, sizeof(float));
                    dst += sizeof(float);
                }
            }
        }
    }

    static int GetCrossSwigluSourceRow(int dstRow, int k) {
        int half = k / 2;
        return (dstRow & 1) ? (half + dstRow / 2) : (dstRow / 2);
    }

    void Nvfp4ToFastllmNVFP4_BLOCK16_E8M0_Rows(
        int k, int m, uint8_t *nvfp4, uint8_t *scaleBytes,
        int blockK, int blockM, uint8_t *dst, int dstRowStart, int dstRows, bool isCrossSwiglu
    ) {
        const int packBlockM = 16;
        const int fp4BytesPerBlock = packBlockM / 2;
        const int scaleMs = (m - 1) / blockM + 1;
        const int packedBlocks = (m - 1) / packBlockM + 1;
        size_t rawBytesPerRow = GetDataBytes(DataType::NVFP4, 1, m);
        size_t packedBytesPerRow = GetDataBytes(DataType::NVFP4_BLOCK_16_E8M0, 1, m);

        for (int localRow = 0; localRow < dstRows; localRow++) {
            int dstRow = dstRowStart + localRow;
            int srcRow = isCrossSwiglu ? GetCrossSwigluSourceRow(dstRow, k) : dstRow;
            uint8_t *rowDst = dst + (size_t)localRow * packedBytesPerRow;
            uint8_t *src = nvfp4 + (size_t)srcRow * rawBytesPerRow;
            for (int block = 0; block < packedBlocks; block++) {
                int blockStart = block * packBlockM;
                int blockElems = std::min(packBlockM, m - blockStart);
                int blockBytes = blockElems / 2;
                memcpy(rowDst, src + blockStart / 2, blockBytes);
                rowDst += fp4BytesPerBlock;

                int scaleCol = blockStart / blockM;
                size_t scaleIdx = (size_t)(srcRow / blockK) * scaleMs + scaleCol;
                *rowDst++ = scaleBytes[scaleIdx];
            }
        }
    }

    // Each complete 32-element block stores 16 weight bytes followed by its scale.
    static inline uint8_t PackHostBlock32Row(int columns, const uint8_t *src,
                                             const uint8_t *scales, uint8_t *dst) {
        const int blocks = columns / 32;
        uint8_t maxScale = 0;
        for (int block = 0; block < blocks; ++block) {
            memcpy(dst, src + size_t(block) * 16, 16);
            dst[16] = scales[block];
            maxScale = std::max(maxScale, scales[block]);
            dst += 17;
        }
        if (columns % 32) {
            memset(dst, 0, 16);
            memcpy(dst, src + size_t(blocks) * 16, (columns % 32 + 1) / 2);
            dst[16] = scales[blocks];
            maxScale = std::max(maxScale, scales[blocks]);
        }
        return maxScale;
    }

    void Nvfp4ToFastllmNVFP4_BLOCK32_E8M0_Rows(int k, int m, uint8_t *nvfp4, uint8_t *scaleBytes,
        int blockK, int blockM, uint8_t *dst, int dstRowStart, int dstRows, bool isCrossSwiglu,
        bool *allScalesFuseMagic = nullptr) {
        AssertInFastLLM(blockM == 32, "NVFP4 block32 packing requires blockM = 32.\n");
        const size_t rawRowBytes = GetDataBytes(NVFP4, 1, m);
        const size_t scaleCols = (m - 1) / 32 + 1;
        uint8_t maxScale = 0;
        for (int r = dstRowStart; r < dstRowStart + dstRows; ++r) {
            const int srcRow = isCrossSwiglu ? GetCrossSwigluSourceRow(r, k) : r;
            maxScale = std::max(maxScale, PackHostBlock32Row(m, nvfp4 + srcRow * rawRowBytes,
                scaleBytes + (srcRow / blockK) * scaleCols, dst));
            dst += scaleCols * 17;
        }
        if (allScalesFuseMagic && maxScale > 190) *allScalesFuseMagic = false;
    }

    static bool NumasNVFP4Block32AllScalesFuseMagic(
            const uint8_t *data, int rows, int columns) {
        if (data == nullptr || rows <= 0 || columns <= 0) {
            return false;
        }
        const int blocks = (columns + 31) / 32;
        const size_t rowBytes = GetDataBytes(
            DataType::NVFP4_BLOCK_32_E8M0, 1, columns);
        for (int row = 0; row < rows; row++) {
            const uint8_t *rowData = data + (size_t)row * rowBytes;
            for (int block = 0; block < blocks; block++) {
                if (rowData[(size_t)block * 17 + 16] > 190) {
                    return false;
                }
            }
        }
        return true;
    }

    void Int4ToFastllmInt4PerchannelRow(uint8_t *newWeight, uint8_t *oldWeight, int m) {
        if (GetCPUInstructInfo()->hasAVX512VNNI) {
            uint8_t *temp = new uint8_t[64];
            uint8_t *repack = new uint8_t[64];
            for (int i = 0; i < m; i += 64) {
                int len = std::min(m - i, 64);
                if (len == 64) {
                    for (int k = 0; k < 32; k++) {
                        temp[k * 2] = oldWeight[i / 2 + k] >> 4;
                        temp[k * 2 + 1] = oldWeight[i / 2 + k] & 0xF;
                    }
                            
                    for (int k = 0; k < 32; k++) {
                        repack[k * 2 + 1] = temp[k];
                        repack[k * 2] = temp[k + 32];
                    }

                    for (int k = 0; k < 32; k++) {
                        newWeight[i / 2 + k] = (repack[k * 2] << 4) + (repack[k * 2 + 1]);
                    }
                } else {
                    memcpy(newWeight + i / 2, oldWeight + i / 2, len / 2);
                }
            }
            delete[] temp;
            delete[] repack;
        } else if (GetCPUInstructInfo()->hasAVX2) {
            uint8_t *temp = new uint8_t[32];
            uint8_t *repack = new uint8_t[32];
            for (int i = 0; i < m; i += 32) {
                int len = std::min(m - i, 32);
                if (len == 32) {
                    for (int k = 0; k < 16; k++) {
                        temp[k * 2] = oldWeight[i / 2 + k] >> 4;
                        temp[k * 2 + 1] = oldWeight[i / 2 + k] & 0xF;
                    }
                            
                    for (int k = 0; k < 16; k++) {
                        repack[k * 2 + 1] = temp[k];
                        repack[k * 2] = temp[k + 16];
                    }

                    for (int k = 0; k < 16; k++) {
                        newWeight[i / 2 + k] = (repack[k * 2] << 4) + (repack[k * 2 + 1]);
                    }
                } else {
                    memcpy(newWeight + i / 2, oldWeight + i / 2, len / 2);
                }
            }
            delete[] temp;
            delete[] repack;
        } else {
            memcpy(newWeight, oldWeight, m / 2);
        }
    }

    void Int4ToFastllmInt4PerchannelPacked(int experts, int n, int m, uint8_t *qweight, float *mins, float *scales, std::vector <uint8_t> &int4Packed) {
        // 每行需要的字节数：m个uint4需要m/2个uint8，加上一个min和一个scale
        int int4BytesPerRow = m / 2;  // m是偶数，所以直接除以2
        int rowSize = int4BytesPerRow + sizeof(float) * 2;  // m/2个uint8 + 1个min + 1个scale
        
        // 调整输出vector大小
        int4Packed.resize((size_t)experts * n * rowSize);
        
        for (size_t i = 0; i < experts; i++) {
            for (size_t j = 0; j < n; j++) {
                size_t rowIdx = i * n + j;
                size_t packedOffset = rowIdx * rowSize;
                
                size_t currentPos = packedOffset;
                
                // 直接使用当前行的int4数据
                size_t srcOffset = i * n * int4BytesPerRow + j * int4BytesPerRow;
                Int4ToFastllmInt4PerchannelRow(&int4Packed[currentPos], &qweight[srcOffset], m);
                currentPos += int4BytesPerRow;
                
                // 添加当前行的min值
                float* minPtr = (float*)(&int4Packed[currentPos]);
                *minPtr = mins[rowIdx];
                currentPos += sizeof(float);
                
                // 添加当前行的scale值
                float* scalePtr = (float*)(&int4Packed[currentPos]);
                *scalePtr = scales[rowIdx];
                currentPos += sizeof(float);
            }
        }
    }

    void Int4ToFastllmInt4Group32Compact(int rows, int columns,
                                         const uint8_t *qweight,
                                         const float *mins,
                                         const float *scales,
                                         std::vector<uint8_t> &packed) {
        AssertInFastLLM(rows > 0 && columns > 0 && columns % 32 == 0,
                        "INT4_GROUP32 compact pack requires columns divisible by 32.");
        const int groups = columns / 32;
        for (size_t i = 0; i < (size_t)rows * groups; i++) {
            const float expectedMin = -8.0f * scales[i];
            const float tolerance = std::max(1e-6f, std::fabs(expectedMin) * 1e-6f);
            AssertInFastLLM(std::fabs(mins[i] - expectedMin) <= tolerance,
                            "INT4_GROUP32 compact pack only supports symmetric weights with zero point 8.");
        }
        const size_t quantBytes = (size_t)columns / 2;
        const size_t rowBytes = GetDataBytes(DataType::INT4_GROUP32, 1, columns);
        packed.resize((size_t)rows * rowBytes);
        for (int row = 0; row < rows; row++) {
            uint8_t *dst = packed.data() + (size_t)row * rowBytes;
            for (int group = 0; group < groups; group++) {
                uint8_t *dstBlock = dst +
                    GetInt4Group32DataOffset(group, groups);
                memcpy(dstBlock,
                       qweight + (size_t)row * quantBytes + (size_t)group * 16,
                       16);
                const uint16_t scale = Float32ToBFloat16RNEBits(
                    scales[(size_t)row * groups + group]);
                memcpy(dst + GetInt4Group32ScaleOffset(group, groups),
                       &scale, sizeof(scale));
            }
        }
    }

    void Int8ToFastllmInt8PerchannelPacked(int experts, int n, int m, uint8_t *qweight, int *zeros, float *scales, std::vector <uint8_t> &int8Packed) {
        int int8BytesPerRow = m;
        int rowSize = int8BytesPerRow + sizeof(float) * 2;  // m个uint8 + 1个min + 1个scale
        
        // 调整输出vector大小
        int8Packed.resize((size_t)experts * n * rowSize);
        
        for (size_t i = 0; i < experts; i++) {
            for (size_t j = 0; j < n; j++) {
                size_t rowIdx = i * n + j;
                size_t packedOffset = rowIdx * rowSize;
                
                size_t currentPos = packedOffset;
                
                // 直接使用当前行的int4数据
                size_t srcOffset = i * n * int8BytesPerRow + j * int8BytesPerRow;
                memcpy(&int8Packed[currentPos], &qweight[srcOffset], m);
                currentPos += int8BytesPerRow;
                
                // 添加当前行的min值
                float* minPtr = (float*)(&int8Packed[currentPos]);
                *minPtr = ((float)0 - zeros[rowIdx]) * scales[rowIdx];
                currentPos += sizeof(float);
                
                // 添加当前行的scale值
                float* scalePtr = (float*)(&int8Packed[currentPos]);
                *scalePtr = scales[rowIdx];
                currentPos += sizeof(float);
            }
        }
    }

    #ifdef USE_CUDA
    struct FastllmCudaHostFreeDeleter {
        void operator()(void *ptr) const {
            if (ptr != nullptr) {
                FastllmCudaHostFree(ptr);
            }
        }
    };

    struct FastllmCudaFreeDeleter {
        void operator()(void *ptr) const {
            if (ptr != nullptr) {
                FastllmCudaFree(ptr);
            }
        }
    };

    struct FastllmCudaStreamDestroyDeleter {
        int device = -1;

        void operator()(void *stream) const {
            if (stream == nullptr) {
                return;
            }
            int oriDevice = FastllmCudaGetDevice();
            if (device >= 0 && oriDevice != device) {
                FastllmCudaSetDevice(device);
            }
            FastllmCudaStreamDestroy(stream);
            if (device >= 0 && oriDevice != device) {
                FastllmCudaSetDevice(oriDevice);
            }
        }
    };

    struct FastllmCudaEventDestroyDeleter {
        int device = -1;

        void operator()(void *event) const {
            if (event == nullptr) {
                return;
            }
            int oriDevice = FastllmCudaGetDevice();
            if (device >= 0 && oriDevice != device) {
                FastllmCudaSetDevice(device);
            }
            FastllmCudaEventDestroy(event);
            if (device >= 0 && oriDevice != device) {
                FastllmCudaSetDevice(oriDevice);
            }
        }
    };
    #endif

    struct NumasMoeWorkerTiming {
        bool measureTime = false;
        double completedUs = 0;
        void Complete() {
            if (measureTime) completedUs = NumasProfileNowMs() * 1000;
        }
    };

    struct NumasMoeTaskList : MultiThreadBaseOp, NumasMoeWorkerTiming {
        std::vector<MultiThreadBaseOp *> tasks;
        void Run() override {
            for (auto *task : tasks) task->Run();
            Complete();
        }
    };

    // Each gate task owns complete activation quantization blocks. It can
    // prepare its down input immediately, without a second pool barrier or
    // waiting for other experts. Down tasks round their own disjoint rows.
    struct MultiThreadDeepSeekV41NumasDecodeOp : MultiThreadGemmOp {
        float *gateUp, *swiglu;
        uint8_t *downInput;
        DataType downType;
        int globalOffset;
        float score, limit;
        int activationQuantBlock;

        MultiThreadDeepSeekV41NumasDecodeOp(const MultiThreadGemmOp &gemm,
                float *gateUp, float *swiglu, uint8_t *downInput,
                DataType downType, int globalOffset,
                float score, float limit, int activationQuantBlock = 32)
            : MultiThreadGemmOp(gemm), gateUp(gateUp), swiglu(swiglu),
              downInput(downInput), downType(downType), globalOffset(globalOffset),
              score(score), limit(limit), activationQuantBlock(activationQuantBlock) {}

        void Run() override {
            MultiThreadGemmOp::Run();
            if (gateUp) {
                MultiThreadDeepSeekV4NumasDownPrepareOp prepare(gateUp, swiglu,
                    downInput, downType, (globalOffset + st) / 2,
                    (globalOffset + end) / 2, true, score, limit,
                    true, activationQuantBlock);
                prepare.Run();
            } else {
                auto *values = reinterpret_cast<float *>(outputData);
                for (int col = st; col < end; ++col)
                    values[col] = RoundFloat32ToBFloat16RNE(values[col]);
            }
        }
    };

    // Native scored decode keeps the same contiguous row partition and fused
    // arithmetic. Workers construct their short-lived jobs locally, avoiding
    // per-layer task-vector construction on the GPU/CPU dispatcher thread.
    struct NumasMoeNativeScoredContext {
        Data **weights = nullptr;
        const std::vector<int> *routes = nullptr;
        const int32_t *indices = nullptr;
        const float *scores = nullptr;
        uint8_t *input = nullptr, *downInput = nullptr;
        float *gateUp = nullptr, *swiglu = nullptr, *output = nullptr;
        int hidden = 0, inter = 0, nodes = 0, phase = 0, quantBlock = 32;
        size_t downBytes = 0;
        float limit = 0;
    };
    struct NumasMoeNativeScoredWorker : MultiThreadBaseOp, NumasMoeWorkerTiming {
        NumasMoeNativeScoredContext *context = nullptr;
        int node = 0, first = 0, last = 0;
        void Run() override {
            auto &c = *context;
            const bool gate = c.phase == 0;
            const int columns = gate ? c.inter * 2 : c.hidden;
            const int perNode = columns / c.nodes, base = node * perNode;
            for (int start = first; start < last;) {
                const int item = start / perNode, row = start % perNode;
                const int rows = std::min(perNode - row, last - start);
                const int route = (*c.routes)[item];
                Data &weight = *c.weights[2 * (c.indices[route] + 1) + c.phase];
                float *destination = gate ? c.gateUp + item * columns + base :
                    c.output + route * c.hidden + base;
                MultiThreadGemmOp gemm(gate ? c.input : c.downInput + item * c.downBytes,
                    BFLOAT16, weight.numasData[node], weight.GetDataType(),
                    reinterpret_cast<uint8_t *>(destination), FLOAT32, 1,
                    gate ? c.hidden : c.inter, columns, row, row + rows);
                MultiThreadDeepSeekV41NumasDecodeOp task(gemm,
                    gate ? c.gateUp + item * columns : nullptr,
                    gate ? c.swiglu + item * c.inter : nullptr,
                    gate ? c.downInput + item * c.downBytes : nullptr,
                    BFLOAT16, base, gate ? c.scores[route] : 0, c.limit, c.quantBlock);
                task.Run();
                start += rows;
            }
            Complete();
        }
    };

    // Reuse one descriptor per pool worker. Routing and activation pointers
    // are rebound for each row; workers construct their small GEMM views on
    // their own stacks instead of building vectors on the submitting thread.
    struct NumasMoeDecodeContext {
        Data **weights = nullptr;
        const std::vector<std::pair<int, float>> *experts = nullptr;
        const std::vector<int> *outputRoutes = nullptr;
        uint8_t *input = nullptr, *sharedInput = nullptr, *downInput = nullptr;
        float *gateUp = nullptr, *swiglu = nullptr, *downOutput = nullptr;
        DataType inputType = FLOAT32, downType = FLOAT32;
        int inputDim = 0, interDim = 0, outputDim = 0, numaCnt = 0;
        int gateUnitRows = 4;
        size_t downRowBytes = 0;
        bool gate = true, fuseConvert = false, skipCrossSwiglu = false, roundDown = false;
        bool canonical = false, rotated = false;
        int transform = 0, totalWorkers = 1;
        float *rotatedInput = nullptr;
        size_t inputRowBytes = 0;
        int inputTopK = 1;
    };

    struct NumasMoeDecodeWorker : MultiThreadBaseOp, NumasMoeWorkerTiming {
        NumasMoeDecodeContext *context = nullptr;
        int node = 0, worker = 0, workers = 1, globalWorker = 0;

        void Run() override {
            auto &c = *context;
            const int columns = c.gate ? c.interDim * 2 : c.outputDim;
            if (c.rotated && c.transform) {
                const int blocks = (c.transform < 0 ? 2 * c.inputDim : c.outputDim) / 128;
                const int tasks = int(c.experts->size()) * blocks;
                for (int task = tasks * globalWorker / c.totalWorkers;
                     task < tasks * (globalWorker + 1) / c.totalWorkers; ++task) {
                    const int slot = task / blocks, at = task % blocks * 128;
                    const int expert = (*c.experts)[slot].first;
                    if (c.transform < 0) {
                        const int part = at / c.inputDim, first = at % c.inputDim;
                        Exl3PrepareInputBlock(*c.weights[2 * expert], part,
                            reinterpret_cast<const float *>(c.input +
                                (c.inputRowBytes ? size_t((*c.outputRoutes)[slot] / c.inputTopK) * c.inputRowBytes : 0)),
                            c.rotatedInput + (size_t(slot) * 2 + part) * c.inputDim, first, true);
                    } else {
                        const int route = c.outputRoutes ? (*c.outputRoutes)[slot] : slot;
                        float *out = c.downOutput + size_t(route) * c.outputDim;
                        Exl3FinishOutputBlock(*c.weights[2 * expert + 1], 0, out, at);
                        for (int i = at; i < at + 128; ++i) out[i] *= (*c.experts)[slot].second;
                    }
                }
                Complete(); return;
            }
            const int perNode = columns / c.numaCnt;
            const int base = perNode * node;
            const int unit = c.rotated ? 16 : (c.gate ? c.gateUnitRows : 4);
            const int units = perNode * (int)c.experts->size() / unit;
            const int first = unit * (worker * (units / workers) +
                                      std::min(worker, units % workers));
            const int last = first + unit * (units / workers +
                                             (worker < units % workers));
            for (int row = first; row < last;) {
                const int slot = row / perNode;
                const int start = row % perNode;
                const int end = std::min(perNode, start + last - row);
                const int expert = (*c.experts)[slot].first;
                Data &weight = *c.weights[expert * 2 + (c.gate ? 0 : 1)];
                if (c.rotated) {
                    const int parts = weight.blockM, perPart = perNode / parts;
                    const int route = c.gate || !c.outputRoutes ? slot : (*c.outputRoutes)[slot];
                    float *out = (c.gate ? c.gateUp : c.downOutput) + size_t(route) * columns;
                    for (int local = start; local < end;) {
                        const int part = local / perPart, first = local % perPart;
                        const int count = std::min(end - local, perPart - first);
                        const float *in = c.gate ? c.rotatedInput + (size_t(slot) * 2 + part) * c.inputDim :
                            reinterpret_cast<const float *>(c.downInput + slot * c.downRowBytes);
                        Exl3DotRows(weight, part, node, c.numaCnt, in,
                            out + part * (columns / parts) + node * perPart + first, first, count);
                        local += count;
                    }
                    row += end - start;
                    continue;
                }
                uint8_t *record = c.canonical ? weight.cpuData : weight.numasData[node];
                if (c.gate && c.canonical) {
                    MultiThreadGemmOp task(c.input, c.inputType, record, weight.GetDataType(),
                        reinterpret_cast<uint8_t *>(c.gateUp + size_t(slot) * columns), FLOAT32,
                        1, c.inputDim, columns, start, end);
                    task.Run();
                } else if (c.gate) {
                    MultiThreadGemmAndCrossSwigluOp task(
                        expert == 0 && c.sharedInput ? c.sharedInput : c.input,
                        c.inputType, record, weight.GetDataType(),
                        reinterpret_cast<uint8_t*>(c.gateUp +
                            (size_t)slot * columns + base), FLOAT32,
                        c.swiglu + (size_t)slot * c.interDim,
                        1, c.inputDim, columns, start, end, base,
                        c.fuseConvert ? c.downInput + slot * c.downRowBytes : nullptr,
                        c.downType, c.skipCrossSwiglu);
                    task.Run();
                } else {
                    const int outputSlot = c.outputRoutes ? (*c.outputRoutes)[slot] : slot;
                    auto *destination = c.downOutput + (size_t)outputSlot * columns + base;
                    MultiThreadGemmOp task(
                        c.downInput + slot * c.downRowBytes, c.downType,
                        record, weight.GetDataType(),
                        reinterpret_cast<uint8_t*>(destination), FLOAT32,
                        1, c.interDim, columns, start, end);
                    task.Run();
                    if (c.roundDown) {
                        MultiThreadDeepSeekV4NumasRoundOutputOp round(destination, start, end);
                        round.Run();
                    }
                }
                row += end - start;
            }
            Complete();
        }
    };

    // Scored GGUF decode keeps the ordinary row workers and BF16 boundaries.
    // Split activation preparation only at complete quantization blocks.
    struct NumasMoeScoredPrepareWorker : MultiThreadBaseOp, NumasMoeWorkerTiming {
        NumasMoeDecodeContext *context = nullptr;
        int worker = 0, workers = 1, block = 256, activationQuantBlock = 128;
        float swigluLimit = 0;
        void Run() override {
            auto &c = *context;
            const int blocks = c.interDim / block;
            const int tasks = c.experts->size() * blocks;
            for (int task = tasks * worker / workers; task < tasks * (worker + 1) / workers; ++task) {
                const int slot = task / blocks, start = task % blocks * block;
                const auto &expert = (*c.experts)[slot];
                if (c.rotated) {
                    float *gate = c.gateUp + size_t(slot) * c.interDim * 2;
                    float *up = gate + c.interDim;
                    Exl3FinishOutputBlock(*c.weights[2 * expert.first], 0, gate, start);
                    Exl3FinishOutputBlock(*c.weights[2 * expert.first], 1, up, start);
                    float *activated = c.swiglu + size_t(slot) * c.interDim;
                    for (int j = start; j < start + block; ++j) {
                        float g = gate[j], u = up[j];
                        if (swigluLimit > 0) { g = std::min(g, swigluLimit); u = std::max(-swigluLimit, std::min(u, swigluLimit)); }
                        activated[j] = RoundFloat32ToBFloat16RNE(g / (1.0f + std::exp(-g)) * u);
                    }
                    Exl3PrepareInputBlock(*c.weights[2 * expert.first + 1], 0, activated,
                        reinterpret_cast<float *>(c.downInput + slot * c.downRowBytes), start, false);
                    continue;
                }
                const bool quantize = activationQuantBlock == 32 ||
                    IsDeepSeekV4QuantizedWeight(*c.weights[2 * expert.first + 1]);
                if (c.canonical) {
                    // The disk oracle stores separate gate/up halves and
                    // applies the route score before multiplying the up row.
                    std::array<float, QK_K> values;
                    const auto *projections = c.gateUp + size_t(slot) * c.interDim * 2;
                    for (int j = 0; j < block; ++j) {
                        float g = RoundFloat32ToBFloat16RNE(projections[start + j]);
                        float u = RoundFloat32ToBFloat16RNE(projections[c.interDim + start + j]);
                        if (swigluLimit > 0) { g = std::min(g, swigluLimit); u = std::clamp(u, -swigluLimit, swigluLimit); }
                        values[j] = RoundFloat32ToBFloat16RNE((expert.second * (g / (1.f + std::exp(-g)))) * u);
                    }
                    QuantizeDeepSeekV4FP8Activation(values.data(), block, 32);
                    ConvertFromFloat32(c.downInput + slot * c.downRowBytes + GetDataBytes(c.downType, 1, start),
                        c.downType, values.data(), 1, block);
                    continue;
                }
                MultiThreadDeepSeekV4NumasDownPrepareOp prepare(
                    c.gateUp + (size_t)slot * c.interDim * 2,
                    c.swiglu + (size_t)slot * c.interDim,
                    c.downInput + slot * c.downRowBytes, c.downType,
                    start, start + block, true, expert.second,
                    swigluLimit, quantize, activationQuantBlock);
                prepare.Run();
            }
            Complete();
        }
    };

    // Small GGUF decode batches need finer slices than the fused Q8 writer's
    // 64 columns. Workers claim slices within their NUMA shard; the submitting
    // thread quantizes the completed intermediate rows once between phases.
    struct NumasMoeHybridDecodeQueue {
        std::atomic<int> next {0};
        Data **weights = nullptr;
        const std::vector<int> *routes = nullptr;
        const int32_t *indices = nullptr;
        const std::vector<NumasMoeGroupedGemmExpert> *groups = nullptr;
        uint8_t *input = nullptr, *downInput = nullptr;
        float *gateUp = nullptr, *swiglu = nullptr, *output = nullptr;
        DataType inputType = FLOAT32, downType = FLOAT32;
        size_t inputBytes = 0, downBytes = 0;
        int hidden = 0, inter = 0, node = 0, nodes = 1;
        int phase = 0, units = 0, tasks = 0;
        bool scoredExact = false, canonical = false, rotated = false;
        float *rotatedInput = nullptr;
        int topk = 0;

        void RunBatch(int task) const {
            const int columns = phase == 0 ? inter * 2 : hidden;
            const int perNode = columns / nodes, base = node * perNode;
            const int unit = rotated ? 16 : 4;
            int start = unit * (int)((int64_t)units * task / tasks);
            const int end = unit * (int)((int64_t)units * (task + 1) / tasks);
            while (start < end) {
                const auto &group = (*groups)[start / perNode];
                const int column = start % perNode;
                const int width = std::min(perNode - column, end - start);
                Data &weight = *weights[2 * group.expert + phase];
                if (rotated) {
                    // Consume a small weight tile for every row of this expert.
                    // Keep the existing per-row SIMD dot and rounding contract.
                    const int parts = weight.blockM, perPart = perNode / parts;
                    for (int local = column; local < column + width;) {
                        const int part = local / perPart, first = local % perPart;
                        const int count = std::min({64, column + width - local, perPart - first});
                        for (int r = 0; r < group.rows; ++r) {
                            const int slot = group.rowOffset + r;
                            const int route = phase == 0 ? slot : (*routes)[slot];
                            const float *in = phase == 0 ? rotatedInput + (size_t(slot) * 2 + part) * hidden :
                                reinterpret_cast<const float *>(downInput + slot * downBytes);
                            float *out = (phase == 0 ? gateUp : output) + size_t(route) * columns +
                                part * (columns / parts) + node * perPart + first;
                            Exl3DotRows(weight, part, node, nodes, in, out, first, count);
                        }
                        local += count;
                    }
                } else if (scoredExact) {
                    uint8_t *record = canonical ? weight.cpuData : weight.numasData[node];
                    const auto type = static_cast<ggml_type>(weight.ggmlType);
                    if (group.rows > 1 && (type == GGML_TYPE_IQ2_XXS_R4 || type == GGML_TYPE_IQ2_XS_R4)) {
                        const int inner = phase == 0 ? hidden : inter;
                        const size_t weightBytes = ggml_row_size(type, inner);
                        for (int first = 0; first < group.rows; first += 8) {
                            const int batch = std::min(8, group.rows - first);
                            mmid_row_mapping mapping[8];
                            for (int r=0;r<batch;++r) {
                                const int slot=group.rowOffset+first+r, route=(*routes)[slot];
                                mapping[r] = phase == 0 ? mmid_row_mapping{slot,route/topk} :
                                    mmid_row_mapping{route,slot};
                            }
                            // ne11=1 makes i2 the source row; i1 selects the
                            // independent destination row without copying Q8 data.
                            DataInfo info{(phase == 0 ? gateUp : output) + base + column,
                                reinterpret_cast<const char *>(phase == 0 ? input : downInput),
                                size_t(columns), phase == 0 ? inputBytes : downBytes,0,1,mapping,0};
                            GetMulMatFunction(type,batch)(inner,record+size_t(column)*weightBytes,
                                weightBytes,info,width);
                            if (phase == 1) for (int r=0;r<batch;++r) {
                                float *dst=output+size_t(mapping[r].i1)*hidden+base;
                                MultiThreadDeepSeekV4NumasRoundOutputOp round(dst,column,column+width);
                                round.Run();
                            }
                        }
                        start += width;
                        continue;
                    }
                    if (group.rows > 1 && (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
                            type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS)) {
                        const int inner = phase == 0 ? hidden : inter;
                        const size_t weightBytes = ggml_row_size(type, inner);
                        for (int first = 0; first < group.rows; first += 8) {
                            const int batch = std::min(8, group.rows - first);
                            const void *inputs[8];
                            float *outputs[8];
                            for (int r = 0; r < batch; ++r) {
                                const int slot = group.rowOffset + first + r, route = (*routes)[slot];
                                inputs[r] = phase == 0 ? input + (route / topk) * inputBytes :
                                    downInput + slot * downBytes;
                                outputs[r] = phase == 0 ? gateUp + (size_t)slot * columns + base :
                                    output + (size_t)route * hidden + base;
                            }
                            for (int c = column; c < column + width; ++c) {
                                float values[8];
                                const auto dot = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ?
                                    ggml_vec_dot_iq1_q8_K_batch : ggml_vec_dot_iq2_q8_K_batch;
                                dot(type, inner, record + (size_t)c * weightBytes, inputs, values, batch);
                                // Match LinearQ8K's bias-free +0, including signed zero.
                                for (int r = 0; r < batch; ++r) outputs[r][c] = values[r] + 0.0f;
                            }
                            if (phase == 1) for (int r = 0; r < batch; ++r) {
                                MultiThreadDeepSeekV4NumasRoundOutputOp round(outputs[r], column, column + width);
                                round.Run();
                            }
                        }
                        start += width;
                        continue;
                    }
                    // Reuse one expert's cache-sized weight tile across all
                    // routed rows, but retain the one-row dot/reduction tree.
                    for (int tile = column; tile < column + width; tile += 64) {
                        const int stop = std::min(tile + 64, column + width);
                        for (int r = 0; r < group.rows; ++r) {
                            const int slot = group.rowOffset + r;
                            const int route = (*routes)[slot];
                            if (phase == 0 && canonical) {
                                MultiThreadGemmOp op(input + (route / topk) * inputBytes, inputType,
                                    record, weight.GetDataType(),
                                    reinterpret_cast<uint8_t *>(gateUp + (size_t)slot * columns),
                                    FLOAT32, 1, hidden, columns, tile, stop);
                                op.Run();
                            } else if (phase == 0) {
                                MultiThreadGemmAndCrossSwigluOp op(
                                    input + (route / topk) * inputBytes, inputType,
                                    record, weight.GetDataType(),
                                    reinterpret_cast<uint8_t *>(gateUp + (size_t)slot * columns + base),
                                    FLOAT32, swiglu + (size_t)slot * inter,
                                    1, hidden, columns, tile, stop, base, nullptr, downType, true);
                                op.Run();
                            } else {
                                float *destination = output + (size_t)route * hidden + base;
                                MultiThreadGemmOp op(downInput + slot * downBytes, downType,
                                    record, weight.GetDataType(),
                                    reinterpret_cast<uint8_t *>(destination), FLOAT32,
                                    1, inter, columns, tile, stop);
                                op.Run();
                                MultiThreadDeepSeekV4NumasRoundOutputOp round(destination, tile, stop);
                                round.Run();
                            }
                        }
                    }
                } else if (phase == 0) {
                    MultiThreadGemmAndCrossSwigluOp op(input + group.rowOffset * inputBytes, inputType,
                        weight.numasData[node], weight.GetDataType(),
                        reinterpret_cast<uint8_t *>(gateUp + (size_t)group.rowOffset * columns + base),
                        FLOAT32, swiglu + (size_t)group.rowOffset * inter,
                        group.rows, hidden, columns, column, column + width, base);
                    op.Run();
                } else {
                    MultiThreadGemmOp op(downInput + group.rowOffset * downBytes, downType,
                        weight.numasData[node], weight.GetDataType(),
                        reinterpret_cast<uint8_t *>(output + (size_t)group.rowOffset * hidden + base),
                        FLOAT32, group.rows, inter, columns, column, column + width);
                    op.Run();
                }
                start += width;
            }
        }

        void Run(int task) const {
            if (groups != nullptr) {
                RunBatch(task);
                return;
            }
            const int columns = phase == 0 ? inter * 2 : hidden;
            const int perNode = columns / nodes, base = node * perNode;
            // Four columns also preserve the row groups of repacked IQ data.
            int start = 4 * (int)((int64_t)units * task / tasks);
            const int end = 4 * (int)((int64_t)units * (task + 1) / tasks);
            while (start < end) {
                const int item = start / perNode, row = start % perNode;
                const int rows = std::min(perNode - row, end - start);
                const int route = (*routes)[item];
                Data &weight = *weights[2 * (indices[route] + 1) + phase];
                if (phase == 0) {
                    MultiThreadGemmAndCrossSwigluOp op(input, inputType,
                        weight.numasData[node], weight.GetDataType(),
                        reinterpret_cast<uint8_t *>(gateUp + (size_t)item * columns + base),
                        FLOAT32, swiglu + (size_t)item * inter,
                        1, hidden, columns, row, row + rows, base);
                    op.Run();
                } else {
                    MultiThreadGemmOp op(downInput + item * downBytes, downType,
                        weight.numasData[node], weight.GetDataType(),
                        reinterpret_cast<uint8_t *>(output + (size_t)route * hidden + base),
                        FLOAT32, 1, inter, columns, row, row + rows);
                    op.Run();
                }
                start += rows;
            }
        }
    };

    struct NumasMoeHybridDecodeWorker : MultiThreadBaseOp, NumasMoeWorkerTiming {
        NumasMoeHybridDecodeQueue *queue = nullptr;
        void Run() override {
            for (int task = queue->next.fetch_add(1, std::memory_order_relaxed);
                 task < queue->tasks;
                 task = queue->next.fetch_add(1, std::memory_order_relaxed)) {
                queue->Run(task);
            }
            Complete();
        }
    };

    struct FastllmMoeDataManagerNumas {
            NumasMoeNativeScoredContext nativeScoredContext;
            std::vector<NumasMoeNativeScoredWorker> nativeScoredWorkers;
            NumasMoeDecodeContext decodeContext;
            std::vector<NumasMoeDecodeWorker> rowWorkers;
            std::vector<NumasMoeScoredPrepareWorker> scoredPrepareWorkers;
            std::vector<std::unique_ptr<NumasMoeHybridDecodeQueue>> hybridDecodeQueues;
            std::vector<NumasMoeHybridDecodeWorker> hybridDecodeWorkers;
            std::vector<NumasMoeTaskList> decodeWorkers;
            std::vector<int> activeDecodeWorkers;
            std::vector<std::vector<MultiThreadDeepSeekV41NumasDecodeOp>> fusedDecodeTasks;
            Data prefillFloatOutput;
            std::vector <float, alignedAllocator<float, 64> > gateUpOutput, swigluOutput, downOutput, reduceOutput;
            std::vector <float, alignedAllocator<float, 64> > inputFloat32;  // 当 input 非 FLOAT32 时暂存转成 float32 的数据
            std::vector <uint8_t, alignedAllocator<uint8_t, 64> > realInput, expandInput, downInput;
            std::vector<int> activeExperts;
            std::vector<std::pair<int, float>> selectedExperts;
            std::vector<int> expertOrder;
            std::vector<NumasMoeGroupedGemmExpert>
                groupedGemmExperts;
            std::vector<std::vector<std::pair<int, float>>> expertTasks;
            std::vector<int> expertTaskOffsets;
            std::vector<MultiThreadMemcpyMultiLinesTask> memcpyTasks;
            std::vector<int> reduceSampleExpertCounts;
            std::vector<int> reducePositions;
            std::vector<float> reduceTaskWeights;
            std::vector<int> reduceSampleExpertIndices;
            std::vector<int> reduceExpertOffsets;
            std::vector<int> reduceExpertOrder;
            std::vector<std::vector<MultiThreadGemmAndCrossSwigluOp>>
                gateSwigluTaskStorage;
            std::vector<std::vector<MultiThreadGemmOp>> gemmTaskStorage;
            std::vector<std::vector<MultiThreadDeepSeekV4NumasDownPrepareOp>>
                prepareTaskStorage;
            std::vector<std::vector<MultiThreadBaseOp*>> taskPointers;
            std::vector<MultiThreadDeepSeekV4NumasRoundOutputOp> roundOps;
            std::vector<MultiThreadDeepSeekV4NumasStoreOutputOp> storeOps;
            std::vector<MultiThreadDeepSeekV4NumasReduceOp> reduceOps;
    #ifdef USE_CUDA
            std::unique_ptr<void, FastllmCudaHostFreeDeleter> pinnedInput {nullptr};
            size_t pinnedInputBytes = 0;
            std::unique_ptr<void, FastllmCudaHostFreeDeleter> pinnedOutput {nullptr};
            size_t pinnedOutputBytes = 0;
            std::unique_ptr<void, FastllmCudaFreeDeleter> gpuOutputStaging {nullptr};
            size_t gpuOutputStagingBytes = 0;
            int gpuOutputStagingDevice = -1;
            std::map<int, std::unique_ptr<Data>> gpuInputReplicas;
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter> gpuOutputCopyStream {
                nullptr, FastllmCudaStreamDestroyDeleter {}
            };
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter> inputCopyStream {
                nullptr, FastllmCudaStreamDestroyDeleter {}
            };
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter> routeCopyStream {
                nullptr, FastllmCudaStreamDestroyDeleter {}
            };
            std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                decodeOutputCopyEvent {
                    nullptr, FastllmCudaEventDestroyDeleter {}
                };
            bool decodeOutputCopyPending = false;
            std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                prefillOutputCopyEvent {
                    nullptr, FastllmCudaEventDestroyDeleter {}
                };

            void WaitPrefillOutputCopy(void *stream, int device) {
                void *event = EnsureEvent(prefillOutputCopyEvent, device);
                FastllmCudaEventRecord(event, stream);
                FastllmCudaCurrentThreadStreamWaitEvent(event);
            }

            // assist 卡的重叠资源。事件与 staging 缓冲都按设备缓存，跨层复用，
            // 避免每层 create/destroy。
            struct AssistDeviceResources {
                std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                    partialReadyEvent {
                        nullptr, FastllmCudaEventDestroyDeleter {}
                    };
                // 归约用的落地缓冲，位于 root 卡上。
                std::unique_ptr<void, FastllmCudaFreeDeleter>
                    reduceStaging {nullptr};
                size_t reduceStagingBytes = 0;
                int reduceStagingDevice = -1;
                // 无法 peer 直传时的 pinned 中转缓冲。
                std::unique_ptr<void, FastllmCudaHostFreeDeleter>
                    bounceHost {nullptr};
                size_t bounceHostBytes = 0;
            };
            std::map<int, AssistDeviceResources> assistResources;
            // 主线程录在生产者 stream 上的事件：MoE 输入已经算完。
            std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                inputSourceEvent {
                    nullptr, FastllmCudaEventDestroyDeleter {}
                };
            // inputCopyStream 上的 D2H 完成事件，peer 直传不可用时用它。
            std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                inputHostReadyEvent {
                    nullptr, FastllmCudaEventDestroyDeleter {}
                };

            static void *EnsureEvent(
                    std::unique_ptr<void, FastllmCudaEventDestroyDeleter>
                        &slot,
                    int deviceId) {
                if (slot.get() != nullptr &&
                    slot.get_deleter().device == deviceId) {
                    return slot.get();
                }
                slot.reset(nullptr);
                const int oriDevice = FastllmCudaGetDevice();
                if (oriDevice != deviceId) {
                    FastllmCudaSetDevice(deviceId);
                }
                slot = std::unique_ptr<void, FastllmCudaEventDestroyDeleter>(
                    FastllmCudaEventCreate(),
                    FastllmCudaEventDestroyDeleter {deviceId});
                if (oriDevice != deviceId) {
                    FastllmCudaSetDevice(oriDevice);
                }
                return slot.get();
            }

            void *EnsureInputSourceEvent(int deviceId) {
                return EnsureEvent(inputSourceEvent, deviceId);
            }

            void *EnsureInputHostReadyEvent(int deviceId) {
                return EnsureEvent(inputHostReadyEvent, deviceId);
            }

            void *EnsureAssistPartialReadyEvent(int deviceId) {
                return EnsureEvent(
                    assistResources[deviceId].partialReadyEvent, deviceId);
            }

            // assistDevice 的 partial 落到 rootDevice 上的缓冲。
            void *EnsureAssistReduceStaging(
                    int assistDevice, int rootDevice, size_t bytes) {
                AssistDeviceResources &res = assistResources[assistDevice];
                if (res.reduceStagingDevice != rootDevice) {
                    res.reduceStaging.reset(nullptr);
                    res.reduceStagingBytes = 0;
                    res.reduceStagingDevice = rootDevice;
                }
                if (res.reduceStagingBytes < bytes ||
                    res.reduceStaging.get() == nullptr) {
                    const int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != rootDevice) {
                        FastllmCudaSetDevice(rootDevice);
                    }
                    res.reduceStaging.reset(FastllmCudaMalloc(bytes));
                    if (oriDevice != rootDevice) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                    res.reduceStagingBytes = bytes;
                }
                return res.reduceStaging.get();
            }

            uint8_t *EnsureAssistBounceHost(int assistDevice, size_t bytes) {
                AssistDeviceResources &res = assistResources[assistDevice];
                if (res.bounceHostBytes < bytes ||
                    res.bounceHost.get() == nullptr) {
                    res.bounceHost.reset(FastllmCudaHostMalloc(bytes));
                    res.bounceHostBytes = bytes;
                }
                return (uint8_t*)res.bounceHost.get();
            }
            struct DecodeInputPrefetch {
                bool active = false;
                int device = -1;
                const void *inputCuda = nullptr;
                const void *indexCuda = nullptr;
                const void *scoreCuda = nullptr;
                size_t inputBytes = 0;
                size_t indexBytes = 0;
                size_t scoreBytes = 0;
                uint8_t *inputHost = nullptr;
                uint8_t *indexHost = nullptr;
                uint8_t *scoreHost = nullptr;
            } decodeInputPrefetch;

            void SynchronizeDecodeInputPrefetch() {
                if (!decodeInputPrefetch.active) {
                    return;
                }
                const int pendingDevice = decodeInputPrefetch.device;
                const int originalDevice = FastllmCudaGetDevice();
                if (originalDevice != pendingDevice) {
                    FastllmCudaSetDevice(pendingDevice);
                }
                FastllmCudaStreamSynchronize(
                    EnsureRouteCopyStream(pendingDevice));
                FastllmCudaStreamSynchronize(
                    EnsureInputCopyStream(pendingDevice));
                decodeInputPrefetch.active = false;
                if (originalDevice != pendingDevice) {
                    FastllmCudaSetDevice(originalDevice);
                }
            }

            void SynchronizeDecodeOutputCopy() {
                if (!decodeOutputCopyPending) {
                    return;
                }
                const int eventDevice =
                    decodeOutputCopyEvent.get_deleter().device;
                const int originalDevice = FastllmCudaGetDevice();
                if (originalDevice != eventDevice) {
                    FastllmCudaSetDevice(eventDevice);
                }
                FastllmCudaEventSynchronize(
                    decodeOutputCopyEvent.get());
                decodeOutputCopyPending = false;
                if (originalDevice != eventDevice) {
                    FastllmCudaSetDevice(originalDevice);
                }
            }

            void RecordDecodeOutputCopy(int gpuId) {
                SynchronizeDecodeOutputCopy();
                if (decodeOutputCopyEvent.get() == nullptr ||
                    decodeOutputCopyEvent.get_deleter().device != gpuId) {
                    decodeOutputCopyEvent.reset(nullptr);
                    const int originalDevice = FastllmCudaGetDevice();
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    decodeOutputCopyEvent = std::unique_ptr<
                        void, FastllmCudaEventDestroyDeleter>(
                            FastllmCudaEventCreate(),
                            FastllmCudaEventDestroyDeleter {gpuId});
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(originalDevice);
                    }
                }
                const int originalDevice = FastllmCudaGetDevice();
                if (originalDevice != gpuId) {
                    FastllmCudaSetDevice(gpuId);
                }
                FastllmCudaEventRecordCurrentThread(
                    decodeOutputCopyEvent.get());
                decodeOutputCopyPending = true;
                if (originalDevice != gpuId) {
                    FastllmCudaSetDevice(originalDevice);
                }
            }

            uint8_t *EnsurePinnedInput(size_t bytes) {
                if (pinnedInputBytes < bytes || pinnedInput.get() == nullptr) {
                    pinnedInput.reset(FastllmCudaHostMalloc(bytes));
                    pinnedInputBytes = bytes;
                }
                return (uint8_t*)pinnedInput.get();
            }

            uint8_t *EnsurePinnedOutput(size_t bytes) {
                // Decode H2D or a pipelined prefill reduction can still use
                // this workspace after MergeMOE returns. Wait before reusing
                // its pinned output or the associated GPU staging buffer.
                SynchronizeDecodeOutputCopy();
                if (pinnedOutputBytes < bytes || pinnedOutput.get() == nullptr) {
                    pinnedOutput.reset(FastllmCudaHostMalloc(bytes));
                    pinnedOutputBytes = bytes;
                }
                return (uint8_t*)pinnedOutput.get();
            }

            void *EnsureGpuOutputStaging(size_t bytes, int gpuId) {
                if (gpuOutputStagingDevice != gpuId) {
                    gpuOutputStaging.reset(nullptr);
                    gpuOutputStagingBytes = 0;
                    gpuOutputStagingDevice = gpuId;
                }
                if (gpuOutputStagingBytes < bytes || gpuOutputStaging.get() == nullptr) {
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    gpuOutputStaging.reset(FastllmCudaMalloc(bytes));
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                    gpuOutputStagingBytes = bytes;
                }
                return gpuOutputStaging.get();
            }

            // 只准备（必要时分配）副本缓冲，不做任何拷贝。搬运交给 assist
            // worker 线程在自己的 per-thread stream 上异步发起。
            Data *EnsureGpuInputReplica(const Data &input, int gpuId) {
                auto &replica = gpuInputReplicas[gpuId];
                bool stale = replica == nullptr ||
                    replica->dataType != input.dataType ||
                    replica->dims != input.dims ||
                    replica->cudaData == nullptr ||
                    GetPointerDeviceId(replica->cudaData) != gpuId;
                if (stale) {
                    replica.reset(new Data(input.dataType, input.dims));
                    replica->dataDevice = DataDevice::CUDA;
                    replica->dataDeviceIds = {gpuId};
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    replica->Allocate(false);
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                }
                return replica.get();
            }

            Data *StageGpuInputReplica(const Data &input, int gpuId) {
                auto &replica = gpuInputReplicas[gpuId];
                bool stale = replica == nullptr ||
                    replica->dataType != input.dataType ||
                    replica->dims != input.dims ||
                    replica->cudaData == nullptr ||
                    GetPointerDeviceId(replica->cudaData) != gpuId;
                if (stale) {
                    replica.reset(new Data(input.dataType, input.dims));
                    replica->dataDevice = DataDevice::CUDA;
                    replica->dataDeviceIds = {gpuId};
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    replica->Allocate(false);
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                }
                AssertInFastLLM(
                    input.cpuData != nullptr,
                    "NUMA MoE cannot stage a CUDA input replica without CPU data.");
                int oriDevice = FastllmCudaGetDevice();
                if (oriDevice != gpuId) {
                    FastllmCudaSetDevice(gpuId);
                }
                FastllmCudaCopyFromHostToDevice(
                    replica->cudaData, input.cpuData, input.GetBytes());
                if (oriDevice != gpuId) {
                    FastllmCudaSetDevice(oriDevice);
                }
                return replica.get();
            }

            void *EnsureGpuOutputCopyStream(int gpuId) {
                if (gpuOutputCopyStream.get() == nullptr ||
                    gpuOutputCopyStream.get_deleter().device != gpuId) {
                    gpuOutputCopyStream.reset(nullptr);
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    gpuOutputCopyStream = std::unique_ptr<void, FastllmCudaStreamDestroyDeleter>(
                        FastllmCudaStreamCreate(true), FastllmCudaStreamDestroyDeleter {gpuId}
                    );
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                }
                return gpuOutputCopyStream.get();
            }

            void *EnsureInputCopyStream(int gpuId) {
                if (inputCopyStream.get() == nullptr ||
                    inputCopyStream.get_deleter().device != gpuId) {
                    inputCopyStream.reset(nullptr);
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    inputCopyStream = std::unique_ptr<
                        void, FastllmCudaStreamDestroyDeleter>(
                            FastllmCudaStreamCreate(true),
                            FastllmCudaStreamDestroyDeleter {gpuId});
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                }
                return inputCopyStream.get();
            }

            void *EnsureRouteCopyStream(int gpuId) {
                if (routeCopyStream.get() == nullptr ||
                    routeCopyStream.get_deleter().device != gpuId) {
                    routeCopyStream.reset(nullptr);
                    int oriDevice = FastllmCudaGetDevice();
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    routeCopyStream = std::unique_ptr<
                        void, FastllmCudaStreamDestroyDeleter>(
                            FastllmCudaStreamCreate(true),
                            FastllmCudaStreamDestroyDeleter {gpuId});
                    if (oriDevice != gpuId) {
                        FastllmCudaSetDevice(oriDevice);
                    }
                }
                return routeCopyStream.get();
            }
    #endif
    };
    // 每层一个 MoE 缓存，避免层间共享导致的数据竞争。缓存中包含 CUDA
    // staging buffers，因此不能依赖跨翻译单元的静态析构顺序：CUDA 内存池可能
    // 先被析构。使用进程生命周期的容器，并由 release_memory 在 CUDA 仍可用时显式清理。
    static std::map<std::pair<bool, int>, FastllmMoeDataManagerNumas> &
    GetNumasMoeRuntimeCache() {
        static auto *cache =
            new std::map<std::pair<bool, int>, FastllmMoeDataManagerNumas>();
        return *cache;
    }

    static FastllmMoeDataManagerNumas &GetNumasMoeRuntimeWorkspace(int workspace) {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        // References remain valid when another stage inserts its own slot.
        return GetNumasMoeRuntimeCache()[{HostMoeIsUnbound(), workspace}];
    }

    void ClearNumasMoeRuntimeCache() {
#ifdef USE_CUDA
        FastllmCudaNaiveClearExpertPrefill();
        for (auto &item : GetNumasMoeRuntimeCache()) {
            item.second.SynchronizeDecodeInputPrefetch();
            item.second.SynchronizeDecodeOutputCopy();
        }
#endif
        GetNumasMoeRuntimeCache().clear();
    }

    bool CanUseNumasMoeExactSmallBatch(int rows) {
        return rows > 1 && rows <= kNumasMoePrefetchMaxRows &&
            GetCPUInstructInfo()->hasAVX512BF16;
    }

    bool CanUseNumasMoeExactGgufBatch(int rows, Data *const *weights, int weightsBatch) {
        if (rows <= 1 || rows > kNumasMoePrefetchMaxRows ||
            !GetCPUInstructInfo()->hasAVX2 || !weights || weightsBatch < 4 ||
            !weights[2] || !weights[3] ||
            weights[2]->dataType != DATA_GGUF_FORMAT ||
            weights[3]->dataType != DATA_GGUF_FORMAT) return false;
        return CanRunNumasMoeDecodeExperts(weights, weightsBatch);
    }

    bool PrefetchNumasMoeDecodeInput(
            const Data &input, const Data &index, const Data &score,
            int layer) {
#ifndef USE_CUDA
        (void)input;
        (void)index;
        (void)score;
        (void)layer;
        return false;
#else
        auto isDenseMatrix = [](const Data &data) {
            return data.dims.size() == 2 && data.dims[0] > 0 &&
                data.dims[1] > 0 && data.strides.size() == 2 &&
                data.strides[1] == 1 &&
                data.strides[0] == (uint64_t)data.dims[1];
        };
        if (input.dataDevice != DataDevice::CUDA ||
            index.dataDevice != DataDevice::CUDA ||
            score.dataDevice != DataDevice::CUDA ||
            input.cudaData == nullptr || index.cudaData == nullptr ||
            score.cudaData == nullptr || input.multiDeviceData ||
            index.multiDeviceData || score.multiDeviceData ||
            !isDenseMatrix(input) || !isDenseMatrix(index) ||
            !isDenseMatrix(score) ||
            input.dims[0] > kNumasMoePrefetchMaxRows ||
            index.dims[0] != input.dims[0] ||
            score.dims != index.dims ||
            index.dataType != DataType::INT32 ||
            score.dataType != DataType::FLOAT32 ||
            (input.dataType != DataType::FLOAT32 &&
             input.dataType != DataType::FLOAT16 &&
             input.dataType != DataType::BFLOAT16)) {
            return false;
        }
        auto pointerDevice = [](const Data &data) {
            int device = GetPointerDeviceId(data.cudaData);
            return device >= 0 ? device :
                (data.dataDeviceIds.empty() ? FastllmCudaGetDevice() :
                 data.dataDeviceIds[0]);
        };
        const int device = pointerDevice(input);
        if (pointerDevice(index) != device || pointerDevice(score) != device) {
            return false;
        }

        FastllmMoeDataManagerNumas &workspace =
            GetNumasMoeRuntimeWorkspace(layer % 2);
        auto &pending = workspace.decodeInputPrefetch;
        if (pending.active) {
            // A pending copy should normally be consumed by the immediately
            // following MergeMOE.  Drain it before reusing the same parity
            // workspace so a fallback path cannot overwrite pinned memory.
            workspace.SynchronizeDecodeInputPrefetch();
        }

        FastllmCudaSetDevice(device);
        const size_t inputBytes = input.GetBytes();
        const size_t indexBytes = index.GetBytes();
        const size_t scoreBytes = score.GetBytes();
        uint8_t *staging = workspace.EnsurePinnedInput(
            inputBytes + indexBytes + scoreBytes);
        void *inputCopyStream = workspace.EnsureInputCopyStream(device);
        void *routeCopyStream = workspace.EnsureRouteCopyStream(device);
        void *sourceReadyEvent = workspace.EnsureInputSourceEvent(device);
        FastllmCudaEventRecordCurrentThread(sourceReadyEvent);
        FastllmCudaStreamWaitEvent(inputCopyStream, sourceReadyEvent);
        FastllmCudaStreamWaitEvent(routeCopyStream, sourceReadyEvent);

        uint8_t *inputHost = staging;
        uint8_t *indexHost = inputHost + inputBytes;
        uint8_t *scoreHost = indexHost + indexBytes;
        bool copied =
            FastllmCudaCopyFromDeviceToPinnedHostAsync(
                inputHost, input.cudaData, inputBytes, inputCopyStream) &&
            FastllmCudaCopyFromDeviceToPinnedHostAsync(
                indexHost, index.cudaData, indexBytes, routeCopyStream) &&
            FastllmCudaCopyFromDeviceToPinnedHostAsync(
                scoreHost, score.cudaData, scoreBytes, routeCopyStream);
        if (!copied) {
            FastllmCudaStreamSynchronize(routeCopyStream);
            FastllmCudaStreamSynchronize(inputCopyStream);
            return false;
        }

        pending.active = true;
        pending.device = device;
        pending.inputCuda = input.cudaData;
        pending.indexCuda = index.cudaData;
        pending.scoreCuda = score.cudaData;
        pending.inputBytes = inputBytes;
        pending.indexBytes = indexBytes;
        pending.scoreBytes = scoreBytes;
        pending.inputHost = inputHost;
        pending.indexHost = indexHost;
        pending.scoreHost = scoreHost;
        return true;
#endif
    }

    // CrossSwiglu 重排：将 a[n, m] 重排为 b[n, m]
    // b[0] = a[0], b[1] = a[n/2], b[2] = a[1], b[3] = a[n/2+1], ...
    // 即前半部分和后半部分行交错排列
    void CrossSwigluReorder(uint8_t *src, int k, size_t bytesPerRow, std::vector<uint8_t> &dst) {
        dst.resize((size_t)k * bytesPerRow);
        int half = k / 2;
        for (int i = 0; i < half; i++) {
            memcpy(dst.data() + (size_t)(2 * i) * bytesPerRow, 
                   src + (size_t)i * bytesPerRow, bytesPerRow);
            memcpy(dst.data() + (size_t)(2 * i + 1) * bytesPerRow, 
                   src + (size_t)(half + i) * bytesPerRow, bytesPerRow);
        }
    }

    namespace {
        using NumaMask = std::unique_ptr<bitmask, decltype(&numa_bitmask_free)>;

        // Each NUMA shard starts on a new page, including when the last row is partial.
        bool MoeMatrixSpan(size_t shardBytes, int count, size_t &stride, size_t &bytes) {
            const size_t page = getpagesize();
            if (count <= 0 || !shardBytes || shardBytes > SIZE_MAX - page) return false;
            stride = (shardBytes + page - 1) / page * page;
            if (size_t(count - 1) > (SIZE_MAX - 63 - shardBytes) / stride) return false;
            bytes = (count - 1) * stride + shardBytes;
            return true;
        }

        struct NumasMoeWeightArena {
            size_t bytes;
            size_t mappingBytes = 0;
            NumaMask placement{nullptr, numa_bitmask_free};
            std::vector<uint8_t*> nodes;
            std::vector<bool> pinned;

            NumasMoeWeightArena(size_t bytes, int count)
                : bytes(bytes), nodes(count, nullptr), pinned(count, false) {}

            ~NumasMoeWeightArena() {
                for (size_t node = 0; node < nodes.size(); ++node) {
                    if (nodes[node] == nullptr) continue;
#ifdef USE_CUDA
                    if (pinned[node]) FastllmCudaHostUnregister(nodes[node]);
#endif
                    // allocate_aligned_numa reserves 63 extra bytes for alignment.
                    if (!mappingBytes) free_aligned_numa(nodes[node], bytes + 63);
                }
                if (mappingBytes) free_aligned_numa(nodes[0], mappingBytes + 63);
            }

            // All copy workers have joined. Changing policy without MPOL_MF_MOVE
            // coalesces shard VMAs while leaving their resident pages in place.
            void FinishPlacement() {
                if (placement) {
                    mbind(nodes[0], mappingBytes, MPOL_BIND, placement->maskp, placement->size, 0);
                    placement.reset(); // On failure the per-node bindings remain valid.
                }
            }
        };

        std::shared_ptr<NumasMoeWeightArena> AllocateMoeBatchArena(size_t shardBytes, int count) {
            size_t stride, span;
            if (count > 1 && !HostMoeIsUnbound() && MoeMatrixSpan(shardBytes, count, stride, span)) {
                auto arena = std::make_shared<NumasMoeWeightArena>(shardBytes, count);
                {
                    HostMoePlacementScope unbound(true);
                    arena->nodes[0] = static_cast<uint8_t*>(allocate_aligned_numa(span, 0));
                }
                if (arena->nodes[0]) {
                    arena->mappingBytes = span;
                    arena->placement.reset(numa_allocate_nodemask());
                    NumaMask single(numa_allocate_nodemask(), numa_bitmask_free);
                    bool bound = arena->placement && single;
#ifdef MADV_NOHUGEPAGE
                    bound = bound && madvise(arena->nodes[0], span, MADV_NOHUGEPAGE) == 0;
#endif
                    for (int i = 0; bound && i < count; ++i) {
                        const int node = GetNumasPhysicalNode(i);
                        if (node < 0 || static_cast<unsigned>(node) >= single->size) {
                            bound = false;
                            break;
                        }
                        arena->nodes[i] = arena->nodes[0] + i * stride;
                        numa_bitmask_clearall(single.get());
                        numa_bitmask_setbit(single.get(), node);
                        numa_bitmask_setbit(arena->placement.get(), node);
                        const size_t bindBytes = i == 0 ? span : shardBytes;
                        bound = mbind(arena->nodes[i], bindBytes, MPOL_BIND, single->maskp, single->size, 0) == 0;
                        // Fault the first page on node zero before splitting policies.
                        // The split VMAs then inherit one anonymous-memory identity
                        // and can merge again after parallel workers fault their rows.
                        if (bound && i == 0) *static_cast<volatile uint8_t*>(arena->nodes[0]) = 0;
                    }
                    if (bound) return arena;
                }
            }
            auto arena = std::make_shared<NumasMoeWeightArena>(shardBytes, count);
            for (int i = 0; i < count; ++i) {
                arena->nodes[i] = static_cast<uint8_t*>(allocate_aligned_numa(shardBytes, i));
                if (!arena->nodes[i]) return nullptr;
            }
            return arena;
        }

        struct NumasMoeWeightArenaOwners {
            std::mutex mutex;
            std::unordered_map<const Data*, std::shared_ptr<NumasMoeWeightArena>> weights;
        };

        NumasMoeWeightArenaOwners &GetNumasMoeWeightArenaOwners() {
            // Data can be destroyed during static teardown. Keep the registry
            // alive; each arena is released when its last owning Data retires.
            static auto *owners = new NumasMoeWeightArenaOwners;
            return *owners;
        }

        class ScopedMoeThreadPolicy {
            NumaMask saved{numa_allocate_nodemask(), numa_bitmask_free};
            int mode = MPOL_DEFAULT;
            bool changed = false;
            bool available;
        public:
            ScopedMoeThreadPolicy()
                : available(saved && get_mempolicy(&mode, saved->maskp, saved->size, nullptr, 0) == 0 &&
                            (mode == MPOL_DEFAULT || mode == MPOL_BIND || mode == MPOL_PREFERRED ||
                             mode == MPOL_LOCAL)) {}

            bool bind(const bitmask &node) {
                if (!available || set_mempolicy(MPOL_BIND, node.maskp, node.size) != 0) return false;
                changed = true;
                return true;
            }
            bool restore() {
                if (!changed) return true;
                const bool empty = mode == MPOL_DEFAULT || mode == MPOL_LOCAL;
                if (set_mempolicy(mode, empty ? nullptr : saved->maskp, empty ? 0 : saved->size) != 0)
                    return false;
                changed = false;
                return true;
            }
            ~ScopedMoeThreadPolicy() {
                if (!restore()) perror("FastLLM: cannot restore MoE loader thread memory policy");
            }
        };

        // The CPU packer first-touches each page on its target node. A common policy
        // on the populated mapping keeps one VMA per matrix and one CUDA registration.
        template<class WriteShard>
        bool StoreHostMoeMatrix(Data &weight, size_t shardBytes, int numaShards, bool pin,
                                const WriteShard &write) {
            if (shardBytes == 0 || numaShards < 0) return false;
            const int count = std::max(numaShards, 1);
            size_t stride, bytes;
            if (!MoeMatrixSpan(shardBytes, count, stride, bytes)) return false;
            auto arena = std::make_shared<NumasMoeWeightArena>(bytes, 1);
            {
                HostMoePlacementScope unbound(true);
                arena->nodes[0] = static_cast<uint8_t*>(allocate_aligned_numa(bytes, 0));
            }
            if (!arena->nodes[0]) return false;
#ifdef MADV_NOHUGEPAGE
            // A transparent huge page must not take in the next node's shard
            // on its first page fault, even on machines using THP=always.
            if (count > 1 && madvise(arena->nodes[0], bytes, MADV_NOHUGEPAGE) != 0) return false;
#endif
            std::vector<uint8_t*> shards(count);
            for (int i = 0; i < count; ++i) shards[i] = arena->nodes[0] + i * stride;

            if (numaShards == 0) {
                write(0, shards[0]);
            } else {
                NumaMask nodes(numa_allocate_nodemask(), numa_bitmask_free);
                NumaMask single(numa_allocate_nodemask(), numa_bitmask_free);
                if (!nodes || !single) return false;
                ScopedMoeThreadPolicy policy;
                for (int i = 0; i < count; ++i) {
                    int physical = GetNumasPhysicalNode(i);
                    if (physical < 0 || static_cast<unsigned>(physical) >= nodes->size) return false;
                    numa_bitmask_setbit(nodes.get(), physical);
                    numa_bitmask_clearall(single.get());
                    numa_bitmask_setbit(single.get(), physical);
                    // Retain explicit shard binding when task policies are restricted.
                    if (!policy.bind(*single) &&
                        mbind(shards[i], i == 0 ? bytes : shardBytes, MPOL_BIND, single->maskp, single->size, 0) != 0)
                        return false;
                    write(i, shards[i]);
                }
                if (!policy.restore()) return false;
                if (mbind(arena->nodes[0], bytes, MPOL_BIND, nodes->maskp, nodes->size, 0) != 0)
                    return false;
            }
#ifdef USE_CUDA
            if (pin) {
                arena->pinned[0] = FastllmCudaHostRegister(arena->nodes[0], bytes);
                if (!arena->pinned[0] && count > 1) {
                    // Retry in place. A registration limit must not multiply mappings
                    // or force another copy of an already placed expert matrix.
                    arena->pinned.resize(count, false);
                    arena->nodes = shards;
                    arena->mappingBytes = bytes;
                    for (int i = 0; i < count; ++i) {
                        if (FastllmCudaHostRegister(shards[i], shardBytes)) {
                            arena->pinned[i] = true;
                            continue;
                        }
                        for (int j = 0; j < i; ++j) {
                            FastllmCudaHostUnregister(shards[j]);
                            arena->pinned[j] = false;
                        }
                        break;
                    }
                }
            }
#endif
            auto &owners = GetNumasMoeWeightArenaOwners();
            std::lock_guard<std::mutex> lock(owners.mutex);
            AssertInFastLLM(owners.weights.emplace(&weight, arena).second,
                            "Host MoE matrix already owns registered storage.");
            weight.numasData.swap(shards);
            weight.isPinned = arena->pinned.back();
            return true;
        }
    }

    static void RegisterNumasImpl(fastllm::Data *data,
                                  const std::string &weightType,
                                  bool allowPinned) {
        auto *numaConfig = GetNumaConfig();
        if (data == nullptr) {
            return;
        }
        if (data->numasData.size() == 0) {
            data->numasNVFP4AllScalesFuseMagic = false;
            data->numasData.resize(numaConfig->numaCnt);

            int k = data->dims[0], m = data->dims[1];
            if (k % numaConfig->numaCnt != 0) {
                ErrorInFastLLM("Linear weight's size %% numaCnt != 0.");
            }
            int kPerNuma = k / numaConfig->numaCnt;

            bool isCrossSwiglu = (weightType == "linearSwiglu");
            bool usePinned = allowPinned &&
                             MoeEnvConfig::GetInstance().GetPinnedWeight();

            bool allPinned = usePinned;
            std::vector<void *> registrations;
            auto allocFunc = [&](size_t size, int node) -> void* {
                void *ptr = allocate_aligned_numa(size, node);
                AssertInFastLLM(ptr != nullptr, "NUMA weight allocation failed.\n");
#ifdef USE_CUDA
                if (usePinned) {
                    if (FastllmCudaHostRegister(ptr, size)) registrations.push_back(ptr);
                    else allPinned = false;
                }
#else
                allPinned = false;
#endif
                return ptr;
            };

            auto writeShards = [&](size_t size, const auto &write) {
                if (allowPinned && !HostMoeIsUnbound() && numaConfig->numaCnt > 1 &&
                    StoreHostMoeMatrix(*data, size, numaConfig->numaCnt, usePinned, write)) {
                    allPinned = data->isPinned;
                    return;
                }
                for (int node = 0; node < numaConfig->numaCnt; ++node) {
                    data->numasData[node] = static_cast<uint8_t*>(allocFunc(size, node));
                    write(node, data->numasData[node]);
                }
            };

            if (data->dataType == DataType::DATA_GGUF_FORMAT) {
                // GGUF格式需要先交错存储，然后再repack
                // 因为repack会将多行打包在一起，打包后行之间的数据互相依赖，无法再做行交错
                size_t bytesPerRow = GetDataBytes((DataType)((int)data->dataType + data->ggmlType), 1, m);
                if (isCrossSwiglu) {
                    std::vector<uint8_t> reordered;
                    CrossSwigluReorder(data->cpuData, k, bytesPerRow, reordered);
                    memcpy(data->cpuData, reordered.data(), (size_t)k * bytesPerRow);
                }
                // 交错存储完成后再repack
                data->Repack();
                // repack后bytesPerRow可能变化，重新获取
                bytesPerRow = GetDataBytes((DataType)((int)data->dataType + data->ggmlType), 1, m);
                uint8_t *srcData = data->cpuData;
                writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                    memcpy(dst, srcData + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                });
            } else {
                data->Repack();

                if (data->dataType == DataType::FLOAT32 ||
                    data->dataType == DataType::BFLOAT16 ||
                    data->dataType == DataType::FLOAT16 ||
                    data->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                    data->dataType == DataType::FP8_E4M3_PERCHANNEL ||
                    data->dataType == DataType::INT8_PERCHANNEL ||
                    data->dataType == DataType::INT4_PERCHANNEL ||
                    data->dataType == DataType::INT4_GROUP128 ||
                    data->dataType == DataType::NVFP4_BLOCK_16 ||
                    data->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                    data->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
                    data->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
                    data->dataType == DataType::INT4_GROUP32) {
                    size_t bytesPerRow = GetDataBytes(data->dataType, 1, m);
                    uint8_t *srcData = data->cpuData;
                    std::vector<uint8_t> reordered;
                    if (isCrossSwiglu) {
                        CrossSwigluReorder(data->cpuData, k, bytesPerRow, reordered);
                        srcData = reordered.data();
                    }
                    if (data->dataType ==
                        DataType::NVFP4_BLOCK_32_E8M0) {
                        data->numasNVFP4AllScalesFuseMagic =
                            NumasNVFP4Block32AllScalesFuseMagic(
                                srcData, k, m);
                    }
                    writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                        memcpy(dst, srcData + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                    });
                } else if (data->dataType == DataType::FP8_E4M3) {
                    std::vector <uint8_t> fp8Packed;
                    if (data->blockM == 128) {
                        data->dataType = DataType::FP8_E4M3_BLOCK_128;
                    } else if (data->blockM == m) {
                        data->dataType = DataType::FP8_E4M3_PERCHANNEL;
                    } else {
                        ErrorInFastLLM("RegisterNumas can't support fp8 with blockM = " + std::to_string(data->blockM));    
                    }

                    PackHostFp8Matrix(*data, fp8Packed);
                    size_t bytesPerRow = GetDataBytes(data->dataType, 1, m);
                    if (isCrossSwiglu) {
                        std::vector<uint8_t> reordered;
                        CrossSwigluReorder(fp8Packed.data(), k, bytesPerRow, reordered);
                        fp8Packed.swap(reordered);
                    }
                    writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                        memcpy(dst, fp8Packed.data() + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                    });
                } else if (data->dataType ==
                           DataType::NVFP4_BLOCK_16_E4M3) {
                    uint8_t *scaleBytes = GetNVFP4ScaleData(*data);
                    const int sourceBlockK = data->blockK;
                    const int sourceBlockM = data->blockM;
                    AssertInFastLLM(
                        sourceBlockK > 0 && sourceBlockM == 16 &&
                        scaleBytes != nullptr && !data->scales.empty(),
                        "RegisterNumas received invalid compact E4M3 NVFP4 metadata.\n");
                    data->dataType = DataType::NVFP4_BLOCK_16_E4M3_PACKED;
                    const size_t packedBytesPerRow =
                        GetDataBytes(data->dataType, 1, m);
                    writeShards(kPerNuma * packedBytesPerRow, [&](int i, uint8_t *dst) {
                        PackCompactE4M3NVFP4Block16Rows(
                            k, m, data->cpuData, scaleBytes, data->scales,
                            sourceBlockK, sourceBlockM,
                            dst, i * kPerNuma, kPerNuma,
                            isCrossSwiglu, false, true);
                    });
                    data->blockK = 1;
                    data->blockM = 16;
                } else if (data->dataType == DataType::NVFP4) {
                    if (data->blockM < 16 || (data->blockM % 16 != 0 && data->blockM != m)) {
                        ErrorInFastLLM("RegisterNumas can't support nvfp4 with blockM = " + std::to_string(data->blockM));
                    }
                    float *scaleFloats = data->scales.empty() ? nullptr : data->scales.data();
                    uint8_t *scaleBytes = GetNVFP4ScaleData(*data);
                    AssertInFastLLM(scaleFloats != nullptr || scaleBytes != nullptr,
                                    "RegisterNumas can't find nvfp4 scale data.");
                    if (scaleBytes != nullptr) {
                        const bool useBlock32 = data->blockM == 32 &&
                            NumasNvfp4Block32Available();
                        data->dataType = useBlock32 ?
                            DataType::NVFP4_BLOCK_32_E8M0 :
                            DataType::NVFP4_BLOCK_16_E8M0;
                        data->numasNVFP4AllScalesFuseMagic = useBlock32;
                        const size_t packedBytesPerRow =
                            GetDataBytes(data->dataType, 1, m);
                        writeShards(kPerNuma * packedBytesPerRow, [&](int i, uint8_t *dst) {
                            if (useBlock32) {
                                Nvfp4ToFastllmNVFP4_BLOCK32_E8M0_Rows(
                                    k, m, (uint8_t*)data->cpuData,
                                    scaleBytes, data->blockK, data->blockM,
                                    dst, i * kPerNuma,
                                    kPerNuma, isCrossSwiglu,
                                    &data->numasNVFP4AllScalesFuseMagic);
                            } else {
                                Nvfp4ToFastllmNVFP4_BLOCK16_E8M0_Rows(
                                    k, m, (uint8_t*)data->cpuData,
                                    scaleBytes, data->blockK, data->blockM,
                                    dst, i * kPerNuma,
                                    kPerNuma, isCrossSwiglu);
                            }
                        });
                    } else {
                        std::vector<uint8_t> nvfp4Packed;
                        Nvfp4ToFastllmNVFP4_BLOCK16(1, k, m, (uint8_t*)data->cpuData, scaleFloats, scaleBytes, data->blockK, data->blockM, nvfp4Packed);
                        data->dataType = DataType::NVFP4_BLOCK_16;
                        size_t packedBytesPerRow = GetDataBytes(DataType::NVFP4_BLOCK_16, 1, m);
                        if (isCrossSwiglu) {
                            std::vector<uint8_t> reordered;
                            CrossSwigluReorder(nvfp4Packed.data(), k, packedBytesPerRow, reordered);
                            nvfp4Packed.swap(reordered);
                        }
                        writeShards(kPerNuma * packedBytesPerRow, [&](int i, uint8_t *dst) {
                            memcpy(dst, nvfp4Packed.data() + (size_t)i * kPerNuma * packedBytesPerRow, kPerNuma * packedBytesPerRow);
                        });
                    }
                } else if (data->dataType == DataType::INT8) {
                    std::vector <uint8_t> int8Packed;
                    Int8ToFastllmInt8PerchannelPacked(1, k, m, (uint8_t*)data->cpuData, data->zeros.data(), data->scales.data(), int8Packed);
                    data->dataType = DataType::INT8_PERCHANNEL;

                    size_t bytesPerRow = GetDataBytes(data->dataType, 1, m);
                    if (isCrossSwiglu) {
                        std::vector<uint8_t> reordered;
                        CrossSwigluReorder(int8Packed.data(), k, bytesPerRow, reordered);
                        int8Packed.swap(reordered);
                    }
                    writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                        memcpy(dst, int8Packed.data() + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                    });
                } else if (data->dataType == DataType::INT4_NOZERO) {
                    std::vector <uint8_t> int4Packed;
                    Int4ToFastllmInt4PerchannelPacked(1, k, m, (uint8_t*)data->cpuData, data->mins.data(), data->scales.data(), int4Packed);
                    data->dataType = DataType::INT4_PERCHANNEL;

                    size_t bytesPerRow = GetDataBytes(data->dataType, 1, m);
                    if (isCrossSwiglu) {
                        std::vector<uint8_t> reordered;
                        CrossSwigluReorder(int4Packed.data(), k, bytesPerRow, reordered);
                        int4Packed.swap(reordered);
                    }
                    writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                        memcpy(dst, int4Packed.data() + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                    });
                } else if (data->dataType == DataType::INT4_GROUP) {
                    if (m % data->groupCnt > 0) {
                        ErrorInFastLLM("RegisterNumas can't support data type int4g when m % groupCnt > 0.");
                    }

                    std::vector <uint8_t> int4Packed;
                    if (data->groupCnt == 128) {
                        int groups = m / data->groupCnt;
                        Int4ToFastllmInt4PerchannelPacked(
                            1, k * groups, data->groupCnt, (uint8_t*)data->cpuData,
                            data->mins.data(), data->scales.data(), int4Packed);
                        data->dataType = DataType::INT4_GROUP128;
                    } else if (data->groupCnt == 32) {
                        Int4ToFastllmInt4Group32Compact(
                            k, m, (const uint8_t*)data->cpuData,
                            data->mins.data(),
                            data->scales.data(), int4Packed);
                        data->dataType = DataType::INT4_GROUP32;
                    } else {
                        ErrorInFastLLM("RegisterNumas can't support data type " + GetDataTypeName(data->dataType));
                    }

                    size_t bytesPerRow = GetDataBytes(data->dataType, 1, m);
                    if (isCrossSwiglu) {
                        std::vector<uint8_t> reordered;
                        CrossSwigluReorder(int4Packed.data(), k, bytesPerRow, reordered);
                        int4Packed.swap(reordered);
                    }
                    writeShards(kPerNuma * bytesPerRow, [&](int i, uint8_t *dst) {
                        memcpy(dst, int4Packed.data() + (size_t)i * kPerNuma * bytesPerRow, kPerNuma * bytesPerRow);
                    });
                } else {
                    ErrorInFastLLM("RegisterNumas can't support data type " + GetDataTypeName(data->dataType));
                }
            }
            data->expansionBytes = data->GetBytes();
            // A failed registration is ordinary RAM, not a mapped source.
            // Release partial pins so small graph/transfer buffers keep room.
#ifdef USE_CUDA
            if (!allPinned) for (void *ptr : registrations) FastllmCudaHostUnregister(ptr);
#endif
            data->isPinned = allPinned;
        }

        if (data->dataType == DataType::INT4_GROUP32) {
            std::vector<float>().swap(data->scales);
            std::vector<float>().swap(data->mins);
            std::vector<int>().swap(data->zeros);
            std::vector<int>().swap(data->weightSum);
        }

        delete[] data->cpuData;
        data->cpuData = nullptr;
    }

    void RegisterNumas(fastllm::Data *data, std::string weightType) {
        if (data->dataType == EXL3) {
            AssertInFastLLM(weightType == "linear" || weightType == "linearColumn" || weightType == "linearSwiglu",
                "EXL3 NUMA registration requires a linear projection.");
            RegisterNumasMoeWeightBatch({{data, weightType}});
            return;
        }
        RegisterNumasImpl(data, weightType, true);
    }

    void DynamicScheduleTasks(std::vector<std::vector<MultiThreadBaseOp*>> &ops, bool deleteTasks);

    namespace {
        struct NumasBatchRowShardOp : MultiThreadBaseOp {
            Data *weight; uint8_t *destination; int node, nodes;
            NumasBatchRowShardOp(Data *w, uint8_t *d, int n, int count)
                : weight(w), destination(d), node(n), nodes(count) {}
            void Run() override { Exl3CopyRowShard(*weight, destination, node, nodes); }
        };
        struct NumasBatchMemcpyOp : MultiThreadBaseOp {
            uint8_t *dst;
            const uint8_t *src;
            size_t bytes;

            NumasBatchMemcpyOp(uint8_t *dst, const uint8_t *src, size_t bytes)
                : dst(dst), src(src), bytes(bytes) {}

            void Run() override {
                memcpy(dst, src, bytes);
            }
        };


    }

    void ReleaseNumasMoeWeightArena(Data *weight) {
        if (weight == nullptr || weight->numasData.empty()) return;
        auto &owners = GetNumasMoeWeightArenaOwners();
        std::shared_ptr<NumasMoeWeightArena> retired;
        {
            std::lock_guard<std::mutex> guard(owners.mutex);
            auto it = owners.weights.find(weight);
            if (it == owners.weights.end()) return;
            retired = std::move(it->second);
            owners.weights.erase(it);
        }
        weight->numasData.clear();
        weight->isPinned = false;
        // Unregister/free outside the registry lock. Other tensors may still
        // own slices of this arena, so never free an individual slice.
    }

    void RegisterNumasMoeWeightBatch(
            const std::vector<std::pair<Data*, std::string>> &weights,
            const std::function<void(size_t)> &onProgress) {
        auto *config = GetNumaConfig();
        const bool usePinned = MoeEnvConfig::GetInstance().GetPinnedWeight();
        bool registered = false;
        size_t retainedReleaseBytes = 0;
        // Most payload pages are returned directly. Bound the remaining edge
        // pages (or failed discards) instead of repeatedly scanning every arena.
        constexpr size_t retainedReleaseLimit = 8ULL * 1024 * 1024;
        auto trimReleasedBuffers = [&](bool force) {
#if defined(__linux__) && defined(__GLIBC__)
            if (force || retainedReleaseBytes >= retainedReleaseLimit) {
                malloc_trim(0);
                retainedReleaseBytes = 0;
            }
#endif
        };
        struct Entry {
            Data *weight;
            size_t offset, shardBytes;
            bool interleave;
            uint8_t *block32Scales;
            std::vector<uint8_t> tileScalesSafe;
        };
        struct PackBlock32RowsOp : MultiThreadBaseOp {
            const Entry &entry;
            uint8_t *dst;
            int firstRow, rows;
            uint8_t &scalesSafe;

            PackBlock32RowsOp(const Entry &entry, uint8_t *dst, int firstRow, int rows, uint8_t &scalesSafe)
                : entry(entry), dst(dst), firstRow(firstRow), rows(rows), scalesSafe(scalesSafe) {}
            void Run() override {
                const Data &w = *entry.weight;
                bool safe = true;
                Nvfp4ToFastllmNVFP4_BLOCK32_E8M0_Rows(w.dims[0], w.dims[1], w.cpuData,
                    entry.block32Scales, w.blockK, w.blockM, dst, firstRow, rows, entry.interleave, &safe);
                scalesSafe = safe;
            }
        };
        struct PrepareWeightOp : MultiThreadBaseOp {
            Data *weight;
            bool interleave;
            PrepareWeightOp(Data *weight, bool interleave)
                : weight(weight), interleave(interleave) {}
            void Run() override {
                if (interleave) {
                    const int rows = weight->dims[0], columns = weight->dims[1];
                    const size_t rowBytes = GetDataBytes(weight->GetDataType(), 1, columns);
                    std::vector<uint8_t> reordered;
                    CrossSwigluReorder(weight->cpuData, rows, rowBytes, reordered);
                    memcpy(weight->cpuData, reordered.data(), rows * rowBytes);
                } else {
                    if (weight->dataType != EXL3) weight->Repack();
                }
            }
        };
        struct ReleaseSourceOp : MultiThreadBaseOp {
            const std::vector<Entry> &entries;
            size_t begin, end, retainedBytes = 0;
            ReleaseSourceOp(const std::vector<Entry> &entries, size_t begin, size_t end)
                : entries(entries), begin(begin), end(end) {}
            void Run() override {
                for (size_t i = begin; i < end; ++i) {
                    Data *weight = entries[i].weight;
                    const size_t sourceBytes = weight->GetBytes();
                    retainedBytes += sourceBytes -
                        detail::DiscardUnusedHostBufferPages(weight->cpuData, sourceBytes);
                    delete[] weight->cpuData;
                    weight->cpuData = nullptr;
                }
            }
        };
        std::vector<Entry> entries;
        size_t arenaBytes = 0;
        std::set<Data*> seen;
        // Bound source duplication and pin-registration metadata. Older Linux
        // kernels allocate a contiguous page-pointer array in get_user_pages;
        // a 256 MiB registration needs 512 KiB of contiguous kernel memory and
        // can fail on a fragmented, nearly full node. Keep ordinary batches
        // at 64 MiB; a single larger tensor still gets its own arena.
        constexpr size_t batchBytes = 64ULL * 1024 * 1024;
        auto flush = [&]() {
            if (entries.empty()) return;
            // Each task owns a distinct tensor. Keep the interleave -> repack
            // ordering, while preparing independent experts on NUMA workers.
            auto prepare = [&](bool interleave) {
                std::vector<PrepareWeightOp> storage;
                storage.reserve(entries.size());
                std::vector<std::vector<MultiThreadBaseOp*>> ops(config->numaCnt);
                size_t task = 0;
                for (const Entry &entry : entries) {
                    if (entry.block32Scales || (interleave && !entry.interleave)) continue;
                    storage.emplace_back(entry.weight, interleave);
                    ops[task++ % config->numaCnt].push_back(&storage.back());
                }
                if (task != 0) DynamicScheduleTasks(ops, false);
            };
            prepare(true);
            prepare(false);
            // Recompute the shard layout after repack, as in RegisterNumas.
            arenaBytes = 0;
            for (Entry &entry : entries) {
                arenaBytes = (arenaBytes + 63) & ~(size_t)63;
                entry.offset = arenaBytes;
                entry.shardBytes = entry.weight->dataType == EXL3 ? entry.weight->GetBytes() / config->numaCnt :
                    (entry.weight->dims[0] / config->numaCnt) * GetDataBytes(entry.block32Scales ? NVFP4_BLOCK_32_E8M0 : entry.weight->GetDataType(), 1, entry.weight->dims[1]);
                arenaBytes += entry.shardBytes;
            }
            // Lazy registration can present just one GGUF or EXL3 matrix. Keep
            // the single-registration shortcut for eligible individual matrices.
            if (entries.size() == 1 && config->numaCnt > 1 && !HostMoeIsUnbound() &&
                (!usePinned || arenaBytes <= batchBytes / config->numaCnt)) {
                const Entry &entry = entries.front();
                Data &weight = *entry.weight;
                auto write = [&](int node, uint8_t *dst) {
                    if (weight.dataType == EXL3)
                        Exl3CopyRowShard(weight, dst, node, config->numaCnt);
                    else
                        memcpy(dst, weight.cpuData + node * entry.shardBytes, entry.shardBytes);
                };
                if (StoreHostMoeMatrix(weight, entry.shardBytes, config->numaCnt, usePinned, write)) {
                    ReleaseSourceOp release(entries, 0, 1);
                    release.Run();
                    retainedReleaseBytes += release.retainedBytes;
                    trimReleasedBuffers(false);
                    weight.expansionBytes = weight.GetBytes();
                    registered = true;
                    entries.clear();
                    arenaBytes = 0;
                    return;
                }
            }
            auto arena = AllocateMoeBatchArena(arenaBytes, config->numaCnt);
            AssertInFastLLM(arena != nullptr, "NUMA MoE weight arena allocation failed.\n");
            // Copy and retire sources in smaller waves. An entire arena still
            // gets one CUDA registration, but no longer needs to coexist with
            // all of its source pages. This leaves headroom for unreleased edge
            // pages without exceeding the arena duplication budget.
            constexpr size_t copyWaveBytes = 32ULL * 1024 * 1024;
            for (size_t begin = 0; begin < entries.size();) {
                size_t end = begin, waveBytes = 0;
                do {
                    waveBytes += entries[end].shardBytes * config->numaCnt;
                    ++end;
                } while (end < entries.size() && waveBytes < copyWaveBytes &&
                         entries[end].shardBytes * config->numaCnt <= copyWaveBytes - waveBytes);
                {
                    std::vector<std::vector<MultiThreadBaseOp*>> copyOps(config->numaCnt);
                    for (size_t i = begin; i < end; ++i) {
                        Entry &entry = entries[i];
                        if (entry.block32Scales) {
                            // Unbound host weights have one shard. Tile whole rows so that even
                            // a single tensor can use the decode pool, without a staging buffer.
                            const int rows = entry.weight->dims[0];
                            const size_t rowBytes = entry.shardBytes / rows;
                            const int tileRows = std::max<size_t>(1, (512 * 1024) / rowBytes);
                            entry.tileScalesSafe.resize((rows + tileRows - 1) / tileRows);
                            uint8_t *dst = arena->nodes[0] + entry.offset;
                            for (int row = 0; row < rows; row += tileRows) {
                                copyOps[0].push_back(new PackBlock32RowsOp(entry, dst + row * rowBytes,
                                    row, std::min(tileRows, rows - row), entry.tileScalesSafe[row / tileRows]));
                            }
                            continue;
                        }
                        for (int node = 0; node < config->numaCnt; ++node) {
                            if (entry.weight->dataType == EXL3)
                                copyOps[node].push_back(new NumasBatchRowShardOp(entry.weight,
                                    arena->nodes[node] + entry.offset, node, config->numaCnt));
                            else copyOps[node].push_back(new NumasBatchMemcpyOp(
                                arena->nodes[node] + entry.offset,
                                entry.weight->cpuData + node * entry.shardBytes,
                                entry.shardBytes));
                        }
                    }
                    DynamicScheduleTasks(copyOps, true);
                }
                {
                    // All node copies have joined before any source is touched.
                    // Independent source allocations can return their pages in
                    // parallel using the existing workers (no new thread pool).
                    // A few coarse tasks amortize scheduling and limit the
                    // number of concurrent kernel page-reclamation operations.
                    const size_t maxTasks = 4 * config->numaCnt;
                    const size_t perTask = (end - begin + maxTasks - 1) / maxTasks;
                    std::vector<ReleaseSourceOp> storage;
                    storage.reserve(maxTasks);
                    std::vector<std::vector<MultiThreadBaseOp*>> releaseOps(config->numaCnt);
                    size_t task = 0;
                    for (size_t i = begin; i < end; i += perTask) {
                        storage.emplace_back(entries, i, std::min(end, i + perTask));
                        releaseOps[task++ % config->numaCnt].push_back(&storage.back());
                    }
                    DynamicScheduleTasks(releaseOps, false);
                    for (const ReleaseSourceOp &op : storage) {
                        retainedReleaseBytes += op.retainedBytes;
                    }
                    trimReleasedBuffers(false);
                }
                begin = end;
            }
            arena->FinishPlacement();
            // Populate pages before pinning the complete arena, as before.
#ifdef USE_CUDA
            if (usePinned) {
                for (int node = 0; node < config->numaCnt; ++node) {
                    arena->pinned[node] = FastllmCudaHostRegister(arena->nodes[node], arenaBytes);
                }
            }
#endif
            auto allPinned = [](const std::shared_ptr<NumasMoeWeightArena> &owner) {
                return std::all_of(owner->pinned.begin(), owner->pinned.end(),
                                   [](bool value) { return value; });
            };
            std::vector<std::shared_ptr<NumasMoeWeightArena>> entryArenas(entries.size(), arena);
            std::vector<size_t> entryOffsets;
            entryOffsets.reserve(entries.size());
            for (const Entry &entry : entries) entryOffsets.push_back(entry.offset);
#ifdef USE_CUDA
            if (usePinned && !allPinned(arena)) {
                // A large registration can fail even when smaller registrations
                // succeed. Split at tensor boundaries: an expert must remain in
                // one CUDA mapping for its device pointer and DMA source to be
                // contiguous. Keep the original arena alive until every retry
                // has copied its bytes; the original source tensors are retired.
                size_t recovered = 0;
                std::function<void(size_t, size_t)> retry = [&](size_t begin, size_t end) {
                    const size_t offset = entries[begin].offset;
                    const size_t bytes = entries[end - 1].offset +
                        entries[end - 1].shardBytes - offset;
                    auto smaller = AllocateMoeBatchArena(bytes, config->numaCnt);
                    if (smaller) {
                        for (int node = 0; node < config->numaCnt; ++node)
                            memcpy(smaller->nodes[node], arena->nodes[node] + offset, bytes);
                        smaller->FinishPlacement();
                        for (int node = 0; node < config->numaCnt; ++node)
                            smaller->pinned[node] = FastllmCudaHostRegister(smaller->nodes[node], bytes);
                    }
                    if (smaller && allPinned(smaller)) {
                        for (size_t i = begin; i < end; ++i) {
                            entryArenas[i] = smaller;
                            entryOffsets[i] = entries[i].offset - offset;
                        }
                        recovered += end - begin;
                        return;
                    }
                    // Retire partial registrations before trying smaller ranges.
                    // An unsplittable failure retains the original CPU fallback.
                    smaller.reset();
                    if (end - begin > 1) {
                        const size_t middle = begin + (end - begin) / 2;
                        retry(begin, middle);
                        retry(middle, end);
                    }
                };
                if (entries.size() > 1) {
                    const size_t middle = entries.size() / 2;
                    retry(0, middle);
                    retry(middle, entries.size());
                } else {
                    retry(0, 1);
                }
                printf("NUMA MoE arena registration retry: %zu/%zu weights recovered.\n",
                       recovered, entries.size());
            }
#endif
            {
                auto &owners = GetNumasMoeWeightArenaOwners();
                std::lock_guard<std::mutex> guard(owners.mutex);
                owners.weights.reserve(owners.weights.size() + entries.size());
                for (size_t i = 0; i < entries.size(); ++i) {
                    const Entry &entry = entries[i];
                    const auto &owner = entryArenas[i];
                    Data *weight = entry.weight;
                    weight->numasData.resize(config->numaCnt);
                    owners.weights.emplace(weight, owner);
                    for (int node = 0; node < config->numaCnt; ++node) {
                        weight->numasData[node] = owner->nodes[node] + entryOffsets[i];
                    }
                    if (!entry.tileScalesSafe.empty()) weight->dataType = NVFP4_BLOCK_32_E8M0;
                    weight->numasNVFP4AllScalesFuseMagic = !entry.tileScalesSafe.empty() &&
                        std::find(entry.tileScalesSafe.begin(), entry.tileScalesSafe.end(), 0) ==
                        entry.tileScalesSafe.end();
                    weight->expansionBytes = weight->GetBytes();
                    weight->isPinned = allPinned(owner);
                }
            }
            registered = true;
            entries.clear();
            arenaBytes = 0;
        };
        for (size_t i = 0; i < weights.size(); ++i) {
            Data *weight = weights[i].first;
            if (weight == nullptr || !weight->numasData.empty() || !seen.insert(weight).second) {
                if (onProgress && entries.empty()) onProgress(i + 1);
                continue;
            }
            const std::string &type = weights[i].second;
            uint8_t *block32Scales = nullptr;
            if (HostMoeIsUnbound() && weight->dataType == NVFP4 && weight->blockM == 32 &&
                weight->dims.size() == 2 && weight->dims[0] > 0 && weight->dims[1] > 0 &&
                !weight->isDiskWeight && NumasNvfp4Block32Available()) {
                block32Scales = GetNVFP4ScaleData(*weight);
            }
            if ((!block32Scales && weight->dataType != DATA_GGUF_FORMAT && weight->dataType != EXL3) ||
                (type != "linearSwiglu" && type != "linearColumn" && type != "linear")) {
                flush();
                RegisterNumas(weight, type);
#if defined(__linux__) && defined(__GLIBC__)
                if ((i + 1) % 256 == 0) malloc_trim(0);
#endif
                if (onProgress) onProgress(i + 1);
                continue;
            }
            AssertInFastLLM(!weight->isDiskWeight && weight->cpuData != nullptr &&
                           weight->dims.size() == 2 && weight->dims[0] % config->numaCnt == 0,
                           "NUMA MoE batch requires resident, evenly shardable weights.\n");
            if (weight->dataType == EXL3) {
                Exl3StorageBytes(*weight);
                AssertInFastLLM(weight->dims[0] / weight->blockM % (16 * config->numaCnt) == 0 &&
                    weight->dims[1] % (16 * config->numaCnt) == 0,
                    "EXL3 NUMA requires complete trellis tiles in each row shard.");
            }
            const size_t entryBytes = block32Scales ?
                weight->dims[0] * GetDataBytes(NVFP4_BLOCK_32_E8M0, 1, weight->dims[1]) : weight->GetBytes();
            if (!entries.empty() && arenaBytes * config->numaCnt + entryBytes > batchBytes) {
                flush();
                if (onProgress) onProgress(i);
            }
            arenaBytes = (arenaBytes + 63) & ~(size_t)63;
            entries.push_back({weight, 0, 0, type == "linearSwiglu" && weight->dataType != EXL3, block32Scales, {}});
            arenaBytes += entryBytes / config->numaCnt;
        }
        flush();
        if (registered) trimReleasedBuffers(true);
        if (onProgress) onProgress(weights.size());
    }

    bool NumasMoeWeightsArePinned() {
        return MoeEnvConfig::GetInstance().GetPinnedWeight();
    }

    namespace {
        struct NumasDeepSeekV4WoAPackOp : MultiThreadBaseOp {
            const uint8_t *input;
            float *packed;
            DataType inputType;
            int tokens, inputStride, groupDim, group;
            int tokenBegin, tokenEnd;

            NumasDeepSeekV4WoAPackOp(
                    const uint8_t *input, float *packed,
                    DataType inputType, int tokens, int inputStride,
                    int groupDim, int group,
                    int tokenBegin, int tokenEnd)
                : input(input), packed(packed), inputType(inputType),
                  tokens(tokens), inputStride(inputStride),
                  groupDim(groupDim), group(group),
                  tokenBegin(tokenBegin), tokenEnd(tokenEnd) {}

            void Run() override {
                for (int token = tokenBegin; token < tokenEnd; token++) {
                    size_t sourceOffset =
                        (size_t)token * inputStride +
                        (size_t)group * groupDim;
                    float *destination = packed +
                        ((size_t)group * tokens + token) * groupDim;
                    if (inputType == DataType::FLOAT32) {
                        memcpy(
                            destination,
                            (const float*)input + sourceOffset,
                            (size_t)groupDim * sizeof(float));
                    } else if (inputType == DataType::BFLOAT16) {
                        const uint16_t *source =
                            (const uint16_t*)input + sourceOffset;
                        for (int d = 0; d < groupDim; d++) {
                            destination[d] =
                                BFloat16BitsToFloat32(source[d]);
                        }
                    } else {
                        const uint16_t *source =
                            (const uint16_t*)input + sourceOffset;
                        for (int d = 0; d < groupDim; d++) {
                            destination[d] = half_to_float(source[d]);
                        }
                    }
                }
            }
        };

        struct NumasDeepSeekV4WoAGemmOp : MultiThreadBaseOp {
            uint8_t *input;
            DataType inputType;
            uint16_t *weight;
            float *output;
            int tokens, groupDim, oRank, rowBegin, rowEnd;

            NumasDeepSeekV4WoAGemmOp(
                    uint8_t *input, DataType inputType,
                    uint16_t *weight, float *output,
                    int tokens, int groupDim, int oRank,
                    int rowBegin, int rowEnd)
                : input(input), inputType(inputType), weight(weight),
                  output(output), tokens(tokens), groupDim(groupDim),
                  oRank(oRank), rowBegin(rowBegin), rowEnd(rowEnd) {}

            void Run() override {
                if (inputType == DataType::BFLOAT16) {
                    AssertInFastLLM(
                        LinearBFloat16Float16Decode_AVX512F_Kernel(
                            (uint16_t*)input, weight, nullptr, output,
                            tokens, groupDim, oRank, rowBegin, rowEnd),
                        "NUMA DeepSeekV4WoA BF16 decode kernel is unavailable.\n");
                } else {
                    MultiThreadLinearFloat32Float16Op(
                        (float*)input, weight, nullptr, output,
                        tokens, groupDim, oRank,
                        rowBegin, rowEnd).Run();
                }
            }
        };

        struct NumasDeepSeekV4WoAOutputOp : MultiThreadBaseOp {
            const float *groupOutput;
            uint16_t *output;
            int tokens, groups, oRank, group;
            int tokenBegin, tokenEnd;

            NumasDeepSeekV4WoAOutputOp(
                    const float *groupOutput, uint16_t *output,
                    int tokens, int groups, int oRank, int group,
                    int tokenBegin, int tokenEnd)
                : groupOutput(groupOutput), output(output),
                  tokens(tokens), groups(groups), oRank(oRank),
                  group(group), tokenBegin(tokenBegin),
                  tokenEnd(tokenEnd) {}

            void Run() override {
                for (int token = tokenBegin; token < tokenEnd; token++) {
                    const float *source = groupOutput +
                        ((size_t)group * tokens + token) * oRank;
                    uint16_t *destination = output +
                        ((size_t)token * groups + group) * oRank;
                    for (int row = 0; row < oRank; row++) {
                        destination[row] =
                            Float32ToBFloat16RNEBits(source[row]);
                    }
                }
            }
        };

        struct NumasDeepSeekV4WoAWorkspace {
            std::unique_ptr<float[]> groupInput;
            size_t groupInputCapacity = 0;
            std::unique_ptr<float[]> groupOutput;
            size_t groupOutputCapacity = 0;
            std::vector<std::vector<NumasDeepSeekV4WoAPackOp>> pack;
            std::vector<std::vector<NumasDeepSeekV4WoAGemmOp>> gemm;
            std::vector<std::vector<NumasDeepSeekV4WoAOutputOp>> finalize;
            std::vector<std::vector<MultiThreadBaseOp*>> taskPointers;

            float *EnsureGroupInput(size_t count) {
                if (groupInputCapacity < count) {
                    groupInput.reset(new float[count]);
                    groupInputCapacity = count;
                }
                return groupInput.get();
            }

            float *EnsureGroupOutput(size_t count) {
                if (groupOutputCapacity < count) {
                    groupOutput.reset(new float[count]);
                    groupOutputCapacity = count;
                }
                return groupOutput.get();
            }
        };

        template <typename Task>
        void BuildNumasDeepSeekV4WoATaskPointers(
                std::vector<std::vector<Task>> &storage,
                std::vector<std::vector<MultiThreadBaseOp*>> &pointers) {
            pointers.resize(storage.size());
            for (size_t node = 0; node < storage.size(); node++) {
                pointers[node].clear();
                pointers[node].reserve(storage[node].size());
                for (Task &task : storage[node]) {
                    pointers[node].push_back(&task);
                }
            }
        }

        bool IsNumasDeepSeekV4WoAWeightRegistered(
                const Data &weight, const NumaConfig *numaConfig) {
            if ((int)weight.numasData.size() != numaConfig->numaCnt) {
                return false;
            }
            for (const uint8_t *shard : weight.numasData) {
                if (shard == nullptr) {
                    return false;
                }
            }
            return true;
        }

        void EnsureNumasDeepSeekV4WoAWeightRegistered(
                Data &weight, int groups, int oRank, int groupDim,
                NumaConfig *numaConfig) {
            if (IsNumasDeepSeekV4WoAWeightRegistered(
                    weight, numaConfig)) {
                return;
            }
            static std::mutex registrationMutex;
            std::lock_guard<std::mutex> guard(registrationMutex);
            if (IsNumasDeepSeekV4WoAWeightRegistered(
                    weight, numaConfig)) {
                return;
            }
            AssertInFastLLM(
                weight.cpuData != nullptr && !weight.isDiskWeight &&
                    weight.dataType == DataType::FLOAT16,
                "NUMA DeepSeekV4WoA requires a resident FP16 weight before "
                "its first invocation.\n");
            const int groupsPerNode = groups / numaConfig->numaCnt;
            const size_t elementsPerGroup =
                (size_t)oRank * groupDim;
            const size_t shardBytes =
                (size_t)groupsPerNode * elementsPerGroup *
                sizeof(uint16_t);
            weight.numasData.resize(numaConfig->numaCnt);
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                weight.numasData[node] = (uint8_t*)allocate_aligned_numa(
                    shardBytes, node);
                memcpy(
                    weight.numasData[node],
                    (const uint16_t*)weight.cpuData +
                        (size_t)node * groupsPerNode * elementsPerGroup,
                    shardBytes);
            }
            delete[] weight.cpuData;
            weight.cpuData = nullptr;
            weight.isPinned = false;
        }

        bool CanUseNumasDeepSeekV4WoA(
                const Data &input, const Data &weight,
                int groups, int oRank, const NumaConfig *numaConfig) {
            if (input.dataDevice != DataDevice::CPU ||
                input.cpuData == nullptr || input.dims.size() != 4 ||
                (input.dataType != DataType::FLOAT32 &&
                 input.dataType != DataType::FLOAT16 &&
                 input.dataType != DataType::BFLOAT16) ||
                weight.dataType != DataType::FLOAT16 ||
                groups <= 0 || oRank <= 0 ||
                groups % numaConfig->numaCnt != 0) {
                return false;
            }
            const int heads = input.dims[2];
            if (heads <= 0 || heads % groups != 0 ||
                input.dims[0] <= 0 || input.dims[1] <= 0 ||
                input.dims[3] <= 0) {
                return false;
            }
            const int groupDim = heads / groups * input.dims[3];
            return weight.Count(0) ==
                (uint64_t)groups * oRank * groupDim;
        }
    }

    void NumasDeepSeekV4WoAOp::Run(
            const std::string &opType,
            const fastllm::DataDict &datas,
            const fastllm::FloatDict &floatParams,
            const fastllm::IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &weight = *(datas.find("weight")->second);
        Data &output = *(datas.find("output")->second);
        const int groups = intParams.find("groups") != intParams.end() ?
            intParams.find("groups")->second : 1;
        const int oRank = intParams.find("oRank") != intParams.end() ?
            intParams.find("oRank")->second : 1;
        NumaConfig *numaConfig = GetNumaConfig();

        if (!CanUseNumasDeepSeekV4WoA(
                input, weight, groups, oRank, numaConfig)) {
            CpuDeepSeekV4WoAOp::Run(
                opType, datas, floatParams, intParams);
            return;
        }

        const bool profile = GetFastllmEnv().printProfile;
        const auto begin = profile ? std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();
        const int bsz = input.dims[0];
        const int seqlen = input.dims[1];
        const int heads = input.dims[2];
        const int headDim = input.dims[3];
        const int tokens = bsz * seqlen;
        const int inputStride = heads * headDim;
        const int groupDim = heads / groups * headDim;
        const int groupsPerNode = groups / numaConfig->numaCnt;
        const bool directBFloat16Decode =
            tokens == 1 && input.dataType == DataType::BFLOAT16 &&
            GetCPUInstructInfo()->hasAVX512F;

        EnsureNumasDeepSeekV4WoAWeightRegistered(
            weight, groups, oRank, groupDim, numaConfig);
        const auto registrationEnd = profile ?
            std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();

        static thread_local NumasDeepSeekV4WoAWorkspace workspace;
        float *groupInput = directBFloat16Decode ? nullptr :
            workspace.EnsureGroupInput(
                (size_t)groups * tokens * groupDim);
        float *groupOutput = workspace.EnsureGroupOutput(
            (size_t)groups * tokens * oRank);
        if (!directBFloat16Decode) {
            workspace.pack.clear();
            workspace.pack.resize(numaConfig->numaCnt);

            if (tokens == 1) {
                for (int group = 0; group < groups; group++) {
                    NumasDeepSeekV4WoAPackOp(
                        input.cpuData, groupInput, input.dataType,
                        tokens, inputStride, groupDim, group, 0, 1).Run();
                }
            } else {
                for (int node = 0; node < numaConfig->numaCnt; node++) {
                    int workers = std::max(
                        1, (int)numaConfig->numaToCpuDict[node].size());
                    int chunksPerGroup = std::max(
                        1, (workers + groupsPerNode - 1) / groupsPerNode);
                    auto &tasks = workspace.pack[node];
                    tasks.reserve((size_t)groupsPerNode * chunksPerGroup);
                    for (int localGroup = 0;
                         localGroup < groupsPerNode; localGroup++) {
                        int group = node * groupsPerNode + localGroup;
                        for (int chunk = 0; chunk < chunksPerGroup; chunk++) {
                            int tokenBegin = (int)(
                                (int64_t)tokens * chunk / chunksPerGroup);
                            int tokenEnd = (int)(
                                (int64_t)tokens * (chunk + 1) /
                                chunksPerGroup);
                            if (tokenBegin < tokenEnd) {
                                tasks.emplace_back(
                                    input.cpuData, groupInput,
                                    input.dataType, tokens, inputStride,
                                    groupDim, group, tokenBegin, tokenEnd);
                            }
                        }
                    }
                }
                BuildNumasDeepSeekV4WoATaskPointers(
                    workspace.pack, workspace.taskPointers);
                ScheduleDeepSeekV4NumasMoeTasks(
                    workspace.taskPointers, false);
            }
        }
        const auto prepareEnd = profile ?
            std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();

        workspace.gemm.clear();
        workspace.gemm.resize(numaConfig->numaCnt);
        constexpr int rowsPerTask = 64;
        const size_t elementsPerGroup = (size_t)oRank * groupDim;
        for (int node = 0; node < numaConfig->numaCnt; node++) {
            auto &tasks = workspace.gemm[node];
            tasks.reserve(
                (size_t)groupsPerNode *
                ((oRank + rowsPerTask - 1) / rowsPerTask));
            uint16_t *nodeWeight =
                (uint16_t*)weight.numasData[node];
            for (int localGroup = 0;
                 localGroup < groupsPerNode; localGroup++) {
                int group = node * groupsPerNode + localGroup;
                uint8_t *gemmInput = directBFloat16Decode ?
                    input.cpuData +
                        (size_t)group * groupDim * sizeof(uint16_t) :
                    (uint8_t*)(groupInput +
                        (size_t)group * tokens * groupDim);
                DataType gemmInputType = directBFloat16Decode ?
                    DataType::BFLOAT16 : DataType::FLOAT32;
                for (int row = 0; row < oRank; row += rowsPerTask) {
                    tasks.emplace_back(
                        gemmInput, gemmInputType,
                        nodeWeight +
                            (size_t)localGroup * elementsPerGroup,
                        groupOutput + (size_t)group * tokens * oRank,
                        tokens, groupDim, oRank, row,
                        std::min(row + rowsPerTask, oRank));
                }
            }
        }
        BuildNumasDeepSeekV4WoATaskPointers(
            workspace.gemm, workspace.taskPointers);
        ScheduleDeepSeekV4NumasMoeTasks(
            workspace.taskPointers, false);
        const auto gemmEnd = profile ?
            std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();

        output.dataType = DataType::BFLOAT16;
        output.Resize({bsz, seqlen, groups * oRank});
        output.Allocate(false);
        workspace.finalize.clear();
        workspace.finalize.resize(numaConfig->numaCnt);
        if (tokens == 1) {
            for (int group = 0; group < groups; group++) {
                NumasDeepSeekV4WoAOutputOp(
                    groupOutput, (uint16_t*)output.cpuData,
                    tokens, groups, oRank, group, 0, 1).Run();
            }
        } else {
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                int workers = std::max(
                    1, (int)numaConfig->numaToCpuDict[node].size());
                int chunksPerGroup = std::max(
                    1, (workers + groupsPerNode - 1) / groupsPerNode);
                auto &tasks = workspace.finalize[node];
                tasks.reserve((size_t)groupsPerNode * chunksPerGroup);
                for (int localGroup = 0;
                     localGroup < groupsPerNode; localGroup++) {
                    int group = node * groupsPerNode + localGroup;
                    for (int chunk = 0; chunk < chunksPerGroup; chunk++) {
                        int tokenBegin = (int)(
                            (int64_t)tokens * chunk / chunksPerGroup);
                        int tokenEnd = (int)(
                            (int64_t)tokens * (chunk + 1) /
                            chunksPerGroup);
                        if (tokenBegin < tokenEnd) {
                            tasks.emplace_back(
                                groupOutput, (uint16_t*)output.cpuData,
                                tokens, groups, oRank, group,
                                tokenBegin, tokenEnd);
                        }
                    }
                }
            }
            BuildNumasDeepSeekV4WoATaskPointers(
                workspace.finalize, workspace.taskPointers);
            ScheduleDeepSeekV4NumasMoeTasks(
                workspace.taskPointers, false);
        }

        if (profile) {
            const auto end = std::chrono::steady_clock::now();
            const double registrationSeconds =
                std::chrono::duration<double>(
                    registrationEnd - begin).count();
            const double prepareSeconds =
                std::chrono::duration<double>(
                    prepareEnd - registrationEnd).count();
            const double gemmSeconds =
                std::chrono::duration<double>(
                    gemmEnd - prepareEnd).count();
            const double outputSeconds =
                std::chrono::duration<double>(end - gemmEnd).count();
            const double flops = 2.0 * (double)tokens * groups *
                                 oRank * groupDim;
            printf(
                "[fastllm-profile-dsv4-woa-numas] tokens=%d groups=%d "
                "m=%d k=%d register=%.6f prepare=%.6f gemm=%.6f "
                "output=%.6f compute=%.6f total=%.6f gflops=%.3f\n",
                tokens, groups, groupDim, oRank,
                registrationSeconds, prepareSeconds, gemmSeconds,
                outputSeconds,
                prepareSeconds + gemmSeconds + outputSeconds,
                registrationSeconds + prepareSeconds + gemmSeconds +
                    outputSeconds,
                flops / gemmSeconds / 1.0e9);
        }
    }

    static DataType GetNumasLinearActDataType(Data *weight, int batchSize) {
        if (weight && weight->dataType == EXL3) return FLOAT32;
        // Mixed-quant MoE grouping queries the activation type before the
        // selected weights are registered. Mirror RegisterNumas' native
        // quantized-weight conversions so the pre-registration and registered
        // forms select the same activation buffer format.
        if (weight != nullptr && weight->dataType == DataType::DATA_GGUF_FORMAT &&
            !weight->IsRepacked && !weight->disableGGUFRepack &&
            !(GetEnableAMX() && GetCPUInstructInfo()->hasAMX)) {
            auto repack = get_repack_info((ggml_type)weight->ggmlType);
            if (repack != nullptr) {
                return (DataType)(DataType::DATA_GGUF_FORMAT + ggml_type_vec_dot_type(repack->new_type));
            }
        }
        if (weight != nullptr && weight->dataType == DataType::DATA_GGUF_FORMAT &&
            ggml_type_vec_dot_type((ggml_type)weight->ggmlType) == GGML_TYPE_F32) {
            // Formats without an integer dot kernel (for example IQ4_XS in
            // mixed UD-IQ2 checkpoints) use the existing tiled BF16 GEMM
            // fallback. GGUF_FORMAT + F32 is not a Q8 activation format and
            // must never be passed to iqk_quantize_row_q8_K.
            AssertInFastLLM(ggml_type_to_float((ggml_type)weight->ggmlType) != nullptr,
                "NUMA GGUF weight has neither a dot kernel nor a dequantizer.");
            return DataType::BFLOAT16;
        }
        if (weight != nullptr &&
            (weight->dataType == DataType::INT8 ||
             weight->dataType == DataType::INT4_NOZERO)) {
            return DataType::INF_INT8_PERCHANNEL;
        }
        if (weight != nullptr && weight->dataType == DataType::INT4_GROUP) {
            if (weight->groupCnt == 128) {
                return DataType::INF_INT8_GROUP128;
            }
            if (weight->groupCnt == 32) {
                return DataType::INF_INT8_GROUP32;
            }
        }
        if (weight != nullptr && weight->dataType == DataType::INT4_GROUP32) {
            return DataType::INF_INT8_GROUP32;
        }
        if (weight != nullptr && weight->dataType == DataType::FLOAT32) {
            return DataType::FLOAT32;
        }
        if (weight != nullptr &&
            (weight->dataType == DataType::NVFP4 ||
             weight->dataType == DataType::NVFP4_BLOCK_16 ||
             weight->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
             weight->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
             weight->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             weight->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
             weight->dataType == DataType::NVFP4_BLOCK_32_E8M0)) {
            return DataType::BFLOAT16;
        }
        return weight->GetLinearActDataType(batchSize);
    }

    bool CanRunHostMoe(const DataDict &datas, const IntDict &params) {
        if (params.count("gateType") && params.at("gateType") != int(MoeGateSwiglu)) return false;
        if (params.count("diskMoeDecode") && params.at("diskMoeDecode")) return false;
        const auto it = datas.find("weights");
        const int count = params.count("weights___batch") ? params.at("weights___batch") : 0;
        if (it == datas.end() || !it->second || count < 4 || count % 2) return false;
        auto **weights = reinterpret_cast<Data **>(it->second);
        if (!weights[2]) return false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // The unbound NUMA path repacks and frees CPU payloads on first use.
        // Keep ordinary CPU fallback for tables mounted by the compact cache.
        if (FastllmCudaMoeCacheBorrowsCompactWeights(weights, count)) return false;
#endif
        auto bias = datas.find("biass");
        if (bias != datas.end() && bias->second &&
            (!params.count("biass___batch") || params.at("biass___batch") != count)) return false;
        for (int i = 0; i < count; ++i) {
            const auto *weight = weights[i];
            if (bool(weight) != bool(weights[i ^ 1])) return false;
            if (i >= 2 && !weight) return false;
            if (weight && (weight->isDiskWeight || weight->dataDevice != DataDevice::CPU ||
                !IsNumasLinearWeightSupported(weight) ||
                (weight->numasData.empty() ? !weight->cpuData :
                 !weight->hostMoeUnbound || !IsNumasLinearWeightRegistered(weight)))) return false;
            if (bias != datas.end() && bias->second) {
                auto *b = reinterpret_cast<Data **>(bias->second)[i];
                if (b && !b->dims.empty()) return false;
            }
        }
        return true;
    }

    void RegisterUnboundHostMoe(Data *const *weights, int count) {
        std::vector<std::pair<Data *, std::string>> pending;
        for (int i = 0; i < count; ++i)
            if (weights[i] && !IsNumasLinearWeightRegistered(weights[i]))
                pending.push_back({weights[i], i % 2 ? "linear" : "linearSwiglu"});
        if (!pending.empty()) RegisterHostMoeWeightBatch(pending, true);
    }

    static DataType DirectHostMoeLayout(const Data &src) {
        if (src.dims.size() != 2 || src.dims[0] <= 0 || src.dims[1] <= 0 || !src.cpuData ||
            src.strides.size() != 2 || src.strides[0] != uint64_t(src.dims[1]) || src.strides[1] != 1 ||
            src.dataDevice != CPU || src.isDiskWeight || src.isFake || src.mapFile ||
            src.multiDeviceData || !src.numasData.empty()) return DATA_AUTO_SOURCE;
        const int rows = src.dims[0], columns = src.dims[1];
        switch (src.dataType) {
            case NVFP4:
                if (src.blockM == 32 && NumasNvfp4Block32Available() && GetNVFP4ScaleData(src))
                    return NVFP4_BLOCK_32_E8M0;
                break;
            case NVFP4_BLOCK_16_E4M3:
                if (src.blockM == 16 && !src.scales.empty() && GetNVFP4ScaleData(src))
                    return NVFP4_BLOCK_16_E4M3_PACKED;
                break;
            case FP8_E4M3:
                if (src.blockK > 0 && (src.blockM == 128 || src.blockM == columns) &&
                    src.expansionBytes >= uint64_t(rows) * columns &&
                    src.scales.size() == size_t((rows - 1) / src.blockK + 1) * ((columns - 1) / src.blockM + 1))
                    return src.blockM == 128 ? FP8_E4M3_BLOCK_128 : FP8_E4M3_PERCHANNEL;
                break;
            case EXL3:
                if (src.blockM == 1 && rows % 128 == 0 && columns % 128 == 0 &&
                    Exl3BitRateSupported(src.blockK) && src.expansionBytes >= Exl3StorageBytes(src))
                    return EXL3;
                break;
            case FLOAT32: case BFLOAT16: case FLOAT16:
                if (src.expansionBytes >= src.GetBytes()) return src.dataType;
                break;
            default:
                break;
        }
        return DATA_AUTO_SOURCE;
    }

    bool CanImportHostMoe(const Data &source) { return DirectHostMoeLayout(source) != DATA_AUTO_SOURCE; }
    bool CanImportHostMoeBlock32(const Data &source) { return DirectHostMoeLayout(source) == NVFP4_BLOCK_32_E8M0; }

    bool TryImportHostMoe(Data &destination, const Data &first, const Data *up, int numaShards) {
        const auto layout = DirectHostMoeLayout(first);
        if (layout == DATA_AUTO_SOURCE || !destination.numasData.empty() || numaShards < 0) return false;
        const int rows = first.dims[0], columns = first.dims[1], nodes = std::max(1, numaShards);
        if (rows % nodes) return false;
        if (up) {
            if (&first == up || &destination == &first || &destination == up || destination.cpuData ||
                DirectHostMoeLayout(*up) != layout || up->dims != first.dims || up->blockK != first.blockK ||
                up->blockM != first.blockM || up->scales.size() != first.scales.size() ||
                rows > INT_MAX / 2 || destination.dims != std::vector<int>{2 * rows, columns}) return false;
        } else if (&destination != &first) {
            return false;
        }

        const int rowsPerNode = rows / nodes;
        const bool exl = layout == EXL3;
        if (exl && ((rowsPerNode % first.blockM) || (rowsPerNode / first.blockM) % 16 ||
                    columns % nodes || (columns / nodes) % 16)) return false;
        const size_t rowBytes = exl ? 0 : GetDataBytes(layout, 1, columns);
        const size_t oneShard = exl ? Exl3StorageBytes(first) / nodes : rowsPerNode * rowBytes;
        const uint8_t *gateScales = GetNVFP4ScaleData(first);
        const uint8_t *upScales = up ? GetNVFP4ScaleData(*up) : nullptr;
        uint8_t maxScale = 0;
        const size_t rawFp4RowBytes = GetNVFP4WeightBytes(1, columns);
        auto writeRow = [&](const Data &src, const uint8_t *scales, int row, uint8_t *dst) {
            if (layout == NVFP4_BLOCK_32_E8M0) {
                maxScale = std::max(maxScale, PackHostBlock32Row(columns,
                    src.cpuData + size_t(row) * rawFp4RowBytes,
                    scales + size_t(row / src.blockK) * ((columns - 1) / 32 + 1), dst));
            } else if (layout == NVFP4_BLOCK_16_E4M3_PACKED) {
                PackCompactE4M3NVFP4Block16Rows(rows, columns, src.cpuData, scales, src.scales,
                    src.blockK, src.blockM, dst, row, 1, false, false, true);
            } else if (src.dataType == FP8_E4M3) {
                const size_t scaleCols = (columns - 1) / src.blockM + 1;
                PackHostFp8Row(columns, src.blockM, src.cpuData + size_t(row) * columns,
                    src.scales.data() + (row / src.blockK) * scaleCols, dst);
            } else {
                memcpy(dst, src.cpuData + row * rowBytes, rowBytes);
            }
        };
        auto pack = [&](int node, uint8_t *dst) {
            if (exl) {
                // EXL3 concatenates complete projections, each with its own trellis and scales.
                Exl3CopyRowShard(first, dst, node, nodes);
                if (up) Exl3CopyRowShard(*up, dst + oneShard, node, nodes);
                return;
            }
            for (int row = node * rowsPerNode; row < (node + 1) * rowsPerNode; ++row) {
                writeRow(first, gateScales, row, dst);
                dst += rowBytes;
                if (up) {
                    writeRow(*up, upScales, row, dst);
                    dst += rowBytes;
                }
            }
        };
        std::vector<float> mergedScales;
        if (up) {
            mergedScales = first.scales;
            mergedScales.insert(mergedScales.end(), up->scales.begin(), up->scales.end());
        }
        const size_t shardBytes = oneShard * (up ? 2 : 1);
        if (!StoreHostMoeMatrix(destination, shardBytes, numaShards,
                                MoeEnvConfig::GetInstance().GetPinnedWeight(), pack)) return false;
        if (up) destination.scales.swap(mergedScales);
        destination.hostMoeUnbound = numaShards == 0;
        destination.numasNVFP4AllScalesFuseMagic = layout == NVFP4_BLOCK_32_E8M0 && maxScale <= 190;
        destination.dataType = layout;
        destination.blockK = layout == NVFP4_BLOCK_16_E4M3_PACKED ? 1 : first.blockK;
        destination.blockM = exl && up ? first.blockM + up->blockM : first.blockM;
        destination.expansionSize = destination.Count(0);
        destination.UpdateUnitSize();
        destination.expansionBytes = shardBytes * nodes;
        delete[] destination.cpuData;
        destination.cpuData = nullptr;
        return true;
    }

    bool TryImportHostMoeBlock32(Data &destination, const Data &first, const Data *up, int numaShards) {
        return CanImportHostMoeBlock32(first) && TryImportHostMoe(destination, first, up, numaShards);
    }

    void RegisterHostMoeWeightBatch(const std::vector<std::pair<Data*, std::string>> &weights,
            bool unbound, const std::function<void(size_t)> &onProgress) {
        HostMoePlacementScope placement(unbound);
        for (const auto &entry : weights) {
            if (!entry.first) continue;
            AssertInFastLLM(entry.first->numasData.empty() || entry.first->hostMoeUnbound == unbound,
                           "Cannot change registered host expert placement.\n");
            entry.first->hostMoeUnbound = unbound;
        }
        RegisterNumasMoeWeightBatch(weights, onProgress);
        // GGUF batch registration already owns its arenas. Give individually
        // converted unbound native weights the same deterministic ownership.
        if (unbound) {
            auto &owners = GetNumasMoeWeightArenaOwners();
            std::lock_guard<std::mutex> lock(owners.mutex);
            for (const auto &entry : weights) {
                auto *weight = entry.first;
                if (!weight || weight->numasData.empty() || owners.weights.count(weight)) continue;
                auto arena = std::make_shared<NumasMoeWeightArena>(weight->GetBytes(), 1);
                arena->nodes = weight->numasData;
                arena->pinned.assign(1, weight->isPinned);
                owners.weights.emplace(weight, std::move(arena));
            }
        }
    }

    bool CanRunNumasMoeDecodeExperts(Data *const *weights, int weightsBatch) {
        HostMoePlacementScope placement(weights && weightsBatch >= 4 ? weights[2] : nullptr);
        if (!weights || weightsBatch < 4 || weightsBatch % 2 || weights[0] || weights[1]) return false;
        auto *config = GetNumaConfig();
        for (int i = 2; i < weightsBatch; ++i) {
            auto *w = weights[i];
            if (!IsNumasLinearWeightRegistered(w) ||
                w->dims[0] % (config->numaCnt * 4) != 0) return false;
            const auto act = GetNumasLinearActDataType(weights[i], 1);
            const bool ggufAct = act >= DataType::DATA_GGUF_FORMAT &&
                                 act < DataType::DATA_GGUF_FORMAT_END;
            if (ggufAct) {
                const auto type = static_cast<ggml_type>(int(act) - int(DataType::DATA_GGUF_FORMAT));
                // ConvertFromFloat32 uses iqk_quantize_row_q8_K, whose
                // supported formats are not all in GGML's reference table.
                if ((type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q8_1 &&
                     type != GGML_TYPE_Q8_K && type != GGML_TYPE_Q8_K32) ||
                    w->dims[1] % ggml_blck_size(type)) return false;
                // The fused Q8_0 down-input writer owns complete blocks of
                // 32 SwiGLU values, including at each NUMA shard boundary.
                if (i % 2 && type == GGML_TYPE_Q8_0 &&
                    w->dims[1] % (config->numaCnt * 32)) return false;
            } else if (act != DataType::FLOAT32 && act != DataType::FLOAT16 && act != DataType::BFLOAT16) {
                return false;
            }
            if (i > 3 && (w->dataType != weights[2 + i % 2]->dataType ||
                          w->GetDataType() != weights[2 + i % 2]->GetDataType() ||
                          w->dims != weights[2 + i % 2]->dims)) return false;
        }
        return weights[2]->dims[0] == weights[3]->dims[1] * 2 &&
               weights[2]->dims[1] == weights[3]->dims[0];
    }

    // Standard GGUF projections keep FP32 activations. Apply the model's
    // optional gate/up limits before the normal GGUF down-input quantizer.
    static void ClampedCrossSwiglu(const float *pairs, float *out, size_t count, float limit) {
        for (size_t i = 0; i < count; ++i) {
            const float gate = std::min(pairs[2 * i], limit);
            const float up = std::clamp(pairs[2 * i + 1], -limit, limit);
            out[i] = gate / (1.f + std::exp(-gate)) * up;
        }
    }

    static void NumasMoeDecodeExpertsImpl(const float *input, float *output,
            Data **weights, const int32_t *indices, const int32_t *gpuIndices,
            int topk, int layer, const float *routeScores, float swigluLimit,
            const std::function<void()> &submitGpu, int activationQuantBlock = 32,
            double *cpuElapsedUs = nullptr, bool canonical = false) {
        HostMoePlacementScope placement(canonical || weights[2]->hostMoeUnbound);
        const bool scoredBfloat = routeScores != nullptr;
        // Either projection may require GGUF activation packing. A native gate
        // with a GGUF down must not use the fused native BF16 down writer.
        const bool clampedGGUF = !scoredBfloat && swigluLimit > 0.f && weights[2]->dataType == DATA_GGUF_FORMAT;
        const bool scoredGguf = scoredBfloat &&
            (weights[2]->dataType == DataType::DATA_GGUF_FORMAT ||
             weights[3]->dataType == DataType::DATA_GGUF_FORMAT);
        const bool rotatedFormat = weights[2]->dataType == EXL3;
        double cpuHostStart = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
        double cpuWorkUs = 0;
        if (cpuElapsedUs) *cpuElapsedUs = 0;
        auto finishCpu = [&] {
            if (cpuElapsedUs) *cpuElapsedUs = cpuWorkUs + NumasProfileNowMs() * 1000 - cpuHostStart;
        };
        auto &work = GetNumasMoeRuntimeWorkspace(layer % 2);
        auto *config = GetNumaConfig();
        auto *pool = GetHostMoePool();
        auto &routes = work.activeExperts;
        routes.clear();
        for (int r = 0; r < topk; ++r)
            if (indices[r] >= 0 && (!gpuIndices || gpuIndices[r] < 0)) routes.push_back(r);
        if (routes.empty()) {
            if (submitGpu) submitGpu();
            return;
        }
        const int hidden = weights[2]->dims[1];
        const int inter = weights[2]->dims[0] / 2;
        const int count = routes.size();
        // GGUF prepares complete activations after gathering the row shards.
        // Only the fused native-weight writer needs shard-local FP8 blocks.
        AssertInFastLLM(!scoredBfloat ||
                        ((activationQuantBlock == 32 || activationQuantBlock == 128) &&
                         (scoredGguf || rotatedFormat || inter % (config->numaCnt * activationQuantBlock) == 0)),
                        "Scored MoE decode requires complete activation blocks in each NUMA shard.\n");
        const DataType gateAct = canonical ? weights[2]->GetLinearActDataType(1) : GetNumasLinearActDataType(weights[2], 1);
        const DataType downAct = canonical ? weights[3]->GetLinearActDataType(1) : GetNumasLinearActDataType(weights[3], 1);
        const bool q8Down = downAct == static_cast<DataType>(
            int(DataType::DATA_GGUF_FORMAT) + GGML_TYPE_Q8_0);
        const bool quantizeDownRows = downAct >= DataType::DATA_GGUF_FORMAT &&
            downAct < DataType::DATA_GGUF_FORMAT_END && !q8Down;
        const size_t downBytes = GetDataBytes(downAct, 1, inter);
        work.realInput.resize(GetDataBytes(gateAct, 1, hidden));
        work.gateUpOutput.resize(count * inter * 2);
        work.swigluOutput.resize(count * inter);
        work.downInput.resize(count * downBytes);
        if (scoredBfloat && activationQuantBlock == 32 &&
            gateAct >= DataType::DATA_GGUF_FORMAT && gateAct < DataType::DATA_GGUF_FORMAT_END) {
            QuantizeNumasV41Input(work.realInput.data(), gateAct, 1, hidden,
                reinterpret_cast<const uint8_t *>(input), DataType::FLOAT32);
        } else {
            RunMultiThreadConvertFromFloat32(work.realInput.data(), gateAct,
                                            input, 1, hidden, pool);
            if (!rotatedFormat && scoredBfloat && activationQuantBlock == 32)
                QuantizeNumasV41Input(work.realInput.data(), gateAct, 1, hidden);
        }
        auto runWorkers = [&](auto &workers, bool overlap, const std::vector<int> *active = nullptr) {
            const int workerCount = active ? int(active->size()) : config->threads;
            auto id = [&](int t) { return active ? (*active)[t] : t; };
            const auto interval = pool->curActivateThreadInterval;
            const bool serial = interval.first != 0 || interval.second < config->threads;
            const double start = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
            if (cpuElapsedUs) cpuWorkUs += start - cpuHostStart;
            for (int t = 0; t < workerCount; ++t) workers[id(t)].measureTime = cpuElapsedUs != nullptr;
            for (int t = 0; t < workerCount; ++t) {
                if (serial) workers[id(t)].Run();
                else pool->PushOp(id(t), &workers[id(t)]);
            }
            try {
                if (overlap && submitGpu) submitGpu();
            } catch (...) {
                // Jobs borrow the layer workspace; drain them before unwinding.
                if (!serial) for (int t = 0; t < workerCount; ++t) pool->Wait(id(t));
                throw;
            }
            if (!serial) for (int t = 0; t < workerCount; ++t) pool->Wait(id(t));
            if (cpuElapsedUs) {
                double completed = start;
                for (int t = 0; t < workerCount; ++t) completed = std::max(completed, workers[id(t)].completedUs);
                cpuWorkUs += completed - start;
                cpuHostStart = NumasProfileNowMs() * 1000;
            }
        };
        if (scoredGguf || rotatedFormat) {
            // Do not send one row through the verifier's per-expert task
            // builder. Reuse ordinary decode's contiguous row partitioning,
            // with an output-route map for the CPU/GPU subset and duplicates.
            auto &experts = work.selectedExperts;
            experts.clear();
            for (int route : routes) experts.emplace_back(indices[route] + 1, routeScores ? routeScores[route] : 1.0f);
            auto &context = work.decodeContext;
            context.canonical = canonical;
            context.rotated = rotatedFormat; context.transform = 0; context.totalWorkers = config->threads;
            if (rotatedFormat) work.expandInput.resize(size_t(count) * hidden * 2 * sizeof(float));
            context.rotatedInput = reinterpret_cast<float *>(work.expandInput.data());
            struct ResetCanonical { NumasMoeDecodeContext &c; ~ResetCanonical() { c.canonical = false; c.rotated = false; c.transform = 0; } } reset{context};
            context.weights = weights; context.experts = &experts;
            context.outputRoutes = &routes;
            context.input = work.realInput.data(); context.sharedInput = nullptr;
            context.downInput = work.downInput.data();
            context.gateUp = work.gateUpOutput.data(); context.swiglu = work.swigluOutput.data();
            context.downOutput = output;
            context.inputType = gateAct; context.downType = downAct;
            context.inputDim = hidden; context.interDim = inter; context.outputDim = hidden;
            context.numaCnt = config->numaCnt; context.gateUnitRows = 4;
            context.downRowBytes = downBytes;
            context.fuseConvert = false; context.skipCrossSwiglu = true; context.roundDown = true;
            work.rowWorkers.resize(config->threads);
            for (int node = 0; node < config->numaCnt; ++node) {
                const auto &nodeWorkers = config->numaToCpuDict[node];
                for (int t = 0; t < (int)nodeWorkers.size(); ++t) {
                    auto &worker = work.rowWorkers[nodeWorkers[t].first];
                    worker.context = &context; worker.node = node;
                    worker.worker = t; worker.workers = nodeWorkers.size();
                    worker.globalWorker = nodeWorkers[t].first;
                }
            }
            context.gate = true;
            if (rotatedFormat) { context.transform = -1; runWorkers(work.rowWorkers, false); context.transform = 0; }
            runWorkers(work.rowWorkers, true);
            const int prepareBlock = rotatedFormat ? 128 : DeepSeekV4QuantizedPrepareBlock(downAct, inter, activationQuantBlock);
            const bool floating = downAct == FLOAT32 || downAct == FLOAT16 || downAct == BFLOAT16;
            if (prepareBlock || (floating && inter % activationQuantBlock == 0)) {
                work.scoredPrepareWorkers.resize(config->threads);
                for (int t = 0; t < config->threads; ++t) {
                    auto &worker = work.scoredPrepareWorkers[t];
                    worker.context = &context; worker.worker = t; worker.workers = config->threads;
                    worker.block = prepareBlock ? prepareBlock : activationQuantBlock;
                    worker.activationQuantBlock = activationQuantBlock; worker.swigluLimit = swigluLimit;
                }
                runWorkers(work.scoredPrepareWorkers, false);
            } else {
                for (int i = 0; i < count; ++i) {
                    PrepareDeepSeekV4DownInput(work.gateUpOutput.data() + (size_t)i * inter * 2,
                        work.swigluOutput.data() + (size_t)i * inter,
                        work.downInput.data() + i * downBytes, downAct,
                        *weights[2 * experts[i].first + 1], inter, true, experts[i].second,
                        swigluLimit, activationQuantBlock, false);
                }
            }
            context.gate = false;
            runWorkers(work.rowWorkers, false);
            if (rotatedFormat) { context.transform = 1; runWorkers(work.rowWorkers, false); context.transform = 0; }
            finishCpu();
            return;
        }
        if (!scoredBfloat && !clampedGGUF && q8Down && gateAct >= DataType::DATA_GGUF_FORMAT &&
                gateAct < DataType::DATA_GGUF_FORMAT_END) {
            work.hybridDecodeQueues.resize(config->numaCnt);
            work.hybridDecodeWorkers.resize(config->threads);
            for (int node = 0; node < config->numaCnt; ++node) {
                auto &owned = work.hybridDecodeQueues[node];
                if (!owned) owned = std::make_unique<NumasMoeHybridDecodeQueue>();
                auto &q = *owned;
                q.weights = weights; q.routes = &routes; q.indices = indices; q.groups = nullptr;
                q.input = work.realInput.data(); q.inputType = gateAct;
                q.downInput = work.downInput.data(); q.downType = downAct;
                q.gateUp = work.gateUpOutput.data(); q.swiglu = work.swigluOutput.data();
                q.output = output; q.downBytes = downBytes;
                q.hidden = hidden; q.inter = inter; q.node = node; q.nodes = config->numaCnt;
                for (const auto &worker : config->numaToCpuDict[node])
                    work.hybridDecodeWorkers[worker.first].queue = &q;
            }
            for (int stage = 0; stage < 2; ++stage) {
                for (int node = 0; node < config->numaCnt; ++node) {
                    auto &q = *work.hybridDecodeQueues[node];
                    q.phase = stage;
                    q.units = count * (stage == 0 ? inter * 2 : hidden) / config->numaCnt / 4;
                    q.tasks = std::min(q.units, 3 * (int)config->numaToCpuDict[node].size());
                    q.next.store(0, std::memory_order_relaxed);
                }
                runWorkers(work.hybridDecodeWorkers, stage == 0);
                if (stage == 0)
                    ConvertFromFloat32(work.downInput.data(), downAct,
                        work.swigluOutput.data(), count, inter);
            }
            finishCpu();
            return;
        }
        if (scoredBfloat && !canonical && gateAct == BFLOAT16 && downAct == BFLOAT16 &&
            weights[2]->dataType == NVFP4_BLOCK_32_E8M0 &&
            weights[3]->dataType == NVFP4_BLOCK_32_E8M0) {
            auto &context = work.nativeScoredContext;
            context.weights = weights; context.routes = &routes;
            context.indices = indices; context.scores = routeScores;
            context.input = work.realInput.data(); context.downInput = work.downInput.data();
            context.gateUp = work.gateUpOutput.data(); context.swiglu = work.swigluOutput.data();
            context.output = output;
            context.hidden = hidden; context.inter = inter; context.nodes = config->numaCnt;
            context.downBytes = downBytes; context.limit = swigluLimit;
            context.quantBlock = activationQuantBlock;
            work.nativeScoredWorkers.resize(config->threads);
            auto &active = work.activeDecodeWorkers;
            active.reserve(config->threads);
            for (int phase = 0; phase < 2; ++phase) {
                context.phase = phase;
                const int columns = phase == 0 ? inter * 2 : hidden;
                const int perNode = columns / config->numaCnt;
                const int granularity = phase == 0 ? 2 * activationQuantBlock : 4;
                const int units = count * perNode / granularity;
                active.clear();
                for (int node = 0; node < config->numaCnt; ++node) {
                    const auto &workers = config->numaToCpuDict[node];
                    const int threads = workers.size();
                    for (int t = 0; t < threads; ++t) {
                        const int id = workers[t].first;
                        auto &worker = work.nativeScoredWorkers[id];
                        worker.context = &context; worker.node = node;
                        worker.first = (t * (units / threads) + std::min(t, units % threads)) * granularity;
                        worker.last = worker.first + (units / threads + (t < units % threads)) * granularity;
                        if (worker.first < worker.last) active.push_back(id);
                    }
                }
                runWorkers(work.nativeScoredWorkers, phase == 0, &active);
            }
            finishCpu();
            return;
        }
        work.decodeWorkers.resize(config->threads);
        work.gateSwigluTaskStorage.resize(config->threads);
        work.gemmTaskStorage.resize(config->threads);
        if (scoredBfloat) work.fusedDecodeTasks.resize(config->threads);
        for (int phase = 0; phase < 2; ++phase) {
            const int columns = phase == 0 ? inter * 2 : hidden;
            const int perNode = columns / config->numaCnt;
            const int granularity = phase == 0 ?
                (scoredBfloat ? 2 * activationQuantBlock : q8Down ? 64 : 4) : 4;
            for (auto &worker : work.decodeWorkers) worker.tasks.clear();
            for (int node = 0; node < config->numaCnt; ++node) {
                const int threads = config->numaToCpuDict[node].size();
                const int units = count * perNode / granularity;
                int start = 0;
                for (int t = 0; t < threads; ++t) {
                    const int worker = config->numaToCpuDict[node][t].first;
                    auto &gateTasks = work.gateSwigluTaskStorage[worker];
                    auto &downTasks = work.gemmTaskStorage[worker];
                    auto &tasks = work.decodeWorkers[worker].tasks;
                    gateTasks.clear();
                    downTasks.clear();
                    gateTasks.reserve(count);
                    downTasks.reserve(count);
                    if (scoredBfloat) {
                        work.fusedDecodeTasks[worker].clear();
                        work.fusedDecodeTasks[worker].reserve(count);
                    }
                    const int end = start + (units / threads + (t < units % threads)) * granularity;
                    while (start < end) {
                        const int item = start / perNode;
                        const int row = start % perNode;
                        const int rows = std::min(perNode - row, end - start);
                        const int route = routes[item];
                        const int expert = indices[route] + 1;
                        Data &weight = *weights[expert * 2 + phase];
                        if (phase == 0 && scoredBfloat) {
                            downTasks.emplace_back(work.realInput.data(), gateAct,
                                weight.numasData[node], weight.GetDataType(),
                                reinterpret_cast<uint8_t *>(work.gateUpOutput.data() + item * columns + node * perNode),
                                DataType::FLOAT32, 1, hidden, columns, row, row + rows);
                        } else if (phase == 0) {
                            gateTasks.emplace_back(work.realInput.data(), gateAct,
                                weight.numasData[node], weight.GetDataType(),
                                reinterpret_cast<uint8_t *>(work.gateUpOutput.data() +
                                    item * columns + node * perNode), DataType::FLOAT32,
                                work.swigluOutput.data() + item * inter,
                                1, hidden, columns, row, row + rows, node * perNode,
                                quantizeDownRows ? nullptr : work.downInput.data() + item * downBytes, downAct, clampedGGUF);
                        } else {
                            downTasks.emplace_back(work.downInput.data() + item * downBytes, downAct,
                                weight.numasData[node], weight.GetDataType(),
                                reinterpret_cast<uint8_t *>(output + route * hidden + node * perNode),
                                DataType::FLOAT32, 1, inter, columns, row, row + rows);
                        }
                        start += rows;
                    }
                    if (scoredBfloat) {
                        auto &storage = work.fusedDecodeTasks[worker];
                        // GEMM output pointers identify the expert even when
                        // one worker spans an expert boundary.
                        for (auto &task : downTasks) {
                            float *gate = phase == 0 ? reinterpret_cast<float *>(task.outputData) - node * perNode : nullptr;
                            const int item = phase == 0 ? (gate - work.gateUpOutput.data()) / columns : 0;
                            storage.emplace_back(task, gate,
                                phase == 0 ? work.swigluOutput.data() + item * inter : nullptr,
                                phase == 0 ? work.downInput.data() + item * downBytes : nullptr,
                                downAct, node * perNode,
                                phase == 0 ? routeScores[routes[item]] : 0,
                                swigluLimit, activationQuantBlock);
                        }
                        for (auto &task : storage) tasks.push_back(&task);
                    } else if (phase == 0) {
                        for (auto &task : gateTasks) tasks.push_back(&task);
                    } else {
                        for (auto &task : downTasks) tasks.push_back(&task);
                    }
                }
            }
            // Small CPU subsets have fewer complete gate blocks than workers.
            // Preserve the partition and arithmetic, but never wake or await a
            // worker with no tasks (nor include its stale timing sample).
            auto &active = work.activeDecodeWorkers;
            active.clear(); active.reserve(config->threads);
            for (int t = 0; t < config->threads; ++t)
                if (!work.decodeWorkers[t].tasks.empty()) active.push_back(t);
            runWorkers(work.decodeWorkers, phase == 0, &active);
            // Q8_K/Q8_1 and other GGUF activation formats retain the normal
            // whole-row quantizer after all gate/up tasks have completed.
            if (phase == 0 && clampedGGUF)
                ClampedCrossSwiglu(work.gateUpOutput.data(), work.swigluOutput.data(), size_t(count) * inter, swigluLimit);
            if (phase == 0 && (quantizeDownRows || clampedGGUF))
                RunMultiThreadConvertFromFloat32(work.downInput.data(), downAct,
                    work.swigluOutput.data(), count, inter, pool);
        }
        finishCpu();
    }

    static bool ValidateCanonicalV41Experts(Data **weights, int weightsBatch,
            const int32_t *indices, int topk) {
        if (!weights || !indices || topk <= 0 ||
            weightsBatch < 4 || weightsBatch % 2 || !weights[2] || !weights[3]) return false;
        const int hidden = weights[2]->dims.size() == 2 ? weights[2]->dims[1] : 0;
        const int inter = weights[3]->dims.size() == 2 ? weights[3]->dims[1] : 0;
        if (hidden <= 0 || hidden % 256 || inter <= 0 || inter % 256) return false;
        for (int r = 0; r < topk; ++r) {
            const int e = indices[r] + 1;
            if (e <= 0 || 2 * e + 1 >= weightsBatch) return false;
            for (int part = 0; part < 2; ++part) {
                const auto *w = weights[2 * e + part], *layout = weights[2 + part];
                if (!w || !w->cpuData || w->dataType != DATA_GGUF_FORMAT || w->IsRepacked ||
                    w->ggmlType != layout->ggmlType || w->dims != layout->dims) return false;
                const auto act = ggml_type_vec_dot_type(static_cast<ggml_type>(w->ggmlType));
                if (act != GGML_TYPE_Q8_K && act != GGML_TYPE_Q8_K32 &&
                    act != GGML_TYPE_Q8_0 && act != GGML_TYPE_Q8_1) return false;
                if (part && act == GGML_TYPE_Q8_1) return false;
            }
        }
        if (weights[2]->dims[0] != 2 * inter || weights[3]->dims[0] != hidden) return false;
        return true;
    }

    bool HostMoeCanonicalV41Decode(const float *input, float *output,
            Data **weights, int weightsBatch, const int32_t *indices,
            const float *scores, int topk, float swigluLimit) {
        if (!input || !output || !scores ||
            !ValidateCanonicalV41Experts(weights, weightsBatch, indices, topk)) return false;
        std::vector<int32_t> owners(topk, -1);
        NumasMoeDecodeExpertsImpl(input, output, weights, indices, owners.data(), topk,
            0, scores, swigluLimit, {}, 32, nullptr, true);
        return true;
    }

    void NumasMoeDecodeExperts(const float *input, float *output,
            Data **weights, const int32_t *indices, const int32_t *gpuIndices,
            int topk, int layer, const float *routeScores, float swigluLimit,
            int activationQuantBlock) {
        NumasMoeDecodeExpertsImpl(input, output, weights, indices, gpuIndices,
                                 topk, layer, routeScores, swigluLimit, {}, activationQuantBlock);
    }

    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
            Data **weights, const int32_t *indices, const int32_t *gpuIndices,
            int topk, int layer, const std::function<void()> &submitGpu) {
        NumasMoeDecodeExpertsWithOverlap(input, output, weights, indices, gpuIndices,
                                        topk, layer, submitGpu, nullptr, 0.0f, 32);
    }

    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
            Data **weights, const int32_t *indices, const int32_t *gpuIndices,
            int topk, int layer, const std::function<void()> &submitGpu,
            const float *routeScores, float swigluLimit, int activationQuantBlock) {
        NumasMoeDecodeExpertsImpl(input, output, weights, indices, gpuIndices,
                                 topk, layer, routeScores, swigluLimit, submitGpu, activationQuantBlock);
    }

    void NumasMoeDecodeExpertsWithOverlap(const float *input, float *output,
            Data **weights, const int32_t *indices, const int32_t *gpuIndices,
            int topk, int layer, const std::function<void()> &submitGpu,
            const float *routeScores, float swigluLimit, int activationQuantBlock,
            double *cpuElapsedUs) {
        NumasMoeDecodeExpertsImpl(input, output, weights, indices, gpuIndices,
            topk, layer, routeScores, swigluLimit, submitGpu, activationQuantBlock, cpuElapsedUs);
    }

    bool IsNumasLinearWeightSupported(const Data *weight) {
        if (weight == nullptr || weight->dims.size() != 2) {
            return false;
        }
        if (weight->dataType == EXL3) {
            return (weight->blockM == 1 || weight->blockM == 2) &&
                weight->dims[0] > 0 && weight->dims[1] > 0 &&
                weight->dims[0] % (weight->blockM * 128) == 0 && weight->dims[1] % 128 == 0 &&
                Exl3BitRateSupported(weight->blockK);
        }
        if (weight->dataType == DataType::DATA_GGUF_FORMAT) {
            return true;
        }
        if (weight->dataType == DataType::FP8_E4M3) {
            return weight->blockM == 128 ||
                   weight->blockM == weight->dims[1];
        }
        if (weight->dataType == DataType::NVFP4) {
            return weight->blockM >= 16 &&
                   (weight->blockM % 16 == 0 ||
                    weight->blockM == weight->dims[1]);
        }
        if (weight->dataType == DataType::INT4_GROUP) {
            return (weight->groupCnt == 32 || weight->groupCnt == 128) &&
                   weight->dims[1] % weight->groupCnt == 0;
        }
        switch (weight->dataType) {
            case DataType::FLOAT32:
            case DataType::BFLOAT16:
            case DataType::FLOAT16:
            case DataType::FP8_E4M3_BLOCK_128:
            case DataType::FP8_E4M3_PERCHANNEL:
            case DataType::NVFP4_BLOCK_16:
            case DataType::NVFP4_BLOCK_16_PLANAR:
            case DataType::NVFP4_BLOCK_16_E4M3_PACKED:
            case DataType::NVFP4_BLOCK_16_E8M0:
            case DataType::NVFP4_BLOCK_16_E4M3:
            case DataType::NVFP4_BLOCK_32_E8M0:
            case DataType::INT8:
            case DataType::INT8_PERCHANNEL:
            case DataType::INT4_NOZERO:
            case DataType::INT4_PERCHANNEL:
            case DataType::INT4_GROUP128:
            case DataType::INT4_GROUP32:
                return true;
            default:
                return false;
        }
    }

    bool IsNumasLinearWeightRegistered(const Data *weight) {
        // A capability probe on an ordinary CPU weight must not initialize
        // NUMA placement or bind the process's shared worker pool.
        if (!weight || weight->numasData.empty()) return false;
        HostMoePlacementScope placement(weight);
        if (!IsNumasLinearWeightSupported(weight)) {
            return false;
        }
        const NumaConfig *numaConfig = GetNumaConfig();
        if ((int)weight->numasData.size() != numaConfig->numaCnt) {
            return false;
        }
        for (const uint8_t *shard : weight->numasData) {
            if (shard == nullptr) {
                return false;
            }
        }
        return true;
    }

    int GetNumasMoeShardCount() { return GetNumaConfig()->numaCnt; }

    // Keep the canonical compact byte layout for bidirectional GPU transfers.
    // Bind only complete payload pages, never allocator headers or neighbours.
    bool PlaceMoeExchangePages(uint8_t *data, size_t bytes, int numaNode) {
        const long page = sysconf(_SC_PAGESIZE);
        if (!data || page <= 0) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
        const uintptr_t begin = (addr + page - 1) / page * page;
        const uintptr_t end = (addr + bytes) / page * page;
        if (begin >= end) return false;
        HostMoePlacementScope bound(false);
        NumaMask nodes(numa_allocate_nodemask(), numa_bitmask_free);
        if (!nodes) return false;
        const int count = GetNumasMoeShardCount();
        if (count <= 0) return false;
        if (numaNode >= 0) {
            const int id = GetNumasPhysicalNode(numaNode % count);
            if (id >= 0 && static_cast<unsigned>(id) < nodes->size) {
                numa_bitmask_clearall(nodes.get());
                numa_bitmask_setbit(nodes.get(), id);
                if (mbind(reinterpret_cast<void *>(begin), end - begin, MPOL_BIND,
                          nodes->maskp, nodes->size, MPOL_MF_MOVE | MPOL_MF_STRICT) == 0)
                    return true;
            }
        }
        numa_bitmask_clearall(nodes.get());
        for (int i = 0; i < count; ++i) {
            int id = GetNumasPhysicalNode(i);
            if (id < 0 || static_cast<unsigned>(id) >= nodes->size) return false;
            numa_bitmask_setbit(nodes.get(), id);
        }
        return mbind(reinterpret_cast<void *>(begin), end - begin, MPOL_INTERLEAVE,
                     nodes->maskp, nodes->size, MPOL_MF_MOVE | MPOL_MF_STRICT) == 0;
    }

    std::vector<std::vector<int>> GetNumasExpertWorkerIds() {
        HostMoePlacementScope placement(false);
        const auto *config = GetNumaConfig();
        std::vector<std::vector<int>> result(config->numaCnt);
        const auto interval = GetAlivePool()->curActivateThreadInterval;
        for (int node = 0; node < config->numaCnt; ++node)
            for (const auto &worker : config->numaToCpuDict[node])
                if (worker.first >= interval.first && worker.first < interval.second)
                    result[node].push_back(worker.first);
        return result;
    }

    namespace {
        struct NumasLinearGemmOp : MultiThreadBaseOp {
            const uint8_t *inputData;
            const uint8_t *weightData;
            float *outputData;
            void *finalOutput;
            const float *biasData;
            const float *finalizeBias;
            DataType inputType;
            DataType weightType;
            DataType outputType;
            int n, m, k;
            int localStart, localEnd, globalStart;

            NumasLinearGemmOp(
                    const uint8_t *inputData, DataType inputType,
                    const uint8_t *weightData, DataType weightType,
                    float *outputData, void *finalOutput,
                    DataType outputType, const float *biasData,
                    const float *finalizeBias,
                    int n, int m, int k,
                    int localStart, int localEnd, int globalStart)
                : inputData(inputData), weightData(weightData),
                  outputData(outputData), finalOutput(finalOutput),
                  biasData(biasData), finalizeBias(finalizeBias),
                  inputType(inputType), weightType(weightType),
                  outputType(outputType),
                  n(n), m(m), k(k),
                  localStart(localStart), localEnd(localEnd),
                  globalStart(globalStart) {}

            void Finalize() {
                const int start = globalStart + localStart;
                const int end = globalStart + localEnd;
                if (outputType == DataType::BFLOAT16) {
                    uint16_t *destination = (uint16_t*)finalOutput;
                    for (int row = 0; row < n; row++) {
                        const float *source =
                            outputData + (size_t)row * k;
                        uint16_t *current =
                            destination + (size_t)row * k;
                        if (finalizeBias == nullptr) {
                            for (int column = start; column < end;
                                 column++) {
                                current[column] =
                                    Float32ToBFloat16RNEBits(
                                        source[column]);
                            }
                        } else {
                            for (int column = start; column < end;
                                 column++) {
                                current[column] =
                                    Float32ToBFloat16RNEBits(
                                        source[column] +
                                        finalizeBias[column]);
                            }
                        }
                    }
                } else if (finalizeBias != nullptr) {
                    float *destination = (float*)finalOutput;
                    for (int row = 0; row < n; row++) {
                        float *current =
                            destination + (size_t)row * k;
                        for (int column = start; column < end;
                             column++) {
                            current[column] += finalizeBias[column];
                        }
                    }
                }
            }

            void Run() override {
                if (inputType == DataType::FLOAT32 &&
                    weightType == DataType::FLOAT32) {
                    MultiThreadLinearFloat32Float32Op(
                        (float*)inputData, (float*)weightData,
                        biasData == nullptr ? nullptr :
                            (float*)biasData + globalStart,
                        outputData + globalStart,
                        n, m, k, localStart, localEnd).Run();
                } else if (inputType == DataType::FLOAT32 &&
                           weightType == DataType::FLOAT16) {
                    MultiThreadLinearFloat32Float16Op(
                        (float*)inputData, (uint16_t*)weightData,
                        biasData == nullptr ? nullptr :
                            (float*)biasData + globalStart,
                        outputData + globalStart,
                        n, m, k, localStart, localEnd).Run();
                } else if (inputType == DataType::BFLOAT16 &&
                           weightType == DataType::FLOAT16) {
                    AssertInFastLLM(
                        LinearBFloat16Float16Decode_AVX512F_Kernel(
                            (uint16_t*)inputData,
                            (uint16_t*)weightData, nullptr,
                            outputData + globalStart,
                            n, m, k, localStart, localEnd),
                        "NUMA BF16 x FP16 decode kernel is unavailable.\n");
                } else {
                    FastllmGemm(
                        n, m, k,
                        inputData, GetDataBytes(inputType, 1, m),
                        weightData, GetDataBytes(weightType, 1, m),
                        outputData + globalStart,
                        GetDataBytes(DataType::FLOAT32, 1, k),
                        localStart, localEnd,
                        inputType, weightType, DataType::FLOAT32);
                }
                Finalize();
            }
        };

        struct NumasLinearWorkspace {
            std::unique_ptr<uint16_t[]> convertedBFloatInput;
            size_t convertedBFloatInputCapacity = 0;
            std::unique_ptr<float[]> convertedFloatInput;
            size_t convertedFloatInputCapacity = 0;
            std::unique_ptr<float[]> floatOutput;
            size_t floatOutputCapacity = 0;
            std::vector<std::vector<NumasLinearGemmOp>> gemmStorage;
            std::vector<std::vector<MultiThreadBaseOp*>> taskPointers;

            uint16_t *EnsureConvertedBFloatInput(size_t count) {
                if (convertedBFloatInputCapacity < count) {
                    convertedBFloatInput.reset(new uint16_t[count]);
                    convertedBFloatInputCapacity = count;
                }
                return convertedBFloatInput.get();
            }

            float *EnsureConvertedFloatInput(size_t count) {
                if (convertedFloatInputCapacity < count) {
                    convertedFloatInput.reset(new float[count]);
                    convertedFloatInputCapacity = count;
                }
                return convertedFloatInput.get();
            }

            float *EnsureFloatOutput(size_t count) {
                if (floatOutputCapacity < count) {
                    floatOutput.reset(new float[count]);
                    floatOutputCapacity = count;
                }
                return floatOutput.get();
            }
        };

        NumasLinearWorkspace &GetNumasLinearWorkspace() {
            static thread_local NumasLinearWorkspace workspace;
            return workspace;
        }

        bool CanUseNumasLinearPath(
                const Data &input, const Data &weight,
                const Data &output, const NumaConfig *numaConfig) {
            if ((input.dataType != DataType::FLOAT32 &&
                 input.dataType != DataType::BFLOAT16) ||
                output.dataType != input.dataType ||
                weight.dims.size() != 2 ||
                weight.dims[0] % numaConfig->numaCnt != 0) {
                return false;
            }
            switch (weight.dataType) {
                case DataType::FLOAT16:
                case DataType::BFLOAT16:
                case DataType::FP8_E4M3:
                case DataType::FP8_E4M3_BLOCK_128:
                case DataType::FP8_E4M3_PERCHANNEL:
                    return true;
                case DataType::FLOAT32:
                    return input.dataType == DataType::FLOAT32;
                default:
                    return false;
            }
        }

        void EnsureNumasLinearWeightRegistered(Data &weight) {
            if (IsNumasLinearWeightRegistered(&weight)) {
                return;
            }
            static std::mutex registrationMutex;
            std::lock_guard<std::mutex> guard(registrationMutex);
            if (IsNumasLinearWeightRegistered(&weight)) {
                return;
            }
            AssertInFastLLM(
                weight.cpuData != nullptr && !weight.isDiskWeight,
                "NUMA Linear requires a resident CPU weight before its first "
                "invocation.\n");
            // Ordinary Linear weights stay on CPU.  Unlike streamed MoE
            // weights, pinning them would defeat NUMA first-touch placement,
            // so always create node-local shards here.
            RegisterNumasImpl(&weight, "linearColumn", false);
        }

        template <typename Task>
        void BuildNumasLinearTaskPointers(
                std::vector<std::vector<Task>> &storage,
                std::vector<std::vector<MultiThreadBaseOp*>> &pointers) {
            pointers.resize(storage.size());
            for (size_t node = 0; node < storage.size(); node++) {
                pointers[node].clear();
                pointers[node].reserve(storage[node].size());
                for (Task &task : storage[node]) {
                    pointers[node].push_back(&task);
                }
            }
        }
    }

    void NumasLinearOp::Run(
            const std::string &opType, const fastllm::DataDict &datas,
            const fastllm::FloatDict &floatParams,
            const fastllm::IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &weight = *(datas.find("weight")->second);
        Data &bias = *(datas.find("bias")->second);
        auto *numaConfig = GetNumaConfig();

        if (!CanUseNumasLinearPath(input, weight, output, numaConfig)) {
            CpuLinearOp::Run(opType, datas, floatParams, intParams);
            return;
        }
        AssertInFastLLM(
            bias.dataType == DataType::FLOAT32,
            "Linear's bias' type should be float32.\n");

        const bool profile = GetFastllmEnv().printProfile;
        const auto begin = profile ? std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();
        EnsureNumasLinearWeightRegistered(weight);
        const auto registrationEnd = profile ?
            std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();
        output.Allocate();

        int n = input.Count(0) / input.dims.back();
        int m = input.dims.back();
        int k = output.dims.back();
        NumasLinearWorkspace &workspace = GetNumasLinearWorkspace();

        const float *biasData = bias.dims.empty() ? nullptr :
            (const float*)bias.cpuData;
        const uint8_t *gemmInput = input.cpuData;
        DataType gemmInputType = input.dataType;
        const DataType weightType = weight.GetDataType();
        if (input.dataType == DataType::FLOAT32 &&
            weightType != DataType::FLOAT32 &&
            weightType != DataType::FLOAT16) {
            uint16_t *converted = workspace.EnsureConvertedBFloatInput(
                (size_t)n * m);
            RunMultiThreadConvertFromFloat32(
                converted, DataType::BFLOAT16,
                (const float*)input.cpuData, n, m, GetHostMoePool());
            gemmInput = (const uint8_t*)converted;
            gemmInputType = DataType::BFLOAT16;
        } else if (input.dataType == DataType::BFLOAT16 &&
                   weightType == DataType::FLOAT16 &&
                   (n != 1 ||
                    !GetCPUInstructInfo()->hasAVX512F)) {
            float *converted = workspace.EnsureConvertedFloatInput(
                (size_t)n * m);
            BFloat16ToFloat32(
                (uint16_t*)input.cpuData, converted, n * m);
            gemmInput = (const uint8_t*)converted;
            gemmInputType = DataType::FLOAT32;
        }

        float *floatOutput = output.dataType == DataType::FLOAT32 ?
            (float*)output.cpuData :
            workspace.EnsureFloatOutput((size_t)n * k);
        const bool biasAppliedInGemm =
            gemmInputType == DataType::FLOAT32 &&
            (weight.GetDataType() == DataType::FLOAT32 ||
             weight.GetDataType() == DataType::FLOAT16);
        const float *finalizeBias = biasAppliedInGemm ? nullptr : biasData;
        const auto prepareEnd = profile ? std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();

        const int columnsPerNode = k / numaConfig->numaCnt;
        workspace.gemmStorage.resize(numaConfig->numaCnt);
        for (int node = 0; node < numaConfig->numaCnt; node++) {
            auto &storage = workspace.gemmStorage[node];
            storage.clear();
            int workers = std::max(
                1, (int)numaConfig->numaToCpuDict[node].size());
            int taskCount = std::min(workers, columnsPerNode);
            // Only collapse extreme one-column/two-column shards.  Wider
            // projections still benefit from all available memory channels.
            if (columnsPerNode < workers * 2) {
                constexpr int minColumnsPerTask = 8;
                int usefulTasks =
                    (columnsPerNode + minColumnsPerTask - 1) /
                    minColumnsPerTask;
                taskCount = std::min(workers, usefulTasks);
            }
            int columnsPerTask =
                (columnsPerNode + taskCount - 1) / taskCount;
            storage.reserve(taskCount);
            int globalStart = node * columnsPerNode;
            for (int start = 0; start < columnsPerNode;
                 start += columnsPerTask) {
                storage.emplace_back(
                    gemmInput, gemmInputType,
                    weight.numasData[node], weight.GetDataType(),
                    floatOutput, output.cpuData, output.dataType,
                    biasData, finalizeBias, n, m, k, start,
                    std::min(start + columnsPerTask, columnsPerNode),
                    globalStart);
            }
        }
        BuildNumasLinearTaskPointers(
            workspace.gemmStorage, workspace.taskPointers);
        ScheduleDeepSeekV4NumasMoeTasks(workspace.taskPointers, false);
        const auto gemmEnd = profile ? std::chrono::steady_clock::now() :
            std::chrono::steady_clock::time_point();

        if (profile) {
            const auto end = std::chrono::steady_clock::now();
            double registrationSeconds =
                std::chrono::duration<double>(registrationEnd - begin).count();
            double prepareSeconds =
                std::chrono::duration<double>(
                    prepareEnd - registrationEnd).count();
            double gemmSeconds =
                std::chrono::duration<double>(gemmEnd - prepareEnd).count();
            double finalizeSeconds =
                std::chrono::duration<double>(end - gemmEnd).count();
            double flops = 2.0 * (double)n * m * k;
            printf(
                "[fastllm-profile-numas-linear] n=%d m=%d k=%d "
                "input=%s weight=%s register=%.6f prepare=%.6f "
                "gemm=%.6f finalize=%.6f compute=%.6f total=%.6f "
                "gflops=%.3f\n",
                n, m, k, GetDataTypeName(input.dataType).c_str(),
                GetDataTypeName(weight.GetDataType()).c_str(),
                registrationSeconds, prepareSeconds, gemmSeconds,
                finalizeSeconds,
                prepareSeconds + gemmSeconds + finalizeSeconds,
                registrationSeconds + prepareSeconds + gemmSeconds +
                    finalizeSeconds,
                flops / gemmSeconds / 1.0e9);
        }
    }

    static bool CanUseCudaMoePrefill(DataType inputType, Data **weights, int weightsBatch) {
#ifndef USE_CUDA
        return false;
#else
        for (int i = 0; i < weightsBatch; i++) {
            if (weights[i] == nullptr) {
                continue;
            }
            // Match DoCudaLinear's dispatch key. GetDataType() expands GGUF into
            // its concrete ggml subtype, while the CUDA path accepts the common
            // DATA_GGUF_FORMAT storage type.
            DataType weightType = weights[i]->dataType;
            // Compact group-32 weights already have a bandwidth-efficient
            // AVX512-VNNI path.  Streaming many small experts over PCIe and
            // dequantizing them on every prefill is slower, and the dynamic
            // curve calibration itself can take minutes.  This only disables
            // NUMA-to-CUDA streaming; CUDA-resident INT4_GROUP32 weights still
            // use the native CUDA kernels below the normal Linear/MergeMOE path.
            if (weightType == DataType::INT4_GROUP32 &&
                GetCPUInstructInfo()->hasAVX512VNNI) {
                static std::once_flag compactWarningOnce;
                std::call_once(compactWarningOnce, []() {
                    printf("[Fastllm] NUMA GPU prefill keeps compact int4_group32 experts on NUMA: AVX512-VNNI is faster than sparse PCIe weight streaming.\n");
                });
                return false;
            }
            // DATA_GGUF_FORMAT alone does not establish CUDA support: some
            // NUMA R4 layouts must also have a matching GPU dequantizer.
            // Retain these experts on NUMA instead of failing after upload.
            if (weightType == DataType::DATA_GGUF_FORMAT) {
                auto type = static_cast<ggml_type>(weights[i]->ggmlType);
                if (!weights[i]->IsRepacked && !weights[i]->disableGGUFRepack &&
                    !(GetEnableAMX() && GetCPUInstructInfo()->hasAMX)) {
                    if (auto repack = get_repack_info(type)) type = repack->new_type;
                }
                if (!FastllmCudaGGUFPrefillSupported(inputType, type)) return false;
            }
            if (!IsCudaLinearDataTypeSupported(inputType, weightType, DataType::FLOAT32)) {
                static std::once_flag warningOnce;
                std::call_once(warningOnce, [inputType, weightType]() {
                    printf("[Fastllm] NUMA GPU prefill disabled: CUDA Linear does not support %s activations with %s MoE weights.\n",
                           GetDataTypeName(inputType).c_str(), GetDataTypeName(weightType).c_str());
                });
                return false;
            }
        }
        return true;
#endif
    }

    struct NumaWorkStealingOp : MultiThreadBaseOp {
        struct alignas(64) TaskState {
            std::atomic<int> curr;
            int end;
            std::vector<MultiThreadBaseOp*> tasks;
            std::atomic<bool> completed;
        };
        
        int threadId;
        int numaId;
        std::vector<TaskState*>* allStates;
        TaskState* myState;
        NumaConfig* numaConfig;
        
        NumaWorkStealingOp(int tid, int nid, std::vector<TaskState*>* states, 
                      TaskState* state, NumaConfig* config) 
            : threadId(tid), numaId(nid), allStates(states), 
              myState(state), numaConfig(config) {}
        
        void Run() override {
            // 首先执行自己的任务
            processOwnTasks();
            
            // 然后从同一NUMA节点的其他线程偷取任务
            stealFromSameNuma();
            
            // 标记完成
            myState->completed.store(true, std::memory_order_release);
        }
        
    private:
        void processOwnTasks() {
            while (true) {
                int taskId = myState->curr.fetch_add(1, std::memory_order_acq_rel);
                if (taskId >= myState->end) {
                    break;
                }
                if (taskId < myState->tasks.size()) {
                    myState->tasks[taskId]->Run();
                }
            }
        }
        
        void stealFromSameNuma() {
            // 获取同一NUMA节点的所有线程
            auto& numaThreads = numaConfig->numaToCpuDict[numaId];
            
            // 利用连续性计算位置：当前线程ID - NUMA节点第一个线程ID
            int numaStartThread = numaThreads[0].first;
            int myPos = threadId - numaStartThread;
            
            // 从当前线程开始，环形遍历其他线程
            for (int offset = 1; offset < numaThreads.size(); offset++) {
                int targetPos = (myPos + offset) % numaThreads.size();
                int tid = numaThreads[targetPos].first;
                
                TaskState* otherState = (*allStates)[tid];
                if (otherState == nullptr) continue;
                
                // 检查是否还有任务可偷
                while (true) {
                    int taskId = otherState->curr.fetch_add(1, std::memory_order_acq_rel);
                    if (taskId >= otherState->end) {
                        break;
                    }
                    if (taskId < otherState->tasks.size()) {
                        otherState->tasks[taskId]->Run();
                    }
                }
            }
        }
    };
    
    // 重构的动态任务调度函数，支持work-stealing
    void DynamicScheduleTasks(
            std::vector<std::vector<MultiThreadBaseOp*>>& ops,
            bool deleteTasks = true) {
        auto *pool = GetHostMoePool();
        auto *numaConfig = GetNumaConfig();
        
        // 创建任务状态数组
        using TaskState = typename NumaWorkStealingOp::TaskState;
        std::vector<TaskState*> taskStates(numaConfig->threads, nullptr);
        
        // 为每个线程分配任务状态
        for (int i = 0; i < numaConfig->threads; i++) {
            taskStates[i] = new (std::align_val_t{64}) TaskState();
            taskStates[i]->curr.store(0, std::memory_order_relaxed);
            taskStates[i]->end = 0;
            taskStates[i]->completed.store(false, std::memory_order_relaxed);
        }
        
        // 分配任务到各个线程
        int totalOps = 0;
        for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
            totalOps += ops[nid].size();
            
            if (ops[nid].empty()) continue;
            
            int threadNum = numaConfig->numaToCpuDict[nid].size();
            if (threadNum == 0) continue;
            
            // 计算每个线程的任务数量
            int tasksPerThread = ops[nid].size() / threadNum;
            int remainingTasks = ops[nid].size() % threadNum;
            
            int taskIndex = 0;
            for (int i = 0; i < threadNum; i++) {
                int tid = numaConfig->numaToCpuDict[nid][i].first;
                int numTasks = tasksPerThread + (i < remainingTasks ? 1 : 0);
                
                if (numTasks > 0) {
                    // 分配任务到该线程
                    taskStates[tid]->tasks.clear();
                    taskStates[tid]->tasks.reserve(numTasks);
                    
                    for (int j = 0; j < numTasks && taskIndex < ops[nid].size(); j++) {
                        taskStates[tid]->tasks.push_back(ops[nid][taskIndex++]);
                    }
                    
                    taskStates[tid]->curr.store(0, std::memory_order_relaxed);
                    taskStates[tid]->end = taskStates[tid]->tasks.size();
                } else {
                    taskStates[tid]->end = 0;
                }
            }
        }
        
        // 创建work-stealing ops并提交到线程池
        std::vector<NumaWorkStealingOp*> wsOps(numaConfig->threads);
        for (int i = 0; i < numaConfig->threads; i++) {
            int numaId = numaConfig->threadIdToNumaDict[i];
            wsOps[i] = new NumaWorkStealingOp (
                i, numaId, &taskStates, taskStates[i], numaConfig
            );
            
            // 只有有任务的线程才启动
            if (taskStates[i] != nullptr && taskStates[i]->end > 0) {
                pool->PushOp(i, wsOps[i]);
            } else {
                // 没有任务的线程也要启动，以便参与work-stealing
                taskStates[i]->completed.store(true, std::memory_order_release);
                pool->PushOp(i, wsOps[i]);
            }
        }
        // 等待所有线程完成
        for (int i = 0; i < numaConfig->threads; i++) {
            pool->Wait(i);
        }
        
        // 清理资源
        for (int i = 0; i < numaConfig->threads; i++) {
            delete wsOps[i];
            if (taskStates[i] != nullptr) {
                taskStates[i]->~TaskState();
                #if __cpp_aligned_new >= 201606
                    operator delete(taskStates[i], std::align_val_t{64});
                #else
                    free_aligned(taskStates[i], sizeof(TaskState));
                #endif
            }
        }
        
        // Delete heap-backed tasks.  Small grouped decode can instead pass
        // pointers into reusable contiguous storage.
        if (deleteTasks) {
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                for (auto* op : ops[nid]) {
                    delete op;
                }
            }
        }
    }

    namespace {
        size_t AlignNumaArenaOffset(size_t value) {
            return (value + 63) & ~(size_t)63;
        }

        struct NumasLinearArenaEntry {
            Data *weight;
            size_t shardBytes;
            size_t offset;
        };

        DataType PredictRegisteredNumasLinearType(const Data &weight) {
            if (weight.dataType == DataType::FP8_E4M3) {
                return weight.blockM == 128 ?
                    DataType::FP8_E4M3_BLOCK_128 :
                    DataType::FP8_E4M3_PERCHANNEL;
            }
            if (weight.dataType == DataType::NVFP4) {
                if (GetNVFP4ScaleData(weight) == nullptr) {
                    return DataType::NVFP4_BLOCK_16;
                }
                const bool useBlock32 = weight.blockM == 32 &&
                    NumasNvfp4Block32Available();
                return useBlock32 ?
                    DataType::NVFP4_BLOCK_32_E8M0 :
                    DataType::NVFP4_BLOCK_16_E8M0;
            }
            if (weight.dataType == DataType::NVFP4_BLOCK_16_E4M3) {
                return DataType::NVFP4_BLOCK_16_E4M3_PACKED;
            }
            if (weight.dataType == DataType::INT8) {
                return DataType::INT8_PERCHANNEL;
            }
            if (weight.dataType == DataType::INT4_NOZERO) {
                return DataType::INT4_PERCHANNEL;
            }
            if (weight.dataType == DataType::INT4_GROUP) {
                return weight.groupCnt == 128 ?
                    DataType::INT4_GROUP128 : DataType::INT4_GROUP32;
            }
            return weight.dataType;
        }

        struct NumasBatchRegisterAndCopyOp : MultiThreadBaseOp {
            Data *weight;
            std::vector<uint8_t*> *arenas;
            size_t offset;
            size_t shardBytes;
            int numaCount;

            NumasBatchRegisterAndCopyOp(
                    Data *weight, std::vector<uint8_t*> *arenas,
                    size_t offset, size_t shardBytes, int numaCount)
                : weight(weight), arenas(arenas), offset(offset),
                  shardBytes(shardBytes), numaCount(numaCount) {}

            void Run() override {
                // Reuse the exact conversion and format dispatch used by
                // MergeMOE.  The short-lived shards are deliberately
                // unpinned: they are copied into the layer arena immediately.
                RegisterNumasImpl(weight, "linearColumn", false);
                AssertInFastLLM(
                    (int)weight->numasData.size() == numaCount,
                    "RegisterNumasLinearWeightBatch produced an incomplete "
                    "temporary shard table.");
                int rowsPerNode = weight->dims[0] / numaCount;
                size_t actualShardBytes = (size_t)rowsPerNode *
                    GetDataBytes(weight->GetDataType(), 1, weight->dims[1]);
                AssertInFastLLM(
                    actualShardBytes == shardBytes,
                    "RegisterNumasLinearWeightBatch predicted an invalid "
                    "packed row size.");
                for (int node = 0; node < numaCount; node++) {
                    uint8_t *temporary = weight->numasData[node];
                    uint8_t *destination = (*arenas)[node] + offset;
                    AssertInFastLLM(
                        temporary != nullptr,
                        "RegisterNumasLinearWeightBatch produced a missing "
                        "temporary NUMA shard.");
                    memcpy(destination, temporary, shardBytes);
                    free_aligned_numa(temporary, shardBytes);
                    weight->numasData[node] = destination;
                }
                weight->isPinned = false;
            }
        };
    }

    void RegisterNumasLinearWeightBatch(const std::vector<Data*> &weights) {
        auto *numaConfig = GetNumaConfig();
        std::vector<Data*> ggufPending;
        std::vector<Data*> genericPending;
        std::set<Data*> seen;
        ggufPending.reserve(weights.size());
        genericPending.reserve(weights.size());
        for (Data *weight : weights) {
            if (weight == nullptr || !weight->numasData.empty() ||
                !seen.insert(weight).second) {
                continue;
            }
            AssertInFastLLM(
                !weight->isDiskWeight && weight->cpuData != nullptr &&
                IsNumasLinearWeightSupported(weight),
                "RegisterNumasLinearWeightBatch received an unsupported "
                "or non-resident linear weight.");
            AssertInFastLLM(
                weight->dims[0] % numaConfig->numaCnt == 0,
                "RegisterNumasLinearWeightBatch requires rows divisible by "
                "the NUMA node count.");
            if (weight->dataType == DataType::DATA_GGUF_FORMAT) {
                ggufPending.push_back(weight);
            } else {
                genericPending.push_back(weight);
            }
        }
        if (ggufPending.empty() && genericPending.empty()) {
            return;
        }

        AliveThreadPool *pool = GetHostMoePool();
        if (!ggufPending.empty()) {
            // Repack every GGUF tensor before any row shard is copied.
            // Q*_K_R4 packs groups of rows together, so repacking a shard
            // independently would change its layout at the node boundary.
            int threadCount = std::min(
                (int)ggufPending.size(), numaConfig->threads);
            std::vector<MultiThreadRepackWeightsOp*> repackOps;
            repackOps.reserve(threadCount);
            for (int thread = 0; thread < threadCount; thread++) {
                int start = (int)((int64_t)ggufPending.size() * thread /
                                  threadCount);
                int end = (int)((int64_t)ggufPending.size() * (thread + 1) /
                                threadCount);
                repackOps.push_back(new MultiThreadRepackWeightsOp(
                    ggufPending.data(), start, end));
                pool->PushOp(thread, repackOps.back());
            }
            for (int thread = 0; thread < threadCount; thread++) {
                pool->Wait(thread);
                delete repackOps[thread];
            }

            std::vector<NumasLinearArenaEntry> entries;
            entries.reserve(ggufPending.size());
            size_t arenaBytes = 0;
            for (Data *weight : ggufPending) {
                int rowsPerNode = weight->dims[0] / numaConfig->numaCnt;
                size_t rowBytes = GetDataBytes(
                    weight->GetDataType(), 1, weight->dims[1]);
                size_t shardBytes = (size_t)rowsPerNode * rowBytes;
                arenaBytes = AlignNumaArenaOffset(arenaBytes);
                entries.push_back({weight, shardBytes, arenaBytes});
                arenaBytes += shardBytes;
            }
            arenaBytes = AlignNumaArenaOffset(arenaBytes);

            std::vector<uint8_t*> arenas(
                numaConfig->numaCnt, nullptr);
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                arenas[node] = (uint8_t*)allocate_aligned_numa(
                    arenaBytes, node);
                AssertInFastLLM(
                    arenas[node] != nullptr,
                    "RegisterNumasLinearWeightBatch failed to allocate a "
                    "GGUF NUMA weight arena.");
            }

            std::vector<std::vector<MultiThreadBaseOp*>> copyOps(
                numaConfig->numaCnt);
            for (const NumasLinearArenaEntry &entry : entries) {
                Data *weight = entry.weight;
                weight->numasData.resize(numaConfig->numaCnt);
                for (int node = 0; node < numaConfig->numaCnt; node++) {
                    uint8_t *destination = arenas[node] + entry.offset;
                    const uint8_t *source = weight->cpuData +
                        (size_t)node * entry.shardBytes;
                    weight->numasData[node] = destination;
                    copyOps[node].push_back(new NumasBatchMemcpyOp(
                        destination, source, entry.shardBytes));
                }
            }
            DynamicScheduleTasks(copyOps);

            for (Data *weight : ggufPending) {
                weight->expansionBytes = weight->GetBytes();
                weight->isPinned = false;
                delete[] weight->cpuData;
                weight->cpuData = nullptr;
            }
        }

        if (!genericPending.empty()) {
            // RegisterNumas owns all non-GGUF conversions used by MergeMOE.
            // Predict only the final row size here so that one layer arena can
            // be allocated up front; each worker converts into short-lived
            // shards and immediately consolidates them into that arena.
            std::vector<NumasLinearArenaEntry> entries;
            entries.reserve(genericPending.size());
            size_t arenaBytes = 0;
            for (Data *weight : genericPending) {
                DataType packedType =
                    PredictRegisteredNumasLinearType(*weight);
                int rowsPerNode = weight->dims[0] / numaConfig->numaCnt;
                size_t rowBytes = GetDataBytes(
                    packedType, 1, weight->dims[1]);
                size_t shardBytes = (size_t)rowsPerNode * rowBytes;
                arenaBytes = AlignNumaArenaOffset(arenaBytes);
                entries.push_back({weight, shardBytes, arenaBytes});
                arenaBytes += shardBytes;
            }
            arenaBytes = AlignNumaArenaOffset(arenaBytes);

            std::vector<uint8_t*> arenas(
                numaConfig->numaCnt, nullptr);
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                arenas[node] = (uint8_t*)allocate_aligned_numa(
                    arenaBytes, node);
                AssertInFastLLM(
                    arenas[node] != nullptr,
                    "RegisterNumasLinearWeightBatch failed to allocate a "
                    "generic NUMA weight arena.");
            }

            std::vector<std::vector<MultiThreadBaseOp*>> registerOps(
                numaConfig->numaCnt);
            for (size_t i = 0; i < entries.size(); i++) {
                const NumasLinearArenaEntry &entry = entries[i];
                registerOps[i % numaConfig->numaCnt].push_back(
                    new NumasBatchRegisterAndCopyOp(
                        entry.weight, &arenas, entry.offset,
                        entry.shardBytes, numaConfig->numaCnt));
            }
            DynamicScheduleTasks(registerOps);
        }
#if defined(__linux__) && defined(__GLIBC__)
        // Safetensors may place hundreds of gigabytes of small expert
        // allocations in glibc arenas.  Returning the just-freed source
        // pages after every layer keeps warmup RSS close to the final NUMA
        // shard size instead of retaining both complete copies.
        malloc_trim(0);
#endif
    }

    namespace {
        bool IsKimiK3NumaWeight(const Data *weight) {
            return IsNumasLinearWeightRegistered(weight);
        }

        struct KimiK3NumaFormatGroup {
            DataType inputType = DataType::FLOAT32;
            std::vector<int> experts;
            int lines = 0;
        };

        bool IsDirectBFloat16Q8KType(DataType dataType) {
#ifdef __AVX2__
            return IsQ8KActivationType(dataType);
#else
            return false;
#endif
        }

        inline float KimiK3MulAddPreserveOrder(
                float left, float right, float sum) {
            float product = left * right;
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
            __asm__ __volatile__("" : "+x"(product));
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
            __asm__ __volatile__("" : "+w"(product));
#elif defined(__GNUC__) || defined(__clang__)
            __asm__ __volatile__("" : "+m"(product));
#endif
            return sum + product;
        }

        struct MultiThreadKimiK3NumaActivationOp : MultiThreadBaseOp {
            const float *gate;
            const float *up;
            uint16_t *activated;
            size_t start;
            size_t end;
            float beta;
            float linearBeta;

            MultiThreadKimiK3NumaActivationOp(
                    const float *gate, const float *up,
                    uint16_t *activated,
                    size_t start, size_t end, float beta, float linearBeta)
                : gate(gate), up(up), activated(activated),
                  start(start), end(end), beta(beta),
                  linearBeta(linearBeta) {}

            void Run() override {
                for (size_t i = start; i < end; i++) {
                    float gateValue = RoundFloat32ToBFloat16RNE(gate[i]);
                    float upValue = RoundFloat32ToBFloat16RNE(up[i]);
                    float sigmoid =
                        1.0f / (1.0f + std::exp(-gateValue));
                    float situ = beta * std::tanh(gateValue / beta) *
                                 sigmoid;
                    float boundedUp = linearBeta > 0.0f ?
                        linearBeta * std::tanh(upValue / linearBeta) :
                        upValue;
                    uint16_t bits = Float32ToBFloat16RNEBits(
                        situ * boundedUp);
                    activated[i] = bits;
                }
            }
        };

#ifdef __AVX2__
        inline __m256 RoundKimiK3Float32ToBFloat16Avx2(__m256 value) {
            __m256i bits = _mm256_castps_si256(value);
            const __m256i one = _mm256_set1_epi32(1);
            const __m256i bias = _mm256_add_epi32(
                _mm256_set1_epi32(0x7fff),
                _mm256_and_si256(_mm256_srli_epi32(bits, 16), one));
            bits = _mm256_add_epi32(bits, bias);
            bits = _mm256_slli_epi32(
                _mm256_srli_epi32(bits, 16), 16);
            return _mm256_castsi256_ps(bits);
        }

        inline void StoreKimiK3Float32AsBFloat16Avx2(
                uint16_t *destination, __m256 value) {
            __m256i bits = _mm256_castps_si256(value);
            const __m256i one = _mm256_set1_epi32(1);
            const __m256i bias = _mm256_add_epi32(
                _mm256_set1_epi32(0x7fff),
                _mm256_and_si256(_mm256_srli_epi32(bits, 16), one));
            bits = _mm256_srli_epi32(
                _mm256_add_epi32(bits, bias), 16);
            const __m128i packed = _mm_packus_epi32(
                _mm256_castsi256_si128(bits),
                _mm256_extracti128_si256(bits, 1));
            _mm_storeu_si128((__m128i*)destination, packed);
        }

        inline __m256 KimiK3MulAddPreserveOrderAvx2(
                __m256 left, __m256 right, __m256 sum) {
            __m256 product = _mm256_mul_ps(left, right);
#if defined(__GNUC__) || defined(__clang__)
            // The reference path rounds the multiplication to FLOAT32
            // before the addition.  A compiler is otherwise allowed to
            // contract these intrinsics into FMA and change the final BF16
            // bit by one ULP in cancellation-heavy rows.
            __asm__ __volatile__("" : "+x"(product));
#endif
            return _mm256_add_ps(sum, product);
        }
#endif

        struct MultiThreadKimiK3NumaFusedReduceOp : MultiThreadBaseOp {
            const float *downOutput;
            const int *routedLineOffsets;
            const float *score;
            uint16_t *output;
            int token;
            int topk;
            int outputDimension;
            int startChannel;
            int endChannel;

            MultiThreadKimiK3NumaFusedReduceOp(
                    const float *downOutput,
                    const int *routedLineOffsets,
                    const float *score, uint16_t *output,
                    int token, int topk, int outputDimension,
                    int startChannel, int endChannel)
                : downOutput(downOutput),
                  routedLineOffsets(routedLineOffsets), score(score),
                  output(output), token(token), topk(topk),
                  outputDimension(outputDimension),
                  startChannel(startChannel), endChannel(endChannel) {}

            void Run() override {
                const int routeBase = token * topk;
                uint16_t *destination =
                    output + (size_t)token * outputDimension;
                int channel = startChannel;
#ifdef __AVX2__
                for (; channel + 7 < endChannel; channel += 8) {
                    __m256 sum = _mm256_setzero_ps();
                    for (int slot = 0; slot < topk; slot++) {
                        const int line =
                            routedLineOffsets[routeBase + slot];
                        if (line < 0) {
                            continue;
                        }
                        const float *source = downOutput +
                            (size_t)line * outputDimension + channel;
                        const __m256 rounded =
                            RoundKimiK3Float32ToBFloat16Avx2(
                                _mm256_loadu_ps(source));
                        sum = KimiK3MulAddPreserveOrderAvx2(
                            rounded,
                            _mm256_set1_ps(score[routeBase + slot]), sum);
                    }
                    StoreKimiK3Float32AsBFloat16Avx2(
                        destination + channel, sum);
                }
#endif
                for (; channel < endChannel; channel++) {
                    float sum = 0.0f;
                    for (int slot = 0; slot < topk; slot++) {
                        const int line =
                            routedLineOffsets[routeBase + slot];
                        if (line < 0) {
                            continue;
                        }
                        sum = KimiK3MulAddPreserveOrder(
                            RoundFloat32ToBFloat16RNE(
                                downOutput[(size_t)line *
                                           outputDimension + channel]),
                            score[routeBase + slot], sum);
                    }
                    destination[channel] =
                        Float32ToBFloat16RNEBits(sum);
                }
            }
        };

        struct KimiK3NumaGemmInvocation {
            const std::vector<uint8_t*> *convertedInputs = nullptr;
            const std::vector<int> *routeCounts = nullptr;
            const std::vector<int> *expertLineOffsets = nullptr;
            const std::vector<int> *convertedLineOffsets = nullptr;
            float *firstOutput = nullptr;
            float *secondOutput = nullptr;
            size_t inputRowBytes = 0;
        };

        // Weight pointers, dimensions and output-column ranges never change
        // after NUMA warmup.  Keep them in a per-expert plan and read the
        // small invocation context below at execution time.  This avoids
        // rewriting every GEMM descriptor for every decoded token while
        // retaining the same FastllmGemm call and scheduling granularity.
        struct MultiThreadKimiK3NumaCachedGemmOp : MultiThreadBaseOp {
            KimiK3NumaGemmInvocation *invocation;
            uint8_t *weightData;
            DataType inputDataType;
            DataType weightDataType;
            int node;
            int expert;
            int outputSlot;
            int m;
            int k;
            int st;
            int end;
            int globalOutputOffset;

            MultiThreadKimiK3NumaCachedGemmOp(
                    KimiK3NumaGemmInvocation *invocation,
                    uint8_t *weightData, DataType inputDataType,
                    DataType weightDataType, int node, int expert,
                    int outputSlot, int m, int k, int st, int end,
                    int globalOutputOffset)
                : invocation(invocation), weightData(weightData),
                  inputDataType(inputDataType),
                  weightDataType(weightDataType), node(node), expert(expert),
                  outputSlot(outputSlot), m(m), k(k), st(st), end(end),
                  globalOutputOffset(globalOutputOffset) {}

            void Run() override {
                AssertInFastLLM(
                    invocation != nullptr &&
                    invocation->convertedInputs != nullptr &&
                    node < (int)invocation->convertedInputs->size(),
                    "KimiK3 NUMA cached GEMM has no invocation input.");
                const int rows = (*invocation->routeCounts)[expert];
                const int inputLine =
                    (*invocation->convertedLineOffsets)[expert];
                const int outputLine =
                    (*invocation->expertLineOffsets)[expert];
                uint8_t *input =
                    (*invocation->convertedInputs)[node] +
                    (size_t)inputLine * invocation->inputRowBytes;
                float *outputBase = outputSlot == 0 ?
                    invocation->firstOutput : invocation->secondOutput;
                AssertInFastLLM(
                    rows > 0 && inputLine >= 0 && outputLine >= 0 &&
                    outputBase != nullptr,
                    "KimiK3 NUMA cached GEMM has an invalid invocation.");
                uint8_t *output = (uint8_t*)(
                    outputBase + (size_t)outputLine * k +
                    globalOutputOffset);
                FastllmGemm(
                    rows, m, k,
                    input, invocation->inputRowBytes,
                    weightData, GetDataBytes(weightDataType, 1, m),
                    output, GetDataBytes(DataType::FLOAT32, 1, k),
                    st, end, inputDataType, weightDataType,
                    DataType::FLOAT32);
            }
        };

        struct KimiK3NumaExpertGemmTaskPlan {
            Data *firstWeight = nullptr;
            Data *secondWeight = nullptr;
            DataType firstWeightType = DataType::FLOAT32;
            DataType secondWeightType = DataType::FLOAT32;
            std::vector<uint8_t*> firstWeightData;
            std::vector<uint8_t*> secondWeightData;
            std::vector<std::vector<MultiThreadKimiK3NumaCachedGemmOp>>
                storage;
        };

        struct KimiK3NumaGemmTaskCache {
            KimiK3NumaGemmInvocation invocation;
            std::vector<std::unique_ptr<KimiK3NumaExpertGemmTaskPlan>>
                expertPlans;
            std::vector<std::vector<MultiThreadBaseOp*>> pointers;
        };

        struct MultiThreadKimiK3NumaGatherConvertOp : MultiThreadBaseOp {
            uint8_t *destination;
            DataType destinationType;
            const uint16_t *source;
            const int *sourceRows;
            size_t columns;
            size_t startRow;
            size_t endRow;

            MultiThreadKimiK3NumaGatherConvertOp(
                    uint8_t *destination, DataType destinationType,
                    const uint16_t *source, const int *sourceRows,
                    size_t columns, size_t startRow, size_t endRow)
                : destination(destination),
                  destinationType(destinationType), source(source),
                  sourceRows(sourceRows), columns(columns),
                  startRow(startRow), endRow(endRow) {}

            void Run() override {
                const size_t rowBytes =
                    GetDataBytes(destinationType, 1, columns);
                for (size_t row = startRow; row < endRow; row++) {
                    ConvertFromBFloat16(
                        destination + row * rowBytes, destinationType,
                        source + (size_t)sourceRows[row] * columns,
                        1, columns);
                }
            }
        };

        class KimiK3NumaLocalBufferSet {
        public:
            KimiK3NumaLocalBufferSet() = default;
            KimiK3NumaLocalBufferSet(
                const KimiK3NumaLocalBufferSet &) = delete;
            KimiK3NumaLocalBufferSet &operator=(
                const KimiK3NumaLocalBufferSet &) = delete;

            ~KimiK3NumaLocalBufferSet() {
                Release();
            }

            void Ensure(int numaCount, size_t bytes) {
                if ((int)pointers.size() != numaCount) {
                    Release();
                    pointers.assign(numaCount, nullptr);
                    capacities.assign(numaCount, 0);
                }
                for (int node = 0; node < numaCount; node++) {
                    if (capacities[node] >= bytes) {
                        continue;
                    }
                    if (pointers[node] != nullptr) {
                        free_aligned_numa(pointers[node], capacities[node]);
                    }
                    pointers[node] = (uint8_t*)allocate_aligned_numa(
                        bytes, node);
                    AssertInFastLLM(
                        pointers[node] != nullptr,
                        "KimiK3 failed to allocate a node-local activation "
                        "buffer.");
                    capacities[node] = bytes;
                }
            }

            const std::vector<uint8_t*> &Pointers() const {
                return pointers;
            }

        private:
            void Release() {
                for (size_t node = 0; node < pointers.size(); node++) {
                    if (pointers[node] != nullptr) {
                        free_aligned_numa(pointers[node], capacities[node]);
                    }
                }
                pointers.clear();
                capacities.clear();
            }

            std::vector<uint8_t*> pointers;
            std::vector<size_t> capacities;
        };

        struct KimiK3NumaWorkspace {
            std::vector<float, alignedAllocator<float, 64>> gateOutput;
            std::vector<float, alignedAllocator<float, 64>> upOutput;
            std::vector<float, alignedAllocator<float, 64>> downOutput;
            std::vector<uint16_t, alignedAllocator<uint16_t, 64>>
                gatheredInput;
            std::vector<uint16_t, alignedAllocator<uint16_t, 64>>
                conversionBfloat16;
            std::vector<uint16_t, alignedAllocator<uint16_t, 64>> activated;
            std::vector<uint8_t, alignedAllocator<uint8_t, 64>>
                convertedInput;
            KimiK3NumaLocalBufferSet numaConvertedInput;
            std::vector<uint8_t*> activeConvertedInputs;
            std::vector<std::vector<std::pair<int, int>>> routes;
            std::vector<int> activeExperts;
            std::vector<int> routeCounts;
            std::vector<int> expertLineOffsets;
            std::vector<int> convertedLineOffsets;
            std::vector<int> conversionSourceRows;
            std::vector<int> expertLineTokens;
            std::vector<int> routedLineOffsets;
            std::map<std::array<uintptr_t, 8>, KimiK3NumaGemmTaskCache>
                gemmTaskCaches;
            std::vector<
                std::vector<MultiThreadKimiK3NumaGatherConvertOp>>
                convertTaskStorage;
            std::vector<std::vector<MultiThreadKimiK3NumaActivationOp>>
                activationTaskStorage;
            std::vector<std::vector<MultiThreadKimiK3NumaFusedReduceOp>>
                reduceTaskStorage;
            std::vector<std::vector<MultiThreadBaseOp*>> taskPointers;
#ifdef USE_CUDA
            std::unique_ptr<void, FastllmCudaHostFreeDeleter>
                pinnedInput {nullptr};
            size_t pinnedInputBytes = 0;
            std::unique_ptr<void, FastllmCudaHostFreeDeleter>
                pinnedOutput {nullptr};
            size_t pinnedOutputBytes = 0;
            std::unique_ptr<void, FastllmCudaFreeDeleter>
                gpuOutputStaging {nullptr};
            size_t gpuOutputStagingBytes = 0;
            int gpuOutputStagingDevice = -1;
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter>
                inputCopyStream {
                    nullptr, FastllmCudaStreamDestroyDeleter {}
                };
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter>
                routeCopyStream {
                    nullptr, FastllmCudaStreamDestroyDeleter {}
                };
            std::unique_ptr<void, FastllmCudaStreamDestroyDeleter>
                outputCopyStream {
                    nullptr, FastllmCudaStreamDestroyDeleter {}
                };

            uint8_t *EnsurePinnedInput(size_t bytes) {
                if (pinnedInput.get() == nullptr ||
                    pinnedInputBytes < bytes) {
                    pinnedInput.reset(FastllmCudaHostMalloc(bytes));
                    pinnedInputBytes = bytes;
                }
                return (uint8_t*)pinnedInput.get();
            }

            uint8_t *EnsurePinnedOutput(size_t bytes) {
                if (pinnedOutput.get() == nullptr ||
                    pinnedOutputBytes < bytes) {
                    pinnedOutput.reset(FastllmCudaHostMalloc(bytes));
                    pinnedOutputBytes = bytes;
                }
                return (uint8_t*)pinnedOutput.get();
            }

            void *EnsureGpuOutputStaging(size_t bytes, int gpuId) {
                if (gpuOutputStagingDevice != gpuId) {
                    gpuOutputStaging.reset(nullptr);
                    gpuOutputStagingBytes = 0;
                    gpuOutputStagingDevice = gpuId;
                }
                if (gpuOutputStaging.get() == nullptr ||
                    gpuOutputStagingBytes < bytes) {
                    int originalDevice = FastllmCudaGetDevice();
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    gpuOutputStaging.reset(FastllmCudaMalloc(bytes));
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(originalDevice);
                    }
                    gpuOutputStagingBytes = bytes;
                }
                return gpuOutputStaging.get();
            }

            void *EnsureStream(
                    std::unique_ptr<void,
                        FastllmCudaStreamDestroyDeleter> &stream,
                    int gpuId) {
                if (stream.get() == nullptr ||
                    stream.get_deleter().device != gpuId) {
                    stream.reset(nullptr);
                    int originalDevice = FastllmCudaGetDevice();
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(gpuId);
                    }
                    stream = std::unique_ptr<
                        void, FastllmCudaStreamDestroyDeleter>(
                            FastllmCudaStreamCreate(true),
                            FastllmCudaStreamDestroyDeleter {gpuId});
                    if (originalDevice != gpuId) {
                        FastllmCudaSetDevice(originalDevice);
                    }
                }
                return stream.get();
            }

            void *EnsureInputCopyStream(int gpuId) {
                return EnsureStream(inputCopyStream, gpuId);
            }

            void *EnsureRouteCopyStream(int gpuId) {
                return EnsureStream(routeCopyStream, gpuId);
            }

            void *EnsureOutputCopyStream(int gpuId) {
                return EnsureStream(outputCopyStream, gpuId);
            }
#endif
        };

        KimiK3NumaWorkspace &GetKimiK3NumaWorkspace() {
            static thread_local KimiK3NumaWorkspace workspace;
            return workspace;
        }

        std::vector<KimiK3NumaFormatGroup> BuildKimiK3NumaFormatGroups(
                const std::vector<int> &activeExperts,
                const std::vector<int> &routeCounts,
                Data **firstWeights, Data **secondWeights) {
            std::vector<KimiK3NumaFormatGroup> groups;
            std::map<int, size_t> typeToGroup;
            for (int expert : activeExperts) {
                int rows = routeCounts[expert];
                DataType inputType = GetNumasLinearActDataType(
                    firstWeights[expert], rows);
                if (secondWeights != nullptr) {
                    AssertInFastLLM(
                        inputType == GetNumasLinearActDataType(
                            secondWeights[expert], rows),
                        "KimiK3 NUMA paired expert weights require the same "
                        "activation type.");
                }
                int typeKey = (int)inputType;
                auto it = typeToGroup.find(typeKey);
                if (it == typeToGroup.end()) {
                    size_t groupIndex = groups.size();
                    typeToGroup[typeKey] = groupIndex;
                    groups.push_back({inputType, {}, 0});
                    it = typeToGroup.find(typeKey);
                }
                KimiK3NumaFormatGroup &group = groups[it->second];
                group.experts.push_back(expert);
                group.lines += rows;
            }
            return groups;
        }

        void ConvertKimiK3NumaGroupInput(
                const KimiK3NumaFormatGroup &group,
                const std::vector<int> &routeCounts,
                const std::vector<int> &expertLineOffsets,
                const uint16_t *source, int columns,
                const std::vector<int> *sourceRowMap,
                std::vector<int> &convertedLineOffsets,
                KimiK3NumaWorkspace &workspace) {
            size_t elementCount = (size_t)group.lines * columns;
            int convertedLine = 0;
            workspace.conversionSourceRows.resize(group.lines);
            for (int expert : group.experts) {
                int rows = routeCounts[expert];
                convertedLineOffsets[expert] = convertedLine;
                for (int row = 0; row < rows; row++) {
                    int sourceRow = expertLineOffsets[expert] + row;
                    if (sourceRowMap != nullptr) {
                        AssertInFastLLM(
                            sourceRow >= 0 &&
                            sourceRow < (int)sourceRowMap->size(),
                            "KimiK3 NUMA gather source row is out of range.");
                        sourceRow = (*sourceRowMap)[sourceRow];
                    }
                    workspace.conversionSourceRows[convertedLine++] =
                        sourceRow;
                }
            }
            AssertInFastLLM(
                convertedLine == group.lines,
                "KimiK3 NUMA activation format group has an invalid row "
                "count.");

            const size_t convertedBytes = GetDataBytes(
                group.inputType, group.lines, columns);
            const bool directQ8K =
                IsDirectBFloat16Q8KType(group.inputType);
            NumaConfig *numaConfig = GetNumaConfig();
            if (directQ8K) {
                workspace.numaConvertedInput.Ensure(
                    numaConfig->numaCnt, convertedBytes);
                workspace.activeConvertedInputs.assign(
                    workspace.numaConvertedInput.Pointers().begin(),
                    workspace.numaConvertedInput.Pointers().end());
                workspace.convertTaskStorage.resize(numaConfig->numaCnt);
                workspace.taskPointers.resize(numaConfig->numaCnt);
                for (int node = 0; node < numaConfig->numaCnt; node++) {
                    auto &storage = workspace.convertTaskStorage[node];
                    auto &pointers = workspace.taskPointers[node];
                    storage.clear();
                    pointers.clear();
                    const int workers = std::max(
                        1, (int)numaConfig->numaToCpuDict[node].size());
                    const int desiredTasks = std::max(
                        1, std::min(group.lines, workers * 2));
                    const int rowsPerTask =
                        (group.lines + desiredTasks - 1) / desiredTasks;
                    const int taskCount =
                        (group.lines + rowsPerTask - 1) / rowsPerTask;
                    storage.reserve(taskCount);
                    pointers.reserve(taskCount);
                    for (int row = 0; row < group.lines;
                         row += rowsPerTask) {
                        storage.emplace_back(
                            workspace.activeConvertedInputs[node],
                            group.inputType, source,
                            workspace.conversionSourceRows.data(), columns,
                            row, std::min(row + rowsPerTask, group.lines));
                    }
                    for (MultiThreadKimiK3NumaGatherConvertOp &task :
                         storage) {
                        pointers.push_back(&task);
                    }
                }
                ScheduleDeepSeekV4NumasMoeTasks(
                    workspace.taskPointers, false);
            } else {
                int firstSourceRow = workspace.conversionSourceRows[0];
                bool sourceIsContiguous = true;
                for (int row = 1; row < group.lines; row++) {
                    sourceIsContiguous = sourceIsContiguous &&
                        workspace.conversionSourceRows[row] ==
                            firstSourceRow + row;
                }
                const uint16_t *conversionSource = nullptr;
                if (sourceIsContiguous) {
                    conversionSource = source +
                        (size_t)firstSourceRow * columns;
                } else {
                    workspace.conversionBfloat16.resize(elementCount);
                    for (int row = 0; row < group.lines; row++) {
                        memcpy(
                            workspace.conversionBfloat16.data() +
                                (size_t)row * columns,
                            source +
                                (size_t)workspace.conversionSourceRows[row] *
                                    columns,
                            (size_t)columns * sizeof(uint16_t));
                    }
                    conversionSource = workspace.conversionBfloat16.data();
                }
                workspace.convertedInput.resize(convertedBytes);
                RunMultiThreadConvertFromBFloat16(
                    workspace.convertedInput.data(), group.inputType,
                    conversionSource, group.lines, columns, GetHostMoePool());
                workspace.activeConvertedInputs.assign(
                    numaConfig->numaCnt, workspace.convertedInput.data());
            }
        }

        void RunKimiK3NumaGemmGroup(
                const KimiK3NumaFormatGroup &group,
                const std::vector<int> &routeCounts,
                const std::vector<int> &expertLineOffsets,
                const std::vector<int> &convertedLineOffsets,
                int inputDimension, int outputDimension,
                Data **firstWeights, float *firstOutput,
                Data **secondWeights, float *secondOutput,
                KimiK3NumaWorkspace &workspace) {
            NumaConfig *numaConfig = GetNumaConfig();
            AssertInFastLLM(
                outputDimension % numaConfig->numaCnt == 0,
                "KimiK3 NUMA output rows must be divisible by the NUMA "
                "node count.");
            int outputPerNode = outputDimension / numaConfig->numaCnt;
            int weightsPerExpert = secondWeights == nullptr ? 1 : 2;

            // Keep two waves of equally sized work per node.  Four-row
            // alignment is required by repacked GGUF R4 kernels and is
            // harmless for the other supported formats.
            int workersPerNode = 1;
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                workersPerNode = std::max(
                    workersPerNode,
                    (int)numaConfig->numaToCpuDict[node].size());
            }
            int weightsPerNode = std::max(
                1, (int)group.experts.size() * weightsPerExpert);
            constexpr int taskWaves = 2;
            int desiredChunks = std::max(
                1, (workersPerNode * taskWaves + weightsPerNode - 1) /
                       weightsPerNode);
            int desiredRows =
                (outputPerNode + desiredChunks - 1) / desiredChunks;
            int rowsPerTask =
                std::max(4, (desiredRows + 3) / 4 * 4);
            int chunksPerWeight =
                (outputPerNode + rowsPerTask - 1) / rowsPerTask;
            size_t tasksPerNode = (size_t)group.experts.size() *
                                  weightsPerExpert * chunksPerWeight;
            std::array<uintptr_t, 8> cacheKey = {
                reinterpret_cast<uintptr_t>(firstWeights),
                reinterpret_cast<uintptr_t>(secondWeights),
                (uintptr_t)numaConfig->numaCnt,
                (uintptr_t)(int)group.inputType,
                (uintptr_t)inputDimension, (uintptr_t)outputDimension,
                (uintptr_t)weightsPerExpert, (uintptr_t)rowsPerTask
            };
            auto cacheIt = workspace.gemmTaskCaches.find(cacheKey);
            if (cacheIt == workspace.gemmTaskCaches.end()) {
                cacheIt = workspace.gemmTaskCaches.emplace(
                    cacheKey, KimiK3NumaGemmTaskCache()).first;
            }
            KimiK3NumaGemmTaskCache *taskCache = &cacheIt->second;
            AssertInFastLLM(
                (int)workspace.activeConvertedInputs.size() ==
                    numaConfig->numaCnt,
                "KimiK3 NUMA GEMM has no node-local activation table.");
            taskCache->invocation.convertedInputs =
                &workspace.activeConvertedInputs;
            taskCache->invocation.routeCounts = &routeCounts;
            taskCache->invocation.expertLineOffsets = &expertLineOffsets;
            taskCache->invocation.convertedLineOffsets =
                &convertedLineOffsets;
            taskCache->invocation.firstOutput = firstOutput;
            taskCache->invocation.secondOutput = secondOutput;
            taskCache->invocation.inputRowBytes = GetDataBytes(
                group.inputType, 1, inputDimension);

            int maximumExpert = *std::max_element(
                group.experts.begin(), group.experts.end());
            if ((int)taskCache->expertPlans.size() <= maximumExpert) {
                taskCache->expertPlans.resize(maximumExpert + 1);
            }
            taskCache->pointers.resize(numaConfig->numaCnt);
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                auto &pointers = taskCache->pointers[node];
                pointers.clear();
                pointers.reserve(tasksPerNode);
            }
            for (int expert : group.experts) {
                Data *firstWeight = firstWeights[expert];
                Data *secondWeight = secondWeights == nullptr ? nullptr :
                    secondWeights[expert];
                AssertInFastLLM(
                    IsKimiK3NumaWeight(firstWeight) &&
                    firstWeight->dims[0] == outputDimension &&
                    firstWeight->dims[1] == inputDimension &&
                    (secondWeight == nullptr ||
                     (IsKimiK3NumaWeight(secondWeight) &&
                      secondWeight->dims[0] == outputDimension &&
                      secondWeight->dims[1] == inputDimension)),
                    "KimiK3 NUMA expert weight is not registered or has an "
                    "incompatible shape.");
                auto &plan = taskCache->expertPlans[expert];
                bool planHit =
                    plan != nullptr && plan->firstWeight == firstWeight &&
                    plan->secondWeight == secondWeight &&
                    plan->firstWeightType == firstWeight->GetDataType() &&
                    (secondWeight == nullptr ||
                     plan->secondWeightType == secondWeight->GetDataType()) &&
                    (int)plan->storage.size() == numaConfig->numaCnt;
                if (planHit) {
                    for (int node = 0; node < numaConfig->numaCnt; node++) {
                        planHit = planHit &&
                            plan->firstWeightData[node] ==
                                firstWeight->numasData[node] &&
                            (secondWeight == nullptr ||
                             plan->secondWeightData[node] ==
                                secondWeight->numasData[node]);
                    }
                }
                if (!planHit) {
                    plan = std::make_unique<KimiK3NumaExpertGemmTaskPlan>();
                    plan->firstWeight = firstWeight;
                    plan->secondWeight = secondWeight;
                    plan->firstWeightType = firstWeight->GetDataType();
                    plan->secondWeightType = secondWeight == nullptr ?
                        DataType::FLOAT32 : secondWeight->GetDataType();
                    plan->firstWeightData = firstWeight->numasData;
                    if (secondWeight != nullptr) {
                        plan->secondWeightData = secondWeight->numasData;
                    }
                    plan->storage.resize(numaConfig->numaCnt);
                    for (int node = 0; node < numaConfig->numaCnt; node++) {
                        auto &storage = plan->storage[node];
                        storage.reserve(
                            (size_t)weightsPerExpert * chunksPerWeight);
                        const int globalOutputOffset =
                            node * outputPerNode;
                        auto appendWeight = [&](Data *weight,
                                                int outputSlot) {
                            for (int row = 0; row < outputPerNode;
                                 row += rowsPerTask) {
                                storage.emplace_back(
                                    &taskCache->invocation,
                                    weight->numasData[node], group.inputType,
                                    weight->GetDataType(), node, expert,
                                    outputSlot, inputDimension,
                                    outputDimension, row,
                                    std::min(row + rowsPerTask,
                                             outputPerNode),
                                    globalOutputOffset);
                            }
                        };
                        appendWeight(firstWeight, 0);
                        if (secondWeight != nullptr) {
                            appendWeight(secondWeight, 1);
                        }
                    }
                }
                for (int node = 0; node < numaConfig->numaCnt; node++) {
                    for (MultiThreadKimiK3NumaCachedGemmOp &task :
                         plan->storage[node]) {
                        taskCache->pointers[node].push_back(&task);
                    }
                }
            }
            for (const auto &pointers : taskCache->pointers) {
                AssertInFastLLM(
                    pointers.size() == tasksPerNode,
                    "KimiK3 NUMA GEMM task plan shape mismatch.");
            }
            ScheduleDeepSeekV4NumasMoeTasks(
                taskCache->pointers, false);
        }

        void RunKimiK3NumaActivation(
                int totalLines, int intermediateDimension,
                float beta, float linearBeta,
                KimiK3NumaWorkspace &workspace) {
            NumaConfig *numaConfig = GetNumaConfig();
            workspace.activationTaskStorage.resize(numaConfig->numaCnt);
            workspace.taskPointers.resize(numaConfig->numaCnt);
            int columnsPerNode =
                (intermediateDimension + numaConfig->numaCnt - 1) /
                numaConfig->numaCnt;
            const int columnsPerTask = 512;
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                auto &storage = workspace.activationTaskStorage[node];
                auto &pointers = workspace.taskPointers[node];
                storage.clear();
                pointers.clear();
                int nodeStart = std::min(
                    node * columnsPerNode, intermediateDimension);
                int nodeEnd = std::min(
                    nodeStart + columnsPerNode, intermediateDimension);
                int chunks =
                    (nodeEnd - nodeStart + columnsPerTask - 1) /
                    columnsPerTask;
                storage.reserve((size_t)totalLines * chunks);
                pointers.reserve((size_t)totalLines * chunks);
                for (int line = 0; line < totalLines; line++) {
                    for (int column = nodeStart; column < nodeEnd;
                         column += columnsPerTask) {
                        size_t start =
                            (size_t)line * intermediateDimension + column;
                        size_t end =
                            (size_t)line * intermediateDimension +
                            std::min(column + columnsPerTask, nodeEnd);
                        storage.emplace_back(
                            workspace.gateOutput.data(),
                            workspace.upOutput.data(),
                            workspace.activated.data(),
                            start, end, beta, linearBeta);
                    }
                }
                for (MultiThreadKimiK3NumaActivationOp &task : storage) {
                    pointers.push_back(&task);
                }
            }
            ScheduleDeepSeekV4NumasMoeTasks(
                workspace.taskPointers, false);
        }

        void RunKimiK3NumaFusedReduce(
                const float *downOutput,
                const std::vector<int> &routedLineOffsets,
                const float *scoreData, int tokens, int topk,
                int outputDimension, uint16_t *outputData,
                KimiK3NumaWorkspace &workspace) {
            NumaConfig *numaConfig = GetNumaConfig();
            AssertInFastLLM(
                outputDimension % numaConfig->numaCnt == 0 &&
                routedLineOffsets.size() == (size_t)tokens * topk,
                "KimiK3 fused reduce has an incompatible NUMA layout.");
            const int columnsPerNode =
                outputDimension / numaConfig->numaCnt;
            constexpr int columnsPerTask = 256;
            workspace.reduceTaskStorage.resize(numaConfig->numaCnt);
            workspace.taskPointers.resize(numaConfig->numaCnt);
            for (int node = 0; node < numaConfig->numaCnt; node++) {
                auto &storage = workspace.reduceTaskStorage[node];
                auto &pointers = workspace.taskPointers[node];
                storage.clear();
                pointers.clear();
                const int nodeStart = node * columnsPerNode;
                const int nodeEnd = nodeStart + columnsPerNode;
                const int chunks =
                    (columnsPerNode + columnsPerTask - 1) /
                    columnsPerTask;
                storage.reserve((size_t)tokens * chunks);
                pointers.reserve((size_t)tokens * chunks);
                for (int token = 0; token < tokens; token++) {
                    for (int start = nodeStart; start < nodeEnd;
                         start += columnsPerTask) {
                        storage.emplace_back(
                            downOutput, routedLineOffsets.data(), scoreData,
                            outputData, token, topk, outputDimension, start,
                            std::min(start + columnsPerTask, nodeEnd));
                    }
                }
                for (MultiThreadKimiK3NumaFusedReduceOp &task : storage) {
                    pointers.push_back(&task);
                }
            }
            ScheduleDeepSeekV4NumasMoeTasks(
                workspace.taskPointers, false);
        }

    }

    extern void DoCudaKimiK3RoutedExpertsFromCPU(
        Data &input, Data &output,
        const int32_t *indexData, const float *scoreData, int topk,
        Data **w1s, Data **w2s, Data **w3s, int expertCount,
        float beta, float linearBeta, bool setZero,
        const std::unordered_set<int> &experts);

    static bool CanUseCudaKimiK3Prefill(
            DataType inputType, const std::vector<int> &activeExperts,
            Data **w1s, Data **w2s, Data **w3s) {
#ifndef USE_CUDA
        return false;
#else
        for (int expert : activeExperts) {
            Data *weights[] = {w1s[expert], w2s[expert], w3s[expert]};
            for (Data *weight : weights) {
                if (weight == nullptr ||
                    !IsCudaLinearDataTypeSupported(
                        inputType, weight->dataType, DataType::FLOAT32)) {
                    static std::once_flag warningOnce;
                    std::call_once(warningOnce, [inputType, weight]() {
                        const std::string weightType = weight == nullptr ?
                            "null" : GetDataTypeName(weight->dataType);
                        printf("[Fastllm] KimiK3 NUMA GPU prefill disabled: "
                               "CUDA Linear does not support %s activations "
                               "with %s expert weights.\n",
                               GetDataTypeName(inputType).c_str(),
                               weightType.c_str());
                    });
                    return false;
                }
            }
        }
        return true;
#endif
    }

    bool NumasKimiK3RoutedExpertsOp::CanRun(
            const std::string &, const DataDict &datas,
            const FloatDict &, const IntDict &intParams) {
        auto inputIt = datas.find("input");
        auto weightsIt = datas.find("w1s");
        auto countIt = intParams.find("experts___batch");
        if (inputIt == datas.end() || weightsIt == datas.end() ||
            countIt == intParams.end() || countIt->second <= 0 ||
            inputIt->second == nullptr ||
            inputIt->second->dataType != DataType::BFLOAT16) {
            return false;
        }
        Data **weights = (Data**)weightsIt->second;
        return IsKimiK3NumaWeight(weights[0]);
    }

    void NumasKimiK3RoutedExpertsOp::Reshape(
            const std::string &, const DataDict &datas,
            const FloatDict &, const IntDict &) {
        Data &input = *datas.find("input")->second;
        Data &output = *datas.find("output")->second;
        output.dataType = DataType::BFLOAT16;
        output.Resize(input.dims);
    }

    void NumasKimiK3RoutedExpertsOp::Run(
            const std::string &, const DataDict &datas,
            const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *datas.find("input")->second;
        Data &index = *datas.find("index")->second;
        Data &score = *datas.find("score")->second;
        Data &output = *datas.find("output")->second;
        Data **w1s = (Data**)datas.find("w1s")->second;
        Data **w2s = (Data**)datas.find("w2s")->second;
        Data **w3s = (Data**)datas.find("w3s")->second;
        int expertCount = intParams.find("experts___batch")->second;
        float beta = floatParams.find("beta") == floatParams.end() ?
                     1.0f : floatParams.find("beta")->second;
        float linearBeta =
            floatParams.find("linearBeta") == floatParams.end() ?
            0.0f : floatParams.find("linearBeta")->second;

        AssertInFastLLM(
            input.dataType == DataType::BFLOAT16 &&
            input.dims.size() == 2 && index.dims.size() == 2 &&
            score.dims == index.dims &&
            index.dataType == DataType::INT32 &&
            score.dataType == DataType::FLOAT32 &&
            index.dims[0] == input.dims[0] && expertCount > 0 &&
            beta > 0.0f,
            "KimiK3 NUMA routed-expert input/index/score mismatch.");
        int tokens = input.dims[0];
        int inputDimension = input.dims[1];
        int topk = index.dims[1];
        AssertInFastLLM(
            IsKimiK3NumaWeight(w1s[0]) &&
            IsKimiK3NumaWeight(w2s[0]) &&
            IsKimiK3NumaWeight(w3s[0]),
            "KimiK3 NUMA routed experts require warmup-registered Linear "
            "weights.");
        int intermediateDimension = w1s[0]->dims[0];
        int outputDimension = w2s[0]->dims[0];
        AssertInFastLLM(
            w1s[0]->dims[1] == inputDimension &&
            w3s[0]->dims == w1s[0]->dims &&
            w2s[0]->dims[1] == intermediateDimension &&
            outputDimension == inputDimension,
            "KimiK3 NUMA routed-expert weight shape mismatch.");

        KimiK3NumaWorkspace &workspace = GetKimiK3NumaWorkspace();
        const int32_t *indexData = nullptr;
        const float *scoreData = nullptr;
        const uint16_t *inputData = nullptr;
        bool returnOutputToCuda = false;
        int cudaDeviceId = -1;
#ifdef USE_CUDA
        void *inputCopyStream = nullptr;
        bool inputCopyPending = false;
        const bool inputOnCuda =
            input.dataDevice == DataDevice::CUDA && input.cudaData != nullptr;
        const bool indexOnCuda =
            index.dataDevice == DataDevice::CUDA && index.cudaData != nullptr;
        const bool scoreOnCuda =
            score.dataDevice == DataDevice::CUDA && score.cudaData != nullptr;
        if (inputOnCuda || indexOnCuda || scoreOnCuda) {
            auto cudaId = [](const Data &data) {
                return data.dataDeviceIds.empty() ? FastllmCudaGetDevice() :
                       data.dataDeviceIds[0];
            };
            cudaDeviceId = inputOnCuda ? cudaId(input) :
                           (indexOnCuda ? cudaId(index) : cudaId(score));
            AssertInFastLLM(
                (!inputOnCuda || cudaId(input) == cudaDeviceId) &&
                (!indexOnCuda || cudaId(index) == cudaDeviceId) &&
                (!scoreOnCuda || cudaId(score) == cudaDeviceId) &&
                !input.multiDeviceData && !index.multiDeviceData &&
                !score.multiDeviceData,
                "KimiK3 NUMA CUDA staging requires single-device inputs.");
            FastllmCudaSetDevice(cudaDeviceId);

            const size_t inputBytes = input.GetBytes();
            const size_t indexBytes = index.GetBytes();
            const size_t scoreBytes = score.GetBytes();
            uint8_t *staging = workspace.EnsurePinnedInput(
                inputBytes + indexBytes + scoreBytes);
            uint8_t *inputHost = staging;
            uint8_t *indexHost = inputHost + inputBytes;
            uint8_t *scoreHost = indexHost + indexBytes;
            inputCopyStream = workspace.EnsureInputCopyStream(cudaDeviceId);
            void *routeCopyStream =
                workspace.EnsureRouteCopyStream(cudaDeviceId);
            void *sourceReadyEvent = FastllmCudaEventCreate();
            FastllmCudaEventRecordCurrentThread(sourceReadyEvent);
            FastllmCudaStreamWaitEvent(
                inputCopyStream, sourceReadyEvent);
            FastllmCudaStreamWaitEvent(
                routeCopyStream, sourceReadyEvent);
            auto stage = [](const Data &data, bool onCuda,
                            uint8_t *destination, size_t bytes,
                            void *stream) {
                if (onCuda) {
                    AssertInFastLLM(
                        FastllmCudaCopyFromDeviceToPinnedHostAsync(
                            destination, data.cudaData, bytes, stream),
                        "KimiK3 NUMA failed to enqueue a CUDA D2H copy.");
                } else {
                    AssertInFastLLM(
                        data.cpuData != nullptr,
                        "KimiK3 NUMA input has no readable host data.");
                    memcpy(destination, data.cpuData, bytes);
                }
            };
            stage(input, inputOnCuda, inputHost, inputBytes,
                  inputCopyStream);
            stage(index, indexOnCuda, indexHost, indexBytes,
                  routeCopyStream);
            stage(score, scoreOnCuda, scoreHost, scoreBytes,
                  routeCopyStream);
            FastllmCudaEventDestroy(sourceReadyEvent);
            if (indexOnCuda || scoreOnCuda) {
                FastllmCudaStreamSynchronize(routeCopyStream);
            }
            inputCopyPending = inputOnCuda;
            inputData = (const uint16_t*)inputHost;
            indexData = (const int32_t*)indexHost;
            scoreData = (const float*)scoreHost;
            returnOutputToCuda = inputOnCuda;
        }
#endif
        if (inputData == nullptr) {
            inputData = (const uint16_t*)input.cpuData;
        }
        if (indexData == nullptr) {
            indexData = (const int32_t*)index.cpuData;
        }
        if (scoreData == nullptr) {
            scoreData = (const float*)score.cpuData;
        }
        AssertInFastLLM(
            inputData != nullptr && indexData != nullptr &&
            scoreData != nullptr,
            "KimiK3 NUMA routed experts require readable activations and "
            "routing tensors.");
        workspace.routes.resize(expertCount);
        for (auto &expertRoutes : workspace.routes) {
            expertRoutes.clear();
        }
        for (int token = 0; token < tokens; token++) {
            for (int slot = 0; slot < topk; slot++) {
                int expert = indexData[(size_t)token * topk + slot];
                AssertInFastLLM(
                    expert >= 0 && expert < expertCount,
                    "KimiK3 NUMA routed-expert index is out of range.");
                workspace.routes[expert].emplace_back(token, slot);
            }
        }
        std::vector<int> routedExperts;
        workspace.routeCounts.assign(expertCount, 0);
        for (int expert = 0; expert < expertCount; expert++) {
            int routeCount = (int)workspace.routes[expert].size();
            workspace.routeCounts[expert] = routeCount;
            if (routeCount == 0) {
                continue;
            }
            routedExperts.push_back(expert);
        }
        AssertInFastLLM(
            std::accumulate(
                workspace.routeCounts.begin(),
                workspace.routeCounts.end(), 0) == tokens * topk,
            "KimiK3 NUMA routed-expert route table is incomplete.");

        for (int expert : routedExperts) {
            Data &w1 = *w1s[expert];
            Data &w2 = *w2s[expert];
            Data &w3 = *w3s[expert];
            AssertInFastLLM(
                IsKimiK3NumaWeight(&w1) &&
                IsKimiK3NumaWeight(&w2) &&
                IsKimiK3NumaWeight(&w3) &&
                w1.dims == w1s[0]->dims &&
                w2.dims == w2s[0]->dims &&
                w3.dims == w3s[0]->dims,
                "KimiK3 NUMA routed experts require registered weights with "
                "uniform shapes.");
        }

        workspace.activeExperts = routedExperts;
#ifdef USE_CUDA
        std::unordered_set<int> gpuExperts;
        std::thread gpuThread;
        bool hybridGpuPrefill = false;
        bool gpuPrefill = inputOnCuda &&
            MoeEnvConfig::GetInstance().GetGpuPrefill() &&
            CanUseCudaKimiK3Prefill(
                input.dataType, routedExperts, w1s, w2s, w3s);
        if (gpuPrefill) {
            const int expertLimit =
                MoeEnvConfig::GetInstance().GetExpertLimit();
            workspace.activeExperts.clear();
            for (int expert : routedExperts) {
                if (workspace.routeCounts[expert] < expertLimit) {
                    workspace.activeExperts.push_back(expert);
                } else {
                    gpuExperts.insert(expert);
                }
            }
        }
        if (!gpuExperts.empty() && workspace.activeExperts.empty()) {
            DoCudaKimiK3RoutedExpertsFromCPU(
                input, output, indexData, scoreData, topk,
                w1s, w2s, w3s, expertCount, beta, linearBeta, true,
                gpuExperts);
            if (inputCopyPending) {
                FastllmCudaStreamSynchronize(inputCopyStream);
            }
            output.dataDevice = DataDevice::CUDA;
            output.dataDeviceIds = {cudaDeviceId};
            return;
        }
        if (!gpuExperts.empty()) {
            hybridGpuPrefill = true;
            gpuThread = std::thread([
                    &, cudaDeviceId, gpuExperts]() {
                FastllmCudaSetDevice(cudaDeviceId);
                DoCudaKimiK3RoutedExpertsFromCPU(
                    input, output, indexData, scoreData, topk,
                    w1s, w2s, w3s, expertCount, beta, linearBeta, true,
                    gpuExperts);
            });
        }
        if (inputCopyPending) {
            FastllmCudaStreamSynchronize(inputCopyStream);
        }
#endif

        workspace.expertLineOffsets.assign(expertCount, -1);
        int totalLines = 0;
        for (int expert : workspace.activeExperts) {
            workspace.expertLineOffsets[expert] = totalLines;
            totalLines += workspace.routeCounts[expert];
        }
        workspace.routedLineOffsets.assign((size_t)tokens * topk, -1);
        workspace.expertLineTokens.assign(totalLines, -1);
        for (int expert : workspace.activeExperts) {
            const int lineOffset = workspace.expertLineOffsets[expert];
            const int routeCount = workspace.routeCounts[expert];
            for (int row = 0; row < routeCount; row++) {
                const int token = workspace.routes[expert][row].first;
                const int slot = workspace.routes[expert][row].second;
                workspace.routedLineOffsets[(size_t)token * topk + slot] =
                    lineOffset + row;
                workspace.expertLineTokens[lineOffset + row] = token;
            }
        }
        AssertInFastLLM(
            std::find(workspace.expertLineTokens.begin(),
                      workspace.expertLineTokens.end(), -1) ==
                workspace.expertLineTokens.end(),
            "KimiK3 NUMA routed-expert line map is incomplete.");
        const size_t intermediateCount =
            (size_t)totalLines * intermediateDimension;
        const size_t downCount = (size_t)totalLines * outputDimension;
        // Group before allocating the gate staging table: direct Q8_K groups
        // gather from token-major BF16 while quantizing into each NUMA node,
        // so they do not need the intermediate expert-major BF16 copy.
        std::vector<KimiK3NumaFormatGroup> gateGroups =
            BuildKimiK3NumaFormatGroups(
                workspace.activeExperts, workspace.routeCounts, w1s, w3s);
        std::vector<KimiK3NumaFormatGroup> downGroups =
            BuildKimiK3NumaFormatGroups(
                workspace.activeExperts, workspace.routeCounts, w2s,
                nullptr);
        bool gateNeedsBfloat16Gather = false;
        for (const KimiK3NumaFormatGroup &group : gateGroups) {
            gateNeedsBfloat16Gather = gateNeedsBfloat16Gather ||
                !IsDirectBFloat16Q8KType(group.inputType);
        }
        if (gateNeedsBfloat16Gather) {
            workspace.gatheredInput.resize(
                (size_t)totalLines * inputDimension);
        }
        workspace.gateOutput.resize(intermediateCount);
        workspace.upOutput.resize(intermediateCount);
        workspace.activated.resize(intermediateCount);
        workspace.downOutput.resize(downCount);
        workspace.convertedLineOffsets.assign(expertCount, -1);

        // Validate every active expert even when the fused gather/convert path
        // bypasses the shared expert-major table.
        for (int expert : workspace.activeExperts) {
            Data &w1 = *w1s[expert];
            Data &w2 = *w2s[expert];
            Data &w3 = *w3s[expert];
            AssertInFastLLM(
                IsKimiK3NumaWeight(&w1) &&
                IsKimiK3NumaWeight(&w2) &&
                IsKimiK3NumaWeight(&w3) &&
                w1.dims == w1s[0]->dims &&
                w2.dims == w2s[0]->dims &&
                w3.dims == w3s[0]->dims,
                "KimiK3 NUMA routed experts require registered weights with "
                "uniform shapes.");
        }

        // Generic formats retain a shared expert-major staging table.  The
        // direct Q8_K path gathers inside node-bound conversion tasks below.
        if (gateNeedsBfloat16Gather) {
            for (int expert : workspace.activeExperts) {
                int routeCount = workspace.routeCounts[expert];
                int lineOffset = workspace.expertLineOffsets[expert];
                for (int row = 0; row < routeCount; row++) {
                    int token = workspace.routes[expert][row].first;
                    const uint16_t *source = inputData +
                        (size_t)token * inputDimension;
                    uint16_t *destination =
                        workspace.gatheredInput.data() +
                        (size_t)(lineOffset + row) * inputDimension;
                    memcpy(destination, source,
                           (size_t)inputDimension * sizeof(uint16_t));
                }
            }
        }

        // MergeMOE-style format grouping: a model may use GGUF Q2/Q4,
        // NVFP4, FP8, INT8/INT4, or floating-point experts.  Each activation
        // representation is converted once for all matching active experts.
        for (const KimiK3NumaFormatGroup &group : gateGroups) {
            std::fill(workspace.convertedLineOffsets.begin(),
                      workspace.convertedLineOffsets.end(), -1);
            const bool useDirectTokenSource =
                IsDirectBFloat16Q8KType(group.inputType);
            ConvertKimiK3NumaGroupInput(
                group, workspace.routeCounts,
                workspace.expertLineOffsets,
                useDirectTokenSource ? inputData :
                    workspace.gatheredInput.data(),
                inputDimension,
                useDirectTokenSource ? &workspace.expertLineTokens :
                    nullptr,
                workspace.convertedLineOffsets, workspace);
            RunKimiK3NumaGemmGroup(
                group, workspace.routeCounts, workspace.expertLineOffsets,
                workspace.convertedLineOffsets, inputDimension,
                intermediateDimension, w1s,
                workspace.gateOutput.data(), w3s,
                workspace.upOutput.data(), workspace);
        }

        RunKimiK3NumaActivation(
            totalLines, intermediateDimension, beta, linearBeta, workspace);

        for (const KimiK3NumaFormatGroup &group : downGroups) {
            std::fill(workspace.convertedLineOffsets.begin(),
                      workspace.convertedLineOffsets.end(), -1);
            ConvertKimiK3NumaGroupInput(
                group, workspace.routeCounts,
                workspace.expertLineOffsets,
                workspace.activated.data(), intermediateDimension,
                nullptr, workspace.convertedLineOffsets, workspace);
            RunKimiK3NumaGemmGroup(
                group, workspace.routeCounts, workspace.expertLineOffsets,
                workspace.convertedLineOffsets, intermediateDimension,
                outputDimension, w2s, workspace.downOutput.data(),
                nullptr, nullptr, workspace);
        }

        uint16_t *outputData = nullptr;
#ifdef USE_CUDA
        if (returnOutputToCuda) {
            outputData = (uint16_t*)workspace.EnsurePinnedOutput(
                output.GetBytes());
        } else
#endif
        {
            output.Allocate(false);
            outputData = (uint16_t*)output.cpuData;
        }

        RunKimiK3NumaFusedReduce(
            workspace.downOutput.data(), workspace.routedLineOffsets,
            scoreData, tokens, topk, outputDimension, outputData,
            workspace);
#ifdef USE_CUDA
        if (returnOutputToCuda) {
            if (hybridGpuPrefill) {
                FastllmCudaSetDevice(cudaDeviceId);
                void *cpuOutputStaging =
                    workspace.EnsureGpuOutputStaging(
                        output.GetBytes(), cudaDeviceId);
                void *outputCopyStream =
                    workspace.EnsureOutputCopyStream(cudaDeviceId);
                FastllmCudaCopyFromPinnedHostToDeviceAsync(
                    cpuOutputStaging, outputData, output.GetBytes(),
                    outputCopyStream);
                gpuThread.join();
                FastllmCudaStreamSynchronize(outputCopyStream);
                Data gpuOutputAlias(
                    output.dataType, output.dims, DataDevice::CUDA,
                    output.cudaData);
                Data cpuOutputAlias(
                    output.dataType, output.dims, DataDevice::CUDA,
                    cpuOutputStaging);
                FastllmCudaAddTo(gpuOutputAlias, cpuOutputAlias, 1.0f);
                output.dataDevice = DataDevice::CUDA;
                output.dataDeviceIds = {cudaDeviceId};
            } else {
                output.ToDevice(
                    DataDevice::CUDA, std::vector<int>{cudaDeviceId}, false);
                output.Allocate(false);
                AssertInFastLLM(
                    output.cudaData != nullptr &&
                    FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                        output.cudaData, outputData, output.GetBytes()),
                    "KimiK3 NUMA failed to enqueue a CUDA H2D copy.");
            }
        }
#endif
    }

    extern void DoCudaMergeMOEFromCPU (Data &input, Data &output, Data &index, Data &score, Data &w1, Data &w2, Data &w3, 
        Data **weights, Data **biass, float sharedScale, bool setZero, const std::unordered_set<int> &experts,
        bool isCrossSwiglu, MoeGateType gateType = MoeGateSwiglu,
        bool deepSeekV4Mode = false, float swigluLimit = 0.0f,
        int activationQuantBlock = 128, bool quantizeSharedExpert = false,
        bool cacheAdmission = true);
    extern void ReduceSumFromCPU(Data &output);
    void DoNumasMergeMOEOnCPU(
        Data &input, Data &output,
        Data &index, Data &score,
        Data **weights, Data **biass,
        float sharedScale,
        int weightsBatch, int topk,
        const std::unordered_set<int> &cpuExperts,
        FastllmMoeDataManagerNumas &fastllmMoeDataManagerNumas,
        uint8_t *cpuOutputBuffer,
        float swigluLimit = 0.0f,
        bool deepSeekV4Mode = false, int activationQuantBlock = 128, bool quantizeSharedExpert = false,
        float *perRouteOutput = nullptr, bool fp8EagerMode = false,
        const std::function<void()> *submitGpu = nullptr, bool bf16ExpertMode = false
    );

    struct MoeBenchmarkShapeKey {
        int inputDim = 0;
        int interDim = 0;
        int outputDim = 0;
        int topk = 0;
        int inputType = 0;
        int outputType = 0;
        int gpuId = 0;
        int gateType = 0, downType = 0, gateGgml = 0, downGgml = 0;

        bool operator==(const MoeBenchmarkShapeKey &other) const {
            return inputDim == other.inputDim &&
                   interDim == other.interDim &&
                   outputDim == other.outputDim &&
                   topk == other.topk &&
                   inputType == other.inputType &&
                   outputType == other.outputType &&
                   gpuId == other.gpuId && gateType == other.gateType &&
                   downType == other.downType && gateGgml == other.gateGgml &&
                   downGgml == other.downGgml;
        }
    };

    struct MoeBenchmarkShapeKeyHasher {
        size_t operator()(const MoeBenchmarkShapeKey &key) const {
            size_t h = std::hash<int>()(key.inputDim);
            h = h * 131 + std::hash<int>()(key.interDim);
            h = h * 131 + std::hash<int>()(key.outputDim);
            h = h * 131 + std::hash<int>()(key.topk);
            h = h * 131 + std::hash<int>()(key.inputType);
            h = h * 131 + std::hash<int>()(key.outputType);
            h = h * 131 + std::hash<int>()(key.gpuId);
            h = h * 131 + std::hash<int>()(key.gateType);
            h = h * 131 + std::hash<int>()(key.downType);
            h = h * 131 + std::hash<int>()(key.gateGgml);
            h = h * 131 + std::hash<int>()(key.downGgml);
            return h;
        }
    };

    class MoeExpertSpeedEstimator {
    public:
        static MoeExpertSpeedEstimator& GetInstance() {
            static MoeExpertSpeedEstimator instance;
            return instance;
        }

        int GetDynamicExpertLimit(
            Data &input, Data &output, Data &w1, Data &w2, Data &w3,
            Data **weights, Data **biass, int weightsBatch, int topk, float sharedScale,
            const std::vector<std::vector<std::pair<int, float> > > &expertTasks,
            int defaultExpertLimit, int gpuCount
        ) {
#ifdef USE_CUDA
            if (input.cudaData == nullptr || input.cpuData == nullptr) {
                return defaultExpertLimit;
            }
            gpuCount = std::max(1, gpuCount);

            int m = weightsBatch / 2 - 1;
            int maxTaskSize = 0;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (e * 2 >= weightsBatch || weights[e * 2] == nullptr) {
                    continue;
                }
                maxTaskSize = std::max(maxTaskSize, (int)expertTasks[e].size());
            }
            if (maxTaskSize <= 0) {
                return defaultExpertLimit;
            }

            int adaptiveN = std::min(maxTaskSize, hardMaxBenchmarkN);
            adaptiveN = std::min(adaptiveN, input.dims[0]);
            if (adaptiveN <= 0) {
                return defaultExpertLimit;
            }

            MoeBenchmarkShapeKey key;
            key.inputDim = input.dims[1];
            key.interDim = weights[2]->dims[0] / 2;
            key.outputDim = output.dims[1];
            key.topk = topk;
            key.inputType = (int)input.dataType;
            key.outputType = (int)output.dataType;
            key.gpuId = FastllmCudaGetDevice();
            key.gateType = weights[2]->dataType; key.downType = weights[3]->dataType;
            key.gateGgml = weights[2]->ggmlType; key.downGgml = weights[3]->ggmlType;

            std::lock_guard<std::mutex> lock(profileLocker);
            auto &profile = profiles[key];
            if (!profile.initialized || profile.maxN < adaptiveN) {
                // Cover the available bounded range in one pass. Otherwise a
                // slightly busier expert rebuilds every curve on a later request,
                // even after a representative prefill has warmed this shape.
                const int benchmarkN = std::min(input.dims[0], hardMaxBenchmarkN);
                if (!BuildProfile(profile, input, output, w1, w2, w3, weights, biass,
                                  weightsBatch, sharedScale, benchmarkN, m)) {
                    return defaultExpertLimit;
                }
            }
            std::vector<detail::MoeExpertCost> expertCosts;
            expertCosts.reserve(expertTasks.size());
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (e * 2 >= weightsBatch || weights[e * 2] == nullptr ||
                    expertTasks[e].empty()) {
                    continue;
                }
                const int routes = (int)expertTasks[e].size();
                expertCosts.push_back({routes,
                    InterpolateFromMap(profile.cpuTimeUs, routes),
                    InterpolateFromMap(profile.gpuTimeUs, routes)});
            }
            // Explicit FT_EXPERT_LIMIT bypasses this measured search.
            return detail::SelectMoeExpertLimit(expertCosts, defaultExpertLimit, gpuCount);
#else
            (void)input;
            (void)output;
            (void)w1;
            (void)w2;
            (void)w3;
            (void)weights;
            (void)biass;
            (void)weightsBatch;
            (void)topk;
            (void)sharedScale;
            (void)expertTasks;
            (void)gpuCount;
            return defaultExpertLimit;
#endif
        }

    private:
        struct BenchmarkProfile {
            int maxN = 0;
            bool initialized = false;
            std::map<int, double> cpuTimeUs;
            std::map<int, double> gpuTimeUs;
        };

        std::unordered_map<MoeBenchmarkShapeKey, BenchmarkProfile, MoeBenchmarkShapeKeyHasher> profiles;
        std::mutex profileLocker;
        const int warmupRounds = 2;
        const int measureRounds = 8;
        const int hardMaxBenchmarkN = 512;

        static int GetStepForN(int n, bool isCpu) {
            int baseStep;
            if (n <= 16) {
                baseStep = 1;
            } else if (n <= 64) {
                baseStep = 4;
            } else if (n <= 256) {
                baseStep = 16;
            } else if (n <= 1024) {
                baseStep = 64;
            } else {
                baseStep = 128;
            }
            return isCpu ? std::max(baseStep * 2, 2) : baseStep;
        }

        static std::vector<int> GenerateSamplePoints(int maxN, bool isCpu) {
            std::vector<int> points;
            int n = 1;
            while (n <= maxN) {
                points.push_back(n);
                int step = GetStepForN(n, isCpu);
                n += step;
            }
            if (points.empty() || points.back() != maxN) {
                points.push_back(maxN);
            }
            return points;
        }

        static double InterpolateFromMap(const std::map<int, double> &curve, int size) {
            if (size <= 0 || curve.empty()) {
                return 0.0;
            }
            auto it = curve.find(size);
            if (it != curve.end()) {
                return it->second;
            }
            auto upper = curve.upper_bound(size);
            if (upper == curve.begin()) {
                return upper->second;
            }
            if (upper == curve.end()) {
                auto last = std::prev(upper);
                if (last == curve.begin()) {
                    return last->second;
                }
                auto prev2 = std::prev(last);
                double slope = (last->second - prev2->second) / (last->first - prev2->first);
                double ret = last->second + slope * (size - last->first);
                return std::max(ret, 0.0);
            }
            auto lower = std::prev(upper);
            double t = (double)(size - lower->first) / (upper->first - lower->first);
            return lower->second + t * (upper->second - lower->second);
        }

        static int PickBenchmarkExpert(Data **weights, int weightsBatch, int m) {
            for (int e = 1; e <= m; e++) {
                if (e * 2 < weightsBatch && weights[e * 2] != nullptr) {
                    return e;
                }
            }
            return -1;
        }

        bool BuildProfile(
            BenchmarkProfile &profile,
            Data &input, Data &output, Data &w1, Data &w2, Data &w3,
            Data **weights, Data **biass, int weightsBatch, float sharedScale,
            int adaptiveN, int m
        ) {
            if (input.dims.size() < 2 || output.dims.size() < 2 || input.cpuData == nullptr) {
                return false;
            }
            if (adaptiveN <= 0 || adaptiveN > input.dims[0]) {
                return false;
            }

            int benchExpert = PickBenchmarkExpert(weights, weightsBatch, m);
            if (benchExpert < 1) {
                return false;
            }

            int inputDim = input.dims[1];
            int outputDim = output.dims[1];
            std::unordered_set<int> cpuExperts = {benchExpert};
            std::unordered_set<int> gpuExperts = {benchExpert};
            FastllmMoeDataManagerNumas cpuBenchDataManager;

            Data benchIndex(DataType::INT32, {adaptiveN, 1});
            benchIndex.Allocate();
            Data benchScore(DataType::FLOAT32, {adaptiveN, 1});
            benchScore.Allocate();
            int32_t *benchIndexData = (int32_t*)benchIndex.cpuData;
            float *benchScoreData = (float*)benchScore.cpuData;
            for (int i = 0; i < adaptiveN; i++) {
                benchIndexData[i] = benchExpert - 1;
                benchScoreData[i] = 1.0f;
            }

            profile.maxN = adaptiveN;
            profile.cpuTimeUs.clear();
            profile.gpuTimeUs.clear();
            profile.cpuTimeUs[0] = 0.0;
            profile.gpuTimeUs[0] = 0.0;

            std::vector<int> cpuSamples = GenerateSamplePoints(adaptiveN, true);
            std::vector<int> gpuSamples = GenerateSamplePoints(adaptiveN, false);
            std::set<int> allSamples(cpuSamples.begin(), cpuSamples.end());
            allSamples.insert(gpuSamples.begin(), gpuSamples.end());
            std::set<int> cpuSampleSet(cpuSamples.begin(), cpuSamples.end());
            std::set<int> gpuSampleSet(gpuSamples.begin(), gpuSamples.end());

            for (auto it = allSamples.rbegin(); it != allSamples.rend(); ++it) {
                int k = *it;
                Data benchInput(input.dataType, {k, inputDim}, DataDevice::CPU, input.cpuData);
                benchInput.cudaData = input.cudaData;
                benchInput.cudaDataBorrowed = true;
                benchInput.dataDeviceIds = input.dataDeviceIds;
                Data benchIndexK(DataType::INT32, {k, 1}, DataDevice::CPU, benchIndex.cpuData);
                Data benchScoreK(DataType::FLOAT32, {k, 1}, DataDevice::CPU, benchScore.cpuData);

                if (cpuSampleSet.count(k)) {
                    Data cpuOutput(output.dataType, {k, outputDim});
                    cpuOutput.Allocate();
                    for (int i = 0; i < warmupRounds; i++) {
                        DoNumasMergeMOEOnCPU(
                            benchInput, cpuOutput, benchIndexK, benchScoreK, weights, biass,
                            sharedScale, weightsBatch, 1, cpuExperts, cpuBenchDataManager, nullptr
                        );
                    }
                    double cpuElapsed = 0.0;
                    for (int i = 0; i < measureRounds; i++) {
                        auto st = std::chrono::steady_clock::now();
                        DoNumasMergeMOEOnCPU(
                            benchInput, cpuOutput, benchIndexK, benchScoreK, weights, biass,
                            sharedScale, weightsBatch, 1, cpuExperts, cpuBenchDataManager, nullptr
                        );
                        auto ed = std::chrono::steady_clock::now();
                        cpuElapsed += std::chrono::duration<double, std::micro>(ed - st).count();
                    }
                    profile.cpuTimeUs[k] = cpuElapsed / measureRounds;
                }

                if (gpuSampleSet.count(k)) {
#ifdef USE_CUDA
                    Data gpuOutput(output.dataType, {k, outputDim});
                    gpuOutput.Allocate();
                    if (gpuOutput.cudaData == nullptr) {
                        gpuOutput.ToDevice(DataDevice::CUDA);
                        gpuOutput.ToDevice(DataDevice::CPU);
                    }
                    for (int i = 0; i < warmupRounds; i++) {
                        DoCudaMergeMOEFromCPU(
                            benchInput, gpuOutput, benchIndexK, benchScoreK, w1, w2, w3, weights, biass,
                            sharedScale, true, gpuExperts, true
                        );
#ifdef USE_CUDA
                        FastllmCudaStreamSynchronize(nullptr);
#endif
                    }
                    double gpuElapsed = 0.0;
                    for (int i = 0; i < measureRounds; i++) {
                        auto st = std::chrono::steady_clock::now();
                        DoCudaMergeMOEFromCPU(
                            benchInput, gpuOutput, benchIndexK, benchScoreK, w1, w2, w3, weights, biass,
                            sharedScale, true, gpuExperts, true
                        );
#ifdef USE_CUDA
                        FastllmCudaStreamSynchronize(nullptr);
#endif
                        auto ed = std::chrono::steady_clock::now();
                        gpuElapsed += std::chrono::duration<double, std::micro>(ed - st).count();
                    }
                    profile.gpuTimeUs[k] = gpuElapsed / measureRounds;
#else
                    profile.gpuTimeUs[k] = profile.cpuTimeUs.count(k) ? profile.cpuTimeUs[k] : 0.0;
#endif
                }
            }

            profile.initialized = true;
            return true;
        }
    };

    // Dynamic W8A8 used by the HF finegrained-FP8 experts. These scales are
    // ordinary FP32 amax/448, distinct from the DeepSeek power-of-two scales.
    static void QuantizeEagerFP8(const float *values, uint8_t *output, int rows, int columns) {
        if (GetCPUInstructInfo()->hasAVX512BF16 &&
            QuantizeEagerFP8_AVX512BF16(values, output, rows, columns)) return;
        static const FP8E4M3ToFP32Manager fp8;
        size_t rowBytes = GetDataBytes(DataType::FP8_E4M3_BLOCK_128, 1, columns);
        for (int row = 0; row < rows; row++) {
            for (int start = 0; start < columns; start += 128) {
                int count = std::min(128, columns - start);
                const float *source = values + (size_t)row * columns + start;
                uint8_t *target = output + (size_t)row * rowBytes + (start / 128) * 132;
                float maximum = 0;
                for (int i = 0; i < count; i++) maximum = std::max(maximum, std::fabs(source[i]));
                float scale = maximum * (1.0f / 448.0f);
                float divisor = std::max(scale, 1e-12f);
                for (int i = 0; i < count; i++) {
                    float normalized = source[i] / divisor;
                    // The HF Triton E4M3 cast lowers to FP32 -> FP16 (RTZ)
                    // followed by FP16 -> FP8 (RNE). Discarding 13 FP32
                    // mantissa bits reproduces the first step; FP16 subnormals
                    // are all below the smallest nonzero FP8 rounding interval.
                    uint32_t bits;
                    memcpy(&bits, &normalized, sizeof(bits));
                    bits &= 0xffffe000u;
                    memcpy(&normalized, &bits, sizeof(bits));
                    target[i] = fp8.quantization(normalized);
                }
                memcpy(target + count, &scale, sizeof(scale));
            }
        }
    }

    struct EagerFP8PrepareOp : MultiThreadBaseOp {
        const float *source;
        float *swiglu;
        uint8_t *target;
        int columns, start, end;
        void Run() override {
            const size_t rowBytes = GetDataBytes(DataType::FP8_E4M3_BLOCK_128, 1, columns);
            const auto *silu = swiglu ? &GetBFloat16SiluLookup() : nullptr;
            for (int row = start; row < end; ++row) {
                const float *values = source + (size_t)row * columns;
                if (swiglu) {
                    const float *gateUp = source + (size_t)row * columns * 2;
                    float *out = swiglu + (size_t)row * columns;
                    for (int i = 0; i < columns; ++i) {
                        uint16_t gate = Float32ToBFloat16RNEBits(gateUp[i * 2]);
                        float up = RoundFloat32ToBFloat16RNE(gateUp[i * 2 + 1]);
                        out[i] = RoundFloat32ToBFloat16RNE(RoundFloat32ToBFloat16RNE((*silu)[gate]) * up);
                    }
                    values = out;
                }
                QuantizeEagerFP8(values, target + (size_t)row * rowBytes, 1, columns);
            }
        }
    };

    struct EagerFP8RouteRoundOp : MultiThreadBaseOp {
        float *values;
        const float *routes;
        int columns, start, end;
        void Run() override {
            for (int row = start; row < end; ++row) {
                float *out = values + (size_t)row * columns;
                const float route = routes[row];
                for (int i = 0; i < columns; ++i)
                    out[i] = RoundFloat32ToBFloat16RNE(RoundFloat32ToBFloat16RNE(out[i]) * route);
            }
        }
    };

    static void PrepareEagerFP8(const float *source, uint8_t *target, int rows,
                               int columns, float *swiglu = nullptr) {
        // A task owns complete 128-element scale blocks. Reuse the existing
        // workers while the controller waits; no extra thread pool or casts.
        if (swiglu) GetBFloat16SiluLookup();
        const int threads = rows < 8 ? 1 : std::min(rows, GetNumaConfig()->threads);
        std::vector<EagerFP8PrepareOp> tasks(threads);
        auto *pool = GetHostMoePool();
        for (int i = 0; i < threads; ++i) {
            auto &task = tasks[i];
            task.source = source; task.swiglu = swiglu; task.target = target;
            task.columns = columns;
            task.start = rows * i / threads; task.end = rows * (i + 1) / threads;
            if (threads == 1) task.Run();
            else pool->PushOp(i, &task);
        }
        if (threads > 1) for (int i = 0; i < threads; ++i) pool->Wait(i);
    }

    void DoNumasMergeMOEOnCPU(
        Data &input, Data &output,
        Data &index, Data &score,
        Data **weights, Data **biass,
        float sharedScale,
        int weightsBatch, int topk,
        const std::unordered_set<int> &cpuExperts,
        FastllmMoeDataManagerNumas &fastllmMoeDataManagerNumas,
        uint8_t *cpuOutputBuffer,
        float swigluLimit,
        bool deepSeekV4Mode, int activationQuantBlock, bool quantizeSharedExpert,
        float *perRouteOutput, bool fp8EagerMode,
        const std::function<void()> *submitGpu, bool bf16ExpertMode
    ) {
#ifdef USE_CUDA
        LockNumasMoePipelineCpu();
#endif
        int bs = input.dims[0];
        int m = weightsBatch / 2 - 1; // num experts
        int32_t *indexData = (int32_t*)index.cpuData;
        float *scoreData = (float*)score.cpuData;

        auto *pool = GetHostMoePool();

        std::unique_ptr<AutotuneSampleScope> tuning;
        if (AutotuneRecording()) {
            size_t routes = 0;
            for (int r = 0; r < bs * topk; ++r) routes += cpuExperts.count(indexData[r] + 1);
            tuning.reset(new AutotuneSampleScope("cpu_experts",
                {int(weights[2]->dataType), weights[2]->ggmlType,
                 int(weights[3]->dataType), weights[3]->ggmlType, input.dims[1], weights[2]->dims[0], bs}, routes));
        }

        int dim = output.dims[1];
        int inputDim = input.dims[1];
        int interDim = weights[2]->dims[0] / 2;
        int outputDim = output.dims[1];

        // Scheduling and workspace reuse are backend capabilities. Model
        // flags below control arithmetic, not eligibility for grouped work.
        const bool useGroupedScratch =
            bs > 1 || fp8EagerMode || bf16ExpertMode;
        const bool preserveTopKOrder = bs > 1 && !deepSeekV4Mode && !fp8EagerMode && !bf16ExpertMode &&
            (bs < kNumasMoeGpuPrefillMinRows || perRouteOutput != nullptr);
        const int activationRows = preserveTopKOrder ? 1 : bs;
        // Keep decode groups below the BF16-prefill conversion threshold,
        // including repeated routes to one expert. SIMD kernels tile rows.
        constexpr int decodeRowsPerGroup = 31;
        std::vector<std::vector<std::pair<int, float>>> localExpertTasks;
        auto &expertTasks = useGroupedScratch ?
            fastllmMoeDataManagerNumas.expertTasks : localExpertTasks;
        expertTasks.resize(m + 1);
        for (auto &tasks : expertTasks) {
            tasks.clear();
        }
        for (int b = 0; b < bs; b++) {
            expertTasks[0].push_back(std::make_pair(b, sharedScale));
            for (int j = 0; j < topk; j++) {
                int expertIdx = indexData[b * topk + j];
                float value = scoreData[b * topk + j];
                expertTasks[expertIdx + 1].push_back(std::make_pair(b, value));
            }
        }

        // GGUF MoE weights in the same layer do not necessarily use the same
        // quantization type.  In particular, mixed quant models commonly keep
        // the shared expert in Q8_0 while routed experts use Q4_K/Q5_K.  Their
        // dot kernels require different activation row formats (Q8_0 vs Q8_K),
        // so one converted input/down-input buffer cannot be shared between
        // those experts.  Split active CPU experts by both required activation
        // formats and accumulate the partial outputs.
        std::map<std::pair<int, int>, std::unordered_set<int> > expertTypeGroups;
        for (int e : cpuExperts) {
            if (e < 0 || e >= (int)expertTasks.size() || expertTasks[e].empty() ||
                weights[e * 2] == nullptr || weights[e * 2 + 1] == nullptr) {
                continue;
            }
            DataType gateActType = GetNumasLinearActDataType(weights[e * 2], activationRows);
            DataType downActType = GetNumasLinearActDataType(weights[e * 2 + 1], activationRows);
            expertTypeGroups[std::make_pair((int)gateActType, (int)downActType)].insert(e);
        }
        if (expertTypeGroups.empty()) {
            if (submitGpu) (*submitGpu)();
            uint8_t *emptyOutput = cpuOutputBuffer != nullptr ? cpuOutputBuffer : output.cpuData;
            AssertInFastLLM(emptyOutput != nullptr,
                            "NumasMergeMOE has no writable CPU output.\n");
            memset(emptyOutput, 0, output.GetBytes());
            return;
        }
        if (expertTypeGroups.size() > 1) {
            if (submitGpu) (*submitGpu)();
            bool firstGroup = true;
            for (auto &group : expertTypeGroups) {
                if (firstGroup) {
                    DoNumasMergeMOEOnCPU(
                        input, output, index, score, weights, biass,
                        sharedScale, weightsBatch, topk, group.second,
                        fastllmMoeDataManagerNumas, nullptr,
                        swigluLimit, deepSeekV4Mode, activationQuantBlock, quantizeSharedExpert
                    );
                    firstGroup = false;
                } else {
                    Data partialOutput(output.dataType, output.dims);
                    partialOutput.Allocate();
                    DoNumasMergeMOEOnCPU(
                        input, partialOutput, index, score, weights, biass,
                        sharedScale, weightsBatch, topk, group.second,
                        fastllmMoeDataManagerNumas, nullptr,
                        swigluLimit, deepSeekV4Mode, activationQuantBlock, quantizeSharedExpert
                    );
                    AddTo(output, partialOutput);
                }
            }
            if (cpuOutputBuffer != nullptr) {
                memcpy(cpuOutputBuffer, output.cpuData, output.GetBytes());
            }
            return;
        }

        int totalLines = 0;
        for (int e = 0; e < (int)expertTasks.size(); e++) {
            if (weights[e * 2] != nullptr && cpuExperts.count(e)) {
                totalLines += expertTasks[e].size();
            }
        }

        int representativeExpert = -1;
        for (int e : cpuExperts) {
            if (e >= 0 && e < (int)expertTasks.size() && !expertTasks[e].empty() &&
                weights[e * 2] != nullptr && weights[e * 2 + 1] != nullptr) {
                representativeExpert = e;
                break;
            }
        }
        AssertInFastLLM(representativeExpert >= 0,
                        "NumasMergeMOE has no active CPU expert.\n");
        DataType startDataType = GetNumasLinearActDataType(weights[representativeExpert * 2], activationRows);
        DataType downInputDataType = GetNumasLinearActDataType(weights[representativeExpert * 2 + 1], activationRows);

        if (fp8EagerMode) {
            AssertInFastLLM(input.dataType == DataType::BFLOAT16 && !weights[0],
                            "FP8 eager NUMA MoE requires BF16 activations and routed experts only.");
            startDataType = downInputDataType = DataType::FP8_E4M3_BLOCK_128;
        }

        // 从 fastllmMoeDataManagerNumas 获取缓存的 vector，并根据需要调整大小
        auto& realInput = fastllmMoeDataManagerNumas.realInput;
        auto& inputFloat32 = fastllmMoeDataManagerNumas.inputFloat32;
        auto& expandInput = fastllmMoeDataManagerNumas.expandInput;
        auto& gateUpOutput = fastllmMoeDataManagerNumas.gateUpOutput;
        auto& swigluOutput = fastllmMoeDataManagerNumas.swigluOutput;
        auto& downInput = fastllmMoeDataManagerNumas.downInput;
        auto& downOutput = fastllmMoeDataManagerNumas.downOutput;
        auto& reduceOutput = fastllmMoeDataManagerNumas.reduceOutput;

        int alignTotalLines = ((totalLines - 1) / 64 + 1) * 64;
        // 计算所需大小
        size_t realInputSize = GetDataBytes(startDataType, bs, inputDim);
        size_t inputFloat32Size = (size_t)bs * inputDim;
        size_t expandInputSize = GetDataBytes(startDataType, alignTotalLines, inputDim);
        size_t gateUpOutputSize = alignTotalLines * interDim * 2;
        size_t swigluOutputSize = alignTotalLines * interDim;
        size_t downInputSize = GetDataBytes(downInputDataType, alignTotalLines, interDim);
        size_t downOutputSize = alignTotalLines * outputDim;
        size_t reduceOutputSize = bs * outputDim;

        // 只在当前容量不足时才进行 resize
        if (realInput.size() < realInputSize) {
            realInput.resize(realInputSize);
        }
        if (input.dataType != DataType::FLOAT32 && inputFloat32.size() < inputFloat32Size) {
            inputFloat32.resize(inputFloat32Size);
        }
        if (expandInput.size() < expandInputSize) {
            expandInput.resize(expandInputSize);
        }
        if (gateUpOutput.size() < gateUpOutputSize) {
            gateUpOutput.resize(gateUpOutputSize);
        }
        if (swigluOutput.size() < swigluOutputSize) {
            swigluOutput.resize(swigluOutputSize);
        }
        if (downInput.size() < downInputSize) {
            downInput.resize(downInputSize);
        }
        if (downOutput.size() < downOutputSize) {
            downOutput.resize(downOutputSize);
        }
        // downOutput 不需要 fill 0：所有有效行都会被 down 阶段完整写入；
        if (reduceOutput.size() < reduceOutputSize) {
            reduceOutput.resize(reduceOutputSize);
        }

        // Routed V4.1 GGUF needs only the FP8 -> Q8 encoding. Preserve the
        // unquantized copy only when an unquantized shared expert uses it.
        const bool directV41GgufInput = deepSeekV4Mode && activationQuantBlock == 32 &&
            startDataType >= DataType::DATA_GGUF_FORMAT && startDataType < DataType::DATA_GGUF_FORMAT_END &&
            !(weights[0] && !quantizeSharedExpert);
        if (directV41GgufInput) {
            QuantizeNumasV41Input(realInput.data(), startDataType, bs, inputDim,
                                 (uint8_t*)input.cpuData, input.dataType);
        } else if (fp8EagerMode) {
            BFloat16ToFloat32((uint16_t *)input.cpuData, inputFloat32.data(), bs * inputDim);
            PrepareEagerFP8(inputFloat32.data(), realInput.data(), bs, inputDim);
        } else if (input.dataType == startDataType && input.dataType != DataType::FLOAT32) {
            size_t bytes = GetDataBytes(startDataType, bs, inputDim);
            RunMultiThreadMemcpy(realInput.data(), (uint8_t*)input.cpuData, bytes, GetHostMoePool());
        } else {
            const float *inputF32Ptr = nullptr;
            if (input.dataType == DataType::FLOAT32) {
                inputF32Ptr = (const float*)input.cpuData;
            } else {
                int inputCount = bs * inputDim;
                if (input.dataType == DataType::FLOAT16) {
                    Float16ToFloat32((uint16_t*)input.cpuData, inputFloat32.data(), inputCount);
                } else if (input.dataType == DataType::BFLOAT16) {
                    BFloat16ToFloat32((uint16_t*)input.cpuData, inputFloat32.data(), inputCount);
                } else {
                    ErrorInFastLLM("NumasMergeMOE: unsupported input dataType.\n");
                }
                inputF32Ptr = inputFloat32.data();
            }
            RunMultiThreadConvertFromFloat32(realInput.data(), startDataType, inputF32Ptr, bs, inputDim, GetHostMoePool());
        }

        std::vector<uint8_t, alignedAllocator<uint8_t, 64>> originalSharedInput;
        if (deepSeekV4Mode && activationQuantBlock == 32 && !directV41GgufInput) {
            if (weights[0] && !quantizeSharedExpert) originalSharedInput.assign(realInput.begin(), realInput.end());
            QuantizeNumasV41Input(realInput.data(), startDataType, bs, inputDim,
                                 (uint8_t*)input.cpuData, input.dataType);
        }

        // 1. realInput -> expandInput
        std::vector<MultiThreadMemcpyMultiLinesTask> localMemcpyTasks;
        auto &memcpyTasks = useGroupedScratch ?
            fastllmMoeDataManagerNumas.memcpyTasks : localMemcpyTasks;
        memcpyTasks.resize(totalLines);
        {
            uint8_t* realInputPtr = realInput.data();
            uint8_t* expandInputPtr = expandInput.data();
            int bytesPerLine = GetDataBytes(startDataType, 1, inputDim);

            // 预计算每个 expert 在 expandInput 中的起始偏移（跳过不在 cpuExperts 中的专家）
            std::vector<int> localCurPos;
            auto &curPos = useGroupedScratch ?
                fastllmMoeDataManagerNumas.expertTaskOffsets : localCurPos;
            curPos.assign(expertTasks.size(), -1);
            {
                int base = 0;
                for (int e = 0; e < (int)expertTasks.size(); e++) {
                    if (weights[e * 2] != nullptr && cpuExperts.count(e)) {
                        curPos[e] = base;
                        base += expertTasks[e].size();
                    }
                }
            }

            // 按 token 顺序枚举：先 shared expert (expert 0)，再按 b * topk + j 顺序
            // 跳过不在 cpuExperts 中的专家
            int idx = 0;
            for (int b = 0; b < bs; b++) {
                // shared expert (expert 0)
                if (weights[0] != nullptr && curPos[0] >= 0) {
                    int pos = curPos[0]++;
                    memcpyTasks[idx++] = MultiThreadMemcpyMultiLinesTask(
                        expandInputPtr + pos * bytesPerLine,
                        (originalSharedInput.empty() ? realInputPtr : originalSharedInput.data()) + b * bytesPerLine,
                        bytesPerLine
                    );
                }
                // routed experts
                for (int j = 0; j < topk; j++) {
                    int expertIdx = indexData[b * topk + j] + 1;
                    if (weights[expertIdx * 2] != nullptr && curPos[expertIdx] >= 0) {
                        int pos = curPos[expertIdx]++;
                        memcpyTasks[idx++] = MultiThreadMemcpyMultiLinesTask(
                            expandInputPtr + pos * bytesPerLine,
                            realInputPtr + b * bytesPerLine,
                            bytesPerLine
                        );
                    }
                }
            }
            memcpyTasks.resize(idx);
        }
        RunMultiThreadMemcpyMultiLines(memcpyTasks, GetHostMoePool());

        // 2. gateUp
        auto *numaConfig = GetNumaConfig();

        int offset = 0;
        // Wider prefill tasks reuse decoded FP8 activations across more
        // output columns. Small batches retain their existing granularity.
        const int fp8PrefillStride = fp8EagerMode && bs >= 256 ? 128 : 64;
        int stride = fp8PrefillStride;

        const int gateCols = interDim * 2;
        const int gateColsPerNuma = gateCols / numaConfig->numaCnt;
        const bool canFuseGroup32 =
            downInputDataType == DataType::INF_INT8_GROUP32 &&
            interDim % 32 == 0 && gateColsPerNuma % 64 == 0;
        const bool canFuseDstConvert = !fp8EagerMode && !bf16ExpertMode && (
            downInputDataType == DataType::FLOAT32 ||
            downInputDataType == DataType::FLOAT16 ||
            downInputDataType == DataType::BFLOAT16 ||
            canFuseGroup32);
        const bool enableDeepSeekV4LargeFast =
            deepSeekV4Mode &&
            std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_LARGE_FAST") == nullptr;
        const bool useDeepSeekV4LargeFast =
            enableDeepSeekV4LargeFast &&
            downInputDataType < DataType::DATA_GGUF_FORMAT &&
            NumasDeepSeekV4FastPathAvailable();
        // Cached Q2/Q4 experts use this grouped path even for one row.
        // Their GEMM workers stay unchanged; prepare whole Q8 blocks and
        // round/store the result with the existing parallel workers.
        const int quantizedPrepareBlock = enableDeepSeekV4LargeFast ?
            DeepSeekV4QuantizedPrepareBlock(downInputDataType, interDim, activationQuantBlock) : 0;
        // Retain the historically named diagnostic override, but neither
        // model identity nor SIMD support determines queue eligibility.
        const bool useGroupedGemmQueue =
            (bs > 1 || bf16ExpertMode) &&
            std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_GROUPED_DECODE") == nullptr;
        const bool block32Queue = useGroupedGemmQueue &&
            startDataType == BFLOAT16 && downInputDataType == BFLOAT16 &&
            std::all_of(cpuExperts.begin(), cpuExperts.end(), [&](int expert) {
                return expert >= 0 && expert <= m && weights[2 * expert] && weights[2 * expert + 1] &&
                    weights[2 * expert]->GetDataType() == NVFP4_BLOCK_32_E8M0 &&
                    weights[2 * expert + 1]->GetDataType() == NVFP4_BLOCK_32_E8M0;
            });
        // Reuse the grouped queue for every supported multi-row batch.
        // The GEMM worker selects its SIMD kernel from each expert's actual
        // row count; the request batch size does not limit this queue.
        if (block32Queue) {
            // Retain the existing column granularity: finer chunks
            // multiply scheduling work and reduce repeated-expert reuse.
            stride = 208;
        }
        const bool useDeepSeekV4PostOps = useDeepSeekV4LargeFast || quantizedPrepareBlock;
        const bool clampedGGUF = !deepSeekV4Mode && swigluLimit > 0.f && !weights[0] &&
            weights[2] && weights[2]->dataType == DATA_GGUF_FORMAT;
        const bool skipRedundantCrossSwiglu = useDeepSeekV4PostOps || fp8EagerMode || bf16ExpertMode || clampedGGUF;
        // V4.1 verifier routes use independent 32-value FP8 activation
        // blocks. A 2304-wide intermediate on four nodes gives 576
        // columns per worker group, aligned to 32 but not to 128.
        const int prepareAlignment =
            perRouteOutput != nullptr && activationQuantBlock == 32 &&
            downInputDataType == DataType::BFLOAT16 ? 32 : 128;
        const bool useParallelDeepSeekV4Prepare =
            quantizedPrepareBlock || (useDeepSeekV4LargeFast &&
                             interDim % (prepareAlignment * numaConfig->numaCnt) == 0);
        const bool useParallelDeepSeekV4Store =
            useDeepSeekV4PostOps || (fp8EagerMode && bs >= 8);

        auto &gateTaskStorage =
            fastllmMoeDataManagerNumas.gateSwigluTaskStorage;
        auto &gateTasks = fastllmMoeDataManagerNumas.taskPointers;
        if (useGroupedScratch && !useGroupedGemmQueue) {
            gateTaskStorage.resize(numaConfig->numaCnt);
            gateTasks.resize(numaConfig->numaCnt);
            const size_t tasksPerNode =
                (size_t)totalLines *
                ((gateColsPerNuma + stride - 1) / stride);
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                gateTaskStorage[nid].clear();
                gateTaskStorage[nid].reserve(tasksPerNode);
                gateTasks[nid].clear();
            }
        }

        std::vector<std::vector <fastllm::MultiThreadBaseOp*> > ops;
        ops.resize(numaConfig->numaCnt);
        auto &groupedGemmExperts =
            fastllmMoeDataManagerNumas.groupedGemmExperts;
        if (useGroupedGemmQueue) {
            groupedGemmExperts.clear();
            groupedGemmExperts.reserve(totalLines);
        }
        for (int e = 0; e < (int)expertTasks.size(); e++) {
            if (weights[e * 2] != nullptr && expertTasks[e].size() > 0 && cpuExperts.count(e)) {
                if (weights[e * 2]->numasData.empty() && weights[e * 2]->cpuData != nullptr) {
                    RegisterNumas(weights[e * 2], "linearSwiglu");
                }
                int lines = expertTasks[e].size();
                if (useGroupedGemmQueue) {
                    // Duplicate routes can give one expert more rows than
                    // the decode batch. Do not cross the GEMM prefill boundary
                    // (32 rows), which rounds dequantized weights to BF16.
                    const int rowsPerGroup = preserveTopKOrder ? decodeRowsPerGroup : lines;
                    for (int first = 0; first < lines; first += rowsPerGroup) {
                        groupedGemmExperts.push_back(
                            {e, offset + first, std::min(rowsPerGroup, lines - first)});
                    }
                }
                // Prepare input pointer for this expert's batch
                uint16_t* expertInputPtr = (uint16_t*)(expandInput.data() + offset * GetDataBytes(startDataType, 1, inputDim));
                    
                // Prepare output pointer for this expert's batch
                float* expertGateUpOutputPtr = gateUpOutput.data() + offset * interDim * 2;
                float* expertSwigluOutputPtr = swigluOutput.data() + offset * interDim;
                uint8_t* expertDstOutputPtr = canFuseDstConvert && !deepSeekV4Mode ?
                    (uint8_t*)downInput.data() + offset * GetDataBytes(downInputDataType, 1, interDim) : nullptr;

                int k = gateCols;
                int kPer = gateColsPerNuma;
                    
                for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                    if ((int)weights[e * 2]->numasData.size() <= nid || weights[e * 2]->numasData[nid] == nullptr) {
                        ErrorInFastLLM("NumasMergeMOE gate weight missing NUMA shard: " + weights[e * 2]->name + "\n");
                    }
                    // Get weight data (assuming weights are stored as `startDataType`)
                    int base = kPer * nid;
                    size_t outputOffset = GetDataBytes(DataType::FLOAT32, 1, base);

                    if (useGroupedGemmQueue) {
                        continue;
                    }
                    for (int st = 0; st < kPer; st += stride) {
                        int end = std::min(st + stride, kPer);
                        if (useGroupedScratch) {
                            gateTaskStorage[nid].emplace_back(
                                (uint8_t*)expertInputPtr, startDataType,
                                weights[e * 2]->numasData[nid],
                                weights[e * 2]->GetDataType(),
                                (uint8_t*)expertGateUpOutputPtr + outputOffset,
                                DataType::FLOAT32, expertSwigluOutputPtr,
                                lines, inputDim, k, st, end, base,
                                expertDstOutputPtr, downInputDataType,
                                skipRedundantCrossSwiglu);
                        } else {
                            ops[nid].push_back(
                                new MultiThreadGemmAndCrossSwigluOp(
                                    (uint8_t*)expertInputPtr, startDataType,
                                    weights[e * 2]->numasData[nid],
                                    weights[e * 2]->GetDataType(),
                                    (uint8_t*)expertGateUpOutputPtr +
                                        outputOffset,
                                    DataType::FLOAT32,
                                    expertSwigluOutputPtr,
                                    lines, inputDim, k, st, end, base,
                                    expertDstOutputPtr, downInputDataType,
                                    skipRedundantCrossSwiglu));
                        }
                    }
                }
                offset += lines;
            }
        }

        // Larger expert groups start first to reduce the serial tail. This
        // changes execution order only; output/reduction slots stay fixed.
        if (useGroupedGemmQueue &&
            groupedGemmExperts.size() > 1) {
            const int firstRows = groupedGemmExperts.front().rows;
            const bool unevenRows = std::any_of(
                groupedGemmExperts.begin() + 1,
                groupedGemmExperts.end(),
                [firstRows](const auto &group) {
                    return group.rows != firstRows;
                });
            if (unevenRows) {
                // Dynamic claiming balances most of the queue.  Starting the
                // larger row groups first also prevents an expensive group
                // from becoming the final serial tail.
                std::stable_sort(
                    groupedGemmExperts.begin(), groupedGemmExperts.end(),
                    [](const auto &left, const auto &right) {
                        return left.rows > right.rows;
                    });
            }
        }

        if (useGroupedGemmQueue) {
            std::vector<NumasMoeGemmQueueContext> contexts;
            contexts.reserve(numaConfig->numaCnt);
            const size_t inputRowBytes =
                GetDataBytes(startDataType, 1, inputDim);
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                contexts.emplace_back(
                    &groupedGemmExperts, weights,
                    expandInput.data(), inputRowBytes,
                    startDataType, gateUpOutput.data(),
                    0, nid, inputDim, gateCols,
                    gateColsPerNuma, !block32Queue ?
                        SelectNumasMoeGroupedColumnsPerTask(gateColsPerNuma,
                            groupedGemmExperts.size(),
                            numaConfig->numaToCpuDict[nid].size(),
                            canFuseGroup32 ? 64 : 32) : stride);
                if (!skipRedundantCrossSwiglu) {
                    contexts.back().swigluOutput = swigluOutput.data();
                    contexts.back().downInput = canFuseDstConvert ? downInput.data() : nullptr;
                    contexts.back().downInputType = downInputDataType;
                }
            }
            ScheduleNumasMoeGemmQueue(contexts, submitGpu);
        } else if (useGroupedScratch) {
            if (submitGpu) (*submitGpu)();
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                gateTasks[nid].reserve(gateTaskStorage[nid].size());
                for (auto &task : gateTaskStorage[nid]) {
                    gateTasks[nid].push_back(&task);
                }
            }
            DynamicScheduleTasks(gateTasks, false);
        } else {
            if (submitGpu) (*submitGpu)();
            DynamicScheduleTasks(ops);
        }

        // 4. swigluOutput -> downInput. DeepSeek-V4 must redo the fused
        // activation from gateUpOutput to preserve its BF16/clamp/route order.
        if (clampedGGUF) {
            ClampedCrossSwiglu(gateUpOutput.data(), swigluOutput.data(), size_t(totalLines) * interDim, swigluLimit);
            RunMultiThreadConvertFromFloat32(downInput.data(), downInputDataType,
                swigluOutput.data(), totalLines, interDim, GetHostMoePool());
        } else if (bf16ExpertMode) {
            // Native BF16 projections round before SwiGLU, then the complete
            // activation rounds once. Do not round SiLU or apply scores here.
            const auto &silu = GetBFloat16SiluLookup();
            for (size_t i = 0; i < (size_t)totalLines * interDim; ++i) {
                const uint16_t gate = Float32ToBFloat16RNEBits(gateUpOutput[i * 2]);
                const float up = RoundFloat32ToBFloat16RNE(gateUpOutput[i * 2 + 1]);
                swigluOutput[i] = RoundFloat32ToBFloat16RNE(silu[gate] * up);
            }
            RunMultiThreadConvertFromFloat32(downInput.data(), downInputDataType,
                swigluOutput.data(), totalLines, interDim, GetHostMoePool());
        } else if (fp8EagerMode) {
            PrepareEagerFP8(gateUpOutput.data(), downInput.data(), totalLines, interDim, swigluOutput.data());
        } else if (useParallelDeepSeekV4Prepare) {
            offset = 0;
            const size_t downRowBytes =
                GetDataBytes(downInputDataType, 1, interDim);
            const int prepareColumns = quantizedPrepareBlock ? quantizedPrepareBlock : interDim / numaConfig->numaCnt;
            auto &prepareTaskStorage =
                fastllmMoeDataManagerNumas.prepareTaskStorage;
            auto &prepareTasks =
                fastllmMoeDataManagerNumas.taskPointers;
            prepareTaskStorage.resize(numaConfig->numaCnt);
            prepareTasks.resize(numaConfig->numaCnt);
            const size_t tasksPerNode =
                ((size_t)totalLines * (interDim / prepareColumns) + numaConfig->numaCnt - 1) /
                numaConfig->numaCnt;
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                prepareTaskStorage[nid].clear();
                prepareTasks[nid].clear();
                prepareTaskStorage[nid].reserve(tasksPerNode);
                prepareTasks[nid].reserve(tasksPerNode);
            }
            size_t prepareTaskIndex = 0;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] == nullptr ||
                    expertTasks[e].empty() || !cpuExperts.count(e)) {
                    continue;
                }
                int lines = expertTasks[e].size();
                const bool quantize = (e == 0 && quantizeSharedExpert) ||
                    (e != 0 && activationQuantBlock == 32) ||
                    IsDeepSeekV4QuantizedWeight(*weights[e * 2 + 1]);
                for (int line = 0; line < lines; line++) {
                    size_t row = (size_t)offset + line;
                    bool routed = e != 0;
                    float routeWeight = routed ?
                        expertTasks[e][line].second : 1.0f;
                    for (int st = 0; st < interDim; st += prepareColumns) {
                        const int nid = prepareTaskIndex++ % numaConfig->numaCnt;
                        const int end = st + prepareColumns;
                        prepareTaskStorage[nid].emplace_back(
                            gateUpOutput.data() + row * interDim * 2,
                            swigluOutput.data() + row * interDim,
                            downInput.data() + row * downRowBytes,
                            downInputDataType, st, end,
                            routed, routeWeight, swigluLimit,
                            quantize, activationQuantBlock);
                    }
                }
                offset += lines;
            }
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                for (auto &task : prepareTaskStorage[nid]) {
                    prepareTasks[nid].push_back(&task);
                }
            }
            ScheduleDeepSeekV4NumasMoeTasks(prepareTasks, false);
        } else if (deepSeekV4Mode) {
            offset = 0;
            const size_t downRowBytes = GetDataBytes(downInputDataType, 1, interDim);
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] != nullptr && expertTasks[e].size() > 0 && cpuExperts.count(e)) {
                    int lines = expertTasks[e].size();
                    for (int line = 0; line < lines; line++) {
                        PrepareDeepSeekV4DownInput(
                            gateUpOutput.data() + (size_t)(offset + line) * interDim * 2,
                            swigluOutput.data() + (size_t)(offset + line) * interDim,
                            downInput.data() + (size_t)(offset + line) * downRowBytes,
                            downInputDataType, *weights[e * 2 + 1], interDim,
                            e != 0, e == 0 ? 1.0f : expertTasks[e][line].second,
                            swigluLimit, activationQuantBlock, quantizeSharedExpert
                        );
                    }
                    offset += lines;
                }
            }
        } else if (!canFuseDstConvert) {
            offset = 0;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] != nullptr && expertTasks[e].size() > 0 && cpuExperts.count(e)) {
                    int lines = expertTasks[e].size();
                    float* expertSwigluOutputPtr = swigluOutput.data() + offset * interDim;
                    uint8_t* expertDstOutputPtr = (uint8_t*)downInput.data() + offset * GetDataBytes(downInputDataType, 1, interDim);
                    RunMultiThreadConvertFromFloat32(expertDstOutputPtr, downInputDataType,
                                                    expertSwigluOutputPtr, lines, interDim, GetHostMoePool());
                    offset += lines;
                }
            }
        }

        // 5. down
        offset = 0;
        stride = block32Queue ? 128 : fp8PrefillStride;
        if (block32Queue) {
            const int groups = std::max(
                1, (int)groupedGemmExperts.size());
            const int threadsPerNode = std::max(
                1, numaConfig->threads / numaConfig->numaCnt);
            const int targetTasks = threadsPerNode * 8;
            const int chunksPerExpert = std::max(
                1, (targetTasks + groups - 1) / groups);
            const int kPerNode = dim / numaConfig->numaCnt;
            const int balancedStride =
                kPerNode / chunksPerExpert / 32 * 32;
            // Keep enough independent chunks to absorb uneven expert work
            // without flooding the shared queue.
            stride = std::max(64, std::min(512, balancedStride));
        }
        auto &downTaskStorage =
            fastllmMoeDataManagerNumas.gemmTaskStorage;
        auto &downTasks = fastllmMoeDataManagerNumas.taskPointers;
        if (useGroupedScratch && !useGroupedGemmQueue) {
            downTaskStorage.resize(numaConfig->numaCnt);
            downTasks.resize(numaConfig->numaCnt);
            const int downColsPerNuma = outputDim / numaConfig->numaCnt;
            const size_t tasksPerNode =
                (size_t)totalLines *
                ((downColsPerNuma + stride - 1) / stride);
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                downTaskStorage[nid].clear();
                downTaskStorage[nid].reserve(tasksPerNode);
                downTasks[nid].clear();
            }
        }
        ops.resize(numaConfig->numaCnt);
        for (int i = 0; i < (int)ops.size(); i++) {
            ops[i].clear();
        }

        for (int e = 0; e < (int)expertTasks.size(); e++) {
            if (weights[e * 2 + 1] != nullptr && expertTasks[e].size() > 0 && cpuExperts.count(e)) {
                if (weights[e * 2 + 1]->numasData.empty() && weights[e * 2 + 1]->cpuData != nullptr) {
                    RegisterNumas(weights[e * 2 + 1], "linearColumn");
                }
                int lines = expertTasks[e].size();
                // Prepare input pointer for this expert's batch
                uint16_t* expertDownInputPtr = (uint16_t*)(downInput.data() + offset * GetDataBytes(downInputDataType, 1, interDim));
                    
                // Prepare output pointer for this expert's batch
                float* expertDownOutputPtr = downOutput.data() + offset * dim;

                int k = dim;
                int kPer = k / numaConfig->numaCnt;
                    
                for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                    AssertInFastLLM((int)weights[e * 2 + 1]->numasData.size() > nid &&
                                    weights[e * 2 + 1]->numasData[nid] != nullptr,
                                    "NumasMergeMOE down weight missing NUMA shard: " + weights[e * 2 + 1]->name + "\n");
                    // Get weight data (assuming weights are stored as `downInputDataType`)
                    int base = kPer * nid;
                    size_t outputOffset = GetDataBytes(DataType::FLOAT32, 1, base);

                    if (useGroupedGemmQueue) {
                        continue;
                    }
                    for (int st = 0; st < kPer; st += stride) {
                        int end = std::min(st + stride, kPer);
                        if (useGroupedScratch) {
                            downTaskStorage[nid].emplace_back(
                                (uint8_t*)expertDownInputPtr,
                                downInputDataType,
                                weights[e * 2 + 1]->numasData[nid],
                                weights[e * 2 + 1]->GetDataType(),
                                (uint8_t*)expertDownOutputPtr + outputOffset,
                                DataType::FLOAT32,
                                lines, interDim, k, st, end);
                        } else {
                            ops[nid].push_back(new MultiThreadGemmOp(
                                (uint8_t*)expertDownInputPtr,
                                downInputDataType,
                                weights[e * 2 + 1]->numasData[nid],
                                weights[e * 2 + 1]->GetDataType(),
                                (uint8_t*)expertDownOutputPtr + outputOffset,
                                DataType::FLOAT32,
                                lines, interDim, k, st, end));
                        }
                    }
                }
                offset += lines;
            }
        }

        if (useGroupedGemmQueue) {
            std::vector<NumasMoeGemmQueueContext> contexts;
            contexts.reserve(numaConfig->numaCnt);
            const size_t downRowBytes =
                GetDataBytes(downInputDataType, 1, interDim);
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                contexts.emplace_back(
                    &groupedGemmExperts, weights,
                    downInput.data(), downRowBytes,
                    downInputDataType, downOutput.data(),
                    1, nid, interDim, dim,
                    dim / numaConfig->numaCnt, !block32Queue ?
                        SelectNumasMoeGroupedColumnsPerTask(dim / numaConfig->numaCnt,
                            groupedGemmExperts.size(),
                            numaConfig->numaToCpuDict[nid].size()) : stride);
            }
            ScheduleNumasMoeGemmQueue(contexts);
        } else if (useGroupedScratch) {
            for (int nid = 0; nid < numaConfig->numaCnt; nid++) {
                downTasks[nid].reserve(downTaskStorage[nid].size());
                for (auto &task : downTaskStorage[nid]) {
                    downTasks[nid].push_back(&task);
                }
            }
            DynamicScheduleTasks(downTasks, false);
        } else {
            DynamicScheduleTasks(ops);
        }

        if (fp8EagerMode) {
            auto &routes = fastllmMoeDataManagerNumas.reduceTaskWeights;
            routes.resize(totalLines);
            int row = 0;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (!weights[e * 2] || !cpuExperts.count(e)) continue;
                for (auto &task : expertTasks[e]) routes[row++] = RoundFloat32ToBFloat16RNE(task.second);
            }
            const int threads = totalLines < 64 ? 1 : std::min(totalLines, numaConfig->threads);
            std::vector<EagerFP8RouteRoundOp> tasks(threads);
            for (int i = 0; i < threads; ++i) {
                auto &task = tasks[i];
                task.values = downOutput.data(); task.routes = routes.data(); task.columns = dim;
                task.start = totalLines * i / threads; task.end = totalLines * (i + 1) / threads;
                if (threads == 1) task.Run();
                else pool->PushOp(i, &task);
            }
            if (threads > 1) for (int i = 0; i < threads; ++i) pool->Wait(i);
        } else if (useDeepSeekV4PostOps) {
            auto &roundOps = fastllmMoeDataManagerNumas.roundOps;
            roundOps.clear();
            size_t count = (size_t)totalLines * dim;
            int threads = std::min(
                (size_t)numaConfig->threads, count);
            roundOps.reserve(threads);
            size_t per = (count + threads - 1) / threads;
            for (int tid = 0; tid < threads; tid++) {
                size_t st = (size_t)tid * per;
                size_t end = std::min(st + per, count);
                if (st < end) {
                    roundOps.emplace_back(downOutput.data(), st, end);
                }
            }
            for (int tid = 0; tid < (int)roundOps.size(); tid++) {
                pool->PushOp(tid, &roundOps[tid]);
            }
            for (int tid = 0; tid < (int)roundOps.size(); tid++) {
                pool->Wait(tid);
            }
        } else if (deepSeekV4Mode) {
            for (size_t i = 0; i < (size_t)totalLines * dim; i++) {
                downOutput[i] = RoundFloat32ToBFloat16RNE(downOutput[i]);
            }
        }

        if (bf16ExpertMode) {
            int row = 0;
            for (int e = 0; e < (int)expertTasks.size(); ++e) {
                if (!weights[e * 2] || !cpuExperts.count(e)) continue;
                for (const auto &route : expertTasks[e]) {
                    float *values = downOutput.data() + (size_t)row++ * dim;
                    for (int d = 0; d < dim; ++d)
                        values[d] = RoundFloat32ToBFloat16RNE(values[d] * route.second);
                }
            }
        }

        if (perRouteOutput != nullptr) {
            // expertTasks was built in row/route order. Consume each group's
            // rows in that same order, including duplicate ids with different
            // route scores. Skip the aggregate BF16 cast until CPU and CUDA
            // expert results have been merged in ascending expert-id order.
            auto &positions = fastllmMoeDataManagerNumas.expertTaskOffsets;
            positions.assign(expertTasks.size(), -1);
            int offset = 0;
            for (int e = 0; e < (int)expertTasks.size(); ++e) {
                if (weights[e * 2] && cpuExperts.count(e)) {
                    positions[e] = offset;
                    offset += expertTasks[e].size();
                }
            }
            for (int b = 0; b < bs; ++b) for (int r = 0; r < topk; ++r) {
                const int expert = indexData[b * topk + r] + 1;
                if (positions[expert] >= 0) {
                    memcpy(perRouteOutput + ((size_t)b * topk + r) * dim,
                           downOutput.data() + (size_t)positions[expert]++ * dim,
                           dim * sizeof(float));
                }
            }
            return;
        }

        uint8_t *finalCpuOutput = cpuOutputBuffer != nullptr ? cpuOutputBuffer : (uint8_t*)output.cpuData;

        // 6. reduce
        {
            // Keep these small routing tables in the per-layer workspace too.
            // Verification reaches this path thousands of times per request;
            // retaining capacity avoids repeated allocator traffic without
            // changing the expert or floating-point reduction order.
            std::vector<int> localSampleExpertCounts;
            std::vector<int> localPositions;
            std::vector<float> localTaskWeights;
            std::vector<int> localSampleExpertIndices;
            std::vector<int> localExpertOffsets;
            std::vector<int> localReduceExpertOrder;
            auto &samplesExpertCount = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reduceSampleExpertCounts :
                localSampleExpertCounts;
            auto &pos = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reducePositions : localPositions;
            auto &taskWeights = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reduceTaskWeights :
                localTaskWeights;
            auto &sampleExpertIdx = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reduceSampleExpertIndices :
                localSampleExpertIndices;
            auto &expertOffsets = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reduceExpertOffsets :
                localExpertOffsets;
            auto &reduceExpertOrder = useGroupedScratch ?
                fastllmMoeDataManagerNumas.reduceExpertOrder :
                localReduceExpertOrder;

            // 计算每个样本选择的专家数 k
            int k = 0;
            samplesExpertCount.assign(bs, 0);
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] != nullptr && cpuExperts.count(e)) {
                    for (auto& task : expertTasks[e]) {
                        int rowIdx = task.first;
                        samplesExpertCount[rowIdx]++;
                        k = std::max(k, samplesExpertCount[rowIdx]);
                    }
                }
            }

            // 分配内存: task_weights 按 totalLines 大小，以 downOutput 行号索引
            pos.assign((size_t)bs * k, -1);
            taskWeights.assign(totalLines, 0.0f);
            sampleExpertIdx.assign(bs, 0);

            expertOffsets.assign(expertTasks.size(), -1);
            int reduceOffset = 0;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] != nullptr && cpuExperts.count(e)) {
                    expertOffsets[e] = reduceOffset;
                    reduceOffset += expertTasks[e].size();
                }
            }
            reduceExpertOrder.clear();
            if (useGroupedScratch) {
                reduceExpertOrder.reserve(expertTasks.size());
            }
            if (deepSeekV4Mode) {
                for (int e = 1; e < (int)expertTasks.size(); e++) {
                    reduceExpertOrder.push_back(e);
                }
                reduceExpertOrder.push_back(0);
            } else {
                for (int e = 0; e < (int)expertTasks.size(); e++) {
                    reduceExpertOrder.push_back(e);
                }
            }
            for (int e : reduceExpertOrder) {
                if (weights[e * 2] != nullptr && cpuExperts.count(e)) {
                    int line = 0;
                    for (auto& task : expertTasks[e]) {
                        int rowIdx = task.first;
                        float weight = (deepSeekV4Mode || fp8EagerMode) ? 1.0f : task.second;
                        int outputRow = expertOffsets[e] + line++;
                        if (!preserveTopKOrder) {
                            pos[rowIdx * k + sampleExpertIdx[rowIdx]++] = outputRow;
                        }
                        taskWeights[outputRow] = weight;
                    }
                }
            }

            if (preserveTopKOrder) {
                // Match the row-wise decode path: routed experts in top-k
                // order, followed by the shared expert. Grouping computation
                // must not reorder the floating-point reduction.
                for (int b = 0; b < bs; b++) {
                    for (int j = 0; j < topk; j++) {
                        int e = indexData[b * topk + j] + 1;
                        if (expertOffsets[e] >= 0) {
                            pos[b * k + sampleExpertIdx[b]++] = expertOffsets[e]++;
                        }
                    }
                    if (weights[0] != nullptr && expertOffsets[0] >= 0) {
                        pos[b * k + sampleExpertIdx[b]++] = expertOffsets[0]++;
                    }
                }
            }

            // ReduceBatch initializes every output element, including rows
            // without an active expert. A main-thread memset would pull the
            // workers' output cache lines back to the controller before each
            // reduction, adding cross-NUMA traffic on larger batches.
            float *lastOutput = output.dataType == DataType::FLOAT32 ? (float*)finalCpuOutput : reduceOutput.data();

            // 调用多线程函数
            MultiThreadReduceBatch(
                (uint8_t*)downOutput.data(),  // downOutData
                DataType::FLOAT32,             // downOutDataType
                taskWeights.data(),            // weights
                lastOutput,                    // lastOutput
                pos.data(),                    // pos
                bs,                           // bsz
                k,                            // k (每个样本的专家数)
                dim                           // hidden_size
            );
        }

        // 7. reduceOutput -> last Output
        if (output.dataType != DataType::FLOAT32) {
            if (output.dataType == DataType::FLOAT16) {
                RunMultiThreadConvertFromFloat32((uint16_t*)finalCpuOutput, DataType::FLOAT16, 
                    reduceOutput.data(), bs, dim, GetHostMoePool());
            } else if (output.dataType == DataType::BFLOAT16) {
                if (deepSeekV4Mode || fp8EagerMode) {
                    uint16_t *dst = (uint16_t*)finalCpuOutput;
                    if (useParallelDeepSeekV4Store) {
                        auto &storeOps =
                            fastllmMoeDataManagerNumas.storeOps;
                        storeOps.clear();
                        size_t count = (size_t)bs * dim;
                        int threads = std::min(
                            (size_t)numaConfig->threads, count);
                        storeOps.reserve(threads);
                        size_t per =
                            (count + threads - 1) / threads;
                        for (int tid = 0; tid < threads; tid++) {
                            size_t st = (size_t)tid * per;
                            size_t end = std::min(st + per, count);
                            if (st < end) {
                                storeOps.emplace_back(
                                    reduceOutput.data(), dst, st, end);
                            }
                        }
                        for (int tid = 0;
                             tid < (int)storeOps.size(); tid++) {
                            pool->PushOp(tid, &storeOps[tid]);
                        }
                        for (int tid = 0;
                             tid < (int)storeOps.size(); tid++) {
                            pool->Wait(tid);
                        }
                    } else {
                        for (size_t i = 0; i < (size_t)bs * dim; i++) {
                            dst[i] = Float32ToBFloat16RNEBits(
                                reduceOutput[i]);
                        }
                    }
                } else {
                    RunMultiThreadConvertFromFloat32((uint16_t*)finalCpuOutput, DataType::BFLOAT16,
                        reduceOutput.data(), bs, dim, GetHostMoePool());
                }
            }
        }
    }

#ifdef USE_CUDA
    struct NaiveFP8ReduceRoutesOp : MultiThreadBaseOp {
        const float *routes;
        const int *order;
        uint16_t *output;
        float *scratch;
        int first, last, hidden, topk;
        void Run() override {
            for (int row = first; row < last; ++row) {
                float *sum = scratch + (size_t)row * hidden;
                std::fill(sum, sum + hidden, 0.0f);
                for (int j = 0; j < topk; ++j) {
                    const float *src = routes + (size_t)order[row * topk + j] * hidden;
                    for (int c = 0; c < hidden; ++c) sum[c] += src[c];
                }
                for (int c = 0; c < hidden; ++c)
                    output[(size_t)row * hidden + c] = Float32ToBFloat16RNEBits(sum[c]);
            }
        }
    };

    static bool TryNaiveFP8HybridPrefill(Data &input, Data &output,
        Data &index, Data &score, Data **weights, Data **biass, int weightsBatch,
        int topk, FastllmMoeDataManagerNumas &workspace, int layer, bool profileDetail) {
        int n = input.dims[0], hidden = input.dims[1];
        if (!MoeEnvConfig::GetInstance().GetGpuPrefill() || n < 256 ||
            GetNumaConfig()->numaCnt != 1 || input.dataType != BFLOAT16 ||
            output.dataType != BFLOAT16 || weights[0]) return false;
        int inter = weights[2]->dims[0] / 2, experts = weightsBatch / 2 - 1;
        if (hidden % 128 || inter % 128) return false;
        auto *ids = (int *)index.cpuData;
        auto *scores = (float *)score.cpuData;
        std::vector<std::vector<int>> routes(experts + 1);
        for (int r = 0; r < n * topk; ++r) routes[ids[r] + 1].push_back(r);
        std::vector<int> order;
        for (int e = 1; e <= experts; ++e) if (!routes[e].empty()) order.push_back(e);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return routes[a].size() != routes[b].size() ? routes[a].size() > routes[b].size() : a < b;
        });
        // Use the same TP, serial-layer and extra-assist device discovery as
        // ordinary NUMA MoE. Keep this model's W8A8/BF16 expert arithmetic.
        const int currentDevice = FastllmCudaGetDevice();
        std::vector<int> devices = GetNumasMoeCudaAssistDevices();
        if (std::find(devices.begin(), devices.end(), currentDevice) == devices.end())
            devices.push_back(currentDevice);
        // Estimate the CPU and each GPU's completion time. Transfer cost is per expert;
        // CPU compute cost is per routed row, so offload the busiest experts.
        double cpu = n * topk * .013, best = cpu;
        std::vector<double> gpuLoads(devices.size(), 0.0);
        std::vector<int> assignments;
        int count = 0;
        for (int i = 0; i < (int)order.size() && i < 96 * (int)devices.size(); ++i) {
            int rows = routes[order[i]].size();
            if (rows < 32) break;
            int worker = (int)(std::min_element(gpuLoads.begin(), gpuLoads.end()) - gpuLoads.begin());
            assignments.push_back(worker);
            cpu -= rows * .013; gpuLoads[worker] += 1.2 + rows * .003;
            double cost = std::max(cpu, *std::max_element(gpuLoads.begin(), gpuLoads.end()));
            if (cost < best) { best = cost; count = i + 1; }
        }
        if (count == 0) return false;
        std::unordered_set<int> cpuExperts(order.begin(), order.end());
        std::vector<std::vector<FastllmNaiveFP8ExpertTask>> gpuTasks(devices.size());
        for (int i = 0; i < count; ++i) {
            int e = order[i];
            for (int part = 0; part < 2; ++part) {
                Data *w = weights[e * 2 + part];
                if (!w || (w->dataType != FP8_E4M3 && w->dataType != FP8_E4M3_BLOCK_128)) return false;
                if (w->numasData.empty()) RegisterNumas(w, part ? "linear" : "linearSwiglu");
                if (w->dataType != FP8_E4M3_BLOCK_128 || !w->numasData[0]) return false;
            }
            gpuTasks[assignments[i]].push_back({weights[e * 2]->numasData[0], weights[e * 2 + 1]->numasData[0], routes[e]});
            cpuExperts.erase(e);
        }
        // One transient route buffer per inference thread, not per model layer.
        thread_local std::vector<float> perRoute;
        perRoute.resize((size_t)n * topk * hidden);
        float *results = perRoute.data();
        const float *silu = GetBFloat16SiluLookup().data();
        // vector<bool> would pack independently written worker flags together.
        std::vector<int> gpuOk(devices.size(), 1);
        std::vector<std::thread> workers;
        workers.reserve(devices.size());
        auto joinWorkers = [&]() {
            for (auto &worker : workers) if (worker.joinable()) worker.join();
        };
        // Disjoint route slots are written concurrently; the final reduction
        // retains ascending expert-id order and performs only one BF16 cast.
        try {
            for (size_t i = 0; i < devices.size(); ++i) {
                if (gpuTasks[i].empty()) continue;
                workers.emplace_back([&, i]() {
                    try {
                        gpuOk[i] = FastllmCudaNaiveExpertPrefill(devices[i], (uint16_t *)input.cpuData,
                            scores, n, topk, hidden, inter, gpuTasks[i], silu, results);
                    } catch (...) { gpuOk[i] = 0; }
                });
            }
            if (!cpuExperts.empty()) DoNumasMergeMOEOnCPU(input, output, index, score,
                weights, biass, 0, weightsBatch, topk, cpuExperts, workspace,
                nullptr, 0, false, 128, false, results, true);
        } catch (...) { joinWorkers(); throw; }
        joinWorkers();
        if (std::find(gpuOk.begin(), gpuOk.end(), 0) != gpuOk.end()) return false;
        if (profileDetail) {
            printf("[Fastllm] NUMA MoE prefill layer=%d naive_fp8=1 cpu_experts=%zu", layer, cpuExperts.size());
            for (size_t i = 0; i < devices.size(); ++i) {
                size_t gpuRoutes = 0;
                for (const auto &task : gpuTasks[i]) gpuRoutes += task.routes.size();
                printf(" gpu%d_experts=%zu gpu%d_routes=%zu", devices[i], gpuTasks[i].size(), devices[i], gpuRoutes);
            }
            printf("\n");
            fflush(stdout);
        }
        std::vector<int> reduceOrder(n * topk);
        for (int row = 0; row < n; ++row) {
            auto first = reduceOrder.begin() + row * topk;
            std::iota(first, first + topk, row * topk);
            std::stable_sort(first, first + topk, [&](int a, int b) { return ids[a] < ids[b]; });
        }
        workspace.reduceOutput.resize((size_t)n * hidden);
        int threads = std::min(n, GetNumaConfig()->threads);
        std::vector<NaiveFP8ReduceRoutesOp> tasks(threads);
        auto *pool = GetHostMoePool();
        for (int t = 0; t < threads; ++t) {
            auto &task = tasks[t]; task.routes = results; task.order = reduceOrder.data();
            task.output = (uint16_t *)output.cpuData; task.scratch = workspace.reduceOutput.data();
            task.first = n * t / threads; task.last = n * (t + 1) / threads;
            task.hidden = hidden; task.topk = topk; pool->PushOp(t, &task);
        }
        for (int t = 0; t < threads; ++t) pool->Wait(t);
        return true;
    }
#endif

    void NumasMoeGroupedExpertsBatch(const float *input, float *output, int rows,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        int topk, int layer, const std::function<void()> *submitGpu, double *cpuElapsedUs) {
        HostMoePlacementScope placement(weights[2]);
        double cpuHostStart = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
        double cpuWorkUs = 0;
        auto &work = GetNumasMoeRuntimeWorkspace(layer % 2);
        auto &routes = work.activeExperts;
        auto &groups = work.groupedGemmExperts;
        routes.clear(); groups.clear();
        for (int r = 0; r < rows * topk; ++r)
            if (indices[r] >= 0 && gpuIndices[r] < 0) routes.push_back(r);
        if (routes.empty()) {
            if (cpuElapsedUs) *cpuElapsedUs = 0;
            if (submitGpu) (*submitGpu)();
            return;
        }
        std::stable_sort(routes.begin(), routes.end(),
            [&](int a, int b) { return indices[a] < indices[b]; });
        for (int i = 0; i < (int)routes.size(); ++i) {
            const int expert = indices[routes[i]] + 1;
            // Preserve decode's GEMM rounding for arbitrarily large request
            // batches. This is an inner math tile, not a scheduling cutoff.
            if (groups.empty() || groups.back().expert != expert || groups.back().rows == 31)
                groups.push_back({expert, i, 0});
            ++groups.back().rows;
        }
        const int hidden = weights[2]->dims[1], inter = weights[3]->dims[1];
        const int count = routes.size();
        const DataType gateAct = GetNumasLinearActDataType(weights[2], 1);
        const DataType downAct = GetNumasLinearActDataType(weights[3], 1);
        const size_t inputBytes = GetDataBytes(gateAct, 1, hidden);
        const size_t downBytes = GetDataBytes(downAct, 1, inter);
        work.realInput.resize(rows * inputBytes);
        work.expandInput.resize(count * inputBytes);
        work.gateUpOutput.resize((size_t)count * inter * 2);
        work.swigluOutput.resize((size_t)count * inter);
        work.downInput.resize(count * downBytes);
        work.downOutput.resize((size_t)count * hidden);
        auto *pool = GetHostMoePool();
        auto *config = GetNumaConfig();
        const auto interval = pool->curActivateThreadInterval;
        const int workers = interval.first == 0 && interval.second >= config->threads ? config->threads : 0;
        // Retain the single-token activation encoding. Group only the rows
        // owned by the CPU, including repeated experts and sparse GPU masks.
        RunMultiThreadConvertFromFloat32(work.realInput.data(), gateAct, input, rows, hidden, pool);
        for (int i = 0; i < count; ++i)
            std::memcpy(work.expandInput.data() + i * inputBytes,
                work.realInput.data() + (routes[i] / topk) * inputBytes, inputBytes);
        work.hybridDecodeQueues.resize(config->numaCnt);
        work.hybridDecodeWorkers.resize(config->threads);
        for (int node = 0; node < config->numaCnt; ++node) {
            auto &owned = work.hybridDecodeQueues[node];
            if (!owned) owned = std::make_unique<NumasMoeHybridDecodeQueue>();
            auto &q = *owned;
            q.weights = weights; q.groups = &groups;
            q.scoredExact = false; q.rotated = false;
            q.input = work.expandInput.data(); q.inputType = gateAct; q.inputBytes = inputBytes;
            q.downInput = work.downInput.data(); q.downType = downAct; q.downBytes = downBytes;
            q.gateUp = work.gateUpOutput.data(); q.swiglu = work.swigluOutput.data();
            q.output = work.downOutput.data();
            q.hidden = hidden; q.inter = inter; q.node = node; q.nodes = config->numaCnt;
            for (const auto &worker : config->numaToCpuDict[node])
                work.hybridDecodeWorkers[worker.first].queue = &q;
        }
        for (int phase = 0; phase < 2; ++phase) {
            for (int node = 0; node < config->numaCnt; ++node) {
                auto &q = *work.hybridDecodeQueues[node];
                q.phase = phase;
                q.units = groups.size() * (phase == 0 ? 2 * inter : hidden) / config->numaCnt / 4;
                q.tasks = workers ? std::min(q.units, 3 * (int)config->numaToCpuDict[node].size()) : 1;
                q.next.store(0, std::memory_order_relaxed);
            }
            const double start = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
            if (cpuElapsedUs) cpuWorkUs += start - cpuHostStart;
            for (int t = 0; t < workers; ++t) {
                auto &worker = work.hybridDecodeWorkers[t];
                worker.measureTime = cpuElapsedUs != nullptr;
                pool->PushOp(t, &worker);
            }
            if (!workers) {
                // A restricted pool can exclude workers that own weight shards.
                for (int node = 0; node < config->numaCnt; ++node)
                    work.hybridDecodeQueues[node]->RunBatch(0);
            }
            double completed = cpuElapsedUs && !workers ? NumasProfileNowMs() * 1000 : start;
            try {
                // Start PCIe/GPU work while all grouped CPU gate/up jobs run.
                if (phase == 0 && submitGpu) (*submitGpu)();
            } catch (...) {
                for (int t = 0; t < workers; ++t) pool->Wait(t);
                throw;
            }
            for (int t = 0; t < workers; ++t) pool->Wait(t);
            if (cpuElapsedUs) {
                // Match single-row timing: count worker completion, excluding
                // a slower GPU submission callback or host-side wait tail.
                for (int t = 0; t < workers; ++t)
                    completed = std::max(completed, work.hybridDecodeWorkers[t].completedUs);
                cpuWorkUs += completed - start;
                cpuHostStart = NumasProfileNowMs() * 1000;
            }
            if (phase == 0)
                ConvertFromFloat32(work.downInput.data(), downAct, work.swigluOutput.data(), count, inter);
        }
        for (int i = 0; i < count; ++i)
            std::memcpy(output + (size_t)routes[i] * hidden,
                work.downOutput.data() + (size_t)i * hidden, hidden * sizeof(float));
        if (cpuElapsedUs) *cpuElapsedUs = cpuWorkUs + NumasProfileNowMs() * 1000 - cpuHostStart;
    }

    static void NumasMoeDecodeExpertsBatchImpl(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> *submitGpu, double *cpuElapsedUs = nullptr) {
        HostMoePlacementScope placement(weights[2]);
        if (cpuElapsedUs) *cpuElapsedUs = 0;
        const int hidden = weights[2]->dims[1];
        const auto type = weights[2]->dataType;
        if (rows > 1 && type == weights[3]->dataType &&
            (type == DATA_GGUF_FORMAT || type == FLOAT16 || type == BFLOAT16)) {
            NumasMoeGroupedExpertsBatch(input, output, rows, weights, indices, gpuIndices,
                                    topk, layer, submitGpu, cpuElapsedUs);
            return;
        }
        // The host queue is independent of the prepared CUDA adapter's
        // capacity and ISA requirements. GEMM selects its own SIMD fallback.
        if (rows <= 1 ||
            !IsNumasGroupedNVFP4Weight(weights[2]) ||
            !IsNumasGroupedNVFP4Weight(weights[3])) {
            int overlapRow = -1;
            if (submitGpu) {
                for (int r = 0; r < rows * topk; ++r)
                    if (indices[r] >= 0 && gpuIndices[r] < 0) { overlapRow = r / topk; break; }
                if (overlapRow < 0) (*submitGpu)();
                else {
                    double elapsed = 0;
                    NumasMoeDecodeExpertsImpl(input + size_t(overlapRow) * hidden,
                        output + size_t(overlapRow) * topk * hidden, weights,
                        indices + overlapRow * topk, gpuIndices + overlapRow * topk,
                        topk, layer, nullptr, 0, *submitGpu, 32, cpuElapsedUs ? &elapsed : nullptr);
                    if (cpuElapsedUs) *cpuElapsedUs += elapsed;
                }
            }
            for (int row = 0; row < rows; ++row) {
                if (row == overlapRow) continue;
                double elapsed = 0;
                NumasMoeDecodeExpertsImpl(input + size_t(row) * hidden,
                    output + size_t(row) * topk * hidden, weights,
                    indices + row * topk, gpuIndices + row * topk, topk, layer,
                    nullptr, 0, {}, 32, cpuElapsedUs ? &elapsed : nullptr);
                if (cpuElapsedUs) *cpuElapsedUs += elapsed;
            }
            return;
        }
        if (submitGpu) (*submitGpu)();
        const double start = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
        std::unordered_set<int> cpuExperts;
        for (int r = 0; r < rows * topk; ++r)
            if (indices[r] >= 0 && gpuIndices[r] < 0) cpuExperts.insert(indices[r] + 1);
        if (cpuExperts.empty()) return;
        Data x(FLOAT32, {rows, hidden}, DataDevice::CPU, (void *)input);
        Data ids(INT32, {rows, topk}, DataDevice::CPU, (void *)indices);
        Data routes(FLOAT32, {rows, topk}, DataDevice::CPU, (void *)scores);
        Data result(FLOAT32, {rows, hidden}, DataDevice::CPU, output);
        DoNumasMergeMOEOnCPU(x, result, ids, routes, weights, nullptr, 1.0f,
            weightsBatch, topk, cpuExperts, GetNumasMoeRuntimeWorkspace(layer % 2),
            nullptr, 0.0f, false, 128, false, output);
        if (cpuElapsedUs) *cpuElapsedUs = NumasProfileNowMs() * 1000 - start;
    }

    void NumasMoeDecodeExpertsBatch(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer) {
        NumasMoeDecodeExpertsBatchImpl(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, nullptr);
    }

    void NumasMoeDecodeExpertsBatchWithOverlap(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu) {
        NumasMoeDecodeExpertsBatchImpl(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, submitGpu ? &submitGpu : nullptr);
    }

    void NumasMoeDecodeExpertsBatchWithOverlap(const float *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu, double *cpuElapsedUs) {
        NumasMoeDecodeExpertsBatchImpl(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, submitGpu ? &submitGpu : nullptr, cpuElapsedUs);
    }

    // Group scored packed-weight routes without changing the single-row
    // activation, dot products, SwiGLU/score rounding or BF16 boundaries.
    // Each phase is dispatched once for all rows, with weight tiles shared
    // by routes to the same expert.
    static void NumasMoePackedVerifyBatchExact(const uint16_t *input, float *output, int rows,
        Data **weights, const int32_t *indices, const int32_t *gpuIndices,
        const float *scores, int topk, int layer, float swigluLimit,
        int activationQuantBlock, const std::function<void()> &submitted, double *cpuElapsedUs,
        const float *canonicalInput = nullptr) {
        const bool canonical = canonicalInput != nullptr;
        const bool rotated = weights[2]->dataType == EXL3;
        HostMoePlacementScope placement(canonical || weights[2]->hostMoeUnbound);
        double hostStart = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0, workUs = 0;
        auto &work = GetNumasMoeRuntimeWorkspace(layer % 2);
        auto &routes = work.activeExperts;
        auto &groups = work.groupedGemmExperts;
        auto &experts = work.selectedExperts;
        routes.clear(); groups.clear(); experts.clear();
        for (int r = 0; r < rows * topk; ++r) if (!gpuIndices || gpuIndices[r] < 0) routes.push_back(r);
        if (routes.empty()) { if (submitted) submitted(); return; }
        std::stable_sort(routes.begin(), routes.end(), [&](int a, int b) { return indices[a] < indices[b]; });
        for (int i = 0; i < (int)routes.size(); ++i) {
            const int expert = indices[routes[i]] + 1;
            if (groups.empty() || groups.back().expert != expert) groups.push_back({expert, i, 0});
            ++groups.back().rows;
            experts.emplace_back(expert, scores[routes[i]]);
        }
        const int hidden = weights[2]->dims[1], inter = weights[3]->dims[1], count = routes.size();
        const DataType gateAct = canonical ? weights[2]->GetLinearActDataType(1) : GetNumasLinearActDataType(weights[2], 1);
        const DataType downAct = canonical ? weights[3]->GetLinearActDataType(1) : GetNumasLinearActDataType(weights[3], 1);
        const size_t inputBytes = GetDataBytes(gateAct, 1, hidden), downBytes = GetDataBytes(downAct, 1, inter);
        auto *pool = GetHostMoePool(); auto *config = GetNumaConfig();
        // A temporarily restricted pool can have fewer active workers than
        // stored NUMA shards. Visit every shard serially in that case.
        NumaConfig serialConfig;
        if (config->threads == 0) {
            serialConfig.numaCnt = config->numaCnt;
            serialConfig.threads = config->numaCnt;
            serialConfig.numaToCpuDict.resize(config->numaCnt);
            for (int node = 0; node < config->numaCnt; ++node)
                serialConfig.numaToCpuDict[node].push_back({node, -1});
            config = &serialConfig;
        }
        auto &context = work.decodeContext;
        context.canonical = canonical; context.rotated = rotated;
        context.inputRowBytes = 0; context.transform = 0;
        struct ResetContext {
            NumasMoeDecodeContext &c;
            ~ResetContext() { c.canonical = c.rotated = false; c.inputRowBytes = 0; c.transform = 0; }
        } reset{context};
        const bool batchInput = activationQuantBlock == 32 &&
            gateAct >= DATA_GGUF_FORMAT && gateAct < DATA_GGUF_FORMAT_END;
        work.inputFloat32.resize(size_t(batchInput ? rows : 1) * hidden);
        work.realInput.resize(rows * inputBytes);
        work.gateUpOutput.resize((size_t)count * 2 * inter);
        work.swigluOutput.resize((size_t)count * inter);
        work.downInput.resize(count * downBytes);
        if (rotated) work.expandInput.resize(size_t(count) * 2 * hidden * sizeof(float));
        for (int row = 0; row < rows; ++row) {
            auto *values = work.inputFloat32.data() + (batchInput ? size_t(row) * hidden : 0);
            for (int c = 0; c < hidden; ++c)
                values[c] = canonical ? RoundFloat32ToBFloat16RNE(canonicalInput[(size_t)row * hidden + c]) :
                    BFloat16BitsToFloat32(input[(size_t)row * hidden + c]);
            if (batchInput) continue;
            if (!rotated && activationQuantBlock == 32)
                QuantizeNumasV41Input(work.realInput.data() + row * inputBytes, gateAct, 1, hidden,
                    reinterpret_cast<const uint8_t *>(values), FLOAT32);
            else
                RunMultiThreadConvertFromFloat32(work.realInput.data() + row * inputBytes,
                    gateAct, values, 1, hidden, pool);
        }
        // Reuse the existing per-row workers once for the entire batch.
        // Quantization boundaries and rounding stay identical to decode;
        // calling with one row at a time had disabled all parallelism here.
        if (batchInput)
            QuantizeNumasV41Input(work.realInput.data(), gateAct, rows, hidden,
                reinterpret_cast<const uint8_t *>(work.inputFloat32.data()), FLOAT32);
        work.hybridDecodeQueues.resize(config->numaCnt);
        work.hybridDecodeWorkers.resize(config->threads);
        for (int node = 0; node < config->numaCnt; ++node) {
            auto &owned = work.hybridDecodeQueues[node];
            if (!owned) owned = std::make_unique<NumasMoeHybridDecodeQueue>();
            auto &q = *owned;
            q.weights = weights; q.groups = &groups; q.routes = &routes; q.scoredExact = true; q.topk = topk;
            q.canonical = canonical; q.rotated = rotated;
            q.rotatedInput = reinterpret_cast<float *>(work.expandInput.data());
            q.input = work.realInput.data(); q.inputType = gateAct; q.inputBytes = inputBytes;
            q.downInput = work.downInput.data(); q.downType = downAct; q.downBytes = downBytes;
            q.gateUp = work.gateUpOutput.data(); q.swiglu = work.swigluOutput.data(); q.output = output;
            q.hidden = hidden; q.inter = inter; q.node = node; q.nodes = config->numaCnt;
            for (const auto &worker : config->numaToCpuDict[node]) work.hybridDecodeWorkers[worker.first].queue = &q;
        }
        auto runWorkers = [&](auto &workers, bool gate) {
            const double start = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
            if (cpuElapsedUs) workUs += start - hostStart;
            const auto interval = pool->curActivateThreadInterval;
            const bool serial = interval.first != 0 || interval.second < config->threads;
            for (auto &worker : workers) worker.measureTime = cpuElapsedUs != nullptr;
            for (int t = 0; t < config->threads; ++t) {
                if (serial) workers[t].Run();
                else pool->PushOp(t, &workers[t]);
            }
            try { if (gate && submitted) submitted(); }
            catch (...) { if (!serial) for (int t = 0; t < config->threads; ++t) pool->Wait(t); throw; }
            if (!serial) for (int t = 0; t < config->threads; ++t) pool->Wait(t);
            if (cpuElapsedUs) {
                double completed = start;
                for (const auto &worker : workers) completed = std::max(completed, worker.completedUs);
                workUs += completed - start;
                hostStart = NumasProfileNowMs() * 1000;
            }
        };
        context.weights = weights; context.experts = &experts;
        context.gateUp = work.gateUpOutput.data(); context.swiglu = work.swigluOutput.data();
        context.downInput = work.downInput.data(); context.downType = downAct;
        context.interDim = inter; context.downRowBytes = downBytes;
        if (rotated) {
            context.input = work.realInput.data(); context.inputRowBytes = inputBytes; context.inputTopK = topk;
            context.inputDim = hidden; context.outputDim = hidden; context.totalWorkers = config->threads;
            context.outputRoutes = &routes; context.downOutput = output;
            context.rotatedInput = reinterpret_cast<float *>(work.expandInput.data());
            work.rowWorkers.resize(config->threads);
            for (int t = 0; t < config->threads; ++t) {
                work.rowWorkers[t].context = &context; work.rowWorkers[t].globalWorker = t;
            }
            context.transform = -1; runWorkers(work.rowWorkers, false); context.transform = 0;
        }
        for (int phase = 0; phase < 2; ++phase) {
            for (auto &owned : work.hybridDecodeQueues) {
                auto &q = *owned; q.phase = phase;
                q.units = groups.size() * (phase == 0 ? 2 * inter : hidden) / config->numaCnt / (rotated ? 16 : 4);
                q.tasks = std::min(q.units, 3 * (int)config->numaToCpuDict[q.node].size());
                q.next.store(0, std::memory_order_relaxed);
            }
            runWorkers(work.hybridDecodeWorkers, phase == 0);
            if (phase == 0) {
                const int prepareBlock = rotated ? 128 : DeepSeekV4QuantizedPrepareBlock(downAct, inter, activationQuantBlock);
                const bool floating = downAct == FLOAT32 || downAct == FLOAT16 || downAct == BFLOAT16;
                if (prepareBlock || (floating && inter % activationQuantBlock == 0)) {
                    work.scoredPrepareWorkers.resize(config->threads);
                    for (int t = 0; t < config->threads; ++t) {
                        auto &worker = work.scoredPrepareWorkers[t];
                        worker.context = &context; worker.worker = t; worker.workers = config->threads;
                        worker.block = prepareBlock ? prepareBlock : activationQuantBlock;
                        worker.activationQuantBlock = activationQuantBlock; worker.swigluLimit = swigluLimit;
                    }
                    runWorkers(work.scoredPrepareWorkers, false);
                } else {
                    for (int i = 0; i < count; ++i)
                        PrepareDeepSeekV4DownInput(work.gateUpOutput.data() + (size_t)i * inter * 2,
                            work.swigluOutput.data() + (size_t)i * inter, work.downInput.data() + i * downBytes,
                            downAct, *weights[2 * experts[i].first + 1], inter, true, experts[i].second,
                            swigluLimit, activationQuantBlock, false);
                }
            }
        }
        if (rotated) {
            context.transform = 1; runWorkers(work.rowWorkers, false); context.transform = 0;
        }
        if (cpuElapsedUs) *cpuElapsedUs += workUs + NumasProfileNowMs() * 1000 - hostStart;
    }

    bool HostMoeCanonicalV41Batch(const float *input, float *output, int rows,
            Data **weights, int weightsBatch, const int32_t *indices,
            const float *scores, float swigluLimit) {
        if (!input || !output || !scores ||
            !ValidateCanonicalV41Experts(weights, weightsBatch, indices, rows)) return false;
        NumasMoePackedVerifyBatchExact(nullptr, output, rows, weights, indices, nullptr,
            scores, 1, 0, swigluLimit, 32, {}, nullptr, input);
        return true;
    }

    void NumasMoeVerifyExperts(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute) {
        NumasMoeVerifyExperts(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, swigluLimit, perRoute, 32);
    }

    void NumasMoeVerifyExperts(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock) {
        NumasMoeVerifyExpertsWithOverlap(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, swigluLimit, perRoute, activationQuantBlock, {});
    }

    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu) {
        NumasMoeVerifyExpertsWithOverlap(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, swigluLimit, perRoute,
            activationQuantBlock, submitGpu, nullptr);
    }

    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu, double *cpuElapsedUs) {
        const bool decodeCompatible = perRoute && rows > 0 &&
            (weights[2]->dataType == DATA_GGUF_FORMAT || weights[2]->dataType == EXL3) &&
            CanRunNumasMoeDecodeExperts(weights, weightsBatch);
        NumasMoeVerifyExpertsWithOverlap(input, output, rows, weights, weightsBatch,
            indices, gpuIndices, scores, topk, layer, swigluLimit, perRoute,
            activationQuantBlock, submitGpu, cpuElapsedUs, decodeCompatible);
    }

    void NumasMoeVerifyExpertsWithOverlap(const uint16_t *input, void *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        float swigluLimit, bool perRoute, int activationQuantBlock,
        const std::function<void()> &submitGpu, double *cpuElapsedUs,
        bool decodeCompatible) {
        HostMoePlacementScope placement(weights[2]);
        AssertInFastLLM(activationQuantBlock == 32 || activationQuantBlock == 128,
                        "Scored NUMA MoE requires activation block 32 or 128.\n");
        if (cpuElapsedUs) *cpuElapsedUs = 0;
        const int hidden = weights[2]->dims[1];
        // Packed-weight batches retain decode's numerical boundaries. Route all
        // supported batch sizes through one expert-grouped dispatch; tile sizes
        // belong to the math kernels, not to scheduling eligibility.
        // Submit once after the first gate/up dispatch, including the all-GPU case.
        if (perRoute && rows > 0 &&
            (weights[2]->dataType == DATA_GGUF_FORMAT || weights[2]->dataType == EXL3) &&
            decodeCompatible) {
            auto runCpu = [&](const std::function<void()> &firstGateSubmitted) {
                HostMoePlacementScope placement(weights[2]);
                if (rows > 1 &&
                    (weights[2]->dataType == EXL3 || GetCPUInstructInfo()->hasAVX2)) {
                    NumasMoePackedVerifyBatchExact(input, static_cast<float *>(output), rows,
                        weights, indices, gpuIndices, scores, topk, layer, swigluLimit,
                        activationQuantBlock, firstGateSubmitted, cpuElapsedUs);
                    return;
                }
                auto &rowInput = GetNumasMoeRuntimeWorkspace(layer % 2).inputFloat32;
                rowInput.resize(hidden);
                bool submitted = false;
                const std::function<void()> noSubmit;
                for (int row = 0; row < rows; ++row) {
                    const auto *owners = gpuIndices + row * topk;
                    if (std::none_of(owners, owners + topk, [](int owner) { return owner < 0; })) continue;
                    const double start = cpuElapsedUs ? NumasProfileNowMs() * 1000 : 0;
                    for (int c = 0; c < hidden; ++c)
                        rowInput[c] = BFloat16BitsToFloat32(input[size_t(row) * hidden + c]);
                    if (cpuElapsedUs) *cpuElapsedUs += NumasProfileNowMs() * 1000 - start;
                    double elapsed = 0;
                    NumasMoeDecodeExpertsImpl(rowInput.data(),
                        static_cast<float *>(output) + size_t(row) * topk * hidden,
                        weights, indices + row * topk, owners, topk, layer,
                        scores + row * topk, swigluLimit, submitted ? noSubmit : firstGateSubmitted,
                        activationQuantBlock, cpuElapsedUs ? &elapsed : nullptr);
                    if (cpuElapsedUs) *cpuElapsedUs += elapsed;
                    submitted = true;
                }
                if (!submitted && firstGateSubmitted) firstGateSubmitted();
            };
            if (rows > 1 && submitGpu &&
                std::any_of(gpuIndices, gpuIndices + rows * topk,
                    [](int owner) { return owner < 0; })) {
                // Keep CUDA submission on the caller's per-thread stream.
                // A separate coordinator drives the CPU batch, so completion
                // of gate/up can immediately release activation/down work
                // while the caller is still submitting GPU experts.
                static thread_local PersistentWorkerGroup coordinator;
                std::atomic<bool> started{false}, failed{false};
                std::vector<std::exception_ptr> errors(2);
                coordinator.RunWithCaller({0, 1}, [&](int rank) {
                    if (rank == 1) {
                        try {
                            runCpu([&] { started.store(true, std::memory_order_release); });
                        } catch (...) {
                            failed.store(true, std::memory_order_relaxed);
                            started.store(true, std::memory_order_release);
                            throw;
                        }
                    } else {
                        while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
                        if (!failed.load(std::memory_order_relaxed)) submitGpu();
                    }
                }, errors);
                // RunWithCaller drains the CPU coordinator on either error;
                // borrowed buffers and the layer workspace are safe to reuse.
                for (const auto &error : errors) if (error) std::rethrow_exception(error);
            } else {
                runCpu(submitGpu);
            }
            return;
        }
        Data x(DataType::BFLOAT16, {rows, hidden}, DataDevice::CPU, (void*)input);
        Data ids(DataType::INT32, {rows, topk}, DataDevice::CPU, (void*)indices);
        Data routes(DataType::FLOAT32, {rows, topk}, DataDevice::CPU, (void*)scores);
        Data result(perRoute ? DataType::FLOAT32 : DataType::BFLOAT16,
                    {rows, hidden}, DataDevice::CPU, output);
        std::unordered_set<int> cpuExperts;
        for (int r = 0; r < rows * topk; ++r)
            if (indices[r] >= 0 && gpuIndices[r] < 0) cpuExperts.insert(indices[r] + 1);
        if (cpuExperts.empty()) {
            if (submitGpu) submitGpu();
            return;
        }
        DoNumasMergeMOEOnCPU(x, result, ids, routes, weights, nullptr, 1.0f,
            weightsBatch, topk, cpuExperts, GetNumasMoeRuntimeWorkspace(layer % 2),
            nullptr, swigluLimit, true, activationQuantBlock, false,
            perRoute ? (float*)output : nullptr, false, submitGpu ? &submitGpu : nullptr);
    }

    void NumasMoeBF16Experts(const uint16_t *input, float *output, int rows,
        Data **weights, int weightsBatch, const int32_t *indices,
        const int32_t *gpuIndices, const float *scores, int topk, int layer,
        const std::function<void()> &submitGpu) {
        const int hidden = weights[2]->dims[1];
        Data x(BFLOAT16, {rows, hidden}, DataDevice::CPU, (void *)input);
        Data ids(INT32, {rows, topk}, DataDevice::CPU, (void *)indices);
        Data routes(FLOAT32, {rows, topk}, DataDevice::CPU, (void *)scores);
        Data result(FLOAT32, {rows, hidden}, DataDevice::CPU, output);
        std::unordered_set<int> cpuExperts;
        for (int r = 0; r < rows * topk; ++r) {
            AssertInFastLLM(indices[r] >= 0 && indices[r] < weightsBatch / 2 - 1,
                           "invalid BF16 MoE expert id");
            if (gpuIndices[r] < 0) cpuExperts.insert(indices[r] + 1);
        }
        for (int e : cpuExperts)
            AssertInFastLLM(weights[e * 2]->dataType == BFLOAT16 &&
                           weights[e * 2 + 1]->dataType == BFLOAT16,
                           "BF16 MoE requires native BF16 expert weights");
        if (cpuExperts.empty()) { if (submitGpu) submitGpu(); return; }
        DoNumasMergeMOEOnCPU(x, result, ids, routes, weights, nullptr, 1.f,
            weightsBatch, topk, cpuExperts, GetNumasMoeRuntimeWorkspace(layer % 2),
            nullptr, 0.f, false, 128, false, output, false,
            submitGpu ? &submitGpu : nullptr, true);
    }

    struct NumasFusedMoeLayerWeights {
        Data *gateSource = nullptr;
        Data *upSource = nullptr;
        Data *downSource = nullptr;
        int experts = 0;
        int inter = 0;
        int hidden = 0;
        DataType gateType = DataType::FLOAT32;
        DataType downType = DataType::FLOAT32;
        std::vector<std::unique_ptr<Data> > ownedWeights;
        std::vector<Data*> weights;
        std::vector<Data*> biass;

        bool IsReadyFor(Data &gate, Data &up, Data &down) const {
            return gateSource == &gate && upSource == &up && downSource == &down &&
                   experts > 0 && inter > 0 && hidden > 0 &&
                   gate.dims.size() == 3 && up.dims.size() == 3 && down.dims.size() == 3 &&
                   gate.dims[0] == experts && gate.dims[1] == inter && gate.dims[2] == hidden &&
                   up.dims[0] == experts && up.dims[1] == inter && up.dims[2] == hidden &&
                   down.dims[0] == experts && down.dims[1] == hidden && down.dims[2] == inter &&
                   gate.dataType == gateType && up.dataType == gateType && down.dataType == downType &&
                   weights.size() == (size_t)(experts + 1) * 2;
        }
    };

    static std::unordered_map<int, NumasFusedMoeLayerWeights> fastllmNumasFusedMoeWeightsPerLayer;

    static void CopyNumasFusedLinearMeta(Data &dst, const Data &src, const std::string &name) {
        dst.name = name;
        dst.weightType = WeightType::LINEAR;
        dst.isModelWeight = true;
        dst.blockK = src.blockK;
        dst.blockM = src.blockM;
        dst.group = src.group;
        dst.groupCnt = src.groupCnt;
        dst.perChannelAxis = src.perChannelAxis;
        dst.tpLinearType = src.tpLinearType;
        dst.tpPackType = src.tpPackType;
    }

    static void EnsureNumasFusedWeightCpuData(Data &weight, const char *name) {
        if (weight.cpuData != nullptr) {
            return;
        }
#ifdef USE_CUDA
        if (weight.cudaData != nullptr) {
            weight.ToDevice(DataDevice::CPU);
            if (weight.cpuData != nullptr) {
                return;
            }
        }
#endif
        ErrorInFastLLM(std::string("NumasFusedMOE: fused weight ") + name + " has no CPU data.\n");
    }

    static void AppendNumasFusedFp8Scales(Data &dst, const Data &src,
                                          int expert, int srcRowStart, int rows) {
        if (src.dataType != DataType::FP8_E4M3) {
            return;
        }
        AssertInFastLLM(src.dims.size() == 3 && src.blockK > 0 && src.blockM > 0 &&
                        !src.scales.empty(),
                        "NumasFusedMOE FP8 source scales are missing.\n");
        int rowsPerExpert = src.dims[1];
        int cols = src.dims[2];
        int scaleCols = (cols - 1) / src.blockM + 1;
        int scaleRowsPerExpert = (rowsPerExpert - 1) / src.blockK + 1;
        int scaleRowStart = srcRowStart / src.blockK;
        int scaleRows = (rows - 1) / src.blockK + 1;
        size_t srcOffset = ((size_t)expert * scaleRowsPerExpert + scaleRowStart) * scaleCols;
        size_t count = (size_t)scaleRows * scaleCols;
        AssertInFastLLM(expert >= 0 && expert < src.dims[0] &&
                        srcRowStart >= 0 && rows > 0 && srcRowStart + rows <= rowsPerExpert &&
                        srcRowStart % src.blockK == 0 &&
                        srcOffset + count <= src.scales.size(),
                        "NumasFusedMOE FP8 scale slice is out of bounds.\n");
        dst.scales.insert(dst.scales.end(),
                          src.scales.begin() + srcOffset,
                          src.scales.begin() + srcOffset + count);
    }

    static void CopyNumasFusedRows(Data &dst, int dstRowStart,
                                   Data &src, int expert, int srcRowStart, int rows) {
        AssertInFastLLM(src.dims.size() == 3 && dst.dims.size() == 2,
                        "NumasFusedMOE row copy expects 3D source and 2D destination.\n");
        int rowsPerExpert = src.dims[1];
        int cols = src.dims[2];
        AssertInFastLLM(dst.dims[1] == cols &&
                        expert >= 0 && expert < src.dims[0] &&
                        srcRowStart >= 0 && rows > 0 && srcRowStart + rows <= rowsPerExpert &&
                        dstRowStart >= 0 && dstRowStart + rows <= dst.dims[0],
                        "NumasFusedMOE row copy shape mismatch.\n");
        EnsureNumasFusedWeightCpuData(src, src.name.c_str());
        size_t bytesPerRow = GetDataBytes(src.dataType, 1, cols);
        memcpy(dst.cpuData + (size_t)dstRowStart * bytesPerRow,
               src.cpuData + ((size_t)expert * rowsPerExpert + srcRowStart) * bytesPerRow,
               (size_t)rows * bytesPerRow);
    }

    static NumasFusedMoeLayerWeights &GetNumasFusedMoeLayerWeights(
        int layer, Data &gate, Data &up, Data &down
    ) {
        AssertInFastLLM(gate.dims.size() == 3 && up.dims.size() == 3 && down.dims.size() == 3,
                        "NumasFusedMOE expects 3D fused weights.\n");
        int experts = gate.dims[0];
        int inter = gate.dims[1];
        int hidden = gate.dims[2];
        AssertInFastLLM(experts > 0 && inter > 0 && hidden > 0 &&
                        up.dims[0] == experts && up.dims[1] == inter && up.dims[2] == hidden &&
                        down.dims[0] == experts && down.dims[1] == hidden && down.dims[2] == inter &&
                        gate.dataType == up.dataType,
                        "NumasFusedMOE fused weight shapes mismatch.\n");

        auto &cache = fastllmNumasFusedMoeWeightsPerLayer[layer];
        if (cache.IsReadyFor(gate, up, down)) {
            return cache;
        }

        cache = NumasFusedMoeLayerWeights();
        cache.gateSource = &gate;
        cache.upSource = &up;
        cache.downSource = &down;
        cache.experts = experts;
        cache.inter = inter;
        cache.hidden = hidden;
        cache.gateType = gate.dataType;
        cache.downType = down.dataType;
        cache.weights.assign((size_t)(experts + 1) * 2, nullptr);
        cache.biass.assign((size_t)(experts + 1) * 2, nullptr);
        cache.ownedWeights.reserve((size_t)experts * 2);

        for (int expert = 0; expert < experts; expert++) {
            std::unique_ptr<Data> gateup(new Data(gate.dataType, {inter * 2, hidden}));
            CopyNumasFusedLinearMeta(*gateup, gate, gate.name + ".numas.gateup." + std::to_string(expert));
            gateup->tpLinearType = TP_LINEAR_ROW;
            gateup->tpPackType = TP_PACK_GATEUP;
            gateup->Allocate(false);
            gateup->scales.clear();
            CopyNumasFusedRows(*gateup, 0, gate, expert, 0, inter);
            CopyNumasFusedRows(*gateup, inter, up, expert, 0, inter);
            AppendNumasFusedFp8Scales(*gateup, gate, expert, 0, inter);
            AppendNumasFusedFp8Scales(*gateup, up, expert, 0, inter);
            RegisterNumas(gateup.get(), "linearSwiglu");

            std::unique_ptr<Data> downWeight(new Data(down.dataType, {hidden, inter}));
            CopyNumasFusedLinearMeta(*downWeight, down, down.name + ".numas.down." + std::to_string(expert));
            downWeight->tpLinearType = TP_LINEAR_COLUMN;
            downWeight->Allocate(false);
            downWeight->scales.clear();
            CopyNumasFusedRows(*downWeight, 0, down, expert, 0, hidden);
            AppendNumasFusedFp8Scales(*downWeight, down, expert, 0, hidden);
            RegisterNumas(downWeight.get(), "linearColumn");

            cache.weights[(expert + 1) * 2] = gateup.get();
            cache.weights[(expert + 1) * 2 + 1] = downWeight.get();
            cache.ownedWeights.push_back(std::move(gateup));
            cache.ownedWeights.push_back(std::move(downWeight));
        }

        return cache;
    }

    bool NumasFusedMOE::CanRun(const std::string &opType, const DataDict &datas,
                               const FloatDict &floatParams, const IntDict &intParams) {
        auto gateIt = datas.find("gate");
        auto upIt = datas.find("up");
        auto downIt = datas.find("down");
        if (gateIt == datas.end() || upIt == datas.end() || downIt == datas.end()) {
            return false;
        }
        Data *gate = gateIt->second;
        Data *up = upIt->second;
        Data *down = downIt->second;
        return gate != nullptr && up != nullptr && down != nullptr &&
               gate->dims.size() == 3 && up->dims.size() == 3 && down->dims.size() == 3 &&
               gate->dataType == up->dataType &&
               (gate->dataType == DataType::FP8_E4M3 ||
                gate->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                gate->dataType == DataType::FP8_E4M3_PERCHANNEL ||
                gate->dataType == DataType::FLOAT32 ||
                gate->dataType == DataType::FLOAT16 ||
                gate->dataType == DataType::BFLOAT16) &&
               (down->dataType == gate->dataType ||
                down->dataType == DataType::FP8_E4M3 ||
                down->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                down->dataType == DataType::FP8_E4M3_PERCHANNEL ||
                down->dataType == DataType::FLOAT32 ||
                down->dataType == DataType::FLOAT16 ||
                down->dataType == DataType::BFLOAT16);
    }

    void NumasFusedMOE::Reshape(const std::string &opType, const DataDict &datas,
                                const FloatDict &floatParams, const IntDict &intParams) {
        Data &input = *(datas.find("input")->second);
        Data &index = *(datas.find("index")->second);
        Data &gate = *(datas.find("gate")->second);
        Data &w1 = *(datas.find("w1")->second);
        Data &output = *(datas.find("output")->second);
        output.dataType = input.dataType;
        output.Resize(input.dims);
        if (index.dims.size() >= 2 && gate.dims.size() == 3) {
            w1.dataType = input.dataType;
            w1.Resize({(int)index.Count(0), gate.dims[1]});
        }
    }

    void NumasFusedMOE::Run(const std::string &opType, const DataDict &datas,
                            const FloatDict &floatParams, const IntDict &intParams) {
        MoeGateType gateType = intParams.find("gateType") != intParams.end() ?
            (MoeGateType)intParams.find("gateType")->second : MoeGateSwiglu;
        if (gateType != MoeGateSwiglu) {
            ErrorInFastLLM("NumasFusedMOE only supports swiglu gate type.\n");
        }
        float swigluLimit = floatParams.find("swigluLimit") != floatParams.end() ?
            floatParams.find("swigluLimit")->second : 0.0f;
        if (swigluLimit != 0.0f) {
            ErrorInFastLLM("NumasFusedMOE does not support non-zero swigluLimit.\n");
        }

        Data &rawInput = *(datas.find("input")->second);
        Data cpuInput;
        Data &input = *GetCpuTensor(rawInput, cpuInput, "input");
        Data &rawIndex = *(datas.find("index")->second);
        Data &rawScore = *(datas.find("score")->second);
        Data cpuIndex, cpuScore;
        Data &index = *GetCpuTensor(rawIndex, cpuIndex, "index");
        Data &score = *GetCpuTensor(rawScore, cpuScore, "score");
        Data &gate = *(datas.find("gate")->second);
        Data &up = *(datas.find("up")->second);
        Data &down = *(datas.find("down")->second);
        Data &output = *(datas.find("output")->second);

        int layer = intParams.find("layer") != intParams.end() ? intParams.find("layer")->second : 0;
        auto &layerWeights = GetNumasFusedMoeLayerWeights(layer, gate, up, down);
        FastllmMoeDataManagerNumas &manager =
            GetNumasMoeRuntimeWorkspace(layer % 2);

        output.dataType = input.dataType;
        output.expansionDims.clear();
        output.Resize(input.dims);
        output.Allocate();

        int topk = index.dims.size() >= 2 ? index.dims[1] : 1;
        std::unordered_set<int> cpuExperts;
        for (int expert = 1; expert <= layerWeights.experts; expert++) {
            cpuExperts.insert(expert);
        }
        DoNumasMergeMOEOnCPU(
            input, output, index, score,
            layerWeights.weights.data(), layerWeights.biass.data(),
            1.0f, (int)layerWeights.weights.size(), topk,
            cpuExperts, manager, nullptr
        );
    }

    // Keep gate and down projections in the model's block-32 E4M3 arithmetic.
    // Each worker owns the same output channels for every routed expert.
    struct Mxfp4DecodeWorker : MultiThreadBaseOp {
        Data **weights;
        const std::vector<std::pair<int, float>> *routes;
        const uint16_t *input;
        const Mxfp4GemvInput *expandedInput;
        Mxfp4GemvInput *expandedDown;
        uint16_t *middle, *output;
        int node, localWorker, localWorkers, worker, threads, hidden, intermediate, nodes;
        enum Phase { Gate, PrepareDown, Down } phase;
        float limit;
        std::vector<float> projection, sums;

        void Run() override {
            if (phase == PrepareDown) {
                for (size_t r = worker; r < routes->size(); r += threads) {
                    uint16_t *row = middle + r * intermediate;
                    QuantizeDeepSeekV4FP8ActivationBFloat16(row, intermediate, 32);
                    PrepareMxfp4GemvInput(row, intermediate, expandedDown[r]);
                }
                return;
            }
            bool gate = phase == Gate;
            int width = (gate ? intermediate : hidden) / nodes;
            int first = width * localWorker / localWorkers;
            int last = width * (localWorker + 1) / localWorkers;
            int count = last - first;
            if (count == 0) return;
            if (!gate) std::fill_n(sums.data(), count, 0.0f);
            for (size_t r = 0; r < routes->size(); ++r) {
                const auto &route = (*routes)[r];
                const Data &weight = *weights[2 * route.first + (gate ? 0 : 1)];
                int columns = gate ? hidden : intermediate;
                int rowOffset = first * (gate ? 2 : 1);
                auto *src = gate ? input : middle + r * intermediate;
                RunMxfp4Avx2Gemv(src, gate ? *expandedInput : expandedDown[r],
                    weight.numasData[node] + size_t(rowOffset) * (columns / 32 * 17),
                    projection.data(), columns, count * (gate ? 2 : 1));
                if (gate) {
                    auto *dst = middle + r * intermediate + node * width + first;
                    const auto &silu = GetBFloat16SiluLookup();
                    for (int j = 0; j < count; ++j) {
                        uint16_t g = Float32ToBFloat16RNEBits(projection[2 * j]);
                        float up = RoundFloat32ToBFloat16RNE(projection[2 * j + 1]);
                        if (limit > 0.0f) {
                            if (BFloat16BitsToFloat32(g) > limit) g = Float32ToBFloat16RNEBits(limit);
                            up = std::clamp(up, -limit, limit);
                        }
                        dst[j] = Float32ToBFloat16RNEBits(silu[g] * up * route.second);
                    }
                } else {
                    for (int j = 0; j < count; ++j) sums[j] += RoundFloat32ToBFloat16RNE(projection[j]);
                }
            }
            if (!gate) {
                for (int j = 0; j < count; ++j)
                    output[node * width + first + j] = Float32ToBFloat16RNEBits(sums[j]);
            }
        }
    };

    static bool TryMxfp4Avx2Decode(Data &input, Data &output, Data **weights, Data **biases,
            const std::vector<std::pair<int, float>> &routes, float limit) {
        static const bool supported = GetCPUInstructInfo()->hasAVX2 &&
            !GetCPUInstructInfo()->hasAVX512F && Mxfp4Avx2GemvAvailable() &&
            NumasDeepSeekV4FastPathAvailable();
        if (!supported || HostMoeIsUnbound() || input.dataType != BFLOAT16 || output.dataType != BFLOAT16 ||
            input.dims.size() != 2 || input.dims[0] != 1 || routes.empty() || !input.cpuData || !output.cpuData ||
            (limit > 0.0f && RoundFloat32ToBFloat16RNE(limit) != limit)) return false;
        auto *config = GetNumaConfig();
        auto *pool = GetHostMoePool();
        int nodes = config->numaCnt, threads = config->threads, hidden = input.dims[1];
        if (pool->curActivateThreadInterval.first != 0 || pool->curActivateThreadInterval.second < threads ||
            nodes <= 0 || threads <= 0 || hidden <= 0 || hidden % 32 || hidden > 32768 || hidden % nodes || output.dims != input.dims) return false;
        if (!weights[2] || weights[2]->dims.size() != 2) return false;
        int intermediate = weights[2]->dims[0] / 2;
        if (intermediate <= 0 || intermediate % 32 || intermediate > 32768 || intermediate % nodes) return false;
        for (const auto &route : routes) {
            if (route.first <= 0) return false;
            for (int p = 0; p < 2; ++p) {
                int index = 2 * route.first + p;
                const Data *w = weights[index];
                if (!w || (biases && biases[index] && !biases[index]->dims.empty()) || w->dataType != NVFP4_BLOCK_32_E8M0 ||
                    int(w->numasData.size()) != nodes || w->dims.size() != 2 ||
                    std::find(w->numasData.begin(), w->numasData.end(), nullptr) != w->numasData.end() ||
                    w->dims[0] != (p ? hidden : 2 * intermediate) ||
                    w->dims[1] != (p ? intermediate : hidden)) return false;
            }
        }
        thread_local Mxfp4GemvInput expandedInput;
        thread_local std::vector<Mxfp4GemvInput> expandedDown;
        thread_local std::vector<Mxfp4DecodeWorker> jobs;
        thread_local std::vector<uint16_t> middle;
        thread_local std::vector<uint16_t> quantizedInput;
        const auto *raw = reinterpret_cast<const uint16_t *>(input.cpuData);
        quantizedInput.assign(raw, raw + hidden);
        QuantizeDeepSeekV4FP8ActivationBFloat16(quantizedInput.data(), hidden, 32);
        const auto *src = quantizedInput.data();
        PrepareMxfp4GemvInput(src, hidden, expandedInput);
        expandedDown.resize(routes.size());
        jobs.resize(threads);
        middle.resize(routes.size() * intermediate);
        for (int node = 0; node < nodes; ++node) {
            const auto &ids = config->numaToCpuDict[node];
            if (ids.empty()) return false;
            for (int w = 0; w < int(ids.size()); ++w) {
                const int id = ids[w].first;
                auto &job = jobs[id];
                job.node = node;
                job.worker = id;
                job.threads = threads;
                job.localWorker = w;
                job.localWorkers = ids.size();
                job.nodes = nodes;
                job.hidden = hidden;
                job.intermediate = intermediate;
                job.limit = limit;
                job.weights = weights;
                job.routes = &routes;
                job.input = src;
                job.expandedInput = &expandedInput;
                job.expandedDown = expandedDown.data();
                job.middle = middle.data();
                job.output = reinterpret_cast<uint16_t *>(output.cpuData);
                int gateRows = (intermediate / nodes + job.localWorkers - 1) / job.localWorkers;
                int downRows = (hidden / nodes + job.localWorkers - 1) / job.localWorkers;
                job.projection.resize(std::max(2 * gateRows, downRows));
                job.sums.resize(downRows);
            }
        }
        for (auto phase : {Mxfp4DecodeWorker::Gate, Mxfp4DecodeWorker::PrepareDown, Mxfp4DecodeWorker::Down}) {
            int active = phase == Mxfp4DecodeWorker::PrepareDown ? std::min(threads, int(routes.size())) : threads;
            for (int id = 0; id < active; ++id) {
                jobs[id].phase = phase;
                pool->PushOp(id, &jobs[id]);
            }
            for (int id = 0; id < active; ++id) pool->Wait(id);
        }
        return true;
    }

    void NumasMergeMOE::Run(const std::string &opType, const fastllm::DataDict &datas,
                    const fastllm::FloatDict &floatParams, const fastllm::IntDict &intParams) {
        HostMoePlacementScope placement(datas.at("weights") ? ((Data **)datas.at("weights"))[2] : nullptr);
        auto **exl3Weights = reinterpret_cast<Data **>(datas.at("weights"));
        const int exl3Count = intParams.at("weights___batch");
        if (exl3Count > 2 && exl3Weights[2] && exl3Weights[2]->dataType == EXL3) {
            AssertInFastLLM(!intParams.count("gateType") || intParams.at("gateType") == int(MoeGateSwiglu),
                "EXL3 MoE currently requires SwiGLU.");
            std::vector<std::pair<Data *, std::string>> pending;
            for (int i = 2; i < exl3Count; ++i)
                if (exl3Weights[i] && exl3Weights[i]->numasData.empty())
                    pending.push_back({exl3Weights[i], i % 2 ? "linear" : "linearSwiglu"});
            if (!pending.empty()) RegisterNumasMoeWeightBatch(pending);
            Data x, ids, scores;
            auto *input = GetCpuTensor(*datas.at("input"), x, "input");
            auto *index = GetCpuTensor(*datas.at("index"), ids, "index");
            auto *score = GetCpuTensor(*datas.at("score"), scores, "score");
            Exl3MoeCPU(*input, *datas.at("output"), *index, *score, exl3Weights, exl3Count,
                floatParams.count("sharedScale") ? floatParams.at("sharedScale") : 1.0f,
                floatParams.count("swigluLimit") ? floatParams.at("swigluLimit") : 0.0f);
            return;
        }
 // auto ttt = std::chrono::system_clock::now();
 // std::vector <std::pair <std::string, float> > record;
  auto st = std::chrono::system_clock::now();
        Data &rawInput = *(datas.find("input")->second);
        Data &output = *(datas.find("output")->second);
        Data &rawIndex = *(datas.find("index")->second);
        Data &rawScore = *(datas.find("score")->second);
        int layer = intParams.find("layer") != intParams.end() ?
            intParams.find("layer")->second : 0;
        int workspace = layer % 2;
#ifdef USE_CUDA
        // Registered GGUF records are immutable. Route copies, partitioning and
        // GPU uploads use private stage storage, so only CPU jobs need the pool
        // guard. Other formats retain serialization during lazy registration.
        Data **pipelineWeights = (Data **)datas.at("weights");
        const int pipelineWeightCount = intParams.count("weights___batch")
            ? intParams.at("weights___batch") : 0;
        const auto cudaTensor = [](const Data &data) {
            return data.dataDevice == CUDA && data.cudaData && !data.multiDeviceData;
        };
        const bool independentGpuPrep = numasMoePipelineCpuLock &&
            rawInput.dims.size() == 2 && rawInput.dims[0] >= 32 &&
            cudaTensor(rawInput) && cudaTensor(rawIndex) && cudaTensor(rawScore) &&
            pipelineWeightCount > 0 &&
            std::all_of(pipelineWeights, pipelineWeights + pipelineWeightCount, [](const Data *w) {
                return !w || (w->dataType == DATA_GGUF_FORMAT && !w->numasData.empty());
            });
        if (independentGpuPrep) {
            if (numasMoePipelineCpuLock->owns_lock()) numasMoePipelineCpuLock->unlock();
        } else LockNumasMoePipelineCpu();
        // Private per-stage storage must outlive the CPU lock: a preceding
        // stage can still be uploading its pinned buffers or reducing on CUDA.
        if (numasMoePipelineWorkspace >= 0) workspace = 2 + numasMoePipelineWorkspace;
#endif
        FastllmMoeDataManagerNumas &fastllmMoeDataManagerNumas =
            GetNumasMoeRuntimeWorkspace(workspace);
        const NumasMoeAssistConfig &assistConfig = GetNumasMoeAssistConfig();

        Data cpuIndex, cpuScore;
        Data cpuInput;
        Data *inputPtr = nullptr;
        Data *indexPtr = nullptr;
        Data *scorePtr = nullptr;
#ifdef USE_CUDA
        std::unique_ptr<Data> pinnedInputAlias;
        std::unique_ptr<Data> pinnedIndexAlias;
        std::unique_ptr<Data> pinnedScoreAlias;
        void *inputCopyStream = nullptr;
        void *routeCopyStream = nullptr;
        bool inputCopyPending = false;
        int cudaDeviceId = -1;
        bool returnDecodeOutputToCuda = false;
        // assist 卡异步 staging 需要的两个依赖点：生产者 stream 上「MoE 输入
        // 已算完」的事件（peer 直传用），以及 inputCopyStream 上「输入已经落到
        // pinned host」的事件（peer 不可用时回退用）。
        void *assistSourceEvent = nullptr;
        void *assistHostReadyEvent = nullptr;
        uint8_t *assistPinnedInputHost = nullptr;
        // Peer copies need only the source event. Do not copy a full chunk
        // back to the host until a CPU expert or a non-peer worker needs it.
        bool deferHostInput = false;
        std::once_flag inputTransfer;
        auto enqueueHostInput = [&] {
            std::call_once(inputTransfer, [&] {
                const int device = FastllmCudaGetDevice();
                if (device != cudaDeviceId) FastllmCudaSetDevice(cudaDeviceId);
                AssertInFastLLM(FastllmCudaCopyFromDeviceToPinnedHostAsync(
                    assistPinnedInputHost, rawInput.cudaData, rawInput.GetBytes(), inputCopyStream),
                    "NUMA MergeMOE failed to enqueue the input D2H copy.");
                FastllmCudaEventRecord(assistHostReadyEvent, inputCopyStream);
                if (device != cudaDeviceId) FastllmCudaSetDevice(device);
            });
        };
        const bool inputOnCuda = rawInput.dataDevice == DataDevice::CUDA &&
            rawInput.cudaData != nullptr && !rawInput.multiDeviceData;
        const bool indexOnCuda = rawIndex.dataDevice == DataDevice::CUDA &&
            rawIndex.cudaData != nullptr && !rawIndex.multiDeviceData;
        const bool scoreOnCuda = rawScore.dataDevice == DataDevice::CUDA &&
            rawScore.cudaData != nullptr && !rawScore.multiDeviceData;
        if (inputOnCuda || indexOnCuda || scoreOnCuda) {
            auto cudaId = [](const Data &data) {
                int pointerDevice = GetPointerDeviceId(data.cudaData);
                return pointerDevice >= 0 ? pointerDevice :
                    (data.dataDeviceIds.empty() ? FastllmCudaGetDevice() :
                     data.dataDeviceIds[0]);
            };
            cudaDeviceId = inputOnCuda ? cudaId(rawInput) :
                (indexOnCuda ? cudaId(rawIndex) : cudaId(rawScore));
            AssertInFastLLM(
                (!inputOnCuda || cudaId(rawInput) == cudaDeviceId) &&
                (!indexOnCuda || cudaId(rawIndex) == cudaDeviceId) &&
                (!scoreOnCuda || cudaId(rawScore) == cudaDeviceId),
                "NUMA MergeMOE CUDA staging requires inputs on one device.");
            FastllmCudaSetDevice(cudaDeviceId);

            const size_t inputBytes = rawInput.GetBytes();
            const size_t indexBytes = rawIndex.GetBytes();
            const size_t scoreBytes = rawScore.GetBytes();
            auto &pending =
                fastllmMoeDataManagerNumas.decodeInputPrefetch;
            const bool usePending =
                pending.active && inputOnCuda && indexOnCuda && scoreOnCuda &&
                pending.device == cudaDeviceId &&
                pending.inputCuda == rawInput.cudaData &&
                pending.indexCuda == rawIndex.cudaData &&
                pending.scoreCuda == rawScore.cudaData &&
                pending.inputBytes == inputBytes &&
                pending.indexBytes == indexBytes &&
                pending.scoreBytes == scoreBytes;
            if (pending.active && !usePending) {
                // Drain the streams on the device that owns the pending copy
                // before Ensure*CopyStream is allowed to replace them for a
                // different device.  cudaStreamDestroy does not wait for
                // queued work, so replacing first could race pinned reuse.
                fastllmMoeDataManagerNumas.
                    SynchronizeDecodeInputPrefetch();
                FastllmCudaSetDevice(cudaDeviceId);
            }
            inputCopyStream = fastllmMoeDataManagerNumas.
                EnsureInputCopyStream(cudaDeviceId);
            routeCopyStream = fastllmMoeDataManagerNumas.
                EnsureRouteCopyStream(cudaDeviceId);

            uint8_t *inputHost = nullptr;
            uint8_t *indexHost = nullptr;
            uint8_t *scoreHost = nullptr;
            if (usePending) {
                inputHost = pending.inputHost;
                indexHost = pending.indexHost;
                scoreHost = pending.scoreHost;
                pending.active = false;
            } else {
                uint8_t *staging = fastllmMoeDataManagerNumas.
                    EnsurePinnedInput(inputBytes + indexBytes + scoreBytes);
                inputHost = staging;
                indexHost = inputHost + inputBytes;
                scoreHost = indexHost + indexBytes;
                // 事件按设备缓存复用：assist worker 线程要在主线程离开这段
                // 之后才等待它，不能就地销毁。
                void *sourceReadyEvent =
                    fastllmMoeDataManagerNumas.EnsureInputSourceEvent(
                        cudaDeviceId);
                FastllmCudaEventRecordCurrentThread(sourceReadyEvent);
                FastllmCudaStreamWaitEvent(inputCopyStream, sourceReadyEvent);
                FastllmCudaStreamWaitEvent(routeCopyStream, sourceReadyEvent);
#ifndef USE_ROCM
                // Concurrent bulk expert H2D and activation D2H can contend
                // on the host link. Keep routing/GPU submission independent;
                // only the large CPU input waits on the prefetch stream.
                if (independentGpuPrep && inputOnCuda)
                    FastllmCudaWaitMoeGGUFHostPrefetch(inputCopyStream);
#endif
                if (inputOnCuda) {
                    assistSourceEvent = sourceReadyEvent;
                    assistHostReadyEvent = fastllmMoeDataManagerNumas.
                        EnsureInputHostReadyEvent(cudaDeviceId);
                    assistPinnedInputHost = inputHost;
                    deferHostInput = !independentGpuPrep && rawInput.dims.size() == 2 &&
                        rawInput.dims[0] >= kNumasMoeGpuPrefillMinRows &&
                        pipelineWeightCount > 2 && pipelineWeights[2] &&
                        pipelineWeights[2]->dataType == FP8_E4M3_BLOCK_128 &&
                        MoeEnvConfig::GetInstance().GetGpuPrefill();
                    if (!deferHostInput) enqueueHostInput();
                }
                if (indexOnCuda) {
                    AssertInFastLLM(
                        FastllmCudaCopyFromDeviceToPinnedHostAsync(
                            indexHost, rawIndex.cudaData, indexBytes,
                            routeCopyStream),
                        "NUMA MergeMOE failed to enqueue the index D2H copy.");
                }
                if (scoreOnCuda) {
                    AssertInFastLLM(
                        FastllmCudaCopyFromDeviceToPinnedHostAsync(
                            scoreHost, rawScore.cudaData, scoreBytes,
                            routeCopyStream),
                        "NUMA MergeMOE failed to enqueue the score D2H copy.");
                }
            }
            if (inputOnCuda) {
                pinnedInputAlias.reset(new Data(
                    rawInput.dataType, rawInput.dims,
                    DataDevice::CPU, inputHost));
                pinnedInputAlias->strides = rawInput.strides;
                inputPtr = pinnedInputAlias.get();
                inputCopyPending = true;
            }
            if (indexOnCuda) {
                pinnedIndexAlias.reset(new Data(
                    rawIndex.dataType, rawIndex.dims,
                    DataDevice::CPU, indexHost));
                pinnedIndexAlias->strides = rawIndex.strides;
                indexPtr = pinnedIndexAlias.get();
            }
            if (scoreOnCuda) {
                pinnedScoreAlias.reset(new Data(
                    rawScore.dataType, rawScore.dims,
                    DataDevice::CPU, scoreHost));
                pinnedScoreAlias->strides = rawScore.strides;
                scorePtr = pinnedScoreAlias.get();
            }
            // Routing is needed to partition experts.  Waiting on its small
            // transfer also establishes producer completion before GPU expert
            // workers consume the source activation on their own streams.
            FastllmCudaStreamSynchronize(routeCopyStream);
            returnDecodeOutputToCuda =
                usePending && inputOnCuda &&
                rawInput.dims.size() == 2 &&
                rawInput.dims[0] < 32 &&
                std::getenv(
                    "FASTLLM_NUMAS_MOE_DISABLE_ASYNC_DECODE_OUTPUT") ==
                    nullptr;
        }
#endif
        if (inputPtr == nullptr) {
            inputPtr = GetCpuTensor(rawInput, cpuInput, "input");
        }
        if (indexPtr == nullptr) {
            indexPtr = GetCpuTensor(rawIndex, cpuIndex, "index");
        }
        Data &index = *indexPtr;
        if (scorePtr == nullptr) {
            scorePtr = GetCpuTensor(rawScore, cpuScore, "score");
        }
        Data &score = *scorePtr;
        Data &input = *inputPtr;
        auto waitForCpuInput = [&]() {
#ifdef USE_CUDA
            if (inputCopyPending) {
                if (deferHostInput) enqueueHostInput();
                FastllmCudaStreamSynchronize(inputCopyStream);
                inputCopyPending = false;
            }
#endif
        };
        auto ensureCpuOutput = [&]() {
            if (output.dataDevice != DataDevice::CPU ||
                output.cpuData == nullptr) {
                output.ToDevice(DataDevice::CPU, false);
            }
            output.Allocate(false);
        };
        Data &w1 = *(datas.find("w1")->second);
        Data &w2 = *(datas.find("w2")->second);
        Data &w3 = *(datas.find("w3")->second);
        Data **weights = (Data**)(datas.find("weights")->second);
        Data **biass = (Data**)(datas.find("biass")->second);

        float sharedScale = floatParams.find("sharedScale") != floatParams.end() ? floatParams.find("sharedScale")->second : 1.0f;
        float swigluLimit = floatParams.find("swigluLimit") != floatParams.end() ?
                            floatParams.find("swigluLimit")->second : 0.0f;
        bool deepSeekV4Mode = intParams.find("deepSeekV4Mode") != intParams.end() &&
                              intParams.find("deepSeekV4Mode")->second != 0;
        const bool quantizeSharedExpert = intParams.count("quantizeSharedExpert") && intParams.at("quantizeSharedExpert");
        const auto quantBlockIt = intParams.find("activationQuantBlock");
        const int activationQuantBlock = quantBlockIt == intParams.end() ? 128 : quantBlockIt->second;
        AssertInFastLLM(!deepSeekV4Mode || activationQuantBlock == 32 || activationQuantBlock == 128,
                        "NUMA DeepSeek MoE requires a 32- or 128-element activation block.\n");
        
        // index: [n, topk], score: [n, topk]
        int n = index.dims[0];
        int topk = index.dims[1];
        int weightsBatch = intParams.find("weights___batch") != intParams.end() ? intParams.find("weights___batch")->second : (topk + 1) * 2;
        // `moeFinal` is reused across layers and may have been reshaped back to
        // `[batch, seq, hidden]` by the caller. Reset it to the flattened MoE
        // input shape here before the NUMA path reads `output.dims[1]`.
        output.dataType = input.dataType;
        output.expansionDims.clear();
        output.Resize(input.dims);
        int32_t *indexData = (int32_t*)index.cpuData;
        float *scoreData = (float*)score.cpuData;

        bool profileDetail = std::getenv("FASTLLM_PROFILE_DETAIL") != nullptr &&
                             (std::getenv("FASTLLM_PROFILE") != nullptr ||
                              std::getenv("FASTLLM_PROFILE_DEEPSEEKV4") != nullptr ||
                              std::getenv("FASTLLM_PROFILE_NUMAS_MOE") != nullptr);
        double profileLast = NumasProfileNowMs();
        double profileAvx2Ms = 0.0;
        double profileRegisterMs = 0.0, profileResizeMs = 0.0, profileInputMs = 0.0;
        double profileGatePrepMs = 0.0, profileGateMs = 0.0, profileSwigluConvertMs = 0.0;
        double profileDownPrepMs = 0.0, profileDownMs = 0.0, profileReduceMs = 0.0, profileOutputMs = 0.0;
        int profileExpertCalls = 0;
        auto profileLap = [&](double &bucket) {
            if (!profileDetail) {
                return;
            }
            double now = NumasProfileNowMs();
            bucket += now - profileLast;
            profileLast = now;
        };

        // The small-batch fast path uses one activation format for all selected
        // experts.  Fall back to the grouped implementation when a mixed-quant
        // layer needs more than one format (for example Q8_0 shared + Q4_K/Q5_K
        // routed experts).  Homogeneous layers keep the existing fast path.
        auto &activeExpertList =
            fastllmMoeDataManagerNumas.activeExperts;
        activeExpertList.clear();
        activeExpertList.reserve((size_t)n * topk + 1);
        AssertInFastLLM(weights[0] == nullptr || weights[1] != nullptr,
                        "NumasMergeMOE: missing shared down weight.");
        if (weights[0] != nullptr && weights[1] != nullptr) {
            activeExpertList.push_back(0);
        }
        for (int row = 0; row < n; row++) {
            for (int j = 0; j < topk; j++) {
                int expert = indexData[row * topk + j] + 1;
                AssertInFastLLM(expert > 0 && expert < weightsBatch / 2 &&
                    weights[expert * 2] != nullptr && weights[expert * 2 + 1] != nullptr,
                    "NumasMergeMOE: invalid routed expert or missing weight.");
                activeExpertList.push_back(expert);
            }
        }
        std::sort(activeExpertList.begin(), activeExpertList.end());
        activeExpertList.erase(
            std::unique(
                activeExpertList.begin(), activeExpertList.end()),
            activeExpertList.end());
        bool mixedActiveTypes = false;
        bool hasActiveType = false;
        std::pair<int, int> activeType;
        for (int expert : activeExpertList) {
            std::pair<int, int> curType = std::make_pair(
                (int)GetNumasLinearActDataType(weights[expert * 2], n),
                (int)GetNumasLinearActDataType(weights[expert * 2 + 1], n)
            );
            if (!hasActiveType) {
                activeType = curType;
                hasActiveType = true;
            } else if (curType != activeType) {
                mixedActiveTypes = true;
                break;
            }
        }
#ifdef USE_CUDA
        if (profileDetail) {
            std::vector<NumasMoeCudaInputReplica> traceReplicas =
                GetNumasMoeCudaInputReplicas(rawInput);
            printf(
                "[Fastllm] NUMA MoE input layer=%d tokens=%d type=%s "
                "cpu=%d cuda=%d multi=%d replicated=%d replicas=%zu "
                "mixed_types=%d\n",
                layer, n, GetDataTypeName(input.dataType).c_str(),
                rawInput.cpuData != nullptr, rawInput.cudaData != nullptr,
                rawInput.multiDeviceData,
                rawInput.IsTensorParallelReplicated(),
                traceReplicas.size(), mixedActiveTypes);
            fflush(stdout);
        }
#endif
        const bool fp8EagerMode = intParams.count("fp8EagerMode") && intParams.at("fp8EagerMode");
        if (mixedActiveTypes || fp8EagerMode) {
            std::unordered_set<int> activeExperts(
                activeExpertList.begin(), activeExpertList.end());
            waitForCpuInput();
            ensureCpuOutput();
#ifdef USE_CUDA
            if (fp8EagerMode && TryNaiveFP8HybridPrefill(input, output, index, score,
                    weights, biass, weightsBatch, topk, fastllmMoeDataManagerNumas, layer, profileDetail)) return;
#endif
            DoNumasMergeMOEOnCPU(
                input, output, index, score, weights, biass,
                sharedScale, weightsBatch, topk, activeExperts,
                fastllmMoeDataManagerNumas, nullptr,
                swigluLimit, deepSeekV4Mode, activationQuantBlock, quantizeSharedExpert,
                nullptr, fp8EagerMode
            );
            return;
        }

        // Group any multi-row host batch. Keep this dispatch inside the
        // existing CPU/GPU placement decision so prefill GPU assistance is
        // preserved; its CPU subset uses the same grouped backend below.
        const bool useGroupedHostBatch = n > 1 &&
            std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_GROUPED_DECODE") == nullptr;

        if (input.dims[0] < kNumasMoeGpuPrefillMinRows) {
            waitForCpuInput();
            Data *cpuOutput = &output;
#ifdef USE_CUDA
            std::unique_ptr<Data> pinnedDecodeOutputAlias;
            if (returnDecodeOutputToCuda) {
                uint8_t *pinnedOutput =
                    fastllmMoeDataManagerNumas.EnsurePinnedOutput(
                        output.GetBytes());
                pinnedDecodeOutputAlias.reset(new Data(
                    output.dataType, output.dims,
                    DataDevice::CPU, pinnedOutput));
                pinnedDecodeOutputAlias->strides = output.strides;
                cpuOutput = pinnedDecodeOutputAlias.get();
            } else
#endif
            {
                ensureCpuOutput();
            }
            if (useGroupedHostBatch) {
                std::unordered_set<int> activeExperts(
                    activeExpertList.begin(), activeExpertList.end());
                DoNumasMergeMOEOnCPU(
                    input, *cpuOutput, index, score, weights, biass,
                    sharedScale, weightsBatch, topk, activeExperts,
                    fastllmMoeDataManagerNumas, nullptr,
                    swigluLimit, deepSeekV4Mode, activationQuantBlock,
                    quantizeSharedExpert);
            } else {
            int32_t *indexData = (int32_t*)index.cpuData;
            float *scoreData = (float*)score.cpuData;
            {
                auto &histogram = GetNumasMoeRouteHistogram();
                if (histogram.enabled) {
                    histogram.Record(layer, indexData, input.dims[0], topk,
                                     weightsBatch / 2 - 1);
                }
            }

            {
                auto *pool = GetHostMoePool();

                int bs = input.dims[0];
                int inputDim = input.dims[1];
                int interDim = weights[2]->dims[0] / 2;
                int outputDim = cpuOutput->dims[1];

                for (int o = 0; o < bs; o++) {
                    if (profileDetail) {
                        profileLast = NumasProfileNowMs();
                    }
                    auto &v =
                        fastllmMoeDataManagerNumas.selectedExperts;
                    v.clear();
                    v.reserve(topk + 1);
                    for (int j = 0; j < topk; j++) {
                        // index 存储的是专家索引（从0开始），需要+1因为0表示shared expert
                        int expertIdx = indexData[o * topk + j];
                        float expertScore = scoreData[o * topk + j];
                        int routedExpertCount = weightsBatch / 2 - 1;
                        if (expertIdx < 0 || expertIdx >= routedExpertCount) {
                            ErrorInFastLLM(
                                "NumasMergeMOE small batch: invalid routed expert " +
                                std::to_string(expertIdx) + " at layer " +
                                std::to_string(layer) + ", row " +
                                std::to_string(o) + ". Valid range is [0, " +
                                std::to_string(routedExpertCount) + ").\n");
                        }
                        v.push_back(std::make_pair(expertIdx + 1, expertScore));
                    }
                    if (weights[0] != nullptr) {
                        v.push_back(std::make_pair(0, sharedScale));
                    }
                    if (deepSeekV4Mode) {
                        std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
                            if (a.first == 0 || b.first == 0) {
                                return b.first == 0 && a.first != 0;
                            }
                            return a.first < b.first;
                        });
                    }

                    for (auto &expert : v) {
                        int e = expert.first;
                        if (weights[e * 2] == nullptr || weights[e * 2 + 1] == nullptr) {
                            ErrorInFastLLM("NumasMergeMOE small batch: missing expert weight.\n");
                        }
                        if (weights[e * 2]->numasData.empty() && weights[e * 2]->cpuData != nullptr) {
                            RegisterNumas(weights[e * 2], "linearSwiglu");
                        }
                        if (weights[e * 2 + 1]->numasData.empty() && weights[e * 2 + 1]->cpuData != nullptr) {
                            RegisterNumas(weights[e * 2 + 1], "linearColumn");
                        }
                    }
                    profileExpertCalls += (int)v.size();
                    profileLap(profileRegisterMs);

                    DataType startDataType = GetNumasLinearActDataType(weights[2], 1);
                    DataType downInputDataType = GetNumasLinearActDataType(weights[3], 1);

                    const bool enableDeepSeekV4MoeFast = deepSeekV4Mode &&
                        std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_FAST") == nullptr;
                    const bool directGemmEnabled = enableDeepSeekV4MoeFast &&
                        std::getenv("FASTLLM_DSV4_DISABLE_NUMAS_MOE_DIRECT_GEMM") == nullptr;
                    if (directGemmEnabled && activationQuantBlock == 32 &&
                        TryMxfp4Avx2Decode(input, *cpuOutput, weights, biass, v, swigluLimit)) {
                        profileLap(profileAvx2Ms);
                        continue;
                    }

                    // 从 fastllmMoeDataManagerNumas 获取缓存的 vector，并根据需要调整大小
                    auto& realInput = fastllmMoeDataManagerNumas.realInput;
                    auto& inputFloat32 = fastllmMoeDataManagerNumas.inputFloat32;
                    auto& gateUpOutput = fastllmMoeDataManagerNumas.gateUpOutput;
                    auto& swigluOutput = fastllmMoeDataManagerNumas.swigluOutput;
                    auto& downInput = fastllmMoeDataManagerNumas.downInput;
                    auto& downOutput = fastllmMoeDataManagerNumas.downOutput;
                    auto& reduceOutput = fastllmMoeDataManagerNumas.reduceOutput;

                    // 计算所需大小
                    size_t realInputSize = GetDataBytes(startDataType, 1, inputDim);
                    size_t inputFloat32Size = 1 * inputDim;
                    size_t gateUpOutputSize = v.size() * interDim * 2;
                    size_t swigluOutputSize = v.size() * interDim;
                    size_t downInputSize = GetDataBytes(downInputDataType, v.size(), interDim);
                    size_t downOutputSize = v.size() * outputDim;
                    size_t reduceOutputSize = 1 * outputDim;

                    // 只在当前容量不足时才进行 resize
                    if (realInput.size() < realInputSize) {
                        realInput.resize(realInputSize);
                    }
                    if (input.dataType != DataType::FLOAT32 && inputFloat32.size() < inputFloat32Size) {
                        inputFloat32.resize(inputFloat32Size);
                    }
                    if (gateUpOutput.size() < gateUpOutputSize) {
                        gateUpOutput.resize(gateUpOutputSize);
                    }
                    if (swigluOutput.size() < swigluOutputSize) {
                        swigluOutput.resize(swigluOutputSize);
                    }
                    if (downInput.size() < downInputSize) {
                        downInput.resize(downInputSize);
                    }
                    if (downOutput.size() < downOutputSize) {
                        downOutput.resize(downOutputSize);
                    }
                    if (reduceOutput.size() < reduceOutputSize) {
                        reduceOutput.resize(reduceOutputSize);
                    }
                    profileLap(profileResizeMs);

                    // 0. input -> realInput（若 input 非 FLOAT32 则先转为 float32）
                    if (input.dataType == startDataType && input.dataType != DataType::FLOAT32) {
                        size_t bytes = GetDataBytes(startDataType, 1, inputDim);
                        memcpy(realInput.data(), (uint8_t*)input.cpuData + o * bytes, bytes);
                    } else {
                        const float *inputF32Ptr = nullptr;
                        if (input.dataType == DataType::FLOAT32) {
                            inputF32Ptr = (const float*)input.cpuData + o * inputDim;
                        } else {
                            if (input.dataType == DataType::FLOAT16) {
                                Float16ToFloat32((uint16_t*)input.cpuData + o * inputDim, inputFloat32.data(), inputDim);
                            } else if (input.dataType == DataType::BFLOAT16) {
                                BFloat16ToFloat32((uint16_t*)input.cpuData + o * inputDim, inputFloat32.data(), inputDim);
                            } else {
                                ErrorInFastLLM("NumasMergeMOE: unsupported input dataType.\n");
                            }
                            inputF32Ptr = inputFloat32.data();
                        }
                        RunMultiThreadConvertFromFloat32(realInput.data(), startDataType, inputF32Ptr, 1, inputDim, GetHostMoePool());
                    }
                    std::vector<uint8_t, alignedAllocator<uint8_t, 64>> originalSharedInput;
                    if (deepSeekV4Mode && activationQuantBlock == 32) {
                        if (weights[0] && !quantizeSharedExpert) originalSharedInput.assign(realInput.begin(), realInput.end());
                        QuantizeNumasV41Input(realInput.data(), startDataType, 1, inputDim,
                            (uint8_t*)input.cpuData + (size_t)o * GetDataBytes(input.dataType, 1, inputDim),
                            input.dataType);
                    }
                    auto expertInput = [&](int expert) {
                        return expert == 0 && !originalSharedInput.empty() ? originalSharedInput.data() : realInput.data();
                    };
                    profileLap(profileInputMs);

                    // 1. gateUp + swiglu
                    auto *numaConfig = GetNumaConfig();

                    const bool useDeepSeekV4MoeFast =
                        enableDeepSeekV4MoeFast &&
                        downInputDataType < DataType::DATA_GGUF_FORMAT &&
                        NumasDeepSeekV4FastPathAvailable();
                    // GGUF retains its existing GEMM workers. Only activation
                    // preparation and reduction share the floating-point path.
                    const int quantizedPrepareBlock = enableDeepSeekV4MoeFast ?
                        DeepSeekV4QuantizedPrepareBlock(downInputDataType, interDim, activationQuantBlock) : 0;
                    const bool useParallelPrepare = useDeepSeekV4MoeFast || quantizedPrepareBlock;
                    bool useDirectGemmQueue =
                        useDeepSeekV4MoeFast && originalSharedInput.empty() &&
                        directGemmEnabled;
                    // The direct queue adjusts these preferred widths using
                    // the actual expert count and workers on each NUMA node.
                    int gateRowsPerTask = 208;
                    int downRowsPerTask = 128;
                    // Quantized tasks own complete FP8 and Q8 blocks; floating-point
                    // tasks follow gate-output NUMA shards and FP8 blocks.
                    int swigluRowsPerTask = quantizedPrepareBlock ? quantizedPrepareBlock : std::max(
                        128,
                        interDim / std::max(1, numaConfig->numaCnt));

                    int totalExperts = v.size();
                    int k = interDim * 2;
                    int kPer = k / numaConfig->numaCnt;
                    // Group-32 quantization can be fused only when every
                    // NUMA shard begins and ends at a complete 32-value
                    // SwiGLU group (64 interleaved gate/up columns).
                    const bool canFuseGroup32 =
                        (downInputDataType == DataType::INF_INT8_GROUP32 ||
                         downInputDataType == static_cast<DataType>(
                             DataType::DATA_GGUF_FORMAT + GGML_TYPE_Q8_0)) &&
                        interDim % 32 == 0 && kPer % 64 == 0;
                    const bool canFuseDstConvert =
                        downInputDataType == DataType::FLOAT32 ||
                        downInputDataType == DataType::FLOAT16 ||
                        downInputDataType == DataType::BFLOAT16 ||
                        canFuseGroup32;
                    auto &decodeContext = fastllmMoeDataManagerNumas.decodeContext;
                    auto &rowWorkers = fastllmMoeDataManagerNumas.rowWorkers;
                    if (!useDeepSeekV4MoeFast) {
                        decodeContext.weights = weights;
                        decodeContext.experts = &v;
                        decodeContext.outputRoutes = nullptr;
                        decodeContext.roundDown = false;
                        decodeContext.input = realInput.data();
                        decodeContext.sharedInput = originalSharedInput.empty()
                            ? nullptr : originalSharedInput.data();
                        decodeContext.downInput = downInput.data();
                        decodeContext.gateUp = gateUpOutput.data();
                        decodeContext.swiglu = swigluOutput.data();
                        decodeContext.downOutput = downOutput.data();
                        decodeContext.inputType = startDataType;
                        decodeContext.downType = downInputDataType;
                        decodeContext.inputDim = inputDim;
                        decodeContext.interDim = interDim;
                        decodeContext.outputDim = outputDim;
                        decodeContext.numaCnt = numaConfig->numaCnt;
                        decodeContext.gateUnitRows = canFuseGroup32 ? 64 : 4;
                        decodeContext.downRowBytes = GetDataBytes(downInputDataType, 1, interDim);
                        decodeContext.fuseConvert = canFuseDstConvert && !deepSeekV4Mode;
                        // The model-specific preparation below computes SwiGLU
                        // after BF16 rounding, clamping and route weighting.
                        decodeContext.skipCrossSwiglu = deepSeekV4Mode;
                        rowWorkers.resize(numaConfig->threads);
                        for (int nid = 0; nid < numaConfig->numaCnt; ++nid) {
                            auto &nodeWorkers = numaConfig->numaToCpuDict[nid];
                            for (int t = 0; t < (int)nodeWorkers.size(); ++t) {
                                auto &worker = rowWorkers[nodeWorkers[t].first];
                                worker.measureTime = false;
                                worker.context = &decodeContext;
                                worker.node = nid;
                                worker.worker = t;
                                worker.workers = nodeWorkers.size();
                            }
                            for (const auto &expert : v) {
                                for (int phase = 0; phase < 2; ++phase) {
                                    Data *weight = weights[expert.first * 2 + phase];
                                    AssertInFastLLM((int)weight->numasData.size() > nid &&
                                                    weight->numasData[nid] != nullptr,
                                                    "NUMA decode weight is missing a shard.\n");
                                }
                            }
                        }
                    }
                    if (useDeepSeekV4MoeFast) {
                        auto &expertOrder = fastllmMoeDataManagerNumas.expertOrder;
                        expertOrder.clear();
                        if (expertOrder.capacity() <
                            (size_t)totalExperts) {
                            expertOrder.reserve(totalExperts);
                        }
                        for (int i = 0; i < totalExperts; i++) {
                            expertOrder.push_back(i);
                        }
                        auto gateRowBytes = [&](int expertIdx) {
                            return GetDataBytes(
                                weights[v[expertIdx].first * 2]->
                                    GetDataType(),
                                1, inputDim);
                        };
                        bool mixedGateRows = false;
                        for (int i = 1; i < totalExperts; i++) {
                            mixedGateRows |=
                                gateRowBytes(i) != gateRowBytes(0);
                        }
                        if (mixedGateRows) {
                            std::stable_sort(
                                expertOrder.begin(), expertOrder.end(),
                                [&](int a, int b) {
                                    return gateRowBytes(a) >
                                           gateRowBytes(b);
                                });
                        }

                        if (useDirectGemmQueue) {
                            std::vector<
                                NumasMoeGemmQueueContext>
                                contexts;
                            contexts.reserve(numaConfig->numaCnt);
                            for (int nid = 0;
                                 nid < numaConfig->numaCnt; nid++) {
                                for (int expertIdx : expertOrder) {
                                    int e = v[expertIdx].first;
                                    AssertInFastLLM(
                                        (int)weights[e * 2]->
                                                numasData.size() > nid &&
                                        weights[e * 2]->
                                                numasData[nid] != nullptr,
                                        "NumasMergeMOE small batch gate "
                                        "weight missing NUMA shard: " +
                                        weights[e * 2]->name + "\n");
                                }
                                contexts.emplace_back(
                                    &v, &expertOrder, weights,
                                    realInput.data(), 0,
                                    startDataType, gateUpOutput.data(),
                                    0, nid, inputDim, k, kPer,
                                    SelectNumasMoeBalancedColumnsPerTask(
                                        kPer, totalExperts,
                                        (int)numaConfig->numaToCpuDict[nid].size(),
                                        gateRowsPerTask));
                            }
                            profileLap(profileGatePrepMs);
                            ScheduleNumasMoeGemmQueue(
                                contexts);
                        } else {
                            auto &gateTaskStorage = fastllmMoeDataManagerNumas.gemmTaskStorage;
                            auto &gateTasks = fastllmMoeDataManagerNumas.taskPointers;
                            gateTaskStorage.resize(
                                numaConfig->numaCnt);
                            gateTasks.resize(numaConfig->numaCnt);
                            size_t tasksPerNode =
                                (size_t)totalExperts *
                                ((kPer + gateRowsPerTask - 1) /
                                 gateRowsPerTask);
                            for (int nid = 0;
                                 nid < numaConfig->numaCnt; nid++) {
                                gateTaskStorage[nid].clear();
                                gateTasks[nid].clear();
                                gateTaskStorage[nid].reserve(
                                    tasksPerNode);
                                int base = kPer * nid;
                                for (int expertIdx : expertOrder) {
                                    int e = v[expertIdx].first;
                                    AssertInFastLLM(
                                        (int)weights[e * 2]->
                                                numasData.size() > nid &&
                                        weights[e * 2]->
                                                numasData[nid] != nullptr,
                                        "NumasMergeMOE small batch gate "
                                        "weight missing NUMA shard: " +
                                        weights[e * 2]->name + "\n");
                                    for (int row = 0; row < kPer;
                                         row += gateRowsPerTask) {
                                        int end = std::min(
                                            row + gateRowsPerTask,
                                            kPer);
                                        gateTaskStorage[nid].
                                            emplace_back(
                                                (uint8_t*)
                                                    expertInput(e),
                                                startDataType,
                                                weights[e * 2]->
                                                    numasData[nid],
                                                weights[e * 2]->
                                                    GetDataType(),
                                                (uint8_t*)(
                                                    gateUpOutput.data() +
                                                    (size_t)expertIdx *
                                                        k +
                                                    base),
                                                DataType::FLOAT32,
                                                1, inputDim, k,
                                                row, end);
                                    }
                                }
                                gateTasks[nid].reserve(
                                    gateTaskStorage[nid].size());
                                for (auto &task :
                                     gateTaskStorage[nid]) {
                                    gateTasks[nid].push_back(&task);
                                }
                            }
                            profileLap(profileGatePrepMs);
                            ScheduleDeepSeekV4NumasMoeTasks(
                                gateTasks, false);
                        }
                    } else {
                        decodeContext.gate = true;
                        profileLap(profileGatePrepMs);
                        for (int i = 0; i < numaConfig->threads; ++i) {
                            pool->PushOp(i, &rowWorkers[i]);
                        }
                        for (int i = 0; i < numaConfig->threads; ++i) {
                            pool->Wait(i);
                        }
                    }
                    profileLap(profileGateMs);

                    // 4. swigluOutput -> downInput
                    if (useParallelPrepare) {
                        const size_t downRowBytes =
                            GetDataBytes(
                                downInputDataType, 1, interDim);
                        size_t taskCount =
                            (size_t)totalExperts *
                            ((interDim + swigluRowsPerTask - 1) /
                             swigluRowsPerTask);
                        auto &prepareTaskStorage = fastllmMoeDataManagerNumas.prepareTaskStorage;
                        auto &prepareTasks = fastllmMoeDataManagerNumas.taskPointers;
                        prepareTaskStorage.resize(numaConfig->numaCnt);
                        prepareTasks.resize(numaConfig->numaCnt);
                        size_t tasksPerNode =
                            (taskCount + numaConfig->numaCnt - 1) /
                            numaConfig->numaCnt;
                        for (int nid = 0;
                             nid < numaConfig->numaCnt; nid++) {
                            prepareTaskStorage[nid].clear();
                            prepareTasks[nid].clear();
                            prepareTaskStorage[nid].reserve(tasksPerNode);
                            prepareTasks[nid].reserve(tasksPerNode);
                        }
                        size_t taskIndex = 0;
                        for (int expertIdx = 0;
                             expertIdx < totalExperts; expertIdx++) {
                            int e = v[expertIdx].first;
                            bool routed = e != 0;
                            float routeWeight =
                                routed ? v[expertIdx].second : 1.0f;
                            bool quantize = (e == 0 && quantizeSharedExpert) ||
                                (routed && activationQuantBlock == 32) ||
                                IsDeepSeekV4QuantizedWeight(
                                    *weights[e * 2 + 1]);
                            for (int row = 0; row < interDim;
                                 row += swigluRowsPerTask) {
                                int end =
                                    std::min(
                                        row + swigluRowsPerTask,
                                        interDim);
                                int nid =
                                    taskIndex++ % numaConfig->numaCnt;
                                prepareTaskStorage[nid].emplace_back(
                                    gateUpOutput.data() +
                                        (size_t)expertIdx *
                                            interDim * 2,
                                    swigluOutput.data() +
                                        (size_t)expertIdx * interDim,
                                    downInput.data() +
                                        (size_t)expertIdx *
                                            downRowBytes,
                                    downInputDataType, row, end,
                                    routed, routeWeight, swigluLimit,
                                    quantize, activationQuantBlock);
                            }
                        }
                        for (int nid = 0;
                             nid < numaConfig->numaCnt; nid++) {
                            for (auto &task :
                                 prepareTaskStorage[nid]) {
                                prepareTasks[nid].push_back(&task);
                            }
                        }
                        ScheduleDeepSeekV4NumasMoeTasks(
                            prepareTasks, false);
                    } else if (deepSeekV4Mode) {
                        const size_t downRowBytes =
                            GetDataBytes(
                                downInputDataType, 1, interDim);
                        for (int expertIdx = 0;
                             expertIdx < totalExperts; expertIdx++) {
                            int e = v[expertIdx].first;
                            PrepareDeepSeekV4DownInput(
                                gateUpOutput.data() + (size_t)expertIdx * interDim * 2,
                                swigluOutput.data() + (size_t)expertIdx * interDim,
                                downInput.data() + (size_t)expertIdx * downRowBytes,
                                downInputDataType, *weights[e * 2 + 1], interDim,
                                e != 0, e == 0 ? 1.0f : v[expertIdx].second,
                                swigluLimit, activationQuantBlock, quantizeSharedExpert
                            );
                        }
                    } else if (!canFuseDstConvert) {
                        for (int expertIdx = 0; expertIdx < totalExperts; expertIdx++) {
                            RunMultiThreadConvertFromFloat32(
                                (uint8_t*)downInput.data() + expertIdx * GetDataBytes(downInputDataType, 1, interDim),
                                downInputDataType,
                                swigluOutput.data() + expertIdx * interDim,
                                1, interDim, GetHostMoePool());
                        }
                    }
                    profileLap(profileSwigluConvertMs);

                    // 5. down
                    totalExperts = v.size();
                    k = outputDim;
                    kPer = k / numaConfig->numaCnt;
                    if (useDeepSeekV4MoeFast) {
                        auto &expertOrder = fastllmMoeDataManagerNumas.expertOrder;
                        expertOrder.clear();
                        if (expertOrder.capacity() <
                            (size_t)totalExperts) {
                            expertOrder.reserve(totalExperts);
                        }
                        for (int i = 0; i < totalExperts; i++) {
                            expertOrder.push_back(i);
                        }
                        auto downRowBytesForExpert =
                            [&](int expertIdx) {
                                return GetDataBytes(
                                    weights[
                                        v[expertIdx].first * 2 + 1]->
                                            GetDataType(),
                                    1, interDim);
                            };
                        bool mixedDownRows = false;
                        for (int i = 1; i < totalExperts; i++) {
                            mixedDownRows |=
                                downRowBytesForExpert(i) !=
                                downRowBytesForExpert(0);
                        }
                        if (mixedDownRows) {
                            std::stable_sort(
                                expertOrder.begin(), expertOrder.end(),
                                [&](int a, int b) {
                                    return downRowBytesForExpert(a) >
                                           downRowBytesForExpert(b);
                                });
                        }

                        if (useDirectGemmQueue) {
                            const size_t downRowBytes =
                                GetDataBytes(
                                    downInputDataType, 1, interDim);
                            std::vector<
                                NumasMoeGemmQueueContext>
                                contexts;
                            contexts.reserve(numaConfig->numaCnt);
                            for (int nid = 0;
                                 nid < numaConfig->numaCnt; nid++) {
                                for (int expertIdx : expertOrder) {
                                    int e = v[expertIdx].first;
                                    AssertInFastLLM(
                                        (int)weights[e * 2 + 1]->
                                                numasData.size() > nid &&
                                        weights[e * 2 + 1]->
                                                numasData[nid] != nullptr,
                                        "NumasMergeMOE small batch down "
                                        "weight missing NUMA shard: " +
                                        weights[e * 2 + 1]->name +
                                        "\n");
                                }
                                contexts.emplace_back(
                                    &v, &expertOrder, weights,
                                    downInput.data(), downRowBytes,
                                    downInputDataType,
                                    downOutput.data(),
                                    1, nid, interDim, k, kPer,
                                    SelectNumasMoeBalancedColumnsPerTask(
                                        kPer, totalExperts,
                                        (int)numaConfig->numaToCpuDict[nid].size(),
                                        downRowsPerTask));
                            }
                            profileLap(profileDownPrepMs);
                            ScheduleNumasMoeGemmQueue(
                                contexts);
                        } else {
                            auto &downTaskStorage = fastllmMoeDataManagerNumas.gemmTaskStorage;
                            auto &downTasks = fastllmMoeDataManagerNumas.taskPointers;
                            downTaskStorage.resize(
                                numaConfig->numaCnt);
                            downTasks.resize(numaConfig->numaCnt);
                            size_t tasksPerNode =
                                (size_t)totalExperts *
                                ((kPer + downRowsPerTask - 1) /
                                 downRowsPerTask);
                            const size_t downRowBytes =
                                GetDataBytes(
                                    downInputDataType, 1, interDim);
                            for (int nid = 0;
                                 nid < numaConfig->numaCnt; nid++) {
                                downTaskStorage[nid].clear();
                                downTasks[nid].clear();
                                downTaskStorage[nid].reserve(
                                    tasksPerNode);
                                int base = kPer * nid;
                                for (int expertIdx : expertOrder) {
                                    int e = v[expertIdx].first;
                                    AssertInFastLLM(
                                        (int)weights[e * 2 + 1]->
                                                numasData.size() > nid &&
                                        weights[e * 2 + 1]->
                                                numasData[nid] != nullptr,
                                        "NumasMergeMOE small batch down "
                                        "weight missing NUMA shard: " +
                                        weights[e * 2 + 1]->name +
                                        "\n");
                                    for (int row = 0; row < kPer;
                                         row += downRowsPerTask) {
                                        int end = std::min(
                                            row + downRowsPerTask,
                                            kPer);
                                        downTaskStorage[nid].
                                            emplace_back(
                                                downInput.data() +
                                                    (size_t)expertIdx *
                                                        downRowBytes,
                                                downInputDataType,
                                                weights[e * 2 + 1]->
                                                    numasData[nid],
                                                weights[e * 2 + 1]->
                                                    GetDataType(),
                                                (uint8_t*)(
                                                    downOutput.data() +
                                                    (size_t)expertIdx *
                                                        k +
                                                    base),
                                                DataType::FLOAT32,
                                                1, interDim, k,
                                                row, end);
                                    }
                                }
                                downTasks[nid].reserve(
                                    downTaskStorage[nid].size());
                                for (auto &task :
                                     downTaskStorage[nid]) {
                                    downTasks[nid].push_back(&task);
                                }
                            }
                            profileLap(profileDownPrepMs);
                            ScheduleDeepSeekV4NumasMoeTasks(
                                downTasks, false);
                        }
                    } else {
                        decodeContext.gate = false;
                        profileLap(profileDownPrepMs);
                        for (int i = 0; i < numaConfig->threads; ++i) {
                            pool->PushOp(i, &rowWorkers[i]);
                        }
                        for (int i = 0; i < numaConfig->threads; ++i) {
                            pool->Wait(i);
                        }
                    }
                    profileLap(profileDownMs);

                    if (deepSeekV4Mode &&
                        !useParallelPrepare) {
                        for (size_t i = 0; i < (size_t)totalExperts * outputDim; i++) {
                            downOutput[i] = RoundFloat32ToBFloat16RNE(downOutput[i]);
                        }
                    }

                    float *fLastOutput = reduceOutput.data();
                    if (cpuOutput->dataType == DataType::FLOAT32) {
                        fLastOutput =
                            ((float*)cpuOutput->cpuData) + o * outputDim;
                    }

                    // 6. reduce
                    if (useParallelPrepare) {
                        int reduceThreads = std::min(
                            {(int)pool->threads.size(),
                             16, outputDim});
                        auto &reduceOps = fastllmMoeDataManagerNumas.reduceOps;
                        reduceOps.clear();
                        reduceOps.reserve(reduceThreads);
                        int per = outputDim / reduceThreads;
                        int remain = outputDim % reduceThreads;
                        int cur = 0;
                        for (int i = 0; i < reduceThreads; i++) {
                            int end =
                                cur + per + (i < remain ? 1 : 0);
                            reduceOps.emplace_back(
                                downOutput.data(), fLastOutput,
                                totalExperts, outputDim, cur, end);
                            cur = end;
                        }
                        for (int i = 0; i < reduceThreads; i++) {
                            pool->PushOp(i, &reduceOps[i]);
                        }
                        for (int i = 0; i < reduceThreads; i++) {
                            pool->Wait(i);
                        }
                    } else {
                        for (int i = 0; i < (int)v.size(); i++) {
                            float value =
                                deepSeekV4Mode ? 1.0f :
                                v[i].second;
                            float *curOutput =
                                downOutput.data() +
                                (size_t)i * outputDim;
                            if (i == 0) {
                                for (int j = 0;
                                     j < outputDim; j++) {
                                    fLastOutput[j] =
                                        curOutput[j] * value;
                                }
                            } else {
                                for (int j = 0;
                                     j < outputDim; j++) {
                                    fLastOutput[j] +=
                                        curOutput[j] * value;
                                }
                            }
                        }
                    }
                    profileLap(profileReduceMs);

                    // 7. reduceOutput -> last Output
                    if (cpuOutput->dataType != DataType::FLOAT32) {
                        if (cpuOutput->dataType == DataType::FLOAT16) {
                            Float32ToFloat16(
                                reduceOutput.data(),
                                ((uint16_t*)cpuOutput->cpuData) +
                                    o * outputDim,
                                outputDim);
                        } else if (
                                cpuOutput->dataType ==
                                DataType::BFLOAT16) {
                            uint16_t *dst =
                                (uint16_t*)cpuOutput->cpuData +
                                o * outputDim;
                            if (deepSeekV4Mode) {
                                for (int d = 0; d < outputDim; d++) {
                                    dst[d] = Float32ToBFloat16RNEBits(reduceOutput[d]);
                                }
                            } else {
                                Float32ToBFloat16(reduceOutput.data(), dst, outputDim);
                            }
                        }
                    }
                    profileLap(profileOutputMs);
                }
                if (profileDetail) {
                    double total = profileRegisterMs + profileResizeMs + profileInputMs + profileGatePrepMs +
                                   profileGateMs + profileSwigluConvertMs + profileDownPrepMs + profileDownMs +
                                   profileReduceMs + profileOutputMs + profileAvx2Ms;
                    printf("[fastllm-profile-numas-moe] small_batch bs=%d topk=%d experts=%d register=%.3f resize=%.3f input=%.3f gate_prep=%.3f gate_swiglu=%.3f swiglu_convert=%.3f down_prep=%.3f down=%.3f reduce=%.3f output=%.3f avx2=%.3f total=%.3f\n",
                           bs, topk, profileExpertCalls, profileRegisterMs, profileResizeMs, profileInputMs,
                           profileGatePrepMs, profileGateMs, profileSwigluConvertMs, profileDownPrepMs,
                           profileDownMs, profileReduceMs, profileOutputMs, profileAvx2Ms, total);
                    fflush(stdout);
                }
            }
            }
#ifdef USE_CUDA
            if (returnDecodeOutputToCuda) {
                output.ToDevice(
                    DataDevice::CUDA,
                    std::vector<int>{cudaDeviceId}, false);
                output.Allocate(false);
                AssertInFastLLM(
                    output.cudaData != nullptr &&
                    FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                        output.cudaData, cpuOutput->cpuData,
                        output.GetBytes()),
                    "NUMA MergeMOE failed to enqueue the decode output "
                    "H2D copy.");
                fastllmMoeDataManagerNumas.RecordDecodeOutputCopy(
                    cudaDeviceId);
            }
#endif
        } else {
            int bs = input.dims[0];
            int m = weightsBatch / 2 - 1; // num experts
            // prefill 分阶段计时：定位 assist 卡带来的额外串行开销。
            auto phaseClock = std::chrono::steady_clock::now();
            double phaseStageMs = 0.0, phaseLimitMs = 0.0, phasePrepMs = 0.0;
            double phaseCpuMs = 0.0, phaseJoinMs = 0.0, phaseReduceMs = 0.0;
            auto phaseLap = [&](double &bucket) {
                if (!profileDetail) {
                    return;
                }
                auto now = std::chrono::steady_clock::now();
                bucket += std::chrono::duration<double, std::milli>(
                    now - phaseClock).count();
                phaseClock = now;
            };
            auto &moeConfig = MoeEnvConfig::GetInstance();
            int expertLimit = moeConfig.GetExpertLimit();
            bool hasExpertLimitOverride = moeConfig.HasExpertLimitOverride();
            bool gpuPrefill = moeConfig.GetGpuPrefill();
#ifdef USE_CUDA
            std::vector<NumasMoeCudaInputReplica> cudaInputReplicas =
                GetNumasMoeCudaInputReplicas(rawInput);
            // 输入延迟搬运的目标卡；worker 线程负责把数据搬上去。
            std::unordered_set<int> deferredStagingDevices;
            // Decode prefetch has no independent fallback event.
            const bool assistStagingReady =
                assistSourceEvent != nullptr &&
                assistHostReadyEvent != nullptr &&
                assistPinnedInputHost != nullptr &&
                rawInput.cudaData != nullptr;
            // Supplement missing TP or serial-device-map replicas only when
            // the input already owns at least one valid CUDA mirror.  A
            // CPU-only tensor must not be promoted to GPU merely because
            // process-global CUDA device state still contains ids from an
            // earlier op.
            if (gpuPrefill && input.cpuData != nullptr &&
                !cudaInputReplicas.empty()) {
                const int preferredDevice =
                    GetNumasMoePreferredCudaDevice(rawInput);
                std::vector<int> assistDevices =
                    GetNumasMoeCudaAssistDevices();
                std::unordered_set<int> presentDevices;
                for (const auto &replica : cudaInputReplicas) {
                    presentDevices.insert(replica.deviceId);
                }
                for (int device : assistDevices) {
                    if (presentDevices.count(device) != 0) {
                        continue;
                    }
                    // 关键路径优化：默认路径在这里 waitForCpuInput() 之后做一次
                    // 同步 H2D，等于把「等 D2H 落地」+「42 MB 上卡」串在每层
                    // 主线程上。异步路径只分配副本缓冲，
                    // 真正的搬运由该卡的 worker 线程在自己的 per-thread stream
                    // 上异步发起，与 root 卡的专家计算和 CPU 专家并行。
                    if (assistStagingReady) {
                        Data *staged = fastllmMoeDataManagerNumas.
                            EnsureGpuInputReplica(input, device);
                        cudaInputReplicas.push_back(
                            {device, staged->cudaData});
                        deferredStagingDevices.insert(device);
                    } else {
                        waitForCpuInput();
                        Data *staged = fastllmMoeDataManagerNumas.
                            StageGpuInputReplica(input, device);
                        cudaInputReplicas.push_back(
                            {device, staged->cudaData});
                    }
                    presentDevices.insert(device);
                }
                // The first replica owns the final partial output.  Keep it on
                // the CUDA device that produced this layer's activation so a
                // serial layer on cuda:1 does not reduce to cuda:0 and then
                // immediately copy the result back.
                SortNumasMoeCudaInputReplicas(
                    cudaInputReplicas, preferredDevice);
            }
            if (cudaInputReplicas.empty()) {
                gpuPrefill = false;
            }
#else
            gpuPrefill = false;
#endif
            if (gpuPrefill && !CanUseCudaMoePrefill(input.dataType, weights, weightsBatch)) {
                gpuPrefill = false;
            }
            phaseLap(phaseStageMs);

            if (profileDetail) {
                printf(
                    "[Fastllm] NUMA MoE decision layer=%d gpu_prefill=%d "
                    "replicas=%zu\n",
                    layer, gpuPrefill,
#ifdef USE_CUDA
                    cudaInputReplicas.size()
#else
                    (size_t)0
#endif
                );
                fflush(stdout);
            }

            if (!gpuPrefill) {
                expertLimit = INT_MAX; // 不使用GPU时，所有专家都由CPU处理
            }

            // 构建 expertTasks，用于根据 expertLimit 生成专家集合
            std::vector <std::vector <std::pair <int, float> > > expertTasks;
            expertTasks.resize(m + 1);
            for (int b = 0; b < bs; b++) {
                expertTasks[0].push_back(std::make_pair(b, sharedScale));
                for (int j = 0; j < topk; j++) {
                    int expertIdx = indexData[b * topk + j];
                    float value = scoreData[b * topk + j];
                    expertTasks[expertIdx + 1].push_back(std::make_pair(b, value));
                }
            }
            std::vector<bool> residentExperts(m+1, false);
            bool allCacheOwners = false;
#ifdef USE_CUDA
            std::vector<std::vector<uint8_t>> residentByDevice(
                cudaInputReplicas.size(), std::vector<uint8_t>(m+1, 0));
            std::vector<int> cacheOwnerRanks(cudaInputReplicas.size(), 0);
            std::vector<int> cacheOwnerCounts(cudaInputReplicas.size(), 1);
            if (gpuPrefill) {
                for (size_t i = 0; i < cudaInputReplicas.size(); ++i) {
                    FastllmCudaSetDevice(cudaInputReplicas[i].deviceId);
                    FastllmCudaMoePrefillResidents view;
                    const bool nativeGlm = deepSeekV4Mode && activationQuantBlock == 128 &&
                        input.dataType == BFLOAT16 && weights[2] &&
                        (weights[2]->dataType == NVFP4_BLOCK_16_E4M3_PACKED ||
                         weights[2]->dataType == DATA_GGUF_FORMAT ||
                         weights[2]->dataType == FP8_E4M3_BLOCK_128);
                    if (!FastllmCudaGetMoePrefillResidents(weights, m, view,
                            nativeGlm && (i == 0 || weights[2]->dataType == DATA_GGUF_FORMAT))) continue;
                    if (!view.sharedWeights) {
                        bool groupedSupported = false;
                        if (view.weightType == DATA_GGUF_FORMAT) {
#ifndef USE_ROCM
                            if (nativeGlm) groupedSupported = fastllm_gguf_mmq::Glm5GroupedWorkspaceBytes(
                                view.gateType, view.downType, bs, view.hidden, view.inter, m, topk) != 0;
                            else if (deepSeekV4Mode && activationQuantBlock == 32)
                                groupedSupported = FastllmCudaV41GGUFStreamedSupported(
                                    view.gateType, view.downType, bs, view.hidden, view.inter, m, topk);
                            else
#endif
                            groupedSupported = FastllmCudaMoeGGUFGroupedWorkspaceBytes(view.gateType,
                                view.downType, bs, view.hidden, view.inter, m, topk) != 0;
                        }
                        if (view.weightType == DATA_GGUF_FORMAT ? !groupedSupported : !nativeGlm) continue;
                    }
                    cacheOwnerRanks[i] = view.ownerRank;
                    cacheOwnerCounts[i] = view.ownerCount;
                    for (int e = 1; e <= m; ++e) {
                        const bool resident = view.weights[2*(e-1)] != nullptr;
                        residentByDevice[i][e] = resident;
                        residentExperts[e] = residentExperts[e] || resident;
                    }
                }
                FastllmCudaSetDevice(cudaInputReplicas.front().deviceId);
                // Preserve placement flexibility for PP and partial deployments.
                // When all EP owners participate, sending a hot expert to an
                // assist device would re-upload the same weight on every chunk.
                const int participants = int(cudaInputReplicas.size());
                allCacheOwners = participants > 1 &&
                    std::all_of(cacheOwnerCounts.begin(), cacheOwnerCounts.end(),
                                [=](int n) { return n == participants; }) &&
                    std::set<int>(cacheOwnerRanks.begin(), cacheOwnerRanks.end()).size() == cudaInputReplicas.size();
            }
            const bool groupedFp8 = deferHostInput && allCacheOwners;
#endif
            // Feed back whole parallel calls, keyed by the actual weight formats
            // and CPU geometry. Mixed GGUF layers must not share a synthetic
            // single-expert curve simply because their matrix sizes match.
            const auto hybridMath = !deepSeekV4Mode ? HybridMoeMath::Standard :
                activationQuantBlock == 32 ? HybridMoeMath::DeepSeekV41 : HybridMoeMath::Glm5;
            const bool measuredNativePrefill = HybridMoeMeasuredNativePrefill(weights[2], weights[3], hybridMath);
            const bool allowResidentMigration = measuredNativePrefill && !allCacheOwners;
            const bool measuredV41GGUF = hybridMath == HybridMoeMath::DeepSeekV41 &&
                weights[2] && weights[3] && weights[2]->dataType == DATA_GGUF_FORMAT &&
                weights[3]->dataType == DATA_GGUF_FORMAT;
            const bool measuredPrefill = measuredNativePrefill || measuredV41GGUF || (weights[2] && weights[3] &&
                (!deepSeekV4Mode || activationQuantBlock == 128) &&
                weights[2]->dataType == DATA_GGUF_FORMAT);
            const bool autoExpertLimit = assistConfig.autoExpertLimit || measuredPrefill;
            const bool balanceGpu = assistConfig.balance || measuredPrefill;
            NumasMoeDeviceSpeedTracker *speedTracker = nullptr;
            if (gpuPrefill && (autoExpertLimit || balanceGpu)) {
                speedTracker = &NumasMoeDeviceSpeedTracker::GetInstance({
                    int(input.dataType), int(output.dataType), input.dims[1],
                    weights[2] ? weights[2]->dims[0] : 0, topk, GetThreads(),
                    weights[2] ? int(weights[2]->numasData.size()) : 0,
                    weights[2] ? int(weights[2]->dataType) : -1,
                    weights[3] ? int(weights[3]->dataType) : -1,
                    weights[2] ? weights[2]->ggmlType : -1,
                    weights[3] ? weights[3]->ggmlType : -1,
                    // V4.1's 128-row SWA tail must not train the full-chunk
                    // cost model, or vice versa.
                    (measuredNativePrefill || measuredV41GGUF) ? bs : 0});
            }
            std::vector<int> cpuProbeExperts;
            // Respect an explicit FT_EXPERT_LIMIT override and skip the dynamic
            // CPU/GPU expert split benchmark in that case.
            if (gpuPrefill && !hasExpertLimitOverride) {
#ifdef USE_CUDA
                // Prefer actual parallel-call timings. Native formats retain
                // synthetic calibration until full calls provide CPU samples:
                // their fixed output-preparation cost dominates a tiny probe.
                int measuredLimit = 0;
                if (autoExpertLimit) {
                    std::vector<int> gpuDevices;
                    for (const auto &replica : cudaInputReplicas) {
                        gpuDevices.push_back(replica.deviceId);
                    }
                    double predictCpuMs = 0.0, predictGpuMs = 0.0;
                    measuredLimit = speedTracker->PredictExpertLimit(
                            expertTasks, weights, weightsBatch, gpuDevices,
                            2, &predictCpuMs, &predictGpuMs, residentByDevice, allowResidentMigration);
                    // Single-expert calibration cannot model batched FP8 GEMMs
                    // or parallel uploads. Bootstrap with the smallest misses
                    // and use actual layer timings for subsequent splits.
                    if (measuredLimit <= 0 && (!measuredNativePrefill || groupedFp8)) {
                        measuredLimit = ComputeNumasMoeProbeExpertLimit(
                            expertTasks, weights, weightsBatch, 2, residentExperts);
                        // Avoid sending a large tied set to CPU just to probe it.
                        if (groupedFp8) measuredLimit = std::min(measuredLimit, 2);
                    } else if (!measuredNativePrefill) {
                        cpuProbeExperts = speedTracker->SelectCpuProbe(
                            expertTasks, weights, weightsBatch, residentExperts, measuredLimit);
                    }
                    if (profileDetail) {
                        printf(
                            "[fastllm-profile-numas-moe-assist] layer=%d "
                            "measured_limit=%d predict_cpu=%.2fms "
                            "predict_gpu=%.2fms\n",
                            layer, measuredLimit, predictCpuMs,
                            predictGpuMs);
                        fflush(stdout);
                    }
                }
                if (measuredLimit > 0) {
                    expertLimit = measuredLimit;
                } else {
                    const NumasMoeCudaInputReplica &profileReplica =
                        cudaInputReplicas.front();
                    if (deferHostInput) waitForCpuInput();
                    FastllmCudaSetDevice(profileReplica.deviceId);
                    Data profileInput(
                        input.dataType, input.dims,
                        DataDevice::CPU, input.cpuData);
                    profileInput.cudaData = profileReplica.cudaData;
                    profileInput.cudaDataBorrowed = true;
                    profileInput.dataDeviceIds = {profileReplica.deviceId};
                    LockNumasMoePipelineCpu();
                    expertLimit =
                        MoeExpertSpeedEstimator::GetInstance().GetDynamicExpertLimit(
                            profileInput, output, w1, w2, w3,
                            weights, biass, weightsBatch, topk, sharedScale,
                            expertTasks, expertLimit,
                            (int)cudaInputReplicas.size()
                        );
                }
#endif
            }
            phaseLap(phaseLimitMs);
            // 根据 expertLimit 阈值生成 cpuExperts / gpuExperts 集合
            std::unordered_set<int> cpuExperts, gpuExperts;
            for (int e = 0; e < (int)expertTasks.size(); e++) {
                if (weights[e * 2] == nullptr) {
                    continue;
                }
                if (expertTasks[e].empty()) continue;
                if ((!residentExperts[e] || allowResidentMigration) && (int)expertTasks[e].size() < expertLimit) {
                    cpuExperts.insert(e);
                } else {
                    gpuExperts.insert(e);
                }
            }
            for (int e : cpuProbeExperts) {
                gpuExperts.erase(e);
                cpuExperts.insert(e);
            }
#ifdef USE_CUDA
            // A tiny CPU partition still transfers two entire activations.
            // Compare against the busiest owner, as the GPUs stage their
            // cold weights concurrently on independent copy streams.
            if (groupedFp8 && !hasExpertLimitOverride &&
                cpuProbeExperts.empty() && !cpuExperts.empty() && !cpuExperts.count(0) && !gpuExperts.empty()) {
                std::vector<size_t> bytes(cudaInputReplicas.size());
                for (int e : cpuExperts) {
                    bytes[(e - 1) % bytes.size()] += weights[2 * e]->GetBytes() + weights[2 * e + 1]->GetBytes();
                }
                if (*std::max_element(bytes.begin(), bytes.end()) <= 2 * input.GetBytes()) {
                    gpuExperts.insert(cpuExperts.begin(), cpuExperts.end());
                    cpuExperts.clear();
                }
            }
#endif
            // Keep device/CPU partial sums in FP32. Casting each partition to
            // BF16 makes the numerical result depend on the adaptive split.
            // The native V4.1 path already rounds each expert before reduction.
            const bool floatPartials = gpuPrefill && !gpuExperts.empty() &&
                deepSeekV4Mode && activationQuantBlock == 32 &&
                input.dataType == BFLOAT16 && output.dataType == BFLOAT16 &&
                weights[2] && (weights[2]->dataType == NVFP4_BLOCK_32_E8M0 ||
                               weights[2]->dataType == NVFP4);
            Data &partialOutput = floatPartials ? fastllmMoeDataManagerNumas.prefillFloatOutput : output;
            if (floatPartials) {
                partialOutput.dataType = FLOAT32;
                partialOutput.UpdateUnitSize();
                partialOutput.Resize(output.dims);
            }
            uint8_t *cpuOutputPinned = nullptr;
#ifdef USE_CUDA
            int gpuId = -1;
            std::vector<std::unordered_set<int> > gpuExpertSets;
            std::vector<size_t> gpuExpertLoads;
            std::vector<std::unique_ptr<Data> > gpuInputAliases;
            std::vector<std::unique_ptr<Data> > gpuOutputPartials;
            std::vector<std::function<void()>> prefillGpuTasks;
            std::vector<int> prefillDevices{-1}; // Keep the CPU pool on the caller.
            void *cpuOutputStaging = nullptr;
            void *cpuOutputCopyStream = nullptr;
            // 每个 assist worker 的归约落地缓冲（在 root 卡上）与完成事件。
            std::vector<void *> assistReduceTargets;
            std::vector<void *> assistPartialEvents;
            if (gpuPrefill && !gpuExperts.empty()) {
                int gpuWorkerCount = (int)cudaInputReplicas.size();
                assistReduceTargets.assign(gpuWorkerCount, nullptr);
                assistPartialEvents.assign(gpuWorkerCount, nullptr);
                const size_t outputBytes = partialOutput.GetBytes();
                gpuExpertSets.resize(gpuWorkerCount);
                gpuExpertLoads.assign(gpuWorkerCount, 0);

                std::vector<int> orderedGpuExperts(
                    gpuExperts.begin(), gpuExperts.end());
                std::sort(
                    orderedGpuExperts.begin(), orderedGpuExperts.end(),
                    [&](int a, int b) {
                        if (expertTasks[a].size() != expertTasks[b].size()) {
                            return expertTasks[a].size() >
                                expertTasks[b].size();
                        }
                        return a < b;
                    });
                // 每个专家在某张卡上的代价 ≈ 该卡的「每专家实测毫秒」。专家
                // 权重的 H2D 是主导项，与 route 数几乎无关，所以按实测耗时
                // 分配等价于按各卡实际带宽分配。没有样本时退回原来的均分。
                std::vector<double> workerUnitCost(gpuWorkerCount, 1.0);
                bool useMeasuredCost = false;
                if (balanceGpu && gpuWorkerCount > 1) {
                    useMeasuredCost = true;
                    for (int i = 0; i < gpuWorkerCount; i++) {
                        double cost = speedTracker->GetMsPerExpert(
                            cudaInputReplicas[i].deviceId);
                        if (cost <= 0.0) {
                            useMeasuredCost = false;
                            break;
                        }
                        workerUnitCost[i] = cost;
                    }
                }
                std::vector<double> predictedMs(gpuWorkerCount, 0.0);
                for (int expert : orderedGpuExperts) {
                    int worker = -1;
                    for (int i = 0; i < gpuWorkerCount; ++i) {
                        if (residentExperts[expert] && !allowResidentMigration && !residentByDevice[i][expert]) continue;
                        if (!residentExperts[expert] && cacheOwnerCounts[i] > 1 &&
                            (expert - 1) % cacheOwnerCounts[i] != cacheOwnerRanks[i]) continue;
                        if (worker < 0 || predictedMs[i] < predictedMs[worker]) worker = i;
                    }
                    // A disabled/unavailable owner cache must not prevent a
                    // streamed miss from running on another participating GPU.
                    if (worker < 0 && !residentExperts[expert])
                        worker = std::min_element(predictedMs.begin(), predictedMs.end()) - predictedMs.begin();
                    AssertInFastLLM(worker >= 0, "NUMA prefill lost resident expert owner.");
                    gpuExpertSets[worker].insert(expert);
                    gpuExpertLoads[worker] += expertTasks[expert].size();
                    predictedMs[worker] += useMeasuredCost ? workerUnitCost[worker] : expertTasks[expert].size();
                }

                gpuId = cudaInputReplicas.front().deviceId;
                FastllmCudaSetDevice(gpuId);
                partialOutput.ToDevice(
                    DataDevice::CUDA, std::vector<int>{gpuId}, false);
                partialOutput.Allocate(false);
                AssertInFastLLM(
                    partialOutput.cudaData != nullptr &&
                    GetPointerDeviceId(partialOutput.cudaData) == gpuId,
                    "NumasMergeMOE failed to allocate the root GPU partial output.");

                gpuInputAliases.reserve(gpuWorkerCount);
                gpuOutputPartials.reserve(gpuWorkerCount);
                for (int i = 0; i < gpuWorkerCount; i++) {
                    const NumasMoeCudaInputReplica &replica =
                        cudaInputReplicas[i];
                    std::unique_ptr<Data> inputAlias(new Data(
                        input.dataType, input.dims,
                        DataDevice::CUDA, replica.cudaData));
                    inputAlias->cudaDataBorrowed = true;
                    inputAlias->dataDeviceIds = {replica.deviceId};
                    inputAlias->strides = input.strides;
                    gpuInputAliases.push_back(std::move(inputAlias));

                    if (i == 0) {
                        std::unique_ptr<Data> outputAlias(new Data(
                            partialOutput.dataType, partialOutput.dims,
                            DataDevice::CUDA, partialOutput.cudaData));
                        outputAlias->cudaDataBorrowed = true;
                        outputAlias->dataDeviceIds = {replica.deviceId};
                        gpuOutputPartials.push_back(std::move(outputAlias));
                    } else {
                        std::unique_ptr<Data> outputPartial(
                            new Data(partialOutput.dataType, partialOutput.dims));
                        outputPartial->dataDevice = DataDevice::CUDA;
                        outputPartial->dataDeviceIds = {replica.deviceId};
                        FastllmCudaSetDevice(replica.deviceId);
                        outputPartial->Allocate(false);
                        gpuOutputPartials.push_back(
                            std::move(outputPartial));
                    }
                }

                // 归约落地缓冲与完成事件都提前在主线程准备好（分配走 CUDA
                // 内存池，跨层复用），worker 线程里只发拷贝、不做分配；
                // assistResources 的表项也在这里建好，worker 只做查找。
                if (gpuWorkerCount > 1) {
                    for (int i = 1; i < gpuWorkerCount; i++) {
                        const int assistDevice =
                            cudaInputReplicas[i].deviceId;
                        assistReduceTargets[i] = fastllmMoeDataManagerNumas.
                            EnsureAssistReduceStaging(
                                assistDevice, gpuId, outputBytes);
                        assistPartialEvents[i] = fastllmMoeDataManagerNumas.
                            EnsureAssistPartialReadyEvent(assistDevice);
                    }
                    FastllmCudaSetDevice(gpuId);
                }

                if (profileDetail) {
                    size_t cpuRoutes = 0;
                    for (int expert : cpuExperts) {
                        cpuRoutes += expertTasks[expert].size();
                    }
                    printf(
                        "[Fastllm] NUMA MoE prefill layer=%d limit=%d "
                        "cpu_experts=%d cpu_routes=%zu",
                        layer, expertLimit, (int)cpuExperts.size(),
                        cpuRoutes);
                    for (int i = 0; i < gpuWorkerCount; i++) {
                        printf(
                            " gpu%d_experts=%d gpu%d_routes=%zu",
                            cudaInputReplicas[i].deviceId,
                            (int)gpuExpertSets[i].size(),
                            cudaInputReplicas[i].deviceId,
                            gpuExpertLoads[i]);
                    }
                    printf("\n");
                    fflush(stdout);
                }

                assistPartialEvents[0] = fastllmMoeDataManagerNumas.EnsureAssistPartialReadyEvent(gpuId);
                prefillGpuTasks.reserve(gpuWorkerCount);
                for (int i = 0; i < gpuWorkerCount; i++) {
                    int workerDevice = cudaInputReplicas[i].deviceId;
                    // 尺寸在主线程算好传进去：worker 里不再读 input / partialOutput
                    // 的 dims，避免与主线程的 CPU 分支并发访问同一个 Data。
                    const size_t workerInputBytes = input.GetBytes();
                    const size_t workerOutputBytes = outputBytes;
                    auto gpuTask = [&, i, workerDevice, workerInputBytes, workerOutputBytes,
                                    scratch = CudaPrefillReservationScope::ForWorker(workerDevice)]() {
                        FastllmCudaSetDevice(workerDevice);
                        CudaPrefillReservationScope reservation(&scratch);
                        // 输入搬运：主线程只分配了副本缓冲，这里在本线程的
                        // per-thread stream 上排队，与 root 卡的专家计算和
                        // 主线程的 CPU 专家完全并行。后续 compute 走同一条
                        // stream，顺序天然保证，不需要任何主机侧同步。
                        if (deferredStagingDevices.count(workerDevice) != 0) {
                            const size_t inputBytes = workerInputBytes;
                            void *replicaData =
                                cudaInputReplicas[i].cudaData;
                            FastllmCudaCurrentThreadStreamWaitEvent(
                                assistSourceEvent);
                            if (!FastllmCudaMemcpyPeerAsyncCurrentThread(
                                    workerDevice, replicaData,
                                    cudaDeviceId, rawInput.cudaData,
                                    inputBytes)) {
                                if (deferHostInput) enqueueHostInput();
                                FastllmCudaCurrentThreadStreamWaitEvent(
                                    assistHostReadyEvent);
                                AssertInFastLLM(
                                    FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                                        replicaData, assistPinnedInputHost,
                                        inputBytes),
                                    "NUMA MergeMOE failed to stage the assist "
                                    "input replica.");
                            }
                            // 只在 worker 线程内等 staging 落地：主线程与 root
                            // 卡都不受影响，但下面的耗时采样就只包含真正的专家
                            // 计算，不会把 staging 记到这张卡的「每专家毫秒」上
                            // （否则 assist 卡会被误判成慢卡而越分越少）。
                            FastllmCudaSyncCurrentThreadStream();
                        }
                        const auto workerStart = speedTracker
                            ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{};
                        // RegisterNumas converts source FP8/NVFP4 weights in
                        // place, including the interleaved gate/up layout
                        // required by V4.1's activation kernel. Normalize CUDA
                        // experts before their first hybrid-prefill use, so a
                        // later one-token CPU decode cannot change the kernel
                        // (and output) of an identical prefill.  Do this in
                        // the existing GPU worker so its one-time packing is
                        // overlapped with the disjoint CPU expert work.
                        // Packed block-16 NVFP4 (including GLM) still stores
                        // gate/up in separate halves before NUMA registration.
                        // The CUDA worker consumes interleaved rows even on
                        // the first request; quantized packing alone does not
                        // establish that gate/up layout.
                        for (int e : gpuExpertSets[i]) {
                            Data *gateUpWeight = weights[e * 2];
                            Data *downWeight = weights[e * 2 + 1];
                            if (gateUpWeight != nullptr &&
                                (gateUpWeight->dataType == DataType::FP8_E4M3 ||
                                 IsNumasGroupedNVFP4Weight(gateUpWeight) ||
                                 (deepSeekV4Mode && activationQuantBlock == 32 &&
                                  gateUpWeight->dataType == DataType::NVFP4)) &&
                                gateUpWeight->numasData.empty() &&
                                gateUpWeight->cpuData != nullptr) {
                                RegisterNumas(
                                    gateUpWeight, "linearSwiglu");
                            }
                            if (downWeight != nullptr &&
                                (downWeight->dataType == DataType::FP8_E4M3 ||
                                 IsNumasGroupedNVFP4Weight(downWeight) ||
                                 (deepSeekV4Mode && activationQuantBlock == 32 &&
                                  downWeight->dataType == DataType::NVFP4)) &&
                                downWeight->numasData.empty() &&
                                downWeight->cpuData != nullptr) {
                                RegisterNumas(
                                    downWeight, "linearColumn");
                            }
                        }
                        DoCudaMergeMOEFromCPU(
                            *gpuInputAliases[i], *gpuOutputPartials[i],
                            index, score, w1, w2, w3, weights, biass,
                            sharedScale, true, gpuExpertSets[i], true,
                            MoeGateSwiglu, deepSeekV4Mode, swigluLimit, activationQuantBlock, quantizeSharedExpert,
                            workerDevice == cudaDeviceId);
                        if (speedTracker) {
                            speedTracker->RecordGpu(
                                workerDevice, (int)gpuExpertSets[i].size(),
                                std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() -
                                    workerStart).count());
                        }
                        // 归约的跨卡传输也在 worker 线程里发起：DoCuda... 返回
                        // 时本卡的 partial 已经算完，这一步与 root 卡的剩余
                        // 专家、以及主线程的 CPU 专家重叠。主线程只需要在
                        // root stream 上等这个事件，然后做一次 AddTo。
                        if (i > 0 && assistReduceTargets[i] != nullptr) {
                            const size_t outputBytes = workerOutputBytes;
                            if (FastllmCudaMemcpyPeerAsyncCurrentThread(
                                    gpuId, assistReduceTargets[i],
                                    workerDevice,
                                    gpuOutputPartials[i]->cudaData,
                                    outputBytes)) {
                                FastllmCudaEventRecordCurrentThread(
                                    assistPartialEvents[i]);
                                // 线程退出时 per-thread 默认流上还挂着这次
                                // 拷贝，语义上不可依赖，这里显式排空。传输
                                // 本身仍与主线程的 CPU 专家、root 卡的剩余
                                // 专家并行，只是不再跨越线程生命周期。
                                FastllmCudaSyncCurrentThreadStream();
                            } else {
                                // 没有 peer 通路：pinned host 中转，全部在本
                                // 线程内完成。事件置空，主线程直接读缓冲。
                                uint8_t *bounce =
                                    fastllmMoeDataManagerNumas.
                                        EnsureAssistBounceHost(
                                            workerDevice, outputBytes);
                                AssertInFastLLM(
                                    FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                                        bounce,
                                        gpuOutputPartials[i]->cudaData,
                                        outputBytes),
                                    "NUMA MergeMOE failed to read back the "
                                    "assist partial output.");
                                FastllmCudaSyncCurrentThreadStream();
                                FastllmCudaSetDevice(gpuId);
                                FastllmCudaCopyFromPinnedHostToDevice(
                                    assistReduceTargets[i], bounce,
                                    outputBytes);
                                FastllmCudaSetDevice(workerDevice);
                                assistPartialEvents[i] = nullptr;
                            }
                        }
                        if (i == 0) {
                            // Native experts may leave the final BF16 cast in
                            // flight. A finished host task is not GPU completion.
                            FastllmCudaEventRecordCurrentThread(assistPartialEvents[0]);
                        }
                    };
                    prefillDevices.push_back(workerDevice);
                    prefillGpuTasks.emplace_back(std::move(gpuTask));
                }
            }
            phaseLap(phasePrepMs);
#endif
            auto runCpuPrefill = [&] {
#ifdef USE_CUDA
                if (!deferHostInput || !cpuExperts.empty())
#endif
                waitForCpuInput();
                if (!gpuPrefill || gpuExperts.empty()) {
                    ensureCpuOutput();
                }
                if (!cpuExperts.empty()) {
#ifdef USE_CUDA
                    if (gpuPrefill && !gpuExperts.empty()) {
                        cpuOutputPinned = fastllmMoeDataManagerNumas.EnsurePinnedOutput(partialOutput.GetBytes());
                    }
#endif
                    const auto cpuExpertStart = speedTracker
                        ? std::chrono::steady_clock::now()
                        : std::chrono::steady_clock::time_point{};
                    DoNumasMergeMOEOnCPU(
                        input, partialOutput, index, score, weights, biass,
                        sharedScale, weightsBatch, topk, cpuExperts, fastllmMoeDataManagerNumas,
                        cpuOutputPinned, swigluLimit, deepSeekV4Mode, activationQuantBlock, quantizeSharedExpert
                    );
                    if (speedTracker) {
                        size_t cpuRoutes = 0;
                        for (int expert : cpuExperts) {
                            cpuRoutes += expertTasks[expert].size();
                        }
                        speedTracker->RecordCpu(
                            cpuRoutes,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() -
                                cpuExpertStart).count());
                    }
#ifdef USE_CUDA
                    // CPU partial 直接写入 pinned buffer，再异步搬到复用的 GPU staging buffer。
                    if (gpuPrefill && !gpuExperts.empty() && cpuOutputPinned != nullptr) {
                        FastllmCudaSetDevice(gpuId);
                        size_t outputBytes = partialOutput.GetBytes();
                        cpuOutputStaging = fastllmMoeDataManagerNumas.EnsureGpuOutputStaging(outputBytes, gpuId);
                        cpuOutputCopyStream = fastllmMoeDataManagerNumas.EnsureGpuOutputCopyStream(gpuId);
                        FastllmCudaCopyFromPinnedHostToDeviceAsync(
                            cpuOutputStaging, cpuOutputPinned, outputBytes, cpuOutputCopyStream
                        );
                    }
#endif
                }
                phaseLap(phaseCpuMs);
            };
#ifdef USE_CUDA
            if (!prefillGpuTasks.empty()) {
                // Keep the NUMA pool and its placement context on the caller.
                // GPU workers retain their per-thread CUDA streams across layers.
                static thread_local PersistentWorkerGroup prefillWorkers;
                std::vector<std::exception_ptr> errors(prefillDevices.size());
                prefillWorkers.RunWithCaller(prefillDevices, [&](int rank) {
                    if (rank == 0) runCpuPrefill();
                    else {
                        try { prefillGpuTasks[rank - 1](); }
                        catch (...) {
                            FastllmCudaSetDevice(prefillDevices[rank]);
                            FastllmCudaSyncCurrentThreadStream();
                            throw;
                        }
                    }
                }, errors);
                // Drain both sides before propagating errors: every task borrows
                // this layer's input, partialOutput and routing metadata.
                for (const auto &error : errors) if (error) {
                    FastllmCudaSetDevice(cudaInputReplicas[0].deviceId);
                    for (void *event : assistPartialEvents)
                        if (event) FastllmCudaEventSynchronize(event);
                    std::rethrow_exception(error);
                }
            } else
#endif
            runCpuPrefill();
#ifdef USE_CUDA
            if (gpuPrefill && !gpuExperts.empty()) {
                // CPU jobs have joined, and the remaining operations use only
                // this stage's private staging and its exclusively owned GPU.
                if (numasMoePipelineCpuLock && numasMoePipelineCpuLock->owns_lock())
                    numasMoePipelineCpuLock->unlock();
                phaseLap(phaseJoinMs);
                FastllmCudaSetDevice(gpuId);
                FastllmCudaCurrentThreadStreamWaitEvent(assistPartialEvents[0]);
                Data gpuOutputAlias(
                    partialOutput.dataType, partialOutput.dims,
                    DataDevice::CUDA, partialOutput.cudaData);
                const bool pipelineOutput = gpuOutputPartials.size() == 1;
                if (cpuOutputStaging != nullptr) {
                    if (pipelineOutput) {
                        fastllmMoeDataManagerNumas.WaitPrefillOutputCopy(
                            cpuOutputCopyStream, gpuId);
                    } else {
                        FastllmCudaStreamSynchronize(cpuOutputCopyStream);
                    }
                    Data cpuOutputAlias(partialOutput.dataType, partialOutput.dims, DataDevice::CUDA, cpuOutputStaging);
                    FastllmCudaAddTo(gpuOutputAlias, cpuOutputAlias, 1.0f);
                }
                if (gpuOutputPartials.size() > 1) {
                    // Workers have copied each partial into its own root-device
                    // buffer. Join their streams before reducing those buffers.
                    for (int i = 1; i < (int)gpuOutputPartials.size(); i++) {
                        if (assistReduceTargets[i] == nullptr) continue;
                        if (assistPartialEvents[i] != nullptr) {
                            FastllmCudaCurrentThreadStreamWaitEvent(
                                assistPartialEvents[i]);
                        }
                        Data reduceAlias(
                            partialOutput.dataType, partialOutput.dims,
                            DataDevice::CUDA, assistReduceTargets[i]);
                        FastllmCudaAddTo(gpuOutputAlias, reduceAlias, 1.0f);
                    }
                }
                // 重叠路径把中间的每一次同步都省掉了，这里统一同步一次：
                // partial 与各 staging 缓冲要等归约真正读完才能释放/复用。
                if (pipelineOutput && cpuOutputStaging != nullptr) {
                    // The stage's next kernels follow this reduction on the
                    // same stream. Reuse/free of its private pinned output
                    // already waits for this event in EnsurePinnedOutput and
                    // ClearNumasMoeRuntimeCache, including shape changes.
                    if (!floatPartials) fastllmMoeDataManagerNumas.RecordDecodeOutputCopy(gpuId);
                } else if (cpuOutputStaging != nullptr ||
                           gpuOutputPartials.size() > 1) {
                    FastllmCudaSyncCurrentThreadStream();
                }
                partialOutput.dataDevice = DataDevice::CUDA;
                partialOutput.dataDeviceIds = {gpuId};
                for (int i = 1;
                     i < (int)gpuOutputPartials.size(); i++) {
                    FastllmCudaSetDevice(
                        cudaInputReplicas[i].deviceId);
                    gpuOutputPartials[i].reset();
                }
                FastllmCudaSetDevice(gpuId);
            }
            if (floatPartials) {
                FastllmCudaSetDevice(gpuId);
                output.ToDevice(DataDevice::CUDA, {gpuId}, false);
                output.Allocate(false);
                FastllmFloatToBF16(partialOutput.cudaData, output.cudaData, output.Count(0));
                // Clear/resize must also wait for the final cast to consume
                // the persistent FP32 scratch, including an all-GPU split.
                fastllmMoeDataManagerNumas.RecordDecodeOutputCopy(gpuId);
            }
#endif
            phaseLap(phaseReduceMs);
            if (profileDetail) {
                printf(
                    "[fastllm-profile-numas-moe-assist] layer=%d tokens=%d "
                    "stage=%.3f limit=%.3f prep=%.3f cpu=%.3f join=%.3f "
                    "reduce=%.3f total=%.3f\n",
                    layer, bs, phaseStageMs, phaseLimitMs, phasePrepMs,
                    phaseCpuMs, phaseJoinMs, phaseReduceMs,
                    phaseStageMs + phaseLimitMs + phasePrepMs + phaseCpuMs +
                        phaseJoinMs + phaseReduceMs);
                fflush(stdout);
            }
            return;
        }
    }
}
