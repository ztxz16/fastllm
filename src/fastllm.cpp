//
// Created by huangyuyang on 5/11/23.
//

#include "utils.h"

#include "fastllm.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
#include "devices/cuda/linear/packed-half-weights.h"
#endif
#include "utils/inference_trace.h"
#include "exl3.h"
#include "kvmem.h"

#include "utils/load_stage_timing.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#endif
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cuda/cudaworkspace.h"
#endif
#include "contextconfig.h"
#include "moe_cache_config.h"
#include "devices/disk/diskdevice.h"

#include "executor.h"

#include <cstring>
#include <cstdlib>
#include <cctype>
#include <cmath>
#include <cfloat>
#include <climits>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <queue>
#include <tuple>

#ifdef USE_MMAP
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#endif

#ifdef __aarch64__
#include <arm_neon.h>
#include "armMath.h"
#endif

#ifdef __AVX__
#include "immintrin.h"
#endif

#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#include "fastllm-multicuda.cuh"
#endif

#ifdef PY_API
#include <pybind11/embed.h>
namespace py = pybind11;
#endif

#include <mutex>

#include "gguf.h"
#include "basalt-i8.h"

namespace fastllm {
#ifdef USE_NUMAS
    void ReleaseNumasMoeWeightArena(Data *weight);
#endif
    extern BF16ToFP32Manager bf16tofp32;

    namespace {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        void ReleaseCudaMoeWeightCaches(Data &weight) {
            if (weight.dataType == DATA_GGUF_FORMAT || weight.dataType == NVFP4) {
                FastllmCudaReleaseMoeGGUFResident(&weight);
            } else if (weight.dataType == NVFP4_BLOCK_16_E4M3_PACKED && !weight.isFake) {
                ReleaseCudaPackedNvfp4Slots(weight);
            }
        }
#endif

        bool IsEnvValueTrueIgnoreCase(const char *env) {
            if (env == nullptr) {
                return false;
            }

            std::string value(env);
            for (char &c : value) {
                if (c >= 'A' && c <= 'Z') {
                    c = c - 'A' + 'a';
                }
            }
            return value == "1" || value == "on" || value == "true";
        }

        bool IsEnvValueEnabledUnlessFalseIgnoreCase(const char *env) {
            if (env == nullptr || env[0] == '\0') {
                return false;
            }

            std::string value(env);
            for (char &c : value) {
                if (c >= 'A' && c <= 'Z') {
                    c = c - 'A' + 'a';
                }
            }
            return value != "0" && value != "false" && value != "off" &&
                   value != "no" && value != "disable" && value != "disabled";
        }

        static void PrintDimsInline(const std::vector <int> &dims) {
            for (int dim : dims) {
                printf("%d ", dim);
            }
        }

        static void PrintBorderLine(char ch, int width = 70, const char *prefix = "") {
            printf("%s", prefix);
            for (int i = 0; i < width; i++) {
                putchar(ch);
            }
            printf("\n");
        }

        static void PrintTensorBlockTitle(const std::string &name) {
            PrintBorderLine('=');
            if (name.empty()) {
                printf("tensor\n");
            } else {
                printf("tensor: %s\n", name.c_str());
            }
        }

#ifdef USE_CUDA
        static void *CudaMallocForData(const Data &data, uint64_t bytes) {
            fastllm::LoadStageTiming &allocTiming = fastllm::GetLoadStageTiming();
            allocTiming.allocForDataCalls.fetch_add(1, std::memory_order_relaxed);
            fastllm::ScopedLoadTimer _allocTimer(allocTiming.allocForDataUs);
            if (data.cudaWorkspace) {
                AssertInFastLLM(!data.isModelWeight && !data.isKVCache &&
                    !data.isFake && !FastllmCudaGraphIsCapturingFast() &&
                    data.cudaWorkspace->Device() == FastllmCudaGetDevice(),
                    "CUDA scratch workspace cannot own persistent/captured tensors");
                return AllocateCudaWorkspace(data.cudaWorkspace, bytes);
            }
            if (data.isModelWeight && !data.directMemory) {
                // TP NVFP4 sources are retired after each layer is repacked.
                bool transientExpert = data.dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED &&
                    (data.tpLinearType == TP_LINEAR_ROW || data.tpLinearType == TP_LINEAR_COLUMN);
                return FastllmCudaMallocModelWeightGrouped(bytes, data.name,
                    transientExpert || data.cudaRepackSource, data.cudaRepackSource);
            }
            if (data.directMemory) {
                // 与下面走 FastllmCudaDirectMalloc 的分支条件严格一致：compact NVFP4
                // 专家分片由 split 显式置 directMemory=true，数量极大；优先走按层竞技场
                // （用户态切片），避免每专家一次 cudaMalloc 在满载卡上约 240us 的代价。
                if (void *arenaSlice = TryAllocateFromCudaWeightArena(bytes)) {
                    return arenaSlice;
                }
            }
            return data.directMemory ? FastllmCudaDirectMalloc(bytes) : FastllmCudaMalloc(bytes);
        }

        static bool CheckCudaMallocForData(const Data &data, void *&ptr,
                                           uint64_t bytes, const char *context,
                                           bool allowGraphCapturePlaceholder = false) {
            if (ptr != nullptr) {
                return true;
            }
            if (allowGraphCapturePlaceholder &&
                FastllmCudaGraphGetAllocationFailurePlaceholder(&ptr)) {
                return false;
            }
            std::string msg = "Error: cuda malloc failed in " + std::string(context) +
                              ". requestBytes = " + std::to_string(bytes) +
                              ", dataType = " + GetDataTypeName(data.dataType) + ", dims = [";
            for (int i = 0; i < (int)data.dims.size(); i++) {
                msg += (i == 0 ? "" : ", ") + std::to_string(data.dims[i]);
            }
            msg += "]";
            if (!data.name.empty()) {
                msg += ", name = " + data.name;
            }
            msg += ".\n";
            // Tensor-parallel ranks are worker threads in one process.  Waiting
            // for stdin here leaves peer ranks blocked in NCCL and makes an API
            // server look healthy while every request hangs.  Allocation
            // failure is not recoverable at this layer, so fail the complete TP
            // process promptly; the serving supervisor can restart it and
            // clients receive a connection failure instead of an infinite wait.
            fprintf(stderr, "FastLLM fatal CUDA allocation error: %s", msg.c_str());
            fflush(stdout);
            fflush(stderr);
            std::_Exit(EXIT_FAILURE);
        }

        static void CudaFreeForData(const Data &data, void *ptr) {
            if (data.cudaDataBorrowed && ptr == data.cudaData) {
                return;
            }
            if (data.directMemory) {
                FastllmCudaDirectFree(ptr);
            } else {
                FastllmCudaFree(ptr);
            }
        }
#endif

        static void PrintRangesInline(const std::vector <std::pair <int, int> > &ranges) {
            if (ranges.empty()) {
                printf("(no range)");
                return;
            }
            for (int i = 0; i < ranges.size(); i++) {
                if (i > 0) {
                    printf(" ");
                }
                printf("[%d, %d)", ranges[i].first, ranges[i].second);
            }
        }

        static int NormalizePrintAxis(int axis, int dimsLen) {
            if (dimsLen <= 0) {
                return axis;
            }
            return (axis % dimsLen + dimsLen) % dimsLen;
        }

        static bool TryConvertCpuDataToFloat(const Data &data, std::vector <float> &floatData) {
            if (data.cpuData == nullptr) {
                return false;
            }
            floatData.resize(data.Count(0));
            if (data.dataType == DataType::FLOAT32) {
                memcpy(floatData.data(), data.cpuData, data.Count(0) * sizeof(float));
                return true;
            } else if (data.dataType == DataType::FLOAT16) {
                for (int i = 0; i < floatData.size(); i++) {
                    floatData[i] = half_to_float(((uint16_t*)data.cpuData)[i]);
                }
                return true;
            } else if (data.dataType == DataType::BFLOAT16) {
                for (int i = 0; i < floatData.size(); i++) {
                    floatData[i] = bf16tofp32.dict[(((uint16_t*)data.cpuData)[i])];
                }
                return true;
            } else if (data.dataType == DataType::INT32) {
                for (int i = 0; i < floatData.size(); i++) {
                    floatData[i] = ((int32_t*)data.cpuData)[i];
                }
                return true;
            }
            return false;
        }

        static void PrintFloatDataPreview(const std::vector <float> &floatData,
                                          const std::vector <int> &dims,
                                          const char *linePrefix) {
            if (floatData.empty()) {
                printf("%s(empty)\n", linePrefix);
                return;
            }
            if (dims.empty()) {
                printf("%s%f\n", linePrefix, floatData[0]);
                return;
            }
            int m = dims.back();
            if (m <= 0) {
                printf("%s(empty)\n", linePrefix);
                return;
            }

            int n = (int)floatData.size() / m;
            if (n * m != (int)floatData.size()) {
                printf("%s(invalid layout)\n", linePrefix);
                return;
            }
            const int previewRows = 10;
            bool truncateRows = n > previewRows * 2;
            for (int i = 0; i < n; i++) {
                if (truncateRows && i == previewRows) {
                    printf("%s...\n", linePrefix);
                }
                if (truncateRows && i >= previewRows && i < n - previewRows) {
                    continue;
                }
                printf("%s", linePrefix);
                for (int j = 0; j < 3 && j < m; j++) {
                    printf("%f ", floatData[i * m + j]);
                }
                if (m > 3) {
                    printf("... ");
                    for (int j = 0; j < 3 && j < m; j++) {
                        printf("%f ", floatData[i * m + (m - 3 + j)]);
                    }
                }
                printf("\n");
            }
        }

        static void PrintCpuDataPreview(const Data &data, const char *linePrefix = "") {
            if (data.cpuData == nullptr) {
                printf("%s(cpu data is null)\n", linePrefix);
                return;
            }

            std::vector <float> floatData;
            if (!TryConvertCpuDataToFloat(data, floatData)) {
                printf("%s(unsupported data type: %s)\n", linePrefix, GetDataTypeName(data.dataType).c_str());
                return;
            }
            PrintFloatDataPreview(floatData, data.dims, linePrefix);
        }

        static void PrintSingleTensor(const Data &data, const std::vector <int> &shape, const char *linePrefix = "") {
            printf("%sshape: ", linePrefix);
            PrintDimsInline(shape);
            printf("\n%sdata:\n", linePrefix);
            PrintCpuDataPreview(data, linePrefix);
        }
    }

    std::map <std::string, int> defaultDeviceMap, defaultMoeDeviceMap, defaultLayeredMoeDeviceMap;
    int defaultMoeDeviceLayers = -1;
    std::string defaultNgramDevice = "cpu";
    Executor defaultExecutor;
    thread_local Executor *curExecutor = &defaultExecutor;

    static std::mutex globalLocker;
    static std::mutex modelLoadProgressLocker;
    static ModelLoadProgressCallback modelLoadProgressCallback;
    static int threads = 4;
    static AliveThreadPool *fastllmAliveThreadPool = nullptr;
    static bool lowMemMode = false;
    static bool kvCacheInCPU = false;
    static bool historyCacheInCPU = false;
    static bool cudaEmbedding = false;
    static bool cudaEmbeddingConfigured = false;
    static bool cudaSharedExpert = false;
    static int cudaSlabMB = 0;
    static std::atomic<uint64_t> moeCudaCacheBytes{0};
    static std::mutex moeCudaCacheDeviceMutex;
    static std::map<int, uint64_t> moeCudaCacheDeviceBytes;
    static std::atomic<uint64_t> moeCpuCacheBytes{0};
    static bool enableAMX = false;
    static int maxTokens = -1;
    static int defaultPageLen = 128;
    static float gpuMemRatio = 0.9f;
    // Executors update even empty tensors' placement metadata. Rank workers
    // must not concurrently mutate one process-wide optional-bias sentinel.
    static thread_local Data emptyData;

    void SetModelLoadProgressCallback(const ModelLoadProgressCallback &callback) {
        std::lock_guard<std::mutex> guard(modelLoadProgressLocker);
        modelLoadProgressCallback = callback;
    }

    void ClearModelLoadProgressCallback() {
        std::lock_guard<std::mutex> guard(modelLoadProgressLocker);
        modelLoadProgressCallback = nullptr;
    }

    void ReportModelLoadProgress(const std::string &stage,
                                 uint64_t current,
                                 uint64_t total,
                                 uint64_t completedBytes,
                                 uint64_t totalBytes) {
        ModelLoadProgressCallback callback;
        {
            std::lock_guard<std::mutex> guard(modelLoadProgressLocker);
            callback = modelLoadProgressCallback;
        }
        if (callback) {
            callback({stage, current, total, completedBytes, totalBytes});
        }
    }
    static FastllmEnv fastllmEnv;

    static std::map <DataType, int> DataTypeBits = {
        {DataType::FLOAT32, 32}, {DataType::BFLOAT16, 16}, {DataType::INT16, 16}, 
        {DataType::INT8, 8}, {DataType::INT4, 4}, {DataType::INT2, 2}, {DataType::BIT, 1}, 
        {DataType::FLOAT16, 16}, {DataType::INT4_NOZERO, 4}, {DataType::INT4_GROUP, 4},
        {DataType::FP8_E4M3, 8}, {DataType::INT2_GROUP, 2}, {DataType::BASE3_GROUP, 2},
        {DataType::NVFP4, 4}
    };

    FastllmEnv::FastllmEnv() {
        const char *activateNumaEnv = std::getenv("FASTLLM_ACTIVATE_NUMA");
        std::string activateNumaValue = activateNumaEnv ? activateNumaEnv : "";
        this->activateNuma = !activateNumaValue.empty() && activateNumaValue != "OFF";

        const char *numaThreadsEnv = std::getenv("FASTLLM_NUMA_THREADS");
        if (numaThreadsEnv != nullptr) {
            int value = atoi(numaThreadsEnv);
            if (value > 0) {
                this->numaThreads = value;
            }
        }

        const char *numasEnv = std::getenv("FASTLLM_NUMAS");
        if (numasEnv != nullptr) {
            int value = atoi(numasEnv);
            if (value > 0) {
                this->numas = value;
            }
        }

        const char *cudaSyncEnv = std::getenv("FASTLLM_CUDA_SYNC");
        this->cudaSync = cudaSyncEnv != nullptr && std::strcmp(cudaSyncEnv, "1") == 0;

        this->printLogits = IsEnvValueTrueIgnoreCase(std::getenv("FASTLLM_PRINT_LOGITS"));
        this->printProfile = IsEnvValueTrueIgnoreCase(std::getenv("FASTLLM_PRINT_PROFILE"));
        this->skipWarmup = IsEnvValueTrueIgnoreCase(std::getenv("FASTLLM_SKIP_WARMUP"));
        this->cudaGraph = IsEnvValueTrueIgnoreCase(std::getenv("FASTLLM_CUDA_GRAPH"));
        this->cudaMemCheck = IsEnvValueEnabledUnlessFalseIgnoreCase(std::getenv("FASTLLM_CUDA_MEM_CHECK"));
        this->cudaTriton = IsEnvValueTrueIgnoreCase(std::getenv("FASTLLM_CUDA_TRITON"));

        const char *useFusedTransferAttnEnv = std::getenv("FASTLLM_USE_FUSED_TRANSFER_ATTN");
        if (useFusedTransferAttnEnv != nullptr && std::strcmp(useFusedTransferAttnEnv, "0") == 0) {
            this->useFusedTransferAttn = false;
        }

        const char *useFusedGdnPrefillEnv = std::getenv("FASTLLM_USE_FUSED_GDN_PREFILL");
        if (useFusedGdnPrefillEnv != nullptr && std::strcmp(useFusedGdnPrefillEnv, "0") == 0) {
            this->useFusedGdnPrefill = false;
        }
    }

    const FastllmEnv &GetFastllmEnv() {
        return fastllmEnv;
    }

    void SetCudaGraph(bool v) {
        fastllmEnv.cudaGraph = v;
    }

    void PrintInstructionInfo() {
        std::string avx = "OFF", avx2 = "OFF", aarch64 = "OFF", neonFp16 = "OFF", neonDot = "OFF";
#ifdef __AVX__
        avx = "ON";
#endif
#ifdef __AVX2__
        avx2 = "ON";
#endif
#ifdef __aarch64__
        aarch64 = "ON";
#endif
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
        neonFp16 = "ON";
#endif
#ifdef __ARM_FEATURE_DOTPROD
        neonDot = "ON";
#endif
        printf("AVX: %s\n", avx.c_str());
        printf("AVX2: %s\n", avx2.c_str());
        printf("AARCH64: %s\n", aarch64.c_str());
        printf("Neon FP16: %s\n", neonFp16.c_str());
        printf("Neon DOT: %s\n", neonDot.c_str());
    }

    Data *GetEmptyData() {
        return &emptyData;
    }

    void SetCudaEmbedding(bool v) {
        cudaEmbedding = v;
        cudaEmbeddingConfigured = true;
    }

    bool GetCudaEmbedding() {
        // Graph mode supplies a default, but must not override an explicit
        // opt-out (for example --low_gpu_mem on a CPU-offloaded MoE model).
        return cudaEmbeddingConfigured ? cudaEmbedding : GetFastllmEnv().cudaGraph;
    }

    bool GetCudaEmbeddingRequested() {
        return cudaEmbedding;
    }

    void SetCudaSlabMB(int mb) {
        cudaSlabMB = std::max(0, mb);
#ifdef USE_CUDA
        FastllmCudaSetWeightSlabBytes((size_t)cudaSlabMB * 1024ULL * 1024ULL);
#endif
    }

    int GetCudaSlabMB() {
        return cudaSlabMB;
    }

    void SetMoeCudaCacheBytes(uint64_t bytes) {
        {
            std::lock_guard<std::mutex> lock(moeCudaCacheDeviceMutex);
            moeCudaCacheDeviceBytes.clear();
            moeCudaCacheBytes = bytes;
        }
        TrimDiskMoeCache();
    }

    uint64_t GetMoeCudaCacheBytes() {
        return moeCudaCacheBytes;
    }

    void SetMoeCudaCacheDeviceBytes(int device, uint64_t bytes) {
        std::lock_guard<std::mutex> lock(moeCudaCacheDeviceMutex);
        moeCudaCacheDeviceBytes[device] = bytes;
    }

    uint64_t GetMoeCudaCacheDeviceBytes(int device) {
        std::lock_guard<std::mutex> lock(moeCudaCacheDeviceMutex);
        auto it = moeCudaCacheDeviceBytes.find(device);
        return it == moeCudaCacheDeviceBytes.end() ? moeCudaCacheBytes.load() : it->second;
    }

    namespace {
        std::mutex moeCacheConfigMutex;
        MoeCacheConfig moeCacheConfig;
    }

    void SetMoeCacheConfig(const MoeCacheConfig &config) {
        config.Validate();
        std::lock_guard<std::mutex> lock(moeCacheConfigMutex);
        moeCacheConfig = config;
    }

    MoeCacheConfig GetMoeCacheConfig() {
        std::lock_guard<std::mutex> lock(moeCacheConfigMutex);
        return moeCacheConfig;
    }

    void SetMoeCpuCacheBytes(uint64_t bytes) {
        moeCpuCacheBytes = bytes;
        TrimDiskMoeCache();
    }

    uint64_t GetMoeCpuCacheBytes() {
        return moeCpuCacheBytes;
    }

    void SetCudaSharedExpert(bool v) {
        cudaSharedExpert = v;
    }

    bool GetCudaSharedExpert() {
        return cudaSharedExpert;
    }

    void SetKVCacheInCPU(bool v) {
        kvCacheInCPU = v;
    }

    void SetHistoryCacheInCPU(bool v) {
        historyCacheInCPU = v;
    }

    void SetAliveThreads(int t) {
#ifdef PY_API
        py::gil_scoped_release release;
#endif
        std::lock_guard<std::mutex> lock(globalLocker);
        t = std::max(1, t);
        if (fastllmAliveThreadPool != nullptr) {
            fastllmAliveThreadPool->ResizeThreads(t);
        }
        // NUMA discovery also sets a default during library initialization.
        // Record it without creating workers, so explicit/auto configuration
        // can replace it before the first CPU operation needs the pool.
        threads = t;
    }
    void SetThreads(int t) {
        SetAliveThreads(t);
    }

    void SetLowMemMode(bool m) {
    	lowMemMode = m;
    }

    bool GetKVCacheInCPU() {
        return kvCacheInCPU;
    }

    bool GetHistoryCacheInCPU() {
        return historyCacheInCPU;
    }

    bool GetLowMemMode() {
        return lowMemMode;
    }

    int GetThreads() {
        return threads;
    }

    extern CPUInstructInfo cpuInstructInfo;
    extern void InitAMX();
    void EnableAMX(bool enable) {
        enableAMX = enable && cpuInstructInfo.hasAMX;
        if (enableAMX) {
            InitAMX();
        }
    }

    bool GetEnableAMX() {
        return enableAMX;
    }

    void SetMaxTokens(int tokens) {
        maxTokens = tokens;
    }

    int GetMaxTokens() {
        return maxTokens;
    }

    void SetPageLen(int pageLen) {
        defaultPageLen = pageLen;
    }

    int GetPageLen() {
        return defaultPageLen;
    }

    void SetGpuMemRatio(float ratio) {
        gpuMemRatio = ratio;
    }

    float GetGpuMemRatio() {
        return gpuMemRatio;
    }

    AliveThreadPool *GetAlivePool() {
        std::lock_guard<std::mutex> lock(globalLocker);
        if (fastllmAliveThreadPool == nullptr) {
            fastllmAliveThreadPool = new AliveThreadPool(threads);
        }
        return fastllmAliveThreadPool;
    }

    std::map <DataType, std::vector <std::string> > dataTypeNames = {
        {DataType::FLOAT32, {"float32", "fp32"}}, {DataType::BFLOAT16, {"bfloat16", "bf16"}}, {DataType::INT16, {"int16"}}, 
        {DataType::INT8, {"int8"}}, {DataType::INT4, {"int4o"}}, {DataType::INT2, {"int2"}}, {DataType::BIT, {"bit"}}, 
        {DataType::FLOAT16, {"float16", "fp16", "half"}}, {DataType::INT4_NOZERO, {"int4"}}, {DataType::INT4_GROUP, {"int4g"}},
        {DataType::FP8_E4M3, {"float8", "fp8", "fp8_e4m3"}}, {DataType::INT2_GROUP, {"int2g"}}, {DataType::BASE3_GROUP, {"base3g"}},
        {DataType::INT32, {"int32"}}, {DataType::NVFP4, {"nvfp4", "fp4_e2m1"}}, {DataType::INT32PARAM, {"int32param"}},
        {DataType::FP4_E2M1, {"fp4_kv"}},
        {DataType::FP8_E4M3_BLOCK_128, {"fp8_e4m3_block_128"}}, {DataType::AWQ_4BIT_128, {"awq_4bit_128"}},
        {DataType::INT4_PERCHANNEL, {"int4_perchannel"}}, {DataType::FP8_E4M3_PERCHANNEL, {"fp8_e4m3_perchannel"}},
        {DataType::INT4_GROUP128, {"int4_group128"}}, {DataType::INT8_PERCHANNEL, {"int8_perchannel"}},
        {DataType::NVFP4_BLOCK_16, {"nvfp4_block_16"}},
        {DataType::NVFP4_BLOCK_16_PLANAR, {"nvfp4_block_16_planar"}},
        {DataType::NVFP4_BLOCK_16_E4M3_PACKED, {"nvfp4_block_16_e4m3_packed"}},
        {DataType::NVFP4_BLOCK_16_E8M0, {"nvfp4_block_16_e8m0"}},
        {DataType::NVFP4_BLOCK_16_E4M3, {"nvfp4_block_16_e4m3"}},
        {DataType::INT4_GROUP32, {"int4_group32"}},
        {DataType::EXL3, {"exl3"}},
        {DataType::NVFP4_BLOCK_32_E8M0, {"nvfp4_block_32_e8m0"}},
        {DataType::INF_INT8_PERCHANNEL, {"inf_int8_perchannel"}}, {DataType::INF_INT8_GROUP128, {"inf_int8_group128"}},
        {DataType::INF_INT8_GROUP32, {"inf_int8_group32"}},
        {DataType::DATA_AUTO_NONE, {"data_auto_none"}}, {DataType::DATA_AUTO_LINEAR, {"data_auto_linear"}},
        {DataType::DATA_AUTO_EMBEDDING, {"data_auto_embedding"}}, {DataType::DATA_AUTO_CONV, {"data_auto_conv"}},
        {DataType::DATA_AUTO_SOURCE, {"auto"}}
    };

    std::string GetDataTypeName(DataType type) {
        // This is a resident CUDA layout, so omit it from checkpoint dtype overrides.
        if (type == NVFP4_BLOCK_16_S884) return "nvfp4_block_16_s884";
        if (dataTypeNames.find(type) != dataTypeNames.end()) {
            return dataTypeNames[type][0];
        } else if (type >= DataType::DATA_GGUF_FORMAT && type < DataType::DATA_GGUF_FORMAT_END) {
            return "GGML Type " + std::string(ggml_type_name((ggml_type)((int)type - (int)DataType::DATA_GGUF_FORMAT)));
        } else {
            return "Type " + std::to_string((int)type);
        }
    }

    size_t GetNVFP4WeightBytes(size_t rows, size_t columns) {
        return rows * ((columns + 1) / 2);
    }

    size_t GetNVFP4ScaleBytes(size_t rows, size_t columns, int blockK, int blockM) {
        if (rows == 0 || columns == 0 || blockK <= 0 || blockM <= 0) {
            return 0;
        }
        return ((rows - 1) / blockK + 1) * ((columns - 1) / blockM + 1);
    }

    size_t GetNVFP4StorageBytes(size_t rows, size_t columns, int blockK, int blockM) {
        return GetNVFP4WeightBytes(rows, columns) + GetNVFP4ScaleBytes(rows, columns, blockK, blockM);
    }

    float NVFP4E8M0ScaleToFloat(uint8_t v) {
        uint32_t bits = v == 0 ? 0x00400000u : ((uint32_t)v << 23);
        float ret;
        memcpy(&ret, &bits, sizeof(ret));
        return ret;
    }

    uint8_t *GetNVFP4ScaleData(Data &data) {
        const bool compactE8M0 = data.dataType == DataType::NVFP4 &&
                                 data.scales.empty();
        const bool compactE4M3 =
            data.dataType == DataType::NVFP4_BLOCK_16_E4M3;
        if ((!compactE8M0 && !compactE4M3) || data.dims.size() != 2 ||
            data.blockK <= 0 || data.blockM <= 0) {
            return nullptr;
        }
        uint64_t weightBytes = GetNVFP4WeightBytes(data.dims[0], data.dims[1]);
        if (data.cpuData == nullptr || data.expansionBytes < weightBytes + GetNVFP4ScaleBytes(data.dims[0], data.dims[1], data.blockK, data.blockM)) {
            return nullptr;
        }
        return data.cpuData + weightBytes;
    }

    const uint8_t *GetNVFP4ScaleData(const Data &data) {
        const bool compactE8M0 = data.dataType == DataType::NVFP4 &&
                                 data.scales.empty();
        const bool compactE4M3 =
            data.dataType == DataType::NVFP4_BLOCK_16_E4M3;
        if ((!compactE8M0 && !compactE4M3) || data.dims.size() != 2 ||
            data.blockK <= 0 || data.blockM <= 0) {
            return nullptr;
        }
        uint64_t weightBytes = GetNVFP4WeightBytes(data.dims[0], data.dims[1]);
        if (data.cpuData == nullptr || data.expansionBytes < weightBytes + GetNVFP4ScaleBytes(data.dims[0], data.dims[1], data.blockK, data.blockM)) {
            return nullptr;
        }
        return data.cpuData + weightBytes;
    }

    void PackCompactE4M3NVFP4Block16Rows(
            int rows, int columns, const uint8_t *weights,
            const uint8_t *scaleBytes,
            const std::vector<float> &globalScales,
            int blockK, int blockM, uint8_t *destination,
            int destinationRowStart, int destinationRows,
            bool crossSwiglu, bool planar, bool compactScales) {
        AssertInFastLLM(
            rows > 0 && columns > 0 && weights != nullptr &&
            scaleBytes != nullptr && !globalScales.empty() &&
            blockK > 0 && blockM == 16 && destination != nullptr &&
            destinationRowStart >= 0 && destinationRows >= 0 &&
            destinationRowStart + destinationRows <= rows &&
            (!crossSwiglu || (rows & 1) == 0) &&
            (!planar || destinationRows % NVFP4_PLANAR_TILE_ROWS == 0) &&
            !(planar && compactScales),
            "Compact E4M3 NVFP4 block-16 packing received invalid metadata.\n");
        const int packedBlocks = (columns - 1) / 16 + 1;
        const int scaleRows = (rows - 1) / blockK + 1;
        const int scaleColumns = (columns - 1) / blockM + 1;
        const int globalCount = (int)globalScales.size();
        const size_t rawBytesPerRow = GetNVFP4WeightBytes(1, columns);
        const size_t packedBytesPerRow =
            GetDataBytes(compactScales ? DataType::NVFP4_BLOCK_16_E4M3_PACKED :
                DataType::NVFP4_BLOCK_16, 1, columns);
        static const FP8E4M3ToFP32Manager fp8ToFloat;

        for (int localRow = 0; localRow < destinationRows; localRow++) {
            const int destinationRow = destinationRowStart + localRow;
            const int sourceRow = crossSwiglu
                ? ((destinationRow & 1)
                    ? rows / 2 + destinationRow / 2
                    : destinationRow / 2)
                : destinationRow;
            const int scaleRow = sourceRow / blockK;
            const int globalIndex = std::min(
                globalCount - 1,
                (int)((int64_t)scaleRow * globalCount / scaleRows));
            const float globalScale = globalScales[globalIndex];
            const uint8_t *source =
                weights + (size_t)sourceRow * rawBytesPerRow;
            uint8_t *rowDestination =
                destination + (size_t)localRow * packedBytesPerRow;
            if (compactScales) {
                const size_t usedBytes = sizeof(float) + (size_t)packedBlocks * 9;
                memset(rowDestination + usedBytes, 0, packedBytesPerRow - usedBytes);
                memcpy(rowDestination, &globalScale, sizeof(float));
                rowDestination += sizeof(float);
            }
            for (int block = 0; block < packedBlocks; block++) {
                const int blockStart = block * 16;
                const int blockElements =
                    std::min(16, columns - blockStart);
                const int blockBytes = (blockElements + 1) / 2;
                uint8_t *blockDestination = planar
                    ? destination + NVFP4PlanarWeightOffset(localRow, packedBlocks, block)
                    : rowDestination;
                memset(blockDestination, 0, 8);
                memcpy(blockDestination, source + blockStart / 2, blockBytes);

                const size_t scaleIndex =
                    (size_t)scaleRow * scaleColumns + block;
                if (compactScales) {
                    blockDestination[8] = scaleBytes[scaleIndex];
                } else {
                    const float scale =
                        fp8ToFloat.dict[scaleBytes[scaleIndex]] * globalScale;
                    uint8_t *scaleDestination = planar
                        ? destination + NVFP4PlanarScaleOffset(localRow, packedBlocks, block)
                        : blockDestination + 8;
                    memcpy(scaleDestination, &scale, sizeof(scale));
                }
                rowDestination += 8 + (compactScales ? 1 : sizeof(float));
            }
        }
    }

    void ConvertCompactE4M3NVFP4ToBlock16(
            Data &data, bool crossSwiglu) {
        if (data.dataType != DataType::NVFP4_BLOCK_16_E4M3) {
            return;
        }
        AssertInFastLLM(
            data.dataDevice == DataDevice::CPU && data.cpuData != nullptr &&
            data.dims.size() == 2 && !data.isFake &&
            !data.multiDeviceData && data.numasData.empty() &&
            !data.isDiskWeight,
            "Compact E4M3 NVFP4 conversion requires a resident CPU matrix.\n");
        const int rows = data.dims[0];
        const int columns = data.dims[1];
        const uint8_t *scaleBytes = GetNVFP4ScaleData(data);
        const size_t packedBytes =
            GetDataBytes(DataType::NVFP4_BLOCK_16, rows, columns);
        std::vector<uint8_t> packed(packedBytes);
        PackCompactE4M3NVFP4Block16Rows(
            rows, columns, data.cpuData, scaleBytes, data.scales,
            data.blockK, data.blockM, packed.data(), 0, rows,
            crossSwiglu);

        data.FreeSpace();
        // FreeSpace deliberately does not delete an mmap-backed pointer.
        // The converted allocation is owned storage, so detach the old map
        // before allocating it or the new buffer would later be treated as a
        // borrowed mapping and leaked.
        data.mapFile.reset();
        data.dataType = DataType::NVFP4_BLOCK_16;
        data.blockK = 1;
        data.blockM = 16;
        data.IsRepacked = false;
        data.cpuNVFP4Scales.clear();
        data.UpdateUnitSize();
        data.Allocate(false);
        AssertInFastLLM(data.cpuData != nullptr &&
                        data.GetBytes() == packedBytes,
                        "Compact E4M3 NVFP4 conversion allocation failed.\n");
        memcpy(data.cpuData, packed.data(), packedBytes);
    }

    size_t GetDataBytes(DataType type, size_t rows, size_t columns) {
        if (rows == 0 || columns == 0) {
            return 0;
        }
        if (type == DataType::FLOAT32) {
            return rows * columns * sizeof(float);
        } else if (type == DataType::FP4_E2M1) {
            AssertInFastLLM(columns % 16 == 0, "FP4 KV cache requires columns divisible by 16.\n");
            return rows * (columns / 16) * 9;
        } else if (type == DataType::BFLOAT16 || type == DataType::FLOAT16) {
            return rows * columns * sizeof(uint16_t);
        } else if (type == DataType::INT4_NOZERO || type == DataType::INT4 || type == DataType::INT4_GROUP ||
                   type == DataType::NVFP4) {
            return type == DataType::NVFP4 ? GetNVFP4WeightBytes(rows, columns) : rows * (columns / 2);
        } else if (type == DataType::INT8) {
            return rows * columns;
        } else if (type == DataType::FP8_E4M3_BLOCK_128) {
            // columns * [fp8] + ((columns - 1) / 128 + 1) * [float]
            return rows * (columns + ((columns - 1) / 128 + 1) * sizeof(float));
        } else if (type == DataType::FP8_E4M3_PERCHANNEL) {
            return rows * (columns + sizeof(float));
        } else if (type == DataType::NVFP4_BLOCK_16 || type == DataType::NVFP4_BLOCK_16_PLANAR) {
            int blocks = (columns - 1) / 16 + 1;
            return rows * blocks * (8 + sizeof(float));
        } else if (type == DataType::NVFP4_BLOCK_16_S884) {
            return rows * (columns / 16) * (8 + sizeof(uint16_t));
        } else if (type == DataType::NVFP4_BLOCK_16_E8M0) {
            int blocks = (columns - 1) / 16 + 1;
            return rows * blocks * (8 + sizeof(uint8_t));
        } else if (type == DataType::NVFP4_BLOCK_16_E4M3) {
            return GetNVFP4StorageBytes(rows, columns, 1, 16);
        } else if (type == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
            // Keep each row-global FP32 multiplier aligned for CUDA loads.
            return rows * ((sizeof(float) + ((columns + 15) / 16) * 9 + 3) & ~size_t(3));
        } else if (type == DataType::NVFP4_BLOCK_32_E8M0) {
            int blocks = (columns - 1) / 32 + 1;
            return rows * blocks * (16 + sizeof(uint8_t));
        } else if (type == DataType::FP8_E4M3 || type == DataType::FP8_E4M3_MARLIN) {
            return rows * columns * sizeof(uint8_t);
        } else if (type == DataType::INT4_PERCHANNEL) {
            return rows * (columns / 2 + 2 * sizeof(float));
        } else if (type == DataType::INT8_PERCHANNEL) {
            return rows * (columns + 2 * sizeof(float));
        } else if (type == DataType::INT4_GROUP128) {
            rows *= (columns / 128);
            columns = 128;
            return rows * (columns / 2 + 2 * sizeof(float));
        } else if (type == DataType::INT4_GROUP32) {
            AssertInFastLLM(columns % 32 == 0,
                            "INT4_GROUP32 columns should be divisible by 32.\n");
            // Four groups per block: [packed INT4] [BF16 scales], without
            // padding in the final partial block. This is still 18 bytes/group.
            return rows * (columns / 2 + columns / 32 * sizeof(uint16_t));
        } else if (type == DataType::AWQ_4BIT_128) {
            int groups = (columns - 1) / 128 + 1;
            size_t colBytes = columns / 2 + groups + groups * sizeof(float);
            return rows * colBytes;
        } else if (type == DataType::INF_INT8_PERCHANNEL) {
            size_t colBytes = columns + sizeof(float) + sizeof(int); // [int8 values] + scale + sum
            return rows * colBytes;
        } else if (type == DataType::INF_INT8_GROUP128) {
            size_t colBytes = (columns / 128) * (128 + sizeof(float) + sizeof(int)); // [int8 values] + scale + sum
            return rows * colBytes;
        } else if (type == DataType::INF_INT8_GROUP32) {
            size_t colBytes = (columns / 32) * (32 + sizeof(float) + sizeof(int));
            return rows * colBytes;
        } else if (type >= DataType::DATA_GGUF_FORMAT && type < DataType::DATA_GGUF_FORMAT_END) {
            size_t colBytes = ggml_row_size((ggml_type)(type - DataType::DATA_GGUF_FORMAT), columns);
            return rows * colBytes;
        } else {
            ErrorInFastLLM("GetDataBytes failed. " + GetDataTypeName(type) + "\n");
        }
        return 0;
    }

    static bool FastllmGetPackedRowsCols(const std::vector<int> &dims, size_t &rows, size_t &columns) {
        if (dims.size() < 2) {
            return false;
        }
        rows = 1;
        for (int i = 0; i + 1 < (int)dims.size(); i++) {
            rows *= dims[i];
        }
        columns = dims.back();
        return true;
    }
    
#ifdef USE_MMAP
    FileMmap::FileMmap(const std::string &path) {
        int fd = open(path.c_str(), O_RDONLY);
        AssertInFastLLM(fd > 0, "cannot open file ");

        struct stat sb;
        AssertInFastLLM(fstat(fd, &sb) == 0, "fstat error");
        size = sb.st_size;

        data = (char *)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        AssertInFastLLM(data != MAP_FAILED, "mmap failed");

        AssertInFastLLM(close(fd) == 0, "close file error");
    }

    FileMmap::~FileMmap() { AssertInFastLLM(munmap(data, size) == 0, "munmap failed");}
#endif
    void ModelLoader::seek(int64_t offset, int whence) {
        if (whence == SEEK_SET) {
            ptr = data + offset;
        } else if (whence == SEEK_CUR) {
            ptr += offset;
        } else if (whence == SEEK_END) {
            ptr = data + size + offset;
        } else {
            printf("invalid seek mode: %d", whence);
        }
    }

    std::string ModelLoader::ReadString() {
        int length = ReadInt();
        std::string s(ptr, ptr + length);
        ptr += length;
        return s;
    }

    int ModelLoader::ReadInt(){
        return read_basic<int>();
    }

    float ModelLoader::ReadFloat(){
        return read_basic<float>();
    }

    uint8_t* ModelLoader::ReadBytes(uint64_t bytes){
        // memcpy(buffer, ptr, bytes);
        uint8_t* buffer = (uint8_t *) ptr;
        ptr += bytes;
        return buffer;
    }

    struct ByteReader {
        uint8_t *cur;

        ByteReader (uint8_t *data) {
            this->cur = data;
        }

        int ReadInt() {
            int ret = *((int*)cur);
            cur += sizeof(int);
            return ret;
        }

        float ReadFloat() {
            float ret = *((float*)cur);
            cur += sizeof(float);
            return ret;
        }

        std::string ReadString() {
            int len = ReadInt();
            std::string ret = "";
            char *v = new char[len + 5];
            v[len] = 0;
            memcpy(v, cur, len);
            cur += len;
            return v;
        }

        void ReadBytes(uint8_t *buffer, uint64_t bytes) {
            memcpy(buffer, cur, bytes);
            cur += bytes;
        }
    };

    struct ByteWriter {
        uint8_t *cur;

        ByteWriter (uint8_t *data) {
            this->cur = data;
        }

        void WriteInt(int v) {
            *((int*)cur) = v;
            cur += sizeof(int);
        }

        void WriteFloat(float v) {
            *((float*)cur) = v;
            cur += sizeof(float);
        }

        void WriteString(const std::string &s) {
            WriteInt((int)s.size());
            memcpy(cur, s.data(), s.size());
            cur += s.size();
        }

        void WriteBytes(uint8_t *buffer, uint64_t bytes) {
            memcpy(cur, buffer, bytes);
            cur += bytes;
        }
    };

    struct FileBuffer {
        FILE *f;

        FileBuffer (const std::string &fileName) {
            f = fopen(fileName.c_str(), "rb");
        }

        int ReadInt() {
            int v;
            if (fread(&v, 1, 4, f) != 4) {
                ErrorInFastLLM("FileBuffer.ReadInt error.\n");
            };
            return v;
        }

        float ReadFloat() {
            float v;
            if (fread(&v, 1, 4, f) != 4) {
                ErrorInFastLLM("FileBuffer.ReadFloat error.\n");
            };
            return v;
        }

        std::string ReadString() {
            int len = ReadInt();
            std::string ret = "";
            char *v = new char[len + 5];
            v[len] = 0;
            if (fread(v, 1, len, f) != len) {
                ErrorInFastLLM("FileBuffer.ReadString error.\n");
            }
            return v;
        }

        void ReadBytes(uint8_t *buffer, uint64_t bytes) {
            if (fread(buffer, 1, bytes, f) != bytes) {
                ErrorInFastLLM("FileBuffer.ReadBytes error.\n");
            }
        }

        ~FileBuffer() {
            fclose(f);
        }
    };

    struct FileWriter {
        FILE *f;

        FileWriter (const std::string &fileName) {
            f = fopen(fileName.c_str(), "wb");
        }

        void WriteInt(int v) {
            if (fwrite(&v, 1, 4, f) != 4) {
                ErrorInFastLLM("FileWriter.WriteInt error.\n");
            };
        }

        void WriteFloat(float v) {
            if (fwrite(&v, 1, 4, f) != 4) {
                ErrorInFastLLM("FileWriter.WriteFloat error.\n");
            };
        }

        void WriteString(const std::string &s) {
            WriteInt((int)s.size());
            if (fwrite(s.c_str(), 1, (int)s.size(), f) != (int)s.size()) {
                ErrorInFastLLM("FileWriter.WriteString Error.\n");
            }
        }

        void WriteBytes(uint8_t *buffer, uint64_t bytes) {
            if (fwrite(buffer, 1, bytes, f) != bytes) {
                ErrorInFastLLM("FileWriter.WriteBytes error.\n");
            }
        }

        ~FileWriter() {
            fclose(f);
        }
    };

    Data::Data(fastllm::DataType type) {
        this->dataType = type;
        this->UpdateUnitSize();
    }

    Data::Data(fastllm::DataType type, const std::vector<int> &dims) {
        this->dataType = type;
        Resize(dims);
    }

    Data::Data(fastllm::DataType type, int ggmlType, const std::vector <int> &dims) {
        this->dataType = type;
        this->ggmlType = (ggml_type)ggmlType;
        Resize(dims);
    }

    Data::Data (DataType type, const std::vector <int> &dims, DataDevice device, void *ptr): Data::Data(type, dims) {
        this->isFake = true;
        this->expansionSize = this->Count(0);
        this->UpdateUnitSize();
        this->dataDevice = device;
        if (device == DataDevice::CPU) {
            this->cpuData = (uint8_t*)ptr;
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            this->cudaData = ptr;
            this->dataDeviceIds = {0}; // todo 支持多卡
#else
            ErrorInFastLLM("Error: cuda is not supported.\n");
#endif
        }
    }

    Data::Data(fastllm::DataType type, const std::vector<int> &dims, const std::vector<float> &data) : Data::Data(type, dims) {
        // std::cout<<"调用数值构造"<<std::endl;
        this->Allocate();
        if (type == DataType::FLOAT32) {
            std::memcpy(this->cpuData, data.data(), this->GetBytes());
        } else if (type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
            size_t n = std::min((size_t)this->Count(0), data.size());
            uint16_t *dst = (uint16_t *) this->cpuData;
            if (type == DataType::FLOAT16) {
                for (size_t i = 0; i < n; i++) {
                    dst[i] = float_to_half(data[i]);
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    uint32_t bits;
                    std::memcpy(&bits, &data[i], sizeof(bits));
                    dst[i] = (uint16_t)(bits >> 16); // fp32 -> bf16 截断
                }
            }
        }
    }

    Data::Data(const Data &ori) {
        CopyFrom(ori);
    }

    bool ReleaseKvMemCache(Data &cache) {
        if (!cache.kvMemConfig) {
            return false;
        }
        cache.pageIndex.clear();
        cache.pagedKVCacheData = nullptr;
        cache.lastPageLen = 0;
        cache.isPagedKVCache = false;
        cache.kvMemCache.reset();
        cache.kvMemConfig.reset();
        return true;
    }

    void Data::FakeFrom(const Data &ori, size_t offset) {
        if (ori.kvMemConfig || kvMemConfig || ori.kvStorageOwner || kvStorageOwner) {
            throw std::runtime_error("KVMem cache views require an explicit backend implementation");
        }
        AssertInFastLLM(!ori.cudaNativeNvfp4Layout, "Native NVFP4 weight views require restoring the source layout first.");
        this->cudaNativeNvfp4Layout = false;
        this->dataType = ori.dataType;
        this->kvCacheFp8Indexer = ori.kvCacheFp8Indexer;
        this->isBasaltWeight = ori.isBasaltWeight;
        this->isGGUFData = ori.isGGUFData || ori.dataType == DataType::DATA_GGUF_FORMAT;
        this->ggmlType = ori.ggmlType;
        this->IsRepacked = ori.IsRepacked;
        this->disableGGUFRepack = ori.disableGGUFRepack;
        this->forceGGUFFp32Dequant = ori.forceGGUFFp32Dequant;
        this->UpdateUnitSize();
        this->isFake = true;
        this->dataDevice = ori.dataDevice;
        this->dataDeviceIds = ori.dataDeviceIds;
        this->ClearTensorParallelLayout();
        if (this->dataDevice == DataDevice::CPU) {
            this->cpuData = ori.cpuData + offset;
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            this->cudaData = (void*)((uint8_t*)ori.cudaData + offset);
#else
            ErrorInFastLLM("Error: cuda is not supported.\n");
#endif
        }
    }

    void Data::CopyFrom(const Data &ori) {
        if (this == &ori) return;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (dataType == NVFP4_BLOCK_16_E4M3_PACKED && !isFake) ReleaseCudaPackedNvfp4Slots(*this);
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        FastllmCudaReleaseMxfp8CutlassCache(this);
#endif
        if (isModelWeight && (dataType == FLOAT16 || dataType == DATA_GGUF_FORMAT) && cudaData && !isFake && !cudaDataBorrowed)
            FastllmCudaReleasePackedHalfWeights(this);
        if (!this->isFake && this->extraCudaData.size() >= 7)
            FastllmCudaReleaseBFloat16FP8Auxiliary(*this);
        RetireCudaNvfp4ExpertTable(*this);
#endif

        if (ori.kvMemConfig || kvMemConfig || ori.kvStorageOwner || kvStorageOwner) {
            throw std::runtime_error("KVMem cache snapshots require an explicit backend implementation");
        }
#ifdef USE_CUDA
        if (this->cudaNativeNvfp4Layout) FastllmCudaRestoreNativeNvfp4(*this);
        if (this->dataDevice == DataDevice::CPU && ori.dataDevice == DataDevice::CPU &&
            this->cudaData == nullptr && !this->multiDeviceData) {
            this->dataDeviceIds = ori.dataDeviceIds;
        } else {
            // A clone belongs to the source device. The executor may currently
            // point at another pipeline stage while saving an MTP checkpoint.
            const int callerDevice = FastllmCudaGetDevice();
            struct RestoreCopyDevice {
                int device;
                ~RestoreCopyDevice() { FastllmCudaSetDevice(device); }
            } restoreDevice{callerDevice};
            if (ori.dataDevice == DataDevice::CUDA) {
                int sourceDevice = ori.dataDeviceIds.empty() ? callerDevice : ori.dataDeviceIds[0];
                if (ori.cudaData != nullptr && !FastllmCudaGraphIsCapturingFast()) {
                    const int actualDevice = GetPointerDeviceId(ori.cudaData);
                    if (actualDevice >= 0) sourceDevice = actualDevice;
                }
                FastllmCudaSetDevice(sourceDevice);
                this->ToDevice(DataDevice::CUDA, {sourceDevice}, false);
                this->dataDeviceIds = {sourceDevice};
            } else {
                this->ToDevice(ori.dataDevice);
                this->dataDeviceIds = ori.dataDeviceIds;
            }
        }
#else
        this->ToDevice(ori.dataDevice);
        this->dataDeviceIds = ori.dataDeviceIds;
#endif
        this->name = ori.name;
        this->isKVCache = ori.isKVCache;
        this->kvCacheFp8Indexer = ori.kvCacheFp8Indexer;
        this->isLinearAttention = ori.isLinearAttention;
        this->isLinearAttentionTransposed = ori.isLinearAttentionTransposed;
        this->cacheUid = ori.cacheUid;
        this->dataDevice = ori.dataDevice;
        this->tpLayout = ori.tpLayout;
        this->tpAxis = ori.tpAxis;
        this->tpGlobalDims = ori.tpGlobalDims;
        this->tpRanges = ori.tpRanges;
        this->tpLinearType = ori.tpLinearType;
        this->tpPackType = ori.tpPackType;
        this->tpQHeads = ori.tpQHeads;
        this->tpKVHeads = ori.tpKVHeads;
        this->tpHeadDim = ori.tpHeadDim;
        this->tpSplitUnit = ori.tpSplitUnit;
        if (ori.dataType == DataType::EXL3) { blockK = ori.blockK; blockM = ori.blockM; }
        bool needRebuildGGUFTensor = ori.dataType == DataType::DATA_GGUF_FORMAT &&
                                     (this->ggmlTensor == nullptr || this->ggmlType != ori.ggmlType);
        this->isBasaltWeight = ori.isBasaltWeight;
        this->isGGUFData = ori.isGGUFData || ori.dataType == DataType::DATA_GGUF_FORMAT;
        this->ggmlType = ori.ggmlType;
        this->IsRepacked = ori.IsRepacked;
        this->disableGGUFRepack = ori.disableGGUFRepack;
        this->forceGGUFFp32Dequant = ori.forceGGUFFp32Dequant;
        
        // std::cout<<"调用拷贝构造"<<std::endl;
        bool hasStorage = false;
        if (this->dataDevice == DataDevice::CPU) {
            hasStorage = this->cpuData != nullptr;
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            hasStorage = this->cudaData != nullptr;
#endif
        }
        if (needRebuildGGUFTensor ||
            ori.expansionDims != this->expansionDims || ori.dims != this->dims ||
            !hasStorage || ori.dataType != this->dataType) {
            if (ori.dims.size() == 0) {
                this->dataType = ori.dataType;
                this->UpdateUnitSize();
                this->dims.resize(0);

                if (this->dataDevice == DataDevice::CPU) {
                    delete[] this->cpuData;
                    this->cpuData = nullptr;
                } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
                    if (!this->cudaDataBorrowed) {
                        FastllmCudaFree(this->cudaData);
                    }
                    this->cudaData = nullptr;
                    this->cudaDataBorrowed = false;
#endif
                }
                return;
            }
            this->dataType = ori.dataType;
            this->UpdateUnitSize();
            if (ori.expansionDims.size() > 0 && ori.expansionDims != ori.dims) {
                this->Expansion(ori.expansionDims);
                this->Resize(ori.dims);
                this->Allocate(false);
            } else {
                this->expansionDims.clear();
                this->Resize(ori.dims);
                this->FreeSpace();
                this->MallocSpace(Count(0), false);
            }
        }

        if (this->dataDevice == DataDevice::CPU) {
            if (ori.dataType == EXL3 && !ori.cpuData && !ori.numasData.empty()) Exl3CopyCanonical(ori, this->cpuData);
            else std::memcpy(this->cpuData, ori.cpuData, this->GetBytes());
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            FastllmCudaCopyFromDeviceToDevice(this->cudaData, ori.cudaData, this->GetBytes());
#endif
        }
        this->cudaNativeNvfp4Layout = ori.cudaNativeNvfp4Layout;
        this->IsRepacked = ori.IsRepacked;
        if (ori.cudaNativeNvfp4Layout) { this->blockM = ori.blockM; this->blockK = ori.blockK; this->scales = ori.scales; }
    }

    BF16ToFP16Manager bf16tofp16;

    extern BF16ToFP32Manager bf16tofp32;

    struct MultiThreadGroupQuantizationBF16Op : MultiThreadBaseOp {
        int st, end, m;
        uint16_t *bf;
        uint8_t *u8;
        LowBitConfig *configs;
        int bit;
        int group, groupCnt;

        MultiThreadGroupQuantizationBF16Op (int st, int end, int m,
                                        uint16_t *bf, uint8_t *u8, LowBitConfig *configs, int bit, int group, int groupCnt) :
                                        st(st), end(end), m(m), bf(bf), u8(u8), configs(configs), bit(bit), group(group), groupCnt(groupCnt) {}
        
        void Run() {
            int type = (bit == 4 || bit == 2) ? 1 : 0;
            for (int i = st; i < end; i++) {
                for (int g = 0; g < group; g++) {
                    int cid = i * group + g;
                    int groupStart = g * groupCnt;
                    int groupEnd = std::min((g + 1) * groupCnt, m);

                    float minValue = 1e9, maxValue = -1e9;
                    for (int j = groupStart; j < groupEnd; j++) {
                        minValue = std::min(minValue, bf16tofp32.dict[bf[i * m + j]]);
                        maxValue = std::max(maxValue, bf16tofp32.dict[bf[i * m + j]]);
                    }
                    if (bit == 8) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 8, type);
                        for (int j = groupStart; j < groupEnd; j++) {
                            u8[i * m + j] = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j]]);
                        }
                    } else if (bit == 4) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 4, type);
                        for (int j = groupStart; j < groupEnd; j++) {
                            int id = (i * m + j) / 2;
                            uint8_t value = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j]]);
                            if ((i * m + j) % 2) {
                                u8[id] = (u8[id] & 0xF0) | value;
                            } else {
                                u8[id] = (u8[id] & 0xF) | (value << 4);
                            }
                        }
                    } else if (bit == 2) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 2, type);
                        for (int j = groupStart; j + 3 < groupEnd; j += 4) {
                            int id = (i * m + j) / 4;
                            uint8_t value0 = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j + 0]]);
                            uint8_t value1 = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j + 1]]);
                            uint8_t value2 = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j + 2]]);
                            uint8_t value3 = configs[cid].quantization(bf16tofp32.dict[bf[i * m + j + 3]]);
                            u8[id] = (value0 << 6) | (value1 << 4) | (value2 << 2) | (value3);
                        }
                    }
                }
            }
        }
    };

    struct MultiThreadGroupQuantizationOp : MultiThreadBaseOp {
        int st, end, m;
        float *f;
        uint8_t *u8;
        LowBitConfig *configs;
        int bit;
        int group, groupCnt;

        MultiThreadGroupQuantizationOp (int st, int end, int m,
                                        float *f, uint8_t *u8, LowBitConfig *configs, int bit, int group, int groupCnt) :
                                        st(st), end(end), m(m), f(f), u8(u8), configs(configs), bit(bit), group(group), groupCnt(groupCnt) {}
        
        void Run() {
            int type = (bit == 4 || bit == 2) ? 1 : 0;
            for (int i = st; i < end; i++) {
                for (int g = 0; g < group; g++) {
                    int cid = i * group + g;
                    int groupStart = g * groupCnt;
                    int groupEnd = std::min((g + 1) * groupCnt, m);

                    float minValue = 1e9, maxValue = -1e9;
                    for (int j = groupStart; j < groupEnd; j++) {
                        minValue = std::min(minValue, f[i * m + j]);
                        maxValue = std::max(maxValue, f[i * m + j]);
                    }
                    if (bit == 8) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 8, type);
                        for (int j = groupStart; j < groupEnd; j++) {
                            u8[i * m + j] = configs[cid].quantization(f[i * m + j]);
                        }
                    } else if (bit == 4) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 4, type);
                        for (int j = groupStart; j < groupEnd; j++) {
                            int id = (i * m + j) / 2;
                            uint8_t value = configs[cid].quantization(f[i * m + j]);
                            if ((i * m + j) % 2) {
                                u8[id] = (u8[id] & 0xF0) | value;
                            } else {
                                u8[id] = (u8[id] & 0xF) | (value << 4);
                            }
                        }
                    } else if (bit == 2) {
                        configs[cid] = LowBitConfig(minValue, maxValue, 2, type);
                        for (int j = groupStart; j + 3 < groupEnd; j += 4) {
                            int id = (i * m + j) / 4;
                            uint8_t value0 = configs[cid].quantization(f[i * m + j + 0]);
                            uint8_t value1 = configs[cid].quantization(f[i * m + j + 1]);
                            uint8_t value2 = configs[cid].quantization(f[i * m + j + 2]);
                            uint8_t value3 = configs[cid].quantization(f[i * m + j + 3]);
                            u8[id] = (value0 << 6) | (value1 << 4) | (value2 << 2) | (value3);
                        }
                    }
                }
            }
        }
    };

    struct MultiThreadBase3GroupQuantizationOp : MultiThreadBaseOp {
        int st, end, m;
        float *f32;
        uint8_t *u8;
        uint16_t *halfScales;
        int group, groupCnt;

        MultiThreadBase3GroupQuantizationOp (int st, int end, int m,
                                        float *f32, uint8_t *u8, uint16_t *halfScales, int group, int groupCnt) :
                                        st(st), end(end), m(m), f32(f32), u8(u8), halfScales(halfScales), group(group), groupCnt(groupCnt) {}
        
        void Run() {
            std::vector <uint8_t> base = {1, 3, 9, 27, 81};
            int bytesPerGroup = ((groupCnt - 1) / 5) + 1;
            for (int i = st; i < end; i++) {
                for (int g = 0; g < group; g++) {
                    uint8_t *cur = u8 + i * group * bytesPerGroup + g * bytesPerGroup;
                    int cid = i * group + g;
                    int groupStart = g * groupCnt;
                    int groupEnd = std::min((g + 1) * groupCnt, m);

                    float minValue = 1e9, maxValue = -1e9, mean = 0.0;
                    for (int j = groupStart; j < groupEnd; j++) {
                        minValue = std::min(minValue, f32[i * m + j]);
                        maxValue = std::max(maxValue, f32[i * m + j]);
                        mean += fabs(f32[i * m + j]);
                    }
                    mean = std::max(1e-5f, mean / (groupEnd - groupStart));
                    float scale = mean;
                    halfScales[i * group + g] = float_to_half(scale);

                    memcpy(cur, cur + bytesPerGroup, 0);
                    for (int j = groupStart; j < groupEnd; j++) {
                        float now = f32[i * m + j];
                        uint8_t curV = (now > -scale * 0.5) + (now > scale * 0.5);
                        cur[(j - groupStart) / 5] += curV * base[(j - groupStart) % 5];
                    }
                }
            }
        }
    };

    struct MultiThreadBase3GroupQuantizationBF16Op : MultiThreadBaseOp {
        int st, end, m;
        uint16_t *bf;
        uint8_t *u8;
        uint16_t *halfScales;
        int group, groupCnt;

        MultiThreadBase3GroupQuantizationBF16Op (int st, int end, int m,
                                        uint16_t *bf, uint8_t *u8, uint16_t *halfScales, int group, int groupCnt) :
                                        st(st), end(end), m(m), bf(bf), u8(u8), halfScales(halfScales), group(group), groupCnt(groupCnt) {}
        
        void Run() {
            std::vector <uint8_t> base = {1, 3, 9, 27, 81};
            int bytesPerGroup = ((groupCnt - 1) / 5) + 1;
            for (int i = st; i < end; i++) {
                for (int g = 0; g < group; g++) {
                    uint8_t *cur = u8 + i * group * bytesPerGroup + g * bytesPerGroup;
                    int cid = i * group + g;
                    int groupStart = g * groupCnt;
                    int groupEnd = std::min((g + 1) * groupCnt, m);

                    float minValue = 1e9, maxValue = -1e9, mean = 0.0;
                    for (int j = groupStart; j < groupEnd; j++) {
                        minValue = std::min(minValue, bf16tofp32.dict[bf[i * m + j]]);
                        maxValue = std::max(maxValue, bf16tofp32.dict[bf[i * m + j]]);
                        mean += fabs(bf16tofp32.dict[bf[i * m + j]]);
                    }
                    mean = std::max(1e-5f, mean / (groupEnd - groupStart));
                    float scale = mean;
                    halfScales[i * group + g] = float_to_half(scale);

                    memcpy(cur, cur + bytesPerGroup, 0);
                    for (int j = groupStart; j < groupEnd; j++) {
                        float now = bf16tofp32.dict[bf[i * m + j]];
                        uint8_t curV = (now > -scale * 0.5) + (now > scale * 0.5);
                        cur[(j - groupStart) / 5] += curV * base[(j - groupStart) % 5];
                    }
                }
            }
        }
    };

    struct MultiThreadPerChannelQuantizationBF16Op : MultiThreadBaseOp {
        int st, end, m;
        uint16_t *bf;
        uint8_t *u8;
        LowBitConfig *configs;
        int bit;

        MultiThreadPerChannelQuantizationBF16Op (int st, int end, int m,
                                           uint16_t *bf, uint8_t *u8, LowBitConfig *configs, int bit) :
                                           st(st), end(end), m(m), bf(bf), u8(u8), configs(configs), bit(bit) {}
    
        void Run() {
            int type = (bit == 4) ? 1 : 0;
            for (int i = st; i < end; i++) {
                float minValue = 1e9, maxValue = -1e9;
                for (int j = 0; j < m; j++) {
                    minValue = std::min(minValue, bf16tofp32.dict[bf[i * m + j]]);
                    maxValue = std::max(maxValue, bf16tofp32.dict[bf[i * m + j]]);
                }
                if (bit == 8) {
                    configs[i] = LowBitConfig(minValue, maxValue, 8, type);
                    for (int j = 0; j < m; j++) {
                        u8[i * m + j] = configs[i].quantization(bf16tofp32.dict[bf[i * m + j]]);
                    }
                } else {
                    configs[i] = LowBitConfig(minValue, maxValue, 4, type);
                    for (int j = 0; j < m; j++) {
                        int id = (i * m + j) / 2;
                        uint8_t value = configs[i].quantization(bf16tofp32.dict[bf[i * m + j]]);
                        if ((i * m + j) % 2) {
                            u8[id] = (u8[id] & 0xF0) | value;
                        } else {
                            u8[id] = (u8[id] & 0xF) | (value << 4);
                        }
                    }
                }
            }
        }
    };

    struct MultiThreadPerChannelQuantizationOp : MultiThreadBaseOp {
        int st, end, m;
        float *f;
        uint8_t *u8;
        LowBitConfig *configs;
        int bit;

        MultiThreadPerChannelQuantizationOp (int st, int end, int m,
                                           float *f, uint8_t *u8, LowBitConfig *configs, int bit) :
                                           st(st), end(end), m(m), f(f), u8(u8), configs(configs), bit(bit) {}
    
        void Run() {
            int type = (bit == 4) ? 1 : 0;
            for (int i = st; i < end; i++) {
                float minValue = 1e9, maxValue = -1e9;
                for (int j = 0; j < m; j++) {
                    minValue = std::min(minValue, f[i * m + j]);
                    maxValue = std::max(maxValue, f[i * m + j]);
                }
                if (bit == 8) {
                    configs[i] = LowBitConfig(minValue, maxValue, 8, type);
                    for (int j = 0; j < m; j++) {
                        u8[i * m + j] = configs[i].quantization(f[i * m + j]);
                    }
                } else {
                    configs[i] = LowBitConfig(minValue, maxValue, 4, type);
                    for (int j = 0; j < m; j++) {
                        int id = (i * m + j) / 2;
                        uint8_t value = configs[i].quantization(f[i * m + j]);
                        if ((i * m + j) % 2) {
                            u8[id] = (u8[id] & 0xF0) | value;
                        } else {
                            u8[id] = (u8[id] & 0xF) | (value << 4);
                        }
                    }
                }
            }
        }
    };

    void Data::CreateFromOriData(WeightType weightType, DataType oriDataType, uint8_t *oriData, float *oriMins, float *oriScales, 
            int groupCnt, int blockK, int blockM) {
        auto &data = *this;
        data.weightType = weightType;
        if (dataType == DataType::EXL3) {
            AssertInFastLLM(oriDataType == DataType::EXL3, "EXL3 is a source format, not a float quantizer.");
            this->blockK = blockK; this->blockM = blockM;
            UpdateUnitSize(); Allocate(false);
            memcpy(cpuData, oriData, GetBytes());
            return;
        }
        if (dataType == oriDataType &&
            (dataType == DataType::NVFP4 || dataType == DataType::NVFP4_BLOCK_16 ||
             dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
             dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
             dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
             dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             dataType == DataType::INT4_GROUP32)) {
            this->blockK = blockK;
            this->blockM = blockM;
            if (dataType == DataType::NVFP4) {
                this->scales.clear();
            } else if (dataType == DataType::NVFP4_BLOCK_16 ||
                       dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
                       dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                       dataType == DataType::NVFP4_BLOCK_16_E4M3) {
                // NVFP4_BLOCK_16 keeps its block scales inline.  oriScales, when
                // present, contains only the tensor-level dequant multiplier
                // retained by the safetensors loader for Marlin preparation.
                this->scales.clear();
                if (oriScales != nullptr) {
                    this->scales.push_back(oriScales[0]);
                }
            }
            if (dataType == DataType::INT4_GROUP32) {
                AssertInFastLLM(this->dims.size() == 2 && this->dims[1] % 32 == 0,
                                "INT4_GROUP32 requires a 2D weight with columns divisible by 32.\n");
                this->perChannelAxis = 0;
                this->groupCnt = 32;
                this->group = this->dims[1] / 32;
            }
            data.UpdateUnitSize();
            data.Allocate(false);
            if (oriData != nullptr) {
                memcpy(data.cpuData, oriData, data.GetBytes());
            }
            return;
        }
        data.UpdateUnitSize();
        data.Allocate();
        if (dataType == oriDataType) {
            if (oriData != nullptr) {
                memcpy(data.cpuData, oriData, data.GetBytes());
            } 
            if (dataType == DataType::INT4_GROUP) {
                int k = this->dims[0], m = this->dims[1], group = (m - 1) / groupCnt + 1;
                this->group = group;
                this->groupCnt = groupCnt;
                data.mins.resize(k * group);
                data.scales.resize(k * group);
                memcpy(data.mins.data(), oriMins, k * group * sizeof(float));
                memcpy(data.scales.data(), oriScales, k * group * sizeof(float));
                // AWQ stores an integer zero point separately from its FP16
                // scale.  Keep that integer when the supplied affine metadata
                // is exactly representable as (q - zero) * scale.  Rebuilding
                // a FP16 min later introduces an avoidable second rounding and
                // can accumulate across many recurrent MoE layers.
                data.zeros.resize(k * group);
                bool hasIntegerZeroPoints = true;
                for (int i = 0; i < k * group; i++) {
                    const float scale = data.scales[i];
                    const float minValue = data.mins[i];
                    if (!std::isfinite(scale) || !std::isfinite(minValue)) {
                        hasIntegerZeroPoints = false;
                        break;
                    }
                    if (scale == 0.0f) {
                        if (minValue != 0.0f) {
                            hasIntegerZeroPoints = false;
                            break;
                        }
                        data.zeros[i] = 0;
                        continue;
                    }
                    const int zero = (int)std::lroundf(-minValue / scale);
                    const float error = std::fabs(minValue + scale * zero);
                    const float tolerance = std::max(1e-7f, std::fabs(scale) * 1e-4f);
                    if (zero < 0 || zero > 15 || error > tolerance) {
                        hasIntegerZeroPoints = false;
                        break;
                    }
                    data.zeros[i] = zero;
                }
                if (!hasIntegerZeroPoints) {
                    data.zeros.clear();
                }
                data.perChannelAxis = 0;
                /* data.perChannelsConfigs.resize(k * group);
                for (int i = 0; i < k * group; i++) {
                    data.perChannelsConfigs[i] = LowBitConfig(data.mins[i], data.mins[i] + 15 * data.scales[i], 4, 1);
                    data.perChannelsConfigs[i].min = data.mins[i];
                    data.perChannelsConfigs[i].scale = data.scales[i];
                } */
            } else if (dataType == DataType::FP8_E4M3 || dataType == DataType::NVFP4) {
                this->blockK = blockK;
                this->blockM = blockM;
                // Some non-linear checkpoint tensors (for example Qwen4-Exp's
                // sharded PLE lookup table) intentionally keep raw E4M3 bytes
                // and apply one external scalar after gathering.  They have no
                // block-scale metadata and must remain valid Data objects.
                if (!(dataType == DataType::FP8_E4M3 && oriScales == nullptr)) {
                    int rows = 1;
                    for (int i = 0; i + 1 < (int)this->dims.size(); i++) {
                        rows *= this->dims[i];
                    }
                    int cols = this->dims.back();
                    int ks = (rows - 1) / this->blockK + 1;
                    int ms = (cols - 1) / this->blockM + 1;
                    data.scales.resize(ks * ms);
                    memcpy(data.scales.data(), oriScales, ks * ms * sizeof(float));
                }
            }
        } else if (oriDataType == DataType::BFLOAT16
                && dataType == DataType::FLOAT16) {
            uint16_t *a = (uint16_t*)data.cpuData;
            uint16_t *b = (uint16_t*)oriData;
            int len = data.Count(0);
            for (int i = 0; i < len; i++) {
                a[i] = bf16tofp16.dict[b[i]];
            }
        } else if (oriDataType == DataType::FLOAT32 
                && dataType == DataType::FLOAT16) {
            uint16_t *a = (uint16_t*)data.cpuData;
            float *b = (float*)oriData;
            int len = data.Count(0);
            for (int i = 0; i < len; i++) {
                a[i] = float_to_half(b[i]);
            }
        } else if (oriDataType == DataType::FLOAT32
                && dataType == DataType::BFLOAT16) {
            uint16_t *a = (uint16_t*)data.cpuData;
            float *b = (float*)oriData;
            int len = data.Count(0);
            for (int i = 0; i < len; i++) {
                a[i] = ((uint32_t*)&b[i])[0] >> 16;
            }
        } else if ((oriDataType == DataType::FLOAT32 ||
                    oriDataType == DataType::BFLOAT16) &&
                   dataType == DataType::INT4_GROUP32) {
            AssertInFastLLM(
                data.dims.size() == 2 && data.dims[0] > 0 &&
                    data.dims[1] > 0 && data.dims[1] % 32 == 0,
                "INT4_GROUP32 quantization requires a 2D weight with columns divisible by 32.\n");
            const int rows = data.dims[0];
            const int columns = data.dims[1];
            const int groups = columns / 32;
            const size_t rowBytes = GetDataBytes(
                DataType::INT4_GROUP32, 1, columns);
            const float *floatSource = oriDataType == DataType::FLOAT32
                ? (const float*)oriData : nullptr;
            const uint16_t *bf16Source = oriDataType == DataType::BFLOAT16
                ? (const uint16_t*)oriData : nullptr;
            auto sourceValue = [&](size_t index) {
                return floatSource != nullptr
                    ? floatSource[index]
                    : bf16tofp32.dict[bf16Source[index]];
            };
            auto quantize = [](float value, float scale) {
                if (scale == 0.0f) {
                    return 8;
                }
                return std::max(
                    0, std::min(15, (int)std::lround(value / scale) + 8));
            };

            for (int row = 0; row < rows; row++) {
                uint8_t *destinationRow =
                    data.cpuData + (size_t)row * rowBytes;
                for (int group = 0; group < groups; group++) {
                    const size_t sourceOffset =
                        (size_t)row * columns + (size_t)group * 32;
                    float absMax = 0.0f;
                    for (int column = 0; column < 32; column++) {
                        absMax = std::max(
                            absMax,
                            std::fabs(sourceValue(sourceOffset + column)));
                    }
                    const uint16_t scaleBits = Float32ToBFloat16RNEBits(
                        absMax == 0.0f ? 0.0f : absMax / 7.0f);
                    memcpy(destinationRow +
                               GetInt4Group32ScaleOffset(group, groups),
                           &scaleBits, sizeof(scaleBits));
                    const float scale = BFloat16BitsToFloat32(scaleBits);
                    uint8_t *packed = destinationRow +
                        GetInt4Group32DataOffset(group, groups);
                    for (int column = 0; column < 32; column += 2) {
                        const int high = quantize(
                            sourceValue(sourceOffset + column), scale);
                        const int low = quantize(
                            sourceValue(sourceOffset + column + 1), scale);
                        packed[column / 2] =
                            (uint8_t)((high << 4) | low);
                    }
                }
            }
            data.perChannelAxis = 0;
            data.groupCnt = 32;
            data.group = groups;
        } else if ((oriDataType == DataType::FLOAT32 || oriDataType == DataType::BFLOAT16) &&
                   dataType == DataType::FP8_E4M3_PERCHANNEL) {
            AssertInFastLLM(data.dims.size() == 2, "FP8 per-channel quantization requires a matrix.");
            // E4M3 finite saturation, round-to-nearest-even, including subnormals.
            auto encode = [](float value) -> uint8_t {
                uint32_t bits; memcpy(&bits, &value, sizeof(bits));
                const uint8_t sign = (bits >> 24) & 128;
                bits &= 0x7fffffff;
                if (bits > 0x7f800000) return sign | 127;
                if (bits >= 0x43e00000) return sign | 126; // 448 and infinity
                if (bits < 0x3c800000) {
                    float magnitude; memcpy(&magnitude, &bits, sizeof(bits));
                    float scaled = magnitude * 512.f;
                    int rounded = (int)scaled;
                    float tail = scaled - rounded;
                    rounded += tail > .5f || (tail == .5f && (rounded & 1));
                    return sign | rounded;
                }
                int exponent = int(bits >> 23) - 127 + 7;
                uint32_t fraction = bits & 0x7fffff;
                int rounded = (fraction + 0x7ffff + ((fraction >> 20) & 1)) >> 20;
                return sign | std::min(126, exponent * 8 + rounded);
            };
            const int rows = data.dims[0], columns = data.dims[1];
            auto source = [&](size_t i) { return oriDataType == FLOAT32 ? ((float *)oriData)[i]
                : BFloat16BitsToFloat32(((uint16_t *)oriData)[i]); };
            for (int row = 0; row < rows; ++row) {
                float maximum = 0;
                for (int col = 0; col < columns; ++col)
                    maximum = std::max(maximum, std::fabs(source(size_t(row) * columns + col)));
                const float scale = std::max(maximum / 448.f, 1.e-12f);
                auto *out = data.cpuData + size_t(row) * (columns + sizeof(float));
                memcpy(out + columns, &scale, sizeof(scale));
                for (int col = 0; col < columns; ++col)
                    out[col] = encode(source(size_t(row) * columns + col) / scale);
            }
            data.perChannelAxis = 0;
        } else if ((oriDataType == DataType::FLOAT32 || oriDataType == DataType::BFLOAT16)
                && dataType == DataType::INT4_GROUP) {
            int bit = (dataType == DataType::INT4_GROUP) ? 4 : 8;
            int type = (bit == 4) ? 1 : 0;
            int k = data.dims[0], m = data.dims[1];
            if (groupCnt == -1) {
                groupCnt = 128;
            }
            int group = (m - 1) / groupCnt + 1;
            std::vector<LowBitConfig> configs;
            std::vector<uint8_t> uDatas;
            configs.resize(k * group);

            int bytes = k * m;
            if (bit == 4) {
                bytes = (k * m + 1) / 2;
            }
            uDatas.resize(bytes);
            if (oriDataType == DataType::FLOAT32) {
                (MultiThreadGroupQuantizationOp(0, k, m, (float*)oriData, uDatas.data(), configs.data(), bit, group, groupCnt)).Run();
            } else if (oriDataType == DataType::BFLOAT16) {
                (MultiThreadGroupQuantizationBF16Op(0, k, m, (uint16_t*)oriData, uDatas.data(), configs.data(), bit, group, groupCnt)).Run();
            }
            data.perChannelAxis = 0;
            // data.perChannelsConfigs.resize(k * group);
            data.group = group;
            data.groupCnt = groupCnt;
            // data.zeros.resize(k * group);
            data.scales.resize(k * group);
            data.mins.resize(k * group);
            for (int i = 0; i < k * group; i++) {
                auto config = LowBitConfig(configs[i].min, configs[i].max, bit, type);
                data.mins[i] = config.min;
                // data.zeros[i] = config.zeroPoint;
                data.scales[i] = config.scale;
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else if ((oriDataType == DataType::FLOAT32 || oriDataType == DataType::BFLOAT16) &&
                (dataType == DataType::INT8 || dataType == DataType::INT4_NOZERO)) {
            int bit = (dataType == DataType::INT4_NOZERO) ? 4 : 8;
            int type = (bit == 4) ? 1 : 0;
            int k = data.dims[0], m = data.dims[1];
            std::vector<LowBitConfig> configs;
            std::vector<uint8_t> uDatas;
            configs.resize(k);

            int bytes = k * m;
            if (bit == 4) {
                bytes = (k * m + 1) / 2;
            }
            uDatas.resize(bytes);
            if (oriDataType == DataType::FLOAT32) {
                (MultiThreadPerChannelQuantizationOp(0, k, m, (float *) oriData, uDatas.data(), configs.data(), bit)).Run();
            } else if (oriDataType == DataType::BFLOAT16) {
                (MultiThreadPerChannelQuantizationBF16Op(0, k, m, (uint16_t *) oriData, uDatas.data(), configs.data(), bit)).Run();
            }
            data.perChannelAxis = 0;
            data.perChannelsConfigs.resize(k);
            data.zeros.resize(k);
            data.scales.resize(k);
            data.mins.resize(k);
            for (int i = 0; i < k; i++) {
                data.perChannelsConfigs[i] = LowBitConfig(configs[i].min, configs[i].max, bit, type);
                data.mins[i] = data.perChannelsConfigs[i].min;
                data.zeros[i] = data.perChannelsConfigs[i].zeroPoint;
                data.scales[i] = data.perChannelsConfigs[i].scale;
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else if ((oriDataType == DataType::FLOAT32 || oriDataType == DataType::BFLOAT16) &&
                (dataType == DataType::BASE3_GROUP)) {
            int k = data.dims[0], m = data.dims[1];
            if (groupCnt == -1) {
                groupCnt = 128;
            }
            int group = (m - 1) / groupCnt + 1;
            int bytesPerGroup = ((groupCnt - 1) / 5) + 1;
            std::vector<uint16_t> scales;
            std::vector<uint8_t> uDatas;
            scales.resize(k * group);
            int bytes = k * group * bytesPerGroup;
            uDatas.resize(bytes);
            data.group = group;
            data.groupCnt = groupCnt;
            data.halfScales.resize(k * group);

            if (oriDataType == DataType::FLOAT32) {
               (MultiThreadBase3GroupQuantizationOp(0, k, m, (float*)oriData, uDatas.data(), data.halfScales.data(), group, groupCnt)).Run();
            } else if (oriDataType == DataType::BFLOAT16) {
               (MultiThreadBase3GroupQuantizationBF16Op(0, k, m, (uint16_t*)oriData, uDatas.data(), data.halfScales.data(), group, groupCnt)).Run();
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else if ((oriDataType == DataType::FLOAT32 || oriDataType == DataType::BFLOAT16)
                && dataType == DataType::INT2_GROUP) {
            int bit = 2;
            int type = 1;
            int k = data.dims[0], m = data.dims[1];
            if (groupCnt == -1) {
                groupCnt = 32;
            }
            int group = (m - 1) / groupCnt + 1;
            std::vector<LowBitConfig> configs;
            std::vector<uint8_t> uDatas;
            configs.resize(k * group);

            int bytes = k * m / 4;
            uDatas.resize(bytes);
            if (oriDataType == DataType::FLOAT32) {
                (MultiThreadGroupQuantizationOp(0, k, m, (float*)oriData, uDatas.data(), configs.data(), bit, group, groupCnt)).Run();
            } else if (oriDataType == DataType::BFLOAT16) {
                (MultiThreadGroupQuantizationBF16Op(0, k, m, (uint16_t*)oriData, uDatas.data(), configs.data(), bit, group, groupCnt)).Run();
            }
            data.perChannelAxis = 0;
            data.group = group;
            data.groupCnt = groupCnt;
            data.scales.resize(k * group);
            data.mins.resize(k * group);
            for (int i = 0; i < k * group; i++) {
                auto config = LowBitConfig(configs[i].min, configs[i].max, bit, type);
                data.mins[i] = config.min;
                data.scales[i] = config.scale;
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else if (oriDataType == DataType::FLOAT32 && dataType == DATA_GGUF_FORMAT) {
            uint8_t *a = (uint8_t*)data.cpuData;
            float *b = (float*)oriData;
            int len = data.dims[0] * data.dims[1];

            auto from_float = ggml_type_from_float_ref((ggml_type)data.ggmlType);
            if (from_float == nullptr) {
                printf("Failed to find convert function for %s\n", ggml_type_name((ggml_type)data.ggmlType));
                exit(0);
            }
            from_float (
                b, a, len
            );
        } else {
            ErrorInFastLLM("wrong data type " + dataTypeNames[oriDataType][0] + " -> " + dataTypeNames[dataType][0]);
        }
    }

    uint64_t Data::Count(int i) const {
        if (this->dataType == DataType::DATA_GGUF_FORMAT && i == 0) {
            return ggml_nbytes((ggml_tensor*)this->ggmlTensor);
        }
        if (i >= this->dims.size()) {
            return 1;
        }
        if (i - 1 >= 0 && i - 1 < this->strides.size()) {
            return this->strides[i - 1];
        }
        return this->dims[i] * this->strides[i];
    }

    void Data::UpdateUnitSize() {
        if (dataType == DataType::EXL3) {
            unitSize = unitSizeDiv = 1;
            expansionBytes = ((dims.size() == 2 || dims.size() == 3) && blockK > 0 && blockM > 0) ? Exl3StorageBytes(*this) : 0;
            return;
        }
        if (this->dataType == DataType::INT4_GROUP32 && this->dims.size() >= 2) {
            const int columns = this->dims.back();
            AssertInFastLLM(columns % 32 == 0,
                            "INT4_GROUP32 columns should be divisible by 32.\n");
            this->perChannelAxis = 0;
            this->groupCnt = 32;
            this->group = columns / 32;
        }
        if (this->dataType == DataType::FLOAT32) {
            this->unitSize = 4;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::BFLOAT16 ||
                this->dataType == DataType::INT16 ||
                this->dataType == DataType::FLOAT16) {
            this->unitSize = 2;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::INT8 || this->dataType == DataType::FP8_E4M3 ||
                   this->dataType == DataType::FP8_E4M3_MARLIN ||
                   this->dataType == DataType::FP8_E4M3_PERCHANNEL) {
            this->unitSize = 1;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::NVFP4) {
            this->unitSize = 1;
            this->unitSizeDiv = 2;
        } else if (this->dataType == DataType::NVFP4_BLOCK_16_S884) {
            this->unitSize = 10;
            this->unitSizeDiv = 16;
        } else if (this->dataType == DataType::FP4_E2M1) {
            this->unitSize = 9;
            this->unitSizeDiv = 16;
        } else if (this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                   this->dataType == DataType::NVFP4_BLOCK_16 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                   this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
                   this->dataType == DataType::INT4_GROUP32) {
            this->unitSize = 1;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::INT4 
                || this->dataType == DataType::INT4_NOZERO
                || this->dataType == DataType::INT4_GROUP) {
            this->unitSize = 1;
            this->unitSizeDiv = 2;
        } else if (this->dataType == DataType::INT2
                || this->dataType == DataType::INT2_GROUP) {
            this->unitSize = 1;
            this->unitSizeDiv = 4;
        } else if (this->dataType == DataType::BIT) {
            this->unitSize = 1;
            this->unitSizeDiv = 8;
        } else if (this->dataType == DataType::INT32PARAM || this->dataType == DataType::INT32) {
            this->unitSize = 4;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::DATA_GGUF_FORMAT) {
            // 用GGUF的函数来计算长度
            this->unitSize = 1;
            this->unitSizeDiv = 1;
        }

        if ((this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
             this->dataType == DataType::FP8_E4M3_PERCHANNEL ||
             this->dataType == DataType::NVFP4_BLOCK_16 ||
             this->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
             this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             this->dataType == DataType::INT4_GROUP32) && this->dims.size() >= 2) {
            size_t rows = 0, columns = 0;
            FastllmGetPackedRowsCols(this->dims, rows, columns);
            this->expansionBytes = GetDataBytes(this->dataType, rows, columns);
        } else if (this->dataType == DataType::NVFP4 && this->dims.size() == 2 &&
            this->blockK > 0 && this->blockM > 0 && this->scales.empty()) {
            this->expansionBytes = GetNVFP4StorageBytes(this->dims[0], this->dims[1], this->blockK, this->blockM);
        } else {
            this->expansionBytes = this->expansionSize == 0 ? 0 :
                (this->expansionSize * this->unitSize - 1) / this->unitSizeDiv + 1;
        }
    }

    void Data::Resize(const std::vector<int> &dims) {
#ifdef USE_CUDA
        if (this->cudaNativeNvfp4Layout && this->dims != dims) FastllmCudaRestoreNativeNvfp4(*this);
#endif
        std::vector <int> oldDims = this->dims;
        uint64_t oldCount = 1, newCount = 1;
        for (int v : oldDims) {
            oldCount *= v;
        }
        for (int v : dims) {
            newCount *= v;
        }
        this->dims = dims;
        this->UpdateUnitSize();

        if (this->dataType == DATA_GGUF_FORMAT) {
            std::vector <int> cur = dims;
            std::reverse(cur.begin(), cur.end());

            if (this->ggmlTensor == nullptr) {
                this->ggmlTensor = new ggml_tensor();
            }
            ggml_tensor* tensor = (ggml_tensor*)this->ggmlTensor;
            tensor->type = (ggml_type)this->ggmlType;
            for (int j = 0; j < GGML_MAX_DIMS; j++) {
                tensor->ne[j] = 1;
                if (j < cur.size()) {
                    tensor->ne[j] = cur[j];
                }
            }

            {
                tensor->type = (ggml_type)this->ggmlType;
                const size_t  type_size = ggml_type_size(tensor->type);
                const int64_t blck_size = ggml_blck_size(tensor->type);
                tensor->nb[0] = type_size;
                tensor->nb[1] = tensor->nb[0] * (tensor->ne[0] / blck_size);
                for (int j = 2; j < GGML_MAX_DIMS; ++j) {
                    tensor->nb[j] = tensor->nb[j - 1] * tensor->ne[j - 1];
                }
            }
        }

        if (this->expansionDims.size() == 0) {
            this->strides.resize(dims.size(), 1);
            this->strides.back() = 1;
            for (int i = this->dims.size() - 2; i >= 0; i--) {
                this->strides[i] = this->dims[i + 1] * this->strides[i + 1];
            }
        }

        if (this->multiDeviceData && this->tpLayout == TP_LAYOUT_SHARDED && !this->dims.empty()) {
            int axis = (this->tpAxis % (int)this->dims.size() + (int)this->dims.size()) % (int)this->dims.size();
            long long totalRange = 0;
            for (auto &it : this->tpRanges) {
                for (auto &range : it.second) {
                    totalRange += range.second - range.first;
                }
            }
            if (oldCount != newCount && totalRange > 0 && totalRange != this->dims[axis]) {
                for (auto &it : this->multiDeviceDatas) {
                    delete it.second;
                }
                this->multiDeviceDatas.clear();
                this->multiDeviceData = false;
                this->ClearTensorParallelLayout();
                return;
            }
        }
    }

    void Data::Reshape(const std::vector<int> &dims) {
        if (this->dims == dims) {
            return;
        }
#ifdef USE_CUDA
        if (this->cudaNativeNvfp4Layout) FastllmCudaRestoreNativeNvfp4(*this);
#endif
        std::vector <int> oldDims = this->dims;
        std::vector <int> outputDims = dims;
        uint64_t old = 1;
        for (int i : this->dims) {
            old *= i;
        }
        int index = -1;
        uint64_t mul = 1;
        for (int i = 0; i < dims.size(); i++) {
            if (dims[i] < 0) {
                if (index == -1) {
                    index = i;
                } else {
                    ErrorInFastLLM("Reshape error.\n");
                }
            } else {
                mul *= dims[i];
            }
        }
        outputDims = dims;
        if (index == -1) {
            AssertInFastLLM(mul == old, "Reshape error.\n");
        } else {
            AssertInFastLLM(mul != 0, "Reshape error.\n");
            AssertInFastLLM(old % mul == 0, "Reshape error.\n");
            outputDims[index] = old / mul;
        }
        Resize(outputDims);

        if (!this->multiDeviceData || this->tpLayout == TP_LAYOUT_NONE) {
            return;
        }

        if (this->tpLayout == TP_LAYOUT_REPLICATED) {
            this->tpGlobalDims = outputDims;
            for (auto &it : this->multiDeviceDatas) {
                if (it.second != nullptr) {
                    it.second->Resize(outputDims);
                }
            }
            return;
        }

        auto normalizeAxis = [](int axis, int dimsLen) {
            return (axis % dimsLen + dimsLen) % dimsLen;
        };
        auto sumRanges = [](const std::map<int, std::vector<std::pair<int, int>>> &tpRanges) {
            long long total = 0;
            for (auto &it : tpRanges) {
                for (auto &range : it.second) {
                    total += range.second - range.first;
                }
            }
            return total;
        };
        auto scaleRanges = [&](int mul, int div) {
            for (auto &it : this->tpRanges) {
                for (auto &range : it.second) {
                    range.first = range.first * mul / div;
                    range.second = range.second * mul / div;
                }
            }
        };

        int oldAxis = normalizeAxis(this->tpAxis, (int)oldDims.size());
        int newAxis = oldAxis;
        bool validOldRanges = sumRanges(this->tpRanges) == oldDims[oldAxis];
        if ((int)oldDims.size() + 1 == (int)outputDims.size() &&
            oldAxis == (int)oldDims.size() - 1 &&
            outputDims.back() > 0 &&
            oldDims.back() == outputDims[(int)outputDims.size() - 2] * outputDims.back()) {
            newAxis = (int)outputDims.size() - 2;
            if (validOldRanges) {
                scaleRanges(1, outputDims.back());
            }
        } else if ((int)oldDims.size() == 4 && (int)outputDims.size() == 3 &&
                   oldAxis == 1 && oldDims[0] == 1 &&
                   outputDims[0] == oldDims[1] &&
                   outputDims[1] == oldDims[2] &&
                   outputDims[2] == oldDims[3]) {
            newAxis = 0;
        } else if ((int)oldDims.size() == 3 && (int)outputDims.size() == 3 &&
                   oldAxis == 0 &&
                   outputDims[0] * outputDims[1] == oldDims[1] &&
                   outputDims[2] == oldDims[0] * oldDims[2]) {
            newAxis = 2;
            if (validOldRanges) {
                scaleRanges(oldDims[2], 1);
            }
        }

        this->tpAxis = newAxis;
        this->tpGlobalDims = outputDims;

        int axis = normalizeAxis(this->tpAxis, (int)outputDims.size());
        long long other = 1;
        for (int i = 0; i < (int)outputDims.size(); i++) {
            if (i != axis) {
                other *= outputDims[i];
            }
        }
        AssertInFastLLM(other > 0, "Tensor parallel reshape error.\n");
        int offset = 0;
        for (auto &it : this->multiDeviceDatas) {
            if (it.second == nullptr) {
                continue;
            }
            std::vector <int> localDims = outputDims;
            auto rangeIt = this->tpRanges.find(it.first);
            if (validOldRanges && rangeIt != this->tpRanges.end() && !rangeIt->second.empty()) {
                int localAxis = 0;
                for (auto &range : rangeIt->second) {
                    localAxis += range.second - range.first;
                }
                localDims[axis] = localAxis;
            } else {
                long long localCount = it.second->Count(0);
                AssertInFastLLM(localCount % other == 0, "Tensor parallel reshape local count mismatch.\n");
                int localAxis = (int)(localCount / other);
                localDims[axis] = localAxis;
                this->tpRanges[it.first].clear();
                this->tpRanges[it.first].push_back({offset, offset + localAxis});
                offset += localAxis;
            }
            it.second->Resize(localDims);
        }
    }

    uint64_t Data::GetBytes() const {
        if (this->dims.empty() || this->strides.empty() || this->Count(0) == 0) {
            return 0;
        }
        if (this->dataType == DataType::EXL3) return Exl3StorageBytes(*this);
        if (this->dataType == DataType::DATA_GGUF_FORMAT) {
            return ggml_nbytes((ggml_tensor*)this->ggmlTensor);
        }
        if (this->dataType == DataType::NVFP4 && this->dims.size() == 2 &&
            this->blockK > 0 && this->blockM > 0 && this->scales.empty()) {
            return GetNVFP4StorageBytes(this->dims[0], this->dims[1], this->blockK, this->blockM);
        }
        if ((this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
             this->dataType == DataType::FP8_E4M3_PERCHANNEL ||
             this->dataType == DataType::NVFP4_BLOCK_16 ||
             this->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
             this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             this->dataType == DataType::INT4_GROUP32) && this->dims.size() >= 2) {
            size_t rows = 0, columns = 0;
            FastllmGetPackedRowsCols(this->dims, rows, columns);
            return GetDataBytes(this->dataType, rows, columns);
        }
        if (this->dataType >= 1000 && this->dataType < DataType::DATA_GGUF_FORMAT 
            && this->dims.size() == 2) {
            return GetDataBytes(this->dataType, this->dims[0], this->dims[1]);
        }
        return (this->strides[0] * this->dims[0] * this->unitSize - 1) / this->unitSizeDiv + 1;
    }

    void Data::MallocSpace(uint64_t size, bool zero) {
        this->expansionSize = size;
        if (dataType == DataType::EXL3) {
            expansionBytes = Exl3StorageBytes(*this);
        } else if ((this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
             this->dataType == DataType::FP8_E4M3_PERCHANNEL ||
             this->dataType == DataType::NVFP4_BLOCK_16 ||
             this->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
             this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             this->dataType == DataType::INT4_GROUP32) && this->dims.size() >= 2) {
            size_t rows = 0, columns = 0;
            FastllmGetPackedRowsCols(this->dims, rows, columns);
            this->expansionBytes = GetDataBytes(this->dataType, rows, columns);
        } else if (this->dataType == DataType::NVFP4 && this->dims.size() == 2 &&
            this->blockK > 0 && this->blockM > 0 && this->scales.empty() &&
            size == this->Count(0)) {
            this->expansionBytes = GetNVFP4StorageBytes(this->dims[0], this->dims[1], this->blockK, this->blockM);
        } else {
            this->expansionBytes = size == 0 ? 0 :
                (size * this->unitSize - 1) / this->unitSizeDiv + 1;
        }
        if (this->dataDevice == DataDevice::CPU) {
            this->cpuData = new uint8_t[this->expansionBytes];
            if (zero) {
                memset(this->cpuData, 0, this->expansionBytes*sizeof(uint8_t));
            }
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            this->cudaData = CudaMallocForData(*this, this->expansionBytes);
            this->cudaDataBorrowed = false;
            bool allocated = CheckCudaMallocForData(
                *this, this->cudaData, this->expansionBytes,
                "Data::MallocSpace", true);
            if (!allocated) {
                // The placeholder keeps host-side operator setup and TP/NCCL
                // sequencing intact until every rank reaches the common graph
                // abort barrier. Mark it borrowed and force the next eager
                // Allocate() to replace it with real storage.
                this->cudaDataBorrowed = true;
                this->expansionSize = 0;
                return;
            }
            if (this->multiDeviceData && this->tpLayout == TP_LAYOUT_NONE) {
                for (auto it : this->multiDeviceDatas) {
                    delete it.second;
                }
                this->multiDeviceData = false;
            }
            if (zero) {
                FastllmCudaMemset0(this->cudaData, this->expansionBytes);
            }
#else
            ErrorInFastLLM("Error: cuda is not supported.\n");
#endif
        }
    }

    void Data::FreeSpace() {
        if (isFake)
            return;
#if defined(USE_CUDA) && !defined(USE_ROCM)
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        FastllmCudaReleaseMxfp8CutlassCache(this);
#endif
        if (isModelWeight && (dataType == FLOAT16 || dataType == DATA_GGUF_FORMAT) && cudaData && !isFake && !cudaDataBorrowed)
            FastllmCudaReleasePackedHalfWeights(this);
        if (!this->isFake && this->extraCudaData.size() >= 7)
            FastllmCudaReleaseBFloat16FP8Auxiliary(*this);
        RetireCudaNvfp4ExpertTable(*this);
#endif

#if defined(USE_CUDA) && !defined(USE_ROCM)
        ReleaseCudaMoeWeightCaches(*this);
#endif
        if (this->cudaNativeNvfp4Layout) { this->cudaNativeNvfp4Layout = false; this->IsRepacked = false; }
        this->expansionSize = 0;
        this->expansionBytes = 0;
        if (this->cpuData != nullptr) {
#ifdef USE_MMAP
            if (this->mapFile == nullptr)
                delete[] this->cpuData;
#else
            delete[] this->cpuData;
#endif
            this->cpuData = nullptr;
        }
#ifdef USE_CUDA
        if (this->cudaData != nullptr) {
            if (!this->cudaDataBorrowed) {
                if (this->directMemory) {
                    FastllmCudaDirectFree(this->cudaData);
                } else {
                    FastllmCudaFree(this->cudaData);
                }
            }
            this->cudaData = nullptr;
            this->cudaDataBorrowed = false;
        }
#endif
    }

    void Data::Allocate() {
        if (!isFake && Count(0) > expansionSize) {
            FreeSpace();
            MallocSpace(Count(0));
        }
    }

    void Data::Allocate(bool zero) {
        if (!isFake && Count(0) > expansionSize) {
            FreeSpace();
            MallocSpace(Count(0), zero);
        }
    }

    void Data::Allocate(float v) {
        AssertInFastLLM(this->dataType == DataType::FLOAT32
                        || this->dataType == DataType::FLOAT16
                        || this->dataType == DataType::BFLOAT16, "Allocate error: Data's type should be float32, float16 or bfloat16.\n");
        this->Allocate();
        if (this->dataDevice == DataDevice::CPU) {
            if (this->dataType == DataType::FLOAT32) {
                float *f = (float*)cpuData;
                std::fill(f, f + Count(0), v);
            } else if (this->dataType == DataType::FLOAT16) {
                uint16_t *h = (uint16_t*)cpuData;
                std::fill(h, h + Count(0), float_to_half(v));
            } else if (this->dataType == DataType::BFLOAT16) {
                uint16_t *h = (uint16_t*)cpuData;
                uint16_t bf16v = (uint16_t)(*((uint32_t*)&v) >> 16);
                std::fill(h, h + Count(0), bf16v);
            }
        } if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            // IEEE float32/float16/bfloat16 all represent zero with all bits
            // cleared.  Initializing large CUDA caches through a pageable host
            // vector turns one logical memset into a synchronous H2D copy for
            // every request and layer, which is especially expensive during
            // batched prefill.
            if (v == 0.0f) {
                const uint64_t bytes = this->expansionDims.empty() &&
                    !this->isModelWeight && !this->isKVCache
                    ? std::min(this->GetBytes(), this->expansionBytes)
                    : this->expansionBytes;
                FastllmCudaMemset0(this->cudaData, bytes);
            } else if (this->dataType == DataType::FLOAT32) {
                std::vector <float> f = std::vector <float> (Count(0), v);
                FastllmCudaCopyFromHostToDevice(cudaData, f.data(), Count(0) * sizeof(float));
            } else if (this->dataType == DataType::FLOAT16) {
                std::vector <uint16_t> f = std::vector <uint16_t> (Count(0), float_to_half(v));
                FastllmCudaCopyFromHostToDevice(cudaData, f.data(), Count(0) * sizeof(uint16_t));
            } else if (this->dataType == DataType::BFLOAT16) {
                uint16_t bf16v = (uint16_t)(*((uint32_t*)&v) >> 16);
                std::vector <uint16_t> f = std::vector <uint16_t> (Count(0), bf16v);
                FastllmCudaCopyFromHostToDevice(cudaData, f.data(), Count(0) * sizeof(uint16_t));
            }
#endif
        } else {
            // TODO: 别的设备上的初始化
        }
    }

    void Data::Expansion(const std::vector<int> &dims) {
#ifdef USE_CUDA
        if (this->cudaNativeNvfp4Layout) FastllmCudaRestoreNativeNvfp4(*this);
#endif
        if (this->dims.size() == 0) {
            this->directMemory = true;
            this->strides.resize(dims.size(), 1);
            this->strides.back() = 1;
            for (int i = dims.size() - 2; i >= 0; i--) {
                this->strides[i] = dims[i + 1] * this->strides[i + 1];
            }
            this->expansionDims = dims;
            this->MallocSpace(this->strides[0] * dims[0]);
            return;
        }

        AssertInFastLLM(dims.size() == this->dims.size(), "Expansion error: real dims's size should equal to expansion dims's size.\n");
        for (int i = 0; i < dims.size(); i++) {
            AssertInFastLLM(dims[i] == -1 || dims[i] >= this->dims[i], "Expansion error: real size should <= expansion size.\n");
        }

        int axis = -1;
        for (int i = 0; i < this->dims.size(); i++) {
            if (this->dims[i] < dims[i]) {
                axis = i;
                break;
            }
        }

        // Logical zero-length views can retain reserved storage (for example
        // a speculative QSA tail after rollback). There is nothing to copy,
        // and Count(axis) can be zero even though expansionBytes is nonzero.
        const bool hasValues = std::all_of(this->dims.begin(), this->dims.end(),
                                          [](int size) { return size > 0; });
        const uint64_t input1Stride = this->Count(axis);

        this->strides.resize(dims.size(), 1);
        this->strides.back() = 1;
        for (int i = this->dims.size() - 2; i >= 0; i--) {
            this->strides[i] = std::max(this->dims[i + 1], dims[i + 1]) * this->strides[i + 1];
        }
        this->expansionDims = dims;
        auto strideBytes = [&](uint64_t elements) -> size_t {
            return this->dataType == FP4_E2M1 ? GetDataBytes(FP4_E2M1, 1, elements)
                                              : elements * this->unitSize;
        };
        if (this->expansionBytes != 0) {
            if (this->dataDevice == DataDevice::CPU) {
                uint8_t *old = this->cpuData;
                MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
                int outer = hasValues ? this->Count(0) / this->Count(axis) : 0;
                if (outer > 0) {
                    const size_t dstPitch = strideBytes(this->Count(axis));
                    const size_t srcPitch = strideBytes(input1Stride);
                    const size_t width = strideBytes(this->dims[axis] * this->strides[axis]);
                    for (int o = 0; o < outer; ++o)
                        memcpy(this->cpuData + o * dstPitch, old + o * srcPitch, width);
                }
                delete[] old;
            } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
                uint8_t *old = (uint8_t*)this->cudaData;
                bool oldBorrowed = this->cudaDataBorrowed;
                MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
                int outer = hasValues ? this->Count(0) / this->Count(axis) : 0;
                if (getenv("FASTLLM_2DCOPY_TRACE") != nullptr) {
                    // 诊断（默认关闭，仅 FASTLLM_2DCOPY_TRACE=1 时打印）：
                    // 这次扩容拷贝的全部几何参数，用于判断是否 width > 行距。
                    const size_t traceWidth = strideBytes(this->dims[axis] * this->strides[axis]);
                    const size_t traceDstPitch = strideBytes(this->Count(axis));
                    const size_t traceSrcPitch = strideBytes(input1Stride);
                    printf("[EXPANSION] axis=%d outer=%d inner=%d unitSize=%d unitSizeDiv=%d "
                           "width=%llu dstPitch=%llu srcPitch=%llu width>dstPitch=%d width>srcPitch=%d\n",
                           axis, outer, (int)this->strides[axis], this->unitSize, this->unitSizeDiv,
                           (unsigned long long)traceWidth,
                           (unsigned long long)traceDstPitch,
                           (unsigned long long)traceSrcPitch,
                           (int)(traceWidth > traceDstPitch),
                           (int)(traceWidth > traceSrcPitch));
                    printf("            dims=[");
                    for (int di = 0; di < (int)this->dims.size(); di++) printf("%d%s", this->dims[di], di + 1 < (int)this->dims.size() ? "," : "");
                    printf("] target=[");
                    for (int di = 0; di < (int)dims.size(); di++) printf("%d%s", dims[di], di + 1 < (int)dims.size() ? "," : "");
                    printf("] strides=[");
                    for (int di = 0; di < (int)this->strides.size(); di++) printf("%d%s", (int)this->strides[di], di + 1 < (int)this->strides.size() ? "," : "");
                    printf("] expansionDims=[");
                    for (int di = 0; di < (int)this->expansionDims.size(); di++) printf("%d%s", this->expansionDims[di], di + 1 < (int)this->expansionDims.size() ? "," : "");
                    printf("] device=%d dataType=%d\n", (int)this->dataDevice, (int)this->dataType);
                    fflush(stdout);
                }
                if (outer > 0) {
                    FastllmCudaMemcpy2DDeviceToDevice(this->cudaData, strideBytes(this->Count(axis)),
                        old, strideBytes(input1Stride), strideBytes(this->dims[axis] * this->strides[axis]), outer);
                }
                if (!oldBorrowed) {
                    CudaFreeForData(*this, old);
                }
                // Growing one tensor must not discard the workspaces needed
                // by the next operators. Bound idle storage on the current
                // device only so concurrent TP ranks never lock each other's
                // pool mutexes while another rank drains collectives in malloc.
                FastllmCudaTrimBigBufferCurrentDevice();
#else
                ErrorInFastLLM("Error: cuda is not supported.\n");
#endif
            }
        } else {
            MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
        }
    }

    Data::~Data() {
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
        if (isBasaltWeight) ForgetBasaltI8Projection(*this);
#endif
#ifdef USE_CUDA
        if (this->dataType == DataType::EXL3 && !this->isFake) FastllmCudaReleaseExl3(this);
#endif
        if (this->isDiskWeight) {
            ReleaseDiskMoeCache(this);
        }
#ifdef USE_CUDA
#ifndef USE_ROCM
        ReleaseCudaMoeWeightCaches(*this);
#endif
        // Hash-route tables keep per-device CUDA replicas while the owning
        // Data is alive. Retire them before either this object or its CPU
        // allocation can be reused by a subsequently loaded model.
        if (this->hasDeepSeekV4RouteTableCache) {
            FastllmCudaReleaseDeepSeekV4RouteTableCache(this);
        }

        // Retire routed-expert caches owned by this Data before its address can
        // be reused by a subsequently loaded model. These calls are no-ops for
        // weights that were never used as cache keys.
        if (this->dataType == DataType::NVFP4 && this->isModelWeight) {
            if (this->directMemory) {
                MultiCudaReleaseMoeWeightCaches(this);
                FastllmCudaReleaseMergeMOEVllmMarlinCache(this);
            }
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
            FastllmCudaReleaseMergeMOEDeepGemmSm120Cache(this);
#endif
        } else if ((this->dataType == DataType::INT4_GROUP && this->isModelWeight) ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
            FastllmCudaReleaseMergeMOEVllmMarlinCache(this);
        }
#endif
        if (isFake) {
            return;
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        FastllmCudaReleaseMxfp8CutlassCache(this);
#endif
        if (isModelWeight && (dataType == FLOAT16 || dataType == DATA_GGUF_FORMAT) && cudaData && !isFake && !cudaDataBorrowed)
            FastllmCudaReleasePackedHalfWeights(this);
        if (!this->isFake && this->extraCudaData.size() >= 7)
            FastllmCudaReleaseBFloat16FP8Auxiliary(*this);
        RetireCudaNvfp4ExpertTable(*this);
#endif
        if (!this->kvMemCache && this->isPagedKVCache && !this->pageIndex.empty()) {
            this->pagedKVCacheData->ReleasePageIndices(this->pageIndex);
        }
        if (this->multiDeviceData) {
            for (auto it : this->multiDeviceDatas) {
                delete it.second;
            }
        }
        if (this->cpuData != nullptr)
#ifdef USE_MMAP
            if (this->mapFile == nullptr)
                delete[] this->cpuData;
#else
           delete[] this->cpuData;
#endif
#ifdef USE_CUDA
        if (this->cudaData != nullptr) {
            if (!this->cudaDataBorrowed) {
                if (this->directMemory) {
                    FastllmCudaDirectFree(this->cudaData);
                } else {
                    FastllmCudaFree(this->cudaData);
                }
            }
        }
#endif
#ifdef USE_NUMAS
        ReleaseNumasMoeWeightArena(this);
#endif
    }

    bool Data::IsTensorParallel() const {
        return this->tpLayout != TP_LAYOUT_NONE;
    }

    bool Data::IsTensorParallelReplicated() const {
        return this->tpLayout == TP_LAYOUT_REPLICATED;
    }

    bool Data::IsTensorParallelSharded() const {
        return this->tpLayout == TP_LAYOUT_SHARDED;
    }

    void Data::ClearTensorParallelLayout() {
        this->tpLayout = TP_LAYOUT_NONE;
        this->tpAxis = -1;
        this->tpGlobalDims.clear();
        this->tpRanges.clear();
    }

    void Data::ResetMultiDeviceState() {
        if (!this->multiDeviceData) {
            ClearTensorParallelLayout();
            return;
        }
        if (this->tpLayout == TP_LAYOUT_REPLICATED && !this->multiDeviceDatas.empty()) {
            auto it = this->multiDeviceDatas.begin();
            Data *replica = it->second;
            if (replica != nullptr && replica->cudaData != nullptr && this->Count(0) > 0) {
                this->dataDevice = DataDevice::CUDA;
                this->dataDeviceIds = replica->dataDeviceIds;
                std::swap(this->cudaData, replica->cudaData);
                std::swap(this->expansionSize, replica->expansionSize);
                std::swap(this->expansionBytes, replica->expansionBytes);
            }
        }
        for (auto &it : this->multiDeviceDatas) {
            delete it.second;
        }
        this->multiDeviceDatas.clear();
        this->multiDeviceData = false;
        ClearTensorParallelLayout();
    }

    void Data::PrintShape() const {
        printf("shape: ");
        for (int i : this->dims) {
            printf("%d ", i);
        }
        printf("\n");
    }

    std::vector<int> Data::Shape() const{
        return this->dims;
    }

    void Data::Print(const std::string &name) const {
        PrintTensorBlockTitle(name);
        if (!this->multiDeviceData) {
            ((Data*)this)->ToDevice(DataDevice::CPU);
            PrintSingleTensor(*this, this->dims);
            PrintBorderLine('=');
            return;
        }

        const std::vector <int> &globalDims = this->tpGlobalDims.empty() ? this->dims : this->tpGlobalDims;
        printf("shape: ");
        PrintDimsInline(globalDims);
        printf("\n");

        if (this->tpLayout == TP_LAYOUT_REPLICATED) {
            printf("distribution: replicated\n");
        } else if (this->tpLayout == TP_LAYOUT_SHARDED) {
            int axis = NormalizePrintAxis(this->tpAxis, (int)globalDims.size());
            printf("distribution: sharded(axis=%d)\n", axis);
        } else {
            printf("distribution: multi-device\n");
        }

        printf("device layout:\n");
        if (this->multiDeviceDatas.empty()) {
            printf("  (empty)\n");
            PrintBorderLine('=');
            return;
        }
        for (auto &it : this->multiDeviceDatas) {
            int deviceId = it.first;
            printf("  device %d -> ", deviceId);
            if (this->tpLayout == TP_LAYOUT_REPLICATED) {
                printf("full replica");
            } else if (this->tpLayout == TP_LAYOUT_SHARDED) {
                auto rangesIt = this->tpRanges.find(deviceId);
                if (rangesIt == this->tpRanges.end()) {
                    printf("(no range)");
                } else {
                    PrintRangesInline(rangesIt->second);
                }
            } else {
                printf("local tensor");
            }
            printf("\n");
        }

        for (auto &it : this->multiDeviceDatas) {
            int deviceId = it.first;
            Data *local = it.second;
            PrintBorderLine('-');
            printf("device %d local", deviceId);
            if (this->tpLayout == TP_LAYOUT_REPLICATED) {
                printf(" | replica");
            } else if (this->tpLayout == TP_LAYOUT_SHARDED) {
                auto rangesIt = this->tpRanges.find(deviceId);
                printf(" | range: ");
                if (rangesIt == this->tpRanges.end()) {
                    printf("(no range)");
                } else {
                    PrintRangesInline(rangesIt->second);
                }
            }
            printf("\n");
            if (local == nullptr) {
                printf("  (null)\n");
                continue;
            }
            local->ToDevice(DataDevice::CPU);
            PrintSingleTensor(*local, local->dims, "  ");
        }
        PrintBorderLine('=');
    }

    void Data::CalcWeightSum() {
        if (this->weightSum.size() > 0) {
            return;
        }
        int n = this->dims[0], m = this->dims[1];
        if (this->dataType == DataType::INT8) {
            weightSum.resize(n);
            for (int i = 0; i < n; i++) {
                int j = 0;
#ifdef __AVX2__
                __m256i acc = _mm256_setzero_si256();
                const __m256i ones = _mm256_set1_epi16(1);
                for (; j + 31 < m; j += 32) {
                    __m256i ax = _mm256_loadu_si256((const __m256i *) (cpuData + i * m + j));
                    __m256i mx0 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(ax, 0));
                    __m256i mx1 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(ax, 1));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx0, ones));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx1, ones));
                }
                weightSum[i] += I32sum(acc);
#endif
#ifdef __aarch64__
                uint32x4_t sum0 = {0, 0, 0, 0};
                for (; j + 7 < m; j += 8) {
                    uint8x8_t ori = vld1_u8(cpuData + (i * m + j));
                    uint16x4_t sa = vpaddl_u8 (ori);
                    sum0 = vaddw_u16(sum0, sa);
                }
                weightSum[i] += sum0[0] + sum0[1] + sum0[2] + sum0[3];
#endif
                for (; j < m; j++) {
                    weightSum[i] += cpuData[i * m + j];
                }
            }
        } else if (this->dataType == DataType::INT4 || this->dataType == DataType::INT4_NOZERO) {
            weightSum.resize(n);
            for (int i = 0; i < n; i++) {
                int j = 0;
#ifdef __aarch64__
                uint8x8_t maskHigh = vdup_n_u8(0xF0);
                uint8x8_t maskLow = vdup_n_u8(0xF);
                uint32x4_t sum0 = {0, 0, 0, 0};

                for (; j + 15 < m; j += 16) {
                    uint8x8_t ori = vld1_u8(cpuData + (i * m + j) / 2);
                    uint8x8_t va = vand_u8(ori, maskLow);
                    uint8x8_t vb = vshr_n_u8(vand_u8(ori, maskHigh), 4);

                    uint16x4_t sa = vpaddl_u8 (va);
                    uint16x4_t sb = vpaddl_u8 (vb);

                    sum0 = vaddw_u16(sum0, vadd_u16(sa, sb));
                }
                weightSum[i] += sum0[0] + sum0[1] + sum0[2] + sum0[3];
#endif
#ifdef __AVX2__
	            __m256i acc = _mm256_setzero_si256();
	            const __m256i lowMask = _mm256_set1_epi8(0xf);
	            const __m256i ones = _mm256_set1_epi16(1);
	            for (; j + 31 < m; j += 32) {
		            __m128i orix = _mm_loadu_si128((const __m128i *) (cpuData + (i * m + j) / 2));
		            __m256i bytex = _mm256_set_m128i(_mm_srli_epi16(orix, 4), orix);
		            __m256i bx = _mm256_and_si256(lowMask, bytex);

		            __m256i mx0 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(bx, 0));
		            __m256i mx1 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(bx, 1));

		            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx0, ones));
		            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx1, ones));
	            }
	            weightSum[i] += I32sum(acc);
#endif
                for (; j + 1 < m; j += 2) {
	                int id = (i * m + j) / 2;
	                weightSum[i] += (cpuData[id] & 0xF) + (cpuData[id] >> 4);
                }
                for (; j < m; j++) {
                    int id = (i * m + j) / 2;
                    if ((i * m + j) % 2) {
                        weightSum[i] += (cpuData[id] & 0xF);
                    } else {
                        weightSum[i] += (cpuData[id] >> 4);
                    }
                }
            }
        } else if (this->dataType == DataType::INT4_GROUP) {
            weightSum.resize(n * this->group);
            for (int i = 0; i < n; i++) {
                for (int g = 0; g < this->group; g++) {
                    int gid = i * this->group + g;
                    int st = g * this->groupCnt;
                    int end = std::min(m, (g + 1) * this->groupCnt);
                    int j = st;
#ifdef __aarch64__
                    uint8x8_t maskHigh = vdup_n_u8(0xF0);
                    uint8x8_t maskLow = vdup_n_u8(0xF);
                    uint32x4_t sum0 = {0, 0, 0, 0};

                    for (; j + 15 < end; j += 16) {
                        uint8x8_t ori = vld1_u8(cpuData + (i * m + j) / 2);
                        uint8x8_t va = vand_u8(ori, maskLow);
                        uint8x8_t vb = vshr_n_u8(vand_u8(ori, maskHigh), 4);

                        uint16x4_t sa = vpaddl_u8 (va);
                        uint16x4_t sb = vpaddl_u8 (vb);

                        sum0 = vaddw_u16(sum0, vadd_u16(sa, sb));
                    }
                    weightSum[gid] += sum0[0] + sum0[1] + sum0[2] + sum0[3];
#endif
#ifdef __AVX2__
                    __m256i acc = _mm256_setzero_si256();
                    const __m256i lowMask = _mm256_set1_epi8(0xf);
                    const __m256i ones = _mm256_set1_epi16(1);
                    for (; j + 31 < end; j += 32) {
                        __m128i orix = _mm_loadu_si128((const __m128i *) (cpuData + (i * m + j) / 2));
                        __m256i bytex = _mm256_set_m128i(_mm_srli_epi16(orix, 4), orix);
                        __m256i bx = _mm256_and_si256(lowMask, bytex);

                        __m256i mx0 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(bx, 0));
                        __m256i mx1 = _mm256_cvtepu8_epi16(_mm256_extractf128_si256(bx, 1));

                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx0, ones));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx1, ones));
                    }
                    weightSum[gid] += I32sum(acc);
#endif
                    for (; j + 1 < end; j += 2) {
                        int id = (i * m + j) / 2;
                        weightSum[gid] += (cpuData[id] & 0xF) + (cpuData[id] >> 4);
                    }
                    for (; j < end; j++) {
                        int id = (i * m + j) / 2;
                        if ((i * m + j) % 2) {
                            weightSum[gid] += (cpuData[id] & 0xF);
                        } else {
                            weightSum[gid] += (cpuData[id] >> 4);
                        }
                    }
                }
            }
        } 
    }

    void Data::ToDevice(void *device, bool copyData) {
        BaseDevice *dev = (BaseDevice*)device;
        if (dev->deviceType == "multicuda" && this->multiDeviceData) {
            bool alreadyDistributed = !this->multiDeviceDatas.empty();
            for (int deviceId : dev->deviceIds) {
                auto it = this->multiDeviceDatas.find(deviceId);
                if (it == this->multiDeviceDatas.end() || it->second == nullptr) {
                    alreadyDistributed = false;
                    break;
                }
            }
            if (alreadyDistributed) {
                return;
            }
        }
        if (dev->deviceType == "cuda" || dev->deviceType == "multicuda") {
            this->ToDevice(DataDevice::CUDA, dev->deviceIds, copyData);
        } else {
            this->ToDevice(DataDevice::CPU, dev->deviceIds, copyData);
        }
    }

    void Data::ToDevice(fastllm::DataDevice device, bool copyData) {
        if (device == DataDevice::CUDA) {
            ToDevice(device, curExecutor->GetDeviceIds("cuda"), copyData);
        } else {
#ifdef USE_CUDA
            ToDevice(device, {FastllmCudaGetDevice()}, copyData);
#else
            ToDevice(device, {0}, copyData);
#endif
        }
    }

    void Data::ToDevice(fastllm::DataDevice device, const std::vector <int> &deviceIds, bool copyData) {
        // TODO: 同一个Weight切分到不同 Device 上
        // NOTICE: 目前还不支持，暂时只切到deviceIds[0]上

        if (this->dataType == DataType::INT32PARAM) {
            return;
        }
#ifndef USE_CUDA
        // TODO: 这里先直接跳过了
        return;
#endif
#ifdef USE_CUDA
        if (this->isFake && this->isModelWeight && this->dataDevice == DataDevice::CUDA &&
            device == DataDevice::CUDA && this->cudaData != nullptr && !this->multiDeviceData) {
            return;
        }
#endif
        bool alreadyOnTarget = this->dataDevice == device &&
            (this->dataDevice == DataDevice::CPU || deviceIds.size() == 0 || this->dataDeviceIds == deviceIds);
#ifdef USE_CUDA
        if (alreadyOnTarget && this->dataDevice == DataDevice::CUDA &&
            this->cudaData != nullptr && deviceIds.size() > 0 &&
            !(this->isFake && this->isModelWeight) &&
            !FastllmCudaGraphIsCapturingFast()) {
            // Pointer-attribute queries are useful for detecting stale view
            // metadata in eager execution, but CUDA forbids them during stream
            // capture. A graph path must eagerly warm the identical topology
            // first; once capture starts, placement and allocations are frozen
            // and exact dataDeviceIds metadata is sufficient.
            int targetDevice = deviceIds.size() == 0 ? FastllmCudaGetDevice() : deviceIds[0];
            int realDevice = GetPointerDeviceId(this->cudaData);
            if (realDevice >= 0 && realDevice != targetDevice) {
                alreadyOnTarget = false;
            }
        }
#endif
        if (alreadyOnTarget) {
            return;
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
        FastllmCudaReleaseMxfp8CutlassCache(this);
#endif
        if (isModelWeight && (dataType == FLOAT16 || dataType == DATA_GGUF_FORMAT) && cudaData && !isFake && !cudaDataBorrowed)
            FastllmCudaReleasePackedHalfWeights(this);
        if (!this->isFake && this->extraCudaData.size() >= 7)
            FastllmCudaReleaseBFloat16FP8Auxiliary(*this);
        RetireCudaNvfp4ExpertTable(*this);
#endif

#if defined(USE_CUDA) && !defined(USE_ROCM)
        ReleaseCudaMoeWeightCaches(*this);
#endif

        if (this->expansionBytes != 0) {
#ifdef USE_CUDA
            // Reused scratch tensors can shrink after prefill. Keep their
            // allocation, but transfer only the current tensor, not the
            // largest batch ever allocated. Explicitly expanded storage and
            // persistent weights/KV caches retain their full-copy semantics.
            auto bytesToCopy = [&]() -> uint64_t {
                return this->expansionDims.empty() &&
                    !this->isModelWeight && !this->isKVCache
                    ? std::min(this->GetBytes(), this->expansionBytes)
                    : this->expansionBytes;
            };
            if (this->dataDevice == DataDevice::CPU) {
                if (device == DataDevice::CUDA) {
                    int destDevice = deviceIds.size() == 0 ? FastllmCudaGetDevice() : deviceIds[0];
                    FastllmCudaSetDevice(destDevice);
                    if (this->cudaData != nullptr) {
                        bool needRealloc = true;
                        int ptrDevice = GetPointerDeviceId(this->cudaData);
                        if (ptrDevice >= 0) {
                            needRealloc = (ptrDevice != destDevice);
                        }
                        if (needRealloc) {
                            CudaFreeForData(*this, this->cudaData);
                            this->cudaData = nullptr;
                            this->cudaDataBorrowed = false;
                        }
                    }
                    if (copyData) {
                        const uint64_t copyBytes = bytesToCopy();
                        uint8_t *cpuData = this->cpuData;
                        bool ownedCpuDataCopy = false;
#ifdef USE_MMAP
                        if (this->cpuData != nullptr && this->mapFile != nullptr) {
                            cpuData = new uint8_t[copyBytes];
                            memcpy(cpuData, this->cpuData, copyBytes);
                            ownedCpuDataCopy = true;
                        }
#endif
                        if (this->cudaData == nullptr) {
                            this->cudaData = CudaMallocForData(*this, expansionBytes);
                            this->cudaDataBorrowed = false;
                            CheckCudaMallocForData(*this, this->cudaData, expansionBytes, "Data::ToDevice CPU->CUDA");
                        }

                        if (cpuData != nullptr) {
                            FastllmCudaCopyFromHostToDevice(this->cudaData, cpuData, copyBytes);
                        } else if (this->dataType == EXL3 && !this->numasData.empty()) {
                            FastllmCudaRestoreExl3Weight(*this, this->cudaData);
                        } else if (!this->numasData.empty() && this->dims.size() == 2) {
                            int numaCnt = this->numasData.size();
                            int k = this->dims[0], m = this->dims[1];
                            int kPerNuma = k / numaCnt;
                            size_t bytesPerRow = GetDataBytes(this->dataType, 1, m);
                            if (this->dataType == DataType::DATA_GGUF_FORMAT) {
                                bytesPerRow = GetDataBytes((DataType)((int)this->dataType + this->ggmlType), 1, m);
                            }
                            for (int i = 0; i < numaCnt; i++) {
                                FastllmCudaCopyFromHostToDevice(
                                    (uint8_t*)this->cudaData + (size_t)i * kPerNuma * bytesPerRow,
                                    this->numasData[i], (size_t)kPerNuma * bytesPerRow);
                            }
                        } else {
                            ErrorInFastLLM("ToDevice Error: no CPU data to copy to CUDA.");
                        }
#ifdef USE_MMAP
                        if (ownedCpuDataCopy) {
                            delete[] cpuData;
                        }
                        if ((this->isModelWeight || this->isKVCache) && this->mapFile == nullptr) {
                            delete[] this->cpuData;
                            this->cpuData = nullptr;
                        }
#else
                        if (this->isModelWeight || this->isKVCache) {
                            delete[] this->cpuData;
                            this->cpuData = nullptr;
                        }
#endif
                    } else {
                        if (this->cudaData == nullptr) {
                            this->cudaData = CudaMallocForData(*this, expansionBytes);
                            this->cudaDataBorrowed = false;
                            CheckCudaMallocForData(*this, this->cudaData, expansionBytes, "Data::ToDevice CPU->CUDA");
                        }
                    }
                }
            } else if (this->dataDevice == DataDevice::CUDA) {
                if (device == DataDevice::CPU) {
                    const int callerDevice = FastllmCudaGetDevice();
                    int sourceDevice = this->dataDeviceIds.empty() ? callerDevice : this->dataDeviceIds[0];
                    if (this->cudaData != nullptr && !FastllmCudaGraphIsCapturingFast()) {
                        const int actualDevice = GetPointerDeviceId(this->cudaData);
                        if (actualDevice >= 0) sourceDevice = actualDevice;
                    }
                    FastllmCudaSetDevice(sourceDevice);
                    if (this->cudaNativeNvfp4Layout) FastllmCudaRestoreNativeNvfp4(*this);
                    if (this->cpuData == nullptr) {
                        this->cpuData = new uint8_t[expansionBytes];
                    }
                    if (copyData) {
                        FastllmCudaCopyFromDeviceToHost(this->cpuData, this->cudaData, bytesToCopy());
                    }

                    if (this->isModelWeight || this->isKVCache) {
                        CudaFreeForData(*this, this->cudaData);
                        this->cudaData = nullptr;
                        this->cudaDataBorrowed = false;
                    }
                    FastllmCudaSetDevice(callerDevice);
                } else if (device == DataDevice::CUDA) {
                    int sourceDevice = this->dataDeviceIds.size() == 0 ? 0 : this->dataDeviceIds[0];
                    if (this->cudaData != nullptr) {
                        int realSourceDevice = GetPointerDeviceId(this->cudaData);
                        if (realSourceDevice >= 0) {
                            sourceDevice = realSourceDevice;
                        }
                    }
                    int destDevice = deviceIds.size() == 0 ? 0 : deviceIds[0];
                    if (sourceDevice != destDevice) {
                                        FastllmCudaSetDevice(destDevice);
                                        void *newCudaData = CudaMallocForData(*this, expansionBytes);
                                        CheckCudaMallocForData(*this, newCudaData, expansionBytes, "Data::ToDevice CUDA->CUDA");
                                        if (copyData) {
                                            FastllmCudaMemcpyBetweenDevices(destDevice, newCudaData, sourceDevice, this->cudaData, bytesToCopy());
                                        }
                                        FastllmCudaSetDevice(sourceDevice);
                                        CudaFreeForData(*this, this->cudaData);
                                        this->cudaData = newCudaData;
                                        this->cudaDataBorrowed = false;
                                        FastllmCudaSetDevice(destDevice);
                    }
                }
            }
#endif
        }
        if (deviceIds.size() == 0) {
#ifdef USE_CUDA
            this->dataDeviceIds = {FastllmCudaGetDevice()};
#else
            this->dataDeviceIds = {0};
#endif
        } else {
            this->dataDeviceIds = deviceIds;
        };
        this->dataDevice = device;
    }

    // 临时移动到cuda 
    void Data::ToCudaTemporary(const std::vector <int> &deviceIds, bool copyData, void *stream) { 
#ifdef USE_CUDA
        AssertInFastLLM(deviceIds.size() <= 0, "ToCudaTemporary Error: can't set deviceids\n");
        this->dataDevice = DataDevice::CUDA;
        size_t bytes = this->GetBytes();

        if (this->cudaData == nullptr) {
            this->cudaData = (uint8_t*)FastllmCudaMalloc(bytes);
            this->cudaDataBorrowed = false;
        }

        if (copyData) {
            if (this->cpuData != nullptr) {
                if (stream) {
                    if (this->isPinned) {
                        FastllmCudaCopyFromPinnedHostToDeviceAsync(this->cudaData, this->cpuData, bytes, stream);
                    } else {
                        FastllmCudaCopyFromHostToDeviceAsync(this->cudaData, this->cpuData, bytes, stream);
                    }
                } else {
                    if (this->isPinned) {
                        FastllmCudaCopyFromPinnedHostToDevice(this->cudaData, this->cpuData, bytes);
                    } else {
                        FastllmCudaCopyFromHostToDevice(this->cudaData, this->cpuData, bytes);
                    }
                }
            } else if (this->dataType == EXL3 && !this->numasData.empty()) {
                FastllmCudaRestoreExl3Weight(*this, this->cudaData, stream);
            } else {
                int numaCnt = this->numasData.size();
                int k = this->dims[0], m = this->dims[1];
                int kPerNuma = k / numaCnt;
                size_t bytesPerRow = GetDataBytes(this->dataType, 1, m);
                if (this->dataType == DataType::DATA_GGUF_FORMAT) {
                    bytesPerRow = GetDataBytes((DataType)((int)this->dataType + this->ggmlType), 1, m);
                }
                if (stream) {
                    if (this->isPinned) {
                        for (int i = 0; i < numaCnt; i++) {
                            FastllmCudaCopyFromPinnedHostToDeviceAsync((uint8_t*)this->cudaData + (size_t)i * kPerNuma * bytesPerRow, 
                                this->numasData[i], (size_t)kPerNuma * bytesPerRow, stream);
                        }
                    } else {
                        for (int i = 0; i < numaCnt; i++) {
                            FastllmCudaCopyFromHostToDeviceAsync((uint8_t*)this->cudaData + (size_t)i * kPerNuma * bytesPerRow, 
                                this->numasData[i], (size_t)kPerNuma * bytesPerRow, stream);
                        }
                    }
                } else {
                    if (this->isPinned) {
                        for (int i = 0; i < numaCnt; i++) {
                            FastllmCudaCopyFromPinnedHostToDevice((uint8_t*)this->cudaData + (size_t)i * kPerNuma * bytesPerRow, 
                                this->numasData[i], (size_t)kPerNuma * bytesPerRow);
                        }
                    } else {
                        for (int i = 0; i < numaCnt; i++) {
                            FastllmCudaCopyFromHostToDevice((uint8_t*)this->cudaData + (size_t)i * kPerNuma * bytesPerRow, 
                                this->numasData[i], (size_t)kPerNuma * bytesPerRow);
                        }
                    }
                }
            }
        }
#else
        ErrorInFastLLM("ToCudaTemporary Error: don't support.");
#endif
    }

    // 销毁临时移动到cuda的数据
    void Data::FreeCudaTemporary(const std::vector <int> &deviceIds, bool copyData) {
#ifdef USE_CUDA
        AssertInFastLLM(deviceIds.size() <= 0, "ToCudaTemporary Error: can't set deviceids\n");
        this->dataDevice = DataDevice::CPU;
        size_t bytes = this->GetBytes();

        if (copyData) {
            FastllmCudaCopyFromDeviceToHost(this->cpuData, this->cudaData, bytes);
        }

        if (this->isModelWeight) {
            if (!this->cudaDataBorrowed) {
                FastllmCudaFree(this->cudaData);
            }
            this->cudaData = nullptr;
            this->cudaDataBorrowed = false;
        }
#else
        ErrorInFastLLM("FreeCudaTemporary Error: don't support.");
#endif
    }

    void Data::Repack() {
        if (this->IsRepacked || this->dataType != DATA_GGUF_FORMAT || this->disableGGUFRepack) {
            return;
        }
        if (GetEnableAMX() && cpuInstructInfo.hasAMX) {
            return;
        }
        this->IsRepacked = true;
        ggml_tensor *tensor = (ggml_tensor*)this->ggmlTensor;
        auto repack = get_repack_info(tensor->type);
        if (repack != nullptr) {
// printf("repack %s (%s).\n", tensor->name.c_str(), ggml_type_name(tensor->type));
            int nrows = tensor->ne[1], n_per_row = tensor->ne[0];
            auto row_size = ggml_row_size(tensor->type, n_per_row);
            std::vector<uint8_t> qtmp(repack->num_rows * row_size);
            uint8_t *qcur = (uint8_t*)this->cpuData;
            for (int row = 0; row < nrows; row += repack->num_rows) {
                memcpy(qtmp.data(), qcur, repack->num_rows * row_size);
                repack->repack(repack->num_rows, n_per_row, (const char *)qtmp.data(), (char *)qcur, false);
                qcur += repack->num_rows * row_size;
            }

            ((ggml_tensor*)this->ggmlTensor)->type = repack->new_type;
            this->ggmlType = (int)repack->new_type;
        } else {
            // printf("name = %s, type = %s\n", tensor->name.c_str(), ggml_type_name(tensor->type));
            // weight->PrintShape();
        }
    }

    void Data::SetKVCache() {
        this->isKVCache = true;
        this->cacheUid = ((long long)this) * rand() * rand() * rand() * rand();
    }

    // 计算形成Fastllm格式需要多少Bytes
    uint64_t Data::GetFastllmFormateBytes() {
        if (this->dataType == FLOAT16 || this->dataType == FLOAT32 || this->dataType == BFLOAT16) {
            return this->GetBytes();
        } 
        uint64_t ret = 0;
        ret += sizeof(int) * 2;
        bool compactNVFP4 = this->dataType == NVFP4 && this->scales.empty() &&
                             this->dims.size() == 2 && this->blockK > 0 && this->blockM > 0;
        if (this->dataType == NVFP4 && this->scales.empty() && !compactNVFP4) {
            ErrorInFastLLM("ExportFastllmFormat Error: invalid compact NVFP4 metadata.");
        }
        if (compactNVFP4) {
            ret += sizeof(int) * 3;
            ret += this->GetBytes();
        } else if (this->dataType == FP8_E4M3 || this->dataType == NVFP4) {
            ret += sizeof(int) * 3;
            ret += this->scales.size() * sizeof(float);
            ret += this->GetBytes();
        } else if (this->dataType == INT4_NOZERO ||
                    this->dataType == INT4 ||
                    this->dataType == INT8) {
            ret += sizeof(int);
            int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
            ret += k * 2 * sizeof(float);
            ret += this->GetBytes();
        } else if (this->dataType == INT4_GROUP) {
            ret += sizeof(int) * 3;
            int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
            ret += k * this->group * 2 * sizeof(float);
            ret += this->GetBytes();
        } else if (this->dataType == INT4_GROUP32) {
            ret += this->GetBytes();
        } else if (this->dataType == DATA_GGUF_FORMAT) {
            ret += sizeof(int);
            ret += this->GetBytes();
        } else if (this->dataType == INT32 || this->dataType == INT32PARAM) {
            ret += this->GetBytes();
        } else {
            ErrorInFastLLM("ExportFastllmFormat Error: data type error.");
        }
        return ret;
    }

    // 导出成Fastllm格式
    void Data::ExportFastllmFormat(uint8_t *bytes) {
        ByteWriter writer(bytes);
        if (this->dataType == FLOAT16 || this->dataType == FLOAT32 || this->dataType == BFLOAT16) {
            writer.WriteBytes(this->cpuData, GetBytes());
            return;
        } 
        bool compactNVFP4 = this->dataType == NVFP4 && this->scales.empty() &&
                             this->dims.size() == 2 && this->blockK > 0 && this->blockM > 0;
        if (this->dataType == NVFP4 && this->scales.empty() && !compactNVFP4) {
            ErrorInFastLLM("ExportFastllmFormat Error: invalid compact NVFP4 metadata.");
        }
        writer.WriteInt(compactNVFP4 ? 2 : 1); // 版本号
        writer.WriteInt((int)this->dataType);
        if (compactNVFP4) {
            writer.WriteInt(this->blockK);
            writer.WriteInt(this->blockM);
            writer.WriteInt((int)GetNVFP4ScaleBytes(this->dims[0], this->dims[1], this->blockK, this->blockM));
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == FP8_E4M3 || this->dataType == NVFP4) {
            writer.WriteInt(this->blockK);
            writer.WriteInt(this->blockM);
            writer.WriteInt((int)this->scales.size());
            writer.WriteBytes((uint8_t*)this->scales.data(), (int)this->scales.size() * sizeof(float));
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == INT8 || this->dataType == INT4 || this->dataType == INT4_NOZERO) {
            writer.WriteInt(this->perChannelAxis);
            int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
            for (int i = 0; i < k; i++) {
                writer.WriteFloat(this->perChannelsConfigs[i].min);
                if (this->dataType == INT4_NOZERO) {
                    writer.WriteFloat(this->perChannelsConfigs[i].scale);
                } else {
                    writer.WriteFloat(this->perChannelsConfigs[i].max);
                }
            }
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == INT4_GROUP) {
            writer.WriteInt(this->perChannelAxis);
            writer.WriteInt(this->group);
            writer.WriteInt(this->groupCnt);
            int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
            for (int i = 0; i < k * this->group; i++) {
                writer.WriteFloat(this->mins[i]);
                writer.WriteFloat(this->scales[i]);
            }
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == INT4_GROUP32) {
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == DATA_GGUF_FORMAT) {
            writer.WriteInt(this->ggmlType);
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else if (this->dataType == INT32 || this->dataType == INT32PARAM) {
            writer.WriteBytes(this->cpuData, this->GetBytes());
        } else {
            ErrorInFastLLM("ExportFastllmFormat Error: data type error.");
        }
    }

    // 从Fastllm格式中创建
    void Data::CreateFromFastllmFormat(uint8_t *datas, uint64_t len) {
        this->weightType = WeightType::AUTO;
        ByteReader reader(datas);
        int version = reader.ReadInt();
        if (version == 1) {
            this->dataType = (DataType)reader.ReadInt();
            if (this->dataType == DATA_GGUF_FORMAT) {
                this->ggmlType = reader.ReadInt();
            }
            this->Resize(this->dims);
            this->Allocate();
            if (this->dataType == FLOAT16 || this->dataType == FLOAT32 || this->dataType == BFLOAT16) {
                reader.ReadBytes(this->cpuData, len);
                return;
            } else if (this->dataType == FP8_E4M3 || this->dataType == NVFP4) {
                this->blockK = reader.ReadInt();
                this->blockM = reader.ReadInt();
                this->scales.resize(reader.ReadInt());
                reader.ReadBytes((uint8_t*)this->scales.data(), (int)this->scales.size() * sizeof(float));
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else if (this->dataType == INT8 || this->dataType == INT4 || this->dataType == INT4_NOZERO) {
                this->perChannelAxis = reader.ReadInt();
                int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
                this->perChannelsConfigs.resize(k);
                this->mins.resize(k);
                this->scales.resize(k);
                this->zeros.resize(k);
                for (int i = 0; i < k; i++) {
                    if (this->dataType == INT4_NOZERO) {
                        float minValue = reader.ReadFloat();
                        float scale = reader.ReadFloat();
                        this->perChannelsConfigs[i] = LowBitConfig(minValue, minValue + 15 * scale, 4, 1);
                        this->perChannelsConfigs[i].min = minValue;
                        this->perChannelsConfigs[i].scale = scale;
                    } else {
                        int bit = (dataType == DataType::INT4 ? 4 : 8);
                        float minValue = reader.ReadFloat();
                        float maxValue = reader.ReadFloat();
                        this->perChannelsConfigs[i] = LowBitConfig(minValue, maxValue, bit, 0);
                    }
                    this->mins[i] = this->perChannelsConfigs[i].min;
                    this->scales[i] = this->perChannelsConfigs[i].scale;
                    this->zeros[i] = this->perChannelsConfigs[i].zeroPoint;
                }
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else if (this->dataType == INT4_GROUP) {
                this->perChannelAxis = reader.ReadInt();
                this->group = reader.ReadInt();
                this->groupCnt = reader.ReadInt();
                int k = this->perChannelAxis == -1 ? 1 : this->dims[this->perChannelAxis];
                // this->perChannelsConfigs.resize(k * this->group);
                this->mins.resize(k * this->group);
                this->scales.resize(k * this->group);
                // this->zeros.resize(k * this->group);
                for (int i = 0; i < k * this->group; i++) {
                    float minValue = reader.ReadFloat();
                    float scale = reader.ReadFloat();
                    // this->perChannelsConfigs[i] = LowBitConfig(minValue, minValue + 15 * scale, 4, 1);
                    // this->perChannelsConfigs[i].min = minValue;
                    // this->perChannelsConfigs[i].scale = scale;
                    this->mins[i] = minValue;
                    this->scales[i] = scale;
                    // this->zeros[i] = this->perChannelsConfigs[i].zeroPoint;
                }
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else if (this->dataType == INT4_GROUP32) {
                AssertInFastLLM(this->dims.size() == 2 && this->dims[1] % 32 == 0,
                                "CreateFromFastllmFormat: invalid INT4_GROUP32 shape.\n");
                this->perChannelAxis = 0;
                this->groupCnt = 32;
                this->group = this->dims[1] / 32;
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else if (this->dataType == DATA_GGUF_FORMAT) {
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else if (this->dataType == INT32 || this->dataType == INT32PARAM) {
                reader.ReadBytes(this->cpuData, this->GetBytes());
            } else {
                ErrorInFastLLM("CreateFromFastllmFormat Error: data type error.");
            }
        } else if (version == 2) {
            this->dataType = (DataType)reader.ReadInt();
            if (this->dataType != NVFP4) {
                ErrorInFastLLM("CreateFromFastllmFormat error: version 2 only supports NVFP4.");
            }
            this->blockK = reader.ReadInt();
            this->blockM = reader.ReadInt();
            int scaleLen = reader.ReadInt();
            AssertInFastLLM(this->blockK > 0 && this->blockM > 0 && this->dims.size() == 2,
                            "CreateFromFastllmFormat error: invalid compact NVFP4 metadata.");
            this->scales.clear();
            this->Resize(this->dims);
            this->Allocate(false);
            AssertInFastLLM(scaleLen == (int)GetNVFP4ScaleBytes(this->dims[0], this->dims[1], this->blockK, this->blockM),
                            "CreateFromFastllmFormat error: NVFP4 scale length mismatch.");
            reader.ReadBytes(this->cpuData, this->GetBytes());
        } else {
            ErrorInFastLLM("CreateFromFastllmFormat error: unsupport version " + std::to_string(version));
        }
    }

    DataType Data::GetDataType() {
        if (this->dataType == DataType::DATA_GGUF_FORMAT) {
            return (DataType)((int)DataType::DATA_GGUF_FORMAT + this->ggmlType);
        } else {
            return this->dataType;
        }
    }

    DataType Data::GetLinearActDataType(int batchSize) {
        if (this->dataType == DataType::DATA_GGUF_FORMAT) {
            if (batchSize > 31 && GetEnableAMX() && cpuInstructInfo.hasAMX) {
                return DataType::BFLOAT16;
            } else {
                return (DataType)((int)DataType::DATA_GGUF_FORMAT + ggml_type_vec_dot_type((ggml_type)this->ggmlType));
            }
        } else if (this->dataType == DataType::FLOAT16) {
            return DataType::FLOAT32;
        } else if (this->dataType == DataType::NVFP4 ||
                   this->dataType == DataType::NVFP4_BLOCK_16 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_PLANAR ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                   this->dataType == DataType::NVFP4_BLOCK_32_E8M0) {
            return batchSize > 31 ? DataType::BFLOAT16 : DataType::FLOAT32;
        } else if (this->dataType == DataType::INT4_PERCHANNEL ||
                    this->dataType == DataType::INT8_PERCHANNEL) {
            return DataType::INF_INT8_PERCHANNEL;
        } else if (this->dataType == DataType::INT4_GROUP128) {
            return DataType::INF_INT8_GROUP128;
        } else if (this->dataType == DataType::INT4_GROUP32) {
            return DataType::INF_INT8_GROUP32;
        } else if (this->dataType == DataType::BFLOAT16 || 
                    this->dataType == DataType::FP8_E4M3 ||
                    this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                    this->dataType == DataType::FP8_E4M3_PERCHANNEL) {
            return DataType::BFLOAT16;
        } else {
            ErrorInFastLLM("GetLinearActDataType failed with type " + GetDataTypeName(this->dataType));
            return DataType::FLOAT32;
        }
    }

    std::string GetModelTypeFromFile(const std::string &fileName) {
        std::string ret = "unknown";
    #ifdef USE_MMAP
        std::unique_ptr<FileMmap> mapped_file = std::make_unique<FileMmap>(fileName);
        ModelLoader buffer((char *)mapped_file->data, mapped_file->size);
    #else
        FileBuffer buffer(fileName);
    #endif
        int versionId = buffer.ReadInt();
        std::map <std::string, std::string> dicts;
        if (versionId >= 1) {
            int keyValueLen = buffer.ReadInt();
            for (int i = 0; i < keyValueLen; i++) {
                std::string key = buffer.ReadString();
                std::string value = buffer.ReadString();
                dicts[key] = value;
            }
        }
        if (versionId <= 1) {
            // 老旧的模型，直接通过vocab_size判定模型类型
            int vocabLen = buffer.ReadInt();
            if (vocabLen == 106072) {
                ret = "moss";
            } else if (vocabLen == 64000) {
                ret = "baichuan";
            } else {
                ret = "chatglm";
            }
        } else {
            if (dicts.find("model_type") != dicts.end()) {
                ret = dicts["model_type"];
            }
        }
        return ret;
    }
    struct Random {
        Random () {
            srand(time(NULL));
        }

        float randP() {
            return (float)(rand() % 10001) * 0.0001;
        }
    };

    Random fastllmRandom;

    void ApplyToolTokenMask(Data &logits, int row, const GenerationConfig &config) {
        if (!config.tool_call_token_mask) return;
        const int vocab = logits.dims.back();
        AssertInFastLLM(logits.dataType == FLOAT32 && row >= 0 &&
            (uint64_t)(row + 1) * vocab <= logits.Count(0) &&
            config.tool_call_token_mask->size() >= (size_t)(vocab + 31) / 32,
            "Invalid tool grammar logits mask.");
#ifdef USE_CUDA
        if (logits.dataDevice == DataDevice::CUDA) {
            FastllmCudaSetDevice(logits.dataDeviceIds.at(0));
            FastllmCudaApplyTokenMask((float *)logits.cudaData + (size_t)row * vocab,
                config.tool_call_token_mask->data(), vocab);
            return;
        }
#endif
        float *values = (float *)logits.cpuData + (size_t)row * vocab;
        for (int token = 0; token < vocab; ++token)
            if (!config.AllowsToolToken(token)) values[token] = -INFINITY;
    }

    void ApplyToolTokenMasks(Data &logits, const std::vector<GenerationConfig> &configs) {
        AssertInFastLLM(!logits.dims.empty() && logits.dataType == FLOAT32 &&
            logits.dims.back() > 0 && logits.Count(0) / logits.dims.back() == configs.size(),
            "Invalid tool grammar logits batch.");
        const int vocab = logits.dims.back();
        std::vector<const uint32_t *> masks(configs.size(), nullptr);
        bool masked = false;
        for (size_t row = 0; row < configs.size(); ++row) if (configs[row].tool_call_token_mask) {
            AssertInFastLLM(configs[row].tool_call_token_mask->size() >= (size_t)(vocab + 31) / 32,
                "Invalid tool grammar logits mask.");
            masks[row] = configs[row].tool_call_token_mask->data(); masked = true;
        }
        if (!masked) return;
#ifdef USE_CUDA
        if (logits.dataDevice == DataDevice::CUDA) {
            FastllmCudaSetDevice(logits.dataDeviceIds.at(0));
            if (FastllmCudaApplyTokenMasks((float *)logits.cudaData, masks.data(), configs.size(), vocab)) return;
        }
#endif
        for (size_t row = 0; row < configs.size(); ++row) ApplyToolTokenMask(logits, row, configs[row]);
    }

#ifdef USE_CUDA
    // Keep the existing top-p arithmetic and RNG on the host. Only selection
    // moves to the GPU, so ordinary sampling reads back at most 64 candidates.
    static bool CudaSamplingCandidates(Data &logits, int offset,
            const GenerationConfig &config, std::vector<std::pair<float,int>> &values) {
        if (logits.dataDevice != CUDA || logits.dataType != FLOAT32 || !logits.cudaData ||
            logits.multiDeviceData || logits.dims.empty() || logits.dims.back() <= 0 || offset < 0 ||
            (uint64_t(offset)+1)*logits.dims.back() > logits.Count(0) ||
            config.tool_call_token_mask || !config.tool_call_allowed_token_ids.empty() ||
            fabs(config.repeat_penalty - 1.0) > 1e-6) return false;
        const int vocab = logits.dims.back();
        const int k = std::max(1,std::min(vocab,config.top_k));
        const float inverse = 1.0f / config.temperature;
        if (k > FastllmCudaLogitsTopKCapacity || !std::isfinite(inverse) || inverse <= 0.f ||
            FastllmCudaGraphIsCapturing()) return false;
        const int device = logits.dataDeviceIds.empty() ? FastllmCudaGetDevice() : logits.dataDeviceIds[0];
        FastllmCudaSetDevice(device);
        struct Workspace { Data scratch, selected; };
        static thread_local std::map<int,Workspace> workspaces;
        auto &w = workspaces[device];
        const size_t bytes = FastllmCudaLogitsTopKWorkspaceBytes(1,vocab);
        if (!bytes || (bytes+3)/4 > size_t(INT_MAX)) return false;
        auto allocate = [&](Data &data, int count) {
            data.dataType = INT32; data.Resize({count});
            data.ToDevice(CUDA,std::vector<int>{device},false); data.Allocate(false);
        };
        allocate(w.scratch,(bytes+3)/4);
        allocate(w.selected,FastllmCudaLogitsTopKCapacity*sizeof(FastllmCudaTopKCandidate)/sizeof(int));
        FastllmCudaTopKRow row{static_cast<const float *>(logits.cudaData)+size_t(offset)*vocab,inverse};
        if (!FastllmCudaLogitsTopK(&row,1,vocab,
                static_cast<FastllmCudaTopKCandidate *>(w.selected.cudaData),w.scratch.cudaData,bytes)) return false;
        FastllmCudaTopKCandidate selected[FastllmCudaLogitsTopKCapacity];
        FastllmCudaCopyFromDeviceToHost(selected,w.selected.cudaData,k*sizeof(selected[0]));
        if (selected[0].token < 0) return false;
        values.reserve(k);
        for (int i=0;i<k;++i) values.emplace_back(selected[i].score,selected[i].token);
        return true;
    }
#endif

    int LLMSampling(Data &logits, int outerOffset,
                    const GenerationConfig &config, const LastTokensUnit &tokens) {
        const int vocabSize = logits.dims.back();
        int topk = std::max(1, std::min(vocabSize, config.top_k));
        std::vector<std::pair<float,int>> v;
        const bool hasToolMask = config.tool_call_token_mask || !config.tool_call_allowed_token_ids.empty();
        bool selected = false;
#ifdef USE_CUDA
        selected = CudaSamplingCandidates(logits, outerOffset, config, v);
#endif
        if (!selected) {
            logits.ToDevice(DataDevice::CPU);
            float *base = ((float*)logits.cpuData) + outerOffset * vocabSize;

            if (fabs(config.repeat_penalty - 1.0) > 1e-6) {
                std::multiset<int>::iterator begin = tokens.tokenSet.begin();
                std::multiset<int>::iterator end = tokens.tokenSet.end();
                std::set<int> unique(tokens.tokenSet.begin(), tokens.tokenSet.end());
                if (config.last_n <= 0) {
                    begin = unique.begin();
                    end = unique.end();
                }
                for (std::multiset<int>::iterator iter = begin; iter != end; ++iter) {
                    int id = *iter;
                    base[id] = (base[id] < 0 ? base[id] * config.repeat_penalty : base[id] / config.repeat_penalty);
                }
            }
            float invTemp = 1.0f / config.temperature;
            if (topk <= 64) {
                v.reserve(topk);
                auto betterThan = [](const std::pair<float, int> &a,
                                      const std::pair<float, int> &b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                };
                std::priority_queue<
                    std::pair<float, int>,
                    std::vector<std::pair<float, int> >,
                    decltype(betterThan)> heap(betterThan);
                for (int i = 0; i < vocabSize; i++) {
                    if (hasToolMask && !config.AllowsToolToken(i)) {
                        continue;
                    }
                    std::pair<float, int> cur = std::make_pair(base[i] * invTemp, i);
                    if ((int)heap.size() < topk) {
                        heap.push(cur);
                        continue;
                    }
                    if (betterThan(cur, heap.top())) {
                        heap.pop();
                        heap.push(cur);
                    }
                }
                while (!heap.empty()) {
                    v.push_back(heap.top());
                    heap.pop();
                }
                std::sort(v.begin(), v.end(), betterThan);
            } else {
                v.reserve(vocabSize);
                for (int i = 0; i < vocabSize; i++) {
                    if (hasToolMask && !config.AllowsToolToken(i)) {
                        continue;
                    }
                    v.push_back(std::make_pair(-base[i] * invTemp, i));
                }
                topk = std::min(topk, (int)v.size());
                if (topk > 0) {
                    std::partial_sort(v.begin(), v.begin() + topk, v.end());
                }
                for (int i = 0; i < topk; i++) {
                    v[i].first = -v[i].first;
                }
            }
        }
        AssertInFastLLM(!config.tool_call_token_mask || !v.empty(), "Empty tool grammar sampling support.");
        if (v.empty() && hasToolMask) {
            GenerationConfig fallbackConfig = config;
            fallbackConfig.tool_call_allowed_token_ids.clear();
            return LLMSampling(logits, outerOffset, fallbackConfig, tokens);
        }
        return LLMSamplingSortedCandidates(v, topk, config.top_p);
    }

    int LLMSamplingSortedCandidates(const std::vector<std::pair<float, int>> &v, int topk, float topP) {
        AssertInFastLLM(topk > 0 && !v.empty(), "Sampling requires at least one candidate.");
        topk = std::min(topk, (int)v.size());
        float psum = 0.0, maxValue = v.begin()->first;
        std::vector <float> ps;
        for (int i = 0; i < topk; i++) {
            ps.push_back(expf(v[i].first - maxValue));
            psum += ps.back();
        }
        float curSum = 0.0;
        for (int i = 0; i < topk; i++) {
            ps[i] /= psum;
            curSum += ps[i];
            if (curSum > topP) {
                topk = i + 1;
                break;
            }
        }
        float rnd = fastllmRandom.randP() * curSum;
        curSum = 0.0;
        for (int i = 0; i < topk; i++) {
            curSum += ps[i];
            if (curSum > rnd || i == topk - 1) {
                return v[i].second;
            }
        }
        return -1;
    }

    // 已经做过repeat_penalty和topk，仅做采样
    int LLMSamplingOnly(Data &logits, int outerOffset, const GenerationConfig &config) {
        int maxTopKSize = logits.dims.back() / 2;
        float *base = ((float*)logits.cpuData) + outerOffset * maxTopKSize * 2;
        float invTemp = 1.0f / config.temperature;
        int topk = std::min(config.top_k, maxTopKSize);
        std::vector<int> candidateOffsets;
        candidateOffsets.reserve(topk);
        for (int i = 0; i < topk; i++) {
            int tokenId = (int)base[i * 2];
            if (config.AllowsToolToken(tokenId)) {
                candidateOffsets.push_back(i);
            }
        }
        AssertInFastLLM(!config.tool_call_token_mask || !candidateOffsets.empty(),
                       "Empty compact tool grammar sampling support.");
        if (candidateOffsets.empty() && !config.tool_call_allowed_token_ids.empty()) {
            GenerationConfig fallbackConfig = config;
            fallbackConfig.tool_call_allowed_token_ids.clear();
            return LLMSamplingOnly(logits, outerOffset, fallbackConfig);
        }
        if (candidateOffsets.empty()) {
            return base[0];
        }
        topk = candidateOffsets.size();
        float psum = 0.0, maxValue = base[candidateOffsets[0] * 2 + 1];
        std::vector <float> ps;
        for (int i = 0; i < topk; i++) {
            ps.push_back(expf(base[candidateOffsets[i] * 2 + 1] - maxValue));
            psum += ps.back();
        }
        float curSum = 0.0;
        for (int i = 0; i < topk; i++) {
            ps[i] /= psum;
            curSum += ps[i];
            if (curSum > config.top_p) {
                topk = i + 1;
                break;
            }
        }
        float rnd = fastllmRandom.randP() * curSum;
        curSum = 0.0;
        for (int i = 0; i < topk; i++) {
            curSum += ps[i];
            if (curSum > rnd || i == topk - 1) {
                return base[candidateOffsets[i] * 2];
            }
        }
        return -1;
    }

    void WeightMap::LoadFromFile(const std::string &fileName) {
#ifdef USE_MMAP
        std::shared_ptr<FileMmap> mapped_file = std::make_shared<FileMmap>(fileName);
        ModelLoader buffer((char *)mapped_file->data, mapped_file->size);
#else
        FileBuffer buffer(fileName);
#endif
        this->versionId = buffer.ReadInt();

        if (this->versionId >= 1) {
            // versionId >= 1, 前置了一个key-value表
            int keyValueLen = buffer.ReadInt();
            for (int i = 0; i < keyValueLen; i++) {
                std::string key = buffer.ReadString();
                std::string value = buffer.ReadString();
                //printf("%s %s\n", key.c_str(), value.c_str());
                this->dicts[key] = value;
            }
        }

        if (this->dicts.find("peft_size") != this->dicts.end()) {
            int peftSize = atoi(this->dicts["peft_size"].c_str());
            for (int i = 0; i < peftSize; i++) {
                std::string adapter_name = buffer.ReadString();
                this->peftDict[adapter_name] = {};

                int adapter_size = buffer.ReadInt();
                for (int j = 0; j < adapter_size; j++) {
                    std::string key = buffer.ReadString();
                    std::string value = buffer.ReadString();
                    //printf("%s %s\n", key.c_str(), value.c_str());
                    this->peftDict[adapter_name][key] = value;
                }
            }
        }

        bool useScore = this->dicts.find("tokenizer_use_score") != this->dicts.end()
                && this->dicts["tokenizer_use_score"] == "1";
        int vocabLen = buffer.ReadInt();
        ReportModelLoadProgress("tokenizer", 0, std::max(1, vocabLen));
        for (int i = 0; i < vocabLen; i++) {
            int len = buffer.ReadInt();
            std::string x = "";
            for (int j = 0; j < len; j++) {
                x += buffer.ReadInt();
            }
            int id = buffer.ReadInt();
            float score = useScore ? buffer.ReadFloat() : -i;
            tokenizer.Insert(x, id, score);
            if (i + 1 == vocabLen ||
                (i + 1) * 100 / std::max(1, vocabLen) != i * 100 / std::max(1, vocabLen)) {
                ReportModelLoadProgress("tokenizer", i + 1, vocabLen);
            }
        }
        if (vocabLen == 0) {
            ReportModelLoadProgress("tokenizer", 1, 1);
        }
        bool hasSpecialTokens = this->dicts.find("tokenizer_has_special_tokens") != this->dicts.end()
                && this->dicts["tokenizer_has_special_tokens"] == "1";
        if (hasSpecialTokens) {
            std::map <std::string, int> specialTokens;
            int specialTokenLen = buffer.ReadInt();
            for (int i = 0; i < specialTokenLen; i++) {
                std::string token = buffer.ReadString();
                int id = tokenizer.stringToTokenDict[token];
                specialTokens[token] = id;
            }
            tokenizer.SetSpecialTokens(specialTokens);
        }
        if (this->dicts.find("chat_template") != this->dicts.end())
            tokenizer.chatTemplate = this->dicts["chat_template"];

        ReportModelLoadProgress("weights_prepare", 0, 1);
        int len = buffer.ReadInt();
        ReportModelLoadProgress("weights_prepare", 1, 1);
        ReportModelLoadProgress("weights_load", 0, std::max(1, len));
        for (int i = 0; i < len; i++) {
            std::string name = buffer.ReadString();
            //printf("%s\n", name.c_str());
            int dimsSize = buffer.ReadInt();
            //printf("size = %d\n", dimsSize);
            std::vector <int> dims;
            for (int j = 0; j < dimsSize; j++) {
                int x = buffer.ReadInt();
                dims.push_back(x);
                //printf("%d\n", x);
            }
            DataType dataType = (DataType)buffer.ReadInt();
            weight[name] = Data(dataType, dims);
            weight[name].name = name;

            if (lowMemMode && this->embeddingNames.find(name) != this->embeddingNames.end()) {
                if (dataType == DataType::FLOAT32 || dataType == DataType::BFLOAT16 || dataType == DataType::FLOAT16) {
                    weight[name].fileName = fileName;
#if defined(_WIN32) or defined(_WIN64)
                    weight[name].filePos = _ftelli64(buffer.f);
#else
#ifdef USE_MMAP
                    weight[name].filePos =  buffer.tell();
#else
                    weight[name].filePos = ftell(buffer.f);
#endif
#endif
#ifdef USE_MMAP
                    buffer.seek(weight[name].GetBytes(), SEEK_CUR);
#else
                    fseek(buffer.f, weight[name].GetBytes(), SEEK_CUR);
#endif
                } else {
                    ErrorInFastLLM("Error: embedding's type should be float32 or bfloat16.\n");
                }
            } else {
#ifdef USE_MMAP
                weight[name].SetMapFile(mapped_file);
                weight[name].expansionBytes = weight[name].GetBytes();
#else
                weight[name].Allocate();
#endif
                if (dataType == DataType::FLOAT32 || dataType == DataType::BFLOAT16 || dataType == DataType::FLOAT16) {
#ifdef USE_MMAP
                    weight[name].cpuData = buffer.ReadBytes(weight[name].GetBytes());
#else
                    buffer.ReadBytes(weight[name].cpuData, weight[name].GetBytes());
#endif
                } else if (dataType == DataType::INT8 || dataType == DataType::INT4) {
                    int bit = (dataType == DataType::INT4 ? 4 : 8);
                    weight[name].perChannelAxis = buffer.ReadInt();
                    int k = weight[name].perChannelAxis == -1 ? 1 : dims[weight[name].perChannelAxis];
                    weight[name].perChannelsConfigs.resize(k);
                    weight[name].zeros.resize(k);
                    weight[name].scales.resize(k);
                    for (int i = 0; i < k; i++) {
                        float minValue = buffer.ReadFloat();
                        float maxValue = buffer.ReadFloat();
                        weight[name].perChannelsConfigs[i] = LowBitConfig(minValue, maxValue, bit, 0);
                        weight[name].zeros[i] = weight[name].perChannelsConfigs[i].zeroPoint;
                        weight[name].scales[i] = weight[name].perChannelsConfigs[i].scale;
                    }
#ifdef USE_MMAP
                    weight[name].cpuData = buffer.ReadBytes(weight[name].GetBytes());
#else
                    buffer.ReadBytes(weight[name].cpuData, weight[name].GetBytes());
#endif
                } else if (dataType == DataType::INT4_NOZERO) {
                    int bit = 4;
                    weight[name].perChannelAxis = buffer.ReadInt();
                    int k = weight[name].perChannelAxis == -1 ? 1 : dims[weight[name].perChannelAxis];
                    weight[name].perChannelsConfigs.resize(k);
                    weight[name].mins.resize(k);
                    weight[name].scales.resize(k);
                    for (int i = 0; i < k; i++) {
                        float minValue = buffer.ReadFloat();
                        float maxValue = buffer.ReadFloat();
                        weight[name].perChannelsConfigs[i] = LowBitConfig(minValue, maxValue, bit, 1);
                        weight[name].mins[i] = weight[name].perChannelsConfigs[i].min;
                        weight[name].scales[i] = weight[name].perChannelsConfigs[i].scale;
                    }
#ifdef USE_MMAP
                    weight[name].cpuData = buffer.ReadBytes(weight[name].GetBytes());
#else
                    buffer.ReadBytes(weight[name].cpuData, weight[name].GetBytes());
#endif
                } else if (dataType == DataType::INT4_GROUP) {
                    auto &curWeight = weight[name];
                    int bit = 4;
                    curWeight.perChannelAxis = buffer.ReadInt();
                    curWeight.group = buffer.ReadInt();
                    curWeight.groupCnt = buffer.ReadInt();
                    int k = curWeight.perChannelAxis == -1 ? 1 : dims[curWeight.perChannelAxis];
                    k *= curWeight.group;
                    curWeight.perChannelsConfigs.resize(k);
                    curWeight.mins.resize(k);
                    curWeight.scales.resize(k);
                    for (int i = 0; i < k; i++) {
                        float minValue = buffer.ReadFloat();
                        float maxValue = buffer.ReadFloat();
                        auto config = LowBitConfig(minValue, maxValue, bit, 1);
                        curWeight.perChannelsConfigs[i] = config;
                        curWeight.mins[i] = config.min;
                        curWeight.scales[i] = config.scale;
                    }
#ifdef USE_MMAP
                    curWeight.cpuData = buffer.ReadBytes(curWeight.GetBytes());
#else
                    buffer.ReadBytes(curWeight.cpuData, curWeight.GetBytes());
#endif
                }
            }

            printf("Load (%d / %d) \r", (i + 1), len);
            fflush(stdout);
            if (i + 1 == len ||
                (i + 1) * 100 / std::max(1, len) != i * 100 / std::max(1, len)) {
                ReportModelLoadProgress("weights_load", i + 1, len);
            }
        }
        if (len == 0) {
            ReportModelLoadProgress("weights_load", 1, 1);
        }
        printf("\n");
        fflush(stdout);
        return;
    }

    void WeightMap::SaveLowBitModel(const std::string &fileName, int bit) {
        AssertInFastLLM(fileName != "", "Error: output's name shouldn't be empty.\n");
        AssertInFastLLM(bit == 0 || bit == 4 || bit == 8 || bit == 16, "Error: only support 16 bit or 8 bit or 4 bit model.\n");
        FileWriter buffer(fileName);
        buffer.WriteInt(this->versionId);
        if (this->versionId >= 1) {
            // versionId >= 1, 前置了一个key-value表
            buffer.WriteInt((int)dicts.size());
            for (auto &it : dicts) {
                buffer.WriteString(it.first);
                buffer.WriteString(it.second);
            }
        }

        // 写入词表
        bool useScore = this->dicts.find("tokenizer_use_score") != this->dicts.end()
                && this->dicts["tokenizer_use_score"] == "1";
        buffer.WriteInt((int)tokenizer.tokenToStringDict.size());
        for (auto &it : tokenizer.tokenToStringDict) {
            buffer.WriteInt((int)it.second.size());
            for (int i = 0; i < it.second.size(); i++) {
                buffer.WriteInt((int)it.second[i]);
            }
            buffer.WriteInt(it.first);
            if (useScore) {
                buffer.WriteFloat(tokenizer.tokenToScoreDict[it.first]);
            }
        }
        bool hasSpecialTokens = this->dicts.find("tokenizer_has_special_tokens") != this->dicts.end()
                && this->dicts["tokenizer_has_special_tokens"] == "1";
        if (hasSpecialTokens) {
            int specialTokenLen = tokenizer.specialTokens.size();
            buffer.WriteInt(specialTokenLen);
            for (int i = 0; i < specialTokenLen; i++) {
                buffer.WriteString(tokenizer.specialTokens[i]);
            }
        }

        // 写入权重
        int need = 0;
        for (auto &it : weight) {
            need += (it.second.dims.size() > 0);
        }
        buffer.WriteInt(need);
        int tot = 0;
        for (auto &it : weight) {
            if (it.second.dims.size() == 0) {
                continue;
            }
            buffer.WriteString(it.first);
            Data &data = it.second;
            buffer.WriteInt((int)data.dims.size());
            for (int i : data.dims) {
                buffer.WriteInt(i);
            }
            data.ToDevice(DataDevice::CPU);

            if (bit == 0) {
                DataType dataType = data.dataType;
                if (dataType == DataType::FLOAT32 || dataType == DataType::BFLOAT16 || dataType == DataType::FLOAT16) {
                    buffer.WriteInt((int) dataType);
                    buffer.WriteBytes(data.cpuData, data.GetBytes());
                } else if (dataType == DataType::INT8 || dataType == DataType::INT4 || dataType == DataType::INT4_NOZERO) {
                    buffer.WriteInt((int) dataType);
                    buffer.WriteInt(data.perChannelAxis);
                    int k = data.perChannelAxis == -1 ? 1 : data.dims[data.perChannelAxis];
                    for (int i = 0; i < k; i++) {
                        buffer.WriteFloat(data.perChannelsConfigs[i].min);
                        buffer.WriteFloat(data.perChannelsConfigs[i].max);
                    }
                    buffer.WriteBytes(data.cpuData, data.GetBytes());
                } else if (dataType == DataType::INT4_GROUP) {
                    buffer.WriteInt((int) dataType);
                    buffer.WriteInt(data.perChannelAxis);
                    buffer.WriteInt(data.group);
                    buffer.WriteInt(data.groupCnt);
                    int k = data.perChannelAxis == -1 ? 1 : data.dims[data.perChannelAxis];
                    for (int i = 0; i < k * data.group; i++) {
                        buffer.WriteFloat(data.perChannelsConfigs[i].min);
                        buffer.WriteFloat(data.perChannelsConfigs[i].max);
                    }
                    buffer.WriteBytes(data.cpuData, data.GetBytes());
                } else {
                    ErrorInFastLLM("unknown datatype");
                }
            } else {
                if (data.weightType == WeightType::NONE) {
                    // 普通权重，直接写入浮点数据
                    buffer.WriteInt((int) DataType::FLOAT32);
                    buffer.WriteBytes(data.cpuData, data.GetBytes());
                } else if (data.weightType == WeightType::EMBEDDING) {
                    // Embedding权重，存储成BF16
                    buffer.WriteInt((int) DataType::BFLOAT16);
                    int len = data.Count(0);
                    std::vector<uint16_t> uDatas;
                    uDatas.resize(len);
                    for (int i = 0; i < len; i++) {
                        uDatas[i] = ((uint16_t *) data.cpuData)[i * 2 + 1];
                    }
                    buffer.WriteBytes((uint8_t *) uDatas.data(), len * sizeof(uint16_t));
                } else if (data.weightType == WeightType::LINEAR) {
                    if (bit == 16) {
                        // fp16, 直接转换
                        buffer.WriteInt((int) DataType::FLOAT16);
                        int len = data.Count(0);
                        std::vector<uint16_t> uDatas;
                        uDatas.resize(len);
                        for (int i = 0; i < len; i++) {
                            uDatas[i] = float_to_half(((float *) data.cpuData)[i]);
                        }
                        buffer.WriteBytes((uint8_t *) uDatas.data(), len * sizeof(uint16_t));
                    } else {
                        // Linear层权重，分通道量化之
                        int k = data.dims[0], m = data.dims[1];
                        auto *pool = GetAlivePool();
                        int threadNum = pool->threads.size();
                        int per = k / threadNum;
                        int cur = 0;
                        std::vector<LowBitConfig> configs;
                        std::vector<uint8_t> uDatas;
                        configs.resize(k);

                        int bytes = k * m;
                        if (bit == 4) {
                            bytes = (k * m + 1) / 2;
                        }
                        uDatas.resize(bytes);
                        std::vector<fastllm::MultiThreadPerChannelQuantizationOp*> ops;
                
                        for (int i = 0; i < threadNum; i++) {
                            int end = cur + per;
                            if (i == threadNum - 1) {
                                end = k;
                            }
                            ops.push_back(new MultiThreadPerChannelQuantizationOp(cur, end, m,
                                                              (float *) data.cpuData, uDatas.data(), configs.data(), bit));
                            cur = end;
                        }
                        for (int i = 0; i < ops.size(); i++) {
                            pool->PushOp(i, ops[i]);
                        }
                        for (int i = 0; i < ops.size(); i++) {
                            pool->Wait(i);
                            delete ops[i];
                        }

                        buffer.WriteInt(bit == 8 ? (int) DataType::INT8 : (int) DataType::INT4_NOZERO);
                        buffer.WriteInt(0); // 按通道0分通道量化
                        for (int i = 0; i < k; i++) {
                            buffer.WriteFloat(configs[i].min);
                            buffer.WriteFloat(configs[i].max);
                        }
                        buffer.WriteBytes(uDatas.data(), bytes);
                    }
                }
            }
            printf("output (%d / %d)\r", ++tot, need);
            fflush(stdout);
        }
        printf("\n");
        return;
    }

    void WeightMap::AddTokenizerWord(const std::string &key, int value, float score) {
        this->tokenizer.Insert(key, value, score);
    }

    void WeightMap::AddDict(const std::string &key, const std::string &value) {
        this->dicts[key] = value;
    }

    void WeightMap::AddAdapterDict(const std::string &name, const std::string &key, const std::string &value) {
        this->peftDict[name][key] = value;
    }

    // Checkpoint tensor names are literal. Only '*' in a rule is special.
    static bool MatchLinearWeightPattern(const std::string &name, const std::string &pattern) {
        size_t i = 0, j = 0;
        size_t afterStar = std::string::npos, starEnd = 0;
        while (i < name.size()) {
            if (j < pattern.size() && pattern[j] == '*') {
                afterStar = ++j;
                starEnd = i;
            } else if (j < pattern.size() && pattern[j] == name[i]) {
                ++i;
                ++j;
            } else if (afterStar != std::string::npos) {
                // Let the most recent star consume one more character.
                i = ++starEnd;
                j = afterStar;
            } else {
                return false;
            }
        }
        return pattern.find_first_not_of('*', j) == std::string::npos;
    }

    // 原实现（DP + 每次分配 (n+1)x(m+1) 的二维表）。
    // 仅在 key 自身含 '*' 这种非常规输入时作为兜底使用 —— 原实现对 key 里的 '*'
    // 也按通配处理，与标准 glob 语义不同，不能改动这类输入的行为。
    static bool DpLinearNameMatch(const std::string &key, const std::string &linearName) {
        int n = key.size(), m = linearName.size();
        std::vector <std::vector <bool> > f = std::vector <std::vector <bool> > (n + 1, std::vector <bool>(m + 1, 0));
        f[0][0] = 1;
        for (int i = 0; i <= n; i++) {
            for (int j = 0; j <= m; j++) {
                if (f[i][j]) {
                    if (i + 1 <= n && key[i] == '*') {
                        for (int l = j; l <= m; l++) {
                            f[i + 1][l] = 1;
                        }
                    }
                    if (j + 1 <= m && linearName[j] == '*') {
                        for (int l = i; l <= n; l++) {
                            f[l][j + 1] = 1;
                        }
                    }
                    if (i + 1 <= n && j + 1 <= m && key[i] == linearName[j]) {
                        f[i + 1][j + 1] = 1;
                    }
                }
            }
        }
        return f[n][m] != 0;
    }

    WeightType WeightMap::GetWeightType(const std::string &key) {
        if (this->embeddingNames.find(key) != this->embeddingNames.end()) {
            return WeightType::EMBEDDING;
        }
        if (linearNames.count(key)) {
            return WeightType::LINEAR;
        }
        if (key.find('*') == std::string::npos) {
            for (const auto &pattern : linearNames) {
                if (pattern.find('*') != std::string::npos && MatchLinearWeightPattern(key, pattern)) {
                    return WeightType::LINEAR;
                }
            }
            return WeightType::NONE;
        }
        // A caller can also supply a pattern as its key. Preserve the
        // original wildcard matching on both sides for those queries.
        for (auto &linearName : this->linearNames) {
            if (DpLinearNameMatch(key, linearName)) {
                return WeightType::LINEAR;
            }
        }
        return WeightType::NONE;
    }

    void WeightMap::AddQLinearWeight(const std::string &key, const std::vector <int> &dims,
                          int bit, float *scales, uint8_t *oriData) {
        AssertInFastLLM(bit == 4 || bit == 8, "Error: only support 8 bit or 4 bit QLinear.\n");
        DataType dataType = (bit == 4 ? DataType::INT4_NOZERO : DataType::INT8);
        std::vector <int> realDims = dims;
        if (bit == 4) {
            realDims[1] *= 2;
        }
        this->weight[key] = Data(dataType, realDims);
        this->weight[key].name = std::string(key);
        Data &data = this->weight[key];
        data.weightType = WeightType::LINEAR;
        data.UpdateUnitSize();
        data.Allocate();

        int k = data.dims[0], m = data.dims[1];
        int bytes = k * m / (bit == 4 ? 2 : 1);
        data.perChannelAxis = 0;
        data.perChannelsConfigs.resize(k);
        data.zeros.resize(k);
        data.scales.resize(k);
        data.mins.resize(k);

        if (bit == 4) {
            for (int i = 0; i < k; i++) {
                data.perChannelsConfigs[i] = LowBitConfig(-8.0 * scales[i], 7 * scales[i], bit, 1);
                data.mins[i] = data.perChannelsConfigs[i].min;
                data.zeros[i] = data.perChannelsConfigs[i].zeroPoint;
                data.scales[i] = data.perChannelsConfigs[i].scale;
            }
            int mask = (8 << 4) | 8;
            for (int i = 0; i < 20; i++) {
                uint8_t a = oriData[i] >> 4, b = oriData[i] & 15;
                int8_t ia = *(int8_t*)(&a), ib = *(int8_t*)(&b);
            }
            for (int i = 0; i < bytes; i++) {
                oriData[i] = oriData[i] ^ mask;
            }
            memcpy((uint8_t*)data.cpuData, oriData, bytes);
        } else {
            for (int i = 0; i < k; i++) {
                data.perChannelsConfigs[i] = LowBitConfig(-128.0 * scales[i], 127 * scales[i], bit, 0);
                data.mins[i] = data.perChannelsConfigs[i].min;
                data.zeros[i] = data.perChannelsConfigs[i].zeroPoint;
                data.scales[i] = data.perChannelsConfigs[i].scale;
            }
            for (int i = 0; i < bytes; i++) {
                oriData[i] = oriData[i] ^ 128;
            }
            memcpy((uint8_t*)data.cpuData, oriData, bytes);
        }
    }

    void WeightMap::AddEmptyWeight(const std::string &key, const std::vector<int> &dims, fastllm::DataType dataType) {
        this->weight[key] = Data(dataType, dims);
        this->weight[key].name = std::string(key);
        this->weight[key].isModelWeight = true;
    }

    void WeightMap::AddEmptyGGMLWeight(const std::string &key, const std::vector<int> &dims, fastllm::DataType dataType, int ggmlType) {
        this->weight[key] = Data(dataType, ggmlType, dims);
        this->weight[key].name = std::string(key);
        this->weight[key].isModelWeight = true;
    }

    void WeightMap::AddWeight(const std::string &key, const std::vector<int> &dims, fastllm::DataType dataType,
                              fastllm::WeightType weightType, fastllm::DataType oriDataType, uint8_t *oriData, int groupCnt) {
        if (weightType == WeightType::AUTO) {
            weightType = GetWeightType(key);
            if (weightType == WeightType::EMBEDDING) {
                dataType = oriDataType;
            }
            if (weightType == WeightType::NONE) {
                dataType = oriDataType;
            }
        }

        this->weight[key] = Data(dataType, dims);
        this->weight[key].name = std::string(key);
        Data &data = this->weight[key];
        data.weightType = weightType;
        data.UpdateUnitSize();
        data.Allocate();
        if (dataType == oriDataType) {
            memcpy(data.cpuData, oriData, data.GetBytes());
        } else if (oriDataType == DataType::FLOAT32 
                && dataType == DataType::FLOAT16) {
            uint16_t *a = (uint16_t*)data.cpuData;
            float *b = (float*)oriData;
            int len = data.Count(0);
            for (int i = 0; i < len; i++) {
                a[i] = float_to_half(b[i]);
            }
        } else if (oriDataType == DataType::FLOAT32 
                && dataType == DataType::INT4_GROUP) {
            int bit = (dataType == DataType::INT4_GROUP) ? 4 : 8;
            int type = (bit == 4) ? 1 : 0;
            int k = data.dims[0], m = data.dims[1];
            auto pool = GetAlivePool();
            int threadNum = pool->threads.size();
            int per = k / threadNum;
            int cur = 0;
            if (groupCnt == -1) {
                groupCnt = 128;
            }
            int group = (m - 1) / groupCnt + 1;
            std::vector<LowBitConfig> configs;
            std::vector<uint8_t> uDatas;
            configs.resize(k * group);

            int bytes = k * m;
            if (bit == 4) {
                bytes = (k * m + 1) / 2;
            }
            uDatas.resize(bytes);
            std::vector<fastllm::MultiThreadGroupQuantizationOp*> ops;
            for (int i = 0; i < threadNum; i++) {
                int end = cur + per;
                if (i == threadNum - 1) {
                    end = k;
                }
                ops.push_back(new MultiThreadGroupQuantizationOp(cur, end, m,
                                                (float *) oriData, uDatas.data(), configs.data(), bit, group, groupCnt));
                cur = end;
            }
            for (int i = 0; i < ops.size(); i++) {
                pool->PushOp(i, ops[i]);
            }
            for (int i = 0; i < ops.size(); i++) {
                pool->Wait(i);
                delete ops[i];
            }

            data.perChannelAxis = 0;
            data.perChannelsConfigs.resize(k * group);
            data.group = group;
            data.groupCnt = groupCnt;
            data.zeros.resize(k * group);
            data.scales.resize(k * group);
            data.mins.resize(k * group);
            for (int i = 0; i < k * group; i++) {
                data.perChannelsConfigs[i] = LowBitConfig(configs[i].min, configs[i].max, bit, type);
                data.mins[i] = data.perChannelsConfigs[i].min;
                data.zeros[i] = data.perChannelsConfigs[i].zeroPoint;
                data.scales[i] = data.perChannelsConfigs[i].scale;
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else if (oriDataType == DataType::FLOAT32 &&
                (dataType == DataType::INT8 || dataType == DataType::INT4_NOZERO)) {
            int bit = (dataType == DataType::INT4_NOZERO) ? 4 : 8;
            int type = (bit == 4) ? 1 : 0;
            int k = data.dims[0], m = data.dims[1];
            auto pool = GetAlivePool();
            int threadNum = pool->threads.size();
            int per = k / threadNum;
            int cur = 0;
            std::vector<LowBitConfig> configs;
            std::vector<uint8_t> uDatas;
            configs.resize(k);

            int bytes = k * m;
            if (bit == 4) {
                bytes = (k * m + 1) / 2;
            }
            uDatas.resize(bytes);
            std::vector<fastllm::MultiThreadPerChannelQuantizationOp*> ops;
            for (int i = 0; i < threadNum; i++) {
                int end = cur + per;
                if (i == threadNum - 1) {
                    end = k;
                }
                ops.push_back(new MultiThreadPerChannelQuantizationOp(cur, end, m,
                (float *) oriData, uDatas.data(), configs.data(), bit));
                cur = end;
            }
            for (int i = 0; i < ops.size(); i++) {
                pool->PushOp(i, ops[i]);
            }
            for (int i = 0; i < ops.size(); i++) {
                pool->Wait(i);
                delete ops[i];
            }
            
            data.perChannelAxis = 0;
            data.perChannelsConfigs.resize(k);
            data.zeros.resize(k);
            data.scales.resize(k);
            data.mins.resize(k);
            for (int i = 0; i < k; i++) {
                data.perChannelsConfigs[i] = LowBitConfig(configs[i].min, configs[i].max, bit, type);
                data.mins[i] = data.perChannelsConfigs[i].min;
                data.zeros[i] = data.perChannelsConfigs[i].zeroPoint;
                data.scales[i] = data.perChannelsConfigs[i].scale;
            }
            memcpy((uint8_t*)data.cpuData, (uint8_t*)uDatas.data(), bytes);
        } else {
            ErrorInFastLLM("wrong data type " + dataTypeNames[oriDataType][0] + " -> " + dataTypeNames[dataType][0]);
        }
    }

    void WeightMap::ReleaseWeight() {
        for (auto &w : this->weight) {
            w.second.FreeSpace();
        }
#ifdef USE_CUDA
        FastllmCudaClearBigBuffer();
#endif
    }

    Data &WeightMap::operator[](const std::string &key) {
        return weight[key];
    }

    void ToDataType(const Data &input, DataType dataType) {
        if (input.dataType == dataType) {
            return;
        }
        if (dataType == DataType::FLOAT32) {
            curExecutor->Run("ToFloat32", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else if (dataType == DataType::FLOAT16) {
            curExecutor->Run("ToFloat16", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else if (dataType == DataType::BFLOAT16) {
            curExecutor->Run("ToBFloat16", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else {
            ErrorInFastLLM("ToDataType: Unsupport data type.\n");
        }
    }

    void ToDataType(const Data &input, Data &output, DataType dataType) {
        if (dataType == DataType::FLOAT32) {
            curExecutor->Run("ConvertToFloat32", {
                    {"input", (Data*)&input}, {"output", (Data*)&output}
            }, {}, {});
        } else if (dataType == DataType::FLOAT16) {
            curExecutor->Run("ConvertToFloat16", {
                {"input", (Data*)&input}, {"output", (Data*)&output}
            }, {}, {});
        } else if (dataType == DataType::BFLOAT16) {
            curExecutor->Run("ConvertToBFloat16", {
                {"input", (Data*)&input}, {"output", (Data*)&output}
            }, {}, {});
        } else {
            ErrorInFastLLM("ToDataType: Unsupport data type.\n");
        }
    }

    void ToDataTypeForceCPU(const Data &input, DataType dataType) {
        if (input.dataType == dataType) {
            return;
        }
        if (dataType == DataType::FLOAT32) {
            curExecutor->RunOnDevice("cpu", "ToFloat32", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else if (dataType == DataType::FLOAT16) {
            curExecutor->RunOnDevice("cpu", "ToFloat16", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else if (dataType == DataType::BFLOAT16) {
            curExecutor->RunOnDevice("cpu", "ToBFloat16", {
                    {"input", (Data*)&input}
            }, {}, {});
        } else {
            ErrorInFastLLM("ToDataTypeForceCPU: Unsupport data type.\n");
        }
    }

    void CopyKVCache(Data &oldCache, Data &newCache, int oldBsStart, int newBsStart, int bs, int offset) {
        curExecutor->Run("CopyKVCache", {
                {"oldCache", (Data*)&oldCache}, {"newCache", (Data*)&newCache}
        }, {}, {
            {"oldBsStart", oldBsStart}, {"newBsStart", newBsStart}, {"bs", bs}, {"offset", offset}
        });
    }

    bool CanRunMergeMOE(const Data &input, std::vector <Data*> &biass) {
        return curExecutor->CanRunOnFirstDevice(
            "MergeMOE",
            {{"input", (Data*)&input}, {"biass", (Data*)biass.data()}},
            {},
            {{"biass___batch", (int)biass.size()}});
    }

    bool CanRunMergeMOE(const Data &input, std::vector <Data*> &weights,
                        std::vector <Data*> &biass) {
        return curExecutor->CanRunOnFirstDevice(
            "MergeMOE",
            {{"input", (Data*)&input}, {"weights", (Data*)weights.data()},
             {"biass", (Data*)biass.data()}},
            {},
            {{"weights___batch", (int)weights.size()},
             {"biass___batch", (int)biass.size()}});
    }

    void MergeMOE(const Data &input, const Data &index, const Data &score, std::vector <Data*> &weights, std::vector <Data*> &biass,
                Data &w1, Data &w2, Data &w3, Data &curInput, Data &curOutput,
                float sharedScale, Data &output, int layer, MoeGateType gateType,
                bool expertParallel, float swigluLimit, bool deepSeekV4Mode,
                Data *pairedReduceInput, int activationQuantBlock, bool quantizeSharedExpert) {
        MergeMOE(input, index, score, weights, biass, w1, w2, w3, curInput, curOutput, sharedScale, output,
                 layer, MoeActivationPrecision::Preserve, gateType, expertParallel, swigluLimit, deepSeekV4Mode,
                 pairedReduceInput, activationQuantBlock, quantizeSharedExpert);
    }

    void MergeMOE(const Data &input, const Data &index, const Data &score, std::vector <Data*> &weights, std::vector <Data*> &biass,
                Data &w1, Data &w2, Data &w3, Data &curInput, Data &curOutput,
                float sharedScale, Data &output, int layer, MoeActivationPrecision precision, MoeGateType gateType,
                bool expertParallel, float swigluLimit, bool deepSeekV4Mode,
                Data *pairedReduceInput, int activationQuantBlock, bool quantizeSharedExpert) {
        DataDict datas = {
                {"input", (Data*)&input}, {"index", (Data*)&index}, {"score", (Data*)&score},
                {"weights", (Data*)weights.data()}, {"biass", (Data*)biass.data()},
                {"w1", (Data*)&w1}, {"w2", (Data*)&w2}, {"w3", (Data*)&w3},
                {"curInput", &curInput}, {"curOutput", &curOutput},
                {"output", (Data*)&output}
        };
        if (pairedReduceInput != nullptr) {
            datas["pairedReduceInput"] = pairedReduceInput;
        }
        IntDict options = {{"weights___batch", (int)weights.size()}, {"biass___batch", (int)biass.size()},
                           {"layer", layer}, {"gateType", (int)gateType}, {"expertParallel", expertParallel},
                           {"deepSeekV4Mode", deepSeekV4Mode}, {"activationQuantBlock", activationQuantBlock},
                           {"quantizeSharedExpert", quantizeSharedExpert}};
        if (precision == MoeActivationPrecision::AllowQuantized)
            options.emplace("allowQuantizedExpertActivations", 1);
        curExecutor->Run("MergeMOE", datas, {{"sharedScale", sharedScale}, {"swigluLimit", swigluLimit}}, options);
    }

    void FusedMOE(const Data &input, const Data &index, const Data &score,
                Data &gate, Data &up, Data &down, Data &w1,
                Data &output, int layer, MoeGateType gateType, float swigluLimit) {
        curExecutor->Run("FusedMOE", {
                {"input", (Data*)&input}, {"index", (Data*)&index}, {"score", (Data*)&score},
                {"gate", (Data*)&gate}, {"up", (Data*)&up}, {"down", (Data*)&down},
                {"w1", (Data*)&w1}, {"output", (Data*)&output}
        }, {{"swigluLimit", swigluLimit}}, {{"layer", layer}, {"gateType", (int)gateType}});
    }

    void MergeMLA(Data &qNope, Data &qPe, Data &kvCache, Data &peCache, const Data &mask, Data &output, float softmaxScale) {
        curExecutor->Run("MergeMLA", {
            {"qNope", (Data*)&qNope}, {"qPe", (Data*)&qPe}, {"kvCache", (Data*)&kvCache}, {"peCache", (Data*)&peCache},
            {"mask", (Data*)&mask}, {"output", (Data*)&output}
        }, {{"softmaxScale", softmaxScale}}, {});
    }

    void MergeMLAPaged(Data &qNope, Data &qPe, Data &kvCachePaged,
                       Data &peCachePaged, Data &output,
                       float softmaxScale, int kvLen) {
        curExecutor->Run("MergeMLAPaged", {
            {"qNope", (Data*)&qNope}, {"qPe", (Data*)&qPe}, {"kvCachePaged", (Data*)&kvCachePaged}, {"peCachePaged", (Data*)&peCachePaged},
            {"output", (Data*)&output}
        }, {{"softmaxScale", softmaxScale}}, {{"kvLen", kvLen}});
    }

    // attentionType
    // 1: normal
    // 2: 不做mask

    void Attention(const Data &q, const Data &k, const Data &v, const Data &mask, Data &output,
                   int group, float scale, int attentionType) {
        int maskType = 0; // 0: 因果mask, 2: 不做mask
        if (attentionType == 2) {
            maskType = 2;
        }
        curExecutor->Run("Attention", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"mask", (Data*)&mask}, {"output", (Data*)&output}
        }, {{"scale", scale}}, {{"group", group}, {"maskType", maskType}});
    }

    void Conv1DPerChannel(const Data &input, Data &weight, Data &bias, int inputChannels, int outputChannels, 
            int kernel, int stride, int pad, Data &output) {
        curExecutor->Run("Conv1DPerChannel", {
                {"input", (Data*)&input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}
        }, {}, {{"inputChannels", inputChannels}, {"outputChannels", outputChannels}, {"kernel", kernel}, 
                {"stride", stride}, {"pad", pad}});
    }

    void CausalDepthwiseConv1DDecode(const Data &input, const Data &weight,
                                     Data &state, int kernel, bool silu,
                                     Data &output) {
        curExecutor->Run("CausalDepthwiseConv1DDecode", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"state", &state}, {"output", &output}
        }, {}, {{"kernel", kernel}, {"silu", silu ? 1 : 0}});
    }

    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output) {
        CausalDepthwiseConv1DPrefill(
            input, weight, state, kernel, silu,
            output, DataType::FLOAT32);
    }

    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output, DataType outputType) {
        curExecutor->Run("CausalDepthwiseConv1DPrefill", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"state", &state}, {"output", &output}
        }, {}, {{"kernel", kernel}, {"silu", silu ? 1 : 0},
                {"outputType", (int)outputType}});
    }

    void Conv2D(const Data &input, Data &weight, Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, Data &output) {
        curExecutor->Run("Conv2D", {
                {"input", (Data*)&input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}
        }, {}, {{"inputChannels", inputChannels}, {"outputChannels", outputChannels}, {"kernelH", kernelH}, {"kernelW", kernelW}, 
                {"strideH", strideH}, {"strideW", strideW}, {"padH", padH}, {"padW", padW}});
    }

    void Embedding(const Data &input, Data &weight, Data &output) {
        curExecutor->Run("Embedding", {
                {"input", (Data*)&input}, {"weight", &weight}, {"output", &output}
        }, {}, {});
    }

    void EmbeddingDirect(const Data &input, Data &weight, Data &output) {
        curExecutor->Run("EmbeddingDirect", {
                {"input", (Data*)&input}, {"weight", &weight}, {"output", &output}
        }, {}, {});
    }

    void RMSNorm(const Data &input, const Data &weight, float eps, Data &output) {
        curExecutor->Run("RMSNorm", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight}, {"output", &output}
        }, {{"eps", eps}}, {});
    }

    void RMSNormPart(const Data &input, const Data &weight, float eps, int start, int end, Data &output) {
        curExecutor->Run("RMSNormPart", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight}, {"output", &output}
        }, {{"eps", eps}}, {{"start", start}, {"end", end}});
    }

    void Qwen4GroupedRMSNorm(const Data &input, const Data &weight,
                             float eps, int groups, Data &output) {
        curExecutor->Run("Qwen4GroupedRMSNorm", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"output", &output}
        }, {{"eps", eps}}, {{"groups", groups}});
    }

    void Qwen4PLEGate(const Data &key, const Data &query,
                      const Data &value, int groups, Data &output) {
        curExecutor->Run("Qwen4PLEGate", {
                {"key", (Data*)&key}, {"query", (Data*)&query},
                {"value", (Data*)&value}, {"output", &output}
        }, {}, {{"groups", groups}});
    }

    void Qwen4PLECausalConv(const Data &normalized, const Data &gated,
                            const Data &weight, const Data &history,
                            int kernel, int dilation, Data &output,
                            Data &newHistory) {
        curExecutor->Run("Qwen4PLECausalConv", {
                {"input", (Data*)&normalized}, {"gated", (Data*)&gated},
                {"weight", (Data*)&weight}, {"history", (Data*)&history},
                {"output", &output}, {"newHistory", &newHistory}
        }, {}, {{"kernel", kernel}, {"dilation", dilation}});
    }

    void Qwen4HyperMix(const Data &normalized, const Data &mixLogits,
                       int groups, Data &output) {
        curExecutor->Run("Qwen4HyperMix", {
                {"input", (Data*)&normalized},
                {"mixLogits", (Data*)&mixLogits}, {"output", &output}
        }, {}, {{"groups", groups}});
    }

    void Qwen4HyperMixProjected(const Data &normalized,
                                const Data &lowRank, Data &upWeight,
                                int groups, Data &output) {
        curExecutor->Run("Qwen4HyperMix", {
                {"input", (Data*)&normalized},
                {"mixLogits", (Data*)&lowRank},
                {"weight", &upWeight}, {"output", &output}
        }, {}, {{"groups", groups}});
    }

    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection) {
        Qwen4HyperProject(
            normalized, downWeight, injectionWeight, groups,
            activated, injection, DataType::DATA_AUTO_NONE);
    }

    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection,
                           DataType outputType) {
        IntDict intParams = {{"groups", groups}};
        if (outputType != DataType::DATA_AUTO_NONE) {
            intParams["outputType"] = (int)outputType;
        }
        curExecutor->Run("Qwen4HyperProject", {
                {"input", (Data*)&normalized},
                {"downWeight", &downWeight},
                {"injectionWeight", &injectionWeight},
                {"output", &activated}, {"injection", &injection}
        }, {}, intParams);
    }

    void Qwen4HyperPrepare(const Data &lowRankProjection, int groups,
                           Data &activated) {
        curExecutor->Run("Qwen4HyperPrepare", {
                {"input", (Data*)&lowRankProjection},
                {"output", &activated}
        }, {}, {{"groups", groups}});
    }

    void Qwen4HyperInject(const Data &logits, int groups, Data &output) {
        curExecutor->Run("Qwen4HyperInject", {
                {"input", (Data*)&logits}, {"output", &output}
        }, {}, {{"groups", groups}});
    }

    void Qwen4HyperCombine(const Data &hyperInput, const Data &blockOutput,
                           const Data &injection, int groups, Data &output) {
        curExecutor->Run("Qwen4HyperCombine", {
                {"input", (Data*)&hyperInput},
                {"blockOutput", (Data*)&blockOutput},
                {"injection", (Data*)&injection}, {"output", &output}
        }, {}, {{"groups", groups}});
    }

    void Qwen4HyperCombineRMSNorm(
            const Data &hyperInput, const Data &blockOutput,
            const Data &injection, const Data &normWeight,
            float eps, int groups, Data &residual, Data &normalized) {
        Qwen4HyperCombineRMSNorm(
            hyperInput, blockOutput, injection, normWeight,
            eps, groups, residual, normalized, nullptr,
            DataType::FLOAT16);
    }

    void Qwen4HyperCombineRMSNorm(
            const Data &hyperInput, const Data &blockOutput,
            const Data &injection, const Data &normWeight,
            float eps, int groups, Data &residual, Data &normalized,
            Data *normalizedStorage, DataType normalizedStorageType) {
        DataDict datas = {
                {"input", (Data*)&hyperInput},
                {"blockOutput", (Data*)&blockOutput},
                {"injection", (Data*)&injection},
                {"weight", (Data*)&normWeight},
                {"output", &residual}, {"normalized", &normalized}
        };
        IntDict intParams = {{"groups", groups}};
        if (normalizedStorage != nullptr) {
            datas["normalizedStorage"] = normalizedStorage;
            intParams["normalizedStorageType"] =
                (int)normalizedStorageType;
        }
        curExecutor->Run("Qwen4HyperCombineRMSNorm", datas,
                         {{"eps", eps}}, intParams);
    }

    void Qwen4QSASelect(const Data &query, const Data &compressedKeys,
                        int keyLength, int heads, int headDim,
                        int tokenBudget, int compressRatio, Data &indices,
                        int queryStart) {
        curExecutor->Run("Qwen4QSASelect", {
                {"query", (Data*)&query},
                {"compressedKeys", (Data*)&compressedKeys},
                {"output", &indices}
        }, {}, {{"keyLength", keyLength}, {"heads", heads},
                {"headDim", headDim}, {"tokenBudget", tokenBudget},
                {"compressRatio", compressRatio},
                {"queryStart", queryStart}});
    }

    void Qwen4QSABuildMask(const Data &indices, const Data &reference,
                           int keyLength, Data &mask) {
        curExecutor->Run("Qwen4QSABuildMask", {
                {"indices", (Data*)&indices},
                {"reference", (Data*)&reference}, {"output", &mask}
        }, {}, {{"keyLength", keyLength}});
    }

    void Qwen4SparseAttention(const Data &query, const Data &key,
                              const Data &value, const Data &indices,
                              int group, float scale, Data &output) {
        curExecutor->Run("Qwen4SparseAttention", {
                {"query", (Data*)&query}, {"key", (Data*)&key},
                {"value", (Data*)&value}, {"indices", (Data*)&indices},
                {"output", &output}
        }, {{"scale", scale}}, {{"group", group}});
    }

    void GatedDeltaRuleDecode(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output) {
        curExecutor->Run("GatedDeltaRuleDecode", {
                {"input", (Data*)&qkv},
                {"alpha", (Data*)&alpha}, {"beta", (Data*)&beta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &output}
        }, {{"recurrentEps", recurrentEps}},
        {{"keyHeads", keyHeads}, {"valueHeads", valueHeads},
         {"keyDim", keyDim}, {"valueDim", valueDim}});
    }

    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput) {
        GatedDeltaRuleSequence(qkv, alpha, beta, aLog, dtBias, state, keyHeads, valueHeads,
                               keyDim, valueDim, recurrentEps, output, stateOutput, false);
    }

    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput, bool betaIsProbability) {
        DataDict datas = {
                {"input", (Data*)&qkv},
                {"alpha", (Data*)&alpha}, {"beta", (Data*)&beta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &output}
        };
        if (stateOutput != nullptr) {
            datas["stateOutput"] = stateOutput;
        }
        curExecutor->Run("GatedDeltaRuleSequence", datas,
        {{"recurrentEps", recurrentEps}},
        {{"keyHeads", keyHeads}, {"valueHeads", valueHeads},
         {"keyDim", keyDim}, {"valueDim", valueDim}, {"betaIsProbability", betaIsProbability}});
    }

    void Qwen4GatedDeltaRuleDecode(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output) {
        GatedDeltaRuleDecode(qkv, alpha, beta, aLog, dtBias, state,
                             keyHeads, valueHeads, keyDim, valueDim,
                             recurrentEps, output);
    }

    void KimiK3RMSNorm(const Data &input, const Data &weight, float eps,
                       Data &output) {
        curExecutor->Run("KimiK3RMSNorm", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"output", &output}
        }, {{"eps", eps}}, {});
    }

    void KimiK3CausalConv1D(const Data &input, const Data &weight,
                           int kernelSize, Data &output) {
        curExecutor->Run("KimiK3CausalConv1D", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"output", &output}
        }, {}, {{"kernelSize", kernelSize}});
    }

    void KimiK3CausalConv1D(const Data &input, const Data &weight,
                           int kernelSize, Data &cache, Data &output) {
        curExecutor->Run("KimiK3CausalConv1D", {
                {"input", (Data*)&input}, {"weight", (Data*)&weight},
                {"cache", &cache}, {"output", &output}
        }, {}, {{"kernelSize", kernelSize}});
    }

    void KimiK3UpdatePackedConvCache(
            const Data &q, const Data &k, const Data &v,
            int history, int tokens, Data &cache) {
        curExecutor->Run("KimiK3UpdatePackedConvCache", {
                {"q", (Data*)&q}, {"k", (Data*)&k},
                {"v", (Data*)&v}, {"cache", &cache}
        }, {}, {{"history", history}, {"tokens", tokens}});
    }

    void KimiK3L2Norm(const Data &input, float eps, Data &output) {
        curExecutor->Run("KimiK3L2Norm", {
                {"input", (Data*)&input}, {"output", &output}
        }, {{"eps", eps}}, {});
    }

    void KimiK3RecurrentKDA(
            const Data &q, const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            Data &state, Data &output, Data &decay, Data &beta) {
        curExecutor->Run("KimiK3RecurrentKDA", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"rawGate", (Data*)&rawGate}, {"rawBeta", (Data*)&rawBeta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &output},
                {"decay", &decay}, {"beta", &beta}
        }, {{"lowerBound", lowerBound}},
        {{"tokenLimit", -1}, {"stateOnly", 0}, {"outputAux", 1}});
    }

    void KimiK3RecurrentKDAOutputOnly(
            const Data &q, const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            Data &state, Data &output,
            bool normalizeQKInFp32,
            bool roundBetaToBfloat16) {
        Data unusedDecay, unusedBeta;
        curExecutor->Run("KimiK3RecurrentKDA", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"rawGate", (Data*)&rawGate},
                {"rawBeta", (Data*)&rawBeta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &output},
                {"decay", &unusedDecay}, {"beta", &unusedBeta}
        }, {{"lowerBound", lowerBound}},
        {{"tokenLimit", -1}, {"stateOnly", 0}, {"outputAux", 0},
         {"normalizeQKInFp32", normalizeQKInFp32 ? 1 : 0},
         {"roundBetaToBfloat16", roundBetaToBfloat16 ? 1 : 0}});
    }

    void KimiK3RecurrentKDAUpdateState(
            const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            int tokens, Data &state,
            bool normalizeKInFp32,
            bool roundBetaToBfloat16) {
        Data unusedOutput, unusedDecay, unusedBeta;
        curExecutor->Run("KimiK3RecurrentKDA", {
                // Query contributes only to the emitted attention output; the
                // recurrent state transition depends on K/V/gate/beta.  Reuse
                // K for the shape-only q slot in state-only mode.
                {"q", (Data*)&k}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"rawGate", (Data*)&rawGate},
                {"rawBeta", (Data*)&rawBeta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &unusedOutput},
                {"decay", &unusedDecay}, {"beta", &unusedBeta}
        }, {{"lowerBound", lowerBound}},
        {{"tokenLimit", tokens}, {"stateOnly", 1}, {"outputAux", 0},
         {"normalizeQKInFp32", normalizeKInFp32 ? 1 : 0},
         {"roundBetaToBfloat16", roundBetaToBfloat16 ? 1 : 0}});
    }

    void KimiK3RMSNormSigmoidGate(
            const Data &input, const Data &gate, const Data &weight,
            float eps, Data &output) {
        curExecutor->Run("KimiK3RMSNormSigmoidGate", {
                {"input", (Data*)&input}, {"gate", (Data*)&gate},
                {"weight", (Data*)&weight}, {"output", &output}
        }, {{"eps", eps}}, {});
    }

    void KimiK3AttnRes(
            const Data &prefixSum, const Data &blockResidual,
            const Data &projection, const Data &norm, float eps,
            Data &output) {
        curExecutor->Run("KimiK3AttnRes", {
                {"prefixSum", (Data*)&prefixSum},
                {"blockResidual", (Data*)&blockResidual},
                {"projection", (Data*)&projection},
                {"norm", (Data*)&norm}, {"output", &output}
        }, {{"eps", eps}}, {});
    }

    void KimiK3SiTUAndMul(
            const Data &gate, const Data &up, float beta,
            float linearBeta, Data &output) {
        curExecutor->Run("KimiK3SiTUAndMul", {
                {"gate", (Data*)&gate}, {"up", (Data*)&up},
                {"output", &output}
        }, {{"beta", beta}, {"linearBeta", linearBeta}}, {});
    }

    void KimiK3RoutedExperts(
            const Data &input, const Data &index, const Data &score,
            std::vector<Data*> &w1s, std::vector<Data*> &w2s,
            std::vector<Data*> &w3s, float beta, float linearBeta,
            Data &output) {
        AssertInFastLLM(w1s.size() == w2s.size() && w1s.size() == w3s.size(),
                        "KimiK3RoutedExperts weight table size mismatch.");
        curExecutor->Run("KimiK3RoutedExperts", {
                {"input", (Data*)&input}, {"index", (Data*)&index},
                {"score", (Data*)&score}, {"w1s", (Data*)w1s.data()},
                {"w2s", (Data*)w2s.data()}, {"w3s", (Data*)w3s.data()},
                {"output", &output}
        }, {{"beta", beta}, {"linearBeta", linearBeta}},
           {{"experts___batch", (int)w1s.size()},
            {"w1s___batch", (int)w1s.size()},
            {"w2s___batch", (int)w2s.size()},
            {"w3s___batch", (int)w3s.size()}});
    }

    void KimiK3CausalAttention(
            const Data &q, const Data &k, const Data &v,
            float scale, Data &output) {
        curExecutor->Run("KimiK3CausalAttention", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"output", &output}
        }, {{"scale", scale}}, {});
    }

    void LayerNorm(Data &input, Data &gamma, Data &beta, int axis, Data &output) {
        curExecutor->Run("LayerNorm", {
            {"input", &input}, {"gamma", &gamma}, {"beta", &beta}, {"output", &output}
        }, {}, {{"axis", axis}});
    }

    void Linear(Data &input, Data &weight, const Data &bias, Data &output, bool keepTpReplicated) {
        IntDict intParams;
        if (keepTpReplicated) {
            intParams["keepTpReplicated"] = 1;
        }
        curExecutor->Run("Linear", {
                {"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}
        }, {}, intParams);
    }

    void LinearAdd(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output) {
        curExecutor->Run("LinearAdd", 
            {{"input", (Data*)&input}, {"weight", (Data*)&weight}, {"bias", (Data*)&bias}, {"middle", (Data*)&middle}, {"output", (Data*)&output}}, 
        {}, {});
    }

    bool CanRunLinearAdd(const Data &input, const Data &weight, const Data &bias, const Data &output) {
        return curExecutor->CanRunOnFirstDevice("LinearAdd", {{"input", (Data*)&input}, {"weight", (Data*)&weight}, {"bias", (Data*)&bias}, {"output", (Data*)&output}}, {}, {});
    }

    void SwigluLinearAdd(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output) {
        curExecutor->Run("SwigluLinearAdd",
            {{"input", (Data*)&input}, {"weight", (Data*)&weight}, {"bias", (Data*)&bias}, {"middle", &middle}, {"output", &output}},
        {}, {});
    }

    bool CanRunSwigluLinearAdd(const Data &input, const Data &weight, const Data &bias, const Data &output) {
        return curExecutor->CanRunOnFirstDevice("SwigluLinearAdd", {{"input", (Data*)&input}, {"weight", (Data*)&weight}, {"bias", (Data*)&bias}, {"output", (Data*)&output}}, {}, {});
    }

    void LinearSwiglu(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output) {
        curExecutor->Run("LinearSwiglu", {
            {"input", (Data*)&input}, {"weight", (Data*)&weight}, {"bias", (Data*)&bias}, {"middle", (Data*)&middle}, {"output", (Data*)&output}
        }, {}, {});
    }

    bool CanRunLinearSwiglu(const Data &input, const Data &weight) {
        return curExecutor->CanRunOnFirstDevice("LinearSwiglu", {{"input", (Data*)&input}, {"weight", (Data*)&weight}}, {}, {});
    }

    bool CanRunLinearEx(LinearExType exType) {
        return curExecutor->CanRunOnFirstDevice("Linear", {}, {}, {{"exType", (int)exType}});
    }

    bool CanRunMLP() {
        return curExecutor->CanRunOnFirstDevice("MLP", {}, {}, {});
    }

    bool CanRunMergeAttention() {
        return curExecutor->CanRunOnFirstDevice("MergeAttention", {}, {}, {});
    }

    void LinearEx(Data &input, Data &weight, const Data &bias, Data &output, LinearExType exType) {
        curExecutor->Run("Linear", {
                {"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}
        }, {}, {{"exType", (int)exType}});
    }

    void MLP(Data &input, Data &weight0, const Data &bias0, Data &weight1, const Data &bias1, 
            Data &w1, Data &w2, Data &w3, Data &output) {
        curExecutor->Run("MLP", {
                {"input", &input}, 
                {"weight0", &weight0}, {"bias0", (Data*)&bias0}, 
                {"weight1", &weight1}, {"bias1", (Data*)&bias1}, 
                {"w1", &w1}, {"w2", &w2}, {"w3", &w3},
                {"output", &output}
        }, {}, {});
    }

    void MergeAttention(Data &input, Data &weight0, Data &bias0, Data &weight1, Data &bias1, 
        bool doQKNorm, Data &qNorm, Data &kNorm, float eps,
        Data &qkv, Data &q, Data &k, Data &v,
        int qNum, int kvNum, int headDim, int rotDim, float attentionScale,
        const Data &positionIds, Data &sinData, Data &cosData,
        std::vector <Data*> &keys, std::vector <Data*> &values, std::vector <Data*> &masks, 
        Data &output) {
        curExecutor->Run("MergeAttention", {
                {"input", &input}, 
                {"weight0", &weight0}, {"bias0", &bias0}, 
                {"weight1", &weight1}, {"bias1", &bias1}, 
                {"qNorm", &qNorm}, {"kNorm", &kNorm}, 
                {"qkv", &qkv}, {"q", &q}, {"k", &k}, {"v", &v}, 
                {"positionIds", (Data*)&positionIds},
                {"sinData", (Data*)&sinData},
                {"cosData", (Data*)&cosData},
                {"keys", (Data*)keys.data()}, {"values", (Data*)values.data()}, {"masks", (Data*)masks.data()},
                {"output", &output}
        }, {{"attentionScale", attentionScale}, {"eps", eps}}, 
        {{"doQKNorm", doQKNorm}, {"qNum", qNum}, {"kvNum",kvNum}, {"headDim", headDim}, {"rotDim", rotDim},
        {"keys___batch", (int)keys.size()}, {"values___batch", (int)values.size()}, {"masks___batch", (int)masks.size()}});
    }

    void Split(const Data &input, int axis, int start, int end, Data &output) {
        curExecutor->Run("Split", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"axis", axis}, {"start", start}, {"end", end}});
    }

    void Repeat(const Data &input, int axis, int repeatTimes, Data &output) {
        curExecutor->Run("Repeat", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"axis", axis}, {"repeatTimes", repeatTimes}});
    }

    void RepeatAddTo(Data &input0, const Data &input1, int axis,
                     int repeatTimes, float alpha) {
        curExecutor->Run("RepeatAddTo", {
                {"input0", &input0}, {"input1", (Data*)&input1}
        }, {{"alpha", alpha}},
        {{"axis", axis}, {"repeatTimes", repeatTimes}});
    }

    void Copy(const Data &input, Data &output) {
        curExecutor->Run("Copy", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void DeepSeekV4HcPre(const Data &input, Data &hcFn, Data &hcScale, Data &hcBase,
                         int hcMult, int sinkhornIters, float eps, float normEps,
                         Data &output, Data &post, Data &comb) {
        curExecutor->Run("DeepSeekV4HcPre", {
                {"input", (Data*)&input}, {"hcFn", &hcFn}, {"hcScale", &hcScale}, {"hcBase", &hcBase},
                {"output", &output}, {"post", &post}, {"comb", &comb}
        }, {{"eps", eps}, {"normEps", normEps}}, {{"hcMult", hcMult}, {"sinkhornIters", sinkhornIters}});
    }

    void DeepSeekV4HcPost(const Data &input, const Data &residual, const Data &post, const Data &comb, Data &output) {
        curExecutor->Run("DeepSeekV4HcPost", {
                {"input", (Data*)&input}, {"residual", (Data*)&residual},
                {"post", (Data*)&post}, {"comb", (Data*)&comb}, {"output", &output}
        }, {}, {});
    }

    void ScaleQRatory(Data &q, float eps, int ropeDim, float ropeBase, int startPos,
                      int originalSeqLen, float ropeFactor, int betaFast, int betaSlow) {
        curExecutor->Run("ScaleQRatory", {
                {"q", &q}
        }, {{"eps", eps}, {"ropeBase", ropeBase}, {"ropeFactor", ropeFactor}},
           {{"ropeDim", ropeDim}, {"startPos", startPos}, {"originalSeqLen", originalSeqLen},
            {"betaFast", betaFast}, {"betaSlow", betaSlow}});
    }

    void DeepSeekV4RotaryQuant(Data &x, int ropeDim, float ropeBase, int startPos,
                               int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                               int quantDim, int blockSize, int posStep) {
        curExecutor->Run("DeepSeekV4RotaryQuant", {
                {"input", &x}
        }, {{"ropeBase", ropeBase}, {"ropeFactor", ropeFactor}},
           {{"ropeDim", ropeDim}, {"startPos", startPos}, {"originalSeqLen", originalSeqLen},
            {"betaFast", betaFast}, {"betaSlow", betaSlow}, {"quantDim", quantDim},
            {"blockSize", blockSize}, {"posStep", posStep}});
    }

    void DeepSeekV4SparseAttention(const Data &q, const Data &kv, Data &attnSink,
                                   int windowSize, int ropeDim, float ropeBase,
                                   int startPos, float softmaxScale, Data &output,
                                   int compressRatio, int originalSeqLen,
                                   float ropeFactor, int betaFast, int betaSlow,
                                   int prefixLen,
                                   const Data *compressedTopK) {
        DataDict datas = {
                {"q", (Data*)&q}, {"kv", (Data*)&kv},
                {"attnSink", &attnSink}, {"output", &output}
        };
        if (compressedTopK != nullptr) {
            datas["compressedTopK"] = (Data*)compressedTopK;
        }
        curExecutor->Run("DeepSeekV4SparseAttention", datas,
           {{"ropeBase", ropeBase}, {"softmaxScale", softmaxScale},
            {"ropeFactor", ropeFactor}},
           {{"windowSize", windowSize}, {"ropeDim", ropeDim},
            {"startPos", startPos}, {"compressRatio", compressRatio},
            {"originalSeqLen", originalSeqLen}, {"betaFast", betaFast},
            {"betaSlow", betaSlow}, {"prefixLen", prefixLen}});
    }

    void DeepSeekV4SparseAttentionDecodeCached(
            const Data &q, const Data &windowKV, const Data &compressedKV,
            Data &attnSink, int windowSize, int startPos,
            int compressedCount, int ropeDim, float ropeBase,
            float softmaxScale, Data &output, int originalSeqLen,
            float ropeFactor, int betaFast, int betaSlow,
            const Data *compressedTopK) {
        DataDict datas = {
            {"q", (Data*)&q}, {"windowKV", (Data*)&windowKV},
            {"compressedKV", (Data*)&compressedKV},
            {"attnSink", &attnSink}, {"output", &output}
        };
        if (compressedTopK != nullptr) {
            datas["compressedTopK"] = (Data*)compressedTopK;
        }
        curExecutor->Run(
            "DeepSeekV4SparseAttentionDecodeCached", datas,
            {{"ropeBase", ropeBase}, {"softmaxScale", softmaxScale},
             {"ropeFactor", ropeFactor}},
            {{"windowSize", windowSize}, {"startPos", startPos},
             {"compressedCount", compressedCount}, {"ropeDim", ropeDim},
             {"originalSeqLen", originalSeqLen}, {"betaFast", betaFast},
             {"betaSlow", betaSlow}});
    }

    void DeepSeekV4IndexerTopK(const Data &q, const Data &weights,
                               const Data &compressedKV, int topK,
                               int compressRatio, int ropeDim, float ropeBase,
                               int startPos, int originalSeqLen,
                               float ropeFactor, int betaFast, int betaSlow,
                               Data &output) {
        curExecutor->Run("DeepSeekV4IndexerTopK", {
                {"q", (Data*)&q}, {"weights", (Data*)&weights},
                {"compressedKV", (Data*)&compressedKV}, {"output", &output}
        }, {{"ropeBase", ropeBase}, {"ropeFactor", ropeFactor}},
           {{"topK", topK}, {"compressRatio", compressRatio},
            {"ropeDim", ropeDim}, {"startPos", startPos},
            {"originalSeqLen", originalSeqLen}, {"betaFast", betaFast},
            {"betaSlow", betaSlow}});
    }

    void DeepSeekV4WoA(Data &o, Data &woA, int groups, int oRank, Data &output) {
        curExecutor->Run("DeepSeekV4WoA", {
                {"input", &o}, {"weight", &woA}, {"output", &output}
        }, {}, {{"groups", groups}, {"oRank", oRank}});
    }

    void DeepSeekV4BuildCompressedKVFromRaw(const Data &kv, const Data &score,
                                            Data &ape, Data &normWeight,
                                            int rawTokenBase, int rawLen,
                                            int blockStart, int blockCount,
                                            int compressRatio, int headDim,
                                            int ropeDim, float ropeBase,
                                            float ropeFactor, int betaFast,
                                            int betaSlow, int originalSeqLen,
                                            bool overlap, bool preferCudaOutput,
                                            Data &cache, bool indexer) {
        curExecutor->Run("DeepSeekV4BuildCompressedKVFromRaw", {
                {"kv", (Data*)&kv}, {"score", (Data*)&score},
                {"ape", &ape}, {"normWeight", &normWeight}, {"cache", &cache}
        }, {{"ropeBase", ropeBase}, {"ropeFactor", ropeFactor}},
           {{"rawTokenBase", rawTokenBase}, {"rawLen", rawLen},
            {"blockStart", blockStart}, {"blockCount", blockCount},
            {"compressRatio", compressRatio}, {"headDim", headDim},
            {"ropeDim", ropeDim}, {"betaFast", betaFast},
            {"betaSlow", betaSlow}, {"originalSeqLen", originalSeqLen},
            {"overlap", overlap ? 1 : 0},
            {"preferCudaOutput", preferCudaOutput ? 1 : 0},
            {"indexer", indexer ? 1 : 0}});
    }

    void Cat(const Data &input0, const Data &input1, int axis, Data &output) {
        curExecutor->Run("Cat", {
                {"input0", (Data*)&input0}, {"input1", (Data*)&input1}, {"output", &output}
        }, {}, {{"axis", axis}});
    }

    void Pad(const Data &input, int axis, int padSize, Data &output) {
        curExecutor->Run("Pad", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"axis", axis}, {"padSize", padSize}});
    }

    void CatDirect(Data &input0, const Data &input1, int axis) {
        curExecutor->Run("CatDirect", {
                {"input0", (Data*)&input0}, {"input1", (Data*)&input1}
        }, {}, {{"axis", axis}});
    }

    void MatMul(const Data &input0, const Data &input1, Data &output, float alpha, int group) {
        curExecutor->Run("MatMul", {
                {"input0", (Data*)&input0}, {"input1", (Data*)&input1}, {"output", &output}
        }, {{"alpha", alpha}}, {{"group", group}});
    }

    void MatMulTransB(const Data &input0, const Data &input1, Data &output, float alpha, int group) {
        curExecutor->Run("MatMulTransB", {
                {"input0", (Data*)&input0}, {"input1", (Data*)&input1}, {"output", &output}
        }, {{"alpha", alpha}}, {{"group", group}});
    }

    void Softmax(const Data &input, Data &output, int axis) {
        curExecutor->Run("SoftMax", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"axis", axis}});
    }

    void Normalize(const Data &input, Data &output, int axis) {
        curExecutor->Run("Normalize", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"axis", axis}});
    }

    void Silu(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Silu", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void TanH(const Data &input, Data &output) {
        curExecutor->Run("TanH", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Relu(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Relu", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Sigmoid(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Sigmoid", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void SigmoidMulTo(Data &input, const Data &gate) {
        curExecutor->Run("SigmoidMulTo", {
                {"input", &input}, {"gate", (Data*)&gate}
        }, {}, {});
    }

    void Exp(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Exp", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Gelu(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Gelu", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void GeluNew(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("GeluNew", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Geglu(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Geglu", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Swiglu(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("Swiglu", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void MambaSoftplus(const Data &input, Data &aLog, Data &dtBias, Data &output) {
        curExecutor->Run("MambaSoftplus", {
                {"input", (Data*)&input}, {"aLog", &aLog}, {"dtBias", &dtBias}, {"output", &output}
        }, {}, {});
    }

    void SigmoidMambaSoftplus(Data &sigmoidInputOutput, const Data &softplusInput, Data &aLog, Data &dtBias, Data &softplusOutput) {
        curExecutor->Run("SigmoidMambaSoftplus", {
                {"sigmoidInputOutput", &sigmoidInputOutput}, {"softplusInput", (Data*)&softplusInput},
                {"aLog", &aLog}, {"dtBias", &dtBias}, {"softplusOutput", &softplusOutput}
        }, {}, {});
    }

    void SwigluGptOss(const fastllm::Data &input, fastllm::Data &output) {
        curExecutor->Run("SwigluGptOss", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {});
    }

    void Mul(const fastllm::Data &input, float v, fastllm::Data &output) {
        curExecutor->Run("Mul", {
                {"input", (Data*)&input}, {"output", &output}
        }, {{"v", v}}, {});
    }

    void MulTo(Data &input0, const Data &input1) {
        curExecutor->Run("MulTo", {
                {"input0", &input0}, {"input1", (Data*)&input1}
        }, {}, {});
    }

    void CausalMask(Data &input, int base, float maskValue) {
        curExecutor->Run("CausalMask", {
                {"input", &input}
        }, {{"maskValue", maskValue}}, {{"base", base}});
    }

    void TransferAttn(Data &input) {
        curExecutor->Run("TransferAttn", {
                {"input", &input}
        }, {}, {});
    }

    void RecurrentGatedDeltaRule(Data &q, Data &k, Data &v, Data &g, Data &b, 
                                Data &last_recurrent_state, Data &core_attn_out, float qScale) {
        curExecutor->Run("RecurrentGatedDeltaRule", {
            {"q", &q}, {"k", &k}, {"v", &v}, {"g", &g}, {"b", &b}, 
            {"last_recurrent_state", &last_recurrent_state}, {"core_attn_out", &core_attn_out}
        }, {{"qScale", qScale}}, {});                 
    }

    void ChunkGatedDeltaRulePrefill(Data &q, Data &k, Data &v, Data &g,
                                Data &attn, Data &k_cumdecay,
                                Data &last_recurrent_state, Data &core_attn_out) {
        curExecutor->Run("ChunkGatedDeltaRulePrefill", {
            {"q", &q}, {"k", &k}, {"v", &v}, {"g", &g},
            {"attn", &attn}, {"k_cumdecay", &k_cumdecay},
            {"last_recurrent_state", &last_recurrent_state}, {"core_attn_out", &core_attn_out}
        }, {}, {});
    }

    void AddTo(Data &input0, const Data &input1, float alpha) {
        curExecutor->Run("AddTo", {
                {"input0", &input0}, {"input1", (Data*)&input1}
        }, {{"alpha", alpha}}, {});
    }

    void AttentionMask(Data &input, const Data &mask, float maskValue) {
        curExecutor->Run("AttentionMask", {
                {"input", &input}, {"mask", (Data*)&mask}
        }, {{"maskValue", maskValue}}, {});
    }

    void AttentionExtendedMask(Data &input, const Data &mask) {
        curExecutor->Run("AttentionExtendedMask", {
                {"input", &input}, {"mask", (Data*)&mask}
        }, {}, {});
    }

    void AlibiMask(Data &input, const Data &mask, float maskValue) {
        curExecutor->Run("AlibiMask", {
                {"input", &input}, {"mask", (Data*)&mask}
        }, {{"maskValue", maskValue}}, {});
    }

    void Permute(const Data &input, const std::vector<int> &axis, Data &output) {
        Data axisData = Data(DataType::INT32PARAM, {(int)axis.size()});
        axisData.Allocate();
        for (int i = 0; i < axisData.Count(0); i++) {
            ((int32_t*)axisData.cpuData)[i] = axis[i];
        }
        curExecutor->Run("Permute", {
                {"input", (Data*)&input}, {"axis", &axisData}, {"output", (Data*)&output}
        }, {}, {});
    }

    void PermuteSelf(const Data &input, const std::vector<int> &axis) {
        Data axisData = Data(DataType::INT32PARAM, {(int)axis.size()});
        axisData.Allocate();
        for (int i = 0; i < axisData.Count(0); i++) {
            ((int32_t*)axisData.cpuData)[i] = axis[i];
        }
        curExecutor->Run("PermuteSelf", {
                {"input", (Data*)&input}, {"axis", &axisData}
        }, {}, {});
    }

    void TopK(const Data &input, Data &output, int topk) {
        curExecutor->Run("TopK", {
                {"input", (Data*)&input}, {"output", &output}
        }, {}, {{"topk", topk}});
    };

    void SelectExpert(const Data &logits, Data &index, Data &score, int topk, bool needNorm, float routeScale, const Data *gateBias) {
        DataDict datas = {{"logits", (Data*)&logits}, {"index", &index}, {"score", &score}};
        if (gateBias != nullptr) {
            datas["gateBias"] = (Data*)gateBias;
        }
        curExecutor->Run("SelectExpert", datas, 
            {{"routeScale", routeScale}}, 
            {{"topk", topk}, {"needNorm", needNorm ? 1 : 0}});
    };

    void FusedSoftmaxSelectExpert(const Data &logits, Data &index, Data &score,
                                  int topk, bool needNorm, float routeScale,
                                  const Data *gateBias) {
        DataDict datas = {{"logits", (Data*)&logits},
                          {"index", &index}, {"score", &score}};
        if (gateBias != nullptr) {
            datas["gateBias"] = (Data*)gateBias;
        }
        curExecutor->Run("FusedSoftmaxSelectExpert", datas,
                         {{"routeScale", routeScale}},
                         {{"topk", topk},
                          {"needNorm", needNorm ? 1 : 0}});
    };

    void RotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim) {
        curExecutor->Run("RotatePosition2D", {
                {"input", &input}, {"positionIds", (Data*)&positionIds}, {"sin", &sinData}, {"cos", &cosData}
        }, {}, {{"rotaryDim", rotaryDim}});
    }

    void NearlyRotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim, int positionStride) {
        curExecutor->Run("NearlyRotatePosition2D", {
                {"input", &input}, {"positionIds", (Data*)&positionIds}, {"sin", &sinData}, {"cos", &cosData}
        }, {}, {{"rotaryDim", rotaryDim}, {"positionStride", positionStride}});
    }

    void LlamaRotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim) {
        curExecutor->Run("LlamaRotatePosition2D", {
                {"input", &input}, {"positionIds", (Data*)&positionIds}, {"sin", &sinData}, {"cos", &cosData}
        }, {}, {{"rotaryDim", rotaryDim}});
    }

    void LlamaRotatePosition2DPart(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim, int part) {
        curExecutor->Run("LlamaRotatePosition2DPart", {
                {"input", &input}, {"positionIds", (Data*)&positionIds}, {"sin", &sinData}, {"cos", &cosData}
        }, {}, {{"rotaryDim", rotaryDim}, {"part", part}});
    }

    void RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq) {
        curExecutor->Run("RopeEncoding", {
            {"input", &input}, {"positionIds", (Data*)&positionIds}
        }, {{"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}}, {{"rotaryDim", rotaryDim}, {"preciseFreq", preciseFreq}});
    }

    void Llama3RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta,
                            float factor, float originalMaxPosition,
                            float lowFreqFactor, float highFreqFactor) {
        curExecutor->Run("Llama3RopeEncoding", {
            {"input", &input}, {"positionIds", (Data*)&positionIds}
        }, {{"ropeTheta", ropeTheta}, {"factor", factor},
            {"originalMaxPosition", originalMaxPosition},
            {"lowFreqFactor", lowFreqFactor}, {"highFreqFactor", highFreqFactor}},
           {{"rotaryDim", rotaryDim}});
    }

    void YarnRopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta,
                          float factor, float originalMaxPosition,
                          float betaFast, float betaSlow, float attentionFactor) {
        AssertInFastLLM(rotaryDim > 0 && rotaryDim % 2 == 0,
                        "YaRN rotary_dim must be a positive even number.");
        AssertInFastLLM(ropeTheta > 0.0f && factor > 0.0f && originalMaxPosition > 0.0f &&
                        betaFast > 0.0f && betaSlow > 0.0f,
                        "YaRN theta, factor, original_max_position, beta_fast and beta_slow must be positive.");
        auto findCorrectionDim = [&](float rotations) {
            return (rotaryDim * std::log(originalMaxPosition /
                    (rotations * 2.0f * (float)M_PI))) /
                   (2.0f * std::log(ropeTheta));
        };
        float correctionLow = std::max(0.0f, std::floor(findCorrectionDim(betaFast)));
        float correctionHigh = std::min((float)rotaryDim - 1.0f,
                                        std::ceil(findCorrectionDim(betaSlow)));
        if (correctionLow == correctionHigh) {
            correctionHigh += 0.001f;
        }
        curExecutor->Run("YarnRopeEncoding", {
            {"input", &input}, {"positionIds", (Data*)&positionIds}
        }, {{"ropeTheta", ropeTheta}, {"factor", factor},
            {"attentionFactor", attentionFactor},
            {"correctionLow", correctionLow}, {"correctionHigh", correctionHigh}},
           {{"rotaryDim", rotaryDim}});
    }

    void Qwen35InterleavedRope(Data &input, const Data &positionIds, int rotaryDim,
                               int sectionT, int sectionH, int sectionW,
                               float ropeTheta, float ropeScale) {
        curExecutor->Run("Qwen35InterleavedRope", {
                {"input", &input}, {"positionIds", (Data*)&positionIds}
        }, {{"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}},
        {{"rotaryDim", rotaryDim}, {"sectionT", sectionT}, {"sectionH", sectionH}, {"sectionW", sectionW}});
    }

    void QKVRMSNormRope(Data &qkv, Data &qNormWeight, Data &kNormWeight,
                        const Data &positionIds, int q_heads, int k_heads, int head_dim,
                        int rotaryDim, float eps, float ropeTheta, float ropeScale) {
        curExecutor->Run("QKVRMSNormRope", {
                {"qkv", &qkv}, {"qNormWeight", &qNormWeight}, {"kNormWeight", &kNormWeight},
                {"positionIds", (Data*)&positionIds}
        }, {{"eps", eps}, {"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}},
           {{"q_heads", q_heads}, {"k_heads", k_heads}, {"head_dim", head_dim}, {"rotaryDim", rotaryDim}});
    }

    void QKVRMSNormRopeSplitAppendPagedCache(
        Data &qkv, Data &qNormWeight, Data &kNormWeight,
        const Data &positionIds,
        Data &qOutput,
        Data &pagedKCacheData, Data &pagedVCacheData,
        Data &insertIndexs, Data &insertPositions,
        int q_heads, int k_heads, int head_dim,
        int rotaryDim, float eps, float ropeTheta, float ropeScale,
        int pageLen, int batch, bool doQKNorm, Data *lastPageLens, const RopeConfig *ropeConfig) {
        DataDict datas = {
                {"qkv", &qkv}, {"qNormWeight", &qNormWeight}, {"kNormWeight", &kNormWeight},
                {"positionIds", (Data*)&positionIds},
                {"qOutput", &qOutput},
                {"pagedKCacheData", &pagedKCacheData}, {"pagedVCacheData", &pagedVCacheData},
                {"insertIndexs", &insertIndexs}, {"insertPositions", &insertPositions}
        };
        if (lastPageLens != nullptr) {
            datas["lastPageLens"] = lastPageLens;
        }
        FloatDict floats = {{"eps", eps}, {"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}};
        IntDict ints = {{"q_heads", q_heads}, {"k_heads", k_heads}, {"head_dim", head_dim}, {"rotaryDim", rotaryDim}, {"pageLen", pageLen}, {"batch", batch}, {"doQKNorm", (int)doQKNorm}};
        if (ropeConfig) ropeConfig->AddFusedParams(floats, ints);
        curExecutor->Run("QKVRMSNormRopeSplitAppendPagedCache", datas, floats, ints);
    }

    void Step3p5QKVRMSNormRopeSplitAppendPagedCache(
        Data &qkv, Data &qNormWeight, Data &kNormWeight,
        const Data &positionIds,
        Data &qOutput,
        Data &pagedKCacheData, Data &pagedVCacheData,
        Data &insertIndexs, Data &insertPositions,
        int q_heads, int k_heads, int head_dim,
        int rotaryDim, float eps, float ropeTheta,
        bool useLlama3, float llama3Factor,
        float llama3OriginalMaxPosition,
        float llama3LowFreqFactor,
        float llama3HighFreqFactor,
        int pageLen, int batch, Data *lastPageLens) {
        DataDict datas = {
                {"qkv", &qkv}, {"qNormWeight", &qNormWeight}, {"kNormWeight", &kNormWeight},
                {"positionIds", (Data*)&positionIds},
                {"qOutput", &qOutput},
                {"pagedKCacheData", &pagedKCacheData}, {"pagedVCacheData", &pagedVCacheData},
                {"insertIndexs", &insertIndexs}, {"insertPositions", &insertPositions}
        };
        if (lastPageLens != nullptr) {
            datas["lastPageLens"] = lastPageLens;
        }
        curExecutor->Run("Step3p5QKVRMSNormRopeSplitAppendPagedCache", datas,
            {{"eps", eps}, {"ropeTheta", ropeTheta}, {"ropeScale", 1.0f},
             {"llama3Factor", llama3Factor},
             {"llama3OriginalMaxPosition", llama3OriginalMaxPosition},
             {"llama3LowFreqFactor", llama3LowFreqFactor},
             {"llama3HighFreqFactor", llama3HighFreqFactor}},
            {{"q_heads", q_heads}, {"k_heads", k_heads}, {"head_dim", head_dim},
             {"rotaryDim", rotaryDim}, {"pageLen", pageLen}, {"batch", batch},
             {"doQKNorm", 1}, {"useLlama3", useLlama3 ? 1 : 0}});
    }

    void RepeatPenalty(Data &input, const Data &penalty, const Data &penaltyScale) {
        curExecutor->Run("RepeatPenalty", {
                {"input", &input}, {"penalty", (Data*)&penalty}, {"penaltyScale", (Data*)&penaltyScale}
        }, {}, {});
    }

    void ApplyLognAttn(Data &input, const Data &lognAttn, const Data &positionIds) {
        curExecutor->Run("ApplyLognAttn", {
            {"input", &input}, {"lognAttn", (Data *) &lognAttn}, {"positionIds", (Data *) &positionIds}
        }, {}, {});
    }

    void CumSumLastDim(Data &input) {
        curExecutor->Run("CumSumLastDim", {
            {"input", &input}
        }, {}, {});
    }

    void MakeDecayMask(Data &input, Data &output) {
        curExecutor->Run("MakeDecayMask", {
            {"input", &input}, {"output", &output}
        }, {}, {});
    }

    void ApplyChunkDecayByLastLogG(Data &input, const Data &g) {
        curExecutor->Run("ApplyChunkDecayByLastLogG", {
            {"input", &input}, {"g", (Data*)&g}
        }, {}, {});
    }

    void SplitBatch(const Data &input, int axis, int part, std::vector <Data*> &outputs) {
        curExecutor->Run("SplitBatch", {
                {"input", (Data*)&input}, {"output", (Data*)outputs.data()}
        }, {}, {{"axis", axis}, {"output___batch", part}});
    }

    void CatBatch(std::vector <Data*> &input, int axis, Data &outputs) {
        curExecutor->Run("CatBatch", {
                {"input", (Data*)input.data()}, {"output", (Data*)&outputs}
        }, {}, {{"axis", axis}, {"input___batch", (int)input.size()}});
    }

    void MulBatch(std::vector <Data*> &input, float v, std::vector <Data*> &output) {
        curExecutor->Run("MulBatch", {
                {"input", (Data*)input.data()}, {"output", (Data*)output.data()}
        }, {{"v", v}}, {{"input___batch", (int)input.size()}, {"output___batch", (int)output.size()}});
    }

    void MatMulBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, std::vector <Data*> &output, float alpha) {
        curExecutor->Run("MatMulBatch", {
                        {"input0", (Data*)input0.data()}, {"input1", (Data*)input1.data()}, {"output", (Data*)output.data()}
                         }, {{"alpha", alpha}},
                         {{"input0___batch", (int)input0.size()},
                          {"input1___batch", (int)input1.size()},
                          {"output___batch", (int)output.size()}});
    }

    void MatMulTransBBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, std::vector <Data*> &output, float alpha) {
        curExecutor->Run("MatMulTransBBatch", {
                {"input0", (Data*)input0.data()}, {"input1", (Data*)input1.data()}, {"output", (Data*)output.data()}
        }, {{"alpha", alpha}},
        {{"input0___batch", (int)input0.size()},
         {"input1___batch", (int)input1.size()},
         {"output___batch", (int)output.size()}});
    }

    void SoftmaxBatch(std::vector <Data*> &input, std::vector <Data*> &output, int axis) {
        curExecutor->Run("SoftMaxBatch", {
                {"input", (Data*)input.data()}, {"output", (Data*)output.data()}
        }, {}, {{"axis", axis}, {"input___batch", (int)input.size()}, {"output___batch", (int)output.size()}});
    }

    void CatDirectBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, int axis) {
        curExecutor->Run("CatDirectBatch", {
                {"input0", (Data*)input0.data()}, {"input1", (Data*)input1.data()}
        }, {}, {{"axis", axis}, {"input0___batch", (int)input0.size()}, {"input1___batch", (int)input1.size()}});
    }

    void AppendKVCacheBatch(std::vector <Data*> &caches, const Data &input) {
        curExecutor->Run("AppendKVCachebatch", {
                {"caches", (Data*)caches.data()}, {"input", (Data*)&input}
        }, {}, {{"caches___batch", (int)caches.size()}});
    }

    void AttentionBatch(std::vector <Data*> &q, std::vector <Data*> &k, std::vector <Data*> &v,
                        std::vector <Data*> &mask, std::vector <Data*> &output,
                        int group, float scale, int attentionType) {
        curExecutor->Run("AttentionBatch", {
                {"q", (Data*)q.data()}, {"k", (Data*)k.data()}, {"v", (Data*)v.data()},
                {"mask", (Data*)mask.data()}, {"output", (Data*)output.data()}
        },
        {{"scale", scale}},
        {
            {"group", group},
            {"q___batch", (int)q.size()}, {"k___batch", (int)k.size()}, {"v___batch", (int)v.size()},
            {"mask___batch", (int)mask.size()}, {"output___batch", (int)output.size()}
        });
    }

    static std::unordered_map<int, PagedCacheManager*> layerPagedCacheManagers;
    static std::mutex layerPagedCacheManagersMutex;

    PagedCacheManager* GetPagedCacheManager(int layerIndex) {
        std::lock_guard<std::mutex> guard(layerPagedCacheManagersMutex);
        auto it = layerPagedCacheManagers.find(layerIndex);
        if (it == layerPagedCacheManagers.end()) {
            return nullptr;
        }
        return it->second;
    }

    static bool IsMultiCudaShardedPagedCacheDesc(const Data &cacheData) {
#ifdef USE_CUDA
        return cacheData.dataDevice == DataDevice::CUDA &&
               cacheData.dataDeviceIds.size() > 1 &&
               cacheData.IsTensorParallelSharded();
#else
        return false;
#endif
    }

    PagedCacheManager* AllocatePagedCacheManager(int layerIndex, 
        PagedCacheManager::PagedCacheManagerType type, 
        const Data &cacheData, 
        int pageLen, 
        int maxPages) {
        int oriDevice = -1;
        int targetDevice = -1;
#ifdef USE_CUDA
        if (cacheData.dataDevice == DataDevice::CUDA && !cacheData.dataDeviceIds.empty()) {
            oriDevice = FastllmCudaGetDevice();
            targetDevice = cacheData.dataDeviceIds[0];
            if (oriDevice != targetDevice) {
                FastllmCudaSetDevice(targetDevice);
            }
        }
#endif
        if (pageLen <= 0) {
            pageLen = GetPageLen();
        }
        bool metadataOnlyMultiCudaRoot = IsMultiCudaShardedPagedCacheDesc(cacheData);
        {
            std::lock_guard<std::mutex> guard(layerPagedCacheManagersMutex);
            auto it = layerPagedCacheManagers.find(layerIndex);
            if (it != layerPagedCacheManagers.end()) {
                PagedCacheManager *manager = it->second;
#ifdef USE_CUDA
                if (targetDevice >= 0 && manager->cudaData != nullptr && !metadataOnlyMultiCudaRoot) {
                    int ptrDevice = GetPointerDeviceId(manager->cudaData);
                    if (ptrDevice >= 0 && ptrDevice != targetDevice) {
                        ((Data*)manager)->ToDevice(cacheData.dataDevice, cacheData.dataDeviceIds, false);
                    }
                }
                if (oriDevice >= 0 && oriDevice != targetDevice) {
                    FastllmCudaSetDevice(oriDevice);
                }
#endif
                return manager;
            }
        }

        // 创建新的 PagedCacheManager
        PagedCacheManager *manager = new PagedCacheManager();

        // 设置基本属性
        manager->type = type;

        // 从 cacheData 中提取信息
        // cacheData 的尺寸应该是 [numHeads, seqLen, headDim] 或类似的形状
        AssertInFastLLM(cacheData.dims.size() >= 2, 
            "AllocatePagedCacheManager: cacheData should have at least 2 dimensions.\n");
        int numHeads = cacheData.dims[0];
        int headDim = cacheData.dims.back();
        DataType dataType = cacheData.dataType;
        if (dataType == DataType::FP4_E2M1) {
            AssertInFastLLM(headDim == 128 || headDim == 256,
                            "FP4 KV cache requires head_dim 128 or 256.\n");
#ifdef USE_CUDA
            AssertInFastLLM(cacheData.dataDevice == DataDevice::CUDA,
                            "FP4 KV cache requires CUDA.\n");
#else
            ErrorInFastLLM("FP4 KV cache requires CUDA.\n");
#endif
        }

        // 设置 Data 的基本属性（PagedCacheManager 继承自 Data）
        ((Data*)manager)->dataType = dataType;
        ((Data*)manager)->UpdateUnitSize();

        // 根据设备类型设置默认 maxPages
        if (maxPages <= 0) {
            int globalMaxTokens = GetMaxTokens();
            if (globalMaxTokens > 0 && pageLen > 0) {
                maxPages = (globalMaxTokens + pageLen - 1) / pageLen;
            } else {
                maxPages = 300;
            }
        }

        // 初始化 pagedKVCacheData
        ((Data*)manager)->directMemory = true;
        ((Data*)manager)->ToDevice(cacheData.dataDevice, cacheData.dataDeviceIds, false);

        // Resize manager: [maxPages, pageLen, numHeads, headDim]
        ((Data*)manager)->Resize({maxPages, pageLen, numHeads, headDim});
        if (!metadataOnlyMultiCudaRoot) {
            ((Data*)manager)->Allocate();
        }

        // 初始化 pageLen 和 unusedPageIndex
        manager->pageLen = pageLen;
        manager->SetMaxPages(maxPages);

        // 记录到静态 map 中
        {
            std::lock_guard<std::mutex> guard(layerPagedCacheManagersMutex);
            auto it = layerPagedCacheManagers.find(layerIndex);
            if (it != layerPagedCacheManagers.end()) {
                PagedCacheManager *existing = it->second;
                manager->FreeSpace();
                delete manager;
#ifdef USE_CUDA
                if (oriDevice >= 0 && oriDevice != targetDevice) {
                    FastllmCudaSetDevice(oriDevice);
                }
#endif
                return existing;
            }
            layerPagedCacheManagers[layerIndex] = manager;
        }

#ifdef USE_CUDA
        if (oriDevice >= 0 && oriDevice != targetDevice) {
            FastllmCudaSetDevice(oriDevice);
        }
#endif

        return manager;
    }

    void ClearAllPagedCacheManagers() {
        std::lock_guard<std::mutex> guard(layerPagedCacheManagersMutex);
        for (auto &it : layerPagedCacheManagers) {
            it.second->FreeSpace();
            delete it.second;
        }
        layerPagedCacheManagers.clear();
    }

    void AppendPagedCache(PagedCacheManager &pagedCacheManager, Data &cache, const Data &input) {
        curExecutor->Run("AppendPagedCache", {
                {"pagedCacheManager", (Data*)&pagedCacheManager}, {"cache", &cache}, {"input", (Data*)&input}
        }, {}, {});
    }

    void GenerateAppendPagedCacheBatchParams(PagedCacheManager &pagedCacheManager,
        const std::vector<Data*> &pastKeys, int batch,
        Data &insertIndexs, Data &insertPositions) {
        curExecutor->Run("GenerateAppendPagedCacheBatchParams", {
            {"pagedCacheManager", (Data*)&pagedCacheManager},
            {"pastKeys", (Data*)pastKeys.data()},
            {"insertIndexs", &insertIndexs},
            {"insertPositions", &insertPositions}
        }, {}, {
            {"batch", batch},
            {"pastKeys___batch", (int)pastKeys.size()},
        });
    }

    // 将input中的数据插入到pagedCacheManager中, 用于decode，每个batch的seqlen都是1
    // pagedCacheManager: PagedCacheManager
    // currentCaches: batch个caches的列表，每个元素是一个Data*
    // input: 输入数据，维度为[batch, num_heads, head_dim]
    // insertIndexs: 是INT32PARAM，长度为(batch), 第i个询问的插入的page id为insertIndexs[i]
    // insertPositions: 是INT32PARAM，长度为(batch), 第i个询问的插入位置为insertPositions[i]
    void AppendPagedCacheBatch(PagedCacheManager &pagedCacheManager, const std::vector<Data*> &currentCaches, const Data &input, 
        Data &insertIndexs, Data &insertPositions) {
        curExecutor->Run("AppendPagedCacheBatch", {
            {"pagedCacheManager", (Data*)&pagedCacheManager},
            {"currentCaches", (Data*)currentCaches.data()},
            {"input", (Data*)&input},
            {"insertIndexs", &insertIndexs},
            {"insertPositions", &insertPositions}
        }, {}, {
            {"currentCaches___batch", (int)currentCaches.size()}
        });
    }

    void AttentionPaged(const Data &q, const Data &k, const Data &v, Data &output,
        int group, float scale, int attentionType, bool inited) {
        curExecutor->Run("AttentionPaged", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v}, {"output", &output}
        }, {{"scale", scale}}, {{"group", group}, {"attentionType", attentionType}, {"inited", (int)inited}});
    }

    // 这里一般都是Decode部分，q中所有batch的seqlen都是1
    // kCaches, vCaches: 总的PagedKVCache
    // qSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问位于q的[qSizes[i], qSizes[i+1])范围内
    // pageSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问缓存于pageIndexs[pageSizes[i] : pageSizes[i + 1]]
    // pageIndexs: 是INT32PARAM，长度为所有询问使用的pages数目之和
    // lastPageLens: 是INT32PARAM，长度为(batch), 第i个询问的最后一个page的长度为lastPageLens[i]
    void AttentionPagedBatch(const Data &q, const Data &kCaches, const Data &vCaches, 
        const Data &qSizes, const Data &pageSizes, const Data &pageIndexs, const Data &lastPageLens, 
        Data &output, int group, float scale, int attentionType, bool inited, bool sync) {
        curExecutor->Run("AttentionPagedBatch", {
            {"q", (Data*)&q}, {"kCaches", (Data*)&kCaches}, {"vCaches", (Data*)&vCaches}, {"output", &output},
            {"qSizes", (Data*)&qSizes}, {"pageSizes", (Data*)&pageSizes}, {"pageIndexs", (Data*)&pageIndexs}, {"lastPageLens", (Data*)&lastPageLens}
        }, {{"scale", scale}}, {{"group", group}, {"attentionType", attentionType}, {"inited", (int)inited}, {"sync", (int)sync}});
    }

    // 从batch个pastKey中生成AttentionPagedBatch所需要的qSizes, pageSizes, pageIndexs, lastPageLens
    // pastKeys: batch个pastKey的列表，每个元素是一个Data*
    // q: query数据，维度为[num_heads, batch, head_dim]
    // batch: 批量大小
    // qSizes, pageSizes, pageIndexs, lastPageLens: 输出的参数
    void GeneratePagedBatchParams(const Data &q, const std::vector<Data*> &pastKeys, 
        int batch, Data &qSizes, Data &pageSizes, Data &pageIndexs, Data &lastPageLens,
        const std::vector<int> &seqLens, bool lastPageLensOnDevice) {
        std::map<std::string, int> intParams = {
            {"batch", batch}, 
            {"pastKeys___batch", (int)pastKeys.size()},
            {"lastPageLensOnDevice", (int)lastPageLensOnDevice}
        };
        // 将 seqLens 编码到 intParams 中，供设备端实现使用
        intParams["seqLens___size"] = (int)seqLens.size();
        for (int i = 0; i < (int)seqLens.size(); i++) {
            intParams["seqLens___" + std::to_string(i)] = seqLens[i];
        }
        curExecutor->Run("GeneratePagedBatchParams", {
            {"q", (Data*)&q}, 
            {"pastKeys", (Data*)pastKeys.data()}, 
            {"qSizes", &qSizes}, 
            {"pageSizes", &pageSizes}, 
            {"pageIndexs", &pageIndexs}, 
            {"lastPageLens", &lastPageLens}
        }, {}, intParams);
    }

    void LoraLayer(Data &input, Data &weight, Data &loraA, Data &loraB, const Data &bias, Data &output, 
                   std::map <std::string, std::string> loraConfig) {
        float r = std::atof(loraConfig["r"].c_str());
        float lora_alpha = std::atof(loraConfig["lora_alpha"].c_str());
        bool fan_in_fan_out = loraConfig["fan_in_fan_out"] == "true";
        if (r > 0) {
            float scaling = lora_alpha / r;
            if (fan_in_fan_out) {
                Data weightTrans;
                Data result, loraAOut, loraBOut;
                Permute(weight, {1, 0}, weightTrans);
                Linear(input, weightTrans, bias, result);
                Linear(input, loraA, Data(), loraAOut);
                Linear(loraAOut, loraB, Data(), loraBOut);
                Mul(loraBOut, scaling, output);
                AddTo(output, result);  
            } else {
                Data result, loraAOut, loraBOut;
                Linear(input, weight, bias, result);
                Linear(input, loraA, Data(), loraAOut);
                Linear(loraAOut, loraB, Data(), loraBOut);
                Mul(loraBOut, scaling, output);
                AddTo(output, result);  
            }
        } else {
            if (fan_in_fan_out) {
                Data weightTrans;
                Permute(weight, {1, 0}, weightTrans);
                Linear(input, weightTrans, bias, output);
            } else {
                Linear(input, weight, bias, output);
            }
        }
    }

    void IA3Layer(Data &input, Data &weight, Data &ia3_l, Data &bias, Data &output,
                  std::map <std::string, std::string> ia3Config) {
        bool is_feedforward = ia3Config["if_feedforward"] == "true";
        bool fan_in_fan_out = ia3Config["fan_in_fan_out"] == "true";
        if (is_feedforward) {
            // IA3_L shape: (1, in_features)
            // output = linear(input * ia3_l)
            if (fan_in_fan_out) {
                Data weightTrans;
                Permute(weight, {1, 0}, weightTrans);
                MulTo(input, ia3_l);
                Linear(input, weightTrans, bias, output);
            } else {
                MulTo(input, ia3_l);
                Linear(input, weight, bias, output);
            }
        } else {
            // IA3_L shape: (out_features, 1)
            // output = linear(input) * ia3_l
            if (fan_in_fan_out) {
                Data weightTrans;
                Permute(weight, {1, 0}, weightTrans);
                Linear(input, weightTrans, bias, output);
                MulTo(output, ia3_l);
            } else {
                Linear(input, weight, bias, output);
                MulTo(output, ia3_l);
            }
        }
    }

    void *GetExecutor() {
        return (void*)curExecutor;
    }

    void SetCurrentThreadExecutor(void *executor) {
        curExecutor = executor == nullptr ? &defaultExecutor : (Executor*)executor;
    }

    bool HasDeviceType(const std::string &deviceType) {
        return curExecutor->HasDevice(deviceType);
    }

    void ClearProfiler() {
        curExecutor->ClearProfiler();
    }

    void PrintProfiler() {
        curExecutor->PrintProfiler();
    }

    std::string SelectDeviceFromMap(const std::map <std::string, int> &deviceMap, int current, int total) {
        if (deviceMap.size() == 0 || total <= 0) {
            return "";
        }
        int sum = 0, cur = 0;
        for (auto &it : deviceMap) {
            sum += it.second;
        }
        std::string curDevice = deviceMap.begin()->first;
        for (auto &it : deviceMap) {
            cur += it.second;
            // current / total <= cur / sum
            if (current * sum <= cur * total) {
                curDevice = it.first;
                break;
            }
        }
        return curDevice;
    }

    void ApplyDeviceMap(const std::map <std::string, int> &deviceMap, int current, int total) {
        std::string curDevice = SelectDeviceFromMap(deviceMap, current, total);
        if (curDevice.empty()) {
            return;
        }
        curExecutor->SetFirstDevice(curDevice);
    }

    void SetDeviceMap(const std::map <std::string, int> &deviceMap) {
        defaultDeviceMap = deviceMap;
    }

    std::map <std::string, int> GetDeviceMap() {
        return defaultDeviceMap;
    }

    void SetMoeDeviceMap(const std::map <std::string, int> &deviceMap) {
        defaultMoeDeviceMap = deviceMap;
    }

    std::map <std::string, int> GetMoeDeviceMap() {
        return defaultMoeDeviceMap;
    }

    void SetLayeredMoeDeviceMap(const std::map <std::string, int> &deviceMap) {
        defaultLayeredMoeDeviceMap = deviceMap;
    }

    std::map <std::string, int> GetLayeredMoeDeviceMap() {
        return defaultLayeredMoeDeviceMap;
    }

    void SetMoeDeviceLayers(int layers) {
        defaultMoeDeviceLayers = layers;
    }

    int GetMoeDeviceLayers() {
        return defaultMoeDeviceLayers;
    }

    void SetNgramDevice(const std::string &device) {
        std::string normalized = device;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        AssertInFastLLM(normalized == "cpu" || normalized == "disk" || normalized == "cuda",
                        "ngram device should be cpu, disk or cuda.\n");
        defaultNgramDevice = normalized;
    }

    std::string GetNgramDevice() {
        return defaultNgramDevice;
    }

    void PagedCacheManager::SetMaxPages(int maxPages) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        if (!this->pendingRecycleTickets.empty()) {
            throw std::runtime_error("PagedCacheManager::SetMaxPages: recycle still pending");
        }
        const auto preservedQuarantine = this->quarantinedRecyclePages;
        const auto preservedFailures = this->failedRecycleTickets;
        const auto preservedFailureSerials = this->failedRecycleSerials;
        this->maxPages = maxPages;
        this->deferredRecycleEnabled = false;
        this->recycleReservePage = -1;
        this->pendingRecycleTickets.clear();
        this->pendingRecyclePages.clear();
        this->quarantinedRecyclePages.clear();
        this->failedRecycleTickets.clear();
        this->freePages.clear();
        this->triePages.clear();
        this->freePagesSet.clear();
        this->triePagesSet.clear();
        this->evictableLeaves.clear();
        this->unrestorableLeaves.clear();
        this->prefixCheckpoints.clear();
        this->requirePrefixCheckpoints = false;
        this->sharedPageCount = 0;
        this->pressureEvictedPages = 0;
        this->freePages.reserve(maxPages);
        this->freePagesSet.reserve(maxPages);
        for (int i = 0; i < maxPages; i++) {
            this->freePages.push_back(i);
            this->freePagesSet.insert(i);
        }
        this->pageTimestamp.assign(maxPages, 0);
        this->pageRefCount.assign(maxPages, 0);
        this->currentTimestamp = 0;
        this->recordProducerEvent.reset();
        this->pageToTrieNode.clear();
        for (int page : preservedQuarantine) {
            if (page >= 0 && page < maxPages) {
                this->quarantinedRecyclePages.insert(page);
                this->freePagesSet.erase(page);
                this->freePages.erase(std::remove(this->freePages.begin(),
                                                  this->freePages.end(), page),
                                      this->freePages.end());
            }
        }
        for (const auto &entry : preservedFailures) {
            if (entry.second && entry.second->pageIndex >= 0 &&
                entry.second->pageIndex < maxPages) {
                this->failedRecycleTickets.emplace(entry.first, entry.second);
                this->failedRecycleSerials.insert(entry.first);
            }
        }
        for (uint64_t serial : preservedFailureSerials) {
            this->failedRecycleSerials.insert(serial);
        }
        if (this->trieRoot) {
            // 简单起见，不递归删除旧树节点（在生命周期内 SetMaxPages 通常只调用一次）
        }
        this->trieRoot = new CacheTrieNode();
        // 【一本账·淘汰世代】整池重置 = 全部前缀一次性消失
        this->evictionEpoch++;
    }

    void PagedCacheManager::UpdateEvictableLeaf(CacheTrieNode *node) {
        if (!node || node->pageId < 0 || node->pageId >= this->maxPages) return;
        if (node->evictable) {
            evictableLeaves.erase({node->lastAccess, node->pageId});
            unrestorableLeaves.erase({node->lastAccess, node->pageId});
        }
        node->evictable = pageRefCount[node->pageId] == 0 && !node->HasChildren() &&
                          !pendingRecyclePages.count(node->pageId) &&
                          !quarantinedRecyclePages.count(node->pageId) &&
                          recycleReservePage != node->pageId;
        if (node->evictable) {
            evictableLeaves.insert({node->lastAccess, node->pageId});
            if (requirePrefixCheckpoints && !prefixCheckpoints.count(node->pageId))
                unrestorableLeaves.insert({node->lastAccess, node->pageId});
        }
    }

    void PagedCacheManager::TouchTrieNode(CacheTrieNode *node, long long access) {
        if (!node) return;
        // Matching changes recency, not references or trie topology. Internal
        // nodes need no leaf-set work; retain the allocation for an actual leaf.
        if (node->evictable) {
            auto unrestorable = unrestorableLeaves.extract({node->lastAccess, node->pageId});
            if (!unrestorable.empty()) {
                unrestorable.value().first = access;
                unrestorableLeaves.insert(std::move(unrestorable));
            }
            auto entry = evictableLeaves.extract({node->lastAccess, node->pageId});
            if (!entry.empty()) {
                entry.value().first = access;
                evictableLeaves.insert(std::move(entry));
            }
        }
        node->lastAccess = access;
    }

    void PagedCacheManager::RemoveTriePage(int pageIndex) {
        if (!this->triePagesSet.erase(pageIndex)) return;
        for (int i = (int)this->triePages.size() - 1; i >= 0; --i) {
            if (this->triePages[i] == pageIndex) {
                this->triePages[i] = this->triePages.back();
                this->triePages.pop_back();
                break;
            }
        }
    }

    void PagedCacheManager::EnableDeferredRecycle() {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        if (this->deferredRecycleEnabled) return;

        this->deferredRecycleEnabled = true;
        if (this->recycleReservePage < 0 && !this->freePages.empty()) {
            this->recycleReservePage = this->freePages.back();
            this->freePages.pop_back();
            this->freePagesSet.erase(this->recycleReservePage);
            this->pageRefCount[this->recycleReservePage] = 0;
        }
    }

    void PagedCacheManager::DisableDeferredRecycle() {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        this->deferredRecycleEnabled = false;
        // A migration ticket may still be in flight.  It owns its victim
        // page until CompleteRecyclePage; only the unused replacement reserve
        // can safely return to the ordinary free pool here.
        if (this->recycleReservePage >= 0) {
            const int reserve = this->recycleReservePage;
            this->recycleReservePage = -1;
            if (!this->pendingRecyclePages.count(reserve) &&
                !this->quarantinedRecyclePages.count(reserve) &&
                this->freePagesSet.insert(reserve).second) {
                this->freePages.push_back(reserve);
            }
        }
    }

    void PagedCacheManager::CompleteRecyclePage(
            const std::shared_ptr<RecycleTicket> &ticket, bool success,
            const char *failureReason) {
        if (!ticket) return;
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);

        auto it = this->pendingRecycleTickets.find(ticket->serial);
        if (it == this->pendingRecycleTickets.end() ||
            it->second.ticket != ticket || it->second.pageIndex != ticket->pageIndex ||
            it->second.pageHash != ticket->pageHash ||
            ticket->pageIndex < 0 || ticket->pageIndex >= this->maxPages) {
            // Completion is deliberately idempotent. A stale/duplicate ticket
            // must never alter a page that has since been reused. Failed
            // tickets remain terminally recorded so a second completion cannot
            // accidentally make their quarantined page allocatable.
            return;
        }
        const int pageIndex = ticket->pageIndex;
        this->pendingRecycleTickets.erase(it);
        this->pendingRecyclePages.erase(pageIndex);

        // The victim's refcount is the migration lease installed by
        // GetUnusedPageIndex.  It must be released only after the host owner
        // has acknowledged the D2H transfer.
        if (!success) {
            this->pageRefCount[pageIndex] = 1;
            this->quarantinedRecyclePages.insert(pageIndex);
            this->failedRecycleSerials.insert(ticket->serial);
            ticket->terminal = true;
            ticket->success = false;
            ticket->failureReason = failureReason == nullptr ?
                "recycle_failed" : failureReason;
            this->failedRecycleTickets[ticket->serial] = ticket;
            std::fprintf(stderr,
                         "[PrefixCache] recycle-quarantine: serial=%llu page=%d ref=1 "
                         "reason=%s.\n",
                         (unsigned long long)ticket->serial, pageIndex,
                         ticket->failureReason.c_str());
            return;
        }

        this->pageRefCount[pageIndex] = 0;
        ticket->terminal = true;
        ticket->success = true;
        ticket->failureReason.clear();

        if (this->deferredRecycleEnabled && this->recycleReservePage < 0) {
            this->recycleReservePage = pageIndex;
            return;
        }
        if (this->freePagesSet.insert(pageIndex).second) {
            this->freePages.push_back(pageIndex);
        }
    }

    // 从 Trie 中移除一个叶子节点，断开父子关系并清理映射
    static void RemoveTrieLeaf(CacheTrieNode *node, int pageIndex,
                               std::unordered_map<int, CacheTrieNode*> &pageToTrieNode) {
        if (node->parent) {
            node->parent->children.erase(node->edgeHash);
        }
        pageToTrieNode.erase(pageIndex);
        delete node;
    }

    bool PagedCacheManager::PrepareFreePages(
            int count, const RecycleRequestIdentity &identity) {
        if (count <= 0) return true;
        std::vector<std::tuple<int, uint64_t, std::shared_ptr<RecycleTicket> > > callbacks;
        std::function<void(int, uint64_t, const std::shared_ptr<RecycleTicket>&)> callback;
        {
            std::lock_guard<std::mutex> guard(this->pageIndexLocker);
            const bool deferredProtocol = this->deferredRecycleEnabled;
            if (!deferredProtocol) {
                return this->FreePageCount() >= count;
            }
            auto ready = [&]() {
                return (int)this->freePages.size();
            };
            if (ready() >= count) return true;
            if (!this->onRecyclePage) return false;
            callback = this->onRecyclePage;

            // An outstanding ticket is a possible future free page, but it is
            // not allocatable until its host owner acknowledges the transfer.
            // Account for both already-pending tickets and tickets dispatched
            // by this call so one preflight does not evict the whole trie when
            // only a small number of pages is missing.
            int inFlight = (int)this->pendingRecycleTickets.size();
            while (ready() + inFlight < count) {
                int victim = -1;
                bool victimIsLeaf = false;
                for (int i = 0; i < (int)this->triePages.size(); ++i) {
                    const int candidate = this->triePages[i];
                    if (candidate < 0 || candidate >= this->maxPages ||
                        this->pageRefCount[candidate] != 0 ||
                        !this->triePagesSet.count(candidate) ||
                        this->pendingRecyclePages.count(candidate) ||
                        this->quarantinedRecyclePages.count(candidate)) continue;
                    auto found = this->pageToTrieNode.find(candidate);
                    if (found == this->pageToTrieNode.end()) continue;
                    const bool leaf = found->second->children.empty();
                    if (victim < 0 || (leaf && !victimIsLeaf) ||
                        (leaf == victimIsLeaf &&
                         this->pageTimestamp[candidate] <
                         this->pageTimestamp[this->triePages[victim]])) {
                        victim = i;
                        victimIsLeaf = leaf;
                    }
                }
                if (victim < 0) break;
                const int pageIndex = this->triePages[victim];
                auto found = this->pageToTrieNode.find(pageIndex);
                if (found == this->pageToTrieNode.end()) break;
                CacheTrieNode *node = found->second;
                auto ticket = std::make_shared<RecycleTicket>();
                ticket->pageIndex = pageIndex;
                ticket->pageHash = node->pageHash;
                ticket->parentHash = node->parent == nullptr ? 0 : node->parent->pageHash;
                ticket->extraKey = node->extraKey;
                ticket->generation = (uint64_t)this->pageTimestamp[pageIndex];
                ticket->producerEvent = node->producerEvent;
                uint64_t pageOrdinal = 0;
                for (CacheTrieNode *cursor = node; cursor != nullptr && cursor->parent != nullptr;
                     cursor = cursor->parent) ++pageOrdinal;
                ticket->pageOrdinal = pageOrdinal == 0 ? 0 : pageOrdinal - 1;
                ticket->serial = ++this->nextRecycleSerial;
                ticket->requestIdentity = identity;
                PendingRecycle pending;
                pending.ticket = ticket;
                pending.pageIndex = pageIndex;
                pending.pageHash = ticket->pageHash;
                this->pendingRecycleTickets.emplace(ticket->serial, pending);
                this->pendingRecyclePages.insert(pageIndex);
                this->triePages[victim] = this->triePages.back();
                this->triePages.pop_back();
                this->triePagesSet.erase(pageIndex);
                if (node->evictable) {
                    evictableLeaves.erase({node->lastAccess, pageIndex});
                    unrestorableLeaves.erase({node->lastAccess, pageIndex});
                    node->evictable = false;
                }
                prefixCheckpoints.erase(pageIndex);
                CacheTrieNode *parent = node->parent;
                if (node->children.empty()) {
                    RemoveTrieLeaf(node, pageIndex, this->pageToTrieNode);
                    UpdateEvictableLeaf(parent);
                } else {
                    node->pageId = -1;
                    this->pageToTrieNode.erase(found);
                }
                ++this->pressureEvictedPages;
                ++this->evictionEpoch;
                this->pageRefCount[pageIndex] = 1; // migration lease
                callbacks.emplace_back(pageIndex, ticket->pageHash, std::move(ticket));
                ++inFlight;
            }
        }
        for (auto &entry : callbacks) {
            const auto &ticket = std::get<2>(entry);
            try {
                callback(std::get<0>(entry), std::get<1>(entry), ticket);
            } catch (...) {
                this->CompleteRecyclePage(ticket, false, "recycle_callback_threw");
            }
        }
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        return this->ReadyFreePageCount() >= count;
    }

    bool PagedCacheManager::DeferredRecycleCapacityUnavailable(int count) {
        if (count <= 0) return false;
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        if (!this->deferredRecycleEnabled ||
            (int)this->freePages.size() >= count ||
            !this->pendingRecycleTickets.empty()) return false;
        for (int candidate : this->triePages) {
            if (candidate < 0 || candidate >= this->maxPages ||
                this->pageRefCount[candidate] != 0 ||
                !this->triePagesSet.count(candidate) ||
                this->pendingRecyclePages.count(candidate) ||
                this->quarantinedRecyclePages.count(candidate)) continue;
            if (this->pageToTrieNode.find(candidate) != this->pageToTrieNode.end())
                return false;
        }
        std::fprintf(stderr,
                     "[PrefixCache] capacity_unavailable: deferred recycle has no eligible replacement "
                     "page requested=%d free=%zu pending=%zu trie=%zu quarantined=%zu.\n",
                     count, this->freePages.size(), this->pendingRecycleTickets.size(),
                     this->triePages.size(), this->quarantinedRecyclePages.size());
        return true;
    }

    // 递归删除 Trie 子树中所有节点，将其关联的页面迁移回 freePages
    void PagedCacheManager::EvictTrieSubtree(CacheTrieNode *node) {
        // 【一本账·淘汰世代】子树里每个带页的节点都让一段前缀消失
        if (node != nullptr && node->pageId >= 0) this->evictionEpoch++;
        // 先递归处理所有子节点
        for (auto &kv : node->children) {
            EvictTrieSubtree(kv.second);
        }
        int pid = node->pageId;
        if (pid >= 0) {
            if (node->evictable) {
                evictableLeaves.erase({node->lastAccess, pid});
                unrestorableLeaves.erase({node->lastAccess, pid});
                node->evictable = false;
            }
            prefixCheckpoints.erase(pid);
            this->pageToTrieNode.erase(pid);
            RemoveTriePage(pid);
            this->pageTimestamp[pid] = ++this->currentTimestamp;
            if (this->pageRefCount[pid] == 0 &&
                !this->pendingRecyclePages.count(pid) &&
                !this->quarantinedRecyclePages.count(pid) &&
                this->recycleReservePage != pid &&
                this->freePagesSet.insert(pid).second) {
                this->freePages.push_back(pid);
            }
        }
        delete node;
    }

    static void FastllmDiagSortFreePages(std::vector<int> &freePages);

    void PagedCacheManager::PrepareFreePagesLocked(int count) {
        while ((int)freePages.size() < count) {
            if (triePages.empty())
                ErrorInFastLLM("PagedCacheManager: no unused page available.\n");
            CacheTrieNode *node = nullptr;
            if (!unrestorableLeaves.empty()) {
                node = FindTrieNodeLocked(unrestorableLeaves.begin()->second);
            } else if (!evictableLeaves.empty()) {
                node = FindTrieNodeLocked(evictableLeaves.begin()->second);
            } else {
                break;
            }
            if (!node) break;
            CacheTrieNode *parent = node->parent;
            if (parent) parent->EraseChild(node->edgeHash);
            const size_t cachedBefore = triePages.size();
            EvictTrieSubtree(node);
            pressureEvictedPages += cachedBefore - triePages.size();
            UpdateEvictableLeaf(parent);
        }
    }

    int PagedCacheManager::GetUnusedPageIndex(
            bool pick, bool onlyFree, const RecycleRequestIdentity &identity) {
        // KVPAIR: paired K/V allocation (see fastllm.h); -1 means "use the single-manager path below".
        if (pick && !onlyFree && this->pairPartner != nullptr) {
            const int paired = this->PairAllocate();
            if (paired >= 0) return paired;
        }
        std::unique_lock<std::mutex> guard(this->pageIndexLocker);
        // Background prefetch may use spare pages but must never evict the
        // primary GPU cache. Admission and reservation are atomic here.
        if (onlyFree && this->freePages.empty()) return -1;
        const bool deferredProtocol = this->deferredRecycleEnabled;

        // 尝试将 triePages 中已不在 Trie 中的 stale 条目迁移到 freePages
        while (this->freePages.empty() && !this->triePages.empty()) {
            int candidate = this->triePages.back();
            auto it = this->pageToTrieNode.find(candidate);
            if (it == this->pageToTrieNode.end() &&
                !this->pendingRecyclePages.count(candidate) &&
                !this->quarantinedRecyclePages.count(candidate)) {
                // 页面已不在 Trie 中，迁移到 freePages
                this->triePages.pop_back();
                this->triePagesSet.erase(candidate);
                this->freePages.push_back(candidate);
                this->freePagesSet.insert(candidate);
            } else {
                break;
            }
        }

        // The deferred-recycle reserve is a replacement page for the next
        // victim migration.  It must never be consumed as an ordinary free
        // page: doing so leaves no destination for the following recycle and
        // makes the real allocator fail before invoking onRecyclePage.
        // Keep it protected; if there is no eligible victim, report bounded
        // capacity failure rather than violating the migration contract.
        if (this->freePages.empty() && this->triePages.empty()) {
            if (deferredProtocol) {
                throw std::runtime_error(
                    "capacity_unavailable: paged recycle has no replacement page");
            }
            ErrorInFastLLM("PagedCacheManager::GetUnusedPageIndex: no page can be use.\n");
        }

        if (!this->freePages.empty()) {
            FastllmDiagSortFreePages(this->freePages);
            const int pageIndex = this->freePages.back();
            if (pick) {
                this->freePages.pop_back();
                this->freePagesSet.erase(pageIndex);
                this->pageRefCount[pageIndex] = 1;
                // A-3/S5 入库章：页从池里交出去的那一刻就盖唯一递增号。
                // 检查点导出要求每页 pageTimestamp != 0
                //（qwen3_5_persistent.inc:2315-2318），否则整份检查点被丢弃
                //（"capture skipped: ssd_page_generation_missing"）。
                // 发布时 RecordPage 用新 ts 同时刷新 pageTimestamp 与 node->timestamp
                //（fastllm.cpp:6709-6723），"页号==节点号"的既有不变量不变。
                this->pageTimestamp[pageIndex] = ++this->currentTimestamp;
            }
            return pageIndex;
        } else {
            // Reuse the existing trie and timestamps: reclaim the least
            // recently used eligible leaf (SGLang radix-cache LRU). A read
            // lease or in-flight backup must never become an eviction victim.
            int victim = -1;
            bool victimIsLeaf = false;
            for (int i = 0; i < (int)this->triePages.size(); ++i) {
                const int candidate = this->triePages[i];
                if (candidate < 0 || candidate >= this->maxPages ||
                    this->pageRefCount[candidate] != 0 ||
                    !this->triePagesSet.count(candidate) ||
                    this->pendingRecyclePages.count(candidate) ||
                    this->quarantinedRecyclePages.count(candidate)) continue;
                auto found = this->pageToTrieNode.find(candidate);
                if (deferredProtocol && found == this->pageToTrieNode.end()) continue;
                const bool leaf = found == this->pageToTrieNode.end() ||
                                  found->second->children.empty();
                if (victim == -1 || (leaf && !victimIsLeaf) ||
                    (leaf == victimIsLeaf && this->pageTimestamp[candidate] <
                                             this->pageTimestamp[this->triePages[victim]])) {
                    victim = i;
                    victimIsLeaf = leaf;
                }
            }
            if (victim == -1) {
                if (deferredProtocol) {
                    throw std::runtime_error(
                        "capacity_unavailable: paged recycle has no replacement page");
                }
                ErrorInFastLLM("PagedCacheManager::GetUnusedPageIndex: all pages are pinned.\n");
            }
            const int pageIndex = this->triePages[victim];
            if (!pick) return pageIndex;
            auto found = this->pageToTrieNode.find(pageIndex);
            if (found != this->pageToTrieNode.end() && deferredProtocol) {
                if (!this->onRecyclePage) {
                    throw std::runtime_error(
                        "capacity_unavailable: deferred recycle callback is unavailable");
                }
                // A victim cannot be removed until a replacement page is
                // already reserved.  Preflight callers use PrepareFreePages;
                // never evict a GPU page and then discover there is nowhere
                // for its request to go.
                if (this->recycleReservePage < 0) {
                    throw std::runtime_error(
                        "capacity_unavailable: deferred recycle has no reserve page");
                }
                CacheTrieNode *node = found->second;
                const uint64_t pageHash = node->pageHash;
                std::function<void(int, uint64_t,
                                   const std::shared_ptr<RecycleTicket>&)> callback =
                    this->onRecyclePage;
                auto ticket = std::make_shared<RecycleTicket>();
                ticket->pageIndex = pageIndex;
                ticket->pageHash = pageHash;
                ticket->parentHash = node->parent == nullptr ? 0 : node->parent->pageHash;
                ticket->extraKey = node->extraKey;
                ticket->generation = (uint64_t)this->pageTimestamp[pageIndex];
                ticket->producerEvent = node->producerEvent;
                uint64_t pageOrdinal = 0;
                for (CacheTrieNode *cursor = node; cursor != nullptr && cursor->parent != nullptr;
                     cursor = cursor->parent) ++pageOrdinal;
                ticket->pageOrdinal = pageOrdinal == 0 ? 0 : pageOrdinal - 1;
                ticket->serial = ++this->nextRecycleSerial;
                ticket->requestIdentity = identity;
                PendingRecycle pending;
                pending.ticket = ticket;
                pending.pageIndex = pageIndex;
                pending.pageHash = pageHash;
                this->pendingRecycleTickets.emplace(ticket->serial, pending);
                this->pendingRecyclePages.insert(pageIndex);
                this->triePages[victim] = this->triePages.back();
                this->triePages.pop_back();
                this->triePagesSet.erase(pageIndex);
                if (node->evictable) {
                    evictableLeaves.erase({node->lastAccess, pageIndex});
                    unrestorableLeaves.erase({node->lastAccess, pageIndex});
                    node->evictable = false;
                }
                prefixCheckpoints.erase(pageIndex);
                CacheTrieNode *parent = node->parent;
                if (node->children.empty()) {
                    RemoveTrieLeaf(node, pageIndex, this->pageToTrieNode);
                    UpdateEvictableLeaf(parent);
                } else {
                    // Descendants can have independent active read/store
                    // leases. Release only this page; preserve their nodes.
                    node->pageId = -1;
                    this->pageToTrieNode.erase(found);
                }
                ++this->pressureEvictedPages;
                ++this->evictionEpoch;
                this->pageRefCount[pageIndex] = 1; // migration lease
                const int replacement = this->recycleReservePage;
                if (replacement >= 0) {
                    this->recycleReservePage = -1;
                    this->pageRefCount[replacement] = 1;
                    // A-3/S5 入库章：替换页同样刚交出去，必须带唯一递增号。
                    this->pageTimestamp[replacement] = ++this->currentTimestamp;
                }
                guard.unlock();
                bool callbackFailed = false;
                try {
                    callback(pageIndex, pageHash, ticket);
                } catch (...) {
                    callbackFailed = true;
                    this->CompleteRecyclePage(ticket, false, "recycle_callback_threw");
                    if (replacement >= 0) this->ReleasePageIndex(replacement);
                }
                if (replacement < 0) {
                    throw std::runtime_error(
                        "capacity_unavailable: paged recycle has no replacement page");
                }
                if (callbackFailed) {
                    throw std::runtime_error(
                        "capacity_unavailable: paged recycle callback failed");
                }
                bool completedFailure = false;
                {
                    std::lock_guard<std::mutex> stateGuard(this->pageIndexLocker);
                    completedFailure = this->failedRecycleSerials.count(ticket->serial) != 0;
                }
                if (completedFailure) {
                    this->ReleasePageIndex(replacement);
                    throw std::runtime_error(
                        "capacity_unavailable: paged recycle failed");
                }
                return replacement;
            } else {
                this->triePages[victim] = this->triePages.back();
                this->triePages.pop_back();
                this->triePagesSet.erase(pageIndex);
                if (found != this->pageToTrieNode.end()) {
                    CacheTrieNode *node = found->second;
                    if (node->evictable) {
                        evictableLeaves.erase({node->lastAccess, pageIndex});
                        unrestorableLeaves.erase({node->lastAccess, pageIndex});
                        node->evictable = false;
                    }
                    prefixCheckpoints.erase(pageIndex);
                    CacheTrieNode *parent = node->parent;
                    if (node->children.empty()) {
                        RemoveTrieLeaf(node, pageIndex, this->pageToTrieNode);
                        UpdateEvictableLeaf(parent);
                    } else {
                        // Descendants can have independent active read/store
                        // leases. Release only this page; preserve their nodes.
                        node->pageId = -1;
                        this->pageToTrieNode.erase(found);
                    }
                    ++this->pressureEvictedPages;
                    ++this->evictionEpoch;
                }
                this->pageRefCount[pageIndex] = 1;
                // A-3/S5 入库章：非延迟回收直接复用的页也要盖章。
                this->pageTimestamp[pageIndex] = ++this->currentTimestamp;
                return pageIndex;
            }
        }
        return -1;
    }

    PagedCacheManager::CacheStatistics PagedCacheManager::CacheStats() {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        return {size_t(maxPages), freePages.size(), triePages.size(), pressureEvictedPages};
    }

    int PagedCacheManager::TakeFreePageLocked() {
        const int pageIndex = freePages.back();
        freePages.pop_back();
        freePagesSet.erase(pageIndex);
        pageRefCount[pageIndex] = 1;
        prefixCheckpoints.erase(pageIndex);
        pageTimestamp[pageIndex] = ++currentTimestamp;
        return pageIndex;
    }

    void PagedCacheManager::ExtendPageIndices(std::vector<int> &pages, int total) {
        if (total <= int(pages.size())) return;
        pages.reserve(total);
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        if (total - int(pages.size()) > FreePageCount())
            throw std::length_error("Insufficient free KV pages.");
        // Evict only when the next scalar allocation would. Pre-evicting the
        // entire suffix would reverse the order of recycled physical pages.
        while (int(pages.size()) < total) {
            if (freePages.empty()) PrepareFreePagesLocked(1);
            pages.push_back(TakeFreePageLocked());
        }
    }

    // Lookahead may consume only genuinely free pages. Keep a forward's headroom
    // and leave the prefix eviction policy entirely on the normal admission path.
    bool PagedCacheManager::TryExtendFreePages(std::vector<int> &pages, int total, int spare) {
        if (total <= int(pages.size())) return true;
        pages.reserve(total);
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        if (size_t(total) - pages.size() + size_t(std::max(0, spare)) > freePages.size()) return false;
        while (int(pages.size()) < total) pages.push_back(TakeFreePageLocked());
        return true;
    }

    bool PagedCacheManager::MatchesPinnedPrefix(const std::vector<int> &pages, int count, long long generation) {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        if (count <= 0 || size_t(count) > pages.size()) return false;
        const int last = pages[count - 1];
        if (last < 0 || last >= maxPages || pageTimestamp[last] != generation) return false;
        auto *node = FindTrieNodeLocked(last);
        for (int i = count - 1; i >= 0; --i) {
            if (!node || node->pageId != pages[i] || node->timestamp != pageTimestamp[pages[i]]) return false;
            node = node->parent;
        }
        return node == trieRoot;
    }

    bool PagedKVPairAllocEnabled() {
        static const bool enabled = [] {
            const char *v = std::getenv("FASTLLM_PAGED_KV_PAIR_ALLOC");
            return v != nullptr && std::string(v) == "1";
        }();
        return enabled;
    }

    void PairPagedCacheManagers(PagedCacheManager *key, PagedCacheManager *value) {
        if (!PagedKVPairAllocEnabled() || key == nullptr || value == nullptr || key == value) return;
        if (key->pairPartner == value && value->pairPartner == key) return;  // fast path, already linked
        std::unique_lock<std::mutex> a(key->pageIndexLocker, std::defer_lock), b(value->pageIndexLocker, std::defer_lock);
        std::lock(a, b);
        if (key->pairPartner == value && value->pairPartner == key) return;
        if (key->pairPartner != nullptr || value->pairPartner != nullptr || key->maxPages != value->maxPages) {
            static std::atomic<int> warned{0};
            if (warned.fetch_add(1) < 4)
                printf("[KVPAIR] pair-link skipped: key_partner=%p value_partner=%p max=%d/%d.\n",
                       (void*)key->pairPartner, (void*)value->pairPartner, key->maxPages, value->maxPages);
            return;
        }
        key->pairPartner = value;
        value->pairPartner = key;
    }

    // Diagnosis only (default off): FASTLLM_PAGED_FREE_MAX_FIRST=1 keeps the free
    // list ascending before every pick, so the back-first scans hand out the
    // highest free page and every request gets the same descending contiguous
    // layout as the first request of a process.
    static void FastllmDiagSortFreePages(std::vector<int> &freePages) {
        static const bool on = [] {
            const char *env = std::getenv("FASTLLM_PAGED_FREE_MAX_FIRST");
            return env != nullptr && env[0] == '1' && env[1] == '\0';
        }();
        if (!on) return;
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) { printf("[PagedCache] free-max-first enabled\n"); fflush(stdout); }
        if (!std::is_sorted(freePages.begin(), freePages.end())) std::sort(freePages.begin(), freePages.end());
    }

    bool PagedCacheManager::PairClaimableLocked(int page) const {
        if (page < 0 || page >= this->maxPages || this->pageRefCount[page] != 0 ||
            this->pendingRecyclePages.count(page) || this->quarantinedRecyclePages.count(page) ||
            this->recycleReservePage == page) return false;
        return this->freePagesSet.count(page) != 0 || this->triePagesSet.count(page) != 0;
    }

    // Takes a claimable page out of the free or trie pool exactly like the non-deferred paths of
    // GetUnusedPageIndex (trie leaf removed, inner node keeps its children). Caller holds the lock.
    void PagedCacheManager::PairClaimLocked(int page) {
        if (this->freePagesSet.erase(page)) {
            for (int i = (int)this->freePages.size() - 1; i >= 0; --i)
                if (this->freePages[i] == page) { this->freePages.erase(this->freePages.begin() + i); break; }
            return;
        }
        if (this->triePagesSet.erase(page)) {
            for (int i = (int)this->triePages.size() - 1; i >= 0; --i)
                if (this->triePages[i] == page) { this->triePages[i] = this->triePages.back(); this->triePages.pop_back(); break; }
            auto found = this->pageToTrieNode.find(page);
            if (found != this->pageToTrieNode.end()) {
                CacheTrieNode *node = found->second;
                if (node->evictable) {
                    evictableLeaves.erase({node->lastAccess, page});
                    unrestorableLeaves.erase({node->lastAccess, page});
                    node->evictable = false;
                }
                prefixCheckpoints.erase(page);
                CacheTrieNode *parent = node->parent;
                if (node->children.empty()) {
                    RemoveTrieLeaf(node, page, this->pageToTrieNode);
                    UpdateEvictableLeaf(parent);
                } else {
                    node->pageId = -1;
                    this->pageToTrieNode.erase(found);
                }
                ++this->pressureEvictedPages;
                ++this->evictionEpoch;
            }
        }
    }

    int PagedCacheManager::PairAllocate() {
        PagedCacheManager *partner = this->pairPartner;
        std::unique_lock<std::mutex> a(this->pageIndexLocker, std::defer_lock), b(partner->pageIndexLocker, std::defer_lock);
        std::lock(a, b);
        if (this->deferredRecycleEnabled || partner->deferredRecycleEnabled) { ++this->pairFallbacks; return -1; }
        const std::thread::id self = std::this_thread::get_id();
        for (auto it = this->pairReserved.begin(); it != this->pairReserved.end(); ++it) {
            if (it->owner != self) continue;
            const int page = it->page;
            this->pairReserved.erase(it);
            this->pageRefCount[page] = 1;
            this->pageTimestamp[page] = ++this->currentTimestamp;
            ++this->pairConsumed;
            return page;
        }
        FastllmDiagSortFreePages(this->freePages);
        int chosen = -1;
        for (int i = (int)this->freePages.size() - 1; i >= 0 && chosen < 0; --i)
            if (partner->PairClaimableLocked(this->freePages[i])) chosen = this->freePages[i];
        if (chosen < 0) {
            // Same victim preference as GetUnusedPageIndex: leaves first, then least recently used.
            bool chosenLeaf = false;
            for (int candidate : this->triePages) {
                if (!this->PairClaimableLocked(candidate) || !partner->PairClaimableLocked(candidate)) continue;
                auto found = this->pageToTrieNode.find(candidate);
                const bool leaf = found == this->pageToTrieNode.end() || found->second->children.empty();
                if (chosen < 0 || (leaf && !chosenLeaf) ||
                    (leaf == chosenLeaf && this->pageTimestamp[candidate] < this->pageTimestamp[chosen])) {
                    chosen = candidate;
                    chosenLeaf = leaf;
                }
            }
        }
        if (chosen < 0) { ++this->pairFallbacks; return -1; }
        this->PairClaimLocked(chosen);
        partner->PairClaimLocked(chosen);
        partner->pairReserved.push_back(PairReservation{chosen, self});
        this->pageRefCount[chosen] = 1;
        this->pageTimestamp[chosen] = ++this->currentTimestamp;
        ++this->pairAllocs;
        return chosen;
    }

    bool PagedCacheManager::PairReserveForThread(int count, std::vector<int> &pages) {
        pages.clear();
        PagedCacheManager *partner = this->pairPartner;
        if (partner == nullptr || count <= 0) return false;
        std::unique_lock<std::mutex> a(this->pageIndexLocker, std::defer_lock), b(partner->pageIndexLocker, std::defer_lock);
        std::lock(a, b);
        if (this->deferredRecycleEnabled || partner->deferredRecycleEnabled) return false;
        const std::thread::id self = std::this_thread::get_id();
        // Pages already reserved for this thread in this manager come first (they will be handed out first).
        for (const auto &reservation : this->pairReserved)
            if (reservation.owner == self && (int)pages.size() < count) pages.push_back(reservation.page);
        while ((int)pages.size() < count) {
            FastllmDiagSortFreePages(this->freePages);
            int chosen = -1;
            for (int i = (int)this->freePages.size() - 1; i >= 0 && chosen < 0; --i)
                if (partner->PairClaimableLocked(this->freePages[i])) chosen = this->freePages[i];
            if (chosen < 0) {
                bool chosenLeaf = false;
                for (int candidate : this->triePages) {
                    if (!this->PairClaimableLocked(candidate) || !partner->PairClaimableLocked(candidate)) continue;
                    auto found = this->pageToTrieNode.find(candidate);
                    const bool leaf = found == this->pageToTrieNode.end() || found->second->children.empty();
                    if (chosen < 0 || (leaf && !chosenLeaf) ||
                        (leaf == chosenLeaf && this->pageTimestamp[candidate] < this->pageTimestamp[chosen])) {
                        chosen = candidate;
                        chosenLeaf = leaf;
                    }
                }
            }
            if (chosen < 0) { ++this->pairFallbacks; break; }
            this->PairClaimLocked(chosen);
            partner->PairClaimLocked(chosen);
            this->pairReserved.push_back(PairReservation{chosen, self});
            partner->pairReserved.push_back(PairReservation{chosen, self});
            pages.push_back(chosen);
        }
        return (int)pages.size() >= count;
    }

    // Returns true when this call dropped the page's last reference (page handed out before, free now).
    bool PagedCacheManager::ReleaseLocked(int pageIndex) {
        if (pageIndex < 0 || pageIndex >= this->maxPages ||
            this->pendingRecyclePages.count(pageIndex) ||
            this->quarantinedRecyclePages.count(pageIndex) ||
            this->recycleReservePage == pageIndex) return false;
        const bool wasHeld = this->pageRefCount[pageIndex] > 0;
        if (this->pageRefCount[pageIndex] == 2) --this->sharedPageCount;
        this->pageRefCount[pageIndex]--;
        if (this->pageRefCount[pageIndex] <= 0) {
            this->pageRefCount[pageIndex] = 0;
            CacheTrieNode *node = FindTrieNodeLocked(pageIndex);
            if (node != nullptr) {
                if (this->triePagesSet.find(pageIndex) == this->triePagesSet.end()) {
                    this->triePages.push_back(pageIndex);
                    this->triePagesSet.insert(pageIndex);
                }
                UpdateEvictableLeaf(node);
            } else {
                if (this->freePagesSet.find(pageIndex) == this->freePagesSet.end()) {
                    this->freePages.push_back(pageIndex);
                    this->freePagesSet.insert(pageIndex);
                }
            }
            return wasHeld;
        }
        return false;
    }

    void PagedCacheManager::RegisterPrefixCheckpoint(int pageIndex, long long generation) {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        AssertInFastLLM(pageIndex >= 0 && pageIndex < maxPages && generation > 0 &&
                       pageTimestamp[pageIndex] == generation && !freePagesSet.count(pageIndex),
                       "Invalid prefix checkpoint page.\n");
        if (!requirePrefixCheckpoints) {
            requirePrefixCheckpoints = true;
            unrestorableLeaves = evictableLeaves;
        }
        ++prefixCheckpoints[pageIndex];
        UpdateEvictableLeaf(FindTrieNodeLocked(pageIndex));
    }

    void PagedCacheManager::ReleasePrefixCheckpoint(int pageIndex, long long generation) {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        // A snapshot can outlive eviction, rebinding, or a pool reset. Never
        // remove a checkpoint belonging to a later use of the physical page.
        if (pageIndex < 0 || pageIndex >= maxPages || pageTimestamp[pageIndex] != generation) return;
        auto it = prefixCheckpoints.find(pageIndex);
        if (it == prefixCheckpoints.end()) return;
        if (--it->second == 0) prefixCheckpoints.erase(it);
        UpdateEvictableLeaf(FindTrieNodeLocked(pageIndex));
    }

    // KVPAIR: with a partner, release and reservation cancel run under both locks in one critical section, and
    // only for pages whose last reference this call dropped, so a reservation made after the release is kept.
    void PagedCacheManager::ReleasePairedLocked(const std::vector<int> &pageIndices) {
        PagedCacheManager *partner = this->pairPartner;
        for (int pageIndex : pageIndices) {
            if (!this->ReleaseLocked(pageIndex) || partner->pairReserved.empty()) continue;
            for (auto it = partner->pairReserved.begin(); it != partner->pairReserved.end(); ++it) {
                if (it->page != pageIndex) continue;
                partner->pairReserved.erase(it);
                if (partner->freePagesSet.insert(pageIndex).second) partner->freePages.push_back(pageIndex);
                ++partner->pairCancelled;
                break;
            }
        }
    }

    void PagedCacheManager::ReleasePageIndex(int pageIndex) {
        if (PagedCacheManager *partner = this->pairPartner) {
            std::unique_lock<std::mutex> a(this->pageIndexLocker, std::defer_lock), b(partner->pageIndexLocker, std::defer_lock);
            std::lock(a, b);
            this->ReleasePairedLocked(std::vector<int>{pageIndex});
            return;
        }
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        this->ReleaseLocked(pageIndex);
    }

    void PagedCacheManager::ReleasePageIndices(const std::vector<int> &pageIndices) {
        if (PagedCacheManager *partner = this->pairPartner) {
            std::unique_lock<std::mutex> a(this->pageIndexLocker, std::defer_lock), b(partner->pageIndexLocker, std::defer_lock);
            std::lock(a, b);
            this->ReleasePairedLocked(pageIndices);
            return;
        }
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        for (int pageIndex : pageIndices) this->ReleaseLocked(pageIndex);
    }

    void PagedCacheManager::Pick(std::vector<int> &pageIds) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        PickLocked(pageIds);
    }

    void PagedCacheManager::PickLocked(const std::vector<int> &pageIds) {
        for (int pageIndex : pageIds) {
            if (pageIndex < 0 || pageIndex >= this->maxPages ||
                this->pendingRecyclePages.count(pageIndex) ||
                this->quarantinedRecyclePages.count(pageIndex) ||
                this->recycleReservePage == pageIndex ||
                (this->pageRefCount[pageIndex] == 0 &&
                 !this->freePagesSet.count(pageIndex) &&
                 !this->triePagesSet.count(pageIndex) &&
                 this->pageToTrieNode.find(pageIndex) == this->pageToTrieNode.end())) {
                throw std::runtime_error(
                    "capacity_unavailable: paged cache page is no longer available");
            }
        }
        bool needRebuildFree = false, needRebuildTrie = false;
        for (int pageIndex : pageIds) {
            const int newRef = ++this->pageRefCount[pageIndex];
            if (newRef == 2) {
                ++this->sharedPageCount;
            } else if (newRef == 1) {
                UpdateEvictableLeaf(FindTrieNodeLocked(pageIndex));
            }
            if (this->freePagesSet.erase(pageIndex)) {
                needRebuildFree = true;
            } else if (this->triePagesSet.erase(pageIndex)) {
                needRebuildTrie = true;
            }
        }
        if (needRebuildFree) {
            int w = 0;
            for (int i = 0; i < (int)this->freePages.size(); i++) {
                if (this->freePagesSet.count(this->freePages[i])) {
                    this->freePages[w++] = this->freePages[i];
                }
            }
            this->freePages.resize(w);
        }
        if (needRebuildTrie) {
            int w = 0;
            for (int i = 0; i < (int)this->triePages.size(); i++) {
                if (this->triePagesSet.count(this->triePages[i])) {
                    this->triePages[w++] = this->triePages[i];
                }
            }
            this->triePages.resize(w);
        }
    }

    uint64_t PagedCacheManager::HashTokenPage(const int *tokens, int len) {
        uint64_t hash = 0;
        const uint64_t P = 1000000007ULL;
        for (int i = 0; i < len; i++) {
            hash = hash * P + (uint64_t)tokens[i];
        }
        return hash;
    }

    static uint64_t HashPrefixExtra(uint64_t hash, const std::string &key) {
        for (unsigned char byte : key) {
            hash = (hash ^ byte) * 1099511628211ULL;
        }
        return hash;
    }

    uint64_t PagedCacheManager::HashTokenPrefixPage(uint64_t parentHash, const int *tokens,
                                                   int len, const std::string &extraKey) {
        // vLLM kv_cache_utils.py:685-715: block identity includes its parent
        // prefix, tokens and extra/media keys. Reuse this manager's existing
        // rolling token hash, seeded by the complete preceding prefix.
        const uint64_t P = 1000000007ULL;
        parentHash = parentHash * P + (uint64_t)len;
        for (int i = 0; i < len; ++i) parentHash = parentHash * P + (uint64_t)tokens[i];
        parentHash = parentHash * P + extraKey.size();
        return HashPrefixExtra(parentHash, extraKey);
    }

    void PagedCacheManager::Record(const std::vector<int> &tokens, const std::vector<int> &pages,
                                   const std::vector<std::string> *extraKeys) {
        RecordRange(tokens.data(), tokens.size(), pages, extraKeys);
    }

    void PagedCacheManager::RecordRange(const int *tokens, size_t tokenCount,
                                        const std::vector<int> &pages,
                                        const std::vector<std::string> *extraKeys) {
        RecordRangeImpl(tokens, tokenCount, pages, extraKeys, nullptr);
    }

    // RECORDOPT: the page hashes only depend on the token range, the page
    // length and the extra keys, never on the manager. One checkpoint records
    // the same range into 16 layers x K,V x 4 ranks, so the model computes them
    // once (PreparePageHashes) and every manager reuses them here. Every value
    // below is the value the inline branch would compute.
    void PagedCacheManager::PreparePageHashes(PageHashes &out, const int *tokens,
                                              size_t tokenCount, int pageLen,
                                              const std::vector<std::string> *extraKeys,
                                              bool withPrefix) {
        out.tokens = tokens;
        out.tokenCount = tokenCount;
        out.pageLen = pageLen;
        out.extraKeys = extraKeys;
        out.withPrefix = withPrefix;
        const size_t numPages = pageLen > 0 ? tokenCount / (size_t)pageLen : 0;
        out.pageHash.resize(numPages);
        out.prefixHash.resize(withPrefix ? numPages : 0);
        uint64_t prefixHash = 0;
        for (size_t i = 0; i < numPages; i++) {
            const int *pageTokens = tokens + i * (size_t)pageLen;
            const std::string extra = extraKeys == nullptr ? std::string() : (*extraKeys)[i];
            const uint64_t h = HashPrefixExtra(HashTokenPage(pageTokens, pageLen), extra);
            out.pageHash[i] = h;
            if (withPrefix) {
                prefixHash = HashTokenPrefixPage(prefixHash, pageTokens, pageLen, extra);
                out.prefixHash[i] = prefixHash;
            }
        }
    }

    void PagedCacheManager::RecordRangePrehashed(const int *tokens, size_t tokenCount,
                                                 const std::vector<int> &pages,
                                                 const std::vector<std::string> *extraKeys,
                                                 const PageHashes &hashes) {
        const bool needPrefix = this->onRecordPage || this->onRecyclePage;
        const size_t expectedPages =
            this->pageLen > 0 ? tokenCount / (size_t)this->pageLen : 0;
        if (hashes.tokens != tokens || hashes.tokenCount != tokenCount ||
            hashes.pageLen != this->pageLen || hashes.extraKeys != extraKeys ||
            hashes.withPrefix != needPrefix || hashes.pageHash.size() < expectedPages) {
            // Not this exact range/page length/callback set: compute inline.
            // The published content is identical either way.
            RecordRangeImpl(tokens, tokenCount, pages, extraKeys, nullptr);
            return;
        }
        RecordRangeImpl(tokens, tokenCount, pages, extraKeys, &hashes);
    }

    void PagedCacheManager::RecordRangeImpl(const int *tokens, size_t tokenCount,
                                            const std::vector<int> &pages,
                                            const std::vector<std::string> *extraKeys,
                                            const PageHashes *prehashed) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        long long ts = 0;
        bool timestampAllocated = false;
        auto ensureTimestamp = [&]() {
            if (!timestampAllocated) {
                ts = ++this->currentTimestamp;
                timestampAllocated = true;
            }
            return ts;
        };
        const auto producerEvent = std::move(this->recordProducerEvent);

        int numPages = (int)tokenCount / this->pageLen;
        if ((int)pages.size() < numPages) {
            numPages = (int)pages.size();
        }
        if (extraKeys != nullptr) numPages = std::min(numPages, (int)extraKeys->size());

        CacheTrieNode *cur = this->trieRoot;
        uint64_t prefixHash = 0;
        const bool needPrefix = this->onRecordPage || this->onRecyclePage;
        for (int i = 0; i < numPages; i++) {
            const std::string extra = extraKeys == nullptr ? std::string() : (*extraKeys)[i];
            uint64_t h;
            if (prehashed != nullptr) {
                // RECORDOPT: identical values, computed once for the whole
                // record section instead of once per manager.
                h = prehashed->pageHash[i];
                if (needPrefix) prefixHash = prehashed->prefixHash[i];
            } else {
                h = HashTokenPage(tokens + i * this->pageLen, this->pageLen);
                h = HashPrefixExtra(h, extra);
                if (needPrefix) {
                    prefixHash = HashTokenPrefixPage(prefixHash, tokens + i * this->pageLen,
                                                    this->pageLen, extra);
                }
            }
            const uint64_t publishedHash = (this->onRecordPage || this->onRecyclePage)
                ? prefixHash : h;
            int pid = pages[i];
            if (pid < 0 || pid >= this->maxPages ||
                this->pendingRecyclePages.count(pid) ||
                this->quarantinedRecyclePages.count(pid) ||
                this->recycleReservePage == pid) {
                throw std::runtime_error(
                    "capacity_unavailable: paged cache page is no longer available");
            }

            auto it = cur->children.find(h);
            CacheTrieNode *child;
            if (it == cur->children.end()) {
                child = new CacheTrieNode();
                child->nodeId = ++this->nextTrieNodeId;
                child->extraKey = extra;
                child->parent = cur;
                child->edgeHash = h;
                cur->children[h] = child;
                UpdateEvictableLeaf(cur);
            } else {
                child = it->second;
                // A hash collision is a safe miss, never a media identity match.
                if (child->extraKey != extra) return;
                const auto mapped = this->pageToTrieNode.find(pid);
                const bool samePublishedPage =
                    mapped != this->pageToTrieNode.end() && mapped->second == child &&
                    child->pageId == pid && pid < (int)this->pageTimestamp.size() &&
                    this->pageTimestamp[pid] != 0 &&
                    child->timestamp == this->pageTimestamp[pid] &&
                    child->pageHash == publishedHash;
                if (samePublishedPage) {
                    // A full committed KV page is append-only, so its content and
                    // generation stay valid. Still carry the newest producer event:
                    // it completes after the old one on the same streams, so a later
                    // recycle ticket waits at least as long as before (W4-RVRECORD 2.3).
                    if (producerEvent) child->producerEvent = producerEvent;
                    TouchTrieNode(child, ensureTimestamp());
                    cur = child;
                    continue;
                }
                if (child->evictable) {
                    evictableLeaves.erase({child->lastAccess, child->pageId});
                    unrestorableLeaves.erase({child->lastAccess, child->pageId});
                    child->evictable = false;
                }
                if (child->pageId != -1 && child->pageId != pid) {
                    // Identical prefix contents can move to another physical
                    // page without removing descendant trie nodes. Invalidate
                    // cached ancestor page lists even if their endpoint lives.
                    ++prefixBindingVersion;
                    int oldPid = child->pageId;
                    prefixCheckpoints.erase(oldPid);
                    this->pageToTrieNode.erase(oldPid);
                    // 旧页面如果空闲，从 triePages 迁移到 freePages
                    if (this->triePagesSet.erase(oldPid)) {
                        for (int j = (int)this->triePages.size() - 1; j >= 0; j--) {
                            if (this->triePages[j] == oldPid) {
                                this->triePages[j] = this->triePages.back();
                                this->triePages.pop_back();
                                break;
                            }
                        }
                        if (this->freePagesSet.insert(oldPid).second) {
                            this->freePages.push_back(oldPid);
                        }
                    }
                }
            }

            // 新页面加入 Trie：如果它在 freePages 中（空闲且不在 Trie 中），迁移到 triePages
            if (this->pageToTrieNode.find(pid) == this->pageToTrieNode.end()) {
                if (this->freePagesSet.erase(pid)) {
                    for (int j = (int)this->freePages.size() - 1; j >= 0; j--) {
                        if (this->freePages[j] == pid) {
                            this->freePages[j] = this->freePages.back();
                            this->freePages.pop_back();
                            break;
                        }
                    }
                    if (this->pageRefCount[pid] <= 0) {
                        this->triePages.push_back(pid);
                        this->triePagesSet.insert(pid);
                    }
                }
            }

            child->pageId = pid;
            child->timestamp = ensureTimestamp();
            child->lastAccess = child->timestamp;
            child->producerEvent = producerEvent;
            // 【页的身份】留下这一页的页键。
            // 照抄 SGLang `rust/sglang-radix-tree/src/node.rs:166` 的 `pub key: K`
            // （身份挂在节点上，使回收/搬运时能反问"这一页是谁"）。
            // 纯新增写入，不参与任何既有判断 ⇒ 零行为变更。
            child->pageHash = publishedHash;
            this->pageTimestamp[pid] = ts;
            this->pageToTrieNode[pid] = child;
            UpdateEvictableLeaf(child);

            // 【页写好就通知】此刻内容确定、页还没被人拿走。
            // 未注册回调 ⇒ 什么都不做 ⇒ 行为与既有实现逐字节相同。
            if (this->onRecordPage) {
                try {
                    this->onRecordPage(pid, prefixHash);
                } catch (...) {
                    // The optional ledger hook may reject this physical page.
                    // Roll back only the trie publication. Record never
                    // acquired an allocator reference: the request still owns
                    // pid in its pageIndex and must release it itself.
                    auto current = this->pageToTrieNode.find(pid);
                    if (current != this->pageToTrieNode.end() &&
                        current->second == child) {
                        this->pageToTrieNode.erase(current);
                        if (child->children.empty()) {
                            if (child->parent) child->parent->children.erase(child->edgeHash);
                            delete child;
                        } else {
                            child->pageId = -1;
                        }
                        ++this->evictionEpoch;
                    }
                    if (this->pageRefCount[pid] == 0 &&
                        this->pageToTrieNode.find(pid) == this->pageToTrieNode.end() &&
                        this->pendingRecyclePages.count(pid) == 0 &&
                        this->quarantinedRecyclePages.count(pid) == 0 &&
                        this->recycleReservePage != pid) {
                        this->triePagesSet.erase(pid);
                        this->triePages.erase(std::remove(this->triePages.begin(),
                                                        this->triePages.end(), pid),
                                             this->triePages.end());
                        if (this->freePagesSet.insert(pid).second)
                            this->freePages.push_back(pid);
                    }
                    return;
                }
            }

            cur = child;
        }
    }

    void PagedCacheManager::Query(const std::vector<int> &tokens, std::vector<int> &cachedPageIds,
                                  const std::vector<std::string> *extraKeys,
                                  QueryResult *out, bool pick) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        cachedPageIds.clear();
        // 【一本账·截断可观测】out 默认 nullptr ⇒ 零行为变更。
        // 下面每个 break 都标出原因，让调用方能区分"本来就没有"与"被回收截断"。
        if (out != nullptr) { out->matchedPages = 0; out->truncated = false;
                              out->reason = ""; out->evictionEpoch = this->evictionEpoch; }

        int numPages = (int)tokens.size() / this->pageLen;
        if (extraKeys != nullptr) numPages = std::min(numPages, (int)extraKeys->size());
        CacheTrieNode *cur = this->trieRoot;

        for (int i = 0; i < numPages; i++) {
            uint64_t h = HashTokenPage(tokens.data() + i * this->pageLen, this->pageLen);
            const std::string extra = extraKeys == nullptr ? std::string() : (*extraKeys)[i];
            h = HashPrefixExtra(h, extra);

            auto it = cur->children.find(h);
            if (it == cur->children.end()) {
                if (out != nullptr) { out->truncated = false; out->reason = "not_in_trie"; }
                break;
            }

            CacheTrieNode *child = it->second;
            if (child->extraKey != extra) {
                if (out != nullptr) { out->truncated = false; out->reason = "extra_key_mismatch"; }
                break;
            }
            if (child->pageId == -1) {
                if (out != nullptr) { out->truncated = true; out->reason = "page_released"; }
                break;
            }

            // 验证时间戳：页面未被覆盖
            if (this->pageTimestamp[child->pageId] != child->timestamp) {
                if (out != nullptr) { out->truncated = true; out->reason = "page_overwritten"; }
                break;
            }

            cachedPageIds.push_back(child->pageId);
            cur = child;
        }
        if (out != nullptr) out->matchedPages = (int)cachedPageIds.size();
        // vLLM prepare_load / SGLang inc_lock_ref: lookup and protection must
        // be atomic with eviction when a background promotion can allocate.
        if (pick) {
            PickLocked(cachedPageIds);
            if (!cachedPageIds.empty()) {
                const long long touched = ++this->currentTimestamp;
                for (int page : cachedPageIds) {
                    this->pageTimestamp[page] = touched;
                    this->pageToTrieNode.at(page)->timestamp = touched;
                }
            }
        }
    }

    void PagedCacheManager::QueryPagePositions(
            const std::vector<int> &tokens, std::vector<int> &pageIds,
            const std::vector<std::string> *extraKeys, int maxPages, bool pick) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        pageIds.clear();
        if (this->pageLen <= 0) return;
        int numPages = (int)tokens.size() / this->pageLen;
        if (extraKeys != nullptr) numPages = std::min(numPages, (int)extraKeys->size());
        if (maxPages >= 0) numPages = std::min(numPages, maxPages);
        CacheTrieNode *cur = this->trieRoot;
        std::vector<int> picked;
        for (int i = 0; i < numPages && cur != nullptr; ++i) {
            const std::string extra = extraKeys == nullptr ? std::string() : (*extraKeys)[i];
            uint64_t h = HashTokenPage(tokens.data() + i * this->pageLen, this->pageLen);
            h = HashPrefixExtra(h, extra);
            auto it = cur->children.find(h);
            if (it == cur->children.end() || it->second == nullptr ||
                it->second->extraKey != extra) break;
            cur = it->second;
            int page = cur->pageId;
            if (page >= 0 && page < this->maxPages &&
                this->pageTimestamp[page] == cur->timestamp &&
                !this->pendingRecyclePages.count(page) &&
                !this->quarantinedRecyclePages.count(page) &&
                this->recycleReservePage != page) {
                pageIds.push_back(page);
                picked.push_back(page);
            } else {
                // Preserve the logical position.  Descendants may still be
                // valid and are intentionally queried after this hole.
                pageIds.push_back(-1);
            }
        }
        if (!pick || picked.empty()) return;
        this->PickLocked(picked);
        const long long touched = ++this->currentTimestamp;
        for (int page : picked) {
            auto it = this->pageToTrieNode.find(page);
            if (it == this->pageToTrieNode.end() || it->second == nullptr) continue;
            this->pageTimestamp[page] = touched;
            it->second->timestamp = touched;
        }
    }

    // Upstream prefix-preview interface on this cache manager. The hashes are
    // HashTokenPage values of whole text pages; they equal this trie's edge
    // hashes for pages without an extra key, and a media page never matches.
    // Each lookup walks from the root and validates every node, because this
    // manager may detach a page from a node that keeps its children; a cached
    // anchor alone does not prove that its ancestors still own valid pages.
    CacheTrieNode *PagedCacheManager::FindPrefixLocked(const std::vector<uint64_t> &hashes,
                                                     PagedPrefixMatch &match) {
        CacheTrieNode *cur = this->trieRoot;
        int count = 0;
        for (; cur != nullptr && count < (int)hashes.size(); ++count) {
            auto it = cur->children.find(hashes[count]);
            if (it == cur->children.end()) break;
            CacheTrieNode *child = it->second;
            if (child == nullptr || !child->extraKey.empty() || child->pageId < 0 ||
                child->pageId >= (int)this->pageTimestamp.size() ||
                this->pageTimestamp[child->pageId] != child->timestamp) break;
            cur = child;
        }
        match = {};
        if (count > 0) {
            match.nodeId = cur->nodeId;
            match.pageId = cur->pageId;
            match.generation = cur->timestamp;
            match.pages = count;
        }
        return cur;
    }

    int PagedCacheManager::PreviewPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        FindPrefixLocked(hashes, match);
        return match.pages;
    }

    void PagedCacheManager::QueryPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match,
                                       std::vector<int> &cachedPageIds, bool pick) {
        // Same contract as Query(tokens): report validated pages; without pick,
        // acquire no references and leave recency unchanged.
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        CacheTrieNode *cur = FindPrefixLocked(hashes, match);
        cachedPageIds.resize(match.pages);
        for (int i = match.pages - 1; i >= 0; --i, cur = cur->parent) cachedPageIds[i] = cur->pageId;
        if (pick) {
            PickLocked(cachedPageIds);
            if (!cachedPageIds.empty()) {
                const long long touched = ++this->currentTimestamp;
                for (int page : cachedPageIds) {
                    this->pageTimestamp[page] = touched;
                    this->pageToTrieNode.at(page)->timestamp = touched;
                }
            }
        }
    }

    void PagedCacheManager::RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages) {
        RecordPrefix(hashes, pages, pages.size());
    }

    void PagedCacheManager::RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages,
                                         size_t completePages) {
        if (this->onRecordPage || this->onRecyclePage) {
            // The page ledger identifies a page by its full prefix, which needs
            // the tokens. Publishing from hashes alone would record a wrong
            // identity, so this manager keeps the page out of the trie instead.
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                fprintf(stderr, "[PagedCache] RecordPrefix skipped: page ledger callbacks "
                                "need token-based Record().\n");
            }
            return;
        }
        const size_t count = std::min({hashes.size(), pages.size(), completePages});
        PageHashes prehashed;
        prehashed.tokenCount = count * (size_t)this->pageLen;
        prehashed.pageLen = this->pageLen;
        prehashed.pageHash.assign(hashes.begin(), hashes.begin() + count);
        RecordRangeImpl(nullptr, prehashed.tokenCount, pages, nullptr, &prehashed);
    }

    bool PagedCacheManager::PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                                          std::vector<int> &unreferenced) {
        PagedPrefixPath path;
        return PreviewUnreferencedPrefixPages(match, pages, unreferenced, path);
    }

    bool PagedCacheManager::PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                                          std::vector<int> &unreferenced, PagedPrefixPath &path) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        unreferenced.clear();
        if (pages == 0) return true;
        auto mapped = match.pageId >= 0 ? this->pageToTrieNode.find(match.pageId) : this->pageToTrieNode.end();
        CacheTrieNode *node = mapped == this->pageToTrieNode.end() ? nullptr : mapped->second;
        if (pages < 0 || pages > match.pages || node == nullptr ||
            node->nodeId != match.nodeId || node->timestamp != match.generation ||
            match.pageId >= (int)this->pageTimestamp.size() ||
            this->pageTimestamp[match.pageId] != match.generation) return false;
        // Rebuild and validate the whole ancestor path on every call (see
        // FindPrefixLocked). Reference counts are read live, never memoized.
        path.manager = nullptr;
        path.anchor = {};
        path.bindingVersion = 0;
        path.pageIds.resize(match.pages);
        for (int depth = match.pages; depth > 0; --depth, node = node->parent) {
            if (node == nullptr || node == this->trieRoot || node->pageId < 0 ||
                !node->extraKey.empty() ||
                node->pageId >= (int)this->pageTimestamp.size() ||
                this->pageTimestamp[node->pageId] != node->timestamp) {
                path.pageIds.clear();
                return false;
            }
            path.pageIds[depth - 1] = node->pageId;
        }
        if (node != this->trieRoot) {
            path.pageIds.clear();
            return false;
        }
        path.manager = this;
        path.anchor = match;
        for (int i = pages - 1; i >= 0; --i)
            if (this->pageRefCount[path.pageIds[i]] == 0) unreferenced.push_back(path.pageIds[i]);
        return true;
    }

    void PagedCacheManager::PreviewUnusedPageIndices(int count, std::vector<int> &pages) {
        // Same order as this manager's allocation preview: free pages from the
        // tail first, then unreferenced trie pages. Nothing is reserved.
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        pages.clear();
        if (count <= 0) return;
        pages.reserve(count);
        for (int i = 0; i < count && i < (int)this->freePages.size(); i++) {
            pages.push_back(this->freePages[(int)this->freePages.size() - 1 - i]);
        }
        int trieOffset = count - (int)pages.size();
        for (int i = 0; i < trieOffset && i < (int)this->triePages.size(); i++) {
            pages.push_back(this->triePages[(int)this->triePages.size() - 1 - i]);
        }
    }

    bool PagedCacheManager::IsCachedPage(int pageIndex, long long generation) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        auto mapped = this->pageToTrieNode.find(pageIndex);
        if (mapped == this->pageToTrieNode.end() || mapped->second == nullptr) return false;
        CacheTrieNode *node = mapped->second;
        return node->pageId == pageIndex && pageIndex < (int)this->pageTimestamp.size() &&
               node->timestamp == generation && this->pageTimestamp[pageIndex] == generation;
    }
}
