//
// Created by huangyuyang on 5/11/23.
//

#include "utils.h"

#include "fastllm.h"
#ifdef FASTLLM_CUDA_WEIGHT_OFFLOAD
#include "weight_offload.h"
#endif
#include <memory>

#include "executor.h"

#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <thread>
#include <atomic>
#include <algorithm>
#include <queue>
#include <stdexcept>

#if defined(USE_CUDA) && (defined(__linux__) || defined(__APPLE__))
#include <execinfo.h>
#endif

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
#include "fastllm-multicuda.cuh"
#endif

#ifdef PY_API
#include <pybind11/embed.h>
namespace py = pybind11;
#endif

#include <mutex>

#include "gguf.h"

namespace fastllm {
    extern BF16ToFP32Manager bf16tofp32;

    namespace {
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
            if (data.isModelWeight && !data.directMemory) {
                return FastllmCudaMallocModelWeight(bytes, data.name);
            }
            if (data.directMemory) {
                return FastllmCudaDirectMalloc(bytes);
            }
            return FastllmCudaMallocWithDataTag(
                bytes, &data, (int)data.dataType, data.dims.data(),
                (int)data.dims.size(), data.isFake, data.isKVCache,
                __FILE__, __LINE__);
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
    static bool cudaSharedExpert = false;
    static int cudaSlabMB = 0;
    static bool enableAMX = false;
    static int maxTokens = -1;
    static int defaultPageLen = 128;
    static std::string kvCacheLayout = "auto";
    static std::string attentionBackend = "auto";
    static bool attentionBackendStrict = false;
    static bool attentionBackendTrace = false;
    static std::mutex attentionBackendConfigMutex;
    static float gpuMemRatio = 0.9f;
    static Data emptyData;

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

        const char *debugTokenIdEnv = std::getenv("FASTLLM_DEBUG_TOKEN_ID");
        if (debugTokenIdEnv != nullptr) {
            this->debugTokenId = debugTokenIdEnv;
        }
    }

    const FastllmEnv &GetFastllmEnv() {
        return fastllmEnv;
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
    }

    bool GetCudaEmbedding() {
        return cudaEmbedding || GetFastllmEnv().cudaGraph;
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
        globalLocker.lock();
        if (fastllmAliveThreadPool != nullptr) {
            fastllmAliveThreadPool->ResizeThreads(t);
        } else {
            fastllmAliveThreadPool = new AliveThreadPool(t);
        }
        threads = fastllmAliveThreadPool->threads.size();
        globalLocker.unlock();
#ifdef PY_API
        py::gil_scoped_acquire acquire;
#endif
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

    /**
     * 设置支持双KV布局模型使用的Cache布局。
     *
     * 该配置只决定模型构造连续Cache还是分页Cache，不决定分页Attention的
     * 具体实现。auto保留各模型原有布局；显式布局不受Attention Backend
     * fallback影响。配置应在模型加载前完成。
     *
     * @param layout auto、continuous或paged。
     */
    void SetKVCacheLayout(const std::string &layout) {
        const std::string normalized = layout.empty() ? "auto" : layout;
        AssertInFastLLM(normalized == "auto" || normalized == "continuous" ||
                        normalized == "paged",
                        "KV Cache layout should be auto, continuous or paged.\n");

        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        kvCacheLayout = normalized;
    }

    std::string GetKVCacheLayout() {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        return kvCacheLayout;
    }

    /**
     * 输出模型首次确定的KV Cache布局，供正式路径测试确认。
     *
     * 相同模型、请求布局和实际布局在进程内只记录一次，避免逐层、逐Token
     * 打印影响性能。
     *
     * @param model 模型族名称。
     * @param actual continuous或paged。
     */
    void TraceKVCacheLayout(const std::string &model, const std::string &actual) {
        if (!GetAttentionBackendTrace()) {
            return;
        }

        static std::mutex traceMutex;
        static std::set<std::tuple<std::string, std::string, std::string>> traced;
        const std::string requested = GetKVCacheLayout();
        std::lock_guard<std::mutex> guard(traceMutex);
        if (traced.emplace(model, requested, actual).second) {
            printf("[fastllm][kv-cache] model=%s requested=%s actual=%s\n",
                   model.c_str(), requested.c_str(), actual.c_str());
            fflush(stdout);
        }
    }

    /**
     * 设置进程级Attention Backend选择。
     *
     * 配置应在模型加载前完成，正式推理期间不得修改。空字符串按auto处理，
     * Backend名称由设备侧注册表解释。
     *
     * @param backend Backend名称或auto。
     */
    void SetAttentionBackend(const std::string &backend) {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        attentionBackend = backend.empty() ? "auto" : backend;
    }

    std::string GetAttentionBackend() {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        return attentionBackend;
    }

    void SetAttentionBackendStrict(bool strict) {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        attentionBackendStrict = strict;
    }

    bool GetAttentionBackendStrict() {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        return attentionBackendStrict;
    }

    void SetAttentionBackendTrace(bool trace) {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        attentionBackendTrace = trace;
    }

    bool GetAttentionBackendTrace() {
        std::lock_guard<std::mutex> guard(attentionBackendConfigMutex);
        return attentionBackendTrace;
    }

    void SetGpuMemRatio(float ratio) {
        gpuMemRatio = ratio;
    }

    float GetGpuMemRatio() {
        return gpuMemRatio;
    }

    AliveThreadPool *GetAlivePool() {
        if (fastllmAliveThreadPool == nullptr) {
            SetAliveThreads(threads);
        }
        return fastllmAliveThreadPool;
    }

    std::map <DataType, std::vector <std::string> > dataTypeNames = {
        {DataType::FLOAT32, {"float32", "fp32"}}, {DataType::BFLOAT16, {"bfloat16", "bf16"}}, {DataType::INT16, {"int16"}}, 
        {DataType::INT8, {"int8"}}, {DataType::INT4, {"int4o"}}, {DataType::INT2, {"int2"}}, {DataType::BIT, {"bit"}}, 
        {DataType::FLOAT16, {"float16", "fp16", "half"}}, {DataType::INT4_NOZERO, {"int4"}}, {DataType::INT4_GROUP, {"int4g"}},
        {DataType::FP8_E4M3, {"float8", "fp8", "fp8_e4m3"}}, {DataType::INT2_GROUP, {"int2g"}}, {DataType::BASE3_GROUP, {"base3g"}},
        {DataType::INT32, {"int32"}}, {DataType::NVFP4, {"nvfp4", "fp4_e2m1"}}, {DataType::INT32PARAM, {"int32param"}},
        {DataType::FP8_E4M3_BLOCK_128, {"fp8_e4m3_block_128"}}, {DataType::AWQ_4BIT_128, {"awq_4bit_128"}},
        {DataType::INT4_PERCHANNEL, {"int4_perchannel"}}, {DataType::FP8_E4M3_PERCHANNEL, {"fp8_e4m3_perchannel"}},
        {DataType::INT4_GROUP128, {"int4_group128"}}, {DataType::INT8_PERCHANNEL, {"int8_perchannel"}},
        {DataType::NVFP4_BLOCK_16, {"nvfp4_block_16"}},
        {DataType::NVFP4_BLOCK_16_E8M0, {"nvfp4_block_16_e8m0"}},
        {DataType::INT4_GROUP32, {"int4_group32"}},
        {DataType::INT4_W4A8, {"int4_w4a8"}},
        {DataType::INT8_W8A8, {"int8_w8a8"}},
        {DataType::NVFP4_BLOCK_32_E8M0, {"nvfp4_block_32_e8m0"}},
        {DataType::INF_INT8_PERCHANNEL, {"inf_int8_perchannel"}}, {DataType::INF_INT8_GROUP128, {"inf_int8_group128"}},
        {DataType::INF_INT8_GROUP32, {"inf_int8_group32"}},
        {DataType::DATA_AUTO_NONE, {"data_auto_none"}}, {DataType::DATA_AUTO_LINEAR, {"data_auto_linear"}},
        {DataType::DATA_AUTO_EMBEDDING, {"data_auto_embedding"}}, {DataType::DATA_AUTO_CONV, {"data_auto_conv"}},
        {DataType::DATA_AUTO_SOURCE, {"auto"}}
    };

    std::string GetDataTypeName(DataType type) {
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
        if (data.dataType != DataType::NVFP4 || data.dims.size() != 2 ||
            data.blockK <= 0 || data.blockM <= 0 || !data.scales.empty()) {
            return nullptr;
        }
        uint64_t weightBytes = GetNVFP4WeightBytes(data.dims[0], data.dims[1]);
        if (data.cpuData == nullptr || data.expansionBytes < weightBytes + GetNVFP4ScaleBytes(data.dims[0], data.dims[1], data.blockK, data.blockM)) {
            return nullptr;
        }
        return data.cpuData + weightBytes;
    }

    const uint8_t *GetNVFP4ScaleData(const Data &data) {
        if (data.dataType != DataType::NVFP4 || data.dims.size() != 2 ||
            data.blockK <= 0 || data.blockM <= 0 || !data.scales.empty()) {
            return nullptr;
        }
        uint64_t weightBytes = GetNVFP4WeightBytes(data.dims[0], data.dims[1]);
        if (data.cpuData == nullptr || data.expansionBytes < weightBytes + GetNVFP4ScaleBytes(data.dims[0], data.dims[1], data.blockK, data.blockM)) {
            return nullptr;
        }
        return data.cpuData + weightBytes;
    }

    size_t GetDataBytes(DataType type, size_t rows, size_t columns) {
        if (rows == 0 || columns == 0) {
            return 0;
        }
        if (type == DataType::FLOAT32) {
            return rows * columns * sizeof(float);
        } else if (type == DataType::BFLOAT16 || type == DataType::FLOAT16) {
            return rows * columns * sizeof(uint16_t);
        } else if (type == DataType::INT4_NOZERO || type == DataType::INT4 || type == DataType::INT4_GROUP ||
                   type == DataType::INT4_W4A8 ||
                   type == DataType::NVFP4) {
            return type == DataType::NVFP4 ? GetNVFP4WeightBytes(rows, columns) : rows * (columns / 2);
        } else if (type == DataType::INT8 || type == DataType::INT8_W8A8) {
            return rows * columns;
        } else if (type == DataType::FP8_E4M3_BLOCK_128) {
            // columns * [fp8] + ((columns - 1) / 128 + 1) * [float]
            return rows * (columns + ((columns - 1) / 128 + 1) * sizeof(float));
        } else if (type == DataType::FP8_E4M3_PERCHANNEL) {
            return rows * (columns + sizeof(float));
        } else if (type == DataType::NVFP4_BLOCK_16) {
            int blocks = (columns - 1) / 16 + 1;
            return rows * blocks * (8 + sizeof(float));
        } else if (type == DataType::NVFP4_BLOCK_16_E8M0) {
            int blocks = (columns - 1) / 16 + 1;
            return rows * blocks * (8 + sizeof(uint8_t));
        } else if (type == DataType::NVFP4_BLOCK_32_E8M0) {
            int blocks = (columns - 1) / 32 + 1;
            return rows * blocks * (16 + sizeof(uint8_t));
        } else if (type == DataType::FP8_E4M3) {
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

#ifdef USE_CUDA
    /**
     * 输出分页路径中空CUDA源张量的深拷贝现场。
     *
     * 该诊断仅在FASTLLM_CUDA_PAGED_DEBUG启用时由Data::CopyFrom调用，最多
     * 输出前8个现场，避免同一错误在多层K/V Cache中级联刷屏。函数只读取
     * 张量元数据和主机调用栈，不读取设备内存，也不改变原有失败语义。
     *
     * @param dst   已为深拷贝分配目标空间的Data对象。
     * @param src   cudaData为空但逻辑字节数非零的源Data对象。
     * @param bytes 本次深拷贝准备传输的字节数。
     */
    static void PrintPagedNullCudaCopySource(
            const Data &dst, const Data &src, size_t bytes) {
        static std::atomic<int> loggedCount(0);
        int logIndex = loggedCount.fetch_add(1, std::memory_order_relaxed);
        if (logIndex >= 8) {
            return;
        }

        std::string shape = "[";
        for (size_t i = 0; i < src.dims.size(); i++) {
            if (i > 0) {
                shape += ",";
            }
            shape += std::to_string(src.dims[i]);
        }
        shape += "]";

        fprintf(stderr,
                "[fastllm][paged-debug] NULL_COPY_SOURCE index=%d "
                "src_object=%p dst_object=%p src_cuda=%p dst_cuda=%p "
                "bytes=%zu name=%s dtype=%s shape=%s data_device=%d "
                "is_fake=%d direct_memory=%d borrowed=%d expansion_bytes=%llu\n",
                logIndex, (const void*)&src, (const void*)&dst,
                src.cudaData, dst.cudaData, bytes,
                src.name.empty() ? "<unnamed>" : src.name.c_str(),
                GetDataTypeName(src.dataType).c_str(), shape.c_str(),
                (int)src.dataDevice, (int)src.isFake, (int)src.directMemory,
                (int)src.cudaDataBorrowed,
                (unsigned long long)src.expansionBytes);
#if defined(__linux__) || defined(__APPLE__)
        const int maxFrames = 32;
        void *frames[maxFrames];
        int frameCount = backtrace(frames, maxFrames);
        char **symbols = backtrace_symbols(frames, frameCount);
        if (symbols != nullptr) {
            int end = std::min(frameCount, 20);
            for (int i = 1; i < end; i++) {
                fprintf(stderr, "  copy_stack#%d %s\n", i - 1, symbols[i]);
            }
            free(symbols);
        }
#else
        fprintf(stderr, "  copy stack is unavailable on this platform.\n");
#endif
        fflush(stderr);
    }
#endif

    void Data::FakeFrom(const Data &ori, size_t offset) {
#ifdef USE_CUDA
        FastllmCudaReleaseNvfp4W4A4Cache(this);
        FastllmCudaReleaseFp8W8A8BackendState(this);
        FastllmCudaReleaseNvfp4MarlinCache(this);
        FastllmCudaReleaseMacheteCache(this);
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
        this->dataType = ori.dataType;
        this->linearQuantScheme = ori.linearQuantScheme;
        this->w8a8InputDynamic = ori.w8a8InputDynamic;
        this->w8a8InputSymmetric = ori.w8a8InputSymmetric;
        this->w8a8InputScale = ori.w8a8InputScale;
        this->w8a8InputZeroPoint = ori.w8a8InputZeroPoint;
        this->UpdateUnitSize();
        this->isFake = true;
        this->dataDevice = ori.dataDevice;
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
#ifdef USE_CUDA
        if (this != &ori) {
            FastllmCudaReleaseNvfp4W4A4Cache(this);
            FastllmCudaReleaseFp8W8A8BackendState(this);
            FastllmCudaReleaseNvfp4MarlinCache(this);
            FastllmCudaReleaseMacheteCache(this);
        }
        if (this != &ori && !this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
        this->ToDevice(ori.dataDevice);
        this->name = ori.name;
        this->linearQuantScheme = ori.linearQuantScheme;
        this->w8a8InputDynamic = ori.w8a8InputDynamic;
        this->w8a8InputSymmetric = ori.w8a8InputSymmetric;
        this->w8a8InputScale = ori.w8a8InputScale;
        this->w8a8InputZeroPoint = ori.w8a8InputZeroPoint;
        this->isKVCache = ori.isKVCache;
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
        this->nvfp4GroupScales = ori.nvfp4GroupScales;
        this->nvfp4GlobalScale = ori.nvfp4GlobalScale;
        // W4A16/W8A16的深拷贝必须保留量化语义，但不复制任何设备预打包缓存。
        if (ori.dataType == DataType::INT8 || ori.dataType == DataType::INT4_GROUP ||
            ori.dataType == DataType::INT4_NOZERO) {
            this->group = ori.group;
            this->groupCnt = ori.groupCnt;
            this->perChannelAxis = ori.perChannelAxis;
            this->scales = ori.scales;
            this->mins = ori.mins;
            this->zeros = ori.zeros;
            this->perChannelsConfigs = ori.perChannelsConfigs;
            this->halfScales = ori.halfScales;
        }
        if (ori.dataType == DataType::INT4_W4A8) {
            this->group = ori.group;
            this->groupCnt = ori.groupCnt;
            this->perChannelAxis = ori.perChannelAxis;
            this->w4a8WeightEncoding = ori.w4a8WeightEncoding;
            this->w4a8GroupScales = ori.w4a8GroupScales;
        } else {
            this->w4a8WeightEncoding = W4A8WeightEncoding::NONE;
            this->w4a8GroupScales.clear();
        }
        bool needRebuildGGUFTensor = ori.dataType == DataType::DATA_GGUF_FORMAT &&
                                     (this->ggmlTensor == nullptr || this->ggmlType != ori.ggmlType);
        this->isGGUFData = ori.isGGUFData || ori.dataType == DataType::DATA_GGUF_FORMAT;
        this->ggmlType = ori.ggmlType;
        this->IsRepacked = ori.IsRepacked;
        this->disableGGUFRepack = ori.disableGGUFRepack;
        this->forceGGUFFp32Dequant = ori.forceGGUFFp32Dequant;
        
        // std::cout<<"调用拷贝构造"<<std::endl;
        if (needRebuildGGUFTensor ||
            ori.expansionDims != this->expansionDims || ori.dims != this->dims ||
            this->cpuData == nullptr || ori.dataType != this->dataType) {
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
                this->Allocate();
            } else {
                this->expansionDims.clear();
                this->Resize(ori.dims);
                this->FreeSpace();
                this->MallocSpace(Count(0));
            }
        }

        if (this->dataDevice == DataDevice::CPU) {
            std::memcpy(this->cpuData, ori.cpuData, this->GetBytes());
        } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
            size_t copyBytes = this->GetBytes();
            if (copyBytes > 0 && ori.cudaData == nullptr &&
                    FastllmCudaPagedDebugEnabled()) {
                PrintPagedNullCudaCopySource(*this, ori, copyBytes);
            }
            FastllmCudaCopyFromDeviceToDevice(this->cudaData, ori.cudaData, copyBytes);
#endif
        }
    }

    void Data::InitW4A8Weight(W4A8WeightEncoding encoding) {
#ifdef USE_CUDA
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
        AssertInFastLLM(this->dataType == DataType::INT4_W4A8,
                        "InitW4A8Weight requires INT4_W4A8 dtype.\n");
        AssertInFastLLM(encoding == W4A8WeightEncoding::COMPRESSED_TENSORS_UINT4B8,
                        "Unsupported W4A8 source encoding.\n");
        AssertInFastLLM(this->dims.size() == 2 && this->dims[0] > 0 && this->dims[1] > 0,
                        "W4A8 weight should be a positive 2D tensor.\n");
        AssertInFastLLM(this->dims[0] % COMPRESSED_W4A8_GROUP_SIZE == 0 &&
                        this->dims[1] % COMPRESSED_W4A8_GROUP_SIZE == 0,
                        "W4A8 weight dimensions should be 128-aligned.\n");

        this->w4a8WeightEncoding = encoding;
        this->perChannelAxis = 0;
        this->groupCnt = COMPRESSED_W4A8_GROUP_SIZE;
        this->group = this->dims[1] / this->groupCnt;
        this->perChannelsConfigs.clear();
        this->scales.clear();
        this->mins.clear();
        this->zeros.clear();
        this->halfScales.clear();
        this->weightSum.clear();
        this->w4a8GroupScales.clear();
    }

    void Data::SetW4A8GroupScales(const uint16_t *groupScales, size_t count) {
#ifdef USE_CUDA
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
        AssertInFastLLM(this->dataType == DataType::INT4_W4A8 &&
                        this->w4a8WeightEncoding != W4A8WeightEncoding::NONE,
                        "SetW4A8GroupScales requires an initialized W4A8 weight.\n");
        size_t expected = (size_t)this->dims[0] * this->group;
        AssertInFastLLM(count == expected,
                        "W4A8 BF16 group scale count does not match the logical weight.\n");
        AssertInFastLLM(groupScales != nullptr || count == 0,
                        "W4A8 BF16 group scale data is null.\n");
        this->w4a8GroupScales.assign(groupScales, groupScales + count);
    }

    bool Data::ValidateW4A8Weight(std::string *reason) const {
        auto fail = [reason](const std::string &message) {
            if (reason != nullptr) {
                *reason = message;
            }
            return false;
        };
        if (this->dataType != DataType::INT4_W4A8) {
            return fail("dtype is not INT4_W4A8");
        }
        if (this->w4a8WeightEncoding != W4A8WeightEncoding::COMPRESSED_TENSORS_UINT4B8) {
            return fail("source encoding is not compressed-tensors uint4b8");
        }
        if (this->dims.size() != 2 || this->dims[0] <= 0 || this->dims[1] <= 0) {
            return fail("logical weight is not a positive 2D tensor");
        }
        if (this->dims[0] % COMPRESSED_W4A8_GROUP_SIZE != 0 ||
            this->dims[1] % COMPRESSED_W4A8_GROUP_SIZE != 0) {
            return fail("logical weight dimensions are not 128-aligned");
        }
        if (this->perChannelAxis != 0 || this->groupCnt != COMPRESSED_W4A8_GROUP_SIZE ||
            this->group != this->dims[1] / COMPRESSED_W4A8_GROUP_SIZE) {
            return fail("group metadata is inconsistent with group_size=128");
        }
        if (!this->perChannelsConfigs.empty() || !this->scales.empty() ||
            !this->mins.empty() || !this->zeros.empty() || !this->halfScales.empty()) {
            return fail("legacy quantization metadata is present");
        }
        size_t expectedScaleCount = (size_t)this->dims[0] * this->group;
        if (this->w4a8GroupScales.size() != expectedScaleCount) {
            return fail("BF16 group scale count does not match the logical weight");
        }
        uint64_t expectedPackedBytes = (uint64_t)this->dims[0] * this->dims[1] / 2;
        if (this->GetBytes() != expectedPackedBytes) {
            return fail("packed storage size does not match 4-bit logical dimensions");
        }
        if ((this->cpuData != nullptr || this->cudaData != nullptr) &&
            this->expansionBytes < expectedPackedBytes) {
            return fail("allocated storage is smaller than the packed weight");
        }
        if (reason != nullptr) {
            reason->clear();
        }
        return true;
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
        data.nvfp4GroupScales.clear();
        data.nvfp4GlobalScale = 1.0f;
        if (dataType == oriDataType &&
            (dataType == DataType::NVFP4 || dataType == DataType::NVFP4_BLOCK_16 ||
             dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             dataType == DataType::INT4_GROUP32)) {
            this->blockK = blockK;
            this->blockM = blockM;
            if (dataType == DataType::NVFP4) {
                this->scales.clear();
            } else if (dataType == DataType::NVFP4_BLOCK_16) {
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
            if (dataType == DataType::INT8_W8A8) {
                AssertInFastLLM(this->dims.size() == 2 && oriScales != nullptr,
                                "INT8_W8A8 requires 2D signed weights and channel scales.\n");
                this->perChannelAxis = 0;
                this->mins.clear();
                this->zeros.clear();
                this->scales.assign(oriScales, oriScales + this->dims[0]);
            } else if (dataType == DataType::INT4_GROUP) {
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
        } else if (this->dataType == DataType::INT8 || this->dataType == DataType::INT8_W8A8 ||
                   this->dataType == DataType::FP8_E4M3 ||
                   this->dataType == DataType::FP8_E4M3_PERCHANNEL) {
            this->unitSize = 1;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::NVFP4) {
            this->unitSize = 1;
            this->unitSizeDiv = 2;
        } else if (this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
                   this->dataType == DataType::NVFP4_BLOCK_16 ||
                   this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
                   this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
                   this->dataType == DataType::INT4_GROUP32) {
            this->unitSize = 1;
            this->unitSizeDiv = 1;
        } else if (this->dataType == DataType::INT4 
                || this->dataType == DataType::INT4_NOZERO
                || this->dataType == DataType::INT4_GROUP
                || this->dataType == DataType::INT4_W4A8) {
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
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
             this->dataType == DataType::NVFP4_BLOCK_32_E8M0 ||
             this->dataType == DataType::INT4_GROUP32) && this->dims.size() >= 2) {
            size_t rows = 0, columns = 0;
            FastllmGetPackedRowsCols(this->dims, rows, columns);
            this->expansionBytes = GetDataBytes(this->dataType, rows, columns);
        } else if (this->dataType == DataType::NVFP4 && this->dims.size() == 2 &&
            this->blockK > 0 && this->blockM > 0 && this->scales.empty()) {
            this->expansionBytes = GetNVFP4StorageBytes(this->dims[0], this->dims[1], this->blockK, this->blockM);
        } else {
            this->expansionBytes = (this->expansionSize * this->unitSize - 1) / this->unitSizeDiv + 1;
        }
    }

    void Data::Resize(const std::vector<int> &dims) {
        std::vector <int> oldDims = this->dims;
#ifdef USE_CUDA
        if (oldDims != dims && !this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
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
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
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
        if ((this->dataType == DataType::FP8_E4M3_BLOCK_128 ||
             this->dataType == DataType::FP8_E4M3_PERCHANNEL ||
             this->dataType == DataType::NVFP4_BLOCK_16 ||
             this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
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
            this->expansionBytes = (size * this->unitSize - 1) / this->unitSizeDiv + 1;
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
        if (cpuWeightStore)
            throw std::logic_error("cannot free model-owned CPU weight while offload is active: " + name);
#ifdef USE_CUDA
        FastllmCudaReleaseNvfp4W4A4Cache(this);
        FastllmCudaReleaseFp8W8A8BackendState(this);
        FastllmCudaReleaseNvfp4MarlinCache(this);
        FastllmCudaReleaseMacheteCache(this);
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif
        if (isFake)
            return;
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

    bool Data::ReleaseCudaDataForRepackedWeight() {
#ifdef USE_CUDA
        if (this->dataDevice != DataDevice::CUDA || this->cudaData == nullptr) {
            return true;
        }
        if (this->cudaDataBorrowed || this->multiDeviceData) {
            return false;
        }
        if (this->cpuData == nullptr && this->numasData.empty()) {
            // 固定后端和跨GPU重建都依赖可恢复的host/mmap源。没有源时不能
            // 丢弃唯一的原始表示。
            return false;
        }
        // warmup成功后，重排权重成为持久表示。普通内存池释放只会把原始
        // 分配标记为空闲，大模型逐层重排时仍可能耗尽物理显存，因此这里
        // 立即从池中真正移除这份一次性原始分配。
        FastllmCudaForceFree(this->cudaData);
        this->cudaData = nullptr;
        this->cudaDataBorrowed = false;
        return true;
#else
        return false;
#endif
    }

    bool Data::RestoreCudaDataForRepackedWeight() {
#ifdef USE_CUDA
        int device = this->dataDeviceIds.empty()
            ? FastllmCudaGetDevice() : this->dataDeviceIds[0];
        return this->RestoreCudaDataForRepackedWeight(device);
#else
        return false;
#endif
    }

    bool Data::RestoreCudaDataForRepackedWeight(int targetDevice) {
#ifdef USE_CUDA
        if (this->cudaData != nullptr) {
            return true;
        }
        if (this->dataDevice != DataDevice::CUDA || this->cudaDataBorrowed ||
            this->multiDeviceData || this->expansionBytes == 0) {
            return false;
        }
        if (this->cpuData == nullptr && this->numasData.empty()) {
            return false;
        }
        FastllmCudaSetDevice(targetDevice);
        this->cudaData = CudaMallocForData(*this, this->expansionBytes);
        this->cudaDataBorrowed = false;
        if (this->cudaData == nullptr) {
            return false;
        }
        if (this->cpuData != nullptr) {
            FastllmCudaCopyFromHostToDevice(
                this->cudaData, this->cpuData, this->expansionBytes);
            return true;
        }
        if (this->dims.size() != 2 || this->numasData.empty()) {
            CudaFreeForData(*this, this->cudaData);
            this->cudaData = nullptr;
            return false;
        }
        const int numaCnt = this->numasData.size();
        const int rows = this->dims[0];
        if (rows % numaCnt != 0) {
            CudaFreeForData(*this, this->cudaData);
            this->cudaData = nullptr;
            return false;
        }
        const int rowsPerNuma = rows / numaCnt;
        const size_t bytesPerRow = GetDataBytes(this->dataType, 1, this->dims[1]);
        for (int i = 0; i < numaCnt; ++i) {
            FastllmCudaCopyFromHostToDevice(
                (uint8_t *)this->cudaData + (size_t)i * rowsPerNuma * bytesPerRow,
                this->numasData[i], (size_t)rowsPerNuma * bytesPerRow);
        }
        return true;
#else
        (void)targetDevice;
        return false;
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
                FastllmCudaMemset0(this->cudaData, this->expansionBytes);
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

        // 目标尺寸未增长时无需重分配，同时避免后续以-1访问dims和strides。
        if (axis == -1) {
            return;
        }

        uint64_t oldBytes = GetBytes();
        int input1Stride = this->Count(axis);

        this->strides.resize(dims.size(), 1);
        this->strides.back() = 1;
        for (int i = this->dims.size() - 2; i >= 0; i--) {
            this->strides[i] = std::max(this->dims[i + 1], dims[i + 1]) * this->strides[i + 1];
        }
        this->expansionDims = dims;
        if (this->expansionBytes != 0) {
            if (this->dataDevice == DataDevice::CPU) {
                uint8_t *old = this->cpuData;
                MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
                int outer = this->Count(0) / this->Count(axis);
                int input0Stride = this->Count(axis);
                int inner = this->strides[axis];
                int unitSize = this->unitSize;
                for (int o = 0; o < outer; o++) {
                    memcpy(this->cpuData + o * input0Stride * unitSize,
                           old + o * input1Stride * unitSize,
                           this->dims[axis] * inner * unitSize);
                }
                delete[] old;
            } else if (this->dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
                uint8_t *old = (uint8_t*)this->cudaData;
                bool oldBorrowed = this->cudaDataBorrowed;
                MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
                int outer = this->Count(0) / this->Count(axis);
                int input0Stride = this->Count(axis);
                int inner = this->strides[axis];
                int unitSize = this->unitSize;
                FastllmCudaMemcpy2DDeviceToDevice((uint8_t*)this->cudaData, input0Stride * unitSize,
                                            (uint8_t*)old, input1Stride * unitSize, this->dims[axis] * inner * unitSize, outer);
                if (!oldBorrowed) {
                    CudaFreeForData(*this, old);
                }
                FastllmCudaClearBigBuffer();
#else
                ErrorInFastLLM("Error: cuda is not supported.\n");
#endif
            }
        } else {
            MallocSpace(this->strides[0] * std::max(this->dims[0], dims[0]));
        }
    }

    Data::~Data() {
        if (cpuWeightStore) {
            cpuData = nullptr;
            cudaData = nullptr;
        }
#ifdef USE_CUDA
        FastllmCudaReleaseNvfp4W4A4Cache(this);
        FastllmCudaReleaseFp8W8A8BackendState(this);
        FastllmCudaReleaseNvfp4MarlinCache(this);
        FastllmCudaReleaseMacheteCache(this);
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }

        // Hash-route tables keep per-device CUDA replicas while the owning
        // Data is alive. Retire them before either this object or its CPU
        // allocation can be reused by a subsequently loaded model.
        FastllmCudaReleaseDeepSeekV4RouteTableCache(this);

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
        } else if (this->dataType == DataType::INT4_GROUP &&
                   this->isModelWeight) {
            FastllmCudaReleaseMergeMOEVllmMarlinCache(this);
        }
#endif
        if (isFake) {
            return;
        }
        if (this->isPagedKVCache && !this->pageIndex.empty()) {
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
                std::swap(this->w4a8CudaCaches, replica->w4a8CudaCaches);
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
#ifdef FASTLLM_CUDA_WEIGHT_OFFLOAD
        if (cpuWeightStore) {
            if (device != DataDevice::CUDA ||
                (!deviceIds.empty() && deviceIds != dataDeviceIds))
                throw std::runtime_error("offloaded weight requested on a different device: " + name);
            if (!cudaData) cudaData = cpuWeightStore->Acquire(name);
            cudaDataBorrowed = true;
            dataDevice = DataDevice::CUDA;
            return;
        }
#endif
        bool alreadyOnTarget = this->dataDevice == device &&
            (this->dataDevice == DataDevice::CPU || deviceIds.size() == 0 || this->dataDeviceIds == deviceIds);
#ifdef USE_CUDA
        if (alreadyOnTarget && this->dataDevice == DataDevice::CUDA &&
            this->cudaData != nullptr && deviceIds.size() > 0) {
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

#ifdef USE_CUDA
        if (this->dataDevice == DataDevice::CUDA && this->cudaData == nullptr &&
            this->dataType == DataType::NVFP4_BLOCK_16 &&
            (this->linearQuantScheme == LinearQuantScheme::NVFP4_W4A4 ||
             this->linearQuantScheme == LinearQuantScheme::NVFP4_W4A16 ||
             this->linearQuantScheme == LinearQuantScheme::LEGACY_AUTO) &&
            device == DataDevice::CUDA && copyData) {
            const int sourceDevice = this->dataDeviceIds.empty()
                ? FastllmCudaGetDevice() : this->dataDeviceIds[0];
            const int destDevice = deviceIds.empty()
                ? FastllmCudaGetDevice() : deviceIds[0];
            if (sourceDevice != destDevice) {
                // 重排cache属于具体GPU。先销毁旧GPU的后端状态，再把保留的
                // host/mmap源直接上传到目标GPU；首次Linear会在目标GPU完成
                // warmup、重排并重新释放这份临时原始权重。
                FastllmCudaReleaseNvfp4W4A4Cache(this);
                FastllmCudaReleaseFp8W8A8BackendState(this);
                FastllmCudaReleaseNvfp4MarlinCache(this);
                FastllmCudaReleaseMacheteCache(this);
                if (!this->RestoreCudaDataForRepackedWeight(destDevice)) {
                    ErrorInFastLLM(
                        "ToDevice Error: cannot restore NVFP4 weight directly "
                        "on the destination CUDA device.\n");
                }
                this->dataDeviceIds = deviceIds.empty()
                    ? std::vector<int>({destDevice}) : deviceIds;
                this->dataDevice = device;
                // W4A4立即构建目标GPU的CUTLASS表示；W4A16保留这份临时
                // 原始权重，首次Linear由Marlin完成重排并随即释放。
                if (this->linearQuantScheme != LinearQuantScheme::NVFP4_W4A16) {
                    FastllmCudaTryPrepackNvfp4W4A4Weight(*this);
                }
                return;
            }
        }
        if (this->dataDevice == DataDevice::CUDA && this->cudaData == nullptr &&
            this->dataType == DataType::NVFP4_BLOCK_16 &&
            (this->linearQuantScheme == LinearQuantScheme::NVFP4_W4A4 ||
             this->linearQuantScheme == LinearQuantScheme::NVFP4_W4A16 ||
             this->linearQuantScheme == LinearQuantScheme::LEGACY_AUTO) &&
            !this->RestoreCudaDataForRepackedWeight()) {
            ErrorInFastLLM(
                "ToDevice Error: cannot restore the original NVFP4 weight "
                "after releasing its repacked CUDA source.\n");
        }
        FastllmCudaReleaseNvfp4W4A4Cache(this);
        FastllmCudaReleaseFp8W8A8BackendState(this);
        FastllmCudaReleaseNvfp4MarlinCache(this);
        FastllmCudaReleaseMacheteCache(this);
        if (!this->w4a8CudaCaches.empty()) {
            FastllmCudaReleaseW4A8WeightCache(*this);
        }
#endif

        if (this->expansionBytes != 0) {
#ifdef USE_CUDA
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
                        uint8_t *cpuData = this->cpuData;
                        bool ownedCpuDataCopy = false;
#ifdef USE_MMAP
                        if (this->cpuData != nullptr && this->mapFile != nullptr) {
                            cpuData = new uint8_t[expansionBytes];
                            memcpy(cpuData, this->cpuData, expansionBytes);
                            ownedCpuDataCopy = true;
                        }
#endif
                        if (this->cudaData == nullptr) {
                            this->cudaData = CudaMallocForData(*this, expansionBytes);
                            this->cudaDataBorrowed = false;
                            CheckCudaMallocForData(*this, this->cudaData, expansionBytes, "Data::ToDevice CPU->CUDA");
                        }

                        if (cpuData != nullptr) {
                            FastllmCudaCopyFromHostToDevice(this->cudaData, cpuData, expansionBytes);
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
                        if ((this->isModelWeight || this->isKVCache) &&
                            this->mapFile == nullptr &&
                            this->dataType != DataType::NVFP4_BLOCK_16) {
                            delete[] this->cpuData;
                            this->cpuData = nullptr;
                        }
#else
                        if ((this->isModelWeight || this->isKVCache) &&
                            this->dataType != DataType::NVFP4_BLOCK_16) {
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
                    if (this->cpuData == nullptr) {
                        this->cpuData = new uint8_t[expansionBytes];
                    }
                    if (copyData && this->cudaData != nullptr) {
                        FastllmCudaCopyFromDeviceToHost(this->cpuData, this->cudaData, expansionBytes);
                    }

                    if (this->isModelWeight || this->isKVCache) {
                        CudaFreeForData(*this, this->cudaData);
                        this->cudaData = nullptr;
                        this->cudaDataBorrowed = false;
                    }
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
                                            FastllmCudaMemcpyBetweenDevices(destDevice, newCudaData, sourceDevice, this->cudaData, expansionBytes);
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
#ifdef USE_CUDA
        if (device == DataDevice::CUDA && copyData &&
            this->dataType == DataType::NVFP4_BLOCK_16 &&
            (this->linearQuantScheme == LinearQuantScheme::NVFP4_W4A4 ||
             this->linearQuantScheme == LinearQuantScheme::LEGACY_AUTO) &&
            this->cudaData != nullptr) {
            // NVFP4权重逐个上传、逐个重排、逐个释放原始CUDA表示。
            // 因此显存峰值只包含当前权重的双份表示，而不是整模型的
            // 原始权重与全部CUTLASS权重同时驻留。
            FastllmCudaTryPrepackNvfp4W4A4Weight(*this);
        }
        if (device == DataDevice::CUDA && copyData &&
            this->dataType == DataType::FP8_E4M3 &&
            (this->linearQuantScheme == LinearQuantScheme::FP8_W8A8 ||
             this->linearQuantScheme == LinearQuantScheme::LEGACY_AUTO) &&
            this->weightType == WeightType::LINEAR &&
            this->cudaData != nullptr) {
            // 标准FP8已经是CUTLASS权重格式，不创建第二份权重；上传阶段
            // 只记录Prepared，首次真实GEMM验证后再固定最终后端。
            FastllmCudaTryPrepareFp8W8A8Weight(*this);
        }
        if (device == DataDevice::CUDA && copyData &&
            this->dataType == DataType::FP8_E4M3 &&
            this->linearQuantScheme ==
                LinearQuantScheme::FP8_W8A8_BLOCK128 &&
            this->weightType == WeightType::LINEAR &&
            this->cudaData != nullptr) {
            // Blockwise FP8权重上传后构建设备scale，并记录Prepared；首次
            // 真实GEMM验证成功后固定CUTLASS后端。
            FastllmCudaTryPrepareFp8W8A8Block128Weight(*this);
        }
#endif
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
                   this->dataType == DataType::NVFP4_BLOCK_16_E8M0 ||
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
                    this->dataType == DataType::INT8_W8A8 ||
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

    static bool ToolCallConstraintAllowsToken(const GenerationConfig &config, int tokenId) {
        const auto &allowed = config.tool_call_allowed_token_ids;
        if (allowed.empty()) {
            return true;
        }
        return std::binary_search(allowed.begin(), allowed.end(), tokenId);
    }

    int LLMSampling(Data &logits, int outerOffset,
                    const GenerationConfig &config, const LastTokensUnit &tokens) {
        logits.ToDevice(DataDevice::CPU);
        int vocabSize = logits.dims.back();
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

        // 零温度直接在惩罚后的分数上取最大值，避免正分数除零后都变成正无穷。
        // 有约束时只比较允许的 Token，同分取较小 ID。无有效候选时沿用全词表回退。
        if (config.temperature == 0.0f) {
            int best = -1;
            for (int id : config.tool_call_allowed_token_ids) {
                if (id < 0 || id >= vocabSize) {
                    continue;
                }
                if (best < 0 || base[id] > base[best] || (base[id] == base[best] && id < best)) {
                    best = id;
                }
            }
            if (best >= 0) {
                return best;
            }
            return static_cast<int>(std::max_element(base, base + vocabSize) - base);
        }

        float invTemp = 1.0f / config.temperature;
        int topk = std::min(vocabSize, config.top_k);
        if (topk <= 0) {
            topk = 1;
        }
        std::vector <std::pair <float, int> > v;
        bool hasToolNameMask = !config.tool_call_allowed_token_ids.empty();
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
                if (hasToolNameMask && !ToolCallConstraintAllowsToken(config, i)) {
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
                if (hasToolNameMask && !ToolCallConstraintAllowsToken(config, i)) {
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
        if (v.empty() && hasToolNameMask) {
            GenerationConfig fallbackConfig = config;
            fallbackConfig.tool_call_allowed_token_ids.clear();
            return LLMSampling(logits, outerOffset, fallbackConfig, tokens);
        }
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
            if (ToolCallConstraintAllowsToken(config, tokenId)) {
                candidateOffsets.push_back(i);
            }
        }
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

    WeightType WeightMap::GetWeightType(const std::string &key) {
        if (this->embeddingNames.find(key) != this->embeddingNames.end()) {
            return WeightType::EMBEDDING;
        }
        for (auto &linearName : this->linearNames) {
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
            if (f[n][m]) {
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
                Data *pairedReduceInput) {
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
        curExecutor->Run("MergeMOE", datas,
                                        {{"sharedScale", sharedScale}, {"swigluLimit", swigluLimit}},
                                        {{"weights___batch", (int)weights.size()}, {"biass___batch", (int)biass.size()},
                                         {"layer", layer}, {"gateType", (int)gateType},
                                         {"expertParallel", expertParallel ? 1 : 0},
                                         {"deepSeekV4Mode", deepSeekV4Mode ? 1 : 0}});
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
            Data &state, Data &output) {
        Data unusedDecay, unusedBeta;
        curExecutor->Run("KimiK3RecurrentKDA", {
                {"q", (Data*)&q}, {"k", (Data*)&k}, {"v", (Data*)&v},
                {"rawGate", (Data*)&rawGate},
                {"rawBeta", (Data*)&rawBeta},
                {"aLog", (Data*)&aLog}, {"dtBias", (Data*)&dtBias},
                {"state", &state}, {"output", &output},
                {"decay", &unusedDecay}, {"beta", &unusedBeta}
        }, {{"lowerBound", lowerBound}},
        {{"tokenLimit", -1}, {"stateOnly", 0}, {"outputAux", 0}});
    }

    void KimiK3RecurrentKDAUpdateState(
            const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            int tokens, Data &state) {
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
        {{"tokenLimit", tokens}, {"stateOnly", 1}, {"outputAux", 0}});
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

    void RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale) {
        curExecutor->Run("RopeEncoding", {
            {"input", &input}, {"positionIds", (Data*)&positionIds}
        }, {{"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}}, {{"rotaryDim", rotaryDim}});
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
        int pageLen, int batch, bool doQKNorm, Data *lastPageLens) {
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
        curExecutor->Run("QKVRMSNormRopeSplitAppendPagedCache", datas, {{"eps", eps}, {"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}},
           {{"q_heads", q_heads}, {"k_heads", k_heads}, {"head_dim", head_dim}, {"rotaryDim", rotaryDim}, {"pageLen", pageLen}, {"batch", batch}, {"doQKNorm", (int)doQKNorm}});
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

    /** 创建独立页池，复用全局页池的布局、容量解析和设备分配规则。 */
    PagedCacheManager* CreatePagedCacheManager(PagedCacheManager::PagedCacheManagerType type,
            const Data &cacheData, int pageLen, int maxPages) {
        if (pageLen <= 0) pageLen = GetPageLen();
        AssertInFastLLM(pageLen > 0, "paged cache pageLen must be positive.\n");
#ifdef USE_CUDA
        struct RestoreDevice {
            int original = -1;
            ~RestoreDevice() { if (original >= 0) FastllmCudaSetDevice(original); }
        } restoreDevice;
        if (cacheData.dataDevice == DataDevice::CUDA && !cacheData.dataDeviceIds.empty()) {
            int current = FastllmCudaGetDevice();
            if (current != cacheData.dataDeviceIds.front()) {
                restoreDevice.original = current;
                FastllmCudaSetDevice(cacheData.dataDeviceIds.front());
            }
        }
#endif

        const bool metadataOnlyMultiCudaRoot = IsMultiCudaShardedPagedCacheDesc(cacheData);
        // 创建新的 PagedCacheManager
        std::unique_ptr<PagedCacheManager> owned(new PagedCacheManager());
        PagedCacheManager *manager = owned.get();

        // 设置基本属性
        manager->type = type;

        // 从 cacheData 中提取信息
        // cacheData 的尺寸应该是 [numHeads, seqLen, headDim] 或类似的形状
        AssertInFastLLM(cacheData.dims.size() >= 2, 
            "AllocatePagedCacheManager: cacheData should have at least 2 dimensions.\n");
        int numHeads = cacheData.dims[0];
        int headDim = cacheData.dims.back();
        DataType dataType = cacheData.dataType;

        // 设置 Data 的基本属性（PagedCacheManager 继承自 Data）
        ((Data*)manager)->dataType = dataType;
        ((Data*)manager)->UpdateUnitSize();

        // 根据设备类型设置默认 maxPages
        if (maxPages <= 0) {
            int globalMaxTokens = GetMaxTokens();
            if (globalMaxTokens > 0 && pageLen > 0) {
                maxPages = int((int64_t(globalMaxTokens) + pageLen - 1) / pageLen);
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

        return owned.release();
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

        PagedCacheManager *manager = CreatePagedCacheManager(type, cacheData, pageLen, maxPages);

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

    /** 释放页索引，避免多设备根描述符与子描述符重复归还同一页。 */
    void ReleasePagedCacheReferences(Data &cache, bool clearDims) {
        std::set<std::pair<PagedCacheManager*, int>> released;
        auto release = [&](auto &&self, Data &item) -> void {
            if (item.isPagedKVCache && item.pagedKVCacheData) {
                std::vector<int> pages;
                for (int page : item.pageIndex) {
                    if (released.emplace(item.pagedKVCacheData, page).second) pages.push_back(page);
                }
                if (!pages.empty()) item.pagedKVCacheData->ReleasePageIndices(pages);
                item.pageIndex.clear();
                item.lastPageLen = 0;
            }
            for (auto &local : item.multiDeviceDatas) if (local.second) self(self, *local.second);
            if (clearDims) item.dims.clear();
        };
        release(release, cache);
    }

    /** 将完整前缀页绑定到请求；只增加页引用，不复制KV数据。 */
    void RestorePagedCachePages(Data &cache, PagedCacheManager &manager,
            const std::vector<int> &pages, int pageCount) {
        AssertInFastLLM(pageCount >= 0 && size_t(pageCount) <= pages.size() && manager.dims.size() == 4,
                       "invalid paged prefix restore.\n");
        ReleasePagedCacheReferences(cache, true);
        cache.isKVCache = cache.isPagedKVCache = true;
        cache.pagedKVCacheData = &manager;
        cache.pageLen = manager.pageLen;
        cache.pageIndex.assign(pages.begin(), pages.begin() + pageCount);
        manager.Pick(cache.pageIndex);
        cache.lastPageLen = pageCount ? manager.pageLen : 0;
        cache.dataType = manager.dataType;
        cache.UpdateUnitSize();
        cache.dataDevice = manager.dataDevice;
        cache.dataDeviceIds = manager.dataDeviceIds;
        cache.Resize({manager.dims[2], pageCount * manager.pageLen, manager.dims[3]});
    }

    /** 按有效KV长度登记完整页，排除未计算token和可继续追加的末尾半页。 */
    void RecordPagedCachePrefix(Data &cache, const std::vector<int> &tokens, uint32_t position) {
        if (!cache.pagedKVCacheData || cache.pageIndex.empty() || cache.pageLen <= 0) return;
        size_t valid = (cache.pageIndex.size() - 1) * cache.pageLen + cache.lastPageLen;
        size_t length = std::min(valid, tokens.size()) / cache.pageLen * cache.pageLen;
        cache.pagedKVCacheData->Record(std::vector<int>(tokens.begin(), tokens.begin() + length), cache.pageIndex, position);
    }

    /** 查询各层K/V共同可用的完整页；描述符缺失或页长不一致时不复用。 */
    int QueryPagedCachePrefix(const std::vector<Data*> &caches, const std::vector<int> &tokens,
            uint32_t position) {
        if (tokens.empty() || caches.empty() || !caches.front() || !caches.front()->pagedKVCacheData) return 0;
        int pageLen = caches.front()->pagedKVCacheData->pageLen;
        if (pageLen <= 0) return 0;
        size_t count = (tokens.size() - 1) / pageLen;
        for (auto *cache : caches) {
            if (!cache || !cache->pagedKVCacheData || cache->pagedKVCacheData->pageLen != pageLen) return 0;
            std::vector<int> pages;
            cache->pagedKVCacheData->Query(tokens, pages, position);
            count = std::min(count, pages.size());
        }
        return int(count * pageLen);
    }

    /** 清除全部索引节点；活动页面仍由请求持有，后续释放时才回到空闲池。 */
    void PagedCacheManager::ClearPrefix() {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        const auto oldEvictions = evictedPages;
        if (trieRoot) EvictTrieSubtree(trieRoot);
        for (auto &root : positionRoots) EvictTrieSubtree(root.second);
        evictedPages = oldEvictions;
        positionRoots.clear();
        trieRoot = nullptr;
        pageToTrieNode.clear();
        triePages.clear();
        triePagesSet.clear();
    }

    /** 销毁索引节点；GPU存储由Data析构释放。 */
    PagedCacheManager::~PagedCacheManager() {
        ClearPrefix();
    }

    /** 导出有效索引的叶路径；页面被覆盖或上级前缀失效时不导出。 */
    std::vector<std::pair<uint32_t, std::vector<int>>> PagedCacheManager::PrefixDirectory() {
        std::lock_guard<std::mutex> guard(pageIndexLocker);
        std::vector<std::pair<uint32_t, std::vector<int>>> result;
        std::vector<int> ids;
        auto visit = [&](auto &&self, CacheTrieNode *node, uint32_t position) -> void {
            if (!node) return;
            bool validChild = false;
            for (auto &edge : node->children) {
                auto *child = edge.second;
                if (child->pageId < 0 || pageTimestamp[child->pageId] != child->timestamp) continue;
                validChild = true;
                size_t old = ids.size();
                ids.insert(ids.end(), child->tokenIds.begin(), child->tokenIds.end());
                self(self, child, position);
                ids.resize(old);
            }
            if (!validChild && !ids.empty()) result.emplace_back(position, ids);
        };
        visit(visit, trieRoot, 0);
        for (auto &root : positionRoots) visit(visit, root.second, root.first);
        std::sort(result.begin(), result.end());
        return result;
    }

    void PagedCacheManager::SetMaxPages(int maxPages) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        this->maxPages = maxPages;
        this->freePages.clear();
        this->triePages.clear();
        this->freePagesSet.clear();
        this->triePagesSet.clear();
        this->freePages.reserve(maxPages);
        this->freePagesSet.reserve(maxPages);
        for (int i = 0; i < maxPages; i++) {
            this->freePages.push_back(i);
            this->freePagesSet.insert(i);
        }
        this->pageTimestamp.assign(maxPages, 0);
        this->pageLastUsed.assign(maxPages, 0);
        this->pageRefCount.assign(maxPages, 0);
        this->currentTimestamp = 0;
        this->currentUse = 0;
        this->pageToTrieNode.clear();
        auto destroy = [&](auto &&self, CacheTrieNode *node) -> void {
            if (!node) return;
            for (auto &edge : node->children) self(self, edge.second);
            delete node;
        };
        destroy(destroy, trieRoot);
        for (auto &root : positionRoots) destroy(destroy, root.second);
        positionRoots.clear();
        this->trieRoot = new CacheTrieNode();
        evictedPages = 0;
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

    // 递归删除 Trie 子树中所有节点，将其关联的页面迁移回 freePages
    void PagedCacheManager::EvictTrieSubtree(CacheTrieNode *node) {
        // 先递归处理所有子节点
        for (auto &kv : node->children) {
            EvictTrieSubtree(kv.second);
        }
        int pid = node->pageId;
        if (pid >= 0) {
            ++evictedPages;
            this->pageToTrieNode.erase(pid);
            // 如果页面空闲（在 triePagesSet 中），迁移到 freePages
            if (this->triePagesSet.erase(pid)) {
                this->freePagesSet.insert(pid);
                this->freePages.push_back(pid);
            }
        }
        delete node;
    }

    /**
     * 优先分配空闲页，耗尽时按LRU回收无引用的前缀叶子页。
     *
     * 只读预览与实际分配采用相同选择规则，预览不修改引用、索引或使用顺序。
     * 仅删除选中的叶子，保留其余前缀及活动引用；没有安全候选时明确失败，
     * 不递归淘汰仍有活动后代的子树。调用方仍负责在GPU访问完成后解除引用。
     * @param pick true表示取得一个页面引用；false仅预览页面编号。
     * @return 可用页编号；没有可用页或可安全淘汰的叶子时报告错误。
     */
    int PagedCacheManager::GetUnusedPageIndex(bool pick) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);

        // 两个列表都没有可用页时，直接报错。
        if (this->freePages.empty() && this->triePages.empty()) {
            ErrorInFastLLM("PagedCacheManager::GetUnusedPageIndex: no page can be use.\n");
        }

        // 优先使用已有空闲页；pick=false 时只查看，不领走。
        if (!this->freePages.empty()) {
            int pageIndex = this->freePages.back();
            if (pick) {
                this->freePages.pop_back();
                this->freePagesSet.erase(pageIndex);
                this->pageRefCount[pageIndex] = 1;
            }
            return pageIndex;
        }

        // 无索引的页先复用；有效叶子按实际使用顺序选择，不能按容器尾部顺序淘汰。
        int selected = -1;
        for (int i = 0; i < (int)this->triePages.size(); ++i) {
            int candidate = this->triePages[i];
            if (this->pageRefCount[candidate] != 0) continue;
            auto it = this->pageToTrieNode.find(candidate);
            if (it == this->pageToTrieNode.end()) {
                selected = i;
                break;
            }
            if (it->second->children.empty() &&
                (selected < 0 || this->pageLastUsed[candidate] < this->pageLastUsed[this->triePages[selected]] ||
                 (this->pageLastUsed[candidate] == this->pageLastUsed[this->triePages[selected]] &&
                  candidate < this->triePages[selected]))) {
                selected = i;
            }
        }
        if (selected < 0) {
            throw std::runtime_error("PagedCacheManager::GetUnusedPageIndex: no unreferenced prefix leaf");
        }
        const int pageIndex = this->triePages[selected];
        if (!pick) return pageIndex;

        this->triePages[selected] = this->triePages.back();
        this->triePages.pop_back();
        this->triePagesSet.erase(pageIndex);
        auto it = this->pageToTrieNode.find(pageIndex);
        if (it != this->pageToTrieNode.end()) {
            ++evictedPages;
            RemoveTrieLeaf(it->second, pageIndex, this->pageToTrieNode);
        }

        this->pageRefCount[pageIndex] = 1;
        return pageIndex;
    }

    void PagedCacheManager::ReleasePageIndex(int pageIndex) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        this->pageRefCount[pageIndex]--;
        if (this->pageRefCount[pageIndex] <= 0) {
            this->pageRefCount[pageIndex] = 0;
            this->pageLastUsed[pageIndex] = ++this->currentUse;
            if (this->pageToTrieNode.find(pageIndex) != this->pageToTrieNode.end()) {
                if (this->triePagesSet.find(pageIndex) == this->triePagesSet.end()) {
                    this->triePages.push_back(pageIndex);
                    this->triePagesSet.insert(pageIndex);
                }
            } else {
                if (this->freePagesSet.find(pageIndex) == this->freePagesSet.end()) {
                    this->freePages.push_back(pageIndex);
                    this->freePagesSet.insert(pageIndex);
                }
            }
        }
    }

    void PagedCacheManager::ReleasePageIndices(const std::vector<int> &pageIndices) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        const auto used = ++this->currentUse;
        for (int pageIndex : pageIndices) {
            this->pageRefCount[pageIndex]--;
            if (this->pageRefCount[pageIndex] <= 0) {
                this->pageRefCount[pageIndex] = 0;
                this->pageLastUsed[pageIndex] = used;
                if (this->pageToTrieNode.find(pageIndex) != this->pageToTrieNode.end()) {
                    if (this->triePagesSet.find(pageIndex) == this->triePagesSet.end()) {
                        this->triePages.push_back(pageIndex);
                        this->triePagesSet.insert(pageIndex);
                    }
                } else {
                    if (this->freePagesSet.find(pageIndex) == this->freePagesSet.end()) {
                        this->freePages.push_back(pageIndex);
                        this->freePagesSet.insert(pageIndex);
                    }
                }
            }
        }
    }

    void PagedCacheManager::Pick(std::vector<int> &pageIds) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        const auto used = ++this->currentUse;
        bool needRebuildFree = false, needRebuildTrie = false;
        for (int pageIndex : pageIds) {
            this->pageRefCount[pageIndex]++;
            this->pageLastUsed[pageIndex] = used;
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

    void PagedCacheManager::Record(const std::vector<int> &tokens, const std::vector<int> &pages, uint32_t position) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        this->currentTimestamp++;
        long long ts = this->currentTimestamp;
        const auto used = ++this->currentUse;

        int numPages = (int)tokens.size() / this->pageLen;
        if ((int)pages.size() < numPages) {
            numPages = (int)pages.size();
        }

        CacheTrieNode *&root = position == 0 ? trieRoot : positionRoots[position];
        if (!root) root = new CacheTrieNode();
        CacheTrieNode *cur = root;
        for (int i = 0; i < numPages; i++) {
            uint64_t h = HashTokenPage(tokens.data() + i * this->pageLen, this->pageLen);
            int pid = pages[i];

            auto it = cur->children.find(h);
            if (it != cur->children.end() &&
                (it->second->tokenIds.size() != size_t(pageLen) ||
                 !std::equal(it->second->tokenIds.begin(), it->second->tokenIds.end(), tokens.begin() + i * pageLen))) {
                // 哈希冲突只放弃登记，保留旧索引及其活动引用；查询仍比较完整token页。
                return;
            }
            CacheTrieNode *child;
            if (it == cur->children.end()) {
                child = new CacheTrieNode();
                child->parent = cur;
                child->edgeHash = h;
                child->tokenIds.assign(tokens.begin() + i * pageLen, tokens.begin() + (i + 1) * pageLen);
                cur->children[h] = child;
            } else {
                child = it->second;
                if (child->pageId != -1 && child->pageId != pid) {
                    int oldPid = child->pageId;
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
                        this->freePages.push_back(oldPid);
                        this->freePagesSet.insert(oldPid);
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
            child->timestamp = ts;
            this->pageTimestamp[pid] = ts;
            this->pageLastUsed[pid] = used;
            this->pageToTrieNode[pid] = child;

            cur = child;
        }
    }

    void PagedCacheManager::Query(const std::vector<int> &tokens, std::vector<int> &cachedPageIds, uint32_t position) {
        std::lock_guard<std::mutex> guard(this->pageIndexLocker);
        cachedPageIds.clear();

        int numPages = (int)tokens.size() / this->pageLen;
        auto found = positionRoots.find(position);
        CacheTrieNode *cur = position == 0 ? trieRoot : found == positionRoots.end() ? nullptr : found->second;
        if (!cur) return;

        for (int i = 0; i < numPages; i++) {
            uint64_t h = HashTokenPage(tokens.data() + i * this->pageLen, this->pageLen);

            auto it = cur->children.find(h);
            if (it == cur->children.end()) {
                break;
            }

            CacheTrieNode *child = it->second;
            if (!std::equal(child->tokenIds.begin(), child->tokenIds.end(), tokens.begin() + i * pageLen)) break;
            if (child->pageId == -1) {
                break;
            }

            // 验证时间戳：页面未被覆盖
            if (this->pageTimestamp[child->pageId] != child->timestamp) {
                break;
            }

            cachedPageIds.push_back(child->pageId);
            cur = child;
        }
    }
}
