//
// Created by huangyuyang on 5/11/23.
//

#ifndef TEST_FASTLLM_H
#define TEST_FASTLLM_H

#define _USE_MATH_DEFINES
#include <vector>
#include <cstdint>
#include <string>
#include <map>
#include <set>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <functional>
#include <memory>
#include <mutex>
#include <deque>
#include <atomic>
#include <thread>
#include <locale>
#include <codecvt>
#include "devices/cpu/alivethreadpool.h"
#include "json11.hpp"

#ifdef USE_SENTENCEPIECE
#include <sentencepiece_processor.h>
#endif

namespace fastllm {
    struct RopeConfig;
    class Data;
    class CudaWorkspace;

    class FastllmEnv {
    public:
        FastllmEnv();

        bool activateNuma = false;
        int numaThreads = -1;
        int numas = -1;
        bool cudaSync = false;
        bool printLogits = false;
        bool printProfile = false;
        bool skipWarmup = false;
        bool cudaGraph = false;
        bool cudaMemCheck = false;
        bool cudaTriton = false;
        bool useFusedTransferAttn = true;
        bool useFusedGdnPrefill = true;
    };

    const FastllmEnv &GetFastllmEnv();
    void SetCudaGraph(bool v);

    struct ModelLoadProgress {
        std::string stage;
        uint64_t current = 0;
        uint64_t total = 0;
        uint64_t completedBytes = 0;
        uint64_t totalBytes = 0;
    };

    using ModelLoadProgressCallback = std::function<void(const ModelLoadProgress &)>;

    void SetModelLoadProgressCallback(const ModelLoadProgressCallback &callback);
    void ClearModelLoadProgressCallback();
    void ReportModelLoadProgress(const std::string &stage,
                                 uint64_t current = 0,
                                 uint64_t total = 0,
                                 uint64_t completedBytes = 0,
                                 uint64_t totalBytes = 0);

    void SetDeviceMap(const std::map <std::string, int> &deviceMap);
    void SetMoeDeviceMap(const std::map <std::string, int> &moeDeviceMap);
    void SetLayeredMoeDeviceMap(const std::map <std::string, int> &moeDeviceMap);
    void SetMoeDeviceLayers(int layers);
    void SetNgramDevice(const std::string &device);

    std::map <std::string, int> GetDeviceMap();
    std::map <std::string, int> GetMoeDeviceMap();
    std::map <std::string, int> GetLayeredMoeDeviceMap();
    int GetMoeDeviceLayers();
    std::string GetNgramDevice();
    std::string SelectDeviceFromMap(const std::map <std::string, int> &deviceMap, int current, int total);

    Data *GetEmptyData();
    void PrintInstructionInfo();
    void SetThreads(int t);
    void SetLowMemMode(bool m);
    void SetKVCacheInCPU(bool kvCacheInCPU);
    void SetCudaSharedExpert(bool v);
    bool GetCudaSharedExpert();
    void SetHistoryCacheInCPU(bool v);
    bool GetLowMemMode();
    void SetCudaEmbedding(bool v);
    bool GetCudaEmbedding();
    bool GetCudaEmbeddingRequested();
    void SetCudaSlabMB(int mb);
    int GetCudaSlabMB();
    void SetMoeCudaCacheBytes(uint64_t bytes);
    uint64_t GetMoeCudaCacheBytes();
    void SetMoeCpuCacheBytes(uint64_t bytes);
    uint64_t GetMoeCpuCacheBytes();
    int GetThreads();
    bool GetKVCacheInCPU();
    bool GetHistoryCacheInCPU();
    void EnableAMX(bool enable);
    bool GetEnableAMX();
    void SetMaxTokens(int maxTokens);
    int GetMaxTokens();
    void SetPageLen(int pageLen);
    int GetPageLen();
    void SetGpuMemRatio(float ratio);
    float GetGpuMemRatio();
    AliveThreadPool *GetAlivePool();

    template<typename T, std::size_t Alignment>
    class alignedAllocator {
    public:
        using value_type = T;
        
        T* allocate(std::size_t n) {
            std::size_t size = n * sizeof(T);
            
            // 分配额外的内存用于对齐和存储原始指针
            std::size_t total_size = size + Alignment - 1 + sizeof(void*);
            void* raw_ptr = std::malloc(total_size);
            
            if (!raw_ptr) throw std::bad_alloc();
            
            // 计算对齐后的地址
            void* aligned_ptr = reinterpret_cast<void*>(
                (reinterpret_cast<std::uintptr_t>(raw_ptr) + sizeof(void*) + Alignment - 1) 
                & ~(Alignment - 1)
            );
            
            // 在对齐地址前存储原始指针
            *(reinterpret_cast<void**>(aligned_ptr) - 1) = raw_ptr;
            
            return static_cast<T*>(aligned_ptr);
        }
        
        void deallocate(T* p, std::size_t) noexcept {
            if (p) {
                // 获取原始指针并释放
                void* raw_ptr = *(reinterpret_cast<void**>(p) - 1);
                std::free(raw_ptr);
            }
        }
        
        template<typename U>
        struct rebind {
            using other = alignedAllocator<U, Alignment>;
        };
    };

    class MimoToolGrammar;

    struct GenerationConfig {
        int output_token_limit = -1; // 最多输出多少, <= 0代表无限制
        int output_token_least = 0; // 最低输出的多少
        int input_token_length = 0;
        // Internal scheduler marker: -1 ordinary call, 0 final prompt chunk,
        // positive means more prompt tokens remain. Never a sampling option.
        int prefill_chunk_remaining = -1;
        // Scheduler-owned causal requests never change to arbitrary visibility masks.
        bool causalServingCache = false;
        int last_n = 64; // 末尾last_n个token计入重复惩罚
        float repeat_penalty = 1.0f; // 重复惩罚系数，1.0代表不惩罚
        bool do_sample = false; // false表示贪心解码，保留前端的采样语义
        int top_k = 1; // top_k采样
        float top_p = 1.0; // top_p采样
        float temperature = 1.0; // 温度参数，一般在0.1 ~ 1.0之间，设大这个参数可以带来结果的多样性
        bool output_logits = false; // 是否返回logits
        bool enable_hash_id = false; // 给会话添加hash id
        bool add_special_tokens = true; // prompt添加special tokens（chatglm模型生效）
        std::multiset <int> stop_token_ids;
        std::shared_ptr<MimoToolGrammar> tool_call_grammar;
        int tool_call_grammar_state = 0;
        std::shared_ptr<const std::vector<uint32_t>> tool_call_token_mask;
        bool AllowsToolToken(int token) const {
            if (token < 0) return false;
            if (tool_call_token_mask && ((size_t)(token / 32) >= tool_call_token_mask->size() ||
                !((*tool_call_token_mask)[token / 32] & (uint32_t(1) << (token % 32))))) return false;
            return tool_call_allowed_token_ids.empty() || std::binary_search(
                tool_call_allowed_token_ids.begin(), tool_call_allowed_token_ids.end(), token);
        }
        bool tool_call_name_constraint_enabled = false;
        std::vector <std::string> tool_call_allowed_names;
        std::vector <std::string> tool_call_invoke_name_prefixes;
        std::string tool_call_name_terminator = "\"";
        bool tool_call_parameter_name_constraint_enabled = false;
        std::map <std::string, std::vector <std::string> > tool_call_allowed_parameter_names;
        std::vector <std::string> tool_call_parameter_name_prefixes;
        std::vector <int> tool_call_allowed_token_ids;
        // Emitted prefix snapshot; speculative branches advance a private copy.
        std::string tool_call_generated_text;
        bool tool_call_content_sampling_enabled = false;
        // Set on the per-step config after Kimi-K3 has drained DSpark's
        // scheduler-ahead queue. DSpark then samples from its batched target
        // verification logits while keeping target and draft caches aligned.
        bool tool_call_content_sampling_active = false;
        int tool_call_content_top_k = 1;
        float tool_call_content_top_p = 1.0f;
        float tool_call_content_temperature = 1.0f;

        // History is consumed only by repetition penalties. Keep every
        // non-unit value: CPU and model-specific samplers use different epsilons.
        bool NeedsTokenHistory() const {
            return repeat_penalty != 1.0f;
        }

        bool IsSimpleGreedy() const {
            if (tool_call_token_mask || !tool_call_allowed_token_ids.empty()) {
                return false;
            }
            if (fabs(repeat_penalty - 1) > 1e-8) {
                return false;
            }
            if (top_k > 1) {
                return false;
            }
            return true;
        }
    };

    void ApplyToolTokenMask(Data &logits, int row, const GenerationConfig &config);
    void ApplyToolTokenMasks(Data &logits, const std::vector<GenerationConfig> &configs);

    struct LastTokensUnit {
        int tot = 0;
        std::multiset <int> tokenSet;
        std::queue <int> tokenQueue;

        LastTokensUnit () {}

        LastTokensUnit (int tot) {
            Init(tot);
        }

        void Init(int tot) {
            this->tot = tot;
            tokenSet.clear();
            while (tokenQueue.size() > 0) {
                tokenQueue.pop();
            }
        }

        void Push(int id) {
            if (tokenQueue.size() == tot && tot > 0) {
                tokenSet.erase(tokenSet.find(tokenQueue.front()));
                tokenQueue.pop();
            }
            tokenQueue.push(id);
            tokenSet.insert(id);
        }
    };

    struct LastTokensManager {
        std::vector <LastTokensUnit> units;

        LastTokensManager () {}

        LastTokensManager (int batch, int lastN) {
            units.resize(batch);
            for (int i = 0; i < batch; i++) {
                units[i].Init(lastN);
            }
        }
    };

    struct LowBitConfig {
        int bit;
        float min, max;
        uint8_t zeroPoint;
        float scale;
        int type; // 0: 有zero点 1: 不需要zero点

        LowBitConfig(float min, float max, int bit, int type) {
            this->min = min;
            this->max = max;
            this->bit = bit;
            this->type = type;
            Reset();
        }

        LowBitConfig () {

        }

        void Reset() {
            /*if (type == 1) {
                this->scale = (max - min) / 15.0;
                return;
            }*/
            /*if (type == 1) {
                this->scale = std::max(fabs(max), fabs(min)) / 7.0;
                this->min = this->scale * (-7.0);
                return;
            }*/
            min = std::min(min, 0.f);
            max = std::max(max, 0.f);

            const float qmin = 0;
            const float qmax = (1 << bit) - 1;
            scale = (max - min) / (qmax - qmin);
            const float initial_zero_point = qmin - min / scale;
            zeroPoint = 0;
            if (initial_zero_point < qmin) {
                zeroPoint = qmin;
            } else if (initial_zero_point > qmax) {
                zeroPoint = qmax;
            } else {
                zeroPoint = static_cast<uint8_t>(std::round(initial_zero_point));
            }

            if (type == 1) {
                this->min = -this->scale * zeroPoint;
                return;
            }
        }

        uint8_t quantization(const float &realNumber) const {
            if (type == 0) {
                return (uint8_t) (std::min((double) ((1 << bit) - 1),
                                           (double) std::max(realNumber / scale + zeroPoint + 0.5, 0.0)));
            } else {
                return (uint8_t) (std::max(0.f, std::min(15.f, (realNumber - min) / scale + 0.5f)));
            }
        }

        float invQuantization(const uint8_t &qNumber) const {
            if (type == 0) {
                return (scale * ((float) qNumber - (float) zeroPoint));
            } else {
                return min + scale * qNumber;
            }
        }
    };

    enum DataType {
        FLOAT32 = 0, BFLOAT16 = 1, INT16 = 2, INT8 = 3, INT4 = 4, INT2 = 5, BIT = 6, FLOAT16 = 7,
        INT4_NOZERO = 8, // 不用zeroPoint的int4, floatValue = min + uint4Value * scale
        INT4_GROUP = 9, // 不用zeroPoint的int4, floatValue = min + uint4Value * scale, 且使用分组量化
        FP8_E4M3 = 10,
        INT2_GROUP = 11, // 不用zeroPoint的int2, floatValue = min + uint2Value * scale, 且使用分组量化
        BASE3_GROUP = 12, // 三元量化，-1 0 1
        INT32 = 13, // int32
        NVFP4 = 14, // packed fp4 e2m1 + compact e8m0 block scales
        FP4_E2M1 = 15, // KV-only: each page has packed E2M1 then E4M3 block-16 scales
        EXL3 = 16, // source EXL3 trellis + input/output scales; blockK=2*bits, blockM=projection count
        INT32PARAM = 100, // int32的参数，这种类型的数据永远存在CPU上
        FP8_E4M3_BLOCK_128 = 1000, // fp8e4m3, block = 128
        AWQ_4BIT_128 = 1001, // awq, bits = 4, group = 128
        INT4_PERCHANNEL = 1002, // int4, per channel量化
        FP8_E4M3_PERCHANNEL = 1003, // fp8, per channel量化
        INT4_GROUP128 = 1004, // int4, per group量化，group = 128
        INT8_PERCHANNEL = 1005, // int8, per channel量化
        NVFP4_BLOCK_16 = 1006, // packed fp4 e2m1, blockM = 16, inline float scale per block
        NVFP4_BLOCK_16_E8M0 = 1007, // packed fp4 e2m1, blockM = 16, inline e8m0 scale per block
        // Symmetric group-32 INT4. Four groups form one compact block:
        // [up to 4 * 16 packed INT4 bytes] [the corresponding BF16 scales].
        // The final partial block has no padding. The implicit zero point is 8.
        INT4_GROUP32 = 1008,
        // Internal NUMA layout for NVFP4 blockM=32 weights:
        // [16 packed fp4 bytes] [one inline E8M0 scale byte].
        NVFP4_BLOCK_32_E8M0 = 1009,
        // Compact, lossless safetensors NVFP4 layout. Packed E2M1 weights are
        // followed by planar raw E4M3 block-16 scales. Tensor-level dequant
        // multipliers are retained in Data::scales.
        NVFP4_BLOCK_16_E4M3 = 1010,
        // Internal NUMA layout: each 32-row tile stores packed block-16
        // weights, then FP32 scales, retaining gate/up row interleaving.
        NVFP4_BLOCK_16_PLANAR = 1011,
        // Internal CPU row layout: one FP32 global multiplier followed by
        // [8 packed E2M1 bytes, 1 raw E4M3 scale byte] per block of 16.
        NVFP4_BLOCK_16_E4M3_PACKED = 1012,
        // Resident Volta expert matrix: TurboMind s884 E2M1 stripes followed by FP16 scales.
        NVFP4_BLOCK_16_S884 = 1013,
        FP8_E4M3_MARLIN = 1014, // Resident 128x128 block-scaled expert, Marlin byte order.
        // Resident Volta expert matrix: pair-group uint4 s884 E2M1 + tile-contiguous uint16 E4M3 scales + per-tile FP32 global scales.
        NVFP4_BLOCK_16_S884_E4M3 = 1015,
        INF_INT8_PERCHANNEL = 2000, // 推理用的int8, per channel量化
        INF_INT8_GROUP128 = 2001, // 推理用的int8, per group量化，group = 128
        INF_INT8_GROUP32 = 2002, // 推理用的int8, per group量化，group = 32
        DATA_GGUF_FORMAT = 9999, DATA_GGUF_FORMAT_END = 19999, // [DATA_GGUF_FORMAT, DATA_GGUF_FORMAT_END]之间为GGUF格式的数据，ggml_type = type - DATA_FFUF_FORMAT
        DATA_AUTO_NONE = 99999, DATA_AUTO_LINEAR, DATA_AUTO_EMBEDDING, DATA_AUTO_CONV,
        DATA_AUTO_SOURCE // auto keeps scaled FP8 source weights, otherwise uses FLOAT16
    };

    std::string GetDataTypeName(DataType type);

    size_t GetDataBytes(DataType type, size_t rows, size_t columns);
    constexpr size_t INT4_GROUP32_GROUP_SIZE = 32;
    constexpr size_t INT4_GROUP32_PACKED_BYTES = 16;
    constexpr size_t INT4_GROUP32_BLOCK_GROUPS = 4;

    // INT4_GROUP32 keeps four packed groups together before their four scales.
    // These helpers also handle the final 1-3 group block without padding.
    inline size_t GetInt4Group32DataOffset(size_t group, size_t groups) {
        (void)groups;
        const size_t block = group / INT4_GROUP32_BLOCK_GROUPS;
        const size_t inBlock = group % INT4_GROUP32_BLOCK_GROUPS;
        return block * INT4_GROUP32_BLOCK_GROUPS *
                   (INT4_GROUP32_PACKED_BYTES + sizeof(uint16_t)) +
               inBlock * INT4_GROUP32_PACKED_BYTES;
    }

    inline size_t GetInt4Group32ScaleOffset(size_t group, size_t groups) {
        const size_t block = group / INT4_GROUP32_BLOCK_GROUPS;
        const size_t inBlock = group % INT4_GROUP32_BLOCK_GROUPS;
        const size_t blockBegin = block * INT4_GROUP32_BLOCK_GROUPS;
        const size_t blockGroups = std::min(
            INT4_GROUP32_BLOCK_GROUPS, groups - blockBegin);
        return block * INT4_GROUP32_BLOCK_GROUPS *
                   (INT4_GROUP32_PACKED_BYTES + sizeof(uint16_t)) +
               blockGroups * INT4_GROUP32_PACKED_BYTES +
               inBlock * sizeof(uint16_t);
    }

    size_t GetNVFP4WeightBytes(size_t rows, size_t columns);
    size_t GetNVFP4ScaleBytes(size_t rows, size_t columns, int blockK, int blockM);
    size_t GetNVFP4StorageBytes(size_t rows, size_t columns, int blockK, int blockM);
    uint8_t *GetNVFP4ScaleData(Data &data);
    const uint8_t *GetNVFP4ScaleData(const Data &data);
    float NVFP4E8M0ScaleToFloat(uint8_t v);
    constexpr int NVFP4_PLANAR_TILE_ROWS = 32;
    #ifdef __CUDACC__
    __host__ __device__
    #endif
    inline size_t NVFP4PlanarWeightOffset(int row, int blocks, int block = 0) {
        return size_t(row / NVFP4_PLANAR_TILE_ROWS) * NVFP4_PLANAR_TILE_ROWS * blocks * 12 +
            (size_t(row % NVFP4_PLANAR_TILE_ROWS) * blocks + block) * 8;
    }
    #ifdef __CUDACC__
    __host__ __device__
    #endif
    inline size_t NVFP4PlanarScaleOffset(int row, int blocks, int block = 0) {
        return size_t(row / NVFP4_PLANAR_TILE_ROWS) * NVFP4_PLANAR_TILE_ROWS * blocks * 12 +
            size_t(NVFP4_PLANAR_TILE_ROWS) * blocks * 8 +
            (size_t(row % NVFP4_PLANAR_TILE_ROWS) * blocks + block) * sizeof(float);
    }
    void PackCompactE4M3NVFP4Block16Rows(
        int rows, int columns, const uint8_t *weights,
        const uint8_t *scaleBytes,
        const std::vector<float> &globalScales,
        int blockK, int blockM, uint8_t *destination,
        int destinationRowStart, int destinationRows,
        bool crossSwiglu = false, bool planar = false, bool compactScales = false);
    void ConvertCompactE4M3NVFP4ToBlock16(
        Data &data, bool crossSwiglu = false);

    enum DataDevice {
        CPU = 0, CUDA = 1
    };

    struct DiskWeightPart {
        std::string fileName;
        long long fileOffset = 0;
        uint64_t bytes = 0;
        DataType sourceDataType = DataType::FLOAT32;
        std::vector <int> dims;
        bool isScalePart = false;
        uint64_t scaleOffset = 0;
    };

    enum WeightType {
        NONE = 0, LINEAR = 1, EMBEDDING = 2, CONV2D = 3, CONV1D = 4, AUTO = 99999
    };

    enum TensorParallelLayoutType {
        TP_LAYOUT_NONE = 0,       // 不使用 tensor parallel 布局，按普通单份张量处理
        TP_LAYOUT_REPLICATED = 1, // 多卡各持有一份完整副本
        TP_LAYOUT_SHARDED = 2     // 多卡沿 tpAxis 切分，每卡只持有部分数据
    };

    enum TensorParallelLinearType {
        TP_LINEAR_NONE = 0,
        TP_LINEAR_ROW = 1,
        TP_LINEAR_COLUMN = 2
    };

    enum TensorParallelPackType {
        TP_PACK_NONE = 0,
        TP_PACK_GATEUP = 1,
        TP_PACK_QKV = 2
    };

    struct FileMmap {
    public:
        FileMmap(const std::string &path);
        ~FileMmap();

        char *data;
        size_t size;
    };

    struct ModelLoader {
        ModelLoader(const char *buffer, size_t size) : data(buffer), size(size), ptr(buffer) {}

        int64_t tell() const { return ptr - data; }

        void seek(int64_t offset, int whence);

        template <typename T>
        T read_basic() {
            T obj = *(T *)ptr;
            ptr += sizeof(T);
            return obj;
        }

        std::string ReadString();
        int ReadInt();
        float ReadFloat();
        uint8_t* ReadBytes(uint64_t bytes);

        const char *const data;
        size_t size;
        const char *ptr;
    };

    class PagedCacheManager;
    struct KvMemConfig;
    class KvMemCache;

    class Data {
    public:
        bool isFake = false; // 没有创建空间，指向别的data（无需销毁）

        long long cacheUid = 0; // 用来标注Cache id
        bool isKVCache = false; // 是否是KV Cache TODO: 做一些KVCache的管理
        // Naive DSA: the key row ends in 128 E4M3 values + FP32 scale,
        // padded to 144 bytes so the main attention row remains aligned.
        bool kvCacheFp8Indexer = false;
        bool isLinearAttention = false; // 是否是线性attention的缓存（永远保持同样的形状）
        bool isLinearAttentionTransposed = false; // 线性attention recurrent state是否物理存成[V,K]

        // Paged KV Cache的相关信息
        // 当isKVCache = true且isPagedKVCache = true时，下面这些信息才有意义
        bool isPagedKVCache = false; // 是否是分片的KV Cache
        // Optional request-owned sparse KV storage; pageIndex is a borrowed view.
        std::shared_ptr<const KvMemConfig> kvMemConfig;
        std::shared_ptr<KvMemCache> kvMemCache;
        // Optional lifetime lease for model-owned, borrowed KV storage.
        std::shared_ptr<void> kvStorageOwner;
        int pageLen = 128; // 每个page的长度（token数）
        PagedCacheManager *pagedKVCacheData = nullptr; // 存储kv cached的数据，shape为 [maxPages, pageLen, numHeads, headDim]
        std::vector <int> pageIndex; // 目前使用的Index编号
        int lastPageLen = 0; // 最后一个Page中使用了多少长度

        bool lockInCPU = false; // 如果lock在CPU上，那么不允许移动到其余设备
        WeightType weightType = WeightType::NONE; // 权重类型，NONE代表非权重（或未知权重）

        DataType dataType = DataType::FLOAT32; // 数据类型
        int unitSize, unitSizeDiv = 1; // 单个元素的字节数 = unitSIze / unitSizeDiv

        std::vector <int> dims; // 数据形状
        std::vector <uint64_t> strides; // 跨度

        uint64_t expansionSize = 0; // 扩容后的尺寸
        uint64_t expansionBytes = 0; // 扩容后的字节数
        std::vector <int> expansionDims; // 预扩容的形状
        uint8_t *cpuData = nullptr; // 数据指针

	    void *cudaData = nullptr;
        // Optional eager scratch owner; model weights, KV and graph buffers
        // must never opt in. Allocation slices retain this owner independently.
        std::shared_ptr<CudaWorkspace> cudaWorkspace;
        bool cudaDataBorrowed = false; // cudaData points into another owner and should not be freed directly
        // Set only when this object owns entries in the DeepSeek-V4 CUDA
        // route-table registry, so ordinary temporary tensors can skip the
        // registry mutex in their destructor.
        bool hasDeepSeekV4RouteTableCache = false;
        mutable bool hasSm70PackedWeights = false;
        std::vector <void*> extraCudaData;
        std::vector <void*> extraCudaHalfData;

        void *deviceData = nullptr;
        std::vector <void*> extraDeviceData;

        DataDevice dataDevice = DataDevice::CPU;
        std::vector <int> dataDeviceIds;

        // 以下参数用于量化，对FLOAT数据不适用
        int perChannelAxis = -1; // 沿哪个轴分通道量化，-1代表没有分通道
        int group = -1, groupCnt = -1; // 分组量化，group代表组数，groupCnt代表每组有多少个元素，-1代表不使用分组量化

        // FP8的分组量化， [blockK, blockM]的小矩阵为一组
        int blockK = -1, blockM = -1;

        // 以下为每个通道/分组的量化参数
        // 1. 若不使用分通道量化，那么总组数 = 1
        // 2. 若使用分通道量化，那么总组数 = 通道数
        // 3. 若使用分组量化，那么总组数 = 通道数 * 组数(group)
        std::vector <LowBitConfig> perChannelsConfigs; // perChannelsConfigs[i]代表第i个通道的min, max; 如果没有分通道，perChannelsConfigs[0]代表全局min, max
        std::vector <float> scales, mins;
        std::vector <int> zeros;
        std::vector <int> weightSum; // 作为权重时，有时候需要存一些和加速计算
        // Lazily materialized effective FP32 block scales for the compact
        // E4M3 NVFP4 CPU path. CUDA keeps using the raw one-byte scales. The
        // vector belongs to the weight so queued worker tasks retain a stable
        // data pointer until they finish.
        std::vector <float> cpuNVFP4Scales;

        std::vector <uint16_t> halfScales; // 某些量化方式使用float16的scales

        bool isModelWeight = false; // 是否是模型权重
        std::string name; // weightName
        std::string fileName;
        long long filePos;
        std::shared_ptr<FileMmap> mapFile;
        bool isDiskWeight = false; // 权重仅保留磁盘位置，计算时按需读取
        std::vector <DiskWeightPart> diskWeightParts;

        bool directMemory = false; // 直接分配/释放Memory，不经过缓存
        // Original model weights consumed by a packed backend. Group source
        // allocations by layer so retiring the last source returns its slab.
        bool cudaRepackSource = false;

        bool multiDeviceData = false;
        std::map <int, Data*> multiDeviceDatas;

        TensorParallelLayoutType tpLayout = TP_LAYOUT_NONE;
        int tpAxis = -1;
        std::vector <int> tpGlobalDims;
        std::map <int, std::vector <std::pair <int, int> > > tpRanges;
        TensorParallelLinearType tpLinearType = TP_LINEAR_NONE;
        TensorParallelPackType tpPackType = TP_PACK_NONE;
        int tpQHeads = 0;
        int tpKVHeads = 0;
        int tpHeadDim = 0;
        int tpSplitUnit = 0;

        int weightId;
        bool isRegistered = false;

        bool isBasaltWeight = false; // Select archive-specific prefill defaults for this weight.
        bool isGGUFData = false; // gguf格式的数据
        void *ggmlTensor = nullptr;
        int ggmlType = -1;
        bool IsRepacked = false;
        // CUDA-only in-place NVFP4 row-major codes + tiled E4M3 scales.
        bool cudaNativeNvfp4Layout = false;
        bool disableGGUFRepack = false;
        bool forceGGUFFp32Dequant = false;

        std::vector <uint8_t*> numasData; // numa数据
        // Registered host-MoE shards may use one unbound CPU domain.
        bool hostMoeUnbound = false;
        // True only when RegisterNumas has verified that every inline E8M0
        // scale in an NVFP4 block32 shard can absorb the kernel's 2^64
        // compensation without overflow.  Unknown and ineligible weights
        // remain false and use the generic scale path.
        bool numasNVFP4AllScalesFuseMagic = false;
        bool isPinned = false; // 是否使用pinned memory (page-locked)

        std::vector <int> cpuIntDatas; // 锁定在cpu上的int数据
        
        Data () {};

        Data (DataType type);

        Data (DataType type, const std::vector <int> &dims); // 构造函数

        Data (DataType type, int ggmlType, const std::vector <int> &dims); // ggml类型

        Data (DataType type, const std::vector <int> &dims, DataDevice device, void *ptr); // 构造函数，使用已有数据地址的Fake data

        // 构造函数，创建好之后从data复制数据
        // data中是原始数据，如果type不是float那么需要量化
        Data (DataType type, const std::vector <int> &dims, const std::vector <float> &data);

        ~Data(); // 析构函数

        Data (const Data &ori); // 深拷贝

        void CreateFromOriData(WeightType weightType, DataType oriDataType, uint8_t *oriData, float *oriMins, float *oriScales, 
                int groupCnt = -1, int blockK = -1, int blockM = -1); // 从oriData中创建

        void CopyFrom(const Data &ori); // 复制

        void FakeFrom(const Data &ori, size_t offset); // 将data指针指向ori的data + offset，delete时不销毁

        uint64_t GetBytes() const; // 获取总字节数

        void Allocate(); // 分配内存

        void Allocate(bool zero); // 分配内存，zero=false 时跳过清零

        void Allocate(float v); // 分配内存并初始化

        void Expansion(const std::vector <int> &dims); // 预扩容到相应尺寸

        void MallocSpace(uint64_t size, bool zero = true); // 在设备上分配

        void FreeSpace(); // 回收设备上的内存

        void UpdateUnitSize(); // 更新unitSize

        void Resize(const std::vector <int> &dims); // 更改尺寸

        void Reshape(const std::vector <int> &dims); // 更改尺寸,但不修改数据

        uint64_t Count(int i) const; // dims[i] * strides[i]

        void PrintShape() const; // 输出形状

        std::vector<int> Shape() const; 

        void Print(const std::string &name = "") const; // 输出

        void CalcWeightSum(); // 计算WeightSum

        void ToDevice(DataDevice device, bool copyData = true); // 移动到指定device

        void ToDevice(DataDevice device, const std::vector <int> &deviceIds, bool copyData = true); // 移动到指定device

        void ToDevice(void *device, bool copyData = true);

        void ToCudaTemporary(const std::vector <int> &deviceIds, bool copyData, void *stream = nullptr); // 临时移动到cuda

        void FreeCudaTemporary(const std::vector <int> &deviceIds, bool copyData); // 销毁临时移动到cuda的数据

        void Repack(); // 重新打包数据，便于计算

        void SetMapFile(std::shared_ptr<FileMmap> file) {
        	mapFile = file;
        }

        void SetKVCache();

        // 计算形成Fastllm格式需要多少Bytes
        uint64_t GetFastllmFormateBytes();

        // 导出成Fastllm格式
        void ExportFastllmFormat(uint8_t *bytes);

        // 从Fastllm格式中创建
        void CreateFromFastllmFormat(uint8_t *datas, uint64_t len);

        // 普通类型：直接返回dataType, GGUF类型：返回dataType + ggmltype
        DataType GetDataType();

        // 当前权重作为linear的weight时，输入应该是什么类型
        DataType GetLinearActDataType(int batchSize);

        bool IsTensorParallel() const;
        bool IsTensorParallelReplicated() const;
        bool IsTensorParallelSharded() const;
        void ClearTensorParallelLayout();
        void ResetMultiDeviceState();
    };

    // Non-owning match anchor. A node ID plus physical generation prevents
    // stale anchors from being revived after eviction or allocator reuse.
    struct PagedPrefixMatch {
        uint64_t nodeId = 0;
        int pageId = -1, pages = 0;
        long long generation = 0;
    };

    struct PagedPrefixPath {
        const PagedCacheManager *manager = nullptr;
        PagedPrefixMatch anchor;
        uint64_t bindingVersion = 0;
        std::vector<int> pageIds; // Metadata only; does not acquire references.
    };

    struct CacheTrieNode {
        int pageId = -1;
        long long timestamp = 0;
        long long lastAccess = 0;
        bool evictable = false;
        std::string extraKey; // Full media/position identity; empty for text.
        std::unordered_map<uint64_t, CacheTrieNode*> children;
        CacheTrieNode *parent = nullptr;
        uint64_t edgeHash = 0;
        // 【页的身份】这一页的**页键**，与
        // 包含当前页及此前所有页的身份，不能只用 children 的单页 edgeHash。
        // Following SGLang `rust/sglang-radix-tree/src/node.rs:166` (`pub key: K`) and
        // `:177` 的 `pub hash_value: Option<Vec<String>>`：**身份挂在节点上**，
        // 使"页被回收/搬走/搬回"时能反问出这一页是谁。
        // 纯新增字段 + 纯新增写入，不参与任何既有判断 ⇒ 零行为变更。
        uint64_t pageHash = 0;
        // Owned event recorded after the writes on this page's producer stream.
        std::shared_ptr<void> producerEvent;
        uint64_t nodeId = 0;
        // Child lookup helpers with the upstream node interface, over the
        // single children map this cache manager maintains.
        bool HasChildren() const { return !children.empty(); }
        CacheTrieNode *FindChild(uint64_t hash) const {
            auto it = children.find(hash);
            return it == children.end() ? nullptr : it->second;
        }
        void AddChild(CacheTrieNode *child) { children[child->edgeHash] = child; }
        void EraseChild(uint64_t hash) { children.erase(hash); }
    };

    // 一个带PageCache功能的Data，可以管理多个PageCache
    class PagedCacheManager : public Data {
        public:
            enum PagedCacheManagerType {
                PAGED_CACHE_MANAGER_TYPE_KV_CACHE = 0,
                PAGED_CACHE_MANAGER_TYPE_MLP_CACHE = 1
            };

            // 类型
            PagedCacheManagerType type;

            // 页长
            int pageLen;

            // 最大页数
            int maxPages;

            // 空闲页双池：freePages 不在 Trie 中，triePages 在 Trie 中但未被引用
            std::vector<int> freePages;
            std::vector<int> triePages;
            std::unordered_set<int> freePagesSet;
            std::unordered_set<int> triePagesSet;
            std::mutex pageIndexLocker;

            // Optional per-page payload. Its rows follow the same physical page
            // IDs, references and copy-on-write operations as the primary cache.
            std::unique_ptr<Data> auxiliaryPages;

            int FreePageCount() const {
                if (deferredRecycleEnabled) {
                    // Trie pages require a completed D2H/host-owner transfer.
                    // The reserve is protected for a victim replacement, not
                    // ordinary allocation; counting it would admit a request
                    // even when every other page is pinned.
                    return (int)freePages.size();
                }
                return (int)freePages.size() + (int)triePages.size();
            }
            int ReadyFreePageCount() const { return FreePageCount(); }

            // 每个页面的使用时间戳
            std::vector<long long> pageTimestamp;
            long long currentTimestamp = 0;

            // 每个页面的引用计数
            std::vector<int> pageRefCount;
            // Set by the model on its actual producer threads before Record.
            // Each trie node retains the event for its own recorded contents.
            std::shared_ptr<void> recordProducerEvent;

            // Deferred recycle transfers a victim out of the GPU cache while
            // retaining a migration lease until the spill owner completes.
            struct RecycleRequestIdentity {
                uint64_t requestId = 0;
                uint64_t requestGeneration = 0;
                std::string cacheIdentity;
                std::shared_ptr<const void> ownerLease;
                bool Valid() const noexcept {
                    return requestId != 0 && requestGeneration != 0 &&
                        !cacheIdentity.empty() && ownerLease != nullptr;
                }
            };
            struct RecycleTicket {
                int pageIndex = -1;
                uint64_t pageHash = 0;
                uint64_t parentHash = 0;
                uint64_t pageOrdinal = 0;
                std::string extraKey;
                uint64_t generation = 0;
                std::shared_ptr<void> producerEvent;
                uint64_t serial = 0;
                RecycleRequestIdentity requestIdentity;
                bool terminal = false;
                bool success = false;
                std::string failureReason;
            };

            bool deferredRecycleEnabled = false;
            int recycleReservePage = -1;
            uint64_t nextRecycleSerial = 0;
            struct PendingRecycle {
                std::shared_ptr<RecycleTicket> ticket;
                int pageIndex = -1;
                uint64_t pageHash = 0;
            };
            std::unordered_map<uint64_t, PendingRecycle> pendingRecycleTickets;
            std::unordered_set<int> pendingRecyclePages;
            std::unordered_set<int> quarantinedRecyclePages;
            std::unordered_set<uint64_t> failedRecycleSerials;
            std::unordered_map<uint64_t, std::shared_ptr<RecycleTicket>> failedRecycleTickets;

            // 【回收前钩子】
            // Modeled after vLLM `OffloadingManager` (`vllm/v1/kv_offload/base.py:234`):
            // 页池不认识模型、也不认识"内存层"，所以**只负责在回收一页之前问一声**；
            // 由模型层（qwen3_5）注册进来的回调去决定要不要把内容搬走、搬到哪。
            // 第 2 步："显存腾位置时搬进内存（不许扔）"，这里就是那个"腾位置"的出口。
            // **未注册时什么都不做** ⇒ 行为与既有实现逐字节相同（零行为变更）。
            // 参数：(页号, 该页身份 pageHash, 迁移 ticket)。页内容由注册方
            // 自行从 cudaData 取；迁移完成后必须调用 CompleteRecyclePage。
            std::function<void(int, uint64_t, const std::shared_ptr<RecycleTicket>&)> onRecyclePage;

            // EnableDeferredRecycle reserves one GPU page for the next victim
            // migration. The reserve is absent from freePages and excluded from
            // deferred FreePageCount because it is reserved for migration.
            void EnableDeferredRecycle();
            void DisableDeferredRecycle();
            void CompleteRecyclePage(const std::shared_ptr<RecycleTicket> &ticket,
                                     bool success, const char *failureReason = nullptr);
            // Dispatch victim transfers until the manager can provide this
            // absolute ready-page target. No condition-variable wait occurs
            // here: false requires scheduler retry after the worker completes
            // host ownership.
            bool PrepareFreePages(int count,
                                  const RecycleRequestIdentity &identity);
            bool PrepareFreePages(int count) {
                return PrepareFreePages(count, RecycleRequestIdentity{});
            }
            // True only when no ready page, in-flight migration, or eligible
            // trie victim remains. Pending D2H/host work is still recoverable.
            bool DeferredRecycleCapacityUnavailable(int count);

            // 【页写好就通知】
            // 为什么必须在这个时刻、而不是回收时刻：<br>
            //   回收那一刻页可能已经"回到空闲池"，随时会被别人重写 ⇒ 那时再读显存
            //   拿到的内容不可靠。页**刚写进 trie** 时内容才确定、且还没可能被人拿走。
            //   SGLang 的物理前提同此：节点上的 `host_value` 是在写入该节点时备份的。
            // 全程只读、不改任何既有判断；未注册 ⇒ 零行为变更。
            std::function<void(int, uint64_t)> onRecordPage;
            // Caller holds pageIndexLocker, as for pageRefCount.
            bool HasSharedPages() const { return sharedPageCount != 0; }
            CacheTrieNode *FindTrieNodeLocked(int pageIndex) const {
                auto it = pageToTrieNode.find(pageIndex);
                return it == pageToTrieNode.end() ? nullptr : it->second;
            }

            // Trie树缓存管理
            CacheTrieNode *trieRoot = nullptr;
            std::unordered_map<int, CacheTrieNode*> pageToTrieNode;

            void SetMaxPages(int maxPages);
            int GetUnusedPageIndex(bool pick, bool onlyFree,
                                   const RecycleRequestIdentity &identity);
            int GetUnusedPageIndex(bool pick, bool onlyFree = false) {
                return GetUnusedPageIndex(pick, onlyFree, RecycleRequestIdentity{});
            }
            void ExtendPageIndices(std::vector<int> &pages, int total);
            bool TryExtendFreePages(std::vector<int> &pages, int total, int spare);
            bool MatchesPinnedPrefix(const std::vector<int> &pages, int count, long long generation);
            // KVPAIR pair allocation (FASTLLM_PAGED_KV_PAIR_ALLOC=1, default off; non-deferred recycle only).
            // K and V managers of one layer/rank must hand out equal page ids, but other threads (SSD D2H lease
            // release, import) change K and V one after the other, so two separate GetUnusedPageIndex calls can
            // return different ids. With a partner set, the first manager asked picks a page claimable in BOTH
            // under both locks, takes it, and reserves it in the partner for the same thread; the partner's next
            // allocation on that thread returns the reserved page. Releasing a page whose partner reservation is
            // still unconsumed cancels the reservation.
            std::atomic<PagedCacheManager*> pairPartner{nullptr};   // set once by PairPagedCacheManagers
            struct PairReservation { int page; std::thread::id owner; };
            std::deque<PairReservation> pairReserved;   // guarded by pageIndexLocker
            unsigned long long pairAllocs = 0, pairConsumed = 0, pairCancelled = 0, pairFallbacks = 0;
            int PairAllocate();
            bool PairClaimableLocked(int page) const;
            void PairClaimLocked(int page);
            bool ReleaseLocked(int pageIndex);   // caller holds pageIndexLocker
            void ReleasePairedLocked(const std::vector<int> &pageIndices);   // caller holds both locks
            // Append-preview support: claims `count` pages in both managers and reserves each of them for the
            // calling thread in BOTH managers (FIFO), so the following K and V GetUnusedPageIndex(true) calls on
            // this thread return exactly these ids. Returns false (nothing reserved) when not paired or deferred.
            bool PairReserveForThread(int count, std::vector<int> &pages);

            // KVPAIR diagnostics: used only on the page-reservation failure path and by the opt-in
            // FASTLLM_PAGED_KV_PAIR_CHECK=1 check. K and V managers of one layer must hand out equal page ids.
            std::string PageStateString(int page) {
                std::lock_guard<std::mutex> guard(this->pageIndexLocker);
                std::string out = "free=" + std::to_string(freePages.size()) + " trie=" + std::to_string(triePages.size()) +
                    " max=" + std::to_string(maxPages) + " pending=" + std::to_string(pendingRecyclePages.size()) +
                    " quarantined=" + std::to_string(quarantinedRecyclePages.size()) + " page=" + std::to_string(page);
                if (page >= 0 && page < (int)pageRefCount.size())
                    out += " ref=" + std::to_string(pageRefCount[page]) + " ts=" + std::to_string(pageTimestamp[page]) +
                        " in_free=" + std::to_string((int)freePagesSet.count(page)) + " in_trie=" +
                        std::to_string((int)triePagesSet.count(page)) + " trie_node=" + std::to_string((int)pageToTrieNode.count(page));
                return out;
            }
            // First difference between this manager and its pair (empty when equal), checked under both locks.
            std::string PairDiff(PagedCacheManager &other) {
                std::unique_lock<std::mutex> a(this->pageIndexLocker, std::defer_lock), b(other.pageIndexLocker, std::defer_lock);
                std::lock(a, b);
                if (freePagesSet != other.freePagesSet) return "free_set size " + std::to_string(freePagesSet.size()) + "/" + std::to_string(other.freePagesSet.size());
                if (triePagesSet != other.triePagesSet) return "trie_set size " + std::to_string(triePagesSet.size()) + "/" + std::to_string(other.triePagesSet.size());
                if (freePages != other.freePages) return "free_order";
                if (pageRefCount != other.pageRefCount) {
                    for (size_t i = 0; i < pageRefCount.size() && i < other.pageRefCount.size(); ++i)
                        if (pageRefCount[i] != other.pageRefCount[i])
                            return "ref page=" + std::to_string(i) + " " + std::to_string(pageRefCount[i]) + "/" + std::to_string(other.pageRefCount[i]);
                    return "ref size";
                }
                if (pageToTrieNode.size() != other.pageToTrieNode.size())
                    return "trie_nodes " + std::to_string(pageToTrieNode.size()) + "/" + std::to_string(other.pageToTrieNode.size());
                for (int page : triePages) {
                    if (page >= 0 && page < (int)pageTimestamp.size() && page < (int)other.pageTimestamp.size() &&
                        pageTimestamp[page] != other.pageTimestamp[page])
                        return "trie_ts page=" + std::to_string(page) + " " + std::to_string(pageTimestamp[page]) + "/" + std::to_string(other.pageTimestamp[page]);
                }
                return "";
            }
            void EvictTrieSubtree(CacheTrieNode *node);
            void ReleasePageIndex(int pageIndex);
            void ReleasePageIndices(const std::vector<int> &pageIndices);
            void Pick(std::vector<int> &pageIds);
            // Same protection as Pick; caller already holds pageIndexLocker
            // (onRecordPage runs inside Record's critical section).
            void PickLocked(const std::vector<int> &pageIds);

            // Rolling multiplier of HashTokenPage (callers extend page hashes incrementally).
            static constexpr uint64_t TokenHashMultiplier = 1000000007ULL;
            static uint64_t HashTokenPage(const int *tokens, int len);
            static uint64_t HashTokenPrefixPage(uint64_t parentHash, const int *tokens,
                                                int len, const std::string &extraKey = "");
            void Record(const std::vector<int> &tokens, const std::vector<int> &pages,
                        const std::vector<std::string> *extraKeys = nullptr);
            // Same publication path, but over an explicit token range. The
            // asynchronous L1 publisher uses this so a boundary snapshot can be
            // recorded later without copying the request's full token vector.
            void RecordRange(const int *tokens, size_t tokenCount,
                             const std::vector<int> &pages,
                             const std::vector<std::string> *extraKeys = nullptr);
            // RECORDOPT (FASTLLM_QWEN35_RECORD_FAST=1, default off): page
            // hashes of one token range, computed once by the model and reused
            // by every manager that records the same range in one checkpoint.
            // Every value is the same value RecordRange computes inline, so a
            // prehashed record publishes byte-identical trie content.
            struct PageHashes {
                const int *tokens = nullptr;
                size_t tokenCount = 0;
                int pageLen = 0;
                const std::vector<std::string> *extraKeys = nullptr;
                bool withPrefix = false;
                std::vector<uint64_t> pageHash;   // HashPrefixExtra(HashTokenPage(page), extra)
                std::vector<uint64_t> prefixHash; // rolling chain; valid when withPrefix
            };
            static void PreparePageHashes(PageHashes &out, const int *tokens, size_t tokenCount,
                                          int pageLen, const std::vector<std::string> *extraKeys,
                                          bool withPrefix);
            // Same publication path as RecordRange. Falls back to the inline
            // computation (identical result) whenever hashes do not describe
            // exactly this token range, page length and callback set.
            void RecordRangePrehashed(const int *tokens, size_t tokenCount,
                                      const std::vector<int> &pages,
                                      const std::vector<std::string> *extraKeys,
                                      const PageHashes &hashes);
            void RecordRangeImpl(const int *tokens, size_t tokenCount,
                                 const std::vector<int> &pages,
                                 const std::vector<std::string> *extraKeys,
                                 const PageHashes *prehashed);
            // 【一本账·截断可观测】Query 的可选出参。
            //   默认 nullptr ⇒ **零行为变更**。
            //   为什么需要它：Query 遇到"哈希不命中 / extraKey 不符 / page 已释放 /
            //   页被覆盖"时都是**静默 break**（见 fastllm.cpp 里的 Query 实现），
            //   调用方只拿到"命中了几页"，**无法区分"本来就只有这么多"还是"被回收截断"**
            //   ⇒ 命中变短时日志里一个字都没有（这正是"两本账各管一层"留下的盲区）。
            struct QueryResult {
                int matchedPages = 0;
                bool truncated = false;        // 是否提前停（还有页没走到就断了）
                const char *reason = "";       // 断链原因（静态字符串，便于日志直接用）
                uint64_t evictionEpoch = 0;    // 本次查询时页账本的"淘汰世代"
            };
            void Query(const std::vector<int> &tokens, std::vector<int> &cachedPageIds,
                       const std::vector<std::string> *extraKeys = nullptr,
                       QueryResult *out = nullptr, bool pick = false);
            void QueryPagePositions(const std::vector<int> &tokens,
                                    std::vector<int> &pageIds,
                                    const std::vector<std::string> *extraKeys = nullptr,
                                    int maxPages = -1, bool pick = false);
            // 页账本的"淘汰世代"：任何时候有页因为"给别的请求腾地方"而离开 Trie 就 +1
            // （叶子淘汰、子树淘汰、整池重置）。只在 pageIndexLocker 内自增，单向前进。
            // 用途：让模型侧能说清"这份快照写完之后，页账本被淘汰过几次"（**只观测、不作废**
            // —— 精确性已由 maxCachedLen 夹取保证）。
            uint64_t evictionEpoch = 0;

            // Upstream prefix-preview interface (text pages only: the hashes are
            // HashTokenPage values, which equal this trie's edge hashes when a page
            // has no extra key). Hashes belong to an immutable, caller-validated
            // query. These methods neither allocate KV nor acquire page references.
            int PreviewPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match);
            // Reuse hashes across layers/ranks. A match belongs to this exact
            // immutable query; a stale cache generation falls back to the trie.
            // pick=true acquires the reported pages under the same lock as the
            // lookup (see Query), so a background allocation cannot reclaim them.
            void QueryPrefix(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match,
                             std::vector<int> &cachedPageIds, bool pick = false);
            void RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages);
            void RecordPrefix(const std::vector<uint64_t> &hashes, const std::vector<int> &pages, size_t completePages);
            bool PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                               std::vector<int> &unreferenced);
            bool PreviewUnreferencedPrefixPages(const PagedPrefixMatch &match, int pages,
                                               std::vector<int> &unreferenced, PagedPrefixPath &path);
            // Materialize free pages in the same order used by allocation.
            // This may evict unreferenced cache entries, but never reserves pages.
            void PreviewUnusedPageIndices(int count, std::vector<int> &pages);
            bool IsCachedPage(int pageIndex, long long generation);
            // Models with bounded companion state register exact restorable
            // boundaries. Prefer reclaiming unused suffixes beyond those
            // boundaries; ordinary paged caches retain their existing LRU.
            void RegisterPrefixCheckpoint(int pageIndex, long long generation);
            void ReleasePrefixCheckpoint(int pageIndex, long long generation);
            struct CacheStatistics {
                size_t capacityPages = 0, freePages = 0, unusedCachedPages = 0;
                uint64_t pressureEvictedPages = 0;
            };
            CacheStatistics CacheStats();

        private:
            uint64_t nextTrieNodeId = 0;
            CacheTrieNode *FindPrefixLocked(const std::vector<uint64_t> &hashes, PagedPrefixMatch &match);
            std::set<std::pair<long long, int>> evictableLeaves;
            std::set<std::pair<long long, int>> unrestorableLeaves;
            std::unordered_map<int, int> prefixCheckpoints;
            bool requirePrefixCheckpoints = false;
            int sharedPageCount = 0;
            uint64_t prefixBindingVersion = 0;
            void UpdateEvictableLeaf(CacheTrieNode *node);
            void TouchTrieNode(CacheTrieNode *node, long long access);
            void RemoveTriePage(int pageIndex);
            void PrepareFreePagesLocked(int count);
            int TakeFreePageLocked();
            uint64_t pressureEvictedPages = 0;
    };

    struct PartitionLinkNode {
        std::pair <int, int> *cur = nullptr;
        PartitionLinkNode *next = nullptr;
        PartitionLinkNode *prev = nullptr;
        int id = -1;

        PartitionLinkNode *Skip(int t) {
            PartitionLinkNode *ret = this;
            while (t--) {
                if (ret != nullptr) {
                    ret = ret->next;
                }
            }
            return ret;
        }
    };

    struct Tokenizer {
        enum TokenizerType {
            BPE = 0,
            NORMAL = 1,
            QWEN = 2,
            GLM = 3,
            BERT = 4,
            UNIGRAM = 5
        };

        struct TrieNode {
            int tokenId;
            float score;
            std::map <int, TrieNode*> next;
            TrieNode();
        };
        struct Symbol {
            TrieNode *node;
            char *s;
            int pos, len;
            int prev, next;
            int fixId;

            Symbol (Tokenizer::TrieNode *node,
                    char *s, int pos, int len,
                    int prev, int next, int fixId) {
                this->node = node;
                this->s = s;
                this->pos = pos;
                this->len = len;
                this->prev = prev;
                this->next = next;
                this->fixId = fixId;
            }
        };
        struct SymbolPairs {
            float score;
            int l, r, size;

            SymbolPairs(float score, int l, int r, int size) {
                this->score = score;
                this->l = l;
                this->r = r;
                this->size = size;
            }
        };

        friend bool operator < (const SymbolPairs &a, const SymbolPairs &b) {
            return a.score < b.score || (a.score == b.score && a.l > b.l);
        }

        json11::Json tokenizerConfig;
        std::string chatTemplate = "";

        TrieNode *root;

        TrieNode *specialRoot = nullptr;

        TokenizerType type = TokenizerType::BPE;

        int blankRepeatCount = 0;     // 重复空格替换数量，0表示不替换
        bool addDummyPrefix = true;   // 是否在首位添加空格
        bool removeExtraWhitespaces = true;   // 是否将多个空格合并为一个
        bool byteAsChar = false;  // 是否将byte变为展示字符
        std::string preTokenizer;
        std::unordered_map<std::string, int> bpeMergeRanks;

        std::unordered_map <int, std::string> tokenToStringDict;
        std::unordered_map <int, float> tokenToScoreDict;
        std::unordered_map <std::string, int> stringToTokenDict;
        std::vector <std::string> specialTokens;

        std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
        std::unordered_map <wchar_t, wchar_t> byteCharDict;
        std::unordered_map <wchar_t, wchar_t> charByteDict;
#ifdef USE_SENTENCEPIECE
        std::unique_ptr<sentencepiece::SentencePieceProcessor> spProcessor;
#endif

        Tokenizer ();

        ~Tokenizer();

        void Clear(); // 清空分词器

        void TryMergePairs(std::vector<Symbol> &symbols, int l, int r, std::priority_queue <SymbolPairs> &q); // 插入备选symbol

        int GetRank(std::vector <Symbol> &symbols, PartitionLinkNode *cur, int skip);

        int GetRank(std::vector<Symbol> &symbols,  std::vector<std::pair<int, int>> &partitions, int idx, int skip);

        void Insert(const std::string &s, int tokenId, float score = 1.0f); // 插入一个token

        void SetSpecialTokens(const std::map <std::string, int> &specialTokens); // 设置需要优先处理的特殊token

        // Derived caches must also account for decoder options such as byteAsChar.
        uint64_t GetVocabularyRevision() const { return vocabularyRevision; }

        void SetTokenizerConfig(const json11::Json &config);

        std::string Normalize(const std::string &ori, const bool addDummyPrefix=true); // 字符规范化

        Data Encode(const std::string &s); // 编码

        std::string Decode(const Data &data); // 解码

        std::string DecodeTokens(const std::vector <int> &tokens); // 解码

        int GetTokenId(const std::string &s); // 获取s对应的tokenid

        std::string GetToken(int id); // 获取id对应的token
    private:
        uint64_t vocabularyRevision = 0;
        std::vector<float> BytePairEncode(const std::string &s);

        std::vector<float> UnigramEncode(const std::string &s);
    };

    std::string GetModelTypeFromFile(const std::string &fileName);

    struct WeightMap {
        int versionId = 2;

        Tokenizer tokenizer;

        std::map <std::string, std::string> dicts;

        std::unordered_map <std::string, Data> weight;

        std::map <std::string, std::map <std::string, std::string>> peftDict;

        std::set <std::string> embeddingNames;

        std::set <std::string> linearNames;

        void LoadFromFile(const std::string &fileName); // 从文件读取

        void SaveLowBitModel(const std::string &fileName, int bit); // 存储成量化模型, bit = 0代表直接存

        void AddTokenizerWord(const std::string &key, int value, float score); // 增加一个词

        void AddDict(const std::string &key, const std::string &value); // 插入一个词条

        void AddAdapterDict(const std::string &name, const std::string &key, const std::string &value);

        void AddEmptyWeight(const std::string &key, const std::vector<int> &dims, fastllm::DataType dataType);

        void AddEmptyGGMLWeight(const std::string &key, const std::vector<int> &dims, fastllm::DataType dataType, int ggmlType);

        void AddWeight(const std::string &key, const std::vector <int> &dims,
                       DataType dataType, WeightType weightType, DataType oriDataType, uint8_t *oriData,
                       int groupCnt = -1); // 插入一个权重

        void ReleaseWeight(); // 释放所有权重占用的空间

        void AddQLinearWeight(const std::string &key, const std::vector <int> &dims,
                              int bit, float *scales, uint8_t *oriData); // 插入一个Qlinear层的权重，量化规则为float value = scales * oriData

        WeightType GetWeightType(const std::string &key); // 获取某个权重的类型（若未判断出来，则为None)

        Data &operator [] (const std::string &key);
    };

    void *GetExecutor();

    void SetCurrentThreadExecutor(void *executor);

    bool HasDeviceType(const std::string &deviceType);

    void ClearProfiler();

    void PrintProfiler();

    void ApplyDeviceMap(const std::map <std::string, int> &deviceMap, int current, int total); // 执行到了current, 一共total，使用deviceMap切换设备

    // Candidates are already temperature-scaled and ranked by score, then token ID.
    int LLMSamplingSortedCandidates(const std::vector<std::pair<float, int>> &scores, int topK, float topP);

    int LLMSamplingOnly(Data &logits, int outerOffset, const GenerationConfig &config);

    int LLMSampling(Data &logits, int outerOffset,
                    const GenerationConfig &config, const LastTokensUnit &tokens); // 对logits里[outerOffset * vocabSize, (outerOffset + 1) * vocabSize]做Sampling

    void ToDataType(const Data &input, DataType dataType);
    void ToDataType(const Data &input, Data &output, DataType dataType);

    // 与 ToDataType(input, dataType) 行为相同，但强制只在 CPU device 上完成转换。
    // 适用于希望权重保留在 CPU 上、避免被算子派发逻辑迁移到 GPU 的场景（例如不开 cuda_embedding 时的 embedding 权重）。
    void ToDataTypeForceCPU(const Data &input, DataType dataType);

    void CopyKVCache(Data &oldCache, Data &newCache, int oldBsStart, int newBsStart, int bs, int offset);

    bool CanRunMergeMOE(const Data &input, std::vector <Data*> &biass);
    bool CanRunMergeMOE(const Data &input, std::vector <Data*> &weights,
                        std::vector <Data*> &biass);
    enum MoeGateType {
        MoeGateSwiglu = 0,
        MoeGateGeglu = 1
    };
    // Quantizing expert activations changes arithmetic. The ordinary overload preserves
    // the model's existing activation path; resident callers may opt in per operation.
    enum class MoeActivationPrecision { Preserve, AllowQuantized };
    void MergeMOE(const Data &input, const Data &index, const Data &score, std::vector <Data*> &weights, std::vector <Data*> &biass,
                Data &w1, Data &w2, Data &w3, Data &curInput, Data &curOutput,
                float sharedScale, Data &output, int layer = 0, MoeGateType gateType = MoeGateSwiglu,
                bool expertParallel = false, float swigluLimit = 0.0f,
                bool deepSeekV4Mode = false,
                Data *pairedReduceInput = nullptr, int activationQuantBlock = 128,
                bool quantizeSharedExpert = false);
    void MergeMOE(const Data &input, const Data &index, const Data &score, std::vector <Data*> &weights, std::vector <Data*> &biass,
                Data &w1, Data &w2, Data &w3, Data &curInput, Data &curOutput,
                float sharedScale, Data &output, int layer, MoeActivationPrecision precision, MoeGateType gateType = MoeGateSwiglu,
                bool expertParallel = false, float swigluLimit = 0.0f,
                bool deepSeekV4Mode = false,
                Data *pairedReduceInput = nullptr, int activationQuantBlock = 128,
                bool quantizeSharedExpert = false);

    void FusedMOE(const Data &input, const Data &index, const Data &score,
                Data &gate, Data &up, Data &down, Data &w1,
                Data &output, int layer = 0, MoeGateType gateType = MoeGateSwiglu, float swigluLimit = 0.0f);
    
    void MergeMLA(Data &qNope, Data &qPe, Data &kvCache, Data &peCache, const Data &mask, Data &output, float softmaxScale);

    // MLA with paged KV cache: kvCache (kpe) and peCache (ckv) are stored in paged form (isPagedKVCache, pageIndex, lastPageLen, pagedKVCacheData).
    void MergeMLAPaged(Data &qNope, Data &qPe, Data &kvCachePaged,
                       Data &peCachePaged, Data &output,
                       float softmaxScale, int kvLen = -1);

    void Attention(const Data &q, const Data &k, const Data &v, const Data &mask, Data &output,
                   int group, float scale, int attentionType);

    void AttentionBatch(std::vector <Data*> &q, std::vector <Data*> &k, std::vector <Data*> &v,
                        std::vector <Data*> &mask, std::vector <Data*> &output,
                        int group, float scale, int attentionType);
    
    void Conv1DPerChannel(const Data &input, Data &weight, Data &bias, int inputChannels, int outputChannels, 
            int kernel, int stride, int pad, Data &output);

    // Single-token causal depthwise convolution. The float32 state has shape
    // [batch, channels, kernel] and is shifted/updated in place; input is
    // [batch, channels, 1], output is float32 [batch, 1, channels].
    void CausalDepthwiseConv1DDecode(const Data &input, const Data &weight,
                                     Data &state, int kernel, bool silu,
                                     Data &output);

    // Multi-token causal depthwise convolution in token-major layout.
    // input is [batch, sequence, channels], the float32 state is
    // [batch, channels, kernel] and is updated in place. The output has the
    // same shape as input and is float32 by default; callers may request an
    // activation storage type without materializing a separate conversion.
    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output);
    void CausalDepthwiseConv1DPrefill(const Data &input, const Data &weight,
                                      Data &state, int kernel, bool silu,
                                      Data &output, DataType outputType);

    void Conv2D(const Data &input, Data &weight, Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, Data &output);

    void Embedding(const Data &input, Data &weight, Data &output);

    void EmbeddingDirect(const Data &input, Data &weight, Data &output);

    void RMSNorm(const Data &input, const Data &weight, float eps, Data &output);

    void RMSNormPart(const Data &input, const Data &weight, float eps, int start, int end, Data &output);

    // Fused one-token GDN recurrence from packed, convolved Q/K/V and raw
    // alpha/beta gates.  The state remains float32; CPU and CUDA share this
    // executor contract, while backends may specialize common head sizes.
    void GatedDeltaRuleDecode(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output);

    // Small or general multi-token recurrence in token-major layout.  It
    // advances the same float32 state in causal token order while allowing a
    // backend to keep the whole sequence inside one operation.
    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput = nullptr);
    // Use a gate already activated in the model dtype (e.g. Qwen3.5 BF16 sigmoid).
    void GatedDeltaRuleSequence(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output,
            Data *stateOutput, bool betaIsProbability);

    // Qwen4-Exp hyper-connection primitives.  Keeping these behind the regular
    // executor lets CPU and CUDA share one model path while avoiding the many
    // Split/Cat/elementwise launches in the operator-composed reference.
    void Qwen4GroupedRMSNorm(const Data &input, const Data &weight,
                             float eps, int groups, Data &output);
    // PLE keeps the ngram table lookup on the host, but the projection tail
    // uses regular executor operations so CUDA does not round-trip the full
    // sequence through host memory. PLEGate produces float32 gated values;
    // PLECausalConv consumes the normalized values and returns both the
    // residual result and the next float32 convolution history.
    void Qwen4PLEGate(const Data &key, const Data &query,
                      const Data &value, int groups, Data &output);
    void Qwen4PLECausalConv(const Data &normalized, const Data &gated,
                            const Data &weight, const Data &history,
                            int kernel, int dilation, Data &output,
                            Data &newHistory);
    void Qwen4HyperMix(const Data &normalized, const Data &mixLogits,
                       int groups, Data &output);
    // Project low-rank logits and mix hyper-connection groups in one
    // executor operation. Backends may keep the rounded projection in its
    // native storage type instead of materializing a wider intermediate.
    void Qwen4HyperMixProjected(const Data &normalized,
                                const Data &lowRank, Data &upWeight,
                                int groups, Data &output);
    // Compute the two bias-free hyper-connection projections and apply their
    // prepare/injection activations.  Backends may fuse the independent
    // projections, while the executor contract remains available on CPU.
    // By default outputs retain the input type; outputType can request a
    // wider storage type without changing the projection arithmetic.
    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection);
    void Qwen4HyperProject(const Data &normalized, Data &downWeight,
                           Data &injectionWeight, int groups,
                           Data &activated, Data &injection,
                           DataType outputType);
    // Fuse the low-rank scale and SiLU without changing either projection's
    // GEMM geometry or the independent injection-gate dataflow.
    void Qwen4HyperPrepare(const Data &lowRankProjection, int groups,
                           Data &activated);
    void Qwen4HyperInject(const Data &logits, int groups, Data &output);
    void Qwen4HyperCombine(const Data &hyperInput, const Data &blockOutput,
                           const Data &injection, int groups, Data &output);
    // Hyper-connection residual update followed by grouped RMSNorm.  The
    // residual is rounded to hyperInput's dtype before normalization, exactly
    // matching Qwen4HyperCombine + Qwen4GroupedRMSNorm while avoiding the
    // intermediate launch and reload. normalizedStorage optionally receives
    // the same normalized values in a caller-selected activation type.
    void Qwen4HyperCombineRMSNorm(
        const Data &hyperInput, const Data &blockOutput,
        const Data &injection, const Data &normWeight,
        float eps, int groups, Data &residual, Data &normalized);
    void Qwen4HyperCombineRMSNorm(
        const Data &hyperInput, const Data &blockOutput,
        const Data &injection, const Data &normWeight,
        float eps, int groups, Data &residual, Data &normalized,
        Data *normalizedStorage,
        DataType normalizedStorageType = DataType::FLOAT16);
    // Qwen4 QSA primitives. QSASelect scores compressed block keys, selects
    // the highest-scoring blocks, and expands them to sorted token indices.
    // queryStart >= 0 enables row-wise causal selection for prefill: row r can
    // only select keys [0, queryStart + r]. QSABuildMask converts the indices
    // to the standard attention-mask contract; SparseAttention consumes them
    // directly without materializing a sequence-by-context mask. All
    // operations are available through the normal CPU/CUDA executor.
    void Qwen4QSASelect(const Data &query, const Data &compressedKeys,
                        int keyLength, int heads, int headDim,
                        int tokenBudget, int compressRatio, Data &indices,
                        int queryStart = -1);
    void Qwen4QSABuildMask(const Data &indices, const Data &reference,
                           int keyLength, Data &mask);
    void Qwen4SparseAttention(const Data &query, const Data &key,
                              const Data &value, const Data &indices,
                              int group, float scale, Data &output);
    // Compatibility alias for callers that used the original model-specific
    // name before GatedDeltaRuleDecode became a standard operation.
    void Qwen4GatedDeltaRuleDecode(
            const Data &qkv, const Data &alpha, const Data &beta,
            const Data &aLog, const Data &dtBias,
            Data &state, int keyHeads, int valueHeads,
            int keyDim, int valueDim, float recurrentEps, Data &output);

    // Kimi-K3 operators.  These are dispatched through the regular FastLLM
    // executor; the CPU backend is the first implementation.
    void KimiK3RMSNorm(const Data &input, const Data &weight, float eps,
                       Data &output);

    void KimiK3CausalConv1D(const Data &input, const Data &weight,
                           int kernelSize, Data &output);

    void KimiK3CausalConv1D(const Data &input, const Data &weight,
                           int kernelSize, Data &cache, Data &output);

    // Updates the packed Q/K/V short-convolution cache from a prefix of the
    // projected inputs without evaluating convolution outputs.
    void KimiK3UpdatePackedConvCache(
            const Data &q, const Data &k, const Data &v,
            int history, int tokens, Data &cache);

    void KimiK3L2Norm(const Data &input, float eps, Data &output);

    void KimiK3RecurrentKDA(
            const Data &q, const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            Data &state, Data &output, Data &decay, Data &beta);

    // Inference only consumes the recurrent output and updated state.  Avoid
    // materializing the full-sequence float32 decay/beta diagnostics on that
    // path while retaining KimiK3RecurrentKDA for validation and tooling.
    void KimiK3RecurrentKDAOutputOnly(
            const Data &q, const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            Data &state, Data &output,
            bool normalizeQKInFp32 = false,
            bool roundBetaToBfloat16 = false);

    // Replays only the recurrent-state transition for the first `tokens`
    // rows of a captured verification batch.
    void KimiK3RecurrentKDAUpdateState(
            const Data &k, const Data &v,
            const Data &rawGate, const Data &rawBeta,
            const Data &aLog, const Data &dtBias, float lowerBound,
            int tokens, Data &state,
            bool normalizeKInFp32 = false,
            bool roundBetaToBfloat16 = false);

    void KimiK3RMSNormSigmoidGate(
            const Data &input, const Data &gate, const Data &weight,
            float eps, Data &output);

    void KimiK3AttnRes(
            const Data &prefixSum, const Data &blockResidual,
            const Data &projection, const Data &norm, float eps,
            Data &output);

    void KimiK3SiTUAndMul(
            const Data &gate, const Data &up, float beta,
            float linearBeta, Data &output);

    void KimiK3RoutedExperts(
            const Data &input, const Data &index, const Data &score,
            std::vector<Data*> &w1s, std::vector<Data*> &w2s,
            std::vector<Data*> &w3s, float beta, float linearBeta,
            Data &output);

    void KimiK3CausalAttention(
            const Data &q, const Data &k, const Data &v,
            float scale, Data &output);

    void LayerNorm(Data &input, Data &gamma, Data &beta, int axis, Data &output);

    void Linear(Data &input, Data &weight, const Data &bias, Data &output, bool keepTpReplicated = false);

    void LinearAdd(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output);

    bool CanRunLinearAdd(const Data &input, const Data &weight, const Data &bias, const Data &output);

    void SwigluLinearAdd(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output);

    bool CanRunSwigluLinearAdd(const Data &input, const Data &weight, const Data &bias, const Data &output);

    void LinearSwiglu(const Data &input, const Data &weight, const Data &bias, Data &middle, Data &output);

    bool CanRunLinearSwiglu(const Data &input, const Data &weight);

    enum LinearExType {
        ExTypeNone = 0,
        ExSwiglu = 1,
        ExGelu = 2,
        ExSilu = 3
    };
    
    bool CanRunLinearEx(LinearExType exType);

    bool CanRunMergeAttention();
    
    void MergeAttention(Data &input, Data &weight0, Data &bias0, Data &weight1, Data &bias1, 
        bool doQKNorm, Data &qNorm, Data &kNorm, float eps,
        Data &qkv, Data &q, Data &k, Data &v,
        int qNum, int kvNum, int headDim, int rotDim, float attentionScale,
        const Data &positionIds, Data &sinData, Data &cosData,
        std::vector <Data*> &keys, std::vector <Data*> &values, std::vector <Data*> &masks, 
        Data &output);

    bool CanRunMLP();

    void MLP(Data &input, Data &weight0, const Data &bias0, Data &weight1, const Data &bias1, 
            Data &w1, Data &w2, Data &w3, Data &output); // mlp

    void LinearEx(Data &input, Data &weight, const Data &bias, Data &output,
                    LinearExType exType); // 扩展Linear，可以接后续操作

    void Split(const Data &input, int axis, int start, int end, Data &output);

    void Repeat(const Data &input, int axis, int repeatTimes, Data &output);

    // input0 += Repeat(input1, axis, repeatTimes) * alpha without
    // materializing the repeated tensor.
    void RepeatAddTo(Data &input0, const Data &input1, int axis,
                     int repeatTimes, float alpha = 1.0f);

    void Copy(const Data &input, Data &output);

    void DeepSeekV4HcPre(const Data &input, Data &hcFn, Data &hcScale, Data &hcBase,
                         int hcMult, int sinkhornIters, float eps, float normEps,
                         Data &output, Data &post, Data &comb);

    void DeepSeekV4HcPost(const Data &input, const Data &residual, const Data &post, const Data &comb, Data &output);

    void ScaleQRatory(Data &q, float eps, int ropeDim, float ropeBase, int startPos,
                      int originalSeqLen, float ropeFactor, int betaFast, int betaSlow);

    void DeepSeekV4RotaryQuant(Data &x, int ropeDim, float ropeBase, int startPos,
                               int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                               int quantDim, int blockSize, int posStep = 1);

    void DeepSeekV4SparseAttention(const Data &q, const Data &kv, Data &attnSink,
                                   int windowSize, int ropeDim, float ropeBase,
                                   int startPos, float softmaxScale, Data &output,
                                   int compressRatio, int originalSeqLen,
                                   float ropeFactor, int betaFast, int betaSlow,
                                   int prefixLen,
                                   const Data *compressedTopK = nullptr);

    void DeepSeekV4SparseAttentionDecodeCached(
            const Data &q, const Data &windowKV, const Data &compressedKV,
            Data &attnSink, int windowSize, int startPos,
            int compressedCount, int ropeDim, float ropeBase,
            float softmaxScale, Data &output, int originalSeqLen,
            float ropeFactor, int betaFast, int betaSlow,
            const Data *compressedTopK = nullptr);

    void DeepSeekV4IndexerTopK(const Data &q, const Data &weights,
                               const Data &compressedKV, int topK,
                               int compressRatio, int ropeDim, float ropeBase,
                               int startPos, int originalSeqLen,
                               float ropeFactor, int betaFast, int betaSlow,
                               Data &output);

    void DeepSeekV4WoA(Data &o, Data &woA, int groups, int oRank, Data &output);

    void DeepSeekV4BuildCompressedKVFromRaw(const Data &kv, const Data &score,
                                            Data &ape, Data &normWeight,
                                            int rawTokenBase, int rawLen,
                                            int blockStart, int blockCount,
                                            int compressRatio, int headDim,
                                            int ropeDim, float ropeBase,
                                            float ropeFactor, int betaFast,
                                            int betaSlow, int originalSeqLen,
                                            bool overlap, bool preferCudaOutput,
                                            Data &cache, bool indexer = false);

    void Cat(const Data &input0, const Data &input1, int axis, Data &output);

    void Pad(const Data &input, int axis, int padSize, Data &output);

    void CatDirect(Data &input0, const Data &input1, int axis); // 直接把input1的数据拷贝到input0后面（需要input0提前扩容了足够的空间）

    void MatMul(const Data &input0, const Data &input1, Data &output, float alpha = 1.0, int group = 1);

    void MatMulTransB(const Data &input0, const Data &input1, Data &output, float alpha = 1.0, int group = 1);

    void Softmax(const Data &input, Data &output, int axis);

    void Silu(const fastllm::Data &input, fastllm::Data &output);

    void TanH(const Data &input, Data &output);

    void Relu(const Data &input, Data &output);

    void Sigmoid(const Data &input, Data &output);

    // input *= cast_like(input, sigmoid(gate)). The gate may be a scalar,
    // have the same shape as input, or broadcast over contiguous channels.
    void SigmoidMulTo(Data &input, const Data &gate);

    void Normalize(const Data &input, Data &output, int axis);

    void Exp(const Data &input, Data &output);

    void Gelu(const Data &input, Data &output);
    
    void GeluNew(const Data &input, Data &output);

    void Geglu(const fastllm::Data &input, fastllm::Data &output);

    void Swiglu(const fastllm::Data &input, fastllm::Data &output);

    void SwigluGptOss(const fastllm::Data &input, fastllm::Data &output);

    void MambaSoftplus(const Data &input, Data &aLog, Data &dtBias, Data &output);

    void SigmoidMambaSoftplus(Data &sigmoidInputOutput, const Data &softplusInput, Data &aLog, Data &dtBias, Data &softplusOutput);

    void Mul(const Data &input, float v, Data &output);

    void MulTo(Data &input0, const Data &input1); // input0 *= input1

    void CausalMask(Data &input, int base, float maskValue);

    void TransferAttn(Data &input);

    void RecurrentGatedDeltaRule(Data &q, Data &k, Data &v, Data &g, Data &b, 
                                Data &last_recurrent_state, Data &core_attn_out, float qScale = 1.0f);

    void ChunkGatedDeltaRulePrefill(Data &q, Data &k, Data &v, Data &g,
                                Data &attn, Data &k_cumdecay,
                                Data &last_recurrent_state, Data &core_attn_out);

    void AddTo(Data &input0, const Data &input1, float alpha = 1.0); // input0 += input1 * alpha

    void AttentionMask(Data &input, const Data &mask, float maskValue); // 把input里对应位置mask中为1的部分变成maskValue

    void AttentionExtendedMask(Data &input, const Data &mask); // bert中的extended mask

    void AlibiMask(Data &input, const Data &mask, float maskValue); // alibi mask

    void Permute(const Data &input, const std::vector<int> &axis, Data &output); // 转置

    void PermuteSelf(const Data &input, const std::vector<int> &axis); // 转置

    void TopK(const Data &input, Data &output, int topK); // 求topk

    void SelectExpert(const Data &logits, Data &index, Data &score, int topk, bool needNorm = false, float routeScale = 1.0f, const Data *gateBias = nullptr); // MOE专家选择

    void FusedSoftmaxSelectExpert(const Data &logits, Data &index, Data &score, int topk, bool needNorm = false, float routeScale = 1.0f, const Data *gateBias = nullptr); // Softmax与MOE专家选择融合

    void RotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim); // 2D position

    void NearlyRotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim, int positionStride = 1); // 2D position embedding, 相邻的维度旋转

    void LlamaRotatePosition2D(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim); // 2D position embedding for llama，前后各一半的维度旋转

    void LlamaRotatePosition2DPart(Data &input, const Data &positionIds, Data &sinData, Data &cosData, int rotaryDim, int part); // 2D position embedding for llama，前后各一半的维度旋转

    // preciseFreq matches the inverse-frequency rounding of the former text RoPE tables.
    void RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale, bool preciseFreq = false); // RoPE encoding，直接用rope_theta和rope_scale计算，无需sin/cos缓存

    void Llama3RopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta,
                            float factor, float originalMaxPosition,
                            float lowFreqFactor, float highFreqFactor);

    // YaRN RoPE encoding computed directly from positions, without a sin/cos cache.
    void YarnRopeEncoding(Data &input, const Data &positionIds, int rotaryDim, float ropeTheta,
                          float factor, float originalMaxPosition,
                          float betaFast, float betaSlow, float attentionFactor);

    void Qwen35InterleavedRope(Data &input, const Data &positionIds, int rotaryDim,
                               int sectionT, int sectionH, int sectionW,
                               float ropeTheta, float ropeScale); // Qwen3.5 interleaved MRoPE

    // 在 qkv 拼接张量上融合执行 RMSNorm + RoPE（仅对 q 和 k 部分），v 不处理
    void QKVRMSNormRope(Data &qkv, Data &qNormWeight, Data &kNormWeight,
                        const Data &positionIds, int q_heads, int k_heads, int head_dim,
                        int rotaryDim, float eps, float ropeTheta, float ropeScale);

    // 融合 QKVRMSNormRope + Split KV + AppendPagedCacheBatch（K/V直接写入paged cache，Q单独输出）
    // qkv: [bs, seqlen, (q_heads + k_heads + v_heads) * head_dim]
    // qOutput: 输出Q，布局为 [bs * q_heads, seqlen, head_dim]（已做Permute）
    // pagedKCacheData / pagedVCacheData: paged cache manager (作为Data传入)
    // insertIndexs / insertPositions: 每个batch对应的page idx和page offset
    // batch: 逻辑batch数（= insertIndexs长度，decode时每个token对应一个batch）
    void QKVRMSNormRopeSplitAppendPagedCache(
        Data &qkv, Data &qNormWeight, Data &kNormWeight,
        const Data &positionIds, 
        Data &qOutput,
        Data &pagedKCacheData, Data &pagedVCacheData,
        Data &insertIndexs, Data &insertPositions,
        int q_heads, int k_heads, int head_dim,
        int rotaryDim, float eps, float ropeTheta, float ropeScale,
        int pageLen, int batch, bool doQKNorm = true, Data *lastPageLens = nullptr, const RopeConfig *ropeConfig = nullptr);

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
        int pageLen, int batch, Data *lastPageLens = nullptr);

    void RepeatPenalty(Data &input, const Data &penalty, const Data &penaltyScale); // 重复惩罚

    void ApplyLognAttn(Data &input, const Data &lognAttn, const Data &positionIds);

    void CumSumLastDim(Data &input);

    void MakeDecayMask(Data &input, Data &output);

    void ApplyChunkDecayByLastLogG(Data &input, const Data &g);

    void MulBatch(std::vector <Data*> &input, float v, std::vector <Data*> &output);

    void SplitBatch(const Data &input, int axis, int part, std::vector <Data*> &outputs); // 将input沿着axis轴切开，每份axis上的尺寸为1，放到outputs里

    void CatBatch(std::vector <Data*> &input, int axis, Data &outputs); // 将input沿着axis轴合起来，每份axis上的尺寸为1，放到output里

    void MatMulBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, std::vector <Data*> &output, float alpha = 1.0);

    void MatMulTransBBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, std::vector <Data*> &output, float alpha = 1.0);

    void SoftmaxBatch(std::vector <Data*> &input, std::vector <Data*> &output, int axis);

    void CatDirectBatch(std::vector <Data*> &input0, std::vector <Data*> &input1, int axis);

    void AppendKVCacheBatch(std::vector <Data*> &cache, const Data &input);

    void LoraLayer(Data &input, Data &weight, Data &loraA, Data &loraB, const Data &bias, Data &output, 
                   std::map <std::string, std::string> loraConfig);

    void IA3Layer(Data &input, Data &weight, Data &ia3_l, Data &bias, Data &output,
                  std::map <std::string, std::string> ia3Config);

    // KVPAIR: link the K and V managers of one layer/rank (idempotent; no-op unless FASTLLM_PAGED_KV_PAIR_ALLOC=1).
    bool PagedKVPairAllocEnabled();
    void PairPagedCacheManagers(PagedCacheManager *key, PagedCacheManager *value);
    PagedCacheManager* AllocatePagedCacheManager(int layerIndex, 
        PagedCacheManager::PagedCacheManagerType type, 
        const Data &cacheData, 
        int pageLen =  -1, 
        int maxPages = -1);

    PagedCacheManager* GetPagedCacheManager(int layerIndex);

    void ClearAllPagedCacheManagers();

    void AppendPagedCache(PagedCacheManager &pagedCacheManager, Data &cache, const Data &input);
    
    // 从batch个pastKey中生成AppendPagedCacheBatch所需要的insertIndexs和insertPositions
    // pastKeys: batch个pastKey的列表，每个元素是一个Data*
    // batch: 批量大小
    // insertIndexs: 是INT32PARAM，长度为(batch), 第i个询问的插入的page id为insertIndexs[i]
    // insertPositions: 是INT32PARAM，长度为(batch), 第i个询问的插入位置为insertPositions[i]
    void GenerateAppendPagedCacheBatchParams(PagedCacheManager &pagedCacheManager, 
        const std::vector<Data*> &pastKeys, int batch, 
        Data &insertIndexs, Data &insertPositions);

    // 将input中的数据插入到pagedCacheManager中, 用于decode，每个batch的seqlen都是1
    // pagedCacheManager: PagedCacheManager
    // currentCaches: batch个caches的列表，每个元素是一个Data*
    // input: 输入数据，维度为[batch, num_heads, head_dim]
    // insertIndexs: 是INT32PARAM，长度为(batch), 第i个询问的插入的page id为insertIndexs[i]
    // insertPositions: 是INT32PARAM，长度为(batch), 第i个询问的插入位置为insertPositions[i]
    void AppendPagedCacheBatch(PagedCacheManager &pagedCacheManager, const std::vector<Data*> &currentCaches, const Data &input, 
        Data &insertIndexs, Data &insertPositions);

    void AttentionPaged(const Data &q, const Data &k, const Data &v, Data &output,
        int group, float scale, int attentionType, bool inited = false);

    // 这里一般都是Decode部分，q中所有batch的seqlen都是1
    // kCaches, vCaches: 总的PagedKVCache
    // qSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问位于q的[qSizes[i], qSizes[i+1])范围内
    // pageSizes: 是INT32PARAM，长度为(batch + 1), 第i个询问缓存于pageIndexs[pageSizes[i] : pageSizes[i + 1]]
    // pageIndexs: 是INT32PARAM，长度为所有询问使用的pages数目之和
    // lastPageLens: 是INT32PARAM，长度为(batch), 第i个询问的最后一个page的长度为lastPageLens[i]
    void AttentionPagedBatch(const Data &q, const Data &kCaches, const Data &vCaches, 
        const Data &qSizes, const Data &pageSizes, const Data &pageIndexs, const Data &lastPageLens, 
        Data &output, int group, float scale, int attentionType, bool inited = false, bool sync = true);

    // 从batch个pastKey中生成AttentionPagedBatch所需要的qSizes, pageSizes, pageIndexs, lastPageLens
    // pastKeys: batch个pastKey的列表，每个元素是一个Data*
    // q: query数据，维度为[num_heads, batch, head_dim]
    // batch: 批量大小
    // qSizes, pageSizes, pageIndexs, lastPageLens: 输出的参数
    // seqLens: 可选，每个batch的seqLen（prefill时使用）。为空时每个batch的seqLen默认为1（decode）
    void GeneratePagedBatchParams(const Data &q, const std::vector<Data*> &pastKeys, 
        int batch, Data &qSizes, Data &pageSizes, Data &pageIndexs, Data &lastPageLens,
        const std::vector<int> &seqLens = {}, bool lastPageLensOnDevice = false);
}

#endif //TEST_FASTLLM_H
