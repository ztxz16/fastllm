//
// Created by huangyuyang on 4/29/25.
//

#include "utils.h"

#include "qwen3.h"
#include "blocks/baseblock.h"
#include "executor.h"

#include <sstream>

#include <unordered_map>

#include <cstring>
#include <climits>
#include <atomic>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>

#ifdef USE_CUDA
#include "models/qwen3_cuda_common.h"
#include "fastllm-cuda-sampling.h"
#include "fastllm-cuda-norm.h"
#include "fastllm-cuda-linear-output.h"
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "utils/decode_graph.h"
#endif

namespace fastllm {
    extern std::vector <float> GetInterLeavePowerOf2(int n);
    extern std::vector <float> GetInterleave(int n);

#ifdef USE_CUDA
    extern "C" bool FastllmCudaConcatFp8Rows(const fastllm::Data &first,
                                             const fastllm::Data &second,
                                             fastllm::Data &output);
    namespace {
        static std::atomic<int> qwen3ThreadTpNextPagedCacheBase(2000000);

        static bool TryMergeMuseQkvGateShard(Data &mergeW, Data &gateW, int headDim, int device) {
            // The fractional layout consists of complete 16-row tiles. Packed
            // NVFP4 stores its scales in each row. Neither needs a second
            // scale tensor or a change of layout to append the gate rows.
            const bool compact = mergeW.dataType == FRACTIONAL_Q4 || mergeW.dataType == INT8_PERCHANNEL ||
                                 mergeW.dataType == NVFP4_BLOCK_16_E4M3_PACKED;
            if (headDim <= 0 || mergeW.dims.size() != 2 || gateW.dims.size() != 2 ||
                mergeW.dataType != gateW.dataType || (!compact && mergeW.dataType != FP8_E4M3) ||
                mergeW.IsRepacked || gateW.IsRepacked || mergeW.isFake || gateW.isFake ||
                mergeW.isGGUFData || gateW.isGGUFData ||
                mergeW.multiDeviceData || gateW.multiDeviceData ||
                !mergeW.extraCudaData.empty() || !gateW.extraCudaData.empty() ||
                mergeW.dims[1] != gateW.dims[1] ||
                mergeW.dims[1] <= 0 || gateW.dims[0] <= 0 || mergeW.dims[0] > INT_MAX - gateW.dims[0] ||
                (mergeW.dims[0] % 128) != 0 || (gateW.dims[0] % 128) != 0 ||
                (gateW.dims[0] % headDim) != 0 ||
                mergeW.dims[0] <= gateW.dims[0] ||
                ((mergeW.dims[0] - gateW.dims[0]) % (2 * headDim)) != 0) {
                return false;
            }
            if (compact) {
                if (mergeW.dims[1] % 256) return false;
                // Compact NVFP4 stores its authoritative multiplier in each row.
                // The loader may also retain one scale per source projection.
                if (mergeW.dataType != NVFP4_BLOCK_16_E4M3_PACKED &&
                    (!mergeW.scales.empty() || !gateW.scales.empty())) return false;
            } else {
                if (mergeW.blockM != 128 || mergeW.blockK != 128 ||
                    gateW.blockM != 128 || gateW.blockK != 128) return false;
                const size_t blocks = (mergeW.dims[1] - 1) / 128 + 1;
                if (mergeW.scales.size() != mergeW.dims[0] / 128 * blocks ||
                    gateW.scales.size() != gateW.dims[0] / 128 * blocks) return false;
            }
            const int localQHeads = mergeW.tpQHeads > 0 ? mergeW.tpQHeads : gateW.dims[0] / headDim;
            const int localKVHeads = mergeW.tpKVHeads > 0 ? mergeW.tpKVHeads : (mergeW.dims[0] - gateW.dims[0]) / (2 * headDim);
            if (localQHeads <= 0 || localKVHeads <= 0 ||
                gateW.dims[0] != localQHeads * headDim ||
                mergeW.dims[0] != (localQHeads + 2 * localKVHeads) * headDim) {
                return false;
            }

            Data merged;
            merged.isModelWeight = mergeW.isModelWeight;
            merged.directMemory = mergeW.directMemory;
            merged.name = mergeW.name;
            const bool bothCpu =
                mergeW.dataDevice == DataDevice::CPU && mergeW.cpuData != nullptr && mergeW.cudaData == nullptr &&
                gateW.dataDevice == DataDevice::CPU && gateW.cpuData != nullptr && gateW.cudaData == nullptr;
            if (bothCpu || compact) {
                merged.dataType = mergeW.dataType;
                merged.UpdateUnitSize();
                merged.Resize({mergeW.dims[0] + gateW.dims[0], mergeW.dims[1]});
                merged.blockM = mergeW.blockM;
                merged.blockK = mergeW.blockK;
                merged.scales = mergeW.scales;
                merged.scales.insert(merged.scales.end(), gateW.scales.begin(), gateW.scales.end());
                if (merged.GetBytes() != mergeW.GetBytes() + gateW.GetBytes()) return false;
            }
            if (bothCpu) {
                merged.dataDevice = DataDevice::CPU;
                merged.Allocate(false);
                memcpy(merged.cpuData, mergeW.cpuData, mergeW.GetBytes());
                memcpy(merged.cpuData + mergeW.GetBytes(), gateW.cpuData, gateW.GetBytes());
            } else {
                FastllmCudaSetDevice(device);
                if (mergeW.dataDevice != DataDevice::CUDA || mergeW.cudaData == nullptr ||
                    mergeW.dataDeviceIds != std::vector<int>{device}) {
                    mergeW.ToDevice(DataDevice::CUDA, {device}, true);
                }
                if (gateW.dataDevice != DataDevice::CUDA || gateW.cudaData == nullptr ||
                    gateW.dataDeviceIds != std::vector<int>{device}) {
                    gateW.ToDevice(DataDevice::CUDA, {device}, true);
                }
                if (compact) {
                    merged.dataDevice = DataDevice::CUDA;
                    merged.dataDeviceIds = {device};
                    merged.Allocate(false);
                    if (!FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                            merged.cudaData, mergeW.cudaData, mergeW.GetBytes()) ||
                        !FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                            (uint8_t *)merged.cudaData + mergeW.GetBytes(), gateW.cudaData, gateW.GetBytes())) {
                        throw std::runtime_error("Packed QKV/gate concatenation failed.");
                    }
                } else if (!FastllmCudaConcatFp8Rows(mergeW, gateW, merged)) {
                    return false;
                }
                FastllmCudaSyncDevice(device);
            }

            mergeW.FreeSpace();
            gateW.FreeSpace();
            gateW.dims.clear();
            gateW.strides.clear();
            gateW.scales.clear();

            mergeW.dims = merged.dims;
            mergeW.strides = merged.strides;
            mergeW.expansionSize = merged.expansionSize;
            mergeW.expansionBytes = merged.expansionBytes;
            mergeW.expansionDims = merged.expansionDims;
            mergeW.scales = std::move(merged.scales);
            mergeW.cpuData = merged.cpuData;
            mergeW.cudaData = merged.cudaData;
            mergeW.cudaDataBorrowed = merged.cudaDataBorrowed;
            mergeW.dataDevice = merged.dataDevice;
            mergeW.dataDeviceIds = merged.dataDeviceIds;
            mergeW.unitSize = merged.unitSize;
            mergeW.unitSizeDiv = merged.unitSizeDiv;
            mergeW.blockM = merged.blockM;
            mergeW.blockK = merged.blockK;
            mergeW.tpPackType = TP_PACK_QKV;
            mergeW.tpQHeads = localQHeads;
            mergeW.tpKVHeads = localKVHeads;
            mergeW.tpHeadDim = headDim;

            merged.cpuData = nullptr;
            merged.cudaData = nullptr;
            merged.isFake = true;
            return true;
        }

        static std::string TrimString(const std::string &s) {
            int l = 0, r = (int)s.size();
            while (l < r && std::isspace((unsigned char)s[l])) {
                l++;
            }
            while (r > l && std::isspace((unsigned char)s[r - 1])) {
                r--;
            }
            return s.substr(l, r - l);
        }

        static bool IsDisabledQwen3TpSpec(const std::string &value) {
            std::string v = value;
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            return v.empty() || v == "false" || v == "off" || v == "none" || v == "disable";
        }

        static bool Qwen3NeedRepeatPenalty(const GenerationConfig &config) {
            float diff = config.repeat_penalty - 1.0f;
            return diff > 1e-6f || diff < -1e-6f;
        }

        static bool AppendQwen3CudaDevicesFromSpec(const std::string &spec,
                                                   const std::string &type,
                                                   int defaultRatio,
                                                   std::vector<int> &devices,
                                                   std::map<int, int> &ratios) {
            std::map<int, int> parsedRatios;
            std::vector<int> parsed = ParseDeviceIds(spec, type, parsedRatios);
            if (parsed.empty() && (spec == "cuda" || spec == "multicuda")) {
                parsed.push_back(0);
            }
            bool added = false;
            for (int device : parsed) {
                if (device < 0 || device == 99999) {
                    continue;
                }
                int ratio = defaultRatio;
                auto ratioIt = parsedRatios.find(device);
                if (ratioIt != parsedRatios.end() && ratioIt->second > 0) {
                    ratio = ratioIt->second;
                }
                if (ratio <= 0) {
                    ratio = 1;
                }
                if (std::find(devices.begin(), devices.end(), device) == devices.end()) {
                    devices.push_back(device);
                }
                ratios[device] += ratio;
                added = true;
            }
            return added;
        }

        static bool ParseQwen3GPUForwardSpec(const std::string &rawSpec,
                                             std::vector<int> &devices,
                                             std::map<int, int> &ratios) {
            std::string spec = TrimString(rawSpec);
            if (IsDisabledQwen3TpSpec(spec)) {
                return false;
            }

            std::string lower = spec;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (lower == "1" || lower == "true" || lower == "on" || lower == "auto") {
                int count = FastllmCudaGetDeviceCount();
                for (int i = 0; i < count; i++) {
                    devices.push_back(i);
                    ratios[i] = 1;
                }
                return !devices.empty();
            }

            std::string parseSpec = spec;
            std::string type = "cuda";
            if (StartWith(lower, "multicuda")) {
                type = "multicuda";
            } else if (!StartWith(lower, "cuda")) {
                parseSpec = "cuda:" + spec;
            }
            return AppendQwen3CudaDevicesFromSpec(parseSpec, type, 1, devices, ratios);
        }

        static bool GetQwen3GPUForwardDevices(const std::map<std::string, int> &deviceMap,
                                              std::vector<int> &devices,
                                              std::map<int, int> &ratios) {
            devices.clear();
            ratios.clear();
            const char *env = std::getenv("FASTLLM_TP");
            if (env == nullptr || IsDisabledQwen3TpSpec(TrimString(env))) {
                env = std::getenv("FASTLLM_QWEN3_THREAD_TP");
            }
            if (env != nullptr) {
                ParseQwen3GPUForwardSpec(env, devices, ratios);
            }

            if (devices.empty()) {
                for (auto &it : deviceMap) {
                    std::string lower = it.first;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    if (StartWith(lower, "multicuda")) {
                        AppendQwen3CudaDevicesFromSpec(it.first, "multicuda", it.second, devices, ratios);
                    }
                }
            }

            if (devices.empty()) {
                for (auto &it : deviceMap) {
                    std::string lower = it.first;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    if (StartWith(lower, "cuda")) {
                        AppendQwen3CudaDevicesFromSpec(it.first, "cuda", it.second, devices, ratios);
                    }
                }
            }

            std::vector<int> uniqueDevices;
            std::set<int> seen;
            for (int device : devices) {
                if (device >= 0 && seen.insert(device).second) {
                    uniqueDevices.push_back(device);
                    if (ratios.find(device) == ratios.end() || ratios[device] <= 0) {
                        ratios[device] = 1;
                    }
                }
            }
            devices.swap(uniqueDevices);
            return !devices.empty();
        }

        static bool GetQwen3ThreadTpDevices(std::vector<int> &devices, std::map<int, int> &ratios) {
            if (!GetQwen3GPUForwardDevices(GetDeviceMap(), devices, ratios)) {
                return false;
            }
            return devices.size() > 1;
        }

        static DivisionScheme ExtractQwen3FirstRangeScheme(const DivisionScheme &scheme) {
            DivisionScheme ret;
            for (auto &it : scheme) {
                ret[it.first];
                if (!it.second.empty()) {
                    ret[it.first].push_back(it.second[0]);
                }
            }
            return ret;
        }

        static DivisionScheme ExtractQwen3KVHeadScheme(const DivisionScheme &qkvScheme,
                                                       int qWidth, int headDim) {
            DivisionScheme ret;
            for (auto &it : qkvScheme) {
                ret[it.first];
                if (it.second.size() < 2) {
                    continue;
                }
                int st = (it.second[1].first - qWidth) / headDim;
                int end = (it.second[1].second - qWidth) / headDim;
                ret[it.first].push_back({st, end});
            }
            return ret;
        }

        static DataType ResolveQwen3ThreadTpComputeType(DataType modelType) {
            if (modelType == DataType::FLOAT16 || modelType == DataType::BFLOAT16) {
                return modelType;
            }
            return DataType::FLOAT16;
        }

        static DataType ResolveQwen3ThreadTpCacheType(DataType cacheType, DataType computeType) {
            if (cacheType == DataType::FLOAT16 ||
                cacheType == DataType::BFLOAT16 ||
                cacheType == DataType::FP8_E4M3) {
                return cacheType;
            }
            return computeType;
        }

        static void PrepareQwen3EmbeddingWeightType(Data &embedWeight,
                                                    DataType outputType,
                                                    bool requireCpu) {
            if (embedWeight.dataType == FRACTIONAL_Q4 || embedWeight.dataType == NVFP4_BLOCK_16_E4M3_PACKED) return;
            if (requireCpu || embedWeight.dataType != outputType) {
                if (embedWeight.multiDeviceData) {
                    embedWeight.ResetMultiDeviceState();
                }
                if (embedWeight.dataDevice != DataDevice::CPU) {
                    embedWeight.ToDevice(DataDevice::CPU);
                }
            }
            if (embedWeight.dataType != outputType) {
                ToDataTypeForceCPU(embedWeight, outputType);
            }
        }

        static void Qwen3CpuEmbeddingDirect(Data &inputIds, Data &embedWeight,
                                            Data &hiddenStates, DataType outputType) {
            PrepareQwen3EmbeddingWeightType(embedWeight, outputType, true);
            inputIds.ToDevice(DataDevice::CPU);
            Executor *executor = (Executor*)GetExecutor();
            executor->RunOnDevice("cpu", "EmbeddingDirect",
                                  DataDict{{"input", &inputIds},
                                           {"weight", &embedWeight},
                                           {"output", &hiddenStates}},
                                  FloatDict(), IntDict());
        }

        static void PrepareQwen3CudaEmbeddingWeightType(Data &embedWeight,
                                                        DataType outputType) {
            if (embedWeight.dataType == FRACTIONAL_Q4 || embedWeight.dataType == NVFP4_BLOCK_16_E4M3_PACKED) return;
            if (embedWeight.dataType != outputType) {
                embedWeight.ResetMultiDeviceState();
                if (embedWeight.dataDevice != DataDevice::CPU) {
                    embedWeight.ToDevice(DataDevice::CPU);
                }
                ToDataTypeForceCPU(embedWeight, outputType);
            }
        }

        static Data *CreateQwen3CudaReplicaLike(const Data &source, int device) {
            Data *local = new Data(source.dataType);
            local->Resize(source.dims);
            local->dataDevice = DataDevice::CUDA;
            local->dataDeviceIds = {device};
            FastllmCudaSetDevice(device);
            local->Allocate(false);
            return local;
        }

        static void PrepareQwen3CpuEmbeddingHiddenStates(Data &hiddenStates,
                                                         const std::vector<int> &devices,
                                                         PersistentWorkerGroup &workerGroup) {
            AssertInFastLLM(!devices.empty(),
                            "Qwen3 ForwardGPU CPU embedding got empty CUDA devices.\n");
            hiddenStates.ToDevice(DataDevice::CPU);
            AssertInFastLLM(hiddenStates.cpuData != nullptr,
                            "Qwen3 ForwardGPU CPU embedding has no CPU data.\n");
            if (devices.size() == 1) {
                hiddenStates.ToDevice(DataDevice::CUDA, {devices[0]}, true);
                return;
            }

            uint64_t count = hiddenStates.Count(0);
            AssertInFastLLM(count <= (uint64_t)INT_MAX,
                            "Qwen3 ForwardGPU CPU embedding result is too large for NCCL broadcast.\n");
            hiddenStates.ResetMultiDeviceState();
            hiddenStates.multiDeviceData = true;
            hiddenStates.tpLayout = TP_LAYOUT_REPLICATED;
            hiddenStates.tpAxis = -1;
            hiddenStates.tpGlobalDims = hiddenStates.dims;
            hiddenStates.dataDevice = DataDevice::CUDA;
            hiddenStates.dataDeviceIds = devices;

            int rootDevice = devices[0];
            for (int device : devices) {
                hiddenStates.multiDeviceDatas[device] =
                    CreateQwen3CudaReplicaLike(hiddenStates, device);
            }
            FastllmCudaSetDevice(rootDevice);
            FastllmCudaCopyFromHostToDevice(hiddenStates.multiDeviceDatas[rootDevice]->cudaData,
                                            hiddenStates.cpuData,
                                            hiddenStates.GetBytes());

            std::vector<std::exception_ptr> errors(devices.size());
            workerGroup.Run(devices, [&](int r) {
                int device = devices[r];
                auto it = hiddenStates.multiDeviceDatas.find(device);
                AssertInFastLLM(it != hiddenStates.multiDeviceDatas.end() && it->second != nullptr,
                                "Qwen3 ForwardGPU CPU embedding missing local CUDA replica.\n");
                FastllmCudaSetDevice(device);
                FastllmNcclBroadcast(it->second->cudaData, (int)count,
                                     (int)hiddenStates.dataType,
                                     rootDevice, device);
                ForceDeviceSync();
            }, errors);
            for (auto &error : errors) {
                if (error) {
                    std::rethrow_exception(error);
                }
            }
        }

        static Data *EnsureQwen3ThreadTpLocalCache(Data &root, int device, DataType localDataType) {
            root.multiDeviceData = true;
            root.dataDevice = DataDevice::CUDA;
            auto &local = root.multiDeviceDatas[device];
            if (local == nullptr) {
                local = new Data(localDataType);
                local->SetKVCache();
                local->cacheUid = root.cacheUid;
                local->dataDevice = DataDevice::CUDA;
                local->dataDeviceIds = {device};
            } else if (local->dataType != localDataType && local->dims.empty()) {
                local->dataType = localDataType;
                local->UpdateUnitSize();
            }
            return local;
        }

        static void PrepareQwen3SingleCudaCache(Data &cache, int device, DataType localDataType) {
            cache.isKVCache = true;
            cache.lockInCPU = false;
            if (cache.dataType != localDataType && cache.dims.empty()) {
                cache.dataType = localDataType;
                cache.UpdateUnitSize();
            }
            cache.ToDevice(DataDevice::CUDA, {device}, false);
        }

        static void SyncQwen3ThreadTpRootCacheMetaFromLocal(Data &root,
                                                            Data *firstLocal,
                                                            const std::vector<int> &devices,
                                                            const DivisionScheme &kvHeadScheme,
                                                            int globalKVHeads,
                                                            int headDim) {
            if (firstLocal == nullptr) {
                return;
            }
            if (firstLocal->dims.size() < 3) {
                return;
            }

            std::vector<int> globalDims = {globalKVHeads, firstLocal->dims[1], headDim};
            bool samePageIndex = root.pageIndex.size() == firstLocal->pageIndex.size() &&
                (root.pageIndex.empty() || root.pageIndex.back() == firstLocal->pageIndex.back());
            bool fastMetaUpdate =
                root.multiDeviceData &&
                root.dataDevice == DataDevice::CUDA &&
                root.tpLayout == TP_LAYOUT_SHARDED &&
                root.tpAxis == 0 &&
                root.isKVCache &&
                root.isPagedKVCache == firstLocal->isPagedKVCache &&
                root.pageLen == firstLocal->pageLen &&
                root.pagedKVCacheData == firstLocal->pagedKVCacheData &&
                root.tpGlobalDims == globalDims &&
                root.dims == globalDims &&
                samePageIndex;
            if (fastMetaUpdate) {
                root.lastPageLen = firstLocal->lastPageLen;
                return;
            }

            root.multiDeviceData = true;
            root.dataType = firstLocal->dataType;
            root.UpdateUnitSize();
            root.dataDevice = DataDevice::CUDA;
            root.dataDeviceIds = devices;
            root.tpLayout = TP_LAYOUT_SHARDED;
            root.tpAxis = 0;
            root.tpRanges = kvHeadScheme;
            root.tpGlobalDims = globalDims;
            if (root.dims != globalDims) {
                root.Resize(globalDims);
            }
            root.cudaData = nullptr;
            root.isKVCache = true;
            root.isPagedKVCache = firstLocal->isPagedKVCache;
            root.pageLen = firstLocal->pageLen;
            root.pageIndex = firstLocal->pageIndex;
            root.lastPageLen = firstLocal->lastPageLen;
            root.pagedKVCacheData = firstLocal->pagedKVCacheData;
        }

        static void SyncQwen3ThreadTpRootCacheMeta(Data &root,
                                                   const std::vector<int> &devices,
                                                   const DivisionScheme &kvHeadScheme,
                                                   int globalKVHeads,
                                                   int headDim) {
            if (devices.empty()) {
                return;
            }
            Data *firstLocal = nullptr;
            for (int device : devices) {
                auto it = root.multiDeviceDatas.find(device);
                if (it != root.multiDeviceDatas.end() && it->second != nullptr &&
                    it->second->dims.size() >= 3) {
                    firstLocal = it->second;
                    break;
                }
            }
            SyncQwen3ThreadTpRootCacheMetaFromLocal(root, firstLocal, devices,
                                                    kvHeadScheme, globalKVHeads, headDim);
        }

        struct Qwen3GlobalPages {
            Data insertIndexs, pageSizes, pageIndexs;
        };

        struct GatedProjectionBuffers {
            Data attentionScratch{INT8}, gateUpScratch{INT8};
            // A fused norm writes the quantized input only. Retain the norm
            // weight until QKV succeeds so a fallback can reconstruct BF16.
            Data *inputNorm = nullptr;
            void *packed = nullptr;
            float *scales = nullptr;
            enum Attention { Raw, Gated, Projected } attention = Raw;

            bool PrepareInput(Data &norm, Data &projection, uint64_t rows) {
                if (rows < 8 || rows > INT_MAX || FastllmCudaRuntimeArch() != 120 ||
                    !FastllmCudaCutlassCanLinearFP8E4M3Block128(
                        projection, BFLOAT16, int(rows), 6656, projection.dims[0]) ||
                    !FastllmCudaCutlassAcquireFp8InputScratch(int(rows), 6656, &packed, &scales))
                    return false;
                inputNorm = &norm;
                return true;
            }
        };

        struct Qwen3ForwardSingleBuffers {
            GatedProjectionBuffers projections;
            Data embedOutput;
            Data hiddenStates;
            Data attenInput;
            Data qkv;
            Data q;
            Data qForAttentionHolder;
            Data attenOutput;
            Data attenLastOutput;
            Data gateupResult;
            Data swigluResult;
            Data mlpPart;
            Data qSizes;
            Data pageSizes;
            Data pageIndexs;
            Data lastPageLens;
            Data insertIndexs;
            Data insertPositions;
            std::vector<Data*> batchPastKeys;
            Qwen3GlobalPages global;
            std::vector<Data> features;
            std::vector<Data*> batchPastValues;

            Qwen3ForwardSingleBuffers() : batchPastKeys(1), batchPastValues(1) {}
        };

        struct Qwen3CudaGraphDecodeState {
            std::mutex mutex;
            std::string signature;
            bool warmed = false;
            bool captured = false;
            bool disabled = false;
            void *graph = nullptr;
            void *exec = nullptr;
            Data inputIds;
            Data positionIds;
            Qwen3ForwardSingleBuffers buffers;
            std::vector<void *> scratch;
            Data logitsHalf;
            Data logits;
            std::vector<int> lastInsertIndexHost;
            std::vector<int> lastPageSizesHost;
            std::vector<int> lastPageIndexHost;
            std::vector<int> lastDecodePageLensHost;
            std::vector<const Data*> lastPastKeyHosts;

            ~Qwen3CudaGraphDecodeState() {
                if (exec != nullptr) {
                    FastllmCudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
                if (graph != nullptr) {
                    FastllmCudaGraphDestroy(graph);
                    graph = nullptr;
                }
                if (!scratch.empty()) FastllmCudaGraphMemoryPoolRelease(scratch);
            }
        };

        static void Qwen3DestroyCudaGraph(Qwen3CudaGraphDecodeState &state) {
            if (state.exec != nullptr) {
                FastllmCudaGraphExecDestroy(state.exec);
                state.exec = nullptr;
            }
            if (state.graph != nullptr) {
                FastllmCudaGraphDestroy(state.graph);
                state.graph = nullptr;
            }
            if (!state.scratch.empty()) {
                FastllmCudaGraphMemoryPoolRelease(state.scratch);
                state.scratch.clear();
            }
            state.captured = false;
            state.warmed = false;
            state.lastInsertIndexHost.clear();
            state.lastPageSizesHost.clear();
            state.lastPageIndexHost.clear();
            state.lastDecodePageLensHost.clear();
            state.lastPastKeyHosts.clear();
        }

        using Qwen3CudaGraphStateKey = std::tuple<const Qwen3Model*, int, int, int>;

        static std::mutex &Qwen3CudaGraphStatesMutex() {
            static std::mutex statesMutex;
            return statesMutex;
        }

        static std::map<Qwen3CudaGraphStateKey, std::unique_ptr<Qwen3CudaGraphDecodeState> > &Qwen3CudaGraphStates() {
            static std::map<Qwen3CudaGraphStateKey, std::unique_ptr<Qwen3CudaGraphDecodeState> > states;
            return states;
        }

        static Qwen3CudaGraphDecodeState &GetQwen3CudaGraphDecodeState(const Qwen3Model *model, int gpuId, int batch, int width = 1) {
            std::lock_guard<std::mutex> guard(Qwen3CudaGraphStatesMutex());
            auto &states = Qwen3CudaGraphStates();
            auto key = std::make_tuple(model, gpuId, batch, width);
            auto &state = states[key];
            if (state == nullptr) {
                state.reset(new Qwen3CudaGraphDecodeState());
            }
            return *state;
        }

        static void Qwen3DestroyCudaGraphDecodeStates(const Qwen3Model *model, int gpuId) {
            std::lock_guard<std::mutex> guard(Qwen3CudaGraphStatesMutex());
            auto &states = Qwen3CudaGraphStates();
            for (auto &it : states) {
                if (std::get<0>(it.first) == model && std::get<1>(it.first) == gpuId &&
                    it.second != nullptr) {
                    std::lock_guard<std::mutex> stateGuard(it.second->mutex);
                    Qwen3DestroyCudaGraph(*it.second);
                }
            }
        }

        static void Qwen3EraseCudaGraphDecodeStates(const Qwen3Model *model) {
            std::lock_guard<std::mutex> guard(Qwen3CudaGraphStatesMutex());
            auto &states = Qwen3CudaGraphStates();
            for (auto it = states.begin(); it != states.end();) {
                if (std::get<0>(it->first) == model) {
                    it = states.erase(it);
                } else {
                    ++it;
                }
            }
        }

        static bool Qwen3CudaGraphEnabled() {
            return GetFastllmEnv().cudaGraph;
        }

        static void Qwen3PrepareGraphCudaTensor(Data &dst, const Data &src, int device) {
            AssertInFastLLM(src.dataDevice == DataDevice::CUDA && src.cudaData != nullptr,
                            "Qwen3 CUDA graph requires CUDA source tensor.\n");
            FastllmCudaSetDevice(device);

            bool needReset = dst.isFake || dst.dataDevice != DataDevice::CUDA ||
                             dst.dataType != src.dataType || dst.dims != src.dims ||
                             (!dst.dataDeviceIds.empty() && dst.dataDeviceIds[0] != device);
            if (!needReset && dst.cudaData != nullptr) {
                int ptrDevice = GetPointerDeviceId(dst.cudaData);
                needReset = ptrDevice >= 0 && ptrDevice != device;
            }
            if (needReset) {
                if (dst.isFake) {
                    dst.isFake = false;
                    dst.cpuData = nullptr;
                    dst.cudaData = nullptr;
                    dst.deviceData = nullptr;
                    dst.expansionSize = 0;
                    dst.expansionBytes = 0;
                } else {
                    dst.FreeSpace();
                }
                Qwen3CudaClearMultiDeviceState(dst);
                dst.dataType = src.dataType;
                dst.UpdateUnitSize();
                dst.dataDevice = DataDevice::CUDA;
                dst.dataDeviceIds = {device};
                dst.Resize(src.dims);
            }
            dst.Allocate(false);
            FastllmCudaCopyFromDeviceToDevice(dst.cudaData, src.cudaData, src.GetBytes());
        }

        static void Qwen3PrepareGraphIntTensor(Data &dst, int device, const std::vector<int> &host) {
            AssertInFastLLM(!host.empty(), "Qwen3 CUDA graph got empty int metadata.\n");
            FastllmCudaSetDevice(device);
            bool needReset = dst.isFake || dst.dataDevice != DataDevice::CUDA ||
                             dst.dataType != DataType::INT32 ||
                             dst.dims != std::vector<int>{(int)host.size()} ||
                             (!dst.dataDeviceIds.empty() && dst.dataDeviceIds[0] != device);
            if (!needReset && dst.cudaData != nullptr) {
                int ptrDevice = GetPointerDeviceId(dst.cudaData);
                needReset = ptrDevice >= 0 && ptrDevice != device;
            }
            if (needReset) {
                if (dst.isFake) {
                    dst.isFake = false;
                    dst.cpuData = nullptr;
                    dst.cudaData = nullptr;
                    dst.deviceData = nullptr;
                    dst.expansionSize = 0;
                    dst.expansionBytes = 0;
                } else {
                    dst.FreeSpace();
                }
                Qwen3CudaClearMultiDeviceState(dst);
                dst.dataType = DataType::INT32;
                dst.UpdateUnitSize();
                dst.dataDevice = DataDevice::CUDA;
                dst.dataDeviceIds = {device};
                dst.Resize({(int)host.size()});
            }
            dst.Allocate(false);
            FastllmCudaCopyFromHostToDevice(dst.cudaData, (void*)host.data(), host.size() * sizeof(int32_t));
            dst.cpuIntDatas = host;
        }

        static void Qwen3CudaRMSNorm(Qwen3CudaDirectRunner &runner,
                                     const Data &input, Data &weight,
                                     float eps, Data &output) {
            runner.Run("RMSNorm",
                       DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                       FloatDict{{"eps", eps}}, IntDict(), {"output"});
        }

        static void Qwen3CudaEmbeddingDirect(Qwen3CudaDirectRunner &runner,
                                             const Data &input, Data &weight, Data &output) {
            runner.Run("EmbeddingDirect",
                       DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                       FloatDict(), IntDict(), {"output"}, false);
        }

        static void Qwen3CudaRMSNormPart(Qwen3CudaDirectRunner &runner,
                                         const Data &input, Data &weight,
                                         float eps, int start, int end, Data &output) {
            runner.Run("RMSNormPart",
                       DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                       FloatDict{{"eps", eps}}, IntDict{{"start", start}, {"end", end}}, {"output"});
        }

        static void Qwen3CudaLinear(Qwen3CudaDirectRunner &runner,
                                    Data &input, Data &weight,
                                    const Data &bias, Data &output) {
            runner.Run("Linear",
                       DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}},
                       FloatDict(), IntDict(), {"output"});
        }

        static void Qwen3CudaLinearSwiglu(Qwen3CudaDirectRunner &runner,
                                          Data &input, Data &weight,
                                          const Data &bias, Data &middle, Data &output) {
            runner.Run("LinearSwiglu",
                       DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias},
                                {"middle", &middle}, {"output", &output}},
                       FloatDict(), IntDict(), {"middle", "output"});
        }

        static void Qwen3CudaSwiglu(Qwen3CudaDirectRunner &runner,
                                    Data &input, Data &output) {
            runner.Run("Swiglu",
                       DataDict{{"input", &input}, {"output", &output}},
                       FloatDict(), IntDict(), {"output"});
        }

        static void Qwen3CudaLinearAddBlock(Qwen3CudaDirectRunner &runner,
                                            Data *input, Data *weight, Data *bias,
                                            Data *middle, Data *output) {
            runner.Run("LinearAdd",
                       DataDict{{"input", input}, {"weight", weight}, {"bias", bias},
                                {"middle", middle}, {"output", output}},
                       FloatDict(), IntDict(), {"middle"});
        }

        static bool Qwen3CudaEnvDefaultEnabled(const char *name) {
            const char *env = std::getenv(name);
            if (env == nullptr || env[0] == '\0') {
                return true;
            }
            return std::strcmp(env, "0") != 0 &&
                   std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
                   std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
                   std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
        }

        static int Qwen3CudaEnvInt(const char *name, int fallback) {
            const char *env = std::getenv(name);
            if (env == nullptr || env[0] == '\0') {
                return fallback;
            }
            char *end = nullptr;
            long value = std::strtol(env, &end, 10);
            if (end == env || value <= 0 || value > 4096) {
                return fallback;
            }
            return (int)value;
        }

        static bool Qwen3CudaShouldTryCutlassSwigluLinearAdd(int tokens) {
            int minBatch = Qwen3CudaEnvInt("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8);
            return tokens >= minBatch;
        }

        static bool Qwen3CudaCanUseSwigluLinearAdd(
                const Data &input, const Data &gateUp, const Data &down,
                const Data &downBias, const Data &hiddenStates, bool tensorParallel) {
            if (tensorParallel ||
                !Qwen3CudaEnvDefaultEnabled("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_SWIGLU_QUANT")) {
                return false;
            }
            if (input.dims.empty() || gateUp.dims.size() != 2 || down.dims.size() != 2 ||
                hiddenStates.dims.empty()) {
                return false;
            }
            if (input.dims.back() <= 0) {
                return false;
            }
            int inter = down.dims[1];
            int hidden = hiddenStates.dims.back();
            int n = input.Count(0) / input.dims.back();
            int minBatch = Qwen3CudaEnvInt("FASTLLM_CUDA_CUTLASS_LINEAR_FP8_MIN_BATCH", 8);
            if (n < minBatch) {
                return false;
            }
            return (input.dataType == DataType::FLOAT16 || input.dataType == DataType::BFLOAT16) &&
                   hiddenStates.dataType == input.dataType &&
                   down.dataType == DataType::FP8_E4M3 &&
                   down.blockM == 128 && down.blockK == 128 && !down.scales.empty() &&
                   gateUp.dims[0] == inter * 2 && down.dims[0] == hidden &&
                   (inter % 128) == 0 && (hidden % 128) == 0 &&
                   (downBias.dims.empty() || downBias.dataType == DataType::FLOAT32);
        }

        static bool Qwen3CudaTrySwigluLinearResidualReduce(
                Qwen3CudaDirectRunner &runner,
                Data &input, Data &gateUp, Data &gateUpBias,
                Data &down, Data &downBias,
                Data &gateUpResult, Data &swigluResult, Data &middle, Data &hiddenStates,
                bool tensorParallel) {
            if (!Qwen3CudaCanUseSwigluLinearAdd(input, gateUp, down, downBias, hiddenStates, tensorParallel)) {
                return false;
            }
            Qwen3CudaLinear(runner, input, gateUp, gateUpBias, gateUpResult);
            std::vector<int> dims = gateUpResult.dims;
            dims.back() = down.dims[0];
            middle.dataType = gateUpResult.dataType;
            Qwen3CudaPrepareLocalOutput(middle, runner.DeviceId());
            middle.Resize(dims);
            middle.Allocate(false);
            int n = gateUpResult.Count(0) / gateUpResult.dims.back();
            int m = gateUpResult.dims.back() / 2;
            int k = down.dims[0];
            if (!FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(
                    gateUpResult, down, downBias, middle, n, m, k)) {
                Qwen3CudaSwiglu(runner, gateUpResult, swigluResult);
                Qwen3CudaLinearAddBlock(runner, &swigluResult, &down, &downBias, &middle, &hiddenStates);
                return true;
            }
            FastllmCudaAddTo(hiddenStates, middle, 1.0f);
            return true;
        }

        static void Qwen3CudaSplit(Qwen3CudaDirectRunner &runner,
                                   Data &input, int axis, int start, int end, Data &output) {
            runner.Run("Split",
                       DataDict{{"input", &input}, {"output", &output}},
                       FloatDict(), IntDict{{"axis", axis}, {"start", start}, {"end", end}}, {"output"});
        }

        static void Qwen3CudaCat(Qwen3CudaDirectRunner &runner,
                                 Data &input0, Data &input1, int axis, Data &output) {
            runner.Run("Cat",
                       DataDict{{"input0", &input0}, {"input1", &input1}, {"output", &output}},
                       FloatDict(), IntDict{{"axis", axis}}, {"output"});
        }

        static void Qwen3CudaCatBatch(Qwen3CudaDirectRunner &runner,
                                      std::vector<Data*> &inputs, int axis, Data &output) {
            runner.Run("CatBatch",
                       DataDict{{"input", (Data*)inputs.data()}, {"output", &output}},
                       FloatDict(), IntDict{{"axis", axis}, {"input___batch", (int)inputs.size()}},
                       {"output"});
        }

        static void Qwen3CudaPermuteSelf(Qwen3CudaDirectRunner &runner,
                                         Data &input, const std::vector<int> &axis) {
            Data axisData = Data(DataType::INT32PARAM, {(int)axis.size()});
            axisData.Allocate();
            for (int i = 0; i < axisData.Count(0); i++) {
                ((int32_t*)axisData.cpuData)[i] = axis[i];
            }
            runner.Run("PermuteSelf",
                       DataDict{{"input", &input}, {"axis", &axisData}},
                       FloatDict(), IntDict());
        }

        static void Qwen3CudaAddTo(Qwen3CudaDirectRunner &runner,
                                   Data &input0, const Data &input1, float alpha = 1.0f) {
            runner.Run("AddTo",
                       DataDict{{"input0", &input0}, {"input1", (Data*)&input1}},
                       FloatDict{{"alpha", alpha}}, IntDict());
        }

        static void Qwen3CudaToDataType(Qwen3CudaDirectRunner &runner, Data &input, DataType dataType) {
            if (input.dataType == dataType) {
                return;
            }
            if (dataType == DataType::FLOAT32) {
                runner.Run("ToFloat32", DataDict{{"input", &input}});
            } else if (dataType == DataType::FLOAT16) {
                runner.Run("ToFloat16", DataDict{{"input", &input}});
            } else if (dataType == DataType::BFLOAT16) {
                runner.Run("ToBFloat16", DataDict{{"input", &input}});
            } else {
                ErrorInFastLLM("Qwen3CudaToDataType: unsupported data type.\n");
            }
        }

        static void Qwen3CudaLinearResidualReduce(
                Qwen3CudaDirectRunner &runner,
                Data &input, Data &weight, Data &bias,
                Data &middle, Data &hiddenStates,
                bool tensorParallel, bool firstTensorParallelRank,
                int gpuId) {
            DataType residualType = hiddenStates.dataType;
            bool canAddDirectly = input.dataType == residualType;

            if (tensorParallel) {
                if (firstTensorParallelRank) {
                    if (canAddDirectly) {
                        Qwen3CudaLinearAddBlock(runner, &input, &weight, &bias, &middle, &hiddenStates);
                    } else {
                        Qwen3CudaLinear(runner, input, weight, bias, middle);
                        Qwen3CudaToDataType(runner, middle, residualType);
                        Qwen3CudaAddTo(runner, hiddenStates, middle);
                    }
                } else {
                    Qwen3CudaLinear(runner, input, weight, bias, hiddenStates);
                    Qwen3CudaToDataType(runner, hiddenStates, residualType);
                }
                FastllmNcclAllReduce(hiddenStates.cudaData, hiddenStates.cudaData,
                                     hiddenStates.Count(0), hiddenStates.dataType, gpuId);
                return;
            }

            if (canAddDirectly) {
                Qwen3CudaLinearAddBlock(runner, &input, &weight, &bias, &middle, &hiddenStates);
            } else {
                Qwen3CudaLinear(runner, input, weight, bias, middle);
                Qwen3CudaToDataType(runner, middle, residualType);
                Qwen3CudaAddTo(runner, hiddenStates, middle);
            }
        }

        static void PrepareAttentionInput(Qwen3CudaDirectRunner &runner, Data &hidden, Data &norm,
                Data &qkv, bool mergedGate, float eps, Data &out, GatedProjectionBuffers &buffers) {
            if (mergedGate && hidden.dataType == BFLOAT16 && !hidden.dims.empty() &&
                hidden.dims.back() == 6656 && norm.dataType == FLOAT32 && norm.Count(0) == 6656 &&
                buffers.PrepareInput(norm, qkv, hidden.Count(0) / 6656)) {
                Qwen3CudaPrepareLocalOutput(out, runner.DeviceId());
                out.dataType = BFLOAT16;
                out.Resize(hidden.dims);
                out.Allocate(false);
                FastllmCudaMuseRMSNorm6656ToFp8(hidden.cudaData, norm.cudaData,
                    buffers.packed, buffers.scales, int(hidden.Count(0) / 6656), eps);
            } else {
                Qwen3CudaRMSNorm(runner, hidden, norm, eps, out);
            }
        }

        static void PrepareBf16Projection(Data &out, const Data &hidden, int gpuId) {
            Qwen3CudaPrepareLocalOutput(out, gpuId);
            out.dataType = BFLOAT16;
            out.Resize(hidden.dims);
            out.Allocate(false);
        }

        // A post-norm residual must normalize the sum of all TP shards.
        // Share the same order and scratch buffers between eager and graph execution.
        template <typename LocalWeight>
        static void RunGatedDecoderTail(Qwen3CudaDirectRunner &runner, LocalWeight local,
                int layer, int layers, float normEps, float postNormEps, int gpuId, bool tensorParallel,
                Data &hidden, Data &normalized, Data &attention, Data &projected,
                Data &gateUp, Data &activated, Data &gate,
                int gateStride, int gateOffset, int packedWidth, GatedProjectionBuffers &buffers) {
            const std::string p = "model.layers." + std::to_string(layer) + ".";
            auto finishPostNorm = [&](const std::string &norm, Data &proj, Data *next, Data *nextMerge) {
                if (tensorParallel) {
                    FastllmNcclAllReduce(proj.cudaData, proj.cudaData,
                                         proj.Count(0), proj.dataType, gpuId);
                }
                auto &post = local(p + norm);
                if (hidden.dataType == BFLOAT16 && proj.dataType == BFLOAT16 &&
                    hidden.dims.back() == 6656 && proj.dims == hidden.dims &&
                    post.dataType == FLOAT32 && post.Count(0) == 6656 &&
                    (!next || (next->dataType == FLOAT32 && next->Count(0) == 6656 &&
                               normalized.dataType == BFLOAT16 && normalized.dims == hidden.dims))) {
                    const uint64_t rows64 = hidden.Count(0) / 6656;
                    if (next && nextMerge && buffers.PrepareInput(*next, *nextMerge, rows64)) {
                        FastllmCudaMusePostNormResidualToFp8(proj.cudaData, hidden.cudaData, post.cudaData,
                            next->cudaData, buffers.packed, buffers.scales, int(rows64), postNormEps, normEps);
                        return;
                    }
                    FastllmCudaMusePostNormResidual(proj.cudaData, hidden.cudaData, post.cudaData,
                        next ? next->cudaData : nullptr, normalized.cudaData, int(rows64),
                        postNormEps, normEps);
                    return;
                }
                Qwen3CudaRMSNorm(runner, proj, post, postNormEps, proj);
                Qwen3CudaAddTo(runner, hidden, proj);
                if (next) Qwen3CudaRMSNorm(runner, hidden, *next, normEps, normalized);
            };

            // 1. Attention output projection + post-attention norm + pre-feedforward norm.
            {
                auto &weight = local(p + "self_attn.o_proj.weight");
                bool fused = buffers.attention == GatedProjectionBuffers::Projected;
                if (buffers.attention == GatedProjectionBuffers::Gated) {
                    Qwen3CudaLinear(runner, attention, weight, *GetEmptyData(), projected);
                    fused = true;
                }
                if (!fused && attention.dataType == BFLOAT16 && weight.dataType == FP8_E4M3 &&
                    attention.Count(0) >= 8ULL * attention.dims.back() && FastllmCudaRuntimeArch() == 120) {
                    PrepareBf16Projection(projected, hidden, gpuId);
                    fused = FastllmCudaBFloat16FP8GatedProjection(
                        attention, gate, weight, projected, gateStride, gateOffset);
                }
                if (!fused) {
                    if (gateStride > 0 && attention.dataType == BFLOAT16 && gate.dataType == BFLOAT16) {
                        const int cols = attention.dims.back();
                        const int rows = int(attention.Count(0) / cols);
                        FastllmCudaMuseSigmoidMulToStrided(
                            attention.cudaData, gate.cudaData, rows, cols, gateStride, gateOffset);
                    } else if (gateStride > 0) {
                        Data gateSlice;
                        Qwen3CudaSplit(runner, gate, -1, gateOffset, gateOffset + attention.dims.back(), gateSlice);
                        runner.Run("SigmoidMulTo", DataDict{{"input", &attention}, {"gate", &gateSlice}},
                                   FloatDict(), IntDict(), {"input"});
                    } else {
                        runner.Run("SigmoidMulTo", DataDict{{"input", &attention}, {"gate", &gate}},
                                   FloatDict(), IntDict(), {"input"});
                    }
                    Qwen3CudaLinear(runner, attention, weight, *GetEmptyData(), projected);
                }
                finishPostNorm("post_attention_layernorm.weight", projected,
                               &local(p + "pre_feedforward_layernorm.weight"), nullptr);
            }

            // 2. MLP GateUp + SwiGLU + Down + post-feedforward norm (+ fused next-layer input norm/quant).
            // The last layer only needs the residual. Prefill gathers the last token before the head norm.
            Data *next = nullptr, *nextMerge = nullptr;
            if (layer + 1 < layers) {
                const auto prefix = "model.layers." + std::to_string(layer + 1) + ".";
                next = &local(prefix + "input_layernorm.weight");
                auto &candidate = local(prefix + "self_attn.mergeqkv.weight");
                if (candidate.dims.size() == 2 && candidate.dims[0] == packedWidth) nextMerge = &candidate;
            }
            auto &gateUpWeight = local(p + "mlp.gateup_proj.weight");
            auto &downWeight = local(p + "mlp.down_proj.weight");
            bool fusedMlp = false;
#ifndef USE_ROCM
            if (gateUpWeight.dataType == FRACTIONAL_Q4 && normalized.dataType == BFLOAT16 &&
                normalized.Count(0) / normalized.dims.back() > 64 && FastllmCudaRuntimeArch() >= 75) {
                auto dims = normalized.dims;
                dims.back() = gateUpWeight.dims[0] / 2;
                Qwen3CudaPrepareLocalOutput(activated, gpuId);
                activated.dataType = BFLOAT16;
                activated.Resize(dims);
                activated.Allocate(false);
                if (FastllmCudaFractionalQ4Linear(normalized, gateUpWeight, activated, true)) {
                    Qwen3CudaLinear(runner, activated, downWeight, *GetEmptyData(), projected);
                    fusedMlp = true;
                }
            }
#endif
            if (normalized.dataType == BFLOAT16 && gateUpWeight.dataType == FP8_E4M3 &&
                downWeight.dataType == FP8_E4M3 && !normalized.dims.empty() &&
                normalized.dims.back() == 6656 && gateUpWeight.dims.size() == 2 &&
                downWeight.dims.size() == 2 && downWeight.dims[0] == 6656 &&
                downWeight.dims[1] * 2 == gateUpWeight.dims[0] &&
                FastllmCudaRuntimeArch() == 120) {
                const uint64_t rows64 = normalized.Count(0) / 6656;
                const int inter = downWeight.dims[1];
                const bool decode = rows64 >= 8 && rows64 <= 16;
                const bool canProject = (decode || rows64 >= 24) && rows64 <= INT_MAX && inter % 128 == 0 &&
                    FastllmCudaCutlassCanLinearFP8E4M3Block128(downWeight, BFLOAT16, int(rows64), inter, 6656);
                if (canProject && (decode || layer > 0)) {
                    void *packed = nullptr;
                    float *scales = nullptr;
                    if (FastllmCudaCutlassAcquireFp8InputScratch(int(rows64), inter, &packed, &scales) &&
                        TryFastllmCudaBlockFp8LinearSwigluToFp8(normalized, gateUpWeight, packed, scales, buffers.gateUpScratch)) {
                        PrepareBf16Projection(projected, hidden, gpuId);
                        fusedMlp = FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
                                packed, scales, downWeight, projected, int(rows64), inter, 6656);
                    }
                } else if (canProject && FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAvailable()) {
                    Qwen3CudaLinear(runner, normalized, gateUpWeight, *GetEmptyData(), gateUp);
                    PrepareBf16Projection(projected, hidden, gpuId);
                    fusedMlp = FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(
                            gateUp, downWeight, *GetEmptyData(), projected, int(rows64), inter, 6656);
                }
            }
            if (!fusedMlp) {
                Qwen3CudaLinearSwiglu(runner, normalized, gateUpWeight, *GetEmptyData(), gateUp, activated);
                Qwen3CudaLinear(runner, activated, downWeight, *GetEmptyData(), projected);
            }
            finishPostNorm("post_feedforward_layernorm.weight", projected, next, nextMerge);
        }

        static void Qwen3CudaConvertToDataType(Qwen3CudaDirectRunner &runner,
                                               const Data &input, Data &output, DataType dataType) {
            if (dataType == DataType::FLOAT32) {
                runner.Run("ConvertToFloat32",
                           DataDict{{"input", (Data*)&input}, {"output", &output}},
                           FloatDict(), IntDict(), {"output"});
            } else if (dataType == DataType::FLOAT16) {
                runner.Run("ConvertToFloat16",
                           DataDict{{"input", (Data*)&input}, {"output", &output}},
                           FloatDict(), IntDict(), {"output"});
            } else if (dataType == DataType::BFLOAT16) {
                runner.Run("ConvertToBFloat16",
                           DataDict{{"input", (Data*)&input}, {"output", &output}},
                           FloatDict(), IntDict(), {"output"});
            } else {
                ErrorInFastLLM("Qwen3CudaConvertToDataType: unsupported data type.\n");
            }
        }

        static void Qwen3CudaAppendPagedCache(Qwen3CudaDirectRunner &runner,
                                              PagedCacheManager &pagedCacheManager,
                                              Data &cache, Data &input) {
            runner.Run("AppendPagedCache",
                       DataDict{{"pagedCacheManager", (Data*)&pagedCacheManager},
                                {"cache", &cache}, {"input", &input}},
                       FloatDict(), IntDict());
        }

        // Validate the entire batch before reserving anything. A fallback must
        // never append a second time to partially updated request caches.
        static bool ReserveMusePrefillPages(Qwen3CudaDirectRunner &runner, int layer,
                const std::vector<Data*> &keys, const std::vector<Data*> &values,
                const std::vector<int> &lengths, int batch, int tokens, int heads,
                FastllmMusePageMap &map, int maxPages) {
            if (batch <= 0 || batch > FastllmMusePageMap::capacity || lengths.size() < batch) return false;
            for (int b = 0; b < batch; ++b) {
                if (keys[b]->dataType != BFLOAT16 || values[b]->dataType != BFLOAT16 ||
                    lengths[b] <= 0 || keys[b]->lastPageLen != values[b]->lastPageLen ||
                    keys[b]->pageIndex.size() != values[b]->pageIndex.size()) return false;
            }
            Data desc(BFLOAT16);
            Qwen3CudaPrepareLocalOutput(desc, runner.DeviceId());
            desc.Resize({heads, tokens, 128});
            auto *km = AllocatePagedCacheManager(layer * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, -1, maxPages);
            auto *vm = AllocatePagedCacheManager(layer * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, -1, maxPages);
            const int pageLen = km->pageLen;
            if (!km->cudaData || !vm->cudaData || pageLen <= 0 || vm->pageLen != pageLen ||
                km->dataType != BFLOAT16 || vm->dataType != BFLOAT16) return false;
            int total = 0, spans = 0;
            for (int b = 0; b < batch; ++b) {
                if ((keys[b]->pagedKVCacheData && keys[b]->pagedKVCacheData != km) ||
                    (values[b]->pagedKVCacheData && values[b]->pagedKVCacheData != vm)) return false;
                const int offset = keys[b]->pageIndex.empty() ? 0 : keys[b]->lastPageLen % pageLen;
                spans += (offset + lengths[b] + pageLen - 1) / pageLen;
                total += lengths[b];
            }
            if (total != tokens || spans > FastllmMusePageMap::capacity) return false;

            int token = 0;
            for (int b = 0; b < batch; ++b) {
                auto &key = *keys[b], &value = *values[b];
                const bool partial = !key.pageIndex.empty() && key.lastPageLen < pageLen;
                int offset = partial ? key.lastPageLen : 0;
                size_t page = key.pageIndex.size() - (partial ? 1 : 0);
                desc.Resize({heads, lengths[b], 128});
                auto reserve = [&](PagedCacheManager *pool, Data &cache) {
                    runner.Run("AppendPagedCache", {{"pagedCacheManager", pool}, {"cache", &cache},
                               {"input", &desc}}, {}, {{"reserveOnly", 1}});
                };
                reserve(km, key);
                reserve(vm, value);
                const int end = token + lengths[b];
                while (token < end) {
                    const int next = token + std::min(end - token, pageLen - offset);
                    map.spans[map.count++] = {next, key.pageIndex[page] * pageLen + offset - token,
                                              value.pageIndex[page] * pageLen + offset - token};
                    token = next;
                    ++page;
                    offset = 0;
                }
            }
            return true;
        }

        static void Qwen3CudaGenerateAppendPagedCacheBatchParams(
                Qwen3CudaDirectRunner &runner,
                PagedCacheManager &pagedCacheManager,
                const std::vector<Data*> &pastKeys,
                int batch,
                Data &insertIndexs,
                Data &insertPositions) {
            runner.Run("GenerateAppendPagedCacheBatchParams",
                       DataDict{{"pagedCacheManager", (Data*)&pagedCacheManager},
                                {"pastKeys", (Data*)pastKeys.data()},
                                {"insertIndexs", &insertIndexs},
                                {"insertPositions", &insertPositions}},
                       FloatDict(),
                       IntDict{{"batch", batch}, {"pastKeys___batch", (int)pastKeys.size()}},
                       {"insertIndexs", "insertPositions"});
        }

        static void Qwen3CudaGeneratePagedBatchParams(
                Qwen3CudaDirectRunner &runner,
                const Data &q,
                const std::vector<Data*> &pastKeys,
                int batch,
                Data &qSizes,
                Data &pageSizes,
                Data &pageIndexs,
                Data &lastPageLens,
                const std::vector<int> &seqLens,
                bool lastPageLensOnDevice = false) {
            IntDict intParams = {
                    {"batch", batch},
                    {"pastKeys___batch", (int)pastKeys.size()},
                    {"lastPageLensOnDevice", (int)lastPageLensOnDevice},
                    {"seqLens___size", (int)seqLens.size()}
            };
            for (int i = 0; i < (int)seqLens.size(); i++) {
                intParams["seqLens___" + std::to_string(i)] = seqLens[i];
            }
            runner.Run("GeneratePagedBatchParams",
                       DataDict{{"q", (Data*)&q},
                                {"pastKeys", (Data*)pastKeys.data()},
                                {"qSizes", &qSizes},
                                {"pageSizes", &pageSizes},
                                {"pageIndexs", &pageIndexs},
                                {"lastPageLens", &lastPageLens}},
                       FloatDict(), intParams,
                       {"qSizes", "pageSizes", "pageIndexs", "lastPageLens"});
        }

        static void Qwen3CudaAttentionPagedBatch(
                Qwen3CudaDirectRunner &runner,
                Data &q,
                Data &kCaches,
                Data &vCaches,
                Data &qSizes,
                Data &pageSizes,
                Data &pageIndexs,
                Data &lastPageLens,
                Data &output,
                int group,
                float scale,
                int attentionType,
                bool inited,
                bool enableCudaGraph = false,
                int flashInferCudaGraph = -1,
                int windowLeft = -1) {
            runner.Run("AttentionPagedBatch",
                       DataDict{{"q", &q}, {"kCaches", &kCaches}, {"vCaches", &vCaches},
                                {"output", &output}, {"qSizes", &qSizes}, {"pageSizes", &pageSizes},
                                {"pageIndexs", &pageIndexs}, {"lastPageLens", &lastPageLens}},
                       FloatDict{{"scale", scale}},
                       IntDict{{"group", group}, {"attentionType", attentionType}, {"inited", (int)inited},
                               {"sync", 0}, {"enableCudaGraph", (int)enableCudaGraph},
                               {"flashInferCudaGraph", flashInferCudaGraph}, {"windowLeft", windowLeft}},
                       {"output"});
        }

        static void Qwen3CudaQKVRMSNormRopeSplitAppendPagedCache(
                Qwen3CudaDirectRunner &runner,
                Data &qkv,
                Data &qNormWeight,
                Data &kNormWeight,
                const Data &positionIds,
                Data &qOutput,
                Data &pagedKCacheData,
                Data &pagedVCacheData,
                Data &insertIndexs,
                Data &insertPositions,
                int qHeads,
                int kHeads,
                int headDim,
                int rotaryDim,
                float eps,
                float ropeTheta,
                float ropeScale,
                int pageLen,
                int batch,
                bool doQKNorm,
                Data *lastPageLens, const RopeConfig *ropeConfig) {
            DataDict datas = {
                    {"qkv", &qkv},
                    {"qNormWeight", &qNormWeight},
                    {"kNormWeight", &kNormWeight},
                    {"positionIds", (Data*)&positionIds},
                    {"qOutput", &qOutput},
                    {"pagedKCacheData", &pagedKCacheData},
                    {"pagedVCacheData", &pagedVCacheData},
                    {"insertIndexs", &insertIndexs},
                    {"insertPositions", &insertPositions}
            };
            std::vector<std::string> outputs = {"qOutput"};
            if (lastPageLens != nullptr) {
                datas["lastPageLens"] = lastPageLens;
                outputs.push_back("lastPageLens");
            }
            FloatDict floats = {{"eps", eps}, {"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}};
            IntDict ints = {{"q_heads", qHeads}, {"k_heads", kHeads}, {"head_dim", headDim},
                               {"rotaryDim", rotaryDim}, {"pageLen", pageLen}, {"batch", batch},
                               {"doQKNorm", (int)doQKNorm}};
            if (ropeConfig) ropeConfig->AddFusedParams(floats, ints);
            runner.Run("QKVRMSNormRopeSplitAppendPagedCache",
                       datas,
                       floats,
                       ints,
                       outputs);
        }

        static void Qwen3CudaAttentionPagedBlock(
                Qwen3CudaDirectRunner &runner,
                Data *attenInput,
                Data *mergeQkvWeight, Data *mergeQkvBias,
                Data *qWeight, Data *qBias,
                Data *kWeight, Data *kBias,
                Data *vWeight, Data *vBias,
                Data *preQNormWeight, Data *preKNormWeight,
                Data *qNormWeight, Data *kNormWeight,
                Data *oWeight,
                Data *allPositionIds,
                std::vector<std::pair<Data*, Data*>> *pastKeyValues,
                std::vector<Data*> *batchPastKeys,
                std::vector<Data*> *batchPastValues,
                Data *qkv, Data *q, Data *attenOutput, Data *attenLastOutput,
                Data *qForAttentionHolder,
                Data *insertIndexs, Data *insertPositions,
                Data *qSizes, Data *pageSizes, Data *pageIndexs, Data *lastPageLens,
                bool *generatedAppendParams, bool *generatedDecodeParams,
                int batch, int blockCnt, int layerIdx,
                const std::vector<int> &seqLens,
                int numAttentionHeads, int numKeyValueHeads, int headDim,
                int rotaryDim, float rmsNormEps,
                float ropeBase, float ropeFactor, int maxPositions,
                int ropeType, const RopeConfig *ropeConfig,
                bool kvCacheInCPU,
                bool isPrefill,
                Data *hiddenStates,
                bool doQKNorm,
                bool doPostQKNorm,
                int pagedCacheLayerOffset,
                bool externalDecodeMeta, bool enableCudaGraph, int flashInferCudaGraph,
                int windowLeft, Data *gateWeight, Data *gate, GatedProjectionBuffers &buffers,
                int maxPages = -1) {
            bool paired = false;
            bool mergedQkv = !mergeQkvWeight->dims.empty();
            buffers.attention = GatedProjectionBuffers::Raw;
            auto *inputNorm = buffers.inputNorm;
            buffers.inputNorm = nullptr;
            const bool mergedQkvGate = mergedQkv && gateWeight && mergeQkvWeight->dims.size() == 2 &&
                mergeQkvWeight->dims[0] == (2 * numAttentionHeads + 2 * numKeyValueHeads) * headDim;
            if (mergedQkv) {
                mergeQkvWeight->tpPackType = TP_PACK_QKV;
                mergeQkvWeight->tpQHeads = numAttentionHeads;
                mergeQkvWeight->tpKVHeads = numKeyValueHeads;
                mergeQkvWeight->tpHeadDim = headDim;
                if (mergedQkvGate) {
                    bool projected = false;
                    if (inputNorm && mergeQkvBias->dims.empty() && attenInput->dataType == BFLOAT16 &&
                        !attenInput->dims.empty() && mergeQkvWeight->dataType == FP8_E4M3 &&
                        FastllmCudaRuntimeArch() == 120) {
                        const int inner = attenInput->dims.back();
                        const uint64_t rows64 = attenInput->Count(0) / inner;
                        if (rows64 > 0 && rows64 <= INT_MAX) {
                            auto shape = attenInput->dims;
                            shape.back() = mergeQkvWeight->dims[0];
                            qkv->dataType = BFLOAT16;
                            Qwen3CudaPrepareLocalOutput(*qkv, runner.DeviceId());
                            qkv->Resize(shape);
                            qkv->Allocate(false);
                            projected = FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
                                buffers.packed, buffers.scales, *mergeQkvWeight, *qkv,
                                int(rows64), inner, mergeQkvWeight->dims[0]);
                        }
                    }
                    if (!projected) {
                        if (inputNorm) Qwen3CudaRMSNorm(runner, *hiddenStates, *inputNorm, rmsNormEps, *attenInput);
                        Qwen3CudaLinear(runner, *attenInput, *mergeQkvWeight, *mergeQkvBias, *qkv);
                    }
                    paired = true;
                } else {
                    // Both projections read the same normalized input. Keep the
                    // original weights and write directly to the two graph buffers.
                    if (gateWeight && !gateWeight->dims.empty() && gate && mergeQkvBias->dims.empty() &&
                        attenInput->dataType == BFLOAT16 && attenInput->dims.back() == 6656 &&
                        mergeQkvWeight->dataType == FP8_E4M3 && gateWeight->dataType == FP8_E4M3 &&
                        FastllmCudaRuntimeArch() == 120) {
                        auto prepare = [&](Data &out, Data &w) {
                            auto shape = attenInput->dims;
                            shape.back() = w.dims[0];
                            out.dataType = BFLOAT16;
                            Qwen3CudaPrepareLocalOutput(out, runner.DeviceId());
                            out.Resize(shape);
                            out.Allocate(false);
                        };
                        const auto rows = attenInput->Count(0) / 6656;
                        if (rows == 1 || rows == 2 || rows == 4 || rows >= 8) {
                            prepare(*qkv, *mergeQkvWeight);
                            prepare(*gate, *gateWeight);
                            if (rows < 8) {
                                paired = FastllmCudaBFloat16FP8LinearPair(*attenInput, *mergeQkvWeight, *gateWeight, *qkv, *gate);
                            } else {
                                // Both CUTLASS projections use the same group-128 activation scales.
                                Data *weights[] = {mergeQkvWeight, gateWeight};
                                Data *outputs[] = {qkv, gate};
                                paired = FastllmCudaCutlassLinearFP8E4M3Block128Multi(*attenInput, weights, outputs, 2);
                            }
                        }
                    }
                    if (!paired) Qwen3CudaLinear(runner, *attenInput, *mergeQkvWeight, *mergeQkvBias, *qkv);
                }
            } else {
                Data qResult, kResult, vResult, qkResult;
                Qwen3CudaLinear(runner, *attenInput, *qWeight, *qBias, qResult);
                Qwen3CudaLinear(runner, *attenInput, *kWeight, *kBias, kResult);
                Qwen3CudaLinear(runner, *attenInput, *vWeight, *vBias, vResult);
                Qwen3CudaCat(runner, qResult, kResult, -1, qkResult);
                Qwen3CudaCat(runner, qkResult, vResult, -1, *qkv);
            }
            if (gateWeight && !paired) Qwen3CudaLinear(runner, *attenInput, *gateWeight, *GetEmptyData(), *gate);

            if (doPostQKNorm) {
                int per = numKeyValueHeads * headDim;
                int qdim = numAttentionHeads * headDim;
                Qwen3CudaRMSNormPart(runner, *qkv, *preQNormWeight, rmsNormEps, 0, qdim, *qkv);
                Qwen3CudaRMSNormPart(runner, *qkv, *preKNormWeight, rmsNormEps, qdim, qdim + per, *qkv);
            }

            int targetSeqLength = 0;
            for (int b = 0; b < batch; b++) {
                Data &pastKey = *(*pastKeyValues)[b * blockCnt + layerIdx].first;
                Data &pastValue = *(*pastKeyValues)[b * blockCnt + layerIdx].second;
                if (kvCacheInCPU) {
                    pastKey.lockInCPU = true;
                    pastValue.lockInCPU = true;
                } else {
                    if (pastKey.dataDeviceIds.empty()) {
                        pastKey.dataDeviceIds = {runner.DeviceId()};
                    }
                    if (pastValue.dataDeviceIds.empty()) {
                        pastValue.dataDeviceIds = {runner.DeviceId()};
                    }
                    AssertInFastLLM(pastKey.dataDevice == DataDevice::CUDA &&
                                    pastValue.dataDevice == DataDevice::CUDA &&
                                    pastKey.dataDeviceIds[0] == runner.DeviceId() &&
                                    pastValue.dataDeviceIds[0] == runner.DeviceId(),
                                    "Qwen3 direct CUDA TP cache is not on the bound CUDA device.\n");
                }
                targetSeqLength = std::max(targetSeqLength,
                    (pastKey.dims.size() > 2) ? pastKey.dims[1] + seqLens[b] : seqLens[b]);
            }

            float curRopeTheta = ropeBase;
            if (targetSeqLength >= maxPositions && RoPEType::DYMAMIC_NTK == ropeType) {
                float scale = pow((ropeFactor * targetSeqLength / maxPositions) - (ropeFactor - 1),
                                  rotaryDim / (rotaryDim - 2));
                curRopeTheta = ropeBase * scale;
            }
            float ropeScale = (ropeType == RoPEType::LINEAR_SCALE) ? ropeFactor : 1.0f;

            for (int b = 0; b < batch; b++) {
                (*batchPastKeys)[b] = (*pastKeyValues)[b * blockCnt + layerIdx].first;
                (*batchPastValues)[b] = (*pastKeyValues)[b * blockCnt + layerIdx].second;
            }

            bool useFp8KVCache = ((*batchPastKeys)[0]->dataType == DataType::FP8_E4M3 ||
                                  (*batchPastValues)[0]->dataType == DataType::FP8_E4M3);
            if (useFp8KVCache) {
                AssertInFastLLM(!kvCacheInCPU, "FP8 KV cache doesn't support kvCacheInCPU.\n");
                AssertInFastLLM(qkv->dataDevice == DataDevice::CUDA, "FP8 KV cache requires CUDA paged attention.\n");
                AssertInFastLLM(headDim != 64, "FP8 KV cache is not supported when head_dim == 64.\n");
            }

            int bsz = attenInput->dims[0], seqlen = attenInput->dims[1];
            auto resolvePagedAttentionQType = [&](DataType cacheType, DataType queryType) -> DataType {
                if (cacheType == DataType::FLOAT16 || cacheType == DataType::BFLOAT16) {
                    return cacheType;
                }
                if (queryType == DataType::FLOAT16 || queryType == DataType::BFLOAT16) {
                    return queryType;
                }
                if (attenInput->dataType == DataType::BFLOAT16) {
                    return DataType::BFLOAT16;
                }
                return DataType::FLOAT16;
            };
            auto preparePagedAttentionQ = [&](Data &src, DataType cacheType, Data &casted) -> Data& {
                DataType targetType = resolvePagedAttentionQType(cacheType, src.dataType);
                if (src.dataType == targetType) {
                    return src;
                }
                Data &holder = qForAttentionHolder == nullptr ? casted : *qForAttentionHolder;
                Qwen3CudaConvertToDataType(runner, src, holder, targetType);
                return holder;
            };

            const bool useKvMem = (bool)(*batchPastKeys)[0]->kvMemConfig;
            const bool fractional = gateWeight && mergedQkv && mergeQkvWeight->dataType == FRACTIONAL_Q4;
            const bool fractionalKV = fractional && rotaryDim == 0 && windowLeft < 0;
            if (fractionalKV) {
                AssertInFastLLM(headDim == 128 && qkv->dataType == BFLOAT16 && doQKNorm,
                                "Muse fractional KV requires BF16 attention.");
                if (!isPrefill && (bsz != 1 || seqlen != batch ||
                    (*batchPastKeys)[0]->dataType != BFLOAT16 || (*batchPastValues)[0]->dataType != BFLOAT16))
                    isPrefill = true;
            }
            Data kvMemRawQ, kvMemRawK;
            if (useKvMem) isPrefill = true;
            if (!isPrefill && (*batchPastKeys)[0]->pagedKVCacheData == nullptr) {
                isPrefill = true;
            }

            // Keep the reduction and rotary rounding identical between a prompt,
            // ordinary decode and a block of DFlash verification queries.
            const bool fusedMuseQkv = gateWeight && bsz == 1 && doQKNorm && !useKvMem && !ropeConfig &&
                headDim == 128 && (rotaryDim == 128 || rotaryDim == 0) && qkv->dataType == BFLOAT16 &&
                qNormWeight->dataType == FLOAT32 && kNormWeight->dataType == FLOAT32 &&
                allPositionIds->dataType == FLOAT32 && allPositionIds->Count(0) == seqlen;
            auto gatedAttention = [&](Data &kCaches, Data &vCaches, const int32_t *queryOffsets) {
                const int rows = bsz * seqlen;
                const int curPageLen = kCaches.pageLen;
                bool used = false;
                if (mergedQkvGate && !kvCacheInCPU &&
                    kCaches.dataType == BFLOAT16 && vCaches.dataType == BFLOAT16 &&
                    qkv->dataType == BFLOAT16 && headDim == 128 &&
                    numAttentionHeads == numKeyValueHeads * 16 &&
                    curPageLen == 128 && rows > 0 && rows <= 32 &&
                    (queryOffsets != nullptr || rows == batch) &&
                    FastllmCudaRuntimeArch() == 120) {
                    const int gateOff = (numAttentionHeads + 2 * numKeyValueHeads) * headDim;
                    const int qDim = numAttentionHeads * headDim;
                    const float attnScale = 1.0f / sqrtf(float(headDim));
                    auto attend = [&](void *bf16, void *packed, float *scales) {
                        return FastllmCudaMusePagedAttentionGated(buffers.attentionScratch,
                            q->cudaData, seqlen, queryOffsets, batch,
                            qkv->cudaData, kCaches.pagedKVCacheData->cudaData, vCaches.pagedKVCacheData->cudaData,
                            (const int32_t *)pageSizes->cudaData, (const int32_t *)pageIndexs->cudaData,
                            (const int32_t *)lastPageLens->cudaData, bf16, packed, scales, rows,
                            numKeyValueHeads, qkv->dims.back(), gateOff, curPageLen, windowLeft,
                            attnScale, packed != nullptr);
                    };
                    void *packed = nullptr;
                    float *scales = nullptr;
                    if (rows >= 8 && oWeight && oWeight->dataType == FP8_E4M3 &&
                        hiddenStates->dataType == BFLOAT16 && hiddenStates->dims.back() == 6656 &&
                        FastllmCudaCutlassCanLinearFP8E4M3Block128(*oWeight, BFLOAT16, rows, qDim, oWeight->dims[0]) &&
                        FastllmCudaCutlassAcquireFp8InputScratch(rows, qDim, &packed, &scales) &&
                        attend(nullptr, packed, scales)) {
                        PrepareBf16Projection(*attenLastOutput, *hiddenStates, runner.DeviceId());
                        used = FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
                            packed, scales, *oWeight, *attenLastOutput, rows, qDim, oWeight->dims[0]);
                        if (used) buffers.attention = GatedProjectionBuffers::Projected;
                    }
                    if (!used) {
                        // The quantized path never writes the BF16 attention output.
                        attenOutput->dataType = BFLOAT16;
                        Qwen3CudaPrepareLocalOutput(*attenOutput, runner.DeviceId());
                        attenOutput->Resize({bsz, seqlen, qDim});
                        attenOutput->Allocate(false);
                        used = attend(attenOutput->cudaData, nullptr, nullptr);
                        if (used) buffers.attention = GatedProjectionBuffers::Gated;
                    }
                }
                return used;
            };
            if (isPrefill) {
                Data k, v;
                bool appended = false;

                int per = numKeyValueHeads * headDim;
                int qdim = numAttentionHeads * headDim;
                if (fusedMuseQkv) {
                    auto prepare = [&](Data &dst, int heads) {
                        Qwen3CudaPrepareLocalOutput(dst, runner.DeviceId());
                        dst.dataType = BFLOAT16;
                        dst.Resize({heads, seqlen, headDim});
                        dst.Allocate(false);
                    };
                    prepare(*q, numAttentionHeads);
                    FastllmMusePageMap pages{};
                    appended = externalDecodeMeta || (!kvCacheInCPU &&
                        ReserveMusePrefillPages(runner, pagedCacheLayerOffset + layerIdx, *batchPastKeys,
                            *batchPastValues, seqLens, batch, seqlen, numKeyValueHeads, pages, maxPages));
                    if (!appended) {
                        prepare(k, numKeyValueHeads);
                        prepare(v, numKeyValueHeads);
                    }
                    FastllmCudaMusePrefillQkv(qkv->cudaData, allPositionIds->cudaData,
                        qNormWeight->cudaData, kNormWeight->cudaData, q->cudaData,
                        appended ? (*batchPastKeys)[0]->pagedKVCacheData->cudaData : k.cudaData,
                        appended ? (*batchPastValues)[0]->pagedKVCacheData->cudaData : v.cudaData,
                        seqlen, numAttentionHeads, numKeyValueHeads, rotaryDim, rmsNormEps, curRopeTheta, ropeScale,
                        appended ? &pages : nullptr, qkv->dims.back(),
                        externalDecodeMeta ? static_cast<const int *>(insertIndexs->cudaData) : nullptr, fractionalKV);
                } else {
                    AssertInFastLLM(!externalDecodeMeta, "Missing fused QKV for packed verification.");
                    Qwen3CudaSplit(runner, *qkv, -1, 0, qdim, *q);
                    Qwen3CudaSplit(runner, *qkv, -1, qdim, qdim + per, k);
                    Qwen3CudaSplit(runner, *qkv, -1, qdim + per, qdim + per * 2, v);

                    std::vector<int> qkvSize = {bsz, seqlen, -1, headDim};
                    q->Reshape(qkvSize);
                    k.Reshape(qkvSize);
                    v.Reshape(qkvSize);

                    if (doQKNorm) {
                        Qwen3CudaRMSNorm(runner, *q, *qNormWeight, rmsNormEps, *q);
                        Qwen3CudaRMSNorm(runner, k, *kNormWeight, rmsNormEps, k);
                    }
                    if (fractionalKV)
                        FastllmCudaMuseFractionalKV(k.cudaData, v.cudaData, bsz * seqlen * numKeyValueHeads);
                    if (useKvMem) {
                        kvMemRawQ.CopyFrom(*q);
                        kvMemRawK.CopyFrom(k);
                    }
                    if (rotaryDim > 0) {
                        qwen3cuda::Qwen3CudaRopeEncoding(runner, *q, *allPositionIds, rotaryDim, curRopeTheta, ropeScale, ropeConfig);
                        qwen3cuda::Qwen3CudaRopeEncoding(runner, k, *allPositionIds, rotaryDim, curRopeTheta, ropeScale, ropeConfig);
                    }

                    Qwen3CudaPermuteSelf(runner, *q, {0, 2, 1, 3});
                    Qwen3CudaPermuteSelf(runner, k, {0, 2, 1, 3});
                    Qwen3CudaPermuteSelf(runner, v, {0, 2, 1, 3});
                }
                if (!appended) {
                    k.Reshape({-1, seqlen, headDim});
                    v.Reshape({-1, seqlen, headDim});
                }
                q->Reshape({-1, seqlen, headDim});

                auto makeCacheDesc = [](const Data &src, DataType targetType) {
                    Data desc(targetType);
                    desc.dims = src.dims;
                    desc.strides = src.strides;
                    desc.dataDevice = src.dataDevice;
                    desc.dataDeviceIds = src.dataDeviceIds;
                    desc.multiDeviceData = src.multiDeviceData;
                    desc.tpLayout = src.tpLayout;
                    desc.tpAxis = src.tpAxis;
                    desc.tpGlobalDims = src.tpGlobalDims;
                    desc.tpRanges = src.tpRanges;
                    desc.UpdateUnitSize();
                    return desc;
                };

                if (useKvMem) {
                    KvMemAppend(kvMemRawQ, kvMemRawK, k, v,
                                *(*batchPastKeys)[0], *(*batchPastValues)[0]);
                } else if (!appended && batch == 1) {
                    Data kCacheDesc = makeCacheDesc(k, (*batchPastKeys)[0]->dataType);
                    Data vCacheDesc = makeCacheDesc(v, (*batchPastValues)[0]->dataType);
                    int cacheLayerIdx = pagedCacheLayerOffset + layerIdx;
                    PagedCacheManager *pagedCacheKManager = AllocatePagedCacheManager(
                        cacheLayerIdx * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, kCacheDesc, -1, maxPages);
                    PagedCacheManager *pagedCacheVManager = AllocatePagedCacheManager(
                        cacheLayerIdx * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, vCacheDesc, -1, maxPages);
                    Qwen3CudaAppendPagedCache(runner, *pagedCacheKManager, *(*batchPastKeys)[0], k);
                    Qwen3CudaAppendPagedCache(runner, *pagedCacheVManager, *(*batchPastValues)[0], v);
                } else if (!appended) {
                    int total = 0;
                    Data curK, curV;

                    for (int b = 0; b < batch; b++) {
                        Data &pastKey = *(*batchPastKeys)[b];
                        Data &pastValue = *(*batchPastValues)[b];

                        Qwen3CudaSplit(runner, k, 1, total, total + seqLens[b], curK);
                        Qwen3CudaSplit(runner, v, 1, total, total + seqLens[b], curV);

                        Data kCacheDesc = makeCacheDesc(curK, pastKey.dataType);
                        Data vCacheDesc = makeCacheDesc(curV, pastValue.dataType);
                        int cacheLayerIdx = pagedCacheLayerOffset + layerIdx;
                        PagedCacheManager *pagedCacheKManager = AllocatePagedCacheManager(
                            cacheLayerIdx * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, kCacheDesc, -1, maxPages);
                        PagedCacheManager *pagedCacheVManager = AllocatePagedCacheManager(
                            cacheLayerIdx * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, vCacheDesc, -1, maxPages);
                        Qwen3CudaAppendPagedCache(runner, *pagedCacheKManager, pastKey, curK);
                        Qwen3CudaAppendPagedCache(runner, *pagedCacheVManager, pastValue, curV);

                        total += seqLens[b];
                    }
                }

                {
                    Data &kCaches = *(*batchPastKeys)[0];
                    Data &vCaches = *(*batchPastValues)[0];
                    Data qForAttentionHolder;
                    Data &qForAttention = preparePagedAttentionQ(*q, kCaches.dataType, qForAttentionHolder);
                    if (!externalDecodeMeta) {
                        Qwen3CudaGeneratePagedBatchParams(runner, qForAttention, *batchPastKeys, batch,
                            *qSizes, *pageSizes, *pageIndexs, *lastPageLens, seqLens);
                    }
                    // The short INT4 verifier uses the same BF16 reduction as
                    // decode. Keep the regular prefill plan for other formats.
                    if (fractional && appended && bsz == 1 && seqlen > 1 && qSizes->cudaData &&
                        gatedAttention(kCaches, vCaches, static_cast<const int32_t *>(qSizes->cudaData))) {
                        return;
                    }
                    Qwen3CudaAttentionPagedBatch(runner, qForAttention,
                        kCaches, vCaches,
                        *qSizes, *pageSizes, *pageIndexs, *lastPageLens,
                        *attenOutput, numAttentionHeads / numKeyValueHeads,
                        1.0f / sqrt(headDim), 1, layerIdx > 0,
                        enableCudaGraph, flashInferCudaGraph, windowLeft);
                }

                attenOutput->Reshape({1, seqlen, -1});
            } else {
                Data &kCaches = *(*batchPastKeys)[0];
                Data &vCaches = *(*batchPastValues)[0];
                PagedCacheManager *pagedCacheKManager = kCaches.pagedKVCacheData;
                PagedCacheManager *pagedCacheVManager = vCaches.pagedKVCacheData;

                if (!externalDecodeMeta && !(*generatedAppendParams)) {
                    Qwen3CudaGenerateAppendPagedCacheBatchParams(runner, *pagedCacheKManager,
                        *batchPastKeys, batch, *insertIndexs, *insertPositions);
                    *generatedAppendParams = true;
                }

                q->dataType = qkv->dataType;
                q->Resize({bsz * numAttentionHeads, seqlen, headDim});
                Qwen3CudaPrepareLocalOutput(*q, runner.DeviceId());
                int curPageLen = kCaches.pageLen;
                const bool directMuse = fractionalKV || (fusedMuseQkv && seqlen == batch &&
                    kCaches.dataType == BFLOAT16 && vCaches.dataType == BFLOAT16);
                // The Muse kernel only writes Q/K/V. The first layer per page
                // table includes lengths in the metadata upload.
                bool fillLastPageLensOnDevice = !directMuse && qkv->dataDevice == DataDevice::CUDA &&
                                                 !qkv->multiDeviceData &&
                                                 !externalDecodeMeta &&
                                                 !(*generatedDecodeParams);
                if (directMuse) {
                    q->Allocate(false);
                    FastllmCudaMusePrefillQkv(qkv->cudaData, allPositionIds->cudaData,
                        qNormWeight->cudaData, kNormWeight->cudaData, q->cudaData,
                        pagedCacheKManager->cudaData, pagedCacheVManager->cudaData,
                        seqlen, numAttentionHeads, numKeyValueHeads, rotaryDim, rmsNormEps, curRopeTheta,
                        ropeScale, nullptr, qkv->dims.back(), static_cast<const int *>(insertIndexs->cudaData),
                        fractionalKV, {static_cast<const int *>(insertPositions->cudaData), curPageLen,
                               pagedCacheKManager->dims[0]});
                } else {
                    Qwen3CudaQKVRMSNormRopeSplitAppendPagedCache(runner, *qkv,
                        *qNormWeight, *kNormWeight,
                        *allPositionIds,
                        *q,
                        *(Data*)pagedCacheKManager, *(Data*)pagedCacheVManager,
                        *insertIndexs, *insertPositions,
                        numAttentionHeads, numKeyValueHeads, headDim,
                        rotaryDim, rmsNormEps, curRopeTheta, ropeScale,
                        curPageLen, batch, doQKNorm,
                        fillLastPageLensOnDevice ? lastPageLens : nullptr, ropeConfig);
                }
                if (!externalDecodeMeta) {
                    for (int b = 0; b < batch; b++) {
                        auto updatePageMeta = [](Data *cache, PagedCacheManager *mgr) {
                            if (cache->pageIndex.empty() || cache->lastPageLen >= cache->pageLen) {
                                cache->pageIndex.push_back(mgr->GetUnusedPageIndex(true));
                                cache->lastPageLen = 1;
                            } else {
                                cache->lastPageLen++;
                            }
                        };
                        updatePageMeta((*batchPastKeys)[b], pagedCacheKManager);
                        updatePageMeta((*batchPastValues)[b], pagedCacheVManager);
                    }
                }

                if (!externalDecodeMeta && !(*generatedDecodeParams)) {
                    Data qForAttentionHolder;
                    Data &qForAttention = preparePagedAttentionQ(*q, kCaches.dataType, qForAttentionHolder);
                    Qwen3CudaGeneratePagedBatchParams(runner, qForAttention, *batchPastKeys, batch,
                        *qSizes, *pageSizes, *pageIndexs, *lastPageLens, std::vector<int>(),
                        fillLastPageLensOnDevice);
                    *generatedDecodeParams = true;
                }
                if (!gatedAttention(kCaches, vCaches, nullptr)) {
                    Data qForAttentionHolder;
                    Data &qForAttention = preparePagedAttentionQ(*q, kCaches.dataType, qForAttentionHolder);
                    Qwen3CudaAttentionPagedBatch(runner, qForAttention,
                        kCaches, vCaches,
                        *qSizes, *pageSizes, *pageIndexs, *lastPageLens,
                        *attenOutput, numAttentionHeads / numKeyValueHeads,
                        1.0f / sqrt(headDim), 1, layerIdx > 0,
                        enableCudaGraph, flashInferCudaGraph, windowLeft);

                    attenOutput->Reshape({seqlen, bsz, -1});
                    Qwen3CudaPermuteSelf(runner, *attenOutput, {1, 0, 2});

                }
                }
            }
        }

        static bool Qwen3CanUseCudaFullLogitsSampling(
                const std::vector<GenerationConfig> &generationConfigs,
                std::vector<std::vector<float>*> *retLogits,
                int batch,
                bool topKFirst,
                bool &allSimple) {
            allSimple = true;
            for (int b = 0; b < batch; b++) {
                const GenerationConfig &config = generationConfigs[b];
                allSimple &= config.IsSimpleGreedy();
                if (config.output_logits && retLogits != nullptr &&
                    b < (int)retLogits->size() && (*retLogits)[b] != nullptr) {
                    return false;
                }
                if (Qwen3NeedRepeatPenalty(config) || config.tool_call_token_mask ||
                    !config.tool_call_allowed_token_ids.empty()) {
                    return false;
                }
                int curTopK = config.IsSimpleGreedy() ? 1 : config.top_k;
                if (curTopK <= 0 || (!topKFirst && curTopK > 50)) {
                    return false;
                }
            }
            return true;
        }

        static Data &Qwen3ThreadLocalCudaSamplingFullLogits() {
            static thread_local Data fullLogits(DataType::FLOAT32);
            return fullLogits;
        }

        static Data &Qwen3ThreadLocalCudaSamplingOutput() {
            static thread_local Data data(DataType::INT32);
            return data;
        }

        static void Qwen3ReleaseThreadLocalCudaSamplingBuffers() {
            Qwen3ThreadLocalCudaSamplingFullLogits().FreeSpace();
            Qwen3ThreadLocalCudaSamplingOutput().FreeSpace();
        }

        static void Qwen3GatherShardLogitsToRootCuda(
                int rootDevice,
                const std::vector<int> &devices,
                const DivisionScheme &lmHeadScheme,
                std::vector<Data> &localLogits,
                int batch,
                int vocabSize,
                Data &fullLogits) {
            FastllmCudaSetDevice(rootDevice);
            Qwen3CudaPrepareLocalOutput(fullLogits, rootDevice);
            fullLogits.dataType = DataType::FLOAT32;
            fullLogits.UpdateUnitSize();
            fullLogits.Resize({batch, vocabSize});
            fullLogits.Allocate();

            for (int r = 0; r < (int)devices.size(); r++) {
                int device = devices[r];
                auto schemeIt = lmHeadScheme.find(device);
                AssertInFastLLM(schemeIt != lmHeadScheme.end(),
                                "Qwen3 CUDA sampling: missing lm_head split range.\n");
                AssertInFastLLM(localLogits[r].dataDevice == DataDevice::CUDA &&
                                localLogits[r].cudaData != nullptr,
                                "Qwen3 CUDA sampling: local logits must stay on CUDA.\n");
                int localVocab = localLogits[r].dims.back();
                int rows = localLogits[r].Count(0) / localVocab;
                AssertInFastLLM(rows == batch,
                                "Qwen3 CUDA sampling: local logits batch mismatch.\n");

                uint8_t *dstBase = (uint8_t*)fullLogits.cudaData;
                uint8_t *srcBase = (uint8_t*)localLogits[r].cudaData;
                int localOffset = 0;
                for (auto &range : schemeIt->second) {
                    int len = range.second - range.first;
                    AssertInFastLLM(range.first >= 0 && range.second <= vocabSize &&
                                    localOffset + len <= localVocab,
                                    "Qwen3 CUDA sampling: invalid lm_head split range.\n");
                    FastllmCudaMemcpy2DDeviceToDeviceAuto(
                        dstBase + (size_t)range.first * sizeof(float),
                        (size_t)vocabSize * sizeof(float),
                        srcBase + (size_t)localOffset * sizeof(float),
                        (size_t)localVocab * sizeof(float),
                        (size_t)len * sizeof(float),
                        (size_t)batch,
                        rootDevice,
                        device);
                    localOffset += len;
                }
            }
        }

        static std::vector<int> Qwen3SampleFromRootCudaLogits(
                int rootDevice,
                Data &fullLogits,
                int batch,
                bool topKFirst,
                bool allSimple,
                const std::vector<GenerationConfig> &generationConfigs) {
            FastllmCudaSetDevice(rootDevice);
            std::vector<int> lastRet;
            lastRet.reserve(batch);
            if (!allSimple) {
                static thread_local std::vector<float> temperatures;
                static thread_local std::vector<int> topKs;
                static thread_local std::vector<float> topPs;
                temperatures.resize(batch);
                topKs.resize(batch);
                topPs.resize(batch);
                for (int b = 0; b < batch; b++) {
                    temperatures[b] = std::max(generationConfigs[b].temperature, 1.0e-6f);
                    topKs[b] = generationConfigs[b].IsSimpleGreedy() ? 1 :
                        std::min(generationConfigs[b].top_k, fullLogits.dims.back());
                    topPs[b] = generationConfigs[b].top_p;
                }
                lastRet.resize(batch);
                int vocabSize = fullLogits.dims.back();
                auto sample = topKFirst ? FastllmCudaTopKFirstSampling : FastllmCudaTopKTopPSampling;
                AssertInFastLLM(sample((float*)fullLogits.cudaData, temperatures.data(), topKs.data(),
                                       topPs.data(), lastRet.data(), batch, vocabSize),
                                "Qwen3 CUDA sampling failed.");
                return lastRet;
            }

            Data &cudaOutput = Qwen3ThreadLocalCudaSamplingOutput();
            Qwen3CudaPrepareLocalOutput(cudaOutput, rootDevice);
            cudaOutput.dataType = DataType::INT32;
            cudaOutput.UpdateUnitSize();
            cudaOutput.Resize({batch});
            cudaOutput.Allocate();

            int vocabSize = fullLogits.dims.back();
            FastllmCudaGreedySampling((float*)fullLogits.cudaData,
                                      (int*)cudaOutput.cudaData,
                                      batch, vocabSize);
            lastRet.resize(batch);
            FastllmCudaCopyFromDeviceToHost(lastRet.data(), cudaOutput.cudaData,
                                            (size_t)batch * sizeof(int));
            return lastRet;
        }
#endif

    Qwen3Model::Qwen3Model() {
        this->model_struct = "llama";
        this->model_type = "qwen3";
        this->use_new_engine = true;

        // 默认使用 llama3 的提示词和instruction
        this->pre_prompt="<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are a helpful assistant.<|eot_id|>";
        this->user_role="<|start_header_id|>user<|end_header_id|>\n";
        this->bot_role="<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n";
        this->history_sep="<|eot_id|>\n";

        block_cnt = 32;
        rotary_dim = 128;

        weight.embeddingNames.insert("model.embed_tokens.weight");
        weight.linearNames = {
            "lm_head.weight", "model.layers.*.mlp.down_proj.weight", "model.layers.*.mlp.up_proj.weight",
            "model.layers.*.mlp.gate_proj.weight",  "model.layers.*.mlp.gate_proj.weight", "model.layers.*.mlp.gateup_proj.weight",
            "model.layers.*.self_attn.o_proj.weight", "model.layers.*.self_attn.q_proj.weight", "model.layers.*.self_attn.k_proj.weight",
            "model.layers.*.self_attn.v_proj.weight", "model.layers.*.self_attn.mergeqkv.weight", "model.layers.*.self_attn.W_pack.weight"
        };
    }

    Qwen3Model::~Qwen3Model() {
#ifdef USE_CUDA
        Qwen3EraseCudaGraphDecodeStates(this);
#endif
    }

    bool Qwen3Model::IsThreadTensorParallelEnabled() const {
#ifdef USE_CUDA
        std::vector<int> devices;
        std::map<int, int> ratios;
        return CanUseGPUForward() && GetQwen3ThreadTpDevices(devices, ratios);
#else
        return false;
#endif
    }

    bool Qwen3Model::CanUseGPUForward() const {
#ifdef USE_CUDA
        if (GetKVCacheInCPU()) {
            return false;
        }
        std::vector<int> devices;
        std::map<int, int> ratios;
        return GetQwen3GPUForwardDevices(this->deviceMap, devices, ratios);
#else
        return false;
#endif
    }

    long long Qwen3Model::GetAutoWarmupCudaRuntimeReserveBytes(int deviceId, int batch) const {
#ifdef USE_CUDA
        if (batch <= 0) {
            return 0;
        }
        std::vector<int> devices;
        std::map<int, int> ratios;
        if (!GetQwen3GPUForwardDevices(this->deviceMap, devices, ratios) ||
            devices.empty() || devices[0] != deviceId) {
            return 0;
        }

        auto it = this->weight.weight.find("lm_head.weight");
        if (it == this->weight.weight.end()) {
            it = this->weight.weight.find("model.embed_tokens.weight");
        }
        if (it == this->weight.weight.end() || it->second.dims.empty() || it->second.dims[0] <= 0) {
            return 0;
        }

        long long vocabSize = it->second.dims[0];
        DataType computeType = ResolveQwen3ThreadTpComputeType(this->dataType);
        long long localLogitsBytes = computeType == DataType::FLOAT32 ? 0 :
            (long long)GetDataBytes(computeType, (size_t)batch, (size_t)vocabSize);
        return (long long)batch * vocabSize * (long long)sizeof(float) +
               localLogitsBytes +
               (long long)batch * (long long)sizeof(int);
#else
        return 0;
#endif
    }

    void Qwen3Model::WarmupCudaRuntimeBuffers(int batch) {
#ifdef USE_CUDA
        if (batch <= 0) {
            return;
        }
        std::vector<int> devices;
        std::map<int, int> ratios;
        if (!GetQwen3GPUForwardDevices(this->deviceMap, devices, ratios) || devices.empty()) {
            return;
        }

        auto it = this->weight.weight.find("lm_head.weight");
        if (it == this->weight.weight.end()) {
            it = this->weight.weight.find("model.embed_tokens.weight");
        }
        if (it == this->weight.weight.end() || it->second.dims.empty() || it->second.dims[0] <= 0) {
            return;
        }

        int rootDevice = devices[0];
        int vocabSize = it->second.dims[0];
        FastllmCudaSetDevice(rootDevice);

        size_t logitsBytes = (size_t)batch * (size_t)vocabSize * sizeof(float);
        FastllmCudaMallocBigBuffer(logitsBytes);
        DataType computeType = ResolveQwen3ThreadTpComputeType(this->dataType);
        if (computeType != DataType::FLOAT32) {
            size_t localLogitsBytes = GetDataBytes(computeType, (size_t)batch, (size_t)vocabSize);
            FastllmCudaMallocBigBuffer(localLogitsBytes);
        }

        Data cudaOutput(DataType::INT32);
        Qwen3CudaPrepareLocalOutput(cudaOutput, rootDevice);
        cudaOutput.Resize({batch});
        cudaOutput.Allocate();
        cudaOutput.FreeSpace();

        long long reserveBytes = GetAutoWarmupCudaRuntimeReserveBytes(rootDevice, batch);
        printf("[Fastllm] AutoWarmup Qwen3 CUDA sampling buffers: batch %d, vocab %d, reserve %.2f MB on GPU %d.\n",
               batch, vocabSize, reserveBytes / 1e6, rootDevice);
#endif
    }

    void Qwen3Model::OnAutoWarmupFinished() {
        if (kvMemConfig.UsesPrivateStorage()) return;
#ifdef USE_CUDA
        if (GetFastllmEnv().cudaGraph) {
            if (threadTpWorkerGroup.HasWorkers()) {
                threadTpWorkerGroup.Stop();
            }
            PreCaptureCudaGraphAfterWarmup();
        }
        Qwen3ReleaseThreadLocalCudaSamplingBuffers();
#endif
    }

    PagedCacheManager* Qwen3Model::GetPagedKVCacheManager(int layerIndex, bool isKey) const {
        if (layerIndex >= 0 && this->threadTpPagedCacheBase >= 0) {
            PagedCacheManager *manager = GetPagedCacheManager(
                (this->threadTpPagedCacheBase + layerIndex) * 2 + (isKey ? 0 : 1));
            if (manager != nullptr) {
                return manager;
            }
        }
        return basellm::GetPagedKVCacheManager(layerIndex, isKey);
    }

    std::vector<std::pair<int, PagedCacheManager*> > Qwen3Model::GetPagedKVCacheManagers(int layerIndex, bool isKey) const {
        if (layerIndex >= 0 && this->threadTpPagedCacheBase >= 0) {
            std::vector<std::pair<int, PagedCacheManager*> > ret;
            int ranks = this->threadTpPreparedDevices.empty() ? 1 : (int)this->threadTpPreparedDevices.size();
            for (int r = 0; r < ranks; r++) {
                PagedCacheManager *manager = GetPagedCacheManager(
                    (this->threadTpPagedCacheBase + r * this->block_cnt + layerIndex) * 2 + (isKey ? 0 : 1));
                if (manager == nullptr) {
                    ret.clear();
                    break;
                }
                int device = r < (int)this->threadTpPreparedDevices.size() ? this->threadTpPreparedDevices[r] : -1;
                if (device < 0) {
                    Data *managerData = (Data*)manager;
                    if (!managerData->dataDeviceIds.empty()) {
                        device = managerData->dataDeviceIds[0];
                    }
                }
                ret.push_back(std::make_pair(device, manager));
            }
            if (!ret.empty()) {
                return ret;
            }
            if (!this->threadTpPreparedDevices.empty()) {
                return ret;
            }
        }
        return basellm::GetPagedKVCacheManagers(layerIndex, isKey);
    }

    void Qwen3Model::PreCaptureCudaGraphAfterWarmup() {
#ifdef USE_CUDA
        if (!GetFastllmEnv().cudaGraph || autoWarmupRunning.load() || GetKVCacheInCPU()) {
            return;
        }
        std::vector<int> devices;
        std::map<int, int> ratios;
        if (!GetQwen3GPUForwardDevices(this->deviceMap, devices, ratios) || devices.empty()) {
            return;
        }

        const int maxCudaGraphDecodeBatch = 32;
        int maxWarmupBatch = maxCudaGraphDecodeBatch;
        if (this->maxBatch > 0) {
            maxWarmupBatch = std::min(maxWarmupBatch, this->maxBatch);
        }

        struct CudaGraphPreCaptureScope {
            std::atomic<bool> &flag;
            explicit CudaGraphPreCaptureScope(std::atomic<bool> &flag) : flag(flag) {
                flag.store(true, std::memory_order_release);
            }
            ~CudaGraphPreCaptureScope() {
                flag.store(false, std::memory_order_release);
            }
        } preCaptureScope(cudaGraphPreCaptureRunning);

        auto printProgress = [name = gated.enabled() ? "Muse Glimmer" : "Qwen3"](int done, int total, int batch) {
            const int barWidth = 32;
            int filled = total > 0 ? done * barWidth / total : barWidth;
            printf("\r[Fastllm] %s CUDA graph warmup capture [", name);
            for (int i = 0; i < barWidth; i++) {
                putchar(i < filled ? '#' : '-');
            }
            printf("] %d/%d batch=%d%s", done, total, batch,
                   done >= total ? " done" : "     ");
            if (done >= total) {
                printf("\n");
            }
            fflush(stdout);
        };
        printProgress(0, maxWarmupBatch, 0);

        for (int batch = 1; batch <= maxWarmupBatch; batch++) {
            std::vector<float> inputIdsHost(batch, 1.0f);
            Data inputIds(DataType::FLOAT32, {1, batch}, inputIdsHost);
            std::vector<Data*> attentionMasks(batch, nullptr);
            std::vector<int> seqLens(batch, 1);
            std::vector<GenerationConfig> generationConfigs(batch);
            LastTokensManager lastTokens;

            std::vector<std::pair<Data, Data> > pastKeyValuesStorage;
            std::vector<std::pair<Data*, Data*> > pastKeyValues;
            pastKeyValuesStorage.reserve(batch * block_cnt);
            pastKeyValues.reserve(batch * block_cnt);
            for (int b = 0; b < batch; b++) {
                for (int i = 0; i < block_cnt; i++) {
                    pastKeyValuesStorage.push_back(std::make_pair(Data(this->kvCacheDataType),
                                                                  Data(this->kvCacheDataType)));
                    pastKeyValuesStorage.back().first.SetKVCache();
                    pastKeyValuesStorage.back().second.SetKVCache();
                    pastKeyValues.push_back(std::make_pair(&pastKeyValuesStorage.back().first,
                                                           &pastKeyValuesStorage.back().second));
                }
            }

            for (int step = 0; step < 3; step++) {
                std::vector<Data> positionIdsStorage;
                std::vector<Data*> positionIds;
                positionIdsStorage.reserve(batch);
                positionIds.reserve(batch);
                for (int b = 0; b < batch; b++) {
                    positionIdsStorage.push_back(Data(DataType::FLOAT32, {1, 1}, {(float)step}));
                    positionIds.push_back(&positionIdsStorage.back());
                }
                // Step 0 creates KV pages and step 1 warms the decoder. The
                // graph pool is process-wide, so TP ranks share one capture.
                const bool shared = gated.enabled() && devices.size() > 1 && step == 2;
                if (shared && !FastllmCudaGraphMemoryPoolBegin()) break;
                try {
                    ForwardGPU(batch, inputIds, attentionMasks, positionIds, seqLens,
                               pastKeyValues, generationConfigs, lastTokens, nullptr);
                } catch (...) {
                    if (shared) FastllmCudaGraphMemoryPoolAbort();
                    throw;
                }
                if (shared) {
                    auto &owner = GetQwen3CudaGraphDecodeState(this, devices.front(), batch);
                    std::vector<void *> pinned;
                    if (!FastllmCudaGraphMemoryPoolEnd(pinned)) {
                        FastllmCudaGraphMemoryPoolRelease(pinned);
                        for (int id : devices) Qwen3DestroyCudaGraph(GetQwen3CudaGraphDecodeState(this, id, batch));
                        break;
                    }
                    owner.scratch.insert(owner.scratch.end(), pinned.begin(), pinned.end());
                }
            }
            printProgress(batch, maxWarmupBatch, batch);
        }
#endif
    }

    Data &Qwen3Model::GetThreadTensorParallelBias(const std::string &name) {
        auto it = this->weight.weight.find(name);
        if (it != this->weight.weight.end()) {
            return it->second;
        }
        return this->threadTpEmptyBiases[name];
    }

    bool Qwen3Model::ForwardSingleGPUDecodeGraph(
            int gpuId,
            std::map <int, int> ratios,
            int batch,
            const Data &inputIds,
            const Data &positionIds,
            const std::vector <int> &seqLens,
            std::vector <std::pair <Data*, Data*> > &pastKeyValues,
            bool all1,
            bool isPrefill,
            bool tensorParallel,
            bool firstTensorParallelRank,
            int pagedCacheLayerOffset,
            Data &logits) {
#ifndef USE_CUDA
        return false;
#else
        const bool verify = gatedCapture && gatedCapture->verify;
        const int width = verify ? gatedCapture->blockSize : 1;
        if (gated.enabled() && tensorParallel && autoWarmupRunning.load()) return false;
        if (kvMemConfig.UsesPrivateStorage() || !Qwen3CudaGraphEnabled() || batch <= 0 || batch > 32 ||
            (!verify && (!all1 || isPrefill)) || int(seqLens.size()) < batch ||
            int(pastKeyValues.size()) < batch * block_cnt) return false;
        if (verify && (tensorParallel || !gated.enabled() || GetKVCacheInCPU() ||
            width < 2 || inputIds.dims.size() != 2 || inputIds.dims[0] != 1 ||
            dataType != BFLOAT16 || head_dim != 128 || !GraphCaptureScope::Allowed() ||
            !GatedCapture::CacheBatch(batch, maxBatch))) return false;
        for (int b = 0; b < batch; ++b) if (seqLens[b] != width) return false;
        const uint64_t rows = uint64_t(batch) * width;
        if (inputIds.Count(0) != rows || positionIds.Count(0) != rows) return false;

        auto requireLocal = [&](Data &data, const std::string &name) -> Data* {
            if (!tensorParallel) {
                if (!data.dims.empty() &&
                    (data.dataDevice != DataDevice::CUDA || data.cudaData == nullptr ||
                     data.dataDeviceIds.empty() || data.dataDeviceIds[0] != gpuId)) {
                    data.ToDevice(DataDevice::CUDA, {gpuId}, true);
                }
                return &data;
            }
            auto it = data.multiDeviceDatas.find(gpuId);
            AssertInFastLLM(it != data.multiDeviceDatas.end() && it->second != nullptr,
                            "Qwen3 ForwardSingleGPU graph missing local tensor: " + name + ".\n");
            return it->second;
        };

        Data *localInputIds = requireLocal((Data&)inputIds, "inputIds");
        Data *localPositionIds = requireLocal((Data&)positionIds, "positionIds");
        if (localInputIds->dims.size() != 2 || localInputIds->Count(0) != rows ||
            localPositionIds->dims.empty() || localPositionIds->Count(0) != rows) {
            return false;
        }

        int currentTokens = 0;
        for (int i = 0; i < block_cnt; i++) {
            Data *firstBatchKey = pastKeyValues[i].first;
            Data *firstBatchValue = pastKeyValues[i].second;
            if (firstBatchKey == nullptr || firstBatchValue == nullptr ||
                firstBatchKey->pagedKVCacheData == nullptr ||
                firstBatchValue->pagedKVCacheData == nullptr) {
                return false;
            }
            for (int b = 0; b < batch; b++) {
                Data *pastKey = pastKeyValues[b * block_cnt + i].first;
                Data *pastValue = pastKeyValues[b * block_cnt + i].second;
                if (pastKey == nullptr || pastValue == nullptr ||
                    pastKey->pagedKVCacheData == nullptr || pastValue->pagedKVCacheData == nullptr ||
                    pastKey->pagedKVCacheData != firstBatchKey->pagedKVCacheData ||
                    pastValue->pagedKVCacheData != firstBatchValue->pagedKVCacheData ||
                    pastKey->pageIndex.empty() || pastValue->pageIndex.empty() ||
                    pastKey->dataDevice != DataDevice::CUDA || pastValue->dataDevice != DataDevice::CUDA ||
                    pastKey->dataType == DataType::FP8_E4M3 || pastValue->dataType == DataType::FP8_E4M3 ||
                    pastKey->pageLen <= 0 || pastKey->pageLen != pastValue->pageLen ||
                    pastKey->pageIndex.size() != pastValue->pageIndex.size() ||
                    pastKey->lastPageLen != pastValue->lastPageLen) {
                    return false;
                }
                int layerTokens = ((int)pastKey->pageIndex.size() - 1) * pastKey->pageLen + pastKey->lastPageLen;
                currentTokens = std::max(currentTokens, layerTokens);
            }
        }
        if (rope_type == RoPEType::DYMAMIC_NTK && currentTokens + width >= max_positions) {
            return false;
        }
        // Keep verification graphs independent of ordinary single-token decode.
        Qwen3CudaGraphDecodeState &state = GetQwen3CudaGraphDecodeState(this, gpuId, batch, width);
        std::unique_lock<std::mutex> graphLock(state.mutex);
        if (state.disabled) {
            return false;
        }
        bool allowCapture = verify || autoWarmupRunning.load(std::memory_order_acquire) ||
                            cudaGraphPreCaptureRunning.load(std::memory_order_acquire);
        if (!state.captured && !allowCapture) {
            return false;
        }

        FastllmCudaSetDevice(gpuId);
        Qwen3PrepareGraphCudaTensor(state.inputIds, *localInputIds, gpuId);
        Qwen3PrepareGraphCudaTensor(state.positionIds, *localPositionIds, gpuId);

        PagedCacheManager *graphPagedManager = pastKeyValues[0].first->pagedKVCacheData;
        int graphMaxPagesPerRequest = graphPagedManager != nullptr ? graphPagedManager->maxPages : 0;
        if (graphMaxPagesPerRequest <= 0 && graphPagedManager != nullptr && !graphPagedManager->dims.empty()) {
            graphMaxPagesPerRequest = graphPagedManager->dims[0];
        }
        if (graphMaxPagesPerRequest <= 0) {
            return false;
        }

        std::vector<int> insertIndexHost(rows, -1);
        const int globalLayer = gated.fullLayer;
        const bool splitTables = globalLayer >= 0;
        const int globalCapacity = splitTables ?
            pastKeyValues[globalLayer].first->pagedKVCacheData->maxPages : 0;
        std::vector<int> globalInsert(splitTables ? rows : 0, -1);
        std::vector<int> globalSizes(splitTables ? batch + 1 : 0, 0), globalIndices;
        std::vector<int> insertPositionHost(batch, 0);
        std::vector<int> lastPageLensHost(batch, 0);
        std::vector<int> qSizesHost(batch + 1, 0);
        std::vector<int> pageSizesHost(batch + 1, 0);
        std::vector<int> graphPlanPageSizesHost(batch + 1, 0);
        std::vector<int> pageIndexHost;
        std::vector<const Data*> currentPastKeyHosts(batch, nullptr);
        bool anyNewPage = false;
        for (int b = 0; b < batch; ++b) {
            auto *first = pastKeyValues[b * block_cnt].first;
            currentPastKeyHosts[b] = first;
            const int start = first->lastPageLen;
            const int page = first->pageLen;
            const int append = (start + width - 1) / page;
            insertPositionHost[b] = start % page;
            anyNewPage |= start + width > page;
            // Reserve the tentative block once per layer. A single physical
            // slot array per attention group is sufficient for K and V.
            for (int i = 0; i < block_cnt; ++i) {
                auto &slots = gated.fullTable(i) ? globalInsert : insertIndexHost;
                auto *key = pastKeyValues[b * block_cnt + i].first;
                auto *value = pastKeyValues[b * block_cnt + i].second;
                AssertInFastLLM(key->pageLen == page && key->lastPageLen == start &&
                                value->lastPageLen == start, "Unaligned graph KV positions.");
                const int last = int(key->pageIndex.size()) - 1;
                for (int p = 0; p < append; ++p) {
                    key->pageIndex.push_back(key->pagedKVCacheData->GetUnusedPageIndex(true));
                    value->pageIndex.push_back(value->pagedKVCacheData->GetUnusedPageIndex(true));
                }
                if (slots[b * width] < 0) {
                    for (int j = 0; j < width; ++j) {
                        const int loc = start + j;
                        const int physical = key->pageIndex[last + loc / page];
                        slots[b * width + j] = verify ? physical * page + loc % page : physical;
                    }
                }
                key->lastPageLen = value->lastPageLen = start + width - append * page;
            }
        }

        pageIndexHost.reserve(batch);
        for (int b = 0; b < batch; b++) {
            qSizesHost[b + 1] = qSizesHost[b] + width;
            Data *firstKey = pastKeyValues[b * block_cnt].first;
            Data *firstValue = pastKeyValues[b * block_cnt].second;
            lastPageLensHost[b] = firstKey->lastPageLen;
            int requestPages = (int)firstKey->pageIndex.size();
            AssertInFastLLM(requestPages <= graphMaxPagesPerRequest,
                            "Qwen3 CUDA graph page metadata exceeds captured capacity.\n");
            pageSizesHost[b + 1] = pageSizesHost[b] + requestPages;
            pageIndexHost.insert(pageIndexHost.end(),
                                 firstKey->pageIndex.begin(), firstKey->pageIndex.end());
            Data *globalKey = splitTables ? pastKeyValues[b * block_cnt + globalLayer].first : nullptr;
            if (globalKey) {
                AssertInFastLLM(int(globalKey->pageIndex.size()) <= globalCapacity,
                                "Global page metadata exceeds CUDA Graph capacity.");
                globalSizes[b + 1] = globalSizes[b] + int(globalKey->pageIndex.size());
                globalIndices.insert(globalIndices.end(), globalKey->pageIndex.begin(), globalKey->pageIndex.end());
            }
            AssertInFastLLM(firstKey->pageIndex == firstValue->pageIndex &&
                            firstKey->lastPageLen == firstValue->lastPageLen,
                            "Qwen3 CUDA graph requires aligned K/V page metadata.\n");
            for (int i = 1; i < block_cnt; i++) {
                Data *pastKey = pastKeyValues[b * block_cnt + i].first;
                Data *pastValue = pastKeyValues[b * block_cnt + i].second;
                const Data *groupKey = gated.fullTable(i) ? globalKey : firstKey;
                AssertInFastLLM(pastKey->pageIndex == groupKey->pageIndex &&
                                pastValue->pageIndex == groupKey->pageIndex &&
                                pastKey->lastPageLen == firstKey->lastPageLen &&
                                pastValue->lastPageLen == firstKey->lastPageLen,
                                "Qwen3 CUDA graph requires aligned paged cache pages across layers.\n");
            }
        }
        // Capture once with the largest KV page plan so decode page growth only
        // updates metadata buffers and does not force a new CUDA graph.
        int graphPlanPagesPerRequest = graphMaxPagesPerRequest;
        for (int b = 0; b < batch; b++) {
            graphPlanPageSizesHost[b + 1] =
                graphPlanPageSizesHost[b] + graphPlanPagesPerRequest;
        }
        int pageIndexCapacity = batch * graphPlanPagesPerRequest;

        std::ostringstream signature;
        signature << "gpu=" << gpuId
                  << ";tp=" << (tensorParallel ? 1 : 0)
                  << ";tpRank0=" << (firstTensorParallelRank ? 1 : 0)
                  << ";batch=" << batch
                  << ";inputDims=";
        for (int dim : state.inputIds.dims) {
            signature << dim << ",";
        }
        signature << ";posDims=";
        for (int dim : state.positionIds.dims) {
            signature << dim << ",";
        }
        signature << ";pageSizes=";
        for (int pageSize : graphPlanPageSizesHost) {
            signature << pageSize << ",";
        }
        signature << ";pages=" << pageIndexCapacity
                  << ";inputType=" << (int)state.inputIds.dataType
                  << ";posType=" << (int)state.positionIds.dataType
                  << ";kCache=" << pastKeyValues[0].first->pagedKVCacheData->cudaData
                  << ";vCache=" << pastKeyValues[0].second->pagedKVCacheData->cudaData
                  << ";lmLocal=" << requireLocal(weight["lm_head.weight"], "lm_head.weight")->dims[0];
        if (splitTables) {
            signature << ";global=" << globalCapacity
                      << ";gk=" << pastKeyValues[globalLayer].first->pagedKVCacheData->cudaData
                      << ";gv=" << pastKeyValues[globalLayer].second->pagedKVCacheData->cudaData;
        }
        std::string newSignature = signature.str();
        bool signatureChanged = state.signature != newSignature;
        if (signatureChanged) {
            Qwen3DestroyCudaGraph(state);
            state.signature = newSignature;
        }

        bool graphMetaMissing =
            state.buffers.insertIndexs.cudaData == nullptr ||
            state.buffers.insertPositions.cudaData == nullptr ||
            state.buffers.qSizes.cudaData == nullptr ||
            state.buffers.pageSizes.cudaData == nullptr ||
            state.buffers.pageIndexs.cudaData == nullptr ||
            state.buffers.lastPageLens.cudaData == nullptr;
        bool metadataChanged =
            state.lastInsertIndexHost != insertIndexHost ||
            state.lastPageSizesHost != pageSizesHost ||
            state.lastPageIndexHost != pageIndexHost ||
            state.lastDecodePageLensHost != insertPositionHost ||
            state.lastPastKeyHosts != currentPastKeyHosts;
        bool needFullMetaCopy = verify || graphMetaMissing || signatureChanged || anyNewPage || metadataChanged;
        if (needFullMetaCopy) {
            AssertInFastLLM((int)pageIndexHost.size() <= pageIndexCapacity,
                            "Qwen3 CUDA graph page metadata exceeds fixed graph capacity.\n");
            std::vector<int> paddedPageIndexHost = pageIndexHost;
            paddedPageIndexHost.resize(pageIndexCapacity,
                                       paddedPageIndexHost.empty() ? 0 : paddedPageIndexHost.back());

            Qwen3PrepareGraphIntTensor(state.buffers.insertIndexs, gpuId, insertIndexHost);
            Qwen3PrepareGraphIntTensor(state.buffers.insertPositions, gpuId, insertPositionHost);
            Qwen3PrepareGraphIntTensor(state.buffers.qSizes, gpuId, qSizesHost);
            Qwen3PrepareGraphIntTensor(state.buffers.pageSizes, gpuId, pageSizesHost);
            // FlashInfer graph planning uses the CPU indptr; kernels still read the real CUDA indptr.
            state.buffers.pageSizes.cpuIntDatas = graphPlanPageSizesHost;
            Qwen3PrepareGraphIntTensor(state.buffers.pageIndexs, gpuId, paddedPageIndexHost);
            Qwen3PrepareGraphIntTensor(state.buffers.lastPageLens, gpuId, lastPageLensHost);
            if (splitTables) {
                auto &global = state.buffers.global;
                globalIndices.resize(size_t(batch) * globalCapacity, globalIndices.back());
                Qwen3PrepareGraphIntTensor(global.insertIndexs, gpuId, globalInsert);
                Qwen3PrepareGraphIntTensor(global.pageSizes, gpuId, globalSizes);
                for (int b = 0; b <= batch; ++b) global.pageSizes.cpuIntDatas[b] = b * globalCapacity;
                Qwen3PrepareGraphIntTensor(global.pageIndexs, gpuId, globalIndices);
            }
            state.lastInsertIndexHost = insertIndexHost;
            state.lastPageSizesHost = pageSizesHost;
            state.lastPageIndexHost = pageIndexHost;
            state.lastDecodePageLensHost = lastPageLensHost;
            state.lastPastKeyHosts = currentPastKeyHosts;
        } else {
            FastllmCudaSetDevice(gpuId);
            if (!FastllmCudaAdvanceDecodeMeta(
                    (int32_t*)state.buffers.insertPositions.cudaData,
                    (int32_t*)state.buffers.lastPageLens.cudaData,
                    batch)) {
                return false;
            }
            state.buffers.insertPositions.cpuIntDatas = insertPositionHost;
            state.buffers.lastPageLens.cpuIntDatas = lastPageLensHost;
            state.lastDecodePageLensHost = lastPageLensHost;
            state.lastPastKeyHosts = currentPastKeyHosts;
        }

        auto runGraphBody = [&]() {
            Qwen3CudaDirectRunner cudaRunner(gpuId);
            Qwen3ForwardSingleBuffers &buf = state.buffers;
            if ((int)buf.batchPastKeys.size() != batch) {
                buf.batchPastKeys.resize(batch);
                buf.batchPastValues.resize(batch);
            }

            Data *embedWeight = requireLocal(weight["model.embed_tokens.weight"], "model.embed_tokens.weight");
            const DataType computeType = ResolveQwen3ThreadTpComputeType(this->dataType);
            if (embedWeight->dataType == computeType ||
                    ((embedWeight->dataType == FRACTIONAL_Q4 || embedWeight->dataType == NVFP4_BLOCK_16_E4M3_PACKED) &&
                     computeType == BFLOAT16)) {
                Qwen3CudaEmbeddingDirect(cudaRunner, state.inputIds, *embedWeight, buf.hiddenStates);
            } else {
                Qwen3CudaEmbeddingDirect(cudaRunner, state.inputIds, *embedWeight, buf.embedOutput);
                Qwen3CudaConvertToDataType(cudaRunner, buf.embedOutput, buf.hiddenStates, computeType);
            }

            if (gated.enabled()) {
                Qwen3CudaRMSNorm(cudaRunner, buf.hiddenStates,
                                 *requireLocal(weight["model.embed_norm.weight"], "model.embed_norm.weight"),
                                 rms_norm_eps, buf.hiddenStates);
            }
            bool generatedAppendParams = false;
            bool generatedDecodeParams = false;
            if (verify) buf.features.resize(block_cnt);
            for (int i = 0; i < block_cnt; i++) {
                if (verify && gatedCapture->inputs[i]) {
                    auto &dst = buf.features[i];
                    Qwen3CudaPrepareLocalOutput(dst, gpuId);
                    dst.dataType = buf.hiddenStates.dataType;
                    dst.UpdateUnitSize();
                    dst.Resize(buf.hiddenStates.dims);
                    dst.Allocate(false);
                    FastllmCudaCopyFromDeviceToDevice(dst.cudaData, buf.hiddenStates.cudaData, buf.hiddenStates.GetBytes());
                }
                std::string inputRmsName = "model.layers." + std::to_string(i) + ".input_layernorm.weight";
                std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
                std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";
                std::string qNormName = "model.layers." + std::to_string(i) + ".self_attn.q_norm.weight";
                std::string kNormName = "model.layers." + std::to_string(i) + ".self_attn.k_norm.weight";
                std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
                std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
                std::string postRmsName = "model.layers." + std::to_string(i) + ".post_attention_layernorm.weight";
                std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
                std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
                std::string downBiasName = "model.layers." + std::to_string(i) + ".mlp.down_proj.bias";

                Data *localMergeW = requireLocal(weight[mergeQkvWeightName], mergeQkvWeightName);
                int group = num_attention_heads / num_key_value_heads;
                int localKVHeads = localMergeW->tpKVHeads > 0 ?
                    localMergeW->tpKVHeads : localMergeW->dims[0] / ((group + 2) * head_dim);
                int localQHeads = localMergeW->tpQHeads > 0 ?
                    localMergeW->tpQHeads : localKVHeads * group;
                AssertInFastLLM(localKVHeads > 0 && localQHeads > 0,
                                "Qwen3 ForwardSingleGPU graph got empty local attention shard.\n");
                const int packedWidth = (2 * localQHeads + 2 * localKVHeads) * head_dim;
                const bool mergedQkvGate = gated.enabled() && localMergeW->dims.size() == 2 &&
                    localMergeW->dims[0] == packedWidth;
                if (!gated.enabled() || i == 0) {
                    PrepareAttentionInput(cudaRunner, buf.hiddenStates, *requireLocal(weight[inputRmsName], inputRmsName),
                        *localMergeW, mergedQkvGate, rms_norm_eps, buf.attenInput, buf.projections);
                }

                const bool enableStableFlashInferGraphPlan = true;
                const int flashInferCudaGraph = 1;
                auto local = [&](const std::string &name) -> Data & { return *requireLocal(weight[name], name); };
                Qwen3CudaAttentionPagedBlock(
                    cudaRunner,
                    &buf.attenInput,
                    localMergeW, requireLocal(GetThreadTensorParallelBias(mergeQkvBiasName), mergeQkvBiasName),
                    GetEmptyData(), GetEmptyData(),
                    GetEmptyData(), GetEmptyData(),
                    GetEmptyData(), GetEmptyData(),
                    GetEmptyData(), GetEmptyData(),
                    requireLocal(weight[qNormName], qNormName),
                    requireLocal(weight[kNormName], kNormName),
                    requireLocal(weight[oWeightName], oWeightName),
                    &state.positionIds,
                    &pastKeyValues,
                    &buf.batchPastKeys, &buf.batchPastValues,
                    &buf.qkv, &buf.q, &buf.attenOutput, &buf.attenLastOutput,
                    &buf.qForAttentionHolder,
                    gated.fullTable(i) ? &buf.global.insertIndexs : &buf.insertIndexs, &buf.insertPositions,
                    &buf.qSizes, gated.fullTable(i) ? &buf.global.pageSizes : &buf.pageSizes,
                    gated.fullTable(i) ? &buf.global.pageIndexs : &buf.pageIndexs, &buf.lastPageLens,
                    &generatedAppendParams, &generatedDecodeParams,
                    batch, block_cnt, i,
                    seqLens,
                    localQHeads, localKVHeads, head_dim,
                    gated.enabled() ? gated.rotaryDims[i] : rotary_dim, rms_norm_eps,
                    rope_base, rope_factor, RopeReferenceLength(),
                    rope_type, YarnConfig(),
                    GetKVCacheInCPU(),
                    verify,
                    &buf.hiddenStates,
                    true,
                    false,
                    pagedCacheLayerOffset,
                    true,
                    enableStableFlashInferGraphPlan,
                    flashInferCudaGraph,
                    gated.enabled() ? gated.windowLeft[i] : -1,
                    gated.enabled() ? &local("model.layers." + std::to_string(i) + ".self_attn.gate_proj.weight") : nullptr,
                    &buf.mlpPart, buf.projections
                );

                if (gated.enabled()) {
                    RunGatedDecoderTail(cudaRunner, local, i, block_cnt, rms_norm_eps, gated.postNormEps, gpuId, tensorParallel,
                        buf.hiddenStates, buf.attenInput, buf.attenOutput, buf.attenLastOutput,
                        buf.gateupResult, buf.swigluResult,
                        mergedQkvGate ? buf.qkv : buf.mlpPart,
                        mergedQkvGate ? buf.qkv.dims.back() : 0,
                        mergedQkvGate ? (localQHeads + 2 * localKVHeads) * head_dim : 0,
                        packedWidth, buf.projections);
                    continue;
                }
                Qwen3CudaLinearResidualReduce(
                    cudaRunner, buf.attenOutput,
                    *requireLocal(weight[oWeightName], oWeightName),
                    *requireLocal(GetThreadTensorParallelBias(oBiasName), oBiasName),
                    buf.attenLastOutput, buf.hiddenStates,
                    tensorParallel, firstTensorParallelRank, gpuId);

                Qwen3CudaRMSNorm(cudaRunner, buf.hiddenStates,
                                 *requireLocal(weight[postRmsName], postRmsName),
                                 rms_norm_eps, buf.attenInput);
                Data &gateUpWeight = *requireLocal(weight[swigluWeightName], swigluWeightName);
                Data &gateUpBias = *requireLocal(GetThreadTensorParallelBias(swigluWeightName + ".tp_bias"),
                                                 swigluWeightName + ".tp_bias");
                Data &downWeight = *requireLocal(weight[downWeightName], downWeightName);
                Data &downBias = *requireLocal(GetThreadTensorParallelBias(downBiasName), downBiasName);
                bool shouldTryMlp = Qwen3CudaShouldTryCutlassSwigluLinearAdd(batch);
                bool usedTryMlp = false;
                if (shouldTryMlp) {
                    usedTryMlp = Qwen3CudaTrySwigluLinearResidualReduce(
                        cudaRunner, buf.attenInput, gateUpWeight, gateUpBias,
                        downWeight, downBias, buf.gateupResult, buf.swigluResult, buf.mlpPart,
                        buf.hiddenStates, tensorParallel);
                }
                if (!usedTryMlp) {
                    Qwen3CudaLinearSwiglu(cudaRunner, buf.attenInput,
                                          gateUpWeight, gateUpBias,
                                          buf.gateupResult, buf.swigluResult);
                    Qwen3CudaLinearResidualReduce(
                        cudaRunner, buf.swigluResult,
                        downWeight, downBias,
                        buf.mlpPart, buf.hiddenStates,
                        tensorParallel, firstTensorParallelRank, gpuId);
                }
            }

            Qwen3CudaRMSNorm(cudaRunner, buf.hiddenStates,
                             *requireLocal(weight["model.norm.weight"], "model.norm.weight"),
                             rms_norm_eps, buf.hiddenStates);
            // Keep graph-captured buffers stable; in-place dtype conversion can realloc/free logits.
            Qwen3CudaLinear(cudaRunner, buf.hiddenStates,
                            *requireLocal(weight["lm_head.weight"], "lm_head.weight"),
                            *requireLocal(GetThreadTensorParallelBias("lm_head.weight.tp_bias"),
                                          "lm_head.weight.tp_bias"),
                            state.logitsHalf);
            Qwen3CudaConvertToDataType(cudaRunner, state.logitsHalf, state.logits, DataType::FLOAT32);
            if (gated.enabled()) FastllmCudaSoftcapLogits((float *)state.logits.cudaData, state.logits.Count(0),
                                                         gated.outputMultiplier, gated.softcap);
        };

        auto finishWithLogits = [&]() {
            if (!verify) {
                Qwen3PrepareGraphCudaTensor(logits, state.logits, gpuId);
                return;
            }
            // Both views are consumed before the next launch of this graph.
            for (int i = 0; i < block_cnt; ++i) {
                if (auto *dst = gatedCapture->inputs[i]) {
                    auto &src = state.buffers.features[i];
                    dst->FakeFrom(src, 0);
                    dst->Resize(src.dims);
                }
            }
            logits.FakeFrom(state.logits, 0);
            logits.Resize(state.logits.dims);
        };

        auto runWithoutGraph = [&]() {
            runGraphBody();
            finishWithLogits();
        };

        if (state.captured) {
            bool replayOk = FastllmCudaGraphLaunch(state.exec);
            if (replayOk) {
                finishWithLogits();
                return true;
            }
            printf("Warning: Qwen3 CUDA graph replay failed on gpu %d: %s. Disable graph for this GPU.\n",
                   gpuId, FastllmCudaGraphLastError());
            Qwen3DestroyCudaGraph(state);
            state.disabled = true;
            runWithoutGraph();
            return true;
        }

        if (!state.warmed) {
            runGraphBody();
            finishWithLogits();
            state.warmed = true;
            return true;
        }

        void *capturedGraph = nullptr;
        // The FP8 gated path borrows temporary pool buffers. Pin them for
        // replay and retire pending events before entering stream capture.
        const bool ownPool = gated.enabled() && !tensorParallel;
        if (gated.enabled() && tensorParallel && !FastllmCudaGraphMemoryPoolActive()) {
            runWithoutGraph();
            return true;
        }
        // Verification batches on this single-device model replay serially.
        // Only transient scratch can alias. Inputs, logits and captured features
        // have already been allocated by the uncaptured warmup pass.
        std::unique_ptr<FastllmCudaGraphScratchGroup> scratchGroup;
        if (verify) scratchGroup.reset(new FastllmCudaGraphScratchGroup(this));
        if (ownPool) {
            ForceDeviceSync();
            if (!FastllmCudaGraphMemoryPoolBegin()) {
                runWithoutGraph();
                return true;
            }
        }
        if (!FastllmCudaGraphBeginCapture()) {
            if (ownPool) FastllmCudaGraphMemoryPoolAbort();
            printf("Warning: Qwen3 CUDA graph begin capture failed on gpu %d: %s. Disable graph for this GPU.\n",
                   gpuId, FastllmCudaGraphLastError());
            state.disabled = true;
            runWithoutGraph();
            return true;
        }
        try {
            runGraphBody();
        } catch (...) {
            FastllmCudaGraphEndCapture(&capturedGraph);
            if (ownPool) FastllmCudaGraphMemoryPoolAbort();
            if (capturedGraph) FastllmCudaGraphDestroy(capturedGraph);
            throw;
        }
        const bool captured = FastllmCudaGraphEndCapture(&capturedGraph);
        const bool pinned = !ownPool || FastllmCudaGraphMemoryPoolEnd(state.scratch);
        if (!captured || !pinned || capturedGraph == nullptr) {
            printf("Warning: Qwen3 CUDA graph end capture failed on gpu %d: %s. Disable graph for this GPU.\n",
                   gpuId, FastllmCudaGraphLastError());
            if (capturedGraph != nullptr) {
                FastllmCudaGraphDestroy(capturedGraph);
            }
            Qwen3DestroyCudaGraph(state);
            state.disabled = true;
            runWithoutGraph();
            return true;
        }

        void *capturedExec = nullptr;
        if (!FastllmCudaGraphInstantiate(capturedGraph, &capturedExec) || capturedExec == nullptr) {
            printf("Warning: Qwen3 CUDA graph instantiate failed on gpu %d: %s. Disable graph for this GPU.\n",
                   gpuId, FastllmCudaGraphLastError());
            FastllmCudaGraphDestroy(capturedGraph);
            Qwen3DestroyCudaGraph(state);
            state.disabled = true;
            runWithoutGraph();
            return true;
        }

        state.graph = capturedGraph;
        state.exec = capturedExec;
        state.captured = true;
        bool firstLaunchOk = FastllmCudaGraphLaunch(state.exec);
        if (!firstLaunchOk) {
            printf("Warning: Qwen3 CUDA graph first launch failed on gpu %d: %s. Disable graph for this GPU.\n",
                   gpuId, FastllmCudaGraphLastError());
            Qwen3DestroyCudaGraph(state);
            state.disabled = true;
            runWithoutGraph();
            return true;
        }
        finishWithLogits();
        return true;
#endif
    }

    void Qwen3Model::ForwardSingleGPU(
            int gpuId,
            std::map <int, int> ratios,
            int batch,
            const Data &inputIds,
            const Data &positionIds,
            const std::vector <int> &seqLens,
            std::vector <std::pair <Data*, Data*> > &pastKeyValues,
            bool all1,
            bool isPrefill,
            bool tensorParallel,
            bool firstTensorParallelRank,
            int pagedCacheLayerOffset,
            Data &logits,
            Data *precomputedHiddenStates) {
#ifndef USE_CUDA
        ErrorInFastLLM("Qwen3 ForwardSingleGPU requires CUDA.\n");
#else
        AssertInFastLLM(ratios.find(gpuId) == ratios.end() || ratios[gpuId] > 0,
                        "Qwen3 ForwardSingleGPU got invalid GPU ratio.\n");
        FastllmCudaSetDevice(gpuId);
        Qwen3CudaDirectRunner cudaRunner(gpuId);

        auto requireLocal = [&](Data &data, const std::string &name) -> Data* {
            if (!tensorParallel) {
                if (!data.dims.empty() &&
                    (data.dataDevice != DataDevice::CUDA || data.cudaData == nullptr ||
                     data.dataDeviceIds.empty() || data.dataDeviceIds[0] != gpuId)) {
                    data.ToDevice(DataDevice::CUDA, {gpuId}, true);
                }
                return &data;
            }
            auto it = data.multiDeviceDatas.find(gpuId);
            AssertInFastLLM(it != data.multiDeviceDatas.end() && it->second != nullptr,
                            "Qwen3 ForwardSingleGPU missing local tensor: " + name + ".\n");
            return it->second;
        };

        const DataType computeType = ResolveQwen3ThreadTpComputeType(this->dataType);
        Data localHiddenStates;
        Data *hiddenStatesPtr = nullptr;
        if (precomputedHiddenStates != nullptr) {
            hiddenStatesPtr = requireLocal(*precomputedHiddenStates, "precomputedHiddenStates");
        } else {
            if ((!gatedCapture || gatedCapture->verify) && ForwardSingleGPUDecodeGraph(gpuId, ratios, batch, inputIds, positionIds,
                                            seqLens, pastKeyValues, all1, isPrefill,
                                            tensorParallel, firstTensorParallelRank,
                                            pagedCacheLayerOffset, logits)) {
                return;
            }
            Qwen3CudaEmbeddingDirect(cudaRunner,
                                     *requireLocal((Data&)inputIds, "inputIds"),
                                     *requireLocal(weight["model.embed_tokens.weight"], "model.embed_tokens.weight"),
                                     localHiddenStates);
            hiddenStatesPtr = &localHiddenStates;
        }
        Data &hiddenStates = *hiddenStatesPtr;
        if (hiddenStates.dataType != computeType) {
            Qwen3CudaToDataType(cudaRunner, hiddenStates, computeType);
        }

        if (gated.enabled()) {
            Qwen3CudaRMSNorm(cudaRunner, hiddenStates,
                             *requireLocal(weight["model.embed_norm.weight"], "model.embed_norm.weight"),
                             rms_norm_eps, hiddenStates);
        }
        Data attenInput, qkv, q, attenOutput, attenLastOutput;
        Data gateupResult, swigluResult, mlpPart;
        Data qSizes, pageSizes, pageIndexs, lastPageLens, insertIndexs, insertPositions;
        std::vector<Data*> batchPastKeys(batch), batchPastValues(batch);
        bool generatedAppendParams = false;
        bool generatedDecodeParams = false;
        Qwen3GlobalPages global;
        bool globalAppend = false, globalDecode = false;
        GatedProjectionBuffers projections;

        for (int i = 0; i < block_cnt; i++) {
            if (gatedCapture && gatedCapture->inputs[i]) {
                gatedCapture->inputs[i]->CopyFrom(hiddenStates);
            }
            std::string inputRmsName = "model.layers." + std::to_string(i) + ".input_layernorm.weight";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";
            std::string qNormName = "model.layers." + std::to_string(i) + ".self_attn.q_norm.weight";
            std::string kNormName = "model.layers." + std::to_string(i) + ".self_attn.k_norm.weight";
            std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
            std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
            std::string postRmsName = "model.layers." + std::to_string(i) + ".post_attention_layernorm.weight";
            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
            std::string downBiasName = "model.layers." + std::to_string(i) + ".mlp.down_proj.bias";

            Data *localMergeW = requireLocal(weight[mergeQkvWeightName], mergeQkvWeightName);
            int group = num_attention_heads / num_key_value_heads;
            int localKVHeads = localMergeW->tpKVHeads > 0 ?
                localMergeW->tpKVHeads : localMergeW->dims[0] / ((group + 2) * head_dim);
            int localQHeads = localMergeW->tpQHeads > 0 ?
                localMergeW->tpQHeads : localKVHeads * group;
            AssertInFastLLM(localKVHeads > 0 && localQHeads > 0,
                            "Qwen3 ForwardSingleGPU got empty local attention shard.\n");
            const int packedWidth = (2 * localQHeads + 2 * localKVHeads) * head_dim;
            const bool mergedQkvGate = gated.enabled() && localMergeW->dims.size() == 2 &&
                localMergeW->dims[0] == packedWidth;
            if (!gated.enabled() || i == 0) {
                PrepareAttentionInput(cudaRunner, hiddenStates, *requireLocal(weight[inputRmsName], inputRmsName),
                    *localMergeW, mergedQkvGate, rms_norm_eps, attenInput, projections);
            }

            auto local = [&](const std::string &name) -> Data & { return *requireLocal(weight[name], name); };
            const bool full = gated.fullTable(i);
            int maxPages = -1;
            if (kvMemConfig.nativePaged && !full) {
                // Each resident request can be in a different phase of a
                // chunked prefill. Keep one partial page and one write block.
                const int page = GetPageLen();
                const int append = std::max(GetChunkedPrefillSize(), 16);
                const auto peak = int64_t(GetKVCacheRetainedTokens(i)) + page - 1 + append;
                const auto bounded = ((peak + page - 1) / page) * std::max(batch, maxBatch);
                const int64_t limit = GetMaxTokens();
                maxPages = int(limit > 0 ? std::min(bounded, (limit + page - 1) / page) : bounded);
            }
            Qwen3CudaAttentionPagedBlock(
                cudaRunner,
                &attenInput,
                localMergeW, requireLocal(GetThreadTensorParallelBias(mergeQkvBiasName), mergeQkvBiasName),
                GetEmptyData(), GetEmptyData(),
                GetEmptyData(), GetEmptyData(),
                GetEmptyData(), GetEmptyData(),
                GetEmptyData(), GetEmptyData(),
                requireLocal(weight[qNormName], qNormName),
                requireLocal(weight[kNormName], kNormName),
                requireLocal(weight[oWeightName], oWeightName),
                requireLocal((Data&)positionIds, "positionIds"),
                &pastKeyValues,
                &batchPastKeys, &batchPastValues,
                &qkv, &q, &attenOutput, &attenLastOutput,
                nullptr,
                full ? &global.insertIndexs : &insertIndexs, &insertPositions,
                &qSizes, full ? &global.pageSizes : &pageSizes,
                    full ? &global.pageIndexs : &pageIndexs, &lastPageLens,
                full ? &globalAppend : &generatedAppendParams, full ? &globalDecode : &generatedDecodeParams,
                batch, block_cnt, i,
                seqLens,
                localQHeads, localKVHeads, head_dim,
                gated.enabled() ? gated.rotaryDims[i] : rotary_dim, rms_norm_eps,
                rope_base, rope_factor, RopeReferenceLength(),
                rope_type, YarnConfig(),
                GetKVCacheInCPU(),
                isPrefill,
                &hiddenStates,
                true,
                false,
                pagedCacheLayerOffset,
                false, false, -1,
                gated.enabled() ? gated.windowLeft[i] : -1,
                gated.enabled() ? &local("model.layers." + std::to_string(i) + ".self_attn.gate_proj.weight") : nullptr,
                &mlpPart, projections, maxPages
            );

            if (gated.enabled()) {
                RunGatedDecoderTail(cudaRunner, local, i, block_cnt, rms_norm_eps, gated.postNormEps, gpuId, tensorParallel,
                    hiddenStates, attenInput, attenOutput, attenLastOutput,
                    gateupResult, swigluResult,
                    mergedQkvGate ? qkv : mlpPart,
                    mergedQkvGate ? qkv.dims.back() : 0,
                    mergedQkvGate ? (localQHeads + 2 * localKVHeads) * head_dim : 0,
                    packedWidth, projections);
                continue;
            }
            Qwen3CudaLinearResidualReduce(
                cudaRunner, attenOutput,
                *requireLocal(weight[oWeightName], oWeightName),
                *requireLocal(GetThreadTensorParallelBias(oBiasName), oBiasName),
                attenLastOutput, hiddenStates,
                tensorParallel, firstTensorParallelRank, gpuId);

            Qwen3CudaRMSNorm(cudaRunner, hiddenStates,
                             *requireLocal(weight[postRmsName], postRmsName),
                             rms_norm_eps, attenInput);
            Data &gateUpWeight = *requireLocal(weight[swigluWeightName], swigluWeightName);
            Data &gateUpBias = *requireLocal(GetThreadTensorParallelBias(swigluWeightName + ".tp_bias"),
                                             swigluWeightName + ".tp_bias");
            Data &downWeight = *requireLocal(weight[downWeightName], downWeightName);
            Data &downBias = *requireLocal(GetThreadTensorParallelBias(downBiasName), downBiasName);
            int mlpTokens = attenInput.dims.empty() || attenInput.dims.back() <= 0 ?
                0 : (int)(attenInput.Count(0) / attenInput.dims.back());
            bool shouldTryMlp = Qwen3CudaShouldTryCutlassSwigluLinearAdd(mlpTokens);
            bool usedTryMlp = false;
            if (shouldTryMlp) {
                usedTryMlp = Qwen3CudaTrySwigluLinearResidualReduce(
                    cudaRunner, attenInput, gateUpWeight, gateUpBias,
                    downWeight, downBias, gateupResult, swigluResult, mlpPart,
                    hiddenStates, tensorParallel);
            }
            if (!usedTryMlp) {
                Qwen3CudaLinearSwiglu(cudaRunner, attenInput,
                                      gateUpWeight, gateUpBias,
                                      gateupResult, swigluResult);
                Qwen3CudaLinearResidualReduce(
                    cudaRunner, swigluResult,
                    downWeight, downBias,
                    mlpPart, hiddenStates,
                    tensorParallel, firstTensorParallelRank, gpuId);
            }
        }

        Data lastHiddenStates;
        Data *headInput = &hiddenStates;
        if (!all1 && !(gatedCapture && gatedCapture->verify)) {
            int total = 0;
            std::vector<Data> lastToks(seqLens.size());
            std::vector<Data*> lastTokPointers;
            lastTokPointers.reserve(seqLens.size());
            for (int b = 0; b < (int)seqLens.size(); b++) {
                Qwen3CudaSplit(cudaRunner, hiddenStates, 1,
                               total + seqLens[b] - 1, total + seqLens[b],
                               lastToks[b]);
                total += seqLens[b];
                lastTokPointers.push_back(&lastToks[b]);
            }
            Qwen3CudaCatBatch(cudaRunner, lastTokPointers, 1, lastHiddenStates);
            headInput = &lastHiddenStates;
        }

        Qwen3CudaRMSNorm(cudaRunner, *headInput,
                         *requireLocal(weight["model.norm.weight"], "model.norm.weight"),
                         rms_norm_eps, *headInput);
        Qwen3CudaLinear(cudaRunner, *headInput,
                        *requireLocal(weight["lm_head.weight"], "lm_head.weight"),
                        *requireLocal(GetThreadTensorParallelBias("lm_head.weight.tp_bias"),
                                      "lm_head.weight.tp_bias"),
                        logits);
        Qwen3CudaToDataType(cudaRunner, logits, DataType::FLOAT32);
        if (gated.enabled()) FastllmCudaSoftcapLogits((float *)logits.cudaData, logits.Count(0),
                                                     gated.outputMultiplier, gated.softcap);
#endif
    }

    void Qwen3Model::InitParams() {
        basellm::InitParams();
        num_key_value_heads = num_attention_heads;
        if (this->weight.dicts.find("num_key_value_heads") != this->weight.dicts.end()) {
            num_key_value_heads = atoi(this->weight.dicts["num_key_value_heads"].c_str());
        }
        if (this->weight.dicts.find("head_dim") != this->weight.dicts.end()) {
            head_dim = atoi(this->weight.dicts["head_dim"].c_str());
        }
        embed_dim = head_dim * num_attention_heads;
        rotary_dim = head_dim;
        if (this->weight.dicts.find("max_position_embeddings") != this->weight.dicts.end()) {
            max_positions = atoi(this->weight.dicts["max_position_embeddings"].c_str());
        }
        if (this->weight.dicts.find("rms_norm_eps") != this->weight.dicts.end()) {
            rms_norm_eps = atof(this->weight.dicts["rms_norm_eps"].c_str());
        }
        if (this->weight.dicts.find("rope_scaling.type") != this->weight.dicts.end()) {
            std::string type = this->weight.dicts["rope_scaling.type"];
            if (type == "linear")
               rope_type = RoPEType::LINEAR_SCALE;
            else if (type == "dynamic")
               rope_type = RoPEType::DYMAMIC_NTK;
        }
        if (this->weight.dicts.find("rope_theta") != this->weight.dicts.end()) {
            rope_base = atof(this->weight.dicts["rope_theta"].c_str());
        }
        if (this->weight.dicts.find("rope_scaling.factor") != this->weight.dicts.end()) {
            rope_factor = atof(this->weight.dicts["rope_scaling.factor"].c_str());
        }
        // The gated decoder has per-layer RoPE/NoPE and uses the paged
        // kernels directly. Its context limits do not override those bases.
        if (!gated.enabled()) InitContextParams(rope_type, rope_base, rope_factor, rotary_dim);
        if (!gated.enabled() && !YarnConfig()) {
            std::pair<std::vector<float>, std::vector<float>> &&pair = this->UpdateRotaryPosEmb(rope_base, rope_factor, std::max(max_positions, 16384));
            sinData.ToDevice(DataDevice::CPU);
            cosData.ToDevice(DataDevice::CPU);
            sinData.CopyFrom(Data(DataType::FLOAT32, { (int)this->sin.size(), (int)this->sin[0].size() }, pair.first));
            cosData.CopyFrom(Data(DataType::FLOAT32, { (int)this->cos.size(), (int)this->cos[0].size() }, pair.second));
        }
        for (int i = 0; i < block_cnt; i++) {
            std::string w1WeightName = "model.layers." + std::to_string(i) + ".mlp.gate_proj.weight";
            std::string w3WeightName = "model.layers." + std::to_string(i) + ".mlp.up_proj.weight";
            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            this->weightMergeRules.push_back(
                WeightMergeRule({WeightMergeRuleSingle({w1WeightName, w3WeightName}, swigluWeightName, std::string("linearSwiglu"))})
            );

            std::string qWeightName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.weight";
            std::string qBiasName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.bias";
            std::string kWeightName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.weight";
            std::string kBiasName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.bias";
            std::string vWeightName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.weight";
            std::string vBiasName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.bias";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";
            this->weightMergeRules.push_back(
                WeightMergeRule({WeightMergeRuleSingle({qWeightName, kWeightName, vWeightName}, mergeQkvWeightName, std::string("linear")),
                                 WeightMergeRuleSingle({qBiasName, kBiasName, vBiasName}, mergeQkvBiasName, std::string("bias"))})
            );
        }
    }

    std::pair<std::vector<float>, std::vector<float>> Qwen3Model::UpdateRotaryPosEmb(float base, float factor, int seqLen) {
        int positions = std::max(max_positions, seqLen);
        sin.resize(positions);
        cos.resize(positions);
        std::vector <float> invFreq;
        for (int i = 0; i < rotary_dim; i += 2) {
            invFreq.push_back(1.0 / pow(base, (float)i / rotary_dim));
        }
        float scale = rope_type == RoPEType::LINEAR_SCALE ? factor : 1.0;
        for (int i = 0; i < positions; i++) {
            sin[i].resize(rotary_dim);
            cos[i].resize(rotary_dim);
            for (int j = 0; j < invFreq.size(); j++) {
                sin[i][j] = ::sin((float)i / scale * invFreq[j]);
                cos[i][j] = ::cos((float)i / scale * invFreq[j]);
            }
        }
        std::vector <float> fsin, fcos;
        for (int i = 0; i < sin.size(); i++) {
            fsin.insert(fsin.end(), sin[i].begin(), sin[i].end());
            fcos.insert(fcos.end(), cos[i].begin(), cos[i].end());
        }
        return std::make_pair(fsin, fcos);
    }

    int Qwen3Model::Forward(const fastllm::Data &inputIds, const fastllm::Data &attentionMask,
                            const fastllm::Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
                            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                            std::vector <float> *retLogits) {
        Data attentionMaskCopy(attentionMask), positionIdsCopy(positionIds);
        std::vector<Data*> attentionMasks = {attentionMaskCopy.dims.empty() ? nullptr : &attentionMaskCopy};
        std::vector<Data*> positionIdsVec = {&positionIdsCopy};
        std::vector<int> seqLens = {(int)inputIds.dims[1]};
        std::vector<GenerationConfig> generationConfigs = {generationConfig};
        std::vector<std::pair<Data*, Data*> > pagedPastKeyValues;
        for (int i = 0; i < (int)pastKeyValues.size(); i++) {
            pagedPastKeyValues.push_back(std::make_pair(&pastKeyValues[i].first, &pastKeyValues[i].second));
        }
        std::vector<std::vector<float>*> batchLogits = {retLogits};
        if (CanUseGPUForward()) {
            return ForwardGPU(1, inputIds, attentionMasks, positionIdsVec, seqLens,
                              pagedPastKeyValues, generationConfigs, lastTokens,
                              &batchLogits)[0];
        }
        return ForwardV2(1, inputIds, attentionMasks, positionIdsVec, seqLens,
                         pagedPastKeyValues, generationConfigs, lastTokens,
                         &batchLogits)[0];
    }
/*
    std::vector <int> Qwen3Model::ForwardBatchV2(int batch, const fastllm::Data &inputIds, const fastllm::Data &attentionMask,
                            const fastllm::Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
                            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                            std::vector <std::vector <float>*> *retLogits) {
        int maxLen = inputIds.dims[1];
        Data hiddenStates;
        Data attenInput;
        Data qkv;
        Data q, k, v, curInput, curOutput;
        Data attenLastOutput;
        Data w1, w2, w3;
        Data* sinDataPtr = &sinData;
        Data* cosDataPtr = &cosData;

        Embedding(inputIds, this->weight["model.embed_tokens.weight"], hiddenStates);
        ToDataType(hiddenStates, this->dataType);
        int seqlen = hiddenStates.dims[1];
        for (int i = 0; i < block_cnt; i++) {
            ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".input_layernorm.weight"],
                    rms_norm_eps, attenInput);
            std::string qWeightName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.weight";
            std::string qBiasName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.bias";
            std::string kWeightName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.weight";
            std::string kBiasName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.bias";
            std::string vWeightName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.weight";
            std::string vBiasName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.bias";
            std::string qkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.W_pack.weight";
            std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
            std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";

            // 1.1 Get q, k, v
            int bsz = attenInput.dims[0], seqlen = attenInput.dims[1];
            if (weight.weight.find(mergeQkvWeightName) != weight.weight.end()) {
                Linear(attenInput, weight[mergeQkvWeightName], weight[mergeQkvBiasName], qkv);
                int per = qkv.dims.back() / (num_attention_heads / num_key_value_heads + 2);
                int qdim = per * (num_attention_heads / num_key_value_heads);

                Split(qkv, -1, 0, qdim, q);
                Split(qkv, -1, qdim, qdim + per, k);
                Split(qkv, -1, qdim + per, qdim + per * 2, v);
            } else {
                Linear(attenInput, weight[qWeightName], weight[qBiasName], q);
                Linear(attenInput, weight[kWeightName], weight[kBiasName], k);
                Linear(attenInput, weight[vWeightName], weight[vBiasName], v);
            }

            {
                std::vector <int> qkvSize = {bsz, seqlen, -1, head_dim};
                q.Reshape(qkvSize);
                k.Reshape(qkvSize);
                v.Reshape(qkvSize);

                Data &pastKey = pastKeyValues[i].first, &pastValue = pastKeyValues[i].second;
                if (GetKVCacheInCPU()) {
                    pastKey.lockInCPU = true;
                    pastValue.lockInCPU = true;
                } else {
                    pastKey.ToDevice(k.dataDevice);
                    pastValue.ToDevice(k.dataDevice);
                }
                int targetSeqLength = (pastKey.dims.size() > 2) ? pastKey.dims[1] + seqlen : seqlen;
                float curRopeTheta = rope_base;
                if (i == 0 && targetSeqLength >= RopeReferenceLength() && RoPEType::DYMAMIC_NTK == rope_type) {
                    float scale = pow((rope_factor * targetSeqLength / RopeReferenceLength()) - (rope_factor - 1), rotary_dim / (rotary_dim - 2));
                    curRopeTheta = rope_base * scale;
                }
                float ropeScale = (rope_type == RoPEType::LINEAR_SCALE) ? rope_factor : 1.0f;
                RMSNorm(q, this->weight["model.layers." + std::to_string(i) + ".self_attn.q_norm.weight"], rms_norm_eps, q);
                if (YarnConfig()) ApplyYarnRope(q, positionIds, *YarnConfig());
                else fastllm::RopeEncoding(q, positionIds, rotary_dim, curRopeTheta, ropeScale);

                RMSNorm(k, this->weight["model.layers." + std::to_string(i) + ".self_attn.k_norm.weight"], rms_norm_eps, k);
                if (YarnConfig()) ApplyYarnRope(k, positionIds, *YarnConfig());
                else fastllm::RopeEncoding(k, positionIds, rotary_dim, curRopeTheta, ropeScale);

                PermuteSelf(q, {0, 2, 1, 3});
                PermuteSelf(k, {0, 2, 1, 3});
                PermuteSelf(v, {0, 2, 1, 3});

                qkvSize = {-1, seqlen, head_dim};
                q.Reshape(qkvSize);
                k.Reshape(qkvSize);
                v.Reshape(qkvSize);

                {
                    // Paged Attention
                    PagedCacheManager *pagedCacheKManager = AllocatePagedCacheManager(i * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, k);
                    PagedCacheManager *pagedCacheVManager = AllocatePagedCacheManager(i * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, v);
                    AppendPagedCache(*pagedCacheKManager, pastKey, k);
                    AppendPagedCache(*pagedCacheVManager, pastValue, v);
                    AttentionPaged(q, pastKey, pastValue, qkv, q.dims[0] / k.dims[0], 1.0 / sqrt(head_dim), 1, i > 0);
                    PermuteSelf(qkv, {1, 0, 2});
                    qkv.Reshape({seqlen, bsz, -1});
                    PermuteSelf(qkv, {1, 0, 2});
                }
            }
            LinearAddBlock(&qkv, &weight[oWeightName], &weight[oBiasName], &attenInput, &hiddenStates);
            // 2. mlp
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"], rms_norm_eps, attenInput);

            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
            MLPBlock(&attenInput, &weight[swigluWeightName], &weight[downWeightName], &v, &q, &hiddenStates);
        }

        Data logits, topk;
        Data tempHiddenStates;
        Data *lastHiddenStates;
        if (maxLen > 1) {
            Split(hiddenStates, 1, maxLen - 1, maxLen, tempHiddenStates);
            lastHiddenStates = &tempHiddenStates;
        } else {
            lastHiddenStates = &hiddenStates;
        }

        std::vector <int> lastRet;
        
        {
            auto &hiddenStates = *lastHiddenStates;
            RMSNorm(hiddenStates, weight["model.norm.weight"], rms_norm_eps, hiddenStates);
            Linear(hiddenStates, weight["lm_head.weight"], *GetEmptyData(), logits);
            ToDataType(logits, DataType::FLOAT32);
            TopK(logits, topk, 1);
            topk.ToDevice(DataDevice::CPU);
            for (int b = 0; b < batch; b++) {
                int base = b;
                lastRet.push_back((int) (((float *) topk.cpuData)[base * 2] + 1e-3));
            }
            return lastRet;
        }
    }
*/
    std::vector <int> Qwen3Model::ForwardGPU(
        int batch,
        const Data &inputIds,
        const std::vector <Data*> &attentionMask,
        const std::vector <Data*> &positionIds,
        const std::vector <int> &seqLens,
        std::vector <std::pair <Data*, Data*> > &pastKeyValues,
        const std::vector <GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens,
        std::vector <std::vector <float>*> *retLogits) {
#ifndef USE_CUDA
        return ForwardV2(batch, inputIds, attentionMask, positionIds, seqLens,
                         pastKeyValues, generationConfigs, lastTokens, retLogits);
#else
        std::vector<int> devices;
        std::map<int, int> ratios;
        if (!CanUseGPUForward() ||
            !GetQwen3GPUForwardDevices(this->deviceMap, devices, ratios)) {
            if (kvMemConfig.enabled) throw std::invalid_argument("KVMem requires one CUDA device");
            if (threadTpWorkerGroup.HasWorkers()) {
                threadTpWorkerGroup.Stop();
            }
            return ForwardV2(batch, inputIds, attentionMask, positionIds, seqLens,
                             pastKeyValues, generationConfigs, lastTokens, retLogits);
        }
        if (!kvMemConfig.nativePaged) PrepareKvMemCaches(batch, (int)devices.size(), pastKeyValues);
        bool tensorParallel = devices.size() > 1;
        bool useCpuEmbedding = !GetCudaEmbedding() || GetLowMemMode();
        const DataType computeType = ResolveQwen3ThreadTpComputeType(this->dataType);
        if (!useCpuEmbedding) {
            PrepareQwen3CudaEmbeddingWeightType(weight["model.embed_tokens.weight"], computeType);
        }
        AssertInFastLLM((int)pastKeyValues.size() >= batch * block_cnt,
                        "Qwen3 ForwardGPU: pastKeyValues size mismatch.\n");
        AssertInFastLLM((int)generationConfigs.size() >= batch,
                        "Qwen3 ForwardGPU: generation config size mismatch.\n");
        AssertInFastLLM((int)positionIds.size() >= batch && positionIds[0] != nullptr,
                        "Qwen3 ForwardGPU: positionIds size mismatch.\n");
        AssertInFastLLM(!GetKVCacheInCPU(),
                        "Qwen3 ForwardGPU doesn't support CPU KV cache.\n");
        if (tensorParallel) {
            AssertInFastLLM(FastllmInitNccl(devices),
                            "Qwen3 ForwardGPU requires NCCL initialization.\n");
        }

        if (threadTpPagedCacheBase < 0) {
            threadTpPagedCacheBase = qwen3ThreadTpNextPagedCacheBase.fetch_add(
                std::max(1, block_cnt * ((int)devices.size() + 1)));
        }
        int seqLen = inputIds.dims[1];
        bool all1 = true;
        for (int i = 0; i < batch; i++) {
            all1 &= (seqLens[i] == 1);
        }
        bool isPrefill = !all1;

        Data allPositionIds;
        if (all1 && positionIds[0]->dataType == DataType::FLOAT32) {
            std::vector<float> vPositionIds;
            vPositionIds.reserve(batch);
            for (int b = 0; b < batch; b++) {
                vPositionIds.push_back(((float*)positionIds[b]->cpuData)[0]);
            }
            allPositionIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, vPositionIds));
        } else {
            std::vector<float> vPositionIds;
            for (int b = 0; b < batch; b++) {
                AssertInFastLLM(positionIds[b] != nullptr,
                                "Qwen3 ForwardGPU: null positionIds.\n");
                for (int i = 0; i < seqLens[b]; i++) {
                    vPositionIds.push_back(((float*)positionIds[b]->cpuData)[i]);
                }
            }
            allPositionIds.CopyFrom(Data(DataType::FLOAT32, {1, (int)vPositionIds.size()}, vPositionIds));
        }
        const bool hasEmbeddings = gated.enabled() && inputIds.dims.size() == 3;
        Data gpuInputIds;
        if (!hasEmbeddings) gpuInputIds.CopyFrom(inputIds);
        if (tensorParallel) {
            if (!hasEmbeddings) PrepareMultiCudaReplicatedData(gpuInputIds, devices, true);
            PrepareMultiCudaReplicatedData(allPositionIds, devices, true);
        }
        std::vector<DivisionScheme> localKvHeadSchemes;
        DivisionScheme localLmHeadScheme;
        const std::vector<DivisionScheme> *kvHeadSchemes = &localKvHeadSchemes;
        const DivisionScheme *lmHeadScheme = &localLmHeadScheme;
        Data &lmHead = weight["lm_head.weight"];
        if (tensorParallel) {
            auto usePreparedThreadTpSchemes = [&]() {
                AssertInFastLLM(threadTpPreparedDevices == devices && threadTpPreparedRatios == ratios,
                                "Qwen3 ForwardGPU thread TP device config changed after weights were prepared.\n");
                AssertInFastLLM((int)threadTpKVHeadSchemes.size() == block_cnt && !threadTpLmHeadScheme.empty(),
                                "Qwen3 ForwardGPU thread TP cached weight schemes are incomplete.\n");
                kvHeadSchemes = &threadTpKVHeadSchemes;
                lmHeadScheme = &threadTpLmHeadScheme;
            };

            if (threadTpWeightsPrepared.load(std::memory_order_acquire)) {
                usePreparedThreadTpSchemes();
            } else {
                std::lock_guard<std::mutex> guard(threadTpWeightPrepareLock);
                if (!threadTpWeightsPrepared.load(std::memory_order_relaxed)) {
                    auto prepareReplicated = [&](const std::string &name) {
                        PrepareMultiCudaReplicatedData(this->weight[name], devices, true);
                    };
                    if (!useCpuEmbedding) {
                        prepareReplicated("model.embed_tokens.weight");
                    }
                    prepareReplicated("model.norm.weight");
                    if (gated.enabled()) prepareReplicated("model.embed_norm.weight");

                    threadTpKVHeadSchemes.assign(block_cnt, DivisionScheme());
                    for (int i = 0; i < block_cnt; i++) {
                        std::string inputRmsName = "model.layers." + std::to_string(i) + ".input_layernorm.weight";
                        std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
                        std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";
                        std::string qNormName = "model.layers." + std::to_string(i) + ".self_attn.q_norm.weight";
                        std::string kNormName = "model.layers." + std::to_string(i) + ".self_attn.k_norm.weight";
                        std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
                        std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
                        std::string postRmsName = "model.layers." + std::to_string(i) + ".post_attention_layernorm.weight";
                        std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
                        std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
                        std::string downBiasName = "model.layers." + std::to_string(i) + ".mlp.down_proj.bias";

                        AssertInFastLLM(weight.weight.find(mergeQkvWeightName) != weight.weight.end(),
                                        "Qwen3 ForwardGPU requires merged qkv weight.\n");
                        AssertInFastLLM(weight.weight.find(swigluWeightName) != weight.weight.end(),
                                        "Qwen3 ForwardGPU requires merged gateup weight.\n");

                        prepareReplicated(inputRmsName);
                        prepareReplicated(qNormName);
                        prepareReplicated(kNormName);
                        prepareReplicated(postRmsName);

                        Data &mergeW = weight[mergeQkvWeightName];
                        Data &mergeB = GetThreadTensorParallelBias(mergeQkvBiasName);
                        mergeW.tpPackType = TP_PACK_QKV;
                        mergeW.tpQHeads = num_attention_heads;
                        mergeW.tpKVHeads = num_key_value_heads;
                        mergeW.tpHeadDim = head_dim;
                        std::vector<int> devCopy = devices;
                        DivisionScheme qkvScheme = BuildMultiCudaRowSplitScheme(mergeW, devCopy, ratios);
                        AssertInFastLLM(SplitMultiCudaWeight(mergeW, mergeB, devCopy, qkvScheme, 0),
                                        "Qwen3 ForwardGPU failed to split " + mergeQkvWeightName + ".\n");

                        int qWidth = num_attention_heads * head_dim;
                        DivisionScheme qScheme = ExtractQwen3FirstRangeScheme(qkvScheme);
                        threadTpKVHeadSchemes[i] = ExtractQwen3KVHeadScheme(qkvScheme, qWidth, head_dim);
                        if (gated.enabled()) {
                            const auto p = "model.layers." + std::to_string(i) + ".";
                            prepareReplicated(p + "pre_feedforward_layernorm.weight");
                            prepareReplicated(p + "post_feedforward_layernorm.weight");
                            auto &gate = weight[p + "self_attn.gate_proj.weight"];
                            auto &bias = GetThreadTensorParallelBias(p + "self_attn.gate_proj.bias");
                            devCopy = devices;
                            AssertInFastLLM(SplitMultiCudaWeight(gate, bias, devCopy, qScheme, 0),
                                            "Failed to shard attention gate with Q.\n");
                            if (mergeB.dims.empty() && bias.dims.empty()) {
                                for (int dev : devices) {
                                    auto mIt = mergeW.multiDeviceDatas.find(dev);
                                    auto gIt = gate.multiDeviceDatas.find(dev);
                                    if (mIt != mergeW.multiDeviceDatas.end() && mIt->second != nullptr &&
                                        gIt != gate.multiDeviceDatas.end() && gIt->second != nullptr) {
                                        TryMergeMuseQkvGateShard(*mIt->second, *gIt->second, head_dim, dev);
                                    }
                                }
                            }
                        }
                        Data &oB = GetThreadTensorParallelBias(oBiasName);
                        devCopy = devices;
                        AssertInFastLLM(SplitMultiCudaWeight(weight[oWeightName], oB, devCopy, qScheme, 1),
                                        "Qwen3 ForwardGPU failed to split " + oWeightName + ".\n");

                        Data &gateup = weight[swigluWeightName];
                        Data &gateupBias = GetThreadTensorParallelBias(swigluWeightName + ".tp_bias");
                        gateup.tpLinearType = TP_LINEAR_ROW;
                        gateup.tpPackType = TP_PACK_GATEUP;
                        devCopy = devices;
                        DivisionScheme gateScheme = BuildMultiCudaRowSplitScheme(gateup, devCopy, ratios);
                        BalanceMultiCudaPairedHalfDivisionSchemeSizesByLayer(
                            swigluWeightName, devices, gateScheme, gateup.dims[0] / 2);
                        AssertInFastLLM(SplitMultiCudaWeight(gateup, gateupBias, devCopy, gateScheme, 0, true),
                                        "Qwen3 ForwardGPU failed to split " + swigluWeightName + ".\n");

                        Data &downBias = GetThreadTensorParallelBias(downBiasName);
                        weight[downWeightName].tpLinearType = TP_LINEAR_COLUMN;
                        DivisionScheme downScheme = ExtractQwen3FirstRangeScheme(gateScheme);
                        devCopy = devices;
                        AssertInFastLLM(SplitMultiCudaWeight(weight[downWeightName], downBias, devCopy, downScheme, 1, true),
                                        "Qwen3 ForwardGPU failed to split " + downWeightName + ".\n");
                    }

                    Data &lmHeadBias = GetThreadTensorParallelBias("lm_head.weight.tp_bias");
                    std::vector<int> devCopy = devices;
                    threadTpLmHeadScheme = BuildMultiCudaRowSplitScheme(lmHead, devCopy, ratios);
                    AssertInFastLLM(SplitMultiCudaWeight(lmHead, lmHeadBias, devCopy, threadTpLmHeadScheme, 0),
                                    "Qwen3 ForwardGPU failed to split lm_head.weight.\n");

                    threadTpPreparedDevices = devices;
                    threadTpPreparedRatios = ratios;
                    threadTpWeightsPrepared.store(true, std::memory_order_release);
                }
                usePreparedThreadTpSchemes();
            }
        } else {
            if (!singleGpuWeightsPrepared.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> guard(threadTpWeightPrepareLock);
                if (!singleGpuWeightsPrepared.load(std::memory_order_relaxed)) {
                    for (int i = 0; i < block_cnt; i++) {
                        std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
                        std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
                        AssertInFastLLM(weight.weight.find(mergeQkvWeightName) != weight.weight.end(),
                                        "Qwen3 ForwardGPU requires merged qkv weight.\n");
                        AssertInFastLLM(weight.weight.find(swigluWeightName) != weight.weight.end(),
                                        "Qwen3 ForwardGPU requires merged gateup weight.\n");
                        Data &mergeW = weight[mergeQkvWeightName];
                        mergeW.tpPackType = TP_PACK_QKV;
                        mergeW.tpQHeads = num_attention_heads;
                        mergeW.tpKVHeads = num_key_value_heads;
                        mergeW.tpHeadDim = head_dim;
                        if (gated.enabled()) {
                            const std::string p = "model.layers." + std::to_string(i) + ".";
                            const std::string mergeQkvBiasName = p + "self_attn.mergeqkv.bias";
                            const std::string gateWeightName = p + "self_attn.gate_proj.weight";
                            const std::string gateBiasName = p + "self_attn.gate_proj.bias";
                            auto mbIt = weight.weight.find(mergeQkvBiasName);
                            auto gbIt = weight.weight.find(gateBiasName);
                            auto gwIt = weight.weight.find(gateWeightName);
                            if (gwIt != weight.weight.end() &&
                                (mbIt == weight.weight.end() || mbIt->second.dims.empty()) &&
                                (gbIt == weight.weight.end() || gbIt->second.dims.empty())) {
                                TryMergeMuseQkvGateShard(mergeW, gwIt->second, head_dim, devices[0]);
                            }
                        }
                        weight[swigluWeightName].tpLinearType = TP_LINEAR_ROW;
                        weight[swigluWeightName].tpPackType = TP_PACK_GATEUP;
                        weight["model.layers." + std::to_string(i) + ".mlp.down_proj.weight"].tpLinearType =
                            TP_LINEAR_COLUMN;
                    }
                    singleGpuWeightsPrepared.store(true, std::memory_order_release);
                }
            }
            localLmHeadScheme[devices[0]].push_back({0, lmHead.dims[0]});
        }
        if (tensorParallel && !useCpuEmbedding) {
            PrepareMultiCudaReplicatedData(weight["model.embed_tokens.weight"], devices, true);
        }
        Data cpuEmbeddingHiddenStates;
        Data *precomputedHiddenStates = nullptr;
        if (hasEmbeddings || useCpuEmbedding) {
            if (hasEmbeddings) {
                cpuEmbeddingHiddenStates.CopyFrom(inputIds);
            } else {
                Data cpuInputIds;
                cpuInputIds.CopyFrom(inputIds);
                Qwen3CpuEmbeddingDirect(cpuInputIds, weight["model.embed_tokens.weight"],
                                        cpuEmbeddingHiddenStates, computeType);
            }
            PrepareQwen3CpuEmbeddingHiddenStates(cpuEmbeddingHiddenStates, devices, threadTpWorkerGroup);
            precomputedHiddenStates = &cpuEmbeddingHiddenStates;
        }
        std::vector<std::vector<std::pair<Data*, Data*> > > localPastKeyValues;
        if (tensorParallel) {
            localPastKeyValues.resize(devices.size());
            for (int r = 0; r < (int)devices.size(); r++) {
                int device = devices[r];
                localPastKeyValues[r].resize(pastKeyValues.size());
                for (int i = 0; i < (int)pastKeyValues.size(); i++) {
                    DataType keyCacheType = ResolveQwen3ThreadTpCacheType(
                        pastKeyValues[i].first->dataType, computeType);
                    DataType valueCacheType = ResolveQwen3ThreadTpCacheType(
                        pastKeyValues[i].second->dataType, computeType);
                    localPastKeyValues[r][i].first = EnsureQwen3ThreadTpLocalCache(
                        *pastKeyValues[i].first, device, keyCacheType);
                    localPastKeyValues[r][i].second = EnsureQwen3ThreadTpLocalCache(
                        *pastKeyValues[i].second, device, valueCacheType);
                }
            }
        } else {
            int device = devices[0];
            for (int i = 0; i < (int)pastKeyValues.size(); i++) {
                DataType keyCacheType = ResolveQwen3ThreadTpCacheType(
                    pastKeyValues[i].first->dataType, computeType);
                DataType valueCacheType = ResolveQwen3ThreadTpCacheType(
                    pastKeyValues[i].second->dataType, computeType);
                PrepareQwen3SingleCudaCache(*pastKeyValues[i].first, device, keyCacheType);
                PrepareQwen3SingleCudaCache(*pastKeyValues[i].second, device, valueCacheType);
            }
        }
        std::vector<std::exception_ptr> errors(devices.size());
        std::vector<Data> localLogits(devices.size());
        if (devices.size() == 1) {
            if (threadTpWorkerGroup.HasWorkers()) {
                threadTpWorkerGroup.Stop();
            }
            ForwardSingleGPU(devices[0], ratios, batch, gpuInputIds, allPositionIds,
                             seqLens, pastKeyValues, all1, isPrefill,
                             false, true, threadTpPagedCacheBase, localLogits[0],
                             precomputedHiddenStates);
        } else {
            threadTpWorkerGroup.Run(devices, [&](int r) {
                ForwardSingleGPU(devices[r], ratios, batch, gpuInputIds, allPositionIds,
                                 seqLens, localPastKeyValues[r], all1, isPrefill,
                                 tensorParallel, r == 0,
                                 threadTpPagedCacheBase + r * block_cnt,
                                 localLogits[r], precomputedHiddenStates);
                FastllmCudaSetDevice(devices[r]);
                ForceDeviceSync();
            }, errors);
            for (auto &error : errors) {
                if (error) {
                    std::rethrow_exception(error);
                }
            }
        }

        if (tensorParallel) {
            auto validLocalMeta = [](Data *data) {
                return data != nullptr && data->dims.size() >= 3;
            };
            for (int b = 0; b < batch; b++) {
                for (int i = 0; i < block_cnt; i++) {
                    int idx = b * block_cnt + i;
                    Data *localKeyMeta = !localPastKeyValues.empty() &&
                        idx < (int)localPastKeyValues[0].size() ? localPastKeyValues[0][idx].first : nullptr;
                    Data *localValueMeta = !localPastKeyValues.empty() &&
                        idx < (int)localPastKeyValues[0].size() ? localPastKeyValues[0][idx].second : nullptr;
                    if ((!validLocalMeta(localKeyMeta) || !validLocalMeta(localValueMeta)) &&
                         localPastKeyValues.size() > 1) {
                        for (auto &rankPastKeyValues : localPastKeyValues) {
                            if (idx < (int)rankPastKeyValues.size()) {
                                Data *candidateKey = rankPastKeyValues[idx].first;
                                Data *candidateValue = rankPastKeyValues[idx].second;
                                if (!validLocalMeta(localKeyMeta) && validLocalMeta(candidateKey)) {
                                    localKeyMeta = candidateKey;
                                }
                                if (!validLocalMeta(localValueMeta) && validLocalMeta(candidateValue)) {
                                    localValueMeta = candidateValue;
                                }
                                if (validLocalMeta(localKeyMeta) && validLocalMeta(localValueMeta)) {
                                    break;
                                }
                            }
                        }
                    }
                    SyncQwen3ThreadTpRootCacheMetaFromLocal(*pastKeyValues[idx].first, localKeyMeta,
                                                            devices, (*kvHeadSchemes)[i],
                                                            num_key_value_heads, head_dim);
                    SyncQwen3ThreadTpRootCacheMetaFromLocal(*pastKeyValues[idx].second, localValueMeta,
                                                            devices, (*kvHeadSchemes)[i],
                                                            num_key_value_heads, head_dim);
                }
            }
        }

        if (gatedCapture && gatedCapture->verify) {
            AssertInFastLLM(devices.size() == 1, "Packed verification requires single-device logits.");
            return gatedCapture->verify(localLogits.front());
        }
        int vocabSize = lmHead.dims[0];
        bool allSimpleCudaSampling = true;
        // Muse uses sequential filtering in both its CPU sampler and DFlash
        // verifier. Keep the same order for Top-K 64 and full-vocabulary rows.
        const bool topKFirst = model_type == "muse_glimmer";
        if (Qwen3CanUseCudaFullLogitsSampling(generationConfigs, retLogits, batch,
                                              topKFirst, allSimpleCudaSampling)) {
            Data *rootCudaLogits = nullptr;
            if (devices.size() == 1) {
                rootCudaLogits = &localLogits[0];
                AssertInFastLLM(rootCudaLogits->dataDevice == DataDevice::CUDA &&
                                rootCudaLogits->cudaData != nullptr,
                                "Qwen3 CUDA sampling: single GPU logits must stay on CUDA.\n");
                AssertInFastLLM(rootCudaLogits->dims.size() > 0 &&
                                rootCudaLogits->dims.back() == vocabSize &&
                                rootCudaLogits->Count(0) / vocabSize == batch,
                                "Qwen3 CUDA sampling: single GPU logits shape mismatch.\n");
            } else {
                Data &fullCudaLogits = Qwen3ThreadLocalCudaSamplingFullLogits();
                Qwen3GatherShardLogitsToRootCuda(devices[0], devices, *lmHeadScheme,
                                                 localLogits, batch, vocabSize,
                                                 fullCudaLogits);
                rootCudaLogits = &fullCudaLogits;
            }
            ResetLogitsOfEOS(batch, rootCudaLogits, pastKeyValues, generationConfigs);
            std::vector<int> lastRet = Qwen3SampleFromRootCudaLogits(devices[0], *rootCudaLogits, batch,
                                                                      topKFirst, allSimpleCudaSampling,
                                                                      generationConfigs);
            return lastRet;
        }

        Data fullLogits(DataType::FLOAT32);
        fullLogits.Resize({batch, vocabSize});
        fullLogits.Allocate();
        std::fill((float*)fullLogits.cpuData,
                  (float*)fullLogits.cpuData + fullLogits.Count(0), -1.0e30f);

        for (int r = 0; r < (int)devices.size(); r++) {
            int device = devices[r];
            localLogits[r].ToDevice(DataDevice::CPU);
            int localVocab = localLogits[r].dims.back();
            int rows = localLogits[r].Count(0) / localVocab;
            AssertInFastLLM(rows == batch,
                            "Qwen3 ForwardGPU: local logits batch mismatch.\n");
            float *src = (float*)localLogits[r].cpuData;
            float *dst = (float*)fullLogits.cpuData;
            int localOffset = 0;
            auto schemeIt = lmHeadScheme->find(device);
            AssertInFastLLM(schemeIt != lmHeadScheme->end(),
                            "Qwen3 ForwardGPU: missing lm_head split scheme.\n");
            for (auto &range : schemeIt->second) {
                int len = range.second - range.first;
                AssertInFastLLM(range.first >= 0 && range.second <= vocabSize &&
                                localOffset + len <= localVocab,
                                "Qwen3 ForwardGPU: invalid lm_head split range.\n");
                for (int b = 0; b < batch; b++) {
                    memcpy(dst + (long long)b * vocabSize + range.first,
                           src + (long long)b * localVocab + localOffset,
                           (size_t)len * sizeof(float));
                }
                localOffset += len;
            }
        }

        ResetLogitsOfEOS(batch, &fullLogits, pastKeyValues, generationConfigs);

        std::vector<int> lastRet;
        LastTokensUnit emptyLastTokens;
        for (int b = 0; b < batch; b++) {
            if (generationConfigs[b].output_logits && retLogits != nullptr &&
                b < (int)retLogits->size() && (*retLogits)[b] != nullptr) {
                (*retLogits)[b]->resize(vocabSize);
                memcpy((float*)(*retLogits)[b]->data(),
                       (float*)fullLogits.cpuData + (long long)b * vocabSize,
                       (size_t)vocabSize * sizeof(float));
            }
            const LastTokensUnit &unit = b < (int)lastTokens.units.size() ?
                lastTokens.units[b] : emptyLastTokens;
            lastRet.push_back(LLMSampling(fullLogits, b, generationConfigs[b], unit));
        }
        return lastRet;
#endif
    }

    std::vector <int> Qwen3Model::ForwardV2ThreadTensorParallel(
        int batch,
        const Data &inputIds,
        const std::vector <Data*> &attentionMask,
        const std::vector <Data*> &positionIds,
        const std::vector <int> &seqLens,
        std::vector <std::pair <Data*, Data*> > &pastKeyValues,
        const std::vector <GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens,
        std::vector <std::vector <float>*> *retLogits) {
        return ForwardGPU(batch, inputIds, attentionMask, positionIds, seqLens,
                          pastKeyValues, generationConfigs, lastTokens, retLogits);
    }

    std::vector <int> Qwen3Model::ForwardV2(
        int batch,
        const Data &inputIds,
        const std::vector <Data*> &attentionMask,
        const std::vector <Data*> &positionIds,
        const std::vector <int> &seqLens,
        std::vector <std::pair <Data*, Data*> > &pastKeyValues,
        const std::vector <GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens,
        std::vector <std::vector <float>*> *retLogits) {
        if (kvMemConfig.enabled) {
            if (!CanUseGPUForward()) throw std::invalid_argument("KVMem requires the direct CUDA forward path");
            return ForwardGPU(batch, inputIds, attentionMask, positionIds, seqLens,
                              pastKeyValues, generationConfigs, lastTokens, retLogits);
        }

        int seqLen = inputIds.dims[1];

        Data qkv;
        // Data &qkv = this->forwardDataManager.GetData("qkv");
        Data q;
        // Data &q = this->forwardDataManager.GetData("q");
        Data k;
        // Data &k = this->forwardDataManager.GetData("k");
        Data v;
        // Data &v = this->forwardDataManager.GetData("v");
        Data embeddingResult;
        // Data &embeddingResult = this->forwardDataManager.GetData("embeddingResult");
        Data hiddenStates;
        // Data &hiddenStates = this->forwardDataManager.GetData("hiddenStates");
        Data attenInput;
        // Data &attenInput = this->forwardDataManager.GetData("attenInput");
        Data attenLastOutput;
        // Data &attenLastOutput = this->forwardDataManager.GetData("attenLastOutput");
        std::vector <Data*> pointersK;
        pointersK.resize(batch);


        std::vector<Data*> batchPastKeys;
        std::vector<Data*> batchPastValues;
        batchPastKeys.resize(batch);
        batchPastValues.resize(batch);

        Data allPositionIds;
        // Data &allPositionIds = this->forwardDataManager.GetData("allPositionIds");
        Data qSizes;
        // Data &qSizes = this->forwardDataManager.GetData("qSizes");
        Data pageSizes;
        // Data &pageSizes = this->forwardDataManager.GetData("pageSizes");
        Data pageIndexs;
        // Data &pageIndexs = this->forwardDataManager.GetData("pageIndexs");
        Data lastPageLens;
        // Data &lastPageLens = this->forwardDataManager.GetData("lastPageLens");
        Data insertIndexs;
        // Data &insertIndexs = this->forwardDataManager.GetData("insertIndexs");
        Data insertPositions;
        // Data &insertPositions = this->forwardDataManager.GetData("insertPositions");
        Data attenOutput;
        // Data &attenOutput = this->forwardDataManager.GetData("attenOutput");
        bool generatedBatchDecodeParams = false;
        bool generatedAppendPagedCacheBatchParams = false;

        bool all1 = true;
        for (int i = 0; i < batch; i++) {
            all1 &= (seqLens[i] == 1);
        }
        bool isPrefill = !all1;
        if (all1 && positionIds[0]->dataType == DataType::FLOAT32) {
            std::vector <float> vPositionIds;            
            for (int b = 0; b < batch; b++) {
                vPositionIds.push_back(((float*)positionIds[b]->cpuData)[0]);
            }
            allPositionIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, vPositionIds));
        } else {
            std::vector <float> vPositionIds;            
            for (int b = 0; b < batch; b++) {
                for (int i = 0; i < seqLens[b]; i++) {
                    vPositionIds.push_back(((float*)positionIds[b]->cpuData)[i]);
                }
            }
            allPositionIds.CopyFrom(Data(DataType::FLOAT32, {1, (int)vPositionIds.size()}, vPositionIds));
        }

        if (gated.enabled() && inputIds.dims.size() == 3) {
            hiddenStates.CopyFrom(inputIds);
        } else {
            EmbeddingBlock((Data*)&inputIds, &weight["model.embed_tokens.weight"], &hiddenStates, dataType);
        }

        if (gated.enabled()) RMSNorm(hiddenStates, weight["model.embed_norm.weight"], rms_norm_eps, hiddenStates);
        int seqlen = hiddenStates.dims[1];
        for (int i = 0; i < block_cnt; i++) {
            ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);
            std::string inputRmsName = "model.layers." + std::to_string(i) + ".input_layernorm.weight";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";
            std::string qWeightName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.weight";
            std::string qBiasName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.bias";
            std::string kWeightName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.weight";
            std::string kBiasName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.bias";
            std::string vWeightName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.weight";
            std::string vBiasName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.bias";
            std::string qNormName = "model.layers." + std::to_string(i) + ".self_attn.q_norm.weight";
            std::string kNormName = "model.layers." + std::to_string(i) + ".self_attn.k_norm.weight";
            std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
            std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
            std::string postRmsName = "model.layers." + std::to_string(i) + ".post_attention_layernorm.weight";
            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";

            bool hasMergeQkv = (weight.weight.find(mergeQkvWeightName) != weight.weight.end());
            Data *mergeW = hasMergeQkv ? &weight[mergeQkvWeightName] : GetEmptyData();
            Data *mergeB = hasMergeQkv ? &weight[mergeQkvBiasName] : GetEmptyData();
            Data *qW = hasMergeQkv ? GetEmptyData() : &weight[qWeightName];
            Data *qB = hasMergeQkv ? GetEmptyData() : &weight[qBiasName];
            Data *kW = hasMergeQkv ? GetEmptyData() : &weight[kWeightName];
            Data *kB = hasMergeQkv ? GetEmptyData() : &weight[kBiasName];
            Data *vW = hasMergeQkv ? GetEmptyData() : &weight[vWeightName];
            Data *vB = hasMergeQkv ? GetEmptyData() : &weight[vBiasName];

            RMSNorm(hiddenStates, this->weight[inputRmsName], rms_norm_eps, attenInput);
            AttentionPagedBlock(
                &attenInput,
                mergeW, mergeB,
                qW, qB, kW, kB, vW, vB,
                GetEmptyData(), GetEmptyData(),
                &weight[qNormName], &weight[kNormName],
                &weight[oWeightName], &weight[oBiasName],
                &allPositionIds,
                &pastKeyValues, &batchPastKeys, &batchPastValues,
                &qkv, &q, &attenOutput, &attenLastOutput,
                &insertIndexs, &insertPositions,
                &qSizes, &pageSizes, &pageIndexs, &lastPageLens,
                &generatedAppendPagedCacheBatchParams, &generatedBatchDecodeParams,
                batch, block_cnt, i,
                seqLens,
                num_attention_heads, num_key_value_heads, head_dim,
                gated.enabled() ? gated.rotaryDims[i] : rotary_dim, rms_norm_eps,
                rope_base, rope_factor, RopeReferenceLength(),
                rope_type, YarnConfig(),
                GetKVCacheInCPU(),
                isPrefill,
                &hiddenStates,
                true, false, 0, gated.enabled(), false, true,
                gated.enabled() ? gated.windowLeft[i] : -1
            );
            if (gated.enabled()) {
                const auto p = "model.layers." + std::to_string(i) + ".";
                Linear(attenInput, weight[p + "self_attn.gate_proj.weight"], *GetEmptyData(), v);
                SigmoidMulTo(attenOutput, v);
                Linear(attenOutput, weight[oWeightName], *GetEmptyData(), attenLastOutput);
                RMSNorm(attenLastOutput, weight[postRmsName], gated.postNormEps, attenLastOutput);
                AddTo(hiddenStates, attenLastOutput);
                RMSNorm(hiddenStates, weight[p + "pre_feedforward_layernorm.weight"], rms_norm_eps, attenInput);
                LinearSwigluBlock(&attenInput, &weight[swigluWeightName], GetEmptyData(), &v, &q);
                Linear(q, weight[downWeightName], *GetEmptyData(), attenLastOutput);
                RMSNorm(attenLastOutput, weight[p + "post_feedforward_layernorm.weight"],
                        gated.postNormEps, attenLastOutput);
                AddTo(hiddenStates, attenLastOutput);
                continue;
            }

            RMSNorm(hiddenStates, this->weight[postRmsName], rms_norm_eps, attenInput);
            MLPBlock(&attenInput, &weight[swigluWeightName], &weight[downWeightName], &v, &q, &hiddenStates);
        }

        std::vector <int> lastRet;
        LLMSamplingBlock(
            this, &hiddenStates,
            &weight["model.norm.weight"], &weight["lm_head.weight"],
            rms_norm_eps, batch, all1, seqLens,
            pastKeyValues, generationConfigs, lastTokens,
            retLogits, lastRet, nullptr, nullptr, nullptr, nullptr, false,
            gated.outputMultiplier, gated.softcap
        );
        return lastRet;
    }

    std::vector <int> Qwen3Model::ForwardBatch(int batch, const fastllm::Data &inputIds, const fastllm::Data &attentionMask,
                            const fastllm::Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
                            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
                            std::vector <std::vector <float>*> *retLogits) {
        int maxLen = inputIds.dims[1];
        Data hiddenStates;
        Data attenInput;
        Data q, k, v, qkv, curInput, curOutput;
        Data attenWeights, attenOutput;
        Data attenLastOutput;
        Data w1, w2, w3;
        Data* sinDataPtr = &sinData;
        Data* cosDataPtr = &cosData;

        Embedding(inputIds, this->weight["model.embed_tokens.weight"], hiddenStates);
        ToDataType(hiddenStates, this->dataType);

        int seqlen = hiddenStates.dims[1];
        for (int i = 0; i < block_cnt; i++) {
            ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".input_layernorm.weight"],
                    rms_norm_eps, attenInput);
            std::string qWeightName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.weight";
            std::string qBiasName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.bias";
            std::string kWeightName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.weight";
            std::string kBiasName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.bias";
            std::string vWeightName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.weight";
            std::string vBiasName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.bias";
            std::string qkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.W_pack.weight";
            std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
            std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";

            // 1.1 Get q, k, v
            int bsz = attenInput.dims[0], seqlen = attenInput.dims[1];

            if (weight.weight.find(mergeQkvWeightName) != weight.weight.end()
                && !YarnConfig() && CanRunMergeAttention()
                && true) {
                std::vector <Data*> keys, values, masks;
                keys.push_back(&pastKeyValues[i].first);
                values.push_back(&pastKeyValues[i].second);
                masks.push_back((Data*)&attentionMask);
                MergeAttention (
                    attenInput, 
                    weight[mergeQkvWeightName], weight[mergeQkvBiasName], 
                    weight[oWeightName], weight[oBiasName],
                    true,
                    this->weight["model.layers." + std::to_string(i) + ".self_attn.q_norm.weight"],
                    this->weight["model.layers." + std::to_string(i) + ".self_attn.k_norm.weight"],
                    rms_norm_eps,
                    qkv, q, k, v,
                    num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 1.0 / sqrt(head_dim),
                    positionIds, *sinDataPtr, *cosDataPtr, 
                    keys, values, masks, attenLastOutput
                );
                AddTo(hiddenStates, attenLastOutput);
            } else {
                if (weight.weight.find(qkvWeightName) != weight.weight.end()) {
                    Linear(attenInput, weight[qkvWeightName], *GetEmptyData(), qkv);
                    int per = qkv.dims.back() / (num_attention_heads / num_key_value_heads + 2);
                    int qdim = per * (num_attention_heads / num_key_value_heads);
                    Split(qkv, -1, 0, qdim, q);
                    Split(qkv, -1, qdim, qdim + per, k);
                    Split(qkv, -1, qdim + per, qdim + per * 2, v);
                } else {
                    if (weight.weight.find(mergeQkvWeightName) != weight.weight.end()) {
                        Linear(attenInput, weight[mergeQkvWeightName], weight[mergeQkvBiasName], qkv);
                        int per = qkv.dims.back() / (num_attention_heads / num_key_value_heads + 2);
                        int qdim = per * (num_attention_heads / num_key_value_heads);

                        Split(qkv, -1, 0, qdim, q);
                        Split(qkv, -1, qdim, qdim + per, k);
                        Split(qkv, -1, qdim + per, qdim + per * 2, v);
                    } else {
                        Linear(attenInput, weight[qWeightName], weight[qBiasName], q);
                        Linear(attenInput, weight[kWeightName], weight[kBiasName], k);
                        Linear(attenInput, weight[vWeightName], weight[vBiasName], v);
                    }
                }

                std::vector <int> qkvSize = {bsz, seqlen, -1, head_dim};
                q.Reshape(qkvSize);
                k.Reshape(qkvSize);
                v.Reshape(qkvSize);

                RMSNorm(q, this->weight["model.layers." + std::to_string(i) + ".self_attn.q_norm.weight"], rms_norm_eps, q);
                RMSNorm(k, this->weight["model.layers." + std::to_string(i) + ".self_attn.k_norm.weight"], rms_norm_eps, k);

                Data &pastKey = pastKeyValues[i].first, &pastValue = pastKeyValues[i].second;
                if (GetKVCacheInCPU()) {
                    pastKey.lockInCPU = true;
                    pastValue.lockInCPU = true;
                } else {
                    pastKey.ToDevice(k.dataDevice);
                    pastValue.ToDevice(k.dataDevice);
                }
                int targetSeqLength = (pastKey.dims.size() > 2) ? pastKey.dims[1] + seqlen : seqlen;
                if (i == 0 && targetSeqLength >= RopeReferenceLength() && RoPEType::DYMAMIC_NTK == rope_type) {
                    float scale = pow((rope_factor * targetSeqLength / RopeReferenceLength()) - (rope_factor - 1), rotary_dim / (rotary_dim - 2));
                    float newbase = rope_base * scale;
                    std::pair<std::vector<float>, std::vector<float>> &&pair = this->UpdateRotaryPosEmb(newbase, rope_factor, targetSeqLength);
                    sinDataPtr = new Data(DataType::FLOAT32, {(int)this->sin.size(), (int)this->sin[0].size()}, pair.first);
                    cosDataPtr = new Data(DataType::FLOAT32, {(int)this->cos.size(), (int)this->cos[0].size()}, pair.second);
                }

                if (YarnConfig()) ApplyYarnRope(q, positionIds, *YarnConfig());
                else fastllm::LlamaRotatePosition2D(q, positionIds, *sinDataPtr, *cosDataPtr, rotary_dim);
                if (YarnConfig()) ApplyYarnRope(k, positionIds, *YarnConfig());
                else fastllm::LlamaRotatePosition2D(k, positionIds, *sinDataPtr, *cosDataPtr, rotary_dim);

                PermuteSelf(q, {0, 2, 1, 3});
                PermuteSelf(k, {0, 2, 1, 3});
                PermuteSelf(v, {0, 2, 1, 3});

                qkvSize = {-1, seqlen, head_dim};
                q.Reshape(qkvSize);
                k.Reshape(qkvSize);
                v.Reshape(qkvSize);

                int unitLen = 64;
    #ifdef USE_CUDA
                unitLen = 128;
    #endif
                while ((pastKey.dims.size() == 0 && (pastKey.expansionDims.size() == 0 || k.dims[1] > pastKey.expansionDims[1]))
                    || (pastKey.dims.size() > 0 && pastKey.dims[1] + k.dims[1] > pastKey.expansionDims[1])) {
                    std::vector <int> newDims;
                    if (pastKey.Count(0) == 0 || pastKey.dims.size() == 0) {
                        newDims = std::vector <int> {k.dims[0], ((k.dims[1] - 1) / unitLen + 1) * unitLen, k.dims[2]};
                    } else {
                        newDims = pastKey.dims;
                        newDims[1] += ((k.dims[1] - 1) / unitLen + 1) * unitLen;
                    }
                    pastKey.Expansion(newDims);
                }
                while ((pastValue.dims.size() == 0 && (pastValue.expansionDims.size() == 0 || v.dims[1] > pastValue.expansionDims[1]))
                    || (pastValue.dims.size() > 0 && pastValue.dims[1] + v.dims[1] > pastValue.expansionDims[1])) {
                    std::vector <int> newDims;
                    if (pastValue.Count(0) == 0 || pastValue.dims.size() == 0) {
                        newDims = std::vector <int> {v.dims[0], ((v.dims[1] - 1) / unitLen + 1) * unitLen, v.dims[2]};
                    } else {
                        newDims = pastValue.dims;
                        newDims[1] += ((v.dims[1] - 1) / unitLen + 1) * unitLen;
                    }
                    pastValue.Expansion(newDims);
                }

                CatDirect(pastKey, k, 1);
                CatDirect(pastValue, v, 1);

                // 1.2 Attention
                Attention(q, pastKey, pastValue, attentionMask, qkv, q.dims[0] / pastKey.dims[0], 1.0 / sqrt(head_dim), 1);

                PermuteSelf(qkv, {1, 0, 2});
                qkv.Reshape({seqlen, bsz, -1});
                PermuteSelf(qkv, {1, 0, 2});

                Linear(qkv, weight[oWeightName], weight[oBiasName], attenInput);
                AddTo(hiddenStates, attenInput);
            }

            // 2. mlp
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"], rms_norm_eps, attenInput);

            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            if (weight.weight.find(swigluWeightName) != weight.weight.end() && CanRunMLP()) {
                std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
                MLP(attenInput, weight[swigluWeightName], *GetEmptyData(), weight[downWeightName], *GetEmptyData(), w1, w2, w3, k);
                AddTo(hiddenStates, k);
            } else {
                if (weight.weight.find(swigluWeightName) != weight.weight.end()) {
                    if (CanRunLinearEx(LinearExType::ExSwiglu)) {
                        LinearEx(attenInput, weight[swigluWeightName], *GetEmptyData(), q, LinearExType::ExSwiglu);
                    } else {
                        Linear(attenInput, weight[swigluWeightName], *GetEmptyData(), v);
                        Swiglu(v, q);
                    }
                } else {
                    if (CanRunLinearEx(LinearExType::ExSilu)) {
                        LinearEx(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"], *GetEmptyData(), q, LinearExType::ExSilu);
                    } else {
                        Linear(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"], *GetEmptyData(), q);
                        Silu(q, q);
                    }
                    Linear(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.up_proj.weight"], *GetEmptyData(), v);
                    MulTo(q, v);
                }
                Linear(q, weight["model.layers." + std::to_string(i) + ".mlp.down_proj.weight"], *GetEmptyData(), k);
                AddTo(hiddenStates, k);
            }
        }

        Data logits, topk;
        Data tempHiddenStates;
        Data *lastHiddenStates;
        if (maxLen > 1) {
            Split(hiddenStates, 1, maxLen - 1, maxLen, tempHiddenStates);
            lastHiddenStates = &tempHiddenStates;
        } else {
            lastHiddenStates = &hiddenStates;
        }

        std::vector <int> lastRet;
        {
            auto &hiddenStates = *lastHiddenStates;
            RMSNorm(hiddenStates, weight["model.norm.weight"], rms_norm_eps, hiddenStates);
            Linear(hiddenStates, weight["lm_head.weight"], *GetEmptyData(), logits);
            ToDataType(logits, DataType::FLOAT32);
            if (generationConfig.output_logits && retLogits != nullptr) {
                int size = logits.dims.back();
                logits.ToDevice(DataDevice::CPU);
                for (int b = 0; b < batch; b++) {
                    (*retLogits)[b]->resize(size);
                    memcpy((float*)(*retLogits)[b]->data(), 
                        ((float*)logits.cpuData) + ((b + 1) * logits.dims[1] - 1) * size, 
                        size * logits.unitSize);
                }
            }

            if (generationConfig.top_k <= 1) {
                // 禁用simple greedy
                ((GenerationConfig*)&generationConfig)->top_k = 5;
                ((GenerationConfig*)&generationConfig)->top_p = 0.95;
                if (fabs(generationConfig.temperature - 1.0f) < 1e-9) {
                    ((GenerationConfig*)&generationConfig)->temperature = 0.6;
                }
            }

            ResetLogitsOfEOS(batch, &logits, pastKeyValues, generationConfig);
            if (generationConfig.IsSimpleGreedy()) {
                TopK(logits, topk, 1);
                topk.ToDevice(DataDevice::CPU);
                for (int b = 0; b < batch; b++) {
                    int base = b;
                    lastRet.push_back((int) (((float *) topk.cpuData)[base * 2] + 1e-3));
                }
            } else if (generationConfig.top_k <= 50 && !generationConfig.output_logits) {
                if ((generationConfig.repeat_penalty - 1.0f) > 1e-9) {
                    int maxTokenSetSize = 0;
                    for (int b = 0; b < batch; b++) {
                        maxTokenSetSize = std::max(maxTokenSetSize, (int)lastTokens.units[b].tokenSet.size());
                    }
                    std::vector <float> penaltyData = std::vector <float> (batch * maxTokenSetSize, -100.0f);
                    std::vector <float> penaltyScaleData = std::vector <float> (batch, 1.0f);
                    for (int b = 0; b < batch; b++) {
                        int curId = 0;
                        for (int i : lastTokens.units[b].tokenSet) {
                            penaltyData[b * maxTokenSetSize + curId] = i;
                            curId++;
                        }
                        penaltyScaleData[b] = generationConfig.repeat_penalty;
                    }
                    Data penalty, penaltyScale;
                    penalty.CopyFrom(Data(DataType::FLOAT32, {batch, maxTokenSetSize}, penaltyData));
                    penaltyScale.CopyFrom(Data(DataType::FLOAT32, {batch}, penaltyScaleData));
                    RepeatPenalty(logits, penalty, penaltyScale);
                }

                Data topk;
                TopK(logits, topk, generationConfig.top_k);
                topk.ToDevice(DataDevice::CPU);
                for (int b = 0; b < batch; b++) {
                    lastRet.push_back(LLMSamplingOnly(topk, b, generationConfig));
                }
            } else {
                for (int b = 0; b < batch; b++) {
                    int base = b * logits.dims[1] + logits.dims[1] - 1;
                    lastRet.push_back(LLMSampling(logits, base, generationConfig, lastTokens.units[b]));
                }
            }
        }
        if (sinDataPtr != &sinData)
            delete sinDataPtr;
        if (cosDataPtr != &cosData)
            delete cosDataPtr;

        return lastRet;
    }

    std::vector <int> Qwen3Model::ForwardBatch(int batch,
                                               const Data &inputIds,
                                               const std::vector <Data*> &attentionMask,
                                               const std::vector <Data*> &positionIds,
                                               const std::vector <int> &seqLens,
                                               std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                                               const std::vector <GenerationConfig> &generationConfigs,
                                               const LastTokensManager &lastTokens,
                                               std::vector <std::vector <float>*> *retLogits) {
        int seqLen = inputIds.dims[1];

        Data hiddenStates;
        Data attenInput;
        Data q, k, v, qkv;
        Data attenWeights, curAttenOutput;
        Data attenLastOutput;
        Data w1, w2, w3;
        Data* sinDataPtr = &sinData;
        Data* cosDataPtr = &cosData;
        std::vector <Data> curContextLayer;
        curContextLayer.resize(batch);
        std::vector <Data> curKs, curVs, curQs;
        curKs.resize(batch);
        curVs.resize(batch);
        curQs.resize(batch);
        std::vector <Data*> pointersK, pointersV, pointersQ;
        pointersK.resize(batch);
        pointersV.resize(batch);
        pointersQ.resize(batch);
        std::vector <Data*> keys, values, qs, attns, masks, contexts;
        keys.resize(batch);
        values.resize(batch);
        qs.resize(batch);
        attns.resize(batch);
        masks.resize(batch);
        contexts.resize(batch);
        Data allPositionIds;

        bool all1 = true;
        for (int i = 0; i < batch; i++) {
            all1 &= (seqLens[i] == 1);
        }
        if (all1 && positionIds[0]->dataType == DataType::FLOAT32) {
            std::vector <float> vPositionIds;            
            for (int b = 0; b < batch; b++) {
                vPositionIds.push_back(((float*)positionIds[b]->cpuData)[0]);
            }
            allPositionIds.CopyFrom(Data(DataType::FLOAT32, {1, seqLen}, vPositionIds));
        } else {
            allPositionIds.CopyFrom(*(Data*)positionIds[0]);
            allPositionIds.Expansion({1, seqLen});
            for (int i = 1; i < batch; i++) {
                CatDirect(allPositionIds, *(Data*)positionIds[i], 1);
            }
        }

        Embedding(inputIds, this->weight["model.embed_tokens.weight"], hiddenStates);
        ToDataType(hiddenStates, this->dataType);

        int seqlen = hiddenStates.dims[1];
        for (int i = 0; i < block_cnt; i++) {
            ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".input_layernorm.weight"],
                    rms_norm_eps, attenInput);
            std::string qWeightName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.weight";
            std::string qBiasName = "model.layers." + std::to_string(i) + ".self_attn.q_proj.bias";
            std::string kWeightName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.weight";
            std::string kBiasName = "model.layers." + std::to_string(i) + ".self_attn.k_proj.bias";
            std::string vWeightName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.weight";
            std::string vBiasName = "model.layers." + std::to_string(i) + ".self_attn.v_proj.bias";
            std::string qkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.W_pack.weight";
            std::string oWeightName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.weight";
            std::string oBiasName = "model.layers." + std::to_string(i) + ".self_attn.o_proj.bias";
            std::string mergeQkvWeightName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.weight";
            std::string mergeQkvBiasName = "model.layers." + std::to_string(i) + ".self_attn.mergeqkv.bias";

            // 1.1 Get q, k, v
            int bsz = attenInput.dims[0], seqlen = attenInput.dims[1];
            if (weight.weight.find(mergeQkvWeightName) != weight.weight.end()
                && !YarnConfig() && CanRunMergeAttention()
                && true) {
                std::vector <Data*> keys, values, masks;
                for (int b = 0; b < batch; b++) {
                    keys.push_back(pastKeyValues[b * block_cnt + i].first);
                    values.push_back(pastKeyValues[b * block_cnt + i].second);
                    masks.push_back(attentionMask[b]);
                }
                MergeAttention (
                    attenInput, 
                    weight[mergeQkvWeightName], weight[mergeQkvBiasName], 
                    weight[oWeightName], weight[oBiasName],
                    true,
                    this->weight["model.layers." + std::to_string(i) + ".self_attn.q_norm.weight"],
                    this->weight["model.layers." + std::to_string(i) + ".self_attn.k_norm.weight"],
                    rms_norm_eps,
                    qkv, q, k, v, 
                    num_attention_heads, num_key_value_heads, head_dim, rotary_dim, 1.0 / sqrt(head_dim),
                    allPositionIds, *sinDataPtr, *cosDataPtr, 
                    keys, values, masks, attenLastOutput
                );
                AddTo(hiddenStates, attenLastOutput);
            } else {
                if (weight.weight.find(qkvWeightName) != weight.weight.end()) {
                    Linear(attenInput, weight[qkvWeightName], *GetEmptyData(), qkv);
                    int per = qkv.dims.back() / (num_attention_heads / num_key_value_heads + 2);
                    int qdim = per * (num_attention_heads / num_key_value_heads);
                    Split(qkv, -1, 0, qdim, q);
                    Split(qkv, -1, qdim, qdim + per, k);
                    Split(qkv, -1, qdim + per, qdim + per * 2, v);
                } else {
                    if (weight.weight.find(mergeQkvWeightName) != weight.weight.end()) {
                        Linear(attenInput, weight[mergeQkvWeightName], weight[mergeQkvBiasName], qkv);
                        int per = qkv.dims.back() / (num_attention_heads / num_key_value_heads + 2);
                        int qdim = per * (num_attention_heads / num_key_value_heads);

                        Split(qkv, -1, 0, qdim, q);
                        Split(qkv, -1, qdim, qdim + per, k);
                        Split(qkv, -1, qdim + per, qdim + per * 2, v);
                    } else {
                        Linear(attenInput, weight[qWeightName], weight[qBiasName], q);
                        Linear(attenInput, weight[kWeightName], weight[kBiasName], k);
                        Linear(attenInput, weight[vWeightName], weight[vBiasName], v);
                    }
                }

                q.Reshape({q.dims[0], q.dims[1], -1, head_dim});
                k.Reshape({k.dims[0], k.dims[1], -1, head_dim});
                v.Reshape({v.dims[0], v.dims[1], -1, head_dim});

                RMSNorm(q, this->weight["model.layers." + std::to_string(i) + ".self_attn.q_norm.weight"], rms_norm_eps, q);
                RMSNorm(k, this->weight["model.layers." + std::to_string(i) + ".self_attn.k_norm.weight"], rms_norm_eps, k);

                int cacheOuter = k.dims[2], cacheInner = k.dims[3];
                int targetSeqLength = 0;
                for (int b = 0; b < batch; b++) {
                        Data &pastKey = *pastKeyValues[b * block_cnt + i].first, &pastValue = *pastKeyValues[b * block_cnt + i].second;
                        if (GetKVCacheInCPU()) {
                            pastKey.lockInCPU = true;
                            pastValue.lockInCPU = true;
                        } else {
                            pastKey.ToDevice(k.dataDevice);
                            pastValue.ToDevice(k.dataDevice);
                        }
                        targetSeqLength = std::max(targetSeqLength, (pastKey.dims.size() > 2) ? pastKey.dims[1] + seqLens[b] : seqLens[b]);
                }

                if (targetSeqLength >= RopeReferenceLength() && RoPEType::DYMAMIC_NTK == rope_type) {
                        float scale = pow((rope_factor * targetSeqLength / RopeReferenceLength()) - (rope_factor - 1), rotary_dim / (rotary_dim - 2));
                        float newbase = rope_base * scale;
                        std::pair<std::vector<float>, std::vector<float>> &&pair = this->UpdateRotaryPosEmb(newbase, rope_factor, targetSeqLength);
                        sinDataPtr = new Data(DataType::FLOAT32, {(int)this->sin.size(), (int)this->sin[0].size()}, pair.first);
                        cosDataPtr = new Data(DataType::FLOAT32, {(int)this->cos.size(), (int)this->cos[0].size()}, pair.second);
                }

                for (int b = 0; b < batch; b++) {
                    Data &pastKey = *pastKeyValues[b * block_cnt + i].first, &pastValue = *pastKeyValues[b * block_cnt + i].second;
                    int curLen = seqLens[b];
                    
                    int unitLen = 64;
    #ifdef USE_CUDA
                    unitLen = 128;
    #endif
                    while ((pastKey.dims.size() == 0 &&
                            (pastKey.expansionDims.size() == 0 || curLen > pastKey.expansionDims[1]))
                        || (pastKey.dims.size() > 0 && pastKey.dims[1] + curLen > pastKey.expansionDims[1])) {
                        std::vector<int> newDims;
                        if (pastKey.Count(0) == 0 || pastKey.dims.size() == 0) {
                            newDims = std::vector<int> {cacheOuter, ((curLen - 1) / unitLen + 1) * unitLen, cacheInner};
                        } else {
                            newDims = pastKey.dims;
                            newDims[1] += ((curLen - 1) / unitLen + 1) * unitLen;
                        }
                        pastKey.Expansion(newDims);
                    }
                    while ((pastValue.dims.size() == 0 &&
                            (pastValue.expansionDims.size() == 0 || curLen > pastValue.expansionDims[1]))
                        || (pastValue.dims.size() > 0 && pastValue.dims[1] + curLen > pastValue.expansionDims[1])) {
                        std::vector<int> newDims;
                        if (pastValue.Count(0) == 0 || pastValue.dims.size() == 0) {
                            newDims = std::vector<int>{cacheOuter, ((curLen - 1) / unitLen + 1) * unitLen, cacheInner};
                        } else {
                            newDims = pastValue.dims;
                            newDims[1] += ((curLen - 1) / unitLen + 1) * unitLen;
                        }
                        pastValue.Expansion(newDims);
                    }
                }

                if (YarnConfig()) ApplyYarnRope(q, allPositionIds, *YarnConfig());
                else fastllm::LlamaRotatePosition2D(q, allPositionIds, *sinDataPtr, *cosDataPtr, rotary_dim);
                if (YarnConfig()) ApplyYarnRope(k, allPositionIds, *YarnConfig());
                else fastllm::LlamaRotatePosition2D(k, allPositionIds, *sinDataPtr, *cosDataPtr, rotary_dim);

                Data attenOutput = Data(this->dataType);
                int total = 0;

                if (false) {
                    
                } else {
                    if (all1 && batch > 1) {
                        q.Reshape({-1, q.dims[2], q.dims[3]});
                        k.Reshape({-1, k.dims[2], k.dims[3]});
                        v.Reshape({-1, v.dims[2], v.dims[3]});

                        std::vector <int> qdims = {q.dims[1], 1, q.dims[2]};
                        std::vector <uint64_t> qstrides = {(uint64_t)q.dims[2], (uint64_t)q.dims[2], 1};
                        std::vector <int> kdims = {k.dims[1], 1, k.dims[2]};
                        std::vector <uint64_t> kstrides = {(uint64_t)k.dims[2], (uint64_t)k.dims[2], 1};
                        std::vector <int> vdims = {v.dims[1], 1, v.dims[2]};
                        std::vector <uint64_t> vstrides = {(uint64_t)v.dims[2], (uint64_t)v.dims[2], 1};
                        for (int b = 0; b < batch; b++) {
                            curQs[b].dims = qdims;
                            curQs[b].strides = qstrides;
                            curQs[b].FakeFrom(q, b * q.strides[0] * q.unitSize);
                            curKs[b].dims = kdims;
                            curKs[b].strides = kstrides;
                            curKs[b].FakeFrom(k, b * k.strides[0] * k.unitSize);
                            curVs[b].dims = vdims;
                            curVs[b].strides = vstrides;
                            curVs[b].FakeFrom(v, b * v.strides[0] * v.unitSize);
                        }

                        total = batch;
                    } else {
                        PermuteSelf(q, {0, 2, 1, 3});
                        PermuteSelf(k, {0, 2, 1, 3});
                        PermuteSelf(v, {0, 2, 1, 3});

                        std::vector<int> qkvSize = {-1, seqlen, head_dim};
                        q.Reshape(qkvSize);
                        k.Reshape(qkvSize);
                        v.Reshape(qkvSize);

                        for (int b = 0; b < batch; b++) {
                            Split(k, 1, total, total + seqLens[b], curKs[b]);
                            Split(v, 1, total, total + seqLens[b], curVs[b]);
                            Split(q, 1, total, total + seqLens[b], curQs[b]);
                            total += seqLens[b];
                        }
                    }

                    for (int b = 0; b < batch; b++) {
                        keys[b] = (pastKeyValues[b * block_cnt + i].first);
                        values[b] = (pastKeyValues[b * block_cnt + i].second);
                        pointersK[b] = (&curKs[b]);
                        pointersV[b] = (&curVs[b]);
                    }
                    CatDirectBatch(keys, pointersK, 1);
                    CatDirectBatch(values, pointersV, 1);
                }

                if (all1 && batch > 1) {
                    attenOutput.ToDevice(q.dataDevice);
                    attenOutput.Resize({1, batch, embed_dim});
                    attenOutput.Allocate();
                    for (int b = 0; b < batch; b++) {
                        qs[b] = (&curQs[b]);
                        keys[b] = (pastKeyValues[b * block_cnt + i].first);
                        values[b] = (pastKeyValues[b * block_cnt + i].second);
                        masks[b] = attentionMask[b];
                        curContextLayer[b].FakeFrom(attenOutput, b * embed_dim * attenOutput.unitSize);
                        contexts[b] = (&curContextLayer[b]);
                    }
                    AttentionBatch(qs, keys, values, masks, contexts, qs[0]->dims[0] / values[0]->dims[0], 1.0 / scale_attn, 1);
                } else {
                    attenOutput.ToDevice(curQs[0].dataDevice);
                    attenOutput.Resize({1, total, embed_dim});
                    attenOutput.Allocate();
                    int curLen = 0;
                    for (int b = 0; b < batch; b++) {
                        auto &q = curQs[b], &k = curKs[b], &v = curVs[b];
                        Data &pastKey = *pastKeyValues[b * block_cnt + i].first, &pastValue = *pastKeyValues[b * block_cnt + i].second;
                        curAttenOutput.FakeFrom(attenOutput, curLen * embed_dim * attenOutput.unitSize);
                        curLen += seqLens[b];

                        // 1.2 Attention
                        if (attentionMask[b] == nullptr) {
                            Attention(q, pastKey, pastValue, *GetEmptyData(), curAttenOutput, q.dims[0] / pastKey.dims[0], 1.0 / sqrt(head_dim), 1);
                        } else {
                            Attention(q, pastKey, pastValue, *attentionMask[b], curAttenOutput, q.dims[0] / pastKey.dims[0], 1.0 / sqrt(head_dim), 1);
                        }
                        PermuteSelf(curAttenOutput, {1, 0, 2});
                    }
                }

                Linear(attenOutput, weight[oWeightName], weight[oBiasName], attenLastOutput);
                AddTo(hiddenStates, attenLastOutput);
            }

            // 2. mlp
            RMSNorm(hiddenStates, this->weight["model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"], rms_norm_eps, attenInput);

            std::string swigluWeightName = "model.layers." + std::to_string(i) + ".mlp.gateup_proj.weight";
            if (weight.weight.find(swigluWeightName) != weight.weight.end() && CanRunMLP()) {
                std::string downWeightName = "model.layers." + std::to_string(i) + ".mlp.down_proj.weight";
                MLP(attenInput, weight[swigluWeightName], *GetEmptyData(), weight[downWeightName], *GetEmptyData(), w1, w2, w3, k);
                AddTo(hiddenStates, k);
            } else {
                if (weight.weight.find(swigluWeightName) != weight.weight.end()) {
                    if (CanRunLinearEx(LinearExType::ExSwiglu)) {
                        LinearEx(attenInput, weight[swigluWeightName], *GetEmptyData(), w1, LinearExType::ExSwiglu);
                    } else {
                        Linear(attenInput, weight[swigluWeightName], *GetEmptyData(), w3);
                        Swiglu(w3, w1);
                    }
                } else {
                    if (CanRunLinearEx(LinearExType::ExSilu)) {
                        LinearEx(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"], *GetEmptyData(), w1, LinearExType::ExSilu);
                    } else {
                        Linear(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"], *GetEmptyData(), w1);
                        Silu(w1, w1);
                    }
                    Linear(attenInput, weight["model.layers." + std::to_string(i) + ".mlp.up_proj.weight"], *GetEmptyData(), w3);
                    MulTo(w1, w3);
                }

                Linear(w1, weight["model.layers." + std::to_string(i) + ".mlp.down_proj.weight"], *GetEmptyData(), w2);
                AddTo(hiddenStates, w2);
            }
        }

        for (int b = 0; b < batch; b++) {
            if (generationConfigs[b].top_k <= 1) {
                ((GenerationConfig*)&generationConfigs[b])->top_k = 5;
                ((GenerationConfig*)&generationConfigs[b])->top_p = 0.95;
                if (fabs(generationConfigs[b].temperature - 1.0f) < 1e-9) {
                    ((GenerationConfig*)&generationConfigs[b])->temperature = 0.6;
                }
            }
        }

        std::vector <int> lastRet;
        LLMSamplingBlock(
            this, &hiddenStates,
            &weight["model.norm.weight"], &weight["lm_head.weight"],
            rms_norm_eps, batch, all1, seqLens,
            pastKeyValues, generationConfigs, lastTokens,
            retLogits, lastRet
        );
        if (sinDataPtr != &sinData)
            delete sinDataPtr;
        if (cosDataPtr != &cosData)
            delete cosDataPtr;
        return lastRet;
    }

    bool Qwen3Model::NeedAttentionMask(int qlen, int klen) {
        if (((qlen == 1) || (qlen >= 1024))) {
            return false;
        }
        return true;
    }

    void Qwen3Model::FillLLMInputsBatch(std::vector<std::vector<float>> &inputTokens,
                                          const std::vector<std::map<std::string, int>> &params,
                                          fastllm::Data &inputIds, fastllm::Data &attentionMask,
                                          fastllm::Data &positionIds) {
        inputIds.ToDevice(DataDevice::CPU);
        attentionMask.ToDevice(DataDevice::CPU);
        positionIds.ToDevice(DataDevice::CPU);

        int batch = inputTokens.size();
        int index = params[0].find("index")->second;
        if (index == 0) {
            std::vector <int> seqLens;
            seqLens.resize(batch);
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                maxLen = std::max(maxLen, (int)inputTokens[i].size());
                seqLens[i] = (int)inputTokens[i].size();
            }

            std::vector <float> ids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vpids = std::vector <float> (batch * maxLen, 0);
            std::vector <float> vmask = std::vector <float> (batch * maxLen * maxLen, 0);
            for (int i = 0; i < batch; i++) {
                auto &tokens = inputTokens[i];
                int len = tokens.size(), base = maxLen - len;
                for (int j = 0; j < len; j++) {
                    ids[i * maxLen + base + j] = tokens[j];
                }
                for (int j = 0; j < len; j++) {
                    vpids[i * maxLen + base + j] = j;
                }

                std::fill(vmask.data() + i * maxLen * maxLen,
                        vmask.data() + i * maxLen * maxLen + (maxLen - len) * maxLen, 1.0);
                for (int j = maxLen - len; j < maxLen; j++) {
                    std::fill(vmask.data() + i * maxLen * maxLen + j * maxLen,
                            vmask.data() + i * maxLen * maxLen + j * maxLen + maxLen - len, 1.0);
                }
                for (int j = 0; j < len; j++) {
                    for (int k = j + 1; k < len; k++) {
                        vmask[i * maxLen * maxLen + (base + j) * maxLen + base + k] = 1;
                    }
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, ids));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen, maxLen}, vmask));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, maxLen}, vpids));
        } else {
            std::vector <float> pids = std::vector <float> (batch);
            std::vector <float> fret;
            for (int i = 0; i < batch; i++) {
                fret.push_back(inputTokens[i][0]);
            }
            int maxLen = 0;
            for (int i = 0; i < batch; i++) {
                int promptLen = params[i].find("promptLen")->second;
                maxLen = std::max(promptLen, maxLen);
                pids[i] = promptLen + index - 1;
            }
            maxLen += index;
            std::vector <float> vmasks = std::vector <float> (batch * maxLen, 0.0f);
            for (int i = 0; i < batch; i++) {
                int curLen = params[i].find("promptLen")->second + index;
                for (int j = 0; j < maxLen - curLen; j++) {
                    vmasks[i * maxLen + j] = 1.0f;
                }
            }

            inputIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, fret));
            attentionMask.CopyFrom(Data(DataType::FLOAT32, {batch, 1, maxLen}, vmasks));
            positionIds.CopyFrom(Data(DataType::FLOAT32, {batch, 1}, pids));
        }
    }

    std::string Qwen3Model::MakeInput(const std::string &history, int round, const std::string &input) {
        return (round == 0 ? pre_prompt : history) + user_role + input + bot_role;
    }

    std::string Qwen3Model::MakeHistory(const std::string &history, int round, const std::string &input, const std::string &output) {
        return (round == 0 ? pre_prompt : history) + user_role + input + bot_role + output + history_sep;
    }

    void Qwen3Model::Prepare() {
        if (this->weight.weight.find("lm_head.weight") == this->weight.weight.end()) {
            this->weight["lm_head.weight"] = Data();
            this->weight["lm_head.weight"].CopyFrom(this->weight["model.embed_tokens.weight"]);
            ToDataType(this->weight["lm_head.weight"], this->dataType);
        }
    }

    void Qwen3Model::WarmUp() {
        printf("Warmup...\n");
        Prepare();

        Data inputIds = Data(DataType::FLOAT32, {1, 1}, {1});
        Data attentionMask = Data(this->dataType, {1, 1}, {0});
        Data positionIds = Data(this->dataType, {1, 1}, {0, 0});

        std::vector <std::pair <Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->dataType),
                                                   Data(this->dataType)));
        }
        Forward(inputIds, attentionMask, positionIds, pastKeyValues);
        elementsInKVCachePerToken = (long long)block_cnt * 
            (pastKeyValues[0].first.dims[0] * pastKeyValues[0].first.dims[2] + 
             pastKeyValues[0].second.dims[0] * pastKeyValues[0].second.dims[2]);
        printf("finish.\n");
    }
}
