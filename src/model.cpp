#include "utils.h"
#include "json11.hpp"
#include "utils/streaming_load_budget.h"
#include "utils/layer_raw_prefetch.h"
#include "utils/load_stage_timing.h"
#include "utils/weight_merge_index.h"
#include "utils/weight_load_group_nodes.h"

namespace fastllm {
// 计时器的单一全局实例（见头文件注释）。
LoadStageTiming &GetLoadStageTiming() {
    static LoadStageTiming timing;
    return timing;
}
}  // namespace fastllm

#include "model.h"
#include "fastllm.h"
#include "weights/safetensors_source.h"
#include "weights/projection_quantization.h"
#include "weights/hy4_flash_experts.h"
#include "weights/row_concat.h"
#include "executor.h"
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif
#include <sstream>
#include <fstream>
#include <future>
#include <regex>
#include <iomanip>
#include <cstdlib>
#include <cmath>
#include <climits>
#include <algorithm>
#include <cctype>
#include <mutex>
#include <atomic>
#include <exception>
#include <unordered_map>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#include "chatglm.h"
#include "moss.h"
#include "llama.h"
#include "moe.h"
#include "qwen2.h"
#include "qwen3.h"
#include "qwen3_moe.h"
#include "hy_v3.h"
#include "hy4_flash.h"
#include "qwen3_next.h"
#include "qwen4_exp.h"
#include <filesystem>
#include "kimi_k3.h"
#include "qwen3_5.h"
#include "sensenova_loop.h"
#include "inkling2.h"
#include "clover.h"
#include "step3p5.h"
#include "laguna.h"
#include "minimax_m2.h"
#include "hunyuan.h"
#include "deepseekv2.h"
#include "deepseekv4.h"
#include "deepseekv41.h"
#include "dots3_note.h"
#include "naive_n05_flash.h"
#include "glm5_moe_dsa.h"
#include "glm5_next.h"
#include "qwen.h"
#include "glm.h"
#include "minicpm.h"
#include "minicpm3.h"
#include "internlm2.h"
#include "bert.h"
#include "xlmroberta.h"
#include "graphllm.h"
#include "gemma4.h"
#include "phi3.h"
#include "cogvlm.h"
#include "minimax.h"
#include "ernie4_5.h"
#include "ernie55.h"
#include "pangu_moe.h"
#include "glm4_moe.h"
#include "gpt_oss.h"

#include "gguf.h"
#include "ggufdirectmerge.h"
#include "basalt.h"

#ifdef USE_TFACC
#include "fastllm-tfacc.h"
#endif

#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {
#if defined(USE_NUMAS)
    void RegisterNumas(fastllm::Data *data, std::string weightType);
#endif
    extern BF16ToFP16Manager bf16tofp16;

    std::string ReadAllFile(const std::string &fileName) {
        std::ifstream t(fileName.c_str(), std::ios::in);
        if (!t.good()) {
            ErrorInFastLLM("Read error: can't find \"" + fileName + "\".");
        }

        std::string ret((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
        t.close();
        return ret;
    }

    void ConvertDataType(uint8_t *src, DataType srcDtype, uint8_t *dst, DataType dstDtype, uint64_t len) {
        if (srcDtype == dstDtype) {
            int unitSize = 4;
            if (dstDtype == DataType::FLOAT32) {
                unitSize = 4;
            } else if (dstDtype == DataType::FLOAT16 || dstDtype == DataType::BFLOAT16) {
                unitSize = 2;
            } else {
                ErrorInFastLLM("ConvertDataType Failed. (" + std::to_string(srcDtype) + " -> " + std::to_string(dstDtype) + ")");    
            }
            memcpy(dst, src, len * unitSize);
        } else if (srcDtype == DataType::FP8_E4M3 && dstDtype == DataType::FLOAT16) {
            ErrorInFastLLM("ConvertDataType Failed. (" + std::to_string(srcDtype) + " -> " + std::to_string(dstDtype) + ")");
        } else if (srcDtype == DataType::BFLOAT16 && dstDtype == DataType::FLOAT32) {
            uint16_t *u16dst = (uint16_t*)dst;
            uint16_t *u16src = (uint16_t*)src;
            for (size_t i = 0; i < len; i++) {
                u16dst[i * 2] = 0;
                u16dst[i * 2 + 1] = u16src[i];
            }
        } else if (srcDtype == DataType::BFLOAT16 && dstDtype == DataType::FLOAT16) {
            uint16_t *u16dst = (uint16_t*)dst;
            uint16_t *u16src = (uint16_t*)src;
            size_t overflowCount = 0;
            size_t underflowCount = 0;
            for (size_t i = 0; i < len; i++) {
                const uint16_t bits = u16src[i];
                const uint16_t mag = bits & 0x7FFFu;
                if (mag >= 0x4780u && mag < 0x7F80u) {
                    ++overflowCount;
                } else if (mag > 0u && mag < 0x3300u) {
                    ++underflowCount;
                }
                u16dst[i] = bf16tofp16.dict[bits];
            }
            if (overflowCount > 0) {
                std::fprintf(stderr,
                    "[Fastllm WARNING] BF16->FP16 conversion overflowed %zu/%zu elements (|x| >= 65520).\n",
                    overflowCount, len);
            } else if (underflowCount > 0) {
                static const bool warnUnderflow = []() {
                    const char *e = std::getenv("FASTLLM_BF16_UNDERFLOW_WARN");
                    return e && e[0] == '1';
                }();
                if (warnUnderflow) {
                    std::fprintf(stderr,
                        "[Fastllm WARNING] BF16->FP16 conversion flushed %zu/%zu subnormal elements (0 < |x| < 2^-25) to zero.\n",
                        underflowCount, len);
                }
            }
        } else if (srcDtype == DataType::FLOAT16 && dstDtype == DataType::FLOAT32) {
            float *fdst = (float*)dst;
            uint16_t *u16src = (uint16_t*)src;
            for (size_t i = 0; i < len; i++) {
                fdst[i] = half_to_float(u16src[i]);
            }
        } else {
            ErrorInFastLLM("ConvertDataType Failed. (" + std::to_string(srcDtype) + " -> " + std::to_string(dstDtype) + ")");
        }
    }

    void basellm::LoadFromFile(const std::string &fileName) {
        this->weight.LoadFromFile(fileName);
        this->InitParams();
    }

    void basellm::InitParams() {
        {
            std::lock_guard<std::mutex> lock(toolCallConstraintCacheMutex);
            toolCallConstraintCache.reset();
        }
        if (this->weight.dicts.find("bos_token_id") != this->weight.dicts.end()) {
            if (this->weight.dicts["bos_token_id"]!="None") {
                this->bos_token_id = atoi(this->weight.dicts["bos_token_id"].c_str());
            }
        }
        if (this->weight.dicts.find("eos_token_id") != this->weight.dicts.end()) {
            if (this->weight.dicts["eos_token_id"]!="None") {
                if (this->weight.dicts["eos_token_id"][0] == '[' && this->eos_token_ids.empty()) {
                    std::string error;
                    json11::Json ids = json11::Json::parse(this->weight.dicts["eos_token_id"], error);
                    for (auto &it : ids.array_items()) {
                        this->eos_token_ids.insert(it.int_value());
                    }
                } else {
                    this->eos_token_id = atoi(this->weight.dicts["eos_token_id"].c_str());
                }
            }
        } else if (this->weight.dicts.find("im_start_id") != this->weight.dicts.end()) {
            this->bos_token_id = atoi(this->weight.dicts["im_start_id"].c_str());
            this->eos_token_id = atoi(this->weight.dicts["im_end_id"].c_str());
        }
        if (this->weight.dicts.find("num_hidden_layers") != this->weight.dicts.end()) {
            block_cnt = atoi(this->weight.dicts["num_hidden_layers"].c_str());
        } else if (this->weight.dicts.find("num_layers") != this->weight.dicts.end()) {
            block_cnt = atoi(this->weight.dicts["num_layers"].c_str());
        } else if (this->weight.dicts.find("n_layer") != this->weight.dicts.end()) {
            block_cnt = atoi(this->weight.dicts["n_layer"].c_str());
        }
        if (this->weight.dicts.find("hidden_size") != this->weight.dicts.end()) {
            embed_dim = atoi(this->weight.dicts["hidden_size"].c_str());
        }
        if (this->weight.dicts.find("num_attention_heads") != this->weight.dicts.end()) {
            num_attention_heads = atoi(this->weight.dicts["num_attention_heads"].c_str());
        } else if (this->weight.dicts.find("n_head") != this->weight.dicts.end()) {
            num_attention_heads = atoi(this->weight.dicts["n_head"].c_str());
        }
        if (this->weight.dicts.find("pre_prompt") != this->weight.dicts.end()) {
            pre_prompt = this->weight.dicts["pre_prompt"];
        }
        if (this->weight.dicts.find("user_role") != this->weight.dicts.end()) {
            user_role = this->weight.dicts["user_role"];
        }
        if (this->weight.dicts.find("bot_role") != this->weight.dicts.end()) {
            bot_role = this->weight.dicts["bot_role"];
        }
        if (this->weight.dicts.find("history_sep") != this->weight.dicts.end()) {
            history_sep = this->weight.dicts["history_sep"];
        }
        if (this->weight.dicts.find("tokenizer_add_dummy_prefix") != this->weight.dicts.end()) {
            std::string value = this->weight.dicts["tokenizer_add_dummy_prefix"];
            transform(value.begin(), value.end(), value.begin(), ::tolower);
            std::istringstream iss(value);
            iss >> std::boolalpha >> this->weight.tokenizer.addDummyPrefix;
        }
        if (this->weight.dicts.find("tokenizer_remove_extra_whitespaces") != this->weight.dicts.end()) {
            std::string value = this->weight.dicts["tokenizer_remove_extra_whitespaces"];
            transform(value.begin(), value.end(), value.begin(), ::tolower);
            std::istringstream iss(value);
            iss >> std::boolalpha >> this->weight.tokenizer.removeExtraWhitespaces;
        }
        if (this->weight.dicts.find("tokenizer_byte_as_char") != this->weight.dicts.end()) {
            std::string value = this->weight.dicts["tokenizer_byte_as_char"];
            transform(value.begin(), value.end(), value.begin(), ::tolower);
            std::istringstream iss(value);
            iss >> std::boolalpha >> this->weight.tokenizer.byteAsChar;
        }
        if (this->weight.dicts.find("use_qk_norm") != this->weight.dicts.end()) {
            std::string value = this->weight.dicts["use_qk_norm"];
            transform(value.begin(), value.end(), value.begin(), ::tolower);
            std::istringstream iss(value);
            iss >> std::boolalpha >> this->use_qk_norm;
        }

#ifdef USE_SENTENCEPIECE
        if (this->weight.dicts.find("tokenizer_serialized") != this->weight.dicts.end()) {
            const std::string &hexString = this->weight.dicts["tokenizer_serialized"];
            if (hexString.length() % 2 != 0) {
                std::cerr << "warning: Invalid SentencePiece hex string.\n";
            } else {
                std::string decoded;
                for (unsigned int i = 0; i < hexString.length(); i += 2) {
                    decoded.push_back(std::stoi(hexString.substr(i, 2), nullptr, 16));
                }
                weight.tokenizer.spProcessor = std::make_unique<sentencepiece::SentencePieceProcessor>();
                weight.tokenizer.spProcessor->LoadFromSerializedProto(decoded);
            }
        }
#endif
        this->deviceMap = GetDeviceMap();
        this->moeDeviceMap = GetMoeDeviceMap();
        this->layeredMoeDeviceMap = GetLayeredMoeDeviceMap();
        this->moeDeviceLayers = GetMoeDeviceLayers();
        this->ngramDevice = GetNgramDevice();
    }

    void basellm::AddSpecialWeight(const std::string &weightName, const std::string &weightType, int layerId) {
        this->specialWeights[weightName] = weightType;
        this->specialWeightLayerIds[weightName] = layerId;
    }

    std::string basellm::SelectSpecialWeightDevice(const std::string &weightName,
                                                   int layerId) const {
        (void)weightName;
        return this->SelectMoeDeviceForLayer(layerId);
    }

    bool basellm::UseLayeredMoeDevice(int layerId) const {
        if (this->moeDeviceLayers < 0 || this->layeredMoeDeviceMap.empty() ||
            this->block_cnt <= 0 || layerId < 0) {
            return false;
        }
        if (this->moeDeviceLayers <= 0) {
            return false;
        }
        int layeredLayers = std::min(this->moeDeviceLayers, this->block_cnt);
        int firstLayer = this->block_cnt - layeredLayers;
        return layerId >= firstLayer && layerId < this->block_cnt;
    }

    std::string basellm::SelectMoeDeviceForLayer(int layerId) const {
        if (this->block_cnt <= 0) {
            if (!this->moeDeviceMap.empty()) {
                return SelectDeviceFromMap(this->moeDeviceMap, 1, 1);
            }
            return SelectDeviceFromMap(this->deviceMap, 1, 1);
        }

        if (this->UseLayeredMoeDevice(layerId)) {
            int layeredLayers = std::min(this->moeDeviceLayers, this->block_cnt);
            int firstLayer = this->block_cnt - layeredLayers;
            return SelectDeviceFromMap(this->layeredMoeDeviceMap, layerId - firstLayer + 1, layeredLayers);
        }

        const auto &frontMap = this->moeDeviceMap.empty() ? this->deviceMap : this->moeDeviceMap;
        int frontLayers = this->block_cnt;
        if (this->moeDeviceLayers >= 0) {
            int layeredLayers = std::min(std::max(this->moeDeviceLayers, 0), this->block_cnt);
            frontLayers = std::max(1, this->block_cnt - layeredLayers);
        }
        return SelectDeviceFromMap(frontMap, std::min(layerId + 1, frontLayers), frontLayers);
    }

    void basellm::ApplyMoeDeviceMapForLayer(int layerId) const {
        std::string selectedDevice = this->SelectMoeDeviceForLayer(layerId);
        if (selectedDevice.empty()) {
            return;
        }
        ((Executor*)GetExecutor())->SetFirstDevice(selectedDevice);
    }

    bool basellm::MoeCudaCacheRequested() const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        return FastllmCudaMoeCacheRequested();
#else
        return false;
#endif
    }

    bool basellm::PrepareMoeCudaCache(
            const std::vector<std::vector<Data *>> &layerWeights) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!FastllmCudaMoeCacheRequested() || layerWeights.empty()) {
            return false;
        }
        std::vector<FastllmCudaMoeCacheLayer> layers;
        layers.reserve(layerWeights.size());
        bool allNuma = true, allCpu = true;
        for (int layer = 0; layer < static_cast<int>(layerWeights.size()); ++layer) {
            const std::string device = SelectMoeDeviceForLayer(layer);
            // GPU-resident layers keep their own expert layout. Register only
            // host tables, including when the first layer resides on CUDA.
            const bool numa = device == "numa" || device.compare(0, 5, "numa:") == 0;
            if (device != "cpu" && !numa) continue;
            allNuma = allNuma && numa;
            allCpu = allCpu && !numa;
            const auto &weights = layerWeights[layer];
            layers.push_back({
                weights.data(),
                static_cast<int>(weights.size())});
        }
        if (layers.empty()) return false;
        std::function<void()> registerNumaWeights;
#ifdef USE_NUMAS
        if (allNuma) {
            registerNumaWeights = [this] { WarmupNumaMoeWeights(); };
        }
#endif
        return FastllmCudaPrepareMoeCacheWithBudgets(layers.data(), int(layers.size()),
            registerNumaWeights, false, {}, false, allCpu ? FastllmCompactHostWeights::BorrowImmutable
                                                          : FastllmCompactHostWeights::Snapshot);
#else
        (void)layerWeights;
        return false;
#endif
    }

    bool basellm::TryApplyMoeCudaCache(
            const Data &input, const Data &index, const Data &score,
            std::vector<Data *> &weights,
            const std::string &outputDevice, MoeGateType gateType) const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool cudaOutput = outputDevice == "cuda" ||
            outputDevice.compare(0, 5, "cuda:") == 0;
        if (cudaOutput && FastllmCudaCanRunMoeCacheSmallBatch(
                input, index, score, weights.data(),
                static_cast<int>(weights.size()), gateType)) {
            ((Executor*)GetExecutor())->SetFirstDevice(outputDevice);
            return true;
        }
#else
        (void)input;
        (void)index;
        (void)score;
        (void)weights;
        (void)outputDevice;
        (void)gateType;
#endif
        return false;
    }

    bool basellm::MoeCudaCacheAvailable(
            std::vector<Data *> &weights) const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        return FastllmCudaCanRunMoeCache(
            weights.data(), static_cast<int>(weights.size()));
#else
        (void)weights;
        return false;
#endif
    }

    void basellm::ReleaseMoeCudaCache(
            std::vector<std::vector<Data *>> &layerWeights) const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        for (auto &weights : layerWeights) {
            if (!weights.empty()) {
                FastllmCudaReleaseMoeCache(
                    weights.data(), static_cast<int>(weights.size()));
            }
        }
#else
        (void)layerWeights;
#endif
    }

    static bool DeviceNameMatchesType(const std::string &deviceName, const std::string &deviceType) {
        if (deviceName == deviceType) {
            return true;
        }
        return deviceName.size() > deviceType.size() &&
               deviceName.compare(0, deviceType.size(), deviceType) == 0 &&
               deviceName[deviceType.size()] == ':';
    }

#ifdef USE_CUDA
    static std::mutex multiCudaTpLoadSplitLock;

    static std::string TrimAndLower(const std::string &s) {
        int l = 0, r = (int)s.size();
        while (l < r && std::isspace((unsigned char)s[l])) {
            l++;
        }
        while (r > l && std::isspace((unsigned char)s[r - 1])) {
            r--;
        }
        std::string ret = s.substr(l, r - l);
        std::transform(ret.begin(), ret.end(), ret.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return ret;
    }

    static bool IsDisabledTpSpec(const std::string &spec) {
        return spec.empty() || spec == "false" || spec == "off" ||
               spec == "none" || spec == "disable";
    }

    static int ParseRoutedExpertIndex(const std::string &weightName) {
        const char *markers[] = {".ffn.experts.", ".moe.experts."};
        size_t pos = std::string::npos;
        size_t markerSize = 0;
        for (const char *marker : markers) {
            pos = weightName.find(marker);
            if (pos != std::string::npos) {
                markerSize = std::strlen(marker);
                break;
            }
        }
        if (pos == std::string::npos || markerSize == 0) {
            return -1;
        }
        pos += markerSize;
        size_t end = pos;
        while (end < weightName.size() && std::isdigit((unsigned char)weightName[end])) {
            end++;
        }
        if (end == pos || end >= weightName.size() || weightName[end] != '.') {
            return -1;
        }
        return std::atoi(weightName.substr(pos, end - pos).c_str());
    }

    static bool IsThreadTensorParallelLoadEnabled() {
        const char *envNames[] = {
            "FASTLLM_TP",
            "FASTLLM_QWEN3_MOE_TP",
            "FASTLLM_QWEN3_THREAD_TP",
            "FASTLLM_STEP3P5_TP"
        };
        for (auto envName : envNames) {
            const char *env = std::getenv(envName);
            if (env != nullptr && !IsDisabledTpSpec(TrimAndLower(env))) {
                return true;
            }
        }
        return false;
    }

    static bool HasExplicitRatiosForAllDevices(const std::vector<int> &devices,
                                               const std::map<int, int> &ratios) {
        if (devices.empty() || ratios.empty()) {
            return false;
        }
        for (int device : devices) {
            if (ratios.find(device) == ratios.end()) {
                return false;
            }
        }
        return true;
    }

    static bool SplitSpecialWeightToCudaTpDevices(const basellm *model,
                                                  const std::string &weightName,
                                                  Data &data,
                                                  const std::vector<int> &deviceIds,
                                                  std::map<int, int> &ratios,
                                                  bool selectedMultiCuda) {
        // Routed EP placement is independent of attention TP. In PP+EP the
        // attention map contains single CUDA stages, while routed weights use
        // multicuda; place those experts on their owner during loading instead
        // of accumulating the whole model on the first EP device.
        const bool v41RoutedEp = selectedMultiCuda && model->model_type == "deepseek_v41" &&
            ParseRoutedExpertIndex(weightName) >= 0;
        if ((model->model_type != "qwen3_moe" &&
             model->model_type != "hy_v3" &&
             model->model_type != "step3p5" &&
             model->model_type != "laguna" &&
             model->model_type != "minimax_m2" &&
             model->model_type != "naive_n05_flash" &&
             model->model_type != "deepseek_v4" &&
             model->model_type != "deepseek_v41" &&
             model->model_struct != "qwen3_5") ||
            (!IsThreadTensorParallelLoadEnabled() && !v41RoutedEp) || deviceIds.size() <= 1 ||
            data.isDiskWeight || data.dims.size() != 2 ||
            (data.cpuData == nullptr && data.cudaData == nullptr && data.numasData.empty())) {
            return false;
        }
        // V4.1's shared expert is replicated in the original implementation.
        // Splitting its down projection rounds partial sums to BF16 before
        // the collective, which is not equivalent to one complete GEMM.
        if (model->model_type == "deepseek_v41" &&
            weightName.find(".ffn.shared_experts.") != std::string::npos) {
            return false;
        }
        auto typeIt = model->specialWeights.find(weightName);
        if (typeIt == model->specialWeights.end()) {
            return false;
        }

        std::vector<int> devices = deviceIds;
        Data emptyBias;
        bool explicitDeviceRatios = HasExplicitRatiosForAllDevices(devices, ratios);
        std::lock_guard<std::mutex> guard(multiCudaTpLoadSplitLock);
        if (typeIt->second == "mimoEp8Expert") {
            const auto *mimo = dynamic_cast<const NaiveN05FlashModel *>(model);
            const std::string marker = ".mlp.experts.";
            const auto start = weightName.find(marker);
            AssertInFastLLM(mimo && start != std::string::npos, "Invalid MiMo EP expert name.");
            // Actual dtype/shape is validated as a group before packing.
            // Unsupported formats can be resharded through the legacy path.
            if (mimo->UsesPackedMoeSource()) data.directMemory = true;
            const int expert = std::stoi(weightName.substr(start + marker.size()));
            return PlaceMultiCudaWeightOnDevice(data, devices, mimo->Ep8ExpertDevice(expert, devices));
        }
        // DeepSeek-V4.1 继承 DeepSeekV4Model，注意力权重的切分单位（o_groups 对齐）
        // 与 V4 完全一致，直接复用同一套 split unit。
        const DeepSeekV4Model *deepseekV4 =
            (model->model_type == "deepseek_v4" ||
             model->model_type == "deepseek_v41") ?
                dynamic_cast<const DeepSeekV4Model*>(model) : nullptr;
        if (deepseekV4 != nullptr) {
            if (weightName.find(".attn.wq_b.weight") !=
                std::string::npos) {
                data.tpSplitUnit =
                    deepseekV4->GetTensorParallelAttentionSplitUnit();
            } else if (weightName.find(".attn.wo_a.weight") !=
                           std::string::npos ||
                       weightName.find(".attn.wo_b.weight") !=
                           std::string::npos) {
                data.tpSplitUnit =
                    deepseekV4->GetTensorParallelOutputGroupSplitUnit();
            }
        }
        int routedExpert = ParseRoutedExpertIndex(weightName);
        if (model->model_type == "laguna" && routedExpert >= 0 &&
            model->num_experts > 0) {
            int totalRatio = 0;
            for (int device : devices) {
                auto ratioIt = ratios.find(device);
                totalRatio += ratioIt == ratios.end()
                    ? 1 : std::max(1, ratioIt->second);
            }
            int accumulatedRatio = 0;
            int expertStart = 0;
            for (int i = 0; i < (int)devices.size(); i++) {
                auto ratioIt = ratios.find(devices[i]);
                accumulatedRatio += ratioIt == ratios.end()
                    ? 1 : std::max(1, ratioIt->second);
                int expertEnd = i + 1 == (int)devices.size()
                    ? model->num_experts
                    : (int)((long long)model->num_experts *
                            accumulatedRatio / totalRatio);
                if (routedExpert >= expertStart && routedExpert < expertEnd) {
                    // These source tensors are consumed layer-by-layer into a
                    // local fused MoE tensor before the first ForwardGPU call.
                    // On four Blackwell GPUs, keeping every 3 MiB down-proj in
                    // an individual cudaMalloc rounds it to a 4 MiB allocation
                    // and wastes about 3 GiB per rank across 47 x 64 experts.
                    // Pack TP=4 sources into weight slabs; once a layer is
                    // fused all of its source blocks retire together.  Keep the
                    // established direct-allocation path for other TP sizes.
                    data.directMemory = devices.size() != 4;
                    return PlaceMultiCudaWeightOnDevice(
                        data, devices, devices[i]);
                }
                expertStart = expertEnd;
            }
            return false;
        }
        // Qwen3.5 AWQ routed experts are repacked once into a consolidated
        // grouped-Marlin layout. Keep their TP shards out of the mixed
        // model-weight slab so that dropping the compact representation
        // actually returns its memory instead of leaving slab holes.
        // Embedded DeepSeek-V4 DSpark runs in no-EP mode: shard every expert's
        // intermediate dimension across the TP devices.  Ordinary DeepSeek-V4
        // execution keeps the established round-robin expert placement.
        const bool deepSeekV4TensorParallelExperts =
            deepseekV4 != nullptr &&
            deepseekV4->UseTensorParallelRoutedExperts();
        bool directLocalMemory =
            model->model_struct == "qwen3_5" &&
            weightName.find(".mlp.experts.") != std::string::npos &&
            data.dataType == DataType::INT4_GROUP;
        if (const auto *naive = dynamic_cast<const NaiveN05FlashModel *>(model))
            data.cudaRepackSource = naive->UsesPackedMoeSource() &&
                weightName.find(".mlp.experts.") != std::string::npos;
        if ((model->model_type == "deepseek_v4" ||
             model->model_type == "deepseek_v41") && routedExpert >= 0 &&
            !deepSeekV4TensorParallelExperts) {
            constexpr int ownerOffset = 0;
            int ownerCount = (int)devices.size();
            if (ownerCount <= 0) {
                return false;
            }
            int owner = devices[ownerOffset + routedExpert % ownerCount];
            return PlaceMultiCudaWeightOnDevice(data, devices, owner);
        }
        if (typeIt->second == "linearSwiglu") {
            data.tpLinearType = TP_LINEAR_ROW;
            data.tpPackType = TP_PACK_GATEUP;
            DivisionScheme scheme = BuildMultiCudaRowSplitScheme(data, devices, ratios);
            return SplitMultiCudaWeight(
                data, emptyBias, devices, scheme, 0, explicitDeviceRatios,
                directLocalMemory);
        }
        if (typeIt->second == "linearRow") {
            data.tpLinearType = TP_LINEAR_ROW;
            DivisionScheme scheme = BuildMultiCudaRowSplitScheme(data, devices, ratios);
            return SplitMultiCudaWeight(
                data, emptyBias, devices, scheme, 0, explicitDeviceRatios,
                directLocalMemory);
        }
        if (typeIt->second == "linearColumn") {
            data.tpLinearType = TP_LINEAR_COLUMN;
            DivisionScheme scheme = BuildMultiCudaColumnSplitScheme(data, devices, ratios);
            return SplitMultiCudaWeight(
                data, emptyBias, devices, scheme, 1, explicitDeviceRatios,
                directLocalMemory);
        }
        return false;
    }
#endif

    static std::string GetSpecialWeightSelectedDevice(const basellm *model, const std::string &weightName) {
        if (model->specialWeights.find(weightName) == model->specialWeights.end()) {
            return "";
        }
        if (model->moeDeviceMap.empty() &&
            (model->moeDeviceLayers < 0 || model->layeredMoeDeviceMap.empty())) {
            return "";
        }
        auto layerIt = model->specialWeightLayerIds.find(weightName);
        if (layerIt == model->specialWeightLayerIds.end() || layerIt->second < 0) {
            return "";
        }
        return model->SelectSpecialWeightDevice(weightName, layerIt->second);
    }

    static int GetMoeWeightLayerId(const std::string &weightName) {
        // Auxiliary stacks such as mtp.layers use their own layer numbering.
        // Only infer main-decoder paths when no explicit merge metadata exists.
        size_t begin = std::string::npos;
        const std::string modelMarker = "model.layers.";
        size_t modelMarkerPos = weightName.find(modelMarker);
        if (modelMarkerPos != std::string::npos &&
            (modelMarkerPos == 0 || weightName[modelMarkerPos - 1] == '.')) {
            begin = modelMarkerPos + modelMarker.size();
        } else if (weightName.rfind("layers.", 0) == 0) {
            begin = strlen("layers.");
        }
        if (begin == std::string::npos) {
            return -1;
        }

        size_t end = begin;
        while (end < weightName.size() &&
               std::isdigit((unsigned char)weightName[end])) {
            end++;
        }
        if (end == begin || end >= weightName.size() ||
            weightName[end] != '.') {
            return -1;
        }
        return std::atoi(weightName.substr(begin, end - begin).c_str());
    }

    static std::string GetMoeWeightSelectedDevice(const basellm *model, const std::string &weightName,
                                                 const WeightMergeIndex &mergeIndex) {
        if (model == nullptr) {
            return "";
        }
        std::string selectedDevice = GetSpecialWeightSelectedDevice(model, weightName);
        if (!selectedDevice.empty()) {
            return selectedDevice;
        }
        if (model->moeLinears.find(weightName) == model->moeLinears.end()) {
            return "";
        }
        for (size_t ruleId : FindWeightMergeRules(mergeIndex, weightName)) {
            const auto &mergeRule = model->weightMergeRules[ruleId];
            for (auto &rule : mergeRule.rules) {
                if (std::find(rule.inputs.begin(), rule.inputs.end(), weightName) == rule.inputs.end()) {
                    continue;
                }
                selectedDevice = GetSpecialWeightSelectedDevice(model, rule.output);
                if (!selectedDevice.empty()) {
                    return selectedDevice;
                }
            }
        }
        if (!model->moeDeviceMap.empty() ||
            (model->moeDeviceLayers >= 0 &&
             !model->layeredMoeDeviceMap.empty())) {
            int layerId = GetMoeWeightLayerId(weightName);
            if (layerId >= 0) {
                // Unregistered inputs still follow the model's placement
                // policy, including CUDA shared experts in disk MoE mode.
                return model->SelectSpecialWeightDevice(weightName, layerId);
            }
        }
        return "";
    }

    void basellm::WarmupNumaMoeWeights(bool includeCpu) {
#if defined(USE_NUMAS)
        std::vector<std::pair<Data*, std::string>> pending, pendingCpu;
        uint64_t totalBytes = 0;
        int moeSpecialCount = 0;
        int numaSelectedCount = 0;
        int foundWeightCount = 0;
        int alreadyRegisteredCount = 0;

        std::set<std::string> moeSpecialWeightNames = this->moeLinears;
        for (const auto &mergeRule : this->weightMergeRules) {
            for (const auto &rule : mergeRule.rules) {
                for (const auto &input : rule.inputs) {
                    if (this->moeLinears.find(input) != this->moeLinears.end()) {
                        moeSpecialWeightNames.insert(rule.output);
                        break;
                    }
                }
            }
        }

        for (const auto &specialWeight : this->specialWeights) {
            const std::string &weightName = specialWeight.first;
            if (moeSpecialWeightNames.find(weightName) == moeSpecialWeightNames.end()) {
                continue;
            }
            moeSpecialCount++;
            auto layerIt = this->specialWeightLayerIds.find(weightName);
            if (layerIt == this->specialWeightLayerIds.end() || layerIt->second < 0) continue;
            const auto selected = this->SelectSpecialWeightDevice(weightName, layerIt->second);
            const bool unbound = includeCpu && selected == "cpu";
            if (!unbound && !DeviceNameMatchesType(selected, "numa")) continue;
            numaSelectedCount++;
            auto weightIt = this->weight.weight.find(weightName);
            if (weightIt == this->weight.weight.end()) {
                continue;
            }
            foundWeightCount++;
            Data &data = weightIt->second;
            if (!data.numasData.empty()) {
                alreadyRegisteredCount++;
                continue;
            }
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (IsMoeExchangeWeight(&data)) continue;
#endif
            AssertInFastLLM(
                !data.isDiskWeight && data.cpuData != nullptr && data.dims.size() == 2,
                "AutoWarmup can't register NUMA MoE weight: " + weightName + "\n");
            (unbound ? pendingCpu : pending).push_back({&data, specialWeight.second});
            totalBytes += data.GetBytes();
        }

        if (std::getenv("FASTLLM_PROFILE_NUMAS_MOE") != nullptr) {
            printf("[fastllm-profile-numas-moe] warmup_scan special=%zu moe_special=%d numa_selected=%d found=%d already_registered=%d pending=%zu\n",
                   this->specialWeights.size(), moeSpecialCount, numaSelectedCount,
                   foundWeightCount, alreadyRegisteredCount, pending.size());
            fflush(stdout);
        }

#if defined(__linux__) && defined(__GLIBC__)
        // Return freed source-weight pages even on the post-forward warmup
        // pass, when every NUMA weight is already registered. This keeps
        // allocator-retained pages out of steady-state RSS without trimming
        // during inference.
        if (!pending.empty() || alreadyRegisteredCount > 0) {
            malloc_trim(0);
        }
#endif
        if (!pendingCpu.empty()) {
            printf("[Fastllm] AutoWarmup host MoE: registering %zu CPU expert weights (unbound, shared compute/cache).\n",
                   pendingCpu.size());
            fflush(stdout);
            RegisterHostMoeWeightBatch(pendingCpu, true);
        }
        if (pending.empty()) return;

        printf("[Fastllm] AutoWarmup NUMA MoE: registering %zu expert weights (%.2f GiB).\n",
               pending.size(), totalBytes / 1024.0 / 1024.0 / 1024.0);
        fflush(stdout);
        int lastProgress = -1;
        HostMoePlacementScope placement(false);
        RegisterNumasMoeWeightBatch(pending, [&](size_t completed) {
            int progress = (int)(completed * 100 / pending.size());
            if (progress != lastProgress) {
                printf("\r[Fastllm] AutoWarmup NUMA MoE: %d%%", progress);
                fflush(stdout);
                lastProgress = progress;
            }
        });
#if defined(__linux__) && defined(__GLIBC__)
        malloc_trim(0);
#endif
        printf("\n[Fastllm] AutoWarmup NUMA MoE: all expert weights registered.\n");
        fflush(stdout);
#endif
    }

    bool basellm::ShouldRegisterSpecialWeightForDeviceType(const std::string &weightName, const std::string &deviceType) const {
        return this->ShouldRegisterSpecialWeightForDeviceTypes(weightName, {deviceType});
    }

    bool basellm::ShouldRegisterSpecialWeightForDeviceTypes(const std::string &weightName, const std::vector<std::string> &deviceTypes) const {
        if (!GetFastllmEnv().activateNuma || this->specialWeights.find(weightName) == this->specialWeights.end()) {
            return false;
        }
        if (this->ShouldDelaySpecialWeightNumaRegistration(weightName)) {
            for (const std::string &deviceType : deviceTypes) {
                if (deviceType == "numa" ||
                    deviceType.compare(0, 5, "numa:") == 0) {
                    return false;
                }
            }
        }
        std::string selectedDevice = GetSpecialWeightSelectedDevice(this, weightName);
        if (selectedDevice.empty()) {
            return true;
        }
        for (auto &deviceType : deviceTypes) {
            if (DeviceNameMatchesType(selectedDevice, deviceType)) {
                return true;
            }
        }
        return false;
    }

    bool basellm::MoveSpecialWeightToCudaIfNeeded(const std::string &weightName, Data &data) const {
        if (this->ShouldDelaySpecialWeightCudaMove(weightName)) {
            return false;
        }
        std::string selectedDevice = GetSpecialWeightSelectedDevice(this, weightName);
        bool selectedCuda = DeviceNameMatchesType(selectedDevice, "cuda");
        bool selectedMultiCuda = DeviceNameMatchesType(selectedDevice, "multicuda");
        if (!selectedCuda && !selectedMultiCuda) {
            return false;
        }
#ifdef USE_CUDA
        if (data.isDiskWeight || (data.dataDevice == DataDevice::CPU && data.cpuData == nullptr && data.numasData.empty())) {
            return false;
        }
        std::map <int, int> ratios;
        std::vector <int> deviceIds = ParseDeviceIds(selectedDevice,
            selectedMultiCuda ? "multicuda" : "cuda", ratios);
#ifndef USE_ROCM
        if (selectedCuda && deviceIds.size() <= 1) {
            FastllmCudaPackSm70Nvfp4Expert(data, model_type, weightName,
                deviceIds.empty() ? FastllmCudaGetDevice() : deviceIds.front());
        }
#endif
        if (data.dataType == DataType::NVFP4_BLOCK_16_E4M3) {
            std::vector<int> capabilityDeviceIds = deviceIds;
            if (capabilityDeviceIds.empty()) {
                if (selectedMultiCuda) {
                    const int deviceCount = FastllmCudaGetDeviceCount();
                    for (int deviceId = 0; deviceId < deviceCount;
                         deviceId++) {
                        capabilityDeviceIds.push_back(deviceId);
                    }
                } else {
                    capabilityDeviceIds.push_back(FastllmCudaGetDevice());
                }
            }
            bool groupedLayoutSupported = !capabilityDeviceIds.empty();
            for (int deviceId : capabilityDeviceIds) {
                groupedLayoutSupported = groupedLayoutSupported &&
                    deviceId >= 0 &&
                    FastllmCudaNVFP4E4M3GroupedMoeSupported(deviceId);
            }
            if (!groupedLayoutSupported) {
                // The compact planar checkpoint layout is consumed directly
                // only by grouped Marlin (SM80+ with sufficient dynamic
                // shared memory).  Expand it losslessly to FastLLM's standard
                // block-16 layout before moving the weight so every CUDA
                // architecture supported by the build retains the ordinary
                // NVFP4 linear/MoE fallbacks.
                ConvertCompactE4M3NVFP4ToBlock16(data);
            }
        }
        if (SplitSpecialWeightToCudaTpDevices(this, weightName, data, deviceIds, ratios, selectedMultiCuda)) {
            return true;
        }
        if (deviceIds.size() > 1) {
            deviceIds = {deviceIds[0]};
        }
        if (data.dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
            data.dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
            (selectedCuda && this->model_type == "deepseek_v41" &&
             data.dataType == DataType::NVFP4 &&
             weightName.find(".experts.") != std::string::npos)) {
            // Marlin replaces this source allocation with its consolidated
            // layout during warmup, so it must be independently releasable.
            // This also applies to each local stage of V4.1 CUDA PP; keeping
            // compact MXFP4 in a weight slab would retain both layouts.
            data.directMemory = true;
        }
        data.ToDevice(DataDevice::CUDA, deviceIds);
        return true;
#else
        return false;
#endif
    }

    void basellm::MaterializeDeferredWeights() {
        std::lock_guard<std::mutex> lock(deferredDenseWeightsMutex);
        const size_t total = deferredDenseWeights.size();
        uint64_t bytes = 0;
        for (auto it = deferredDenseWeights.begin(); it != deferredDenseWeights.end();) {
            const auto &part = it->second.file;
            const DataType loadType = it->second.loadType;
            auto &tensor = weight.weight.at(it->first);
            const auto count = tensor.Count(0);
            if (part.bytes != count * (part.sourceDataType == FLOAT32 ? 4 : 2))
                throw std::runtime_error("Invalid deferred safetensors range: " + it->first);
            std::ifstream file(part.fileName, std::ios::binary);
            std::vector<uint8_t> raw(part.bytes);
            if (!file.seekg(part.fileOffset) || !file.read((char *)raw.data(), raw.size()))
                throw std::runtime_error("Cannot read " + it->first + " from " + part.fileName);
            if (loadType == FP8_E4M3 || loadType == NVFP4_BLOCK_16) {
                LoadQuantizedProjection(tensor, loadType, part.sourceDataType,
                                        reinterpret_cast<const uint16_t *>(raw.data()));
            } else {
                if (part.sourceDataType != loadType) {
                    std::vector<uint8_t> converted(count * (loadType == FLOAT32 ? 4 : 2));
                    ConvertDataType(raw.data(), part.sourceDataType, converted.data(), loadType, count);
                    raw.swap(converted);
                }
                tensor.CreateFromOriData(WeightType::AUTO, loadType, raw.data(), nullptr, nullptr, -1);
            }
            bytes += part.bytes;
            it = deferredDenseWeights.erase(it);
        }
        if (total) printf("[Fastllm] Loaded %zu deferred tensors (%.1f MiB).\n", total, bytes / 1048576.0);
    }

    void basellm::SaveLowBitModel(const std::string &fileName, int bit) {
        MaterializeDeferredWeights();
        this->weight.SaveLowBitModel(fileName, bit);
    }

    void basellm::SaveModel(const std::string &fileName) {
        if (this->weight.tokenizer.chatTemplate.empty()) {
            if (this->weight.dicts.find("pre_prompt") == this->weight.dicts.end())
                this->weight.dicts["pre_prompt"] = pre_prompt;
            if (this->weight.dicts.find("user_role") == this->weight.dicts.end())
                this->weight.dicts["user_role"] = user_role;
            if (this->weight.dicts.find("bot_role") == this->weight.dicts.end())
                this->weight.dicts["bot_role"] = bot_role;
            if (this->weight.dicts.find("history_sep") == this->weight.dicts.end())
                this->weight.dicts["history_sep"] = history_sep;
        }
        MaterializeDeferredWeights();
        this->weight.SaveLowBitModel(fileName, 0);
    }

    fastllm::basellm *CreateModelWithType(const std::string &modelType) {
        basellm *model = nullptr;
        if (modelType == "chatglm") {
            model = (basellm*)(new ChatGLMModel());
        } else if (modelType == "moss") {
            model = (basellm*)(new MOSSModel());
            model->weight.tokenizer.type = Tokenizer::TokenizerType::BPE;
            model->eos_token_id = 106068;
        } else if (modelType == "baichuan") {
            model = (basellm*)(new LlamaModel());
            model->model_type = "baichuan";
            model->pre_prompt = "";
            model->user_role = "<human>:";
            model->bot_role = "\n<bot>:";
            model->history_sep = "\n";
            model->weight.tokenizer.type = Tokenizer::TokenizerType::BPE;
        } else if (modelType == "internlm" || modelType == "internlm3") {
            model = new LlamaModel();
            model->model_type = "internlm";
        } else if (modelType == "internlm2") {
            model = new Internlm2Model();
            model->model_type = "internlm";
        } else if (modelType == "llama") {
            model = (basellm*)(new LlamaModel());
        } else if (modelType == "moe" || modelType == "qwen2_moe") {
            model = (basellm*)(new MoeModel());
        } else if (modelType == "qwen3_moe") {
            model = (basellm*)(new Qwen3MOEModel());
        } else if (modelType == "hy_v4_flash") {
            model = new Hy4FlashModel();
        } else if (modelType == "hy_v3" || modelType == "HYV3ForCausalLM") {
            model = (basellm*)(new HyV3Model());
            model->model_type = "hy_v3";
        } else if (modelType == "minimax_m2") {
            model = (basellm*)(new MinimaxM2Model());
        } else if (modelType == "qwen3_next") {
            model = (basellm*)(new Qwen3NextModel());
        } else if (modelType == "qwen4_exp" || modelType == "qwen4_exp_text" ||
                   modelType == "qwen4_moe" || modelType == "qwen4_moe_text" ||
                   modelType == "qwen3_8_flash_next" ||
                   modelType == "qwen3_8_flash_next_text") {
            model = (basellm*)(new Qwen4ExpModel());
        } else if (modelType == "kimi_k3") {
            model = (basellm*)(new KimiK3Model());
        } else if (modelType == "glm_moe_dsa") {
            model = (basellm*)(new Glm5MoeDsaModel());
            model->model_type = "glm_moe_dsa";
        } else if (modelType == "glm5_next" ||
                   modelType == "glm5_next_text") {
            model = (basellm*)(new Glm5NextModel());
        } else if (modelType == "deepseek_v2" || modelType == "deepseek_v3" || modelType == "kimi_k2" ||
                   modelType == "deepseek_v32") {
            model = (basellm*)(new DeepSeekV2Model());
            model->model_type = modelType;
        } else if (modelType == "deepseek_v4") {
            model = (basellm*)(new DeepSeekV4Model());
        } else if (modelType == "deepseek_v41" || modelType == "deepseek_v41_text") {
            model = (basellm*)(new DeepSeekV41Model());
            model->model_type = modelType;
        } else if (modelType == "naive_n05_flash" || modelType == "mimo_v2" ||
                   modelType == "MiMoV2ForCausalLM" || modelType == "MiMoV2DSAForCausalLM") {
            // MiMo-V2 DSA uses the same split QKV, sparse indexer and MoE
            // layout. Keep the runtime family so TP/cache dispatch is shared;
            // InitParams validates the original checkpoint configuration.
            model = new NaiveN05FlashModel();
        } else if (modelType == "dots3_note") {
            model = (basellm*)(new Dots3NoteModel());
        } else if (modelType == "qwen2") {
            model = (basellm*)(new Qwen2Model());
            model->model_type = "qwen2";
        } else if (modelType == "qwen3") {
            model = new Qwen3Model();
            model->model_type = "qwen3";
        } else if (modelType == "inkling2_loop") {
            model = new Inkling2Model();
        } else if (modelType == "sensenova_loop") {
            model = new SenseNovaLoopModel();
        } else if (modelType == "qwen3_5" || modelType == "qwen3_5_moe" || modelType == "qwen3_5_moe_text") {
            model = new Qwen3_5Model();
            model->model_type = modelType;
        } else if (modelType == "clover_moe") {
            model = new CloverModel();
        } else if (modelType == "step3p5" || modelType == "step3p7") {
            model = new Step3p5Model();
            model->model_type = "step3p5";
        } else if (modelType == "laguna") {
            model = new LagunaModel();
        } else if (modelType == "phi3") {
            model = new Phi3Model();
            model->model_type = "phi3";
        } else if (modelType=="minicpm") {
            model = new MiniCpmModel();
        } else if (modelType == "qwen") {
            model = (basellm *) (new QWenModel());
            model->weight.tokenizer.type = Tokenizer::TokenizerType::QWEN;
        } else if (modelType == "glm") {
            model = (basellm*)(new GLMModel());
        } else if (modelType == "bert") {
            model = (basellm*)(new BertModel());
        } else if (modelType == "xlm-roberta") {
            model = (basellm*)(new XlmRobertaModel());
        } else if (modelType == "cogvlm" || modelType == "CogVLMForCausalLM") {
            model = (basellm*)(new CogvlmModel());
        } else if (modelType == "minimax_m1" || modelType == "minimax_text_01") {
            model = (basellm*)(new MinimaxModel());
        } else if (modelType == "minimax_m2") {
            model = (basellm*)(new MinimaxM2Model());
        } else if (modelType == "hunyuan" || modelType == "hunyuan_v1_dense" || modelType == "hunyuan_v1_moe") {
            model = (basellm*)(new HunyuanModel());
        } else if (modelType == "ernie5_5_moe" || modelType == "Ernie5_5_MoeForCausalLM") {
            model = new Ernie55Model();
        } else if (modelType == "ernie4_5_moe" || modelType == "ernie4_5") {
            model = (basellm*)(new Ernie4_5Model());
        } else if (modelType == "PanguProMoE") {
            model = (basellm*)(new PanguMOEModel());
        } else if (modelType == "glm4_moe") {
            model = (basellm*)(new Glm4MOEModel());
        } else if (modelType == "gpt_oss") {
            model = (basellm*)(new GptOssModel());
        } else if (modelType == "gemma4" || modelType == "gemma4_text") {
            model = new Gemma4Model();
            model->model_type = "gemma4";
        } else if (modelType == "fastllmJson") {
            model = new GraphLLMModel("fastllmJson");
        } else {
            model = new GraphLLMModel(modelType);
        }
        return model;
    }

    std::unique_ptr<BertModel> CreateEmbeddingModelFromFile(const std::string &fileName) {
        BertModel *model = new BertModel();
        model->weight.tokenizer.type = Tokenizer::BERT;
        model->LoadFromFile(fileName);
        return std::unique_ptr<fastllm::BertModel> (model);
    }

    bool IsGGUFFile(const std::string &fileName) {
        int ggufAlignment = GGUF_DEFAULT_ALIGNMENT;
        GGUFBuffer ggufBuffer = GGUFBuffer(fileName);
        int magic = ggufBuffer.Read<int> ();
        if (magic == 1179993927) { // GGUF
            return true;
        }
        return false;
    }

    std::unique_ptr<basellm> CreateEmptyLLMModel(const std::string &modelType) {
        basellm *model = CreateModelWithType(modelType);
        return std::unique_ptr<fastllm::basellm> (model);
    }

    template <typename T>
    void TransposeSimple(T *pDst, T *pSrc, int dstStride, int srcStride, int n, int m) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                pDst[j * dstStride + i] = pSrc[i * srcStride + j];
            }
        }
    }
    extern void Transpose(float *pDst, float *pSrc, int dstStride, int srcStride, int n, int m);

    struct SafeTensors;

    static float FP8E8M0ToFloat(uint8_t v) {
        return std::ldexp(1.0f, (int)v - 127);
    }

    static float FP4E2M1ToFloat(uint8_t v) {
        static const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        float ret = table[v & 7];
        return (v & 8) ? -ret : ret;
    }

    static std::string FindSafeTensorScaleTensorName(const SafeTensors &safeTensors,
                                                     const std::string &tensorName);
    static std::string FindSafeTensorScale2TensorName(const SafeTensors &safeTensors,
                                                      const std::string &tensorName);
    static bool IsPackedFP4Tensor(const SafeTensors &safeTensors, const std::string &name);

    struct SafeTensorItem {
        std::string tensorName;
        std::string fileName;
        std::string dtype;
        std::vector <std::uint64_t> shape;
        std::vector <int> intShape;
        std::vector <std::uint64_t> data_offsets;

        uint64_t len, bytes;
        uint8_t *buffer = nullptr;
        float *minsBuffer = nullptr, *scalesBuffer = nullptr;
        int blockK = -1, blockM = -1;
        std::shared_ptr<const TensorSource> source;

        SafeTensorItem() {} 

        ~SafeTensorItem() {
            ClearBuffer();
        }

        SafeTensorItem(const std::string &tensorName, const std::string &fileName, const json11::Json &config, uint64_t baseOffset) {
            this->tensorName = tensorName;
            this->fileName = fileName;

            this->dtype = config["dtype"].string_value();
            for (auto &it : config["data_offsets"].array_items()) {
                this->data_offsets.push_back(baseOffset + it.ll_value());
            }
            for (auto &it : config["shape"].array_items()) {
                this->shape.push_back(it.ll_value());
                this->intShape.push_back(this->shape.back());
            }

            len = 1;
            for (auto &it : shape) {
                len *= it;
            }
            bytes = this->data_offsets[1] - this->data_offsets[0];
        }

        // Read only a checked interval of this tensor payload. The ordinary
        // CreateBuffer path remains unchanged; bounded Qwen4 loading uses
        // this primitive for expert/MTP chunks.
        bool ReadRawRange(uint64_t relativeOffset, uint64_t byteCount,
                          void *destination, uint64_t destinationCapacity,
                          std::string *error = nullptr) const {
            return fastllm::ReadFileRange(
                fileName, data_offsets[0], bytes, relativeOffset,
                destination, byteCount, destinationCapacity, error);
        }

        struct FP8E4M3ToFP32Manager fp8e4m3tofp32;

        void CreateBufferWithScale(DataType dstType, SafeTensorItem &scale, SafeTensorItem *scale2 = nullptr) {
            fastllm::GetLoadStageTiming().callsWithScale.fetch_add(1, std::memory_order_relaxed);
            fastllm::ScopedLoadTimer _ownTimer(fastllm::GetLoadStageTiming().usWithScale);
            fastllm::ScopedLoadTimer _totalTimer(fastllm::GetLoadStageTiming().bufferTotalUs);
            fastllm::GetLoadStageTiming().bufferCalls.fetch_add(1, std::memory_order_relaxed);
            bool isScalarScale = scale.len == 1 && scale.shape.size() <= 1;
            AssertInFastLLM(this->shape.size() >= 2 && (isScalarScale || scale.shape.size() >= 2),
                            "CreateBufferWithScale error: weight shape should be >= 2 and scale should be scalar or >= 2.");
            bool isFp8 = this->dtype == "F8_E4M3";
            bool isPackedFp4 = this->dtype == "I8" || this->dtype == "U8";
            if (!isFp8 && !isPackedFp4) {
                ErrorInFastLLM("CreateBufferWithScale error: dtype should be FP8_E4M3 or packed FP4 I8/U8");
            }
            long long n64 = 1, ns64 = 1;
            for (int i = 0; i + 1 < (int)this->shape.size(); i++) {
                n64 *= this->shape[i];
            }
            if (!isScalarScale) {
                for (int i = 0; i + 1 < (int)scale.shape.size(); i++) {
                    ns64 *= scale.shape[i];
                }
            }
            AssertInFastLLM(n64 <= INT_MAX && ns64 <= INT_MAX &&
                            this->shape.back() <= INT_MAX &&
                            (isScalarScale || scale.shape.back() <= INT_MAX),
                            "CreateBufferWithScale error: shape is too large.");
            int n = (int)n64, packedM = (int)this->shape.back();
            int m = isPackedFp4 ? packedM * 2 : packedM;
            int ns, ms, blockN, blockM;
            if (isScalarScale) {
                ns = n;
                ms = 1;
                blockN = 1;
                blockM = m;
            } else {
                ns = (int)ns64;
                ms = (int)scale.shape.back();
                blockN = n / ns;
                blockM = m / ms;
            }

            while ((blockN & -blockN) != blockN && blockN < n) {
                blockN++;
            }
            while ((blockM & -blockM) != blockM && blockM < m) {
                blockM++;
            }
            ClearBuffer();

            if (dstType == DataType::FP8_E4M3 || dstType == DataType::NVFP4 ||
                dstType == DataType::NVFP4_BLOCK_16 ||
                dstType == DataType::NVFP4_BLOCK_16_E8M0 ||
                dstType == DataType::NVFP4_BLOCK_16_E4M3 ||
                dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
                if (dstType == DataType::FP8_E4M3 && !isFp8) {
                    ErrorInFastLLM("CreateBufferWithScale error: packed FP4 cannot be loaded as FP8_E4M3.");
                }
                if (dstType == DataType::NVFP4 && !isPackedFp4) {
                    ErrorInFastLLM("CreateBufferWithScale error: only packed FP4 I8/U8 can be loaded as NVFP4.");
                }
                if (dstType == DataType::NVFP4 &&
                    scale.dtype != "F8_E8M0" && scale.dtype != "U8") {
                    ErrorInFastLLM(
                        "CreateBufferWithScale error: NVFP4 scale should be "
                        "F8_E8M0 or raw U8 E8M0.");
                }
                if ((dstType == DataType::NVFP4_BLOCK_16 ||
                     dstType == DataType::NVFP4_BLOCK_16_E8M0 ||
                     dstType == DataType::NVFP4_BLOCK_16_E4M3 ||
                     dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) && !isPackedFp4) {
                    ErrorInFastLLM("CreateBufferWithScale error: only packed FP4 I8/U8 can be loaded as NVFP4_BLOCK_16.");
                }
                if (isScalarScale && dstType != DataType::FP8_E4M3) {
                    ErrorInFastLLM("CreateBufferWithScale error: scalar scale is only supported for FP8_E4M3.");
                }
                this->blockK = blockN;
                this->blockM = blockM;
                if (dstType == DataType::NVFP4_BLOCK_16 ||
                    dstType == DataType::NVFP4_BLOCK_16_E8M0 ||
                    dstType == DataType::NVFP4_BLOCK_16_E4M3 ||
                    dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
                    AssertInFastLLM(blockM == 16,
                                    "CreateBufferWithScale error: NVFP4_BLOCK_16 requires blockM = 16.");
                    AssertInFastLLM(scale.bytes == (size_t)ns * ms,
                                    "CreateBufferWithScale error: NVFP4_BLOCK_16 scale bytes mismatch.");
                    if ((dstType == DataType::NVFP4_BLOCK_16 ||
                         dstType == DataType::NVFP4_BLOCK_16_E4M3 ||
                         dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) && scale.dtype != "F8_E4M3") {
                        ErrorInFastLLM("CreateBufferWithScale error: NVFP4_BLOCK_16 scale should be F8_E4M3.");
                    }
                    if (dstType == DataType::NVFP4_BLOCK_16_E8M0 && scale.dtype != "F8_E8M0") {
                        ErrorInFastLLM("CreateBufferWithScale error: NVFP4_BLOCK_16_E8M0 scale should be F8_E8M0.");
                    }
                    float scale2Value = 1.0f;
                    if (scale2 != nullptr) {
                        scale2->CreateBuffer(DataType::FLOAT32);
                        AssertInFastLLM(scale2->len == 1,
                                        "CreateBufferWithScale error: NVFP4 scale2 should be scalar.");
                        scale2Value = ((float*)scale2->buffer)[0];
                        if (StringEndWith(scale2->tensorName, ".weight_global_scale")) {
                            AssertInFastLLM(scale2Value != 0.0f,
                                            "CreateBufferWithScale error: NVFP4 weight_global_scale should be non-zero.");
                            scale2Value = 1.0f / scale2Value;
                        }
                    }

                    // Keep the per-tensor dequant multiplier as metadata. The
                    // legacy layout stores combined float scales inline; the
                    // compact E4M3 layout retains the raw block-scale bytes.
                    // NVFP4 Marlin needs a tensor-level multiplier as
                    // well, so retain it here rather than trying to infer it
                    // later from rounded block scales.  Merged linear weights
                    // append this vector, allowing the Marlin preparation path
                    // to choose a common multiplier for all merged partitions.
                    if (dstType == DataType::NVFP4_BLOCK_16 ||
                        dstType == DataType::NVFP4_BLOCK_16_E4M3 ||
                        dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
                        scalesBuffer = new float[1];
                        scalesBuffer[0] = scale2Value;
                    }

                    if (dstType == DataType::NVFP4_BLOCK_16_E4M3) {
                        fastllm::ScopedLoadTimer _compactRead(
                            fastllm::GetLoadStageTiming().compactReadUs);
                        const size_t weightBytes = GetNVFP4WeightBytes(n, m);
                        const size_t scaleBytesCount =
                            GetNVFP4ScaleBytes(n, m, blockN, blockM);
                        const size_t outputBytes =
                            GetDataBytes(dstType, n, m);
                        AssertInFastLLM(this->bytes == weightBytes &&
                                        scale.bytes == scaleBytesCount &&
                                        outputBytes == weightBytes + scaleBytesCount,
                                        "CreateBufferWithScale error: compact E4M3 NVFP4 byte count mismatch.");
                        buffer = new uint8_t[outputBytes];
                        FILE *fw = fopen(this->fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                        _fseeki64(fw, this->data_offsets[0], 0);
#else
                        fseek(fw, this->data_offsets[0], 0);
#endif
                        size_t ret;
                        { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                          ret = fread(buffer, 1, weightBytes, fw); }
                        fclose(fw);
                        AssertInFastLLM(ret == weightBytes,
                                        "CreateBufferWithScale error: read compact E4M3 NVFP4 weight failed.");
                        FILE *fs = fopen(scale.fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                        _fseeki64(fs, scale.data_offsets[0], 0);
#else
                        fseek(fs, scale.data_offsets[0], 0);
#endif
                        { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                          ret = fread(buffer + weightBytes, 1,
                                      scaleBytesCount, fs); }
                        fclose(fs);
                        AssertInFastLLM(ret == scaleBytesCount,
                                        "CreateBufferWithScale error: read compact E4M3 NVFP4 scale failed.");
                        return;
                    }

                    size_t blockBytes = dstType == DataType::NVFP4_BLOCK_16 ? 8 + sizeof(float) : 9;
                    size_t scaleCols = (m - 1) / 16 + 1;
                    size_t outputBytes = GetDataBytes(dstType, n, m);
                    std::vector<uint8_t> packed(this->bytes);
                    std::vector<uint8_t> scaleBytes(scale.bytes);
                    FILE *fw = fopen(this->fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                    _fseeki64(fw, this->data_offsets[0], 0);
#else
                    fseek(fw, this->data_offsets[0], 0);
#endif
                    size_t ret = fread(packed.data(), 1, this->bytes, fw);
                    fclose(fw);
                    AssertInFastLLM(ret == this->bytes,
                                    "CreateBufferWithScale error: read NVFP4_BLOCK_16 weight failed.");
                    FILE *fs = fopen(scale.fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                    _fseeki64(fs, scale.data_offsets[0], 0);
#else
                    fseek(fs, scale.data_offsets[0], 0);
#endif
                    ret = fread(scaleBytes.data(), 1, scale.bytes, fs);
                    fclose(fs);
                    AssertInFastLLM(ret == scale.bytes,
                                    "CreateBufferWithScale error: read NVFP4_BLOCK_16 scale failed.");

                    buffer = new uint8_t[outputBytes];
                    if (dstType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
                        PackCompactE4M3NVFP4Block16Rows(
                            n, m, packed.data(), scaleBytes.data(), {scale2Value},
                            blockN, blockM, buffer, 0, n, false, false, true);
                        return;
                    }
                    memset(buffer, 0, outputBytes);
                    const auto packT0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < n; i++) {
                        const uint8_t *srcRow = packed.data() + (size_t)i * packedM;
                        uint8_t *dstRow = buffer + (size_t)i * scaleCols * blockBytes;
                        for (size_t bj = 0; bj < scaleCols; bj++) {
                            uint8_t *dstBlock = dstRow + bj * blockBytes;
                            size_t srcOffset = bj * 8;
                            size_t copyBytes = std::min((size_t)8, (size_t)packedM - srcOffset);
                            memcpy(dstBlock, srcRow + srcOffset, copyBytes);
                            uint8_t scaleByte = scaleBytes[(size_t)i * ms + bj];
                            if (dstType == DataType::NVFP4_BLOCK_16_E8M0) {
                                dstBlock[8] = scaleByte;
                            } else {
                                float curScale = fp8e4m3tofp32.dict[scaleByte] * scale2Value;
                                memcpy(dstBlock + 8, &curScale, sizeof(float));
                            }
                        }
                    }
                    {
                        const auto packT1 = std::chrono::steady_clock::now();
                        fastllm::GetLoadStageTiming().bufferPackUs.fetch_add(
                            (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                packT1 - packT0).count(),
                            std::memory_order_relaxed);
                    }
                    return;
                }
                size_t dataBytes = dstType == DataType::NVFP4 ? GetNVFP4WeightBytes(n, m) : (size_t)n * m;
                size_t scaleBytes = dstType == DataType::NVFP4 ? scale.bytes : 0;
                if (dstType == DataType::FP8_E4M3) {
                    buffer = ScopedPrefetchedRawTensor::Take(
                        tensorName, fileName, data_offsets[0], bytes);
                }
                size_t ret;
                if (buffer == nullptr) {
                    buffer = new uint8_t[dataBytes + scaleBytes];
                    FILE *fi = fopen(this->fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                    _fseeki64(fi, this->data_offsets[0], 0);
#else
                    fseek(fi, this->data_offsets[0], 0);
#endif
                    { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                      ret = fread(buffer, 1, this->bytes, fi); }
                    fclose(fi);
                    AssertInFastLLM(ret == this->bytes,
                                    "CreateBufferWithScale error: scaled data bytes mismatch.");
                }
                AssertInFastLLM(this->bytes == dataBytes,
                                "CreateBufferWithScale error: scaled data bytes mismatch.");

                if (dstType == DataType::NVFP4) {
                    AssertInFastLLM(scale.bytes == GetNVFP4ScaleBytes(n, m, blockN, blockM),
                                    "CreateBufferWithScale error: NVFP4 scale bytes mismatch.");
                    FILE *fs = fopen(scale.fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
                    _fseeki64(fs, scale.data_offsets[0], 0);
#else
                    fseek(fs, scale.data_offsets[0], 0);
#endif
                    { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                      ret = fread(buffer + dataBytes, 1, scale.bytes, fs); }
                    fclose(fs);
                    AssertInFastLLM(ret == scale.bytes,
                                    "CreateBufferWithScale error: read NVFP4 scale failed.");
                } else {
                    AssertInFastLLM(scale.buffer != nullptr,
                                    "CreateBufferWithScale error: scale buffer is empty.");
                    scalesBuffer = new float[ns * ms];
                    if (isScalarScale) {
                        std::fill(scalesBuffer, scalesBuffer + ns * ms, ((float*)scale.buffer)[0]);
                    } else {
                        memcpy(scalesBuffer, scale.buffer, ns * ms * sizeof(float));
                    }
                }
            } else {
                AssertInFastLLM(scale.buffer != nullptr,
                                "CreateBufferWithScale error: scale buffer is empty.");
                buffer = new uint8_t[n * m * sizeof(float)];
                float *floatBuffer = (float*)buffer;

                FILE *fi = fopen(this->fileName.c_str(), "rb");
                int ret;
    #if defined(_WIN32) || defined(_WIN64)
                _fseeki64(fi, this->data_offsets[0], 0);
    #else
                fseek(fi, this->data_offsets[0], 0);
    #endif
                uint8_t *ori = nullptr;
                {
                    fastllm::ScopedLoadTimer _alloc(fastllm::GetLoadStageTiming().bufferAllocUs);
                    ori = new uint8_t[this->bytes];
                }
                ret = fread(ori, 1, this->bytes, fi);
                for (int bi = 0; bi < ns; bi++) {
                    for (int bj = 0; bj < ms; bj++) {
                        float curScale = isScalarScale ?
                            ((float*)scale.buffer)[0] : ((float*)scale.buffer)[bi * ms + bj];
                        for (int i = bi * blockN; i < (bi + 1) * blockN && i < n; i++) {
                            for (int j = bj * blockM; j < (bj + 1) * blockM && j < m; j++) {
                                if (isFp8) {
                                    floatBuffer[i * m + j] = curScale * fp8e4m3tofp32.dict[ori[i * packedM + j]];
                                } else {
                                    uint8_t packed = ori[i * packedM + (j >> 1)];
                                    uint8_t fp4 = (j & 1) ? (packed >> 4) : (packed & 0xF);
                                    floatBuffer[i * m + j] = curScale * FP4E2M1ToFloat(fp4);
                                }
                            }
                        }
                    }
                }

                delete[] ori;
                fclose(fi);
            }
        }

        void CreateBufferWithAWQ(DataType dstType, SafeTensorItem &scale, SafeTensorItem &qzero) {
            fastllm::GetLoadStageTiming().callsAwq.fetch_add(1, std::memory_order_relaxed);
            fastllm::ScopedLoadTimer _ownTimer(fastllm::GetLoadStageTiming().usAwq);
            const int groupCnt = this->shape[0] / scale.shape[0];
            AssertInFastLLM(this->shape.size() == 2 && scale.shape.size() == 2 && qzero.shape.size() == 2,
                            "CreateBufferWithAWQ error: shape.size() should be 2.");
            AssertInFastLLM(groupCnt * scale.shape[0] == this->shape[0] && groupCnt * qzero.shape[0] == this->shape[0] &&
                            8 * this->shape[1] == scale.shape[1] && this->shape[1] == qzero.shape[1],
                            "CreateBufferWithAWQ error: shape error.");
            AssertInFastLLM(this->dtype == "I32" && qzero.dtype == "I32",
                            "CreateBufferWithAWQ error: dtype shoud be I32.");
            int n = this->shape[0], m = this->shape[1];

            ClearBuffer();
            FILE *fweight = fopen(this->fileName.c_str(), "rb");
            FILE *fqzero  = fopen(qzero.fileName.c_str(), "rb");
#if defined(_WIN32) || defined(_WIN64)
            _fseeki64(fweight, this->data_offsets[0], 0);
            _fseeki64(fqzero,  qzero.data_offsets[0], 0);
#else
            fseek(fweight, this->data_offsets[0], 0);
            fseek(fqzero,  qzero.data_offsets[0], 0);
#endif
            uint8_t *ori_weight = new uint8_t[this->bytes];
            uint8_t *ori_qzero  = new uint8_t[qzero.bytes];
            int ret;
            ret = fread(ori_weight, 1, this->bytes, fweight);
            ret = fread(ori_qzero , 1, qzero.bytes, fqzero);
            unsigned int* weight_int32 = (unsigned int*)ori_weight;
            unsigned int* qzero_int32  = (unsigned int*)ori_qzero;
            float* scale_f32 = (float*)scale.buffer;
            static const int awq_shift[8] = {0,16,4,20,8,24,12,28}; // awq order = [0,2,4,8,1,3,5,7]

            if (dstType == DataType::FLOAT32) {
                buffer = new uint8_t[this->bytes * 8];
                float *floatBuffer = (float*)buffer;
                for (int x = 0; x < n; x++) {
                    for (int y = 0; y < m * 8; y++) {
                        int gx = x / groupCnt;
                        int gy = y >> 3;
                        int w = (weight_int32[x * m + gy] >> awq_shift[y & 7]) & 15;
                        int z = (qzero_int32[gx * m + gy] >> awq_shift[y & 7]) & 15;
                        float s = scale_f32[gx * m * 8 + y];
                        floatBuffer[y * n + x] = (w - z) * s;
                    }
                }
            } else if (dstType == DataType::INT4_GROUP) {
                buffer = new uint8_t[this->bytes];
                memset(buffer, 0, this->bytes);
                int group = (n - 1) / groupCnt + 1;
                scalesBuffer = new float[m * 8 * group];
                minsBuffer = new float[m * 8 * group];
                for (int x = 0; x < n; x += groupCnt) {
                    for (int y = 0; y < m * 8; y++) {
                        int gx = x / groupCnt;
                        int gy = y >> 3;
                        int z = (qzero_int32[gx * m + gy] >> awq_shift[y & 7]) & 15;
                        float s = scale_f32[gx * m * 8 + y];
                        scalesBuffer[y * group + x / groupCnt] = s;
                        minsBuffer[y * group + x / groupCnt] = -s * z;
                    }
                }
                for (int x = 0; x < n; x++) {
                    for (int y = 0; y < m * 8; y++) {
                        int gx = x / groupCnt;
                        int gy = y >> 3;
                        int w = (weight_int32[x * m + gy] >> awq_shift[y & 7]) & 15;
                        buffer[y * n / 2 + x / 2] += (w << ((1 - (x & 1)) * 4));
                    }
                }
            } else {
                ErrorInFastLLM("CreateBufferWithAWQ Error: dst type error.");
            }
            delete[] ori_weight;
            delete[] ori_qzero;
            fclose(fweight);
            fclose(fqzero);
        }

        void CreateBufferWithPackedInt4Group(SafeTensorItem &scale, int groupCnt,
                                             DataType dstType) {
            fastllm::GetLoadStageTiming().callsInt4Group.fetch_add(1, std::memory_order_relaxed);
            fastllm::ScopedLoadTimer _ownTimer(fastllm::GetLoadStageTiming().usInt4Group);
            AssertInFastLLM(this->dtype == "I32" && this->shape.size() >= 2 &&
                            scale.shape.size() >= 2,
                            "CreateBufferWithPackedInt4Group error: invalid weight or scale tensor.");
            AssertInFastLLM(scale.buffer != nullptr &&
                            (scale.dtype == "F32" || scale.dtype == "BF16"),
                            "CreateBufferWithPackedInt4Group error: scale should be F32 or BF16.");

            long long rows = 1, scaleRows = 1;
            for (int i = 0; i + 1 < (int)this->shape.size(); i++) {
                rows *= this->shape[i];
            }
            for (int i = 0; i + 1 < (int)scale.shape.size(); i++) {
                scaleRows *= scale.shape[i];
            }
            long long packedCols = this->shape.back();
            long long logicalCols = packedCols * 8;
            long long groups = scale.shape.back();
            AssertInFastLLM(rows > 0 && rows == scaleRows && groups > 0 &&
                            logicalCols % groups == 0 && logicalCols / groups == groupCnt,
                            "CreateBufferWithPackedInt4Group error: weight and scale shapes do not match.");
            AssertInFastLLM(this->bytes == (size_t)rows * packedCols * sizeof(int32_t) &&
                            scale.len == (uint64_t)rows * groups,
                            "CreateBufferWithPackedInt4Group error: tensor byte size does not match its shape.");

            ClearBuffer();
            FILE *file = fopen(this->fileName.c_str(), "rb");
            AssertInFastLLM(file != nullptr,
                            "CreateBufferWithPackedInt4Group error: cannot open weight file.");
#if defined(_WIN32) || defined(_WIN64)
            _fseeki64(file, this->data_offsets[0], 0);
#else
            fseek(file, this->data_offsets[0], 0);
#endif
            const size_t packedBytesPerRow = (size_t)logicalCols / 2;
            if (dstType == DataType::INT4_GROUP32) {
                AssertInFastLLM(groupCnt == 32 && scale.dtype == "BF16",
                                "Compact INT4_GROUP32 requires group-32 BF16 scales.");
                const size_t rowBytes = packedBytesPerRow +
                                        (size_t)groups * sizeof(uint16_t);
                buffer = new uint8_t[(size_t)rows * rowBytes];
                const uint16_t *sourceScales = (const uint16_t*)scale.buffer;
                std::vector<uint8_t> packedRow(packedBytesPerRow);
                for (size_t row = 0; row < (size_t)rows; row++) {
                    uint8_t *dstRow = buffer + row * rowBytes;
                    size_t ret = fread(packedRow.data(), 1, packedBytesPerRow, file);
                    AssertInFastLLM(ret == packedBytesPerRow,
                                    "CreateBufferWithPackedInt4Group error: read packed row failed.");
                    // compressed-tensors stores q0 in the low nibble. Keep the
                    // normal FastLLM convention (q0 in the high nibble).
                    for (size_t group = 0; group < (size_t)groups; group++) {
                        uint8_t *dstBlock = dstRow +
                            GetInt4Group32DataOffset(group, groups);
                        const uint8_t *srcBlock = packedRow.data() + group * 16;
                        for (size_t i = 0; i < 16; i++) {
                            uint8_t value = srcBlock[i];
                            dstBlock[i] = (uint8_t)((value << 4) | (value >> 4));
                        }
                        memcpy(dstRow + GetInt4Group32ScaleOffset(group, groups),
                               sourceScales + row * (size_t)groups + group,
                               sizeof(uint16_t));
                    }
                }
            } else {
                AssertInFastLLM(dstType == DataType::INT4_GROUP,
                                "CreateBufferWithPackedInt4Group error: unsupported destination type.");
                buffer = new uint8_t[this->bytes];
                size_t ret = fread(buffer, 1, this->bytes, file);
                AssertInFastLLM(ret == this->bytes,
                                "CreateBufferWithPackedInt4Group error: read packed weight failed.");
                for (size_t i = 0; i < this->bytes; i++) {
                    uint8_t value = buffer[i];
                    buffer[i] = (uint8_t)((value << 4) | (value >> 4));
                }

                scalesBuffer = new float[(size_t)rows * groups];
                minsBuffer = new float[(size_t)rows * groups];
                const float *sourceScales = (const float*)scale.buffer;
                for (size_t i = 0; i < (size_t)rows * groups; i++) {
                    scalesBuffer[i] = sourceScales[i];
                    minsBuffer[i] = -8.0f * sourceScales[i];
                }
            }
            fclose(file);
        }

        void ReadRawData(void *output, size_t outputBytes) const {
            if (!output || outputBytes != bytes)
                throw std::runtime_error("Invalid safetensors range: " + tensorName);
            std::ifstream file(fileName, std::ios::binary);
            if (!file.seekg(data_offsets[0]) || !file.read(static_cast<char *>(output), outputBytes))
                throw std::runtime_error("Cannot read " + tensorName + " from " + fileName);
        }

        // compressed-tensors' asymmetric pack-quantized layout keeps the
        // weight and zero point in two differently packed I32 tensors:
        //   weight_packed:     [out, ceil(in / 8)], packed along input
        //   weight_zero_point: [ceil(out / 8), groups], packed along output
        // Normalize it once while loading to FastLLM's portable INT4_GROUP
        // layout. Device backends can then consume the affine metadata
        // directly or repack it to an optimized device-specific form without
        // making the checkpoint itself device-specific.
        void CreateBufferWithPackedAffineInt4Group(
                const SafeTensorItem &scale,
                const SafeTensorItem &qzero,
                const SafeTensorItem &weightShape,
                int groupCnt) {
            AssertInFastLLM(
                this->dtype == "I32" && this->shape.size() == 2 &&
                    scale.shape.size() == 2 && qzero.dtype == "I32" &&
                    qzero.shape.size() == 2 && weightShape.dtype == "I64" &&
                    weightShape.len == 2,
                "CreateBufferWithPackedAffineInt4Group error: invalid tensor dtypes or ranks.");
            AssertInFastLLM(
                scale.buffer != nullptr &&
                    (scale.dtype == "F32" || scale.dtype == "BF16"),
                "CreateBufferWithPackedAffineInt4Group error: scale should be loaded as float32.");

            const size_t rows = (size_t)this->shape[0];
            const size_t packedColumns = (size_t)this->shape[1];
            const size_t logicalColumns = packedColumns * 8;
            const size_t groups = (size_t)scale.shape[1];
            const size_t packedZeroRows = (rows + 7) / 8;
            AssertInFastLLM(
                rows > 0 && packedColumns > 0 && groups > 0 &&
                    logicalColumns % groups == 0 &&
                    logicalColumns / groups == (size_t)groupCnt &&
                    scale.shape[0] == rows &&
                    qzero.shape[0] == packedZeroRows &&
                    qzero.shape[1] == groups,
                "CreateBufferWithPackedAffineInt4Group error: tensor shapes do not match.");
            AssertInFastLLM(
                this->bytes == rows * packedColumns * sizeof(uint32_t) &&
                    scale.len == rows * groups &&
                    qzero.bytes == packedZeroRows * groups * sizeof(uint32_t) &&
                    weightShape.bytes == 2 * sizeof(int64_t),
                "CreateBufferWithPackedAffineInt4Group error: tensor byte sizes do not match.");

            int64_t originalShape[2] = {0, 0};
            weightShape.ReadRawData(
                originalShape, sizeof(originalShape));
            AssertInFastLLM(
                originalShape[0] == (int64_t)rows &&
                    originalShape[1] == (int64_t)logicalColumns,
                "CreateBufferWithPackedAffineInt4Group error: weight_shape does not match packed weight. "
                "Padded input dimensions are not supported.");

            ClearBuffer();
            buffer = new uint8_t[this->bytes];
            ReadRawData(buffer, this->bytes);

            // compressed-tensors places q0 in the low nibble; FastLLM's
            // canonical INT4_GROUP layout places the even input in the high
            // nibble.  On little-endian hosts a nibble swap converts all eight
            // values in every source I32 without expanding the weights.
            for (size_t i = 0; i < this->bytes; i++) {
                const uint8_t value = buffer[i];
                buffer[i] = (uint8_t)((value << 4) | (value >> 4));
            }

            std::vector<uint32_t> packedZeros(packedZeroRows * groups);
            qzero.ReadRawData(packedZeros.data(), qzero.bytes);

            scalesBuffer = new float[rows * groups];
            minsBuffer = new float[rows * groups];
            const float *sourceScales = (const float*)scale.buffer;
            for (size_t row = 0; row < rows; row++) {
                for (size_t group = 0; group < groups; group++) {
                    const size_t index = row * groups + group;
                    const uint32_t packed =
                        packedZeros[(row / 8) * groups + group];
                    const int zero = (int)((packed >> ((row % 8) * 4)) & 15);
                    const float value = sourceScales[index];
                    scalesBuffer[index] = value;
                    minsBuffer[index] = -value * zero;
                }
            }
        }

        void CreateBuffer(DataType dstType) {
            fastllm::GetLoadStageTiming().callsCreateBuffer.fetch_add(1, std::memory_order_relaxed);
            fastllm::ScopedLoadTimer _ownTimer(fastllm::GetLoadStageTiming().usCreateBuffer);
            fastllm::ScopedLoadTimer _totalTimer(fastllm::GetLoadStageTiming().bufferTotalUs);
            fastllm::GetLoadStageTiming().bufferCalls.fetch_add(1, std::memory_order_relaxed);
            if (source) {
                ClearBuffer();
                buffer = source->Read(dstType);
                return;
            }
            //printf("read %s from %s [%llu %llu] (%f M)\n", this->tensorName.c_str(), this->fileName.c_str(), this->data_offsets[0], this->data_offsets[0] + this->bytes, (float)this->bytes / 1e6);
            FILE *fi = fopen(this->fileName.c_str(), "rb");
            int ret;
#if defined(_WIN32) || defined(_WIN64)
            _fseeki64(fi, this->data_offsets[0], 0);
#else
            fseek(fi, this->data_offsets[0], 0);
#endif
            DataType srcType;
            if (this->dtype == "fastllm") {
                ClearBuffer();
                buffer = new uint8_t[this->bytes];
                { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                  ret = fread(buffer, 1, this->bytes, fi); }
                fclose(fi);
                return;
            } else if (this->dtype == "F8_E4M3") {
                srcType = DataType::FP8_E4M3;
            } else if (this->dtype == "BF16") {
                srcType = DataType::BFLOAT16;
            } else if (this->dtype == "F16") {
                srcType = DataType::FLOAT16;
            } else if (this->dtype == "F32") {
                srcType = DataType::FLOAT32;
                if (dstType != DataType::FLOAT32) {
                    ErrorInFastLLM("SafeTensorItem.CreateBuffer: unsupport src dtype " + this->dtype + "\n");
                }
            } else if (this->dtype == "F8_E8M0" ||
                       (this->dtype == "U8" &&
                        (StringEndWith(this->tensorName, ".weight_scale") ||
                         StringEndWith(this->tensorName, ".weight_scale_inv")))) {
                if (dstType != DataType::FLOAT32) {
                    ErrorInFastLLM("SafeTensorItem.CreateBuffer: E8M0 tensor " + this->tensorName + " should be loaded as float32.\n");
                }
                // MXFP4 and MXFP8 checkpoints can serialize E8M0 scales as
                // plain U8. Restrict this interpretation to their weight-scale
                // names; unrelated U8 tensors are not floating-point weights.
                ClearBuffer();
                buffer = new uint8_t[(size_t)len * sizeof(float)];
                std::vector<uint8_t> ori(len);
                { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                  ret = fread(ori.data(), sizeof(uint8_t), len, fi); }
                float *dst = (float*)buffer;
                for (int i = 0; i < len; i++) {
                    dst[i] = FP8E8M0ToFloat(ori[i]);
                }
                fclose(fi);
                return;
            } else if (this->dtype == "I64") {
                if (dstType != DataType::INT32 && dstType != DataType::INT32PARAM) {
                    ErrorInFastLLM("SafeTensorItem.CreateBuffer: I64 tensor " + this->tensorName + " should be loaded as int32.\n");
                }
                ClearBuffer();
                buffer = new uint8_t[(size_t)len * sizeof(int32_t)];
                std::vector<int64_t> ori(len);
                { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                  ret = fread(ori.data(), sizeof(int64_t), len, fi); }
                int32_t *dst = (int32_t*)buffer;
                for (int i = 0; i < len; i++) {
                    dst[i] = (int32_t)ori[i];
                }
                fclose(fi);
                return;
            } else {
                ErrorInFastLLM("SafeTensorItem.CreateBuffer: unsupported src dtype " + this->dtype +
                              " for " + this->tensorName + "\n");
            }
            
            int unitSize = 4;
            if (dstType == DataType::FLOAT32) {
                unitSize = 4;
            } else if (dstType == DataType::FLOAT16 || dstType == DataType::BFLOAT16) {
                unitSize = 2;
            } else if (dstType == DataType::FP8_E4M3) {
                unitSize = 1;
            } else if (dstType == DataType::INT32 || dstType == DataType::INT32PARAM) {
                unitSize = 4;
            } else {
                ErrorInFastLLM("SafeTensorItem.CreateBuffer: unsupport dst dtype " + std::to_string(dstType) + "\n");
            }
            ClearBuffer();
            {
                fastllm::ScopedLoadTimer _alloc(fastllm::GetLoadStageTiming().bufferAllocUs);
                buffer = new uint8_t[(size_t)len * unitSize];
            }
            if (dstType == srcType) {
                { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                  ret = fread(buffer, 1, this->bytes, fi); }
            } else {
                uint8_t *ori = new uint8_t[this->bytes];
                { fastllm::ScopedLoadTimer _io(fastllm::GetLoadStageTiming().fileIoUs);
                  ret = fread(ori, 1, this->bytes, fi); }
                {
                    fastllm::ScopedLoadTimer _convert(fastllm::GetLoadStageTiming().bufferConvertUs);
                    ConvertDataType(ori, srcType, buffer, dstType, len);
                }
                delete[] ori;
            }
            fclose(fi);
        }

        void Transpose(DataType type) {
            int n = intShape[0], m = intShape[1];
            if (type == DataType::FLOAT32) {
                float *temp = new float[len];
                memcpy(temp, this->buffer, len * sizeof(float));
                fastllm::Transpose((float*)this->buffer, temp, n, m, n, m);
                delete[] temp;
            } else if (type == DataType::FLOAT16 || type == DataType::BFLOAT16) {
                uint16_t *temp = new uint16_t[len];
                memcpy(temp, this->buffer, len * sizeof(uint16_t));
                TransposeSimple((uint16_t*)this->buffer, temp, n, m, n, m);
                delete[] temp;
            } else {
                ErrorInFastLLM("SafeTensorItem.Transpose: unsupport dtype " + std::to_string(type) + "\n");
            }
        }

        void ClearBuffer() {
            delete[] buffer;
            buffer = nullptr;
            delete[] minsBuffer;
            minsBuffer = nullptr;
            delete[] scalesBuffer;
            scalesBuffer = nullptr;
        }
    };

    struct SafeTensors {
        std::set <std::string> fileNames;
        std::map <std::string, SafeTensorItem> itmeDict;

        SafeTensors (const std::set <std::string> &fileNames, const std::set<std::string> &required = {}) {
            std::string error;
            this->fileNames = fileNames;
            for (auto &fileName : fileNames) {
                std::ifstream file(fileName, std::ios::binary | std::ios::ate);
                const auto size = file.tellg();
                uint64_t configBytes = 0;
                file.seekg(0);
                AssertInFastLLM(size >= 8 && file.read(reinterpret_cast<char*>(&configBytes), 8) &&
                        configBytes <= static_cast<uint64_t>(size) - 8,
                        "Invalid or missing safetensors shard: " + fileName);
                std::string header(configBytes, '\0');
                AssertInFastLLM(file.read(header.data(), configBytes).good(),
                                "Cannot read safetensors header: " + fileName);
                auto config = json11::Json::parse(header, error);
                AssertInFastLLM(error.empty() && config.is_object(), "Invalid safetensors header: " + fileName);
                for (const auto &it : config.object_items()) {
                    if (it.first != "__metadata__" && (required.empty() || required.count(it.first))) {
                        itmeDict[it.first] = SafeTensorItem(it.first, fileName, it.second, 8 + configBytes);
                    }
                }

            }
        }

        std::vector <std::string> GetSortedItemNames() {
            std::vector <std::pair <std::pair <std::string, uint64_t>, std::string> > v;
            for (auto &it : itmeDict) {
                if (it.second.intShape.size() > 0 && it.second.dtype != "BOOL") {
                    v.push_back(std::make_pair(std::make_pair(it.second.fileName, it.second.data_offsets[0]), it.first));
                }
            }
            std::sort(v.begin(), v.end());
            std::vector <std::string> ret;
            for (int i = 0; i < v.size(); i++) {
                ret.push_back(v[i].second);
            }
            return ret;
        }
    };

    // Some W4A16 releases serialize E4M3 block scales as raw U8 bytes.
    // Their build manifest identifies exactly which matrices use that encoding.
    static void NormalizeRawNVFP4Scales(const std::string &path, SafeTensors &tensors) {
        const std::string file = path + "nvfp4_build.json";
        if (!FileExists(file)) return;
        std::string error;
        const auto manifest = json11::Json::parse(ReadAllFile(file), error);
        if (manifest["format"].string_value() != "nvfp4-w4a16-g16") return;
        for (const auto &entry : manifest["quantized"].array_items()) {
            const std::string name = entry.string_value() + ".weight";
            auto w = tensors.itmeDict.find(name);
            auto scale = tensors.itmeDict.find(name + "_scale");
            auto global = tensors.itmeDict.find(name + "_scale_2");
            AssertInFastLLM(w != tensors.itmeDict.end() && scale != tensors.itmeDict.end() &&
                            global != tensors.itmeDict.end(), "Missing NVFP4 tensors for " + name);
            const auto &packed = w->second;
            auto &block = scale->second;
            AssertInFastLLM(packed.dtype == "U8" && packed.shape.size() == 2 &&
                            (block.dtype == "U8" || block.dtype == "F8_E4M3") && block.shape.size() == 2 &&
                            block.shape[0] == packed.shape[0] && block.shape[1] * 8 == packed.shape[1] &&
                            global->second.dtype == "F32" && global->second.len == 1,
                            "Invalid NVFP4 group-16 weights or scales for " + name);
            block.dtype = "F8_E4M3";
        }
    }

    static bool IsPackedFP4StorageDType(const std::string &dtype) {
        return dtype == "I8" || dtype == "U8";
    }

    static bool TryGetPackedFP4DataType(const SafeTensors &safeTensors, const std::string &name,
                                        DataType &dataType) {
        auto it = safeTensors.itmeDict.find(name);
        if (it == safeTensors.itmeDict.end() || !IsPackedFP4StorageDType(it->second.dtype)) {
            return false;
        }
        std::string scaleName = FindSafeTensorScaleTensorName(safeTensors, name);
        auto scaleIt = safeTensors.itmeDict.find(scaleName);
        if (scaleIt == safeTensors.itmeDict.end()) {
            return false;
        }
        if (scaleIt->second.dtype == "F8_E8M0") {
            dataType = DataType::NVFP4;
            return true;
        }
        // compressed-tensors' mxfp4-pack-quantized format stores the E8M0
        // exponent byte in a plain torch.uint8 safetensors tensor.  Keep the
        // check shape-specific so unrelated U8 scale tensors are not inferred
        // as compact NVFP4 weights.
        if (scaleIt->second.dtype == "U8" &&
            it->second.shape.size() == 2 &&
            scaleIt->second.shape.size() == 2 &&
            it->second.shape[0] == scaleIt->second.shape[0] &&
            scaleIt->second.shape[1] > 0 &&
            it->second.shape[1] * 2 == scaleIt->second.shape[1] * 32) {
            dataType = DataType::NVFP4;
            return true;
        }
        if (scaleIt->second.dtype == "F8_E4M3") {
            dataType = DataType::NVFP4_BLOCK_16;
            return true;
        }
        return false;
    }

    static bool IsPackedFP4Tensor(const SafeTensors &safeTensors, const std::string &name) {
        DataType dataType;
        return TryGetPackedFP4DataType(safeTensors, name, dataType);
    }

    static bool TryGetPackedInt4GroupCnt(const SafeTensors &safeTensors,
                                         const std::string &name, int &groupCnt) {
        auto it = safeTensors.itmeDict.find(name);
        if (it == safeTensors.itmeDict.end() || it->second.dtype != "I32" ||
            !StringEndWith(name, ".weight_packed") || it->second.shape.size() < 2) {
            return false;
        }

        std::string prefix = name.substr(0, name.size() - strlen(".weight_packed"));
        if (safeTensors.itmeDict.find(prefix + ".weight_zero_point") != safeTensors.itmeDict.end() ||
            safeTensors.itmeDict.find(prefix + ".weight_g_idx") != safeTensors.itmeDict.end()) {
            return false;
        }
        std::string scaleName = FindSafeTensorScaleTensorName(safeTensors, name);
        auto scaleIt = safeTensors.itmeDict.find(scaleName);
        if (scaleIt == safeTensors.itmeDict.end() ||
            (scaleIt->second.dtype != "F32" && scaleIt->second.dtype != "BF16") ||
            scaleIt->second.shape.size() < 2) {
            return false;
        }

        long long rows = 1, scaleRows = 1;
        for (int i = 0; i + 1 < (int)it->second.shape.size(); i++) {
            rows *= it->second.shape[i];
        }
        for (int i = 0; i + 1 < (int)scaleIt->second.shape.size(); i++) {
            scaleRows *= scaleIt->second.shape[i];
        }
        long long logicalCols = (long long)it->second.shape.back() * 8;
        long long groups = scaleIt->second.shape.back();
        if (rows <= 0 || rows != scaleRows || groups <= 0 ||
            logicalCols <= 0 || logicalCols % groups != 0 ||
            logicalCols / groups > INT_MAX) {
            return false;
        }
        groupCnt = (int)(logicalCols / groups);
        return groupCnt > 0;
    }

    static bool TryGetPackedAffineInt4GroupCnt(
            const SafeTensors &safeTensors, const std::string &name,
            int &groupCnt) {
        auto weightIt = safeTensors.itmeDict.find(name);
        if (weightIt == safeTensors.itmeDict.end() ||
            weightIt->second.dtype != "I32" ||
            !StringEndWith(name, ".weight_packed") ||
            weightIt->second.shape.size() != 2) {
            return false;
        }

        const std::string prefix =
            name.substr(0, name.size() - strlen(".weight_packed"));
        const std::string scaleName = prefix + ".weight_scale";
        const std::string zeroName = prefix + ".weight_zero_point";
        const std::string shapeName = prefix + ".weight_shape";
        auto scaleIt = safeTensors.itmeDict.find(scaleName);
        auto zeroIt = safeTensors.itmeDict.find(zeroName);
        auto shapeIt = safeTensors.itmeDict.find(shapeName);
        if (scaleIt == safeTensors.itmeDict.end() ||
            zeroIt == safeTensors.itmeDict.end() ||
            shapeIt == safeTensors.itmeDict.end() ||
            safeTensors.itmeDict.find(prefix + ".weight_g_idx") !=
                safeTensors.itmeDict.end()) {
            return false;
        }

        const SafeTensorItem &weight = weightIt->second;
        const SafeTensorItem &scale = scaleIt->second;
        const SafeTensorItem &zero = zeroIt->second;
        const SafeTensorItem &shape = shapeIt->second;
        if ((scale.dtype != "F32" && scale.dtype != "BF16") ||
            scale.shape.size() != 2 || zero.dtype != "I32" ||
            zero.shape.size() != 2 ||
            shape.dtype != "I64" ||
            shape.shape.size() != 1 || shape.shape[0] != 2) {
            return false;
        }

        const uint64_t rows = weight.shape[0];
        const uint64_t packedColumns = weight.shape[1];
        const uint64_t logicalColumns = packedColumns * 8;
        const uint64_t groups = scale.shape[1];
        if (rows == 0 || packedColumns == 0 || groups == 0 ||
            scale.shape[0] != rows || logicalColumns % groups != 0 ||
            logicalColumns / groups > INT_MAX ||
            zero.shape[0] != (rows + 7) / 8 ||
            zero.shape[1] != groups ||
            weight.bytes != rows * packedColumns * sizeof(uint32_t) ||
            scale.len != rows * groups ||
            zero.bytes != ((rows + 7) / 8) * groups * sizeof(uint32_t) ||
            shape.bytes != 2 * sizeof(int64_t)) {
            return false;
        }
        groupCnt = (int)(logicalColumns / groups);
        return groupCnt > 0;
    }

    static DataType GetPackedInt4GroupDataType(const SafeTensors &safeTensors,
                                               const std::string &name,
                                               int groupCnt) {
        std::string scaleName = FindSafeTensorScaleTensorName(safeTensors, name);
        auto scaleIt = safeTensors.itmeDict.find(scaleName);
        if (groupCnt == 32 && scaleIt != safeTensors.itmeDict.end() &&
            scaleIt->second.dtype == "BF16") {
            return DataType::INT4_GROUP32;
        }
        return DataType::INT4_GROUP;
    }

    struct PackedInt4GroupInfo {
        bool isAffine = false;
        int groupCnt = -1;
        DataType dataType = DataType::INT4_GROUP;
        std::string scaleTensorName;
        std::string zeroTensorName;
        std::string shapeTensorName;
    };

    static bool TryGetPackedInt4GroupInfo(
            const SafeTensors &safeTensors, const std::string &name,
            PackedInt4GroupInfo &info) {
        info = PackedInt4GroupInfo();
        if (TryGetPackedAffineInt4GroupCnt(
                safeTensors, name, info.groupCnt)) {
            const std::string prefix =
                name.substr(0, name.size() - strlen(".weight_packed"));
            info.isAffine = true;
            info.scaleTensorName = prefix + ".weight_scale";
            info.zeroTensorName = prefix + ".weight_zero_point";
            info.shapeTensorName = prefix + ".weight_shape";
            return true;
        }
        if (!TryGetPackedInt4GroupCnt(
                safeTensors, name, info.groupCnt)) {
            return false;
        }
        info.dataType = GetPackedInt4GroupDataType(
            safeTensors, name, info.groupCnt);
        info.scaleTensorName =
            FindSafeTensorScaleTensorName(safeTensors, name);
        return true;
    }

    static void ResolvePackedFP4DataType(const SafeTensors &safeTensors, const std::string &name,
                                         DataType &dataType) {
        DataType packedDataType;
        if (TryGetPackedFP4DataType(safeTensors, name, packedDataType)) {
            // A model mapper may request the lossless planar or packed E4M3
            // representation for an E4M3 block-16 source tensor.
            if (!((dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                   dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) &&
                  packedDataType == DataType::NVFP4_BLOCK_16)) {
                dataType = packedDataType;
            }
        }
    }

    static void ValidateCompactE4M3NVFP4Request(
            const SafeTensors &safeTensors, const std::string &name,
            DataType &dataType) {
        if (dataType != DataType::NVFP4_BLOCK_16_E4M3 &&
            dataType != DataType::NVFP4_BLOCK_16_E4M3_PACKED) {
            return;
        }
        DataType packedDataType;
        if (!TryGetPackedFP4DataType(safeTensors, name, packedDataType) ||
            packedDataType != DataType::NVFP4_BLOCK_16) {
            // The Qwen4 mapper uses a tensor-name marker because it cannot see
            // safetensors dtypes.  Fall back to the ordinary linear policy if
            // a different Qwen4 quantization variant uses the same names.
            dataType = DataType::DATA_AUTO_LINEAR;
        }
    }

    static bool IsSafeTensorQuantAuxTensorName(const SafeTensors &safeTensors,
                                               const std::string &name) {
        auto isQuantTensor = [&](const std::string &candidate) {
            auto it = safeTensors.itmeDict.find(candidate);
            PackedInt4GroupInfo packedInt4Info;
            return it != safeTensors.itmeDict.end() &&
                   (it->second.dtype == "F8_E4M3" || IsPackedFP4StorageDType(it->second.dtype) ||
                    TryGetPackedInt4GroupInfo(
                        safeTensors, candidate, packedInt4Info));
        };
        if (StringEndWith(name, ".weight_scale")) {
            std::string prefix = name.substr(0, name.size() - strlen(".weight_scale"));
            return isQuantTensor(prefix + ".weight") || isQuantTensor(prefix + ".weight_packed");
        }
        if (StringEndWith(name, ".weight_scale_2")) {
            std::string prefix = name.substr(0, name.size() - strlen(".weight_scale_2"));
            return isQuantTensor(prefix + ".weight") || isQuantTensor(prefix + ".weight_packed");
        }
        if (StringEndWith(name, ".weight_global_scale")) {
            std::string prefix = name.substr(0, name.size() - strlen(".weight_global_scale"));
            return isQuantTensor(prefix + ".weight_packed");
        }
        if (StringEndWith(name, ".input_global_scale")) {
            std::string prefix = name.substr(0, name.size() - strlen(".input_global_scale"));
            return isQuantTensor(prefix + ".weight_packed");
        }
        if (StringEndWith(name, ".weight_zero_point")) {
            std::string prefix =
                name.substr(0, name.size() - strlen(".weight_zero_point"));
            PackedInt4GroupInfo packedInt4Info;
            return TryGetPackedInt4GroupInfo(
                       safeTensors, prefix + ".weight_packed",
                       packedInt4Info) &&
                   packedInt4Info.isAffine;
        }
        if (StringEndWith(name, ".weight_shape")) {
            std::string prefix =
                name.substr(0, name.size() - strlen(".weight_shape"));
            PackedInt4GroupInfo packedInt4Info;
            return TryGetPackedInt4GroupInfo(
                safeTensors, prefix + ".weight_packed",
                packedInt4Info);
        }
        if (StringEndWith(name, "_scale_inv")) {
            return isQuantTensor(name.substr(0, name.size() - strlen("_scale_inv")));
        }
        if (StringEndWith(name, "_scale")) {
            return isQuantTensor(name.substr(0, name.size() - strlen("_scale")));
        }
        if (StringEndWith(name, ".scale_inv")) {
            return isQuantTensor(name.substr(0, name.size() - strlen(".scale_inv")) + ".weight");
        }
        if (StringEndWith(name, ".scale")) {
            return isQuantTensor(name.substr(0, name.size() - strlen(".scale")) + ".weight");
        }
        return false;
    }

    static std::string FindSafeTensorScaleTensorName(const SafeTensors &safeTensors,
                                                     const std::string &tensorName) {
        std::vector<std::string> candidates = {
            tensorName + "_scale_inv",
            tensorName + "_scale",
        };
        if (StringEndWith(tensorName, ".weight")) {
            std::string prefix = tensorName.substr(0, tensorName.size() - strlen(".weight"));
            candidates.push_back(prefix + ".scale_inv");
            candidates.push_back(prefix + ".scale");
            candidates.push_back(prefix + ".weight_scale");
        } else if (StringEndWith(tensorName, ".weight_packed")) {
            std::string prefix = tensorName.substr(0, tensorName.size() - strlen(".weight_packed"));
            candidates.push_back(prefix + ".weight_scale");
        }
        for (auto &candidate : candidates) {
            if (safeTensors.itmeDict.find(candidate) != safeTensors.itmeDict.end()) {
                return candidate;
            }
        }
        return "";
    }

    static std::string FindSafeTensorScale2TensorName(const SafeTensors &safeTensors,
                                                      const std::string &tensorName) {
        std::vector<std::string> candidates = {
            tensorName + "_scale_2",
        };
        if (StringEndWith(tensorName, ".weight")) {
            std::string prefix = tensorName.substr(0, tensorName.size() - strlen(".weight"));
            candidates.push_back(prefix + ".weight_scale_2");
        } else if (StringEndWith(tensorName, ".weight_packed")) {
            std::string prefix = tensorName.substr(0, tensorName.size() - strlen(".weight_packed"));
            candidates.push_back(prefix + ".weight_global_scale");
        }
        for (auto &candidate : candidates) {
            if (safeTensors.itmeDict.find(candidate) != safeTensors.itmeDict.end()) {
                return candidate;
            }
        }
        return "";
    }

    static DataType ResolveSafeTensorAutoDataType(const SafeTensors &safeTensors,
                                                  const std::string &tensorName,
                                                  DataType tensorDataType,
                                                  DataType linearDataType,
                                                  DataType originalDataType) {
        if (tensorDataType == DataType::DATA_AUTO_EMBEDDING) {
            // Embeddings are intentionally exempt from the requested linear
            // quantization type. Resolve their native floating-point type from
            // the safetensors header rather than the FLOAT32 scratch default;
            // otherwise a BF16 vocabulary table is unnecessarily expanded to
            // FP32 during load and remains twice as large for inference.
            auto tensorIt = safeTensors.itmeDict.find(tensorName);
            if (tensorIt != safeTensors.itmeDict.end()) {
                if (tensorIt->second.dtype == "BF16") {
                    return DataType::BFLOAT16;
                }
                if (tensorIt->second.dtype == "F16") {
                    return DataType::FLOAT16;
                }
                if (tensorIt->second.dtype == "F32") {
                    return DataType::FLOAT32;
                }
            }
        }
        bool useLinearDataType = tensorDataType == DataType::DATA_AUTO_LINEAR ||
                                 tensorDataType == DataType::DATA_AUTO_CONV;
        DataType requestedDataType = useLinearDataType ? linearDataType : tensorDataType;
        if (requestedDataType == DataType::DATA_AUTO_SOURCE) {
            auto tensorIt = safeTensors.itmeDict.find(tensorName);
            if (tensorIt != safeTensors.itmeDict.end() && tensorIt->second.dtype == "F8_E4M3" &&
                !FindSafeTensorScaleTensorName(safeTensors, tensorName).empty()) {
                return DataType::FP8_E4M3;
            }
            return DataType::FLOAT16;
        }
        if (useLinearDataType) {
            return linearDataType;
        }
        if (tensorDataType >= DataType::DATA_AUTO_NONE) {
            return originalDataType;
        }
        return tensorDataType;
    }

    static bool TryAdoptSafeTensorBuffer(Data &weight,
                                         SafeTensorItem &tensor,
                                         DataType sourceDataType,
                                         bool hasUniqueMapping,
                                         bool needsTranspose,
                                         bool hasLora) {
        const bool sameStorageType = weight.dataType == sourceDataType;
        const bool convertBfloat16InPlace =
            sourceDataType == DataType::BFLOAT16 &&
            weight.dataType == DataType::FLOAT16;
        const bool supportedStorageType =
            sourceDataType == DataType::FLOAT32 ||
            sourceDataType == DataType::FLOAT16 ||
            sourceDataType == DataType::BFLOAT16;
        if (!hasUniqueMapping || needsTranspose || hasLora ||
            weight.dataDevice != DataDevice::CPU || weight.cpuData != nullptr ||
            (!sameStorageType && !convertBfloat16InPlace) ||
            !supportedStorageType || tensor.minsBuffer != nullptr ||
            tensor.scalesBuffer != nullptr || tensor.buffer == nullptr ||
            tensor.bytes != weight.GetBytes()) {
            return false;
        }

        if (convertBfloat16InPlace) {
            ConvertDataType(tensor.buffer, sourceDataType, tensor.buffer,
                            weight.dataType, weight.Count(0));
        }

        // SafeTensorItem and CPU Data both own new[] storage. Transferring the
        // buffer avoids a second full-size allocation for embeddings and other
        // unmodified floating-point tensors.
        weight.weightType = WeightType::AUTO;
        weight.expansionSize = weight.Count(0);
        weight.expansionBytes = weight.GetBytes();
        weight.cpuData = tensor.buffer;
        tensor.buffer = nullptr;
        return true;
    }

    static DataType SelectDenseProjectionFormat(const SafeTensorItem &tensor, const std::string &name,
                                                DataType mapped, DataType requested) {
        if (tensor.source || (tensor.dtype != "BF16" && tensor.dtype != "F16") ||
            tensor.intShape.size() != 2 || tensor.intShape[0] <= 0 || tensor.intShape[1] <= 0 ||
            !StringEndWith(name, ".weight") ||
            name.find(".mlp.experts.") != std::string::npos) return DATA_AUTO_NONE;
        if (name != tensor.tensorName) {
            if (StringStartWith(name, "dflash.layers.") && StringEndWith(name, ".mlp.down_proj.weight") &&
                name == "dflash." + tensor.tensorName)
                return DenseProjectionType(requested, tensor.intShape[0], tensor.intShape[1]);
            return DATA_AUTO_NONE;
        }
        const bool vision = StringStartWith(name, "model.visual.") && mapped == FLOAT16;
        const bool text = mapped == DATA_AUTO_LINEAR && (name == "lm_head.weight" ||
            StringStartWith(name, "model.language_model.") || StringStartWith(name, "mtp."));
        if (!text && !vision) return DATA_AUTO_NONE;
        if (StringEndWith(name, ".mlp.gate.weight")) return FLOAT16;
        return DenseProjectionType(requested, tensor.intShape[0], tensor.intShape[1]);
    }

    static bool ResolveAwqUnquantizedDataType(const std::string &sourceDataType,
                                              DataType &dataType) {
        if (dataType != DataType::DATA_AUTO_LINEAR && dataType != DataType::DATA_AUTO_CONV) {
            return false;
        }
        if (sourceDataType == "F32") {
            dataType = DataType::FLOAT32;
        } else if (sourceDataType == "F16") {
            dataType = DataType::FLOAT16;
        } else if (sourceDataType == "BF16") {
            dataType = DataType::BFLOAT16;
        } else {
            return false;
        }
        return true;
    }

    static bool IsDiskMoeWeight(basellm *model, const std::string &weightName,
                                const WeightMergeIndex &mergeIndex) {
        return model != nullptr &&
               model->moeLinears.find(weightName) != model->moeLinears.end() &&
               DeviceNameMatchesType(GetMoeWeightSelectedDevice(model, weightName, mergeIndex), "disk");
    }

    static bool IsPureDiskDeviceMap(const std::map<std::string, int> &deviceMap) {
        if (deviceMap.empty()) {
            return false;
        }
        bool hasDisk = false;
        for (const auto &it : deviceMap) {
            if (it.second > 0) {
                if (!DeviceNameMatchesType(it.first, "disk")) {
                    return false;
                }
                hasDisk = true;
            }
        }
        return hasDisk;
    }

    static uint64_t DiskEmbeddingMinBytes() {
        static uint64_t bytes = []() {
            const char *env = std::getenv("FASTLLM_DISK_EMBEDDING_MIN_MB");
            unsigned long long mb = env == nullptr ? 64ULL : std::strtoull(env, nullptr, 10);
            return mb * 1024ULL * 1024ULL;
        }();
        return bytes;
    }

    static WeightType GetDiskLazyWeightType(basellm *model,
                                            const std::string &weightName,
                                            uint64_t sourceBytes,
                                            const WeightMergeIndex &mergeIndex) {
        if (model == nullptr) {
            return WeightType::NONE;
        }
        const bool qwen4NgramShard =
            model->model_type == "qwen4_exp" &&
            weightName.find(".ple.ple_embedding.ngram_embedding.shard_") != std::string::npos &&
            StringEndWith(weightName, ".weight");
        if (model->ngramDevice == "disk" &&
            (model->ngramWeights.find(weightName) != model->ngramWeights.end() ||
             qwen4NgramShard)) {
            return WeightType::EMBEDDING;
        }
        if (IsDiskMoeWeight(model, weightName, mergeIndex)) {
            return WeightType::LINEAR;
        }
        if (!IsPureDiskDeviceMap(model->deviceMap)) {
            return WeightType::NONE;
        }
        WeightType type = model->weight.GetWeightType(weightName);
        if (type == WeightType::LINEAR) {
            return type;
        }
        // Small positional embeddings are often consumed through direct CPU
        // pointers by multimodal preprocessors. Keeping those resident costs
        // little; token embeddings are large and benefit greatly from row-wise
        // disk reads.
        if (type == WeightType::EMBEDDING && sourceBytes >= DiskEmbeddingMinBytes()) {
            return type;
        }
        return WeightType::NONE;
    }

    static bool GetSafeTensorSourceDataType(const std::string &dtype,
                                            DataType &dataType) {
        if (dtype == "F32") {
            dataType = DataType::FLOAT32;
            return true;
        }
        if (dtype == "F16") {
            dataType = DataType::FLOAT16;
            return true;
        }
        if (dtype == "BF16") {
            dataType = DataType::BFLOAT16;
            return true;
        }
        if (dtype == "F8_E4M3") {
            dataType = DataType::FP8_E4M3;
            return true;
        }
        return false;
    }

    static bool IsDiskTargetDataType(DataType dataType) {
        return dataType == DataType::FLOAT32 ||
               dataType == DataType::FLOAT16 ||
               dataType == DataType::BFLOAT16 ||
               dataType == DataType::FP8_E4M3 ||
               dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
               dataType == DataType::NVFP4;
    }

    static void ResetDiskWeightMeta(Data &weight, DataType dataType,
                                    WeightType weightType = WeightType::LINEAR) {
        std::vector<int> dims = weight.dims;
        weight.dataType = dataType;
        weight.UpdateUnitSize();
        weight.Resize(dims);
        weight.isDiskWeight = true;
        weight.diskWeightParts.clear();
        weight.weightType = weightType;
        weight.expansionSize = 0;
        weight.expansionBytes = 0;
        weight.cpuData = nullptr;
        weight.dataDevice = DataDevice::CPU;
        weight.scales.clear();
        weight.mins.clear();
        weight.zeros.clear();
        weight.halfScales.clear();
        weight.perChannelsConfigs.clear();
        weight.disableGGUFRepack = false;
        weight.blockK = -1;
        weight.blockM = -1;
        weight.perChannelAxis = -1;
        weight.group = -1;
        weight.groupCnt = -1;
        weight.IsRepacked = false;
    }

    static void ReadDiskTensorRange(const std::string &fileName, long long offset,
                                    uint8_t *dst, uint64_t bytes) {
        std::ifstream fin(fileName, std::ios::binary);
        if (!fin.good()) {
            ErrorInFastLLM("Disk MoE can't open weight file: " + fileName + "\n");
        }
        fin.seekg(offset, std::ios::beg);
        fin.read((char*)dst, bytes);
        if ((uint64_t)fin.gcount() != bytes) {
            ErrorInFastLLM("Disk MoE read weight metadata failed: " + fileName + "\n");
        }
    }

    static int ReadDiskMetaInt(const std::vector<uint8_t> &buffer, size_t &offset) {
        AssertInFastLLM(offset + sizeof(int) <= buffer.size(),
                        "Disk MoE fastllm metadata is truncated.\n");
        int value;
        memcpy(&value, buffer.data() + offset, sizeof(int));
        offset += sizeof(int);
        return value;
    }

    static float ReadDiskMetaFloat(const std::vector<uint8_t> &buffer, size_t &offset) {
        AssertInFastLLM(offset + sizeof(float) <= buffer.size(),
                        "Disk MoE fastllm metadata is truncated.\n");
        float value;
        memcpy(&value, buffer.data() + offset, sizeof(float));
        offset += sizeof(float);
        return value;
    }

    static void SetDiskWeightMeta(Data &weight, const SafeTensorItem &tensor,
                                  DataType targetDataType,
                                  SafeTensorItem *scaleTensor = nullptr,
                                  WeightType weightType = WeightType::LINEAR,
                                  float globalScale = 1.0f) {
        DataType sourceDataType;
        const bool compactE4M3 = targetDataType == DataType::NVFP4_BLOCK_16_E4M3;
        if (IsPackedFP4StorageDType(tensor.dtype) && (targetDataType == DataType::NVFP4 || compactE4M3)) {
            sourceDataType = targetDataType;
        } else if (!GetSafeTensorSourceDataType(
                       tensor.dtype, sourceDataType)) {
            ErrorInFastLLM("Disk MoE only supports F32/F16/BF16/FP8/NVFP4 safetensors: " + weight.name + "\n");
        }
        if (!IsDiskTargetDataType(targetDataType)) {
            ErrorInFastLLM("Disk MoE unsupported target dtype: " + weight.name + "\n");
        }
        if (scaleTensor != nullptr &&
            !((sourceDataType == DataType::FP8_E4M3 && targetDataType == DataType::FP8_E4M3) ||
              (sourceDataType == DataType::NVFP4 && targetDataType == DataType::NVFP4) || compactE4M3)) {
            ErrorInFastLLM("Disk MoE only supports scaled weights for FP8/NVFP4 expert tensors: " + weight.name + "\n");
        }
        ResetDiskWeightMeta(weight, targetDataType, weightType);

        DiskWeightPart part;
        part.fileName = tensor.fileName;
        part.fileOffset = (long long)tensor.data_offsets[0];
        part.bytes = tensor.bytes;
        part.sourceDataType = sourceDataType;
        part.dims = weight.dims;
        weight.diskWeightParts.push_back(part);

        if (scaleTensor != nullptr) {
            bool isScalarScale = scaleTensor->len == 1 && scaleTensor->shape.size() <= 1;
            AssertInFastLLM(tensor.shape.size() >= 2 && (isScalarScale || scaleTensor->shape.size() >= 2),
                            "Disk MoE scaled tensor shape should be >= 2 and scale should be scalar or >= 2: " + weight.name + "\n");
            long long n64 = 1, ns64 = 1;
            for (int i = 0; i + 1 < (int)tensor.shape.size(); i++) {
                n64 *= tensor.shape[i];
            }
            if (!isScalarScale) {
                for (int i = 0; i + 1 < (int)scaleTensor->shape.size(); i++) {
                    ns64 *= scaleTensor->shape[i];
                }
            }
            AssertInFastLLM(n64 <= INT_MAX && ns64 <= INT_MAX &&
                            tensor.shape.back() <= INT_MAX &&
                            (isScalarScale || scaleTensor->shape.back() <= INT_MAX),
                            "Disk MoE scaled tensor shape is too large: " + weight.name + "\n");
            int n = (int)n64;
            int m = (int)tensor.shape.back();
            if (targetDataType == DataType::NVFP4 || compactE4M3) {
                m *= 2;
            }
            int ns, ms, blockK, blockM;
            if (isScalarScale) {
                ns = n;
                ms = 1;
                blockK = 1;
                blockM = m;
            } else {
                ns = (int)ns64;
                ms = (int)scaleTensor->shape.back();
                blockK = n / ns;
                blockM = m / ms;
            }
            while ((blockK & -blockK) != blockK && blockK < n) {
                blockK++;
            }
            while ((blockM & -blockM) != blockM && blockM < m) {
                blockM++;
            }
            weight.blockK = blockK;
            weight.blockM = blockM;
            if (((targetDataType == DataType::NVFP4 ||
                  (targetDataType == DataType::FP8_E4M3 && weightType == WeightType::EMBEDDING)) &&
                 (scaleTensor->dtype == "F8_E8M0" || scaleTensor->dtype == "U8")) ||
                (compactE4M3 && scaleTensor->dtype == "F8_E4M3")) {
                if (isScalarScale) {
                    ErrorInFastLLM("Disk compact weights do not support scalar scale: " + weight.name + "\n");
                }
                const uint64_t scaleRows = ((uint64_t)n + blockK - 1) / blockK;
                const uint64_t scaleCols = ((uint64_t)m + blockM - 1) / blockM;
                AssertInFastLLM(scaleTensor->bytes == scaleRows * scaleCols,
                                "Disk weight scale tensor bytes mismatch: " + weight.name + "\n");
                DiskWeightPart scalePart;
                scalePart.fileName = scaleTensor->fileName;
                scalePart.fileOffset = (long long)scaleTensor->data_offsets[0];
                scalePart.bytes = scaleTensor->bytes;
                scalePart.sourceDataType = DataType::INT8;
                scalePart.dims = {(int)scaleRows, (int)scaleCols};
                scalePart.isScalePart = true;
                weight.diskWeightParts.push_back(scalePart);
                weight.scales.clear();
                if (compactE4M3) weight.scales.push_back(globalScale);
            } else {
                AssertInFastLLM(scaleTensor->buffer != nullptr,
                                "Disk MoE scaled tensor scale buffer is empty: " + weight.name + "\n");
                weight.scales.resize(ns * ms);
                if (isScalarScale) {
                    std::fill(weight.scales.begin(), weight.scales.end(), ((float*)scaleTensor->buffer)[0]);
                } else {
                    memcpy(weight.scales.data(), scaleTensor->buffer, ns * ms * sizeof(float));
                }
            }
        }
    }

    static void SetDiskFastllmWeightMeta(Data &weight, const SafeTensorItem &tensor,
                                         WeightType weightType = WeightType::LINEAR) {
        std::vector<uint8_t> header(sizeof(int) * 5);
        ReadDiskTensorRange(tensor.fileName, (long long)tensor.data_offsets[0],
                            header.data(), header.size());
        size_t headerOffset = 0;
        int version = ReadDiskMetaInt(header, headerOffset);
        if (version != 1 && version != 2) {
            ErrorInFastLLM("Disk MoE only supports quantized fastllm expert weights: " + weight.name + "\n");
        }
        DataType dataType = (DataType)ReadDiskMetaInt(header, headerOffset);
        if (dataType == DataType::FLOAT32 || dataType == DataType::FLOAT16 ||
            dataType == DataType::BFLOAT16 || dataType == DataType::INT32 ||
            dataType == DataType::INT32PARAM) {
            ErrorInFastLLM("Disk MoE unsupported fastllm expert dtype: " + weight.name + "\n");
        }

        int fastllmGgmlType = -1;
        if (dataType == DataType::DATA_GGUF_FORMAT) {
            size_t offset = sizeof(int) * 2;
            fastllmGgmlType = ReadDiskMetaInt(header, offset);
            weight.ggmlType = fastllmGgmlType;
        }
        ResetDiskWeightMeta(weight, dataType, weightType);
        uint64_t payloadOffset = sizeof(int) * 2;
        bool compactFastllmNVFP4 = false;

        if (dataType == DataType::DATA_GGUF_FORMAT) {
            weight.ggmlType = fastllmGgmlType;
            weight.isGGUFData = true;
            weight.Resize(weight.dims);
            payloadOffset += sizeof(int);
            weight.expansionBytes = weight.GetBytes();
        } else if (dataType == DataType::FP8_E4M3 || dataType == DataType::NVFP4) {
            size_t offset = sizeof(int) * 2;
            weight.blockK = ReadDiskMetaInt(header, offset);
            weight.blockM = ReadDiskMetaInt(header, offset);
            int scaleLen = ReadDiskMetaInt(header, offset);
            AssertInFastLLM(scaleLen >= 0, "Disk MoE fastllm scale length is invalid: " + weight.name + "\n");
            if (version == 2 && dataType == DataType::NVFP4) {
                AssertInFastLLM(scaleLen == (int)GetNVFP4ScaleBytes(weight.dims[0], weight.dims[1], weight.blockK, weight.blockM),
                                "Disk MoE fastllm NVFP4 compact scale length is invalid: " + weight.name + "\n");
                weight.scales.clear();
                payloadOffset = sizeof(int) * 5;
                compactFastllmNVFP4 = true;
            } else {
                std::vector<uint8_t> meta(sizeof(int) * 5 + (uint64_t)scaleLen * sizeof(float));
                ReadDiskTensorRange(tensor.fileName, (long long)tensor.data_offsets[0],
                                    meta.data(), meta.size());
                size_t metaOffset = sizeof(int) * 5;
                weight.scales.resize(scaleLen);
                if (scaleLen > 0) {
                    memcpy(weight.scales.data(), meta.data() + metaOffset, (uint64_t)scaleLen * sizeof(float));
                }
                payloadOffset = meta.size();
            }
        } else if (dataType == DataType::INT8 || dataType == DataType::INT4 ||
                   dataType == DataType::INT4_NOZERO) {
            size_t offset = sizeof(int) * 2;
            weight.perChannelAxis = ReadDiskMetaInt(header, offset);
            int k = weight.perChannelAxis == -1 ? 1 : weight.dims[weight.perChannelAxis];
            std::vector<uint8_t> meta(sizeof(int) * 3 + (uint64_t)k * 2 * sizeof(float));
            ReadDiskTensorRange(tensor.fileName, (long long)tensor.data_offsets[0],
                                meta.data(), meta.size());
            size_t metaOffset = sizeof(int) * 3;
            weight.perChannelsConfigs.resize(k);
            weight.mins.resize(k);
            weight.scales.resize(k);
            weight.zeros.resize(k);
            int bit = dataType == DataType::INT4 ? 4 : 8;
            for (int i = 0; i < k; i++) {
                float minValue = ReadDiskMetaFloat(meta, metaOffset);
                float second = ReadDiskMetaFloat(meta, metaOffset);
                if (dataType == DataType::INT4_NOZERO) {
                    weight.perChannelsConfigs[i] = LowBitConfig(minValue, minValue + 15 * second, 4, 1);
                    weight.perChannelsConfigs[i].min = minValue;
                    weight.perChannelsConfigs[i].scale = second;
                } else {
                    weight.perChannelsConfigs[i] = LowBitConfig(minValue, second, bit, 0);
                }
                weight.mins[i] = weight.perChannelsConfigs[i].min;
                weight.scales[i] = weight.perChannelsConfigs[i].scale;
                weight.zeros[i] = weight.perChannelsConfigs[i].zeroPoint;
            }
            payloadOffset = meta.size();
        } else if (dataType == DataType::INT4_GROUP) {
            size_t offset = sizeof(int) * 2;
            weight.perChannelAxis = ReadDiskMetaInt(header, offset);
            weight.group = ReadDiskMetaInt(header, offset);
            weight.groupCnt = ReadDiskMetaInt(header, offset);
            int k = weight.perChannelAxis == -1 ? 1 : weight.dims[weight.perChannelAxis];
            std::vector<uint8_t> meta(sizeof(int) * 5 + (uint64_t)k * weight.group * 2 * sizeof(float));
            ReadDiskTensorRange(tensor.fileName, (long long)tensor.data_offsets[0],
                                meta.data(), meta.size());
            size_t metaOffset = sizeof(int) * 5;
            weight.mins.resize(k * weight.group);
            weight.scales.resize(k * weight.group);
            for (int i = 0; i < k * weight.group; i++) {
                weight.mins[i] = ReadDiskMetaFloat(meta, metaOffset);
                weight.scales[i] = ReadDiskMetaFloat(meta, metaOffset);
            }
            payloadOffset = meta.size();
        } else {
            ErrorInFastLLM("Disk MoE unsupported fastllm expert dtype: " + weight.name + "\n");
        }

        AssertInFastLLM(payloadOffset <= tensor.bytes,
                        "Disk MoE fastllm payload offset is invalid: " + weight.name + "\n");
        if (compactFastllmNVFP4) {
            uint64_t weightBytes = GetNVFP4WeightBytes(weight.dims[0], weight.dims[1]);
            uint64_t scaleBytes = GetNVFP4ScaleBytes(weight.dims[0], weight.dims[1], weight.blockK, weight.blockM);
            AssertInFastLLM(payloadOffset + weightBytes + scaleBytes == tensor.bytes,
                            "Disk MoE fastllm compact NVFP4 payload size mismatch: " + weight.name + "\n");
            DiskWeightPart weightPart;
            weightPart.fileName = tensor.fileName;
            weightPart.fileOffset = (long long)tensor.data_offsets[0] + (long long)payloadOffset;
            weightPart.bytes = weightBytes;
            weightPart.sourceDataType = dataType;
            weightPart.dims = weight.dims;
            weight.diskWeightParts.push_back(weightPart);

            DiskWeightPart scalePart;
            scalePart.fileName = tensor.fileName;
            scalePart.fileOffset = (long long)tensor.data_offsets[0] + (long long)payloadOffset + (long long)weightBytes;
            scalePart.bytes = scaleBytes;
            scalePart.sourceDataType = DataType::INT8;
            scalePart.dims = {(int)scaleBytes};
            scalePart.isScalePart = true;
            weight.diskWeightParts.push_back(scalePart);
            return;
        }
        DiskWeightPart part;
        part.fileName = tensor.fileName;
        part.fileOffset = (long long)tensor.data_offsets[0] + (long long)payloadOffset;
        part.bytes = tensor.bytes - payloadOffset;
        part.sourceDataType = dataType;
        part.dims = weight.dims;
        weight.diskWeightParts.push_back(part);
    }

    static void UpdateGGUFTensorShape(ggml_tensor *tensor, const std::vector<int> &dims) {
        tensor->dims = dims;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            tensor->ne[i] = 1;
        }
        if (dims.size() > 0) {
            tensor->ne[0] = dims.back();
        }
        if (dims.size() > 1) {
            tensor->ne[1] = dims[dims.size() - 2];
        }
        for (int i = 2; i < dims.size() && i < GGML_MAX_DIMS; i++) {
            tensor->ne[i] = dims[dims.size() - 1 - i];
        }
        const size_t typeSize = ggml_type_size(tensor->type);
        const int64_t blockSize = ggml_blck_size(tensor->type);
        tensor->nb[0] = typeSize;
        tensor->nb[1] = tensor->nb[0] * (tensor->ne[0] / blockSize);
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            tensor->nb[i] = tensor->nb[i - 1] * tensor->ne[i - 1];
        }
    }

    static void SetDiskGGUFWeightMeta(Data &weight, const ggml_tensor &tensor,
                                      const std::string &fileName, uint64_t offset) {
        if (tensor.type == ggml_type::GGML_TYPE_F32) {
            weight.dataType = DataType::FLOAT32;
        } else if (tensor.type == ggml_type::GGML_TYPE_F16) {
            weight.dataType = DataType::FLOAT16;
        } else {
            weight.dataType = DataType::DATA_GGUF_FORMAT;
            weight.isGGUFData = true;
            weight.ggmlType = tensor.type;
            if (weight.ggmlTensor == nullptr) {
                weight.ggmlTensor = (void*)(new ggml_tensor());
            }
            (*(ggml_tensor*)weight.ggmlTensor) = tensor;
        }
        weight.UpdateUnitSize();
        weight.Resize(tensor.dims);
        weight.isDiskWeight = true;
        weight.diskWeightParts.clear();
        weight.weightType = WeightType::LINEAR;
        weight.expansionSize = 0;
        weight.expansionBytes = weight.dataType == DataType::DATA_GGUF_FORMAT ? ggml_nbytes(&tensor) : 0;
        weight.cpuData = nullptr;
        weight.dataDevice = DataDevice::CPU;

        DiskWeightPart part;
        part.fileName = fileName;
        part.fileOffset = (long long)offset;
        part.bytes = ggml_nbytes(&tensor);
        part.sourceDataType = weight.dataType;
        part.dims = tensor.dims;
        weight.diskWeightParts.push_back(part);
    }

    static bool AllInputsAreDiskWeights(const std::unordered_map<std::string, Data> &weights,
                                        const std::vector<std::string> &inputs) {
        for (auto &input : inputs) {
            auto it = weights.find(input);
            if (it == weights.end() || !it->second.isDiskWeight) {
                return false;
            }
        }
        return !inputs.empty();
    }

    static bool IsCompactNVFP4Weight(const Data &data) {
        const bool compactE8M0 = data.dataType == DataType::NVFP4 &&
                                 data.scales.empty();
        const bool compactE4M3 =
            data.dataType == DataType::NVFP4_BLOCK_16_E4M3;
        return (compactE8M0 || compactE4M3) && data.blockK > 0 &&
               data.blockM > 0 && data.dims.size() == 2;
    }

#ifdef USE_NUMAS
    static bool HostMoeServingImport(const basellm &model) {
        const char *serving = std::getenv("FASTLLM_CUDA_SERVING_WARMUP");
        return serving && std::strcmp(serving, "1") == 0 &&
               (model.SupportsDirectHostMoeImport(false) || model.SupportsDirectHostMoeImport(true));
    }

    static std::string DirectHostMoeDevice(const basellm &model, const std::string &name) {
        if (name.find(".experts.") == std::string::npos) return {};
        const auto device = GetSpecialWeightSelectedDevice(&model, name);
        if (device == "cpu" && model.SupportsDirectHostMoeImport(true)) return device;
        if (DeviceNameMatchesType(device, "numa") && model.SupportsDirectHostMoeImport(false) &&
            !model.ShouldDelaySpecialWeightNumaRegistration(name)) return device;
        return {};
    }

    // The caller has verified that these are single-writer, exclusive leaf inputs.
    static bool TryImportHostGateUp(WeightMap &weights, const WeightMergeRuleSingle &rule,
                                    std::unique_lock<std::mutex> &publicationLock, int numaShards) {
        auto &map = weights.weight;
        const Data &gate = map.at(rule.inputs[0]), &up = map.at(rule.inputs[1]);
        if (!CanImportHostMoe(gate) || !CanImportHostMoe(up) || gate.dataType != up.dataType ||
            gate.dims != up.dims || gate.blockK != up.blockK || gate.blockM != up.blockM ||
            (gate.dataType != EXL3 && gate.blockK > 0 && gate.dims[0] % gate.blockK) ||
            gate.dims[0] > INT_MAX / 2 || map.count(rule.output)) return false;

        // unordered_map node transfer preserves Data addresses used by the arena registry.
        decltype(weights.weight) result;
        const std::vector<int> mergedDims{2 * gate.dims[0], gate.dims[1]};
        Data &out = result.try_emplace(rule.output, gate.dataType, mergedDims).first->second;
        out.name = rule.output;
        out.isModelWeight = true;
        out.perChannelAxis = gate.perChannelAxis;
        out.group = gate.group;
        out.groupCnt = gate.groupCnt;
        auto gateOwner = map.extract(rule.inputs[0]);
        auto upOwner = map.extract(rule.inputs[1]);
        publicationLock.unlock();
        bool imported;
        try {
            imported = TryImportHostMoe(out, gateOwner.mapped(), &upOwner.mapped(), numaShards);
        } catch (...) {
            publicationLock.lock();
            map.insert(std::move(gateOwner));
            map.insert(std::move(upOwner));
            throw;
        }
        if (!imported) {
            publicationLock.lock();
            map.insert(std::move(gateOwner));
            map.insert(std::move(upOwner));
            return false;
        }
        gateOwner = {};
        upOwner = {};
        publicationLock.lock();
        map.insert(result.extract(rule.output));
        return true;
    }
#endif

    static void AppendCompactNVFP4Weight(Data &dst, const Data &src,
                                         uint64_t &weightOffset, uint64_t &scaleOffset) {
        AssertInFastLLM(IsCompactNVFP4Weight(dst) && IsCompactNVFP4Weight(src) &&
                        dst.dims[1] == src.dims[1] &&
                        dst.blockK == src.blockK && dst.blockM == src.blockM,
                        "Compact NVFP4 merge metadata mismatch.");
        AssertInFastLLM(src.dims[0] % src.blockK == 0,
                        "Compact NVFP4 merge requires source rows aligned to blockK.");
        uint64_t srcWeightBytes = GetNVFP4WeightBytes(src.dims[0], src.dims[1]);
        uint64_t srcScaleBytes = GetNVFP4ScaleBytes(src.dims[0], src.dims[1], src.blockK, src.blockM);
        uint64_t dstWeightBytes = GetNVFP4WeightBytes(dst.dims[0], dst.dims[1]);
        uint64_t dstScaleBytes = GetNVFP4ScaleBytes(dst.dims[0], dst.dims[1], dst.blockK, dst.blockM);
        AssertInFastLLM(weightOffset + srcWeightBytes <= dstWeightBytes &&
                        scaleOffset + srcScaleBytes <= dstScaleBytes,
                        "Compact NVFP4 merge payload overflow.");
        memcpy(dst.cpuData + weightOffset, src.cpuData, srcWeightBytes);
        memcpy(dst.cpuData + dstWeightBytes + scaleOffset, src.cpuData + srcWeightBytes, srcScaleBytes);
        weightOffset += srcWeightBytes;
        scaleOffset += srcScaleBytes;
    }

    static void MergeDiskWeightMeta(const std::unordered_map<std::string, Data> &weights,
                                    const std::vector<std::string> &inputs,
                                    Data &mergeData) {
        mergeData.isDiskWeight = true;
        mergeData.diskWeightParts.clear();
        mergeData.cpuData = nullptr;
        mergeData.expansionSize = 0;
        mergeData.expansionBytes = 0;
        mergeData.dataDevice = DataDevice::CPU;
        mergeData.weightType = WeightType::LINEAR;
        mergeData.scales.clear();
        mergeData.mins.clear();
        mergeData.zeros.clear();
        mergeData.halfScales.clear();
        mergeData.perChannelsConfigs.clear();
        uint64_t compactNVFP4ScaleOffset = 0;
        for (auto &input : inputs) {
            auto it = weights.find(input);
            if (it == weights.end()) {
                continue;
            }
            if (mergeData.blockK == -1) {
                mergeData.blockK = it->second.blockK;
            }
            if (mergeData.blockM == -1) {
                mergeData.blockM = it->second.blockM;
            }
            bool compactNVFP4 =
                ((it->second.dataType == DataType::NVFP4 &&
                  it->second.scales.empty()) ||
                 it->second.dataType == DataType::NVFP4_BLOCK_16_E4M3) &&
                                it->second.blockK > 0 && it->second.blockM > 0 &&
                                it->second.dims.size() == 2;
            if (compactNVFP4 && inputs.size() > 1) {
                AssertInFastLLM(it->second.dims[0] % it->second.blockK == 0,
                                "Compact NVFP4 disk merge requires source rows aligned to blockK.");
            }
            for (auto part : it->second.diskWeightParts) {
                if (compactNVFP4 && part.isScalePart) {
                    part.scaleOffset += compactNVFP4ScaleOffset;
                }
                mergeData.diskWeightParts.push_back(part);
            }
            if (compactNVFP4) {
                compactNVFP4ScaleOffset += GetNVFP4ScaleBytes(it->second.dims[0], it->second.dims[1],
                                                              it->second.blockK, it->second.blockM);
            }
            mergeData.scales.insert(mergeData.scales.end(),
                                    it->second.scales.begin(),
                                    it->second.scales.end());
            mergeData.mins.insert(mergeData.mins.end(),
                                  it->second.mins.begin(),
                                  it->second.mins.end());
            mergeData.zeros.insert(mergeData.zeros.end(),
                                   it->second.zeros.begin(),
                                   it->second.zeros.end());
            mergeData.halfScales.insert(mergeData.halfScales.end(),
                                        it->second.halfScales.begin(),
                                        it->second.halfScales.end());
            mergeData.perChannelsConfigs.insert(mergeData.perChannelsConfigs.end(),
                                                it->second.perChannelsConfigs.begin(),
                                                it->second.perChannelsConfigs.end());
        }
        if (mergeData.dataType == DataType::DATA_GGUF_FORMAT && !inputs.empty()) {
            auto it = weights.find(inputs[0]);
            if (it != weights.end() && it->second.ggmlTensor != nullptr) {
                if (mergeData.ggmlTensor == nullptr) {
                    mergeData.ggmlTensor = (void*)(new ggml_tensor());
                }
                (*(ggml_tensor*)mergeData.ggmlTensor) = (*(ggml_tensor*)it->second.ggmlTensor);
                UpdateGGUFTensorShape((ggml_tensor*)mergeData.ggmlTensor, mergeData.dims);
                mergeData.ggmlType = ((ggml_tensor*)mergeData.ggmlTensor)->type;
                mergeData.isGGUFData = true;
                mergeData.expansionBytes = ggml_nbytes((ggml_tensor*)mergeData.ggmlTensor);
            }
        }
    }

    std::string Base64Decode(const std::string &encoded) {
        static const std::string base64_chars =
             "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "abcdefghijklmnopqrstuvwxyz"
             "0123456789+/";
        int in_len = encoded.size();
        int i = 0, j = 0, in_ = 0;
        char char_array_4[4], char_array_3[3];
        std::string ret = "";
        
        while (in_len-- && ( encoded[in_] != '=')) {
            char_array_4[i++] = encoded[in_]; in_++;
            if (i == 4) {
                for (i = 0; i < 4; i++)
                    char_array_4[i] = base64_chars.find(char_array_4[i]);
                char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
                char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
                char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];
                for (i = 0; (i < 3); i++)
                    ret.push_back(char_array_3[i]);
                i = 0;
            }
        }

        if (i) {
            for (j = i; j < 4; j++)
                char_array_4[j] = 0;

            for (j = 0; j < 4; j++)
                char_array_4[j] = base64_chars.find(char_array_4[j]);

            char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];

            for (j = 0; (j < i - 1); j++) ret.push_back(char_array_3[j]);
        }

        return ret;
    }

    void SplitString(const std::string &str, const std::set <char> &chars, std::vector <std::string> &ret) {
        ret.clear();
        std::string now = "";
        for (int i = 0; i < str.size(); i++) {
            if (chars.find(str[i]) == chars.end()) {
                now += str[i];
            } else {
                if (now != "") {
                    ret.push_back(now);
                    now = "";
                }
            }
        }
        if (now != "") {
            ret.push_back(now);
        }
    }

    static std::string HFTokenizerDirectory(const std::string &path) {
        if (!FileExists(path + "tokenizer.json") && FileExists(path + "tokenizer-compat/tokenizer.json"))
            return path + "tokenizer-compat/";
        return path;
    }

    void DealLLMTokenizerFromHFToModel(const std::string &path, basellm *model) {
        std::string error;
        std::string tokenizerConfigFile = path + "tokenizer_config.json";
        if (!fastllm::FileExists(tokenizerConfigFile)) {
            return;
        }
        auto tokenizerConfig = json11::Json::parse(ReadAllFile(tokenizerConfigFile), error);
        model->weight.tokenizer.SetTokenizerConfig(tokenizerConfig);
        std::string tokenizerClass = tokenizerConfig["tokenizer_class"].string_value();
        if (tokenizerClass == "PreTrainedTokenizerFast" || tokenizerClass == "Qwen2Tokenizer") {
        } else if (tokenizerClass == "ChatGLM4Tokenizer") {
            // 历史遗留问题
            model->bot_role = " ";
        }
    }

    void LoadLLMTokenizerFromHFToModel(const std::string &path, basellm *model) {
        std::string error;
        std::string tokenizerConfigFile = path + "tokenizer_config.json";
        auto tokenizerConfig = json11::Json::parse(ReadAllFile(tokenizerConfigFile), error);
        model->weight.tokenizer.SetTokenizerConfig(tokenizerConfig);
        if (!model->weight.tokenizer.chatTemplate.empty() && model->weight.dicts.find("chat_template") == model->weight.dicts.end())
            model->weight.AddDict("chat_template", model->weight.tokenizer.chatTemplate);
        std::string tokenizerClass = tokenizerConfig["tokenizer_class"].string_value();
        if (tokenizerClass == "PreTrainedTokenizerFast" || tokenizerClass == "TokenizersBackend" || tokenizerClass == "LlamaTokenizerFast"
            || tokenizerClass == "Qwen2Tokenizer"
            || tokenizerClass == "BloomTokenizer" || tokenizerClass == "ErnieChatTokenizer"
            || tokenizerClass == "LlamaTokenizer" || tokenizerClass == "CodeLlamaTokenizer"
            || tokenizerClass == "MiniCPMTokenizer"
            || tokenizerClass == "GemmaTokenizer" || tokenizerClass == "GemmaTokenizerFast") {
            // PreTrainedTokenizerFast
            std::string tokenizerFile = path + "tokenizer.json";
            if (!fastllm::FileExists(tokenizerFile)) {
#ifdef USE_SENTENCEPIECE
                tokenizerFile = path + "tokenizer.model";
                if (fastllm::FileExists(tokenizerFile)) {
                    std::string&& tokenizerProto = ReadAllFile(tokenizerFile);
                    model->weight.tokenizer.spProcessor = std::make_unique<sentencepiece::SentencePieceProcessor>();
                    model->weight.tokenizer.spProcessor->LoadFromSerializedProto(tokenizerProto);
                    return;
                }
#endif
                ErrorInFastLLM("Model with a supported tokenizer_class: " + tokenizerClass + "，but has no \"tokenizer.json\"!");
            }
            auto tokenizer = json11::Json::parse(ReadAllFile(tokenizerFile), error);
            if (model->model_struct == "deepseek_v41") {
                auto &native = model->weight.tokenizer;
                native.preTokenizer = "joyai-llm";
                native.addDummyPrefix = false;
                native.removeExtraWhitespaces = false;
                int rank = 0;
                for (const auto &merge : tokenizer["model"]["merges"].array_items()) {
                    const std::string pair = merge.is_string() ? merge.string_value() :
                        merge[0].string_value() + " " + merge[1].string_value();
                    native.bpeMergeRanks.emplace(pair, rank++);
                }
            }
            for (auto &it : tokenizer["model"]["vocab"].object_items()) {
                model->weight.AddTokenizerWord(it.first, it.second.int_value(), 1.0f);
            }
            std::map<std::string, int> spTokens;
            for (auto &it : tokenizer["added_tokens"].array_items()) {
                spTokens[it["content"].string_value()] = it["id"].int_value();
            }
            if (!spTokens.empty())
                model->weight.AddDict("tokenizer_has_special_tokens", "1");

            if (!tokenizer["decoder"].is_null() && !tokenizer["decoder"]["type"].is_null() && 
                tokenizer["decoder"]["type"].string_value() == "ByteLevel") {
                model->weight.tokenizer.byteAsChar = true;
                model->weight.AddDict("tokenizer_byte_as_char", "True");
            }
            model->weight.tokenizer.SetSpecialTokens(spTokens);
#ifdef USE_SENTENCEPIECE
        } else if (tokenizerClass == "PreTrainedTokenizer"
            || tokenizerClass == "InternLM2Tokenizer" || tokenizerClass == "InternLM3Tokenizer"
            || tokenizerClass == "Ernie4_5_Tokenizer") {
            std::string tokenizerFile = path + "tokenizer.model";
            std::string&& tokenizerProto = ReadAllFile(tokenizerFile);
            model->weight.tokenizer.spProcessor = std::make_unique<sentencepiece::SentencePieceProcessor>();
            model->weight.tokenizer.spProcessor->LoadFromSerializedProto(tokenizerProto);
            if (tokenizerClass == "InternLM2Tokenizer")
                model->eos_token_ids.insert(92542);
#endif
        } else if (tokenizerClass == "ChatGLM4Tokenizer") {
            // GLM4御用的分词
            std::vector <std::string> lines, line;
            SplitString(ReadAllFile(path + "tokenizer.model"), {'\r', '\n'}, lines);
            for (int i = 0; i < lines.size(); i++) {
                SplitString(lines[i], {' '}, line);
                model->weight.AddTokenizerWord(Base64Decode(line[0]), atoi(line[1].c_str()), 1.0f);
            }
            std::map<std::string, int> spTokens;
            for (auto &it : tokenizerConfig["added_tokens_decoder"].object_items()) {
                spTokens[it.second["content"].string_value()] = atoi(it.first.c_str());
            }
            model->weight.tokenizer.SetSpecialTokens(spTokens);
            model->weight.AddDict("tokenizer_has_special_tokens", "1");
            model->weight.AddDict("tokenizer_class", tokenizerClass);
            ((ChatGLMModel*)model)->tokenizerClass = tokenizerClass;

            // ChatGLM采用拼接token的方法，需要强行指定分割词的TokenID
            model->pre_prompt = "[gMASK]<sop>";
            model->user_role = ("<FLM_FIX_TOKEN_" + std::to_string(model->weight.tokenizer.GetTokenId("<|user|>"))  + ">\n");
            model->bot_role = ("<FLM_FIX_TOKEN_" + std::to_string(model->weight.tokenizer.GetTokenId("<|assistant|>")) + ">\n");
            model->history_sep = "";
            model->weight.tokenizer.type = Tokenizer::TokenizerType::QWEN;
            model->weight.tokenizer.chatTemplate = "";
        } else if (tokenizerClass == "QWenTokenizer" || tokenizerClass == "HYTokenizer" || tokenizerClass == "TikTokenTokenizer") {
            // tiktoken分词
            std::map<std::string,std::string> nameMap = {{"QWenTokenizer","qwen.tiktoken"},{"HYTokenizer","hy.tiktoken"},{"TikTokenTokenizer","tiktoken.model"}};
            std::vector <std::string> lines, line;
            SplitString(ReadAllFile(path + nameMap[tokenizerClass]), {'\n'}, lines);
            for (int i = 0; i < lines.size(); i++) {
                SplitString(lines[i], {' '}, line);
                model->weight.AddTokenizerWord(Base64Decode(line[0]), atoi(line[1].c_str()), 1.0f);
            }
            std::map<std::string, int> addedTokens;
            for (const auto &it : tokenizerConfig["added_tokens_decoder"].object_items()) {
                const std::string content = it.second["content"].string_value();
                if (!content.empty()) {
                    addedTokens[content] = std::atoi(it.first.c_str());
                }
            }
            if (!addedTokens.empty()) {
                model->weight.tokenizer.SetSpecialTokens(addedTokens);
                model->weight.AddDict("tokenizer_has_special_tokens", "1");
            }
            model->weight.tokenizer.type = Tokenizer::TokenizerType::QWEN;
            if (tokenizerClass == "QWenTokenizer") {
                // Qwen用的分词
                model->weight.tokenizer.chatTemplate = "";
                model->weight.dicts["im_start_id"] = std::to_string(lines.size() + 1);
                model->weight.dicts["im_end_id"] = std::to_string(lines.size() + 2);
            }
        } else {
            ErrorInFastLLM("Unsupport tokenizer_class: " + tokenizerClass);
        }
    }

    std::unique_ptr<basellm> CreateLLMModelFromHF(const std::string &modelPath, DataType linearDataType,
            int groupCnt, bool skipTokenizer, const std::string &modelConfig, const std::string &loraPath,
            bool weightOnly, bool useMoeDataType, DataType moeDataType, int moeGroupCnt,
            const std::string &dtypeConfigString, const ContextOptions &contextOptions) {
        return CreateLLMModelFromHF(modelPath, linearDataType, groupCnt, skipTokenizer, modelConfig,
                loraPath, weightOnly, useMoeDataType, moeDataType, moeGroupCnt, dtypeConfigString, contextOptions, false);
    }

    // 从hf文件夹读取分词
    static basellm *CreateLLMModelFromGGUFMetadata(const json11::Json &params, const std::string &arch);

    std::unique_ptr<basellm> CreateLLMTokenizerFromHF(const std::string &modelPath) {
        const bool isBasalt = IsBasaltFile(modelPath);
        if (isBasalt || StringEndWith(modelPath, ".gguf")) {
            json11::Json params;
            if (isBasalt) {
                params = ReadBasaltModel(modelPath, false).params;
            } else {
                json11::Json metadata;
                ReadGGUFMetaData(modelPath, metadata);
                params = metadata["params"];
            }
            return std::unique_ptr<basellm>(CreateLLMModelFromGGUFMetadata(
                params, params["general.architecture"].string_value()));
        }
        std::string error;
        std::string path = modelPath;
        if (path.back() != '/' || path.back() != '\\') {
            path += "/";
        }
        std::string configFile = path + "config.json";
        auto config = json11::Json::parse(ReadAllFile(configFile), error);
        basellm *model = CreateModelWithType(config["model_type"].string_value());
        LoadLLMTokenizerFromHFToModel(HFTokenizerDirectory(path), model);
        return std::unique_ptr<fastllm::basellm> (model);
    }

    // 将config中的内容递归地加入model->dict中
    void AddDictRecursion(basellm *model, const std::string &pre, const json11::Json &config) {
        for (auto &it : config.object_items()) {
            if (it.second.is_object()) {
                AddDictRecursion(model, pre + it.first + ".", it.second);
            } else {
                model->weight.AddDict(pre + it.first, it.second.is_string() ? it.second.string_value() : it.second.dump());
            }
        }
    }

    static std::map <DataType, int> DefaultGroupCnts = {
        {DataType::INT4_GROUP, 128},
        {DataType::INT2_GROUP, 128}, 
        {DataType::BASE3_GROUP, 128}
    };

    extern std::map <DataType, std::vector <std::string> > dataTypeNames;

    static bool ParseDataType(const std::string &weightName,
                              const std::vector<std::pair<std::string, std::string>> &dtypeRules,
                              DataType &dataType, int &groupCnt, int &ggmlType) {
        std::string matchedType = "";
        for (int i = 0; i < dtypeRules.size(); i++) {
            std::regex pattern(dtypeRules[i].first);
            if (std::regex_search(weightName, pattern)) {
                matchedType = dtypeRules[i].second;
            }
        }
        transform(matchedType.begin(), matchedType.end(), matchedType.begin(), ::tolower);

        ggmlType = -1;
        if (matchedType.size() >= 5 && matchedType.substr(0, 5) == "ggml_") {            
            static std::set <ggml_type> types = {
                GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0
            };
            dataType = DATA_GGUF_FORMAT;
            std::string type = matchedType.substr(5);
            for (ggml_type t : types) {
                std::string x = ggml_type_name(t);
                transform(x.begin(), x.end(), x.begin(), ::tolower);
                if (x == type) {
                    ggmlType = t;
                    break;
                }
            }

            if (ggmlType == -1) {
                ErrorInFastLLM("Failed: Unsupport type " + matchedType);
            }
        } else if (matchedType != "") {
            for (auto &it : dataTypeNames) {
                for (auto &dataTypeName : it.second) {
                    if (DefaultGroupCnts.find(it.first) != DefaultGroupCnts.end()) {
                        if (StringStartWith(matchedType, dataTypeName)) {
                            dataType = it.first;
                            if (matchedType != dataTypeName) {
                                groupCnt = std::atoi(matchedType.substr(dataTypeName.size()).c_str());
                            } else {
                                groupCnt = DefaultGroupCnts[it.first];
                            }
                        }
                    } else {
                        if (matchedType == dataTypeName) {
                            dataType = it.first;
                        }
                    }
                }
            }
        }
        return !matchedType.empty();
    }

    static bool IsExportLinearAutoDataType(DataType dataType) {
        return dataType == DATA_AUTO_LINEAR || dataType == DATA_AUTO_CONV;
    }

    static bool IsExportFp8DataType(DataType dataType) {
        return dataType == DataType::FP8_E4M3 ||
               dataType == DataType::FP8_E4M3_BLOCK_128 ||
               dataType == DataType::FP8_E4M3_PERCHANNEL;
    }

    static void ResolveExportDataTypeForTensor(const SafeTensorItem &tensor, bool isPackedFp4,
                                               DataType linearDataType, DataType oriDataType,
                                               DataType &dataType) {
        if (linearDataType == DataType::DATA_AUTO_SOURCE) {
            linearDataType = DataType::FLOAT16;
        }
        if (dataType == DataType::DATA_AUTO_SOURCE) {
            dataType = DataType::FLOAT16;
        } else if (dataType >= DATA_AUTO_NONE) {
            DataType autoType = dataType;
            dataType = IsExportLinearAutoDataType(autoType) ? linearDataType : oriDataType;
            if (isPackedFp4 && !IsExportLinearAutoDataType(autoType)) {
                dataType = DataType::NVFP4;
            }
        }
        if (isPackedFp4 && dataType >= DATA_AUTO_NONE) {
            dataType = DataType::NVFP4;
        }
        if (isPackedFp4 && IsExportFp8DataType(dataType)) {
            dataType = DataType::FLOAT16;
        } else if (tensor.dtype != "F8_E4M3" && dataType == DataType::FP8_E4M3) {
            dataType = DataType::FLOAT16;
        }
    }

    std::vector<std::string> GenerateGGUFFileList(const std::string& filename) {
        std::vector<std::string> fileList;
        
        // 正则表达式匹配文件名格式：基础名-当前序号-of-总数.扩展名
        std::regex pattern(R"(^(.+)-(\d+)-of-(\d+)\.(.+)$)");
        std::smatch matches;
        
        if (!std::regex_match(filename, matches, pattern)) {
            // 如果不匹配分片格式，返回原文件名
            fileList.push_back(filename);
            return fileList;
        }
        
        // 提取各部分
        std::string baseName = matches[1].str();
        int currentNum = std::stoi(matches[2].str());
        int totalNum = std::stoi(matches[3].str());
        std::string extension = matches[4].str();
        
        // 获取序号的位数（用于补零）
        int digits = matches[2].str().length();
        
        // 生成所有文件名
        for (int i = 1; i <= totalNum; ++i) {
            std::ostringstream oss;
            oss << baseName << "-" 
                << std::setfill('0') << std::setw(digits) << i 
                << "-of-" 
                << std::setfill('0') << std::setw(digits) << totalNum 
                << "." << extension;
            fileList.push_back(oss.str());
        }
        
        return fileList;
    }

    std::string ConvertGGUFTypeToFastllmType(const std::string &type) {
        static std::map <std::string, std::string> ggufTypeToFastllmTypeDict = {
            {"deepseek41", "deepseek_v41"}, {"deepseek_v41_text", "deepseek_v41"},
            {"inkling2_loop", "inkling2_loop"},
            {"qwen2", "qwen2"}, // llama
            {"qwen3moe", "qwen3_moe"}, {"qwen3_moe", "qwen3_moe"}, // qwen3_moe
            {"qwen35", "qwen3_5"}, {"qwen3_5", "qwen3_5"}, // qwen3.5
            {"qwen35moe", "qwen3_5_moe"}, {"qwen3_5_moe", "qwen3_5_moe"},
            {"qwen4exp", "qwen4_exp"}, {"hy_v4_flash", "hy_v4_flash"},
            {"glm4_moe", "glm4_moe"}, // glm4_moe
            {"glm-dsa", "glm_moe_dsa"}, {"glm_moe_dsa", "glm_moe_dsa"}, // glm_moe_dsa
            {"glm5next", "glm5_next"}, {"glm5-next", "glm5_next"},
            {"minimax_m2", "minimax_m2"}, // minimax_m2
            {"deepseek2", "deepseek_v2"}, {"deepseek_v2", "deepseek_v2"},  {"deepseek_v3", "deepseek_v2"} // deepseek_v2
        };
        if (ggufTypeToFastllmTypeDict.find(type) != ggufTypeToFastllmTypeDict.end()) {
            return ggufTypeToFastllmTypeDict[type];
        } else {
            printf("Warning: Can't convert type \"%s\", try use original type.\n", type.c_str());
            return type;
        }
    }

    static json11::Json GetGGUFArchParam(const json11::Json &params,
                                         const std::string &arch,
                                         const std::string &suffix) {
        std::string ggufArch = params["general.architecture"].string_value();
        if (ggufArch.empty()) {
            ggufArch = arch;
        }
        auto value = params[ggufArch + "." + suffix];
        if (value.is_null() && ggufArch != arch) {
            value = params[arch + "." + suffix];
        }
        return value;
    }

    static std::string GGUFJsonToDictValue(const json11::Json &value) {
        return value.is_string() ? value.string_value() : value.dump();
    }

    static void AddGGUFDictIfMissing(basellm *model, const std::string &key,
                                     const std::string &value) {
        if (model->weight.dicts.find(key) == model->weight.dicts.end()) {
            model->weight.AddDict(key, value);
        }
    }

    // Preserve architecture metadata under its standard suffix and translate
    // common GGUF names to the configuration names consumed by FastLLM model
    // classes. This keeps architecture-specific fields available without
    // duplicating every metadata entry in the model dictionary.
    static void LoadGGUFModelConfig(const json11::Json &params,
                                    const std::string &arch,
                                    basellm *model) {
        const std::string prefix = arch + ".";
        for (const auto &item : params.object_items()) {
            if (item.first.rfind(prefix, 0) == 0) {
                AddGGUFDictIfMissing(model, item.first.substr(prefix.size()),
                                     GGUFJsonToDictValue(item.second));
            }
        }

        AddGGUFDictIfMissing(model, "model_type",
                             ConvertGGUFTypeToFastllmType(arch));
        AddGGUFDictIfMissing(model, "gguf_architecture",
                             params["general.architecture"].string_value());

        auto addAlias = [&](const std::string &dictKey,
                            const std::string &ggufSuffix) {
            auto value = GetGGUFArchParam(params, arch, ggufSuffix);
            if (!value.is_null()) {
                AddGGUFDictIfMissing(model, dictKey,
                                     GGUFJsonToDictValue(value));
            }
        };
        const std::vector<std::pair<std::string, std::string> > aliases = {
            {"hidden_size", "embedding_length"},
            {"intermediate_size", "feed_forward_length"},
            {"max_position_embeddings", "context_length"},
            {"num_attention_heads", "attention.head_count"},
            {"num_key_value_heads", "attention.head_count_kv"},
            {"head_dim", "attention.key_length"},
            {"rms_norm_eps", "attention.layer_norm_rms_epsilon"},
            {"layer_norm_eps", "attention.layer_norm_epsilon"},
            {"rope_theta", "rope.freq_base"},
            {"rope_parameters.rope_theta", "rope.freq_base"},
            {"mtp_num_hidden_layers", "nextn_predict_layers"},
            {"num_experts", "expert_count"},
            {"n_routed_experts", "expert_count"},
            {"num_experts_per_tok", "expert_used_count"},
            {"moe_intermediate_size", "expert_feed_forward_length"},
            {"n_shared_experts", "expert_shared_count"},
            {"shared_expert_intermediate_size", "expert_shared_feed_forward_length"},
            {"first_k_dense_replace", "leading_dense_block_count"},
            {"routed_scaling_factor", "expert_weights_scale"},
            {"norm_topk_prob", "expert_weights_norm"},
            {"q_lora_rank", "attention.q_lora_rank"},
            {"kv_lora_rank", "attention.kv_lora_rank"},
            {"qk_rope_head_dim", "rope.dimension_count"},
            {"v_head_dim", "attention.value_length_mla"},
            {"linear_conv_kernel_dim", "ssm.conv_kernel"},
            {"linear_num_key_heads", "ssm.group_count"},
            {"linear_num_value_heads", "ssm.time_step_rank"},
            {"linear_key_head_dim", "ssm.state_size"},
        };
        for (const auto &alias : aliases) {
            addAlias(alias.first, alias.second);
        }

        if (model->model_struct == "hy_v4_flash") {
            const auto heads = GetGGUFArchParam(params, arch, "attention.head_count").array_items();
            AssertInFastLLM(!heads.empty() && heads.front().int_value() > 0, "Invalid HY4 GGUF head counts.");
            model->weight.AddDict("num_attention_heads", std::to_string(heads.front().int_value()));
        }
        if (model->model_struct == "deepseek_v41") {
            for (const auto &alias : std::vector<std::pair<std::string, std::string>>{
                     {"o_lora_rank", "attention.output_lora_rank"}, {"o_groups", "attention.output_group_count"},
                     {"sliding_window", "attention.sliding_window"}, {"compress_ratios", "attention.compress_ratios"},
                     {"compress_rope_theta", "attention.compress_rope_freq_base"},
                     {"index_n_heads", "attention.indexer.head_count"}, {"index_head_dim", "attention.indexer.key_length"},
                     {"index_topk", "attention.indexer.top_k"}, {"candidate_block_size", "attention.candidate_block_size"},
                     {"candidate_topk_blocks", "attention.candidate_topk_blocks"},
                     {"candidate_source_layer_id", "attention.candidate_source_layer_id"},
                     {"hc_mult", "hyper_connection.count"}, {"hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations"},
                     {"hc_eps", "hyper_connection.epsilon"}, {"scoring_func", "expert_scoring_func"},
                     {"engram_layer_ids", "engram.layer_ids"}, {"engram_num_embeddings", "engram.num_embeddings"},
                     {"rope_scaling.type", "rope.scaling.type"}, {"rope_scaling.factor", "rope.scaling.factor"},
                     {"rope_scaling.original_max_position_embeddings", "rope.scaling.original_context_length"},
                     {"rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast"},
                     {"rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow"}}) addAlias(alias.first, alias.second);
            const auto limits = GetGGUFArchParam(params, arch, "swiglu_clamp_exp").array_items();
            const auto sharedLimits = GetGGUFArchParam(params, arch, "swiglu_clamp_shexp").array_items();
            AssertInFastLLM(!limits.empty() && sharedLimits == limits &&
                std::all_of(limits.begin(), limits.end(), [&](const json11::Json &x) { return x == limits[0]; }),
                "DeepSeek V4.1 GGUF requires a uniform SwiGLU clamp.");
            AddGGUFDictIfMissing(model, "swiglu_limit", GGUFJsonToDictValue(limits[0]));
            LoadDeepSeekV41UpstreamGGUFConfig(model, params);
        }

        if (model->model_struct == "qwen4_exp") {
            for (const auto &alias : std::vector<std::pair<std::string, std::string>>{
                     {"hc_count", "hyper_connection.count"}, {"hc_lowrank", "hyper_connection.low_rank"},
                     {"indexer_n_heads", "attention.indexer.head_count"},
                     {"indexer_head_dim", "attention.indexer.key_length"},
                     {"indexer_budget", "attention.indexer.top_k"},
                     {"ngram_size", "ple.ngram_size"}, {"heads_per_ngram", "ple.heads_per_ngram"},
                     {"ple_conv_kernel_size", "ple.conv_kernel"}, {"ple_eos_token_id", "ple.eos_token_id"},
                     {"image_token_id", "ple.image_token_id"},
                     {"ple_layer_multipliers", "ple.layer_multipliers"},
                     {"ple_head_offsets", "ple.head_offsets"}, {"ple_head_vocab_sizes", "ple.head_vocab_sizes"}}) {
                addAlias(alias.first, alias.second);
            }
            const auto pleLayers = GetGGUFArchParam(params, arch, "ple.layers").array_items();
            AssertInFastLLM(pleLayers.size() == 1, "Qwen4 GGUF requires exactly one PLE layer.");
            AddGGUFDictIfMissing(model, "ple_layer_ids", "[" + std::to_string(pleLayers[0].int_value() + 1) + "]");
            AddGGUFDictIfMissing(model, "split_ngram_parts", "1");
            const int heads = (GetGGUFArchParam(params, arch, "ple.ngram_size").int_value() - 1) *
                GetGGUFArchParam(params, arch, "ple.heads_per_ngram").int_value();
            AddGGUFDictIfMissing(model, "ple_embed_dim", std::to_string(heads *
                GetGGUFArchParam(params, arch, "embedding_length_per_layer_input").int_value()));
            const auto ratios = GetGGUFArchParam(params, arch, "attention.compress_ratios").array_items();
            AssertInFastLLM(ratios.size() == (size_t)GetGGUFArchParam(params, arch, "block_count").int_value(),
                            "Qwen4 GGUF attention layout is incomplete.");
            std::vector<json11::Json> types;
            int ratio = 0;
            for (const auto &item : ratios) {
                const int current = item.int_value();
                AssertInFastLLM(current >= 0 && (current == 0 || ratio == 0 || current == ratio),
                                "Qwen4 GGUF has incompatible QSA compression ratios.");
                if (current > 0) ratio = current;
                types.emplace_back(current == 0 ? "linear_attention" : "full_attention");
            }
            AddGGUFDictIfMissing(model, "layer_types", json11::Json(types).dump());
            if (ratio > 0) AddGGUFDictIfMissing(model, "indexer_compress_ratio", std::to_string(ratio));
        }

        int blockCount = GetGGUFArchParam(params, arch, "block_count").int_value();
        int nextnLayers = GetGGUFArchParam(
            params, arch, "nextn_predict_layers").int_value();
        int mainLayerCount = blockCount;
        if (nextnLayers > 0 && nextnLayers < mainLayerCount) {
            mainLayerCount -= nextnLayers;
        }
        if (mainLayerCount > 0) {
            AddGGUFDictIfMissing(model, "num_hidden_layers",
                                 std::to_string(mainLayerCount));
            model->block_cnt = mainLayerCount;
        }

        if (model->model_struct == "glm5_next") {
            for (const auto &alias : std::vector<std::pair<std::string, std::string>>{
                    {"hc_mult", "hyper_connection.count"},
                    {"hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations"},
                    {"hc_eps", "hyper_connection.epsilon"},
                    {"linear_attn_config.num_heads", "attention.head_count"},
                    {"linear_attn_config.head_dim", "kda.head_dim"},
                    {"linear_attn_config.short_conv_kernel_size", "ssm.conv_kernel"},
                    {"linear_attn_config.gate_lower_bound", "kda.gate_lower_bound"},
                    {"index_n_heads", "attention.indexer.head_count"},
                    {"index_head_dim", "attention.indexer.key_length"},
                    {"index_topk", "attention.indexer.top_k"},
                    {"index_kpool", "attention.indexer.kpool"}}) {
                addAlias(alias.first, alias.second);
            }
            AddGGUFDictIfMissing(model, "num_nextn_predict_layers", std::to_string(nextnLayers));
            // This GGUF uses the per-layer KV-head array as its KDA/MLA mask,
            // including an appended NextN block. It is not a scalar GQA count.
            const auto heads = GetGGUFArchParam(params, arch, "attention.head_count_kv").array_items();
            AssertInFastLLM(heads.size() == (size_t)blockCount,
                "GLM-5.3 GGUF attention layer mask is incomplete.");
            std::vector<json11::Json> kda;
            for (int layer = 0; layer < mainLayerCount; ++layer) {
                AssertInFastLLM(heads[layer].is_number() &&
                    (heads[layer].int_value() == 0 || heads[layer].int_value() == 1),
                    "GLM-5.3 GGUF attention layer mask must contain 0 or 1.");
                if (heads[layer].int_value() == 0) kda.emplace_back(layer);
            }
            AddGGUFDictIfMissing(model, "linear_attn_config.kda_layers", json11::Json(kda).dump());
            if (model->weight.dicts["num_key_value_heads"].find('[') != std::string::npos) {
                model->weight.AddDict("num_key_value_heads", model->weight.dicts["num_attention_heads"]);
            }
            double clamp = -1;
            for (const char *key : {"swiglu_clamp_exp", "swiglu_clamp_shexp"}) {
                const auto values = GetGGUFArchParam(params, arch, key).array_items();
                AssertInFastLLM(values.size() == (size_t)blockCount,
                    "GLM-5.3 GGUF SwiGLU limits are incomplete.");
                for (const auto &value : values) {
                    if (clamp < 0) clamp = value.number_value();
                    AssertInFastLLM(value.is_number() && clamp > 0 && value.number_value() == clamp,
                        "GLM-5.3 GGUF requires a common positive SwiGLU limit.");
                }
            }
            AddGGUFDictIfMissing(model, "swiglu_limit", json11::Json(clamp).dump());
        }

        const auto &tokens = params["tokenizer.ggml.tokens"].array_items();
        if (!tokens.empty()) {
            AddGGUFDictIfMissing(model, "vocab_size",
                                 std::to_string(tokens.size()));
        } else {
            addAlias("vocab_size", "vocab_size");
        }

        auto ropeSections = GetGGUFArchParam(
            params, arch, "rope.dimension_sections").array_items();
        while (ropeSections.size() > 1 && ropeSections.back().int_value() == 0) {
            ropeSections.pop_back();
        }
        if (!ropeSections.empty()) {
            const std::string sections = json11::Json(ropeSections).dump();
            AddGGUFDictIfMissing(model, "mrope_section", sections);
            AddGGUFDictIfMissing(model, "rope_parameters.mrope_section", sections);
            // Qwen3.5's GGUF sections use the interleaved three-axis layout.
            if (model->model_struct == "qwen3_5") {
                AddGGUFDictIfMissing(model, "rope_parameters.mrope_interleaved", "true");
            }
        }

        int rotaryDim = GetGGUFArchParam(
            params, arch, "rope.dimension_count").int_value();
        int attentionKeyLength = GetGGUFArchParam(
            params, arch, "attention.key_length").int_value();
        if (rotaryDim > 0 && attentionKeyLength > 0) {
            const std::string factor = std::to_string(
                (double)rotaryDim / attentionKeyLength);
            AddGGUFDictIfMissing(model, "partial_rotary_factor", factor);
            AddGGUFDictIfMissing(model,
                                 "rope_parameters.partial_rotary_factor",
                                 factor);
        }
        AddGGUFDictIfMissing(model, "rope_parameters.rope_type", "default");

        int ssmInnerSize = GetGGUFArchParam(
            params, arch, "ssm.inner_size").int_value();
        int ssmValueHeads = GetGGUFArchParam(
            params, arch, "ssm.time_step_rank").int_value();
        if (ssmInnerSize > 0 && ssmValueHeads > 0 &&
            ssmInnerSize % ssmValueHeads == 0) {
            AddGGUFDictIfMissing(model, "linear_value_head_dim",
                                 std::to_string(ssmInnerSize / ssmValueHeads));
        }

        int qkMlaHeadDim = GetGGUFArchParam(
            params, arch, "attention.key_length_mla").int_value();
        if (qkMlaHeadDim > rotaryDim) {
            AddGGUFDictIfMissing(model, "qk_nope_head_dim",
                                 std::to_string(qkMlaHeadDim - rotaryDim));
        }
        auto gatingFunc = GetGGUFArchParam(
            params, arch, "expert_gating_func");
        if (!gatingFunc.is_null()) {
            AddGGUFDictIfMissing(model, "scoring_func",
                                 gatingFunc.int_value() == 2 ?
                                     "sigmoid" : "softmax");
        }
    }

    static void LoadGGUFTokenizer(const json11::Json &params,
                                  basellm *model) {
        const auto &tokenItems = params["tokenizer.ggml.tokens"].array_items();
        AssertInFastLLM(!tokenItems.empty(),
                        "GGUF has no tokenizer.ggml.tokens metadata.\n");
        const auto &scoreItems = params["tokenizer.ggml.scores"].array_items();
        const auto &typeItems = params["tokenizer.ggml.token_type"].array_items();
        const auto &mergeItems = params["tokenizer.ggml.merges"].array_items();
        const std::string tokenizerModel =
            params["tokenizer.ggml.model"].string_value();

        std::unordered_map<std::string, float> mergeScores;
        if (tokenizerModel == "gpt2") {
            model->weight.tokenizer.type = Tokenizer::TokenizerType::BPE;
            model->weight.tokenizer.preTokenizer = params["tokenizer.ggml.pre"].string_value();
            mergeScores.reserve(mergeItems.size());
            for (size_t i = 0; i < mergeItems.size(); i++) {
                const std::string &pair = mergeItems[i].string_value();
                if (model->weight.tokenizer.preTokenizer == "joyai-llm" || model->weight.tokenizer.preTokenizer == "hy_v4")
                    model->weight.tokenizer.bpeMergeRanks.emplace(pair, int(i));
                const size_t separator = pair.find(' ', 1);
                if (separator == std::string::npos) {
                    continue;
                }
                mergeScores[pair.substr(0, separator) +
                            pair.substr(separator + 1)] = -(float)i;
            }
            model->weight.tokenizer.byteAsChar = true;
            model->weight.tokenizer.addDummyPrefix = false;
            model->weight.tokenizer.removeExtraWhitespaces = false;
            model->weight.AddDict("tokenizer_byte_as_char", "True");
            model->weight.AddDict("tokenizer_add_dummy_prefix", "False");
            model->weight.AddDict("tokenizer_remove_extra_whitespaces", "False");
        } else if (tokenizerModel == "llama" || tokenizerModel == "t5") {
            model->weight.tokenizer.type = Tokenizer::TokenizerType::UNIGRAM;
            model->weight.tokenizer.byteAsChar = false;
        } else if (tokenizerModel == "bert") {
            model->weight.tokenizer.type = Tokenizer::TokenizerType::BERT;
            model->weight.tokenizer.addDummyPrefix = false;
            model->weight.tokenizer.removeExtraWhitespaces = false;
        } else {
            printf("Warning: tokenizer.ggml.model = %s is not explicitly "
                   "supported; using the generic longest-match tokenizer.\n",
                   tokenizerModel.c_str());
            model->weight.tokenizer.type = Tokenizer::TokenizerType::NORMAL;
        }

        ReportModelLoadProgress("tokenizer", 0,
                                std::max<size_t>(1, tokenItems.size()));
        std::map<std::string, int> specialTokens;
        for (size_t i = 0; i < tokenItems.size(); i++) {
            const std::string &token = tokenItems[i].string_value();
            float score = i < scoreItems.size() ?
                (float)scoreItems[i].number_value() : 1.0f;
            auto mergeScore = mergeScores.find(token);
            if (mergeScore != mergeScores.end()) {
                score = mergeScore->second;
            }
            model->weight.AddTokenizerWord(token, (int)i, score);
            if (i < typeItems.size()) {
                int tokenType = typeItems[i].int_value();
                if (tokenType == 3 || tokenType == 4) {
                    specialTokens[token] = (int)i;
                }
            }
            if (i + 1 == tokenItems.size() ||
                (i + 1) * 100 / tokenItems.size() !=
                    i * 100 / tokenItems.size()) {
                ReportModelLoadProgress("tokenizer", i + 1,
                                        tokenItems.size());
            }
        }

        auto addSpecialId = [&](const std::string &name,
                                const std::string &dictName,
                                bool isEndToken) {
            auto value = params["tokenizer.ggml." + name + "_token_id"];
            if (!value.is_number()) {
                return;
            }
            int id = value.int_value();
            if (id < 0 || id >= (int)tokenItems.size()) {
                return;
            }
            specialTokens[tokenItems[id].string_value()] = id;
            if (!dictName.empty()) {
                model->weight.AddDict(dictName, std::to_string(id));
            }
            if (isEndToken) {
                model->eos_token_ids.insert(id);
            }
        };
        addSpecialId("bos", "bos_token_id", false);
        addSpecialId("eos", "eos_token_id", true);
        addSpecialId("eot", "", true);
        addSpecialId("eom", "", true);
        addSpecialId("unknown", "unk_token_id", false);
        addSpecialId("padding", "pad_token_id", false);
        addSpecialId("separator", "sep_token_id", false);
        addSpecialId("mask", "mask_token_id", false);
        addSpecialId("fim_pre", "", false);
        addSpecialId("fim_suf", "", false);
        addSpecialId("fim_mid", "", false);
        addSpecialId("fim_pad", "", false);
        if (!specialTokens.empty()) {
            model->weight.tokenizer.SetSpecialTokens(specialTokens);
            model->weight.AddDict("tokenizer_has_special_tokens", "1");
        }

        auto addSpacePrefix = params["tokenizer.ggml.add_space_prefix"];
        if (addSpacePrefix.is_bool()) {
            model->weight.tokenizer.addDummyPrefix =
                addSpacePrefix.bool_value();
            model->weight.AddDict("tokenizer_add_dummy_prefix",
                                  addSpacePrefix.bool_value() ? "True" : "False");
        }
        auto removeExtra =
            params["tokenizer.ggml.remove_extra_whitespaces"];
        if (removeExtra.is_bool()) {
            model->weight.tokenizer.removeExtraWhitespaces =
                removeExtra.bool_value();
            model->weight.AddDict("tokenizer_remove_extra_whitespaces",
                                  removeExtra.bool_value() ? "True" : "False");
        }
        if (!params["tokenizer.chat_template"].is_null()) {
            model->weight.tokenizer.chatTemplate =
                params["tokenizer.chat_template"].string_value();
            model->weight.AddDict("chat_template",
                                  model->weight.tokenizer.chatTemplate);
        }
    }

    static basellm *CreateLLMModelFromGGUFMetadata(
        const json11::Json &params, const std::string &arch) {
        basellm *model = CreateModelWithType(ConvertGGUFTypeToFastllmType(arch));
        LoadGGUFModelConfig(params, arch, model);
        if (auto *inkling = dynamic_cast<Inkling2Model *>(model)) inkling->ConfigureGGUF(params);
        LoadGGUFTokenizer(params, model);

        auto setInt = [&](const std::string &key, int &target) {
            auto it = model->weight.dicts.find(key);
            if (it != model->weight.dicts.end()) {
                target = std::atoi(it->second.c_str());
            }
        };
        setInt("num_attention_heads", model->num_attention_heads);
        model->num_key_value_heads = model->num_attention_heads;
        setInt("num_key_value_heads", model->num_key_value_heads);
        setInt("hidden_size", model->embed_dim);
        setInt("max_position_embeddings", model->max_positions);
        auto rmsNorm = model->weight.dicts.find("rms_norm_eps");
        if (rmsNorm != model->weight.dicts.end()) {
            model->rms_norm_eps = std::atof(rmsNorm->second.c_str());
        }
        return model;
    }

    static int GetGGUFMainLayerCount(const json11::Json &params,
                                     const std::string &arch,
                                     const basellm *model) {
        if (model == nullptr) {
            return -1;
        }

        int blockCount = GetGGUFArchParam(
            params, arch, "block_count").int_value();
        if (blockCount <= 0) {
            blockCount = model->block_cnt;
        }
        if (blockCount <= 0) {
            return -1;
        }

        int nextnPredictLayers = GetGGUFArchParam(
            params, arch, "nextn_predict_layers").int_value();
        if (nextnPredictLayers > 0 && blockCount > nextnPredictLayers) {
            return blockCount - nextnPredictLayers;
        }
        return blockCount;
    }

    static int ParseLayerIndex(const std::string &name,
                               const std::string &prefix,
                               size_t *separatorPos = nullptr) {
        if (!StartWith(name, prefix)) {
            return -1;
        }
        size_t pos = prefix.size();
        int layerId = 0;
        bool hasLayerId = false;
        while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
            hasLayerId = true;
            const int digit = name[pos] - '0';
            if (layerId > (INT_MAX - digit) / 10) {
                return -1;
            }
            layerId = layerId * 10 + digit;
            pos++;
        }
        if (!hasLayerId || pos >= name.size() || name[pos] != '.') {
            return -1;
        }
        if (separatorPos != nullptr) {
            *separatorPos = pos;
        }
        return layerId;
    }

    static bool IsGGUFTaskBeyondMainLayers(const std::string &weightName,
                                           int mainLayerCount) {
        if (mainLayerCount < 0) {
            return false;
        }
        static const std::vector<std::string> prefixes = {
            "model.layers.", "model.language_model.layers."
        };
        for (const auto &prefix : prefixes) {
            const int layerId = ParseLayerIndex(weightName, prefix);
            if (layerId >= 0) {
                return layerId >= mainLayerCount;
            }
        }
        return false;
    }

    static bool RemapQwen35GGUFMtpTask(ReadGGUFTask &task,
                                       int mainLayerCount,
                                       int mtpLayerCount) {
        if (mainLayerCount < 0 || mtpLayerCount <= 0) {
            return false;
        }

        const std::string &sourceName = task.tensor.name;
        static const std::string sourcePrefix = "blk.";
        size_t separatorPos = 0;
        const int sourceLayer = ParseLayerIndex(
            sourceName, sourcePrefix, &separatorPos);
        if (sourceLayer < mainLayerCount ||
            sourceLayer >= mainLayerCount + mtpLayerCount) {
            return false;
        }

        // The four NextN-only tensors are already mapped to their canonical
        // mtp.* root names by the architecture rules above.  The rest of the
        // optional block follows the normal decoder-layer naming convention;
        // only its layer namespace has to become relative to the MTP stack.
        if (sourceName.compare(
                separatorPos + 1, strlen("nextn."), "nextn.") == 0) {
            return StartWith(task.name, "mtp.");
        }

        const std::string targetPrefix = "model.language_model.layers." +
            std::to_string(sourceLayer) + ".";
        if (!StartWith(task.name, targetPrefix)) {
            return false;
        }
        const int mtpLayer = sourceLayer - mainLayerCount;
        task.name = "mtp.layers." + std::to_string(mtpLayer) + "." +
            task.name.substr(targetPrefix.size());
        return true;
    }

    struct ExternalMtpReadTask {
        SafeTensorItem *tensor = nullptr;
        SafeTensorItem *scale = nullptr;
        DataType sourceDataType = DataType::FLOAT32;
        DataType targetDataType = DataType::FLOAT32;
        bool linear = false;
    };

    static std::string ParentDirectoryWithSlash(const std::string &path) {
        size_t pos = path.find_last_of("/\\");
        if (pos == std::string::npos) {
            return "./";
        }
        return path.substr(0, pos + 1);
    }

    static std::set<std::string> FindExternalMtpSafeTensorFiles(
            const std::string &externalMtpPath, std::string &configPath) {
        std::set<std::string> files;
        const bool exactSafeTensor = FileExists(externalMtpPath) &&
            StringEndWith(externalMtpPath, ".safetensors");
        std::string directory;
        if (exactSafeTensor) {
            files.insert(externalMtpPath);
            directory = ParentDirectoryWithSlash(externalMtpPath);
        } else {
            directory = externalMtpPath;
            if (!directory.empty() && directory.back() != '/' &&
                directory.back() != '\\') {
                directory += "/";
            }
            const std::string mtpFile = directory + "mtp.safetensors";
            if (FileExists(mtpFile)) {
                files.insert(mtpFile);
            } else {
                const std::string indexFile =
                    directory + "model.safetensors.index.json";
                AssertInFastLLM(FileExists(indexFile),
                                "External MTP checkpoint has neither "
                                "mtp.safetensors nor a safetensors index: " +
                                externalMtpPath);
                std::string error;
                auto index = json11::Json::parse(
                    ReadAllFile(indexFile), error)["weight_map"];
                AssertInFastLLM(error.empty() && index.is_object(),
                                "Failed to parse external MTP safetensors index.");
                for (const auto &item : index.object_items()) {
                    if (StartWith(item.first, "mtp.")) {
                        files.insert(directory + item.second.string_value());
                    }
                }
            }
        }
        configPath = directory + "config.json";
        AssertInFastLLM(FileExists(configPath),
                        "External MTP checkpoint has no adjacent config.json: " +
                        externalMtpPath);
        AssertInFastLLM(!files.empty(),
                        "External MTP checkpoint contains no mtp.* tensors: " +
                        externalMtpPath);
        for (const auto &file : files) {
            AssertInFastLLM(FileExists(file),
                            "External MTP safetensors file is missing: " + file);
        }
        return files;
    }

    static json11::Json GetExternalMtpTextConfig(
            const std::string &configPath) {
        std::string error;
        json11::Json config = json11::Json::parse(
            ReadAllFile(configPath), error);
        AssertInFastLLM(error.empty() && config.is_object(),
                        "Failed to parse external MTP config.json.");
        json11::Json textConfig = config["text_config"];
        if (!textConfig.is_object()) {
            textConfig = config;
        }
        const std::string modelType = textConfig["model_type"].string_value();
        AssertInFastLLM(modelType == "qwen3_5" ||
                            modelType == "qwen3_5_text",
                        "External MTP checkpoint must use the Qwen3.5 architecture.");
        return textConfig;
    }

    static void ValidateExternalMtpCheckpoint(
            basellm *model, const json11::Json &textConfig,
            const SafeTensors &safeTensors) {
        auto requireConfigInt = [&](const std::string &key) {
            int value = textConfig[key].int_value();
            AssertInFastLLM(value > 0,
                            "External MTP config is missing " + key + ".");
            return value;
        };
        auto targetDictInt = [&](const std::string &key) {
            auto it = model->weight.dicts.find(key);
            return it == model->weight.dicts.end() ? 0 :
                atoi(it->second.c_str());
        };
        auto requireMatchingConfigInt = [&](const std::string &key,
                                            int targetValue) {
            const int draftValue = requireConfigInt(key);
            AssertInFastLLM(
                draftValue == targetValue,
                "External MTP config is incompatible with the GGUF target: " +
                    key + " is " + std::to_string(draftValue) +
                    ", expected " + std::to_string(targetValue) + ".");
        };
        requireMatchingConfigInt("hidden_size", model->embed_dim);
        requireMatchingConfigInt("num_hidden_layers", model->block_cnt);
        requireMatchingConfigInt("num_attention_heads",
                                 model->num_attention_heads);
        // Qwen3_5Model keeps its own KV-head member. With --ori, the base
        // class member can still have its default value after InitParams().
        const int configuredKvHeads = targetDictInt("num_key_value_heads");
        const int kvHeads = configuredKvHeads > 0 ? configuredKvHeads :
            model->num_attention_heads;
        requireMatchingConfigInt("num_key_value_heads",
                                 kvHeads);
        requireMatchingConfigInt("head_dim", model->head_dim);
        requireMatchingConfigInt("vocab_size", targetDictInt("vocab_size"));
        requireMatchingConfigInt("intermediate_size",
                                 targetDictInt("intermediate_size"));

        const int hidden = model->embed_dim;
        const int heads = model->num_attention_heads;
        const int headDim = model->head_dim;
        const int intermediate = targetDictInt("intermediate_size");
        auto requireShape = [&](const std::string &name,
                                const std::vector<int> &shape) {
            auto it = safeTensors.itmeDict.find(name);
            AssertInFastLLM(it != safeTensors.itmeDict.end() &&
                                it->second.intShape == shape,
                            "External MTP weight is missing or has an "
                            "incompatible shape: " + name);
        };
        requireShape("mtp.fc.weight", {hidden, hidden * 2});
        requireShape("mtp.pre_fc_norm_embedding.weight", {hidden});
        requireShape("mtp.pre_fc_norm_hidden.weight", {hidden});
        requireShape("mtp.norm.weight", {hidden});
        requireShape("mtp.layers.0.input_layernorm.weight", {hidden});
        requireShape("mtp.layers.0.post_attention_layernorm.weight", {hidden});
        requireShape("mtp.layers.0.self_attn.q_proj.weight",
                     {heads * headDim * 2, hidden});
        requireShape("mtp.layers.0.self_attn.k_proj.weight",
                     {kvHeads * headDim, hidden});
        requireShape("mtp.layers.0.self_attn.v_proj.weight",
                     {kvHeads * headDim, hidden});
        requireShape("mtp.layers.0.self_attn.o_proj.weight",
                     {hidden, heads * headDim});
        requireShape("mtp.layers.0.self_attn.q_norm.weight", {headDim});
        requireShape("mtp.layers.0.self_attn.k_norm.weight", {headDim});
        requireShape("mtp.layers.0.mlp.gate_proj.weight", {intermediate, hidden});
        requireShape("mtp.layers.0.mlp.up_proj.weight", {intermediate, hidden});
        requireShape("mtp.layers.0.mlp.down_proj.weight", {hidden, intermediate});
    }

    static void ValidateDFlashContextExtension(const basellm &model) {
        // Draft Q/K interact only with draft K inside its local window. Their
        // RoPE need not match the target's partial M-RoPE/YaRN. Keep the draft
        // checkpoint frequencies; target verification uses the target plan.
        auto require = [](bool ok, const std::string &reason) {
            if (!ok) throw std::invalid_argument("DFlash context extension: " + reason);
        };
        auto read = [&](const std::string &key) {
            auto it = model.weight.dicts.find("dflash." + key);
            if (it == model.weight.dicts.end()) return json11::Json();
            std::string error;
            auto value = json11::Json::parse(it->second, error);
            return error.empty() ? value : json11::Json(it->second);
        };
        auto integer = [&](const std::string &key) {
            auto value = read(key);
            require(value.is_number() && value.int_value() > 0 &&
                        value.number_value() == value.int_value(),
                    key + " must be a positive integer");
            return value.int_value();
        };
        require(model.model_struct == "qwen3_5", "requires a Qwen3.5 target");
        const int layers = integer("num_hidden_layers");
        const int window = integer("sliding_window");
        require(window <= integer("max_position_embeddings"),
                "sliding_window exceeds the draft's native context");
        auto types = read("layer_types");
        require(types.is_array() && (int)types.array_items().size() == layers,
                "requires an explicit sliding-attention layout for every draft layer");
        for (const auto &type : types.array_items()) {
            require(type.string_value() == "sliding_attention",
                    "full-attention draft layers are not supported with target YaRN");
        }
        auto sliding = read("use_sliding_window");
        require(sliding.is_null() || (sliding.is_bool() && sliding.bool_value()),
                "sliding attention must be enabled");
        for (const std::string &prefix : {"rope_parameters.", "rope_scaling."}) {
            for (const std::string &key : {"rope_type", "type"}) {
                auto value = read(prefix + key);
                require(value.is_null() || value.string_value() == "default",
                        "only the draft's native default RoPE is supported");
            }
            for (const std::string &key : {"factor", "partial_rotary_factor"}) {
                auto value = read(prefix + key);
                require(value.is_null() || (value.is_number() && value.number_value() == 1),
                        "scaled or partial draft RoPE is not supported");
            }
            require(read(prefix + "mrope_section").is_null(),
                    "draft M-RoPE is not supported");
        }
        auto partial = read("partial_rotary_factor");
        require(partial.is_null() || (partial.is_number() && partial.number_value() == 1),
                "partial draft RoPE is not supported");
    }

    std::unique_ptr<basellm> CreateLLMModelFromGGUFFile(
            const std::string &fileName, const std::string &originalPath,
            const std::string &externalMtpPath,
            const std::string &mmprojPath) {
        return CreateLLMModelFromGGUFFile(fileName, originalPath, externalMtpPath,
                                          mmprojPath, {});
    }

    std::unique_ptr<basellm> CreateLLMModelFromGGUFFile(
            const std::string &fileName, const std::string &originalPath,
            const std::string &externalMtpPath, const std::string &mmprojPath,
            const ContextOptions &contextOptions) {
        std::vector <ReadGGUFTask> readGGUFTasks;
        std::map <std::string, ReadGGUFTask*> readGGUFTaskDict;
        std::unique_ptr<SafeTensors> dflashSafeTensors;
        std::map<std::string, std::pair<SafeTensorItem*, DataType> > dflashReadTaskDict;
        std::unique_ptr<SafeTensors> externalMtpSafeTensors;
        std::map<std::string, ExternalMtpReadTask> externalMtpReadTaskDict;
        const bool isBasalt = IsBasaltFile(fileName);
        std::vector<std::string> ggufFileNames = isBasalt ? std::vector<std::string>{fileName} : GenerateGGUFFileList(fileName);
        AssertInFastLLM(ggufFileNames.size() > 0, "0 gguf file found!");

        BasaltModel basalt;
        json11::Json params;
        if (isBasalt) {
            basalt = ReadBasaltModel(fileName, true);
            params = basalt.params;
            readGGUFTasks = std::move(basalt.weights);
        } else {
            json11::Json config;
            ReadGGUFMetaData(ggufFileNames[0], config);
            params = config["params"];
        }
        std::string arch = params["general.architecture"].string_value();        
        if (arch == "deepseek41" && !params["deepseek41.ple.layers"].is_null() &&
            ggufFileNames.size() > 1 && !FileExists(ggufFileNames.back())) {
            // ISTA distributes the final Engram shard under a shared filename.
            // Accept it without requiring users to create a per-build symlink.
            const std::string shared = ParentDirectoryWithSlash(ggufFileNames[0]) +
                "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";
            if (FileExists(shared)) {
                json11::Json last;
                ReadGGUFMetaData(shared, last);
                AssertInFastLLM(last["params"]["split.no"].int_value() == (int)ggufFileNames.size() - 1 &&
                    last["params"]["split.count"].int_value() == (int)ggufFileNames.size() &&
                    last["params"]["split.tensors.count"] == params["split.tensors.count"],
                    "DeepSeek V4.1 upstream GGUF: shared Engram is not the matching final shard.");
                ggufFileNames.back() = shared;
            }
        }
        printf("Load model from files:\n");
        for (const auto &s : ggufFileNames) {
            printf("%s\n", s.c_str());
        }

        std::unique_ptr<basellm> modelOwner;
        basellm *model = nullptr;
        std::string path = originalPath;
        std::vector <std::string> tensors;
        if (path != "") {
            // Load from original config
            if (path.back() != '/' || path.back() != '\\') {
                path += "/";
            }
            std::string error;
            std::string configFile = path + "config.json";
            auto config = json11::Json::parse(ReadAllFile(configFile), error);

            // 1. 创建网络基本信息
            std::string modelType;
            if (!config["model_type"].is_null()) {
                modelType = config["model_type"].string_value();
            } else {
                modelType = config["architectures"].array_items()[0].string_value();
            }
            arch = modelType;
            model = CreateModelWithType(modelType);
            modelOwner.reset(model);
            AddDictRecursion(model, "", config);
            if (model->model_struct == "deepseek_v41" || model->model_struct == "qwen4_exp") {
                // Hash tables and on-disk projection layouts come from the GGUF even with --ori.
                if (model->model_struct == "qwen4_exp") {
                    arch = params["general.architecture"].string_value();
                    AssertInFastLLM(arch == "qwen4exp", "Original Qwen4 configuration does not match the GGUF.");
                }
                LoadGGUFModelConfig(params, params["general.architecture"].string_value(), model);
            }
            // 设置eos_token_id
            const auto tokenizerPath = HFTokenizerDirectory(path);
            if (config["eos_token_id"].is_null()) {
                auto tokenizer = json11::Json::parse(ReadAllFile(tokenizerPath + "tokenizer.json"), error);
                if (error == "") {
                    std::string tokenizerConfigFile = tokenizerPath + "tokenizer_config.json";
                    auto tokenizerConfig = json11::Json::parse(ReadAllFile(tokenizerConfigFile), error);
                    std::string eos_token = tokenizerConfig["eos_token"].string_value();
// printf("eos_token = %s\n", eos_token.c_str());
                    for (auto added_token : tokenizer["added_tokens"].array_items()) {
                        if (added_token["content"] == eos_token) {
                            model->eos_token_ids.insert(added_token["id"].int_value());
                        }
                    }
                }
            } else if (config["eos_token_id"].is_array()) {
                for (auto &it : config["eos_token_id"].array_items()) {
                    model->eos_token_ids.insert(it.int_value()); 
                }
            } else {
                model->eos_token_id = config["eos_token_id"].int_value();
            }
            std::string generatetionConfigFile = path + "generation_config.json";
            if (FileExists(generatetionConfigFile)) {
                auto generation_config = json11::Json::parse(ReadAllFile(generatetionConfigFile), error);
                for (auto &it : generation_config.object_items()) {
                    if ("eos_token_id" == it.first && it.second.type() == json11::Json::ARRAY)
                        continue;
                    model->weight.AddDict(it.first, it.second.is_string() ? it.second.string_value() : it.second.dump());
                }
                // 更新eos_token_id
                if (generation_config["eos_token_id"].is_array()) {
                    for (auto &it : generation_config["eos_token_id"].array_items()) {
                        model->eos_token_ids.insert(it.int_value());
                    }
                }
            }

            // 2. 读取分词
            ReportModelLoadProgress("tokenizer", 0, 1);
            DealLLMTokenizerFromHFToModel(tokenizerPath, model);
            ReportModelLoadProgress("tokenizer", 1, 1);
        } else {
            // Load params from gguf
            printf("general.architecture = %s\n", arch.c_str());
            printf("general.name = %s\n", params["general.name"].string_value().c_str());
            model = CreateLLMModelFromGGUFMetadata(params, arch);
            modelOwner.reset(model);
            if (!mmprojPath.empty() && model->model_struct == "qwen3_5") {
                const size_t slash = fileName.find_last_of("/\\");
                const std::string ggufDir =
                    slash == std::string::npos ? "." : fileName.substr(0, slash);
                const std::string adjacentConfig = ggufDir + "/config.json";
                if (FileExists(adjacentConfig)) {
                    std::string adjacentConfigError;
                    auto adjacentConfigJson = json11::Json::parse(
                        ReadAllFile(adjacentConfig), adjacentConfigError);
                    AssertInFastLLM(
                        adjacentConfigError.empty(),
                        "Failed to parse adjacent config " + adjacentConfig +
                            ": " + adjacentConfigError);
                    AddDictRecursion(model, "", adjacentConfigJson);
                    printf("Use adjacent model config: %s\n",
                           adjacentConfig.c_str());
                }
            }
            printf("Load block_cnt = %d\n", model->block_cnt);
            printf("Load num_attention_heads = %d\n",
                   model->num_attention_heads);
            printf("Load num_key_value_heads = %d\n",
                   model->num_key_value_heads);
            printf("Load embed_dim = %d\n", model->embed_dim);
            printf("Load max_positions = %d\n", model->max_positions);
            printf("Load rms_norm_eps = %f\n", model->rms_norm_eps);
        }

        json11::Json externalMtpTextConfig;
        const bool externalMtpGGUF = !externalMtpPath.empty() &&
            StringEndWith(externalMtpPath, ".gguf");
        const bool externalDsparkGGUF = externalMtpGGUF && model->model_struct == "deepseek_v41";
        bool rawQwenMtpNorms = false;
        std::vector<ReadGGUFTask> inklingDraftTasks;
        auto *inkling = dynamic_cast<Inkling2Model *>(model);
        if (externalMtpGGUF && inkling) {
            inkling->ConfigureDraftGGUF(externalMtpPath, inklingDraftTasks);
        } else if (externalDsparkGGUF) {
            AppendDeepSeekV41GGUFAux(model, params, externalMtpPath, false, readGGUFTasks);
        } else if (externalMtpGGUF) {
            AssertInFastLLM(model->model_struct == "qwen4_exp",
                "External MTP GGUF requires a Qwen4-Exp target.");
            json11::Json mtpMetadata;
            ReadGGUFMetaData(externalMtpPath, mtpMetadata);
            const auto &draft = mtpMetadata["params"];
            const auto &draftArch = draft["general.architecture"].string_value();
            rawQwenMtpNorms = draftArch == "qwen4exp-mtp";
            AssertInFastLLM(rawQwenMtpNorms || draftArch == "qwen4exp",
                            "External Qwen4 MTP GGUF has an incompatible architecture.");
            const int layer = params["qwen4exp.block_count"].int_value();
            if (!rawQwenMtpNorms) {
                AssertInFastLLM(layer > 0 && draft["qwen4exp.block_count"].int_value() == layer + 1 &&
                                draft["qwen4exp.nextn_predict_layers"].int_value() == 1,
                                "External Qwen4 MTP GGUF must contain one draft layer after the target.");
                for (const char *key : {"embedding_length", "expert_count", "expert_feed_forward_length",
                         "hyper_connection.count", "attention.head_count", "attention.head_count_kv",
                         "attention.key_length", "attention.indexer.head_count", "attention.indexer.key_length"}) {
                    const std::string field = std::string("qwen4exp.") + key;
                    AssertInFastLLM(draft[field] == params[field], "Qwen4 MTP GGUF mismatch: " + field);
                }
            }
            const std::string layerPrefix = "model.language_model.layers." + std::to_string(layer) + ".";
            std::vector<ReadGGUFTask> mtpTasks;
            AppendGGUFTasks(model->model_struct, externalMtpPath, mtpTasks);
            AssertInFastLLM(!mtpTasks.empty(), "External MTP GGUF has no tensors.");
            bool hasInput = false;
            for (auto &task : mtpTasks) {
                if (rawQwenMtpNorms) {
                    AssertInFastLLM(StartWith(task.tensor.name, "mtp."), "Unexpected Qwen4 MTP tensor: " + task.tensor.name);
                } else {
                    // Upstream also exports a copy of the target embedding and vocabulary head.
                    if (task.tensor.name == "token_embd.weight" || task.tensor.name == "output.weight") continue;
                    AssertInFastLLM(StartWith(task.name, layerPrefix), "Unexpected Qwen4 draft layer: " + task.tensor.name);
                    const auto suffix = task.name.substr(layerPrefix.size());
                    task.name = StartWith(suffix, "nextn.") ? "mtp." + suffix.substr(6) : "mtp.layers.0." + suffix;
                }
                hasInput |= task.name == "mtp.eh_proj.weight" || task.name == "mtp.fc_embedding.weight";
                readGGUFTasks.push_back(std::move(task));
            }
            AssertInFastLLM(hasInput, "External Qwen4 MTP GGUF is missing its input projection.");
            printf("[Fastllm] GGUF target: loading Qwen4 MTP GGUF from %s\n", externalMtpPath.c_str());
        } else if (!externalMtpPath.empty()) {
            AssertInFastLLM(
                model->model_struct == "qwen3_5" ||
                    ConvertGGUFTypeToFastllmType(arch) == "qwen3_5",
                "External MTP currently requires a Qwen3.5 GGUF target model.");
            std::string externalMtpConfigPath;
            std::set<std::string> externalMtpFiles =
                FindExternalMtpSafeTensorFiles(
                    externalMtpPath, externalMtpConfigPath);
            externalMtpTextConfig =
                GetExternalMtpTextConfig(externalMtpConfigPath);
            const int externalMtpLayers =
                externalMtpTextConfig["mtp_num_hidden_layers"].int_value();
            AssertInFastLLM(
                externalMtpLayers == 1,
                "FastLLM currently supports one external Qwen3.5 MTP layer.");
            model->weight.AddDict("mtp_num_hidden_layers",
                                  std::to_string(externalMtpLayers));
            externalMtpSafeTensors.reset(
                new SafeTensors(externalMtpFiles));
            printf("[Fastllm] GGUF target: loading external MTP from %s\n",
                   externalMtpPath.c_str());
        }

        std::string dflashPath;
        const char *dflashPathEnv = std::getenv("FASTLLM_DFLASH_MODEL_PATH");
        if (dflashPathEnv != nullptr && dflashPathEnv[0] != '\0') {
            dflashPath = dflashPathEnv;
            if (dflashPath.back() != '/' && dflashPath.back() != '\\') {
                dflashPath += "/";
            }
        }
        if (!dflashPath.empty()) {
            AssertInFastLLM(externalMtpSafeTensors == nullptr,
                            "MTP and DFlash cannot be enabled together.");
            AssertInFastLLM(
                model->model_struct == "qwen3_5" ||
                    model->model_struct == "qwen4_exp" ||
                    ConvertGGUFTypeToFastllmType(arch) == "qwen3_5" ||
                    ConvertGGUFTypeToFastllmType(arch) == "qwen4_exp",
                "DFlash requires a supported Qwen target.");

            std::string dflashConfigError;
            auto dflashConfig = json11::Json::parse(
                ReadAllFile(dflashPath + "config.json"), dflashConfigError);
            AssertInFastLLM(dflashConfigError.empty(),
                            "Failed to parse DFlash config.json.");
            bool dflashArchitecture = false;
            for (const auto &architecture :
                 dflashConfig["architectures"].array_items()) {
                dflashArchitecture |=
                    architecture.string_value() == "DFlash2DraftModel";
            }
            AssertInFastLLM(dflashArchitecture,
                            "The draft checkpoint is not DFlash2DraftModel.");
            AddDictRecursion(model, "dflash.", dflashConfig);
            model->weight.AddDict("dflash.model_path", dflashPath);

            std::set<std::string> dflashFiles;
            std::string dflashIndexFile =
                dflashPath + "model.safetensors.index.json";
            if (!FileExists(dflashIndexFile)) {
                AssertInFastLLM(
                    FileExists(dflashPath + "model.safetensors"),
                    "DFlash checkpoint has no model.safetensors: " +
                        dflashPath);
                dflashFiles.insert(dflashPath + "model.safetensors");
            } else {
                std::string dflashIndexError;
                auto dflashIndex = json11::Json::parse(
                    ReadAllFile(dflashIndexFile),
                    dflashIndexError)["weight_map"];
                AssertInFastLLM(dflashIndexError.empty(),
                                "Failed to parse DFlash safetensors index.");
                for (const auto &item : dflashIndex.object_items()) {
                    dflashFiles.insert(dflashPath + item.second.string_value());
                }
            }
            dflashSafeTensors.reset(new SafeTensors(dflashFiles));
            printf("[Fastllm] GGUF target: loading external DFlash2 from %s\n",
                   dflashPath.c_str());
        }

        arch = ConvertGGUFTypeToFastllmType(arch);
        AssertInFastLLM((arch == "hy_v4_flash") == (params["general.architecture"].string_value() == "hy_v4_flash"),
                        "HY4 GGUF architecture does not match the original model configuration.");
        if (arch == "deepseek_v41") {
            model->weight.AddDict("model_directory", ParentDirectoryWithSlash(ggufFileNames[0]));
        }
        // Preserve the source-format marker with --ori too: GLM's GGUF
        // decay and split MLA projections still need layout restoration.
        if (arch == "glm5_next") {
            model->weight.AddDict("gguf_architecture", params["general.architecture"].string_value());
        }
        int ggufMainLayerCount = GetGGUFMainLayerCount(params, arch, model);
        int ggufMtpLayerCount = GetGGUFArchParam(
            params, arch, "nextn_predict_layers").int_value();

        // Preserve the legacy GGUF path unless context options were requested.
        if (contextOptions.maxLength > 0 || !contextOptions.ropeScaling.empty()) {
            if (originalPath.empty()) {
                for (const auto &alias : std::vector<std::pair<std::string, std::string>>{
                         {"rope_parameters.rope_type", "rope.scaling.type"},
                         {"rope_parameters.factor", "rope.scaling.factor"},
                         {"rope_parameters.original_max_position_embeddings", "rope.scaling.original_context_length"}}) {
                    auto value = GetGGUFArchParam(params, arch, alias.second);
                    if (!value.is_null()) {
                        model->weight.AddDict(alias.first, GGUFJsonToDictValue(value));
                    }
                }
            }
            model->ConfigureContext(contextOptions);
            if (model->YarnConfig() && !dflashPath.empty()) {
                ValidateDFlashContextExtension(*model);
            }
        }

        if (!mmprojPath.empty() && arch == "deepseek_v41") {
            AppendDeepSeekV41GGUFAux(model, params, mmprojPath, true, readGGUFTasks);
        }
        if (!mmprojPath.empty() && arch == "qwen4_exp")
            ConfigureQwen4GGUFVision(*model, mmprojPath, params["qwen4exp.embedding_length"].int_value());
        // 3.0 更新模型信息
        model->InitParams();
        if (model->contextPlan.configured) {
            model->max_positions = model->contextPlan.effectiveLength;
        }
        if (externalMtpSafeTensors != nullptr) {
            ValidateExternalMtpCheckpoint(
                model, externalMtpTextConfig, *externalMtpSafeTensors);
        }

        std::set <std::string> allWeightNames; // 所有创建了的weight name
        std::set <std::string> allFinishNames; // 转换好的weight name

        ReportModelLoadProgress("weights_prepare", 0, 1);
        if (!isBasalt) {
            for (const auto &s : ggufFileNames) AppendGGUFTasks(arch, s, readGGUFTasks);
        }
        if (arch == "qwen4_exp") PrepareQwen4GGUFTasks(params, readGGUFTasks);
        if (inkling) {
            inkling->PrepareGGUF(readGGUFTasks);
            if (!inklingDraftTasks.empty()) inkling->LoadDraftGGUF(inklingDraftTasks);
        }
        if (arch == "hy_v4_flash") {
            auto *hy = dynamic_cast<Hy4FlashModel *>(model);
            AssertInFastLLM(hy && hy->UsesHostExperts(), "HY4 GGUF requires hybrid expert placement.");
            hy->ImportGGUF(params, readGGUFTasks);
            hy->OnModelWeightsLoaded();
            return modelOwner;
        }
        if (arch == "deepseek_v41" && params["deepseek41.engram.present"].bool_value()) {
            const std::string name = params["deepseek41.engram.file"].string_value();
            AssertInFastLLM(!name.empty() && name.find_first_of("/\\") == std::string::npos &&
                            name != "." && name != "..", "Invalid DeepSeek V4.1 Engram filename.");
            const std::string engramPath = ParentDirectoryWithSlash(ggufFileNames[0]) + name;
            json11::Json engram;
            ReadGGUFMetaData(engramPath, engram);
            AssertInFastLLM(engram["params"]["general.architecture"].string_value() == "deepseek41-engram" &&
                !params["deepseek41.engram.source"].string_value().empty() &&
                engram["params"]["deepseek41.engram.source"] == params["deepseek41.engram.source"],
                "DeepSeek V4.1 GGUF Engram source does not match the backbone.");
            AppendGGUFTasks(arch, engramPath, readGGUFTasks);
            for (const auto &task : readGGUFTasks)
                if (task.name.find(".engram.embed.") != std::string::npos)
                    model->ngramWeights.insert(task.name);
        }
        if (arch == "deepseek_v41")
            PrepareDeepSeekV41UpstreamGGUFTasks(model, params, readGGUFTasks);
        if (!mmprojPath.empty() && arch != "deepseek_v41") {
            AssertInFastLLM(
                model->model_struct == "qwen3_5" || model->model_struct == "qwen4_exp",
                "Expected a Qwen GGUF target for this vision projector.");
            std::vector<std::string> mmprojFileNames =
                GenerateGGUFFileList(mmprojPath);
            AssertInFastLLM(
                !mmprojFileNames.empty(),
                "No mmproj GGUF file found: " + mmprojPath);
            printf("Load multimodal projector from files:\n");
            for (auto &s : mmprojFileNames) {
                printf("%s\n", s.c_str());
                AppendGGUFTasks("qwen3_5_mmproj", s, readGGUFTasks);
            }
        }
        if (!mmprojPath.empty() && arch == "deepseek_v41") {
            std::set<std::string> backboneRouting;
            for (const auto &task : readGGUFTasks)
                if (task.fileName != mmprojPath && StringEndWith(task.name, ".ffn.gate.bias_vl"))
                    backboneRouting.insert(task.name);
            // A complete backbone already contains these tensors. Never enqueue
            // two concurrent loads into the same weight when using an augmented projector.
            readGGUFTasks.erase(std::remove_if(readGGUFTasks.begin(), readGGUFTasks.end(),
                [&](const ReadGGUFTask &task) {
                    return task.fileName == mmprojPath && backboneRouting.count(task.name);
                }), readGGUFTasks.end());
            std::set<std::string> names;
            for (const auto &task : readGGUFTasks) names.insert(task.name);
            for (int layer = 0; layer < ggufMainLayerCount; ++layer) {
                const std::string name = "layers." + std::to_string(layer) + ".ffn.gate.bias_vl";
                AssertInFastLLM(names.count(name),
                    "DeepSeek V4.1 GGUF image input requires " + name +
                    ". This text-only backbone needs an mmproj containing the original vision routing biases.");
            }
        }
        uint64_t totalLoadBytes = 0;
        const auto nvfp4Scales = arch == "qwen3_5" ? TakeGGUFNVFP4Scales(readGGUFTasks) :
            std::move(basalt.expertScales);
        const char *glmMtp = std::getenv("FASTLLM_GLM5_NEXT_ENABLE_MTP");
        const int loadedLayerCount = ggufMainLayerCount +
            (arch == "glm5_next" && glmMtp && std::atoi(glmMtp) > 0 ? ggufMtpLayerCount : 0);
        for (int i = 0; i < readGGUFTasks.size(); i++) {
            if (model->model_struct == "qwen4_exp" &&
                readGGUFTasks[i].name == "model.language_model.ple_embedding.weight") {
                const auto layers = GetGGUFArchParam(params, arch, "ple.layers").array_items();
                readGGUFTasks[i].name = "model.language_model.layers." +
                    std::to_string(layers[0].int_value()) + ".ple.ple_embedding.ngram_embedding.shard_0.weight";
                model->ngramWeights.insert(readGGUFTasks[i].name);
            }
            bool isEmbeddedMtpTask = false;
            if (arch == "qwen3_5") {
                isEmbeddedMtpTask = RemapQwen35GGUFMtpTask(
                    readGGUFTasks[i], ggufMainLayerCount,
                    ggufMtpLayerCount);
            }
            if (isEmbeddedMtpTask && externalMtpSafeTensors != nullptr) {
                continue;
            }
            std::string &weightName = readGGUFTasks[i].name;
            if (IsGGUFTaskBeyondMainLayers(weightName, loadedLayerCount)) {
                continue;
            }
            tensors.push_back(weightName);
            allWeightNames.insert(weightName);
            model->weight.AddEmptyWeight(weightName, {1}, DataType::FLOAT32);
            readGGUFTasks[i].weight = &model->weight.weight[weightName];
            // External draft and vision tensors can share this loader with the target.
            readGGUFTasks[i].weight->isBasaltWeight = isBasalt && readGGUFTasks[i].fileName == fileName;
            // Qwen4's pre-load callback chooses eager TP vs deferred GGUF
            // layout restoration before any payload has been imported.
            if (model->model_struct == "qwen4_exp") {
                readGGUFTasks[i].weight->isGGUFData = true;
            }
            readGGUFTaskDict[readGGUFTasks[i].name] = &readGGUFTasks[i];
            totalLoadBytes += ggml_nbytes(&readGGUFTasks[i].tensor);
        }
        if (externalMtpSafeTensors != nullptr) {
            auto externalMtpTensorNames =
                externalMtpSafeTensors->GetSortedItemNames();
            auto externalMtpTensorMap =
                model->GetTensorMap(externalMtpTensorNames);
            for (const auto &tensorName : externalMtpTensorNames) {
                if (!StartWith(tensorName, "mtp.") ||
                    IsSafeTensorQuantAuxTensorName(
                        *externalMtpSafeTensors, tensorName)) {
                    continue;
                }
                auto tensorIt =
                    externalMtpSafeTensors->itmeDict.find(tensorName);
                AssertInFastLLM(
                    tensorIt != externalMtpSafeTensors->itmeDict.end(),
                    "External MTP tensor metadata is missing: " + tensorName);
                auto mapIt = externalMtpTensorMap.find(tensorName);
                AssertInFastLLM(
                    mapIt != externalMtpTensorMap.end() &&
                        mapIt->second.size() == 1,
                    "External MTP tensor has no unique FastLLM mapping: " +
                    tensorName);
                const std::string &weightName = mapIt->second[0].first;
                AssertInFastLLM(
                    allWeightNames.find(weightName) == allWeightNames.end(),
                    "Duplicate target/MTP weight name: " + weightName);

                SafeTensorItem &tensor = tensorIt->second;
                ExternalMtpReadTask task;
                task.tensor = &tensor;
                task.linear = model->weight.GetWeightType(weightName) ==
                    WeightType::LINEAR;
                DataType sourceDataType;
                AssertInFastLLM(
                    GetSafeTensorSourceDataType(
                        tensor.dtype, sourceDataType),
                    "Unsupported external MTP safetensors dtype " +
                        tensor.dtype + " for " + tensorName + ".");
                if (sourceDataType == DataType::FP8_E4M3) {
                    AssertInFastLLM(
                        task.linear,
                        "External MTP only supports FP8 for linear weights: " +
                            tensorName);
                    std::string scaleName = FindSafeTensorScaleTensorName(
                        *externalMtpSafeTensors, tensorName);
                    AssertInFastLLM(!scaleName.empty(),
                                    "External FP8 MTP weight has no scale: " +
                                    tensorName);
                    task.scale = &externalMtpSafeTensors->itmeDict[scaleName];
                    task.sourceDataType = DataType::FP8_E4M3;
                    task.targetDataType = DataType::FP8_E4M3;
                } else {
                    // Match the native HF loader's default policy: keep
                    // floating-point linears in FP16 and expand parameter
                    // tensors such as norms to FP32.
                    task.sourceDataType = task.linear ? sourceDataType :
                                                        DataType::FLOAT32;
                    task.targetDataType = task.linear ? DataType::FLOAT16 :
                                                        DataType::FLOAT32;
                }

                tensors.push_back(weightName);
                allWeightNames.insert(weightName);
                model->weight.AddEmptyWeight(
                    weightName, tensor.intShape, task.targetDataType);
                externalMtpReadTaskDict[weightName] = task;
                totalLoadBytes += tensor.bytes +
                    (task.scale == nullptr ? 0 : task.scale->bytes);
            }
        }
        if (dflashSafeTensors != nullptr) {
            auto dflashTensorNames = dflashSafeTensors->GetSortedItemNames();
            auto dflashTensorMap = model->GetTensorMap(dflashTensorNames);
            for (const auto &tensorName : dflashTensorNames) {
                auto mapIt = dflashTensorMap.find(tensorName);
                if (mapIt == dflashTensorMap.end() || mapIt->second.empty()) {
                    continue;
                }
                auto tensorIt = dflashSafeTensors->itmeDict.find(tensorName);
                AssertInFastLLM(tensorIt != dflashSafeTensors->itmeDict.end(),
                                "DFlash tensor metadata is missing: " + tensorName);
                for (const auto &mapped : mapIt->second) {
                    const std::string &weightName = mapped.first;
                    DataType dataType = mapped.second;
                    AssertInFastLLM(
                        dataType == DataType::FLOAT32 ||
                            dataType == DataType::FLOAT16 ||
                            dataType == DataType::BFLOAT16,
                        "GGUF external DFlash only supports floating-point draft weights.");
                    AssertInFastLLM(
                        allWeightNames.find(weightName) == allWeightNames.end(),
                        "Duplicate target/DFlash weight name: " + weightName);
                    tensors.push_back(weightName);
                    allWeightNames.insert(weightName);
                    model->weight.AddEmptyWeight(
                        weightName, tensorIt->second.intShape, dataType);
                    dflashReadTaskDict[weightName] =
                        std::make_pair(&tensorIt->second, dataType);
                    totalLoadBytes += tensorIt->second.bytes;
                }
            }
            AssertInFastLLM(!dflashReadTaskDict.empty(),
                            "No DFlash tensors were mapped for the GGUF target.");
        }
        if (model->model_struct == "deepseek_v41") {
            // Register V4.1 activation boundaries and streaming PP placement;
            // GGUF keeps its own tensor types and import mapping.
            model->GetTensorMap(tensors);
        }
        model->OnWeightsCreated(allWeightNames);
        const WeightMergeIndex mergeIndex = BuildWeightMergeIndex(model->weightMergeRules);
        ReportModelLoadProgress("weights_prepare", 1, 1);
        std::stable_sort(tensors.begin(), tensors.end(),
                         [&](const std::string &a, const std::string &b) {
                             return model->GetWeightLoadPriority(a, {}) <
                                    model->GetWeightLoadPriority(b, {});
                         });

        int threadNum = std::min(16, std::max(4, (int)GetAlivePool()->threads.size()));
        std::mutex locker;
        int cnt = 0;
        uint64_t completedLoadBytes = 0;
        ReportModelLoadProgress("weights_load", 0, std::max<size_t>(1, tensors.size()),
                                0, totalLoadBytes);
        if (tensors.empty()) {
            ReportModelLoadProgress("weights_load", 1, 1);
        }

        // A serial group is one model-defined unit (for example, a decoder
        // layer). Read its tensors in parallel, then let the model upload and
        // release that group before any tensors from the next group are read.
        // Publication and callbacks keep their existing ordering under locker.
        auto finishMergedWeight = [&](const WeightMergeRuleSingle &rule, Data &mergeData) {
            if (mergeData.dims.size() == 2) {
#ifdef USE_TFACC
                try {
                    if (model->ShouldRegisterSpecialWeightForDeviceType(rule.output, "tfacc")) {
                        mergeData.weightSum.resize(1);
                        RegisterFastllmData(&mergeData, rule.type);
                    }
                } catch (...) {
                }
#endif
#if defined(USE_NUMAS)
                try {
                    if (mergeData.numasData.empty() && model->ShouldRegisterSpecialWeightForDeviceType(rule.output, "numa")) {
                        mergeData.weightSum.resize(1);
                        RegisterNumas(&mergeData, rule.type);
                    }
                } catch (...) {
                }
#endif
                model->MoveSpecialWeightToCudaIfNeeded(rule.output, mergeData);
            }
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
            // The GGUF loader concatenates gate and up rows before their original Data objects
            // are published. Carry both archive planes in the same order as the merged weight.
            if (mergeData.isBasaltWeight && !basalt.denseI8.empty() && rule.type == "linearSwiglu" && rule.inputs.size() == 2 &&
                mergeData.dataType == DATA_GGUF_FORMAT && mergeData.ggmlType == GGML_TYPE_Q6_K) {
                auto projection = [&](const std::string &name) -> const BasaltI8Projection * {
                    const auto task = readGGUFTaskDict.find(name);
                    if (task == readGGUFTaskDict.end() || task->second->tensor.type != GGML_TYPE_Q6_K ||
                        task->second->replaceType != GGUFWeightReplaceRule::GGUFWeightReplaceDirect) return nullptr;
                    const auto found = basalt.denseI8.find(task->second->tensor.name);
                    return found == basalt.denseI8.end() ? nullptr : &found->second;
                };
                const auto *gate = projection(rule.inputs[0]), *up = projection(rule.inputs[1]);
                if (gate && up) RegisterBasaltI8Pair(mergeData, *gate, *up);
            }
#endif
            allFinishNames.insert(rule.output);
            model->OnWeightLoaded(rule.output, allFinishNames);
            for (const auto &input : rule.inputs) model->weight.weight.erase(input);
        };
        std::unordered_map<std::string, size_t> mergeOutputUses;
        for (const auto &group : model->weightMergeRules)
            for (const auto &rule : group.rules) ++mergeOutputUses[rule.output];
#ifdef USE_NUMAS
        const bool planHostImport = HostMoeServingImport(*model);
        auto prepareGgufHostWeight = [](Data &weight, const std::string &type) {
            if (!weight.cpuData || weight.isFake || weight.isDiskWeight || weight.mapFile ||
                weight.dims.size() != 2 || weight.dims[0] % GetNumasMoeShardCount() != 0 ||
                weight.dataType != DATA_GGUF_FORMAT) return;
            weight.weightSum.resize(1);
            RegisterNumas(&weight, type);
        };
#endif
        auto loadGGUFWeights = [&](const std::vector<std::string> &loadTensors) {
            if (loadTensors.empty()) {
                return;
            }
            // Resolve stable element addresses before workers mutate the map
            // through weight merging. Importing distinct tensors stays parallel.
            std::vector<Data *> loadWeights;
            loadWeights.reserve(loadTensors.size());
            for (const auto &name : loadTensors) loadWeights.push_back(&model->weight.weight.at(name));
            struct LoadJob {
                size_t index;
                const WeightMergeRuleSingle *merge = nullptr;
                std::vector<const ReadGGUFTask*> inputs;
                std::vector<int> dims;
                uint64_t bytes = 0;
#ifdef USE_NUMAS
                bool registerHost = false;
#endif
            };
            std::unordered_map<std::string, size_t> positions;
            for (size_t i = 0; i < loadTensors.size(); ++i) positions.emplace(loadTensors[i], i);
            std::vector<bool> claimed(loadTensors.size(), false);
            std::vector<LoadJob> jobs;
            for (size_t i = 0; i < loadTensors.size(); ++i) {
                if (claimed[i]) continue;
                LoadJob job;
                job.index = i;
                const auto &matches = FindWeightMergeRules(mergeIndex, loadTensors[i]);
                if (matches.size() == 1) {
                    const auto &group = model->weightMergeRules[matches.front()];
                    // Coupled rules/shared inputs and cross-group dependencies
                    // must retain the general loader's completion semantics.
                    if (group.rules.size() == 1) {
                        const auto &rule = group.rules.front();
                        bool eligible = rule.inputs.size() >= 2 &&
                            group.allInputs.size() == rule.inputs.size() &&
                            mergeOutputUses.at(rule.output) == 1 &&
                            FindWeightMergeRules(mergeIndex, rule.output).empty() &&
                            model->weight.weight.find(rule.output) == model->weight.weight.end();
                        for (const auto &name : rule.inputs) {
                            auto pos = positions.find(name);
                            auto task = readGGUFTaskDict.find(name);
                            if (!eligible || pos == positions.end() || claimed[pos->second] ||
                                task == readGGUFTaskDict.end() || FindWeightMergeRules(mergeIndex, name).size() != 1 ||
                                mergeOutputUses.find(name) != mergeOutputUses.end()) {
                                eligible = false;
                                break;
                            }
                            const Data &weight = *loadWeights[pos->second];
                            if (weight.cpuData != nullptr || weight.cudaData != nullptr ||
                                !weight.numasData.empty() || weight.expansionSize != 0 ||
                                weight.ggmlTensor != nullptr || weight.dataDevice != DataDevice::CPU ||
                                weight.isFake || weight.isDiskWeight || weight.multiDeviceData ||
                                weight.group != -1 || weight.groupCnt != -1 ||
                                weight.blockK != -1 || weight.blockM != -1 ||
                                weight.perChannelAxis != -1 || !weight.perChannelsConfigs.empty() ||
                                !weight.zeros.empty() || !weight.scales.empty() || !weight.mins.empty() ||
                                !weight.halfScales.empty() ||
                                GetDiskLazyWeightType(model, name, ggml_nbytes(&task->second->tensor),
                                                      mergeIndex) != WeightType::NONE) {
                                eligible = false;
                                break;
                            }
                            job.inputs.push_back(task->second);
                        }
                        if (eligible && GetGGUFDirectMergeLayout(job.inputs, job.dims, job.bytes)) {
                            job.merge = &rule;
                            for (const auto &name : rule.inputs) claimed[positions.at(name)] = true;
                        }
                    }
                }
                if (job.merge == nullptr) job.inputs.clear();
#ifdef USE_NUMAS
                if (planHostImport) {
                    const std::string &name = job.merge ? job.merge->output : loadTensors[i];
                    const auto special = model->specialWeights.find(name);
                    const bool routed = job.merge ? job.merge->type == "linearSwiglu" &&
                        job.merge->inputs.size() == 2 && model->moeLinears.count(job.merge->inputs[0]) &&
                        model->moeLinears.count(job.merge->inputs[1]) :
                        matches.empty() && !mergeOutputUses.count(name) && model->moeLinears.count(name);
                    job.registerHost = routed && special != model->specialWeights.end() &&
                        (job.merge || special->second == "linearColumn") &&
                        DeviceNameMatchesType(DirectHostMoeDevice(*model, name), "numa") &&
                        model->ShouldRegisterSpecialWeightForDeviceType(name, "numa");
                }
#endif
                claimed[i] = true;
                jobs.push_back(std::move(job));
            }
            const int workers = std::min(threadNum, (int)jobs.size());
            std::atomic<size_t> nextJob{0};
            std::atomic<bool> cancelled{false};
            std::exception_ptr loadError;
            std::vector<std::thread> threads;
            for (int worker = 0; worker < workers; worker++) {
                threads.emplace_back([&]() {
                    auto loadJob = [&](const LoadJob &job) {
                        const size_t i = job.index;
                        const auto &weightName = loadTensors[i];
                        uint64_t tensorBytes = 0;
                        std::unique_ptr<uint8_t[]> mergedBuffer;
                        if (job.merge != nullptr) {
                            // Fill each final slice exactly once. Only publication
                            // touches the shared map; allocation and I/O are parallel.
                            mergedBuffer.reset(new uint8_t[job.bytes]);
                            for (const auto *input : job.inputs) {
                                const uint64_t bytes = ggml_nbytes(&input->tensor);
                                ReadGGUFTensorBytes(input->fileName, input->offset,
                                                   mergedBuffer.get() + tensorBytes, bytes);
                                tensorBytes += bytes;
                            }
                        } else if (readGGUFTaskDict.find(weightName) != readGGUFTaskDict.end()) {
                            auto *task = readGGUFTaskDict[weightName];
                            tensorBytes = ggml_nbytes(&task->tensor);
                            const WeightType diskType = GetDiskLazyWeightType(model, weightName, tensorBytes, mergeIndex);
                            if (diskType != WeightType::NONE && task->tensor.type != GGML_TYPE_MXFP4 &&
                                task->tensor.type != GGML_TYPE_NVFP4 &&
                                task->replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect) {
                                SetDiskGGUFWeightMeta(*task->weight, task->tensor, task->fileName, task->offset);
                                task->weight->weightType = diskType;
                            } else {
                                const auto scale = nvfp4Scales.find(task->tensor.name);
                                WeightImportGGUFTensor(task->weight, &task->tensor, task->fileName, task->offset,
                                                       task->replaceType, scale == nvfp4Scales.end() ? 1.f : scale->second);
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
                                const bool denseQ6 = task->tensor.type == GGML_TYPE_Q6_K &&
                                    task->replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect;
                                const bool archiveHc = task->tensor.type == GGML_TYPE_Q8_0 &&
                                    task->replaceType == GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8;
                                if (task->weight->isBasaltWeight && (denseQ6 || archiveHc) && !basalt.denseI8.empty()) {
                                    auto it = basalt.denseI8.find(task->tensor.name);
                                    if (it != basalt.denseI8.end() &&
                                        task->weight->dims == std::vector<int>{it->second.out, it->second.in})
                                        RegisterBasaltI8Projection(*task->weight, it->second);
                                }
#endif
                            }
                        } else if (externalMtpReadTaskDict.find(weightName) !=
                                   externalMtpReadTaskDict.end()) {
                            auto &task = externalMtpReadTaskDict[weightName];
                            SafeTensorItem *tensor = task.tensor;
                            tensorBytes = tensor->bytes +
                                (task.scale == nullptr ? 0 : task.scale->bytes);
                            if (task.sourceDataType == DataType::FP8_E4M3) {
                                AssertInFastLLM(task.scale != nullptr,
                                                "External FP8 MTP task has no scale.");
                                task.scale->CreateBuffer(DataType::FLOAT32);
                                tensor->CreateBufferWithScale(
                                    DataType::FP8_E4M3, *task.scale);
                            } else {
                                tensor->CreateBuffer(task.sourceDataType);
                            }
                            loadWeights[i]->CreateFromOriData(
                                WeightType::AUTO, task.sourceDataType,
                                tensor->buffer,
                                tensor->minsBuffer, tensor->scalesBuffer,
                                -1, tensor->blockK, tensor->blockM);
                            if (task.linear) {
                                loadWeights[i]->CalcWeightSum();
                            }
                            tensor->ClearBuffer();
                            if (task.scale != nullptr) {
                                task.scale->ClearBuffer();
                            }
                        } else if (dflashReadTaskDict.find(weightName) !=
                                   dflashReadTaskDict.end()) {
                            auto &task = dflashReadTaskDict[weightName];
                            SafeTensorItem *tensor = task.first;
                            DataType dataType = task.second;
                            tensorBytes = tensor->bytes;
                            tensor->CreateBuffer(dataType);
                            loadWeights[i]->CreateFromOriData(
                                WeightType::AUTO, dataType, tensor->buffer,
                                nullptr, nullptr, -1, -1, -1);
                            tensor->ClearBuffer();
                        }
                        // The private map node keeps the Data address stable for arena owners.
                        if (job.merge != nullptr) {
                            decltype(model->weight.weight) ready;
                            const auto type = job.inputs.front()->tensor.type;
                            Data &merged = ready[job.merge->output];
                            merged.dataType = type == GGML_TYPE_F32 ? DataType::FLOAT32 :
                                type == GGML_TYPE_F16 ? DataType::FLOAT16 : DataType::DATA_GGUF_FORMAT;
                            if (merged.dataType == DataType::DATA_GGUF_FORMAT) merged.ggmlType = type;
                            merged.Resize(job.dims);
                            merged.name = job.merge->output;
                            merged.isModelWeight = true;
                            merged.isBasaltWeight = isBasalt;
                            merged.isGGUFData = true;
                            merged.expansionSize = merged.Count(0);
                            merged.expansionBytes = job.bytes;
                            merged.cpuData = mergedBuffer.release();
                            if (merged.dims.size() == 2) merged.CalcWeightSum();
#ifdef USE_NUMAS
                            if (job.registerHost) prepareGgufHostWeight(merged, job.merge->type);
#endif
                            std::lock_guard<std::mutex> weightGuard(locker);
                            auto inserted = model->weight.weight.insert(ready.extract(job.merge->output));
                            AssertInFastLLM(inserted.inserted, "Duplicate exclusive GGUF merge output.");
                            for (const auto *input : job.inputs) {
                                allFinishNames.insert(input->name);
                                inserted.position->second.isBasaltWeight &= input->weight->isBasaltWeight;
                                inserted.position->second.forceGGUFFp32Dequant |= input->weight->forceGGUFFp32Dequant;
                            }
                            finishMergedWeight(*job.merge, inserted.position->second);
                        } else {
#ifdef USE_NUMAS
                            if (job.registerHost) prepareGgufHostWeight(*loadWeights[i], "linearColumn");
#endif
                            std::lock_guard<std::mutex> weightGuard(locker);
                            allFinishNames.insert(weightName);
                            // 检查是否需要合并权重
                            bool needMerge = false;
                            for (size_t ruleId : FindWeightMergeRules(mergeIndex, weightName)) {
                                auto &rule = model->weightMergeRules[ruleId];
                                needMerge = true;
                                bool canMerge = true;
                                for (auto &name : rule.allInputs) {
                                    if (allWeightNames.find(name) != allWeightNames.end() &&
                                        allFinishNames.find(name) == allFinishNames.end()) {
                                        canMerge = false;
                                    }
                                }
                                if (!canMerge) {
                                    continue;
                                }
                                for (auto &it : rule.rules) {
                                    for (auto input : it.inputs) {
                                        if (model->weight[input].dims.size() == 2) {
                                            if (!CanConcatWeightRows(model->weight[input], model->weight[it.inputs[0]])) {
                                                canMerge = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (!canMerge) {
                                    continue;
                                }

                                for (auto &it : rule.rules) {
                                    if (allWeightNames.find(it.inputs[0]) == allWeightNames.end()) {
                                        continue;
                                    }
                                    int dim0Len = 0;
                                    bool allBasalt = isBasalt;
                                    for (auto input : it.inputs) {
                                        allBasalt = allBasalt && model->weight[input].isBasaltWeight;
                                        dim0Len += model->weight[input].dims[0];
                                    }
                                    if (model->weight[it.inputs[0]].dims.size() == 1) {
                                        std::string input0 = it.inputs[0];
                                        std::string mergeName = it.output;
                                        if (model->weight[input0].dataType == DATA_GGUF_FORMAT) {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType);
                                            model->weight[mergeName].ggmlType = ((ggml_tensor*) model->weight[input0].ggmlTensor)->type;
                                            model->weight[mergeName].Resize({dim0Len});
                                        } else {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType, {dim0Len});
                                        }

                                        Data &mergeData = model->weight[mergeName];
                                        mergeData.name = mergeName;
                                        mergeData.isModelWeight = true;
                                        mergeData.isBasaltWeight = allBasalt;
                                        for (const auto &input : it.inputs) {
                                            mergeData.isGGUFData = mergeData.isGGUFData ||
                                                model->weight[input].isGGUFData ||
                                                model->weight[input].dataType == DATA_GGUF_FORMAT;
                                            mergeData.forceGGUFFp32Dequant |=
                                                model->weight[input].forceGGUFFp32Dequant;
                                        }
                                        if (AllInputsAreDiskWeights(model->weight.weight, it.inputs)) {
                                            MergeDiskWeightMeta(model->weight.weight, it.inputs, mergeData);
                                        } else {
                                            mergeData.Allocate();
                                            uint64_t offset = 0;
                                            for (auto input : it.inputs) {
                                                memcpy(mergeData.cpuData + offset, model->weight[input].cpuData, model->weight[input].GetBytes());
                                                offset += model->weight[input].GetBytes();
                                            }
                                        }
                                    } else {
                                        std::string input0 = it.inputs[0];
                                        std::string mergeName = it.output;
                                        if (model->weight[input0].dataType == DATA_GGUF_FORMAT) {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType);
                                            model->weight[mergeName].ggmlType = ((ggml_tensor*) model->weight[input0].ggmlTensor)->type;
                                            model->weight[mergeName].Resize({dim0Len, model->weight[input0].dims[1]});
                                        } else {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType, {dim0Len, model->weight[input0].dims[1]});
                                        }
                                        Data &mergeData = model->weight[mergeName];
                                        mergeData.name = mergeName;
                                        mergeData.isModelWeight = true;
                                        mergeData.isBasaltWeight = allBasalt;
                                        for (const auto &input : it.inputs) {
                                            mergeData.isGGUFData = mergeData.isGGUFData ||
                                                model->weight[input].isGGUFData ||
                                                model->weight[input].dataType == DATA_GGUF_FORMAT;
                                            mergeData.forceGGUFFp32Dequant |=
                                                model->weight[input].forceGGUFFp32Dequant;
                                        }
                                        mergeData.perChannelAxis = model->weight[input0].perChannelAxis;
                                        mergeData.group = model->weight[input0].group;
                                        mergeData.groupCnt = model->weight[input0].groupCnt;
                                        mergeData.blockK = model->weight[input0].blockK;
                                        mergeData.blockM = model->weight[input0].blockM;

                                        if (AllInputsAreDiskWeights(model->weight.weight, it.inputs)) {
                                            MergeDiskWeightMeta(model->weight.weight, it.inputs, mergeData);
                                        } else {
                                            mergeData.Allocate();
                                            uint64_t offset = 0;
                                            uint64_t scaleOffset = 0;
                                            bool compactNVFP4 = IsCompactNVFP4Weight(mergeData);
                                            for (auto input : it.inputs) {
                                                mergeData.perChannelsConfigs = AppendVector(mergeData.perChannelsConfigs, model->weight[input].perChannelsConfigs);
                                                mergeData.zeros = AppendVector(mergeData.zeros, model->weight[input].zeros);
                                                mergeData.scales = AppendVector(mergeData.scales, model->weight[input].scales);
                                                mergeData.mins = AppendVector(mergeData.mins, model->weight[input].mins);
                                                mergeData.halfScales = AppendVector(mergeData.halfScales, model->weight[input].halfScales);
                                                if (compactNVFP4) {
                                                    AppendCompactNVFP4Weight(mergeData, model->weight[input], offset, scaleOffset);
                                                } else {
                                                    memcpy(mergeData.cpuData + offset, model->weight[input].cpuData, model->weight[input].GetBytes());
                                                    offset += model->weight[input].GetBytes();
                                                }
                                            }
                                            mergeData.CalcWeightSum();
                                        }

                                    }

                                    finishMergedWeight(it, model->weight[it.output]);
                                }
                            }
#ifdef USE_TFACC
                            try {
                                if (!needMerge && model->ShouldRegisterSpecialWeightForDeviceType(weightName, "tfacc")) {
                                    auto weightIt = model->weight.weight.find(weightName);
                                    if (weightIt != model->weight.weight.end()) {
                                        weightIt->second.weightSum.resize(1);
                                        RegisterFastllmData(&weightIt->second, model->specialWeights[weightName]);
                                    }
                                }
                            } catch (...) {
                            }
#endif
#if defined(USE_NUMAS)
                            try {
                                if (!needMerge && model->ShouldRegisterSpecialWeightForDeviceType(weightName, "numa")) {
                                    auto weightIt = model->weight.weight.find(weightName);
                                    if (weightIt != model->weight.weight.end() && weightIt->second.numasData.empty()) {
                                        weightIt->second.weightSum.resize(1);
                                        RegisterNumas(&weightIt->second, model->specialWeights[weightName]);
                                    }
                                }
                            } catch (...) {
                            }
#endif
                            if (!needMerge) {
                                auto weightIt = model->weight.weight.find(weightName);
                                if (weightIt != model->weight.weight.end()) {
                                    model->MoveSpecialWeightToCudaIfNeeded(weightName, weightIt->second);
                                }
                            }
                        }

                        if (tensors.size() != 0) {
                            locker.lock();
                            const int previous = cnt;
                            cnt += job.merge == nullptr ? 1 : (int)job.inputs.size();
                            int current = cnt;
                            completedLoadBytes += tensorBytes;
                            uint64_t currentBytes = completedLoadBytes;
                            const bool reportProgress = current == (int)tensors.size() ||
                                current * 100 / (int)tensors.size() != previous * 100 / (int)tensors.size();
                            if (reportProgress) {
                                printf("Loading %d \r", current * 100 / (int)tensors.size());
                                fflush(stdout);
                            }
                            locker.unlock();
                            if (reportProgress) {
                                ReportModelLoadProgress("weights_load", current, tensors.size(),
                                                        currentBytes, totalLoadBytes);
                            }
                        }
                    };
                    try {
                        while (!cancelled.load(std::memory_order_relaxed)) {
                            const size_t jobId = nextJob.fetch_add(1, std::memory_order_relaxed);
                            if (jobId >= jobs.size()) break;
                            loadJob(jobs[jobId]);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> guard(locker);
                        if (!loadError) loadError = std::current_exception();
                        cancelled.store(true, std::memory_order_relaxed);
                    }
                });
            }
            for (auto &thread : threads) {
                thread.join();
            }
            if (loadError) std::rethrow_exception(loadError);
        };

        std::vector<std::string> serialTensors, parallelTensors;
        for (const auto &name : tensors) {
            if (model->ShouldLoadWeightSeriallyBeforeOthers(name, {})) {
                serialTensors.push_back(name);
            } else {
                parallelTensors.push_back(name);
            }
        }
        for (size_t start = 0; start < serialTensors.size();) {
            const int priority = model->GetWeightLoadPriority(serialTensors[start], {});
            size_t end = start + 1;
            while (end < serialTensors.size() &&
                   model->GetWeightLoadPriority(serialTensors[end], {}) == priority) {
                end++;
            }
            std::vector<std::string> group(serialTensors.begin() + start,
                                           serialTensors.begin() + end);
            model->OnWeightLoadGroupStarted(
                std::set<std::string>(group.begin(), group.end()));
            loadGGUFWeights(group);
            model->OnWeightLoadGroupFinished();
            start = end;
        }
        loadGGUFWeights(parallelTensors);
        model->OnWeightLoadGroupFinished();
        if (rawQwenMtpNorms) {
            // qwen4exp-mtp stores raw HF norm weights, unlike target GGUF's
            // effective gamma. Let Qwen4 PrepareWeights apply the HF +1 once.
            for (auto &item : model->weight.weight) {
                if (StartWith(item.first, "mtp.") &&
                    item.first.find("norm") != std::string::npos &&
                    item.second.dataType == DataType::FLOAT32) {
                    item.second.isGGUFData = false;
                }
            }
        }
        model->OnModelWeightsLoaded();

        printf("\n");
        fflush(stdout);

        return modelOwner;
    }

    std::unique_ptr<fastllm::basellm> CreateLLMModelFromFile(const std::string &fileName) {
        if (IsBasaltFile(fileName)) return CreateLLMModelFromGGUFFile(fileName, "");
        std::string modelType = GetModelTypeFromFile(fileName);
        basellm *model = CreateModelWithType(modelType);
        if(modelType == "bert"){
            BertModel *bertModel = (BertModel*)model;
            bertModel->weight.tokenizer.type = Tokenizer::BERT;
            bertModel->LoadFromFile(fileName);
        }else{
            model->LoadFromFile(fileName);
        }
        return std::unique_ptr<fastllm::basellm> (model);
    }

    // 从hf文件夹读取，仅支持safetensor格式的模型
    std::unique_ptr <basellm> CreateLLMModelFromHF(const std::string &modelPath, 
                                                    DataType linearDataType, int groupCnt, bool skipTokenizer, const std::string &modelConfig,
                                                    const std::string &loraPath, bool weightOnly, bool useMoeDataType, DataType moeDataType, int moeGroupCnt,
                                                    const std::string &dtypeConfigString, const ContextOptions &contextOptions, bool pdPrefillOnly) {
        return CreateLLMModelFromHF(modelPath, linearDataType, groupCnt, skipTokenizer, modelConfig,
                loraPath, weightOnly, useMoeDataType, moeDataType, moeGroupCnt, dtypeConfigString,
                contextOptions, pdPrefillOnly, DATA_AUTO_NONE);
    }

    std::unique_ptr<basellm> CreateLLMModelFromHF(const std::string &modelPath, DataType linearDataType,
            int groupCnt, bool skipTokenizer, const std::string &modelConfig, const std::string &loraPath,
            bool weightOnly, bool useMoeDataType, DataType moeDataType, int moeGroupCnt,
            const std::string &dtypeConfigString, const ContextOptions &contextOptions, bool pdPrefillOnly,
            DataType projectionType) {
        if (moeGroupCnt == -1) {
            moeGroupCnt = groupCnt;
        }
        std::map <std::string, std::pair <std::string, std::string> > loraDicts;
        std::unique_ptr<SafeTensors> loraTensors;
        float loraScaling;
        if (loraPath != "") {
            std::string path = loraPath;
            if (path.back() != '/' || path.back() != '\\') {
                path += "/";
            }
            loraTensors.reset(new SafeTensors({path + "adapter_model.safetensors"}));
            for (auto &it : loraTensors->GetSortedItemNames()) {
                if (it.size() >= 31 &&
                    it.substr(0, 17) == "base_model.model." &&
                    (it.substr(it.size() - 14) == ".lora_A.weight" || it.substr(it.size() - 14) == ".lora_B.weight")) {
                    std::string originalName = it.substr(17, it.size() - 31) + ".weight";
                    if (it.substr(it.size() - 14) == ".lora_A.weight") {
                        loraDicts[originalName].first = it;
                    } else {
                        loraDicts[originalName].second = it;
                    }
                }
            }
            std::string loraConfigError;
            auto loraConfig = json11::Json::parse(ReadAllFile(path + "adapter_config.json"), loraConfigError);
            loraScaling = loraConfig["lora_alpha"].number_value() / loraConfig["r"].number_value();
        }

        bool isJsonModel = (modelConfig.size() > 0);
        std::string path = modelPath;
        if (path.back() != '/' || path.back() != '\\') {
            path += "/";
        }

        std::string dsparkPath;
        const char *dsparkPathEnv = std::getenv("FASTLLM_DSPARK_MODEL_PATH");
        if (dsparkPathEnv != nullptr && dsparkPathEnv[0] != '\0') {
            dsparkPath = dsparkPathEnv;
            if (dsparkPath.back() != '/' && dsparkPath.back() != '\\') {
                dsparkPath += "/";
            }
        }
        std::string dflashPath;
        const char *dflashPathEnv = std::getenv("FASTLLM_DFLASH_MODEL_PATH");
        if (dflashPathEnv != nullptr && dflashPathEnv[0] != '\0') {
            dflashPath = dflashPathEnv;
            if (dflashPath.back() != '/' && dflashPath.back() != '\\') {
                dflashPath += "/";
            }
        }
        AssertInFastLLM(dsparkPath.empty() || dflashPath.empty(),
                        "DSpark and DFlash cannot be enabled together.");

        // 1. 检查是否有 model.safetensors.index.json,如果有就读取
        std::set <std::string> stFiles;
        std::string stIndexFile = path + "model.safetensors.index.json";
        std::string error;
        if (!FileExists(stIndexFile)) {
            if (FileExists(path + "model.safetensors")) {
                stFiles.insert(path + "model.safetensors");
            } else {
                // Some checkpoints ship all numbered shards without an index.
                // Accept only a complete, unambiguous canonical shard set.
                std::regex shardPattern(R"(^model-(\d{5})-of-(\d{5})\.safetensors$)");
                int shardCount = 0;
                for (const auto &entry : fs::directory_iterator(modelPath)) {
                    std::smatch match;
                    std::string name = entry.path().filename().string();
                    if (!fs::is_regular_file(entry) || !std::regex_match(name, match, shardPattern)) continue;
                    int count = std::stoi(match[2]);
                    int index = std::stoi(match[1]);
                    AssertInFastLLM(count > 0 && index > 0 && index <= count &&
                                    (shardCount == 0 || shardCount == count),
                                    "Inconsistent safetensors shard set in " + modelPath);
                    shardCount = count;
                    stFiles.insert(entry.path().string());
                }
                AssertInFastLLM(shardCount > 0 && (int)stFiles.size() == shardCount,
                                "Missing safetensors weights or incomplete shard set in " + modelPath);
            }
        } else {
            auto stIndex = json11::Json::parse(ReadAllFile(stIndexFile), error)["weight_map"];
            for (auto it : stIndex.object_items()) {
                stFiles.insert(path + it.second.string_value());
            }
        }
        if (!dflashPath.empty()) {
            std::string dflashIndexFile =
                dflashPath + "model.safetensors.index.json";
            if (!FileExists(dflashIndexFile)) {
                AssertInFastLLM(
                    FileExists(dflashPath + "model.safetensors"),
                    "DFlash checkpoint has no model.safetensors: " +
                    dflashPath);
                stFiles.insert(dflashPath + "model.safetensors");
            } else {
                std::string dflashIndexError;
                auto dflashIndex = json11::Json::parse(
                    ReadAllFile(dflashIndexFile),
                    dflashIndexError)["weight_map"];
                AssertInFastLLM(dflashIndexError.empty(),
                                "Failed to parse DFlash safetensors index.");
                for (auto it : dflashIndex.object_items()) {
                    stFiles.insert(dflashPath + it.second.string_value());
                }
            }
        }
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tStartMs);
        SafeTensors safeTensors(stFiles);
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tHeadersMs);
        NormalizeRawNVFP4Scales(path, safeTensors);

        // 2. 创建网络基本信息
        std::string configFile = path + "config.json";
        auto config = weightOnly ? json11::Json() : json11::Json::parse(ReadAllFile(configFile), error);
        // Publishers may keep the large Engram lookup tables separate.
        // Import only those tables; unrelated weights in their shards must not
        // replace projections from the selected checkpoint.
        std::string engramPath = config["engram_table_dir"].string_value();
        if (const char *env = std::getenv("FASTLLM_DSV41_ENGRAM_PATH"))
            if (*env) engramPath = env;
        if (!engramPath.empty()) {
            if (engramPath.back() != '/' && engramPath.back() != '\\') engramPath += '/';
            std::set<std::string> files;
            const std::string indexFile = engramPath + "model.safetensors.index.json";
            if (FileExists(indexFile)) {
                std::string parseError;
                auto index = json11::Json::parse(ReadAllFile(indexFile), parseError)["weight_map"];
                AssertInFastLLM(parseError.empty(), "Invalid Engram safetensors index.");
                for (const auto &entry : index.object_items())
                    if (entry.first.find(".engram.embed.") != std::string::npos)
                        files.insert(engramPath + entry.second.string_value());
            } else {
                for (const auto &entry : fs::directory_iterator(engramPath))
                    if (fs::is_regular_file(entry) && entry.path().extension() == ".safetensors")
                        files.insert(entry.path().string());
            }
            AssertInFastLLM(!files.empty(), "Engram path has no safetensors tables: " + engramPath);
            SafeTensors external(files);
            for (const auto &entry : external.itmeDict)
                if (entry.first.find(".engram.embed.") != std::string::npos)
                    safeTensors.itmeDict[entry.first] = entry.second;
        }
        bool isAwqModel = false;
        int awqGroupCnt = 128;
        std::string modelType = "";
        if (weightOnly) {
            modelType = "qwen";
        } else if (isJsonModel) {
            modelType = "fastllmJson";
        } else {
            if (!config["model_type"].is_null()) {
                modelType = config["model_type"].string_value();
            } else {
                modelType = config["architectures"].array_items()[0].string_value();
            }

            if (!config["architectures"].is_null()) {
                std::string arch = config["architectures"].array_items()[0].string_value();
                if (arch == "InternLM2ForCausalLM") {
                    modelType = "internlm2";
                }
            }

            if (!config["quantization_config"].is_null() && config["quantization_config"]["quant_method"] == "awq") {
                auto qconfig = config["quantization_config"];
                AssertInFastLLM(qconfig["quant_method"] == "awq" &&
                                qconfig["bits"] == 4 &&
                                qconfig["version"] == "gemm" &&
                                qconfig["zero_point"].bool_value(), 
                                "Config error: only 4bits AWQ with zero point and gemm version is supported.");
                isAwqModel = true;
                awqGroupCnt = qconfig["group_size"].int_value();
                if (linearDataType != DataType::INT4_GROUP || groupCnt != awqGroupCnt) {
                    printf("WARNING: It is recommended to use \"--dtype int4g%d\" for this AWQ models.\n", awqGroupCnt);
                }
                printf("[Fastllm] AWQ: keep unquantized floating-point tensors in source dtype.\n");
            }

        }
        std::unique_ptr<basellm> modelOwner(CreateModelWithType(modelType));
        basellm *model = modelOwner.get();
        model->pdPrefillOnly = pdPrefillOnly;
        if (projectionType != DATA_AUTO_NONE &&
            (model->model_struct != "qwen4_exp" || (projectionType != FP8_E4M3 && projectionType != NVFP4_BLOCK_16))) {
            throw std::invalid_argument("--projection_type requires a Qwen4-Exp family safetensors model and fp8 or fp4.");
        }
        if (isJsonModel) {
            ((GraphLLMModel*)model)->graphLLMModelConfig->Init(modelConfig);
        }
        AddDictRecursion(model, "", config);
        if (!dsparkPath.empty()) {
            AssertInFastLLM(
                model->model_type == "kimi_k3" || modelType == "kimi_k3" ||
                model->model_type == "naive_n05_flash",
                "DSpark requires a supported Kimi-K3 or Naive-N0.5 target model.");
            std::string dsparkConfigError;
            auto dsparkConfig = json11::Json::parse(
                ReadAllFile(dsparkPath + "config.json"),
                dsparkConfigError);
            AssertInFastLLM(dsparkConfigError.empty(),
                            "Failed to parse DSpark config.json.");
            bool dsparkArchitecture = false;
            for (const auto &architecture :
                 dsparkConfig["architectures"].array_items()) {
                dsparkArchitecture |=
                    architecture.string_value() == "DSparkDraftModel";
            }
            AssertInFastLLM(dsparkArchitecture,
                            "The draft checkpoint is not DSparkDraftModel.");
            AddDictRecursion(model, "dspark.", dsparkConfig);
            model->weight.AddDict("dspark.model_path", dsparkPath);
        }
        if (!dflashPath.empty()) {
            AssertInFastLLM(
                model->model_struct == "qwen3_5" || model->model_struct == "qwen4_exp" || modelType == "qwen3_5",
                "DFlash requires a supported Qwen target.");
            std::string dflashConfigError;
            auto dflashConfig = json11::Json::parse(
                ReadAllFile(dflashPath + "config.json"),
                dflashConfigError);
            AssertInFastLLM(dflashConfigError.empty(),
                            "Failed to parse DFlash config.json.");
            bool dflashArchitecture = false;
            for (const auto &architecture :
                 dflashConfig["architectures"].array_items()) {
                dflashArchitecture |=
                    architecture.string_value() == "DFlash2DraftModel";
            }
            AssertInFastLLM(dflashArchitecture,
                            "The draft checkpoint is not DFlash2DraftModel.");
            AddDictRecursion(model, "dflash.", dflashConfig);
            model->weight.AddDict("dflash.model_path", dflashPath);
        }
        // 设置eos_token_id
        const auto tokenizerPath = HFTokenizerDirectory(path);
        if (config["eos_token_id"].is_null()) {
            auto tokenizer = json11::Json::parse(ReadAllFile(tokenizerPath + "tokenizer.json"), error);
            if (error == "") {
                std::string tokenizerConfigFile = tokenizerPath + "tokenizer_config.json";
                auto tokenizerConfig = json11::Json::parse(ReadAllFile(tokenizerConfigFile), error);
                std::string eos_token = tokenizerConfig["eos_token"].string_value();
// printf("eos_token = %s\n", eos_token.c_str());
                for (auto added_token : tokenizer["added_tokens"].array_items()) {
                    if (added_token["content"] == eos_token) {
                        model->eos_token_ids.insert(added_token["id"].int_value());
                    }
                }
            }
        } else if (config["eos_token_id"].is_array()) {
            for (auto &it : config["eos_token_id"].array_items()) {
                model->eos_token_ids.insert(it.int_value()); 
            }
        } else {
            model->eos_token_id = config["eos_token_id"].int_value();
        }
        std::string generatetionConfigFile = path + "generation_config.json";
        if (FileExists(generatetionConfigFile)) {
            auto generation_config = json11::Json::parse(ReadAllFile(generatetionConfigFile), error);
            for (auto &it : generation_config.object_items()) {
                if ("eos_token_id" == it.first && it.second.type() == json11::Json::ARRAY)
                    continue;
                model->weight.AddDict(it.first, it.second.is_string() ? it.second.string_value() : it.second.dump());
            }
            // 更新eos_token_id
            if (generation_config["eos_token_id"].is_array()) {
                for (auto &it : generation_config["eos_token_id"].array_items()) {
                    model->eos_token_ids.insert(it.int_value());
                }
            }
        }

        // MiMo's native tool grammar needs token text even when the frontend
        // uses Hugging Face for encoding and chat templates.
        // 3. 读取分词
        if (!skipTokenizer || model->model_type == "naive_n05_flash") {
            ReportModelLoadProgress("tokenizer", 0, 1);
            LoadLLMTokenizerFromHFToModel(tokenizerPath, model);
            ReportModelLoadProgress("tokenizer", 1, 1);
        } else {
            DealLLMTokenizerFromHFToModel(tokenizerPath, model);
        }

        // 4.0 更新模型信息
        if (model->model_struct == "inkling2_loop" && !config["text_config"]["model_max_length"].is_null())
            model->weight.AddDict("text_config.max_position_embeddings", config["text_config"]["model_max_length"].dump());
        model->ConfigureContext(contextOptions);
        if (model->YarnConfig() && !dsparkPath.empty()) {
            throw std::invalid_argument("Context extension with an external DSpark draft is not implemented; disable the external draft.");
        }
        if (model->YarnConfig() && !dflashPath.empty()) {
            ValidateDFlashContextExtension(*model);
        }
        // 记录模型目录，供需要自行读取超大张量的模型（如 DeepSeek-V4.1 Engram 表）使用
        model->weight.AddDict("model_directory", path);
        model->InitParams();
        if (model->contextPlan.configured) model->max_positions = model->contextPlan.effectiveLength;

        // 4.1 读取权重
        if (!dsparkPath.empty()) {
            const auto required = model->PDDraftContextWeightNames();
            std::set<std::string> draftFiles;
            std::string dsparkIndexFile =
                dsparkPath + "model.safetensors.index.json";
            if (!FileExists(dsparkIndexFile)) {
                AssertInFastLLM(
                    FileExists(dsparkPath + "model.safetensors"),
                    "DSpark checkpoint has no model.safetensors: " +
                    dsparkPath);
                draftFiles.insert(dsparkPath + "model.safetensors");
            } else {
                std::string dsparkIndexError;
                auto dsparkIndex = json11::Json::parse(
                    ReadAllFile(dsparkIndexFile),
                    dsparkIndexError)["weight_map"];
                AssertInFastLLM(dsparkIndexError.empty(),
                                "Failed to parse DSpark safetensors index.");
                for (const auto &name : required)
                    AssertInFastLLM(dsparkIndex[name].is_string(),
                                    "Missing P-side draft KV weight in index: " + name);
                for (const auto &it : dsparkIndex.object_items()) {
                    if (required.empty() || required.count(it.first))
                        draftFiles.insert(dsparkPath + it.second.string_value());
                }
            }
            SafeTensors draft(draftFiles, required);
            for (const auto &name : required)
                AssertInFastLLM(draft.itmeDict.count(name), "Missing P-side draft KV weight: " + name);
            for (const auto &item : draft.itmeDict)
                safeTensors.itmeDict[item.first] = item.second;
        }
        NormalizeSafeTensorSources(config["quantization_config"]["quant_method"].string_value(), safeTensors.itmeDict);
        if (auto *inkling = dynamic_cast<Inkling2Model *>(model)) {
            if (inkling->draftEnabled()) {
                const std::string draftFile = path + "mtp.safetensors";
                AssertInFastLLM(FileExists(draftFile), "Inkling DSpark requires " + draftFile);
                SafeTensors draft({draftFile});
                for (const auto &entry : draft.itmeDict) {
                    const std::string name = "inkling_draft." + entry.first;
                    safeTensors.itmeDict[name] = entry.second;
                    safeTensors.itmeDict[name].tensorName = name;
                }
            }
            for (const auto &entry : safeTensors.itmeDict) {
                const auto &t = entry.second;
                if (entry.first.find(".mlp.experts.") != std::string::npos)
                    inkling->expertTensors.emplace(entry.first, inkling2::TensorRange{
                        t.fileName, t.dtype, t.intShape, t.data_offsets.at(0), t.data_offsets.at(1)});
            }
        }
        if (config["model_type"].string_value() == "hy_v4_flash") {
            const auto &text = config["text_config"];
            for (const auto &layer : text["engram_layer_ids"].array_items()) {
                const std::string name = "model.layers." + std::to_string(layer.int_value() - 1) +
                                         ".engram_layer.";
                AssertInFastLLM(safeTensors.itmeDict.count(name + "multi_head_embedding.embedding.weight") &&
                                safeTensors.itmeDict.count(name + "lookup_table"),
                                "Missing HY4-Flash Engram tensors at " + name);
            }
        } else {
            const auto &textConfig = config["text_config"].is_object() ? config["text_config"] : config;
            for (const auto &layer : textConfig["engram_layer_ids"].array_items()) {
                const std::string name = "layers." + std::to_string(layer.int_value()) + ".engram.embed.";
                AssertInFastLLM(safeTensors.itmeDict.count(name + "weight") && safeTensors.itmeDict.count(name + "scale"),
                    "Checkpoint is missing Engram tables; supply --engram-path or FASTLLM_DSV41_ENGRAM_PATH.");
            }
        }
        if (auto *hy = dynamic_cast<Hy4FlashModel *>(model)) {
            hy->SetConfig(config);
            for (const auto &entry : safeTensors.itmeDict) {
                const auto &t = entry.second;
                hy->AddSource(entry.first, t.fileName, t.dtype, t.intShape, t.data_offsets.at(0), t.bytes);
            }
            if (hy->UsesHostExperts()) SplitHy4FlashExperts(safeTensors.itmeDict, config["text_config"]);
        }
        auto tensors = safeTensors.GetSortedItemNames();
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tSortedNamesMs);
        
        // tensorMap[name]代表本名为name的tensor，创建后的名字以及类型
        // 有些tensor被共享，可能需要创建多次
        auto tensorMap = model->GetTensorMap(tensors);
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tTensorMapMs);
        tensors.erase(
            std::remove_if(tensors.begin(), tensors.end(),
                [&](const std::string &name) {
                    auto it = tensorMap.find(name);
                    return it == tensorMap.end() || it->second.empty();
                }),
            tensors.end());
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tFilterMs);

        // 如果有需要，为moe设置特定的量化参数。AWQ 的专家权重使用
        // .qweight 保存，即使名称模式未把它识别成普通 LINEAR，也必须走
        // 全局线性量化类型；否则会按普通 I32 参数加载。
#if defined(__aarch64__)
        const WeightMergeIndex earlyMergeIndex = BuildWeightMergeIndex(model->weightMergeRules);
#endif
        bool awqArmCpuMoeInt8Fallback = false;
        if (model->moeLinears.size() > 0 && (useMoeDataType || isAwqModel)) {
            for (auto &it : tensorMap) {
                for (auto &weight : it.second) {
                    if (model->moeLinears.find(weight.first) != model->moeLinears.end()) {
                        if (useMoeDataType) {
                            weight.second = moeDataType;
                        } else if (dtypeConfigString.empty()) {
#if defined(__aarch64__)
                            std::string selectedDevice = GetMoeWeightSelectedDevice(model, weight.first, earlyMergeIndex);
                            if (isAwqModel && model->model_struct == "qwen3_5" &&
                                (DeviceNameMatchesType(selectedDevice, "cpu") ||
                                 DeviceNameMatchesType(selectedDevice, "numa"))) {
                                // The ARM CPU INT4_GROUP path is numerically stable in isolated
                                // linears, but Qwen3.5 AWQ MoE diverges after many recurrent layers.
                                // Keep this model-specific workaround from changing unrelated AWQ
                                // MoE families. An explicit --moe_dtype still wins.
                                weight.second = DataType::INT8;
                                awqArmCpuMoeInt8Fallback = true;
                                continue;
                            }
#endif
                            weight.second = linearDataType;
                        } else {
                            weight.second = DataType::DATA_AUTO_LINEAR;
                        }
                    }
                }
            }
        }
        if (awqArmCpuMoeInt8Fallback) {
            printf("[Fastllm] Qwen3.5 AWQ ARM CPU: load MoE expert weights as INT8 for stable inference.\n");
        }

        auto canApplyDtypeRule = [&](const std::string &weightName,
                                     DataType dataType) {
            if (dataType == DATA_AUTO_LINEAR || dataType == DATA_AUTO_CONV) {
                return true;
            }
            // Qwen3.5 maps external DFlash matrices to BF16 explicitly so
            // the target model's FP8 --dtype does not silently change the
            // draft.  Still let an explicit dtype_config override registered
            // DFlash linear weights, which is useful when both models must fit
            // on a single GPU.
            // Explicit projection rules may quantize Naive's otherwise BF16
            // matrices. Keep defaults, router, embeddings and draft unchanged.
            if (dataType == DataType::BFLOAT16 && model->model_struct == "naive_n05_flash" &&
                weightName.rfind("model.layers.", 0) == 0 &&
                weightName.find(".mlp.experts.") == std::string::npos &&
                StringEndWith(weightName, "_proj.weight")) return true;
            return dataType == DataType::BFLOAT16 &&
                   weightName.rfind("dflash.", 0) == 0 &&
                   model->weight.linearNames.find(weightName) !=
                       model->weight.linearNames.end();
        };

        std::vector <std::pair <std::string, std::string> > dtypeRules;
        if (dtypeConfigString.size() > 0) {
            auto dtypeConfig = json11::Json::parse(dtypeConfigString, error);
            if (error != "") {
                printf("Parse dtype config faild.\n");
                printf("config = %s\n", dtypeConfigString.c_str());
                printf("error = %s\n", error.c_str());
            } else {
                for (auto &it : dtypeConfig.array_items()) {
                    dtypeRules.push_back(std::make_pair(it["key"].string_value(), it["dtype"].string_value()));
                }
            }
        }

        auto defaultLinearType = [&](DataType mapped, const std::string &name) {
            DataType source;
            if (model->model_type == "sensenova_loop" && mapped == DATA_AUTO_LINEAR &&
                name.rfind("model.language_model.layers.", 0) == 0 &&
                TryGetPackedFP4DataType(safeTensors, name, source) && source == NVFP4_BLOCK_16) {
                return NVFP4_BLOCK_16_E4M3_PACKED;
            }
            return mapped;
        };

        int cur = 0;
        long long totalBytes = 0;
        std::set <std::string> allWeightNames; // 所有创建了的weight name
        std::set <std::string> allFinishNames; // 转换好的weight name

        std::map<std::pair<std::string, std::string>, DataType> projectionFormats;
        Data *draftSourceHead = nullptr;
        const auto halfProjection = model->GetHalfProjectionFilter(projectionType);
        int prepareTotal = std::max(1, (int)tensors.size());
        ReportModelLoadProgress("weights_prepare", 0, prepareTotal);
        for (auto &tensorName : tensors) {
            auto &tensor = safeTensors.itmeDict[tensorName];
            if (IsSafeTensorQuantAuxTensorName(safeTensors, tensorName)) {
                int current = ++cur;
                printf("Load %d \r", current * 100 / prepareTotal);
                fflush(stdout);
                if (current == prepareTotal ||
                    current * 100 / prepareTotal != (current - 1) * 100 / prepareTotal) {
                    ReportModelLoadProgress("weights_prepare", current, prepareTotal);
                }
                continue;
            }
            PackedInt4GroupInfo packedInt4Info;
            bool isPackedInt4Group = TryGetPackedInt4GroupInfo(
                safeTensors, tensorName, packedInt4Info);
            auto oriDataType = DataType::FLOAT32;
            for (auto &it : tensorMap[tensorName]) {
                std::string weightName = it.first;
                allWeightNames.insert(weightName);
                auto dataType = defaultLinearType(it.second, tensorName);
                int ggmlType = -1;
                bool explicitRule = false;
                if (canApplyDtypeRule(weightName, it.second) &&
                    dtypeRules.size() > 0) {
                    int groupCnt = -1;
                    explicitRule = ParseDataType(weightName, dtypeRules, dataType, groupCnt, ggmlType);

                    // 如果原始权重不是FP8_E4M3格式，目前不做转换
                    if (tensor.dtype != "F8_E4M3" && dataType == DataType::FP8_E4M3) {
                        dataType = DataType::FLOAT16;
                    }
                    ResolvePackedFP4DataType(safeTensors, tensorName, dataType);
                    if (isPackedInt4Group) {
                        dataType = packedInt4Info.dataType;
                    }
                }

                if (isAwqModel) {
                    ResolveAwqUnquantizedDataType(tensor.dtype, dataType);
                }

                ValidateCompactE4M3NVFP4Request(
                    safeTensors, tensorName, dataType);
                if (dataType >= DATA_AUTO_NONE) {
                    // AUTO类型
                    dataType = ResolveSafeTensorAutoDataType(safeTensors, tensorName,
                                                             dataType, linearDataType,
                                                             oriDataType);
                    
                    // 如果原始权重不是FP8_E4M3格式，目前不做转换
                    if (tensor.dtype != "F8_E4M3" && dataType == DataType::FP8_E4M3) {
                        dataType = DataType::FLOAT16;
                    }
                    ResolvePackedFP4DataType(safeTensors, tensorName, dataType);
                    if (isPackedInt4Group) {
                        dataType = packedInt4Info.dataType;
                    }
                }
                ResolvePackedFP4DataType(safeTensors, tensorName, dataType);
                if (isPackedInt4Group) {
                    dataType = packedInt4Info.dataType;
                }
                if (tensor.source && tensor.source->StoredType() != DATA_AUTO_NONE)
                    dataType = oriDataType = tensor.source->StoredType();
                if (tensor.dtype == "I64") {
                    dataType = DataType::INT32PARAM;
                }
                if (projectionType != DATA_AUTO_NONE && !explicitRule) {
                    const auto format = SelectDenseProjectionFormat(tensor, weightName, it.second, projectionType);
                    if (format != DATA_AUTO_NONE) {
                        if (tensor.bytes != (uint64_t)tensor.intShape[0] * tensor.intShape[1] * sizeof(uint16_t))
                            throw std::runtime_error("Invalid projection weight size: " + weightName);
                        projectionFormats[{tensorName, weightName}] = format;
                        if (weightName == "lm_head.weight" && !dflashPath.empty()) {
                            // Keep the checkpoint head until the draft prepares its own native or quantized shards.
                            model->weight.AddEmptyWeight(QwenDFlashCheckpointHead, tensor.intShape,
                                                         dataType == BFLOAT16 ? BFLOAT16 : FLOAT16);
                            draftSourceHead = &model->weight.weight.at(QwenDFlashCheckpointHead);
                        }
                        // Keep the requested quantization even when the consumer uses a half layout.
                        const bool halfLayout = format == projectionType && halfProjection && halfProjection(weightName);
                        dataType = it.second == FLOAT16 || halfLayout ? FLOAT16 : format;
                    }
                }
                if (it.second == DATA_AUTO_CONV) {
                    std::vector <int> realShape = tensor.intShape;
                    std::swap(realShape[0], realShape[1]);
                    model->weight.AddEmptyWeight(weightName, realShape, dataType);
                } else if (IsPackedFP4Tensor(safeTensors, tensorName)) {
                    std::vector<int> realShape = tensor.intShape;
                    realShape[1] *= 2;
                    model->weight.AddEmptyWeight(weightName, realShape, dataType);
                } else if (isPackedInt4Group) {
                    std::vector<int> realShape = tensor.intShape;
                    realShape.back() *= 8;
                    model->weight.AddEmptyWeight(weightName, realShape, dataType);
                } else if (isAwqModel && StringEndWith(tensorName, ".qweight")) {
                    model->weight.AddEmptyWeight(weightName, {tensor.intShape[1] * 8, tensor.intShape[0]}, dataType);
                } else {
                    if (ggmlType != -1) {
                        model->weight.AddEmptyGGMLWeight(weightName, tensor.intShape, dataType, ggmlType);    
                    } else {
                        model->weight.AddEmptyWeight(weightName, tensor.intShape, dataType);
                    }
                }
            }

            if (tensor.source) for (const auto &target : tensorMap[tensorName])
                tensor.source->Configure(model->weight[target.first]);
            totalBytes += tensor.bytes;
            int current = ++cur;
            printf("Load %d \r", current * 100 / prepareTotal);
            fflush(stdout);
            if (current == prepareTotal ||
                current * 100 / prepareTotal != (current - 1) * 100 / prepareTotal) {
                ReportModelLoadProgress("weights_prepare", current, prepareTotal);
            }
        }
        if (tensors.empty()) {
            ReportModelLoadProgress("weights_prepare", 1, 1);
        }
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tPrepareMs);
        model->OnWeightsCreated(allWeightNames);
        const WeightMergeIndex mergeIndex = BuildWeightMergeIndex(model->weightMergeRules);
        std::stable_sort(tensors.begin(), tensors.end(),
                         [&](const std::string &a, const std::string &b) {
                             return model->GetWeightLoadPriority(a, tensorMap[a]) <
                                    model->GetWeightLoadPriority(b, tensorMap[b]);
                         });

        // 4.2 读取
        const WeightMergeIndex &weightMergeIndex = mergeIndex;
        const bool stableWeightNodes = (model->model_struct == "qwen4_exp") &&
            model->ShouldLoadWeightSeriallyBeforeOthers("", {});
        std::set<std::string> consumedWeightNodes;
        int threadNum = std::min(16, std::max(4, (int)GetAlivePool()->threads.size()));
        std::mutex locker;
        auto timedLoaderLock = [&]() {
            fastllm::ScopedLoadTimer _lockerWait(fastllm::GetLoadStageTiming().lockerWaitUs);
            locker.lock();
        };
        int cnt = 0;
        int loadProgressTotal = std::max(1, (int)tensorMap.size());
        uint64_t completedLoadBytes = 0;
        uint64_t totalLoadBytes = 0;
        auto printLoadingProgress = [&](uint64_t tensorBytes) {
            timedLoaderLock();
            int current = ++cnt;
            completedLoadBytes += tensorBytes;
            uint64_t currentBytes = completedLoadBytes;
            int progress = std::min(100, current * 100 / loadProgressTotal);
            printf("Loading %d \r", progress);
            fflush(stdout);
            locker.unlock();
            if (current == loadProgressTotal ||
                current * 100 / loadProgressTotal != (current - 1) * 100 / loadProgressTotal) {
                ReportModelLoadProgress("weights_load", current, loadProgressTotal,
                                        currentBytes, totalLoadBytes);
            }
        };

        std::vector <std::string> serialTensors, parallelTensors;
        serialTensors.reserve(tensors.size());
        parallelTensors.reserve(tensors.size());
        std::map<DataType, int> projectionCounts;
        for (auto &tensorName : tensors) {
            if (projectionType != DATA_AUTO_NONE) {
                const auto &tensor = safeTensors.itmeDict.at(tensorName);
                for (const auto &mapping : tensorMap[tensorName]) {
                    const auto format = projectionFormats.find({tensorName, mapping.first});
                    if (format == projectionFormats.end()) continue;
                    if (GetDiskLazyWeightType(model, mapping.first, tensor.bytes, mergeIndex) != WeightType::NONE)
                        throw std::invalid_argument("--projection_type requires memory-resident projections: " + mapping.first);
                    ++projectionCounts[format->second];
                }
            }
            if (model->ShouldLoadWeightSeriallyBeforeOthers(tensorName, tensorMap[tensorName])) {
                serialTensors.push_back(tensorName);
            } else {
                parallelTensors.push_back(tensorName);
            }
        }
        if (projectionType != DATA_AUTO_NONE) {
            printf("[FastLLM] Projection loading plan: %d block FP8, %d NVFP4, %d FP16 routers.\n",
                   projectionCounts[FP8_E4M3], projectionCounts[NVFP4_BLOCK_16], projectionCounts[FLOAT16]);
        }
        tensors.swap(parallelTensors);
        loadProgressTotal = std::max(1, (int)serialTensors.size() + (int)tensors.size());
        totalBytes = 0;
        for (auto &tensorName : serialTensors) {
            totalLoadBytes += safeTensors.itmeDict[tensorName].bytes;
        }
        for (auto &tensorName : tensors) {
            totalBytes += safeTensors.itmeDict[tensorName].bytes;
            totalLoadBytes += safeTensors.itmeDict[tensorName].bytes;
        }
        ReportModelLoadProgress("weights_load", 0, loadProgressTotal, 0, totalLoadBytes);
        if (serialTensors.empty() && tensors.empty()) {
            ReportModelLoadProgress("weights_load", 1, 1);
        }

        std::vector <std::pair <int, int> > parts;
        int start = 0;
        for (int i = 0; i < threadNum; i++) {
            int cur = start;
            long long now = 0;
            while (true) {
                if (now * threadNum >= totalBytes || start >= tensors.size()) {
                    break;
                }
                now += safeTensors.itmeDict[tensors[start]].bytes;
                start++;
            }
            parts.push_back(std::make_pair(cur, start));
        }
        parts.back().second = tensors.size();
        while (parts.size() < threadNum) {
            parts.push_back(std::make_pair(-1, -1));
        }

        std::vector <std::string> *activeTensors = &tensors;
        auto buildSafeTensorParts = [&](const std::vector<std::string> &names,
                                        int rangeStart, int rangeEnd, int partNum) {
            std::vector <std::pair <int, int> > ret;
            partNum = std::max(1, partNum);
            long long rangeBytes = 0;
            for (int i = rangeStart; i < rangeEnd; i++) {
                rangeBytes += safeTensors.itmeDict[names[i]].bytes;
            }
            int curStart = rangeStart;
            for (int i = 0; i < partNum; i++) {
                int cur = curStart;
                long long now = 0;
                while (true) {
                    if (now * partNum >= rangeBytes || curStart >= rangeEnd) {
                        break;
                    }
                    now += safeTensors.itmeDict[names[curStart]].bytes;
                    curStart++;
                }
                ret.push_back(std::make_pair(cur, curStart));
            }
            ret.back().second = rangeEnd;
            return ret;
        };
        // Bound concurrent raw Safetensors buffers. This is a hard admission
        // gate, not a hint: a worker waits before allocating its source
        // buffer, so several large expert files cannot add up past 4 GiB.
        StreamingLoadBudget loadBudget(kQwen4HostLoadBudgetBytes);
        BoundedLayerRawPrefetch rawPrefetch(loadBudget, 512ULL * 1024 * 1024, 4);
        const bool useLayerRawPrefetch = model->model_struct == "qwen3_5" &&
                                        model->num_experts <= 0 &&
                                        loraDicts.empty() && !isAwqModel;
        std::set<std::string> chunkedStarted;
        std::set<std::string> chunkedConsumed;
        std::mutex chunkedMutex;
#ifdef USE_NUMAS
        // Only an inference server may retire checkpoint buffers eagerly. Other HF
        // consumers (including exporters) keep their canonical CPU tensors.
        std::map<std::string, int> directHostGateUps, directHostDown;
        if (HostMoeServingImport(*model)) {
            std::unordered_map<std::string, int> writers, mergeWriters;
            for (const auto &group : model->weightMergeRules)
                for (const auto &rule : group.rules) ++mergeWriters[rule.output];
            for (const auto &source : tensorMap)
                for (const auto &target : source.second) ++writers[target.first];
            int numaShards = 0;
            auto planHost = [&](const std::string &name, std::map<std::string, int> &destinations) {
                const auto placement = DirectHostMoeDevice(*model, name);
                if (placement == "cpu") {
                    destinations.emplace(name, 0);
                } else if (!placement.empty()) {
                    if (!numaShards) {
                        HostMoePlacementScope bound(false);
                        numaShards = GetNumasMoeShardCount();
                    }
                    destinations.emplace(name, numaShards);
                }
            };
            for (const auto &special : model->specialWeights)
                if (special.second == "linearColumn" && writers[special.first] == 1 && !mergeWriters.count(special.first) &&
                    model->moeLinears.count(special.first) && FindWeightMergeRules(mergeIndex, special.first).empty())
                    planHost(special.first, directHostDown);
            for (const auto &group : model->weightMergeRules) {
                if (group.rules.size() != 1) continue;
                const auto &rule = group.rules.front();
                if (rule.type == "linearSwiglu" && rule.inputs.size() == 2 &&
                    group.allInputs.size() == 2 && rule.inputs[0] != rule.inputs[1] && writers[rule.output] == 0 &&
                    mergeWriters.at(rule.output) == 1 && !mergeWriters.count(rule.inputs[0]) && !mergeWriters.count(rule.inputs[1]) &&
                    model->moeLinears.count(rule.inputs[0]) && model->moeLinears.count(rule.inputs[1]) &&
                    writers[rule.inputs[0]] == 1 && writers[rule.inputs[1]] == 1 &&
                    FindWeightMergeRules(mergeIndex, rule.inputs[0]).size() == 1 && FindWeightMergeRules(mergeIndex, rule.inputs[1]).size() == 1 &&
                    FindWeightMergeRules(mergeIndex, rule.output).empty())
                    planHost(rule.output, directHostGateUps);
            }
        }
#endif
        auto loadSafeTensorRange = [&](int st, int end) {
                    fastllm::ScopedLoadTimer _workerWall(
                        fastllm::GetLoadStageTiming().workerWallUs);
                    for (int i = st; i < end; i++) {
                        auto &tensorName = (*activeTensors)[i];
                        auto &tensor = safeTensors.itmeDict[tensorName];
                        if (IsSafeTensorQuantAuxTensorName(safeTensors, tensorName) ||
                            (isAwqModel && (StringEndWith(tensorName, ".scales") || StringEndWith(tensorName, ".qzeros")))) {
                            printLoadingProgress(tensor.bytes);
                            continue;
                        }
                        if (model->WantsChunkedWeight(tensorName)) {
                            const std::string pairName = model->ChunkedWeightPair(tensorName);
                            auto pairIt = safeTensors.itmeDict.find(pairName);
                            AssertInFastLLM(!pairName.empty() && pairIt != safeTensors.itmeDict.end(),
                                "Chunked weight pair metadata is missing: " + tensorName);
                            bool startPair = false;
                            {
                                std::lock_guard<std::mutex> lock(chunkedMutex);
                                if (chunkedConsumed.count(tensorName)) continue;
                                const std::string canonical = std::min(tensorName, pairName);
                                startPair = chunkedStarted.insert(canonical).second;
                            }
                            if (!startPair) continue;
                            SafeTensorItem &pairTensor = pairIt->second;
                            const uint64_t chunkBytes = model->ChunkedWeightBytes(
                                tensorName, tensor.bytes);
                            const uint64_t pairChunkBytes = model->ChunkedWeightBytes(
                                pairName, pairTensor.bytes);
                            AssertInFastLLM(chunkBytes > 0 && pairChunkBytes > 0 &&
                                chunkBytes <= kQwen4HostLoadBudgetBytes &&
                                pairChunkBytes <= kQwen4HostLoadBudgetBytes - chunkBytes,
                                "Chunked weight frontier exceeds the host load budget.");
                            const uint64_t chunks = (tensor.bytes + chunkBytes - 1) / chunkBytes;
                            for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
                                const uint64_t offset = chunk * chunkBytes;
                                const uint64_t bytesA = std::min(chunkBytes, tensor.bytes - offset);
                                const uint64_t pairOffset = chunk * pairChunkBytes;
                                const uint64_t bytesB = std::min(pairChunkBytes,
                                    pairTensor.bytes > pairOffset ? pairTensor.bytes - pairOffset : 0);
                                AssertInFastLLM(bytesB > 0,
                                    "Chunked weight pair has fewer expert bytes than its mate.");
                                StreamingLoadBudget::Lease lease;
                                { fastllm::ScopedLoadTimer _budgetWait(
                                      fastllm::GetLoadStageTiming().budgetWaitUs);
                                  lease = loadBudget.Acquire(bytesA + bytesB); }
                                std::vector<uint8_t> bufferA(bytesA), bufferB(bytesB);
                                std::string readError;
                                AssertInFastLLM(tensor.ReadRawRange(
                                    offset, bytesA, bufferA.data(), bufferA.size(), &readError),
                                    "Chunked weight range read failed: " + tensorName +
                                    " (" + readError + ")");
                                AssertInFastLLM(pairTensor.ReadRawRange(
                                    pairOffset, bytesB, bufferB.data(), bufferB.size(), &readError),
                                    "Chunked weight range read failed: " + pairName +
                                    " (" + readError + ")");
                                AssertInFastLLM(model->ConsumeWeightChunk(
                                    tensorName, tensor.shape, tensor.dtype, offset,
                                    bufferA.data(), bufferA.size()),
                                    "Model rejected chunked weight: " + tensorName);
                                AssertInFastLLM(model->ConsumeWeightChunk(
                                    pairName, pairTensor.shape, pairTensor.dtype, pairOffset,
                                    bufferB.data(), bufferB.size()),
                                    "Model rejected chunked weight: " + pairName);
                            }
                            model->FinishChunkedWeight(tensorName);
                            model->FinishChunkedWeight(pairName);
                            {
                                std::lock_guard<std::mutex> lock(chunkedMutex);
                                chunkedConsumed.insert(tensorName);
                                chunkedConsumed.insert(pairName);
                            }
                            printLoadingProgress(tensor.bytes);
                            printLoadingProgress(pairTensor.bytes);
                            continue;
                        }
                        {
                            std::lock_guard<std::mutex> lock(chunkedMutex);
                            if (chunkedConsumed.count(tensorName)) continue;
                        }
                        StreamingLoadBudget::Lease tensorLease;
                        auto prefetched = useLayerRawPrefetch && tensor.dtype == "F8_E4M3"
                            ? rawPrefetch.Take({tensorName, tensor.fileName,
                                                tensor.data_offsets[0], tensor.bytes})
                            : PrefetchedRawTensor{};
                        ScopedPrefetchedRawTensor prefetchedScope(prefetched);
                        if (prefetched) tensorLease = std::move(prefetched.lease);
                        std::string scaleTensorName = "";
                        std::string qzeroTensorName = "";
                        PackedInt4GroupInfo packedInt4Info;
                        const bool isPackedInt4Group =
                            TryGetPackedInt4GroupInfo(
                                safeTensors, tensorName,
                                packedInt4Info);

                        for (auto &it : tensorMap[tensorName]) {
                            auto oriDataType = DataType::FLOAT32;
                            std::string weightName = it.first;
                            // Other workers merge/erase entries in this unordered_map.
                            // Resolve an element under the same mutex, then import its
                            // payload in parallel. It cannot be consumed until this
                            // worker publishes weightName in allFinishNames below.
                            Data *destinationWeight = nullptr;
                            {
                                std::lock_guard<std::mutex> weightGuard(locker);
                                destinationWeight = &model->weight.weight.at(weightName);
                            }
                            auto dataType = defaultLinearType(it.second, tensorName);
                            int ggmlType = -1;
                            fastllm::ScopedLoadTimer _dtypeParse(
                                fastllm::GetLoadStageTiming().dtypeParseUs);

                            bool isMoeLinear = model->moeLinears.find(weightName) != model->moeLinears.end();
                            // With no explicit --moe_dtype, AWQ experts inherit the global
                            // INT4_GROUP type and must also inherit the source AWQ group size.
                            // The Python API's unused moeGroupCnt default is 128, which would
                            // otherwise reinterpret group-32 expert weights as group-128.
                            int curGroupCnt = isMoeLinear
                                    ? ((isAwqModel && !useMoeDataType) ? awqGroupCnt : moeGroupCnt)
                                    : groupCnt;

                            if (canApplyDtypeRule(weightName, it.second) &&
                                dtypeRules.size() > 0) {
                                ParseDataType(weightName, dtypeRules, dataType, curGroupCnt, ggmlType);
                            }
                            if (isAwqModel) {
                                ResolveAwqUnquantizedDataType(tensor.dtype, dataType);
                            }
                            ValidateCompactE4M3NVFP4Request(
                                safeTensors, tensorName, dataType);
                            if (dataType >= DATA_AUTO_NONE) {
                                // AUTO类型
                                dataType = ResolveSafeTensorAutoDataType(safeTensors, tensorName,
                                                                         dataType, linearDataType,
                                                                         oriDataType);
                            }
                            if (tensor.dtype != "F8_E4M3" && dataType == DataType::FP8_E4M3) {
                                dataType = DataType::FLOAT16;
                            }
                            ResolvePackedFP4DataType(safeTensors, tensorName, dataType);
                            if (tensor.dtype == "I64") {
                                dataType = DataType::INT32PARAM;
                                oriDataType = DataType::INT32PARAM;
                            }
                            if (tensor.dtype == "BF16" &&
                                (dataType == DataType::FLOAT16 || dataType == DataType::BFLOAT16 ||
                                    dataType == DataType::INT8 || dataType == DataType::INT4_GROUP ||
                                    dataType == DataType::INT4_GROUP32 || dataType == DataType::INT4_NOZERO)) {
                                oriDataType = DataType::BFLOAT16;
                            }
                            if (tensor.dtype == "F16" && 
                                dataType == DataType::FLOAT16) {
                                oriDataType = DataType::FLOAT16;
                            }
                            if (tensor.dtype == "F8_E4M3" &&
                                (dataType == DataType::FLOAT32 || dataType == DataType::FLOAT16 || dataType == DataType::BFLOAT16 || dataType == DataType::INT8
                                || dataType == DataType::INT4_GROUP || dataType == DataType::INT4_NOZERO
                                || dataType == DataType::INT2_GROUP
                                || dataType == DataType::DATA_GGUF_FORMAT)) {
                                oriDataType = DataType::FLOAT32;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensorName);
                            }
                            if (tensor.dtype == "F8_E4M3" && 
                                (dataType == FP8_E4M3)) {
                                oriDataType = DataType::FP8_E4M3;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensorName);
                            }
                            DataType packedFp4DataType;
                            if (TryGetPackedFP4DataType(safeTensors, tensorName, packedFp4DataType)) {
                                oriDataType =
                                    (dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                                     dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) &&
                                    packedFp4DataType == DataType::NVFP4_BLOCK_16
                                        ? dataType : packedFp4DataType;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensorName);
                            }
                            if (isPackedInt4Group) {
                                dataType = packedInt4Info.dataType;
                                oriDataType = packedInt4Info.dataType;
                                curGroupCnt = packedInt4Info.groupCnt;
                                scaleTensorName =
                                    packedInt4Info.scaleTensorName;
                            }

                            if (tensor.dtype == "I32" && isAwqModel && StringEndWith(tensorName, "qweight")) {
                                std::string name = tensorName.substr(0, tensorName.size() - strlen("qweight"));
                                oriDataType = DataType::FLOAT32;
                                scaleTensorName = name + "scales";
                                qzeroTensorName = name + "qzeros";
                                AssertInFastLLM(safeTensors.itmeDict.find(scaleTensorName) != safeTensors.itmeDict.end() &&
                                                safeTensors.itmeDict.find(qzeroTensorName) != safeTensors.itmeDict.end(),
                                                "Tensor error: can't find AWQ scalse / qzeros.");
                                if (dataType == INT4_GROUP && curGroupCnt == awqGroupCnt) {
                                    oriDataType = INT4_GROUP;
                                }
                            }

                            if (tensor.source && tensor.source->StoredType() != DATA_AUTO_NONE)
                                dataType = oriDataType = tensor.source->StoredType();
                            const auto projection = projectionFormats.empty() ? projectionFormats.end() :
                                projectionFormats.find({tensorName, weightName});
                            const DataType format = projection == projectionFormats.end() ? DATA_AUTO_NONE : projection->second;
                            if (format != DATA_AUTO_NONE) {
                                oriDataType = tensor.dtype == "BF16" ? BFLOAT16 : FLOAT16;
                                dataType = destinationWeight->dataType;
                            }
                            _dtypeParse.Stop();
                            WeightType diskLazyWeightType = GetDiskLazyWeightType(
                                model, weightName, tensor.bytes, mergeIndex);
                            bool diskLazyWeight = diskLazyWeightType != WeightType::NONE;
                            AssertInFastLLM(!diskLazyWeight || !tensor.source,
                                "Compound source disk execution is not supported; choose CPU, NUMA or CUDA expert storage.");
                            DataType stored;
                            if (model->DeferDenseWeight(weightName) && !diskLazyWeight && !tensor.source &&
                                scaleTensorName.empty() && loraDicts.count(weightName) == 0 &&
                                !isPackedInt4Group && it.second != DATA_AUTO_CONV &&
                                GetSafeTensorSourceDataType(tensor.dtype, stored) &&
                                (stored == FLOAT32 || stored == FLOAT16 || stored == BFLOAT16) &&
                                (dataType == FLOAT32 || dataType == FLOAT16 || dataType == BFLOAT16)) {
                                DiskWeightPart part;
                                part.fileName = std::filesystem::absolute(tensor.fileName).string();
                                part.fileOffset = tensor.data_offsets.front();
                                part.bytes = tensor.bytes;
                                part.sourceDataType = stored;
                                std::lock_guard<std::mutex> lock(model->deferredDenseWeightsMutex);
                                model->deferredDenseWeights.emplace(weightName,
                                    basellm::DeferredDenseWeight{std::move(part),
                                        format != DATA_AUTO_NONE ? format : oriDataType});
                            } else if (diskLazyWeight) {
                                if (packedInt4Info.isAffine) {
                                    ErrorInFastLLM(
                                        "Disk device does not support compressed-tensors asymmetric INT4 lazy weights yet: " +
                                        weightName + "\n");
                                }
                                if (isAwqModel || loraDicts.find(weightName) != loraDicts.end()) {
                                    ErrorInFastLLM("Disk device does not support AWQ/lora lazy weight yet: " + weightName + "\n");
                                }
                                if (tensor.dtype == "fastllm") {
                                    SetDiskFastllmWeightMeta(*destinationWeight, tensor,
                                                            diskLazyWeightType);
                                } else {
                                    SafeTensorItem *scaleTensor = nullptr;
                                    DataType diskDataType = dataType;
                                    if (scaleTensorName != "") {
                                        if (tensor.dtype == "F8_E4M3") {
                                            diskDataType = DataType::FP8_E4M3;
                                        } else if (TryGetPackedFP4DataType(safeTensors, tensorName, packedFp4DataType)) {
                                            diskDataType = packedFp4DataType == DataType::NVFP4_BLOCK_16 ?
                                                DataType::NVFP4_BLOCK_16_E4M3 : packedFp4DataType;
                                        } else {
                                            ErrorInFastLLM("Disk MoE only supports scaled safetensors for FP8/NVFP4 expert weight: " + weightName + "\n");
                                        }
                                        scaleTensor = &safeTensors.itmeDict[scaleTensorName];
                                        AssertInFastLLM(scaleTensor->dtype == "F32" || scaleTensor->dtype == "BF16" ||
                                                        scaleTensor->dtype == "F8_E8M0" || scaleTensor->dtype == "F8_E4M3" ||
                                                        scaleTensor->dtype == "U8",
                                                        "Tensor scale error: scale's dtype should be F32, BF16, F8_E8M0, F8_E4M3 or U8.");
                                        if (!(((diskDataType == DataType::NVFP4 ||
                                                (diskDataType == DataType::FP8_E4M3 &&
                                                 diskLazyWeightType == WeightType::EMBEDDING)) &&
                                               (scaleTensor->dtype == "F8_E8M0" || scaleTensor->dtype == "U8")) ||
                                              ((diskDataType == DataType::NVFP4_BLOCK_16 ||
                                                diskDataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                                                diskDataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) && scaleTensor->dtype == "F8_E4M3"))) {
                                            scaleTensor->CreateBuffer(DataType::FLOAT32);
                                        }
                                    }
                                    float globalScale = 1.0f;
                                    if (diskDataType == DataType::NVFP4_BLOCK_16_E4M3) {
                                        const std::string name = FindSafeTensorScale2TensorName(safeTensors, tensorName);
                                        if (!name.empty()) {
                                            auto &scale2 = safeTensors.itmeDict.at(name);
                                            scale2.CreateBuffer(DataType::FLOAT32);
                                            AssertInFastLLM(scale2.len == 1, "Disk NVFP4 global scale must be scalar.");
                                            globalScale = ((float*)scale2.buffer)[0];
                                            if (StringEndWith(scale2.tensorName, ".weight_global_scale")) {
                                                AssertInFastLLM(globalScale != 0, "Disk NVFP4 inverse scale is zero.");
                                                globalScale = 1.0f / globalScale;
                                            }
                                            scale2.ClearBuffer();
                                        }
                                    }
                                    SetDiskWeightMeta(*destinationWeight, tensor, diskDataType,
                                                      scaleTensor, diskLazyWeightType, globalScale);
                                    if (scaleTensor != nullptr) {
                                        scaleTensor->ClearBuffer();
                                    }
                                }
                            } else {
                                // Disk metadata has no payload allocation and
                                // must not consume a full tensor's read budget.
                                if (!tensorLease) {
                                    fastllm::ScopedLoadTimer _budgetWait(
                                        fastllm::GetLoadStageTiming().budgetWaitUs);
                                    tensorLease = loadBudget.Acquire(
                                        std::max<uint64_t>(tensor.bytes, 1));
                                }
                                if (packedInt4Info.isAffine) {
                                    auto &scaleTensor = safeTensors.itmeDict[
                                        packedInt4Info.scaleTensorName];
                                    auto &qzeroTensor = safeTensors.itmeDict[
                                        packedInt4Info.zeroTensorName];
                                    auto &weightShapeTensor =
                                        safeTensors.itmeDict[
                                            packedInt4Info.shapeTensorName];
                                    scaleTensor.CreateBuffer(
                                        DataType::FLOAT32);
                                    tensor.CreateBufferWithPackedAffineInt4Group(
                                        scaleTensor, qzeroTensor,
                                        weightShapeTensor,
                                        packedInt4Info.groupCnt);
                                    scaleTensor.ClearBuffer();
                                } else if (format != DATA_AUTO_NONE) {
                                    tensor.ClearBuffer();
                                    tensor.buffer = new uint8_t[tensor.bytes];
                                    tensor.ReadRawData(tensor.buffer, tensor.bytes);
                                } else if (scaleTensorName == "") {
                                    tensor.CreateBuffer(oriDataType);
                                } else if(!isAwqModel) {
                                    auto &scaleTensor = safeTensors.itmeDict[scaleTensorName];
                                    AssertInFastLLM(scaleTensor.dtype == "F32" || scaleTensor.dtype == "BF16" ||
                                                    scaleTensor.dtype == "F8_E8M0" || scaleTensor.dtype == "F8_E4M3" ||
                                                    scaleTensor.dtype == "U8"
                                        , "Tensor scale error: scale's dtype should be F32, BF16, F8_E8M0, F8_E4M3 or U8.");
                                    bool keepScalePacked = (oriDataType == DataType::NVFP4 &&
                                                            (scaleTensor.dtype == "F8_E8M0" || scaleTensor.dtype == "U8")) ||
                                                           ((oriDataType == DataType::NVFP4_BLOCK_16 ||
                                                             oriDataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                                                             oriDataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) &&
                                                            scaleTensor.dtype == "F8_E4M3") ||
                                                           packedInt4Info.dataType == DataType::INT4_GROUP32;
                                    if (!keepScalePacked) {
                                        scaleTensor.CreateBuffer(DataType::FLOAT32);
                                    } else if (packedInt4Info.dataType == DataType::INT4_GROUP32) {
                                        scaleTensor.CreateBuffer(DataType::BFLOAT16);
                                    }
                                    SafeTensorItem *scale2Tensor = nullptr;
                                    std::string scale2TensorName = FindSafeTensorScale2TensorName(safeTensors, tensorName);
                                    if ((oriDataType == DataType::NVFP4_BLOCK_16 ||
                                         oriDataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                                         oriDataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED) && scale2TensorName != "") {
                                        scale2Tensor = &safeTensors.itmeDict[scale2TensorName];
                                    }
                                    if (isPackedInt4Group) {
                                        tensor.CreateBufferWithPackedInt4Group(scaleTensor,
                                                                               packedInt4Info.groupCnt,
                                                                               packedInt4Info.dataType);
                                        scaleTensor.ClearBuffer();
                                    } else {
                                        tensor.CreateBufferWithScale(oriDataType, scaleTensor, scale2Tensor);
                                    }
                                    if (scale2Tensor != nullptr) {
                                        scale2Tensor->ClearBuffer();
                                    }
                                } else {
                                    auto &scaleTensor = safeTensors.itmeDict[scaleTensorName];
                                    auto &qzeroTensor = safeTensors.itmeDict[qzeroTensorName];
                                    scaleTensor.CreateBuffer(DataType::FLOAT32);
                                    tensor.CreateBufferWithAWQ(oriDataType, scaleTensor, qzeroTensor);
                                }

                                if (loraDicts.find(weightName) != loraDicts.end()) {
                                std::string loraA = loraDicts[weightName].first;
                                std::string loraB = loraDicts[weightName].second;

                                int inDim = loraTensors->itmeDict[loraA].intShape[1];
                                int outDim = loraTensors->itmeDict[loraB].intShape[0];
                                int lora = loraTensors->itmeDict[loraA].intShape[0];

                                AssertInFastLLM((loraTensors->itmeDict[loraA].dtype == "F32" || 
                                                loraTensors->itmeDict[loraA].dtype == "F16" ||
                                                loraTensors->itmeDict[loraA].dtype == "BF16") && 
                                                (loraTensors->itmeDict[loraB].dtype == "F32" || 
                                                loraTensors->itmeDict[loraB].dtype == "F16" ||
                                                loraTensors->itmeDict[loraB].dtype == "BF16"), 
                                                "Lora error: lora's dtype should be F32 or F16 or BF16.");
                                loraTensors->itmeDict[loraA].CreateBuffer(DataType::FLOAT32);
                                loraTensors->itmeDict[loraB].CreateBuffer(DataType::FLOAT32);
                                float *weightA = (float*)loraTensors->itmeDict[loraA].buffer;
                                float *weightB = (float*)loraTensors->itmeDict[loraB].buffer;

                                std::vector <float> loraFactor;
                                loraFactor.resize(inDim * outDim, 0.0f);
                                for (int i = 0; i < outDim; i++) {
                                    for (int j = 0; j < lora; j++) {
                                        for (int k = 0; k < inDim; k++) {
                                            loraFactor[i * inDim + k] += weightB[i * lora + j] * weightA[j * inDim + k];
                                        }
                                    }
                                }
                                for (int i = 0; i < loraFactor.size(); i++) {
                                    loraFactor[i] *= loraScaling;
                                }

                                loraTensors->itmeDict[loraA].ClearBuffer();
                                loraTensors->itmeDict[loraB].ClearBuffer();

                                if (oriDataType == DataType::BFLOAT16) {
                                    uint16_t *fp16Weight = (uint16_t*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        uint32_t now = fp16Weight[i] << 16;
                                        float newV = ((float*)&now)[0] + loraFactor[i];
                                        fp16Weight[i] = ((uint32_t*)&newV)[0] >> 16;
                                    }
                                } else if (oriDataType == DataType::FLOAT16) {
                                    uint16_t *fp16Weight = (uint16_t*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        fp16Weight[i] = float_to_half(half_to_float(fp16Weight[i]) + loraFactor[i]);
                                    }
                                } else if (oriDataType == DataType::FLOAT32) {
                                    float *fp32Weight = (float*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        fp32Weight[i] = fp32Weight[i] + loraFactor[i];
                                    }
                                } else {
                                    ErrorInFastLLM("Lora error, dtype should be float32, float16 or bfloat16.");
                                }
                                }

                                if (tensor.dtype == "fastllm") {
                                    destinationWeight->CreateFromFastllmFormat(tensor.buffer, tensor.bytes);
                                } else {
                                    if (it.second == DATA_AUTO_CONV) {
                                        tensor.Transpose(oriDataType);
                                    }
                                    Data &loadedWeight = *destinationWeight;
                                    if (format != DATA_AUTO_NONE) {
                                        if (draftSourceHead && weightName == "lm_head.weight")
                                            draftSourceHead->CreateFromOriData(WeightType::AUTO, oriDataType,
                                                tensor.buffer, nullptr, nullptr);
                                        LoadQuantizedProjection(loadedWeight, format, oriDataType,
                                            reinterpret_cast<const uint16_t *>(tensor.buffer));
                                    } else if (!TryAdoptSafeTensorBuffer(
                                            loadedWeight, tensor, oriDataType,
                                            tensorMap[tensorName].size() == 1,
                                            it.second == DATA_AUTO_CONV,
                                            loraDicts.find(weightName) !=
                                                loraDicts.end())) {
                                        loadedWeight.CreateFromOriData(
                                            WeightType::AUTO, oriDataType,
                                            tensor.buffer, tensor.minsBuffer,
                                            tensor.scalesBuffer, curGroupCnt,
                                            tensor.blockK, tensor.blockM);
                                    }
                                }
                                if (it.second == DATA_AUTO_LINEAR || it.second == DATA_AUTO_CONV)
                                    destinationWeight->CalcWeightSum();
                            }
                            tensor.ClearBuffer();

#ifdef USE_NUMAS
                            auto down = directHostDown.find(weightName);
                            if (down != directHostDown.end())
                                TryImportHostMoe(*destinationWeight, *destinationWeight, nullptr, down->second);
#endif
                            // Match the GGUF loader: publish, merge, erase and
                            // register weights as one map mutation transaction.
                            // Publish only complete tensors. Exclusive host gate/up pairs transfer
                            // both source nodes to the winning worker while it owns this lock.
                            fastllm::ScopedLoadTimer _lockerWait(fastllm::GetLoadStageTiming().lockerWaitUs);
                            std::unique_lock<std::mutex> weightGuard(locker);
                            _lockerWait.Stop();
                            allFinishNames.insert(weightName);
                            model->OnWeightLoaded(weightName, allFinishNames);
                            if (model->IsWeightConsumedAfterLoad(weightName)) {
                                continue;
                            }
                            // 检查是否需要合并权重
                            bool needMerge = false;
                            fastllm::ScopedLoadTimer _mergeProcess(
                                fastllm::GetLoadStageTiming().mergeProcessUs);
                            for (size_t ruleId : FindWeightMergeRules(mergeIndex, weightName)) {
                                auto &rule = model->weightMergeRules[ruleId];
                                needMerge = true;
                                bool canMerge = true;
                                for (auto &name : rule.allInputs) {
                                    if (allWeightNames.find(name) != allWeightNames.end() && 
                                        allFinishNames.find(name) == allFinishNames.end()) {
                                        canMerge = false;
                                    }
                                }
                                if (!canMerge) {
                                    continue;
                                }
                                for (auto &it : rule.rules) {
                                    for (auto input : it.inputs) {
                                        if (model->weight[input].dims.size() == 2) {
                                            if (!CanConcatWeightRows(model->weight[input], model->weight[it.inputs[0]])) {
                                                canMerge = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (!canMerge) {
                                    continue;
                                }

                                for (auto &it : rule.rules) {
                                    if (allWeightNames.find(it.inputs[0]) == allWeightNames.end()) {
                                        continue;
                                    }
#ifdef USE_NUMAS
                                    auto gateUp = directHostGateUps.find(it.output);
                                    if (gateUp != directHostGateUps.end() && TryImportHostGateUp(
                                            model->weight, it, weightGuard, gateUp->second)) {
                                        allFinishNames.insert(it.output);
                                        model->OnWeightLoaded(it.output, allFinishNames);
                                        continue;
                                    }
#endif
                                    std::string mergedWeightName = it.output;
                                    int dim0Len = 0;
                                    for (auto input : it.inputs) {
                                        dim0Len += model->weight[input].dims[0];
                                    }
                                    if (model->weight[it.inputs[0]].dims.size() == 1) {
                                        std::string input0 = it.inputs[0];
                                        std::string mergeName = it.output;
                                        if (model->weight[input0].dataType == DATA_GGUF_FORMAT) {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType);
                                            model->weight[mergeName].ggmlType = ((ggml_tensor*) model->weight[input0].ggmlTensor)->type;
                                            model->weight[mergeName].Resize({dim0Len});
                                        } else {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType, {dim0Len});
                                        }
                                        Data &mergeData = model->weight[mergeName];
                                        mergeData.name = mergeName;
                                        mergeData.isModelWeight = true;
                                        mergeData.Allocate();
                                        uint64_t offset = 0;
                                        for (auto input : it.inputs) {
                                            memcpy(mergeData.cpuData + offset, model->weight[input].cpuData, model->weight[input].GetBytes());
                                            offset += model->weight[input].GetBytes();
                                        }
                                    } else {
                                        std::string input0 = it.inputs[0];
                                        std::string mergeName = it.output;
                                        if (model->weight[input0].dataType == DATA_GGUF_FORMAT) {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType);
                                            model->weight[mergeName].ggmlType = ((ggml_tensor*) model->weight[input0].ggmlTensor)->type;
                                            model->weight[mergeName].Resize({dim0Len, model->weight[input0].dims[1]});
                                        } else {
                                            model->weight[mergeName] = Data(model->weight[input0].dataType, {dim0Len, model->weight[input0].dims[1]});
                                        }
                                        Data &mergeData = model->weight[mergeName];
                                        mergeData.name = mergeName;
                                        mergeData.isModelWeight = true;
                                        mergeData.perChannelAxis = model->weight[input0].perChannelAxis;
                                        mergeData.group = model->weight[input0].group;
                                        mergeData.groupCnt = model->weight[input0].groupCnt;
                                        mergeData.blockK = model->weight[input0].blockK;
                                        mergeData.blockM = model->weight[input0].blockM;
                                        std::vector<const Data *> parts;
                                        for (const auto &input : it.inputs) parts.push_back(&model->weight[input]);
                                        ConfigureWeightRowConcat(mergeData, parts);


                                        if (AllInputsAreDiskWeights(model->weight.weight, it.inputs)) {
                                            MergeDiskWeightMeta(model->weight.weight, it.inputs, mergeData);
                                        } else {
                                            mergeData.Allocate();
                                            uint64_t offset = 0;
                                            uint64_t scaleOffset = 0;
                                            bool compactNVFP4 = IsCompactNVFP4Weight(mergeData);
                                            for (auto input : it.inputs) {
                                                mergeData.perChannelsConfigs = AppendVector(mergeData.perChannelsConfigs, model->weight[input].perChannelsConfigs);
                                                mergeData.zeros = AppendVector(mergeData.zeros, model->weight[input].zeros);
                                                mergeData.scales = AppendVector(mergeData.scales, model->weight[input].scales);
                                                mergeData.mins = AppendVector(mergeData.mins, model->weight[input].mins);
                                                mergeData.halfScales = AppendVector(mergeData.halfScales, model->weight[input].halfScales);
                                                if (compactNVFP4) {
                                                    AppendCompactNVFP4Weight(mergeData, model->weight[input], offset, scaleOffset);
                                                } else {
                                                    memcpy(mergeData.cpuData + offset, model->weight[input].cpuData, model->weight[input].GetBytes());
                                                    offset += model->weight[input].GetBytes();
                                                }
                                            }

                                            mergeData.CalcWeightSum();
#ifdef USE_TFACC
                                            try {
                                                if (model->ShouldRegisterSpecialWeightForDeviceType(mergeName, "tfacc")) {
                                                    mergeData.weightSum.resize(1);
                                                    RegisterFastllmData(&mergeData, it.type);
                                                }
                                            } catch (...) {
                                            }
#endif
#if defined(USE_NUMAS)
                                            try {
                                                if (model->ShouldRegisterSpecialWeightForDeviceType(mergeName, "numa")) {
                                                    mergeData.weightSum.resize(1);
                                                    RegisterNumas(&mergeData, it.type);
                                                }
                                            } catch (...) {
                                            }
#endif
                                            model->MoveSpecialWeightToCudaIfNeeded(mergeName, mergeData);
                                        }
                                    }

                                    allFinishNames.insert(mergedWeightName);
                                    model->OnWeightLoaded(mergedWeightName, allFinishNames);
                                    if (stableWeightNodes) {
                                        // Release payloads at the original point, but keep
                                        // map nodes while other workers may read the map.
                                        ReleaseMergedInputs(model->weight.weight, it.inputs,
                                                            consumedWeightNodes);
                                    } else {
                                        for (auto input : it.inputs) {
                                            model->weight.weight.erase(input);
                                        }
                                    }
                                }
                            }
                            _mergeProcess.Stop();
#ifdef USE_TFACC
                            try {
                                if (!needMerge && model->ShouldRegisterSpecialWeightForDeviceType(weightName, "tfacc")) {
                                    auto weightIt = model->weight.weight.find(weightName);
                                    if (weightIt != model->weight.weight.end()) {
                                        weightIt->second.weightSum.resize(1);
                                        RegisterFastllmData(&weightIt->second, model->specialWeights[weightName]);
                                    }
                                }
                            } catch (...) {
                            }
#endif
#if defined(USE_NUMAS)
                            try {
                                if (!needMerge && model->ShouldRegisterSpecialWeightForDeviceType(weightName, "numa")) {
                                    auto weightIt = model->weight.weight.find(weightName);
                                    if (weightIt != model->weight.weight.end() && weightIt->second.numasData.empty()) {
                                        weightIt->second.weightSum.resize(1);
                                        RegisterNumas(&weightIt->second, model->specialWeights[weightName]);
                                    }
                                }
                            } catch (...) {
                            }
#endif
                            if (!needMerge) {
                                auto weightIt = model->weight.weight.find(weightName);
                                if (weightIt != model->weight.weight.end()) {
                                    model->MoveSpecialWeightToCudaIfNeeded(weightName, weightIt->second);
                                }
                            }
                        }

                        printLoadingProgress(tensor.bytes);
                    }
        };

        auto loadParts = [&](const std::vector<std::pair<int, int>> &ranges) {
            std::vector<std::future<void>> workers;
            for (const auto &range : ranges) {
                if (range.first < range.second)
                    workers.push_back(std::async(std::launch::async, loadSafeTensorRange, range.first, range.second));
            }
            for (auto &worker : workers) worker.get();
        };
        {
        fastllm::ScopedLoadTimer _serialGroups(
            fastllm::GetLoadStageTiming().serialGroupsUs);
        activeTensors = &serialTensors;
        int serialStart = 0;
        while (serialStart < (int)serialTensors.size()) {
            rawPrefetch.Join();
            int priority = model->GetWeightLoadPriority(serialTensors[serialStart],
                                                        tensorMap[serialTensors[serialStart]]);
            int serialEnd = serialStart + 1;
            while (serialEnd < (int)serialTensors.size() &&
                   model->GetWeightLoadPriority(serialTensors[serialEnd],
                                                tensorMap[serialTensors[serialEnd]]) == priority) {
                serialEnd++;
            }
            std::set<std::string> groupWeightNames;
            for (int i = serialStart; i < serialEnd; i++) {
                for (auto &mapped : tensorMap[serialTensors[i]]) {
                    groupWeightNames.insert(mapped.first);
                }
            }
            if (stableWeightNodes) {
                PrepareMergeOutputNodes(model->weight.weight, model->weightMergeRules,
                                        weightMergeIndex, groupWeightNames);
            }
            model->OnWeightLoadGroupStarted(groupWeightNames);
            int groupThreadNum = std::min(threadNum, std::max(1, serialEnd - serialStart));
            if (groupThreadNum <= 1) {
                loadSafeTensorRange(serialStart, serialEnd);
            } else {
                loadParts(buildSafeTensorParts(serialTensors, serialStart, serialEnd, groupThreadNum));
            }
            if (stableWeightNodes) {
                EraseConsumedWeightNodes(model->weight.weight, consumedWeightNodes);
            }
            // Drop unused raw slots before reserving the next window, including
            // before the larger lm_head group which uses the ordinary reader.
            rawPrefetch.Clear();
            // Current layer's read/merge workers have joined. Read only the
            // next FP8 decoder layer while this finish callback uploads the
            // current layer; never run model callbacks or conversions ahead.
            if (useLayerRawPrefetch && priority >= 100000 &&
                priority < 100000 + model->block_cnt - 1 &&
                serialEnd < (int)serialTensors.size()) {
                std::vector<RawPrefetchRange> nextRanges;
                for (int i = serialEnd; i < (int)serialTensors.size(); ++i) {
                    const auto &name = serialTensors[i];
                    if (model->GetWeightLoadPriority(name, tensorMap[name]) != priority + 1) break;
                    const auto &tensor = safeTensors.itmeDict.at(name);
                    const auto &mapped = tensorMap.at(name);
                    if (tensor.dtype != "F8_E4M3" || mapped.size() != 1 ||
                        IsSafeTensorQuantAuxTensorName(safeTensors, name) ||
                        FindSafeTensorScaleTensorName(safeTensors, name).empty()) continue;
                    const auto weightIt = model->weight.weight.find(mapped[0].first);
                    if (weightIt == model->weight.weight.end() ||
                        weightIt->second.dataType != DataType::FP8_E4M3) continue;
                    nextRanges.push_back({name, tensor.fileName, tensor.data_offsets[0], tensor.bytes});
                }
                rawPrefetch.Start(nextRanges);
            }
            model->OnWeightLoadGroupFinished();
            serialStart = serialEnd;
        }
        }
        rawPrefetch.Clear();
        activeTensors = &tensors;

        if (stableWeightNodes) {
            std::set<std::string> parallelWeightNames;
            for (const auto &tensorName : tensors) {
                for (const auto &mapped : tensorMap[tensorName]) {
                    parallelWeightNames.insert(mapped.first);
                }
            }
            PrepareMergeOutputNodes(model->weight.weight, model->weightMergeRules,
                                    weightMergeIndex, parallelWeightNames);
        }

        {
            fastllm::ScopedLoadTimer _parallelParts(
                fastllm::GetLoadStageTiming().parallelPartsUs);
            loadParts(parts);
        }
        if (stableWeightNodes) {
            EraseConsumedWeightNodes(model->weight.weight, consumedWeightNodes);
        }
        model->OnWeightLoadGroupFinished();
        fastllm::MarkLoadStage(fastllm::GetLoadStageTiming().tLoadMs);
        model->OnModelWeightsLoaded();

        printf("[Fastllm] bounded host load budget: limit=%llu bytes peak=%llu bytes.\n",
               (unsigned long long)loadBudget.Limit(),
               (unsigned long long)loadBudget.Peak());
        fastllm::PrintLoadStageTiming();
        if (useLayerRawPrefetch && fastllm::LoadStageTimingEnabled()) {
            const auto stats = rawPrefetch.Stats();
            printf("[Fastllm] layer raw prefetch: windows=%llu read_calls=%llu read_bytes=%llu "
                   "read_us=%llu join_wait_us=%llu adopted_calls=%llu adopted_bytes=%llu "
                   "read_failures=%llu skipped_windows=%llu max_window_bytes=%llu reader_workers=%llu.\n",
                   (unsigned long long)stats.windows, (unsigned long long)stats.readCalls,
                   (unsigned long long)stats.readBytes, (unsigned long long)stats.readUs,
                   (unsigned long long)stats.joinWaitUs, (unsigned long long)stats.adoptedCalls,
                   (unsigned long long)stats.adoptedBytes, (unsigned long long)stats.readFailures,
                   (unsigned long long)stats.skippedWindows, (unsigned long long)stats.maxWindowBytes,
                   (unsigned long long)stats.readerWorkers);
            fflush(stdout);
        }

        printf("\n");
        fflush(stdout);

        return modelOwner;
    }

    // 从hf文件夹读取，仅支持safetensor格式的模型，然后导出成safetensor格式
    void ExportLLMModelFromHF(const std::string &modelPath, 
                            DataType linearDataType, int groupCnt, const std::string &exportPath, const std::string &modelConfig,
                            const std::string &loraPath, bool useMoeDataType, DataType moeDataType, int moeGroupCnt,
                            const std::string &dtypeConfigString) {
        if (moeGroupCnt == -1) {
            moeGroupCnt = groupCnt;
        }
        // 检查源目录是否存在
        if (!fs::exists(modelPath) || !fs::is_directory(modelPath)) {
            std::cerr << "Source directory does not exist or is not a directory: " << modelPath << std::endl;
            return;
        }

        // 检查目标目录是否存在，如果不存在则创建
        if (!fs::exists(exportPath)) {
            fs::create_directories(exportPath);
        }

        // 遍历源目录中的所有文件
        for (const auto& entry : fs::directory_iterator(modelPath)) {
            if (fs::is_regular_file(entry)) {
                // 获取文件扩展名
                std::string extension = entry.path().extension().string();

                // 如果文件扩展名不是 ".safetensors"，则复制文件
                if (extension != ".safetensors") {
                    fs::path destinationFile = exportPath / entry.path().filename();
                    fs::copy_file(entry.path(), destinationFile, fs::copy_options::overwrite_existing);
                    std::cout << "Copy file: " << entry.path() << " -> " << destinationFile << std::endl;
                }
            }
        }

        std::map <std::string, std::pair <std::string, std::string> > loraDicts;
        SafeTensors *loraTensors = nullptr;
        float loraScaling;
        if (loraPath != "") {
            std::string path = loraPath;
            if (path.back() != '/' || path.back() != '\\') {
                path += "/";
            }
            loraTensors = new SafeTensors({path + "adapter_model.safetensors"});
            for (auto &it : loraTensors->GetSortedItemNames()) {
                if (it.size() >= 31 &&
                    it.substr(0, 17) == "base_model.model." &&
                    (it.substr(it.size() - 14) == ".lora_A.weight" || it.substr(it.size() - 14) == ".lora_B.weight")) {
                    std::string originalName = it.substr(17, it.size() - 31) + ".weight";
                    if (it.substr(it.size() - 14) == ".lora_A.weight") {
                        loraDicts[originalName].first = it;
                    } else {
                        loraDicts[originalName].second = it;
                    }
                }
            }
            std::string loraConfigError;
            auto loraConfig = json11::Json::parse(ReadAllFile(path + "adapter_config.json"), loraConfigError);
            loraScaling = loraConfig["lora_alpha"].number_value() / loraConfig["r"].number_value();
        }

        bool isJsonModel = (modelConfig.size() > 0);
        std::string path = modelPath;
        if (path.back() != '/' || path.back() != '\\') {
            path += "/";
        }
        std::string outputPath = exportPath;
        if (outputPath.back() != '/' && outputPath.back() != '\\') {
            outputPath += "/";
        }

        // 1. 检查是否有 model.safetensors.index.json,如果有就读取
        std::set <std::string> stFiles;
        std::map <std::string, std::string> outputFileDict;
        std::string stIndexFile = path + "model.safetensors.index.json";
        std::string error;
        bool hasSafeTensorIndex = FileExists(stIndexFile);
        if (!hasSafeTensorIndex) {
            stFiles.insert(path + "model.safetensors");
            outputFileDict[path + "model.safetensors"] = outputPath + "model.safetensors";
        } else {
            auto stIndex = json11::Json::parse(ReadAllFile(stIndexFile), error)["weight_map"];
            for (auto it : stIndex.object_items()) {
                stFiles.insert(path + it.second.string_value());
                outputFileDict[path + it.second.string_value()] = outputPath + it.second.string_value();
            }
        }
        SafeTensors safeTensors(stFiles);
        NormalizeRawNVFP4Scales(path, safeTensors);

        // 2. 创建网络基本信息
        std::string configFile = path + "config.json";
        auto config = json11::Json::parse(ReadAllFile(configFile), error);
        std::string modelType = "";
        if (!config["model_type"].is_null()) {
            modelType = config["model_type"].string_value();
        } else {
            modelType = config["architectures"].array_items()[0].string_value();
        }
        basellm *model = CreateModelWithType(modelType);
        /*if (isJsonModel) {
            ((GraphLLMModel*)model)->graphLLMModelConfig->Init(modelConfig);
        }*/
        AddDictRecursion(model, "", config);
        // 4.0 更新模型信息
        model->InitParams();

        // 4.1 读取权重
        auto tensors = safeTensors.GetSortedItemNames();
        auto tensorMap = model->GetTensorMap(tensors);
        tensors.erase(
            std::remove_if(tensors.begin(), tensors.end(),
                [&](const std::string &name) {
                    auto it = tensorMap.find(name);
                    return it == tensorMap.end() || it->second.empty();
                }),
            tensors.end());

        // 如果有需要，为moe设置特定的量化参数
        if (useMoeDataType && model->moeLinears.size() > 0) {
            for (auto &it : tensorMap) {
                for (auto &weight : it.second) {
                    if (model->moeLinears.find(weight.first) != model->moeLinears.end()) {
                        weight.second = moeDataType;
                    }
                }
            }
        }

        std::vector <std::pair <std::string, std::string> > dtypeRules;
        if (dtypeConfigString.size() > 0) {
            auto dtypeConfig = json11::Json::parse(dtypeConfigString, error);
            if (error != "") {
                printf("Parse dtype config faild.\n");
                printf("config = %s\n", dtypeConfigString.c_str());
                printf("error = %s\n", error.c_str());
            } else {
                for (auto &it : dtypeConfig.array_items()) {
                    dtypeRules.push_back(std::make_pair(it["key"].string_value(), it["dtype"].string_value()));
                }
            }
        }

        if (dtypeRules.size() > 0) {
            printf("Dtype rules:\n");
            for (auto &it : dtypeRules) {
                printf("%s: %s\n", it.first.c_str(), it.second.c_str());
            }
        }

        for (auto &file : safeTensors.fileNames) {
            std::map <std::string, Data> weights;
            std::string outputFileName = outputFileDict[file];
            printf("Export weight model: %s\n", outputFileName.c_str());
            std::vector <SafeTensorItem*> items;
            for (auto &it : safeTensors.itmeDict) {
                auto tensorMapIt = tensorMap.find(it.first);
                if (it.second.fileName == file &&
                    tensorMapIt != tensorMap.end() &&
                    !tensorMapIt->second.empty()) {
                    items.push_back(&it.second);
                }
            }

            // 1.0 创建 weights
            json11::Json::object config;
            for (auto it : items) {
                auto &tensor = *it;
                if (IsSafeTensorQuantAuxTensorName(safeTensors, tensor.tensorName)) {
                    continue;
                }
                auto oriDataType = DataType::FLOAT32;
                auto dataType = tensorMap[tensor.tensorName][0].second;
                auto weightName = tensor.tensorName;
                bool isPackedFp4 = IsPackedFP4Tensor(safeTensors, tensor.tensorName);
                PackedInt4GroupInfo packedInt4Info;
                bool isPackedInt4Group = TryGetPackedInt4GroupInfo(
                    safeTensors, tensor.tensorName,
                    packedInt4Info);
                int ggmlType = -1;

                if ((dataType == DATA_AUTO_LINEAR || dataType == DATA_AUTO_CONV) && dtypeRules.size() > 0) {
                    int groupCnt = -1;
                    ParseDataType(weightName, dtypeRules, dataType, groupCnt, ggmlType);
                }
                ResolveExportDataTypeForTensor(tensor, isPackedFp4, linearDataType, oriDataType, dataType);
                if (isPackedInt4Group) {
                    dataType = packedInt4Info.dataType;
                }
                if (tensor.dtype == "I64") {
                    dataType = DataType::INT32PARAM;
                }
                if (dataType== DATA_AUTO_CONV) {
                    std::vector <int> realShape = tensor.intShape;
                    std::swap(realShape[0], realShape[1]);
                    weights[weightName] = Data(dataType, realShape);
                } else if (isPackedFp4) {
                    std::vector<int> realShape = tensor.intShape;
                    realShape[1] *= 2;
                    if (dataType == DATA_GGUF_FORMAT) {
                        weights[weightName] = Data(dataType, ggmlType, realShape);
                    } else {
                        weights[weightName] = Data(dataType, realShape);
                    }
                } else if (isPackedInt4Group) {
                    std::vector<int> realShape = tensor.intShape;
                    realShape.back() *= 8;
                    weights[weightName] = Data(dataType, realShape);
                } else {
                    if (dataType == DATA_GGUF_FORMAT) {
                        weights[weightName] = Data(dataType, ggmlType, tensor.intShape);    
                    } else {
                        weights[weightName] = Data(dataType, tensor.intShape);
                    }
                }
            }

            // 2.0 转模型，存储
            std::vector <std::thread*> threads;
            int threadNum = std::min(16, std::max(4, (int)GetAlivePool()->threads.size()));
            int per = items.size() / threadNum;

            for (int i = 0; i < threadNum; i++) {
                int st = per * i, end = (i == threadNum - 1) ? items.size() : per * (i + 1);
                threads.push_back(
                    new std::thread([&](int st, int end) {
                        for (int i = st; i < end; i++) {
                            auto &tensor = *items[i];
                            if (IsSafeTensorQuantAuxTensorName(safeTensors, tensor.tensorName)) {
                                continue;
                            }
                            std::string scaleTensorName = "";
                            std::string weightName = tensor.tensorName;

                            auto dataType = tensorMap[tensor.tensorName][0].second;
                            auto oriDataType = DataType::FLOAT32;
                            int ggmlType = -1;
                            int curGroupCnt = model->moeLinears.find(weightName) != model->moeLinears.end() ? moeGroupCnt : groupCnt;
                            bool isPackedFp4 = IsPackedFP4Tensor(safeTensors, tensor.tensorName);
                            PackedInt4GroupInfo packedInt4Info;
                            bool isPackedInt4Group =
                                TryGetPackedInt4GroupInfo(
                                    safeTensors, tensor.tensorName,
                                    packedInt4Info);
                            if ((dataType == DATA_AUTO_LINEAR || dataType == DATA_AUTO_CONV) && dtypeRules.size() > 0) {
                                ParseDataType(weightName, dtypeRules, dataType, curGroupCnt, ggmlType);
                                if (dataType == DATA_GGUF_FORMAT) {
                                    printf("weight \"%s\" -> %s\n", weightName.c_str(), ggml_type_name((ggml_type)ggmlType));
                                } else {
                                    printf("weight \"%s\" -> %s", weightName.c_str(), dataTypeNames[dataType][0].c_str());
                                    if (DefaultGroupCnts.find(dataType) != DefaultGroupCnts.end()) {
                                        printf("%d", curGroupCnt);
                                    }
                                    printf("\n");
                                }
                            }

                            ResolveExportDataTypeForTensor(tensor, isPackedFp4, linearDataType, oriDataType, dataType);
                            if (isPackedInt4Group) {
                                dataType = packedInt4Info.dataType;
                                oriDataType = packedInt4Info.dataType;
                                curGroupCnt = packedInt4Info.groupCnt;
                                scaleTensorName =
                                    packedInt4Info.scaleTensorName;
                            }
                            if (tensor.dtype == "I64") {
                                dataType = DataType::INT32PARAM;
                                oriDataType = DataType::INT32PARAM;
                            }
                            if (tensor.dtype == "BF16" &&
                                (dataType == DataType::FLOAT16 || dataType == DataType::INT8 ||
                                 dataType == DataType::INT4_GROUP || dataType == DataType::INT4_GROUP32 ||
                                 dataType == DataType::INT4_NOZERO)) {
                                oriDataType = DataType::BFLOAT16;
                            }
                            if (tensor.dtype == "F16" && 
                                dataType == DataType::FLOAT16) {
                                oriDataType = DataType::FLOAT16;
                            }
                            if (tensor.dtype == "F8_E4M3" && 
                                (dataType == DataType::FLOAT32 || dataType == DataType::FLOAT16 || dataType == DataType::BFLOAT16 || dataType == DataType::INT8 || dataType == DataType::INT4_GROUP || dataType == DataType::INT4_NOZERO || dataType == DataType::DATA_GGUF_FORMAT)) {
                                oriDataType = DataType::FLOAT32;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensor.tensorName);
                            }
                            if (tensor.dtype == "F8_E4M3" && 
                                (dataType == FP8_E4M3)) {
                                oriDataType = DataType::FP8_E4M3;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensor.tensorName);
                            }
                            if (isPackedFp4) {
                                oriDataType = dataType == DataType::NVFP4 ? DataType::NVFP4 : DataType::FLOAT32;
                                scaleTensorName = FindSafeTensorScaleTensorName(safeTensors, tensor.tensorName);
                            }

                            if (packedInt4Info.isAffine) {
                                auto &scaleTensor = safeTensors.itmeDict[
                                    packedInt4Info.scaleTensorName];
                                auto &qzeroTensor = safeTensors.itmeDict[
                                    packedInt4Info.zeroTensorName];
                                auto &weightShapeTensor =
                                    safeTensors.itmeDict[
                                        packedInt4Info.shapeTensorName];
                                scaleTensor.CreateBuffer(
                                    DataType::FLOAT32);
                                tensor.CreateBufferWithPackedAffineInt4Group(
                                    scaleTensor, qzeroTensor,
                                    weightShapeTensor,
                                    packedInt4Info.groupCnt);
                                scaleTensor.ClearBuffer();
                            } else if (scaleTensorName == "") {
                                tensor.CreateBuffer(oriDataType);
                            } else {
                                auto &scaleTensor = safeTensors.itmeDict[scaleTensorName];
                                AssertInFastLLM(scaleTensor.dtype == "F32" || scaleTensor.dtype == "BF16" ||
                                                scaleTensor.dtype == "F8_E8M0" || scaleTensor.dtype == "U8"
                                    , "Tensor scale error: scale's dtype should be F32, BF16, F8_E8M0 or U8.");
                                if (packedInt4Info.dataType == DataType::INT4_GROUP32) {
                                    scaleTensor.CreateBuffer(DataType::BFLOAT16);
                                } else if (!(oriDataType == DataType::NVFP4 &&
                                             (scaleTensor.dtype == "F8_E8M0" || scaleTensor.dtype == "U8"))) {
                                    scaleTensor.CreateBuffer(DataType::FLOAT32);
                                }
                                if (isPackedInt4Group) {
                                    tensor.CreateBufferWithPackedInt4Group(scaleTensor,
                                                                           packedInt4Info.groupCnt,
                                                                           packedInt4Info.dataType);
                                    scaleTensor.ClearBuffer();
                                } else {
                                    tensor.CreateBufferWithScale(oriDataType, scaleTensor);
                                }
                            }

                            if (loraDicts.find(weightName) != loraDicts.end()) {
                                std::string loraA = loraDicts[weightName].first;
                                std::string loraB = loraDicts[weightName].second;

                                int inDim = loraTensors->itmeDict[loraA].intShape[1];
                                int outDim = loraTensors->itmeDict[loraB].intShape[0];
                                int lora = loraTensors->itmeDict[loraA].intShape[0];

                                AssertInFastLLM((loraTensors->itmeDict[loraA].dtype == "F32" || 
                                                    loraTensors->itmeDict[loraA].dtype == "F16" ||
                                                    loraTensors->itmeDict[loraA].dtype == "BF16") && 
                                                    (loraTensors->itmeDict[loraB].dtype == "F32" || 
                                                    loraTensors->itmeDict[loraB].dtype == "F16" ||
                                                    loraTensors->itmeDict[loraB].dtype == "BF16"), 
                                                    "Lora error: lora's dtype should be F32 or F16 or BF16.");
                                loraTensors->itmeDict[loraA].CreateBuffer(DataType::FLOAT32);
                                loraTensors->itmeDict[loraB].CreateBuffer(DataType::FLOAT32);
                                float *weightA = (float*)loraTensors->itmeDict[loraA].buffer;
                                float *weightB = (float*)loraTensors->itmeDict[loraB].buffer;

                                std::vector <float> loraFactor;
                                loraFactor.resize(inDim * outDim, 0.0f);
                                for (int i = 0; i < outDim; i++) {
                                    for (int j = 0; j < lora; j++) {
                                        for (int k = 0; k < inDim; k++) {
                                            loraFactor[i * inDim + k] += weightB[i * lora + j] * weightA[j * inDim + k];
                                        }
                                    }
                                }
                                for (int i = 0; i < loraFactor.size(); i++) {
                                    loraFactor[i] *= loraScaling;
                                }

                                loraTensors->itmeDict[loraA].ClearBuffer();
                                loraTensors->itmeDict[loraB].ClearBuffer();

                                if (oriDataType == DataType::BFLOAT16) {
                                    uint16_t *fp16Weight = (uint16_t*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        uint32_t now = fp16Weight[i] << 16;
                                        float newV = ((float*)&now)[0] + loraFactor[i];
                                        fp16Weight[i] = ((uint32_t*)&newV)[0] >> 16;
                                    }
                                } else if (oriDataType == DataType::FLOAT16) {
                                    uint16_t *fp16Weight = (uint16_t*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        fp16Weight[i] = float_to_half(half_to_float(fp16Weight[i]) + loraFactor[i]);
                                    }
                                } else if (oriDataType == DataType::FLOAT32) {
                                    float *fp32Weight = (float*)tensor.buffer;
                                    for (int i = 0; i < loraFactor.size(); i++) {
                                        fp32Weight[i] = fp32Weight[i] + loraFactor[i];
                                    }
                                } else {
                                    ErrorInFastLLM("Lora error, dtype should be float32, float16 or bfloat16.");
                                }
                            }

                            if (dataType == DATA_AUTO_CONV) {
                                tensor.Transpose(oriDataType);
                            }
                            weights[weightName].CreateFromOriData(WeightType::AUTO, oriDataType, 
                                tensor.buffer, tensor.minsBuffer, tensor.scalesBuffer,
                                curGroupCnt, tensor.blockK, tensor.blockM);
                            tensor.ClearBuffer();
                        }
                    }, st, end)
                );
            }
            for (int i = 0; i < threads.size(); i++) {
                threads[i]->join();
                delete threads[i];
            }

            std::map <std::string, std::vector <long long> > offsets;
            long long currentOffset = 0;
            for (auto it : items) {
                std::string weightName = it->tensorName;
                if (IsSafeTensorQuantAuxTensorName(safeTensors, weightName)) {
                    continue;
                }
                long long currentBytes = weights[weightName].GetFastllmFormateBytes();
                offsets[weightName] = {currentOffset, currentOffset + currentBytes};
                currentOffset += currentBytes;
                std::string dtype = "fastllm";
                DataType realType = weights[weightName].dataType;
                if (realType == FLOAT16) {
                    dtype = "F16";
                } else if (realType == FLOAT32) {
                    dtype = "F32";
                } else if (realType == BFLOAT16) {
                    dtype = "BF16";
                }
                config[weightName] = json11::Json::object {
                        {"dtype", dtype},
                        {"shape", json11::Json(weights[weightName].dims)},
                        {"data_offsets", json11::Json(offsets[weightName])}
                };
            }

            std::string configString = json11::Json(config).dump();
            uint64_t totalLen = 8 + configString.size() + currentOffset;
            std::vector <uint8_t> bytes;
            bytes.resize(currentOffset);

            for (auto it : items) {
                std::string weightName = it->tensorName;
                if (IsSafeTensorQuantAuxTensorName(safeTensors, weightName)) {
                    continue;
                }
                weights[weightName].ExportFastllmFormat(bytes.data() + offsets[weightName][0]);
            }

            FILE *outputFile = fopen(outputFileName.c_str(), "wb");
            uint64_t configLen = configString.size();
            fwrite(&configLen, sizeof(uint64_t), 1, outputFile);
            fwrite(configString.data(), 1, configString.size(), outputFile);
            fwrite(bytes.data(), 1, bytes.size(), outputFile);
            fclose(outputFile);
        }
        if (hasSafeTensorIndex) {
            json11::Json::object exportedWeightMap;
            for (const auto &mapping : tensorMap) {
                if (mapping.second.empty() ||
                    IsSafeTensorQuantAuxTensorName(
                        safeTensors, mapping.first)) {
                    continue;
                }
                auto tensor = safeTensors.itmeDict.find(mapping.first);
                if (tensor == safeTensors.itmeDict.end()) {
                    continue;
                }
                auto output = outputFileDict.find(tensor->second.fileName);
                if (output == outputFileDict.end()) {
                    continue;
                }
                exportedWeightMap[mapping.first] =
                    fs::path(output->second).filename().string();
            }
            uint64_t totalSize = 0;
            for (const auto &output : outputFileDict) {
                if (fs::exists(output.second) && fs::is_regular_file(output.second)) {
                    totalSize += fs::file_size(output.second);
                }
            }
            json11::Json::object metadata = {
                {"total_size", (double)totalSize},
            };
            json11::Json::object index = {
                {"metadata", metadata},
                {"weight_map", exportedWeightMap},
            };
            std::ofstream outputIndex(
                outputPath + "model.safetensors.index.json",
                std::ios::binary | std::ios::trunc);
            AssertInFastLLM(
                outputIndex.good(),
                "Unable to write exported safetensors index.");
            outputIndex << json11::Json(index).dump();
        }
        delete loraTensors;        
        return;
    }
}
