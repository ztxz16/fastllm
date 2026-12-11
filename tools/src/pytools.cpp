//
// Created by huangyuyang on 6/27/23.
//

#include "model.h"
#include "models/mimo_tool_grammar.h"
#include "models/naive_n05_flash.h"
#include "models/clover.h"
#include "models/inkling2.h"
#include "models/qwen4_exp.h"
#include "models/hy4_flash.h"
#include "parallel/model.h"
#include "devices/disk/diskdevice.h"
#include "moe_cache_config.h"
#include "utils/prefix_cache_logging.h"
#if defined(FASTLLM_DISK_PREFIX_CACHE)
#include "utils/disk_prefix_cache.h"
#include "utils/disk_prefix_storage_config.h"
#endif
#include "utils/autotune.h"
#include "cpu_thread_bench.h"

#include <cstring>
#include <csignal>
#include <cstdint>
#include <exception>
#include <string>

#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#endif

#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif

#ifdef WIN32
#define DLL_EXPORT _declspec(dllexport)
#else
#define DLL_EXPORT
#endif

#include "pytools_t2s.cpp"

void signal_handler(int signal) {
    if (signal == SIGINT) {
        printf("into exit\n");
        exit(0);
    }
}

struct FASTLLM_PYTOOLS_INIT {
    FASTLLM_PYTOOLS_INIT () {
        std::signal(SIGINT, signal_handler);
    }
} fastllm_pytools_init;

static thread_local std::string fastllmPytoolsWarmupError;
static thread_local std::string fastllmPytoolsContextResult;
static thread_local std::string fastllmPytoolsCloverError;

template<class Run>
static const char *RunCpuThreadBenchmark(Run run) {
    static thread_local std::string result;
    try {
        result = run();
    } catch (const std::exception &error) {
        result = json11::Json(json11::Json::object{{"error", error.what()}}).dump();
    } catch (const std::string &error) {
        result = json11::Json(json11::Json::object{{"error", error}}).dump();
    } catch (const char *error) {
        result = json11::Json(json11::Json::object{{"error", error ? error : "unknown native calibration error"}}).dump();
    } catch (...) {
        result = "{\"error\":\"unknown native calibration exception\"}";
    }
    return result.c_str();
}

extern "C" {
    DLL_EXPORT bool start_autotune_recording(const char *path) {
        try { return path && fastllm::StartAutotuneRecording(path); }
        catch (...) { return false; }
    }
    DLL_EXPORT bool stop_autotune_recording() {
        try { return fastllm::StopAutotuneRecording(); }
        catch (...) { return false; }
    }
    typedef void (*FastllmModelLoadProgressCallback)(const char *stage,
                                                     uint64_t current,
                                                     uint64_t total,
                                                     uint64_t completedBytes,
                                                     uint64_t totalBytes);

    DLL_EXPORT void set_model_load_progress_callback(FastllmModelLoadProgressCallback callback) {
        if (callback == nullptr) {
            fastllm::ClearModelLoadProgressCallback();
            return;
        }
        fastllm::SetModelLoadProgressCallback(
            [callback](const fastllm::ModelLoadProgress &progress) {
                callback(progress.stage.c_str(),
                         progress.current,
                         progress.total,
                         progress.completedBytes,
                         progress.totalBytes);
            });
    }

    DLL_EXPORT void print_cpu_ins() {
        fastllm::PrintInstructionInfo();
    }

    DLL_EXPORT bool has_device(char *deviceType) {
        return fastllm::HasDeviceType(std::string(deviceType));
    }

    DLL_EXPORT void set_cpu_threads(int threads) {
        fastllm::SetThreads(threads);
    }

    DLL_EXPORT int get_cpu_threads() {
        return fastllm::GetThreads();
    }

    DLL_EXPORT const char *benchmark_cpu_linear_threads(int hidden, int intermediate, int kind,
            const int *counts, int count, int budgetMs) {
        return RunCpuThreadBenchmark([&] {
            if (!counts || count < 1 || count > 8 || hidden < 1 || intermediate < 1 ||
                    budgetMs < 1 || budgetMs > 1000)
                throw std::invalid_argument("invalid CPU linear calibration arguments");
            return BenchmarkCpuLinearThreads(hidden, intermediate, kind, counts, count, budgetMs);
        });
    }

    DLL_EXPORT const char *benchmark_cpu_moe_threads(int hidden, int intermediate, int kind,
            int rows, int topk, const int *counts, int count, int budgetMs) {
        return RunCpuThreadBenchmark([&]() -> std::string {
#ifdef USE_NUMAS
            if (!counts || count < 1 || count > 8 || hidden < 256 || hidden > 8192 ||
                    intermediate < 256 || intermediate > 4096 || rows < 1 ||
                    topk < 1 || topk > 16 || budgetMs < 1 || budgetMs > 1000)
                throw std::invalid_argument("invalid NUMA MoE calibration arguments");
            for (int i = 0; i < count; ++i)
                if (counts[i] < 1 || counts[i] > 128)
                    throw std::invalid_argument("invalid NUMA thread candidate");
            return BenchmarkCpuMoeThreads(hidden, intermediate, kind, rows, topk, counts, count, budgetMs);
#else
            throw std::runtime_error("NUMA calibration requires a USE_NUMAS build");
#endif
        });
    }

    DLL_EXPORT const char *benchmark_cpu_standard_moe_threads(int hidden, int intermediate, int kind, int downKind,
            int rows, int topk, const int *counts, int count, int budgetMs) {
        return RunCpuThreadBenchmark([&]() -> std::string {
#ifdef USE_NUMAS
            if (!counts || count < 1 || count > 8 || hidden < 256 || hidden > 8192 ||
                    intermediate < 256 || intermediate > 4096 || rows < 1 ||
                    topk < 1 || topk > 16 || budgetMs < 1 || budgetMs > 1000)
                throw std::invalid_argument("invalid standard NUMA MoE calibration arguments");
            for (int i = 0; i < count; ++i)
                if (counts[i] < 1 || counts[i] > 128)
                    throw std::invalid_argument("invalid NUMA thread candidate");
            return BenchmarkCpuMoeThreads(hidden, intermediate, kind, rows, topk, counts, count, budgetMs, true, downKind);
#else
            throw std::runtime_error("NUMA calibration requires a USE_NUMAS build");
#endif
        });
    }

    DLL_EXPORT void set_cpu_low_mem(bool low) {
        fastllm::SetLowMemMode(low);
    }

    DLL_EXPORT void set_cuda_embedding(bool cuda_embedding) {
        fastllm::SetCudaEmbedding(cuda_embedding);
    }

    DLL_EXPORT void set_cuda_graph(bool cuda_graph) {
        fastllm::SetCudaGraph(cuda_graph);
    }

    DLL_EXPORT void set_cuda_slab(int mb) {
        fastllm::SetCudaSlabMB(mb);
    }

    DLL_EXPORT void set_moe_cuda_cache(uint64_t bytes) {
        fastllm::SetMoeCudaCacheBytes(bytes);
    }

    DLL_EXPORT void set_moe_cuda_cache_device(int device, uint64_t bytes) {
        fastllm::SetMoeCudaCacheDeviceBytes(device, bytes);
    }

    // CUDA ordinals obey CUDA_VISIBLE_DEVICES, unlike nvidia-smi indices.
    DLL_EXPORT bool get_cuda_memory_info(int device, uint64_t *values) {
#ifdef USE_CUDA
        return values && FastllmCudaGetMemoryInfo(device, values[0], values[1]);
#else
        return false;
#endif
    }

    DLL_EXPORT bool cuda_supports_compact_nvfp4_moe(int device) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        return FastllmCudaNVFP4E4M3GroupedMoeSupported(device);
#else
        return false;
#endif
    }

    DLL_EXPORT bool set_moe_cache_policy(float halfLife, int updateInterval,
            int maxReplacements, uint64_t maxBytes, float minHeat, float margin,
            float factor, int minimumResidence, float prefillPrior, bool rankByBytes) {
        fastllm::MoeCacheConfig config;
        config.halfLife = halfLife;
        config.updateInterval = updateInterval;
        config.maxReplacements = maxReplacements;
        config.maxBytes = maxBytes;
        config.minHeat = minHeat;
        config.replacementMargin = margin;
        config.replacementFactor = factor;
        config.minimumResidence = minimumResidence;
        config.prefillPrior = prefillPrior;
        config.rankByBytes = rankByBytes;
        try {
            fastllm::SetMoeCacheConfig(config);
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }

    DLL_EXPORT void set_moe_cpu_cache(uint64_t bytes) {
        fastllm::SetMoeCpuCacheBytes(bytes);
    }

    DLL_EXPORT void get_disk_moe_cache_stats(uint64_t *values) {
        auto s = fastllm::GetDiskMoeCacheStats();
        uint64_t result[] = {s.cpuBytes, s.cudaBytes, s.cpuHits, s.cudaHits, s.misses,
            s.diskBytes, s.uploads, s.cpuEvictions, s.cudaEvictions};
        std::copy(result, result + 9, values);
    }

    DLL_EXPORT int get_disk_moe_cache_stats_v2(uint64_t *values, int capacity) {
        auto s = fastllm::GetDiskMoeCacheStats();
        const uint64_t result[] = {s.cpuBytes, s.cudaBytes, s.cpuHits, s.cudaHits, s.misses,
            s.diskBytes, s.uploads, s.cpuEvictions, s.cudaEvictions,
            s.cpuCudaOverlapBytes, s.cudaDemotions, s.cudaDemotionBytes,
            s.cpuWorkspaceBytes, s.cpuBufferReuses, s.cpuBufferAllocations,
            s.cpuReclaims, s.asyncMaintenance,
            s.cpuBufferMmaps, s.cpuBufferMunmaps, s.cpuBufferSplits, s.cpuBufferCoalesces,
            s.canonicalPromotionChecks, s.canonicalPromotionRejects, s.canonicalResidenceRejects,
            s.canonicalUploadBytes, s.canonicalUploadUs, s.canonicalDownloadUs,
            s.decodeHandoffD2HCopies, s.decodeHandoffD2HBytes, s.decodeHandoffWaitUs,
            s.decodeOutputH2DCopies, s.decodeOutputH2DBytes,
            s.residentReadbackCopies, s.residentReadbackBytes, s.residentReadbackWaitUs};
        const int count = sizeof(result) / sizeof(result[0]);
        if (values && capacity > 0) std::copy_n(result, std::min(capacity, count), values);
        return count;
    }

    DLL_EXPORT void disable_cuda_malloc() {
#ifdef USE_CUDA
        DisableCudaMalloc();
#endif
    }

    DLL_EXPORT void set_cuda_shared_expert(bool cuda_shared_expert) {
        fastllm::SetCudaSharedExpert(cuda_shared_expert);
    }

    DLL_EXPORT void set_enable_amx(bool enable_amx) {
        fastllm::EnableAMX(enable_amx);
    }

    DLL_EXPORT void set_max_tokens(int max_tokens) {
        fastllm::SetMaxTokens(max_tokens);
    }

    DLL_EXPORT void set_page_size(int page_size) {
        fastllm::SetPageLen(page_size);
    }

    DLL_EXPORT void set_gpu_mem_ratio(float ratio) {
        fastllm::SetGpuMemRatio(ratio);
    }

    DLL_EXPORT bool get_cpu_low_mem(bool low) {
        return fastllm::GetLowMemMode();
    }

    DLL_EXPORT void set_kvcache_in_cpu(bool in) {
        fastllm::SetKVCacheInCPU(in);
    }

    DLL_EXPORT bool get_kvcache_in_cpu() {
        return fastllm::GetKVCacheInCPU();
    }

    DLL_EXPORT void set_historycache_in_cpu(bool in) {
        fastllm::SetHistoryCacheInCPU(in);
    }

    DLL_EXPORT bool get_historycache_in_cpu() {
        return fastllm::GetHistoryCacheInCPU();
    }

    DLL_EXPORT void set_device_map(int device_cnt, int *lens, char *devices, int *values) {
        std::map <std::string, int> deviceMap;
        int cur = 0;
        for (int i = 0; i < device_cnt; i++) {
            std::string key = "";
            for (int j = 0; j < lens[i]; j++) {
                key += devices[cur++];
            }
            deviceMap[key] = values[i];
        }
        fastllm::SetDeviceMap(deviceMap);
    }

    DLL_EXPORT void set_moe_device_map(int device_cnt, int *lens, char *devices, int *values) {
        std::map <std::string, int> deviceMap;
        int cur = 0;
        for (int i = 0; i < device_cnt; i++) {
            std::string key = "";
            for (int j = 0; j < lens[i]; j++) {
                key += devices[cur++];
            }
            deviceMap[key] = values[i];
        }
        fastllm::SetMoeDeviceMap(deviceMap);
    }

    DLL_EXPORT void set_layered_moe_device_map(int device_cnt, int *lens, char *devices, int *values) {
        std::map <std::string, int> deviceMap;
        int cur = 0;
        for (int i = 0; i < device_cnt; i++) {
            std::string key = "";
            for (int j = 0; j < lens[i]; j++) {
                key += devices[cur++];
            }
            deviceMap[key] = values[i];
        }
        fastllm::SetLayeredMoeDeviceMap(deviceMap);
    }

    DLL_EXPORT void set_moe_device_layers(int layers) {
        fastllm::SetMoeDeviceLayers(layers);
    }

    DLL_EXPORT void set_ngram_device(const char *device) {
        fastllm::SetNgramDevice(device == nullptr ? "cpu" : device);
    }

    DLL_EXPORT struct ModelManager {
        std::mutex locker;
        // Caller holds locker through construction and registration.
        int RegisterLocked(std::unique_ptr<fastllm::basellm> model) {
            auto &entries = Entries();
            const int handle = static_cast<int>(entries.size());
            entries.push_back(std::move(model));
            return handle;
        }

        fastllm::basellm *GetModel(int handle) {
            std::lock_guard<std::mutex> guard(locker);
            auto &entries = Entries();
            return handle >= 0 && size_t(handle) < entries.size() ? entries[handle].get() : nullptr;
        }

        std::unique_ptr<fastllm::basellm> TakeModel(int handle) {
            std::lock_guard<std::mutex> guard(locker);
            auto &entries = Entries();
            if (handle < 0 || size_t(handle) >= entries.size()) return nullptr;
            return std::move(entries[handle]);
        }

    private:
        static std::vector<std::unique_ptr<fastllm::basellm>> &Entries() {
            // Destroy models before the backend registries used by their destructors.
            static std::vector<std::unique_ptr<fastllm::basellm>> entries;
            return entries;
        }
    };

    static ModelManager models;

    DLL_EXPORT char *string_to_chars(const std::string &s) {
        char *svalue = new char[s.size() + 1];
        memcpy(svalue, s.data(), s.size());
        svalue[s.size()] = 0;
        return svalue;
    }

    DLL_EXPORT fastllm::GenerationConfig make_config(int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                          float temperature, float repeat_penalty, bool output_logits, bool add_special_tokens) {
        fastllm::GenerationConfig config;
        config.output_token_limit = max_length;
        config.output_token_least = min_length;
        config.do_sample = do_sample;
        config.temperature = temperature;
        config.repeat_penalty = repeat_penalty;
        if (do_sample) {
            config.top_p = top_p;
            config.top_k = top_k;
        }
        config.output_logits = output_logits;
        config.add_special_tokens = add_special_tokens;
        return config;
    }

    static thread_local std::string pendingToolCallConstraintJson;

    static std::vector<std::string> read_string_array(const json11::Json &node) {
        std::vector<std::string> ret;
        if (!node.is_array()) {
            return ret;
        }
        for (const auto &item : node.array_items()) {
            if (item.is_string()) {
                ret.push_back(item.string_value());
            }
        }
        return ret;
    }

    static std::map<std::string, std::vector<std::string> > read_string_array_map(
            const json11::Json &node) {
        std::map<std::string, std::vector<std::string> > ret;
        if (!node.is_object()) {
            return ret;
        }
        for (const auto &item : node.object_items()) {
            auto values = read_string_array(item.second);
            if (!values.empty()) {
                ret[item.first] = std::move(values);
            }
        }
        return ret;
    }

    static bool is_supported_tool_call_constraint_format(
            const std::string &format) {
        return format == "deepseek_v4_dsml" ||
               format == "deepseek_v41_dsml" || format == "dots_xml";
    }

    static std::vector<std::string> default_tool_call_name_prefixes(
            const std::string &format, bool parameter) {
        if (format == "dots_xml") {
            return {parameter ? "<parameter name=\"" : "<invoke name=\""};
        }
        if (format == "deepseek_v41_dsml") {
            // V4.1 renames every DSML tag with a leading space.
            if (parameter) {
                return {
                    "<｜DSML｜ parameter name=\"",
                    "<\\DSML\\ parameter name=\"",
                };
            }
            return {
                "<｜DSML｜ invoke name=\"",
                "<\\DSML\\ invoke name=\"",
            };
        }
        if (parameter) {
            return {
                "<｜DSML｜parameter name=\"",
                "<\\DSML\\parameter name=\"",
            };
        }
        return {
            "<｜DSML｜invoke name=\"",
            "<\\DSML\\invoke name=\"",
        };
    }

    static bool apply_tool_call_constraint_json(
            fastllm::GenerationConfig &config,
            const std::string &payload) {
        if (payload.empty() || payload == "null") {
            return true;
        }
        std::string error;
        auto root = json11::Json::parse(payload, error);
        if (!error.empty() || root.is_null()) {
            return false;
        }
        const auto &structure = root["structural_tag"];
        if (structure["format"].string_value() == "mimo_xml") {
            auto names = read_string_array(structure["allowed_names"]);
            auto parameters = read_string_array_map(structure["parameter_names_by_tool"]);
            std::map<std::string, std::vector<std::string>> tools;
            for (const auto &name : names) tools[name] = parameters[name];
            try {
                config.tool_call_grammar = std::make_shared<fastllm::MimoToolGrammar>(tools,
                    structure["requires_tool_call"].bool_value(), structure["max_tool_calls"].int_value() == 1);
            } catch (const std::exception &) { return false; }
            config.tool_call_grammar_state = 0;
            config.tool_call_token_mask.reset();
            return true;
        }
        json11::Json contentSampling = root["content_sampling"];
        if (contentSampling.is_object() &&
            contentSampling["type"].string_value() == "tool_content_sampling" &&
            contentSampling["format"].string_value() == "kimi_k3_xtml") {
            int topK = contentSampling["top_k"].int_value();
            double topP = contentSampling["top_p"].number_value();
            double temperature = contentSampling["temperature"].number_value();
            if (topK <= 0 || topP <= 0.0 || topP > 1.0 ||
                temperature <= 0.0) {
                return false;
            }
            config.tool_call_content_sampling_enabled = true;
            config.tool_call_content_top_k = topK;
            config.tool_call_content_top_p = (float)topP;
            config.tool_call_content_temperature = (float)temperature;
            config.tool_call_allowed_token_ids.clear();
            return true;
        }
        json11::Json nameConstraint = root["name_constraint"];
        if (!nameConstraint.is_object()) {
            nameConstraint = root;
        }
        std::string constraintFormat =
            nameConstraint["format"].string_value();
        if (!nameConstraint.is_object() ||
            nameConstraint["type"].string_value() != "tool_name_enum" ||
            !is_supported_tool_call_constraint_format(constraintFormat)) {
            return false;
        }

        auto allowedNames = read_string_array(nameConstraint["allowed_names"]);
        if (allowedNames.empty()) {
            return false;
        }
        auto prefixes = read_string_array(nameConstraint["invoke_name_prefixes"]);
        if (prefixes.empty()) {
            prefixes = default_tool_call_name_prefixes(
                constraintFormat, false);
        }
        std::string terminator = nameConstraint["name_terminator"].string_value();
        if (terminator.empty()) {
            terminator = "\"";
        }

        config.tool_call_name_constraint_enabled = true;
        config.tool_call_allowed_names = std::move(allowedNames);
        config.tool_call_invoke_name_prefixes = std::move(prefixes);
        config.tool_call_name_terminator = terminator;
        config.tool_call_parameter_name_constraint_enabled = false;
        config.tool_call_allowed_parameter_names.clear();
        config.tool_call_parameter_name_prefixes.clear();

        json11::Json parameterNameConstraint = root["parameter_name_constraint"];
        if (parameterNameConstraint.is_object() &&
            parameterNameConstraint["type"].string_value() == "tool_parameter_name_enum" &&
            parameterNameConstraint["format"].string_value() == constraintFormat) {
            auto parameterNames = read_string_array_map(
                    parameterNameConstraint["parameter_names_by_tool"]);
            if (!parameterNames.empty()) {
                auto parameterPrefixes = read_string_array(
                        parameterNameConstraint["parameter_name_prefixes"]);
                if (parameterPrefixes.empty()) {
                    parameterPrefixes = default_tool_call_name_prefixes(
                        constraintFormat, true);
                }
                config.tool_call_parameter_name_constraint_enabled = true;
                config.tool_call_allowed_parameter_names = std::move(parameterNames);
                config.tool_call_parameter_name_prefixes = std::move(parameterPrefixes);
            }
        }
        config.tool_call_allowed_token_ids.clear();
        return true;
    }

    static bool apply_pending_tool_call_constraint(fastllm::GenerationConfig &config) {
        if (pendingToolCallConstraintJson.empty()) {
            return true;
        }
        std::string payload = pendingToolCallConstraintJson;
        pendingToolCallConstraintJson.clear();
        return apply_tool_call_constraint_json(config, payload);
    }

    DLL_EXPORT bool set_tool_call_constraint_llm_model(int modelId, char *payload) {
        if (!models.GetModel(modelId)) {
            return false;
        }
        if (payload == nullptr || std::string(payload) == "null") {
            pendingToolCallConstraintJson.clear();
            return true;
        }
        pendingToolCallConstraintJson = payload;
        return true;
    }

    DLL_EXPORT int create_llm_model(char *path) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromFile(path));
    }

    DLL_EXPORT void export_llm_model_fromhf(char *path, int dataType, int groupCnt, char *lora, char *outputPath, 
                                            bool useMoe, int moeDataType, int moeGroupCnt, char *dtypeConfigString) {
        std::lock_guard<std::mutex> guard(models.locker);
        fastllm::ExportLLMModelFromHF(path, (fastllm::DataType)dataType, groupCnt, outputPath, "", lora, 
                        useMoe, (fastllm::DataType)moeDataType, moeGroupCnt, dtypeConfigString);
    }

    DLL_EXPORT int create_llm_model_fromhf(char *path, int dataType, int groupCnt, bool skipTokenizer, char *lora, 
                                        bool useMoe, int moeDataType, int moeGroupCnt, char *dtypeConfigString) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromHF(
            path, (fastllm::DataType)dataType, groupCnt, skipTokenizer, "", lora,
            false, useMoe, (fastllm::DataType)moeDataType, moeGroupCnt, dtypeConfigString));
    }

    DLL_EXPORT int create_llm_model_fromhf_with_config(char *path, int dataType, int groupCnt, bool skipTokenizer, char *config) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromHF(
            path, (fastllm::DataType)dataType, groupCnt, skipTokenizer, (std::string)config));
    }

    DLL_EXPORT const char *get_llm_context_result() {
        return fastllmPytoolsContextResult.c_str();
    }

    DLL_EXPORT const char *get_llm_context_config(int modelId) {
        auto model = models.GetModel(modelId);
        fastllmPytoolsContextResult = model->contextPlan.ToJson();
        return fastllmPytoolsContextResult.c_str();
    }

    static int CreateHFModelWithContext(char *path, int dataType, int groupCnt,
            bool skipTokenizer, char *lora, bool useMoe, int moeDataType, int moeGroupCnt,
            char *dtypeConfigString, int maxLength, char *ropeScaling, bool pdPrefill,
            fastllm::DataType projectionType = fastllm::DATA_AUTO_NONE) {
        fastllmPytoolsContextResult.clear();
        try {
            std::lock_guard<std::mutex> guard(models.locker);
            auto model = fastllm::CreateLLMModelFromHF(path, (fastllm::DataType)dataType,
                groupCnt, skipTokenizer, "", lora, false, useMoe, (fastllm::DataType)moeDataType,
                moeGroupCnt, dtypeConfigString, {maxLength, ropeScaling == nullptr ? "" : ropeScaling}, pdPrefill, projectionType);
            return models.RegisterLocked(std::move(model));
        } catch (const std::exception &error) {
            fastllmPytoolsContextResult = error.what();
        } catch (const char *error) {
            fastllmPytoolsContextResult = error == nullptr ? "unknown model initialization error" : error;
        } catch (...) {
            fastllmPytoolsContextResult = "unknown model initialization error";
        }
        return -1;
    }

    DLL_EXPORT int create_llm_model_fromhf_with_context(char *path, int dataType, int groupCnt,
            bool skipTokenizer, char *lora, bool useMoe, int moeDataType, int moeGroupCnt,
            char *dtypeConfigString, int maxLength, char *ropeScaling) {
        return CreateHFModelWithContext(path, dataType, groupCnt, skipTokenizer, lora, useMoe,
                moeDataType, moeGroupCnt, dtypeConfigString, maxLength, ropeScaling, false);
    }

    DLL_EXPORT int create_pd_prefill_model_fromhf_with_context(char *path, int dataType, int groupCnt,
            bool skipTokenizer, char *lora, bool useMoe, int moeDataType, int moeGroupCnt,
            char *dtypeConfigString, int maxLength, char *ropeScaling) {
        return CreateHFModelWithContext(path, dataType, groupCnt, skipTokenizer, lora, useMoe,
                moeDataType, moeGroupCnt, dtypeConfigString, maxLength, ropeScaling, true);
    }

    DLL_EXPORT int create_llm_model_fromhf_with_projection(char *path, int dataType, int groupCnt,
            bool skipTokenizer, char *lora, bool useMoe, int moeDataType, int moeGroupCnt,
            char *dtypeConfigString, int maxLength, char *ropeScaling, bool pdPrefill, int projectionBits) {
        if (projectionBits != 4 && projectionBits != 8) {
            fastllmPytoolsContextResult = "Projection precision must be 4 or 8 bits.";
            return -1;
        }
        return CreateHFModelWithContext(path, dataType, groupCnt, skipTokenizer, lora, useMoe,
                moeDataType, moeGroupCnt, dtypeConfigString, maxLength, ropeScaling, pdPrefill,
                projectionBits == 4 ? fastllm::NVFP4_BLOCK_16 : fastllm::FP8_E4M3);
    }

    DLL_EXPORT int create_llm_model_from_gguf_with_context(
            char *path, char *oriPath, char *mtpPath, char *mmprojPath,
            int maxLength, char *ropeScaling) {
        fastllmPytoolsContextResult.clear();
        try {
            std::lock_guard<std::mutex> guard(models.locker);
            auto model = fastllm::CreateLLMModelFromGGUFFile(
                path, oriPath, mtpPath == nullptr ? "" : mtpPath,
                mmprojPath == nullptr ? "" : mmprojPath,
                {maxLength, ropeScaling == nullptr ? "" : ropeScaling});
            return models.RegisterLocked(std::move(model));
        } catch (const std::exception &error) {
            fastllmPytoolsContextResult = error.what();
        } catch (const char *error) {
            fastllmPytoolsContextResult = error == nullptr ? "unknown model initialization error" : error;
        } catch (...) {
            fastllmPytoolsContextResult = "unknown model initialization error";
        }
        return -1;
    }

    DLL_EXPORT int create_llm_model_from_gguf(char *path, char *oriPath) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromGGUFFile(path, oriPath));
    }

    DLL_EXPORT int create_llm_model_from_gguf_with_mtp(
            char *path, char *oriPath, char *mtpPath) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromGGUFFile(
            path, oriPath, mtpPath));
    }

    DLL_EXPORT int create_llm_model_from_gguf_with_mmproj(
            char *path, char *oriPath, char *mmprojPath) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMModelFromGGUFFile(
            path, oriPath, "", mmprojPath));
    }

    DLL_EXPORT int create_llm_tokenizer_fromhf(char *path) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateLLMTokenizerFromHF(path));
    }

    DLL_EXPORT int create_empty_llm_model(char *type) {
        std::lock_guard<std::mutex> guard(models.locker);
        return models.RegisterLocked(fastllm::CreateEmptyLLMModel(type));
    }

    DLL_EXPORT int get_tokenizer_vocab_size(int modelId) {
        auto model = models.GetModel(modelId);
        int ret = model->weight.tokenizer.tokenToStringDict.size();
        return ret;
    }

    DLL_EXPORT void add_tokenizer_word_llm_model(int modelId, char *key, int tokenId, float score) {
        auto model = models.GetModel(modelId);
        model->weight.AddTokenizerWord(key, tokenId, score);
        return;
    }

    DLL_EXPORT void set_special_tokens_llm_model(int modelId, int token_cnt, int *lens, char *tokens, int *ids) {
        std::map <std::string, int> tokenMap;
        int cur = 0;
        for (int i = 0; i < token_cnt; i++) {
            std::string key = "";
            for (int j = 0; j < lens[i]; j++) {
                key += tokens[cur++];
            }
            tokenMap[key] = ids[i];
        }
        auto model = models.GetModel(modelId);
        model->weight.tokenizer.SetSpecialTokens(tokenMap);
        return;
    }

    DLL_EXPORT int token_decode(int modelId, int tokenId, int output_buffer_len, char *output_buffer) {
        // 正常时候返回0，输出buffer长度不足时返回输出的bytes数量，包含末尾的\0
        if(tokenId == -1) {
            output_buffer[0] = '\0';
            return 0;
        }
        auto model = models.GetModel(modelId);
        std::string s = model->weight.tokenizer.DecodeTokens(std::vector <int> {tokenId});
        if(s.length() + 1 > output_buffer_len) {
            return (int)s.length() + 1;
        }
        memcpy(output_buffer, s.c_str(), s.length() + 1);
        return 0;
    }

    DLL_EXPORT int token_encode_string(int modelId, char *content, int output_buffer_len, int *output_buffer) {
        // 返回写入到output_buffer中的数量。当output不足时候，只输出对应的部分
        auto model = models.GetModel(modelId);
        auto v = model->weight.tokenizer.Encode(content);
        for (int i = 0; i < v.Count(0); i++) {
            if(i >= output_buffer_len) {
                break;
            }
            output_buffer[i] = (int)((float*)v.cpuData)[i];
        }
        return (int)v.Count(0);
    }

    DLL_EXPORT void add_dict_llm_model(int modelId, char *key, char *value) {
        auto model = models.GetModel(modelId);
        model->weight.AddDict(key, value);
        return;
    }

    DLL_EXPORT void add_adapter_dict_llm_model(int modelId, char *adapterName, char *key, char *value) {
        auto model = models.GetModel(modelId);
        model->weight.AddAdapterDict(adapterName, key, value);
        return;
    }

    DLL_EXPORT void set_adapter(int modelId, char *name) {
        auto model = models.GetModel(modelId);
        model->SetAdapter(name);
        return;
    }

    DLL_EXPORT void disable_adapter(int modelId, char *name) {
        auto model = models.GetModel(modelId);
        model->DisableAdapter();
        return;
    }

    DLL_EXPORT void release_memory(int modelId) {
        // release_memory is terminal.  Destroy the model while the CUDA runtime
        // and process-wide caches are still alive instead of deferring it to
        // ModelManager's static destruction during interpreter shutdown.
        auto model = models.TakeModel(modelId);
        model.reset();
#ifdef USE_NUMAS
        fastllm::ClearNumasMoeRuntimeCache();
#endif
        return;
    }

    DLL_EXPORT bool configure_host_prefix_cache_budgets(int modelId, uint64_t bytes, int64_t kvBytes, int64_t swaBytes) {
        auto *model = dynamic_cast<fastllm::NaiveN05FlashModel *>(models.GetModel(modelId));
        if (!model) return false;
        try { model->ConfigureHostPrefixCache(bytes, kvBytes, swaBytes); return true; }
        catch (const std::exception &e) { fprintf(stderr, "FastKV L2: %s\n", e.what()); return false; }
    }

    DLL_EXPORT bool configure_host_prefix_cache(int modelId, uint64_t bytes) {
        return configure_host_prefix_cache_budgets(modelId, bytes, -1, -1);
    }

    DLL_EXPORT bool try_set_save_history(int modelId, bool save) {
        return models.GetModel(modelId)->SetSaveHistoryChat(save);
    }

    DLL_EXPORT void set_save_history(int modelId, bool save) {
        try_set_save_history(modelId, save);
    }

    DLL_EXPORT void set_moe_experts(int modelId, int moe_experts) {
        auto model = models.GetModel(modelId);
        model->SetMoeExperts(moe_experts);
        return;
    }

    DLL_EXPORT void set_model_moe_atype(int modelId, char *moe_atype) {
        auto model = models.GetModel(modelId);
        std::string atypeStr = moe_atype;
        if (atypeStr == "" || atypeStr == "auto") {
            model->SetMoeAtype(fastllm::DataType::DATA_AUTO_NONE);
        } else if (atypeStr == "float16" || atypeStr == "half") {
            model->SetMoeAtype(fastllm::DataType::FLOAT16);
        } else if (atypeStr == "bfloat16" || atypeStr == "bf16") {
            model->SetMoeAtype(fastllm::DataType::BFLOAT16);
        } else if (atypeStr == "float" || atypeStr == "float32") {
            model->SetMoeAtype(fastllm::DataType::FLOAT32);
        } else if (atypeStr == "mxfp8") {
            model->SetMoeAtype(fastllm::DataType::FP8_E4M3);
        } else if (atypeStr == "nvfp4-fast") {
            auto *qwen = dynamic_cast<fastllm::Qwen4ExpModel *>(model);
            if (!qwen) {
                fastllm::ErrorInFastLLM("nvfp4-fast MoE activation requires a Qwen4 model.");
                return;
            }
            qwen->SetNvfp4PrefillMode(fastllm::Nvfp4PrefillMode::Fast);
        } else if (atypeStr == "nvfp4" || atypeStr == "fp4") {
            model->SetMoeAtype(fastllm::DataType::FP4_E2M1);
        } else {
            fastllm::ErrorInFastLLM("set_model_moe_atype error: moe_atype should be auto, float32, float16, bfloat16, mxfp8 (ERNIE SM120 TP4), or nvfp4/nvfp4-fast (Qwen4 SM120 opt-in W4A4).");
        }
        return;
    }

    DLL_EXPORT void set_model_atype(int modelId, char *atype) {
        auto model = models.GetModel(modelId);
        std::string atypeStr = atype;
        if (atypeStr == "auto") {
#ifdef USE_ROCM
            model->SetDataType(fastllm::DataType::FLOAT32);
#else
            if (model->model_type == "inkling2_loop" ||
                model->model_type == "laguna" ||
                model->model_type == "kimi_k3" ||
                model->model_type == "dots3_note" ||
                model->model_type == "naive_n05_flash") {
                // Laguna's late-layer activations exceed the finite FP16
                // range, while Kimi-K3's dedicated CUDA kernels and the
                // Dots3-Note reference path consume BF16. Preserve BF16 in
                // auto mode; this also keeps Kimi-K3's KV accounting
                // consistent with its attention cache tensors.
                model->SetDataType(fastllm::DataType::BFLOAT16);
            } else if (model->model_type == "glm_moe_dsa") {
                model->SetDataType(fastllm::DataType::FLOAT32);
            } else if (model->use_new_engine
                || model->model_struct == "chatglm" 
                || model->model_struct == "llama"
                || model->model_struct == "qwen3_moe"
                || model->model_type == "qwen4_exp"
                || model->model_struct == "minimax_m2"
                // || this->model_struct == "graph" ||
                // || this->model_struct == "cogvlm" ||
                 || model->model_struct == "deepseek_v2"
                 || model->model_struct == "deepseek_v4"
                 || model->model_struct == "hunyuan"
                 || model->model_struct == "ernie4_5"
                 || model->model_struct == "pangu_moe"
                 || model->model_struct == "glm4_moe"
                ) {
                model->SetDataType(fastllm::DataType::FLOAT16);
            } else {
                model->SetDataType(fastllm::DataType::FLOAT32);
            }
#endif
        } else if (atypeStr == "float16" || atypeStr == "half") {
            model->SetDataType(fastllm::DataType::FLOAT16);
        } else if (atypeStr == "bfloat16" || atypeStr == "bf16") {
            model->SetDataType(fastllm::DataType::BFLOAT16);
        } else if (atypeStr == "float" || atypeStr == "float32") {
            model->SetDataType(fastllm::DataType::FLOAT32);
        } else {
            fastllm::ErrorInFastLLM("set_model_atype error: atype should be float32, float16 or bfloat16.");
        }
        return;
    }

    DLL_EXPORT const char *configure_attention_parallel_llm_model(int modelId, int size) {
        fastllmPytoolsContextResult.clear();
        try {
            auto *adapter = dynamic_cast<fastllm::parallel::AttentionParallelModel*>(models.GetModel(modelId));
            if (size < 1 || (!adapter && size != 1))
                throw std::invalid_argument("model does not support the requested attention DP layout");
            if (adapter) adapter->ConfigureAttentionParallel(size);
        } catch (const std::exception &error) { fastllmPytoolsContextResult = error.what(); }
        return fastllmPytoolsContextResult.c_str();
    }

    DLL_EXPORT const char *configure_dspark_parallel_llm_model(int modelId, int ranks, bool replicas) {
        fastllmPytoolsContextResult.clear();
        try {
            auto *model = dynamic_cast<fastllm::NaiveN05FlashModel *>(models.GetModel(modelId));
            if (!model) throw std::invalid_argument("draft parallel placement requires a Naive DSA model");
            model->ConfigureDraftParallel(ranks, replicas);
        } catch (const std::exception &error) { fastllmPytoolsContextResult = error.what(); }
        return fastllmPytoolsContextResult.c_str();
    }

    DLL_EXPORT const char *set_model_indexer_compute_dtype(int modelId, const char *dtype) {
        fastllmPytoolsContextResult.clear();
        try {
            const std::string value = dtype ? dtype : "";
            using fastllm::NaiveIndexerCompute;
            NaiveIndexerCompute mode = NaiveIndexerCompute::Auto;
            if (value == "fp8") mode = NaiveIndexerCompute::FP8;
            else if (value == "fp8_direct") mode = NaiveIndexerCompute::FP8Direct;
            else if (value != "auto")
                throw std::invalid_argument("indexer_compute_dtype must be auto, fp8 or fp8_direct");
            auto *model = dynamic_cast<fastllm::NaiveN05FlashModel *>(models.GetModel(modelId));
            if (!model && value != "auto")
                throw std::invalid_argument("FP8 Indexer compute requires a Naive DSA model");
            if (model) model->SetIndexerCompute(mode);
        } catch (const std::exception &error) { fastllmPytoolsContextResult = error.what(); }
        return fastllmPytoolsContextResult.c_str();
    }

    DLL_EXPORT void set_model_indexer_dtype(int modelId, const char *dtype) {
        std::string value = dtype;
        fastllm::AssertInFastLLM(value == "auto" || value == "fp8" || value == "fp8_e4m3",
                                "indexer_dtype should be auto, fp8 or fp8_e4m3.");
        models.GetModel(modelId)->SetIndexerDataType(value == "auto"
            ? fastllm::DATA_AUTO_NONE : fastllm::FP8_E4M3);
    }

    DLL_EXPORT void set_model_indexer_tp_storage(int modelId, const char *storage) {
        const std::string value = storage;
        fastllm::AssertInFastLLM(value == "replicated" || value == "layer_shard" || value == "context_shard",
                                "indexer_tp_storage should be replicated, layer_shard or context_shard.");
        auto *model = dynamic_cast<fastllm::NaiveN05FlashModel *>(models.GetModel(modelId));
        fastllm::AssertInFastLLM(model || value == "replicated",
                                "Sharded Indexer storage currently supports Naive DSA models only.");
        if (model) model->SetIndexerTPStorage(value == "layer_shard", value == "context_shard");
    }

    DLL_EXPORT void set_model_kv_cache_dtype(int modelId, char *kv_cache_dtype) {
        auto model = models.GetModel(modelId);
        std::string dtypeStr = kv_cache_dtype;
        if (dtypeStr == "" || dtypeStr == "auto") {
            model->kvCacheDataType = model->dataType;
            model->useCustomKVCacheDataType = false;
        } else if (dtypeStr == "float16" || dtypeStr == "half") {
            model->SetKVCacheDataType(fastllm::DataType::FLOAT16);
        } else if (dtypeStr == "bfloat16" || dtypeStr == "bf16") {
            model->SetKVCacheDataType(fastllm::DataType::BFLOAT16);
        } else if (dtypeStr == "float" || dtypeStr == "float32") {
            model->SetKVCacheDataType(fastllm::DataType::FLOAT32);
        } else if (dtypeStr == "fp8" || dtypeStr == "float8" || dtypeStr == "fp8_e4m3") {
            model->SetKVCacheDataType(fastllm::DataType::FP8_E4M3);
        } else if (dtypeStr == "fp4" || dtypeStr == "nvfp4" || dtypeStr == "fp4_e2m1") {
            model->SetKVCacheDataType(fastllm::DataType::FP4_E2M1);
        } else {
            fastllm::ErrorInFastLLM("set_model_kv_cache_dtype error: kv_cache_dtype should be auto, float32, float16, bfloat16, fp8_e4m3 or fp4_e2m1.");
        }
        return;
    }

    DLL_EXPORT void init_params_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        model->InitParams();
        return;
    }

    static const char *WarmupModel(int modelId, bool pdPrefillOnly) {
        fastllmPytoolsWarmupError.clear();
        try {
            auto model = models.GetModel(modelId);
            if (pdPrefillOnly) model->pdPrefillOnly = true;
            model->AutoWarmup();
            return nullptr;
        } catch (const std::exception &error) {
            fastllmPytoolsWarmupError = error.what();
        } catch (const char *error) {
            fastllmPytoolsWarmupError = error == nullptr ?
                "unknown FastLLM warmup error" : error;
        } catch (...) {
            fastllmPytoolsWarmupError = "unknown FastLLM warmup error";
        }
        fprintf(stderr, "[Fastllm] Model warmup failed: %s\n",
                fastllmPytoolsWarmupError.c_str());
        fflush(stderr);
        return fastllmPytoolsWarmupError.c_str();
    }

    DLL_EXPORT const char *warmup_llm_model(int modelId) {
        return WarmupModel(modelId, false);
    }

    DLL_EXPORT const char *warmup_pd_prefill_llm_model(int modelId) {
        return WarmupModel(modelId, true);
    }

    DLL_EXPORT void save_llm_model(int modelId, char *path) {
        auto model = models.GetModel(modelId);
        model->SaveModel(path);
        return;
    }

    DLL_EXPORT void add_weight_llm_model(int modelId, char *key, int dimsLen, void *dimsData,
                              int dataType, int weightType, int oriDataType, void *oriData, int groupCnt) {
        auto model = models.GetModel(modelId);
        std::vector <int> dims = std::vector <int> (dimsLen);
        for (int i = 0; i < dims.size(); i++) {
            dims[i] = ((int*)dimsData)[i];
        }
        model->weight.AddWeight(key, dims,
                                (fastllm::DataType)dataType,
                                (fastllm::WeightType)weightType,
                                (fastllm::DataType)oriDataType,
                                (uint8_t*)oriData, groupCnt);
        return;
    }

    DLL_EXPORT void add_qlinear_weight_llm_model(int modelId, char *key, int dimsLen, void *dimsData,
                                                 int bit, void *scales, void *oriData) {
        auto model = models.GetModel(modelId);
        std::vector <int> dims = std::vector <int> (dimsLen);
        for (int i = 0; i < dims.size(); i++) {
            dims[i] = ((int*)dimsData)[i];
        }
        model->weight.AddQLinearWeight(key, dims, bit, (float*)scales, (uint8_t*)oriData);
        return;
    }

    DLL_EXPORT char *make_input_llm_model(int modelId, char *history, int round, char *input) {
        auto model = models.GetModel(modelId);
        char *ret = string_to_chars(model->MakeInput(history, round, input));
        return ret;
    }

    DLL_EXPORT char *make_history_llm_model(int modelId, char *history, int round, char *input, char *output) {
        auto model = models.GetModel(modelId);
        return string_to_chars(model->MakeHistory(history, round, input, output));
    }

    DLL_EXPORT char *apply_chat_template(int modelId, char *str, int cnt, int *pos, int *len) {
        auto model = models.GetModel(modelId);
        fastllm::ChatMessages messages;
        for (int i = 0; i < cnt / 2; i++) {
            std::string role, content;
            for (int j = 0; j < len[i * 2]; j++) {
                role += str[pos[i * 2] + j];
            }
            for (int j = 0; j < len[i * 2 + 1]; j++) {
                content += str[pos[i * 2 + 1] + j];
            }
            messages.push_back(std::make_pair(role, content));
        }
        return string_to_chars(model->ApplyChatTemplate(messages));
    }

    DLL_EXPORT void add_eos_token(int modelId, char *str, int len) {
        std::string eos_token = "";
        for (int i = 0; i < len; i++) {
            eos_token += str[i];
        }
        auto model = models.GetModel(modelId);
        model->eos_token_id = model->weight.tokenizer.GetTokenId(eos_token);
        model->eos_token_ids.insert(model->weight.tokenizer.GetTokenId(eos_token));
    }

    DLL_EXPORT char *response_str_llm_model(int modelId, char *content,
                                 int max_length, bool do_sample, float top_p, int top_k,
                                 float temperature, float repeat_penalty, bool output_logits) {
        auto model = models.GetModel(modelId);
        auto config = make_config(max_length, 0, do_sample, top_p, top_k, temperature, repeat_penalty, output_logits, true);
        apply_pending_tool_call_constraint(config);
        std::string s = model->Response(content, nullptr, config);
        return string_to_chars(s);
    }

    DLL_EXPORT int launch_response_str_llm_model_with_session(int modelId, char *content,
                                      int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                      float temperature, float repeat_penalty, bool output_logits,
                                      int stop_token_len, int * stop_token_ids, const char *session_key) {
        auto model = models.GetModel(modelId);
        std::vector <int> tokens;
        auto v = model->weight.tokenizer.Encode(content);
        for (int i = 0; i < v.Count(0); i++) {
            tokens.push_back((int)((float*)v.cpuData)[i]);
        }
        auto config = make_config(max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty, output_logits, true);
        apply_pending_tool_call_constraint(config);
        config.input_token_length = tokens.size();
        for(int i = 0; i < stop_token_len; i++ )
        {
            config.stop_token_ids.insert(stop_token_ids[i]);
        }
        return model->LaunchResponseTokens(tokens, config, {}, {session_key ? session_key : ""});
    }

    DLL_EXPORT int launch_response_str_llm_model(int modelId, char *content,
                                      int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                      float temperature, float repeat_penalty, bool output_logits,
                                      int stop_token_len, int * stop_token_ids) {
        return launch_response_str_llm_model_with_session(modelId, content, max_length, min_length, do_sample, top_p, top_k,
            temperature, repeat_penalty, output_logits, stop_token_len, stop_token_ids, nullptr);
    }

    // 尝试fetch，如果能fetch成功则返回true（后续需要fetch一下)，用于异步操作
    DLL_EXPORT bool can_fetch_response_llm_model(int modelId, int handleId) {
        auto model = models.GetModel(modelId);
        return model->CanFetchResponse(handleId);
    }

    DLL_EXPORT bool get_response_statistics_llm_model(int modelId, int handleId,
                                                       int *cachedInputTokens,
                                                       int *missedInputTokens,
                                                       int *outputTokens) {
        auto model = models.GetModel(modelId);
        int cached = 0, missed = 0, output = 0;
        bool ret = model->GetResponseStatistics(handleId, cached, missed, output);
        if (cachedInputTokens != nullptr) {
            *cachedInputTokens = cached;
        }
        if (missedInputTokens != nullptr) {
            *missedInputTokens = missed;
        }
        if (outputTokens != nullptr) {
            *outputTokens = output;
        }
        return ret;
    }

    DLL_EXPORT bool get_response_observation_llm_model(
            int modelId, int handleId, int *cachedInputTokens,
            int *missedInputTokens, int *outputTokens,
            unsigned long long *nativeHandle, char *segments,
            int segmentsCapacity) {
        auto model = models.GetModel(modelId);
        fastllm::ResponseObservation observation;
        const bool ret = model->GetResponseObservation(handleId, observation);
        if (!ret) return false;
        if (cachedInputTokens != nullptr) *cachedInputTokens = observation.cachedInputTokens;
        if (missedInputTokens != nullptr) *missedInputTokens = observation.missedInputTokens;
        if (outputTokens != nullptr) *outputTokens = observation.outputTokens;
        if (nativeHandle != nullptr) *nativeHandle = observation.nativeHandle;
        if (segments != nullptr && segmentsCapacity > 0) {
            int used = 0;
            segments[0] = '\0';
            for (const auto &segment : observation.cacheSegments) {
                if (used >= segmentsCapacity - 1) break;
                const int written = std::snprintf(
                    segments + used, size_t(segmentsCapacity - used),
                    "%ssource_tier=%s,promoted_to=%s,source_tokens=%d,effective_reused_tokens=%d"
                    ",lookup_ms=%.3f,restore_ms=%.3f,read_mib_s=%.3f,restore_tokens_s=%.3f",
                    used == 0 ? "" : ";", segment.sourceTier.c_str(),
                    segment.promotedTo.c_str(), segment.sourceTokens,
                    segment.effectiveReusedTokens, segment.lookupMs,
                    segment.restoreMs, segment.readMiBS, segment.restoreTokensS);
                if (written <= 0 || written >= segmentsCapacity - used) break;
                used += written;
            }
        }
        return true;
    }

    DLL_EXPORT void register_request_observation_llm_model(
            int, int handleId, const char *publicRequestId) {
        fastllm::RegisterFastllmPublicRequestId(
            static_cast<uint64_t>(static_cast<int64_t>(handleId)), publicRequestId);
    }

    DLL_EXPORT void unregister_request_observation_llm_model(int, int handleId) {
        fastllm::UnregisterFastllmPublicRequestId(
            static_cast<uint64_t>(static_cast<int64_t>(handleId)));
    }

    DLL_EXPORT void unregister_request_observation_checked_llm_model(
            int, int handleId, const char *publicId) {
        if (publicId) fastllm::UnregisterFastllmPublicRequestId(
            static_cast<uint64_t>(handleId), publicId);
    }

    // Independent diagnostic evidence: no model lookup, status lock, cache
    // sampling or GPU call is allowed in this ABI, even if those are blocked.
    DLL_EXPORT bool get_request_diagnostics_llm_model(
            int modelId, int handleId, const char *publicId, char *buffer, int capacity) {
        (void)modelId;
        if (publicId == nullptr || buffer == nullptr || capacity <= 0) return false;
        buffer[0] = '\0';
        try {
            fastllm::RequestDiagnosticFields fields;
            if (!fastllm::ReadRequestDiagnostics(uint64_t(handleId), publicId, fields)) return false;
            std::string result;
            for (const auto &field : fields) result += field.first + "=" + field.second + "\n";
            if (result.size() >= static_cast<size_t>(capacity)) return false;
            std::memcpy(buffer, result.c_str(), result.size() + 1);
            return true;
        } catch (...) { buffer[0] = '\0'; return false; }
    }

    DLL_EXPORT bool get_request_status_llm_model(
            int modelId, int handleId, const char *publicId, char *buffer, int capacity) {
        if (!publicId || !buffer || capacity <= 0) return false;
        try {
            const auto begin = fastllm::RequestStatusNowNs();
            fastllm::RequestStatusFields before, fields;
            if (!fastllm::ReadRequestStatus(static_cast<uint64_t>(handleId), publicId, before))
                return false;
            auto model = models.GetModel(modelId);
            auto cache = model->GetCacheCapacityObservation();
            if (!fastllm::ReadRequestStatus(static_cast<uint64_t>(handleId), publicId, fields) ||
                fields["native_generation"] != before["native_generation"]) return false;
            fields.insert(cache.begin(), cache.end());
            fields["snapshot_begin_ns"] = std::to_string(begin);
            fields["snapshot_end_ns"] = std::to_string(fastllm::RequestStatusNowNs());
            fields["snapshot_timestamp_utc"] = fastllm::RequestStatusWallTimestamp(fastllm::RequestStatusWallNs());
            fields["snapshot_phase_consistency"] =
                fields["phase_revision"] == before["phase_revision"] ? "stable" : "changed_during_capacity_sample";
            fields["phase_before_capacity"] = before["phase"];
            fields["native_model_id"] = std::to_string(modelId);
            std::string encoded;
            for (const auto &field : fields) {
                if (!encoded.empty()) encoded += " ";
                encoded += field.first + "=" + field.second;
            }
            if (encoded.size() >= static_cast<size_t>(capacity)) return false;
            std::memcpy(buffer, encoded.c_str(), encoded.size() + 1);
            return true;
        } catch (const std::exception &) { return false; }
    }

    DLL_EXPORT unsigned long long next_fastllm_observation_seq() {
        return static_cast<unsigned long long>(fastllm::FastllmNextObservationSequence());
    }

    // 终止handleId的请求
    DLL_EXPORT void abort_response_llm_model(int modelId, int handleId) {
        auto model = models.GetModel(modelId);
        model->AbortResponse(handleId);
    }

    DLL_EXPORT int set_persistent_prefix_manifest(const char *manifest) {
#if defined(FASTLLM_DISK_PREFIX_CACHE)
        try {
            if (manifest == nullptr) {
                fastllm::DiskPrefixCache::SetStartupManifest("");
                return 1;
            }
            const size_t bytes = strnlen(manifest, fastllm::DiskPrefixCache::MaxMetadataBytes + 1);
            if (bytes > fastllm::DiskPrefixCache::MaxMetadataBytes) return 0;
            std::string error, value(manifest, bytes);
            auto parsed = json11::Json::parse(value, error);
            if (!error.empty() || !parsed.is_object()) return 0;
            fastllm::DiskPrefixCache::SetStartupManifest(value);
            return 1;
        } catch (...) { return 0; }
#else
        return manifest == nullptr ? 1 : 0;
#endif
    }

    DLL_EXPORT int get_persistent_prefix_cache_version() {
#if defined(FASTLLM_DISK_PREFIX_CACHE) && defined(USE_CUDA)
        return 4;
#else
        return 0;
#endif
    }

    // SSD_CACHE_REWRITE_PLAN.md §13.1 版本协商合同。
    // Retained symbol for ABI compatibility; this v4-only build reports 4.
    static thread_local std::string persistentPrefixStorageConfigError;

    DLL_EXPORT uint32_t get_persistent_prefix_cache_storage_capabilities() {
#if defined(FASTLLM_DISK_PREFIX_CACHE)
        return fastllm::PersistentPrefixStorageCapabilities();
#else
        return 0;
#endif
    }

    // 返回 1 表示配置已被接受；返回 0 时用下面的 error getter 取原因。
    // 所有校验都在 native 创建任何 writer/打开任何目录之前完成。
    DLL_EXPORT int set_persistent_prefix_cache_storage_config(const char *json) {
#if defined(FASTLLM_DISK_PREFIX_CACHE)
        persistentPrefixStorageConfigError.clear();
        try {
            if (json == nullptr) {
                persistentPrefixStorageConfigError = "storage_config_null";
                return 0;
            }
            const size_t bytes = strnlen(json, (1u << 20));
            if (bytes >= (1u << 20)) {
                persistentPrefixStorageConfigError = "storage_config_too_large";
                return 0;
            }
            std::string error, text(json, bytes);
            fastllm::PersistentPrefixStorageConfig config;
            if (!fastllm::ParsePersistentPrefixStorageConfig(text, config, error)) {
                persistentPrefixStorageConfigError = error;
                return 0;
            }
            if (!fastllm::SetPersistentPrefixStorageConfig(config, error)) {
                persistentPrefixStorageConfigError = error;
                return 0;
            }
            return 1;
        } catch (...) {
            persistentPrefixStorageConfigError = "storage_config_exception";
            return 0;
        }
#else
        return json == nullptr ? 1 : 0;
#endif
    }

    // 诊断扩展（非协商合同必需）：最近一次 storage-config 失败的原因。
    DLL_EXPORT const char *get_persistent_prefix_cache_storage_config_error() {
        return persistentPrefixStorageConfigError.c_str();
    }

    // §13 第 2 条：关闭新准入（排空之前调用），不改动在途作业。
    DLL_EXPORT void close_persistent_prefix_admission(int modelId) {
        models.GetModel(modelId)->ClosePersistentPrefixAdmission();
    }

    DLL_EXPORT bool wait_persistent_prefix_cache(int modelId, int timeoutMs) {
        return models.GetModel(modelId)->WaitPersistentPrefixCache(timeoutMs);
    }

    DLL_EXPORT const char *get_persistent_prefix_cache_statistics(int modelId) {
        static thread_local std::string result;
        result = models.GetModel(modelId)->PersistentPrefixCacheStatistics();
        return result.c_str();
    }

    DLL_EXPORT char *fetch_response_str_llm_model(int modelId, int handleId) {
        auto model = models.GetModel(modelId);
        int ret = model->FetchResponseTokens(handleId);
        std::string s = (ret == -1 ? "<flmeos>" : model->weight.tokenizer.DecodeTokens(std::vector <int> {ret}));
        return string_to_chars(s);
    }

    DLL_EXPORT const char *get_clover_error() {
        return fastllmPytoolsCloverError.c_str();
    }

    static thread_local std::string fastkvPDError;
    DLL_EXPORT const char *get_pd_error() { return fastkvPDError.c_str(); }
    DLL_EXPORT bool plan_pd_prefill_llm_model(int modelId, const char *options) {
        try {
            std::string error;
            auto config = json11::Json::parse(options ? options : "", error);
            if (!error.empty()) throw std::invalid_argument(error);
            auto *model = models.GetModel(modelId);
            model->PlanPDPrefillMemory(model->GetPDPrefillLimits(config));
            return true;
        } catch (const std::exception &e) { fastkvPDError = e.what(); return false; }
    }
    DLL_EXPORT bool configure_pd_llm_model(int modelId, const char *options) {
        try {
            if (!options) throw std::invalid_argument("PD options required");
            std::string error;
            auto config = json11::Json::parse(options, error);
            if (!error.empty()) throw std::invalid_argument(error);
            models.GetModel(modelId)->ConfigurePD(config);
            fastkvPDError.clear();
            return true;
        } catch (const std::exception &e) { fastkvPDError = e.what(); return false; }
    }

    DLL_EXPORT bool enable_dfly2_llm_model(int modelId, int width) {
        auto *model = dynamic_cast<fastllm::Hy4FlashModel *>(models.GetModel(modelId));
        return model && model->EnableDFly2(width);
    }

    DLL_EXPORT bool configure_clover_llm_model(int modelId, const char *options) {
        try {
            auto *model = dynamic_cast<fastllm::CloverModel *>(models.GetModel(modelId));
            if (!model || !options) throw std::invalid_argument("Clover model/options required");
            std::string error;
            auto config = json11::Json::parse(options, error);
            if (!error.empty()) throw std::invalid_argument(error);
            model->ConfigureClover(config);
            fastllmPytoolsCloverError.clear();
            return true;
        } catch (const std::exception &e) { fastllmPytoolsCloverError = e.what(); return false; }
    }

    DLL_EXPORT int launch_response_clover_llm_model(int modelId, int len, const int *values, const char *options) {
        try {
            auto *model = dynamic_cast<fastllm::CloverModel *>(models.GetModel(modelId));
            if (!model || !options || !values || len <= 0)
                throw std::invalid_argument("Clover model, nonempty prompt and options required");
            std::string error;
            auto config = json11::Json::parse(options, error);
            if (!error.empty()) throw std::invalid_argument(error);
            int handle = model->LaunchClover(std::vector<int>(values, values + len), config);
            fastllmPytoolsCloverError.clear();
            return handle;
        } catch (const std::exception &e) { fastllmPytoolsCloverError = e.what(); return -1; }
    }

    DLL_EXPORT int launch_response_llm_model_with_session(int modelId, int len, int *values,
                                  int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                  float temperature, float repeat_penalty, bool output_logits,
                                  int stop_token_len, int * stop_token_ids, const char *session_key) {
        std::vector <int> input;
        for (int i = 0; i < len; i++) {
            input.push_back(values[i]);
        }
        auto config = make_config(max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty, output_logits, false);
        apply_pending_tool_call_constraint(config);
        for(int i = 0; i < stop_token_len; i++ )
        {
            config.stop_token_ids.insert(stop_token_ids[i]);
        }
        config.input_token_length = input.size();
        auto model = models.GetModel(modelId);
        return model->LaunchResponseTokens(input, config, {}, {session_key ? session_key : ""});
    }

    DLL_EXPORT int launch_response_llm_model(int modelId, int len, int *values,
                                  int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                  float temperature, float repeat_penalty, bool output_logits,
                                  int stop_token_len, int * stop_token_ids) {
        return launch_response_llm_model_with_session(modelId, len, values, max_length, min_length, do_sample, top_p, top_k,
            temperature, repeat_penalty, output_logits, stop_token_len, stop_token_ids, nullptr);
    }

    DLL_EXPORT int prepare_inkling_image_prompt(int modelId, const int *tokens, int n, const int *sizes,
                                              int images, int *output, int capacity, int *offsets) {
        const auto *model = dynamic_cast<fastllm::Inkling2Model *>(models.GetModel(modelId));
        if (!model) return -1;
        try {
            return model->PrepareImagePrompt(tokens, n, sizes, images, output, capacity, offsets);
        } catch (const std::exception &) {
            return -1;
        }
    }

    DLL_EXPORT const char *get_multimodal_request_error(int modelId) {
        return models.GetModel(modelId)->MultimodalRequestError();
    }

    DLL_EXPORT int launch_response_llm_model_multimodal(int modelId, int len, int *values, 
                                  char *multimodal_json, uint8_t *multimodal_data,
                                  int max_length, int min_length, bool do_sample, float top_p, int top_k,
                                  float temperature, float repeat_penalty, bool output_logits,
                                  int stop_token_len, int * stop_token_ids) {
        std::vector <int> input;
        for (int i = 0; i < len; i++) {
            input.push_back(values[i]);
        }
        auto config = make_config(max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty, output_logits, false);
        apply_pending_tool_call_constraint(config);
        for(int i = 0; i < stop_token_len; i++ ) {
            config.stop_token_ids.insert(stop_token_ids[i]);
        }
        auto model = models.GetModel(modelId);

        if (const char *reason = model->MultimodalRequestError()) {
            fastllmPytoolsContextResult = reason;
            return -1;
        }
        std::string error;
        auto multimodal_config = json11::Json::parse(multimodal_json, error);
        std::vector <float> imageInput;
        std::map <std::string, std::vector <fastllm::Data*> > *multimodalInput = new std::map <std::string, std::vector <fastllm::Data*> > ();
        std::string mode = multimodal_config["mode"].string_value();
        if (mode == "deepseek_v41" || mode == "inkling2") {
            // These models receive already-expanded image token spans. Speculative
            // decoding needs the complete prompt length to honor output limits.
            config.input_token_length = input.size();
        }
        const float *multimodalFloat = (const float*) multimodal_data;

        auto readShape = [](const json11::Json &node) {
            std::vector<int> shape;
            for (auto &item : node.array_items()) {
                shape.push_back(item.int_value());
            }
            return shape;
        };
        auto shapeCount = [](const std::vector<int> &shape) {
            if (shape.empty()) {
                return 0;
            }
            int total = 1;
            for (int dim : shape) {
                total *= dim;
            }
            return total;
        };
        auto addPayloadTensor = [&](const std::string &name, const std::vector<int> &shape, int offset, int length) {
            fastllm::AssertInFastLLM(shapeCount(shape) == length,
                                     (std::string("Payload shape mismatch for ") + name + ".").c_str());
            if (length == 0) {
                return;
            }
            std::vector<float> values(length);
            memcpy(values.data(), multimodalFloat + offset, (size_t) length * sizeof(float));
            fastllm::Data *tensorData = new fastllm::Data();
            tensorData->CopyFrom(fastllm::Data(fastllm::DataType::FLOAT32, shape, values));
            (*multimodalInput)[name].push_back(tensorData);
        };
        auto parseDataType = [&](const std::string &dtype) {
            if ((mode == "inkling2" || mode == "qwen35") && dtype == "uint8") return fastllm::DataType::INT8;
            if (dtype == "float32") {
                return fastllm::DataType::FLOAT32;
            }
            if (dtype == "float16") {
                return fastllm::DataType::FLOAT16;
            }
            if (dtype == "bfloat16") {
                return fastllm::DataType::BFLOAT16;
            }
            if (dtype == "int32") {
                return fastllm::DataType::INT32;
            }
            fastllm::ErrorInFastLLM(("Unsupported multimodal payload dtype: " + dtype).c_str());
            return fastllm::DataType::FLOAT32;
        };
        auto dataTypeBytes = [](fastllm::DataType dataType) -> int {
            switch (dataType) {
                case fastllm::DataType::INT8:
                    return 1;
                case fastllm::DataType::FLOAT32:
                case fastllm::DataType::INT32:
                    return 4;
                case fastllm::DataType::FLOAT16:
                case fastllm::DataType::BFLOAT16:
                    return 2;
                default:
                    return 0;
            }
        };
        auto addTypedPayloadTensor = [&](const std::string &name, fastllm::DataType dataType,
                                         const std::vector<int> &shape, int offsetBytes, int nbytes) {
            int expectedBytes = shapeCount(shape) * dataTypeBytes(dataType);
            fastllm::AssertInFastLLM(expectedBytes == nbytes,
                                     (std::string("Payload byte size mismatch for ") + name + ".").c_str());
            if (nbytes == 0) {
                return;
            }
            fastllm::Data *tensorData = new fastllm::Data(dataType, shape);
            tensorData->Allocate(false);
            memcpy(tensorData->cpuData, multimodal_data + offsetBytes, (size_t) nbytes);
            (*multimodalInput)[name].push_back(tensorData);
        };

        if (mode == "gemma4") {
            std::vector<int> pixelShape = readShape(multimodal_config["pixel_values_shape"]);
            std::vector<int> imagePosShape = readShape(multimodal_config["image_position_ids_shape"]);
            std::vector<int> mmTypeShape = readShape(multimodal_config["mm_token_type_ids_shape"]);

            int pixelOffset = multimodal_config["pixel_values_offset"].int_value();
            int pixelLength = multimodal_config["pixel_values_length"].int_value();
            int imagePosOffset = multimodal_config["image_position_ids_offset"].int_value();
            int imagePosLength = multimodal_config["image_position_ids_length"].int_value();
            int mmTypeOffset = multimodal_config["mm_token_type_ids_offset"].int_value();
            int mmTypeLength = multimodal_config["mm_token_type_ids_length"].int_value();

            fastllm::AssertInFastLLM(shapeCount(pixelShape) == pixelLength, "Gemma4 pixel_values payload shape mismatch.");
            fastllm::AssertInFastLLM(shapeCount(imagePosShape) == imagePosLength, "Gemma4 image_position_ids payload shape mismatch.");
            fastllm::AssertInFastLLM(shapeCount(mmTypeShape) == mmTypeLength, "Gemma4 mm_token_type_ids payload shape mismatch.");

            std::vector<float> pixelValues(pixelLength);
            memcpy(pixelValues.data(), multimodalFloat + pixelOffset, (size_t) pixelLength * sizeof(float));
            fastllm::Data *pixelValuesData = new fastllm::Data();
            pixelValuesData->CopyFrom(fastllm::Data(fastllm::DataType::FLOAT32, pixelShape, pixelValues));
            (*multimodalInput)["pixel_values"].push_back(pixelValuesData);

            std::vector<float> imagePositionIds(imagePosLength);
            memcpy(imagePositionIds.data(), multimodalFloat + imagePosOffset, (size_t) imagePosLength * sizeof(float));
            fastllm::Data *imagePositionIdsData = new fastllm::Data();
            imagePositionIdsData->CopyFrom(fastllm::Data(fastllm::DataType::FLOAT32, imagePosShape, imagePositionIds));
            (*multimodalInput)["image_position_ids"].push_back(imagePositionIdsData);

            std::vector<float> mmTokenTypeIds(mmTypeLength);
            memcpy(mmTokenTypeIds.data(), multimodalFloat + mmTypeOffset, (size_t) mmTypeLength * sizeof(float));
            fastllm::Data *mmTokenTypeIdsData = new fastllm::Data();
            mmTokenTypeIdsData->CopyFrom(fastllm::Data(fastllm::DataType::FLOAT32, mmTypeShape, mmTokenTypeIds));
            (*multimodalInput)["mm_token_type_ids"].push_back(mmTokenTypeIdsData);
        } else if (mode == "qwen35" || mode == "deepseek_v41" || mode == "inkling2") {
            if (multimodal_config["tensors"].is_array()) {
                for (auto &tensorNode : multimodal_config["tensors"].array_items()) {
                    addTypedPayloadTensor(
                        tensorNode["name"].string_value(),
                        parseDataType(tensorNode["dtype"].string_value()),
                        readShape(tensorNode["shape"]),
                        tensorNode["offset_bytes"].int_value(),
                        tensorNode["nbytes"].int_value()
                    );
                }
            } else {
                addPayloadTensor(
                    "image_embeds",
                    readShape(multimodal_config["image_embeds_shape"]),
                    multimodal_config["image_embeds_offset"].int_value(),
                    multimodal_config["image_embeds_length"].int_value()
                );
                addPayloadTensor(
                    "video_embeds",
                    readShape(multimodal_config["video_embeds_shape"]),
                    multimodal_config["video_embeds_offset"].int_value(),
                    multimodal_config["video_embeds_length"].int_value()
                );
                addPayloadTensor(
                    "mrope_position_ids",
                    readShape(multimodal_config["mrope_position_ids_shape"]),
                    multimodal_config["mrope_position_ids_offset"].int_value(),
                    multimodal_config["mrope_position_ids_length"].int_value()
                );
                addPayloadTensor(
                    "mrope_position_delta",
                    readShape(multimodal_config["mrope_position_delta_shape"]),
                    multimodal_config["mrope_position_delta_offset"].int_value(),
                    multimodal_config["mrope_position_delta_length"].int_value()
                );
                addPayloadTensor(
                    "mm_token_type_ids",
                    readShape(multimodal_config["mm_token_type_ids_shape"]),
                    multimodal_config["mm_token_type_ids_offset"].int_value(),
                    multimodal_config["mm_token_type_ids_length"].int_value()
                );
            }
        } else {
            int image_channels = multimodal_config["image_channels"].int_value();
            int image_height = multimodal_config["image_height"].int_value();
            int image_width = multimodal_config["image_width"].int_value();
            imageInput.resize(1 * image_channels * image_height * image_width);
            memcpy(&imageInput[0], multimodalFloat, imageInput.size() * sizeof(float));

            fastllm::Data *imageInputData = new fastllm::Data();
            imageInputData->CopyFrom(fastllm::Data(fastllm::DataType::FLOAT32, {1, image_channels, image_height, image_width}, imageInput));
            (*multimodalInput)["images"].push_back(imageInputData);
        }

        int ret = model->LaunchResponseTokens(input, config, *multimodalInput);
        return ret;
    }

    DLL_EXPORT int fetch_response_llm_model(int modelId, int handleId) {
        auto model = models.GetModel(modelId);
        return model->FetchResponseTokens(handleId);
    }

    DLL_EXPORT int fetch_response_tokens_batch_llm_model(
            int modelId, int handleId, int *output, int maxTokens) {
        auto model = models.GetModel(modelId);
        return model->FetchResponseTokensBatch(
            handleId, output, maxTokens);
    }

    DLL_EXPORT int fetch_response_tokens_batch_with_statistics_llm_model(
            int modelId, int handleId, int *output, int maxTokens,
            int *statistics) {
        auto model = models.GetModel(modelId);
        return model->FetchResponseTokensBatch(
            handleId, output, maxTokens, statistics);
    }

    DLL_EXPORT uint64_t get_response_generation_llm_model(int modelId, int handleId) {
        return models.GetModel(modelId)->GetResponseGeneration(handleId);
    }

    DLL_EXPORT void abort_response_generation_llm_model(int modelId, int handleId, uint64_t generation) {
        if (generation) models.GetModel(modelId)->AbortResponse(handleId, generation);
    }

    DLL_EXPORT void wake_response_output_llm_model(int modelId) {
        models.GetModel(modelId)->WakeResponseOutput();
    }

    DLL_EXPORT int fetch_responses_llm_model(int modelId, const int *handles,
            const uint64_t *generations, int requests, int maxTokensPerRequest,
            int *tokens, int tokenCapacity, int *records, int recordCapacity,
            int timeoutMs, uint64_t *version) {
        if (!version) return -2;
        return models.GetModel(modelId)->FetchResponses(handles, generations, requests,
            maxTokensPerRequest, tokens, tokenCapacity, records, recordCapacity, timeoutMs, *version);
    }

    DLL_EXPORT int fetch_response_logits_llm_model(int modelId, int handleId, float *logits) {
        auto model = models.GetModel(modelId);
        std::vector <float> retLogits;
        int ret = model->FetchResponseLogits(handleId, retLogits);
        if (ret != -1) {
            memcpy(logits, retLogits.data(), retLogits.size() * sizeof(float));
        }
        return ret;
    }

    DLL_EXPORT void add_cache_llm_model(int modelId, int len, int *values) {
        std::vector <int> input;
        for (int i = 0; i < len; i++) {
            input.push_back(values[i]);
        }
        auto model = models.GetModel(modelId);
        model->AddPromptCache(input);
    }

    DLL_EXPORT bool supports_kvmem_prefix_cache_llm_model(int modelId) {
        return models.GetModel(modelId)->SupportsKvMemPrefixCache();
    }

    DLL_EXPORT const char *set_kvmem_llm_model_v2(int modelId, bool enabled, int maxTokens,
            int residentTokens, int sinkTokens, int recentTokens, int retrievalTokens,
            int prefillTokens, unsigned long long hostBytes, int retrievalInterval, int slidingHostTokens) {
        fastllmPytoolsContextResult.clear();
        try {
            fastllm::KvMemConfig config;
            config.enabled = enabled;
            config.maxTokens = maxTokens;
            config.residentTokens = residentTokens;
            config.sinkTokens = sinkTokens;
            config.recentTokens = recentTokens;
            config.retrievalTokens = retrievalTokens;
            config.prefillTokens = prefillTokens;
            config.retrievalInterval = retrievalInterval;
            config.hostBytes = hostBytes;
            config.slidingHostTokens = slidingHostTokens;
            auto *model = models.GetModel(modelId);
            if (slidingHostTokens && model->model_type != "inkling2_loop")
                throw std::invalid_argument("sliding_host_tokens is supported for Inkling KVMem");
            model->ConfigureKvMem(config);
        } catch (const std::exception &error) {
            fastllmPytoolsContextResult = error.what();
        }
        return fastllmPytoolsContextResult.c_str();
    }

    DLL_EXPORT const char *set_kvmem_llm_model(int modelId, bool enabled, int maxTokens,
            int residentTokens, int sinkTokens, int recentTokens, int retrievalTokens,
            int prefillTokens, unsigned long long hostBytes, int retrievalInterval) {
        return set_kvmem_llm_model_v2(modelId, enabled, maxTokens, residentTokens, sinkTokens, recentTokens,
                                      retrievalTokens, prefillTokens, hostBytes, retrievalInterval, 0);
    }

    DLL_EXPORT void set_kv_cache_limit_llm_model(int modelId, long long bytes) {
        auto model = models.GetModel(modelId);
        model->kvCacheLimit = bytes;
    }

    DLL_EXPORT void set_max_batch_llm_model(int modelId, int batch) {
        auto model = models.GetModel(modelId);
        if (!model->canDoBatchForward && !model->canDoConcurrentForward) {
            batch = 1;
        }
        model->maxBatch = batch;
    }

    DLL_EXPORT int get_max_batch_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        return model->maxBatch;
    }

    DLL_EXPORT int set_max_context_length_llm_model(int modelId, int length) {
        auto model = models.GetModel(modelId);
        if (length > 0 && length < model->max_positions) {
            model->max_positions = length;
            if (model->contextPlan.configured) {
                model->contextPlan.requestedLength = length;
                model->contextPlan.effectiveLength = std::min(model->contextPlan.effectiveLength, length);
            }
        }
        return model->max_positions;
    }

    DLL_EXPORT int get_kv_cache_token_limit_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        if (model->tokensLimit > 0) {
            return model->tokensLimit;
        }
        return fastllm::GetMaxTokens();
    }

    DLL_EXPORT int get_chunked_prefill_size_llm_model(int modelId) {
        return models.GetModel(modelId)->GetChunkedPrefillSize();
    }

    DLL_EXPORT void set_chunked_prefill_size_llm_model(int modelId, int size) {
        auto model = models.GetModel(modelId);
        model->SetChunkedPrefillSize(size);
    }

    DLL_EXPORT bool set_prefill_coalescing_llm_model(int modelId, int tokens, int maxWaitMs,
                                                   int targetRequests, int maxRequests, int minDecodeRequests) {
        return models.GetModel(modelId)->SetPrefillBatching(tokens, maxWaitMs, targetRequests,
                                                          maxRequests, minDecodeRequests);
    }

    DLL_EXPORT bool set_kv_admission_reserve_llm_model(int modelId, int tokens) {
        return models.GetModel(modelId)->SetKVAdmissionReserve(tokens);
    }

    DLL_EXPORT bool set_prefill_scheduling_llm_model(int modelId, bool balanceDP, int adaptiveRequests,
                                                     bool chunked, int chunkWaitMs, int fairnessMs) {
        return models.GetModel(modelId)->SetPrefillScheduling(balanceDP, adaptiveRequests, chunked,
                                                              chunkWaitMs, fairnessMs);
    }

    DLL_EXPORT bool set_prefill_batching_llm_model(int modelId, int tokens, int maxWaitMs) {
        return models.GetModel(modelId)->SetPrefillBatching(tokens, maxWaitMs);
    }

    DLL_EXPORT void set_verbose_llm_model(int modelId, bool verbose) {
        auto model = models.GetModel(modelId);
        model->verbose = verbose;
    }

    DLL_EXPORT int get_max_input_len_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        return model->max_positions;
    }

    DLL_EXPORT char *get_struct_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        char *ret = string_to_chars(model->model_struct);
        return ret;
    }

    DLL_EXPORT char *get_type_llm_model(int modelId) {
        auto model = models.GetModel(modelId);
        char *ret = string_to_chars(model->model_type);
        return ret;
    }

    DLL_EXPORT float* embedding_sentence(int modelId, char *input, bool normalize, int *embeddingLen) {
        fastllm::BertModel *model = (fastllm::BertModel*)models.GetModel(modelId);
        std::string str(input);
        std::vector <float> result = model->EmbeddingSentence(str, normalize);
        float *fvalue = new float[result.size()];
        memcpy(fvalue, result.data(), result.size() * sizeof(float));
        *embeddingLen = result.size();
        return fvalue;
    }

    DLL_EXPORT float* embedding_tokens(int modelId, int inputLen, int *input, bool normalize, int *embeddingLen) {
        fastllm::BertModel *model = (fastllm::BertModel*)models.GetModel(modelId);
        std::vector <int> tokens;
        for (int i = 0; i < inputLen; i++) {
            tokens.push_back(input[i]);
        }
        std::vector <float> result = model->EmbeddingSentence(tokens, normalize);
        float *fvalue = new float[result.size()];
        memcpy(fvalue, result.data(), result.size() * sizeof(float));
        *embeddingLen = result.size();
        return fvalue;
    }

    DLL_EXPORT float* reranker_compute_score(int modelId, int batch, int *seqLens, int *tokens) {
        fastllm::BertModel *model = (fastllm::BertModel*)models.GetModel(modelId);
        std::vector <std::vector <int> > inputIds;
        inputIds.resize(batch);
        int pos = 0;
        for (int i = 0; i < batch; i++) {
            for (int j = 0; j < seqLens[i]; j++) {
                inputIds[i].push_back(tokens[pos++]);
            }
        }
        auto ret = model->ComputeScore(inputIds);
        float *fvalue = new float[batch];
        for (int i = 0; i < batch; i++) {
            fvalue[i] = ret[i];
        }
        return fvalue;
    }
};
