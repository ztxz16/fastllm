#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif
#include "utils/decode_graph.h"
#include "models/naive_n05_flash.h"
#include "naive_n05_tp.h"
#ifdef USE_CUDA
#include "devices/multicuda/fastllm-naive-experts.h"
#endif
#include "naive_n05_parallel.h"
#include "models/mimo_tool_grammar.h"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "executor.h"
#include "utils.h"
#include "utils/inference_trace.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <set>
#include <numeric>
#include <stdexcept>
#include <optional>
#ifdef USE_CUDA
#include "devices/multicuda/fastllm-naive-context-indexer.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-mimo-ep8-mega.h"
#include "devices/cuda/fastllm-mxfp4-ep-graph.h"
#include "devices/cuda/fastllm-mxfp4-ep-generic.h"
#include "devices/cuda/fastllm-moe-weight-owner.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {

#ifdef USE_CUDA
void FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
bool FastllmCudaMergeMOEUsedGraphUnsafeFallback();
#endif

namespace {
#ifdef USE_CUDA
// One reusable event set per rank worker. Created only for an enabled trace,
// and never recorded while a CUDA Graph is being captured.
struct InferenceTimingEvents {
    void *begin = FastllmCudaEventCreateTiming();
    void *modelEnd = FastllmCudaEventCreateTiming();
    void *end = FastllmCudaEventCreateTiming();
    ~InferenceTimingEvents() {
        FastllmCudaEventDestroy(begin);
        FastllmCudaEventDestroy(modelEnd);
        FastllmCudaEventDestroy(end);
    }
};

// KV descriptors belong to individual requests. Partition by request, rather
// than device, so workers write disjoint objects and contiguous result ranges.
// Keep small batches on the caller; their scan is cheaper than a worker handoff.
template <class Task>
void ForSequenceRanges(PersistentWorkerGroup &workers, const std::vector<int> &devices,
        int sequences, bool parallel, const Task &task) {
    if (!parallel || sequences < 32) {
        task(0, sequences);
        return;
    }
    const int count = devices.size();
    std::vector<std::exception_ptr> errors(count);
    workers.Run(devices, [&](int rank) {
        task(sequences * rank / count, sequences * (rank + 1) / count);
    }, errors);
    for (auto error : errors) if (error) std::rethrow_exception(error);
}
#endif
}

bool NaiveN05FlashModel::CanReuseTensorParallelCache(const ResponseContext *context) const {
#ifdef USE_CUDA
    // With a single live handle, removal happens after its last forward and
    // creation precedes its first forward. Never touch another request's KV or
    // the worker-owned decode state from these callbacks.
    return !isFree && !kvMemConfig.enabled && tpPagedCaches.empty() && tpDevices.size() > 1 &&
        GetFastllmEnv().cudaGraph && !GetKVCacheInCPU() &&
        FastllmNaiveKVType(kvCacheDataType) && context->multimodalInput.empty() &&
        responseContextDict.dicts.size() == 1 &&
        responseContextDict.dicts.begin()->second == context;
#else
    return false;
#endif
}

void NaiveN05FlashModel::RestoreTensorParallelCache(ResponseContext *context) {
    if (tpIdleCache.empty()) return;
    // Release unused storage on every return path, before a new prefill can
    // allocate another set. A successful swap leaves only empty descriptors.
    std::vector<std::pair<Data, Data>> idle;
    idle.swap(tpIdleCache);
    if (!CanReuseTensorParallelCache(context) ||
        (int)context->pastKeyValues.size() != block_cnt || (int)idle.size() != block_cnt) return;
    const int reserve = CacheReserveCapacity(context->generationConfig);
    if (reserve <= 0) return;
    const int64_t capacity = ((int64_t)reserve + 127) / 128 * 128;
    for (int layer = 0; layer < block_cnt; ++layer) {
        for (Data *root : {&context->pastKeyValues[layer].first,
                           &context->pastKeyValues[layer].second})
            if (root->multiDeviceData || root->cudaData ||
                !root->dims.empty() || root->cpuData)
                return;
        if (slidingLayers[layer]) continue;
        for (Data *root : {&idle[layer].first, &idle[layer].second})
            for (int device : tpDevices)
                if (root->multiDeviceDatas.at(device)->expansionDims[1] != capacity)
                    return;
    }
    context->pastKeyValues.swap(idle);
    // The scheduler identifies a pending prompt by EMPTY root capacity.
    // Keeping the previous root capacity would consume an active slot and
    // could prevent this fresh request from ever being admitted.
    for (auto &layer : context->pastKeyValues) {
        for (Data *root : {&layer.first, &layer.second}) {
            root->dims.clear();
            root->strides.clear();
            root->expansionDims.clear();
            for (auto &item : root->multiDeviceDatas) {
                Data &local = *item.second;
                local.Resize({1, 0, local.dims[2]});
            }
        }
    }
}

void NaiveN05FlashModel::RecycleTensorParallelCache(ResponseContext *context) {
    if (!CanReuseTensorParallelCache(context) ||
        (!context->isEnding && !context->isAbort) ||
        context->error != ResponseContextErrorNone ||
        CacheReserveCapacity(context->generationConfig) <= 0 ||
        (int)context->pastKeyValues.size() != block_cnt) return;
    for (const auto &layer : context->pastKeyValues) {
        for (const Data *root : {&layer.first, &layer.second}) {
            if (!root->multiDeviceData || root->isPagedKVCache || root->isFake ||
                root->cudaData || root->cpuData || root->dataDeviceIds != tpDevices ||
                root->multiDeviceDatas.size() != tpDevices.size()) return;
            for (int device : tpDevices) {
                auto it = root->multiDeviceDatas.find(device);
                if (it == root->multiDeviceDatas.end() || !it->second) return;
                const Data &local = *it->second;
                if (local.isFake || local.cudaDataBorrowed || local.isPagedKVCache ||
                    local.dataDevice != DataDevice::CUDA || local.dataType != kvCacheDataType ||
                    !local.cudaData || local.dims.size() != 3 || local.dims[1] <= 0 ||
                    local.expansionDims.size() != 3 || local.expansionDims[1] < local.dims[1]) return;
            }
        }
    }
    // Bound retention to one completed request's existing allocation set;
    // ownership is transferred, never copied or shared with another handle.
    tpIdleCache.clear();
    tpIdleCache.swap(context->pastKeyValues);
}

bool NaiveN05FlashModel::ResidentMoePlacement() const {
    // Native collectives require all routed experts to remain GPU-resident.
    // CPU/NUMA/disk and layered offload keep the framework's existing path.
    for (int layer = 0; layer < block_cnt; ++layer) {
        if (!moeLayers[layer]) continue;
        const std::string device = SelectMoeDeviceForLayer(layer);
        if (!device.empty() && device != "cuda" && device != "multicuda" &&
            !StartWith(device, "cuda:") && !StartWith(device, "multicuda:")) return false;
    }
    return !MoeCudaCacheRequested();
}

bool NaiveN05FlashModel::InitTensorParallel() {
    const char *epValue = std::getenv("FASTLLM_EP");
    const std::string ep = epValue ? epValue : "";
    AssertInFastLLM(ep.empty() || ep == "1" || ep == "4" || ep == "8",
                   "MiMo --ep supports 1 (MoE TP), 4 or 8 (MegaMoE EP).");
    const bool explicitEp = ep == "4" || ep == "8";
    const int epRanks = explicitEp ? std::stoi(ep) : 1;
    tpEp8Mega = false;
    tpMoeBackend = NaiveMoeBackend::LegacyTP;
    tpPackedMoeSources = false;
#ifdef USE_CUDA
    // Use the existing --tp setting; ordinary lists of layer devices retain
    // the serial path. All ranks in this implementation have equal widths.
    const char *value = std::getenv("FASTLLM_TP");
    std::string spec = value ? value : "";
    if (spec.empty() || spec == "false" || spec == "off" || spec == "none") {
        AssertInFastLLM(!explicitEp, "MiMo EP requires an equal TP group.");
        return false;
    }
    tpDevices.clear();
    std::map<int, int> ratios;
    if (spec == "auto" || spec == "true" || spec == "on" ||
        std::all_of(spec.begin(), spec.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        int count = spec == "auto" || spec == "true" || spec == "on"
            ? FastllmCudaGetDeviceCount() : std::max(1, std::stoi(spec));
        for (int i = 0; i < count; ++i) tpDevices.push_back(i);
    } else {
        if (spec.find(':') == std::string::npos) spec = "cuda:" + spec;
        tpDevices = ParseDeviceIds(spec, StartWith(spec, "multicuda") ? "multicuda" : "cuda", ratios);
    }
    AssertInFastLLM(!tpDevices.empty(), "Naive TP: invalid device list.");
    std::set<int> unique;
    for (int device : tpDevices) {
        AssertInFastLLM(device >= 0 && device < FastllmCudaGetDeviceCount() && unique.insert(device).second,
                        "Naive TP: device is unavailable or repeated.");
        AssertInFastLLM(ratios.empty() || ratios[device] == ratios[tpDevices[0]],
                        "Naive TP requires equal device ratios.");
    }
    AssertInFastLLM(!explicitEp || tpDevices.size() == (size_t)epRanks,
                   "MiMo --ep must equal the TP device count.");
    // A resident single-GPU draft model can reuse the paged rank-local verify
    // graph, including its request-rebindable KV table. Keep serial placement
    // for offloaded models and ordinary eager execution.
    if (tpDevices.size() == 1 && (!draftEnabled || !GetFastllmEnv().cudaGraph ||
            GetKVCacheInCPU() || !GetCudaEmbedding() || GetLowMemMode() || !CanUseGPUForward() || !ResidentMoePlacement())) {
        tpDevices.clear();
        return false;
    }
    const int ranks = tpDevices.size();
    for (auto cfg : {full, sliding}) {
        AssertInFastLLM(cfg.heads % ranks == 0 &&
            (cfg.kvHeads % ranks == 0 || ranks % cfg.kvHeads == 0),
            "Naive TP requires complete Q heads and divisible or replicated KV groups.");
    }
    const bool fixedGeometry = embed_dim == 4096 && num_experts == 256 &&
        num_experts_per_tok == 8 && block_cnt <= 48;
    const bool layout = block_cnt > 0 && embed_dim > 0 && embed_dim % 128 == 0 &&
        num_experts >= ranks && num_experts % ranks == 0 &&
        num_experts_per_tok > 0 && num_experts_per_tok <= num_experts;
    const bool enabled = FastllmTpExperts::FusionEnabled() && ResidentMoePlacement();
    const bool geometry = NaiveMoeGeometrySupported(embed_dim, num_experts,
        num_experts_per_tok, block_cnt, norm_topk_prob, routed_scaling_factor);
    const bool mega = enabled && layout && norm_topk_prob && routed_scaling_factor == 1.0f && explicitEp &&
        (fixedGeometry ? FastllmCudaMimoEp8MegaSupported(tpDevices) : FastllmGenericEpSupported(tpDevices));
    tpMoeBackend = FastllmTpExperts::Plan(tpDevices, epRanks, enabled, geometry, attentionDP == 1, mega,
                                         tpPackedMoeSources);
    tpEp8Mega = NaiveMoeUsesEP(tpMoeBackend);
    fprintf(stderr, "[Naive MoE admission] requested_ep=%d actual_ep=%d backend=%s\n",
        epRanks, tpEp8Mega ? ranks : 1, NaiveMoeBackendName(tpMoeBackend));
    return true;
#else
    AssertInFastLLM(!explicitEp, "MiMo EP requires a CUDA build with a supported MegaMoE backend.");
    return false;
#endif
}

void NaiveN05FlashModel::PrepareTensorParallel() {
#ifdef USE_CUDA
    if (tpMoePreparationFailed)
        throw std::runtime_error("Packed MoE preparation previously failed; reload the model before retrying.");
    if (tpPrepared) {
        const bool bf16 = dataType == BFLOAT16 && moeAtype == BFLOAT16;
        const bool fixedRouting = norm_topk_prob && routed_scaling_factor == 1.0f &&
            (tpEp8MegaState || NaiveMoeGeometrySupported(embed_dim, num_experts, num_experts_per_tok,
                                                        block_cnt, norm_topk_prob, routed_scaling_factor));
        if (tpExperts) tpExperts->Validate(bf16, fixedRouting);
        AssertInFastLLM(!tpEp8MegaState || (bf16 && fixedRouting),
                       "Prepared EP configuration changed; reload the model.");
        return;
    }
    const int ranks = tpDevices.size();
    AssertInFastLLM(ranks > 0 && !GetKVCacheInCPU(), "Naive TP requires CUDA KV cache.");
    bool native = dataType == BFLOAT16 && moeAtype == BFLOAT16 && norm_topk_prob &&
        routed_scaling_factor == 1.0f && ResidentMoePlacement() &&
        (tpEp8Mega || (attentionDP == 1 && tpMoeBackend != NaiveMoeBackend::LegacyTP &&
        NaiveMoeGeometrySupported(embed_dim, num_experts, num_experts_per_tok, block_cnt, norm_topk_prob, routed_scaling_factor)));
    const bool genericEp = tpEp8Mega && FastllmGenericEpSupported(tpDevices);
    const bool mxfp4Only = genericEp || (tpEp8Mega && FastllmCudaMxfp4EpGraphSupported(tpDevices));
    // The built-in H20 adapter owns its MXFP4 layout. Its FP8 adapter borrows
    // weights, while SM120 manages MXFP4 source retirement separately.
    auto packsSource = [&](int format) {
        return UsesPackedMoeSource() || (!mxfp4Only && format == NVFP4);
    };
    int expertFormat = -1, epIntermediate = 0;
    auto nativeFormat = [&](const Data &w) {
        return (!mxfp4Only && w.dataType == FP8_E4M3 && w.blockM == 128 && w.blockK == 128) ||
            FastllmCudaMimoIsMxfp4Expert(w);
    };
    for (int layer = 0; tpMoeBackend != NaiveMoeBackend::LegacyTP && native && layer < block_cnt; ++layer) if (moeLayers[layer]) {
        for (int e = 0; native && e < num_experts; ++e) {
            std::string name = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + ".";
            if (!epIntermediate) {
                const auto down = weight.weight.find(name + "down_proj.weight");
                if (down != weight.weight.end() && down->second.dims.size() == 2)
                    epIntermediate = down->second.dims[1];
                if (epIntermediate <= 0 || epIntermediate > INT_MAX / 2 || epIntermediate % 128 ||
                    (!genericEp && epIntermediate != 2048)) {
                    native = false;
                    break;
                }
            }
            for (const auto &part : {std::make_pair("gateup_proj.weight", std::vector<int>{2 * epIntermediate, embed_dim}),
                                     std::make_pair("down_proj.weight", std::vector<int>{embed_dim, epIntermediate})}) {
                auto it = weight.weight.find(name + part.first);
                native = native && it != weight.weight.end() && nativeFormat(it->second) && it->second.dims == part.second;
                // Check every placed EP source before consuming the first layer.
                // CPU-loaded sources are placed below using direct allocations.
                if (tpEp8Mega && it != weight.weight.end()) {
                    const Data &root = it->second;
                    if (expertFormat < 0) expertFormat = root.dataType;
                    native = native && expertFormat == root.dataType;
                    const int owner = tpDevices[e / (num_experts / ranks)];
                    const Data *source = &root;
                    if (root.multiDeviceData) {
                        const auto local = root.multiDeviceDatas.find(owner);
                        source = root.multiDeviceDatas.size() == 1 && local != root.multiDeviceDatas.end()
                            ? local->second : nullptr;
                    }
                    native = native && source && !source->isFake && !source->cudaDataBorrowed &&
                        source->extraCudaData.empty() && source->extraCudaHalfData.empty() &&
                        source->dims == part.second && nativeFormat(*source) &&
                        (source->dataType == NVFP4 || source->scales.size() ==
                         (size_t)part.second[0] * part.second[1] / (128 * 128)) &&
                        ((source->cudaData && (!packsSource(source->dataType) || source->directMemory) &&
                          source->dataDeviceIds == std::vector<int>{owner}) ||
                         (!root.multiDeviceData && source->cpuData));
                }
            }
        }
    }
    const bool releaseSources = native && packsSource(expertFormat);
    const bool restoreEpSources = tpEp8Mega && !native;
    if (!native && tpMoeBackend != NaiveMoeBackend::LegacyTP) {
        tpEp8Mega = false;
        tpMoeBackend = NaiveMoeBackend::LegacyTP;
        tpPackedMoeSources = false;
        fprintf(stderr,"[Naive MoE fallback] unsupported weight/activation format; use original TP MoE.\n");
    }
    auto restoreEpSource = [&](Data &root) {
        if (!restoreEpSources || !root.multiDeviceData) return;
        AssertInFastLLM(root.multiDeviceDatas.size() == 1, "EP fallback requires one complete owner.");
        Data *local = root.multiDeviceDatas.begin()->second;
        AssertInFastLLM(local && local->dims == root.dims && !local->isFake && !local->cudaDataBorrowed,
                       "EP fallback source is not a complete owned expert.");
        local->ToDevice(DataDevice::CPU, {}, true);
        root.FreeSpace();
        root.mapFile.reset(); // The restored CPU staging buffer is owned, not mmap-backed.
        root.cpuData = local->cpuData; local->cpuData = nullptr;
        root.expansionSize = local->expansionSize;
        root.expansionBytes = local->expansionBytes;
        root.expansionDims = local->expansionDims;
        root.dataDevice = DataDevice::CPU; root.dataDeviceIds.clear();
        root.directMemory = false; root.cudaRepackSource = false;
        root.scales = std::move(local->scales);
        root.mins = std::move(local->mins); root.zeros = std::move(local->zeros);
        root.halfScales = std::move(local->halfScales);
        root.perChannelsConfigs = std::move(local->perChannelsConfigs);
        delete local; root.multiDeviceDatas.clear(); root.multiDeviceData = false;
        root.ClearTensorParallelLayout();
    };
    AssertInFastLLM(ranks == 1 || FastllmInitNccl(tpDevices), "Naive TP: NCCL initialization failed.");
    if (attentionDP > 1 && !attentionParallel) {
        auto state = std::make_shared<AttentionParallelState>(
            parallel::Topology(tpDevices, attentionDP, tpEp8Mega ? ranks : 1));
        // Dense TP spans the whole world, so every rank must select the same collective.
        state->stablePrefillReduction = FastllmCudaStablePrefillReduction(state->runtime);
        attentionParallel = std::move(state);
    }
    const int attentionRanks = AttentionTPSize();
    auto attentionScheme = [&](int total) {
        AssertInFastLLM(total % attentionRanks == 0, "Naive attention projection width must divide group TP.");
        DivisionScheme scheme;
        for (int r = 0; r < ranks; ++r) {
            const int local = r % attentionRanks;
            scheme[tpDevices[r]] = {{local * (total / attentionRanks), (local + 1) * (total / attentionRanks)}};
        }
        return scheme;
    };
    auto rangeScheme = [&](int total, int copies = 1) {
        AssertInFastLLM(total % ranks == 0, "Naive TP: projection width must divide the rank count.");
        DivisionScheme scheme;
        for (int r = 0; r < ranks; ++r)
            for (int c = 0; c < copies; ++c)
                scheme[tpDevices[r]].push_back({c * total + r * (total / ranks),
                                                c * total + (r + 1) * (total / ranks)});
        return scheme;
    };
    auto split = [&](const std::string &name, DivisionScheme scheme, int axis,
                     const std::string &biasName = "") {
        auto found = weight.weight.find(name);
        AssertInFastLLM(found != weight.weight.end() && found->second.dims.size() == 2,
                        "Naive TP: missing or invalid matrix " + name);
        // HF loading may already have split attention over the world domain.
        // Reconstruct only those projections before repeating group-local shards.
        if (attentionDP > 1 && name.find(".self_attn.") != std::string::npos)
            parallel::RestoreWeightOnHost(weight[name]);
        Data emptyBias;
        weight[name].tpLinearType = axis == 0 ? TP_LINEAR_ROW : TP_LINEAR_COLUMN;
        Data &bias = biasName.empty() ? emptyBias : weight[biasName];
        if (!bias.dims.empty()) ToDataType(bias, FLOAT32);
        if (UsesPackedMoeSource() && name.find(".mlp.experts.") != std::string::npos)
            weight[name].cudaRepackSource = true;
        if (ranks == 1 && name.find(".mlp.experts.") != std::string::npos && bias.dims.empty()) {
            AssertInFastLLM(PlaceMultiCudaWeightOnDevice(weight[name], tpDevices, tpDevices.front()),
                            "Naive TP: cannot place " + name);
            return;
        }
        AssertInFastLLM(SplitMultiCudaWeight(weight[name], bias, tpDevices, scheme, axis, true),
                        "Naive TP: cannot split " + name);
    };
    auto replicate = [&](const std::string &name) {
        auto it = weight.weight.find(name);
        if (it != weight.weight.end() && !it->second.dims.empty())
            PrepareMultiCudaReplicatedData(it->second, tpDevices, true);
    };
    if (GetCudaEmbedding() && !GetLowMemMode()) replicate("model.embed_tokens.weight");
    replicate("model.norm.weight");
    for (int layer = 0; layer < block_cnt; ++layer) {
        std::string prefix = "model.layers." + std::to_string(layer);
        std::string ap = prefix + ".self_attn.";
        const auto &cfg = slidingLayers[layer] ? sliding : full;
        replicate(prefix + ".input_layernorm.weight");
        replicate(prefix + ".post_attention_layernorm.weight");
        const auto merged = weight.weight.find(ap + "mergeqkv.weight");
        const bool mergedQkv = merged != weight.weight.end() && !merged->second.dims.empty();
        DivisionScheme qkvScheme = attentionScheme(cfg.heads * cfg.headDim);
        if (!mergedQkv)
            split(ap + "q_proj.weight", qkvScheme, 0, ap + "q_proj.bias");
        int offset = cfg.heads * cfg.headDim;
        for (auto item : {std::make_pair("k", cfg.headDim), std::make_pair("v", cfg.valueDim)}) {
            DivisionScheme scheme;
            for (int r = 0; r < ranks; ++r) {
                // When TP exceeds KV heads, adjacent ranks share one KV head.
                int begin = (r % attentionRanks) * cfg.kvHeads / attentionRanks;
                int count = std::max(1, cfg.kvHeads / attentionRanks);
                scheme[tpDevices[r]] = {{begin * item.second, (begin + count) * item.second}};
                qkvScheme[tpDevices[r]].push_back(
                    {offset + begin * item.second, offset + (begin + count) * item.second});
            }
            if (!mergedQkv)
                split(ap + item.first + "_proj.weight", scheme, 0, ap + item.first + "_proj.bias");
            offset += cfg.kvHeads * item.second;
        }
        // Explicit Q/K/V ranges also support unequal K/V dimensions and KV
        // replication when TP exceeds KV heads; the generic QKV pack assumes
        // equal head dimensions.
        if (mergedQkv)
            split(ap + "mergeqkv.weight", qkvScheme, 0, ap + "mergeqkv.bias");
        split(ap + "o_proj.weight", attentionScheme(cfg.heads * cfg.valueDim), 1);
        if (attentionDP > 1) {
            const auto qkvBias = weight.weight.find(ap + "mergeqkv.bias");
            const bool biasFreeQkv = mergedQkv && (qkvBias == weight.weight.end() || qkvBias->second.dims.empty());
            const int previous = FastllmCudaGetDevice();
            for (int device : tpDevices) {
                FastllmCudaSetDevice(device);
                if (const auto *backend = FastllmCudaGetMxfp8ProjectionBackend()) {
                    if (biasFreeQkv)
                        backend->prepareWeight(*weight[ap + "mergeqkv.weight"].multiDeviceDatas.at(device));
                    backend->prepareWeight(*weight[ap + "o_proj.weight"].multiDeviceDatas.at(device));
                }
            }
            FastllmCudaSetDevice(previous);
        }
        auto sinkIt = weight.weight.find(ap + "attention_sink_bias");
        if (sinkIt != weight.weight.end() && !sinkIt->second.dims.empty()) {
            ToDataType(sinkIt->second, FLOAT32);
            AssertInFastLLM(SplitMultiCudaWeight1D(sinkIt->second, tpDevices, attentionScheme(cfg.heads)),
                            "Naive TP: cannot split attention sinks.");
        }
        if (!slidingLayers[layer]) {
            for (const char *name : {"wq.weight", "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"}) {
                if (indexerLayerSharding)
                    AssertInFastLLM(PlaceMultiCudaWeightOnDevice(weight[ap + "indexer." + name],
                        tpDevices, tpDevices[IndexerOwnerRank(layer)]), "Indexer weight placement failed.");
                else replicate(ap + "indexer." + name);
            }
#ifndef USE_ROCM
            const int previousDevice = FastllmCudaGetDevice();
            for (int rank = 0; rank < ranks; ++rank) {
                if (!HasLocalIndexer(layer, rank)) continue;
                const int device = tpDevices[rank];
                FastllmCudaSetDevice(device);
                FastllmCudaPackIndexerWeights(*weight[ap + "indexer.wq.weight"].multiDeviceDatas.at(device),
                    *weight[ap + "indexer.wk.weight"].multiDeviceDatas.at(device),
                    *weight[ap + "indexer.weights_proj.weight"].multiDeviceDatas.at(device));
            }
            FastllmCudaSetDevice(previousDevice);
#endif
        }
        if (moeLayers[layer]) {
            replicate(prefix + ".mlp.gate.weight");
            replicate(prefix + ".mlp.gate.e_score_correction_bias");
#ifndef USE_ROCM
            for (int device : tpDevices) {
                auto it = weight[prefix + ".mlp.gate.weight"].multiDeviceDatas.find(device);
                if (it != weight[prefix + ".mlp.gate.weight"].multiDeviceDatas.end() && it->second) {
                    FastllmCudaNaivePrepareRouterWeights(*it->second);
                    tpPreparedRouterWeights.push_back(it->second);
                }
            }
#endif
            for (int e = 0; e < num_experts; ++e) {
                std::string base = prefix + ".mlp.experts." + std::to_string(e) + ".";
                int mid = weight[base + "down_proj.weight"].dims[1];
                if (tpEp8Mega) {
                    const int owner = tpDevices[e / (num_experts / ranks)];
                    for (const char *name : {"gateup_proj.weight", "down_proj.weight"}) {
                        if (releaseSources && !weight[base + name].multiDeviceData)
                            weight[base + name].directMemory = true;
                        AssertInFastLLM(PlaceMultiCudaWeightOnDevice(weight[base + name], tpDevices, owner),
                                       "MiMo EP8 expert placement failed.");
                    }
                } else {
                    restoreEpSource(weight[base + "gateup_proj.weight"]);
                    restoreEpSource(weight[base + "down_proj.weight"]);
                    split(base + "gateup_proj.weight", rangeScheme(mid, 2), 0);
                    split(base + "down_proj.weight", rangeScheme(mid), 1);
                }
            }
        } else {
            int mid = weight[prefix + ".mlp.down_proj.weight"].dims[1];
            auto scheme = rangeScheme(mid);
            split(prefix + ".mlp.gate_proj.weight", scheme, 0);
            split(prefix + ".mlp.up_proj.weight", scheme, 0);
            split(prefix + ".mlp.down_proj.weight", scheme, 1);
        }
    }
    // Logits are gathered on the host for the existing sampler, without a
    // full-vocabulary all-reduce or GPU broadcast.
    int vocab = weight["lm_head.weight"].dims[0];
    DivisionScheme vocabScheme;
    tpVocabRanges.clear();
    for (int r = 0; r < ranks; ++r) {
        tpVocabRanges.push_back({(int)((int64_t)vocab * r / ranks), (int)((int64_t)vocab * (r + 1) / ranks)});
        vocabScheme[tpDevices[r]] = {tpVocabRanges.back()};
    }
    split("lm_head.weight", vocabScheme, 0);
    tpReplicatedLmHead.clear();
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (draftEnabled && !pdPrefillOnly && attentionDP == ranks && ranks == 8 &&
        weight["lm_head.weight"].dataType == DataType::BFLOAT16 &&
        FastllmCudaPeerAccessInit(tpDevices)) {
        const int prevDev = FastllmCudaGetDevice();
        tpReplicatedLmHead.resize(ranks);
        bool ok = true;
        for (int r = 0; r < ranks && ok; ++r) {
            FastllmCudaSetDevice(tpDevices[r]);
            size_t freeBytes = 0, totalBytes = 0;
            if (FastllmCudaRuntimeArch() != 103 || cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess ||
                freeBytes < size_t(vocab) * embed_dim * sizeof(uint16_t)) {
                ok = false;
                break;
            }
            auto &dst = tpReplicatedLmHead[r];
            dst.dataType = DataType::BFLOAT16;
            dst.UpdateUnitSize();
            dst.Resize({vocab, embed_dim});
            dst.ToDevice(DataDevice::CUDA, {tpDevices[r]}, false);
            dst.Allocate(false);
            for (int src = 0; src < ranks && ok; ++src) {
                const auto &shard = *weight["lm_head.weight"].multiDeviceDatas.at(tpDevices[src]);
                const size_t rowStart = size_t(tpVocabRanges[src].first);
                const size_t rowCount = size_t(tpVocabRanges[src].second - tpVocabRanges[src].first);
                const size_t copyBytes = rowCount * size_t(embed_dim) * sizeof(uint16_t);
                ok = FastllmCudaMemcpyPeerAsyncCurrentThread(tpDevices[r],
                    static_cast<uint16_t *>(dst.cudaData) + rowStart * embed_dim,
                    tpDevices[src], shard.cudaData, copyBytes);
            }
            FastllmCudaSyncCurrentThreadStream();
        }
        FastllmCudaSetDevice(prevDev);
        if (!ok) tpReplicatedLmHead.clear();
    }
#endif
    tpMoeWeights.resize(ranks); tpMoeBiases.resize(ranks);
    for (int r = 0; r < ranks; ++r) {
        tpMoeWeights[r].resize(block_cnt); tpMoeBiases[r].resize(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!moeLayers[layer]) continue;
            auto &weights = tpMoeWeights[r][layer];
            weights = {nullptr, nullptr};
            for (int e = 0; e < num_experts; ++e) {
                std::string base = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + ".";
                for (const char *name : {"gateup_proj.weight", "down_proj.weight"}) {
                    auto &locals = weight[base + name].multiDeviceDatas;
                    auto it = locals.find(tpDevices[r]);
                    weights.push_back(it == locals.end() ? nullptr : it->second);
                    AssertInFastLLM(tpEp8Mega || weights.back() != nullptr, "Missing TP expert shard.");
                }
            }
            tpMoeBiases[r][layer].resize(weights.size(), nullptr);
        }
    }
    // Packed sources cannot be retried after a partial conversion.
    tpMoePreparationFailed = releaseSources || (native && mxfp4Only);
    tpExperts = FastllmTpExperts::Prepare(tpMoeBackend, tpPackedMoeSources, tpDevices, tpMoeWeights,
        embed_dim, num_experts, num_experts_per_tok, dataType == BFLOAT16 && moeAtype == BFLOAT16 &&
        attentionDP == 1 && ResidentMoePlacement(),
        maxBatch, norm_topk_prob && routed_scaling_factor == 1.0f,
        draftEnabled && std::min(MaxDraftTokens(), draftBlock) == NaiveDraftWidth::wide, tpWorkers, tpMoePreparationFailed, tpEp8MegaState);
    // Parents retain only names/shapes and ownership of their metadata views.
    // Retire CPU payload/scales after every local source has been consumed.
    size_t sourceBytes = 0, sourcePointers = 0;
    for (int layer = 0; layer < block_cnt; ++layer) if (moeLayers[layer]) {
        for (int e = 0; e < num_experts; ++e) for (const char *part : {"gateup_proj.weight", "down_proj.weight"}) {
            auto &root = weight["model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + "." + part];
            bool consumed = !root.multiDeviceDatas.empty();
            for (const auto &item : root.multiDeviceDatas) {
                const Data &local = *item.second;
                consumed = consumed && !local.cudaData && !local.cpuData;
                if (local.cudaData || local.cpuData) { ++sourcePointers; sourceBytes += local.GetBytes(); }
            }
            if (consumed && (releaseSources || (tpExperts && tpExperts->HasLocalMega()))) ReleasePackedMoeSource(root);
        }
    }
    fprintf(stderr,"[Naive MoE prepared] backend=%s original_payload_pointers=%zu original_payload_bytes=%zu\n",
        tpExperts ? tpExperts->Name() : NaiveMoeBackendName(tpMoeBackend), sourcePointers, sourceBytes);
    tpIndexerPeerAccess = indexerLayerSharding && tpEp8MegaState && FastllmCudaPeerAccessInit(tpDevices);
    tpSwaRingCache = (GetFastllmEnv().cudaGraph || (attentionDP > 1 && !draftEnabled)) &&
        FastllmNaiveKVType(AuxiliaryKVType()) &&
        window == 128 && sliding.headDim == 192 && sliding.valueDim == 128 &&
        (ranks == 1 || attentionDP > 1 || sliding.heads / ranks < 64);
    AssertInFastLLM(!indexerContextSharding || (indexFp8 && indexHeads == 16 &&
        indexDim == 128 && indexTopK == 2048 && FastllmCudaNaiveIndexerContextSupported(tpDevices)),
        "Indexer context_shard requires the 16x128 FP8-query Indexer and CUDA SM80+ TP.");
    if (attentionDP > 1)
        printf("[Naive parallel] world=%d attention_dp=%d attention_tp=%d moe_ep=%d moe_tp=%d dense_tp=%d\n",
            ranks, attentionDP, AttentionTPSize(), tpEp8Mega ? ranks : 1,
            tpEp8Mega ? 1 : ranks, ranks);
#ifndef USE_ROCM
    if (dataType == BFLOAT16) {
        const int previous = FastllmCudaGetDevice();
        // A DP warmup request exercises only one owner. Prepare W8A16 weights
        // on every rank before sizing KV, including ranks with no warmup input.
        // The kernel/preparation API is model-neutral; FP16 models keep their
        // existing storage instead of paying for an unused BF16-input layout.
        for (auto &item : weight.weight) {
            if (item.second.dataType != FP8_E4M3_PERCHANNEL) continue;
            for (auto &shard : item.second.multiDeviceDatas) {
                FastllmCudaSetDevice(shard.first);
                FastllmCudaPreparePerChannelW8A16(*shard.second);
            }
        }
        FastllmCudaSetDevice(previous);
    }
#endif
    tpPrepared = true;
    tpMoePreparationFailed = false;
#endif
}

void NaiveN05FlashModel::PlanPDPrefillMemory(const PDPrefillLimits &limits) {
    if (attentionDP <= 1 || draftEnabled || kvMemConfig.enabled) return;
    if (tpPrepared || mainLoop)
        throw std::invalid_argument("Plan Naive PD prefill memory before warmup");
    pdPrefillLimits = limits;
}

#ifdef USE_CUDA
void NaiveN05FlashModel::WarmUnevenEpPrefillGather(int maxRows) {
    if (!attentionParallel || !tpEp8MegaState || tpDevices.size() != 8 || maxRows <= 1) return;
    // A balanced prefill does not open the NCCL channels needed by an uneven tail.
    int rows = std::min(63, maxRows);
    if (rows % tpDevices.size() == 0) --rows;
    attentionParallel->runtime.Run([&](int rank, int) {
        Data tail;
        tail.FakeFrom(tpPrefillScores.at(rank), 0);
        tail.dataType = BFLOAT16;
        tail.Resize({rows, embed_dim});
        FastllmCudaMemset0(tail.cudaData, tail.GetBytes());
        FastllmCudaMimoEp8PrefillAllGather(*tpEp8MegaState, rank, tail);
        FastllmCudaSyncCurrentThreadStream();
    });
}
#endif

std::vector<std::shared_ptr<CudaMemoryReservation>> NaiveN05FlashModel::ActivatePDPrefillMemory(const PDPrefillLimits &limits) {
#ifdef USE_CUDA
    if (!pdPrefillLimits.chunk) return {};
    const auto &plan = pdPrefillLimits;
    if (limits.workspaceLimitMiB != plan.workspaceLimitMiB)
        throw std::invalid_argument("PD prefill workspace limit changed after warmup");
    if (limits.chunk > plan.chunk || limits.batchRequests > plan.batchRequests ||
        limits.batchTokens > plan.batchTokens || limits.rankRequests > plan.rankRequests ||
        limits.rankTokens > plan.rankTokens || pdPrefillArenas.size() != tpDevices.size())
        throw std::runtime_error("PD admission limits exceed Naive prefill warmup");
    WarmUnevenEpPrefillGather(limits.batchTokens);
    // KV pools, graph storage and RDMA staging are now allocated. Only eager
    // pool misses on these devices are redirected to the pre-budgeted arenas.
    std::vector<std::shared_ptr<CudaMemoryReservation>> reservations;
    for (auto &arena : pdPrefillArenas)
        reservations.push_back(std::make_shared<CudaMemoryReservation>(arena));
    return reservations;
#else
    return {};
#endif
}

void NaiveN05FlashModel::WarmPDPrefillMemory() {
#ifdef USE_CUDA
    if (!pdPrefillArenas.empty()) return;
    const auto &plan = pdPrefillLimits;
    const int context = contextPlan.effectiveLength > 0 ?
        std::min(max_positions, contextPlan.effectiveLength) : max_positions;
    const int chunk = std::min(plan.chunk, context);
    const int rankTokens = std::min(plan.rankTokens, plan.batchTokens);
    const int maxRows = std::min({plan.rankRequests, plan.batchRequests, rankTokens});
    struct RestoreFlag {
        bool &flag; bool saved;
        ~RestoreFlag() { flag = saved; }
    } intermediate{isIntermediateChunkedPrefill, isIntermediateChunkedPrefill};
    isIntermediateChunkedPrefill = true;
    for (int device : tpDevices) FastllmCudaReleaseIdleCachedBuffers(device);
    // Exercise a long row and the maximum admitted number of rows on every
    // owner. Rotate full owners through the batch when the global cap binds.
    auto runShape = [&](int rows) {
        const int tokens = int(std::min<int64_t>(rankTokens, int64_t(rows) * chunk));
        const int owners = std::min({attentionDP, plan.batchRequests / rows, plan.batchTokens / tokens});
        for (int first = 0; first < attentionDP; first += owners) {
            const int requests = int(std::min<int64_t>({int64_t(attentionDP) * rows,
                plan.batchRequests, plan.batchTokens}));
            std::vector<std::pair<Data, Data>> roots;
            roots.reserve(size_t(requests) * block_cnt);
            std::vector<std::pair<Data *, Data *>> pointers;
            std::vector<int> lengths;
            std::vector<GenerationConfig> configs;
            std::vector<float> positions;
            for (int offset = 0; offset < attentionDP; ++offset) {
                const int left = plan.batchTokens - int(positions.size());
                const int localRows = std::min({rows, requests - int(lengths.size()), left});
                if (!localRows) break;
                const int localTokens = int(std::min<int64_t>({tokens, left, int64_t(localRows) * chunk}));
                const int group = (first + offset) % attentionDP;
                for (int row = 0; row < localRows; ++row) {
                    const int count = localTokens / localRows + (row < localTokens % localRows);
                    std::vector<std::pair<Data *, Data *>> layers;
                    for (int i = 0; i < block_cnt; ++i) {
                        auto &layer = roots.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
                        layers.emplace_back(&layer.first, &layer.second);
                    }
                    InitAttentionParallelCache(layers, group);
                    pointers.insert(pointers.end(), layers.begin(), layers.end());
                    configs.emplace_back();
                    configs.back().input_token_length = count;
                    configs.back().output_token_limit = 1;
                    lengths.push_back(count);
                    for (int pos = 0; pos < count; ++pos) positions.push_back(float(pos));
                }
            }
            const int total = positions.size();
            Data ids(FLOAT32, {1, total}, std::vector<float>(total, 1.f));
            Data pos(FLOAT32, {1, total}, positions);
            TargetBatch batch{pointers, configs, lengths, block_cnt};
            std::vector<std::pair<Data, Data>> unused;
            ForwardTensorParallel(ids, pos, unused, configs.front(), nullptr, nullptr, &batch);
        }
    };
    // Measure eager rank tensors in disposable storage. Keeping their maximum
    // cold shapes outside the arena would strand most of the measured bytes
    // when paged or ragged forwards replace those tensors.
    auto &state = *attentionParallel;
    std::vector<AttentionParallelState::Rank> bootstrapRanks(tpDevices.size());
    bootstrapRanks.swap(state.ranks);
    struct RestoreRanks {
        decltype(bootstrapRanks) &bootstrap, &active;
        ~RestoreRanks() { active.swap(bootstrap); }
    };
    {
        RestoreRanks restore{bootstrapRanks, state.ranks};
        runShape(1);
        if (maxRows > 1) runShape(maxRows);
        for (int device : tpDevices) FastllmCudaSyncDevice(device);
    }
    bootstrapRanks.clear();
    // Retained model tensors are already charged. Repack the measured idle
    // blocks into one splittable backing allocation per GPU before sizing KV.
    std::vector<std::shared_ptr<CudaWorkspace>> arenas;
    for (int device : tpDevices) {
        FastllmCudaSyncDevice(device);
        size_t bytes = FastllmCudaReleaseIdleCachedBuffers(device);
        if (plan.workspaceLimitMiB)
            bytes = std::min(bytes, size_t(plan.workspaceLimitMiB) << 20);
        auto arena = std::make_shared<CudaWorkspace>(device, std::max<size_t>(256, bytes));
        printf("[Naive PD prefill memory] GPU %d: %d requests / %d tokens per rank, reusable workspace %.2f MiB.\n",
            device, maxRows, rankTokens, arena->Capacity() / 1048576.);
        arenas.push_back(std::move(arena));
    }
    // Keep the production rank's maximum-shape tensors resident as well.
    // A ragged batch can need new packed/global buffers while other tensors
    // still hold the preceding shape. Both lifetimes precede the KV budget.
    runShape(1);
    if (maxRows > 1) runShape(maxRows);
    for (int device : tpDevices) {
        FastllmCudaSyncDevice(device);
        FastllmCudaReleaseIdleCachedBuffers(device);
    }
    pdPrefillArenas.swap(arenas);
    fflush(stdout);
#endif
}

void NaiveN05FlashModel::PrepareTensorParallelMemory() {
#ifdef USE_CUDA
    const char *serving = std::getenv("FASTLLM_CUDA_SERVING_WARMUP");
    if ((!pdPrefillLimits.chunk && (!serving || std::string(serving) != "1" || !draftEnabled)) || !tpPrepared ||
        tpDevices.empty() || !tpKVPool.empty()) return;
    const int batch = maxBatch > 0 ? maxBatch : (tpDevices.size() == 1 ? 1 : 512);
    const int contextLimit = contextPlan.effectiveLength > 0 ? std::min(max_positions, contextPlan.effectiveLength) : max_positions;
    const int chunk = std::max(1, std::min(contextLimit, GetChunkedPrefillSize()));
    const int verifyRows = std::max(1, MaxDraftTokens() + 1);
    const bool history = saveHistoryChat;
    saveHistoryChat = false;
    struct Restore { bool &value; bool saved; ~Restore() { value = saved; } } restore{saveHistoryChat, history};
    // Before pool allocation RunTarget uses chronological temporary caches.
    // Keep the requested placement visible when reserving Graph bindings.
    // Balanced prefill caps at 512 MiB. The generic path caps at 256 MiB
    // plus one partial 64-query tile at the configured context limit.
    size_t scoreBytes = std::max(size_t(512) << 20,
        (size_t(256) << 20) + size_t(63) * contextLimit * sizeof(float));
    // The Indexer and DSA attention run serially on each rank. Reuse one
    // allocation for both, with bounded BF16 KV staging and a probability tile.
    if ((pdPrefillLimits.chunk || chunk >= 16384) && kvCacheDataType != BFLOAT16 && full.kvHeads > 0) {
        const size_t localKVHeads = std::max(1, full.kvHeads / AttentionTPSize());
        const size_t staging = size_t(contextLimit) * localKVHeads * (full.headDim + full.valueDim) * sizeof(uint16_t);
        const size_t rankTokens = pdPrefillLimits.chunk ? size_t(pdPrefillLimits.rankTokens) : size_t(chunk);
        const size_t tile = rankTokens * std::max(1, full.heads / AttentionTPSize()) *
                            (indexTopK + 8) * sizeof(uint16_t);
        size_t freeMem = 0, totalMem = 0;
        FastllmCudaSetDevice(tpDevices[0]);
        const bool highVram = (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess && freeMem >= (size_t(64) << 30));
        const size_t tileCap = highVram ? (size_t(768) << 20) : (size_t(128) << 20);
        scoreBytes = std::max(scoreBytes, std::min(staging, size_t(512) << 20) + std::min(tile, tileCap));
    }
    tpPrefillScores.resize(tpDevices.size());
    for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
        FastllmCudaSetDevice(tpDevices[rank]);
        auto &scores = tpPrefillScores[rank];
        scores.dataType = FLOAT32; scores.Resize({(int)(scoreBytes / sizeof(float))});
        scores.ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false); scores.Allocate(false);
    }
    if (pdPrefillLimits.chunk) {
        WarmPDPrefillMemory();
        return;
    }
    printf("[Naive serving memory] preparing chunk %d, batch %d, verification rows %d (%s).\n",
        chunk, batch, pdPrefillOnly ? 0 : verifyRows, sparseKv ? "sparse KV bindings" : "before KV allocation"); fflush(stdout);
    GenerationConfig config;
    config.input_token_length = chunk; config.output_token_limit = verifyRows + 1;
    config.top_k = weight["lm_head.weight"].dims[0]; config.temperature = 1.0f; config.top_p = 0.95f;
    LogitsSelection selection; selection.cudaLogits = true;
    std::vector<std::pair<Data, Data>> cache;
    for (int layer = 0; layer < block_cnt; ++layer) cache.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
    std::vector<float> positions(chunk); std::iota(positions.begin(), positions.end(), 0.0f);
    Data ids(FLOAT32, {1, chunk}, std::vector<float>(chunk, 1.0f));
    Data pos(FLOAT32, {1, chunk}, positions);
    TargetCapture capture; capture.collectHidden = true; capture.borrowOutputs = true;
    if (!sparseKv) ForwardTensorParallel(ids, pos, cache, config, &capture, &selection);
    cache.clear(); capture.hidden.clear();
    if (!sparseKv) WarmUnevenEpPrefillGather(63);
    if (prefillBatchPolicy.targetTokens > 0) {
        // KVMem executes an admitted prefill group in bounded sub-batches.
        // Its release policy remains independent of this workspace budget.
        const int prefillRows = std::min(batch, prefillBatchPolicy.maxRequests > 0
            ? prefillBatchPolicy.maxRequests : batch);
        const int prefillTotal = kvMemConfig.enabled ? GetChunkedPrefillSize()
            : GetBatchedPrefillTokenLimit();
        if (prefillRows > 1 && prefillTotal >= prefillRows) {
            std::vector<std::pair<Data, Data>> prefillRoots;
            prefillRoots.reserve((size_t)prefillRows * block_cnt);
            for (int i = 0; i < prefillRows * block_cnt; ++i)
                prefillRoots.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            std::vector<std::pair<Data *, Data *>> prefillPointers;
            for (auto &root : prefillRoots) prefillPointers.emplace_back(&root.first, &root.second);
            std::vector<int> prefillLengths(prefillRows, prefillTotal / prefillRows);
            std::vector<GenerationConfig> prefillConfigs(prefillRows, config);
            std::vector<float> prefillPositions;
            for (int row = 0; row < prefillRows; ++row) {
                prefillLengths[row] += row < prefillTotal % prefillRows;
                prefillConfigs[row].input_token_length = prefillLengths[row];
                for (int j = 0; j < prefillLengths[row]; ++j) prefillPositions.push_back(j);
            }
            TargetBatch prefill{prefillPointers, prefillConfigs, prefillLengths, block_cnt};
            ids.CopyFrom(Data(FLOAT32, {1, prefillTotal}, std::vector<float>(prefillTotal, 1.0f)));
            pos.CopyFrom(Data(FLOAT32, {1, prefillTotal}, prefillPositions));
            ForwardTensorParallel(ids, pos, cache, config, &capture, &selection, &prefill);
            prefillRoots.clear();
            capture.hidden.clear();
        }
    }
    if (pdPrefillOnly) {
        PrepareDraftServingMemory(history);
        return;
    }
    std::vector<std::pair<Data, Data>> roots;
    roots.reserve((size_t)batch * block_cnt);
    for (int i = 0; i < batch * block_cnt; ++i) roots.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
    std::vector<std::pair<Data *, Data *>> pointers;
    for (auto &root : roots) pointers.emplace_back(&root.first, &root.second);
    config.input_token_length = 2;
    // Reserve a complete SWA ring plus candidates even for this short prompt.
    // Otherwise warmup misses the shared dynamic-cache verification workspace.
    config.output_token_limit = std::max(config.output_token_limit, window + verifyRows);
    std::vector<GenerationConfig> configs(batch, config);
    std::vector<int> lengths(batch, 2);
    TargetBatch target{pointers, configs, lengths, block_cnt};
    ids.CopyFrom(Data(FLOAT32, {1, batch * 2}, std::vector<float>(batch * 2, 1.0f)));
    positions.resize(batch * 2);
    for (int i = 0; i < batch * 2; ++i) positions[i] = i % 2;
    pos.CopyFrom(Data(FLOAT32, {1, batch * 2}, positions));
    ForwardTensorParallel(ids, pos, cache, config, &capture, &selection, &target);
    lengths.assign(batch, verifyRows);
    ids.CopyFrom(Data(FLOAT32, {1, batch * verifyRows}, std::vector<float>(batch * verifyRows, 1.0f)));
    positions.resize(batch * verifyRows);
    for (int i = 0; i < batch * verifyRows; ++i) positions[i] = 2 + i % verifyRows;
    pos.CopyFrom(Data(FLOAT32, {1, batch * verifyRows}, positions));
    capture.verifying = true;
    ForwardTensorParallel(ids, pos, cache, config, &capture, &selection, &target);
    // Query-by-key Indexer scratch is the only large verification buffer
    // whose capacity depends on context instead of batch/draft length.
    if (tpBatchVerifyStorage) for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
        FastllmCudaSetDevice(tpDevices[rank]);
        auto &scratch = tpBatchVerifyStorage->ranks[rank]->storage->buffers.decode;
        // Short startup inputs do not select the Indexer. Reserve its complete
        // workspace, including the per-row TopK state, before the KV budget.
        FastllmCudaNaivePrepareVerifyIndexerScratch(batch * verifyRows,
            (int)std::min<int64_t>(max_positions, ((int64_t)contextLimit + 4095) / 4096 * 4096),
            indexFp8, scratch);
        if (indexerContextSharding) {
            // Include the largest candidate exchange before sizing the KV pool.
            auto &exchange = tpBatchVerifyStorage->ranks[rank]->storage->buffers.indexContextExchange;
            exchange.dataType = INT32;
            exchange.Resize({batch * verifyRows * (int)tpDevices.size() * indexTopK * 2});
            exchange.ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false); exchange.Allocate(false);
        }
    }
    for (auto &graph : tpBatchVerifyGraphs) graph->ClearGraphs();
    roots.clear(); capture.hidden.clear();
    if (!sparseKv) PrepareDraftServingMemory(history);
    for (int device : tpDevices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
    printf("[Naive serving memory] workspaces prepared; %s.\n",
        sparseKv ? "sparse KV bindings ready" : "sizing KV from remaining memory");
    fflush(stdout);
#endif
}

bool NaiveN05FlashModel::CommitBoundVerifyCaches(
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
        const std::vector<int> &past, const std::vector<int> &counts, const std::vector<char> *written) {
#ifdef USE_CUDA
    if (!attentionParallel || !tpServingState || !tpServingState->verifyWidth ||
        block_cnt > 64 || window != 128 || caches.empty()) return false;
    auto &dp = *attentionParallel;
    auto &plan = dp.servingPlan;
    auto graph = plan.graph.lock();
    if (!graph || !graph->captured || !plan.valid || plan.requests.size() != caches.size()) return false;
    {
        std::lock_guard<std::mutex> lock(tpRequestMutex);
        if (tpCacheEpoch.load(std::memory_order_relaxed) != plan.epoch) return false;
        for (size_t row = 0; row < caches.size(); ++row) {
            const auto &request = plan.requests[row];
            const auto &key = caches[row]->front().first;
            auto id = tpRequestIds.find(&key);
            if (id == tpRequestIds.end() || id->second != request.identity || request.key != &key ||
                request.ownerDevice != AttentionParallelState::RequestPlan::Request::Owner(key) ||
                request.length != past[row] || key.dims[1] != past[row] || counts[row] < 0 ||
                counts[row] > tpServingState->verifyWidth) return false;
        }
    }
    for (int rank = 0; rank < (int)graph->ranks.size(); ++rank) {
        auto &group = dp.servingGroups[dp.runtime.Layout().AttentionOwner(rank)];
        const auto &nodes = graph->ranks[rank]->storage->commitGraphs;
        if (nodes.lower_bound(group.sequenceIndices.size()) == nodes.end()) return false;
    }
    // The rejection sampler synchronizes each local fused write before publishing
    // its accepted counts. Only dispatch a separate commit when a payload remains.
    const bool payloadComplete = written && written->size() == caches.size() &&
        std::all_of(written->begin(), written->end(), [](char done) { return done != 0; });
    if (!payloadComplete) dp.runtime.Run([&](int rank, int) {
        const auto &group = dp.servingGroups[dp.runtime.Layout().AttentionOwner(rank)];
        auto &storage = *graph->ranks[rank]->storage;
        if (written && std::all_of(group.sequenceIndices.begin(), group.sequenceIndices.end(), [&](int row) {
                return row >= (int)caches.size() || written->at(row);
            })) return;
        std::vector<int> accepted;
        for (int seq : group.sequenceIndices) {
            if (seq >= (int)caches.size()) break; // padding follows real requests on each owner
            accepted.push_back(past[seq]); accepted.push_back(counts[seq]);
        }
        if (accepted.empty()) return;
        const auto node = storage.commitGraphs.lower_bound(accepted.size() / 2);
        accepted.resize(node->first * 2, 0);
        FastllmCudaCopyMtpHostInput(storage.inputStorage.cudaData, accepted.data(), accepted.size() * sizeof(int));
        AssertInFastLLM(FastllmCudaGraphLaunch(node->second), "Cannot replay verify KV commit");
    });
    ForSequenceRanges(tpWorkers, tpDevices, caches.size(), true, [&](int begin, int end) {
        for (int seq = begin; seq < end; ++seq) {
            const int committed = past[seq] + counts[seq];
            if (past[seq] >= window - 1 && plan.lengthFields.size() == caches.size() &&
                !plan.lengthFields[seq].empty()) {
                plan.AdvanceRow(seq, counts[seq]);
                plan.requests[seq].length = committed;
                continue;
            }
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (slidingLayers[layer] && past[seq] >= window - 1) continue;
                const int length = slidingLayers[layer] ? std::min(committed, window - 1) : committed;
                auto &pair = caches[seq]->at(layer);
                for (Data *root : {&pair.first, &pair.second}) {
                    for (const auto &entry : root->multiDeviceDatas) {
                        auto &local = *entry.second;
                        FastllmNaiveResizeKVLength(local, length, local.dims[2]);
                        if (local.isPagedKVCache) local.lastPageLen = length ? (length - 1) % local.pageLen + 1 : 0;
                    }
                    FastllmNaiveResizeKVLength(*root, length, root->dims[2]);
                }
            }
            plan.requests[seq].length = committed;
        }
    });
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::RememberVerifyCommit(
        const std::vector<std::vector<std::pair<Data, Data>> *> &caches,
        const std::vector<int> &past, const std::vector<int> &counts) {
#ifdef USE_CUDA
    if (!attentionParallel || !tpServingState || !tpServingState->verifyWidth) return;
    auto &plan = attentionParallel->servingPlan;
    if (!plan.valid || plan.requests.size() != caches.size()) return;
    for (size_t row = 0; row < caches.size(); ++row) {
        auto &request = plan.requests[row];
        const auto &key = caches[row]->front().first;
        if (request.key != &key || request.length != past[row] || key.dims[1] != past[row] + counts[row]) {
            plan.valid = false;
            return;
        }
        request.length = key.dims[1];
    }
#endif
}

std::vector<int> NaiveN05FlashModel::LocalServingGraphBuckets(int maxRequests) const {
    // Ordinary decode admits at most this many live requests to each KV owner.
    // Speculative verification also uses the owner's reserved window slots.
    if (!draftEnabled) return DecodeGraphBatchBuckets(RunningRequestsPerGroup(maxRequests));
    return SpeculativeGraphBuckets(WindowRequestsPerGroup(maxRequests));
}

void NaiveN05FlashModel::PrepareTensorParallelVerification() {
#ifdef USE_CUDA
    if (!preparingGraphs || !draftEnabled || !GetFastllmEnv().cudaGraph || !tpPrepared ||
        tpDevices.empty() || !tpSwaRingCache) return;
    for (auto &graph : tpBatchVerifyGraphs) graph->ClearGraphs();
    tpBatchVerifyGraphs.clear(); tpBatchVerifyState.reset(); tpVerifyState.reset();
    const int steps = std::min(8, draftTokens + 1);
    const int backendRequests = tpExperts && tpExperts->UpdatesResidual()
        ? std::max(1, 8 / steps) : (tpEp8MegaState || (tpExperts && tpExperts->AllowsLargeBatch())) ? MaxTPDecodeBatch : 8;
    const int requests = std::min(maxBatch > 0 ? maxBatch : (tpDevices.size() == 1 ? 1 : 256), backendRequests);
    // Verification cannot invent inactive requests: prepare exact small
    // request counts, including the 5/6/7-request tails of an eight-way batch.
    auto batches = DecodeGraphBatchBuckets(requests, 8, 8);
    batches.back() = requests;
    const int limit = (int)std::min<int64_t>(max_positions, tokensLimit > 0 ? tokensLimit : max_positions);
    std::vector<int> capacities{indexTopK - 1};
    for (int64_t capacity = 4096; capacity - 4096 < limit; capacity += 4096) {
        capacities.push_back((int)std::min<int64_t>(max_positions, capacity));
        if (capacity >= max_positions) break;
    }
    const bool history = saveHistoryChat;
    saveHistoryChat = false;
    struct Restore {
        NaiveN05FlashModel &model; bool history;
        ~Restore() { model.saveHistoryChat = history; model.draftPrepareCapacity = 0; model.draftCapturing = true; }
    } restore{*this, history};
    GenerationConfig config;
    config.input_token_length = 2; config.output_token_limit = std::max(window + steps, limit - 1);
    config.top_k = weight["lm_head.weight"].dims[0]; config.temperature = 1.f; config.top_p = .95f;
    LogitsSelection selection; selection.cudaLogits = true;
    std::vector<std::pair<Data, Data>> roots;
    roots.reserve((size_t)requests * block_cnt);
    for (int i = 0; i < requests * block_cnt; ++i) roots.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
    std::vector<std::pair<Data *, Data *>> pointers;
    for (auto &root : roots) pointers.emplace_back(&root.first, &root.second);
    std::vector<GenerationConfig> configs(requests, config);
    std::vector<int> lengths(requests, 2);
    TargetBatch target{pointers, configs, lengths, block_cnt};
    std::vector<float> positions(requests * 2);
    for (int i = 0; i < requests * 2; ++i) positions[i] = i % 2;
    Data ids(FLOAT32, {1, requests * 2}, std::vector<float>(requests * 2, 1.f));
    Data pos(FLOAT32, {1, requests * 2}, positions);
    std::vector<std::pair<Data, Data>> unused;
    TargetCapture capture; capture.collectHidden = true; capture.borrowOutputs = true;
    ForwardTensorParallel(ids, pos, unused, config, &capture, &selection, &target);
    capture.verifying = true;
    auto runShapes = [&](bool capturing) {
        draftCapturing = capturing;
        for (auto it = batches.rbegin(); it != batches.rend(); ++it) {
            const int count = *it;
            pointers.clear(); configs.assign(count, config);
            for (int i = 0; i < count * block_cnt; ++i) pointers.emplace_back(&roots[i].first, &roots[i].second);
            for (int rows = steps; rows >= (count == 1 ? 1 : steps); --rows)
            for (auto capacityIt = capacities.rbegin(); capacityIt != capacities.rend(); ++capacityIt) {
                draftPrepareCapacity = *capacityIt;
                for (auto &pair : roots) for (Data *root : {&pair.first, &pair.second}) {
                    root->dims[1] = 2;
                    for (auto &entry : root->multiDeviceDatas) entry.second->dims[1] = 2;
                }
                lengths.assign(count, rows);
                positions.resize(count * rows);
                for (int i = 0; i < count * rows; ++i) positions[i] = 2 + i % rows;
                ids.CopyFrom(Data(FLOAT32, {1, count * rows}, std::vector<float>(count * rows, 1.f)));
                pos.CopyFrom(Data(FLOAT32, {1, count * rows}, positions));
                ForwardTensorParallel(ids, pos, unused, config, &capture, &selection, &target);
            }
        }
    };
    auto sharedPointers = [&] {
        std::vector<std::vector<void *>> addresses;
        if (tpBatchVerifyStorage) for (const auto &rank : tpBatchVerifyStorage->ranks)
            addresses.push_back(rank->storage->Pointers());
        return addresses;
    };
    // The largest shape need not exercise every allocation: bulk DSA skips
    // scores, and sharded MegaMoE aliases projected instead of moeOutput.
    // Smaller branches can therefore invalidate earlier warm states. Finish
    // allocation and warm every supported shape at stable addresses BEFORE
    // capturing any graph. A nonconvergent family keeps the eager fallback.
    bool stable = false;
    for (int pass = 0; pass < 4 && !stable; ++pass) {
        const auto before = sharedPointers();
        runShapes(false);
        stable = before == sharedPointers() &&
            std::all_of(tpBatchVerifyGraphs.begin(), tpBatchVerifyGraphs.end(),
                [](const auto &state) { return state->ranks.empty() || state->disabled || state->warmed; });
    }
    if (stable) runShapes(true);
    else fprintf(stderr, "[Naive verification graph] shared workspaces did not stabilize; keeping eager fallback.\n");
    size_t ready = 0;
    for (auto &state : tpBatchVerifyGraphs) {
        state->active = false;
        if (state->captured && !state->disabled) ++ready;
    }
    printf("[Naive verification graph] prepared %zu/%zu shapes. Serving only replays prepared shapes.\n", ready, tpBatchVerifyGraphs.size());
    fflush(stdout);
#endif
}

void NaiveN05FlashModel::PrepareTensorParallelServing() {
#ifdef USE_CUDA
    if ((draftEnabled && pdPrefillOnly) || tpServingState || !GetFastllmEnv().cudaGraph || !tpPrepared || (draftEnabled && (!attentionParallel || sparseKv)) ||
        tpDevices.size() <= 1 || !tpSwaRingCache ||
        dataType != BFLOAT16 || !FastllmNaiveAttentionKVType(kvCacheDataType) || !GetCudaEmbedding() ||
        GetLowMemMode() || full.headDim > 256 || (full.valueDim != 128 && full.valueDim != 256) ||
        indexHeads != 16 || indexDim != 128 || indexTopK != 2048) return;
    // Preparing is explicit and ends before serving. Unsupported shapes never
    // trigger another capture, even if a previous request used the same batch.
    auto serving = std::make_shared<TPServingState>();
    serving->preparing = true;
    serving->moeType = moeAtype;
    serving->kvType = kvCacheDataType;
    serving->generation = FastllmGetNcclGeneration();
    const int maxRequests = maxBatch > 0 ? maxBatch : 256;
    serving->verifyWidth = draftEnabled ? std::min(draftTokens, draftBlock) + 1 : 0;
    if (draftEnabled && (serving->verifyWidth < 2 || serving->verifyWidth > 8)) return;
    const int baseWidth = serving->verifyWidth;
    const int stride = adaptiveDraft ? NaiveDraftWidth::wide + 1 : std::max(1, baseWidth);
    const int64_t tokenBudget = tokensLimit > 0 ? tokensLimit : (int64_t)maxRequests * 16384;
    serving->batchBuckets = LocalServingGraphBuckets(maxRequests);
    if (serving->batchBuckets.empty() || (int64_t)serving->batchBuckets.back() * attentionDP * stride > INT_MAX) return;
    if (attentionParallel) for (int &rows : serving->batchBuckets) rows *= attentionDP;
    const int maxRows = serving->batchBuckets.back();
    const int maxLocalRows = maxRows / attentionDP;
    const bool singleOwnerFeatures = draftEnabled && CanRunSingleOwnerProposal();
    const int ownerFeatureLimit = singleOwnerFeatures ? FastllmCudaOwnerDraftFeatureLimit(tpDevices) : 0;
    auto useLocalFeatures = [&](int localRequests) {
        return localRequests <= ownerFeatureLimit || localRequests > kFastllmMtpSmallRejectionMaxBatch;
    };
    // Reserve world rows only for buckets that gather their layer features on rank zero.
    int rootFeatureRows = maxLocalRows;
    for (int bucket : serving->batchBuckets) {
        if (!useLocalFeatures(bucket / attentionDP))
            rootFeatureRows = std::max(rootFeatureRows, bucket);
    }
    const bool localFeatures = draftEnabled && (singleOwnerFeatures || maxLocalRows > kFastllmMtpSmallRejectionMaxBatch) &&
        CanShardDraftHead() && AttentionTPSize() == 1 &&
        !draftTargetLayers.empty() &&
        std::set<int>(draftTargetLayers.begin(), draftTargetLayers.end()).size() == draftTargetLayers.size() &&
        (int64_t)rootFeatureRows * stride * embed_dim <= INT_MAX / draftTargetLayers.size() &&
        tpEp8MegaState && !moeLayers.empty() && !moeLayers.front() &&
        std::all_of(moeLayers.begin() + 1, moeLayers.end(), [](bool moe) { return moe; }) &&
        std::all_of(draftTargetLayers.begin(), draftTargetLayers.end(), [&](int l) {
            return l > 0 && l < block_cnt;
        });
    const int attentionRanks = AttentionTPSize();
    if (!attentionParallel) {
        FastllmCudaSetDevice(tpDevices.front());
        serving->samplingLogits.dataType = FLOAT32;
        serving->samplingLogits.Resize({maxRows, weight["lm_head.weight"].dims[0]});
        serving->samplingLogits.ToDevice(DataDevice::CUDA, {tpDevices.front()}, false);
        serving->samplingLogits.Allocate(true);
    }
    const bool peerAccess = !attentionParallel && FastllmCudaPeerAccessInit(tpDevices);
    std::vector<int> batches(serving->batchBuckets.rbegin(), serving->batchBuckets.rend());
    // The pool bounds the sum of live lengths, not each request's length by
    // the average. A ragged batch (including padded rows) may contain a long
    // request at any batch size, so every bucket needs the same length range.
    const int modelLimit = contextPlan.effectiveLength > 0 ?
        std::min(contextPlan.effectiveLength, max_positions) : max_positions;
    const int limit = (int)std::min<int64_t>(draftEnabled ? modelLimit : max_positions, tokenBudget);
    std::vector<int> capacities;
    if (draftEnabled) {
        // Match the existing batched verifier at K when a sparse graph is available.
        // A context capped at or below K only needs the dense graph.
        if (limit > indexTopK) capacities.push_back(indexTopK - 1);
        capacities.push_back(limit);
    } else {
        // Round the last bucket up; device live lengths bound KV reads.
        capacities = {256, 2047};
        for (int64_t capacity = 4096; capacity / 2 < limit; capacity *= 2) {
            capacities.push_back((int)std::min<int64_t>(capacity, max_positions));
            if (capacity >= max_positions) break;
        }
    }
    const int64_t scoreElements = capacities.back() > 2048 ? (int64_t)maxLocalRows * stride * capacities.back() : 0;
    const int64_t tileMaxElements = capacities.back() > 2048
        ? (int64_t)maxLocalRows * stride * FastllmNaiveIndexTileMaxStride(capacities.back()) : 0;
    // The shared arenas below use one-dimensional Data shapes with int extents.
    if (scoreElements > INT_MAX || tileMaxElements > INT_MAX || (draftEnabled && (int64_t)maxRows * stride * embed_dim > INT_MAX) ||
        (indexerContextSharding && (int64_t)maxLocalRows * stride * attentionRanks * indexTopK * 2 > INT_MAX)) return;
    // A legal low batch can be concentrated on one owner. Include the bucket
    // that rounds up its peak, bounded by the real per-owner KV slot limit.
    std::vector<std::pair<int, int>> widths{{baseWidth, maxRows}};
    if (adaptiveDraft) {
        const int peakRows = std::min<int64_t>(maxRows, int64_t(NaiveDraftWidth::narrowAt - 1) * attentionDP);
        for (int k : NaiveDraftWidth::Tiers(1)) {
            if (k + 1 != baseWidth)
                widths.emplace_back(k + 1, DecodeGraphBatch::Select(peakRows, serving->batchBuckets).graphRows);
        }
    }
    for (const auto &[width, rowLimit] : widths) for (int rows : batches) {
        if (rows > rowLimit) continue;
        const int graphStride = std::max(1, width);
        for (int capacity : capacities) {
            auto state = std::make_shared<TPDecodeState>();
            state->devices = tpDevices;
            state->rows = rows * graphStride;
            serving->maxTokenRows = std::max(serving->maxTokenRows, state->rows);
            state->verifying = state->collectHidden = draftEnabled;
            state->dynamicCache = draftEnabled;
            if (draftEnabled) state->sequenceRows.assign(rows, graphStride);
            state->capacity = capacity;
            state->ncclGeneration = serving->generation;
            state->selection.count = attentionParallel ? 0 : 1;
            state->selection.greedy = true;
            if (attentionParallel) state->sequenceCapacities.assign(rows, capacity);
            serving->graphs.emplace(std::make_tuple(rows, width, capacity), state);
        }
    }
    // All graph variants alias one scratch sized for the largest shape;
    // capturing more length buckets does not duplicate KV or weights.
    for (int rank = 0; rank < (int)tpDevices.size(); ++rank) {
        FastllmCudaSetDevice(tpDevices[rank]);
        if (!FastllmCudaNaiveDecodeGraphSupported()) return;
        auto storage = std::make_shared<TPDecodeState::Storage>();
        storage->maxRows = maxRows * stride;
        storage->gatherReady = FastllmCudaEventCreate();
        if (!attentionParallel) storage->pinnedInput = FastllmCudaHostMalloc(3 * maxRows * sizeof(float));
        storage->hostCache.resize((size_t)block_cnt * maxLocalRows * (HasSeparateIndexer() ? 8 : 4));
        auto allocate = [&](Data &data, DataType type, int elements) {
            data.dataType = type;
            data.Resize({elements});
            data.ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false);
            data.Allocate(false);
        };
        const int tableElements = storage->hostCache.size() * sizeof(void *) / sizeof(int);
        if (!tpKVPool.empty()) {
            auto &table = storage->cacheTable;
            table.dataType = INT32;
            table.Resize({tableElements});
            table.dataDevice = DataDevice::CUDA;
            table.dataDeviceIds = {tpDevices[rank]};
            table.directMemory = true;
            table.cudaData = AllocateCudaWorkspace(tpKVPool.at(tpDevices[rank]), table.GetBytes());
            if (!table.cudaData) throw CudaWorkspaceExhausted("Naive graph cache table pool exhausted.");
        } else allocate(storage->cacheTable, INT32, tableElements);
        allocate(storage->indexScores, INT32, (int)scoreElements);
        const int arch = FastllmCudaRuntimeArch();
        if (attentionParallel && serving->verifyWidth && !indexerContextSharding &&
            (arch == 100 || arch == 103) && tileMaxElements > 0)
            allocate(storage->indexTileMax, INT32, (int)tileMaxElements);
        // Index scores are dead before QKV and after attention. The graph owns
        // this address across all shapes and request rebindings on this rank.
        if (attentionParallel && serving->verifyWidth)
            storage->buffers.verifyProjectionScratch = &storage->indexScores;
        if (indexerContextSharding)
            allocate(storage->indexExchange, INT32, maxLocalRows * stride * attentionRanks * indexTopK * 2);
        storage->buffers.cacheTable = (const void *const *)storage->cacheTable.cudaData;
        storage->buffers.tableRows = maxLocalRows;
        if (peerAccess) {
            storage->buffers.samplingLogits = &serving->samplingLogits;
            storage->buffers.samplingOffset = tpVocabRanges[rank].first;
        }
        if (!attentionParallel && !sparseKv && kvCacheDataType == BFLOAT16 && FastllmCudaNaiveDSAMapsSupported() && full.headDim == 192 && full.valueDim == 128 &&
            std::max(1, full.kvHeads / (int)tpDevices.size()) == 1) {
            storage->hostMaps.resize((size_t)block_cnt * maxRows * FastllmNaiveDSAMapBytes);
            allocate(storage->cacheMaps, INT32, storage->hostMaps.size() / sizeof(int));
            storage->buffers.cacheMaps = (const unsigned char *)storage->cacheMaps.cudaData;
        }
        for (int i = 0; i < maxLocalRows; ++i) storage->buffers.sequences.emplace_back(new TargetWorkspace());
        auto &packed = storage->packedFeatures;
        if (localFeatures)
            allocate(packed, BFLOAT16, (rank == 0 ? rootFeatureRows : maxLocalRows) * stride * embed_dim * draftTargetLayers.size());
        for (auto &entry : serving->graphs) {
            auto r = std::make_unique<TPDecodeState::Rank>(storage);
            r->features.verifying = r->features.collectHidden = draftEnabled;
            const int rows = entry.second->rows;
            // Both feature layouts share stable storage across serial graph replays.
            const int localRequests = std::get<0>(entry.first) / attentionDP;
            if (localFeatures && useLocalFeatures(localRequests)) {
                r->features.packedOutput = &packed;
            } else if (draftEnabled && rank == 0) for (size_t i = 0; i < draftTargetLayers.size(); ++i) {
                const int layer = draftTargetLayers[i];
                auto &feature = r->features.hidden[layer];
                if (localFeatures) {
                    feature.FakeFrom(packed, i * rows * embed_dim * sizeof(uint16_t));
                } else {
                    auto &backing = storage->features[layer];
                    if (backing.dims.empty()) allocate(backing, BFLOAT16, storage->maxRows * embed_dim);
                    feature.FakeFrom(backing, 0);
                }
                feature.Resize({1, rows, embed_dim});
            }
            entry.second->ranks.push_back(std::move(r));
        }
    }
    // Private warmup backing: only the first few live rows are read. Descriptors
    // advertise graph capacities, while every kernel uses device live lengths.
    // Reuse it across layers; none of these token contents reaches a request.
    const int ranks = tpDevices.size();
    int maxWidth = 0;
    for (const auto &cfg : {full, sliding})
        maxWidth = std::max(maxWidth, std::max(1, cfg.kvHeads / attentionRanks) *
                           std::max(cfg.headDim, cfg.valueDim) + PackedIndexerWidth());
    std::vector<Data> backing(ranks), pageTables(ranks);
    for (int rank = 0; rank < ranks; ++rank) {
        FastllmCudaSetDevice(tpDevices[rank]);
        backing[rank].dataType = AuxiliaryKVType();
        backing[rank].Resize({maxLocalRows * 2, 256, maxWidth});
        backing[rank].ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false);
        backing[rank].Allocate(true);
        if (!tpPagedCaches.empty()) {
            pageTables[rank].dataType = INT32;
            pageTables[rank].Resize({(max_positions + GetPageLen() - 1) / GetPageLen()});
            pageTables[rank].ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false);
            pageTables[rank].Allocate(true);
        }
    }
    std::vector<std::pair<Data, Data>> roots;
    roots.reserve((size_t)maxRows * block_cnt);
    for (int row = 0; row < maxRows; ++row)
    for (int layer = 0; layer < block_cnt; ++layer) {
        roots.emplace_back(Data(LayerKVType(layer)), Data(LayerKVType(layer)));
        const auto &cfg = slidingLayers[layer] ? sliding : full;
        for (int part = 0; part < 2; ++part) {
            Data &root = part ? roots.back().second : roots.back().first;
            const int width = cfg.kvHeads * (part ? cfg.valueDim : cfg.headDim) +
                              (!part && !slidingLayers[layer] ? PackedIndexerWidth() : 0);
            root.kvCacheFp8Indexer = !HasSeparateIndexer() && !part && !slidingLayers[layer] && fp8IndexerCache;
            root.Resize({1, 2, width});
            root.expansionDims = {1, max_positions, width};
            root.multiDeviceData = true;
            root.dataDevice = DataDevice::CUDA;
            root.dataDeviceIds.clear();
            for (int rank = 0; rank < ranks; ++rank)
                if (!attentionParallel || rank / attentionRanks == row % attentionDP)
                    root.dataDeviceIds.push_back(tpDevices[rank]);
            for (int rank = 0; rank < ranks; ++rank) {
                if (attentionParallel && rank / attentionRanks != row % attentionDP) continue;
                const int localWidth = std::max(1, cfg.kvHeads / attentionRanks) * (part ? cfg.valueDim : cfg.headDim) +
                                       (!part ? LocalIndexerCacheWidth(layer, rank) : 0);
                auto *local = new Data(LayerKVType(layer));
                local->FakeFrom(backing[rank], ((size_t)(row / attentionDP) * 2 + part) *
                    256 * maxWidth * backing[rank].unitSize);
                local->Resize({1, 2, localWidth});
                local->expansionDims = {1, max_positions, localWidth};
                if (!slidingLayers[layer] && !tpPagedCaches.empty()) {
                    local->FakeFrom(pageTables[rank], 0);
                    local->dataType = LayerKVType(layer);
                    local->UpdateUnitSize();
                    local->isPagedKVCache = true;
                    local->pageLen = tpPagedCaches[rank][layer * 2 + part]->pageLen;
                    local->pagedKVCacheData = tpPagedCaches[rank][layer * 2 + part].get();
                }
                local->kvCacheFp8Indexer = root.kvCacheFp8Indexer && HasLocalIndexer(layer, rank);
                root.multiDeviceDatas[tpDevices[rank]] = local;
            }
        }
    }
    tpServingState = serving;
    const bool saveHistory = saveHistoryChat;
    saveHistoryChat = false;
    struct RestoreHistory { bool &value; bool saved; ~RestoreHistory() { value = saved; } } restoreHistory{saveHistoryChat, saveHistory};
    GenerationConfig config;
    config.top_k = 1;
    config.repeat_penalty = 1.0f;
    std::vector<std::pair<Data, Data>> empty;
    // Warm all shapes before capturing any: growing a shared buffer after the
    // first capture would invalidate addresses retained by earlier graphs.
    const int capturePass = adaptiveDraft ? 2 : 1;
    // The largest token graph and the largest request graph can be different.
    // Record warmed communication addresses again once both have grown their arenas.
    for (int pass = 0; pass <= capturePass; ++pass) {
        serving->capturing = pass == capturePass;
        // Visit large batches first, then widths and capacities in ascending order.
        for (int rows : batches)
        for (auto it = serving->graphs.lower_bound({rows, 0, 0});
             it != serving->graphs.end() && std::get<0>(it->first) == rows; ++it) {
            serving->verifyWidth = std::get<1>(it->first);
            const int stride = std::max(1, serving->verifyWidth);
            auto &state = *it->second;
            serving->prepareCapacity = state.capacity;
            for (auto &pair : roots) for (Data *root : {&pair.first, &pair.second}) {
                root->dims[1] = 2;
                for (auto &local : root->multiDeviceDatas) local.second->dims[1] = 2;
            }
            std::vector<std::pair<Data *, Data *>> pointers;
            for (int i = 0; i < rows * block_cnt; ++i)
                pointers.emplace_back(&roots[i].first, &roots[i].second);
            std::vector<int> lengths(rows, stride);
            std::vector<GenerationConfig> configs(rows, config);
            TargetBatch batch{pointers, configs, lengths, block_cnt};
            Data ids(FLOAT32, {1, state.rows}, std::vector<float>(state.rows, 1.f));
            std::vector<float> pos(state.rows);
            for (int i = 0; i < state.rows; ++i) pos[i] = 2 + i % stride;
            Data positions(FLOAT32, {1, state.rows}, pos);
            auto selection = SelectLogits(config);
            TargetCapture features;
            features.verifying = features.borrowOutputs = draftEnabled;
            ForwardTensorParallel(ids, positions, empty, config, draftEnabled ? &features : nullptr, &selection, &batch);
        }
    }
    serving->verifyWidth = baseWidth;
    serving->preparing = false;
    serving->sealed = true;
    serving->cacheEpoch = UINT64_MAX;
    serving->requests.clear();
    serving->cacheLengths.clear();
    serving->pageLengths.clear();
    serving->expectedLengths.clear();
    serving->capacityLimits.clear();
    size_t captured = 0;
    for (auto &entry : serving->graphs) {
        auto &state = *entry.second;
        state.active = false;
        if (state.captured && !state.disabled) ++captured;
    }
    AssertInFastLLM(!adaptiveDraft || captured == serving->graphs.size(),
        "Adaptive DSpark could not capture every requested verification graph.");
    if (captured && draftEnabled && block_cnt <= 64 && window == 128) {
        uint64_t slidingMask = 0;
        for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer]) slidingMask |= uint64_t(1) << layer;
        const int kvHeads = std::max(1, sliding.kvHeads / AttentionTPSize());
        const int bytes = AuxiliaryKVType() == FP8_E4M3 ? 1 : 2;
        const int kc = kvHeads * sliding.headDim * bytes, vc = kvHeads * sliding.valueDim * bytes;
        if (slidingMask && kc % 16 == 0 && vc % 16 == 0) {
            // The commit uses the verifier's fixed table and its now-dead input
            // arena. It needs a single kernel node; the device table carries all
            // request addresses, lengths, and accepted counts between launches.
            attentionParallel->runtime.Run([&](int rank, int) {
                auto &storage = *serving->graphs.begin()->second->ranks[rank]->storage;
                if (!storage.inputStorage.cudaData || !storage.buffers.cacheTable) return;
                for (int bucket : serving->batchBuckets) {
                    const int rows = bucket / attentionDP;
                    void *graph = nullptr, *exec = nullptr;
                    if (!FastllmCudaGraphBeginCapture()) break;
                    FastllmCudaNaiveCommitBoundSwa(storage.buffers.cacheTable, (const int *)storage.inputStorage.cudaData,
                        rows, block_cnt, slidingMask, storage.buffers.tableRows * (HasSeparateIndexer() ? 8 : 4), kc, vc);
                    bool ok = FastllmCudaGraphEndCapture(&graph) && FastllmCudaGraphInstantiate(graph, &exec);
                    FastllmCudaGraphDestroy(graph);
                    if (!ok) { FastllmCudaGraphExecDestroy(exec); break; }
                    storage.commitGraphs.emplace(rows, exec);
                }
            });
        }
    }
    if (captured && !attentionParallel) {
        FastllmCudaSetDevice(tpDevices.front());
        auto sampler = std::make_shared<CudaDecodeSampling>();
        if (sampler->Prepare(serving->samplingLogits, serving->batchBuckets)) {
            serving->sampling = sampler;
            // A peer load fuses token transfer with position advancement and
            // avoids a copy-engine round trip for a few bytes per request.
            std::vector<std::exception_ptr> errors(ranks);
            tpWorkers.Run(tpDevices, [&](int rank) {
                FastllmCudaSetDevice(tpDevices[rank]);
                auto &storage = *serving->graphs.begin()->second->ranks[rank]->storage;
                for (int rows : serving->batchBuckets) for (int slot = 0; slot < 2; ++slot) {
                    void *inputGraph = nullptr, *gatherGraph = nullptr, *emptyGatherGraph = nullptr;
                    if (!FastllmCudaGraphPrepareCaptureDevice() || !FastllmCudaGraphBeginCapture()) continue;
                    const float *tokens = sampler->DeviceTokens(slot);
                    // If direct peer loads are unavailable, retain CUDA's copy
                    // path. UVA cudaMemcpyAsync supports stream capture.
                    bool ok = peerAccess || FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        storage.inputStorage.cudaData, tokens, rows * sizeof(float));
                    ok = FastllmCudaAdvanceDecodeInput(storage.inputStorage.cudaData, storage.maxRows,
                        rows, peerAccess ? tokens : nullptr) && ok;
                    ok = FastllmCudaGraphEndCapture(&inputGraph) && ok;
                    if (ok && FastllmCudaGraphBeginCapture()) {
                        const auto range = tpVocabRanges[rank];
                        const size_t width = (range.second - range.first) * sizeof(float);
                        ok = FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
                            (float *)serving->samplingLogits.cudaData + range.first,
                            (size_t)serving->samplingLogits.dims.back() * sizeof(float),
                            storage.buffers.logits.cudaData, width, width, rows);
                        ok = FastllmCudaGraphEndCapture(&gatherGraph) && ok;
                    } else ok = false;
                    if (ok && FastllmCudaGraphBeginCapture()) {
                        if (!FastllmCudaGraphEndCapture(&emptyGatherGraph)) {
                            FastllmCudaGraphDestroy(emptyGatherGraph);
                            emptyGatherGraph = nullptr;
                        }
                    }
                    if (!emptyGatherGraph) {
                        FastllmCudaClearLastError();
                        FastllmCudaClearThreadError();
                    }
                    if (ok) for (auto &entry : serving->graphs) {
                        auto &state = *entry.second;
                        if (state.rows != rows || !state.captured || state.disabled) continue;
                        auto &r = *state.ranks[rank];
                        const void *children[]{inputGraph, r.graph,
                            r.directSamplingLogits && emptyGatherGraph ? emptyGatherGraph : gatherGraph};
                        void *graph = nullptr;
                        if (FastllmCudaGraphCompose(children, 3, &graph, &r.pipelineExec[slot]))
                            FastllmCudaGraphDestroy(graph);
                        else FastllmCudaClearLastError(); // Optional graph failure must not poison eager/replay.
                    }
                    if (inputGraph) FastllmCudaGraphDestroy(inputGraph);
                    if (gatherGraph) FastllmCudaGraphDestroy(gatherGraph);
                    if (emptyGatherGraph) FastllmCudaGraphDestroy(emptyGatherGraph);
                }
                FastllmCudaClearLastError(); // Also covers a final failed capture begin.
            }, errors);
            for (auto error : errors) if (error) std::rethrow_exception(error);
        }
    }
    bool dpPipelineReady = false;
    if (captured && attentionParallel && attentionParallel->samplingCapacity) {
        auto &dp = *attentionParallel;
        dp.sampling.resize(attentionDP);
        std::vector<int> buckets;
        for (int rows : serving->batchBuckets) buckets.push_back(rows / attentionDP);
        dp.runtime.Run([&](int rank, int) {
            if (dp.runtime.Layout().AttentionRank(rank) != 0) return;
            const int group = dp.runtime.Layout().AttentionOwner(rank);
            auto &logits = dp.samplingLogits[group];
            logits.Resize({dp.samplingCapacity, weight["lm_head.weight"].dims[0]});
            auto sampler = std::make_shared<CudaDecodeSampling>();
            const auto *inbox = dp.samplingShards.empty() ? nullptr :
                (const FastllmCudaTopKShard *)dp.samplingShards[rank].received.cudaData;
            if (sampler->Prepare(logits, buckets, 0, true, true, inbox, tpDevices.size()))
                dp.sampling[group] = std::move(sampler);
        });
        dpPipelineReady = std::all_of(dp.sampling.begin(), dp.sampling.end(),
            [](const auto &sampler) { return bool(sampler); });
        if (dpPipelineReady) dp.runtime.Run([&](int rank, int device) {
            auto &storage = *serving->graphs.begin()->second->ranks[rank]->storage;
            for (auto &table : storage.decodeTokenRows) {
                table.dataType = INT32; table.Resize({int(maxRows * sizeof(void *) / sizeof(int))});
                table.ToDevice(CUDA, {device}, false); table.Allocate(true);
            }
        });
        // Both token slots reuse the original model graph. Only their small
        // input pointer tables differ; no duplicate model graph is retained.
    }
    size_t pipelineShapes = 0;
    for (const auto &entry : serving->graphs) {
        const auto &state = *entry.second;
        bool ready = state.captured && !state.disabled;
        for (const auto &rank : state.ranks)
            ready = ready && (attentionParallel ? dpPipelineReady && rank->exec :
                rank->pipelineExec[0] && rank->pipelineExec[1]);
        pipelineShapes += ready;
    }
    serving->pipelineReady = pipelineShapes != 0;
    if (!draftEnabled) printf("[Naive decode pipeline] prepared %zu/%zu shapes across all TP ranks; unavailable shapes use ordinary decoding.\n",
           pipelineShapes, serving->graphs.size());
    printf("[Naive CUDA Graph] prepared %zu/%zu shapes, batch <= %d, shared Indexer scratch %.2f MiB/GPU. Serving only replays prepared shapes.\n",
        captured, serving->graphs.size(), maxRows, scoreElements * 4 / 1048576.0);
    fflush(stdout);
#endif
}

#ifdef USE_CUDA
struct NaiveN05FlashModel::TargetDecodePipeline : basellm::DecodePipeline {
    NaiveN05FlashModel &model;
    std::vector<std::pair<Data *, Data *>> caches;
    std::vector<GenerationConfig> configs;
    std::vector<int> lengths, handles;
    TargetBatch batch;
    Data ids, positions;
    std::shared_ptr<TPServingState> serving;
    std::vector<std::vector<int>> samplingRows;
    bool failedSubmission = false;
    TargetDecodePipeline(NaiveN05FlashModel &m, const std::vector<ResponseContext *> &contexts)
        : model(m), lengths(contexts.size(), 1), batch{caches, configs, lengths, m.block_cnt},
          ids(FLOAT32, {1, (int)contexts.size()}), positions(FLOAT32, {1, (int)contexts.size()}),
          serving(m.tpServingState) {
        ids.Allocate(); positions.Allocate();
        for (size_t row = 0; row < contexts.size(); ++row) {
            auto *c = contexts[row];
            configs.push_back(c->generationConfig);
            if (inference_trace::Enabled()) {
                for (const auto &entry : m.responseContextDict.dicts)
                    if (entry.second == c) { handles.push_back(entry.first); break; }
            }
            ((float *)ids.cpuData)[row] = (float)c->currentTokens[0];
            ((float *)positions.cpuData)[row] = (float)(c->intParams.at("promptLen") + c->intParams.at("index"));
            for (auto &pair : c->pastKeyValues) caches.emplace_back(&pair.first, &pair.second);
        }
    }
    ~TargetDecodePipeline() override { Drain(); }
    bool PrepareAttention(int inputSlot) {
        auto &dp = *model.attentionParallel;
        auto &plan = dp.servingPlan;
        if (!serving || !serving->sealed || serving->generation != FastllmGetNcclGeneration()) return false;
        std::shared_ptr<TPDecodeState> graph;
        bool boundary = false;
        if (inputSlot < 0) {
            // A new chain starts from the published CPU token for each live
            // request. Its graph and sampler rows need no previous batch plan.
            std::vector<int> counts;
            graph = model.SelectAttentionServingGraph(batch, counts, &samplingRows);
            if (!graph || batch.Size() > dp.samplingCapacity) return false;
            std::lock_guard<std::mutex> guard(model.tpRequestMutex);
            for (int row = 0; row < batch.Size(); ++row)
                if (!model.tpSamplingRequestIds.count(&batch.Key(row, 0))) return false;
        } else {
            // Device feedback uses the prior step's row mapping and positions.
            auto previous = plan.graph.lock();
            if (!plan.valid || !previous || plan.kvType != model.kvCacheDataType) return false;
            {
                std::lock_guard<std::mutex> guard(model.tpRequestMutex);
                if (!plan.Matches(batch, model.tpCacheEpoch.load(std::memory_order_relaxed),
                        model.tpRequestIds, batch.Size())) return false;
            }
            int longest = 0;
            boundary = !plan.CanAppend();
            for (const auto &request : plan.requests) {
                const int next = request.length + 1;
                if (next > model.max_positions) return false;
                longest = std::max(longest, next);
                boundary |= model.saveHistoryChat && next % GetPageLen() == 0;
            }
            graph = serving->FindGraph(previous->rows, longest);
            if (!graph || !graph->captured || graph->disabled) return false;
            boundary |= graph != previous;
        }
        for (const auto &rank : graph->ranks)
            if (!rank->exec || !rank->storage->decodeTokenRows[0].cudaData ||
                !rank->storage->decodeTokenRows[1].cudaData) return false;
        // Reservation/COW and SWA checkpoints may touch storage owned by the
        // prior submission. Keep its token ticket, but finish its GPU work
        // before rebinding. Forward still replays a prewarmed model graph and
        // records the checkpoint before another step can overwrite the ring.
        if (boundary && inputSlot >= 0)
            for (const auto &sampler : dp.sampling) if (sampler) sampler->Drain();
        if (inputSlot < 0) {
            for (int group = 0; group < model.attentionDP; ++group) {
                const bool constrained = std::any_of(samplingRows[group].begin(), samplingRows[group].end(),
                    [&](int row) { return bool(configs[row].tool_call_grammar); });
                if (!samplingRows[group].empty() &&
                    (!dp.sampling[group] || !dp.sampling[group]->Supports(samplingRows[group].size(), constrained))) return false;
            }
            std::vector<const float *> pointers[2];
            const int capacity = graph->ranks.front()->storage->maxRows;
            for (int slot = 0; slot < 2; ++slot) {
                pointers[slot].resize(capacity);
                for (int group = 0; group < model.attentionDP; ++group)
                    for (size_t row = 0; row < samplingRows[group].size(); ++row)
                        pointers[slot][samplingRows[group][row]] = dp.sampling[group]->DeviceTokens(slot) + row;
            }
            if (pointers[0] == serving->feedbackRows[0] && pointers[1] == serving->feedbackRows[1])
                return true;
            // Rebinding happens only at a drained chain boundary. Tables have
            // startup-owned addresses shared by all prepared model shapes.
            dp.runtime.Run([&](int rank, int) {
                for (int slot = 0; slot < 2; ++slot)
                    FastllmCudaCopyFromHostToDevice(graph->ranks[rank]->storage->decodeTokenRows[slot].cudaData,
                        pointers[slot].data(), capacity * sizeof(void *));
            });
            for (int slot = 0; slot < 2; ++slot) serving->feedbackRows[slot].swap(pointers[slot]);
        }
        return true;
    }
    bool Submit(int outputSlot, int inputSlot = -1) override {
        LogitsSelection selection;
        selection.cudaSampling = true;
        if (model.attentionParallel) {
            if (!PrepareAttention(inputSlot)) return false;
        } else {
            if (!serving || !serving->sealed || !serving->sampling ||
                !serving->sampling->Supports(batch.Size()) ||
                !model.CanReuseTensorParallelServingCache(&batch)) return false;
            std::vector<int *> cacheLengths;
            std::shared_ptr<TPDecodeState> candidate;
            if (!model.PrepareTensorParallelServingDecode(ids, selection, cacheLengths, &batch, false, &candidate)) return false;
            for (auto &rank : candidate->ranks)
                if (!rank->pipelineExec[0] || !rank->pipelineExec[1]) return false;
        }
        // All admission precedes the first CUDA submission. From here an error
        // is fatal to the request; replaying eager could duplicate a KV write.
        serving->pipelineInputSlot = inputSlot;
        serving->pipelineOutputSlot = outputSlot;
        struct Reset {
            TPServingState &s;
            ~Reset() { s.pipelineInputSlot = s.pipelineOutputSlot = -1; }
        } reset{*serving};
        std::unique_ptr<inference_trace::Step> step;
        std::unique_ptr<inference_trace::Forward> trace;
        if (inference_trace::Enabled()) {
            step.reset(new inference_trace::Step());
            step->submitted = true; step->phase = "decode";
            step->handles = handles; step->lengths = lengths;
            for (int row = 0; row < batch.Size(); ++row) step->contextBefore.push_back(batch.Key(row, 0).dims[1]);
            trace.reset(new inference_trace::Forward(*step, lengths, step->contextBefore));
        }
        std::vector<std::pair<Data, Data>> unused;
        failedSubmission = true;
        if (model.attentionParallel) {
            Data output;
            if (!model.ForwardAttentionParallelServing(ids, positions, unused, configs[0],
                    &selection, &batch, output)) {
                failedSubmission = false;
                return false;
            }
        } else {
            model.ForwardTensorParallel(ids, positions, unused, configs[0], nullptr, &selection, &batch);
        }
        failedSubmission = false;
        for (int row = 0; row < batch.Size(); ++row) ++((float *)positions.cpuData)[row];
        return true;
    }
    std::vector<int> Collect(int slot) override {
        if (!model.attentionParallel) return serving->sampling->Collect(slot);
        std::vector<int> tokens(batch.Size());
        for (int group = 0; group < model.attentionDP; ++group) {
            if (samplingRows[group].empty()) continue;
            auto local = model.attentionParallel->sampling[group]->Collect(slot);
            AssertInFastLLM(local.size() == samplingRows[group].size(), "DP sampling result shape changed");
            for (size_t row = 0; row < local.size(); ++row) tokens[samplingRows[group][row]] = local[row];
        }
        return tokens;
    }
    bool CanPreparePDReceive() const override {
        return model.attentionParallel && !model.sparseKv && !model.tpPagedCaches.empty();
    }
    bool WaitForRetiringRows(const std::vector<int> &rows) override {
        if (!model.attentionParallel) return false;
        auto &dp = *model.attentionParallel;
        auto graph = dp.servingPlan.graph.lock();
        if (!graph) return false;
        std::vector<char> retiring(batch.Size()), owners(model.attentionDP);
        for (int row : rows) retiring.at(row) = true;
        for (int owner = 0; owner < model.attentionDP; ++owner)
            for (int row : samplingRows[owner]) owners[owner] |= retiring[row];
        // gatherReady follows the model graph and its last KV access. From
        // this point sampling reads logits / grammar storage, never request KV.
        for (size_t rank = 0; rank < graph->ranks.size(); ++rank)
            if (owners[dp.runtime.Layout().AttentionOwner(rank)])
                FastllmCudaEventSynchronize(graph->ranks[rank]->storage->gatherReady);
        return true;
    }
    void Drain() override {
        if (failedSubmission) {
            for (int device : model.tpDevices) { FastllmCudaSetDevice(device); ForceDeviceSync(); }
            failedSubmission = false;
        }
        if (serving && serving->sampling) serving->sampling->Discard();
        if (model.attentionParallel)
            for (const auto &sampler : model.attentionParallel->sampling) if (sampler) sampler->Discard();
    }
};
#endif

bool NaiveN05FlashModel::SupportsDecodePipeline() const {
#ifdef USE_CUDA
    return GetFastllmEnv().cudaGraph && !draftEnabled && (attentionParallel || !saveHistoryChat) &&
        tpServingState && tpServingState->sealed && tpServingState->pipelineReady &&
        (attentionParallel ? attentionParallel->sampling.size() == (size_t)attentionDP &&
            std::all_of(attentionParallel->sampling.begin(), attentionParallel->sampling.end(),
                [](const auto &sampler) { return bool(sampler); }) : bool(tpServingState->sampling));
#else
    return false;
#endif
}

std::unique_ptr<basellm::DecodePipeline> NaiveN05FlashModel::CreateDecodePipeline(
        const std::vector<ResponseContext *> &contexts) {
#ifdef USE_CUDA
    if (!SupportsDecodePipeline() || contexts.empty() ||
        (!attentionParallel && !tpServingState->sampling->Supports(contexts.size()))) return nullptr;
    for (auto *c : contexts) {
        auto config = c->generationConfig;
        if (!attentionParallel && config.tool_call_grammar) return nullptr;
        if (config.tool_call_grammar)
            config.tool_call_token_mask = config.tool_call_grammar->Mask(config.tool_call_grammar_state);
        if (!SelectLogits(config).cudaSampling || (config.tool_call_token_mask && !config.tool_call_grammar) ||
            config.tool_call_name_constraint_enabled || config.tool_call_parameter_name_constraint_enabled ||
            !config.tool_call_allowed_token_ids.empty() || c->pastKeyValues.size() != (size_t)block_cnt ||
            !c->intParams.count("promptLen") || !c->intParams.count("index")) return nullptr;
    }
    return std::unique_ptr<DecodePipeline>(new TargetDecodePipeline(*this, contexts));
#else
    return nullptr;
#endif
}

void NaiveN05FlashModel::InvalidateTensorParallelCache(const Data *requestKey) {
    // A non-null key must be the owning request's first K root. Call before
    // changing its descriptors, including paths that may subsequently throw.
    if (requestKey) {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        auto request = tpRequestIds.find(requestKey);
        if (request != tpRequestIds.end()) {
            request->second = ++tpNextRequestId;
            return;
        }
    }
    tpCacheEpoch.fetch_add(1, std::memory_order_relaxed);
}

std::vector<unsigned char> NaiveN05FlashModel::ReusableTensorParallelServingRows(
        const TargetBatch *batch, bool checkCapacity) const {
    std::vector<unsigned char> valid(batch ? batch->Size() : 0, 0);
#ifdef USE_CUDA
    if (!tpServingState || tpServingState->preparing || !batch || !batch->Decode() ||
        !mainLoop || mainLoop->get_id() != std::this_thread::get_id()) return valid;
    const auto &s = *tpServingState;
    const size_t rows = batch->Size(), stride = (size_t)block_cnt * tpDevices.size() * 2;
    if (s.cacheEpoch != tpCacheEpoch.load(std::memory_order_relaxed) || s.requests.size() != rows ||
        s.requestIds.size() != rows || s.expectedLengths.size() != rows || s.capacityLimits.size() != rows ||
        s.cacheLengths.size() != rows * (stride + block_cnt * 2) || s.pageLengths.size() != rows * stride ||
        s.cachePointers.size() != rows * stride || s.pageTables.size() != rows * stride ||
        s.cacheCapacities.size() != rows * stride) return valid;
    std::lock_guard<std::mutex> guard(tpRequestMutex);
    for (size_t row = 0; row < rows; ++row) {
        const Data &root = batch->Key(row, 0);
        auto identity = tpRequestIds.find(&root);
        valid[row] = &root == s.requests[row] && identity != tpRequestIds.end() &&
            identity->second == s.requestIds[row] && root.dims.size() == 3 &&
            root.dims[1] == s.expectedLengths[row] &&
            (!checkCapacity || root.dims[1] < s.capacityLimits[row]);
    }
#endif
    return valid;
}

bool NaiveN05FlashModel::CanReuseTensorParallelServingCache(const TargetBatch *batch, bool checkCapacity) const {
#ifdef USE_CUDA
    // Only the owned scheduler promises that descriptors cannot be mutated
    // behind this plan. Direct Forward callers always validate every tensor.
    if (!tpServingState || tpServingState->preparing || !batch || !batch->Decode() ||
        !mainLoop || mainLoop->get_id() != std::this_thread::get_id()) return false;
    const auto &s = *tpServingState;
    if (s.cacheEpoch != tpCacheEpoch.load(std::memory_order_relaxed) ||
        s.requests.size() != (size_t)batch->Size() ||
        s.requestIds.size() != s.requests.size()) return false;
    std::lock_guard<std::mutex> guard(tpRequestMutex);
    for (int row = 0; row < batch->Size(); ++row) {
        const Data &root = batch->Key(row, 0);
        auto identity = tpRequestIds.find(&root);
        if (&root != s.requests[row] || root.dims.size() != 3 ||
            identity == tpRequestIds.end() || identity->second != s.requestIds[row] ||
            root.dims[1] != s.expectedLengths[row] ||
            (checkCapacity && root.dims[1] >= s.capacityLimits[row])) return false;
    }
    return true;
#else
    return false;
#endif
}

void NaiveN05FlashModel::ReorderTensorParallelServingCache(const TargetBatch *batch) {
#ifdef USE_CUDA
    if (!tpServingState || tpServingState->preparing || !batch || !batch->Decode() ||
        !mainLoop || mainLoop->get_id() != std::this_thread::get_id()) return;
    auto &s = *tpServingState;
    const size_t rows = batch->Size(), oldRows = s.requests.size();
    if (!rows || !oldRows || s.cacheEpoch != tpCacheEpoch.load(std::memory_order_relaxed) ||
        s.requestIds.size() != oldRows) return;
    bool sameOrder = rows == oldRows;
    for (size_t row = 0; sameOrder && row < rows; ++row)
        sameOrder = &batch->Key(row, 0) == s.requests[row];
    if (sameOrder && CanReuseTensorParallelServingCache(batch, false)) return;
    const size_t stride = (size_t)block_cnt * tpDevices.size() * 2;
    const size_t rootStride = (size_t)block_cnt * 2;
    if (s.cacheLengths.size() != oldRows * (stride + rootStride) ||
        s.pageLengths.size() != oldRows * stride || s.cachePointers.size() != oldRows * stride ||
        s.pageTables.size() != oldRows * stride || s.cacheCapacities.size() != oldRows * stride) return;
    // Repeated preparation before publishing the table must retain its original
    // row mapping. Dirty request identities are checked again during validation.
    if (sameOrder && s.bindingsDirty) return;
    std::unordered_map<const Data *, size_t> positions;
    for (size_t row = 0; row < oldRows; ++row) positions.emplace(s.requests[row], row);
    std::vector<size_t> order;
    order.reserve(rows);
    {
        std::lock_guard<std::mutex> guard(tpRequestMutex);
        for (size_t row = 0; row < rows; ++row) {
            const Data &root = batch->Key(row, 0);
            auto previous = positions.find(&root);
            auto identity = tpRequestIds.find(&root);
            const bool retained = previous != positions.end() && identity != tpRequestIds.end() &&
                identity->second == s.requestIds[previous->second] && root.dims.size() == 3 &&
                root.dims[1] == s.expectedLengths[previous->second];
            order.push_back(retained ? previous->second : SIZE_MAX);
            if (previous != positions.end()) positions.erase(previous);
        }
    }
    // Copy descriptors only; never dereference pointers belonging to departed
    // requests. The retained identities were checked above, including ABA reuse.
    const bool compact = std::find(order.begin(), order.end(), SIZE_MAX) == order.end() &&
                         std::is_sorted(order.begin(), order.end());
    // Graph variants share one table per rank. A monotone subset can compact
    // its already validated rows directly, including sparse-indexer bindings.
    // Do not compose with an earlier, still-unpublished table permutation.
    if (!s.bindingsDirty) {
        s.bindingOrder = order;
        s.boundRowsBeforeCompaction = oldRows;
    } else {
        s.bindingOrder.clear();
    }
    auto reorder = [&](auto &values, size_t width) {
        if (compact) {
            // Stable scheduler order: survivors only move towards the front.
            for (size_t row = 0; row < rows; ++row) if (order[row] != row)
                std::copy_n(values.begin() + order[row] * width, width, values.begin() + row * width);
            values.resize(rows * width);
        } else {
            auto old = std::move(values);
            values.assign(rows * width, {});
            for (size_t row = 0; row < rows; ++row)
                if (order[row] != SIZE_MAX)
                    std::copy_n(old.begin() + order[row] * width, width, values.begin() + row * width);
        }
    };
    if (compact) {
        for (size_t row = 0; row < rows; ++row) if (order[row] != row)
            std::copy_n(s.cacheLengths.begin() + order[row] * stride, stride, s.cacheLengths.begin() + row * stride);
        for (size_t row = 0; row < rows; ++row)
            std::copy_n(s.cacheLengths.begin() + oldRows * stride + order[row] * rootStride, rootStride,
                        s.cacheLengths.begin() + rows * stride + row * rootStride);
        s.cacheLengths.resize(rows * (stride + rootStride));
    } else {
        auto lengths = std::move(s.cacheLengths);
        s.cacheLengths.assign(rows * (stride + rootStride), nullptr);
        for (size_t row = 0; row < rows; ++row) {
            if (order[row] == SIZE_MAX) continue;
            std::copy_n(lengths.begin() + order[row] * stride, stride, s.cacheLengths.begin() + row * stride);
            std::copy_n(lengths.begin() + oldRows * stride + order[row] * rootStride, rootStride,
                        s.cacheLengths.begin() + rows * stride + row * rootStride);
        }
    }
    reorder(s.requests, 1); reorder(s.requestIds, 1);
    reorder(s.expectedLengths, 1); reorder(s.capacityLimits, 1);
    reorder(s.pageLengths, stride); reorder(s.cachePointers, stride);
    reorder(s.pageTables, stride); reorder(s.cacheCapacities, stride);
    for (size_t row = 0; row < rows; ++row) s.requests[row] = &batch->Key(row, 0);
    s.bindingsDirty = true;
#endif
}

#ifdef USE_CUDA
bool NaiveN05FlashModel::PrepareTensorParallelServingDecode(const Data &inputIds,
        const LogitsSelection &selection, std::vector<int *> &cacheLengths,
        const TargetBatch *batch, bool collectHidden, std::shared_ptr<TPDecodeState> *preview) {
    auto &serving = *tpServingState;
    if (dataType != BFLOAT16 || kvCacheDataType != serving.kvType || moeAtype != serving.moeType ||
        !GetCudaEmbedding() || GetLowMemMode() || serving.generation != FastllmGetNcclGeneration()) {
        // These changes may replace captured weights/communication resources.
        // Do not revive old graphs if the setting is subsequently switched back.
        serving.sealed = false;
        return false;
    }
    if (!batch || !batch->Decode() || !GetFastllmEnv().cudaGraph || isIntermediateChunkedPrefill ||
        inputIds.dataType != FLOAT32 || inputIds.dims != std::vector<int>({1, batch->Size()}) ||
        collectHidden) return false;
    const int rows = batch->Size(), ranks = tpDevices.size();
    int minCapacity = serving.prepareCapacity;
    if (!serving.preparing) {
        if (maxBatch > 0 && rows > maxBatch) return false;
        int shortest = INT_MAX, longest = 0;
        for (int row = 0; row < rows; ++row) {
            const Data &key = batch->Key(row, 0);
            if (key.dims.size() != 3) return false;
            const int length = key.dims[1] + 1;
            if (length <= 1 || length > max_positions) return false;
            shortest = std::min(shortest, length);
            longest = std::max(longest, length);
        }
        // Both dense graphs mask KV by each row's live length. A mixed batch
        // can use the larger dense graph; sparse Indexer selection changes at K.
        if (shortest <= indexTopK && longest >= indexTopK) return false;
        // Ordinary sparse decode starts at the 4096-token graph.
        minCapacity = longest > indexTopK ? std::max(longest, 4096) : longest;
    }
    const auto shape = DecodeGraphBatch::Select(rows, serving.batchBuckets);
    if (!shape) return false;
    auto state = serving.FindGraph(shape.graphRows, minCapacity);
    if (!state || state->disabled || (!serving.preparing && (!serving.sealed || !state->captured))) return false;
    // Optional greedy composition may fail independently of the logits graph.
    // Agree on fallback before any rank updates inputs or writes a KV entry.
    if (!attentionParallel && !serving.preparing && selection.count &&
        std::any_of(state->ranks.begin(), state->ranks.end(),
            [](const auto &rank) { return !rank->selectionExec; })) return false;
    // Pipelined admission must not advance expectedLengths or rewrite a KV
    // binding before the actual forward. Otherwise its second validation sees
    // a spurious cache miss and can rebuild buffers still used by the prior step.
    if (preview) { *preview = state; return true; }
    const int capacity = state->capacity;
    const size_t slots = (size_t)rows * block_cnt * ranks * 2;
    const bool reuse = CanReuseTensorParallelServingCache(batch);
    const uint64_t epoch = tpCacheEpoch.load(std::memory_order_relaxed);
    if (reuse) cacheLengths = serving.cacheLengths;
    else {
        auto retained = ReusableTensorParallelServingRows(batch);
        const bool partial = std::find(retained.begin(), retained.end(), 1) != retained.end();
        if (!partial) serving.bindingOrder.clear();
        else if (!serving.bindingOrder.empty())
            for (int row = 0; row < rows; ++row)
                if (!retained[row]) serving.bindingOrder[row] = SIZE_MAX;
        cacheLengths.resize(slots + (size_t)rows * block_cnt * 2);
        auto &pointers = serving.cachePointers;
        auto &pageTables = serving.pageTables;
        auto &pageLengths = serving.pageLengths;
        auto &capacities = serving.cacheCapacities;
        auto &limits = serving.capacityLimits;
        std::vector<int> valid(rows, 1);
        if (partial) cacheLengths = serving.cacheLengths;
        else {
            pointers.resize(slots); pageTables.resize(slots);
            pageLengths.resize(slots); capacities.resize(slots);
            limits.assign(rows, INT_MAX);
            serving.requestIds.assign(rows, 0);
        }
        // Dirty rows are never reusable until every validation succeeds. This
        // lets workers update disjoint rows in place without copying the whole
        // retained plan; an allocation/validation failure cannot publish it.
        for (int row = 0; row < rows; ++row)
            if (!retained[row]) serving.requestIds[row] = 0;
        ForSequenceRanges(tpWorkers, tpDevices, rows, true, [&](int begin, int end) {
            for (int row = begin; row < end; ++row) {
                if (retained[row]) continue;
                limits[row] = INT_MAX;
                const int next = batch->Key(row, 0).dims[1] + 1;
                auto validate = [&]() {
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        const auto &cfg = slidingLayers[layer] ? sliding : full;
                        const int required = slidingLayers[layer] ? std::min(next, window) : next;
                        for (int part = 0; part < 2; ++part) {
                            Data &root = part ? batch->Value(row, layer) : batch->Key(row, layer);
                            const int width = cfg.kvHeads * (part ? cfg.valueDim : cfg.headDim) +
                                (!part && !slidingLayers[layer] ? PackedIndexerWidth() : 0);
                            if (!root.multiDeviceData || root.dataDevice != DataDevice::CUDA ||
                                !FastllmNaiveCanResizeKVLength(root, required, width)) return false;
                            auto it = root.multiDeviceDatas.begin();
                            for (int rank = 0; rank < ranks; ++rank) {
                                if (it == root.multiDeviceDatas.end() || it->first != tpDevices[rank])
                                    it = root.multiDeviceDatas.find(tpDevices[rank]);
                                if (it == root.multiDeviceDatas.end() || !it->second) return false;
                                Data &local = *it->second;
                                const int localWidth = std::max(1, cfg.kvHeads / ranks) *
                                    (part ? cfg.valueDim : cfg.headDim) + (!part ? LocalIndexerCacheWidth(layer, rank) : 0);
                                if (!local.cudaData || local.dataDevice != DataDevice::CUDA ||
                                    (uintptr_t)local.cudaData % 16 != 0 || local.strides.size() != 3 ||
                                    local.strides[1] != localWidth || local.strides[2] != 1 ||
                                    !FastllmNaiveCanResizeKVLength(local, required, localWidth)) return false;
                                const size_t slot = ((size_t)row * block_cnt + layer) * ranks * 2 + rank * 2 + part;
                                pointers[slot] = local.isPagedKVCache ? local.pagedKVCacheData->cudaData : local.cudaData;
                                pageTables[slot] = local.isPagedKVCache ? local.cudaData : nullptr;
                                pageLengths[slot] = local.isPagedKVCache ? &local.lastPageLen : nullptr;
                                capacities[slot] = local.isPagedKVCache
                                    ? local.pagedKVCacheData->maxPages * local.pageLen : local.expansionDims[1];
                                const int available = local.isPagedKVCache && !serving.preparing
                                    ? (int)local.pageIndex.size() * local.pageLen : local.expansionDims[1];
                                if (available < required) return false;
                                if (!slidingLayers[layer] || available < window)
                                    limits[row] = std::min(limits[row], available);
                                cacheLengths[slot] = &local.dims[1];
                                ++it;
                            }
                            cacheLengths[slots + ((size_t)row * block_cnt + layer) * 2 + part] = &root.dims[1];
                        }
                    }
                    return true;
                };
                valid[row] = validate();
            }
        });
        if (std::find(valid.begin(), valid.end(), 0) != valid.end()) { cacheLengths.clear(); return false; }
        serving.cacheLengths = cacheLengths;
        serving.cacheEpoch = epoch;
        serving.requests.resize(rows);
        serving.requestIds.assign(rows, 0);
        {
            std::lock_guard<std::mutex> guard(tpRequestMutex);
            for (int row = 0; row < rows; ++row) {
                serving.requests[row] = &batch->Key(row, 0);
                auto identity = tpRequestIds.find(serving.requests[row]);
                if (identity != tpRequestIds.end()) serving.requestIds[row] = identity->second;
            }
        }
        serving.bindingsDirty = true;
    }
    if (serving.bindingsDirty) {
        const auto &pointers = serving.cachePointers;
        const auto &pageTables = serving.pageTables;
        const auto &capacities = serving.cacheCapacities;
        // The table belongs to the shared workspace, not an individual graph. It
        // must be rebound even when returning to a previously used graph variant.
        for (int rank = 0; rank < ranks; ++rank) {
            auto &storage = *state->ranks[rank]->storage;
            const bool partialBindings = !serving.bindingOrder.empty() &&
                (storage.hostMaps.empty() || (!tpPagedCaches.empty() && !serving.preparing));
            if (partialBindings) {
                // Merge adjacent source rows into memmove spans. A one-row
                // departure normally needs a single move per layer, rather
                // than reinterpreting every request/layer/K/V descriptor.
                const bool compact =
                    std::find(serving.bindingOrder.begin(), serving.bindingOrder.end(), SIZE_MAX) == serving.bindingOrder.end() &&
                    std::is_sorted(serving.bindingOrder.begin(), serving.bindingOrder.end());
                std::vector<void *> oldTable;
                for (int layer = 0; layer < block_cnt; ++layer) {
                    const size_t width = HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4;
                    auto *table = storage.hostCache.data() +
                        (size_t)layer * storage.maxRows * (HasSeparateIndexer() ? 8 : 4);
                    if (!compact) {
                        // Insertion/permutation can move rows backwards as well
                        // as forwards. Copy validated bindings before overwriting.
                        oldTable.assign(table, table + serving.boundRowsBeforeCompaction * width);
                        for (int row = 0; row < rows; ++row) {
                            const size_t from = serving.bindingOrder[row];
                            if (from == SIZE_MAX) std::fill_n(table + row * width, width, nullptr);
                            else std::copy_n(oldTable.data() + from * width, width, table + row * width);
                        }
                        std::fill(table + (size_t)rows * width, table + storage.maxRows * width, nullptr);
                        continue;
                    }
                    for (size_t begin = 0, end; begin < (size_t)rows; begin = end) {
                        end = begin + 1;
                        while (end < (size_t)rows &&
                               serving.bindingOrder[end] == serving.bindingOrder[begin] + end - begin) ++end;
                        if (serving.bindingOrder[begin] != begin)
                            std::memmove(table + begin * width, table + serving.bindingOrder[begin] * width,
                                         (end - begin) * width * sizeof(void *));
                    }
                    std::fill(table + (size_t)rows * width,
                              table + serving.boundRowsBeforeCompaction * width, nullptr);
                }
                storage.cacheDirty = true; ++storage.bindingGeneration;
                if (compact) continue; // Paged tensor maps describe the unchanged pool.
            }
            // Never retain bindings to requests that left the batch. Inactive
            // device lengths prevent kernels from dereferencing these slots.
            for (int layer = 0; layer < block_cnt; ++layer)
            for (int row = rows; row < storage.maxRows; ++row)
            for (int part = 0; part < (HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4); ++part) {
                auto &pointer = storage.hostCache[(size_t)layer * storage.maxRows * (HasSeparateIndexer() ? 8 : 4) +
                    row * (HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4) + part];
                if (pointer) { pointer = nullptr; storage.cacheDirty = true; ++storage.bindingGeneration; }
            }
            for (int layer = 0; layer < block_cnt; ++layer)
            for (int row = 0; row < rows; ++row) if (!partialBindings || serving.bindingOrder[row] == SIZE_MAX)
            for (int part = 0; part < 2; ++part) {
                const size_t src = ((size_t)row * block_cnt + layer) * ranks * 2 + rank * 2 + part;
                const size_t dst = (size_t)layer * storage.maxRows * (HasSeparateIndexer() ? 8 : 4) +
                    row * (HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4) + part;
                if (storage.hostCache[dst] != pointers[src]) {
                    storage.hostCache[dst] = pointers[src];
                    storage.cacheDirty = true; ++storage.bindingGeneration;
                }
                if (storage.hostCache[dst + 2] != pageTables[src]) {
                    storage.hostCache[dst + 2] = pageTables[src];
                    storage.cacheDirty = true; ++storage.bindingGeneration;
                }
                if (HasSeparateIndexer() && !part && !slidingLayers[layer] && HasLocalIndexer(layer, rank)) {
                    void *index = IndexerStorage(layer, rank).cudaData;
                    for (auto binding : {std::make_pair(dst + 4, index), std::make_pair(dst + 6, pageTables[src])}) {
                        if (storage.hostCache[binding.first] != binding.second) {
                            storage.hostCache[binding.first] = binding.second;
                            storage.cacheDirty = true; ++storage.bindingGeneration;
                        }
                    }
                }
            }
            // Paged maps describe the immutable physical pool, independent
            // of request order, page lists or live lengths.
            if (storage.hostMaps.empty() || (!tpPagedCaches.empty() && !serving.preparing)) continue;
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (slidingLayers[layer]) continue;
                for (int row = 0; row < rows; ++row) {
                    const size_t slot = ((size_t)row * block_cnt + layer) * ranks * 2 + rank * 2;
                    const int stride = std::max(1, full.kvHeads / ranks) * full.headDim + LocalIndexerCacheWidth(layer, rank);
                    if (!FastllmCudaNaiveEncodeDSAMaps(storage.hostMaps.data() +
                            ((size_t)layer * storage.maxRows + row) * FastllmNaiveDSAMapBytes,
                            pointers[slot], pointers[slot + 1],
                            (pageTables[slot] ? std::min(capacities[slot], capacities[slot + 1]) :
                             std::min(2048, std::min(capacities[slot], capacities[slot + 1]))), stride)) {
                        cacheLengths.clear(); return false;
                    }
                }
            }
            storage.mapsDirty = true; ++storage.bindingGeneration;
        }
        serving.bindingsDirty = false;
        serving.bindingOrder.clear();
    }
    serving.expectedLengths.resize(rows);
    for (int row = 0; row < rows; ++row) serving.expectedLengths[row] = batch->Key(row, 0).dims[1] + 1;
    if (serving.preparing) for (int rank = 0; rank < ranks; ++rank) {
        auto &storage = *state->ranks[rank]->storage;
        auto &buf = storage.buffers;
        buf.capacity = capacity;
        if (indexerContextSharding) {
            buf.indexContextExchange.FakeFrom(storage.indexExchange, 0);
            buf.indexContextExchange.Resize({rows * (int)tpDevices.size() * indexTopK * 2});
        }
        if (capacity > 2048) {
            // Decode Indexer CP reuses the score arena after packing local
            // candidates; graph variants keep the same allocation/address.
            buf.decode.indexScores.FakeFrom(storage.indexScores, 0);
            buf.decode.indexScores.Resize({rows * capacity});
        }
        for (int row = 0; row < rows; ++row) {
            auto &part = *buf.sequences[row];
            part.capacity = capacity;
            if (capacity > 2048) {
                part.decode.indexScores.FakeFrom(storage.indexScores, (size_t)row * capacity * sizeof(int));
                part.decode.indexScores.Resize({capacity});
            }
        }
    }
    tpDecodeState = state;
    return state->active = true;
}
#endif

#ifdef USE_CUDA
void NaiveN05FlashModel::TPDecodeState::ClearGraphs() {
    verificationBindings.valid = false;
    for (size_t rank = 0; rank < ranks.size(); ++rank) {
        FastllmCudaSetDevice(devices[rank]);
        ranks[rank]->draftVerification.reset();
        ranks[rank]->draftFused = nullptr; ranks[rank]->draftHidden = nullptr;
        for (auto &exec : ranks[rank]->pipelineExec) { FastllmCudaGraphExecDestroy(exec); exec = nullptr; }
        FastllmCudaGraphExecDestroy(ranks[rank]->selectionExec);
        FastllmCudaGraphDestroy(ranks[rank]->selectionGraph);
        ranks[rank]->selectionExec = ranks[rank]->selectionGraph = nullptr;
        FastllmCudaGraphExecDestroy(ranks[rank]->exec);
        FastllmCudaGraphDestroy(ranks[rank]->graph);
        ranks[rank]->exec = ranks[rank]->graph = nullptr;
        ranks[rank]->ok = true;
        ranks[rank]->directSamplingLogits = false;
        ranks[rank]->replicatedLmHead = false;
    }
    FastllmCudaGraphMemoryPoolRelease(reservedPointers);
    reservedPointers.clear();
    warmed = captured = disabled = active = preparedEager = replicatedLmHead = false;
}

NaiveN05FlashModel::TPDecodeState::~TPDecodeState() { ClearGraphs(); }

bool NaiveN05FlashModel::PrepareTensorParallelDecode(const Data &inputIds,
        std::vector<std::pair<Data, Data>> &kv, bool verifying, const LogitsSelection &selection,
        std::vector<int *> &cacheLengths, const TargetBatch *batch, bool collectHidden, bool reuseOnly) {
    // Prefill has its own scratch. Keep decode and registered communication
    // buffers alive across requests, but only replay after validating all KV
    // addresses/capacities and the collective generation below.
    if (tpDecodeState) tpDecodeState->active = false;
    if (tpServingState && attentionParallel &&
        (attentionParallel->servingPadded || (!tpServingState->verifyWidth && !verifying)))
        return PrepareAttentionParallelServingDecode(batch);
    if (tpServingState && !tpServingState->verifyWidth && !verifying)
        return PrepareTensorParallelServingDecode(inputIds, selection, cacheLengths, batch, collectHidden);
    // Target-only serving is replay-only, including callers that skipped
    // WarmUp or whose device/layout was rejected at startup. Never construct
    // a lazy per-request graph as a fallback for a missing prepared shape.
    if (!draftEnabled || (!preparingGraphs && (!verifying || !batch || !tpDecodeState || !tpDecodeState->captured))) return false;
    if (inputIds.dims.size() != 2) return false;
    const int rows = verifying ? inputIds.dims[1] : batch ? batch->Size() : 1;
    // The verification kernels accept every block length up to eight, including
    // shortened rounds near an output limit. Key the graph by its actual shape.
    if (verifying && !batch && (rows < 1 || rows > 8)) return false;
    const int maxBatchRows = (tpEp8MegaState || (tpExperts && tpExperts->AllowsLargeBatch())) ? (maxBatch > 0 ? maxBatch : 512) : 8;
    if (batch && ((!verifying && !batch->Decode()) || batch->Size() > maxBatchRows)) return false;
    const std::vector<int> sequenceRows = batch ? batch->lengths : std::vector<int>{rows};
    if (verifying && std::any_of(sequenceRows.begin(), sequenceRows.end(),
            [](int count) { return count < 1 || count > 8; })) return false;
    auto key = [&](int sequence, int layer) -> Data & { return batch ? batch->Key(sequence, layer) : kv[layer].first; };
    auto value = [&](int sequence, int layer) -> Data & { return batch ? batch->Value(sequence, layer) : kv[layer].second; };
    if (!GetFastllmEnv().cudaGraph || inputIds.dims != std::vector<int>({1, rows}) ||
        inputIds.dataType != FLOAT32 || isIntermediateChunkedPrefill ||
        !GetCudaEmbedding() || GetLowMemMode() || dataType != BFLOAT16 ||
        !FastllmNaiveAttentionKVType(kvCacheDataType) || (moeAtype != BFLOAT16 && moeAtype != FLOAT16) ||
        indexHeads != 16 || indexDim != 128 || indexTopK != 2048 ||
        window < 2 || window > 128 || key(0, 0).dims.size() != 3)
        return false;
    std::vector<int> regions, sequenceCapacities;
    const int sequences = batch ? batch->Size() : 1;
    // A verification batch already supplies each query's causal length to the
    // indexer/attention kernels. Share its capacity bucket: independent
    // requests crossing 256/2048 must not rebuild the whole graph each time.
    const bool sharedVerifyRegion = verifying && batch;
    int batchLength = 0;
    if (sharedVerifyRegion) for (int sequence = 0; sequence < sequences; ++sequence) {
        if (key(sequence, 0).dims.size() != 3) return false;
        batchLength = std::max(batchLength, key(sequence, 0).dims[1] + sequenceRows[sequence]);
    }
    for (int sequence = 0; sequence < sequences; ++sequence) {
        if (key(sequence, 0).dims.size() != 3) return false;
        const int firstLength = key(sequence, 0).dims[1] + 1;
        const int nextLength = firstLength + sequenceRows[sequence] - 1;
        if (firstLength <= 1 || nextLength > max_positions ||
            (!sharedVerifyRegion && ((firstLength <= indexTopK && nextLength >= indexTopK) ||
                (verifying && firstLength <= 256 && nextLength > 256)))) return false;
        const int bound = preparingGraphs && draftPrepareCapacity > 0 ? draftPrepareCapacity : sharedVerifyRegion ? batchLength : nextLength;
        const int region = !sharedVerifyRegion && bound <= 256 ? 0 : bound < indexTopK ? 1 : 2;
        regions.push_back(region);
        sequenceCapacities.push_back(region == 0 ? 256 : region == 1 ? indexTopK - 1 :
            (int)std::min<int64_t>(max_positions, ((int64_t)bound + 4095) / 4096 * 4096));
    }
    const int ranks = tpDevices.size();
    // Retain the existing FlashInfer path on larger shards until a graph-safe
    // dynamic-length equivalent is available.
    if (ranks > 1 && sliding.heads / ranks >= 64 && sliding.heads / sliding.kvHeads == 8 &&
        window == 128 && sliding.headDim == 192 && sliding.valueDim == 128)
        return false;
    bool dynamicCache = !attentionParallel && verifying && batch && tpSwaRingCache &&
        window == 128 && sliding.headDim == 192 && sliding.valueDim == 128 &&
        full.headDim <= 256 && (full.valueDim == 128 || full.valueDim == 256);
    const size_t slots = (size_t)sequences * block_cnt * ranks * 2;
    auto cacheBinding = [&](int layer, int sequence, int part) -> size_t {
        return (size_t)layer * sequences * (HasSeparateIndexer() ? 8 : 4) +
            sequence * (HasSeparateIndexer() && !slidingLayers[layer] ? 8 : 4) + part;
    };
    auto bindCache = [&](TPDecodeState &state) {
        if (!state.dynamicCache) return;
        // Context sharding and KVMem create separate Indexer storage after the first warmup.
        // Reserve the final table layout up front so captured device pointers stay valid.
        const int slotsPerRow = (HasSeparateIndexer() || indexerContextSharding || kvMemConfig.enabled) ? 8 : 4;
        const size_t count = size_t(block_cnt) * std::max(sequences, maxBatch > 0 ? maxBatch : 512) * slotsPerRow;
        for (int rank = 0; rank < ranks; ++rank) {
            auto &storage = *state.ranks[rank]->storage;
            FastllmCudaSetDevice(tpDevices[rank]);
            if (storage.hostCache.empty()) {
                storage.hostCache.resize(count, nullptr);
                storage.cacheTable.dataType = INT32;
                storage.cacheTable.Resize({(int)(count * sizeof(void *) / sizeof(int))});
                storage.cacheTable.ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false);
                storage.cacheTable.Allocate(false);
                storage.buffers.cacheTable = (const void *const *)storage.cacheTable.cudaData;
            }
            storage.buffers.tableRows = sequences;
            for (int layer = 0; layer < block_cnt; ++layer)
            for (int sequence = 0; sequence < sequences; ++sequence)
            for (int part = 0; part < 2; ++part) {
                const auto &local = *(part ? value(sequence, layer) : key(sequence, layer)).multiDeviceDatas.at(tpDevices[rank]);
                const size_t slot = cacheBinding(layer, sequence, part);
                void *pointer = local.isPagedKVCache ? local.pagedKVCacheData->cudaData : local.cudaData;
                void *pages = local.isPagedKVCache ? local.cudaData : nullptr;
                if (storage.hostCache[slot] != pointer || storage.hostCache[slot + 2] != pages) {
                    storage.hostCache[slot] = pointer;
                    storage.hostCache[slot + 2] = pages;
                    storage.cacheDirty = true; ++storage.bindingGeneration;
                }
                if (HasSeparateIndexer() && !part && !slidingLayers[layer] && HasLocalIndexer(layer, rank)) {
                    for (auto binding : {std::make_pair(slot + 4, IndexerStorage(layer, rank).cudaData),
                                         std::make_pair(slot + 6, pages)})
                        if (storage.hostCache[binding.first] != binding.second) {
                            storage.hostCache[binding.first] = binding.second; storage.cacheDirty = true; ++storage.bindingGeneration;
                        }
                }
            }
        }
    };
    // A captured graph only needs an equality check against its existing
    // descriptors. Owned serving requests may reuse validated bindings while
    // request identities, table generations and capacities remain unchanged.
    // External callers still validate every descriptor, including replacement
    // at the same root address. Any mismatch uses the full preparation below.
    const uint64_t generation = FastllmGetNcclGeneration();
    if ((!attentionParallel || !reuseOnly) && tpDecodeState && tpDecodeState->dynamicCache == dynamicCache &&
        tpDecodeState->captured && !tpDecodeState->disabled &&
        tpDecodeState->rows == rows && tpDecodeState->sequenceRows == sequenceRows &&
        tpDecodeState->verifying == verifying &&
        tpDecodeState->collectHidden == collectHidden &&
        tpDecodeState->selection.greedy == selection.greedy &&
        tpDecodeState->selection.count == selection.count &&
        tpDecodeState->selection.invTemperature == selection.invTemperature &&
        tpDecodeState->sequenceRegions == regions && tpDecodeState->ncclGeneration == generation &&
        tpDecodeState->cachePointers.size() == slots && tpDecodeState->cacheCapacities.size() == slots &&
        tpDecodeState->cacheLayouts.size() == slots * 4) {
        auto &state = *tpDecodeState;
        // The DP scheduler already checked live request identities after page
        // reservation. With unchanged descriptors, only the sequence capacity
        // boundary remains dynamic. Direct forwards retain the full scan below.
        // DP commits metadata itself and does not consume cacheLengths.
        if (attentionParallel && attentionParallel->reuseBindings &&
            attentionParallel->plan.graph.lock() == tpDecodeState &&
            state.sequenceCapacities.size() == (size_t)sequences) {
            bool fits = true;
            for (int sequence = 0; sequence < sequences; ++sequence)
                fits = fits && key(sequence, 0).dims[1] + sequenceRows[sequence] <=
                    state.sequenceCapacities[sequence];
            if (fits) return tpDecodeState->active = true;
        }
        auto &bindings = state.verificationBindings;
        const bool owned = !attentionParallel && reuseOnly && dynamicCache && !preparingGraphs && !kvMemConfig.enabled &&
            mainLoop && mainLoop->get_id() == std::this_thread::get_id();
        const uint64_t validationEpoch = tpCacheEpoch.load(std::memory_order_relaxed);
        std::vector<const Data *> requests;
        std::vector<uint64_t> identities;
        bool registered = owned;
        if (owned) {
            std::lock_guard<std::mutex> guard(tpRequestMutex);
            for (int row = 0; row < sequences; ++row) {
                const Data *root = &key(row, 0);
                auto it = tpRequestIds.find(root);
                requests.push_back(root);
                identities.push_back(it == tpRequestIds.end() ? 0 : it->second);
                registered = registered && it != tpRequestIds.end();
            }
        }
        bool reuseBindings = registered && bindings.valid && bindings.cacheEpoch == validationEpoch &&
            bindings.requests == requests && bindings.identities == identities &&
            bindings.requestedCapacities == sequenceCapacities &&
            bindings.storages.size() == ranks && bindings.storageGenerations.size() == ranks &&
            bindings.lengths.size() == slots + (size_t)sequences * block_cnt * 2 &&
            bindings.paged.size() == (reuseOnly ? slots : 0);
        for (int rank = 0; reuseBindings && rank < ranks; ++rank)
            reuseBindings = bindings.storages[rank] == state.ranks[rank]->storage.get() &&
                bindings.storageGenerations[rank] == state.ranks[rank]->storage->bindingGeneration &&
                state.ranks[rank]->storage->buffers.tableRows == sequences;
        for (int row = 0; reuseBindings && row < sequences; ++row)
            reuseBindings = key(row, 0).dims[1] + sequenceRows[row] <= state.sequenceCapacities[row];
        cacheLengths = reuseBindings ? bindings.lengths : std::vector<int *>(slots + (size_t)sequences * block_cnt * 2);
        std::vector<int> matches(sequences, 1);
        std::vector<Data *> paged = reuseBindings ? bindings.paged : std::vector<Data *>(reuseOnly ? slots : 0, nullptr);
        bindings.valid = false;
        if (!reuseBindings) ForSequenceRanges(tpWorkers, tpDevices, sequences, true, [&](int begin, int end) {
            for (int sequence = begin; sequence < end; ++sequence) {
                const int firstLength = key(sequence, 0).dims[1] + 1;
                const int nextLength = firstLength + sequenceRows[sequence] - 1;
                int capacity = sequenceCapacities[sequence];
                auto check = [&]() {
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        const auto &cfg = slidingLayers[layer] ? sliding : full;
                        const int required = slidingLayers[layer]
                            ? (verifying ? std::min(firstLength - 1, window - 1) + sequenceRows[sequence]
                                         : std::min(nextLength, window)) : nextLength;
                        for (int part = 0; part < 2; ++part) {
                            Data &root = part ? value(sequence, layer) : key(sequence, layer);
                            const int width = part ? cfg.kvHeads * cfg.valueDim :
                                cfg.kvHeads * cfg.headDim + (slidingLayers[layer] ? 0 : PackedIndexerWidth());
                            const bool fp8Index = !HasSeparateIndexer() && !part && !slidingLayers[layer] && fp8IndexerCache;
                            // DP roots describe global shapes without owning
                            // storage; their dtype need not match local KV.
                            // The DP caller commits root metadata with Resize.
                            const bool rootShape = root.dims.size() == 3 && root.dims[0] == 1 &&
                                root.dims[2] == width && root.expansionDims.size() == 3 &&
                                root.expansionDims[0] == 1 && root.expansionDims[1] >= required &&
                                root.expansionDims[2] == width;
                            if (!root.multiDeviceData || root.dataDevice != DataDevice::CUDA ||
                                (attentionParallel ? !rootShape : !FastllmNaiveCanResizeKVLength(root, required, width)) ||
                                (reuseOnly && (root.isPagedKVCache || root.kvCacheFp8Indexer != fp8Index))) return false;
                            auto it = root.multiDeviceDatas.begin();
                            for (int rank = 0; rank < ranks; ++rank) {
                                // Device order is normally sorted. Retain arbitrary
                                // TP device order without repeating tree lookups.
                                if (it == root.multiDeviceDatas.end() || it->first != tpDevices[rank])
                                    it = root.multiDeviceDatas.find(tpDevices[rank]);
                                const size_t slot = ((size_t)sequence * block_cnt + layer) * ranks * 2 + rank * 2 + part;
                                if (it == root.multiDeviceDatas.end() && attentionParallel) {
                                    // DP owns KV only within its attention group.
                                    // A previously bound owner disappearing is a
                                    // graph miss, not an inactive row to replay.
                                    if (state.cachePointers[slot] || state.cacheCapacities[slot] ||
                                        std::any_of(state.cacheLayouts.begin() + slot * 4,
                                            state.cacheLayouts.begin() + slot * 4 + 4,
                                            [](int value) { return value != 0; })) return false;
                                    cacheLengths[slot] = nullptr;
                                    continue;
                                }
                                if (it == root.multiDeviceDatas.end() || !it->second) return false;
                                Data &local = *it->second;
                                if (local.dims.size() != 3 || local.dataDevice != DataDevice::CUDA ||
                                    local.cudaData != state.cachePointers[slot] || !local.cudaData ||
                                    !FastllmNaiveCanResizeKVLength(local, required, local.dims[2]) ||
                                    local.expansionDims[1] != state.cacheCapacities[slot] ||
                                    (dynamicCache && slidingLayers[layer] &&
                                     local.expansionDims[1] < window + sequenceRows[sequence])) return false;
                                if (local.dataType != LayerKVType(layer) ||
                                    local.dims[2] != state.cacheLayouts[slot * 4] ||
                                    (local.isPagedKVCache ? local.pageLen : 0) != state.cacheLayouts[slot * 4 + 1] ||
                                    (local.isPagedKVCache ? local.pagedKVCacheData->maxPages : 0) != state.cacheLayouts[slot * 4 + 2] ||
                                    local.kvCacheFp8Indexer != state.cacheLayouts[slot * 4 + 3]) return false;
                                if (tpDevices[rank] == root.dataDeviceIds.front() &&
                                    root.expansionDims[1] != local.expansionDims[1]) return false;
                                if (dynamicCache) {
                                    const auto &bindings = state.ranks[rank]->storage->hostCache;
                                    const size_t binding = cacheBinding(layer, sequence, part);
                                    if (bindings[binding] != (local.isPagedKVCache ? local.pagedKVCacheData->cudaData : local.cudaData))
                                        return false;
                                }
                                if (reuseOnly) {
                                    if (local.dataType != kvCacheDataType ||
                                        local.kvCacheFp8Indexer != (fp8Index && HasLocalIndexer(layer, rank))) return false;
                                    if (!slidingLayers[layer] && !tpPagedCaches.empty()) {
                                        auto &manager = *tpPagedCaches[rank][layer * 2 + part];
                                        if (!local.isPagedKVCache || local.pagedKVCacheData != &manager ||
                                            local.pageLen != manager.pageLen ||
                                            (int64_t)local.pageIndex.size() * local.pageLen < local.dims[1]) return false;
                                        // Validate descriptors in parallel by request. Check
                                        // shared tails once per manager below, avoiding one
                                        // contended mutex acquisition per request and tensor.
                                        paged[slot] = &local;
                                    }
                                }
                                cacheLengths[slot] = &local.dims[1];
                                if (!slidingLayers[layer]) capacity = std::min(capacity, local.expansionDims[1]);
                                ++it;
                            }
                            cacheLengths[slots + ((size_t)sequence * block_cnt + layer) * 2 + part] = &root.dims[1];
                        }
                    }
                    return capacity == state.sequenceCapacities[sequence];
                };
                matches[sequence] = check();
            }
        });
        if (std::find(matches.begin(), matches.end(), 0) == matches.end()) {
            std::vector<uint64_t> pageChanges(ranks, 0);
            if (reuseOnly && !tpPagedCaches.empty()) {
                // Most verification rounds stay in already allocated, private
                // pages. Check that on the caller before waking every rank.
                // Keep the manager locks and the same COW test; this is a
                // fresh check, not a cached promise about page ownership.
                auto needsPages = [](const Data &local, const PagedCacheManager &manager, int end) {
                    const int previous = local.dims[1];
                    return (int64_t)local.pageIndex.size() * local.pageLen < end ||
                        (previous && previous % local.pageLen &&
                         manager.pageRefCount[local.pageIndex[(previous - 1) / local.pageLen]] > 1);
                };
                // Bound serial work by descriptors, not by a batch=1 special
                // case. Larger batches and external callers retain rank workers.
                const size_t checks = (size_t)sequences * ranks * 2 *
                    std::count(slidingLayers.begin(), slidingLayers.end(), false);
                bool preparePages = !registered || checks > 2048;
                for (int rank = 0; !preparePages && rank < ranks; ++rank)
                for (int layer = 0; !preparePages && layer < block_cnt; ++layer) if (!slidingLayers[layer])
                for (int part = 0; !preparePages && part < 2; ++part) {
                    auto &manager = *tpPagedCaches[rank][layer * 2 + part];
                    std::lock_guard<std::mutex> guard(manager.pageIndexLocker);
                    for (int sequence = 0; sequence < sequences; ++sequence) {
                        const size_t slot = ((size_t)sequence * block_cnt + layer) * ranks * 2 + rank * 2 + part;
                        if (needsPages(*paged[slot], manager, key(sequence, 0).dims[1] + sequenceRows[sequence])) {
                            preparePages = true;
                            break;
                        }
                    }
                }
                if (preparePages) {
                std::vector<std::exception_ptr> errors(ranks);
                tpWorkers.Run(tpDevices, [&](int rank) {
                    FastllmCudaSetDevice(tpDevices[rank]);
                    std::vector<PageTableUpdate> pending;
                    try {
                        std::vector<std::pair<Data *, int>> prepare;
                        for (int layer = 0; layer < block_cnt; ++layer) if (!slidingLayers[layer])
                        for (int part = 0; part < 2; ++part) {
                            auto &manager = *tpPagedCaches[rank][layer * 2 + part];
                            prepare.clear();
                            {
                                std::lock_guard<std::mutex> guard(manager.pageIndexLocker);
                                for (int sequence = 0; sequence < sequences; ++sequence) {
                                    const size_t slot = ((size_t)sequence * block_cnt + layer) * ranks * 2 + rank * 2 + part;
                                    Data &local = *paged[slot];
                                    const int end = key(sequence, 0).dims[1] + sequenceRows[sequence];
                                        if (needsPages(local, manager, end))
                                        prepare.emplace_back(&local, end);
                                }
                            }
                            // PreparePagedCache takes the manager lock itself, and
                            // rechecks COW before allocating or copying a shared tail.
                            for (const auto &entry : prepare)
                                    pageChanges[rank] += PreparePagedCache(*entry.first, manager, entry.second, &pending);
                        }
                    } catch (...) { UploadPagedCacheTables(pending); throw; }
                    UploadPagedCacheTables(pending);
                }, errors);
                for (auto error : errors) if (error) std::rethrow_exception(error);
                }
            }
            if (registered) {
                // Account for our own page-table updates only. Unrelated epoch
                // changes must invalidate the next reuse, not be adopted here.
                bindings.cacheEpoch = validationEpoch;
                for (auto changes : pageChanges) bindings.cacheEpoch += changes;
                bindings.requests = std::move(requests);
                bindings.identities = std::move(identities);
                bindings.requestedCapacities = sequenceCapacities;
                bindings.lengths = cacheLengths;
                bindings.paged = std::move(paged);
                bindings.storages.clear(); bindings.storageGenerations.clear();
                for (const auto &rank : state.ranks) {
                    bindings.storages.push_back(rank->storage.get());
                    bindings.storageGenerations.push_back(rank->storage->bindingGeneration);
                }
                bindings.valid = true;
            }
            return tpDecodeState->active = true;
        }
    }
    if (dynamicCache) for (int sequence = 0; sequence < sequences; ++sequence)
    for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer])
    for (int device : tpDevices) for (Data *root : {&key(sequence, layer), &value(sequence, layer)}) {
        auto it = root->multiDeviceDatas.find(device);
        if (it == root->multiDeviceDatas.end() || !it->second ||
            it->second->expansionDims.size() != 3 ||
            it->second->expansionDims[1] < window + sequenceRows[sequence]) dynamicCache = false;
    }
    if (reuseOnly) {
        cacheLengths.clear();
        return false;
    }
    std::vector<void *> pointers(slots);
    std::vector<int> capacities(slots), layouts(slots * 4), valid(sequences, 1);
    // Borrow length fields only for this forward. Replay never resizes the
    // descriptors; warmup/capture and nonstandard layouts use the normal commit.
    cacheLengths.resize(slots);
    std::vector<int> directLengths(sequences, 1);
    auto validateSequence = [&](int sequence) {
        size_t slot = (size_t)sequence * block_cnt * ranks * 2;
        const int firstLength = key(sequence, 0).dims[1] + 1;
        const int nextLength = firstLength + sequenceRows[sequence] - 1;
        for (int layer = 0; layer < block_cnt; ++layer) {
            for (int device : tpDevices) {
                for (Data *root : {&key(sequence, layer), &value(sequence, layer)}) {
                    auto found = root->multiDeviceDatas.find(device);
                    if (found == root->multiDeviceDatas.end() && attentionParallel) { ++slot; continue; }
                    if (found == root->multiDeviceDatas.end() || !found->second) return false;
                    Data &local = *found->second;
                    int required = slidingLayers[layer]
                        ? (verifying ? std::min(firstLength - 1, window - 1) + sequenceRows[sequence]
                                     : std::min(nextLength, window)) : nextLength;
                    if (local.dims.size() != 3 || local.expansionDims.size() != 3 ||
                        local.expansionDims[1] < required || !local.cudaData ||
                        local.dataDevice != DataDevice::CUDA || local.dataType != LayerKVType(layer))
                        return false;
                    if (!FastllmNaiveCanResizeKVLength(local, required, local.dims[2]))
                        directLengths[sequence] = 0;
                    cacheLengths[slot] = &local.dims[1];
                    pointers[slot] = local.cudaData;
                    layouts[slot * 4] = local.dims[2];
                    layouts[slot * 4 + 1] = local.isPagedKVCache ? local.pageLen : 0;
                    layouts[slot * 4 + 2] = local.isPagedKVCache ? local.pagedKVCacheData->maxPages : 0;
                    layouts[slot * 4 + 3] = local.kvCacheFp8Indexer;
                    capacities[slot++] = local.expansionDims[1];
                    if (!slidingLayers[layer]) sequenceCapacities[sequence] =
                        std::min(sequenceCapacities[sequence], local.expansionDims[1]);
                }
            }
        }
        return true;
    };
    ForSequenceRanges(tpWorkers, tpDevices, sequences, true, [&](int begin, int end) {
        for (int sequence = begin; sequence < end; ++sequence)
            valid[sequence] = validateSequence(sequence);
    });
    if (std::find(valid.begin(), valid.end(), 0) != valid.end()) return false;
    const int region = regions[0], capacity = sequenceCapacities[0];
    if (tpDecodeState && tpDecodeState->dynamicCache == dynamicCache &&
        (dynamicCache || tpDecodeState->cachePointers == pointers) &&
        tpDecodeState->cacheLayouts == layouts &&
        tpDecodeState->cacheCapacities == capacities && tpDecodeState->region == region &&
        tpDecodeState->rows == rows && tpDecodeState->sequenceRows == sequenceRows &&
        tpDecodeState->verifying == verifying &&
        tpDecodeState->collectHidden == collectHidden &&
        tpDecodeState->selection.greedy == selection.greedy &&
        tpDecodeState->selection.count == selection.count &&
        tpDecodeState->selection.invTemperature == selection.invTemperature &&
        tpDecodeState->sequenceRegions == regions &&
        tpDecodeState->sequenceCapacities == sequenceCapacities && tpDecodeState->ncclGeneration == generation) {
        // Eligibility can fail before rank storage is created. A disabled
        // entry is an eager fallback, not a partially prepared cache binding.
        if (tpDecodeState->disabled && !tpDecodeState->preparedEager) {
            cacheLengths.clear();
            return false;
        }
        if (!tpDecodeState->captured ||
            std::find(directLengths.begin(), directLengths.end(), 0) != directLengths.end())
            cacheLengths.clear();
        bindCache(*tpDecodeState);
        tpDecodeState->cachePointers = std::move(pointers);
        return tpDecodeState->active = !tpDecodeState->disabled || tpDecodeState->preparedEager;
    }
    cacheLengths.clear();
    if (!preparingGraphs) return false; // A changed layout/collective generation is an eager miss.
    auto state = tpDecodeState ? tpDecodeState : std::make_shared<TPDecodeState>();
    state->ClearGraphs();
    if (state->rows != rows || state->sequenceRows != sequenceRows ||
        state->dynamicCache != dynamicCache) state->ranks.clear();
    state->sequenceRows = sequenceRows;
    state->sequenceRegions = std::move(regions);
    state->sequenceCapacities = std::move(sequenceCapacities);
    state->disabled = true;
    state->devices = tpDevices;
    state->region = region;
    state->rows = rows;
    state->verifying = verifying;
    state->collectHidden = collectHidden;
    state->selection.greedy = selection.greedy;
    state->selection.count = selection.count;
    state->selection.invTemperature = selection.invTemperature;
    state->capacity = capacity;
    state->cachePointers = std::move(pointers);
    state->cacheCapacities = std::move(capacities);
    state->cacheLayouts = std::move(layouts);
    state->dynamicCache = dynamicCache;
    state->ncclGeneration = generation;
    // Shared Flex TP has an ordered eight-row adapter for larger inputs.
    // Only the original fixed-row Flex backend still requires this limit.
    if (tpExperts && tpExperts->UpdatesResidual() && rows > 8) return false;
    // Decode and verification share the resident EP dispatch arena.
    // Its descriptors and barriers are prepared before capture, as for BS1.
    for (int rank = 0; rank < ranks; ++rank) {
        FastllmCudaSetDevice(tpDevices[rank]);
        if (!FastllmCudaNaiveDecodeGraphSupported()) return false;
        auto &embedding = weight["model.embed_tokens.weight"];
        auto it = embedding.multiDeviceDatas.find(tpDevices[rank]);
        if (it == embedding.multiDeviceDatas.end() || !it->second->cudaData ||
            it->second->dataType != BFLOAT16) return false;
        // EP8 weights/descriptors were validated when its state was created.
        // The remaining checks apply only to resident indexed TP experts.
        for (int layer = 0; !tpExperts && !tpEp8MegaState && layer < block_cnt; ++layer) {
            if (!moeLayers[layer]) continue;
            auto &weights = tpMoeWeights[rank][layer];
            if (weights.size() < 4 || !weights[2] || !weights[3]) return false;
            const DataType weightType = weights[2]->dataType;
            const bool compactVerify = verifying && weightType == NVFP4;
            if (compactVerify || weightType == FP8_E4M3) {
                if (weights[0] || weights[1] || (weights.size() & 1)) return false;
                if (compactVerify) {
                    // The indexed FP4 kernels read routes on device. Warmup builds
                    // their immutable expert table and rejects any host fallback.
                    if (moeAtype != BFLOAT16 || rows > 64) return false;
                } else if (rows != 1 || verifying) return false;
                const int inter = weights[3]->dims.size() == 2 ? weights[3]->dims[1] : 0;
                if (inter <= 0) return false;
                for (size_t i = 2; i < weights.size(); ++i) {
                    Data *w = weights[i];
                    const std::vector<int> dims = i % 2 == 0
                        ? std::vector<int>{inter * 2, embed_dim} : std::vector<int>{embed_dim, inter};
                    if (!w || w->dataType != weightType || w->dataDevice != DataDevice::CUDA ||
                        !w->cudaData || w->dims != dims || w->blockM <= 0 || w->blockK <= 0 ||
                        (compactVerify && !w->scales.empty()))
                        return false;
                }
            } else {
                if (moeAtype != BFLOAT16 ||
                    !FastllmCudaNVFP4E4M3GroupedMoeSupported(tpDevices[rank])) return false;
                for (Data *w : weights)
                    if (w && w->dataType != NVFP4_BLOCK_16_E4M3_PACKED) return false;
                if (!FastllmCudaPrepareNVFP4E4M3Moe(weights.data(), weights.size())) return false;
            }
        }
        if (rank >= (int)state->ranks.size()) {
            std::shared_ptr<TPDecodeState::Storage> shared;
            if (verifying && batch && dynamicCache) {
                if (!tpBatchVerifyStorage) {
                    tpBatchVerifyStorage = std::make_shared<TPDecodeState>();
                    tpBatchVerifyStorage->devices = tpDevices;
                }
                if (rank >= (int)tpBatchVerifyStorage->ranks.size()) {
                    auto owner = std::make_unique<TPDecodeState::Rank>();
                    owner->storage->maxRows = std::max(rows, (maxBatch > 0 ? maxBatch : 512) * 8);
                    tpBatchVerifyStorage->ranks.push_back(std::move(owner));
                }
                shared = tpBatchVerifyStorage->ranks[rank]->storage;
            }
            state->ranks.emplace_back(shared ? new TPDecodeState::Rank(shared) : new TPDecodeState::Rank());
        }
        auto &storage = *state->ranks[rank]->storage;
        if (verifying && !storage.gatherReady) storage.gatherReady = FastllmCudaEventCreate();
        if (verifying && !storage.pinnedInput)
            storage.pinnedInput = FastllmCudaHostMalloc(3 * std::max(rows, storage.maxRows) * sizeof(float));
        // Verification shapes are replayed serially by the same rank workers.
        // Retain one Lt lease for the family, not one for every acceptance tail.
        if (verifying && batch && !storage.linearGraphWorkspace) {
            for (const auto &other : tpBatchVerifyGraphs) {
                if (rank < (int)other->ranks.size() &&
                    other->ranks[rank]->storage->linearGraphWorkspace) {
                    storage.linearGraphWorkspace = other->ranks[rank]->storage->linearGraphWorkspace;
                    break;
                }
            }
        }
        auto &buffers = storage.buffers;
        buffers.capacity = capacity;
        if (batch || attentionParallel) {
            const auto *local = attentionParallel ? &attentionParallel->groups[
                attentionParallel->runtime.Layout().AttentionOwner(rank)].sequenceIndices : nullptr;
            const int count = local ? local->size() : sequences;
            while ((int)buffers.sequences.size() < count)
                buffers.sequences.emplace_back(new TargetWorkspace());
            for (int sequence = 0; sequence < count; ++sequence)
                buffers.sequences[sequence]->capacity = state->sequenceCapacities[local ? local->at(sequence) : sequence];
        }
        state->ranks[rank]->features.verifying = verifying;
        state->ranks[rank]->features.collectHidden = collectHidden;
        if (verifying && batch && dynamicCache && collectHidden &&
            (rank == 0 || (RankDraftFeatures() && rank < (int)draftTargetLayers.size()))) {
            for (int layer : draftTargetLayers) {
                if (rank && layer != draftTargetLayers[rank]) continue;
                auto &backing = storage.features[layer];
                if (backing.dims.empty()) {
                    backing.dataType = BFLOAT16; backing.Resize({1, storage.maxRows, embed_dim});
                    backing.ToDevice(DataDevice::CUDA, {tpDevices[rank]}, false); backing.Allocate(false);
                }
                auto &view = state->ranks[rank]->features.hidden[layer];
                view.FreeSpace(); view.FakeFrom(backing, 0); view.Resize({1, rows, embed_dim});
            }
        }
    }
    bindCache(*state);
    state->disabled = false;
    state->active = true;
    tpDecodeState = std::move(state);
    return true;
}

Data NaiveN05FlashModel::ForwardTensorParallelDecode(int rank, const Data &inputIds,
        const Data &positions, std::vector<std::pair<Data, Data>> &kv,
        const GenerationConfig &config, const Data *embedding, TargetCapture *capture,
        float *candidateResult, const TargetBatch *batch, bool keepCudaLogits) {
    // Use one return object on every branch so NRVO preserves borrowed storage.
    Data output;
    auto &state = *tpDecodeState;
    auto &r = *state.ranks.at(rank);
    auto &storage = *r.storage;
    auto &buf = storage.buffers;
    buf.capacity = state.capacity;
    const auto *localSequences = attentionParallel ? &attentionParallel->groups[
        attentionParallel->runtime.Layout().AttentionOwner(rank)].sequenceIndices : nullptr;
    const size_t sequenceCount = localSequences ? localSequences->size() : state.sequenceCapacities.size();
    for (size_t i = 0; i < sequenceCount && i < buf.sequences.size(); ++i)
        buf.sequences[i]->capacity = state.sequenceCapacities[localSequences ? localSequences->at(i) : i];
    const int actualRows = state.verifying ? inputIds.dims[1] : batch ? batch->Size() : state.rows;
    const size_t localInputBytes = attentionParallel ? sizeof(int) * size_t(state.rows / attentionDP) : 0;
    const bool deviceVerifyInputs = state.mode == TPDecodeState::Replay && state.verifying &&
        attentionParallel && attentionParallel->servingPadded && batch && batch->proposals &&
        !batch->proposals->continuationRows.empty() && !storage.inputStorage.dims.empty() &&
        attentionParallel->ranks[rank].positions.cudaData && attentionParallel->ranks[rank].liveKeys.cudaData &&
        attentionParallel->ranks[rank].positions.expansionBytes >= localInputBytes &&
        attentionParallel->ranks[rank].liveKeys.expansionBytes >= localInputBytes &&
        tpServingState->pipelineInputSlot < 0 && (!capture || (!capture->compositeDraft && capture->draftInputs.empty()));
    auto liveLengths = [&]() {
        std::vector<int> lengths(state.rows);
        if (attentionParallel && attentionParallel->verifyLengths) {
            const float *pos = (const float *)positions.cpuData;
            for (int i = 0; i < actualRows; ++i) lengths[i] = int(pos[i]) + 1;
            return lengths;
        }
        int offset = 0;
        for (int sequence = 0; sequence < (batch ? batch->Size() : 1); ++sequence) {
            if (attentionParallel && attentionParallel->servingPadded &&
                sequence >= attentionParallel->servingLiveRows) { ++offset; continue; }
            const int past = batch ? batch->Key(sequence, 0).dims[1] : kv[0].first.dims[1];
            const int count = state.verifying ? state.sequenceRows[sequence] : 1;
            for (int row = 0; row < count; ++row) lengths[offset++] = past + row + 1;
        }
        return lengths;
    };
    if (state.mode != TPDecodeState::Capture) {
        const size_t rowBytes = actualRows * sizeof(float);
        const size_t strideBytes = (storage.maxRows ? storage.maxRows : state.rows) * sizeof(float);
        const bool hostInputs = inputIds.dataDevice == DataDevice::CPU &&
            positions.dataDevice == DataDevice::CPU && inputIds.dataType == FLOAT32 &&
            positions.dataType == FLOAT32 &&
            inputIds.GetBytes() == rowBytes && positions.GetBytes() == rowBytes;
        if (storage.inputStorage.dims.empty() && buf.inputIds.dims.empty() && hostInputs) {
            storage.inputStorage.dataType = FLOAT32;
            storage.inputStorage.dataDevice = DataDevice::CUDA;
            storage.inputStorage.dataDeviceIds = {tpDevices[rank]};
            storage.inputStorage.Resize({3, (int)(strideBytes / sizeof(float))});
            storage.inputStorage.Allocate();
            buf.inputIds.FakeFrom(storage.inputStorage, 0);
            buf.inputIds.Resize(inputIds.dims);
            buf.positions.FakeFrom(storage.inputStorage, strideBytes);
            buf.positions.Resize(positions.dims);
            buf.liveKeys.FakeFrom(storage.inputStorage, 2 * strideBytes);
            buf.liveKeys.dataType = INT32;
            buf.liveKeys.Resize({state.rows});
        }
        const int inputSlot = tpServingState ? tpServingState->pipelineInputSlot : -1;
        if (capture && (capture->compositeDraft || !capture->draftInputs.empty()) && state.mode == TPDecodeState::Replay) {
            UploadDraftVerifyInputs(*capture, r.draftVerification.get(), storage.inputStorage, strideBytes / sizeof(float),
                                    state.verifying ? actualRows : -1);
            buf.inputIds.Resize({1,state.rows}); buf.positions.Resize({1,state.rows}); buf.liveKeys.Resize({state.rows});
        } else if (inputSlot >= 0 && state.mode == TPDecodeState::Replay) {
            if (attentionParallel) {
            // The input table gathers global token rows from all owners.
            // Empty owners have no sampled token/event in this iteration.
            auto &dp = *attentionParallel;
            for (int group = 0; group < attentionDP; ++group)
                if (std::any_of(dp.groups[group].sequenceIndices.begin(), dp.groups[group].sequenceIndices.end(),
                    [&](int seq) { return seq < dp.servingLiveRows; }))
                    FastllmCudaCurrentThreadStreamWaitEvent(dp.sampling[group]->Ready(inputSlot));
            auto &local = dp.ranks[rank];
            AssertInFastLLM(FastllmCudaAdvanceMappedDecodeInput(storage.inputStorage.cudaData,
                storage.maxRows, state.rows,
                (const float *const *)storage.decodeTokenRows[inputSlot].cudaData,
                (float *)local.positions.cudaData, (int *)local.liveKeys.cudaData, state.rows / attentionDP),
                "Cannot advance attention DP pipeline inputs");
            } else FastllmCudaCurrentThreadStreamWaitEvent(tpServingState->sampling->Ready(inputSlot));
            // DP replays the original model graph after the device input
            // update; TP uses its prepared input/model/gather composite.
        } else if (deviceVerifyInputs) {
            buf.inputIds.Resize({1, state.rows});
            buf.positions.Resize({1, state.rows});
            buf.liveKeys.Resize({state.rows});
        } else if (hostInputs && !storage.inputStorage.dims.empty()) {
            // Copy integer lengths as bytes, preserving their representation.
            buf.inputIds.Resize({1, state.rows});
            buf.positions.Resize({1, state.rows});
            buf.liveKeys.Resize({state.rows});
            storage.hostInput.resize(3 * strideBytes);
            unsigned char *input = storage.hostInput.data();
            // Zero length is the device-side inactive-row contract. Clear all
            // tails on every replay, including when reusing the same graph.
            std::memset(input, 0, 3 * strideBytes);
            std::memcpy(input, inputIds.cpuData, rowBytes);
            std::memcpy(input + strideBytes, positions.cpuData, rowBytes);
            auto lengths = liveLengths();
            std::memcpy(input + 2 * strideBytes, lengths.data(), actualRows * sizeof(int));
            if (storage.pinnedInput && !preparingGraphs && (!tpServingState || !tpServingState->preparing)) {
                // The preceding token's host result guarantees that the prior
                // upload has completed. Capture/prepare uses the same workers.
                std::memcpy(storage.pinnedInput, input, 3 * strideBytes);
                AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    storage.inputStorage.cudaData, storage.pinnedInput, 3 * strideBytes),
                    "Naive decode input upload failed.");
            } else FastllmCudaCopyMtpHostInput(storage.inputStorage.cudaData, input, 3 * strideBytes);
        } else {
            // Keep these allocations and their CUDA addresses across all replays.
            auto copyInput = [&](Data &dst, const Data &src) {
                if (dst.dims.empty()) {
                    dst.dataType = src.dataType;
                    dst.UpdateUnitSize();
                    dst.dataDevice = DataDevice::CUDA;
                    dst.dataDeviceIds = {tpDevices[rank]};
                    dst.Resize(src.dims);
                    dst.Allocate();
                }
                if (src.dataDevice == DataDevice::CUDA)
                    FastllmCudaCopyFromDeviceToDevice(dst.cudaData, src.cudaData, src.GetBytes());
                else FastllmCudaCopyMtpHostInput(dst.cudaData, src.cpuData, src.GetBytes());
                if (actualRows < state.rows)
                    FastllmCudaMemset0((char *)dst.cudaData + src.GetBytes(),
                        (state.rows - actualRows) * sizeof(float));
                dst.Resize({1, state.rows});
            };
            copyInput(buf.inputIds, inputIds);
            Data localPositions(positions);
            ToDataType(localPositions, FLOAT32);
            copyInput(buf.positions, localPositions);
            auto lengths = liveLengths();
            if (buf.liveKeys.dims.empty()) {
                buf.liveKeys.dataType = INT32;
                buf.liveKeys.UpdateUnitSize();
                buf.liveKeys.dataDevice = DataDevice::CUDA;
                buf.liveKeys.dataDeviceIds = {tpDevices[rank]};
                buf.liveKeys.Resize({state.rows});
                buf.liveKeys.Allocate();
            }
            FastllmCudaCopyMtpHostInput(buf.liveKeys.cudaData, lengths.data(), state.rows * sizeof(int));
        }
        if (attentionParallel && inputSlot < 0 && !deviceVerifyInputs) {
            auto &local = attentionParallel->ranks[rank];
            auto &group = attentionParallel->groups[attentionParallel->runtime.Layout().AttentionOwner(rank)];
            if (!group.positions.empty()) {
                local.positions.dataType = FLOAT32; local.positions.UpdateUnitSize();
                local.positions.Resize({1, (int)group.positions.size()});
                local.positions.ToDevice(CUDA, {tpDevices[rank]}, false); local.positions.Allocate(false);
                FastllmCudaCopyMtpHostInput(local.positions.cudaData,
                    group.positions.data(), group.positions.size() * sizeof(float));
                FastllmCudaNaiveVerifyLengths(local.positions, local.liveKeys);
            }
        }
        if (storage.cacheDirty) {
            if (deviceVerifyInputs) AssertInFastLLM(FastllmCudaUploadHostSnapshot(storage.cacheTable.cudaData,
                storage.hostCache.data(), storage.hostCache.size() * sizeof(void *)), "Cannot upload verification cache bindings.");
            else FastllmCudaCopyMtpHostInput(storage.cacheTable.cudaData,
                storage.hostCache.data(), storage.hostCache.size() * sizeof(void *));
            storage.cacheDirty = false;
        }
        if (storage.mapsDirty) {
            if (deviceVerifyInputs) AssertInFastLLM(FastllmCudaUploadHostSnapshot(storage.cacheMaps.cudaData,
                storage.hostMaps.data(), storage.hostMaps.size()), "Cannot upload verification cache mapping.");
            else FastllmCudaCopyMtpHostInput(storage.cacheMaps.cudaData,
                storage.hostMaps.data(), storage.hostMaps.size());
            storage.mapsDirty = false;
        }
        if (state.mode == TPDecodeState::Prepare) return output;
    }
    if (state.mode == TPDecodeState::Replay) {
        if (attentionParallel && attentionParallel->servingPadded && batch && batch->proposals &&
                !batch->proposals->rows.empty()) {
            const auto &src = *batch->proposals;
            for (auto event : src.ready) FastllmCudaCurrentThreadStreamWaitEvent(event);
            if (deviceVerifyInputs) {
                const int width = tpServingState->verifyWidth;
                auto &local = attentionParallel->ranks[rank];
                const int localSlots = localSequences->size();
                const int slots = state.rows / width;
                AssertInFastLLM(src.rows.size() == src.continuationRows.size() &&
                    src.rows.size() == src.promptPositions.size() && src.rows.size() <= size_t(slots) &&
                    local.positions.cudaData && local.liveKeys.cudaData &&
                    local.positions.expansionBytes >= size_t(localSlots) * width * sizeof(float) &&
                    local.liveKeys.expansionBytes >= size_t(localSlots) * width * sizeof(int),
                    "Invalid continued verification storage.");
                local.positions.Resize({1, localSlots * width});
                local.liveKeys.Resize({localSlots * width});
                std::vector<FastllmMtpVerifyRow> rows(slots, {nullptr, nullptr, 0, 0, 0, -1});
                for (size_t i = 0; i < src.rows.size(); ++i)
                    rows[i] = {src.rows[i], src.continuationRows[i], src.strides[i],
                        attentionParallel->verifyLengths->at(i), src.promptPositions[i], -1};
                for (int i = 0; i < localSlots; ++i) rows.at(localSequences->at(i)).localSlot = i;
                AssertInFastLLM(FastllmCudaMtpGatherVerifyInputs((float *)buf.inputIds.cudaData,
                    (float *)buf.positions.cudaData, (int *)buf.liveKeys.cudaData, (float *)local.positions.cudaData,
                    (int *)local.liveKeys.cudaData, rows.data(), slots, localSlots, width, weight["lm_head.weight"].dims[0]),
                    "Cannot assemble continued verification inputs.");
            } else AssertInFastLLM(FastllmCudaMtpGatherVerifyIds((float *)buf.inputIds.cudaData,
                tpServingState->verifyWidth, src.rows.data(), src.strides.data(),
                attentionParallel->verifyLengths->data(), src.rows.size(), weight["lm_head.weight"].dims[0]),
                "Cannot assemble draft verification tokens.");
        }
        const int inputSlot = tpServingState ? tpServingState->pipelineInputSlot : -1;
        void *exec = inputSlot >= 0 && !attentionParallel ? r.pipelineExec[inputSlot] :
            candidateResult && r.selectionExec ? r.selectionExec : r.exec;
        if (r.draftVerification && inputSlot < 0 && !(candidateResult && r.selectionExec))
            exec = DraftVerificationExec(r.draftVerification.get(), capture);
        AssertInFastLLM(FastllmCudaGraphLaunch(exec), "Naive TP decode graph launch failed.");
        // Startup can exercise a logits graph even if its optional greedy
        // child failed preparation. Real greedy requests reject that shape.
        if (candidateResult && tpServingState && tpServingState->preparing && !r.selectionExec)
            FastllmCudaNaiveLogitsSelect(buf.logits, tpVocabRanges[rank].first,
                state.selection.count, state.selection.greedy, state.selection.invTemperature,
                storage.logitsPartial, storage.logitsCandidates);
    } else {
        if (state.mode == TPDecodeState::Warm) {
            r.communicationPointers.clear();
            r.ok = true;
        }
        FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
#ifndef USE_ROCM
        // These variants already share activation/KV metadata buffers and are
        // replayed serially by the same rank worker. Keep one Lt workspace for
        // the whole family instead of exhausting one lease per captured shape.
        FastllmCudaLinearGraphScope linearScope(storage.linearGraphWorkspace);
#endif
        const bool gatherBf16 = state.verifying && attentionParallel && !state.selection.count &&
            weight["lm_head.weight"].dataType == BFLOAT16;
        RunTarget(buf.inputIds, buf.positions, kv, config,
                  state.verifying || state.collectHidden ? &r.features : nullptr, rank, embedding, &buf, batch, gatherBf16);
        const bool unsafeMoe = FastllmCudaMergeMOEUsedGraphUnsafeFallback();
        if (unsafeMoe) r.ok = false;
        r.directSamplingLogits = buf.directSamplingLogits;
        r.replicatedLmHead = buf.replicatedLmHead;
        const bool separateSelection = state.mode == TPDecodeState::Capture &&
            !attentionParallel && tpServingState && tpServingState->preparing && state.selection.count;
        if (state.selection.count && !separateSelection)
            FastllmCudaNaiveLogitsSelect(buf.logits, tpVocabRanges[rank].first,
                state.selection.count, state.selection.greedy, state.selection.invTemperature,
                storage.logitsPartial, storage.logitsCandidates);
        if (state.mode == TPDecodeState::Capture) {
            const bool operatorError = FastllmCudaGetThreadError();
            const bool ended = FastllmCudaGraphEndCapture(&r.graph);
            r.ok = ended && !operatorError && r.ok;
            if (!r.ok) {
                const char *reason = !ended ? FastllmCudaGraphLastError() :
                    operatorError ? "operator reported a capture error" :
                    unsafeMoe ? "MoE used a graph-unsafe fallback" : "communication buffer changed after warmup";
                fprintf(stderr, "[Fastllm] Naive TP graph rank %d, rows %d, KV capacity %d: %s\n",
                        rank, state.rows, state.capacity, reason);
            }
            if (r.ok && separateSelection) {
                // Both components are prepared once. They share the same
                // logits/scratch and never duplicate weights or KV storage.
                bool selected = FastllmCudaGraphBeginCapture();
                if (selected) {
                    FastllmCudaNaiveLogitsSelect(buf.logits, tpVocabRanges[rank].first,
                        state.selection.count, state.selection.greedy, state.selection.invTemperature,
                        storage.logitsPartial, storage.logitsCandidates);
                    selected = !FastllmCudaGetThreadError();
                    selected = FastllmCudaGraphEndCapture(&r.selectionGraph) && selected;
                }
                if (!selected) {
                    FastllmCudaGraphDestroy(r.selectionGraph); r.selectionGraph = nullptr;
                    FastllmCudaClearLastError(); FastllmCudaClearThreadError();
                }
            }
            return output;
        }
    }
    if (capture && capture->collectHidden)
        for (auto &feature : r.features.hidden) {
            if (capture->borrowOutputs) {
                auto &output = capture->hidden[feature.first];
                output.FakeFrom(feature.second, 0); output.Resize(feature.second.dims);
            } else Copy(feature.second, capture->hidden[feature.first]);
        }
    if (state.selection.count && candidateResult) {
        FastllmCudaCopyFromDeviceToHost(candidateResult, storage.logitsCandidates.cudaData, (size_t)actualRows * state.selection.count * 2 * sizeof(float));
        return output;
    }
    if (keepCudaLogits) {
        // Borrow the graph's stable output; never release or move its storage.
        output.FakeFrom(buf.logits, 0);
        // Storage is shared across batch graphs; its host shape may describe
        // the last captured batch rather than the graph being replayed.
        output.Resize({1, actualRows, tpVocabRanges[rank].second - tpVocabRanges[rank].first});
    } else {
        // ToDevice(CPU) would release the graph's persistent output allocation.
        output.Resize({1, actualRows, tpVocabRanges[rank].second - tpVocabRanges[rank].first});
        output.Allocate();
        FastllmCudaCopyFromDeviceToHost(output.cpuData, buf.logits.cudaData, output.GetBytes());
    }
    return output;
}
#endif

Data NaiveN05FlashModel::ForwardSingleGPU(int rank, const Data &inputIds, const Data &positions,
        std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config, const Data *embedding,
        TargetCapture *capture, float *candidateResult, const LogitsSelection *selection, const TargetBatch *batch) {
#ifdef USE_CUDA
    int device = tpDevices.at(rank);
    FastllmCudaSetDevice(device);
    static thread_local std::unique_ptr<Executor> executor;
    if (!executor) executor.reset(new Executor());
    executor->SetFirstDevice("cuda:" + std::to_string(device));
    struct RestoreExecutor {
        void *previous;
        ~RestoreExecutor() { SetCurrentThreadExecutor(previous); }
    } restore{GetExecutor()};
    SetCurrentThreadExecutor(executor.get());
    auto selectCandidates = [&](Data &logits) {
        Data partial, top;
        FastllmCudaNaiveLogitsSelect(logits, tpVocabRanges[rank].first,
            selection->count, selection->greedy, selection->invTemperature, partial, top);
        FastllmCudaCopyFromDeviceToHost(candidateResult, top.cudaData, top.GetBytes());
        ForceDeviceSync();
        return Data();
    };
    if (tpDecodeState && tpDecodeState->active &&
        (!tpDecodeState->disabled || tpDecodeState->preparedEager)) {
        const auto &prepared = tpDecodeState->selection;
        const bool preparedSelection = !candidateResult || (selection &&
            prepared.count == selection->count && prepared.greedy == selection->greedy &&
            prepared.invTemperature == selection->invTemperature);
        if (preparedSelection)
            return ForwardTensorParallelDecode(rank, inputIds, positions, kv, config, embedding, capture,
                candidateResult, batch, selection && (selection->cudaSampling || selection->cudaLogits));
        // Serving graphs retain full logits even when they include Top1.
        // Reuse that model graph for other sampling settings and select the
        // requested candidates outside capture, without resizing its buffers.
        Data logits = ForwardTensorParallelDecode(rank, inputIds, positions, kv, config, embedding,
            capture, nullptr, batch, true);
        return selectCandidates(logits);
    }
    // Generic operators can move their inputs. Give every worker its own IDs.
    Data localIds(inputIds), localPositions(positions);
    // Single and ragged prefills never overlap. Share their largest tensors;
    // keep decode/verification scratch separate from these growing buffers.
    TargetWorkspace *workspace = capture && capture->verifying
        ? (batch ? tpBatchWorkspaces.at(rank).get() : tpVerifyWorkspaces.at(rank).get())
        : batch && batch->Decode() ? tpBatchWorkspaces.at(rank).get()
        : tpPrefillWorkspaces.at(rank).get();
    Data logits = RunTarget(localIds, localPositions, kv, config, capture, rank, embedding, workspace, batch);
    if (candidateResult && !isIntermediateChunkedPrefill) {
        return selectCandidates(logits);
    }
    if (!isIntermediateChunkedPrefill && !(selection && (selection->cudaSampling || selection->cudaLogits)))
        logits.ToDevice(DataDevice::CPU);
    ForceDeviceSync();
    return logits;
#else
    ErrorInFastLLM("Naive ForwardSingleGPU requires CUDA.");
    return Data();
#endif
}

Data NaiveN05FlashModel::ForwardTensorParallel(const Data &inputIds, const Data &positions,
        std::vector<std::pair<Data, Data>> &kv, const GenerationConfig &config, TargetCapture *capture,
        LogitsSelection *selection, const TargetBatch *batch) {
    GraphCaptureScope capturePolicy(preparingGraphs);
#ifdef USE_CUDA
    // Only the proposal continuation installs per-rank body dependencies.
    // Other target work (notably a short tail after a batched subgroup) must
    // not race a prefetched collective on independent multi-GPU streams.
    if ((!capture || !capture->prepareDraft) && !TargetWaitsForDraftOnDevice(capture, batch)) JoinDraftLookahead();

    auto *trace = inference_trace::CurrentForward();
    PrepareTensorParallel();
    if (attentionDP > 1)
        return ForwardAttentionParallel(inputIds, positions, kv, config, capture, selection, batch);
    if (tpEp8MegaState) {
        const int total = inputIds.dims.at(1), ranks = tpDevices.size();
        FastllmCudaPrepareMimoEp8Mega(*tpEp8MegaState,
            total < ranks ? total : int((int64_t(total) + ranks - 1) / ranks));
    }
    if (tpPrefillWorkspaces.empty())
        for (size_t rank = 0; rank < tpDevices.size(); ++rank)
            tpPrefillWorkspaces.emplace_back(new TargetWorkspace());
    if (trace) trace->ranks.resize(tpDevices.size());
    std::vector<std::pair<Data *, Data *>> singleKV;
    std::vector<GenerationConfig> singleConfigs;
    std::vector<int> singleLengths;
    TargetBatch singleBatch{singleKV, singleConfigs, singleLengths, block_cnt};
    if (tpServingState && !batch && !(capture && capture->verifying) && inputIds.dims == std::vector<int>({1, 1})) {
        for (auto &layer : kv) singleKV.emplace_back(&layer.first, &layer.second);
        singleConfigs.push_back(config);
        singleLengths.push_back(1);
        batch = &singleBatch;
    }
    const int vocab = weight["lm_head.weight"].dims[0];
    const bool compact = selection && selection->count > 0 && !isIntermediateChunkedPrefill &&
        std::all_of(tpVocabRanges.begin(), tpVocabRanges.end(), [&](const auto &range) {
            return FastllmNaiveCanSelectLogits(range.second - range.first, range.first,
                                              selection->count, selection->greedy);
        });
    if (compact) selection->count = std::min(selection->count, vocab);
    const int count = compact ? selection->count : 0;
    const bool cudaSampling = selection && (selection->cudaSampling || selection->cudaLogits) &&
        !isIntermediateChunkedPrefill;
    LogitsSelection fullLogits;
    const int rows = capture && capture->verifying ? inputIds.dims[1] : batch ? batch->Size() : 1;
    const int sequences = batch ? batch->Size() : 1;
    auto key = [&](int sequence, int layer) -> Data & { return batch ? batch->Key(sequence, layer) : kv[layer].first; };
    auto value = [&](int sequence, int layer) -> Data & { return batch ? batch->Value(sequence, layer) : kv[layer].second; };
    AssertInFastLLM(batch || (int)kv.size() == block_cnt, "Naive TP: incomplete KV cache.");
    std::vector<std::exception_ptr> errors(tpDevices.size());
    auto runRanks = [&](const std::function<void(int)> &task) {
        std::fill(errors.begin(), errors.end(), nullptr);
        tpWorkers.Run(tpDevices, task, errors);
        for (auto error : errors) if (error) std::rethrow_exception(error);
    };
    ReorderTensorParallelServingCache(batch);
    if (!tpPagedCaches.empty() && tpServingState && !tpServingState->preparing) {
        auto &serving = *tpServingState;
        const bool reuseAll = CanReuseTensorParallelServingCache(batch, false);
        const auto retained = reuseAll ? std::vector<unsigned char>() : ReusableTensorParallelServingRows(batch, false);
        std::vector<int> growing;
        for (int row = 0; row < sequences; ++row) {
            if (!reuseAll && (row >= (int)retained.size() || !retained[row])) continue;
            const int past = key(row, 0).dims[1];
            // A full SWA ring is stable. Only the physical page lists need
            // extending at this boundary; tensor/table addresses stay fixed.
            if (past >= serving.capacityLimits[row] && past >= window) growing.push_back(row);
        }
        if (!growing.empty()) {
            std::vector<uint64_t> changes(tpDevices.size(), 0);
            std::vector<std::vector<int>> limits(tpDevices.size(), std::vector<int>(growing.size(), INT_MAX));
            runRanks([&](int rank) {
                FastllmCudaSetDevice(tpDevices[rank]);
                std::vector<PageTableUpdate> pendingPageTables;
                try {
                    for (size_t i = 0; i < growing.size(); ++i) {
                        const int row = growing[i], next = key(row, 0).dims[1] + 1;
                        for (int layer = 0; layer < block_cnt; ++layer) if (!slidingLayers[layer])
                        for (int part = 0; part < 2; ++part) {
                            Data &root = part ? value(row, layer) : key(row, layer);
                            Data &local = *root.multiDeviceDatas.at(tpDevices[rank]);
                            changes[rank] += PreparePagedCache(local,
                                *tpPagedCaches[rank][layer * 2 + part], next, &pendingPageTables);
                            limits[rank][i] = std::min(limits[rank][i],
                                (int)local.pageIndex.size() * local.pageLen);
                        }
                    }
                } catch (...) {
                    // Preserve completed cache updates if a later allocation fails.
                    UploadPagedCacheTables(pendingPageTables);
                    throw;
                }
                UploadPagedCacheTables(pendingPageTables);
            });
            for (size_t i = 0; i < growing.size(); ++i) {
                int limit = INT_MAX;
                for (const auto &rankLimits : limits) limit = std::min(limit, rankLimits[i]);
                serving.capacityLimits[growing[i]] = limit;
            }
            // Account only for our own page updates. Other layout changes must
            // still fail the epoch check; request identities are checked separately.
            for (auto count : changes) serving.cacheEpoch += count;
        }
    }
    const bool verify = capture && capture->verifying;
    if (verify && batch) {
        int longest = 0;
        for (int i = 0; i < batch->Size(); ++i)
            if (batch->Key(i, 0).dims.size() == 3)
                longest = std::max(longest, batch->Key(i, 0).dims[1] + batch->lengths[i]);
        const int bound = preparingGraphs && draftPrepareCapacity > 0 ? draftPrepareCapacity : longest;
        const int capacity = bound < indexTopK ? indexTopK - 1 :
            (int)std::min<int64_t>(max_positions, ((int64_t)bound + 4095) / 4096 * 4096);
        auto it = std::find_if(tpBatchVerifyGraphs.begin(), tpBatchVerifyGraphs.end(),
            [&](const auto &state) { return state->sequenceRows == batch->lengths && state->lookupCapacity == capacity; });
        if (it != tpBatchVerifyGraphs.end()) tpBatchVerifyState = *it;
        else {
            tpBatchVerifyState = std::make_shared<TPDecodeState>();
            tpBatchVerifyState->lookupCapacity = capacity;
            if (preparingGraphs) tpBatchVerifyGraphs.push_back(tpBatchVerifyState);
        }
    }
    struct RestoreState {
        std::shared_ptr<TPDecodeState> &active, &saved;
        bool swapped;
        ~RestoreState() { if (swapped) active.swap(saved); }
    } restore{tpDecodeState, batch ? (verify ? tpBatchVerifyState : tpBatchState) : tpVerifyState, verify || batch};
    if (restore.swapped) tpDecodeState.swap(restore.saved);
    std::vector<int *> localCacheLengths;
    // Validate the captured graph and prepare only growing/shared page tails.
    // Changed layouts and graph misses retain the complete preparation below.
    const bool reuseVerificationCache = verify && batch && tpDecodeState && tpDecodeState->captured &&
        PrepareTensorParallelDecode(inputIds, kv, true, compact ? *selection : fullLogits,
            localCacheLengths, batch, capture->collectHidden, true);
    const bool reuseServingCache = CanReuseTensorParallelServingCache(batch);
    const bool prepareCache = !reuseServingCache && !reuseVerificationCache;
    const auto retained = !prepareCache ? std::vector<unsigned char>() : ReusableTensorParallelServingRows(batch);
    auto reuseRow = [&](int row) {
        return !prepareCache || (row < (int)retained.size() && retained[row]);
    };
    // Invalidate before mutation, including failures during cache allocation.
    // Requests absent from the serving plan do not invalidate surviving rows.
    if (prepareCache)
    for (int sequence = 0; sequence < sequences; ++sequence)
        if (!reuseRow(sequence)) InvalidateTensorParallelCache(&key(sequence, 0));
    if (prepareCache)
    for (int sequence = 0; sequence < sequences; ++sequence) if (!reuseRow(sequence))
    for (int layer = 0; layer < block_cnt; ++layer) {
        for (Data *cache : {&key(sequence, layer), &value(sequence, layer)}) {
            cache->dataType = LayerKVType(layer);
            cache->UpdateUnitSize();
            cache->kvCacheFp8Indexer = !HasSeparateIndexer() && cache == &key(sequence, layer) && !slidingLayers[layer] && fp8IndexerCache;
            const int owner = indexerLayerSharding && !slidingLayers[layer]
                ? tpDevices[IndexerOwnerRank(layer)] : -1;
            for (auto &entry : cache->multiDeviceDatas)
                entry.second->kvCacheFp8Indexer = cache->kvCacheFp8Indexer &&
                    (!indexerLayerSharding || entry.first == owner);
            if (cache->multiDeviceData && cache->dataDevice == DataDevice::CUDA) continue;
            AssertInFastLLM(cache->dims.empty(), "Naive TP does not restore CPU KV archives.");
            cache->dataDevice = DataDevice::CUDA;
            cache->multiDeviceData = true;
            cache->dataDeviceIds = tpDevices;
            cache->isKVCache = true;
            for (int rank = 0; rank < (int)tpDevices.size(); ++rank) {
                const int device = tpDevices[rank];
                if (cache->multiDeviceDatas.count(device)) continue;
                Data *local = new Data(LayerKVType(layer));
                local->kvCacheFp8Indexer = cache->kvCacheFp8Indexer && HasLocalIndexer(layer, rank);
                local->dataDevice = DataDevice::CUDA;
                local->dataDeviceIds = {device};
                local->isKVCache = true;
                cache->multiDeviceDatas[device] = local;
            }
        }
    }
    if (sparseKv && prepareCache) {
        for (int sequence = 0; sequence < sequences; ++sequence) if (!reuseRow(sequence)) {
            std::vector<std::pair<Data *, Data *>> roots;
            for (int layer = 0; layer < block_cnt; ++layer)
                roots.emplace_back(&key(sequence, layer), &value(sequence, layer));
            AttachSparseKv(roots);
        }
    }
    if (!tpPagedCaches.empty() && !(tpServingState && tpServingState->preparing) && prepareCache) {
        // Own only rank-local page references. The generic prefix restore's
        // root is a borrowed view of rank zero; publish the model's packed
        // global shape without releasing that view a second time.
        for (int sequence = 0; sequence < sequences; ++sequence) if (!reuseRow(sequence))
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (slidingLayers[layer]) continue;
            for (int part = 0; part < 2; ++part) {
                Data &root = part ? value(sequence, layer) : key(sequence, layer);
                const int past = root.dims.empty() ? 0 : root.dims[1];
                const int width = full.kvHeads * (part ? full.valueDim : full.headDim) + (!part ? PackedIndexerWidth() : 0);
                root.isPagedKVCache = false;
                root.pagedKVCacheData = nullptr;
                root.pageIndex.clear();
                if (root.dataDevice == DataDevice::CUDA) root.Resize({1, past, width});
                root.expansionDims = {1, std::min(max_positions,
                    tpPagedCaches[0][layer * 2 + part]->maxPages * GetPageLen()), width};
            }
        }
        runRanks([&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            for (int sequence = 0; sequence < sequences; ++sequence) if (!reuseRow(sequence))
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (slidingLayers[layer]) continue;
                for (int part = 0; part < 2; ++part) {
                    Data &root = part ? value(sequence, layer) : key(sequence, layer);
                    const int next = root.dims[1] + (batch ? batch->lengths[sequence] : inputIds.dims[1]);
                    PreparePagedCache(*root.multiDeviceDatas.at(tpDevices[rank]),
                        *tpPagedCaches[rank][layer * 2 + part], next, nullptr, &key(sequence, 0));
                }
            }
        });
    }
    if (sparseKv && (!batch || !batch->Decode())) {
        const int prefillLength = batch ? *std::max_element(batch->lengths.begin(), batch->lengths.end()) : inputIds.dims[1];
        runRanks([&](int rank) { PrepareSwaPrefillWorkspace(rank, prefillLength); });
    }
    // CPU embedding uses the shared worker pool; compute it once on the
    // caller instead of concurrently entering that pool from every rank.
    if (trace) trace->Mark("tp_kv_prepare_ms");
    Data embedding;
    if (!GetCudaEmbedding() || GetLowMemMode())
        Embedding(inputIds, weight["model.embed_tokens.weight"], embedding);
    if (trace) trace->Mark("embedding_ms");
    auto linearizeVerifyRing = [&]() {
        runRanks([&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            for (int sequence = 0; sequence < sequences; ++sequence) {
                const int past = key(sequence, 0).dims.empty() ? 0 : key(sequence, 0).dims[1];
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (slidingLayers[layer]) FastllmCudaNaiveSwaCacheLayout(
                        *key(sequence, layer).multiDeviceDatas.at(tpDevices[rank]),
                        *value(sequence, layer).multiDeviceDatas.at(tpDevices[rank]), past, false);
            }
        });
    };
    // Single-row target forwards may also need draft features (for example,
    // constrained decoding); keep this path eligible for graph replay.
    // The scheduler-owned plan already owns these pointers for this replay.
    // Reuse its vector as well, avoiding an O(batch * layers * ranks) copy.
    auto &cacheLengths = reuseServingCache ? tpServingState->cacheLengths : localCacheLengths;
    bool graphDecode = reuseVerificationCache || PrepareTensorParallelDecode(inputIds, kv, verify,
        compact ? *selection : fullLogits, cacheLengths, batch, capture && capture->collectHidden);
    if (capture && capture->prepareDraft) {
        bool composite=graphDecode && tpDecodeState->captured && !tpDecodeState->disabled &&
            capture->draftInputs.size()==tpDevices.size()*(size_t)sequences;
        for (size_t rank=0; composite && rank<tpDevices.size(); ++rank) {
            const auto &r=*tpDecodeState->ranks[rank];
            composite=r.draftVerification && r.draftFused==capture->draftFused &&
                r.draftHidden==capture->draftInputs[rank*sequences].hidden &&
                capture->draftInputs[rank*sequences].inputReady;
        }
        capture->compositeDraft=composite;
        if (!composite) capture->prepareDraft();
        capture->prepareDraft={};
    }
    if (capture && !capture->draftInputs.empty()) {
        AssertInFastLLM(verify && capture->borrowOutputs && capture->selection && capture->selection->cudaLogits &&
            capture->draftInputs.size() == tpDevices.size()*(size_t)sequences,
            "Invalid pipelined verification batch.");
        for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
            int inputRows = 0;
            for (int sequence = 0; sequence < sequences; ++sequence) {
                const auto &input = capture->draftInputs[rank*sequences+sequence];
                const int expected = batch ? batch->lengths[sequence] : rows;
                AssertInFastLLM(input.rows >= 2 && input.rows <= 8 && input.rows == expected,
                    "Invalid pipelined verification prefix.");
                inputRows += input.rows;
            }
            AssertInFastLLM(inputRows == rows, "Invalid pipelined verification row count.");
        }
        if (!graphDecode || !tpDecodeState->captured || tpDecodeState->disabled) {
            // A changed cache/layout may reject replay after admission. Recover
            // the real IDs before the eager path; placeholder IDs must never run.
            AssertInFastLLM(inputIds.dataDevice == DataDevice::CPU && inputIds.dataType == FLOAT32 && inputIds.cpuData,
                "Pipelined fallback requires owned host input storage.");
            FastllmCudaSetDevice(tpDevices.front());
            int offset = 0;
            for (int row = 0; row < sequences; ++row) {
                const auto &input = capture->draftInputs[row];
                FastllmCudaCurrentThreadStreamWaitEvent(input.ready);
                int64_t tokens[8];
                FastllmCudaCopyFromDeviceToHost(tokens,const_cast<int64_t *>(input.tokens),input.rows*sizeof(int64_t));
                for (int i = 0; i < input.rows; ++i) ((float*)inputIds.cpuData)[offset+i] = tokens[i];
                offset += input.rows;
            }
            capture->draftInputs.clear();
        }
    }
    const int swaHeads = sliding.heads / tpDevices.size();
    const int swaKvHeads = std::max(1, sliding.kvHeads / (int)tpDevices.size());
    const bool eagerRingVerify = verify && window == 128 && sliding.headDim == 192 &&
        sliding.valueDim == 128 && (tpDevices.size() == 1 || swaHeads < 64 || swaHeads / swaKvHeads != 8) &&
        (batch ? std::all_of(batch->lengths.begin(), batch->lengths.end(),
            [](int count) { return count > 0 && count <= 8; }) : rows > 0 && rows <= 8);
    bool ringVerify = verify && tpSwaRingCache && (graphDecode || eagerRingVerify);
    if (ringVerify) {
        for (int sequence = 0; sequence < sequences; ++sequence)
        for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer])
            for (int device : tpDevices)
                for (const Data *cache : {key(sequence, layer).multiDeviceDatas.at(device),
                                         value(sequence, layer).multiDeviceDatas.at(device)})
                    ringVerify = ringVerify && cache->expansionDims.size() == 3 &&
                        cache->expansionDims[1] >= window + (batch ? batch->lengths[sequence] : rows);
    }
    if (verify && tpSwaRingCache && !ringVerify) linearizeVerifyRing();
    if (graphDecode && verify)
        for (auto &rank : tpDecodeState->ranks) rank->features.ringVerify = ringVerify;
    // Retain each rank's scratch and communication addresses per execution mode.
    // The existing collective registration still validates the complete tuple.
    if (capture && capture->verifying && tpVerifyWorkspaces.empty()) {
        for (size_t rank = 0; rank < tpDevices.size(); ++rank)
            tpVerifyWorkspaces.emplace_back(new TargetWorkspace());
    }
    if (batch && tpBatchWorkspaces.empty()) {
        for (size_t rank = 0; rank < tpDevices.size(); ++rank)
            tpBatchWorkspaces.emplace_back(new TargetWorkspace());
    }
    std::vector<PrefixSnapshots> prefixes(sequences);
    bool recording = false;
    if (saveHistoryChat && !verify && (!draftEnabled ||
        (capture && capture->collectHidden && inputIds.dims[1] > 1))) {
        for (int sequence = 0; sequence < sequences; ++sequence) {
            const Data &first = key(sequence, 0);
            prefixes[sequence] = BeginPrefixSnapshots(first, first.dims.empty() ? 0 : first.dims[1],
                batch ? batch->lengths[sequence] : inputIds.dims[1]);
            recording = recording || !prefixes[sequence].empty();
        }
    }
    std::vector<TargetCapture> captures(capture || recording ? tpDevices.size() : 0);
    for (int rank = 0; rank < (int)captures.size(); ++rank) {
        captures[rank].verifying = verify;
        captures[rank].borrowOutputs = capture && capture->borrowOutputs;
        captures[rank].ringVerify = ringVerify;
        // EP prefill collectives must see the same feature requirement on every rank.
        // RunTarget keeps the actual feature copies on rank zero.
        captures[rank].collectHidden = capture && capture->collectHidden;
        if (capture && !capture->draftInputs.empty())
            captures[rank].draftInputs.assign(capture->draftInputs.begin()+rank*sequences,
                capture->draftInputs.begin()+(rank+1)*sequences);
        captures[rank].compositeDraft=capture && capture->compositeDraft;
        if (recording) captures[rank].prefixes = prefixes;
    }
    std::vector<Data> logits(compact || cudaSampling ? 0 : tpDevices.size());
    std::vector<float> candidates(compact ? tpDevices.size() * rows * count * 2 : 0);
    // Reuse one root-device matrix across model and sampler graphs. Sampling
    // parameters/RNG live in device buffers and are rebound on request changes.
    // Captured heads retain the serving allocation, never the resizable
    // verification/prefill buffer. A logical view cannot relocate its backing.
    const bool servingLogits = cudaSampling && tpServingState && tpServingState->sampling &&
        rows <= tpServingState->sampling->Capacity();
    Data samplingView;
    if (servingLogits) {
        samplingView.FakeFrom(tpServingState->samplingLogits, 0);
        samplingView.Resize({rows, vocab});
    }
    Data &cudaLogits = servingLogits ? samplingView : tpSamplingLogits;
    if (cudaSampling && !servingLogits) {
        FastllmCudaSetDevice(tpDevices[0]);
        cudaLogits.ToDevice(DataDevice::CUDA, {tpDevices[0]}, false);
        cudaLogits.Resize({rows, vocab});
        cudaLogits.Allocate(false);
    }

    if (trace) trace->Mark("graph_setup_ms");
    auto forwardRanks = [&](bool measured = false) {
        const bool asyncGather = cudaSampling && graphDecode && !preparingGraphs &&
            (!tpServingState || !tpServingState->preparing) && tpDecodeState->captured &&
            std::all_of(tpDecodeState->ranks.begin(), tpDecodeState->ranks.end(),
                [](const auto &rank) { return rank->storage->gatherReady != nullptr; });
        runRanks([&](int rank) {
            InferenceTimingEvents *events = nullptr;
            inference_trace::Clock::time_point rankStart;
            if (measured && trace) {
                FastllmCudaSetDevice(tpDevices[rank]);
                static thread_local std::unique_ptr<InferenceTimingEvents> timing;
                if (!timing) timing.reset(new InferenceTimingEvents());
                events = timing.get();
                rankStart = inference_trace::Clock::now();
                FastllmCudaEventRecordCurrentThread(events->begin);
            }
            Data local = ForwardSingleGPU(rank, inputIds, positions, kv, config,
                                          embedding.dims.empty() ? nullptr : &embedding,
                                          captures.empty() ? nullptr : &captures[rank],
                                          compact ? candidates.data() + (size_t)rank * rows * count * 2 : nullptr,
                                          compact || cudaSampling ? selection : nullptr, batch);
            if (events) FastllmCudaEventRecordCurrentThread(events->modelEnd);
            if (cudaSampling && !local.dims.empty()) {
                const auto range = tpVocabRanges[rank];
                const size_t width = (range.second - range.first) * sizeof(float);
                AssertInFastLLM(local.dataDevice == DataDevice::CUDA &&
                    local.Count(0) == (uint64_t)rows * (range.second - range.first),
                    "Naive CUDA sampling: invalid shard output.");
                // Queue the peer write after this rank's graph on the same
                // stream. All shards complete before root-device sampling.
                const bool direct = servingLogits && graphDecode &&
                    tpDecodeState->ranks[rank]->directSamplingLogits;
                if ((!tpServingState || tpServingState->pipelineInputSlot < 0) && !direct)
                AssertInFastLLM(FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
                    (float *)cudaLogits.cudaData + range.first, (size_t)vocab * sizeof(float),
                    local.cudaData, width, width, rows), "Naive CUDA sampling: logits copy failed.");
                if (events) FastllmCudaEventRecordCurrentThread(events->end);
                if (asyncGather)
                    FastllmCudaEventRecordCurrentThread(tpDecodeState->ranks[rank]->storage->gatherReady);
                else FastllmCudaSyncCurrentThreadStream();
            } else {
                if (!compact && !cudaSampling) logits[rank].CopyFrom(local);
                if (events) FastllmCudaEventRecordCurrentThread(events->end);
            }
            if (events) {
                auto waitStart = inference_trace::Clock::now();
                FastllmCudaEventSynchronize(events->end);
                auto &result = trace->ranks[rank];
                result.device = tpDevices[rank];
                result.observerWaitMs = inference_trace::Milliseconds(waitStart, inference_trace::Clock::now());
                result.modelGpuMs = FastllmCudaEventElapsedTime(events->begin, events->modelEnd);
                result.gatherGpuMs = FastllmCudaEventElapsedTime(events->modelEnd, events->end);
                result.wallMs = inference_trace::Milliseconds(rankStart, inference_trace::Clock::now());
            }
        });
        if (asyncGather) {
            // Rank zero is also a worker with its own per-thread stream.
            // Wait on every producer from the sampling stream; CPU workers
            // only need to finish submitting, never to wait for GPU execution.
            FastllmCudaSetDevice(tpDevices.front());
            for (const auto &rank : tpDecodeState->ranks) {
                if (capture && capture->deferOutputWait)
                    capture->outputReady.push_back(rank->storage->gatherReady);
                else FastllmCudaCurrentThreadStreamWaitEvent(rank->storage->gatherReady);
            }
        }
    };
    if (graphDecode && !tpDecodeState->disabled && tpDecodeState->warmed && !tpDecodeState->captured &&
        ((preparingGraphs && draftCapturing) || (tpServingState && tpServingState->preparing && tpServingState->capturing))) {
        auto &state = *tpDecodeState;
        state.mode = TPDecodeState::Prepare;
        forwardRanks();
        // Resolve sentinels on all devices before beginning any capture.
        runRanks([&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            state.ranks[rank]->ok = FastllmCudaGraphPrepareCaptureDevice();
        });
        bool ok = std::all_of(state.ranks.begin(), state.ranks.end(),
                             [](const auto &r) { return r->ok; });
        bool pool = ok && FastllmCudaGraphMemoryPoolBegin();
        if (pool) {
            runRanks([&](int rank) {
                FastllmCudaSetDevice(tpDevices[rank]);
                FastllmCudaClearThreadError();
                state.ranks[rank]->ok = FastllmCudaGraphBeginCapture();
            });
            ok = std::all_of(state.ranks.begin(), state.ranks.end(),
                             [](const auto &r) { return r->ok; });
            if (ok) {
                state.mode = TPDecodeState::Capture;
                forwardRanks();
            } else {
                // Every successful begin is ended on its owning worker.
                runRanks([&](int rank) {
                    if (state.ranks[rank]->ok) {
                        FastllmCudaSetDevice(tpDevices[rank]);
                        FastllmCudaGraphEndCapture(&state.ranks[rank]->graph);
                    }
                    state.ranks[rank]->ok = false;
                });
            }
            ok = FastllmCudaGraphMemoryPoolEnd(state.reservedPointers) && ok;
            ok = ok && std::all_of(state.ranks.begin(), state.ranks.end(),
                                   [](const auto &r) { return r->ok && r->graph; });
            if (ok) {
                runRanks([&](int rank) {
                    FastllmCudaSetDevice(tpDevices[rank]);
                    auto &r = *state.ranks[rank];
                    r.ok = FastllmCudaGraphInstantiate(r.graph, &r.exec);
                    if (r.ok && r.selectionGraph) {
                        const void *children[]{r.graph, r.selectionGraph};
                        void *combined = nullptr;
                        if (!FastllmCudaGraphCompose(children, 2, &combined, &r.selectionExec)) {
                            FastllmCudaClearLastError(); FastllmCudaClearThreadError();
                        }
                        if (combined) FastllmCudaGraphDestroy(combined);
                    }
                });
                ok = std::all_of(state.ranks.begin(), state.ranks.end(),
                                 [](const auto &r) { return r->ok && r->exec; });
            }
        } else ok = false;
        if (!ok) {
            // Capture has not executed the token or committed KV metadata.
            // All ranks agree on fallback before any graph is launched.
            // Drop partial graphs and their pool pins before eager needs the
            // same scratch. A disabled cache must not retain failed captures.
            state.ClearGraphs();
            state.disabled = true;
            state.preparedEager = state.active = verify;
            runRanks([&](int rank) {
                FastllmCudaSetDevice(tpDevices[rank]);
                FastllmCudaClearLastError();
                FastllmCudaClearThreadError();
            });
            fprintf(stderr, "[Fastllm] Naive TP decode graph capture failed; using eager for this cache.\n");
            // Verification already completed warmup with these exact kernels.
            // Keep its workspace on fallback; the generic path would allocate
            // a second activation/logits set after the KV pool was budgeted.
            graphDecode = state.preparedEager;
            if (!graphDecode && ringVerify && !eagerRingVerify) {
                // Capture did not execute any writes. Unsupported eager shapes require
                // the chronological prefix, including on a failed capture.
                linearizeVerifyRing();
                ringVerify = false;
            }
        } else {
            state.captured = true;
            state.replicatedLmHead = !state.ranks.empty() && std::all_of(state.ranks.begin(), state.ranks.end(),
                [](const auto &r) { return r->replicatedLmHead; });
        }
    }
    // Startup uses borrowed descriptor-only caches, not normal request-owned
    // pages. A failed shape is simply unavailable; eager fallback starts with
    // real requests after preparation, never with this private warmup backing.
    if (!graphDecode && tpServingState && tpServingState->preparing) return Data();
    if (!graphDecode || verify)
        for (int sequence = 0; sequence < sequences; ++sequence) {
            // Verification invalidates the serving plan's logical lengths.
            // Preserve only this forward's validated physical bindings, and
            // only when the identity still matches before our own update.
            if (reuseVerificationCache && tpDecodeState->verificationBindings.valid) {
                auto &bindings = tpDecodeState->verificationBindings;
                std::lock_guard<std::mutex> guard(tpRequestMutex);
                const Data *root = &key(sequence, 0);
                auto it = tpRequestIds.find(root);
                if (bindings.requests.size() != (size_t)sequences || bindings.requests[sequence] != root ||
                    it == tpRequestIds.end() || bindings.identities[sequence] != it->second)
                    bindings.valid = false;
                if (it != tpRequestIds.end()) {
                    it->second = ++tpNextRequestId;
                    if (bindings.valid) bindings.identities[sequence] = it->second;
                } else tpCacheEpoch.fetch_add(1, std::memory_order_relaxed);
            } else InvalidateTensorParallelCache(&key(sequence, 0));
        }
    if (!graphDecode && !tpKVPool.empty()) {
        // Graph preparation already validates every rank's existing capacity.
        // Eager paths must finish all KV allocations before any collective, so
        // one exhausted rank cannot leave the others waiting in all-reduce.
        struct Reservation { Data *cache; int capacity, width, indexerLayer; const Data *requestKey; };
        std::vector<Reservation> reservations;
        for (int sequence = 0; sequence < sequences; ++sequence) {
            const int length = batch ? batch->lengths[sequence] : inputIds.dims[1];
            const int reserve = CacheReserveCapacity(batch ? batch->Config(sequence) : config);
            for (int layer = 0; layer < block_cnt; ++layer) {
                const auto &cfg = slidingLayers[layer] ? sliding : full;
                for (Data *cache : {&key(sequence, layer), &value(sequence, layer)}) {
                    const int64_t past = cache->dims.empty() ? 0 : cache->dims[1];
                    const int64_t wanted = slidingLayers[layer] && !tpSwaPrefillWorkspaces.empty()
                        ? window + (draftEnabled ? draftBlock : 0) : std::max<int64_t>(past + length,
                            slidingLayers[layer] ? std::min<int64_t>(reserve, (int64_t)window - 1 + length) : reserve);
                    if (cache->expansionDims.size() == 3 && cache->expansionDims[1] >= wanted) continue;
                    const bool isValue = cache == &value(sequence, layer);
                    const int width = std::max(1, cfg.kvHeads / (int)tpDevices.size()) *
                        (isValue ? cfg.valueDim : cfg.headDim);
                    reservations.push_back({cache,
                        (int)std::min<int64_t>(INT_MAX, (wanted + 127) / 128 * 128), width,
                        isValue ? -1 : layer, &key(sequence, 0)});
                }
            }
        }
        const int prefillLength = batch
            ? *std::max_element(batch->lengths.begin(), batch->lengths.end()) : inputIds.dims[1];
        const bool growScratch = std::any_of(tpSwaPrefillWorkspaces.begin(), tpSwaPrefillWorkspaces.end(),
            [&](const auto &workspace) {
                for (const Data *data : {&workspace.first, &workspace.second})
                    if (!data->cudaData || data->expansionDims.empty() ||
                        data->expansionDims[1] < (int64_t)window - 1 + prefillLength) return true;
                return false;
            });
        if (!reservations.empty() || growScratch) runRanks([&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            if (growScratch) PrepareSwaPrefillWorkspace(rank, prefillLength);
            for (const auto &item : reservations)
                ReserveCache(*item.cache->multiDeviceDatas.at(tpDevices[rank]), item.capacity,
                    item.width + (item.indexerLayer < 0 ? 0 : LocalIndexerCacheWidth(item.indexerLayer, rank)), true, item.requestKey);
        });
    }
    if (graphDecode)
        tpDecodeState->mode = tpDecodeState->captured ? TPDecodeState::Replay : TPDecodeState::Warm;
    if (capture) capture->ringVerify = ringVerify;
    for (auto &rankCapture : captures) rankCapture.ringVerify = ringVerify;
    if (trace) {
        trace->mode = graphDecode && !tpDecodeState->preparedEager
            ? (tpDecodeState->captured
                ? (tpServingState && tpServingState->pipelineInputSlot >= 0 ? "cuda_graph_pipeline" : "cuda_graph")
                : "graph_warmup") : "eager";
        trace->Mark("graph_capture_reserve_ms");
    }
    std::vector<std::vector<void *>> sharedPointers;
    if (graphDecode && verify && batch && tpDecodeState->dynamicCache &&
        tpDecodeState->mode == TPDecodeState::Warm)
        for (const auto &rank : tpDecodeState->ranks) sharedPointers.push_back(rank->storage->Pointers());
    forwardRanks(true);
    if (!sharedPointers.empty()) {
        bool changed = false;
        for (size_t rank = 0; rank < sharedPointers.size(); ++rank)
            changed = changed || sharedPointers[rank] != tpDecodeState->ranks[rank]->storage->Pointers();
        if (changed) for (auto &other : tpBatchVerifyGraphs)
            if (other != tpDecodeState) other->ClearGraphs();
    }
    if (trace) trace->Mark("tp_execute_ms");
    bool committedRootMetadata = false;
    if (graphDecode) {
        const size_t localSlots = (size_t)sequences * block_cnt * tpDevices.size() * 2;
        // Commit root and rank lengths in a single traversal.
        committedRootMetadata =
            cacheLengths.size() == localSlots + (size_t)sequences * block_cnt * 2;
        tpDecodeState->warmed = true;
        if (!std::all_of(tpDecodeState->ranks.begin(), tpDecodeState->ranks.end(),
                         [](const auto &r) { return r->ok; })) {
            // Warmup already executed this token. Commit its KV metadata below,
            // then use eager on the next token instead of capturing host routes.
            tpDecodeState->disabled = true;
            fprintf(stderr, "[Fastllm] Naive TP MoE warmup used a graph-unsafe path; using eager for this cache.\n");
        }
        ForSequenceRanges(tpWorkers, tpDevices, sequences, true, [&](int begin, int end) {
            for (int sequence = begin; sequence < end; ++sequence) {
                int oldLength = key(sequence, 0).dims[1];
                const int queryRows = batch ? batch->lengths[sequence] : tpDecodeState->rows;
                int nextLength = oldLength + queryRows;
                const int lastPageLength = (nextLength - 1) % GetPageLen() + 1;
                // After a validated replay, a full SWA ring retains the same
                // host shape. Only full-attention lengths continue to grow.
                const bool stableSwa = reuseRow(sequence) && !verify && oldLength >= window;
                size_t slot = (size_t)sequence * block_cnt * tpDevices.size() * 2;
                // Graph kernels append/trim on the device. Commit host metadata once,
                // after every rank has submitted a successful warmup or replay.
                // Gather events order sampling and the following GPU handoff.
                for (int layer = 0; layer < block_cnt; ++layer) {
                    if (stableSwa && slidingLayers[layer]) {
                        slot += tpDevices.size() * 2;
                        continue;
                    }
                    int length = slidingLayers[layer]
                        ? (verify ? std::min(oldLength, window - 1) + queryRows
                                  : std::min(nextLength, window - 1)) : nextLength;
                    if (!cacheLengths.empty()) {
                        for (size_t i = 0; i < tpDevices.size() * 2; ++i) {
                            if (!verify && tpServingState && tpServingState->pageLengths[slot])
                                *tpServingState->pageLengths[slot] = lastPageLength;
                            *cacheLengths[slot++] = length;
                        }
                    } else for (int device : tpDevices)
                        for (Data *root : {&key(sequence, layer), &value(sequence, layer)}) {
                            Data &local = *root->multiDeviceDatas.at(device);
                            FastllmNaiveResizeKVLength(local, length, local.dims[2]);
                        }
                    if (committedRootMetadata) {
                        const size_t rootSlot = localSlots + ((size_t)sequence * block_cnt + layer) * 2;
                        *cacheLengths[rootSlot] = *cacheLengths[rootSlot + 1] = length;
                    }
                }
            }
        });
    }
    if (graphDecode && !tpServingState && !tpPagedCaches.empty()) {
        for (int sequence = 0; sequence < sequences; ++sequence)
        for (int layer = 0; layer < block_cnt; ++layer)
        for (Data *root : {&key(sequence, layer), &value(sequence, layer)})
        for (auto &entry : root->multiDeviceDatas) {
            Data &local = *entry.second;
            if (local.isPagedKVCache) local.lastPageLen = (local.dims[1] - 1) % local.pageLen + 1;
        }
    }
    if (graphDecode && recording) {
        // Copy only at page boundaries, outside every captured graph. Payloads
        // stay on device and retain exactly the stored BF16/FP8 bits.
        runRanks([&](int rank) {
            FastllmCudaSetDevice(tpDevices[rank]);
            PrefixWindowCopies copies;
            for (int sequence = 0; sequence < sequences; ++sequence)
                for (const auto &snapshot : prefixes[sequence])
                    for (int layer = 0; layer < block_cnt; ++layer) if (slidingLayers[layer]) {
                        Data &k = *key(sequence, layer).multiDeviceDatas.at(tpDevices[rank]);
                        Data &v = *value(sequence, layer).multiDeviceDatas.at(tpDevices[rank]);
                        int rows = std::min(snapshot->length, window - 1);
                        AppendPrefixWindowCopies(copies, *snapshot, rank, layer, k, v,
                            tpSwaRingCache ? snapshot->length - rows : k.dims[1] - rows, tpSwaRingCache);
                    }
            // Decode leaves every window resident until the next forward, so
            // submit all layers/requests together. Complete this rank's stream
            // before publishing snapshots or allowing their slots to be reused.
            copies.Submit();
            FastllmCudaSyncCurrentThreadStream();
        });
    }
    if (recording) for (int sequence = 0; sequence < sequences; ++sequence)
        FinishPrefixSnapshots(key(sequence, 0), prefixes[sequence],
            (batch ? batch->lengths[sequence] : inputIds.dims[1]) > 1);
    if (!committedRootMetadata) ForSequenceRanges(tpWorkers, tpDevices, sequences, graphDecode, [&](int begin, int end) {
        for (int sequence = begin; sequence < end; ++sequence)
        for (int layer = 0; layer < block_cnt; ++layer) {
            const auto &cfg = slidingLayers[layer] ? sliding : full;
            auto syncMeta = [&](Data &root, int width) {
                const Data &local = *root.multiDeviceDatas.at(tpDevices[0]);
                FastllmNaiveResizeKVLength(root, local.dims[1], width);
                if (root.expansionDims.size() == 3) {
                    root.expansionDims[0] = 1;
                    root.expansionDims[1] = local.expansionDims[1];
                    root.expansionDims[2] = width;
                } else root.expansionDims = {1, local.expansionDims[1], width};
            };
            syncMeta(key(sequence, layer), cfg.kvHeads * cfg.headDim + (slidingLayers[layer] ? 0 : PackedIndexerWidth()));
            syncMeta(value(sequence, layer), cfg.kvHeads * cfg.valueDim);
        }
    });
    if (capture) {
        capture->hidden = std::move(captures[0].hidden);
        if (RankDraftFeatures() && verify) {
            capture->rankHidden.resize(tpDevices.size());
            for (size_t rank = 1; rank < captures.size(); ++rank)
                capture->rankHidden[rank] = std::move(captures[rank].hidden);
        } else capture->rankHidden.clear();
        capture->prefixes = std::move(prefixes);
    }
    if (trace) trace->Mark("kv_commit_prefix_ms");
    if (isIntermediateChunkedPrefill) return Data();
    if (cudaSampling) {
        if (selection->cudaLogits) {
            FastllmCudaSetDevice(tpDevices.front());
            if (capture && capture->borrowOutputs) {
                // Data has no move constructor. A single-return view factory
                // permits NRVO independently of this function's owning returns.
                return [&]() {
                    Data output; output.FakeFrom(cudaLogits, 0); output.Resize(cudaLogits.dims);
                    return output;
                }();
            }
            return Data(cudaLogits);
        }
        const auto &configs = batch ? batch->configs : std::vector<GenerationConfig>{config};
        bool sampled = false;
        if (servingLogits && GetFastllmEnv().cudaGraph && !tpServingState->preparing &&
            tpServingState->sampling->Supports(rows) &&
            std::none_of(configs.begin(), configs.end(), [](const auto &c) {
                return c.tool_call_token_mask || c.tool_call_grammar || !c.tool_call_allowed_token_ids.empty();
            })) {
            std::vector<CudaDecodeSampling::Request> requests;
            {
                std::lock_guard<std::mutex> guard(tpRequestMutex);
                for (int row = 0; row < rows; ++row) {
                    const auto *requestKey = &key(row, 0);
                    auto found = tpSamplingRequestIds.find(requestKey);
                    // Direct Forward callers have no registered request lifetime.
                    // Keep their existing sampler instead of seeding from a
                    // potentially recycled host pointer.
                    if (found == tpSamplingRequestIds.end()) { requests.clear(); break; }
                    requests.push_back({found->second, (uint64_t)key(row, 0).dims[1],
                        configs[row].temperature, configs[row].top_p, std::max(1, configs[row].top_k)});
                }
            }
            const int slot = std::max(0, tpServingState->pipelineOutputSlot);
            sampled = !requests.empty() && tpServingState->sampling->Submit(requests, slot);
            if (sampled && tpServingState->pipelineOutputSlot < 0)
                selection->sampledTokens = tpServingState->sampling->Collect(slot);
            if (tpServingState->pipelineOutputSlot >= 0)
                AssertInFastLLM(sampled, "Naive decode pipeline sampling admission changed.");
        }
        if (!sampled) selection->sampledTokens = SampleCudaLogits(cudaLogits, configs);
        if (trace) trace->Mark("sampling_ms");
        return Data();
    }
    if (compact) {
        auto &output = selection->candidates;
        output.dataType = FLOAT32;
        output.Resize({rows, count * 2});
        output.Allocate();
        std::vector<std::pair<float, int>> choices;
        choices.reserve(tpDevices.size() * count);
        for (int row = 0; row < rows; ++row) {
            choices.clear();
            for (size_t rank = 0; rank < tpDevices.size(); ++rank) {
                const float *local = candidates.data() + (rank * rows + row) * count * 2;
                for (int k = 0; k < count; ++k)
                    if (local[k * 2] >= 0) choices.emplace_back(local[k * 2 + 1], (int)local[k * 2]);
            }
            auto better = [&](const auto &a, const auto &b) {
                return selection->greedy ? FastllmNaiveTop1Better(a.first, a.second, b.first, b.second) :
                    (a.first > b.first || (a.first == b.first && a.second < b.second));
            };
            int kept = std::min<int>(count, choices.size());
            std::partial_sort(choices.begin(), choices.begin() + kept, choices.end(), better);
            float *dst = (float *)output.cpuData + (size_t)row * count * 2;
            for (int k = 0; k < count; ++k) {
                dst[k * 2] = k < kept ? choices[k].second : 0;
                dst[k * 2 + 1] = k < kept ? choices[k].first : -INFINITY;
            }
        }
        return Data();
    }
    Data output(FLOAT32, {1, rows, vocab});
    output.Allocate();
    for (int r = 0; r < (int)tpDevices.size(); ++r) {
        auto range = tpVocabRanges[r];
        const int localVocab = range.second - range.first;
        for (int row = 0; row < rows; ++row)
            std::memcpy((float *)output.cpuData + (size_t)row * vocab + range.first,
                        (float *)logits[r].cpuData + (size_t)row * localVocab,
                        localVocab * sizeof(float));
    }
    return output;
#else
    return Data();
#endif
}

bool NaiveN05FlashModel::HasVerificationGraph(int sequences, int rows) const {
#ifdef USE_CUDA
    return GetFastllmEnv().cudaGraph && std::any_of(tpBatchVerifyGraphs.begin(), tpBatchVerifyGraphs.end(),
        [=](const auto &state) { return state->captured && !state->disabled &&
            state->sequenceRows.size() == (size_t)sequences &&
            std::all_of(state->sequenceRows.begin(), state->sequenceRows.end(), [=](int count) { return count == rows; }) &&
            state->ncclGeneration == FastllmGetNcclGeneration(); });
#else
    return false;
#endif
}

#ifdef USE_CUDA
struct NaiveN05FlashModel::DraftHeadState {
    int device;
    std::vector<int> devices;
    std::vector<std::unique_ptr<Executor>> executors;
    void *ready;
    std::vector<void *> done;
    explicit DraftHeadState(const std::vector<int> &ids)
        : device(ids.front()), devices(ids), executors(ids.size()), ready(FastllmCudaEventCreate()) {
        for (int id : ids) {
            FastllmCudaSetDevice(id);
            done.push_back(FastllmCudaEventCreate());
        }
        FastllmCudaSetDevice(device);
    }
    ~DraftHeadState() {
        const int previous = FastllmCudaGetDevice();
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            FastllmCudaSetDevice(devices[rank]);
            FastllmCudaEventDestroy(done[rank]);
        }
        FastllmCudaSetDevice(device);
        FastllmCudaEventDestroy(ready);
        FastllmCudaSetDevice(previous);
    }
};
#endif

Data NaiveN05FlashModel::RunDraftHead(Data &hidden) {
    GraphCaptureScope capturePolicy(preparingGraphs);
    // Separate branch-local return objects would copy the borrowed GPU logits.
    Data output;
    RunDraftHead(hidden, output);
    return output;
}

void NaiveN05FlashModel::RunDraftHead(Data &hidden, Data &output) {
#ifdef USE_CUDA
    // The generic head shares its staging buffers with the sharded DP projection.
    if (CanShardDraftHead()) JoinDraftHeadLookahead();
#endif
    if (tpDevices.size() <= 1) {
        Data &head = DraftWeight("lm_head.weight");
        if (hidden.dims[1] > 1) MatMulTransB(hidden, head, output);
        else Linear(hidden, head, Data(), output);
        return;
    }
#ifdef USE_CUDA
    const int rows = hidden.dims[1], vocab = weight["lm_head.weight"].dims[0];
    const int owner = tpDevices.front();
    if (hidden.dataType == BFLOAT16 && hidden.dataDevice == DataDevice::CUDA &&
        hidden.dataDeviceIds == std::vector<int>{owner} && FastllmCudaPeerAccessInit(tpDevices)) {
        // Keep the shared vocabulary shards on their ranks. The owner publishes
        // its hidden rows once, and ranks copy their logits directly into disjoint
        // columns of the owner's result, without a full CPU round trip.
        FastllmCudaSetDevice(owner);
        if (tpDraftHeadInputs.empty()) {
            tpDraftHeadInputs.resize(tpDevices.size());
            tpDraftHeadLogits.resize(tpDevices.size());
        }
        tpDraftHeadOutput.dataType = BFLOAT16;
        tpDraftHeadOutput.UpdateUnitSize();
        tpDraftHeadOutput.Resize({1, rows, vocab});
        tpDraftHeadOutput.ToDevice(DataDevice::CUDA, std::vector<int>{owner}, false);
        tpDraftHeadOutput.Allocate(false);
        // TP devices stay fixed after weight registration.
        if (!tpDraftHeadState)
            tpDraftHeadState = std::make_shared<DraftHeadState>(tpDevices);
        auto &state = *tpDraftHeadState;
        FastllmCudaEventRecordCurrentThread(state.ready);
        std::vector<std::exception_ptr> errors(tpDevices.size());
        tpWorkers.Run(tpDevices, [&](int rank) {
            const int device = tpDevices[rank];
            FastllmCudaSetDevice(device);
            // Workers retain their dispatcher; its operator registry is
            // independent of the hidden rows and vocabulary shard contents.
            auto &executor = state.executors[rank];
            if (!executor) {
                executor = std::make_unique<Executor>();
                executor->SetFirstDevice("cuda:" + std::to_string(device));
            }
            struct Restore {
                void *previous;
                ~Restore() { SetCurrentThreadExecutor(previous); }
            } restore{GetExecutor()};
            SetCurrentThreadExecutor(executor.get());
            Data &input = tpDraftHeadInputs[rank], &logits = tpDraftHeadLogits[rank];
            input.dataType = BFLOAT16;
            input.UpdateUnitSize();
            input.Resize(hidden.dims);
            input.ToDevice(DataDevice::CUDA, std::vector<int>{device}, false);
            input.Allocate(false);
            FastllmCudaCurrentThreadStreamWaitEvent(state.ready);
            AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(device, input.cudaData,
                owner, hidden.cudaData, hidden.GetBytes()), "Naive draft head input copy failed.");
            Data &head = *weight["lm_head.weight"].multiDeviceDatas.at(device);
            if (rows > 1) MatMulTransB(input, head, logits);
            else Linear(input, head, Data(), logits);
            const auto range = tpVocabRanges[rank];
            const size_t bytes = (range.second - range.first) * sizeof(uint16_t);
            AssertInFastLLM(FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(
                (uint16_t *)tpDraftHeadOutput.cudaData + range.first, vocab * sizeof(uint16_t),
                logits.cudaData, bytes, bytes, rows), "Naive draft head logits copy failed.");
            FastllmCudaEventRecordCurrentThread(state.done[rank]);
        }, errors);
        FastllmCudaSetDevice(owner);
        for (auto error : errors) if (error) std::rethrow_exception(error);
        for (auto event : state.done) FastllmCudaCurrentThreadStreamWaitEvent(event);
        // The round consumes this view before another head forward. Each
        // following forward publishes ready after those owner-stream reads,
        // so rank workers cannot overwrite the joined logits too early.
        output.FakeFrom(tpDraftHeadOutput, 0);
        output.Resize(tpDraftHeadOutput.dims);
        return;
    }
    // Copy once before workers consume the owner stream's result. Each worker
    // owns its inputs and the existing vocabulary shard; no extra full head.
    Data host(hidden);
    host.ToDevice(DataDevice::CPU);
    std::vector<Data> logits(tpDevices.size());
    std::vector<std::exception_ptr> errors(tpDevices.size());
    tpWorkers.Run(tpDevices, [&](int rank) {
        const int device = tpDevices[rank];
        FastllmCudaSetDevice(device);
        Executor executor;
        executor.SetFirstDevice("cuda:" + std::to_string(device));
        struct Restore {
            void *previous;
            ~Restore() { SetCurrentThreadExecutor(previous); }
        } restore{GetExecutor()};
        SetCurrentThreadExecutor(&executor);
        Data input(host);
        input.ToDevice(DataDevice::CUDA, std::vector<int>{device});
        Data &head = *weight["lm_head.weight"].multiDeviceDatas.at(device);
        if (rows > 1) MatMulTransB(input, head, logits[rank]);
        else Linear(input, head, Data(), logits[rank]);
        logits[rank].ToDevice(DataDevice::CPU);
    }, errors);
    for (auto error : errors) if (error) std::rethrow_exception(error);
    output.dataType = BFLOAT16; output.UpdateUnitSize();
    output.Resize({1, rows, vocab});
    output.Allocate();
    for (int rank = 0; rank < (int)tpDevices.size(); ++rank) {
        const auto range = tpVocabRanges[rank];
        const int localVocab = range.second - range.first;
        for (int row = 0; row < rows; ++row)
            std::memcpy((uint16_t *)output.cpuData + (size_t)row * vocab + range.first,
                        (uint16_t *)logits[rank].cpuData + (size_t)row * localVocab,
                        localVocab * sizeof(uint16_t));
    }
    ApplyDraftDevice();
    output.ToDevice(DataDevice::CUDA, std::vector<int>{tpDevices.front()});
#endif
}

#include "naive_n05_parallel_serving.inc"
#include "naive_n05_parallel.inc"

}
