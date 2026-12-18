#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
#include "../moe/fastllm-nvfp4-s884-prefill.h"
#endif
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
#include "basalt-i8.h"
#endif
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
#include "devices/cuda/qwen4-hc-prefill-sm120.h"
#endif
#if defined(FASTLLM_ENABLE_QWEN4_GDN_SM120) || defined(FASTLLM_ENABLE_QWEN4_GDN_SM89)
#include "devices/cuda/qwen4-resident-gdn.h"
#endif
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-hc-prefill-sm89.h"
#ifdef FASTLLM_ENABLE_QWEN4_W8A16_SM120
#include "devices/cuda/qwen4-w8a16-prefill-sm120.h"
#endif
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
#include "devices/cuda/fastllm-fp8-small-sm120.h"
#endif
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "../moe/fastllm-moe-gguf-resident.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "utils/kernel_registry.h"
#include "gguf.h"
#include "executor.h"
#include "utils.h"
#include <climits>

#ifndef USE_ROCM
bool FastllmCudaQwen4FusedRouter256Top8(const void *, const void *, void *, void *, int, int, float);
#endif

namespace fastllm::qwen4 {
bool SupportsBFloat16Reduction() { return FastllmCudaRuntimeArch() >= 80; }
bool PreferLongPrefillReuse() { return FastllmCudaRuntimeArch() == 75; }
bool KeepPackedQsaGate() { return FastllmCudaRuntimeArch() == 75; }
bool SupportsGdnConvPrefill(int sequence) {
    if (sequence < 128) return false;
    const int arch = FastllmCudaRuntimeArch();
    // Only the SM75 partial-tile recurrence has been validated.
    return arch >= 70 && (sequence % 64 == 0 || arch == 75);
}

void SelectPackedHyperWeights(const std::map<std::string, int> &devices, std::vector<ReadGGUFTask> &tasks) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (devices.size() > 1) return;
    std::string name;
    if (devices.empty()) {
        auto *executor = static_cast<Executor *>(GetExecutor());
        if (!executor) return;
        name = executor->GetFirstDeviceType();
    } else {
        name = devices.begin()->first;
    }
    if (name != "cuda" && name.compare(0, 5, "cuda:") != 0) return;
    std::map<int, int> ratios;
    const auto ids = ParseDeviceIds(name, "cuda", ratios);
    if (ids.size() > 1 || (!ids.empty() && (ids.front() < 0 || ids.front() >= FastllmCudaGetDeviceCount()))) return;
    CudaDeviceScope guard(ids);
    if (FastllmCudaRuntimeArch() != 75 || !DecodeFusion::Current().hasLocalKernels()) return;

    // Only pair matching backbone matrices. Keep the small four-row injection
    // in FP16 for the existing residual path, even when split from down_inject.
    using Rule = GGUFWeightReplaceRule;
    const std::string layers = "model.language_model.layers.";
    const std::string downSuffix = "input_mix_weight_down.weight";
    std::map<std::string, ReadGGUFTask *> weights;
    for (auto &t : tasks) {
        if (t.replaceType == Rule::GGUFWeightReplaceForceFP16 &&
            t.name.compare(0, layers.size(), layers) == 0 &&
            t.name.find("_hyper_connection.") != std::string::npos)
            weights.emplace(t.name, &t);
    }
    for (auto &[key, down] : weights) {
        if (!StringEndWith(key, downSuffix) || down->tensor.type != GGML_TYPE_Q8_0 ||
            down->tensor.dims != std::vector<int>{256, 8192}) continue;
        const auto base = key.substr(0, key.size() - downSuffix.size());
        auto up = weights.find(base + "input_mix_weight_up.weight");
        auto inject = weights.find(base + "block_inject_weight.weight");
        if (up != weights.end() && up->second->tensor.type == GGML_TYPE_Q8_0 &&
            up->second->tensor.dims == std::vector<int>{8192, 256} &&
            inject != weights.end() && inject->second->tensor.dims == std::vector<int>{4, 8192})
            down->replaceType = up->second->replaceType = Rule::GGUFWeightReplaceDirect;
    }
#endif
}

bool CanFuseHyperPrefill(const Data &input, int groups) {
    if (input.dims.size() != 3 || input.dataDeviceIds.empty()) return false;
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
    if (CanUseSm120HcPrefill(input.dims[1], input.dims[2], groups, input.dataDeviceIds.front()))
        return true;
#endif
#ifndef USE_ROCM
    if (CanUseSm89HcPrefill(input.dims[1], input.dims[2], groups, input.dataDeviceIds.front()))
        return true;
#endif
    return false;
}

bool TryFusedHyperPrefill(const Data &input, const Data *block, const Data *previous,
                          const Data &norm, const Data &down, const Data &up, const Data *inject,
                          int groups, float eps, Data &residual, Data &mixed, Data *injection,
                          Data *mixedHalf) {
#ifdef FASTLLM_ENABLE_QWEN4_HC_SM120
    if (TrySm120HcPrefill(input, block, previous, norm, down, up, inject,
                          groups, eps, residual, mixed, injection, mixedHalf))
        return true;
#endif
#ifndef USE_ROCM
    if (TrySm89HcPrefill(input, block, previous, norm, down, up, inject,
                         groups, eps, residual, mixed, injection, mixedHalf))
        return true;
#endif
    return false;
}

bool TryPackedHyperPrefill(const Data &input, const Data &block, const Data &previous, float eps,
                           Data &residual, Data &scales, const Data &norm, Data &down, Data &up,
                           const Data &inject, Data &mixed, Data &injection) {
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    return TryBasaltHcPrefill(input, block, previous, eps, residual, scales, norm,
                              down, up, inject, mixed, injection);
#else
    return false;
#endif
}

bool CanFuseGdnPrefill(const Data &qkv, DataType activation, GdnHeads heads, int sequence) {
#if defined(FASTLLM_ENABLE_QWEN4_GDN_SM120) || defined(FASTLLM_ENABLE_QWEN4_GDN_SM89)
    return (activation == FLOAT16 || activation == BFLOAT16) &&
           CanUseResidentGdnPrompt(qkv, heads.keys, heads.values, heads.keyDim, heads.valueDim, sequence);
#else
    return false;
#endif
}

bool TryFusedGdnPrefill(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                         const Data &beta, const Data &z, const Data &norm, Data &state,
                         Data &output, int sequence, float eps, bool tiled,
                         Data *projection, Data &projected, bool &projectionDone) {
    projectionDone = false;
#if defined(FASTLLM_ENABLE_QWEN4_GDN_SM120) || defined(FASTLLM_ENABLE_QWEN4_GDN_SM89)
    const bool fuse = projection && projection->dataType == FP8_E4M3;
    return TryResidentGdnPrompt(qkv, conv, history, decay, beta, z, norm, state, output,
                             sequence, eps, tiled, fuse ? projection : nullptr,
                             fuse ? &projected : nullptr, fuse ? &projectionDone : nullptr);
#else
    return false;
#endif
}

DecodeFusion DecodeFusion::Current() {
#ifdef USE_ROCM
    return DecodeFusion(0);
#else
    const int arch = FastllmCudaRuntimeArch();
    return DecodeFusion((arch == 75 || arch == 89) && !hasNativeFusionKernels(arch) ? 0 : arch);
#endif
}

bool DecodeFusion::NeedsHalfProjections(const std::vector<int> &devices, DataType format) {
    if (format != FP8_E4M3 || devices.empty()) return false;
    for (int device : devices) {
        CudaDeviceScope guard({device});
        if (FastllmCudaRuntimeArch() != 70) return false;
    }
    return true;
}

bool DecodeFusion::boundedHead() const {
#ifdef USE_ROCM
    return false;
#else
    return hasLocalKernels() && IsBoundedHeadEnabled();
#endif
}

#ifndef USE_ROCM
bool TryDecodeExpertsWithShared(const Data &input, const Data &index, const Data &score,
                                const Data &shared, Data &output, Data &gateUp, Data &middle, Data &metadata,
                                std::vector<Data *> &weights, int layer, bool halfReduction) {
    const int count = int(weights.size());
    if (!halfReduction && count > 2 && weights[2] && weights[2]->dataType == DATA_GGUF_FORMAT)
        return TryGgufExpertsWithShared(input, index, score, shared, output, middle, weights.data(), count, layer);
    return (halfReduction && FastllmCudaTryNvfp4MarlinAddShared(
                input, index, score, shared, output, gateUp, middle, weights.data(), count, layer, true)) ||
           FastllmCudaTrySm70DecodeAddShared(
                input, index, score, shared, output, gateUp, middle, metadata, weights.data(), count, layer, halfReduction);
}
#endif

void PrepareTpExpert(Data &weight, const std::string &name, const std::vector<int> &devices,
                     bool expertParallel, bool directMemory) {
#ifndef USE_ROCM
    // Pack before splitting output tiles and scales. EP keeps complete experts.
    if (!expertParallel) FastllmCudaPackSm70Nvfp4Expert(weight, "qwen4_exp", name, devices);
#endif
    if (!directMemory && weight.dataType == NVFP4_BLOCK_16_E4M3)
        weight.cudaRepackSource = true;
}

#ifndef USE_ROCM
PleSharding SelectPleSharding(const Data &key, const Data &value, const Data &residual,
                               int device, int rows, int embedding) {
    auto matrix = [&](const Data &w, int width) {
        return w.dataDevice == CUDA && w.dataType == FLOAT16 && w.cudaData && !w.multiDeviceData &&
               w.dims.size() == 2 && w.dims[0] == width && w.dims[1] == embedding &&
               w.dataDeviceIds.size() == 1 && w.dataDeviceIds.front() == device &&
               (reinterpret_cast<uintptr_t>(w.cudaData) & 15) == 0;
    };
    if (residual.dataDevice != CUDA || residual.dataType != FLOAT32 || !residual.cudaData ||
        residual.dims.size() != 3 || residual.dims[0] != 1 || residual.dims[1] != rows ||
        residual.dims[2] != 8192) return PleSharding::None;
    if (matrix(key, 8192) && matrix(value, 2048)) {
        return CanShardSm75HalfPle(key, value, device, rows) ? PleSharding::Direct : PleSharding::Staged;
    }
    return embedding == 2048 && CanShardSm75Fp8Ple(key, value, device, rows)
        ? PleSharding::Direct : PleSharding::None;
}

bool TryTopExperts(const Data &input, const Data &weight, int top, bool normalize,
                   float scale, Data &index, Data &score) {
    if (!normalize || top != 8 || input.dataType != FLOAT32 || weight.dataType != FLOAT16 ||
        input.dataDevice != CUDA || weight.dataDevice != CUDA || input.dims.size() != 2 ||
        weight.dims.size() != 2 || input.dims[1] != weight.dims[1] || weight.dims[0] != 256 ||
        input.dims[0] < 1 || input.dataDeviceIds.size() != 1 ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        (FastllmCudaRuntimeArch() != 120 && FastllmCudaRuntimeArch() != 70)) return false;
    auto prepare = [&](Data &out, DataType type) {
        out.dataType = type;
        out.UpdateUnitSize();
        out.dataDevice = CUDA;
        out.dataDeviceIds = input.dataDeviceIds;
        out.Resize({input.dims[0], top});
        out.Allocate(false);
    };
    prepare(index, INT32);
    prepare(score, FLOAT32);
    return FastllmCudaQwen4FusedRouter256Top8(input.cudaData, weight.cudaData, index.cudaData,
                                              score.cudaData, input.dims[0], input.dims[1], scale);
}

bool ResidentExpertPrefill::ProjectRouterAndShared(const Data &input, Data &router, Data &gateUp,
        Data &down, Data &gate, std::vector<Data*> &experts, int topK, bool prefill, Data &logits, Data &shared,
        const Data *precomputedHalf, Data *preinitOutput) {
    const uint64_t routes = uint64_t(input.dims.front()) * topK;
    const bool reuse = prefill && FastllmCudaCanShareMarlinPrefillInput(experts.data(), experts.size(), routes);
    const bool sm70 = prefill && input.dataType == FLOAT16 &&
                      FastllmCudaCanShareSm70PrefillInput(experts.data(), experts.size(), routes);
    const bool blockFp8 = prefill && input.dataType == FLOAT16 && input.dims.front() >= 128 &&
                          topK == 8 && experts.size() >= 4 && experts[2] &&
                          experts[2]->dataType == FP8_E4M3_MARLIN;
    const bool deferGate = (reuse || sm70 || blockFp8) &&
        ((experts.size() > 2 && experts[2] && experts[2]->dims.size() == 2 && experts[2]->dims[0] > 0) ||
         (experts.size() >= 6 && experts[4] && experts[4]->dims.size() == 2 && experts[4]->dims[0] > 0));
    // The FP8 shared branch has a local W8A16 input. Routed A4 quantization still uses the FP32 residual.
    return TryRouterSharedPrefill(input, router, gateUp, down, gate, logits, shared,
                                  reuse && gateUp.dataType == FLOAT16 ? &halfInput : nullptr,
                                  deferGate ? &terms : nullptr, precomputedHalf,
                                  reuse && deferGate ? preinitOutput : nullptr);
}

bool ResidentExpertPrefill::TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
        std::vector<Data*> &experts, bool bf16Output, Data &output, Data &gateUp, Data &middle) {
    return TryMerge(input, index, score, shared, experts, bf16Output ? BFLOAT16 : FLOAT32, output, gateUp, middle);
}

bool ResidentExpertPrefill::TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
        std::vector<Data*> &experts, DataType outputType, Data &output, Data &gateUp, Data &middle) {
    return TryMerge(input, index, score, shared, experts, outputType, output, gateUp, middle, nullptr);
}

bool ResidentExpertPrefill::TryMerge(const Data &input, const Data &index, const Data &score, Data &shared,
        std::vector<Data*> &experts, DataType outputType, Data &output, Data &gateUp, Data &middle,
        fastllm::TpPrefillCombine *combine) {
    if (terms.preinitialized) {
        if (outputType != FLOAT32 || !output.cudaData || output.dataType != FLOAT32) return false;
        return FastllmCudaTryMarlinPrefillAddSharedTyped(halfInput.cudaData ? halfInput : input, index, score,
            output, output, gateUp, middle, experts.data(), experts.size(), outputType, nullptr);
    }
    const Data &sh = terms.gate.cudaData ? terms.down : shared;
    const Data *sg = terms.gate.cudaData ? &terms.gate : nullptr;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (sg && outputType != BFLOAT16 && experts.size() >= 4 && experts[2] &&
        experts[2]->dataType == FP8_E4M3_MARLIN) {
        Data routing;
        if (RunCudaBlockFp8MarlinMoe(input, index, score, gateUp, middle, routing, output,
                                     experts.data(), int(experts.size()), &sh, sg)) return true;
    }
#endif
#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
    if (!combine && outputType == FLOAT32 &&
        cuda::nvfp4_tma_moe::TryPackedPrefill(input, index, score, sh, sg, experts.data(), experts.size(),
                                              output, gateUp)) return true;
#endif
    if (FastllmCudaTryMarlinPrefillCombineRows(halfInput.cudaData ? halfInput : input, index, score,
            sh, output, gateUp, middle, experts.data(), experts.size(), outputType, sg, combine)) {
        return true;
    }
    // MergeMOE preserves the native FP16 branch even on a single rank.
    return input.dataType == FLOAT16 && outputType != BFLOAT16 &&
           FastllmCudaTrySm70PrefillAddSharedTyped(input, index, score, sh, output, gateUp, middle,
               experts.data(), experts.size(), FLOAT16, sg);
}

void ResidentExpertPrefill::FinishShared(Data &output, const Data *preinitSource) const {
    if (terms.preinitialized) {
        if (preinitSource && preinitSource->cudaData && preinitSource != &output) {
            CudaDeviceScope guard(preinitSource->dataDeviceIds);
            AssertInFastLLM(PrepareOutput(output, preinitSource->dataType, preinitSource->dims, FastllmCudaGetDevice()),
                            "Qwen preinitialized shared output fallback allocation failed.");
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                output.cudaData, preinitSource->cudaData, preinitSource->GetBytes()),
                            "Qwen preinitialized shared output fallback copy failed.");
        }
        return;
    }
    if (terms.gate.cudaData) {
        CudaDeviceScope guard(terms.down.dataDeviceIds);
        terms.Materialize(output);
    }
}

bool TryGdnDecayMask(Data &decay, const Data &kkt, Data &mask, Data &attention) {
    const auto &devices = decay.dataDeviceIds;
    if (devices.size() != 1 || decay.dataType != FLOAT16 || kkt.dataType != FLOAT16 ||
        !DenseOn(decay, devices) || !DenseOn(kkt, devices)) return false;
    auto dims = decay.dims;
    dims.push_back(dims.back());
    if (kkt.dims != dims) return false;
    CudaDeviceScope guard(devices);
    return PrepareOutput(mask, FLOAT16, dims, devices[0]) &&
           PrepareOutput(attention, FLOAT16, dims, devices[0]) &&
           FastllmCudaCumSumDecayMaskNegMulCausal(decay, kkt, mask, attention);
}

bool TryGdnQkMask(Data &attention, const Data &mask) {
    const auto &devices = attention.dataDeviceIds;
    if (devices.size() != 1 || attention.dataType != FLOAT16 || mask.dataType != FLOAT16 ||
        !DenseOn(attention, devices) || !DenseOn(mask, devices)) return false;
    CudaDeviceScope guard(devices);
    return FastllmCudaMulToCausalMask(attention, mask, 1.f, 1, 0.f);
}
#endif

bool DenseOn(const Data &tensor, const std::vector<int> &devices) {
    if (tensor.dataDevice != CUDA || !tensor.cudaData || tensor.multiDeviceData ||
        tensor.dataDeviceIds != devices || tensor.dims.empty() ||
        tensor.strides.size() != tensor.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(tensor.dims.size()) - 1; i >= 0; --i) {
        if (tensor.dims[i] <= 0 || tensor.strides[i] != stride) return false;
        stride *= tensor.dims[i];
    }
    return true;
}

bool PrepareOutput(Data &workspace, DataType dataType,
                   const std::vector<int> &dims, int device) {
    const bool reset = workspace.isFake ||
        workspace.dataDevice != DataDevice::CUDA ||
        workspace.dataType != dataType ||
        workspace.cudaData == nullptr ||
        (!workspace.dataDeviceIds.empty() &&
         workspace.dataDeviceIds[0] != device);
    if (!reset && workspace.dims == dims &&
        workspace.expansionBytes >= workspace.GetBytes()) return true;
    if (reset) {
        if (workspace.isFake) {
            workspace.isFake = false;
            workspace.cpuData = nullptr;
            workspace.cudaData = nullptr;
            workspace.deviceData = nullptr;
            workspace.expansionSize = 0;
            workspace.expansionBytes = 0;
        } else {
            workspace.FreeSpace();
        }
        workspace.dataType = dataType;
        workspace.UpdateUnitSize();
        workspace.dataDevice = DataDevice::CUDA;
        workspace.dataDeviceIds = {device};
        workspace.multiDeviceData = false;
    }
    workspace.Resize(dims);
    workspace.Allocate(false);
    return workspace.cudaData != nullptr;
}

static bool TrySharedQuantizedProjections(const Data &input, Data *const *weights, Data *const *outputs,
                                   int count, const FastllmCudaGGUFProjectionHooks &hooks) {
    if (input.dataDevice != CUDA || input.dataType != FLOAT16 || input.dims.empty() || count < 2)
        return false;
    bool allGguf = true, allFp8 = true;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !outputs[i] || weights[i]->dims.size() != 2 ||
            weights[i]->dims[1] != input.dims.back()) return false;
        allGguf = allGguf && (weights[i]->dataType == DATA_GGUF_FORMAT);
        allFp8 = allFp8 && (weights[i]->dataType == FP8_E4M3);
    }
    if (!allGguf && !allFp8) return false;
    CudaDeviceScope guard(input.dataDeviceIds);
    const int dev = FastllmCudaGetDevice();
    auto prepareOutputs = [&] {
        auto dims = input.dims;
        for (int i = 0; i < count; ++i) {
            dims.back() = weights[i]->dims[0];
            if (!PrepareOutput(*outputs[i], input.dataType, dims, dev)) return false;
        }
        return true;
    };
    if (allFp8) {
#ifndef USE_ROCM
        const int m = input.dims.back();
        if (m <= 0) return false;
        const uint64_t n64 = input.Count(0) / m;
        if (n64 == 0 || n64 > INT_MAX) return false;
        const int n = static_cast<int>(n64);
        const int arch = FastllmCudaRuntimeArch();
        const bool trySmall = arch >= 75 && n <= 64 && count <= 4 &&
                              !hooks.preparing && !hooks.prepared && !hooks.projected;
        if (trySmall) {
            if (!prepareOutputs()) return false;
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
            if (arch == 120 && TryFastllmCudaSm120SmallFp8MultiLinear(input, weights, outputs, count)) return true;
#endif
            if (TryFastllmCudaFp8MultiLinear(input, weights, outputs, count)) return true;
        }
        for (int i = 0; i < count; ++i) {
            if (!FastllmCudaCutlassCanLinearFP8E4M3Block128(*weights[i], input.dataType, n, m, weights[i]->dims[0]))
                return false;
        }
        if (!trySmall && !prepareOutputs()) return false;
        auto afterQuant = [&] {
            if (hooks.preparing) hooks.preparing();
            if (hooks.prepared) hooks.prepared();
        };
        return FastllmCudaCutlassLinearFP8E4M3Block128Multi(input, weights, outputs, count, afterQuant, hooks.projected);
#else
        return false;
#endif
    }
    if (!prepareOutputs()) return false;
    return FastllmCudaGGUFLinearShared(input, weights, outputs, count, hooks);
}

static bool TryMultiLinear(const Data &input, const Data *const *weights,
                    Data *const *outputs, int count, bool independent) {
    const bool isBf16 = (input.dataType == DataType::BFLOAT16);
    if (!isBf16 && !independent && (input.dims.size() < 2 || input.dims[1] != 1) && !kernels::Enabled()) return false;
    if (weights == nullptr || outputs == nullptr ||
        count < 2 || count > 4 ||
        input.dataDevice != DataDevice::CUDA ||
        (input.dataType != DataType::FLOAT16 && !isBf16) ||
        input.cudaData == nullptr || input.multiDeviceData ||
        input.dims.empty() || input.dims.back() <= 0) {
        return false;
    }
    const int columns = input.dims.back();
    const uint64_t inputCount = input.Count(0);
    if (inputCount / columns > INT_MAX) return false;
    const int rows = (int)(inputCount / columns);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!isBf16 && count == 4 && rows > 0 && rows <= 8 && weights[0] && weights[0]->dataType == FP8_E4M3) {
        CudaDeviceScope guard(input.dataDeviceIds);
        return DecodeFusion::Current().fusedFp8Projections() &&
               TryFusedDecodeProjections(input, weights, outputs, count);
    }
#endif
    if (rows < 1 ||
        inputCount != (uint64_t)rows * columns) {
        return false;
    }
    if (isBf16 && rows > 8) return false;
    const int device = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    for (int i = 0; i < count; i++) {
        const Data *weight = weights[i];
        if (weight == nullptr || outputs[i] == nullptr ||
            weight->dataDevice != DataDevice::CUDA ||
            weight->dataType != input.dataType ||
            weight->cudaData == nullptr ||
            weight->multiDeviceData || weight->dims.size() != 2 ||
            weight->dims[0] <= 0 || weight->dims[1] != columns ||
            (!weight->dataDeviceIds.empty() &&
             weight->dataDeviceIds[0] != device)) {
            return false;
        }
    }

    CudaDeviceScope deviceGuard(input.dataDeviceIds);
#if defined(USE_CUDA) && !defined(USE_ROCM)
    if (!isBf16 && TryFusedDecodeProjections(input, weights, outputs, count)) {
        return true;
    }
#endif
    for (int i = 0; i < count; i++) {
        std::vector<int> dims = input.dims;
        dims.back() = weights[i]->dims[0];
        if (!PrepareOutput(
                *outputs[i], input.dataType, dims, device)) {
            return false;
        }
    }
    if (isBf16) {
        return FastllmCudaBf16MultiLinear(input, weights, outputs, count);
    }
    return FastllmCudaHalfMultiLinear(
        input, weights, outputs, count);
}

void ProjectGdn(Data &input, Data &qkvWeight, Data &zWeight, Data &betaWeight, Data &alphaWeight,
                Data &qkv, Data &z, Data &beta, Data &alpha, GdnProjectionPass pass, bool independentRegions,
                const std::function<void()> &qkvReady,
                const Data *aLog, const Data *dtBias, bool *fusedGatesDone) {
    if (fusedGatesDone) *fusedGatesDone = false;
    const Data *weights[] = {
        &qkvWeight, &zWeight, &betaWeight, &alphaWeight};
    Data *outputs[] = {&qkv, &z, &beta, &alpha};
    if (pass == GdnProjectionPass::Verify && input.dataType == FLOAT16 && input.dataDevice == CUDA &&
        !input.multiDeviceData && input.cudaData && input.dataDeviceIds.size() == 1 &&
        !input.dims.empty() && input.dims.back() == 2048 &&
        input.Count(0) >= 8 * 2048 && input.Count(0) <= 32 * 2048 &&
        qkvWeight.dataType == DATA_GGUF_FORMAT && zWeight.dataType == DATA_GGUF_FORMAT &&
        qkvWeight.ggmlType == zWeight.ggmlType && !qkvWeight.forceGGUFFp32Dequant && !zWeight.forceGGUFFp32Dequant &&
        betaWeight.dataType == FLOAT16 && alphaWeight.dataType == FLOAT16 &&
        std::all_of(weights, weights + 4, [&](const Data *w) {
            return w->dims.size() == 2 && w->dims[1] == 2048 && w->dims[0] > 0 && w->cudaData &&
                   w->dataDevice == CUDA && w->dataDeviceIds == input.dataDeviceIds && !w->multiDeviceData;
        })) {
        CudaDeviceScope guard(input.dataDeviceIds);
        auto dims = input.dims;
        bool ready = FastllmCudaRuntimeArch() == 120;
        for (int i = 0; i < 4 && ready; ++i) {
            dims.back() = weights[i]->dims[0];
            ready = PrepareOutput(*outputs[i], FLOAT16, dims, input.dataDeviceIds[0]);
        }
        if (ready && FastllmCudaGGUFWithGatePair(input, weights, outputs)) {
            if (qkvReady) qkvReady();
            return;
        }
    }
    if (TryMultiLinear(input, weights, outputs, 4, pass != GdnProjectionPass::Forward)) {
        if (qkvReady) qkvReady();
        return;
    }
    if (pass == GdnProjectionPass::Verify && TryGdnVerifyLinear(input, qkvWeight, qkv) &&
        TryGdnVerifyLinear(input, zWeight, z) && TryMultiLinear(input, weights + 2, outputs + 2, 2, true)) {
        if (qkvReady) qkvReady();
        return;
    }
#ifndef USE_ROCM
    if (input.dataDevice == CUDA && input.dataType == FLOAT16 && !input.dims.empty() &&
        qkvWeight.dataType == FP8_E4M3 && zWeight.dataType == FP8_E4M3 &&
        betaWeight.dataType == FP8_E4M3 && alphaWeight.dataType == FP8_E4M3) {
        const int m = input.dims.back();
        const uint64_t n64 = m > 0 ? input.Count(0) / m : 0;
        if (m >= 128 && (m % 128) == 0 && n64 >= 1 && n64 <= 64 && input.dataDeviceIds.size() == 1) {
            CudaDeviceScope guard(input.dataDeviceIds);
            const int arch = FastllmCudaRuntimeArch();
            const int n = static_cast<int>(n64);
            // On SM120, keep the existing non-capture TMA A/B + CUTLASS overlap path for n>=32, k=32.
            const bool keepSm120Prefill =
                (arch == 120 && n >= 32 && !FastllmCudaGraphIsCapturingFast() &&
                 qkvWeight.dims.size() == 2 && zWeight.dims.size() == 2 &&
                 betaWeight.dims.size() == 2 && alphaWeight.dims.size() == 2 && betaWeight.dims[0] == 32 && alphaWeight.dims[0] == 32 &&
                 FastllmCudaCutlassCanLinearFP8E4M3Block128(qkvWeight, FLOAT16, n, m, qkvWeight.dims[0]) &&
                 FastllmCudaCutlassCanLinearFP8E4M3Block128(zWeight, FLOAT16, n, m, zWeight.dims[0]));
            if (!keepSm120Prefill && arch >= 75) {
                const int dev = FastllmCudaGetDevice();
                Data *fp8Weights[4] = {&qkvWeight, &zWeight, &betaWeight, &alphaWeight};
                bool ready = true;
                auto dims = input.dims;
                for (int i = 0; i < 4; ++i) {
                    if (fp8Weights[i]->dims.size() != 2 || fp8Weights[i]->dims[1] != m) {
                        ready = false;
                        break;
                    }
                    dims.back() = fp8Weights[i]->dims[0];
                    if (!PrepareOutput(*outputs[i], FLOAT16, dims, dev)) {
                        ready = false;
                        break;
                    }
                }
                if (ready) {
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
                    if (arch == 120 && (!aLog || !dtBias || !fusedGatesDone) &&
                        TryFastllmCudaSm120SmallFp8MultiLinear(input, fp8Weights, outputs, 4)) {
                        if (qkvReady) qkvReady();
                        return;
                    }
#endif
                    if (TryFastllmCudaFp8MultiLinear(input, fp8Weights, outputs, 4, aLog, dtBias, fusedGatesDone)) {
                        if (qkvReady) qkvReady();
                        return;
                    }
                }
            }
        }
    }
#endif
    auto projectGates = [&] {
#ifdef FASTLLM_ENABLE_QWEN4_W8A16_SM120
        if (TrySm120Fp8GdnProjAb(input, betaWeight, alphaWeight, beta, alpha, aLog, dtBias, fusedGatesDone)) return;
#endif
#ifndef USE_ROCM
        if (TryFastllmCudaFp8GdnProjAb(input, betaWeight, alphaWeight, beta, alpha, aLog, dtBias, fusedGatesDone)) return;
#endif
        const Data *weights[] = {&betaWeight, &alphaWeight};
        Data *outputs[] = {&beta, &alpha};
        if (!TryMultiLinear(input, weights, outputs, 2, true)) {
            Linear(input, betaWeight, Data(), beta);
            Linear(input, alphaWeight, Data(), alpha);
        }
    };
    // A/B does not consume Q8. Overlap it with quantization, then fork
    // QKV+convolution and Z only after their shared activations are ready.
    int gatesRegion = 0, projectionRegion = 0;
    auto beginGates = [&] {
        if (independentRegions)
            gatesRegion = FastllmCudaGraphBeginIndependentRegion();
        projectGates();
        if (gatesRegion) {
            FastllmCudaGraphMarkParallelFirstDone(gatesRegion);
            FastllmCudaGraphMarkParallelSecondBegin(gatesRegion);
        }
    };
    auto beginProjections = [&] {
        if (gatesRegion) projectionRegion = FastllmCudaGraphBeginIndependentRegion();
    };
    auto qkvDone = [&] {
        if (qkvReady) qkvReady();
        if (projectionRegion) {
            FastllmCudaGraphMarkParallelFirstDone(projectionRegion);
            FastllmCudaGraphMarkParallelSecondBegin(projectionRegion);
        }
    };
    auto join = [&] {
        if (projectionRegion) FastllmCudaGraphMarkParallelJoin(projectionRegion);
        if (gatesRegion) FastllmCudaGraphMarkParallelJoin(gatesRegion);
    };
    Data *quantizedWeights[] = {&qkvWeight, &zWeight}, *quantizedOutputs[] = {&qkv, &z};
    FastllmCudaGGUFProjectionHooks hooks{beginProjections,
        [&](int index) { if (index == 0) qkvDone(); else join(); }, beginGates};
    if (TrySharedQuantizedProjections(input, quantizedWeights, quantizedOutputs, 2, hooks)) return;
    beginGates();
    beginProjections();
    Linear(input, qkvWeight, Data(), qkv);
    qkvDone();
    Linear(input, zWeight, Data(), z);
    join();
}

bool TryProjectQsa(const Data &input, Data *const *weights, Data *const *outputs, bool decodeEquivalent) {
    if (decodeEquivalent && TryMultiLinear(input, weights, outputs, 3, true)) return true;
    if (decodeEquivalent && TryGdnVerifyLinear(input, *weights[0], *outputs[0])) {
        const Data *kvWeights[] = {weights[1], weights[2]};
        Data *kvOutputs[] = {outputs[1], outputs[2]};
        if (TryMultiLinear(input, kvWeights, kvOutputs, 2, true)) return true;
        if (TryGdnVerifyLinear(input, *weights[1], *outputs[1]) &&
            TryGdnVerifyLinear(input, *weights[2], *outputs[2])) return true;
    }
    return TrySharedQuantizedProjections(input, weights, outputs, 3, {}) ||
           TryMultiLinear(input, weights, outputs, 3, decodeEquivalent);
}

bool TryProjectQsaWithIndexer(const Data &input, Data *const *weights, Data *const *outputs) {
    if (input.dataType == DataType::BFLOAT16 && TryMultiLinear(input, weights, outputs, 4, true)) {
        return true;
    }
    return TrySharedQuantizedProjections(input, weights, outputs, 4, {});
}

int HyperProjectTcMaxN() {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    constexpr int maxN = 16;
    return FastllmCudaRuntimeArch() >= 80 ? maxN : 8;
#else
    return 8;
#endif
}

bool UseHyperProjectionStorage(const Data &input, const Data &down, const Data &inject, uint64_t rows, bool independent) {
    if (input.dataDevice != CUDA || input.dataType != FLOAT32 || inject.dataType != FLOAT16) return false;
    const int arch = FastllmCudaRuntimeArch();
    if (down.dataType != FLOAT16 && !(arch == 75 && down.dataType == DATA_GGUF_FORMAT &&
                                     down.ggmlType == GGML_TYPE_Q8_0)) return false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (arch >= 80 && rows >= 2 && rows <= uint64_t(HyperProjectTcMaxN())) return true;
#endif
    const uint64_t minRows = arch == 75 ? 64 : (arch == 70 || independent ? 8 : 24);
    return rows >= minRows;
}
bool TryProjectedMix(const Data &normalized, const Data &lowRank, Data &up, int groups, Data &mixed) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (normalized.dataDevice != CUDA || normalized.dataType != FLOAT32 ||
        normalized.dims.empty() || normalized.dims.back() <= 0 ||
        lowRank.dataType != FLOAT32 || up.dataType != FLOAT16) return false;
    const auto rows = normalized.Count(0) / normalized.dims.back();
    if (rows < 8 && !(rows >= 1 && rows <= 8 && SupportsSingleProjectedMix(up, groups))) return false;
    Qwen4HyperMixProjected(normalized, lowRank, up, groups, mixed);
    return true;
#endif
}

#ifdef USE_ROCM
bool TryHyperMix(bool, const Data &, const Data *, Data &, Data &, Data &, int, DataType, Data &, Data &) {
    return false;
}
#endif

bool TryHyperRead(const Data &input, const Data *block, const Data *previousInjection,
                  Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
                  Data *injection, DataType mixedType, int groups, float eps, bool referenceMode,
                  const std::function<void()> &reference) {
#if !defined(USE_ROCM)
#ifndef CUDA_NO_TENSOR_CORE
    // GGUF and FP8 output projections stay packed and run before this call. Reuse
    // the local HC epilogue on the materialized block without packing any
    // extra matrices or depending on the token embedding layout.
    if (bool(block) == bool(residual) && bool(block) == bool(previousInjection) &&
        (!residual || (&input != residual && input.cudaData != residual->cudaData)) &&
        input.dataDevice == CUDA && input.dataDeviceIds.size() == 1 &&
        !input.dims.empty() && input.dims.back() == 8192 &&
        ((block && referenceMode && (down.isGGUFData || down.dataType == FP8_E4M3) &&
          input.Count(0) / 8192 <= 64 && FastllmCudaRuntimeArch() == 120) ||
         (down.isGGUFData && (down.dataType == FLOAT16 ||
          (down.dataType == DATA_GGUF_FORMAT && down.ggmlType == GGML_TYPE_Q8_0)) && FastllmCudaRuntimeArch() == 75 &&
          input.Count(0) >= 8192 && (input.Count(0) <= 8 * 8192 ||
          (down.dataType == DATA_GGUF_FORMAT && input.Count(0) <= 16 * 8192 && GgufVerifyScope::Active()))))) {
        CudaDeviceScope guard(input.dataDeviceIds);
        DirectVerifyWeights direct(true);
        if (TryFusedDecodeHyperMix(input, block, nullptr, previousInjection, norm, down, up, inject,
                residual, mixed, injection, mixedType, groups, eps, FastllmCudaGetDevice())) return true;
    }
    // Retain just the residual, per-group RMS scales and half input to
    // down/inject. The warp mix reconstructs the FP32 values in registers.
    if (block && previousInjection && inject && injection && residual &&
        &input != residual && input.cudaData != residual->cudaData &&
        input.dataDevice == CUDA && input.dataType == FLOAT32 && !input.dims.empty() &&
        groups == 4 && input.dims.back() == 8192 && down.dataType == FLOAT16 &&
        up.dataType == FLOAT16 && inject->dataType == FLOAT16 && norm.dataType == FLOAT32 &&
        down.dims.size() == 2 && down.dims[0] == 256 && down.dims[1] == 8192 &&
        FastllmCudaRuntimeArch() == 120) {
        const auto rows = input.Count(0) / 8192;
        if (rows > 64 && rows <= 256) {
            Data scales, projection;
            if (TryFactoredNorm(input, *block, *previousInjection, norm, groups, eps, *residual, scales, projection) &&
                TryFactoredHyperMix(*residual, projection, scales, norm, down, *inject, up, groups,
                                    mixed, *injection, mixedType)) return true;
        }
    }
#endif
    if (TryPackedHyperRead(input, block, previousInjection, norm, down, up, inject,
            residual, mixed, injection, mixedType, groups, eps)) return true;
    if (groups == 4 && input.dataDevice == CUDA && input.dataType == FLOAT32 &&
        !input.dims.empty() && input.dims.back() == 8192 &&
        down.dataType == BFLOAT16 && up.dataType == BFLOAT16 &&
        (!inject || inject->dataType == BFLOAT16) && norm.dataType == FLOAT32 &&
        (mixedType == BFLOAT16 || mixedType == FLOAT32) &&
        bool(inject) == bool(injection) &&
        bool(block) == bool(residual) && bool(block) == bool(previousInjection)) {
        CudaDeviceScope guard(input.dataDeviceIds);
        for (Data *w : {&norm, &down, &up, inject})
            if (w) w->ToDevice(CUDA, input.dataDeviceIds);
        auto mixedDims = input.dims; mixedDims.back() /= groups;
        auto injectDims = input.dims; injectDims.back() = groups;
        const int device = FastllmCudaGetDevice();
        bool ready = PrepareOutput(mixed, mixedType, mixedDims, device);
        if (residual && residual != &input) ready = ready && PrepareOutput(*residual, FLOAT32, input.dims, device);
        if (injection) ready = ready && PrepareOutput(*injection, FLOAT32, injectDims, device);
        if (ready && FastllmCudaQwen4HyperReadBf16(
                input, block, previousInjection, norm, down, up, inject,
                residual, mixed, injection, groups, eps)) {
            return true;
        }
    }
#endif
    if (kernels::Enabled() && groups > 0 && input.dataDevice == CUDA && input.dataType == FLOAT32 &&
        !input.dims.empty() && input.dims.back() > 0 && input.dims.back() % groups == 0 && down.dataType == FLOAT16 && up.dataType == FLOAT16 &&
        down.dims.size() == 2 && norm.dataType == FLOAT32 &&
        (!inject || inject->dataType == FLOAT16)) {
        CudaDeviceScope guard(input.dataDeviceIds);
        for (Data *w : {&norm, &down, &up, inject})
            if (w) w->ToDevice(CUDA, input.dataDeviceIds);
        auto mixedDims = input.dims; mixedDims.back() /= groups;
        auto injectDims = input.dims; injectDims.back() = groups;
        const int device = FastllmCudaGetDevice();
        bool ready = PrepareOutput(mixed, mixedType, mixedDims, device);
        if (residual) ready = ready && PrepareOutput(*residual, FLOAT32, input.dims, device);
        if (injection) ready = ready && PrepareOutput(*injection, FLOAT32, injectDims, device);
        if (ready && FastllmCudaQwen4SelectHyperRead(input, block, previousInjection,
                norm, down, up, inject, residual, mixed, injection,
                groups, eps, referenceMode, reference)) return true;
    }
    return false;
}

bool SupportsGdnDimensions(int keyDim, int valueDim) {
    return keyDim == 128 && valueDim == 128;
}
GdnPrefill SelectGdnPrefill(const Data &qkv, int keyDim, int valueDim, int chunkSize) {
    if (qkv.dataDevice != CUDA || qkv.dims.size() < 2 || chunkSize <= 0) return GdnPrefill::Chunk;
    const int batch = qkv.dims[0], sequence = qkv.dims[1];
    if (qkv.dataType == FLOAT16 && FastllmCudaCanUseTritonChunkGdnPrefill(batch,
            (sequence + chunkSize - 1) / chunkSize, chunkSize, keyDim, valueDim, true))
        return GdnPrefill::MixedChunk;
    if (sequence >= 64 && SupportsGdnDimensions(keyDim, valueDim)) return GdnPrefill::Recurrent;
    return GdnPrefill::Chunk;
}

bool TryDecodeGdn(const Data &qkv, const Data &alpha, const Data &beta, const Data &aLog,
                  const Data &dt, const Data &norm, const Data &z, Data &state, GdnHeads heads,
                  DataType activation, float normEps, bool tiled, Data &output) {
    if (qkv.dataDevice != CUDA || (activation != FLOAT16 && activation != BFLOAT16) || z.dims.size() != 3 ||
        !SupportsGdnDimensions(heads.keyDim, heads.valueDim))
        return false;
    CudaDeviceScope guard(qkv.dataDeviceIds);
    return PrepareOutput(output, activation, {z.dims[0], z.dims[1], heads.values * heads.valueDim},
                         FastllmCudaGetDevice()) &&
           FastllmCudaQwen4GatedDeltaRuleDecodeOutput(qkv, alpha, beta, aLog, dt, norm, z, state, output,
                                                      heads.keys, heads.values, 1e-6f / float(heads.keyDim), normEps, tiled);
}

bool TryCaptureGdn(const Data &qkv, const Data &alpha, const Data &beta, const Data &aLog,
                   const Data &dt, Data &state, Data &nextState, GdnHeads heads, Data &core, Data &updates) {
    if (qkv.dataDevice != CUDA || alpha.dims.size() != 3 || !SupportsGdnDimensions(heads.keyDim, heads.valueDim))
        return false;
    CudaDeviceScope guard(qkv.dataDeviceIds);
    const int device = FastllmCudaGetDevice(), batch = alpha.dims[0], sequence = alpha.dims[1];
    if (PrepareOutput(core, FLOAT32, {batch, sequence, heads.values * heads.valueDim}, device) &&
        PrepareOutput(updates, FLOAT32, {batch, sequence, heads.values, heads.keyDim + heads.valueDim + 1}, device) &&
        FastllmCudaQwen4GatedDeltaRuleCaptureUpdates(qkv, alpha, beta, aLog, dt, state, nextState,
                                                     core, updates, heads.keys, heads.values, 1e-6f / float(heads.keyDim)))
        return true;
    updates.Resize({0});
    return false;
}

bool TryGdnOutputGate(const Data &core, const Data &z, const Data &weight, DataType activation,
                      float eps, Data &output, bool tiledOutput, int keyHeads, int valueHeads) {
    if ((activation != FLOAT16 && activation != BFLOAT16) || core.dataDevice != CUDA || core.dataType != FLOAT32 ||
        z.dataDevice != CUDA || z.dataType != activation) return false;
    CudaDeviceScope guard(core.dataDeviceIds);
    return PrepareOutput(output, activation, core.dims, FastllmCudaGetDevice()) &&
           FastllmCudaQwen4GdnOutputGateExact(core, weight, z, output, eps, tiledOutput, keyHeads, valueHeads);
}

bool CanBatchGdn(const Data &input, int keyDim, int valueDim) {
    return input.dataDevice == CUDA && (input.dataType == FLOAT16 || input.dataType == BFLOAT16) &&
           SupportsGdnDimensions(keyDim, valueDim);
}
bool LaunchBatchGdnDecodeConv1DIndirect(const Data &qkv, const Data &weight,
                                        const void *deviceSpec, int count, int taps, Data &output);
bool LaunchBatchGdnDecodeOutputIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                        const Data &z, const Data &aLog, const Data &dtBias,
                                        const Data &norm, const void *deviceSpec, int count,
                                        int keyHeads, int valueHeads, float recurrentEps,
                                        float normEps, Data &output, bool tiledOutput = false);

bool TryBatchGdnConvolution(const Data &qkv, const Data &weight, const std::vector<Data*> &states,
                            int taps, Data &output, const void *deviceSpec) {
    CudaDeviceScope guard(qkv.dataDeviceIds);
    if (!PrepareOutput(output, FLOAT32, qkv.dims, FastllmCudaGetDevice())) return false;
    if (deviceSpec) {
        return LaunchBatchGdnDecodeConv1DIndirect(qkv, weight, deviceSpec, int(states.size()), taps, output);
    }
    return FastllmCudaCausalDepthwiseConv1DDecodeBatch(qkv, weight, states, output, taps, true);
}

bool LaunchBatchGdnConv1DIndirect(const Data &qkv, const Data &weight,
                                  const void *deviceSpec, int count,
                                  Data &output);
bool LaunchBatchGdnCaptureUpdatesIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                          const Data &aLog, const Data &dtBias,
                                          const void *deviceSpec, int count,
                                          Data &output, int keyHeads, int valueHeads, float recurrentEps);
bool LaunchBatchGdnCaptureUpdatesFusedGateIndirect(
        const Data &qkv, const Data &alpha, const Data &beta,
        const Data &aLog, const Data &dtBias, const Data &z, const Data &normWeight,
        const void *deviceSpec, int count,
        Data &coreOut, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput);

bool TryBatchGdnSequenceConvolution(const Data &qkv, const Data &weight,
                                    const std::vector<GdnSeqConvRow> &rows,
                                    int taps, Data &output,
                                    const void *deviceSpec) {
    if (qkv.dataDevice != CUDA || (qkv.dataType != FLOAT16 && !(deviceSpec && qkv.dataType == BFLOAT16)) ||
        qkv.dims.size() != 3 ||
        qkv.dims[0] != 1 || taps != 4 || rows.empty()) return false;
    CudaDeviceScope guard(qkv.dataDeviceIds);
    const int device = FastllmCudaGetDevice();
    const int channels = qkv.dims[2];
    if (!PrepareOutput(output, FLOAT32, qkv.dims, device)) return false;
    if (deviceSpec) {
        for (const auto &r : rows)
            if (r.convCapture && r.convCapture->dataType != qkv.dataType) return false;
        return LaunchBatchGdnConv1DIndirect(qkv, weight, deviceSpec, int(rows.size()), output);
    }
    std::vector<FastllmCudaQwen4BatchGdnConvItem> items;
    items.reserve(rows.size());
    for (const auto &r : rows) {
        if (r.convCapture && !PrepareOutput(*r.convCapture, FLOAT16, {1, r.seqLen, channels}, device)) {
            return false;
        }
        items.push_back({r.convState, r.convCapture, r.startRow, r.seqLen});
    }
    return FastllmCudaQwen4BatchGdnConv1DSequence(qkv, weight, items, output, taps);
}

bool TryBatchGdnSequenceCapture(const Data &qkv, const Data &alpha, const Data &beta,
                                const Data &aLog, const Data &dtBias,
                                const std::vector<GdnSeqCaptureRow> &rows,
                                GdnHeads heads, Data &core,
                                const void *deviceSpec) {
    if (qkv.dataDevice != CUDA || qkv.dataType != FLOAT32 || alpha.dims.size() != 3 ||
        !SupportsGdnDimensions(heads.keyDim, heads.valueDim) || rows.empty()) return false;
    CudaDeviceScope guard(qkv.dataDeviceIds);
    const int device = FastllmCudaGetDevice();
    const int totalRows = qkv.dims[1];
    if (!PrepareOutput(core, FLOAT32, {1, totalRows, heads.values * heads.valueDim}, device)) return false;
    if (deviceSpec) {
        return LaunchBatchGdnCaptureUpdatesIndirect(qkv, alpha, beta, aLog, dtBias,
                                                    deviceSpec, int(rows.size()), core,
                                                    heads.keys, heads.values, 1e-6f / float(heads.keyDim));
    }
    std::vector<FastllmCudaQwen4BatchGdnSeqItem> items;
    items.reserve(rows.size());
    for (const auto &r : rows) {
        if (!r.updates ||
            !PrepareOutput(*r.updates, FLOAT32, {1, r.seqLen, heads.values, heads.keyDim + heads.valueDim + 1}, device)) {
            return false;
        }
        if (r.alphaCapture && !PrepareOutput(*r.alphaCapture, alpha.dataType, {1, r.seqLen, heads.values}, device)) {
            return false;
        }
        if (r.betaCapture && !PrepareOutput(*r.betaCapture, beta.dataType, {1, r.seqLen, heads.values}, device)) {
            return false;
        }
        items.push_back({r.state, r.nextState, r.updates, r.alphaCapture, r.betaCapture, r.startRow, r.seqLen, r.pendingUpdates, r.pendingCommitted});
    }
    return FastllmCudaQwen4BatchGdnCaptureUpdates(qkv, alpha, beta, aLog, dtBias, items, core,
                                                 heads.keys, heads.values, 1e-6f / float(heads.keyDim));
}

bool TryProjectGdnFusedConvSeq(Data &input, Data &qkvWeight, Data &zWeight,
                               Data &betaWeight, Data &alphaWeight,
                               const Data &convWeight, const std::vector<GdnSeqConvRow> &rows,
                               Data &convolved, Data &z, Data &beta, Data &alpha,
                               int taps, const void *deviceSpec) {
    if (taps != 4 || input.dataDevice != CUDA || input.dataType != FLOAT16 ||
        input.dims.size() != 3 || input.dims[0] != 1 || input.dims[1] < 1 ||
        input.dims[1] > 256 ||
        input.dims[2] < 128 || input.dims[2] % 128 != 0 || rows.empty()) {
        return false;
    }
    const auto &devices = input.dataDeviceIds;
    if (devices.size() != 1) return false;
    Data *weights[4] = {&qkvWeight, &zWeight, &betaWeight, &alphaWeight};
    bool allFp16 = true, allFp8 = true;
    for (int i = 0; i < 4; ++i) {
        if (weights[i]->dataDevice != CUDA || !weights[i]->cudaData ||
            weights[i]->dims.size() != 2 || weights[i]->dims[1] != input.dims[2]) {
            return false;
        }
        allFp16 = allFp16 && (weights[i]->dataType == FLOAT16);
        allFp8 = allFp8 && (weights[i]->dataType == FP8_E4M3);
    }
    if (!allFp16 && !allFp8) return false;
    if (allFp16 && (input.dims[1] < 2 || input.dims[2] < 1024 || input.dims[2] % 256 != 0)) {
        return false;
    }
    if (convWeight.dataDevice != CUDA || convWeight.dataType != FLOAT32 || !convWeight.cudaData) return false;
    CudaDeviceScope guard(devices);
    const int arch = FastllmCudaRuntimeArch();
#ifndef USE_ROCM
    if (allFp16 && (arch == 75 || arch == 89) && deviceSpec && rows.size() == 1 &&
        rows[0].startRow == 0 && rows[0].seqLen == 8 && input.dims[1] == 8 && input.dims[2] == 2048) {
        Data *outputs[4] = {&convolved, &z, &beta, &alpha};
        return convWeight.Count(0) == uint64_t(qkvWeight.dims[0]) * 4 &&
            TryFusedDecodeProjections(input, weights, outputs, 4, deviceSpec,
                                      static_cast<const float *>(convWeight.cudaData), 8);
    }
#endif
    if (allFp16 && arch < 120) return false;
    if (allFp8 && arch < 75) return false;
    int endRow = 0;
    for (const auto &row : rows) {
        if (row.startRow != endRow || row.seqLen < 1 || row.seqLen > input.dims[1] - endRow) return false;
        endRow += row.seqLen;
    }
    if (endRow != input.dims[1]) return false;
    const int totalRows = input.dims[1];
#if !defined(USE_ROCM)
    // The narrow FP8 projection+conv kernel handles four M8 tiles.
    // Wider batches still benefit from the batched register recurrence:
    // project jointly, then apply the indirect convolution in a single pass.
    if (deviceSpec && arch == 120 && allFp8 && totalRows > 32 &&
        input.dims[2] == 2048 && std::all_of(rows.begin(), rows.end(), [](const auto &r) {
            return r.seqLen <= 8 && (!r.convCapture || r.convCapture->dataType == FLOAT16);
        })) {
        Data qkv;
        ProjectGdn(input, qkvWeight, zWeight, betaWeight, alphaWeight, qkv, z, beta, alpha,
                   GdnProjectionPass::Verify, true, {});
        return TryBatchGdnSequenceConvolution(qkv, convWeight, rows, taps, convolved, deviceSpec);
    }
    const bool wide = allFp16 && deviceSpec && PreferWideVerifyGemm(totalRows);
    if (!wide && allFp16 && deviceSpec && arch == 120 && input.dims[2] == 2048 &&
        convWeight.Count(0) == uint64_t(qkvWeight.dims[0]) * 4 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &row) { return row.seqLen == 8; })) {
        Data *outs[4] = {&convolved, &z, &beta, &alpha};
        if (TryFusedDecodeProjections(input, weights, outs, 4, deviceSpec,
                static_cast<const float *>(convWeight.cudaData), 8)) return true;
    }
#else
    constexpr bool wide = false;
#endif
    if (!wide && totalRows > (allFp16 ? 8 : 32)) return false;
    const int device = FastllmCudaGetDevice();
    auto prep = [&](Data &out, DataType dt, int width) {
        auto dims = input.dims;
        dims.back() = width;
        return PrepareOutput(out, dt, dims, device);
    };
    const int channels = qkvWeight.dims[0];
    if (!prep(convolved, FLOAT32, channels) ||
        !prep(z, FLOAT16, zWeight.dims[0]) ||
        !prep(beta, FLOAT16, betaWeight.dims[0]) ||
        !prep(alpha, FLOAT16, alphaWeight.dims[0])) {
        return false;
    }
    std::vector<FastllmCudaGdnSeqConvItem> items;
    if (!deviceSpec) {
        items.reserve(rows.size());
        for (const auto &r : rows) {
            if (!r.convState || r.convState->dataDevice != CUDA || !r.convState->cudaData ||
                r.convState->dataType != FLOAT32 || r.convState->Count(0) != uint64_t(channels) * 4) {
                return false;
            }
            void *capPtr = nullptr;
            if (r.convCapture) {
                if (!PrepareOutput(*r.convCapture, FLOAT16, {1, r.seqLen, channels}, device)) return false;
                capPtr = r.convCapture->cudaData;
            }
            items.push_back({static_cast<float *>(r.convState->cudaData), capPtr, r.startRow, r.seqLen});
        }
    }
    Data *outputs[4] = {nullptr, &z, &beta, &alpha};
    if (allFp8) {
#ifdef FASTLLM_ENABLE_FP8_SMALL_SM120
        if (arch == 120 &&
            TryFastllmCudaSm120SmallFp8GdnFusedConvSeq(
                input, weights, outputs, 4, convWeight, items, convolved, deviceSpec, int(rows.size()))) {
            return true;
        }
#endif
#ifndef USE_ROCM
        return TryFastllmCudaFp8GdnFusedConvSeq(
            input, weights, outputs, 4, convWeight, items, convolved, deviceSpec, int(rows.size()));
#else
        return false;
#endif
    }
    return FastllmCudaHalfMultiLinearFusedConv1DSeq(
        input, weights, outputs, 4, convWeight, items, convolved, deviceSpec, int(rows.size()));
}

bool TryBatchGdnSequenceCaptureFusedGate(const Data &qkv, const Data &alpha, const Data &beta,
                                         const Data &aLog, const Data &dtBias,
                                         const Data &z, const Data &normWeight,
                                         const std::vector<GdnSeqCaptureRow> &rows,
                                         GdnHeads heads, float normEps, Data &coreOut,
                                         bool tiledOutput, const void *deviceSpec) {
    if (!deviceSpec || qkv.dataDevice != CUDA || qkv.dataType != FLOAT32 ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || qkv.dims[1] <= 0 ||
        heads.keys <= 0 || heads.values <= 0 || qkv.dims[2] != 2 * heads.keys * heads.keyDim + heads.values * heads.valueDim ||
        alpha.dims != std::vector<int>{1, qkv.dims[1], heads.values} || beta.dims != alpha.dims ||
        aLog.Count(0) != heads.values || dtBias.Count(0) != heads.values ||
        z.dataDevice != CUDA || z.dataType != FLOAT16 ||
        !SupportsGdnDimensions(heads.keyDim, heads.valueDim) || rows.empty()) {
        return false;
    }
    CudaDeviceScope guard(qkv.dataDeviceIds);
    const int device = FastllmCudaGetDevice();
    const int totalRows = qkv.dims[1];
    if (!PrepareOutput(coreOut, FLOAT16, {1, totalRows, heads.values * heads.valueDim}, device)) {
        return false;
    }
    return LaunchBatchGdnCaptureUpdatesFusedGateIndirect(
        qkv, alpha, beta, aLog, dtBias, z, normWeight,
        deviceSpec, int(rows.size()), coreOut,
        heads.keys, heads.values, 1e-6f / float(heads.keyDim), normEps, tiledOutput);
}

bool TryBatchGdnOutput(const std::vector<GdnDecodeRow> &requests, const Data &alpha, const Data &beta,
                       const Data &z, const Data &aLog, const Data &dtBias, const Data &norm,
                       int keyHeads, int valueHeads, int valueDim, float normEps, Data &output,
                       const void *deviceSpec, bool tiledOutput) {
    const int rows = int(requests.size());
    if (rows < 1 || z.dims != std::vector<int>{1, rows, valueHeads * valueDim} ||
        alpha.dims != std::vector<int>{1, rows, valueHeads} || beta.dims != alpha.dims) return false;
    CudaDeviceScope guard(z.dataDeviceIds);
    if (!PrepareOutput(output, z.dataType, z.dims, FastllmCudaGetDevice())) return false;
    if (deviceSpec && valueDim == 128 && requests[0].convolved && requests[0].convolved->cudaData) {
        // When convolved rows are contiguous views of one batched tensor, pass the base tensor directly.
        const uint8_t *basePtr = static_cast<const uint8_t *>(requests[0].convolved->cudaData);
        const size_t rowBytes = size_t(2 * keyHeads + valueHeads) * 128 * sizeof(float);
        bool contiguous = true;
        for (int i = 0; i < rows; ++i) {
            if (!requests[i].convolved || requests[i].convolved->dataType != FLOAT32 ||
                static_cast<const uint8_t *>(requests[i].convolved->cudaData) != basePtr + size_t(i) * rowBytes) {
                contiguous = false;
                break;
            }
        }
        if (contiguous) {
            Data qkvAll;
            qkvAll.FakeFrom(*requests[0].convolved, 0);
            qkvAll.Resize({1, rows, (2 * keyHeads + valueHeads) * 128});
            return LaunchBatchGdnDecodeOutputIndirect(
                qkvAll, alpha, beta, z, aLog, dtBias, norm, deviceSpec, rows,
                keyHeads, valueHeads, 1e-6f / 128.0f, normEps, output, tiledOutput);
        }
    }
    std::vector<Data> gates(rows), alphas(rows), betas(rows), outputs(rows);
    std::vector<FastllmCudaQwen4GdnDecodeRequest> native;
    native.reserve(rows);
    auto view = [](Data &out, const Data &source, int row) {
        out.FakeFrom(source, size_t(row) * source.dims.back() * source.unitSize);
        out.Resize({1, 1, source.dims.back()});
    };
    for (int i = 0; i < rows; ++i) {
        view(gates[i], z, i);
        view(alphas[i], alpha, i);
        view(betas[i], beta, i);
        view(outputs[i], output, i);
        native.push_back({requests[i].convolved, &alphas[i], &betas[i], &gates[i],
                          requests[i].state, &outputs[i]});
    }
    return FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(native, aLog, dtBias, norm,
                                                           keyHeads, valueHeads, 1e-6f / 128.0f, normEps, tiledOutput);
}

bool CanBatchQsa(const Data &input, DataType activation, int indexKvHeads, int headDim) {
    return input.dataDevice == CUDA && (activation == FLOAT16 || activation == BFLOAT16) && indexKvHeads == 1 &&
           (headDim == 128 || headDim == 256);
}
bool CanCompressQsa(int sequence, int ratio, int headDim, int rotaryDim) {
    return sequence > 0 && sequence <= ratio && ratio == 4 && headDim == 128 && rotaryDim == 64;
}
bool TrySelectExperts(const Data &logits, int topK, bool normalize, float scale, Data &ids, Data &scores) {
    if (logits.dataDevice != CUDA || logits.dims.empty()) return false;
    const int experts = logits.dims.back();
    const bool ok512 = logits.dataType == FLOAT32 && experts == 512 && topK == 10;
    const bool ok256 = (logits.dataType == FLOAT32 || logits.dataType == FLOAT16) &&
                       experts == 256 && topK == 8;
    if (!ok512 && !ok256) return false;
    FusedSoftmaxSelectExpert(logits, ids, scores, topK, normalize, scale, nullptr);
    return true;
}
static bool SupportsPleProjection(const Data &weight, int inputWidth) {
    return weight.dataType == FLOAT16 && weight.dims.size() == 2 &&
           weight.dims[1] == inputWidth && inputWidth > 512 && inputWidth != 640;
}
bool TryPleProjection(const Data &input, Data &weight, Data &out) {
    if (input.dataDevice != CUDA || input.dataType != FLOAT32 || input.dims.size() < 2 ||
        input.dims[1] <= 1 || !SupportsPleProjection(weight, input.dims.back())) return false;
    CudaDeviceScope guard(input.dataDeviceIds);
    auto dims = input.dims;
    dims.back() = weight.dims.front();
    weight.ToDevice(CUDA, input.dataDeviceIds);
    return PrepareOutput(out, FLOAT32, dims, FastllmCudaGetDevice()) &&
           FastllmCudaFp32Fp16IndependentRows(input, weight, out);
}
bool TryBatchPle(Data &residual, const Data &key, const Data &value, const Data &conv,
                 const Data &norm, const std::vector<const Data *> &histories, int embed, int groups,
                 int kernel, int dilation, float eps, const std::function<void(Data &, Data &, Data &)> &project) {
    if (histories.empty() || residual.dims.size() != 3 || residual.dims[0] != 1 ||
        residual.dims[1] != histories.size() || !residual.cudaData || groups <= 0 ||
        kernel < 2 || dilation <= 0) return false;
    const int channels = residual.dims.back();
    if (residual.dataType != FLOAT32 || residual.dataDevice != CUDA ||
        !SupportsPleProjection(key, embed) || !SupportsPleProjection(value, embed) ||
        conv.dataDevice != CUDA || conv.dataDeviceIds != residual.dataDeviceIds ||
        conv.dataType != FLOAT32 || !conv.cudaData || conv.Count(0) != size_t(channels)*kernel)
        return false;
    const std::vector<int> shape{(kernel - 1) * dilation, channels};
    for (auto *h : histories)
        if (!h || h->dims != shape || h->dataDevice != CUDA || h->dataDeviceIds != residual.dataDeviceIds ||
            h->dataType != FLOAT32 || !h->cudaData) return false;
    std::vector<float *> pointers;
    pointers.reserve(histories.size());
    for (auto *h : histories) pointers.push_back(static_cast<float *>(h->cudaData));
    Data k, q, v, gated, normalized;
    project(k, q, v);
    ToDataType(q, k.dataType);
    ToDataType(v, k.dataType);
    Qwen4PLEGate(k, q, v, groups, gated);
    Qwen4GroupedRMSNorm(gated, norm, eps, groups, normalized);
    AssertInFastLLM(FastllmCudaQwen4PLEDecodeBatch(normalized, gated, conv, pointers, residual, kernel, dilation),
                    "Qwen batch PLE history update failed.");
    return true;
}
}
