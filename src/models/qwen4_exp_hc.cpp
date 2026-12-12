#include "qwen4_exp_execution.h"
#include "utils.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-cuda.cuh"
#include "qwen4_exp_tp.h"
bool FastllmCudaCustomPushHcAct4(const void *packedPartial, void *lowRankOut, void *injectOut,
                                 int rows, int rankDim, int groups, int deviceId);
bool FastllmCudaCustomPush16BCombineRmsNorm4(
        const void *blockIn, const void *hyperInput, const void *injection,
        const void *normWeight, void *residualOut, void *normalizedOut,
        void *normalizedHalfOut, int rows, int groups, int groupChannels,
        float eps, int shardRank, int deviceId);
bool FastllmCudaCustomPushAllGather4(const void *localIn, void *fullOut,
                                     int rows, int localCols, int dataType, int deviceId);
bool FastllmCudaQwen4ShardedHyperNorm(
        const fastllm::Data &input, const fastllm::Data *block, const fastllm::Data *prevInj,
        const fastllm::Data &normWeight, float eps, int groups, int shardRank, int shardCount,
        fastllm::Data *residualOut, fastllm::Data &normalizedLocalOut);
bool FastllmCudaQwen4HyperProjectRawPartial(
        const fastllm::Data &normalizedLocal, const fastllm::Data &downWeight,
        const fastllm::Data *injectWeight, fastllm::Data &packedPartialOut);
bool FastllmCudaQwen4Tp4AllGatherChannels(
        int rank, const int *devices4, const void *localIn, void *fullOut,
        int rows, int localCols, int dataType,
        void (*barrierFn)(void *), void *barrierCtx);
#endif

namespace fastllm {
    void Qwen4ExpModel::GroupedRMSNorm(const Data &input, Data &normWeight,
                                        Data &output) {
        AssertInFastLLM(!input.dims.empty() &&
                        input.dims.back() == this->hcCount * this->embed_dim,
                        "Qwen4-Exp grouped RMSNorm received an invalid hidden size.");
        fastllm::Qwen4GroupedRMSNorm(input, normWeight,
                                    this->rms_norm_eps,
                                    this->hcCount, output);
    }

    void Qwen4ExpModel::HcGroupedRMSNorm(const Data &input, Data &normWeight,
                                         Data &output, bool shardedHc) {
        AssertInFastLLM(!input.dims.empty() &&
                        input.dims.back() == this->hcCount * this->embed_dim,
                        "Qwen4-Exp grouped RMSNorm received an invalid hidden size.");
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (shardedHc && tpShardedHc && threadTpRank >= 0 && threadTpOwner && input.dataDevice == DataDevice::CUDA) {
            const int device = threadTpOwner->devices[threadTpRank];
            FastllmCudaSetDevice(device);
            normWeight.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            auto outDims = input.dims;
            outDims.back() = this->hcCount * (this->embed_dim / 4);
            AssertInFastLLM(qwen4::PrepareOutput(output, DataType::FLOAT32, outDims, device) &&
                FastllmCudaQwen4ShardedHyperNorm(input, nullptr, nullptr, normWeight,
                    this->rms_norm_eps, this->hcCount, threadTpRank, 4, nullptr, output),
                "Qwen4 TP4 sharded HcGroupedRMSNorm failed.");
            return;
        }
#endif
        fastllm::Qwen4GroupedRMSNorm(input, normWeight,
                                    this->rms_norm_eps,
                                    this->hcCount, output);
    }

    void Qwen4ExpModel::HyperRead(
            const Data &input, const std::string &prefix,
            Data &mixedInput, Data *injectionWeights,
            const Data *blockOutput, const Data *previousInjection,
            Data *residual, DataType mixedType) {
        Data &norm = weight[prefix + "hc_norm.weight"];
#ifdef USE_CUDA
        Data &down = weight[prefix + "input_mix_weight_down.weight"];
        Data &up = weight[prefix + "input_mix_weight_up.weight"];
        Data *inject = injectionWeights ? &weight[prefix + "block_inject_weight.weight"] : nullptr;
#if !defined(USE_ROCM)
        if (IsHcPrefixSharded(prefix) && input.dataDevice == DataDevice::CUDA) {
            Data normalizedLocal;
            if (blockOutput) {
                HyperCombineRMSNorm(input, *blockOutput, *previousInjection,
                                    norm, *residual, normalizedLocal, nullptr, true);
            } else {
                HcGroupedRMSNorm(input, norm, normalizedLocal, true);
            }
            HyperMixNormalized(normalizedLocal, prefix, mixedInput, injectionWeights, nullptr, nullptr, mixedType);
            return;
        }
#endif
#endif
        auto reference = [&] {
            Data normalized, projection;
            Data *storage = nullptr;
            bool skipFp32Norm = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const uint64_t hcInputRows = (!input.dims.empty() && input.dims.back() > 0)
                ? (input.Count(0) / input.dims.back()) : 0;
            if (blockOutput && inject && qwen4::UseHyperProjectionStorage(
                    input, down, *inject, hcInputRows, qwen4IndependentDecode)) {
                storage = &projection;
                static const bool allowSkipFp32Norm = []() {
                    const char *e = std::getenv("FASTLLM_SM75_COMBINE_SKIP_FP32_NORM");
                    const char *eHc = std::getenv("FASTLLM_SM75_FP8_HC_MULTIROW");
                    const char *eUp = std::getenv("FASTLLM_SM75_FP8_HC_UP_MULTIROW");
                    return !(e && e[0] == '0') && !(eHc && eHc[0] == '0') && !(eUp && eUp[0] == '0');
                }();
                if (allowSkipFp32Norm && FastllmCudaRuntimeArch() == 75 &&
                    hcCount == 4 && embed_dim == 2048 && hcInputRows >= 32 && hcInputRows <= 64 &&
                    down.dataType == DataType::FP8_E4M3_BLOCK_128 &&
                    up.dataType == DataType::FP8_E4M3_BLOCK_128 &&
                    inject->dataType == DataType::FLOAT16 &&
                    down.dims.size() == 2 && down.dims[0] == 256 && down.dims[1] == hcCount * embed_dim) {
                    skipFp32Norm = true;
                }
            }
#endif
            if (blockOutput) HyperCombineRMSNorm(input, *blockOutput, *previousInjection,
                                                 norm, *residual, normalized, storage, false, skipFp32Norm);
            else GroupedRMSNorm(input, norm, normalized);
#ifdef USE_CUDA
            if (inject && qwen4::TryHyperMix(qwen4IndependentDecode, normalized, storage, down, *inject, up, hcCount,
                                            mixedType, mixedInput, *injectionWeights)) return;
#endif
            if (mixedType == FLOAT32) HyperMixNormalized(normalized, prefix, mixedInput, injectionWeights, storage);
            else {
                Data mixedFloat;
                HyperMixNormalized(normalized, prefix, mixedFloat, injectionWeights, storage);
                ToDataType(mixedFloat, mixedInput, mixedType);
            }
        };
#ifdef USE_CUDA
        if (!deferredPrefillAllReduceData &&
            qwen4::TryHyperRead(input, blockOutput, previousInjection, norm, down, up, inject,
                residual, mixedInput, injectionWeights, mixedType, hcCount, rms_norm_eps,
                qwen4MtpDecodeEquivalentTarget, reference)) return;
#endif
        reference();
    }

    void Qwen4ExpModel::HyperMixNormalized(
            Data &normalized, const std::string &prefix,
            Data &mixedInput, Data *injectionWeights,
            const Data *projectionStorage, Data *prefillResidual, DataType prefillOutputType) {
        Data lowRank, inputMix;
        Data &downWeight =
            this->weight[prefix + "input_mix_weight_down.weight"];
        Data &upWeight =
            this->weight[prefix + "input_mix_weight_up.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (tpShardedHc && threadTpRank >= 0 && threadTpOwner &&
            normalized.dataDevice == DataDevice::CUDA &&
            !normalized.dims.empty() && normalized.dims.back() == this->hcCount * (this->embed_dim / 4)) {
            const int device = threadTpOwner->devices[threadTpRank];
            FastllmCudaSetDevice(device);
            const int localGroupCh = this->embed_dim / 4; // 512
            const int localCh = this->hcCount * localGroupCh; // 2048
            const int rows = int(normalized.Count(0) / localCh);
            const DataType outType = prefillOutputType;
            auto outDims = normalized.dims;
            outDims.back() = this->embed_dim;
            auto localOutDims = normalized.dims;
            localOutDims.back() = localGroupCh;
            auto lrDims = normalized.dims;
            lrDims.back() = downWeight.dims[0];
            Data *injWeight = injectionWeights ? &this->weight[prefix + "block_inject_weight.weight"] : nullptr;
            if (injectionWeights) {
                auto injDims = normalized.dims;
                injDims.back() = this->hcCount;
                AssertInFastLLM(qwen4::PrepareOutput(*injectionWeights, DataType::FLOAT32, injDims, device),
                    "Qwen4 TP4 sharded HC inject output alloc failed.");
            }
            AssertInFastLLM(qwen4::PrepareOutput(mixedInput, outType, outDims, device),
                "Qwen4 TP4 sharded HC mixed output alloc failed.");

            const bool usePush16B = (rows >= 1 && rows <= 8 && downWeight.dims[0] == 256 && this->hcCount == 4);
            if (usePush16B) {
                Data packedPartial, mixedLocal;
                AssertInFastLLM(
                    qwen4::PrepareOutput(packedPartial, DataType::FLOAT32, {rows, 264}, device) &&
                    qwen4::PrepareOutput(lowRank, DataType::FLOAT32, lrDims, device) &&
                    qwen4::PrepareOutput(mixedLocal, outType, localOutDims, device),
                    "Qwen4 TP4 sharded HC Push16B workspace alloc failed.");
                AssertInFastLLM(FastllmCudaQwen4HyperProjectRawPartial(
                    normalized, downWeight, injWeight, packedPartial),
                    "Qwen4 TP4 sharded HC raw partial projection failed.");
                if (!FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
                AssertInFastLLM(FastllmCudaCustomPushHcAct4(
                    packedPartial.cudaData, lowRank.cudaData,
                    injectionWeights ? injectionWeights->cudaData : nullptr,
                    rows, 256, 4, device),
                    "Qwen4 TP4 sharded HC Push16B HcAct failed.");
                AssertInFastLLM(FastllmCudaQwen4HyperMixProjected(
                    normalized, lowRank, upWeight, mixedLocal, this->hcCount),
                    "Qwen4 TP4 sharded HC local HyperMixProjected failed.");
                if (!FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
                AssertInFastLLM(FastllmCudaCustomPushAllGather4(
                    mixedLocal.cudaData, mixedInput.cudaData,
                    rows, localGroupCh, int(outType), device),
                    "Qwen4 TP4 sharded HC Push16B AllGather failed.");
                return;
            }

            Linear(normalized, downWeight, Data(), lowRank);
            if (lowRank.dataType != DataType::FLOAT32) ToDataType(lowRank, DataType::FLOAT32);
            ThreadTpAllReduce(lowRank);
            fastllm::Qwen4HyperPrepare(lowRank, this->hcCount, lowRank);
            if (injectionWeights) {
                Linear(normalized, *injWeight, Data(), *injectionWeights);
                if (injectionWeights->dataType != DataType::FLOAT32) ToDataType(*injectionWeights, DataType::FLOAT32);
                ThreadTpAllReduce(*injectionWeights);
                fastllm::Qwen4HyperInject(*injectionWeights, this->hcCount, *injectionWeights);
            }
            Data mixedLocal;
            Linear(lowRank, upWeight, Data(), inputMix);
            fastllm::Qwen4HyperMix(normalized, inputMix, this->hcCount, mixedLocal);
            if (mixedLocal.dataType != outType) ToDataType(mixedLocal, outType);
            AssertInFastLLM(FastllmCudaQwen4Tp4AllGatherChannels(
                threadTpRank, threadTpOwner->devices.data(),
                mixedLocal.cudaData, mixedInput.cudaData,
                rows, localGroupCh, int(outType),
                [](void *p) { static_cast<ThreadTpState *>(p)->AttnBarrier(); }, threadTpOwner),
                "Qwen4 TP4 sharded HC large-batch AllGather failed.");
            return;
        }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool factored = projectionStorage && prefillResidual && normalized.dims.size() == 2 &&
                              normalized.dims.back() == hcCount && normalized.dims != prefillResidual->dims;
        if (!factored && qwen4::TryPackedHyperMix(normalized, downWeight, upWeight,
                injectionWeights ? &weight[prefix + "block_inject_weight.weight"] : nullptr,
                hcCount, prefillOutputType, mixedInput, injectionWeights)) return;
        if (factored && injectionWeights && qwen4::TryFactoredHyperMix(
                *prefillResidual, *projectionStorage, normalized, weight[prefix + "hc_norm.weight"],
                downWeight, weight[prefix + "block_inject_weight.weight"], upWeight, hcCount,
                mixedInput, *injectionWeights, prefillOutputType)) return;
#endif
        bool factoredStillUnmaterialized = factored;
        auto ensureMaterializedNormalized = [&]() {
            if (factoredStillUnmaterialized) {
                GroupedRMSNorm(*prefillResidual, this->weight[prefix + "hc_norm.weight"], normalized);
                factoredStillUnmaterialized = false;
            }
        };
        if (injectionWeights != nullptr) {
            Data &injectionWeight =
                this->weight[prefix + "block_inject_weight.weight"];
            const uint64_t normRows = (!normalized.dims.empty() && normalized.dims.back() > 0)
                ? (normalized.Count(0) / normalized.dims.back()) : 0;
            const bool halfProjectionWeights =
                (downWeight.dataType == DataType::FLOAT16 ||
                 (downWeight.dataType == DataType::FP8_E4M3_BLOCK_128 && normRows >= 1 && normRows <= 16)) &&
                injectionWeight.dataType == DataType::FLOAT16;
            static const bool allowFp8HalfStorage = []() {
                const char *e = std::getenv("FASTLLM_SM75_HYPER_PROJ_FP16_IN");
                return !(e && e[0] == '0');
            }();
            const bool useProjectionStorage =
                projectionStorage != nullptr &&
                projectionStorage->dataType == DataType::FLOAT16 &&
                (downWeight.dataType == DataType::FLOAT16 ||
                 (allowFp8HalfStorage && downWeight.dataType == DataType::FP8_E4M3_BLOCK_128)) &&
                injectionWeight.dataType == DataType::FLOAT16;
            if (halfProjectionWeights &&
                (normalized.dataType == DataType::FLOAT32 ||
                 useProjectionStorage)) {
                const Data &projectionSource = useProjectionStorage
                    ? *projectionStorage : normalized;
                fastllm::Qwen4HyperProject(
                    projectionSource, downWeight, injectionWeight,
                    this->hcCount, lowRank, *injectionWeights,
                    DataType::FLOAT32);
            } else {
                ensureMaterializedNormalized();
                Linear(normalized, downWeight, Data(), lowRank);
                Linear(normalized, injectionWeight,
                       Data(), *injectionWeights);
                fastllm::Qwen4HyperPrepare(
                    lowRank, this->hcCount, lowRank);
                fastllm::Qwen4HyperInject(
                    *injectionWeights, this->hcCount, *injectionWeights);
            }
        } else {
            ensureMaterializedNormalized();
            Linear(normalized, downWeight, Data(), lowRank);
            Mul(lowRank, 1.0f / (float)this->hcCount, lowRank);
            Silu(lowRank, lowRank);
        }
#ifdef USE_CUDA
#ifndef USE_ROCM
        if (factoredStillUnmaterialized) {
            auto &affine = weight[prefix + "hc_norm.weight"];
            if (qwen4::TryFactoredMix(*prefillResidual, normalized, affine, lowRank, upWeight, hcCount, mixedInput))
                return;
            GroupedRMSNorm(*prefillResidual, affine, normalized);
            factoredStillUnmaterialized = false;
        }
#endif
        const uint64_t hcRows = !normalized.dims.empty() && normalized.dims.back() > 0
            ? normalized.Count(0) / normalized.dims.back() : 0;
        if ((!qwen4MtpDecodeEquivalentTarget || qwen4IndependentDecode ||
             (hcRows >= 1 && hcRows <= 64 && qwen4::SupportsSingleProjectedMix(upWeight, hcCount))) &&
            qwen4::TryProjectedMix(normalized, lowRank, upWeight, hcCount, mixedInput)) return;
#endif
        Linear(lowRank, upWeight, Data(), inputMix);
        fastllm::Qwen4HyperMix(normalized, inputMix, hcCount, mixedInput);
    }

    void Qwen4ExpModel::HyperCombine(const Data &hyperInput,
                                      const Data &blockOutput,
                                      const Data &injectionWeights,
                                      Data &output) {
        // The operation rounds mixed-dtype block/injection values to the
        // residual dtype internally, matching the previous explicit casts
        // without materializing temporary tensors.
        fastllm::Qwen4HyperCombine(hyperInput, blockOutput,
                                  injectionWeights, this->hcCount,
                                  output);
    }

    void Qwen4ExpModel::HyperCombineRMSNorm(
            const Data &hyperInput, const Data &blockOutput,
            const Data &injectionWeights, Data &normWeight,
            Data &output, Data &normalized,
            Data *normalizedStorage, bool shardedHc, bool skipFp32Norm) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (deferredPrefillAllReduceData == &blockOutput && threadTpRank >= 0 && threadTpOwner &&
            threadTpOwner->AttnWidth() == 4 && hyperInput.dataDevice == DataDevice::CUDA) {
            const bool isMoe5to4 = deferredPrefillAllReduceIsMoe && threadTpOwner->splitPlane5;
            deferredPrefillAllReduceData = nullptr;
            deferredPrefillAllReduceIsMoe = false;
            allowDeferPrefillAllReduce = false;
            const int device = threadTpOwner->devices[threadTpRank];
            FastllmCudaSetDevice(device);
            normWeight.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            const int rows = (!hyperInput.dims.empty() && hyperInput.dims.back() > 0)
                ? int(hyperInput.Count(0) / hyperInput.dims.back()) : 0;
            const bool canFuse = hyperInput.dataType == DataType::FLOAT32 &&
                blockOutput.dataType == DataType::FLOAT16 &&
                injectionWeights.dataType == DataType::FLOAT32 &&
                normWeight.dataType == DataType::FLOAT32 &&
                this->hcCount == 4 && this->embed_dim == 2048 && rows >= 1 && rows <= 64;
            if (canFuse) {
                const bool useShard = shardedHc && tpShardedHc;
                auto normDims = hyperInput.dims;
                if (useShard) normDims.back() = this->hcCount * (this->embed_dim / 4);
                bool prepOk = qwen4::PrepareOutput(output, DataType::FLOAT32, hyperInput.dims, device) &&
                    qwen4::PrepareOutput(normalized, DataType::FLOAT32, normDims, device);
                void *halfPtr = nullptr;
                if (prepOk && normalizedStorage && !useShard) {
                    prepOk = qwen4::PrepareOutput(*normalizedStorage, DataType::FLOAT16, hyperInput.dims, device);
                    halfPtr = prepOk ? normalizedStorage->cudaData : nullptr;
                }
                void *normOutPtr = (skipFp32Norm && halfPtr != nullptr && !useShard) ? nullptr : normalized.cudaData;
                if (prepOk && (isMoe5to4
                    ? FastllmCudaCustomPush16BCombineRmsNorm5to4(
                        blockOutput.cudaData, hyperInput.cudaData, injectionWeights.cudaData,
                        normWeight.cudaData, output.cudaData, normOutPtr, halfPtr,
                        rows, this->hcCount, this->embed_dim, this->rms_norm_eps,
                        useShard ? threadTpRank : -1, device)
                    : FastllmCudaCustomPush16BCombineRmsNorm4(
                        blockOutput.cudaData, hyperInput.cudaData, injectionWeights.cudaData,
                        normWeight.cudaData, output.cudaData, normOutPtr, halfPtr,
                        rows, this->hcCount, this->embed_dim, this->rms_norm_eps,
                        useShard ? threadTpRank : -1, device))) {
                    return;
                }
            }
            // Fallback: complete the deferred AllReduce before running unfused HyperCombineRMSNorm.
            if (isMoe5to4) deferredPrefillAllReduceIsMoe = true;
            ThreadTpAllReduce(const_cast<Data &>(blockOutput));
        }
        if (shardedHc && tpShardedHc && threadTpRank >= 0 && threadTpOwner && hyperInput.dataDevice == DataDevice::CUDA) {
            const int device = threadTpOwner->devices[threadTpRank];
            FastllmCudaSetDevice(device);
            normWeight.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            auto normDims = hyperInput.dims;
            normDims.back() = this->hcCount * (this->embed_dim / 4);
            AssertInFastLLM(
                qwen4::PrepareOutput(output, hyperInput.dataType, hyperInput.dims, device) &&
                qwen4::PrepareOutput(normalized, DataType::FLOAT32, normDims, device) &&
                FastllmCudaQwen4ShardedHyperNorm(hyperInput, &blockOutput, &injectionWeights, normWeight,
                    this->rms_norm_eps, this->hcCount, threadTpRank, 4, &output, normalized),
                "Qwen4 TP4 sharded HyperCombineRMSNorm failed.");
            return;
        }
#endif
        fastllm::Qwen4HyperCombineRMSNorm(
            hyperInput, blockOutput, injectionWeights, normWeight,
            this->rms_norm_eps, this->hcCount, output, normalized,
            normalizedStorage,
            this->dataType == DataType::BFLOAT16 ? DataType::BFLOAT16 : DataType::FLOAT16);
    }
}
