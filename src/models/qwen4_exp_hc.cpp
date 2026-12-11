#include "qwen4_exp_execution.h"
#include "utils.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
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
#endif
        auto reference = [&] {
            Data normalized, projection;
            Data *storage = nullptr;
#ifdef USE_CUDA
            const uint64_t hcInputRows = (!input.dims.empty() && input.dims.back() > 0)
                ? (input.Count(0) / input.dims.back()) : 0;
            if (blockOutput && inject && qwen4::UseHyperProjectionStorage(
                    input, down, *inject, hcInputRows, qwen4IndependentDecode)) {
                storage = &projection;
            }
#endif
            if (blockOutput) HyperCombineRMSNorm(input, *blockOutput, *previousInjection,
                                                 norm, *residual, normalized, storage);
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
        if (qwen4::TryHyperRead(input, blockOutput, previousInjection, norm, down, up, inject,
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
        if (injectionWeights != nullptr) {
            Data &injectionWeight =
                this->weight[prefix + "block_inject_weight.weight"];
            const bool halfProjectionWeights =
                downWeight.dataType == DataType::FLOAT16 &&
                injectionWeight.dataType == DataType::FLOAT16;
            const bool useProjectionStorage =
                projectionStorage != nullptr &&
                projectionStorage->dataType == DataType::FLOAT16 &&
                halfProjectionWeights;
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
                Linear(normalized, downWeight, Data(), lowRank);
                Linear(normalized, injectionWeight,
                       Data(), *injectionWeights);
                fastllm::Qwen4HyperPrepare(
                    lowRank, this->hcCount, lowRank);
                fastllm::Qwen4HyperInject(
                    *injectionWeights, this->hcCount, *injectionWeights);
            }
        } else {
            Linear(normalized, downWeight, Data(), lowRank);
            Mul(lowRank, 1.0f / (float)this->hcCount, lowRank);
            Silu(lowRank, lowRank);
        }
#ifdef USE_CUDA
#ifndef USE_ROCM
        if (factored) {
            auto &affine = weight[prefix + "hc_norm.weight"];
            if (qwen4::TryFactoredMix(*prefillResidual, normalized, affine, lowRank, upWeight, hcCount, mixedInput))
                return;
            GroupedRMSNorm(*prefillResidual, affine, normalized);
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
            Data *normalizedStorage) {
        fastllm::Qwen4HyperCombineRMSNorm(
            hyperInput, blockOutput, injectionWeights, normWeight,
            this->rms_norm_eps, this->hcCount, output, normalized,
            normalizedStorage,
            this->dataType == DataType::BFLOAT16 ? DataType::BFLOAT16 : DataType::FLOAT16);
    }
}
