#pragma once

#include "contextconfig.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/multicuda/tp2prefill.h"
#endif

namespace fastllm {

#ifdef USE_CUDA

    inline void Qwen3CudaClearMultiDeviceState(Data &data) {
        for (auto &it : data.multiDeviceDatas) {
            delete it.second;
        }
        data.multiDeviceDatas.clear();
        data.multiDeviceData = false;
        data.ClearTensorParallelLayout();
    }

    inline void Qwen3CudaPrepareLocalOutput(Data &data, int device) {
        if (data.isFake) {
            data.isFake = false;
            data.cpuData = nullptr;
            data.cudaData = nullptr;
            data.deviceData = nullptr;
            data.expansionSize = 0;
            data.expansionBytes = 0;
        }

        bool needFree = false;
        if (data.dataDevice != DataDevice::CUDA) {
            needFree = data.cpuData != nullptr || data.cudaData != nullptr ||
                       data.deviceData != nullptr || data.expansionBytes != 0;
        } else if (!data.dataDeviceIds.empty() && data.dataDeviceIds[0] != device) {
            needFree = true;
        } else if (data.cudaData != nullptr) {
            int ptrDevice = GetPointerDeviceId(data.cudaData);
            needFree = ptrDevice >= 0 && ptrDevice != device;
        }
        if (needFree) {
            data.FreeSpace();
        }
        Qwen3CudaClearMultiDeviceState(data);
        data.dataDevice = DataDevice::CUDA;
        data.dataDeviceIds = {device};
        data.lockInCPU = false;
    }

    class Qwen3CudaDirectRunner {
    public:
        explicit Qwen3CudaDirectRunner(int deviceId) : deviceId(deviceId), device((BaseDevice*)&cudaDevice) {
            device->deviceIds = {deviceId};
        }

        int DeviceId() const {
            return deviceId;
        }

        void Run(const std::string &opType,
                 const DataDict &datas,
                 const FloatDict &floatParams = FloatDict(),
                 const IntDict &intParams = IntDict(),
                 const std::vector<std::string> &outputs = std::vector<std::string>(),
                 bool checkCanRun = true,
                 bool preserveFakeOutputs = false) {
            FastllmCudaSetDevice(deviceId);
            for (auto &name : outputs) {
                auto it = datas.find(name);
                if (it != datas.end() && it->second != nullptr) {
                    if (preserveFakeOutputs && it->second->isFake) {
                        AssertInFastLLM(
                            it->second->dataDevice == DataDevice::CUDA &&
                            it->second->cudaData != nullptr &&
                            (it->second->dataDeviceIds.empty() ||
                             it->second->dataDeviceIds[0] == deviceId),
                            "Qwen3 CUDA direct runner got an invalid "
                            "borrowed output.\n");
                        continue;
                    }
                    Qwen3CudaPrepareLocalOutput(*it->second, deviceId);
                }
            }
            if (checkCanRun) {
                AssertInFastLLM(device->CanRun(opType, datas, floatParams, intParams),
                                "Qwen3 CUDA direct runner can't run " + opType + ".\n");
            }
            device->Reshape(opType, datas, floatParams, intParams);
            device->Run(opType, datas, floatParams, intParams);
        }

    private:
        int deviceId;
        CudaDevice cudaDevice;
        BaseDevice *device;
    };

    namespace qwen3cuda {

    inline void Qwen3CudaRMSNorm(Qwen3CudaDirectRunner &runner,
                                 const Data &input, Data &weight,
                                 float eps, Data &output) {
        runner.Run("RMSNorm",
                   DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                   FloatDict{{"eps", eps}}, IntDict(), {"output"});
    }

    inline void Qwen3CudaEmbeddingDirect(Qwen3CudaDirectRunner &runner,
                                         const Data &input, Data &weight, Data &output) {
        runner.Run("EmbeddingDirect",
                   DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                   FloatDict(), IntDict(), {"output"}, false);
    }

    inline void Qwen3CudaRMSNormPart(Qwen3CudaDirectRunner &runner,
                                     const Data &input, Data &weight,
                                     float eps, int start, int end, Data &output) {
        runner.Run("RMSNormPart",
                   DataDict{{"input", (Data*)&input}, {"weight", &weight}, {"output", &output}},
                   FloatDict{{"eps", eps}}, IntDict{{"start", start}, {"end", end}}, {"output"});
    }

    inline void Qwen3CudaRMSNormPartGlobal(Qwen3CudaDirectRunner &runner,
                                           Data &input, Data &weight,
                                           float eps, int start, int end,
                                           int partChannelsGlobal, Data &output) {
        int partChannelsLocal = end - start;
        if (partChannelsGlobal <= 0 || partChannelsGlobal == partChannelsLocal) {
            Qwen3CudaRMSNormPart(runner, input, weight, eps, start, end, output);
            return;
        }

        AssertInFastLLM(&input == &output,
                        "Qwen3CudaRMSNormPartGlobal currently requires in-place output.\n");
        AssertInFastLLM(input.dataDevice == DataDevice::CUDA && input.cudaData != nullptr,
                        "Qwen3CudaRMSNormPartGlobal requires CUDA input.\n");
        AssertInFastLLM(weight.dataDevice == DataDevice::CUDA && weight.cudaData != nullptr,
                        "Qwen3CudaRMSNormPartGlobal requires CUDA weight.\n");
        AssertInFastLLM(input.dims.size() > 0,
                        "Qwen3CudaRMSNormPartGlobal requires non-empty input dims.\n");

        int axis = (int)input.dims.size() - 1;
        int outer = input.Count(0) / input.Count(axis);
        if (outer <= 0 || partChannelsLocal <= 0) {
            return;
        }

        FastllmCudaSetDevice(runner.DeviceId());
        float *sumBuffer = (float*)FastllmCudaMalloc(sizeof(float) * (size_t)outer);
        AssertInFastLLM(sumBuffer != nullptr,
                        "Qwen3CudaRMSNormPartGlobal failed to allocate sum buffer.\n");

        bool ok = FastllmCudaRMSNormPartSum2(input, sumBuffer, start, end);
        ForceDeviceSync();
        if (ok) {
            FastllmNcclAllReduce(sumBuffer, sumBuffer, outer,
                                 (int)DataType::FLOAT32, runner.DeviceId());
            ForceDeviceSync();
            ok = FastllmCudaRMSNormPartApply(input, weight, output, sumBuffer,
                                             eps, start, end, partChannelsGlobal);
            ForceDeviceSync();
        }

        FastllmCudaFree(sumBuffer);
        AssertInFastLLM(ok, "Qwen3CudaRMSNormPartGlobal failed.\n");
    }

    inline void Qwen3CudaRMSNormTwoPartsGlobal(Qwen3CudaDirectRunner &runner,
                                               Data &input,
                                               Data &firstWeight,
                                               Data &secondWeight,
                                               float eps,
                                               int firstStart,
                                               int firstEnd,
                                               int firstChannelsGlobal,
                                               int secondStart,
                                               int secondEnd,
                                               int secondChannelsGlobal,
                                               Data &output) {
        AssertInFastLLM(&input == &output,
                        "Qwen3CudaRMSNormTwoPartsGlobal currently requires in-place output.\n");
        int firstChannelsLocal = firstEnd - firstStart;
        int secondChannelsLocal = secondEnd - secondStart;
        bool firstNeedsReduce = firstChannelsGlobal > 0 &&
                                firstChannelsGlobal != firstChannelsLocal;
        bool secondNeedsReduce = secondChannelsGlobal > 0 &&
                                 secondChannelsGlobal != secondChannelsLocal;
        if (!firstNeedsReduce && !secondNeedsReduce) {
            Qwen3CudaRMSNormPart(runner, input, firstWeight, eps,
                                 firstStart, firstEnd, output);
            Qwen3CudaRMSNormPart(runner, input, secondWeight, eps,
                                 secondStart, secondEnd, output);
            return;
        }
        if (!firstNeedsReduce || !secondNeedsReduce) {
            Qwen3CudaRMSNormPartGlobal(runner, input, firstWeight, eps,
                                       firstStart, firstEnd,
                                       firstChannelsGlobal, output);
            Qwen3CudaRMSNormPartGlobal(runner, input, secondWeight, eps,
                                       secondStart, secondEnd,
                                       secondChannelsGlobal, output);
            return;
        }

        AssertInFastLLM(input.dataDevice == DataDevice::CUDA && input.cudaData != nullptr,
                        "Qwen3CudaRMSNormTwoPartsGlobal requires CUDA input.\n");
        AssertInFastLLM(firstWeight.dataDevice == DataDevice::CUDA &&
                        firstWeight.cudaData != nullptr &&
                        secondWeight.dataDevice == DataDevice::CUDA &&
                        secondWeight.cudaData != nullptr,
                        "Qwen3CudaRMSNormTwoPartsGlobal requires CUDA weights.\n");
        AssertInFastLLM(input.dims.size() > 0,
                        "Qwen3CudaRMSNormTwoPartsGlobal requires non-empty input dims.\n");

        int axis = (int)input.dims.size() - 1;
        int outer = input.Count(0) / input.Count(axis);
        if (outer <= 0 || firstChannelsLocal <= 0 || secondChannelsLocal <= 0) {
            return;
        }

        FastllmCudaSetDevice(runner.DeviceId());
        float *sumBuffer = (float*)FastllmCudaMalloc(sizeof(float) * (size_t)outer * 2);
        AssertInFastLLM(sumBuffer != nullptr,
                        "Qwen3CudaRMSNormTwoPartsGlobal failed to allocate sum buffer.\n");

        bool ok = FastllmCudaRMSNormPartSum2(input, sumBuffer,
                                             firstStart, firstEnd) &&
                  FastllmCudaRMSNormPartSum2(input, sumBuffer + outer,
                                             secondStart, secondEnd);
        ForceDeviceSync();
        if (ok) {
            FastllmNcclAllReduce(sumBuffer, sumBuffer, outer * 2,
                                 (int)DataType::FLOAT32, runner.DeviceId());
            ForceDeviceSync();
            ok = FastllmCudaRMSNormPartApply(input, firstWeight, output,
                                             sumBuffer, eps,
                                             firstStart, firstEnd,
                                             firstChannelsGlobal) &&
                 FastllmCudaRMSNormPartApply(input, secondWeight, output,
                                             sumBuffer + outer, eps,
                                             secondStart, secondEnd,
                                             secondChannelsGlobal);
            ForceDeviceSync();
        }

        FastllmCudaFree(sumBuffer);
        AssertInFastLLM(ok, "Qwen3CudaRMSNormTwoPartsGlobal failed.\n");
    }

    inline void Qwen3CudaLinear(Qwen3CudaDirectRunner &runner,
                                Data &input, Data &weight,
                                const Data &bias, Data &output,
                                bool keepTpReplicated = false) {
        IntDict intParams;
        if (keepTpReplicated) {
            intParams["keepTpReplicated"] = 1;
        }
        runner.Run("Linear",
                   DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias}, {"output", &output}},
                   FloatDict(), intParams, {"output"});
    }

    inline void Qwen3CudaTopK(Qwen3CudaDirectRunner &runner,
                              Data &input, Data &output, int topk) {
        runner.Run("TopK",
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict{{"topk", topk}}, {"output"});
    }

    inline void Qwen3CudaLinearSwiglu(Qwen3CudaDirectRunner &runner,
                                      Data &input, Data &weight,
                                      const Data &bias, Data &middle, Data &output) {
        runner.Run("LinearSwiglu",
                   DataDict{{"input", &input}, {"weight", &weight}, {"bias", (Data*)&bias},
                            {"middle", &middle}, {"output", &output}},
                   FloatDict(), IntDict(), {"middle", "output"});
    }

    inline void Qwen3CudaSwiglu(Qwen3CudaDirectRunner &runner,
                                Data &input, Data &output) {
        runner.Run("Swiglu",
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict(), {"output"});
    }

    inline void Qwen3CudaLinearAddBlock(Qwen3CudaDirectRunner &runner,
                                        Data *input, Data *weight, Data *bias,
                                        Data *middle, Data *output) {
        runner.Run("LinearAdd",
                   DataDict{{"input", input}, {"weight", weight}, {"bias", bias},
                            {"middle", middle}, {"output", output}},
                   FloatDict(), IntDict(), {"middle"});
    }

    inline bool Qwen3CudaEnvDefaultEnabled(const char *name) {
        const char *env = std::getenv(name);
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0 &&
               std::strcmp(env, "off") != 0 && std::strcmp(env, "OFF") != 0 &&
               std::strcmp(env, "no") != 0 && std::strcmp(env, "NO") != 0;
    }

    inline int Qwen3CudaEnvInt(const char *name, int fallback) {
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

    inline bool Qwen3CudaTryRMSNormLinearFp8(
            Qwen3CudaDirectRunner &runner,
            Data &input, Data &normWeight, float eps,
            Data &weight, const Data &bias, Data &output) {
        if (GetFastllmEnv().cudaGraph ||
            input.dims.empty() || weight.dims.size() != 2 ||
            input.cudaData == nullptr || normWeight.cudaData == nullptr ||
            weight.cudaData == nullptr ||
            input.dataType != DataType::FLOAT16 ||
            normWeight.dataType != DataType::FLOAT32 ||
            weight.dataType != DataType::FP8_E4M3 ||
            weight.blockM != 128 || weight.blockK != 128 ||
            weight.scales.empty() ||
            (bias.dims.size() > 0 &&
             bias.dataType != DataType::FLOAT32)) {
            return false;
        }
        int n = input.Count(0) / input.dims.back();
        int m = input.dims.back();
        int k = weight.dims[0];
        if (n < 64 || m != 5120 || k <= 0 || (k % 128) != 0 ||
            weight.dims[1] != m ||
            normWeight.Count(0) != m) {
            return false;
        }
        std::vector<int> outputDims = input.dims;
        outputDims.back() = k;
        output.dataType = input.dataType;
        Qwen3CudaPrepareLocalOutput(output, runner.DeviceId());
        output.Resize(outputDims);
        output.Allocate(false);
        return FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNorm(
            input, normWeight, eps, weight, bias, output, n, m, k);
    }

    inline bool Qwen3CudaTryRMSNormLinearFp8Materialize(
            Qwen3CudaDirectRunner &runner,
            Data &input, Data &normWeight, float eps,
            Data &normOutput,
            Data &weight, const Data &bias, Data &output) {
        if (GetFastllmEnv().cudaGraph ||
            input.dims.empty() || weight.dims.size() != 2 ||
            input.cudaData == nullptr || normWeight.cudaData == nullptr ||
            weight.cudaData == nullptr ||
            input.dataType != DataType::FLOAT16 ||
            normWeight.dataType != DataType::FLOAT32 ||
            weight.dataType != DataType::FP8_E4M3 ||
            weight.blockM != 128 || weight.blockK != 128 ||
            weight.scales.empty() ||
            (bias.dims.size() > 0 &&
             bias.dataType != DataType::FLOAT32)) {
            return false;
        }
        int n = input.Count(0) / input.dims.back();
        int m = input.dims.back();
        int k = weight.dims[0];
        if (n < 64 || m != 5120 || k <= 0 || (k % 128) != 0 ||
            weight.dims[1] != m ||
            normWeight.Count(0) != m) {
            return false;
        }

        normOutput.dataType = input.dataType;
        Qwen3CudaPrepareLocalOutput(normOutput, runner.DeviceId());
        normOutput.Resize(input.dims);
        normOutput.Allocate(false);

        std::vector<int> outputDims = input.dims;
        outputDims.back() = k;
        output.dataType = input.dataType;
        Qwen3CudaPrepareLocalOutput(output, runner.DeviceId());
        output.Resize(outputDims);
        output.Allocate(false);
        return FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
            input, normWeight, eps, normOutput,
            weight, bias, output, n, m, k);
    }

    inline bool Qwen3CudaCanUseTpFp8ExactResidual(
            const Data &input, const Data &weight, const Data &bias,
            const Data &hiddenStates, int gpuId,
            bool inputIsGateUp = false) {
        if (!Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_EXACT_RESIDUAL_TP") ||
            input.dims.empty() || weight.dims.size() != 2 ||
            hiddenStates.dims.empty() || !bias.dims.empty() ||
            input.dataType != DataType::FLOAT16 ||
            hiddenStates.dataType != DataType::FLOAT16 ||
            weight.dataType != DataType::FP8_E4M3 ||
            weight.blockM != 128 || weight.blockK != 128 ||
            weight.scales.empty() ||
            input.dims.back() !=
                weight.dims[1] * (inputIsGateUp ? 2 : 1) ||
            hiddenStates.dims.back() != weight.dims[0] ||
            (weight.dims[0] % 128) != 0 ||
            (weight.dims[1] % 128) != 0) {
            return false;
        }
        int tokens = input.Count(0) / input.dims.back();
        int minTokens = Qwen3CudaEnvInt(
            "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_EXACT_RESIDUAL_TP_MIN_BATCH",
            128);
        return tokens >= minTokens &&
               !FastllmCanUseTP2P2PAllReduceAdd(
                   hiddenStates.Count(0),
                   (int)hiddenStates.dataType, gpuId);
    }

    inline bool Qwen3CudaCanUseSwigluLinearAdd(
            const Data &input, const Data &gateUp, const Data &down,
            const Data &downBias, const Data &hiddenStates) {
        if (input.dims.empty() || gateUp.dims.size() != 2 || down.dims.size() != 2 ||
            hiddenStates.dims.empty()) {
            return false;
        }
        if (input.dims.back() <= 0) {
            return false;
        }
        int inter = down.dims[1];
        int hidden = hiddenStates.dims.back();
        return (input.dataType == DataType::FLOAT16 || input.dataType == DataType::BFLOAT16) &&
               hiddenStates.dataType == input.dataType &&
               down.dataType == DataType::FP8_E4M3 &&
               down.blockM == 128 && down.blockK == 128 && !down.scales.empty() &&
               gateUp.dims[0] == inter * 2 && down.dims[0] == hidden &&
               (inter % 128) == 0 && (hidden % 128) == 0 &&
               (downBias.dims.empty() || downBias.dataType == DataType::FLOAT32);
    }

    inline bool Qwen3CudaCanUseTritonSwigluLinear(
            int tokens, const Data &gateUp, const Data &down, const Data &downBias) {
        // Preserve the fused gate/up GEMM and repacked weight paths.
        return (gateUp.dataType == DataType::FP8_E4M3 ||
                gateUp.dataType == DataType::FP8_E4M3_BLOCK_128) &&
               !FastllmCudaHasFp8MarlinLayout(down) &&
               CanUseCudaTritonSwigluLinear(tokens, !downBias.dims.empty());
    }

    inline bool Qwen3CudaTrySwigluLinearResidualReduce(
            Qwen3CudaDirectRunner &runner,
            Data &input, Data &gateUp, Data &gateUpBias,
            Data &down, Data &downBias,
            Data &gateUpResult, Data &swigluResult, Data &middle, Data &hiddenStates,
            bool tensorParallel) {
        if (tensorParallel ||
            !Qwen3CudaCanUseSwigluLinearAdd(input, gateUp, down, downBias, hiddenStates)) {
            return false;
        }
        int tokens = input.Count(0) / input.dims.back();
        bool cutlass = CanUseCudaCutlassSwigluLinear(tokens);
        bool triton = Qwen3CudaCanUseTritonSwigluLinear(tokens, gateUp, down, downBias);
        if (!cutlass && !triton) {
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
        if (cutlass && FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAdd(
                gateUpResult, down, downBias, hiddenStates, n, m, k)) {
            return true;
        }
        if (!(cutlass && FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(
                gateUpResult, down, downBias, middle, n, m, k)) &&
            !(triton && DoCudaTritonSwigluLinear(gateUpResult, down, downBias, middle))) {
            Qwen3CudaSwiglu(runner, gateUpResult, swigluResult);
            Qwen3CudaLinearAddBlock(runner, &swigluResult, &down, &downBias, &middle, &hiddenStates);
            return true;
        }
        FastllmCudaAddTo(hiddenStates, middle, 1.0f);
        return true;
    }

    inline bool Qwen3CudaTryTpSwigluLinearResidualReduce(
            Qwen3CudaDirectRunner &runner,
            Data &input, Data &gateUp, Data &gateUpBias,
            Data &down, Data &downBias,
            Data &gateUpResult, Data &middle,
            Data &hiddenStates,
            bool tensorParallel, bool firstTensorParallelRank,
            int gpuId, Data *preRmsWeight = nullptr,
            float preRmsEps = 0.0f) {
        if (!tensorParallel ||
            !Qwen3CudaCanUseSwigluLinearAdd(
                input, gateUp, down, downBias, hiddenStates)) {
            return false;
        }
        int tokens = input.Count(0) / input.dims.back();
        bool cutlass = CanUseCudaCutlassSwigluLinear(tokens, true);
        bool triton = Qwen3CudaCanUseTritonSwigluLinear(tokens, gateUp, down, downBias);
        if (!cutlass && !triton) {
            return false;
        }

        if (preRmsWeight != nullptr) {
            if (!cutlass || !Qwen3CudaEnvDefaultEnabled(
                    "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_RMSNORM_QUANT_TP")) {
                return false;
            }
            if (!Qwen3CudaTryRMSNormLinearFp8(
                    runner, input, *preRmsWeight, preRmsEps,
                    gateUp, gateUpBias, gateUpResult)) {
                return false;
            }
        } else {
            Qwen3CudaLinear(
                runner, input, gateUp, gateUpBias, gateUpResult);
        }
        std::vector<int> dims = gateUpResult.dims;
        dims.back() = down.dims[0];
        middle.dataType = gateUpResult.dataType;
        Qwen3CudaPrepareLocalOutput(middle, runner.DeviceId());
        middle.Resize(dims);
        middle.Allocate(false);
        int n = gateUpResult.Count(0) / gateUpResult.dims.back();
        int m = gateUpResult.dims.back() / 2;
        int k = down.dims[0];
        bool useQuant = FastllmCanUseTP2WHT6AllReduceAdd(
            hiddenStates.Count(0), (int)hiddenStates.dataType, gpuId);
        bool useP2P = FastllmCanUseTP2P2PAllReduceAdd(
                hiddenStates.Count(0),
                (int)hiddenStates.dataType, gpuId);
        bool directPartialOutput =
            !firstTensorParallelRank && !useP2P && !useQuant &&
            (!cutlass || Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_TP_DIRECT_OUTPUT"));
        bool exactResidual = false;
        if (cutlass && firstTensorParallelRank && !useP2P && !useQuant &&
            Qwen3CudaCanUseTpFp8ExactResidual(
                gateUpResult, down, downBias, hiddenStates, gpuId, true)) {
            exactResidual =
                FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAdd(
                    gateUpResult, down, downBias,
                    hiddenStates, n, m, k);
        }
        if (!exactResidual &&
            !(cutlass && FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(
                gateUpResult, down, downBias,
                directPartialOutput ? hiddenStates : middle,
                n, m, k)) &&
            !(triton && DoCudaTritonSwigluLinear(
                gateUpResult, down, downBias,
                directPartialOutput ? hiddenStates : middle))) {
            return false;
        }

        if (useQuant && FastllmTryTP2WHT6AllReduceAdd(middle, hiddenStates, gpuId)) {
            return true;
        }
        if (useP2P &&
            FastllmTryTP2P2PAllReduceAdd(
                middle.cudaData, hiddenStates.cudaData,
                hiddenStates.Count(0),
                (int)hiddenStates.dataType, gpuId)) {
            return true;
        }
        if (firstTensorParallelRank) {
            if (!exactResidual) {
                FastllmCudaAddTo(hiddenStates, middle, 1.0f);
            }
        } else if (!directPartialOutput) {
            FastllmCudaCopyFromDeviceToDevice(
                hiddenStates.cudaData, middle.cudaData,
                hiddenStates.GetBytes());
        }
        FastllmNcclAllReduce(
            hiddenStates.cudaData, hiddenStates.cudaData,
            hiddenStates.Count(0), hiddenStates.dataType, gpuId);
        return true;
    }

    inline bool Qwen3CudaTryTpGdnOutputGateLinearResidualReduce(
            Qwen3CudaDirectRunner &runner,
            const Data &headMajorInput, Data &normWeight,
            const Data &combinedGateInput,
            int batch, int seqLen, int gateOffset,
            int gateHeads, float eps,
            Data &weight, Data &bias,
            Data &middle, Data &hiddenStates,
            bool tensorParallel, bool firstTensorParallelRank,
            int gpuId) {
        if (GetFastllmEnv().cudaGraph ||
            !GetFastllmEnv().cudaTriton ||
            !tensorParallel ||
            !Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_GDN_OUTPUT_GATE_QUANT_TP") ||
            batch <= 0 || seqLen <= 0 ||
            gateOffset < 0 || gateHeads <= 0 ||
            headMajorInput.dataType != DataType::FLOAT16 ||
            normWeight.dataType != DataType::FLOAT32 ||
            combinedGateInput.dataType != DataType::FLOAT16 ||
            hiddenStates.dataType != DataType::FLOAT16 ||
            weight.dataType != DataType::FP8_E4M3 ||
            weight.blockM != 128 || weight.blockK != 128 ||
            weight.scales.empty() ||
            weight.dims.size() != 2 ||
            hiddenStates.dims.empty() ||
            !bias.dims.empty()) {
            return false;
        }

        int n = batch * seqLen;
        int m = gateHeads * 128;
        int k = weight.dims[0];
        int minTokens = Qwen3CudaEnvInt(
            "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_GDN_OUTPUT_GATE_QUANT_TP_MIN_BATCH",
            128);
        if (n < minTokens || m <= 0 || k <= 0 ||
            (m % 128) != 0 || (k % 128) != 0 ||
            weight.dims[1] != m ||
            hiddenStates.dims.back() != k ||
            hiddenStates.Count(0) != (uint64_t)n * k ||
            normWeight.Count(0) != 128) {
            return false;
        }

        middle.dataType = hiddenStates.dataType;
        Qwen3CudaPrepareLocalOutput(middle, runner.DeviceId());
        middle.Resize(hiddenStates.dims);
        middle.Allocate(false);

        bool useQuant = FastllmCanUseTP2WHT6AllReduceAdd(
            hiddenStates.Count(0), (int)hiddenStates.dataType, gpuId);
        bool useP2P = FastllmCanUseTP2P2PAllReduceAdd(
            hiddenStates.Count(0),
            (int)hiddenStates.dataType, gpuId);
        bool directPartialOutput =
            !firstTensorParallelRank && !useP2P && !useQuant &&
            Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_TP_DIRECT_OUTPUT");
        int exactMinTokens = Qwen3CudaEnvInt(
            "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_EXACT_RESIDUAL_TP_MIN_BATCH",
            128);
        bool exactResidual = false;
        if (firstTensorParallelRank && !useP2P && !useQuant &&
            n >= exactMinTokens &&
            Qwen3CudaEnvDefaultEnabled(
                "FASTLLM_CUDA_CUTLASS_LINEAR_FP8_EXACT_RESIDUAL_TP")) {
            exactResidual =
                FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
                    headMajorInput, normWeight, combinedGateInput,
                    batch, seqLen, gateOffset, gateHeads, eps,
                    weight, bias, hiddenStates, n, m, k);
        }
        if (!exactResidual &&
            !FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
                headMajorInput, normWeight, combinedGateInput,
                batch, seqLen, gateOffset, gateHeads, eps,
                weight, bias,
                directPartialOutput ? hiddenStates : middle,
                n, m, k)) {
            return false;
        }

        if (useQuant && FastllmTryTP2WHT6AllReduceAdd(middle, hiddenStates, gpuId)) {
            return true;
        }
        if (useP2P &&
            FastllmTryTP2P2PAllReduceAdd(
                middle.cudaData, hiddenStates.cudaData,
                hiddenStates.Count(0),
                (int)hiddenStates.dataType, gpuId)) {
            return true;
        }
        if (firstTensorParallelRank) {
            if (!exactResidual) {
                FastllmCudaAddTo(hiddenStates, middle, 1.0f);
            }
        } else if (!directPartialOutput) {
            FastllmCudaCopyFromDeviceToDevice(
                hiddenStates.cudaData, middle.cudaData,
                hiddenStates.GetBytes());
        }
        FastllmNcclAllReduce(
            hiddenStates.cudaData, hiddenStates.cudaData,
            hiddenStates.Count(0), hiddenStates.dataType,
            gpuId);
        return true;
    }

    inline void Qwen3CudaSplit(Qwen3CudaDirectRunner &runner,
                               Data &input, int axis, int start, int end, Data &output) {
        runner.Run("Split",
                   DataDict{{"input", &input}, {"output", &output}},
                   FloatDict(), IntDict{{"axis", axis}, {"start", start}, {"end", end}}, {"output"});
    }

    inline void Qwen3CudaCat(Qwen3CudaDirectRunner &runner,
                             Data &input0, Data &input1, int axis, Data &output) {
        runner.Run("Cat",
                   DataDict{{"input0", &input0}, {"input1", &input1}, {"output", &output}},
                   FloatDict(), IntDict{{"axis", axis}}, {"output"});
    }

    inline void Qwen3CudaCatBatch(Qwen3CudaDirectRunner &runner,
                                  std::vector<Data*> &inputs, int axis, Data &output) {
        runner.Run("CatBatch",
                   DataDict{{"input", (Data*)inputs.data()}, {"output", &output}},
                   FloatDict(), IntDict{{"axis", axis}, {"input___batch", (int)inputs.size()}},
                   {"output"});
    }

    inline void Qwen3CudaPermuteSelf(Qwen3CudaDirectRunner &runner,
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

    inline void Qwen3CudaPermuteTo(Qwen3CudaDirectRunner &runner,
                                   const Data &input,
                                   const std::vector<int> &axis,
                                   Data &output) {
        AssertInFastLLM(axis.size() == input.dims.size(),
                        "Qwen3CudaPermuteTo got incompatible axis.\n");
        std::vector<int> outputDims;
        outputDims.reserve(axis.size());
        for (int dim : axis) {
            AssertInFastLLM(dim >= 0 && dim < (int)input.dims.size(),
                            "Qwen3CudaPermuteTo got invalid axis.\n");
            outputDims.push_back(input.dims[dim]);
        }
        Qwen3CudaPrepareLocalOutput(output, runner.DeviceId());
        output.dataType = input.dataType;
        output.UpdateUnitSize();
        output.Resize(outputDims);
        output.Allocate(false);
        AssertInFastLLM(FastllmCudaPermuteTo(input, output, axis),
                        "Qwen3CudaPermuteTo CUDA kernel failed.\n");
    }

    inline void Qwen3CudaRopeEncoding(Qwen3CudaDirectRunner &runner,
                                      Data &input, const Data &positionIds,
                                      int rotaryDim, float ropeTheta, float ropeScale,
                                      const RopeConfig *ropeConfig = nullptr) {
        if (ropeConfig) {
            runner.Run("YarnRopeEncoding",
                       DataDict{{"input", &input}, {"positionIds", (Data*)&positionIds}},
                       ropeConfig->Params(),
                       ropeConfig->PositionParams(positionIds.dims.size() == 2 && positionIds.dims[0] == 3));
            return;
        }
        runner.Run("RopeEncoding",
                   DataDict{{"input", &input}, {"positionIds", (Data*)&positionIds}},
                   FloatDict{{"ropeTheta", ropeTheta}, {"ropeScale", ropeScale}},
                   IntDict{{"rotaryDim", rotaryDim}});
    }

    inline void Qwen3CudaAddTo(Qwen3CudaDirectRunner &runner,
                               Data &input0, const Data &input1, float alpha = 1.0f) {
        runner.Run("AddTo",
                   DataDict{{"input0", &input0}, {"input1", (Data*)&input1}},
                   FloatDict{{"alpha", alpha}}, IntDict());
    }

    inline bool Qwen3CudaTryTP2P2PAllReduceAddResidual(
            Data &partial, Data &hiddenStates, int gpuId) {
        AssertInFastLLM(partial.dataType == hiddenStates.dataType &&
                        partial.Count(0) == hiddenStates.Count(0),
                        "Qwen3CudaTryTP2P2PAllReduceAddResidual got "
                        "incompatible tensors.\n");
        return FastllmTryTP2P2PAllReduceAdd(
            partial.cudaData, hiddenStates.cudaData,
            hiddenStates.Count(0), (int)hiddenStates.dataType, gpuId);
    }

    inline void Qwen3CudaSoftmax(Qwen3CudaDirectRunner &runner,
                                 const Data &input, Data &output, int axis) {
        runner.Run("SoftMax",
                   DataDict{{"input", (Data*)&input}, {"output", &output}},
                   FloatDict(), IntDict{{"axis", axis}}, {"output"});
    }

    inline void Qwen3CudaSigmoid(Qwen3CudaDirectRunner &runner,
                                 const Data &input, Data &output) {
        runner.Run("Sigmoid",
                   DataDict{{"input", (Data*)&input}, {"output", &output}},
                   FloatDict(), IntDict(), {"output"});
    }

    inline void Qwen3CudaSelectExpert(Qwen3CudaDirectRunner &runner,
                                      const Data &logits, Data &index, Data &score,
                                      int topk, bool needNorm,
                                      float routeScale, const Data *gateBias) {
        DataDict datas = {{"logits", (Data*)&logits}, {"index", &index}, {"score", &score}};
        if (gateBias != nullptr) {
            datas["gateBias"] = (Data*)gateBias;
        }
        runner.Run("SelectExpert", datas,
                   FloatDict{{"routeScale", routeScale}},
                   IntDict{{"topk", topk}, {"needNorm", needNorm ? 1 : 0}},
                   {"index", "score"});
    }

    inline bool Qwen3CudaTryFusedSoftmaxSelectExpert(
            Qwen3CudaDirectRunner &runner, const Data &logits,
            Data &index, Data &score, int topk, bool needNorm,
            float routeScale, const Data *gateBias) {
        if (logits.dims.empty() || logits.dims.back() != 256 || logits.Count(0) == 0 || topk != 8 ||
            (logits.dataType != DataType::FLOAT16 &&
             logits.dataType != DataType::BFLOAT16 &&
             logits.dataType != DataType::FLOAT32)) {
            return false;
        }
        if (gateBias != nullptr && !gateBias->dims.empty() &&
            (gateBias->dataType != DataType::FLOAT32 || gateBias->Count(0) != 256)) {
            return false;
        }
        DataDict datas = {{"logits", (Data*)&logits}, {"index", &index}, {"score", &score}};
        if (gateBias != nullptr) {
            datas["gateBias"] = (Data*)gateBias;
        }
        runner.Run("FusedSoftmaxSelectExpert", datas,
                   FloatDict{{"routeScale", routeScale}},
                   IntDict{{"topk", topk}, {"needNorm", needNorm ? 1 : 0}},
                   {"index", "score"});
        return true;
    }

    inline bool Qwen3CudaTryFusedSigmoidSelectExpert(
            Qwen3CudaDirectRunner &runner, const Data &logits,
            Data &index, Data &score, int topk, bool needNorm,
            float routeScale, const Data *gateBias) {
        if (logits.dims.empty() || logits.dims.back() != 256 || logits.Count(0) == 0 || topk != 10 ||
            (logits.dataType != DataType::FLOAT16 &&
             logits.dataType != DataType::BFLOAT16 &&
             logits.dataType != DataType::FLOAT32)) {
            return false;
        }
        if (gateBias != nullptr && !gateBias->dims.empty() &&
            ((gateBias->dataType != DataType::FLOAT32 &&
              gateBias->dataType != DataType::FLOAT16 &&
              gateBias->dataType != DataType::BFLOAT16) ||
             gateBias->Count(0) != 256)) {
            return false;
        }
        DataDict datas = {{"logits", (Data*)&logits}, {"index", &index}, {"score", &score}};
        if (gateBias != nullptr) {
            datas["gateBias"] = (Data*)gateBias;
        }
        runner.Run("FusedSigmoidSelectExpert", datas,
                   FloatDict{{"routeScale", routeScale}},
                   IntDict{{"topk", topk}, {"needNorm", needNorm ? 1 : 0}},
                   {"index", "score"});
        return true;
    }

    inline void Qwen3CudaToDataType(Qwen3CudaDirectRunner &runner, Data &input, DataType dataType) {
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

    inline void Qwen3CudaLinearResidualReduce(
            Qwen3CudaDirectRunner &runner,
            Data &input, Data &weight, Data &bias,
            Data &middle, Data &hiddenStates,
            bool tensorParallel, bool firstTensorParallelRank,
            int gpuId, bool enableTP2P2PAllReduce = false,
            bool forceNativeNccl = false) {
        DataType residualType = hiddenStates.dataType;
        bool canAddDirectly = input.dataType == residualType;

        // Quantized transport must see the rank-local contribution before a fused residual add
        // or rank-1 direct output overwrites the replicated residual.
        if (tensorParallel && !forceNativeNccl &&
            FastllmCanUseTP2WHT6AllReduceAdd(
                hiddenStates.Count(0), (int)residualType, gpuId)) {
            Qwen3CudaLinear(runner, input, weight, bias, middle);
            Qwen3CudaToDataType(runner, middle, residualType);
            if (FastllmTryTP2WHT6AllReduceAdd(middle, hiddenStates, gpuId)) {
                return;
            }
        }

        if (tensorParallel && enableTP2P2PAllReduce &&
            FastllmCanUseTP2P2PAllReduceAdd(
                hiddenStates.Count(0), (int)residualType, gpuId)) {
            Qwen3CudaLinear(runner, input, weight, bias, middle);
            Qwen3CudaToDataType(runner, middle, residualType);
            if (Qwen3CudaTryTP2P2PAllReduceAddResidual(
                    middle, hiddenStates, gpuId)) {
                return;
            }
        }

        if (tensorParallel && firstTensorParallelRank &&
            Qwen3CudaCanUseTpFp8ExactResidual(
                input, weight, bias, hiddenStates, gpuId)) {
            int n = input.Count(0) / input.dims.back();
            int m = input.dims.back();
            int k = weight.dims[0];
            if (FastllmCudaCutlassLinearFP8E4M3Block128Add(
                    input, weight, bias, hiddenStates, n, m, k)) {
                FastllmNcclAllReduce(
                    hiddenStates.cudaData, hiddenStates.cudaData,
                    hiddenStates.Count(0), hiddenStates.dataType,
                    gpuId);
                return;
            }
        }

        if (tensorParallel) {
            if (firstTensorParallelRank) {
                if (canAddDirectly) {
                    Qwen3CudaLinearAddBlock(runner, &input, &weight, &bias,
                                            &middle, &hiddenStates);
                } else {
                    Qwen3CudaLinear(runner, input, weight, bias, middle);
                    Qwen3CudaToDataType(runner, middle, residualType);
                    Qwen3CudaAddTo(runner, hiddenStates, middle);
                }
            } else {
                Qwen3CudaLinear(runner, input, weight, bias, hiddenStates);
                Qwen3CudaToDataType(runner, hiddenStates, residualType);
            }
            if (forceNativeNccl) {
                FastllmNcclAllReduceNoCustom(
                    hiddenStates.cudaData, hiddenStates.cudaData,
                    hiddenStates.Count(0), hiddenStates.dataType, gpuId);
            } else {
                FastllmNcclAllReduce(hiddenStates.cudaData, hiddenStates.cudaData,
                                     hiddenStates.Count(0), hiddenStates.dataType,
                                     gpuId);
            }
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

    inline void Qwen3CudaConvertToDataType(Qwen3CudaDirectRunner &runner,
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

    inline void Qwen3CudaMergeMOE(Qwen3CudaDirectRunner &runner,
                                  const Data &input, const Data &index, const Data &score,
                                  std::vector<Data*> &weights, std::vector<Data*> &biass,
                                  Data &w1, Data &w2, Data &w3,
                                  Data &curInput, Data &curOutput,
                                  float sharedScale, Data &output,
                                  int layer, MoeGateType gateType = MoeGateSwiglu) {
        runner.Run("MergeMOE",
                   DataDict{{"input", (Data*)&input}, {"index", (Data*)&index}, {"score", (Data*)&score},
                            {"weights", (Data*)weights.data()}, {"biass", (Data*)biass.data()},
                            {"w1", &w1}, {"w2", &w2}, {"w3", &w3},
                            {"curInput", &curInput}, {"curOutput", &curOutput},
                            {"output", &output}},
                   FloatDict{{"sharedScale", sharedScale}},
                   IntDict{{"weights___batch", (int)weights.size()},
                           {"biass___batch", (int)biass.size()},
                           {"layer", layer},
                           {"gateType", (int)gateType}},
                   {"output"});
    }

    inline void Qwen3CudaClearStaleReplicatedView(Data *output) {
        if (output == nullptr || !output->multiDeviceData || !output->IsTensorParallelReplicated()) {
            return;
        }

        bool stale = (!output->tpGlobalDims.empty() && output->tpGlobalDims != output->dims);
        if (!stale) {
            for (auto &it : output->multiDeviceDatas) {
                if (it.second != nullptr && it.second->dims != output->dims) {
                    stale = true;
                    break;
                }
            }
        }
        if (!stale) {
            return;
        }

        for (auto &it : output->multiDeviceDatas) {
            delete it.second;
        }
        output->multiDeviceDatas.clear();
        output->multiDeviceData = false;
        output->ClearTensorParallelLayout();
    }

    inline void Qwen3CudaMergeMOEBlock(
            Qwen3CudaDirectRunner &runner,
            Data *input, Data *expertIndex, Data *expertScore,
            std::vector<Data*> *weights, std::vector<Data*> *biass,
            Data *w1, Data *w2, Data *w3, Data *tempInput, Data *tempOutput,
            float sharedScale, Data *output, int layer,
            DataType dataType, DataType moeAtype,
            Data *moeInputTemp, Data *moeOutputTemp,
            MoeGateType gateType = MoeGateSwiglu) {
        if (dataType == moeAtype) {
            Qwen3CudaMergeMOE(runner, *input, *expertIndex, *expertScore,
                              *weights, *biass, *w1, *w2, *w3,
                              *tempInput, *tempOutput,
                              sharedScale, *output, layer, gateType);
        } else {
            Qwen3CudaConvertToDataType(runner, *input, *moeInputTemp, moeAtype);
            Qwen3CudaMergeMOE(runner, *moeInputTemp, *expertIndex, *expertScore,
                              *weights, *biass, *w1, *w2, *w3,
                              *tempInput, *tempOutput,
                              sharedScale, *moeOutputTemp, layer, gateType);
            Qwen3CudaConvertToDataType(runner, *moeOutputTemp, *output, dataType);
        }
        Qwen3CudaClearStaleReplicatedView(output);
    }

    inline void Qwen3CudaAppendPagedCache(Qwen3CudaDirectRunner &runner,
                                          PagedCacheManager &pagedCacheManager,
                                          Data &cache, Data &input) {
        runner.Run("AppendPagedCache",
                   DataDict{{"pagedCacheManager", (Data*)&pagedCacheManager},
                            {"cache", &cache}, {"input", &input}},
                   FloatDict(), IntDict());
    }

    inline void Qwen3CudaGenerateAppendPagedCacheBatchParams(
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

    inline void Qwen3CudaGeneratePagedBatchParams(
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

    inline void Qwen3CudaAttentionPagedBatch(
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
            int windowLeft = -1,
            bool preserveFakeOutput = false) {
        runner.Run("AttentionPagedBatch",
                   DataDict{{"q", &q}, {"kCaches", &kCaches}, {"vCaches", &vCaches},
                            {"output", &output}, {"qSizes", &qSizes}, {"pageSizes", &pageSizes},
                            {"pageIndexs", &pageIndexs}, {"lastPageLens", &lastPageLens}},
                   FloatDict{{"scale", scale}},
                   IntDict{{"group", group}, {"attentionType", attentionType}, {"inited", (int)inited},
                           {"sync", 0}, {"enableCudaGraph", (int)enableCudaGraph},
                           {"flashInferCudaGraph", flashInferCudaGraph},
                           {"windowLeft", windowLeft}},
                   {"output"}, true, preserveFakeOutput);
    }

    inline void Qwen3CudaQKVRMSNormRopeSplitAppendPagedCache(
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

    inline void Qwen3CudaAttentionPagedBlock(
            Qwen3CudaDirectRunner &runner,
            Data *attenInput,
            Data *mergeQkvWeight, Data *mergeQkvBias,
            Data *qWeight, Data *qBias,
            Data *kWeight, Data *kBias,
            Data *vWeight, Data *vBias,
            Data *preQNormWeight, Data *preKNormWeight,
            Data *qNormWeight, Data *kNormWeight,
            Data *oWeight, Data *oBias,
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
            bool skipOutputProjection,
            bool externalDecodeMeta,
            bool enableFlashInferCudaGraph = false,
            int flashInferCudaGraph = -1,
            int postQNormGlobalDim = -1,
            int postKNormGlobalDim = -1) {
        bool mergedQkv = (mergeQkvWeight->dims.size() > 0);
        if (mergedQkv) {
            mergeQkvWeight->tpPackType = TP_PACK_QKV;
            mergeQkvWeight->tpQHeads = numAttentionHeads;
            mergeQkvWeight->tpKVHeads = numKeyValueHeads;
            mergeQkvWeight->tpHeadDim = headDim;
            Qwen3CudaLinear(runner, *attenInput, *mergeQkvWeight, *mergeQkvBias, *qkv);
        } else {
            Data qResult, kResult, vResult, qkResult;
            Qwen3CudaLinear(runner, *attenInput, *qWeight, *qBias, qResult);
            Qwen3CudaLinear(runner, *attenInput, *kWeight, *kBias, kResult);
            Qwen3CudaLinear(runner, *attenInput, *vWeight, *vBias, vResult);
            Qwen3CudaCat(runner, qResult, kResult, -1, qkResult);
            Qwen3CudaCat(runner, qkResult, vResult, -1, *qkv);
        }

        if (doPostQKNorm) {
            int per = qkv->dims.back() / (numAttentionHeads / numKeyValueHeads + 2);
            int qdim = per * (numAttentionHeads / numKeyValueHeads);
            int qNormGlobalDim = postQNormGlobalDim > 0 ? postQNormGlobalDim : qdim;
            int kNormGlobalDim = postKNormGlobalDim > 0 ? postKNormGlobalDim : per;
            Qwen3CudaRMSNormTwoPartsGlobal(runner, *qkv,
                                           *preQNormWeight, *preKNormWeight,
                                           rmsNormEps,
                                           0, qdim, qNormGlobalDim,
                                           qdim, qdim + per, kNormGlobalDim,
                                           *qkv);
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
            float scale = std::pow((ropeFactor * targetSeqLength / maxPositions) - (ropeFactor - 1),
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

        if (!isPrefill && (*batchPastKeys)[0]->pagedKVCacheData == nullptr) {
            isPrefill = true;
        }

        if (isPrefill) {
            Data k, v;

            int per = qkv->dims.back() / (numAttentionHeads / numKeyValueHeads + 2);
            int qdim = per * (numAttentionHeads / numKeyValueHeads);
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
            Qwen3CudaRopeEncoding(runner, *q, *allPositionIds, rotaryDim, curRopeTheta, ropeScale, ropeConfig);
            Qwen3CudaRopeEncoding(runner, k, *allPositionIds, rotaryDim, curRopeTheta, ropeScale, ropeConfig);

            Qwen3CudaPermuteSelf(runner, *q, {0, 2, 1, 3});
            Qwen3CudaPermuteSelf(runner, k, {0, 2, 1, 3});
            Qwen3CudaPermuteSelf(runner, v, {0, 2, 1, 3});

            k.Reshape({-1, seqlen, headDim});
            v.Reshape({-1, seqlen, headDim});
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

            if (batch == 1) {
                Data kCacheDesc = makeCacheDesc(k, (*batchPastKeys)[0]->dataType);
                Data vCacheDesc = makeCacheDesc(v, (*batchPastValues)[0]->dataType);
                int cacheLayerIdx = pagedCacheLayerOffset + layerIdx;
                PagedCacheManager *pagedCacheKManager = AllocatePagedCacheManager(
                    cacheLayerIdx * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, kCacheDesc);
                PagedCacheManager *pagedCacheVManager = AllocatePagedCacheManager(
                    cacheLayerIdx * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, vCacheDesc);
                PairPagedCacheManagers(pagedCacheKManager, pagedCacheVManager);  // KVPAIR (no-op unless enabled)
                Qwen3CudaAppendPagedCache(runner, *pagedCacheKManager, *(*batchPastKeys)[0], k);
                Qwen3CudaAppendPagedCache(runner, *pagedCacheVManager, *(*batchPastValues)[0], v);
            } else {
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
                        cacheLayerIdx * 2, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, kCacheDesc);
                    PagedCacheManager *pagedCacheVManager = AllocatePagedCacheManager(
                        cacheLayerIdx * 2 + 1, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, vCacheDesc);
                    PairPagedCacheManagers(pagedCacheKManager, pagedCacheVManager);  // KVPAIR (no-op unless enabled)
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
                Qwen3CudaGeneratePagedBatchParams(runner, qForAttention, *batchPastKeys, batch,
                    *qSizes, *pageSizes, *pageIndexs, *lastPageLens, seqLens);
                Qwen3CudaAttentionPagedBatch(runner, qForAttention,
                    kCaches, vCaches,
                    *qSizes, *pageSizes, *pageIndexs, *lastPageLens,
                    *attenOutput, numAttentionHeads / numKeyValueHeads, 1.0f / std::sqrt((float)headDim), 1,
                    layerIdx > 0, enableFlashInferCudaGraph, flashInferCudaGraph);
            }

            attenOutput->Reshape({1, seqlen, -1});
            if (!skipOutputProjection) {
                Qwen3CudaLinearAddBlock(runner, attenOutput, oWeight, oBias, attenLastOutput, hiddenStates);
            }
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
            bool fillLastPageLensOnDevice = qkv->dataDevice == DataDevice::CUDA &&
                                             !qkv->multiDeviceData &&
                                             !externalDecodeMeta &&
                                             !(*generatedDecodeParams);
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
            Data qForAttentionHolder;
            Data &qForAttention = preparePagedAttentionQ(*q, kCaches.dataType, qForAttentionHolder);
            Qwen3CudaAttentionPagedBatch(runner, qForAttention,
                kCaches, vCaches,
                *qSizes, *pageSizes, *pageIndexs, *lastPageLens,
                *attenOutput, numAttentionHeads / numKeyValueHeads, 1.0f / std::sqrt((float)headDim), 1,
                layerIdx > 0, enableFlashInferCudaGraph, flashInferCudaGraph);

            attenOutput->Reshape({seqlen, bsz, -1});
            Qwen3CudaPermuteSelf(runner, *attenOutput, {1, 0, 2});

            if (!skipOutputProjection) {
                Qwen3CudaLinearAddBlock(runner, attenOutput, oWeight, oBias, attenLastOutput, hiddenStates);
            }
        }
    }

    }

#endif

}
