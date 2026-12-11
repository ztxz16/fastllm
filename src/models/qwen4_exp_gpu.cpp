// Independent gpu forward; tensor blocks and CUDA kernels remain shared.
#include "qwen4_exp_execution.h"
#include "baseblock.h"
#include "utils.h"
#include "utils/hybrid_moe.h"
#include <limits>
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"
#include "qwen4_exp_tp.h"
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
bool FastllmCudaFp32HalfMatMulFloat32(const void *input, const void *weight, void *output, int n, int m, int k);
bool FastllmCudaQwen4FusedRouterSharedFp8(
        const fastllm::Data &input,
        fastllm::Data &routerWeight,
        fastllm::Data &gateUpWeight,
        fastllm::Data &downWeight,
        fastllm::Data &gateWeight,
        int topk, bool normTopk, float routeScale,
        fastllm::Data &outIndex, fastllm::Data &outScore,
        fastllm::Data &sharedOut);
namespace fastllm {
bool FastllmCudaSm75SmallBatchMoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer);
bool FastllmCudaSm75SmallBatchNvfp4MoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer);
bool FastllmCudaSm75SmallBatchBf16MoeAddSharedFp16WithJoin(
        const Data &input, const Data &indices, const Data &scores,
        const Data &sharedFp32, Data &middle, Data &output,
        Data **weights, int count, int parallelLayer);
}
bool FastllmCudaCanTryNvfp4MoeAddShared(
        const fastllm::Data &input, fastllm::Data **weights, int count);
bool FastllmCudaTryBlock16MoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data &gateUp, fastllm::Data &middle,
        fastllm::Data **weights, int count, int parallelJoinLayer,
        const std::function<void()> *beforeReduceHook = nullptr);
bool FastllmCudaTryNvfp4MarlinAddGatedSharedHalf(
    const fastllm::Data &input, const fastllm::Data &index, const fastllm::Data &score,
    const fastllm::Data &shared, const fastllm::Data &sharedGate, fastllm::Data &output,
    fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count, int parallelJoinLayer);
bool FastllmCudaQwen4MoeJoinFloat16(
        const float *routed, const float *shared, void *output, int count);
bool FastllmCudaSm75TensorCoreMoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch);
bool FastllmCudaCanUseSm75Nvfp4TcPrefill(
        const fastllm::Data &input, fastllm::Data **weights, int weightsBatch);
bool FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared,
        fastllm::Data &output, fastllm::Data **weights, int weightsBatch);
#endif

namespace fastllm {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    bool FastllmCudaSm75SmallBatchMoeAddSharedFp16(
            const Data &input, const Data &indices, const Data &scores,
            const Data &sharedFp32, Data &middle, Data &output,
            Data **weights, int count);
#endif
    // GPU-only MoE orchestration. No NUMA locks, cache admission, host prefetch
    // or dynamic split can enter this path, including CUDA graph capture.
    void Qwen4ExpModel::RunGpuMoE(
            const MoEExecutionPlan &plan,
            const Data &input, Data &output, bool reduceOutput,
            PrefillStageContext *, MoEPrepared *prepared,
            const std::function<void()> &sharedGraph,
            const Data *precomputedHalfInput) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        fastllm::cuda::nvfp4_tma_moe::OptInW4A4Scope optInW4A4Scope(nvfp4Prefill);
#endif
        const int deviceLayer = plan.deviceLayer;
        const std::string &mlp = plan.mlpPrefix;
        auto &moeWeights = *plan.weights;
        auto &moeBiass = *plan.bias;
        Data flattened;
        flattened.FakeFrom(input, 0);
        flattened.Resize(input.dims);
        flattened.Reshape({input.dims[0] * input.dims[1], input.dims.back()});
        Data routerLogits, localIndex, localScore, localShared;
        Data &index = prepared ? prepared->index : localIndex;
        Data &score = prepared ? prepared->score : localScore;
        Data &sharedOutput = prepared ? prepared->result.sharedOutput : localShared;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool gpuPrefill = !prepared && !qwen4MtpDecodeEquivalentTarget &&
            executionMode == ExecutionMode::Gpu && flattened.dims.front() > 1;
        const bool tpReduceBf16 = reduceOutput && threadTpRank >= 0 &&
            !threadTpOwner->hybrid.hostMoe && input.dataType == FLOAT32 &&
            qwen4::SupportsBFloat16Reduction();
        const bool bf16Reduction = reduceOutput && threadTpRank >= 0 && !threadTpOwner->hybrid.hostMoe &&
            ((input.dataType == FLOAT32 && (qwen4IndependentDecode ? threadTpOwner->bf16MoeReduce :
                                            (qwen4MtpDecodeEquivalentTarget ? tpReduceBf16 :
                                             gpuPrefill && threadTpOwner->bf16PrefillMoeReduce))) ||
             (input.dataType == FLOAT16 && !qwen4IndependentDecode && !qwen4MtpDecodeEquivalentTarget &&
              gpuPrefill && threadTpOwner->bf16PrefillMoeReduce));
        const bool fp16Reduction =
            !bf16Reduction && reduceOutput && threadTpRank >= 0 &&
            !threadTpOwner->hybrid.hostMoe && dataType == FLOAT16 &&
            (input.dataType == FLOAT32 || input.dataType == FLOAT16);
#else
        constexpr bool bf16Reduction = false;
        constexpr bool fp16Reduction = false;
#endif
        bool projectedShared = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!prepared && (!bf16Reduction || qwen4MtpDecodeEquivalentTarget) && !fp16Reduction &&
            executionMode == ExecutionMode::Gpu &&
            flattened.dims.size() == 2 && flattened.dims[0] >= 1 && flattened.dims[0] <= 64) {
            const auto earlyMoeDevice = SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
            const auto earlyOutDevice = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
            if (earlyMoeDevice == earlyOutDevice &&
                FastllmCudaCanTryNvfp4MoeAddShared(flattened, moeWeights.data(), (int)moeWeights.size())) {
                sharedOutput.dataType = FLOAT32;
                sharedOutput.dataDevice = CUDA;
                sharedOutput.dataDeviceIds = flattened.dataDeviceIds;
                sharedOutput.Resize(flattened.dims);
                sharedOutput.Allocate(false);

                FastllmCudaGraphMarkParallelFork(deviceLayer);

                auto &gateW = weight[mlp + "gate.weight"];
                const bool fusedRouted = qwen4::TryTopExperts(flattened, gateW, num_experts_per_tok,
                    norm_topk_prob, routed_scaling_factor, index, score);
                if (!fusedRouted) {
                    bool routedFast = false;
                    if (flattened.dataDevice == CUDA && gateW.dataDevice == CUDA &&
                        flattened.dataType == FLOAT32 && gateW.dataType == FLOAT16 &&
                        gateW.dims.size() == 2 && flattened.dims[1] == gateW.dims[1] &&
                        flattened.dataDeviceIds == gateW.dataDeviceIds &&
                        flattened.dataDeviceIds.front() == FastllmCudaGetDevice()) {
                        routerLogits.dataType = FLOAT32;
                        routerLogits.dataDevice = CUDA;
                        routerLogits.dataDeviceIds = flattened.dataDeviceIds;
                        routerLogits.Resize({flattened.dims[0], gateW.dims[0]});
                        routerLogits.Allocate(false);
                        routedFast = FastllmCudaFp32HalfMatMulFloat32(
                            flattened.cudaData, gateW.cudaData, routerLogits.cudaData,
                            flattened.dims[0], flattened.dims[1], gateW.dims[0]);
                    }
                    if (!routedFast) {
                        Linear(flattened, gateW, Data(), routerLogits);
                        ToDataType(routerLogits, DataType::FLOAT32);
                    }
                    SelectMoEExperts(routerLogits, index, score);
                }

                Data sharedGateUp, sharedHidden, sharedGate;
                const std::function<void()> beforeReduce = [&]() {
                    FastllmCudaGraphMarkParallelFirstDone(deviceLayer);
                    FastllmCudaGraphMarkParallelSecondBegin(deviceLayer);
                    RunSharedExpert(mlp, flattened, sharedGateUp, sharedHidden, sharedGate, sharedOutput);
                    FastllmCudaGraphMarkParallelJoin(deviceLayer);
                };
                if (!earlyMoeDevice.empty()) ApplyDeviceMap({{earlyMoeDevice, 1}}, 1, 1);
                Data w1, w2, localAccum;
                Data &moeTarget = tpReduceBf16 ? localAccum : output;
                const bool ok = FastllmCudaTryBlock16MoeAddShared(
                    flattened, index, score, sharedOutput, moeTarget, w1, w2,
                    moeWeights.data(), (int)moeWeights.size(), deviceLayer, &beforeReduce);
                if (ok) {
                    moeTarget.Reshape(input.dims);
                    ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                    if (reduceOutput) {
                        if (tpReduceBf16 && moeTarget.dataType == FLOAT32) {
                            ToDataType(moeTarget, output, BFLOAT16);
                        }
                        ThreadTpAllReduce(output);
                    }
                    return;
                }
                beforeReduce();
                Data w3, temporaryInput, temporaryOutput;
                MergeMOE(flattened, index, score, moeWeights, moeBiass, w1, w2, w3,
                         temporaryInput, temporaryOutput, 1.0f, moeTarget, deviceLayer,
                         MoeActivationPrecision::AllowQuantized);
                moeTarget.Reshape(input.dims);
                sharedOutput.Reshape(input.dims);
                ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                if (sharedOutput.dataType != moeTarget.dataType) ToDataType(sharedOutput, moeTarget.dataType);
                AddTo(moeTarget, sharedOutput);
                if (reduceOutput) {
                    if (tpReduceBf16 && moeTarget.dataType == FLOAT32) {
                        ToDataType(moeTarget, output, BFLOAT16);
                    }
                    ThreadTpAllReduce(output);
                }
                return;
            }
        }
        Data flattenedHalf;
        const Data *halfView = nullptr;
        if (precomputedHalfInput && precomputedHalfInput->cudaData &&
            precomputedHalfInput->dataType == FLOAT16 && precomputedHalfInput->dims == input.dims) {
            flattenedHalf.FakeFrom(*precomputedHalfInput, 0);
            flattenedHalf.Resize(precomputedHalfInput->dims);
            flattenedHalf.Reshape({input.dims[0] * input.dims[1], input.dims.back()});
            halfView = &flattenedHalf;
        }
        const auto preinitMoeDevice = SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
        const auto preinitOutputDevice = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
        Data *preinitSharedOut = nullptr;
        if (!prepared && !qwen4MtpDecodeEquivalentTarget && executionMode == ExecutionMode::Gpu &&
            preinitMoeDevice == preinitOutputDevice && !bf16Reduction && !fp16Reduction &&
            threadTpRank < 0 && fastllm::cuda::nvfp4_tma_moe::IsOptInW4A4Active() &&
            flattened.dims[0] >= 256 && num_experts_per_tok == 8 && flattened.dims[1] == 2048 &&
            &output != &input && (!output.cudaData || output.cudaData != input.cudaData)) {
            preinitSharedOut = &output;
        }
        static const bool subProf = std::getenv("FASTLLM_QWEN4_SUB_PROFILE") != nullptr;
        static const bool decSubProf = std::getenv("FASTLLM_QWEN4_DECODE_PROFILE") != nullptr;
        const bool doSub = (subProf && (threadTpRank <= 0) && flattened.dims[0] >= 512) ||
                           (decSubProf && (threadTpRank <= 0) && flattened.dims[0] <= 16 &&
                            plan.weights != draftMoePlan.weights && !FastllmCudaGraphIsCapturingFast());
        auto subNow = [&]() {
            if (doSub) ForceDeviceSync();
            return std::chrono::steady_clock::now();
        };
        auto subMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        static double sMoeShared = 0, sMoeTopk = 0, sMoeKernel = 0, sMoeAr = 0;
        static int sMoeLayers = 0;
        const auto mT0 = subNow();
        qwen4::ResidentExpertPrefill expertPrefill;
        Data *sharedTarget = &sharedOutput;
        bool fusedRoutedMain = false;
        const bool sm75Nvfp4TcPrefill = !prepared && !qwen4MtpDecodeEquivalentTarget &&
            executionMode == ExecutionMode::Gpu && fp16Reduction && gpuPrefill &&
            FastllmCudaCanUseSm75Nvfp4TcPrefill(flattened, moeWeights.data(), (int)moeWeights.size());
        if (!prepared && !qwen4MtpDecodeEquivalentTarget && executionMode == ExecutionMode::Gpu) {
            if (fp16Reduction && gpuPrefill && flattened.dims[0] > 64 && FastllmCudaRuntimeArch() == 75) {
                if (output.cudaDataBorrowed && output.cudaData && output.dataType == FLOAT16 &&
                    output.Count(0) == flattened.Count(0) &&
                    moeWeights.size() >= 4 && moeWeights[2] != nullptr &&
                    (moeWeights[2]->dataType == DataType::FP8_E4M3 || sm75Nvfp4TcPrefill)) {
                    output.Resize(flattened.dims);
                    sharedTarget = &output;
                } else {
                    sharedOutput.dataType = FLOAT16;
                    sharedOutput.UpdateUnitSize();
                }
            }
            projectedShared = expertPrefill.ProjectRouterAndShared(flattened, weight[mlp + "gate.weight"],
                weight[mlp + "shared_expert.gateup_proj.weight"], weight[mlp + "shared_expert.down_proj.weight"],
                weight[mlp + "shared_expert_gate.weight"], moeWeights, num_experts_per_tok, gpuPrefill,
                routerLogits, *sharedTarget, halfView, preinitSharedOut,
                &index, &score, norm_topk_prob, routed_scaling_factor, &fusedRoutedMain);
        }
#else
        bool fusedRoutedMain = false;
#endif
        Data sharedGateUp, sharedHidden, sharedGate;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        bool usedFusedRouterShared = false;
        if (!prepared && !projectedShared && flattened.dims.size() == 2 &&
            flattened.dims[0] >= 1 && flattened.dims[0] <= 16 &&
            FastllmCudaQwen4FusedRouterSharedFp8(
                flattened, weight[mlp + "gate.weight"],
                weight[mlp + "shared_expert.gateup_proj.weight"],
                weight[mlp + "shared_expert.down_proj.weight"],
                weight[mlp + "shared_expert_gate.weight"],
                num_experts_per_tok, norm_topk_prob, routed_scaling_factor,
                index, score, sharedOutput)) {
            projectedShared = true;
            fusedRoutedMain = true;
            usedFusedRouterShared = true;
        }
        const bool earlySharedFork = !prepared && !projectedShared &&
            FastllmCudaGraphIsCapturingFast() && flattened.dims[0] <= 8;
        if (earlySharedFork) {
            FastllmCudaGraphMarkParallelFork(deviceLayer);
            RunSharedExpert(mlp, flattened, sharedGateUp, sharedHidden, sharedGate, sharedOutput);
            FastllmCudaGraphMarkParallelFirstDone(deviceLayer);
            FastllmCudaGraphMarkParallelSecondBegin(deviceLayer);
        }
#else
        constexpr bool usedFusedRouterShared = false;
        constexpr bool earlySharedFork = false;
#endif
        if (prepared) {
            prepared->result.Reset();
        } else if (!projectedShared) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            bool routedFast = false;
            auto &gateW = weight[mlp + "gate.weight"];
            fusedRoutedMain = qwen4::TryTopExperts(flattened, gateW, num_experts_per_tok,
                norm_topk_prob, routed_scaling_factor, index, score);
            if (!fusedRoutedMain && flattened.dataDevice == CUDA && gateW.dataDevice == CUDA &&
                flattened.dataType == FLOAT32 && gateW.dataType == FLOAT16 &&
                flattened.dims.size() == 2 && gateW.dims.size() == 2 &&
                flattened.dims[0] >= 1 && flattened.dims[0] <= 64 &&
                flattened.dims[1] == gateW.dims[1] &&
                flattened.dataDeviceIds.size() == 1 && flattened.dataDeviceIds == gateW.dataDeviceIds &&
                flattened.dataDeviceIds.front() == FastllmCudaGetDevice()) {
                routerLogits.dataType = FLOAT32;
                routerLogits.dataDevice = CUDA;
                routerLogits.dataDeviceIds = flattened.dataDeviceIds;
                routerLogits.Resize({flattened.dims[0], gateW.dims[0]});
                routerLogits.Allocate(false);
                routedFast = FastllmCudaFp32HalfMatMulFloat32(
                    flattened.cudaData, gateW.cudaData, routerLogits.cudaData,
                    flattened.dims[0], flattened.dims[1], gateW.dims[0]);
            }
            if (!fusedRoutedMain && !routedFast) {
                Linear(flattened, gateW, Data(), routerLogits);
                const bool directFp16Router =
                    routerLogits.dataDevice == CUDA && routerLogits.dataType == FLOAT16 &&
                    routerLogits.dims.size() == 2 && routerLogits.dims[1] == 256 &&
                    num_experts_per_tok == 8 && norm_topk_prob;
                if (!directFp16Router) {
                    ToDataType(routerLogits, DataType::FLOAT32);
                }
            }
#else
            Linear(flattened, weight[mlp + "gate.weight"], Data(), routerLogits);
            ToDataType(routerLogits, DataType::FLOAT32);
#endif
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool deferSharedGate = !prepared && !projectedShared && !earlySharedFork && !usedFusedRouterShared &&
            threadTpRank < 0 && executionMode == ExecutionMode::Gpu &&
            flattened.dataType == FLOAT16 && flattened.dims[0] >= 128;
#else
        constexpr bool deferSharedGate = false;
#endif
        if (!earlySharedFork && !usedFusedRouterShared) {
#ifdef USE_CUDA
            FastllmCudaGraphMarkParallelFork(deviceLayer);
#endif
            if (prepared) sharedGraph();
            else if (!projectedShared) RunSharedExpert(mlp, flattened, sharedGateUp, sharedHidden, sharedGate, sharedOutput, deferSharedGate);
#ifdef USE_CUDA
            FastllmCudaGraphMarkParallelFirstDone(deviceLayer);
            FastllmCudaGraphMarkParallelSecondBegin(deviceLayer);
#endif
        }
#ifdef USE_CUDA
        const bool expert1Empty = moeWeights.size() < 6 || !moeWeights[4] || !moeWeights[5] ||
            (moeWeights[4]->dims == std::vector<int>({0, input.dims.back()}) &&
             moeWeights[5]->dims == std::vector<int>({input.dims.back(), 0}));
        if (threadTpRank >= 0 && moeWeights.size() >= 4 && moeWeights[2] && moeWeights[3] &&
            moeWeights[2]->dims == std::vector<int>({0, input.dims.back()}) &&
            moeWeights[3]->dims == std::vector<int>({input.dims.back(), 0}) &&
            expert1Empty) {
            if (!usedFusedRouterShared) FastllmCudaGraphMarkParallelJoin(deviceLayer);
            if (bf16Reduction) ToDataType(sharedOutput, output, BFLOAT16);
            else if (fp16Reduction) ToDataType(sharedOutput, output, FLOAT16);
            else output.CopyFrom(sharedOutput);
            output.Reshape(input.dims);
            if (reduceOutput) ThreadTpAllReduce(output);
            return;
        }
#endif
        const auto mT1 = subNow();
        if (!prepared && !fusedRoutedMain) SelectMoEExperts(routerLogits, index, score);
        const auto mT2 = subNow();
        const auto moeDevice = SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
        const auto outputDevice = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
        // Resident expert layers use the GPU plan even in a hybrid backbone.
        // Keep prepared routing tensors on the dense GPU: migrating them in
        // the ordinary eager path invalidates the next dense graph capture.
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (prepared && threadTpRank < 0 && flattened.dataDevice == CUDA &&
            flattened.dataDeviceIds.size() == 1 && Qwen4RemoteResidentExpert(moeWeights, flattened.dataDeviceIds[0])) {
            if (!prepared->remote) prepared->remote = std::make_shared<HybridMoeRemoteWorkspace>();
            const int owner = moeWeights[2]->dataDeviceIds.front();
            RunRemoteHybridMoe(*prepared->remote, flattened, index, score, output, owner,
                [&](HybridMoeRemoteWorkspace &remote) {
                    ApplyDeviceMap({{"cuda:" + std::to_string(owner), 1}}, 1, 1);
                    MergeMOE(remote.input, remote.index, remote.score, moeWeights, moeBiass,
                        remote.w1, remote.w2, remote.w3, remote.tempInput, remote.tempOutput,
                        1.0f, remote.output, deviceLayer);
                });
            FastllmCudaGraphMarkParallelJoin(deviceLayer);
            output.Reshape(input.dims);
            sharedOutput.Reshape(input.dims);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            if (sharedOutput.dataType != output.dataType) ToDataType(sharedOutput, output.dataType);
            AddTo(output, sharedOutput);
            if (reduceOutput) ThreadTpAllReduce(output);
            return;
        }
#endif
        const bool direct = moeDevice == outputDevice;
        Data transferredInput;
        Data &expertInput = executionMode == ExecutionMode::Hybrid && !direct ? transferredInput : flattened;
        if (&expertInput != &flattened) {
            // A borrowed view has no allocation capacity, so ToDevice cannot
            // move it between PP stages. Own the input before the executor
            // transfers it to a resident expert on another GPU.
            expertInput.CopyFrom(flattened);
        }
        if (!moeDevice.empty()) ApplyDeviceMap({{moeDevice, 1}}, 1, 1);
        Data routed, w1, w2, w3, temporaryInput, temporaryOutput;
        // Keep FP32 expert accumulators local. HC can read the reduced BF16
        // branch directly into its FP32 residual without a widening pass.
        Data accumulator;
        Data &localOutput = (bf16Reduction || fp16Reduction) ? accumulator : output;
        Data &routedOutput = direct ? localOutput : routed;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (deferSharedGate && direct &&
            FastllmCudaTryNvfp4MarlinAddGatedSharedHalf(expertInput, index, score, sharedOutput, sharedGate,
                                                        routedOutput, w1, w2, moeWeights.data(),
                                                        (int)moeWeights.size(), deviceLayer)) {
            routedOutput.Reshape(input.dims);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            if (reduceOutput) ThreadTpAllReduce(output);
            return;
        }
        if (deferSharedGate) SigmoidMulTo(sharedOutput, sharedGate);
        TpPrefillCombine combine;
        const bool scatter = qwen4SpReduceScatter && fp16Reduction && input.dims[0] == 1;
        if (direct && !prepared && !sm75Nvfp4TcPrefill && !(qwen4IndependentDecode && bf16Reduction) && !qwen4MtpDecodeEquivalentTarget &&
            executionMode == ExecutionMode::Gpu &&
            expertPrefill.TryMerge(expertInput, index, score, sharedOutput, moeWeights,
                                   bf16Reduction ? BFLOAT16 : (fp16Reduction ? FLOAT16 : FLOAT32), output, w1, w2,
                                   scatter ? &combine : nullptr)) {
            if (!usedFusedRouterShared) FastllmCudaGraphMarkParallelJoin(deviceLayer);
            output.Reshape(input.dims);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            if (combine) {
                AssertInFastLLM(ThreadTpReduceScatterRows(output, combine), "Qwen4 MoE reduce-scatter failed.");
            } else if (reduceOutput) {
                ThreadTpAllReduce(output);
            }
            return;
        }
        expertPrefill.FinishShared(sharedOutput, preinitSharedOut);
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (direct && fp16Reduction && executionMode == ExecutionMode::Gpu &&
            sharedOutput.dataType == FLOAT32 &&
            (FastllmCudaSm75SmallBatchMoeAddSharedFp16WithJoin(expertInput, index, score, sharedOutput,
                                                               w1, output, moeWeights.data(),
                                                               (int)moeWeights.size(),
                                                               usedFusedRouterShared ? -1 : deviceLayer) ||
             FastllmCudaSm75SmallBatchNvfp4MoeAddSharedFp16WithJoin(expertInput, index, score, sharedOutput,
                                                                    w1, output, moeWeights.data(),
                                                                    (int)moeWeights.size(),
                                                                    usedFusedRouterShared ? -1 : deviceLayer) ||
             FastllmCudaSm75SmallBatchBf16MoeAddSharedFp16WithJoin(expertInput, index, score, sharedOutput,
                                                                   w1, output, moeWeights.data(),
                                                                   (int)moeWeights.size(),
                                                                   usedFusedRouterShared ? -1 : deviceLayer))) {
            const auto mT3 = subNow();
            output.Reshape(input.dims);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            if (reduceOutput) ThreadTpAllReduce(output);
            if (doSub && plan.weights != draftMoePlan.weights) {
                const auto mT4 = subNow();
                sMoeShared += subMs(mT0, mT1);
                sMoeTopk += subMs(mT1, mT2);
                sMoeKernel += subMs(mT2, mT3);
                sMoeAr += subMs(mT3, mT4);
                sMoeLayers++;
                if (sMoeLayers == 40) {
                    static int decFusedPrints = 0;
                    if (++decFusedPrints <= 15) {
                        printf("[SubProf-MoE40-Fused] tok=%d shared+router=%.2f topk=%.2f routed+join=%.2f ar=%.2f sum=%.2fms\n",
                               flattened.dims[0], sMoeShared, sMoeTopk, sMoeKernel, sMoeAr,
                               sMoeShared + sMoeTopk + sMoeKernel + sMoeAr);
                        fflush(stdout);
                    }
                    sMoeShared = sMoeTopk = sMoeKernel = sMoeAr = 0;
                    sMoeLayers = 0;
                }
            }
            return;
        }
        if (direct && fp16Reduction && executionMode == ExecutionMode::Gpu &&
            moeWeights.size() >= 4 && moeWeights[2] != nullptr &&
            (moeWeights[2]->dataType == DataType::FP8_E4M3 || sm75Nvfp4TcPrefill) &&
            (sharedTarget->dataType == FLOAT32 || sharedTarget->dataType == FLOAT16)) {
            const bool swapInPlace = (sharedTarget == &sharedOutput && sharedOutput.dataType == FLOAT16 &&
                                      output.cudaData == nullptr && output.cpuData == nullptr &&
                                      output.deviceData == nullptr && !output.multiDeviceData &&
                                      !output.isFake && !output.cudaDataBorrowed &&
                                      !sharedOutput.isFake && !sharedOutput.cudaDataBorrowed);
            auto moveOwnedData = [](Data &dst, Data &src) {
                dst = src;
                src.cudaData = nullptr;
                src.cpuData = nullptr;
                src.deviceData = nullptr;
                src.expansionSize = 0;
                src.expansionBytes = 0;
                src.cudaDataBorrowed = false;
            };
            if (swapInPlace) moveOwnedData(output, sharedOutput);
            const Data &sharedArg = (sharedTarget == &output || swapInPlace) ? output : *sharedTarget;
            const bool ranSm75Tc = sm75Nvfp4TcPrefill
                ? FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(expertInput, index, score, sharedArg,
                                                             output, moeWeights.data(),
                                                             (int)moeWeights.size())
                : FastllmCudaSm75TensorCoreMoeAddShared(expertInput, index, score, sharedArg,
                                                        output, moeWeights.data(),
                                                        (int)moeWeights.size());
            if (ranSm75Tc) {
                const auto mT3 = subNow();
                if (!usedFusedRouterShared) FastllmCudaGraphMarkParallelJoin(deviceLayer);
                output.Reshape(input.dims);
                ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                if (reduceOutput) ThreadTpAllReduce(output);
                if (doSub && plan.weights != draftMoePlan.weights) {
                    const auto mT4 = subNow();
                    sMoeShared += subMs(mT0, mT1);
                    sMoeTopk += subMs(mT1, mT2);
                    sMoeKernel += subMs(mT2, mT3);
                    sMoeAr += subMs(mT3, mT4);
                    sMoeLayers++;
                    if (sMoeLayers == 40) {
                        printf("[SubProf-MoE40] tok=%d shared+router=%.1f topk=%.1f tcMoe=%.1f allreduce=%.1f sum=%.1fms\n",
                               flattened.dims[0], sMoeShared, sMoeTopk, sMoeKernel, sMoeAr,
                               sMoeShared + sMoeTopk + sMoeKernel + sMoeAr);
                        fflush(stdout);
                        sMoeShared = sMoeTopk = sMoeKernel = sMoeAr = 0;
                        sMoeLayers = 0;
                    }
                }
                return;
            }
            if (swapInPlace) moveOwnedData(sharedOutput, output);
        }
        if (direct && fp16Reduction && executionMode == ExecutionMode::Gpu &&
            sharedOutput.dataType == FLOAT32 &&
            FastllmCudaTryNvfp4MarlinAddShared(expertInput, index, score, sharedOutput,
                                               output, w1, w2, moeWeights.data(),
                                               (int)moeWeights.size(),
                                               usedFusedRouterShared ? -1 : deviceLayer, true)) {
            output.Reshape(input.dims);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            if (reduceOutput) ThreadTpAllReduce(output);
            return;
        }
        if (direct && !bf16Reduction && !fp16Reduction && executionMode == ExecutionMode::Gpu) {
            Data localAccum;
            Data &moeTarget = tpReduceBf16 ? localAccum : routedOutput;
            if (FastllmCudaTryBlock16MoeAddShared(expertInput, index, score, sharedOutput,
                                                  moeTarget, w1, w2,
                                                  moeWeights.data(), (int)moeWeights.size(),
                                                  usedFusedRouterShared ? -1 : deviceLayer)) {
                moeTarget.Reshape(input.dims);
                ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                if (reduceOutput) {
                    if (tpReduceBf16 && moeTarget.dataType == FLOAT32) {
                        ToDataType(moeTarget, output, BFLOAT16);
                    }
                    ThreadTpAllReduce(output);
                }
                return;
            }
        }
#endif
        MergeMOE(expertInput, index, score, moeWeights, moeBiass, w1, w2, w3,
                 temporaryInput, temporaryOutput, 1.0f, routedOutput, deviceLayer, executionMode == ExecutionMode::Gpu
                     ? MoeActivationPrecision::AllowQuantized : MoeActivationPrecision::Preserve);
        const auto mT3d = subNow();
#ifdef USE_CUDA
        if (!usedFusedRouterShared) FastllmCudaGraphMarkParallelJoin(deviceLayer);
#endif
        routedOutput.Reshape(input.dims);
        sharedOutput.Reshape(input.dims);
        if (direct) {
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
        } else {
            Data copy;
            copy.CopyFrom(routedOutput);
            ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
            localOutput.CopyFrom(copy);
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (bf16Reduction) {
            if (localOutput.dataType == FLOAT32 && sharedOutput.dataType == FLOAT32) {
                const int device = threadTpOwner->devices[threadTpRank];
                const bool countOk = localOutput.Count(0) <= std::numeric_limits<int>::max();
                const bool preparedOk = countOk &&
                    qwen4::PrepareOutput(output, BFLOAT16, localOutput.dims, device);
                const bool captureFailed = FastllmCudaGraphIsCapturingFast() &&
                    (FastllmCudaGetThreadError() || FastllmCudaGetGraphError());
                if (!captureFailed) {
                    AssertInFastLLM(preparedOk &&
                        FastllmCudaDeepSeekV41MoeJoinBFloat16(static_cast<const float *>(localOutput.cudaData),
                            static_cast<const float *>(sharedOutput.cudaData), output.cudaData, localOutput.Count(0)),
                        "Qwen TP could not pack the local MoE sum.");
                }
            } else {
                ToDataType(localOutput, output, BFLOAT16);
                ToDataType(sharedOutput, BFLOAT16);
                AddTo(output, sharedOutput);
            }
            ThreadTpAllReduce(output);
            return;
        }
        if (fp16Reduction) {
            if (localOutput.dataType == FLOAT32 && sharedOutput.dataType == FLOAT32) {
                const int device = threadTpOwner->devices[threadTpRank];
                const bool countOk = localOutput.Count(0) <= std::numeric_limits<int>::max();
                const bool preparedOk = countOk &&
                    qwen4::PrepareOutput(output, FLOAT16, localOutput.dims, device);
                const bool captureFailed = FastllmCudaGraphIsCapturingFast() &&
                    (FastllmCudaGetThreadError() || FastllmCudaGetGraphError());
                if (!captureFailed) {
                    AssertInFastLLM(preparedOk &&
                        FastllmCudaQwen4MoeJoinFloat16(static_cast<const float *>(localOutput.cudaData),
                            static_cast<const float *>(sharedOutput.cudaData), output.cudaData, localOutput.Count(0)),
                        "Qwen TP could not pack the FP16 local MoE sum.");
                }
            } else {
                ToDataType(localOutput, output, FLOAT16);
                ToDataType(sharedOutput, FLOAT16);
                AddTo(output, sharedOutput);
            }
            ThreadTpAllReduce(output);
            if (doSub && plan.weights != draftMoePlan.weights) {
                const auto mT4d = subNow();
                sMoeShared += subMs(mT0, mT1);
                sMoeTopk += subMs(mT1, mT2);
                sMoeKernel += subMs(mT2, mT3d);
                sMoeAr += subMs(mT3d, mT4d);
                sMoeLayers++;
                if (sMoeLayers == 40) {
                    static int decMoePrints = 0;
                    if (++decMoePrints <= 15) {
                        printf("[SubProf-MoE40] tok=%d shared+router=%.2f topk=%.2f routed=%.2f join+ar=%.2f sum=%.2fms\n",
                               flattened.dims[0], sMoeShared, sMoeTopk, sMoeKernel, sMoeAr,
                               sMoeShared + sMoeTopk + sMoeKernel + sMoeAr);
                        fflush(stdout);
                    }
                    sMoeShared = sMoeTopk = sMoeKernel = sMoeAr = 0;
                    sMoeLayers = 0;
                }
            }
            return;
        }
#endif
        if (sharedOutput.dataType != output.dataType) ToDataType(sharedOutput, output.dataType);
        AddTo(output, sharedOutput);
        if (reduceOutput) ThreadTpAllReduce(output);
    }
    std::vector<int> Qwen4ExpModel::ForwardGpu(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill) {
        static const bool stageProfile = std::getenv("FASTLLM_QWEN4_STAGE_PROFILE") != nullptr;
        static const bool decodeProfile = std::getenv("FASTLLM_QWEN4_DECODE_PROFILE") != nullptr;
        const bool doProf = (stageProfile && (threadTpRank <= 0) && inputIds.Count(0) >= 512) ||
                            (decodeProfile && (threadTpRank <= 0) && inputIds.Count(0) <= 16);
        using Clock = std::chrono::steady_clock;
        auto nowMs = [&]() {
            if (doProf && !FastllmCudaGraphIsCapturingFast()) ForceDeviceSync();
            return Clock::now();
        };
        auto diffMs = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        double tPrep = 0, tBegin = 0, tGdn = 0, tQsa = 0, tMoe = 0, tEnd = 0, tFin = 0;
        auto t0 = nowMs();
        ForwardState frame(*this, ExecutionMode::Gpu, batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig,
            lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted,
            verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn,
            hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
        frame.Prepare();
        auto t1 = nowMs();
        if (doProf) tPrep = diffMs(t0, t1);
        for (int layer = frame.FirstLayer(); layer < frame.EndLayer(); ++layer) {
            auto a0 = nowMs();
            const int action = frame.BeginLayer(layer);
            auto a1 = nowMs();
            if (doProf) tBegin += diffMs(a0, a1);
            if (action == ForwardState::Complete) break;
            if (action == ForwardState::Skip) continue;
            const auto attnRes = frame.RunAttention(layer);
            auto a2 = nowMs();
            if (doProf) {
                if (IsLinearAttentionLayer(layer)) tGdn += diffMs(a1, a2);
                else tQsa += diffMs(a1, a2);
            }
            if (attnRes == ForwardState::Complete) break;
            frame.RunExperts(layer);
            auto a3 = nowMs();
            if (doProf) tMoe += diffMs(a2, a3);
            frame.EndLayer(layer);
            auto a4 = nowMs();
            if (doProf) tEnd += diffMs(a3, a4);
        }
        auto f0 = nowMs();
        auto ret = frame.Finish();
        auto f1 = nowMs();
        if (doProf) {
            tFin = diffMs(f0, f1);
            const double tot = tPrep + tBegin + tGdn + tQsa + tMoe + tEnd + tFin;
            if (inputIds.Count(0) >= 512) {
                printf("[Qwen4StageProf] tokens=%lld total=%.1fms | prep=%.1f begin=%.1f gdn30=%.1f qsa10=%.1f moe40=%.1f end=%.1f fin=%.1f\n",
                       (long long)inputIds.Count(0), tot, tPrep, tBegin, tGdn, tQsa, tMoe, tEnd, tFin);
                fflush(stdout);
            } else {
                static int dCnt = 0;
                static long long dTok = 0;
                static double dTot = 0, dPrep = 0, dBegin = 0, dGdn = 0, dQsa = 0, dMoe = 0, dEnd = 0, dFin = 0;
                dCnt++; dTok += (long long)inputIds.Count(0);
                dTot += tot; dPrep += tPrep; dBegin += tBegin; dGdn += tGdn; dQsa += tQsa; dMoe += tMoe; dEnd += tEnd; dFin += tFin;
                if (dCnt % 25 == 0) {
                    printf("[Qwen4DecodeProf] calls=%d avgTok=%.2f avgTot=%.2fms | prep=%.2f begin=%.2f gdn30=%.2f qsa10=%.2f moe40=%.2f end=%.2f fin=%.2f\n",
                           dCnt, double(dTok) / dCnt, dTot / dCnt, dPrep / dCnt, dBegin / dCnt,
                           dGdn / dCnt, dQsa / dCnt, dMoe / dCnt, dEnd / dCnt, dFin / dCnt);
                    fflush(stdout);
                }
            }
        }
        return ret;
    }
}
