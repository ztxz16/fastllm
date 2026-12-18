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
#include "devices/cuda/fastllm-moe.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "qwen4_exp_tp.h"
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
bool FastllmCudaFp32HalfMatMulFloat32(const void *input, const void *weight, void *output, int n, int m, int k);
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
#endif

namespace fastllm {
    // GPU-only MoE orchestration. No NUMA locks, cache admission, host prefetch
    // or dynamic split can enter this path, including CUDA graph capture.
    void Qwen4ExpModel::RunGpuMoE(
            const MoEExecutionPlan &plan,
            const Data &input, Data &output, bool reduceOutput,
            PrefillStageContext *, MoEPrepared *prepared,
            const std::function<void()> &sharedGraph,
            const Data *precomputedHalfInput) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        fastllm::cuda::nvfp4_tma_moe::PrefillModeScope prefillModeScope(nvfp4Prefill);
#endif
        const int deviceLayer = plan.deviceLayer;
        const std::string &mlp = plan.mlpPrefix;
        const auto *resident = Qwen4ResidentExperts::Get(this);
        const bool gpuExecution = executionMode == ExecutionMode::Gpu || resident;
        auto &moeWeights = resident && plan.weights != draftMoePlan.weights
            ? *resident->layers[deviceLayer] : *plan.weights;
        auto expertDevice = [&] {
            return resident ? SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt)
                            : SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
        };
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
        const bool distributed = threadTpRank >= 0 && resident && &moeWeights != plan.weights;
        const bool gpuPrefill = !prepared && !qwen4MtpDecodeEquivalentTarget &&
            gpuExecution && flattened.dims.front() > 1;
        const bool gpuTp = threadTpRank >= 0 && (!threadTpOwner->hybrid.hostMoe || resident);
        const bool tpReduceBf16 = reduceOutput && gpuTp && input.dataType == FLOAT32 &&
            qwen4::SupportsBFloat16Reduction();
        const bool bf16Reduction = reduceOutput && gpuTp &&
            ((input.dataType == FLOAT32 && (qwen4IndependentDecode ? threadTpOwner->bf16MoeReduce :
                                            (qwen4MtpDecodeEquivalentTarget ? tpReduceBf16 :
                                             gpuPrefill && threadTpOwner->bf16PrefillMoeReduce))) ||
             (input.dataType == FLOAT16 && !qwen4IndependentDecode && !qwen4MtpDecodeEquivalentTarget &&
              gpuPrefill && threadTpOwner->bf16PrefillMoeReduce));
        // The native MTP draft uses its own expert tables and reduction path.
        const auto fusion = qwen4::DecodeFusion::Current();
        const bool allowHalfOutput = plan.weights != draftMoePlan.weights && !bf16Reduction &&
            fusion.halfExpertOutput(dataType, input.dataType);
        const bool fp16Reduction = allowHalfOutput && gpuTp &&
            (reduceOutput || fusion.peerTransport());
        // Resident packed 3D BF16 experts: vectorized GEMV for small decode (rows < 4)
        // and SM80+/SM120 BF16 Tensor Core grouped GEMM for batched decode & prefill,
        // with fused shared-expert epilogue and zero host synchronization.
        if (!distributed && !prepared && gpuExecution && dataType == BFLOAT16 &&
            flattened.dataDevice == CUDA && flattened.cudaData &&
            flattened.dataDeviceIds.size() == 1) {
            const auto packedGateIt = weight.weight.find(mlp + "experts.gate_up_proj");
            const auto packedDownIt = weight.weight.find(mlp + "experts.down_proj");
            const auto moeDevice0 = expertDevice();
            const auto outDevice0 = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
            if (moeDevice0 == outDevice0 &&
                packedGateIt != weight.weight.end() && packedDownIt != weight.weight.end()) {
                const Data &packedGate = packedGateIt->second;
                const Data &packedDown = packedDownIt->second;
                const int rows = flattened.dims[0];
                const int hidden = flattened.dims[1];
                if (packedGate.dataDevice == CUDA && packedGate.cudaData &&
                    packedDown.dataDevice == CUDA && packedDown.cudaData &&
                    packedGate.dataType == BFLOAT16 && packedDown.dataType == BFLOAT16 &&
                    packedGate.dataDeviceIds == flattened.dataDeviceIds &&
                    packedDown.dataDeviceIds == flattened.dataDeviceIds &&
                    packedGate.dims.size() == 3 && packedDown.dims.size() == 3 &&
                    packedGate.dims[0] == packedDown.dims[0] && packedDown.dims[1] == hidden &&
                    packedDown.dims[2] > 0 && packedGate.dims[1] == 2 * packedDown.dims[2] &&
                    packedGate.dims[2] == hidden) {
                    const int experts = packedGate.dims[0];
                    const int inter = packedDown.dims[2];
                    const int topk = num_experts_per_tok;
                    const int dev = flattened.dataDeviceIds.front();
                    const size_t wsBytes = rows >= 4
                        ? FastllmCudaMoe16WorkspaceBytes(rows, hidden, inter, experts, topk, false)
                        : 0;
                    const bool shapeOk = topk > 0 && topk <= experts && topk <= 16 &&
                        (rows < 4 || (wsBytes > 0 && (wsBytes + 3) / 4 <= size_t(std::numeric_limits<int>::max())));
                    if (shapeOk) {
                        // Keep router logits on original input precision for exact routing.
                        Linear(flattened, weight[mlp + "gate.weight"], Data(), routerLogits);
                        ToDataType(routerLogits, DataType::FLOAT32);
                        SelectMoEExperts(routerLogits, index, score);
                        Data bf16InBuf;
                        if (rows >= 32) Qwen4PrefillTemporaries({&bf16InBuf});
                        Data &moeIn = flattened.dataType == BFLOAT16 ? flattened : bf16InBuf;
                        if (flattened.dataType != BFLOAT16) {
                            ToDataType(flattened, bf16InBuf, BFLOAT16);
                        }
                        Data sharedGateUp, sharedHidden, sharedGate;
                        if (rows >= 32) Qwen4PrefillTemporaries({&sharedGateUp, &sharedHidden, &sharedGate, &sharedOutput});
                        RunSharedExpert(mlp, moeIn, sharedGateUp, sharedHidden, sharedGate, sharedOutput, true);
                        Data middle, parts, moeWs;
                        if (rows >= 32) Qwen4PrefillTemporaries({&middle, &parts, &moeWs});
                        auto prep = [&](Data &d, DataType dt, const std::vector<int> &dims) {
                            d.dataType = dt;
                            d.UpdateUnitSize();
                            d.dataDevice = CUDA;
                            d.dataDeviceIds = {dev};
                            d.Resize(dims);
                            d.Allocate(false);
                        };
                        prep(middle, BFLOAT16, {rows, topk, inter});
                        prep(parts, BFLOAT16, {rows, topk, hidden});
                        prep(output, BFLOAT16, input.dims);
                        int *wsPtr = nullptr;
                        if (wsBytes > 0) {
                            prep(moeWs, INT32, {int((wsBytes + 3) / 4)});
                            wsPtr = static_cast<int *>(moeWs.cudaData);
                        }
                        const bool fuseShared = sharedOutput.dataDevice == CUDA && sharedOutput.cudaData &&
                            sharedOutput.dataType == BFLOAT16 && sharedGate.dataDevice == CUDA &&
                            sharedGate.cudaData && sharedGate.dataType == BFLOAT16;
                        if (!fuseShared) SigmoidMulTo(sharedOutput, sharedGate);
                        AssertInFastLLM(
                            FastllmCudaMoe16(moeIn.cudaData, packedGate.cudaData, packedDown.cudaData,
                                             static_cast<const int *>(index.cudaData),
                                             static_cast<const float *>(score.cudaData),
                                             middle.cudaData, parts.cudaData, output.cudaData,
                                             rows, hidden, inter, experts, topk, nullptr, wsPtr, nullptr,
                                             fuseShared ? sharedOutput.cudaData : nullptr,
                                             fuseShared ? sharedGate.cudaData : nullptr, 1, false),
                            "Qwen4 packed BF16 FastllmCudaMoe16 failed.");
                        if (!fuseShared) {
                            sharedOutput.Reshape(input.dims);
                            if (sharedOutput.dataType != BFLOAT16) ToDataType(sharedOutput, BFLOAT16);
                            AddTo(output, sharedOutput);
                        }
                        ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                        if (reduceOutput) ThreadTpAllReduce(output);
                        return;
                    }
                }
            }
        }
#else
        constexpr bool bf16Reduction = false;
        constexpr bool fp16Reduction = false;
#endif
        bool projectedShared = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool localHalfOutput = allowHalfOutput && !reduceOutput && threadTpRank < 0;
        if (!distributed && !prepared && gpuExecution &&
            (fp16Reduction || localHalfOutput || (!bf16Reduction && !tpReduceBf16)) &&
            fusion.fusedMoe(dataType, flattened, threadTpRank < 0 && qwen4MtpDecodeEquivalentTarget)) {
            const auto earlyMoeDevice = expertDevice();
            const auto earlyOutDevice = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
            if (earlyMoeDevice == earlyOutDevice) {
                Data wAct, wMeta;
                if (qwen4::TryFusedDecodeMoe(
                        flattened,
                        weight[mlp + "gate.weight"],
                        weight[mlp + "shared_expert.gateup_proj.weight"],
                        weight[mlp + "shared_expert.down_proj.weight"],
                        weight[mlp + "shared_expert_gate.weight"],
                        moeWeights.data(), (int)moeWeights.size(),
                        num_experts_per_tok, norm_topk_prob, routed_scaling_factor,
                        index, score, output, wAct, wMeta, fp16Reduction || localHalfOutput)) {
                    output.Reshape(input.dims);
                    ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                    if (reduceOutput) ThreadTpAllReduce(output);
                    return;
                }
            }
        }
        if (!distributed && !prepared && (!bf16Reduction || qwen4MtpDecodeEquivalentTarget) && !fp16Reduction &&
            gpuExecution &&
            flattened.dims.size() == 2 && flattened.dims[0] >= 1 && flattened.dims[0] <= 64) {
            const auto earlyMoeDevice = expertDevice();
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
        const auto preinitMoeDevice = expertDevice();
        const auto preinitOutputDevice = SelectDeviceFromMap(deviceMap, deviceLayer + 1, block_cnt);
        Data *preinitSharedOut = nullptr;
        if (!prepared && !qwen4MtpDecodeEquivalentTarget && gpuExecution &&
            preinitMoeDevice == preinitOutputDevice && !bf16Reduction && !fp16Reduction &&
            threadTpRank < 0 && fastllm::cuda::nvfp4_tma_moe::IsOptInW4A4Active() &&
            flattened.dims[0] >= 256 && num_experts_per_tok == 8 && flattened.dims[1] == 2048 &&
            &output != &input && (!output.cudaData || output.cudaData != input.cudaData)) {
            preinitSharedOut = &output;
        }
        qwen4::ResidentExpertPrefill expertPrefill;
        if (!prepared && !qwen4MtpDecodeEquivalentTarget && gpuExecution) {
            projectedShared = expertPrefill.ProjectRouterAndShared(flattened, weight[mlp + "gate.weight"],
                weight[mlp + "shared_expert.gateup_proj.weight"], weight[mlp + "shared_expert.down_proj.weight"],
                weight[mlp + "shared_expert_gate.weight"], moeWeights, num_experts_per_tok, gpuPrefill,
                routerLogits, sharedOutput, halfView, preinitSharedOut);
        }
#endif
        bool fusedRouted = false;
        if (prepared) {
            prepared->result.Reset();
        } else if (!projectedShared) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            auto &gateW = weight[mlp + "gate.weight"];
            fusedRouted = qwen4::TryTopExperts(flattened, gateW, num_experts_per_tok,
                norm_topk_prob, routed_scaling_factor, index, score);
            if (!fusedRouted) {
                bool routedFast = false;
                if (flattened.dataDevice == CUDA && gateW.dataDevice == CUDA &&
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
                if (!routedFast) {
                    Linear(flattened, gateW, Data(), routerLogits);
                    const bool directFp16Router =
                        routerLogits.dataDevice == CUDA && routerLogits.dataType == FLOAT16 &&
                        routerLogits.dims.size() == 2 && routerLogits.dims[1] == 256 &&
                        num_experts_per_tok == 8 && norm_topk_prob;
                    if (!directFp16Router) {
                        ToDataType(routerLogits, DataType::FLOAT32);
                    }
                }
            }
#else
            Linear(flattened, weight[mlp + "gate.weight"], Data(), routerLogits);
            ToDataType(routerLogits, DataType::FLOAT32);
#endif
        }
#ifdef USE_CUDA
        FastllmCudaGraphMarkParallelFork(deviceLayer);
#endif
        Data sharedGateUp, sharedHidden, sharedGate;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool deferSharedGate = !prepared && !projectedShared && threadTpRank < 0 &&
            gpuExecution && flattened.dataType == FLOAT16 && flattened.dims[0] >= 128;
#else
        constexpr bool deferSharedGate = false;
#endif
        if (prepared) sharedGraph();
        else if (!projectedShared) RunSharedExpert(mlp, flattened, sharedGateUp, sharedHidden, sharedGate, sharedOutput, deferSharedGate);
#ifdef USE_CUDA
        FastllmCudaGraphMarkParallelFirstDone(deviceLayer);
        FastllmCudaGraphMarkParallelSecondBegin(deviceLayer);
        const bool expert1Empty = moeWeights.size() < 6 || !moeWeights[4] || !moeWeights[5] ||
            (moeWeights[4]->dims == std::vector<int>({0, input.dims.back()}) &&
             moeWeights[5]->dims == std::vector<int>({input.dims.back(), 0}));
        if (threadTpRank >= 0 && moeWeights.size() >= 4 && moeWeights[2] && moeWeights[3] &&
            moeWeights[2]->dims == std::vector<int>({0, input.dims.back()}) &&
            moeWeights[3]->dims == std::vector<int>({input.dims.back(), 0}) &&
            expert1Empty) {
            FastllmCudaGraphMarkParallelJoin(deviceLayer);
            if (bf16Reduction) ToDataType(sharedOutput, output, BFLOAT16);
            else if (fp16Reduction) ToDataType(sharedOutput, output, FLOAT16);
            else output.CopyFrom(sharedOutput);
            output.Reshape(input.dims);
            if (reduceOutput) ThreadTpAllReduce(output);
            return;
        }
#endif
        if (!prepared && !fusedRouted) SelectMoEExperts(routerLogits, index, score);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // Shared experts and MTP stay tensor-parallel. Only the borrowed
        // target tables are striped by global expert ID.
        if (distributed) {
            if (moeWeights[2]->dataType == DATA_GGUF_FORMAT) {
                // GGUF grouped and indexed kernels skip negative routes.
                FastllmCudaFilterExpertParallelRoutes(static_cast<int32_t *>(index.cudaData),
                    int(index.Count(0)), threadTpRank, ThreadTpWorldSize());
            } else {
                FastllmCudaLocalizeExpertRoutes(index, score, threadTpRank, ThreadTpWorldSize());
            }
        }
#endif
        const auto moeDevice = expertDevice();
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
        Data &expertInput = !gpuExecution && !direct ? transferredInput : flattened;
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
        // The fused partial-sum callback produces two halves, not arbitrary rank slices.
        const bool scatter = qwen4SpReduceScatter && fp16Reduction && input.dims[0] == 1 &&
                             input.dims[1] % 2 == 0 && ThreadTpWorldSize() == 2;
        if (direct && !prepared && !(qwen4IndependentDecode && bf16Reduction) && !qwen4MtpDecodeEquivalentTarget &&
            gpuExecution &&
            expertPrefill.TryMerge(expertInput, index, score, sharedOutput, moeWeights,
                                   bf16Reduction ? BFLOAT16 : (fp16Reduction ? FLOAT16 : FLOAT32), output, w1, w2,
                                   scatter ? &combine : nullptr)) {
            FastllmCudaGraphMarkParallelJoin(deviceLayer);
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
        if (direct && gpuExecution && sharedOutput.dataType == FLOAT32 &&
            (fp16Reduction || (!bf16Reduction && !tpReduceBf16))) {
            if (qwen4::TryDecodeExpertsWithShared(expertInput, index, score, sharedOutput,
                    output, w1, w2, w3, moeWeights, deviceLayer, fp16Reduction)) {
                output.Reshape(input.dims);
                ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                if (reduceOutput) ThreadTpAllReduce(output);
                return;
            }
        }
        if (direct && !bf16Reduction && !fp16Reduction && gpuExecution) {
            Data localAccum;
            Data &moeTarget = tpReduceBf16 ? localAccum : routedOutput;
            if (FastllmCudaTryBlock16MoeAddShared(expertInput, index, score, sharedOutput,
                                                  moeTarget, w1, w2,
                                                  moeWeights.data(), (int)moeWeights.size(), deviceLayer)) {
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
        // Drafts execute one routed row per request, including in a captured
        // graph. Keep their device routes intact at every supported batch size.
        const bool indexedDraft = direct && plan.weights == draftMoePlan.weights &&
            FastllmCudaFloat32MergeMOEBFloat16Indexed(expertInput, index, score, w3, w1, w2,
                routedOutput, moeWeights.data(), int(moeWeights.size()));
        // Hybrid target layers can be fully resident even though the model
        // cannot opt in to quantizing expert activations.
        const bool indexedLocal = !gpuExecution && direct && threadTpRank < 0 &&
            plan.weights != draftMoePlan.weights &&
            CanUseLocalFp8Swiglu(expertInput, index, score, moeWeights, FastllmCudaGetDevice()) &&
            RunCudaResidentFp8Swiglu(expertInput, index, score, w1, routedOutput, moeWeights.data(), moeWeights.size());
#else
        constexpr bool indexedDraft = false, indexedLocal = false;
#endif
        if (!indexedDraft && !indexedLocal) {
            MergeMOE(expertInput, index, score, moeWeights, moeBiass, w1, w2, w3,
                     temporaryInput, temporaryOutput, 1.0f, routedOutput, deviceLayer, gpuExecution
                         ? MoeActivationPrecision::AllowQuantized : MoeActivationPrecision::Preserve);
        }
#ifdef USE_CUDA
        FastllmCudaGraphMarkParallelJoin(deviceLayer);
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
                AssertInFastLLM(localOutput.Count(0) <= std::numeric_limits<int>::max() &&
                    qwen4::PrepareOutput(output, BFLOAT16, localOutput.dims, device) &&
                    FastllmCudaDeepSeekV41MoeJoinBFloat16(static_cast<const float *>(localOutput.cudaData),
                        static_cast<const float *>(sharedOutput.cudaData), output.cudaData, localOutput.Count(0)),
                    "Qwen TP could not pack the local MoE sum.");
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
                AssertInFastLLM(localOutput.Count(0) <= std::numeric_limits<int>::max() &&
                    qwen4::PrepareOutput(output, FLOAT16, localOutput.dims, device) &&
                    FastllmCudaQwen4MoeJoinFloat16(static_cast<const float *>(localOutput.cudaData),
                        static_cast<const float *>(sharedOutput.cudaData), output.cudaData, localOutput.Count(0)),
                    "Qwen TP could not pack the FP16 local MoE sum.");
            } else {
                ToDataType(localOutput, output, FLOAT16);
                ToDataType(sharedOutput, FLOAT16);
                AddTo(output, sharedOutput);
            }
            ThreadTpAllReduce(output);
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
        ForwardState frame(*this, ExecutionMode::Gpu, batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig,
            lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted,
            verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn,
            hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
        frame.Prepare();
        for (int layer = frame.FirstLayer(); layer < frame.EndLayer(); ++layer) {
            const int action = frame.BeginLayer(layer);
            if (action == ForwardState::Complete) break;
            if (action == ForwardState::Skip) continue;
            if (frame.RunAttention(layer) == ForwardState::Complete) break;
            frame.RunExperts(layer);
            frame.EndLayer(layer);
        }
        return frame.Finish();
    }
}
