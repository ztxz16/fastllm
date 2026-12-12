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
#include "devices/cuda/qwen4-decode-fusion.h"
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
        fastllm::Data &sharedOut,
        int sp5PushRouteDevice = -1,
        bool *sp5RoutePushedOut = nullptr);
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
            const Data *precomputedHalfInput,
            const Data *externalIndex,
            const Data *externalScore) {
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
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (IsSplitPlane5Rank4()) {
            const int device = threadTpOwner->devices[4];
            FastllmCudaSetDevice(device);
            Data routerLogits, localIndex, localScore, emptyShared, w1, w2, w3, tmpIn, tmpOut;
            const bool hasExtRoute = (externalIndex != nullptr && externalScore != nullptr &&
                                      externalIndex->cudaData != nullptr && externalScore->cudaData != nullptr);
            if (!hasExtRoute) {
                auto &gateW = weight[mlp + "gate.weight"];
                bool fusedRouted = qwen4::TryTopExperts(flattened, gateW, num_experts_per_tok,
                    norm_topk_prob, routed_scaling_factor, localIndex, localScore);
                if (!fusedRouted) {
                    bool routedFast = false;
                    if (flattened.dataDevice == CUDA && gateW.dataDevice == CUDA &&
                        flattened.dataType == FLOAT32 && gateW.dataType == FLOAT16 &&
                        flattened.dims.size() == 2 && gateW.dims.size() == 2 &&
                        flattened.dims[0] >= 1 && flattened.dims[0] <= 64 &&
                        flattened.dims[1] == gateW.dims[1] &&
                        flattened.dataDeviceIds.size() == 1 && flattened.dataDeviceIds == gateW.dataDeviceIds &&
                        flattened.dataDeviceIds.front() == device) {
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
                        if (!directFp16Router) ToDataType(routerLogits, DataType::FLOAT32);
                    }
                    SelectMoEExperts(routerLogits, localIndex, localScore);
                }
            }
            const Data &index = hasExtRoute ? *externalIndex : localIndex;
            const Data &score = hasExtRoute ? *externalScore : localScore;
            bool ran = false;
            if (flattened.dims[0] <= 64) {
                ran = FastllmCudaSm75SmallBatchNvfp4MoeAddSharedFp16WithJoin(
                    flattened, index, score, emptyShared, w1, output,
                    moeWeights.data(), int(moeWeights.size()), -1);
            }
            if (!ran && FastllmCudaCanUseSm75Nvfp4TcPrefill(flattened, moeWeights.data(), int(moeWeights.size()))) {
                ran = FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(
                    flattened, index, score, emptyShared, output,
                    moeWeights.data(), int(moeWeights.size()));
            }
            if (!ran) {
                Data routedFp32;
                MergeMOE(flattened, index, score, moeWeights, moeBiass, w1, w2, w3,
                         tmpIn, tmpOut, 1.0f, routedFp32, deviceLayer,
                         MoeActivationPrecision::AllowQuantized);
                if (routedFp32.dataType == DataType::FLOAT16) {
                    output.CopyFrom(routedFp32);
                } else {
                    ToDataType(routedFp32, output, DataType::FLOAT16);
                }
            }
            output.Reshape(input.dims);
            return;
        }
        const bool sp5PrefillActive = threadTpRank >= 0 && threadTpRank < 4 && threadTpOwner &&
            threadTpOwner->splitPlane5 && reduceOutput && !inTargetBatchForward &&
            !FastllmCudaGraphIsCapturingFast() && deviceLayer >= 0 && deviceLayer < block_cnt &&
            plan.weights != draftMoePlan.weights && flattened.dataDevice == DataDevice::CUDA &&
            flattened.cudaData != nullptr && flattened.dims.size() == 2 && flattened.dims[0] > 0 &&
            (flattened.dataType == DataType::FLOAT16 || flattened.dataType == DataType::FLOAT32);
        static const bool sp5PrefillInt8Enabled = []() {
            const char *e = std::getenv("FASTLLM_QWEN4_SP5_PF_INT8");
            return !(e && e[0] == '0');
        }();
        const bool sp5UseInt8TwoTile = sp5PrefillActive && sp5PrefillInt8Enabled &&
            !prepared && flattened.dataType == DataType::FLOAT16 &&
            flattened.dims[0] >= 512 && (flattened.dims[0] % 4) == 0 &&
            (flattened.dims[1] % 128) == 0 &&
            num_experts_per_tok > 0 && num_experts_per_tok <= 16;
        int sp5StartRow = 0, sp5MyRows = 0;
        int sp5Slot = 0;
        size_t sp5MyInt8Bytes = 0;
        if (sp5PrefillActive) {
            auto &tp = *threadTpOwner;
            auto &sp = tp.spPrefill;
            const int rank = threadTpRank;
            const int devR = tp.devices[rank];
            const int dev4 = tp.devices[4];
            const int totalRows = flattened.dims[0];
            const int width = flattened.dims[1];
            sp5Slot = (sp.deferFoldSlot[rank] == 1) ? 1 : 0;
            const size_t inElemBytes = (flattened.dataType == DataType::FLOAT32) ? 4 : 2;
            const size_t totalInBytes = size_t(totalRows) * width * inElemBytes;
            const size_t totalOutBytes = size_t(totalRows) * width * sizeof(uint16_t);
            sp5StartRow = (totalRows * rank) / 4;
            const int sp5EndRow = (totalRows * (rank + 1)) / 4;
            sp5MyRows = sp5EndRow - sp5StartRow;
            const size_t myOutFp16Bytes = size_t(std::max(1, sp5MyRows)) * width * sizeof(uint16_t);
            const size_t maxQuarterRows = size_t((totalRows + 3) / 4);
            const size_t quarterInt8Need = sp5UseInt8TwoTile
                ? (maxQuarterRows * size_t(width) + maxQuarterRows * size_t(width / 128) * sizeof(uint16_t))
                : 0;
            const size_t routeNeed = sp5UseInt8TwoTile
                ? (size_t(totalRows) * size_t(num_experts_per_tok) * sizeof(int32_t))
                : 0;
            if (sp5UseInt8TwoTile && sp5MyRows > 0) {
                sp5MyInt8Bytes = size_t(sp5MyRows) * size_t(width) +
                    size_t(sp5MyRows) * size_t(width / 128) * sizeof(uint16_t);
            }
            const bool needGrowR4 = (sp.rank4InCap < totalInBytes) || (sp.rank4OutCap < totalOutBytes) ||
                (sp.rank4Int8QuarterCap < quarterInt8Need) || (sp.rank4RouteCap < routeNeed);
            if (needGrowR4) {
                tp.AttnBarrier();
                if (rank == 0) {
                    FastllmCudaSetDevice(dev4);
                    ForceDeviceSync();
                    if (sp.rank4InCap < totalInBytes) {
                        if (sp.rank4InBuf) FastllmCudaFree(sp.rank4InBuf);
                        sp.rank4InBuf = FastllmCudaMalloc(totalInBytes);
                        sp.rank4InCap = sp.rank4InBuf ? totalInBytes : 0;
                    }
                    if (sp.rank4OutCap < totalOutBytes) {
                        if (sp.rank4OutBuf) FastllmCudaFree(sp.rank4OutBuf);
                        sp.rank4OutBuf = FastllmCudaMalloc(totalOutBytes);
                        sp.rank4OutCap = sp.rank4OutBuf ? totalOutBytes : 0;
                    }
                    if (sp.rank4Int8QuarterCap < quarterInt8Need) {
                        bool okQ = true;
                        for (int sl = 0; sl < 2; ++sl) {
                            for (int q = 0; q < 4; ++q) {
                                if (sp.rank4InInt8[sl][q]) FastllmCudaFree(sp.rank4InInt8[sl][q]);
                                if (sp.rank4OutInt8[sl][q]) FastllmCudaFree(sp.rank4OutInt8[sl][q]);
                                sp.rank4InInt8[sl][q] = FastllmCudaMalloc(quarterInt8Need);
                                sp.rank4OutInt8[sl][q] = FastllmCudaMalloc(quarterInt8Need);
                                okQ = okQ && sp.rank4InInt8[sl][q] && sp.rank4OutInt8[sl][q];
                            }
                        }
                        sp.rank4Int8QuarterCap = okQ ? quarterInt8Need : 0;
                    }
                    if (sp.rank4RouteCap < routeNeed) {
                        bool okR = true;
                        for (int sl = 0; sl < 2; ++sl) {
                            if (sp.rank4IdxBuf[sl]) FastllmCudaFree(sp.rank4IdxBuf[sl]);
                            if (sp.rank4ScoreBuf[sl]) FastllmCudaFree(sp.rank4ScoreBuf[sl]);
                            sp.rank4IdxBuf[sl] = FastllmCudaMalloc(routeNeed);
                            sp.rank4ScoreBuf[sl] = FastllmCudaMalloc(routeNeed);
                            okR = okR && sp.rank4IdxBuf[sl] && sp.rank4ScoreBuf[sl];
                        }
                        sp.rank4RouteCap = okR ? routeNeed : 0;
                    }
                    FastllmCudaSetDevice(devR);
                }
                tp.AttnBarrier();
            }
            FastllmCudaSetDevice(devR);
            if (!sp.dmaInStream[rank]) sp.dmaInStream[rank] = FastllmCudaStreamCreate(true);
            if (!sp.evInQuant[rank]) sp.evInQuant[rank] = FastllmCudaEventCreate();
            if (!sp.evRouteReady[rank]) sp.evRouteReady[rank] = FastllmCudaEventCreate();
            for (int sl = 0; sl < 2; ++sl) {
                if (!sp.evIn[sl][rank]) sp.evIn[sl][rank] = FastllmCudaEventCreate();
                if (!sp.evRoute[sl][rank]) sp.evRoute[sl][rank] = FastllmCudaEventCreate();
                if (!sp.evOutConsumed[sl][rank]) sp.evOutConsumed[sl][rank] = FastllmCudaEventCreate();
                if (sp.quarterOutCap[sl][rank] < myOutFp16Bytes) {
                    FastllmCudaSyncCurrentThreadStream();
                    if (sp.quarterOutBuf[sl][rank]) FastllmCudaFree(sp.quarterOutBuf[sl][rank]);
                    sp.quarterOutBuf[sl][rank] = FastllmCudaMalloc(myOutFp16Bytes);
                    sp.quarterOutCap[sl][rank] = sp.quarterOutBuf[sl][rank] ? myOutFp16Bytes : 0;
                }
            }
            if (sp5UseInt8TwoTile && sp.quarterInCap[rank] < sp5MyInt8Bytes) {
                FastllmCudaSyncCurrentThreadStream();
                if (sp.quarterInBuf[rank]) FastllmCudaFree(sp.quarterInBuf[rank]);
                sp.quarterInBuf[rank] = FastllmCudaMalloc(sp5MyInt8Bytes);
                sp.quarterInCap[rank] = sp.quarterInBuf[rank] ? sp5MyInt8Bytes : 0;
            }
            if (sp5UseInt8TwoTile) {
                // Quantize this rank's 1/4 rows on compute stream, then push INT8 asynchronously on dmaInStream!
                AssertInFastLLM(FastllmCudaSplitPlaneQuantGroup128(
                    static_cast<const uint16_t *>(flattened.cudaData) + size_t(sp5StartRow) * width,
                    sp.quarterInBuf[rank], sp5MyRows, width),
                    "Qwen4 Split-Plane 5-GPU prefill input INT8 quant failed.");
                FastllmCudaEventRecordCurrentThread(sp.evInQuant[rank]);
                FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evInQuant[rank]);
                if (sp.inConsumedReady[sp5Slot] && sp.evInConsumed[sp5Slot][rank / 2]) {
                    FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evInConsumed[sp5Slot][rank / 2]);
                }
                AssertInFastLLM(FastllmCudaSplitPlaneMemcpyPeerAsync(
                    dev4, sp.rank4InInt8[sp5Slot][rank], devR, sp.quarterInBuf[rank], sp5MyInt8Bytes, sp.dmaInStream[rank]),
                    "Qwen4 Split-Plane 5-GPU prefill INT8 input async peer copy failed.");
                FastllmCudaEventRecord(sp.evIn[sp5Slot][rank], sp.dmaInStream[rank]);
            } else {
                FastllmCudaEventRecordCurrentThread(sp.evInQuant[rank]);
                FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evInQuant[rank]);
                for (int sl = 0; sl < 2; ++sl) {
                    if (sp.inConsumedReady[sl]) {
                        if (sp.evInConsumed[sl][0]) FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evInConsumed[sl][0]);
                        if (sp.evInConsumed[sl][1]) FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evInConsumed[sl][1]);
                    }
                }
                if (sp5MyRows > 0) {
                    const size_t byteOff = size_t(sp5StartRow) * width * inElemBytes;
                    const size_t myInBytes = size_t(sp5MyRows) * width * inElemBytes;
                    AssertInFastLLM(FastllmCudaSplitPlaneMemcpyPeerAsync(
                        dev4, static_cast<uint8_t *>(sp.rank4InBuf) + byteOff,
                        devR, static_cast<const uint8_t *>(flattened.cudaData) + byteOff,
                        myInBytes, sp.dmaInStream[rank]),
                        "Qwen4 Split-Plane 5-GPU prefill MoE input async peer copy failed.");
                }
                FastllmCudaEventRecord(sp.evIn[sp5Slot][rank], sp.dmaInStream[rank]);
                if (rank == 0) {
                    sp.cmd = ThreadTpState::SplitPlanePrefillSync::MOE;
                    sp.layer = deviceLayer;
                    sp.rows = totalRows;
                    sp.dataType = int(flattened.dataType);
                    sp.activeSlot = sp5Slot;
                }
                tp.Barrier();
            }
        }
        auto finishSp5AndReduce = [&](Data &outTensor) {
            if (sp5PrefillActive) {
                auto &tp = *threadTpOwner;
                auto &sp = tp.spPrefill;
                const int rank = threadTpRank;
                tp.Barrier();
                FastllmCudaSetDevice(tp.devices[rank]);
                const int deferSlot = sp.deferFoldSlot[rank];
                if (deferSlot >= 0 && sp.deferFoldParentPtr[rank] != nullptr && sp5MyRows > 0) {
                    // Zero-stall deferred fold: GPU 4 output is added right after 4-GPU RS completes in RunSpHcSingleHalf!
                    AssertInFastLLM(sp.pendingFoldBlock[rank][deferSlot] == nullptr,
                        "Qwen4 Split-Plane 5-GPU deferred fold slot overwritten before consumption.");
                    sp.pendingFoldBlock[rank][deferSlot] = sp.deferFoldParentPtr[rank];
                    sp.pendingFoldRows[rank][deferSlot] = sp5MyRows;
                    sp.pendingFoldInt8[rank][deferSlot] = sp5UseInt8TwoTile;
                } else {
                    if (sp.evOut[sp5Slot][rank]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evOut[sp5Slot][rank]);
                    if (sp5MyRows > 0) {
                        const int width = flattened.dims[1];
                        AssertInFastLLM(outTensor.dataType == DataType::FLOAT16 && outTensor.cudaData != nullptr,
                            "Qwen4 Split-Plane 5-GPU prefill MoE fold expects FP16 output.");
                        if (sp5UseInt8TwoTile) {
                            AssertInFastLLM(FastllmCudaSplitPlaneDequantInt8AddFp16(
                                static_cast<uint16_t *>(outTensor.cudaData) + size_t(sp5StartRow) * size_t(width),
                                sp.quarterOutBuf[sp5Slot][rank], sp5MyRows, width),
                                "Qwen4 Split-Plane 5-GPU prefill MoE INT8 dequant+add failed.");
                        } else {
                            AssertInFastLLM(FastllmCudaSplitPlaneAddFp16(
                                static_cast<uint16_t *>(outTensor.cudaData) + size_t(sp5StartRow) * size_t(width),
                                sp.quarterOutBuf[sp5Slot][rank], size_t(sp5MyRows) * size_t(width)),
                                "Qwen4 Split-Plane 5-GPU prefill MoE quarter add failed.");
                        }
                    }
                    if (sp.evOutConsumed[sp5Slot][rank]) {
                        FastllmCudaEventRecordCurrentThread(sp.evOutConsumed[sp5Slot][rank]);
                        sp.outConsumedReady[sp5Slot][rank] = true;
                    }
                }
            }
            if (reduceOutput) ThreadTpAllReduce(outTensor);
        };
#else
        auto finishSp5AndReduce = [&](Data &outTensor) {
            if (reduceOutput) ThreadTpAllReduce(outTensor);
        };
#endif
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
        // The native MTP draft uses its own expert tables and reduction path.
        const auto fusion = qwen4::DecodeFusion::Current();
        const bool allowHalfOutput = plan.weights != draftMoePlan.weights && !bf16Reduction &&
            fusion.halfExpertOutput(dataType, input.dataType);
        const bool fp16Reduction = allowHalfOutput && threadTpRank >= 0 && !threadTpOwner->hybrid.hostMoe &&
            (reduceOutput || fusion.peerTransport());
        // Resident packed 3D BF16 experts: vectorized GEMV for small decode (rows < 4)
        // and SM80+/SM120 BF16 Tensor Core grouped GEMM for batched decode & prefill,
        // with fused shared-expert epilogue and zero host synchronization.
        if (!prepared && executionMode == ExecutionMode::Gpu && dataType == BFLOAT16 &&
            flattened.dataDevice == CUDA && flattened.cudaData &&
            flattened.dataDeviceIds.size() == 1) {
            const auto packedGateIt = weight.weight.find(mlp + "experts.gate_up_proj");
            const auto packedDownIt = weight.weight.find(mlp + "experts.down_proj");
            const auto moeDevice0 = SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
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
        if (!prepared && executionMode == ExecutionMode::Gpu &&
            (fp16Reduction || localHalfOutput || (!bf16Reduction && !tpReduceBf16)) &&
            fusion.fusedMoe(dataType, flattened, threadTpRank < 0 && qwen4MtpDecodeEquivalentTarget)) {
            const auto earlyMoeDevice = SelectSpecialWeightDevice(mlp + "experts.0.gateup_proj.weight", deviceLayer);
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
        bool sp5EarlyRoutePushed = false;
        static const bool sp5EarlyPushEnabled = []() {
            const char *e = std::getenv("FASTLLM_SP5_EARLY_PUSH_ROUTE");
            return !(e && e[0] == '0');
        }();
        const int sp5EarlyPushDev = (sp5EarlyPushEnabled && sp5PushRoute && !sp5PushRouteLockstep &&
            threadTpRank == 0 && threadTpOwner && threadTpOwner->splitPlane5 &&
            plan.weights != draftMoePlan.weights) ? threadTpOwner->devices[0] : -1;
        if (!prepared && !projectedShared && flattened.dims.size() == 2 &&
            flattened.dims[0] >= 1 && flattened.dims[0] <= 64 &&
            FastllmCudaQwen4FusedRouterSharedFp8(
                flattened, weight[mlp + "gate.weight"],
                weight[mlp + "shared_expert.gateup_proj.weight"],
                weight[mlp + "shared_expert.down_proj.weight"],
                weight[mlp + "shared_expert_gate.weight"],
                num_experts_per_tok, norm_topk_prob, routed_scaling_factor,
                index, score, sharedOutput,
                sp5EarlyPushDev, &sp5EarlyRoutePushed)) {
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
            auto &gateW = weight[mlp + "gate.weight"];
            bool routedFast = false;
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
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!sp5EarlyRoutePushed && sp5PushRoute && threadTpRank == 0 && threadTpOwner && threadTpOwner->splitPlane5 &&
            plan.weights != draftMoePlan.weights) {
            AssertInFastLLM(FastllmCudaCustomPushRoute0to4(
                index.cudaData, score.cudaData, nullptr, nullptr,
                flattened.dims[0], threadTpOwner->devices[0]),
                "Qwen4 SplitPlane5 Rank0 PushRoute0to4 failed.");
            if (sp5PushRouteLockstep && !FastllmCudaGraphIsCapturingFast()) {
                FastllmCudaSyncCurrentThreadStream();
                threadTpOwner->sp5RouteSeq.fetch_add(1, std::memory_order_release);
            }
        }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (sp5UseInt8TwoTile) {
            auto &tp = *threadTpOwner;
            auto &sp = tp.spPrefill;
            const int rank = threadTpRank;
            const int devR = tp.devices[rank];
            const int dev4 = tp.devices[4];
            const int topk = int(index.dims.size() >= 2 ? index.dims[1] : num_experts_per_tok);
            AssertInFastLLM(index.dataDevice == DataDevice::CUDA && index.dataType == DataType::INT32 &&
                score.dataDevice == DataDevice::CUDA && score.dataType == DataType::FLOAT32 &&
                index.cudaData && score.cudaData && topk == num_experts_per_tok,
                "Qwen4 Split-Plane 5-GPU prefill shared router tensors invalid.");
            FastllmCudaEventRecordCurrentThread(sp.evRouteReady[rank]);
            FastllmCudaStreamWaitEvent(sp.dmaInStream[rank], sp.evRouteReady[rank]);
            const size_t routeOff = size_t(sp5StartRow) * size_t(topk) * sizeof(int32_t);
            const size_t routeBytes = size_t(sp5MyRows) * size_t(topk) * sizeof(int32_t);
            AssertInFastLLM(
                FastllmCudaSplitPlaneMemcpyPeerAsync(
                    dev4, static_cast<uint8_t *>(sp.rank4IdxBuf[sp5Slot]) + routeOff,
                    devR, static_cast<const uint8_t *>(index.cudaData) + routeOff,
                    routeBytes, sp.dmaInStream[rank]) &&
                FastllmCudaSplitPlaneMemcpyPeerAsync(
                    dev4, static_cast<uint8_t *>(sp.rank4ScoreBuf[sp5Slot]) + routeOff,
                    devR, static_cast<const uint8_t *>(score.cudaData) + routeOff,
                    routeBytes, sp.dmaInStream[rank]),
                "Qwen4 Split-Plane 5-GPU prefill shared router async peer copy failed.");
            FastllmCudaEventRecord(sp.evRoute[sp5Slot][rank], sp.dmaInStream[rank]);
            if (rank == 0) {
                sp.cmd = ThreadTpState::SplitPlanePrefillSync::MOE_INT8_2TILE;
                sp.layer = deviceLayer;
                sp.rows = flattened.dims[0];
                sp.dataType = int(flattened.dataType);
                sp.topk = topk;
                sp.activeSlot = sp5Slot;
            }
            tp.Barrier();
        }
#endif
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
        // The fused partial-sum callback produces two halves, not arbitrary rank slices.
        const bool scatter = qwen4SpReduceScatter && fp16Reduction && input.dims[0] == 1 && ThreadTpWorldSize() == 2;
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
            } else {
                finishSp5AndReduce(output);
            }
            return;
        }
        expertPrefill.FinishShared(sharedOutput, preinitSharedOut);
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
            finishSp5AndReduce(output);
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
                finishSp5AndReduce(output);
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
            finishSp5AndReduce(output);
            return;
        }
        if (direct && executionMode == ExecutionMode::Gpu && sharedOutput.dataType == FLOAT32 &&
            (fp16Reduction || (!bf16Reduction && !tpReduceBf16))) {
            if (qwen4::TryDecodeExpertsWithShared(expertInput, index, score, sharedOutput,
                    output, w1, w2, w3, moeWeights, deviceLayer, fp16Reduction)) {
                output.Reshape(input.dims);
                ApplyDeviceMap(deviceMap, deviceLayer + 1, block_cnt);
                finishSp5AndReduce(output);
                return;
            }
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
        // Drafts execute one routed row per request, including in a captured
        // graph. Keep their device routes intact at every supported batch size.
        const bool indexedDraft = direct && plan.weights == draftMoePlan.weights &&
            FastllmCudaFloat32MergeMOEBFloat16Indexed(expertInput, index, score, w3, w1, w2,
                routedOutput, moeWeights.data(), int(moeWeights.size()));
#else
        constexpr bool indexedDraft = false;
#endif
        if (!indexedDraft) {
            MergeMOE(expertInput, index, score, moeWeights, moeBiass, w1, w2, w3,
                     temporaryInput, temporaryOutput, 1.0f, routedOutput, deviceLayer, executionMode == ExecutionMode::Gpu
                         ? MoeActivationPrecision::AllowQuantized : MoeActivationPrecision::Preserve);
        }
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
            finishSp5AndReduce(output);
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
        finishSp5AndReduce(output);
    }

    std::vector<int> Qwen4ExpModel::ForwardGpuRank4(
            const Data &inputIds,
            const GenerationConfig &generationConfig,
            std::vector<int> *allVerificationTokens,
            bool decodeEquivalentGdn) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        (void)inputIds;
        (void)decodeEquivalentGdn;
        auto &tp = *threadTpOwner;
        auto &sp = tp.spPrefill;
        const int dev4 = tp.devices[4];
        FastllmCudaSetDevice(dev4);
        if (!sp.dmaOutStream) sp.dmaOutStream = FastllmCudaStreamCreate(true);
        for (int sl = 0; sl < 2; ++sl) {
            for (int r = 0; r < 4; ++r) {
                if (!sp.evOut[sl][r]) sp.evOut[sl][r] = FastllmCudaEventCreate();
            }
            for (int t = 0; t < 2; ++t) {
                if (!sp.evOutQuant[sl][t]) sp.evOutQuant[sl][t] = FastllmCudaEventCreate();
                if (!sp.evInConsumed[sl][t]) sp.evInConsumed[sl][t] = FastllmCudaEventCreate();
            }
        }
        static const int sp5PfTiles = []() {
            const char *e = std::getenv("FASTLLM_QWEN4_SP5_PF_TILES");
            if (e && e[0] == '1') return 1;
            return 2;
        }();
        while (true) {
            tp.Barrier();
            const auto cmd = sp.cmd;
            if (cmd == ThreadTpState::SplitPlanePrefillSync::MOE_INT8_2TILE) {
                const int rows = sp.rows;
                const int layer = sp.layer;
                const int topk = sp.topk;
                const int sl = sp.activeSlot;
                const int width = this->embed_dim;
                auto &plan = targetMoePlans[layer];
                auto &moeWeights = *plan.weights;
                auto &moeBiass = *plan.bias;
                Data emptyShared;
                auto makeView = [&](Data &v, DataType dt, const std::vector<int> &dims, void *ptr) {
                    v.isFake = false;
                    v.cudaDataBorrowed = true;
                    v.multiDeviceData = false;
                    v.dataDevice = DataDevice::CUDA;
                    v.dataDeviceIds = {dev4};
                    v.dataType = dt;
                    v.UpdateUnitSize();
                    v.dims = dims;
                    const size_t total = size_t(dims[0]) * size_t(dims[1]);
                    v.strides = {size_t(dims[1]), 1};
                    v.expansionDims.clear();
                    v.expansionSize = total;
                    v.expansionBytes = total * size_t(v.unitSize) / size_t(std::max(1, v.unitSizeDiv));
                    v.cudaData = ptr;
                };
                if (sp5PfTiles == 1) {
                    for (int r = 0; r < 4; ++r) {
                        if (sp.evIn[sl][r]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evIn[sl][r]);
                        const int rStart = (rows * r) / 4;
                        const int rRows = (rows * (r + 1)) / 4 - rStart;
                        AssertInFastLLM(FastllmCudaSplitPlaneDequantGroup128(
                            sp.rank4InInt8[sl][r],
                            static_cast<uint16_t *>(sp.rank4InBuf) + size_t(rStart) * size_t(width),
                            rRows, width),
                            "Qwen4 Split-Plane 5-GPU Rank4 1-tile INT8 input dequant failed.");
                    }
                    for (int r = 0; r < 4; ++r) {
                        if (sp.evRoute[sl][r]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evRoute[sl][r]);
                    }
                    Data fullIn, fullOut, fullIdx, fullScore;
                    makeView(fullIn, DataType::FLOAT16, {rows, width}, sp.rank4InBuf);
                    makeView(fullOut, DataType::FLOAT16, {rows, width}, sp.rank4OutBuf);
                    makeView(fullIdx, DataType::INT32, {rows, topk}, sp.rank4IdxBuf[sl]);
                    makeView(fullScore, DataType::FLOAT32, {rows, topk}, sp.rank4ScoreBuf[sl]);
                    bool ran = FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(
                        fullIn, fullIdx, fullScore, emptyShared, fullOut,
                        moeWeights.data(), int(moeWeights.size()));
                    if (!ran) {
                        Data w1, w2, w3, tmpIn, tmpOut, routedFp32;
                        MergeMOE(fullIn, fullIdx, fullScore, moeWeights, moeBiass, w1, w2, w3,
                                 tmpIn, tmpOut, 1.0f, routedFp32, layer,
                                 MoeActivationPrecision::AllowQuantized);
                        if (routedFp32.dataType == DataType::FLOAT16) {
                            FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                fullOut.cudaData, routedFp32.cudaData, fullOut.GetBytes());
                        } else {
                            ToDataType(routedFp32, fullOut, DataType::FLOAT16);
                        }
                    }
                    FastllmCudaEventRecordCurrentThread(sp.evInConsumed[sl][0]);
                    FastllmCudaEventRecordCurrentThread(sp.evInConsumed[sl][1]);
                    for (int r = 0; r < 4; ++r) {
                        if (sp.inConsumedReady[sl] && sp.evOut[sl][r]) {
                            FastllmCudaCurrentThreadStreamWaitEvent(sp.evOut[sl][r]);
                        }
                        const int rStart = (rows * r) / 4;
                        const int rRows = (rows * (r + 1)) / 4 - rStart;
                        AssertInFastLLM(FastllmCudaSplitPlaneQuantGroup128(
                            static_cast<uint16_t *>(sp.rank4OutBuf) + size_t(rStart) * size_t(width),
                            sp.rank4OutInt8[sl][r], rRows, width),
                            "Qwen4 Split-Plane 5-GPU Rank4 1-tile INT8 output quant failed.");
                    }
                    FastllmCudaEventRecordCurrentThread(sp.evOutQuant[sl][0]);
                    FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutQuant[sl][0]);
                    for (int r = 0; r < 4; ++r) {
                        const int rStart = (rows * r) / 4;
                        const int rRows = (rows * (r + 1)) / 4 - rStart;
                        const size_t packedBytes = size_t(rRows) * size_t(width) +
                            size_t(rRows) * size_t(width / 128) * sizeof(uint16_t);
                        if (sp.outConsumedReady[sl][r] && sp.evOutConsumed[sl][r]) {
                            FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutConsumed[sl][r]);
                        }
                        AssertInFastLLM(FastllmCudaSplitPlaneMemcpyPeerAsync(
                            tp.devices[r], sp.quarterOutBuf[sl][r], dev4, sp.rank4OutInt8[sl][r],
                            packedBytes, sp.dmaOutStream),
                            "Qwen4 Split-Plane 5-GPU Rank4 1-tile INT8 output async peer copy failed.");
                        FastllmCudaEventRecord(sp.evOut[sl][r], sp.dmaOutStream);
                    }
                } else {
                    for (int t = 0; t < 2; ++t) {
                        const int r0 = 2 * t;
                        const int r1 = 2 * t + 1;
                        const int startA = (rows * r0) / 4;
                        const int startB = (rows * r1) / 4;
                        const int endB = (rows * (r1 + 1)) / 4;
                        const int rowsA = startB - startA;
                        const int rowsB = endB - startB;
                        const int tileRows = rowsA + rowsB;
                        if (sp.evIn[sl][r0]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evIn[sl][r0]);
                        if (sp.evIn[sl][r1]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evIn[sl][r1]);
                        uint16_t *inFp16Tile = static_cast<uint16_t *>(sp.rank4InBuf) + size_t(startA) * size_t(width);
                        uint16_t *outFp16Tile = static_cast<uint16_t *>(sp.rank4OutBuf) + size_t(startA) * size_t(width);
                        AssertInFastLLM(
                            FastllmCudaSplitPlaneDequantGroup128(sp.rank4InInt8[sl][r0], inFp16Tile, rowsA, width) &&
                            FastllmCudaSplitPlaneDequantGroup128(sp.rank4InInt8[sl][r1], inFp16Tile + size_t(rowsA) * size_t(width), rowsB, width),
                            "Qwen4 Split-Plane 5-GPU Rank4 INT8 input dequant failed.");
                        if (sp.evRoute[sl][r0]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evRoute[sl][r0]);
                        if (sp.evRoute[sl][r1]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evRoute[sl][r1]);
                        Data tileIn, tileOut, tileIdx, tileScore;
                        makeView(tileIn, DataType::FLOAT16, {tileRows, width}, inFp16Tile);
                        makeView(tileOut, DataType::FLOAT16, {tileRows, width}, outFp16Tile);
                        makeView(tileIdx, DataType::INT32, {tileRows, topk},
                                 static_cast<int32_t *>(sp.rank4IdxBuf[sl]) + size_t(startA) * size_t(topk));
                        makeView(tileScore, DataType::FLOAT32, {tileRows, topk},
                                 static_cast<float *>(sp.rank4ScoreBuf[sl]) + size_t(startA) * size_t(topk));
                        bool ran = FastllmCudaSm75Nvfp4TensorCoreMoeAddShared(
                            tileIn, tileIdx, tileScore, emptyShared, tileOut,
                            moeWeights.data(), int(moeWeights.size()));
                        if (!ran) {
                            Data w1, w2, w3, tmpIn, tmpOut, routedFp32;
                            MergeMOE(tileIn, tileIdx, tileScore, moeWeights, moeBiass, w1, w2, w3,
                                     tmpIn, tmpOut, 1.0f, routedFp32, layer,
                                     MoeActivationPrecision::AllowQuantized);
                            if (routedFp32.dataType == DataType::FLOAT16) {
                                FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                    tileOut.cudaData, routedFp32.cudaData, tileOut.GetBytes());
                            } else {
                                ToDataType(routedFp32, tileOut, DataType::FLOAT16);
                            }
                        }
                        FastllmCudaEventRecordCurrentThread(sp.evInConsumed[sl][t]);
                        if (sp.inConsumedReady[sl]) {
                            if (sp.evOut[sl][r0]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evOut[sl][r0]);
                            if (sp.evOut[sl][r1]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evOut[sl][r1]);
                        }
                        AssertInFastLLM(
                            FastllmCudaSplitPlaneQuantGroup128(outFp16Tile, sp.rank4OutInt8[sl][r0], rowsA, width) &&
                            FastllmCudaSplitPlaneQuantGroup128(outFp16Tile + size_t(rowsA) * size_t(width), sp.rank4OutInt8[sl][r1], rowsB, width),
                            "Qwen4 Split-Plane 5-GPU Rank4 INT8 output quant failed.");
                        FastllmCudaEventRecordCurrentThread(sp.evOutQuant[sl][t]);
                        FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutQuant[sl][t]);
                        for (int k = 0; k < 2; ++k) {
                            const int r = (k == 0) ? r0 : r1;
                            const int rRows = (k == 0) ? rowsA : rowsB;
                            const size_t packedBytes = size_t(rRows) * size_t(width) +
                                size_t(rRows) * size_t(width / 128) * sizeof(uint16_t);
                            if (sp.outConsumedReady[sl][r] && sp.evOutConsumed[sl][r]) {
                                FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutConsumed[sl][r]);
                            }
                            AssertInFastLLM(FastllmCudaSplitPlaneMemcpyPeerAsync(
                                tp.devices[r], sp.quarterOutBuf[sl][r], dev4, sp.rank4OutInt8[sl][r],
                                packedBytes, sp.dmaOutStream),
                                "Qwen4 Split-Plane 5-GPU Rank4 INT8 output async peer copy failed.");
                            FastllmCudaEventRecord(sp.evOut[sl][r], sp.dmaOutStream);
                        }
                    }
                }
                sp.inConsumedReady[sl] = true;
                tp.Barrier();
            } else if (cmd == ThreadTpState::SplitPlanePrefillSync::MOE) {
                const int sl = sp.activeSlot;
                for (int r = 0; r < 4; ++r) {
                    if (sp.evIn[sl][r]) FastllmCudaCurrentThreadStreamWaitEvent(sp.evIn[sl][r]);
                }
                const int rows = sp.rows;
                const int layer = sp.layer;
                const DataType inDt = static_cast<DataType>(sp.dataType);
                const size_t inElemBytes = (inDt == DataType::FLOAT32) ? 4 : 2;
                Data inView, outView;
                inView.isFake = false;
                inView.cudaDataBorrowed = true;
                inView.multiDeviceData = false;
                inView.dataDevice = DataDevice::CUDA;
                inView.dataDeviceIds = {dev4};
                inView.dataType = inDt;
                inView.UpdateUnitSize();
                inView.dims = {1, rows, this->embed_dim};
                inView.strides = {size_t(rows) * this->embed_dim, size_t(this->embed_dim), 1};
                inView.expansionDims.clear();
                inView.expansionSize = size_t(rows) * this->embed_dim;
                inView.expansionBytes = inView.expansionSize * inElemBytes;
                inView.cudaData = sp.rank4InBuf;

                outView.isFake = false;
                outView.cudaDataBorrowed = true;
                outView.multiDeviceData = false;
                outView.dataDevice = DataDevice::CUDA;
                outView.dataDeviceIds = {dev4};
                outView.dataType = DataType::FLOAT16;
                outView.UpdateUnitSize();
                outView.dims = {1, rows, this->embed_dim};
                outView.strides = {size_t(rows) * this->embed_dim, size_t(this->embed_dim), 1};
                outView.expansionDims.clear();
                outView.expansionSize = size_t(rows) * this->embed_dim;
                outView.expansionBytes = outView.expansionSize * sizeof(uint16_t);
                outView.cudaData = sp.rank4OutBuf;

                RunGpuMoE(targetMoePlans[layer], inView, outView, false, nullptr, nullptr, {}, nullptr);
                FastllmCudaEventRecordCurrentThread(sp.evInConsumed[sl][0]);
                FastllmCudaEventRecordCurrentThread(sp.evInConsumed[sl][1]);
                FastllmCudaEventRecordCurrentThread(sp.evOutQuant[sl][0]);
                FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutQuant[sl][0]);
                for (int r = 0; r < 4; ++r) {
                    const int rStart = (rows * r) / 4;
                    const int rEnd = (rows * (r + 1)) / 4;
                    const int rRows = rEnd - rStart;
                    if (sp.outConsumedReady[sl][r] && sp.evOutConsumed[sl][r]) {
                        FastllmCudaStreamWaitEvent(sp.dmaOutStream, sp.evOutConsumed[sl][r]);
                    }
                    if (rRows > 0) {
                        const size_t offB = size_t(rStart) * this->embed_dim * sizeof(uint16_t);
                        const size_t cntB = size_t(rRows) * this->embed_dim * sizeof(uint16_t);
                        AssertInFastLLM(FastllmCudaSplitPlaneMemcpyPeerAsync(
                            tp.devices[r], sp.quarterOutBuf[sl][r],
                            dev4, static_cast<const uint8_t *>(outView.cudaData) + offB,
                            cntB, sp.dmaOutStream),
                            "Qwen4 Split-Plane 5-GPU prefill MoE output async peer copy failed.");
                    }
                    FastllmCudaEventRecord(sp.evOut[sl][r], sp.dmaOutStream);
                }
                sp.inConsumedReady[sl] = true;
                tp.Barrier();
            } else if (cmd == ThreadTpState::SplitPlanePrefillSync::LM_HEAD) {
                if (sp.evFinalIn) FastllmCudaCurrentThreadStreamWaitEvent(sp.evFinalIn);
                const int fRows = sp.finalRows;
                const DataType fDt = static_cast<DataType>(sp.finalDataType);
                const size_t fElemBytes = (fDt == DataType::FLOAT32) ? 4 : 2;
                Data lastHidden, logits;
                lastHidden.isFake = false;
                lastHidden.cudaDataBorrowed = true;
                lastHidden.multiDeviceData = false;
                lastHidden.dataDevice = DataDevice::CUDA;
                lastHidden.dataDeviceIds = {dev4};
                lastHidden.dataType = fDt;
                lastHidden.UpdateUnitSize();
                lastHidden.dims = {1, fRows, this->embed_dim};
                lastHidden.strides = {size_t(fRows) * this->embed_dim, size_t(this->embed_dim), 1};
                lastHidden.expansionDims.clear();
                lastHidden.expansionSize = size_t(fRows) * this->embed_dim;
                lastHidden.expansionBytes = lastHidden.expansionSize * fElemBytes;
                lastHidden.cudaData = sp.rank4FinalInBuf;

                ProjectTargetLogits(lastHidden, logits, sp.verifying);
                ToDataType(logits, DataType::FLOAT32);
                int tpToken = 0;
                tp.TrySampleLogits(4, logits, generationConfig, sp.finalCacheLen, tpToken, allVerificationTokens);
                return {tpToken};
            } else {
                return {0};
            }
        }
#else
        (void)inputIds; (void)generationConfig; (void)allVerificationTokens; (void)decodeEquivalentGdn;
        return {0};
#endif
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
        if (IsSplitPlane5Rank4()) {
            return ForwardGpuRank4(inputIds, generationConfig, allVerificationTokens, decodeEquivalentGdn);
        }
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
