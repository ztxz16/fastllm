#include "qwen4_exp_execution.h"
#include "utils.h"
#include "qwen4_exp_tp.h"
extern void FastllmCudaFireQwen4MidHalfHook();
#if defined(USE_CUDA) && !defined(USE_ROCM)
bool FastllmCudaQwen4GdnPackedProj(
        const void *inputHalf,
        const fastllm::Data &qkvWeight, const fastllm::Data &zWeight,
        const fastllm::Data &betaWeight, const fastllm::Data &alphaWeight,
        void *packedOutHalf, int rows, int width);
bool FastllmCudaCausalDepthwiseConv1DPrefillHalfStrided(
        const void *inputHalf, int inRowStride,
        const fastllm::Data &weight, fastllm::Data &state, fastllm::Data &output,
        int sequence, int channels, bool initializeState);
bool FastllmCudaGatedDeltaRuleSequenceHalfStrided(
        const fastllm::Data &qkv, const void *alphaHalf, const void *betaHalf, int gateRowStride,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, float recurrentEps);
bool FastllmCudaQwen4GdnOutputGateExactHalfStridedInPlace(
        void *coreHalfInOut, const fastllm::Data &normWeight,
        const void *zHalfBase, int zRowStride,
        int sequence, int valueHeads, float eps);
#endif
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "models/qwen4_paged_cache.h"
#endif
#include <cmath>

namespace fastllm {
    namespace {
        constexpr int kGdnChunkSize = 64;
#ifdef USE_CUDA
        qwen4::GdnProjectionPass GdnProjectionPass() {
            if (!qwen4MtpDecodeEquivalentTarget) return qwen4::GdnProjectionPass::Forward;
            return qwen4IndependentDecode ? qwen4::GdnProjectionPass::IndependentDecode
                                          : qwen4::GdnProjectionPass::Verify;
        }
#endif
    }

    bool Qwen4ExpModel::GdnOutputUsesTiledLayout(const Data &projection) const {
        const auto architecture = weight.dicts.find("gguf_architecture");
        return architecture != weight.dicts.end() && architecture->second == "qwen4exp" &&
               projection.isGGUFData && projection.dataType == DataType::DATA_GGUF_FORMAT;
    }

    void Qwen4ExpModel::RunGdnOutputProjection(Data &input, Data &projection, Data &output) {
#ifdef USE_CUDA
        if (GdnProjectionPass() == qwen4::GdnProjectionPass::Verify &&
            qwen4::TryGdnVerifyLinear(input, projection, output)) return;
#endif
        if (GdnOutputUsesTiledLayout(projection)) {
            const std::vector<int> dims = input.dims;
            Data grouped, tiled;
            grouped.FakeFrom(input, 0);
            grouped.Resize(input.dims);
            grouped.Reshape({-1, num_k_heads, num_v_heads / num_k_heads, head_v_dim});
#ifdef USE_CUDA
            if (input.dataDevice == DataDevice::CUDA) {
                Qwen4CudaDeviceGuard deviceGuard(input.dataDeviceIds);
                const int device = input.dataDeviceIds.empty()
                    ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
                AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(tiled, input.dataType,
                        {grouped.dims[0], grouped.dims[2], grouped.dims[1], grouped.dims[3]}, device) &&
                    FastllmCudaPermuteTo(grouped, tiled, {0, 2, 1, 3}),
                    "Qwen4 GGUF GDN activation permutation failed.");
            } else
#endif
            {
                Permute(grouped, {0, 2, 1, 3}, tiled);
            }
            tiled.Reshape(dims);
            Linear(tiled, projection, Data(), output);
        } else {
            Linear(input, projection, Data(), output);
        }
    }

    void Qwen4ExpModel::ProjectLinearAttention(int layer, Data &input,
                                               LinearAttentionProjections &projections,
                                               const std::function<void()> &qkvReady,
                                               bool fuseGateActivations,
                                               bool *fusedGatesDone) {
        if (fusedGatesDone) *fusedGatesDone = false;
        const std::string linear = languagePrefix + "layers." + std::to_string(layer) + ".linear_attn.";
        auto &qkv = *projections.qkv;
        auto &z = *projections.z;
        auto &beta = *projections.beta;
        auto &alpha = *projections.alpha;
        Data &qkvWeight = this->weight[linear + "in_proj_qkv.weight"];
        Data &zWeight = this->weight[linear + "in_proj_z.weight"];
        Data &betaWeight = this->weight[linear + "in_proj_b.weight"];
        Data &alphaWeight = this->weight[linear + "in_proj_a.weight"];
#ifdef USE_CUDA
        Data *aLogPtr = nullptr, *dtBiasPtr = nullptr;
        if (fuseGateActivations && fusedGatesDone && input.dataDevice == DataDevice::CUDA && !input.dataDeviceIds.empty()) {
            Data &aLog = this->weight[linear + "A_log"];
            Data &dtBias = this->weight[linear + "dt_bias"];
            if (aLog.dataDevice != DataDevice::CUDA || aLog.dataDeviceIds != input.dataDeviceIds)
                aLog.ToDevice(DataDevice::CUDA, input.dataDeviceIds);
            if (dtBias.dataDevice != DataDevice::CUDA || dtBias.dataDeviceIds != input.dataDeviceIds)
                dtBias.ToDevice(DataDevice::CUDA, input.dataDeviceIds);
            aLogPtr = &aLog;
            dtBiasPtr = &dtBias;
        }
        qwen4::ProjectGdn(input, qkvWeight, zWeight, betaWeight, alphaWeight, qkv, z, beta, alpha,
                          GdnProjectionPass(), threadTpRank < 0 && !threadTpState, qkvReady,
                          aLogPtr, dtBiasPtr, fusedGatesDone);
#else
        Linear(input, qkvWeight, Data(), qkv);
        if (qkvReady) qkvReady();
        Linear(input, betaWeight, Data(), beta);
        Linear(input, alphaWeight, Data(), alpha);
        Linear(input, zWeight, Data(), z);
#endif
    }

    void Qwen4ExpModel::ConvolveLinearAttention(int layer, Data &qkv, Data &pastConv,
            LinearAttentionConvolution &convolution, Data *convInputCapture) {
        const std::string linear = languagePrefix + "layers." + std::to_string(layer) + ".linear_attn.";
        const int batch = qkv.dims[0], sequence = qkv.dims[1];
        const bool fusedDecode = sequence == 1;
        // Speculative target verification evaluates only a handful of new
        // tokens.  Advance the recurrent GDN with the exact decode operation
        // for each row so accepted logits are bit-equivalent to ordinary
        // one-token decoding instead of switching to the chunk-prefill
        // numerical path.
        const bool sequentialMtpDecode =
            sequence > 1 && sequence <= 9 &&
            qwen4MtpDecodeEquivalentTarget;
        bool mixedGdnPrefill = false;
        bool sequentialGdn = sequentialMtpDecode;
#ifdef USE_CUDA
        if (!fusedDecode && !sequentialMtpDecode) {
            const auto path = qwen4::SelectGdnPrefill(qkv, head_k_dim, head_v_dim, kGdnChunkSize);
            mixedGdnPrefill = path == qwen4::GdnPrefill::MixedChunk;
            sequentialGdn = path == qwen4::GdnPrefill::Recurrent;
        }
#endif
        // The sequence convolution and prefix commit both widen projected samples
        // on load. Keep verifier captures in the original projection dtype.
        const bool nativePrefillInput = qkv.dataDevice == CUDA && !convInputCapture &&
            (qkv.dataType == FLOAT16 || qkv.dataType == BFLOAT16);
        if (!fusedDecode && !mixedGdnPrefill && !sequentialMtpDecode && !nativePrefillInput)
            ToDataType(qkv, DataType::FLOAT32);

        qkv.Reshape({batch, sequence, -1});
#ifdef USE_CUDA
        if (FastllmCudaGraphIsCapturingFast() && FastllmCudaGetThreadError()) {
            return;
        }
#endif
        if (convInputCapture && convInputCapture != &qkv) convInputCapture->CopyFrom(qkv);
        pastConv.isKVCache = true;
        pastConv.isLinearAttention = true;
        if (pastConv.dims.empty() && pastConv.dataType != DataType::FLOAT32) {
            pastConv.dataType = DataType::FLOAT32;
            pastConv.UpdateUnitSize();
        }
        if (GetKVCacheInCPU()) {
            pastConv.lockInCPU = true;
        }

        Data &currentConvolved = convolution.values;
        Qwen4PrefillTemporaries({&currentConvolved});
        if (fusedDecode) {
            PermuteSelf(qkv, {0, 2, 1});
            fastllm::CausalDepthwiseConv1DDecode(
                qkv, this->weight[linear + "conv1d.weight"],
                pastConv, this->linearConvKernel, true, currentConvolved);
        } else {
            bool halfSeqGdn = false;
#ifdef USE_CUDA
            halfSeqGdn = sequentialGdn && !mixedGdnPrefill && !sequentialMtpDecode && !convInputCapture &&
                batch == 1 && sequence >= 128 &&
                this->head_k_dim == 128 && this->head_v_dim == 128 &&
                qkv.dataDevice == DataDevice::CUDA && qkv.dataType == DataType::FLOAT16 &&
                !FastllmCudaGraphIsCapturingFast() && qwen4::SupportsGdnConvPrefill();
#endif
            fastllm::CausalDepthwiseConv1DPrefill(
                qkv, this->weight[linear + "conv1d.weight"],
                pastConv, this->linearConvKernel, true, currentConvolved,
                (mixedGdnPrefill || halfSeqGdn)
                    ? DataType::FLOAT16 : DataType::FLOAT32);
        }
        pastConv.expansionDims = pastConv.dims;

#ifdef USE_CUDA
        if (Qwen4ReusePrefillWorkspace(sequence) && !convInputCapture)
            ReleasePrefillTemporary(qkv);
#endif

        convolution.mixedPrefill = mixedGdnPrefill;
        convolution.sequential = sequentialGdn;
    }

    void Qwen4ExpModel::RunLinearAttention(int layer, const Data &input, Data &pastConv,
            Data &pastRecurrent, Data &output, TargetVerificationCapture *capture, bool saveRecurrentState,
            const LinearAttentionProjections *projections, Data *outputProjectionInput) {
        Data *convInputCapture = capture ? &capture->linearConvInputs[layer] : nullptr;
        Data *alphaCapture = capture ? &capture->linearAlphas[layer] : nullptr;
        Data *betaCapture = capture ? &capture->linearBetas[layer] : nullptr;
        Data *recurrentUpdates = capture ? &capture->linearUpdates[layer] : nullptr;
        Data *recurrentStateOutput = capture && saveRecurrentState && capture->runtimeCheckpoint &&
            layer < int(capture->runtimeCheckpoint->linearSecond.size())
            ? &capture->runtimeCheckpoint->linearSecond[layer] : nullptr;
        const std::string linear = languagePrefix + "layers." +
            std::to_string(layer) + ".linear_attn.";
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        static const bool subProf = std::getenv("FASTLLM_QWEN4_SUB_PROFILE") != nullptr;
        const bool doSub = subProf && (threadTpRank <= 0) && sequence >= 512;
        auto subNow = [&]() {
            if (doSub) ForceDeviceSync();
            return std::chrono::steady_clock::now();
        };
        auto subMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        static double sGdnProj = 0, sGdnSeq = 0, sGdnGate = 0, sGdnOut = 0, sGdnAr = 0;
        static int sGdnLayers = 0;
        const auto gT0 = subNow();

        if (convInputCapture != nullptr) {
            AssertInFastLLM(
                qwen4MtpDecodeEquivalentTarget && sequence <= 9,
                "Qwen4-Exp can capture GDN replay inputs only during MTP verification.");
        }
        if (recurrentStateOutput != nullptr) {
            AssertInFastLLM(
                qwen4MtpDecodeEquivalentTarget && sequence > 1 &&
                sequence <= 9,
                "Qwen4-Exp can use out-of-place GDN state only for batched MTP verification.");
        }

        if (recurrentUpdates) recurrentUpdates->Resize({0});

        Data typedInput;
        Qwen4PrefillTemporaries({&typedInput});
        if (!projections) Qwen4AttentionInput(input, typedInput, this->dataType);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        static const bool enablePackedGdn = []() {
            const char *e = std::getenv("FASTLLM_QWEN4_GDN_PACKED_PROJ");
            return !(e && e[0] == '0');
        }();
        if (enablePackedGdn && !projections && !capture && !outputProjectionInput &&
            batch == 1 && sequence >= 128 &&
            !FastllmCudaGraphIsCapturingFast() && !qwen4MtpDecodeEquivalentTarget && !GetKVCacheInCPU() &&
            FastllmCudaRuntimeArch() == 75 && this->dataType == DataType::FLOAT16 &&
            this->head_k_dim == 128 && this->head_v_dim == 128 && this->linearConvKernel == 4 &&
            this->num_k_heads > 0 && this->num_v_heads == 2 * this->num_k_heads &&
            typedInput.dataDevice == DataDevice::CUDA && typedInput.dataType == DataType::FLOAT16 &&
            typedInput.cudaData != nullptr && !typedInput.multiDeviceData &&
            !typedInput.dataDeviceIds.empty()) {
            Data &qkvW = this->weight[linear + "in_proj_qkv.weight"];
            Data &zW = this->weight[linear + "in_proj_z.weight"];
            Data &bW = this->weight[linear + "in_proj_b.weight"];
            Data &aW = this->weight[linear + "in_proj_a.weight"];
            Data &convW = this->weight[linear + "conv1d.weight"];
            Data &aLogW = this->weight[linear + "A_log"];
            Data &dtBiasW = this->weight[linear + "dt_bias"];
            Data &normW = this->weight[linear + "norm.weight"];
            const int qkvCols = (2 * this->num_k_heads + this->num_v_heads) * 128;
            const int zCols = this->num_v_heads * 128;
            const int bCols = this->num_v_heads;
            const int aCols = this->num_v_heads;
            const int totalCols = qkvCols + zCols + bCols + aCols;
            const int inW = typedInput.dims.back();
            if (qkvW.dims == std::vector<int>({qkvCols, inW}) &&
                zW.dims == std::vector<int>({zCols, inW}) &&
                bW.dims == std::vector<int>({bCols, inW}) &&
                aW.dims == std::vector<int>({aCols, inW}) &&
                qkvW.dataType == DataType::FP8_E4M3_BLOCK_128 &&
                zW.dataType == DataType::FP8_E4M3_BLOCK_128 &&
                bW.dataType == DataType::FLOAT16 && aW.dataType == DataType::FLOAT16 &&
                convW.dataDevice == DataDevice::CUDA && aLogW.dataDevice == DataDevice::CUDA &&
                dtBiasW.dataDevice == DataDevice::CUDA && normW.dataDevice == DataDevice::CUDA) {
                Qwen4CudaDeviceGuard guard(typedInput.dataDeviceIds);
                const int dev = typedInput.dataDeviceIds.front();
                Data packed, convOut, core;
                Qwen4PrefillTemporaries({&packed, &convOut, &core});
                if (qwen4::PrepareOutput(packed, DataType::FLOAT16, {1, sequence, totalCols}, dev) &&
                    FastllmCudaQwen4GdnPackedProj(typedInput.cudaData, qkvW, zW, bW, aW, packed.cudaData, sequence, inW)) {
                    ReleasePrefillTemporary(typedInput);
                    pastConv.isKVCache = true;
                    pastConv.isLinearAttention = true;
                    bool initConvState = false;
                    if (pastConv.dims.empty()) {
                        pastConv.dataType = DataType::FLOAT32;
                        pastConv.UpdateUnitSize();
                        pastConv.Resize({1, qkvCols, 4});
                        pastConv.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                        pastConv.Allocate(false);
                        initConvState = true;
                    } else if (pastConv.dataDevice != DataDevice::CUDA || pastConv.dataDeviceIds != std::vector<int>{dev}) {
                        pastConv.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                    }
                    AssertInFastLLM(qwen4::PrepareOutput(convOut, DataType::FLOAT16, {1, sequence, qkvCols}, dev) &&
                        FastllmCudaCausalDepthwiseConv1DPrefillHalfStrided(
                            packed.cudaData, totalCols, convW, pastConv, convOut, sequence, qkvCols, initConvState),
                        "Qwen4 packed GDN strided conv1d failed.");
                    pastConv.expansionDims = pastConv.dims;
                    const auto gT1 = subNow();
                    if (sequence >= 1024) FastllmCudaFireQwen4MidHalfHook();
                    pastRecurrent.isKVCache = true;
                    pastRecurrent.isLinearAttention = true;
                    if (pastRecurrent.dims.empty()) {
                        pastRecurrent.dataType = DataType::FLOAT32;
                        pastRecurrent.UpdateUnitSize();
                        pastRecurrent.Resize({1, this->num_v_heads, this->head_k_dim, this->head_v_dim});
                        pastRecurrent.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                        pastRecurrent.Allocate(0.0f);
                    } else if (pastRecurrent.dataDevice != DataDevice::CUDA || pastRecurrent.dataDeviceIds != std::vector<int>{dev}) {
                        pastRecurrent.ToDevice(DataDevice::CUDA, std::vector<int>{dev});
                    }
                    const uint16_t *packedBase = static_cast<const uint16_t *>(packed.cudaData);
                    AssertInFastLLM(qwen4::PrepareOutput(core, DataType::FLOAT16, {1, sequence, zCols}, dev) &&
                        FastllmCudaGatedDeltaRuleSequenceHalfStrided(
                            convOut, packedBase + qkvCols + zCols + bCols, packedBase + qkvCols + zCols, totalCols,
                            aLogW, dtBiasW, pastRecurrent, core, this->num_k_heads, this->num_v_heads, 1e-6f),
                        "Qwen4 packed GDN strided recurrence failed.");
                    const auto gT2 = subNow();
                    ReleasePrefillTemporary(convOut);
                    AssertInFastLLM(FastllmCudaQwen4GdnOutputGateExactHalfStridedInPlace(
                            core.cudaData, normW, packedBase + qkvCols, totalCols,
                            sequence, this->num_v_heads, this->rms_norm_eps),
                        "Qwen4 packed GDN in-place output gate failed.");
                    ReleasePrefillTemporary(packed);
                    const auto gT3 = subNow();
                    RunGdnOutputProjection(core, this->weight[linear + "out_proj.weight"], output);
                    const auto gT4 = subNow();
                    ThreadTpAllReduce(output);
                    if (doSub) {
                        const auto gT5 = subNow();
                        sGdnProj += subMs(gT0, gT1);
                        sGdnSeq += subMs(gT1, gT2);
                        sGdnGate += subMs(gT2, gT3);
                        sGdnOut += subMs(gT3, gT4);
                        sGdnAr += subMs(gT4, gT5);
                        sGdnLayers++;
                        if (sGdnLayers == 30) {
                            printf("[SubProf-GDN30] tok=%d proj+conv=%.1f seq=%.1f gate=%.1f outProj=%.1f allreduce=%.1f sum=%.1fms\n",
                                   sequence, sGdnProj, sGdnSeq, sGdnGate, sGdnOut, sGdnAr,
                                   sGdnProj + sGdnSeq + sGdnGate + sGdnOut + sGdnAr);
                            fflush(stdout);
                            sGdnProj = sGdnSeq = sGdnGate = sGdnOut = sGdnAr = 0;
                            sGdnLayers = 0;
                        }
                    }
                    return;
                }
            }
        }
#endif
        const bool captureDirectQkv = !projections && convInputCapture != nullptr &&
            sequence > 1 && sequence <= 9 && qwen4MtpDecodeEquivalentTarget;
        Data localQkv, z, localBeta, localAlpha;
        Qwen4PrefillTemporaries({&localQkv, &z, &localBeta, &localAlpha});
        Data &qkv = captureDirectQkv ? *convInputCapture : localQkv;
        // The projection is FP16 but verifier replay consumes FP32. Keep
        // its capture destination separate so repeated graph warmup/capture
        // does not free and change the dtype of a persistent graph output.
        Data &beta = betaCapture == nullptr ? localBeta : *betaCapture;
        Data &alpha = alphaCapture == nullptr ? localAlpha : *alphaCapture;
        LinearAttentionConvolution localConvolution;
        LinearAttentionConvolution &convolution = projections && projections->convolution
            ? *projections->convolution : localConvolution;
        bool deferredFusedConvPostConv = false;
#ifdef USE_CUDA
        const bool canDeferFusedConvPostConv =
            !projections && !convInputCapture &&
            !FastllmCudaGraphIsCapturingFast() && !qwen4MtpDecodeEquivalentTarget &&
            !GetKVCacheInCPU() && sequence >= kGdnChunkSize &&
            this->head_k_dim == 128 && this->head_v_dim == 128 &&
            this->linearConvKernel == 4 &&
            this->num_k_heads > 0 && this->num_v_heads >= this->num_k_heads &&
            (this->num_v_heads % this->num_k_heads) == 0;
#else
        const bool canDeferFusedConvPostConv = false;
#endif
        bool fusedGateActivationsDone = false;
        if (projections) {
            z.CopyFrom(*projections->z);
            beta.CopyFrom(*projections->beta); alpha.CopyFrom(*projections->alpha);
            if (!projections->convolution) {
                qkv.CopyFrom(*projections->qkv);
                ConvolveLinearAttention(layer, qkv, pastConv, convolution, convInputCapture);
            }
        } else {
            const bool canFuseGateActivations =
                canDeferFusedConvPostConv && !capture && !recurrentUpdates && !alphaCapture && !betaCapture &&
                batch == 1 && dataType == DataType::FLOAT16 &&
                typedInput.dataDevice == DataDevice::CUDA &&
                num_k_heads == 16 && num_v_heads == 32 && head_k_dim == 128 && head_v_dim == 128 &&
                sequence >= kGdnChunkSize;
            LinearAttentionProjections prepared{&qkv, &z, &beta, &alpha};
            ProjectLinearAttention(layer, typedInput, prepared, [&] {
#ifdef USE_CUDA
                const bool useResident = !capture && !recurrentUpdates && batch == 1 &&
                    qwen4::CanFuseGdnPrefill(qkv, dataType, {num_k_heads, num_v_heads, head_k_dim, head_v_dim}, sequence);
                if (canDeferFusedConvPostConv &&
                    qkv.dataDevice == DataDevice::CUDA &&
                    (useResident ||
                     (qkv.dataType == DataType::FLOAT16 &&
                      qwen4::SelectGdnPrefill(qkv, head_k_dim, head_v_dim, kGdnChunkSize) ==
                          qwen4::GdnPrefill::MixedChunk))) {
                    qkv.Reshape({batch, sequence, -1});
                    pastConv.isKVCache = true;
                    pastConv.isLinearAttention = true;
                    if (pastConv.dims.empty() && pastConv.dataType != DataType::FLOAT32) {
                        pastConv.dataType = DataType::FLOAT32;
                        pastConv.UpdateUnitSize();
                    }
                    convolution.mixedPrefill = true;
                    convolution.sequential = false;
                    deferredFusedConvPostConv = true;
                    return;
                }
#endif
                ConvolveLinearAttention(layer, qkv, pastConv, convolution, convInputCapture);
            }, canFuseGateActivations, &fusedGateActivationsDone);
        }
#ifdef USE_CUDA
        const bool trimPrefill = prefillReservation && executionMode == ExecutionMode::Gpu && batch == 1 &&
            sequence >= kGdnChunkSize && input.dataDevice == CUDA && !capture && !projections &&
            !FastllmCudaGraphIsCapturingFast();
        if (trimPrefill) {
            ReleasePrefillTemporary(typedInput);
            if (!deferredFusedConvPostConv) ReleasePrefillTemporary(localQkv);
        }
#endif
        const bool fusedDecode = sequence == 1;
        const bool sequentialGdn = convolution.sequential;
        const bool mixedGdnPrefill = convolution.mixedPrefill;
        Data &currentConvolved = convolution.values;
#ifdef USE_CUDA
        if (FastllmCudaGraphIsCapturingFast() && FastllmCudaGetThreadError()) return;
#endif
        pastRecurrent.isKVCache = true;
        pastRecurrent.isLinearAttention = true;
        if (pastRecurrent.dims.empty() && pastRecurrent.dataType != FLOAT32) {
            pastRecurrent.dataType = FLOAT32;
            pastRecurrent.UpdateUnitSize();
        }
        if (GetKVCacheInCPU()) pastRecurrent.lockInCPU = true;

        const DataDevice activeConvDevice =
            deferredFusedConvPostConv ? qkv.dataDevice : currentConvolved.dataDevice;
        const std::vector<int> &activeConvDeviceIds =
            deferredFusedConvPostConv ? qkv.dataDeviceIds : currentConvolved.dataDeviceIds;

        if (pastRecurrent.dims.empty()) {
            pastRecurrent.Resize({batch, this->num_v_heads,
                                  this->head_k_dim, this->head_v_dim});
            pastRecurrent.ToDevice(activeConvDevice, activeConvDeviceIds);
            pastRecurrent.Allocate(0.0f);
        }

        // Decode is dominated by the many small Q/K normalization, head
        // repeat, recurrent-state and output-gate launches.  Keep the state in
        // float32 as required by the checkpoint. Single-token FP16 decode
        // also fuses the output norm/gate and its optional GGUF head layout,
        // retaining the established rounding boundaries.
        if (fusedDecode || sequentialGdn) {
            const auto gT1 = subNow();
#ifdef USE_CUDA
            // Wave 2b: Fire Zero-Bubble Mid-Block HC(h)+AG(h) hook right after conv1d so AG(h) overlaps GDN seq+out_proj!
            if (!fusedDecode && sequentialGdn && sequence >= 1024) {
                FastllmCudaFireQwen4MidHalfHook();
            }
            const qwen4::GdnHeads heads{num_k_heads, num_v_heads, head_k_dim, head_v_dim};
            if (fusedDecode) {
                Data gated;
                Data &projection = weight[linear + "out_proj.weight"];
                if (qwen4::TryDecodeGdn(currentConvolved, alpha, beta, weight[linear + "A_log"],
                        weight[linear + "dt_bias"], weight[linear + "norm.weight"], z, pastRecurrent, heads,
                        dataType, rms_norm_eps, !outputProjectionInput && GdnOutputUsesTiledLayout(projection), gated)) {
                    Qwen4CudaDeviceGuard guard(gated.dataDeviceIds);
                    if (outputProjectionInput) outputProjectionInput->CopyFrom(gated);
                    else {
                        Linear(gated, projection, Data(), output);
                        ThreadTpAllReduce(output);
                    }
                    return;
                }
            }
#endif
            Data core;
            Qwen4PrefillTemporaries({&core});
            if (fusedDecode) {
                fastllm::GatedDeltaRuleDecode(
                    currentConvolved, alpha, beta,
                    this->weight[linear + "A_log"],
                    this->weight[linear + "dt_bias"],
                    pastRecurrent, this->num_k_heads,
                    this->num_v_heads, this->head_k_dim,
                    this->head_v_dim, 1e-6f / this->head_k_dim, core);
            } else {
                bool capturedUpdates = false;
#ifdef USE_CUDA
                if (recurrentUpdates && recurrentStateOutput) {
                    capturedUpdates = qwen4::TryCaptureGdn(currentConvolved, alpha, beta, weight[linear + "A_log"],
                        weight[linear + "dt_bias"], pastRecurrent, *recurrentStateOutput, heads, core, *recurrentUpdates);
                }
#endif
                if (!capturedUpdates) fastllm::GatedDeltaRuleSequence(
                    currentConvolved, alpha, beta,
                    this->weight[linear + "A_log"],
                    this->weight[linear + "dt_bias"],
                    pastRecurrent, this->num_k_heads,
                    this->num_v_heads, this->head_k_dim,
                    this->head_v_dim, 1e-6f / this->head_k_dim, core,
                    recurrentStateOutput);
            }
            const auto gT2 = subNow();
#ifdef USE_CUDA
            if ((trimPrefill || Qwen4ReusePrefillWorkspace(sequence)) && !convInputCapture) {
                ReleasePrefillTemporary(currentConvolved);
                ReleasePrefillTemporary(alpha);
                ReleasePrefillTemporary(beta);
            }
#endif
            core.Reshape({-1, this->head_v_dim});
            z.Reshape({-1, this->head_v_dim});
            Data gatedCore;
            Qwen4PrefillTemporaries({&gatedCore});
            Data *outputCore = &core;
#ifdef USE_CUDA
            if (qwen4::TryGdnOutputGate(core, z, weight[linear + "norm.weight"], dataType,
                                        rms_norm_eps, gatedCore)) outputCore = &gatedCore;
#endif
            if (outputCore == &core) {
                ToDataType(core, this->dataType);
                RMSNorm(core, this->weight[linear + "norm.weight"],
                        this->rms_norm_eps, core);
                SigmoidMulTo(core, z);
            }
#ifdef USE_CUDA
            if (trimPrefill) {
                if (outputCore != &core) ReleasePrefillTemporary(core);
                ReleasePrefillTemporary(z);
            }
#endif
            outputCore->Reshape({batch, sequence,
                                 this->num_v_heads * this->head_v_dim});
            if (outputProjectionInput) {
                outputProjectionInput->CopyFrom(*outputCore);
                return;
            }
            const auto gT3 = subNow();
            RunGdnOutputProjection(*outputCore,
                   this->weight[linear + "out_proj.weight"], output);
            const auto gT4 = subNow();
            ThreadTpAllReduce(output);
            if (doSub) {
                const auto gT5 = subNow();
                sGdnProj += subMs(gT0, gT1);
                sGdnSeq += subMs(gT1, gT2);
                sGdnGate += subMs(gT2, gT3);
                sGdnOut += subMs(gT3, gT4);
                sGdnAr += subMs(gT4, gT5);
                sGdnLayers++;
                if (sGdnLayers == 30) {
                    printf("[SubProf-GDN30] tok=%d proj+conv=%.1f seq=%.1f gate=%.1f outProj=%.1f allreduce=%.1f sum=%.1fms\n",
                           sequence, sGdnProj, sGdnSeq, sGdnGate, sGdnOut, sGdnAr,
                           sGdnProj + sGdnSeq + sGdnGate + sGdnOut + sGdnAr);
                    fflush(stdout);
                    sGdnProj = sGdnSeq = sGdnGate = sGdnOut = sGdnAr = 0;
                    sGdnLayers = 0;
                }
            }
            return;
        }

        // Keep BF16 GDN decay/beta in FP32 (matching modeling_qwen4_exp.py) to avoid
        // 7-bit BF16 log-decay quantization drift across chunk cumulative sums.
        const bool fp16MixedGates = mixedGdnPrefill && this->dataType == DataType::FLOAT16;
        if (fp16MixedGates) {
            ToDataType(beta, DataType::FLOAT16);
            ToDataType(alpha, DataType::FLOAT16);
        } else {
            ToDataType(beta, DataType::FLOAT32);
            ToDataType(alpha, DataType::FLOAT32);
        }

        const int keyDimension = this->num_k_heads * this->head_k_dim;
        const int valueDimension = this->num_v_heads * this->head_v_dim;
        const float inverseHead = 1.0f / std::sqrt((float)this->head_k_dim);
        Data decay;
        if (fusedGateActivationsDone) {
            decay.FakeFrom(alpha, 0);
            decay.Resize(alpha.dims);
        } else if (fp16MixedGates) {
            SigmoidMambaSoftplus(beta, alpha, this->weight[linear + "A_log"],
                                 this->weight[linear + "dt_bias"], decay);
        } else {
            Sigmoid(beta, beta);
            MambaSoftplus(alpha, this->weight[linear + "A_log"],
                          this->weight[linear + "dt_bias"], decay);
        }

        // Qwen3.5 and Qwen4 share this standard chunk-GDN operation.  CUDA
        // prefill keeps the projected activations in float16 and uses the
        // operation's layer-wide mixed path, while the checkpoint-required
        // recurrent state remains float32.  CPU and unsupported activation
        // types retain the float32 reference path.
        const int padding = (kGdnChunkSize - sequence % kGdnChunkSize) % kGdnChunkSize;
        Data query, key, value;
        Data normalizedQuery, normalizedKey;
        Data scaledQuery, paddedKey, paddedValue, paddedBeta, paddedDecay;
        Data keyBeta, valueBeta;
        Data *chunkKey = nullptr;
        Data *chunkDecay = nullptr;
        bool fusedPostConv = false;

        Data *invScale = &this->linearInvScaleData;
        if (activeConvDevice == DataDevice::CUDA && !activeConvDeviceIds.empty()) {
            const auto it = prefillLinearInvScales.find(activeConvDeviceIds.front());
            if (it != prefillLinearInvScales.end()) invScale = &it->second;
        }
        if (invScale->dataDevice != activeConvDevice ||
            invScale->dataDeviceIds != activeConvDeviceIds) {
            invScale->ToDevice(activeConvDevice, activeConvDeviceIds);
        }
#ifdef USE_CUDA
        if (deferredFusedConvPostConv) {
            Data &convWeight = this->weight[linear + "conv1d.weight"];
            if (convWeight.dataDevice != activeConvDevice ||
                convWeight.dataDeviceIds != activeConvDeviceIds) {
                convWeight.ToDevice(activeConvDevice, activeConvDeviceIds);
            }
            if (!capture && !recurrentUpdates && batch == 1 &&
                qwen4::CanFuseGdnPrefill(qkv, dataType, {num_k_heads, num_v_heads, head_k_dim, head_v_dim}, sequence)) {
                Data gated;
                Qwen4PrefillTemporaries({&gated});
                Data &affine = weight[linear + "norm.weight"];
                affine.ToDevice(activeConvDevice, activeConvDeviceIds);
                Data &projection = weight[linear + "out_proj.weight"];
                const bool tiledOutput = !outputProjectionInput && GdnOutputUsesTiledLayout(projection);
                bool fusedOutProjDone = false;
                if (qwen4::TryFusedGdnPrefill(qkv, convWeight, pastConv, decay, beta, z, affine,
                        pastRecurrent, gated, sequence, rms_norm_eps, tiledOutput,
                        outputProjectionInput ? nullptr : &projection, output, fusedOutProjDone)) {
                    pastConv.expansionDims = pastConv.dims;
                    if (trimPrefill) {
                        ReleasePrefillTemporary(localQkv);
                        ReleasePrefillTemporary(z);
                        ReleasePrefillTemporary(localBeta);
                        ReleasePrefillTemporary(localAlpha);
                    }
                    if (outputProjectionInput) {
                        outputProjectionInput->CopyFrom(gated);
                    } else {
                        if (!fusedOutProjDone) {
                            Linear(gated, projection, Data(), output);
                        }
                        ThreadTpAllReduce(output);
                    }
                    return;
                }
            }
            fusedPostConv = FastllmCudaQwen35GdnConvPostConvExactFloat16(
                qkv, convWeight, pastConv, *invScale, decay, beta,
                batch, sequence, this->num_k_heads, this->num_v_heads,
                this->head_k_dim, this->head_v_dim,
                1e-6f / this->head_k_dim, inverseHead,
                scaledQuery, paddedKey, paddedValue,
                paddedDecay, paddedBeta, keyBeta, valueBeta);
            if (fusedPostConv) {
                pastConv.expansionDims = pastConv.dims;
                if (Qwen4ReusePrefillWorkspace(sequence) && !convInputCapture) {
                    ReleasePrefillTemporary(qkv);
                }
            } else {
                ConvolveLinearAttention(layer, qkv, pastConv, convolution, convInputCapture);
                fusedPostConv = FastllmCudaTryTritonChunkGdnPostConv(
                    currentConvolved, *invScale,
                    decay, beta,
                    batch, sequence, this->num_k_heads, this->num_v_heads,
                    this->head_k_dim, this->head_v_dim,
                    1e-6f / this->head_k_dim, inverseHead,
                    normalizedQuery, normalizedKey,
                    scaledQuery, paddedKey, paddedValue,
                    paddedDecay, paddedBeta, keyBeta, valueBeta);
            }
        } else if (mixedGdnPrefill) {
            fusedPostConv = FastllmCudaTryTritonChunkGdnPostConv(
                currentConvolved, *invScale,
                decay, beta,
                batch, sequence, this->num_k_heads, this->num_v_heads,
                this->head_k_dim, this->head_v_dim,
                1e-6f / this->head_k_dim, inverseHead,
                normalizedQuery, normalizedKey,
                scaledQuery, paddedKey, paddedValue,
                paddedDecay, paddedBeta, keyBeta, valueBeta);
        }
#endif
        if (fusedPostConv) {
            chunkKey = &paddedKey;
            chunkDecay = &paddedDecay;
        } else {
            Split(currentConvolved, -1, 0, keyDimension, query);
            Split(currentConvolved, -1, keyDimension, 2 * keyDimension, key);
            Split(currentConvolved, -1, 2 * keyDimension,
                  2 * keyDimension + valueDimension, value);
            query.Reshape(
                {batch, sequence, this->num_k_heads, this->head_k_dim});
            key.Reshape(
                {batch, sequence, this->num_k_heads, this->head_k_dim});
            value.Reshape(
                {batch, sequence, this->num_v_heads, this->head_v_dim});

            const int repeat = this->num_v_heads / this->num_k_heads;
            if (repeat > 1) {
                Data expandedQuery, expandedKey;
                query.Reshape({batch, sequence, this->num_k_heads, 1,
                               this->head_k_dim});
                key.Reshape({batch, sequence, this->num_k_heads, 1,
                             this->head_k_dim});
                Repeat(query, 3, repeat, expandedQuery);
                Repeat(key, 3, repeat, expandedKey);
                expandedQuery.Reshape(
                    {batch, sequence, this->num_v_heads, this->head_k_dim});
                expandedKey.Reshape(
                    {batch, sequence, this->num_v_heads, this->head_k_dim});
                query.CopyFrom(expandedQuery);
                key.CopyFrom(expandedKey);
            }

            RMSNorm(query, *invScale, 1e-6f / this->head_k_dim, query);
            RMSNorm(key, *invScale, 1e-6f / this->head_k_dim, key);
            if (!mixedGdnPrefill) {
                ToDataType(query, DataType::FLOAT32);
                ToDataType(key, DataType::FLOAT32);
                ToDataType(value, DataType::FLOAT32);
                ToDataType(beta, DataType::FLOAT32);
                ToDataType(decay, DataType::FLOAT32);
            }

            PermuteSelf(query, {0, 2, 1, 3});
            PermuteSelf(key, {0, 2, 1, 3});
            PermuteSelf(value, {0, 2, 1, 3});
            PermuteSelf(beta, {0, 2, 1});
            PermuteSelf(decay, {0, 2, 1});

            Data *chunkBeta = nullptr;
            Data *chunkValue = nullptr;
            if (padding > 0) {
                Data paddedQuery;
                Pad(query, 2, padding, paddedQuery);
                Pad(key, 2, padding, paddedKey);
                Pad(value, 2, padding, paddedValue);
                Pad(beta, 2, padding, paddedBeta);
                Pad(decay, 2, padding, paddedDecay);
                Mul(paddedQuery, inverseHead, scaledQuery);
                chunkKey = &paddedKey;
                chunkValue = &paddedValue;
                chunkBeta = &paddedBeta;
                chunkDecay = &paddedDecay;
            } else {
                Mul(query, inverseHead, scaledQuery);
                chunkKey = &key;
                chunkValue = &value;
                chunkBeta = &beta;
                chunkDecay = &decay;
            }

            chunkBeta->Resize({chunkBeta->dims[0], chunkBeta->dims[1],
                               chunkBeta->dims[2], 1});
            Mul(*chunkKey, 1.0f, keyBeta);
            Mul(*chunkValue, 1.0f, valueBeta);
            MulTo(keyBeta, *chunkBeta);
            MulTo(valueBeta, *chunkBeta);
        }

        scaledQuery.Reshape({scaledQuery.dims[0], scaledQuery.dims[1], -1,
                             kGdnChunkSize, scaledQuery.dims.back()});
        chunkKey->Reshape({chunkKey->dims[0], chunkKey->dims[1], -1,
                           kGdnChunkSize, chunkKey->dims.back()});
        keyBeta.Reshape({keyBeta.dims[0], keyBeta.dims[1], -1,
                         kGdnChunkSize, keyBeta.dims.back()});
        valueBeta.Reshape({valueBeta.dims[0], valueBeta.dims[1], -1,
                           kGdnChunkSize, valueBeta.dims.back()});
        chunkDecay->Reshape({chunkDecay->dims[0], chunkDecay->dims[1], -1,
                             kGdnChunkSize});

        Data decayMask;
        Data attention, negativeKeyAttention;
        MatMulTransB(keyBeta, *chunkKey, negativeKeyAttention);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!qwen4::TryGdnDecayMask(*chunkDecay, negativeKeyAttention, decayMask, attention))
#endif
        {
            CumSumLastDim(*chunkDecay);
            MakeDecayMask(*chunkDecay, decayMask);
            Mul(negativeKeyAttention, -1.0f, attention);
            MulTo(attention, decayMask);
            CausalMask(attention, 0, 0.0f);
        }
        TransferAttn(attention);

        Data chunkValueOutput;
        MatMul(attention, valueBeta, chunkValueOutput);
        Data decayExp, keyCumDecay;
        Exp(*chunkDecay, decayExp);
        MulTo(keyBeta, decayExp);
        MatMul(attention, keyBeta, keyCumDecay);

        MatMulTransB(scaledQuery, *chunkKey, attention);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!qwen4::TryGdnQkMask(attention, decayMask))
#endif
        {
            MulTo(attention, decayMask);
            CausalMask(attention, 1, 0.0f);
        }

        Data allCore;
        ChunkGatedDeltaRulePrefill(scaledQuery, *chunkKey, chunkValueOutput,
                                   *chunkDecay, attention, keyCumDecay,
                                   pastRecurrent, allCore);
        allCore.Reshape({allCore.dims[0], allCore.dims[1], -1,
                         allCore.dims.back()});
        z.Reshape({batch, sequence, this->num_v_heads, this->head_v_dim});
        Data fusedCore;
        Data *gatedCore = &allCore;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (mixedGdnPrefill && this->dataType == FLOAT16 &&
            FastllmCudaQwen4TryGdnChunkOutput(allCore, z, this->weight[linear + "norm.weight"],
                fusedCore, this->rms_norm_eps)) {
            gatedCore = &fusedCore;
        } else
#endif
        {
            if (padding > 0) {
                Data unpaddedCore;
                Split(allCore, 2, 0, sequence, unpaddedCore);
                PermuteSelf(unpaddedCore, {0, 2, 1, 3});
                allCore.CopyFrom(unpaddedCore);
            } else {
                PermuteSelf(allCore, {0, 2, 1, 3});
            }

            ToDataType(allCore, this->dataType);
            allCore.Reshape({-1, this->head_v_dim});
            z.Reshape({-1, this->head_v_dim});
            RMSNorm(allCore, this->weight[linear + "norm.weight"],
                    this->rms_norm_eps, allCore);
            // Qwen4-Exp's released checkpoint explicitly chooses a sigmoid output
            // gate; Qwen3-Next's default SiLU here would noticeably change logits.
            SigmoidMulTo(allCore, z);
        }
        gatedCore->Reshape({batch, sequence, valueDimension});
        if (outputProjectionInput) {
            outputProjectionInput->CopyFrom(*gatedCore);
            return;
        }
        RunGdnOutputProjection(*gatedCore, this->weight[linear + "out_proj.weight"], output);
        ThreadTpAllReduce(output);
    }

    void Qwen4ExpModel::RunBatchGdn(int layer, Data &input, const std::vector<AttentionBatchRow> &batch,
                                    bool independentDecode, Data &output,
                                    const void *indirectConvSpec, const void *indirectGdnSpec,
                                    Data *deferredOutProjInput) {
        const bool useIndirect = indirectConvSpec != nullptr && indirectGdnSpec != nullptr;
        if (batch.size() == 1 && !independentDecode && !useIndirect && !deferredOutProjInput) {
            const auto &row = batch[0];
            auto &kv = row.cache[layer];
            RunLinearAttention(layer, input, kv.first, kv.second, output, row.capture, row.length > 1);
            return;
        }
        const auto prefix = languagePrefix + "layers." + std::to_string(layer) + ".linear_attn.";
        Data typed, qkv, z, beta, alpha, convolvedRows, localCore;
        Data &core = deferredOutProjInput ? *deferredOutProjInput : localCore;
        Qwen4AttentionInput(input, typed, dataType);
        LinearAttentionProjections projections{&qkv, &z, &beta, &alpha};
        std::vector<LinearAttentionConvolution> convolutions(batch.size());
        bool batchedSeqConv = false;
#ifdef USE_CUDA
        bool canBatchSeq = !independentDecode && (batch.size() > 1 || useIndirect) && (useIndirect || batch.size() <= 32) &&
            !GetKVCacheInCPU() && qwen4MtpDecodeEquivalentTarget && linearConvKernel == 4 &&
            qwen4::CanBatchGdn(typed, head_k_dim, head_v_dim);
        if (canBatchSeq) {
            for (const auto &row : batch) {
                if (row.length <= 1 || row.length > 9 || !row.capture || !row.capture->runtimeCheckpoint ||
                    layer >= int(row.capture->runtimeCheckpoint->linearSecond.size()) ||
                    row.cache[layer].first.dims.empty() || row.cache[layer].second.dims.empty()) {
                    canBatchSeq = false;
                    break;
                }
            }
        }
        std::vector<qwen4::GdnSeqConvRow> convRows;
        if (canBatchSeq) {
            convRows.reserve(batch.size());
            for (const auto &row : batch) {
                convRows.push_back({&row.cache[layer].first, &row.capture->linearConvInputs[layer],
                                    row.start, row.length});
            }
        }
        auto useSequenceConvolution = [&] {
            for (size_t i = 0; i < batch.size(); ++i) {
                Qwen4BatchView(convolutions[i].values, convolvedRows, batch[i].start, batch[i].length);
                convolutions[i].sequential = true;
                convolutions[i].mixedPrefill = false;
            }
            batchedSeqConv = true;
        };
        const bool verifyConvolved = canBatchSeq && useIndirect &&
            qwen4::DecodeFusion::Current().gdnVerifyConvolved(batch.size(), typed.dims[1]);
        if (canBatchSeq && ((threadTpRank < 0 && !threadTpState) || verifyConvolved) &&
            qwen4::TryProjectGdnFusedConvSeq(typed, weight[prefix + "in_proj_qkv.weight"],
                weight[prefix + "in_proj_z.weight"], weight[prefix + "in_proj_b.weight"],
                weight[prefix + "in_proj_a.weight"], weight[prefix + "conv1d.weight"],
                convRows, convolvedRows, z, beta, alpha, linearConvKernel, indirectConvSpec)) {
            useSequenceConvolution();
        }
#if !defined(USE_ROCM)
        if (canBatchSeq && useIndirect && (!batchedSeqConv || verifyConvolved) &&
            qwen4::DecodeFusion::Current().gdnVerify(typed.dataType, dataType, threadTpRank < 0, batch.size(),
                num_k_heads, num_v_heads, head_k_dim, head_v_dim) &&
            std::all_of(batch.begin(), batch.end(), [](const auto &row) { return row.length <= 8; }) &&
            !GdnOutputUsesTiledLayout(weight[prefix + "out_proj.weight"])) {
            auto &outProjWeight = weight[prefix + "out_proj.weight"];
            if (!batchedSeqConv) ProjectLinearAttention(layer, typed, projections);
            const int gdnDev = typed.dataDeviceIds.empty() ? FastllmCudaGetDevice() : typed.dataDeviceIds.front();
            // On a decline, the normal sequence path reuses the convolved
            // rows so the history and rollback capture are updated only once.
            if (qwen4::TryFusedGdnVerify(
                    batchedSeqConv ? convolvedRows : qkv, z, beta, alpha,
                    weight[prefix + "conv1d.weight"],
                    weight[prefix + "A_log"],
                    weight[prefix + "dt_bias"],
                    weight[prefix + "norm.weight"],
                    indirectConvSpec, indirectGdnSpec, core,
                    num_k_heads, num_v_heads, 1e-6f, rms_norm_eps, gdnDev, int(batch.size()))) {
                if (deferredOutProjInput && qwen4::DecodeFusion::deferAttention(outProjWeight.dataType, &core)) {
                    return;
                }
                RunGdnOutputProjection(core, outProjWeight, output);
                ThreadTpAllReduce(output);
                return;
            }
        }
#endif
#endif
        auto convolve = [&] {
#ifdef USE_CUDA
            if (independentDecode && !GetKVCacheInCPU() && typed.dataDevice == CUDA) {
                std::vector<Data*> histories;
                histories.reserve(batch.size());
                for (const auto &row : batch) histories.push_back(&row.cache[layer].first);
                if (qwen4::TryBatchGdnConvolution(qkv, weight[prefix + "conv1d.weight"],
                                                  histories, linearConvKernel, convolvedRows,
                                                  indirectConvSpec)) {
                    for (size_t i = 0; i < batch.size(); ++i)
                        Qwen4BatchView(convolutions[i].values, convolvedRows, batch[i].start, 1);
                    return;
                }
            }
            if (canBatchSeq &&
                qwen4::TryBatchGdnSequenceConvolution(qkv, weight[prefix + "conv1d.weight"],
                    convRows, linearConvKernel, convolvedRows, indirectConvSpec)) {
                useSequenceConvolution();
                return;
            }
#endif
            for (size_t i = 0; i < batch.size(); ++i) {
                const auto &row = batch[i];
                Data view, scratch;
                Qwen4BatchView(view, qkv, row.start, row.length);
                Data *capture = row.capture ? &row.capture->linearConvInputs[layer] : nullptr;
                // Sequence convolution reads token-major rows directly; the request's
                // rollback capture can own them. One-token decode permutes its input.
                Data &input = capture && row.length > 1 ? *capture : scratch;
                input.CopyFrom(view);
                ConvolveLinearAttention(layer, input, row.cache[layer].first, convolutions[i], capture);
            }
        };
        if (!batchedSeqConv) ProjectLinearAttention(layer, typed, projections, convolve);
        bool batched = false;
        bool coreAlreadyTiled = false;
        auto &outProjWeight = weight[prefix + "out_proj.weight"];
#ifdef USE_CUDA
        if (independentDecode && qwen4::CanBatchGdn(typed, head_k_dim, head_v_dim)) {

            const bool wantTiled = GdnOutputUsesTiledLayout(outProjWeight);
            std::vector<qwen4::GdnDecodeRow> requests;
            requests.reserve(batch.size());
            for (size_t i = 0; i < batch.size(); ++i)
                requests.push_back({&convolutions[i].values, &batch[i].cache[layer].second});
            batched = qwen4::TryBatchGdnOutput(requests, alpha, beta, z, weight[prefix + "A_log"],
                weight[prefix + "dt_bias"], weight[prefix + "norm.weight"], num_k_heads, num_v_heads,
                head_v_dim, rms_norm_eps, core, indirectGdnSpec, wantTiled);
            coreAlreadyTiled = batched && wantTiled;
        } else if (batchedSeqConv) {
            std::vector<qwen4::GdnSeqCaptureRow> seqRows;
            seqRows.reserve(batch.size());
            for (const auto &row : batch) {
                seqRows.push_back({
                    &row.cache[layer].second,
                    &row.capture->runtimeCheckpoint->linearSecond[layer],
                    &row.capture->linearUpdates[layer],
                    &row.capture->linearAlphas[layer],
                    &row.capture->linearBetas[layer],
                    row.start, row.length
                });
            }
            const qwen4::GdnHeads heads{num_k_heads, num_v_heads, head_k_dim, head_v_dim};
            const bool wantTiled = GdnOutputUsesTiledLayout(outProjWeight);
            if (dataType == DataType::FLOAT16 &&
                qwen4::TryBatchGdnSequenceCaptureFusedGate(convolvedRows, alpha, beta,
                    weight[prefix + "A_log"], weight[prefix + "dt_bias"], z,
                    weight[prefix + "norm.weight"], seqRows, heads, rms_norm_eps,
                    core, wantTiled, indirectGdnSpec)) {
                batched = true;
                coreAlreadyTiled = wantTiled;
            }
            Data rawCore;
            if (!batched && qwen4::TryBatchGdnSequenceCapture(convolvedRows, alpha, beta, weight[prefix + "A_log"],
                    weight[prefix + "dt_bias"], seqRows, heads, rawCore, indirectGdnSpec)) {
                const auto coreDims = rawCore.dims;
                rawCore.Reshape({-1, head_v_dim});
                z.Reshape({-1, head_v_dim});
                if (qwen4::TryGdnOutputGate(rawCore, z, weight[prefix + "norm.weight"], dataType,
                        rms_norm_eps, core, wantTiled, num_k_heads, num_v_heads)) {
                    core.Reshape(coreDims);
                    batched = true;
                    coreAlreadyTiled = wantTiled;
                } else {
                    z.Reshape({1, coreDims[1], num_v_heads * head_v_dim});
                }
            }
        }
#endif
        if (!batched) {
            std::vector<Data> contexts(batch.size());
            std::vector<Data*> parts;
            parts.reserve(batch.size());
            for (size_t i = 0; i < batch.size(); ++i) {
                const auto &row = batch[i];
                Data part, q, gate, b, a, unused;
                Qwen4BatchView(part, input, row.start, row.length);
                Qwen4BatchView(q, qkv, row.start, row.length);
                Qwen4BatchView(gate, z, row.start, row.length);
                Qwen4BatchView(b, beta, row.start, row.length);
                Qwen4BatchView(a, alpha, row.start, row.length);
                LinearAttentionProjections sliced{&q, &gate, &b, &a, &convolutions[i]};
                auto &kv = row.cache[layer];
                RunLinearAttention(layer, part, kv.first, kv.second, unused, row.capture, row.length > 1,
                                   &sliced, &contexts[i]);
                parts.push_back(&contexts[i]);
            }
            Qwen4BatchPack(parts, core);
        }
#ifdef USE_CUDA
        if (deferredOutProjInput && !coreAlreadyTiled && qwen4::DecodeFusion::deferAttention(outProjWeight.dataType, &core))
            return;
#endif
        if (coreAlreadyTiled) {
            Linear(core, outProjWeight, Data(), output);
        } else {
            RunGdnOutputProjection(core, outProjWeight, output);
        }
        ThreadTpAllReduce(output);
    }
}
