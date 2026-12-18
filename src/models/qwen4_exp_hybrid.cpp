// Independent hybrid forward; tensor blocks and CUDA kernels remain shared.
#include "qwen4_exp_execution.h"
#include <optional>
#include "qwen_dflash_runtime.h"
#include "qwen4_exp_hybrid.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
#include "devices/cuda/host-nvfp4-graph.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/moe_decode_scheduler.h"
#endif
#include "qwen4_exp_tp.h"
#include "models/qwen4_paged_cache.h"
#include "executor.h"
#include "devices/disk/diskdevice.h"
#include "utils.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-moe-prefetch.h"
#endif
#endif
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif
#include "models/qwen4_kvmem.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
namespace fastllm {
    bool Qwen4ExpModel::IsStreamingHybridBackboneWeight(const std::string &name) const {
#ifdef USE_CUDA
        const auto format = weight.dicts.find("gguf_architecture");
        if (executionMode != ExecutionMode::Hybrid || threadTpRank >= 0 ||
            format == weight.dicts.end() || format->second != "qwen4exp" ||
            deviceMap.empty() || !Qwen4CudaOnlyDeviceMap(deviceMap))
            return false;
        // TP already streams these replicas; keep their original groups.
        if (threadTpState && StreamingThreadTpReplicaLayer(name) >= 0) return false;
        // Keep layout-dependent backbone tensors together until GGUF layout
        // restoration has consumed them. Host experts and the large disk PLE
        // table load afterwards; MTP retains its existing preparation path.
        return name == "lm_head.weight" ||
            (Qwen4StartsWith(name, languagePrefix) &&
             name.find(".mlp.experts.") == std::string::npos && !ngramWeights.count(name));
#else
        return false;
#endif
    }

    void Qwen4ExpModel::FinishHybridBackboneLoad() {
#ifdef USE_CUDA
        if (!loadingHybridBackbone) return;
        loadingHybridBackbone = false;
        // Readers and merge jobs have joined. Restore GDN rows before any
        // projection leaves the host, using the same one-time preparation as
        // OnModelWeightsLoaded. Norms and lookup tables keep their CPU owners.
        RestoreGgufWeights();
        std::vector<std::string> names;
        for (const auto &item : weight.weight)
            if (IsStreamingHybridBackboneWeight(item.first)) names.push_back(item.first);
        if (threadTpState) std::sort(names.begin(), names.end());
        for (const std::string &name : names) {
            Data &data = weight.weight.at(name);
            if (!data.isModelWeight ||
                data.isFake || data.isDiskWeight || data.dataDevice != DataDevice::CPU ||
                !data.cpuData || data.dims.size() != 2 ||
                weight.GetWeightType(name) != WeightType::LINEAR)
                continue;
            if (threadTpState) {
                Qwen4CudaDeviceGuard deviceGuard;
                StreamHybridThreadTpWeight(name, data);
                continue;
            }
            int layer = block_cnt - 1;
            const std::string prefix = languagePrefix + "layers.";
            if (Qwen4StartsWith(name, prefix)) {
                char *end = nullptr;
                const char *start = name.c_str() + prefix.size();
                const long parsed = std::strtol(start, &end, 10);
                if (end == start || *end != '.' || parsed < 0 || parsed >= block_cnt) continue;
                layer = int(parsed);
            }
            const std::string device = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            if (device != "cuda" && !Qwen4StartsWith(device, "cuda:")) continue;
            std::map<int, int> ratios;
            const auto devices = ParseDeviceIds(device, "cuda", ratios);
            if (devices.size() > 1) continue; // Legacy sharding still needs its host source.
            Qwen4CudaDeviceGuard deviceGuard;
            if (FastllmCudaGetWeightSlabBytes() == 0) data.directMemory = true;
            data.ToDevice(DataDevice::CUDA, devices);
        }
#if defined(__GLIBC__)
        // Return the completed group's source pages before loading host
        // experts, without adding allocator scans to the per-tensor path.
        malloc_trim(0);
#endif
#endif
    }

    void Qwen4ExpModel::RunHybridMoE(const MoEExecutionPlan &plan, const Data &input, Data &output,
                                     bool reduceOutput, PrefillStageContext *prefill,
                                     MoEPrepared *prepared,
                                     const std::function<void()> &sharedGraph, HybridMoeBatch *batchWorkspace) {
        const int deviceLayer = plan.deviceLayer;
        const std::string &mlp = plan.mlpPrefix;
        auto &moeWeights = *plan.weights;
        auto &moeBiass = *plan.bias;
        const int batch = input.dims[0];
        const int sequence = input.dims[1];
        Data flattened;
        flattened.FakeFrom(input, 0);
        flattened.Resize(input.dims);
        flattened.Reshape({batch * sequence, input.dims.back()});

        const bool residentTpDraft = threadTpRank >= 0 && threadTpOwner->mtpGpuExperts &&
            Qwen4StartsWith(mlp, "mtp.");
        const bool hostMoe = threadTpRank >= 0 && threadTpOwner->hybrid.hostMoeLayers[deviceLayer] &&
            !residentTpDraft;
        const bool ep2Hybrid = hostMoe && hybridEpWorld > 1;
        const bool runRoutedExperts = !hostMoe || threadTpRank == 0 || ep2Hybrid;
        const std::string moeDevice = SelectSpecialWeightDevice(
            mlp + "experts.0.gateup_proj.weight", deviceLayer);
#ifdef USE_NUMAS
        HostMoePlacementScope placement(moeDevice == "cpu");
#endif
        // GPU routing and the shared expert do not use the host worker pool.
        // Defer its guard until routed MoE; CPU and decode paths retain it.
        HybridMoePipelineGuard hostExperts(flattened, moeDevice,
            prefill ? prefill->hostExpertMutex : nullptr, prefill ? prefill->firstLayer : -1);
        Data routerLogits, localIndex, localScore, localShared;
        if (prepared) {
            prepared->result.Reset();
        }
        Data &expertIndex = prepared ? prepared->index : localIndex;
        Data &expertScore = prepared ? prepared->score : localScore;
        Data &sharedOutput = prepared ? prepared->result.sharedOutput : localShared;
        if (runRoutedExperts && !prepared) {
            Linear(flattened, this->weight[mlp + "gate.weight"], Data(), routerLogits);
        }
        // Expert selection is defined in float32 (and the generic
        // SelectExpert contract requires it). Keep only the narrow router
        // tensor in float32 while larger activations retain their dtype.
        if (runRoutedExperts && !prepared)
            ToDataType(routerLogits, DataType::FLOAT32);
        bool expertsSelected = prepared != nullptr;
        auto selectExperts = [&]() {
            if (!runRoutedExperts || expertsSelected)
                return;
            SelectMoEExperts(routerLogits, expertIndex, expertScore);
            expertsSelected = true;
        };
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        const bool sharedHostMoe = IsSharedHostMoeDevice(moeDevice);
        const bool hostPrefill =
            hostMoe && !ep2Hybrid && sharedHostMoe && batch * sequence >= kNumasMoeGpuPrefillMinRows;
        const std::vector<int> prefillDevices =
            prefill ? std::vector<int>{FastllmCudaGetDevice()} : std::vector<int>{};
        NumasMoeCudaAssistScope assistScope(
            prefill ? &prefillDevices : (hostPrefill ? &threadTpOwner->devices : nullptr));
        // Stage buffers remain distinct while CPU jobs share the same pool.
        // Unsupported/CPU-only paths simply keep the outer lock until return.
        if (runRoutedExperts && batch * sequence <= kNumasMoePrefetchMaxRows &&
            flattened.dataDevice == DataDevice::CUDA && sharedHostMoe &&
            !FastllmCudaMoeCacheRequested() && !FastllmCudaGraphIsCapturing()) {
            selectExperts();
            PrefetchNumasMoeDecodeInput(flattened, expertIndex, expertScore, deviceLayer);
        }
#endif
#ifdef USE_CUDA
        // Shared and routed experts consume the same normalized input and
        // router result but do not depend on one another. During CUDA graph
        // capture these markers let the generic MoE graph optimizer turn the
        // following serial region into two branches. They are no-ops for
        // eager, CPU and mixed-device execution.
        FastllmCudaGraphMarkParallelFork(deviceLayer);
#endif
        // Keep every shared-branch allocation alive through the routed
        // branch's join marker.  The graph optimizer may execute those two
        // branches concurrently, so allowing the capture memory pool to
        // recycle a shared intermediate into routed-MoE workspace would turn
        // an otherwise valid dependency rewrite into a data race.
        Data sharedGateUp, sharedHidden, sharedGate;
        auto runSharedExpert = [&](Data &sharedResult) {
            if (prepared) {
                sharedGraph();
                if (&sharedResult != &sharedOutput)
                    sharedResult.CopyFrom(sharedOutput);
                return;
            }
            RunSharedExpert(mlp, flattened, sharedGateUp, sharedHidden, sharedGate, sharedResult);
        };
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // A verifier can pack several independent requests into one routing
        // batch. Keep ordinary prompt chunks on the prefill path.
        const bool packedFp8 = (prepared || batchWorkspace) && FastllmCudaMoePackedFp8Candidate(moeWeights);
        const int epRows = packedFp8 ? FASTLLM_CUDA_MOE_FP8_EP_MAX_ROWS : FASTLLM_CUDA_MOE_CACHE_MAX_BATCH;
        // Hybrid experts produce FP32 for every verifier row. Borrow the
        // stable graph boundary for small batches as well as single decode;
        // unsupported backends retain the owning-result/copy fallback.
        auto runExpertParallel = [&](const auto &run) {
            Data borrowed;
            Data *target = &output;
            if (prepared && prepared->outputTarget &&
                batch * sequence <= epRows &&
                (prepared->outputTarget->cudaData == nullptr ||
                 prepared->outputTarget->dataType == DataType::FLOAT32) &&
                qwen4::PrepareOutput(*prepared->outputTarget, DataType::FLOAT32,
                                                         flattened.dims, FastllmCudaGetDevice())) {
                borrowed.FakeFrom(*prepared->outputTarget, 0);
                borrowed.Resize(flattened.dims);
                target = &borrowed;
            }
            const bool accepted = run(*target);
            if (accepted && target == &borrowed) {
                output.FakeFrom(borrowed, 0);
                output.Resize(borrowed.dims);
            }
            return accepted;
        };
        auto finishHybrid = [&](bool expertParallel = false) {
            FastllmCudaGraphMarkParallelJoin(deviceLayer);
            output.Reshape(input.dims);
            sharedOutput.Reshape(input.dims);
            ApplyDeviceMap(this->deviceMap, deviceLayer + 1, this->block_cnt);
            if (sharedOutput.dataType != output.dataType)
                ToDataType(sharedOutput, output.dataType);
            if (prepared && expertParallel && !reduceOutput)
                prepared->result.sharedDeferred = true;
            else
                AddTo(output, sharedOutput);
            if (reduceOutput)
                ThreadTpAllReduce(output);
        };
        if (batchWorkspace && runRoutedExperts && IsSharedHostMoeDevice(moeDevice) &&
            !prefill && !prepared && threadTpRank < 0) {
            selectExperts();
            if (batchWorkspace->Run(flattened, expertIndex, expertScore, output,
                    moeWeights.data(), moeWeights.size(), deviceLayer,
                    [&] { runSharedExpert(sharedOutput); })) {
                finishHybrid();
                return;
            }
        }
#if defined(USE_NUMAS)
        if (!prefill && threadTpRank < 0 && sharedHostMoe &&
            batch * sequence <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH &&
            FastllmCudaMoeCacheRequested()) {
            selectExperts();
            if (runExpertParallel([&](Data &target) {
                    return TryRunPipelineMoe(
                        deviceLayer, flattened, expertIndex, expertScore, target, moeWeights,
                        [&] { runSharedExpert(sharedOutput); },
                        prepared ? &prepared->result.peerOutput : nullptr,
                        prepared && prepared->readbackPrepared);
                })) {
                finishHybrid(true);
                return;
            }
        }
#endif
        if (hostMoe && !ep2Hybrid && threadTpOwner->hybrid.expertParallel &&
            batch * sequence <= epRows && MoeCudaCacheRequested()) {
            selectExperts();
            if (runExpertParallel([&](Data &target) {
                    return FastllmCudaMergeMOEExpertParallel(
                        *threadTpOwner->hybrid.expertParallel, threadTpRank, flattened, expertIndex,
                        expertScore, target, moeWeights.data(), moeWeights.size(), deviceLayer,
                        [&] { runSharedExpert(sharedOutput); }, 0,
                        prepared && prepared->readbackPrepared);
                })) {
                finishHybrid(true);
                return;
            }
        }
#endif
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // A packed verifier may exceed the small decode adapter's row limit.
        // Only the FP8 routing backend has the larger per-route workspace.
        const bool wideVerify = batchWorkspace && packedFp8 && !prefill && !prepared &&
            threadTpRank < 0 && qwen4MtpDecodeEquivalentTarget && !qwen4IndependentDecode &&
            batch * sequence > FASTLLM_CUDA_MOE_CACHE_MAX_BATCH && batch * sequence <= epRows;
        if (runRoutedExperts && sharedHostMoe &&
            (batch * sequence <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH || wideVerify) &&
            SelectDeviceFromMap(this->deviceMap, deviceLayer + 1, this->block_cnt).find("cuda") == 0 &&
            FastllmCudaMoeCacheRequested()) {
            selectExperts();
            // Verification has the same independent shared/routed branches as
            // single-token decode. Submit shared work after routing readback,
            // beside NUMA experts, rather than making every layer's readback
            // wait for the shared projection. Join at the next dense graph.
            if (runExpertParallel([&](Data &target) {
                    std::optional<FastllmCudaMoeRouteScope> phase;
                    if (wideVerify) phase.emplace(FastllmMoeRoutePhase::Verify);
                    return fastllm::RunHybridMoe(flattened, expertIndex, expertScore,
                        target, moeWeights.data(), moeWeights.size(), deviceLayer,
                        [&] { runSharedExpert(sharedOutput); });
                })) {
                finishHybrid(true);
                return;
            }
        }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (runRoutedExperts && moeDevice == "disk" && batch * sequence == 1) {
            selectExperts();
            if (DiskMoeAsyncScope::TryRun(deviceLayer, flattened, expertIndex, expertScore, output,
                    [&] { runSharedExpert(sharedOutput); })) {
                finishHybrid();
                return;
            }
            if (!FastllmCudaGraphIsCapturingFast()) {
                DiskMergeMOE disk;
                if (disk.RunGpuGGUFDecode(flattened, expertIndex, expertScore, output, moeWeights,
                        [&] { runSharedExpert(sharedOutput); })) {
                    finishHybrid();
                    return;
                }
            }
        }
#endif
        runSharedExpert(runRoutedExperts ? sharedOutput : output);

#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        if (hostPrefill) {
            selectExperts();
            // NUMA prefill launches expert workers on both TP devices. Their
            // streams share the temporary pool with the rank streams, whose
            // released intermediates may still be in use by queued kernels.
            // Drain both producers before either device's worker can reuse
            // those buffers. Single-row decode and MTP verification stay on
            // their existing stream-local paths.
            FastllmCudaSyncCurrentThreadStream();
            threadTpOwner->Barrier();
        }
#endif

#ifdef USE_CUDA
        FastllmCudaGraphMarkParallelFirstDone(deviceLayer);
        FastllmCudaGraphMarkParallelSecondBegin(deviceLayer);
        if (!runRoutedExperts ||
            (threadTpRank >= 0 && moeWeights.size() >= 4 && moeWeights[2] != nullptr &&
             moeWeights[3] != nullptr &&
             moeWeights[2]->dims == std::vector<int>({0, input.dims.back()}) &&
             moeWeights[3]->dims == std::vector<int>({input.dims.back(), 0}))) {
            // Host experts contribute once on their owner; other ranks retain
            // their shared-expert slice and join the same final reduction.
            // Empty CUDA routed slices use the same additive identity.
            FastllmCudaGraphMarkParallelJoin(deviceLayer);
            if (runRoutedExperts)
                output.CopyFrom(sharedOutput);
            output.Reshape(input.dims);
#if defined(USE_NUMAS) && !defined(USE_ROCM)
            // The owner's prefill workers also use this GPU. Do not enqueue
            // a waiting NCCL collective while they may allocate workspace.
            if (hostPrefill)
                threadTpOwner->Barrier();
#endif
            if (reduceOutput)
                ThreadTpAllReduce(output);
            return;
        }
#endif
        selectExperts();
        // The shared host backend acquires the guard around CPU work after preparing its private
        // CUDA branch. The generic CPU backend retains the outer guard.
        if (moeDevice == "cpu") {
#ifdef USE_NUMAS
            if (!CanRunHostMoe({{"weights", (Data *)moeWeights.data()}, {"biass", (Data *)moeBiass.data()}},
                    {{"weights___batch", int(moeWeights.size())}, {"biass___batch", int(moeBiass.size())}}))
#endif
                hostExperts.LockCpu();
        }
        const std::string outputDevice =
            SelectDeviceFromMap(this->deviceMap, deviceLayer + 1, this->block_cnt);
        bool hybridMoe = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (outputDevice.find("cuda") == 0) {
            hybridMoe = fastllm::RunHybridMoe(flattened, expertIndex, expertScore, output,
                                              moeWeights.data(), moeWeights.size(), deviceLayer);
            if (!hybridMoe && ep2Hybrid) {
                hybridMoe = RunCachedMoeRows(flattened, expertIndex, expertScore, output,
                                             moeWeights.data(), moeWeights.size());
                AssertInFastLLM(hybridMoe, "Qwen4 hybrid rank could not execute its local expert cache.");
            }
        }
#endif
        const bool useMoeCudaCache =
            hybridMoe || TryApplyMoeCudaCache(flattened, expertIndex, expertScore, moeWeights,
                                              outputDevice, MoeGateSwiglu);
        // Host TP ranks own the result before reduction. Preserve the existing
        // output transfer and ownership for serial layer transitions.
        const bool writeRoutedDirectly = hostMoe || useMoeCudaCache || moeDevice == outputDevice;
        if (!useMoeCudaCache && !moeDevice.empty()) {
            ApplyDeviceMap({{moeDevice, 1}}, 1, 1);
        }

        Data routed;
        Data &routedOutput = writeRoutedDirectly ? output : routed;
        Data w1, w2, w3, temporaryInput, temporaryOutput;
        if (!hybridMoe) {
            // Disk dispatch changes routing tensors to CPU placement. Keep
            // captured routing buffers resident and owned by the dense graph.
            Data diskIndex, diskScore;
            Data *routedIndex = &expertIndex, *routedScore = &expertScore;
            if (prepared && moeDevice == "disk") {
                diskIndex.CopyFrom(expertIndex);
                diskScore.CopyFrom(expertScore);
                routedIndex = &diskIndex; routedScore = &diskScore;
            }
            MergeMOE(flattened, *routedIndex, *routedScore, moeWeights, moeBiass, w1, w2, w3,
                     temporaryInput, temporaryOutput, 1.0f, routedOutput, deviceLayer);
        }
#ifdef USE_CUDA
        FastllmCudaGraphMarkParallelJoin(deviceLayer);
#endif
        routedOutput.Reshape(input.dims);
        sharedOutput.Reshape(input.dims);

        if (writeRoutedDirectly) {
            ApplyDeviceMap(this->deviceMap, deviceLayer + 1, this->block_cnt);
        } else {
            Data routedCopy;
            routedCopy.CopyFrom(routedOutput);
            ApplyDeviceMap(this->deviceMap, deviceLayer + 1, this->block_cnt);
            output.CopyFrom(routedCopy);
        }
        if (sharedOutput.dataType != output.dataType)
            ToDataType(sharedOutput, output.dataType);
        AddTo(output, sharedOutput);
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        if (hostPrefill)
            threadTpOwner->Barrier();
#endif
        if (reduceOutput)
            ThreadTpAllReduce(output);
    }

    void Qwen4ExpModel::PrefetchHybridExperts(const Data &inputIds, bool pipelinedPrefill,
                                              int layer, int endLayer) {
        // Resolve expert placement only for eligible pipelined prefill. Decode
        // and ordinary prefill never schedule this host-weight prefetch.
        if (!pipelinedPrefill || inputIds.dims[1] < 1024 || layer < 0 || layer >= endLayer)
            return;
        HybridMoePrefetch(weights, layer, endLayer, true, inputIds.dims[1],
                          SelectMoeDeviceForLayer(layer));
    }

    bool
    Qwen4ExpModel::ShouldDelaySpecialWeightNumaRegistration(const std::string &weightName) const {
        if (!MoeCudaCacheRequested()) {
            return false;
        }
        const std::string mainLayerPrefix = languagePrefix + "layers.";
        return (weightName.rfind(mainLayerPrefix, 0) == 0 ||
                weightName.rfind("mtp.layers.0.mlp.experts.", 0) == 0) &&
               weightName.find(".mlp.experts.") != std::string::npos &&
               (Qwen4EndsWith(weightName, ".gateup_proj.weight") ||
                Qwen4EndsWith(weightName, ".down_proj.weight"));
    }

    std::vector<std::string> Qwen4ExpModel::HybridNVFP4Placements() const {
        if (threadTpState || threadTpRank >= 0 || Qwen4MtpDraftsPerStep() != 0 ||
            deviceMap.size() != 1 || !Qwen4CudaOnlyDeviceMap(deviceMap)) return {};
        std::vector<std::string> placements;
        placements.reserve(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer)
            placements.push_back(SelectMoeDeviceForLayer(layer));
        return placements;
    }

#if defined(USE_CUDA) && !defined(USE_ROCM)
    static int HybridBackboneDevice(const std::string &backbone) {
        std::map<int, int> ratios;
        const auto devices = ParseDeviceIds(backbone, "cuda", ratios);
        if (devices.size() == 1) return devices.front();
        return backbone == "cuda" ? FastllmCudaGetDevice() : -1;
    }

    void Qwen4ExpModel::PrepareHybridExpertLoad() {
        const auto placements = HybridNVFP4Placements();
        if (placements.empty()) return;
        const auto &backbone = deviceMap.begin()->first;
        if (!moeExchangeLoad && !kvMemConfig.enabled && hcCount == 4 &&
            indexerCompressRatio == 4 && indexerHeadDim == 128) {
            moeExchangeLoad = BeginMoeExchangeLoad(placements, HybridBackboneDevice(backbone),
                                                   num_experts, num_experts_per_tok);
        }
    }

    void Qwen4ExpModel::StageHybridExpert(const std::string &weightName) {
        if (!Qwen4StartsWith(weightName, languagePrefix + "layers.")) return;
        const auto pos = weightName.find(".mlp.experts.");
        const auto layer = specialWeightLayerIds.find(weightName);
        if (pos == std::string::npos || layer == specialWeightLayerIds.end()) return;
        const char *start = weightName.c_str() + pos + sizeof(".mlp.experts.") - 1;
        char *end = nullptr;
        const long expert = std::strtol(start, &end, 10);
        const bool down = std::strcmp(end, ".down_proj.weight") == 0;
        if (end == start || expert < 0 || expert >= num_experts ||
            (!down && std::strcmp(end, ".gateup_proj.weight") != 0)) return;
        auto it = weight.weight.find(weightName);
        if (it != weight.weight.end())
            StageMoeExchangeWeight(*moeExchangeLoad, layer->second, int(expert), down, it->second);
    }

#endif

    void Qwen4ExpModel::PrepareHybridExperts(bool hasMtpWeights) {
        // DiskMergeMOE owns the GPU tier for whole disk layers, including
        // models with CUDA-resident layers. Other placements keep their planner.
        const bool diskCache = !DiskMoeLayerIndices(weights).empty();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // Validate placement before NUMA repacks the canonical source. Only
        // opt in for models whose eager and graph paths share one GPU cache.
        stagedNVFP4Layers.clear();
        std::vector<std::string> placements;
        int graphDevice = -1;
        if (!kvMemConfig.enabled && num_experts_per_tok > 0 &&
            num_experts_per_tok <= MoeDecodeScheduler::maxExperts && hcCount == 4 &&
            indexerCompressRatio == 4 && indexerHeadDim == 128 && GetMoeCudaCacheBytes() > 0) {
            placements = HybridNVFP4Placements();
            if (!placements.empty()) graphDevice = HybridBackboneDevice(deviceMap.begin()->first);
        }
        if (!diskCache && graphDevice >= 0) {
            stagedNVFP4Layers = HostNVFP4Graph::PrepareExchange(
                weights, placements, graphDevice, num_experts_per_tok, moeExchangeLoad.get());
            if (!stagedNVFP4Layers.empty()) {
                moeExchangeLoad.reset();
                WarmupNumaMoeWeights();
                return;
            }
        }
        if (moeExchangeLoad) {
            CancelMoeExchangeLoad(*moeExchangeLoad);
            moeExchangeLoad.reset();
        }
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (MoeCudaCacheRequested() && !diskCache && threadTpState && threadTpState->hybrid.hostMoe &&
            !threadTpState->attentionDp2 && threadTpState->devices.size() >= 2 &&
            num_experts > 0 && (num_experts % int(threadTpState->devices.size())) == 0) {
            const int world = int(threadTpState->devices.size());
            bool allNvfp4 = int(weights.size()) >= block_cnt;
            for (int layer = 0; layer < block_cnt && allNvfp4; ++layer) {
                if (!threadTpState->hybrid.hostMoeLayers[layer]) { allNvfp4 = false; break; }
                const auto &w = weights[layer];
                if (int(w.size()) != 2 + 2 * num_experts || !Qwen4HasNvfp4Experts(w) || !w[3]) {
                    allNvfp4 = false;
                }
            }
            if (allNvfp4) {
                const int localExperts = num_experts / world;
                threadTpState->hybrid.hybridEpWeights.assign(
                    world, std::vector<std::vector<Data *>>(block_cnt, std::vector<Data *>(2 + 2 * localExperts, nullptr)));
                for (int r = 0; r < world; ++r) {
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        auto &dst = threadTpState->hybrid.hybridEpWeights[r][layer];
                        dst[0] = weights[layer][0];
                        dst[1] = weights[layer][1];
                        for (int le = 0; le < localExperts; ++le) {
                            const int ge = le * world + r;
                            dst[2 + 2 * le] = weights[layer][2 + 2 * ge];
                            dst[3 + 2 * le] = weights[layer][3 + 2 * ge];
                        }
                    }
                }
                if (!kvMemConfig.enabled && num_experts_per_tok > 0 &&
                    num_experts_per_tok <= MoeDecodeScheduler::maxExperts && hcCount == 4 &&
                    indexerCompressRatio == 4 && indexerHeadDim == 128 &&
                    Qwen4MtpDraftsPerStep() == 0 && GetMoeCudaCacheBytes() > 0) {
                    std::vector<std::string> epPlacements;
                    epPlacements.reserve(block_cnt);
                    for (int layer = 0; layer < block_cnt; ++layer)
                        epPlacements.push_back(SelectMoeDeviceForLayer(layer));
                    bool allExchange = true;
                    int preparedRanks = 0;
                    for (int r = 0; r < world; ++r) {
                        auto mask = HostNVFP4Graph::PrepareExchange(
                            threadTpState->hybrid.hybridEpWeights[r], epPlacements,
                            threadTpState->devices[r], num_experts_per_tok, nullptr);
                        if (mask.empty()) {
                            allExchange = false;
                            break;
                        }
                        ++preparedRanks;
                    }
                    if (allExchange) {
                        threadTpState->hybrid.hybridEp = true;
                        threadTpState->hybrid.expertParallel.reset();
                        std::fprintf(stderr,
                            "[Fastllm] Qwen4 TP-Hybrid EP%d Exchange ready: %d ranks x %d disjoint experts/layer (%d/rank), exclusive GPU/NUMA exchange.\n",
                            world, world, localExperts, localExperts * block_cnt);
                        WarmupNumaMoeWeights();
                        return;
                    }
                    for (int r = 0; r < preparedRanks; ++r)
                        ReleaseMoeCudaCache(threadTpState->hybrid.hybridEpWeights[r]);
                }
                bool allPrepared = true;
                for (int r = 0; r < world && allPrepared; ++r) {
                    HybridMoeCachePlan rankCache(HybridMoeMath::Qwen38FlashNext);
                    const int dev = threadTpState->devices[r];
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        rankCache.Add(threadTpState->hybrid.hybridEpWeights[r][layer],
                                      SelectMoeDeviceForLayer(layer), dev);
                    }
                    std::function<void()> registerRankNuma = [&, r] {
#ifdef USE_NUMAS
                        std::vector<std::pair<Data *, std::string>> pending;
                        pending.reserve(size_t(block_cnt) * size_t(localExperts) * 2);
                        bool anyCpu = false;
                        for (int layer = 0; layer < block_cnt; ++layer) {
                            const std::string mdev = SelectMoeDeviceForLayer(layer);
                            if (mdev == "cpu") anyCpu = true;
                            const auto &tbl = threadTpState->hybrid.hybridEpWeights[r][layer];
                            for (size_t i = 2; i < tbl.size(); ++i) {
                                if (tbl[i] && !IsNumasLinearWeightRegistered(tbl[i])) {
                                    pending.push_back({tbl[i], (i % 2) ? "linear" : "linearSwiglu"});
                                }
                            }
                        }
                        if (!pending.empty()) {
                            RegisterHostMoeWeightBatch(pending, anyCpu);
                        }
#endif
                    };
                    allPrepared &= rankCache.Prepare(registerRankNuma);
                }
                if (allPrepared) {
                    WarmupNumaMoeWeights();
                    threadTpState->hybrid.hybridEp = true;
                    threadTpState->hybrid.expertParallel.reset();
                    std::fprintf(stderr,
                        "[Fastllm] Qwen4 TP-Hybrid EP%d ready: %d ranks x %d disjoint experts/layer (%d/rank), independent GPU caches.\n",
                        world, world, localExperts, localExperts * block_cnt);
                    return;
                }
                for (int r = 0; r < world; ++r)
                    ReleaseMoeCudaCache(threadTpState->hybrid.hybridEpWeights[r]);
                threadTpState->hybrid.hybridEpWeights.clear();
            }
        }
        if (MoeCudaCacheRequested() && !diskCache && !threadTpState && threadTpRank < 0 &&
            !kvMemConfig.enabled && num_experts_per_tok > 0 &&
            num_experts_per_tok <= MoeDecodeScheduler::maxExperts && hcCount == 4 &&
            indexerCompressRatio == 4 && indexerHeadDim == 128 &&
            Qwen4MtpDraftsPerStep() == 0 && GetMoeCudaCacheBytes() > 0 &&
            int(weights.size()) >= block_cnt) {
            std::vector<CudaPrefillStage> ppStages;
            if (BuildCudaPrefillStages(deviceMap, block_cnt, ppStages) && ppStages.size() >= 2) {
                bool allExchange = true;
                std::vector<std::vector<std::vector<Data *>>> stageTables(ppStages.size());
                int preparedStages = 0;
                for (size_t s = 0; s < ppStages.size(); ++s) {
                    const auto &st = ppStages[s];
                    std::vector<std::string> stPlacements;
                    stageTables[s].reserve(st.endLayer - st.firstLayer);
                    stPlacements.reserve(st.endLayer - st.firstLayer);
                    for (int layer = st.firstLayer; layer < st.endLayer; ++layer) {
                        stageTables[s].push_back(weights[layer]);
                        stPlacements.push_back(SelectMoeDeviceForLayer(layer));
                    }
                    auto mask = HostNVFP4Graph::PrepareExchange(
                        stageTables[s], stPlacements, st.device, num_experts_per_tok, nullptr);
                    if (mask.empty()) {
                        allExchange = false;
                        break;
                    }
                    ++preparedStages;
                }
                if (allExchange) {
                    hybridOwnedPp = true;
                    std::fprintf(stderr,
                        "[Fastllm] Qwen4 PP-Hybrid Exchange ready: %zu stages (%d layers total), per-stage exclusive GPU/NUMA exchange.\n",
                        ppStages.size(), block_cnt);
                    WarmupNumaMoeWeights();
                    return;
                }
                for (int s = 0; s < preparedStages; ++s)
                    ReleaseMoeCudaCache(stageTables[s]);
            }
        }
#endif
        if (MoeCudaCacheRequested() && !diskCache) {
            HybridMoeCachePlan cache(HybridMoeMath::Qwen38FlashNext);
#if defined(USE_CUDA) && !defined(USE_ROCM)
            std::vector<CudaPrefillStage> stages;
            const char *owned = std::getenv("FASTLLM_QWEN38_OWNED_PP");
            hybridOwnedPp = owned && std::string(owned) == "1" &&
                GetFastllmEnv().cudaGraph && !threadTpState && threadTpRank < 0 &&
                BuildCudaPrefillStages(deviceMap, block_cnt, stages);
            auto cacheOwner = [&](int layer) {
                if (hybridOwnedPp) for (const auto &stage : stages)
                    if (layer >= stage.firstLayer && layer < stage.endLayer) return stage.device;
                return -1;
            };
#else
            auto cacheOwner = [](int) { return -1; };
#endif
            const bool includeDraft = hasMtpWeights && !weights.empty() && weights[0].size() > 2 &&
                weights[0][2]->isGGUFData && mtpMoeWeights[2]->isGGUFData;
            const int targetLayers = includeDraft ? block_cnt : static_cast<int>(weights.size());
            for (int layer = 0; layer < targetLayers; ++layer)
                cache.Add(weights[layer], SelectMoeDeviceForLayer(layer), cacheOwner(layer));
            if (includeDraft) {
                cache.Add(mtpMoeWeights, SelectSpecialWeightDevice(
                    "mtp.layers.0.mlp.experts.0.gateup_proj.weight", block_cnt - 1), cacheOwner(block_cnt - 1));
            }
            std::function<void()> registerNumaWeights;
#ifdef USE_NUMAS
            registerNumaWeights = [this] { WarmupNumaMoeWeights(); };
#endif
            const bool cachePrepared = cache.Prepare(registerNumaWeights);
            if (!cachePrepared) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
                hybridOwnedPp = false;
#endif
                std::fprintf(stderr, "[Fastllm] Qwen4 CUDA expert cache unavailable; using the "
                                     "configured MoE device.\n");
            }
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // The staged backend executes routed projections on CUDA. Preserve an
        // explicit CPU-compute placement when the expert GPU budget is zero.
        if (graphDevice >= 0)
            stagedNVFP4Layers = HostNVFP4Graph::StagedLayers(weights, placements, graphDevice);
#endif
        // Direct API callers can skip AutoWarmup. Register all NUMA experts
        // before requests (and before TP borrows their storage), even without
        // a CUDA expert cache. Lazy per-route registration frees source heaps
        // piecemeal while allocating NUMA shards; unreclaimed source pages can
        // otherwise nearly double host RSS. Warmup also trims those pages.
        WarmupNumaMoeWeights();
    }

    int Qwen4ExpModel::KvMemLookahead() const {
        const auto *tp = threadTpOwner ? threadTpOwner : threadTpState.get();
        if (tp && tp->hasDFlash) return tp->dflashLookahead;
        return dflash ? dflash->Lookahead() : Qwen4MtpDraftsPerStep();
    }

    int64_t Qwen4ExpModel::KvMemPoolTokens(const KvMemConfig &config) const {
        const int64_t total = int64_t(config.maxTokens) * std::max(1, maxBatch);
        return maxBatch > 1 && GetMaxTokens() > 0 ? std::min<int64_t>(total, GetMaxTokens()) : total;
    }

    void Qwen4ExpModel::ConfigureKvMem(const KvMemConfig &config) {
        if (config.enabled && SupportsPrefillBatching())
            throw std::invalid_argument("Qwen4 attention DP2 requires device-local KV");
        if (mainLoop != nullptr || autoWarmupRunning.load() || kvMemLocked ||
            GetPagedKVCacheManager(kvCacheId, true) != nullptr)
            throw std::invalid_argument("KVMem must be configured before warmup or inference");
        if (!config.enabled) {
            kvMemConfig = config;
            return;
        }
#ifndef USE_CUDA
        throw std::invalid_argument("KVMem requires a CUDA build");
#else
        if (GetFastllmEnv().skipWarmup) throw std::invalid_argument("KVMem requires warmup");
        const uint64_t hostBytes = CheckKvMemBudget(config);
        kvMemConfig = config;
        if (config.hostBytes == UINT64_MAX) kvMemConfig.hostBytes = hostBytes;
        maxBatch = std::max(1, maxBatch);
        saveHistoryChat = false;
        tokensLimit = static_cast<int>(KvMemPoolTokens(config));
        promptLimit = config.maxTokens;
#endif
    }

    void Qwen4ExpModel::ValidateKvMemModel(const KvMemConfig &config) const {
        if (config.enabled) CheckKvMemBudget(config);
    }

    uint64_t Qwen4ExpModel::CheckKvMemBudget(const KvMemConfig &config) const {
        if (config.maxTokens > max_positions)
            throw std::invalid_argument("KVMem logical context exceeds the model's configured context");
        if (!SupportsKvMem())
            throw std::invalid_argument("Qwen4 KVMem requires CUDA attention in GPU or Hybrid execution mode");
        if (GetKVCacheInCPU() || deviceMap.empty() || dataType != FLOAT16 ||
            (kvCacheDataType != FLOAT16 && kvCacheDataType != FP8_E4M3 && kvCacheDataType != FP4_E2M1) || (head_dim != 128 && head_dim != 256) ||
            indexerCompressRatio != 4 || indexerBudget <= 0)
            throw std::invalid_argument("Qwen4 KVMem requires CUDA FP16 QSA with FP16, E4M3 or block-scaled E2M1 KV (head_dim 128/256, compression ratio 4)");
        for (const auto &entry : deviceMap) {
            if (entry.first != "cuda" && entry.first.rfind("cuda:", 0) != 0)
                throw std::invalid_argument("Qwen4 KVMem requires CUDA attention devices");
        }
        if (config.maxTokens < 2 || config.maxTokens > std::numeric_limits<int>::max() - 128 ||
            config.residentTokens < 4 || config.residentTokens % 4 ||
            config.prefillTokens < 1 || config.prefillTokens > config.maxTokens)
            throw std::invalid_argument("Qwen4 KVMem requires positive capacities and resident_tokens divisible by 4");
        // Include a possible MTP attention layer and its provisional suffix.
        // Rank-local caches split KV heads; this validation runs on the root.
        uint64_t layers = 0;
        for (int layer = 0; layer < block_cnt; ++layer) layers += !IsLinearAttentionLayer(layer);
        if (!layers) throw std::invalid_argument("Qwen4 KVMem requires full-attention layers");
        ++layers;
        const int64_t pool = KvMemPoolTokens(config);
        const int64_t slots = std::max(1, maxBatch);
        const int64_t drafts = KvMemLookahead();
        if (pool < config.maxTokens || pool + slots * (drafts + 4) > std::numeric_limits<int>::max())
            throw std::invalid_argument("Qwen4 KVMem token pool must fit one max_tokens request and its verification workspace");
        // Each request rounds its own host allocation to four-token pages.
        const uint64_t tokens = pool + slots * (drafts + 3);
        // TP can replicate a KV head when there are more ranks than heads.
        const int heads = threadTpState ? std::max(num_key_value_heads, int(threadTpState->devices.size())) : num_key_value_heads;
        const auto rowBytes = GetDataBytes(kvCacheDataType, heads, head_dim);
        if (rowBytes > config.hostBytes / 2 / layers / tokens)
            throw std::invalid_argument("Qwen4 KVMem host budget cannot back target and MTP KV");
        return 2 * layers * tokens * rowBytes;
    }

    void Qwen4ExpModel::PrepareQsaKvMemCache(int layer, const Data &key, int heads, RequestState &state,
                                            Data &pastKey, Data &pastValue) {
#ifdef USE_CUDA
        Qwen4CudaDeviceGuard deviceGuard(key.dataDeviceIds);
        if (auto *existing = Qwen4GetKvMem(pastKey)) {
            existing->Reset();
            return;
        }
        AssertInFastLLM(key.dataDevice == DataDevice::CUDA && key.dataDeviceIds.size() == 1,
                        "Qwen4 KVMem requires a rank-local CUDA cache.");
        std::shared_ptr<Qwen4KvMem> storage;
        if (servingCache) {
            const auto found = servingCache->kvMemStorage.find(layer);
            if (found != servingCache->kvMemStorage.end())
                storage = found->second;
        }
        if (storage) storage->Reset();
        else {
            KvMemConfig storageConfig = kvMemConfig;
            const bool requestOwned = maxBatch > 1 || autoWarmupRunning.load();
            const int requestTokens = requestOwned ? KvMemPrefixCapacity(state.kvMemTokens) : 0;
            if (requestTokens > 0) storageConfig.maxTokens = requestTokens;
            storageConfig.maxTokens += KvMemLookahead();
            // TP ranks have private request state and one device each. PP
            // stages may own different subsets of the attention layers.
            if (requestOwned && deviceMap.size() == 1 && layer < block_cnt && !state.kvHostBatch) {
                int layers = 0;
                for (int i = 0; i < block_cnt; ++i) layers += !IsLinearAttentionLayer(i);
                state.kvHostBatch = std::make_shared<Qwen4KvHostBatch>(layers);
            }
            storage = std::make_shared<Qwen4KvMem>(storageConfig, kvCacheDataType,
                heads, head_dim, key.dataDeviceIds.front(), state.kvHostBatch.get());
        }
        storage->Attach(pastKey, pastValue, storage);
#endif
    }

    size_t Qwen4ExpModel::RetainQsaKvMemStorage(
            const std::vector<std::pair<Data, Data>> &cache,
            const std::shared_ptr<KvMemCache> &mtp, ServingCache &reserved) const {
        size_t bytes = 0;
#ifdef USE_CUDA
        if (maxBatch > 1) return 0;  // Concurrent requests own their backing storage.
        for (int layer = 0; layer <= block_cnt; ++layer) {
            auto owner = layer == block_cnt ? mtp : cache[layer].first.kvMemCache;
            if (!owner) continue;
            auto storage = std::dynamic_pointer_cast<Qwen4KvMem>(owner);
            AssertInFastLLM(storage != nullptr, "Qwen4 KV storage type mismatch.");
            bytes += storage->gpuBytes;
            reserved.kvMemStorage.emplace(layer, std::move(storage));
        }
#endif
        return bytes;
    }

    void Qwen4ExpModel::FinishQsaKvMemWarmup() {
        if (kvMemConfig.enabled) {
            kvMemLocked = true;
            std::printf("[Fastllm] Qwen4 KVMem: logical=%d, resident=%d tokens/layer; exact QSA selection, host backing, CUDA Graph enabled when available.\n",
                kvMemConfig.maxTokens, kvMemConfig.residentTokens);
        }
    }

    std::vector<int> Qwen4ExpModel::ForwardHybrid(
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
        int asyncDevice = 0;
        bool asyncDisk = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (batch == 1 && inputIds.dims == std::vector<int>({1, 1}) &&
            !DiskMoeLayerIndices(weights).empty() &&
            !prefill && !threadTpState && threadTpRank < 0 && Qwen4MtpDraftsPerStep() == 0 &&
            Qwen4TensorDumpDirectory() == nullptr && Qwen4CudaOnlyDeviceMap(deviceMap)) {
            std::map<int, int> ratios;
            const auto devices = ParseDeviceIds(SelectDeviceFromMap(deviceMap, 1, block_cnt), "cuda", ratios);
            asyncDisk = devices.size() == 1;
            if (asyncDisk) asyncDevice = devices[0];
            for (int l = 1; l < block_cnt && asyncDisk; ++l)
                asyncDisk = SelectDeviceFromMap(deviceMap, l + 1, block_cnt) == SelectDeviceFromMap(deviceMap, 1, block_cnt);
        }
#endif
        // Embedding may migrate inputIds to CUDA. Keep the original host token
        // for PLE so ordinary decode does not copy it back from the device.
        std::vector<int> inputTokens;
        if (!hostInputTokens && UseFullHybridGraph() && allowDecodeCudaGraph &&
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] == 1 &&
            inputIds.dataDevice == DataDevice::CPU && inputIds.dataType == FLOAT32 && inputIds.cpuData) {
            inputTokens.push_back((int)(reinterpret_cast<const float *>(inputIds.cpuData)[0] + 0.01f));
            hostInputTokens = &inputTokens;
        }
        DiskMoeAsyncScope diskAsync(weights, asyncDevice, asyncDisk, autoWarmupRunning.load());
        ForwardState frame(*this, ExecutionMode::Hybrid, batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig,
            lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted,
            verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn,
            hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
        frame.BeginHybridStep();
        frame.Prepare();
        frame.PrefetchExperts(frame.FirstLayer());
        for (int layer = frame.FirstLayer(); layer < frame.EndLayer(); ++layer) {
            const int action = frame.BeginLayer(layer);
            if (action == ForwardState::Complete) break;
            if (action == ForwardState::Skip) continue;
            if (frame.RunAttention(layer) == ForwardState::Complete) break;
            frame.RunExperts(layer);
            frame.PrefetchExperts(layer + 1);
            frame.EndLayer(layer);
        }
        auto result = frame.Finish();
        diskAsync.Finish();
        return result;
    }
} // namespace fastllm
