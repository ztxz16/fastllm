// Shared TP workers, collectives, weight shards and request lifetimes.
#include "qwen4_exp_execution.h"
#include "qwen_dflash_runtime.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_tp_sampling.h"
#include "models/qwen4_paged_cache.h"
#include "executor.h"
#include "gguf.h"
#include "utils.h"
#ifdef USE_CUDA
#include "fastllm-multicuda.cuh"
#include "../devices/cuda/linear/packed-half-weights.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
namespace fastllm {
    void Qwen4ExpModel::ThreadTpState::ReleaseCache(const Data *key,
                                                    std::unique_ptr<RequestCache> &cache) {
        if (!cache)
            return;
        for (size_t r = 0; r < ranks.size(); ++r) {
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard deviceGuard({devices[r]});
#endif
            const Data *localKey =
                r == 0 && !cache->ownsRankZero ? key : &cache->ranks[r].front().first;
            if (cache->prefixLaneClaimed)
                ranks[r]->ReleaseKvMemPrefixLane(localKey, cache->failed);
            ranks[r]->InvalidateServingBatchGraphs(localKey);
            ranks[r]->decodeCudaGraphStates.erase(localKey);
            ranks[r]->requestStates.erase(localKey);
            cache->ranks[r].clear();
        }
        cache.reset();
        if (caches.empty()) {
            for (auto &rankModel : ranks) rankModel->peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
    }

#ifdef USE_CUDA
    void Qwen4ExpModel::ThreadTpState::PendingDraft::Publish(int rank) {
        auto &owner = slots[rank].owner;
        std::copy_n(tokens, owner->proposals.size(), owner->proposals.begin());
        owner.reset();
    }

    void Qwen4ExpModel::ThreadTpState::PendingDraft::Resolve() {
        if (!Active()) return;
        // Events also cover tail restore and target checkpoint updates.
        for (const auto &slot : slots) FastllmCudaEventSynchronize(slot.done);
        for (size_t rank = 0; rank < slots.size(); ++rank) Publish(rank);
    }
#endif

    Qwen4ExpModel::ThreadTpState::~ThreadTpState() {
        workers.Stop();
#ifdef USE_CUDA
        pendingDraft.Resolve();
        for (size_t r = 0; r < pendingDraft.slots.size(); ++r) {
            if (!pendingDraft.slots[r].done) continue;
            Qwen4CudaDeviceGuard guard({devices[r]});
            FastllmCudaEventDestroy(pendingDraft.slots[r].done);
        }
        if (pendingDraft.tokens) FastllmCudaHostFreeSafe(pendingDraft.tokens);
#endif
        for (auto &item : caches)
            ReleaseCache(item.first, item.second);
        ReleaseCache(nullptr, idleCache);
    }

    void Qwen4ExpModel::ThreadTpState::Barrier() {
        std::unique_lock<std::mutex> lock(barrierMutex);
        unsigned previous = generation.load(std::memory_order_acquire);
        if (++arrived == (int)devices.size()) {
            arrived = 0;
            generation.fetch_add(1, std::memory_order_release);
            barrierCv.notify_all();
        } else {
            // Short eager collectives usually arrive a few microseconds
            // apart. Avoid a scheduler round trip while retaining the
            // blocking wait for long prefill and host-expert work.
            lock.unlock();
            for (int spin = 0; spin < 65536; ++spin) {
                if (generation.load(std::memory_order_acquire) != previous)
                    return;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#elif defined(__aarch64__)
                asm volatile("yield");
#endif
            }
            lock.lock();
            if (!barrierCv.wait_for(lock, std::chrono::seconds(60), [&] {
                    return generation.load(std::memory_order_acquire) != previous ||
                           rankFailed.load(std::memory_order_acquire);
                })) {
                std::fprintf(stderr, "Qwen4 TP rank rendezvous timed out.\n");
                std::abort();
            }
            if (rankFailed.load(std::memory_order_acquire) &&
                generation.load(std::memory_order_acquire) == previous) {
                throw std::runtime_error("Qwen4 TP peer rank failed");
            }
        }
    }

#ifdef USE_CUDA
    static DivisionScheme Qwen4ExpertTpDivision(const Data &source, const Data &down,
                                                const std::vector<int> &devices, int axis,
                                                int layer, int expert, bool useEp2) {
        const int count = devices.size();
        const int width = axis == 0 ? source.dims[0] / 2 : source.dims[1];
        if (useEp2) {
            AssertInFastLLM(source.dataType == DataType::NVFP4_BLOCK_16_E4M3 &&
                                down.dataType == DataType::NVFP4_BLOCK_16_E4M3,
                            "Qwen4 --ep 2 requires compact NVFP4 routed experts.");
            const int owner = (expert + layer) & 1;
            DivisionScheme scheme;
            for (int r = 0; r < count; ++r) {
                const int end = (r == owner) ? width : 0;
                scheme[devices[r]] = {{0, end}};
                if (axis == 0)
                    scheme[devices[r]].push_back({width, width + end});
            }
            return scheme;
        }
        // The expert backend owns tile alignment for both the accelerated and fallback paths.
        int splitUnit = source.dataType == DataType::NVFP4_BLOCK_16_E4M3
            ? FastllmCudaNvfp4ExpertShardAlignment(devices) : 128;
        if (source.dataType == DataType::DATA_GGUF_FORMAT) {
            AssertInFastLLM(down.dataType == DataType::DATA_GGUF_FORMAT && down.ggmlType >= 0,
                            "Qwen4 TP GGUF expert requires a packed down projection.");
            splitUnit = std::max(32, int(ggml_blck_size((ggml_type)down.ggmlType)));
        }
        AssertInFastLLM(width > 0 && width % splitUnit == 0,
                        "Qwen4 TP expert width cannot satisfy its packed-column alignment.");
        DivisionScheme scheme;
        int offset = 0;
        for (int r = 0; r < count; ++r) {
            const int blocks = width / splitUnit / count +
                               ((r + layer) % count < (width / splitUnit) % count ? 1 : 0);
            const int end = offset + blocks * splitUnit;
            scheme[devices[r]] = {{offset, end}};
            if (axis == 0)
                scheme[devices[r]].push_back({width + offset, width + end});
            offset = end;
        }
        return scheme;
    }

    static void Qwen4SplitTpExpert(const std::string &name, Data &source, const Data &down,
                                   std::vector<int> &devices, int axis, int layer, bool directMemory,
                                   int expert, bool useEp2) {
        qwen4::PrepareTpExpert(source, name, devices, useEp2, directMemory);
        auto scheme = Qwen4ExpertTpDivision(source, down, devices, axis, layer, expert, useEp2);
        Data bias;
        if (source.dims.size() != 2)
            source.Reshape({source.dims[0], (int)source.Count(1)});
        AssertInFastLLM(SplitMultiCudaWeight(source, bias, devices, scheme, axis, true, directMemory),
                        "Qwen4 TP failed to split " + name);
    }
#endif

#ifdef USE_CUDA
    static void Qwen4CopyTpReplica(const Data &source, Data &local, int device) {
        FastllmCudaSetDevice(device);
        local.CopyFrom(source);
        local.isModelWeight = true;
        local.weightType = source.weightType;
        local.scales = source.scales;
        local.blockK = source.blockK;
        local.blockM = source.blockM;
        local.ToDevice(DataDevice::CUDA, std::vector<int>{device});
    }
#endif

#ifdef USE_CUDA
    static void Qwen4StreamPackedTpExperts(Data &gateUp, Data &downProj,
                                           const std::vector<int> &devices,
                                           int layer, int blockCnt, int numExperts,
                                           bool useEp2) {
        AssertInFastLLM(!useEp2, "Qwen4 --ep 2 requires compact NVFP4 routed experts.");
        const int count = (int)devices.size();
        AssertInFastLLM(count > 0 && gateUp.dims.size() == 3 && downProj.dims.size() == 3 &&
                            numExperts > 0 && gateUp.dims[0] == numExperts &&
                            downProj.dims[0] == numExperts &&
                            downProj.dims[1] > 0 && downProj.dims[2] > 0 &&
                            gateUp.dims[1] == 2 * downProj.dims[2] &&
                            gateUp.dims[2] == downProj.dims[1] &&
                            gateUp.dataType == downProj.dataType &&
                            (gateUp.dataType == DataType::BFLOAT16 ||
                             gateUp.dataType == DataType::FLOAT16 ||
                             gateUp.dataType == DataType::FLOAT32) &&
                            gateUp.cpuData != nullptr && downProj.cpuData != nullptr,
                        "Qwen4 TP streaming packed experts have invalid shapes or dtypes.");
        const int hidden = downProj.dims[1];
        const int inter = downProj.dims[2];
        const size_t elemBytes = gateUp.dataType == DataType::FLOAT32 ? 4u : 2u;
        const int splitUnit = (inter % 128 == 0 && (inter / 128) >= count) ? 128 : 1;
        AssertInFastLLM(inter % splitUnit == 0 && (inter / splitUnit) >= count,
                        "Qwen4 TP packed expert intermediate dimension is not divisible.");
        const int balLayer = std::min(layer, std::max(0, blockCnt - 1));
        std::vector<std::pair<int, int>> ranges(count);
        int offset = 0;
        for (int r = 0; r < count; ++r) {
            const int blocks = inter / splitUnit / count +
                               ((r + balLayer) % count < (inter / splitUnit) % count ? 1 : 0);
            const int end = offset + blocks * splitUnit;
            ranges[r] = {offset, end};
            offset = end;
        }
        AssertInFastLLM(offset == inter, "Qwen4 TP packed expert split coverage mismatch.");
        gateUp.multiDeviceData = true;
        downProj.multiDeviceData = true;
        const size_t srcGateRowBytes = size_t(hidden) * elemBytes;
        const size_t srcGateExpertBytes = size_t(2) * inter * srcGateRowBytes;
        const size_t srcDownRowBytes = size_t(inter) * elemBytes;
        const size_t srcDownExpertBytes = size_t(hidden) * srcDownRowBytes;
        std::vector<uint8_t> staging;
        for (int r = 0; r < count; ++r) {
            const int st = ranges[r].first;
            const int ed = ranges[r].second;
            const int localInter = ed - st;
            const int dev = devices[r];
            FastllmCudaSetDevice(dev);
            auto localGate = std::make_unique<Data>(gateUp.dataType, std::vector<int>{numExperts, 2 * localInter, hidden});
            localGate->name = gateUp.name;
            localGate->isModelWeight = true;
            localGate->weightType = WeightType::LINEAR;
            localGate->dataDevice = DataDevice::CUDA;
            localGate->dataDeviceIds = {dev};
            localGate->Allocate(false);
            const size_t dstGateHalfBytes = size_t(localInter) * srcGateRowBytes;
            const size_t dstGateTotalBytes = size_t(numExperts) * 2 * dstGateHalfBytes;
            staging.resize(dstGateTotalBytes);
            for (int e = 0; e < numExperts; ++e) {
                const uint8_t *srcE = gateUp.cpuData + size_t(e) * srcGateExpertBytes;
                uint8_t *dstE = staging.data() + size_t(e) * 2 * dstGateHalfBytes;
                std::memcpy(dstE, srcE + size_t(st) * srcGateRowBytes, dstGateHalfBytes);
                std::memcpy(dstE + dstGateHalfBytes, srcE + size_t(inter + st) * srcGateRowBytes, dstGateHalfBytes);
            }
            FastllmCudaCopyFromHostToDevice(localGate->cudaData, staging.data(), dstGateTotalBytes);
            gateUp.multiDeviceDatas.emplace(dev, localGate.get());
            localGate.release();
            auto localDown = std::make_unique<Data>(downProj.dataType, std::vector<int>{numExperts, hidden, localInter});
            localDown->name = downProj.name;
            localDown->isModelWeight = true;
            localDown->weightType = WeightType::LINEAR;
            localDown->dataDevice = DataDevice::CUDA;
            localDown->dataDeviceIds = {dev};
            localDown->Allocate(false);
            const size_t dstDownRowBytes = size_t(localInter) * elemBytes;
            const size_t dstDownTotalBytes = size_t(numExperts) * hidden * dstDownRowBytes;
            staging.resize(dstDownTotalBytes);
            for (int e = 0; e < numExperts; ++e) {
                const uint8_t *srcE = downProj.cpuData + size_t(e) * srcDownExpertBytes;
                uint8_t *dstE = staging.data() + size_t(e) * hidden * dstDownRowBytes;
                for (int h = 0; h < hidden; ++h) {
                    std::memcpy(dstE + size_t(h) * dstDownRowBytes,
                                srcE + size_t(h) * srcDownRowBytes + size_t(st) * elemBytes,
                                dstDownRowBytes);
                }
            }
            FastllmCudaCopyFromHostToDevice(localDown->cudaData, staging.data(), dstDownTotalBytes);
            downProj.multiDeviceDatas.emplace(dev, localDown.get());
            localDown.release();
        }
        gateUp.FreeSpace();
        downProj.FreeSpace();
    }

    static void Qwen4StreamTpReplica(Data &source, const std::vector<int> &devices) {
        AssertInFastLLM(source.cpuData && !source.multiDeviceData &&
                            source.multiDeviceDatas.empty() && source.dims.size() == 2,
                        "Qwen4 TP streaming replica has an invalid source: " + source.name);
        // Own each completed replica even if a later allocation fails.
        source.multiDeviceData = true;
        for (int device : devices) {
            auto local = std::make_unique<Data>();
            Qwen4CopyTpReplica(source, *local, device);
            source.multiDeviceDatas.emplace(device, local.get());
            local.release();
        }
        source.FreeSpace();
    }
#endif

    int Qwen4ExpModel::StreamingThreadTpExpertLayer(const std::string &name) const {
#ifdef USE_CUDA
        if (!threadTpState || threadTpRank >= 0)
            return -1;
        if (Qwen4StartsWith(name, kQwen4MtpExpertPrefix)) {
            return threadTpState->hybrid.hostMoeLayers.back() && !threadTpState->mtpGpuExperts
                ? -1 : block_cnt;
        }
        const std::string prefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(name, prefix))
            return -1;
        const char *start = name.c_str() + prefix.size();
        char *end = nullptr;
        const long layer = std::strtol(start, &end, 10);
        if (end == start || layer < 0 || layer >= block_cnt ||
            !Qwen4StartsWith(end, ".mlp.experts.") || threadTpState->hybrid.hostMoeLayers[layer])
            return -1;
        return int(layer);
#else
        return -1;
#endif
    }

    int Qwen4ExpModel::StreamingThreadTpReplicaLayer(const std::string &name) const {
#ifdef USE_CUDA
        if (!threadTpState || threadTpRank >= 0 ||
            (!Qwen4StartsWith(name, languagePrefix) && !Qwen4StartsWith(name, "mtp.")))
            return -1;
        // These projections are replicated unchanged on every TP rank. Keep
        // norms and lookup tables on the host for PrepareWeights and sharing.
        if (!Qwen4EndsWith(name, ".input_mix_weight_down.weight") &&
            !Qwen4EndsWith(name, ".input_mix_weight_up.weight") &&
            !Qwen4EndsWith(name, ".block_inject_weight.weight") &&
            !Qwen4EndsWith(name, ".mlp.gate.weight") &&
            !Qwen4EndsWith(name, ".ple.key_proj.weight") &&
            !Qwen4EndsWith(name, ".ple.value_proj.weight") && name != "mtp.fc_embedding.weight" &&
            name != "mtp.fc_hidden.weight")
            return -1;
        const std::string prefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(name, prefix))
            return block_cnt;
        return std::atoi(name.c_str() + prefix.size());
#else
        return -1;
#endif
    }

    int Qwen4ExpModel::GetWeightLoadPriority(
        const std::string &tensorName,
        const std::vector<std::pair<std::string, DataType>> &) const {
        // TP retains its existing expert/replica groups (priorities <= 0).
        // This last serial group still completes before parallel host experts.
        if (IsStreamingHybridBackboneWeight(tensorName))
            return threadTpState ? 1 : -block_cnt - 2;
        const int layer = StreamingThreadTpExpertLayer(tensorName);
        if (layer >= 0)
            return layer - block_cnt;
        const int replicaLayer = StreamingThreadTpReplicaLayer(tensorName);
        if (replicaLayer < 0)
            return 0;
        return replicaLayer == block_cnt ? -block_cnt - 1 : replicaLayer - block_cnt;
    }

    bool Qwen4ExpModel::ShouldLoadWeightSeriallyBeforeOthers(
        const std::string &tensorName,
        const std::vector<std::pair<std::string, DataType>> &) const {
        return IsStreamingHybridBackboneWeight(tensorName) ||
               StreamingThreadTpExpertLayer(tensorName) >= 0 ||
               StreamingThreadTpReplicaLayer(tensorName) >= 0;
    }

    void Qwen4ExpModel::OnWeightLoadGroupStarted(const std::set<std::string> &names) {
        loadingHybridBackbone = !names.empty() &&
            IsStreamingHybridBackboneWeight(*names.begin());
        if (loadingHybridBackbone || !threadTpState) return;
        int &current = threadTpState->loadingExpertLayer;
        current = -1;
        threadTpState->loadingReplicas.clear();
        for (const auto &name : names) {
            if (StreamingThreadTpReplicaLayer(name) >= 0) {
                threadTpState->loadingReplicas.push_back(name);
            }
            const int layer = StreamingThreadTpExpertLayer(name);
            if (layer < 0)
                continue;
            AssertInFastLLM(current < 0 || current == layer,
                            "Qwen4 TP expert load group contains multiple layers.");
            current = layer;
        }
    }

    void Qwen4ExpModel::OnWeightLoadGroupFinished() {
        if (loadingHybridBackbone) {
            FinishHybridBackboneLoad();
            return;
        }
        if (!threadTpState) return;
#ifdef USE_CUDA
        if (threadTpState->loadingExpertLayer < 0 && threadTpState->loadingReplicas.empty())
            return;
        const int layer = std::exchange(threadTpState->loadingExpertLayer, -1);
        std::vector<std::string> replicas;
        replicas.swap(threadTpState->loadingReplicas);
        auto &devices = threadTpState->devices;
        Qwen4CudaDeviceGuard deviceGuard;
        // The loader has joined all readers and finished gate/up merging.
        // Upload one layer before reading the next; the parent owns the shards
        // until PrepareThreadTp transfers them to rank models. Splitting again
        // there reuses these shards without retaining or rereading CPU payloads.
        bool handledPackedLayer = false;
        if (layer >= 0) {
            const std::string layerPrefix =
                layer == block_cnt
                    ? kQwen4MtpExpertPrefix
                    : languagePrefix + "layers." + std::to_string(layer) + ".mlp.experts.";
            auto packedGateIt = weight.weight.find(layerPrefix + "gate_up_proj");
            auto packedDownIt = weight.weight.find(layerPrefix + "down_proj");
            if (packedGateIt != weight.weight.end() || packedDownIt != weight.weight.end()) {
                AssertInFastLLM(packedGateIt != weight.weight.end() &&
                                packedDownIt != weight.weight.end(),
                                "Qwen4 TP packed expert layer is missing gate_up_proj or down_proj.");
                Qwen4StreamPackedTpExperts(packedGateIt->second, packedDownIt->second, devices,
                                           layer, block_cnt, num_experts,
                                           layer < block_cnt && threadTpState->routedExpertEp2);
                handledPackedLayer = true;
            }
        }
        for (int expert = 0; layer >= 0 && !handledPackedLayer && expert < num_experts; ++expert) {
            const std::string prefix =
                (layer == block_cnt
                     ? kQwen4MtpExpertPrefix
                     : languagePrefix + "layers." + std::to_string(layer) + ".mlp.experts.") +
                std::to_string(expert) + ".";
            Data &gate = weight.weight.at(prefix + "gateup_proj.weight");
            Data &down = weight.weight.at(prefix + "down_proj.weight");
            AssertInFastLLM(gate.dims.size() == 2 && down.dims.size() == 2,
                            "Qwen4 TP streaming expert has an invalid shape.");
            for (int axis : {0, 1}) {
                Data &source = axis == 0 ? gate : down;
                Qwen4SplitTpExpert(prefix + (axis == 0 ? "gateup_proj.weight" : "down_proj.weight"),
                                   source, down, devices, axis, std::min(layer, block_cnt - 1), false, expert,
                                   layer < block_cnt && threadTpState->routedExpertEp2);
            }
        }
        for (const std::string &name : replicas) {
            Data &source = weight.weight.at(name);
            Qwen4StreamTpReplica(source, devices);
        }
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
#endif
    }

    void Qwen4ExpModel::InitThreadTp() {
#ifdef USE_CUDA
        if (threadTpRank >= 0 || threadTpState)
            return;
        const char *ep = std::getenv("FASTLLM_EP");
        const bool ep2 = ep && std::strcmp(ep, "2") == 0;
        if (ep && *ep && std::strcmp(ep, "1") != 0 && !ep2)
            throw std::invalid_argument("Qwen4 --ep supports 1 (MoE TP) or 2 (NVFP4 expert parallel)");
        const char *env = std::getenv("FASTLLM_TP");
        if (env == nullptr || *env == 0) {
            if (ep2) throw std::invalid_argument("Qwen4 --ep 2 requires exactly 2 TP devices");
            return;
        }
        std::string spec(env);
        std::vector<int> devices;
        std::map<int, int> ratios;
        const int deviceCount = FastllmCudaGetDeviceCount();
        if (spec == "auto" || spec == "true" || spec == "on" || spec == "1") {
            for (int d = 0; d < deviceCount; ++d)
                devices.push_back(d);
        } else {
            const std::string type = spec.find("multicuda") == 0 ? "multicuda" : "cuda";
            if (spec.find(type) != 0)
                spec = type + ":" + spec;
            devices = ParseDeviceIds(spec, type, ratios);
        }
        for (int d : devices) {
            AssertInFastLLM(d >= 0 && d < deviceCount, "Qwen4 TP has an invalid CUDA device.");
            AssertInFastLLM(!ratios.count(d) || ratios[d] == 1,
                            "Qwen4 TP currently requires equal device ratios.");
        }
        AssertInFastLLM(std::set<int>(devices.begin(), devices.end()).size() == devices.size(),
                        "Qwen4 TP device IDs must be unique.");
        if (ep2 && devices.size() != 2)
            throw std::invalid_argument("Qwen4 --ep 2 requires exactly 2 TP devices");
        if (devices.size() <= 1)
            return;
        AssertInFastLLM(Qwen4CudaOnlyDeviceMap(deviceMap), "Qwen4 TP requires CUDA dense weights.");
        const int count = devices.size();
        AssertInFastLLM(num_k_heads % count == 0 && num_v_heads % count == 0 &&
                            num_attention_heads % count == 0 &&
                            (num_key_value_heads % count == 0 || count % num_key_value_heads == 0),
                        "Qwen4 TP degree must divide query and linear attention heads.");
        AssertInFastLLM(!GetKVCacheInCPU(), "Qwen4 TP requires CUDA KV caches.");
        threadTpState.reset(new ThreadTpState());
        threadTpState->devices = std::move(devices);
        threadTpState->prefillPleUpload.resize(threadTpState->devices.size());
        threadTpState->hybrid.Init(*this, threadTpState->devices);
        if (ep2 && (threadTpState->hybrid.hostMoe || num_experts % 2))
            throw std::invalid_argument("Qwen4 --ep 2 requires an even number of routed experts, all on GPU");
        threadTpState->routedExpertEp2 = ep2;
#ifndef USE_ROCM
        threadTpState->mtpGpuExperts = Qwen4MtpDraftsPerStep() > 0;
#endif
#endif
    }

    std::function<bool(const std::string &)> Qwen4ExpModel::GetHalfProjectionFilter(DataType format) const {
#if defined(USE_CUDA) && !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (format != FP8_E4M3 || embed_dim != 2048 || hcCount != 4 || hcLowRank != 256 ||
            (!dflash && !(threadTpState && threadTpState->mtpGpuExperts))) return {};
        std::vector<int> devices;
        if (threadTpState) {
            const auto &tp = *threadTpState;
            if ((tp.devices.size() != 2 && tp.devices.size() != 4) ||
                tp.hybrid.hostMoe || tp.attentionDp2 || tp.routedExpertEp2) return {};
            devices = tp.devices;
        } else {
            if (deviceMap.size() != 1 || !Qwen4CudaOnlyDeviceMap(deviceMap) ||
                !Qwen4CudaOnlyDeviceMap(moeDeviceMap) || !Qwen4CudaOnlyDeviceMap(layeredMoeDeviceMap))
                return {};
            std::map<int, int> ratios;
            devices = ParseDeviceIds(deviceMap.begin()->first, "cuda", ratios);
            if (devices.empty()) devices.push_back(0);
            if (devices.size() != 1 || devices.front() < 0 || devices.front() >= FastllmCudaGetDeviceCount()) return {};
        }
        if (!qwen4::DecodeFusion::NeedsHalfProjections(devices, format)) return {};
        // Attention consumes block FP8 directly. The other fused projections
        // need the same quantized values in half layout before TP sharding.
        return [draftHead = bool(dflash), prefix = languagePrefix](const std::string &name) {
            return (draftHead && name == "lm_head.weight") || Qwen4StartsWith(name, "dflash.layers.") ||
                Qwen4StartsWith(name, "mtp.") || (Qwen4StartsWith(name, prefix) &&
                name.find(".linear_attn.") == std::string::npos && name.find(".self_attn.") == std::string::npos);
        };
#else
        return {};
#endif
    }

    bool Qwen4ExpModel::ShouldDelaySpecialWeightCudaMove(const std::string &) const {
        // Splitting directly from host storage avoids loading all experts on rank 0.
        return threadTpState != nullptr;
    }

    int Qwen4ExpModel::SplitThreadTpWeight(const std::string &name, Data &source) {
#ifdef USE_CUDA
        auto &tp = *threadTpState;
        auto &devices = tp.devices;
        const int count = devices.size();
        constexpr char expertTag[] = ".mlp.experts.";
        const size_t expertPos = name.find(expertTag);
        const bool expertWeight = expertPos != std::string::npos;
        if (tp.attentionDp2 && !expertWeight && name.find(".mlp.shared_expert.") == std::string::npos)
            return -1;
        const bool mtpExpert = expertWeight && name.rfind("mtp.", 0) == 0;
        const int expertLayer = expertWeight ? (mtpExpert ? block_cnt - 1 :
            std::atoi(name.c_str() + name.find("layers.") + 7)) : -1;
        auto equalScheme = [&](int width, int parts = 1) {
            AssertInFastLLM(width % count == 0, "Qwen4 TP weight dimension is not divisible.");
            DivisionScheme result;
            for (int r = 0; r < count; ++r) {
                for (int part = 0; part < parts; ++part)
                    result[devices[r]].push_back(
                        {part * width + width * r / count, part * width + width * (r + 1) / count});
            }
            return result;
        };
        DivisionScheme scheme;
        int axis = -1;
        const bool linear = name.find(".linear_attn.") != std::string::npos;
        const bool full = name.find(".self_attn.") != std::string::npos &&
                          name.find(".indexer.") == std::string::npos;
        auto canSplitFp8Head = [&]() {
            if (source.dataType != FP8_E4M3 || source.IsRepacked ||
                source.blockK <= 0 || source.blockM <= 0) return false;
            for (int r = 1; r < count; ++r) {
                if (qwen4_tp::VocabRange(source.dims[0], count, r).first % source.blockK) return false;
            }
            return true;
        };
        int packedLayer = -1;
        bool packedIsGate = false;
        if (Qwen4ParsePackedExpertName(name, languagePrefix, block_cnt, packedLayer, packedIsGate)) {
            if (!source.multiDeviceData) {
                const std::string layerPrefix = packedLayer == block_cnt
                    ? kQwen4MtpExpertPrefix
                    : languagePrefix + "layers." + std::to_string(packedLayer) + ".mlp.experts.";
                Qwen4StreamPackedTpExperts(
                    weight.weight.at(layerPrefix + "gate_up_proj"),
                    weight.weight.at(layerPrefix + "down_proj"),
                    devices, packedLayer, block_cnt, num_experts,
                    packedLayer < block_cnt && tp.routedExpertEp2);
            }
            return -1;
        }
        if (name == "lm_head.weight" && source.dims.size() == 2 &&
            (source.dataType == DataType::FLOAT16 ||
             source.dataType == DataType::BFLOAT16 ||
             (source.dataType == NVFP4_BLOCK_16 && !source.IsRepacked) ||
             canSplitFp8Head() ||
             (source.dataType == DataType::DATA_GGUF_FORMAT && source.ggmlType >= 0 &&
              !source.IsRepacked)) &&
            source.dims[0] / 256 >= count && source.dims[0] <= (1 << 24)) {
            // Row sharding preserves each logit's native GEMV arithmetic,
            // including packed GGUF rows, without replicating the head.
            axis = 0;
            tp.vocabSize = source.dims[0];
            tp.topCandidates.resize(count);
#ifdef USE_CUDA
            tp.verifyTopKHostPtrs.assign(count, nullptr);
            tp.verifyTopKBaseOffsets.assign(count, 0);
#endif
            tp.topProbabilities.resize(count);
            tp.shardLogits.resize(count);
            // Select the draft rows while the canonical full target head
            // is still available. Partition by subset row, preserving
            // TopK lane order and balancing even a skewed token list.
            if (Qwen4MtpDraftsPerStep() > 0) PrepareMtpDraftSubsetHead();
            for (int r = 0; r < count; ++r) {
                scheme[devices[r]] = {qwen4_tp::VocabRange(tp.vocabSize, count, r)};
            }
        } else if (linear) {
            const int vd = num_v_heads * head_v_dim;
            if (name.find("in_proj_qkv.weight") != std::string::npos ||
                name.find("conv1d.weight") != std::string::npos) {
                const int kd = num_k_heads * head_k_dim;
                for (int r = 0; r < count; ++r) {
                    scheme[devices[r]] = {{kd * r / count, kd * (r + 1) / count},
                                         {kd + kd * r / count, kd + kd * (r + 1) / count},
                                         {2 * kd + vd * r / count, 2 * kd + vd * (r + 1) / count}};
                }
                axis = 0;
            } else if (name.find("out_proj.weight") != std::string::npos) {
                // Packed GGUF columns retain tiled [value, key] heads.
                // Each rank takes its key-head interval from every value group.
                scheme = ggufWeightsRestored && source.dataType == DataType::DATA_GGUF_FORMAT &&
                                 source.isGGUFData
                             ? equalScheme(num_k_heads * head_v_dim, num_v_heads / num_k_heads)
                             : equalScheme(vd);
                axis = 1;
            } else if (name.find("in_proj_z.weight") != std::string::npos) {
                scheme = equalScheme(vd);
                axis = 0;
            } else if (name.find("in_proj_a.weight") != std::string::npos ||
                       name.find("in_proj_b.weight") != std::string::npos ||
                       name.find("A_log") != std::string::npos ||
                       name.find("dt_bias") != std::string::npos) {
                scheme = equalScheme(num_v_heads);
                axis = 0;
            }
        } else if (full) {
            if (name.find("q_proj.weight") != std::string::npos) {
                scheme = equalScheme(num_attention_heads * head_dim * 2);
                axis = 0;
            } else if (name.find("o_proj.weight") != std::string::npos) {
                scheme = equalScheme(num_attention_heads * head_dim);
                axis = 1;
            } else if (name.find("k_proj.weight") != std::string::npos ||
                       name.find("v_proj.weight") != std::string::npos) {
                for (int r = 0; r < count; ++r) {
                    int first = r * num_attention_heads / count /
                                (num_attention_heads / num_key_value_heads);
                    int heads = std::max(1, num_key_value_heads / count);
                    scheme[devices[r]] = {{first * head_dim, (first + heads) * head_dim}};
                }
                axis = 0;
            }
        } else if (name.find(".mlp.") != std::string::npos) {
            if (name.find("gateup_proj.weight") != std::string::npos) {
                axis = 0;
            } else if (name.find("down_proj.weight") != std::string::npos) {
                axis = 1;
            }
            if (axis >= 0 && expertWeight) {
                const std::string downName =
                    axis == 1 ? name
                              : name.substr(0, name.size() -
                                                   std::string("gateup_proj.weight").size()) +
                                    "down_proj.weight";
                const int expertId = std::atoi(name.c_str() + expertPos + sizeof(expertTag) - 1);
                Qwen4SplitTpExpert(name, source, weight.weight.at(downName), devices, axis,
                                   expertLayer, source.dataType == DataType::NVFP4_BLOCK_16_E4M3, expertId,
                                   !mtpExpert && tp.routedExpertEp2);
                return axis;
            } else if (axis >= 0) {
                scheme = axis == 0 ? equalScheme(source.dims[0] / 2, 2)
                                   : equalScheme(source.dims[1]);
            }
        }
        if (axis >= 0) {
            if (source.dims.size() != 2)
                source.Reshape({source.dims[0], (int)source.Count(1)});
            Data bias;
            // Explicit head ranges must not be rotated by layer balancing.
            bool direct = source.dataType == DataType::NVFP4_BLOCK_16_E4M3;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
            // These short-lived source shards will be replaced by contiguous
            // slices. Mixing them into permanent weight slabs would pin both.
            direct |= tp.hasDFlash && !tp.hybrid.hostMoe && GetFastllmEnv().cudaGraph &&
                source.dataType == FLOAT16 && axis == 0 &&
                ((linear && name.find(".in_proj_") != std::string::npos) ||
                 (full && (Qwen4EndsWith(name, ".q_proj.weight") ||
                           Qwen4EndsWith(name, ".k_proj.weight") || Qwen4EndsWith(name, ".v_proj.weight"))));
#endif
            AssertInFastLLM(
                SplitMultiCudaWeight(source, bias, devices, scheme, axis, true, direct),
                "Qwen4 TP failed to split " + name);
        }
        return axis;
#else
        return -1;
#endif
    }

    void Qwen4ExpModel::StreamHybridThreadTpWeight(const std::string &name, Data &source) {
#ifdef USE_CUDA
        // The MTP subset head and DFlash NVFP4 draft head need the full host head before splitting.
        if (name == "lm_head.weight" && (Qwen4MtpDraftsPerStep() > 0 || dflash != nullptr)) return;
        if (SplitThreadTpWeight(name, source) < 0)
            Qwen4StreamTpReplica(source, threadTpState->devices);
#endif
    }

    void Qwen4ExpModel::PrepareThreadTp() {
#ifdef USE_CUDA
        ThreadTpState &tp = *threadTpState;
        if (!tp.ranks.empty())
            return;
        auto &devices = tp.devices;
        const int count = devices.size();
        PrepareWeights();
        tp.hybrid.workerCpus = HybridWorkerCpuSets(devices);
        tp.votes.resize(count);
        tp.draftCandidates.resize(count);
        tp.topProbabilities.resize(count);
        AssertInFastLLM(FastllmInitNccl(devices), "Qwen4 TP NCCL initialization failed.");
        bool canReduceBF16 = count == 2 || count == 4;
#ifndef USE_ROCM
        // Prepare capabilities once, then select them per forward. A
        // cache-backed rank can lose all of these fast paths on a page claim.
        const bool canReside = !tp.hybrid.hostMoe || (MoeCudaCacheRequested() && !kvMemConfig.enabled);
        if (canReside) qwen4::PrepareLargePeerReduction(devices);
        const bool denseTp = canReside && !tp.attentionDp2 && dataType == FLOAT16;
        tp.parallelPrefill = denseTp;
        tp.fusedMtp = denseTp && tp.mtpGpuExperts;
        tp.peerMtp = tp.fusedMtp;
#endif
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            canReduceBF16 = canReduceBF16 && qwen4::SupportsBFloat16Reduction();
#ifndef USE_ROCM
            const auto policy = qwen4::DecodeFusion::Current();
            tp.parallelPrefill = tp.parallelPrefill && policy.parallelPrefill(count);
            tp.fusedMtp = tp.fusedMtp && policy.fusedMtp(count);
            tp.peerMtp = tp.peerMtp && tp.fusedMtp && policy.peerMtpSampling(count);
#endif
            AssertInFastLLM(FastllmCudaGraphPrepareCaptureDevice(),
                            "Qwen4 TP could not prepare CUDA graph device storage.");
        }
        tp.bf16MoeReduce = canReduceBF16 && (useCustomMoeAtype ? moeAtype : dataType) == BFLOAT16;
        // The prefill merge accumulates in FP32 and rounds once for transport.
        tp.bf16PrefillMoeReduce = canReduceBF16 && (!useCustomMoeAtype || moeAtype == BFLOAT16);
        for (int rank = 0; rank < count; ++rank) {
            auto model = std::unique_ptr<Qwen4ExpModel>(new Qwen4ExpModel());
            model->threadTpRank = rank;
            model->threadTpOwner = &tp;
            model->weight.dicts = weight.dicts;
            model->InitParams();
            // The loader also reads stop IDs from generation/tokenizer config.
            // Rank-local InitParams alone does not recover those IDs.
            model->eos_token_id = eos_token_id;
            model->eos_token_ids = eos_token_ids;
            model->dataType = dataType;
            model->nvfp4Prefill = nvfp4Prefill;
            model->kvCacheDataType = kvCacheDataType;
            model->maxBatch = maxBatch;
            model->max_positions = max_positions;
            model->kvMemConfig = kvMemConfig;
            const int attnWidth = tp.attentionDp2 ? 1 : count;
            model->num_k_heads = num_k_heads / attnWidth;
            model->num_v_heads = num_v_heads / attnWidth;
            model->num_attention_heads = num_attention_heads / attnWidth;
            model->num_key_value_heads = std::max(1, num_key_value_heads / attnWidth);
            model->deviceMap = {{"cuda:" + std::to_string(devices[rank]), 1}};
            // Preserve the layer boundaries, but execute every CUDA expert
            // shard on its own rank's device. Host layers retain their policy.
            auto localMoeMap = [&](const std::map<std::string, int> &source) {
                std::map<std::string, int> result;
                for (const auto &item : source) {
                    if (item.second <= 0)
                        continue;
                    const bool cuda = item.first == "cuda" || item.first.rfind("cuda:", 0) == 0;
                    result[cuda ? model->deviceMap.begin()->first : item.first] += item.second;
                }
                return result;
            };
            model->moeDeviceMap = localMoeMap(moeDeviceMap);
            model->layeredMoeDeviceMap = localMoeMap(layeredMoeDeviceMap);
            model->moeDeviceLayers = moeDeviceLayers;
            model->InitExecutionMode();
            model->ngramDevice = ngramDevice;
            model->pleNgramDiskWeight = pleNgramDiskWeight;
            model->pleNgramDiskWeight.isFake = true;
            model->pleDiskReader = pleDiskReader;
            model->qsaKeyNormValues = qsaKeyNormValues;
            model->preparedWeights.store(true, std::memory_order_release); // Parent already applied norm offsets.
            model->weights.assign(block_cnt, std::vector<Data *>(2 + 2 * num_experts, nullptr));
            model->biass = model->weights;
            if (tp.hybrid.hybridEp) {
                model->hybridEpRank = rank;
                model->hybridEpWorld = count;
            }
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (tp.hybrid.hostMoeLayers[layer]) {
                    if (tp.hybrid.hybridEp) {
                        model->weights[layer] = tp.hybrid.hybridEpWeights[rank][layer];
                        model->biass[layer].assign(model->weights[layer].size(), nullptr);
                        continue;
                    }
                    // The parent outlives its ranks and owns NUMA registration.
                    // EP shares the unsplit tables; its NUMA subset runs once.
                    model->weights[layer] = weights[layer];
                    model->biass[layer] = biass[layer];
                    continue;
                }
                for (int expert = 0; expert < num_experts; ++expert) {
                    const std::string prefix = languagePrefix + "layers." + std::to_string(layer) +
                                               ".mlp.experts." + std::to_string(expert) + ".";
                    model->weights[layer][2 + 2 * expert] =
                        &model->weight[prefix + "gateup_proj.weight"];
                    model->weights[layer][3 + 2 * expert] =
                        &model->weight[prefix + "down_proj.weight"];
                }
            }
            if (Qwen4MtpDraftsPerStep() > 0) {
                model->mtpWeightsStatus.store(mtpWeightsStatus.load());
                model->mtpMoeWeights.assign(2 + 2 * num_experts, nullptr);
                model->mtpMoeBiass = model->mtpMoeWeights;
                if (tp.hybrid.hostMoeLayers.back() && !tp.mtpGpuExperts) {
                    model->mtpMoeWeights = mtpMoeWeights;
                    model->mtpMoeBiass = mtpMoeBiass;
                } else {
                    for (int expert = 0; expert < num_experts; ++expert) {
                        const std::string prefix =
                            kQwen4MtpExpertPrefix + std::to_string(expert) + ".";
                        model->mtpMoeWeights[2 + 2 * expert] =
                            &model->weight[prefix + "gateup_proj.weight"];
                        model->mtpMoeWeights[3 + 2 * expert] =
                            &model->weight[prefix + "down_proj.weight"];
                    }
                }
            }
            if (rank > 0 && !tp.attentionDp2) model->dflash.reset();
            tp.ranks.push_back(std::move(model));
        }
        if (tp.peerMtp) {
            tp.draftGraphs.resize(count);
            tp.draftShards.resize(count);
            tp.verifyShards.resize(count);
            tp.pendingDraft.slots.resize(count);
        }
        bool tp2DraftHead = false;
        if (dflash) {
            tp.hasDFlash = true;
            tp.dflashLookahead = dflash->Lookahead();
        }
        if (dflash && !tp.attentionDp2) {
            if (!tp.ranks[0]->dflash) {
                tp.ranks[0]->dflash = std::move(this->dflash);
            }
            const size_t draftRows = size_t(std::max(1, maxBatch)) * tp.dflashLookahead;
#ifndef USE_ROCM
            if ((devices.size() == 2 || devices.size() == 4) && qwen4::DecodeFusion::Current().peerTransport()) {
                tp2DraftHead = qwen4::TryInitPeerDraftHead(
                    devices, draftRows, embed_dim, tp.ranks[0]->dflash->SelectorTopK());
            }
#endif
            if (!tp2DraftHead && devices.size() == 2) {
                tp2DraftHead = FastllmInitTP2DraftHead(
                    devices[0], devices[1], draftRows, embed_dim, tp.ranks[0]->dflash->SelectorTopK());
            }
            tp.ranks[0]->dflash->BindForTpRank0(*this, devices[0], tp2DraftHead, devices);
            std::printf("[Qwen4 TP] DFlash2 bound on rank 0 (cuda:%d, lookahead=%d, tp_head=%d, world=%zu).\n",
                        devices[0], tp.dflashLookahead, tp2DraftHead ? 1 : 0, devices.size());
            std::fflush(stdout);
        }
        std::map<int, int> compactLayerCounts;
        // WeightMap uses an unordered_map. Sorting is essential for the per-layer
        // consolidation below to bound the number of live source allocations.
        std::vector<std::string> names;
        for (const auto &item : weight.weight)
            names.push_back(item.first);
        std::sort(names.begin(), names.end());
        for (const std::string &name : names) {
            Data &source = weight.weight.at(name);
            if (tp.attentionDp2 && tp.hasDFlash && name.rfind("dflash.", 0) == 0) {
                source.ToDevice(CPU);
                for (int r = 0; r < count; ++r)
                    Qwen4CopyTpReplica(source, tp.ranks[r]->weight[name], devices[r]);
                source.FreeSpace();
                continue;
            }
            if (name.find(languagePrefix) != 0 && name != "lm_head.weight" &&
                name.find("mtp.") != 0)
                continue;
            if (source.dims.empty())
                continue;
            const bool expertWeight = name.find(".mlp.experts.") != std::string::npos;
            const bool mtpExpert = expertWeight && name.rfind("mtp.", 0) == 0;
            const int expertLayer = expertWeight ? (mtpExpert ? block_cnt - 1 :
                std::atoi(name.c_str() + name.find("layers.") + 7)) : -1;
            if (expertWeight && tp.hybrid.hostMoeLayers.at(expertLayer) &&
                !(mtpExpert && tp.mtpGpuExperts)) {
                // Keep the original host layout and NUMA weight registrations.
                continue;
            }
            // Host lookup weights are immutable and can be shared by ranks.
            // Respect the embedding policy before allocating any GPU copies:
            // moving them back during the first forward is too late to avoid
            // exhausting memory while preparing large resident checkpoints.
            const bool hostEmbedding = name == languagePrefix + "embed_tokens.weight" && qwen4::TpUsesHostEmbedding();
            if (hostEmbedding)
                source.ToDevice(DataDevice::CPU);
            if (hostEmbedding ||
                name.find(".ple.ple_embedding.ngram_embedding.") != std::string::npos) {
                for (auto &model : tp.ranks) {
                    Data &local = model->weight[name];
                    local = source;
                    local.isFake = true;
                    local.lockInCPU = true;
                }
                if (hostEmbedding) PrepareMappedEmbedding(devices);
                continue;
            }
            const std::vector<int> originalDims = source.dims;
            int packedExpertLayer = -1;
            bool packedExpertIsGate = false;
            const bool isPacked3DExpert = Qwen4ParsePackedExpertName(
                name, languagePrefix, block_cnt, packedExpertLayer, packedExpertIsGate);
            const int axis = SplitThreadTpWeight(name, source);
            if (source.multiDeviceData) {
                // Both split weights and streamed replicas transfer their
                // allocations to ranks without a CPU round trip.
                for (int r = 0; r < count; ++r) {
                    Data *shard = source.multiDeviceDatas.at(devices[r]);
                    Data &local = tp.ranks[r]->weight[name];
                    local = *shard; // Transfer allocation ownership to the rank.
                    shard->isFake = true;
                    local.ClearTensorParallelLayout();
                    if (axis >= 0 && originalDims.size() != 2) {
                        std::vector<int> dims = originalDims;
                        dims[0] = local.dims[0];
                        local.Reshape(dims);
                    }
                    if (isPacked3DExpert) {
                        AssertInFastLLM(local.dims.size() == 3 && local.dims[0] == num_experts &&
                                        local.dataDevice == DataDevice::CUDA && local.cudaData != nullptr,
                                        "Qwen4 TP packed expert shard has invalid GPU layout.");
                        const std::string layerPrefix = packedExpertLayer == block_cnt
                            ? kQwen4MtpExpertPrefix
                            : languagePrefix + "layers." + std::to_string(packedExpertLayer) + ".mlp.experts.";
                        const std::string suffix = packedExpertIsGate ? ".gateup_proj.weight" : ".down_proj.weight";
                        const size_t expertBytes = local.GetBytes() / size_t(num_experts);
                        for (int e = 0; e < num_experts; ++e) {
                            const std::string viewName = layerPrefix + std::to_string(e) + suffix;
                            Data &view = tp.ranks[r]->weight[viewName];
                            view.FreeSpace();
                            view.dataType = local.dataType;
                            view.UpdateUnitSize();
                            view.Resize({local.dims[1], local.dims[2]});
                            view.dataDevice = DataDevice::CUDA;
                            view.dataDeviceIds = {devices[r]};
                            view.isFake = true;
                            view.isModelWeight = true;
                            view.weightType = WeightType::LINEAR;
                            view.name = viewName;
                            view.cudaData = static_cast<uint8_t *>(local.cudaData) + expertBytes * size_t(e);
                        }
                    }
                }
            } else {
                source.ToDevice(DataDevice::CPU);
                for (int r = 0; r < count; ++r) {
                    Qwen4CopyTpReplica(source, tp.ranks[r]->weight[name], devices[r]);
                }
                // Rank-local copies own their CUDA storage. Host lookup tables
                // shared by reference took the early continue above; no rank
                // needs this replicated weight's parent CPU payload anymore.
                source.FreeSpace();
            }
            const bool residentFp8 = !mtpExpert && source.dataType == FP8_E4M3 && dataType == FLOAT16 &&
                !tp.hybrid.hostMoe && !tp.routedExpertEp2;
            if (expertWeight && (source.dataType == NVFP4_BLOCK_16_E4M3 || residentFp8)) {
                const int layer = mtpExpert ? block_cnt : expertLayer;
                if (++compactLayerCounts[layer] == num_experts * 2) {
                    // Repack each layer immediately to release small source
                    // allocations before their CUDA page overhead exhausts memory.
                    for (int r = 0; r < count; ++r) {
                        FastllmCudaSetDevice(devices[r]);
                        auto &experts =
                            mtpExpert ? tp.ranks[r]->mtpMoeWeights : tp.ranks[r]->weights[layer];
                        if (experts[2]->dims[0] == 0)
                            continue;
                        if (residentFp8) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                            PrepareCudaBlockFp8MarlinMoe(experts.data(), experts.size());
#endif
                            continue;
                        }
                        AssertInFastLLM(
                            FastllmCudaPrepareNVFP4E4M3Moe(experts.data(), experts.size()),
                            "Qwen4 TP could not prepare compact NVFP4 layer " +
                                std::to_string(layer));
                    }
                }
            }
        }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (tp.hasDFlash && !tp.hybrid.hostMoe && GetFastllmEnv().cudaGraph) {
            // Keep the same FP16 shards for single projections and packed GEMM.
            // The parent's shard descriptors are non-owning aliases of the ranks.
            for (int r = 0; r < count; ++r) {
                const int device = devices[r];
                FastllmCudaSetDevice(device);
                auto pack = [&](const std::string &prefix, std::initializer_list<const char *> names) {
                    Data *local[4], *aliases[4];
                    int n = 0;
                    for (const char *part : names) {
                        const auto name = prefix + part + ".weight";
                        auto source = weight.weight.find(name), shard = tp.ranks[r]->weight.weight.find(name);
                        if (source == weight.weight.end() || shard == tp.ranks[r]->weight.weight.end()) return;
                        auto alias = source->second.multiDeviceDatas.find(device);
                        if (alias == source->second.multiDeviceDatas.end() || !alias->second ||
                            !alias->second->isFake || alias->second->cudaData != shard->second.cudaData ||
                            source->second.cudaData == shard->second.cudaData) return;
                        local[n] = &shard->second;
                        aliases[n++] = alias->second;
                    }
                    if (FastllmCudaCoalesceHalfWeights(local, n))
                        for (int i = 0; i < n; ++i) aliases[i]->cudaData = local[i]->cudaData;
                };
                for (int layer = 0; layer < block_cnt; ++layer) {
                    const auto path = languagePrefix + "layers." + std::to_string(layer);
                    if (IsLinearAttentionLayer(layer))
                        pack(path + ".linear_attn.", {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"});
                    else
                        pack(path + ".self_attn.", {"q_proj", "k_proj", "v_proj"});
                }
            }
        }
#endif
        if (tp.attentionDp2 && tp.hasDFlash) {
            for (int r = 0; r < count; ++r) {
                auto &local = *tp.ranks[r];
                local.dflash->BindForTpRank0(local, devices[r]);
                local.dflash->BindEmbedding(local, devices[r]);
            }
            std::printf("[Qwen4 DP2/EP2] DFlash2 on both attention owners, lookahead=%d.\n", tp.dflashLookahead);
        } else if (tp.hasDFlash && tp.ranks[0]->dflash) {
            tp.ranks[0]->dflash->BindEmbedding(*tp.ranks[0], devices[0]);
            if (tp2DraftHead) {
                std::vector<Data*> headShards;
                headShards.reserve(devices.size());
                for (size_t r = 0; r < devices.size(); ++r) {
                    headShards.push_back(&tp.ranks[r]->weight["lm_head.weight"]);
                }
                tp.ranks[0]->dflash->BindTp2DraftHeads(devices, headShards);
            }
        }
        for (auto &rank : tp.ranks) {
            rank->PrepareMoEExecutionPlans();
            if (tp.attentionDp2) {
                rank->attentionDpRank = rank->threadTpRank;
                rank->attentionDpExpertGroup = &tp;
                if (tp.hasDFlash) rank->threadTpOwner = nullptr;
                rank->threadTpRank = -1; // Rank-local dense layers and request state.
            }
        }
        FastllmCudaSetDevice(devices.front());
#if defined(__GLIBC__)
        // Return released TP source allocations before prefill warmup peaks.
        malloc_trim(0);
#endif
        const auto &rank = *tp.ranks.front();
        std::printf("[Qwen4 %s] %d ranks ready (linear heads %d/%d, Q/KV heads %d/%d per rank).\n",
                    tp.attentionDp2 ? "DP2/EP2" : "TP", count, rank.num_k_heads, rank.num_v_heads,
                    rank.num_attention_heads, rank.num_key_value_heads);
        std::fflush(stdout);
#endif
    }

    thread_local bool qwen4SpReduceScatter = false;

    int Qwen4ExpModel::ThreadTpWorldSize() const {
        return (threadTpRank >= 0 && threadTpOwner != nullptr)
            ? (int)threadTpOwner->devices.size() : 0;
    }

    bool Qwen4ExpModel::ThreadTpExchangeQsaSlices(Data &selected, const std::vector<int> &rowStarts,
                                                  const std::vector<int> &rowCounts) {
#ifdef USE_CUDA
        if (threadTpRank < 0 || !threadTpOwner) return false;
        const int tpSize = (int)threadTpOwner->devices.size();
        if (tpSize < 2 || (int)rowStarts.size() != tpSize || (int)rowCounts.size() != tpSize ||
            selected.dataDevice != DataDevice::CUDA || selected.cudaData == nullptr ||
            selected.dataType != DataType::INT32 || selected.dims.size() != 2) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        const size_t rowBytes = (size_t)selected.dims[1] * sizeof(int32_t);
#ifndef USE_ROCM
        if (tpSize == 2 &&
            FastllmTryTP2DirectP2PExchangeSlices(
                selected.cudaData,
                (size_t)rowStarts[0] * rowBytes, (size_t)rowCounts[0] * rowBytes,
                (size_t)rowStarts[1] * rowBytes, (size_t)rowCounts[1] * rowBytes,
                device)) {
            return true;
        }
#endif
        std::vector<int> elemCounts(tpSize);
        for (int r = 0; r < tpSize; ++r) elemCounts[r] = rowCounts[r] * selected.dims[1];
        return FastllmNcclAllGatherVInplace(selected.cudaData, elemCounts, DataType::INT32, device);
#else
        (void)selected; (void)rowStarts; (void)rowCounts;
        return false;
#endif
    }

    bool Qwen4ExpModel::ThreadTpReduceScatterRows(Data &data, const fastllm::TpPrefillCombine &combine) {
#ifdef USE_CUDA
        if (threadTpRank < 0 || !threadTpOwner) return false;
        const int tpSize = (int)threadTpOwner->devices.size();
        if ((tpSize != 2 && !(tpSize == 4 && threadTpOwner->parallelPrefill && !combine)) ||
            data.dataDevice != DataDevice::CUDA || data.cudaData == nullptr ||
            data.dims.size() != 3 || data.dims[0] != 1 || data.dims[1] < tpSize ||
            data.Count(0) > std::numeric_limits<int>::max()) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        const int rows = data.dims[1];
        const bool uneven = rows % tpSize != 0;
        if (uneven && (tpSize != 2 || combine)) return false;
        const int first = ThreadTpState::RowStart(rows, tpSize, threadTpRank);
        const int localRows = ThreadTpState::RowStart(rows, tpSize, threadTpRank + 1) - first;
        const int cols = data.dims[2];
        Data local;
        Qwen4PrefillTemporaries({&local});
        local.dataType = data.dataType;
        local.UpdateUnitSize();
        local.dataDevice = DataDevice::CUDA;
        local.dataDeviceIds = {device};
        local.Resize({1, localRows, cols});
        local.Allocate(false);
        bool ok = false;
#ifndef USE_ROCM
        if ((!threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this)) &&
            !(threadTpOwner->dpVerifyWave && FastllmCudaGraphIsCapturingFast())) {
            if (uneven) {
                ok = FastllmTryTP2DirectP2PReduceScatterV(data.cudaData, local.cudaData, int(data.Count(0)),
                    ThreadTpState::RowStart(rows, tpSize, 1) * cols, data.dataType, device);
            } else ok = tpSize == 4
                ? FastllmTryTP4DirectP2PReduceScatter(data.cudaData, local.cudaData, (int)data.Count(0), data.dataType, device)
                : FastllmTryTP2DirectP2PCombineReduceScatter(data.cudaData, local.cudaData, (int)data.Count(0),
                                                             data.dataType, device, combine);
        }
#endif
        if (!ok && uneven) {
            // NCCL ReduceScatter requires equal counts. Fall back to reducing
            // the original tensor, without inserting a row into the KV stream.
            FastllmNcclAllReduceNoCustom(data.cudaData, data.cudaData, int(data.Count(0)), data.dataType, device);
            const size_t offset = size_t(first) * cols * data.unitSize;
            ok = FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                local.cudaData, static_cast<const char *>(data.cudaData) + offset, local.GetBytes());
        } else if (!ok) {
            if (combine) {
                combine(0, nullptr, data.cudaData);
                combine(1, nullptr, static_cast<char *>(data.cudaData) + local.GetBytes());
            }
            ok = FastllmNcclReduceScatter(
                data.cudaData, local.cudaData, (int)local.Count(0), data.dataType, device);
        }
        if (!ok) return false;
        std::swap(data.cudaData, local.cudaData);
        std::swap(data.cudaWorkspace, local.cudaWorkspace);
        std::swap(data.cudaDataBorrowed, local.cudaDataBorrowed);
        std::swap(data.isFake, local.isFake);
        std::swap(data.directMemory, local.directMemory);
        std::swap(data.expansionSize, local.expansionSize);
        std::swap(data.expansionBytes, local.expansionBytes);
        std::swap(data.expansionDims, local.expansionDims);
        data.Resize({1, localRows, cols});
        return true;
#else
        (void)data;
        return false;
#endif
    }

    bool Qwen4ExpModel::ThreadTpAllGatherRows(const Data &local, Data &full, int rows) {
#ifdef USE_CUDA
        if (threadTpRank < 0 || !threadTpOwner) return false;
        const int tpSize = (int)threadTpOwner->devices.size();
        if ((tpSize != 2 && !(tpSize == 4 && threadTpOwner->parallelPrefill)) ||
            local.dataDevice != DataDevice::CUDA || local.cudaData == nullptr ||
            local.dims.size() != 3 || local.dims[0] != 1) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        const int localRows = local.dims[1];
        const int cols = local.dims[2];
        if (rows == 0) rows = localRows * tpSize;
        const int first = ThreadTpState::RowStart(rows, tpSize, threadTpRank);
        if (localRows != ThreadTpState::RowStart(rows, tpSize, threadTpRank + 1) - first ||
            int64_t(rows) * cols > std::numeric_limits<int>::max()) return false;
        if (full.dataDevice != DataDevice::CUDA || full.dataType != local.dataType ||
            full.dims != std::vector<int>{1, rows, cols} || !full.cudaData ||
            full.dataDeviceIds != std::vector<int>{device}) {
            full.FreeSpace();
            full.dataType = local.dataType;
            full.UpdateUnitSize();
            full.dataDevice = DataDevice::CUDA;
            full.dataDeviceIds = {device};
            full.Resize({1, rows, cols});
            full.Allocate(false);
        }
        if (rows % tpSize) {
            const size_t rowBytes = size_t(cols) * local.unitSize;
            if (!FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    static_cast<char *>(full.cudaData) + first * rowBytes, local.cudaData, localRows * rowBytes))
                return false;
            const int split = ThreadTpState::RowStart(rows, tpSize, 1);
#ifndef USE_ROCM
            if (tpSize == 2 && (!threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this)) &&
                FastllmTryTP2DirectP2PExchangeSlices(full.cudaData, 0, split * rowBytes, split * rowBytes,
                                                     (rows - split) * rowBytes, device)) return true;
#endif
            if (tpSize != 2) return false;
            return FastllmNcclAllGatherVInplace(full.cudaData, {split * cols, (rows - split) * cols},
                                               local.dataType, device);
        }
        bool ok = false;
#ifndef USE_ROCM
        if ((!threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this)) &&
            !(threadTpOwner->dpVerifyWave && FastllmCudaGraphIsCapturingFast())) {
            ok = tpSize == 4
                ? FastllmTryTP4DirectP2PAllGather(local.cudaData, full.cudaData, (int)local.Count(0), local.dataType, device)
                : FastllmTryTP2DirectP2PAllGather(local.cudaData, full.cudaData, (int)local.Count(0), local.dataType, device);
        }
#endif
        if (!ok) {
            ok = FastllmNcclAllGather(
                local.cudaData, full.cudaData, (int)local.Count(0), local.dataType, device);
        }
        return ok;
#else
        (void)local; (void)full;
        return false;
#endif
    }

    void Qwen4ExpModel::ThreadTpBroadcastFromRank(Data &data, int rootRank) {
#ifdef USE_CUDA
        if (threadTpRank < 0 || !threadTpOwner) return;
        const int device = threadTpOwner->devices[threadTpRank];
        const int rootDevice = threadTpOwner->devices[rootRank];
        FastllmNcclBroadcast(data.cudaData, (int)data.Count(0), data.dataType, rootDevice, device);
#else
        (void)data; (void)rootRank;
#endif
    }

    void Qwen4ExpModel::ThreadTpAllReduce(Data &data) {
#ifdef USE_CUDA
        if (threadTpRank < 0)
            return;
        AssertInFastLLM(data.dataDevice == DataDevice::CUDA && data.cudaData != nullptr &&
                            data.Count(0) <= std::numeric_limits<int>::max(),
                        "Qwen4 TP reduction has invalid storage.");
        if (attentionDpRank >= 0 && threadTpOwner->dpVerifyWave && !qwen4SpReduceScatter) {
            FastllmNcclAllReduceNoCustom(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                         threadTpOwner->devices[threadTpRank]);
            return;
        }
        if (qwen4SpReduceScatter) {
            AssertInFastLLM(ThreadTpReduceScatterRows(data), "Qwen4 TP row reduce-scatter failed.");
            return;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        const bool gpuOnly = !threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this);
#ifndef USE_ROCM
        if (gpuOnly &&
            threadTpOwner->devices.size() == 2 &&
            FastllmTryTP2HostAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                       device)) {
            return;
        }
        if ((qwen4IndependentDecode || qwen4MtpDecodeEquivalentTarget) &&
            gpuOnly &&
            (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
            FastllmCudaGraphIsCapturingFast()) {
            // All ranks capture the same segment concurrently. Bind this
            // graph's buffers directly and leave unsupported links to NCCL.
            TransientAllReduceInputs capturedInputs(true);
            FastllmNcclAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType, device);
            return;
        }
#endif
        if (gpuOnly &&
            FastllmTryTP2P2PAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                      device)) {
            return;
        }
#ifndef USE_ROCM
        if (gpuOnly && qwen4::TryLargePeerReduction(
                data.cudaData, data.cudaData, data.Count(0), data.dataType, device)) return;
        if (gpuOnly && threadTpOwner->devices.size() == 2 &&
            FastllmTryTP2DirectP2PAllReduce(data.cudaData, data.Count(0), data.dataType, device)) {
            return;
        }
#endif
        // The NCCL wrapper owns both host submission boundaries and bypasses
        // them during capture. Repeating those waits here adds another rank
        // wakeup without extending the protected submission interval.
        // Other capture modes and unsupported eager peer paths use NCCL.
        FastllmNcclAllReduceNoCustom(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                     device);
#endif
    }

    bool Qwen4ExpModel::ThreadTpAllTrue(bool value) {
        if (threadTpRank < 0)
            return value;
        return threadTpOwner->AllTrue(threadTpRank, value);
    }

    bool Qwen4ExpModel::ThreadTpState::AllTrue(int rank, bool value) {
        votes[rank] = value;
        Barrier();
        const bool result = std::all_of(votes.begin(), votes.end(), [](int vote) { return vote != 0; });
        Barrier();
        return result;
    }

    Qwen4ExpModel::ThreadTpState::MtpOutput Qwen4ExpModel::ThreadTpState::ReadMtpOutput(
            const Data *key, bool consumePending) {
        MtpOutput output;
        if (!hasDFlash && Qwen4MtpDraftsPerStep() == 0) return output;

        // Keep the cache and all rank queues alive through a scheduler read or pop.
        std::lock_guard<std::mutex> guard(forwardMutex);
        if (attentionDp2) {
            auto owner = dpOwners.find(key);
            if (owner == dpOwners.end()) return output;
            auto &states = ranks[owner->second]->requestStates;
            auto state = states.find(key);
            if (state == states.end() || !state->second.mtpState) return output;
            auto &mtp = *state->second.mtpState;
            output.hasProposals = !mtp.proposals.empty();
            if (!mtp.pendingOutputTokens.empty()) {
                output.pendingToken = mtp.pendingOutputTokens.front();
                if (consumePending) mtp.pendingOutputTokens.pop_front();
            }
            return output;
        }
        const auto it = caches.find(key);
        if (it == caches.end() || !it->second || it->second->failed) return output;
        const auto &cache = *it->second;
        for (size_t rank = 0; rank < ranks.size(); ++rank) {
            const Data *localKey = rank == 0 && !cache.ownsRankZero ? key : &cache.ranks[rank].front().first;
            auto &model = *ranks[rank];
            std::lock_guard<std::mutex> stateGuard(model.stateMutex);
            const auto state = model.requestStates.find(localKey);
            if (state == model.requestStates.end() || !state->second.mtpState) {
                if (rank == 0) return output;
                continue;
            }
            auto &mtp = *state->second.mtpState;
            if (rank == 0) {
                output.hasProposals = !mtp.proposals.empty();
                if (mtp.pendingOutputTokens.empty()) return output;
                output.pendingToken = mtp.pendingOutputTokens.front();
                if (!consumePending) return output;
            }
            if (!mtp.pendingOutputTokens.empty()) mtp.pendingOutputTokens.pop_front();
        }
        return output;
    }

    int Qwen4ExpModel::ThreadTpState::BroadcastToken(int rank, int token) {
        if (rank == 0) votes[0] = token;
        Barrier();
        token = votes[0];
        Barrier();
        return token;
    }

    void Qwen4ExpModel::ThreadTpState::ShareVerification(int rank, std::vector<int> &tokens,
                                                         std::vector<unsigned char> &accepted) {
        if (rank == 0) {
            sharedVerifiedTokens = {tokens};
            sharedAcceptedFlags = {accepted};
        }
        Barrier();
        if (rank != 0) {
            tokens = sharedVerifiedTokens.front();
            accepted = sharedAcceptedFlags.front();
        }
        Barrier();
    }

#ifdef USE_CUDA
    void Qwen4ExpModel::ThreadTpState::GatherLogits(int rank, const Data &logits,
                                                    const std::function<void()> &consume,
                                                    const std::function<bool()> &tryConsumeShards) {
        const auto range = qwen4_tp::VocabRange(vocabSize, devices.size(), rank);
        const int width = range.second - range.first;
        AssertInFastLLM(width > 0 && logits.dataDevice == CUDA && logits.dataType == FLOAT32 &&
                        logits.cudaData && !logits.dims.empty() && logits.dims.back() == width,
                        "Qwen4 TP sampling needs contiguous vocabulary shards.");
        const int rows = int(logits.Count(0) / width);
        shardLogits[rank] = &logits;
        if (rank != 0) FastllmCudaSyncCurrentThreadStream();
        Barrier();
        if (rank == 0) {
            Qwen4CudaDeviceGuard deviceGuard({devices.front()});
            // A direct consumer finishes all peer reads before releasing the shards.
            if (tryConsumeShards && tryConsumeShards()) {
                Barrier();
                return;
            }
            auto dims = logits.dims;
            dims.back() = vocabSize;
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(gatheredLogits, DataType::FLOAT32,
                                                             dims, devices[0]),
                            "Qwen4 TP could not allocate full sampling logits.");
            // Other ranks can release their shards as soon as they leave the barrier,
            // including when sampling throws after one or more copies were enqueued.
            struct FinishShardReads {
                ~FinishShardReads() { FastllmCudaSyncCurrentThreadStream(); }
            } finishShardReads;
            for (int r = 0; r < (int)devices.size(); ++r) {
                const auto part = qwen4_tp::VocabRange(vocabSize, devices.size(), r);
                const size_t partWidth = size_t(part.second - part.first);
                float *src = static_cast<float *>(shardLogits[r]->cudaData);
                float *dst = static_cast<float *>(gatheredLogits.cudaData) + part.first;
                const size_t bytes = partWidth * sizeof(float);
                if (!FastllmCudaCopyPeerRowsAsync(devices[0], dst, size_t(vocabSize) * sizeof(float),
                        devices[r], src, bytes, bytes, rows)) {
                    AssertInFastLLM(r != 0, "Qwen4 TP local logits copy failed.");
                    for (int row = 0; row < rows; ++row)
                        FastllmCudaCopyOrderedPeer(devices[0], dst + size_t(row) * vocabSize, devices[r],
                                                   src + size_t(row) * partWidth, bytes);
                }
            }
            if (consume) consume();
        }
        Barrier();
    }
#endif

    bool Qwen4ExpModel::ThreadTpState::TrySampleLogits(int rank, Data &logits,
                                                       const GenerationConfig &config,
                                                       int cacheLength, int &token,
                                                       std::vector<int> *tokens,
                                                       float *topProbability) {
#ifdef USE_CUDA
        if (vocabSize == 0)
            return false;
        const auto range = qwen4_tp::VocabRange(vocabSize, devices.size(), rank);
        const int width = range.second - range.first;
        const int rows = logits.dims.empty() ? 0 : (int)(logits.Count(0) / width);
        AssertInFastLLM(logits.dataDevice == DataDevice::CUDA &&
                            logits.dataType == DataType::FLOAT32 && rows > 0 &&
                            logits.dims.back() == width && (rows == 1 || tokens != nullptr),
                        "Qwen4 TP vocabulary shard has invalid logits.");
        if (config.IsSimpleGreedy() && !config.output_logits &&
            Qwen4TensorDumpDirectory() == nullptr) {
            if (config.output_token_least > 0) {
                std::vector<int> localEos;
                auto append = [&](int id) {
                    if (id >= range.first && id < range.second)
                        localEos.push_back(id - range.first);
                };
                append(ranks[rank]->eos_token_id);
                for (int id : ranks[rank]->eos_token_ids)
                    append(id);
                for (int id : config.stop_token_ids)
                    append(id);
                if (rows == 1) {
                    if (config.output_token_least > cacheLength - config.input_token_length)
                        FastllmResetLogitsOfEOSAll(1, &logits, localEos);
                } else if (!localEos.empty()) {
                    std::vector<int> lengths(rows), counts(rows, localEos.size()), ids;
                    for (int row = 0; row < rows; ++row) {
                        lengths[row] = config.output_token_least - (cacheLength - rows + row + 1) +
                                       config.input_token_length;
                        ids.insert(ids.end(), localEos.begin(), localEos.end());
                    }
                    FastllmResetLogitsOfEOS(rows, &logits, lengths, counts, ids);
                }
            }
            Data top;
            TopK(logits, top, 1);
            top.ToDevice(DataDevice::CPU);
            const float *values = reinterpret_cast<const float *>(top.cpuData);
            auto &local = topCandidates[rank];
            local.resize(rows);
            for (int row = 0; row < rows; ++row)
                local[row] = {(int)(values[row * 2] + 1e-3f) + range.first, values[row * 2 + 1]};
            if (topProbability != nullptr) {
                AssertInFastLLM(rows == 1, "MTP confidence requires one draft row.");
                topProbabilities[rank] = {values[1], Qwen4TopProbability(logits, values[1])};
            }
            Barrier();
            if (topProbability != nullptr)
                *topProbability = qwen4_tp::MergeTopProbability(topProbabilities);
            if (tokens)
                tokens->resize(rows);
            for (int row = 0; row < rows; ++row) {
                auto best = topCandidates.front()[row];
                for (size_t r = 1; r < topCandidates.size(); ++r) {
                    const auto &candidate = topCandidates[r][row];
                    if (qwen4_tp::Top1Before(candidate.first, candidate.second, best.first,
                                             best.second))
                        best = candidate;
                }
                token = best.first;
                if (tokens)
                    (*tokens)[row] = token;
            }
            // A following draft or verifier may resize the same candidates.
            // All ranks must finish reading before their next sampling call.
            if (Qwen4MtpDraftsPerStep() > 0)
                Barrier();
            return true;
        }

        // Sampling penalties, constraints, returned logits and dumps retain the
        // original full-vocabulary CUDA sampling path on rank zero. Producers
        // remain alive until all peer copies complete; forwardMutex serializes
        // use of this shared gather buffer across requests.
        GatherLogits(rank, logits);
        if (rank != 0) {
            token = -1; // Only rank zero's sampled token is returned by the parent.
            return true;
        }
        logits.FreeSpace();
        Qwen4BorrowCudaStorage(logits, gatheredLogits);
#endif
        return false;
    }

#ifdef USE_CUDA
    void Qwen4ExpModel::ThreadTpState::RunRanks(const std::function<void(int)> &run, bool syncStreams, bool consumeDraft) {
        if (!consumeDraft) pendingDraft.Resolve();
        rankFailed.store(false, std::memory_order_release);
        std::vector<std::exception_ptr> errors(devices.size());
        std::exception_ptr firstFailure;
        auto failRank = [&] {
            // Publish the original exception before a peer can report a failed barrier.
            // Hold the waiter's mutex so a notification cannot race its wait_for.
            std::lock_guard<std::mutex> lock(barrierMutex);
            if (!firstFailure) firstFailure = std::current_exception();
            rankFailed.store(true, std::memory_order_release);
            barrierCv.notify_all();
        };
        auto rankBody = [&](int r) {
            CudaPrefillReservationScope reservation(r < (int)ranks.size() && ranks[r]
                ? &ranks[r]->prefillReservation : nullptr);
            hybrid.BindWorker(r);
            FastllmCudaSetDevice(devices[r]);
            static thread_local Executor executor;
            struct Restore {
                void *old;
                bool oldTp;
                bool oldCaptureMode;
                ~Restore() {
                    SetCurrentThreadExecutor(old);
                    qwen4ThreadTpExecution = oldTp;
                    FastllmCudaGraphSetManagedCaptureOnly(oldCaptureMode);
                }
            } restore{GetExecutor(), qwen4ThreadTpExecution,
                      FastllmCudaGraphSetManagedCaptureOnly(true)};
            qwen4ThreadTpExecution = true;
            SetCurrentThreadExecutor(&executor);
            executor.SetFirstDevice("cuda:" + std::to_string(devices[r]));
            try {
                run(r);
                if (syncStreams) FastllmCudaSyncCurrentThreadStream();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[Qwen4 TP rank %d error]: %s\n", r, e.what());
                failRank();
                throw;
            } catch (...) {
                std::fprintf(stderr, "[Qwen4 TP rank %d error]: unknown exception\n", r);
                failRank();
                throw;
            }
        };
        if (!hybrid.hostMoe) {
            workers.RunWithCaller(devices, rankBody, errors);
        } else {
            workers.Run(devices, rankBody, errors);
        }
        if (rankFailed.load(std::memory_order_acquire)) {
            // A failed rank may not have recorded its publication event.
            // Do not publish a partial chain or reuse its pinned readback.
            if (peerMtp && pendingDraft.tokens) {
                for (int device : devices) {
                    Qwen4CudaDeviceGuard guard({device});
                    ForceDeviceSync();
                }
                for (auto &slot : pendingDraft.slots) slot.owner.reset();
            }
            std::lock_guard<std::mutex> lock(barrierMutex);
            arrived = 0;
            generation.fetch_add(1, std::memory_order_release);
            rankFailed.store(false, std::memory_order_release);
        }
        if (firstFailure) std::rethrow_exception(firstFailure);
        for (const auto &error : errors) if (error) std::rethrow_exception(error);
    }
#endif

    std::vector<int> Qwen4ExpModel::ForwardThreadTp(
        int batch, const Data &inputIds, const Data &attentionMask, const Data &positionIds,
        std::vector<std::pair<Data, Data>> &pastKeyValues, const GenerationConfig &generationConfig,
        const LastTokensManager &lastTokens, std::vector<std::vector<float> *> *logits,
        const Data *precomputedEmbedding) {
#ifdef USE_CUDA
        ThreadTpState &tp = *threadTpState;
        if (tp.attentionDp2) {
            if (precomputedEmbedding || batch != 1)
                throw std::invalid_argument("Qwen4 DP2 single-request forward requires one text request");
            return ForwardDpRequests(inputIds, {const_cast<Data*>(&attentionMask)}, {const_cast<Data*>(&positionIds)},
                {inputIds.dims.at(1)}, {&pastKeyValues}, {generationConfig}, lastTokens, logits);
        }
        const Data *key = &pastKeyValues[0].first;
        bool hasMultimodalInput = precomputedEmbedding != nullptr;
        std::vector<ResponseContext::PrefixImage> prefixImages;
        int mediaEnd = 0;
        int kvMemTokens = 0;
        std::string prefixSessionKey;
        PlePrefetch hint;
        {
            std::lock_guard<std::mutex> lock(stateMutex);
            const auto found = requestStates.find(key);
            if (found != requestStates.end()) {
                auto &state = found->second;
                // Prefix lookup locks stateMutex before forwardMutex. Take the hint in that order too.
                if (pleDiskReader && inputIds.Count(0) > 1 && !state.pleHint.tokens.empty()) {
                    hint = std::move(state.pleHint);
                    state.pleHint = {};
                }
                prefixSessionKey = state.prefixSessionKey;
                kvMemTokens = state.kvMemTokens;
                if (hasMultimodalInput) {
                    prefixImages = state.prefixImages;
                    mediaEnd = state.mediaEnd;
                }
                hasMultimodalInput |= state.hasMultimodalInput;
            }
        }
        if (!precomputedEmbedding && batch == 1 &&
            inputIds.dims == std::vector<int>({1, 1}) && !pastKeyValues.front().first.dims.empty()) {
            const auto output = tp.ReadMtpOutput(key, true);
            if (output.pendingToken >= 0) return {output.pendingToken};
            RequestState *state;
            {
                std::lock_guard<std::mutex> lock(stateMutex);
                state = &requestStates[key];
            }
            int token;
            if (TryForwardDecodeBatch(inputIds, attentionMask, positionIds, pastKeyValues, *state,
                                      generationConfig, lastTokens, logits, token)) return {token};
        }
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
        tp.pendingDraft.Resolve();
        // Prefix lookup also takes this mutex: publish the rank vector only
        // after its weights and workers are fully initialized.
        PrepareThreadTp();
        auto &entry = tp.caches[key];
        bool resetRequest = false;
        if (!entry) {
            // Fresh TP requests can reuse storage without reusing contents.
            // Host experts cannot enter a whole CUDA graph, but their KV and
            // pinned QSA buffers have the same reusable lifetime.
            const bool cudaGraph = GetFastllmEnv().cudaGraph;
            const bool fresh = batch == 1 && (cudaGraph || tp.hybrid.hostMoe) &&
                Qwen4TpDecodeFitsCapacityClass(generationConfig, indexerBudget) &&
                std::all_of(pastKeyValues.begin(), pastKeyValues.end(),
                            [](const std::pair<Data, Data> &kv) {
                                return kv.first.dims.empty() && kv.second.dims.empty();
                            });
            const bool serving = fresh && maxBatch == 1 && !autoWarmupRunning.load() &&
                !hasMultimodalInput && !GetKVCacheInCPU() && generationConfig.input_token_length >= indexerBudget;
            const bool mtp = Qwen4MtpDraftsPerStep() > 0;
            const bool reuseMtpGraphs = mtp && serving && cudaGraph &&
                !saveHistoryChat && !PrefixCacheEnabled() && generationConfig.IsSimpleGreedy() &&
                std::all_of(tp.ranks.begin(), tp.ranks.end(),
                    [](const auto &rank) { return rank->servingCache != nullptr; });
            const bool reusable = reuseMtpGraphs ||
                (fresh && !mtp && !tp.hasDFlash && !(kvMemConfig.enabled && maxBatch > 1));
            // Choose one layout before any worker enters a collective. A graph
            // captured with a page table cannot replay against a refill table.
            const int resident = serving && generationConfig.causalServingCache && tp.caches.size() == 1
                ? ResidentKvTokens(kvMemTokens) : 0;
            const bool layoutChanged = kvMemConfig.enabled && tp.idleCache &&
                Qwen4IsPagedKV(tp.idleCache->ranks[0][kvCacheId].first) != (resident > 0);
            if (!reusable || tp.caches.size() > 1 || layoutChanged) {
                tp.ReleaseCache(nullptr, tp.idleCache);
            } else if (tp.idleCache && !tp.idleCache->startupReserved) {
                // Keep reuse within a capacity class. A much shorter request
                // must not pin a long-context KV allocation through its own
                // prefill, cancellation or admission of a concurrent request.
                for (int layer = 0; layer < block_cnt; ++layer) {
                    if (!IsLinearAttentionLayer(layer) &&
                        Qwen4AxisCapacity(tp.idleCache->ranks[0][layer].first, 1) >
                            2LL * Qwen4RoundUpCacheCapacity(generationConfig.input_token_length,
                                                            128)) {
                        tp.ReleaseCache(nullptr, tp.idleCache);
                        break;
                    }
                }
            }
            if (tp.idleCache) {
                entry = std::move(tp.idleCache);
                resetRequest = true;
            } else {
                entry = std::make_unique<ThreadTpState::RequestCache>();
                entry->ownsRankZero = reusable;
                entry->reuseMtpGraphs = reuseMtpGraphs;
                entry->ranks.resize(tp.devices.size());
                for (size_t r = reusable ? 0 : 1; r < tp.devices.size(); ++r) {
                    entry->ranks[r].resize(block_cnt);
                }
                // Bind the scheduler-owned rank last. On allocation failure
                // discard only the fresh rank-local tables, never their KV payload.
                if (resident) {
                    for (size_t r = tp.ranks.size(); r-- > 0;) {
                        auto &local = r == 0 && !entry->ownsRankZero ? pastKeyValues : entry->ranks[r];
                        if (tp.ranks[r]->BindResidentPages(local, tp.devices[r], resident)) continue;
                        for (size_t i = r + 1; i < tp.ranks.size(); ++i) {
                            Qwen4CudaDeviceGuard guard({tp.devices[i]});
                            entry->ranks[i].clear();
                            entry->ranks[i].resize(block_cnt);
                        }
                        break;
                    }
                }
            }
        }
        auto &caches = entry->ranks;
        if (!entry->prefixLaneClaimed && kvMemConfig.enabled && maxBatch > 1 &&
            !tp.ranks.empty() && tp.ranks.front()->servingCache &&
            !tp.ranks.front()->servingCache->kvPrefixOwners.empty()) {
            // Rank zero can be scheduler-owned. Use the same local keys as ReleaseCache.
            std::vector<const Data *> keys;
            keys.reserve(tp.ranks.size());
            for (size_t r = 0; r < tp.ranks.size(); ++r) {
                const auto &local = r == 0 && !entry->ownsRankZero ? pastKeyValues : caches[r];
                keys.push_back(local.empty() ? nullptr : &local.front().first);
            }
            entry->prefixLaneClaimed = ClaimThreadTpColdPrefixLanes(keys);
        }
        std::vector<int> hostInputTokens;
        if (batch == 1 && inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
            (inputIds.dims[1] == 1 || (inputIds.dataDevice == CPU && inputIds.dataType == FLOAT32 && inputIds.cpuData))) {
            // Preserve host token IDs before embedding moves the rank views to CUDA.
            Data convertedIds;
            const Data *hostIds = &inputIds;
            if (inputIds.dataDevice != DataDevice::CPU || inputIds.dataType != DataType::FLOAT32) {
                ToDataType(inputIds, convertedIds, DataType::FLOAT32);
                convertedIds.ToDevice(DataDevice::CPU);
                hostIds = &convertedIds;
            }
            const float *ids = reinterpret_cast<const float *>(hostIds->cpuData);
            hostInputTokens.reserve(inputIds.dims[1]);
            for (int i = 0; i < inputIds.dims[1]; ++i) hostInputTokens.push_back(int(ids[i] + 0.01f));
        }
        // Each worker owns an executor, input tensors and a stable per-thread CUDA
        // stream. Operator dispatch must never mutate the shared global executor.
        std::vector<int> result;
        try {
            tp.RunRanks([&](int r) {
                Data ids(inputIds), mask(attentionMask), positions(positionIds);
                Data embedding;
                if (precomputedEmbedding) {
                    embedding.CopyFrom(*precomputedEmbedding);
                    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{tp.devices[r]});
                }
                Qwen4ExpModel &model = *tp.ranks[r];
                model.autoWarmupRunning.store(autoWarmupRunning.load());
                auto &cache = r == 0 && !entry->ownsRankZero ? pastKeyValues : caches[r];
                if (resetRequest) {
                    // No prefix or recurrent contents survive a request boundary.
                    // Preserve only reusable storage, after the previous worker's
                    // stream has completed, so captured addresses stay valid.
                    auto &state = model.requestStates[&cache.front().first];
                    if (entry->reuseMtpGraphs) {
                        model.ResetDecodeServingState(state, true);
                    } else {
                        RequestState fresh;
                        fresh.indexerTailKeyTensors.swap(state.indexerTailKeyTensors);
                        fresh.indexerTailPositionTensors.swap(state.indexerTailPositionTensors);
                        fresh.indexerBlockKeyTensors.swap(state.indexerBlockKeyTensors);
                        fresh.indexerHostMirrorTransfers.swap(state.indexerHostMirrorTransfers);
                        for (auto *tensors : {&fresh.indexerTailKeyTensors,
                                              &fresh.indexerTailPositionTensors,
                                              &fresh.indexerBlockKeyTensors}) {
                            for (auto &item : *tensors) {
                                if (item.second && !item.second->dims.empty()) {
                                    auto dims = item.second->dims;
                                    dims[0] = 0;
                                    item.second->Resize(dims);
                                }
                            }
                        }
                        for (auto &item : fresh.indexerHostMirrorTransfers) {
                            if (item.second) {
                                item.second->MarkDeviceSynchronized();
                                item.second->Rollback(0);
                            }
                        }
                        state = std::move(fresh);
                    }
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        for (Data *tensor : {&cache[layer].first, &cache[layer].second}) {
                            if (model.IsLinearAttentionLayer(layer)) {
                                tensor->Allocate(0.0f);
                            } else if (!tensor->dims.empty()) {
                                Qwen4ResizeKVCache(*tensor, 0);
                            }
                        }
                    }
                }
                if (kvMemTokens) model.requestStates[&cache.front().first].kvMemTokens = kvMemTokens;
                if (generationConfig.causalServingCache)
                    model.requestStates[&cache.front().first].prefixSessionKey = prefixSessionKey;
                if (r == 0 && !hint.tokens.empty()) {
                    std::lock_guard<std::mutex> rankGuard(model.stateMutex);
                    model.requestStates[&cache.front().first].pleHint = std::move(hint);
                }
                if (entry->reuseMtpGraphs) {
                    model.requestStates[&cache.front().first].reusableGraphRequest = true;
                }
                if (hasMultimodalInput) {
                    auto &state = model.requestStates[&cache.front().first];
                    state.hasMultimodalInput = true;
                    if (precomputedEmbedding) {
                        state.prefixImages = prefixImages;
                        state.mediaEnd = mediaEnd;
                    }
                }
                // Every rank runs the same proposal/acceptance state machine.
                // Global vocabulary sampling keeps rollback and collectives aligned.
                auto tokens =
                    (Qwen4MtpDraftsPerStep() > 0 || tp.hasDFlash)
                        ? model.ForwardPrepared(batch, ids, mask, positions, cache, generationConfig,
                            lastTokens, r == 0 ? logits : nullptr, precomputedEmbedding ? &embedding : nullptr)
                        : model.ForwardTarget(batch, ids, mask, positions, cache, generationConfig,
                                              lastTokens, r == 0 ? logits : nullptr, nullptr,
                                              nullptr, nullptr, nullptr, !hasMultimodalInput || precomputedEmbedding,
                                              !hasMultimodalInput, false, hostInputTokens.empty() ? nullptr : &hostInputTokens,
                                              false, precomputedEmbedding ? &embedding : nullptr);
                if (r == 0)
                    result = std::move(tokens);
            });
            if (std::any_of(tp.ranks.begin(), tp.ranks.end(),
                [](const auto &rank) { return bool(rank->stagedTpPrompt.snapshot); })) {
                std::vector<Qwen4ExpModel *> models;
                for (auto &rank : tp.ranks) models.push_back(rank.get());
                PublishTpPrompt(models);
            }
        } catch (...) {
            for (auto &rank : tp.ranks) rank->stagedTpPrompt = {};
            entry->failed = true;
            throw;
        }
        if (entry->ownsRankZero) {
            // The scheduler observes rank-0 cache metadata. Ownership remains
            // in the TP slot until graphs are destroyed or the slot is reused.
            for (int layer = 0; layer < block_cnt; ++layer) {
                const bool linear = IsLinearAttentionLayer(layer);
                Qwen4BorrowCudaTensor(caches[0][layer].first, pastKeyValues[layer].first, linear,
                                      false);
                Qwen4BorrowCudaTensor(caches[0][layer].second, pastKeyValues[layer].second, linear,
                                      false);
            }
        }
        entry->startupReserved = true;
        for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
            const Data *localKey =
                rank == 0 && !entry->ownsRankZero ? key : &caches[rank].front().first;
            const auto state = tp.ranks[rank]->requestStates.find(localKey);
            if (state == tp.ranks[rank]->requestStates.end() || !state->second.servingCache) {
                entry->startupReserved = false;
            }
        }
        return result;
#else
        return {};
#endif
    }

    void Qwen4ExpModel::RemoveThreadTpRequest(const Data *key, bool completed, bool failed) {
        if (!threadTpState)
            return;
        ThreadTpState &tp = *threadTpState;
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
#ifdef USE_CUDA
        tp.pendingDraft.Resolve();
#endif
        if (tp.attentionDp2) {
            auto owner = tp.dpOwners.find(key);
            if (owner != tp.dpOwners.end()) {
                auto &rank = *tp.ranks[owner->second];
                rank.InvalidateServingBatchGraphs(key);
                rank.requestStates.erase(key);
                tp.dpOwners.erase(owner);
            }
            return;
        }
        auto found = tp.caches.find(key);
        if (found == tp.caches.end())
            return;
        auto &cache = found->second;
        if (cache->prefixLaneClaimed) cache->failed |= failed;
        // Admission of another request takes priority over an idle graph.
        // Retaining a completed long-context slot during a peer's prefill
        // would otherwise pin its large KV and graph allocations unnecessarily.
        bool reusable = completed && tp.caches.size() == 1 && !(kvMemConfig.enabled && PrefixCacheEnabled()) &&
            cache->ownsRankZero && !cache->failed;
        for (size_t r = 0; reusable && !cache->reuseMtpGraphs && !tp.hybrid.hostMoe && r < tp.ranks.size(); ++r) {
            const auto &graphs = tp.ranks[r]->decodeCudaGraphStates;
            auto graph = graphs.find(&cache->ranks[r].front().first);
            reusable = graph != graphs.end() && graph->second && graph->second->wholeGraphMode &&
                       std::any_of(graph->second->segments.begin(), graph->second->segments.end(),
                    [](const auto &segment) { return segment.second.captured; });
        }
        if (cache->reuseMtpGraphs) {
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard deviceGuard;
            for (size_t r = 0; r < tp.ranks.size(); ++r) {
                FastllmCudaSetDevice(tp.devices[r]);
                ForceDeviceSync();
                auto &model = *tp.ranks[r];
                auto &local = cache->ranks[r];
                const Data *localKey = &local.front().first;
                if (reusable) {
                    model.ResetDecodeServingState(model.requestStates[localKey], true);
                    // Return logical KV pages before the scheduler admits the
                    // next request, retaining all captured allocations.
                    for (int layer = 0; layer < block_cnt; ++layer) {
                        if (model.IsLinearAttentionLayer(layer)) continue;
                        for (Data *tensor : {&local[layer].first, &local[layer].second})
                            if (!tensor->dims.empty()) Qwen4ResizeKVCache(*tensor, 0);
                    }
                }
            }
#endif
        }
        if (reusable) {
            tp.ReleaseCache(nullptr, tp.idleCache);
            tp.idleCache = std::move(cache);
        } else {
#ifdef USE_CUDA
            if (!cache->reuseMtpGraphs) {
                Qwen4CudaDeviceGuard deviceGuard;
                for (size_t r = 0; r < tp.ranks.size(); ++r) {
                    FastllmCudaSetDevice(tp.devices[r]);
                    ForceDeviceSync();
                }
            }
            if (completed && !cache->failed) {
                for (size_t r = 0; r < tp.ranks.size(); ++r) {
                    const Data *localKey = r == 0 && !cache->ownsRankZero
                        ? key : &cache->ranks[r].front().first;
                    tp.ranks[r]->RecycleQsaHostMirrors(localKey);
                }
            }
#endif
            tp.ReleaseCache(key, cache);
        }
        tp.caches.erase(found);
        if (tp.caches.empty()) {
            for (auto &rankModel : tp.ranks) rankModel->peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
    }
} // namespace fastllm
