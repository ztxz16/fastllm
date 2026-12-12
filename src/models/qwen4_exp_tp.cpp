// Shared TP workers, collectives, weight shards and request lifetimes.
#include "qwen4_exp_execution.h"
#include "qwen_dflash_runtime.h"
#include "qwen4_exp_tp.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
bool FastllmCudaQwen4TpNGatherLogitsP2P(
        int rank, int worldSize, const int *devices, const void *localSrc, void *rank0Dst,
        int rows, int fullVocab, int offset, int width,
        void (*barrierFn)(void *), void *barrierCtx);
#endif
#if defined(USE_CUDA) && !defined(USE_ROCM)
bool FastllmCudaQwen4Tp4P2PAllReduce(int rank, const int *devices4, void *data, int count, int dataType,
                                     void (*barrierFn)(void *), void *barrierCtx);
bool FastllmCudaQwen4Tp4P2PBroadcastFromRank(
        int rank, int srcRank, const int *devices4, const void *srcPtr, void *dstPtr, size_t bytes,
        void (*barrierFn)(void *), void *barrierCtx);
void FastllmCudaQwen4Tp4P2PResetSlots();
bool FastllmCudaCustomPushAllReduce4(void *data, void *dest, int count, int dataType, int deviceId);
bool FastllmCudaCustomPush16BReady4(int deviceId);
void *FastllmCudaQwen4PinSharedHostBuffer(void *cpuPtr, size_t bytes);
void *FastllmCudaQwen4AllocSharedPeerBuffer(int peerDev, const int *tpDevs, int tpCount,
                                            const void *cpuPtr, size_t bytes, size_t reserveBytes);
bool FastllmCudaRegisterDualFp16Weight(int dev, const void *fp8Src, int k, int m);
bool FastllmCudaRegisterDualFp16Packed4(
        int dev,
        const void *src0, bool isFp8_0, int k0,
        const void *src1, bool isFp8_1, int k1,
        const void *src2, bool isFp8_2, int k2,
        const void *src3, bool isFp8_3, int k3,
        int m, int paddedTotalK, bool registerSubSlices);
void FastllmCudaFinalizeDualFp16Cache(int dev);
size_t FastllmCudaDualFp16CacheBytes(int dev, int *singleCountOut, int *packedCountOut);
#endif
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
    void Qwen4ExpModel::ThreadTpState::FlushPendingDFlash(int rank) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!pendingDFlashActive.load(std::memory_order_acquire)) return;
        if (rank == 0 && !ranks.empty() && ranks[0] && ranks[0]->dflash && pendingDFlashDraft) {
            auto *asyncPtr = static_cast<QwenDFlashRuntime::DraftBatchAsync *>(pendingDFlashDraft.get());
            if (asyncPtr->active) {
                sharedBatchProposals = ranks[0]->dflash->FinishDraftBatch(*asyncPtr);
            }
            pendingDFlashDraft.reset();
        }
        Barrier();
        if (rank >= 0 && rank < 8 && rank < int(ranks.size()) && ranks[rank]) {
            auto &model = *ranks[rank];
            const auto &keys = pendingDFlashRankKeys[rank];
            const size_t n = std::min(keys.size(), sharedBatchProposals.size());
            std::lock_guard<std::mutex> lock(model.stateMutex);
            for (size_t k = 0; k < n; ++k) {
                auto it = model.requestStates.find(keys[k]);
                if (it != model.requestStates.end() && it->second.mtpState) {
                    it->second.mtpState->proposals = sharedBatchProposals[k];
                }
            }
            pendingDFlashRankKeys[rank].clear();
        }
        if (rank == 0) {
            pendingDFlashActive.store(false, std::memory_order_release);
        }
        Barrier();
#else
        (void)rank;
#endif
    }

    void Qwen4ExpModel::ThreadTpState::FlushPendingDFlashFromHost() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!pendingDFlashActive.load(std::memory_order_acquire)) return;
        const int prevDev = FastllmCudaGetDevice();
        if (!ranks.empty() && ranks[0] && ranks[0]->dflash && pendingDFlashDraft) {
            auto *asyncPtr = static_cast<QwenDFlashRuntime::DraftBatchAsync *>(pendingDFlashDraft.get());
            if (asyncPtr->active) {
                sharedBatchProposals = ranks[0]->dflash->FinishDraftBatch(*asyncPtr);
            }
            pendingDFlashDraft.reset();
        }
        for (size_t r = 0; r < ranks.size() && r < 8; ++r) {
            if (!ranks[r]) continue;
            auto &model = *ranks[r];
            const auto &keys = pendingDFlashRankKeys[r];
            const size_t n = std::min(keys.size(), sharedBatchProposals.size());
            std::lock_guard<std::mutex> lock(model.stateMutex);
            for (size_t k = 0; k < n; ++k) {
                auto it = model.requestStates.find(keys[k]);
                if (it != model.requestStates.end() && it->second.mtpState) {
                    it->second.mtpState->proposals = sharedBatchProposals[k];
                }
            }
            pendingDFlashRankKeys[r].clear();
        }
        pendingDFlashActive.store(false, std::memory_order_release);
        if (prevDev >= 0) FastllmCudaSetDevice(prevDev);
#endif
    }

    void Qwen4ExpModel::ThreadTpState::ReleaseCache(const Data *key,
                                                    std::unique_ptr<RequestCache> &cache) {
        if (!cache)
            return;
        FlushPendingDFlashFromHost();
#ifdef USE_CUDA
        const int prevDevice = FastllmCudaGetDevice();
#endif
        for (size_t r = 0; r < ranks.size(); ++r) {
#ifdef USE_CUDA
            if (r < devices.size()) FastllmCudaSetDevice(devices[r]);
#endif
            const Data *localKey =
                r == 0 && !cache->ownsRankZero ? key : &cache->ranks[r].front().first;
            ranks[r]->InvalidateServingBatchGraphs(localKey);
            ranks[r]->decodeCudaGraphStates.erase(localKey);
            ranks[r]->requestStates.erase(localKey);
            if (r < cache->ranks.size()) cache->ranks[r].clear();
        }
#ifdef USE_CUDA
        if (prevDevice >= 0) FastllmCudaSetDevice(prevDevice);
#endif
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
        FlushPendingDFlashFromHost();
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
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (splitPlane5 && devices.size() >= 5) {
            const int prevDev = FastllmCudaGetDevice();
            FastllmCudaSetDevice(devices[4]);
            rank4Graphs.clear();
            if (spPrefill.rank4InBuf) { FastllmCudaFree(spPrefill.rank4InBuf); spPrefill.rank4InBuf = nullptr; }
            if (spPrefill.rank4OutBuf) { FastllmCudaFree(spPrefill.rank4OutBuf); spPrefill.rank4OutBuf = nullptr; }
            if (spPrefill.rank4FinalInBuf) { FastllmCudaFree(spPrefill.rank4FinalInBuf); spPrefill.rank4FinalInBuf = nullptr; }
            if (spPrefill.dmaOutStream) { FastllmCudaStreamDestroy(spPrefill.dmaOutStream); spPrefill.dmaOutStream = nullptr; }
            for (int s = 0; s < 2; ++s) {
                if (spPrefill.rank4IdxBuf[s]) { FastllmCudaFree(spPrefill.rank4IdxBuf[s]); spPrefill.rank4IdxBuf[s] = nullptr; }
                if (spPrefill.rank4ScoreBuf[s]) { FastllmCudaFree(spPrefill.rank4ScoreBuf[s]); spPrefill.rank4ScoreBuf[s] = nullptr; }
                for (int t = 0; t < 2; ++t) {
                    if (spPrefill.evOutQuant[s][t]) { FastllmCudaEventDestroy(spPrefill.evOutQuant[s][t]); spPrefill.evOutQuant[s][t] = nullptr; }
                    if (spPrefill.evInConsumed[s][t]) { FastllmCudaEventDestroy(spPrefill.evInConsumed[s][t]); spPrefill.evInConsumed[s][t] = nullptr; }
                }
                for (int r = 0; r < 4; ++r) {
                    if (spPrefill.rank4InInt8[s][r]) { FastllmCudaFree(spPrefill.rank4InInt8[s][r]); spPrefill.rank4InInt8[s][r] = nullptr; }
                    if (spPrefill.rank4OutInt8[s][r]) { FastllmCudaFree(spPrefill.rank4OutInt8[s][r]); spPrefill.rank4OutInt8[s][r] = nullptr; }
                    if (spPrefill.evOut[s][r]) { FastllmCudaEventDestroy(spPrefill.evOut[s][r]); spPrefill.evOut[s][r] = nullptr; }
                }
            }
            for (int r = 0; r < 4; ++r) {
                FastllmCudaSetDevice(devices[r]);
                if (spPrefill.quarterInBuf[r]) { FastllmCudaFree(spPrefill.quarterInBuf[r]); spPrefill.quarterInBuf[r] = nullptr; }
                if (spPrefill.dmaInStream[r]) { FastllmCudaStreamDestroy(spPrefill.dmaInStream[r]); spPrefill.dmaInStream[r] = nullptr; }
                if (spPrefill.evInQuant[r]) { FastllmCudaEventDestroy(spPrefill.evInQuant[r]); spPrefill.evInQuant[r] = nullptr; }
                if (spPrefill.evRouteReady[r]) { FastllmCudaEventDestroy(spPrefill.evRouteReady[r]); spPrefill.evRouteReady[r] = nullptr; }
                for (int s = 0; s < 2; ++s) {
                    if (spPrefill.quarterOutBuf[s][r]) { FastllmCudaFree(spPrefill.quarterOutBuf[s][r]); spPrefill.quarterOutBuf[s][r] = nullptr; }
                    if (spPrefill.evIn[s][r]) { FastllmCudaEventDestroy(spPrefill.evIn[s][r]); spPrefill.evIn[s][r] = nullptr; }
                    if (spPrefill.evRoute[s][r]) { FastllmCudaEventDestroy(spPrefill.evRoute[s][r]); spPrefill.evRoute[s][r] = nullptr; }
                    if (spPrefill.evOutConsumed[s][r]) { FastllmCudaEventDestroy(spPrefill.evOutConsumed[s][r]); spPrefill.evOutConsumed[s][r] = nullptr; }
                }
            }
            if (spPrefill.evFinalIn) {
                FastllmCudaSetDevice(devices[0]);
                FastllmCudaEventDestroy(spPrefill.evFinalIn);
                spPrefill.evFinalIn = nullptr;
            }
            if (prevDev >= 0) FastllmCudaSetDevice(prevDev);
        }
#endif
        for (auto &item : caches)
            ReleaseCache(item.first, item.second);
        ReleaseCache(nullptr, idleCache);
    }

    void Qwen4ExpModel::ThreadTpState::Barrier() {
        std::unique_lock<std::mutex> lock(barrierMutex);
        unsigned previous = generation.load(std::memory_order_acquire);
        const int curRank = qwen4ThreadTpRank;
        if (curRank >= 0 && curRank < 32) arrivedMask |= (1u << curRank);
        if (++arrived == (int)devices.size()) {
            arrived = 0;
            arrivedMask = 0;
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
                if (rankFailed.load(std::memory_order_acquire))
                    break;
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
                std::fprintf(stderr,
                             "Qwen4 TP rank rendezvous timed out (arrived=%d/%zu mask=0x%x rank=%d gen=%u).\n",
                             arrived, devices.size(), arrivedMask, curRank, previous);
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
                                                int layer, int expert, bool useEp2,
                                                bool useRot4of5 = false) {
        const int count = devices.size();
        const int width = axis == 0 ? source.dims[0] / 2 : source.dims[1];
        if (useRot4of5) {
            AssertInFastLLM(count == 5 &&
                                source.dataType == DataType::NVFP4_BLOCK_16_E4M3 &&
                                down.dataType == DataType::NVFP4_BLOCK_16_E4M3 &&
                                width > 0 && (width % 4) == 0,
                            "Qwen4 Split-Plane 5-GPU Rotating-4-of-5 requires NVFP4 experts with width % 4 == 0.");
            const int skip = (expert + layer) % 5;
            const int quarter = width / 4;
            DivisionScheme scheme;
            int q = 0;
            for (int r = 0; r < 5; ++r) {
                if (r == skip) {
                    scheme[devices[r]] = {{0, 0}};
                    if (axis == 0)
                        scheme[devices[r]].push_back({width, width});
                } else {
                    const int s = q * quarter;
                    const int e = s + quarter;
                    scheme[devices[r]] = {{s, e}};
                    if (axis == 0)
                        scheme[devices[r]].push_back({width + s, width + e});
                    ++q;
                }
            }
            return scheme;
        }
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
                                   int expert, bool useEp2, bool useRot5 = false) {
        qwen4::PrepareTpExpert(source, name, devices, useEp2, directMemory);
        auto scheme = Qwen4ExpertTpDivision(source, down, devices, axis, layer, expert, useEp2, useRot5);
        Data bias;
        if (source.dims.size() != 2)
            source.Reshape({source.dims[0], (int)source.Count(1)});
        AssertInFastLLM(SplitMultiCudaWeight(source, bias, devices, scheme, axis, true, directMemory),
                        "Qwen4 TP failed to split " + name);
    }
#endif

#ifdef USE_CUDA
    static bool Qwen4UseFp8DenseTp4() {
#if !defined(USE_ROCM)
        const char *env = std::getenv("FASTLLM_QWEN4_FP8_DENSE");
        if (env && env[0] != '\0') return env[0] != '0';
        return FastllmCudaRuntimeArch() == 75;
#else
        return false;
#endif
    }

    static bool Qwen4ShouldQuantizeDenseWeightFp8(const std::string &name) {
        if (name == "lm_head.weight") return true;
        if (name.rfind("mtp.", 0) == 0) {
            static const bool fp8MtpDense = []() {
                const char *e = std::getenv("FASTLLM_QWEN4_FP8_MTP_DENSE");
                return !(e && e[0] == '0');
            }();
            if (!fp8MtpDense) return false;
            if (name == "mtp.fc_embedding.weight" || name == "mtp.fc_hidden.weight") return true;
        }
        return name.find("linear_attn.in_proj_qkv.weight") != std::string::npos ||
               name.find("linear_attn.in_proj_z.weight") != std::string::npos ||
               name.find("linear_attn.out_proj.weight") != std::string::npos ||
               name.find("self_attn.q_proj.weight") != std::string::npos ||
               name.find("self_attn.k_proj.weight") != std::string::npos ||
               name.find("self_attn.v_proj.weight") != std::string::npos ||
               name.find("self_attn.o_proj.weight") != std::string::npos ||
               name.find("self_attn.indexer.index_qk_proj.weight") != std::string::npos ||
               name.find(".input_mix_weight_down.weight") != std::string::npos ||
               name.find(".input_mix_weight_up.weight") != std::string::npos ||
               name.find(".shared_expert.gateup_proj.weight") != std::string::npos ||
               name.find(".shared_expert.down_proj.weight") != std::string::npos ||
               name.find(".ple.key_proj.weight") != std::string::npos ||
               name.find(".ple.value_proj.weight") != std::string::npos;
    }

    static void Qwen4CopyTpReplica(const Data &source, Data &local, int device, bool directMem = false) {
        FastllmCudaSetDevice(device);
        local.CopyFrom(source);
        local.isModelWeight = true;
        local.directMemory = directMem;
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
        const bool directMem = (devices.size() == 4 || devices.size() == 5) && source.dataType == DataType::FLOAT16 &&
            Qwen4UseFp8DenseTp4() && Qwen4ShouldQuantizeDenseWeightFp8(source.name);
        for (int device : devices) {
            auto local = std::make_unique<Data>();
            Qwen4CopyTpReplica(source, *local, device, directMem);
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

    static int Qwen4TpShardedHcLayerLimit() {
        static const int limit = []() {
            const char *env = std::getenv("FASTLLM_QWEN4_TP_SHARD_HC_LAYERS");
            if (env && env[0] != '\0') return std::max(0, atoi(env));
            // Default: shard first 13 decoder layers (26/82 HC modules -> ~1.068M FP8 KV on --mtp 3, safely >1M!)
            // while keeping layers 13..39 + final + MTP draft HC unsharded (eliminates 68% of HC weight AG & decode HC syncs).
            return 13;
        }();
        return limit;
    }

    bool Qwen4ExpModel::ShouldShardHcTp4() const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!threadTpState || threadTpState->AttnWidth() != 4 || threadTpState->hybrid.hostMoe)
            return false;
        if (hcCount != 4 || (embed_dim % 4) != 0 || ((embed_dim / 4) % 32) != 0)
            return false;
        if (FastllmCudaRuntimeArch() != 75)
            return false;
        const char *env = std::getenv("FASTLLM_QWEN4_TP_SHARD_HC");
        if (env && env[0] == '0') return false;
        if (Qwen4UseFp8DenseTp4() && !(env && env[0] == '1')) return false;
        return Qwen4TpShardedHcLayerLimit() > 0;
#else
        return false;
#endif
    }

    bool Qwen4ExpModel::ShouldShardHcWeightName(const std::string &name) const {
        if (!ShouldShardHcTp4()) return false;
        const int limit = Qwen4TpShardedHcLayerLimit();
        if (limit <= 0) return false;
        if (limit >= block_cnt + 10) return true;
        const std::string prefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(name, prefix)) return false;
        const int layer = std::atoi(name.c_str() + prefix.size());
        return layer >= 0 && layer < limit;
    }

    bool Qwen4ExpModel::IsHcPrefixSharded(const std::string &prefix) const {
        if (!tpShardedHc || tpShardedHcLayers <= 0 || threadTpRank < 0 || !threadTpOwner)
            return false;
        if (tpShardedHcLayers >= block_cnt + 10) return true;
        const std::string layerPrefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(prefix, layerPrefix)) return false;
        const int layer = std::atoi(prefix.c_str() + layerPrefix.size());
        return layer >= 0 && layer < tpShardedHcLayers;
    }

    int Qwen4ExpModel::StreamingThreadTpReplicaLayer(const std::string &name) const {
#ifdef USE_CUDA
        if (!threadTpState || threadTpRank >= 0 ||
            (!Qwen4StartsWith(name, languagePrefix) && !Qwen4StartsWith(name, "mtp.")))
            return -1;
        const bool shardHc = ShouldShardHcWeightName(name);
        // These projections are replicated unchanged on every TP rank. Keep
        // norms and lookup tables on the host for PrepareWeights and sharing.
        if ((shardHc || !Qwen4EndsWith(name, ".input_mix_weight_down.weight")) &&
            (shardHc || !Qwen4EndsWith(name, ".input_mix_weight_up.weight")) &&
            (shardHc || !Qwen4EndsWith(name, ".block_inject_weight.weight")) &&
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
        std::vector<int> attnDevices(devices.begin(), devices.begin() + threadTpState->AttnWidth());
        Qwen4CudaDeviceGuard deviceGuard;
        // The loader has joined all readers and finished gate/up merging.
        // Upload one layer before reading the next; the parent owns the shards
        // until PrepareThreadTp transfers them to rank models. Splitting again
        // there reuses these shards without retaining or rereading CPU payloads.
        const bool isTargetRot5 = (layer >= 0 && layer < block_cnt && threadTpState->splitPlane5);
        auto &expertDevs = (layer == block_cnt && threadTpState->splitPlane5) ? attnDevices : devices;
        bool handledPackedLayer = false;
        if (layer >= 0 && !isTargetRot5) {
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
                Qwen4StreamPackedTpExperts(packedGateIt->second, packedDownIt->second, expertDevs,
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
                                   source, down, expertDevs, axis, std::min(layer, block_cnt - 1), false, expert,
                                   layer < block_cnt && threadTpState->routedExpertEp2, isTargetRot5);
            }
        }
        for (const std::string &name : replicas) {
            Data &source = weight.weight.at(name);
            const bool needRank4 = threadTpState->splitPlane5 &&
                Qwen4EndsWith(name, ".mlp.gate.weight") && !Qwen4StartsWith(name, "mtp.");
            Qwen4StreamTpReplica(source, needRank4 ? devices : attnDevices);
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
        const char *sp5Env = std::getenv("FASTLLM_QWEN4_SPLIT_PLANE_5");
        const bool allowSp5 = !(sp5Env && sp5Env[0] == '0');
        const bool useSplitPlane5 = allowSp5 && count == 5 && !ep2 &&
            (num_attention_heads % 4) == 0 && (num_attention_heads % 5) != 0 &&
            (num_k_heads % 4) == 0 && (num_v_heads % 4) == 0 &&
            (num_key_value_heads % 4 == 0 || 4 % num_key_value_heads == 0);
        const int attnCount = useSplitPlane5 ? 4 : count;
        AssertInFastLLM(num_k_heads % attnCount == 0 && num_v_heads % attnCount == 0 &&
                            num_attention_heads % attnCount == 0 &&
                            (num_key_value_heads % attnCount == 0 || attnCount % num_key_value_heads == 0),
                        "Qwen4 TP degree must divide query and linear attention heads.");
        AssertInFastLLM(!GetKVCacheInCPU(), "Qwen4 TP requires CUDA KV caches.");
        threadTpState.reset(new ThreadTpState());
        threadTpState->devices = std::move(devices);
        threadTpState->prefillPleUpload.resize(threadTpState->devices.size());
        threadTpState->splitPlane5 = useSplitPlane5;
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
        const int attnCount = tp.AttnWidth();
        std::vector<int> attnDevices(devices.begin(), devices.begin() + attnCount);
        constexpr char expertTag[] = ".mlp.experts.";
        const size_t expertPos = name.find(expertTag);
        const bool expertWeight = expertPos != std::string::npos;
        if (tp.attentionDp2 && !expertWeight && name.find(".mlp.shared_expert.") == std::string::npos)
            return -1;
        const bool mtpExpert = expertWeight && name.rfind("mtp.", 0) == 0;
        const int expertLayer = expertWeight ? (mtpExpert ? block_cnt - 1 :
            std::atoi(name.c_str() + name.find("layers.") + 7)) : -1;
        auto equalScheme = [&](int width, int parts = 1) {
            AssertInFastLLM(width % attnCount == 0, "Qwen4 TP weight dimension is not divisible.");
            DivisionScheme result;
            for (int r = 0; r < attnCount; ++r) {
                for (int part = 0; part < parts; ++part)
                    result[attnDevices[r]].push_back(
                        {part * width + width * r / attnCount, part * width + width * (r + 1) / attnCount});
            }
            return result;
        };
        DivisionScheme scheme;
        int axis = -1;
        bool useAllDevices = false;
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
            useAllDevices = true;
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
                for (int r = 0; r < attnCount; ++r) {
                    scheme[attnDevices[r]] = {{kd * r / attnCount, kd * (r + 1) / attnCount},
                                              {kd + kd * r / attnCount, kd + kd * (r + 1) / attnCount},
                                              {2 * kd + vd * r / attnCount, 2 * kd + vd * (r + 1) / attnCount}};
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
            const bool splitTargetQsa = qsaLayerSplitTp4 && name.rfind("mtp.", 0) != 0 &&
                name.find("layers.") != std::string::npos;
            if (splitTargetQsa) {
                const int attnLayer = std::atoi(name.c_str() + name.find("layers.") + 7);
                const int group = FullAttentionLayerOrdinal(attnLayer) & 1;
                const int activeDevs[2] = {attnDevices[group * 2], attnDevices[group * 2 + 1]};
                auto activeScheme = [&](int width) {
                    AssertInFastLLM(width % 2 == 0, "Qwen4 QSA Layer-Split weight dimension is not even.");
                    DivisionScheme result;
                    result[activeDevs[0]].push_back({0, width / 2});
                    result[activeDevs[1]].push_back({width / 2, width});
                    return result;
                };
                if (name.find("q_proj.weight") != std::string::npos) {
                    scheme = activeScheme(num_attention_heads * head_dim * 2);
                    axis = 0;
                } else if (name.find("o_proj.weight") != std::string::npos) {
                    scheme = activeScheme(num_attention_heads * head_dim);
                    axis = 1;
                } else if (name.find("k_proj.weight") != std::string::npos ||
                           name.find("v_proj.weight") != std::string::npos) {
                    scheme = activeScheme(num_key_value_heads * head_dim);
                    axis = 0;
                }
                if (axis >= 0) {
                    if (source.dims.size() != 2)
                        source.Reshape({source.dims[0], (int)source.Count(1)});
                    Data bias;
                    std::vector<int> activeVec{activeDevs[0], activeDevs[1]};
                    bool compact = source.dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                        (attnCount == 4 && !tp.hybrid.hostMoe && Qwen4UseFp8DenseTp4() &&
                         source.dataType == DataType::FLOAT16 && Qwen4ShouldQuantizeDenseWeightFp8(name));
                    AssertInFastLLM(
                        SplitMultiCudaWeight(source, bias, activeVec, scheme, axis, true, compact),
                        "Qwen4 QSA Layer-Split TP failed to split " + name);
                    return axis;
                }
            } else if (name.find("q_proj.weight") != std::string::npos) {
                scheme = equalScheme(num_attention_heads * head_dim * 2);
                axis = 0;
            } else if (name.find("o_proj.weight") != std::string::npos) {
                scheme = equalScheme(num_attention_heads * head_dim);
                axis = 1;
            } else if (name.find("k_proj.weight") != std::string::npos ||
                       name.find("v_proj.weight") != std::string::npos) {
                for (int r = 0; r < attnCount; ++r) {
                    int first = r * num_attention_heads / attnCount /
                                (num_attention_heads / num_key_value_heads);
                    int heads = std::max(1, num_key_value_heads / attnCount);
                    scheme[attnDevices[r]] = {{first * head_dim, (first + heads) * head_dim}};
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
                const bool rot5 = !mtpExpert && tp.splitPlane5;
                useAllDevices = !mtpExpert;
                auto &splitDevs = useAllDevices ? devices : attnDevices;
                Qwen4SplitTpExpert(name, source, weight.weight.at(downName), splitDevs, axis,
                                   expertLayer, source.dataType == DataType::NVFP4_BLOCK_16_E4M3, expertId,
                                   !mtpExpert && tp.routedExpertEp2, rot5);
                return axis;
            } else if (axis >= 0) {
                scheme = axis == 0 ? equalScheme(source.dims[0] / 2, 2)
                                   : equalScheme(source.dims[1]);
            }
        } else if (ShouldShardHcWeightName(name) && source.dataType == DataType::FLOAT16 && source.dims.size() == 2) {
            if (Qwen4EndsWith(name, ".input_mix_weight_down.weight") &&
                source.dims[1] == hcCount * embed_dim) {
                scheme = equalScheme(embed_dim, hcCount);
                axis = 1;
            } else if (Qwen4EndsWith(name, ".block_inject_weight.weight") &&
                       source.dims[1] == hcCount * embed_dim) {
                scheme = equalScheme(embed_dim, hcCount);
                axis = 1;
            } else if (Qwen4EndsWith(name, ".input_mix_weight_up.weight") &&
                       source.dims[0] == hcCount * embed_dim) {
                scheme = equalScheme(embed_dim, hcCount);
                axis = 0;
            }
        }
        if (axis >= 0) {
            if (source.dims.size() != 2)
                source.Reshape({source.dims[0], (int)source.Count(1)});
            Data bias;
            auto &targetDevs = useAllDevices ? devices : attnDevices;
            // Explicit head ranges must not be rotated by layer balancing.
            bool direct = source.dataType == DataType::NVFP4_BLOCK_16_E4M3 ||
                (attnCount == 4 && !tp.hybrid.hostMoe && Qwen4UseFp8DenseTp4() &&
                 source.dataType == DataType::FLOAT16 && Qwen4ShouldQuantizeDenseWeightFp8(name));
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
                SplitMultiCudaWeight(source, bias, targetDevs, scheme, axis, true, direct),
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
        const int attnCount = tp.AttnWidth();
        PrepareWeights();
        tp.hybrid.workerCpus = HybridWorkerCpuSets(devices);
        tp.votes.resize(count);
        tp.draftCandidates.resize(count);
        tp.topProbabilities.resize(count);
        AssertInFastLLM(FastllmInitNccl(devices), "Qwen4 TP NCCL initialization failed.");
        bool canReduceBF16 = count == 2 || count == 4;
#ifndef USE_ROCM
        if (!tp.hybrid.hostMoe) qwen4::PrepareLargePeerReduction(devices);
        const bool denseTp = !tp.hybrid.hostMoe && !tp.attentionDp2 && dataType == FLOAT16;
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
        const char *qsaPairEnv = std::getenv("FASTLLM_QWEN4_QSA_PAIR_SPLIT_KV");
        const char *qsaSplitEnv = std::getenv("FASTLLM_QWEN4_QSA_LAYER_SPLIT");
        const bool canPairSplit = attnCount == 4 && num_key_value_heads == 2 &&
            (num_attention_heads % 4) == 0 && (std::max(1, GetPageLen()) % 8) == 0 &&
            !tp.hybrid.hostMoe && FastllmCudaRuntimeArch() == 75;
        const bool explicitLayerSplit = (qsaSplitEnv && qsaSplitEnv[0] == '1');
        const bool enableQsaPairSplit = canPairSplit &&
            ((qsaPairEnv && qsaPairEnv[0] != '\0') ? (qsaPairEnv[0] != '0') : !explicitLayerSplit);
        const bool enableQsaLayerSplit = !enableQsaPairSplit && attnCount == 4 && num_key_value_heads == 2 &&
            (num_attention_heads % 2) == 0 && !tp.hybrid.hostMoe &&
            FastllmCudaRuntimeArch() == 75 && !(qsaSplitEnv && qsaSplitEnv[0] == '0');
        this->qsaPairSplitKvTp4 = enableQsaPairSplit;
        this->qsaLayerSplitTp4 = enableQsaLayerSplit;
        const bool enableHcShard = ShouldShardHcTp4();
        const int hcShardLayers = enableHcShard ? Qwen4TpShardedHcLayerLimit() : 0;
        this->tpShardedHc = enableHcShard;
        this->tpShardedHcLayers = hcShardLayers;
        for (int rank = 0; rank < count; ++rank) {
            auto model = std::unique_ptr<Qwen4ExpModel>(new Qwen4ExpModel());
            model->threadTpRank = rank;
            model->threadTpOwner = &tp;
            model->qsaPairSplitKvTp4 = enableQsaPairSplit;
            model->qsaLayerSplitTp4 = enableQsaLayerSplit;
            model->tpShardedHc = enableHcShard;
            model->tpShardedHcLayers = hcShardLayers;
            model->weight.dicts = weight.dicts;
            model->InitParams();
            // The loader also reads stop IDs from generation/tokenizer config.
            // Rank-local InitParams alone does not recover those IDs.
            model->eos_token_id = eos_token_id;
            model->eos_token_ids = eos_token_ids;
            model->dataType = dataType;
            model->kvCacheDataType = kvCacheDataType;
            model->maxBatch = maxBatch;
            model->max_positions = max_positions;
            model->kvMemConfig = kvMemConfig;
            const int attnWidth = tp.attentionDp2 ? 1 : attnCount;
            model->num_k_heads = num_k_heads / attnWidth;
            model->num_v_heads = num_v_heads / attnWidth;
            model->num_attention_heads = enableQsaLayerSplit ? (num_attention_heads / 2) : (num_attention_heads / attnWidth);
            model->num_key_value_heads = std::max(1, num_key_value_heads / attnWidth);
            if (enableQsaLayerSplit) {
                for (int l = 0; l < model->block_cnt; ++l) {
                    if (!model->IsLinearAttentionLayer(l) && model->IsActiveFullAttentionLayer(l)) {
                        model->kvCacheId = l;
                        break;
                    }
                }
            }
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
        int dflashDraftDev = devices[0];
        if (dflash) {
            tp.hasDFlash = true;
            tp.dflashLookahead = dflash->Lookahead();
        }
        if (dflash && !tp.attentionDp2) {
            if (!tp.ranks[0]->dflash) {
                tp.ranks[0]->dflash = std::move(this->dflash);
            }
            if (const char *env = std::getenv("FASTLLM_DFLASH_DRAFT_DEVICE"); env && env[0] != '\0') {
                char *end = nullptr;
                long parsed = std::strtol(env, &end, 10);
                if (end != env && parsed >= 0 && parsed < 64) {
                    dflashDraftDev = int(parsed);
                }
            }
            const size_t draftRows = size_t(std::max(1, maxBatch)) * tp.dflashLookahead;
            if (dflashDraftDev == devices[0]) {
#ifndef USE_ROCM
                if ((devices.size() == 2 || devices.size() == 4) && qwen4::DecodeFusion::Current().peerTransport()) {
                    tp2DraftHead = qwen4::TryInitPeerDraftHead(
                        devices, draftRows, embed_dim, tp.ranks[0]->dflash->SelectorTopK());
                }
#endif
                if (!tp2DraftHead && devices.size() == 2) {
                    tp2DraftHead = FastllmInitTP2DraftHead(
                        devices[0], devices[1], draftRows, embed_dim, tp.ranks[0]->dflash->SelectorTopK());
                } else if (!tp2DraftHead && (devices.size() == 4 || devices.size() == 5)) {
                    tp2DraftHead = FastllmInitTPDraftHead(
                        devices, draftRows, embed_dim, tp.ranks[0]->dflash->SelectorTopK());
                }
            }
            tp.ranks[0]->dflash->BindForTpRank0(*this, dflashDraftDev, tp2DraftHead, devices);
            FastllmCudaSetDevice(devices[0]);
            std::printf("[Qwen4 TP] DFlash2 bound on rank 0 (draft cuda:%d, lookahead=%d, tp_head=%d, world=%zu).\n",
                        dflashDraftDev, tp.dflashLookahead, tp2DraftHead ? int(devices.size()) : 0, devices.size());
            std::fflush(stdout);
        }
        const bool enableFp8Dense = (attnCount == 4 && !tp.hybrid.hostMoe && Qwen4UseFp8DenseTp4());
        size_t fp8DenseOrigBytesRank0 = 0, fp8DenseNewBytesRank0 = 0;
        int fp8DenseCountRank0 = 0;
        bool boundTpDraftHeads = false;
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
                continue;
            }
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (name == languagePrefix + "embed_tokens.weight" &&
                source.dataType != DataType::DATA_GGUF_FORMAT) {
                const char *pinEmbEnv = std::getenv("FASTLLM_QWEN4_PINNED_EMBED");
                const char *peerEnv = std::getenv("FASTLLM_QWEN4_NGRAM_PEER_DEVICE");
                const bool defaultPinEmb = (attnCount == 4 && FastllmCudaRuntimeArch() == 75) ||
                    (peerEnv && peerEnv[0] != '\0');
                const bool wantPinnedEmb = (pinEmbEnv && pinEmbEnv[0] == '1') ||
                    ((!pinEmbEnv || pinEmbEnv[0] != '0') && defaultPinEmb);
                if (wantPinnedEmb) {
                    source.ToDevice(DataDevice::CPU);
                    void *dEmb = FastllmCudaQwen4PinSharedHostBuffer(source.cpuData, source.GetBytes());
                    if (dEmb != nullptr) {
                        const double embMiB = double(source.GetBytes()) / (1024.0 * 1024.0);
                        for (int r = 0; r < count; ++r) {
                            Data &local = tp.ranks[r]->weight[name];
                            local = source;
                            local.cpuData = nullptr;
                            local.cudaData = dEmb;
                            local.dataDevice = DataDevice::CUDA;
                            local.dataDeviceIds = {devices[r]};
                            local.isFake = true;
                            local.isModelWeight = true;
                            local.lockInCPU = false;
                        }
                        std::printf("[Qwen4 TP] Shared pinned GPU-direct embed_tokens.weight (%.2f MiB, 0 MiB TP VRAM) ready!\n",
                                    embMiB);
                        std::fflush(stdout);
                        continue;
                    }
                }
            }
#endif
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
                    auto shardIt = source.multiDeviceDatas.find(devices[r]);
                    if (shardIt == source.multiDeviceDatas.end()) continue;
                    Data *shard = shardIt->second;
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
                int activeGroup = -1;
                if (enableQsaLayerSplit && name.find(".self_attn.") != std::string::npos &&
                    name.rfind("mtp.", 0) != 0 && name.find("layers.") != std::string::npos) {
                    const int attnLayer = std::atoi(name.c_str() + name.find("layers.") + 7);
                    activeGroup = FullAttentionLayerOrdinal(attnLayer) & 1;
                }
                const bool fp8DirectReplica = enableFp8Dense && source.dataType == DataType::FLOAT16 &&
                    Qwen4ShouldQuantizeDenseWeightFp8(name);
                const bool needRank4Replica = !tp.splitPlane5 ||
                    (Qwen4EndsWith(name, ".mlp.gate.weight") && !Qwen4StartsWith(name, "mtp."));
                source.ToDevice(DataDevice::CPU);
                for (int r = 0; r < count; ++r) {
                    if (tp.splitPlane5 && r == 4 && !needRank4Replica) continue;
                    if (activeGroup >= 0 && (r >> 1) != activeGroup) continue;
                    Qwen4CopyTpReplica(source, tp.ranks[r]->weight[name], devices[r], fp8DirectReplica);
                }
                // Rank-local copies own their CUDA storage. Host lookup tables
                // shared by reference took the early continue above; no rank
                // needs this replicated weight's parent CPU payload anymore.
                source.FreeSpace();
            }
            static const bool dflashNativeHead = []() {
                const char *e = std::getenv("FASTLLM_DFLASH_NATIVE_HEAD");
                return !(e && e[0] == '0');
            }();
            if (!dflashNativeHead && name == "lm_head.weight" && tp.hasDFlash && tp.ranks[0]->dflash && tp2DraftHead && !boundTpDraftHeads) {
                std::vector<Data*> headShards;
                headShards.reserve(devices.size());
                for (size_t r = 0; r < devices.size(); ++r) {
                    headShards.push_back(&tp.ranks[r]->weight["lm_head.weight"]);
                }
                tp.ranks[0]->dflash->BindTp2DraftHeads(devices, headShards);
                boundTpDraftHeads = tp.ranks[0]->dflash->HasTp2DraftHeads();
                AssertInFastLLM(boundTpDraftHeads, "Qwen4 TP DFlash2 sharded draft head binding failed.");
            }
            if (name == "lm_head.weight" && !tp.hasDFlash && HasMtpWeights() &&
                Qwen4MtpDraftsPerStep() > 0) {
                for (int r = 0; r < count; ++r) {
                    FastllmCudaSetDevice(devices[r]);
                    tp.ranks[r]->PrepareMtpDraftLmHeadWeight();
                }
                FastllmCudaSetDevice(devices.front());
            }
            if (enableFp8Dense && Qwen4ShouldQuantizeDenseWeightFp8(name)) {
                for (int r = 0; r < count; ++r) {
                    auto it = tp.ranks[r]->weight.weight.find(name);
                    if (it == tp.ranks[r]->weight.weight.end()) continue;
                    Data &local = it->second;
                    if (local.dataDevice != DataDevice::CUDA || local.cudaData == nullptr ||
                        local.isFake || local.dataType != DataType::FLOAT16 ||
                        local.dims.size() != 2 || local.dims[0] <= 0 ||
                        local.dims[1] <= 0 || (local.dims[1] % 128) != 0) {
                        continue;
                    }
                    const size_t origBytes = local.GetBytes();
                    Data q;
                    if (FastllmCudaQuantizeLinearWeightFP8E4M3Block128(local, q)) {
                        q.name = local.name;
                        q.weightType = local.weightType;
                        q.isModelWeight = local.isModelWeight;
                        const size_t newBytes = q.GetBytes();
                        local.FreeSpace();
                        local = q;
                        q.isFake = true;
                        if (r == 0) {
                            fp8DenseOrigBytesRank0 += origBytes;
                            fp8DenseNewBytesRank0 += newBytes;
                            fp8DenseCountRank0 += 1;
                        }
                    }
                }
            }
            if (dflashNativeHead && name == "lm_head.weight" && tp.hasDFlash && tp.ranks[0]->dflash && tp2DraftHead && !boundTpDraftHeads) {
                std::vector<Data*> headShards;
                headShards.reserve(devices.size());
                for (size_t r = 0; r < devices.size(); ++r) {
                    headShards.push_back(&tp.ranks[r]->weight["lm_head.weight"]);
                }
                tp.ranks[0]->dflash->BindTp2DraftHeads(devices, headShards);
                boundTpDraftHeads = tp.ranks[0]->dflash->HasTp2DraftHeads();
                AssertInFastLLM(boundTpDraftHeads, "Qwen4 TP DFlash2 native sharded draft head binding failed.");
            }
            static const bool enableFp8MarlinMoe = []() {
                const char *v = std::getenv("FASTLLM_QWEN4_FP8_MARLIN_MOE");
                return v != nullptr && v[0] == '1';
            }();
            const bool residentFp8 = enableFp8MarlinMoe && !mtpExpert && source.dataType == FP8_E4M3 && dataType == FLOAT16 &&
                !tp.hybrid.hostMoe && !tp.routedExpertEp2;
            if (expertWeight && (source.dataType == NVFP4_BLOCK_16_E4M3 || residentFp8)) {
                const int layer = mtpExpert ? block_cnt : expertLayer;
                if (++compactLayerCounts[layer] == num_experts * 2) {
                    // Repack each layer immediately to release small source
                    // allocations before their CUDA page overhead exhausts memory.
                    const int expertRankLimit = (mtpExpert && tp.splitPlane5) ? attnCount : count;
                    for (int r = 0; r < expertRankLimit; ++r) {
                        FastllmCudaSetDevice(devices[r]);
                        auto &experts =
                            mtpExpert ? tp.ranks[r]->mtpMoeWeights : tp.ranks[r]->weights[layer];
                        if (experts[2]->dims[0] == 0 &&
                            (experts.size() < 6 || !experts[4] || experts[4]->dims[0] == 0))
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
            for (int r = 0; r < attnCount; ++r) {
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
            tp.ranks[0]->dflash->BindEmbedding(*tp.ranks[0], dflashDraftDev);
            if (tp2DraftHead && !boundTpDraftHeads) {
                std::vector<Data*> headShards;
                headShards.reserve(devices.size());
                for (size_t r = 0; r < devices.size(); ++r) {
                    headShards.push_back(&tp.ranks[r]->weight["lm_head.weight"]);
                }
                tp.ranks[0]->dflash->BindTp2DraftHeads(devices, headShards);
                AssertInFastLLM(tp.ranks[0]->dflash->HasTp2DraftHeads(),
                                "Qwen4 TP DFlash2 sharded draft head binding failed.");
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
        if (enableFp8Dense && fp8DenseCountRank0 > 0) {
            FastllmCudaClearBigBufferAll();
            for (int d : devices) {
                FastllmCudaSetDevice(d);
                FastllmCudaReleaseIdleCachedBuffers(d);
            }
        }
#if !defined(USE_ROCM)
        if (FastllmCudaRuntimeArch() == 75 && enableFp8Dense && fp8DenseCountRank0 > 0 && attnCount == 4) {
            const char *dualEnv = std::getenv("FASTLLM_SM75_DUAL_FP16_CACHE");
            const auto freeSizes = FastllmCudaGetFreeSizes();
            const long long free0 = (devices[0] >= 0 && devices[0] < (int)freeSizes.size()) ? freeSizes[devices[0]] : 0;
            const bool wantDualFp16 = (dualEnv && dualEnv[0] != '\0')
                ? (dualEnv[0] != '0')
                : (free0 >= (7680LL << 20)); // Auto-enable on NVFP4 (>=7.5 GiB free); skip on tight-VRAM FP8 (~5.5 GiB)
            if (wantDualFp16) {
                for (int r = 0; r < count; ++r) {
                    const int dev = devices[r];
                    FastllmCudaSetDevice(dev);
                    auto &wmap = tp.ranks[r]->weight.weight;
                    if (tp.splitPlane5 && r == 4) {
                        const char *lmMultiEnv = std::getenv("FASTLLM_SM75_LMHEAD_W8A16_MULTI");
                        const bool useLmHeadMulti = !(lmMultiEnv && lmMultiEnv[0] == '0');
                        const bool wantLmHeadDualFp16 = !useLmHeadMulti && (free0 >= (8192LL << 20));
                        if (wantLmHeadDualFp16) {
                            auto it = wmap.find("lm_head.weight");
                            if (it != wmap.end()) {
                                Data &w = it->second;
                                if (w.dataDevice == DataDevice::CUDA && w.cudaData && !w.isFake &&
                                    w.dataType == DataType::FP8_E4M3_BLOCK_128 && w.dims.size() == 2 &&
                                    w.dims[0] > 0 && w.dims[1] > 0 && (w.dims[1] % 128) == 0) {
                                    FastllmCudaRegisterDualFp16Weight(dev, w.cudaData, w.dims[0], w.dims[1]);
                                }
                            }
                        }
                        FastllmCudaFinalizeDualFp16Cache(dev);
                        continue;
                    }
                    auto findW = [&](const std::string &k) -> Data * {
                        auto it = wmap.find(k);
                        if (it == wmap.end() || it->second.dataDevice != DataDevice::CUDA ||
                            !it->second.cudaData || it->second.dims.size() != 2) return nullptr;
                        return &it->second;
                    };
                    auto regRouterShared = [&](const std::string &mlp) {
                        Data *rt = findW(mlp + "gate.weight");
                        Data *gu = findW(mlp + "shared_expert.gateup_proj.weight");
                        Data *gt = findW(mlp + "shared_expert_gate.weight");
                        if (rt && gu && gt && rt->dataType == DataType::FLOAT16 &&
                            gu->dataType == DataType::FP8_E4M3_BLOCK_128 && gt->dataType == DataType::FLOAT16 &&
                            rt->dims[1] == gu->dims[1] && rt->dims[1] == gt->dims[1] && (rt->dims[1] % 128) == 0) {
                            const int padK = (rt->dims[0] + gu->dims[0] + gt->dims[0] + 7) & ~7;
                            FastllmCudaRegisterDualFp16Packed4(
                                dev,
                                rt->cudaData, false, rt->dims[0],
                                gu->cudaData, true, gu->dims[0],
                                gt->cudaData, false, gt->dims[0],
                                nullptr, false, 0,
                                rt->dims[1], padK, true);
                        }
                    };
                    auto regGdnPacked = [&](const std::string &lin) {
                        Data *qkv = findW(lin + "in_proj_qkv.weight");
                        Data *z = findW(lin + "in_proj_z.weight");
                        Data *b = findW(lin + "in_proj_b.weight");
                        Data *a = findW(lin + "in_proj_a.weight");
                        if (qkv && z && b && a &&
                            qkv->dataType == DataType::FP8_E4M3_BLOCK_128 && z->dataType == DataType::FP8_E4M3_BLOCK_128 &&
                            b->dataType == DataType::FLOAT16 && a->dataType == DataType::FLOAT16 &&
                            qkv->dims[1] == z->dims[1] && qkv->dims[1] == b->dims[1] && qkv->dims[1] == a->dims[1] &&
                            (qkv->dims[1] % 128) == 0) {
                            const int totK = qkv->dims[0] + z->dims[0] + b->dims[0] + a->dims[0];
                            FastllmCudaRegisterDualFp16Packed4(
                                dev,
                                qkv->cudaData, true, qkv->dims[0],
                                z->cudaData, true, z->dims[0],
                                b->cudaData, false, b->dims[0],
                                a->cudaData, false, a->dims[0],
                                qkv->dims[1], totK, true);
                        }
                    };
                    auto regQsaPacked = [&](const std::string &attn) {
                        Data *qw = findW(attn + "q_proj.weight");
                        Data *kw = findW(attn + "k_proj.weight");
                        Data *vw = findW(attn + "v_proj.weight");
                        Data *iw = findW(attn + "indexer.index_qk_proj.weight");
                        if (qw && kw && vw &&
                            qw->dataType == DataType::FP8_E4M3_BLOCK_128 &&
                            kw->dataType == DataType::FP8_E4M3_BLOCK_128 &&
                            vw->dataType == DataType::FP8_E4M3_BLOCK_128 &&
                            qw->dims[1] == kw->dims[1] && qw->dims[1] == vw->dims[1] && (qw->dims[1] % 128) == 0) {
                            if (iw && iw->dataType == DataType::FP8_E4M3_BLOCK_128 && iw->dims[1] == qw->dims[1]) {
                                const int totK = qw->dims[0] + kw->dims[0] + vw->dims[0] + iw->dims[0];
                                FastllmCudaRegisterDualFp16Packed4(
                                    dev,
                                    qw->cudaData, true, qw->dims[0],
                                    kw->cudaData, true, kw->dims[0],
                                    vw->cudaData, true, vw->dims[0],
                                    iw->cudaData, true, iw->dims[0],
                                    qw->dims[1], totK, true);
                            } else {
                                const int totK = qw->dims[0] + kw->dims[0] + vw->dims[0];
                                FastllmCudaRegisterDualFp16Packed4(
                                    dev,
                                    qw->cudaData, true, qw->dims[0],
                                    kw->cudaData, true, kw->dims[0],
                                    vw->cudaData, true, vw->dims[0],
                                    nullptr, false, 0,
                                    qw->dims[1], totK, true);
                            }
                        }
                    };
                    auto regHcDownInject = [&](const std::string &hc) {
                        Data *dn = findW(hc + "input_mix_weight_down.weight");
                        Data *inj = findW(hc + "block_inject_weight.weight");
                        if (dn && inj && dn->dataType == DataType::FP8_E4M3_BLOCK_128 &&
                            inj->dataType == DataType::FLOAT16 && dn->dims[1] == inj->dims[1] &&
                            (dn->dims[1] % 128) == 0) {
                            const int padK = (dn->dims[0] + inj->dims[0] + 7) & ~7;
                            FastllmCudaRegisterDualFp16Packed4(
                                dev,
                                dn->cudaData, true, dn->dims[0],
                                inj->cudaData, false, inj->dims[0],
                                nullptr, false, 0,
                                nullptr, false, 0,
                                dn->dims[1], padK, true);
                        }
                    };
                    for (int l = 0; l < block_cnt; ++l) {
                        const std::string lp = languagePrefix + "layers." + std::to_string(l) + ".";
                        regRouterShared(lp + "mlp.");
                        regHcDownInject(lp + "attn_hyper_connection.");
                        regHcDownInject(lp + "mlp_hyper_connection.");
                        if (IsLinearAttentionLayer(l)) regGdnPacked(lp + "linear_attn.");
                        else regQsaPacked(lp + "self_attn.");
                    }
                    regRouterShared("mtp.layers.0.mlp.");
                    regHcDownInject("mtp.layers.0.attn_hyper_connection.");
                    regHcDownInject("mtp.layers.0.mlp_hyper_connection.");
                    regQsaPacked("mtp.layers.0.self_attn.");
                    // Register remaining FP8 dense weights (out_proj, o_proj, shared down_proj, HC down/up, PLE, mtp.fc_*).
                    // Wave 4C-2c: skip lm_head.weight when Sm75W8A16TcSmemBSplit2MultiRowKernel is enabled
                    // (faster on M=17..64 via 2x lower HBM traffic AND frees 194-243 MiB/GPU for +70K..88K KV tokens!).
                    const char *lmMultiEnv = std::getenv("FASTLLM_SM75_LMHEAD_W8A16_MULTI");
                    const bool useLmHeadMulti = !(lmMultiEnv && lmMultiEnv[0] == '0');
                    const bool wantLmHeadDualFp16 = !useLmHeadMulti && (free0 >= (8192LL << 20));
                    for (auto &kv : wmap) {
                        if (kv.first == "lm_head.weight" && !wantLmHeadDualFp16) continue;
                        Data &w = kv.second;
                        if (w.dataDevice != DataDevice::CUDA || !w.cudaData || w.isFake ||
                            w.dataType != DataType::FP8_E4M3_BLOCK_128 || w.dims.size() != 2 ||
                            w.dims[0] <= 0 || w.dims[1] <= 0 || (w.dims[1] % 128) != 0) {
                            continue;
                        }
                        FastllmCudaRegisterDualFp16Weight(dev, w.cudaData, w.dims[0], w.dims[1]);
                    }
                    FastllmCudaFinalizeDualFp16Cache(dev);
                }
                int nSingle = 0, nPacked = 0;
                const size_t bytes0 = FastllmCudaDualFp16CacheBytes(devices[0], &nSingle, &nPacked);
                const auto freeAfter = FastllmCudaGetFreeSizes();
                const long long free0After = (devices[0] >= 0 && devices[0] < (int)freeAfter.size()) ? freeAfter[devices[0]] : 0;
                std::printf("[Qwen4 TP] Dual-Format Persistent FP16 Cache: %d singles, %d packed, %.1f MiB/GPU (free: %.2f -> %.2f GiB).\n",
                            nSingle, nPacked, bytes0 / (1024.0 * 1024.0),
                            free0 / (1024.0 * 1024.0 * 1024.0),
                            free0After / (1024.0 * 1024.0 * 1024.0));
            }
        }
#endif
        FastllmCudaSetDevice(devices.front());
#if defined(__GLIBC__)
        // Return released TP source allocations before prefill warmup peaks.
        malloc_trim(0);
#endif
        const auto &rank = *tp.ranks.front();
        std::printf("[Qwen4 %s] %d ranks ready%s (linear heads %d/%d, Q/KV heads %d/%d per rank, qsaLayerSplit=%d, qsaPairSplitKv=%d, hcShard=%d, fp8Dense=%d [%d tensors: %.1f->%.1f MiB, saved %.1f MiB/GPU]).\n",
                    tp.attentionDp2 ? "DP2/EP2" : (tp.splitPlane5 ? "SplitPlane5" : "TP"), count,
                    tp.splitPlane5 ? " [4-Attn + 5-Rot4of5-MoE + 5-way lm_head]" : "",
                    rank.num_k_heads, rank.num_v_heads,
                    rank.num_attention_heads, rank.num_key_value_heads, enableQsaLayerSplit ? 1 : 0,
                    enableQsaPairSplit ? 1 : 0, enableHcShard ? 1 : 0,
                    enableFp8Dense ? 1 : 0, fp8DenseCountRank0,
                    fp8DenseOrigBytesRank0 / (1024.0 * 1024.0),
                    fp8DenseNewBytesRank0 / (1024.0 * 1024.0),
                    (fp8DenseOrigBytesRank0 - fp8DenseNewBytesRank0) / (1024.0 * 1024.0));
        std::fflush(stdout);
#endif
    }

    thread_local bool qwen4SpReduceScatter = false;

    int Qwen4ExpModel::ThreadTpWorldSize() const {
        return (threadTpRank >= 0 && threadTpOwner != nullptr)
            ? threadTpOwner->AttnWidth() : 0;
    }

    bool Qwen4ExpModel::IsSplitPlane5Rank4() const {
        return threadTpRank == 4 && threadTpOwner != nullptr && threadTpOwner->splitPlane5;
    }

    bool Qwen4ExpModel::ThreadTpExchangeQsaSlices(Data &selected, const std::vector<int> &rowStarts,
                                                  const std::vector<int> &rowCounts) {
#ifdef USE_CUDA
        if (threadTpRank < 0 || !threadTpOwner || threadTpOwner->splitPlane5) return false;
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
            data.dims.size() != 3 || data.dims[0] != 1 || (data.dims[1] % tpSize) != 0) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        const int localRows = data.dims[1] / tpSize;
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
        if (!threadTpOwner->hybrid.hostMoe &&
            !(threadTpOwner->dpVerifyWave && FastllmCudaGraphIsCapturingFast())) {
            ok = tpSize == 4
                ? FastllmTryTP4DirectP2PReduceScatter(data.cudaData, local.cudaData, (int)data.Count(0), data.dataType, device)
                : FastllmTryTP2DirectP2PCombineReduceScatter(data.cudaData, local.cudaData, (int)data.Count(0),
                                                             data.dataType, device, combine);
        }
#endif
        if (!ok) {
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

    bool Qwen4ExpModel::ThreadTpAllGatherRows(const Data &local, Data &full) {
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
        if (full.dataDevice != DataDevice::CUDA || full.dataType != local.dataType ||
            full.dims != std::vector<int>{1, localRows * tpSize, cols} || !full.cudaData ||
            full.dataDeviceIds != std::vector<int>{device}) {
            full.FreeSpace();
            full.dataType = local.dataType;
            full.UpdateUnitSize();
            full.dataDevice = DataDevice::CUDA;
            full.dataDeviceIds = {device};
            full.Resize({1, localRows * tpSize, cols});
            full.Allocate(false);
        }
        bool ok = false;
#ifndef USE_ROCM
        if (!threadTpOwner->hybrid.hostMoe &&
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
#ifndef USE_ROCM
        if (threadTpOwner->splitPlane5) {
            auto attnBar = [](void *p) { static_cast<ThreadTpState *>(p)->AttnBarrier(); };
            AssertInFastLLM(FastllmCudaQwen4Tp4P2PBroadcastFromRank(
                threadTpRank, rootRank, threadTpOwner->devices.data(),
                data.cudaData, data.cudaData, data.GetBytes(),
                attnBar, threadTpOwner),
                "Qwen4 SplitPlane5 P2P broadcast from rank failed.");
            return;
        }
#endif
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
#ifndef USE_ROCM
        if (!threadTpOwner->hybrid.hostMoe &&
            threadTpOwner->devices.size() == 2 &&
            FastllmTryTP2HostAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                       device)) {
            return;
        }
        const bool isSp5 = threadTpOwner->splitPlane5;
        if (allowDeferPrefillAllReduce && !threadTpOwner->hybrid.hostMoe &&
            threadTpOwner->AttnWidth() == 4 &&
            (FastllmCudaGraphIsCapturingFast() || (isSp5 && inTargetBatchForward)) &&
            data.dataType == DataType::FLOAT16 && data.Count(0) >= 2048 &&
            data.Count(0) <= 131072 && (data.Count(0) % 2048) == 0 &&
            !Qwen4TensorDumpDirectory() && FastllmCudaCustomPush16BReady4(device)) {
            deferredPrefillAllReduceData = &data;
            return;
        }
        if (isSp5 && deferredPrefillAllReduceIsMoe && !threadTpOwner->hybrid.hostMoe &&
            data.dataType == DataType::FLOAT16 && data.Count(0) >= 2048 &&
            data.Count(0) <= 131072 && (data.Count(0) % 2048) == 0) {
            deferredPrefillAllReduceIsMoe = false;
            const int rows = int(data.Count(0) / 2048);
            if (FastllmCudaCustomPush16BMoeReduce5to4(data.cudaData, rows, device)) {
                return;
            }
        }
        deferredPrefillAllReduceIsMoe = false;
        if (isSp5 && !threadTpOwner->hybrid.hostMoe &&
            data.dataType == DataType::FLOAT16 && data.Count(0) <= 131072 &&
            FastllmCudaCustomPushAllReduceAttn4(data.cudaData, data.cudaData, int(data.Count(0)), int(data.dataType), device)) {
            return;
        }
        if (!threadTpOwner->hybrid.hostMoe && !isSp5 &&
            (threadTpOwner->devices.size() == 2 || threadTpOwner->devices.size() == 4) &&
            FastllmCudaGraphIsCapturingFast()) {
            // All ranks capture the same segment concurrently. Bind this
            // graph's buffers directly and leave unsupported links to NCCL.
            TransientAllReduceInputs capturedInputs(true);
            FastllmNcclAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType, device);
            return;
        }
#endif
        if (!threadTpOwner->hybrid.hostMoe &&
            FastllmTryTP2P2PAllReduce(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                      device)) {
            return;
        }
#ifndef USE_ROCM
        if (allowDeferPrefillAllReduce && !threadTpOwner->hybrid.hostMoe &&
            threadTpOwner->AttnWidth() == 4 && !FastllmCudaGraphIsCapturingFast() &&
            data.dataType == DataType::FLOAT16 && data.Count(0) >= 2097152 &&
            (data.Count(0) % 2048) == 0 && !Qwen4TensorDumpDirectory()) {
            static const bool enableOverlap = []() {
                const char *e = std::getenv("FASTLLM_QWEN4_AR_HC_OVERLAP");
                return !(e && e[0] == '0');
            }();
            static const bool int8Ar = []() {
                const char *e = std::getenv("FASTLLM_QWEN4_INT8_AR");
                return !(e && e[0] == '0');
            }();
            if (enableOverlap && int8Ar) {
                deferredPrefillAllReduceData = &data;
                return;
            }
        }
        if (!threadTpOwner->hybrid.hostMoe && threadTpOwner->AttnWidth() == 4 &&
            !FastllmCudaGraphIsCapturingFast() &&
            data.dataType == DataType::FLOAT16 && data.Count(0) <= 131072 &&
            FastllmCudaCustomPushAllReduceAttn4(data.cudaData, data.cudaData, int(data.Count(0)), int(data.dataType), device)) {
            return;
        }
        if (!threadTpOwner->hybrid.hostMoe && threadTpOwner->AttnWidth() == 4 &&
            !FastllmCudaGraphIsCapturingFast() &&
            FastllmCudaQwen4Tp4P2PAllReduce(
                threadTpRank, threadTpOwner->devices.data(), data.cudaData,
                int(data.Count(0)), int(data.dataType),
                [](void *p) { static_cast<ThreadTpState *>(p)->AttnBarrier(); }, threadTpOwner)) {
            return;
        }
        if (!threadTpOwner->hybrid.hostMoe && qwen4::TryLargePeerReduction(
                data.cudaData, data.cudaData, data.Count(0), data.dataType, device)) return;
        if (!threadTpOwner->hybrid.hostMoe && threadTpOwner->devices.size() == 2 &&
            FastllmTryTP2DirectP2PAllReduce(data.cudaData, data.Count(0), data.dataType, device)) {
            return;
        }
#endif
        // The NCCL wrapper owns both host submission boundaries and bypasses
        // them during capture. Repeating those waits here adds another rank
        // wakeup without extending the protected submission interval.
        // Other capture modes and unsupported eager peer paths use NCCL.
        if (isSp5) {
            std::fprintf(stderr, "[SP5-ERR] ThreadTpAllReduce fell through to 5-rank NCCL on rank=%d dtype=%d count=%llu cap=%d!\n",
                         threadTpRank, int(data.dataType), (unsigned long long)data.Count(0),
                         int(FastllmCudaGraphIsCapturingFast()));
            std::fflush(stderr);
            AssertInFastLLM(false, "Qwen4 SplitPlane5 ThreadTpAllReduce must never call 5-rank NCCL.");
        }
        FastllmNcclAllReduceNoCustom(data.cudaData, data.cudaData, data.Count(0), data.dataType,
                                     device);
#endif
    }

    bool Qwen4ExpModel::ThreadTpAllTrue(bool value) {
        if (threadTpRank < 0)
            return value;
        return threadTpOwner->AllTrue(threadTpRank, value);
    }

    bool Qwen4ExpModel::ThreadTpAttnAllTrue(bool value) {
        if (threadTpRank < 0)
            return value;
        return threadTpOwner->AttnAllTrue(threadTpRank, value);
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
#if !defined(USE_ROCM)
        if ((devices.size() == 4 || devices.size() == 5) && rows > 0 && (vocabSize & 3) == 0 && (range.first & 3) == 0 && (width & 3) == 0) {
            if (rank == 0) {
                auto dims = logits.dims;
                dims.back() = vocabSize;
                AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(gatheredLogits, DataType::FLOAT32,
                                                                 dims, devices[0]),
                                "Qwen4 TP could not allocate full sampling logits.");
            }
            Barrier();
            if (gatheredLogits.cudaData &&
                FastllmCudaQwen4TpNGatherLogitsP2P(
                    rank, int(devices.size()), devices.data(), logits.cudaData, gatheredLogits.cudaData,
                    rows, vocabSize, range.first, width,
                    [](void *p) { static_cast<ThreadTpState *>(p)->Barrier(); }, this)) {
                if (rank == 0 && consume) {
                    Qwen4CudaDeviceGuard deviceGuard({devices.front()});
                    consume();
                }
                Barrier();
                return;
            }
        }
#endif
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
        auto rankBody = [&](int r) {
            CudaPrefillReservationScope reservation(r < (int)ranks.size() && ranks[r]
                ? &ranks[r]->prefillReservation : nullptr);
            hybrid.BindWorker(r);
            FastllmCudaSetDevice(devices[r]);
            static thread_local Executor executor;
            struct Restore {
                void *old;
                bool oldTp;
                int oldRank;
                bool oldCaptureMode;
                ~Restore() {
                    SetCurrentThreadExecutor(old);
                    qwen4ThreadTpExecution = oldTp;
                    qwen4ThreadTpRank = oldRank;
                    FastllmCudaGraphSetManagedCaptureOnly(oldCaptureMode);
                }
            } restore{GetExecutor(), qwen4ThreadTpExecution, qwen4ThreadTpRank,
                      FastllmCudaGraphSetManagedCaptureOnly(true)};
            qwen4ThreadTpExecution = true;
            qwen4ThreadTpRank = r;
            SetCurrentThreadExecutor(&executor);
            executor.SetFirstDevice("cuda:" + std::to_string(devices[r]));
            try {
                run(r);
                if (syncStreams) FastllmCudaSyncCurrentThreadStream();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[Qwen4 TP rank %d error]: %s\n", r, e.what());
                {
                    std::lock_guard<std::mutex> lock(barrierMutex);
                    rankFailed.store(true, std::memory_order_release);
                }
                barrierCv.notify_all();
                throw;
            } catch (...) {
                std::fprintf(stderr, "[Qwen4 TP rank %d error]: unknown exception\n", r);
                {
                    std::lock_guard<std::mutex> lock(barrierMutex);
                    rankFailed.store(true, std::memory_order_release);
                }
                barrierCv.notify_all();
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
            arrivedMask = 0;
            generation.fetch_add(1, std::memory_order_release);
            attnArrived.store(0, std::memory_order_relaxed);
            attnGen.fetch_add(1, std::memory_order_release);
            for (int g = 0; g < 2; ++g) {
                pairArrived[g].store(0, std::memory_order_relaxed);
                pairGen[g].fetch_add(1, std::memory_order_release);
            }
            rankFailed.store(false, std::memory_order_release);
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (AttnWidth() == 4) {
                FastllmCudaQwen4Tp4P2PResetSlots();
            }
#endif
        }
        for (const auto &error : errors) if (error) std::rethrow_exception(error);
    }
#endif

    std::vector<int> Qwen4ExpModel::ForwardThreadTp(
        int batch, const Data &inputIds, const Data &attentionMask, const Data &positionIds,
        std::vector<std::pair<Data, Data>> &pastKeyValues, const GenerationConfig &generationConfig,
        const LastTokensManager &lastTokens, std::vector<std::vector<float> *> *logits,
        const Data *precomputedEmbedding, const Qwen4VisualPatch *visualPatch) {
#ifdef USE_CUDA
        ThreadTpState &tp = *threadTpState;
        if (tp.attentionDp2) {
            if (precomputedEmbedding || batch != 1)
                throw std::invalid_argument("Qwen4 DP2 single-request forward requires one text request");
            return ForwardDpRequests(inputIds, {const_cast<Data*>(&attentionMask)}, {const_cast<Data*>(&positionIds)},
                {inputIds.dims.at(1)}, {&pastKeyValues}, {generationConfig}, lastTokens, logits);
        }
        const Data *key = &pastKeyValues[0].first;
        const bool hasVisualPatch = (visualPatch != nullptr && !visualPatch->tokenOffsets.empty());
        bool hasMultimodalInput = (precomputedEmbedding != nullptr || hasVisualPatch);
        std::vector<ResponseContext::PrefixImage> prefixImages;
        int mediaEnd = 0;
        int kvMemTokens = 0;
        std::string prefixSessionKey;
        float mropePositionDelta = 0.0f;
        {
            std::lock_guard<std::mutex> lock(stateMutex);
            const auto found = requestStates.find(key);
            if (found != requestStates.end()) {
                const auto &state = found->second;
                prefixSessionKey = state.prefixSessionKey;
                kvMemTokens = state.kvMemTokens;
                hasMultimodalInput |= state.hasMultimodalInput;
                if (hasMultimodalInput) {
                    prefixImages = state.prefixImages;
                    mediaEnd = state.mediaEnd;
                    mropePositionDelta = state.mropePositionDelta;
                }
            }
        }
        if (!precomputedEmbedding && !hasVisualPatch && batch == 1 &&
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
        // Keep unsharded / final TP4 prefill chunks <= 2048 tokens so targetMultiHidden
        // and non-multiple-of-8 chunks never exceed the prefill reservation after bs=1..4
        // CUDA graphs are cached, while routing the aligned prefix through SP4-TwoHalf.
        // When SSD persistent prefix cache is active, also align the penultimate text
        // boundary to an exact multiple of pageLen so every prompt persists cleanly.
        const bool persistSplitEligible = false;
        if (!autoWarmupRunning.load() && precomputedEmbedding == nullptr &&
            batch == 1 && (tp.AttnWidth() == 4 || persistSplitEligible) && attentionMask.dims.empty() &&
            inputIds.dataDevice == DataDevice::CPU && inputIds.dataType == DataType::FLOAT32 &&
            inputIds.cpuData != nullptr && inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
            (inputIds.dims[1] > 2048 || (persistSplitEligible && inputIds.dims[1] > 1)) &&
            positionIds.dataDevice == DataDevice::CPU && positionIds.dataType == DataType::FLOAT32 &&
            positionIds.cpuData != nullptr && positionIds.dims.size() == 2 &&
            positionIds.dims[1] == inputIds.dims[1]) {
            const int seqLen = inputIds.dims[1];
            int pastLen = 0;
            {
                std::lock_guard<std::mutex> guard(tp.forwardMutex);
        tp.FlushPendingDFlashFromHost();
                auto it = tp.caches.find(key);
                if (it != tp.caches.end() && it->second && !it->second->ranks.empty()) {
                    const auto &r0Cache = it->second->ownsRankZero ? it->second->ranks[0] : pastKeyValues;
                    if (this->kvCacheId >= 0 && this->kvCacheId < int(r0Cache.size()) &&
                        r0Cache[this->kvCacheId].first.dims.size() >= 2) {
                        pastLen = r0Cache[this->kvCacheId].first.dims[1];
                    }
                } else if (this->kvCacheId >= 0 && this->kvCacheId < int(pastKeyValues.size()) &&
                           pastKeyValues[this->kvCacheId].first.dims.size() >= 2) {
                    pastLen = pastKeyValues[this->kvCacheId].first.dims[1];
                }
            }
            const bool isFinalChunk = (generationConfig.input_token_length <= 0) ||
                                      (pastLen + seqLen >= generationConfig.input_token_length);
            int headLen = 0;
            if (persistSplitEligible && isFinalChunk) {
                const int pageLen = std::max(1, GetPageLen());
                const int alignedTotal = ((pastLen + seqLen - 1) / pageLen) * pageLen;
                if (alignedTotal > pastLen && alignedTotal < pastLen + seqLen) {
                    headLen = alignedTotal - pastLen;
                }
            } else if (tp.AttnWidth() == 4 && seqLen > 2048 && (isFinalChunk || (seqLen % 8) != 0)) {
                const int candidate = ((seqLen - 1) / 256) * 256;
                if (candidate >= 2048 && candidate < seqLen) {
                    headLen = candidate;
                }
            }
            if (headLen > 0 && headLen < seqLen) {
                    auto slice2d = [](const Data &src, int s, int e, Data &dst) {
                        const int rows = src.dims[0], cols = src.dims[1], w = e - s;
                        dst.FreeSpace();
                        dst.dataType = DataType::FLOAT32;
                        dst.UpdateUnitSize();
                        dst.Resize({rows, w});
                        dst.Allocate();
                        const float *in = reinterpret_cast<const float *>(src.cpuData);
                        float *out = reinterpret_cast<float *>(dst.cpuData);
                        for (int r = 0; r < rows; ++r) {
                            std::memcpy(out + size_t(r) * w, in + size_t(r) * cols + s, size_t(w) * sizeof(float));
                        }
                    };
                    Data headIds, headPos, tailIds, tailPos;
                    slice2d(inputIds, 0, headLen, headIds);
                    slice2d(positionIds, 0, headLen, headPos);
                    slice2d(inputIds, headLen, seqLen, tailIds);
                    slice2d(positionIds, headLen, seqLen, tailPos);
                    GenerationConfig headConfig = generationConfig;
                    headConfig.top_k = 1;
                    headConfig.temperature = 1.0f;
                    headConfig.output_logits = false;
                    if (headConfig.input_token_length <= pastLen + headLen) {
                        headConfig.input_token_length = pastLen + seqLen;
                    }
                    Qwen4VisualPatch headPatch, tailPatch;
                    if (hasVisualPatch) {
                        const int hdim = visualPatch->hiddenSize;
                        headPatch.hiddenSize = hdim;
                        tailPatch.hiddenSize = hdim;
                        for (size_t vi = 0; vi < visualPatch->tokenOffsets.size(); ++vi) {
                            const int off = visualPatch->tokenOffsets[vi];
                            const float *srcRow = visualPatch->visualFp32.data() + vi * size_t(hdim);
                            if (off < headLen) {
                                headPatch.tokenOffsets.push_back(off);
                                headPatch.visualFp32.insert(headPatch.visualFp32.end(), srcRow, srcRow + hdim);
                            } else {
                                tailPatch.tokenOffsets.push_back(off - headLen);
                                tailPatch.visualFp32.insert(tailPatch.visualFp32.end(), srcRow, srcRow + hdim);
                            }
                        }
                    }
                    ForwardThreadTp(1, headIds, attentionMask, headPos, pastKeyValues,
                                    headConfig, lastTokens, nullptr, nullptr,
                                    headPatch.tokenOffsets.empty() ? nullptr : &headPatch);
                    return ForwardThreadTp(1, tailIds, attentionMask, tailPos, pastKeyValues,
                                           generationConfig, lastTokens, logits, nullptr,
                                           tailPatch.tokenOffsets.empty() ? nullptr : &tailPatch);
            }
        }
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
        tp.pendingDraft.Resolve();
        tp.FlushPendingDFlashFromHost();
        // Prefix lookup also takes this mutex: publish the rank vector only
        // after its weights and workers are fully initialized.
        PrepareThreadTp();
        auto &entry = tp.caches[key];
        bool resetRequest = false;
        if (!entry) {
            // Fresh TP requests can reuse storage without reusing contents.
            // Host experts cannot enter a whole CUDA graph, but their KV and
            // pinned QSA buffers have the same reusable lifetime.
            const bool reuseMtpGraphs = Qwen4MtpDraftsPerStep() > 0 &&
                GetFastllmEnv().cudaGraph &&
                !autoWarmupRunning.load() && maxBatch == 1 &&
                !GetKVCacheInCPU() && !saveHistoryChat && !PrefixCacheEnabled() &&
                !hasMultimodalInput && generationConfig.IsSimpleGreedy() &&
                generationConfig.input_token_length >= indexerBudget &&
                std::all_of(tp.ranks.begin(), tp.ranks.begin() + tp.AttnWidth(),
                    [](const auto &rank) { return rank->servingCache != nullptr; });
            const bool reusable = !(kvMemConfig.enabled && maxBatch > 1) &&
                ((Qwen4MtpDraftsPerStep() == 0 && !tp.hasDFlash) || reuseMtpGraphs) &&
                batch == 1 && (GetFastllmEnv().cudaGraph || tp.hybrid.hostMoe) &&
                Qwen4TpDecodeFitsCapacityClass(generationConfig, indexerBudget) &&
                std::all_of(pastKeyValues.begin(), pastKeyValues.end(),
                            [](const std::pair<Data, Data> &kv) {
                                return kv.first.dims.empty() && kv.second.dims.empty();
                            });
            if (!reusable || tp.caches.size() > 1) {
                tp.ReleaseCache(nullptr, tp.idleCache);
            } else if (tp.idleCache && !tp.idleCache->startupReserved) {
                // Keep reuse within a capacity class. A much shorter request
                // must not pin a long-context KV allocation through its own
                // prefill, cancellation or admission of a concurrent request.
                for (int layer = 0; layer < block_cnt; ++layer) {
                    if (!IsLinearAttentionLayer(layer) && tp.ranks[0]->IsActiveFullAttentionLayer(layer) &&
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
                entry->reuseMtpGraphs = reusable && reuseMtpGraphs;
                entry->ranks.resize(tp.devices.size());
                for (size_t r = reusable ? 0 : 1; r < tp.devices.size(); ++r) {
                    entry->ranks[r].resize(block_cnt);
                }
            }
        }
        const bool allowMmMtp = Qwen4MmMtpEnabled() &&
            (Qwen4MtpDraftsPerStep() > 0 || tp.hasDFlash) && !kvMemConfig.enabled && !GetKVCacheInCPU();
        auto &caches = entry->ranks;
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
                if (r == 0 && pleDiskReader && inputIds.Count(0) > 1) {
                    std::scoped_lock lock(stateMutex, model.stateMutex);
                    auto it = requestStates.find(key);
                    if (it != requestStates.end() && !it->second.prefillHintTokens.empty()) {
                        auto &src = it->second;
                        auto &dst = model.requestStates[&cache.front().first];
                        dst.prefillHintTokens = std::move(src.prefillHintTokens);
                        dst.prefillHintChunkSize = src.prefillHintChunkSize;
                        dst.prefillHintCursor = src.prefillHintCursor;
                        dst.nextChunkPlePrefetch = std::move(src.nextChunkPlePrefetch);
                    }
                }
                if (entry->reuseMtpGraphs) {
                    model.requestStates[&cache.front().first].reusableGraphRequest = true;
                }
                if (r == 0) {
                    // M13-A: Transfer pending outer HintPrefillTokens + async SSD ticket into rank 0 state!
                    std::vector<int> hintToks;
                    int hintChunk = 0;
                    size_t hintCursor = 0;
                    DiskEmbeddingRowReader::Ticket hintTicket;
                    {
                        std::lock_guard<std::mutex> outerGuard(this->stateMutex);
                        auto itHint = this->requestStates.find(key);
                        if (itHint != this->requestStates.end() && !itHint->second.prefillHintTokens.empty()) {
                            hintToks = std::move(itHint->second.prefillHintTokens);
                            hintChunk = itHint->second.prefillHintChunkSize;
                            hintCursor = itHint->second.prefillHintCursor;
                            hintTicket = std::move(itHint->second.nextChunkPlePrefetch);
                        }
                    }
                    if (!hintToks.empty()) {
                        std::lock_guard<std::mutex> rGuard(model.stateMutex);
                        auto &rState = model.requestStates[&cache.front().first];
                        rState.prefillHintTokens = std::move(hintToks);
                        rState.prefillHintChunkSize = hintChunk;
                        rState.prefillHintCursor = hintCursor;
                        rState.nextChunkPlePrefetch = std::move(hintTicket);
                    }
                }
                if (hasMultimodalInput) {
                    auto &state = model.requestStates[&cache.front().first];
                    state.hasMultimodalInput = true;
                    if (!allowMmMtp) {
                        state.mtpDisabled = true;
                        state.mtpState.reset();
                    } else if (precomputedEmbedding || hasVisualPatch) {
                        state.mtpDisabled = false;
                    }
                    if (precomputedEmbedding || hasVisualPatch || mediaEnd > 0 || mropePositionDelta != 0.0f) {
                        if (!prefixImages.empty()) state.prefixImages = prefixImages;
                        if (mediaEnd > 0) state.mediaEnd = mediaEnd;
                        if (mropePositionDelta != 0.0f) state.mropePositionDelta = mropePositionDelta;
                    }
                }
                // Every rank runs the same proposal/acceptance state machine.
                // Global vocabulary sampling keeps rollback and collectives aligned.
                const bool useMtpPath = (Qwen4MtpDraftsPerStep() > 0 || tp.hasDFlash) &&
                    (!hasMultimodalInput || allowMmMtp);
                struct MmTlsGuard {
                    ~MmTlsGuard() {
                        g_qwen4MmPrecomputedEmbed = nullptr;
                        g_qwen4MmVisualPatch = nullptr;
                    }
                } mmTlsGuard;
                if (useMtpPath) {
                    g_qwen4MmPrecomputedEmbed = precomputedEmbedding ? &embedding : nullptr;
                }
                g_qwen4MmVisualPatch = hasVisualPatch ? visualPatch : nullptr;
                auto tokens =
                    useMtpPath
                        ? model.ForwardPrepared(batch, ids, mask, positions, cache, generationConfig,
                            lastTokens, r == 0 ? logits : nullptr, precomputedEmbedding ? &embedding : nullptr)
                        : model.ForwardTarget(batch, ids, mask, positions, cache, generationConfig,
                                              lastTokens, r == 0 ? logits : nullptr, nullptr,
                                              nullptr, nullptr, nullptr, !hasMultimodalInput || precomputedEmbedding || hasVisualPatch || inputIds.dims[1] > 1,
                                              !hasMultimodalInput, false, hostInputTokens.empty() ? nullptr : &hostInputTokens,
                                              false, precomputedEmbedding ? &embedding : nullptr);
                g_qwen4MmPrecomputedEmbed = nullptr;
                g_qwen4MmVisualPatch = nullptr;
                if (r == 0)
                    result = std::move(tokens);
            });
            if (std::any_of(tp.ranks.begin(), tp.ranks.begin() + tp.AttnWidth(),
                [](const auto &rank) { return bool(rank->stagedTpPrompt.snapshot); })) {
                std::vector<Qwen4ExpModel *> models;
                for (int ri = 0; ri < tp.AttnWidth(); ++ri) models.push_back(tp.ranks[ri].get());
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
                if (!linear && !tp.ranks[0]->IsActiveFullAttentionLayer(layer)) continue;
                Qwen4BorrowCudaTensor(caches[0][layer].first, pastKeyValues[layer].first, linear,
                                      false);
                Qwen4BorrowCudaTensor(caches[0][layer].second, pastKeyValues[layer].second, linear,
                                      false);
            }
        }
        entry->startupReserved = true;
        for (size_t rank = 0; rank < size_t(tp.AttnWidth()); ++rank) {
            const Data *localKey =
                rank == 0 && !entry->ownsRankZero ? key : &caches[rank].front().first;
            const auto state = tp.ranks[rank]->requestStates.find(localKey);
            if (state == tp.ranks[rank]->requestStates.end() || !state->second.servingCache) {
                entry->startupReserved = false;
            }
        }
        if (hasMultimodalInput) {
            const Data *rank0Key = !entry->ownsRankZero ? key : &caches[0].front().first;
            auto it0 = tp.ranks[0]->requestStates.find(rank0Key);
            if (it0 != tp.ranks[0]->requestStates.end()) {
                if (it0->second.scalarMediaDecode) {
                    std::lock_guard<std::mutex> lock(stateMutex);
                    requestStates[key].scalarMediaDecode = true;
                }
            }
        }
        return result;
#else
        return {};
#endif
    }

    void Qwen4ExpModel::RemoveThreadTpRequest(const Data *key, bool completed) {
        if (!threadTpState)
            return;
        ThreadTpState &tp = *threadTpState;
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
#ifdef USE_CUDA
        tp.pendingDraft.Resolve();
#endif
        tp.FlushPendingDFlashFromHost();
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
        // Admission of another request takes priority over an idle graph.
        // Retaining a completed long-context slot during a peer's prefill
        // would otherwise pin its large KV and graph allocations unnecessarily.
        bool reusable = completed && tp.caches.size() == 1 &&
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
