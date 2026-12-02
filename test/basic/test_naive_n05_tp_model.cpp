#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/cudaworkspace.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "models/naive_n05_flash.h"
#include "pd.h"
#include "fastkv/host_cache.h"
#include "../../src/models/naive_n05_tp.h"
#include "../../src/models/naive_n05_parallel.h"
#include "models/speculative_sampling.h"
#include "models/mimo_tool_grammar.h"
#include "utils/utils.h"
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
#include <atomic>
#include <dlfcn.h>
static std::atomic<int> verifyGraphLaunches{0}, verifyGraphCaptures{0};
static std::atomic<int> directAllocations{0}, pipelineGraphLaunches{0};
static std::mutex pipelineGraphMutex;
static std::set<void *> pipelineGraphs;
static bool failPipelineCompose = false, failSelectionCompose = false;
static bool failPeerAccess = false;
extern "C" bool FastllmCudaPeerAccessInit(const std::vector<int> &devices) {
    if (failPeerAccess) return false;
    static auto fn = (bool (*)(const std::vector<int> &))dlsym(RTLD_NEXT, "FastllmCudaPeerAccessInit");
    return fn(devices);
}

struct SamplingGraphInput {
    float *logits = nullptr; int rows = 0, vocab = 0;
    uint64_t *seeds = nullptr, *offsets = nullptr; int *tokens = nullptr;
};
struct PipelineSnapshot {
    std::vector<float> logits;
    std::vector<uint64_t> seeds, offsets;
    std::vector<int> tokens;
};
static thread_local SamplingGraphInput pendingSampling;
static std::map<void *, SamplingGraphInput> samplingGraphs;
static std::atomic<bool> inspectPipelineLogits{false};
static std::vector<PipelineSnapshot> pipelineLogits;
extern "C" bool FastllmCudaTopKTopPSamplingWithWorkspace(float *logits, float *probs,
        float *temperatures, int *topKs, float *topPs, int *penaltyIds, float *penaltyFactors,
        int penaltyTokens, int *output, float *floatOutput, int rows, int vocab,
        uint64_t *seeds, uint64_t *offsets, void *scratch, size_t scratchBytes) {
    pendingSampling = {logits, rows, vocab, seeds, offsets, output};
    static auto fn = (bool (*)(float *, float *, float *, int *, float *, int *, float *, int,
        int *, float *, int, int, uint64_t *, uint64_t *, void *, size_t))dlsym(RTLD_NEXT, "FastllmCudaTopKTopPSamplingWithWorkspace");
    return fn(logits, probs, temperatures, topKs, topPs, penaltyIds, penaltyFactors,
        penaltyTokens, output, floatOutput, rows, vocab, seeds, offsets, scratch, scratchBytes);
}
extern "C" bool FastllmCudaGraphCompose(const void *const *children, int count, void **graph, void **exec) {
    if ((count == 3 && failPipelineCompose) || (count == 2 && failSelectionCompose)) {
        // Leave a CUDA last-error like a rejected optional graph. No work is submitted.
        cudaLaunchKernel(nullptr, dim3(1), dim3(1), nullptr, 0, cudaStreamPerThread);
        *graph = nullptr; *exec = nullptr; return false;
    }
    static auto fn = (bool (*)(const void *const *, int, void **, void **))
        dlsym(RTLD_NEXT, "FastllmCudaGraphCompose");
    const bool ok = fn(children, count, graph, exec);
    if (ok && count == 3) { std::lock_guard<std::mutex> guard(pipelineGraphMutex); pipelineGraphs.insert(*exec); }
    return ok;
}
static std::atomic<int> verifyIndexerBroadcasts{0};
extern "C" void FastllmNcclBroadcast(void *data, int count, int type, int root, int device) {
    if (type == fastllm::INT32) ++verifyIndexerBroadcasts;
    static auto fn = (void (*)(void *, int, int, int, int))dlsym(RTLD_NEXT, "FastllmNcclBroadcast");
    fn(data, count, type, root, device);
}
static std::mutex draftPrefixAllocationMutex;
static std::set<void *> draftPrefixAllocations;
static std::atomic<bool> inspectDraftPrefixAllocations{false};
extern "C" void FastllmCudaFree(void *pointer) {
    if (inspectDraftPrefixAllocations) {
        std::lock_guard<std::mutex> guard(draftPrefixAllocationMutex);
        draftPrefixAllocations.erase(pointer);
    }
    static auto fn = (void (*)(void *))dlsym(RTLD_NEXT, "FastllmCudaFree");
    fn(pointer);
}
extern "C" void *FastllmCudaDirectMalloc(size_t bytes) {
    ++directAllocations;
    static auto fn = (void *(*)(size_t))dlsym(RTLD_NEXT, "FastllmCudaDirectMalloc");
    return fn(bytes);
}
static bool inspectGpuSampling = false;
static std::mutex sampledGpuMutex;
static std::map<int, std::vector<float>> sampledGpuLogitsByDevice;
static std::atomic<int> gpuSamplingCalls{0};
extern "C" bool FastllmCudaTopKFirstSampling(float *logits, float *temperatures,
        int *topKs, float *topPs, int *output, int batch, int vocab) {
    ++gpuSamplingCalls;
    if (inspectGpuSampling) {
        std::lock_guard<std::mutex> guard(sampledGpuMutex);
        auto &values = sampledGpuLogitsByDevice[FastllmCudaGetDevice()];
        values.resize((size_t)batch * vocab);
        auto error = cudaMemcpy(values.data(), logits,
            values.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
    static auto fn = (bool (*)(float *, float *, int *, float *, int *, int, int))
        dlsym(RTLD_NEXT, "FastllmCudaTopKFirstSampling");
    return fn(logits, temperatures, topKs, topPs, output, batch, vocab);
}
static bool forceUnboundDraftAttention = false;
bool FastllmCudaNaiveBatchDraftAttention(const fastllm::Data &query,
        const std::vector<FastllmNaiveDraftRow> &requests, int heads, int kvHeads,
        int dim, int window, fastllm::Data &scores, fastllm::Data &output, const fastllm::Data *cacheBindings) {
    // A refusal on just the second TP rank must keep the whole group eager.
    if (forceUnboundDraftAttention && FastllmCudaGetDevice() == 1) return false;
    static auto fn = (bool (*)(const fastllm::Data &, const std::vector<FastllmNaiveDraftRow> &,
        int, int, int, int, fastllm::Data &, fastllm::Data &, const fastllm::Data *))
        dlsym(RTLD_NEXT, "_Z35FastllmCudaNaiveBatchDraftAttentionRKN7fastllm4DataERKSt6vectorI20FastllmNaiveDraftRowSaIS4_EEiiiiRS0_S9_PS1_");
    return fn(query, requests, heads, kvHeads, dim, window, scores, output, cacheBindings);
}
static std::atomic<int> batchedRejectionCalls{0};
static bool inspectDPRejection = false;
static std::mutex rejectionMutex;
static std::set<int> rejectionDevices;
extern "C" bool FastllmCudaMtpRejectionSamplingTopKFirst(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs,
        const int *draftTokenIds, int *output, int *acceptedDraftTokens,
        int batch, int draftTokens, int vocabSize) {
    if (batch > 1) ++batchedRejectionCalls;
    if (inspectDPRejection) {
        std::vector<float> q((size_t)batch * draftTokens * vocabSize);
        auto error = cudaMemcpy(q.data(), proposalProbs, q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        for (int row = 0; row < batch * draftTokens; ++row) {
            double sum = 0;
            for (int token = 0; token < vocabSize; ++token) {
                const float x = q[(size_t)row * vocabSize + token];
                if (!std::isfinite(x) || x < 0) throw std::runtime_error("Invalid distributed proposal probability");
                sum += x;
            }
            if (std::abs(sum - 1) > 1e-4 || q[(size_t)row * vocabSize + draftTokenIds[row]] <= 0)
                throw std::runtime_error("Distributed proposal distribution/token mismatch");
        }
        std::lock_guard<std::mutex> guard(rejectionMutex);
        rejectionDevices.insert(FastllmCudaGetDevice());
    }
    // Tiny top-p has support only at the maximum (possibly tied). Compare
    // against the actual target rows, not an unrelated stochastic trajectory.
    std::vector<float> target;
    if (inspectDPRejection && topPs[0] <= 1e-5f) {
        target.resize((size_t)batch * (draftTokens + 1) * vocabSize);
        auto error = cudaMemcpy(target.data(), logits, target.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
    static auto fn = reinterpret_cast<decltype(&FastllmCudaMtpRejectionSamplingTopKFirst)>(
        dlsym(RTLD_NEXT, "FastllmCudaMtpRejectionSamplingTopKFirst"));
    const bool ok = fn(logits, proposalProbs, temperatures, topKs, topPs, draftTokenIds,
              output, acceptedDraftTokens, batch, draftTokens, vocabSize);
    if (ok && !target.empty()) for (int b = 0; b < batch; ++b)
        for (int j = 0; j <= acceptedDraftTokens[b]; ++j) {
            const size_t row = (size_t)b * (draftTokens + 1) + j;
            const float *values = target.data() + row * vocabSize;
            const int token = output[row];
            if (*std::max_element(values, values + vocabSize) - values[token] > 1e-5f)
                throw std::runtime_error("Distributed rejection output violates target support");
        }
    return ok;
}
extern "C" bool FastllmCudaMtpRejectionSamplingWithConsumer(float *logits, float *proposalProbs,
        const float *temperatures, const int *topKs, const float *topPs,
        const int *draftTokenIds, int *output, int *acceptedDraftTokens,
        int batch, int draftTokens, int vocabSize,
        void (*enqueue)(const int *, void *), void *context) {
    if (batch > 1) ++batchedRejectionCalls;
    if (inspectDPRejection) {
        std::vector<float> q((size_t)batch * draftTokens * vocabSize);
        auto error = cudaMemcpy(q.data(), proposalProbs, q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        for (int row = 0; row < batch * draftTokens; ++row) {
            double sum = 0;
            for (int token = 0; token < vocabSize; ++token) {
                const float x = q[(size_t)row * vocabSize + token];
                if (!std::isfinite(x) || x < 0) throw std::runtime_error("Invalid distributed proposal probability");
                sum += x;
            }
            if (std::abs(sum - 1) > 1e-4 || q[(size_t)row * vocabSize + draftTokenIds[row]] <= 0)
                throw std::runtime_error("Distributed proposal distribution/token mismatch");
        }
        std::lock_guard<std::mutex> guard(rejectionMutex);
        rejectionDevices.insert(FastllmCudaGetDevice());
    }
    // Tiny top-p has support only at the maximum (possibly tied). Compare
    // against the actual target rows, not an unrelated stochastic trajectory.
    std::vector<float> target;
    if (inspectDPRejection && topPs[0] <= 1e-5f) {
        target.resize((size_t)batch * (draftTokens + 1) * vocabSize);
        auto error = cudaMemcpy(target.data(), logits, target.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
    static auto fn = (bool (*)(float *, float *, const float *, const int *, const float *,
        const int *, int *, int *, int, int, int, void (*)(const int *, void *), void *))
        dlsym(RTLD_NEXT, "FastllmCudaMtpRejectionSamplingWithConsumer");
    const bool ok = fn(logits, proposalProbs, temperatures, topKs, topPs, draftTokenIds,
              output, acceptedDraftTokens, batch, draftTokens, vocabSize, enqueue, context);
    if (ok && !target.empty()) for (int b = 0; b < batch; ++b)
        for (int j = 0; j <= acceptedDraftTokens[b]; ++j) {
            const size_t row = (size_t)b * (draftTokens + 1) + j;
            const float *values = target.data() + row * vocabSize;
            const int token = output[row];
            if (*std::max_element(values, values + vocabSize) - values[token] > 1e-5f)
                throw std::runtime_error("Distributed rejection output violates target support");
        }
    return ok;
}
static bool failVerifyBegin = false, failVerifyInstantiate = false, expectVerifyGraph = true;
static int failGraphDevice = 3;
extern "C" bool FastllmCudaGraphLaunch(void *exec) {
    ++verifyGraphLaunches;
    { std::lock_guard<std::mutex> guard(pipelineGraphMutex); if (pipelineGraphs.count(exec)) ++pipelineGraphLaunches; }
    static auto fn = (bool (*)(void *))dlsym(RTLD_NEXT, "FastllmCudaGraphLaunch");
    if (inspectPipelineLogits) {
        SamplingGraphInput input;
        { std::lock_guard<std::mutex> guard(pipelineGraphMutex);
          auto found = samplingGraphs.find(exec); if (found != samplingGraphs.end()) input = found->second; }
        if (input.logits) {
            PipelineSnapshot snapshot;
            snapshot.logits.resize((size_t)input.rows * input.vocab);
            snapshot.seeds.resize(input.rows); snapshot.offsets.resize(input.rows); snapshot.tokens.resize(input.rows);
            auto copy = [&](void *dst, const void *src, size_t bytes) {
                auto err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread);
                if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
            };
            copy(snapshot.logits.data(), input.logits, snapshot.logits.size() * sizeof(float));
            copy(snapshot.seeds.data(), input.seeds, input.rows * sizeof(uint64_t));
            copy(snapshot.offsets.data(), input.offsets, input.rows * sizeof(uint64_t));
            const bool ok = fn(exec);
            copy(snapshot.tokens.data(), input.tokens, input.rows * sizeof(int));
            auto err = cudaStreamSynchronize(cudaStreamPerThread);
            if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
            pipelineLogits.push_back(std::move(snapshot));
            return ok;
        }
    }
    return fn(exec);
}
extern "C" bool FastllmCudaGraphBeginCapture() {
    ++verifyGraphCaptures;
    pendingSampling = {};
    int device = 0;
    cudaGetDevice(&device);
    if (failVerifyBegin && device == failGraphDevice)
        return false;
    static auto fn = (bool (*)())dlsym(RTLD_NEXT, "FastllmCudaGraphBeginCapture");
    return fn();
}
extern "C" bool FastllmCudaGraphInstantiate(void *graph, void **exec) {
    int device = 0;
    cudaGetDevice(&device);
    if (failVerifyInstantiate && device == failGraphDevice) {
        *exec = nullptr;
        return false;
    }
    static auto fn = (bool (*)(void *, void **))dlsym(RTLD_NEXT, "FastllmCudaGraphInstantiate");
    const bool ok = fn(graph, exec);
    if (ok && pendingSampling.logits) {
        std::lock_guard<std::mutex> guard(pipelineGraphMutex); samplingGraphs[*exec] = pendingSampling;
    }
    return ok;
}
#endif
using namespace fastllm;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
namespace fastllm {
struct NaiveN05PrefixCacheTestAccess {
    static int RetainedRows(NaiveN05FlashModel &model,
            std::vector<std::pair<Data *, Data *>> &kv,
            const std::vector<GenerationConfig> &configs, const std::vector<int> &lengths) {
        NaiveN05FlashModel::TargetBatch batch{kv, configs, lengths, model.block_cnt};
        model.ReorderTensorParallelServingCache(&batch);
        auto retained = model.ReusableTensorParallelServingRows(&batch, false);
        return std::count(retained.begin(), retained.end(), 1);
    }
};
}
#endif
namespace fastllm {
struct NaiveN05GraphTestAccess {
    static void CheckIndependentPDReservation(NaiveN05FlashModel &model, int device, void *expectedKV) {
        // Verification can own historyMutex for the whole next-graph submission.
        // A warm PD receive must still acquire storage on its target rank.
        std::unique_lock<std::mutex> verification(model.historyMutex);
        auto receive = std::async(std::launch::async, [&] {
            FastllmCudaSetDevice(device);
            return model.ReservePDDraft(16, device, false);
        });
        const bool independent = receive.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        verification.unlock();
        auto context = receive.get();
        if (!independent || context->committed != 16 || context->kv.empty() ||
            context->kv.front().first.cudaData != expectedKV)
            throw std::runtime_error("PD reservation blocked on verification or lost its warm rank-local KV");
        model.RecycleDraftContext(std::move(context));
    }
    static std::pair<int, bool> SwaLayout(const NaiveN05FlashModel &model) {
        return {model.window, model.tpSwaRingCache};
    }
    static void SamplingIdentity(NaiveN05FlashModel &model, const Data *root, uint64_t identity) {
        std::lock_guard<std::mutex> guard(model.tpRequestMutex);
        model.tpSamplingRequestIds[root] = identity;
    }
    static void CheckPreparedVerification(const NaiveN05FlashModel &model, int requests) {
        for (int count = 1; count <= requests; ++count)
            if (!model.HasVerificationGraph(count, 8))
                throw std::runtime_error("startup omitted verification batch " + std::to_string(count));
        for (const auto &state : model.tpBatchVerifyGraphs)
            if (!state->captured || state->disabled)
                throw std::runtime_error("startup left a supported verification shape uncaptured");
    }
    static bool UsedExactDraftRows(const NaiveN05FlashModel &model) {
        return model.tpBatchVerifyState && model.tpBatchVerifyState->sequenceRows == std::vector<int>{2};
    }
    static void SetDraftDevices(NaiveN05FlashModel &model, int ranks) {
        model.tpDevices.resize(ranks);
        std::iota(model.tpDevices.begin(), model.tpDevices.end(), 0);
    }
    static void CheckPrefillIndexSlots(const NaiveN05FlashModel &model) {
        for (const auto &rank : model.attentionParallel->ranks) {
            for (const auto &slot : rank.workspace.sequences) {
                if (slot->indices.cudaData || slot->indexQ.cudaData || slot->indexWeights.cudaData)
                    throw std::runtime_error("DP prefill retained Indexer storage per sequence slot");
            }
        }
    }
    static int &SamplingCapacity(NaiveN05FlashModel &model) { return model.attentionParallel->samplingCapacity; }
    static void InvalidateAll(NaiveN05FlashModel &model) { model.InvalidateTensorParallelCache(); }
    static bool HasDPServingPlan(NaiveN05FlashModel &model) {
        const auto &dp = *model.attentionParallel;
        return dp.servingPlan.valid && !dp.servingPlan.graph.expired();
    }
    static void InitDPCache(NaiveN05FlashModel &model,
            const std::vector<std::pair<Data *, Data *>> &roots, int group) {
        model.InitAttentionParallelCache(roots, group);
    }
    static bool SwaRing(const NaiveN05FlashModel &model) { return model.tpSwaRingCache; }
    static void CheckDPBindings(NaiveN05FlashModel &model, const Data &ids,
            const NaiveN05FlashModel::TargetBatch &batch, int mutation) {
        auto &state = model.tpDecodeState;
        if (!state || !state->captured) throw std::runtime_error("DP binding test needs a captured graph");
        NaiveN05FlashModel::LogitsSelection selection;
        std::vector<std::pair<Data, Data>> unused;
        std::vector<int *> lengths;
        const bool hidden = state->collectHidden;
        auto prepare = [&] { return model.PrepareTensorParallelDecode(ids, unused, false,
            selection, lengths, &batch, hidden); };
        const size_t slots = size_t(batch.Size()) * model.block_cnt * model.tpDevices.size() * 2;
        if (!prepare() || lengths.size() != slots + size_t(batch.Size()) * model.block_cnt * 2)
            throw std::runtime_error("DP did not use the in-place Graph binding check");
        if (!mutation) return;
        Data &local = *batch.Key(0, 1).multiDeviceDatas.begin()->second;
        struct Restore {
            Data &data; void *pointer; bool packed;
            ~Restore() { data.cudaData = pointer; data.kvCacheFp8Indexer = packed; }
        } restore{local, local.cudaData, local.kvCacheFp8Indexer};
        if (mutation == 1) local.cudaData = (char *)local.cudaData + 16;
        else if (mutation == 2) local.kvCacheFp8Indexer = !local.kvCacheFp8Indexer;
        else --state->ncclGeneration;
        // Eligibility may prepare a replacement, but must never replay the
        // captured addresses/layout or an obsolete collective generation.
        prepare();
        if (state->captured) throw std::runtime_error("DP replay accepted changed Graph bindings");
    }

    static void EvictGpuPrefixes(NaiveN05FlashModel &model) {
        {
            std::lock_guard<std::mutex> lock(model.historyMutex);
            model.prefixHistory.clear();
            ++model.prefixPool->historyVersion;
        }
        for (auto &rank : model.tpPagedCaches) for (auto &pool : rank) if (pool) {
            std::vector<int> recycled;
            const int count = pool->FreePageCount();
            for (int i = 0; i < count; ++i) recycled.push_back(pool->GetUnusedPageIndex(true));
            pool->ReleasePageIndices(recycled);
        }
    }
    static auto &PrefixHistory(NaiveN05FlashModel &model) { return model.prefixHistory; }
    static void CheckFP4Pools(const NaiveN05FlashModel &model) {
        if (model.tpPagedCaches.size() != model.tpDevices.size())
            throw std::runtime_error("missing FP4 GPU page pools");
        for (size_t rank = 0; rank < model.tpDevices.size(); ++rank)
            for (int layer = 0; layer < model.block_cnt; ++layer) if (!model.slidingLayers[layer]) {
                for (int part = 0; part < 2; ++part) {
                    const auto &pool = *model.tpPagedCaches[rank].at(2 * layer + part);
                    if (pool.dataType != FP4_E2M1 || pool.GetBytes() != pool.Count(0) / 16 * 9)
                        throw std::runtime_error("incorrect physical FP4 page layout");
                }
                if (model.IndexerStorage(layer, rank).dataType != FP8_E4M3)
                    throw std::runtime_error("incorrect physical FP8 Indexer layout");
            }
    }
    static auto &DraftPrefixPool(NaiveN05FlashModel &model) { return model.prefixPool; }
    static void CheckHeadReturn(const NaiveN05FlashModel &model, const Data &output, bool deviceInput) {
        const bool borrowed = deviceInput && !model.tpDevices.empty() && FastllmCudaPeerAccessInit(model.tpDevices);
        if (output.isFake != borrowed || (borrowed && output.cudaData != model.tpDraftHeadOutput.cudaData))
            throw std::runtime_error("head return lost its borrowed/owned storage contract");
    }
    static void CheckDraftWarmup(NaiveN05FlashModel &model) {
        const char *warmup = std::getenv("FASTLLM_CUDA_SERVING_WARMUP");
        if (!warmup || std::string(warmup) != "1" || !model.draftTP) return;
        const int vocab = model.weight["lm_head.weight"].dims.front();
        const size_t bytes = size_t(model.maxBatch) * (model.draftTokens + 1) * vocab * sizeof(float);
        if (model.tpSamplingLogits.GetBytes() != bytes)
            throw std::runtime_error("draft warmup sized verification logits for the training block");
        if (model.tpBatchVerifyStorage) for (const auto &rank : model.tpBatchVerifyStorage->ranks) {
            const size_t slots = size_t(model.block_cnt) * model.maxBatch * (model.HasSeparateIndexer() ? 8 : 4);
            if (rank->storage->hostCache.size() < slots || rank->storage->cacheTable.GetBytes() < slots * sizeof(void *))
                throw std::runtime_error("draft warmup undersized the verification cache binding table");
            const auto &scratch = rank->storage->buffers.decode;
            // Warmup ends on a small view of storage shared by a prepared
            // graph family, whose request limit may be lower than maxBatch.
            size_t graphRows = 0;
            for (const auto &state : model.tpBatchVerifyGraphs) {
                if (state->disabled || !state->warmed) continue;
                for (const auto &member : state->ranks)
                    if (member->storage == rank->storage)
                        graphRows = std::max(graphRows, size_t(state->rows));
            }
            const size_t rows = graphRows ? graphRows :
                size_t(model.maxBatch) * (model.draftTokens + 1);
            if (!scratch.indexQuery.cudaData || !scratch.indexScale.cudaData || !scratch.topk.cudaData ||
                scratch.indexQuery.expansionSize < rows * 16 * 128 ||
                scratch.indexScale.expansionSize < rows * 16 || scratch.topk.dims.empty())
                throw std::runtime_error("draft warmup omitted verification Indexer scratch");
        }
    }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    static void WatchDraftPrefix(NaiveN05FlashModel &model, const std::vector<std::pair<Data, Data>> &kv) {
        if (!inspectDraftPrefixAllocations) return;
        std::lock_guard<std::mutex> historyGuard(model.historyMutex);
        auto it = model.draftContexts.find(&kv);
        if (it != model.draftContexts.end() && it->second && it->second->prefixHidden.cudaData && !it->second->prefixHidden.isFake) {
            std::lock_guard<std::mutex> guard(draftPrefixAllocationMutex);
            draftPrefixAllocations.insert(it->second->prefixHidden.cudaData);
        }
    }
#endif
    static void CheckRejectedVerificationReuse(NaiveN05FlashModel &model,
            const Data &ids, const NaiveN05FlashModel::TargetBatch &batch) {
        auto saved = model.tpDecodeState;
        model.tpDecodeState = std::make_shared<NaiveN05FlashModel::TPDecodeState>();
        auto &embedding = *model.weight["model.embed_tokens.weight"].multiDeviceDatas.at(model.tpDevices.front());
        const auto type = embedding.dataType;
        struct Restore {
            NaiveN05FlashModel &model; std::shared_ptr<NaiveN05FlashModel::TPDecodeState> saved;
            Data &embedding; DataType type;
            ~Restore() { embedding.dataType = type; model.tpDecodeState = std::move(saved); }
        } restore{model, saved, embedding, type};
        std::vector<std::pair<Data, Data>> unused;
        std::vector<int *> lengths;
        NaiveN05FlashModel::LogitsSelection selection;
        selection.cudaLogits = true;
        // Reject after cache metadata is populated, before any rank is made.
        embedding.dataType = FLOAT32;
        if (model.PrepareTensorParallelDecode(ids, unused, true, selection, lengths, &batch, false) ||
            !model.tpDecodeState->dynamicCache || !model.tpDecodeState->disabled ||
            !model.tpDecodeState->ranks.empty())
            throw std::runtime_error("verification rejection fixture did not reach partial state");
        embedding.dataType = type;
        for (int repeat = 0; repeat < 3; ++repeat)
            if (model.PrepareTensorParallelDecode(ids, unused, true, selection, lengths, &batch, false) ||
                !lengths.empty())
                throw std::runtime_error("rejected verification graph did not retain eager fallback");
    }
    static void CheckSharedVerificationWorkspace(const NaiveN05FlashModel &model, int ranks) {
        // Acceptance tails and request churn must not consume one Lt lease
        // per graph: the bounded pool is shared with concurrent owners.
        for (int rank = 0; rank < ranks; ++rank) {
            void *lease = nullptr;
            for (const auto &state : model.tpBatchVerifyGraphs) {
                if (state->disabled) {
                    if (!state->reservedPointers.empty())
                        throw std::runtime_error("failed verification capture retained pool pins");
                    for (const auto &part : state->ranks)
                        if (part->graph || part->exec)
                            throw std::runtime_error("failed verification capture retained graph resources");
                }
                if (rank >= (int)state->ranks.size()) continue;
                if (state->dynamicCache && model.tpBatchVerifyStorage &&
                    state->ranks[rank]->storage != model.tpBatchVerifyStorage->ranks[rank]->storage)
                    throw std::runtime_error("verification shapes duplicated their activation workspace");
                void *current = state->ranks[rank]->storage->linearGraphWorkspace.get();
                if (current && lease && current != lease)
                    throw std::runtime_error("verification shapes duplicated their Lt lease");
                if (current) lease = current;
            }
        }
    }
};
}
// Cross-algorithm BF16 logits can differ because GEMM and single-row GEMV
// use different FP32 reduction orders. Keep the existing model-smoke relative
// error/cosine limits, and bound isolated outliers too. Metadata and same-path
// rollback/replay comparisons below remain exact.
struct LogitError {
    double relative = 0, cosine = 1, maximum = 0, scale = 0;
    bool acceptable = true;
};
static LogitError CompareLogits(const float *actual, const float *expected, size_t count) {
    LogitError result;
    double error = 0, aa = 0, bb = 0, ab = 0;
    for (size_t i = 0; i < count; ++i) {
        double a = actual[i], b = expected[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            result.acceptable = false;
            return result;
        }
        error += (a - b) * (a - b);
        aa += a * a; bb += b * b; ab += a * b;
        result.maximum = std::max(result.maximum, std::abs(a - b));
        result.scale = std::max(result.scale, std::abs(b));
    }
    result.relative = std::sqrt(error / std::max(bb, 1e-30));
    result.cosine = aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : (aa == bb ? 1 : 0);
    result.acceptable = count > 0 && result.relative <= .02 && result.cosine >= .999 &&
                        result.maximum <= 1e-6 + .02 * result.scale;
    return result;
}
static double largestLogitRelative = 0, largestLogitAbsolute = 0;
static void RequireCloseLogits(const float *actual, const std::vector<float> &expected,
                               const std::string &context) {
    auto error = CompareLogits(actual, expected.data(), expected.size());
    largestLogitRelative = std::max(largestLogitRelative, error.relative);
    largestLogitAbsolute = std::max(largestLogitAbsolute, error.maximum);
    if (!error.acceptable) {
        std::cerr << context << " relative_rmse=" << error.relative
                  << " cosine=" << error.cosine << " max_abs=" << error.maximum
                  << " reference_max=" << error.scale << std::endl;
        throw std::runtime_error(context);
    }
}
static void CheckLogitComparison() {
    const float reference[] = {1, -2, 3, -4};
    float actual[] = {1.001f, -2.002f, 3.003f, -4.004f};
    if (!CompareLogits(actual, reference, 4).acceptable)
        throw std::runtime_error("small BF16 error rejected");
    actual[0] = 2;
    if (CompareLogits(actual, reference, 4).acceptable)
        throw std::runtime_error("large logit error accepted");
    actual[0] = std::numeric_limits<float>::quiet_NaN();
    if (CompareLogits(actual, reference, 4).acceptable)
        throw std::runtime_error("non-finite logit accepted");
}
// Shared deterministic draft weights; existing target embeddings stay untouched.
static void AddDraftTestWeights(WeightMap &weight, int layers, int kvHeads, int vocab, bool merged,
                                int hidden = 256, int head = 32, int intermediate = 512,
                                const std::set<std::string> &contextWeights = {}) {
    unsigned seed = 17;
    auto add = [&](const std::string &name, std::vector<int> dims, bool norm = false) {
        weight.AddEmptyWeight(name, dims, norm ? FLOAT32 : BFLOAT16);
        Data &w = weight[name];
        w.Allocate();
        for (int i = 0; i < w.Count(0); ++i) {
            seed = seed * 1664525u + 1013904223u;
            float value = norm ? 1.f : .04f * ((int)(seed >> 16) - 32768) / 32768.f;
            if (norm)
                ((float *)w.cpuData)[i] = value;
            else
                ((uint16_t *)w.cpuData)[i] = Float32ToBFloat16RNEBits(value);
        }
    };
    if (!weight.weight.count("model.embed_tokens.weight"))
        add("model.embed_tokens.weight", {256, hidden});
    add("dspark.mask_embedding", {hidden});
    add("dspark.norm.weight", {hidden}, true);
    add("dspark.markov_head.markov_w1.weight", {vocab, hidden});
    add("dspark.markov_head.markov_w2.weight", {vocab, hidden});
    add("dspark.fc.weight", {hidden, 2 * hidden});
    add("dspark.hidden_norm.weight", {hidden}, true);
    for (int i = 0; i < layers; ++i) {
        std::string p = "dspark.layers." + std::to_string(i) + ".";
        add(p + "input_layernorm.weight", {hidden}, true);
        add(p + "post_attention_layernorm.weight", {hidden}, true);
        for (const char *n : {"q", "k", "v"})
            add(p + "self_attn." + n + "_proj.weight", {n[0] == 'q' ? hidden : kvHeads * head, hidden});
        add(p + "self_attn.o_proj.weight", {hidden, hidden});
        add(p + "self_attn.q_norm.weight", {head}, true);
        add(p + "self_attn.k_norm.weight", {head}, true);
        add(p + "mlp.gate_proj.weight", {intermediate, hidden});
        add(p + "mlp.up_proj.weight", {intermediate, hidden});
        add(p + "mlp.down_proj.weight", {hidden, intermediate});
    }
    if (!contextWeights.empty()) {
        for (auto it = weight.weight.begin(); it != weight.weight.end();) {
            if (it->first.rfind("dspark.", 0) == 0 && !contextWeights.count(it->first.substr(7)))
                it = weight.weight.erase(it);
            else ++it;
        }
    }
    if (merged) for (int i = 0; i < layers; ++i) {
        const std::string p = "dspark.layers." + std::to_string(i) + ".";
        auto merge = [&](std::vector<std::string> names, std::string out) {
            int rows = 0;
            for (auto &name : names) rows += weight[p + name].dims[0];
            Data &w = weight[p + out];
            w.dataType = BFLOAT16; w.isModelWeight = true; w.Resize({rows, hidden}); w.Allocate();
            size_t offset = 0;
            for (auto &name : names) {
                Data &part = weight[p + name];
                memcpy(w.cpuData + offset, part.cpuData, part.GetBytes());
                offset += part.GetBytes();
                weight.weight.erase(p + name);
            }
        };
        if (!contextWeights.empty()) {
            merge({"self_attn.k_proj.weight", "self_attn.v_proj.weight"}, "self_attn.mergekv.weight");
            continue;
        }
        merge({"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}, "self_attn.mergeqkv.weight");
        merge({"mlp.gate_proj.weight", "mlp.up_proj.weight"}, "mlp.gateup_proj.weight");
    }
}
// The router is sensitive to GEMM shape: tiny FP32 changes can alter top-k.
// Compare owner-local routing with the previous world-shard arithmetic,
// including empty owners, one-row owners, gaps and non-divisible shard sizes.
struct LocalRouterFixture : NaiveN05FlashModel {
    using NaiveN05FlashModel::RunLocalPrefillRouter;
};
static void VerifyLocalPrefillRouter() {
    constexpr int width = 4096, experts = 256;
    std::mt19937 rng(719);
    std::uniform_real_distribution<float> distribution(-.1f, .1f);
    std::vector<float> weights(width * experts);
    for (float &value : weights) value = distribution(rng);
    Data weight(FLOAT32, {experts, width}, weights);
    weight.ToDevice(CUDA, {0});
    int checks = 0;
    for (auto shape : {std::pair<int, int>{65, 4}, {67, 8}, {513, 4}, {1539, 4}, {6144, 4}}) {
        const int count = shape.first, ranks = shape.second;
        std::vector<float> values(size_t(count) * width), reference(size_t(count) * experts);
        for (float &value : values) value = distribution(rng);
        Data world(FLOAT32, {count, width}, values);
        world.ToDevice(CUDA, {0}); ToDataType(world, BFLOAT16);
        for (int rank = 0; rank < ranks; ++rank) {
            int first = int64_t(count) * rank / ranks, end = int64_t(count) * (rank + 1) / ranks;
            Data input(BFLOAT16, {end - first, width}), fp32, result;
            input.FakeFrom(world, size_t(first) * width * sizeof(uint16_t));
            ToDataType(input, fp32, FLOAT32);
            if (!FastllmCudaNaiveRouterFP32(fp32, weight, result)) Linear(fp32, weight, Data(), result);
            result.ToDevice(CPU);
            std::memcpy(reference.data() + size_t(first) * experts, result.cpuData, result.GetBytes());
        }
        Data scratch(FLOAT32, {(count + ranks - 1) / ranks, width});
        scratch.ToDevice(CUDA, {0}, false); scratch.Allocate(false);
        for (int pattern = 0; pattern < 3; ++pattern) {
            std::vector<int> owners(count);
            for (int row = 0; row < count; ++row)
                owners[row] = pattern == 0 ? ranks - 1 : pattern == 1 ? int(row != 0) : (row / 13) % ranks;
            parallel::RowPartition partition(ranks, owners);
            for (const auto &rows : partition.localToGlobal) {
                if (rows.empty()) continue;
                std::vector<float> selected;
                for (int row : rows)
                    selected.insert(selected.end(), values.begin() + size_t(row) * width,
                                    values.begin() + size_t(row + 1) * width);
                Data input(FLOAT32, {(int)rows.size(), width}, selected), result;
                input.ToDevice(CUDA, {0}); ToDataType(input, BFLOAT16);
                LocalRouterFixture::RunLocalPrefillRouter(input, weight, rows, count, ranks, scratch, result);
                result.ToDevice(CPU);
                for (size_t row = 0; row < rows.size(); ++row)
                    if (std::memcmp(result.cpuData + row * experts * sizeof(float),
                            reference.data() + size_t(rows[row]) * experts, experts * sizeof(float)))
                        throw std::runtime_error("local prefill router changed world-shard logits");
                ++checks;
            }
        }
    }
    std::cout << "LOCAL PREFILL ROUTER PASS exact checks=" << checks << std::endl;
}

struct PDGroupRecord {
    fastkv::Message state;
    std::vector<int> tokens;
    std::vector<std::vector<float>> logits;
};
class Fixture : public NaiveN05FlashModel {
  public:
    int ranks;
    bool useRealScheduler = false;
    bool failDecodeAllocation = false;
    bool inspectDraftPrefix = false;
    bool inspectExactDraft = false;
    int exactDraftChecks = 0;
    void CheckExactDraftRows() {
        if (!inspectExactDraft) return;
        if (!NaiveN05GraphTestAccess::UsedExactDraftRows(*this))
            throw std::runtime_error("confidence-truncated single request did not use the two-row verification shape");
        ++exactDraftChecks;
    }
    int batchedPrefills = 0;
    std::atomic<int> largestDecodeBatch{0};
    std::vector<int> ForwardBatch(int batch, const Data &ids, const std::vector<Data *> &masks,
            const std::vector<Data *> &positions, const std::vector<int> &lengths,
            std::vector<std::pair<Data *, Data *>> &kv, const std::vector<GenerationConfig> &configs,
            const LastTokensManager &tokens = LastTokensManager(), std::vector<std::vector<float> *> *logits = nullptr) override {
        batchedPrefills += batch > 1 && std::any_of(lengths.begin(), lengths.end(), [](int n) { return n > 1; });
        if (std::all_of(lengths.begin(), lengths.end(), [](int n) { return n == 1; }) &&
            std::all_of(configs.begin(), configs.end(), [](const auto &c) { return c.prefill_chunk_remaining < 0; }))
            largestDecodeBatch = std::max(largestDecodeBatch.load(), batch);
        auto result = NaiveN05FlashModel::ForwardBatch(batch, ids, masks, positions, lengths, kv, configs, tokens, logits);
        if (batch == 1 && lengths == std::vector<int>{1}) CheckExactDraftRows();
        return result;
    }
    std::vector<float> observedDraft;
    int Forward(const Data &inputIds, const Data &attentionMask, const Data &positionIds,
                std::vector<std::pair<Data, Data>> &kv,
                const GenerationConfig &config = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<float> *logits = nullptr) override {
        if (failDecodeAllocation && inputIds.dims == std::vector<int>({1, 1})) {
            failDecodeAllocation = false;
            throw CudaWorkspaceExhausted("injected decode allocation failure");
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        NaiveN05GraphTestAccess::WatchDraftPrefix(*this, kv);
#endif
        int token = NaiveN05FlashModel::Forward(inputIds, attentionMask, positionIds, kv, config, lastTokens, logits);
        if (inputIds.dims == std::vector<int>{1, 1}) CheckExactDraftRows();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        NaiveN05GraphTestAccess::WatchDraftPrefix(*this, kv);
#endif
        if (inspectDraftPrefix && !isIntermediateChunkedPrefill && config.output_logits) {
            auto draft = draftContexts.at(&kv);
            if (draft->committed == config.input_token_length) {
                Data h = RunDraft(17, *draft), head = RunDraftHead(h);
                // The head may borrow persistent logits; convert an owned oracle.
                Data scores(head);
                ToDataType(scores, FLOAT32); scores.ToDevice(DataDevice::CPU);
                observedDraft.assign((float *)scores.cpuData, (float *)scores.cpuData + scores.Count(0));
            }
        }
        return token;
    }
    explicit Fixture(int ranks, bool packed = false, bool graph = false, bool swaRing = false,
                     bool serving = false, bool secondDsa = false) : ranks(ranks) {
        setenv("FASTLLM_TP", ranks > 1 ? std::to_string(ranks).c_str() : "false", 1);
        deviceMap = {{"cuda:0", 1}};
        moeDeviceMap = deviceMap;
        weight.dicts = {{"num_hidden_layers", "2"},
                        {"hidden_size", "256"},
                        {"num_attention_heads", "16"},
                        {"num_key_value_heads", "4"},
                        {"head_dim", "32"},
                        {"v_head_dim", "16"},
                        {"swa_num_attention_heads", "16"},
                        {"swa_num_key_value_heads", "8"},
                        {"swa_head_dim", "32"},
                        {"swa_v_head_dim", "16"},
                        {"hybrid_layer_pattern", "[0,1]"},
                        {"moe_layer_freq", "[0,1]"},
                        {"scoring_func", "sigmoid"},
                        {"sliding_window", "8"},
                        {"index_top_k", "16"},
                        {"indexer_activation_dtype", "bf16"},
                        {"n_routed_experts", "8"},
                        {"num_experts_per_tok", "2"},
                        {"max_position_embeddings", "1024"}};
        if (graph) {
            weight.dicts["index_top_k"] = "2048";
            weight.dicts["max_position_embeddings"] = "8192";
        }
        if (swaRing) {
            weight.dicts["swa_num_attention_heads"] = "64";
            weight.dicts["swa_head_dim"] = "192";
            weight.dicts["swa_v_head_dim"] = "128";
            weight.dicts["sliding_window"] = "128";
        }
        if (serving) {
            weight.dicts["num_attention_heads"] = "64";
            weight.dicts["head_dim"] = "192";
            weight.dicts["v_head_dim"] = "128";
            weight.dicts["moe_layer_freq"] = "[0,0]";
        }
        if (secondDsa) {
            weight.dicts["hybrid_layer_pattern"] = "[0,0]";
            weight.dicts["indexer_activation_dtype"] = "fp8";
        }
        InitParams();
        SetSaveHistoryChat(false);
        unsigned seed = 7;
        auto add = [&](std::string name, std::vector<int> dims, DataType type, float scale,
                       bool norm = false) {
            if (packed && name.find(".mlp.experts.") != std::string::npos) {
                weight.AddEmptyWeight(name, dims, NVFP4_BLOCK_16_E4M3_PACKED);
                auto &w = weight[name];
                w.directMemory = true;
                w.blockK = 1;
                w.blockM = 16;
                w.Allocate(false);
                size_t stride = w.GetBytes() / dims[0];
                for (int row = 0; row < dims[0]; ++row) {
                    uint8_t *dst = w.cpuData + row * stride;
                    float global =
                        name.find("gateup_proj") != std::string::npos && row >= dims[0] / 2 ? .006f
                                                                                            : .004f;
                    std::memcpy(dst, &global, sizeof(float));
                    for (int group = 0; group < dims[1] / 16; ++group) {
                        for (int j = 0; j < 8; ++j) {
                            seed = seed * 1664525 + 1013904223;
                            dst[4 + group * 9 + j] = seed >> 16;
                        }
                        dst[12 + group * 9] = 56; // E4M3 1.0
                    }
                }
                return;
            }
            weight.AddEmptyWeight(name, dims, type);
            auto &w = weight[name];
            w.Allocate();
            for (int i = 0; i < w.Count(0); ++i) {
                seed = seed * 1664525 + 1013904223;
                float v = norm ? 1.f : scale * (int(seed >> 16) - 32768) / 32768.f;
                if (type == FLOAT32)
                    ((float *)w.cpuData)[i] = v;
                else {
                    uint32_t bits;
                    std::memcpy(&bits, &v, 4);
                    ((uint16_t *)w.cpuData)[i] = bits >> 16;
                }
            }
        };
        add("model.embed_tokens.weight", {256, 256}, BFLOAT16, .2f);
        add("model.norm.weight", {256}, FLOAT32, 0, true);
        add("lm_head.weight", {256, 256}, BFLOAT16, .03f);
        for (int i = 0; i < 2; ++i) {
            auto p = "model.layers." + std::to_string(i);
            auto ap = p + ".self_attn.";
            const int heads = (i && swaRing) || serving ? 64 : 16, kv = i && !secondDsa ? 8 : 4;
            const int dim = (i && swaRing) || serving ? 192 : 32, valueDim = (i && swaRing) || serving ? 128 : 16;
            add(p + ".input_layernorm.weight", {256}, FLOAT32, 0, true);
            add(p + ".post_attention_layernorm.weight", {256}, FLOAT32, 0, true);
            add(ap + "q_proj.weight", {heads * dim, 256}, BFLOAT16, .03f);
            add(ap + "k_proj.weight", {kv * dim, 256}, BFLOAT16, .03f);
            add(ap + "v_proj.weight", {kv * valueDim, 256}, BFLOAT16, .03f);
            add(ap + "o_proj.weight", {256, heads * valueDim}, BFLOAT16, .03f);
            add(ap + "attention_sink_bias", {heads}, FLOAT32, .1f);
            if (i == 0 || serving) {
                add(ap + "indexer.wq.weight", {2048, 256}, BFLOAT16, .03f);
                add(ap + "indexer.wk.weight", {128, 256}, BFLOAT16, .03f);
                add(ap + "indexer.weights_proj.weight", {16, 256}, BFLOAT16, .03f);
                add(ap + "indexer.k_norm.weight", {128}, FLOAT32, 0, true);
                add(ap + "indexer.k_norm.bias", {128}, FLOAT32, .01f);
                add(p + ".mlp.gate_proj.weight", {1024, 256}, BFLOAT16, .02f);
                add(p + ".mlp.up_proj.weight", {1024, 256}, BFLOAT16, .02f);
                add(p + ".mlp.down_proj.weight", {256, 1024}, BFLOAT16, .02f);
            } else {
                add(p + ".mlp.gate.weight", {8, 256}, FLOAT32, .2f);
                add(p + ".mlp.gate.e_score_correction_bias", {8}, FLOAT32, .01f);
                for (int e = 0; e < 8; ++e) {
                    auto ep = p + ".mlp.experts." + std::to_string(e) + ".";
                    add(ep + "gateup_proj.weight", {2048, 256}, BFLOAT16, .02f);
                    add(ep + "down_proj.weight", {256, 1024}, BFLOAT16, .02f);
                }
            }
        }
    }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    std::vector<float> SparseDraftChecks(bool enabled, int block, int resident, bool graphSupported = true, int chunk = 1024) {
        draftEnabled = canDoConcurrentForward = true;
        draftLayers = 2; draftBlock = draftTokens = block;
        draftHeads = 8; draftKvHeads = 2; draftHeadDim = 32; draftWindow = 1024;
        draftConfidenceThreshold = 0; draftTargetLayers = {0, 1};
        AddDraftTestWeights(weight, draftLayers, draftKvHeads, 256, true);
        maxBatch = 4; max_positions = 16384; SetMaxTokens(65536); SetChunkedPrefillSize(chunk);
        if (enabled) {
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = max_positions;
            cfg.residentTokens = resident; cfg.prefillTokens = chunk; cfg.hostBytes = 1ULL << 30;
            ConfigureKvMem(cfg);
        }
        WarmUp();
        std::vector<float> result;
        auto record = [&](const Data &x) {
            Data host(x); host.ToDevice(DataDevice::CPU);
            for (size_t i = 0; i < host.Count(0); ++i)
                result.push_back(host.dataType == FLOAT32 ? ((float *)host.cpuData)[i] :
                    BFloat16BitsToFloat32(((uint16_t *)host.cpuData)[i]));
        };
        using Cache = std::vector<std::pair<Data, Data>>;
        GenerationConfig config; config.top_k = 0; config.top_p = .95f; config.temperature = 1.f;
        config.input_token_length = 5000; config.output_token_limit = 128;
        LogitsSelection selection; selection.cudaLogits = true;
        for (int wave = 0; wave < 2; ++wave) {
            std::vector<Cache> kv(4);
            std::vector<std::shared_ptr<DraftContext>> draft;
            std::vector<int> past{126, 2047, 2051, 4100};
            for (int owner = 0; owner < 4; ++owner) {
                draft.push_back(CreateDraftContext());
                for (int layer = 0; layer < block_cnt; ++layer) kv[owner].emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
                for (int start = 0; start < past[owner]; start += 1024) {
                    const int count = std::min(1024, past[owner] - start);
                    std::vector<float> ids(count), positions(count);
                    for (int row = 0; row < count; ++row) { ids[row] = (start + row + owner * 7 + wave) % 251; positions[row] = start + row; }
                    TargetCapture capture; capture.selection = &selection;
                    Data logits = RunDraftTarget(Data(FLOAT32, {1, count}, ids), Data(FLOAT32, {1, count}, positions), kv[owner], config, capture);
                    record(logits); CommitDraftContext(capture, count, *draft[owner], kv[owner]);
                }
            }
            for (int turn = 0; turn < 8; ++turn) {
                const int count = turn % 4 == 0 ? 1 : turn % 4 == 1 ? 4 : 2;
                std::vector<int> owners, lengths, before, kept, anchors;
                std::vector<float> ids, positions;
                std::vector<std::pair<Data *, Data *>> pointers;
                std::vector<Cache *> caches;
                std::vector<DraftContext *> contexts;
                for (int i = 0; i < count; ++i) {
                    int owner = (i + turn) % 4, rows = turn % 3 == 0 ? block + 1 : 1 + (i + turn) % (block + 1);
                    owners.push_back(owner); lengths.push_back(rows); before.push_back(past[owner]);
                    kept.push_back(turn % 4 == 0 ? 0 : turn % 4 == 1 ? rows : std::max(1, rows / 2));
                    caches.push_back(&kv[owner]); contexts.push_back(draft[owner].get()); anchors.push_back((turn * 11 + owner) % 251);
                    for (auto &pair : kv[owner]) pointers.emplace_back(&pair.first, &pair.second);
                    for (int row = 0; row < rows; ++row) {
                        ids.push_back((past[owner] + row + turn * 23 + wave) % 251);
                        positions.push_back(past[owner] + row);
                    }
                }
                std::vector<GenerationConfig> configs(count, config);
                TargetBatch batch{pointers, configs, lengths, block_cnt};
                TargetCapture capture; capture.verifying = true; capture.borrowOutputs = true; capture.selection = &selection;
                Cache unused;
                const bool single = count == 1 && turn % 8 == 4;
                Cache &target = single ? kv[owners.front()] : unused;
                const TargetBatch *targetBatch = single ? nullptr : &batch;
                SetCudaGraph(turn % 4 != 2);
                Data logits = RunDraftTarget(Data(FLOAT32, {1, (int)ids.size()}, ids),
                    Data(FLOAT32, {1, (int)positions.size()}, positions), target, config, capture, targetBatch);
                record(logits);
                const int launches = verifyGraphLaunches;
                for (int replay = 0; replay < 3 && GetFastllmEnv().cudaGraph; ++replay) {
                    CommitTargetCaches(caches, before, std::vector<int>(count, 0), capture.ringVerify);
                    TargetCapture repeated; repeated.verifying = true; repeated.borrowOutputs = true; repeated.selection = &selection;
                    Data again = RunDraftTarget(Data(FLOAT32, {1, (int)ids.size()}, ids),
                        Data(FLOAT32, {1, (int)positions.size()}, positions), target, config, repeated, targetBatch);
                    record(again); capture = std::move(repeated);
                }
                if (GetFastllmEnv().cudaGraph && graphSupported && verifyGraphLaunches <= launches)
                    throw std::runtime_error("sparse/native verification did not replay its graph");
                for (const auto &feature : capture.hidden) record(feature.second);
                CommitTargetCaches(caches, before, kept, capture.ringVerify);
                if (std::find(kept.begin(), kept.end(), 0) == kept.end()) {
                    if (!CommitDraftContexts(capture, lengths, kept, contexts))
                        throw std::runtime_error("sparse draft context batch fell back");
                } else {
                    // Zero acceptance here is a storage rollback oracle; real
                    // speculative rounds always retain the anchor input.
                    if (count != 1) throw std::runtime_error("rollback fixture shape");
                }
                for (int i = 0; i < count; ++i) past[owners[i]] += kept[i];
                Data hidden;
                if (!RunDraftBatch(anchors, contexts, hidden)) throw std::runtime_error("sparse draft TP batch fell back");
                record(hidden); Data head = RunDraftHead(hidden); record(head);
                // A different token overwrites the first rejected candidate.
                // Exercise ordinary target decoding after each partial rollback.
                for (int owner : owners) {
                    TargetCapture next; next.selection = &selection;
                    Data token(FLOAT32, {1, 1}, {(float)((past[owner] + turn * 31 + 137) % 251)});
                    Data pos(FLOAT32, {1, 1}, {(float)past[owner]});
                    Data nextLogits = RunDraftTarget(token, pos, kv[owner], config, next);
                    record(nextLogits); CommitDraftContext(next, 1, *draft[owner], kv[owner]); ++past[owner];
                }
            }
            SetCudaGraph(true);
            // A single-request graph must observe accepted length growth on
            // replay, not a history staging length frozen during capture.
            const int launches = verifyGraphLaunches;
            for (int step = 0; step < 6; ++step) {
                const int owner = 3, rows = block + 1, kept = 1 + step % 3;
                std::vector<float> ids(rows), positions(rows);
                for (int row = 0; row < rows; ++row) {
                    ids[row] = (past[owner] + row + step * 19) % 251;
                    positions[row] = past[owner] + row;
                }
                TargetCapture capture; capture.verifying = true; capture.selection = &selection;
                Data logits = RunDraftTarget(Data(FLOAT32, {1, rows}, ids),
                    Data(FLOAT32, {1, rows}, positions), kv[owner], config, capture);
                record(logits);
                for (const auto &feature : capture.hidden) record(feature.second);
                CommitTargetCaches({&kv[owner]}, {past[owner]}, {kept}, capture.ringVerify);
                past[owner] += kept;
            }
            if (graphSupported && verifyGraphLaunches <= launches)
                throw std::runtime_error("growing single-request verification did not replay its graph");
        }
        return result;
    }
    std::vector<float> SparseKvRun(bool enabled, bool useDecodeGraph = true) {
        maxBatch = 4; SetMaxTokens(16384); SetChunkedPrefillSize(1024);
        if (enabled) {
            SetMaxTokens(13312); // Less than 4 * 4096, enough for the actual mixed histories.
            KvMemConfig config;
            config.enabled = true; config.maxTokens = 4096; config.residentTokens = 2048;
            config.prefillTokens = 1024; config.hostBytes = 1ULL << 30;
            ConfigureKvMem(config);
        } else max_positions = 4096;
        WarmUp();
        if (enabled && (tokensLimit != 13312 ||
            GetPagedKVCacheManager(0, true)->maxPages * GetPageLen() != 13312))
            throw std::runtime_error("KVMem ignored the independent physical pool budget");
        const int captures = verifyGraphCaptures;
        if (!captures) throw std::runtime_error("KVMem test requires startup CUDA Graph");
        std::vector<float> result;
        using Cache = std::vector<std::pair<Data, Data>>;
        GenerationConfig config;
        config.top_k = 1; config.repeat_penalty = 1; config.output_logits = true;
        config.input_token_length = 3072; config.output_token_limit = 64;
        // Recreate requests twice: every slot must be reset before reuse.
        // Both short implicit selection and >resident exact TopK are covered.
        for (int round = 0; round < 2; ++round) {
            std::vector<Cache> requests(4);
            std::vector<int> past(4, round ? 3072 : 12);
            for (int row = 0; row < 4; ++row) {
                for (int layer = 0; layer < block_cnt; ++layer)
                    requests[row].emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
                for (int start = 0; start < past[row]; start += 1024) {
                    int length = std::min(1024, past[row] - start);
                    std::vector<float> ids(length), positions(length), logits;
                    for (int i = 0; i < length; ++i) { ids[i] = ((start + i) * 3 + row + round) % 251; positions[i] = start + i; }
                    Forward(Data(FLOAT32, {1, length}, ids), Data(), Data(FLOAT32, {1, length}, positions),
                        requests[row], config, LastTokensManager(), &logits);
                    result.insert(result.end(), logits.begin(), logits.end());
                }
            }
            for (int step = 0; step < 12; ++step) {
                const int count = (step % 4) + 1;
                std::vector<float> ids(count);
                std::vector<Data> positions(count);
                std::vector<Data *> pos;
                std::vector<std::pair<Data *, Data *>> caches;
                std::vector<std::vector<float>> logits(count);
                std::vector<std::vector<float> *> outputs;
                for (int row = 0; row < count; ++row) {
                    const int owner = step % 2 ? 3 - row : row;
                    ids[row] = (past[owner] * 3 + owner + round) % 251;
                    positions[row].CopyFrom(Data(FLOAT32, {1, 1}, {(float)past[owner]}));
                    pos.push_back(&positions[row]); outputs.push_back(&logits[row]);
                    for (auto &layer : requests[owner]) caches.emplace_back(&layer.first, &layer.second);
                    ++past[owner];
                }
                const bool graph = useDecodeGraph && step % 3 != 0;
                SetCudaGraph(graph);
                const int launches = verifyGraphLaunches;
                ForwardBatch(count, Data(FLOAT32, {1, count}, ids), {}, pos, std::vector<int>(count, 1), caches,
                    std::vector<GenerationConfig>(count, config), LastTokensManager(), &outputs);
                if (graph && verifyGraphLaunches - launches != ranks)
                    throw std::runtime_error("KVMem test failed to replay all ranks");
                if (verifyGraphCaptures != captures) throw std::runtime_error("KVMem serving recaptured graphs");
                for (auto &row : logits) result.insert(result.end(), row.begin(), row.end());
            }
            SetCudaGraph(true);
        }
        // Mixed-length batched prefill shares staging, but never cache owners.
        std::vector<Cache> merged(4);
        std::vector<int> lengths{23, 31, 47, 61};
        std::vector<float> ids;
        std::vector<Data> positions(4);
        std::vector<Data *> pos;
        std::vector<std::pair<Data *, Data *>> caches;
        std::vector<std::vector<float>> logits(4);
        std::vector<std::vector<float> *> outputs;
        for (int row = 0; row < 4; ++row) {
            for (int layer = 0; layer < block_cnt; ++layer)
                merged[row].emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            for (auto &layer : merged[row]) caches.emplace_back(&layer.first, &layer.second);
            std::vector<float> coordinates(lengths[row]);
            for (int i = 0; i < lengths[row]; ++i) { ids.push_back((i * 7 + row) % 251); coordinates[i] = i; }
            positions[row].CopyFrom(Data(FLOAT32, {1, lengths[row]}, coordinates));
            pos.push_back(&positions[row]); outputs.push_back(&logits[row]);
        }
        ForwardBatch(4, Data(FLOAT32, {1, (int)ids.size()}, ids), {}, pos, lengths, caches,
            std::vector<GenerationConfig>(4, config), LastTokensManager(), &outputs);
        for (auto &row : logits) result.insert(result.end(), row.begin(), row.end());
        if (verifyGraphCaptures != captures) throw std::runtime_error("KVMem prefill recaptured graphs");
        merged.clear();
        if (enabled) {
            eos_token_id = -1; eos_token_ids.clear(); useRealScheduler = true;
            SetPrefillBatching(16, 20);
            config.output_logits = false; config.output_token_limit = 16;
            const int launches = verifyGraphLaunches;
            std::vector<int> fullBatch;
            for (int i = 0; i < maxBatch; ++i)
                fullBatch.push_back(LaunchResponseTokens({1, 2, 3, 4}, config));
            for (int handle : fullBatch) {
                for (int i = 0; i < config.output_token_limit; ++i)
                    if (FetchResponseTokens(handle) < 0)
                        throw std::runtime_error("KVMem full batch ended early");
                if (FetchResponseTokens(handle) != -1)
                    throw std::runtime_error("KVMem full batch output count");
            }
            if (verifyGraphLaunches - launches != ranks * (config.output_token_limit - 1))
                throw std::runtime_error("KVMem full slots serialized decode");
            config.output_logits = false; config.output_token_limit = 1;
            std::vector<int> handles;
            for (int i = 0; i < 12; ++i) handles.push_back(LaunchResponseTokens({1, 2, 3, 4}, config));
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (!std::all_of(handles.begin(), handles.end(), [&](int h) { return CanFetchResponse(h); })) {
                if (std::chrono::steady_clock::now() > deadline)
                    throw std::runtime_error("KVMem slots held by completed output queues");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            for (int handle : handles) {
                if (FetchResponseTokens(handle) < 0 || FetchResponseTokens(handle) != -1)
                    throw std::runtime_error("KVMem completed request lost queued output");
            }
            ShutdownRuntime();
        }
        return result;
    }
#endif
    void ConfigurePDDraft(int dp) {
        if (dp > 1) ConfigureDraftParallel(dp, true);
        draftEnabled = canDoConcurrentForward = true;
        draftLayers = 2; draftBlock = 7; draftTokens = 5;
        draftHeads = 8; draftKvHeads = 2; draftHeadDim = 32; draftWindow = 1024;
        draftConfidenceThreshold = 0; draftTargetLayers = {0, 1};
        draftKVOnly = pdPrefillOnly;
        AddDraftTestWeights(weight, draftLayers, draftKvHeads, 256, true, 256, 32, 512, PDDraftContextWeightNames());
        SetSaveHistoryChat(true);
    }
    void CheckPDDraftOwnerCommit(bool checkRing) {
        pdPrefillOnly = true;
        SetChunkedPrefillSize(2048);
        PreparePDGroupFixture(ranks, true);
        const int keep = draftWindow + GetPageLen() - 1;
        const std::vector<int> lengths{keep + 11, keep + 73};
        TargetCapture batch;
        const int total = lengths[0] + lengths[1];
        for (int layer : draftTargetLayers) {
            auto &hidden = batch.hidden[layer];
            hidden.dataType = BFLOAT16; hidden.UpdateUnitSize();
            hidden.Resize({1, total, embed_dim}); hidden.Allocate();
            for (size_t j = 0; j < hidden.Count(0); ++j)
                reinterpret_cast<uint16_t *>(hidden.cpuData)[j] = Float32ToBFloat16RNEBits(std::sin(j * .013f + layer));
            hidden.ToDevice(CUDA, {0});
        }
        auto &pool = NaiveN05GraphTestAccess::DraftPrefixPool(*this);
        if (!pool || !pool->draftSlotBytes) throw std::runtime_error("missing draft snapshot pool");
        auto snapshot = [&](int rank, int length) {
            auto s = std::make_shared<PrefixSnapshot>();
            s->pool = pool; s->slot = pool->slots.Take(rank);
            if (s->slot < 0) throw std::runtime_error("missing test checkpoint slot");
            s->length = length / GetPageLen() * GetPageLen();
            return s;
        };
        std::vector<std::shared_ptr<DraftContext>> actual, expected;
        PrefixSnapshots reference;
        for (int rank = 0; rank < 2; ++rank) {
            actual.push_back(CreateDraftContext({rank})); expected.push_back(CreateDraftContext({rank}));
            batch.prefixes.push_back({snapshot(rank, lengths[rank])});
            reference.push_back(snapshot(rank, lengths[rank]));
        }
        if (CommitPrefillDraftOwners(batch, {1, lengths[1]}, {true, true}, actual) ||
            !CommitPrefillDraftOwners(batch, lengths, {true, false}, actual) ||
            actual[1]->committed != 0 || !actual[1]->prefixHidden.dims.empty() ||
            batch.prefixes[1].front()->draftReady ||
            !CommitPrefillDraftOwners(batch, lengths, {false, true}, actual))
            throw std::runtime_error("unexpected owner commit dispatch");
        auto read = [](const Data &tensor) {
            Data host(tensor); ToDataType(host, FLOAT32); host.ToDevice(CPU);
            const auto *p = reinterpret_cast<const float *>(host.cpuData);
            return std::vector<float>(p, p + host.Count(0));
        };
        auto checkpoint = [&](const std::shared_ptr<PrefixSnapshot> &s) {
            if (!s->draftReady) throw std::runtime_error("draft checkpoint unpublished");
            Data view;
            view.FakeFrom(pool->DraftShard(s->slot), pool->DraftOffset(s->slot));
            view.Resize({1, draftWindow - 1, embed_dim});
            return read(view);
        };
        std::vector<std::pair<Data, Data>> unused;
        for (int rank = 0, offset = 0; rank < 2; offset += lengths[rank++]) {
            TargetCapture scalar;
            for (int layer : draftTargetLayers) {
                auto &view = scalar.hidden[layer];
                view.FakeFrom(batch.hidden.at(layer), size_t(offset) * embed_dim * sizeof(uint16_t));
                view.Resize({1, lengths[rank], embed_dim});
            }
            scalar.prefixes = {{reference[rank]}};
            CommitDraftContext(scalar, lengths[rank], *expected[rank], unused);
            if (actual[rank]->committed != lengths[rank] ||
                actual[rank]->prefixHidden.dims != expected[rank]->prefixHidden.dims)
                throw std::runtime_error("incorrect draft length");
            RequireCloseLogits(read(actual[rank]->prefixHidden).data(), read(expected[rank]->prefixHidden), "draft prefix");
            RequireCloseLogits(checkpoint(batch.prefixes[rank].front()).data(), checkpoint(reference[rank]), "draft checkpoint");
            for (int layer = 0; layer < draftLayers; ++layer) {
                auto &a = actual[rank]->kv[layer], &b = expected[rank]->kv[layer];
                if (a.first.dims != b.first.dims || a.second.dims != b.second.dims)
                    throw std::runtime_error("draft KV shape");
                RequireCloseLogits(read(a.first).data(), read(b.first), "draft K");
                RequireCloseLogits(read(a.second).data(), read(b.second), "draft V");
            }
        }
        // Replay the published checkpoint into fresh logical requests with
        // recycled backing, then compare each owner's result to scalar restore.
        std::vector<PDResidentRestore> jobs(2);
        std::vector<int> windows(2);
        for (int rank = 0; rank < 2; ++rank) {
            for (const auto &ctx : {actual[rank], expected[rank]}) {
                ctx->committed = 0;
                ctx->prefixHidden.FreeSpace(); ctx->prefixHidden.dims.clear();
                for (auto &pair : ctx->kv) for (auto *data : {&pair.first, &pair.second})
                    data->Resize({1, 0, data->dims[2]});
            }
            auto snap = batch.prefixes[rank].front();
            if (!StageOwnerRestore(jobs[rank], [&, rank] { ++windows[rank]; }, snap, actual[rank], rank))
                throw std::runtime_error("warmed owner restore unavailable");
            RestoreDraftPrefix(*snap, snap->length, *expected[rank]);
        }
        jobs.front().runRanks([&](int rank) { if (rank < 2) jobs[rank].work(); });
        for (int rank = 0; rank < 2; ++rank) {
            if (windows[rank] != 1 || actual[rank]->committed != expected[rank]->committed ||
                actual[rank]->prefixHidden.dims != expected[rank]->prefixHidden.dims)
                throw std::runtime_error("incorrect owner restore state");
            RequireCloseLogits(read(actual[rank]->prefixHidden).data(), read(expected[rank]->prefixHidden), "restored tail");
            for (int layer = 0; layer < draftLayers; ++layer) {
                const auto &a = actual[rank]->kv[layer], &b = expected[rank]->kv[layer];
                if (a.first.dims != b.first.dims || a.second.dims != b.second.dims)
                    throw std::runtime_error("restored draft KV shape");
                RequireCloseLogits(read(a.first).data(), read(b.first), "restored K");
                RequireCloseLogits(read(a.second).data(), read(b.second), "restored V");
            }
        }
        // Check the entire deferred SWA + draft restore, including ring wrap,
        // against two synchronous restores using the same immutable snapshots.
        jobs.clear(); jobs.resize(2);
        for (auto *set : {&actual, &expected})
            for (auto &ctx : *set) RecycleDraftContext(std::move(ctx));
        ResponseContext scalarRestore[2], batchedRestore[2];
        for (int rank = 0; rank < 2; ++rank) {
            const auto &snap = batch.prefixes[rank].front();
            auto *source = (uint8_t *)pool->storage.at(rank).cudaData + size_t(pool->slots.Row(snap->slot)) * pool->slotBytes;
            std::vector<uint8_t> pattern(pool->slotBytes);
            for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = uint8_t(i * 13 + (i >> 8) + rank * 101);
            FastllmCudaSetDevice(rank);
            FastllmCudaCopyFromHostToDevice(source, pattern.data(), pattern.size());
            for (auto *ctx : {&scalarRestore[rank], &batchedRestore[rank]}) {
                ctx->Init(block_cnt, dataType, kvCacheDataType);
                ctx->pdPrefillGroup = rank;
                OnResponseContextCreated(ctx);
                if (ctx == &batchedRestore[rank]) {
                    ctx->prefillPreview = std::make_unique<PrefillPrefixPreview>();
                    ctx->prefillPreview->restore = &jobs[rank];
                }
                if (!RestorePrefixWindow(ctx, snap)) throw std::runtime_error("window restore declined");
                if (ctx->prefillPreview) ctx->prefillPreview->restore = nullptr;
            }
            if (!jobs[rank].work) throw std::runtime_error("SWA comparison did not use owner work");
        }
        jobs.front().runRanks([&](int rank) { if (rank < 2) jobs[rank].work(); });
        for (int rank = 0; rank < 2; ++rank) {
            FastllmCudaSetDevice(rank);
            const int length = batch.prefixes[rank].front()->length;
            const auto [windowSize, ring] = NaiveN05GraphTestAccess::SwaLayout(*this);
            const int rows = std::min(length, windowSize - 1);
            const int first = ring ? (length - rows) % windowSize : 0;
            if (checkRing && (!ring || first + rows <= windowSize))
                throw std::runtime_error("fixture did not cover a wrapped SWA window");
            for (int layer = 0; layer < block_cnt; ++layer) if (GetKVCacheRetainedTokens(layer) >= 0)
                for (int part = 0; part < 2; ++part) {
                    auto local = [&](ResponseContext &ctx) {
                        auto &pair = ctx.pastKeyValues[layer];
                        return (part ? pair.second : pair.first).multiDeviceDatas.at(rank);
                    };
                    const auto *a = local(scalarRestore[rank]), *b = local(batchedRestore[rank]);
                    if (a->dims != b->dims || a->dataType != b->dataType || a->cudaData == b->cudaData)
                        throw std::runtime_error("owner SWA descriptors differ or alias");
                    const size_t stride = a->dims[2] * a->unitSize;
                    const int head = std::min(rows, windowSize - first);
                    std::vector<uint8_t> left(rows * stride), right(rows * stride);
                    auto download = [&](const Data *d, std::vector<uint8_t> &out) {
                        FastllmCudaCopyFromDeviceToHost(out.data(), (char *)d->cudaData + first * stride, head * stride);
                        if (rows > head) FastllmCudaCopyFromDeviceToHost(out.data() + head * stride, d->cudaData, (rows - head) * stride);
                    };
                    download(a, left); download(b, right);
                    if (left != right) throw std::runtime_error("deferred SWA checkpoint bytes changed");
                }
            OnResponseContextRemoved(&scalarRestore[rank]);
            OnResponseContextRemoved(&batchedRestore[rank]);
        }
        std::cout << "NAIVE PD OWNER COMMIT PASS max_relative=" << largestLogitRelative
                  << " max_abs=" << largestLogitAbsolute << std::endl;
    }
    void PreparePDGroupFixture(int dp, bool draft = false) {
        if (dp > 1) ConfigureAttentionParallel(dp);
        if (draft) ConfigurePDDraft(dp);
        maxBatch = 4; SetMaxTokens(16384); WarmUp();
        if (pdPrefillOnly && (draftProposalStorage || !draftSamplingRanks.empty()))
            throw std::runtime_error("PD prefill warmup allocated draft sampling buffers");
    }
    std::vector<PDGroupRecord> ExportPDGroupFixture(bool shards = false) {
        std::vector<PDGroupRecord> records;
        for (int length : {1, 127, 128, 129, 257, 3073, 4097}) {
            ResponseContext context; context.Init(block_cnt, dataType, kvCacheDataType);
            context.generationConfig.top_k = 1; context.generationConfig.input_token_length = length + 1;
            context.generationConfig.output_token_limit = 8;
            for (int i = 0; i < length; ++i) context.allTokens.push_back((i * 17 + 3) % 256);
            OnResponseContextCreated(&context);
            std::vector<float> ids(context.allTokens.begin(), context.allTokens.end()), positions(length);
            std::iota(positions.begin(), positions.end(), 0.f);
            isIntermediateChunkedPrefill = true;
            Forward(Data(FLOAT32,{1,length},ids), Data(), Data(FLOAT32,{1,length},positions),
                    context.pastKeyValues, context.generationConfig);
            isIntermediateChunkedPrefill = false; context.preTokens = length;
            PDGroupRecord record;
            record.tokens = context.allTokens; record.tokens.push_back(42);
            // Model runtimes exclusively own their GPU workers. Preserve an
            // immutable wire checkpoint, then destroy P before constructing D.
            auto native = ExportPDState(context);
            record.state = fastkv::Snapshot(shards ? PDAlternateState(native) : native, -1);
            context.generationConfig.output_logits = true;
            record.logits.resize(3);
            for (int step = 0; step < 3; ++step) {
                SetCudaGraph(step != 0);
                Forward(Data(FLOAT32,{1,1},{float(42+step)}), Data(), Data(FLOAT32,{1,1},{float(length+step)}),
                        context.pastKeyValues, context.generationConfig, LastTokensManager(), &record.logits[step]);
            }
            records.push_back(std::move(record)); OnResponseContextRemoved(&context);
        }
        return records;
    }
    void ImportPDGroupFixture(const std::vector<PDGroupRecord> &records, bool rdma, bool shards = false) {
        fastkv::Options options; options.transport = rdma ? fastkv::Transport::Rdma : fastkv::Transport::Tcp;
        fastkv::Service server(options), client(options);
        fastkv::Message wire;
        server.Start("127.0.0.1:0", [&](const fastkv::Message &) { return wire; });
        for (const auto &record : records) {
            ResponseContext context; context.Init(block_cnt, dataType, kvCacheDataType);
            context.allTokens = record.tokens; const int length = record.tokens.size() - 1;
            context.generationConfig.top_k = 1; context.generationConfig.output_logits = true;
            context.generationConfig.input_token_length = length + 1; context.generationConfig.output_token_limit = 8;
            OnResponseContextCreated(&context);
            // Force a non-source owner to exercise request-local placement.
            std::vector<size_t> available(PDGroupCount(), 0);
            available[(PDRequestGroup(context) + 1) % PDGroupCount()] = 16384;
            if (!SelectPDRequestGroup(context, available, length + 8)) throw std::runtime_error("PD group selection failed");
            const auto devices = PDRequestDevices(context); wire = record.state;
            fastkv::Message request; std::future<fastkv::Message> future;
            if (!shards && length == 129) {
                // Cancel before submission: the private final pages and SWA
                // allocations must return. Cumulative reservations exceed the
                // fixture's entire 16K pool, so leaked pages cannot hide here.
                for (int cancelled = 0; cancelled < 130; ++cancelled) {
                    auto abandoned = PreparePDReceive(context);
                }
            }
            auto receiver = length == 257 && !shards ? std::shared_ptr<PDReceiveState>{} : PreparePDReceive(context);
            if (length != 257 && !receiver) throw std::runtime_error("missing direct GPU PD receiver");
            if (receiver && length == 129) {
                std::vector<size_t> sizes;
                for (const auto &buffer : wire.buffers) sizes.push_back(buffer.Size());
                bool rejected = false;
                try { receiver->Targets({},sizes); } catch (const std::exception &) { rejected = true; }
                if (!rejected) throw std::runtime_error("GPU receiver accepted invalid metadata");
            }
            fastkv::ReceiveTarget target;
            if (receiver && !shards) target = [receiver](const fastkv::Bytes &metadata,const std::vector<size_t> &sizes) {
                return receiver->Targets(metadata,sizes);
            };
            if (!client.TrySubmit(server.Address(), request, future, {}, {}, target,
                [devices](const fastkv::Bytes &metadata, const std::vector<size_t> &sizes) {
                    return PDReceivePlacement(metadata, sizes.size(), devices);
                })) throw std::runtime_error("PD cross-topology submit failed");
            auto arrived = future.get();
            // Exercise the same per-request map through L2 as well. Keep the
            // checkpoint after source runtime destruction; restore onto D's group.
            if (!shards && length == 257) {
                fastkv::HostCache::Options cacheOptions; cacheOptions.bytes = 16 << 20;
                fastkv::HostCache cache(cacheOptions); fastkv::CacheSnapshot snapshot; snapshot.state = wire;
                for (const auto &buffer : wire.buffers) {
                    fastkv::CachePayload payload;
                    if (buffer.Size()) payload.regions.push_back({0,buffer.Size(),{}});
                    snapshot.payloads.push_back(std::move(payload));
                }
                if (!cache.PublishAsync(PDLayout(), record.tokens, std::move(snapshot)))
                    throw std::runtime_error("PD L2 publish rejected");
                cache.Drain(); auto hit = cache.Find(PDLayout(), record.tokens);
                if (!hit) throw std::runtime_error("PD L2 checkpoint missing");
                std::future<fastkv::Message> restored;
                if (!cache.RestoreAsync(hit, PDReceivePlacement(hit.Metadata(), hit.Payloads(), devices), restored))
                    throw std::runtime_error("PD L2 restore rejected");
                arrived = restored.get();
            }
            const auto locations = PDReceivePlacement(wire.metadata, wire.buffers.size(), devices);
            for (size_t i = 0; !receiver && i < arrived.buffers.size(); ++i)
                if (arrived.buffers[i].Device() != locations[i]) throw std::runtime_error("PD cross-topology landing differs");
            if (shards) { receiver->CommitShards(context, arrived); receiver.reset(); arrived = {}; }
            else if (receiver) { receiver->Commit(context); receiver.reset(); arrived = {}; }
            else ImportPDState(context, arrived);
            context.preTokens = length;
            auto exported = ExportPDState(context);
            if (shards) {
                PDRowMessage portable(wire);
                std::vector<std::string> names;
                for (int layer = 0; layer < block_cnt; ++layer) {
                    names.push_back("k" + std::to_string(layer)); names.push_back("v" + std::to_string(layer));
                    const auto indexer = "i" + std::to_string(layer);
                    if (std::any_of(portable.shards.begin(), portable.shards.end(),
                            [&](const auto &shard) { return shard.component == indexer; })) names.push_back(indexer);
                }
                for (int layer = 0; layer < draftLayers; ++layer) {
                    names.push_back("dk" + std::to_string(layer)); names.push_back("dv" + std::to_string(layer));
                }
                fastkv::Reader attributes(portable.metadata); attributes.U32();
                if (attributes.U32()) names.push_back("hidden");
                if (names.size() != exported.buffers.size()) throw std::runtime_error("shard component count changed");
                for (const auto &shard : portable.shards) {
                    auto found = std::find(names.begin(), names.end(), shard.component);
                    const auto &target = exported.buffers.at(found - names.begin());
                    std::vector<uint8_t> source(shard.buffer.Size()), destination(target.Size());
                    shard.buffer.Read(source.data(), 0, source.size());
                    target.Read(destination.data(), 0, destination.size());
                    const size_t rows = source.size() / shard.width, stride = destination.size() / rows;
                    if (shard.offset + shard.width > stride) throw std::runtime_error("invalid assembled width");
                    for (size_t row = 0; row < rows; ++row)
                        if (std::memcmp(source.data() + row * shard.width, destination.data() + row * stride + shard.offset,
                                        shard.width)) throw std::runtime_error("TP to DP state bytes differ");
                }
            } else {
                if (exported.metadata != wire.metadata || exported.buffers.size() != wire.buffers.size())
                    throw std::runtime_error("PD cross-topology schema differs");
                for (size_t i = 0; i < wire.buffers.size(); ++i) {
                    std::vector<uint8_t> a(wire.buffers[i].Size()), b(exported.buffers[i].Size());
                    wire.buffers[i].Read(a.data(),0,a.size()); exported.buffers[i].Read(b.data(),0,b.size());
                    if (a != b) throw std::runtime_error("PD cross-topology state bytes differ");
                }
            }
            SetCudaGraph(true);
            for (int step = 0; step < 3; ++step) {
                std::vector<float> actual;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                const int before = verifyGraphLaunches.load();
#endif
                Forward(Data(FLOAT32,{1,1},{float(42+step)}),Data(),Data(FLOAT32,{1,1},{float(length+step)}),
                        context.pastKeyValues,context.generationConfig,LastTokensManager(),&actual);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                if (!shards && verifyGraphLaunches.load() - before != ranks)
                    throw std::runtime_error("PD decode did not replay the graph on every rank");
#endif
                if (actual.size() != record.logits[step].size()) throw std::runtime_error("PD logits missing");
                RequireCloseLogits(actual.data(), record.logits[step], "PD cross-topology logits");
            }
            OnResponseContextRemoved(&context);
        }
        std::cout << "NAIVE PD STATE PASS cross_topology max_relative=" << largestLogitRelative
                  << " max_abs=" << largestLogitAbsolute << std::endl;
    }
    void PDStateChecks(bool kvmem = false, bool rdma = false, bool layerShard = false, bool draft = false, int dp = 1) {
        if (dp > 1) ConfigureAttentionParallel(dp);
        if (draft) ConfigurePDDraft(dp);
        // The batched oracle keeps four reference and four candidate requests
        // alive together, in addition to graph scratch page descriptors.
        maxBatch = draft ? 16 : 4; SetMaxTokens(16384); SetChunkedPrefillSize(4096);
        WarmUp();
        if (dp > 1 && kvCacheDataType == FP4_E2M1)
            NaiveN05GraphTestAccess::CheckFP4Pools(*this);
        if (draft) {
            DraftPrefillOracle(true);
            SetSaveHistoryChat(true);
        }
        std::unique_ptr<Fixture> decode;
        if (kvmem) {
            decode.reset(new Fixture(ranks, false, true, true, true));
            decode->SetKVCacheDataType(kvCacheDataType);
            decode->SetIndexerDataType(FP8_E4M3); decode->SetIndexerTPStorage(layerShard);
            decode->maxBatch = 4; SetMaxTokens(16384); decode->SetChunkedPrefillSize(4096);
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 8192; cfg.residentTokens = 2048;
            cfg.prefillTokens = 4096; cfg.hostBytes = 1ULL << 30;
            decode->ConfigureKvMem(cfg); decode->WarmUp();
        }
        Fixture &destination = decode ? *decode : *this;
        fastkv::Options options; options.transport = rdma ? fastkv::Transport::Rdma : fastkv::Transport::Tcp;
        fastkv::Service server(options), client(options);
        fastkv::Message wire;
        server.Start("127.0.0.1:0", [&](const fastkv::Message &) { return wire; });
        if (!kvmem && kvCacheDataType == FP8_E4M3) {
            // 96 K rows and 128 Indexer rows have equal byte counts and share
            // a physical page. L2 must never reuse one component for the other.
            ResponseContext context;
            context.Init(block_cnt, dataType, kvCacheDataType);
            context.generationConfig.top_k = 1;
            context.generationConfig.input_token_length = 129;
            OnResponseContextCreated(&context);
            std::map<std::string, size_t> identities;
            isIntermediateChunkedPrefill = true;
            for (int end : {96, 128}) {
                const int start = context.preTokens, count = end - start;
                std::vector<float> ids(count), positions(count);
                for (int i = 0; i < count; ++i) { ids[i] = (start + i) % 251; positions[i] = start + i; }
                Forward(Data(FLOAT32,{1,count},ids),Data(),Data(FLOAT32,{1,count},positions),
                        context.pastKeyValues,context.generationConfig);
                context.preTokens = end;
                auto state = ExportPDState(context);
                auto snapshot = DescribePDCache(context,state);
                const auto windows = std::count_if(snapshot.payloads.begin(), snapshot.payloads.end(),
                    [](const auto &p) { return p.storage == fastkv::CacheStorage::Window; });
                size_t swaTensors = 0;
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (GetKVCacheRetainedTokens(layer) >= 0) swaTensors += 2 * PDRequestDevices(context).size();
                if (draft ? size_t(windows) <= swaTensors : size_t(windows) != swaTensors)
                    throw std::runtime_error("PD L2 window classification mismatch");
                for (size_t i = 0; i < snapshot.payloads.size(); ++i)
                    for (const auto &region : snapshot.payloads[i].regions) if (!region.identity.empty()) {
                        auto entry = identities.emplace(region.identity,i);
                        if (!entry.second && entry.first->second != i)
                            throw std::runtime_error("PD L2 component identities collide");
                    }
            }
            isIntermediateChunkedPrefill = false;
            OnResponseContextRemoved(&context);
        }
        for (int length : {1, 127, 129, 257, 3073, 4097}) {
            ResponseContext reference, imported;
            for (auto *context : {&reference, &imported}) {
                context->Init(block_cnt, dataType, kvCacheDataType);
                context->generationConfig.top_k = 1;
                context->generationConfig.output_logits = true;
                context->generationConfig.output_token_limit = 8;
                context->generationConfig.input_token_length = length + 1;
                for (int i = 0; i < length; ++i) context->allTokens.push_back((i * 17 + 3) % 256);
                context->inputTokens = length + 1;
                (context == &reference ? *this : destination).OnResponseContextCreated(context);
                if (context == &reference && dp > 1 && dp == ranks && !TryAdmitResponseContext(context))
                    throw std::runtime_error("PD source window admission failed");
            }
            std::vector<float> ids(reference.allTokens.begin(), reference.allTokens.end()), positions(length);
            std::iota(positions.begin(), positions.end(), 0.f);
            isIntermediateChunkedPrefill = true;
            // Match the P server: no logits, including a warm one-token tail.
            // output_logits=true previously forced the safe prefill branch and
            // concealed the DSpark phase-dispatch bug.
            reference.generationConfig.output_logits = false;
            for (int start = 0; start < length;) {
                const int count = std::min(length == 129 ? 128 : 4096, length - start);
                Forward(Data(FLOAT32, {1, count}, std::vector<float>(ids.begin() + start, ids.begin() + start + count)),
                        Data(), Data(FLOAT32, {1, count}, std::vector<float>(positions.begin() + start, positions.begin() + start + count)),
                        reference.pastKeyValues, reference.generationConfig);
                start += count;
                if (draft) {
                    const auto &state = *draftContexts.at(&reference.pastKeyValues);
                    if (state.committed != start || state.rounds || !state.pending.empty())
                        throw std::runtime_error("PD prefill advanced speculative decoding");
                }
            }
            reference.generationConfig.output_logits = true;
            isIntermediateChunkedPrefill = false;
            reference.preTokens = length;
            auto message = ExportPDState(reference);
            const bool independentExport = dp > 1 && dp == ranks &&
                (kvCacheDataType == FP8_E4M3 || kvCacheDataType == FP4_E2M1);
            if (independentExport) {
                auto pack = PreparePDExport(reference);
                if (!pack) throw std::runtime_error("missing independent GPU export");
                // Use another live request on the producer while packing a
                // long prefix. The two paths must not share GPU worker state.
                ResponseContext next;
                const bool overlap = length == 4097;
                if (overlap) {
                    next.Init(block_cnt, dataType, kvCacheDataType);
                    next.allTokens.assign(128, 17);
                    next.generationConfig.input_token_length = next.inputTokens = 128;
                    OnResponseContextCreated(&next);
                    if (!TryAdmitResponseContext(&next)) throw std::runtime_error("overlap window admission failed");
                }
                auto result = std::async(std::launch::async, std::move(pack));
                if (overlap) {
                    std::vector<float> pos(128);
                    std::iota(pos.begin(), pos.end(), 0.f);
                    isIntermediateChunkedPrefill = true;
                    Forward(Data(FLOAT32, {1,128}, std::vector<float>(128,17)), Data(), Data(FLOAT32, {1,128}, pos),
                            next.pastKeyValues, next.generationConfig);
                    isIntermediateChunkedPrefill = false;
                    OnResponseContextRemoved(&next);
                }
                auto async = result.get();
                if (async.metadata != message.metadata || async.buffers.size() != message.buffers.size())
                    throw std::runtime_error("independent GPU export changed the wire format");
                for (size_t i = 0; i < message.buffers.size(); ++i) {
                    std::vector<uint8_t> a(message.buffers[i].Size()), b(async.buffers[i].Size());
                    message.buffers[i].Read(a.data(), 0, a.size());
                    async.buffers[i].Read(b.data(), 0, b.size());
                    if (a != b) throw std::runtime_error("independent GPU export changed KV bytes");
                }
                message = std::move(async);
            }
            imported.allTokens.push_back(42);
            if (kvmem || (dp > 1 && length != 257 && (draft || dp == ranks))) {
                // Dropping an unsubmitted reservation must return every page.
                auto abandoned = destination.PreparePDReceive(imported); abandoned.reset();
                auto receive = destination.PreparePDReceive(imported);
                wire = message;
                fastkv::Message request; std::future<fastkv::Message> result;
                if (!client.TrySubmit(server.Address(), request, result, {}, {},
                        [receive](const fastkv::Bytes &m, const std::vector<size_t> &sizes) { return receive->Targets(m, sizes); },
                        {}, [receive] { receive->FinishPrivateReceive(); }))
                    throw std::runtime_error("PD test admission failed");
                auto arrived = result.get();
                size_t span = 0;
                for (const auto &source : wire.buffers) {
                    std::vector<uint8_t> expectedBytes(source.Size()), actualBytes(source.Size());
                    source.Read(expectedBytes.data(), 0, source.Size());
                    size_t offset = 0;
                    while (offset < source.Size()) {
                        if (span >= arrived.buffers.size() || arrived.buffers[span].Size() > source.Size() - offset)
                            throw std::runtime_error("PD receive span coverage mismatch");
                        const auto &buffer = arrived.buffers[span++];
                        buffer.Read(actualBytes.data() + offset, 0, buffer.Size()); offset += buffer.Size();
                    }
                    if (expectedBytes != actualBytes) throw std::runtime_error("PD receive bytes differ");
                }
                if (span != arrived.buffers.size()) throw std::runtime_error("PD receive spans left over");
                size_t host = 0;
                for (const auto &buffer : arrived.buffers) if (buffer.Kind() == fastkv::MemoryKind::Host) host += buffer.Size();
                if (kvmem != bool(host)) throw std::runtime_error("PD final storage kind mismatch");
                arrived.buffers.clear(); // Only receiver-owned storage survives until publication.
                receive->Commit(imported);
            } else {
                // Exercise the ordinary transport placement path too. Logical
                // rank IDs must land each draft shard on its receiving GPU.
                wire = message;
                auto devices = destination.PDRequestDevices(imported);
                fastkv::ReceivePlacement placement = [devices](const fastkv::Bytes &metadata,
                                                            const std::vector<size_t> &sizes) {
                    return PDReceivePlacement(metadata, sizes.size(), devices);
                };
                fastkv::Message request; std::future<fastkv::Message> future;
                if (!client.TrySubmit(server.Address(), request, future, {}, {}, {}, placement))
                    throw std::runtime_error("PD placement submission failed");
                auto arrived = future.get();
                auto locations = PDReceivePlacement(wire.metadata, wire.buffers.size(), devices);
                for (size_t i = 0; i < arrived.buffers.size(); ++i) {
                    if (arrived.buffers[i].Device() != locations[i]) throw std::runtime_error("PD wrong destination group");
                    std::vector<uint8_t> before(wire.buffers[i].Size()), after(before.size());
                    wire.buffers[i].Read(before.data(), 0, before.size());
                    arrived.buffers[i].Read(after.data(), 0, after.size());
                    if (before != after) throw std::runtime_error("PD group wire bytes differ");
                }
                destination.ImportPDState(imported, arrived);
                if (dp > 1) {
                    imported.preTokens = length;
                    auto restored = destination.ExportPDState(imported);
                    if (restored.metadata != wire.metadata || restored.buffers.size() != wire.buffers.size())
                        throw std::runtime_error("PD imported state layout differs");
                    for (size_t i = 0; i < restored.buffers.size(); ++i) {
                        std::vector<uint8_t> before(wire.buffers[i].Size()), after(restored.buffers[i].Size());
                        wire.buffers[i].Read(before.data(), 0, before.size());
                        restored.buffers[i].Read(after.data(), 0, after.size());
                        if (before != after) throw std::runtime_error("PD imported group state bytes differ");
                    }
                }
            }
            imported.preTokens = length;
            if (draft) {
                auto original = draftContexts.at(&reference.pastKeyValues);
                auto restored = draftContexts.at(&imported.pastKeyValues);
                if (length == 1 && dp == 1) {
                    PDStateWriter writer;
                    ExportDraftPDState(writer, *original, length);
                    auto state = PDStatePayload(writer.Finish(PDDevices()));
                    for (int failure = 0; failure < 3; ++failure) {
                        auto invalid = state;
                        if (failure < 2) invalid.metadata[failure ? 8 : 0] ^= 0x40;
                        else invalid.buffers.pop_back();
                        bool rejected = false;
                        try {
                            PDStateReader reader(invalid);
                            ImportDraftPDState(reader, length);
                        } catch (const std::exception &) { rejected = true; }
                        if (!rejected) throw std::runtime_error("invalid PD draft state was accepted");
                    }
                }
                auto read = [](Data value) {
                    if (value.dims.empty()) return std::vector<uint8_t>{};
                    value.ToDevice(CPU);
                    return std::vector<uint8_t>(value.cpuData, value.cpuData + value.GetBytes());
                };
                for (bool graph : {false, true, true}) {
                    SetCudaGraph(graph);
                    const auto expected = read(RunDraft(42, *original));
                    if (read(RunDraft(42, *restored)) != expected)
                        throw std::runtime_error("PD restored draft backbone differs");
                }
                if (read(original->prefixHidden) != read(restored->prefixHidden))
                    throw std::runtime_error("PD restored draft checkpoint tail differs");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                const int draftLaunches = verifyGraphLaunches;
#endif
                for (int replay = 0; replay < 2; ++replay) {
                    Data batch;
                    if (!RunDraftBatch({42,42}, {original.get(),restored.get()}, batch))
                        throw std::runtime_error("PD restored draft lost its batch path");
                    auto bytes = read(std::move(batch));
                    if (bytes.size() % 2 || !std::equal(bytes.begin(), bytes.begin()+bytes.size()/2,
                                                       bytes.begin()+bytes.size()/2))
                        throw std::runtime_error("PD restored draft batch rows differ");
                }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                if (verifyGraphLaunches == draftLaunches)
                    throw std::runtime_error("PD restored draft batch did not replay a graph");
#endif
            }
            // Both eager and captured decode must read the restored Indexer,
            // FP4 scales and the SWA ring at the same logical positions.
            for (int step = 0; step < 3; ++step) {
                SetCudaGraph(step != 0);
                Data token(FLOAT32, {1, 1}, {float(42 + step)}), pos(FLOAT32, {1, 1}, {float(length + step)});
                std::vector<float> expected, actual;
                Forward(token, Data(), pos, reference.pastKeyValues, reference.generationConfig, LastTokensManager(), &expected);
                destination.Forward(token, Data(), pos, imported.pastKeyValues, imported.generationConfig, LastTokensManager(), &actual);
                if (expected.empty() || actual.size() != expected.size() ||
                    !std::all_of(actual.begin(), actual.end(), [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("PD restored logits invalid");
                if (kvmem) RequireCloseLogits(actual.data(), expected, "PD KVMem logits differ");
                else if (expected != actual) throw std::runtime_error("PD restored logits differ");
            }
            if (draft) {
                auto original = draftContexts.at(&reference.pastKeyValues);
                auto restored = draftContexts.at(&imported.pastKeyValues);
                original->random.seed(123); restored->random.seed(123);
                int anchor = 45;
                for (int topK : {1, 0}) {
                    reference.generationConfig.output_logits = imported.generationConfig.output_logits = false;
                    reference.generationConfig.output_token_limit = imported.generationConfig.output_token_limit = 128;
                    reference.generationConfig.top_k = imported.generationConfig.top_k = topK;
                    reference.generationConfig.top_p = imported.generationConfig.top_p = .9f;
                    reference.generationConfig.temperature = imported.generationConfig.temperature = .8f;
                    for (int step = 0; step < 12 || !original->pending.empty(); ++step) {
                        Data token(FLOAT32,{1,1},{float(anchor)}), pos(FLOAT32,{1,1},{float(original->committed)});
                        int expected = Forward(token,Data(),pos,reference.pastKeyValues,reference.generationConfig);
                        int actual = Forward(token,Data(),pos,imported.pastKeyValues,imported.generationConfig);
                        if (expected != actual || original->committed != restored->committed ||
                            original->pending != restored->pending || original->accepted != restored->accepted)
                            throw std::runtime_error("PD restored speculative sampling or commit differs");
                        anchor = expected;
                    }
                }
                if (!original->rounds || !original->proposed)
                    throw std::runtime_error("PD test did not execute speculative verification");
            }
            if (independentExport) {
                // Imported state remains live. A mirrored root and leaf own
                // only one page reference on the source GPU.
                const Data &root = reference.pastKeyValues.front().first;
                const Data &leaf = *root.multiDeviceDatas.at(PDRequestDevices(reference).front());
                auto *pool = leaf.pagedKVCacheData;
                const int page = leaf.pageIndex.at(0), refs = pool->pageRefCount.at(page);
                std::weak_ptr<void> window = root.kvStorageOwner;
                if (window.expired()) throw std::runtime_error("missing source window lease");
                std::async(std::launch::async, [&] { ReleasePDExportSources(reference); }).get();
                if (!window.expired() || pool->pageRefCount.at(page) != refs - 1 || !root.multiDeviceDatas.empty())
                    throw std::runtime_error("finished export did not release its source exactly once");
            }
            OnResponseContextRemoved(&reference);
            destination.OnResponseContextRemoved(&imported);
        }
        if (kvmem) {
            std::vector<std::unique_ptr<ResponseContext>> references(4), restored(4);
            std::vector<int> past{127, 257, 2050, 4097};
            for (int row = 0; row < 4; ++row) {
                for (auto *group : {&references, &restored}) {
                    auto &c = (*group)[row]; c.reset(new ResponseContext());
                    c->Init(block_cnt, dataType, kvCacheDataType);
                    c->generationConfig.top_k = 1; c->generationConfig.output_logits = true;
                    c->generationConfig.input_token_length = past[row] + 1;
                    c->generationConfig.output_token_limit = 16;
                    for (int i = 0; i < past[row]; ++i) c->allTokens.push_back((i * 17 + row + 3) % 251);
                    c->inputTokens = past[row] + 1;
                    (group == &references ? *this : destination).OnResponseContextCreated(c.get());
                }
                auto &reference = *references[row]; auto &actual = *restored[row];
                std::vector<float> ids(reference.allTokens.begin(), reference.allTokens.end()), positions(past[row]);
                std::iota(positions.begin(), positions.end(), 0.f);
                isIntermediateChunkedPrefill = true;
                Forward(Data(FLOAT32, {1,past[row]},ids),Data(),Data(FLOAT32,{1,past[row]},positions),
                        reference.pastKeyValues,reference.generationConfig);
                isIntermediateChunkedPrefill = false; reference.preTokens = past[row];
                wire = ExportPDState(reference); actual.allTokens.push_back(42);
                auto receive = destination.PreparePDReceive(actual);
                fastkv::Message request; std::future<fastkv::Message> result;
                if (!client.TrySubmit(server.Address(),request,result,{}, {},
                    [receive](const fastkv::Bytes &m,const std::vector<size_t> &sizes) { return receive->Targets(m,sizes); }))
                    throw std::runtime_error("batch PD receive admission");
                auto arrived = result.get(); receive->Commit(actual); actual.preTokens = past[row];
            }
            int step = 0;
            for (const std::vector<int> order : {std::vector<int>{3,0,2,1}, {1,3}, {1,0,3,2}}) {
                std::vector<float> ids;
                std::vector<Data> positions; positions.reserve(order.size());
                std::vector<Data *> pos;
                std::vector<std::pair<Data *,Data *>> caches;
                std::vector<GenerationConfig> configs;
                std::vector<std::vector<float>> expected(order.size()), actual(order.size());
                std::vector<std::vector<float> *> outputs;
                SetCudaGraph(false);
                for (size_t i = 0; i < order.size(); ++i) {
                    const int row = order[i]; ids.push_back(43 + row + step);
                    positions.emplace_back(FLOAT32,std::vector<int>{1,1},std::vector<float>{float(past[row])});
                    pos.push_back(&positions.back()); configs.push_back(restored[row]->generationConfig);
                    for (auto &pair : restored[row]->pastKeyValues) caches.emplace_back(&pair.first,&pair.second);
                    outputs.push_back(&actual[i]);
                    Forward(Data(FLOAT32,{1,1},{ids.back()}),Data(),positions.back(),references[row]->pastKeyValues,
                            references[row]->generationConfig,LastTokensManager(),&expected[i]);
                }
                SetCudaGraph(step != 0);
                destination.ForwardBatch(order.size(),Data(FLOAT32,{1,int(order.size())},ids),{},pos,
                    std::vector<int>(order.size(),1),caches,configs,LastTokensManager(),&outputs);
                for (size_t i = 0; i < order.size(); ++i) {
                    if (actual[i].size() != expected[i].size()) throw std::runtime_error("missing batch PD logits");
                    RequireCloseLogits(actual[i].data(),expected[i],"ragged PD KVMem batch logits");
                    ++past[order[i]];
                }
                ++step;
            }
            for (int row = 0; row < 4; ++row) {
                OnResponseContextRemoved(references[row].get());
                destination.OnResponseContextRemoved(restored[row].get());
            }
        }
        client.Stop(); server.Stop(); wire = {};
        std::cout << "NAIVE PD STATE PASS ranks=" << ranks << " dtype=" << kvCacheDataType << " kvmem=" << kvmem
                  << " max_relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
    }
    mutable int pagedRestores = 0, lastPrefixLength = 0;
    mutable bool failPrefixRestore = false;
    int hostRestores = 0;
    bool RestorePagedPrefixCacheExtra(ResponseContext *ctx, int length) const override {
        bool restored = NaiveN05FlashModel::RestorePagedPrefixCacheExtra(ctx, length);
        if (restored && failPrefixRestore) {
            failPrefixRestore = false;
            throw CudaWorkspaceExhausted("injected prefix allocation failure");
        }
        pagedRestores += restored;
        if (restored) lastPrefixLength = length;
        return restored;
    }
    bool TryRestoreHistoryCache(std::vector<int> &tokens, int &length) override {
        bool restored = NaiveN05FlashModel::TryRestoreHistoryCache(tokens, length);
        hostRestores += restored;
        return restored;
    }
    bool UseModelSpecificScheduler() const override { return !useRealScheduler; }
    void RunModelSpecificScheduler() override {}
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    void SharedPoolServingChecks(bool kvmem = true, bool batchPrefill = true) {
        maxBatch = 8; SetMaxTokens(7937); SetChunkedPrefillSize(128);
        KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 7937;
        cfg.residentTokens = 2048; cfg.prefillTokens = 128; cfg.hostBytes = 1ULL << 30;
        if (kvmem) {
            bool rejected = false;
            try { ConfigureKvMem(cfg); } catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected) throw std::runtime_error("pool smaller than one rounded request was accepted");
        }
        SetMaxTokens(8193); // The physical pool rounds down to complete pages.
        if (kvmem) ConfigureKvMem(cfg);
        else max_positions = cfg.maxTokens;
        WarmUp();
        if (kvmem && (tokensLimit != 8192 || GetPagedKVCacheManager(0, true)->maxPages != 64))
            throw std::runtime_error("independent pool allocation mismatch");
        if (!SupportsSharedPagedKVPool()) throw std::runtime_error("physical pool budget disabled");
        useRealScheduler = true; eos_token_id = -1; eos_token_ids.clear();
        if (batchPrefill) SetPrefillBatching(8192, 20);
        const int captures = verifyGraphCaptures;
        auto run = [&](const std::vector<std::vector<int>> &prompts, int count,
                       std::vector<std::vector<int>> *sampled = nullptr) {
            std::vector<int> handles;
            std::vector<std::vector<std::vector<float>>> output(prompts.size());
            if (sampled) sampled->resize(prompts.size());
            for (const auto &tokens : prompts) {
                GenerationConfig gen; gen.top_k = 1; gen.output_logits = true;
                gen.input_token_length = tokens.size(); gen.output_token_limit = count;
                handles.push_back(LaunchResponseTokens(tokens, gen));
            }
            for (size_t row = 0; row < handles.size(); ++row) {
                for (int step = 0; step < count; ++step) {
                    output[row].emplace_back();
                    const int token = FetchResponseLogits(handles[row], output[row].back());
                    if (token < 0)
                        throw std::runtime_error("shared pool truncated a response");
                    if (sampled) (*sampled)[row].push_back(token);
                }
                std::vector<float> unused;
                if (FetchResponseLogits(handles[row], unused) != -1)
                    throw std::runtime_error("shared pool completion failed");
            }
            return output;
        };
        std::vector<int> prefix(6144);
        for (int i = 0; i < (int)prefix.size(); ++i) prefix[i] = i * 3 % 251;
        SetSaveHistoryChat(true);
        run({prefix}, 1);
        std::vector<std::vector<int>> forks(8, prefix);
        for (int i = 0; i < 8; ++i) forks[i].push_back(240 + i);
        const int hits = pagedRestores;
        largestDecodeBatch = 0;
        std::vector<std::vector<int>> sharedTokens;
        const auto shared = run(forks, 132, &sharedTokens); // Nearly fills the physical pool.
        if (pagedRestores - hits != 8)
            throw std::runtime_error("physical pool double-counted shared prefixes");
        if (largestDecodeBatch.load() != 8)
            throw std::runtime_error("shared prefixes did not decode as a full batch");
        // Larger suffixes require queuing even though all eight prefixes hit.
        // Rejected candidates must release references and restore them later.
        std::vector<std::vector<int>> queuedTokens;
        const auto queued = run(forks, 384, &queuedTokens);
        SetSaveHistoryChat(false);
        for (int row = 0; row < 8; ++row) {
            // Compare identical histories. Independent greedy runs can choose
            // different near-tied tokens and diverge after many decode steps.
            for (int step : {0, 1, 126, 127, 131}) {
                auto input = forks[row];
                input.insert(input.end(), sharedTokens[row].begin(), sharedTokens[row].begin() + step);
                auto cold = run({input}, 1);
                RequireCloseLogits(shared[row][step].data(), cold[0][0], "shared pool logits");
            }
            auto input = forks[row];
            input.insert(input.end(), queuedTokens[row].begin(), queuedTokens[row].end() - 1);
            auto cold = run({input}, 1);
            RequireCloseLogits(queued[row].back().data(), cold[0][0], "queued prefix logits");
        }
        std::vector<std::vector<int>> independent(8, std::vector<int>(2048));
        for (int row = 0; row < 8; ++row)
            for (int i = 0; i < 2048; ++i) independent[row][i] = (i * 3 + row) % 251;
        std::vector<std::vector<int>> pressureTokens;
        const auto pressured = run(independent, 256, &pressureTokens);
        for (int row = 0; row < 8; ++row) {
            for (int step : {0, 127, 128, 255}) {
                auto input = independent[row];
                input.insert(input.end(), pressureTokens[row].begin(), pressureTokens[row].begin() + step);
                auto cold = run({input}, 1);
                RequireCloseLogits(pressured[row][step].data(), cold[0][0], "pool pressure logits");
            }
        }
        run({std::vector<int>(7936, 7)}, 1); // Exactly reaches input + output limit.
        GenerationConfig overlong; overlong.output_token_limit = 1;
        if (FetchResponseTokens(LaunchResponseTokens(std::vector<int>(7937, 7), overlong)) != -2)
            throw std::runtime_error("shared pool exceeded the per-request context limit");
        if (verifyGraphCaptures != captures) throw std::runtime_error("shared pool recaptured graphs");
        ShutdownRuntime();
        std::cout << (kvmem ? "KVMEM POOL PASS max_relative=" : "GPU POOL PASS max_relative=") << largestLogitRelative
                  << " max_abs=" << largestLogitAbsolute << std::endl;
    }
#endif
    void DraftPrefillOracle(bool pd = false) {
        SetSaveHistoryChat(false);
        auto scores = [&](DraftContext &context) {
            Data hidden = RunDraft(17, context), head = RunDraftHead(hidden), owned(head);
            ToDataType(owned, FLOAT32); owned.ToDevice(DataDevice::CPU);
            return std::vector<float>((float *)owned.cpuData, (float *)owned.cpuData + owned.Count(0));
        };
        int checks = 0;
        for (int count : pd ? std::vector<int>{2, 4} : std::vector<int>{2, 4, 8, 16, 24}) {
            std::vector<std::unique_ptr<ResponseContext>> reference(count), actual(count);
            for (int i = 0; i < count; ++i) for (auto *group : {&reference, &actual}) {
                auto &ctx = (*group)[i]; ctx.reset(new ResponseContext());
                ctx->Init(block_cnt, dataType, kvCacheDataType);
                OnResponseContextCreated(ctx.get());
            }
            std::vector<int> past(count, 0);
            for (int round = 0; round < 3; ++round) {
                std::vector<float> packed;
                std::vector<int> lengths(count);
                std::vector<Data> positions(count);
                std::vector<Data *> pos;
                std::vector<GenerationConfig> configs(count);
                std::vector<std::pair<Data *, Data *>> caches;
                std::vector<std::vector<float>> expected(count), draftExpected(count), observed(count);
                std::vector<std::vector<float> *> outputs;
                for (int i = 0; i < count; ++i) {
                    // One-token cold prompts, unequal boundaries, and long
                    // append after a short prefill all share the same batch.
                    const int choices[] = {1, 31, 257, 1023};
                    lengths[i] = round == 0 ? choices[i % 4] : round == 1 ? 1 + i % 5 : 129;
                    if (pd && round == 1) lengths[i] = 1;
                    if (count == 2 && round == 0) lengths[i] = 1;
                    auto &config = configs[i];
                    config.input_token_length = past[i] + lengths[i];
                    config.output_token_limit = 32; config.output_logits = true;
                    config.top_k = 0; config.top_p = .95f; config.temperature = 0.7f + .1f * (i % 4);
                    std::vector<float> ids(lengths[i]), coords(lengths[i]);
                    for (int j = 0; j < lengths[i]; ++j) {
                        ids[j] = ((past[i] + j) * 7 + i * 13) % 251; coords[j] = past[i] + j;
                    }
                    positions[i].CopyFrom(Data(FLOAT32, {1, lengths[i]}, coords));
                    Forward(Data(FLOAT32, {1, lengths[i]}, ids), Data(), positions[i], reference[i]->pastKeyValues,
                        config, LastTokensManager(), &expected[i]);
                    draftExpected[i] = scores(*draftContexts.at(&reference[i]->pastKeyValues));
                    packed.insert(packed.end(), ids.begin(), ids.end());
                    pos.push_back(&positions[i]); outputs.push_back(&observed[i]);
                    for (auto &layer : actual[i]->pastKeyValues) caches.emplace_back(&layer.first, &layer.second);
                }
                auto actualConfigs = configs;
                if (pd) for (auto &config : actualConfigs) {
                    config.output_logits = false;
                    config.top_k = 1;
                    config.output_token_limit = 1;
                }
                isIntermediateChunkedPrefill = pd;
                ForwardBatch(count, Data(FLOAT32, {1, (int)packed.size()}, packed), {}, pos, lengths,
                    caches, actualConfigs, LastTokensManager(), &outputs);
                isIntermediateChunkedPrefill = false;
                for (int i = 0; i < count; ++i) {
                    past[i] += lengths[i];
                    if (!pd) {
                        if (observed[i].size() != expected[i].size()) throw std::runtime_error("prefill logits count");
                        RequireCloseLogits(observed[i].data(), expected[i], "batched prefill target logits");
                    } else if (!observed[i].empty()) throw std::runtime_error("PD prefill unexpectedly produced logits");
                    auto draft = draftContexts.at(&actual[i]->pastKeyValues);
                    if (!draft || draft->committed != past[i] || !draft->pending.empty() || draft->rounds)
                        throw std::runtime_error("batched prefill draft position or pending queue");
                    auto actualDraft = scores(*draft);
                    RequireCloseLogits(actualDraft.data(), draftExpected[i], "batched prefill draft logits");
                    ++checks;
                }
            }
            if (pd) for (int i = 0; i < count; ++i) {
                GenerationConfig config;
                config.output_logits = true; config.input_token_length = past[i] + 1;
                std::vector<float> expected, observed;
                Data ids(FLOAT32, {1, 1}, {17}), pos(FLOAT32, {1, 1}, {(float)past[i]});
                Forward(ids, Data(), pos, reference[i]->pastKeyValues, config, LastTokensManager(), &expected);
                Forward(ids, Data(), pos, actual[i]->pastKeyValues, config, LastTokensManager(), &observed);
                if (observed.size() != expected.size()) throw std::runtime_error("PD tail logits count");
                RequireCloseLogits(observed.data(), expected, "PD tail target continuation logits");
            }
            if (pd && count == 2) {
                // The first two verify rows of request 0 can emit only token 7.
                // Request 1 is already past its minimum. Compare the boundary
                // and bonus rows against an independent scalar forward.
                std::vector<GenerationConfig> configs(count);
                std::vector<float> ids(count, 17);
                std::vector<std::pair<Data *, Data *>> caches;
                for (int i = 0; i < count; ++i) {
                    auto &cfg = configs[i];
                    cfg.top_k = 1; cfg.output_token_limit = 16; cfg.input_token_length = past[i] + 1;
                    cfg.output_token_least = i ? 1 : 3;
                    for (int token = 0; token < 256; ++token) if (token != 7) cfg.stop_token_ids.insert(token);
                    for (auto &layer : actual[i]->pastKeyValues) caches.emplace_back(&layer.first, &layer.second);
                }
                for (int step = 0; step < 4; ++step) {
                    std::vector<Data> positions(count); std::vector<Data *> pos;
                    std::vector<int> oracle(count);
                    for (int i = 0; i < count; ++i) {
                        positions[i].CopyFrom(Data(FLOAT32,{1,1},{float(past[i]+1+step)}));
                        pos.push_back(&positions[i]);
                        oracle[i] = Forward(Data(FLOAT32,{1,1},{ids[i]}), Data(), positions[i],
                                            reference[i]->pastKeyValues, configs[i], LastTokensManager());
                    }
                    auto got = ForwardBatch(count, Data(FLOAT32,{1,count},ids), {}, pos, std::vector<int>(count,1),
                                            caches, configs, LastTokensManager());
                    if (got != oracle || (step < 2 && got[0] != 7))
                        throw std::runtime_error("batched min_tokens changed greedy output");
                    ids.assign(got.begin(), got.end());
                }
            }
            for (auto *group : {&reference, &actual}) for (auto &ctx : *group) OnResponseContextRemoved(ctx.get());
        }
        // Cancellation before the first forward leaves only an ownership entry.
        ResponseContext cancelled; cancelled.Init(block_cnt, dataType, kvCacheDataType);
        OnResponseContextCreated(&cancelled); OnResponseContextRemoved(&cancelled);
        if (draftContexts.count(&cancelled.pastKeyValues)) throw std::runtime_error("cancelled prefill retained draft owner");
        std::cout << "DSPARK PREFILL ORACLE PASS pd=" << pd << " cases=" << checks
                  << " max_relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
    }

    void DraftPrefixChecks(bool sparse = false, bool batching = false, bool scheduled = false) {
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        inspectDraftPrefixAllocations = true;
#endif
        draftEnabled = canDoConcurrentForward = true;
        draftLayers = 2; draftBlock = 7; draftTokens = 3;
        draftHeads = 8; draftKvHeads = 2; draftHeadDim = 32; draftWindow = 1024;
        draftConfidenceThreshold = 0; draftTargetLayers = {0, 1};
        AddDraftTestWeights(weight, draftLayers, draftKvHeads, 256, true);
        maxBatch = batching ? 48 : 16; SetMaxTokens(131072); SetChunkedPrefillSize(batching ? 8192 : 1024);
        if (scheduled) SetChunkedPrefillSize(1024);
        if (batching && !SetPrefillBatching(4096, 20, 4, 24, 1))
            throw std::runtime_error("DSpark rejected existing prefill options");
        if (scheduled && !SetPrefillScheduling(false, 48, true, 1, 1))
            throw std::runtime_error("DSpark rejected scheduled chunks");
        if (sparse) {
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 8192; cfg.residentTokens = 8192;
            cfg.prefillTokens = 1024; cfg.hostBytes = 1ULL << 30; ConfigureKvMem(cfg);
        }
        SetSaveHistoryChat(true);
        WarmUp();
        if (batching) DraftPrefillOracle();
        useRealScheduler = true; eos_token_id = -1; eos_token_ids.clear();
        NaiveN05GraphTestAccess::CheckDraftWarmup(*this);
        auto &prefixPool = NaiveN05GraphTestAccess::DraftPrefixPool(*this);
        if (!prefixPool || prefixPool->draftStorage.size() != size_t(ranks))
            throw std::runtime_error("draft checkpoints are not distributed across TP ranks");
        int prefixSlots = 0;
        for (const auto &shard : prefixPool->draftStorage)
            if (!shard.dims.empty()) prefixSlots += shard.dims.front();
        size_t draftBytes = 0;
        for (int rank = 0; rank < ranks; ++rank) {
            auto &shard = prefixPool->draftStorage[rank];
            const size_t expected = size_t(PrefixPool::DraftShardSlots(prefixSlots, rank, ranks)) *
                prefixPool->draftSlotBytes;
            if (shard.GetBytes() != expected || (expected && shard.dataDeviceIds != std::vector<int>{rank}))
                throw std::runtime_error("draft checkpoint shard budget or device mismatch");
            draftBytes += shard.GetBytes();
        }
        if (draftBytes != size_t(prefixSlots) * prefixPool->draftSlotBytes)
            throw std::runtime_error("draft checkpoint sharding lost or duplicated slots");
        for (int length : {127, 1023, 4097}) {
            PrefixSnapshots snapshots;
            for (int rank = 0; rank < ranks; ++rank) {
                auto snapshot = std::make_shared<PrefixSnapshot>();
                snapshot->pool = prefixPool; snapshot->slot = prefixPool->slots.Take(0);
                if (snapshot->slot < 0) throw std::runtime_error("draft checkpoint slots exhausted"); snapshots.push_back(snapshot);
                const int rows = std::min(length, draftWindow - 1);
                std::vector<uint16_t> expected(size_t(rows) * embed_dim), actual(expected.size());
                for (size_t i = 0; i < expected.size(); ++i)
                    expected[i] = Float32ToBFloat16RNEBits(std::sin((i + rank * 7 + length) * .019f));
                auto &shard = prefixPool->DraftShard(snapshot->slot);
                FastllmCudaSetDevice(shard.dataDeviceIds.front());
                FastllmCudaCopyFromHostToDevice((uint8_t *)shard.cudaData + prefixPool->DraftOffset(snapshot->slot),
                                               expected.data(), expected.size() * sizeof(uint16_t));
                auto restored = CreateDraftContext();
                RestoreDraftPrefix(*snapshot, length, *restored);
                FastllmCudaCopyFromDeviceToHost(actual.data(), restored->prefixHidden.cudaData,
                                               actual.size() * sizeof(uint16_t));
                if (actual != expected || restored->committed != length)
                    throw std::runtime_error("distributed draft checkpoint changed normalized inputs or position");
            }
        }
        auto prompt = [](int length, int salt = 0) {
            std::vector<int> result(length);
            for (int i = 0; i < length; ++i) result[i] = (i * 3 + salt) % 251;
            return result;
        };
        auto infer = [&](const std::vector<int> &tokens, std::vector<float> &logits) {
            GenerationConfig cfg; cfg.top_k = 1; cfg.output_logits = true;
            cfg.output_token_limit = 1; cfg.input_token_length = tokens.size();
            int handle = LaunchResponseTokens(tokens, cfg);
            if (FetchResponseLogits(handle, logits) < 0) throw std::runtime_error("draft prefix request failed");
            std::vector<float> unused;
            if (FetchResponseLogits(handle, unused) >= 0) throw std::runtime_error("draft prefix did not finish");
        };
        inspectDraftPrefix = true;
        for (int length : {127, 128, 1023, 1024, 1151, 1152, 2048, 2113, 4097}) {
            SetSaveHistoryChat(false); SetSaveHistoryChat(true);
            const auto tokens = prompt(length);
            std::vector<float> cold, hot;
            infer(tokens, cold); const auto draft = observedDraft;
            if (draft.empty() || std::any_of(draft.begin(), draft.end(), [](float x) { return !std::isfinite(x); }))
                throw std::runtime_error("cold draft logits are non-finite at prefix " + std::to_string(length));
            const int before = pagedRestores;
            infer(tokens, hot);
            if (length > 128 && (pagedRestores != before + 1 ||
                lastPrefixLength != (length - 1) / GetPageLen() * GetPageLen()))
                throw std::runtime_error("draft prefix did not restore a complete checkpoint");
            RequireCloseLogits(hot.data(), cold, "draft prefix target logits");
            if (observedDraft.empty() || observedDraft.size() != draft.size())
                throw std::runtime_error("draft prefix probabilities missing");
            RequireCloseLogits(observedDraft.data(), draft, "restored draft logits");
            auto fork = tokens; fork.back() = (fork.back() + 13) % 251; fork.push_back(252);
            infer(fork, hot); const auto forkDraft = observedDraft;
            SetSaveHistoryChat(false); infer(fork, cold);
            RequireCloseLogits(hot.data(), cold, "forked speculative target logits");
            if (forkDraft.empty() || observedDraft.empty())
                throw std::runtime_error("fork draft logits missing at length " + std::to_string(length) +
                    " hot=" + std::to_string(forkDraft.size()) + " cold=" + std::to_string(observedDraft.size()));
            RequireCloseLogits(forkDraft.data(), observedDraft, "forked draft logits");
        }
        inspectDraftPrefix = false;
        // Exercise actual speculative verification across a page boundary,
        // with independent request lengths, shared prefixes and request churn.
        auto batch = [&](const std::vector<std::vector<int>> &prompts, bool sampled = false) {
            std::vector<int> handles;
            for (const auto &tokens : prompts) {
                GenerationConfig cfg; cfg.top_k = sampled ? 0 : 1;
                // Different completion lengths repeatedly shrink the TP draft
                // graph's request tuple while other sampled requests continue.
                cfg.output_token_limit = sampled ? 48 + (int)(handles.size() % 4) * 17 : 20;
                cfg.temperature = 1.f; cfg.top_p = .95f;
                cfg.input_token_length = tokens.size();
                handles.push_back(LaunchResponseTokens(tokens, cfg));
            }
            std::vector<std::vector<int>> result(handles.size());
            for (size_t i = 0; i < handles.size(); ++i) {
                int token;
                while ((token = FetchResponseTokens(handles[i])) >= 0) result[i].push_back(token);
                if (result[i].size() != (sampled ? 48 + i % 4 * 17 : 20))
                    throw std::runtime_error("speculative prefix batch ended early");
            }
            return result;
        };
        for (int proposed : {1, 3, 5, 7}) for (int count : {1, 2, 8, 16}) {
            draftTokens = proposed;
            std::vector<std::vector<int>> prompts;
            for (int i = 0; i < count; ++i) prompts.push_back(prompt(2040 + i % 4, i % 3));
            SetSaveHistoryChat(false); SetSaveHistoryChat(true);
            batch(prompts); const int before = pagedRestores;
            auto hot = batch(prompts);
            if (pagedRestores - before != count) throw std::runtime_error("concurrent draft prefix miss");
            SetSaveHistoryChat(false); auto cold = batch(prompts);
            for (int row = 0; row < count; ++row) if (hot[row] != cold[row]) {
                // Different prefill GEMM shapes can round near-tied BF16 logits
                // differently (also with FP8 KV). Compare the same teacher-forced
                // history at the first divergence, never unrelated continuations.
                size_t first = 0;
                while (hot[row][first] == cold[row][first]) ++first;
                auto probe = prompts[row];
                probe.insert(probe.end(), hot[row].begin(), hot[row].begin() + first);
                SetSaveHistoryChat(true); batch({prompts[row]});
                std::vector<float> h, c; infer(probe, h);
                SetSaveHistoryChat(false); infer(probe, c);
                RequireCloseLogits(h.data(), c, "speculative prefix first divergence");
                for (const auto *values : {&h, &c}) {
                    const float best = *std::max_element(values->begin(), values->end());
                    const float ulp = std::ldexp(1.f, std::ilogb(std::fabs(best)) - 7);
                    for (int token : {hot[row][first], cold[row][first]})
                        if (best - values->at(token) > 2 * ulp + 1e-7f)
                            throw std::runtime_error("speculative cached batch changed a non-tied greedy token");
                }
                std::cout << "DSPARK PREFIX near_tie batch=" << count << " draft=" << proposed
                          << " row=" << row << " token=" << first << std::endl;
            }
            std::cout << "DSPARK PREFIX batch=" << count << " draft=" << proposed << " pass\n";
        }
        // Grow and reuse proposal/acceptance arenas after a block7/prefix3
        // warmup. Stochastic acceptance naturally produces ragged verify groups.
        for (int proposed : {3, 5, 7, 3}) for (int count : {2, 8, 16}) {
            draftTokens = proposed;
            std::vector<std::vector<int>> prompts;
            for (int i = 0; i < count; ++i) prompts.push_back(prompt(2040 + i % 4, i % 3));
            SetSaveHistoryChat(false); SetSaveHistoryChat(true);
            batch(prompts, true); const int before = pagedRestores;
            batch(prompts, true);
            if (pagedRestores - before != count) throw std::runtime_error("sampled draft prefix miss");
        }
        ShutdownRuntime();
        if (batching && !batchedPrefills) throw std::runtime_error("prefill batching was never exercised");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        SetIdleDraftContexts({});
        inspectDraftPrefixAllocations = false;
        std::lock_guard<std::mutex> guard(draftPrefixAllocationMutex);
        if (!draftPrefixAllocations.empty())
            throw std::runtime_error("DSpark leaked " + std::to_string(draftPrefixAllocations.size()) +
                                     " prefill hidden allocations after request teardown");
#endif
        std::cout << "DSPARK PREFIX PASS target/draft logits, forks, page rollback, batches and draft lengths"
                  << " max_relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
    }

    void HistoryServingChecks(bool graph = true, bool sparse = false) {
        maxBatch = 32; SetMaxTokens(262144); SetChunkedPrefillSize(128);
        if (sparse) {
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 7937;
            cfg.residentTokens = 2048; cfg.prefillTokens = 128; cfg.hostBytes = 1ULL << 30;
            ConfigureKvMem(cfg);
        }
        WarmUp();
        useRealScheduler = true;
        eos_token_id = -1; eos_token_ids.clear();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int captures = verifyGraphCaptures;
#endif
        auto infer = [&](const std::vector<int> &tokens, int count,
                         std::vector<std::vector<float>> &logits) {
            GenerationConfig cfg;
            cfg.top_k = 1; cfg.output_logits = true;
            cfg.output_token_limit = count;
            cfg.input_token_length = tokens.size();
            int handle = LaunchResponseTokens(tokens, cfg);
            std::vector<int> sampled;
            for (int i = 0; i < count; ++i) {
                logits.emplace_back();
                int token = FetchResponseLogits(handle, logits.back());
                if (token < 0) throw std::runtime_error("prefix response ended early");
                sampled.push_back(token);
            }
            std::vector<float> unused;
            if (FetchResponseLogits(handle, unused) >= 0)
                throw std::runtime_error("prefix response did not end");
            return sampled;
        };
        for (int prefix : {128, 256, 2048, 4096}) {
            SetSaveHistoryChat(false); SetSaveHistoryChat(true);
            std::vector<int> tokens(prefix);
            for (int i = 0; i < prefix; ++i) tokens[i] = i * 3 % 251;
            std::vector<std::vector<float>> uninterrupted, restored;
            auto sampled = infer(tokens, 2, uninterrupted);
            tokens.push_back(sampled[0]);
            const int gpuBefore = pagedRestores;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            const int before = verifyGraphLaunches;
#endif
            infer(tokens, 1, restored);
            if (pagedRestores != gpuBefore + 1 || hostRestores != 0)
                throw std::runtime_error("resident prefix did not use GPU state");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            if (graph && (verifyGraphLaunches - before != ranks || verifyGraphCaptures != captures))
                throw std::runtime_error("restored prefix did not replay its prepared graph");
#endif
            if (restored[0] != uninterrupted[1])
                throw std::runtime_error("restored serving graph changed logits");
            // A partial TP page hit must recompute, never restore a host copy.
            auto *pool = GetPagedKVCacheManager(0, true);
            std::vector<int> pressure;
            for (int i = 0; i < pool->maxPages; ++i) pressure.push_back(pool->GetUnusedPageIndex(true));
            pool->ReleasePageIndices(pressure);
            std::vector<std::vector<float>> fallback;
            infer(tokens, 1, fallback);
            if (hostRestores != 0 || pagedRestores != gpuBefore + 1)
                throw std::runtime_error("partial TP prefix was incorrectly reused");
            RequireCloseLogits(fallback[0].data(), uninterrupted[1], "evicted prefix logits");
        }
        // More than five independent conversations must retain usable GPU
        // prefixes. Check exact repeats and forks within a page against cold
        // prefill, exercising the saved SWA boundary and unaligned suffixes.
        SetSaveHistoryChat(false); SetSaveHistoryChat(true);
        std::vector<std::vector<int>> prompts(50, std::vector<int>(1024));
        for (int i = 0; i < 50; ++i) {
            for (int j = 0; j < 1024; ++j) prompts[i][j] = (i * 7 + j * 3) % 251;
            std::vector<std::vector<float>> unused;
            infer(prompts[i], 1, unused);
        }
        const int hits = pagedRestores;
        for (auto tokens : prompts) {
            std::vector<std::vector<float>> hot;
            infer(tokens, 1, hot);
        }
        if (pagedRestores - hits != 50) throw std::runtime_error("GPU prefix lost one of 50 conversations");
        // Fill the bounded window pool beyond capacity while full DSA pages
        // remain resident. An evicted window must force safe recomputation.
        for (int i = 0; i < 130; ++i) {
            auto tokens = prompts.front(); tokens[0] = 252; tokens[1] = i;
            std::vector<std::vector<float>> unused;
            infer(tokens, 1, unused);
        }
        std::vector<int> residentPages;
        GetPagedKVCacheManager(0, true)->Query(prompts.front(), residentPages);
        if ((int)residentPages.size() * GetPageLen() < (int)prompts.front().size())
            throw std::runtime_error("window pressure test also evicted full DSA pages");
        const int beforePressure = pagedRestores;
        std::vector<std::vector<float>> evicted, coldPressure;
        infer(prompts.front(), 1, evicted);
        if (pagedRestores != beforePressure)
            throw std::runtime_error("evicted SWA window was reused");
        SetSaveHistoryChat(false);
        infer(prompts.front(), 1, coldPressure);
        RequireCloseLogits(evicted[0].data(), coldPressure[0], "window pool eviction logits");
        SetSaveHistoryChat(true);
        for (int boundary : {127, 128, 767, 768, 800, 895, 896, 1023, 1024}) {
            auto tokens = prompts.back();
            tokens.resize(boundary);
            tokens.push_back(252);
            std::vector<std::vector<float>> hot, cold;
            infer(tokens, 1, hot);
            SetSaveHistoryChat(false);
            infer(tokens, 1, cold);
            RequireCloseLogits(hot[0].data(), cold[0], "forked prefix logits");
            SetSaveHistoryChat(true);
            std::vector<std::vector<float>> unused;
            infer(prompts.back(), 1, unused);
        }
        // More pending forks than hot slots: the shared immutable prefix must
        // not consume a private slot until admission. Each fork then appends
        // different tokens without changing its siblings' pages or Indexer.
        SetSaveHistoryChat(false); SetSaveHistoryChat(true);
        std::vector<int> shared(3072);
        for (int i = 0; i < (int)shared.size(); ++i) shared[i] = i * 3 % 251;
        std::vector<std::vector<float>> seed;
        infer(shared, 1, seed);
        const int forkCount = sparse ? maxBatch + 8 : 16, forkSteps = 4, beforeForks = pagedRestores;
        std::vector<int> forks;
        std::vector<std::vector<int>> forkPrompts(forkCount);
        std::vector<std::vector<std::vector<float>>> forkLogits(forkCount);
        for (int row = 0; row < forkCount; ++row) {
            auto &prompt = forkPrompts[row]; prompt = shared;
            prompt.push_back(252); prompt.push_back(row);
            GenerationConfig cfg; cfg.top_k = 1; cfg.output_logits = true;
            cfg.output_token_limit = forkSteps; cfg.input_token_length = prompt.size();
            forks.push_back(LaunchResponseTokens(prompt, cfg));
        }
        for (int row = 0; row < forkCount; ++row) {
            for (int step = 0; step < forkSteps; ++step) {
                forkLogits[row].emplace_back();
                if (FetchResponseLogits(forks[row], forkLogits[row].back()) < 0)
                    throw std::runtime_error("shared prefix fork ended early");
            }
            std::vector<float> unused;
            if (FetchResponseLogits(forks[row], unused) >= 0)
                throw std::runtime_error("shared prefix fork did not end");
        }
        if (pagedRestores - beforeForks != forkCount)
            throw std::runtime_error("shared prefix fork missed resident pages");
        SetSaveHistoryChat(false);
        for (int row = 0; row < forkCount; ++row) {
            std::vector<std::vector<float>> cold;
            infer(forkPrompts[row], forkSteps, cold);
            for (int step = 0; step < forkSteps; ++step)
                RequireCloseLogits(forkLogits[row][step].data(), cold[step], "shared prefix concurrent logits row=" + std::to_string(row) + " step=" + std::to_string(step));
        }
        // Capture a boundary during decode, then resume its output prefix.
        SetSaveHistoryChat(false); SetSaveHistoryChat(true);
        auto tokens = prompts.front(); tokens.resize(240);
        std::vector<std::vector<float>> decoded, resumed;
        auto sampled = infer(tokens, 18, decoded);
        tokens.insert(tokens.end(), sampled.begin(), sampled.begin() + 17);
        const int beforeResume = pagedRestores;
        infer(tokens, 1, resumed);
        if (pagedRestores != beforeResume + 1 || lastPrefixLength != 256 || hostRestores != 0)
            throw std::runtime_error("decode checkpoint was not reusable");
        RequireCloseLogits(resumed[0].data(), decoded[17], "decode checkpoint logits");
        // A failure after restoring SWA must affect only this request, and its
        // partial allocation must be released before a later cache hit.
        failPrefixRestore = true;
        GenerationConfig failedConfig;
        failedConfig.top_k = 1; failedConfig.output_token_limit = 1;
        int failedHandle = LaunchResponseTokens(tokens, failedConfig);
        if (FetchResponseTokens(failedHandle) != -2 || failPrefixRestore)
            throw std::runtime_error("prefix allocation error was not isolated");
        std::vector<std::vector<float>> recovered;
        infer(tokens, 1, recovered);
        if (recovered != resumed)
            throw std::runtime_error("prefix allocation failure changed the next request");
        // Ragged requests cross the same page on different decode steps, with
        // several checkpoints submitted together on each rank. Every saved
        // window must restore its own request after the batch has finished.
        SetSaveHistoryChat(false); SetSaveHistoryChat(true);
        const int batchSize = 16, outputs = 40;
        std::vector<std::vector<int>> batchPrompts(batchSize), batchTokens(batchSize);
        std::vector<std::vector<float>> batchLastLogits(batchSize);
        std::vector<int> handles;
        for (int row = 0; row < batchSize; ++row) {
            auto &prompt = batchPrompts[row];
            prompt.resize(232 + (row % 4) * 4);
            for (int j = 0; j < (int)prompt.size(); ++j) prompt[j] = (row * 7 + j * 3) % 251;
            GenerationConfig cfg;
            cfg.top_k = 1; cfg.output_logits = true;
            cfg.output_token_limit = outputs; cfg.input_token_length = prompt.size();
            handles.push_back(LaunchResponseTokens(prompt, cfg));
        }
        for (int step = 0; step < outputs; ++step) for (int row = 0; row < batchSize; ++row) {
            auto &logits = batchLastLogits[row];
            logits.clear();
            int token = FetchResponseLogits(handles[row], logits);
            if (token < 0) throw std::runtime_error("batched prefix response ended early");
            batchTokens[row].push_back(token);
        }
        for (int handle : handles) {
            std::vector<float> unused;
            if (FetchResponseLogits(handle, unused) >= 0)
                throw std::runtime_error("batched prefix response did not end");
        }
        for (int row = 0; row < batchSize; ++row) {
            auto prompt = batchPrompts[row];
            prompt.insert(prompt.end(), batchTokens[row].begin(), batchTokens[row].end() - 1);
            const int beforeHit = pagedRestores;
            std::vector<std::vector<float>> hot;
            infer(prompt, 1, hot);
            if (pagedRestores != beforeHit + 1 || lastPrefixLength != 256 || hostRestores != 0)
                throw std::runtime_error("batched decode checkpoint was not reusable");
            RequireCloseLogits(hot[0].data(), batchLastLogits[row], "batched decode checkpoint logits");
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (verifyGraphCaptures != captures) throw std::runtime_error("prefix serving recaptured a graph");
#endif
        std::cout << "TP GPU PREFIX PASS ranks=" << ranks << " graph=" << graph
                  << " max_relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
    }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    void CudaSamplingChecks(int dp = 1) {
        {
            const int rows = 6, vocab = 257;
            std::vector<float> values(rows * vocab, -20.f);
            std::vector<GenerationConfig> cs(rows);
            LastTokensManager history(rows, 64);
            for (int row = 0; row < rows; ++row) {
                values[row * vocab + 3] = 10.f;
                values[row * vocab + 7] = row == 0 ? 8.f : 4.f;
                values[row * vocab + 9] = 2.f;
                cs[row].top_k = 1; cs[row].temperature = 0;
            }
            for (int row = 0; row < 3; ++row) {
                cs[row].repeat_penalty = 2.f; history.units[row].Push(3);
                if (row) history.units[row].Push(3);
                if (row == 2) cs[row].last_n = 0;
                if (!SelectLogits(cs[row]).cudaLogits)
                    throw std::runtime_error("penalty requested host logits");
            }
            cs[3].top_k = 50; cs[3].temperature = .8f; cs[3].tool_call_allowed_token_ids = {9};
            cs[4].tool_call_allowed_token_ids = {3,9};
            auto mask = std::make_shared<std::vector<uint32_t>>((vocab+31)/32,0);
            (*mask)[0]=(1u<<7)|(1u<<9);cs[4].tool_call_token_mask=mask;
            auto minimum=cs[5];minimum.output_token_least=8;
            if (!SelectLogits(minimum).cudaLogits || !SelectLogits(cs[3]).cudaLogits)
                throw std::runtime_error("constraint requested host logits");
            Data logits(FLOAT32,{rows,vocab},values);logits.ToDevice(CUDA,std::vector<int>{0},true);
            auto actual=SampleCudaLogits(logits,cs,&history);
            if (actual!=std::vector<int>({7,7,3,9,9,3}) || logits.dataDevice!=CUDA)
                throw std::runtime_error("GPU penalty/allow-list/greedy semantics");
            // Row 1 must still read its own repeated-token history after skipping row 0.
            for (int row : {0, 2, 5}) cs[row].prefill_chunk_remaining = 1;
            Data mixed(FLOAT32,{rows,vocab},values); mixed.ToDevice(CUDA,std::vector<int>{0},true);
            if (SampleCudaLogits(mixed,cs,&history)!=std::vector<int>({0,7,0,9,9,0}))
                throw std::runtime_error("GPU mixed prefill sampling lost the original row indices");
        }
        // Exercise partial mask words and mixed masked/unmasked rows without
        // involving sampling (an empty support is valid for this mask API).
        {
            const int rows = 5, vocab = 259;
            std::vector<float> values(rows * vocab);
            std::iota(values.begin(), values.end(), 0.0f);
            std::vector<GenerationConfig> configs(rows);
            for (int row = 1; row < rows; ++row) {
                auto mask = std::make_shared<std::vector<uint32_t>>((vocab + 31) / 32, 0);
                for (int id = 0; id < vocab; ++id)
                    if (row == 1 || (row == 2 && id == vocab - 1) || (row == 3 && id % 3 == 0))
                        (*mask)[id / 32] |= uint32_t(1) << (id % 32);
                configs[row].tool_call_token_mask = mask;
            }
            Data cpu(FLOAT32, {rows, vocab}, values), gpu(cpu);
            gpu.ToDevice(CUDA, {0}, true);
            ApplyToolTokenMasks(cpu, configs); ApplyToolTokenMasks(gpu, configs);
            gpu.ToDevice(CPU);
            for (int i = 0; i < rows * vocab; ++i)
                if (((float *)cpu.cpuData)[i] != ((float *)gpu.cpuData)[i])
                    throw std::runtime_error("batched CPU/GPU tool masks differ");
        }
        // Compare empirical GPU probabilities with the existing CPU sampling
        // oracle, with a different temperature/top-p for each group of rows.
        const int vocab = 256, groups = 6, repeats = 4096;
        std::vector<float> values(groups * repeats * vocab);
        std::vector<GenerationConfig> configs(groups * repeats);
        std::vector<std::vector<float>> expected(groups);
        for (int group = 0; group < groups; ++group) {
            auto &cfg = configs[group * repeats];
            cfg.top_k = vocab; cfg.temperature = .6f + .3f * (group % 3);
            cfg.top_p = group < 3 ? .73f : 1.0f;
            std::vector<float> base(vocab);
            for (int token = 0; token < vocab; ++token)
                base[token] = -.25f * ((token * 73) % vocab);
            expected[group] = SpeculativeDistribution(base.data(), vocab, cfg, LastTokensUnit());
            for (int i = 0; i < repeats; ++i) {
                int row = group * repeats + i;
                configs[row] = cfg;
                std::copy(base.begin(), base.end(), values.begin() + row * vocab);
            }
        }
        Data probabilities(FLOAT32, {groups * repeats, vocab}, values);
        probabilities.ToDevice(DataDevice::CUDA, {0}, true);
        inspectGpuSampling = true;
        auto sampled = SampleCudaLogits(probabilities, configs);
        if (sampledGpuLogitsByDevice.at(0) != values) throw std::runtime_error("input logits changed");
        inspectGpuSampling = false;
        for (int group = 0; group < groups; ++group) {
            std::vector<int> counts(vocab);
            for (int row = group * repeats; row < (group + 1) * repeats; ++row) {
                int token = sampled[row];
                if (token < 0 || token >= vocab || expected[group][token] <= 0)
                    throw std::runtime_error("GPU draw outside CPU nucleus support");
                ++counts[token];
            }
            for (int token = 0; token < vocab; ++token)
                if (std::abs((double)counts[token] / repeats - expected[group][token]) > .035)
                    throw std::runtime_error("GPU sampling frequency differs from CPU distribution");
        }
        GenerationConfig cfg; cfg.top_k = vocab; cfg.top_p = .95f;
        if (!SelectLogits(cfg).cudaSampling || SelectLogits(cfg, true).cudaSampling ||
            !SupportsCudaRejectionSampling(cfg))
            throw std::runtime_error("incorrect ordinary/speculative sampling selection");
        for (int k : {1, 4, 50}) {
            cfg.top_k = k;
            if (!SelectLogits(cfg).cudaSampling || SelectLogits(cfg, true).cudaSampling ||
                SupportsCudaRejectionSampling(cfg) != (k > 1))
                throw std::runtime_error("finite top-k GPU selection unavailable");
        }
        cfg.top_k = vocab;
        if (!SupportsCudaRejectionSampling(cfg)) throw std::runtime_error("unrestricted GPU rejection sampling disabled");
        cfg.output_token_limit = 32; cfg.input_token_length = 3;
        maxBatch = 128; SetMaxTokens(131072);
        if (dp > 1) ConfigureAttentionParallel(dp);
        WarmUp();
        int captures = verifyGraphCaptures, checks = 0;
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<Cache> actual(48), reference(48);
        std::vector<int> past(48, 3);
        auto checkLogits = [&](const std::vector<std::vector<float>> &expectedRows,
                               const std::vector<GenerationConfig> &cs, int calls, bool fallback) {
            std::map<int, std::vector<float>> expectedDevices;
            for (size_t row = 0; row < expectedRows.size(); ++row) {
                const int device = dp > 1 && !fallback ? actual[row][0].first.dataDeviceIds.front() : 0;
                auto &values = expectedDevices[device];
                for (int id = 0; id < vocab; ++id)
                    values.push_back(cs[row].AllowsToolToken(id) ? expectedRows[row][id] : -INFINITY);
            }
            if (gpuSamplingCalls != calls + (int)expectedDevices.size() || sampledGpuLogitsByDevice != expectedDevices)
                throw std::runtime_error("DP sampling logits/masks differ from CPU reference or use wrong owners");
        };
        inspectGpuSampling = true;
        for (int row = 0; row < 48; ++row) {
            for (int layer = 0; layer < block_cnt; ++layer) {
                actual[row].emplace_back(Data(BFLOAT16), Data(BFLOAT16));
                reference[row].emplace_back(Data(BFLOAT16), Data(BFLOAT16));
            }
            if (dp > 1) for (auto *cache : {&actual[row], &reference[row]}) {
                std::vector<std::pair<Data *, Data *>> roots;
                for (auto &pair : *cache) roots.emplace_back(&pair.first, &pair.second);
                // Include empty GPU0 and skewed groups in short batches.
                NaiveN05GraphTestAccess::InitDPCache(*this, roots, (row + 1) % dp);
            }
            Data ids(FLOAT32, {1, 3}, {float(row + 1), 2, 3});
            Data positions(FLOAT32, {1, 3}, {0, 1, 2});
            auto ref = cfg; ref.output_logits = true;
            std::vector<float> logits;
            Forward(ids, Data(), positions, reference[row], ref, LastTokensManager(), &logits);
            int calls = gpuSamplingCalls;
            sampledGpuLogitsByDevice.clear();
            Forward(ids, Data(), positions, actual[row], cfg);
            const int device = dp > 1 ? actual[row][0].first.dataDeviceIds.front() : 0;
            if (gpuSamplingCalls != calls + 1 || sampledGpuLogitsByDevice.at(device) != logits)
                throw std::runtime_error("prefill GPU sampling logits differ from full CPU output");
            ++checks;
        }
        for (int rows : {1, 4, 5, 7, 9, 16, 31, 39, 41, 44, 48, 40, 1}) {
            if (ranks == 1 && rows != 1) continue;
            std::vector<Data> positions(rows);
            std::vector<Data *> pos;
            std::vector<float> ids;
            std::vector<std::pair<Data *, Data *>> a, r;
            std::vector<GenerationConfig> cs(rows, cfg), refs(rows, cfg);
            std::vector<std::vector<float>> expectedRows(rows);
            std::vector<std::vector<float> *> outputs;
            for (int row = 0; row < rows; ++row) {
                ids.push_back(float((past[row] * 3 + row) % 251));
                positions[row].CopyFrom(Data(FLOAT32, {1, 1}, {float(past[row])}));
                pos.push_back(&positions[row]); outputs.push_back(&expectedRows[row]);
                cs[row].temperature = .5f + .3f * (row % 4); cs[row].top_p = .7f + .07f * (row % 4);
                if (dp > 1 && row % 4 != 0) {
                    auto mask = std::make_shared<std::vector<uint32_t>>((vocab + 31) / 32, 0);
                    for (int id = 0; id < vocab; ++id)
                        if (id % 7 == row % 7) (*mask)[id / 32] |= uint32_t(1) << (id % 32);
                    cs[row].tool_call_token_mask = mask;
                    if (row % 3 == 0) cs[row].top_k = 1;
                }
                refs[row] = cs[row]; refs[row].output_logits = true;
                for (int layer = 0; layer < block_cnt; ++layer) {
                    a.emplace_back(&actual[row][layer].first, &actual[row][layer].second);
                    r.emplace_back(&reference[row][layer].first, &reference[row][layer].second);
                }
            }
            Data input(FLOAT32, {1, rows}, ids);
            int calls = gpuSamplingCalls, launches = verifyGraphLaunches;
            sampledGpuLogitsByDevice.clear();
            const bool fallback = dp > 1 && rows == 40;
            if (fallback) NaiveN05GraphTestAccess::SamplingCapacity(*this) = 0;
            std::vector<int> tokens;
            if (rows == 1) {
                Forward(input, Data(), positions[0], reference[0], refs[0], LastTokensManager(), &expectedRows[0]);
                tokens.push_back(Forward(input, Data(), positions[0], actual[0], cs[0]));
            } else {
                ForwardBatch(rows, input, {}, pos, std::vector<int>(rows, 1), r, refs, LastTokensManager(), &outputs);
                tokens = ForwardBatch(rows, input, {}, pos, std::vector<int>(rows, 1), a, cs);
            }
            if (fallback) NaiveN05GraphTestAccess::SamplingCapacity(*this) = maxBatch;
            checkLogits(expectedRows, cs, calls, fallback);
            for (int row = 0; row < rows; ++row) {
                if (!cs[row].AllowsToolToken(tokens[row])) throw std::runtime_error("GPU sampling violated tool mask");
                auto distribution = SpeculativeDistribution(expectedRows[row].data(), vocab, cs[row], LastTokensUnit());
                if (distribution[tokens[row]] <= 0) {
                    // FlashInfer retains probability ties at the top-k/top-p
                    // boundary; the CPU oracle breaks ties by token ID.
                    float boundary = INFINITY;
                    for (int id = 0; id < vocab; ++id)
                        if (distribution[id] > 0) boundary = std::min(boundary, expectedRows[row][id]);
                    if (expectedRows[row][tokens[row]] != boundary)
                        throw std::runtime_error("GPU sampling outside reference support: batch=" +
                            std::to_string(rows) + " row=" + std::to_string(row) + " token=" +
                            std::to_string(tokens[row]) + " score=" + std::to_string(expectedRows[row][tokens[row]]) +
                            " boundary=" + std::to_string(boundary));
                }
            }
            if (ranks > 1 && verifyGraphLaunches - launches != ranks * 2) {
                std::cerr << "rows=" << rows << " launches=" << verifyGraphLaunches - launches
                          << " expected=" << ranks * 2 << std::endl;
                throw std::runtime_error("CUDA sampling lost serving graph replay");
            }
            for (int row = 0; row < rows; ++row) ++past[row];
            ++checks;
        }
        inspectGpuSampling = false;
        if (verifyGraphCaptures != captures) throw std::runtime_error("sampling parameter change recaptured graph");
        std::cout << "CUDA SAMPLING PASS ranks=" << ranks << " dp=" << dp << " draws=" << sampled.size()
                  << " model_checks=" << checks << " no_recapture=1" << std::endl;
    }
    void ServingGraphInvalidationChecks() {
        maxBatch = 4; SetMaxTokens(16384); WarmUp();
        const int captures = verifyGraphCaptures;
        std::vector<std::pair<Data, Data>> cache;
        for (int layer = 0; layer < block_cnt; ++layer) cache.emplace_back(Data(BFLOAT16), Data(BFLOAT16));
        GenerationConfig config;
        config.top_k = 1; config.repeat_penalty = 1;
        config.input_token_length = 3; config.output_token_limit = 32;
        int past = 0;
        auto run = [&](int rows) {
            std::vector<float> ids(rows), positions(rows);
            for (int i = 0; i < rows; ++i) { ids[i] = (past + i) * 3 % 251; positions[i] = past + i; }
            Forward(Data(FLOAT32, {1, rows}, ids), Data(), Data(FLOAT32, {1, rows}, positions), cache, config);
            past += rows;
        };
        run(3);
        const int before = verifyGraphLaunches;
        run(1);
        if (verifyGraphLaunches - before != ranks) throw std::runtime_error("initial serving graph did not replay");
        const int launches = verifyGraphLaunches;
        // An incompatible setting can first be observed on a prefill call.
        // Restoring it must not revive a graph whose resources may have moved.
        SetMoeAtype(FLOAT16); run(2);
        SetMoeAtype(BFLOAT16); run(1);
        if (verifyGraphCaptures != captures || verifyGraphLaunches != launches)
            throw std::runtime_error("incompatible serving graph was revived");
        std::cout << "SERVING INVALIDATION PASS" << std::endl;
    }
    void ServingGraphChecks(bool padding = false, bool ragged = false, bool large = false, bool pipeline = false) {
        // An unaligned admission limit must still prepare the padded endpoint.
        // Run graph/reference sequentially so both obey that request limit.
        maxBatch = large ? 401 : ragged ? 32 : padding ? 47 : 16;
        SetChunkedPrefillSize(4096);
        SetMaxTokens(large ? 4194304 : ragged ? 65536 : padding ? 1048576 : 262144);
        WarmUp();
        if (!verifyGraphCaptures) throw std::runtime_error("serving warmup captured no graphs");
        const int captures = verifyGraphCaptures;
        int checks = 0, replayed = 0, eager = 0;
        for (int prefix : (ragged ? std::vector<int>{254, 3070} : std::vector<int>{3, 254, 2046, 4094})) {
            using Cache = std::vector<std::pair<Data, Data>>;
            const int requests = large ? maxBatch : ragged ? 9 : padding ? 47 : 8;
            std::vector<std::vector<std::vector<float>>> capturedLogits;
            std::vector<std::vector<std::vector<int>>> capturedMetadata;
            for (bool graph : {true, false}) {
                std::vector<Cache> actual(requests);
                std::vector<int> past(requests, prefix);
                if (ragged) {
                    // Cross the short-attention boundary with live lengths 255, 256 and 1023.
                    // The longer case also exceeds pool / 16 while fitting the total budget.
                    past[0] += prefix == 254 ? 768 : 3072;
                    ++past[1];
                }
                GenerationConfig config;
                config.input_token_length = prefix;
                config.output_token_limit = 64;
                config.top_k = 1; config.repeat_penalty = 1; config.output_logits = true;
                auto prefill = [&](Cache &cache, int row) {
                    for (int i = 0; i < block_cnt; ++i) cache.emplace_back(Data(BFLOAT16), Data(BFLOAT16));
                    const int length = past[row];
                    std::vector<float> ids(length), positions(length);
                    for (int i = 0; i < length; ++i) { ids[i] = (i * 3 + row) % 251; positions[i] = i; }
                    Forward(Data(FLOAT32, {1, length}, ids), Data(), Data(FLOAT32, {1, length}, positions), cache, config);
                };
                SetCudaGraph(graph);
                for (int row = 0; row < requests; ++row) prefill(actual[row], row);
                int step = 0;
                const std::vector<int> counts = large ? std::vector<int>{257, 263, 399, 400, 401, 256, 8} : ragged ? std::vector<int>{9, 8, 1, 9, 7, 9, 3, 9} : padding
                    ? std::vector<int>{5, 7, 9, 15, 17, 31, 33, 39, 41, 44, 47, 40, 46, 1, 43}
                    : std::vector<int>{8, 4, 3, 2, 1, 4, 8, 7, 8};
                for (int count : counts) {
                    std::vector<int> order(count);
                    for (int row = 0; row < count; ++row) order[row] = step % 2 ? requests - 1 - row : row;
                    std::vector<float> ids;
                    std::vector<Data> positions(count);
                    std::vector<Data *> pos;
                    std::vector<std::pair<Data *, Data *>> caches;
                    std::vector<std::vector<float>> logits(count);
                    std::vector<std::vector<float> *> outputs;
                    for (int row = 0; row < count; ++row) {
                        int sequence = order[row];
                        ids.push_back((past[sequence] * 3 + sequence) % 251);
                        positions[row].CopyFrom(Data(FLOAT32, {1, 1}, {(float)past[sequence]}));
                        pos.push_back(&positions[row]); outputs.push_back(&logits[row]);
                        for (auto &layer : actual[sequence]) caches.emplace_back(&layer.first, &layer.second);
                    }
                    const int before = verifyGraphLaunches;
                    ForwardBatch(count, Data(FLOAT32, {1, count}, ids), {}, pos, std::vector<int>(count, 1),
                                 caches, std::vector<GenerationConfig>(count, config), LastTokensManager(), &outputs);
                    int launched = verifyGraphLaunches - before;
                    if (launched != 0 && launched != ranks) throw std::runtime_error("partial-rank serving replay");
                    if (graph && (padding || large) && !failVerifyInstantiate && (prefix == 3 || prefix == 4094) && launched != ranks)
                        throw std::runtime_error("padded serving batch did not replay");
                    if (graph && ragged && !failVerifyInstantiate && launched != ranks)
                        throw std::runtime_error("ragged serving batch did not replay");
                    if (graph) { if (launched) ++replayed; else ++eager; }
                    std::vector<std::vector<int>> metadata;
                    for (int row = 0; row < count; ++row) {
                        if (!graph) RequireCloseLogits(capturedLogits[step][row].data(), logits[row],
                                                       "serving graph changed logits");
                        int sequence = order[row]; ++past[sequence];
                        for (int layer = 0; layer < block_cnt; ++layer)
                        for (int part = 0; part < 2; ++part) {
                            auto &a = part ? actual[sequence][layer].second : actual[sequence][layer].first;
                            metadata.push_back(a.dims);
                            for (int rank = 0; rank < ranks; ++rank)
                                metadata.push_back(a.multiDeviceDatas.at(rank)->dims);
                        }
                        if (!graph) ++checks;
                    }
                    if (graph) {
                        capturedLogits.push_back(std::move(logits));
                        capturedMetadata.push_back(std::move(metadata));
                    }
                    else if (capturedMetadata[step] != metadata)
                        throw std::runtime_error("serving KV metadata mismatch");
                    if (verifyGraphCaptures != captures) throw std::runtime_error("serving recaptured a graph");
                    ++step;
                }
            }
        }
        SetCudaGraph(true);
        // Exercise the owned scheduler's cached validation plan at a real
        // allocation boundary: unlimited generation reserves only the prompt.
        GenerationConfig growing;
        growing.top_k = pipeline ? weight["lm_head.weight"].dims[0] : 1;
        growing.top_p = 1.0f;
        growing.temperature = pipeline ? 1e-4f : 1.0f;
        growing.repeat_penalty = 1;
        growing.input_token_length = 126; growing.output_token_limit = -1;
        std::vector<int> prompt(126), expectedTokens;
        std::vector<float> ids(126), positions(126);
        for (int i = 0; i < 126; ++i) { prompt[i] = (i * 3) % 251; ids[i] = prompt[i]; positions[i] = i; }
        std::vector<std::pair<Data, Data>> reference;
        for (int layer = 0; layer < block_cnt; ++layer) reference.emplace_back(Data(BFLOAT16), Data(BFLOAT16));
        if (pipeline) {
            // Compare full teacher-forced logits, not independent random draws.
            // Request RNG identities also let this oracle follow compaction.
            growing.temperature = .7f; growing.top_p = .95f;
            SetCudaGraph(true); eos_token_id = -1; eos_token_ids.clear(); useRealScheduler = true;
            SetPrefillBatching(16, 20);
            struct RowSample { int token; std::vector<float> logits; };
            std::vector<std::map<uint64_t, std::map<uint64_t, RowSample>>> histories;
            const int vocab = weight["lm_head.weight"].dims[0];
            for (int count : {1, 3, 5, 9, 16}) {
                pipelineLogits.clear(); inspectPipelineLogits = true;
                std::vector<int> handles, limits;
                for (int row = 0; row < count; ++row) {
                    growing.output_token_limit = count == 1 ? 64 : 32 + (row % 3) * 4;
                    limits.push_back(growing.output_token_limit);
                    handles.push_back(LaunchResponseTokens(prompt, growing));
                }
                for (size_t row = 0; row < handles.size(); ++row) {
                    for (int i = 0; i < limits[row]; ++i)
                        if (FetchResponseTokens(handles[row]) < 0) throw std::runtime_error("pipeline ended early");
                    if (FetchResponseTokens(handles[row]) != -1) throw std::runtime_error("pipeline exceeded output limit");
                }
                inspectPipelineLogits = false;
                std::map<uint64_t, std::map<uint64_t, RowSample>> history;
                for (const auto &snapshot : pipelineLogits) for (size_t row = 0; row < snapshot.seeds.size(); ++row) {
                    const uint64_t step = snapshot.offsets[row] >> 32;
                    if (step < 126) continue; // Padded row, initially offset zero.
                    auto &sequence = history[snapshot.seeds[row]];
                    if (sequence.count(step)) throw std::runtime_error("request RNG step was replayed");
                    sequence.emplace(step, RowSample{snapshot.tokens[row],
                        {snapshot.logits.begin() + row * vocab, snapshot.logits.begin() + (row + 1) * vocab}});
                }
                if (history.size() != (size_t)count) throw std::runtime_error("RNG identity changed during KV growth/compaction");
                for (const auto &sequence : history)
                    if (sequence.second.size() < 32) throw std::runtime_error("missing pipeline logits snapshots");
                histories.push_back(std::move(history));
            }
            ShutdownRuntime();
            SetCudaGraph(false); growing.output_logits = true;
            for (const auto &history : histories) for (const auto &sequence : history) {
                std::vector<std::pair<Data, Data>> expectedKv;
                for (int layer = 0; layer < block_cnt; ++layer) expectedKv.emplace_back(Data(BFLOAT16), Data(BFLOAT16));
                int previous = -1, step = 0;
                for (const auto &sample : sequence.second) {
                    if (sample.first != 126 + step) throw std::runtime_error("RNG step skipped after compaction");
                    std::vector<float> scores;
                    if (step == 0) Forward(Data(FLOAT32, {1, 126}, ids), Data(),
                        Data(FLOAT32, {1, 126}, positions), expectedKv, growing, LastTokensManager(), &scores);
                    else Forward(Data(FLOAT32, {1, 1}, {(float)previous}), Data(),
                        Data(FLOAT32, {1, 1}, {(float)(125 + step)}), expectedKv, growing, LastTokensManager(), &scores);
                    RequireCloseLogits(sample.second.logits.data(), scores,
                        "pipeline changed teacher-forced logits at step " + std::to_string(step));
                    previous = sample.second.token; ++step;
                }
            }
        } else {
        SetCudaGraph(false);
        int token = Forward(Data(FLOAT32, {1, 126}, ids), Data(), Data(FLOAT32, {1, 126}, positions), reference, growing);
        expectedTokens.push_back(token);
        for (int i = 0; i < 7; ++i) {
            token = Forward(Data(FLOAT32, {1, 1}, {(float)token}), Data(),
                            Data(FLOAT32, {1, 1}, {(float)(126 + i)}), reference, growing);
            expectedTokens.push_back(token);
        }
            SetCudaGraph(true); eos_token_id = -1; eos_token_ids.clear(); useRealScheduler = true;
        const int handle = LaunchResponseTokens(prompt, growing);
        for (int expected : expectedTokens)
            if (FetchResponseTokens(handle) != expected) throw std::runtime_error("scheduler KV growth changed tokens");
            AbortResponse(handle); ShutdownRuntime();
        }
        if (verifyGraphCaptures != captures) throw std::runtime_error("scheduler KV growth recaptured a graph");
        if ((!failVerifyInstantiate && replayed < (large ? 14 : ragged ? 8 : 20)) ||
            (failVerifyInstantiate && replayed != 0) || (!ragged && eager == 0))
            throw std::runtime_error("missing serving replay/fallback coverage");
        if (pipeline && (failPipelineCompose ? pipelineGraphLaunches != 0 : pipelineGraphLaunches == 0))
            throw std::runtime_error("unexpected GPU handoff activation/fallback");
        std::cout << "PIPELINE_GRAPH_LAUNCHES " << pipelineGraphLaunches << std::endl;
        std::cout << "SERVING GRAPH PASS logits=" << checks << " replayed=" << replayed
                  << " eager=" << eager << " serving_captures=" << verifyGraphCaptures - captures
                  << " relative_max=" << largestLogitRelative << std::endl;
    }
    void ServingPageGrowthChecks(bool sparse = false) {
        maxBatch = 8; SetMaxTokens(131072); SetChunkedPrefillSize(4096);
        if (sparse) {
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 7937;
            cfg.residentTokens = 2048; cfg.prefillTokens = 4096; cfg.hostBytes = 1ULL << 30;
            ConfigureKvMem(cfg);
        }
        WarmUp();
        const int captures = verifyGraphCaptures;
        std::vector<float> reference;
        std::exception_ptr error;
        std::atomic<bool> ready{false};
        int growthSteps = 0, retainedAfterPrefill = 0;
        // Exercise the owned-thread fast path, with identical teacher-forced
        // tokens and graph shapes. Invalidating every reference step retains
        // the full validation/allocation path as an exact numerical oracle.
        mainLoop = new std::thread([&]() {
            while (!ready.load()) std::this_thread::yield();
            try {
                for (bool forceValidation : {true, false}) {
                    std::vector<std::unique_ptr<ResponseContext>> contexts(8);
                    GenerationConfig config;
                    config.top_k = 1; config.repeat_penalty = 1; config.output_logits = true;
                    config.output_token_limit = 256;
                    std::vector<int> past(8);
                    auto prefill = [&](int row) {
                        contexts[row].reset(new ResponseContext());
                        contexts[row]->Init(block_cnt, dataType, kvCacheDataType);
                        OnResponseContextCreated(contexts[row].get());
                        auto &cache = contexts[row]->pastKeyValues;
                        past[row] = 3072 + row * 17;
                        std::vector<float> ids(past[row]), positions(past[row]);
                        for (int i = 0; i < past[row]; ++i) { ids[i] = (i * 3 + row) % 251; positions[i] = i; }
                        Forward(Data(FLOAT32, {1, past[row]}, ids), Data(),
                            Data(FLOAT32, {1, past[row]}, positions), cache, config);
                    };
                    for (int row = 0; row < 5; ++row) prefill(row);
                    size_t offset = 0;
                    for (int step = 0; step < 256; ++step) {
                        if (step == 16) for (int row = 5; row < 8; ++row) prefill(row);
                        if (step == 64) {
                            OnResponseContextRemoved(contexts[2].get());
                            contexts[2].reset();
                        }
                        if (step == 96) prefill(2);
                        std::vector<int> order;
                        for (int row = 0; row < 8; ++row) if (contexts[row]) order.push_back(row);
                        if (step & 1) std::reverse(order.begin(), order.end());
                        const int count = order.size();
                        std::vector<float> ids(count);
                        std::vector<Data> positions(count);
                        std::vector<Data *> pos;
                        std::vector<std::pair<Data *, Data *>> kv;
                        std::vector<std::vector<float>> logits(count);
                        std::vector<std::vector<float> *> output;
                        std::vector<GenerationConfig> configs(count, config);
                        std::vector<int> lengths(count, 1);
                        for (int row = 0; row < count; ++row) {
                            const int sequence = order[row];
                            ids[row] = (past[sequence] * 3 + sequence) % 251;
                            positions[row].CopyFrom(Data(FLOAT32, {1, 1}, {(float)past[sequence]}));
                            pos.push_back(&positions[row]); output.push_back(&logits[row]);
                            for (auto &layer : contexts[sequence]->pastKeyValues) kv.emplace_back(&layer.first, &layer.second);
                        }
                        if (forceValidation) NaiveN05GraphTestAccess::InvalidateAll(*this);
                        else {
                            bool growing = false;
                            for (int row : order) {
                                const auto &local = *contexts[row]->pastKeyValues[0].first.multiDeviceDatas.begin()->second;
                                growing |= past[row] >= (int)local.pageIndex.size() * local.pageLen;
                            }
                            growthSteps += growing;
                        }
                        if (!forceValidation && (step == 16 || step == 96)) {
                            int retained = NaiveN05PrefixCacheTestAccess::RetainedRows(*this, kv, configs, lengths);
                            const int expected = step == 16 ? 5 : 7;
                            if (retained != expected) throw std::runtime_error("prefill invalidated surviving decode rows");
                            retainedAfterPrefill += retained;
                        }
                        ForwardBatch(count, Data(FLOAT32, {1, count}, ids), {}, pos, lengths, kv,
                                     configs, LastTokensManager(), &output);
                        for (int row = 0; row < count; ++row) {
                            const int sequence = order[row];
                            if (forceValidation) reference.insert(reference.end(), logits[row].begin(), logits[row].end());
                            else for (float value : logits[row])
                                if (value != reference.at(offset++))
                                    throw std::runtime_error("paged growth changed logits");
                            ++past[sequence];
                            for (int layer = 0; layer < block_cnt; ++layer)
                            for (Data *root : {&contexts[sequence]->pastKeyValues[layer].first, &contexts[sequence]->pastKeyValues[layer].second})
                            for (auto &entry : root->multiDeviceDatas) {
                                const auto &local = *entry.second;
                                if (local.isPagedKVCache &&
                                    (local.dims[1] != past[sequence] || local.lastPageLen != (past[sequence] - 1) % local.pageLen + 1))
                                    throw std::runtime_error("paged growth metadata mismatch");
                            }
                        }
                    }
                    for (auto &context : contexts) if (context) OnResponseContextRemoved(context.get());
                }
            } catch (...) { error = std::current_exception(); }
        });
        ready.store(true);
        mainLoop->join(); delete mainLoop; mainLoop = nullptr;
        if (error) std::rethrow_exception(error);
        if (growthSteps < 8 || retainedAfterPrefill != 12 || verifyGraphCaptures != captures)
            throw std::runtime_error("paged growth coverage or graph capture changed");
        std::cout << "SERVING PAGE GROWTH PASS exact_logits=" << reference.size()
                  << " retained_after_prefill=" << retainedAfterPrefill << " growth_steps=" << growthSteps << " serving_captures=0" << std::endl;
    }
    std::vector<float> IndexerStorageRun(bool sharded, bool graph) {
        SetIndexerTPStorage(sharded);
        maxBatch = 4; SetMaxTokens(65536); SetChunkedPrefillSize(4096); WarmUp();
        struct AsyncCollectives {
            bool previous = FastllmCudaGetNcclForceSync();
            AsyncCollectives() { FastllmCudaSetNcclForceSync(false); }
            ~AsyncCollectives() { FastllmCudaSetNcclForceSync(previous); }
        } asyncCollectives;
        const int captures = verifyGraphCaptures, launches = verifyGraphLaunches;
        std::vector<float> result;
        GenerationConfig config;
        config.top_k = 1; config.repeat_penalty = 1; config.output_logits = true;
        config.output_token_limit = 160;
        std::vector<std::vector<std::pair<Data, Data>>> cache(4);
        std::vector<int> past(4);
        for (int row = 0; row < 4; ++row) {
            for (int layer = 0; layer < block_cnt; ++layer)
                cache[row].emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            // Chunk boundaries, the 2048 Indexer transition, and nonaligned
            // page ends all appear before the mixed-length decode batch.
            for (int length : {127, 129, 1791 + row * 19}) {
                std::vector<float> ids(length), positions(length), logits;
                for (int i = 0; i < length; ++i) {
                    positions[i] = past[row] + i;
                    ids[i] = ((past[row] + i) * 3 + row) % 251;
                }
                Forward(Data(FLOAT32, {1, length}, ids), Data(), Data(FLOAT32, {1, length}, positions),
                        cache[row], config, LastTokensManager(), &logits);
                result.insert(result.end(), logits.begin(), logits.end());
                past[row] += length;
            }
        }
        for (int step = 0; step < 136; ++step) {
            const int count = step % 4 + 1;
            std::vector<float> ids(count);
            std::vector<Data> positions(count);
            std::vector<Data *> pos;
            std::vector<std::pair<Data *, Data *>> kv;
            std::vector<std::vector<float>> logits(count);
            std::vector<std::vector<float> *> output;
            std::vector<GenerationConfig> configs(count, config);
            std::vector<int> lengths(count, 1), requests;
            for (int row = 0; row < count; ++row) {
                const int request = (step + row) % 4;
                requests.push_back(request);
                ids[row] = (past[request] * 3 + request) % 251;
                positions[row].CopyFrom(Data(FLOAT32, {1, 1}, {(float)past[request]}));
                pos.push_back(&positions[row]); output.push_back(&logits[row]);
                for (auto &layer : cache[request]) kv.emplace_back(&layer.first, &layer.second);
            }
            ForwardBatch(count, Data(FLOAT32, {1, count}, ids), {}, pos, lengths, kv,
                         configs, LastTokensManager(), &output);
            for (int row = 0; row < count; ++row) {
                result.insert(result.end(), logits[row].begin(), logits[row].end());
                ++past[requests[row]];
            }
        }
        for (int layer = 0; layer < block_cnt; ++layer) {
            const auto &key = cache[0][layer].first;
            const int owner = layer % ranks;
            const int ownerWidth = key.multiDeviceDatas.at(owner)->dims[2];
            const int tail = kvCacheDataType == FP8_E4M3 ? 144 : 72;
            const int indexWidth = key.multiDeviceDatas.at(owner)->kvCacheFp8Indexer ? tail : 128;
            for (int rank = 0; rank < ranks; ++rank) {
                const auto &local = *key.multiDeviceDatas.at(rank);
                const int expected = ownerWidth - (sharded && rank != owner ? indexWidth : 0);
                if (local.dims[2] != expected || !local.isPagedKVCache ||
                    local.pagedKVCacheData->dims.back() != expected)
                    throw std::runtime_error("Indexer shard cache width is incorrect");
            }
            const auto &weights = weight["model.layers." + std::to_string(layer) +
                ".self_attn.indexer.wq.weight"].multiDeviceDatas;
            if (weights.size() != (sharded ? 1 : ranks) || !weights.count(owner))
                throw std::runtime_error("Indexer weight copies were not reduced");
        }
        if (verifyGraphCaptures != captures || (graph && verifyGraphLaunches == launches))
            throw std::runtime_error("Indexer storage graph replay/capture mismatch");
        std::cout << "INDEXER STORAGE RUN shard=" << sharded << " graph=" << graph
                  << " logits=" << result.size() << " launches=" << verifyGraphLaunches - launches << std::endl;
        return result;
    }
    void RingGraphToggleChecks(bool initialGraph) {
        int checks = 0;
        const int captures = verifyGraphCaptures, launches = verifyGraphLaunches;
        // Direct initialization intentionally skips WarmUp. Toggling graph mode
        // must preserve cache layout without introducing a lazy runtime capture.
        const std::vector<bool> modes = {true, true, false, false, true, true, false, true};
        GenerationConfig config;
        config.top_k = 1; config.output_logits = true; config.output_token_limit = 64;
        for (int prefix : {126, 255, 707}) {
            std::vector<std::pair<Data, Data>> reference(2), candidate(2);
            config.input_token_length = prefix;
            auto forward = [&](std::vector<std::pair<Data, Data>> &kv, int past, int rows) {
                std::vector<float> ids(rows), positions(rows), logits;
                for (int i = 0; i < rows; ++i) { ids[i] = (past + i) * 3 % 251; positions[i] = past + i; }
                Data input(FLOAT32, {1, rows}, ids), pos(FLOAT32, {1, rows}, positions);
                Forward(input, Data(), pos, kv, config, LastTokensManager(), &logits);
                return logits;
            };
            // The first prefill fixes the layout. Subsequent changes to graph
            // execution must preserve it across wraps and eager fallback.
            SetCudaGraph(initialGraph);
            forward(reference, 0, prefix); forward(candidate, 0, prefix);
            std::vector<std::vector<float>> expected;
            for (int step = 0; step < (int)modes.size(); ++step)
                expected.push_back(forward(reference, prefix + step, 1));
            int past = prefix;
            for (int step = 0; step < (int)modes.size(); ++step) {
                const bool graph = modes[step];
                SetCudaGraph(graph);
                const int launches = verifyGraphLaunches;
                const auto actual = forward(candidate, past, 1);
                if (actual.size() != expected[step].size()) throw std::runtime_error("ring toggle logits missing");
                RequireCloseLogits(actual.data(), expected[step], "ring graph toggle logits");
                if (!graph && verifyGraphLaunches != launches)
                    throw std::runtime_error("ring toggle launched a disabled graph");
                ++past; ++checks;
            }
            for (int layer = 0; layer < 2; ++layer) for (bool value : {false, true}) {
                const auto &a = value ? candidate[layer].second : candidate[layer].first;
                const auto &e = value ? reference[layer].second : reference[layer].first;
                for (int device = 0; device < ranks; ++device) {
                    FastllmCudaSetDevice(device);
                    const Data &actual = *a.multiDeviceDatas.at(device), &expected = *e.multiDeviceDatas.at(device);
                    if (actual.dims != expected.dims) throw std::runtime_error("ring toggle KV shape mismatch");
                    const int rows = actual.dims[1], columns = actual.dims[2];
                    const bool ring = initialGraph && layer == 1;
                    const int storage = ring ? 128 : rows;
                    std::vector<uint16_t> av(storage * columns), ev(storage * columns);
                    FastllmCudaCopyFromDeviceToHost(av.data(), actual.cudaData, av.size() * sizeof(uint16_t));
                    FastllmCudaCopyFromDeviceToHost(ev.data(), expected.cudaData, ev.size() * sizeof(uint16_t));
                    std::vector<float> af(rows * columns), ef(rows * columns);
                    for (int row = 0; row < rows; ++row) for (int col = 0; col < columns; ++col) {
                        int offset = (ring ? ((past - rows + row) & 127) : row) * columns + col;
                        uint32_t x = uint32_t(av[offset]) << 16, y = uint32_t(ev[offset]) << 16;
                        std::memcpy(&af[row * columns + col], &x, 4);
                        std::memcpy(&ef[row * columns + col], &y, 4);
                    }
                    RequireCloseLogits(af.data(), ef, "ring graph toggle KV contents");
                    ++checks;
                }
            }
        }
        if (verifyGraphCaptures != captures || verifyGraphLaunches != launches)
            throw std::runtime_error("ring toggle captured or replayed an unprepared graph");
        std::cout << "SWA RING TOGGLE PASS initial_graph=" << initialGraph << " checks=" << checks
                  << " relative=" << largestLogitRelative << std::endl;
    }
#endif
    void FeatureGraphChecks() {
        preparingGraphs = draftCapturing = true; // Explicit operator preparation fixture.
        draftEnabled = true; // Exercise the draft target's feature graph lifecycle.
        draftTargetLayers = {0, 1};
        std::vector<std::vector<float>> expectedLogits;
        std::vector<std::map<int, std::vector<char>>> expectedHidden;
        for (bool graph : {false, true}) {
            SetCudaGraph(graph);
            std::vector<std::pair<Data, Data>> kv(2);
            GenerationConfig cfg;
            cfg.input_token_length = 12;
            cfg.output_token_limit = 64;
            int past = 0;
            for (int step = 0; step < 7; ++step) {
                int rows = step ? 1 : 12;
                std::vector<float> ids(rows), positions(rows);
                for (int i = 0; i < rows; ++i) {
                    ids[i] = (past + i) * 3 % 251;
                    positions[i] = past + i;
                }
                Data input(FLOAT32, {1, rows}, ids), pos(FLOAT32, {1, rows}, positions);
                TargetCapture capture;
    #ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                int before = verifyGraphLaunches;
    #endif
                Data logits = RunDraftTarget(input, pos, kv, cfg, capture);
                const float *values = (const float *)logits.cpuData;
                std::map<int, std::vector<char>> hidden;
                for (auto &item : capture.hidden) {
                    item.second.ToDevice(DataDevice::CPU);
                    auto *data = (char *)item.second.cpuData;
                    hidden[item.first] = std::vector<char>(data, data + item.second.GetBytes());
                }
                if (capture.hidden.size() != 2) throw std::runtime_error("single-token draft features missing");
                if (!graph) {
                    expectedLogits.emplace_back(values, values + logits.Count(0));
                    expectedHidden.push_back(std::move(hidden));
                } else {
                    RequireCloseLogits(values, expectedLogits[step], "single-token feature graph logits");
                    if (hidden != expectedHidden[step])
                        throw std::runtime_error("single-token feature graph changed hidden states");
    #ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                    if (step >= 3 && verifyGraphLaunches - before != ranks)
                        throw std::runtime_error("single-token feature graph did not replay");
    #endif
                }
                past += rows;
            }
        }
        std::cout << "FEATURE GRAPH PASS ranks=" << ranks << std::endl;
    }
    void BatchChecks(bool graph, bool merged) {
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int captures = verifyGraphCaptures, launches = verifyGraphLaunches;
#endif
        if (!canDoBatchForward) throw std::runtime_error("ordinary TP did not advertise batching");
        if (merged) for (int layer = 0; layer < 2; ++layer) {
            std::string base = "model.layers." + std::to_string(layer) + ".self_attn.";
            int rows = 0;
            for (auto name : {"q_proj.weight", "k_proj.weight", "v_proj.weight"})
                rows += weight[base + name].dims[0];
            weight.AddEmptyWeight(base + "mergeqkv.weight", {rows, 256}, BFLOAT16);
            auto &dst = weight[base + "mergeqkv.weight"];
            dst.Allocate(false);
            size_t offset = 0;
            for (auto name : {"q_proj.weight", "k_proj.weight", "v_proj.weight"}) {
                auto &src = weight[base + name];
                std::memcpy(dst.cpuData + offset, src.cpuData, src.GetBytes());
                offset += src.GetBytes();
                weight.weight.erase(base + name);
            }
        }
        int checks = 0;
        // Default direct-call descriptors use FLOAT32; serving creates BF16
        // roots. Cover both the general metadata path and the replay fast path.
        for (DataType rootType : {FLOAT32, BFLOAT16})
        for (auto prompts : {std::pair<int,int>{3, 11}, {126, 250}, {254, 510}, {2045, 2049}, {4090, 13}}) {
            std::vector<std::vector<int>> schedule(12, {0, 1});
            schedule[4] = {1, 0}; schedule[5] = {1, 0};
            schedule[8] = {0}; // One request leaves the active decode batch.
            int counts[2] = {0, 0};
            for (const auto &order : schedule) for (int sequence : order) ++counts[sequence];
            std::vector<std::pair<Data,Data>> reference[2], candidate[2];
            std::vector<std::vector<float>> expected[2];
            std::vector<int> expectedTokens[2];
            int lastToken = 0;
            const int prompt[2] = {prompts.first, prompts.second};
            GenerationConfig cfg[2];
            auto forward = [&](std::vector<std::pair<Data,Data>> &kv, int sequence, int start, int rows) {
                std::vector<float> ids(rows), positions(rows);
                for (int j=0;j<rows;++j) { ids[j]=(start+j)*3%251+sequence; positions[j]=start+j; }
                Data input(FLOAT32,{1,rows},ids), pos(FLOAT32,{1,rows},positions);
                std::vector<float> logits;
                lastToken = Forward(input,Data(),pos,kv,cfg[sequence],LastTokensManager(),&logits);
                return logits;
            };
            for (int b=0;b<2;++b) {
                cfg[b].input_token_length=prompt[b]; cfg[b].output_token_limit=64;
                cfg[b].output_logits=true; cfg[b].top_k=1;
                reference[b].resize(2);
                for (int layer = 0; layer < 2; ++layer)
                    candidate[b].emplace_back(Data(rootType), Data(rootType));
                SetCudaGraph(false);
                forward(reference[b],b,0,prompt[b]);
                forward(candidate[b],b,0,prompt[b]);
                for (int step=0;step<counts[b];++step) {
                    expected[b].push_back(forward(reference[b],b,prompt[b]+step,1));
                    expectedTokens[b].push_back(lastToken);
                }
            }
            int steps[2]={0,0};
            for (int round=0;round<(int)schedule.size();++round) {
                const auto &order=schedule[round];
                SetCudaGraph(graph);
                if (order.size()==1) {
                    int b=order[0];auto actual=forward(candidate[b],b,prompt[b]+steps[b],1);
                    RequireCloseLogits(actual.data(),expected[b][steps[b]++],"batch survivor logits");
                    ++checks;continue;
                }
                std::vector<std::pair<Data*,Data*>> caches;
                std::vector<Data> positions(order.size());
                std::vector<Data*> pos;
                std::vector<float> ids;
                std::vector<GenerationConfig> configs;
                std::vector<std::vector<float>> actual(order.size());
                std::vector<std::vector<float>*> out;
                for (int i=0;i<(int)order.size();++i) {
                    int b=order[i],past=prompt[b]+steps[b];
                    ids.push_back(past*3%251+b);
                    positions[i].dataType=FLOAT32;positions[i].Resize({1,1});positions[i].Allocate();
                    ((float*)positions[i].cpuData)[0]=past;pos.push_back(&positions[i]);
                    for (auto &layer:candidate[b]) caches.emplace_back(&layer.first,&layer.second);
                    configs.push_back(cfg[b]);out.push_back(&actual[i]);
                    // Exercise compact GPU selection as well as full-logit sampling.
                    configs.back().output_logits = round != 3 && round != 6 && round != 10;
                }
                Data input(FLOAT32,{1,(int)order.size()},ids);
                auto tokens = ForwardBatch(order.size(),input,{},pos,std::vector<int>(order.size(),1),caches,configs,LastTokensManager(),&out);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                // This direct-call fixture has no startup registry. The graph
                // setting must preserve eager results without capturing lazily.
                if (verifyGraphLaunches != launches || verifyGraphCaptures != captures)
                    throw std::runtime_error("unprepared batch captured or replayed a graph");
#endif
                for (int i=0;i<(int)order.size();++i) {
                    int b=order[i];
                    const auto &logits = expected[b][steps[b]++];
                    if (configs[i].output_logits) {
                        if (actual[i].size() != logits.size()) throw std::runtime_error("batch logits missing");
                        RequireCloseLogits(actual[i].data(), logits, "packed batch logits");
                    } else if (tokens[i] != expectedTokens[b][steps[b] - 1]) {
                        throw std::runtime_error("compact batch greedy token mismatch");
                    }
                    if (candidate[b][0].first.dims[1]!=prompt[b]+steps[b] ||
                        candidate[b][1].first.dims[1]!=std::min(prompt[b]+steps[b],7))
                        throw std::runtime_error("batch KV lengths crossed requests");
                    ++checks;
                }
            }
            for (int b=0;b<2;++b) for (int layer=0;layer<2;++layer) for (bool value:{false,true}) {
                auto &a=value?candidate[b][layer].second:candidate[b][layer].first;
                auto &e=value?reference[b][layer].second:reference[b][layer].first;
                for (const auto &entry:a.multiDeviceDatas) {
                    FastllmCudaSetDevice(entry.first);
                    const Data &actual=*entry.second,&expected=*e.multiDeviceDatas.at(entry.first);
                    if (actual.dims!=expected.dims) throw std::runtime_error("batch KV shape mismatch");
                    std::vector<uint16_t> av(actual.Count(0)),ev(expected.Count(0));
                    FastllmCudaCopyFromDeviceToHost(av.data(),actual.cudaData,actual.GetBytes());
                    FastllmCudaCopyFromDeviceToHost(ev.data(),expected.cudaData,expected.GetBytes());
                    std::vector<float> af(av.size()),ef(ev.size());
                    for(size_t j=0;j<av.size();++j){uint32_t x=uint32_t(av[j])<<16,y=uint32_t(ev[j])<<16;std::memcpy(&af[j],&x,4);std::memcpy(&ef[j],&y,4);}
                    RequireCloseLogits(af.data(),ef,"independent batch KV contents");++checks;
                }
            }
        }
        std::cout<<"BATCH PASS ranks="<<ranks<<" graph="<<graph<<" merged="<<merged
                 <<" checks="<<checks<<" relative="<<largestLogitRelative<<std::endl;
    }

    void PackedPrefillChecks(bool longPrefill = false, bool cacheOnly = false) {
        GenerationConfig config;
        config.output_logits = true;
        config.output_token_limit = 16;
        config.top_k = 1;
        std::vector<int> lengths = longPrefill ? std::vector<int>{4096, 3983, 4211} : std::vector<int>{3, 7, 1};
        std::vector<std::vector<std::pair<Data, Data>>> reference(3), candidate(3);
        std::vector<Data> positions(3);
        std::vector<Data *> positionPtrs;
        std::vector<std::pair<Data *, Data *>> kv;
        std::vector<float> ids;
        std::vector<std::vector<float>> expected(3), actual(3);
        std::vector<std::vector<float> *> outputs;
        SetCudaGraph(false);
        for (int b = 0; b < 3; ++b) {
            reference[b].resize(2); candidate[b].resize(2);
            std::vector<float> tokens(lengths[b]), pos(lengths[b]);
            for (int j = 0; j < lengths[b]; ++j) { tokens[j] = (5 * j + b) % weight["model.embed_tokens.weight"].dims[0]; pos[j] = j; }
            Data input(FLOAT32, {1, lengths[b]}, tokens), position(FLOAT32, {1, lengths[b]}, pos);
            Forward(input, Data(), position, reference[b], config, LastTokensManager(), &expected[b]);
            positions[b].CopyFrom(position); positionPtrs.push_back(&positions[b]);
            ids.insert(ids.end(), tokens.begin(), tokens.end());
            for (auto &layer : candidate[b]) kv.emplace_back(&layer.first, &layer.second);
            outputs.push_back(&actual[b]);
        }
        Data input(FLOAT32, {1, (int)ids.size()}, ids);
        std::vector<GenerationConfig> configs(3, config);
        isIntermediateChunkedPrefill = cacheOnly;
        auto tokens = ForwardBatch(3, input, {}, positionPtrs, lengths, kv, configs,
                                   LastTokensManager(), cacheOnly ? nullptr : &outputs);
        isIntermediateChunkedPrefill = false;
        if (tokens.size() != 3) throw std::runtime_error("prefill batch result shape");
        for (int b = 0; b < 3 && !cacheOnly; ++b) {
            if (actual[b].size() != expected[b].size()) throw std::runtime_error("prefill logits missing");
            RequireCloseLogits(actual[b].data(), expected[b], "packed prefill logits");
        }
        if (!longPrefill && !cacheOnly) {
            // Constrain final rows to distinct tokens, including across an intermediate row.
            const int vocab = weight["lm_head.weight"].dims[0];
            for (int middle = 0; middle < 3; ++middle) {
                std::vector<GenerationConfig> mixed(3);
                std::vector<std::vector<std::pair<Data, Data>>> caches(3);
                std::vector<std::pair<Data *, Data *>> bindings;
                std::vector<int> want(3);
                for (int row = 0; row < 3; ++row) {
                    caches[row].resize(block_cnt);
                    for (auto &layer : caches[row]) bindings.emplace_back(&layer.first, &layer.second);
                    mixed[row].top_k = vocab;
                    mixed[row].top_p = 0.95f;
                    mixed[row].prefill_chunk_remaining = row == middle ? 1 : 0;
                    auto mask = std::make_shared<std::vector<uint32_t>>((vocab + 31) / 32, 0);
                    if (row != middle) {
                        want[row] = 5 + row;
                        (*mask)[0] = 1u << want[row];
                    }
                    mixed[row].tool_call_token_mask = mask;
                }
                if (ForwardBatch(3, input, {}, positionPtrs, lengths, bindings, mixed, LastTokensManager()) != want)
                    throw std::runtime_error("Incorrect first-token row in mixed chunked prefill");
            }
        }
        // Mixed lengths become a three-request decode batch with independent KV.
        for (int b = 0; b < 3; ++b) {
            Data token(FLOAT32, {1, 1}, {float(50 + b)}), pos(FLOAT32, {1, 1}, {float(lengths[b])});
            Forward(token, Data(), pos, reference[b], config, LastTokensManager(), &expected[b]);
            positions[b].CopyFrom(pos);
        }
        Data decode(FLOAT32, {1, 3}, {50, 51, 52});
        for (bool graph : {false, true}) {
            SetCudaGraph(graph);
            ForwardBatch(3, decode, {}, positionPtrs, {1, 1, 1}, kv, configs, LastTokensManager(), &outputs);
            for (int b = 0; b < 3; ++b) {
                RequireCloseLogits(actual[b].data(), expected[b], "prefill to batch decode logits");
                if (graph) continue;
                Data token(FLOAT32, {1, 1}, {float(50 + b)}), pos(FLOAT32, {1, 1}, {float(lengths[b] + 1)});
                Forward(token, Data(), pos, reference[b], config, LastTokensManager(), &expected[b]);
                positions[b].CopyFrom(pos);
            }
        }
        std::cout << "PACKED PREFILL PASS ranks=" << ranks << " relative=" << largestLogitRelative << std::endl;
    }

#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    void CachePoolChurnChecks() {
        maxBatch = 160; max_positions = 200000;
        SetMaxTokens(524288); SetChunkedPrefillSize(128); WarmUp();
        FastllmCudaSetDevice(0);
        const int before = directAllocations;
        const int freePages = GetPagedKVCacheManager(0, true)->FreePageCount();
        std::vector<std::vector<Data>> requests(maxBatch);
        std::vector<int> order(maxBatch), tags(maxBatch);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 random(20261017);
        auto allocate = [&](int slot, bool hit, int pass) {
            if (requests[slot].empty()) requests[slot].resize(4);
            const bool swa = hit ? pass == 0 : pass == 1;
            for (int part = 0; part < 2; ++part) {
                Data &cache = requests[slot][(swa ? 2 : 0) + part];
                cache.dataType = kvCacheDataType; cache.UpdateUnitSize();
                cache.dataDevice = DataDevice::CUDA; cache.dataDeviceIds = {0};
                if (swa) {
                    ReserveCache(cache, 128, std::max(1, 8 / ranks) * (part ? 128 : 192));
                    uint64_t value = tags[slot];
                    FastllmCudaCopyFromHostToDevice(cache.cudaData, &value, sizeof(value));
                } else {
                    PreparePagedCache(cache, *GetPagedKVCacheManager(0, !part), 1);
                }
            }
        };
        for (int slot : order) for (int pass = 0; pass < 2; ++pass) allocate(slot, false, pass);
        for (int turn = 0; turn < 2000; ++turn) {
            std::shuffle(order.begin(), order.end(), random);
            int count = 1 + random() % 16;
            bool hit = random() % 5 != 0;
            for (int i = 0; i < count; ++i) {
                requests[order[i]].clear(); tags[order[i]] = turn + 1;
            }
            // Batch restores reserve every SWA window before page tables;
            // cold prefills reserve page tables first. Mix both orders.
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i < count; ++i) allocate(order[i], hit, pass);
            if (turn % 100 == 0) for (int slot = 0; slot < maxBatch; ++slot) {
                for (int part = 2; part < 4; ++part) {
                    uint64_t value;
                    FastllmCudaCopyFromDeviceToHost(&value, requests[slot][part].cudaData, sizeof(value));
                    if (value != (uint64_t)tags[slot]) throw std::runtime_error("request KV slots overlap");
                }
            }
        }
        requests.clear();
        if (directAllocations != before || GetPagedKVCacheManager(0, true)->FreePageCount() != freePages)
            throw std::runtime_error("request churn allocated device memory or leaked KV pages");
        std::cout << "KV CHURN PASS ranks=" << ranks << " batch=160 turns=2000" << std::endl;
    }

    void SwaPrefillWorkspaceChecks() {
        // Compare against the original contiguous-cache path before WarmUp
        // installs the paged pool. Exercise short windows, wraps, multi-chunk
        // continuations and direct calls larger than the configured chunk.
        const std::vector<int> lengths = {3, 125, 1, 127, 4096, 17, 1};
        std::vector<std::vector<float>> expected;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                SetCudaGraph(true);
                maxBatch = 4; SetMaxTokens(32768); SetChunkedPrefillSize(1024);
                WarmUp();
            }
            std::vector<std::pair<Data, Data>> kv(2);
            std::vector<void *> pointers;
            int past = 0;
            for (int step = 0; step < (int)lengths.size(); ++step) {
                int length = lengths[step];
                SetCudaGraph(step != 2); // Eager decode followed by ring prefill.
                std::vector<float> ids(length), positions(length), logits;
                for (int i = 0; i < length; ++i) {
                    ids[i] = (past + i) * 3 % 251; positions[i] = past + i;
                }
                Data input(FLOAT32, {1, length}, ids), pos(FLOAT32, {1, length}, positions);
                GenerationConfig config;
                config.top_k = 1; config.output_logits = true;
                config.input_token_length = 6000; config.output_token_limit = 16;
                Forward(input, Data(), pos, kv, config, LastTokensManager(), &logits);
                if (!pass) expected.push_back(logits);
                else {
                    RequireCloseLogits(logits.data(), expected[step], "shared SWA prefill logits");
                    std::vector<void *> current;
                    for (Data *root : {&kv[1].first, &kv[1].second}) {
                        if (root->expansionDims[1] != 128)
                            throw std::runtime_error("SWA reservation depends on prefill length");
                        for (int device = 0; device < ranks; ++device) {
                            const Data &cache = *root->multiDeviceDatas.at(device);
                            if (cache.expansionDims[1] != 128 || !IsCudaWorkspacePointer(cache.cudaData))
                                throw std::runtime_error("SWA request cache escaped fixed pool window");
                            current.push_back(cache.cudaData);
                        }
                    }
                    if (step && current != pointers)
                        throw std::runtime_error("SWA prefill changed decode cache addresses");
                    pointers = std::move(current);
                }
                past += length;
            }
        }
        std::cout << "SWA WORKSPACE PASS ranks=" << ranks
                  << " relative=" << largestLogitRelative << std::endl;
    }

    void CachePoolChecks() {
        maxBatch = 4;
        SetMaxTokens(8192);
        WarmUp();
        FastllmCudaSetDevice(0);
        int before = directAllocations;
        {
            auto *pool = GetPagedKVCacheManager(0, true);
            Data owner(BFLOAT16), fork(BFLOAT16);
            PreparePagedCache(owner, *pool, 127);
            const int width = pool->dims[3];
            owner.Resize({1, 127, width}); owner.lastPageLen = 127;
            std::vector<uint16_t> pattern(127 * width, 0x3f80), copied(pattern.size());
            auto address = [&](const Data &cache) {
                return (uint8_t *)pool->cudaData + (size_t)cache.pageIndex[0] * pool->pageLen * width * 2;
            };
            FastllmCudaCopyFromHostToDevice(address(owner), pattern.data(), pattern.size() * 2);
            fork.dataDevice = DataDevice::CUDA; fork.dataDeviceIds = {0};
            fork.Resize(owner.dims); fork.pageLen = owner.pageLen;
            fork.isPagedKVCache = true; fork.pagedKVCacheData = pool;
            fork.pageIndex = owner.pageIndex; fork.lastPageLen = 127;
            pool->Pick(fork.pageIndex);
            PreparePagedCache(fork, *pool, 128);
            if (fork.pageIndex[0] == owner.pageIndex[0]) throw std::runtime_error("partial shared page was overwritten");
            FastllmCudaCopyFromDeviceToHost(copied.data(), address(fork), copied.size() * 2);
            if (copied != pattern) throw std::runtime_error("partial page copy lost prior KV");
            FastllmCudaCopyFromDeviceToHost(copied.data(), address(owner), copied.size() * 2);
            if (copied != pattern) throw std::runtime_error("fork mutated its shared ancestor");
            void *table = owner.cudaData;
            owner.dims[1] = 128; owner.lastPageLen = 128;
            PreparePagedCache(owner, *pool, 129);
            if (owner.cudaData != table || owner.pageIndex.size() != 2 || directAllocations != before)
                throw std::runtime_error("paged growth reallocated device storage");

            // One growing table also needs COW on its second page. The other
            // only appends. Both unchanged prefixes must survive a batched upload.
            owner.Resize({1, 200, width});
            std::vector<int> shared{owner.pageIndex[1]};
            pool->Pick(shared);
            std::vector<PageTableUpdate> updates;
            PreparePagedCache(owner, *pool, 260, &updates);
            PreparePagedCache(fork, *pool, 129, &updates);
            if (updates.size() != 2 || updates[0].first != 1 || updates[1].first != 1 ||
                owner.pageIndex[1] == shared.front()) throw std::runtime_error("incorrect dirty page suffix");
            UploadPagedCacheTables(updates);
            for (const Data *cache : {&owner, &fork}) {
                std::vector<int> gpu(cache->pageIndex.size());
                FastllmCudaCopyFromDeviceToHost(gpu.data(), cache->cudaData, gpu.size() * sizeof(int));
                if (gpu != cache->pageIndex) throw std::runtime_error("stale paged KV table after growth/COW");
            }
            pool->ReleasePageIndices(shared);
        }
        Data cache(BFLOAT16);
        cache.dataDevice = DataDevice::CUDA;
        cache.dataDeviceIds = {0};
        cache.isKVCache = true;
        ReserveCache(cache, 128, 16);
        if (!IsCudaWorkspacePointer(cache.cudaData)) throw std::runtime_error("KV escaped startup pool");
        cache.Resize({1, 127, 16});
        std::vector<uint16_t> input(127 * 16), output(input.size());
        for (size_t i = 0; i < input.size(); ++i) input[i] = uint16_t(i);
        FastllmCudaCopyFromHostToDevice(cache.cudaData, input.data(), input.size() * 2);
        ReserveCache(cache, 512, 16);
        FastllmCudaCopyFromDeviceToHost(output.data(), cache.cudaData, output.size() * 2);
        if (input != output || cache.dims != std::vector<int>({1, 127, 16}))
            throw std::runtime_error("pool growth corrupted KV or logical length");
        void *pointer = cache.cudaData;
        bool exhausted = false;
        try { ReserveCache(cache, 1 << 24, 16); }
        catch (const CudaWorkspaceExhausted &) { exhausted = true; }
        if (!exhausted || cache.cudaData != pointer)
            throw std::runtime_error("pool exhaustion did not preserve existing KV");
        cache.FreeSpace();
        if (IsCudaWorkspacePointer(pointer)) throw std::runtime_error("KV lease was not released");
        cache.dims.clear();
        cache.expansionDims.clear();
        ReserveCache(cache, 640, 16);
        if (!IsCudaWorkspacePointer(cache.cudaData) || directAllocations != before)
            throw std::runtime_error("KV growth/reuse allocated CUDA memory after startup");
        // Exhaust only rank 0. Other ranks must not enter collectives while
        // this rank rejects the allocation, and the next request must recover.
        std::vector<std::unique_ptr<Data>> pressure;
        try {
            for (;;) {
                auto block = std::make_unique<Data>(BFLOAT16);
                block->dataDevice = DataDevice::CUDA;
                block->dataDeviceIds = {0};
                ReserveCache(*block, 128, std::max(1, 8 / ranks) * 32);
                pressure.push_back(std::move(block));
            }
        } catch (const CudaWorkspaceExhausted &) {}
        eos_token_id = -1;
        useRealScheduler = true;
        GenerationConfig config;
        config.top_k = 1;
        config.output_token_limit = 4;
        int failed = LaunchResponseTokens({1, 2, 3}, config);
        if (FetchResponseTokens(failed) != -2)
            throw std::runtime_error("scheduler lost KV capacity error");
        pressure.clear();
        int handle = LaunchResponseTokens({1, 2, 3}, config), count = 0, token;
        while ((token = FetchResponseTokens(handle)) >= 0) ++count;
        if (token != -1 || count != 4)
            throw std::runtime_error("scheduler failed after KV exhaustion");
        failDecodeAllocation = true;
        failed = LaunchResponseTokens({1, 2, 3}, config);
        if (FetchResponseTokens(failed) < 0 || FetchResponseTokens(failed) != -2 || failDecodeAllocation)
            throw std::runtime_error("decode allocation error was not isolated");
        handle = LaunchResponseTokens({1, 2, 3}, config); count = 0;
        while ((token = FetchResponseTokens(handle)) >= 0) ++count;
        if (token != -1 || count != 4)
            throw std::runtime_error("decode error freed reusable position metadata");
        std::cout << "KV POOL PASS ranks=" << ranks << std::endl;
    }
#endif

    void PagedCacheRestartChecks(int groups) {
        ConfigureAttentionParallel(groups);
        SetIndexerDataType(FP8_E4M3); SetIndexerTPStorage(false, true);
        maxBatch = 4; max_positions = 4096;
        SetMaxTokens(32768); SetChunkedPrefillSize(128); WarmUp();
        GenerationConfig config;
        config.top_k = 1; config.output_logits = true;
        config.input_token_length = 2048; config.output_token_limit = 16;
        auto forward = [&](std::vector<std::pair<Data, Data>> &kv, int length, int past, int salt) {
            std::vector<float> tokens(length), positions(length), logits;
            for (int i = 0; i < length; ++i) {
                tokens[i] = (i + past + salt) * 7 % 251;
                positions[i] = past + i;
            }
            Data input(FLOAT32, {1, length}, tokens), pos(FLOAT32, {1, length}, positions);
            Forward(input, Data(), pos, kv, config, LastTokensManager(), &logits);
            return logits;
        };
        int checks = 0;
        for (int previous : {128, 1024, 129}) {
            std::vector<std::pair<Data, Data>> reused(block_cnt), fresh(block_cnt);
            forward(reused, previous, 0, 3);
            std::vector<void *> tables;
            // ReleasePagedCachePages(..., true) drops each physical reference
            // once and clears root/local shapes, retaining reusable tables.
            for (auto &layer : reused) for (Data *root : {&layer.first, &layer.second}) {
                for (auto &entry : root->multiDeviceDatas) {
                    Data &local = *entry.second;
                    if (local.isPagedKVCache) {
                        local.pagedKVCacheData->ReleasePageIndices(local.pageIndex);
                        local.pageIndex.clear(); local.lastPageLen = 0;
                        tables.push_back(local.cudaData);
                    }
                    local.dims.clear();
                }
                root->pageIndex.clear(); root->lastPageLen = 0; root->dims.clear();
            }
            int past = 0;
            for (int length : {64, 193, 1, 1}) {
                auto expected = forward(fresh, length, past, 11);
                auto actual = forward(reused, length, past, 11);
                if (actual.size() != expected.size()) throw std::runtime_error("re-admission logits shape");
                RequireCloseLogits(actual.data(), expected, "re-admission cold/warm logits");
                ++checks; past += length;
            }
            size_t table = 0;
            for (const auto &layer : reused) for (const Data *root : {&layer.first, &layer.second})
                for (const auto &entry : root->multiDeviceDatas) if (entry.second->isPagedKVCache) {
                    if (entry.second->cudaData != tables.at(table++) ||
                        entry.second->dims[1] != past || entry.second->pageIndex.size() != 3)
                        throw std::runtime_error("re-admission changed table allocation or cache length");
                }
        }
        std::cout << "PAGED CACHE RESTART PASS dp=" << groups << " checks=" << checks
                  << " relative=" << largestLogitRelative << std::endl;
    }

    void AttentionDPPrefix(int groups, bool draft, bool sparse = false, bool l2 = false) {
        ConfigureAttentionParallel(groups);
        if (draft) {
            draftEnabled = canDoConcurrentForward = true;
            draftLayers=2; draftBlock=7; draftTokens=3;
            draftHeads=8; draftKvHeads=2; draftHeadDim=32; draftWindow=1024;
            draftConfidenceThreshold=0; draftTargetLayers={0,1};
            AddDraftTestWeights(weight,draftLayers,draftKvHeads,256,true);
        }
        maxBatch=4; max_positions=4096; SetMaxTokens(8192); SetChunkedPrefillSize(128);
        if (sparse) {
            KvMemConfig cfg; cfg.enabled=true; cfg.maxTokens=4096; cfg.residentTokens=2048;
            cfg.prefillTokens=128; cfg.hostBytes=1ULL<<30; ConfigureKvMem(cfg);
        }
        SetSaveHistoryChat(true); WarmUp();
        if (l2) ConfigureHostPrefixCache(0, 192LL << 20, 64LL << 20);
        {
            ResponseContext pending;
            pending.Init(block_cnt, dataType, kvCacheDataType);
            OnResponseContextCreated(&pending);
            if (!TryAdmitResponseContext(&pending)) throw std::runtime_error("window admission failed");
            std::weak_ptr<void> grant = pending.pastKeyValues.front().first.kvStorageOwner;
            pending.cacheLen = 128;
            OnResponseContextRemoved(&pending);
            if (!grant.expired()) throw std::runtime_error("rolled-back prefix retained its owner window");
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int graphLaunches = verifyGraphLaunches;
#endif
        useRealScheduler=true; eos_token_id=-1; eos_token_ids.clear();
        SetPrefillBatching(1024, 10);
        auto run = [&](const std::vector<std::vector<int>> &prompts, int count) {
            std::vector<int> handles;
            for (const auto &prompt : prompts) {
                GenerationConfig cfg; cfg.top_k=1; cfg.input_token_length=prompt.size(); cfg.output_token_limit=count;
                handles.push_back(LaunchResponseTokens(prompt,cfg));
            }
            std::vector<std::vector<int>> result(prompts.size());
            for (size_t i=0;i<handles.size();++i) {
                for (int n=0;n<count;++n) {
                    int token=FetchResponseTokens(handles[i]);
                    if(token<0) throw std::runtime_error("DP prefix response truncated");
                    result[i].push_back(token);
                }
                if(FetchResponseTokens(handles[i])!=-1) throw std::runtime_error("DP prefix output count");
            }
            return result;
        };
        std::vector<std::vector<int>> prompts(groups,std::vector<int>(263));
        for(int row=0;row<groups;++row) for(int n=0;n<263;++n) prompts[row][n]=(n*7+row*31)%251;
        run(prompts,4);
        {
            std::set<int> owners;
            for(const auto &entry:NaiveN05GraphTestAccess::PrefixHistory(*this)) owners.insert(entry->ownerDevice);
            if(owners.size()!=size_t(groups)) throw std::runtime_error("DP prefix failed to publish both groups");
        }
        const int before=pagedRestores;
        for(int row=0;row<groups;++row) prompts[row].push_back(220+row);
        auto warm=run(prompts,136);
        if(pagedRestores-before!=groups || lastPrefixLength<256)
            throw std::runtime_error("DP prefix did not restore each owner group");
        if (l2) {
            hostPrefixCache->Drain();
            NaiveN05GraphTestAccess::EvictGpuPrefixes(*this);
            const auto usage = hostPrefixCache->Stats();
            if (!usage.kvBytes || usage.kvBytes > (192ULL << 20) || !usage.swaBytes || usage.swaBytes > (64ULL << 20))
                throw std::runtime_error("DP L2 did not charge both pools");
            auto beforeL2 = usage.restores;
            if (run(prompts,136) != warm || hostPrefixCache->Stats().restores-beforeL2 != size_t(groups))
                throw std::runtime_error("L2 failed to recover evicted GPU state or changed output");
        }
        SetSaveHistoryChat(false);
        auto cold=run(prompts,136);
        if(warm!=cold) throw std::runtime_error("DP prefix cold/warm token mismatch");
        // Allocation failure stays isolated to the failed request; the next
        // request must restore normally without leaked pages or stale state.
        SetSaveHistoryChat(true); run(prompts,1);
        failPrefixRestore=true;
        GenerationConfig failed; failed.top_k=1; failed.output_token_limit=1;
        int handle=LaunchResponseTokens(prompts.front(),failed);
        if(FetchResponseTokens(handle)!=-2 || failPrefixRestore)
            throw std::runtime_error("DP prefix allocation failure was not isolated");
        auto recovered=run({prompts.front()},16);
        SetSaveHistoryChat(false);
        if(recovered!=run({prompts.front()},16)) throw std::runtime_error("DP prefix failure recovery mismatch");
        ShutdownRuntime();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (verifyGraphLaunches <= graphLaunches) throw std::runtime_error("DP prefix did not replay Graph");
#endif
        std::cout<<"ATTENTION DP PREFIX PASS draft="<<draft<<" restored="<<pagedRestores<<std::endl;
    }


    std::vector<std::vector<float>> AttentionDPRing(int groups, bool optimized, bool sparse) {
        ConfigureAttentionParallel(groups);
        SetIndexerDataType(FP8_E4M3); SetIndexerTPStorage(false, true);
        maxBatch = 8; SetMaxTokens(32768); SetChunkedPrefillSize(512);
        if (sparse) {
            KvMemConfig cfg; cfg.enabled = true; cfg.maxTokens = 4096;
            cfg.residentTokens = 2048; cfg.prefillTokens = 512; cfg.hostBytes = 1ULL << 30;
            ConfigureKvMem(cfg);
        }
        SetCudaGraph(optimized);
        if (sparse) WarmUp();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int launches = verifyGraphLaunches;
#endif
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<Cache> caches(8); std::vector<int> past(8);
        for (auto &cache : caches) cache.resize(block_cnt);
        GenerationConfig config; config.input_token_length = 512; config.output_token_limit = 512;
        LogitsSelection selection; selection.cudaLogits = true;
        draftTargetLayers = {0, 1};
        std::vector<std::vector<float>> result;
        for (int turn = 0; turn < 30; ++turn) {
            // Ring wrap, resumed prefill, graph/eager switching, candidate
            // rollback (including zero acceptance), reordered and empty groups.
            SetCudaGraph(optimized && turn != 8 && turn != 15);
            bool verify = !sparse && turn >= 12 && turn < 18;
            std::vector<int> order, lengths, before, kept;
            std::vector<float> ids, positions;
            std::vector<std::pair<Data *, Data *>> pointers;
            std::vector<Cache *> roots;
            for (int i = 0; i < 8; ++i) {
                if (turn >= 20 && i % groups != 0) continue;
                int owner = turn >= 19 && turn < 20 ? 7 - i : i;
                int count = turn == 0 ? 129 + owner * 19 : turn == 6 ? 9 + owner : verify ? 3 : 1;
                order.push_back(owner); lengths.push_back(count); before.push_back(past[owner]);
                kept.push_back(verify ? (turn + owner) % (count + 1) : count);
                roots.push_back(&caches[owner]);
                for (int j = 0; j < count; ++j) {
                    positions.push_back(past[owner] + j);
                    ids.push_back((past[owner] + j + owner * 17) % 251);
                }
                for (auto &layer : caches[owner]) pointers.emplace_back(&layer.first, &layer.second);
            }
            std::vector<GenerationConfig> configs(order.size(), config);
            TargetBatch batch{pointers, configs, lengths, block_cnt};
            TargetCapture capture; capture.selection = &selection; capture.verifying = verify;
            Cache unused;
            auto logits = RunDraftTarget(Data(FLOAT32, {1, (int)ids.size()}, ids),
                Data(FLOAT32, {1, (int)positions.size()}, positions), unused, config, capture, &batch);
            if (NaiveN05GraphTestAccess::SwaRing(*this) != optimized)
                throw std::runtime_error("DP SWA ring eligibility mismatch");
            logits.ToDevice(CPU);
            result.emplace_back((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
            for (auto &entry : capture.hidden) {
                Data h(entry.second); ToDataType(h, FLOAT32); h.ToDevice(CPU);
                result.emplace_back((float *)h.cpuData, (float *)h.cpuData + h.Count(0));
            }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            if (optimized && !failVerifyBegin && !failVerifyInstantiate &&
                (turn == 5 || turn == 11 || turn == 23 || turn == 26))
                NaiveN05GraphTestAccess::CheckDPBindings(*this,
                    Data(FLOAT32, {1, (int)ids.size()}, ids), batch,
                    turn == 11 ? 1 : turn == 23 ? 2 : turn == 26 ? 3 : 0);
#endif
            if (verify) {
                if (optimized && !capture.ringVerify) throw std::runtime_error("DP verification missed ring candidates");
                CommitTargetCaches(roots, before, kept, capture.ringVerify);
            }
            for (size_t i = 0; i < order.size(); ++i) {
                past[order[i]] += kept[i];
                for (int layer = 0; layer < block_cnt; ++layer)
                    for (Data *root : {&caches[order[i]][layer].first, &caches[order[i]][layer].second}) {
                        if (root->multiDeviceDatas.size() != size_t(ranks / groups) ||
                            root->dims[1] != (layer == 1 ? std::min(past[order[i]], 127) : past[order[i]]))
                            throw std::runtime_error("DP ring changed KV ownership/length");
                    }
            }
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (optimized && !failVerifyBegin && !failVerifyInstantiate && verifyGraphLaunches <= launches)
            throw std::runtime_error("DP ring did not replay Graph");
#endif
        return result;
    }

    void AttentionDPServingChecks(int groups, int requests = 0) {
        const bool large = requests > 0;
        if (!requests) requests = groups * 2;
        ConfigureAttentionParallel(groups);
        SetIndexerDataType(FP8_E4M3); SetIndexerTPStorage(false, true);
        maxBatch = large ? requests : 32;
        SetMaxTokens(large ? 524288 : 262144); SetChunkedPrefillSize(4096);
        WarmUp();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int captures = verifyGraphCaptures;
        if (!captures) throw std::runtime_error("DP serving captured no graphs");
#endif
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<std::vector<std::vector<float>>> reference;
        int replayed = 0;
        for (bool graph : {false, true}) {
            SetCudaGraph(graph);
            std::vector<Cache> caches(requests);
            const int boundaries[] = {248, 2044, 2052, 4088};
            std::vector<int> past(requests);
            for (int row = 0; row < requests; ++row)
                past[row] = large ? 2170 + row % 3 : boundaries[row % 4];
            const int initialPast = past.back();
            GenerationConfig config; config.top_k = 1; config.repeat_penalty = 1;
            config.input_token_length = 4096; config.output_token_limit = 128;
            auto prefill = [&](int row, int count) {
                if (caches[row].empty()) {
                    caches[row].resize(block_cnt);
                    std::vector<std::pair<Data *, Data *>> roots;
                    for (auto &pair : caches[row]) roots.emplace_back(&pair.first, &pair.second);
                    NaiveN05GraphTestAccess::InitDPCache(*this, roots, row % groups);
                }
                std::vector<float> ids(count), pos(count);
                for (int i = 0; i < count; ++i) {
                    pos[i] = past[row] - count + i; ids[i] = ((int)pos[i] * 7 + row) % 251;
                }
                Forward(Data(FLOAT32, {1, count}, ids), Data(), Data(FLOAT32, {1, count}, pos), caches[row], config);
            };
            for (int row = 0; row < requests; ++row) prefill(row, past[row]);
            for (int turn = 0; turn < 12; ++turn) {
                // Same graph with replaced bindings, row permutations, empty
                // groups and skew; intervening prefill must not invalidate it.
                if (turn == 4) { past[0] += 9; prefill(0, 9); }
                if (turn == 8) { caches[requests - 1].clear(); past.back() = initialPast + 8; prefill(requests - 1, past.back()); }
                if (large && turn == 10) { caches[0].clear(); past[0] = 132; prefill(0, past[0]); }
                std::vector<int> order;
                for (int row = 0; row < requests; ++row)
                    // Large-batch regression includes a padded 1023-row call,
                    // a 512-row call, and one active DP group at the graph cap.
                    if (large && turn == 11 ? row > 0 && row % groups == 0 :
                        large && turn == 1 ? row < requests - 1 :
                        large && turn == 2 ? row < requests / 2 :
                        turn < 2 || turn == 9 || (turn >= 6 ? row % groups == 0 : row % 3 != turn % 3))
                        order.push_back(row);
                if (turn % 2) std::reverse(order.begin(), order.end());
                std::vector<float> ids(order.size());
                std::vector<int> lengths(order.size(), 1);
                std::vector<Data> positions;
                std::vector<Data *> masks(order.size(), nullptr), posPointers;
                std::vector<std::pair<Data *, Data *>> pointers;
                std::vector<GenerationConfig> configs(order.size(), config);
                std::vector<std::vector<float>> logits(order.size());
                std::vector<std::vector<float> *> outputs;
                for (size_t i = 0; i < order.size(); ++i) {
                    int row = order[i]; ids[i] = (past[row] * 7 + row) % 251;
                    positions.emplace_back(FLOAT32, std::vector<int>{1, 1}, std::vector<float>{(float)past[row]});
                    for (auto &pair : caches[row]) pointers.emplace_back(&pair.first, &pair.second);
                    configs[i].output_logits = true; outputs.push_back(&logits[i]);
                }
                for (auto &pos : positions) posPointers.push_back(&pos);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                const int before = verifyGraphLaunches;
#endif
                ForwardBatch(order.size(), Data(FLOAT32, {1, (int)order.size()}, ids), masks,
                    posPointers, lengths, pointers, configs, LastTokensManager(), &outputs);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                const int expectedLaunches = ranks;
                if (graph && !failVerifyInstantiate && verifyGraphLaunches - before != expectedLaunches)
                    throw std::runtime_error("DP serving replay count at turn " + std::to_string(turn) +
                        ": expected " + std::to_string(expectedLaunches) + ", got " +
                        std::to_string(verifyGraphLaunches - before));
                if (graph && failVerifyInstantiate && verifyGraphLaunches != before)
                    throw std::runtime_error("DP serving replayed a failed graph");
                if (verifyGraphCaptures != captures) throw std::runtime_error("DP serving recaptured during churn");
#endif
                if (graph) {
                    ++replayed;
                    for (size_t i = 0; i < order.size(); ++i)
                        RequireCloseLogits(logits[i].data(), reference[turn][i], "DP serving logits");
                } else reference.push_back(logits);
                for (int row : order) {
                    ++past[row];
                    for (int layer = 0; layer < block_cnt; ++layer)
                    for (Data *root : {&caches[row][layer].first, &caches[row][layer].second}) {
                        const int length = layer == 1 ? std::min(past[row], 127) : past[row];
                        if (root->dims[1] != length || root->multiDeviceDatas.size() != (size_t)(ranks / groups))
                            throw std::runtime_error("DP serving changed ownership or length");
                        for (auto &local : root->multiDeviceDatas)
                            if (local.second->dims[1] != length) throw std::runtime_error("DP local length mismatch");
                    }
                }
            }
        }
        std::cout << "ATTENTION DP SERVING PASS dp=" << groups << " requests=" << requests << " replayed=" << replayed
                  << " relative=" << largestLogitRelative << std::endl;
    }

    void AttentionDPPipelineChecks(int groups, bool constrained = false, int startPast = 4088) {
        const bool history = saveHistoryChat;
        // Cover repeated SWA wraps and more than one page/checkpoint boundary.
        constexpr int stepsPerSegment = 96;
        if (!SupportsDecodePipeline()) throw std::runtime_error("DP pipeline not prepared");
        std::exception_ptr error;
        std::atomic<bool> ready{false};
        std::vector<std::vector<int>> reference, restorePrompts;
        int pipelined = 0;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int captures = verifyGraphCaptures;
#endif
        mainLoop = new std::thread([&] {
            while (!ready.load()) std::this_thread::yield();
            try {
                for (bool overlap : {false, true}) {
                    if (history) { SetSaveHistoryChat(false); SetSaveHistoryChat(true); }
                    const int count = groups * 2 + 1;
                    std::vector<std::unique_ptr<ResponseContext>> contexts(count);
                    GenerationConfig cfg;
                    cfg.top_k = weight["lm_head.weight"].dims[0]; cfg.top_p = .95f;
                    cfg.temperature = .4f; cfg.repeat_penalty = 1; cfg.output_token_limit = 256;
                    auto words = std::make_shared<std::vector<std::string>>(cfg.top_k, "z");
                    for (int i = 0; i < 256; ++i) (*words)[i] = std::string(1, char(i));
                    auto vocabulary = std::make_shared<MimoToolVocabulary>(words);
                    auto create = [&](int row) {
                        auto &c = contexts[row]; c.reset(new ResponseContext());
                        c->Init(block_cnt, dataType, kvCacheDataType);
                        // Use the normal admission allocator while keeping the
                        // owner (and its sampler salt) identical in both passes.
                        while (AllocatePrefillGroup() != (row + groups - 1) % groups) {}
                        OnResponseContextCreated(c.get());
                        NaiveN05GraphTestAccess::SamplingIdentity(*this, &c->pastKeyValues[0].first, row + 1);
                        const int past = startPast + row % 3;
                        std::vector<float> ids(past), positions(past);
                        for (int i = 0; i < past; ++i) { ids[i] = (i * 7 + row) % 251; positions[i] = i; }
                        Forward(Data(FLOAT32, {1, past}, ids), Data(), Data(FLOAT32, {1, past}, positions),
                            c->pastKeyValues, cfg);
                        c->generationConfig = cfg;
                        c->generationConfig.top_k = row % 4 == 0 ? 1 : row % 4 == 1 ? 4 : row % 4 == 2 ? 50 : cfg.top_k;
                        if (c->generationConfig.top_k == 1) c->generationConfig.temperature = 0;
                        c->currentTokens = {1};
                        if (constrained && row % 3 != 2) {
                            auto &config = c->generationConfig;
                            config.tool_call_grammar = std::make_shared<MimoToolGrammar>(
                                std::map<std::string, std::vector<std::string>>{{row % 2 ? "toolB" : "toolA", {"x"}}});
                            config.tool_call_grammar->Bind(vocabulary, {});
                            config.tool_call_grammar_state = config.tool_call_grammar->Advance(0, "<tool_call><function=");
                            config.tool_call_token_mask = config.tool_call_grammar->Mask(config.tool_call_grammar_state);
                        }
                        c->allTokens.assign(ids.begin(), ids.end()); c->allTokens.push_back(1);
                        c->intParams["promptLen"] = past; c->intParams["index"] = 0;
                    };
                    for (int row = 0; row < count; ++row) create(row);
                    size_t result = 0;
                    for (int segment = 0; segment < 6; ++segment) {
                        if (segment == 2) { OnResponseContextRemoved(contexts[1].get()); contexts[1].reset(); }
                        if (segment == 3) create(1);
                        std::vector<ResponseContext *> active;
                        for (int row = 0; row < count; ++row)
                            if (contexts[row] && (segment != 4 || row % groups == 0)) active.push_back(contexts[row].get());
                        if (segment % 2) std::reverse(active.begin(), active.end());
                        int step = 0;
                        auto publish = [&](const std::vector<int> &tokens) {
                            if (tokens.size() != active.size()) throw std::runtime_error("DP pipeline token count");
                            if (!overlap) reference.push_back(tokens);
                            else if (tokens != reference.at(result)) throw std::runtime_error("DP pipeline changed sampled tokens");
                            ++result; ++step;
                            for (size_t row = 0; row < active.size(); ++row) {
                                auto *c = active[row]; c->currentTokens[0] = tokens[row]; ++c->intParams["index"];
                                c->allTokens.push_back(tokens[row]);
                                auto &config = c->generationConfig;
                                if (config.tool_call_grammar) {
                                    config.tool_call_grammar_state = config.tool_call_grammar->AdvanceToken(
                                        config.tool_call_grammar_state, tokens[row]);
                                    if (config.tool_call_grammar_state < 0)
                                        throw std::runtime_error("DP pipeline emitted an illegal grammar token");
                                    config.tool_call_token_mask = config.tool_call_grammar->Mask(config.tool_call_grammar_state);
                                }
                            }
                        };
                        while (step < stepsPerSegment) {
                            auto pipeline = overlap ? CreateDecodePipeline(active) : nullptr;
                            if (pipeline && pipeline->Submit(0)) {
                                int slot = 0;
                                for (;;) {
                                    const bool next = step + 1 < stepsPerSegment && pipeline->Submit(1 - slot, slot);
                                    if (step + 1 < stepsPerSegment && !next)
                                        throw std::runtime_error("DP pipeline stopped at a page/checkpoint boundary");
                                    publish(pipeline->Collect(slot)); ++pipelined;
                                    if (!next) { pipeline->Drain(); break; }
                                    slot = 1 - slot;
                                }
                            } else {
                                std::vector<float> ids;
                                std::vector<Data> positions;
                                std::vector<Data *> pos;
                                std::vector<std::pair<Data *, Data *>> kv;
                                std::vector<GenerationConfig> configs;
                                std::vector<int> lengths(active.size(), 1);
                                for (auto *c : active) {
                                    configs.push_back(c->generationConfig);
                                    ids.push_back(c->currentTokens[0]);
                                    positions.emplace_back(FLOAT32, std::vector<int>{1, 1},
                                        std::vector<float>{float(c->intParams["promptLen"] + c->intParams["index"])});
                                    for (auto &pair : c->pastKeyValues) kv.emplace_back(&pair.first, &pair.second);
                                }
                                for (auto &position : positions) pos.push_back(&position);
                                publish(ForwardBatch(active.size(), Data(FLOAT32, {1, int(ids.size())}, ids), {}, pos,
                                    lengths, kv, configs, LastTokensManager()));
                            }
                            // At a drained boundary both root and local descriptors
                            // must describe exactly the published history.
                            for (auto *c : active) for (int layer = 0; layer < block_cnt; ++layer) {
                                const int past = c->intParams["promptLen"] + c->intParams["index"];
                                const int length = layer == 1 ? std::min(past, 127) : past;
                                for (Data *root : {&c->pastKeyValues[layer].first, &c->pastKeyValues[layer].second}) {
                                    if (root->dims[1] != length) throw std::runtime_error("DP pipeline root length");
                                    for (auto &local : root->multiDeviceDatas)
                                        if (local.second->dims[1] != length) throw std::runtime_error("DP pipeline local length");
                                }
                            }
                        }
                    }
                    for (auto &c : contexts) if (c) {
                        if (history && overlap) {
                            c->TryRecord(this);
                            restorePrompts.push_back(c->allTokens);
                            restorePrompts.push_back(c->allTokens);
                            auto &fork = restorePrompts.back();
                            fork.back() = (fork.back() + 1) % 251;
                        }
                        OnResponseContextRemoved(c.get());
                    }
                }
            } catch (...) { error = std::current_exception(); }
        });
        ready.store(true); mainLoop->join(); delete mainLoop; mainLoop = nullptr;
        if (error) std::rethrow_exception(error);
        if (pipelined != 6 * stepsPerSegment)
            throw std::runtime_error("DP pipeline lost steps at batch admission or during decode");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (verifyGraphCaptures != captures) throw std::runtime_error("DP pipeline recaptured during churn");
#endif
        if (history) {
            // Restore checkpoints produced by pipelined decode, including forks
            // with a changed suffix. Compare logits against cold recomputation.
            useRealScheduler = true; eos_token_id = -1; eos_token_ids.clear();
            auto infer = [&](const std::vector<int> &prompt) {
                GenerationConfig cfg; cfg.top_k = 1; cfg.output_logits = true;
                cfg.input_token_length = prompt.size(); cfg.output_token_limit = 1;
                int handle = LaunchResponseTokens(prompt, cfg);
                std::vector<float> logits, unused;
                if (FetchResponseLogits(handle, logits) < 0 || FetchResponseLogits(handle, unused) != -1)
                    throw std::runtime_error("pipeline checkpoint restore truncated response");
                return logits;
            };
            std::vector<std::vector<float>> hot;
            const int before = pagedRestores;
            for (const auto &prompt : restorePrompts) {
                hot.push_back(infer(prompt));
                if (lastPrefixLength < (startPast / GetPageLen()) * GetPageLen())
                    throw std::runtime_error("pipeline decode checkpoint lost");
            }
            if (pagedRestores - before != (int)restorePrompts.size() || hostRestores)
                throw std::runtime_error("pipeline checkpoint did not restore resident GPU state");
            SetSaveHistoryChat(false);
            for (size_t row = 0; row < restorePrompts.size(); ++row)
                RequireCloseLogits(infer(restorePrompts[row]).data(), hot[row], "pipeline checkpoint/fork logits");
        }
        std::cout << "ATTENTION DP PIPELINE PASS dp=" << groups << " pipelined=" << pipelined
                  << " history=" << history << " grammar=" << constrained << " restored=" << restorePrompts.size()
                  << " exact_steps=" << reference.size() << std::endl;
    }

    void AttentionDPServingPlanChecks(int groups) {
        // Called after the direct-forward serving checks. Exercise the trusted
        // scheduler path against identical graphs with full validation forced.
        std::vector<float> reference;
        std::exception_ptr error;
        std::atomic<bool> ready{false};
        int plans = 0, growth = 0, cow = 0;
        mainLoop = new std::thread([&] {
            while (!ready.load()) std::this_thread::yield();
            try {
                for (bool forceValidation : {true, false}) {
                    const int count = groups * 2;
                    std::vector<std::unique_ptr<ResponseContext>> contexts(count);
                    std::vector<int> past(count);
                    GenerationConfig config; config.top_k = 1; config.repeat_penalty = 1;
                    config.output_logits = true; config.output_token_limit = 128;
                    auto append = [&](int row, int tokens) {
                        std::vector<float> ids(tokens), pos(tokens);
                        for (int i = 0; i < tokens; ++i) {
                            pos[i] = past[row] + i; ids[i] = ((int)pos[i] * 7 + row) % 251;
                        }
                        Forward(Data(FLOAT32, {1, tokens}, ids), Data(), Data(FLOAT32, {1, tokens}, pos),
                            contexts[row]->pastKeyValues, config);
                        past[row] += tokens;
                    };
                    auto create = [&](int row) {
                        contexts[row].reset(new ResponseContext());
                        contexts[row]->Init(block_cnt, dataType, kvCacheDataType);
                        // Request creation assigns DP ownership through the scheduler.
                        OnResponseContextCreated(contexts[row].get());
                        past[row] = 0; append(row, 4089 + row % 3);
                    };
                    for (int row = 0; row < count; ++row) create(row);
                    size_t offset = 0;
                    for (int step = 0; step < 80; ++step) {
                        if (step == 16) {
                            OnResponseContextRemoved(contexts[1].get()); contexts[1].reset();
                        }
                        if (step == 24) create(1);
                        if (step == 40) append(0, 17);
                        std::vector<int> order;
                        for (int row = 0; row < count; ++row)
                            if (contexts[row] && (step < 48 || step >= 64 || row % groups == 0)) order.push_back(row);
                        if (step >= 32) std::reverse(order.begin(), order.end());
                        std::vector<float> ids(order.size());
                        std::vector<Data> positions(order.size());
                        std::vector<Data *> pos;
                        std::vector<std::pair<Data *, Data *>> kv;
                        std::vector<GenerationConfig> configs(order.size(), config);
                        std::vector<int> lengths(order.size(), 1);
                        std::vector<std::vector<float>> logits(order.size());
                        std::vector<std::vector<float> *> outputs;
                        std::vector<std::pair<Data *, int>> shared;
                        for (size_t i = 0; i < order.size(); ++i) {
                            int row = order[i]; ids[i] = (past[row] * 7 + row) % 251;
                            positions[i].CopyFrom(Data(FLOAT32, {1, 1}, {(float)past[row]}));
                            pos.push_back(&positions[i]); outputs.push_back(&logits[i]);
                            for (auto &pair : contexts[row]->pastKeyValues) kv.emplace_back(&pair.first, &pair.second);
                            const auto &local = *contexts[row]->pastKeyValues[0].first.multiDeviceDatas.begin()->second;
                            if (!forceValidation && past[row] >= (int)local.pageIndex.size() * local.pageLen) ++growth;
                            if (step == 72) for (Data *root : {&contexts[row]->pastKeyValues[0].first,
                                                            &contexts[row]->pastKeyValues[0].second})
                                for (auto &entry : root->multiDeviceDatas) {
                                    Data &cache = *entry.second;
                                    if (past[row] % cache.pageLen) {
                                        int page = cache.pageIndex[(past[row] - 1) / cache.pageLen];
                                        std::vector<int> pages{page}; cache.pagedKVCacheData->Pick(pages);
                                        shared.emplace_back(&cache, page);
                                    }
                                }
                        }
                        if (forceValidation || step == 76) NaiveN05GraphTestAccess::InvalidateAll(*this);
                        ForwardBatch(order.size(), Data(FLOAT32, {1, (int)order.size()}, ids), {}, pos,
                            lengths, kv, configs, LastTokensManager(), &outputs);
                        if (!forceValidation && NaiveN05GraphTestAccess::HasDPServingPlan(*this)) ++plans;
                        for (auto entry : shared) {
                            Data &cache = *entry.first;
                            if (cache.pageIndex[(cache.dims[1] - 2) / cache.pageLen] == entry.second)
                                throw std::runtime_error("DP serving did not copy shared tail");
                            cache.pagedKVCacheData->ReleasePageIndex(entry.second);
                            if (!forceValidation) ++cow;
                        }
                        for (size_t i = 0; i < order.size(); ++i) {
                            if (forceValidation) reference.insert(reference.end(), logits[i].begin(), logits[i].end());
                            else for (float value : logits[i]) if (value != reference.at(offset++))
                                throw std::runtime_error("DP serving binding reuse changed logits");
                            ++past[order[i]];
                        }
                    }
                    for (auto &context : contexts) if (context) OnResponseContextRemoved(context.get());
                }
            } catch (...) { error = std::current_exception(); }
        });
        ready.store(true); mainLoop->join(); delete mainLoop; mainLoop = nullptr;
        if (error) std::rethrow_exception(error);
        if (plans < 64 || !growth || !cow) throw std::runtime_error("DP serving plan coverage missing");
        std::cout << "ATTENTION DP SERVING PLAN PASS exact_logits=" << reference.size()
                  << " plans=" << plans << " growth=" << growth << " cow=" << cow << std::endl;
    }

    void AttentionDPAdmission(int groups, bool batchPrefill, bool scheduled = false) {
        ConfigureAttentionParallel(groups);
        SetSaveHistoryChat(false); maxBatch = groups * 2; max_positions = 512;
        SetMaxTokens(512); SetChunkedPrefillSize(128); WarmUp();
        useRealScheduler = true; eos_token_id = -1; eos_token_ids.clear();
        if (batchPrefill) SetPrefillBatching(1024, 10);
        if (scheduled && !SetPrefillScheduling(true, groups * 2, true, 1, 1))
            throw std::runtime_error("DP chunk policy rejected");
        // Each group can fit only one 512-token request. The second wave
        // must queue, while the other group continues to make progress.
        std::vector<int> handles;
        std::vector<std::vector<int>> prompts(groups * 3, std::vector<int>(448));
        if (scheduled) for (size_t row = 0; row < prompts.size(); ++row) prompts[row].resize(385 + 32 * (row % 2));
        for (size_t row = 0; row < prompts.size(); ++row) {
            for (size_t i = 0; i < prompts[row].size(); ++i) prompts[row][i] = (i * 7 + row) % 251;
            GenerationConfig config; config.top_k = 1; config.output_logits = true;
            config.input_token_length = prompts[row].size(); config.output_token_limit = 64;
            handles.push_back(LaunchResponseTokens(prompts[row], config));
        }
        std::vector<std::vector<float>> finalLogits(handles.size());
        for (size_t row = 0; row < handles.size(); ++row) {
            for (int step = 0; step < 64; ++step) {
                std::vector<float> logits;
                int token = FetchResponseLogits(handles[row], logits);
                if (token < 0) throw std::runtime_error("DP pool pressure truncated response");
                if (step < 63) prompts[row].push_back(token);
                else finalLogits[row] = std::move(logits);
            }
            std::vector<float> unused;
            if (FetchResponseLogits(handles[row], unused) != -1)
                throw std::runtime_error("DP pool completion did not finish");
        }
        ShutdownRuntime();
        // Physical pools include the reserved partial page per request. At
        // larger DP counts this can fit more than the nominal 512 tokens.
        const auto *pool = GetPagedKVCacheManager(0, true);
        const int pagesPerRequest = (prompts.front().size() + pool->pageLen - 1) / pool->pageLen;
        const int capacity = std::min(maxBatch, groups * (pool->maxPages / pagesPerRequest));
        if (largestDecodeBatch > capacity) throw std::runtime_error("DP pool over-admitted requests");
        for (size_t row = 0; row < prompts.size(); ++row) {
            std::vector<float> ids(prompts[row].begin(), prompts[row].end()), pos(ids.size()), logits;
            std::iota(pos.begin(), pos.end(), 0.f);
            std::vector<std::pair<Data, Data>> cache(block_cnt);
            GenerationConfig config; config.output_logits = true; config.output_token_limit = 1;
            config.input_token_length = ids.size();
            Forward(Data(FLOAT32, {1, (int)ids.size()}, ids), Data(),
                Data(FLOAT32, {1, (int)pos.size()}, pos), cache, config, LastTokensManager(), &logits);
            RequireCloseLogits(finalLogits[row].data(), logits, "DP physical admission logits");
        }
        std::cout << "ATTENTION DP ADMISSION PASS batch_prefill=" << batchPrefill
                  << " max_decode_batch=" << largestDecodeBatch << std::endl;
    }

    std::vector<std::vector<float>> AttentionDPIndexer(int groups, bool sharded, bool graph, bool sparse = false) {
        ConfigureAttentionParallel(groups);
        SetIndexerTPStorage(false, sharded); SetIndexerDataType(FP8_E4M3);
        maxBatch = groups + 1; SetMaxTokens(32768); SetChunkedPrefillSize(2304);
        if (sparse) {
            KvMemConfig cfg; cfg.enabled=true; cfg.maxTokens=4096; cfg.residentTokens=2048;
            cfg.prefillTokens=2304; cfg.hostBytes=1ULL<<30; ConfigureKvMem(cfg);
        }
        // Decode may only replay shapes prepared during warmup.
        SetSaveHistoryChat(false); SetCudaGraph(graph); WarmUp();
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int graphLaunches = verifyGraphLaunches;
#endif
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<Cache> caches(maxBatch); std::vector<int> past(maxBatch, 0);
        for (auto &cache : caches) cache.resize(block_cnt);
        GenerationConfig config; config.input_token_length = 2304; config.output_token_limit = 128;
        std::vector<std::vector<float>> result;
        LogitsSelection selection; selection.cudaLogits = true;
        for (int turn = 0; turn < 7; ++turn) {
            std::vector<int> order, lengths;
            std::vector<float> ids, positions;
            std::vector<std::pair<Data *, Data *>> pointers;
            for (int i = 0; i < maxBatch; ++i) if (turn != 4 || i % groups == 0)
                order.push_back(turn == 4 ? i : maxBatch - i - 1);
            for (int owner : order) {
                int count = turn ? 1 : 2051 + owner * 13;
                lengths.push_back(count);
                for (int i = 0; i < count; ++i) {
                    positions.push_back(past[owner] + i);
                    ids.push_back((past[owner] + i + owner * 17) % 251);
                }
                for (auto &layer : caches[owner]) pointers.emplace_back(&layer.first, &layer.second);
            }
            std::vector<GenerationConfig> configs(order.size(), config);
            TargetBatch batch{pointers, configs, lengths, block_cnt};
            TargetCapture capture; capture.collectHidden = false; capture.selection = &selection;
            Cache unused;
            auto logits = RunDraftTarget(Data(FLOAT32, {1, (int)ids.size()}, ids),
                Data(FLOAT32, {1, (int)positions.size()}, positions), unused, config, capture, &batch);
            logits.ToDevice(CPU);
            result.emplace_back((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
            for (size_t i = 0; i < order.size(); ++i) past[order[i]] += lengths[i];
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (graph && verifyGraphLaunches <= graphLaunches) throw std::runtime_error("DP Indexer/KVMem did not replay Graph");
#endif
        return result;
    }

    void CheckDraftHeadRows(const std::vector<int> &anchors, const std::vector<DraftContext *> &contexts) {
        // Non-monotone owner order, unequal prefix lengths and empty owners must preserve the
        // row layout of the original full-backbone gather and sharded vocabulary projection.
        const std::vector<int> limits{2, 1, 3};
        Data hidden;
        if (!RunDraftBatch(anchors, contexts, hidden)) throw std::runtime_error("draft hidden reference");
        hidden.ToDevice(CPU);
        Data packed(BFLOAT16, {1, 6, embed_dim});
        packed.Allocate();
        size_t dest = 0;
        for (size_t i = 0; i < limits.size(); ++i) {
            const size_t bytes = size_t(limits[i]) * embed_dim * sizeof(uint16_t);
            std::memcpy(packed.cpuData + dest, hidden.cpuData + i * draftBlock * embed_dim * sizeof(uint16_t), bytes);
            dest += bytes;
        }
        std::vector<uint8_t> expected(packed.cpuData, packed.cpuData + dest);
        packed.ToDevice(CUDA, std::vector<int>{0});
        Data reference = RunDraftHead(packed);
        std::vector<uint16_t> expectedLogits(reference.Count(0));
        FastllmCudaCopyFromDeviceToHost(expectedLogits.data(), reference.cudaData, reference.GetBytes());
        std::vector<Data> inputs, logits;
        DraftHeadShards shards{limits, inputs, logits};
        if (!RunDraftBatch(anchors, contexts, hidden, 0, &shards)) throw std::runtime_error("draft shard fallback");
        int offset = 0;
        for (int rank = 0; rank < ranks; ++rank) {
            FastllmCudaSetDevice(rank);
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("reading draft shard");
            auto &input = inputs.at(rank), &shard = logits.at(rank);
            input.ToDevice(CPU); shard.ToDevice(CPU);
            if (input.GetBytes() != expected.size() || std::memcmp(input.cpuData, expected.data(), expected.size()))
                throw std::runtime_error("direct draft shard input differs from packed BF16 reference");
            const int width = shard.dims.back(), vocab = reference.dims.back();
            for (int row = 0; row < packed.dims[1]; ++row) {
                const size_t src = size_t(row) * width * sizeof(uint16_t);
                const size_t dst = size_t(row) * vocab + offset;
                if (std::memcmp(shard.cpuData + src, expectedLogits.data() + dst, width * sizeof(uint16_t)))
                    throw std::runtime_error("direct draft logits differ from joined BF16 reference");
            }
            offset += width;
        }
        if (offset != reference.dims.back()) throw std::runtime_error("draft vocabulary coverage");
        FastllmCudaSetDevice(0);
    }

    void AttentionDPSpark(int groups, int candidates, bool sample, bool finiteTopK = false, bool sampleOracle = false, bool toolGrammar = false) {
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        const int rejectionCalls = batchedRejectionCalls;
        inspectDPRejection = sample; rejectionDevices.clear();
#endif
        ConfigureAttentionParallel(groups);
        draftEnabled = canDoConcurrentForward = true;
        draftLayers=2; draftBlock=7; draftTokens=candidates;
        draftHeads=8; draftKvHeads=2; draftHeadDim=32; draftWindow=1024;
        draftConfidenceThreshold=0; draftTargetLayers={0,1};
        AddDraftTestWeights(weight,draftLayers,draftKvHeads,256,true);
        std::map<std::string, std::vector<uint8_t>> markovWeights;
        for (const char *name : {"dspark.markov_head.markov_w1.weight", "dspark.markov_head.markov_w2.weight"}) {
            const Data &w = weight[name];
            markovWeights[name] = std::vector<uint8_t>(w.cpuData, w.cpuData + w.GetBytes());
        }
        // Include multiple requests on at least one draft owner even when
        // the target uses a single attention group (pure TP).
        const int requests=std::max(groups,ranks)+1;
        using Cache=std::vector<std::pair<Data,Data>>;
        std::vector<Cache> caches(requests), reference(requests);
        std::vector<int> anchors(requests), expected(requests), emitted(requests, 0);
        std::vector<GenerationConfig> configs(requests);
        std::shared_ptr<MimoToolGrammar> grammar;
        if (toolGrammar) {
            std::vector<std::string> vocabulary(256, "v");
            const std::vector<std::string> markers{"<tool_call>", "<function=", "alpha", ">",
                "<parameter=x>", "v", "</parameter>", "</function>", "</tool_call>",
                "beta", "y", "<parameter=y>", " ", "<think>", "</think>"};
            std::copy(markers.begin(), markers.end(), vocabulary.begin());
            grammar = std::make_shared<MimoToolGrammar>(
                std::map<std::string, std::vector<std::string>>{{"alpha", {"x"}}, {"beta", {"y"}}});
            for (int i = 0; i < (int)vocabulary.size(); ++i) weight.tokenizer.Insert(vocabulary[i], i);
        }
        for(int i=0;i<requests;++i) {
            caches[i].resize(block_cnt); reference[i].resize(block_cnt);
            auto &cfg=configs[i]; cfg.input_token_length=19+i; cfg.output_token_limit=25+i;
            cfg.top_k=sample ? (finiteTopK ? 50 : weight["lm_head.weight"].dims[0]) : 1; cfg.top_p=sampleOracle ? 1e-6f : sample ? .95f : 1.f; cfg.temperature=sample ? 1.f : 0.f;
            if (grammar) {
                cfg.tool_call_grammar = grammar;
                cfg.tool_call_grammar_state = grammar->Advance(0, i % 3 == 0 ? "<tool_call><function=" :
                    i % 3 == 1 ? "<tool_call><function=alpha>" : "<tool_call><function=beta><parameter=y>");
                PrepareToolCallConstraint(cfg);
            }
            if (cfg.IsSimpleGreedy() == sample) throw std::runtime_error("DP test sampling mode");
            std::vector<float> ids(19+i), pos(19+i); std::iota(pos.begin(),pos.end(),0.f);
            for(size_t j=0;j<ids.size();++j) ids[j]=(j+i*19)%251;
            Data input(FLOAT32,{1,(int)ids.size()},ids), positions(FLOAT32,{1,(int)ids.size()},pos);
            anchors[i]=Forward(input,Data(),positions,caches[i],cfg);
            if (grammar) {
                if (!cfg.AllowsToolToken(anchors[i])) throw std::runtime_error("Constrained prefill token invalid");
                AdvanceToolCallGrammar(cfg, anchors[i]); PrepareToolCallConstraint(cfg);
            }
            if(!sample) {
                draftEnabled=false; expected[i]=Forward(input,Data(),positions,reference[i],cfg); draftEnabled=true;
                if(anchors[i]!=expected[i]) throw std::runtime_error("DP draft prefill token mismatch");
            }
        }
        if (CanShardDraftHead()) {
            const int last = requests - 1;
            CheckDraftHeadRows({anchors[last], anchors[1], anchors[0]},
                {draftContexts.at(&caches[last]).get(), draftContexts.at(&caches[1]).get(),
                 draftContexts.at(&caches[0]).get()});
        }
        for(int turn=0;turn<24;++turn) {
            std::vector<int> order;
            for (int i = 0; i < requests; ++i)
                if ((turn != 8 || i == requests - 1) && (turn != 9 || i % std::max(2, groups) != 0)) order.push_back(i);
            if (turn % 2) std::reverse(order.begin(), order.end());
            std::vector<Data> positions;
            std::vector<Data*> pos;
            std::vector<float> ids;
            std::vector<GenerationConfig> activeConfigs;
            std::vector<std::pair<Data*,Data*>> kv;
            for(int i : order) {
                positions.emplace_back(FLOAT32,std::vector<int>{1,1},std::vector<float>{float(configs[i].input_token_length+emitted[i])});
                ids.push_back(anchors[i]); activeConfigs.push_back(configs[i]);
                for(auto &layer:caches[i]) kv.emplace_back(&layer.first,&layer.second);
            }
            for(auto &p:positions) pos.push_back(&p);
            auto tokens=ForwardBatch(order.size(),Data(FLOAT32,{1,(int)order.size()},ids),{},pos,
                std::vector<int>(order.size(),1),kv,activeConfigs,LastTokensManager());
            if(tokens.size()!=order.size()) throw std::runtime_error("DP DSpark missing output");
            for(size_t index=0; index<order.size(); ++index) {
                const int i=order[index];
                if(tokens[index]<0 || tokens[index]>=256) throw std::runtime_error("DP DSpark invalid token");
                if(!sample) {
                    draftEnabled=false;
                    expected[i]=Forward(Data(FLOAT32,{1,1},{float(expected[i])}),Data(),positions[index],reference[i],configs[i]);
                    draftEnabled=true;
                    if(tokens[index]!=expected[i]) throw std::runtime_error("DP DSpark greedy oracle mismatch turn="+std::to_string(turn));
                }
                auto &ctx=*draftContexts.at(&caches[i]);
                if(ctx.committed!=caches[i][0].first.dims[1]) throw std::runtime_error("DP draft/target commit mismatch");
                if (grammar) {
                    if (!configs[i].AllowsToolToken(tokens[index])) throw std::runtime_error("Distributed rejection violated grammar");
                    AdvanceToolCallGrammar(configs[i], tokens[index]); PrepareToolCallConstraint(configs[i]);
                }
                anchors[i]=tokens[index]; ++emitted[i];
            }
        }
        uint64_t rounds=0,proposed=0,accepted=0;
        for(auto &cache:caches) {
            const auto &ctx=*draftContexts.at(&cache);
            if(!ctx.rounds || !ctx.proposed) throw std::runtime_error("DP DSpark silently disabled");
            rounds+=ctx.rounds;proposed+=ctx.proposed;accepted+=ctx.accepted;
            draftContexts.erase(&cache);
        }
        // The first DP proposal must upload the CPU-loaded Markov weights,
        // before replicating them to the owners. Check their exact bytes.
        for (const auto &entry : markovWeights) {
            Data host(weight[entry.first]); host.ToDevice(DataDevice::CPU);
            if (host.GetBytes() != entry.second.size() ||
                    std::memcmp(host.cpuData, entry.second.data(), entry.second.size()) != 0)
                throw std::runtime_error("DP sampling did not preserve CPU-loaded Markov weights");
        }
        if(draftBlock!=7 || draftTokens!=candidates) throw std::runtime_error("DP draft block size changed");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (sample && batchedRejectionCalls <= rejectionCalls)
            throw std::runtime_error("DP rejection sampling did not batch requests");
        inspectDPRejection = false;
        const char *draftMode = std::getenv("FASTLLM_DSPARK_TP");
        if (sample && draftMode && std::string(draftMode).find("dp:") == 0 &&
                rejectionDevices.size() != (size_t)std::stoi(std::string(draftMode).substr(3)))
            throw std::runtime_error("Rejection sampling did not run on every draft owner");
#endif
        std::cout<<"ATTENTION DP DSPARK PASS dp="<<groups<<" candidates="<<candidates
                 <<" sample="<<sample<<" finite_top_k="<<finiteTopK<<" rounds="<<rounds<<" proposed="<<proposed<<" accepted="<<accepted<<std::endl;
    }

    std::vector<std::vector<float>> AttentionDPVerification(int groups, bool batched, bool scatter = false) {
        ConfigureAttentionParallel(groups);
        draftTargetLayers = {0, 1};
        using Cache = std::vector<std::pair<Data, Data>>;
        const int requests = groups * 2 + 1;
        std::vector<Cache> cache(requests);
        std::vector<int> past(requests);
        GenerationConfig config; config.output_token_limit = 128; config.input_token_length = 64;
        LogitsSelection selection; selection.cudaLogits = true;
        auto values = [](int owner, int start, int rows, bool positions) {
            std::vector<float> out(rows);
            for (int i = 0; i < rows; ++i) out[i] = positions ? start + i : (start + i + owner * 19) % 251;
            return Data(FLOAT32, {1, rows}, out);
        };
        auto host = [](const Data &source) {
            Data data(source); ToDataType(data, FLOAT32); data.ToDevice(CPU);
            return std::vector<float>((float *)data.cpuData, (float *)data.cpuData + data.Count(0));
        };
        for (int owner = 0; owner < requests; ++owner) {
            cache[owner].resize(block_cnt); past[owner] = 19 + owner;
            TargetCapture capture; capture.selection = &selection;
            RunDraftTarget(values(owner, 0, past[owner], false), values(owner, 0, past[owner], true),
                cache[owner], config, capture);
        }
        std::vector<std::vector<float>> result;
        for (int turn = 0; turn < 5; ++turn) {
            std::vector<int> order, lengths, before, kept;
            for (int i = 0; i < requests; ++i) if (turn != 3 || i % groups == 0)
                order.push_back(turn % 2 ? requests - 1 - i : i);
            std::vector<float> ids, positions;
            std::vector<std::pair<Data *, Data *>> kv;
            std::vector<Cache *> roots;
            for (size_t i = 0; i < order.size(); ++i) {
                const int owner = order[i], rows = 1 + (turn * 3 + i) % 8;
                lengths.push_back(rows); before.push_back(past[owner]); kept.push_back((turn + i) % (rows + 1));
                roots.push_back(&cache[owner]);
                auto input = values(owner, past[owner], rows, false), pos = values(owner, past[owner], rows, true);
                ids.insert(ids.end(), (float *)input.cpuData, (float *)input.cpuData + rows);
                positions.insert(positions.end(), (float *)pos.cpuData, (float *)pos.cpuData + rows);
                for (auto &pair : cache[owner]) kv.emplace_back(&pair.first, &pair.second);
            }
            std::vector<GenerationConfig> configs(order.size(), config);
            TargetBatch batch{kv, configs, lengths, block_cnt};
            std::vector<std::vector<float>> logits(order.size());
            std::vector<std::vector<std::vector<float>>> features(order.size());
            if (batched) {
                Cache unused; TargetCapture capture; capture.verifying = true; capture.selection = &selection;
                const auto devices = PDDevices();
                std::vector<Data> destinations(order.size());
                if (scatter) for (size_t i = 0; i < order.size(); ++i) {
                    auto &out = destinations[i]; out.dataType = FLOAT32; out.Resize({lengths[i], 256});
                    out.ToDevice(CUDA, {devices[(order[i] + 1) % devices.size()]}, false); out.Allocate(false);
                    capture.logitsDestinations.push_back(&out);
                }
                auto output = RunDraftTarget(Data(FLOAT32,{1,(int)ids.size()},ids),
                    Data(FLOAT32,{1,(int)positions.size()},positions),unused,config,capture,&batch);
                auto all = scatter ? std::vector<float>{} : host(output);
                int offset = 0;
                for (size_t i = 0; i < order.size(); ++i) {
                    if (scatter) logits[i] = host(destinations[i]);
                    else logits[i].assign(all.begin()+offset*256, all.begin()+(offset+lengths[i])*256);
                    for (const auto &feature : capture.hidden) {
                        auto data = host(feature.second);
                        features[i].emplace_back(data.begin()+offset*256, data.begin()+(offset+lengths[i])*256);
                    }
                    offset += lengths[i];
                }
                CommitTargetCaches(roots, before, kept, capture.ringVerify);
            } else for (size_t i = 0; i < order.size(); ++i) {
                const int owner=order[i]; TargetCapture capture; capture.verifying=true; capture.selection=&selection;
                auto output = RunDraftTarget(values(owner,past[owner],lengths[i],false),
                    values(owner,past[owner],lengths[i],true),cache[owner],config,capture);
                logits[i]=host(output);
                for(const auto &feature:capture.hidden) features[i].push_back(host(feature.second));
                CommitTargetCache(cache[owner], before[i], kept[i], capture.ringVerify);
            }
            for (size_t i = 0; i < order.size(); ++i) {
                past[order[i]] += kept[i]; result.push_back(logits[i]);
                if (features[i].size()!=2) throw std::runtime_error("DP missing draft target features");
                for (auto &feature:features[i]) result.push_back(std::move(feature));
                for (int layer=0;layer<block_cnt;++layer) {
                    int expected=layer ? std::min(past[order[i]],7):past[order[i]];
                    if(cache[order[i]][layer].first.dims[1]!=expected)
                        throw std::runtime_error("DP verification rollback mismatch");
                }
            }
        }
        return result;
    }

    std::vector<std::vector<float>> AttentionDPChecks(int groups, bool batched, bool worldReference = false, bool pooled = false) {
        ConfigureAttentionParallel(worldReference ? 1 : groups);
        const int layoutGroups = worldReference ? 1 : groups;
        if (pooled) {
            SetSaveHistoryChat(false); maxBatch = groups * 2 + 1;
            SetMaxTokens(8192); SetChunkedPrefillSize(128); WarmUp();
        }
        using Cache = std::vector<std::pair<Data, Data>>;
        const int requests = groups * 2 + 1;
        std::vector<Cache> caches(requests);
        std::vector<int> past(requests, 0);
        for (auto &cache : caches) for (int layer = 0; layer < block_cnt; ++layer)
            cache.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
        std::vector<std::vector<float>> results;
        GenerationConfig config; config.output_logits = true; config.output_token_limit = 256;
        for (int turn = 0; turn < 5; ++turn) {
            // Different lengths, reordered requests and a group with no rows.
            std::vector<int> order;
            for (int i = 0; i < requests; ++i)
                if (turn != 3 || i % groups == 0) order.push_back(turn % 2 ? requests - i - 1 : i);
            std::vector<float> ids;
            std::vector<Data> positions;
            std::vector<int> lengths;
            std::vector<std::pair<Data *, Data *>> pointers;
            for (int owner : order) {
                const int count = turn == 0 ? 3 + owner : turn == 1 ? 17 + owner : 1;
                lengths.push_back(count);
                std::vector<float> pos(count);
                for (int i = 0; i < count; ++i) {
                    ids.push_back((past[owner] + i + owner * 19) % 251);
                    pos[i] = past[owner] + i;
                }
                positions.emplace_back(FLOAT32, std::vector<int>{1, count}, pos);
                for (auto &layer : caches[owner]) pointers.emplace_back(&layer.first, &layer.second);
            }
            std::vector<std::vector<float>> logits(order.size());
            if (batched) {
                std::vector<Data *> pos;
                std::vector<std::vector<float> *> output;
                for (size_t i = 0; i < order.size(); ++i) { pos.push_back(&positions[i]); output.push_back(&logits[i]); }
                ForwardBatch(order.size(), Data(FLOAT32, {1, (int)ids.size()}, ids), {}, pos, lengths,
                    pointers, std::vector<GenerationConfig>(order.size(), config), LastTokensManager(), &output);
            } else {
                size_t offset = 0;
                for (size_t i = 0; i < order.size(); ++i) {
                    std::vector<float> row(ids.begin() + offset, ids.begin() + offset + lengths[i]);
                    Forward(Data(FLOAT32, {1, lengths[i]}, row), Data(), positions[i], caches[order[i]],
                        config, LastTokensManager(), &logits[i]);
                    offset += lengths[i];
                }
            }
            if (batched && !pooled && layoutGroups == ranks && ranks > 1 && turn == 1)
                NaiveN05GraphTestAccess::CheckPrefillIndexSlots(*this);
            for (size_t i = 0; i < order.size(); ++i) {
                const int owner = order[i]; past[owner] += lengths[i];
                results.push_back(logits[i]);
                for (int layer = 0; layer < block_cnt; ++layer)
                    for (Data *root : {&caches[owner][layer].first, &caches[owner][layer].second}) {
                        if (root->multiDeviceDatas.size() != size_t(ranks / layoutGroups) ||
                            root->dataDeviceIds.size() != size_t(ranks / layoutGroups))
                            throw std::runtime_error("DP KV replicated outside its group");
                        const int expected = layer ? std::min(past[owner], 7) : past[owner];
                        if (root->dims[1] != expected) throw std::runtime_error("DP root cache length mismatch");
                        for (const auto &part : root->multiDeviceDatas) {
                            if (part.second->dims[1] != expected)
                                throw std::runtime_error("DP local cache length mismatch");
                            if (pooled && layer == 0 && !part.second->isPagedKVCache)
                                throw std::runtime_error("DP full KV did not use the bounded page pool");
                        }
                    }
            }
        }
        return results;
    }

    std::vector<std::vector<float>> Run() {
        if (RetainCudaWorkspace() != (ranks > 1))
            throw std::runtime_error("unexpected serial/TP workspace policy");
        WarmUp();
        if (elementsInKVCachePerToken != std::max(4, ranks) * 48 + ranks * 128)
            throw std::runtime_error("physical KV cache accounting mismatch");
        std::vector<std::pair<Data, Data>> kv;
        for (int i = 0; i < 2; ++i)
            kv.emplace_back(Data(BFLOAT16), Data(BFLOAT16));
        std::vector<std::vector<float>> out;
        int past = 0;
        for (int n : {3, 17, 1, 1}) {
            std::vector<float> ids(n), positions(n);
            for (int i = 0; i < n; ++i) {
                ids[i] = (past + i) * 3 % 256;
                positions[i] = past + i;
            }
            Data input(FLOAT32, {1, n}, ids), pos(FLOAT32, {1, n}, positions);
            GenerationConfig cfg;
            cfg.output_logits = true;
            std::vector<float> logits;
            Forward(input, Data(), pos, kv, cfg, LastTokensManager(), &logits);
            out.push_back(logits);
            past += n;
            if (kv[0].first.dims[1] != past || kv[1].first.dims[1] != std::min(past, 7))
                throw std::runtime_error("cache metadata mismatch");
        }
        return out;
    }

    void VerifyBatches(bool layerSharding = false) {
        if (layerSharding) SetIndexerTPStorage(true);
        preparingGraphs = draftCapturing = true; // Explicit operator preparation fixture.
        draftEnabled = true;
        draftTargetLayers = {0, 1};
        GenerationConfig cfg;
        for (std::vector<int> past : {std::vector<int>{257, 2307, 43, 511, 2043, 4089, 31, 3007},
                                     std::vector<int>{2045, 4093, 127, 2047, 1023, 63, 41, 3017},
                                     std::vector<int>{2307, 2312, 2317, 2322, 2327, 2332, 2337, 2342}}) {
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<Cache> reference(past.size()), actual(past.size());
        auto input = [](int sequence, int start, int rows, bool positions) {
            std::vector<float> values(rows);
            for (int i = 0; i < rows; ++i)
                values[i] = positions ? start + i : ((start + i) * 13 + sequence * 71) % 256;
            return Data(FLOAT32, {1, rows}, values);
        };
        for (int b = 0; b < (int)past.size(); ++b) for (Cache *cache : {&reference[b], &actual[b]}) {
            cache->resize(block_cnt);
            TargetCapture capture;
            RunDraftTarget(input(b, 0, past[b], false), input(b, 0, past[b], true), *cache, cfg, capture);
        }
        const bool rebind = past.front() == 2307;
        const bool boundary = past.front() == 2045;
        int checks = 0;
        for (auto lengths : {std::vector<int>{6, 6}, {6, 6}, {6, 6}, {6, 3, 1}, {6, 3, 1}, {2, 6, 4}, {2, 6, 4}, {6, 6, 6, 6, 6, 6}, {6, 6, 6, 6, 6, 6}, {6, 6, 6, 6, 6, 6, 6, 6}, {6, 6, 6, 6, 6, 6, 6, 6}, {8, 7, 6, 5, 4, 3, 2, 1}, {8, 7, 6, 5, 4, 3, 2, 1}, {6, 6}}) {
            if (rebind && checks) {
                std::rotate(actual.begin(), actual.begin() + 1, actual.end());
                std::rotate(reference.begin(), reference.begin() + 1, reference.end());
                std::rotate(past.begin(), past.begin() + 1, past.end());
            }
            const int batch = lengths.size();
            std::vector<float> ids, positions;
            std::vector<std::vector<float>> expected(batch);
            std::vector<bool> referenceRing(batch);
            std::vector<std::pair<Data *, Data *>> caches;
            std::vector<GenerationConfig> configs(batch, cfg);
            for (int b = 0; b < batch; ++b) {
                Data id = input(b, past[b], lengths[b], false), pos = input(b, past[b], lengths[b], true);
                ids.insert(ids.end(), (float *)id.cpuData, (float *)id.cpuData + lengths[b]);
                positions.insert(positions.end(), (float *)pos.cpuData, (float *)pos.cpuData + lengths[b]);
                TargetCapture capture; capture.verifying = true;
                SetCudaGraph(false);
                Data logits = RunDraftTarget(id, pos, reference[b], cfg, capture);
                SetCudaGraph(true);
                referenceRing[b] = capture.ringVerify;
                logits.ToDevice(DataDevice::CPU);
                expected[b].assign((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
                for (auto &layer : actual[b]) caches.emplace_back(&layer.first, &layer.second);
            }
            TargetBatch requests{caches, configs, lengths, block_cnt};
            TargetCapture capture; capture.verifying = true;
            capture.borrowOutputs = (checks % 3) != 0;
            LogitsSelection selection; selection.cudaLogits = true; capture.selection = &selection;
            Cache unused;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            const int launches = verifyGraphLaunches, captures = verifyGraphCaptures;
            const int broadcasts = verifyIndexerBroadcasts;
#endif
            Data logits = RunDraftTarget(Data(FLOAT32, {1, (int)ids.size()}, ids),
                Data(FLOAT32, {1, (int)positions.size()}, positions), unused, cfg, capture, &requests);
            #ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            if (layerSharding && checks == 0 && verifyIndexerBroadcasts - broadcasts != ranks)
                throw std::runtime_error("verification broadcast an unused SWA Indexer buffer");
            if (checks == 4 && !failVerifyBegin && !failVerifyInstantiate &&
                verifyGraphLaunches - launches != ranks)
                throw std::runtime_error("multi-request verification did not replay one graph per rank");
            if (rebind && checks == 4 && !failVerifyBegin && !failVerifyInstantiate &&
                verifyGraphCaptures != captures)
                throw std::runtime_error("request replacement recaptured its verification graph");
#endif
            if (!boundary && checks == 0)
                NaiveN05GraphTestAccess::CheckRejectedVerificationReuse(*this,
                    Data(FLOAT32, {1, (int)ids.size()}, ids), requests);
            NaiveN05GraphTestAccess::CheckSharedVerificationWorkspace(*this, ranks);
            if (logits.dataDevice != DataDevice::CUDA || logits.Count(0) != ids.size() * 256)
                throw std::runtime_error("batch verification did not return all device rows");
            if (logits.isFake != capture.borrowOutputs)
                throw std::runtime_error("batch verification output ownership mismatch");
            // Borrowed CUDA views cannot migrate their backing allocation.
            // Materialize an owned host copy for the numerical oracle.
            Data hostLogits(logits);
            hostLogits.ToDevice(DataDevice::CPU);
            std::vector<Cache *> commitCaches;
            std::vector<int> commitPast, commitCounts;
            for (int b = 0; b < batch; ++b) {
                commitCaches.push_back(&actual[b]); commitPast.push_back(past[b]);
                commitCounts.push_back(std::min(lengths[b], 1 + (b + checks + b) % 5));
            }
            CommitTargetCaches(commitCaches, commitPast, commitCounts, capture.ringVerify);
            int offset = 0;
            for (int b = 0; b < batch; ++b) {
                RequireCloseLogits((float *)hostLogits.cpuData + offset * 256, expected[b], "batch verify logits b=" + std::to_string(b) + " past=" + std::to_string(past[b]) + " check=" + std::to_string(checks));
                offset += lengths[b];
                // Different rollback lengths, followed by another verify round,
                // exercise sequence isolation and the second request's SWA ring.
                const int keep = std::min(lengths[b], 1 + (b + checks) % 5);
                CommitTargetCache(reference[b], past[b], keep, referenceRing[b]);

                past[b] += keep;
                for (int layer = 0; layer < block_cnt; ++layer) {
                    if (actual[b][layer].first.dims != reference[b][layer].first.dims)
                        throw std::runtime_error("batch verify rollback metadata mismatch");
                    for (const auto &rank : actual[b][layer].first.multiDeviceDatas)
                        if (rank.second->dims != reference[b][layer].first.multiDeviceDatas.at(rank.first)->dims)
                            throw std::runtime_error("batch verify rank rollback metadata mismatch");
                }
                ++checks;
            }
        }
        std::cout << "VERIFY BATCH PASS checks=" << checks << " relative=" << largestLogitRelative
                  << " maximum=" << largestLogitAbsolute << std::endl;
        }
    }

    void VerifySelections(int ranks) {
        preparingGraphs = draftCapturing = true; // Explicit operator preparation fixture.
        draftEnabled = true;
        draftTargetLayers = {0, 1};
        int checks = 0;
        for (int topk : {1, 4, 50, 256}) {
            GenerationConfig cfg; cfg.top_k = topk; cfg.temperature = .7f; cfg.top_p = .8f;
            std::vector<std::vector<float>> expectedLogits;
            std::vector<std::map<int, std::vector<char>>> expectedHidden;
            for (bool reference : {true, false}) {
                std::vector<std::pair<Data, Data>> kv(2);
                int past = 0, step = 0;
                for (int rows : {3, 8, 8, 8, 1, 3, 8, 8}) {
                    std::vector<float> ids(rows), pos(rows);
                    for (int row = 0; row < rows; ++row) { ids[row] = (past + row) * 3 % 256; pos[row] = past + row; }
                    Data input(FLOAT32, {1, rows}, ids), positions(FLOAT32, {1, rows}, pos);
                    TargetCapture capture; capture.verifying = past > 0;
                    auto selection = SelectLogits(cfg, true);
                    if (topk == 256) selection.cudaLogits = true;
                    if (!reference) capture.selection = &selection;
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                    int launches = verifyGraphLaunches;
#endif
                    Data logits = RunDraftTarget(input, positions, kv, cfg, capture);
                    if (reference) {
                        logits.ToDevice(DataDevice::CPU);
                        expectedLogits.emplace_back((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
                        expectedHidden.emplace_back();
                    } else {
                        if (topk == 256) {
                            if (logits.dataDevice != DataDevice::CUDA ||
                                logits.dataDeviceIds != std::vector<int>{0} ||
                                !selection.candidates.dims.empty() || !selection.sampledTokens.empty())
                                throw std::runtime_error("verify device logits missing or sampled early");
                            logits.ToDevice(DataDevice::CPU);
                            if (logits.Count(0) != expectedLogits[step].size() ||
                                std::memcmp(logits.cpuData, expectedLogits[step].data(), logits.GetBytes()))
                                throw std::runtime_error("verify device logits differ from CPU shards");
                        } else if (selection.candidates.dims.empty() || !logits.dims.empty())
                            throw std::runtime_error("verify compact output missing");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
                        if (step == 3 && verifyGraphLaunches - launches != ranks)
                            throw std::runtime_error("compact verify did not replay its graph");
#endif
                        int outputRows = past ? rows : 1;
                        if (topk == 1) {
                            Data full(FLOAT32, {1, outputRows, 256}, expectedLogits[step]);
                            ApplyDraftDevice(); Data top; TopK(full, top, 1); top.ToDevice(DataDevice::CPU);
                            for (int row = 0; row < outputRows; ++row)
                                if (((float *)top.cpuData)[row * 2] != ((float *)selection.candidates.cpuData)[row * 2])
                                    throw std::runtime_error("compact greedy verify token mismatch");
                        } else if (topk < 256) {
                            for (int row = 0; row < outputRows; ++row) {
                                auto p = SpeculativeDistribution(expectedLogits[step].data() + row * 256, 256, cfg, LastTokensUnit());
                                auto q = SpeculativeTopKDistribution((float *)selection.candidates.cpuData + row * topk * 2, topk, 256, cfg);
                                if (p != q) throw std::runtime_error("compact verify probabilities mismatch");
                            }
                        }
                        if (capture.hidden.size() != expectedHidden[step].size())
                            throw std::runtime_error("compact verify features missing");
                    }
                    for (auto &feature : capture.hidden) {
                        feature.second.ToDevice(DataDevice::CPU);
                        auto *data = (char *)feature.second.cpuData;
                        std::vector<char> bytes(data, data + feature.second.GetBytes());
                        if (reference) expectedHidden.back()[feature.first] = bytes;
                        else if (expectedHidden[step].at(feature.first) != bytes)
                            throw std::runtime_error("compact verify hidden state mismatch");
                    }
                    int keep = past && rows > 1 ? rows - 1 : rows;
                    CommitTargetCache(kv, past, keep, capture.ringVerify); past += keep; ++step;
                    if (!reference) ++checks;
                }
            }
        }
        std::cout << "VERIFY SELECTION PASS checks=" << checks << std::endl;
    }

    void VerifyHead() {
        Data referenceHead(weight["lm_head.weight"]);
        std::vector<std::pair<Data, Data>> kv(2);
        Data ids(FLOAT32, {1, 3}, {1, 2, 3}), pos(FLOAT32, {1, 3}, {0, 1, 2});
        GenerationConfig cfg;
        TargetCapture capture;
        RunDraftTarget(ids, pos, kv, cfg, capture);
        for (int rows : {1, 2, 7, 3, 8, 7, 5, 10, 15, 5, 380, 343, 350, 360}) for (bool deviceInput : {true, false}) {
            Data hidden(BFLOAT16, {1, rows, 256});
            hidden.Allocate();
            for (int i = 0; i < hidden.Count(0); ++i) {
                float x = std::sin((i + rows) * .1f);
                uint32_t bits;
                std::memcpy(&bits, &x, 4);
                ((uint16_t *)hidden.cpuData)[i] = bits >> 16;
            }
            if (deviceInput) hidden.ToDevice(DataDevice::CUDA, std::vector<int>{0});
            Data result = RunDraftHead(hidden), expected;
            NaiveN05GraphTestAccess::CheckHeadReturn(*this, result, deviceInput);
            Data actual(result); // Materialize only the test oracle before moving it to CPU.
            hidden.ToDevice(DataDevice::CUDA, std::vector<int>{0});
            ApplyDraftDevice();
            if (rows > 1)
                MatMulTransB(hidden, referenceHead, expected);
            else
                Linear(hidden, referenceHead, Data(), expected);
            actual.ToDevice(DataDevice::CPU);
            expected.ToDevice(DataDevice::CPU);
            if (actual.dataType != BFLOAT16 || expected.dataType != BFLOAT16 ||
                actual.dims != expected.dims)
                throw std::runtime_error("head output shape or dtype differs");
            int differing = 0;
            for (int i = 0; i < actual.Count(0); ++i)
                differing += ((uint16_t *)actual.cpuData)[i] != ((uint16_t *)expected.cpuData)[i];
            std::cout << "HEAD difference=" << differing << " / " << actual.Count(0) << std::endl;
            bool nonzero = false;
            for (int i = 0; i < expected.Count(0); ++i)
                nonzero |= (((uint16_t *)expected.cpuData)[i] & 0x7fff) != 0;
            if (!nonzero)
                throw std::runtime_error("head regression requires nonzero logits");
            if (differing)
                throw std::runtime_error("head differs");
        }
        std::cout << "HEAD PASS checks=28" << std::endl;
    }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
    void BeginVerificationPreparation() { preparingGraphs = draftCapturing = true; }
    void PreparedVerificationBatchChecks(int maximum) {
        // Exercise the startup registry with real, different KV owners, full
        // logits, different accepted lengths, reordering and shrinking batches.
        // The reference runs the same candidate tokens independently, eagerly.
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<Cache> actual(maximum);
        std::vector<std::vector<std::vector<float>>> expected(maximum + 1,
            std::vector<std::vector<float>>(maximum));
        std::vector<std::vector<std::vector<int>>> expectedLengths(maximum + 1,
            std::vector<std::vector<int>>(maximum));
        std::vector<int> past(maximum);
        std::vector<GenerationConfig> configs(maximum);
        const int captures = verifyGraphCaptures;
        auto input = [](int owner, int start, int rows, bool positions) {
            std::vector<float> values(rows);
            for (int i = 0; i < rows; ++i)
                values[i] = positions ? start + i : ((start + i) * 13 + owner * 71) % 256;
            return Data(FLOAT32, {1, rows}, values);
        };
        // Reference owners are released before the maximum admitted batch:
        // the model's bounded metadata pool is not sized for two such batches.
        SetCudaGraph(false);
        for (int owner = 0; owner < maximum; ++owner) {
            past[owner] = 113 + owner * 19;
            configs[owner].input_token_length = past[owner];
            configs[owner].output_token_limit = 512;
            Cache reference;
            for (int layer = 0; layer < block_cnt; ++layer)
                reference.emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            TargetCapture prefill;
            RunDraftTarget(input(owner, 0, past[owner], false), input(owner, 0, past[owner], true),
                reference, configs[owner], prefill);
            int length = past[owner];
            for (int count = maximum; count > 0; --count) {
                if (owner < maximum - count) continue;
                TargetCapture capture; capture.verifying = true;
                Data logits = RunDraftTarget(input(owner, length, 8, false), input(owner, length, 8, true),
                    reference, configs[owner], capture);
                logits.ToDevice(DataDevice::CPU);
                expected[count][owner].assign((float *)logits.cpuData, (float *)logits.cpuData + logits.Count(0));
                const int keep = 1 + (owner + count) % 8;
                CommitTargetCache(reference, length, keep, capture.ringVerify);
                for (auto &layer : reference) expectedLengths[count][owner].push_back(layer.first.dims[1]);
                length += keep;
            }
        }
        SetCudaGraph(true);
        for (int owner = 0; owner < maximum; ++owner) {
            for (int layer = 0; layer < block_cnt; ++layer)
                actual[owner].emplace_back(Data(kvCacheDataType), Data(kvCacheDataType));
            TargetCapture capture;
            RunDraftTarget(input(owner, 0, past[owner], false), input(owner, 0, past[owner], true),
                actual[owner], configs[owner], capture);
        }
        int checks = 0;
        for (int count = maximum; count > 0; --count) {
            std::vector<int> order;
            for (int row = 0; row < count; ++row) order.push_back((row + maximum - count) % maximum);
            std::reverse(order.begin(), order.end());
            std::vector<float> ids, positions;
            std::vector<std::pair<Data *, Data *>> caches;
            std::vector<GenerationConfig> selected;
            for (int row = 0; row < count; ++row) {
                const int owner = order[row];
                auto id = input(owner, past[owner], 8, false), pos = input(owner, past[owner], 8, true);
                ids.insert(ids.end(), (float *)id.cpuData, (float *)id.cpuData + 8);
                positions.insert(positions.end(), (float *)pos.cpuData, (float *)pos.cpuData + 8);
                for (auto &layer : actual[owner]) caches.emplace_back(&layer.first, &layer.second);
                selected.push_back(configs[owner]);
            }
            std::vector<int> lengths(count, 8);
            TargetBatch batch{caches, selected, lengths, block_cnt};
            LogitsSelection selection; selection.cudaLogits = true;
            TargetCapture capture; capture.verifying = capture.borrowOutputs = true; capture.selection = &selection;
            Cache unused;
            const int launches = verifyGraphLaunches;
            Data logits = RunDraftTarget(Data(FLOAT32, {1, count * 8}, ids),
                Data(FLOAT32, {1, count * 8}, positions), unused, selected.front(), capture, &batch);
            if (!failVerifyBegin && !failVerifyInstantiate && verifyGraphLaunches - launches != ranks)
                throw std::runtime_error("prepared batch did not replay every rank: " + std::to_string(count));
            if (verifyGraphCaptures != captures)
                throw std::runtime_error("prepared batch captured during serving");
            Data host(logits); host.ToDevice(DataDevice::CPU);
            for (int row = 0; row < count; ++row) {
                const int owner = order[row], keep = 1 + (owner + count) % 8;
                RequireCloseLogits((float *)host.cpuData + row * 8 * 256, expected[count][owner],
                    "prepared verification logits, batch=" + std::to_string(count));
                CommitTargetCache(actual[owner], past[owner], keep, capture.ringVerify);
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (actual[owner][layer].first.dims[1] != expectedLengths[count][owner][layer])
                        throw std::runtime_error("prepared batch crossed request KV lengths");
                past[owner] += keep; ++checks;
            }
        }
        std::cout << "PREPARED BATCH PASS maximum=" << maximum << " checks=" << checks << std::endl;
    }
    void SpeculativeServingChecks(int batchLimit = 4) {
        draftEnabled = canDoConcurrentForward = true;
        draftLayers = 2; draftBlock = 8; draftTokens = 7;
        draftHeads = 8; draftKvHeads = 2; draftHeadDim = 32; draftWindow = 1024;
        draftConfidenceThreshold = .5f; draftTargetLayers = {0, 1};
        AddDraftTestWeights(weight, draftLayers, draftKvHeads, 256, true);
        for (auto name : {"dspark.confidence_head.proj.weight", "dspark.confidence_head.proj.bias"}) {
            auto &w = weight[name]; w.dataType = FLOAT32;
            w.Resize(std::string(name).find("weight") != std::string::npos ? std::vector<int>{1, embed_dim * 2} : std::vector<int>{1});
            w.Allocate(); std::fill_n((float *)w.cpuData, w.Count(0), 0.f);
        }
        maxBatch = batchLimit; tokensLimit = 8192; SetMaxTokens(8192); SetChunkedPrefillSize(512);
        SetSaveHistoryChat(batchLimit == 5); WarmUp();
        if (preparingGraphs || draftCapturing || verifyGraphCaptures == 0)
            throw std::runtime_error("speculative startup was not sealed");
        const int captures = verifyGraphCaptures;
        const int launches = verifyGraphLaunches;
        if (!failVerifyBegin && !failVerifyInstantiate)
            NaiveN05GraphTestAccess::CheckPreparedVerification(*this, batchLimit);
        PreparedVerificationBatchChecks(batchLimit);
        // Exercise complete verification logits against independent one-token
        // target execution, across rejection lengths, KV changes and boundaries.
        VerifyGraphBlocks(true);
        if (verifyGraphCaptures != captures)
            throw std::runtime_error("verification captured during serving");
        if (!failVerifyBegin && !failVerifyInstantiate && verifyGraphLaunches == launches)
            throw std::runtime_error("prepared verification did not replay");
        useRealScheduler = true; eos_token_id = -1; eos_token_ids.clear();
        auto launch = [&](int salt, int limit, float temperature) {
            std::vector<int> prompt(17 + salt);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7 + salt) % 251;
            GenerationConfig config; config.top_k = 256; config.top_p = .95f;
            config.temperature = temperature; config.repeat_penalty = 1.f;
            config.output_token_limit = limit; config.input_token_length = prompt.size();
            return LaunchResponseTokens(prompt, config);
        };
        // Changing confidence from full blocks to one proposal exercises
        // padded verification offsets; disabling it must safely miss the
        // confidence-enabled proposal graphs without capturing replacements.
        for (float threshold : {.5f, .6f, 0.f}) {
            draftConfidenceThreshold = threshold;
            const int budgets[] = {24, 16, 32, 8};
            std::vector<int> handles, limits;
            for (int i = 0; i < batchLimit; ++i) {
                limits.push_back(budgets[i % 4]);
                handles.push_back(launch(i * 3, limits.back(), .2f + .2f * (i % 4)));
            }
            for (size_t i = 0; i < handles.size(); ++i) {
                int count = 0, token;
                while ((token = FetchResponseTokens(handles[i])) >= 0) {
                    if (token >= 256) throw std::runtime_error("concurrent speculative token is invalid");
                    ++count;
                }
                if (count != limits[i]) throw std::runtime_error("concurrent speculative output budget changed");
                if (i == 0) { handles.push_back(launch(19, 11, .7f)); limits.push_back(11); }
            }
        }
        draftConfidenceThreshold = .6f;
        inspectExactDraft = true;
        int exactHandle = launch(7, 24, .4f), exactCount = 0;
        while (FetchResponseTokens(exactHandle) >= 0) ++exactCount;
        inspectExactDraft = false;
        if (exactCount != 24 || exactDraftChecks == 0)
            throw std::runtime_error("exact verification serving check was not exercised");
        if (verifyGraphCaptures != captures)
            throw std::runtime_error("proposal or backbone captured during serving");
        std::cout << "SPECULATIVE SERVING PASS captures=" << captures << " runtime_captures=0" << std::endl;
    }
    void VerifyGraphBlocks(bool serving = false) {
        const int initialLaunches = verifyGraphLaunches, initialCaptures = verifyGraphCaptures;
        draftEnabled = true;
        draftTargetLayers = {0, 1};
        int checks = 0;
        for (int prompt : {3, 120, 254, 510, 2045, 2049, 4090})
        for (int block : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const int previousLaunches = verifyGraphLaunches;
            std::vector<std::pair<Data, Data>> reference(2), candidate(2);
            GenerationConfig cfg;
            cfg.input_token_length = prompt;
            cfg.output_token_limit = 96;
            cfg.output_logits = true;
            bool candidateRing = false;
            auto forward = [&](auto &kv, int start, int count, bool verifying) {
                std::vector<float> ids(count), pos(count);
                for (int row = 0; row < count; ++row) {
                    ids[row] = (start + row) * 3 % 256;
                    pos[row] = start + row;
                }
                Data input(FLOAT32, {1, count}, ids), positions(FLOAT32, {1, count}, pos);
                TargetCapture capture;
                capture.verifying = verifying;
                Data out = RunDraftTarget(input, positions, kv, cfg, capture);
                if (&kv == &candidate) candidateRing = capture.ringVerify;
                out.ToDevice(DataDevice::CPU);
                if (out.dims != std::vector<int>({1, verifying ? count : 1, 256}) ||
                    capture.hidden.size() != 2)
                    throw std::runtime_error("missing graph logits/features");
                for (int layer = 0; layer < 2; ++layer)
                    if (capture.hidden.at(layer).Count(0) != count * 256)
                        throw std::runtime_error("graph feature shape mismatch");
                return std::vector<float>((float *)out.cpuData,
                                          (float *)out.cpuData + out.Count(0));
            };
            forward(reference, 0, prompt, false);
            forward(candidate, 0, prompt, false);
            int past = prompt;
            for (int requested : {1, 4, 8, 3, 7, 8}) {
                const int keep = std::min(requested, block);
                auto logits = forward(candidate, past, block, true);
                for (int row = 0; row < keep; ++row) {
                    auto one = forward(reference, past + row, 1, false);
                    RequireCloseLogits(logits.data() + row * 256, one,
                                       "graph verification differs from decode at " +
                                       std::to_string(past) + " row " + std::to_string(row));
                    ++checks;
                }
                CommitTargetCache(candidate, past, keep, candidateRing);
                for (int layer = 0; layer < 2; ++layer)
                    if (candidate[layer].first.dims != reference[layer].first.dims)
                        throw std::runtime_error("graph rollback metadata mismatch");
                past += keep;
            }
            if (prompt == 2049 && expectVerifyGraph && !failVerifyBegin &&
                !failVerifyInstantiate && verifyGraphLaunches == previousLaunches)
                throw std::runtime_error("verification block shape never replayed: " + std::to_string(block));
        }
        if (expectVerifyGraph &&
            (!verifyGraphCaptures ||
             ((!failVerifyBegin && !failVerifyInstantiate) != (verifyGraphLaunches > (serving ? initialLaunches : 0)))))
            throw std::runtime_error("verification graph execution/fallback was not exercised");
        if (serving && verifyGraphCaptures != initialCaptures)
            throw std::runtime_error("verification oracle captured during serving");
        std::cout << "LOGIT ERROR relative_max=" << largestLogitRelative
                  << " absolute_max=" << largestLogitAbsolute << std::endl;
        std::cout << "VERIFY GRAPH PASS checks=" << checks << " captures=" << verifyGraphCaptures
                  << " launches=" << verifyGraphLaunches << std::endl;
    }

#endif
    void VerifyRollback() {
        draftTargetLayers = {0, 1};
        int checks = 0;
        for (int past : {3, 7, 15}) for (int rows : {1, 7, 8})
            for (int keep : {0, 1, rows / 2, rows}) {
                std::vector<std::pair<Data, Data>> clean(2), poisoned(2);
                GenerationConfig cfg;
                cfg.input_token_length = past;
                cfg.output_token_limit = 32;
                cfg.output_logits = true;
                auto forward = [&](auto &kv, int start, int count, bool verifying, bool poison) {
                    std::vector<float> ids(count), pos(count);
                    for (int row = 0; row < count; ++row) {
                        ids[row] = ((start + row) * 3 + (poison && row >= keep ? 71 : 0)) % 256;
                        pos[row] = start + row;
                    }
                    Data input(FLOAT32, {1, count}, ids), positions(FLOAT32, {1, count}, pos);
                    TargetCapture capture;
                    capture.verifying = verifying;
                    Data out = RunDraftTarget(input, positions, kv, cfg, capture);
                    out.ToDevice(DataDevice::CPU);
                    if (out.dims != std::vector<int>({1, verifying ? count : 1, 256}))
                        throw std::runtime_error("rollback logit shape mismatch");
                    return std::vector<float>((float *)out.cpuData,
                                              (float *)out.cpuData + out.Count(0));
                };
                forward(clean, 0, past, false, false);
                forward(poisoned, 0, past, false, false);
                auto expected = forward(clean, past, rows, true, false);
                auto actual = forward(poisoned, past, rows, true, true);
                if (!std::equal(expected.begin(), expected.begin() + keep * 256, actual.begin()))
                    throw std::runtime_error("rejected token changed earlier verify rows");
                // Repeating the same width/input after rejecting every row must be exact.
                CommitTargetCache(clean, past, 0);
                if (forward(clean, past, rows, true, false) != expected)
                    throw std::runtime_error("same-path rollback/replay differs");
                CommitTargetCache(clean, past, keep);
                CommitTargetCache(poisoned, past, keep);
                for (int layer = 0; layer < 2; ++layer)
                    if (clean[layer].first.dims != poisoned[layer].first.dims ||
                        clean[layer].second.dims != poisoned[layer].second.dims)
                        throw std::runtime_error("same-path rollback metadata differs");
                if (forward(clean, past + keep, 1, false, false) !=
                    forward(poisoned, past + keep, 1, false, false))
                    throw std::runtime_error("rejected suffix changed same-path subsequent decode");
                ++checks;
            }
        std::cout << "VERIFY ROLLBACK PASS checks=" << checks << std::endl;
    }
    void VerifyBlocks() {
        // Compare against the same rank count: TP has its own reduction tree.
        draftTargetLayers = {0, 1};
        int checks = 0;
        for (int past : {3, 7, 15, 17})
            for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
                for (int keep : {1, rows / 2, rows}) {
                    std::vector<std::pair<Data, Data>> reference(2), candidate(2);
                    GenerationConfig cfg;
                    cfg.input_token_length = past;
                    cfg.output_token_limit = 32;
                    cfg.output_logits = true;
                    TargetCapture referenceCapture;
                    auto forward = [&](auto &kv, int start, int count) {
                        std::vector<float> ids(count), pos(count), result;
                        for (int i = 0; i < count; ++i) {
                            ids[i] = (start + i) * 3 % 256;
                            pos[i] = start + i;
                        }
                        Data input(FLOAT32, {1, count}, ids), positions(FLOAT32, {1, count}, pos);
                        Data logits = RunDraftTarget(input, positions, kv, cfg, referenceCapture);
                        logits.ToDevice(DataDevice::CPU);
                        result.assign((float *)logits.cpuData,
                                      (float *)logits.cpuData + logits.Count(0));
                        return result;
                    };
                    forward(reference, 0, past);
                    forward(candidate, 0, past);
                    std::vector<float> ids(rows), pos(rows);
                    for (int i = 0; i < rows; ++i) {
                        ids[i] = (past + i) * 3 % 256;
                        pos[i] = past + i;
                    }
                    Data input(FLOAT32, {1, rows}, ids), positions(FLOAT32, {1, rows}, pos);
                    TargetCapture capture;
                    capture.verifying = true;
                    Data block = RunDraftTarget(input, positions, candidate, cfg, capture);
                    block.ToDevice(DataDevice::CPU);
                    if (block.dims != std::vector<int>({1, rows, 256}) ||
                        capture.hidden.size() != 2)
                        throw std::runtime_error("missing verification logits/features");
                    for (int row = 0; row < keep; ++row) {
                        auto one = forward(reference, past + row, 1);
                        const float *actual = (const float *)block.cpuData + row * 256;
                        RequireCloseLogits(actual, one, "block verification differs from decode");
                        ++checks;
                    }
                    CommitTargetCache(candidate, past, keep);
                    for (int layer = 0; layer < 2; ++layer) {
                        if (candidate[layer].first.dims != reference[layer].first.dims)
                            throw std::runtime_error("rollback root length mismatch");
                        if (ranks > 1)
                            for (int device = 0; device < ranks; ++device)
                                if (candidate[layer].first.multiDeviceDatas.at(device)->dims !=
                                    reference[layer].first.multiDeviceDatas.at(device)->dims)
                                    throw std::runtime_error("rollback rank length mismatch");
                    }
                    auto expectedNext = forward(reference, past + keep, 1);
                    auto actualNext = forward(candidate, past + keep, 1);
                    if (actualNext.size() != expectedNext.size())
                        throw std::runtime_error("post-commit logit shape mismatch");
                    RequireCloseLogits(actualNext.data(), expectedNext,
                                       "rejected suffix changed subsequent decode");
                    ++checks;
                }
            }
        std::cout << "LOGIT ERROR relative_max=" << largestLogitRelative
                  << " absolute_max=" << largestLogitAbsolute << std::endl;
        std::cout << "VERIFY BLOCK PASS ranks=" << ranks << " checks=" << checks << std::endl;
    }
};
// A 4096-wide BF16 verification block crosses the TP8 48-KiB policy
// boundary at six rows. Compare full-block reduction against ordinary decode.
static void VerifyDraftReduction(int ranks) {
    std::vector<int> devices(ranks);
    for(int i=0;i<ranks;++i) devices[i]=i;
    void *group=FastllmCudaNaiveDraftTPCreate(devices);
    if(!group) throw std::runtime_error("draft reduction group");
    int checks=0;
    {
        PersistentWorkerGroup workers;
        for(int rows : {5,40,640}) {
            constexpr int width=4096;
            const size_t count=(size_t)rows*width;
            std::vector<double> expected(count), absolute(count);
            std::vector<Data> inputs(ranks);
            for(int rank=0;rank<ranks;++rank) {
                auto &x=inputs[rank];x.dataType=FLOAT32;x.UpdateUnitSize();x.Resize({rows,width});x.Allocate();
                unsigned seed=43+rank;
                for(size_t i=0;i<count;++i) {
                    seed=seed*1664525u+1013904223u;
                    float value=std::ldexp((int(seed>>16)-32768)/32768.f,int((i+rank*7)%25)-12);
                    value=BFloat16BitsToFloat32(Float32ToBFloat16RNEBits(value));
                    ((float*)x.cpuData)[i]=value;expected[i]+=value;absolute[i]+=std::abs(double(value));
                }
                FastllmCudaSetDevice(rank);x.ToDevice(DataDevice::CUDA,std::vector<int>{rank});
            }
            std::vector<std::exception_ptr> errors(ranks);
            workers.Run(devices,[&](int rank) {
                FastllmCudaSetDevice(rank);
                FastllmCudaNaiveDraftTPReduce(group,rank,inputs[rank]);ForceDeviceSync();
            },errors);
            for(auto error:errors) if(error) std::rethrow_exception(error);
            for(int rank=0;rank<ranks;++rank) {
                FastllmCudaSetDevice(rank);inputs[rank].ToDevice(DataDevice::CPU);
                for(size_t i=0;i<count;++i) {
                    double actual=((float*)inputs[rank].cpuData)[i];
                    // FP32 summation forward-error bound, independent of the
                    // NCCL tree/channel order; the CPU sum is exact for these BF16 inputs.
                    double bound=ranks*std::numeric_limits<float>::epsilon()*absolute[i];
                    if(!std::isfinite(actual) || std::abs(actual-expected[i])>bound)
                        throw std::runtime_error("draft FP32 reduction violates CPU error bound");
                }
                ++checks;
            }
        }
    }
    FastllmCudaNaiveDraftTPDestroy(group);FastllmCudaSetDevice(0);
    std::cout<<"DRAFT REDUCTION CPU PASS checks="<<checks<<std::endl;
}

static void VerifyChunkedRowAllReduce(int ranks) {
    SetCudaGraph(true);
    std::vector<int> devices(ranks);
    std::iota(devices.begin(), devices.end(), 0);
    if (!FastllmInitNccl(devices)) throw std::runtime_error("collective init");
    PersistentWorkerGroup workers;
    std::vector<std::exception_ptr> errors(ranks);
    auto run = [&](const std::function<void(int)> &fn) {
        std::fill(errors.begin(), errors.end(), nullptr);
        workers.Run(devices, [&](int rank) { FastllmCudaSetDevice(rank); fn(rank); }, errors);
        for (auto e : errors) if (e) std::rethrow_exception(e);
    };
    auto cuda = [](cudaError_t error) {
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    };
#if CUDART_VERSION >= 12000 && !defined(USE_ROCM)
    // A partially overlapping output on just one rank must reject the collective on every rank.
    run([&](int rank) {
        constexpr int rows = 3, hidden = 520, slots = 3;
        Data partials(BFLOAT16, {rows, slots, hidden}), ids(INT32, {rows, slots}), out(BFLOAT16, {rows, hidden});
        partials.Allocate(); ids.Allocate();
        for (int row = 0; row < rows; ++row) {
            for (int slot = 0; slot < slots; ++slot) {
                const int index = row * slots + slot;
                reinterpret_cast<int32_t *>(ids.cpuData)[index] = slot == row ? -1 : slot;
                std::fill_n(reinterpret_cast<uint16_t *>(partials.cpuData) + index * hidden, hidden,
                            Float32ToBFloat16RNEBits(float(3 * rank + slot)));
            }
        }
        partials.ToDevice(CUDA, {rank}, true);
        ids.ToDevice(CUDA, {rank}, true);
        out.ToDevice(CUDA, {rank}, false); out.Allocate(false);
        auto reduce = [&](void *dest) {
            return FastllmCudaCustomAllReduceExpertRows(partials.cudaData,
                static_cast<const int32_t *>(ids.cudaData), dest, rows, hidden, slots, rank);
        };
        if (reduce(rank == 0 ? static_cast<uint8_t *>(partials.cudaData) + 16 : out.cudaData))
            throw std::runtime_error("overlapping expert reduction was accepted");
        if (!reduce(out.cudaData)) throw std::runtime_error("disjoint expert reduction fell back");
        std::vector<uint16_t> result(rows * hidden);
        cuda(cudaStreamSynchronize(cudaStreamPerThread));
        cuda(cudaMemcpy(result.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows * hidden; ++i) {
            const float expected = ranks * (3 * (ranks - 1) + 3 - i / hidden);
            if (result[i] != Float32ToBFloat16RNEBits(expected))
                throw std::runtime_error("expert row reduction differs from rank sum");
        }
    });
#endif
    int checks = 0;
    for (DataType type : {FLOAT16, BFLOAT16, FLOAT32}) {
        const int unit = type == FLOAT32 ? 4 : 2;
        auto store = [type](void *p, int i, float value) -> float {
            if (type == FLOAT32) { ((float *)p)[i] = value; return value; }
            if (type == BFLOAT16) {
                const uint16_t bits = Float32ToBFloat16RNEBits(value);
                ((uint16_t *)p)[i] = bits; return BFloat16BitsToFloat32(bits);
            }
            const __half half = __float2half_rn(value);
            std::memcpy((uint16_t *)p + i, &half, sizeof(half));
            return __half2float(half);
        };
        for (auto shape : std::vector<std::pair<int, int>>{
                {4096, 8 * 1024 * 1024 / (4096 * unit) - 1},
                {4096, 8 * 1024 * 1024 / (4096 * unit)},
                {4096, 8 * 1024 * 1024 / (4096 * unit) + 1},
                {4096, 1520}, {4096, 2 * 8 * 1024 * 1024 / (4096 * unit) + 3},
                {3072, 1801}}) {
            const int width = shape.first, rows = shape.second, count = rows * width;
            const size_t bytes = (size_t)count * unit;
            std::vector<std::vector<uint8_t>> host(ranks, std::vector<uint8_t>(bytes));
            std::vector<float> sum(count, 0.0f);
            std::vector<uint8_t> expected(bytes);
            std::vector<void *> input(ranks), output(ranks);
            for (int rank = 0; rank < ranks; ++rank) {
                unsigned seed = 71 + rank;
                for (int i = 0; i < count; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    const float value = std::ldexp((int(seed >> 16) - 32768) / 32768.f,
                                                   (i + rank * 3) % 17 - 8);
                    sum[i] += store(host[rank].data(), i, value);
                }
            }
            for (int i = 0; i < count; ++i) store(expected.data(), i, sum[i]);
            run([&](int rank) {
                cuda(cudaMalloc(&input[rank], bytes)); cuda(cudaMalloc(&output[rank], bytes));
            });
            auto reset = [&]() {
                run([&](int rank) {
                    cuda(cudaMemcpy(input[rank], host[rank].data(), bytes, cudaMemcpyHostToDevice));
                    cuda(cudaMemset(output[rank], 0xa5, bytes));
                    cuda(cudaStreamSynchronize(cudaStreamPerThread));
                });
            };
            auto check = [&](bool inplace) {
                run([&](int rank) {
                    std::vector<uint8_t> actual(bytes);
                    cuda(cudaMemcpy(actual.data(), inplace ? input[rank] : output[rank],
                                    bytes, cudaMemcpyDeviceToHost));
                    if (actual != expected) throw std::runtime_error("chunked reduction differs from CPU rank sum");
                    if (!inplace) {
                        cuda(cudaMemcpy(actual.data(), input[rank], bytes, cudaMemcpyDeviceToHost));
                        if (actual != host[rank]) throw std::runtime_error("out-of-place input changed");
                    }
                });
                checks += ranks;
            };
            reset();
            // Even when the first chunk is registered, a cold later chunk must
            // reject the entire capture before enqueueing a reduction.
            if (bytes > 8 * 1024 * 1024) {
                const int first = (8 * 1024 * 1024 / (width * unit)) * width;
                // Reset registrations so allocator address reuse cannot make
                // this deliberately cold second chunk look warm.
                FastllmCudaCustomAllReduceReset();
                if (!FastllmCudaCustomAllReduceInit(devices)) throw std::runtime_error("collective reinit");
                run([&](int rank) {
                    if (!FastllmCudaCustomAllReduceRows(input[rank], output[rank], first, width, type, rank))
                        throw std::runtime_error("first chunk registration");
                    ForceDeviceSync();
                });
                reset();
                run([&](int rank) {
                    cudaGraph_t graph = nullptr;
                    cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
                    bool accepted = FastllmCudaCustomAllReduceRows(input[rank], input[rank], count, width, type, rank);
                    cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                    size_t nodes = 0; cuda(cudaGraphGetNodes(graph, nullptr, &nodes));
                    cuda(cudaGraphDestroy(graph));
                    if (accepted || nodes) throw std::runtime_error("cold chunk partially captured");
                    std::vector<uint8_t> actual(bytes);
                    cuda(cudaMemcpy(actual.data(), input[rank], bytes, cudaMemcpyDeviceToHost));
                    if (actual != host[rank]) throw std::runtime_error("cold capture modified input");
                });
                checks += ranks;
                run([&](int rank) {
                    void *bad = rank ? input[rank] : (uint8_t *)input[rank] + unit;
                    if (FastllmCudaCustomAllReduceRows(bad, input[rank], count, width, type, rank))
                        throw std::runtime_error("misaligned rank accepted");
                    std::vector<uint8_t> actual(bytes);
                    cuda(cudaMemcpy(actual.data(), input[rank], bytes, cudaMemcpyDeviceToHost));
                    if (actual != host[rank]) throw std::runtime_error("rejected reduction modified input");
                });
                checks += ranks;
            }
            for (bool inplace : {false, true}) {
                reset();
                run([&](int rank) {
                    if (!FastllmCudaCustomAllReduceRows(input[rank], inplace ? input[rank] : output[rank],
                                                       count, width, type, rank))
                        throw std::runtime_error("chunked row reduction fell back");
                    ForceDeviceSync();
                });
                check(inplace);
                std::vector<cudaGraphExec_t> execs(ranks);
                run([&](int rank) {
                    cudaGraph_t graph = nullptr;
                    cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
                    bool accepted = FastllmCudaCustomAllReduceRows(input[rank], inplace ? input[rank] : output[rank],
                                                                  count, width, type, rank);
                    cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                    if (!accepted) throw std::runtime_error("warm chunk graph fell back");
                    size_t nodes = 0; cuda(cudaGraphGetNodes(graph, nullptr, &nodes));
                    if (!nodes || nodes > 16) throw std::runtime_error("unexpected chunk graph size");
                    cuda(cudaGraphInstantiateWithFlags(&execs[rank], graph, 0));
                    cuda(cudaGraphDestroy(graph));
                });
                for (int replay = 0; replay < 3; ++replay) {
                    reset();
                    run([&](int rank) { cuda(cudaGraphLaunch(execs[rank], cudaStreamPerThread)); ForceDeviceSync(); });
                    check(inplace);
                }
                run([&](int rank) { cuda(cudaGraphExecDestroy(execs[rank])); });
            }
            run([&](int rank) { cuda(cudaFree(input[rank])); cuda(cudaFree(output[rank])); });
        }
    }
    FastllmCudaCustomAllReduceReset();
    std::cout << "CHUNKED ROW ALLREDUCE PASS checks=" << checks << std::endl;
}

static void VerifyRowAllReduce(int ranks) {
    SetCudaGraph(true);
    std::vector<int> devices(ranks);
    for (int i = 0; i < ranks; ++i)
        devices[i] = i;
    if (!FastllmInitNccl(devices))
        throw std::runtime_error("collective init");
    PersistentWorkerGroup workers;
    std::vector<std::exception_ptr> errors(ranks);
    auto run = [&](const std::function<void(int)> &fn) {
        std::fill(errors.begin(), errors.end(), nullptr);
        workers.Run(
            devices,
            [&](int rank) {
                FastllmCudaSetDevice(rank);
                fn(rank);
            },
            errors);
        for (auto e : errors)
            if (e)
                std::rethrow_exception(e);
    };
    int checks = 0;
    for (DataType type : {BFLOAT16, FLOAT32})
        for (int rows : {2, 5, 6, 7, 8}) {
            constexpr int width = 4096;
            std::vector<Data> reference(ranks), block(ranks);
            for (int rank = 0; rank < ranks; ++rank) {
                Data input(type, {rows, width});
                input.Allocate();
                unsigned seed = 37 + rank;
                for (int i = 0; i < rows * width; ++i) {
                    seed = seed * 1664525 + 1013904223;
                    float value = (int(seed >> 16) - 32768) / 2048.f;
                    if (type == FLOAT32)
                        ((float *)input.cpuData)[i] = value;
                    else {
                        uint32_t bits;
                        std::memcpy(&bits, &value, 4);
                        ((uint16_t *)input.cpuData)[i] = bits >> 16;
                    }
                }
                reference[rank].CopyFrom(input);
                block[rank].CopyFrom(input);
                reference[rank].ToDevice(DataDevice::CUDA, std::vector<int>{rank});
                block[rank].ToDevice(DataDevice::CUDA, std::vector<int>{rank});
            }
            run([&](int rank) {
                auto &d = reference[rank];
                for (int row = 0; row < rows; ++row) {
                    void *ptr = (uint8_t *)d.cudaData + (size_t)row * width * d.unitSize;
                    FastllmNcclAllReduce(ptr, ptr, width, type, rank);
                }
                ForceDeviceSync();
            });
            run([&](int rank) {
                auto &d = block[rank];
                if (!FastllmCudaCustomAllReduceRows(d.cudaData, d.cudaData, d.Count(0), width, type,
                                                    rank)) {
                    for (int row = 0; row < rows; ++row) {
                        void *ptr = (uint8_t *)d.cudaData + (size_t)row * width * d.unitSize;
                        FastllmNcclAllReduce(ptr, ptr, width, type, rank);
                    }
                }
                ForceDeviceSync();
            });
            for (int rank = 0; rank < ranks; ++rank) {
                reference[rank].ToDevice(DataDevice::CPU);
                block[rank].ToDevice(DataDevice::CPU);
                if (std::memcmp(reference[rank].cpuData, block[rank].cpuData,
                                block[rank].GetBytes()))
                    throw std::runtime_error("block collective differs from single-row reduction");
                ++checks;
            }
        }
    std::cout << "ROW ALLREDUCE PASS checks=" << checks << std::endl;
}
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
class DraftFixture : public NaiveN05FlashModel {
  public:
    DraftFixture(bool merged = false, int kvHeads = 2, int owner = 0, int block = 7, bool large = false, int layers = 2) {
        preparingGraphs = draftCapturing = true; // Test explicit capture, independently of WarmUp.
        embed_dim = large ? 4096 : 256;
        block_cnt = 2;
        draftLayers = layers;
        draftBlock = block;
        draftHeads = large ? 32 : 8;
        draftKvHeads = kvHeads;
        draftHeadDim = large ? 128 : 32;
        draftWindow = 1024;
        deviceMap = {{"cuda:" + std::to_string(owner), 1}};
        draftTargetLayers = {0, 1};
        AddDraftTestWeights(weight, draftLayers, draftKvHeads, 513, merged,
                            embed_dim, draftHeadDim, large ? 4096 : 512);
        // Match the model loader's GPU embedding placement in both paths.
        weight["model.embed_tokens.weight"].ToDevice(DataDevice::CUDA, std::vector<int>{owner});
        weight["dspark.mask_embedding"].ToDevice(DataDevice::CUDA, std::vector<int>{owner});
    }
    // Identical routed experts with normalized top-k weights reproduce a dense
    // MLP. Swapping the only nonzero branch also catches a missing/doubled shared expert.
    static void CheckMoeFallback() {
        SetCudaEmbedding(true); SetCudaGraph(false);
        DraftFixture dense(true);
        Data context(BFLOAT16, {1, 7, 256}); context.Allocate();
        for (int i = 0; i < context.Count(0); ++i)
            ((uint16_t *)context.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin(i * .017f));
        context.ToDevice(CUDA, std::vector<int>{0});
        auto evaluate = [&](DraftFixture &model) {
            auto cache = model.CreateDraftContext();
            model.AppendDraftContext(context, 0, *cache);
            Data result = model.RunDraft(13, *cache);
            result.ToDevice(CPU);
            return result;
        };
        auto expected = evaluate(dense);
        for (bool shared : {false, true}) {
            DraftFixture model(true);
            model.draftExperts = 4; model.draftTopK = 3;
            for (int layer = 0; layer < model.draftLayers; ++layer) {
                const auto p = "dspark.layers." + std::to_string(layer) + ".mlp.";
                auto &router = model.weight[p + "gate.weight"];
                router.dataType = FLOAT32; router.Resize({4, 256}); router.Allocate(0.0f);
                for (int e = -1; e < 4; ++e) {
                    const auto base = e < 0 ? p + "shared_experts." : p + "experts." + std::to_string(e) + ".";
                    for (std::string suffix : {"gateup_proj.weight", "down_proj.weight"}) {
                        auto &w = model.weight[base + suffix];
                        w.CopyFrom(model.weight[p + suffix]);
                        if ((e < 0) != shared && suffix == "down_proj.weight")
                            std::memset(w.cpuData, 0, w.GetBytes());
                    }
                }
            }
            auto actual = evaluate(model);
            double diff = 0, norm = 0;
            for (int i = 0; i < expected.Count(0); ++i) {
                const float e = BFloat16BitsToFloat32(((uint16_t *)expected.cpuData)[i]);
                const float a = BFloat16BitsToFloat32(((uint16_t *)actual.cpuData)[i]);
                diff += (a - e) * (a - e); norm += e * e;
            }
            if (!(diff < 0.0004 * norm)) throw std::runtime_error("MoE draft fallback changed the dense reference");
        }
        std::cout << "DRAFT MOE PASS" << std::endl;
    }
    void PrefillCommitChecks() {
        setenv("FASTLLM_DSPARK_TP", "1", 1);
        auto actual = CreateDraftContext(), reference = CreateDraftContext();
        auto bits = [](const Data &x) {
            Data host(x); host.ToDevice(DataDevice::CPU);
            return std::vector<uint16_t>((uint16_t *)host.cpuData, (uint16_t *)host.cpuData + host.Count(0));
        };
        int total = 0;
        for (int rows : {8192, 3, 512, 7, 4096, 1}) {
            TargetCapture capture;
            for (int layer : draftTargetLayers) {
                Data &feature = capture.hidden[layer];
                feature.dataType = BFLOAT16; feature.Resize({1, rows, embed_dim}); feature.Allocate();
                for (size_t i = 0; i < feature.Count(0); ++i)
                    ((uint16_t *)feature.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + total + layer * 19) * .031f));
                feature.ToDevice(DataDevice::CUDA, {0});
            }
            std::vector<std::pair<Data, Data>> unused;
            CommitDraftContext(capture, rows, *actual, unused);
            Data combined, projected, hidden;
            Cat(capture.hidden.at(0), capture.hidden.at(1), -1, combined);
            if (rows > 1) MatMulTransB(combined, weight["dspark.fc.weight"], projected);
            else Linear(combined, weight["dspark.fc.weight"], Data(), projected);
            KimiK3RMSNorm(projected, weight["dspark.hidden_norm.weight"], draftEps, hidden);
            AppendDraftContext(hidden, reference->committed, *reference);
            total += rows;
            if (actual->committed != total || reference->committed != total)
                throw std::runtime_error("prefill tail changed logical context length");
            for (int layer = 0; layer < draftLayers; ++layer)
                if (bits(actual->kv[layer].first) != bits(reference->kv[layer].first) ||
                    bits(actual->kv[layer].second) != bits(reference->kv[layer].second))
                    throw std::runtime_error("prefill tail projection changed visible draft KV");
        }
        std::cout << "DRAFT PREFILL TAIL PASS" << std::endl;
    }
    static void RunTPChecks(int ranks, bool mlpOnly, bool singleKV = false, int owner = 0, bool automatic = false, bool dp = false) {
        const std::string tp = (dp ? "dp:" : mlpOnly ? "mlp:" : "") + std::to_string(ranks);
        DraftFixture reference(true, singleKV ? 1 : ranks, owner);
        DraftFixture candidate(true, singleKV ? 1 : ranks, owner);
        if (automatic) {
            NaiveN05GraphTestAccess::SetDraftDevices(candidate, ranks);
            DraftFixture fallback(false);
            NaiveN05GraphTestAccess::SetDraftDevices(fallback, ranks);
            unsetenv("FASTLLM_DSPARK_TP");
            if (fallback.PrepareDraftTP() || fallback.weight["dspark.layers.0.mlp.down_proj.weight"].multiDeviceData)
                throw std::runtime_error("automatic draft TP must preserve unsupported weights for fallback");
        }
        auto selectCandidate = [&]() {
            if (automatic) unsetenv("FASTLLM_DSPARK_TP");
            else setenv("FASTLLM_DSPARK_TP", tp.c_str(), 1);
        };
        if (!FastllmInitNccl(std::vector<int>{0, 1})) throw std::runtime_error("target group init");
        const auto generation = FastllmGetNcclGeneration();
        auto bits = [](const Data &x) {
            size_t count = 1; for (int d : x.dims) count *= d;
            std::vector<uint16_t> out(count);
            if (cudaMemcpy(out.data(), x.cudaData, count * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("TP fixture read");
            return out;
        };
        auto floats = [&](const Data &x) {
            auto raw = bits(x); std::vector<float> out;
            for (auto value : raw) out.push_back(BFloat16BitsToFloat32(value));
            return out;
        };
        auto hidden = [&](int rows, int seed) {
            Data x(BFLOAT16, {1, rows, 256}); x.Allocate();
            for (int i = 0; i < x.Count(0); ++i)
                ((uint16_t *)x.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + seed) * .137f));
            x.ToDevice(DataDevice::CUDA, std::vector<int>{owner}); return x;
        };
        int checks = 0;
        for (int prefix : {3, 80, 249, 250, 1023, 1024, 32768, 3}) {
            auto a = reference.CreateDraftContext(), b = candidate.CreateDraftContext();
            int count = std::min(prefix, candidate.draftWindow - 1);
            Data h = hidden(count, prefix);
            setenv("FASTLLM_DSPARK_TP", "1", 1); reference.AppendDraftContext(h, prefix - count, *a);
            selectCandidate(); candidate.AppendDraftContext(h, prefix - count, *b);
            if (FastllmGetNcclGeneration() != generation) throw std::runtime_error("draft replaced target group");
            for (int layer = 0; layer < candidate.draftLayers; ++layer) {
                const std::string p = "dspark.layers." + std::to_string(layer) + ".";
                for (const char *name : {"self_attn.mergeqkv.weight", "self_attn.o_proj.weight",
                                         "mlp.gateup_proj.weight", "mlp.down_proj.weight"}) {
                    Data &w = candidate.weight[p + name];
                    if (w.cpuData || w.cudaData || w.multiDeviceDatas.size() != (size_t)ranks)
                        throw std::runtime_error("Draft TP retained source or missing rank");
                    const bool replicated = dp || (mlpOnly && std::string(name).find("self_attn.") == 0);
                    size_t total = 0; std::vector<uint16_t> first;
                    for (auto &entry : w.multiDeviceDatas) {
                        Data &local = *entry.second; total += local.GetBytes();
                        if (replicated) {
                            if (local.dims != w.dims || !w.IsTensorParallelReplicated())
                                throw std::runtime_error("attention replica shape");
                            FastllmCudaSetDevice(entry.first); auto current = bits(local);
                            if (first.empty()) first = current;
                            else if (first != current) throw std::runtime_error("attention replicas differ");
                        }
                    }
                    if (total != w.GetBytes() * (replicated ? ranks : 1))
                        throw std::runtime_error("Draft TP physical weight bytes");
                }
            }
            FastllmCudaSetDevice(owner);
            for (int round = 0; round < 4; ++round) {
                SetCudaGraph(false); Data expected = reference.RunDraft(11 + round, *a);
                auto ef = floats(expected);
                SetCudaGraph(true); Data actual = candidate.RunDraft(11 + round, *b);
                auto af = floats(actual);
                RequireCloseLogits(af.data(), ef, "TP versus single draft");
                SetCudaGraph(false); Data eager = candidate.RunDraft(11 + round, *b);
                if (bits(actual) != bits(eager)) throw std::runtime_error("TP graph/eager bits differ");
                if (a->committed != b->committed) throw std::runtime_error("TP advanced committed prefix");
                for (int layer = 0; layer < candidate.draftLayers; ++layer) {
                    for (int part = 0; part < 2; ++part) {
                        const Data &ka = part ? a->kv[layer].second : a->kv[layer].first;
                        const Data &kb = part ? b->kv[layer].second : b->kv[layer].first;
                        auto av = floats(ka), bv = floats(kb); std::vector<float> wanted;
                        if (ka.dims[1] != kb.dims[1] || ka.dims[2] != (dp || mlpOnly ? 1 : ranks) * kb.dims[2]) throw std::runtime_error("TP cache layout");
                        for (int row = 0; row < ka.dims[1]; ++row)
                            wanted.insert(wanted.end(), av.begin() + row * ka.dims[2], av.begin() + row * ka.dims[2] + kb.dims[2]);
                        RequireCloseLogits(bv.data(), wanted, "TP cache heads");
                    }
                }
                const int accepted = round == 3 ? 8 : round + 1;
                Data next = hidden(accepted, prefix + round + 91);
                setenv("FASTLLM_DSPARK_TP", "1", 1); reference.AppendDraftContext(next, a->committed, *a);
                selectCandidate(); candidate.AppendDraftContext(next, b->committed, *b);
                if (cudaMemsetAsync(next.cudaData, 0, next.GetBytes(), cudaStreamPerThread) != cudaSuccess)
                    throw std::runtime_error("TP context input reuse");
                ++checks;
            }
            reference.RecycleDraftContext(std::move(a));
            candidate.RecycleDraftContext(std::move(b));
        }
        if (!failVerifyBegin && !failVerifyInstantiate && verifyGraphLaunches == 0) throw std::runtime_error("no TP graph replay");
        if ((failVerifyBegin || failVerifyInstantiate) && verifyGraphLaunches != 0) throw std::runtime_error("TP graph failure not rolled back");
        std::cout << "DRAFT " << (mlpOnly ? "MLP " : "") << (dp ? "DP" : "TP") << ranks << " PASS checks=" << checks << " relative=" << largestLogitRelative
                  << " maximum=" << largestLogitAbsolute << " captures=" << verifyGraphCaptures << " launches=" << verifyGraphLaunches << std::endl;
        unsetenv("FASTLLM_DSPARK_TP");
    }
    static void RunContextTPChecks(int ranks) {
        DraftFixture reference(true, ranks), candidate(true, ranks);
        setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
        auto context = candidate.CreateDraftContext();
        Data initial(BFLOAT16, {1, 1, 256}); initial.Allocate();
        std::memset(initial.cpuData, 0, initial.GetBytes());
        initial.ToDevice(DataDevice::CUDA, {0});
        candidate.AppendDraftContext(initial, 0, *context);
        auto read = [](const Data &x) {
            Data host(x); ToDataType(host, FLOAT32); host.ToDevice(DataDevice::CPU);
            return std::vector<float>((float *)host.cpuData, (float *)host.cpuData + host.Count(0));
        };
        for (int rows : {1, 15, ranks * 16 - 1, ranks * 16, ranks * 16 + 3, 1025}) {
            Data input(BFLOAT16, {1, rows, 512}); input.Allocate();
            for (int i = 0; i < input.Count(0); ++i)
                ((uint16_t *)input.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + rows) * .037f));
            input.ToDevice(DataDevice::CUDA, {0});
            Data expected, actual, referenceProjection, candidateProjection;
            reference.ProjectDraftContext(input, referenceProjection, expected);
            candidate.ProjectDraftContext(input, candidateProjection, actual);
            if (cudaMemsetAsync(input.cudaData, 0, input.GetBytes(), cudaStreamPerThread) != cudaSuccess)
                throw std::runtime_error("context input reuse");
            auto a = read(actual), b = read(expected);
            RequireCloseLogits(a.data(), b, "distributed context projection");
        }
        unsetenv("FASTLLM_DSPARK_TP");
        std::cout << "DRAFT CONTEXT TP" << ranks << " PASS" << std::endl;
    }
    void RunDPStorageChecks(int ranks) {
        std::vector<std::shared_ptr<DraftContext>> contexts;
        Data h(BFLOAT16, {1, 3, embed_dim}); h.Allocate();
        std::memset(h.cpuData, 0, h.GetBytes()); h.ToDevice(DataDevice::CUDA, {0});
        for (int i = 0; i < ranks * 2 + 3; ++i) {
            auto c = CreateDraftContext(); AppendDraftContext(h, 0, *c);
            if (c->deviceRank != i % ranks) throw std::runtime_error("draft DP owner distribution");
            for (auto &pair : c->kv) for (Data *cache : {&pair.first, &pair.second})
                if (cache->dataDeviceIds != std::vector<int>{c->deviceRank})
                    throw std::runtime_error("draft DP KV is not on its owner");
            contexts.push_back(std::move(c));
        }
        for (auto &old : contexts) {
            const int rank = old->deviceRank; void *pointer = old->kv[0].first.cudaData;
            RecycleDraftContext(std::move(old));
            auto reused = CreateDraftContext();
            if (reused->committed || reused->deviceRank != rank || reused->kv[0].first.cudaData != pointer)
                throw std::runtime_error("draft DP replacement lost storage ownership");
            AppendDraftContext(h, 19, *reused);
            if (reused->committed != 22 || reused->kv[0].first.dataDeviceIds != std::vector<int>{rank})
                throw std::runtime_error("draft DP replacement corrupted context");
            Data graph, eager;
            SetCudaGraph(true); if (!RunDraftBatch({11}, {reused.get()}, graph)) throw std::runtime_error("DP survivor graph fallback");
            SetCudaGraph(false); if (!RunDraftBatch({11}, {reused.get()}, eager)) throw std::runtime_error("DP survivor eager fallback");
            Data a(graph), b(eager); a.ToDevice(DataDevice::CPU); b.ToDevice(DataDevice::CPU);
            if (a.dims != b.dims || std::memcmp(a.cpuData, b.cpuData, a.GetBytes()))
                throw std::runtime_error("draft DP non-root survivor graph/eager differs");
        }
        NaiveN05GraphTestAccess::SetDraftDevices(*this, ranks);
        auto otherOwner = std::make_shared<DraftContext>();
        otherOwner->deviceRank = 0;
        RecycleDraftContext(otherOwner);
        auto local = CreateDraftContext({1});
        if (local->deviceRank != 1 || TakeIdleDraftContext(0) != otherOwner)
            throw std::runtime_error("an idle cache displaced the target KV owner");
        AppendDraftContext(h, 0, *local);
        void *localKV = local->kv.front().first.cudaData;
        RecycleDraftContext(std::move(local));
        RecycleDraftContext(otherOwner);
        NaiveN05GraphTestAccess::CheckIndependentPDReservation(*this, 1, localKV);
        auto reused = CreateDraftContext({1});
        if (reused->committed || reused->deviceRank != 1 || reused->kv.empty() ||
            reused->kv.front().first.cudaData != localKV || TakeIdleDraftContext(1))
            throw std::runtime_error("draft DP failed to reuse the matching owner's KV");
        maxBatch = 1;
        ResponseContext released;
        draftContexts[&released.pastKeyValues] = std::move(reused);
        OnResponseContextRemoved(&released);
        auto retired = TakeIdleDraftContext(1);
        if (!retired || retired->kv.empty() || retired->kv.front().first.cudaData != localKV || TakeIdleDraftContext(-1))
            throw std::runtime_error("draft DP failed to recycle within the request limit");
        draftEnabled = true;
        bool rejected = false;
        try { DraftPDLayout(); } catch (const std::runtime_error &) { rejected = true; }
        if (!rejected) throw std::runtime_error("PD accepted an unsupported draft DP layout");
        std::cout << "DRAFT DP STORAGE PASS" << std::endl;
    }
    void RunWideBatchChecks(int count = 128) {
        auto read = [](const Data &x) {
            std::vector<uint16_t> bits(x.Count(0));
            if (cudaMemcpy(bits.data(), x.cudaData, bits.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("wide draft read");
            return bits;
        };
        auto equal = [&](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, const char *what) {
            if (a==b) return;
            std::vector<float> af, bf; size_t changed=0;
            for(size_t i=0;i<a.size();++i) {af.push_back(BFloat16BitsToFloat32(a[i]));bf.push_back(BFloat16BitsToFloat32(b[i]));changed+=a[i]!=b[i];}
            auto e=CompareLogits(af.data(),bf.data(),af.size());
            std::cerr<<what<<" changed="<<changed<<" relative="<<e.relative<<" max_abs="<<e.maximum<<" reference_max="<<e.scale<<std::endl;
            // FP32 NCCL can reorder additions (notably NVLS); small BF16
            // boundary changes may propagate through the five draft layers.
            // Keep a much tighter bound than the cross-GEMM model oracle.
            if (!e.acceptable || e.relative > 1.0/1024 || e.maximum > .01*e.scale)
                throw std::runtime_error(what);
        };
        std::vector<std::shared_ptr<DraftContext>> owned;
        std::vector<DraftContext *> contexts;
        std::vector<int> anchors;
        Data hidden(BFLOAT16, {1, draftWindow - 1, embed_dim}); hidden.Allocate();
        for (int i=0;i<hidden.Count(0);++i)
            ((uint16_t*)hidden.cpuData)[i]=Float32ToBFloat16RNEBits(std::sin(i*.137f));
        hidden.ToDevice(DataDevice::CUDA,std::vector<int>{0});
        for (int i=0;i<count;++i) {
            owned.push_back(CreateDraftContext()); contexts.push_back(owned.back().get());
            AppendDraftContext(hidden, i * 1024, *contexts.back());
            anchors.push_back((i*37+11)%256);
        }
        std::map<int, int> ownerRows;
        for (auto *context : contexts) ++ownerRows[context->deviceRank];
        bool dynamicBindings = true;
        for (const auto &owner : ownerRows)
            dynamicBindings = dynamicBindings && FastllmCudaNaiveDraftCacheBindingsSupported(
                owner.second, draftBlock, draftHeads, draftKvHeads, draftHeadDim, draftWindow);
        int checks=0;
        for (int turn=0;turn<3;++turn) {
            Data output;
            if (!RunDraftBatch(anchors,contexts,output)) throw std::runtime_error("wide draft fallback");
            auto expected=read(output);
            for (int trial=0;trial<10;++trial) {
                Data replay;
                if (!RunDraftBatch(anchors,contexts,replay)) throw std::runtime_error("wide replay fallback");
                equal(read(replay),expected,"wide draft replay exceeds FP32 reduction tolerance");
                ++checks;
            }
            SetCudaGraph(false); Data eager;
            if (!RunDraftBatch(anchors,contexts,eager)) throw std::runtime_error("wide eager fallback");
            equal(read(eager),expected,"wide draft graph/eager exceeds FP32 reduction tolerance");
            SetCudaGraph(true);
            std::vector<int> reordered;
            std::vector<DraftContext*> selected;
            for (int i=0;i<count;++i) {int at=(i*37+11)%count;reordered.push_back(anchors[at]);selected.push_back(contexts[at]);}
            const int permutationCaptures = verifyGraphCaptures;
            Data permuted;
            if (!RunDraftBatch(reordered,selected,permuted)) throw std::runtime_error("wide reordered draft fallback");
            if (dynamicBindings && verifyGraphCaptures != permutationCaptures)
                throw std::runtime_error("request churn recaptured the draft graph");
            auto values=read(permuted);
            SetCudaGraph(false); Data permutedEager;
            if (!RunDraftBatch(reordered, selected, permutedEager)) throw std::runtime_error("reordered eager fallback");
            equal(values, read(permutedEager), "rebound draft graph/eager exceeds FP32 reduction tolerance");
            SetCudaGraph(true);
            const size_t width=draftBlock*embed_dim;
            for(int i=0;i<count;++i) {
                int at=(i*37+11)%count;
                // Reordering GEMM rows can change BF16 rounding even without
                // graphs. Use the model oracle for that comparison, while the
                // identical-order graph/eager check above keeps its tight bound.
                std::vector<float> actualRow, expectedRow;
                for (size_t j = 0; j < width; ++j) {
                    actualRow.push_back(BFloat16BitsToFloat32(values[i * width + j]));
                    expectedRow.push_back(BFloat16BitsToFloat32(expected[at * width + j]));
                }
                RequireCloseLogits(actualRow.data(), expectedRow, "wide draft request permutation differs");
                ++checks;
            }
            for (auto &anchor : anchors) anchor=(anchor+17)%256;
        }
        if (dynamicBindings && ownerRows.size() > 1) {
            // Keep the global batch size while moving one slot to another KV
            // owner. Per-rank shapes must invalidate the previously captured graph.
            std::shared_ptr<DraftContext> replacement;
            do {
                replacement = CreateDraftContext();
                AppendDraftContext(hidden, 8192, *replacement);
                owned.push_back(replacement);
            } while (replacement->deviceRank == contexts.front()->deviceRank);
            auto selected = contexts;
            selected.front() = replacement.get();
            const int captures = verifyGraphCaptures;
            for (int pass = 0; pass < 2; ++pass) {
                const auto &active = pass ? contexts : selected;
                Data graph, eager;
                SetCudaGraph(true);
                if (!RunDraftBatch(anchors, active, graph)) throw std::runtime_error("DP owner replacement fallback");
                auto values = read(graph);
                SetCudaGraph(false);
                if (!RunDraftBatch(anchors, active, eager)) throw std::runtime_error("DP owner replacement eager fallback");
                equal(values, read(eager), "DP owner replacement graph/eager differs");
                ++checks;
            }
            SetCudaGraph(true);
            if (verifyGraphCaptures == captures) throw std::runtime_error("DP owner shape change reused an old graph");
        }
        std::cout << "DRAFT WIDE PASS checks=" << checks << std::endl;
    }
    void RunBatchChecks() {
        auto hidden = [&](int rows, int seed) {
            Data h(BFLOAT16, {1, rows, embed_dim}); h.Allocate();
            for (int i = 0; i < h.Count(0); ++i)
                ((uint16_t *)h.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + seed) * .137f));
            h.ToDevice(DataDevice::CUDA, std::vector<int>{0}); return h;
        };
        auto read = [](const Data &x) {
            size_t count = 1;
            for (int dim : x.dims) count *= dim;
            std::vector<uint16_t> bits(count);
            if (x.dataType != BFLOAT16 || x.dataDevice != DataDevice::CUDA ||
                cudaMemcpy(bits.data(), x.cudaData, count * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("draft batch read failed");
            std::vector<float> values;
            values.reserve(count);
            for (uint16_t bit : bits) values.push_back(BFloat16BitsToFloat32(bit));
            return values;
        };
        std::vector<std::shared_ptr<DraftContext>> reference, actual;
        std::vector<DraftContext *> contexts;
        std::vector<int> anchors{11, 57, 19, 101, 7, 83, 29, 217}, past{80, 1023, 32768, 249, 250, 3, 1024, 511};
        for (int p : past) {
            reference.push_back(CreateDraftContext()); actual.push_back(CreateDraftContext());
            Data h = hidden(std::min(p, draftWindow - 1), p);
            AppendDraftContext(h, p - h.dims[1], *reference.back());
            AppendDraftContext(h, p - h.dims[1], *actual.back());
            contexts.push_back(actual.back().get());
        }
        int checks = 0, batchReplays = 0;
        for (int round = 0; round < 5; ++round) {
            std::vector<std::vector<float>> expected;
            for (int b = 0; b < (int)anchors.size(); ++b) {
                Data h = RunDraft(anchors[b], *reference[b]); expected.push_back(read(h));
            }
            Data result;
            int launches = verifyGraphLaunches;
            if (!RunDraftBatch(anchors, contexts, result)) throw std::runtime_error("draft batch fell back");
            batchReplays += verifyGraphLaunches - launches;
            auto values = read(result);
            SetCudaGraph(false);
            Data eager;
            if (!RunDraftBatch(anchors, contexts, eager) || values != read(eager))
                throw std::runtime_error("batch draft graph/eager differs bitwise");
            SetCudaGraph(true);
            if (values.size() != anchors.size() * draftBlock * embed_dim) throw std::runtime_error("draft batch rows missing");
            for (int b = 0; b < (int)anchors.size(); ++b) {
                RequireCloseLogits(values.data() + b * draftBlock * embed_dim, expected[b], "draft batch hidden");
                Data solo = RunDraft(anchors[b], *actual[b]);
                auto soloValues = read(solo);
                RequireCloseLogits(soloValues.data(), expected[b], "draft batch to single transition");
                if (actual[b]->committed != past[b]) throw std::runtime_error("draft batch committed proposals");
                for (int layer = 0; layer < draftLayers; ++layer) {
                    for (int part = 0; part < 2; ++part) {
                        Data &a = part ? actual[b]->kv[layer].second : actual[b]->kv[layer].first;
                        Data &r = part ? reference[b]->kv[layer].second : reference[b]->kv[layer].first;
                        if (a.dims != r.dims || read(a) != read(r))
                            throw std::runtime_error("draft batch overwrote committed KV");
                    }
                }
                const int keep = 1 + (round + b) % 6;
                Data h = hidden(keep, past[b] + b * 91);
                AppendDraftContext(h, past[b], *reference[b]); AppendDraftContext(h, past[b], *actual[b]);
                past[b] += keep; anchors[b] = (anchors[b] + 29) % 256; ++checks;
            }
        }
        // Compare mixed accepted lengths against independent commits, then
        // consume the committed caches in the next draft block.
        for (int turn = 0; turn < 5; ++turn) {
            std::vector<int> lengths(anchors.size(), 8), counts;
            TargetCapture capture;
            for (int layer : draftTargetLayers) capture.hidden[layer].CopyFrom(hidden(8 * anchors.size(), 1009 + layer + turn));
            for (int b = 0; b < (int)anchors.size(); ++b) {
                counts.push_back(1 + (b + turn) % 8);
                TargetCapture single;
                for (int layer : draftTargetLayers) Split(capture.hidden.at(layer), 1, b * 8, (b + 1) * 8, single.hidden[layer]);
                std::vector<std::pair<Data, Data>> unused;
                CommitDraftContext(single, counts.back(), *reference[b], unused);
            }
            if (!CommitDraftContexts(capture, lengths, counts, contexts)) throw std::runtime_error("draft commit batch fell back");
            for (int b = 0; b < (int)anchors.size(); ++b) {
                if (actual[b]->committed != reference[b]->committed) throw std::runtime_error("batch commit length differs");
                for (int layer = 0; layer < draftLayers; ++layer) for (int part = 0; part < 2; ++part) {
                    auto &a = part ? actual[b]->kv[layer].second : actual[b]->kv[layer].first;
                    auto &r = part ? reference[b]->kv[layer].second : reference[b]->kv[layer].first;
                    if (a.dims != r.dims) throw std::runtime_error("batch commit KV shape differs");
                    auto av = read(a), rv = read(r); RequireCloseLogits(av.data(), rv, "batch committed KV");
                }
                Data a = RunDraft(anchors[b], *actual[b]), r = RunDraft(anchors[b], *reference[b]);
                auto av = read(a), rv = read(r); RequireCloseLogits(av.data(), rv, "draft after batch commit");
                ++checks;
            }
        }
        // Keep the batch shape fixed while replacing both KV addresses and
        // crossing the short-attention boundary. Only the first pair may capture.
        if (!failVerifyBegin && !failVerifyInstantiate) {
            for (bool lowLatency : {false, true}) {
                auto run = [&](const std::vector<int> &ids, const std::vector<DraftContext *> &rows, Data &result) {
                    return lowLatency ? RunDraftLowLatencyBatch(ids, rows, result, -1, nullptr, nullptr) : RunDraftBatch(ids, rows, result);
                };
                // Prepare a long/long pair once, then serve mixed, reordered,
                // short/short and original owners with capture disabled.
                const std::pair<int, int> pairs[] = {{1,2}, {0,2}, {2,0}, {0,5}, {1,2}};
                preparingGraphs = draftCapturing = true;
                for (const auto &pair : pairs) {
                    const std::vector<int> ids{anchors[pair.first], anchors[pair.second]};
                    const std::vector<DraftContext *> selected{contexts[pair.first], contexts[pair.second]};
                    Data result, eager;
                    SetCudaGraph(true);
                    const int captures = verifyGraphCaptures, launches = verifyGraphLaunches;
                    if (!run(ids, selected, result))
                        throw std::runtime_error("draft request replacement failed");
                    if ((!preparingGraphs || forceUnboundDraftAttention) && verifyGraphCaptures != captures)
                        throw std::runtime_error("draft request replacement captured a graph");
                    if ((verifyGraphLaunches != launches) == forceUnboundDraftAttention)
                        throw std::runtime_error("draft request replacement used the wrong execution path");
                    auto values = read(result);
                    SetCudaGraph(false);
                    if (!run(ids, selected, eager) || values != read(eager))
                        throw std::runtime_error("draft request replacement used stale KV or lengths");
                    ++checks;
                    preparingGraphs = draftCapturing = false;
                }
            }
            preparingGraphs = draftCapturing = true;
            SetCudaGraph(true);
        }
        // Reorder and resize the active set, exceeding the bounded graph cache.
        // Each captured KV binding must remain isolated from the next request set.
        for (int rotation = 0; rotation < 3; ++rotation) for (int count : {2, 3, 4, 8}) {
            std::vector<int> ids;
            std::vector<DraftContext *> selected;
            for (int i = 0; i < count; ++i) {
                const int at = (i + rotation) % contexts.size();
                ids.push_back(anchors[at]); selected.push_back(contexts[at]);
            }
            for (int repeat = 0; repeat < 2; ++repeat) {
                Data actual, eager;
                SetCudaGraph(true);
                int launches = verifyGraphLaunches;
                if (!RunDraftBatch(ids, selected, actual)) throw std::runtime_error("resized draft batch fell back");
                batchReplays += verifyGraphLaunches - launches;
                auto values = read(actual);
                SetCudaGraph(false);
                if (!RunDraftBatch(ids, selected, eager) || values != read(eager))
                    throw std::runtime_error("resized draft graph/eager differs bitwise");
                SetCudaGraph(true); ++checks;
            }
        }
        if (!failVerifyBegin && !failVerifyInstantiate && !forceUnboundDraftAttention && batchReplays == 0)
            throw std::runtime_error("batch draft never replayed a graph");
        if ((failVerifyBegin || failVerifyInstantiate || forceUnboundDraftAttention) && batchReplays != 0)
            throw std::runtime_error("batch draft failed capture did not fall back");
        std::cout << "DRAFT BATCH PASS checks=" << checks << " graph_replays=" << batchReplays << " relative=" << largestLogitRelative
                  << " maximum=" << largestLogitAbsolute << std::endl;
    }

    void Run() {
        int checks = 0;
        auto read = [](const Data &value) {
            size_t count = 1;
            for (int dim : value.dims)
                count *= dim;
            std::vector<uint16_t> bits(count);
            if (cudaMemcpy(bits.data(), value.cudaData, count * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("draft read failed");
            return bits;
        };
        auto hidden = [&](int count, int seed) {
            Data x(BFLOAT16, {1, count, embed_dim});
            x.Allocate();
            for (int i = 0; i < x.Count(0); ++i)
                ((uint16_t *)x.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + seed) * .137f));
            x.ToDevice(DataDevice::CUDA, std::vector<int>{0});
            return x;
        };
        for (int prefix : {3, 80, 249, 250, 1023, 1024, 32768, 3}) {
            auto candidate = CreateDraftContext();
            auto reference = std::make_shared<DraftContext>();
            int count = std::min(prefix, draftWindow - 1);
            Data h = hidden(count, prefix);
            AppendDraftContext(h, prefix - count, *candidate);
            AppendDraftContext(h, prefix - count, *reference);
            for (int round = 0; round < 4; ++round) {
                SetCudaGraph(false);
                Data expected = RunDraft(11 + round, *reference);
                auto bits = read(expected);
                SetCudaGraph(true);
                Data actual = RunDraft(11 + round, *candidate);
                if (bits != read(actual))
                    throw std::runtime_error("draft backbone differs from eager");
                if (candidate->committed != reference->committed)
                    throw std::runtime_error("draft proposal changed committed length");
                Data base(BFLOAT16, {1, draftBlock, 513});
                base.Allocate();
                for (int i = 0; i < base.Count(0); ++i)
                    ((uint16_t *)base.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + round + prefix) * .019f));
                base.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                std::vector<int> expectedIds, actualIds;
                int previous = 11 + round;
                for (int step = 0; step < draftBlock; ++step) {
                    Data id(FLOAT32, {1, 1}, {(float)previous}), latent, bias, logits, top;
                    Embedding(id, weight["dspark.markov_head.markov_w1.weight"], latent);
                    ToDataType(latent, BFLOAT16);
                    Linear(latent, weight["dspark.markov_head.markov_w2.weight"], Data(), bias);
                    Split(base, 1, step, step + 1, logits);
                    AddTo(logits, bias); ToDataType(logits, FLOAT32); TopK(logits, top, 1);
                    top.ToDevice(DataDevice::CPU);
                    previous = (int)((float *)top.cpuData)[0]; expectedIds.push_back(previous);
                }
                bool proposalGraph = RunDraftProposalGraph(11 + round, base, *candidate, actualIds);
                if (!failVerifyBegin && !failVerifyInstantiate) {
                    if (!proposalGraph || actualIds != expectedIds)
                        throw std::runtime_error("GPU proposal chain differs from eager");
                } else if (proposalGraph) throw std::runtime_error("failed proposal graph did not fall back");
                Data tail;
                Split(base, 1, 0, draftBlock - 1, tail);
                if (RunDraftProposalGraph(11, tail, *candidate, actualIds))
                    throw std::runtime_error("incomplete proposal block did not fall back");
                for (int layer = 0; layer < draftLayers; ++layer) {
                    if (read(candidate->kv[layer].first) != read(reference->kv[layer].first) ||
                        read(candidate->kv[layer].second) != read(reference->kv[layer].second))
                        throw std::runtime_error("draft proposal changed visible KV");
                }
                int accepted = round == 3 ? 8 : round + 1;
                Data next = hidden(accepted, round + prefix);
                TargetCapture capture;
                capture.hidden.emplace(0, next);
                capture.hidden.emplace(1, hidden(accepted, round + prefix + 17));
                Data joined, projected, normed;
                Cat(capture.hidden.at(0), capture.hidden.at(1), -1, joined);
                if (accepted > 1) MatMulTransB(joined, weight["dspark.fc.weight"], projected);
                else Linear(joined, weight["dspark.fc.weight"], Data(), projected);
                KimiK3RMSNorm(projected, weight["dspark.hidden_norm.weight"], draftEps, normed);
                std::vector<std::pair<Data, Data>> unused;
                CommitDraftContext(capture, accepted, *candidate, unused);
                AppendDraftContext(normed, reference->committed, *reference);
                for (int layer = 0; layer < draftLayers; ++layer) {
                    if (read(candidate->kv[layer].first) != read(reference->kv[layer].first) ||
                        read(candidate->kv[layer].second) != read(reference->kv[layer].second))
                        throw std::runtime_error("draft commit workspace changed KV");
                }
                ++checks;
            }
            // Exercise the same bounded storage transfer as request removal.
            RecycleDraftContext(std::move(candidate));
        }
        if (!failVerifyBegin && !failVerifyInstantiate && verifyGraphLaunches == 0)
            throw std::runtime_error("draft did not replay a graph");
        if ((failVerifyBegin || failVerifyInstantiate) && verifyGraphLaunches != 0)
            throw std::runtime_error("failed draft graph was launched");
        std::cout << "DRAFT GRAPH PASS checks=" << checks << " captures=" << verifyGraphCaptures
                  << " launches=" << verifyGraphLaunches << std::endl;
    }
};
#endif

int main(int argc, char **argv) {
    try {
        CheckLogitComparison();
        int ranks = argc > 1 ? std::stoi(argv[1]) : 8;
        if (ranks != 1 && ranks != 2 && ranks != 4 && ranks != 8)
            return 2;
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < ranks)
            return 77;
        if (argc > 2 && std::string(argv[2]) == "reduce_rows") {
            VerifyRowAllReduce(ranks);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "reduce_chunks") {
            VerifyChunkedRowAllReduce(ranks);
            return 0;
        }
        SetThreads(4);
        SetDeviceMap({{"cuda:0", 1}});
        FastllmCudaSetDevice(0);
        if (argc > 2 && std::string(argv[2]) == "local_prefill_router") {
            VerifyLocalPrefillRouter(); return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "attention_dp_serving" ||
                         std::string(argv[2]) == "attention_dp_pipeline" ||
                         std::string(argv[2]) == "attention_dp_serving_large")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            failGraphDevice = ranks - 1;
            failVerifyInstantiate = argc > 4 && std::string(argv[4]) == "failinstantiate";
#endif
            Fixture fixture(ranks, false, true, true, true);
            const bool pipeline = std::string(argv[2]) == "attention_dp_pipeline";
            const std::string kvType = pipeline && argc > 4 ? argv[4] : "fp8";
            if (kvType != "bf16" && kvType != "fp8")
                throw std::invalid_argument("DP pipeline KV type must be bf16 or fp8");
            fixture.SetKVCacheDataType(kvType == "bf16" ? BFLOAT16 : FP8_E4M3);
            const bool history = pipeline && argc > 5 && std::string(argv[5]) == "history";
            fixture.SetSaveHistoryChat(history);
            const bool large = std::string(argv[2]) == "attention_dp_serving_large";
            fixture.AttentionDPServingChecks(argc > 3 ? std::stoi(argv[3]) : ranks, large ? 1024 : 0);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            if (!failVerifyInstantiate)
#endif
                if (!large) fixture.AttentionDPServingPlanChecks(argc > 3 ? std::stoi(argv[3]) : ranks);
            if (pipeline)
                fixture.AttentionDPPipelineChecks(argc > 3 ? std::stoi(argv[3]) : ranks,
                    argc > 6 && std::string(argv[6]) == "grammar", argc > 7 ? std::stoi(argv[7]) : 4088);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_ring") {
            SetCudaEmbedding(true);
            const int groups = argc > 3 ? std::stoi(argv[3]) : 8;
            const bool fp8 = argc > 4 && std::string(argv[4]) == "fp8";
            const bool sparse = argc > 5 && std::string(argv[5]) == "kvmem";
            std::vector<std::vector<float>> expected;
            {
                Fixture fixture(ranks, false, true, true, true);
                if (fp8) fixture.SetKVCacheDataType(FP8_E4M3);
                expected = fixture.AttentionDPRing(groups, false, sparse);
            }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            failGraphDevice = ranks - 1;
            failVerifyBegin = argc > 5 && std::string(argv[5]) == "failbegin";
            failVerifyInstantiate = argc > 5 && std::string(argv[5]) == "failinstantiate";
#endif
            Fixture fixture(ranks, false, true, true, true);
            if (fp8) fixture.SetKVCacheDataType(FP8_E4M3);
            auto actual = fixture.AttentionDPRing(groups, true, sparse);
            if (actual.size() != expected.size()) throw std::runtime_error("DP ring output count mismatch");
            for (size_t i = 0; i < actual.size(); ++i) {
                if (actual[i].size() != expected[i].size()) throw std::runtime_error("DP ring output shape mismatch");
                RequireCloseLogits(actual[i].data(), expected[i], "DP ring logits/hidden i=" + std::to_string(i));
            }
            std::cout << "ATTENTION DP RING PASS dp=" << groups << " outputs=" << actual.size()
                      << " relative=" << largestLogitRelative << std::endl;
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "paged_cache_restart") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 4 && std::string(argv[4]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.PagedCacheRestartChecks(argc > 3 ? std::stoi(argv[3]) : ranks);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_prefix") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true); fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.AttentionDPPrefix(argc > 3 ? std::stoi(argv[3]) : 2,
                argc > 4 && std::string(argv[4]) == "draft",
                argc > 5 && std::string(argv[5]) == "kvmem",
                argc > 5 && std::string(argv[5]) == "l2");
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_admission") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks); fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.AttentionDPAdmission(argc > 3 ? std::stoi(argv[3]) : 2,
                argc > 4 && (std::string(argv[4]) == "batch" || std::string(argv[4]) == "chunked"),
                argc > 4 && std::string(argv[4]) == "chunked");
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "attention_dp_indexer" || std::string(argv[2]) == "attention_dp_kvmem")) {
            SetCudaEmbedding(true); SetCudaGraph(false);
            const int groups = argc > 3 ? std::stoi(argv[3]) : 2;
            const bool graph = argc > 4 && std::string(argv[4]) == "graph";
            std::vector<std::vector<float>> expected;
            { Fixture fixture(ranks, false, true, true, true); fixture.SetKVCacheDataType(FP8_E4M3);
              expected = fixture.AttentionDPIndexer(groups, false, false); }
            Fixture fixture(ranks, false, true, true, true); fixture.SetKVCacheDataType(FP8_E4M3);
            auto actual = fixture.AttentionDPIndexer(groups, true, graph, std::string(argv[2]) == "attention_dp_kvmem");
            if (actual.size() != expected.size()) throw std::runtime_error("DP Indexer output count mismatch");
            for (size_t i = 0; i < actual.size(); ++i)
                RequireCloseLogits(actual[i].data(), expected[i], "DP Indexer i=" + std::to_string(i));
            std::cout << "ATTENTION DP INDEXER PASS relative=" << largestLogitRelative << std::endl;
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_pool") {
            SetCudaGraph(false); SetCudaEmbedding(true);
            const int groups = argc > 3 ? std::stoi(argv[3]) : 2;
            const bool fp8 = argc > 4 && std::string(argv[4]) == "fp8";
            std::vector<std::vector<float>> expected;
            { Fixture fixture(ranks); if (fp8) fixture.SetKVCacheDataType(FP8_E4M3);
              expected = fixture.AttentionDPChecks(groups, true); }
            Fixture fixture(ranks); if (fp8) fixture.SetKVCacheDataType(FP8_E4M3);
            auto actual = fixture.AttentionDPChecks(groups, true, false, true);
            if (actual.size() != expected.size()) throw std::runtime_error("DP pool output count mismatch");
            for (size_t i = 0; i < actual.size(); ++i)
                RequireCloseLogits(actual[i].data(), expected[i], "DP pool i=" + std::to_string(i));
            std::cout << "ATTENTION DP POOL PASS relative=" << largestLogitRelative << std::endl;
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_dspark") {
            SetCudaGraph(argc > 6 && std::string(argv[6]) != "eager"); SetCudaEmbedding(true);
            const int groups=argc>3 ? std::stoi(argv[3]) : 2;
            const int candidates=argc>4 ? std::stoi(argv[4]) : 3;
            const bool finiteTopK=argc>5 && std::string(argv[5])=="sample_topk";
            const bool sampleOracle=argc>5 && std::string(argv[5])=="sample_oracle";
            const bool toolGrammar=argc>5 && std::string(argv[5])=="sample_tools";
            const bool sample=toolGrammar || sampleOracle || finiteTopK || (argc>5 && std::string(argv[5])=="sample");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            failGraphDevice = ranks - 1;
            failVerifyBegin = argc > 6 && std::string(argv[6]) == "fail_begin";
            failVerifyInstantiate = argc > 6 && std::string(argv[6]) == "fail_instantiate";
#endif
            Fixture fixture(ranks); fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.AttentionDPSpark(groups,candidates,sample,finiteTopK,sampleOracle,toolGrammar);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp_verify") {
            SetCudaGraph(argc > 6 && std::string(argv[6]) == "graph"); SetCudaEmbedding(true);
            const int groups = argc > 3 ? std::stoi(argv[3]) : 2;
            const bool fp8 = argc > 4 && std::string(argv[4]) == "fp8";
            const bool scatter = argc > 5 && std::string(argv[5]) == "scatter";
            std::vector<std::vector<float>> expected;
            { Fixture fixture(ranks); if(fp8) fixture.SetKVCacheDataType(FP8_E4M3);
              expected=fixture.AttentionDPVerification(groups,scatter); }
            Fixture fixture(ranks); if(fp8) fixture.SetKVCacheDataType(FP8_E4M3);
            auto actual=fixture.AttentionDPVerification(groups,true,scatter);
            if(actual.size()!=expected.size()) throw std::runtime_error("DP verify count mismatch");
            for(size_t i=0;i<actual.size();++i) {
                if(actual[i].size()!=expected[i].size()) throw std::runtime_error("DP verify shape mismatch");
                if (scatter && actual[i] != expected[i]) throw std::runtime_error("Distributed verification logits differ from gathered logits");
                RequireCloseLogits(actual[i].data(),expected[i],"DP verify logits/hidden i="+std::to_string(i));
            }
            std::cout<<"ATTENTION DP VERIFY PASS world="<<ranks<<" dp="<<groups
                     <<" outputs="<<actual.size()<<" relative="<<largestLogitRelative<<std::endl;
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "attention_dp") {
            SetCudaGraph(false); SetCudaEmbedding(true);
            const int groups = argc > 3 ? std::stoi(argv[3]) : 2;
            const bool fp8 = argc > 4 && std::string(argv[4]) == "fp8";
            std::vector<std::vector<float>> expected;
            {
                Fixture independent(ranks);
                if (fp8) independent.SetKVCacheDataType(FP8_E4M3);
                expected = independent.AttentionDPChecks(groups, false);
            }
            {
                Fixture world(ranks);
                if (fp8) world.SetKVCacheDataType(FP8_E4M3);
                auto oracle = world.AttentionDPChecks(groups, false, true);
                for (size_t i = 0; i < oracle.size(); ++i)
                    RequireCloseLogits(expected[i].data(), oracle[i], "DP vs world-TP logits");
            }
            Fixture combined(ranks);
            if (fp8) combined.SetKVCacheDataType(FP8_E4M3);
            auto actual = combined.AttentionDPChecks(groups, true);
            if (actual.size() != expected.size()) throw std::runtime_error("DP output count mismatch");
            for (size_t i = 0; i < actual.size(); ++i) {
                if (actual[i].size() != expected[i].size() || actual[i].empty())
                    throw std::runtime_error("DP logits shape mismatch");
                RequireCloseLogits(actual[i].data(), expected[i], "DP combined vs independent logits");
            }
            std::cout << "ATTENTION DP PASS world=" << ranks << " dp=" << groups
                      << " outputs=" << actual.size() << " relative=" << largestLogitRelative << std::endl;
            return 0;
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (argc > 2 && (std::string(argv[2]) == "kvmem_fp4" || std::string(argv[2]) == "gpu_fp4")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            std::vector<float> reference;
            const bool gpu = std::string(argv[2]) == "gpu_fp4";
            for (int mode = 0; mode < (gpu ? 3 : 2); ++mode) {
                Fixture fixture(ranks, false, true, true, true);
                const std::string storage = argc > 3 ? argv[3] : "layer_shard";
                fixture.SetIndexerTPStorage(storage == "layer_shard", storage == "context_shard");
                fixture.SetKVCacheDataType(FP4_E2M1);
                if (argc <= 4 || std::string(argv[4]) != "auto") fixture.SetIndexerDataType(FP8_E4M3);
                auto result = fixture.SparseKvRun(!gpu || mode == 0, gpu ? mode == 2 : mode == 1);
                if (mode == 0) reference = std::move(result);
                else {
                    if (result.size() != reference.size()) throw std::runtime_error("FP4 logits missing");
                    RequireCloseLogits(result.data(), reference, "FP4 storage/graph changed model logits");
                    std::cout << "FP4 EXECUTION PASS logits=" << result.size()
                              << " relative=" << largestLogitRelative << std::endl;
                }
            }
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_moe") {
            DraftFixture::CheckMoeFallback(); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_prefill_tail") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            DraftFixture fixture(true, 2, 0, 5); fixture.PrefillCommitChecks(); return 0;
        }
#endif
        if (argc > 2 && std::string(argv[2]) == "pd_group_draft") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", ("dp:" + std::to_string(ranks)).c_str(), 1);
            Fixture fixture(ranks, false, true, true, true);
            fixture.SetKVCacheDataType(BFLOAT16); fixture.SetIndexerDataType(FP8_E4M3);
            fixture.PDStateChecks(false, argc > 3 && std::string(argv[3]) == "rdma", false, true, ranks);
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "pd_owner_commit") {
            const bool ring = argc > 3 && std::string(argv[3]) == "ring";
            if (ring) SetPageLen(32);
            SetCudaEmbedding(true); SetCudaGraph(ring);
            Fixture fixture(ranks, false, true, true, true);
            fixture.CheckPDDraftOwnerCommit(ring);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "pd_draft_tp_to_dp") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            const int dst = argc > 3 ? std::stoi(argv[3]) : ranks;
            if (devices < dst) return 77;
            std::vector<PDGroupRecord> records;
            {
                Fixture producer(ranks, false, true, true, true);
                producer.SetKVCacheDataType(FP8_E4M3); producer.SetIndexerDataType(FP8_E4M3);
                producer.ConfigureDraftParallel(ranks, false);
                producer.pdPrefillOnly = true;
                producer.PreparePDGroupFixture(1, true); records = producer.ExportPDGroupFixture(true);
            }
            Fixture consumer(dst, false, true, true, true);
            consumer.SetKVCacheDataType(FP8_E4M3); consumer.SetIndexerDataType(FP8_E4M3);
            consumer.PreparePDGroupFixture(dst, true); consumer.ImportPDGroupFixture(records, false, true);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "pd_group") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            const auto type = argc > 4 && std::string(argv[4]) == "bf16" ? BFLOAT16 : FP8_E4M3;
            const int dp = argc > 3 ? std::stoi(argv[3]) : ranks, destination = argc > 5 ? std::stoi(argv[5]) : 0;
            const bool rdma = argc > 6 && std::string(argv[6]) == "rdma";
            if (destination) {
                std::vector<PDGroupRecord> records;
                {
                    Fixture producer(ranks, false, true, true, true);
                    producer.SetKVCacheDataType(type); producer.SetIndexerDataType(FP8_E4M3);
                    producer.PreparePDGroupFixture(dp); records = producer.ExportPDGroupFixture();
                }
                SetCudaGraph(true);
                Fixture consumer(destination, false, true, true, true);
                consumer.SetKVCacheDataType(type); consumer.SetIndexerDataType(FP8_E4M3);
                consumer.PreparePDGroupFixture(destination / (ranks / dp));
                consumer.ImportPDGroupFixture(records, rdma);
            } else {
                Fixture fixture(ranks, false, true, true, true);
                fixture.SetKVCacheDataType(type); fixture.SetIndexerDataType(FP8_E4M3);
                fixture.PDStateChecks(false, rdma, false, false, dp);
            }
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "pd_state" || std::string(argv[2]) == "pd_kvmem" ||
                        std::string(argv[2]) == "pd_draft")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp4") fixture.SetKVCacheDataType(FP4_E2M1);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.SetIndexerTPStorage(argc > 4 && std::string(argv[4]) == "layer_shard");
            fixture.SetIndexerDataType(FP8_E4M3);
            fixture.PDStateChecks(std::string(argv[2]) == "pd_kvmem", argc > 5 && std::string(argv[5]) == "rdma",
                                  argc > 4 && std::string(argv[4]) == "layer_shard",
                                  std::string(argv[2]) == "pd_draft", argc > 6 ? std::stoi(argv[6]) : 1); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_prefix") {
            SetCudaEmbedding(true); SetCudaGraph(!(argc > 4 && std::string(argv[4]) == "eager"));
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.DraftPrefixChecks(); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "verify_batch") {
            SetCudaEmbedding(true); SetCudaGraph(true);
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            failVerifyBegin = argc > 4 && std::string(argv[4]) == "failbegin";
            failVerifyInstantiate = argc > 4 && std::string(argv[4]) == "failinstantiate";
#endif
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.VerifyBatches(argc > 5 && std::string(argv[5]) == "layer_shard");
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
            if (!verifyGraphCaptures || ((failVerifyBegin || failVerifyInstantiate) && verifyGraphLaunches))
                throw std::runtime_error("batch graph capture/fallback was not exercised");
            std::cout << "BATCH GRAPH captures=" << verifyGraphCaptures << " launches=" << verifyGraphLaunches << std::endl;
#endif
            return 0;
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (argc > 2 && std::string(argv[2]) == "draft_tp_wide") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            VerifyDraftReduction(ranks);
            DraftFixture fixture(true, 4, 0, 5, true, 5);
            fixture.RunWideBatchChecks();
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_dp") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            DraftFixture::RunTPChecks(ranks, false, false, 0, false, true);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_dp_storage") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", ("dp:" + std::to_string(ranks)).c_str(), 1);
            DraftFixture fixture(true, 4);
            fixture.RunDPStorageChecks(ranks);
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_dp_wide") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", ("dp:" + std::to_string(ranks)).c_str(), 1);
            DraftFixture fixture(true, 4, 0, 7, argc > 4 && std::string(argv[4]) == "large", 5);
            fixture.RunWideBatchChecks(argc > 3 ? std::stoi(argv[3]) : 129);
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_dp_large") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            failGraphDevice = 0;
            failVerifyBegin = argc > 4 && std::string(argv[4]) == "failbegin";
            failVerifyInstantiate = argc > 4 && std::string(argv[4]) == "failinstantiate";
            setenv("FASTLLM_DSPARK_TP", ("dp:" + std::to_string(ranks)).c_str(), 1);
            DraftFixture fixture(true, 4, 0, argc > 3 ? std::stoi(argv[3]) : 7, true);
            fixture.RunBatchChecks();
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_tp_large") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            DraftFixture fixture(true, 4, 0, 5, true);
            fixture.RunBatchChecks();
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_batch") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            failGraphDevice = 0;
            if (argc > 5) {
                failVerifyBegin = std::string(argv[5]) == "failbegin";
                failVerifyInstantiate = std::string(argv[5]) == "failinstantiate";
                forceUnboundDraftAttention = std::string(argv[5]) == "unbound";
            }
            if (ranks > 1) setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            DraftFixture fixture(argc > 3 && std::string(argv[3]) == "merged", ranks > 1 ? std::min(4, ranks) : 2,
                                 0, argc > 4 ? std::stoi(argv[4]) : 7);
            fixture.RunBatchChecks();
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "kvmem_draft" || std::string(argv[2]) == "gpu_context_draft")) {
            const bool gpuContext = std::string(argv[2]) == "gpu_context_draft";
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            failGraphDevice = 0;
            failVerifyBegin = argc > 7 && std::string(argv[7]) == "failbegin";
            failVerifyInstantiate = argc > 7 && std::string(argv[7]) == "failinstantiate";
            const int block = argc > 4 ? std::stoi(argv[4]) : 5;
            const int resident = argc > 5 ? std::stoi(argv[5]) : 16384;
            std::vector<float> reference;
            for (bool enabled : {false, true}) {
                Fixture fixture(ranks, false, true, true, true);
                const std::string storage = argc > 6 ? argv[6] : "layer_shard";
                fixture.SetIndexerTPStorage(storage != "replicated" && !(enabled && storage == "context_shard"),
                                            enabled && storage == "context_shard");
                if (storage == "scaled_fp8" || storage == "context_shard") fixture.SetIndexerDataType(FP8_E4M3);
                if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
                auto result = fixture.SparseDraftChecks(enabled && !gpuContext, block, resident, !failVerifyBegin && !failVerifyInstantiate,
                    argc > 7 && std::string(argv[7]) == "warmup" ? 4096 : 1024);
                if (!enabled) reference = std::move(result);
                else {
                    if (result.size() != reference.size()) throw std::runtime_error("sparse draft trace shape");
                    RequireCloseLogits(result.data(), reference, "sparse draft target/hidden/backbone/head differs");
                    size_t exact = 0; for (size_t i = 0; i < result.size(); ++i) exact += result[i] == reference[i];
                    std::cout << (gpuContext ? "GPU CONTEXT DSPARK PASS exact=" : "KVMEM DSPARK PASS exact=") << exact << "/" << result.size()
                              << " relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
                }
            }
            if ((failVerifyBegin || failVerifyInstantiate) && verifyGraphLaunches)
                throw std::runtime_error("failed verification capture was replayed");
            std::cout << "KVMEM VERIFY GRAPH captures=" << verifyGraphCaptures
                      << " launches=" << verifyGraphLaunches << std::endl;
            unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_prefill_batch") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            Fixture fixture(ranks, false, true, true, true);
            const bool context = argc > 4 && std::string(argv[4]) == "gpu_context";
            const bool sparse = !context && (argc <= 4 || std::string(argv[4]) != "ordinary");
            fixture.SetIndexerTPStorage(!sparse && !context, sparse || context);
            fixture.SetIndexerDataType(FP8_E4M3);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.DraftPrefixChecks(sparse, true, argc > 5 && std::string(argv[5]) == "chunked"); unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "kvmem_draft_prefix") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            setenv("FASTLLM_DSPARK_TP", std::to_string(ranks).c_str(), 1);
            Fixture fixture(ranks, false, true, true, true);
            fixture.SetIndexerTPStorage(true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.DraftPrefixChecks(true); unsetenv("FASTLLM_DSPARK_TP"); return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "kvmem_pool" || std::string(argv[2]) == "gpu_pool")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            const bool context = argc > 4 && std::string(argv[4]) == "context_shard";
            fixture.SetIndexerTPStorage(!context, context);
            if (context) fixture.SetIndexerDataType(FP8_E4M3);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.SharedPoolServingChecks(std::string(argv[2]) == "kvmem_pool",
                argc <= 5 || std::string(argv[5]) != "single_prefill");
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "kvmem" || std::string(argv[2]) == "gpu_context")) {
            const bool gpuContext = std::string(argv[2]) == "gpu_context";
            SetCudaEmbedding(true); SetCudaGraph(true);
            std::vector<float> reference;
            for (bool enabled : {false, true}) {
                Fixture fixture(ranks, false, true, true, true);
                fixture.SetIndexerTPStorage(!(gpuContext && enabled), gpuContext && enabled);
                if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
                if (argc > 4 && std::string(argv[4]) == "fp8") fixture.SetIndexerDataType(FP8_E4M3);
                auto result = fixture.SparseKvRun(enabled && !gpuContext);
                if (!enabled) reference = std::move(result);
                else {
                    if (reference.size() != result.size()) throw std::runtime_error("KVMem logits missing");
                    RequireCloseLogits(result.data(), reference, "KVMem changed model logits");
                    size_t exact = 0;
                    for (size_t i = 0; i < result.size(); ++i) exact += result[i] == reference[i];
                    std::cout << (gpuContext ? "GPU CONTEXT MODEL PASS ranks=" : "KVMEM MODEL PASS ranks=") << ranks << " exact=" << exact << "/" << result.size()
                        << " relative=" << largestLogitRelative << " max_abs=" << largestLogitAbsolute << std::endl;
                }
            }
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "indexer_storage") {
            SetCudaEmbedding(true);
            const bool graph = argc <= 5 || std::string(argv[5]) != "eager";
            SetCudaGraph(graph);
            std::vector<float> reference;
            for (bool shard : {false, true}) {
                Fixture fixture(ranks, false, true, true, true, true);
                if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
                if (argc > 4 && std::string(argv[4]) == "fp8") fixture.SetIndexerDataType(FP8_E4M3);
                auto result = fixture.IndexerStorageRun(shard, graph);
                if (!shard) reference = std::move(result);
                else {
                    if (reference.size() != result.size()) throw std::runtime_error("Indexer storage logits missing");
                    RequireCloseLogits(result.data(), reference, "Indexer layer storage changed logits");
                    size_t exact = 0;
                    for (size_t i = 0; i < result.size(); ++i) exact += result[i] == reference[i];
                    std::cout << "INDEXER STORAGE PASS ranks=" << ranks << " exact=" << exact
                              << "/" << result.size() << " relative=" << largestLogitRelative << std::endl;
                }
            }
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "serving_page_growth" || std::string(argv[2]) == "serving_kvmem_transition")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            if (argc > 3 && std::string(argv[3]) == "fp4") fixture.SetKVCacheDataType(FP4_E2M1);
            if (argc > 4 && std::string(argv[4]) == "layer_shard") fixture.SetIndexerTPStorage(true);
            if (argc > 4 && std::string(argv[4]) == "context_shard") fixture.SetIndexerTPStorage(false, true);
            if (argc > 5 && std::string(argv[5]) == "fp8") fixture.SetIndexerDataType(FP8_E4M3);
            fixture.ServingPageGrowthChecks(std::string(argv[2]) == "serving_kvmem_transition");
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "cuda_sampling" || std::string(argv[2]) == "attention_dp_sampling")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            fixture.CudaSamplingChecks(std::string(argv[2]) == "attention_dp_sampling"
                ? (argc > 3 ? std::stoi(argv[3]) : ranks) : 1);
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "history_serving" || std::string(argv[2]) == "kvmem_prefix")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            if (argc > 3 && std::string(argv[3]) == "fp4") fixture.SetKVCacheDataType(FP4_E2M1);
            if (argc > 4 && std::string(argv[4]) == "fp8") fixture.SetIndexerDataType(FP8_E4M3);
            if (argc > 5) fixture.SetIndexerTPStorage(std::string(argv[5]) == "layer_shard",
                std::string(argv[5]) == "context_shard");
            fixture.HistoryServingChecks(true, std::string(argv[2]) == "kvmem_prefix");
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "speculative_serving") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            failGraphDevice = ranks - 1;
            failVerifyBegin = argc > 3 && std::string(argv[3]) == "failbegin";
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            Fixture fixture(ranks, false, true, true, true);
            const std::string mode = argc > 3 ? argv[3] : "graph";
            fixture.SpeculativeServingChecks(mode == "batch5" ? 5 : mode == "batch8" ? 8 : 4);
            return 0;
        }
#endif
        if (argc > 2 && std::string(argv[2]) == "feature_graph") {
            SetCudaEmbedding(true);
            Fixture fixture(ranks, true, true);
            fixture.FeatureGraphChecks();
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "history") {
            bool graph = argc <= 3 || std::string(argv[3]) != "eager";
            SetCudaEmbedding(true);
            SetCudaGraph(graph);
            Fixture fixture(ranks, false, true, true, true);
            fixture.HistoryServingChecks(graph);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "selection") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, true, true); fixture.VerifySelections(ranks);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "head") {
            Fixture fixture(ranks);
            fixture.VerifyHead();
            return 0;
        }
#ifdef FASTLLM_TEST_VERIFY_GRAPH_HOOKS
        if (argc > 2 && std::string(argv[2]) == "serving_invalidation") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            fixture.ServingGraphInvalidationChecks();
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "serving_graph" || std::string(argv[2]) == "serving_pipeline" || std::string(argv[2]) == "serving_pipeline_fallback" || std::string(argv[2]) == "serving_pipeline_nopeer" || std::string(argv[2]) == "serving_padding" ||
                        std::string(argv[2]) == "serving_ragged" || std::string(argv[2]) == "serving_large")) {
            SetCudaEmbedding(true); SetCudaGraph(true);
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            failGraphDevice = ranks - 1;
            failPeerAccess = std::string(argv[2]) == "serving_pipeline_nopeer";
            Fixture fixture(ranks, false, true, true, true);
            failPipelineCompose = std::string(argv[2]) == "serving_pipeline_fallback";
            failSelectionCompose = argc > 3 && std::string(argv[3]) == "failselection";
            fixture.ServingGraphChecks(std::string(argv[2]) == "serving_padding",
                                       std::string(argv[2]) == "serving_ragged", std::string(argv[2]) == "serving_large",
                                       std::string(argv[2]) == "serving_pipeline" || failPipelineCompose || failPeerAccess);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "swa_ring_toggle") {
            const bool graph = argc <= 3 || std::string(argv[3]) != "eager";
            SetCudaEmbedding(true); SetCudaGraph(graph);
            Fixture fixture(ranks, true, true, true);
            fixture.RingGraphToggleChecks(graph);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "kv_pool") {
            Fixture fixture(ranks);
            fixture.CachePoolChecks();
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "kv_pool_churn") {
            SetCudaGraph(false);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.CachePoolChurnChecks();
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "swa_workspace") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            Fixture fixture(ranks, false, true, true, true);
            if (argc > 3 && std::string(argv[3]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.SwaPrefillWorkspaceChecks();
            return 0;
        }
        const std::string draftMode = argc > 2 ? argv[2] : "";
        if (draftMode == "draft_context_tp") {
            SetCudaEmbedding(true); SetCudaGraph(true);
            DraftFixture::RunContextTPChecks(ranks);
            return 0;
        }
        if (draftMode == "draft_tp" || draftMode == "draft_tp_auto" || draftMode == "draft_mlp_tp" ||
            draftMode == "draft_mlp_tp_mqa" || draftMode == "draft_mlp_tp_offset") {
            const bool offset = draftMode == "draft_mlp_tp_offset";
            if (offset && devices < 3) return 77;
            SetCudaEmbedding(true); SetCudaGraph(true);
            failGraphDevice = offset ? 0 : ranks - 1;
            failVerifyBegin = argc > 3 && std::string(argv[3]) == "failbegin";
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            DraftFixture::RunTPChecks(ranks, draftMode != "draft_tp" && draftMode != "draft_tp_auto",
                                     draftMode == "draft_mlp_tp_mqa", offset ? 2 : 0, draftMode == "draft_tp_auto");
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "draft_graph") {
            SetCudaEmbedding(true);
            failGraphDevice = 0;
            failVerifyBegin = argc > 3 && std::string(argv[3]) == "failbegin";
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            { DraftFixture fixture; fixture.Run(); }
            { DraftFixture fixture(true); fixture.Run(); }
            return 0;
        }
        if (argc > 2 && (std::string(argv[2]) == "batch_prefill" ||
                        std::string(argv[2]) == "batch_prefill_nosample")) {
            SetCudaEmbedding(true);
            Fixture fixture(ranks, true, true);
            fixture.PackedPrefillChecks(false, std::string(argv[2]) == "batch_prefill_nosample");
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "batch_prefill_long") {
            SetCudaEmbedding(true);
            Fixture fixture(ranks, false, true, true, true);
            fixture.PackedPrefillChecks(true);
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "batch") {
            bool graph = argc <= 3 || std::string(argv[3]) != "eager";
            SetCudaEmbedding(true); SetCudaGraph(graph);
            failGraphDevice = ranks - 1;
            failVerifyBegin = argc > 3 && std::string(argv[3]) == "failbegin";
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            Fixture fixture(ranks, true, true);
            fixture.BatchChecks(graph, argc <= 4 || std::string(argv[4]) != "separate");
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "verify_graph") {
            expectVerifyGraph = argc <= 3 || std::string(argv[3]) != "eager";
            SetCudaGraph(expectVerifyGraph);
            SetCudaEmbedding(true);
            failVerifyBegin = argc > 3 && std::string(argv[3]) == "failbegin";
            failVerifyInstantiate = argc > 3 && std::string(argv[3]) == "failinstantiate";
            Fixture fixture(ranks, true, true, argc > 5 && std::string(argv[5]) == "ring");
            if (argc > 4 && std::string(argv[4]) == "fp8") fixture.SetKVCacheDataType(FP8_E4M3);
            fixture.BeginVerificationPreparation();
            fixture.VerifyGraphBlocks();
            return 0;
        }
#endif
        if (argc > 2 && std::string(argv[2]) == "rollback") {
            SetCudaGraph(ranks > 1);
            Fixture fixture(ranks, true, ranks > 1);
            fixture.VerifyRollback();
            return 0;
        }
        if (argc > 2 && std::string(argv[2]) == "verify") {
            Fixture fixture(ranks, argc > 3 && std::string(argv[3]) == "packed");
            fixture.VerifyBlocks();
            return 0;
        }
        std::vector<std::vector<float>> reference;
        {
            Fixture serial(1);
            reference = serial.Run();
        }
        Fixture parallel(ranks);
        auto actual = parallel.Run();
        for (int t = 0; t < 4; ++t) {
            double err = 0, bb = 0, aa = 0, ab = 0, mx = 0;
            for (size_t i = 0; i < actual[t].size(); ++i) {
                double a = actual[t][i], b = reference[t][i];
                err += (a - b) * (a - b);
                mx = std::max(mx, std::abs(a - b));
                aa += a * a;
                bb += b * b;
                ab += a * b;
            }
            double relative = std::sqrt(err / bb), cos = ab / std::sqrt(aa * bb);
            std::cout << "step=" << t << " relative_rmse=" << relative << " cosine=" << cos
                      << " max_abs=" << mx << std::endl;
            if (!std::isfinite(relative) || relative > .02 || cos < .999)
                throw std::runtime_error("TP differs from serial logits");
        }
        std::cout << "MODEL SMOKE PASS" << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
