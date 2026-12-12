// Unit test for P0-1 (Dense MTP Verifier topKFirst=true + CUDA graph rebind + reuse)
// and P2-4 (exact top-k ascending ID + top-p boundary tie retention matching LLMSampling & FilterTopP).
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "utils/dflash_sampling.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm;

static void Require(bool ok, const char *msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// Reference distribution matching LLMSampling + LLMSamplingSortedCandidates (top-k first, ascending ID ties,
// then top-p with boundary tie retention — identical to FilterTopP and GPU TopPRenormProb).
static std::vector<float> ReferenceTopKFirstDistribution(
        const float *logits, int vocab, float temperature, int topK, float topP) {
    int k = (topK <= 0) ? vocab : std::min(vocab, topK);
    std::vector<std::pair<float, int>> items(vocab);
    const float invT = 1.0f / temperature;
    for (int i = 0; i < vocab; ++i) {
        items[i] = {logits[i] * invT, i};
    }
    auto better = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    std::partial_sort(items.begin(), items.begin() + k, items.end(), better);

    std::vector<float> keptProbs(k);
    const int keep = dflash::FilterTopP(k, topP, [&](int i) { return items[i].first; }, keptProbs.data());
    std::vector<float> dense(vocab, 0.0f);
    for (int i = 0; i < keep; ++i) {
        dense[items[i].second] = keptProbs[i];
    }
    return dense;
}

static void CheckCase(const char *name, const std::vector<float> &hLogits, int rows, int vocab,
                      const std::vector<float> &temps, const std::vector<int> &topKs,
                      const std::vector<float> &topPs, void *reuseDist, void **outDist,
                      bool testGraphRebind) {
    float *dLogits = nullptr;
    float *dLogits2 = nullptr;
    const size_t bytes = size_t(rows) * vocab * sizeof(float);
    Require(cudaMalloc(&dLogits, bytes) == cudaSuccess, "cudaMalloc dLogits failed");
    Require(cudaMemcpy(dLogits, hLogits.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D logits failed");

    void *dist = FastllmCudaMtpCreateGraphDistribution(rows, vocab, reuseDist);
    Require(dist != nullptr, "FastllmCudaMtpCreateGraphDistribution returned null");
    bool changed = false;
    Require(FastllmCudaMtpPrepareTargetDistribution(dist, temps.data(), topKs.data(), topPs.data(), &changed),
            "PrepareTargetDistribution failed");

    float *dProbs = nullptr;
    Require(FastllmCudaMtpNormalizeTargetDistribution(dist, dLogits, &dProbs),
            "NormalizeTargetDistribution failed");
    Require(dProbs != nullptr, "dProbs null");
    Require(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "sync failed");

    std::vector<float> hProbs(size_t(rows) * vocab);
    Require(cudaMemcpy(hProbs.data(), dProbs, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H probs failed");

    float maxAbsDiff = 0.0f;
    for (int r = 0; r < rows; ++r) {
        auto ref = ReferenceTopKFirstDistribution(
            hLogits.data() + size_t(r) * vocab, vocab, temps[r], topKs[r], topPs[r]);
        double sumGpu = 0.0, sumRef = 0.0;
        for (int v = 0; v < vocab; ++v) {
            const float g = hProbs[size_t(r) * vocab + v];
            const float e = ref[v];
            sumGpu += g;
            sumRef += e;
            const float diff = std::fabs(g - e);
            if (diff > maxAbsDiff) maxAbsDiff = diff;
        }
        if (std::fabs(sumGpu - 1.0) > 1e-4) {
            std::fprintf(stderr, "FAIL [%s] row=%d sumGpu=%.7f sumRef=%.7f\n", name, r, sumGpu, sumRef);
            std::exit(1);
        }
    }
    std::printf("[PASS] %-38s rows=%d vocab=%6d maxAbsDiff=%.3e\n", name, rows, vocab, maxAbsDiff);
    if (maxAbsDiff >= 1e-6f) {
        std::fprintf(stderr, "FAIL [%s] maxAbsDiff=%.3e >= 1e-6\n", name, maxAbsDiff);
        std::exit(1);
    }

    // Verify CUDA Graph capture + FastllmCudaMtpRebindTargetDistribution with a second logits buffer!
    if (testGraphRebind) {
        std::vector<float> hLogits2(hLogits.size());
        for (size_t i = 0; i < hLogits.size(); ++i) {
            hLogits2[i] = hLogits[hLogits.size() - 1 - i] * 0.85f + 0.123f;
        }
        Require(cudaMalloc(&dLogits2, bytes) == cudaSuccess, "cudaMalloc dLogits2 failed");
        Require(cudaMemcpy(dLogits2, hLogits2.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D logits2 failed");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        Require(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "BeginCapture failed");
        float *dGraphProbs = nullptr;
        Require(FastllmCudaMtpNormalizeTargetDistribution(dist, dLogits, &dGraphProbs), "Graph capture Normalize failed");
        Require(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess, "EndCapture failed");
        Require(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "GraphInstantiate failed");

        // Rebind to dLogits2 — must rebind ScaleTopKFirstLogits[Vec4] WITHOUT overwriting bufferB on Softmax!
        Require(FastllmCudaMtpRebindTargetDistribution(graph, exec, dLogits2), "RebindTargetDistribution failed");
        Require(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess, "GraphLaunch failed");
        Require(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "Graph sync failed");

        std::vector<float> hProbs2(size_t(rows) * vocab);
        Require(cudaMemcpy(hProbs2.data(), dGraphProbs, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H probs2 failed");
        float maxRebindDiff = 0.0f;
        for (int r = 0; r < rows; ++r) {
            auto ref = ReferenceTopKFirstDistribution(
                hLogits2.data() + size_t(r) * vocab, vocab, temps[r], topKs[r], topPs[r]);
            for (int v = 0; v < vocab; ++v) {
                const float diff = std::fabs(hProbs2[size_t(r) * vocab + v] - ref[v]);
                if (diff > maxRebindDiff) maxRebindDiff = diff;
            }
        }
        std::printf("[PASS] %-38s (Graph Rebind) maxAbsDiff=%.3e\n", name, maxRebindDiff);
        if (maxRebindDiff >= 1e-6f) {
            std::fprintf(stderr, "FAIL [%s Graph Rebind] maxAbsDiff=%.3e >= 1e-6\n", name, maxRebindDiff);
            std::exit(1);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(dLogits2);
    }

    cudaFree(dLogits);
    if (outDist) {
        *outDist = dist;
    } else {
        FastllmCudaMtpDestroyTargetDistribution(dist);
    }
}

int main() {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    Require(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) failed");

    std::mt19937 rng(20261212);
    std::normal_distribution<float> distN(0.0f, 1.2f);

    // Case 1: Large vocab (248320 = Qwen4 vocab), T=0.6, top_k=20, top_p=0.95 (heavy tail that exposes p-first vs k-first!)
    // With 248320 tokens ~ N(0, 1.2) and T=0.6, the tail outside top-20 holds massive probability mass;
    // p-first vs k-first differs by > 1e-1, whereas k-first vs reference must match within < 1e-6!
    {
        const int rows = 4, vocab = 248320;
        std::vector<float> logits(size_t(rows) * vocab);
        for (float &x : logits) x = distN(rng);
        // Make top-20 clearly structured with a couple moderately strong tokens + flat tail
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < 25; ++j) {
                logits[size_t(r) * vocab + (r * 37 + j * 97) % vocab] = 6.0f - j * 0.18f;
            }
        }
        void *primaryDist = nullptr;
        CheckCase("Qwen4_248320_T0.6_k20_p0.95", logits, rows, vocab,
                  {0.6f, 0.8f, 1.0f, 1.2f}, {20, 20, 20, 20}, {0.95f, 0.95f, 0.95f, 0.80f},
                  nullptr, &primaryDist, true);

        // Case 2: Reuse workspace path (`reuse != nullptr`) must also enforce topKFirst=true!
        CheckCase("Qwen4_248320_ReuseWorkspace_k20_p0.95", logits, rows, vocab,
                  {0.7f, 0.7f, 0.7f, 0.7f}, {20, 10, 50, 20}, {0.90f, 0.95f, 0.85f, 0.95f},
                  primaryDist, nullptr, true);

        // Case 3: Boundary top_k=1, top_p=1.0 on large vocab (including exact ties at argmax!)
        for (int r = 0; r < rows; ++r) {
            logits[size_t(r) * vocab + 100] = 12.5f;
            logits[size_t(r) * vocab + 5000] = 12.5f; // tie: lower token ID (100) must win!
        }
        CheckCase("Qwen4_248320_Boundary_k1_p1.0_Ties", logits, rows, vocab,
                  {1.0f, 0.5f, 1.5f, 0.2f}, {1, 1, 1, 1}, {1.0f, 1.0f, 1.0f, 1.0f},
                  primaryDist, nullptr, true);

        // Case 4: Exact ties at top-k boundary (k=5) AND top-p boundary
        {
            const int rows4 = 2, vocab4 = 1024;
            std::vector<float> l4(rows4 * vocab4, -20.0f);
            // Row 0: 8 tokens tied at score 2.0 -> top_k=5 keeps exact 5 lowest IDs (0..4), top_p=0.55 -> keeps all 5 (equal prob 0.2)!
            for (int i = 0; i < 8; ++i) l4[i] = 2.0f;
            // Row 1: 1 high token + 4 tied tokens at top-p boundary
            l4[vocab4 + 10] = std::log(0.6f);
            l4[vocab4 + 20] = std::log(0.2f);
            l4[vocab4 + 30] = std::log(0.2f);
            l4[vocab4 + 40] = -10.0f;
            CheckCase("SmallVocab_1024_TopK_TopP_Ties", l4, rows4, vocab4,
                      {1.0f, 1.0f}, {5, 3}, {0.55f, 0.70f},
                      nullptr, nullptr, true);
        }

        FastllmCudaMtpDestroyTargetDistribution(primaryDist);
    }

    // Also verify P0-2 CPU repeat_penalty deduplication directly on LLMSampling + SpeculativeDistribution
    {
        Data logits(DataType::FLOAT32, {1, 4});
        logits.Allocate();
        float *p = reinterpret_cast<float *>(logits.cpuData);
        p[0] = 4.0f; p[1] = 3.0f; p[2] = 2.0f; p[3] = 1.0f;
        GenerationConfig cfg;
        cfg.do_sample = true;
        cfg.temperature = 1.0f;
        cfg.top_k = 1;
        cfg.top_p = 1.0f;
        cfg.last_n = 64;
        cfg.repeat_penalty = 2.0f;
        LastTokensUnit hist(64);
        // Push token 0 five times! With old multiset bug, 4.0 / 2^5 = 0.125 < 3.0 -> token 1 won.
        // With HF deduplicated repeat_penalty, 4.0 / 2.0 = 2.0 < 3.0; let's set p[0]=5.0, p[1]=2.0:
        // Deduplicated: 5.0/2.0 = 2.5 > 2.0 -> token 0 MUST win! Multiset bug: 5.0/32 = 0.156 -> token 1 would win!
        p[0] = 5.0f; p[1] = 2.0f; p[2] = 1.0f; p[3] = 0.0f;
        for (int i = 0; i < 5; ++i) hist.Push(0);
        int chosen = LLMSampling(logits, 0, cfg, hist);
        Require(chosen == 0, "P0-2 repeat_penalty deduplication failed: multiset penalty^k applied!");
        std::printf("[PASS] P0-2_LLMSampling_RepeatPenalty_Dedup (chosen=%d, expected=0)\n", chosen);
    }

    std::printf("ALL P0-1 & P0-2/P2-4 CUDA+CPU UNIT TESTS PASSED!\n");
    return 0;
}
