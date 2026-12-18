#pragma once

#include "storage.cuh"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include <algorithm>

namespace fastllm::mistral5 {

// One descriptor per request, in the same order as the active lanes.
// A null array retains the greedy graph path.
struct Sampling {
    float temperature;
    int topK;
    float topP;
};

struct SamplingRows {
    float t[16]{}, p[16]{};
    int k[16]{};

    SamplingRows(const Sampling *params, int batch, int width) {
        for (int j = 0; j < batch; ++j) {
            auto cfg = params[j];
            require(cfg.temperature >= 0 && cfg.temperature <= 100 &&
                    cfg.topK >= 0 && cfg.topK <= Vocab && cfg.topP > 0 && cfg.topP <= 1,
                    "invalid sampling parameters");
            for (int i = j * width; i < (j + 1) * width; ++i) {
                // Mixed batches can include a deterministic target alongside
                // stochastic targets. The proposal remains a true draw from q.
                t[i] = cfg.temperature > 0 ? std::max(cfg.temperature, 1.e-6f) : 1.f;
                k[i] = cfg.temperature == 0 ? 1 : (cfg.topK ? cfg.topK : Vocab);
                p[i] = cfg.topP;
            }
        }
    }
};

struct Sampler {
    // Qwen4's sampling primitives run on cudaStreamPerThread. Join that
    // stream with the Nano session on every use, including worker changes.
    cudaEvent_t fence = nullptr;
    float *q = nullptr, *lse = nullptr;
    int *ids = nullptr;
    SamplingRows *device = nullptr;
    void *plans[17]{};
    int peak = 0;

    Sampler() = default;
    Sampler(const Sampler &) = delete;
    ~Sampler() {
        if (fence) cudaEventDestroy(fence);
        for (auto plan : plans) if (plan) FastllmCudaMtpDestroyTargetDistribution(plan);
    }

    void init(Storage &gpu, int depth, int batch) {
        const int rows = depth * std::min(4, batch);
        q = gpu.make<float>(rows * Vocab);
        lse = gpu.make<float>(rows);
        ids = gpu.make<int>(rows);
        device = gpu.make<SamplingRows>(1);
        peak = (depth + 1) * std::min(4, batch);
        check(cudaEventCreateWithFlags(&fence, cudaEventDisableTiming));
    }

    void order(cudaStream_t from, cudaStream_t to) {
        check(cudaEventRecord(fence, from));
        check(cudaStreamWaitEvent(to, fence));
    }

    // Reuse the Qwen4 full softmax sampler. Save actual q logits and their
    // log normalizers request-major, even if a later draft is discarded.
    void propose(float *logits, int *tokens, float *peaks, const Sampling *params,
                 int step, int depth, int batch, cudaStream_t s) {
        SamplingRows config(params, batch, 1);
        FastllmMtpDraftOutput outputs[4]{};
        for (int j = 0; j < batch; ++j) {
            int r = j * depth + step;
            outputs[j] = {q + r * Vocab, lse + r, tokens + j, nullptr, peaks ? peaks + j : nullptr};
        }
        order(s, cudaStreamPerThread);
        require(FastllmCudaMtpSampleDraftLogitsBatch(logits, outputs, config.t, nullptr, batch, Vocab),
                "MTP proposal sampling failed");
        order(cudaStreamPerThread, s);
    }

    void *plan(int n) {
        // All shapes execute serially. Share the two largest probability
        // planes across adaptive widths and changing sets of requests.
        if (!plans[peak]) plans[peak] = FastllmCudaMtpCreateTargetDistribution(peak, Vocab);
        require(plans[peak], "MTP target workspace allocation failed");
        if (!plans[n]) plans[n] = FastllmCudaMtpCreateGraphDistribution(n, Vocab, plans[peak]);
        require(plans[n], "MTP target shape allocation failed");
        return plans[n];
    }

    void verify(float *logits, int *out, int *accepted, const Sampling *params,
                int batch, int width, int depth, cudaStream_t s) {
        const int rows = batch * (width + 1);
        SamplingRows config(params, batch, width + 1);
        FastllmMtpProposalView proposals[4]{};
        for (int j = 0; j < batch; ++j)
            proposals[j] = {q + j * depth * Vocab, lse + j * depth, ids + j * depth};
        order(s, cudaStreamPerThread);
        float *p = nullptr;
        void *workspace = plan(rows);
        // Match ordinary Nano sampling: filter top-k before applying top-p.
        // The generic Qwen4 dense verifier uses a different filter order.
        if (std::all_of(config.k, config.k + rows, [](int k) { return k == Vocab; })) {
            bool changed;
            require(FastllmCudaMtpPrepareTargetDistribution(workspace, config.t, config.k, config.p, &changed) &&
                    FastllmCudaMtpNormalizeTargetDistribution(workspace, logits, &p),
                    "MTP target softmax failed");
        } else {
            check(cudaMemcpyAsync(device, &config, sizeof(config), cudaMemcpyHostToDevice, cudaStreamPerThread));
            require(FastllmCudaMtpGraphDistribution(workspace, logits, device->t, device->k, device->p, &p),
                    "MTP target filtering failed");
        }
        // Draw the first correction from max(p-q,0) or the bonus from p.
        require(FastllmCudaMtpRejectionFromProbsBatch(p, proposals, out, accepted, batch, width, Vocab),
                "MTP rejection sampling failed");
        for (int j = 0; j < batch; ++j)
            require(accepted[j] >= 0 && accepted[j] <= width, "invalid MTP acceptance length");
    }

    static void draw(float *logits, const Sampling *params, int n, int *out, cudaStream_t s) {
        SamplingRows rows(params, n, 1);
        check(cudaStreamSynchronize(s));
        require(FastllmCudaTopKFirstSampling(logits, rows.t, rows.k, rows.p, out, n, Vocab),
                "target sampling failed");
        for (int j = 0; j < n; ++j) require(out[j] >= 0 && out[j] < Vocab, "invalid sample");
    }
};

} // namespace fastllm::mistral5
