#include "models/qwen4_exp.h"
#include "../../src/models/qwen4_exp_tp.h"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace fastllm {
struct Qwen4MtpSamplingTestAccess {
    static void CheckPendingOutput(Qwen4ExpModel::ThreadTpState &tp, bool ownsRankZero) {
        Data key;
        auto &cache = tp.caches[&key];
        cache = std::make_unique<Qwen4ExpModel::ThreadTpState::RequestCache>();
        cache->ownsRankZero = ownsRankZero;
        cache->ranks.resize(tp.ranks.size());
        for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
            cache->ranks[rank].resize(1);
            const Data *localKey = rank == 0 && !ownsRankZero ? &key : &cache->ranks[rank].front().first;
            auto &mtp = tp.ranks[rank]->requestStates[localKey].mtpState;
            mtp = std::make_shared<Qwen4ExpModel::MtpRuntimeState>();
            mtp->proposals = {17};
            mtp->pendingOutputTokens = {0, 9};
        }
        cache->failed = true;
        const auto failed = tp.ReadMtpOutput(&key, true);
        if (failed.pendingToken >= 0 || failed.hasProposals)
            throw std::runtime_error("failed request published speculative output");
        cache->failed = false;
        const auto first = tp.ReadMtpOutput(&key, false);
        if (!first.hasProposals || first.pendingToken != 0 || tp.ReadMtpOutput(&key, true).pendingToken != 0 ||
            tp.ReadMtpOutput(&key, true).pendingToken != 9 || tp.ReadMtpOutput(&key, false).pendingToken >= 0)
            throw std::runtime_error("scheduler peek/pop changed the accepted token order");
        for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
            const Data *localKey = rank == 0 && !ownsRankZero ? &key : &cache->ranks[rank].front().first;
            if (!tp.ranks[rank]->requestStates.at(localKey).mtpState->pendingOutputTokens.empty())
                throw std::runtime_error("a TP rank failed to consume pending tokens");
        }
        tp.ReleaseCache(&key, cache);
        tp.caches.erase(&key);
    }

    static void Run() {
        constexpr int vocab = 769, drafts = 3, rows = drafts + 1;
        // Unequal shard widths. Exercise the last ID, the boundary on the
        // second rank, and the first ID, with no stochastic tolerance.
        const int split = qwen4_tp::VocabRange(vocab, 2, 1).first;
        const std::array<int, drafts> expected{vocab - 1, 0, split};
        Qwen4ExpModel parent;
        parent.threadTpState = std::make_unique<Qwen4ExpModel::ThreadTpState>();
        auto &tp = *parent.threadTpState;
        tp.devices = {0, 1};
        tp.vocabSize = vocab;
        tp.votes.resize(2);
        tp.shardLogits.resize(2);
        for (int rank = 0; rank < 2; ++rank) {
            tp.ranks.emplace_back(new Qwen4ExpModel);
            tp.ranks.back()->threadTpRank = rank;
            tp.ranks.back()->threadTpOwner = &tp;
        }
        tp.hybrid.Init(*tp.ranks.front(), tp.devices);
        tp.hybrid.workerCpus = tp.ranks.front()->HybridWorkerCpuSets(tp.devices);
        GenerationConfig config;
        config.top_k = 20;
        for (auto *model : {&parent, tp.ranks.front().get()}) {
            model->mtpWeightsStatus = 1;
            model->deviceMap = {{"cuda", 1}};
            config.tool_call_token_mask.reset();
            if (!model->MtpSupportsGenerationConfig(config))
                throw std::runtime_error("sampled native MTP rejected a supported request");
            config.tool_call_token_mask = std::make_shared<std::vector<uint32_t>>(1, 1u);
            if (model->MtpSupportsGenerationConfig(config))
                throw std::runtime_error("native MTP ignored a tool-token mask");
        }
        CheckPendingOutput(tp, false);
        CheckPendingOutput(tp, true);
        tp.RunRanks([&](int rank) {
            Qwen4ExpModel::MtpRuntimeState q;
            const auto range = qwen4_tp::VocabRange(vocab, 2, rank);
            const int width = range.second - range.first;
            auto shard = [&](const std::vector<int> &tokens) {
                std::vector<float> logits(tokens.size() * width, -1000.f);
                for (size_t r = 0; r < tokens.size(); ++r) {
                    if (tokens[r] >= range.first && tokens[r] < range.second)
                        logits[r * width + tokens[r] - range.first] = 0;
                }
                Data data(FLOAT32, {1, int(tokens.size()), width}, logits);
                data.ToDevice(CUDA, std::vector<int>{rank});
                return data;
            };
            // Two independent chains, on unequal vocabulary shards. Check the
            // exact saved q rows used for rejection sampling, not just the IDs.
            Qwen4ExpModel::MtpRuntimeState left, right;
            left.proposalTemperature = 0.5f;
            right.proposalTemperature = 2.0f;
            for (int step = 0; step < drafts; ++step) {
                const std::vector<int> wanted{expected[step], expected[(step + 1) % drafts]};
                auto logits = shard(wanted);
                if (tp.ranks[rank]->SampleThreadTpMtpBatch({&left, &right}, logits, nullptr) != wanted)
                    throw std::runtime_error("batched TP draft IDs diverged");
            }
            if (left.proposalCount != drafts || right.proposalCount != drafts)
                throw std::runtime_error("a TP rank lost sampled draft slots");
            if (rank == 0) {
                for (auto *state : {&left, &right}) {
                    std::vector<float> saved(drafts * vocab), lse(drafts);
                    std::vector<int> ids(drafts);
                    FastllmCudaCopyFromDeviceToHost(saved.data(), state->proposalLogits.cudaData,
                                                    saved.size() * sizeof(float));
                    FastllmCudaCopyFromDeviceToHost(lse.data(), state->proposalLogsumexp.cudaData,
                                                    lse.size() * sizeof(float));
                    FastllmCudaCopyFromDeviceToHost(ids.data(), state->sampledTokenIds.cudaData,
                                                    ids.size() * sizeof(int));
                    for (int step = 0; step < drafts; ++step) {
                        const int id = expected[(step + int(state == &right)) % drafts];
                        if (ids[step] != id || lse[step] != 0)
                            throw std::runtime_error("incorrect cached TP draft ID or normalization");
                        for (int v = 0; v < vocab; ++v)
                            if (saved[step * vocab + v] != (v == id ? 0.f : -1000.f / state->proposalTemperature))
                                throw std::runtime_error("cached TP proposal distribution differs from the shard");
                    }
                }
            }
            for (int id : expected) {
                auto logits = shard({id});
                if (tp.ranks[rank]->SampleMtpDraftLogits(q, logits, false, 0) != id)
                    throw std::runtime_error("TP ranks did not advance the same global proposal");
            }
            // Accept the first cross-shard proposal and reject the second.
            // The residual must come from the target on rank one.
            auto target = shard({expected[0], split + 1, expected[2], 7});
            tp.GatherLogits(rank, target);
            std::vector<int> output(rows);
            std::vector<unsigned char> flags(drafts);
            if (rank == 0) {
                q.sampleProposal = true;
                FastllmMtpProposalView view{static_cast<float*>(q.proposalLogits.cudaData),
                    static_cast<float*>(q.proposalLogsumexp.cudaData), static_cast<int*>(q.sampledTokenIds.cudaData)};
                std::unique_ptr<void, decltype(&FastllmCudaMtpDestroyVerifier)> plan(
                    FastllmCudaMtpCreateVerifier(), FastllmCudaMtpDestroyVerifier);
                float temperature[rows] = {1, 1, 1, 1}, topP[rows] = {.95f, .95f, .95f, .95f};
                int topK[rows] = {20, 20, 20, 20}, accepted = -1;
                for (int active : {1, 2, drafts}) {
                    q.proposals.assign(expected.begin(), expected.begin() + active);
                    std::vector<int> input{7};
                    input.insert(input.end(), q.proposals.begin(), q.proposals.end());
                    if (!q.MatchesSampledPrefix(input, active, vocab))
                        throw std::runtime_error("valid sampled prefix was rejected");
                    input.back() = 7;
                    if (q.MatchesSampledPrefix(input, active, vocab))
                        throw std::runtime_error("mismatched proposal ID was accepted");
                    if (!FastllmCudaMtpVerifierEnqueue(plan.get(), static_cast<float*>(tp.gatheredLogits.cudaData),
                        &view, temperature, topK, topP, 1, active, vocab, true) ||
                        !FastllmCudaMtpVerifierResolve(plan.get(), output.data(), &accepted) ||
                        accepted != 1 || output[0] != expected[0] || output[1] != split + 1)
                        throw std::runtime_error("wrong verification result for sampled prefix");
                }
                --q.proposalCount;
                if (q.MatchesSampledPrefix({7, expected[0], expected[1], expected[2]}, drafts, vocab))
                    throw std::runtime_error("uninitialized proposal row was accepted");
                flags.front() = 1;
            }
            tp.ShareVerification(rank, output, flags);
            if (output[0] != expected[0] || output[1] != split + 1 ||
                flags != std::vector<unsigned char>{1, 0, 0})
                throw std::runtime_error("ranks received different verification results");
        });
    }
};
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) return 77;
    try {
        fastllm::Qwen4MtpSamplingTestAccess::Run();
        std::puts("Qwen4 sampled TP MTP: PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
