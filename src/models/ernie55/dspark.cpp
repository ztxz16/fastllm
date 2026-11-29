#include "runtime.h"
#include "utils/utils.h"
#include <cmath>
#include <cstring>

namespace fastllm::ernie55 {
namespace {
void Allocate(Data &data, int device, const std::vector<int> &shape) {
    data.ToDevice(CUDA, {device}, false);
    data.Resize(shape);
    data.Allocate(false);
}

void GreedyRows(Data &scores, int rows, int vocab, int *tokens) {
    Data candidates(INT32);
    Allocate(candidates, scores.dataDeviceIds.at(0), {rows, 2});
    AssertInFastLLM(FastllmCudaGreedySamplingPackedCandidateWithIdOffset(
                        static_cast<float *>(scores.cudaData), candidates.cudaData, rows, vocab, 0),
                    "ERNIE DSpark argmax failed");
    std::vector<int> host(2 * rows);
    FastllmCudaSyncCurrentThreadStream();
    FastllmCudaCopyFromDeviceToHost(host.data(), candidates.cudaData, host.size() * sizeof(int));
    for (int i = 0; i < rows; ++i) tokens[i] = host[2 * i];
}
}

void EmbedTokens(const Data &embedding, const std::vector<int> &tokens, int device, Data &hidden) {
    const int rows = tokens.size(), width = embedding.dims[1];
    Data host(BFLOAT16, {1, rows, 1, width}), uploaded(BFLOAT16);
    host.Allocate(false);
    for (int i = 0; i < rows; ++i) {
        AssertInFastLLM(tokens[i] >= 0 && tokens[i] < embedding.dims[0], "ERNIE draft token out of vocabulary");
        std::memcpy(host.cpuData + size_t(i) * width * 2, embedding.cpuData + size_t(tokens[i]) * width * 2,
                    width * 2);
    }
    Allocate(uploaded, device, host.dims);
    FastllmCudaCopyFromHostToDevice(uploaded.cudaData, host.cpuData, host.GetBytes());
    Repeat(uploaded, 2, 4, hidden);
}

void Rank::Draft(Data &hidden, int start, std::array<Data,3> &kv, Data &logits, Data *contraction) {
    Data *res = &hidden;
    Data next;
    for (int i = 0; i < 3; ++i) {
        const int layer = 43 + i;
        Data x, post, comb, y;
        HcPreNorm(*res, layer, HcBranch::Attention, x, post, comb);
        DraftWindowAttention(x, layer, start, kv[i], y);
        FinishLayer(*res, post, comb, y, layer, FeedForwardKind::Moe, next);
        res = &next;
    }
    Head(*res, logits, true, true, contraction);
}

std::vector<int> Speculate(const RunRanks &run, const Data &embedding, const DecoderLayers &decoderLayers,
                           Request &req, int anchor, int noise, int block, int limit, float confidence, const GenerationConfig &cfg) {
    const int vocab = embedding.dims[0], start = req.length;
    std::vector<int> input(block, noise), verify(limit + 1, anchor), sampled(limit + 1);
    input[0] = anchor;
    Data q(FLOAT32);
    int accepted = 0;
    const bool greedy = cfg.top_k <= 1 || cfg.temperature <= 0;
    const float temperature = greedy ? 1.f : cfg.temperature;
    run([&](Rank &r) {
        Data hidden, base, contracted, full(FLOAT32);
        EmbedTokens(embedding, input, r.device, hidden);
        r.Draft(hidden, start, req.draftKV[r.id], base, confidence > 0 && r.id == 0 ? &contracted : nullptr);
        r.GatherLogits(base, block, full);
        if (r.id == 0) {
            if (!greedy) Allocate(q, r.device, {limit, vocab});
            Data &w1 = r.W("model.mtp.markov_head.markov_w1.weight");
            for (int i = 0; i < limit; ++i) {
                Data latent, bias, scores, row;
                latent.FakeFrom(w1, size_t(verify[i]) * 256 * 2);
                latent.Resize({1, 256});
                if (i && confidence > 0) {
                    Data h, features, score;
                    h.FakeFrom(contracted, size_t(i) * 4096 * 2);
                    h.Resize({1, 4096});
                    Cat(h, latent, -1, features);
                    ToDataType(features, FLOAT32);
                    r.Project(features, "model.mtp.confidence_head.projection.weight", score);
                    float raw;
                    FastllmCudaSyncCurrentThreadStream();
                    FastllmCudaCopyFromDeviceToHost(&raw, score.cudaData, sizeof(raw));
                    if (1.f / (1.f + std::exp(-raw)) < confidence) {
                        limit = i;
                        break;
                    }
                }
                r.Project(latent, "model.mtp.markov_head.markov_w2.weight", bias);
                ToDataType(bias, scores, FLOAT32);
                row.FakeFrom(full, size_t(i) * vocab * sizeof(float));
                row.Resize({1, vocab});
                AddTo(scores, row);
                if (greedy) {
                    GreedyRows(scores, 1, vocab, &verify[i + 1]);
                    continue;
                }
                const int k = vocab;
                const float p = 1.f;
                AssertInFastLLM(FastllmCudaMtpSampleDraft(static_cast<float *>(scores.cudaData),
                                    static_cast<float *>(q.cudaData) + size_t(i) * vocab,
                                    &temperature, &k, &p, &verify[i + 1], 1, vocab),
                                "ERNIE Markov proposal sampling failed");
            }
        }
        FastllmCudaSyncCurrentThreadStream();
    });
    verify.resize(limit + 1);
    std::vector<std::array<Data,3>> features(req.ranks.size());
    run([&](Rank &r) {
        Data hidden, local, full(FLOAT32);
        EmbedTokens(embedding, verify, r.device, hidden);
        r.Decode(hidden, start, decoderLayers, req.ranks[r.id].MutableLayers(), local, &features[r.id], true);
        r.GatherLogits(local, verify.size(), full);
        if (r.id == 0 && greedy) {
            GreedyRows(full, limit + 1, vocab, sampled.data());
            while (accepted < limit && sampled[accepted] == verify[accepted + 1]) ++accepted;
        } else if (r.id == 0) {
            std::vector<float> temperatures(limit + 1, temperature), topPs(limit + 1, cfg.top_p);
            std::vector<int> topKs(limit + 1, cfg.top_k);
            AssertInFastLLM(FastllmCudaMtpRejectionSamplingTopKFirst(static_cast<float *>(full.cudaData),
                                static_cast<float *>(q.cudaData), temperatures.data(), topKs.data(), topPs.data(),
                                verify.data() + 1, sampled.data(), &accepted, 1, limit, vocab),
                            "ERNIE target rejection sampling failed");
        }
        FastllmCudaSyncCurrentThreadStream();
    });
    const int committed = accepted + 1;
    run([&](Rank &r) {
        auto &layers = req.ranks[r.id].MutableLayers();
        for (int l = 0; l < int(decoderLayers.size()); ++l)
            FinishVerification(layers[l], decoderLayers[l].attention, start, committed);
        r.CommitDraft(features[r.id], start, committed, req.draftKV[r.id]);
        FastllmCudaSyncCurrentThreadStream();
    });
    req.rounds++;
    req.proposed += limit;
    req.accepted += accepted;
    std::vector<int> output(verify.begin() + 1, verify.begin() + committed);
    output.push_back(sampled[accepted]);
    return output;
}
} // namespace fastllm::ernie55
