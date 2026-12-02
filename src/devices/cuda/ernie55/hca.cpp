#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"
#include <cmath>

namespace fastllm::ernie55 {
static void KeepTail(Data &x, int count) {
    const int n = x.dims[1];
    if (count == n)
        return;
    if (!count) {
        x.FreeSpace();
        x.dims.clear();
        x.expansionDims.clear();
        return;
    }
    Data tail;
    Split(x, 1, n - count, n, tail);
    x.CopyFrom(tail);
}

void CudaLayerBackend::ProjectHca(Data &x, int layer, AttentionIO &io, bool compressHistory) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    const int n = x.dims[0], heads = 64 / size;
    Data qr;
    const bool merged = weights.count(p + "q_down_kv.weight");
    const int region = merged && compressHistory && ParallelDecodeBranches(n) ? FastllmCudaGraphBeginIndependentRegion() : 0;
    auto compress = [&] {
        const auto c = p + "core_attention.compressor.";
        ProjectPair(x, W(c + "linear_wkv.weight"), W(c + "linear_wgate.weight"), io.values, io.scores);
        io.values.Reshape({1, n, 512});
        io.scores.Reshape({1, n, 512});
    };
    if (region) {
        compress();
        FastllmCudaGraphMarkParallelFirstDone(region);
        FastllmCudaGraphMarkParallelSecondBegin(region);
    }
    if (merged) {
        auto &down = W(p + "q_down_kv.weight");
        ProjectSplit(x, down, down.dims[0] - 512, qr, io.kv);
        RMSNorm(qr, W(p + "q_layernorm.weight"), 1e-6f, qr);
        ProjectSplit(qr, W(p + "q_up_gate.weight"), heads * 512, io.q, io.gate);
    } else {
        Project(x, p + "linear_q_down_proj.weight", qr);
        RMSNorm(qr, W(p + "q_layernorm.weight"), 1e-6f, qr);
        Project(qr, p + "gate_proj.weight", io.gate);
        Project(qr, p + "linear_q_up_proj.weight", io.q);
        Project(x, p + "linear_kv_proj.weight", io.kv);
    }
    RMSNorm(io.kv, W(p + "kv_layernorm.weight"), 1e-6f, io.kv);
    io.q.Reshape({1, n, heads, 512});
    io.kv.Reshape({1, n, 512});
    if (!compressHistory) return; // Draft stages have window attention without a compressor.
    if (region) FastllmCudaGraphMarkParallelJoin(region);
    else compress();
}

static void RestoreHcaWindow(LayerCache &cache, int start) {
    if (cache.windowOrigin < 0) return;
    const int count = std::min(start, 127);
    const int first = (start - count - cache.windowOrigin) & 127;
    const int tailRows = std::min(count, 128 - first);
    Data tail;
    Split(cache.window, 1, first, first + tailRows, tail);
    if (tailRows < count) {
        Data head;
        Split(cache.window, 1, 0, count - tailRows, head);
        Cat(tail, head, 1, cache.window);
    } else {
        cache.window.CopyFrom(tail);
    }
    cache.windowOrigin = -1;
}

void CudaLayerBackend::AttendHca(int layer, int start, LayerCache &cache, AttentionIO &io) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    auto &q = io.q, &kv = io.kv, &values = io.values, &scores = io.scores;
    int n = kv.dims[1];
    const auto c = p + "core_attention.compressor.";
    ScaleQRatory(q, 1e-6f, 64, 160000.f, start, 65536, 16.f, 32, 1);
    DeepSeekV4RotaryQuant(kv, 64, 160000.f, start, 65536, 16.f, 32, 1, 448, 64);
    const int prev = start / 128, blocks = (start + n) / 128, tail = (start + n) % 128;
    // Aligned chunks already contain the complete input to the compressor.
    // Only an unfinished block needs request-owned storage after this forward.
    const bool aligned = !cache.provisional && start % 128 == 0 && n >= 128;
    if (!aligned) {
        Append(cache.values, values, 1);
        Append(cache.scores, scores, 1);
    }
    if (blocks > prev) {
        Data &raw = aligned ? values : cache.values;
        Data &rawScores = aligned ? scores : cache.scores;
        DeepSeekV4BuildCompressedKVFromRaw(raw, rawScores, W(c + "ape"), W(c + "norm.weight"),
                                           prev * 128, raw.dims[1], prev, blocks - prev, 128, 512, 64,
                                           160000.f, 16.f, 32, 1, 65536, false, true, cache.compressed);
        if (aligned && tail) {
            Split(values, 1, n - tail, n, cache.values);
            Split(scores, 1, n - tail, n, cache.scores);
        } else if (!aligned && !cache.provisional) {
            KeepTail(cache.values, tail);
            KeepTail(cache.scores, tail);
        }
    }
    RestoreHcaWindow(cache, start);
    const int prefix = cache.window.dims.empty() ? 0 : cache.window.dims[1];
    const bool longWindow = !cache.provisional && n >= 128;
    Data joined, combined;
    Data *window = &cache.window;
    if (longWindow) {
        window = &kv;
        if (prefix) {
            Cat(cache.window, kv, 1, joined);
            window = &joined;
        }
    } else {
        Append(cache.window, kv, 1);
    }
    if (recording) recording->Hca(layer, *window, cache.compressed, prefix);
    Data *all = window;
    if (blocks) {
        Cat(*window, cache.compressed, 1, combined);
        all = &combined;
    }
    AssertInFastLLM(FastllmCudaDeepSeekV4SparseAttentionPrefill(q, *all, W(p + "core_attention.attn_sink"), 128,
                                                                start, 128, 64, 160000.f, 65536, 16.f, 32, 1,
                                                                1.f / std::sqrt(512.f), io.heads, prefix),
                    "ERNIE HCA sparse attention rejected query or cache layout");
    if (longWindow) Split(kv, 1, n - 127, n, cache.window);
    else if (!cache.provisional) KeepTail(cache.window, std::min(start + n, 127));
}

void CudaLayerBackend::CommitDraft(std::array<Data,3> &features, int position, int count, std::array<Data,3> &kv) {
    Data first, combined, main, norm;
    Cat(features[0], features[1], -1, first);
    Cat(first, features[2], -1, combined);
    combined.Reshape({combined.dims[1], 3 * 4096});
    Data prefix;
    prefix.FakeFrom(combined, 0);
    prefix.Resize({count, 3 * 4096});
    Project(prefix, "model.mtp.feature_projection.weight", main);
    RMSNorm(main, W("model.mtp.feature_norm.weight"), 1e-6f, norm);
    for (int i = 0; i < 3; ++i) {
        const auto p = "model.layers." + std::to_string(43 + i) + ".self_attn.";
        Data raw, rows, window;
        Project(norm, p + "linear_kv_proj.weight", raw);
        RMSNorm(raw, W(p + "kv_layernorm.weight"), 1e-6f, rows);
        rows.Reshape({1, count, 512});
        DeepSeekV4RotaryQuant(rows, 64, 160000.f, position, 65536, 16.f, 32, 1, 448, 64);
        if (recording) {
            const int old = kv[i].dims.empty() ? 0 : kv[i].dims[1];
            if (old) Cat(kv[i], rows, 1, window);
            Data &all = old ? window : rows;
            recording->Draft(i, all, position - old);
            Split(all, 1, std::max(0, old + count - 128), old + count, kv[i]);
        } else if (count == 128 || kv[i].dims.empty()) kv[i].CopyFrom(rows);
        else {
            Cat(kv[i], rows, 1, window);
            Split(window, 1, std::max(0, window.dims[1] - 128), window.dims[1], kv[i]);
        }
    }
}

void CudaLayerBackend::DraftWindowAttention(Data &x, int layer, int start, Data &history, Data &out) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    Data all;
    AttentionIO io;
    ProjectHca(x, layer, io, false);
    ScaleQRatory(io.q, 1e-6f, 64, 160000.f, start, 65536, 16.f, 32, 1);
    DeepSeekV4RotaryQuant(io.kv, 64, 160000.f, start, 65536, 16.f, 32, 1, 448, 64);
    Cat(history, io.kv, 1, all);
    AssertInFastLLM(FastllmCudaDeepSeekV4SparseAttentionPrefill(io.q, all, W(p + "core_attention.attn_sink"),
                        128, start, 0, 64, 160000.f, 65536, 16.f, 32, 1, 1.f / std::sqrt(512.f),
                        io.heads, history.dims[1], true), "ERNIE DSpark attention failed");
    FinishAttention(layer, AttentionKind::Hca, io, out);
}

void CudaLayerBackend::GraphHca(GraphAttentionBuffers &g, int layer, bool sparse, int batch) {
    const auto *step = static_cast<const GraphStep *>(g.step.cudaData);
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.core_attention.";
    auto &io = g.hca;
    if (batch == 1) {
        AssertInFastLLM(FastllmCudaDeepSeekV4ScaleQRotaryGraph(io.q, 64, 160000.f, &step->position, 65536, 16.f,
                                                               32, 1, 1e-6f) &&
                            FastllmCudaDeepSeekV4RotaryQuantGraph(io.kv, 64, 160000.f, &step->position, 65536,
                                                                  16.f, 32, 1, 448, 64, 1),
                        "ERNIE graph HCA RoPE failed");
    } else {
        BatchHcaRope(step, io.q, io.kv);
    }
    GraphUpdateHca(step, layer, io.kv, io.values, io.scores, W(p + "compressor.ape"),
                   W(p + "compressor.norm.weight"));
    const bool shortSingle = batch == 1 && !sparse;
    GraphHcaDecode(step, layer, shortSingle ? std::min(16, g.hcaBlocks) : g.hcaBlocks, io.q,
                   W(p + "attn_sink"), g.attentionScores, io.heads, shortSingle);
}

// During verification HCA keeps its bounded raw prefix and every candidate.
// DSA and the compressed blocks are append-only, so rolling them back changes
// only their logical length. Never copy the request's long DSA history.
void FinishVerification(LayerCache &c, AttentionKind kind, int start, int count) {
    const int end = start + count;
    auto trim = [](Data &x, int rows) {
        if (x.dims.empty() || x.dims[1] == rows) return;
        if (rows == 0) { KeepTail(x, 0); return; }
        auto shape = x.dims;
        AssertInFastLLM(rows > 0 && rows <= shape[1], "ERNIE speculative cache length");
        shape[1] = rows;
        x.Resize(shape);
    };
    if (kind == AttentionKind::Hca) {
        trim(c.window, std::min(start, 127) + count);
        KeepTail(c.window, std::min(end, 127));
        for (Data *raw : {&c.values, &c.scores}) {
            trim(*raw, start % 128 + count);
            KeepTail(*raw, end % 128);
        }
        trim(c.compressed, end / 128);
    } else {
        for (Data *x : {&c.key, &c.value, &c.latent, &c.rope, &c.index}) trim(*x, end);
    }
    c.provisional = false;
}
} // namespace fastllm::ernie55
