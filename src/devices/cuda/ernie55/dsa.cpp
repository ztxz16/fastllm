#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"

namespace fastllm::ernie55 {
void CudaLayerBackend::ProjectDsa(Data &x, int layer, bool indexQueries, AttentionIO &io, bool absorbed) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    const int n = x.dims[0], heads = 64 / size;
    Data qr;
    Data a, expanded, key;
    Data &latent = io.latent;
    Project(x, p + "q_a_proj.weight", qr);
    RMSNorm(qr, W(p + "q_a_layernorm.weight"), 1e-6f, qr);
    Project(qr, p + "q_b_proj.weight", io.q);
    Project(qr, p + "gate_proj.weight", io.gate);
    io.q.Reshape({n, heads, 256});
    Project(x, p + "kv_a_proj_with_mqa.weight", a);
    Split(a, 1, 0, 512, latent);
    Split(a, 1, 512, 576, io.pe);
    RMSNorm(latent, W(p + "kv_a_layernorm.weight"), 1e-6f, latent);
    if (!absorbed) {
        Project(latent, p + "kv_b_proj.weight", expanded);
        expanded.Reshape({n, heads, 448});
        Split(expanded, 2, 0, 192, io.kv);
        Split(expanded, 2, 192, 448, io.values);
    }
    io.pe.Reshape({n, 1, 64});
    const auto idx = p + "core_attention.indexer.";
    Project(x, idx + "wk.weight", key);
    ToDataType(key, FLOAT32);
    AssertInFastLLM(
        FastllmCudaLayerNormWithEpsilon(key, W(idx + "k_norm.weight"), W(idx + "k_norm.bias"), key, 1e-6f),
        "ERNIE DSA index key normalization failed");
    ToDataType(key, io.index, BFLOAT16);
    io.index.Reshape({n, 1, 128});
    if (indexQueries) {
        Project(qr, idx + "wq_b.weight", io.iq);
        io.iq.Reshape({n, 64, 128});
        Data weights;
        Project(x, idx + "weights_proj.weight", weights);
        ToDataType(weights, io.iw, FLOAT32);
    }
}

static void SelectDsaHistory(const Data &iq, const Data &iw, const Data &index, int first, int count,
                          int position, Data &top) {
    constexpr int topK = 2048, window = 128;
    const int end = position + count;
    Data qIndex, kIndex, headWeights, scores;
    qIndex.FakeFrom(iq, size_t(first) * 64 * 128 * 2);
    qIndex.Resize({1, count, 64, 128});
    headWeights.FakeFrom(iw, size_t(first) * 64 * sizeof(float));
    headWeights.Resize({1, count, 64});
    kIndex.FakeFrom(index, 0);
    kIndex.Resize({1, end - window, 128});
    AssertInFastLLM(
        FastllmCudaDeepSeekV41IndexerScore(qIndex, headWeights, kIndex, 1, position - window, scores) &&
            FastllmCudaDeepSeekV41IndexerTopK(scores, nullptr, topK, 1, position - window, 1, top),
        "ERNIE DSA history selection failed");
}

// A query's indexer work grows with its visible prefix. Place the rank
// boundaries on 64-row score tiles, using the sum of those prefix lengths.
static std::vector<int> IndexRowOffsets(int rows, int position, int ranks) {
    std::vector<int> offsets(ranks + 1);
    const double prefix = position - 128 + .5;
    for (int r = 1; r < ranks; ++r) {
        const double area = double(rows) * (2 * prefix + rows) * r / ranks;
        offsets[r] = int(std::lround((std::sqrt(prefix * prefix + area) - prefix) / 64)) * 64;
    }
    offsets.back() = rows;
    return offsets;
}

static void SelectPrefillHistory(CudaLayerBackend &rank, const Data &iq, const Data &iw, const Data &index,
                                 int first, int position, int rows, Data &selected) {
    constexpr int topK = 2048, window = 128;
    const int history = position + rows - window, words = (history + 31) / 32;
    // Beyond 64k a bitmap is larger than the list of historical IDs. Keep the
    // local selector for those prefixes and for shards too small to fill the GPU.
    const bool shard = rank.size > 1 && rows >= rank.size * 128 && words < topK;
    const int owner = shard ? FastllmNcclDeviceRank(rank.device) : 0;
    AssertInFastLLM(!shard || (owner >= 0 && owner < rank.size), "ERNIE DSA index communicator rank missing");
    auto offsets = IndexRowOffsets(rows, position, shard ? rank.size : 1);
    const int begin = offsets[owner], end = offsets[owner + 1];
    Data mask;
    auto allocate = [&](Data &out, int width) {
        out.dataType = INT32;
        out.UpdateUnitSize();
        out.Resize({rows, width});
        out.ToDevice(CUDA, {rank.device}, false);
        out.Allocate(false);
    };
    allocate(selected, topK + window);
    if (shard) allocate(mask, words);
    const int scoreRows = std::clamp((8 * 1024 * 1024 / history / 64) * 64, 128, 1024);
    for (int r = begin; r < end; r += scoreRows) {
        Data top;
        SelectDsaHistory(iq, iw, index, first + r, std::min(scoreRows, end - r), position + r, top);
        if (shard) {
            PackDsaMask(top, mask, r);
        } else {
            Data ids;
            ids.FakeFrom(selected, size_t(r) * (topK + window) * sizeof(int));
            MergeWindow(top, position + r, window, ids);
        }
    }
    if (shard) {
        std::vector<int> counts(rank.size);
        for (int r = 0; r < rank.size; ++r) counts[r] = (offsets[r + 1] - offsets[r]) * words;
        AssertInFastLLM(FastllmNcclAllGatherVInplace(mask.cudaData, counts, INT32, rank.device),
                        "ERNIE DSA index all-gather failed");
        ExpandDsaMask(mask, selected, position);
    }
}

void CudaLayerBackend::AttendDsa(int layer, int start, LayerCache &cache, AttentionIO &io) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    ExpandDsaHistory(layer, cache);
    auto &q = io.q, &pe = io.pe, &iq = io.iq, &iw = io.iw, &o = io.heads;
    const int n = pe.dims[0], heads = 64 / size;
    q.Reshape({n, heads, 256});
    IndexRope(q, start, false);
    IndexRope(pe, start, false);
    Data shared, keys;
    Repeat(pe, 1, heads, shared);
    Cat(io.kv, shared, 2, keys);
    keys.Reshape({1, n, heads * 256});
    io.values.Reshape({1, n, heads * 256});
    if (ReserveDsa(cache, start + n)) {
        const size_t bytes = size_t(heads) * 256 * 2;
        for (auto pair : {std::make_pair(&cache.key, &keys), std::make_pair(&cache.value, &io.values)}) {
            auto *dst = static_cast<uint8_t *>(pair.first->cudaData) + start * bytes;
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(dst, pair.second->cudaData, n * bytes),
                            "ERNIE paged DSA append failed");
        }
    } else {
        Append(cache.key, keys, 1);
        Append(cache.value, io.values, 1);
    }
    io.index.Reshape({n, 1, 128});
    IndexRope(io.index, start, true);
    io.index.Reshape({1, n, 128});
    Append(cache.index, io.index, 1);
    if (start + n > 2176)
        IndexRope(iq, start, true);
    q.Reshape({1, n, heads * 256});
    o.dataType = BFLOAT16;
    o.UpdateUnitSize();
    o.Resize({1, n, heads, 256});
    o.ToDevice(CUDA, q.dataDeviceIds, false);
    o.Allocate(false);
    constexpr int topK = 2048, window = 128;
    for (int first = 0; first < n;) {
        int position = start + first;
        bool sparse = position >= topK + window;
        // Bound both the dense attention scores and the indexer work matrix.
        int count = std::min(128, n - first);
        if (!sparse)
            count = std::min(count, topK + window - position);
        const int end = position + count;
        Data qRows, kPrefix, vPrefix, rowOutput, selected;
        qRows.FakeFrom(q, size_t(first) * heads * 256 * 2);
        qRows.Resize({1, count, heads * 256});
        kPrefix.FakeFrom(cache.key, 0);
        kPrefix.Resize({1, end, heads * 256});
        vPrefix.FakeFrom(cache.value, 0);
        vPrefix.Resize(kPrefix.dims);
        if (sparse) {
            Data top;
            SelectDsaHistory(iq, iw, cache.index, first, count, position, top);
            MergeWindow(top, position, window, selected);
        }
        FastllmCudaNaiveAttention(qRows, kPrefix, vPrefix, selected, W(p + "core_attention.softmax_offset"),
                                  heads, heads, 256, 256, position, 0, rowOutput);
        FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(static_cast<uint8_t *>(o.cudaData) +
                                                                size_t(first) * heads * 256 * 2,
                                                            rowOutput.cudaData, rowOutput.GetBytes());
        first += count;
    }
}
bool CudaLayerBackend::ReserveDsa(LayerCache &c, int rows) {
    if (!pagePool) return false;
    for (int i = 0; i < 2; ++i) {
        if (!c.mappings[i]) c.mappings[i] = PagedRows::Create(pagePool);
        c.mappings[i]->Reserve(i ? c.value : c.key, rows, 64 / size * 256, device);
    }
    return true;
}
// Expanded decode materializes legacy latent prefill history once at handoff.
void CudaLayerBackend::ExpandDsaHistory(int layer, LayerCache &c) {
    if (c.latent.dims.empty()) return;
    const int rows = c.latent.dims[1], width = 64 / size * 256;
    int sharedRows = c.mappings[0] ? int(c.mappings[0]->SharedPages()) * pagePool->Rows() : 0;
    if (pagePool && !c.prefix.empty() && !c.mappings[0]) {
        for (const auto &weak : c.prefix) {
            auto shard = weak.lock();
            if (!shard || sharedRows + pagePool->Rows() > rows || !shard->expanded[layer][0]) break;
            for (int i = 0; i < 2; ++i) {
                if (!c.mappings[i]) c.mappings[i] = PagedRows::Create(pagePool);
                c.mappings[i]->Share(shard->expanded[layer][i]);
            }
            sharedRows += pagePool->Rows();
        }
    }
    if (!ReserveDsa(c, rows)) for (Data *v : {&c.key, &c.value}) {
        v->dataType = BFLOAT16;
        v->UpdateUnitSize();
        v->ToDevice(CUDA, {device}, false);
        v->Expansion({1, (rows + 128) / 128 * 128, width});
        v->Resize({1, rows, width});
    }
    auto name = "model.layers." + std::to_string(layer) + ".self_attn.kv_b_proj.weight";
    for (int first = sharedRows; first < rows; first += 1024) {
        Data x, projected;
        const int n = std::min(1024, rows - first);
        x.FakeFrom(c.latent, size_t(first) * 512 * 2);
        x.Resize({n, 512});
        Project(x, name, projected);
        StoreExpandedDsa(projected, c.rope, first, c.key, c.value);
    }
    if (c.mappings[0]) {
        for (int i = sharedRows / pagePool->Rows(); i < int(c.prefix.size()) && (i + 1) * pagePool->Rows() <= rows; ++i)
            if (auto shard = c.prefix[i].lock(); shard && !shard->expanded[layer][0])
                shard->KeepExpanded(layer, c.mappings[0]->Page(i), c.mappings[1]->Page(i));
    }
    for (Data *v : {&c.latent, &c.rope}) {
        v->FreeSpace();
        v->dims.clear();
        v->expansionDims.clear();
    }
}

void CudaLayerBackend::ReserveLatent(LayerCache &cache, int rows) {
    int i = 0;
    for (Data *field : {&cache.latent, &cache.rope, &cache.index}) {
        auto &mapping = cache.mappings[i];
        if (!mapping) mapping = PagedRows::Create(pagePool);
        mapping->Reserve(*field, rows, LatentWidths[i++], device);
    }
}

void CudaLayerBackend::AbsorbedDsa(int layer, int start, LayerCache &c, AttentionIO &io) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    Data &w = W(p + "kv_b_proj.weight.bf16");
    const int rows = io.pe.dims[0], heads = 64 / size;
    IndexRope(io.q, start, false);
    IndexRope(io.pe, start, false);
    IndexRope(io.index, start, true);
    if (start + rows > 2176) IndexRope(io.iq, start, true);
    io.latent.Reshape({1, rows, 512});
    io.pe.Reshape({1, rows, 64});
    io.index.Reshape({1, rows, 128});
    if (compactDsa && pagePool) {
        ReserveLatent(c, start + rows);
        for (auto field : {std::make_pair(&c.latent, &io.latent), std::make_pair(&c.rope, &io.pe),
                           std::make_pair(&c.index, &io.index)}) {
            const size_t stride = field.second->dims[2] * sizeof(uint16_t);
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                static_cast<uint8_t *>(field.first->cudaData) + size_t(start) * stride,
                field.second->cudaData, size_t(rows) * stride), "ERNIE latent KV append failed");
        }
    } else {
        Append(c.latent, io.latent, 1);
        Append(c.rope, io.pe, 1);
        Append(c.index, io.index, 1);
    }
    Data query, queryPe, result;
    ProjectDsaLatent(io.q, w, false, query);
    Split(io.q, 2, 192, 256, queryPe);
    result.dataType = BFLOAT16;
    result.UpdateUnitSize();
    result.Resize({rows, heads, 512});
    result.ToDevice(CUDA, {device}, false);
    result.Allocate(false);
    // One launch covers a normal prefill chunk. Bound selected IDs to 34 MiB
    // and build index scores in smaller tiles even when the context is long.
    constexpr int tile = 4096, candidates = 2176;
    for (int first = 0; first < rows; first += tile) {
        const int n = std::min(tile, rows - first), pos = start + first;
        const int denseRows = std::clamp(candidates - pos, 0, n);
        Data selected;
        if (denseRows < n)
            SelectPrefillHistory(*this, io.iq, io.iw, c.index, first + denseRows, pos + denseRows,
                                 n - denseRows, selected);
        AttendDsaRows(query, queryPe, c.latent, c.rope, selected,
                      W(p + "core_attention.softmax_offset"), first, pos, n, result);
    }
    ProjectDsaLatent(result, w, true, io.heads);
    io.heads.Reshape({1, rows, heads, 256});
}

void CudaLayerBackend::GraphDsa(GraphAttentionBuffers &g, int layer, bool sparse, int batch) {
    const auto *steps = static_cast<const GraphStep *>(g.step.cudaData);
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.core_attention.";
    auto &io = g.dsa;
    const int heads = 64 / size;
    if (batch == 1) {
        io.q.Reshape({1, heads, 256});
        io.index.Reshape({1, 1, 128});
    }
    const int stride = batch == 1 ? 0 : sizeof(GraphStep) / sizeof(int);
    IndexRope(io.q, 0, false, &steps->position, stride);
    IndexRope(io.pe, 0, false, &steps->position, stride);
    IndexRope(io.index, 0, true, &steps->position, stride);
    if (compactDsa) {
        GraphCommitLatent(steps, layer, io.latent, io.pe, io.index);
        if (sparse) {
            IndexRope(io.iq, 0, true, &steps->position, stride);
            GraphSelectHistory(steps, layer, io.iq, io.iw, g.ContextCapacity(), g.indexScratch, g.selected);
        }
        auto &mapping = W("model.layers." + std::to_string(layer) + ".self_attn.kv_b_proj.weight.bf16");
        Data query, queryPe, result;
        ProjectDsaLatent(io.q, mapping, false, query);
        Split(io.q, 2, 192, 256, queryPe);
        GraphAttendLatent(steps, layer, query, queryPe, sparse ? &g.selected : nullptr,
                          W(p + "softmax_offset"), result);
        ProjectDsaLatent(result, mapping, true, io.heads);
        io.heads.Reshape({1, batch, heads, 256});
        return;
    }
    GraphDsaCache(steps, layer, io.kv, io.pe, io.values, io.index, heads);
    if (!sparse && batch >= 16 && batch <= 64 && FastllmCudaRuntimeArch() == 120) {
        GraphDenseDsaDecode(steps, layer, io.q, W(p + "softmax_offset"), io.heads);
        return;
    }
    if (sparse) {
        IndexRope(io.iq, 0, true, &steps->position, stride);
        GraphSelectHistory(steps, layer, io.iq, io.iw, g.ContextCapacity(), g.indexScratch, g.selected);
        if (batch == 1) {
            GraphSelectedAttention(steps, layer, io.q, W(p + "softmax_offset"), g.selected,
                                   g.attentionScores, io.heads);
            io.heads.Reshape({1, 1, heads, 256});
            return;
        }
    }
    std::vector<FastllmNaiveDSARow> rows(batch);
    for (int r = 0; r < batch; ++r) {
        rows[r].key = rows[r].value = steps;
        rows[r].cache = steps[r].layers[layer].ptr;
        rows[r].liveKeys = &steps[r].length;
        rows[r].capacity = sparse ? g.ContextCapacity() : 2048;
        if (sparse) {
            rows[r].indices = static_cast<const int *>(g.selected.cudaData) + r * 2176;
            rows[r].selectedCount = 2176;
        }
        rows[r].keyStride = heads * 256;
    }
    FastllmCudaNaiveBatchDSADecode(io.q, W(p + "softmax_offset"), rows, heads, heads, 256, 256,
                                   g.dsaScratch, io.heads);
    io.heads.Reshape({1, batch, heads, 256});
}
} // namespace fastllm::ernie55
