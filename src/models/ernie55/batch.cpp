#include "runtime.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "utils/utils.h"

namespace fastllm::ernie55 {
void Rank::BatchBody(DecodeGraph &g, const DecoderLayers &decoderLayers) {
    const int batch = g.residual.dims[1];
    const bool sparse = !g.selected.dims.empty();
    auto projections = DecodeProjections(batch);
    for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
        GraphSegment(g, layer, decoderLayers, sparse);
        GraphAttention(g, layer, decoderLayers[layer].attention, sparse, batch);
    }
    GraphSegment(g, decoderLayers.size(), decoderLayers, false);
}

void Rank::ShareBatchStorage(DecodeGraph &g) {
    // Only values overwritten by every forward (or sampler bind) may alias.
    // Step and selected stay private: their addresses occur in the DSA row table.
    int slot = 0;
    auto share = [&](Data &x) {
        ++slot;
        if (!x.cudaData || x.isFake || x.cudaDataBorrowed || !x.expansionSize) return;
        const auto key = std::make_tuple(slot, x.dataType, x.expansionSize);
        auto it = batchStorage.lower_bound(key);
        if (it == batchStorage.end() || std::get<0>(it->first) != slot || std::get<1>(it->first) != x.dataType) {
            uint64_t capacity = 1;
            while (capacity < x.expansionSize) capacity *= 2;
            auto storage = std::make_unique<Data>(x.dataType);
            storage->ToDevice(CUDA, {device}, false);
            storage->MallocSpace(capacity, false);
            it = batchStorage.emplace_hint(it, std::make_tuple(slot, x.dataType, capacity), std::move(storage));
        }
        auto &owner = *it->second;
        x.FreeSpace();
        x.cudaData = owner.cudaData;
        x.cudaDataBorrowed = true;
        x.expansionSize = owner.expansionSize;
        x.expansionBytes = owner.expansionBytes;
    };
    for (Data *x : {&g.residual, &g.post, &g.comb, &g.logits, &g.attentionScores,
                    &g.indexScratch, &g.samplingWorkspace, &g.dsaScratch.attentionScores,
                    &g.dsaScratch.attentionPartial}) share(*x);
    for (auto *io : {&g.hca, &g.dsa})
        for (Data *x : {&io->q, &io->kv, &io->pe, &io->values, &io->scores, &io->gate,
                        &io->iq, &io->iw, &io->index, &io->heads, &io->latent}) share(*x);
}

void Rank::WarmBatchGraph(DecodeGraph &g, const DecoderLayers &decoderLayers) {
    const int batch = g.residual.dims[1];
    const int heads = 64 / size;
    const int slotBytes = std::max((2 * heads * 256 + 128) * sizeof(uint16_t),
                                   512 * (sizeof(uint16_t) + 2 * sizeof(float)));
    // Warmup runs one token per row. Layers execute in order and can share
    // the same private row storage. Replay binds real request KV before launch.
    Data warmupKV(INT8, {batch, slotBytes});
    warmupKV.ToDevice(CUDA, {device}, false);
    warmupKV.Allocate(true);
    std::vector<GraphStep> steps(batch);
    for (int row = 0; row < batch; ++row) {
        auto *slot = static_cast<uint8_t *>(warmupKV.cudaData) + size_t(row) * slotBytes;
        const int dsaBytes = heads * 256 * sizeof(uint16_t);
        const GraphLayerKV dsa{{slot, slot + dsaBytes, slot + 2 * dsaBytes, nullptr}, 0};
        const GraphLayerKV hca{{slot, nullptr, slot + 512 * sizeof(uint16_t),
                               slot + 512 * (sizeof(uint16_t) + sizeof(float))}, 0};
        steps[row].length = 1;
        for (size_t layer = 0; layer < decoderLayers.size(); ++layer)
            steps[row].layers[layer] = decoderLayers[layer].attention == AttentionKind::Hca ? hca : dsa;
    }
    FastllmCudaCopyFromHostToDevice(g.step.cudaData, steps.data(), steps.size() * sizeof(GraphStep));
    FastllmCudaGraphPreparation prepare;
    std::vector<size_t> allocations;
    {
        FastllmCudaAllocationRecorder record(&allocations);
        const bool previous = FastllmCudaGraphSetParallelMarkersEnabled(ParallelDecodeBranches(batch));
        try {
            BatchBody(g, decoderLayers);
        } catch (...) {
            FastllmCudaGraphSetParallelMarkersEnabled(previous);
            throw;
        }
        FastllmCudaGraphSetParallelMarkersEnabled(previous);
    }
    FastllmCudaSyncCurrentThreadStream();
    if (id == 0) g.PrepareSampling();
    ShareBatchStorage(g);
    AssertInFastLLM(FastllmCudaReserveGraphWorkspace(allocations) && FastllmCudaGraphPrepareCaptureDevice(),
                    "ERNIE batched graph workspace reservation failed");
}

} // namespace fastllm::ernie55
