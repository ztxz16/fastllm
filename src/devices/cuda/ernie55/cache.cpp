#include "backend.h"
#include "utils/utils.h"
#include <algorithm>

namespace fastllm::ernie55 {
void Append(Data &cache, Data &rows, int axis) {
    if (cache.dims.empty()) {
        if (rows.dims[axis] >= 128) {
            cache.CopyFrom(rows);
            return;
        }
        // Short prefixes grow to this block on their first decode. Reserve it
        // on the first write so that handoff has no per-layer reallocations.
        cache.dataType = rows.dataType;
        cache.UpdateUnitSize();
        cache.ToDevice(rows.dataDevice, rows.dataDeviceIds, false);
        auto capacity = rows.dims;
        capacity[axis] = 128;
        cache.Expansion(capacity);
    } else {
        auto need = cache.dims;
        need[axis] += rows.dims[axis];
        if (cache.expansionDims.empty() || cache.expansionDims[axis] < need[axis]) {
            need[axis] = ((need[axis] + 127) / 128) * 128;
            cache.Expansion(need);
        }
    }
    CatDirect(cache, rows, axis);
}

GraphStep CudaLayerBackend::PrepareGraphStep(int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache) {
    GraphStep step{start, start + 1, {}};
    auto reserve = [&](Data &x, DataType dtype, int length, int width) {
        if (x.dims.empty()) {
            x.dataType = dtype;
            x.UpdateUnitSize();
            x.ToDevice(CUDA, {device}, false);
        }
        if (x.expansionDims.empty() || x.expansionDims[1] < length)
            x.Expansion({1, (length + 127) / 128 * 128, width});
        x.Resize({1, length, width});
        return x.cudaData;
    };
    for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
        auto &c = cache[layer];
        if (decoderLayers[layer].attention == AttentionKind::Hca) {
            const int raw = (start % 128) + 1;
            if (raw == 128)
                reserve(c.compressed, BFLOAT16, (start + 1) / 128, 512);
            if (c.windowOrigin < 0)
                c.windowOrigin = std::max(0, start - 127);
            step.layers[layer] = {{reserve(c.window, BFLOAT16, 128, 512),
                                   c.compressed.cudaData, reserve(c.values, FLOAT32, raw, 512),
                                   reserve(c.scores, FLOAT32, raw, 512)}, c.windowOrigin};
            if (raw == 128) {
                c.values.Resize({1, 0, 512});
                c.scores.Resize({1, 0, 512});
            }
        } else if (compactDsa) {
            if (pagePool) ReserveLatent(c, start + 1);
            else {
                reserve(c.latent, BFLOAT16, start + 1, 512);
                reserve(c.rope, BFLOAT16, start + 1, 64);
                reserve(c.index, BFLOAT16, start + 1, 128);
            }
            step.layers[layer] = {{c.latent.cudaData, c.rope.cudaData, c.index.cudaData, nullptr}, 0};
        } else {
            ExpandDsaHistory(layer, c);
            const int width = (64 / size) * 256;
            const bool mapped = ReserveDsa(c, start + 1);
            step.layers[layer] = {{mapped ? c.key.cudaData : reserve(c.key, BFLOAT16, start + 1, width),
                                   mapped ? c.value.cudaData : reserve(c.value, BFLOAT16, start + 1, width),
                                   reserve(c.index, BFLOAT16, start + 1, 128), nullptr}, 0};
        }
    }
    return step;
}
const GraphStep &RequestRankCache::BindBatchStep(CudaLayerBackend &rank, int position, const DecoderLayers &decoderLayers) {
    constexpr int block = 128;
    if (position < reuseEnd && position == step.length) {
        step.position = position;
        step.length = position + 1;
        for (int *length : rawLengths) *length = position % block + 1;
        for (int *length : historyLengths) *length = step.length;
        return step;
    }

    reuseEnd = 0;
    step = rank.PrepareGraphStep(position, decoderLayers, layers);
    // The last token in a block flushes HCA, and the next block can grow DSA.
    // Rank-local BF16/FP32 buffers have fixed expansion strides inside this interval.
    const int base = position - position % block;
    int end = base + block - 1;
    if (position + 1 >= end) return step;
    rawLengths.clear();
    historyLengths.clear();
    auto bind = [&](Data &tensor, int origin, std::vector<int *> &lengths) {
        end = std::min(end, origin + tensor.expansionDims[1]);
        lengths.push_back(&tensor.dims[1]);
    };
    for (size_t i = 0; i < decoderLayers.size(); ++i) {
        auto &layer = layers[i];
        if (decoderLayers[i].attention == AttentionKind::Hca) {
            bind(layer.values, base, rawLengths);
            bind(layer.scores, base, rawLengths);
        } else {
            for (Data *tensor : {rank.compactDsa ? &layer.latent : &layer.key,
                                 rank.compactDsa ? &layer.rope : &layer.value, &layer.index})
                bind(*tensor, 0, historyLengths);
        }
    }
    reuseEnd = end;
    return step;
}
} // namespace fastllm::ernie55
