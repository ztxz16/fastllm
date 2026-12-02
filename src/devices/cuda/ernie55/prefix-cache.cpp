#include "backend.h"

namespace fastllm::ernie55 {
PrefixLayout::PrefixLayout(const DecoderLayers &decoderLayers, int n, int w, bool draft) : rows(n), width(w) {
    historyBytes = 0;
    size_t windows = 0;
    for (const auto &layer : decoderLayers) {
        offset.push_back(historyBytes);
        windowOffset.push_back(windows);
        if (layer.attention == AttentionKind::Hca) {
            historyBytes += size_t(rows / 128) * 512 * 2;
            windows += 127 * 512 * 2;
        } else {
            historyBytes += size_t(rows) * (512 + 64 + 128) * 2;
        }
    }
    // A checkpoint appends the local attention windows and the terminal row.
    for (auto &at : windowOffset) at += historyBytes;
    draftOffset = historyBytes + windows;
    terminalOffset = draftOffset + (draft ? 3 * 128 * 512 * 2 : 0);
    checkpointBytes = terminalOffset + 4 * 4096 * 2 - historyBytes;
    expandedPairBytes = size_t(rows) * width * 4;
}
PrefixPage::PrefixPage(bool checkpoint, const std::vector<std::shared_ptr<PrefixUsage>> &rankUsage)
    : checkpoint(checkpoint) {
    for (const auto &usage : rankUsage) {
        ranks.push_back(std::make_shared<PrefixShard>());
        ranks.back()->usage = usage;
    }
}
bool PrefixShard::TryAllocate(int device, const PrefixLayout &layout, bool checkpoint) {
    if (packed.cudaData) return true;
    const size_t bytes = layout.historyBytes + (checkpoint ? layout.checkpointBytes : 0);
    packed.directMemory = true;
    packed.ToDevice(CUDA, {device}, false);
    packed.Resize({int(bytes)});
    const auto status = FastllmCudaTryDirectMalloc(&packed.cudaData, bytes);
    if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
    if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) throw std::runtime_error("ERNIE GPU prefix allocation failed");
    packed.expansionSize = packed.expansionBytes = bytes;
    usage->bytes += bytes;
    usage->packedBytes += bytes;
    expandedPairBytes = layout.expandedPairBytes;
    expanded.resize(layout.offset.size());
    return true;
}
void PrefixShard::KeepExpanded(int layer, PageHandle key, PageHandle value) {
    if (!expanded[layer][0]) {
        // The request already owns these mappings. Holding another reference
        // for a future restore is optional, including during graph decode.
        if (usage->bytes + expandedPairBytes > usage->limit) return;
        usage->bytes += expandedPairBytes;
    }
    expanded[layer] = {std::move(key), std::move(value)};
}
bool PrefixShard::DropExpanded(bool unusedOnly) {
    size_t bytes = 0;
    for (auto &pair : expanded) {
        if (!pair[0] || (unusedOnly && (pair[0].use_count() != 1 || pair[1].use_count() != 1))) continue;
        pair = {};
        bytes += expandedPairBytes;
    }
    if (bytes) usage->bytes -= bytes;
    return bytes != 0;
}
PrefixShard::~PrefixShard() {
    DropExpanded();
    if (packed.cudaData) {
        usage->bytes -= packed.expansionBytes;
        usage->packedBytes -= packed.expansionBytes;
    }
}
namespace {
void Copy(void *dest, size_t offset, const void *source, size_t sourceOffset, size_t bytes) {
    if (!FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(static_cast<uint8_t *>(dest) + offset,
                                                            static_cast<const uint8_t *>(source) + sourceOffset, bytes))
        throw std::runtime_error("ERNIE GPU prefix copy failed");
}
void Reserve(Data &d, int device, int rows, int width) {
    d.dataType = BFLOAT16;
    d.UpdateUnitSize();
    d.ToDevice(CUDA, {device}, false);
    d.Expansion({1, rows, width});
    d.Resize({1, rows, width});
}
}
void PrefixCapture::Dsa(int layer, const Data &latent, const Data &rope, const Data &index) const {
    for (int i = 0; i < int(pages.size()); ++i) {
        const int base = (first + i) * layout.rows;
        int lo = std::max(base, start), hi = std::min(end, base + layout.rows);
        auto &dst = pages[i]->ranks[rank]->packed;
        size_t field = layout.offset[layer];
        for (auto src : {std::make_pair(&latent, 512), std::make_pair(&rope, 64), std::make_pair(&index, 128)}) {
            const auto stride = size_t(src.second) * 2;
            Copy(dst.cudaData, field + (lo - base) * stride, src.first->cudaData, (lo - start) * stride, (hi - lo) * stride);
            field += layout.rows * stride;
        }
    }
}
void PrefixCapture::Hca(int layer, const Data &window, const Data &compressed, int previousWindow) const {
    for (int i = 0; i < int(pages.size()); ++i) {
        const int boundary = (first + i + 1) * layout.rows;
        if (boundary > end) break;
        auto dst = pages[i]->ranks[rank]->packed.cudaData;
        size_t field = layout.offset[layer];
        if (pages[i]->checkpoint)
            Copy(dst, layout.windowOffset[layer], window.cudaData,
                 size_t(previousWindow + boundary - start - 127) * 1024, 127 * 1024);
        Copy(dst, field, compressed.cudaData, size_t((boundary - layout.rows) / 128) * 1024,
             layout.rows / 128 * 1024);
    }
}
void PrefixCapture::Terminal(const Data &residual) const {
    const size_t rowBytes = layout.historyBytes + layout.checkpointBytes - layout.terminalOffset;
    for (int i = 0; i < int(pages.size()); ++i) {
        const int boundary = (first + i + 1) * layout.rows;
        if (boundary > end) break;
        if (!pages[i]->checkpoint) continue;
        Copy(pages[i]->ranks[rank]->packed.cudaData, layout.terminalOffset, residual.cudaData,
             size_t(boundary - 1 - start) * rowBytes, rowBytes);
    }
}
void PrefixCapture::Draft(int stage, const Data &window, int firstPosition) const {
    for (int i = 0; i < int(pages.size()); ++i) {
        const int boundary = (first + i + 1) * layout.rows;
        if (boundary > end) break;
        if (!pages[i]->checkpoint) continue;
        Copy(pages[i]->ranks[rank]->packed.cudaData, layout.draftOffset + stage * 128 * 1024,
             window.cudaData, size_t(boundary - 128 - firstPosition) * 1024, 128 * 1024);
    }
}
void CudaLayerBackend::RestorePrefix(const PrefixLayout &layout, int nextRows, const DecoderLayers &decoderLayers,
                   const std::vector<std::shared_ptr<PrefixPage>> &pages, std::vector<LayerCache> &layers,
                   std::array<Data,3> &draft) {
    const bool expanded = !UseLatentDsaPrefill(nextRows);
    const int rank = id;
    int count = pages.size(), tokens = count * layout.rows;
    const auto last = pages.back()->ranks[rank]->packed.cudaData;
    for (int l = 0; l < int(decoderLayers.size()); ++l) {
        auto &c = layers[l];
        size_t field = layout.offset[l];
        if (decoderLayers[l].attention == AttentionKind::Hca) {
            // The checkpoint holds the 127 historical rows. The next decode
            // writes the last slot of the ring before attending to all 128.
            Reserve(c.window, device, 128, 512);
            c.window.Resize({1, 127, 512});
            Copy(c.window.cudaData, 0, last, layout.windowOffset[l], 127 * 1024);
            Reserve(c.compressed, device, tokens / 128, 512);
            const size_t bytes = layout.rows / 128 * 1024;
            for (int i = 0; i < count; ++i)
                Copy(c.compressed.cudaData, i * bytes, pages[i]->ranks[rank]->packed.cudaData, field, bytes);
        } else {
            if (compactDsa && pagePool) ReserveLatent(c, tokens);
            const bool nativeExpanded = pages.back()->ranks[rank]->expandedPrefill;
            const bool prebound = c.mappings[0] != nullptr;
            const bool canMap = !compactDsa && (expanded || nativeExpanded) && pagePool && (prebound ?
                c.mappings[0]->SharedPages() == size_t(count) : std::all_of(pages.begin(), pages.end(), [&](const auto &page) {
                return bool(page->ranks[rank]->expanded[l][0]);
            }));
            if (canMap) {
                for (int j = 0; !prebound && j < 2; ++j) {
                    c.mappings[j] = PagedRows::Create(pagePool);
                    for (auto &page : pages) c.mappings[j]->Share(page->ranks[rank]->expanded[l][j]);
                }
                ReserveDsa(c, tokens);
            }
            int slot = 0;
            for (Data *tensor : {&c.latent, &c.rope, &c.index}) {
                const int i = slot++, width = LatentWidths[i];
                const int shared = compactDsa && pagePool ? int(c.mappings[i]->SharedPages()) *
                    c.mappings[i]->RowsForWidth(width) / layout.rows : 0;
                const size_t bytes = size_t(layout.rows) * width * 2;
                if (canMap && tensor != &c.index) { field += bytes; continue; }
                if (!compactDsa || !pagePool) Reserve(*tensor, device, tokens, width);
                for (int j = shared; j < count; ++j)
                    Copy(tensor->cudaData, j * bytes, pages[j]->ranks[rank]->packed.cudaData, field, bytes);
                field += bytes;
            }
            if (nativeExpanded && !canMap) ExpandDsaHistory(l, c);
        }
    }
    if (layout.terminalOffset > layout.draftOffset) {
        for (int i = 0; i < 3; ++i) {
            Reserve(draft[i], device, 128, 512);
            Copy(draft[i].cudaData, 0, last, layout.draftOffset + i * 128 * 1024, 128 * 1024);
        }
    }
}
} // namespace fastllm::ernie55
