#include "backend.h"

namespace fastllm::ernie55 {
PrefixLayout::PrefixLayout(const DecoderLayers &decoderLayers, int n, int w, bool draft) : rows(n), width(w) {
    size_t offsetBytes = 0, expandedBytes = 0;
    for (const auto &layer : decoderLayers) {
        offset.push_back(offsetBytes);
        if (layer.attention == AttentionKind::Hca) offsetBytes += size_t(127 + rows / 128) * 512 * 2;
        else {
            offsetBytes += size_t(rows) * (512 + 64 + 128) * 2;
            expandedBytes += size_t(rows) * width * 4;
        }
    }
    draftOffset = offsetBytes;
    terminalOffset = offsetBytes + (draft ? 3 * 128 * 512 * 2 : 0);
    bytes = terminalOffset + 4 * 4096 * 2;
    maxBytes = bytes + expandedBytes;
}
PrefixPage::PrefixPage(int tp) {
    for (int r = 0; r < tp; ++r) ranks.push_back(std::make_shared<PrefixShard>());
}
bool PrefixShard::TryAllocate(int device, const PrefixLayout &layout) {
    if (packed.cudaData) return true;
    packed.directMemory = true;
    packed.ToDevice(CUDA, {device}, false);
    packed.Resize({int(layout.bytes)});
    const auto status = FastllmCudaTryDirectMalloc(&packed.cudaData, layout.bytes);
    if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
    if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) throw std::runtime_error("ERNIE GPU prefix allocation failed");
    packed.expansionSize = packed.expansionBytes = layout.bytes;
    expanded.resize(layout.offset.size());
    return true;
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
        Copy(dst, field, window.cudaData, size_t(previousWindow + boundary - start - 127) * 1024, 127 * 1024);
        Copy(dst, field + 127 * 1024, compressed.cudaData, size_t((boundary - layout.rows) / 128) * 1024,
             layout.rows / 128 * 1024);
    }
}
void PrefixCapture::Terminal(const Data &residual) const {
    const size_t rowBytes = layout.bytes - layout.terminalOffset;
    for (int i = 0; i < int(pages.size()); ++i) {
        const int boundary = (first + i + 1) * layout.rows;
        if (boundary > end) break;
        Copy(pages[i]->ranks[rank]->packed.cudaData, layout.terminalOffset, residual.cudaData,
             size_t(boundary - 1 - start) * rowBytes, rowBytes);
    }
}
void PrefixCapture::Draft(int stage, const Data &window, int firstPosition) const {
    for (int i = 0; i < int(pages.size()); ++i) {
        const int boundary = (first + i + 1) * layout.rows;
        if (boundary > end) break;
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
            Copy(c.window.cudaData, 0, last, field, 127 * 1024);
            Reserve(c.compressed, device, tokens / 128, 512);
            const size_t bytes = layout.rows / 128 * 1024;
            for (int i = 0; i < count; ++i)
                Copy(c.compressed.cudaData, i * bytes, pages[i]->ranks[rank]->packed.cudaData, field + 127 * 1024, bytes);
        } else {
            const bool nativeExpanded = pages.back()->ranks[rank]->expandedPrefill;
            const bool canMap = (expanded || nativeExpanded) && pagePool && std::all_of(pages.begin(), pages.end(), [&](const auto &page) {
                return bool(page->ranks[rank]->expanded[l][0]);
            });
            if (canMap) {
                for (int j = 0; j < 2; ++j) {
                    c.mappings[j] = PagedRows::Create(pagePool);
                    for (auto &page : pages) c.mappings[j]->Share(page->ranks[rank]->expanded[l][j]);
                }
                ReserveDsa(c, tokens);
            }
            for (auto dst : {std::make_pair(&c.latent,512), std::make_pair(&c.rope,64), std::make_pair(&c.index,128)}) {
                const size_t bytes = size_t(layout.rows) * dst.second * 2;
                if (canMap && dst.first != &c.index) { field += bytes; continue; }
                Reserve(*dst.first, device, tokens, dst.second);
                for (int i = 0; i < count; ++i)
                    Copy(dst.first->cudaData, i * bytes, pages[i]->ranks[rank]->packed.cudaData, field, bytes);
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
