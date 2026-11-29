#pragma once
#include "models/ernie55-layers.h"
#include "pages.h"
#include <array>

namespace fastllm::ernie55 {
struct PrefixLayout {
    int rows, width;
    std::vector<size_t> offset;
    size_t draftOffset, terminalOffset, bytes, maxBytes;
    PrefixLayout(const DecoderLayers &decoderLayers, int rows, int width, bool draft);
};
struct PrefixShard {
    Data packed{INT8};
    bool expandedPrefill = false;
    std::vector<std::array<PageHandle, 2>> expanded;
    bool TryAllocate(int device, const PrefixLayout &layout);
};
struct PrefixPage {
    uint64_t id = 0;
    std::vector<std::shared_ptr<PrefixShard>> ranks;
    explicit PrefixPage(int tp);
};
struct PrefixCapture {
    const PrefixLayout &layout;
    int first, start, end, rank;
    const std::vector<std::shared_ptr<PrefixPage>> &pages;
    void Dsa(int layer, const Data &latent, const Data &rope, const Data &index) const;
    void Hca(int layer, const Data &window, const Data &compressed, int previousWindow) const;
    void Terminal(const Data &residual) const;
    void Draft(int stage, const Data &window, int firstPosition) const;
};
} // namespace fastllm::ernie55
