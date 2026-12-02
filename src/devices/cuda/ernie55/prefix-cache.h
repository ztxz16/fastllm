#pragma once
#include "models/ernie55-layers.h"
#include "pages.h"
#include <array>
#include <atomic>

namespace fastllm::ernie55 {
struct PrefixLayout {
    int rows, width;
    std::vector<size_t> offset, windowOffset;
    size_t draftOffset, terminalOffset, historyBytes, checkpointBytes, expandedPairBytes;
    PrefixLayout(const DecoderLayers &decoderLayers, int rows, int width, bool draft);
};
// Counts allocations retained by the cache, including pages pinned by queued requests.
struct PrefixUsage {
    const size_t limit;
    std::atomic<size_t> bytes{0}, packedBytes{0};
    explicit PrefixUsage(size_t limit) : limit(limit) {}
};
struct PrefixShard {
    Data packed{INT8};
    bool expandedPrefill = false;
    // Borrow full compact GPU pages from a live request. The packed checkpoint
    // is sufficient to restore the same history after its owner retires.
    std::vector<std::array<std::weak_ptr<PhysicalPage>, 3>> latentPages;
    std::vector<std::array<PageHandle, 2>> expanded;
    std::shared_ptr<PrefixUsage> usage;
    size_t expandedPairBytes = 0;
    bool TryAllocate(int device, const PrefixLayout &layout, bool checkpoint);
    void KeepExpanded(int layer, PageHandle key, PageHandle value);
    bool DropExpanded(bool unusedOnly = false);
    ~PrefixShard();
};
struct PrefixPage {
    uint64_t id = 0;
    std::vector<std::shared_ptr<PrefixShard>> ranks;
    bool checkpoint;
    // Preserve the actual forward that produced this checkpoint when two
    // different prefill tile shapes meet at the same token-trie node.
    std::shared_ptr<PrefixPage> previous;
    PrefixPage(bool checkpoint, const std::vector<std::shared_ptr<PrefixUsage>> &rankUsage);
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
