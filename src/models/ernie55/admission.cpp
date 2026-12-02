#include "runtime.h"

namespace fastllm::ernie55 {
void BindKvBanks(Request &request, const std::vector<std::unique_ptr<Rank>> &ranks,
                 const DecoderLayers &layers, int prefixRows) {
    for (const auto &rank : ranks) {
        auto bank = std::make_shared<PageBank>();
        request.pageBanks.push_back(bank);
        auto &cache = request.ranks[rank->id].MutableLayers();
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            if (layers[layer].attention == AttentionKind::Hca) continue;
            auto &maps = cache[layer].mappings;
            for (int i = 0; i < (rank->compactDsa ? 3 : 2); ++i)
                maps[i] = PagedRows::Create(rank->pagePool, bank);
            if (rank->compactDsa) {
                for (int i = 0; i < 3; ++i) {
                    const int stride = maps[i]->RowsForWidth(LatentWidths[i]) / prefixRows;
                    for (size_t n = stride; n <= request.restored.size(); n += stride) {
                        const auto &saved = request.restored[n - 1]->ranks[rank->id]->latentPages;
                        auto page = saved.empty() ? PageHandle{} : saved[layer][i].lock();
                        if (!page) break;
                        maps[i]->Share(page);
                    }
                }
                continue;
            }
            for (const auto &page : request.restored) {
                const auto &pair = page->ranks[rank->id]->expanded[layer];
                if (!pair[0]) break;
                for (int i = 0; i < 2; ++i) maps[i]->Share(pair[i]);
            }
        }
    }
}

uint64_t KvMemoryGuard(uint64_t total) {
    return total * (1.0 - std::clamp(GetGpuMemRatio(), 0.f, 1.f));
}

uint64_t KvShortfall(const Rank &rank, const PrefixUsage &usage, uint64_t free, uint64_t total,
                     uint64_t additional, uint64_t rankLimit) {
    const uint64_t required = KvMemoryGuard(total) + additional;
    uint64_t missing = required > free ? required - free : 0;
    if (rank.pagePool && rankLimit != UINT64_MAX) {
        const auto &pool = *rank.pagePool;
        const uint64_t used = pool.PhysicalPages() * pool.PageBytes() + usage.packedBytes + additional;
        if (used > rankLimit) missing = std::max(missing, used - rankLimit);
    }
    return missing;
}

bool ReserveKvRows(Request &request, int end, int dsaLayers, uint64_t auxiliaryBytes,
                   uint64_t rankLimit, PrefixStore &prefixes, bool evictPacked,
                   const std::vector<std::unique_ptr<Rank>> &ranks, const RunRanks &run) {
    const auto &pool = *ranks.front()->pagePool;
    const int rows = pool.Rows();
    // Sub-granule private tails use a 128-row buffer charged to auxiliaryBytes.
    auto pagesFor = [](int length, int capacity) {
        return length <= 128 && length < capacity ? 0 : (length + capacity - 1) / capacity;
    };
    auto pagesPerLayer = [&](int length) {
        if (!ranks.front()->compactDsa) return 2 * pagesFor(length, rows);
        int pages = 0;
        for (int width : LatentWidths) pages += pagesFor(length, pool.RowsForWidth(width));
        return pages;
    };
    const int previousPages = pagesPerLayer(request.reservedRows);
    const int newPages = pagesPerLayer(end) - previousPages;
    std::vector<size_t> count(ranks.size(), size_t(newPages) * dsaLayers);
    if (newPages && !previousPages) {
        for (const auto &rank : ranks)
            for (const auto &layer : request.ranks[rank->id].MutableLayers())
                for (const auto &m : layer.mappings)
                    if (m) count[rank->id] -= m->SharedPages();
    }
    // A rejected candidate must not empty the trie when even evicting all
    // retained history could not cover its private pages.
    auto shortage = [&](size_t r) -> uint64_t {
        auto &p = *ranks[r]->pagePool;
        uint64_t free, total;
        if (!FastllmCudaGetMemoryInfo(ranks[r]->device, free, total)) return UINT64_MAX;
        const size_t idle = std::min(count[r], p.IdlePages());
        const uint64_t growth = (count[r] - idle) * p.PageBytes();
        return KvShortfall(*ranks[r], *prefixes.rankUsage[r], free, total, growth + auxiliaryBytes, rankLimit);
    };
    for (size_t r = 0; r < ranks.size(); ++r) {
        const auto missing = shortage(r);
        if (missing && (missing > prefixes.rankUsage[r]->bytes ||
                (!evictPacked && missing > prefixes.UnusedExpandedBytes(r)))) return false;
    }
    for (size_t r = 0; r < ranks.size(); ++r) {
        uint64_t missing;
        while ((missing = shortage(r)) > 0)
            if (!prefixes.Reclaim(r, request.prefixParent, missing, true, evictPacked)) return false;
    }

    // HCA grows every 128 rows, even inside a much larger physical DSA page.
    const int coveredRows = end < rows && end <= 128 ? std::min(128, rows - 1) : (end + 127) / 128 * 128;
    if (!newPages) {
        request.reservedRows = coveredRows;
        return true;
    }
    std::vector<size_t> before(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) before[r] = request.pageBanks[r]->size();
    run([&](Rank &rank) {
        auto &bank = *request.pageBanks[rank.id];
        bank.reserve(before[rank.id] + count[rank.id]);
        for (size_t i = 0; i < count[rank.id]; ++i) {
            auto page = rank.pagePool->TryAcquire();
            if (!page) break;
            bank.push_back(std::move(page));
        }
    });
    for (size_t r = 0; r < ranks.size(); ++r) {
        if (request.pageBanks[r]->size() == before[r] + count[r]) continue;
        for (size_t i = 0; i < ranks.size(); ++i) request.pageBanks[i]->resize(before[i]);
        return false;
    }
    request.reservedRows = coveredRows;
    return true;
}
} // namespace fastllm::ernie55
