#include "runtime.h"

namespace fastllm::ernie55 {
std::shared_ptr<PrefixPage> PrefixStore::Find(const PrefixKey &key) {
    auto it = lookup.find(key);
    if (it == lookup.end()) return {};
    lru.splice(lru.end(), lru, it->second);
    return it->second->page;
}
size_t PrefixStore::UnusedExpandedBytes(size_t rank) const {
    size_t bytes = 0;
    for (const auto &entry : lru) {
        const auto &shard = *entry.page->ranks[rank];
        for (const auto &pair : shard.expanded)
            if (pair[0].use_count() == 1 && pair[1].use_count() == 1) bytes += shard.expandedPairBytes;
    }
    return bytes;
}
bool PrefixStore::Reclaim(size_t rank, uint64_t parent, size_t bytes, bool unusedOnly, bool evictPacked) {
    // Mapped requests own their page handles independently of the cache.
    const size_t before = rankUsage[rank]->bytes;
    bool released = false;
    for (auto &entry : lru) {
        for (auto &shard : entry.page->ranks) released |= shard->DropExpanded(unusedOnly);
        if (released && before - rankUsage[rank]->bytes >= bytes) break;
    }
    return released || (evictPacked && EvictLeaf(parent));
}
bool PrefixStore::MakeRoom(uint64_t parent, size_t count, size_t bytes) {
    if (!limit || (parent && !byId.count(parent))) return false;
    while (lru.size() + count > limit)
        if (!EvictLeaf(parent)) return false;
    for (size_t r = 0; r < rankUsage.size(); ++r) {
        const auto &usage = rankUsage[r];
        size_t used;
        while ((used = usage->bytes.load()) + bytes > usage->limit)
            if (!Reclaim(r, parent, used + bytes - usage->limit)) return false;
    }
    return true;
}
bool PrefixStore::EvictLeaf(uint64_t parent) {
    auto victim = std::find_if(lru.begin(), lru.end(), [&](const auto &entry) {
        return !entry.children && entry.page->id != parent;
    });
    if (victim == lru.end()) return false;
    if (victim->key.first) --byId.at(victim->key.first)->children;
    byId.erase(victim->page->id);
    lookup.erase(victim->key);
    lru.erase(victim);
    return true;
}
void PrefixStore::Publish(const PrefixKey &key, const std::shared_ptr<PrefixPage> &page) {
    auto found = lookup.find(key);
    if (found != lookup.end()) {
        auto &stored = found->second->page;
        page->id = stored->id;
        if (page->checkpoint && !stored->checkpoint) stored = page;
        lru.splice(lru.end(), lru, found->second);
        return;
    }
    if (key.first) ++byId.at(key.first)->children;
    page->id = ++serial;
    auto it = lru.insert(lru.end(), {key, page, 0});
    lookup.emplace(key, it);
    byId.emplace(page->id, it);
}
void PrefixStore::Clear() { lookup.clear(); byId.clear(); lru.clear(); }

void Request::Track(const std::shared_ptr<PrefixPage> &page, const DecoderLayers &decoderLayers, int rows) {
    prefixParent = page->id;
    for (size_t r = 0; r < ranks.size(); ++r) {
        auto &layers = ranks[r].MutableLayers();
        auto &shard = *page->ranks[r];
        for (size_t l = 0; l < decoderLayers.size(); ++l) {
            if (decoderLayers[l].attention == AttentionKind::Hca) continue;
            auto &layer = layers[l];
            const size_t index = layer.prefix.size();
            layer.prefix.push_back(page->ranks[r]);
            if (layer.mappings[2] && !layer.latent.dims.empty()) {
                const int end = int(index + 1) * rows;
                for (int i = 0; i < 3; ++i) {
                    const int perPage = layer.mappings[i]->RowsForWidth(LatentWidths[i]);
                    if (end % perPage || end > layer.latent.dims[1]) continue;
                    if (shard.latentPages.empty()) shard.latentPages.resize(layers.size());
                    shard.latentPages[l][i] = layer.mappings[i]->Page(end / perPage - 1);
                }
            } else if (!layer.key.dims.empty() && (index + 1) * rows <= size_t(layer.key.dims[1])) {
                // Small prefill tiles may have produced expanded K/V directly.
                shard.expandedPrefill = true;
                if (layer.mappings[0])
                    shard.KeepExpanded(l, layer.mappings[0]->Page(index), layer.mappings[1]->Page(index));
            }
        }
    }
}
} // namespace fastllm::ernie55
