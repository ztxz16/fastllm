#include "runtime.h"

namespace fastllm::ernie55 {
std::shared_ptr<PrefixPage> PrefixStore::Find(const PrefixKey &key) {
    auto it = lookup.find(key);
    if (it == lookup.end()) return {};
    lru.splice(lru.end(), lru, it->second);
    return it->second->page;
}
bool PrefixStore::MakeRoom(uint64_t parent, size_t count) {
    if (!limit || (parent && !byId.count(parent))) return false;
    while (lru.size() + count > limit)
        if (!EvictLeaf(parent)) return false;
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
            if (!layer.key.dims.empty() && (index + 1) * rows <= size_t(layer.key.dims[1])) {
                // Small prefill tiles may have produced expanded K/V directly.
                shard.expandedPrefill = true;
                if (layer.mappings[0]) for (int j = 0; j < 2; ++j)
                    shard.expanded[l][j] = layer.mappings[j]->Page(index);
            }
        }
    }
}
} // namespace fastllm::ernie55
