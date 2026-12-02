#pragma once
#include "../../devices/cuda/ernie55/prefix-cache.h"
#include <list>
#include <map>

namespace fastllm::ernie55 {
using PrefixKey = std::pair<uint64_t, std::vector<int>>;
// Prefixes form a trie of exact token blocks. Only leaves can be evicted.
class PrefixStore {
    struct Entry {
        PrefixKey key;
        std::shared_ptr<PrefixPage> page;
        unsigned children = 0;
    };
    std::list<Entry> lru;
    std::map<PrefixKey, decltype(lru)::iterator> lookup;
    std::map<uint64_t, decltype(lru)::iterator> byId;
    uint64_t serial = 0;
    bool EvictLeaf(uint64_t parent);
public:
    size_t limit = 0;
    std::vector<std::shared_ptr<PrefixUsage>> rankUsage;
    std::shared_ptr<PrefixPage> Find(const PrefixKey &key);
    size_t UnusedExpandedBytes(size_t rank) const;
    bool Reclaim(size_t rank, uint64_t parent, size_t bytes, bool unusedOnly = false, bool evictPacked = true);
    bool MakeRoom(uint64_t parent, size_t count, size_t bytes);
    void Publish(const PrefixKey &key, const std::shared_ptr<PrefixPage> &page);
    void Clear();
};
} // namespace fastllm::ernie55
