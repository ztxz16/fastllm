#ifndef FASTLLM_RECURRENT_PREFIX_CACHE_H
#define FASTLLM_RECURRENT_PREFIX_CACHE_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fastllm {
// KV layout and recurrent tensors belong to the model. These operations only
// index complete checkpoints; a recurrent state cannot be sliced to an LCP.
struct RecurrentPrefixKey {
    int cachedLen = 0;
    long long requestId = 0, timestamp = 0;
    unsigned forkRestores = 0;
    bool promptTail = false, rollingOutput = false;
    std::vector<int> tokens;
};

inline bool RecurrentPrefixCacheEnabled() {
    const char *value = std::getenv("FASTLLM_PREFIX_CACHE");
    if (!value || !*value) return true;
    std::string flag(value);
    std::transform(flag.begin(), flag.end(), flag.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return flag == "1" || flag == "true" || flag == "yes" || flag == "on";
}

inline int RecurrentPrefixLimit(const char *name, int fallback) {
    const char *value = std::getenv(name);
    if (!value || !*value) return fallback;
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value || *end) return fallback;
    return int(std::max(1L, std::min(long(std::numeric_limits<int>::max()), parsed)));
}

inline int RecurrentPrefixInterval(int pageLen) {
    int pages = RecurrentPrefixLimit("FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", 16);
    return int(std::min(1LL * pages * std::max(1, pageLen),
                        1LL * std::numeric_limits<int>::max()));
}
inline int RecurrentPrefixMaxPerRequest() {
    return RecurrentPrefixLimit("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", 4);
}
inline int RecurrentPrefixMaxRecords(int concurrency = 0) {
    int capacity = int(std::min(1LL * std::numeric_limits<int>::max(),
        std::max(8LL, 1LL * std::max(0, concurrency) * RecurrentPrefixMaxPerRequest())));
    return RecurrentPrefixLimit("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", capacity);
}

inline int RecurrentPrefixMinContextTokens() {
    const char *value = std::getenv("FASTLLM_PREFIX_CACHE_MIN_CONTEXT_TOKENS");
    if (!value || !*value) return 0;
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end == value || *end) return 0;
    return int(std::max(0L, std::min(long(std::numeric_limits<int>::max()), parsed)));
}

template<class Pointer, class Compatible>
typename Pointer::element_type *FindRecurrentPrefix(const std::vector<Pointer> &items,
        const std::vector<int> &tokens, int maxLength, int exactLength, Compatible compatible) {
    typename Pointer::element_type *best = nullptr;
    for (const auto &item : items) {
        auto *s = item.get();
        if (!s || s->cachedLen <= 0 || s->cachedLen > maxLength ||
            s->tokens.size() != size_t(s->cachedLen) || s->tokens.size() > tokens.size() ||
            (exactLength >= 0 && s->cachedLen != exactLength) ||
            !std::equal(s->tokens.begin(), s->tokens.end(), tokens.begin()) || !compatible(*s)) continue;
        if (!best || s->cachedLen > best->cachedLen ||
            (s->cachedLen == best->cachedLen && s->timestamp > best->timestamp)) best = s;
    }
    return best;
}

// Shared checkpoint ownership and branch-aware eviction, following Naive's
// prefix pool. Payloads remain model-specific and immutable after publication.
// Callers serialize access and retain one Entry while a request uses it.
template<class Snapshot>
class RecurrentPrefixStore {
public:
    using Entry = std::shared_ptr<Snapshot>;

    template<class Compatible>
    Entry Find(const std::vector<int> &tokens, int maxLength, int exactLength, Compatible compatible) {
        auto *best = FindRecurrentPrefix(items, tokens, maxLength, exactLength, compatible);
        if (!best) return {};
        best->timestamp = ++timestamp;
        for (const auto &item : items) if (item.get() == best) return item;
        return {};
    }

    struct Admission {
        bool (*canExtend)(const Snapshot &) = nullptr;
        bool (*retirePrevious)(const Snapshot &) = nullptr; // Idle entries of the same request.
        std::function<void()> prepare; // Publish model state after a slot is available.
    };

    // A shorter checkpoint that actually served a divergent request is useful
    // to future forks even after its original request has finished.
    void RecordRestore(const Entry &entry, const std::vector<int> &tokens) {
        if (!entry || tokens.size() <= entry->tokens.size()) return;
        for (const auto &later : items) {
            if (entry->requestId != later->requestId || later->cachedLen <= entry->cachedLen ||
                !std::equal(entry->tokens.begin(), entry->tokens.end(), later->tokens.begin())) continue;
            const size_t end = std::min(tokens.size(), later->tokens.size());
            if (!std::equal(tokens.begin() + entry->cachedLen, tokens.begin() + end,
                            later->tokens.begin() + entry->cachedLen)) {
                if (entry->forkRestores < std::numeric_limits<unsigned>::max()) ++entry->forkRestores;
                break;
            }
        }
    }

    // Replacements must contain at least the same model-specific state as an
    // equivalent existing checkpoint. Old readers keep their immutable payload.
    // A failed admission changes neither history nor the caller's held entry.
    bool Publish(Entry snapshot, Entry &held, int maxPerRequest, int maxRecords,
                 const Admission &policy = {}) {
        return Publish(std::move(snapshot), held, maxPerRequest, maxRecords,
            [](const Snapshot &, const Snapshot &) { return true; }, 0, policy);
    }

    template<class Equivalent>
    bool Publish(Entry snapshot, Entry &held, int maxPerRequest, int maxRecords,
                 Equivalent equivalent, int previousRollingLen = 0, const Admission &policy = {}) {
        if (!snapshot || snapshot->cachedLen <= 0 ||
            snapshot->tokens.size() != size_t(snapshot->cachedLen)) return false;
        for (auto &item : items) if (item->tokens == snapshot->tokens && equivalent(*item, *snapshot)) {
            if (snapshot->promptTail && item->promptTail && item.use_count() > 1) {
                item->timestamp = ++timestamp;
                held = item;
                return true;
            }
            if (policy.prepare) policy.prepare();
            snapshot->forkRestores = item->forkRestores;
            snapshot->timestamp = ++timestamp;
            item = snapshot;
            held = std::move(snapshot);
            if (policy.retirePrevious)
                EraseIdleIf([&](const Snapshot &old) {
                    return old.requestId == held->requestId && policy.retirePrevious(old);
                });
            return true;
        }
        const size_t capacity = std::max(1, maxRecords);
        const size_t requestLimit = std::max(1, maxPerRequest);
        std::vector<bool> owned(items.size()), related(items.size()), removed(items.size(), false);
        size_t requestCount = 0, count = items.size();
        // Keep a resumable boundary when publishing an exact-tail checkpoint.
        size_t keep = items.size();
        const bool exactTail = policy.canExtend && !policy.canExtend(*snapshot);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto &tokens = items[i]->tokens;
            size_t common = std::min(tokens.size(), snapshot->tokens.size());
            owned[i] = items[i]->requestId == snapshot->requestId;
            if (owned[i] && policy.retirePrevious && items[i].use_count() == 1 && policy.retirePrevious(*items[i])) {
                removed[i] = true;
                --count;
                continue;
            }
            const bool overlap = (!owned[i] || exactTail) && common &&
                std::equal(tokens.begin(), tokens.begin() + common, snapshot->tokens.begin());
            related[i] = owned[i] || overlap;
            requestCount += owned[i];
            if (exactTail && overlap && tokens.size() <= snapshot->tokens.size() &&
                policy.canExtend(*items[i]) && (keep == items.size() || tokens.size() > items[keep]->tokens.size()))
                keep = i;
        }
        // Prefer one demonstrated shared fork within the existing capacity.
        size_t shared = items.size();
        for (size_t i = 0; i < items.size(); ++i) if (items[i]->forkRestores &&
                (shared == items.size() || items[i]->forkRestores > items[shared]->forkRestores ||
                 (items[i]->forkRestores == items[shared]->forkRestores &&
                  items[i]->timestamp > items[shared]->timestamp))) shared = i;
        auto oldest = [&](const std::vector<bool> *eligible) {
            size_t best = items.size();
            for (size_t i = 0; i < items.size(); ++i) {
                if (i == keep || removed[i] || (eligible && !(*eligible)[i]) ||
                    (snapshot->rollingOutput && (items[i]->promptTail || i == shared)) ||
                    items[i].use_count() != 1 + int(items[i] == held)) continue;
                if (best == items.size() || (i != shared && (best == shared ||
                        items[i]->timestamp < items[best]->timestamp))) best = i;
            }
            return best;
        };
        auto remove = [&](size_t i) {
            removed[i] = true; --count;
            requestCount -= owned[i];
        };
        if (snapshot->rollingOutput && previousRollingLen > 0 && previousRollingLen < snapshot->cachedLen) {
            for (size_t i = 0; i < items.size(); ++i) {
                const auto &old = items[i];
                if (!removed[i] && owned[i] && i != shared && old->rollingOutput && !old->promptTail &&
                    old->cachedLen == previousRollingLen && old.use_count() == 1 &&
                    std::equal(old->tokens.begin(), old->tokens.end(), snapshot->tokens.begin())) {
                    remove(i);
                    break;
                }
            }
        }
        while (requestCount >= requestLimit) {
            size_t i = oldest(&owned);
            if (i == items.size()) {
                if (snapshot->rollingOutput || (keep < items.size() && owned[keep])) return false;
                break; // Other active forks own these entries.
            }
            remove(i);
        }
        while (count >= capacity) {
            // Retain older continuation boundaries while there is spare room.
            // Under pressure, reclaim this branch before unrelated tool waits.
            std::unordered_map<long long, size_t> latest, latestPrompt;
            for (size_t j = 0; j < items.size(); ++j) if (!removed[j]) {
                if (items[j]->promptTail) latestPrompt[items[j]->requestId] = j;
                auto entry = latest.emplace(items[j]->requestId, j);
                if (!entry.second && items[j]->cachedLen > items[entry.first->second]->cachedLen)
                    entry.first->second = j;
            }
            std::vector<bool> redundant(items.size(), true), redundantRelated = related;
            for (const auto &entry : latest) {
                redundant[entry.second] = false;
                redundantRelated[entry.second] = false;
            }
            for (const auto &entry : latestPrompt) {
                redundant[entry.second] = false;
                redundantRelated[entry.second] = false;
            }
            // Keep a previous boundary for forks while some other conversation
            // still has redundant history. Its final checkpoint remains protected.
            size_t i = oldest(&redundantRelated);
            if (i == items.size() || i == shared) i = oldest(&redundant);
            if (i == items.size() || i == shared) i = oldest(&related);
            if (i == items.size() || i == shared) i = oldest(nullptr);
            if (i == items.size()) return false;
            remove(i);
        }
        if (policy.prepare) policy.prepare();
        size_t kept = 0;
        for (size_t i = 0; i < items.size(); ++i) if (!removed[i]) {
            if (kept != i) items[kept] = std::move(items[i]);
            ++kept;
        }
        items.resize(kept);
        snapshot->timestamp = ++timestamp;
        items.push_back(snapshot);
        held = std::move(snapshot);
        return true;
    }

    // Make room in a bounded payload pool without invalidating active restores.
    // Reclaim this request's checkpoints before displacing other conversations.
    template<class Eligible>
    bool EvictIdle(const Snapshot &incoming, Eligible eligible) {
        return EvictIdle(incoming, eligible, [](const Snapshot &) { return true; });
    }

    template<class Eligible, class Reusable>
    bool EvictIdle(const Snapshot &incoming, Eligible eligible, Reusable reusable) {
        using Rank = std::pair<bool, int>;
        auto rank = [&](const Snapshot &s) { return Rank(reusable(s), s.cachedLen); };
        std::unordered_map<long long, Rank> keep;
        for (const auto &e : items)
            keep[e->requestId] = std::max(keep[e->requestId], rank(*e));
        auto victim = items.end();
        std::pair<int, long long> best;
        for (auto it = items.begin(); it != items.end(); ++it) {
            const auto &e = *it;
            if (e.use_count() != 1 || !eligible(*e)) continue;
            bool continuation = e->requestId == incoming.requestId ||
                (e->tokens.size() <= incoming.tokens.size() &&
                 std::equal(e->tokens.begin(), e->tokens.end(), incoming.tokens.begin()));
            // Preserve a boundary that can also resume a longer tool call.
            // A tail-only entry cannot supersede the last such boundary.
            const bool last = rank(*e) == keep.at(e->requestId);
            if (last && continuation && reusable(*e) && !reusable(incoming)) continue;
            // Prefer this branch, then redundant history. Even the last entry
            // of an unrelated request is reclaimable if it has no reader.
            const int priority = continuation ? 0 : (last ? 2 : 1);
            auto order = std::make_pair(priority, e->timestamp);
            if (victim == items.end() || order < best) {
                victim = it;
                best = order;
            }
        }
        if (victim == items.end()) return false;
        items.erase(victim);
        return true;
    }

    template<class Predicate>
    bool EraseIdleIf(Predicate discard) {
        size_t before = items.size();
        items.erase(std::remove_if(items.begin(), items.end(),
            [&](const Entry &item) { return item.use_count() == 1 && discard(*item); }), items.end());
        return items.size() != before;
    }

    template<class Visitor>
    void ForEach(Visitor visit) const {
        for (const auto &item : items) visit(static_cast<const Snapshot &>(*item));
    }

    size_t Size() const { return items.size(); }

private:
    std::vector<Entry> items;
    long long timestamp = 0;
};
}
#endif
