#include "utils/recurrent_prefix_cache.h"
#include <iostream>
#include <stdexcept>

using namespace fastllm;
struct Snapshot : RecurrentPrefixKey { bool draft = false; };
static void Check(bool ok) { if (!ok) throw std::runtime_error("prefix checkpoint invariant failed"); }

static std::shared_ptr<Snapshot> Make(std::vector<int> tokens, long long owner, bool draft = false) {
    auto s = std::make_shared<Snapshot>();
    s->cachedLen = tokens.size(); s->tokens = std::move(tokens);
    s->requestId = owner; s->draft = draft;
    return s;
}

static void SharedOwnership() {
    RecurrentPrefixStore<Snapshot> store;
    using Entry = RecurrentPrefixStore<Snapshot>::Entry;
    auto find = [&](std::vector<int> tokens, bool draft = false) {
        return store.Find(tokens, tokens.size(), -1, [&](const Snapshot &s) { return !draft || s.draft; });
    };
    Entry first, second, third;
    Check(store.Publish(Make({1, 2}, 1), first, 4, 2));
    Check(store.Publish(Make({9, 8}, 2), second, 4, 2));
    Check(!store.Publish(Make({3, 4}, 3), third, 4, 2));
    Check(!third && store.Size() == 2 && find({1, 2}) == first && find({9, 8}) == second);
    auto fork = first;
    Check(!store.Publish(Make({1, 2, 3}, 4), first, 4, 2));
    Check(first == fork && first->tokens == std::vector<int>({1, 2}));
    fork.reset();
    Check(store.Publish(Make({1, 2, 3}, 4), first, 4, 2));
    Check(first->cachedLen == 3 && find({9, 8}) == second);
    fork = first;
    Check(store.Publish(Make({1, 2, 3}, 5, true), first, 4, 2));
    Check(find({1, 2, 3}, true) == first && !fork->draft && fork != first);
    Check(!find({1, 2, 7})); // A recurrent checkpoint cannot be sliced.
    second.reset();
    Check(store.Publish(Make({3, 4}, 6), third, 4, 2));
    Check(!find({9, 8}) && find({1, 2, 3}) == first);
}

static void DistinctPayloadsAndIdleConversations() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto publish = [&](std::vector<int> tokens, int owner, bool draft = false) {
        Check(store.Publish(Make(tokens, owner, draft), held, 4, 4,
            [](const Snapshot &a, const Snapshot &b) { return a.draft == b.draft; }));
        held.reset();
    };
    publish({1, 2}, 1);
    publish({1, 2}, 1, true);
    Check(store.Size() == 2 && store.Find({1, 2}, 2, 2, [](const Snapshot &s) { return s.draft; }));
    publish({2, 1}, 2);
    publish({2, 1, 2}, 2);
    publish({3, 1}, 3);
    publish({4, 1}, 4);
    for (int i = 1; i <= 4; ++i) {
        auto tokens = i == 1 ? std::vector<int>{1, 2} : std::vector<int>{i, 1, 2};
        Check(bool(store.Find(tokens, tokens.size(), -1, [](const Snapshot &) { return true; })));
    }
    Check(store.Find({2, 1, 2}, 3, 3, [](const Snapshot &) { return true; }) != nullptr);
}

static void PreservePrecedingBoundaryForFork() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto publish = [&](std::vector<int> tokens, int owner) {
        Check(store.Publish(Make(tokens, owner), held, 4, 4));
        held.reset();
    };
    publish({1}, 1);
    publish({1, 2}, 1);
    publish({1, 2, 3}, 1);
    publish({9}, 2);
    publish({9, 8}, 2);
    auto any = [](const Snapshot &) { return true; };
    Check(store.Find({9, 7}, 2, 1, any) != nullptr);
    Check(store.Find({1, 2, 3}, 3, 3, any) != nullptr);
}

static void RollingConversations() {
    for (int count : {2, 13, 64, 400}) {
        RecurrentPrefixStore<Snapshot> store;
        using Entry = RecurrentPrefixStore<Snapshot>::Entry;
        std::vector<std::vector<int>> prompts(count);
        long long owner = 0;
        auto find = [&](const std::vector<int> &tokens) {
            return store.Find(tokens, tokens.size(), -1, [](const Snapshot &) { return true; });
        };
        for (int i = 0; i < count; ++i) {
            // Share a system prefix but diverge before the first checkpoint.
            prompts[i] = {1, 2, 100 + i};
            Entry held;
            ++owner;
            for (int chunk = 0; chunk < 4; ++chunk) {
                prompts[i].push_back(7);
                Check(store.Publish(Make(prompts[i], owner), held, 4, count * 4));
            }
        }
        // A fast conversation advances repeatedly while others wait on tools.
        for (int round = 0; round < 16; ++round) {
            auto held = find(prompts.back());
            Check(held && held->cachedLen == int(prompts.back().size()));
            ++owner;
            for (int chunk = 0; chunk < 4; ++chunk) {
                prompts.back().push_back(8);
                Check(store.Publish(Make(prompts.back(), owner), held, 4, count * 4));
            }
            for (int i = 0; i + 1 < count; ++i) {
                auto idle = find(prompts[i]);
                Check(idle && idle->cachedLen == int(prompts[i].size()));
            }
            Check(store.Size() <= size_t(count * 4));
        }
        // Returning requests acquire independent holds before any one advances.
        std::vector<Entry> active;
        for (const auto &prompt : prompts) active.push_back(find(prompt));
        for (int i = 0; i < count; ++i) {
            prompts[i].push_back(11);
            Check(store.Publish(Make(prompts[i], ++owner), active[i], 4, count * 4));
            Check(active[i]->cachedLen == int(prompts[i].size()));
        }
        std::cout << "rolling conversations=" << count << " rounds=16 idle_hits=" << count - 1 << "\n";
    }
}

static void PayloadPressure() {
    RecurrentPrefixStore<Snapshot> store;
    std::shared_ptr<Snapshot> held, pinned;
    auto admit = [&](int token, int owner, bool gpu) {
        Check(store.Publish(Make({token}, owner, gpu), held, 4, 8));
        held.reset();
    };
    admit(1, 1, true);
    admit(2, 2, true);
    admit(3, 2, true);
    admit(4, 2, false);
    auto gpu = [](const Snapshot &s) { return s.draft; };
    pinned = store.Find({2}, 1, 1, gpu);
    auto incoming = Make({5}, 2);
    Check(store.EvictIdle(*incoming, gpu));
    Check(!store.Find({3}, 1, 1, gpu) && store.Find({1}, 1, 1, gpu));
    auto reader = store.Find({1}, 1, 1, gpu);
    Check(!store.EvictIdle(*incoming, gpu) && store.Size() == 3 && pinned);
    reader.reset();
    Check(store.Publish(Make({1, 5}, 1, true), held, 4, 8));
    held.reset();
    Check(store.EvictIdle(*incoming, gpu));
    Check(!store.Find({1}, 1, 1, gpu) && store.Find({1, 5}, 2, 2, gpu));
    Check(store.EvictIdle(*incoming, gpu)); // Last idle history of a completed request.
    Check(!store.EvictIdle(*incoming, gpu) && pinned);
}

static void KeepExtendableCheckpoint() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto any = [](const Snapshot &) { return true; };
    auto regular = [](const Snapshot &s) { return s.cachedLen % 2 == 0; };
    for (int owner : {1, 2}) {
        Check(store.Publish(Make({owner, 0}, owner), held, 4, 8));
        Check(store.Publish(Make({owner, 0, 1}, owner), held, 4, 8));
    }
    held.reset();
    auto tail = Make({1, 0, 9}, 1);
    Check(store.EvictIdle(*tail, any, regular));
    Check(store.EvictIdle(*tail, any, regular));
    auto reader = store.Find({2, 0}, 2, 2, any);
    Check(!store.EvictIdle(*tail, any, regular));
    Check(store.Find({1, 0}, 2, 2, any) && store.Find({2, 0}, 2, 2, any));
    Check(store.EvictIdle(*Make({1, 0, 1, 2}, 1), any, regular));
    Check(!store.Find({1, 0}, 2, 2, any) && store.Find({2, 0}, 2, 2, any));
}

static void FullRecordTable() {
    RecurrentPrefixStore<Snapshot> store;
    std::shared_ptr<Snapshot> held;
    auto any = [](const Snapshot &) { return true; };
    auto regular = [](const Snapshot &s) { return s.cachedLen % 2 == 0; };
    int published = 0;
    RecurrentPrefixStore<Snapshot>::Admission policy{regular, nullptr, [&] { ++published; }};
    for (int owner : {1, 2, 3}) {
        Check(store.Publish(Make({owner, 0}, owner), held, 4, 3, policy));
        held.reset();
    }
    auto reader = store.Find({1, 0}, 2, 2, any);
    // An off-grid end must leave the preceding regular checkpoint available.
    Check(store.Publish(Make({3, 0, 1}, 3), held, 4, 3, policy));
    Check(store.Find({3, 0, 9}, 3, 2, any) != nullptr);
    Check(store.Find({1, 0}, 2, 2, any) == reader && !store.Find({2, 0}, 2, 2, any));
    RecurrentPrefixStore<Snapshot> single;
    Check(single.Publish(Make({4, 0}, 4), held, 1, 1, policy));
    Check(!single.Publish(Make({4, 0, 1}, 4), held, 1, 1, policy));
    Check(published == 5);
    Check(single.Size() == 1 && single.Find({4, 0}, 2, 2, any) == held);
}

static void PublishRollingCheckpoint() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto any = [](const Snapshot &) { return true; };
    auto rolling = [](const Snapshot &s) { return s.cachedLen % 2 == 1; };
    Check(store.Publish(Make({1}, 1), held, 3, 3));
    held.reset();
    Check(store.Publish(Make({1, 2}, 1), held, 3, 3));
    auto boundary = held;
    RecurrentPrefixStore<Snapshot>::Admission policy{nullptr, rolling, [] { throw std::runtime_error("prepare"); }};
    bool threw = false;
    try { store.Publish(Make({1, 2, 3}, 1), held, 3, 3, policy); }
    catch (const std::runtime_error &) { threw = true; }
    Check(threw && held == boundary && store.Find({1}, 1, 1, any));
    policy.prepare = {};
    Check(store.Publish(Make({1, 2, 3}, 1), held, 3, 3, policy));
    Check(!store.Find({1}, 1, 1, any) && store.Find({1, 2}, 2, 2, any) == boundary);
}

static void RetainSpareHistory() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    std::vector<int> tokens{1};
    for (int request = 1; request <= 3; ++request) {
        for (int checkpoint = 0; checkpoint < 2; ++checkpoint) {
            tokens.push_back(2);
            Check(store.Publish(Make(tokens, request), held, 2, 16));
        }
    }
    Check(store.Size() == 6);
    Check(store.Find({1, 2}, 2, 2, [](const Snapshot &) { return true; }) != nullptr);
}

static void SharedForkAndRollingOutput() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto compatible = [](const Snapshot &) { return true; };
    auto equiv = [](const Snapshot &, const Snapshot &) { return true; };
    auto publish = [&](std::vector<int> tokens, int owner, bool rolling = false, int previous = 0) {
        auto entry = Make(std::move(tokens), owner);
        entry->rollingOutput = rolling;
        Check(store.Publish(std::move(entry), held, 4, 4, equiv, previous));
        held.reset();
    };
    publish({1}, 1);
    publish({1, 2}, 1);
    auto shared = store.Find({1, 3}, 2, -1, compatible);
    store.RecordRestore(shared, {1, 2, 4});
    Check(shared->forkRestores == 0);
    store.RecordRestore(shared, {1, 3});
    Check(shared->forkRestores == 1);
    shared.reset();
    publish({1, 2, 3}, 1, true);
    publish({1, 2, 3, 4}, 1, true, 3);
    Check(store.Size() == 3 && !store.Find({1, 2, 3}, 3, 3, compatible));
    for (int owner = 2; owner < 10; ++owner) publish({owner, 7}, owner);
    Check(store.Size() == 4 && store.Find({1, 9}, 2, -1, compatible)->cachedLen == 1);
}

static void RollingCheckpointOnlySupersedesItsAncestor() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held;
    auto publish = [&](std::vector<int> tokens, bool rolling, int previous = 0) {
        auto entry = Make(std::move(tokens), 1);
        entry->promptTail = !rolling;
        entry->rollingOutput = rolling;
        Check(store.Publish(std::move(entry), held, 8, 8,
                [](const Snapshot &, const Snapshot &) { return true; }, previous));
        held.reset();
    };
    publish({7, 8}, true);
    publish({1, 2}, false);
    publish({1, 2, 3}, true, 2);
    publish({1, 2, 3, 4}, true, 3);
    auto any = [](const Snapshot &) { return true; };
    auto other = store.Find({7, 8}, 2, 2, any);
    Check(other && store.Find({1, 2}, 2, 2, any) && !store.Find({1, 2, 3}, 3, 3, any));
    store.RecordRestore(other, {7, 8, 9});
    Check(other->forkRestores == 0);
}

static void KeepPromptWhenOutputForks() {
    RecurrentPrefixStore<Snapshot> store;
    RecurrentPrefixStore<Snapshot>::Entry held, active;
    auto tail = Make({1, 2}, 7);
    tail->promptTail = true;
    Check(store.Publish(std::move(tail), active, 3, 3));
    auto same = Make({1, 2}, 8);
    same->promptTail = true;
    Check(store.Publish(std::move(same), held, 3, 3));
    Check(held == active);
    auto output = Make({1, 2, 3}, 7);
    output->rollingOutput = true;
    Check(!store.Publish(output, held, 1, 1));
    Check(store.Publish(std::move(output), held, 3, 3));
    held.reset();
    for (int i = 2; i < 10; ++i) {
        auto other = Make({i, 0}, 10 + i);
        other->promptTail = true;
        Check(store.Publish(std::move(other), held, 3, 3));
        held.reset();
    }
    Check(store.Find({1, 2, 9}, 3, -1, [](const Snapshot &) { return true; }) == active);
    Check(store.Size() == 3);
}

int main() {
    std::vector<std::unique_ptr<Snapshot>> items;
    auto add = [&](std::vector<int> tokens, long long owner, long long time, bool draft = false) {
        auto s = std::make_unique<Snapshot>();
        s->tokens = tokens; s->cachedLen = tokens.size();
        s->requestId = owner; s->timestamp = time; s->draft = draft;
        items.push_back(std::move(s));
    };
    auto find = [&](std::vector<int> tokens, int limit, int exact = -1, bool draft = false) {
        return FindRecurrentPrefix(items, tokens, limit, exact,
            [&](const Snapshot &s) { return !draft || s.draft; });
    };
    add({1, 2}, 1, 1, true);
    add({1, 2, 3, 4}, 1, 2);
    Check(find({1, 2, 3, 4, 5}, 5)->cachedLen == 4);
    Check(find({1, 2, 3, 9}, 4)->cachedLen == 2); // Never slice the four-token state.
    Check(find({1, 2, 3, 4}, 4, -1, true)->cachedLen == 2);
    Check(!find({1, 2, 3, 4}, 3, 3));
    Check(!find({8, 2, 3, 4}, 4));
    Check(!find({1}, 4));
    add({1, 2, 3, 4}, 2, 3);
    Check(find({1, 2, 3, 4}, 4)->timestamp == 3);
    items.back()->cachedLen = 3; // Incomplete metadata must fail closed.
    Check(find({1, 2, 3, 4}, 4)->timestamp == 2);
    setenv("FASTLLM_PREFIX_CACHE", "FALSE", 1);
    Check(!RecurrentPrefixCacheEnabled());
    unsetenv("FASTLLM_PREFIX_CACHE");
    Check(RecurrentPrefixCacheEnabled());
    setenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", "16", 1);
    Check(RecurrentPrefixInterval(16) == 256);
    setenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", "999999999999999999", 1);
    Check(RecurrentPrefixInterval(256) > 0);
    unsetenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS");
    unsetenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST");
    Check(RecurrentPrefixMaxRecords() == 8 && RecurrentPrefixMaxRecords(13) == 52);
    setenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", "6", 1);
    Check(RecurrentPrefixMaxRecords() == 8 && RecurrentPrefixMaxRecords(13) == 78);
    setenv("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "3", 1);
    Check(RecurrentPrefixMaxRecords(13) == 3);
    KeepExtendableCheckpoint();
    FullRecordTable();
    PublishRollingCheckpoint();
    PayloadPressure();
    SharedOwnership();
    PreservePrecedingBoundaryForFork();
    RollingConversations();
    DistinctPayloadsAndIdleConversations();
    RetainSpareHistory();
    SharedForkAndRollingOutput();
    RollingCheckpointOnlySupersedesItsAncestor();
    KeepPromptWhenOutputForks();
    std::cout << "PASS recurrent prefix matching, compatibility and eviction" << std::endl;
}
