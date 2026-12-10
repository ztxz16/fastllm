#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace fastllm {
// Physical host indices are independent of logical (table, expert) ids.
// A negative home encodes the sole GPU copy as ~slot. The cache tail is
// ordinary replaceable storage, never the sole copy of a bypassed expert.
struct MoeExchangePlan {
    std::vector<int32_t> homes, owners;

    bool Init(int tables, int experts, int slots, int topk, int limit) {
        if (tables < 1 || experts < 1 || tables > std::numeric_limits<int>::max() / experts ||
            topk < 1 || topk > experts || slots > tables * experts || slots <= topk || limit < 1)
            return false;
        const int exclusive = std::min(slots - topk, limit);
        homes.resize(tables * experts);
        owners.resize(exclusive);
        // Distribute seed slots over layers. Normal cache replacement adapts
        // these initial choices to the prompt without an external profile.
        for (int key = 0; key < tables * experts; ++key) {
            int slot = (key % experts) * tables + key / experts;
            homes[key] = slot < exclusive ? ~slot : key;
            if (slot < exclusive) owners[slot] = key;
        }
        return true;
    }

    // Validate one-to-one ownership before returning allocations to tensors.
    bool Valid(const std::vector<int32_t> &current, const std::vector<int32_t> &keys) const {
        if (current.size() != homes.size() || keys.size() != owners.size()) return false;
        std::vector<bool> used(homes.size(), false);
        std::size_t gpu = 0;
        for (std::size_t key = 0; key < current.size(); ++key) {
            int home = current[key];
            if (home < 0) {
                if (std::size_t(~home) >= keys.size() || keys[~home] != int(key)) return false;
                ++gpu;
            } else {
                if (std::size_t(home) >= homes.size() || homes[home] < 0 || used[home]) return false;
                used[home] = true;
            }
        }
        return gpu == owners.size();
    }
};
}
