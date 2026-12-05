#ifndef FASTLLM_QWEN3_5_PAGED_CACHE_H
#define FASTLLM_QWEN3_5_PAGED_CACHE_H

#include <algorithm>
#include <cstddef>
#include <unordered_set>
#include <vector>

namespace fastllm {
    // Preserve release order and repeated references, including copy-on-write pages.
    inline std::vector<int> Qwen35ReleasedPageSuffix(
            std::vector<int>::const_iterator first, std::vector<int>::const_iterator last,
            std::vector<int>::const_iterator keepBegin, std::vector<int>::const_iterator keepEnd) {
        if (first == last) return {};
        if (last - first == 1) {
            return std::find(keepBegin, keepEnd, *first) == keepEnd
                ? std::vector<int>{*first} : std::vector<int>{};
        }
        std::unordered_set<int> keep(keepBegin, keepEnd);
        std::vector<int> released;
        released.reserve(last - first);
        for (; first != last; ++first) {
            if (keep.count(*first) == 0) released.push_back(*first);
        }
        return released;
    }

    inline std::vector<int> Qwen35UnreferencedPages(
            const std::vector<int> &current, const std::vector<int> &retained) {
        auto first = std::mismatch(current.begin(), current.end(), retained.begin(), retained.end()).first;
        return Qwen35ReleasedPageSuffix(first, current.end(), retained.begin(), retained.end());
    }

    // Verification already identified the retained prefix. Avoid copying or comparing it.
    inline std::vector<int> Qwen35UnreferencedPages(const std::vector<int> &current, std::size_t retained) {
        auto middle = current.begin() + retained;
        return Qwen35ReleasedPageSuffix(middle, current.end(), current.begin(), middle);
    }
}

#endif
