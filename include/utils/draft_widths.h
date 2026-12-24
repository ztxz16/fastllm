#pragma once

#include <algorithm>
#include <array>

namespace fastllm {

// Proposal counts exclude the mandatory target row. The same bounded set
// drives graph planning, memory accounting and dispatch. Zero means decode.
class DraftWidths {
    int values[5] = {};
    int count = 0;

public:
    // Model policies list tiers in descending order. Clamp to the user's
    // budget, keeping only distinct positive widths.
    DraftWidths(int limit, std::array<int, 5> tiers) {
        for (int tier : tiers) {
            int k = std::min(limit, tier);
            if (k > 0 && (!count || k < values[count - 1])) values[count++] = k;
        }
    }
    const int *begin() const { return values; }
    const int *end() const { return values + count; }
    int Max() const { return values[0]; }
    int Min() const { return count ? values[count - 1] : 0; }
    // Clip temporary resource limits without admitting a new graph shape.
    template<class Fits>
    int Fitting(int cap, Fits fits) const {
        for (int k : *this)
            if (k <= cap && fits(k)) return k;
        return 0;
    }
    bool Contains(int width) const { return std::find(begin(), end(), width) != end(); }
    static DraftWidths Block(int limit) {
        return {limit, {limit, std::max(2, limit / 2), 1}};
    }
};

} // namespace fastllm
