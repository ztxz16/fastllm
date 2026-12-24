#pragma once

#include "utils/draft_widths.h"

namespace fastllm {

struct NaiveDraftWidth {
    static constexpr int narrow = 3, wide = 7;
    static constexpr int widenAt = 128, narrowAt = 160, roundsToWiden = 8;

    static DraftWidths Tiers(int batch) {
        return {batch >= narrowAt ? narrow : wide, {wide, narrow}};
    }

    int Next(int current, int batch) {
        const auto allowed = Tiers(batch);
        if (batch > widenAt) lowRounds = 0;
        else if (lowRounds < roundsToWiden) ++lowRounds;
        return lowRounds == roundsToWiden || !allowed.Contains(current) ? allowed.Max() : current;
    }

private:
    int lowRounds = 0;
};

} // namespace fastllm
