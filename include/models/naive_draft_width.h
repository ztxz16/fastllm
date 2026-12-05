#pragma once

namespace fastllm {

struct NaiveDraftWidth {
    static constexpr int narrow = 3, wide = 7;
    static constexpr int widenAt = 128, narrowAt = 160, roundsToWiden = 8;

    int Next(int current, int batch) {
        if (batch > widenAt) {
            lowRounds = 0;
            return batch >= narrowAt ? narrow : current;
        }
        if (lowRounds < roundsToWiden) ++lowRounds;
        return lowRounds == roundsToWiden ? wide : current;
    }

private:
    int lowRounds = 0;
};

} // namespace fastllm
