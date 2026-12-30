#pragma once
#include "nano.h"
#include "shape.h"
#include "utils/adaptive_draft.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace fastllm::mistral5 {

// Adaptive greedy verification shares a small target pass across requests.
// Keep a prefix per lane. Additional rows get more expensive as the batch
// grows, so rank by the probability of reaching the end of that prefix.
class BatchDraft {
public:
    static constexpr int SmallLanes = 6;
    static constexpr int RegularLanes = 48;
    static constexpr int laneLimit(int workspace) {
        return workspace >= MaxVerifyRows ? MaxDecodeBatch : RegularLanes;
    }
    // Above four lanes only one extra row per request can be verified.
    static constexpr int pitch(int batch, int depth) { return batch > MaxUniformDraftBatch ? 1 : depth; }
    static constexpr int maxRows(int batch) {
        if (batch <= SmallLanes) return batch > MaxUniformDraftBatch ? 9 : 8;
        // Keep the largest verification grids on full 16-row tiles.
        // Allocate 17..31 proposals for 49..63 requests, 32 for 64.
        if (batch > RegularLanes) return batch == MaxDecodeBatch ? MaxVerifyRows : WideVerifyRows;
        if (batch > 24) return batch + 16;
        return batch + std::min({batch, batch <= 14 ? 8 : 12, 32 - batch});
    }
    static constexpr int rollbackRows(int lanes, int depth) {
        if (!depth) return 0;
        // Uniform verification uses depth slots per lane. Small selective
        // batches address slots by lane, wide batches by proposal rank.
        int rows = std::max(std::min(lanes, MaxUniformDraftBatch) * depth, std::min(lanes, SmallLanes));
        // Account for shrinking batches. 49 lanes need more slots than 63.
        for (int n = SmallLanes + 1; n <= lanes; ++n) rows = std::max(rows, maxRows(n) - n);
        return rows;
    }
    static constexpr int maxDepth(int batch) { return batch > MaxUniformDraftBatch ? 1 : 2; }
private:
    int lanes, remaining;
    float score[MaxDecodeBatch]{};
public:
    int lengths[MaxDecodeBatch]{};
    int width = 0;

    explicit BatchDraft(int batch) : lanes(batch), remaining(maxRows(batch) - batch) {}

    bool extend(int step, const float *peaks, const int *accepted = nullptr) {
        // A fixed row count on wide batches lets different winning lanes
        // reuse the same graph. Small batches can vary the prefix length.
        const float cutoff = lanes > SmallLanes ? 0.f : lanes > MaxUniformDraftBatch ? 0.60f :
                             (step ? 0.50f : 0.45f) + (lanes - 3) * 0.09f;
        // Prefer a lagging lane for similar peaks. Bound the bonus when
        // requests enter at different times, independently of prompt length.
        const int lead = accepted ? *std::max_element(accepted, accepted + lanes) : 0;
        for (int i = 0; i < lanes; ++i) {
            score[i] = step ? score[i] * peaks[i] : peaks[i];
            if (accepted) score[i] += std::min(lead - accepted[i], 16) / 64.f;
        }

        float best = 0;
        while (remaining > 0) {
            int lane = -1;
            for (int i = 0; i < lanes; ++i) {
                if (lengths[i] != step) continue;
                if (lane < 0 || score[i] > score[lane]) lane = i;
            }
            // Keep the strongest first proposal even if all peaks are low.
            if (lane < 0 || (width && score[lane] < cutoff)) break;
            best = std::max(best, score[lane]);
            ++lengths[lane];
            --remaining;
            width = step + 1;
        }
        // A second full draft pass pays off only for confident small batches.
        return step + 1 < maxDepth(lanes) && remaining > 0 && best >= 0.90f;
    }
};

} // namespace fastllm::mistral5
