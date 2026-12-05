#pragma once

#include <algorithm>
#include <cmath>

namespace fastllm {
namespace dflash {

// Scores arrive in descending order after top-k, including all cutoff ties.
template<class Score>
inline int FilterTopP(int count, float topP, Score score, float *probability) {
    const float maximum = score(0);
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        probability[i] = std::exp(score(i) - maximum);
        sum += probability[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) return 0;
    const float inverse = 1.0f / sum;
    for (int i = 0; i < count; ++i) probability[i] *= inverse;
    if (topP >= 1.0f) return count;

    int keep = 0;
    float mass = 0.0f;
    do {
        mass += probability[keep++];
    } while (keep < count && mass < topP);
    const float boundary = probability[keep - 1];
    while (keep < count && probability[keep] == boundary) mass += probability[keep++];
    const float inverseMass = 1.0f / mass;
    for (int i = 0; i < keep; ++i) probability[i] *= inverseMass;
    return keep;
}

// One request. The last target row supplies the bonus when all proposals pass.
template<int Capacity, class Draw>
inline int RejectProposals(int steps, int proposalWidth, const int *proposal,
        const int *candidateIds, const float *candidateProbabilities,
        const int *count, const int (*targetIds)[Capacity], const float (*targetP)[Capacity],
        int *output, Draw draw) {
    auto sample = [&](const int *ids, const float *probabilities, int n) {
        const float u = draw();
        float cumulative = 0.0f;
        for (int i = 0; i < n; ++i) {
            cumulative += probabilities[i];
            if (u < cumulative) return ids[i];
        }
        return ids[n - 1];
    };
    for (int row = 0; row < steps; ++row) {
        const int *ids = candidateIds + row * proposalWidth;
        const float *probabilities = candidateProbabilities + row * proposalWidth;
        auto draftProbability = [&](int token) {
            float probability = 0.0f;
            for (int j = 0; j < proposalWidth; ++j) {
                if (ids[j] == token) probability += probabilities[j];
            }
            return probability;
        };
        const int token = proposal[row];
        float p = 0.0f;
        for (int i = 0; i < count[row]; ++i) {
            if (targetIds[row][i] == token) { p = targetP[row][i]; break; }
        }
        const float q = draftProbability(token);
        const float u = draw();
        if (q > 0.0f && u * q < p) {
            output[row] = token;
            continue;
        }
        float residual[Capacity], sum = 0.0f;
        for (int i = 0; i < count[row]; ++i) {
            residual[i] = std::max(0.0f, targetP[row][i] - draftProbability(targetIds[row][i]));
            sum += residual[i];
        }
        const float *weights = targetP[row];
        if (sum > 1.0e-12f) {
            const float inverse = 1.0f / sum;
            for (int i = 0; i < count[row]; ++i) residual[i] *= inverse;
            weights = residual;
        }
        output[row] = sample(targetIds[row], weights, count[row]);
        return row;
    }
    output[steps] = sample(targetIds[steps], targetP[steps], count[steps]);
    return steps;
}

} // namespace dflash
} // namespace fastllm
