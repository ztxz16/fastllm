#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace fastllm {
namespace dflash {

inline bool DFlashBlockVerificationEnabled() {
    static const bool enabled = []() {
        const char *e = std::getenv("FASTLLM_DFLASH_BLOCK_VERIFY");
        return !(e && e[0] == '0');
    }();
    return enabled;
}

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
    if (steps > 1 && steps <= 32 && DFlashBlockVerificationEnabled()) {
        // Exact Sun et al. (ICLR 2025) Block Verification for sparse top-k/top-p target + sparse draft.
        // Mathematically guarantees exact joint target distribution prod_i p_i(y_i) while maximizing E[accepted].
        double c[33];
        c[0] = 1.0;
        for (int row = 0; row < steps; ++row) {
            const int *ids = candidateIds + row * proposalWidth;
            const float *probs = candidateProbabilities + row * proposalWidth;
            const int token = proposal[row];
            double p = 0.0;
            for (int i = 0; i < count[row]; ++i) {
                if (targetIds[row][i] == token) { p = double(targetP[row][i]); break; }
            }
            double q = 0.0;
            for (int j = 0; j < proposalWidth; ++j) {
                if (ids[j] == token) q += double(probs[j]);
            }
            c[row + 1] = (q > 0.0 && c[row] > 0.0) ? std::min(1.0, c[row] * (p / q)) : 0.0;
        }
        double w[33];
        w[steps] = c[steps];
        double rem = std::max(0.0, 1.0 - w[steps]);
        for (int row = steps - 1; row >= 0; --row) {
            const int *ids = candidateIds + row * proposalWidth;
            const float *probs = candidateProbabilities + row * proposalWidth;
            double overlap = 0.0;
            for (int i = 0; i < count[row]; ++i) {
                const int tok = targetIds[row][i];
                double qTok = 0.0;
                for (int j = 0; j < proposalWidth; ++j) {
                    if (ids[j] == tok) qTok += double(probs[j]);
                }
                if (qTok > 0.0) {
                    overlap += std::min(qTok, c[row] * double(targetP[row][i]));
                }
            }
            const double z = std::max(0.0, c[row] - overlap);
            const double d = std::max(z, 1.0 - overlap);
            const double wi = (d > 0.0) ? rem * (z / d) : 0.0;
            w[row] = wi;
            rem = std::max(0.0, rem - wi);
        }
        const double u = double(draw());
        double cum = 0.0;
        int acceptLen = -1;
        for (int k = 0; k <= steps; ++k) {
            cum += w[k];
            if (u < cum) { acceptLen = k; break; }
        }
        if (acceptLen < 0) {
            acceptLen = steps;
            for (int k = steps; k >= 0; --k) {
                if (w[k] > 0.0) { acceptLen = k; break; }
            }
        }
        for (int row = 0; row < acceptLen; ++row) {
            output[row] = proposal[row];
        }
        if (acceptLen == steps) {
            output[steps] = sample(targetIds[steps], targetP[steps], count[steps]);
            return steps;
        }
        const int row = acceptLen;
        const int *ids = candidateIds + row * proposalWidth;
        const float *probs = candidateProbabilities + row * proposalWidth;
        float residual[Capacity];
        double sum = 0.0;
        for (int i = 0; i < count[row]; ++i) {
            const int tok = targetIds[row][i];
            double qTok = 0.0;
            for (int j = 0; j < proposalWidth; ++j) {
                if (ids[j] == tok) qTok += double(probs[j]);
            }
            const double r = std::max(0.0, c[row] * double(targetP[row][i]) - qTok);
            residual[i] = float(r);
            sum += r;
        }
        const float *weights = targetP[row];
        if (sum > 1.0e-12) {
            const double inverse = 1.0 / sum;
            for (int i = 0; i < count[row]; ++i) residual[i] = float(double(residual[i]) * inverse);
            weights = residual;
        }
        output[row] = sample(targetIds[row], weights, count[row]);
        return row;
    }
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
