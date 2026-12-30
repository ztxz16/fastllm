#pragma once

#include "draft_widths.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace fastllm {

// Compare time per committed token at each concurrency, including proposal
// and rollback. Ignore the first sample for each path (graph construction).
struct DraftPathCost {
    struct Sample {
        double ms = 0, output = 0;
        int count = 0;
        void observe(double elapsed, int tokens, bool single) {
            if (++count == 1) return;
            if (single) {
                // A long, successful round commits more tokens. Average the
                // two totals separately so one rejection has the right weight.
                double weight = count <= 5 ? 1.0 / (count - 1) : 0.125;
                if (ms) elapsed = std::min(elapsed, 2 * ms);
                ms += weight * (elapsed - ms);
                output += weight * (tokens - output);
                return;
            }
            double value = elapsed / tokens;
            if (count <= 4) ms = ms ? std::min(ms, value) : value;
            else ms += 0.2 * (std::min(value, 2 * ms) - ms);
        }
    } plain, speculative;

    bool usePlain(bool single) const {
        if (plain.count < 3) return true;
        if (speculative.count < 4) return false;
        // Probe the other path periodically as content and acceptance change.
        if (single) {
            // Re-evaluate soon when code follows low-acceptance prose.
            int round = plain.count + speculative.count;
            if (plain.ms * speculative.output < speculative.ms) return round % 5 != 0;
            return round % 64 == 0;
        }
        bool preferPlain = plain.ms < speculative.ms;
        return (plain.count + speculative.count) % 32 ? preferPlain : !preferPlain;
    }
};

// Per-request history for parallel drafters. Each entry is conditional on the
// previous candidates having passed verification. A short successful round
// tells us nothing about the next position. Let stale estimates recover.
class DraftHistory {
    std::vector<double> acceptance;
    // Fallback for rarely reached positions. A constant high prior at every
    // unseen position badly overprices long suffixes on high-entropy text.
    double hits = 3.2, trials = 4.0;

public:
    void Observe(int proposed, int accepted) {
        if (proposed <= 0 || accepted < 0 || accepted > proposed) return;
        const double prior = hits / trials;
        if (int(acceptance.size()) < proposed) acceptance.resize(proposed, prior);
        for (int i = 0; i < int(acceptance.size()); ++i) {
            if (i < proposed && i <= accepted)
                acceptance[i] += 0.25 * (double(i < accepted) - acceptance[i]);
            else
                acceptance[i] += 0.05 * (prior - acceptance[i]);
        }
        // Count only the accepted prefix and the first rejection.
        hits = 0.875 * hits + accepted;
        trials = 0.875 * trials + std::min(proposed, accepted + 1);
    }

    double Probability(int index) const {
        return index < int(acceptance.size()) ? acceptance[index] : hits / trials;
    }
};

// One owner per execution shape (model, draft algorithm and live batch size).
// The caller supplies wall times in milliseconds. No device or sampler state
// is owned here. A window counts proposals, excluding the mandatory target row.
class AdaptiveDraftWindow {
    double fallbackSlope = 0.05;
    static constexpr double residualAgeDecay = 0.996;
    static constexpr int maxResidualAge = 512;
    static constexpr double continuationAgeDecay = 0.975;
    static constexpr int maxContinuationAge = 256;
    static constexpr int warmupSamples = 3;
    static constexpr int numBins = 6;

    // Keep all cold observations in absolute milliseconds. Different widths
    // can finish warming up in a different order from their first appearance.
    struct Warmup {
        int samples = 0;
        int highStreak = 0;
        bool Known() const { return samples >= warmupSamples; }
        void Record(double elapsed, double &fastest) {
            fastest = samples ? std::min(fastest, elapsed) : elapsed;
            ++samples;
        }
        bool Transient(bool high) {
            highStreak = high ? std::min(highStreak + 1, 4) : 0;
            return high && highStreak < 4;
        }
    };

    struct Cost : Warmup {
        double value = 0;
        void Update(double elapsed) {
            if (!(elapsed > 0) || !std::isfinite(elapsed)) return;
            if (!Known()) return Record(elapsed, value);
            if (Transient(elapsed > 2 * value)) return;
            value += 0.15 * (std::min(elapsed, 2 * value) - value);
        }
    };

    // Model verification cost as baseline + slope * (w - 1) + residual[w].
    // The shared baseline tracks context/attention regime shifts across all
    // widths; consecutive width transitions learn the local slope free of
    // context confounding; per-width residuals capture genuine non-monotonic
    // shape cliffs while decaying gently toward zero when unobserved so noisy
    // initial samples or regime shifts never permanently lock out a width.
    struct VerificationCost : Warmup {
        double residual = 0;
        double fastest = 0;
        int last = 0;
    };

    // The peak is a feature of q, not the probability of the sampled token.
    // Estimate P(accept | position, peak) only where the verifier reached that
    // position. In particular, an untested suffix is not a set of rejections.
    struct Estimate {
        double successes = 0, trials = 0;
        void Update(bool accepted) {
            successes = 0.95 * successes + double(accepted);
            trials = 0.95 * trials + 1;
        }
        double Predict(double prior) const {
            return (successes + 4 * prior) / (trials + 4);
        }
    };

    // Continuation probabilities are only observed on width >= 2 rounds. Decay
    // unobserved continuation cells gently toward the live pooled acceptance
    // rate of the same confidence bin so prose rejections cannot permanently
    // deadlock sequential MTP at width 1 once high-acceptance code resumes.
    struct ContinuationEstimate : Estimate {
        int last = 0;
        void UpdateAt(bool accepted, int now) {
            const int age = now - last;
            if (age > 0 && trials > 0) {
                const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
                successes *= factor;
                trials *= factor;
            }
            last = now;
            Update(accepted);
        }
        double PredictAt(double prior, int now) const {
            const int age = now - last;
            if (age <= 0 || trials <= 0) return Predict(prior);
            const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
            return (successes * factor + 4 * prior) / (trials * factor + 4);
        }
    };

    using ConfidenceBins = std::array<Estimate, numBins>;
    struct Position {
        // A collapsed sampling distribution is much more reliable than just a
        // large top-1 mass. Keep it separate when the task changes mid-stream.
        ConfidenceBins bins;
        static int Bin(double peak) {
            if (peak >= 0.999) return 5;
            if (peak >= 0.9) return 4;
            return int(peak * 4);
        }
    };

    // Pooled acceptance calibrates unseen suffix positions and stale
    // continuation cells without overriding higher conditional acceptance
    // learned at deep positions reached on long runs.
    ConfidenceBins pooled;
    std::array<ContinuationEstimate, numBins> continuation;
    std::vector<VerificationCost> verify;
    std::vector<Position> positions;
    Cost firstDraft, nextDraft;
    double costBaseline = 0;
    double costSlope = 0;
    int prevWidth = 0;
    double prevElapsed = 0;
    int round = 0;
    double lastTime = 0, expected = 0, spent = 0;
    std::vector<double> survival;

    double EffectiveResidual(int width) const {
        const auto &v = verify[width];
        if (!v.Known()) return 0;
        const int age = round - v.last;
        if (age <= 0) return v.residual;
        return v.residual * std::pow(residualAgeDecay, std::min(age, maxResidualAge));
    }

    double VerifyCost(int width) const {
        if (!(costBaseline > 0)) return 1 + fallbackSlope * (width - 1);
        return std::max(1e-3, costBaseline + costSlope * (width - 1) + EffectiveResidual(width));
    }

    void UpdateSlope(int width, double elapsed) {
        if (prevWidth <= 0 || width == prevWidth) return;
        const double slope = std::clamp((elapsed - prevElapsed) / (width - prevWidth),
                                        0.0, 0.25 * costBaseline);
        costSlope += 0.05 * (slope - costSlope);
    }

    template<class Peak>
    bool Extend(int index, Peak peak, double &added, double &next) {
        added = 0;
        next = 0;
        for (int lane = 0; lane < int(survival.size()); ++lane) {
            const double p = peak(lane);
            if (!(p >= 0 && p <= 1)) return false;
            const int bin = Position::Bin(p);
            const double base = pooled[bin].Predict(p);
            survival[lane] *= positions[index].bins[bin].Predict(base);
            added += survival[lane];
            next += survival[lane] * continuation[bin].PredictAt(base, round);
        }
        return true;
    }

    bool ShouldContinue(int index, int limit, double tokens, double next, double added,
                        double bestStop, double baseSpent, double stepCost) const {
        if (index + 1 >= limit || added <= 0) return false;
        const double survivalRate = next / added;
        double projected = tokens;
        for (int w = index + 2; w <= limit; ++w) {
            projected += next;
            const double elapsed = VerifyCost(w) + baseSpent + (w - index - 1) * stepCost;
            if (projected > bestStop * elapsed) return true;
            next *= survivalRate;
        }
        return false;
    }

public:
    enum class Action { Discard, Finish, Continue };

    int Limit() const { return int(positions.size()); }
    // Initial relative cost per additional verified position. Dense and
    // expert-routed projections have quite different marginal costs.
    void Reset(int limit, double relativeCost = 0.05) {
        limit = std::max(0, limit);
        if (limit == Limit() && fallbackSlope == relativeCost) return;
        *this = AdaptiveDraftWindow();
        fallbackSlope = relativeCost;
        positions.resize(limit);
        verify.resize(limit + 1);
    }

    void ObserveTime(int width, double elapsed) {
        if (width < 1 || width > Limit() || !(elapsed > 0) || !std::isfinite(elapsed)) return;
        ++round;
        auto &entry = verify[width];
        if (!entry.Known()) {
            entry.Record(elapsed, entry.fastest);
            if (!entry.Known()) return;
            if (!(costBaseline > 0)) {
                costBaseline = std::max(1e-3, entry.fastest / (1 + fallbackSlope * (width - 1)));
                costSlope = fallbackSlope * costBaseline;
            } else if (std::abs(entry.fastest - VerifyCost(width)) < 0.25 * costBaseline) {
                UpdateSlope(width, entry.fastest);
            }
            entry.last = round;
            entry.residual = entry.fastest - (costBaseline + costSlope * (width - 1));
            prevWidth = width;
            prevElapsed = entry.fastest;
            return;
        }
        const double predicted = VerifyCost(width);
        // Reject secondary graph captures (e.g. short->indexed QSA transition)
        // and transient stalls; adapt if a large latency shift persists.
        if (entry.Transient(elapsed > 1.5 * predicted)) {
            prevWidth = 0;
            return;
        }
        const double bounded = std::clamp(elapsed, 0.5 * predicted, 1.5 * predicted);
        UpdateSlope(width, bounded);
        entry.residual = EffectiveResidual(width);
        entry.last = round;
        const double error = bounded - VerifyCost(width);
        costBaseline = std::max(1e-3, costBaseline + 0.15 * error);
        entry.residual += 0.10 * error;
        prevWidth = width;
        prevElapsed = bounded;
    }

    template<class Peaks = std::vector<float>>
    void ObservePrefix(const Peaks &peaks, int width, int accepted) {
        const int count = std::min({Limit(), width, accepted + 1, int(peaks.size())});
        for (int i = 0; i < count; ++i) {
            const double p = peaks[i];
            if (!(p >= 0 && p <= 1)) continue;
            const int bin = Position::Bin(p);
            const bool hit = i < accepted;
            pooled[bin].Update(hit);
            positions[i].bins[bin].Update(hit);
            if (i + 1 < count) continuation[bin].UpdateAt(i + 1 < accepted, round);
        }
    }

    // Strictly causal prefix selection for block proposals (e.g. DFlash2 whose
    // candidate selector conditions q_i on the previous draw X_{i-1}). Deciding
    // whether to keep position i only inspects distributions at <= i so an
    // earlier draw is never discarded based on a later conditioned distribution.
    // Once W >= i + 1 is committed, inspecting q_{i+1} for {W >= i + 2} is both
    // free (draft already computed) and strictly causal.
    template<class Peak>
    int BlockWidth(int batch, int limit, Peak peak) {
        limit = std::min(limit, Limit());
        if (batch <= 0 || limit <= 0) return 0;
        if (limit == 1) return 1;
        survival.assign(batch, 1);
        double tokens = batch;
        for (int i = 0; i < limit; ++i) {
            double added = 0, next = 0;
            if (!Extend(i, [&](int lane) { return peak(lane, i); }, added, next))
                return limit;
            const double keep = (tokens + added) / VerifyCost(i + 1);
            const double drop = i ? tokens / VerifyCost(i) : 0;
            tokens += added;
            if (i == 0 || keep > drop) continue;
            if (!ShouldContinue(i, limit, tokens, next, added, drop, 0, 0))
                return i;
        }
        return limit;
    }

    // Select a common graph shape BEFORE drawing proposals. Only completed
    // rounds contribute, so the chosen prefix cannot depend on a future draw.
    // Greedy batches use a reproducible relative cost. Sampling can learn
    // end-to-end latency per width without introducing any extra device fences.
    template<class History>
    int SelectWidth(int batch, const DraftWidths &allowed, History history, bool greedy) {
        if (batch < 1) return 0;
        survival.assign(batch, 1.0);
        double tokens = batch, best = 0;
        int width = 0;
        for (int k = 1; k <= std::min(allowed.Max(), Limit()); ++k) {
            for (int lane = 0; lane < batch; ++lane) {
                survival[lane] *= history(lane).Probability(k - 1);
                tokens += survival[lane];
            }
            if (!allowed.Contains(k)) continue;
            const double cost = greedy ? 1 + fallbackSlope * (k - 1) : VerifyCost(k);
            // Avoid switching graphs to save a marginal estimated cost.
            const double margin = std::min(0.05, 0.5 * fallbackSlope * (k - 1));
            if (tokens > best * cost || (k == allowed.Max() && tokens >= (1 - margin) * best * cost)) {
                width = k;
                best = tokens / cost;
            }
        }
        return width;
    }

    void BeginSequence(int batch, double now) {
        survival.assign(std::max(0, batch), 1);
        expected = survival.size();
        lastTime = now;
        spent = 0;
    }

    // Only q at this position and earlier is visible. Never undo an earlier
    // decision after seeing a later distribution conditioned on that draw.
    // A request near its context limit may permit fewer proposals than the
    // trained window. Cap this round without clearing the cost observations.
    Action Step(int index, const float *peaks, double now, int limit = -1) {
        if (limit < 0 || limit > Limit()) limit = Limit();
        if (index < 0 || index >= limit || survival.empty()) return Action::Discard;
        if (!peaks) return Action::Finish;
        auto &cost = index ? nextDraft : firstDraft;
        cost.Update(now - lastTime);
        lastTime = now;
        spent += cost.value;
        double added = 0, next = 0;
        if (!Extend(index, [&](int lane) { return peaks[lane]; }, added, next))
            return Action::Finish;
        const double current = VerifyCost(index + 1) + spent;
        // This proposal has already been computed. Only extra verification
        // time is still avoidable. Always keep a valid one-proposal prefix.
        const double keep = (expected + added) / current;
        const double drop = index ? expected / (VerifyCost(index) + spent) : 0;
        const Action stop = index && drop >= keep ? Action::Discard : Action::Finish;
        expected += added;
        // The first continuation may capture a graph. Pricing every future
        // step at that one cold sample can prevent a second observation forever.
        // Use the first step as a ceiling only until continuations warm up.
        const double step = nextDraft.Known() ? nextDraft.value :
            (nextDraft.value > 0 ? std::min(firstDraft.value, nextDraft.value) : firstDraft.value);
        if (ShouldContinue(index, limit, expected, next, added, std::max(keep, drop), spent, step))
            return Action::Continue;
        return stop;
    }
};

} // namespace fastllm
