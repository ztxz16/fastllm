#include "models/speculative_sampling.h"
#include "utils/adaptive_draft.h"
#include <array>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace fastllm;

static void Require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

static std::vector<float> ReferenceDistribution(
        const float *logits, int vocab, const GenerationConfig &config,
        const LastTokensUnit &tokens) {
    std::vector<float> values(logits, logits + vocab);
    if (std::abs(config.repeat_penalty - 1.0f) > 1e-6f) {
        int previous = -1;
        for (int token : tokens.tokenSet) {
            if (config.last_n <= 0 && token == previous) continue;
            previous = token;
            if (token >= 0 && token < vocab)
                values[token] = values[token] < 0 ? values[token] * config.repeat_penalty :
                                                   values[token] / config.repeat_penalty;
        }
    }
    std::vector<int> order;
    order.reserve(vocab);
    for (int token = 0; token < vocab; ++token) {
        if (config.tool_call_allowed_token_ids.empty() || std::binary_search(
                config.tool_call_allowed_token_ids.begin(), config.tool_call_allowed_token_ids.end(), token))
            order.push_back(token);
    }
    AssertInFastLLM(!order.empty(), "Empty speculative sampling support.");
    int count = std::min<int>(std::max(1, config.top_k), order.size());
    if (config.temperature <= 0) count = 1;
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
        return values[a] > values[b] || (values[a] == values[b] && a < b);
    });
    return SpeculativeTopKDistribution(count, vocab, config,
        [&](int i) { return order[i]; }, [&](int i) { return values[order[i]]; });
}

static void CheckFullVocabularySampling() {
    std::mt19937 random(73);
    std::normal_distribution<float> normal(0.0f, 4.0f);
    size_t checked = 0;
    for (int vocab : {31, 1023, 1024, 1025, 4096, 152576}) {
        for (int pattern = 0; pattern < 7; ++pattern) {
            std::vector<float> logits(vocab);
            for (int token = 0; token < vocab; ++token) {
                float value = normal(random);
                if (pattern == 1) value = token % 2 ? -0.0f : 0.0f;
                if (pattern == 2) value = std::round(value * 4.0f) * .25f;
                if (pattern == 3) value = (float)token / vocab * 100.0f - 50.0f;
                if (pattern == 4) value = token % 3 == 0 ? 1e30f : -1e30f;
                logits[token] = value;
            }
            if (pattern == 6) logits[vocab / 2] = -std::numeric_limits<float>::infinity();
            std::vector<int> order(vocab), expected(vocab);
            std::iota(order.begin(), order.end(), 0);
            expected = order;
            bool sorted = SortSpeculativeVocabulary(logits, order);
            Require(sorted == (vocab >= 1024 && pattern != 6),
                    "Unexpected radix eligibility/fallback");
            if (sorted) {
                std::sort(expected.begin(), expected.end(), [&](int a, int b) {
                    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
                });
                Require(order == expected, "Radix sort changed score/tie ordering");
            } else {
                Require(order == expected, "Fallback modified the input order");
            }
            for (float topP : {.01f, .5f, .95f, 1.0f}) {
                GenerationConfig config;
                config.do_sample = true;
                config.top_k = vocab;
                config.top_p = topP;
                config.temperature = pattern % 2 ? .7f : 1.0f;
                LastTokensUnit history(64);
                if (pattern == 5) {
                    config.repeat_penalty = 1.2f;
                    config.last_n = topP < .9f ? 0 : 64;
                    history.Push(0); history.Push(0); history.Push(vocab - 1);
                    for (int token = 0; token < vocab; token += 2)
                        config.tool_call_allowed_token_ids.push_back(token);
                }
                auto reference = ReferenceDistribution(logits.data(), vocab, config, history);
                auto actual = SpeculativeDistribution(logits.data(), vocab, config, history);
                Require(std::memcmp(reference.data(), actual.data(), vocab * sizeof(float)) == 0,
                        "Full-vocabulary probabilities changed");
                for (double uniform : {0.0, .125, .5, .731, std::nextafter(1.0, 0.0)})
                    Require(SampleSpeculativeDistribution(actual, uniform) ==
                            SampleSpeculativeDistribution(reference, uniform),
                            "Full-vocabulary sampled token changed");
                checked += vocab;
            }
        }
    }
    std::cout << "Full-vocabulary exact probability checks: " << checked << "\n";
}

static void CheckAdaptiveDraftWindow() {
    using Action = AdaptiveDraftWindow::Action;
    AdaptiveDraftWindow policy;
    const auto observe = [&](int width, double ms) {
        for (int i = 0; i < 3; ++i) policy.ObserveTime(width, ms);
    };
    auto high = [](int, int) { return .98; };
    auto low = [](int, int) { return .01; };
    Require(policy.BlockWidth(1, 4, high) == 0, "Do not invent a proposal before configuration");
    policy.Reset(2);
    Require(policy.BlockWidth(1, 0, high) == 0, "Respect an empty proposal block");
    // Width 2 has its fastest observation before width 1 establishes the baseline.
    policy.ObserveTime(2, 5.02);
    observe(1, 5);
    policy.ObserveTime(2, 7);
    policy.ObserveTime(2, 7);
    Require(policy.BlockWidth(1, 2, [](int, int) { return .45; }) == 2,
            "Interleaved warmup must compare absolute elapsed times");
    policy.Reset(4);
    Require(policy.BlockWidth(1, 4, high) == 4, "High-confidence block should fill the window");
    Require(policy.BlockWidth(1, 4, low) == 1, "Always keep the verifier's first proposal");
    Require(policy.BlockWidth(2, 4, [](int lane, int) { return lane ? .99 : .01; }) == 4,
            "A single uncertain lane must not veto a profitable batch");
    observe(1, 5);
    observe(2, 5.5);
    observe(3, 8);
    observe(4, 7);
    Require(policy.BlockWidth(2, 4, high) == 4, "Search past an expensive intermediate shape");
    Require(policy.BlockWidth(2, 3, high) == 2, "Respect available proposals and the measured cost curve");
    for (int i = 0; i < 100; ++i) policy.ObservePrefix({.98f, .98f, .98f, .98f}, 4, 1);
    Require(policy.BlockWidth(1, 4, high) == 1, "Calibrate overconfident proposals against actual rejections");
    for (int i = 0; i < 25; ++i) policy.ObservePrefix({.98f, .98f}, 2, 2);
    Require(policy.BlockWidth(1, 4, high) == 4, "Never mark untested suffix positions as rejections");

    policy.Reset(3);
    observe(1, 5);
    observe(2, 6);
    const float peaks[] = {.99f, .99f}, weak[] = {.01f, .01f};
    policy.BeginSequence(2, 0);
    Require(policy.Step(0, peaks, 1) == Action::Continue, "A cheap sequential draft should continue");
    Require(policy.Step(1, weak, 2) == Action::Discard, "Discard an unprofitable last row only");
    policy.BeginSequence(2, 10);
    Require(policy.Step(0, weak, 11) == Action::Finish, "Commit the first proposal even on a weak sequence");
    policy.Reset(7);
    observe(1, 5);
    policy.BeginSequence(2, 0);
    Require(policy.Step(0, peaks, 20) == Action::Finish, "Do not ignore the cost of another draft");

    // A cold continuation graph must not permanently lock MTP to one proposal.
    policy.Reset(2);
    observe(1, 10);
    for (int i = 0; i < 3; ++i) {
        policy.BeginSequence(1, 0);
        Require(policy.Step(0, peaks, 1) == Action::Continue, "Retry a cold continuation");
        policy.Step(1, peaks, 24);
    }
    policy.BeginSequence(1, 0);
    Require(policy.Step(0, peaks, 1) == Action::Finish, "Respect sustained high continuation cost");

    // An intermediate verification shape is slower than both neighbors.
    // Never have to retract a previous draw to reach the cheaper shape.
    policy.Reset(3);
    observe(1, 5);
    observe(2, 10);
    policy.ObserveTime(3, 70);
    policy.ObserveTime(3, 40);
    policy.ObserveTime(3, 5.2);
    Require(policy.BlockWidth(1, 3, high) == 3, "Ignore initial graph captures in the cost model");
    policy.BeginSequence(1, 0);
    Require(policy.Step(0, peaks, 1) == Action::Continue, "Look past a costly next verification width");
    Require(policy.Step(1, peaks, 2) == Action::Continue, "Do not discard the bridge to a cheaper shape");
    Require(policy.Step(2, peaks, 3) == Action::Finish, "Respect the configured draft cap");

    // Repeated rejections on prose should not poison deterministic tool syntax.
    // No observations for the second position are available on one-token turns.
    policy.Reset(2);
    observe(2, 5);
    for (int i = 0; i < 120; ++i) {
        policy.ObservePrefix({.94f, .94f}, 2, 1);
        policy.ObserveTime(1, 5);
    }
    const float certain[] = {1.f};
    policy.BeginSequence(1, 0);
    Require(policy.Step(0, certain, 1) == Action::Continue, "Recover on the first sharp tool token");
    for (int i = 0; i < 100; ++i) policy.ObservePrefix({1.f}, 1, 1);
    policy.BeginSequence(1, 1);
    Require(policy.Step(0, certain, 2) == Action::Continue, "Do not learn from an untested next token");
    for (int i = 0; i < 100; ++i) policy.ObservePrefix({1.f, 1.f}, 2, 1);
    policy.BeginSequence(1, 2);
    Require(policy.Step(0, certain, 3) == Action::Finish, "Learn when a sharp token leads to a rejection");

    // Causal non-leakage in BlockWidth: deciding whether to keep position k must
    // never read or depend on conditioned distributions at positions > k.
    policy.Reset(4);
    observe(1, 5);
    observe(2, 5.5);
    observe(3, 6.0);
    observe(4, 6.5);
    int maxInspected = -1;
    const float baseBlock[] = {.99f, .10f, .99f, .99f};
    const int causalW = policy.BlockWidth(1, 4, [&](int, int pos) {
        maxInspected = std::max(maxInspected, pos);
        return baseBlock[pos];
    });
    Require(causalW == 1, "Stop causally when position 1 is unprofitable without peeking ahead");
    Require(maxInspected == 1, "Never inspect suffix distributions past the causal stopping point");
    const float lowTail[] = {.99f, .99f, .01f, .01f};
    const float highTail[] = {.99f, .99f, .99f, .99f};
    const int wLow = policy.BlockWidth(1, 4, [&](int, int pos) { return lowTail[pos]; });
    const int wHigh = policy.BlockWidth(1, 4, [&](int, int pos) { return highTail[pos]; });
    Require(wLow >= 2 && wHigh >= 2, "Mutating suffix > 1 cannot discard already-kept position 1");

    // Shared-baseline cost tracking: a long low-acceptance stretch should not
    // expire width 7 or leave it frozen at an outdated latency baseline.
    policy.Reset(7);
    for (int w = 1; w <= 7; ++w) observe(w, 5.0 + 0.25 * (w - 1));
    for (int i = 0; i < 650; ++i) {
        policy.ObserveTime(1, 4.4);
        policy.ObservePrefix({.40f}, 1, 0);
    }
    policy.BeginSequence(1, 0);
    for (int step = 0; step < 6; ++step) {
        Require(policy.Step(step, certain, (step + 1) * 0.7) == Action::Continue,
                "Preserve learned long-window costs across long low-acceptance stretches");
    }
    Require(policy.Step(6, certain, 7 * 0.7) == Action::Finish, "Finish at draft cap after recovery");

    // A secondary graph capture after a width is already learned must not spike
    // its relative cost and price it out of future use.
    policy.Reset(4);
    for (int w = 1; w <= 4; ++w) observe(w, 5.0 + 0.3 * (w - 1));
    policy.ObserveTime(1, 80.0);
    policy.ObserveTime(1, 60.0);
    Require(policy.BlockWidth(1, 4, low) == 1, "Ignore secondary graph capture spikes on already-learned widths");

    // A noisy initial residual on an intermediate width must decay back toward
    // the learned linear trend instead of permanently locking out that width.
    policy.Reset(4);
    observe(1, 5.0);
    observe(3, 5.5);
    observe(4, 5.75);
    observe(2, 6.2);
    for (int i = 0; i < 400; ++i) {
        policy.ObserveTime(1, 5.0);
        policy.ObserveTime(3, 5.5);
    }
    const float twoGood[] = {.99f, .99f, .01f, .01f};
    Require(policy.BlockWidth(1, 4, [&](int, int pos) { return twoGood[pos]; }) == 2,
            "Decay stale noisy residuals so no width is permanently locked out");

    // Prose rejections on sharp tokens must not permanently deadlock sequential
    // MTP at width 1 once sharp tokens start succeeding again.
    policy.Reset(2);
    observe(1, 5.0);
    observe(2, 5.3);
    for (int i = 0; i < 60; ++i) {
        policy.ObservePrefix({1.f, 1.f}, 2, 1);
        policy.ObserveTime(2, 5.3);
    }
    policy.BeginSequence(1, 0);
    Require(policy.Step(0, certain, 0.7) == Action::Finish, "Stop at width 1 while sharp continuations actively reject");
    for (int i = 0; i < 60; ++i) {
        policy.ObservePrefix({1.f}, 1, 1);
        policy.ObserveTime(1, 5.0);
    }
    policy.BeginSequence(1, 10);
    Require(policy.Step(0, certain, 10.7) == Action::Continue, "Recover from width-1 deadlock when sharp tokens accept again");

    // Non-finite / out-of-range inputs and degenerate shapes must degrade safely.
    policy.Reset(3);
    observe(1, 5.0);
    observe(2, 5.5);
    observe(3, 6.0);
    policy.ObserveTime(0, 5.0);
    policy.ObserveTime(4, 5.0);
    policy.ObserveTime(1, 0.0);
    policy.ObserveTime(1, -3.0);
    policy.ObserveTime(1, std::numeric_limits<double>::quiet_NaN());
    policy.ObserveTime(1, std::numeric_limits<double>::infinity());
    policy.ObservePrefix({std::numeric_limits<float>::quiet_NaN(), -0.5f, 1.5f}, 3, 1);
    Require(policy.BlockWidth(1, 3, [](int, int pos) {
                return pos == 1 ? std::numeric_limits<double>::quiet_NaN() : 0.99;
            }) == 3, "Invalid peak must fall back to full block limit");
    Require(policy.BlockWidth(1, 1, low) == 1, "Limit-1 block always verifies its single proposal");
    policy.BeginSequence(1, 0);
    Require(policy.Step(0, nullptr, 1.0) == Action::Finish, "Null peaks finish safely");
    Require(policy.Step(-1, certain, 1.0) == Action::Discard, "Negative step index is discarded");
    Require(policy.Step(3, certain, 1.0) == Action::Discard, "Out-of-range step index is discarded");

    // Reset with the same limit preserves learned state; a new limit resets cleanly.
    policy.Reset(3);
    Require(policy.BlockWidth(1, 3, low) == 1, "Same-limit Reset keeps learned cost model");
    policy.Reset(4);
    Require(policy.Limit() == 4, "New-limit Reset updates configured cap");
}

static void CheckAdaptiveShapes() {
    const DraftWidths tiers(7, {15, 7, 4, 2, 1});
    Require(std::vector<int>(tiers.begin(), tiers.end()) == std::vector<int>({7, 4, 2, 1}),
            "Clamp and deduplicate graph shapes");
    Require(tiers.Fitting(6, [](int k) { return k < 4; }) == 2, "Try smaller graphs under memory pressure");
    Require(tiers.Fitting(1, [](int) { return false; }) == 0, "No graph fits: ordinary decode");
    Require(DraftWidths::Block(0).Max() == 0 && DraftWidths::Block(1).Min() == 1,
            "Respect disabled and single-draft configurations");

    AdaptiveDraftWindow window;
    window.Reset(7);
    DraftHistory lanes[2];
    auto select = [&](int n, bool greedy = true) {
        return window.SelectWidth(n, tiers, [&](int i) -> const DraftHistory & { return lanes[i]; }, greedy);
    };
    Require(select(1) == 7, "Begin at the configured width");
    lanes[0].Observe(7, 0);
    Require(lanes[0].Probability(1) == lanes[1].Probability(1), "A rejected prefix censors its suffix");
    for (int i = 0; i < 30; ++i) lanes[0].Observe(7, 0);
    Require(select(1) == 1, "Repeated rejections shorten the verification graph");
    for (int i = 0; i < 20; ++i) lanes[1].Observe(7, 7);
    Require(select(2) == 7, "Aggregate live requests, not the worst request");
    for (int i = 0; i < 30; ++i) {
        const int k = select(1);
        lanes[0].Observe(k, k);
    }
    Require(select(1) == 7, "Recover wide verification on a new high-acceptance segment");
    for (int i = 0; i < 5; ++i) {
        window.ObserveTime(7, 30);
        window.ObserveTime(4, 5);
    }
    Require(select(1) == 7, "Greedy width must be independent of wall time");
    Require(select(1, false) == 4, "Sampling should learn a slow verification shape");
    DraftPathCost cost;
    for (int i = 0; i < 4; ++i) {
        cost.plain.observe(1, 1, true);
        cost.speculative.observe(4, 2, true);
    }
    Require(cost.usePlain(true), "Prefer a cheaper ordinary step");
    cost.plain.observe(1, 1, true);
    cost.plain.observe(1, 1, true);
    Require(!cost.usePlain(true), "Periodically retry speculative decoding");
}

int main() {
    try {
        CheckAdaptiveDraftWindow();
        CheckAdaptiveShapes();
        CheckFullVocabularySampling();
        std::mt19937_64 random(42);
        auto uniform = [&]() { return std::generate_canonical<double, 53>(random); };
        // Includes disjoint support, identical distributions, greedy and a
        // proposal that strongly disagrees with the target. Checking marginal
        // output AND acceptance detects both naive matching and wrong residuals.
        std::vector<std::pair<std::vector<float>, std::vector<float>>> cases = {
            {{.6f, .3f, .1f}, {.1f, .3f, .6f}},
            {{.2f, .8f, 0}, {0, 0, 1}},
            {{.2f, .3f, .5f}, {.2f, .3f, .5f}},
            {{1, 0, 0}, {0, 1, 0}},
            {{0, 1, 0}, {0, 1, 0}},
        };
        for (auto &test : cases) {
            const auto &p = test.first, &q = test.second;
            constexpr int rounds = 200000;
            std::array<int, 3> counts{};
            int accepted = 0;
            for (int i = 0; i < rounds; ++i) {
                int token = SampleSpeculativeDistribution(q, uniform());
                if (AcceptSpeculativeToken(token, p, q, uniform())) ++accepted;
                else token = SampleSpeculativeResidual(p, q, uniform());
                ++counts[token];
            }
            double overlap = 0;
            for (int token = 0; token < 3; ++token) {
                overlap += std::min(p[token], q[token]);
                Require(std::abs((double)counts[token] / rounds - p[token]) < .006,
                        "Rejection sampling changed the target distribution");
            }
            Require(std::abs((double)accepted / rounds - overlap) < .006,
                    "Incorrect acceptance rate");
        }
        GenerationConfig config;
        config.top_k = 3;
        config.top_p = .7;
        float logits[] = {std::log(.6f), std::log(.3f), std::log(.1f)};
        auto p = SpeculativeDistribution(logits, 3, config, LastTokensUnit());
        Require(std::abs(p[0] - 2.f / 3) < 1e-6 && std::abs(p[1] - 1.f / 3) < 1e-6 && p[2] == 0,
                "Incorrect top-p normalization");
        config.top_p = 1;
        config.top_k = 2;
        config.temperature = .5;
        p = SpeculativeDistribution(logits, 3, config, LastTokensUnit());
        Require(std::abs(p[0] - .8f) < 1e-6 && std::abs(p[1] - .2f) < 1e-6 && p[2] == 0,
                "Incorrect temperature/top-k distribution");
        config.tool_call_allowed_token_ids = {2};
        p = SpeculativeDistribution(logits, 3, config, LastTokensUnit());
        Require(p[2] == 1, "Token constraints were lost");
        config.tool_call_allowed_token_ids.clear();
        config.top_k = 1;
        config.repeat_penalty = 2;
        LastTokensUnit history(8);
        history.Push(0); history.Push(0);
        float repeated[] = {4, 1.5, -1};
        p = SpeculativeDistribution(repeated, 3, config, history);
        Require(p[1] == 1, "Repeated-token multiplicity was lost");
        config.last_n = 0;
        p = SpeculativeDistribution(repeated, 3, config, history);
        Require(p[0] == 1, "Unique-token repetition policy was lost");
        // Compact candidates are already ranked raw scores, including any
        // mask/penalty. Their IDs can be sparse in the original vocabulary.
        config.repeat_penalty = 1;
        config.top_k = 3;
        config.top_p = .7f;
        config.temperature = 1;
        const float candidates[] = {7, std::log(.6f), 2, std::log(.3f), 9, std::log(.1f)};
        p = SpeculativeTopKDistribution(candidates, 3, 11, config);
        Require(std::abs(p[7] - 2.f / 3) < 1e-6 && std::abs(p[2] - 1.f / 3) < 1e-6 && p[9] == 0,
                "Compact candidates changed top-p normalization");
        for (int i : {0, 1, 3, 4, 5, 6, 8, 10})
            Require(p[i] == 0, "Compact distribution leaked outside its support");
        config.top_p = 1;
        config.top_k = 2;
        config.temperature = .5f;
        p = SpeculativeTopKDistribution(candidates, 2, 11, config);
        Require(std::abs(p[7] - .8f) < 1e-6 && std::abs(p[2] - .2f) < 1e-6,
                "Compact candidates changed temperature/top-k normalization");
        p = SpeculativeTopKDistribution(candidates, 1, 11, config);
        Require(p[7] == 1, "Single compact candidate is not a point mass");
        std::cout << "Speculative sampling: all tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
