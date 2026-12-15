#include "models/basellm.h"
#include <stdexcept>

using namespace fastllm;

static void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

class ThinkingFixture : public basellm {
public:
    std::string MakeInput(const std::string &, int, const std::string &) override { return {}; }
    std::string MakeHistory(const std::string &, int, const std::string &,
                            const std::string &) override { return {}; }
};

int main() {
    ThinkingFixture model;
    Check(!model.strictThinking, "unexpected model default");
    model.eos_token_id = 2;
    model.eos_token_ids = {3, 99}; // A padded vocabulary can have an out-of-range stop ID.
    auto &tok = model.weight.tokenizer;
    tok.stringToTokenDict = {{"<think>", 4}, {"</think>", 5}, {"<|im_start|>", 6},
                             {"<tool_call>", 7}, {"</tool_call>", 8}};
    auto mask = [&](const std::vector<int> &ids) { return model.PromptThinkingMask(ids); };
    Check(!mask({6, 4}), "disabled mask");
    model.strictThinking = true;
    const auto *open = mask({6, 4});
    Check(open && mask({4, 1, 1}) == open, "open or resumed span");
    Check(!mask({4, 5}) && !mask({4, 1, 6, 1}) && !mask({4, 3, 1}) && !mask({}),
          "closed or stale span");
    ThinkingFixture unsupported;
    unsupported.strictThinking = true;
    Check(!unsupported.PromptThinkingMask(std::vector<int>{4}), "missing tokenizer markers");
    const auto &t = *open;
    const int draft[] = {1, 5, 7, 2};
    Check(t.MaskedRows(draft, 4) == 2 && t.MaskedRows(draft + 1, 3) == 1 &&
          t.MaskedRows(draft, 1) == 2 && t.MaskedRows(nullptr, 0) == 1, "verification boundary");

    ResponseContext ctx;
    ctx.generationConfig.thinking = &t;
    ctx.generationConfig.stop_token_ids.insert(9);
    model.UpdateToolCallConstraintState(&ctx, 1);
    Check(ctx.generationConfig.thinking == &t, "unaccepted closing draft changed real state");
    std::vector<GenerationConfig> configs(3);
    configs[0] = configs[2] = ctx.generationConfig;
    configs[0].output_token_least = 2;
    std::vector<std::pair<Data*, Data*>> cache;
    Data logits(FLOAT32, {3, 10}, std::vector<float>(30, 1.f));
    model.ResetLogitsOfEOS(3, &logits, cache, configs);
    for (int b = 0; b < 3; ++b) {
        for (int id = 0; id < 10; ++id) {
            const bool blocked = (b != 1 && (id == 2 || id == 3 || id == 7 || id == 8)) ||
                                 (b == 0 && id == 9);
            const float value = reinterpret_cast<float *>(logits.cpuData)[b * 10 + id];
            Check(blocked ? value < -1.e8f : value == 1.f, "incorrect per-request logit mask");
        }
    }
    model.UpdateToolCallConstraintState(&ctx, 5);
    Check(!ctx.generationConfig.thinking && ctx.generationConfig.stop_token_ids.count(9) &&
          configs[0].thinking == &t, "closing token did not release only its own mask");
    std::vector<std::pair<Data, Data>> past;
    Data minLogits(FLOAT32, {1, 10}, std::vector<float>(10, 1.f));
    ctx.generationConfig.output_token_least = 1;
    model.ResetLogitsOfEOS(1, &minLogits, past, ctx.generationConfig);
    const auto *scores = reinterpret_cast<const float *>(minLogits.cpuData);
    Check(scores[2] < -1.e8f && scores[3] < -1.e8f && scores[9] < -1.e8f && scores[7] == 1.f,
          "closing thought interfered with minimum length");
    std::cout << "ALL_PASS" << std::endl;
}
