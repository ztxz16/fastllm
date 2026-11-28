#ifndef FASTLLM_GENERATION_CANDIDATES_H
#define FASTLLM_GENERATION_CANDIDATES_H

#include "json11.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

/** 读取显式候选观察开关；默认关闭，拒绝非布尔值，不修改采样配置。 */
inline bool ReturnGenerationCandidates(const json11::Json &request) {
    const auto found = request.object_items().find("return_candidates");
    if (found == request.object_items().end()) return false;
    if (!found->second.is_bool()) throw std::runtime_error("return_candidates must be boolean");
    return found->second.bool_value();
}

/**
 * 从本次真实采样使用的完整FP32词表分数导出固定Top5证据。
 *
 * 仅在采样后观察，不访问GPU或RNG，不修改Logits、过滤条件或选中Token。
 * 分数使用原始Logits的FP64稳定log-softmax，不施加temperature/top-k/top-p；
 * 候选按分数降序、同分按Token ID升序。只保留五项及实际选择的分数。
 * @param logits 有限FP32 [vocab]，按全局Token ID排列，词表至少五项。
 * @param selected 正式采样函数已选中的Token，采样时不要求是最大值。
 * @return 带schema与归一化范围的JSON证据；非法输入抛异常，不回退为空证据。
 */
inline json11::Json GenerationCandidates(const std::vector<float> &logits, uint32_t selected) {
    using json11::Json;
    if (logits.size() < 5 || logits.size() > std::numeric_limits<uint32_t>::max() || selected >= logits.size())
        throw std::runtime_error("invalid candidate vocabulary or selected token");
    std::vector<uint32_t> top;
    top.reserve(6);
    for (uint32_t token = 0; token < logits.size(); ++token) {
        if (!std::isfinite(logits[token])) throw std::runtime_error("nonfinite candidate logits");
        auto position = std::find_if(top.begin(), top.end(), [&](uint32_t other) {
            return logits[token] > logits[other] || (logits[token] == logits[other] && token < other);
        });
        if (position != top.end() || top.size() < 5) {
            top.insert(position, token);
            if (top.size() > 5) top.pop_back();
        }
    }

    const double maximum = logits[top[0]];
    double sum = 0, correction = 0;
    for (float value : logits) {
        const double term = std::exp(double(value) - maximum) - correction;
        const double next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    const double normalizer = std::log(sum);
    Json::array candidates;
    for (auto token : top)
        candidates.push_back(Json::object{{"token_id", static_cast<long long>(token)},
            {"logprob", (double(logits[token]) - maximum) - normalizer}});
    return Json::object{{"schema", "raw_logits_top5_v1"},
        {"vocab_size", static_cast<long long>(logits.size())},
        {"token_id", static_cast<long long>(selected)},
        {"selected_logprob", (double(logits[selected]) - maximum) - normalizer}, {"top5", candidates}};
}
#endif
