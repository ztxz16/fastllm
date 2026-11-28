#include "distributed/qwen3_generation.h"
#include "json11.hpp"
#include "generation_candidates.h"
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fastllm::distributed;
using json11::Json;

/**
 * 用确定的概率边界验证正式 CPU 采样入口，不启动 worker 或 CUDA。
 * 默认保留原24个采样用例；显式开启候选检查时额外运行8个独立用例。
 * @param argc 参数数量，允许无选项或单个候选检查选项。
 * @param argv 命令参数，唯一支持的选项为--with-candidates。
 * @return 用例全部符合预期为0、用例失败为1、非法命令为2；有效调用输出逐例JSON。
 */
int main(int argc, char **argv) {
    const bool includeCandidates = argc == 2 && std::string(argv[1]) == "--with-candidates";
    if (argc != 1 && !includeCandidates) {
        std::cerr << "usage: fastllm_tp_sampling_check [--with-candidates]" << std::endl;
        return 2;
    }
    Json::array cases;
    bool passed = true;
    auto check = [&](const std::string &name, const std::vector<float> &logits,
                     Qwen3GenerationOptions options, double draw, int expected) {
        Json::object row{{"case", name}, {"expected", expected}, {"backend", "coordinator_cpu_sampler"}};
        bool correct = false;
        try {
            auto token = SampleQwen3(logits, options, draw);
            row["actual"] = double(token);
            correct = expected >= 0 && token == uint32_t(expected);
        } catch (const std::exception &error) {
            row["error"] = error.what();
            correct = expected < 0;
        }
        row["status"] = correct ? "PASS" : "FAIL";
        row["max_abs_error"] = correct ? 0 : 1;
        row["mean_abs_error"] = correct ? 0 : 1;
        row["failed_elements"] = correct ? 0 : 1;
        if (!correct) row["reason"] = "sampled ID/rejection differs from golden expectation";
        cases.push_back(std::move(row));
        passed = passed && correct;
    };
    Qwen3GenerationOptions options;
    check("greedy_tie", {1, 3, 3, -2}, options, 0.9, 1);
    check("greedy_negative", {-5, -2, -4}, options, 0, 1);
    options.temperature = 1;
    check("uniform_left", {0, 0, 0, 0}, options, 0, 0);
    check("uniform_boundary", {0, 0, 0, 0}, options, 0.25, 1);
    check("uniform_below_boundary", {0, 0, 0, 0}, options, std::nextafter(0.25, 0.0), 0);
    check("uniform_right", {0, 0, 0, 0}, options, std::nextafter(1.0, 0.0), 3);
    options.topP = 0.5;
    check("top_p_boundary", {0, 0, 0, 0}, options, 0.75, 1);
    options.topP = std::nextafter(0.5, 1.0);
    check("top_p_above_boundary", {0, 0, 0, 0}, options, 0.9, 2);
    options.topP = std::nextafter(0.5, 0.0);
    check("top_p_below_boundary", {0, 0, 0, 0}, options, 0.9, 1);
    options.topP = 1;
    options.topK = 2;
    check("top_k", {0, 3, 2, 1}, options, 0.9, 2);
    options.topP = 0.5;
    check("top_k_then_p", {0, 3, 2, 1}, options, 0.99, 1);
    options.topP = 1;
    options.topK = 999;
    check("top_k_larger_than_vocab", {0, 0}, options, 0.75, 1);
    options.temperature = 1e-300;
    check("tiny_temperature", {-3.4e38f, 3.4e38f}, options, 0.99, 1);
    options = Qwen3GenerationOptions{};
    check("empty", {}, options, 0, -1);
    check("nan_logits", {std::numeric_limits<float>::quiet_NaN()}, options, 0, -1);
    check("inf_logits", {std::numeric_limits<float>::infinity()}, options, 0, -1);
    check("draw_one", {0}, options, 1, -1);
    check("draw_negative", {0}, options, -0.1, -1);
    check("draw_nan", {0}, options, std::numeric_limits<double>::quiet_NaN(), -1);
    options.temperature = -1;
    check("negative_temperature", {0}, options, 0, -1);
    options.temperature = std::numeric_limits<double>::infinity();
    check("infinite_temperature", {0}, options, 0, -1);
    options.temperature = 0;
    options.topP = 0;
    check("zero_top_p", {0}, options, 0, -1);
    options.topP = 1.01;
    check("large_top_p", {0}, options, 0, -1);
    options.topP = std::numeric_limits<double>::quiet_NaN();
    check("nan_top_p", {0}, options, 0, -1);

    if (includeCandidates) {
        // 与采样黄金用例分列；只验证同一个正式候选提取函数，不运行模型。
        auto candidateCheck = [&](const std::string &name, const std::function<void()> &test) {
            Json::object row{{"case", name}, {"backend", "coordinator_cpu_candidates"}, {"status", "PASS"}};
            try { test(); }
            catch (const std::exception &error) {
                row["status"] = "FAIL";
                row["reason"] = error.what();
                passed = false;
            }
            cases.push_back(row);
        };
        auto require = [](bool ok) { if (!ok) throw std::runtime_error("candidate golden expectation mismatch"); };
        candidateCheck("candidate_stable_ties", [&] {
            const auto value = GenerationCandidates({0, 0, 0, 0, 0, 0}, 5);
            require(value["schema"].string_value() == "raw_logits_top5_v1");
            require(value["vocab_size"].int_value() == 6 && value["token_id"].int_value() == 5);
            for (int i = 0; i < 5; ++i) {
                require(value["top5"][i]["token_id"].int_value() == i);
                require(std::abs(value["top5"][i]["logprob"].number_value() + std::log(6.0)) < 1e-12);
            }
            require(std::abs(value["selected_logprob"].number_value() + std::log(6.0)) < 1e-12);
        });
        candidateCheck("candidate_sampling_unmodified", [&] {
            const std::vector<float> logits{0, 1, 2, 3, 4, 5};
            Qwen3GenerationOptions sampling;
            sampling.temperature = 0.7;
            sampling.topK = 5;
            const auto token = SampleQwen3(logits, sampling, 0.99);
            const auto value = GenerationCandidates(logits, token);
            require(SampleQwen3(logits, sampling, 0.99) == token);
            require(value["token_id"].int_value() == int(token));
            for (int i = 0; i < 5; ++i) require(value["top5"][i]["token_id"].int_value() == 5-i);
        });
        candidateCheck("candidate_extreme_finite_logits", [&] {
            const auto value = GenerationCandidates({3.4e38f, -3.4e38f, 0, -1, -2}, 1);
            require(value["top5"][0]["logprob"].number_value() == 0);
            require(std::isfinite(value["selected_logprob"].number_value()) && value["selected_logprob"].number_value() < -6e38);
        });
        auto reject = [&](const std::vector<float> &logits, uint32_t token) {
            bool rejected = false;
            try { GenerationCandidates(logits, token); }
            catch (const std::runtime_error &) { rejected = true; }
            require(rejected);
        };
        candidateCheck("candidate_small_vocab_rejected", [&] { reject({0, 0, 0, 0}, 0); });
        candidateCheck("candidate_outside_vocab_rejected", [&] { reject({0, 0, 0, 0, 0}, 5); });
        candidateCheck("candidate_nan_rejected", [&] { reject({0, 0, 0, 0, std::numeric_limits<float>::quiet_NaN()}, 0); });
        candidateCheck("candidate_infinity_rejected", [&] { reject({0, 0, 0, 0, std::numeric_limits<float>::infinity()}, 0); });
        candidateCheck("candidate_optin_boolean_only", [&] {
            require(!ReturnGenerationCandidates(Json::object{}));
            require(ReturnGenerationCandidates(Json::object{{"return_candidates", true}}));
            bool rejected = false;
            try { ReturnGenerationCandidates(Json::object{{"return_candidates", 1}}); }
            catch (const std::runtime_error &) { rejected = true; }
            require(rejected);
        });
    }
    std::cout << Json(Json::object{{"status", passed ? "PASS" : "FAIL"}, {"cases", cases}}).dump() << std::endl;
    return passed ? 0 : 1;
}
