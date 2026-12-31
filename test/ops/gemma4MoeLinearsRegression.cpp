#include "models/gemma4.h"

#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

using namespace fastllm;

namespace {

void ExpectRegistered(const std::set<std::string> &moeLinears, const std::string &name) {
    if (moeLinears.find(name) == moeLinears.end()) {
        throw std::runtime_error("moeLinears missing: " + name);
    }
}

} // namespace

int main() {
    try {
        // MoE 配置：2 层、3 专家
        {
            Gemma4Model model;
            model.weight.dicts["text_config.num_hidden_layers"] = "2";
            model.weight.dicts["text_config.enable_moe_block"] = "true";
            model.weight.dicts["text_config.num_experts"] = "3";
            model.InitParams();

            const std::set<std::string> &moeLinears = model.moeLinears;
            // 两种前缀、fused 与逐专家布局都应注册
            ExpectRegistered(moeLinears, "model.layers.0.experts.gate_up_proj");
            ExpectRegistered(moeLinears, "model.layers.1.experts.down_proj");
            ExpectRegistered(moeLinears, "model.language_model.layers.0.experts.gate_up_proj");
            ExpectRegistered(moeLinears, "model.language_model.layers.1.experts.down_proj");
            ExpectRegistered(moeLinears, "model.layers.0.experts.0.gateup_proj.weight");
            ExpectRegistered(moeLinears, "model.layers.1.experts.2.down_proj.weight");
            ExpectRegistered(moeLinears, "model.language_model.layers.1.experts.2.gateup_proj.weight");
            if (moeLinears.find("model.layers.0.router.proj.weight") != moeLinears.end()) {
                throw std::runtime_error("router weight should not be registered as moe linear");
            }
        }

        // 非 MoE 配置不应注册任何名称
        {
            Gemma4Model model;
            model.weight.dicts["text_config.num_hidden_layers"] = "2";
            model.weight.dicts["text_config.enable_moe_block"] = "false";
            model.weight.dicts["text_config.num_experts"] = "3";
            model.InitParams();
            if (!model.moeLinears.empty()) {
                throw std::runtime_error("non-MoE model should not register moeLinears");
            }
        }

        std::cout << "PASS 2 Gemma4 moeLinears checks" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
