#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "json11.hpp"
#include "gguf.h"
#include <map>

namespace fastllm::muse {
// DFlash GGUF describes capture boundaries, whereas HF numbers the
// transformer layer whose output is captured. Reuse the native validator.
inline json11::Json DraftConfig(const json11::Json &meta, int vocab, int depth) {
    using J = json11::Json;
    const int layers = meta["dflash.block_count"].int_value();
    const int dim = meta["dflash.attention.key_length"].int_value();
    const int mask = meta["tokenizer.ggml.mask_token_id"].int_value();
    const auto &ids = meta["dflash.target_layers"].array_items();
    const auto &pattern = meta["dflash.attention.sliding_window_pattern"].array_items();
    if (meta["general.architecture"].string_value() != "dflash" || layers <= 0 || layers >= depth ||
        dim != 128 || meta["dflash.attention.value_length"].int_value() != dim ||
        int(ids.size()) != layers || pattern.size() != ids.size() ||
        !meta["tokenizer.ggml.mask_token_id"].is_number() || mask < 0 || mask >= vocab ||
        meta["dflash.conv_kernel_size"].int_value() != 2 || meta["dflash.conv_group_size"].int_value() != 16 ||
        meta["dflash.selector_rank"].int_value() <= 0 || meta["dflash.selector_top_k"].int_value() != 16 ||
        meta["dflash.attention.sliding_window"].int_value() <= 0 ||
        meta["dflash.rope.freq_base"].number_value() <= 0 ||
        meta["dflash.attention.layer_norm_rms_epsilon"].number_value() <= 0 ||
        meta["dflash.feed_forward_length"].int_value() <= 0 ||
        meta["dflash.block_size"].int_value() < 2 || meta["dflash.block_size"].int_value() > 16)
        throw std::invalid_argument("Invalid Muse DFlash2 GGUF configuration");
    J::array target;
    int previous = 0;
    for (int i = 0; i < layers; ++i) {
        if (ids[i].int_value() <= previous || ids[i].int_value() >= depth ||
            (!pattern[i].bool_value() && pattern[i].int_value() != 1))
            throw std::invalid_argument("Invalid Muse DFlash2 capture layer or attention pattern");
        previous = ids[i].int_value();
        target.emplace_back(previous - 1);
    }
    return J::object{
        {"num_hidden_layers", layers}, {"num_target_layers", depth}, {"head_dim", dim},
        {"hidden_size", meta["dflash.embedding_length"]}, {"vocab_size", vocab},
        {"num_attention_heads", meta["dflash.attention.head_count"]},
        {"num_key_value_heads", meta["dflash.attention.head_count_kv"]},
        {"intermediate_size", meta["dflash.feed_forward_length"]},
        {"sliding_window", meta["dflash.attention.sliding_window"]},
        {"rope_theta", meta["dflash.rope.freq_base"]},
        {"rms_norm_eps", meta["dflash.attention.layer_norm_rms_epsilon"]},
        {"max_position_embeddings", meta["dflash.context_length"]},
        {"dflash_config", J::object{
            {"block_size", meta["dflash.block_size"]}, {"mask_token_id", mask},
            {"target_layer_ids", target}, {"conv_kernel_size", 2},
            {"conv_group_size", meta["dflash.conv_group_size"]},
            {"selector_rank", meta["dflash.selector_rank"]}, {"selector_top_k", 16}}}};
}

inline void AppendDraft(const json11::Json &config, const std::vector<std::string> &paths,
                        std::vector<ReadGGUFTask> &tasks) {
    using Rule = GGUFWeightReplaceRule;
    const size_t start = tasks.size();
    for (auto &path : paths) AppendGGUFTasks("muse_glimmer_dflash", path, tasks);
    std::map<std::string, ReadGGUFTask *> found;
    for (size_t i = start; i < tasks.size(); ++i) {
        auto &task = tasks[i];
        if (!found.emplace(task.name, &task).second)
            throw std::invalid_argument("Duplicate Muse DFlash2 tensor " + task.name);
        if (task.replaceType == Rule::GGUFWeightReplaceDirect &&
            (task.tensor.type == GGML_TYPE_BF16 || task.tensor.type == GGML_TYPE_F16 ||
             task.tensor.type == GGML_TYPE_F32))
            task.replaceType = Rule::GGUFWeightReplaceForceBF16;
    }
    auto take = [&](const std::string &name, const std::vector<int> &shape) -> ReadGGUFTask & {
        auto it = found.find("dflash." + name);
        if (it == found.end() || it->second->tensor.dims != shape)
            throw std::invalid_argument("Missing or invalid Muse DFlash2 tensor " + name);
        auto &task = *it->second;
        found.erase(it);
        return task;
    };
    const int layers = config["num_hidden_layers"].int_value();
    const int h = config["hidden_size"].int_value(), f = config["intermediate_size"].int_value();
    const int d = config["head_dim"].int_value(), q = config["num_attention_heads"].int_value() * d;
    const int kv = config["num_key_value_heads"].int_value() * d;
    const int rank = config["dflash_config"]["selector_rank"].int_value();
    const int conv = h / config["dflash_config"]["conv_group_size"].int_value() * 4;
    take("fc.weight", {h, h * layers});
    take("norm.weight", {h});
    take("hidden_norm.weight", {h});
    take("candidate_selector.hidden_projection.weight", {rank, h});
    for (auto key : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"})
        take(key, {config["vocab_size"].int_value(), rank});
    for (int i = 0; i < layers; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        for (auto key : {"input_layernorm.weight", "post_attention_layernorm.weight"}) take(p + key, {h});
        for (auto key : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}) take(p + key, {d});
        for (auto key : {"attention_conv.", "mlp_conv."}) {
            take(p + key + "base_kernel", {2, 2, h});
            take(p + key + "kernel_projection.weight", {conv, h});
        }
        take(p + "self_attn.q_proj.weight", {q, h});
        take(p + "self_attn.k_proj.weight", {kv, h});
        take(p + "self_attn.v_proj.weight", {kv, h});
        take(p + "self_attn.o_proj.weight", {h, q});
        auto &gate = take(p + "mlp.gate_proj.weight", {f, h});
        auto &up = take(p + "mlp.up_proj.weight", {f, h});
        if (gate.tensor.type != up.tensor.type)
            gate.replaceType = up.replaceType = Rule::GGUFWeightReplaceForceBF16;
        take(p + "mlp.down_proj.weight", {h, f});
    }
    if (!found.empty()) throw std::invalid_argument("Unexpected Muse draft tensor " + found.begin()->first);
}

// Muse GGUF interleaves real and imaginary rows. Qwen3 consumes split
// halves. Move whole encoded rows, preserving the scale and all packed bits.
inline void SplitRotaryRows(uint8_t *data, size_t bytes, int rows, int headDim) {
    if (!data || rows <= 0 || headDim <= 0 || headDim % 2 || rows % headDim ||
        !bytes || bytes % rows) throw std::invalid_argument("Invalid Muse GGUF rotary matrix");
    const size_t stride = bytes / rows;
    std::vector<uint8_t> head(stride * headDim);
    for (int start = 0; start < rows; start += headDim) {
        auto *dst = data + start * stride;
        std::memcpy(head.data(), dst, head.size());
        for (int i = 0; i < headDim; ++i) {
            const int row = (i % 2) * (headDim / 2) + i / 2;
            std::memcpy(dst + row * stride, head.data() + i * stride, stride);
        }
    }
}

// Import can change the pitch (packed NVFP4) or move scales out of
// the row (MXFP4). Restore the layout of the actual resident matrix.
inline void SplitRotaryWeight(Data &weight, int headDim) {
    if (weight.dims.size() != 2) throw std::invalid_argument("Invalid Muse Q/K shape");
    const int rows = weight.dims[0], cols = weight.dims[1];
    if (weight.dataType == NVFP4 || weight.dataType == NVFP4_BLOCK_16_E4M3) {
        auto *scales = GetNVFP4ScaleData(weight);
        if (!scales || weight.blockK != 1) throw std::invalid_argument("Invalid Muse Q/K scales");
        SplitRotaryRows(weight.cpuData, GetNVFP4WeightBytes(rows, cols), rows, headDim);
        SplitRotaryRows(scales, GetNVFP4ScaleBytes(rows, cols, 1, weight.blockM), rows, headDim);
    } else {
        SplitRotaryRows(weight.cpuData, weight.GetBytes(), rows, headDim);
    }
}
}
