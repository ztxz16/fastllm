#pragma once

#include "gguf.h"
#include "utils.h"
#include <map>
#include <cstring>
#include <stdexcept>

namespace fastllm::muse {
// Use the regular GGUF reader and the same visual tower and adapter as HF.
// The returned head width is also used to permute Q/K biases during loading.
inline int AppendVision(WeightMap &weights, const json11::Json &target, const std::vector<std::string> &files,
                        std::vector<ReadGGUFTask> &tasks) {
    using Rule = GGUFWeightReplaceRule;
    if (files.empty()) throw std::invalid_argument("Missing Muse GGUF projector");
    json11::Json config;
    ReadGGUFMetaData(files.front(), config);
    const auto &meta = config["params"];
    const std::string kind = meta["clip.vision.projector_type"].string_value();
    const int width = meta["clip.vision.embedding_length"].int_value();
    const int heads = meta["clip.vision.attention.head_count"].int_value();
    const int mlp = meta["clip.vision.feed_forward_length"].int_value();
    const int layers = meta["clip.vision.block_count"].int_value();
    const int output = std::stoi(weights.dicts.at("hidden_size"));
    if (meta["general.architecture"].string_value() != "clip" ||
        (kind != "muse-glimmer" && kind != "muse-glimmer-1.5") ||
        meta["clip.vision.patch_size"] != 14 || meta["clip.vision.spatial_merge_size"] != 2 ||
        meta["clip.vision.projection_dim"] != output || layers < 1 || layers > 256 ||
        width < 4 || width > 16384 || heads < 1 || heads > width || width % (heads * 4) ||
        mlp < 1 || mlp > 65536)
        throw std::invalid_argument("Incompatible Muse GGUF projector");
    std::vector<ReadGGUFTask> raw;
    for (const auto &file : files) AppendGGUFTasks("muse_glimmer_mmproj", file, raw);
    std::map<std::string, ReadGGUFTask *> sources;
    for (auto &task : raw) {
        if (!sources.emplace(task.name, &task).second)
            throw std::invalid_argument("Duplicate Muse projector tensor " + task.name);
    }
    auto take = [&](const std::string &key, const std::vector<int> &shape) -> ReadGGUFTask & {
        auto it = sources.find(key);
        if (it == sources.end() || it->second->tensor.dims != shape)
            throw std::invalid_argument("Invalid or missing Muse projector tensor " + key);
        auto &task = *it->second;
        sources.erase(it);
        return task;
    };
    auto append = [&](const std::string &key, const std::string &target,
                      const std::vector<int> &shape, bool matrix = false) {
        auto &task = take(key, shape);
        task.name = target;
        task.replaceType = matrix ? Rule::GGUFWeightReplaceForceFP16 : Rule::GGUFWeightReplaceForceFP32;
        tasks.emplace_back(std::move(task));
    };
    const std::string base = "model.vision_tower.";
    // Each GGUF patch tensor holds one time slice. Image-only projectors
    // already sum the two slices, so keep just the single stored slice.
    const int frames = sources.count("v.patch_embd.weight.1") ? 2 : 1;
    constexpr int patch = 3 * 14 * 14;
    auto &embedding = weights[base + "patch_embedder.patch_embedding.weight"];
    embedding.dataType = FLOAT16;
    embedding.UpdateUnitSize();
    embedding.Resize({width, frames * patch});
    embedding.Allocate(false);
    for (int i = 0; i < frames; ++i) {
        auto &task = take(i ? "v.patch_embd.weight.1" : "v.patch_embd.weight", {width, 3, 14, 14});
        if (task.tensor.type != GGML_TYPE_F32)
            throw std::invalid_argument("Expected F32 Muse patch embedding");
        Data slice;
        WeightImportGGUFTensor(&slice, &task.tensor, task.fileName, task.offset, Rule::GGUFWeightReplaceForceFP16);
        for (int row = 0; row < width; ++row) {
            auto *dst = embedding.cpuData + (row * frames + i) * patch * 2;
            std::memcpy(dst, slice.cpuData + row * patch * 2, patch * 2);
        }
    }
    append("v.position_embd.weight", base + "patch_embedder.position_embedding_table.weight", {1024, width});
    auto norm = [&](const std::string &src, const std::string &dst) {
        for (auto key : {".weight", ".bias"}) append(src + key, dst + key, {width});
    };
    norm("v.pre_ln", base + "ln_pre");
    norm("v.post_ln", base + "ln_post");
    auto mm = sources.find("mm.0.weight");
    if (mm == sources.end() || mm->second->tensor.dims.size() != 2)
        throw std::invalid_argument("Missing Muse visual adapter");
    const int intermediate = mm->second->tensor.dims[0];
    if (intermediate <= 0 || intermediate > 65536)
        throw std::invalid_argument("Invalid Muse adapter width");
    append("mm.0.weight", "model.vision_adapter.fc1.weight", {intermediate, 4 * width}, true);
    append("mm.1.weight", "model.vision_adapter.fc2.weight", {intermediate, intermediate}, true);
    append("mm.2.weight", "model.vision_projection.weight", {output, intermediate}, true);
    json11::Json::array layout;
    for (int i = 0; i < layers; ++i) {
        const auto src = "v.blk." + std::to_string(i) + ".";
        const auto dst = base + "layers." + std::to_string(i) + ".";
        layout.emplace_back((i + 1) % 4 == 0 || i + 1 == layers ? "full_attention" : "window_attention");
        norm(src + "ln1", dst + "norm1");
        norm(src + "ln2", dst + "norm2");
        auto linear = [&](const std::string &name, const std::string &target, int n, int k) {
            append(src + name + ".weight", dst + target + ".weight", {n, k}, true);
            append(src + name + ".bias", dst + target + ".bias", {n});
        };
        for (auto key : {"q", "k", "v"})
            linear(std::string("attn_") + key, std::string("attn.") + key + "_proj", width, width);
        linear("attn_out", "attn.proj", width, width);
        linear("ffn_up", "mlp.fc1", mlp, width);
        linear("ffn_down", "mlp.fc2", width, mlp);
    }
    if (!sources.empty()) throw std::invalid_argument("Unexpected Muse projector tensor " + sources.begin()->first);
    auto &d = weights.dicts;
    d["vision_config.hidden_size"] = std::to_string(width);
    d["vision_config.num_attention_heads"] = std::to_string(heads);
    d["vision_config.num_hidden_layers"] = std::to_string(layers);
    d["vision_config.layer_types"] = json11::Json(layout).dump();
    d["vision_config.pos_emb_height"] = d["vision_config.pos_emb_width"] = "32";
    d["vision_config.rope_parameters.rope_theta"] = "10000";
    d["vision_config.layer_norm_eps"] = "1e-5";
    d["vision_config.patch_size"] = "14";
    d["vision_config.merge_size"] = d["vision_config.patch_temporal"] = "2";
    d["vision_config.use_ij_pos_encoding"] = kind == "muse-glimmer-1.5" ? "true" : "false";
    const auto &tokens = target["tokenizer.ggml.tokens"].array_items();
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].string_value() == "<|patch|>") d["image_token_id"] = std::to_string(i);
        if (tokens[i].string_value() == "<|video|>") d["video_token_id"] = std::to_string(i);
    }
    if (!d.count("image_token_id"))
        throw std::invalid_argument("Muse projector requires a tokenizer with the image placeholder");
    return width / heads;
}
}
