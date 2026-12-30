#include "model.h"
#include "models/muse_glimmer.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_runtime.h>
#endif
#include "gguf_fixture.h"
#include "../../src/models/muse_gguf.h"

#include <iostream>
#include <cmath>
#include <unistd.h>

using namespace fastllm;
using namespace gguf_fixture;

static void CheckProjector(const std::string &path, const std::string &file, bool paired) {
    constexpr int w = 64, patch = 14 * 14 * 3;
    Json::object meta{
        {"general.architecture", "clip"}, {"clip.vision.projector_type", paired ? "muse-glimmer-1.5" : "muse-glimmer"},
        {"clip.vision.block_count", 1}, {"clip.vision.patch_size", 14}, {"clip.vision.attention.head_count", 1},
        {"clip.vision.embedding_length", w}, {"clip.vision.feed_forward_length", 128},
        {"clip.vision.projection_dim", 256}, {"clip.vision.spatial_merge_size", 2}};
    std::vector<Tensor> tensors;
    auto add = [&](std::string key, std::vector<int> dims, float value = 0.f) {
        int count = 1;
        for (auto d : dims) count *= d;
        std::vector<float> data(count, value);
        if (key == "v.blk.0.attn_q.bias" || key == "v.blk.0.attn_q.weight")
            for (int r = 0; r < w; ++r) data[r * (count / w)] = r / 128.f;
        tensors.push_back(FloatTensor(key, dims, GGML_TYPE_F32, data));
    };
    add("v.patch_embd.weight", {w, 3, 14, 14}, .125f);
    if (paired) add("v.patch_embd.weight.1", {w, 3, 14, 14}, -.25f);
    add("v.position_embd.weight", {1024, w});
    for (std::string key : {"v.pre_ln", "v.post_ln", "v.blk.0.ln1", "v.blk.0.ln2"}) {
        add(key + ".weight", {w}, 1.f);
        add(key + ".bias", {w});
    }
    add("mm.0.weight", {128, 4 * w});
    add("mm.1.weight", {128, 128});
    add("mm.2.weight", {256, 128});
    for (std::string key : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
        int n = key == "ffn_up" ? 128 : w, k = key == "ffn_down" ? 128 : w;
        add("v.blk.0." + key + ".weight", {n, k});
        add("v.blk.0." + key + ".bias", {n});
    }
    Write(file, meta, tensors);
    auto model = CreateLLMModelFromGGUFFile(path, "", "", file);
    const auto &weights = model->weight.weight;
    const auto &emb = weights.at("model.vision_tower.patch_embedder.patch_embedding.weight");
    Check(emb.dims == std::vector<int>({w, paired ? patch * 2 : patch}), "temporal shape");
    auto *data = reinterpret_cast<const uint16_t *>(emb.cpuData);
    Check(half_to_float(data[0]) == .125f && half_to_float(data[patch]) == (paired ? -.25f : .125f),
          "temporal slice order");
    const std::string attn = "model.vision_tower.layers.0.attn.qkv.";
    const auto &qkv = weights.at(attn + "weight"), &bias = weights.at(attn + "bias");
    Check(qkv.dims == std::vector<int>({3 * w, w}) && bias.dims == std::vector<int>({3 * w}), "visual QKV");
    for (int i = 0; i < w; ++i) {
        const float expected = (i % (w / 2) * 2 + i / (w / 2)) / 128.f;
        Check(half_to_float(reinterpret_cast<const uint16_t *>(qkv.cpuData)[i * w]) == expected &&
              reinterpret_cast<const float *>(bias.cpuData)[i] == expected, "visual rotary permutation");
    }
    model->Prepare();
    Data frame(INT8, {2, 2, patch * 2}), device(INT32, {1});
    frame.Allocate(false);
    memset(frame.cpuData, 127, frame.GetBytes());
    device.Allocate(false);
    *reinterpret_cast<int *>(device.cpuData) = -1;
    std::vector<std::pair<Data, Data>> cache;
    std::vector<float> logits;
    std::vector<std::vector<float> *> outs{&logits};
    GenerationConfig gc;
    gc.top_k = 1;
    gc.output_logits = true;
    auto result = model->ForwardMultimodal(Data(FLOAT32, {1, 3}, std::vector<float>{3, 201, 4}), Data(),
            Data(FLOAT32, {1, 3}, std::vector<float>{0, 1, 2}), cache,
            {{"pixel_values", {&frame}}, {"vision_device", {&device}}}, gc, LastTokensManager(1, 0), &outs);
    Check(result.size() == 1 && logits.size() == 256, "Muse projector forward");
    for (auto x : logits) Check(std::isfinite(x), "non-finite projected logits");
}

int main(int argc, char **argv) try {
    const bool gpu = argc == 2 && std::string(argv[1]) == "--cuda";
#if defined(USE_CUDA) && !defined(USE_ROCM)
    int devices = 0;
    if (gpu && (cudaGetDeviceCount(&devices) != cudaSuccess || !devices || FastllmCudaRuntimeArch() < 70))
        return 77;
#else
    if (gpu) return 77;
#endif
    char directory[] = "/tmp/fastllm-muse-XXXXXX";
    Check(mkdtemp(directory) != nullptr, "create fixture directory");
    std::string path = std::string(directory) + "/model.gguf";
    struct Cleanup {
        std::string path, directory;
        ~Cleanup() { std::remove(path.c_str()); rmdir(directory.c_str()); }
    } cleanup{path, directory};
    unsetenv("FASTLLM_DFLASH_MODEL_PATH");

    constexpr int width = 256, head = 128, vocab = 256;
    {
        Data matrix(NVFP4);
        matrix.blockK = 1;
        matrix.blockM = 32;
        matrix.Resize({2 * head, width});
        matrix.UpdateUnitSize();
        matrix.Allocate();
        auto *scales = GetNVFP4ScaleData(matrix);
        Check(scales != nullptr, "MXFP4 scales");
        for (int i = 0; i < 2 * head; ++i) {
            std::memset(matrix.cpuData + i * width / 2, i, width / 2);
            std::memset(scales + i * width / 32, 255 - i, width / 32);
        }
        muse::SplitRotaryWeight(matrix, head);
        for (int i = 0; i < 2 * head; ++i) {
            int src = i / head * head + (2 * i) % head + (i % head) / (head / 2);
            Check(matrix.cpuData[(i + 1) * width / 2 - 1] == src &&
                  scales[(i + 1) * width / 32 - 1] == 255 - src, "MXFP4 scales follow Q/K rows");
        }
    }
    Json::array tokens;
    for (int i = 0; i < vocab; ++i) tokens.emplace_back("t" + std::to_string(i));
    tokens[201] = "<|patch|>";
    tokens[202] = "<|video|>";
    Json::object metadata{
        {"general.architecture", "muse-glimmer"}, {"general.name", "Muse GGUF fixture"},
        {"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.tokens", tokens},
        {"tokenizer.ggml.eos_token_id", 2}, {"tokenizer.ggml.bos_token_id", 1},
        {"muse-glimmer.block_count", 2}, {"muse-glimmer.embedding_length", width},
        {"muse-glimmer.feed_forward_length", 512}, {"muse-glimmer.context_length", 256},
        {"muse-glimmer.attention.head_count", 2}, {"muse-glimmer.attention.head_count_kv", 1},
        {"muse-glimmer.attention.key_length", head}, {"muse-glimmer.attention.value_length", head},
        {"muse-glimmer.attention.sliding_window", 64},
        {"muse-glimmer.attention.sliding_window_pattern", Json::array{1, 0}},
        {"muse-glimmer.rope.freq_base", 500000}, {"muse-glimmer.final_logit_softcapping", 20},
        {"muse-glimmer.logit_scale", 1}};
    std::vector<Tensor> tensors;
    auto norm = [&](std::string name, int columns, float scale) {
        tensors.push_back(FloatTensor(name + ".weight", {columns}, GGML_TYPE_F32, std::vector<float>(columns, scale)));
    };
    constexpr float q8Scale = 1.f / 2048;
    auto matrix = [&](std::string name, int rows, int columns) {
        std::vector<float> values(rows * columns);
        // The first column labels source rows. Exercise all remaining
        // channels with small, non-zero, signed projection weights.
        for (size_t i = 0; i < values.size(); ++i) {
            int code = i % columns ? int((uint32_t(i) * 514171u + 9871u) % 63) - 31 : int(i / columns % 121);
            values[i] = code * q8Scale;
        }
        tensors.push_back(FloatTensor(name + ".weight", {rows, columns}, GGML_TYPE_Q8_0, values, q8Scale));
    };
    matrix("token_embd", vocab, width);
    matrix("output", vocab, width);
    norm("output_norm", width, 1.f);
    for (int i = 0; i < 2; ++i) {
        std::string layer = "blk." + std::to_string(i) + ".";
        for (auto name : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            norm(layer + name, width, 1.25f);
        norm(layer + "attn_q_norm", head, 3.87f);
        norm(layer + "attn_k_norm", head, 1.f);
        for (auto name : {"attn_q", "attn_output", "attn_gate"}) matrix(layer + name, width, width);
        for (auto name : {"attn_k", "attn_v"}) matrix(layer + name, head, width);
        matrix(layer + "ffn_gate", 512, width);
        matrix(layer + "ffn_up", 512, width);
        matrix(layer + "ffn_down", width, 512);
    }
    Write(path, metadata, tensors);
    SetDeviceMap({{"cpu", 1}});
    SetThreads(2);
    bool rejected = false;
    if (!gpu) {
        auto model = CreateLLMModelFromGGUFFile(path, "");
        Check(model && model->model_struct == "muse_glimmer", "Muse architecture");
        auto &weights = model->weight.weight;
        const std::string prefix = "model.layers.0.";
        auto &qkv = weights.at(prefix + "self_attn.mergeqkv.weight");
        Check(qkv.dataType == DATA_GGUF_FORMAT && qkv.dims == std::vector<int>({512, width}), "compressed QKV");
        Check(weights.count(prefix + "self_attn.gate_proj.weight") == 1, "attention gate");
        Check(weights.count(prefix + "mlp.gateup_proj.weight") == 1, "fused FFN projection");
        Check(model->weight.dicts.at("layer_types").find("full_attention") != std::string::npos, "global attention");
        Check(model->weight.dicts.at("layer_rope_theta").find("500000") != std::string::npos, "local rotary base");
        const size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, width);
        for (int headIndex = 0; headIndex < 4; ++headIndex) {
            for (int i = 0; i < head; ++i) {
                const int source = headIndex == 3 ? i : i % (head / 2) * 2 + i / (head / 2);
                const int row = (headIndex == 1 ? head : 0) + source;
                Check(qkv.cpuData[(headIndex * head + i) * bytes + 2] == row % 121, "rotary row order");
            }
        }
        try { muse::SplitRotaryRows(qkv.cpuData, bytes * 3, 3, 2); }
        catch (const std::invalid_argument &) { rejected = true; }
        Check(rejected, "incomplete rotary head");
        model->Prepare();
        std::vector<std::pair<Data, Data>> cache;
        GenerationConfig conf;
        conf.top_k = 1;
        conf.output_logits = true;
        std::vector<float> logits;
        std::vector<std::vector<float> *> out{&logits};
        for (int step = 0; step < 2; ++step) {
            std::vector<float> tokens = step ? std::vector<float>{6.f} : std::vector<float>{2.f, 3.f, 4.f};
            std::vector<float> pos = step ? std::vector<float>{3.f} : std::vector<float>{0.f, 1.f, 2.f};
            const std::vector<int> shape{1, int(tokens.size())};
            auto next = model->ForwardBatch(1, Data(FLOAT32, shape, tokens), Data(), Data(FLOAT32, shape, pos),
                                            cache, conf, LastTokensManager(1, 0), &out);
            Check(next.size() == 1 && next.front() >= 0 && next.front() < vocab, "GGUF forward token");
            Check(logits.size() == vocab, "GGUF logits shape");
            for (float x : logits) Check(std::isfinite(x), "non-finite GGUF output");
            Check(cache.size() == 2, "GGUF layer count");
            for (const auto &layer : cache) {
                for (const auto *kv : {&layer.first, &layer.second}) {
                    const int length = (int(kv->pageIndex.size()) - 1) * kv->pageLen + kv->lastPageLen;
                    Check(length == 3 + step, "GGUF KV append");
                }
            }
        }
    } else {
        SetDeviceMap({{"cuda", 1}});
        SetCudaGraph(false);
        SetCudaEmbedding(true);
        SetMaxTokens(1024);
    }
    if (!gpu) {
        Cleanup projector{std::string(directory) + "/mmproj.gguf", directory};
        CheckProjector(path, projector.path, true);
        CheckProjector(path, projector.path, false);
    }
    const std::string assistant = std::string(directory) + "/dflash.gguf";
    Cleanup removeDraft{assistant, directory};
    Json::object draftMeta{
        {"general.architecture", "dflash"}, {"dflash.block_count", 1},
        {"dflash.embedding_length", width}, {"dflash.feed_forward_length", 512},
        {"dflash.context_length", 256}, {"dflash.attention.head_count", 2},
        {"dflash.attention.head_count_kv", 1}, {"dflash.attention.key_length", head},
        {"dflash.attention.value_length", head}, {"dflash.attention.sliding_window", 64},
        {"dflash.attention.layer_norm_rms_epsilon", 1e-5}, {"dflash.rope.freq_base", 500000},
        {"dflash.attention.sliding_window_pattern", Json::array{1}}, {"dflash.block_size", 8},
        {"dflash.target_layers", Json::array{1}}, {"dflash.conv_kernel_size", 2},
        {"dflash.conv_group_size", 16}, {"dflash.selector_rank", 32}, {"dflash.selector_top_k", 16},
        {"tokenizer.ggml.mask_token_id", 255}};
    tensors.clear();
    matrix("fc", width, width);
    norm("output_norm", width, 1.f);
    norm("enc.output_norm", width, 1.f);
    matrix("selector_hidden", 32, width);
    for (auto name : {"selector_predecessor", "selector_successor"}) matrix(name, vocab, 32);
    for (auto name : {"blk.0.attn_norm", "blk.0.ffn_norm"}) norm(name, width, 1.f);
    for (auto name : {"blk.0.attn_q_norm", "blk.0.attn_k_norm"}) norm(name, head, 1.f);
    for (auto name : {"blk.0.attn_conv_", "blk.0.ffn_conv_"}) {
        matrix(std::string(name) + "proj", 64, width);
        tensors.push_back(FloatTensor(std::string(name) + "base", {2, 2, width}, GGML_TYPE_F16,
                                      std::vector<float>(4 * width, .5f)));
    }
    for (auto name : {"blk.0.attn_q", "blk.0.attn_output"}) matrix(name, width, width);
    for (auto name : {"blk.0.attn_k", "blk.0.attn_v"}) matrix(name, head, width);
    matrix("blk.0.ffn_gate", 512, width);
    matrix("blk.0.ffn_up", 512, width);
    matrix("blk.0.ffn_down", width, 512);
    Write(assistant, draftMeta, tensors);
    setenv("FASTLLM_DFLASH_MODEL_PATH", assistant.c_str(), 1);
    auto paired = CreateLLMModelFromGGUFFile(path, "");
    unsetenv("FASTLLM_DFLASH_MODEL_PATH");
    const auto &w = paired->weight.weight;
    std::string error;
    const auto targets = Json::parse(paired->weight.dicts.at("dflash.dflash_config.target_layer_ids"), error);
    Check(error.empty() && targets == Json(Json::array{0}), "DFlash feature boundary");
    const auto &draftQkv = w.at("dflash.layers.0.self_attn.mergeqkv.weight");
    Check(draftQkv.dataType == BFLOAT16 && draftQkv.dims == std::vector<int>({512, width}), "DFlash QKV");
    Check(BFloat16BitsToFloat32(((uint16_t *)draftQkv.cpuData)[width]) == q8Scale, "draft rotary order");
    Check(w.at("dflash.layers.0.mlp.gateup_proj.weight").dataType == DATA_GGUF_FORMAT, "DFlash packed MLP");
    Check(w.at("dflash.candidate_selector.predecessor_codebook").dataType == BFLOAT16, "selector precision");
    Check(!w.count("dflash.layers.0.self_attn.k_proj.weight"), "duplicate draft K");
    draftMeta["dflash.target_layers"] = Json::array{0};
    rejected = false;
    try { muse::DraftConfig(draftMeta, vocab, 2); }
    catch (const std::invalid_argument &) { rejected = true; }
    Check(rejected, "zero-based GGUF boundary");
    if (gpu) {
        paired->SetDataType(BFLOAT16);
        paired->SetKVCacheDataType(BFLOAT16);
        paired->maxBatch = 2;
        paired->verbose = true;
        paired->SetChunkedPrefillSize(128);
        paired->AutoWarmup();
        GenerationConfig config;
        config.top_k = 1;
        config.output_token_limit = 13;
        const int a = paired->LaunchResponseTokens({2, 3, 4}, config);
        const int b = paired->LaunchResponseTokens({4, 3, 2, 5}, config);
        for (int handle : {a, b}) {
            Check(handle >= 0, "launch GGUF draft");
            for (int i = 0; i < config.output_token_limit; ++i) {
                int t = paired->FetchResponseTokens(handle);
                Check(t >= 0 && t < vocab, "draft output");
            }
            Check(paired->FetchResponseTokens(handle) == -1, "draft stop");
        }
        std::cout << "PASS Muse DFlash2 verification" << std::endl;
        return 0;
    }
    std::cout << "PASS Muse GGUF Q8 mapping, rotary rows, prefill and decode\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
