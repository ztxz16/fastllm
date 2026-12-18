#include "utils/qwen38_hybrid.h"
#include "../../src/models/qwen4_exp_graph.h"
#include "../../src/models/qwen4_exp_execution.h"
#include "model.h"
#include "models/qwen4_exp.h"
#include "executor.h"
#include "utils.h"
#include "devices/disk/diskdevice.h"
#include "gguf.h"
#include "basalt.h"
#include "json11.hpp"
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

#if defined(USE_CUDA) && !defined(USE_ROCM)
namespace fastllm { void Float32ToFloat16(float *, uint16_t *, int); }
#endif

using namespace fastllm;
using Json = json11::Json;
namespace {
void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
using Bytes = std::vector<uint8_t>;
template<class T> void Put(Bytes &out, T value) {
    const auto *p = reinterpret_cast<const uint8_t *>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}
void String(Bytes &out, const std::string &s) {
    Put<uint64_t>(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
void Value(Bytes &out, const Json &value) {
    if (value.is_string()) { Put<uint32_t>(out, 8); String(out, value.string_value()); }
    else if (value.is_array()) {
        const bool strings = !value.array_items().empty() && value[0].is_string();
        Put<uint32_t>(out, 9); Put<uint32_t>(out, strings ? 8 : 10);
        Put<uint64_t>(out, value.array_items().size());
        for (const auto &n : value.array_items()) {
            if (strings) String(out, n.string_value());
            else Put<uint64_t>(out, n.number_value());
        }
    } else { Put<uint32_t>(out, 10); Put<uint64_t>(out, value.number_value()); }
}
struct Tensor { std::string name; std::vector<int> dims; ggml_type type; Bytes bytes; };
Tensor FloatTensor(const std::string &name, const std::vector<int> &dims, ggml_type type,
                   const std::vector<float> &values) {
    Tensor t{name, dims, type, {}};
    if (type == GGML_TYPE_Q6_K) {
        t.bytes.resize(ggml_row_size(type, values.size()));
        quantize_row_q6_K_ref(values.data(), reinterpret_cast<block_q6_K *>(t.bytes.data()), values.size());
        return t;
    }
    if (type == GGML_TYPE_Q8_0) {
        Check(values.size() % 32 == 0, "Q8 fixture block alignment");
        for (size_t b = 0; b < values.size(); b += 32) {
            Put<uint16_t>(t.bytes, float_to_half(0.125f));
            for (int c = 0; c < 32; ++c) Put<int8_t>(t.bytes, int8_t(values[b + c] * 8));
        }
        return t;
    }
    for (float value : values) {
        if (type == GGML_TYPE_F32) Put(t.bytes, value);
        else if (type == GGML_TYPE_F16) Put<uint16_t>(t.bytes, float_to_half(value));
        else { uint32_t bits; std::memcpy(&bits, &value, 4); Put<uint16_t>(t.bytes, bits >> 16); }
    }
    return t;
}
void Write(const std::string &path, const Json::object &metadata, const std::vector<Tensor> &tensors) {
    Bytes header, payload;
    Put<uint32_t>(header, 0x46554747); Put<uint32_t>(header, 3);
    Put<uint64_t>(header, tensors.size()); Put<uint64_t>(header, metadata.size());
    for (const auto &item : metadata) { String(header, item.first); Value(header, item.second); }
    for (const auto &t : tensors) {
        String(header, t.name); Put<uint32_t>(header, t.dims.size());
        for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) Put<uint64_t>(header, *it);
        Put<uint32_t>(header, t.type); Put<uint64_t>(header, payload.size());
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        payload.resize((payload.size() + 31) / 32 * 32);
    }
    header.resize((header.size() + 31) / 32 * 32);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(header.data()), header.size());
    file.write(reinterpret_cast<const char *>(payload.data()), payload.size());
    Check(file.good(), "fixture write failed");
}
struct Fixture {
    std::string directory;
    std::vector<std::string> files;
    Json::object meta;
    Fixture(bool tpExperts = false, int expertCount = 2, bool patternedExperts = false,
            ggml_type gateType = GGML_TYPE_IQ2_XS, int vocab = 32) {
        const int expertWidth = tpExperts ? 64 : 32;
        char name[] = "/tmp/fastllm-qwen4-gguf-XXXXXX";
        Check(mkdtemp(name) != nullptr, "fixture directory failed"); directory = name;
        for (int i = 1; i <= 3; ++i) files.push_back(directory + "/tiny-0000" + std::to_string(i) + "-of-00003.gguf");
        meta = {{"general.architecture", "qwen4exp"}, {"general.name", "Qwen4 GGUF regression"},
            {"tokenizer.ggml.eos_token_id", 8}, {"tokenizer.ggml.bos_token_id", 6}};
        Json::array tokens;
        for (int i = 0; i < vocab; ++i) tokens.emplace_back("token" + std::to_string(i));
        meta["tokenizer.ggml.tokens"] = tokens;
        meta["tokenizer.ggml.model"] = "gpt2";
        const Json::object config = {{"block_count", 2}, {"embedding_length", 256}, {"vocab_size", vocab},
            {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 4},
            {"expert_count", expertCount}, {"expert_used_count", 1}, {"expert_feed_forward_length", expertWidth},
            {"ssm.group_count", 2}, {"ssm.time_step_rank", 6}, {"ssm.state_size", 4},
            {"ssm.inner_size", 24}, {"ssm.conv_kernel", 4},
            {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 4},
            {"attention.indexer.head_count", 2}, {"attention.indexer.key_length", 4},
            {"attention.indexer.top_k", 8}, {"attention.compress_ratios", Json::array{0, 2}},
            {"ple.layers", Json::array{1}}, {"ple.ngram_size", 3}, {"ple.heads_per_ngram", 1},
            {"embedding_length_per_layer_input", 32}, {"ple.conv_kernel", 4}, {"ple.eos_token_id", 6},
            {"ple.layer_multipliers", Json::array{23703573157769.0, 20109073645365.0, 8052911324071.0}},
            {"ple.head_offsets", Json::array{0, 5}}, {"ple.head_vocab_sizes", Json::array{5, 7}}};
        for (const auto &item : config) meta["qwen4exp." + item.first] = item.second;
        Write(files[0], meta, {}); // Real distribution has a metadata-only first shard.
        std::vector<Tensor> tensors;
        Tensor embedding{"token_embd.weight", {vocab, 256}, GGML_TYPE_IQ4_XS,
                         Bytes(vocab * ggml_row_size(GGML_TYPE_IQ4_XS, 256))};
        for (int row = 0; row < vocab; ++row) {
            auto &block = reinterpret_cast<block_iq4_xs *>(embedding.bytes.data())[row];
            block.d = float_to_half((row + 1) / 1024.0f);
            block.scales_h = row * 1973;
            for (int i = 0; i < 4; ++i) block.scales_l[i] = row * 13 + i * 71;
            for (int i = 0; i < 128; ++i) block.qs[i] = row * 17 + i * 29;
        }
        tensors.push_back(std::move(embedding));
        if (vocab > 32) {
            std::vector<float> head(vocab * 256);
            for (size_t i = 0; i < head.size(); ++i) head[i] = float(int(i % 97) - 48) / 32;
            tensors.push_back(FloatTensor("output.weight", {vocab, 256}, GGML_TYPE_Q8_0, head));
        }
        auto rows = [&](const std::string &name, int prefix, int headDim, int columns, ggml_type type) {
            const int count = prefix + 6 * headDim;
            std::vector<float> values(count * columns);
            for (int r = 0; r < prefix; ++r) for (int c = 0; c < columns; ++c) values[r * columns + c] = -1;
            // Encode the original grouped heads into llama.cpp's tiled order.
            for (int key = 0; key < 2; ++key) for (int v = 0; v < 3; ++v)
                for (int d = 0; d < headDim; ++d) for (int c = 0; c < columns; ++c)
                    values[(prefix + (v * 2 + key) * headDim + d) * columns + c] = key * 3 + v + 1;
            tensors.push_back(FloatTensor(name, columns == 1 ? std::vector<int>{count} :
                std::vector<int>{count, columns}, type, values));
        };
        rows("blk.0.attn_qkv.weight", 16, 4, 256, GGML_TYPE_Q8_0);
        rows("blk.0.attn_gate.weight", 0, 4, 256, GGML_TYPE_Q8_0);
        rows("blk.0.ssm_alpha.weight", 0, 1, 256, GGML_TYPE_F32);
        rows("blk.0.ssm_beta.weight", 0, 1, 256, GGML_TYPE_F32);
        rows("blk.0.ssm_conv1d.weight", 16, 4, 4, GGML_TYPE_F32);
        rows("blk.0.ssm_dt.bias", 0, 1, 1, GGML_TYPE_F32);
        tensors.push_back(FloatTensor("blk.0.ssm_a", {6}, GGML_TYPE_F32, {-1, -4, -2, -5, -3, -6}));
        std::vector<float> out(256 * 24);
        for (int row = 0; row < 256; ++row) for (int key = 0; key < 2; ++key)
            for (int v = 0; v < 3; ++v) for (int d = 0; d < 4; ++d)
                out[row * 24 + (v * 2 + key) * 4 + d] = key * 3 + v + 1;
        tensors.push_back(FloatTensor("blk.0.ssm_out.weight", {256, 24}, GGML_TYPE_F16, out));
        for (int layer = 0; layer < 2; ++layer) {
            tensors.push_back(FloatTensor("blk." + std::to_string(layer) + ".ffn_gate_inp_shexp.weight",
                {256}, GGML_TYPE_F32, std::vector<float>(256, .5f)));
            tensors.push_back(FloatTensor("blk." + std::to_string(layer) + ".hc_attn_down.weight",
                {4, 512}, GGML_TYPE_BF16, std::vector<float>(4 * 512, layer + .25f)));
        }
        for (const auto &kind : {"q", "k"}) {
            const int rows = kind == std::string("q") ? 8 : 4;
            tensors.push_back(FloatTensor("blk.1.indexer." + std::string(kind) + "_proj.weight",
                {rows, 256}, GGML_TYPE_BF16, std::vector<float>(rows * 256, rows)));
            tensors.push_back(FloatTensor("blk.1.indexer." + std::string(kind) + "_norm.weight",
                {4}, GGML_TYPE_F32, std::vector<float>(4, 1.25f)));
        }
        tensors.push_back(FloatTensor("output_hc_norm.weight", {512}, GGML_TYPE_F32, std::vector<float>(512, 1.5f)));
        tensors.push_back(FloatTensor("output_hc_up.weight", {512, 4}, GGML_TYPE_BF16,
                                      std::vector<float>(512 * 4, .75f)));
        for (int layer = 0; layer < (tpExperts ? 2 : 1); ++layer)
        for (const auto &kind : {"gate", "up", "down"}) {
            const bool down = kind == std::string("down");
            const ggml_type type = down ? GGML_TYPE_IQ4_NL : gateType;
            const std::vector<int> dims = down ? std::vector<int>{expertCount, 256, expertWidth} : std::vector<int>{expertCount, expertWidth, 256};
            const size_t bytes = expertCount * dims[1] * ggml_row_size(type, dims[2]);
            Bytes payload(bytes, 0);
            const int projectionTag = patternedExperts ? (down ? 23 : kind == std::string("up") ? 11 : 0) : 0;
            if (tpExperts || patternedExperts) for (size_t i = 0; i < bytes; ++i)
                payload[i] = (i / ggml_row_size(type, dims[2]) + 17 * i + layer + projectionTag) % 63;
            tensors.push_back({"blk." + std::to_string(layer) + ".ffn_" + std::string(kind) + "_exps.weight", dims, type, payload});
        }
        tensors.push_back(FloatTensor("blk.1.ple_conv1d.weight", {512, 4}, GGML_TYPE_F32, std::vector<float>(512 * 4, .25f)));
        Write(files[1], {}, tensors);
        Tensor ple{"per_layer_token_embd.weight", {12, 32}, GGML_TYPE_IQ4_NL, {}};
        for (int row = 0; row < 12; ++row) {
            Put<uint16_t>(ple.bytes, 0x3c00); // IQ4_NL block scale = 1.
            for (int col = 0; col < 16; ++col) ple.bytes.push_back(row | ((15 - row) << 4));
        }
        Write(files[2], {}, {ple});
    }
    ~Fixture() { for (const auto &file : files) unlink(file.c_str()); rmdir(directory.c_str()); }
};
float At(Data &data, size_t i) {
    Check(data.cpuData && data.dataDevice == DataDevice::CPU, "expected CPU weight");
    if (data.dataType == FLOAT32) return reinterpret_cast<float *>(data.cpuData)[i];
    if (data.dataType == DATA_GGUF_FORMAT) {
        std::vector<float> row(data.dims.back());
        const size_t columns = data.dims.back();
        ggml_type_to_float(static_cast<ggml_type>(data.ggmlType))(
            data.cpuData + i / columns * ggml_row_size(static_cast<ggml_type>(data.ggmlType), columns), row.data(), columns);
        return row[i % columns];
    }
    Check(data.dataType == FLOAT16, "unexpected dense dtype");
    return half_to_float(reinterpret_cast<uint16_t *>(data.cpuData)[i]);
}

// Build a sparse Basalt v2 archive with two experts and distinct per-projection scales.
void TestBasaltImport(const std::string &directory) {
    const std::string path = directory + "/experts.basalt";
    const uint64_t align = 2U << 20, matrixBytes = 64 * 36, stride = 3 * matrixBytes + 16;
    const Json params = Json::object{{"general.architecture", "qwen4exp"}, {"qwen4exp.block_count", 1},
        {"qwen4exp.expert_count", 2}, {"qwen4exp.embedding_length", 64},
        {"qwen4exp.expert_feed_forward_length", 64}, {"qwen4exp.ple.layers", Json::array{0}}};
    const Json matrix = Json::object{{"shape", Json::array{64, 1}}, {"type_id", 8}, {"offset", 0}, {"bytes", 68}};
    const auto meta = Json(Json::object{{"gguf_kv", params}, {"tensors", Json::object{{"output.weight", matrix}}}}).dump();
    const std::string layout = "# experts v6: test\n0 40 40 0 " + std::to_string(stride) + "\n";
    Bytes expert(2 * stride);
    for (int e = 0; e < 2; ++e) {
        for (int j = 0; j < 3; ++j) {
            const float scale = float(e * 3 + (j == 1 ? 0 : j) + 1);
            const auto pos = e * stride + j * matrixBytes;
            for (size_t row = 0; row < 64; ++row) {
                for (size_t group = 0; group < 4; ++group) {
                    expert[pos + row * 36 + group] = (row * 4 + group + e + j) % 128;
                    for (size_t col = 0; col < 8; ++col)
                        expert[pos + row * 36 + 4 + group * 8 + col] =
                            (row * 31 + group * 23 + col * 13 + e * 3 + j) % 256;
                }
            }
            std::memcpy(&expert[e * stride + 3 * matrixBytes + 4 * j], &scale, 4);
        }
    }
    std::vector<std::pair<std::string, Bytes>> sections = {
        {"meta", Bytes(meta.begin(), meta.end())}, {"gguf", Bytes(68)},
        {"experts.layout", Bytes(layout.begin(), layout.end())}, {"experts", std::move(expert)}};
    const uint64_t fileBytes = sections.size() * align + sections.back().second.size();
    Bytes header{'B','A','S','A','L','T','M','F'};
    Put<uint32_t>(header, 2); Put<uint32_t>(header, sections.size()); Put(header, fileBytes); header.resize(64);
    std::ofstream out(path, std::ios::binary);
    for (size_t i = 0; i < sections.size(); ++i) {
        const auto &[name, data] = sections[i];
        const auto start = header.size();
        header.insert(header.end(), name.begin(), name.end()); header.resize(start + 64);
        Put<uint64_t>(header, (i + 1) * align); Put<uint64_t>(header, data.size()); header.resize(start + 128);
        out.seekp((i + 1) * align);
        out.write(reinterpret_cast<const char *>(data.data()), data.size());
    }
    out.seekp(0); out.write(reinterpret_cast<const char *>(header.data()), header.size()); out.close();
    auto model = ReadBasaltModel(path, true);
    Check(model.weights.size() == 7 && model.weights.front().name == "lm_head.weight", "Basalt backbone mapping");
    for (size_t i = 1; i < model.weights.size(); ++i) {
        auto &t = model.weights[i];
        const size_t j = (i - 1) % 3, e = (i - 1) / 3;
        const char *role[] = {"gate", "up", "down"};
        Check(t.name == "model.language_model.layers.0.mlp.experts." + std::to_string(e) + "." +
                        role[j] + "_proj.weight", "Basalt expert name");
        Check(t.offset == 4 * align + e * stride + j * matrixBytes, "Basalt expert offset");
        Data w;
        WeightImportGGUFTensor(&w, &t.tensor, t.fileName, t.offset, t.replaceType, model.expertScales.at(t.name));
        Check(w.dataType == NVFP4_BLOCK_16_E4M3 && w.blockK == 1 && w.blockM == 16 &&
              w.scales == std::vector<float>{float(j == 1 ? i - 1 : i)} && w.GetBytes() == matrixBytes,
              "Basalt expert layout or outer scale changed");
        const auto *scales = GetNVFP4ScaleData(w);
        const auto *source = sections.back().second.data() + e * stride + j * matrixBytes;
        Check(scales == w.cpuData + 64 * 32, "Basalt expert scale plane offset");
        for (size_t row = 0; row < 64; ++row) {
            const uint8_t *block = source + row * 36;
            for (size_t group = 0; group < 4; ++group) {
                Check(scales[row * 4 + group] == (block[group] == 0x7f ? 0 : block[group]),
                      "Basalt expert block scale changed");
                for (size_t col = 0; col < 16; ++col) {
                    const auto original = block[4 + group * 8 + col % 8];
                    const auto imported = w.cpuData[row * 32 + group * 8 + col / 2];
                    Check(((original >> (col < 8 ? 0 : 4)) & 15) ==
                          ((imported >> (col % 2 * 4)) & 15), "Basalt expert FP4 code changed");
                }
            }
        }
    }
    // A different up scale on just the last expert must preserve independent
    // scales and one consistent storage layout for every expert in the layer.
    std::fstream patch(path, std::ios::in | std::ios::out | std::ios::binary);
    const float differentUp = 2.5f;
    patch.seekp(4 * align + stride + 3 * matrixBytes + sizeof(float));
    patch.write(reinterpret_cast<const char *>(&differentUp), sizeof(float));
    patch.close();
    auto independent = ReadBasaltModel(path, true);
    for (size_t i = 1; i < independent.weights.size(); ++i) {
        auto &t = independent.weights[i];
        Data w;
        WeightImportGGUFTensor(&w, &t.tensor, t.fileName, t.offset, t.replaceType, independent.expertScales.at(t.name));
        float outer;
        std::memcpy(&outer, w.cpuData, sizeof(outer));
        Check(w.dataType == NVFP4_BLOCK_16_E4M3_PACKED &&
              outer == (i == 5 ? differentUp : model.expertScales.at(t.name)), "independent Basalt scales");
    }
    // Add a small HC8 table with six padding scales per row. Its dense
    // counterpart deliberately contains different bytes.
    const std::string hcName = "output_hc_down.weight";
    Bytes hc{'B','A','S','A','L','T','H','8'};
    Put<uint32_t>(hc, 1); Put<uint32_t>(hc, 1);
    hc.insert(hc.end(), hcName.begin(), hcName.end()); hc.resize(144);
    for (uint32_t n : {2, 64, 8, 0}) Put(hc, n);
    Put<uint64_t>(hc, 256); Put<uint64_t>(hc, 160); hc.resize(256);
    for (int k = 0; k < 128; ++k) hc.push_back(uint8_t(7*k));
    for (int k = 0; k < 16; ++k) Put<uint16_t>(hc, float_to_half(float(k+1)));
    auto dense = matrix.object_items();
    dense["shape"] = Json::array{64, 2}; dense["bytes"] = 256;
    dense["type_id"] = int(GGML_TYPE_BF16); dense["section"] = "experts";
    auto newMeta = Json(Json::object{{"gguf_kv", params},
            {"tensors", Json::object{{"output.weight", matrix}, {hcName, dense}}}}).dump();
    const auto dataOffset = 5 * align;
    uint64_t end = dataOffset + hc.size(), metaBytes = newMeta.size();
    uint32_t count = 5;
    Bytes section{'h','c','8'}; section.resize(64);
    Put(section, dataOffset); Put<uint64_t>(section, hc.size()); section.resize(128);
    patch.open(path, std::ios::in | std::ios::out | std::ios::binary);
    patch.seekp(12); patch.write((const char *)&count, 4); patch.write((const char *)&end, 8);
    patch.seekp(64 + 72); patch.write((const char *)&metaBytes, 8);
    patch.seekp(64 + 4 * 128); patch.write((const char *)section.data(), section.size());
    patch.seekp(align); patch.write(newMeta.data(), newMeta.size());
    patch.seekp(dataOffset); patch.write((const char *)hc.data(), hc.size()); patch.close();
    auto packed = ReadBasaltModel(path, true);
    auto hit = std::find_if(packed.weights.begin(), packed.weights.end(),
                           [&](const auto &task) { return task.tensor.name == hcName; });
    Check(hit != packed.weights.end() && hit->replaceType == GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8,
          "HC8 did not replace dense source");
    Data hcWeight;
    WeightImportGGUFTensor(&hcWeight, &hit->tensor, hit->fileName, hit->offset, hit->replaceType);
    for (int g = 0; g < 4; ++g) {
        const auto *b = hcWeight.cpuData + g * sizeof(block_q8_0);
        Check(!std::memcmp(b, hc.data() + 384 + 2 * ((g/2)*8 + g%2), 2) &&
              !std::memcmp(b+2, hc.data()+256+g*32, 32), "HC8 weight or scale bits changed");
    }
    patch.open(path, std::ios::in | std::ios::out | std::ios::binary);
    patch.seekp(dataOffset + 16 + 136); patch.put(7); patch.close();
    bool badStride = false;
    try { ReadBasaltModel(path, true); } catch (const std::runtime_error &) { badStride = true; }
    Check(badStride, "invalid HC8 scale stride accepted");
    Check(truncate(path.c_str(), fileBytes - 1) == 0, "truncate Basalt fixture");
    bool rejected = false;
    try { CreateLLMModelFromFile(path); } catch (const std::runtime_error &) { rejected = true; }
    unlink(path.c_str());
    Check(rejected, "truncated Basalt archive accepted");
}

#if defined(USE_CUDA) && !defined(USE_ROCM)
int TestSm75Hc() {
    using namespace fastllm::qwen4;
    using Rule = GGUFWeightReplaceRule;
    if (FastllmCudaGetDeviceCount() < 1) return 77;
    FastllmCudaSetDevice(0);
    if (FastllmCudaRuntimeArch() != 75 || !DecodeFusion::Current().hasLocalKernels()) return 77;
    static_cast<Executor *>(GetExecutor())->SetFirstDevice("cuda");
    std::vector<ReadGGUFTask> tasks;
    auto add = [&](const char *suffix, int rows, int cols) {
        auto name = std::string("model.language_model.layers.0.attn_hyper_connection.") + suffix;
        ggml_tensor t{};
        t.type = GGML_TYPE_Q8_0;
        t.dims = {rows, cols};
        tasks.emplace_back(name, nullptr, t, "", 0, Rule::GGUFWeightReplaceForceFP16);
    };
    add("input_mix_weight_down.weight", 256, 8192);
    add("input_mix_weight_up.weight", 8192, 256);
    SelectPackedHyperWeights({{"cuda:0", 1}}, tasks);
    Check(tasks[0].replaceType == Rule::GGUFWeightReplaceForceFP16, "unpaired Q8 HC import");
    add("block_inject_weight.weight", 4, 8192);
    SelectPackedHyperWeights({{"cuda:0", 1}, {"cuda:1", 1}}, tasks);
    Check(tasks[0].replaceType == Rule::GGUFWeightReplaceForceFP16, "multi-device Q8 HC import");
    SelectPackedHyperWeights({{"cuda:0", 1}}, tasks);
    Check(tasks[0].replaceType == Rule::GGUFWeightReplaceDirect &&
          tasks[1].replaceType == Rule::GGUFWeightReplaceDirect &&
          tasks[2].replaceType == Rule::GGUFWeightReplaceForceFP16, "Q8 HC import policy");

    auto fill = [](Data &out, int rows, int cols, float base, DataType type) {
        std::vector<float> a(rows * cols);
        for (int i = 0; i < rows * cols; ++i) a[i] = base + 0.5f * std::sin(i * 0.19f);
        Data f(FLOAT32, {rows, cols}, a);
        f.ToDevice(CUDA, std::vector<int>{0});
        ToDataType(f, out, type);
    };
    Data down, up, qd, qu, inject, norm;
    auto pair = [&](int index, Data &q, Data &fp) {
        q.dataType = DATA_GGUF_FORMAT;
        q.ggmlType = GGML_TYPE_Q8_0;
        q.Resize(tasks[index].tensor.dims);
        q.Allocate(false);
        auto *blocks = reinterpret_cast<block_q8_0 *>(q.cpuData);
        const int elements = q.dims[0] * q.dims[1];
        Check(q.GetBytes() == elements / 32 * sizeof(block_q8_0), "Q8 HC fixture size");
        for (int i = 0; i < elements / 32; ++i) {
            blocks[i].d = float_to_half((i % 97 + 1) * 0.000002f);
            for (int k = 0; k < 32; ++k) blocks[i].qs[k] = (i * 31 + k * 17) % 256 - 128;
        }
        Bytes bytes(q.cpuData, q.cpuData + q.GetBytes());
        std::vector<float> values(elements);
        dequantize_row_q8_0(blocks, values.data(), values.size());
        // Use the same rounding as the GGUF ForceFP16 import path.
        fp.dataType = FLOAT16;
        fp.Resize(q.dims);
        fp.Allocate(false);
        Float32ToFloat16(values.data(), reinterpret_cast<uint16_t *>(fp.cpuData), elements);
        for (Data *w : {&q, &fp}) {
            w->name = tasks[index].name;
            w->weightType = WeightType::LINEAR;
            w->isModelWeight = w->isGGUFData = true;
            w->ToDevice(CUDA, std::vector<int>{0});
        }
        return bytes;
    };
    const auto db = pair(0, qd, down), ub = pair(1, qu, up);
    fill(norm, 1, 8192, 1, FLOAT32);
    fill(inject, 4, 8192, 0, FLOAT16);
    Sm75ReductionScope ordered(true);
    Check(Sm75ReductionScope::Ordered(), "Q8 HC test requires ordered reduction");
    DirectVerifyWeights verify(true);
    auto compare = [](Data (&v)[2]) {
        v[0].ToDevice(CPU);
        v[1].ToDevice(CPU);
        Check(v[0].dims == v[1].dims && v[0].GetBytes() == v[1].GetBytes() &&
              !memcmp(v[0].cpuData, v[1].cpuData, v[0].GetBytes()), "ordered Q8 HC differs from FP16 expansion");
    };
    for (int rows : {1, 4, 6, 8}) {
        Data x, block, prev, r[2], m[2], inj[2];
        fill(x, rows, 8192, 0, FLOAT32);
        fill(block, rows, 2048, 0.1f, rows == 1 ? FLOAT16 : FLOAT32);
        fill(prev, rows, 4, 0.7f, FLOAT32);
        for (int i : {0, 1})
            Check(TryFusedDecodeHyperMix(x, &block, nullptr, &prev, norm, i ? qd : down, i ? qu : up,
                                        &inject, &r[i], m[i], &inj[i], FLOAT16, 4, 1e-6f, 0), "HC fusion missed");
        compare(r);
        compare(m);
        compare(inj);
    }
    for (int rows : {9, 12, 16}) {
        Data x, block, prev, r, m, inj;
        fill(x, rows, 8192, 0, FLOAT32);
        fill(block, rows, 2048, 0.1f, FLOAT32);
        fill(prev, rows, 4, 0.7f, FLOAT32);
        GgufVerifyScope packed(true);
        Check(TryFusedDecodeHyperMix(x, &block, nullptr, &prev, norm, qd, qu,
                                    &inject, &r, m, &inj, FLOAT16, 4, 1e-6f, 0), "packed Q8 HC verification missed");
        for (Data *data : {&r, &m, &inj}) data->ToDevice(CPU);
        for (int offset : {0, 8}) {
            const int n = std::min(8, rows - offset);
            auto slice = [&](Data &out, Data &in) {
                out.FakeFrom(in, size_t(offset) * in.dims.back() * in.unitSize);
                out.Resize({n, in.dims.back()});
            };
            Data a, b, c, refR, refM, refInj;
            slice(a, x);
            slice(b, block);
            slice(c, prev);
            Check(TryFusedDecodeHyperMix(a, &b, nullptr, &c, norm, qd, qu, &inject,
                                        &refR, refM, &refInj, FLOAT16, 4, 1e-6f, 0), "Q8 HC reference missed");
            auto checkTile = [&](Data &out, Data &tile) {
                tile.ToDevice(CPU);
                Check(!memcmp(out.cpuData + size_t(offset) * out.dims.back() * out.unitSize,
                              tile.cpuData, tile.GetBytes()), "packed Q8 HC tile differs");
            };
            checkTile(r, refR);
            checkTile(m, refM);
            checkTile(inj, refInj);
        }
    }
    for (int rows : {32, 512}) {
        Data x, block, prev, residual, scales, proj, m[2], inj[2];
        fill(x, rows, 8192, 0, FLOAT32);
        fill(block, rows, 2048, 0.2f, FLOAT16);
        fill(prev, rows, 4, 0.6f, FLOAT32);
        Check(TryFactoredNorm(x, block, prev, norm, 4, 1e-6f, residual, scales, proj), "HC prefill norm missed");
        for (int i : {0, 1})
            Check(TryFactoredHyperMix(residual, proj, scales, norm, i ? qd : down, inject, i ? qu : up,
                                      4, m[i], inj[i], FLOAT16), "HC prefill mix missed");
        compare(m);
        compare(inj);
    }
    qd.ToDevice(CPU);
    qu.ToDevice(CPU);
    Check(!memcmp(qd.cpuData, db.data(), db.size()) && !memcmp(qu.cpuData, ub.data(), ub.size()),
          "HC repack changed Q8 bytes");
    puts("PASS: SM75 GGUF Q8 HC import, fused decode, prefill and byte-exact restore");
    return 0;
}

void TestPackedHyperMix(const std::string &path) {
    auto model = ReadBasaltModel(path, true);
    std::ifstream io(path, std::ios::binary);
    uint64_t values = 0, matrices = 0;
    for (auto &t : model.weights) {
        if (t.replaceType != GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8) continue;
        Data w;
        WeightImportGGUFTensor(&w, &t.tensor, t.fileName, t.offset, t.replaceType);
        size_t rows = w.dims[0], cols = w.dims[1], blocks = cols/32, stride = (blocks+7) & ~size_t(7);
        Bytes payload(rows*(cols+2*stride));
        io.seekg(t.offset);
        Check(bool(io.read((char *)payload.data(), payload.size())), "cannot read HC8 reference");
        const auto *scales = payload.data()+rows*cols;
        for (size_t r=0; r<rows; ++r) for (size_t b=0; b<blocks; ++b) {
            const size_t at = r*blocks+b;
            const auto *dst = w.cpuData + at*sizeof(block_q8_0);
            Check(!std::memcmp(dst, scales+2*(r*stride+b), 2) &&
                  !std::memcmp(dst+2, payload.data()+at*32, 32), "HC8 packed weight mismatch");
        }
        values += rows*cols; ++matrices;
    }
    std::cout << "Verified " << values << " HC8 weight codes and their scales in " << matrices << " matrices.\n";
    Data down, up, inject;
    auto read = [&](std::string name, Data &dst) {
        for (auto &t : model.weights) if (t.tensor.name == name) {
            Check(t.replaceType == GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8, "missing HC8 task");
            WeightImportGGUFTensor(&dst, &t.tensor, t.fileName, t.offset, t.replaceType);
            std::vector<float> f(dst.dims[0] * dst.dims[1]);
            dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(dst.cpuData), f.data(), f.size());
            return f;
        }
        throw std::runtime_error("missing " + name);
    };
    const auto d = read("blk.0.hc_attn_down.weight", down);
    const auto u = read("blk.0.hc_attn_up.weight", up);
    const auto j = read("blk.0.hc_attn_inject.weight", inject);
    const int rank = down.dims[0], channels = down.dims[1], groups = inject.dims[0], width = channels / groups;
    auto dot = [](const float *a, const float *b, int n) {
        double s = 0;
        for (int k = 0; k < n; ++k) s += double(a[k]) * b[k];
        return s;
    };
    auto sigmoid = [](double x) {return 1.0 / (1.0 + std::exp(-x));};
    for (int rows : {1, 3, 8, 17}) {
        Data x(FLOAT32, {1,rows,channels}), y, injection;
        x.Allocate();
        std::vector<float> mix(rows*width), gates(rows*groups), low(rank);
        for (int r = 0; r < rows; ++r) {
            float *in = reinterpret_cast<float *>(x.cpuData) + r * channels;
            for (int c = 0; c < channels; ++c) in[c] = std::sin((r+1)*0.013f*c) + std::cos(c*0.2f);
            for (int i = 0; i < rank; ++i) {
                const double z = dot(in, d.data()+i*channels, channels) / groups;
                low[i] = z*sigmoid(z);
            }
            for (int h = 0; h < groups; ++h) {
                gates[r*groups+h] = 2*sigmoid(dot(in,j.data()+h*channels,channels)/groups);
                for (int c = 0; c < width; ++c) {
                    const int col = h*width+c;
                    mix[r*width+c] += in[col]*sigmoid(dot(low.data(),u.data()+col*rank,rank))/groups;
                }
            }
        }
        x.ToDevice(CUDA, std::vector<int>{0});
        auto compare = [&](Data &actual, const std::vector<float> &ref) {
            Data host(actual); host.ToDevice(CPU);
            double diff=0, norm=0;
            for (size_t k=0; k<ref.size(); ++k) {
                double v = reinterpret_cast<const float *>(host.cpuData)[k];
                diff += (v-ref[k])*(v-ref[k]); norm += double(ref[k])*ref[k];
            }
            const double l2 = std::sqrt(diff/norm);
            std::cout << "rows=" << rows << " normalized L2=" << l2 << "\n";
            Check(l2 < (rows <= 8 ? 3e-6 : 2e-3), "HC8 output differs from FP64 reference");
        };
        for (bool gated : {true, false}) {
            if (!gated && rows > 8) continue;
            Check(qwen4::TryPackedHyperMix(x, down, up, gated ? &inject : nullptr, groups, FLOAT32,
                                           y, gated ? &injection : nullptr), "HC8 dispatch declined");
            compare(y,mix);
            if (gated) compare(injection,gates);
        }
    }
}
#endif

void TestFloatImport(const std::string &directory) {
    // Exercise both shared floating-point import destinations, including
    // the F32 copy path and an actual quantized source at a nonzero offset.
    const std::string path = directory + "/float-import.bin";
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_IQ4_NL}) {
        Bytes payload;
        std::vector<float> expected(64);
        for (int i = 0; i < 64; ++i) expected[i] = (i % 32 < 16 ? 1.0f : 13.0f);
        if (type == GGML_TYPE_IQ4_NL) {
            for (int row = 0; row < 2; ++row) {
                Put<uint16_t>(payload, 0x3c00);
                payload.insert(payload.end(), 16, 0x98);
            }
        } else {
            payload = FloatTensor("import", {2, 32}, type, expected).bytes;
        }
        {
            std::ofstream file(path, std::ios::binary);
            file << "offset!";
            file.write(reinterpret_cast<const char *>(payload.data()), payload.size());
            Check(file.good(), "float import fixture write failed");
        }
        Data layout(DATA_GGUF_FORMAT, int(type), {2, 32});
        auto tensor = *static_cast<ggml_tensor *>(layout.ggmlTensor);
        tensor.name = "float-import";
        tensor.dims = {2, 32};
        for (auto mode : {GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32,
                          GGUFWeightReplaceRule::GGUFWeightReplaceForceFP16}) {
            Data output;
            std::string filename = path;
            WeightImportGGUFTensor(&output, &tensor, filename, 7, mode);
            Check(output.isGGUFData && output.dims == std::vector<int>({2, 32}), "float import metadata");
            Check(output.dataType == (mode == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32
                  ? FLOAT32 : FLOAT16), "float import destination type");
            for (int i = 0; i < 64; ++i) Check(At(output, i) == expected[i], "float import conversion");
        }
    }
    unlink(path.c_str());
}

static Tensor MakeEmbeddingTable(ggml_type type, int vocab, int width) {
    Tensor table{"token_embd.weight", {vocab, width}, type, Bytes(vocab * ggml_row_size(type, width))};
    for (size_t i = 0; i < table.bytes.size(); ++i) table.bytes[i] = (i*73 + i/7 + 19) % 256;
    const size_t blockBytes = ggml_type_size(type);
    for (size_t b = 0; b < table.bytes.size()/blockBytes; ++b) {
        auto *block = table.bytes.data() + b * blockBytes;
        const uint16_t scale = float_to_half(float(int(b % 29) - 14) / 4096);
        if (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K) block += blockBytes - 2;
        if (type == GGML_TYPE_Q2_K) block += blockBytes - 4;
        std::memcpy(block, &scale, sizeof(scale));
        if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
            type == GGML_TYPE_Q4_1) {
            const uint16_t minimum = float_to_half(float(b % 13) / 8192);
            std::memcpy(block + 2, &minimum, sizeof(minimum));
        }
    }
    return table;
}

void TestEmbeddingImport(const Fixture &fixture) {
    Qwen38ForwardScope qwenDispatch;
    const std::string name = "model.language_model.embed_tokens.weight";
    // Compare against the previous full-table FP32 import, including repeated
    // indices, the last vocabulary row, and FP16 token IDs/output conversion.
    for (auto source : {GGML_TYPE_IQ4_XS, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        const std::string path = fixture.directory + "/embedding.gguf";
        const auto table = MakeEmbeddingTable(source, 32, 256);
        Write(path, {{"general.architecture", "qwen4exp"}}, {table});
        for (bool cudaEmbedding : {true, false}) {
            SetCudaEmbedding(cudaEmbedding);
            std::vector<ReadGGUFTask> tasks;
            AppendGGUFTasks("qwen4_exp", path, tasks);
            auto task = std::find_if(tasks.begin(), tasks.end(), [&](const ReadGGUFTask &t) {
                return t.name == name;
            });
            Check(task != tasks.end(), "missing embedding import task");
            Check(task->replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect,
                  "embedding placement policy");
            // Match the loader's AddEmptyWeight placeholder before direct import.
            Data weight(FLOAT32, {1}), reference(FLOAT32, {1});
            WeightImportGGUFTensor(&weight, &task->tensor, task->fileName, task->offset, task->replaceType);
            WeightImportGGUFTensor(&reference, &task->tensor, task->fileName, task->offset,
                                  GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32);
            auto *storage = weight.cpuData;
            const size_t bytes = weight.GetBytes();
            for (DataType type : {FLOAT32, FLOAT16}) {
                for (const std::vector<float> &ids : {std::vector<float>{31}, {31, 0, 15, 31, 1}}) {
                    Data input(type, {1, (int)ids.size()}, ids), actual, expected;
                    auto &executor = *static_cast<Executor *>(GetExecutor());
                    DataDict packed{{"input", &input}, {"weight", &weight}, {"output", &actual}};
                    DataDict dense{{"input", &input}, {"weight", &reference}, {"output", &expected}};
                    executor.RunOnDevice("cpu", "Embedding", packed, {}, {});
                    executor.RunOnDevice("cpu", "Embedding", dense, {}, {});
                    Check(actual.dims == expected.dims && actual.dataType == expected.dataType &&
                          actual.GetBytes() == expected.GetBytes() &&
                          std::memcmp(actual.cpuData, expected.cpuData, actual.GetBytes()) == 0,
                          "packed embedding changed decoded values or output dtype");
                }
            }
            Check(weight.cpuData == storage && weight.GetBytes() == bytes,
                  "embedding lookup reallocated the weight");
            Check(weight.dataType == (source == GGML_TYPE_BF16 ? BFLOAT16 :
                                      source == GGML_TYPE_F16 ? FLOAT16 : DATA_GGUF_FORMAT) &&
                  bytes == table.bytes.size() && std::memcmp(storage, table.bytes.data(), bytes) == 0,
                  "embedding import changed table storage");
        }
        unlink(path.c_str());
    }
    std::cout << "PASS: packed Qwen4 embedding matches FP32 import and respects CUDA policy\n";
}
}
namespace fastllm {
struct Qwen4GGUFTestAccess {
#if defined(USE_CUDA) && !defined(USE_ROCM)
    static Data *MapEmbedding(Qwen4ExpModel &model, ReadGGUFTask &task, int width) {
        model.embed_dim = width;
        auto &table = model.weight[model.languagePrefix + "embed_tokens.weight"];
        WeightImportGGUFTensor(&table, &task.tensor, task.fileName, task.offset, task.replaceType);
        const auto *original = table.cpuData;
        SetCudaEmbedding(false);
        const bool graph = GetFastllmEnv().cudaGraph;
        SetCudaGraph(true);
        model.PrepareMappedEmbedding({0});
        SetCudaGraph(graph);
        SetCudaEmbedding(true);
        if (!model.embeddingRegistration) {
            Check(table.cpuData == original && !table.cudaData, "failed mapping changed host embedding");
            return nullptr;
        }
        Check(table.IsMappedCudaEmbedding() && table.cpuData == original,
              "mapped embedding did not preserve the original storage");
        return &table;
    }
#endif
    static void CheckVisionCpuActivationType() {
        ApplyDeviceMap({{"cpu", 1}}, 1, 1);
        setenv("FASTLLM_QWEN4_VISION_DEVICE", "cpu", 1);
        std::vector<float> reference;
        for (DataType type : {FLOAT32, FLOAT16, BFLOAT16}) {
            Qwen4ExpModel m;
            m.dataType = type;
            m.deviceMap = {{"cpu", 1}};
            m.visionDepth = 1; m.visionHiddenSize = 8;
            m.visionNumHeads = 2; m.visionHeadDim = 4;
            m.visionIntermediateSize = 12; m.visionOutHiddenSize = 8;
            m.visionNumPositionEmbeddings = 4; m.visionNumGridPerSide = 2;
            m.visionPatchSize = 2; m.visionTemporalPatchSize = 2;
            m.visionSpatialMergeSize = 2;
            m.visionImageMean = {0.5f, 0.5f, 0.5f};
            m.visionImageStd = {0.5f, 0.5f, 0.5f};
            auto put = [&](const std::string &name, std::vector<int> dims, bool norm = false) {
                int count = 1; for (int dim : dims) count *= dim;
                std::vector<float> values(count);
                for (int i = 0; i < count; ++i)
                    values[i] = norm ? 1.0f : 0.02f * std::sin(float(i + 1));
                Data value(FLOAT32, dims, values);
                if (dims.size() > 1) ToDataType(value, FLOAT16);
                m.weight.weight["model.visual." + name].CopyFrom(value);
            };
            auto linear = [&](const std::string &name, int out, int in) {
                put(name + ".weight", {out, in}); put(name + ".bias", {out});
            };
            auto norm = [&](const std::string &name, int dim) {
                put(name + ".weight", {dim}, true); put(name + ".bias", {dim});
            };
            linear("patch_embed.proj", 8, 24);
            put("pos_embed.weight", {4, 8});
            norm("blocks.0.norm1", 8); norm("blocks.0.norm2", 8);
            linear("blocks.0.attn.qkv", 24, 8); linear("blocks.0.attn.proj", 8, 8);
            linear("blocks.0.mlp.linear_fc1", 12, 8); linear("blocks.0.mlp.linear_fc2", 8, 12);
            norm("merger.norm", 8);
            linear("merger.linear_fc1", 32, 32); linear("merger.linear_fc2", 8, 32);
            std::vector<float> pixels(4 * 4 * 3);
            for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = float((i * 31) % 256);
            Data raw(FLOAT32, {4, 4, 3}, pixels), grid(FLOAT32, {1, 3}, {1, 2, 2}), output;
            std::vector<std::vector<int>> grids;
            m.EncodeVisualItems({&raw}, &grid, false, output, grids);
            Check(output.dataType == FLOAT32 && output.dims == std::vector<int>({1, 1, 8}), "CPU vision output shape");
            const float *data = reinterpret_cast<const float *>(output.cpuData);
            std::vector<float> values(data, data + 8);
            for (float value : values) Check(std::isfinite(value), "CPU vision nonfinite output");
            if (reference.empty()) reference = values;
            else Check(reference == values, "CPU vision must not depend on language activation dtype");
            Data replay;
            m.EncodeVisualItems({&raw}, &grid, false, replay, grids);
            Check(std::memcmp(output.cpuData, replay.cpuData, 8 * sizeof(float)) == 0,
                  "CPU vision replay must be deterministic");
            for (auto &entry : m.weight.weight) Check(entry.second.dataDevice == DataDevice::CPU, "CPU vision moved a weight to GPU");
        }
        unsetenv("FASTLLM_QWEN4_VISION_DEVICE");
        std::cout << "CPU vision activation regression passed" << std::endl;
    }
    static void CheckRemoteMoeDispatch() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        setenv("FASTLLM_QWEN38_REMOTE_GRAPH", "1", 1);
        SetCudaGraph(true);
        for (int source : {0, 1}) for (DataType type : {FLOAT32, FLOAT16})
        for (int rows : {1, 4, 8}) for (int format : {-1, int(GGML_TYPE_IQ2_XS), int(GGML_TYPE_Q2_0),
                                                     int(GGML_TYPE_IQ3_XXS), int(GGML_TYPE_IQ3_S)}) {
            const int owner = 1 - source, hidden = 256, intermediate = 256, experts = 4;
            const std::string dense = "cuda:" + std::to_string(source);
            const std::string remote = "cuda:" + std::to_string(owner);
            SetDeviceMap({{dense, 1}}); SetMoeDeviceMap({{remote, 1}});
            Qwen4ExpModel model;
            model.block_cnt = 1; model.executionMode = ExecutionMode::Hybrid;
            model.deviceMap = {{dense, 1}}; model.moeDeviceMap = {{remote, 1}};
            std::vector<std::unique_ptr<Data>> storage(2 * experts);
            std::vector<Data *> weights(2 + 2 * experts, nullptr), bias(weights.size(), nullptr);
            for (int expert = 0; expert < experts; ++expert) for (int projection = 0; projection < 2; ++projection) {
                const std::vector<int> dims = projection ? std::vector<int>{hidden, intermediate}
                                                        : std::vector<int>{2 * intermediate, hidden};
                auto &weight = storage[2 * expert + projection];
                if (format < 0) {
                    weight.reset(new Data(NVFP4_BLOCK_16_E4M3, dims));
                    weight->blockK = 1; weight->blockM = 16; weight->Allocate();
                    std::memset(weight->cpuData, 0, weight->GetBytes());
                    const size_t packed = GetNVFP4WeightBytes(dims[0], dims[1]);
                    std::memset(weight->cpuData + packed, 0x38, size_t(dims[0]) * dims[1] / 16);
                    for (int row = 0; row < dims[0]; ++row) {
                        const int col = (row * 17 + expert * 7) % dims[1];
                        weight->cpuData[size_t(row) * dims[1] / 2 + col / 2] = (row % 3 ? 2 : 10) << ((col & 1) * 4);
                    }
                    weight->scales = projection ? std::vector<float>{.125f} : std::vector<float>{.5f, .25f};
                } else {
                    const auto quant = static_cast<ggml_type>(format);
                    weight.reset(new Data(DATA_GGUF_FORMAT, quant, dims)); weight->Allocate();
                    unsigned random = expert * 17 + projection + 937;
                    for (size_t i = 0; i < weight->GetBytes(); ++i) {
                        random = random * 1664525u + 1013904223u; weight->cpuData[i] = random >> 24;
                    }
                    const uint16_t scale = float_to_half(1.f / 256);
                    for (size_t i = 0; i < weight->GetBytes(); i += ggml_type_size(quant))
                        std::memcpy(weight->cpuData + i, &scale, sizeof(scale));
                }
                weight->directMemory = true;
                weight->ToDevice(CUDA, std::vector<int>{owner});
                weights[2 + 2 * expert + projection] = weight.get();
            }
            Qwen4ExpModel::MoEExecutionPlan plan{ExecutionMode::Gpu, 0,
                "model.layers.0.mlp.", &weights, &bias};
            Qwen4ExpModel::MoEPrepared prepared;
            Data input(type, {1, rows, hidden}, std::vector<float>(rows * hidden, 0.125f)), output;
            input.ToDevice(CUDA, std::vector<int>{source});
            prepared.index.dataType = INT32; prepared.index.Resize({rows, 2});
            prepared.index.ToDevice(CUDA, std::vector<int>{source}, false); prepared.index.Allocate(false);
            prepared.score.CopyFrom(Data(FLOAT32, {rows, 2}, std::vector<float>(2 * rows, 0.5f)));
            prepared.score.ToDevice(CUDA, std::vector<int>{source});
            prepared.result.sharedOutput.CopyFrom(Data(type, {1, rows, hidden}, std::vector<float>(rows * hidden, 0.25f)));
            prepared.result.sharedOutput.ToDevice(CUDA, std::vector<int>{source});
            std::vector<int> indices(rows * 2);
            FastllmCudaCopyFromHostToDevice(prepared.index.cudaData, indices.data(), indices.size() * sizeof(int));
            auto run = [&] {
                ApplyDeviceMap(model.deviceMap, 1, 1);
                model.RunMoE(plan, input, output, false, nullptr, &prepared, [] {});
            };
            const void *inputPointer = input.cudaData, *indexPointer = prepared.index.cudaData,
                       *scorePointer = prepared.score.cudaData;
            run(); FastllmCudaSyncCurrentThreadStream();
            Check(prepared.remote != nullptr, "resident GPU plan bypassed remote hybrid workspace");
            void *graph = nullptr, *exec = nullptr; std::vector<void *> pins;
            Check(FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaGraphMemoryPoolBegin() &&
                  FastllmCudaGraphBeginCapture(), "remote model capture begin");
            run();
            Check(FastllmCudaGraphEndCapture(&graph) && graph && FastllmCudaGraphMemoryPoolEnd(pins) &&
                  FastllmCudaGraphInstantiate(graph, &exec), "remote model capture finish");
            std::vector<unsigned char> expected(output.GetBytes()), actual(expected.size());
            for (int pass = 0; pass < 16; ++pass) {
                std::vector<float> values(rows * hidden);
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = float(int((i * 13 + pass * 3) % 53) - 26) / 32;
                Data changed(type, input.dims, values);
                FastllmCudaCopyFromHostToDevice(input.cudaData, changed.cpuData, changed.GetBytes());
                for (size_t i = 0; i < indices.size(); ++i) indices[i] = (i + pass) % experts;
                FastllmCudaCopyFromHostToDevice(prepared.index.cudaData, indices.data(), indices.size() * sizeof(int));
                run(); FastllmCudaSyncCurrentThreadStream();
                FastllmCudaCopyFromDeviceToHost(expected.data(), output.cudaData, expected.size());
                Check(FastllmCudaGraphLaunch(exec), "remote model replay");
                FastllmCudaSyncCurrentThreadStream();
                FastllmCudaCopyFromDeviceToHost(actual.data(), output.cudaData, actual.size());
                Check(expected == actual, "remote model graph differs from eager execution");
                Check(input.cudaData == inputPointer && prepared.index.cudaData == indexPointer &&
                      prepared.score.cudaData == scorePointer && input.dataDeviceIds == std::vector<int>{source} &&
                      prepared.index.dataDeviceIds == input.dataDeviceIds && prepared.score.dataDeviceIds == input.dataDeviceIds,
                      "remote model migrated dense graph routing buffers");
            }
            FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
            FastllmCudaGraphMemoryPoolRelease(pins);
            std::printf("PASS: Qwen4 remote GPU-plan graph source=%d type=%d rows=%d format=%d 16 exact replays\n", source, int(type), rows, format);
        }
#endif
    }

    static void CheckFullAttentionGraph() {
#ifdef USE_CUDA
        SetDeviceMap({{"cuda:0", 1}});
        SetKVCacheInCPU(false);
        FastllmCudaSetDevice(0);
        static_cast<Executor *>(GetExecutor())->SetFirstDevice("cuda");
        Qwen4ExpModel m;
        m.dataType = FLOAT16; m.embed_dim = 16;
        m.head_dim = 256; m.rotary_dim = 64; m.num_attention_heads = 2; m.num_key_value_heads = 1;
        m.indexerHeads = 2; m.indexerKvHeads = 1; m.indexerHeadDim = 128;
        m.indexerCompressRatio = 4; m.indexerBudget = 128;
        m.executionMode = ExecutionMode::Hybrid;
        const std::string prefix = "mtp.layers.0.self_attn.";
        auto weight = [&](const std::string &name, std::vector<int> shape, bool norm) {
            size_t size = 1; for (int n : shape) size *= n;
            std::vector<float> values(size);
            for (size_t i = 0; i < size; ++i) values[i] = norm ? 1.f : (int((i * 37 + name.size()) % 101) - 50) / 256.f;
            m.weight.weight[prefix + name].CopyFrom(Data(norm ? FLOAT32 : FLOAT16, shape, values));
        };
        weight("q_proj.weight", {1024,16}, false); weight("k_proj.weight", {256,16}, false);
        weight("v_proj.weight", {256,16}, false); weight("o_proj.weight", {16,512}, false);
        weight("q_norm.weight", {256}, true); weight("k_norm.weight", {256}, true);
        weight("indexer.index_qk_proj.weight", {384,16}, false);
        weight("indexer.q_layernorm.weight", {128}, true); weight("indexer.k_layernorm.weight", {128}, true);
        m.qsaKeyNormValues[0] = std::vector<float>(128, 1);
        auto inputs = [&](int begin, int rows, Data &input, Data &pos) {
            std::vector<float> values(rows * 16), positions(rows);
            for (size_t i=0;i<values.size();++i) values[i]=(int((i*13+begin)%79)-39)/64.f;
            for (int i=0;i<rows;++i) positions[i]=begin+i;
            input.CopyFrom(Data(FLOAT16,{1,rows,16},values)); pos.CopyFrom(Data(FLOAT32,{1,rows},positions));
            input.ToDevice(CUDA, std::vector<int>{0}); pos.ToDevice(CUDA, std::vector<int>{0});
        };
        // A custom mask can hide the current token as well as future tokens.
        // Only the second query should change when it can see just the first key.
        {
            Data input, pos, causal, custom;
            inputs(0, 2, input, pos);
            auto run = [&](bool hideSelf, Data &result) {
                Qwen4ExpModel::RequestState state;
                Data key(FLOAT16), value(FLOAT16), mask = Qwen4BuildCausalMask(0, 2);
                if (hideSelf) ((float *)mask.cpuData)[3] = 1;
                ToDataType(mask, FLOAT16);
                m.RunFullAttentionWithPrefix(0, prefix, input, mask, pos, !hideSelf, key, value, state, result);
                result.ToDevice(CPU);
            };
            run(false, causal);
            run(true, custom);
            const size_t rowBytes = causal.GetBytes() / 2;
            Check(rowBytes && causal.dims == custom.dims &&
                  !std::memcmp(causal.cpuData, custom.cpuData, rowBytes) &&
                  std::memcmp(causal.cpuData + rowBytes, custom.cpuData + rowBytes, rowBytes),
                  "custom attention mask");
        }
        auto relativeError = [](Data &expected, Data &actual) {
            Check(expected.dims == actual.dims, "attention output shape");
            ToDataType(actual, FLOAT32);
            actual.ToDevice(CPU);
            double error = 0, norm = 0;
            for (uint64_t i = 0; i < expected.Count(0); ++i) {
                const double a = ((float *)expected.cpuData)[i], b = ((float *)actual.cpuData)[i];
                Check(std::isfinite(b), "attention nonfinite output");
                error += (a - b) * (a - b);
                norm += a * a;
            }
            return std::sqrt(error / std::max(norm, 1e-20));
        };
        double worst = 0, worstImplicit = 0;
        for (int previous : {31, 127, 128, 129}) for (int rows : {1, 2, 3, 4}) {
            Qwen4ExpModel::RequestState reference, candidate;
            Qwen4ExpModel::DecodeCudaGraphState graph;
            graph.device = 0;
            Data refKey(FLOAT16), refValue(FLOAT16), key(FLOAT16), value(FLOAT16), input, pos, ignored;
            inputs(0, previous, input, pos);
            Data mask = Qwen4BuildCausalMask(0, previous);
            m.RunFullAttentionWithPrefix(0,prefix,input,mask,pos,true,refKey,refValue,reference,ignored);
            m.RunFullAttentionWithPrefix(0,prefix,input,mask,pos,true,key,value,candidate,ignored);
            // Deliberately reserve far beyond the live history: attention
            // padding must be bounded independently from the KV allocation.
            Data append(FLOAT16, {1, rows, 256});
            Qwen4EnsureAppendCapacity(key,append,1,128,kQwen4DenseCacheMaxGrowth,true,8192);
            Qwen4EnsureAppendCapacity(value,append,1,128,kQwen4DenseCacheMaxGrowth,true,8192);
            inputs(previous,rows,input,pos);
            mask.CopyFrom(Qwen4BuildCausalMask(previous,rows));
            Data expected, actual;
            m.RunFullAttentionWithPrefix(0,prefix,input,mask,pos,true,refKey,refValue,reference,expected);
            ToDataType(expected, FLOAT32);
            expected.ToDevice(CPU);
            // Exercise the ordinary eager suffix path independently of the graph.
            if (rows > 1) {
                Qwen4ExpModel::RequestState state;
                Data k(FLOAT16), v(FLOAT16), x, p, implicit;
                inputs(0, previous, x, p);
                m.RunFullAttentionWithPrefix(0,prefix,x,Data(),p,true,k,v,state,ignored);
                m.RunFullAttentionWithPrefix(0,prefix,input,Data(),pos,true,k,v,state,implicit);
                const double relative = relativeError(expected, implicit);
                Check(relative < .005, "implicit attention differs from causal mask");
                worstImplicit = std::max(worstImplicit, relative);
            }
            std::vector<uint64_t> signature;
            Check(m.PrepareFullAttentionGraphStorage(0,key,value,candidate,rows,0,nullptr,signature), "attention graph storage");
            Qwen4PrepareDecodeGraphTensor(graph.positionIds,pos,0);
            Qwen4PrepareDecodeGraphWorkspace(graph.decodeMeta,INT32,{1},0);
            FastllmCudaCopyFromHostToDevice(graph.decodeMeta.cudaData,&previous,sizeof(int));
            const bool dense = previous < m.indexerBudget;
            const int width = dense ? Qwen4DenseGraphWidth(previous+rows,131) : 131;
            int blocks=Qwen4AxisCapacity(*candidate.indexerBlockKeyTensors[0],0);
            Qwen4PrepareDecodeGraphWorkspace(graph.qsaScoreWorkspaces[0],FLOAT32,{rows,blocks},0);
            Qwen4PrepareDecodeGraphWorkspace(graph.qsaSelectedWorkspaces[0],INT32,{rows,dense?1:32},0);
            if (dense) {
                auto &indices=graph.denseIndices[width];
                Qwen4PrepareDecodeGraphWorkspace(indices,INT32,{rows,width},0);
                std::vector<int> values(rows*width);
                for(size_t i=0;i<values.size();++i) values[i]=i%width;
                FastllmCudaCopyFromHostToDevice(indices.cudaData,values.data(),values.size()*sizeof(int));
            }
            Check(m.RunFullAttentionGraph(0,prefix,input,key,value,candidate,&graph,0,width,dense,false,nullptr,actual), "attention graph body");
            const double relative = relativeError(expected, actual);
            worst = std::max(worst, relative);
            std::cout<<"attention previous="<<previous<<" rows="<<rows<<" relative_L2="<<relative<<"\n";
            Check(relative<.005,"graph attention differs from eager");
        }
        std::cout<<"PASS: dense/sparse attention graph math, all verifier widths, oversized KV; worst_L2="<<worst
                 <<" implicit_L2="<<worstImplicit<<"\n";
#endif
    }
    static void CheckQsaCausalMask() {
#ifdef USE_CUDA
        SetDeviceMap({{"cuda:0", 1}});
        Qwen4ExpModel serving;
        for (int rows : {1, 2, 1016, 1023, 1024, 4096}) {
            constexpr int cached = 219648;
            Check(!serving.NeedAttentionMask(rows, cached + rows), "dense Qwen4 prefix mask");
            Data ids, mask, positions;
            std::vector<std::vector<float>> tokens(1, std::vector<float>(rows, 1));
            serving.FillLLMInputs(tokens, {{"promptLen", cached + rows}, {"index", 0}}, ids, mask, positions);
            Check(mask.dims.empty() && !mask.cpuData && !mask.cudaData &&
                  ((float *)positions.cpuData)[0] == cached &&
                  ((float *)positions.cpuData)[rows - 1] == cached + rows - 1, "cached prefix input");
        }
        for (DataType type : {FLOAT32, FLOAT16}) {
            Qwen4ExpModel model;
            model.dataType = type;
            model.indexerHeads = 2;
            model.indexerKvHeads = 1;
            model.indexerHeadDim = 128;
            model.indexerCompressRatio = 4;
            model.indexerBudget = 2048;
            model.rotary_dim = 64;
            const std::string prefix = "mtp.layers.0.self_attn.";
            std::vector<float> weights(384 * 16);
            for (size_t i = 0; i < weights.size(); ++i)
                weights[i] = float(int((i * 37 + 11) % 101) - 50) / 128;
            model.weight.weight[prefix + "indexer.index_qk_proj.weight"].CopyFrom(
                Data(type, {384, 16}, weights));
            for (const char *name : {"q_layernorm.weight", "k_layernorm.weight"})
                model.weight.weight[prefix + "indexer." + name].CopyFrom(
                    Data(FLOAT32, {128}, std::vector<float>(128, 1)));
            model.qsaKeyNormValues[0] = std::vector<float>(128, 1);
            Qwen4ExpModel::RequestState explicitState, implicitState;
            int previous = 0;
            // Cross the dense-attention budget and the sparse-prefill boundary,
            // including incomplete compression groups and decode-sized batches.
            for (int rows : {2047, 1, 1, 3, 2044, 1, 3, 5, 2048}) {
                const int length = previous + rows;
                std::vector<float> values(rows * 16), positions(rows);
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = float(int((i * 13 + previous) % 79) - 39) / 64;
                for (int i = 0; i < rows; ++i) positions[i] = previous + i;
                Data input(type, {1, rows, 16}, values);
                Data pos(FLOAT32, {1, rows}, positions);
                input.ToDevice(CUDA, std::vector<int>{0});
                pos.ToDevice(CUDA, std::vector<int>{0});
                std::vector<float> maskValues(size_t(rows) * length, 0);
                for (int row = 0; row < rows; ++row)
                    std::fill(maskValues.begin() + size_t(row) * length + previous + row + 1,
                              maskValues.begin() + size_t(row + 1) * length, 1);
                Data mask(FLOAT32, {1, rows, length}, maskValues), empty;
                Data explicitMask, explicitIndices, implicitMask, implicitIndices;
                model.BuildQSAMask(0, prefix, input, mask, pos, previous, true,
                                   explicitState, explicitMask, explicitIndices);
                model.BuildQSAMask(0, prefix, input,
                                   length > model.indexerBudget ? empty : mask,
                                   pos, previous, true, implicitState, implicitMask, implicitIndices);
                auto equal = [](Data &a, Data &b) {
                    Check(a.dims == b.dims && a.dataType == b.dataType,
                          "implicit QSA mask changed tensor metadata");
                    if (a.dims.empty()) return;
                    a.ToDevice(CPU); b.ToDevice(CPU);
                    Check(a.GetBytes() == b.GetBytes() &&
                          std::memcmp(a.cpuData, b.cpuData, a.GetBytes()) == 0,
                          "implicit QSA mask changed selected attention entries");
                };
                equal(explicitMask, implicitMask);
                equal(explicitIndices, implicitIndices);
                previous = length;
            }
        }
        std::cout << "PASS: Qwen4 explicit and implicit causal QSA masks match\n";
#endif
    }
    static void ConfigureFullGraphModel(Qwen4ExpModel &model) {
        model.executionMode = ExecutionMode::Hybrid;
        model.block_cnt = 48;
        model.embed_dim = 2560;
        model.num_experts = 512;
        model.num_experts_per_tok = 10;
        model.hcCount = 4;
        model.indexerCompressRatio = 4;
        model.indexerHeadDim = 128;
    }
    static void CheckFullGraphPolicy() {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        Qwen4ExpModel model;
        ConfigureFullGraphModel(model);
        SetCudaGraph(true);
        setenv("FASTLLM_QWEN38_HYBRID_GRAPH", "1", 1);
        Check(model.UseFullHybridGraph(), "Qwen3.8 full graph policy disabled");
        for (int *field : {&model.block_cnt, &model.embed_dim, &model.num_experts,
                          &model.num_experts_per_tok, &model.hcCount,
                          &model.indexerCompressRatio, &model.indexerHeadDim}) {
            const int value = *field;
            ++*field;
            Check(!model.UseFullHybridGraph(), "full graph enabled for another architecture");
            *field = value;
        }
        model.executionMode = ExecutionMode::Gpu;
        Check(!model.UseFullHybridGraph(), "full hybrid graph changed the GPU policy");
        model.executionMode = ExecutionMode::Hybrid;
        model.threadTpRank = 0;
        Check(!model.UseFullHybridGraph(), "full hybrid graph changed the TP policy");
        model.threadTpRank = -1;
        SetCudaGraph(false);
        Check(!model.UseFullHybridGraph(), "full graph ignored global graph disable");
        SetCudaGraph(true);
        setenv("FASTLLM_QWEN38_HYBRID_GRAPH", "0", 1);
        Check(!model.UseFullHybridGraph(), "full graph ignored explicit disable");
        unsetenv("FASTLLM_QWEN38_HYBRID_GRAPH");
        Check(!model.UseFullHybridGraph(), "full graph enabled without opt-in");
        setenv("FASTLLM_QWEN38_HYBRID_GRAPH", "1", 1);
#endif
    }
    static void CheckGraphSlotReset(int targetDevice = 0, int draftDevice = 0,
                                    bool fullGraph = false) {
#ifdef USE_CUDA
        Qwen4ExpModel model;
        if (fullGraph) ConfigureFullGraphModel(model);
        Qwen4ExpModel::RequestState state;
        state.previousToken1 = 17;
        state.previousToken2 = 23;
        state.convHistory = {1, 2, 3};
        state.processedTokens = {4, 5, 6};
        state.indexerRawKeys[1] = {9};
        state.indexerPositions[1] = {10};
        state.indexerBlockKeys[1] = {11};
        state.geometricCacheGrowthReadyLayers.insert(1);
        state.mtpDisabled = true;
        state.hasMultimodalInput = true;
        auto tensor = [&](const std::vector<int> &dims, int device = -1) {
            size_t count = 1;
            for (int dim : dims) count *= dim;
            auto value = std::make_shared<Data>(FLOAT32, dims, std::vector<float>(count, 7));
            value->ToDevice(CUDA, std::vector<int>{device < 0 ? targetDevice : device});
            value->expansionDims = value->dims;
            return value;
        };
        state.pleConvHistoryTensors[0] = tensor({3, 8});
        state.pleConvHistoryTensors[1] = tensor({3, 8});
        void *pleHistory[] = {state.pleConvHistoryTensors[0]->cudaData,
                              state.pleConvHistoryTensors[1]->cudaData};
        state.pleConvHistoryIndex = 1;
        state.indexerTailKeyTensors[1] = tensor({4, 8});
        state.indexerTailPositionTensors[1] = tensor({4});
        state.indexerBlockKeyTensors[1] = tensor({16, 8});
        void *tail = state.indexerTailKeyTensors[1]->cudaData;
        void *positions = state.indexerTailPositionTensors[1]->cudaData;
        void *blocks = state.indexerBlockKeyTensors[1]->cudaData;
        state.mtpState = std::make_shared<Qwen4ExpModel::MtpRuntimeState>();
        auto mtp = state.mtpState;
        mtp->key.CopyFrom(*tensor({2, 6, 8}, draftDevice));
        mtp->value.CopyFrom(*tensor({2, 6, 8}, draftDevice));
        mtp->proposals = {12, 13};
        mtp->pendingOutputTokens = {14, 15};
        mtp->proposalCount = 2;
        mtp->hasDeferredTargetHidden = true;
        mtp->deferredPosition = {42};
        mtp->targetCheckpointPrepared = true;
        mtp->attentionState.processedTokens = {8, 9};
        mtp->attentionState.previousToken1 = 11;
        mtp->attentionState.indexerBlockKeyTensors[2] = tensor({16, 8}, draftDevice);
        mtp->targetCheckpoint.linearSecond.resize(1);
        mtp->targetCheckpoint.linearSecond[0].CopyFrom(*tensor({1, 4, 8}));
        void *key = mtp->key.cudaData;
        void *checkpoint = mtp->targetCheckpoint.linearSecond[0].cudaData;
        for (int repetition = 0; repetition < 2; ++repetition) {
            FastllmCudaSetDevice(targetDevice);
            model.ResetDecodeServingState(state, true);
            Check(FastllmCudaGetDevice() == targetDevice &&
                  mtp->key.dataDeviceIds == std::vector<int>{draftDevice} &&
                  state.indexerTailKeyTensors[1]->dataDeviceIds == std::vector<int>{targetDevice},
                  "multi-GPU graph reset changed device ownership or caller device");
            Check(state.reusableGraphRequest && state.decodeGraphsFrozen && state.previousToken1 == -1 &&
                  state.previousToken2 == -1 && state.processedTokens.empty() &&
                  state.convHistory.empty() && state.indexerRawKeys.empty() &&
                  state.indexerPositions.empty() && state.indexerBlockKeys.empty() &&
                  state.geometricCacheGrowthReadyLayers.empty() &&
                  !state.mtpDisabled && !state.hasMultimodalInput,
                  "graph slot retained request history");
            Check(state.pleConvHistoryIndex == 0, "graph slot retained active PLE history index");
            for (int index = 0; index < 2; ++index) {
                const auto &history = state.pleConvHistoryTensors[index];
                if (!model.UseFullHybridGraph()) {
                    Check(!history, "legacy graph policy retained PLE history storage");
                    continue;
                }
                Check(history && history->cudaData == pleHistory[index] &&
                    history->dataDeviceIds == std::vector<int>{targetDevice},
                    "graph slot moved captured PLE history storage");
                std::vector<float> values(history->Count(0), -1);
                FastllmCudaCopyFromDeviceToHost(values.data(), history->cudaData, history->GetBytes());
                Check(std::all_of(values.begin(), values.end(), [](float v) { return v == 0; }),
                    "graph slot leaked previous request PLE history");
                std::fill(values.begin(), values.end(), 13);
                FastllmCudaCopyFromHostToDevice(history->cudaData, values.data(), history->GetBytes());
            }
            Check(state.indexerTailKeyTensors[1]->cudaData == tail &&
                  state.indexerTailPositionTensors[1]->cudaData == positions &&
                  state.indexerBlockKeyTensors[1]->cudaData == blocks &&
                  state.indexerTailKeyTensors[1]->dims[0] == 0 &&
                  state.indexerBlockKeyTensors[1]->dims[0] == 0,
                  "graph slot reset changed captured QSA storage");
            Check(state.mtpState == mtp && mtp->key.cudaData == key && mtp->key.dims[1] == 0 &&
                  mtp->value.dims[1] == 0 && mtp->proposals.empty() && mtp->pendingOutputTokens.empty() &&
                  mtp->proposalCount == 0 && !mtp->hasDeferredTargetHidden &&
                  mtp->deferredPosition.empty() && !mtp->targetCheckpointPrepared &&
                  mtp->targetCheckpoint.linearSecond[0].cudaData == checkpoint &&
                  mtp->attentionState.decodeGraphsFrozen && mtp->attentionState.processedTokens.empty() &&
                  mtp->attentionState.previousToken1 == -1 &&
                  mtp->attentionState.indexerBlockKeyTensors[2]->dims[0] == 0,
                  "graph slot retained MTP history or moved checkpoint storage");
        }
        std::cout << "PASS: Qwen4 graph slot resets history and preserves captured storage\n";
#endif
    }
    static void CheckGraphSlotOwnership(int secondDevice, bool hybrid = false, bool fullGraph = false) {
#ifdef USE_CUDA
        Qwen4ExpModel model;
        if (fullGraph) ConfigureFullGraphModel(model);
        else model.block_cnt = 2;
        model.executionMode = hybrid ? ExecutionMode::Hybrid : ExecutionMode::Gpu;
        model.linearLayers.assign(model.block_cnt, true);
        model.servingCache = std::make_shared<Qwen4ExpModel::ServingCache>();
        model.servingCache->layers.resize(model.block_cnt);
        for (int layer = 0; layer < model.block_cnt; ++layer) {
            const int device = layer == 0 ? 0 : secondDevice;
            for (auto *pool : {&model.servingCache->layers[layer].first,
                              &model.servingCache->layers[layer].second}) {
                *pool = std::make_shared<PagedCacheManager>();
                auto &tensor = **pool;
                tensor.dataType = FLOAT32;
                tensor.UpdateUnitSize();
                tensor.dataDevice = CUDA;
                tensor.dataDeviceIds = {device};
                tensor.directMemory = true;
                tensor.isLinearAttention = true;
                tensor.type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE;
                tensor.pageLen = 1;
                FastllmCudaSetDevice(device);
                tensor.Resize({1, 1, 2, 2});
                tensor.Allocate();
                tensor.SetMaxPages(1);
            }
        }
        const Data *slotKey = nullptr;
        // A one-output request runs only prefill and captures no decode shape.
        // Subsequent hybrid requests must still be able to capture, while the
        // same KV storage and MTP checkpoint owners survive every boundary.
        for (int request = 0; request < 4; ++request) {
            std::vector<std::pair<Data, Data>> cache(model.block_cnt);
            const Data *rootKey = &cache.front().first;
            model.requestStates[rootKey].reusableGraphRequest = true;
            for (int phase = 0; phase < (request == 0 ? 1 : 2); ++phase) {
                Check(model.WithDecodeServingCache(cache, [&](auto &owned) {
                    const Data *key = &owned.front().first;
                    if (!slotKey) slotKey = key;
                    Check(key == slotKey && key != rootKey,
                          "prefill, decode and repeated requests changed slot ownership");
                    auto &state = model.requestStates[key];
                    const bool expectedFrozen = request > 0 &&
                        (!hybrid || (secondDevice != 0 && !model.UseFullHybridGraph()));
                    Check(state.decodeGraphsFrozen == expectedFrozen,
                          "reused hybrid slot cannot finish capture after a short request");
                    if (state.mtpState)
                        Check(state.mtpState->attentionState.decodeGraphsFrozen == expectedFrozen,
                              "draft capture policy diverged from its reused target slot");
                    else state.mtpState = std::make_shared<Qwen4ExpModel::MtpRuntimeState>();
                    Check(state.processedTokens == (phase == 0 ? std::vector<int>{} :
                                                                std::vector<int>{17}),
                          "prefill history was lost or leaked into the next request");
                    model.AcquireServingCache(owned, state, 1);
                    state.processedTokens = {17};
                    return true;
                }), "serving callback failed");
                for (const auto &pools : model.servingCache->layers)
                    for (const auto &pool : {pools.first, pools.second})
                        Check(pool->FreePageCount() == 0 && pool->pageRefCount[0] == 1,
                              "scheduler view duplicated the fixed slot reference");
            }
            model.RemoveDecodeServingRequest(rootKey, true);
            model.requestStates.erase(rootKey);
        }
        for (auto &slot : model.idleDecodeServingSlots) model.ReleaseDecodeServingSlot(slot);
        for (const auto &pools : model.servingCache->layers)
            for (const auto &pool : {pools.first, pools.second})
                Check(pool->FreePageCount() == 1, "retired slot leaked its fixed page");
        std::cout << "PASS: Qwen4 prefill and decode share one reusable slot\n";
#endif
    }
    static void CheckMetadata(Qwen4ExpModel &m) {
        Check(m.eosToken == 6 && m.eos_token_id == 8, "PLE reset token replaced generation EOS");
        Check(m.pleLayer == 1 && m.ngramShardCount == 1 && m.ngramHeadDim == 32, "PLE layout metadata");
        Check(m.pleMultipliers == std::vector<uint64_t>({23703573157769ULL, 20109073645365ULL, 8052911324071ULL}), "PLE uint64 multipliers truncated");
        Check(m.pleHeadOffsets == std::vector<int64_t>({0, 5}) && m.pleHeadVocabSizes == std::vector<int64_t>({5, 7}), "PLE head ranges");
        Check(m.IsLinearAttentionLayer(0) && !m.IsLinearAttentionLayer(1) && m.indexerCompressRatio == 2, "attention layout metadata");
    }
    static void Prepare(Qwen4ExpModel &m) { m.PrepareWeights(); }
    static void PrepareTp(Qwen4ExpModel &m) { m.PrepareThreadTp(); }
    static bool HasMtp(const Qwen4ExpModel &m) { return m.HasMtpWeights(); }
    static void CheckDraftVocabulary(const std::string &directory, ggml_type type) {
#ifdef USE_CUDA
        Qwen4ExpModel model;
        constexpr int vocab = 128, width = 256;
        std::vector<float> values(vocab * width);
        for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i * 37 % 97) - 48) / 8;
        const auto tensor = FloatTensor("lm_head.weight", {vocab, width}, type, values);
        model.weight.AddEmptyGGMLWeight("lm_head.weight", {vocab, width}, DATA_GGUF_FORMAT, type);
        Data &head = model.weight["lm_head.weight"];
        head.Allocate(); std::memcpy(head.cpuData, tensor.bytes.data(), tensor.bytes.size());
        head.isModelWeight = true; head.weightType = WeightType::LINEAR;
        head.ToDevice(CUDA, std::vector<int>{0});
        const std::vector<int32_t> ids{51, 3, 0, 17, 63, 20, 9, 32, 4};
        const std::string path = directory + "/draft-vocab.bin";
        auto write = [&](const std::vector<int32_t> &tokens) {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char *>(tokens.data()), tokens.size() * sizeof(int32_t));
        };
        setenv("FASTLLM_MTP_DRAFT_VOCAB", path.c_str(), 1);
#ifndef USE_ROCM
        if (FastllmCudaMarlinNVFP4Supported(64, width)) {
            // Use a non-contiguous, reordered shortlist. Compare against a test-only
            // full conversion before Marlin is allowed to repack the draft.
            std::vector<int32_t> selected(64);
            for (int i = 0; i < 64; ++i) selected[i] = (37 * i + 5) % vocab;
            write(selected);
            Qwen4ExpModel quantized;
            quantized.weight.AddEmptyGGMLWeight("lm_head.weight", {vocab, width}, DATA_GGUF_FORMAT, type);
            auto &target = quantized.weight["lm_head.weight"];
            target.Allocate();
            std::memcpy(target.cpuData, tensor.bytes.data(), tensor.bytes.size());
            target.ToDevice(CUDA, std::vector<int>{0});
            auto *targetPtr = target.cudaData;
            setenv("FASTLLM_DRAFT_QUANT", "nvfp4_head", 1);
            quantized.PrepareMtpDraftSubsetHead();
            unsetenv("FASTLLM_DRAFT_QUANT");
            auto &draft = quantized.mtpDraftSubsetHead;
            Check(draft.dataType == NVFP4_BLOCK_16 && draft.dims == std::vector<int>({64, width}) &&
                  !draft.cpuData && !quantized.mtpDraftLmHeadWeight.cudaData &&
                  quantized.mtpDraftSubsetIds == std::vector<int>(selected.begin(), selected.end()),
                  "expected a single NVFP4 draft shortlist");
            Data reference;
            Check(FastllmCudaQuantizeLinearWeightNVFP4Block16(head, reference), "reference quantization failed");
            std::vector<uint8_t> ref(reference.GetBytes()), rows(draft.GetBytes());
            FastllmCudaCopyFromDeviceToHost(ref.data(), reference.cudaData, ref.size());
            FastllmCudaCopyFromDeviceToHost(rows.data(), draft.cudaData, rows.size());
            const size_t stride = ref.size() / vocab;
            Check(rows.size() == selected.size() * stride && draft.scales == reference.scales, "wrong draft layout");
            for (size_t i = 0; i < selected.size(); ++i)
                Check(!std::memcmp(rows.data() + i * stride, ref.data() + selected[i] * stride, stride),
                      "NVFP4 draft rows do not match token IDs");
            std::vector<uint8_t> preserved(target.GetBytes());
            FastllmCudaCopyFromDeviceToHost(preserved.data(), target.cudaData, preserved.size());
            Check(target.dataType == DATA_GGUF_FORMAT && target.ggmlType == type && target.cudaData == targetPtr &&
                  !target.IsRepacked && preserved == tensor.bytes, "NVFP4 draft modified verification weights");
        }
#endif
        write(ids);
        model.PrepareMtpDraftSubsetHead();
        Check(model.mtpDraftSubsetIds == std::vector<int>(ids.begin(), ids.end()), "draft vocabulary map changed");
        std::vector<uint8_t> copied(model.mtpDraftSubsetHead.GetBytes()), original(head.GetBytes());
        FastllmCudaCopyFromDeviceToHost(copied.data(), model.mtpDraftSubsetHead.cudaData, copied.size());
        FastllmCudaCopyFromDeviceToHost(original.data(), head.cudaData, original.size());
        Check(original == tensor.bytes, "draft subset modified target head");
        const size_t rowBytes = ggml_row_size(type, width);
        for (size_t row = 0; row < ids.size(); ++row)
            Check(std::memcmp(copied.data() + row * rowBytes,
                original.data() + size_t(ids[row]) * rowBytes, rowBytes) == 0, "draft row selection corrupted GGUF bytes");
        static_cast<Executor *>(GetExecutor())->SetFirstDevice("cuda");
        std::vector<float> x(width);
        for (int i = 0; i < width; ++i) x[i] = float(i % 23 - 11) / 31;
        Data input(FLOAT32, {1, width}, x), full, subset;
        Linear(input, head, Data(), full);
        Linear(input, model.mtpDraftSubsetHead, Data(), subset);
        full.ToDevice(CPU); subset.ToDevice(CPU);
        for (size_t i = 0; i < ids.size(); ++i) {
            const float a = reinterpret_cast<float *>(full.cpuData)[ids[i]];
            const float b = reinterpret_cast<float *>(subset.cpuData)[i];
            Check(std::isfinite(b) && std::abs(a - b) <= 1e-5f * (1 + std::abs(a)),
                "draft subset logits differ from corresponding target rows");
        }
        // Non-greedy rejection sampling consumes log q indexed by target id.
        // Use a deliberately scrambled map and an empty second sampling tile.
        constexpr int padded = 4096;
        Data map(INT32, {padded}), token(INT32, {1});
        map.Allocate(); token.Allocate();
        int *rows = reinterpret_cast<int *>(map.cpuData);
        std::fill_n(rows, padded, -1);
        FastllmCudaCopyFromDeviceToHost(rows, model.mtpDraftSubsetRows.cudaData, vocab * sizeof(int));
        std::vector<float> scores(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) scores[i] = float(i) * 0.25f;
        Data logits(FLOAT32, {int(ids.size())}, scores);
        Data saved(FLOAT32, {padded + 2}, std::vector<float>(padded + 2));
        for (Data *v : {&map, &logits, &token, &saved}) v->ToDevice(CUDA, std::vector<int>{0});
        auto *q = static_cast<float *>(saved.cudaData);
        Check(FastllmCudaMtpSampleDraftSubset(static_cast<float *>(logits.cudaData),
                static_cast<int *>(map.cudaData), padded, 0.5f,
                {q, q + padded, static_cast<int *>(token.cudaData), nullptr, q + padded + 1}),
              "draft subset sampling failed");
        saved.ToDevice(CPU); token.ToDevice(CPU);
        q = reinterpret_cast<float *>(saved.cpuData);
        double sum = 0;
        for (int id = 0; id < padded; ++id) {
            const auto it = std::find(ids.begin(), ids.end(), id);
            if (it == ids.end()) {
                Check(std::isinf(q[id]) && q[id] < 0, "excluded token has proposal mass");
            } else {
                Check(q[id] == 2 * scores[it - ids.begin()], "draft logit mapped to wrong token");
                sum += std::exp(double(q[id]));
            }
        }
        const int sampled = *reinterpret_cast<int *>(token.cpuData);
        Check(std::find(ids.begin(), ids.end(), sampled) != ids.end(), "sampled outside draft vocabulary");
        Check(std::abs(q[padded] - std::log(sum)) < 1e-5 &&
              std::abs(q[padded + 1] - std::exp(2 * scores.back()) / sum) < 1e-5,
              "wrong draft subset normalizer or peak probability");
        for (const auto &invalid : {std::vector<int32_t>{3,3}, std::vector<int32_t>{-1}, std::vector<int32_t>{vocab}}) {
            write(invalid); model.mtpDraftSubsetAttempted = false;
            bool rejected = false;
            try { model.PrepareMtpDraftSubsetHead(); } catch (const std::runtime_error &) { rejected = true; }
            Check(rejected, "draft vocabulary accepted invalid ids");
        }
        unsetenv("FASTLLM_MTP_DRAFT_VOCAB");
        unlink(path.c_str());
        std::cout << "PASS: draft vocabulary format=" << type << " preserves target bytes/logits and rejects invalid ids\n";
#endif
    }
    static void CheckPleGraph(Qwen4ExpModel &m) {
#ifdef USE_CUDA
        FastllmCudaSetDevice(0);
        static_cast<Executor *>(GetExecutor())->SetFirstDevice("cuda");
        const int channels = m.hcCount * m.embed_dim;
        auto same = [](const Data &expected, const Data &actual, const char *message) {
            Data a, b; a.CopyFrom(expected); b.CopyFrom(actual);
            a.ToDevice(CPU); b.ToDevice(CPU);
            Check(a.dims == b.dims && a.dataType == b.dataType &&
                !std::memcmp(a.cpuData, b.cpuData, a.GetBytes()), message);
        };
        for (int rows : {1, 2, 3, 4}) {
            Qwen4ExpModel::RequestState reference, candidate;
            Data hidden(FLOAT32, {1, rows, channels}), staged, expected, actual, expectedNorm, actualNorm;
            hidden.ToDevice(CUDA, std::vector<int>{0}); hidden.Allocate(false);
            auto prepare = [&](int step) {
                std::vector<int> tokens(rows);
                for (int i = 0; i < rows; ++i) tokens[i] = (step + i) % 10;
                std::vector<float> ids(tokens.begin(), tokens.end()), values(rows * channels);
                for (size_t i = 0; i < values.size(); ++i) values[i] = (int((i + step * 17) % 37) - 18) * .02f;
                Data newHidden(FLOAT32, {1, rows, channels}, values);
                FastllmCudaCopyFromHostToDevice(hidden.cudaData, newHidden.cpuData, newHidden.GetBytes());
                Data input(FLOAT32, {1, rows}, ids), embedding;
                m.RunPLE(hidden, input, reference, expected, &tokens, nullptr, &expectedNorm);
                m.PreparePLEEmbedding(hidden, input, candidate, embedding, &tokens, nullptr);
                if (!staged.cudaData) { staged.CopyFrom(embedding); staged.ToDevice(CUDA, std::vector<int>{0}); }
                else FastllmCudaCopyFromHostToDevice(staged.cudaData, embedding.cpuData, embedding.GetBytes());
            };
            auto compute = [&] { m.RunPLEProjection(staged, hidden, candidate, actual, &actualNorm, true); };
            prepare(0);
            std::vector<size_t> allocations;
            { FastllmCudaAllocationRecorder record(&allocations); compute(); }
            ForceDeviceSync();
            same(expected, actual, "PLE graph warmup output differs");
            void *graph = nullptr, *exec = nullptr;
            std::vector<void *> reserved;
            Check(FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaReserveGraphWorkspace(allocations) &&
                FastllmCudaGraphMemoryPoolBegin() && FastllmCudaGraphBeginCapture(), "PLE capture begin");
            compute();
            Check(FastllmCudaGraphEndCapture(&graph) && graph && FastllmCudaGraphMemoryPoolEnd(reserved) &&
                FastllmCudaGraphInstantiate(graph, &exec), "PLE capture end");
            Data savedReference, savedCandidate;
            std::vector<int> savedTokens;
            int saved1 = 0, saved2 = 0;
            for (int step = 1; step <= 16; ++step) {
                if (step == 6) {
                    savedReference.CopyFrom(*reference.pleConvHistoryTensors[reference.pleConvHistoryIndex]);
                    savedCandidate.CopyFrom(*candidate.pleConvHistoryTensors[candidate.pleConvHistoryIndex]);
                    savedTokens = candidate.processedTokens;
                    saved1 = candidate.previousToken1; saved2 = candidate.previousToken2;
                }
                if (step == 9) {
                    reference.pleConvHistoryTensors[reference.pleConvHistoryIndex]->CopyFrom(savedReference);
                    candidate.pleConvHistoryTensors[candidate.pleConvHistoryIndex]->CopyFrom(savedCandidate);
                    for (auto *state : {&reference, &candidate}) {
                        state->processedTokens = savedTokens;
                        state->previousToken1 = saved1; state->previousToken2 = saved2;
                    }
                }
                prepare(step);
                Check(FastllmCudaGraphLaunch(exec), "PLE graph replay");
                ForceDeviceSync();
                same(expected, actual, "PLE replay changed output");
                same(expectedNorm, actualNorm, "PLE replay changed verification rows");
                same(*reference.pleConvHistoryTensors[reference.pleConvHistoryIndex],
                     *candidate.pleConvHistoryTensors[candidate.pleConvHistoryIndex], "PLE replay changed history");
                Check(reference.processedTokens == candidate.processedTokens &&
                    reference.previousToken1 == candidate.previousToken1 &&
                    reference.previousToken2 == candidate.previousToken2, "PLE graph duplicated token history");
            }
            FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
            FastllmCudaGraphMemoryPoolRelease(reserved);
        }
        std::cout << "PASS: PLE full graph rows=1,2,3,4, EOS, rollback, verification and history are bit-exact\n";
#endif
    }
    static void CheckPlePrefetch(Qwen4ExpModel &m) {
        static_cast<Executor *>(GetExecutor())->SetFirstDevice("cpu");
        const std::string prefix = "model.language_model.layers.1.ple.";
        const int channels = m.hcCount * m.embed_dim;
        auto add = [&](const std::string &name, const std::vector<int> &dims, bool norm) {
            m.weight.AddEmptyWeight(prefix + name, dims, FLOAT32);
            Data &w = m.weight[prefix + name]; w.Allocate();
            for (uint64_t i = 0; i < w.Count(0); ++i)
                ((float*)w.cpuData)[i] = norm ? 1.0f : ((int)(i % 31) - 15) * .0005f;
        };
        add("key_proj.weight", {channels, m.pleEmbedDim}, false);
        add("value_proj.weight", {m.embed_dim, m.pleEmbedDim}, false);
        for (const char *name : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"})
            add(name, {channels}, true);
        auto reader = m.pleDiskReader;
        Check(reader != nullptr, "PLE reader was not initialized");
        Qwen4ExpModel::RequestState oldState, newState;
        for (const std::vector<int> tokens : {std::vector<int>{1, 6, 3, 4}, {5}, {6}, {2}, {9, 8, 7}}) {
            std::vector<float> ids(tokens.begin(), tokens.end());
            Data input(FLOAT32, {1, (int)tokens.size()}, ids);
            std::vector<float> values(tokens.size() * channels);
            for (size_t i = 0; i < values.size(); ++i) values[i] = ((int)(i % 19) - 9) * .01f;
            Data hidden(FLOAT32, {1, (int)tokens.size(), channels}, values), before, after;
            DiskEmbeddingRowReader::Ticket ticket;
            if (tokens.size() == 1) {
                const int shifted[] = {tokens[0], newState.previousToken1 < 0 ? m.eosToken : newState.previousToken1,
                    newState.previousToken2 < 0 ? m.eosToken : newState.previousToken2};
                std::vector<int32_t> rows(m.ngramHeads);
                for (int h = 0; h < m.ngramHeads; ++h) rows[h] = m.PLEHashRow(shifted, h);
                ticket = reader->ReadAsync(rows);
            }
            // The baseline uses the existing disk EmbeddingDirect operation.
            m.pleDiskReader.reset();
            m.RunPLE(hidden, input, oldState, before, &tokens);
            m.pleDiskReader = reader;
            const auto checkpoint = newState;
            m.RunPLE(hidden, input, newState, after, &tokens, &ticket);
            auto same = [&] {
                Check(before.dims == after.dims && before.GetBytes() == after.GetBytes() &&
                      !memcmp(before.cpuData, after.cpuData, before.GetBytes()), "PLE output changed");
                Check(oldState.previousToken1 == newState.previousToken1 &&
                      oldState.previousToken2 == newState.previousToken2 &&
                      oldState.processedTokens == newState.processedTokens &&
                      oldState.convHistory == newState.convHistory, "PLE history changed");
            };
            same();
            // A speculative rollback must be independent of the cached rows.
            newState = checkpoint;
            auto stale = reader->ReadAsync({0});
            m.RunPLE(hidden, input, newState, after, &tokens, &stale);
            same();
        }
        std::cout << "PASS: PLE prefetch matches serial output/history, EOS and rollback\n";
    }
};
}
static void TestQwen4FusedProjectionViews() {
    const Json::object meta = {{"qwen4exp.embedding_length", 256}, {"qwen4exp.hyper_connection.count", 2},
        {"qwen4exp.hyper_connection.low_rank", 4}, {"qwen4exp.ssm.time_step_rank", 6},
        {"qwen4exp.ssm.group_count", 2}, {"qwen4exp.ssm.state_size", 4}, {"qwen4exp.ssm.inner_size", 24}};
    auto check = [&](const std::string &source, std::string name, int width, int first, int second,
                     const char *firstName, const char *secondName) {
        ggml_tensor tensor{};
        tensor.name = "blk.0." + source + ".weight";
        tensor.type = GGML_TYPE_Q8_0;
        tensor.ne[0] = width;
        tensor.ne[1] = first + second;
        tensor.dims = {first + second, width};
        tensor.nb[1] = ggml_row_size(tensor.type, width);
        std::vector<ReadGGUFTask> tasks;
        tasks.emplace_back(name, nullptr, tensor, "fixture", 1024);
        PrepareQwen4GGUFTasks(meta, tasks);
        Check(tasks.size() == 2 && tasks[0].name == firstName && tasks[1].name == secondName,
              "fused GGUF view names");
        Check(tasks[0].tensor.dims[0] == first && tasks[1].tensor.dims[0] == second &&
              tasks[0].offset == 1024 && tasks[1].offset == 1024 + first * tensor.nb[1] &&
              tasks[1].tensor.type == GGML_TYPE_Q8_0 && tasks[1].tensor.nb[2] == second * tensor.nb[1],
              "fused GGUF quantized row offsets");
    };
    check("attn_qkv_gate", "linear_attn.in_proj_qkvz.weight", 256, 40, 24,
          "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight");
    check("ssm_beta_alpha", "linear_attn.in_proj_ba.weight", 256, 6, 6,
          "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight");
    check("hc_attn_down_inject", "attn_hyper_connection.down_inject.weight", 512, 4, 2,
          "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight");
    check("hc_ffn_down_inject", "mlp_hyper_connection.down_inject.weight", 512, 4, 2,
          "mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight");
}

static std::string WriteMtpFixture(Fixture &fixture, int expertWidth = 32) {
    std::vector<Tensor> tensors;
    auto add = [&](const std::string &name, std::vector<int> dims, ggml_type type) {
        size_t n = 1; for (int d : dims) n *= d;
        tensors.push_back(FloatTensor(name, dims, type, std::vector<float>(n, 0)));
    };
    for (const std::string &name : {"pre_fc_norm_embedding", "pre_fc_norm_hidden"})
        add("mtp." + name + ".weight", {name == "pre_fc_norm_hidden" ? 512 : 256}, GGML_TYPE_F32);
    add("mtp.fc_embedding.weight", {256, 256}, GGML_TYPE_BF16);
    add("mtp.fc_hidden.weight", {256, 256}, GGML_TYPE_BF16);
    for (const std::string &prefix : {"mtp.hyper_connection_mixer.", "mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection."}) {
        add(prefix + "hc_norm.weight", {512}, GGML_TYPE_F32);
        add(prefix + "input_mix_weight_down.weight", {4, 512}, GGML_TYPE_BF16);
        add(prefix + "input_mix_weight_up.weight", {512, 4}, GGML_TYPE_BF16);
        if (prefix != "mtp.hyper_connection_mixer.") add(prefix + "block_inject_weight.weight", {2, 512}, GGML_TYPE_BF16);
    }
    const std::string attn = "mtp.layers.0.self_attn.";
    add(attn + "q_proj.weight", {16, 256}, GGML_TYPE_BF16);
    add(attn + "k_proj.weight", {4, 256}, GGML_TYPE_BF16);
    add(attn + "v_proj.weight", {4, 256}, GGML_TYPE_BF16);
    add(attn + "o_proj.weight", {256, 8}, GGML_TYPE_BF16);
    for (const std::string &name : {"q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"})
        add(attn + name + ".weight", {4}, GGML_TYPE_F32);
    add(attn + "indexer.index_qk_proj.weight", {8, 256}, GGML_TYPE_BF16);
    const std::string mlp = "mtp.layers.0.mlp.";
    add(mlp + "gate.weight", {2, 256}, GGML_TYPE_BF16);
    add(mlp + "shared_expert_gate.weight", {1, 256}, GGML_TYPE_BF16);
    for (const std::string &name : {"gate", "up"}) add(mlp + "shared_expert." + name + "_proj.weight", {32, 256}, GGML_TYPE_BF16);
    add(mlp + "shared_expert.down_proj.weight", {256, 32}, GGML_TYPE_BF16);
    add(mlp + "experts.gate_up_proj", {2, 2 * expertWidth, 256}, GGML_TYPE_Q8_0);
    add(mlp + "experts.down_proj", {2, 256, expertWidth}, GGML_TYPE_Q8_0);
    const std::string path = fixture.directory + "/mtp.gguf";
    Write(path, {{"general.architecture", "qwen4exp-mtp"}}, tensors);
    fixture.files.push_back(path);
    return path;
}
static void TestEmbeddedMtpImport(ExecutionMode expectedMode = ExecutionMode::Cpu) {
    Fixture fixture;
    fixture.meta["qwen4exp.block_count"] = 3;
    fixture.meta["qwen4exp.nextn_predict_layers"] = 1;
    fixture.meta["qwen4exp.attention.compress_ratios"] = Json::array{0, 2, 2};
    std::vector<Tensor> tensors;
    auto add = [&](const std::string &name, std::vector<int> dims, ggml_type type = GGML_TYPE_F16) {
        size_t n = 1;
        for (int d : dims) n *= d;
        tensors.push_back(FloatTensor("blk.2." + name + ".weight", dims, type, std::vector<float>(n, .5f)));
    };
    std::vector<float> projection(256 * 512, .5f);
    for (int row = 0; row < 256; ++row)
        std::fill_n(projection.data() + row * 512, 256, .25f);
    tensors.push_back(FloatTensor("blk.2.nextn.eh_proj.weight", {256, 512}, GGML_TYPE_F16, projection));
    add("nextn.enorm", {256}, GGML_TYPE_F32);
    add("nextn.hnorm", {512}, GGML_TYPE_F32);
    add("nextn.hc_head_norm", {512}, GGML_TYPE_F32);
    add("nextn.hc_head_down", {4, 512});
    add("nextn.hc_head_up", {512, 4});
    for (const std::string &prefix : {"hc_attn", "hc_ffn"}) {
        add(prefix + "_norm", {512}, GGML_TYPE_F32);
        add(prefix + "_down_inject", {6, 512});
        add(prefix + "_up", {512, 4});
    }
    for (const std::string &kind : {"q", "k"}) {
        add("attn_" + kind, {kind == "q" ? 16 : 4, 256});
        add("attn_" + kind + "_norm", {4}, GGML_TYPE_F32);
        add("indexer." + kind + "_proj", {kind == "q" ? 8 : 4, 256});
        add("indexer." + kind + "_norm", {4}, GGML_TYPE_F32);
    }
    add("attn_v", {4, 256});
    add("attn_output", {256, 8});
    add("ffn_gate_inp", {2, 256});
    add("ffn_gate_inp_shexp", {256});
    for (const std::string &kind : {"gate", "up", "down"}) {
        const int rows = kind == "down" ? 256 : 32, cols = kind == "down" ? 32 : 256;
        add("ffn_" + kind + "_shexp", {rows, cols});
        add("ffn_" + kind + "_exps", {2, rows, cols}, GGML_TYPE_Q8_0);
    }
    Write(fixture.files[0], fixture.meta, tensors);
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "0", 1);
    auto plain = CreateLLMModelFromGGUFFile(fixture.files[0], "");
    Check(plain->block_cnt == 2 && !plain->weight.weight.count("mtp.fc_hidden.weight"),
          "disabled embedded MTP changed the target");
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "3", 1);
    auto loaded = CreateLLMModelFromGGUFFile(fixture.files[0], "");
    auto *model = dynamic_cast<Qwen4ExpModel *>(loaded.get());
    Check(model && model->block_cnt == 2 && Qwen4GGUFTestAccess::HasMtp(*model), "embedded GGUF MTP was dropped");
    Check(model->GetExecutionMode() == expectedMode, "unexpected embedded MTP execution mode");
    Check(!model->weight.weight.count("mtp.eh_proj.weight") &&
          At(model->weight["mtp.fc_embedding.weight"], 0) == .25f &&
          At(model->weight["mtp.fc_hidden.weight"], 0) == .5f, "embedded MTP input split");
    Check(model->weight["mtp.layers.0.mlp.shared_expert_gate.weight"].dims == std::vector<int>({1, 256}),
          "embedded MTP shared gate shape");
    Qwen4GGUFTestAccess::Prepare(*model);
    Check(At(model->weight["mtp.pre_fc_norm_hidden.weight"], 0) == .5f, "embedded GGUF norm offset changed");
    auto overridden = CreateLLMModelFromGGUFFile(fixture.files[0], "", WriteMtpFixture(fixture));
    Check(At(overridden->weight["mtp.fc_hidden.weight"], 0) == 0.f, "explicit MTP must override embedded weights");
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "0", 1);
    std::cout << "PASS: embedded Qwen4 GGUF MTP, opt-out and external override\n";
}
static void TestMtpImport(Fixture &fixture) {
    const std::string path = WriteMtpFixture(fixture);
    const std::string mlp = "mtp.layers.0.mlp.";
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "3", 1);
    auto loaded = CreateLLMModelFromGGUFFile(fixture.files[0], "", path);
    auto *model = dynamic_cast<Qwen4ExpModel *>(loaded.get());
    Check(model && Qwen4GGUFTestAccess::HasMtp(*model), "external MTP GGUF was silently disabled");
    for (int e = 0; e < 2; ++e) {
        const auto &gate = model->weight[mlp + "experts." + std::to_string(e) + ".gateup_proj.weight"];
        const auto &down = model->weight[mlp + "experts." + std::to_string(e) + ".down_proj.weight"];
        Check(gate.dims == std::vector<int>({64, 256}) && down.dims == std::vector<int>({256, 32}), "MTP packed expert split shape");
        Check(gate.dataType == DATA_GGUF_FORMAT && down.dataType == DATA_GGUF_FORMAT && gate.ggmlType == GGML_TYPE_Q8_0, "MTP packed experts were expanded");
    }
    Check(model->weight["mtp.pre_fc_norm_hidden.weight"].dataType == FLOAT32, "MTP norm must remain FP32");
    Check(model->weight["mtp.fc_hidden.weight"].dataType == FLOAT16, "MTP dense must use FP16");
    Qwen4GGUFTestAccess::Prepare(*model);
    Check(Qwen4GGUFTestAccess::HasMtp(*model), "MTP weights lost during prepare");
    Check(At(model->weight["mtp.pre_fc_norm_hidden.weight"], 0) == 1.0f, "raw HF MTP norm offset missing");
    Qwen4GGUFTestAccess::Prepare(*model);
    Check(At(model->weight["mtp.layers.0.self_attn.indexer.k_layernorm.weight"], 0) == 1.0f, "MTP norm offset applied twice");
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "0", 1);
    std::cout << "PASS: external Qwen4 MTP GGUF, packed expert split, dense/norm dtype and preparation\n";
}
static int TestStreamingTpImport() {
#ifdef USE_CUDA
    if (FastllmCudaGetDeviceCount() < 2) return 77;
    unsetenv("FASTLLM_TP");
    Fixture fixture(true, 2, false, GGML_TYPE_IQ2_XS, 512);
    const std::string mtpPath = WriteMtpFixture(fixture, 64);
    setenv("FASTLLM_QWEN4_ENABLE_MTP", "3", 1);
    SetNgramDevice("disk");
    auto cpu = CreateLLMModelFromGGUFFile(fixture.files[0], "", mtpPath);
    SetDeviceMap({{"cuda:0", 1}}); SetMoeDeviceMap({{"cuda:0", 1}});
    SetLayeredMoeDeviceMap({{"cpu", 1}});
    setenv("FASTLLM_TP", "cuda:0,1", 1);
    for (bool mtp : {false, true}) for (bool hostLastLayer : {true, false}) {
        setenv("FASTLLM_QWEN4_ENABLE_MTP", mtp ? "3" : "0", 1);
        SetMoeDeviceLayers(hostLastLayer ? 1 : 0);
        auto tp = CreateLLMModelFromGGUFFile(fixture.files[0], "", mtp ? mtpPath : "");
        for (int layer = 0; layer < (mtp ? 3 : 2); ++layer) for (int expert = 0; expert < 2; ++expert)
        for (const std::string kind : {"gateup", "down"}) {
            const std::string name = (layer == 2 ? "mtp.layers.0.mlp.experts." :
                "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.") +
                std::to_string(expert) + "." + kind + "_proj.weight";
            Data &reference = cpu->weight[name], &weight = tp->weight[name];
            Check(weight.dims == reference.dims && weight.ggmlType == reference.ggmlType,
                  "streaming TP changed parent weight metadata");
            // Target experts retain the configured CPU layer; draft experts
            // are resident TP shards even when the last target layer is on CPU.
            if (hostLastLayer && layer == 1) {
                Check(!weight.multiDeviceData && weight.cpuData != nullptr,
                      "streaming TP uploaded a CPU expert layer");
                Check(std::memcmp(weight.cpuData, reference.cpuData, reference.GetBytes()) == 0,
                      "streaming TP changed a CPU expert payload");
                continue;
            }
            Check(weight.cpuData == nullptr && weight.multiDeviceDatas.size() == 2,
                  "GPU expert source was retained until warmup");
            const size_t rowBytes = ggml_row_size((ggml_type)reference.ggmlType, reference.dims[1]);
            for (int rank = 0; rank < 2; ++rank) {
                Data &shard = *weight.multiDeviceDatas.at(rank);
                Check(shard.dataDevice == DataDevice::CUDA && shard.cudaData && !shard.isFake,
                      "streamed shard must own its CUDA allocation before rank preparation");
                Bytes actual(shard.GetBytes()), expected;
                FastllmCudaSetDevice(rank);
                FastllmCudaCopyFromDeviceToHost(actual.data(), shard.cudaData, actual.size());
                if (kind == "gateup") {
                    Check(shard.dims == std::vector<int>({64, 256}), "streamed gate/up shard shape");
                    for (int half = 0; half < 2; ++half) {
                        const uint8_t *begin = reference.cpuData + (half * 64 + rank * 32) * rowBytes;
                        expected.insert(expected.end(), begin, begin + 32 * rowBytes);
                    }
                } else {
                    Check(shard.dims == std::vector<int>({256, 32}), "streamed down shard shape");
                    for (int row = 0; row < 256; ++row) {
                        const uint8_t *begin = reference.cpuData + row * rowBytes + rank * rowBytes / 2;
                        expected.insert(expected.end(), begin, begin + rowBytes / 2);
                    }
                }
                Check(actual == expected, "streaming TP changed packed expert shard bytes");
            }
        }
        std::vector<std::string> replicaNames = {"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight"};
        if (mtp) replicaNames.push_back("mtp.fc_hidden.weight");
        std::map<std::pair<std::string, int>, void *> replicaPointers;
        for (const std::string &name : replicaNames) {
            Data &source = tp->weight[name], &reference = cpu->weight[name];
            Check(!source.cpuData && source.multiDeviceData && source.multiDeviceDatas.size() == 2,
                  "replicated projection remained on CPU until warmup");
            for (int device : {0, 1}) {
                Data &replica = *source.multiDeviceDatas.at(device);
                replicaPointers[{name, device}] = replica.cudaData;
                Check(!replica.isFake && replica.cudaData && replica.dims == reference.dims &&
                      replica.GetBytes() == reference.GetBytes(), "streamed replica ownership or shape");
                Bytes actual(replica.GetBytes());
                FastllmCudaSetDevice(device);
                FastllmCudaCopyFromDeviceToHost(actual.data(), replica.cudaData, actual.size());
                Check(std::memcmp(actual.data(), reference.cpuData, actual.size()) == 0,
                      "streamed replica changed projection bytes");
            }
        }
        std::map<std::pair<std::string, int>, void *> backbonePointers;
        for (const std::string suffix : {"in_proj_qkv.weight", "in_proj_z.weight",
                                         "in_proj_a.weight", "in_proj_b.weight",
                                         "out_proj.weight", "head"}) {
            const std::string name = suffix == "head" ? "lm_head.weight" :
                "model.language_model.layers.0.linear_attn." + suffix;
            Data &source = tp->weight[name], &reference = cpu->weight[name];
            if (!hostLastLayer || (suffix == "head" && mtp)) {
                Check(source.cpuData && !source.multiDeviceData,
                      "hybrid streaming changed pure GPU load or retired the MTP head too early");
                continue;
            }
            Check(!source.cpuData && source.multiDeviceData && source.multiDeviceDatas.size() == 2,
                  "hybrid TP backbone retained its CPU source");
            const size_t rowBytes = reference.GetBytes() / reference.dims[0];
            for (int rank : {0, 1}) {
                Data &shard = *source.multiDeviceDatas.at(rank);
                backbonePointers[{name, rank}] = shard.cudaData;
                Bytes actual(shard.GetBytes()), expected;
                FastllmCudaSetDevice(rank);
                FastllmCudaCopyFromDeviceToHost(actual.data(), shard.cudaData, actual.size());
                if (suffix == "out_proj.weight") {
                    for (int row = 0; row < reference.dims[0]; ++row) {
                        const auto *begin = reference.cpuData + row * rowBytes + rank * rowBytes / 2;
                        expected.insert(expected.end(), begin, begin + rowBytes / 2);
                    }
                } else {
                    std::vector<std::pair<int, int>> ranges;
                    if (suffix == "in_proj_qkv.weight")
                        ranges = {{rank * 4, rank * 4 + 4}, {8 + rank * 4, 12 + rank * 4},
                                  {16 + rank * 12, 28 + rank * 12}};
                    else {
                        const int rows = reference.dims[0] / 2;
                        ranges = {{rank * rows, (rank + 1) * rows}};
                    }
                    for (auto range : ranges)
                        expected.insert(expected.end(), reference.cpuData + range.first * rowBytes,
                                        reference.cpuData + range.second * rowBytes);
                }
                Check(actual == expected, "hybrid TP changed restored GDN rows or vocabulary shard bytes");
            }
        }
        // The loader calls this hook again after ordinary weights: it must be a no-op.
        tp->OnWeightLoadGroupFinished();
        const std::string embeddingName = "model.language_model.embed_tokens.weight";
        auto *embeddingStorage = tp->weight[embeddingName].cpuData;
        Check(embeddingStorage != nullptr, "missing shared CPU embedding");
        Qwen4GGUFTestAccess::PrepareTp(*dynamic_cast<Qwen4ExpModel *>(tp.get()));
        Qwen4GGUFTestAccess::PrepareTp(*dynamic_cast<Qwen4ExpModel *>(tp.get()));
        for (const std::string &name : replicaNames) for (int device : {0, 1}) {
            const Data &replica = *tp->weight[name].multiDeviceDatas.at(device);
            Check(replica.isFake && replica.cudaData == replicaPointers.at({name, device}),
                  "TP preparation copied or retained ownership of a streamed replica");
        }
        for (const auto &entry : backbonePointers) {
            const Data &shard = *tp->weight[entry.first.first].multiDeviceDatas.at(entry.first.second);
            Check(shard.isFake && shard.cudaData == entry.second,
                  "TP preparation did not transfer the early backbone allocation");
        }
        Check(tp->weight[embeddingName].cpuData == embeddingStorage &&
              tp->weight[embeddingName].dataType == DATA_GGUF_FORMAT,
              "TP preparation released or expanded a borrowed host embedding");
        for (const std::string name : {"model.language_model.hyper_connection_mixer.hc_norm.weight",
                                      "model.language_model.layers.1.ple.conv1d.weight"}) {
            Check(tp->weight[name].cpuData == nullptr && tp->weight[name].cudaData == nullptr,
                  "TP parent retained a replicated weight payload");
        }
        Check((tp->weight["model.language_model.layers.1.mlp.experts.0.down_proj.weight"].cpuData != nullptr) == hostLastLayer,
              "TP preparation changed CPU expert placement");
        if (!mtp) continue;
        const Data &draft = tp->weight["mtp.layers.0.mlp.experts.0.down_proj.weight"];
        Check(draft.cpuData == nullptr && draft.multiDeviceDatas.size() == 2,
              "TP preparation did not retain resident MTP expert shards");
        for (int rank = 0; rank < 2; ++rank) {
            const Data &shard = *draft.multiDeviceDatas.at(rank);
            Check(shard.dataDevice == CUDA && shard.cudaData != nullptr,
                  "TP preparation released a resident MTP expert shard");
        }
    }
    unsetenv("FASTLLM_TP");
    std::cout << "PASS: Qwen4 streaming TP expert load, released CPU sources and exact packed shards\n";
    return 0;
#else
    return 77;
#endif
}

static int TestHybridBackboneImport() {
#ifdef USE_CUDA
    if (FastllmCudaGetDeviceCount() < 1) return 77;
    unsetenv("FASTLLM_TP");
    SetDeviceMap({{"cuda:0", 1}}); SetMoeDeviceMap({{"cpu", 1}});
    SetNgramDevice("disk");
    TestEmbeddedMtpImport(ExecutionMode::Hybrid);
    Fixture fixture(true);
    const std::string mtpPath = WriteMtpFixture(fixture, 64);
    const int lastDevice = FastllmCudaGetDeviceCount() >= 2 ? 1 : 0;
    for (bool mtp : {false, true}) {
        setenv("FASTLLM_QWEN4_ENABLE_MTP", mtp ? "3" : "0", 1);
        SetDeviceMap({{"cpu", 1}}); SetMoeDeviceMap({{"cpu", 1}});
        SetNgramDevice("disk");
        auto reference = CreateLLMModelFromGGUFFile(fixture.files[0], "", mtp ? mtpPath : "");
        for (int placement : {0, 1, 2}) {
            SetDeviceMap(lastDevice ? std::map<std::string, int>{{"cuda:0", 1}, {"cuda:1", 1}}
                                    : std::map<std::string, int>{{"cuda:0", 1}});
            // All host experts, partially resident experts, then pure GPU.
            SetMoeDeviceMap(placement == 0 ? std::map<std::string, int>{{"cpu", 1}} :
                placement == 1 ? std::map<std::string, int>{{"cuda:0", 1}, {"cpu", 1}} :
                                 std::map<std::string, int>{{"cuda:0", 1}});
            auto model = CreateLLMModelFromGGUFFile(fixture.files[0], "", mtp ? mtpPath : "");
            auto &qwen = dynamic_cast<Qwen4ExpModel &>(*model);
            Check(qwen.GetExecutionMode() == (placement == 2 ? ExecutionMode::Gpu : ExecutionMode::Hybrid),
                  "hybrid load test selected the wrong execution mode");
            qwen.OnWeightLoadGroupFinished();
            qwen.OnModelWeightsLoaded(); // Must not restore GDN rows a second time.
            int uploaded = 0;
            for (auto &entry : reference->weight.weight) {
                const std::string &name = entry.first;
                Data &expected = entry.second;
                if (name.find(".mlp.experts.") != std::string::npos || !expected.cpuData) continue;
                Data &actual = model->weight.weight.at(name);
                Check(actual.dims == expected.dims && actual.dataType == expected.dataType &&
                      actual.ggmlType == expected.ggmlType && actual.GetBytes() == expected.GetBytes(),
                      "hybrid backbone load changed tensor metadata");
                const bool projection = expected.dims.size() == 2 &&
                    reference->weight.GetWeightType(name) == WeightType::LINEAR;
                const bool target = name.compare(0, 4, "mtp.") != 0;
                // The existing merged-weight callback already uploads MTP outputs
                // when every target expert stays on the host.
                const bool mergedMtp = placement == 0 &&
                    (name == "mtp.layers.0.mlp.shared_expert.gateup_proj.weight" ||
                     name == "mtp.layers.0.self_attn.qkv_proj.weight");
                const bool stream = (placement != 2 && projection && target) || mergedMtp;
                if (stream) {
                    const int device = target && name.find(".layers.0.") != std::string::npos ? 0 : lastDevice;
                    Check(!actual.cpuData && actual.cudaData && actual.dataDeviceIds == std::vector<int>{device},
                          "hybrid backbone retained a host source or selected the wrong GPU");
                    Bytes bytes(actual.GetBytes());
                    const int saved = FastllmCudaGetDevice();
                    FastllmCudaSetDevice(device);
                    FastllmCudaCopyFromDeviceToHost(bytes.data(), actual.cudaData, bytes.size());
                    FastllmCudaSetDevice(saved);
                    Check(std::memcmp(bytes.data(), expected.cpuData, bytes.size()) == 0,
                          "early upload changed GDN layout, merged QSA or projection bytes");
                    ++uploaded;
                } else {
                    Check(actual.cpuData && std::memcmp(actual.cpuData, expected.cpuData, expected.GetBytes()) == 0,
                          ("hybrid load changed a CPU consumer, MTP or pure GPU loading: " + name).c_str());
                }
            }
            Check(placement == 2 ? uploaded == 0 : uploaded > 0, "missing hybrid backbone upload coverage");
            const auto &ple = model->weight["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"];
            Check(ple.isDiskWeight && !ple.cpuData, "hybrid load materialized the disk PLE table");
        }
    }
    std::cout << "PASS: Qwen4 hybrid backbone load preserves placement and exact GGUF bytes\n";
    return 0;
#else
    return 77;
#endif
}

static void TestConcurrentExpertMerges() {
    // Many independent gate/up merges used to insert/erase map nodes without
    // the loader mutex. Verify untouched down projections as well as outputs.
    SetThreads(16);
    SetNgramDevice("cpu");
    constexpr int experts = 128;
    Fixture fixture(false, experts, true);
    for (int repeat = 0; repeat < 8; ++repeat) {
        auto model = CreateLLMModelFromGGUFFile(fixture.files[0], "");
        for (int e = 0; e < experts; ++e) {
            const auto prefix = "model.language_model.layers.0.mlp.experts." + std::to_string(e) + ".";
            for (const auto &item : {std::make_pair("gateup_proj.weight", std::vector<int>{64, 256}),
                                     std::make_pair("down_proj.weight", std::vector<int>{256, 32})}) {
                auto it = model->weight.weight.find(prefix + item.first);
                Check(it != model->weight.weight.end() && it->second.dims == item.second,
                      "parallel GGUF merge lost an expert projection");
                Check(it->second.cpuData != nullptr, "parallel GGUF merge lost weight storage");
                const bool down = std::string(item.first) == "down_proj.weight";
                const ggml_type type = down ? GGML_TYPE_IQ4_NL : GGML_TYPE_IQ2_XS;
                const size_t rowBytes = ggml_row_size(type, item.second[1]);
                const size_t sourceBytes = (down ? 256 : 32) * rowBytes;
                Check(it->second.dataType == DATA_GGUF_FORMAT && it->second.ggmlType == type,
                      "parallel GGUF merge changed the expert quantization");
                for (size_t offset = 0; offset < rowBytes * item.second[0]; ++offset) {
                    const size_t sourceOffset = e * sourceBytes + offset % sourceBytes;
                    const int projectionTag = down ? 23 : offset >= sourceBytes ? 11 : 0;
                    const uint8_t expected = (sourceOffset / rowBytes + 17 * sourceOffset + projectionTag) % 63;
                    Check(it->second.cpuData[offset] == expected,
                          "parallel GGUF merge changed expert bytes or gate/up order");
                }
            }
            Check(!model->weight.weight.count(prefix + "gate_proj.weight") &&
                  !model->weight.weight.count(prefix + "up_proj.weight"),
                  "parallel GGUF merge retained source projections");
        }
    }
    SetThreads(2);
}

static void TestDirectMergeFormats() {
    SetThreads(16);
    SetNgramDevice("cpu");
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
                     GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_XXS,
                     GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        Fixture fixture(false, 32, true, type);
        auto model = CreateLLMModelFromGGUFFile(fixture.files[0], "");
        const size_t rowBytes = ggml_row_size(type, 256), sourceBytes = 32 * rowBytes;
        for (int expert = 0; expert < 32; ++expert) {
            const std::string name = "model.language_model.layers.0.mlp.experts." +
                std::to_string(expert) + ".gateup_proj.weight";
            Data &weight = model->weight[name];
            const DataType expectedType = type == GGML_TYPE_F32 ? FLOAT32 :
                type == GGML_TYPE_F16 ? FLOAT16 : DATA_GGUF_FORMAT;
            Check(weight.dataType == expectedType && weight.dims == std::vector<int>({64, 256}),
                  "direct merge changed storage metadata");
            Check(weight.cpuData && weight.GetBytes() == sourceBytes * 2,
                  "direct merge missing bytes");
            for (size_t j = 0; j < sourceBytes * 2; ++j) {
                const size_t source = expert * sourceBytes + j % sourceBytes;
                const uint8_t expected = (source / rowBytes + 17 * source + (j >= sourceBytes ? 11 : 0)) % 63;
                Check(weight.cpuData[j] == expected, "direct merge changed payload");
            }
        }
    }
    {
        Fixture fixture(false, 8, true, GGML_TYPE_IQ3_S);
        SetMoeDeviceMap({{"disk", 1}});
        auto model = CreateLLMModelFromGGUFFile(fixture.files[0], "");
        Data &weight = model->weight["model.language_model.layers.0.mlp.experts.0.gateup_proj.weight"];
        Check(weight.isDiskWeight && weight.cpuData == nullptr && weight.dims == std::vector<int>({64, 256}),
              "direct merge eagerly loaded a disk expert");
        SetMoeDeviceMap({{"cpu", 1}});
    }
    {
        Fixture fixture(false, 32, true, GGML_TYPE_IQ3_S);
        std::ifstream input(fixture.files[1], std::ios::binary | std::ios::ate);
        const auto size = input.tellg(); input.close();
        Check(truncate(fixture.files[1].c_str(), (off_t)size - 4096) == 0, "truncate failed");
        bool rejected = false;
        try { auto model = CreateLLMModelFromGGUFFile(fixture.files[0], ""); }
        catch (const std::runtime_error &) { rejected = true; }
        Check(rejected, "parallel import accepted a truncated weight file");
    }
    SetThreads(2);
    std::cout << "PASS: direct merge formats, disk fallback and parallel read failure\n";
}


static void TestCudaPackedEmbedding() {
#ifdef USE_CUDA
    FastllmCudaSetDevice(0);
    SetCudaEmbedding(true);
    auto &executor = *static_cast<Executor *>(GetExecutor());
    size_t checked = 0;
    for (auto type : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
                      GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
                      GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                      GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int width : {256, 800, 2560}) {
            if (width % ggml_blck_size(type)) continue;
            const int vocab = 37;
            const auto table = MakeEmbeddingTable(type, vocab, width);
            const std::string path = "/tmp/fastllm-embedding-" + std::to_string(getpid()) + ".gguf";
            Write(path, {{"general.architecture", "qwen4exp"}}, {table});
            std::vector<ReadGGUFTask> tasks;
            AppendGGUFTasks("qwen4_exp", path, tasks);
            Check(tasks.size() == 1 && tasks[0].replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect,
                  "packed GPU embedding import policy");
            Data weight(FLOAT32, {1}), reference(FLOAT32, {1});
            auto &task = tasks[0];
            WeightImportGGUFTensor(&weight, &task.tensor, task.fileName, task.offset, task.replaceType);
            WeightImportGGUFTensor(&reference, &task.tensor, task.fileName, task.offset,
                                  GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32);
            Data *mapped = nullptr;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            Qwen4ExpModel model;
            mapped = Qwen4GGUFTestAccess::MapEmbedding(model, task, width);
#endif
            unlink(path.c_str());
            Check(weight.GetBytes() == table.bytes.size(), "GPU embedding expanded at import");
            weight.ToDevice(DataDevice::CUDA, std::vector<int>{0});
            for (int rows : {1, 4, 4096}) {
                std::vector<float> ids(rows);
                for (int i = 0; i < rows; ++i) ids[i] = (i*17 + vocab-1) % vocab;
                Data input(FLOAT32, {1, rows}, ids), actual, expected;
                DataDict dense{{"input", &input}, {"weight", &reference}, {"output", &expected}};
                executor.RunOnDevice("cpu", "Embedding", dense, {}, {});
                input.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                actual.dataType = FLOAT32; actual.Resize({1, rows, width});
                actual.ToDevice(DataDevice::CUDA, std::vector<int>{0}); actual.Allocate();
                Check(FastllmCudaEmbedding(input, weight, actual), "CUDA embedding dispatch");
                ForceDeviceSync();
                Data host(actual); host.ToDevice(DataDevice::CPU);
                if (std::memcmp(host.cpuData, expected.cpuData, expected.GetBytes()) != 0) {
                    const float *a = (float *)host.cpuData, *e = (float *)expected.cpuData;
                    double maximum = 0; size_t mismatches = 0;
                    for (size_t i = 0; i < expected.Count(0); ++i) {
                        maximum = std::max(maximum, double(std::abs(a[i]-e[i])));
                        mismatches += a[i] != e[i];
                    }
                    std::cerr << "embedding mismatch type=" << int(type) << " width=" << width
                              << " rows=" << rows << " count=" << mismatches << " max=" << maximum << "\n";
                    Check(false, "packed CUDA embedding differs from CPU FP32 import");
                }
                // Replay with a changed token buffer catches accidental host IDs
                // or captured pointers to a temporary row-dequantization buffer.
                void *graph = nullptr, *exec = nullptr;
                // Exercise host lookup when available and keep dense device replay coverage.
                auto &capturedTable = mapped && rows == 4 ? *mapped : weight;
                Check(FastllmCudaGraphBeginCapture(), "embedding begin capture");
                Check(FastllmCudaEmbedding(input, capturedTable, actual), "embedding captured dispatch");
                Check(FastllmCudaGraphEndCapture(&graph) && FastllmCudaGraphInstantiate(graph, &exec), "embedding instantiate");
                for (float &id : ids) id = int(id + 9) % vocab;
                FastllmCudaCopyFromHostToDevice(input.cudaData, ids.data(), ids.size()*sizeof(float));
                Check(FastllmCudaGraphLaunch(exec), "embedding graph replay");
                ForceDeviceSync();
                Data replay(actual); replay.ToDevice(DataDevice::CPU);
                const float *ref = (const float *)reference.cpuData;
                for (int i = 0; i < rows; ++i)
                    Check(std::memcmp(replay.cpuData + size_t(i)*width*4, ref+size_t(ids[i])*width, width*4) == 0,
                          "packed CUDA embedding replay mismatch");
                FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
                checked += size_t(rows)*width*2;
            }
        }
    }
    std::cout << "PASS: packed CUDA embedding and graph replay match CPU FP32 import exactly: "
              << checked << " elements\n";
#endif
}

int main(int argc, char **argv) {
    try {
        SetThreads(2); SetDeviceMap({{"cpu", 1}}); SetMoeDeviceMap({{"cpu", 1}});
        SetCudaEmbedding(false);
        SetMoeCudaCacheBytes(0); setenv("FASTLLM_QWEN4_ENABLE_MTP", "0", 1);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (argc == 3 && std::string(argv[1]) == "--basalt-hc") {
            TestPackedHyperMix(argv[2]); return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--sm75-hc") return TestSm75Hc();
#endif
        if (argc == 2 && std::string(argv[1]) == "--basalt") {
            Fixture fixture;
            TestBasaltImport(fixture.directory);
            puts("PASS: Qwen4 Basalt tensor offsets and expert scales");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--vision-cpu") {
            Qwen4GGUFTestAccess::CheckVisionCpuActivationType(); return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--packed-embedding") {
            Fixture fixture;
            TestEmbeddingImport(fixture);
            TestCudaPackedEmbedding(); return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--attention-graph") {
#ifdef USE_CUDA
            if (FastllmCudaGetDeviceCount() < 1) return 77;
            Qwen4GGUFTestAccess::CheckFullAttentionGraph(); return 0;
#else
            return 77;
#endif
        }
        if (argc == 2 && std::string(argv[1]) == "--qsa-causal-mask") {
#ifdef USE_CUDA
            if (FastllmCudaGetDeviceCount() < 1) return 77;
            FastllmCudaSetDevice(0);
            Qwen4GGUFTestAccess::CheckQsaCausalMask();
            return 0;
#else
            return 77;
#endif
        }
        if (argc == 2 && std::string(argv[1]) == "--remote-moe") {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (FastllmCudaGetDeviceCount() < 2) return 77;
            Qwen4GGUFTestAccess::CheckRemoteMoeDispatch();
            return 0;
#else
            return 77;
#endif
        }
        if (argc == 2 && std::string(argv[1]) == "--graph-slot-reset") {
#ifdef USE_CUDA
            if (FastllmCudaGetDeviceCount() < 1) return 77;
            FastllmCudaSetDevice(0);
            Qwen4GGUFTestAccess::CheckFullGraphPolicy();
            Qwen4GGUFTestAccess::CheckGraphSlotReset();
            Qwen4GGUFTestAccess::CheckGraphSlotReset(0, 0, true);
            Qwen4GGUFTestAccess::CheckGraphSlotOwnership(0, true, true);
            Qwen4GGUFTestAccess::CheckGraphSlotOwnership(0);
            Qwen4GGUFTestAccess::CheckGraphSlotOwnership(0, true);
            if (FastllmCudaGetDeviceCount() >= 2) {
                Qwen4GGUFTestAccess::CheckGraphSlotOwnership(1);
                Qwen4GGUFTestAccess::CheckGraphSlotOwnership(1, true);
                Qwen4GGUFTestAccess::CheckGraphSlotOwnership(1, true, true);
                Qwen4GGUFTestAccess::CheckGraphSlotReset(0, 1, true);
                Qwen4GGUFTestAccess::CheckGraphSlotReset(1, 0, true);
            }
            return 0;
#else
            return 77;
#endif
        }
        if (argc == 2 && std::string(argv[1]) == "--tp-load") return TestStreamingTpImport();
        if (argc == 2 && std::string(argv[1]) == "--hybrid-load") return TestHybridBackboneImport();
        if (argc == 2 && std::string(argv[1]) == "--draft-vocab") {
#ifdef USE_CUDA
            if (FastllmCudaGetDeviceCount() < 1) return 77;
#else
            return 77;
#endif
            Fixture fixture;
            Qwen4GGUFTestAccess::CheckDraftVocabulary(fixture.directory, GGML_TYPE_Q8_0);
            Qwen4GGUFTestAccess::CheckDraftVocabulary(fixture.directory, GGML_TYPE_Q6_K);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--ple-graph") {
#ifdef USE_CUDA
            if (FastllmCudaGetDeviceCount() < 1) return 77;
            Fixture fixture;
            SetNgramDevice("disk");
            auto base = CreateLLMModelFromGGUFFile(fixture.files[0], "");
            auto *model = dynamic_cast<Qwen4ExpModel *>(base.get());
            Check(model, "PLE graph fixture model");
            Qwen4GGUFTestAccess::Prepare(*model);
            Qwen4GGUFTestAccess::CheckPlePrefetch(*model);
            Qwen4GGUFTestAccess::CheckPleGraph(*model);
            return 0;
#else
            return 77;
#endif
        }
        TestConcurrentExpertMerges();
        TestDirectMergeFormats();
        TestQwen4FusedProjectionViews();
        Fixture fixture;
        TestFloatImport(fixture.directory);
        TestEmbeddingImport(fixture);
        TestMtpImport(fixture);
        TestEmbeddedMtpImport();
        for (bool disk : {true, false}) {
            SetNgramDevice(disk ? "disk" : "cpu");
            auto base = CreateLLMModelFromGGUFFile(fixture.files[0], "");
            auto *m = dynamic_cast<Qwen4ExpModel *>(base.get()); Check(m != nullptr, "architecture dispatch");
            Check(m->GetExecutionMode() == ExecutionMode::Cpu,
                  "CPU execution mode must ignore the PLE storage device");
            Qwen4GGUFTestAccess::CheckMetadata(*m);
            const std::string p = "model.language_model.layers.0.linear_attn.";
            for (const char *name : {"in_proj_qkv.weight", "in_proj_z.weight"}) {
                Data &w = m->weight[p + name];
                Check(w.dataType == DATA_GGUF_FORMAT && w.ggmlType == GGML_TYPE_Q8_0 && !w.IsRepacked,
                      "quantized GDN projection was expanded or repacked before row restoration");
            }
            for (const auto &suffix : {"in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "dt_bias"}) {
                Data &w = m->weight[p + suffix];
                const bool prefix = suffix == std::string("in_proj_qkv.weight") || suffix == std::string("conv1d.weight");
                const int offset = prefix ? 16 : 0, hd = w.dims[0] == 6 ? 1 : 4;
                const int cols = w.dims.size() == 2 ? w.dims[1] : 1;
                for (int r = 0; r < w.dims[0]; ++r) for (int c = 0; c < cols; ++c)
                    Check(At(w, r * cols + c) == (r < offset ? -1 : (r - offset) / hd + 1), "GDN row permutation");
            }
            for (int i = 0; i < 6; ++i) Check(std::abs(At(m->weight[p + "A_log"], i) - std::log(float(i + 1))) < 1e-6, "GDN negative-exp decay");
            for (int i = 0; i < 256 * 24; ++i) Check(At(m->weight[p + "out_proj.weight"], i) == i % 24 / 4 + 1, "GDN column permutation");
            Data &index = m->weight["model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight"];
            Check(index.dims == std::vector<int>({12, 256}), "QSA merged shape");
            for (int i = 0; i < 12 * 256; ++i) Check(At(index, i) == (i < 8 * 256 ? 8 : 4), "QSA BF16 Q/K concatenation");
            Check(m->weight["model.language_model.layers.0.mlp.shared_expert_gate.weight"].dims == std::vector<int>({1, 256}), "shared gate shape");
            Data &expert = m->weight["model.language_model.layers.0.mlp.experts.1.gateup_proj.weight"];
            Check(expert.dataType == DATA_GGUF_FORMAT && expert.ggmlType == GGML_TYPE_IQ2_XS && expert.dims == std::vector<int>({64, 256}), "packed expert merge changed format");
            Data &ple = m->weight["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"];
            Check(ple.isDiskWeight == disk && (ple.cpuData == nullptr) == disk && ple.ggmlType == GGML_TYPE_IQ4_NL, "PLE residency/quantization");
            if (disk) {
                Data ids(INT32, {5}), output; ids.Allocate();
                const int32_t rows[] = {11, 0, 5, 11, 1}; std::memcpy(ids.cpuData, rows, sizeof(rows));
                DiskEmbeddingOp op(true); DataDict data{{"input", &ids}, {"weight", &ple}, {"output", &output}};
                op.Reshape("EmbeddingDirect", data, {}, {}); op.Run("EmbeddingDirect", data, {}, {});
                Check(output.dataType == FLOAT32 && output.dims == std::vector<int>({5, 32}), "disk GGUF output type/shape");
                const int values[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
                for (int i = 0; i < 5; ++i) for (int c = 0; c < 32; ++c)
                    Check(At(output, i * 32 + c) == values[c < 16 ? rows[i] : 15 - rows[i]], "IQ4_NL disk row lookup or duplicate reuse");
            }
            m->OnModelWeightsLoaded(); // Repeat notification must not permute twice.
            Check(At(m->weight[p + "out_proj.weight"], 12) == 4, "GGUF restoration is not idempotent");
            Qwen4GGUFTestAccess::Prepare(*m);
            if (disk) Qwen4GGUFTestAccess::CheckPlePrefetch(*m);
            Check(At(m->weight["model.language_model.hyper_connection_mixer.hc_norm.weight"], 0) == 1.5f, "GGUF RMSNorm offset applied twice");
            Check(At(m->weight["model.language_model.layers.1.self_attn.indexer.k_layernorm.weight"], 0) == 1.25f, "GGUF QSA norm offset applied twice");
            if (!disk) {
                Qwen4ExpModel hf;
                hf.weight.dicts = m->weight.dicts;
                hf.weight.dicts.erase("gguf_architecture");
                hf.deviceMap = hf.moeDeviceMap = {{"cpu", 1}};
                hf.InitParams();
                const std::string norm = "model.language_model.hyper_connection_mixer.hc_norm.weight";
                const std::string key = "model.language_model.layers.1.self_attn.indexer.k_layernorm.weight";
                hf.weight.AddEmptyWeight(norm, {512}, FLOAT32);
                hf.weight.AddEmptyWeight(key, {4}, FLOAT32);
                hf.weight[norm].Allocate();
                hf.weight[key].Allocate();
                std::fill_n(reinterpret_cast<float *>(hf.weight[norm].cpuData), 512, .5f);
                std::fill_n(reinterpret_cast<float *>(hf.weight[key].cpuData), 4, .25f);
                Qwen4GGUFTestAccess::Prepare(hf);
                Check(At(hf.weight[norm], 0) == 1.5f && At(hf.weight[key], 0) == 1.25f,
                      "HF RMSNorm lost its +1 offset");
            }
        }
        std::cout << "PASS: Qwen4 three-shard GGUF import, layouts, quantized PLE and norms\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
