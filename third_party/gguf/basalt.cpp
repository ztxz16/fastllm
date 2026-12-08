// Basalt v2 wire layout: Basalt include/basalt/core/model_format.hpp and tools/model_file.py.
#include "basalt.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fastllm {
namespace {
    struct Section { uint64_t offset, bytes; };

    void require(bool valid, const std::string &message) {
        if (!valid) throw std::runtime_error("Basalt: " + message);
    }

    uint64_t little(const unsigned char *p, unsigned bytes) {
        uint64_t value = 0;
        for (unsigned i = 0; i < bytes; ++i) value |= uint64_t(p[i]) << (8 * i);
        return value;
    }

    uint64_t integer(const json11::Json &j, uint64_t limit, const std::string &name) {
        const double n = j.number_value();
        require(j.is_number() && std::isfinite(n) && n >= 0 && n < 0x1p53 &&
                n == std::floor(n) && static_cast<uint64_t>(n) <= limit, "invalid " + name);
        return static_cast<uint64_t>(n);
    }

    class Archive {
        std::ifstream file;
        std::map<std::string, Section> sections;
    public:
        explicit Archive(const std::string &path) : file(path, std::ios::binary | std::ios::ate) {
            const auto end = file.tellg();
            require(end >= 65536, "invalid file or truncated header: " + path);
            unsigned char h[64];
            read(0, h, sizeof(h));
            require(!std::memcmp(h, "BASALTMF", 8) && little(h + 8, 4) == 2, "expected a v2 model");
            const auto count = little(h + 12, 4), size = little(h + 16, 8);
            require(size == uint64_t(end) && count <= (65536 - 64) / 128, "invalid section directory");
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (uint64_t i = 0; i < count; ++i) {
                unsigned char e[128];
                read(64 + i * sizeof(e), e, sizeof(e));
                const auto nameEnd = std::find(e, e + 64, 0);
                require(nameEnd != e && nameEnd != e + 64, "invalid section name");
                std::string name(e, nameEnd);
                Section s{little(e + 64, 8), little(e + 72, 8)};
                require(s.offset >= 65536 && s.offset % (2U << 20) == 0 && s.offset <= size &&
                        s.bytes <= size - s.offset && sections.emplace(name, s).second, "invalid section " + name);
                if (s.bytes) ranges.emplace_back(s.offset, s.offset + s.bytes);
            }
            std::sort(ranges.begin(), ranges.end());
            for (size_t i = 1; i < ranges.size(); ++i)
                require(ranges[i - 1].second <= ranges[i].first, "overlapping sections");
        }

        void read(uint64_t offset, void *dst, size_t bytes) {
            file.seekg(offset);
            require(bool(file.read(static_cast<char *>(dst), bytes)), "short read at " + std::to_string(offset));
        }

        bool contains(const std::string &name) const { return sections.count(name) != 0; }

        Section section(const std::string &name) const {
            const auto it = sections.find(name);
            require(it != sections.end(), "missing section " + name);
            return it->second;
        }

        std::string text(const std::string &name, uint64_t limit) {
            const auto s = section(name);
            require(s.bytes > 0 && s.bytes <= limit, "invalid size for " + name);
            std::string result(s.bytes, '\0');
            read(s.offset, &result[0], result.size());
            return result;
        }
    };

    ggml_tensor matrix(const std::string &name, ggml_type type, const std::vector<int> &ggmlShape) {
        ggml_tensor t{};
        t.name = name;
        t.type = type;
        t.dims.assign(ggmlShape.rbegin(), ggmlShape.rend());
        std::fill_n(t.ne, GGML_MAX_DIMS, 1);
        std::copy(ggmlShape.begin(), ggmlShape.end(), t.ne);
        auto block = ggml_blck_size(type);
        require(block > 0 && t.ne[0] % block == 0, "unaligned tensor " + name);
        t.nb[0] = ggml_type_size(type);
        const size_t rowBlocks = t.ne[0] / block;
        require(rowBlocks <= std::numeric_limits<size_t>::max() / t.nb[0], "oversized tensor " + name);
        size_t bytes = t.nb[0] * rowBlocks;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            t.nb[i] = bytes;
            require(bytes <= std::numeric_limits<size_t>::max() / t.ne[i], "oversized tensor " + name);
            bytes *= t.ne[i];
        }
        return t;
    }

    void readDense(BasaltModel &model, Archive &file, const json11::Json &index, const std::string &path) {
        require(!index.object_items().empty(), "missing tensor index");
        std::vector<std::pair<ggml_tensor, uint64_t>> tensors;
        for (const auto &[name, entry] : index.object_items()) {
            const auto type = static_cast<ggml_type>(integer(entry["type_id"], GGML_TYPE_COUNT - 1, name));
            require(type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 ||
                    type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0, "unsupported dense type for " + name);
            const auto &shape = entry["shape"].array_items();
            require(!shape.empty() && shape.size() <= GGML_MAX_DIMS, "invalid shape for " + name);
            std::vector<int> dims;
            for (const auto &d : shape) {
                int n = integer(d, std::numeric_limits<int>::max(), name);
                require(n > 0, "empty dimension for " + name);
                dims.push_back(n);
            }
            auto t = matrix(name, type, dims);
            const auto s = file.section(entry["section"].is_null() ? "gguf" : entry["section"].string_value());
            const auto offset = integer(entry["offset"], s.bytes, name);
            require(integer(entry["bytes"], s.bytes - offset, name) == ggml_nbytes(&t), "invalid extent for " + name);
            tensors.emplace_back(std::move(t), s.offset + offset);
        }
        AppendGGUFTensorTasks("qwen4_exp", path, tensors, model.weights);
        require(model.weights.size() == tensors.size(), "unmapped Qwen4 backbone tensor");
        for (auto &task : model.weights) {
            if (task.tensor.type == GGML_TYPE_Q6_K && task.name.find(".mlp.shared_expert.") != std::string::npos)
                task.replaceType = GGUFWeightReplaceRule::GGUFWeightReplaceDirect;
        }
    }

    void readDenseI8(BasaltModel &model, Archive &file, const json11::Json &meta, const std::string &path) {
        const auto &index = meta["dense_i8"];
        if (index.is_null() || !file.contains("dense_i8") ||
            index["block"].string_value() != "row" || index["scale"].string_value() != "fp32") return;
        const auto section = file.section("dense_i8");
        const auto &params = model.params;
        const int keyHeads = params["qwen4exp.ssm.group_count"].int_value();
        const int valueHeads = params["qwen4exp.ssm.time_step_rank"].int_value();
        const int keyDim = params["qwen4exp.ssm.state_size"].int_value();
        const int inner = params["qwen4exp.ssm.inner_size"].int_value();
        const char *hc = std::getenv("FASTLLM_BASALT_HC_I8_PREFILL");
        const bool includeHc = !hc || std::strcmp(hc, "1") == 0;
        for (const auto &[name, entry] : index["tensors"].object_items()) {
            if (!includeHc && (name.find(".hc_") != std::string::npos || name.compare(0, 10, "output_hc_") == 0)) continue;
            const int in = integer(entry["in"], INT_MAX, name), out = integer(entry["out"], INT_MAX, name);
            if (!in || !out || in % 128 || out % 128) continue;
            const auto codes = integer(entry["offset"], section.bytes, name);
            const auto scales = integer(entry["scales_offset"], section.bytes, name);
            require(uint64_t(in) * out <= section.bytes - codes && uint64_t(out) * sizeof(float) <= section.bytes - scales,
                    "invalid dense_i8 extent for " + name);
            BasaltI8Projection p{path, section.offset + codes, section.offset + scales, in, out};
            const bool qkv = name.find(".attn_qkv.weight") != std::string::npos;
            if (qkv || name.find(".attn_gate.weight") != std::string::npos) {
                const int64_t first = qkv ? 2LL * keyHeads * keyDim : 0;
                if (keyHeads <= 0 || valueHeads <= 0 || valueHeads % keyHeads || keyDim <= 0 ||
                    inner <= 0 || inner % valueHeads || first < 0 || first + inner != out) continue;
                p.firstValueRow = int(first);
                p.keyHeads = keyHeads;
                p.valueHeads = valueHeads;
                p.headDim = inner / valueHeads;
            }
            model.denseI8.emplace(name, std::move(p));
        }
    }

    // HC8 stores the decode copy of each HC projection alongside its dense source.
    void selectHcWeights(BasaltModel &model, Archive &file) {
        if (!file.contains("hc8")) return;
        const Section section = file.section("hc8");
        unsigned char header[16], entry[160];
        require(section.bytes >= sizeof(header), "truncated hc8 header");
        file.read(section.offset, header, sizeof(header));
        const uint64_t count = little(header + 12, 4);
        require(!std::memcmp(header, "BASALTH8", 8) && little(header + 8, 4) == 1 &&
                count <= (section.bytes - sizeof(header)) / sizeof(entry), "invalid hc8 directory");
        const std::regex target(R"(^(blk\.[0-9]+\.hc_(attn|ffn)_(down|up|inject)|output_hc_(down|up))\.weight$)");
        std::map<std::string, ReadGGUFTask *> pending;
        for (auto &task : model.weights)
            if (std::regex_match(task.tensor.name, target)) pending.emplace(task.tensor.name, &task);
        std::set<std::string> seen;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (uint64_t i = 0; i < count; ++i) {
            file.read(section.offset + sizeof(header) + i * sizeof(entry), entry, sizeof(entry));
            const auto end = std::find(entry, entry + 128, 0);
            require(end != entry && end != entry + 128, "invalid hc8 tensor name");
            const std::string name(entry, end);
            const uint64_t rows = little(entry + 128, 4), cols = little(entry + 132, 4);
            const uint64_t stride = little(entry + 136, 4), offset = little(entry + 144, 8);
            const uint64_t bytes = little(entry + 152, 8);
            require(rows && rows <= INT_MAX && cols && cols <= INT_MAX && cols % 32 == 0 &&
                    stride == ((cols / 32 + 7) & ~uint64_t(7)) && bytes == rows * (cols + 2 * stride) &&
                    offset >= sizeof(header) + count * sizeof(entry) && offset % 256 == 0 &&
                    offset <= section.bytes && bytes <= section.bytes - offset && seen.insert(name).second,
                    "invalid hc8 extent for " + name);
            ranges.emplace_back(offset, offset + bytes);
            if (name.compare(0, 4, "mtp.") == 0) continue;
            auto it = pending.find(name);
            require(it != pending.end(), "unmapped hc8 weight " + name);
            auto &task = *it->second;
            require(task.tensor.dims == std::vector<int>({int(rows), int(cols)}), "hc8 shape mismatch for " + name);
            task.tensor = matrix(name, GGML_TYPE_Q8_0, {int(cols), int(rows)});
            task.offset = section.offset + offset;
            task.replaceType = GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8;
            pending.erase(it);
        }
        require(pending.empty(), "missing hc8 backbone projection");
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            require(ranges[i-1].second <= ranges[i].first, "overlapping hc8 entries");
    }

    void readExperts(BasaltModel &model, Archive &file, const std::string &path) {
        const auto &p = model.params;
        auto dim = [&](const char *key) {
            std::string name = std::string("qwen4exp.") + key;
            int d = integer(p[name], std::numeric_limits<int>::max(), name);
            require(d > 0, "empty " + name);
            return d;
        };
        const int layers = dim("block_count"), experts = dim("expert_count");
        const int hidden = dim("embedding_length"), inner = dim("expert_feed_forward_length");
        const auto s = file.section("experts");
        std::istringstream rows(file.text("experts.layout", 4U << 20));
        std::string line;
        require(bool(std::getline(rows, line)) && line.rfind("# experts v6:", 0) == 0, "expected experts v6 layout");
        auto gate = matrix("", GGML_TYPE_NVFP4, {hidden, inner});
        auto down = matrix("", GGML_TYPE_NVFP4, {inner, hidden});
        const uint64_t bytes = ggml_nbytes(&gate);
        require(s.bytes >= 16 && bytes == ggml_nbytes(&down) && bytes <= (s.bytes - 16) / 3,
                "invalid expert dimensions");
        const uint64_t stride = bytes * 3 + 16;
        std::set<int> seen;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        while (std::getline(rows, line)) {
            if (line.empty()) continue;
            std::istringstream row(line);
            int layer, gu, d;
            uint64_t offset, blob;
            std::string extra;
            require(bool(row >> layer >> gu >> d >> offset >> blob) && !(row >> extra) && layer >= 0 &&
                    layer < layers && seen.insert(layer).second, "invalid expert layout row");
            require(gu == GGML_TYPE_NVFP4 && d == GGML_TYPE_NVFP4 && blob == stride,
                    "unsupported expert encoding in layer " + std::to_string(layer));
            require(offset <= s.bytes && uint64_t(experts) <= (s.bytes - offset) / blob, "invalid expert range");
            ranges.emplace_back(offset, offset + experts * blob);
            const size_t firstWeight = model.weights.size();
            bool usePlanar = true;
            for (int e = 0; e < experts; ++e) {
                const uint64_t base = s.offset + offset + e * blob;
                unsigned char tail[12];
                file.read(base + 3 * bytes, tail, sizeof(tail));
                const std::string prefix = "model.language_model.layers." + std::to_string(layer) +
                                           ".mlp.experts." + std::to_string(e) + ".";
                const char *projections[] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
                float gateScale = 0;
                for (int j = 0; j < 3; ++j) {
                    auto &t = j == 2 ? down : gate;
                    t.name = prefix + projections[j];
                    uint32_t bits = little(tail + 4 * j, 4);
                    float scale;
                    std::memcpy(&scale, &bits, 4);
                    require(std::isfinite(scale) && scale >= 0, "invalid expert scale for " + t.name);
                    if (j == 0) gateScale = scale;
                    if (scale == 0 || !std::isfinite(scale * 128.f) || (j == 1 && scale != gateScale))
                        usePlanar = false;
                    model.expertScales.emplace(t.name, scale);
                    model.weights.emplace_back(t.name, nullptr, t, path, base + j * bytes);
                }
            }
            // The fast layout uses one positive multiplier per merged gate/up.
            // Keep the row-packed layout for the whole layer if this would round a scale.
            if (usePlanar) {
                for (size_t i = firstWeight; i < model.weights.size(); ++i)
                    model.weights[i].replaceType = GGUFWeightReplaceRule::GGUFWeightReplacePlanarNVFP4;
            }
        }
        require(seen.size() == size_t(layers), "missing expert layers");
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            require(ranges[i - 1].second <= ranges[i].first, "overlapping expert layers");
    }
}

bool IsBasaltFile(const std::string &path) {
    std::string suffix = path.size() < 7 ? "" : path.substr(path.size() - 7);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return std::tolower(c); });
    return suffix == ".basalt";
}

BasaltModel ReadBasaltModel(const std::string &path, bool readWeights) {
    Archive file(path);
    std::string error;
    const auto meta = json11::Json::parse(file.text("meta", 256U << 20), error);
    require(error.empty(), "invalid metadata JSON: " + error);
    BasaltModel model;
    model.params = meta["gguf_kv"];
    require(model.params["general.architecture"].string_value() == "qwen4exp", "expected a Qwen4Exp text backbone");
    require(!model.params["qwen4exp.ple.layers"].array_items().empty(), "missing Qwen4 PLE layer configuration");
    if (readWeights) {
        readDense(model, file, meta["tensors"], path);
#if defined(FASTLLM_ENABLE_BASALT_I8_SM120)
        const char *denseI8 = std::getenv("FASTLLM_BASALT_DENSE_I8_PREFILL");
        if (!denseI8 || std::strcmp(denseI8, "1") == 0) readDenseI8(model, file, meta, path);
#endif
        selectHcWeights(model, file);
        readExperts(model, file, path);
    }
    return model;
}
}
