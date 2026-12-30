#pragma once

#include "tensor_source.h"
#include <cstring>
#include <map>

namespace fastllm {
    // The two MMA variants consume different permutations of the same nibbles.
    // Pack directly into the final layout in bounded windows, including when
    // the scale and offset tensors live in separate safetensors shards.
    struct FractionalQ4Source final : TensorSource {
        TensorFileRange codes, scales, offsets;
        int groups;
        DataType type;

        DataType StoredType() const override { return type; }
        void Configure(Data &) const override {}

        static uint32_t PackWord(const uint8_t *p, int lane, bool draft) {
            if (draft) {
                p += lane;
                const unsigned lo = (p[0] & 15) | ((p[4] & 15) << 8) |
                                    ((p[8] & 15) << 4) | ((p[12] & 15) << 12);
                const unsigned hi = (p[0] >> 4) | ((p[4] >> 4) << 8) |
                                    (p[8] & 240) | ((p[12] & 240) << 8);
                return lo | (hi << 16);
            }
            auto four = [](unsigned u) {
                u = (u | (u << 8)) & 0x00ff00ffu;
                return (u | (u << 4)) & 0x0f0f0f0fu;
            };
            p += lane * 2;
            return four(p[0] | (p[1] << 8)) | (four(p[8] | (p[9] << 8)) << 4);
        }

        uint8_t *Read(DataType destination) const override {
            AssertInFastLLM(destination == type, "fractional_q4 must retain the checkpoint format.");
            const size_t count = codes.bytes / 128;
            const size_t chunk = std::min(count, size_t(32768));
            std::vector<uint8_t> input(chunk * 128);
            std::vector<uint16_t> scale(chunk), offset(chunk);
            std::unique_ptr<uint8_t[]> data(new uint8_t[count * 132]);
            for (size_t first = 0; first < count; first += chunk) {
                size_t n = std::min(count - first, chunk);
                codes.Read(input.data(), first * 128, n * 128);
                scales.Read((uint8_t*)scale.data(), first * 2, n * 2);
                offsets.Read((uint8_t*)offset.data(), first * 2, n * 2);
                for (size_t i = 0; i < n; ++i) {
                    const size_t index = first + i;
                    const size_t row = index / groups;
                    const size_t tile = (row / 16) * groups + index % groups;
                    auto *out = reinterpret_cast<uint32_t *>(data.get() + tile * 16 * 132);
                    out[512 + row % 16] = scale[i] | (uint32_t(offset[i]) << 16);
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t *p = input.data() + 128 * i + j * 16;
                        for (int lane = 0; lane < 4; ++lane) {
                            out[j * 64 + (row % 8) * 8 + lane * 2 + (row % 16) / 8] =
                                PackWord(p, lane, type == FRACTIONAL_Q4_BF16);
                        }
                    }
                }
            }
            return data.release();
        }
    };

    // The vision tower uses affine Q4 and symmetric I8 in 32-value groups.
    // Its Q/K and V rows share one FP16 matrix after the normal QKV merge.
    // Decode to that common type in bounded chunks. Match the published
    // BF16 rounding before handing the values to the existing vision path.
    struct VisionGroup32Source final : TensorSource {
        TensorFileRange codes, scales, minima;
        DataType StoredType() const override { return FLOAT16; }
        void Configure(Data &) const override {}

        uint8_t *Read(DataType destination) const override {
            AssertInFastLLM(destination == FLOAT16, "Invalid Muse vision destination.");
            const bool affine = minima.bytes != 0;
            const int step = affine ? 16 : 32;
            const size_t groups = scales.bytes / 2;
            auto data = std::make_unique<uint8_t[]>(groups * 64);
            auto *out = reinterpret_cast<uint16_t *>(data.get());
            const size_t chunk = std::min(groups, size_t(32768));
            std::vector<uint8_t> src(chunk * step);
            std::vector<uint16_t> scale(chunk), base(chunk);
            for (size_t first = 0; first < groups; first += chunk) {
                const size_t count = std::min(chunk, groups - first);
                codes.Read(src.data(), first * step, count * step);
                scales.Read(reinterpret_cast<uint8_t *>(scale.data()), first * 2, count * 2);
                if (affine) minima.Read(reinterpret_cast<uint8_t *>(base.data()), first * 2, count * 2);
                for (size_t g = 0; g < count; ++g) {
                    const float d = half_to_float(scale[g]), m = half_to_float(base[g]);
                    const uint8_t *p = src.data() + g * step;
                    for (int i = 0; i < 32; ++i) {
                        const int q = affine ? (p[i / 2] >> (4 * (i & 1))) & 15 : int(int8_t(p[i]));
                        out[(g + first) * 32 + i] = float_to_half(RoundFloat32ToBFloat16RNE(q * d + m));
                    }
                }
            }
            return data.release();
        }
    };

    template<class Item>
    void NormalizeMuseVisionGroup32(std::map<std::string, Item> &items, const std::string &key) {
        const bool affine = items.count(key + "_packed") != 0;
        auto &q = items.at(affine ? key + "_packed" : key);
        const auto &s = items.at(key + "_scale");
        AssertInFastLLM(q.dtype == (affine ? "U8" : "I8") && q.intShape.size() == 2 &&
            q.intShape[0] > 0 && q.intShape[1] > 0 && q.intShape[1] <= INT32_MAX / 2 &&
            q.intShape[1] % (affine ? 16 : 32) == 0 && q.bytes == uint64_t(q.intShape[0]) * q.intShape[1],
            "Invalid Muse vision codes for " + key);
        const int rows = q.intShape[0], cols = q.intShape[1] * (affine ? 2 : 1);
        const auto valid = [&](const Item &v) {
            return v.dtype == "F16" && v.intShape == std::vector<int>{rows, cols / 32} &&
                   v.bytes == uint64_t(rows) * (cols / 16);
        };
        AssertInFastLLM(valid(s), "Invalid Muse vision scales for " + key);
        auto source = std::make_shared<VisionGroup32Source>();
        source->codes = {q.fileName, q.data_offsets.at(0), q.bytes};
        source->scales = {s.fileName, s.data_offsets.at(0), s.bytes};
        if (affine) {
            const auto &m = items.at(key + "_min");
            AssertInFastLLM(valid(m) && !items.count(key), "Invalid Muse vision minima for " + key);
            source->minima = {m.fileName, m.data_offsets.at(0), m.bytes};
        }
        auto &t = items[key];
        t.tensorName = key;
        t.fileName = q.fileName;
        t.data_offsets = q.data_offsets;
        t.dtype = "F16";
        t.intShape = {rows, cols};
        t.shape.assign(t.intShape.begin(), t.intShape.end());
        t.len = uint64_t(rows) * cols;
        t.bytes = t.len * 2;
        t.source = std::move(source);
        items.erase(key + "_scale");
        if (affine) {
            items.erase(key + "_packed");
            items.erase(key + "_min");
        }
    }

    template<class Item>
    void NormalizeFractionalQ4Sources(std::map<std::string, Item> &items) {
        auto range = [](const Item &t) {
            return TensorFileRange{t.fileName, t.data_offsets.at(0), t.bytes};
        };
        const std::string suffix = ".weight_packed";
        std::vector<std::string> keys, vision;
        for (const auto &entry : items) {
            const auto &key = entry.first;
            if (key.rfind("model.vision_", 0) == 0) {
                if (StringEndWith(key, ".weight_scale"))
                    vision.push_back(key.substr(0, key.size() - 6));
                continue;
            }
            if (key.size() > suffix.size() && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0)
                keys.push_back(key.substr(0, key.size() - suffix.size()));
        }
        for (const auto &key : vision) NormalizeMuseVisionGroup32(items, key);
        AssertInFastLLM(!keys.empty(), "No fractional_q4 weights found.");
        for (const auto &name : keys) {
            const std::string key = name + ".weight";
            auto &q = items.at(key + "_packed");
            auto s = items.find(key + "_scale"), z = items.find(key + "_offset");
            AssertInFastLLM(s != items.end() && z != items.end() && items.count(key) == 0 &&
                q.dtype == "U8" && q.intShape.size() == 2 && q.intShape[0] > 0 && q.intShape[0] % 16 == 0 &&
                q.intShape[1] > 0 && q.intShape[1] <= INT32_MAX / 2 && q.intShape[1] % 128 == 0 &&
                q.bytes == uint64_t(q.intShape[0]) * q.intShape[1], "Invalid fractional_q4 matrix " + name);
            int groups = q.intShape[1] / 128;
            for (auto part : {s, z}) {
                const auto &t = part->second;
                AssertInFastLLM(t.dtype == "F16" && t.intShape == std::vector<int>{q.intShape[0], groups} &&
                    t.bytes == q.bytes / 64, "Invalid fractional_q4 scale/offset for " + name);
            }
            auto src = std::make_shared<FractionalQ4Source>();
            src->codes = range(q);
            src->scales = range(s->second);
            src->offsets = range(z->second);
            src->groups = groups;
            // External DFlash projections are rooted at layers.* and fc.
            src->type = name == "fc" || name.rfind("layers.", 0) == 0 ? FRACTIONAL_Q4_BF16 : FRACTIONAL_Q4;
            auto &tensor = items[key];
            tensor.tensorName = key;
            tensor.fileName = q.fileName;
            tensor.data_offsets = q.data_offsets;
            tensor.dtype = "FRACTIONAL_Q4";
            tensor.intShape = {q.intShape[0], q.intShape[1] * 2};
            tensor.shape.assign(tensor.intShape.begin(), tensor.intShape.end());
            tensor.len = q.bytes * 2;
            tensor.bytes = q.bytes + s->second.bytes + z->second.bytes;
            tensor.source = std::move(src);
            items.erase(key + "_packed");
            items.erase(s);
            items.erase(z);
        }
    }
}
