#pragma once
#include "tensor_source.h"
#include "json11.hpp"
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace fastllm {
// Compressed-tensors W8A8 uses signed rows with separate BF16 scales.
// FastLLM INT8_PERCHANNEL stores unsigned codes, minimum and scale in each row.
struct Int8PerChannelSource final : TensorSource {
    TensorFileRange codes, scales;
    int columns;

    DataType StoredType() const override { return INT8_PERCHANNEL; }
    void Configure(Data &) const override {}

    uint8_t *Read(DataType destination) const override {
        if (destination != INT8_PERCHANNEL)
            throw std::invalid_argument("W8A8 requires native per-channel storage");
        const size_t rows = scales.bytes / sizeof(uint16_t);
        const size_t pitch = GetDataBytes(INT8_PERCHANNEL, 1, columns);
        auto output = std::make_unique<uint8_t[]>(pitch * rows);
        std::vector<uint16_t> scale(rows);
        scales.Read(reinterpret_cast<uint8_t *>(scale.data()));
        // Bound temporary I/O even for a complete gate/up projection.
        const size_t chunk = std::min(rows, size_t(4 << 20) / columns);
        std::vector<uint8_t> buffer(chunk * columns);
        for (size_t first = 0; first < rows; first += chunk) {
            const size_t count = std::min(chunk, rows - first);
            codes.Read(buffer.data(), first * columns, count * columns);
            for (size_t i = 0; i < count; ++i) {
                const float s = BFloat16BitsToFloat32(scale[first + i]);
                if (!(s >= 0.f) || !std::isfinite(s) || !std::isfinite(128.f * s))
                    throw std::invalid_argument("Invalid W8A8 channel scale");
                auto *row = output.get() + (first + i) * pitch;
                for (int j = 0; j < columns; ++j) row[j] = buffer[i * columns + j] ^ 128;
                const float meta[2] = {-128.f * s, s};
                std::memcpy(row + columns, meta, sizeof(meta));
            }
        }
        return output.release();
    }
};

template<class Item>
void NormalizeInt8PerChannelSources(const json11::Json &quant, std::map<std::string, Item> &items) {
    if (quant["format"].string_value() != "int-quantized") return;
    const auto &groups = quant["config_groups"].object_items();
    auto symmetric = [](const json11::Json &spec, const char *strategy, bool dynamic) {
        return spec["num_bits"] == 8 && spec["type"] == "int" && spec["symmetric"] == true &&
               spec["strategy"].string_value() == strategy && spec["dynamic"] == dynamic;
    };
    if (groups.size() != 1 ||
        !symmetric(groups.begin()->second["weights"], "channel", false) ||
        !symmetric(groups.begin()->second["input_activations"], "token", true) ||
        !groups.begin()->second["output_activations"].is_null())
        throw std::invalid_argument("Expected symmetric W8A8 channel weights and dynamic token inputs");
    std::vector<std::string> names;
    for (const auto &entry : items) {
        if (entry.second.dtype == "I8" && StringEndWith(entry.first, "_proj.weight") &&
            (StringStartWith(entry.first, "model.language_model.layers.") ||
             StringStartWith(entry.first, "model.layers."))) names.push_back(entry.first);
    }
    if (names.empty()) throw std::invalid_argument("No W8A8 text projections found");
    for (const auto &name : names) {
        auto &w = items.at(name);
        auto it = items.find(name + "_scale");
        if (it == items.end() || w.intShape.size() != 2 || w.intShape[0] <= 0 ||
            w.intShape[1] <= 0 || w.intShape[1] > 65536 || w.intShape[1] % 16 ||
            w.bytes != uint64_t(w.intShape[0]) * w.intShape[1] ||
            it->second.intShape != std::vector<int>{w.intShape[0], 1} ||
            it->second.dtype != "BF16" || it->second.bytes != uint64_t(w.intShape[0]) * 2 ||
            items.count(name + "_zero_point"))
            throw std::invalid_argument("Invalid W8A8 projection " + name);
        auto source = std::make_shared<Int8PerChannelSource>();
        source->columns = w.intShape[1];
        source->codes = {w.fileName, w.data_offsets.at(0), w.bytes};
        auto &s = it->second;
        source->scales = {s.fileName, s.data_offsets.at(0), s.bytes};
        w.dtype = "INT8_PERCHANNEL";
        w.bytes = GetDataBytes(INT8_PERCHANNEL, w.intShape[0], w.intShape[1]);
        w.source = std::move(source);
        items.erase(it);
    }
}
}
