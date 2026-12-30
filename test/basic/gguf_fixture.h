#pragma once

#include "gguf.h"
#include "json11.hpp"
#include "utils.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace gguf_fixture {
using namespace fastllm;
using Json = json11::Json;
inline void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
using Bytes = std::vector<uint8_t>;
template<class T> void Put(Bytes &out, T value) {
    const auto *p = reinterpret_cast<const uint8_t *>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}
inline void String(Bytes &out, const std::string &s) {
    Put<uint64_t>(out, s.size()); out.insert(out.end(), s.begin(), s.end());
}
inline void Value(Bytes &out, const Json &value) {
    if (value.is_string()) { Put<uint32_t>(out, 8); String(out, value.string_value()); }
    else if (value.is_array()) {
        const bool strings = !value.array_items().empty() && value[0].is_string();
        Put<uint32_t>(out, 9); Put<uint32_t>(out, strings ? 8 : 10);
        Put<uint64_t>(out, value.array_items().size());
        for (const auto &n : value.array_items()) {
            if (strings) String(out, n.string_value());
            else Put<uint64_t>(out, n.number_value());
        }
    } else if (value.number_value() != value.int_value()) {
        Put<uint32_t>(out, 6); Put<float>(out, float(value.number_value()));
    } else { Put<uint32_t>(out, 10); Put<uint64_t>(out, value.number_value()); }
}
struct Tensor { std::string name; std::vector<int> dims; ggml_type type; Bytes bytes; };
inline Tensor FloatTensor(const std::string &name, const std::vector<int> &dims, ggml_type type,
                   const std::vector<float> &values, float q8Scale = .125f) {
    Tensor t{name, dims, type, {}};
    if (type == GGML_TYPE_Q6_K) {
        t.bytes.resize(ggml_row_size(type, values.size()));
        quantize_row_q6_K_ref(values.data(), reinterpret_cast<block_q6_K *>(t.bytes.data()), values.size());
        return t;
    }
    if (type == GGML_TYPE_Q8_0) {
        Check(values.size() % 32 == 0, "Q8 fixture block alignment");
        for (size_t b = 0; b < values.size(); b += 32) {
            Put<uint16_t>(t.bytes, float_to_half(q8Scale));
            for (int c = 0; c < 32; ++c) Put<int8_t>(t.bytes, int8_t(values[b + c] / q8Scale));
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
inline void Write(const std::string &path, const Json::object &metadata, const std::vector<Tensor> &tensors) {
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
} // namespace gguf_fixture
