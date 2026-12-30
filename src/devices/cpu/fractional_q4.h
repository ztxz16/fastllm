#pragma once
#include "fastllm.h"
#include "utils.h"
#include "parallel_range.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace fastllm {
namespace fractional {
    template<class F>
    inline void project(int n, int k, F compute) {
        auto range = [&](int first, int last) {
            for (int i = first; i < last; ++i) compute(i);
        };
        if (int64_t(n) * k < 256 * 1024) range(0, n);
        else CpuParallelFor(n, range);
    }

    inline float value(const Data &tensor, size_t i) {
        if (tensor.dataType == FLOAT32) return ((const float *)tensor.cpuData)[i];
        auto v = ((const uint16_t *)tensor.cpuData)[i];
        if (tensor.dataType == FLOAT16) return half_to_float(v);
        return BFloat16BitsToFloat32(v);
    }
    inline void write(Data &t, size_t i, float v) {
        if (t.dataType == FLOAT32) {
            ((float *)t.cpuData)[i] = v;
        } else if (t.dataType == BFLOAT16) {
            ((uint16_t *)t.cpuData)[i] = Float32ToBFloat16RNEBits(v);
        } else {
            ((uint16_t *)t.cpuData)[i] = float_to_half(v);
        }
    }

    // Global NoPE K and V use a trained affine round trip in groups of 32.
    inline void roundCache(Data &data) {
        AssertInFastLLM(data.cpuData && data.Count(0) % 32 == 0 &&
                        (data.dataType == FLOAT32 || data.dataType == FLOAT16 || data.dataType == BFLOAT16),
                        "Invalid fractional KV cache input.");
        for (size_t i = 0; i < data.Count(0); i += 32) {
            float lo = value(data, i), hi = lo;
            for (int j = 1; j < 32; ++j) {
                const float v = value(data, i + j);
                lo = std::min(v, lo);
                hi = std::max(v, hi);
            }
            const float span = hi > lo ? hi - lo : std::abs(hi);
            const float scale = half_to_float(float_to_half(std::max(span / 15.f, 0x1p-24f)));
            const float offset = half_to_float(float_to_half(lo / scale));
            for (int j = 0; j < 32; ++j) {
                const float q = std::nearbyint(value(data, i + j) / scale - offset);
                write(data, i + j, (std::clamp(q, 0.f, 15.f) + offset) * scale);
            }
        }
    }

    // The CPU fallback reads the identical tensor-core tile, even for a
    // host-resident embedding. Row lookup never dequantizes the vocabulary.
    struct Group {
        const uint32_t *words;
        float scale, offset;
        bool draft;
        Group(const Data &w, int row, int group) {
            draft = w.dataType == FRACTIONAL_Q4_BF16;
            auto tile = (const uint32_t *)w.cpuData + 528 * (size_t(row / 16) * (w.dims[1] / 256) + group);
            uint32_t params = tile[512 + row % 16];
            scale = half_to_float(params & 65535);
            offset = half_to_float(params >> 16);
            words = tile + row % 8 * 8 + row % 16 / 8;
        }
        int code(int j) const {
            int lane = draft ? j / 2 % 4 : j / 4 % 4;
            int shift = draft ? (j % 2) * 16 + (j / 8 % 2) * 8 + (j / 16 % 2) * 4
                              : (j % 4) * 8 + (j / 16 % 2) * 4;
            return (words[(j / 32) * 64 + lane * 2] >> shift) & 15;
        }
    };
}

inline void FractionalQ4EmbeddingCPU(const Data &ids, const Data &w, Data &out) {
    int k = w.dims[1];
    for (size_t i = 0; i < ids.Count(0); ++i) {
        int row = int(fractional::value(ids, i));
        AssertInFastLLM(row >= 0 && row < w.dims[0], "Invalid fractional_q4 token ID.");
        for (int c = 0; c < k; c += 256) {
            fractional::Group group(w, row, c / 256);
            for (int j = 0; j < 256; ++j)
                fractional::write(out, i * k + c + j, (group.code(j) + group.offset) * group.scale);
        }
    }
}

// Reference for symmetric dynamic token quantization. Keep the dot product
// signed, avoiding saturation of pairwise unsigned * signed 8-bit products.
inline void Int8PerChannelLinearCPU(const Data &in, const Data &w, const Data &bias, Data &out) {
    const int k = w.dims[1], n = w.dims[0];
    AssertInFastLLM(k > 0 && k <= 65536 && in.dims.back() == k &&
                    (bias.dims.empty() || (bias.dataType == FLOAT32 && bias.Count(0) == n)),
                    "Invalid INT8 per-channel projection.");
    out.Allocate(false);
    std::vector<int8_t> codes(k);
    for (size_t r = 0; r < in.Count(0) / k; ++r) {
        float peak = 0.f;
        for (int j = 0; j < k; ++j) peak = std::max(peak, std::abs(fractional::value(in, r * k + j)));
        const float inv = peak > 0 ? 127.f / peak : 0.f;
        const float sx = peak / 127.f;
        int sum = 0;
        for (int j = 0; j < k; ++j) {
            codes[j] = int8_t(std::nearbyint(fractional::value(in, r * k + j) * inv));
            sum += codes[j];
        }
        fractional::project(n, k, [&](int c) {
            const auto *row = w.cpuData + size_t(c) * (k + 8);
            int dot = 0;
            for (int j = 0; j < k; ++j) dot += int(codes[j]) * (int(row[j]) - 128);
            float meta[2];
            std::memcpy(meta, row + k, sizeof(meta));
            float value = (sx * meta[1]) * dot + (meta[0] + 128.f * meta[1]) * (sx * sum);
            if (!bias.dims.empty()) value += fractional::value(bias, c);
            fractional::write(out, r * n + c, value);
        });
    }
}

inline void FractionalQ4LinearCPU(const Data &in, const Data &w, const Data &bias, Data &out) {
    int k = w.dims[1], n = w.dims[0];
    out.Allocate(false);
    const bool draft = w.dataType == FRACTIONAL_Q4_BF16;
    std::vector<float> x(k), sums(k / 256);
    std::vector<int8_t> quantized(draft ? 0 : k);
    for (size_t i = 0; i < in.Count(0) / k; ++i) {
        for (int j = 0; j < k; ++j) x[j] = fractional::value(in, i * k + j);
        float scale = 1;
        if (!draft) {
            float peak = 0;
            for (float v : x) peak = std::max(peak, std::abs(v));
            scale = half_to_float(float_to_half(std::max(peak / 127.f, 0x1p-24f)));
            for (int j = 0; j < k; ++j)
                quantized[j] = int8_t(std::clamp(std::nearbyint(x[j] / scale), -127.f, 127.f));
        }
        // The affine correction depends on the activation group alone.
        for (int c = 0; c < k; c += 256) {
            float sum = 0;
            for (int j = 0; j < 256; ++j) sum += draft ? x[c + j] : float(quantized[c + j]);
            sums[c / 256] = sum;
        }
        fractional::project(n, k, [&](int r) {
            float result = 0;
            for (int c = 0; c < k; c += 256) {
                fractional::Group group(w, r, c / 256);
                float dot = 0;
                if (draft) {
                    for (int j = 0; j < 256; ++j) dot += x[c + j] * group.code(j);
                } else {
                    // W4A8 groups fit exactly in a signed 32-bit accumulator.
                    int acc = 0;
                    for (int j = 0; j < 256; j += 32) {
                        for (int lane = 0; lane < 4; ++lane) {
                            const uint32_t word = group.words[j / 32 * 64 + lane * 2];
                            for (int t = 0; t < 4; ++t) {
                                int p = c + j + lane * 4 + t;
                                acc += int(quantized[p]) * int((word >> (t * 8)) & 15);
                                acc += int(quantized[p + 16]) * int((word >> (t * 8 + 4)) & 15);
                            }
                        }
                    }
                    dot = float(acc);
                }
                result += (dot + group.offset * sums[c / 256]) * group.scale;
            }
            fractional::write(out, i * n + r, result * scale + (bias.dims.empty() ? 0 : fractional::value(bias, r)));
        });
    }
}
}
