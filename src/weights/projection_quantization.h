#pragma once

#include "fastllm.h"
#include "utils.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace fastllm {

// The dense NVFP4 checkpoint keeps small matrices in block FP8.
inline DataType DenseProjectionType(DataType requested, int rows, int cols) {
    if (requested == NVFP4_BLOCK_16 && rows >= 128 && cols >= 128 &&
        cols % 16 == 0 && (int64_t)rows * cols >= (1 << 20)) return NVFP4_BLOCK_16;
    return FP8_E4M3;
}

// Midpoints round to the even E2M1 code, including 0.75, 1.75 and 3.5.
inline int ProjectionE2M1Magnitude(float x) {
    return (x > 0.25f) + (x >= 0.75f) + (x > 1.25f) + (x >= 1.75f) +
           (x > 2.5f) + (x >= 3.5f) + (x > 5.0f);
}

inline uint16_t ProjectionRouterHalf(uint16_t bf16) {
    // BF16 normal values within FP16 range are exactly representable. Round
    // subnormals to nearest-even, as in an offline IEEE FP16 checkpoint.
    unsigned exponent = (bf16 >> 7) & 255, fraction = bf16 & 127;
    uint16_t sign = bf16 & 0x8000;
    if (exponent > 142) return sign | (exponent == 255 && fraction ? 0x7e00 : 0x7c00);
    if (exponent >= 113) return sign | ((exponent - 112) << 10) | (fraction << 3);
    if (exponent < 102) return sign;
    unsigned significand = 128 + fraction;
    if (exponent >= 110) return sign | (significand << (exponent - 110));
    unsigned shift = 110 - exponent;
    return sign | ((significand + ((1u << (shift - 1)) - 1) + ((significand >> shift) & 1)) >> shift);
}

// The vision runner consumes FP16 matrices. In that case materialize the
// same quantized values directly in its working dtype, including for TP.
inline void LoadQuantizedProjection(Data &dst, DataType format, DataType sourceType,
                                    const uint16_t *source) {
    static const FP8E4M3ToFP32Manager fp8;
    static const FP16ToFP32Manager half;
    const bool materializeHalf = dst.dataType == FLOAT16;
    if (dst.dims.size() != 2 || dst.dims[0] <= 0 || dst.dims[1] <= 0 || !source ||
        (sourceType != BFLOAT16 && sourceType != FLOAT16) ||
        (format != FP8_E4M3 && format != NVFP4_BLOCK_16 && format != FLOAT16) ||
        (format == NVFP4_BLOCK_16 && dst.dims[1] % 16 != 0) ||
        (dst.dataType != format && !materializeHalf))
        throw std::invalid_argument("Invalid projection quantization: " + dst.name);
    const int rows = dst.dims[0], cols = dst.dims[1];
    const size_t count = (size_t)rows * cols;
    auto value = [&](uint16_t bits) {
        return sourceType == BFLOAT16 ? BFloat16BitsToFloat32(bits) : half.dict[bits];
    };
    auto finitePeak = [&](uint16_t bits) {
        if (bits >= (sourceType == BFLOAT16 ? 0x7f80 : 0x7c00))
            throw std::invalid_argument("Non-finite projection: " + dst.name);
        return value(bits);
    };
    dst.weightType = WeightType::AUTO;
    dst.Allocate(false);
    uint16_t *halfOutput = reinterpret_cast<uint16_t *>(dst.cpuData);
    if (format == FLOAT16) {
        if (sourceType == FLOAT16) {
            std::memcpy(halfOutput, source, count * sizeof(uint16_t));
        } else {
            for (size_t i = 0; i < count; ++i) halfOutput[i] = ProjectionRouterHalf(source[i]);
        }
        return;
    }
    if (format == FP8_E4M3) {
        const int scaleCols = (cols - 1) / 128 + 1;
        if (!materializeHalf) {
            dst.blockK = std::min(rows, 128);
            dst.blockM = std::min(cols, 128);
            dst.scales.resize((size_t)((rows - 1) / 128 + 1) * scaleCols);
        }
        for (int r = 0; r < rows; r += 128) {
            for (int c = 0; c < cols; c += 128) {
                const int endRow = std::min(rows, r + 128), endCol = std::min(cols, c + 128);
                uint16_t peak = 0;
                for (int i = r; i < endRow; ++i)
                    for (int j = c; j < endCol; ++j)
                        peak = std::max(peak, (uint16_t)(source[(size_t)i * cols + j] & 0x7fff));
                const float scale = peak ? finitePeak(peak) / 448.0f : 1.0f;
                if (!materializeHalf) dst.scales[(size_t)(r / 128) * scaleCols + c / 128] = scale;
                for (int i = r; i < endRow; ++i) {
                    for (int j = c; j < endCol; ++j) {
                        size_t index = (size_t)i * cols + j;
                        auto code = fp8.quantization(scale ? value(source[index]) / scale : 0.0f);
                        if (materializeHalf) halfOutput[index] = float_to_half(fp8.dict[code] * scale);
                        else dst.cpuData[index] = code;
                    }
                }
            }
        }
        return;
    }
    uint16_t peak = 0;
    for (size_t i = 0; i < count; ++i) peak = std::max(peak, (uint16_t)(source[i] & 0x7fff));
    const float global = peak ? finitePeak(peak) / (6 * 448) : 1.0f;
    // Match the reference's FP32 multiply by the reciprocal of this scalar.
    // Direct division can select the adjacent E4M3 scale at a midpoint.
    const float invRange = global ? static_cast<float>(1.0 / (6.0 * global)) : 0;
    if (!materializeHalf) {
        dst.blockK = 1;
        dst.blockM = 16;
        dst.scales = {global};
    }
    constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (size_t i = 0; i < count; i += 16) {
        float x[16], maxAbs = 0;
        for (int j = 0; j < 16; ++j) {
            x[j] = std::abs(value(source[i + j]));
            maxAbs = std::max(maxAbs, x[j]);
        }
        const float ideal = std::isfinite(invRange) ? maxAbs * invRange : maxAbs / (6 * global);
        float best = std::numeric_limits<float>::infinity(), bestScale = 0;
        uint8_t codes[16] = {};
        int previous = -1;
        for (float factor : {1.0f, .90f, 1.10f, .80f, 1.25f}) {
            int sc = fp8.quantization(ideal * factor);
            if (maxAbs && !sc) sc = 1;
            if (sc == previous) continue;
            previous = sc;
            float scale = fp8.dict[sc] * global;
            float reconstructed[8], squared[16];
            for (int k = 0; k < 8; ++k) reconstructed[k] = levels[k] * scale;
            uint8_t candidate[16];
            for (int j = 0; j < 16; ++j) {
                int q = ProjectionE2M1Magnitude(x[j] / (scale ? scale : 1.0f));
                candidate[j] = (uint8_t)(q | (source[i + j] > 0x8000 ? 8 : 0));
                const float diff = reconstructed[q] - x[j];
                squared[j] = diff * diff;
            }
            // Same FP32 reduction tree as the 16-lane reference. Preserving
            // its ties keeps the first candidate when errors are equal.
            for (int stride = 8; stride; stride /= 2)
                for (int j = 0; j < stride; ++j) squared[j] += squared[j + stride];
            const float error = squared[0];
            if (factor == 1.0f || error < best) {
                best = error;
                bestScale = scale;
                std::memcpy(codes, candidate, sizeof(codes));
            }
        }
        if (materializeHalf) {
            for (int j = 0; j < 16; ++j) {
                float magnitude = levels[codes[j] & 7] * bestScale;
                halfOutput[i + j] = float_to_half(codes[j] & 8 ? -magnitude : magnitude);
            }
        } else {
            uint8_t *block = dst.cpuData + i / 16 * 12;
            for (int j = 0; j < 8; ++j) block[j] = codes[2 * j] | (codes[2 * j + 1] << 4);
            std::memcpy(block + 8, &bestScale, sizeof(float));
        }
    }
}
} // namespace fastllm
