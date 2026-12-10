#include "../../src/weights/projection_quantization.h"
#include <cstdio>

using namespace fastllm;

int main() {
    if (DenseProjectionType(NVFP4_BLOCK_16, 1024, 1024) != NVFP4_BLOCK_16 ||
        DenseProjectionType(NVFP4_BLOCK_16, 1024, 1023) != FP8_E4M3 ||
        DenseProjectionType(NVFP4_BLOCK_16, 1024, 1025) != FP8_E4M3 ||
        DenseProjectionType(NVFP4_BLOCK_16, 64, 16384) != FP8_E4M3 ||
        DenseProjectionType(FP8_E4M3, 1024, 1024) != FP8_E4M3) return 1;

    for (DataType source : {BFLOAT16, FLOAT16}) {
        auto encode = [source](float v) {
            return source == BFLOAT16 ? Float32ToBFloat16RNEBits(v) : float_to_half(v);
        };
        Data fp8(FP8_E4M3, {129, 130});
        std::vector<uint16_t> input(129 * 130);
        input.front() = encode(448.0f);
        input[130] = encode(1.0625f);  // Tie between E4M3 1 and 1.125.
        input.back() = encode(-224.0f);
        LoadQuantizedProjection(fp8, FP8_E4M3, source, input.data());
        if (fp8.blockK != 128 || fp8.blockM != 128 || fp8.scales != std::vector<float>({1,1,1,.5f}) ||
            fp8.cpuData[0] != 126 || fp8.cpuData[130] != 56 || fp8.cpuData[input.size()-1] != 254) return 2;

        // Golden bytes from the offline E2M1 conversion. The first group's
        // ideal scale sits on an E4M3 rounding boundary.
        const float values[] = {.00110626220703125f, -.0004177093505859375f, -.0076904296875f,
            .042724609375f, -.01080322265625f, .04150390625f, -.005401611328125f, .030517578125f,
            -.02392578125f, -.0007781982421875f, -.01611328125f, .0208740234375f, -.0137939453125f,
            .0177001953125f, .01092529296875f, .01177978515625f};
        std::vector<uint16_t> raw(32);
        for (int j = 0; j < 16; ++j) raw[j] = encode(values[j]);
        raw[16] = encode(.3828125f);
        Data fp4(NVFP4_BLOCK_16, {2,16});
        LoadQuantizedProjection(fp4, NVFP4_BLOCK_16, source, raw.data());
        const uint8_t expected[] = {128,122,123,105,141,92,76,51};
        float scale;
        std::memcpy(&scale, fp4.cpuData + 8, sizeof(scale));
        if (std::memcmp(fp4.cpuData, expected, 8) || scale != 52 * (.3828125f / 2688)) return 3;
        Data vision(FLOAT16, {2,16});
        LoadQuantizedProjection(vision, NVFP4_BLOCK_16, source, raw.data());
        if (reinterpret_cast<uint16_t *>(vision.cpuData)[3] != float_to_half(6 * scale)) return 4;

        raw.front() = source == FLOAT16 ? 0x7c00 : 0x7f80;
        for (DataType format : {FP8_E4M3, NVFP4_BLOCK_16}) {
            Data invalid(format, {2, 16});
            invalid.name = "invalid.weight";
            try {
                LoadQuantizedProjection(invalid, format, source, raw.data());
                return 6;
            } catch (const std::invalid_argument &error) {
                if (std::string(error.what()).find(invalid.name) == std::string::npos) return 6;
            }
        }
    }
    // Subnormal half ties round to even, with the sign retained on zero.
    if (ProjectionRouterHalf(0x3300) != 0 || ProjectionRouterHalf(0xb300) != 0x8000 ||
        ProjectionRouterHalf(0x33c0) != 2 || ProjectionRouterHalf(0x3f80) != 0x3c00) return 5;
    std::puts("Projection quantization passed.");
    return 0;
}
