#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-fp8-fused.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <vector>

using namespace fastllm;

// This test and the portable FP8 kernels use the same CUDA target architectures.
static __global__ void ProjectionTestImage() {}

static int checkProjection(int inner, int columns, std::initializer_list<int> rowCounts,
                           bool testMarlin, int arch, bool expectFused = true) {
    const std::vector<int> devices{0};
    const int scaleBlocks = inner / 128;
    Data weight(FP8_E4M3, {columns, inner});
    weight.blockM = weight.blockK = 128;
    weight.scales.assign(size_t(columns / 128) * scaleBlocks, 1.f);
    for (int block = 0; block < columns / 128; ++block) {
        weight.scales[block * scaleBlocks] = block % 2 ? 2.f : 1.f;
        weight.scales[block * scaleBlocks + 1] = block % 2 ? 0.25f : 0.5f;
    }
    weight.Allocate();
    std::fill_n(weight.cpuData, size_t(columns) * inner, 0);
    for (int c = 0; c < columns; ++c) {
        auto *w = weight.cpuData + size_t(c) * inner;
        w[0] = w[1] = 0x38; // E4M3 1
        w[128 + c % 128] = (c & 1) ? 0xb8 : 0x38;
    }
    weight.ToDevice(CUDA, devices);
    for (int layout = 0; layout <= int(testMarlin); ++layout) {
        if (layout && !FastllmCudaPrepareFp8MarlinLayout(weight)) {
            // Other architectures may reserve this layout for their native backend.
            if (arch == 75) return 1;
            break;
        }
        for (int rows : rowCounts) {
            std::vector<float> x(size_t(rows) * inner, 0.f);
            for (int r = 0; r < rows; ++r) {
                auto *v = x.data() + size_t(r) * inner;
                // Later tiles mix ordinary values with outliers that must retain
                // their original FP32 value during the dot product.
                switch (r % 4) {
                    case 0: v[0] = 1.0001220703125f; v[1] = -1.f; break;
                    case 1: v[0] = 1.f; v[2] = r < 8 ? 42.f : 1.e20f; break;
                    case 2:
                        if (r < 8) { v[0] = 1.00048816204071044921875f; v[1] = -1.f; }
                        else v[0] = 1.e-36f;
                        break;
                    default:
                        // hi is finite but the scaled first residual overflows half.
                        if (r >= 8) v[0] = 32783.99609375f;
                        for (int i = 128; i < 256; ++i) v[i] = std::ldexp(float(i + 3 * r), -12);
                }
            }
            Data input(FLOAT32, {rows, inner}, x), out(FLOAT32, {rows, columns}), noBias;
            input.ToDevice(CUDA, devices);
            out.ToDevice(CUDA, devices, false);
            out.Allocate(false);
            if (rows == 3) {
                Data aliasedBias(FLOAT32, {columns});
                aliasedBias.FakeFrom(out, 0);
                if (TryFastllmCudaBlockFp8FloatLinear(input, weight, aliasedBias, out)) {
                    std::fprintf(stderr, "FP8 linear accepted overlapping bias and output\n");
                    return 1;
                }
            }
            const bool fused = TryFastllmCudaBlockFp8FloatLinear(input, weight, noBias, out);
            if (!expectFused) return fused ? 1 : 0;
            if (!fused) return 1;
            out.ToDevice(CPU);
            const auto *actual = reinterpret_cast<const float *>(out.cpuData);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < columns; ++c) {
                    const auto *v = x.data() + size_t(r) * inner;
                    const float expected = (v[0] + v[1]) * weight.scales[scaleBlocks * (c / 128)] +
                        v[128 + c % 128] * ((c & 1) ? -1.f : 1.f) * weight.scales[scaleBlocks * (c / 128) + 1];
                    if (actual[size_t(r) * columns + c] != expected) {
                        std::fprintf(stderr, "layout=%d rows=%d at (%d,%d): %.9g != %.9g\n",
                                     layout, rows, r, c, actual[size_t(r) * columns + c], expected);
                        return 1;
                    }
                }
            }
        }
        std::printf("PASS FP32 activation, %s weights [%d, %d]\n", layout ? "Marlin" : "row-major", columns, inner);
    }
    return 0;
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 77;
    const int arch = prop.major * 10 + prop.minor;
    if (arch < 75) return 77;
    FastllmCudaSetDevice(0);
    cudaFuncAttributes image{};
    if (cudaFuncGetAttributes(&image, ProjectionTestImage) != cudaSuccess) return 1;
    if (image.ptxVersion < 75) return checkProjection(256, 256, {1}, false, arch, false);
    if (checkProjection(256, 256, {1, 3, 8, 17, 64}, true, arch)) return 1;
    // The SM75 vocabulary projection decodes the weights once for two eight-row tiles.
    if (arch == 75) return checkProjection(2048, 32768, {16, 32}, false, arch);
    return 0;
}
