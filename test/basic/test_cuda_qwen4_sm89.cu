// Check tiled HC prefill and fused combine-RMSNorm against their reference paths.
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-cuda.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm;
using Bytes = std::vector<unsigned char>;

static void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void Cuda(cudaError_t status) {
    Check(status == cudaSuccess, cudaGetErrorString(status));
}
static void Init(Data &d, int seed = 0, bool exactProducts = false) {
    d.ToDevice(CUDA, {0}, false);
    d.Allocate(false);
    if (!seed) return;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    if (d.dataType == FLOAT32) {
        std::vector<float> values(d.Count(0));
        for (auto &v : values) v = dist(rng);
        Cuda(cudaMemcpy(d.cudaData, values.data(), d.GetBytes(), cudaMemcpyHostToDevice));
    } else {
        Check(d.dataType == FLOAT16, "unexpected dtype");
        std::vector<half> values(d.Count(0));
        if (exactProducts) {
            std::uniform_int_distribution<int> sign(-1, 1);
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = __float2half(i % 4 == 0 ? sign(rng) * .25f : 0.f);
        } else {
            for (auto &v : values) v = __float2half(dist(rng));
        }
        Cuda(cudaMemcpy(d.cudaData, values.data(), d.GetBytes(), cudaMemcpyHostToDevice));
    }
}

static void Append(Bytes &out, const Data &d) {
    const size_t at = out.size();
    out.resize(at + d.GetBytes());
    Cuda(cudaMemcpy(out.data() + at, d.cudaData, d.GetBytes(), cudaMemcpyDeviceToHost));
}

static void HyperPrefillTiles() {
    constexpr int rows = 2048, width = 8192, rank = 256, groups = 4;
    Data residual(FLOAT32, {1, rows, width}), projection(FLOAT16, residual.dims);
    Data scales(FLOAT32, {rows, groups}), weight(FLOAT32, {width});
    Data down(FLOAT16, {rank, width}), up(FLOAT16, {width, rank}), inject(FLOAT16, {groups, width});
    int seed = 1;
    // Changing M can change the down GEMM's split-K reduction. Bound it to
    // 2048 products of 0 or +/-1/16 so even a half partial sum is exact.
    // This isolates the up projection and mix, both with dense random inputs.
    for (auto *d : {&residual, &scales, &weight, &up}) Init(*d, seed++);
    for (auto *d : {&projection, &down, &inject}) Init(*d, seed++, true);
    down.isModelWeight = up.isModelWeight = inject.isModelWeight = true;
    for (DataType type : {FLOAT16, FLOAT32}) {
        auto run = [&](int first, int count, Bytes &outputs, Bytes &gates) {
            Data part, projected, scale, mixed, injection;
            auto view = [&](Data &dst, Data &src, int cols) {
                dst.FakeFrom(src, size_t(first) * cols * src.unitSize);
                dst.Resize({1, count, cols});
            };
            view(part, residual, width);
            view(projected, projection, width);
            scale.FakeFrom(scales, size_t(first) * groups * scales.unitSize);
            scale.Resize({count, groups});
            Check(qwen4::TryFactoredHyperMix(part, projected, scale, weight, down, inject, up,
                                              groups, mixed, injection, type), "factored HC projections");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Append(outputs, mixed);
            Append(gates, injection);
        };
        Bytes expected, expectedGate, actual, actualGate;
        run(0, rows / 2, expected, expectedGate);
        run(rows / 2, rows / 2, expected, expectedGate);
        run(0, rows, actual, actualGate);
        Check(actualGate == expectedGate, "HC injection mismatch");
        Check(actual == expected, "tiled HC output mismatch");
    }
}

// One full tile and one tail row. Exercise the real fused operator, including
// in-place residuals, four split-K partials and the large-logit gate fallback.
static void FusedHyperPrefillTail() {
    constexpr int rows = 1025, groups = 4, width = 2048, full = groups * width, rank = 256;
    Data x(FLOAT32, {1, rows, full}), block(FLOAT16, {1, rows, width});
    Data norm(FLOAT32, {full}), previous(FLOAT32, {rows, groups}), mixed(FLOAT16, block.dims);
    Data down(FLOAT16, {rank, full}), up(FLOAT16, {full, rank});
    Data inject(FLOAT16, {groups, full}), injection(FLOAT32, previous.dims);
    for (auto *d : {&x, &block, &norm, &previous, &mixed, &down, &up, &inject, &injection}) Init(*d);
    auto put = [](Data &dst, const auto &v) {
        Cuda(cudaMemcpy(dst.cudaData, v.data(), dst.GetBytes(), cudaMemcpyHostToDevice));
    };
    std::vector<float> residual(x.Count(0), 1.f);
    for (int i = 0; i < full; ++i) residual[(rows - 1) * full + i] = -3.f;
    put(x, residual);
    put(block, std::vector<half>(block.Count(0), __float2half(1.f)));
    put(previous, std::vector<float>(previous.Count(0), 1.f));
    put(norm, std::vector<float>(full, 1.f));
    put(down, std::vector<half>(down.Count(0), __float2half(4.f / full)));
    Cuda(cudaMemset(inject.cudaData, 0, inject.GetBytes()));
    std::vector<half> weights(up.Count(0), __float2half(0.f));
    for (int i = 0; i < full; ++i)
        weights[i * rank + i % rank] = __float2half(i % 2 ? -128.f : 128.f);
    put(up, weights);

    Check(qwen4::TryFusedHyperPrefill(x, &block, &previous, norm, down, up, &inject,
                                       groups, 0.f, x, mixed, &injection), "SM89 fused HC dispatch");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<half> out(mixed.Count(0));
    std::vector<float> gates(injection.Count(0));
    Cuda(cudaMemcpy(out.data(), mixed.cudaData, mixed.GetBytes(), cudaMemcpyDeviceToHost));
    Cuda(cudaMemcpy(gates.data(), injection.cudaData, injection.GetBytes(), cudaMemcpyDeviceToHost));
    Cuda(cudaMemcpy(residual.data(), x.cudaData, x.GetBytes(), cudaMemcpyDeviceToHost));
    for (float g : gates) Check(g == 1.f, "HC zero injection");
    for (int r = 0; r < rows; ++r) {
        const float sign = r + 1 == rows ? -1.f : 1.f;
        for (int i = 0; i < full; ++i)
            Check(residual[r * full + i] == 2.f * sign, "HC residual updated twice");
        for (int i = 0; i < width; ++i) {
            const float expected = (i % 2 == (sign < 0.f)) ? sign : 0.f;
            Check(std::fabs(__half2float(out[r * width + i]) - expected) < .001f,
                  "HC mixed activation mismatch");
        }
    }
}

static void CombineRMSNormUnrollExact() {
    // Verify the compile-time register-tile unroll matches the unfused
    // HyperCombine + GroupedRMSNorm sequence byte for byte on FP32 residual.
    constexpr int groups = 4, width = 2048, channels = groups * width;
    for (DataType blockType : {FLOAT32, FLOAT16}) {
        for (int rows : {1, 8, 32}) {
            Data input(FLOAT32, {1, rows, channels}), block(blockType, {1, rows, width});
            Data weight(FLOAT32, {channels}), gates(FLOAT16, {1, rows, groups});
            Init(input, 11 + rows); Init(block, 23 + rows); Init(weight, 37); Init(gates, 41);

            Data fusedRes(FLOAT32, input.dims), fusedNorm(FLOAT32, input.dims), fusedProj(FLOAT16, input.dims);
            Init(fusedRes); Init(fusedNorm); Init(fusedProj);
            Check(FastllmCudaQwen4HyperCombineRMSNorm(input, block, gates, weight, fusedRes,
                fusedNorm, 1.e-6f, groups, &fusedProj), "fused combine+rmsnorm");

            Data refRes(FLOAT32, input.dims), refNorm(FLOAT32, input.dims);
            Init(refRes); Init(refNorm);
            Check(FastllmCudaQwen4HyperCombine(input, block, gates, refRes, groups), "ref combine");
            Check(FastllmCudaQwen4GroupedRMSNorm(refRes, weight, refNorm, 1.e-6f, groups), "ref rmsnorm");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));

            Bytes aRes, bRes, aNorm, bNorm;
            Append(aRes, fusedRes); Append(bRes, refRes);
            Append(aNorm, fusedNorm); Append(bNorm, refNorm);
            Check(aRes == bRes, "HC combine residual mismatch");
            Check(aNorm == bNorm, "HC combine rmsnorm mismatch");
        }
    }
}

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
        FastllmCudaSetDevice(0);
        if (FastllmCudaRuntimeArch() != 89) return 77;
        HyperPrefillTiles();
        if (qwen4::DecodeFusion::Current().hasLocalKernels()) {
            FusedHyperPrefillTail();
        } else {
            puts("SKIP fused HC tail without native SM89 fusion support");
        }
        CombineRMSNormUnrollExact();
        puts("PASS SM89 HC projection and RMSNorm checks");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
