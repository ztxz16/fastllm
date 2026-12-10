// Exercise expert changes within a persistent CTA, ragged groups and empty
// experts. Scale and input are constant within each 128-channel block so the
// block-FP8 reference needs no GPU GEMM or framework dependency.
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

using namespace fastllm;

namespace {
constexpr int hidden = 1024, intermediate = 512, experts = 48, top = 4;

float scale(int expert, int nBlock, int kBlock) {
    return 0.47f + 0.011f * ((7 * expert + 3 * nBlock + kBlock) % 29);
}

int source(int expert, int channel, int width) {
    return (channel + 128 * expert) % width;
}

float inputValue(int token, int channel) {
    return 0.25f + 0.013f * ((token * 5 + channel / 128) % 137);
}

float roundHalf(float value) {
    return __half2float(__float2half(value));
}

template <typename T>
bool matchesReference(const Data &output, const std::vector<float> &expected, double maxSquaredRelativeError) {
    std::vector<T> actual(expected.size());
    FastllmCudaCopyFromDeviceToHost(actual.data(), output.cudaData, actual.size() * sizeof(T));
    double err = 0, norm = 0;
    for (size_t j = 0; j < actual.size(); ++j) {
        double d = static_cast<float>(actual[j]) - expected[j];
        err += d * d;
        norm += double(expected[j]) * expected[j];
    }
    std::printf("grouped FP8 reference relative L2 %.7g\n", std::sqrt(err / std::max(1., norm)));
    return err <= norm * maxSquaredRelativeError;
}

std::unique_ptr<Data> makeWeight(int expert, int n, int k) {
    auto w = std::make_unique<Data>(FP8_E4M3, std::vector<int>{n, k});
    w->weightType = WeightType::LINEAR;
    w->blockM = w->blockK = 128;
    w->Allocate(false);
    std::memset(w->cpuData, 0, w->GetBytes());
    for (int c = 0; c < n; ++c)
        w->cpuData[size_t(c) * k + source(expert, c, k)] = 0x38; // E4M3 +1
    for (int nb = 0; nb < n / 128; ++nb)
        for (int kb = 0; kb < k / 128; ++kb)
            w->scales.push_back(scale(expert, nb, kb));
    w->ToDevice(CUDA, std::vector<int>{0});
    return w;
}

float expertValue(int e, int row, int c) {
    int mid = source(e, c, intermediate);
    auto projection = [&](int col) {
        int in = source(e, col, hidden);
        return roundHalf(inputValue(row, in) * scale(e, col / 128, in / 128));
    };
    float g = projection(mid);
    return g / (1.f + std::exp(-g)) * projection(mid + intermediate) * scale(e, c / 128, mid / 128);
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices || FastllmCudaRuntimeArch() != 120)
        return 77;
    ApplyDeviceMap({{"cuda", 1}}, 1, 1);
    std::vector<std::unique_ptr<Data>> storage;
    std::vector<Data *> weights(2 * (experts + 1), nullptr);
    for (int e = 0; e < experts; ++e) {
        storage.push_back(makeWeight(e, 2 * intermediate, hidden));
        weights[2 * e + 2] = storage.back().get();
        storage.push_back(makeWeight(e, hidden, intermediate));
        weights[2 * e + 3] = storage.back().get();
    }
    constexpr int rows = 1237;
    Data x(FLOAT32, {rows, hidden}), ids(INT32, {rows, top}), scores(FLOAT32, {rows, top}), scratch;
    // Same element capacity as the FP32 result, but only half its bytes.
    Data output(FLOAT16, {rows, hidden});
    output.dataDevice = CUDA;
    output.dataDeviceIds = {0};
    output.Allocate(false);
    for (Data *t : {&x, &ids, &scores})
        t->Allocate(false);
    std::vector<float> expected(rows * hidden, 0);
    for (int row = 0; row < rows; ++row) {
        for (int c = 0; c < hidden; ++c)
            reinterpret_cast<float *>(x.cpuData)[row * hidden + c] = inputValue(row, c);
        for (int j = 0; j < top; ++j) {
            int e = (row % 17 == 0 && j == 3) ? -1 : (row * 7 + j * 11) % (row % 5 ? experts - 3 : 17);
            if (row % 13 == 0 && j == 1)
                e = experts + 1;
            float score = 0.1f + 0.07f * j;
            reinterpret_cast<int *>(ids.cpuData)[row * top + j] = e;
            reinterpret_cast<float *>(scores.cpuData)[row * top + j] = score;
            if (e >= 0 && e < experts)
                for (int c = 0; c < hidden; ++c)
                    expected[row * hidden + c] += roundHalf(score * expertValue(e, row, c));
        }
    }
    for (Data *t : {&x, &ids, &scores})
        t->ToDevice(CUDA, std::vector<int>{0});
    Data unaligned(FLOAT32, x.dims);
    unaligned.FakeFrom(x, sizeof(float));
    if (RunCudaGroupedBlockFp8Moe(unaligned, ids, scores, scratch, output, weights.data(), weights.size()))
        return 1;
    auto run = [&] {
        return RunCudaGroupedBlockFp8Moe(x, ids, scores, scratch, output, weights.data(), weights.size());
    };
    auto check = [&] { return matchesReference<float>(output, expected, 1e-7); };
    if (!run()) {
        std::fprintf(stderr, "native block FP8 path was not selected\n");
        return 1;
    }
    if (!check())
        return 1;
    // A half-input prefill must fit the existing arena, including a ragged last chunk.
    Data hx(FLOAT16, {rows, hidden}), hout, unusedScratch;
    hx.Allocate(false);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < hidden; ++c)
            reinterpret_cast<half *>(hx.cpuData)[r * hidden + c] = __float2half(inputValue(r, c));
    hx.ToDevice(CUDA, std::vector<int>{0});
    auto runHalf = [&] {
        return RunCudaGroupedBlockFp8Moe(hx, ids, scores, unusedScratch, hout, weights.data(), weights.size());
    };
    {
        auto arena = std::make_shared<CudaWorkspace>(0, 2u << 20);
        PrefillWorkspaceScope scope(arena);
        void *occupied = AllocateCudaWorkspace(arena, arena->Capacity());
        if (!occupied || runHalf() || unusedScratch.cudaData) return 5;
        void *outputPtr = hout.cudaData;
        if (!TryFreeCudaWorkspace(occupied) || !runHalf() || hout.dataType != FLOAT16 ||
            hout.cudaData != outputPtr || unusedScratch.cudaData || arena->LiveBytes() != 0 ||
            !matchesReference<half>(hout, expected, 4e-6)) return 5;
    }
    void *graph = nullptr, *exec = nullptr;
    Data coldScratch;
    void *scratchPtr = scratch.cudaData, *outputPtr = output.cudaData;
    if (!FastllmCudaGraphPrepareCaptureDevice() || !FastllmCudaGraphBeginCapture())
        return 2;
    if (runHalf() || RunCudaGroupedBlockFp8Moe(x, ids, scores, coldScratch, output, weights.data(), weights.size()) ||
        coldScratch.cudaData || !run() || scratch.cudaData != scratchPtr || output.cudaData != outputPtr ||
        !FastllmCudaGraphEndCapture(&graph) || !FastllmCudaGraphInstantiate(graph, &exec))
        return 2;
    if (!FastllmCudaGraphLaunch(exec) || !check())
        return 3;
    FastllmCudaMemset0(scores.cudaData, scores.GetBytes());
    std::fill(expected.begin(), expected.end(), 0.f);
    if (!FastllmCudaGraphLaunch(exec) || !check())
        return 4;
    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);
    ReleaseCudaIndexedMoeWeights(weights.data());
    return 0;
}
