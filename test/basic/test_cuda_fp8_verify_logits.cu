#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fastllm;

static void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T> static void Upload(Data &tensor, const std::vector<T> &values) {
    tensor.dataDevice = DataDevice::CUDA;
    tensor.dataDeviceIds = {0};
    tensor.Allocate(false);
    Check(cudaMemcpy(tensor.cudaData, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaDeviceProp device{};
    Check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 12 || device.minor != 0) return 77;
    constexpr int rows = 260, channels = 32768, k = 128;
    Data input(FLOAT16, {rows, k}), weight(FP8_E4M3, {channels, k}), logits(FLOAT32), bias;
    weight.blockK = 1;
    weight.blockM = k;
    weight.scales.resize(channels);
    std::vector<half> x(rows * k);
    std::vector<__nv_fp8_e4m3> w(channels * k);
    std::mt19937 rng(712);
    std::normal_distribution<float> normal;
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < k; ++col)
            x[row * k + col] = __float2half(row == 0 ? 0.f : std::ldexp(normal(rng), row % 9 - 4));
    for (int channel = 0; channel < channels; ++channel) {
        weight.scales[channel] = (1 + channel % 23) / 128.f;
        for (int col = 0; col < k; ++col)
            w[channel * k + col] = __nv_fp8_e4m3(normal(rng));
    }
    Upload(input, x);
    Upload(weight, w);
    struct VerifyCase { int rows; bool single; double maxError; };
    for (auto [verifyRows, single, maxError] : {VerifyCase{24, false, .04}, VerifyCase{32, false, .04},
                                               VerifyCase{40, false, .04}, VerifyCase{64, false, .04},
                                               VerifyCase{256, false, .04}, VerifyCase{rows, false, .04},
                                               VerifyCase{257, false, .002}, VerifyCase{257, true, .04}}) {
        input.Resize({verifyRows, k});
        if (single) setenv("FASTLLM_CUDA_NATIVE_FP8_PREFILL", "1", 1);
        else unsetenv("FASTLLM_CUDA_NATIVE_FP8_PREFILL");
        if (verifyRows < 256 && !FastllmCudaNativeFp8GraphScratchBytes(weight, verifyRows)) continue;
        if (!FastllmCudaTryFp8VerifyLogits(input, weight, bias, logits)) return 1;
        std::vector<float> y(size_t(verifyRows) * channels);
        Check(cudaDeviceSynchronize());
        Check(cudaMemcpy(y.data(), logits.cudaData, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double error = 0, signal = 0;
        for (int row = 0; row < verifyRows; ++row) {
            for (int col = 0; col < channels; col += 257) {
                double sum = 0;
                for (int j = 0; j < k; ++j)
                    sum += __half2float(x[row * k + j]) * float(w[col * k + j]);
                sum *= weight.scales[col];
                const float got = y[size_t(row) * channels + col];
                if (got != __half2float(__float2half(got)) || (!row && got != 0)) return 2;
                error += (got - sum) * (got - sum);
                signal += sum * sum;
            }
        }
        const double relative = std::sqrt(error / signal);
        std::printf("verify rows=%d %s relative L2 %.6f\n", verifyRows, single ? "explicit" : "auto", relative);
        if (!(relative < maxError)) return 3;
    }
    setenv("FASTLLM_CUDA_NATIVE_FP8_PREFILL", "0", 1);
    if (FastllmCudaTryFp8VerifyLogits(input, weight, bias, logits)) return 4;
    unsetenv("FASTLLM_CUDA_NATIVE_FP8_PREFILL");

    Data draftInput(BFLOAT16, {rows, k}), scores(FLOAT16);
    std::vector<__nv_bfloat16> draft(x.size());
    for (size_t i = 0; i < x.size(); ++i) draft[i] = __float2bfloat16(__half2float(x[i]));
    Upload(draftInput, draft);
    for (int draftRows : {112, 257, rows}) {
        if (draftRows < 256 && !FastllmCudaNativeFp8GraphScratchBytes(weight, draftRows)) continue;
        draftInput.Resize({draftRows, k});
        if (!FastllmCudaTryFp8DraftScores(draftInput, weight, bias, scores)) return 5;
        std::vector<half> result(size_t(draftRows) * channels);
        Check(cudaDeviceSynchronize());
        Check(cudaMemcpy(result.data(), scores.cudaData, result.size() * sizeof(half), cudaMemcpyDeviceToHost));
        Data packet, fromPacket;
        if (FastllmCudaTryPackFp8DraftInput(draftInput, weight, packet)) {
            if (!FastllmCudaTryFp8DraftScoresFromPacket(packet, draftInput.dims, weight, bias, fromPacket)) return 8;
            std::vector<half> shared(result.size());
            Check(cudaMemcpy(shared.data(), fromPacket.cudaData, shared.size() * sizeof(half), cudaMemcpyDeviceToHost));
            if (std::memcmp(result.data(), shared.data(), result.size() * sizeof(half))) return 9;
            if (FastllmCudaTryFp8DraftScoresFromPacket(packet, {draftRows - 1, k}, weight, bias, fromPacket)) return 10;
        } else if (draftRows < 256) {
            return 11; // This row count can only reach the scaled FP8 draft path.
        }
        double error = 0, signal = 0;
        for (int row = 0; row < draftRows; ++row) {
            for (int col = 0; col < channels; col += 257) {
                double ref = 0;
                for (int j = 0; j < k; ++j) ref += __bfloat162float(draft[row * k + j]) * float(w[col * k + j]);
                ref *= weight.scales[col];
                const float got = __half2float(result[size_t(row) * channels + col]);
                if (!std::isfinite(got) || (!row && got != 0)) return 6;
                error += (ref - got) * (ref - got);
                signal += ref * ref;
            }
        }
        const double relative = std::sqrt(error / signal);
        std::printf("draft rows=%d relative L2 %.6f\n", draftRows, relative);
        if (!(relative < .04)) return 7;
    }
    return 0;
}
