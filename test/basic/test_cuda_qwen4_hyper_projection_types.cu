#include "cuda_gguf_data_test.cuh"
#include <cstdlib>
#include <random>

static void Fill(Data &data, int seed, float scale = 1.f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> draw(-scale, scale);
    std::vector<float> values(data.Count(0));
    for (auto &v : values) v = draw(rng);
    if (data.dataType == FLOAT32) {
        Upload(data, values);
    } else {
        std::vector<half> halves(values.size());
        for (size_t i = 0; i < halves.size(); ++i) halves[i] = __float2half(values[i]);
        Upload(data, halves);
    }
}

static std::vector<float> ReadFloats(const Data &data) {
    std::vector<float> values(data.Count(0));
    if (data.dataType == FLOAT32) {
        Cuda(cudaMemcpy(values.data(), data.cudaData, data.GetBytes(), cudaMemcpyDeviceToHost));
    } else {
        const auto halves = Download(data, values.size());
        for (size_t i = 0; i < values.size(); ++i) values[i] = __half2float(halves[i]);
    }
    return values;
}

static void Compare(const Data &reference, const Data &actual, double tolerance) {
    const auto expected = ReadFloats(reference), values = ReadFloats(actual);
    Check(expected.size() == values.size(), "HC projection output shape mismatch");
    double sum = 0, error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        double ref = expected[i], diff = values[i] - ref;
        sum += ref * ref;
        error += diff * diff;
    }
    Check(std::sqrt(error / std::max(sum, 1e-30)) <= tolerance, "HC projection output mismatch");
}

// One row forces the shared-input cuBLAS fallback even on newer SMs.
static void HalfHyperProjectionOutput() {
    constexpr int width = 128, rank = 24, groups = 4;
    Data x(FLOAT16, {1, 1, width}), down(FLOAT16, {rank, width}), inject(FLOAT16, {groups, width});
    Data storage(FLOAT16, {2 * rank}), low, ref(FLOAT32, {1, 1, rank});
    Data gate(FLOAT32, {1, 1, groups}), refGate(FLOAT32, gate.dims);
    for (auto *d : {&x, &down, &inject, &storage, &ref, &gate, &refGate}) Allocate(*d);
    Fill(x, 41, .5f); Fill(down, 53, .25f); Fill(inject, 59, .25f);
    std::vector<half> sentinel(2 * rank, __float2half(-42.0f));
    Cuda(cudaMemcpy(storage.cudaData, sentinel.data(), storage.GetBytes(), cudaMemcpyHostToDevice));
    low.FakeFrom(storage, 0);
    low.Resize(ref.dims);
    Check(FastllmCudaQwen4HyperProject(x, down, inject, ref, refGate, groups), "FP32 HC output");
    Check(FastllmCudaQwen4HyperProject(x, down, inject, low, gate, groups), "FP16 HC output");
    Compare(ref, low, .002);
    Compare(refGate, gate, 0.0);
    const auto values = ReadFloats(storage);
    for (int i = rank; i < 2 * rank; ++i) Check(values[i] == -42.0f, "FP16 HC output overrun");
}
// Verify the small-row up projection reads the declared low-rank element type.
static void HalfHyperMixInput() {
#if defined(CUDA_NO_TENSOR_CORE) || defined(USE_ROCM)
    return;
#endif
    if (FastllmCudaRuntimeArch() < 75) return;
    constexpr int rows = 4, width = 512, rank = 64, groups = 4;
    Data x(FLOAT32, {1, rows, width}), up(FLOAT16, {width, rank});
    Data halfLow(FLOAT16, {1, rows, rank}), floatLow(FLOAT32, halfLow.dims);
    Data expected(FLOAT32, {1, rows, width / groups}), actual(FLOAT32, expected.dims);
    for (auto *d : {&x, &up, &halfLow, &floatLow, &expected, &actual}) Allocate(*d);
    Fill(x, 11); Fill(up, 17, .25f); Fill(halfLow, 47, .5f);
    const auto promoted = ReadFloats(halfLow);
    Cuda(cudaMemcpy(floatLow.cudaData, promoted.data(), floatLow.GetBytes(), cudaMemcpyHostToDevice));
    Check(FastllmCudaQwen4HyperMixProjected(x, floatLow, up, expected, groups), "FP32 HC mix input");
    Check(FastllmCudaQwen4HyperMixProjected(x, halfLow, up, actual, groups), "FP16 HC mix input");
    Compare(expected, actual, .0001);
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
static void SetProjectionEnv(const char *flag, int enabled) {
#ifdef _WIN32
    Check(_putenv_s(flag, enabled < 0 ? "" : (enabled ? "1" : "0")) == 0, "setting projection switch");
#else
    if (enabled < 0) Check(unsetenv(flag) == 0, "clearing projection switch");
    else Check(setenv(flag, enabled ? "1" : "0", 1) == 0, "setting projection switch");
#endif
}

template<class Run>
static void CheckExactSwitch(const char *flag, Run run, Data **outputs, int count) {
    std::vector<std::vector<unsigned char>> expected(count);
    for (int enabled : {0, 1, -1}) {
        SetProjectionEnv(flag, enabled);
        for (int i = 0; i < count; ++i)
            Cuda(cudaMemset(outputs[i]->cudaData, enabled ? 0xff : 0, outputs[i]->GetBytes()));
        Check(run(), flag);
        Cuda(cudaDeviceSynchronize());
        for (int i = 0; i < count; ++i) {
            std::vector<unsigned char> bytes(outputs[i]->GetBytes());
            Cuda(cudaMemcpy(bytes.data(), outputs[i]->cudaData, bytes.size(), cudaMemcpyDeviceToHost));
            if (!enabled) expected[i] = bytes;
            else Check(expected[i] == bytes, flag);
        }
    }
}

static void Sm89DecodeProjections(int rows) {
    constexpr int hidden = 2048;
    Data x(FLOAT16, {rows, hidden});
    Allocate(x);
    Fill(x, 37);
    for (const auto &widths : {std::vector<int>{8192, 4096, 32, 32}, std::vector<int>{8192, 512, 512}}) {
        Data weights[4], outputs[4];
        const Data *w[4];
        Data *out[4];
        for (int i = 0; i < int(widths.size()); ++i) {
            weights[i].dataType = outputs[i].dataType = FLOAT16;
            weights[i].Resize({widths[i], hidden});
            outputs[i].Resize({rows, widths[i]});
            Allocate(weights[i]);
            Allocate(outputs[i]);
            weights[i].isModelWeight = true;
            Fill(weights[i], 71 + i, .125f);
            w[i] = &weights[i];
            out[i] = &outputs[i];
        }
        CheckExactSwitch(rows == 8 ? "FASTLLM_CUDA_SM89_MULTI_WARP" : "FASTLLM_CUDA_SM89_MULTI_SPLIT",
            [&] { return FastllmCudaHalfMultiLinear(x, w, out, widths.size()); }, out, widths.size());
    }
}
#endif

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        Cuda(cudaSetDevice(0));
        HalfHyperProjectionOutput();
        HalfHyperMixInput();
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (FastllmCudaRuntimeArch() == 89) {
            Sm89DecodeProjections(8);
            Sm89DecodeProjections(32);
        }
#endif
        std::puts("Qwen4 HC projection types: PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
