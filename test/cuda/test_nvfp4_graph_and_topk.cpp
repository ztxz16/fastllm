#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "fastllm.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using fastllm::Data;
using fastllm::DataDevice;
using fastllm::DataType;

static void check(cudaError_t state) {
    if (state != cudaSuccess) throw std::runtime_error(cudaGetErrorString(state));
}

static void require(bool passed, const char *message) {
    if (!passed) throw std::runtime_error(message);
}

static Data DeviceMatrix(DataType type, int rows, int cols) {
    Data d(type, {rows, cols});
    d.ToDevice(DataDevice::CUDA, {0}, false);
    d.Allocate(false);
    return d;
}

static Data RandomMatrix(DataType type, int rows, int cols, uint32_t seed) {
    Data d = DeviceMatrix(type, rows, cols);
    std::vector<float> values(size_t(rows) * cols);
    for (float &v : values) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 16) - 32768) / 65536.f;
    }
    if (type == DataType::FLOAT32) {
        check(cudaMemcpy(d.cudaData, values.data(), d.GetBytes(), cudaMemcpyHostToDevice));
    } else {
        std::vector<half> halves(values.size());
        std::transform(values.begin(), values.end(), halves.begin(), [](float v) { return __float2half_rn(v); });
        check(cudaMemcpy(d.cudaData, halves.data(), d.GetBytes(), cudaMemcpyHostToDevice));
    }
    return d;
}

static Data MakeNvfp4Weight(int k, int m, uint32_t seed) {
    Data fp16 = RandomMatrix(DataType::FLOAT16, k, m, seed);
    Data q;
    require(FastllmCudaQuantizeLinearWeightNVFP4Block16(fp16, q), "NVFP4 quantization failed");
    q.weightType = fastllm::WeightType::LINEAR;
    q.isModelWeight = true;
    return q;
}

template<typename T>
static std::vector<T> CopyToHost(const Data &d) {
    std::vector<T> out(d.Count(0));
    check(cudaMemcpy(out.data(), d.cudaData, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

static void TestMarlinParallelWorkspace(int rows, int cols, bool expectParallel) {
    constexpr int inner = 2048;
    Data w1 = MakeNvfp4Weight(cols, inner, 11), w2 = MakeNvfp4Weight(cols, inner, 29);
    Data emptyBias;
    auto project = [&](Data &x, Data &w, Data &out) {
        require(FastllmCudaTryMarlinHalfMatMulFloatNVFP4Block16(
            x, w, emptyBias, out, x.dims[0], inner, cols), "Marlin projection failed");
    };
    Data warm = RandomMatrix(DataType::FLOAT16, 1, inner, 3);
    Data warmOut = DeviceMatrix(DataType::FLOAT16, 1, cols);
    const bool previousSync = FastllmCudaGetNcclForceSync();
    FastllmCudaSetNcclForceSync(true);
    project(warm, w1, warmOut);
    project(warm, w2, warmOut);
    FastllmCudaSetNcclForceSync(previousSync);
    Data x = RandomMatrix(DataType::FLOAT16, rows, inner, 101);
    Data a = DeviceMatrix(DataType::FLOAT16, rows, cols), b = DeviceMatrix(DataType::FLOAT16, rows, cols);
    project(x, w1, a);
    project(x, w2, b);
    check(cudaStreamSynchronize(cudaStreamPerThread));
    auto refA = CopyToHost<uint16_t>(a), refB = CopyToHost<uint16_t>(b);
    for (const auto *ref : {&refA, &refB}) {
        for (uint16_t bits : *ref) require((bits & 0x7c00) != 0x7c00, "nonfinite eager Marlin result");
    }

    require(FastllmCudaGraphPrepareCaptureDevice(), "prepare capture device failed");
    require(FastllmCudaGraphMemoryPoolBegin(), "graph pool begin failed");
    require(FastllmCudaGraphBeginCapture(), "begin capture failed");
    const bool prevMarkers = FastllmCudaGraphSetParallelMarkersEnabled(true);
    const int region = FastllmCudaGraphBeginIndependentRegion();
    require(region != 0, "expected active independent region");
    project(x, w1, a);
    FastllmCudaGraphMarkParallelFirstDone(region);
    FastllmCudaGraphMarkParallelSecondBegin(region);
    project(x, w2, b);
    FastllmCudaGraphMarkParallelJoin(region);
    FastllmCudaGraphSetParallelMarkersEnabled(prevMarkers);
    void *graph = nullptr, *exec = nullptr;
    std::vector<void*> reserved;
    require(FastllmCudaGraphEndCapture(&graph) && graph, "end capture failed");
    require(FastllmCudaGraphMemoryPoolEnd(reserved), "graph pool end failed");
    require(FastllmCudaGraphOptimizeParallelRegions(graph) == int(expectParallel), "unexpected Marlin branch overlap");
    require(FastllmCudaGraphInstantiate(graph, &exec) && exec, "instantiate failed");
    for (int iter = 0; iter < 16; ++iter) {
        check(cudaMemsetAsync(a.cudaData, 0, a.GetBytes(), cudaStreamPerThread));
        check(cudaMemsetAsync(b.cudaData, 0, b.GetBytes(), cudaStreamPerThread));
        require(FastllmCudaGraphLaunch(exec), "graph replay failed");
        check(cudaStreamSynchronize(cudaStreamPerThread));
        require(CopyToHost<uint16_t>(a) == refA && CopyToHost<uint16_t>(b) == refB, "Marlin replay mismatch");
    }
    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);
    FastllmCudaGraphMemoryPoolRelease(reserved);
}

static void TestFloatNvfp4GraphBatch32() {
    // k=24576, m=2048 -> full FP16 dequant is 96 MiB > 32 MiB bounded panel.
    const int n = 32, m = 2048, k = 24576;
    Data w = MakeNvfp4Weight(k, m, 73);
    Data x = RandomMatrix(DataType::FLOAT32, n, m, 211);
    Data emptyBias;

    // Reference via two n=16 GEMV calls (direct FP32 reduction).
    Data ref = DeviceMatrix(DataType::FLOAT32, n, k);
    for (int off = 0; off < n; off += 16) {
        Data xPart, yPart;
        xPart.FakeFrom(x, size_t(off) * m * sizeof(float)); xPart.Resize({16, m});
        yPart.FakeFrom(ref, size_t(off) * k * sizeof(float)); yPart.Resize({16, k});
        require(FastllmCudaMatMulFloatNVFP4Block16(xPart, w, emptyBias, yPart, 16, m, k), "gemv ref failed");
    }
    check(cudaStreamSynchronize(cudaStreamPerThread));
    auto hRef = CopyToHost<float>(ref);

    // Warmup with allocation recording + graph preparation, then capture & replay at n=32.
    Data out = DeviceMatrix(DataType::FLOAT32, n, k);
    std::vector<size_t> requests;
    {
        FastllmCudaAllocationRecorder recorder(&requests);
        FastllmCudaGraphPreparation prep;
        require(FastllmCudaMatMulFloatNVFP4Block16(x, w, emptyBias, out, n, m, k), "warmup n=32 failed");
    }
    check(cudaStreamSynchronize(cudaStreamPerThread));
    require(FastllmCudaGraphPrepareCaptureDevice(), "prepare capture device failed");
    require(FastllmCudaReserveGraphWorkspace(requests), "reserve graph workspace failed");
    require(FastllmCudaGraphMemoryPoolBegin(), "pool begin failed");
    require(FastllmCudaGraphBeginCapture(), "capture begin failed");
    require(FastllmCudaMatMulFloatNVFP4Block16(x, w, emptyBias, out, n, m, k), "capture n=32 failed");
    void *graph = nullptr, *exec = nullptr;
    require(FastllmCudaGraphEndCapture(&graph) && graph != nullptr, "capture end failed");
    std::vector<void*> reserved;
    require(FastllmCudaGraphMemoryPoolEnd(reserved), "pool end failed");
    require(FastllmCudaGraphInstantiate(graph, &exec) && exec != nullptr, "instantiate failed");
    check(cudaMemsetAsync(out.cudaData, 0, out.GetBytes(), cudaStreamPerThread));
    require(FastllmCudaGraphLaunch(exec), "launch n=32 failed");
    check(cudaStreamSynchronize(cudaStreamPerThread));
    auto hOut = CopyToHost<float>(out);

    float maxDiff = 0.0f;
    for (size_t i = 0; i < hOut.size(); ++i) {
        require(std::isfinite(hOut[i]), "nonfinite n=32 output");
        maxDiff = std::max(maxDiff, std::fabs(hOut[i] - hRef[i]));
    }
    require(maxDiff < 0.05f, "n=32 bounded-panel FP32 output drifted from GEMV reference");

    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);
    FastllmCudaGraphMemoryPoolRelease(reserved);
    std::cout << "PASS: Float NVFP4 n=32 bounded-panel graph capture (maxDiff=" << maxDiff << ")\n";
}

static void TestTopKSelectInputFast16TiesAndNaNs() {
    const int batch = 24, vocab = 124160, cap = FastllmCudaLogitsTopKCapacity;
    std::vector<float> hLogits(size_t(batch) * vocab);
    for (int r = 0; r < batch; ++r) {
        float *row = hLogits.data() + size_t(r) * vocab;
        if (r < 8) {
            for (int c = 0; c < vocab; ++c) row[c] = -10.0f + float(c % 1000) * 0.001f;
            for (int k = 0; k < cap; ++k) row[10000 + k * 13] = 20.0f - float(k) * 0.05f;
        } else if (r < 16) {
            for (int c = 0; c < vocab; ++c) row[c] = std::numeric_limits<float>::quiet_NaN();
        } else {
            for (int c = 0; c < vocab; ++c) row[c] = 1.0f;
        }
    }
    float *dLogits = nullptr;
    FastllmCudaTopKCandidate *dOut = nullptr;
    void *dWs = nullptr;
    const size_t wsBytes = FastllmCudaLogitsTopKWorkspaceBytes(batch, vocab);
    check(cudaMalloc(&dLogits, hLogits.size() * sizeof(float)));
    check(cudaMalloc(&dOut, size_t(batch) * cap * sizeof(FastllmCudaTopKCandidate)));
    check(cudaMalloc(&dWs, wsBytes));
    check(cudaMemcpy(dLogits, hLogits.data(), hLogits.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<FastllmCudaTopKRow> rows(batch);
    const float invT = 1.0f / 0.7f;
    for (int r = 0; r < batch; ++r) rows[r] = {dLogits + size_t(r) * vocab, invT};
    require(FastllmCudaLogitsTopK(rows.data(), batch, vocab, dOut, dWs, wsBytes), "FastllmCudaLogitsTopK launch failed");
    check(cudaStreamSynchronize(cudaStreamPerThread));

    std::vector<FastllmCudaTopKCandidate> hOut(size_t(batch) * cap);
    check(cudaMemcpy(hOut.data(), dOut, hOut.size() * sizeof(FastllmCudaTopKCandidate), cudaMemcpyDeviceToHost));

    for (int r = 0; r < 8; ++r) {
        for (int k = 0; k < cap; ++k) {
            require(hOut[size_t(r) * cap + k].token == 10000 + k * 13, "distinct row topk mismatch");
        }
    }
    for (int r = 8; r < 16; ++r) {
        require(hOut[size_t(r) * cap].token == -1, "all-NaN row must report token=-1");
    }
    for (int r = 16; r < 24; ++r) {
        for (int k = 0; k < cap; ++k) {
            require(hOut[size_t(r) * cap + k].token == k, "tied row topk ascending token tie order mismatch");
        }
    }

    check(cudaFree(dWs));
    check(cudaFree(dOut));
    check(cudaFree(dLogits));
    std::cout << "PASS: FastllmCudaLogitsTopK SelectInputFast16 ties and all-NaN safety\n";
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check(cudaSetDevice(0));
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    // Pick a weight tail large enough for the eight-row reduction per SM,
    // but too small at 24 rows, forcing both branches to borrow one buffer.
    const int cols = 128 * ((sms + 3) / 4);
    if (FastllmCudaMarlinNVFP4Supported(cols, 2048)) {
        TestMarlinParallelWorkspace(24, cols, false);
        TestMarlinParallelWorkspace(8, cols, true);
    }
    TestFloatNvfp4GraphBatch32();
    TestTopKSelectInputFast16TiesAndNaNs();
    std::cout << "ALL REGRESSION CHECKS PASSED\n";
    return 0;
}
