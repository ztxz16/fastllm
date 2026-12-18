// Standalone SM75 regression for routed E4M3 Marlin against the FP32 indexed kernels.
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace fastllm;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main() {
#ifdef CUDA_NO_TENSOR_CORE
    return 77;
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    FastllmCudaSetDevice(0);
    if (FastllmCudaRuntimeArch() != 75) return 77;
    constexpr int hidden = 2048, inter = 256, experts = 16, top = 8;
    std::vector<std::unique_ptr<Data>> storage;
    std::vector<Data *> weights(2 + experts * 2);
    unsigned state = 794;
    auto next = [&]() { state = state * 1664525u + 1013904223u; return state; };
    for (int e = 0; e < experts; ++e) {
        for (int proj = 0; proj < 2; ++proj) {
            int n = proj ? hidden : 2 * inter, k = proj ? inter : hidden;
            auto w = std::make_unique<Data>(FP8_E4M3, std::vector<int>{n, k});
            w->blockM = w->blockK = 128;
            w->Allocate(false);
            for (int i = 0; i < n * k; ++i) {
                unsigned r = next() >> 16;
                w->cpuData[i] = static_cast<uint8_t>((r & 0x80) | (r % 121));
            }
            for (int i = 0; i < (n / 128) * (k / 128); ++i)
                w->scales.push_back(0.0008f + float(next() >> 24) * 0.000003f);
            w->ToDevice(CUDA, std::vector<int>{0});
            weights[2 + 2 * e + proj] = w.get();
            storage.emplace_back(std::move(w));
        }
    }
    // A reused output can fit the first FP32 call in the old FP16 bytes
    // yet overflow on the next call if its capacity still counts FP16 elements.
    {
        Data result(FLOAT16, {4, hidden});
        result.dataDevice = CUDA;
        result.dataDeviceIds = {0};
        result.Allocate(false);
        Data small(FLOAT32, {2, hidden}), large(FLOAT32, {4, hidden});
        ResizeCudaMoeOutput(small, result);
        result.Allocate(false);
        check(result.expansionSize == small.Count(0), "stale FP16 allocation capacity");
        ResizeCudaMoeOutput(large, result);
        result.Allocate(false);
        check(result.expansionSize == large.Count(0), "FP32 output did not grow");
    }
    for (int n : {1, 3, 8, 9, 16, 32, 257}) {
        Data x(FLOAT32, {n, hidden}), ids(INT32, {n, top}), scores(FLOAT32, {n, top});
        for (auto *v : {&x, &ids, &scores}) v->Allocate(false);
        for (int i = 0; i < n * hidden; ++i)
            reinterpret_cast<float *>(x.cpuData)[i] = (int(next() >> 16) - 32768) / 65536.f;
        for (int r = 0; r < n; ++r) for (int j = 0; j < top; ++j) {
            reinterpret_cast<int *>(ids.cpuData)[r * top + j] = (r + j * 3) % experts;
            reinterpret_cast<float *>(scores.cpuData)[r * top + j] = 0.01f + j * 0.027f;
        }
        for (auto *v : {&x, &ids, &scores}) v->ToDevice(CUDA, std::vector<int>{0});
        Data graphInput;
        graphInput.FakeFrom(x, 0);
        graphInput.Resize({1, n, hidden});
        const bool local = n <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH;
        check(CanUseLocalFp8Swiglu(x, ids, scores, weights, 0) == local &&
              CanUseLocalFp8Swiglu(graphInput, ids, scores, weights, 0) == local &&
              !CanUseLocalFp8Swiglu(x, ids, scores, weights, 1), "hybrid FP8 placement or row limit");
        Data a, p, meta, y, mid, ref;
        Data captured, scratch;
        auto run = [&]() {
            check(RunCudaBlockFp8MarlinMoe(x, ids, scores, a, p, meta, y, weights.data(), weights.size()),
                  "Marlin did not dispatch");
            if (local)
                check(RunCudaResidentFp8Swiglu(x, ids, scores, scratch, captured, weights.data(), weights.size()),
                      "resident FP8 did not dispatch");
        };
        run();
        check(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "eager execution failed");
        check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture");
        run();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess, "end capture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate graph");
        // Replay with different routing, including many tokens selecting the same experts.
        std::vector<int> reroute(n * top);
        for (int i = 0; i < n * top; ++i) reroute[i] = (i % top + i / top % 3) % experts;
        check(cudaMemcpy(ids.cudaData, reroute.data(), reroute.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess, "change routes");
        check(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess, "replay graph");
        check(RunCudaResidentFp8Swiglu(x, ids, scores, mid, ref, weights.data(), weights.size()), "reference");
        check(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "synchronize");
        y.ToDevice(CPU); ref.ToDevice(CPU);
        if (local) {
            captured.ToDevice(CPU);
            check(!std::memcmp(captured.cpuData, ref.cpuData, ref.GetBytes()),
                  "resident FP8 graph reused stale expert routes");
        }
        double err = 0, norm = 0;
        for (int i = 0; i < n * hidden; ++i) {
            double v = reinterpret_cast<float *>(ref.cpuData)[i];
            double d = reinterpret_cast<float *>(y.cpuData)[i] - v;
            err += d * d; norm += v * v;
        }
        double l2 = std::sqrt(err / norm);
        std::fprintf(stderr, "rows %d relative L2 %.8g\n", n, l2);
        check(l2 < 0.003, "routed FP8 differs from FP32 reference");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        if (n == 8) {
            // The route builder skips masked slots. A stale routed output
            // must not contribute to the reduction, even with a nonzero score.
            std::fill(reroute.begin(), reroute.end(), -1);
            check(cudaMemcpy(ids.cudaData, reroute.data(), reroute.size() * sizeof(int),
                             cudaMemcpyHostToDevice) == cudaSuccess, "mask routes");
            Data hx(FLOAT16, {n, hidden}), hy;
            hx.Allocate(false);
            std::fill_n(reinterpret_cast<half *>(hx.cpuData), n * hidden, __float2half(0.25f));
            hx.ToDevice(CUDA, std::vector<int>{0});
            check(RunCudaBlockFp8MarlinMoe(hx, ids, scores, a, p, meta, hy, weights.data(), weights.size()),
                  "FP16 input did not dispatch");
            hy.ToDevice(CPU);
            for (int i = 0; i < n * hidden; ++i)
                check(__half2float(reinterpret_cast<half *>(hy.cpuData)[i]) == 0.f, "masked route leaked");
        }
    }
    ReleaseCudaIndexedMoeWeights(weights.data());
    const float savedScale = weights[2]->scales[0];
    weights[2]->scales[0] = 1024.f;
    CudaIndexedMoeSlots slots{};
    check(!GetCudaBlockFp8MarlinSlots(weights.data(), weights.size(), slots), "unsafe FP16 scale accepted");
    ReleaseCudaIndexedMoeWeights(weights.data());
    weights[2]->scales[0] = savedScale;
    constexpr int compareRows = 1025;
    Data x(FLOAT16, {compareRows, hidden}), ids(INT32, {compareRows, top}), scores(FLOAT32, {compareRows, top});
    for (auto *v : {&x, &ids, &scores}) v->Allocate(false);
    for (int i = 0; i < compareRows * hidden; ++i)
        reinterpret_cast<half *>(x.cpuData)[i] = __float2half((int(next() >> 16) - 32768) / 65536.f);
    for (int i = 0; i < compareRows * top; ++i) {
        reinterpret_cast<int *>(ids.cpuData)[i] = (i * 7 + i / top) % experts;
        reinterpret_cast<float *>(scores.cpuData)[i] = (1.f + i % top) / 36.f;
    }
    for (auto *v : {&x, &ids, &scores}) v->ToDevice(CUDA, std::vector<int>{0});
    Data a, p, meta, raw, packed;
    auto run = [&](Data &y) {
        check(RunCudaBlockFp8MarlinMoe(x, ids, scores, a, p, meta, y, weights.data(), weights.size()), "dispatch");
        y.ToDevice(CPU);
    };
    run(raw);
    std::vector<std::pair<void *, size_t>> allocations;
    for (const auto &w : storage) allocations.emplace_back(w->cudaData, w->GetBytes());
    weights[3]->cudaDataBorrowed = true;
    check(!PrepareCudaBlockFp8MarlinMoe(weights.data(), weights.size()), "borrowed expert was repacked");
    weights[3]->cudaDataBorrowed = false;
    check(PrepareCudaBlockFp8MarlinMoe(weights.data(), weights.size()), "pack block FP8");
    check(PrepareCudaBlockFp8MarlinMoe(weights.data(), weights.size()), "repeat pack");
    check(!GetCudaIndexedMoeSlots(weights.data(), weights.size(), slots), "packed weights exposed as row-major");
    for (size_t i = 0; i < storage.size(); ++i)
        check(storage[i]->cudaData == allocations[i].first && storage[i]->GetBytes() == allocations[i].second,
              "repack changed a weight allocation");
    auto arena = std::make_shared<CudaWorkspace>(0, size_t(64) << 20);
    CudaPrefillReservationScope reservation(&arena);
    run(packed);
    check(!std::memcmp(raw.cpuData, packed.cpuData, raw.GetBytes()), "raw and packed output differs");
    Data down(FLOAT16, x.dims), gate(FLOAT16, {compareRows, 1}), fused;
    down.Allocate(false);
    gate.Allocate(false);
    for (int i = 0; i < compareRows; ++i) {
        // sigmoid(-1) exercises truncation of the shared branch before addition.
        reinterpret_cast<half *>(gate.cpuData)[i] = __float2half(i % 2 ? -1.f : -100.f);
        for (int j = 0; j < hidden; ++j)
            reinterpret_cast<half *>(down.cpuData)[i * hidden + j] = __float2half((j % 31 - 15) / 32.f);
    }
    down.ToDevice(CUDA, std::vector<int>{0});
    gate.ToDevice(CUDA, std::vector<int>{0});
    check(RunCudaBlockFp8MarlinMoe(x, ids, scores, a, p, meta, fused, weights.data(), weights.size(),
                                   &down, &gate), "packed shared branch dispatch");
    fused.ToDevice(CPU);
    for (int i = 0; i < compareRows * hidden; ++i) {
        const float prob = i / hidden % 2 ? float(1.0 / (1.0 + double(std::exp(1.f)))) : 0.f;
        const float branch = __half2float(__float2half_rz((i % hidden % 31 - 15) / 32.f * prob));
        const half expected = __float2half(__half2float(reinterpret_cast<half *>(raw.cpuData)[i]) + branch);
        check(__half2float(expected) == __half2float(reinterpret_cast<half *>(fused.cpuData)[i]),
              "fused shared branch changed half reduction");
    }
    ReleaseCudaIndexedMoeWeights(weights.data());
    std::fprintf(stderr, "Packed and row-major output bitwise identical.\n");
}
