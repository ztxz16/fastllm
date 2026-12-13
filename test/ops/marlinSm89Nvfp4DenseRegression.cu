// Check automatic DFlash verification against the ordinary Marlin tile,
// including graph replay with the minimum scratch.
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void Check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<typename T> static T *Upload(const std::vector<T> &host) {
    T *device = nullptr;
    Check(cudaMalloc(&device, host.size() * sizeof(T)));
    Check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

static bool Test(int n, int k) {
    std::mt19937 rng(20261212);
    std::vector<half> activations(32 * k);
    for (auto &v : activations) v = __float2half((int(rng() % 127) - 63) / 64.f);
    std::vector<uint32_t> weights(size_t(n) * k / 8);
    for (auto &v : weights) v = rng();
    std::vector<uint8_t> scales(size_t(n) * k / 16);
    // Marlin stores the top bits of the shifted FP16 scale (2..448).
    for (auto &v : scales) v = 0x80 + rng() % 63;
    std::vector<int> counters(128 * 4);
    auto *a = Upload(activations);
    auto *b = Upload(weights);
    auto *s = Upload(scales);
    auto *global = Upload(std::vector<float>{128.f});
    auto *locks = Upload(counters);
    auto *out = Upload(std::vector<uint16_t>(size_t(32) * n));
    auto *scratch = Upload(std::vector<uint8_t>(128 * 32 * 256 * sizeof(float) + 256, 0x5a));
    for (int m : {7, 8, 28, 32}) {
        const size_t bytes = 128 * (m <= 8 ? 8 : 32) * 256 * sizeof(float);
        std::vector<uint16_t> ref(m * n), got(m * n);
        // Use overlapping ordinary batches in the same M tile class. Both
        // launches use the original K reduction and cover every output row.
        const int refRows = m <= 8 ? 6 : 24;
        for (int first : {0, m - refRows}) {
            if (!FastllmCudaMarlinHalfNVFP4Gemm(a + first * k, b, s, global, out + first * n,
                                                refRows, n, k, locks, scratch)) return false;
        }
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        Check(cudaMemcpy(ref.data(), out, ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Check(cudaMemsetAsync(out, 0xff, got.size() * sizeof(uint16_t), cudaStreamPerThread));
        Check(cudaMemsetAsync(scratch, 0x5a, bytes + 256, cudaStreamPerThread));
        Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        if (!FastllmCudaMarlinHalfNVFP4Gemm(a, b, s, global, out, m, n, k, locks, scratch)) return false;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        cudaGraphNode_t node;
        size_t count = 1;
        Check(cudaGraphGetNodes(graph, &node, &count));
        cudaKernelNodeParams p{};
        Check(cudaGraphKernelNodeGetParams(node, &p));
        Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        Check(cudaMemcpy(got.data(), out, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(counters.data(), locks, counters.size() * sizeof(int), cudaMemcpyDeviceToHost));
        uint8_t guard[256];
        Check(cudaMemcpy(guard, scratch + bytes, sizeof(guard), cudaMemcpyDeviceToHost));
        const bool split = (n == 512 || n == 2048) && (k != 10240 || m >= 28);
        const bool ok = p.gridDim.x == (split ? 256 : 128) && p.blockDim.x == (split ? 128 : 256)
            && got == ref && std::any_of(got.begin(), got.end(), [](uint16_t x){ return x & 0x7fff; })
            && std::all_of(got.begin(), got.end(), [](uint16_t x){ return (x & 0x7c00) != 0x7c00; })
            && std::all_of(counters.begin(), counters.end(), [](int x){ return x == 0; })
            && std::all_of(guard, guard + sizeof(guard), [](uint8_t x){ return x == 0x5a; });
        std::printf("%s m=%d n=%d k=%d grid=%u threads=%u\n",
                    ok ? "PASS" : "FAIL", m, n, k, p.gridDim.x, p.blockDim.x);
        Check(cudaGraphExecDestroy(exec));
        Check(cudaGraphDestroy(graph));
        if (!ok) return false;
    }
    Check(cudaFree(a)); Check(cudaFree(b)); Check(cudaFree(s)); Check(cudaFree(global));
    Check(cudaFree(out)); Check(cudaFree(locks)); Check(cudaFree(scratch));
    return true;
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 8 || prop.minor != 9 ||
        prop.multiProcessorCount != 128 || !FastllmCudaMarlinNVFP4Supported(2048, 2048)) return 77;
    return Test(512, 2048) && Test(2048, 2048) && Test(2048, 6144) && Test(2048, 10240)
        && Test(2560, 2048) && Test(12288, 2048) && Test(248320, 2048) ? 0 : 1;
}
