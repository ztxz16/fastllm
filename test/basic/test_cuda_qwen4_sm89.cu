// SM89 compact PLE, HC prefill up-projection tiling, and HC decode combine-RMSNorm
// byte-for-byte verification.
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-cuda.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
static void SetEnvVar(const char *name, const char *value) {
#ifdef _WIN32
    Check(_putenv_s(name, value ? value : "") == 0, name);
#else
    if (value) Check(setenv(name, value, 1) == 0, name);
    else Check(unsetenv(name) == 0, name);
#endif
}

static void CompactPle() {
    constexpr int width = 2048, unique = 13, count = 8192, offset = unique * width;
    Bytes packed(offset + count * sizeof(int));
    float table[256];
    for (int i = 0; i < 256; ++i) table[i] = (i - 128) * .125f;
    for (int i = 0; i < offset; ++i) packed[i] = (i * 37 + i / width * 11) & 255;
    std::vector<int> index(count);
    for (int i = 0; i < count; ++i) index[i] = (i * 7 + 3) % unique;
    std::memcpy(packed.data() + offset, index.data(), count * sizeof(int));
    uint8_t *raw = nullptr;
    float *decoded = nullptr;
    std::vector<float> host(count * width);
    Cuda(cudaMalloc(&raw, packed.size()));
    Cuda(cudaMalloc(&decoded, host.size() * sizeof(float)));
    Cuda(cudaMemcpy(raw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    Check(qwen4::DecodeCompactPle(raw, decoded, count, offset, table), "compact PLE launch");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    Cuda(cudaMemcpy(host.data(), decoded, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Cuda(cudaFree(decoded));
    Cuda(cudaFree(raw));
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < width; ++j)
            Check(host[i * width + j] == table[packed[index[i] * width + j]], "compact PLE row mismatch");
}

static void Init(Data &d, int seed = 0) {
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
        for (auto &v : values) v = __float2half(dist(rng));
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
    for (auto *d : {&residual, &projection, &scales, &weight, &down, &up, &inject}) Init(*d, seed++);
    down.isModelWeight = up.isModelWeight = inject.isModelWeight = true;
    for (DataType type : {FLOAT16, FLOAT32}) {
        Bytes ref;
        for (const char *tile : {"2048", "1024", "512"}) {
            SetEnvVar("FASTLLM_QWEN4_HC_UP_TILE_ROWS", tile);
            Data mixed, injection;
            Check(qwen4::TryFactoredHyperMix(residual, projection, scales, weight, down, inject, up,
                                             groups, mixed, injection, type), "factored HC projections");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Bytes result;
            Append(result, mixed);
            Append(result, injection);
            if (ref.empty()) ref.swap(result);
            else Check(ref == result, "HC tile changed output or injection");
        }
    }
    SetEnvVar("FASTLLM_QWEN4_HC_UP_TILE_ROWS", nullptr);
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
        CompactPle();
        HyperPrefillTiles();
        CombineRMSNormUnrollExact();
        puts("PASS SM89 compact PLE and HC outputs match byte for byte");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
