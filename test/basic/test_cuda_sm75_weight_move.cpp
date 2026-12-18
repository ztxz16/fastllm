#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "gguf.h"
#include <algorithm>
#include "models/qwen4-hc-repack-sm75.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace fastllm;
using Bytes = std::vector<uint8_t>;

static void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static Bytes MakeWeight(Data &w, int type, int rows, int cols) {
    w.name = "test.proj.weight";
    w.isModelWeight = w.isGGUFData = true;
    w.dataType = type == GGML_TYPE_F16 ? FLOAT16 : DATA_GGUF_FORMAT;
    w.ggmlType = type;
    w.Resize({rows, cols});
    w.Allocate(false);
    static std::mt19937 rng(42123);
    Bytes original(w.GetBytes());
    for (auto &b : original) b = uint8_t(rng());
    if (type == GGML_TYPE_IQ1_M) {
        // IQ1_M splits its FP16 scale over the high nibbles of four words.
        for (size_t j = 0; j < original.size(); j += 56) {
            for (int k = 0; k < 4; ++k) original[j + 49 + 2 * k] &= 15;
            original[j + 55] |= 0x10;
        }
    } else if (type != GGML_TYPE_F16) {
        const size_t stride = original.size() / (rows * cols / 256);
        for (size_t j = 0; j < original.size(); j += stride) {
            original[j + (type == GGML_TYPE_Q6_K ? 209 : 1)] = 0x10;
            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) original[j + 3] = 0x10;
        }
    }
    memcpy(w.cpuData, original.data(), original.size());
    w.ToDevice(CUDA, std::vector<int>{0});
    return original;
}

static Bytes ReadDevice(Data &w) {
    Require(cudaDeviceSynchronize() == cudaSuccess, "synchronize");
    Bytes bytes(w.GetBytes());
    Require(cudaMemcpy(bytes.data(), w.cudaData, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "read weight");
    return bytes;
}

static void CheckCopy(Data &w, const Bytes &original) {
    const auto packed = ReadDevice(w);
    Require(packed != original, "test did not trigger in-place repack");
    Data copy;
    copy.CopyFrom(w);
    Require(!copy.IsRepacked && ReadDevice(copy) == original, "copy has noncanonical bytes");
    Require(ReadDevice(w) == packed, "copy changed source layout");
}

static void CheckMove(Data &w, const Bytes &original) {
    w.ToDevice(CPU);
    Require(!w.IsRepacked && w.GetBytes() == original.size() &&
            !memcmp(w.cpuData, original.data(), original.size()), "round trip changed weight");
    w.ToDevice(CUDA, std::vector<int>{0});
}

static void TestDense(int type, int devices) {
    // Q6_K spans more than one transfer chunk, including a partial final chunk.
    const int rows = type == GGML_TYPE_Q6_K ? 2560 : 512, cols = 2048, n = 4;
    Data w, bias, in(FLOAT32, {n, cols}, std::vector<float>(n * cols, 0.25f)), out(FLOAT32, {n, rows});
    const auto original = MakeWeight(w, type, rows, cols);
    in.ToDevice(CUDA, std::vector<int>{0});
    out.ToDevice(CUDA, std::vector<int>{0});
    out.Allocate(false);
    auto run = [&]() {
        Require(FastllmCudaMatMulFloatGGUF(in, w, bias, out, n, cols, rows), "dense dispatch");
        return ReadDevice(out);
    };
    const auto before = run();
    CheckCopy(w, original);
    CheckMove(w, original);
    Require(run() == before, "dense output changed after move");
    if (devices > 1) {
        FastllmCudaSetDevice(1);
        w.ToDevice(CUDA, std::vector<int>{1});
        Require(!w.IsRepacked && ReadDevice(w) == original, "cross-device move changed weight");
        FastllmCudaSetDevice(0);
    }
}

static void TestSharedProjection(DataType type) {
    constexpr int n = 4, cols = 2048, rows = 512;
    Data x(type, {n, cols}), left(type, {n, rows}), right(type, {n, rows}), gate, up;
    Data *weights[]{&gate, &up}, *outputs[]{&left, &right};
    for (auto *data : {&x, &left, &right}) {
        data->Allocate(false);
        std::fill_n(reinterpret_cast<uint16_t *>(data->cpuData), data->Count(0),
                    type == FLOAT16 ? 0x3400 : 0x3e80); // 0.25
        data->ToDevice(CUDA, std::vector<int>{0});
    }
    const auto a = MakeWeight(gate, GGML_TYPE_Q4_K, rows, cols);
    const auto b = MakeWeight(up, GGML_TYPE_Q4_K, rows, cols);
    Require(FastllmCudaGGUFLinearShared(x, weights, outputs, 2), "shared projection");
    Require(gate.IsRepacked && up.IsRepacked, "shared projection did not pack both weights");
    auto expectedLeft = ReadDevice(left), expectedRight = ReadDevice(right);
    int stage = 0;
    FastllmCudaGGUFProjectionHooks hooks;
    hooks.preparing = [&]() { Require(stage++ == 0, "preparing order"); };
    hooks.prepared = [&]() { Require(stage++ == 1, "prepared order"); };
    hooks.projected = [&](int i) { Require(stage++ == 2 + i, "projected order"); };
    auto check = [&]() {
        stage = 0;
        for (auto *out : outputs) Require(cudaMemset(out->cudaData, 0, out->GetBytes()) == cudaSuccess, "clear");
        Require(FastllmCudaGGUFLinearShared(x, weights, outputs, 2, hooks) && stage == 4, "shared hooks");
        Require(ReadDevice(left) == expectedLeft && ReadDevice(right) == expectedRight, "shared outputs");
    };
    check();
    CheckMove(up, b);
    up.disableGGUFRepack = true;
    if (type == FLOAT16) {
        Require(!FastllmCudaGGUFMixedGateUp(x, gate, up, left) &&
                !FastllmCudaHalfGgufGateUpSiluMul(x, gate, up, left, n, cols, rows),
                "canonical gate reader accepted packed rows");
        Data halfWidth(type, {n, rows / 2});
        halfWidth.ToDevice(CUDA, std::vector<int>{0});
        halfWidth.Allocate(false);
        Require(!FastllmCudaHalfGgufMergedGateUpSiluMul(x, gate, halfWidth, n, cols, rows / 2),
                "canonical merged gate reader accepted packed rows");
    }
    Data emptyBias;
    auto project = type == FLOAT16 ? FastllmCudaHalfMatMulGGUF : FastllmCudaBFloat16MatMulGGUF;
    Require(project(x, up, emptyBias, right, n, cols, rows), "canonical projection");
    expectedRight = ReadDevice(right);
    check();
    Require(!up.IsRepacked && gate.IsRepacked, "expected mixed layouts");
    CheckMove(gate, a);
}

// Packing verification requests must preserve the exact per-tile decode path
// for both the body and the full-precision accumulation of the vocabulary.
static void TestPackedVerification() {
    constexpr int cols = 2048, rows = 512;
    Data gate, up, head, bias;
    MakeWeight(gate, GGML_TYPE_Q5_K, rows, cols);
    MakeWeight(up, GGML_TYPE_Q5_K, 2 * rows, cols);
    MakeWeight(head, GGML_TYPE_Q6_K, rows, cols);
    auto project = [&](int start, int count) {
        Data x(FLOAT16, {count, cols}), f(FLOAT32, {count, cols});
        Data y(FLOAT16, {count, rows}), z(FLOAT16, {count, 2 * rows}), logits(FLOAT32, {count, rows});
        x.Allocate(false);
        f.Allocate(false);
        for (int i = 0; i < count * cols; ++i) {
            const int j = start * cols + i;
            reinterpret_cast<uint16_t *>(x.cpuData)[i] = uint16_t(0x2800 + j % 4087);
            reinterpret_cast<float *>(f.cpuData)[i] = float(j % 337 - 168) / 251;
        }
        for (auto *data : {&x, &f, &y, &z, &logits}) {
            data->ToDevice(CUDA, std::vector<int>{0});
            data->Allocate(false);
        }
        Data *weights[]{&gate, &up}, *outputs[]{&y, &z};
        Require(FastllmCudaGGUFLinearShared(x, weights, outputs, 2), "packed pair");
        Require(FastllmCudaMatMulFloatGGUF(f, head, bias, logits, count, cols, rows), "packed logits");
        return std::vector<Bytes>{ReadDevice(y), ReadDevice(z), ReadDevice(logits)};
    };
    const auto first = project(0, 8);
    for (int n = 9; n <= 16; ++n) {
        auto expected = first;
        auto tail = project(8, n - 8);
        for (size_t i = 0; i < tail.size(); ++i)
            expected[i].insert(expected[i].end(), tail[i].begin(), tail[i].end());
        GgufVerifyScope verify(true);
        Require(project(0, n) == expected, "packed GGUF verification differs from separate tiles");
    }
    Require(!GgufVerifyScope::Active(), "scope leaked into prefill");
}

static void TestExperts(int type) {
    // Keep the full routing range but populate only the eight active experts.
    constexpr int n = 4, topK = 8;
    std::vector<Data *> weights(2 * (256 + 1), nullptr);
    Data parts[2 * topK];
    Bytes original[2 * topK];
    for (int i = 0; i < 2 * topK; ++i) {
        const int t = (i % 2 && type == GGML_TYPE_IQ1_M) ? GGML_TYPE_IQ2_XXS : type;
        original[i] = MakeWeight(parts[i], t, i % 2 ? 2048 : 1024, i % 2 ? 512 : 2048);
        weights[i + 2] = &parts[i];
    }
    Data in(FLOAT32, {n, 2048}, std::vector<float>(n * 2048, .25f));
    Data scores(FLOAT32, {n, topK}, std::vector<float>(n * topK, .125f));
    Data ids(INT32, {n, topK});
    ids.Allocate(false);
    for (int i = 0; i < n * topK; ++i) reinterpret_cast<int32_t *>(ids.cpuData)[i] = i % topK;
    for (Data *x : {&in, &scores, &ids}) x->ToDevice(CUDA, std::vector<int>{0});
    auto run = [&]() {
        Data gate, work, out;
        Require(FastllmCudaMergeMOEGGUFResidentIndexed(in, gate, work, out, weights.data(), weights.size(),
                    static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topK), "MoE dispatch");
        return ReadDevice(out);
    };
    const auto before = run();
    CheckCopy(parts[0], original[0]);
    CheckCopy(parts[1], original[1]);
    // Independent CTAs accumulate in a nondeterministic order. Require
    // byte-exact weights, but compare FP32 reductions using relative L2.
    auto checkOutput = [&]() {
        const auto now = run();
        Require(now.size() == before.size() && now.size() == n * 2048 * sizeof(float), "MoE output size");
        double err = 0, norm = 0;
        for (size_t j = 0; j < now.size(); j += sizeof(float)) {
            float a, b;
            memcpy(&a, before.data() + j, sizeof(a));
            memcpy(&b, now.data() + j, sizeof(b));
            err += double(a - b) * (a - b);
            norm += double(a) * a;
        }
        Require(std::isfinite(norm) && norm > 0 && err < 1e-12 * norm, "MoE output changed after move");
    };
    // Moving a non-key matrix retires the layer table while other matrices stay packed.
    CheckMove(parts[3], original[3]);
    checkOutput();
    for (int i = 0; i < 2 * topK; ++i) CheckMove(parts[i], original[i]);
    checkOutput();
}

static void TestHyperConnection(int type) {
    Data down, up;
    const auto d = MakeWeight(down, type, 256, 8192);
    const auto u = MakeWeight(up, type, 8192, 256);
    Require(qwen4::EnsureSm75HcPacked(down, up, 0, cudaStreamPerThread), "HC dispatch");
    Require(qwen4::EnsureSm75HcPacked(down, up, 0, cudaStreamPerThread), "HC repeated dispatch");
    CheckCopy(down, d);
    CheckCopy(up, u);
    CheckMove(up, u);
    CheckMove(down, d);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    FastllmCudaSetDevice(0);
    if (FastllmCudaRuntimeArch() != 75) return 77;
    for (int t : {GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS}) TestDense(t, devices);
    for (int t : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                  GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_M, GGML_TYPE_Q4_K}) TestExperts(t);
    TestSharedProjection(FLOAT16);
    TestSharedProjection(BFLOAT16);
    TestPackedVerification();
    TestHyperConnection(GGML_TYPE_F16);
    TestHyperConnection(GGML_TYPE_Q8_0);
    std::cout << "SM75 packed weight transfer tests passed" << std::endl;
}
