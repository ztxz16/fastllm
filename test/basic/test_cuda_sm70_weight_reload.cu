#include "cuda_gguf_data_test.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include <cstdlib>
#include "devices/multicuda/fastllm-multicuda.cuh"

// Repeated capture preparations must reuse peer storage. Reload the same
// owner with different contents to cover CUDA address reuse and migration.
static void CheckPeerTiles(int world) {
    Data fc(FLOAT16, {2048, 10240});
    fc.isModelWeight = true;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0) Allocate(fc);
        else fc.ToDevice(CUDA, std::vector<int>{0});
        for (int rank = 1; rank < world; ++rank) {
            const size_t bytes = fc.GetBytes() / world;
            Cuda(cudaMemset(static_cast<char *>(fc.cudaData) + rank * bytes, 4 * pass + rank, bytes));
        }
        Cuda(cudaDeviceSynchronize());
        const void *a[8] = {}, *b[8] = {};
        Check(qwen4::PrepareSm70DFlashFcTp4(0, fc, a) &&
              qwen4::PrepareSm70DFlashFcTp4(0, fc, b), "FC peer preparation");
        for (int rank = 1; rank < world; ++rank) {
            Check(a[rank] && a[rank] == b[rank], "duplicate FC shard");
            FastllmCudaSetDevice(rank);
            cudaPointerAttributes attr{};
            Cuda(cudaPointerGetAttributes(&attr, a[rank]));
            Check(attr.device == rank, "remote FC read");
            unsigned char value = 0;
            Cuda(cudaMemcpy(&value, a[rank], 1, cudaMemcpyDeviceToHost));
            Check(value == 4 * pass + rank, "stale FC shard");
        }
        FastllmCudaSetDevice(0);
        fc.ToDevice(CPU);
    }
    std::puts("TP2/4 DFlash FC local shards, reuse and reload: PASS");
}

static void CheckScreeningTiles() {
    constexpr int vocab = 8192, width = 2048, rows = 8;
    Data w(FLOAT16, {vocab, width}), x(FLOAT32, {rows, width}), out(FLOAT32, {rows, 64, 2});
    for (auto *p : {&w, &x, &out}) Allocate(*p);
    std::vector<half> values(w.Count(0));
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = __float2half((int((i * 137 + i / width * 61) % 4019) - 2009) * 0.0001f);
    Upload(w, values);
    std::vector<float> hidden(x.Count(0));
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = (int(i * 53 % 271) - 135) * 0.001f;
    Upload(x, hidden);
    auto project = [&](const Data &weight) {
        Check(qwen4::TryBoundedExactHeadTopK(x, weight, out.cudaData, rows, vocab, 20, 0),
              "head screening");
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<uint8_t> result(out.GetBytes());
        Cuda(cudaMemcpy(result.data(), out.cudaData, result.size(), cudaMemcpyDeviceToHost));
        return result;
    };
    Data plain(w);
    plain.isModelWeight = false;
    const auto reference = project(plain);
    w.isModelWeight = true;
    w.name = "lm_head.weight";
    qwen4::PrewarmBoundedHead(w, 0);
    auto *metadata = w.cudaHeadStorage.get();
    qwen4::PrewarmBoundedHead(w, 0);
    Check(metadata && w.cudaHeadStorage.get() == metadata && project(w) == reference,
          "tiled screening differs from dense");
    w.ToDevice(CPU);
    Check(!w.cudaHeadStorage && !std::memcmp(w.cpuData, values.data(), w.GetBytes()),
          "screening changed FP16 weights");
    std::puts("TP2/4 screening, FP16 rescore and owner transfer: PASS");
}

// Exercise the same owner, pointer and fallback paths as TP2/4 graph warmup.
// Smaller machines still run the independent reload test below.
static void CheckTiledProjections(int devices) {
    if (devices < 2 || !GetFastllmEnv().cudaGraph) return;
    const int world = devices >= 4 ? 4 : 2;
    std::vector<int> ranks{0};
    for (int d = 1; d < world; ++d) {
        ranks.push_back(d);
        cudaDeviceProp props;
        Cuda(cudaGetDeviceProperties(&props, d));
        if (props.major != 7 || props.minor != 0) return;
    }
    FastllmVoltaTaggedPeerTransport peers{};
    if (!FastllmInitNccl(ranks) || !FastllmGetVoltaTaggedPeerTransport(0, peers) ||
        peers.worldSize != world) return;
    FastllmCudaSetDevice(0);
    CheckPeerTiles(world);
    CheckScreeningTiles();
    for (int cols : {1024, 2048, 4096}) {
        const int rows = cols == 2048 ? 256 : 2048;
        Data w(FP8_E4M3, {rows, cols});
        w.isModelWeight = true;
        w.blockM = w.blockK = 128;
        w.scales.resize((rows / 128) * (cols / 128));
        for (size_t i = 0; i < w.scales.size(); ++i) w.scales[i] = float(i % 7 + 1) / 32;
        Allocate(w);
        std::vector<uint8_t> bytes(w.GetBytes()), restored(bytes.size());
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = 40 + ((i * 19 + i / 17 + i / cols) % 24);
        Upload(w, bytes);
        const Data *group[] = {&w, &w, &w, &w};
        void *original = w.cudaData;
        qwen4::PreparePeerProjectionWeights(0, group, cols == 2048 ? 4 : 1);
        Check(w.IsRepacked && w.cudaData == original, "FP8 projection was not tiled in place");
        Data plain(w);
        Check(!plain.IsRepacked && w.IsRepacked && plain.scales == w.scales &&
              plain.blockK == w.blockK && plain.blockM == w.blockM, "copy lost FP8 block metadata");
        Cuda(cudaMemcpy(restored.data(), plain.cudaData, bytes.size(), cudaMemcpyDeviceToHost));
        Check(restored == bytes, "copy changed FP8 codes");
        for (int n : {3, 16, 128, 256}) {
            Data input(FLOAT16, {n, cols}), out(FLOAT16, {n, rows}), ref(FLOAT16, {n, rows});
            for (auto *x : {&input, &out, &ref}) Allocate(*x);
            std::vector<half> basis(n * cols, __float2half(0.f));
            for (int i = 0; i < n; ++i) basis[i * cols + (i * 293 + 71) % cols] = __float2half(1.f);
            Upload(input, basis);
            Check(FastllmCudaHalfMatMulFloatFP8E4M3(input, w, Data(), out, n, cols, rows) &&
                  FastllmCudaHalfMatMulFloatFP8E4M3(input, plain, Data(), ref, n, cols, rows), "FP8 fallback");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            const auto a = Download(out, out.Count(0)), b = Download(ref, ref.Count(0));
            Check(!std::memcmp(a.data(), b.data(), out.GetBytes()), "FP8 fallback mismatch");
        }
        w.ToDevice(CUDA, std::vector<int>{1});
        Check(!w.IsRepacked && w.extraCudaData.empty(), "stale FP8 device layout after migration");
        w.ToDevice(CPU);
        Check(!std::memcmp(w.cpuData, bytes.data(), bytes.size()), "device move changed FP8 codes");
        FastllmCudaSetDevice(0);
    }
    std::puts("TP2/4 FP8 projection copy, fallback and migration: PASS");
}

int main() {
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    try {
        Cuda(status);
        if (!count) return 77;
        cudaDeviceProp device;
        Cuda(cudaGetDeviceProperties(&device, 0));
        if (device.major != 7 || device.minor != 0) return 77;
        Cuda(cudaSetDevice(0));
#ifdef _WIN32
        _putenv_s("FASTLLM_QWEN4_BOUNDED_HEAD", "1");
#else
        setenv("FASTLLM_QWEN4_BOUNDED_HEAD", "1", 1);
#endif

        constexpr int rows = 8, columns = 2048, width = 16;
        std::vector<float> inputValues(rows * columns, 0.f);
        for (int r = 0; r < rows; ++r) inputValues[r * columns] = 1.f;
        Data input(FLOAT16, {rows, columns}, inputValues);
        input.ToDevice(CUDA, std::vector<int>{0});
        Data q, k, v;
        Data *outputs[] = {&q, &k, &v};

        // Each generation destroys the previous weights. The CUDA pool can
        // give later weights the same addresses despite different contents.
        for (int generation = 1; generation <= 3; ++generation) {
            Data wq(FLOAT16, {width, columns}), wk(FLOAT16, {width, columns}), wv(FLOAT16, {width, columns});
            Data *weights[] = {&wq, &wk, &wv};
            for (int i = 0; i < 3; ++i) {
                weights[i]->isModelWeight = true;
                Allocate(*weights[i]);
                Upload(*weights[i], std::vector<half>(width * columns, __float2half(generation + i)));
            }
            Check(qwen4::TryProjectQsa(input, weights, outputs, true), "QSA projection dispatch");
            Cuda(cudaDeviceSynchronize());
            for (int i = 0; i < 3; ++i) {
                for (half value : Download(*outputs[i], rows * width)) {
                    Check(__half2float(value) == generation + i, "projection reused stale packed weights");
                }
            }
        }
        CheckTiledProjections(count);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
