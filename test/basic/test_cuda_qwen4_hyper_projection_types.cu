#include "cuda_gguf_data_test.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/qwen4-compact-head.h"
#include "devices/cuda/qwen4-fusion-backend.h"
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

// Exercise the executor as well as the direct kernel. A CPU fallback for
// a short FP16 projection can deadlock concurrent tensor-parallel workers.
static void ShortHyperProjectionDispatch() {
    if (FastllmCudaRuntimeArch() < 80) return;
    constexpr int width = 128, rank = 32, groups = 4;
    Data down(FLOAT16, {rank, width}), inject(FLOAT16, {groups, width});
    Allocate(down); Allocate(inject);
    Fill(down, 53, .25f); Fill(inject, 59, .25f);
    for (int rows : {2, 6, 7, 8}) {
        Data x(FLOAT16, {1, rows, width}), actual, gate;
        Data ref(FLOAT32, {1, rows, rank}), refGate(FLOAT32, {1, rows, groups});
        Allocate(x); Allocate(ref); Allocate(refGate);
        Fill(x, 41, .5f);
        Check(FastllmCudaQwen4HyperProject(x, down, inject, ref, refGate, groups), "short HC reference");
        Qwen4HyperProject(x, down, inject, groups, actual, gate, FLOAT32);
        Check(actual.dataDevice == CUDA && gate.dataDevice == CUDA, "short HC left CUDA");
        Compare(ref, actual, 0.0);
        Compare(refGate, gate, 0.0);
    }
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
static void HyperMixOriginalWeights() {
    if (!qwen4::DecodeFusion::Current().hasLocalKernels()) return;
    int sms = 0;
    Cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (sms < 64) return;

    constexpr int rows = 8, groups = 4, width = 8192, k = 4096;
    Data input(FLOAT32, {1, rows, width}), norm(FLOAT32, {width}), inject(FLOAT16, {groups, width});
    Data down(FLOAT16, {256, width}), up(FLOAT16, {width, 256}), view;
    Data block(FLOAT16, {1, rows, k}), proj(FLOAT16, {2048, k}), prev(FLOAT32, {1, rows, groups});
    for (auto *d : {&input, &norm, &prev, &inject, &down, &up, &block, &proj}) Allocate(*d);
    for (auto *d : {&input, &norm, &prev}) Upload(*d, std::vector<float>(d->Count(0), 1.f));
    for (auto *d : {&down, &up}) Cuda(cudaMemset(d->cudaData, 0, d->GetBytes()));
    // A nonzero stripe catches a transposition of stream and injection group.
    std::vector<half> weights(inject.Count(0), __float2half(0.f));
    std::fill_n(weights.begin() + 512, 32, __float2half(1.f / 32));
    Upload(inject, weights);
    Upload(block, std::vector<half>(block.Count(0), __float2half(1.f)));
    weights.assign(proj.Count(0), __float2half(0.f));
    weights[17 * k + 5] = __float2half(.5f);
    Upload(proj, weights);

    // Both owning matrices and borrowed views must be consumed directly.
    view.FakeFrom(down, 0);
    view.Resize(down.dims);
    for (bool project : {false, true}) {
        auto run = [&](bool direct, Data &w, Data &mixed, Data &gate, Data &residual) {
            qwen4::DirectVerifyWeights policy(direct);
            Check(qwen4::TryFusedDecodeHyperMix(input, project ? &block : nullptr, project ? &proj : nullptr,
                    project ? &prev : nullptr, norm, w, up, &inject, project ? &residual : nullptr,
                    mixed, &gate, FLOAT16, groups, 1.e-6f, 0), "HC weight fallback launch");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        };
        Data refMix, refGate, refResidual, mix, gate, residual;
        run(true, down, refMix, refGate, refResidual);
        Check(!down.cudaHeadStorage && !up.cudaHeadStorage &&
              !inject.cudaHeadStorage && !proj.cudaHeadStorage,
              "HC retained a second weight layout");
        run(false, view, mix, gate, residual);
        if (project) Compare(refResidual, residual, 0);
        Compare(refGate, gate, 0);
        Compare(refMix, mix, 0);
    }
}

static void DecodeProjections(int rows) {
    constexpr int hidden = 2048;
    Data x(FLOAT16, {rows, hidden});
    Allocate(x);
    // A different unit vector per row selects one exact column of each
    // projection. Check every output, including the narrow split boundaries.
    std::vector<half> basis(rows * hidden, __float2half(0.f));
    for (int r = 0; r < rows; ++r)
        basis[r * hidden + (r * 269 + 37) % hidden] = __float2half(1.f);
    Upload(x, basis);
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
        if (rows <= 8 || FastllmCudaRuntimeArch() == 120) {
            Check(qwen4::TryFusedDecodeProjections(x, w, out, widths.size()), "direct multi projection");
        } else {
            Check(FastllmCudaHalfMultiLinear(x, w, out, widths.size()), "wide multi projection");
        }
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        for (int i = 0; i < int(widths.size()); ++i) {
            Check(!weights[i].cudaHeadStorage, "projection retained a second weight layout");
            auto matrix = Download(weights[i], weights[i].Count(0));
            auto actual = Download(outputs[i], outputs[i].Count(0));
            for (int r = 0; r < rows; ++r) {
                const int column = (r * 269 + 37) % hidden;
                for (int j = 0; j < widths[i]; ++j)
                    Check(__half2float(actual[r * widths[i] + j]) == __half2float(matrix[j * hidden + column]),
                          "projection column mismatch");
            }
        }
    }
}

// Exercise the production packer with BF16-grid halves, signed zero,
// subnormals and a few exact escapes. Include a small final vocabulary tile.
static void CompactHeadLifecycle() {
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 89 && arch != 70) || !qwen4::DecodeFusion::Current().hasLocalKernels()) return;
    constexpr int vocab = 15360, width = 2048, rows = 8;
    Data w(FLOAT16, {vocab, width}), x(FLOAT32, {1, rows, width});
    w.isModelWeight = true;
    w.name = "lm_head.weight";
    Allocate(w);
    Allocate(x);
    Fill(x, 97);
    std::vector<uint16_t> bits(w.Count(0));
    for (size_t i = 0; i < bits.size(); ++i) {
        const unsigned sign = ((i * 37 + i / width) & 8) ? 0x8000 : 0;
        bits[i] = sign | (i % 29 == 0 ? (i & 1023) : 0x3000 + ((i * 73) & 0x3f8));
    }
    Upload(w, bits);
    auto equal = [&](const Data &dense) {
        auto values = Download(dense, bits.size());
        return std::memcmp(values.data(), bits.data(), w.GetBytes()) == 0;
    };
    auto warm = [&] { qwen4::PrewarmBoundedHead(w, 0); };
    {
        Data view;
        view.FakeFrom(w, 0);
        view.Resize(w.dims);
        warm();
        Check(!qwen4::IsCompactHead(w) && equal(view), "live view must pin the dense head");
    }
    w.Reshape({vocab / 2, width * 2});
    w.Reshape({vocab, width});
    warm();
    Check(qwen4::IsCompactHead(w), "eligible head was not packed");
    {
        Data view;
        view.FakeFrom(w, 0);
        view.Resize(w.dims);
        Check(!qwen4::IsCompactHead(w) && equal(view), "late dense view was not restored");
    }
    warm();
    Check(qwen4::IsCompactHead(w), "head did not repack after releasing the view");
    Data dense(w);
    Check(!qwen4::IsCompactHead(dense) && equal(dense), "head copy lost original weight bits");
    {
        Data draft(BFLOAT16, {1, rows - 1, width}), logits;
        Allocate(draft);
        Cuda(cudaMemset(draft.cudaData, 0, draft.GetBytes()));
        Check(!FastllmCudaDFlashProjectDenseFp16Sm70(draft, w, logits, true),
              "DFlash dense projection accepted a packed head");
        Check(qwen4::IsCompactHead(w) && !logits.cudaData, "DFlash fallback changed head or output");
        Check(FastllmCudaDFlashProjectDenseFp16Sm70(draft, dense, logits, true),
              "DFlash rejected the same head in dense FP16 layout");
        const auto values = Download(logits, (rows - 1) * vocab);
        for (half v : values) Check(__half2float(v) == 0.f, "DFlash dense projection mismatch");
    }
    auto checkDraft = [&](auto quantize) {
        Data a, b;
        Check(quantize(dense, a) && quantize(w, b), "draft head quantization failed");
        Check(a.GetBytes() == b.GetBytes() && a.scales == b.scales, "draft metadata mismatch");
        std::vector<uint8_t> raw(a.GetBytes()), packed(b.GetBytes());
        Cuda(cudaMemcpy(raw.data(), a.cudaData, raw.size(), cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(packed.data(), b.cudaData, packed.size(), cudaMemcpyDeviceToHost));
        Check(raw == packed, "draft quantizer read compact bytes as FP16");
    };
    checkDraft(FastllmCudaQuantizeLinearWeightFP8E4M3Block128);
    checkDraft(FastllmCudaQuantizeLinearWeightNVFP4Block16);
    Data actual, reference;
    for (bool adaptive : {false, true}) {
        Check(qwen4::TryVerifyHead(x, dense, reference, adaptive) &&
              qwen4::TryVerifyHead(x, w, actual, adaptive), "head projection");
        Compare(reference, actual, 1e-5);
    }

    Data candidates(FLOAT32, {rows, 64, 2});
    Allocate(candidates);
    auto project = [&](Data &weight) {
        return qwen4::TryBoundedExactHeadTopK(x, weight, candidates.cudaData, rows, vocab, 32, 0);
    };
    Check(project(dense), "dense candidate projection");
    const auto expected = ReadFloats(candidates);
    Check(project(w), "compact candidate projection");
    void *graph = nullptr, *exec = nullptr;
    Check(FastllmCudaGraphPrepareCaptureDevice() && FastllmCudaGraphBeginCapture(), "head capture");
    const bool ok = project(w);
    Check(FastllmCudaGraphEndCapture(&graph) && ok, "capturing packed head");
    Check(FastllmCudaGraphInstantiate(graph, &exec), "instantiating packed head graph");
    bool refused = false;
    try {
        Data unsafe;
        unsafe.FakeFrom(w, 0);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    Check(refused, "late view invalidated the graph");
    Cuda(cudaMemsetAsync(candidates.cudaData, 0, candidates.GetBytes(), cudaStreamPerThread));
    Check(FastllmCudaGraphLaunch(exec), "packed head replay");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    auto replay = ReadFloats(candidates);
    Check(std::memcmp(expected.data(), replay.data(), candidates.GetBytes()) == 0, "screening mismatch");
    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);

    w.ToDevice(CPU);
    Check(!w.cudaHeadStorage && std::memcmp(w.cpuData, bits.data(), w.GetBytes()) == 0, "CPU transfer");
    w.ToDevice(CUDA, {0}, true);
    std::fill(bits.begin(), bits.end(), uint16_t(0x3001));
    Upload(w, bits);
    warm();
    Check(!qwen4::IsCompactHead(w) && equal(w), "escape overflow must leave the original intact");
}
#endif

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        Cuda(cudaSetDevice(0));
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#ifdef _WIN32
        _putenv_s("FASTLLM_QWEN4_BOUNDED_HEAD", "1");
#else
        setenv("FASTLLM_QWEN4_BOUNDED_HEAD", "1", 1);
#endif
        CompactHeadLifecycle();
#endif
        ShortHyperProjectionDispatch();
        HalfHyperProjectionOutput();
        HalfHyperMixInput();
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        HyperMixOriginalWeights();
        if (qwen4::DecodeFusion::Current().hasLocalKernels()) {
            DecodeProjections(3);
            DecodeProjections(8);
            if (FastllmCudaRuntimeArch() == 89 || FastllmCudaRuntimeArch() == 120)
                DecodeProjections(32);
        }
#endif
        std::puts("Qwen4 HC projection types: PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
