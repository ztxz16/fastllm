#include "fastllm.h"
#include "executor.h"
#include "utils/utils.h"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace fastllm;
static void Require(bool value, const char *what) { if (!value) throw std::runtime_error(what); }
static Data BF(const std::vector<int> &dims, int seed) {
    Data x(BFLOAT16, dims); x.Allocate();
    for (int i = 0; i < x.Count(0); ++i)
        ((uint16_t *)x.cpuData)[i] = Float32ToBFloat16RNEBits(std::sin((i + seed) * .137f));
    x.ToDevice(DataDevice::CUDA, std::vector<int>{0});
    return x;
}
static std::vector<uint16_t> Bits(const Data &x) {
    Data host(x); host.ToDevice(DataDevice::CPU);
    return std::vector<uint16_t>((uint16_t *)host.cpuData, (uint16_t *)host.cpuData + host.Count(0));
}

#ifndef USE_ROCM
static void ShardedProjection() {
    constexpr int rows = 7, width = 128, columns = 96, offset = 32, pitch = 160;
    auto input = BF({1, rows, width}, 9), weight = BF({columns, width}, 51);
    Data packed = BF({1, rows, pitch}, 29), expected;
    const auto before = Bits(packed);
    MatMulTransB(input, weight, expected);
    auto projection = Bits(expected);
    auto *first = static_cast<uint16_t *>(packed.cudaData) + offset;
    Require(!FastllmCudaTryBf16ColumnProjection(input, weight, first, columns - 1), "bad output pitch accepted");
    Require(Bits(packed) == before, "invalid projection wrote output");
    Require(FastllmCudaTryBf16ColumnProjection(input, weight, first, pitch), "column projection rejected");
    auto result = Bits(packed);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < pitch; ++col) {
            uint16_t value = col >= offset && col < offset + columns
                ? projection[row * columns + col - offset] : before[row * pitch + col];
            Require(result[row * pitch + col] == value, "sharded projection or adjacent columns changed");
        }
    }
}
#endif

static void BatchSampling(int count, int vocab) {
    const int words = (vocab + 31) / 32;
    Data base = BF({1, count, vocab}, 51), bias = BF({1, count, vocab}, 103);
    Data mask(INT32, {count, words}); mask.Allocate();
    std::fill_n((uint32_t *)mask.cpuData, (size_t)count * words, uint32_t(0));
    for (int row = 0; row < count; ++row) for (int id = 0; id < vocab; ++id)
        if (id % 3 == row % 3 || id == vocab - 1)
            ((uint32_t *)mask.cpuData)[row * words + id / 32] |= uint32_t(1) << (id % 32);
    mask.ToDevice(DataDevice::CUDA, std::vector<int>{0});
    Data logits;
    FastllmCudaNaiveBatchDraftSamplingLogits(base, bias, mask, logits);
    Data host(logits); host.ToDevice(DataDevice::CPU);
    std::vector<float> temps(count), ps(count); std::vector<int> ks(count, -1), tokens(count);
    for (int row = 0; row < count; ++row) { temps[row] = .7f + .1f * (row % 5); ps[row] = row % 2 ? .95f : .8f; }
    Data probabilities(FLOAT32, {count, vocab}); probabilities.ToDevice(DataDevice::CUDA, std::vector<int>{0}, false); probabilities.Allocate(false);
    Require(FastllmCudaMtpSampleDraft((float *)logits.cudaData, (float *)probabilities.cudaData,
        temps.data(), ks.data(), ps.data(), tokens.data(), count, vocab), "batch proposal sampler failed");
    Data ph(probabilities); ph.ToDevice(DataDevice::CPU);
    for (int row = 0; row < count; ++row) {
        Data rb, rw, rm, reference;
        rb.Resize({1, 1, vocab}); rb.FakeFrom(base, (size_t)row * vocab * 2);
        rw.Resize({1, 1, vocab}); rw.FakeFrom(bias, (size_t)row * vocab * 2);
        rm.Resize({words}); rm.FakeFrom(mask, (size_t)row * words * sizeof(int));
        FastllmCudaNaiveDraftSamplingLogits(rb, rw, rm, 0, reference);
        Data rh(reference); rh.ToDevice(DataDevice::CPU);
        Require(std::memcmp(rh.cpuData, host.cpuData + (size_t)row * vocab * sizeof(float), vocab * sizeof(float)) == 0,
            "batched proposal mask or rounding differs");
        Data prob(FLOAT32, {1, vocab}); prob.ToDevice(DataDevice::CUDA, std::vector<int>{0}, false); prob.Allocate(false); int token;
        Require(FastllmCudaMtpSampleDraft((float *)reference.cudaData, (float *)prob.cudaData,
            &temps[row], &ks[row], &ps[row], &token, 1, vocab), "single sampler failed");
        prob.ToDevice(DataDevice::CPU);
        float *actual = (float *)ph.cpuData + (size_t)row * vocab;
        double sum = 0;
        for (int id = 0; id < vocab; ++id) {
            Require(std::isfinite(actual[id]) && std::abs(actual[id] - ((float *)prob.cpuData)[id]) <= 1e-7,
                "batch q distribution changed"); sum += actual[id];
        }
        Require(std::abs(sum - 1) < 1e-5 && actual[tokens[row]] > 0, "sample violates retained q distribution");
    }
}
static void LargeBatchTopP(int count, int vocab) {
    std::vector<float> input((size_t)count * vocab), temp(count, 1), ps(count);
    std::vector<int> ks(count, -1), tokens(count);
    for (int row = 0; row < count; ++row) {
        ps[row] = row % 4 == 0 ? 1.f : row % 4 == 1 ? .95f : row % 4 == 2 ? .8f : .5f;
        for (int id = 0; id < vocab; ++id) {
            // Sparse, broad and tied cutoffs exercise the shortcut and fallback
            // in the same batch, including rows above the tiled-softmax limit.
            input[(size_t)row * vocab + id] = row % 3 == 0
                ? (id < 73 ? 7.f - id * .13f : -20.f)
                : row % 3 == 1 ? std::sin(id * .071f)
                : (id < 128 ? 4.f : -20.f);
        }
    }
    Data logits(FLOAT32, {count, vocab}), probs(FLOAT32, {count, vocab});
    logits.Allocate(); std::memcpy(logits.cpuData, input.data(), input.size() * sizeof(float));
    logits.ToDevice(DataDevice::CUDA, std::vector<int>{0});
    probs.ToDevice(DataDevice::CUDA, std::vector<int>{0}, false); probs.Allocate(false);
    Require(FastllmCudaMtpSampleDraft((float *)logits.cudaData, (float *)probs.cudaData,
        temp.data(), ks.data(), ps.data(), tokens.data(), count, vocab), "large top-p failed");
    Data host(probs); host.ToDevice(DataDevice::CPU);
    for (int row = 0; row < count; ++row) {
        const float *x = input.data() + (size_t)row * vocab;
        const float *actual = (const float *)host.cpuData + (size_t)row * vocab;
        float maximum = *std::max_element(x, x + vocab);
        std::vector<double> expected(vocab), sorted;
        double total = 0;
        for (int id = 0; id < vocab; ++id) total += expected[id] = std::exp(double(x[id] - maximum));
        for (double &value : expected) value /= total;
        double threshold = 0;
        if (ps[row] < 1) {
            sorted = expected; std::sort(sorted.begin(), sorted.end(), std::greater<double>());
            double mass = 0;
            for (double value : sorted) { mass += value; if (mass >= ps[row]) { threshold = value; break; } }
        }
        total = 0;
        for (double value : expected) if (value >= threshold) total += value;
        double actualMass = 0;
        for (int id = 0; id < vocab; ++id) {
            double want = expected[id] >= threshold ? expected[id] / total : 0;
            Require(std::isfinite(actual[id]) && std::abs(actual[id] - want) < 2e-6,
                "large top-p differs from independent CPU distribution");
            actualMass += actual[id];
        }
        Require(std::abs(actualMass - 1) < 2e-5 && actual[tokens[row]] > 0,
            "large top-p mass or sampled support differs");
    }
    void *sampler = FastllmCudaMtpCreateDraftSamplerBatch(count, vocab, temp.data(), ks.data(), ps.data());
    Require(sampler, "persistent batch sampler creation failed");
    Data ids(FLOAT32, {2, count}); ids.ToDevice(DataDevice::CUDA, std::vector<int>{0}, false); ids.Allocate(false);
    Data chain(FLOAT32, {count, 3, vocab}), chainIds(FLOAT32, {2, count});
    chain.ToDevice(DataDevice::CUDA, {0}, false); chain.Allocate(true);
    chainIds.ToDevice(DataDevice::CUDA, {0}, false); chainIds.Allocate(false);
    auto sample = [&]() {
        for (int step = 0; step < 2; ++step) {
            Require(FastllmCudaMtpDraftSamplerRunBatch(sampler, (float *)logits.cudaData,
                (float *)probs.cudaData, (float *)ids.cudaData + step * count, step * 4),
                "persistent batch sample failed");
            Require(FastllmCudaMtpDraftSamplerRunBatchStrided(sampler, (float *)logits.cudaData,
                (float *)chain.cudaData + size_t(step) * vocab,
                (float *)chainIds.cudaData + step * count, step * 4, 3 * vocab),
                "strided batch sample failed");
        }
    };
    Require(FastllmCudaMtpDraftSamplerSetSeed(sampler), "persistent seed upload failed");
    sample();
    cudaGraph_t graph; cudaGraphExec_t exec;
    Require(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "sampler capture begin");
    sample();
    Require(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess, "sampler capture end");
    Require(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "sampler graph instantiate");
    std::vector<float> first, latest(count * 2);
    bool changed = false, independent = false;
    for (int repeat = 0; repeat < 20; ++repeat) {
        Require(FastllmCudaMtpDraftSamplerSetSeed(sampler), "replay seed upload failed");
        Require(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess, "sampler graph replay");
        Require(cudaMemcpy(latest.data(), ids.cudaData, latest.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "sampler IDs download");
        std::vector<float> stridedIds(latest.size());
        Require(cudaMemcpy(stridedIds.data(), chainIds.cudaData, latest.size() * sizeof(float),
                           cudaMemcpyDeviceToHost) == cudaSuccess, "strided IDs download");
        Require(stridedIds == latest, "strided probability storage changed RNG draws");
        for (int row = 0; row < count; ++row) for (int step = 0; step < 2; ++step) {
            int id = (int)latest[step * count + row];
            Require(id >= 0 && id < vocab && ((float *)host.cpuData)[(size_t)row * vocab + id] > 0,
                "graph sample outside retained distribution");
        }
        if (repeat == 0) first = latest;
        else changed |= first != latest;
        for (int row = 0; row < count; ++row) independent |= latest[row] != latest[count + row];
    }
    Require(changed && independent, "graph captured a constant seed or reused draw offsets");
    Data replay(probs); replay.ToDevice(DataDevice::CPU);
    Data chainHost(chain); chainHost.ToDevice(DataDevice::CPU);
    for (int row = 0; row < count; ++row) for (int step = 0; step < 3; ++step)
        for (int id = 0; id < vocab; ++id) {
            float want = step < 2 ? ((float *)replay.cpuData)[size_t(row) * vocab + id] : 0;
            Require(((float *)chainHost.cpuData)[(size_t(row) * 3 + step) * vocab + id] == want,
                    "strided q differs or overwrote adjacent chain storage");
        }
    for (size_t i = 0; i < input.size(); ++i)
        Require(std::abs(((float *)replay.cpuData)[i] - ((float *)host.cpuData)[i]) < 2e-6,
            "graph proposal distribution differs");
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); FastllmCudaMtpDestroyDraftSampler(sampler);
}
static void FusedBatchSampling(int count, int vocab, int steps) {
    const int words = (vocab + 31) / 32, stride = (steps + 1) * vocab;
    Data base = BF({1, count * steps, vocab}, 93), bias = BF({1, count, vocab}, 31);
    Data mask(INT32, {count, words}); mask.Allocate();
    for (int i = 0; i < count * words; ++i) ((uint32_t *)mask.cpuData)[i] = 0xeeeeeeeeu;
    mask.ToDevice(DataDevice::CUDA, {0});
    auto allocate = [&](Data &data, const std::vector<int> &dims) {
        data.dataType = FLOAT32; data.Resize(dims); data.ToDevice(DataDevice::CUDA, {0}); data.Allocate(true);
    };
    Data reference, fused, referenceIds, fusedIds, logits;
    allocate(reference, {count, steps + 1, vocab}); allocate(fused, reference.dims);
    allocate(referenceIds, {steps, count}); allocate(fusedIds, referenceIds.dims);
    std::vector<float> temperatures(count, 1.f), ps(count, 1.f);
    std::vector<int> ks(count, 0);
    void *sampler = FastllmCudaMtpCreateDraftSamplerBatch(count, vocab, temperatures.data(), ks.data(), ps.data());
    Require(sampler && FastllmCudaMtpDraftSamplerSetSeed(sampler), "fused sampler initialization");
    auto body = [&]() {
        for (int step = 0; step < steps; ++step) {
            FastllmCudaNaiveBatchDraftSamplingLogits(base, bias, mask, logits, step, steps);
            Require(FastllmCudaMtpDraftSamplerRunBatchStrided(sampler, (float *)logits.cudaData,
                (float *)reference.cudaData + size_t(step) * vocab,
                (float *)referenceIds.cudaData + size_t(step) * count, step * 4, stride), "reference sampler");
            Require(FastllmCudaMtpDraftSamplerRunBF16BiasBatch(sampler, base.cudaData, bias.cudaData,
                (const uint32_t *)mask.cudaData, step, steps, (float *)fused.cudaData + size_t(step) * vocab,
                (float *)fusedIds.cudaData + size_t(step) * count, step * 4, stride), "fused sampler");
        }
    };
    body();
    cudaGraph_t graph; cudaGraphExec_t exec;
    Require(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "fused capture begin");
    body();
    Require(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess, "fused capture end");
    Require(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "fused graph instantiate");
    for (int replay = 0; replay < 3; ++replay) {
        for (int row = 0; row < count; ++row) temperatures[row] = .3f + .2f * ((row + replay) % 6);
        Require(FastllmCudaMtpDraftSamplerSetParameters(sampler, count, temperatures.data(), ks.data(), ps.data()) &&
                FastllmCudaMtpDraftSamplerSetSeed(sampler), "fused replay parameters");
        Require(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess, "fused graph replay");
        Data a(reference), b(fused), ai(referenceIds), bi(fusedIds);
        a.ToDevice(DataDevice::CPU); b.ToDevice(DataDevice::CPU);
        ai.ToDevice(DataDevice::CPU); bi.ToDevice(DataDevice::CPU);
        Require(std::memcmp(a.cpuData, b.cpuData, a.GetBytes()) == 0, "fused softmax changed proposal probabilities");
        Require(std::memcmp(ai.cpuData, bi.cpuData, ai.GetBytes()) == 0, "fused softmax changed RNG draws");
        for (int row = 0; row < count; ++row) for (int i = 0; i < vocab; ++i)
            Require(((float *)b.cpuData)[(size_t(row) * (steps + 1) + steps) * vocab + i] == 0,
                    "fused probability storage overwrote chain padding");
    }
    // Filtered and invalid calls preserve the existing generic path.
    std::fill(ps.begin(), ps.end(), .95f);
    Require(FastllmCudaMtpDraftSamplerSetParameters(sampler, count, temperatures.data(), ks.data(), ps.data()), "fused fallback parameters");
    Require(!FastllmCudaMtpDraftSamplerRunBF16BiasBatch(sampler, base.cudaData, bias.cudaData,
        (const uint32_t *)mask.cudaData, 0, steps, (float *)fused.cudaData,
        (float *)fusedIds.cudaData, 0, stride), "fused sampler accepted filtered distribution");
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); FastllmCudaMtpDestroyDraftSampler(sampler);
    std::cout << "FUSED PROPOSAL PASS rows=" << count << " vocab=" << vocab << " steps=" << steps << std::endl;
}
static void DirectDraftProbabilities(int rows, int vocab, int stride) {
    Data logits = BF({rows, vocab}, 127);
    ToDataType(logits, FLOAT32);
    auto allocate = [](Data &v, const std::vector<int> &shape) {
        v.dataType = FLOAT32; v.Resize(shape); v.ToDevice(DataDevice::CUDA, {0}, false); v.Allocate(true);
    };
    Data reference, direct, refIds, ids;
    allocate(reference, {rows, vocab}); allocate(direct, {rows, stride});
    allocate(refIds, {rows}); allocate(ids, {rows});
    std::vector<float> temperatures(rows, 1.f), ps(rows, 1.f);
    std::vector<int> ks(rows, 0);
    auto *sampler = FastllmCudaMtpCreateDraftSamplerBatch(rows, vocab, temperatures.data(), ks.data(), ps.data());
    Require(sampler != nullptr, "direct probability sampler");
    auto run = [&]() {
        // Overlapping input/output exercises the original staged normalization.
        Require(cudaMemcpyAsync(reference.cudaData, logits.cudaData, logits.GetBytes(), cudaMemcpyDeviceToDevice,
                cudaStreamPerThread) == cudaSuccess, "restore reference logits");
        Require(FastllmCudaMtpDraftSamplerRunBatchStrided(sampler, (float *)reference.cudaData,
                (float *)reference.cudaData, (float *)refIds.cudaData, 4, vocab), "staged probabilities");
        Require(FastllmCudaMtpDraftSamplerRunBatchStrided(sampler, (float *)logits.cudaData,
                (float *)direct.cudaData, (float *)ids.cudaData, 4, stride), "direct probabilities");
    };
    run();
    void *graph = nullptr, *exec = nullptr;
    Require(FastllmCudaGraphBeginCapture(), "direct probability capture"); run();
    Require(FastllmCudaGraphEndCapture(&graph) && FastllmCudaGraphInstantiate(graph, &exec), "direct probability graph");
    for (int replay = 0; replay < 3; ++replay) {
        for (int row = 0; row < rows; ++row) temperatures[row] = .4f + .1f * (row + replay);
        Require(FastllmCudaMtpDraftSamplerSetParameters(sampler, rows, temperatures.data(), ks.data(), ps.data()) &&
                FastllmCudaMtpDraftSamplerSetSeed(sampler) && FastllmCudaGraphLaunch(exec), "direct probability replay");
        Data actual(direct), expected(reference), a(ids), e(refIds);
        for (auto *v : {&actual, &expected, &a, &e}) v->ToDevice(DataDevice::CPU);
        Require(!std::memcmp(a.cpuData, e.cpuData, a.GetBytes()), "direct sampling changed RNG draws");
        for (int row = 0; row < rows; ++row) {
            const float *q = (const float *)actual.cpuData + size_t(row) * stride;
            Require(!std::memcmp(q, (float *)expected.cpuData + size_t(row) * vocab, vocab * sizeof(float)),
                    "direct probabilities differ");
            double sum = 0; for (int i = 0; i < vocab; ++i) sum += q[i];
            Require(std::abs(sum - 1.) < 1e-5, "invalid direct probability mass");
            for (int i = vocab; i < stride; ++i) Require(q[i] == 0, "direct probability padding overwritten");
        }
    }
    FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph); FastllmCudaMtpDestroyDraftSampler(sampler);
}

static void DraftReplayInputs() {
    const int capacity = 259, vocab = 17;
    std::vector<float> anchors(capacity), temperatures(capacity, 1), ps(capacity, 1);
    std::vector<int> ks(capacity, 0);
    Data ids(FLOAT32, {capacity}), sampled(FLOAT32, {capacity}), q(FLOAT32, {capacity, vocab});
    Data logits(FLOAT32, {capacity, vocab});
    logits.Allocate();
    for (size_t i = 0; i < logits.Count(0); ++i) ((float *)logits.cpuData)[i] = (i % vocab) * 0.125f;
    for (Data *data : {&ids, &sampled, &q, &logits}) {
        data->ToDevice(CUDA, std::vector<int>{0}); data->Allocate(false);
    }
    auto *sampler = FastllmCudaMtpCreateDraftSamplerBatch(capacity, vocab, temperatures.data(), ks.data(), ps.data());
    for (int rows : {capacity, 1, 129}) {
        for (int i = 0; i < rows; ++i) {
            anchors[i] = (i * 17 + rows) % 251;
            temperatures[i] = 0.5f + (i % 5) * 0.25f;
        }
        Require(FastllmCudaMtpPrepareDraftReplay(sampler, (float *)ids.cudaData, rows, anchors.data(), temperatures.data()),
                "prepare draft replay inputs");
        auto sample = [&] {
            Require(FastllmCudaMtpDraftSamplerRunBatch(sampler, (float *)logits.cudaData,
                (float *)q.cudaData, (float *)sampled.cudaData, 0), "sample replay rows");
            std::vector<float> values(size_t(rows) * vocab);
            FastllmCudaCopyFromDeviceToHost(values.data(), q.cudaData, values.size() * sizeof(float));
            return values;
        };
        auto actual = sample();
        std::vector<float> published(rows);
        FastllmCudaCopyFromDeviceToHost(published.data(), ids.cudaData, rows * sizeof(float));
        Require(std::equal(published.begin(), published.end(), anchors.begin()), "replay anchors differ");
        Require(FastllmCudaMtpDraftSamplerSetParameters(sampler, rows, temperatures.data(), ks.data(), ps.data()),
                "reference draft replay parameters");
        Require(actual == sample(), "replay changed proposal probabilities");
    }
    FastllmCudaMtpDestroyDraftSampler(sampler);
}

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
        ApplyDeviceMap({{"cuda:0", 1}}, 1, 1);
#ifndef USE_ROCM
        if (FastllmCudaRuntimeArch() >= 80) ShardedProjection();
#endif
        for (int count : {1, 3, 8, 40, 65}) LargeBatchTopP(count, 65536);
        LargeBatchTopP(8, 152576);
        for (int count : {2, 8, 40}) for (int vocab : {7, 257, 16385}) BatchSampling(count, vocab);
        DraftReplayInputs();
        DirectDraftProbabilities(1, 152576, 7 * 152576);
        DirectDraftProbabilities(3, 65537, 65537);
        for (int steps : {1, 3, 5, 7}) FusedBatchSampling(33, 257, steps);
        FusedBatchSampling(65, 16385, 3);
        FusedBatchSampling(1, 65536, 3);
        FusedBatchSampling(2, 65540, 3);
        FusedBatchSampling(32, 65536, 3);
        FusedBatchSampling(33, 65536, 3);
        FusedBatchSampling(64, 65537, 3);
        FusedBatchSampling(40, 262145, 1);
        FusedBatchSampling(256, 152576, 3);
        int checks = 0;
        // The unchanged two-row GEMV is an exact oracle for the new one-row
        // layout, including bias conversion, tail output tiles and cancellation.
        for (int outputs : {1, 7, 8, 9, 255, 513, 16383, 16384, 16385, 19072, 152576}) {
            Data x = BF({1, 256}, 71);
            Data twice, bias = BF({outputs}, 31);
            ToDataType(bias, FLOAT32);
            Cat(x, x, 0, twice);
            for (bool withBias : {false, true}) {
                Data w = BF({outputs, 256}, outputs);
                Data actual, reference;
                Linear(x, w, withBias ? bias : Data(), actual);
                Linear(twice, w, withBias ? bias : Data(), reference);
                auto a = Bits(actual), b = Bits(reference);
                Require(std::equal(a.begin(), a.end(), b.begin()), "small-K GEMV differs from multirow");
                ++checks;
            }
        }
        for (int vocab : {1, 7, 255, 256, 257, 1023, 1025, 152576}) {
            for (int pattern = 0; pattern < 5; ++pattern) {
                Data base(BFLOAT16, {1, 2, vocab}), bias(BFLOAT16, {1, 1, vocab});
                base.Allocate(); bias.Allocate();
                for (int i = 0; i < vocab; ++i) {
                    float a = std::sin(i * .137f), b = std::cos(i * .213f);
                    if (pattern == 1) { a = -1; b = 0; if (i == 1 || i == 2 || i == 256) a = 2; }
                    if (pattern == 2) { a = std::numeric_limits<float>::quiet_NaN(); b = 0; }
                    if (pattern == 3) { a = -std::numeric_limits<float>::infinity(); b = 0; }
                    if (pattern == 4) { a = i % 7 ? 0 : std::numeric_limits<float>::infinity(); b = 0; }
                    ((uint16_t *)base.cpuData)[i] = Float32ToBFloat16RNEBits(a);
                    ((uint16_t *)base.cpuData)[vocab + i] = Float32ToBFloat16RNEBits(-a);
                    ((uint16_t *)bias.cpuData)[i] = Float32ToBFloat16RNEBits(b);
                }
                base.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                bias.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                Data ids(FLOAT32, {1, 3}, {0, 0, 0}), partial;
                ids.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                for (int row = 0; row < 2; ++row) {
                    Data logits, top;
                    Split(base, 1, row, row + 1, logits);
                    AddTo(logits, bias); ToDataType(logits, FLOAT32); TopK(logits, top, 1);
                    top.ToDevice(DataDevice::CPU);
                    FastllmCudaNaiveDraftArgmax(base, bias, row, partial, ids);
                    Data host(ids); host.ToDevice(DataDevice::CPU);
                    Require(((float *)host.cpuData)[row + 1] == ((float *)top.cpuData)[0], "fused argmax differs from Top1");
                    auto maskBits = std::make_shared<std::vector<uint32_t>>((vocab + 31) / 32, ~uint32_t(0));
                    for (int i = 0; i < vocab; ++i)
                        if ((i + row) % 3 == 0) (*maskBits)[i / 32] &= ~(uint32_t(1) << (i % 32));
                    Data mask(INT32, {(int)maskBits->size()});
                    mask.Allocate();
                    std::memcpy(mask.cpuData, maskBits->data(), maskBits->size() * sizeof(uint32_t));
                    mask.ToDevice(DataDevice::CUDA, std::vector<int>{0});
                    GenerationConfig config; config.tool_call_token_mask = maskBits;
                    ApplyToolTokenMask(logits, 0, config);
                    Data fused;
                    FastllmCudaNaiveDraftSamplingLogits(base, bias, mask, row, fused);
                    fused.ToDevice(DataDevice::CPU); logits.ToDevice(DataDevice::CPU);
                    for (int i = 0; i < vocab; ++i) {
                        float a = ((float *)fused.cpuData)[i], b = ((float *)logits.cpuData)[i];
                        Require((std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof(float)) == 0,
                                "fused sampling logits changed BF16 rounding or mask");
                    }
                    checks += 2;
                }
            }
        }
        for (int rows : {1, 5, 8}) {
            std::vector<Data> sources;
            for (int i = 0; i < 8; ++i) sources.push_back(BF({1, 8, 257}, i * 91));
            std::vector<const Data *> pointers;
            Data reference;
            for (auto &x : sources) {
                pointers.push_back(&x);
                Data slice, joined; Split(x, 1, 0, rows, slice);
                if (reference.dims.empty()) Copy(slice, reference);
                else { Cat(reference, slice, -1, joined); Copy(joined, reference); }
            }
            Data output;
            Require(FastllmCudaNaiveDraftConcat(pointers, rows, output), "concat fast path rejected valid inputs");
            Require(Bits(output) == Bits(reference), "concat changed feature order");
            Require(!FastllmCudaNaiveDraftConcat(pointers, 9, output), "concat accepted an invalid row count");
            ++checks;
        }
        for (int width : {256, 257}) {
            Data x = BF({1, 300, width}, 17), y = BF({1, 300, width}, 73), output;
            auto xb = Bits(x), yb = Bits(y);
            std::vector<int> selected;
            decltype(xb) expected;
            for (int i = 0; i < 289; ++i) {
                int row = i * 7 % 300;
                selected.push_back(row);
                for (const auto *values : {&xb, &yb})
                    expected.insert(expected.end(), values->begin() + row * width, values->begin() + (row + 1) * width);
            }
            Require(FastllmCudaNaiveDraftConcatRows({&x, &y}, 300, selected, output) &&
                Bits(output) == expected, "selected draft context rows differ across chunks");
            Data sampling = BF({1, int(selected.size()), width * 2}, 11);
            auto address = sampling.cudaData;
            Require(FastllmCudaNaiveGatherDraftLogits({&x, &y}, {0, 0}, 300, selected, sampling) &&
                sampling.cudaData == address && Bits(sampling) == expected, "draft head changed sampling storage or rows");
            Require(!FastllmCudaNaiveGatherDraftLogits({&x, &y}, {0, 0}, 300, {1}, sampling) &&
                Bits(sampling) == expected, "invalid sampling view changed output");
            Require(!FastllmCudaNaiveDraftConcatRows({&x, &y}, 300, {300}, output) &&
                Bits(output) == expected, "invalid draft context row changed output");
            ++checks;
        }
        {
            // The second grid starts inside a four-row group. Its address must
            // retain the group phase and the non-zero starting offset.
            constexpr int count = 65539, rows = 2 + (count / 4 + 1) * 7;
            Data x = BF({1, rows, 1}, 37), output;
            const auto values = Bits(x);
            std::vector<int> selected(count);
            std::vector<uint16_t> expected(count);
            for (int i = 0; i < count; ++i) {
                selected[i] = 2 + (i / 4) * 7 + i % 4;
                expected[i] = values[selected[i]];
            }
            Require(FastllmCudaNaiveDraftConcatRows({&x}, rows, selected, output) &&
                Bits(output) == expected, "strided draft rows changed at the CUDA grid boundary");
            ++checks;
        }
        {
            Data padded = BF({1, 8, 258}, 31), output = BF({1, 1, 7}, 17);
            // A view keeps the 258-element row stride while exposing only 257
            // columns. The dense fast path must reject it without touching output.
            padded.dims[2] = 257;
            auto before = Bits(output);
            Require(!FastllmCudaNaiveDraftConcat({&padded}, 5, output), "concat accepted padded rows");
            Require(output.dims == std::vector<int>({1, 1, 7}) && Bits(output) == before,
                    "concat fallback changed output");
            ++checks;
        }
        std::cout << "DRAFT OPS PASS checks=" << checks << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
