#include "utils/kernel_registry.h"
#include "utils/host_nvfp4.h"
#include "utils/hybrid_moe.h"
#include "fastllm.h"
#include "moe_cache_config.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-moe-prefetch.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/cuda/host-nvfp4-graph.h"
#include "devices/cuda/fastllm-cuda-moe-cache-stats.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "gguf.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "../../src/devices/cuda/moe/fastllm-moe-gguf-restore.cuh"
#include "../../src/devices/cuda/moe/fastllm-moe-gguf-resident.h"
#include "../../src/devices/cuda/fastllm-gguf-mmvq-dispatch.cuh"
#include "../../src/devices/cuda/gguf_mmq/fastllm-gguf-w8a8.h"
#include "cuda_delayed_down_upload.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>
#include <thread>
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#include "devices/cpu/computeutils.h"
namespace fastllm { void RegisterNumas(Data *, std::string); }
#endif

static void Require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static void Cuda(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> static T Cast(float f) { return T(f); }
static void Gpu(fastllm::Data &d) { d.dataDevice = fastllm::CUDA; d.dataDeviceIds = {0}; d.Allocate(false); }

static void AllocateExpertPages(fastllm::PagedCacheManager &pool, int device = 0, int pages = 16) {
    fastllm::SetMoeCudaCacheReserve(device, 0);
    pool.dataType = fastllm::FLOAT16;
    pool.UpdateUnitSize();
    pool.directMemory = true;
    pool.ToDevice(fastllm::CUDA, {device}, false);
    pool.Resize({pages, 128, 16, 256});
    pool.AllocatePages();
    pool.SetMaxPages(pages);
}

static std::unique_ptr<fastllm::Data> Weight(ggml_type type, int rows, int cols, int seed,
                                             bool ordinaryGGUF = false, float blockScale = 0) {
    const auto dtype = type == GGML_TYPE_F32 ? fastllm::FLOAT32 :
        type == GGML_TYPE_F16 ? fastllm::FLOAT16 : type == GGML_TYPE_BF16 ? fastllm::BFLOAT16 : fastllm::DATA_GGUF_FORMAT;
    auto d = std::make_unique<fastllm::Data>(ordinaryGGUF ? fastllm::DATA_GGUF_FORMAT : dtype);
    d->isGGUFData = true;
    d->ggmlType = type; d->Resize({rows, cols}); d->Allocate(false);
    unsigned state = 937 + seed;
    for (size_t i = 0; i < d->GetBytes(); ++i) {
        state = state * 1664525U + 1013904223U;
        d->cpuData[i] = state >> 24;
    }
    const size_t size = ggml_type_size(type);
    if (blockScale == 0) {
        blockScale = 0.00390625f * (1 + seed % 3);
        // IQ4_XS adds a signed 6-bit subscale. Keep the fixture within FP16 range.
        if (type == GGML_TYPE_IQ4_XS) blockScale /= 32;
    }
    const uint16_t scale = __half_as_ushort(__float2half_rn(blockScale));
    for (size_t b = 0; b < d->GetBytes() / size; ++b) {
        uint8_t *p = d->cpuData + b * size;
        if (type == GGML_TYPE_F32) { float f = float(int(state % 17) - 8) / 128; std::memcpy(p, &f, 4); }
        else if (type == GGML_TYPE_BF16) { uint16_t bf = 0x3b80; std::memcpy(p, &bf, 2); }
        else if (type == GGML_TYPE_IQ1_M) {
            // IQ1_M distributes its FP16 scale among the top nibbles of four words.
            auto *q = reinterpret_cast<block_iq1_m *>(p);
            uint16_t scales[4]; std::memcpy(scales, q->scales, sizeof(scales));
            for (int i = 0; i < 4; ++i) scales[i] = (scales[i] & 0xfff) | ((scale >> (4 * i)) & 15) << 12;
            std::memcpy(q->scales, scales, sizeof(scales));
        } else {
            std::memcpy(p, &scale, 2);
            if (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q2_K ||
                type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) std::memcpy(p + 2, &scale, 2);
        }
        if (type == GGML_TYPE_Q2_K) {
            auto *q = reinterpret_cast<block_q2_K *>(p); q->d = scale; q->dmin = scale;
        } else if (type == GGML_TYPE_Q3_K) reinterpret_cast<block_q3_K *>(p)->d = scale;
        else if (type == GGML_TYPE_Q6_K) reinterpret_cast<block_q6_K *>(p)->d = scale;
    }
    return d;
}

static std::vector<float> Decode(const fastllm::Data &w) {
    std::vector<float> result(w.dims[0] * w.dims[1]);
    auto type = static_cast<ggml_type>(w.ggmlType);
    if (type == GGML_TYPE_F32) std::memcpy(result.data(), w.cpuData, result.size() * 4);
    else if (type == GGML_TYPE_Q8_1) {
        auto *q = reinterpret_cast<const block_q8_1 *>(w.cpuData);
        for (size_t c = 0; c < result.size(); ++c) result[c] = __half2float(__ushort_as_half(q[c / 32].d)) * q[c / 32].qs[c % 32];
    } else {
        auto convert = ggml_type_to_float(type);
        Require(convert != nullptr, "CPU fixture decoder missing");
        const size_t stride = ggml_row_size(type, w.dims[1]);
        for (int row = 0; row < w.dims[0]; ++row)
            convert(w.cpuData + row * stride, result.data() + row * w.dims[1], w.dims[1]);
    }
    for (float f : result) Require(std::isfinite(f), "nonfinite fixture");
    return result;
}

// Independent CPU activation quantizer: serial max and round-away-from-zero,
// with an FP16 block scale. Compare GPU dots to decoded GGUF, not GPU unpackers.
template<class T> static std::vector<float> Q8Reference(const T *values, int count) {
    std::vector<float> result(count);
    for (int b = 0; b < count; b += 32) {
        float maximum = 0;
        for (int c = 0; c < 32; ++c) maximum = std::max(maximum, std::fabs(float(values[b+c])));
        const float scale = maximum/127.0f;
        const float stored = __half2float(__float2half_rn(scale));
        for (int c = 0; c < 32; ++c)
            result[b+c] = maximum == 0 ? 0 : std::round(float(values[b+c])/scale)*stored;
    }
    return result;
}

// Expected arithmetic, independent of the device admission/dispatch code.
// Decode/verifier can quantize either projection; large resident batches use MMQ.
struct ReferenceStages { bool gate, down; };
static ReferenceStages ExpectedStages(ggml_type gate, ggml_type down, int rows, bool resident = false) {
    if (resident && rows > 32) return {true, true};
    auto supported = [](ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_0: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: return true;
            default: return false;
        }
    };
    return {supported(gate), supported(down)};
}

template<class T> static void CheckReference(ggml_type type, fastllm::DataType dtype,
        int pass, int batch, int hidden, int inter, int topk,
        const std::vector<std::vector<float>> &decoded,
        const std::vector<T> &x, const std::vector<float> &score,
        const std::vector<int32_t> &routes, const std::vector<T> &actual, bool gateQ8, bool downQ8,
        const std::vector<T> &actualGate = {}, const std::vector<float> &groupedQ8 = {}) {
        // MMQ changes the FP32 reduction order. A tiny activation difference
        // can cross a Q8 rounding boundary, so validate both stages separately:
        // CPU gate/up + SwiGLU, then CPU down using the validated GPU activation.
        const size_t gateSize = size_t(batch) * topk * inter;
        Require(actualGate.empty() || actualGate.size() == gateSize, "gate size mismatch");
        Require(groupedQ8.empty() || (downQ8 && inter % 32 == 0 && groupedQ8.size() == gateSize),
                "invalid grouped Q8 reference");
        const float gateTolerance = dtype == fastllm::FLOAT32 ? 0.0001f : dtype == fastllm::FLOAT16 ? 0.002f : 0.02f;
        std::vector<float> expected(batch * hidden), magnitude(batch * hidden);
        for (int r = 0; r < batch; ++r) for (int k = 0; k < topk; ++k) {
            const int e = routes[r * topk + k];
            if (e < 0 || e >= int(decoded.size()/2)) {
                if (!actualGate.empty()) for (int i = 0; i < inter; ++i)
                    Require(float(actualGate[(r*topk+k)*inter+i]) == 0, "invalid route retained an activation");
                continue;
            }
            const auto &gu = decoded[2 * e], &down = decoded[2 * e + 1];
            std::vector<float> inputQ8;
            if (gateQ8) inputQ8 = Q8Reference(x.data() + r*hidden, hidden);
            std::vector<T> activated(inter);
            for (int i = 0; i < inter; ++i) {
                double g = 0, u = 0, gMagnitude = 0, uMagnitude = 0;
                for (int c = 0; c < hidden; ++c) {
                    const double value = gateQ8 ? inputQ8[c] : float(x[r*hidden+c]);
                    const double gt = (gateQ8 ? gu[i*hidden+c] : float(Cast<T>(gu[i*hidden+c]))) * value;
                    const double ut = (gateQ8 ? gu[(i+inter)*hidden+c] : float(Cast<T>(gu[(i+inter)*hidden+c]))) * value;
                    g += gt; u += ut;
                    gMagnitude += std::fabs(gt); uMagnitude += std::fabs(ut);
                }
                const float gf = float(Cast<T>(float(g))), uf = float(Cast<T>(float(u)));
                activated[i] = Cast<T>(gf / (1 + std::exp(-gf)) * uf);
                if (!actualGate.empty()) {
                    const T observed = actualGate[(r*topk+k)*inter+i];
                    // A nearly cancelled dot can be amplified by the other
                    // SwiGLU factor. Bound FP32 reduction error in the two
                    // dots before comparing their nonlinear product.
                    const double allowed = gateTolerance*std::max(1.0f, std::fabs(float(activated[i]))) +
                        8*std::numeric_limits<float>::epsilon() *
                        (std::fabs(uf)*gMagnitude + std::fabs(gf)*uMagnitude);
                    if (!std::isfinite(float(observed)) ||
                        std::fabs(float(observed)-float(activated[i])) > allowed)
                        std::fprintf(stderr, "gate type=%d dtype=%d pass=%d row=%d route=%d col=%d g=%g u=%g expected=%g actual=%g\n",
                            type, dtype, pass, r, k, i, gf, uf, float(activated[i]), float(observed));
                    Require(std::isfinite(float(observed)) &&
                        std::fabs(float(observed)-float(activated[i])) <= allowed,
                        "GGUF grouped gate/up disagrees with CPU decoded reference");
                    activated[i] = observed;
                }
            }
            std::vector<float> midQ8;
            if (!groupedQ8.empty()) {
                // A fused MMQ gate leaves only Q8 in scratch. Check each
                // decoded value within half a quantization step plus FP16
                // scale rounding, then independently project that exact Q8.
                auto first = groupedQ8.begin() + (r * topk + k) * inter;
                midQ8.assign(first, first + inter);
                for (int b = 0; b < inter; b += 32) {
                    float peak = 0;
                    for (int i = b; i < b + 32; ++i) peak = std::max(peak, std::fabs(float(activated[i])));
                    const float rounding = peak * (0.5f / 127 + 0.0005f) + 127 * 0x1p-25f;
                    for (int i = b; i < b + 32; ++i)
                        Require(std::fabs(midQ8[i] - float(activated[i])) <= rounding + gateTolerance * std::max(1.f, peak),
                                "grouped Q8 activation disagrees with decoded gate/up");
                }
            } else if (downQ8) midQ8 = Q8Reference(activated.data(), inter);
            for (int h = 0; h < hidden; ++h) {
                double sum = 0;
                for (int c = 0; c < inter; ++c)
                    sum += double(downQ8 ? down[h*inter+c] : float(Cast<T>(down[h*inter+c]))) *
                        (downQ8 ? midQ8[c] : float(activated[c]));
                volatile float weighted = float(Cast<T>(float(sum))) * score[r * topk + k];
                expected[r * hidden + h] += weighted;
                magnitude[r * hidden + h] += std::fabs(weighted);
            }
        }
        const float tolerance = dtype == fastllm::FLOAT32 ? 0.0001f : dtype == fastllm::FLOAT16 ? 0.003f : 0.025f;
        for (size_t i = 0; i < actual.size(); ++i) {
            const float reference = float(Cast<T>(expected[i])), observed = float(actual[i]);
            if (!std::isfinite(observed) || std::fabs(reference - observed) > tolerance * std::max(1.0f, magnitude[i])) {
                std::fprintf(stderr, "type=%d dtype=%d pass=%d i=%zu expected=%g actual=%g\n", type, dtype, pass, i, reference, observed);
                throw std::runtime_error("GGUF cache disagrees with CPU decoded reference");
            }
        }
}

template<class T> static void Run(ggml_type type, fastllm::DataType dtype, int batch = 1,
                                  bool compact = false, bool elastic = false) {
    const int hidden = 256, inter = 256, experts = elastic ? 128 : 24, topk = 10;
    std::vector<std::unique_ptr<fastllm::Data>> owned;
    std::vector<fastllm::Data *> tables[2];
    std::vector<std::vector<float>> decoded[2];
    FastllmCudaMoeCacheLayer layers[2];
    size_t stride = 0;
    for (int layer = 0; layer < 2; ++layer) {
        const int intermediate = layer == 0 ? inter : inter * 2;
        tables[layer].resize(2 * (experts + 1), nullptr);
        for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
            ggml_type format = layer == 0 ? (part == 0 ? type : GGML_TYPE_Q2_0) : (part == 0 ? GGML_TYPE_IQ2_XS : type);
            auto weight = Weight(format, part == 0 ? intermediate * 2 : hidden, part == 0 ? hidden : intermediate, e * 11 + part + layer * 5);
            decoded[layer].push_back(Decode(*weight));
            tables[layer][2 * (e + 1) + part] = weight.get(); owned.push_back(std::move(weight));
        }
        const size_t gate = tables[layer][2]->GetBytes(), down = tables[layer][3]->GetBytes();
        stride = std::max(stride, ((gate + 15) / 16 * 16 + down + 127) / 128 * 128);
        layers[layer] = {tables[layer].data(), int(tables[layer].size())};
    }
    fastllm::SetMoeCudaCacheBytes((compact ? 32 : 16) * stride);
    fastllm::WeightMap model;
    fastllm::PagedCacheManager pool;
    std::vector<int> pages;
    if (elastic) {
        AllocateExpertPages(pool, 0, 48);
        auto &key = model.weight["gate"];
        key.FakeFrom(*tables[0][2], 0);
        key.Resize(tables[0][2]->dims);
        tables[0][2] = &key;
    }
    if (type == GGML_TYPE_F32) {
        tables[0][2]->isGGUFData = false;
        Require(!FastllmCudaPrepareMoeCache(layers, 2), "unmarked native floating expert admitted as GGUF");
        tables[0][2]->isGGUFData = true;
    }
    // This fixture exercises an independent snapshot. A registration callback
    // now means borrowing real NUMA shards, covered by --shared-weights.
    Require(FastllmCudaPrepareMoeCache(layers, 2), "GGUF prepare failed");
    // Original host tensors can be repacked after preparation without changing the snapshot.
    for (auto &w : owned) std::memset(w->cpuData, 0, w->GetBytes());
    fastllm::Data input(dtype, {batch, hidden}), ids(fastllm::INT32, {batch, topk});
    fastllm::Data scores(fastllm::FLOAT32, {batch, topk}), gate, output;
    Gpu(input); Gpu(ids); Gpu(scores);
    std::vector<T> x(batch * hidden);
    std::vector<float> score(batch * topk);
    // Include non-grid values, negative extrema and a whole zero Q8 block.
    for (int i = 0; i < batch * hidden; ++i)
        x[i] = Cast<T>(i%hidden >= 32 && i%hidden < 64 ? 0 :
            0.47f * std::sin(float(i)*0.713f) + 0.031f * std::cos(float(i)*1.37f));
    for (int i = 0; i < batch * topk; ++i) score[i] = (i % 3 == 0 ? -1 : 1) * float(i % 7 + 1) / 32;
    Cuda(cudaMemcpy(input.cudaData, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(scores.cudaData, score.data(), score.size() * 4, cudaMemcpyHostToDevice));
    uint64_t stats[5];
    cudaGraph_t graph[2]{}; cudaGraphExec_t exec[2]{};
    auto launch = [&](int layer) {
        Require(FastllmCudaMergeMOECache(input, gate, output, tables[layer].data(), tables[layer].size(),
            static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk), "GGUF compute failed");
    };
    uint64_t fixed = 0, generation = 0;
    for (int pass = 0; pass < (elastic ? 12 : 9); ++pass) {
        // Both graphs have already captured the original partitions.
        // Replay them after moving partition 1, reclaiming, and lending again.
        if (pool.pageLoan && pass >= 6 && pass % 2 == 0) {
            if (pass == 6) FastllmCudaShareMoePages(model, {&pool});
            if (pass == 8) {
                pool.ExtendPageIndices(pages, pool.maxPages);
                Cuda(cudaMemset(pool.cudaData, 0x5a, pool.GetBytes()));
            }
            if (pass == 10) {
                pool.ReleasePageIndices(pages);
                pages.clear();
                pool.RelendFreePages();
            }
            Require(fastllm_moe_cuda_cache_stats(0, stats, false) &&
                (pages.empty() ? stats[3] == stats[4] : stats[3] == fixed), "mixed GGUF slot bounds");
            std::vector<std::vector<fastllm::Data *>> weights{tables[0], tables[1]};
            FastllmCudaResidentExperts view;
            Require(FastllmCudaGetResidentExperts(weights, 2, topk, view) == pages.empty(),
                    "resident dispatch did not follow the KV loan");
            if (pages.empty()) {
                Require(view.generation > generation, "resident graph reused a stale pointer table");
                generation = view.generation;
                for (int t = 0; t < 2; ++t) for (size_t i = 2; i < weights[t].size(); ++i) {
                    auto *v = (*view.layers[t])[i];
                    Require(v->cudaDataBorrowed && v->cudaData && v->ggmlType == weights[t][i]->ggmlType,
                            "missing or converted resident expert");
                }
                FastllmCudaRestoreHybridExperts(weights, 2);
            }
        }
        const int layer = pass < 2 ? 0 : pass % 2;
        std::vector<int32_t> routes(batch * topk);
        for (int r = 0; r < batch; ++r) for (int k = 0; k < topk; ++k)
            routes[r * topk + k] = pass < 2 ? k : (pass * 7 + k + r * 3) % experts;
        if (pass == 8) { routes[0] = -1; routes[1] = experts; routes[3] = routes[2]; }
        Cuda(cudaMemcpy(ids.cudaData, routes.data(), routes.size() * 4, cudaMemcpyHostToDevice));
        if (pass == 0) Require(fastllm_moe_cuda_cache_stats(0, stats, true), "stats reset failed");
        if (pass < 4) launch(layer);
        else {
            if (!exec[layer]) {
                Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                launch(layer); Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph[layer]));
                Cuda(cudaGraphInstantiate(&exec[layer], graph[layer], nullptr, nullptr, 0));
            }
            Cuda(cudaGraphLaunch(exec[layer], cudaStreamPerThread));
        }
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<T> actual(batch * hidden);
        Cuda(cudaMemcpy(actual.data(), output.cudaData, actual.size() * sizeof(T), cudaMemcpyDeviceToHost));
        if (pass < 2 && batch == 1) {
            Require(fastllm_moe_cuda_cache_stats(0, stats, false), "stats snapshot failed");
            Require(stats[0] == uint64_t(pass * topk) && stats[1] == topk, "cold/hot counter mismatch");
            fixed = stats[3];
            if (compact) Require(stats[2] <= stride * 32 && stats[3] > 32 && stats[4] == 2 * experts,
                "compact cache failed to hold more experts in the budget");
            else Require(stats[2] == stride * 16 && stats[3] == 16 && stats[4] == 48, "cache allocation counters mismatch");
        }
        const int intermediate = layer == 0 ? inter : inter * 2;
        const auto stages = ExpectedStages(static_cast<ggml_type>(tables[layer][2]->ggmlType),
                static_cast<ggml_type>(tables[layer][3]->ggmlType), batch);
        std::vector<T> actualGate(batch*topk*intermediate);
        Cuda(cudaMemcpy(actualGate.data(), gate.cudaData, actualGate.size()*sizeof(T), cudaMemcpyDeviceToHost));
        CheckReference(type, dtype, pass, batch, hidden, intermediate, topk,
                       decoded[layer], x, score, routes, actual, stages.gate, stages.down, actualGate);
    }
    for (int i = 0; i < 2; ++i) { Cuda(cudaGraphExecDestroy(exec[i])); Cuda(cudaGraphDestroy(graph[i])); }
    FastllmCudaReleaseMoeCache(tables[1].data(), tables[1].size());
    Require(!FastllmCudaCanRunMoeCache(tables[0].data(), tables[0].size()), "cache release leaked table");
    Require(fastllm_moe_cuda_cache_stats(0, stats, false) && stats[2] == 0, "released GPU allocation counted");
    std::printf("PASS GGUF cache type=%d dtype=%d batch=%d: mixed layers, snapshot, cold/hot, eviction, duplicate/invalid routes, graph, release\n", type, dtype, batch);
}
// Compare single-token K projections against the original identity-mapped
// path, including replay after the staged route set changes or becomes empty.
static void RunClippedKDecode(ggml_type gateType, ggml_type downType, bool sparse, bool cross) {
    using namespace fastllm;
    constexpr int width = 512, topk = 3;
    auto g = Weight(gateType, 2 * width, width, 1);
    auto d = Weight(downType, width, width, 2);
    const size_t offset = g->GetBytes(), stride = offset + d->GetBytes();
    Data records(INT8, {int(stride)}), workspace(FLOAT32, {width});
    Data input(FLOAT32, {1, width}), gate(FLOAT32, {topk, width}), output(FLOAT32, {1, width});
    Data partial(FLOAT32, {topk, width}), slots(INT32, {topk}), map(INT32, {topk}), scores(FLOAT32, {topk});
    for (auto *v : {&records,&workspace,&input,&gate,&output,&partial,&slots,&map,&scores}) Gpu(*v);
    Cuda(cudaMemcpy(records.cudaData, g->cpuData, offset, cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData) + offset, d->cpuData, d->GetBytes(), cudaMemcpyHostToDevice));
    int identity[topk] = {0, 1, 2};
    Cuda(cudaMemcpy(map.cudaData, identity, sizeof(identity), cudaMemcpyHostToDevice));
    FastllmCudaMoeGGUFCacheView view{static_cast<uint8_t *>(records.cudaData), static_cast<int32_t *>(slots.cudaData),
        stride,offset,gateType,downType,width,width,workspace.cudaData,workspace.GetBytes()};
    view.swigluLimit = 7;
    view.numaGateType = cross ? int(gateType) : -1;
    view.numaDownType = cross ? int(downType) : -1;
    view.preserveMissing = sparse;
    auto project = [&] {
        Require(FastllmCudaMoeGGUFCacheCompute(input,gate,output,view,static_cast<float *>(scores.cudaData),
                    topk,static_cast<float *>(partial.cudaData)), "clipped K projection rejected");
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
    project();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));
    Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for (int step = 0; step < 4; ++step) {
        std::vector<float> x(width);
        for (int i = 0; i < width; ++i)
            x[i] = step == 3 || (step == 1 && i >= 256) ? 0.f : .11f * std::sin(i * .73f + step);
        int routes[topk] = {step == 1 ? -1 : 0, step % 2 ? -1 : 0, step == 0 ? 0 : -1};
        std::vector<float> quantized;
        // The generic Q3 gate consumes floats. Feed it exactly the activation
        // represented by each Q8_K block in the single-row packed path.
        if (gateType == GGML_TYPE_Q3_K) {
            quantized = x;
            for (int b = 0; b < width; b += QK_K) {
                float peak = 0;
                for (int i = b; i < b + QK_K; ++i) peak = std::max(peak, std::fabs(x[i]));
                if (peak == 0) continue;
                for (int i = b; i < b + QK_K; ++i)
                    quantized[i] = std::nearbyint(x[i] * (127.f / peak)) * (peak / 127.f);
            }
        }
        const auto &referenceInput = quantized.empty() ? x : quantized;
        Cuda(cudaMemcpy(input.cudaData,referenceInput.data(),input.GetBytes(),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(slots.cudaData,routes,sizeof(routes),cudaMemcpyHostToDevice));
        view.routeMap = static_cast<int32_t *>(map.cudaData);
        view.routeCount = topk;
        project();
        std::vector<float> expected(topk*width), actual(topk*width);
        Cuda(cudaMemcpy(expected.data(),partial.cudaData,partial.GetBytes(),cudaMemcpyDeviceToHost));
        if (!quantized.empty())
            Cuda(cudaMemcpy(input.cudaData,x.data(),input.GetBytes(),cudaMemcpyHostToDevice));
        Cuda(cudaMemsetAsync(partial.cudaData,0xff,partial.GetBytes(),cudaStreamPerThread));
        Cuda(cudaMemsetAsync(gate.cudaData,0xff,gate.GetBytes(),cudaStreamPerThread));
        Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));
        Cuda(cudaMemcpy(actual.data(),partial.cudaData,partial.GetBytes(),cudaMemcpyDeviceToHost));
        for (int i = 0; i < topk * width; ++i) {
            if (sparse && routes[i / width] < 0) {
                Require(std::isnan(actual[i]), "sparse replay overwrote an inactive expert partial");
                continue;
            }
            Require(std::isfinite(actual[i]) && std::fabs(actual[i]-expected[i]) <=
                3.e-4f * std::max(1.f,std::fabs(expected[i])), "clipped K replay changed expert partial");
        }
    }
    Cuda(cudaGraphExecDestroy(exec));
    Cuda(cudaGraphDestroy(graph));
}

// Call the declaration-only MMVQ interface with its original default template
// arguments. This catches missing explicit instantiations after CUDA splitting
// and keeps the multi-matrix/indirect-expert path covered by a CPU oracle.
static void RunLegacyMmvqDispatch() {
    constexpr int columns = 256, width = 47, matrices = 2;
    auto weight = Weight(GGML_TYPE_Q5_0, matrices * width, columns, 5, true);
    const auto decoded = Decode(*weight);
    weight->ToDevice(fastllm::CUDA, {0}, true);
    const int previous = fastllm::FastllmCudaGetLinearExactBatchThreshold();
    for (int batch = 1; batch <= 8; ++batch) {
        std::vector<block_q8_1> input(matrices * batch * (columns / QK8_1));
        for (size_t b = 0; b < input.size(); ++b) {
            auto &q = input[b];
            q.d = __half_as_ushort(__float2half_rn(1.0f / 64));
            int sum = 0;
            for (int j = 0; j < QK8_1; ++j) {
                q.qs[j] = int((b * 13 + j * 7) % 63) - 31;
                sum += q.qs[j];
            }
            q.s = __half_as_ushort(__float2half_rn(sum / 64.0f));
        }
        fastllm::Data x(fastllm::FLOAT32, {int(input.size() * sizeof(block_q8_1) / sizeof(float))});
        fastllm::Data y(fastllm::FLOAT32, {matrices, batch, width}), ids(fastllm::INT32, {matrices});
        Gpu(x); Gpu(y); Gpu(ids);
        const int selected[] = {1, 0};
        Cuda(cudaMemcpy(x.cudaData, input.data(), input.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData, selected, sizeof(selected), cudaMemcpyHostToDevice));
        for (int groups : {1, matrices}) for (int threshold : {0, 9}) {
            fastllm::FastllmCudaSetLinearExactBatchThreshold(threshold);
            mul_mat_vec_q_cuda<GGML_TYPE_Q5_0, float>(
                weight->cudaData, x.cudaData, static_cast<float *>(y.cudaData),
                groups == 1 ? nullptr : static_cast<const char *>(ids.cudaData),
                columns, width, columns, batch, width, groups,
                width * ggml_row_size(GGML_TYPE_Q5_0, columns),
                batch * (columns / QK8_1) * sizeof(block_q8_1),
                batch * width * sizeof(float), sizeof(int), cudaStreamPerThread);
            Cuda(cudaGetLastError());
            std::vector<float> actual(groups * batch * width);
            Cuda(cudaMemcpy(actual.data(), y.cudaData, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int g = 0; g < groups; ++g) for (int t = 0; t < batch; ++t) for (int row = 0; row < width; ++row) {
                const int expert = groups == 1 ? 0 : selected[g];
                double reference = 0, magnitude = 0;
                for (int c = 0; c < columns; ++c) {
                    const auto &q = input[(g * batch + t) * (columns / QK8_1) + c / QK8_1];
                    const double term = decoded[(expert * width + row) * columns + c] *
                        (double(q.qs[c % QK8_1]) / 64);
                    reference += term; magnitude += std::fabs(term);
                }
                Require(std::fabs(actual[(g * batch + t) * width + row] - reference) <=
                        2e-5 * std::max(1.0, magnitude), "legacy MMVQ dispatch disagrees with CPU oracle");
            }
        }
    }
    fastllm::FastllmCudaSetLinearExactBatchThreshold(previous);
}

// Validate FP32 MMQ/MMVQ against CPU-decoded weights and an independent Q8
// activation oracle. Exact activations also cover the FP16 metadata layouts.
static void RunFloatGgufMatmul(ggml_type type, int batch, int columns, int width, bool exactActivation = false) {
    const auto matmul = batch <= 8 ? FastllmCudaFloatMatMulGGUFMMVQ : FastllmCudaFloatMatMulGGUFMMQ;
    auto weight = Weight(type, width, columns, 5, true);
    const auto decoded = Decode(*weight);
    weight->ToDevice(fastllm::CUDA, {0}, true);
    fastllm::Data input(fastllm::FLOAT32, {batch, columns});
    fastllm::Data output(fastllm::FLOAT32, {batch, width});
    Gpu(input); Gpu(output);
    std::vector<float> values(batch*columns), quantized(batch*columns);
    for (int i = 0; i < batch*columns; ++i) {
        // Exact Q8 values also cover formats with FP16 scale/sum metadata or
        // 64-value scales without making the CPU oracle depend on MMQ layout.
        values[i] = exactActivation ? (i%32 == 31 ? 127 : (i*17)%255-127)/64.0f
                                   : .37f*std::sin(i*.173f)+.013f*std::cos(i*.71f);
        if (i%columns < 32) values[i] = 0;
    }
    for (int i = 0; i < batch*columns; i += 32) {
        float maximum = 0;
        for (int c = 0; c < 32; ++c) maximum = std::max(maximum, std::fabs(values[i+c]));
        const float scale = maximum/127;
        for (int c = 0; c < 32; ++c)
            quantized[i+c] = maximum == 0 ? 0 : std::round(values[i+c]/scale)*scale;
    }
    Cuda(cudaMemcpy(input.cudaData, values.data(), values.size()*sizeof(float), cudaMemcpyHostToDevice));
    Require(!FastllmCudaFloatMatMulGGUFMMQ(input.cudaData, weight->cudaData, output.cudaData,
        type, 1, columns, width, cudaStreamPerThread), "MMQ stole single-token decode");
    Require(!matmul(input.cudaData, weight->cudaData, output.cudaData,
        type, batch, columns-1, width, cudaStreamPerThread), "MMQ/MMVQ accepted a partial weight block");
    Require(matmul(input.cudaData, weight->cudaData, output.cudaData,
        type, batch, columns, width, cudaStreamPerThread), "FP32 MMQ/MMVQ rejected valid input");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<float> actual(batch*width);
    Cuda(cudaMemcpy(actual.data(), output.cudaData, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int row = 0; row < batch; ++row) for (int col = 0; col < width; ++col) {
        double reference = 0, magnitude = 0;
        for (int c = 0; c < columns; ++c) {
            const double term = double(decoded[col*columns+c])*quantized[row*columns+c];
            reference += term; magnitude += std::fabs(term);
        }
        Require(std::isfinite(actual[row*width+col]) &&
            std::fabs(actual[row*width+col]-reference) <= 2e-5*std::max(1.0, magnitude),
            "FP32 MMQ/MMVQ disagrees with CPU decoded Q8 dot");
    }
    Require(FastllmCudaMatMulFloatGGUF(input, *weight, fastllm::Data(), output,
        batch, columns, width), "FP32 GGUF Linear rejected input");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<float> dispatched(actual.size());
    Cuda(cudaMemcpy(dispatched.data(), output.cudaData, dispatched.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < actual.size(); ++i)
        Require(std::fabs(actual[i]-dispatched[i]) <= 1e-6f*std::max(1.0f,std::fabs(actual[i])),
                "FP32 GGUF Linear bypassed MMQ/MMVQ");
}

// Reusing Q8 input must preserve the independent-call results exactly, even
// as activation values change and gate/down scratch is overwritten per route.
template<class T> static void RunReusedInput(ggml_type type, fastllm::DataType dtype) {
    using namespace fastllm;
    constexpr int hidden = 256, inter = 256, experts = 3;
    auto gu = Weight(type, 2 * inter, hidden, 1, true);
    auto down = Weight(GGML_TYPE_IQ4_NL, hidden, inter, 2, true);
    const size_t downOffset = (gu->GetBytes() + 15) / 16 * 16;
    const size_t stride = downOffset + down->GetBytes();
    const size_t workspaceBytes = FastllmCudaMoeGGUFCacheWorkspaceBytes(hidden, inter);
    Data records(INT8, {int(experts * stride)}), workspace(INT8, {int(workspaceBytes)});
    Data sharedInput(INT8, {int(workspaceBytes)}); Gpu(sharedInput);
    Data input(dtype, {1, hidden}), gate(dtype, {experts, inter}), output(dtype, {1, hidden});
    Data slots(INT32, {experts}), scores(FLOAT32, {experts}), partial(FLOAT32, {experts, hidden});
    for (auto *d : {&records, &workspace, &input, &gate, &output, &slots, &scores, &partial}) Gpu(*d);
    for (int e = 0; e < experts; ++e) {
        auto g = Weight(type, 2 * inter, hidden, 11 * e + 1, true);
        auto d = Weight(GGML_TYPE_IQ4_NL, hidden, inter, 11 * e + 2, true);
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData) + e * stride,
                        g->cpuData, g->GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData) + e * stride + downOffset,
                        d->cpuData, d->GetBytes(), cudaMemcpyHostToDevice));
    }
    const int32_t route[experts] = {2, 0, 1};
    const float score[experts] = {1, 1, 1};
    Cuda(cudaMemcpy(slots.cudaData, route, sizeof(route), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(scores.cudaData, score, sizeof(score), cudaMemcpyHostToDevice));
    std::vector<T> x(hidden);
    std::vector<float> reference(experts * hidden), actual(reference.size()), previous;
    for (int pass = 0; pass < 3; ++pass) {
        for (int c = 0; c < hidden; ++c)
            x[c] = Cast<T>(c < 32 ? 0 : .43f * std::sin(c * .713f + pass * 1.19f));
        Cuda(cudaMemcpy(input.cudaData, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
        for (bool reuse : {false, true}) {
            // Poison the previous call's input and scratch; the first expert
            // must always prepare fresh input, including at a layer boundary.
            Cuda(cudaMemsetAsync(workspace.cudaData, 0xff, workspaceBytes, cudaStreamPerThread));
            for (int e = 0; e < experts; ++e) {
                FastllmCudaMoeGGUFCacheView view{
                    static_cast<uint8_t *>(records.cudaData), static_cast<int32_t *>(slots.cudaData) + e,
                    stride, downOffset, type, GGML_TYPE_IQ4_NL, hidden, inter,
                    workspace.cudaData, workspaceBytes, nullptr, reuse && e > 0};
                Require(FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
                    static_cast<float *>(scores.cudaData) + e, 1,
                    static_cast<float *>(partial.cudaData) + e * hidden), "reused Q8 input rejected");
            }
            auto &values = reuse ? actual : reference;
            Cuda(cudaMemcpy(values.data(), partial.cudaData, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : values) Require(std::isfinite(v), "reused Q8 input produced nonfinite output");
        }
        Require(actual == reference, "Q8 input reuse changed expert arithmetic");
        Require(FastllmCudaMoeGGUFPrepareQ8Input(input, sharedInput.cudaData, sharedInput.GetBytes()),
            "shared Q8 input preparation failed");
        for (int e = 0; e < experts; ++e) {
            // Each consumer has no usable local Q8 prefix. Only the separate,
            // immutable producer allocation can yield the independent result.
            Cuda(cudaMemsetAsync(workspace.cudaData, 0xff, workspaceBytes, cudaStreamPerThread));
            FastllmCudaMoeGGUFCacheView view{
                static_cast<uint8_t *>(records.cudaData), static_cast<int32_t *>(slots.cudaData)+e,
                stride, downOffset, type, GGML_TYPE_IQ4_NL, hidden, inter, workspace.cudaData, workspaceBytes};
            view.preparedQ8Input = sharedInput.cudaData;
            Require(FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
                static_cast<float *>(scores.cudaData)+e, 1,
                static_cast<float *>(partial.cudaData)+e*hidden), "shared Q8 input consumer failed");
        }
        Cuda(cudaMemcpy(actual.data(), partial.cudaData, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
        Require(actual == reference, "shared external Q8 input changed expert arithmetic");
        Require(previous.empty() || actual != previous, "Q8 input reuse retained a previous token");
        previous = actual;
    }
    std::printf("PASS reused Q8 input type=%d dtype=%d: exact results, changed tokens, independent scratch\n", type, dtype);
}

// Compare against the original 32-lane projection, including the intermediate
// SwiGLU activation. Replay changing routes and tokens through a captured graph
// so stale partials, packed layouts and launch-time dispatch are all exercised.
template<class T> static void RunSubwarp(ggml_type type, ggml_type downType,
                                       fastllm::DataType dtype, int rows, bool numa, bool benchmark = false) {
    using namespace fastllm;
    constexpr int hidden = 2560, inter = 640, experts = 3, topk = 10;
    const int routes = rows * topk;
    const size_t gateBytes = 2 * inter * ggml_row_size(type, hidden);
    const size_t offset = (gateBytes + 15) / 16 * 16;
    const size_t stride = offset + hidden * ggml_row_size(downType, inter);
    const size_t bytes = FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, inter, rows, topk);
    Data records(INT8, {int(experts*stride)}), workspace(INT8, {int(bytes)});
    Data input(dtype, {rows,hidden}), gate(dtype, {routes,inter}), output(dtype, {rows,hidden});
    Data slots(INT32, {routes}), scores(FLOAT32, {routes}), partial(FLOAT32, {routes,hidden});
    for (auto *v : {&records,&workspace,&input,&gate,&output,&slots,&scores,&partial}) Gpu(*v);
    int numaGate = -1, numaDown = -1;
    for (int e = 0; e < experts; ++e) {
        auto g = Weight(type, 2*inter, hidden, 11*e+1, true);
        auto d = Weight(downType, hidden, inter, 11*e+2, true);
        if (numa) {
            const size_t rowBytes = g->GetBytes()/(2*inter);
            const std::vector<uint8_t> canonical(g->cpuData, g->cpuData+g->GetBytes());
            for (int r = 0; r < 2*inter; ++r)
                std::memcpy(g->cpuData+r*rowBytes, canonical.data()+(r/2+(r%2)*inter)*rowBytes, rowBytes);
            g->Repack(); d->Repack(); numaGate = g->ggmlType; numaDown = d->ggmlType;
        }
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData)+e*stride, g->cpuData, g->GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData)+e*stride+offset, d->cpuData, d->GetBytes(), cudaMemcpyHostToDevice));
    }
    FastllmCudaMoeGGUFCacheView view{static_cast<uint8_t *>(records.cudaData),
        static_cast<int32_t *>(slots.cudaData),stride,offset,type,downType,hidden,inter,
        workspace.cudaData,bytes};
    view.numaGateType = numaGate; view.numaDownType = numaDown;
    std::vector<T> x(rows*hidden), referenceGate(routes*inter), actualGate(referenceGate.size());
    std::vector<float> weights(routes, 1.f), reference(routes*hidden), actual(reference.size());
    std::vector<int32_t> route(routes);
    Cuda(cudaMemcpy(scores.cudaData, weights.data(), routes*sizeof(float), cudaMemcpyHostToDevice));
    auto compute = [&] {
        Require(FastllmCudaMoeGGUFCacheCompute(input,gate,output,view,
            static_cast<float *>(scores.cudaData),topk,static_cast<float *>(partial.cudaData)),
            "subwarp projection rejected");
    };
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = Cast<T>(i%hidden < 32 ? 0 : .03f*std::sin(i*.731f+pass*1.17f));
        for (int r = 0; r < routes; ++r) route[r] = (r+pass)%5 == 0 ? -1 : (r+pass)%experts;
        Cuda(cudaMemcpy(input.cudaData,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(slots.cudaData,route.data(),routes*sizeof(int32_t),cudaMemcpyHostToDevice));
        view.exactSubwarp = false; compute();
        Cuda(cudaMemcpy(reference.data(),partial.cudaData,reference.size()*sizeof(float),cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(referenceGate.data(),gate.cudaData,referenceGate.size()*sizeof(T),cudaMemcpyDeviceToHost));
        view.exactSubwarp = true;
        if (!exec) {
            compute(); Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
            compute(); Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));
            Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        }
        Cuda(cudaMemsetAsync(gate.cudaData,0xff,gate.GetBytes(),cudaStreamPerThread));
        Cuda(cudaMemsetAsync(partial.cudaData,0xff,partial.GetBytes(),cudaStreamPerThread));
        Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));
        Cuda(cudaMemcpy(actual.data(),partial.cudaData,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(actualGate.data(),gate.cudaData,actualGate.size()*sizeof(T),cudaMemcpyDeviceToHost));
        for (float v : actual) Require(std::isfinite(v),"subwarp produced nonfinite output");
        Require(std::memcmp(actualGate.data(),referenceGate.data(),actualGate.size()*sizeof(T)) == 0,
            "subwarp changed gate/up arithmetic");
        Require(std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(float)) == 0,
            "subwarp changed down arithmetic");
    }
    Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph));
    std::printf("PASS exact subwarp gate=%d down=%d dtype=%d rows=%d numa=%d graph replay\n",
        type,downType,dtype,rows,int(numa));
    if (benchmark) {
        // Compare identical cached experts without host-launch overhead or an
        // adaptive CPU/GPU split. Each graph contains the same 32 MoE calls.
        constexpr int unroll = 32, repeats = 20;
        cudaEvent_t begin, end; Cuda(cudaEventCreate(&begin)); Cuda(cudaEventCreate(&end));
        for (bool mode : {false, true}) {
            view.exactSubwarp = mode;
            compute();
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < unroll; ++i) compute();
            Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));
            Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
            Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));
            Cuda(cudaEventRecord(begin,cudaStreamPerThread));
            for (int i = 0; i < repeats; ++i) Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));
            Cuda(cudaEventRecord(end,cudaStreamPerThread)); Cuda(cudaEventSynchronize(end));
            float ms; Cuda(cudaEventElapsedTime(&ms,begin,end));
            std::printf("BENCH subwarp gate=%d down=%d rows=%d numa=%d mode=%d us=%.4f\n",
                type,downType,rows,int(numa),mode,ms*1000/(unroll*repeats));
            Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph));
        }
        Cuda(cudaEventDestroy(begin)); Cuda(cudaEventDestroy(end));
    }
}

template<class T> static void RunSplitUpload(ggml_type type, fastllm::DataType dtype, bool numa, bool tune = false) {
    using namespace fastllm;
    if (tune) { std::string error; Require(kernels::Configure("{\"mode\":\"off\"}",error),"reset tuning"); }
    constexpr int hidden = 2560, inter = 640;
    auto g = Weight(type, 2*inter, hidden, 1, true);
    auto d = Weight(GGML_TYPE_Q2_0, hidden, inter, 2, true);
    int gateType = -1, downType = -1;
    if (numa) {
        const size_t rowBytes = g->GetBytes()/(2*inter);
        const std::vector<uint8_t> canonical(g->cpuData, g->cpuData + g->GetBytes());
        for (int r = 0; r < 2*inter; ++r)
            std::memcpy(g->cpuData + r*rowBytes, canonical.data() + (r/2 + (r%2)*inter)*rowBytes, rowBytes);
        g->Repack(); d->Repack(); gateType = g->ggmlType; downType = d->ggmlType;
    }
    const size_t offset = (g->GetBytes()+15)/16*16, stride = offset+d->GetBytes();
    const size_t bytes = FastllmCudaMoeGGUFCacheWorkspaceBytes(hidden, inter);
    Data records(INT8, {int(stride)}), workspace(INT8, {int(bytes)});
    Data input(dtype, {1,hidden}), gate(dtype, {1,inter}), output(dtype, {1,hidden});
    Data slots(INT32, {1}), scores(FLOAT32, {1}), partial(FLOAT32, {1,hidden});
    for (auto *v : {&records,&workspace,&input,&gate,&output,&slots,&scores,&partial}) Gpu(*v);
    Cuda(cudaMemset(slots.cudaData,0,sizeof(int32_t)));
    const float score = 1; Cuda(cudaMemcpy(scores.cudaData,&score,sizeof(score),cudaMemcpyHostToDevice));
    fastllm_test::DelayedDownUpload upload(stride);
    std::memcpy(upload.host,g->cpuData,g->GetBytes());
    std::memcpy(upload.host+offset,d->cpuData,d->GetBytes());
    FastllmCudaMoeGGUFCacheView view{static_cast<uint8_t *>(records.cudaData),
        static_cast<int32_t *>(slots.cudaData),stride,offset,type,GGML_TYPE_Q2_0,hidden,inter,
        workspace.cudaData,bytes};
    view.numaGateType = gateType; view.numaDownType = downType;
    std::vector<T> x(hidden);
    std::vector<float> reference(hidden),actual(hidden);
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < hidden; ++i) x[i] = Cast<T>(.03f*std::sin(i*.731f+pass));
        Cuda(cudaMemcpy(input.cudaData,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(records.cudaData,upload.host,stride,cudaMemcpyHostToDevice));
        Require(FastllmCudaMoeGGUFCacheCompute(input,gate,output,view,
            static_cast<float *>(scores.cudaData),1,static_cast<float *>(partial.cudaData)),"split reference rejected");
        Cuda(cudaMemcpy(reference.data(),partial.cudaData,hidden*sizeof(float),cudaMemcpyDeviceToHost));
        if (tune && pass == 0) {
            std::string error;
            Require(kernels::Configure("{\"mode\":\"quick\",\"repeats\":2,\"force\":{"
                "\"moe.gguf.gate_swiglu_down\":\"cuda.moe.gguf.q8\"}}", error), "configure staged tuning");
            Require(FastllmCudaMoeGGUFCacheNeedsPreparation(input,view,1), "expected cold staged signature");
            Cuda(cudaEventRecord(upload.downReady,upload.stream));
            Require(FastllmCudaMoeGGUFCacheComputeStaged(input,gate,output,view,
                static_cast<float *>(scores.cudaData),1,static_cast<float *>(partial.cudaData),
                {upload.downReady,upload.gateDone,upload.downStart}),"cold staged tuning rejected");
            Require(!FastllmCudaMoeGGUFCacheNeedsPreparation(input,view,1), "staged tuning did not prepare");
            Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Cuda(cudaGetLastError());
        }
        Cuda(cudaMemset(records.cudaData,0xff,stride));
        Cuda(cudaDeviceSynchronize());
        Cuda(cudaMemcpyAsync(records.cudaData,upload.host,offset,cudaMemcpyHostToDevice,upload.stream));
        Cuda(cudaEventRecord(upload.gateReady,upload.stream));
        upload.Hold();
        Cuda(cudaMemcpyAsync(static_cast<uint8_t *>(records.cudaData)+offset,upload.host+offset,
            stride-offset,cudaMemcpyHostToDevice,upload.stream));
        Cuda(cudaEventRecord(upload.downReady,upload.stream));
        Cuda(cudaStreamWaitEvent(cudaStreamPerThread,upload.gateReady,0));
        Require(FastllmCudaMoeGGUFCacheComputeStaged(input,gate,output,view,
            static_cast<float *>(scores.cudaData),1,static_cast<float *>(partial.cudaData),
            {upload.downReady,upload.gateDone,upload.downStart}),"split upload rejected");
        Cuda(cudaEventSynchronize(upload.gateDone));
        const bool earlyGate = !upload.timedOut && cudaEventQuery(upload.downReady) == cudaErrorNotReady;
        upload.release = true;
        Cuda(cudaMemcpy(actual.data(),partial.cudaData,hidden*sizeof(float),cudaMemcpyDeviceToHost));
        Require(earlyGate,"gate waited for down upload");
        Require(std::memcmp(actual.data(),reference.data(),hidden*sizeof(float))==0,"split upload changed output");
        for (float v : actual) Require(std::isfinite(v),"split upload read poisoned weights");
    }
    std::printf("PASS split upload type=%d dtype=%d numa=%d: early gate, delayed down, bitwise output\n",type,dtype,int(numa));
}

// Compact dispatch must preserve the original input row and output route,
// including repeated expert slots and partial groups not divisible by topk.
template<class T> static void RunRoutedBatch(ggml_type gateType, ggml_type downType,
                                           fastllm::DataType dtype, int rows, bool numa = false) {
    using namespace fastllm;
    constexpr int hidden = 256, inter = 768, experts = 3, topk = 7;
    const int routes = rows * topk;
    const size_t gateBytes = 2 * inter * ggml_row_size(gateType, hidden);
    const size_t offset = (gateBytes + 15) / 16 * 16;
    const size_t stride = offset + hidden * ggml_row_size(downType, inter);
    const size_t bytes = FastllmCudaMoeGGUFCacheBatchWorkspaceBytes(hidden, inter, rows, topk);
    Require(bytes > 0, "routed batch workspace unavailable");
    Data records(INT8, {int(experts * stride)}), workspace(INT8, {int(bytes)});
    Data numaRecords(INT8, {int(numa ? experts * stride : 1)});
    int numaGateType = -1, numaDownType = -1;
    Data input(dtype, {rows, hidden}), gate(dtype, {routes, inter}), output(dtype, {rows, hidden});
    Data slots(INT32, {routes}), map(INT32, {routes}), scores(FLOAT32, {routes});
    Data partial(FLOAT32, {routes, hidden}), activeCount(INT32, {1});
    for (auto *d : {&records, &workspace, &input, &gate, &output, &slots, &map, &scores, &partial, &activeCount}) Gpu(*d);
    if (numa) Gpu(numaRecords);
    for (int e = 0; e < experts; ++e) {
        auto g = Weight(gateType, 2 * inter, hidden, 11 * e + 1, true);
        auto d = Weight(downType, hidden, inter, 11 * e + 2, true);
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData) + e * stride,
                        g->cpuData, g->GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(static_cast<uint8_t *>(records.cudaData) + e * stride + offset,
                        d->cpuData, d->GetBytes(), cudaMemcpyHostToDevice));
        if (numa) {
            const size_t rowBytes = g->GetBytes() / (2 * inter);
            std::vector<uint8_t> canonical(g->cpuData, g->cpuData + g->GetBytes());
            for (int r = 0; r < 2 * inter; ++r)
                std::memcpy(g->cpuData + r * rowBytes,
                    canonical.data() + (r/2 + (r%2)*inter)*rowBytes, rowBytes);
            g->Repack(); d->Repack();
            numaGateType = g->ggmlType; numaDownType = d->ggmlType;
            Require(FastllmCudaMoeGGUFCacheNumaSupported(numaGateType, numaDownType,
                hidden, inter, rows), "NUMA fixture unsupported");
            Cuda(cudaMemcpy(static_cast<uint8_t *>(numaRecords.cudaData) + e * stride,
                g->cpuData, g->GetBytes(), cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(static_cast<uint8_t *>(numaRecords.cudaData) + e * stride + offset,
                d->cpuData, d->GetBytes(), cudaMemcpyHostToDevice));
        }
    }
    std::vector<int32_t> original(routes), compactSlots, compactRoutes;
    for (int r = 0; r < routes; ++r) original[r] = r % 5 == 0 ? -1 : (r * 11 + r / topk) % experts;
    // Reverse route order within each expert, retaining inactive zero writes.
    for (int slot = -1; slot < experts; ++slot)
        for (int r = routes - 1; r >= 0; --r) if (original[r] == slot) {
            compactSlots.push_back(slot); compactRoutes.push_back(r);
        }
    std::vector<float> score(routes, 1), reference(routes * hidden), actual(reference.size()), previous;
    Cuda(cudaMemcpy(scores.cudaData, score.data(), routes * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<T> x(rows * hidden);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < int(x.size()); ++i) x[i] = Cast<T>(.13f * std::sin(i * .731f + pass));
        Cuda(cudaMemcpy(input.cudaData, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(slots.cudaData, original.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
        FastllmCudaMoeGGUFCacheView view{static_cast<uint8_t *>(records.cudaData),
            static_cast<int32_t *>(slots.cudaData), stride, offset, gateType, downType, hidden, inter,
            workspace.cudaData, bytes};
        Require(FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
            static_cast<float *>(scores.cudaData), topk, static_cast<float *>(partial.cudaData)), "full batch rejected");
        Cuda(cudaMemcpy(reference.data(), partial.cudaData, reference.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (numa) {
            view.records = static_cast<uint8_t *>(numaRecords.cudaData);
            view.numaGateType = numaGateType; view.numaDownType = numaDownType;
        }
        Cuda(cudaMemcpy(slots.cudaData, compactSlots.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(map.cudaData, compactRoutes.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
        Cuda(cudaMemsetAsync(workspace.cudaData, 0xff, bytes, cudaStreamPerThread));
        Cuda(cudaMemsetAsync(partial.cudaData, 0xff, actual.size() * sizeof(float), cudaStreamPerThread));
        for (int first = 0; first < routes;) {
            const int count = std::min(routes - first, 1 + (first * 3 + pass) % (topk + 2));
            view.routeSlots = static_cast<int32_t *>(slots.cudaData) + first;
            view.routeMap = static_cast<int32_t *>(map.cudaData) + first;
            view.routeCount = count;
            view.q8InputPrepared = first > 0;
            Require(FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
                static_cast<float *>(scores.cudaData), topk, static_cast<float *>(partial.cudaData)), "compact batch rejected");
            first += count;
        }
        Cuda(cudaMemcpy(actual.data(), partial.cudaData, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : actual) Require(std::isfinite(v), "compact batch produced nonfinite output");
        Require(actual == reference, "compact dispatch changed expert arithmetic or row mapping");
        Require(previous.empty() || actual != previous, "compact dispatch reused stale input");
        previous = actual;
        // Reuse one graph as the live route count shrinks and grows, including
        // zero. Poison inactive descriptors so a stale count cannot silently
        // overwrite another expert or read a valid but unintended record.
        view.routeSlots = static_cast<int32_t *>(slots.cudaData);
        view.routeMap = static_cast<int32_t *>(map.cudaData);
        view.routeCount = routes;
        view.q8InputPrepared = false;
        view.activeRouteCount = static_cast<int32_t *>(activeCount.cudaData);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        const float untouched = 1234.25f;
        for (int count : {0, 1, routes, topk, routes - 1, 0, routes}) {
            auto liveSlots = compactSlots, liveRoutes = compactRoutes;
            std::fill(liveSlots.begin() + count, liveSlots.end(), 0x7fffffff);
            std::fill(liveRoutes.begin() + count, liveRoutes.end(), 0x7fffffff);
            std::vector<float> expected(actual.size(), untouched);
            for (int i = 0; i < count; ++i)
                std::copy_n(reference.data() + compactRoutes[i] * hidden, hidden,
                            expected.data() + compactRoutes[i] * hidden);
            std::fill(actual.begin(), actual.end(), untouched);
            Cuda(cudaMemcpy(slots.cudaData, liveSlots.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(map.cudaData, liveRoutes.data(), routes * sizeof(int32_t), cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(activeCount.cudaData, &count, sizeof(count), cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(partial.cudaData, actual.data(), actual.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (!exec) {
                auto compute = [&] {
                    Require(FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
                        static_cast<float *>(scores.cudaData), topk,
                        static_cast<float *>(partial.cudaData)), "dynamic compact batch rejected");
                };
                compute();
                Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                compute();
                Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            }
            Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
            Cuda(cudaMemcpy(actual.data(), partial.cudaData, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            Require(actual == expected, "dynamic graph changed active routes or touched inactive routes");
        }
        Cuda(cudaGraphExecDestroy(exec));
        Cuda(cudaGraphDestroy(graph));
        Require(!FastllmCudaMoeGGUFCacheCompute(input, gate, output, view,
            static_cast<float *>(scores.cudaData), topk, nullptr), "compact dispatch accepted a dense reduction");
    }
    std::printf("PASS routed GGUF rows=%d gate=%d down=%d dtype=%d numa=%d: exact mapping, partial groups, input reuse\n",
                rows, gateType, downType, dtype, int(numa));
}

// For the small grouped fixtures below, down uses the MMQ D4 layout
// (four FP16-rounded scales followed by four 32-element signed blocks).
static std::vector<float> ReadGroupedQ8(const fastllm::Data &workspace, int rows, int hidden, int inter,
                                        int experts, int topk, const std::vector<int32_t> &routes) {
    if (rows <= 32) return {};
    struct Block { float scale[4]; int8_t q[128]; };
    const auto w = FastllmCudaGGUFExpertGroupsView(workspace.cudaData, rows, hidden, inter, experts, topk);
    std::vector<int> positions(routes.size());
    std::vector<Block> blocks(size_t(w.capacity) * ((inter + 127) / 128));
    Cuda(cudaMemcpy(positions.data(), w.routeGroups, positions.size() * sizeof(int), cudaMemcpyDeviceToHost));
    Cuda(cudaMemcpy(blocks.data(), w.activationScratch, blocks.size() * sizeof(Block), cudaMemcpyDeviceToHost));
    std::vector<float> values(routes.size() * inter);
    for (size_t i = 0; i < routes.size(); ++i) {
        const int p = positions[i];
        if (routes[i] < 0 || routes[i] >= experts) {
            Require(p == -1, "invalid route admitted to MMQ group");
            continue;
        }
        Require(p >= 0 && p < w.capacity, "invalid MMQ group position");
        for (int c = 0; c < inter; ++c) {
            const auto &b = blocks[(c / 128) * w.capacity + p];
            values[i * inter + c] = b.scale[(c / 32) % 4] * b.q[c % 128];
        }
    }
    return values;
}

// Grouped kernels can use a one-element gate placeholder. KBatch may skip it entirely.
template<class T> static std::vector<T> ReadResidentGate(const fastllm::Data &gate, size_t count) {
    if (!gate.cudaData || gate.GetBytes() == sizeof(T)) return {};
    Require(gate.GetBytes() == count * sizeof(T), "unexpected resident gate size");
    std::vector<T> values(count);
    Cuda(cudaMemcpy(values.data(), gate.cudaData, gate.GetBytes(), cudaMemcpyDeviceToHost));
    return values;
}

template<class T> static void RunResident(ggml_type type, fastllm::DataType dtype,
                                        int device, int hidden = 256, int inter = 256, int batch = 1,
                                        ggml_type downType = GGML_TYPE_Q2_0) {
    Cuda(cudaSetDevice(device));
    const int experts = 16, topk = 10;
    std::vector<std::unique_ptr<fastllm::Data>> owned;
    std::vector<fastllm::Data *> table(2*(experts+1), nullptr);
    std::vector<std::vector<float>> decoded;
    for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
        auto w = Weight(part ? downType : type,
            part ? hidden : 2*inter, part ? inter : hidden, 11*e+part, true);
        decoded.push_back(Decode(*w));
        w->isModelWeight = true;
        w->ToDevice(fastllm::CUDA, {device}, true);
        table[2*(e+1)+part] = w.get();
        owned.push_back(std::move(w));
    }
    fastllm::Data input(dtype, {batch, hidden}), ids(fastllm::INT32, {batch, topk});
    fastllm::Data scores(fastllm::FLOAT32, {batch, topk}), gate, workspace, output;
    for (auto *d : {&input, &ids, &scores}) {
        d->dataDevice = fastllm::CUDA; d->dataDeviceIds = {device}; d->Allocate(false);
    }
    std::vector<T> x(batch*hidden);
    for (int i = 0; i < batch*hidden; ++i) x[i] = Cast<T>(i >= 32 && i < 64 ? 0 :
        .47f*std::sin(float(i)*.713f)+.031f*std::cos(float(i)*1.37f));
    std::vector<float> score(batch*topk);
    for (int k = 0; k < batch*topk; ++k) score[k] = (k%3 ? 1 : -1)*float(k%7+1)/32;
    Cuda(cudaMemcpy(input.cudaData, x.data(), x.size()*sizeof(T), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(scores.cudaData, score.data(), score.size()*4, cudaMemcpyHostToDevice));
    auto launch = [&] {
        return FastllmCudaMergeMOEGGUFResidentIndexed(input, gate, workspace, output,
            table.data(), table.size(), static_cast<int32_t *>(ids.cudaData),
            static_cast<float *>(scores.cudaData), topk);
    };
    input.dataType = fastllm::INT32;
    Require(!launch() && !output.cudaData, "unsupported resident activation modified output");
    input.dataType = dtype;
    input.Resize({batch, hidden - 1});
    Require(!launch() && !output.cudaData, "resident kernel accepted mismatched input width");
    input.Resize({batch, hidden});
    // Cold graph capture must reject before allocating/uploading metadata.
    cudaGraph_t cold{};
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    Require(!launch(), "resident metadata initialized during graph capture");
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &cold));
    Cuda(cudaGraphDestroy(cold));
    const auto stages = ExpectedStages(type, downType, batch, true);
    cudaGraph_t graph{}; cudaGraphExec_t exec{};
    std::vector<int32_t> routes(batch*topk);
    std::vector<T> actual(batch*hidden);
    auto check = [&](int pass) {
        Cuda(cudaMemcpy(actual.data(), output.cudaData, actual.size()*sizeof(T), cudaMemcpyDeviceToHost));
        CheckReference(type, dtype, pass, batch, hidden, inter, topk, decoded, x, score, routes,
                       actual, stages.gate, stages.down, ReadResidentGate<T>(gate, batch*topk*inter),
                       ReadGroupedQ8(workspace, batch, hidden, inter, experts, topk, routes));
    };
    for (int pass = 0; pass < 5; ++pass) {
        for (int k = 0; k < batch*topk; ++k) routes[k] = (7*pass+k)%experts;
        if (batch > 32 && pass == 1) std::fill(routes.begin(), routes.end(), 0);
        if (batch > 32 && pass == 3) std::fill(routes.begin(), routes.end(), -1);
        if (pass == 2 || pass == 4) for (int r = 0; r < batch; ++r) {
            routes[r*topk] = -1; routes[r*topk+1] = experts; routes[r*topk+3] = routes[r*topk+2];
        }
        Cuda(cudaMemcpy(ids.cudaData, routes.data(), routes.size()*4, cudaMemcpyHostToDevice));
        if (pass < 3) Require(launch(), "resident eager kernel rejected valid weights");
        else {
            if (!exec) {
                Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                Require(launch(), "resident graph capture failed");
                Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            }
            Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        }
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        check(pass);
        // A verifier row must compute exactly the same result as decode. This
        // catches row-dependent quantization/rounding that changes acceptance.
        if (pass == 2 && batch > 1 && batch <= 32) {
            fastllm::Data rowGate, rowWorkspace, rowOutput;
            for (int r = 0; r < batch; ++r) {
                fastllm::Data rowInput(dtype, {1, hidden});
                rowInput.FakeFrom(input, size_t(r)*hidden*sizeof(T));
                Require(FastllmCudaMergeMOEGGUFResidentIndexed(rowInput, rowGate, rowWorkspace,
                    rowOutput, table.data(), table.size(),
                    static_cast<int32_t *>(ids.cudaData)+r*topk,
                    static_cast<float *>(scores.cudaData)+r*topk, topk), "single row rejected");
                std::vector<T> serial(hidden);
                Cuda(cudaMemcpy(serial.data(), rowOutput.cudaData, hidden*sizeof(T), cudaMemcpyDeviceToHost));
                Require(std::memcmp(serial.data(), actual.data()+r*hidden, hidden*sizeof(T)) == 0,
                        "batched resident result differs from single row");
            }
        }

    }
    Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph));
    // Moving any expert, including one that is not the table key, invalidates
    // the uploaded pointer table. Restoring it must build fresh GPU metadata.
    owned[6]->ToDevice(fastllm::CPU);
    Require(!launch(), "host expert admitted to resident GPU path");
    owned[6]->ToDevice(fastllm::CUDA, {device}, true);
    Require(launch(), "resident table failed to rebuild after weight migration");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    check(5);
    int devices = 0; Cuda(cudaGetDeviceCount(&devices));
    if (devices > 1) {
        const int foreign = (device+1)%devices;
        Cuda(cudaSetDevice(foreign));
        FastllmCudaReleaseMoeGGUFResident(owned[7].get());
        int current = -1; Cuda(cudaGetDevice(&current));
        Require(current == foreign, "metadata release changed caller's CUDA device");
        Cuda(cudaSetDevice(device));
        Require(launch(), "resident table failed to rebuild after release on another GPU");
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    }
    std::printf("PASS GGUF resident type=%d dtype=%d device=%d H=%d I=%d batch=%d: CPU oracle, GPU routes, duplicate/invalid routes, graph, migration, release\n",
        type, dtype, device, hidden, inter, batch);
}

// Exercise the real packed GGUF splitter, not independently manufactured
// 320-wide weights. The oracle checks both byte-preserving partitions and
// the fused projection arithmetic on each rank.
template<class T> static void RunTPShards(ggml_type type, fastllm::DataType dtype, int batch) {
    const int hidden = 2560, inter = 640, localInter = 320, experts = 4, topk = 10;
    std::vector<int> devices{0, 1};
    std::vector<std::unique_ptr<fastllm::Data>> owned;
    std::vector<fastllm::Data *> tables[2];
    std::vector<std::vector<float>> decoded[2];
    for (auto &table : tables) table.resize(2*(experts+1), nullptr);
    for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
        auto weight = Weight(part ? GGML_TYPE_Q2_0 : type,
            part ? hidden : 2*inter, part ? inter : hidden, 7*e+part, true);
        weight->isModelWeight = true;
        const size_t bytes = weight->GetBytes();
        std::vector<uint8_t> packed(weight->cpuData, weight->cpuData+bytes);
        DivisionScheme scheme;
        for (int rank = 0; rank < 2; ++rank) {
            scheme[rank] = {{rank*localInter, (rank+1)*localInter}};
            if (!part) scheme[rank].push_back({inter+rank*localInter, inter+(rank+1)*localInter});
        }
        fastllm::Data bias;
        Require(SplitMultiCudaWeight(*weight, bias, devices, scheme, part, true), "GGUF TP split failed");
        size_t shardBytes = 0;
        for (int rank = 0; rank < 2; ++rank) {
            auto *shard = weight->multiDeviceDatas.at(rank);
            Require(shard->dataType == fastllm::DATA_GGUF_FORMAT && shard->ggmlType == weight->ggmlType,
                    "GGUF TP changed the packed type");
            Require(shard->dims == (part ? std::vector<int>{hidden,localInter} :
                std::vector<int>{2*localInter,hidden}), "GGUF TP shard shape");
            shardBytes += shard->GetBytes();
            shard->ToDevice(fastllm::CPU);
            const size_t rowBytes = ggml_row_size(static_cast<ggml_type>(shard->ggmlType), shard->dims[1]);
            const size_t originalRowBytes = ggml_row_size(static_cast<ggml_type>(weight->ggmlType), weight->dims[1]);
            for (int row = 0; row < shard->dims[0]; ++row) {
                const size_t offset = part ? size_t(row)*originalRowBytes+rank*rowBytes :
                    size_t((row/localInter)*inter+rank*localInter+row%localInter)*originalRowBytes;
                Require(std::memcmp(shard->cpuData+size_t(row)*rowBytes, packed.data()+offset, rowBytes)==0,
                        "GGUF TP changed/reordered quantization blocks");
            }
            decoded[rank].push_back(Decode(*shard));
            shard->ToDevice(fastllm::CUDA, {rank}, true);
            tables[rank][2*(e+1)+part] = shard;
        }
        Require(shardBytes == bytes && !weight->cpuData && !weight->cudaData,
                "GGUF TP retained or expanded the source payload");
        owned.push_back(std::move(weight));
    }
    std::vector<T> x(batch*hidden);
    for (size_t i = 0; i < x.size(); ++i) x[i] = Cast<T>(.27f*std::sin(i*.713f)+.03f*std::cos(i*1.37f));
    std::vector<int32_t> routes(batch*topk);
    std::vector<float> score(batch*topk);
    for (int k = 0; k < batch*topk; ++k) { routes[k] = k%experts; score[k] = (k%3 ? 1 : -1)*float(k%7+1)/32; }
    for (int r = 0; r < batch; ++r) { routes[r*topk] = -1; routes[r*topk+1] = experts; }
    const auto stages = ExpectedStages(type, GGML_TYPE_Q2_0, batch, true);
    for (int rank = 0; rank < 2; ++rank) {
        Cuda(cudaSetDevice(rank));
        fastllm::Data input(dtype, {batch,hidden}), ids(fastllm::INT32,{batch,topk});
        fastllm::Data scores(fastllm::FLOAT32,{batch,topk}), gate, workspace, output;
        for (auto *d : {&input,&ids,&scores}) { d->dataDevice=fastllm::CUDA; d->dataDeviceIds={rank}; d->Allocate(false); }
        Cuda(cudaMemcpy(input.cudaData,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData,routes.data(),routes.size()*4,cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData,score.data(),score.size()*4,cudaMemcpyHostToDevice));
        Require(FastllmCudaMergeMOEGGUFResidentIndexed(input,gate,workspace,output,tables[rank].data(),
            tables[rank].size(),static_cast<int32_t *>(ids.cudaData),static_cast<float *>(scores.cudaData),topk),
            "GGUF TP resident kernel rejected 320-column shard");
        std::vector<T> actual(batch*hidden);
        Cuda(cudaMemcpy(actual.data(),output.cudaData,actual.size()*sizeof(T),cudaMemcpyDeviceToHost));
        CheckReference(type, dtype, rank, batch, hidden, localInter, topk, decoded[rank], x, score,
                       routes, actual, stages.gate, stages.down, ReadResidentGate<T>(gate, batch*topk*localInter),
                       ReadGroupedQ8(workspace, batch, hidden, localInter, experts, topk, routes));
    }
    std::printf("PASS GGUF TP shards type=%d dtype=%d batch=%d: packed bytes, ownership, 320/320, two-rank CPU oracle\n",type,dtype,batch);
}

// Cached rows are deliberately removed from the host snapshot after admission:
// matching the independent oracle then proves prefill borrowed resident bytes.
static void RunPrefillCached(int device, bool native = false) {
    using namespace fastllm;
    Cuda(cudaSetDevice(device));
    constexpr int experts = 48, hidden = 256, inter = 320, topk = 3, rows = 65;
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> weights(2*(experts+1), nullptr);
    std::vector<std::vector<float>> decoded;
    for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
        auto w = Weight(part ? GGML_TYPE_IQ4_NL : GGML_TYPE_IQ3_S,
            part ? hidden : 2*inter, part ? inter : hidden, 11*e+part, true);
        decoded.push_back(Decode(*w));
        weights[2*(e+1)+part] = w.get(); owned.push_back(std::move(w));
    }
    const size_t stride = (weights[2]->GetBytes()+weights[3]->GetBytes()+127)/128*128;
    SetMoeCudaCacheBytes(32*stride);
    FastllmCudaMoeCacheLayer layer{weights.data(), int(weights.size()), false, 0, false, -1, native};
    bool prepared = false;
#ifdef USE_NUMAS
    if (native) prepared = FastllmCudaPrepareMoeCache(&layer, 1, [&] {
        for (size_t i = 2; i < weights.size(); ++i)
            RegisterNumas(weights[i], i%2 ? "linear" : "linearSwiglu");
    });
    else
#endif
        prepared = FastllmCudaPrepareMoeCache(&layer, 1);
    Require(prepared, "prefill cache snapshot failed");
    Data input(FLOAT32,{rows,hidden}), ids(INT32,{1,topk}), scores(FLOAT32,{rows,topk}), gate, scratch, output;
    Gpu(input); Gpu(ids); Gpu(scores);
    std::vector<float> x(rows*hidden), scale(rows*topk,.25f);
    for (int i = 0; i < int(x.size()); ++i) x[i] = .3f*std::sin(i*.713f);
    int32_t warmIds[]{0,2,4};
    Cuda(cudaMemcpy(input.cudaData,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(scores.cudaData,scale.data(),scale.size()*4,cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(ids.cudaData,warmIds,sizeof(warmIds),cudaMemcpyHostToDevice));
    Data row; row.FakeFrom(input,0); row.Resize({1,hidden});
    Require(FastllmCudaMergeMOECache(row,gate,output,weights.data(),weights.size(),
        static_cast<int32_t *>(ids.cudaData),static_cast<float *>(scores.cudaData),topk), "prefill cache seed failed");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    FastllmCudaMoePrefillResidents resident;
    Require(FastllmCudaGetMoePrefillResidents(weights.data(),experts,resident), "prefill resident snapshot failed");
    Require(resident.nativeGGUF == native, "prefill cache format differs from requested fixture");
    Require(resident.weights[0] && resident.weights[4] && resident.weights[8] && !resident.weights[12],
        "prefill resident map differs from admitted experts");
    auto eraseHost = [&](int e) {
        for (int part = 0; part < 2; ++part) {
            auto &w = *weights[2*(e+1)+part];
            if (!native) std::memset(w.cpuData, 0, w.GetBytes());
            else for (auto *shard : w.numasData) std::memset(shard, 0, w.GetBytes()/w.numasData.size());
        }
    };
    for (int e : warmIds) eraseHost(e);
    std::vector<int32_t> routes(rows*topk);
    for (int i = 0; i < rows*topk; ++i) routes[i] = 2*(i%4);
    uint64_t before[5]{},after[5]{};
    Require(fastllm_moe_cuda_cache_stats(device,before,false), "cache counters missing");
    Require(FastllmCudaMergeMOEGGUFHost(input,gate,scratch,output,weights.data(),experts,
        routes.data(),scale.data(),topk,{1,3,5,7},native), "cached prefill rejected");
    std::vector<float> actual(rows*hidden),actualGate(rows*topk*inter);
    auto check = [&] {
        Cuda(cudaMemcpy(actual.data(),output.cudaData,actual.size()*4,cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(actualGate.data(),gate.cudaData,actualGate.size()*4,cudaMemcpyDeviceToHost));
        CheckReference(GGML_TYPE_IQ3_S,FLOAT32,device,rows,hidden,inter,topk,decoded,x,scale,routes,
            actual,true,true,actualGate);
    };
    check();
    Require(fastllm_moe_cuda_cache_stats(device,after,false) && std::equal(before,before+5,after),
        "prefill mutated decode cache statistics");
    Require(FastllmCudaGetMoePrefillResidents(weights.data(),experts,resident) && resident.weights[12],
        "prefill miss was not retained in cache");
    eraseHost(6);
    Require(FastllmCudaMergeMOEGGUFHost(input,gate,scratch,output,weights.data(),experts,
        routes.data(),scale.data(),topk,{1,3,5,7},native), "prefill cache reuse rejected");
    check();
    std::unordered_set<int> all;
    for (int e = 0; e < experts; ++e) all.insert(e + 1);
    for (int i = 0; i < rows*topk; ++i) routes[i] = i % experts;
    Require(FastllmCudaMergeMOEGGUFHost(input,gate,scratch,output,weights.data(),experts,
        routes.data(),scale.data(),topk,all,native), "bulk cached prefill rejected");
    Require(FastllmCudaGetMoePrefillResidents(weights.data(),experts,resident), "bulk cache disappeared");
    int filled = 0;
    for (int e = 0; e < experts; ++e) if (resident.weights[2*e]) {
        ++filled;
        eraseHost(e);
    }
    Require(filled == 32, "prefill did not fill empty slots beyond decode admission budget");
    Require(FastllmCudaMergeMOEGGUFHost(input,gate,scratch,output,weights.data(),experts,
        routes.data(),scale.data(),topk,all,native), "bulk cache reuse rejected");
    check();
    FastllmCudaReleaseMoeCache(weights.data(),weights.size()); SetMoeCudaCacheBytes(0);
    Require(!FastllmCudaGetMoePrefillResidents(weights.data(),experts,resident), "released prefill pointers survived");
#ifdef USE_NUMAS
    if (native) {
        ClearNumasMoeRuntimeCache();
        for (const auto &w : owned) ReleaseNumasMoeWeightArena(w.get());
    }
#endif
    std::printf("PASS cached prefill device=%d: resident+miss, bulk fill/reuse, CPU oracle, release\n",device);
}

// Exercise the CPU repacker, cross-SwiGLU layout, selected expert subsets and
// NUMA row shards against independently decoded ordinary GGUF weights.
template<class T> static void RunHost(ggml_type type, fastllm::DataType dtype,
        int device, int batch = 65, int inter = 256, bool cross = true,
        ggml_type downType = GGML_TYPE_Q2_0, int experts = 4) {
    Cuda(cudaSetDevice(device));
    const int hidden = 256, topk = 3;
    std::vector<std::unique_ptr<fastllm::Data>> owned;
    std::vector<fastllm::Data *> table(2*(experts+1), nullptr);
    std::vector<std::vector<float>> decoded;
    std::vector<std::vector<uint8_t>> packed;
    for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
        auto w = Weight(part ? downType : type, part ? hidden : 2*inter,
            part ? inter : hidden, 11*e+part, true);
        decoded.push_back(Decode(*w));
        const int width = w->dims[1], height = w->dims[0];
        const size_t stride = ggml_row_size(static_cast<ggml_type>(w->ggmlType), width);
        std::vector<uint8_t> plain(w->cpuData,w->cpuData+w->GetBytes());
        if (!part && cross) for (int r = 0; r < height; ++r)
            std::memcpy(w->cpuData+r*stride, plain.data()+(r/2+(r%2)*inter)*stride, stride);
        auto *repack = get_repack_info(static_cast<ggml_type>(w->ggmlType));
        if (repack) {
            plain.assign(w->cpuData,w->cpuData+w->GetBytes());
            repack->repack(height,width,reinterpret_cast<const char *>(plain.data()),
                reinterpret_cast<char *>(w->cpuData),false);
            w->ggmlType = repack->new_type;
        }
        packed.emplace_back(w->cpuData,w->cpuData+w->GetBytes());
        table[2*(e+1)+part] = w.get(); owned.push_back(std::move(w));
    }
    fastllm::Data input(dtype,{batch,hidden}),gate,workspace,output;
    input.dataDevice = fastllm::CUDA; input.dataDeviceIds = {device}; input.Allocate(false);
    std::vector<T> x(batch*hidden);
    for (int i = 0; i < batch*hidden; ++i) x[i] = Cast<T>(.3f*std::sin(i*.713f));
    Cuda(cudaMemcpy(input.cudaData,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
    std::vector<int32_t> routes(batch*topk),masked;
    std::vector<float> scores(batch*topk);
    for (int i = 0; i < batch*topk; ++i) {
        routes[i] = (i%13 == 0) ? -1 : i%experts;
        scores[i] = (i%2 ? 1 : -1)*float(i%7+1)/32;
    }
    std::unordered_set<int> selected{1,3};
    auto launch = [&] { return FastllmCudaMergeMOEGGUFHost(input,gate,workspace,output,
        table.data(),experts,routes.data(),scores.data(),topk,selected,cross); };
    if (type == GGML_TYPE_IQ1_M) {
        Require(!launch() && !output.cudaData,"IQ1_M host GEMM fallback not preserved");
        std::puts("PASS GGUF host IQ1_M retains per-expert GEMM");
        return;
    }
    input.dataType = fastllm::INT32;
    Require(!launch() && !output.cudaData,"unsupported host activation modified output");
    input.dataType = dtype;
    const int originalType = table[2]->ggmlType;
    table[2]->ggmlType = GGML_TYPE_Q4_0;
    const bool unsupported = launch(); table[2]->ggmlType = originalType;
    Require(!unsupported && !output.cudaData,"unsupported host format modified output");
    selected.insert(0); Require(!launch(),"shared expert admitted"); selected.erase(0);
    selected.insert(experts+1); Require(!launch() && !output.cudaData,"out-of-range expert admitted"); selected.erase(experts+1);
    input.Resize({32,hidden}); Require(!launch(),"decode entered host prefill"); input.Resize({batch,hidden});
    cudaGraph_t graph{};
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
    Require(!launch(),"host uploads admitted during graph capture");
    Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph)); Cuda(cudaGraphDestroy(graph));
    if (batch >= 1024) {
        Require(!FastllmCudaPrefetchMoeGGUFHost(table.data(), experts), "cold prefetch admitted");
        // Grow a previously used transfer/compute arena. The previous DMA
        // must finish before its backing allocation can be released.
        input.Resize({33, hidden});
        Require(launch(), "host prefill growth warmup rejected");
        input.Resize({batch, hidden});
    }
    for (int pass = 0; pass < (batch >= 1024 ? 4 : 3); ++pass) {
        selected = pass == 0 ? std::unordered_set<int>{1,3} :
            pass == 1 ? std::unordered_set<int>{2,4} : std::unordered_set<int>{1,2,3,4};
        if (pass >= 2) for (int e = 1; e <= experts; ++e) selected.insert(e);
        // Alias two immutable NUMA shards; restore ownership before assertions.
        std::vector<uint8_t *> originals;
        for (auto &w : owned) {
            originals.push_back(w->cpuData);
            if (pass) { w->numasData = {w->cpuData,w->cpuData+w->GetBytes()/2}; w->cpuData = nullptr; }
        }
        std::vector<uint8_t *> pinned;
        if (pass == 3) {
            for (size_t i = 0; i < owned.size(); ++i) {
                auto &w = *owned[i]; uint8_t *p = nullptr;
                Cuda(cudaHostAlloc(&p, w.GetBytes(), cudaHostAllocPortable));
                std::memcpy(p, originals[i], w.GetBytes());
                w.numasData = {p, p + w.GetBytes() / 2};
                pinned.push_back(p);
            }
            Require(FastllmCudaPrefetchMoeGGUFHost(table.data(), experts), "pinned prefetch rejected");
            // Reuse while the previous DMA may still be pending.
            Require(FastllmCudaPrefetchMoeGGUFHost(table.data(), experts), "prefetch reuse rejected");
            // Exercise consumer ordering across streams, then the empty
            // prefetch state after clearing the completed uploads below.
            FastllmCudaWaitMoeGGUFHostPrefetch(cudaStreamPerThread);
        } else if (batch >= 1024 && pass == 1) {
            Require(!FastllmCudaPrefetchMoeGGUFHost(table.data(), experts), "pageable prefetch admitted");
        }
        const bool ok = launch();
        if (pass == 3) {
            FastllmCudaClearMoeGGUFHostPrefetch();
            FastllmCudaWaitMoeGGUFHostPrefetch(cudaStreamPerThread);
        }
        for (auto *p : pinned) Cuda(cudaFreeHost(p));
        for (size_t i = 0; i < owned.size(); ++i) {
            owned[i]->cpuData = originals[i]; owned[i]->numasData.clear();
        }
        Require(ok,"host grouped prefill rejected fixture");
        std::vector<T> actual(batch*hidden),actualGate(batch*topk*inter);
        Cuda(cudaMemcpy(actual.data(),output.cudaData,actual.size()*sizeof(T),cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(actualGate.data(),gate.cudaData,actualGate.size()*sizeof(T),cudaMemcpyDeviceToHost));
        masked = routes;
        for (auto &e : masked) if (!selected.count(e+1)) e = -1;
        CheckReference(type,dtype,pass,batch,hidden,inter,topk,decoded,x,scores,masked,actual,true,true,actualGate);
        for (size_t i = 0; i < owned.size(); ++i) {
            Require(!owned[i]->cudaData,"host weight gained persistent CUDA storage");
            Require(std::memcmp(owned[i]->cpuData,packed[i].data(),packed[i].size()) == 0,
                "host packed weights were modified");
        }
    }
    FastllmCudaClearMoeGGUFHostPrefetch();
    std::printf("PASS GGUF host type=%d dtype=%d rows=%d inter=%d cross=%d device=%d\n",type,dtype,batch,inter,cross,device);
}

#ifdef USE_NUMAS
// A serial, whole-shard reference exercises the ordinary GEMM/quantize path,
// independently of the decoder's expert/worker splitting and fused Q8 writer.
static void CpuExpertReference(const float *input, float *output,
                              fastllm::Data &gate, fastllm::Data &down) {
    using namespace fastllm;
    const int hidden = gate.dims[1], inter = down.dims[1];
    const auto gateAct = gate.GetLinearActDataType(1), downAct = down.GetLinearActDataType(1);
    std::vector<uint8_t> x(GetDataBytes(gateAct, 1, hidden)), y(GetDataBytes(downAct, 1, inter));
    std::vector<float> gu(2 * inter), swiglu(inter);
    ConvertFromFloat32(x.data(), gateAct, input, 1, hidden);
    const int nodes = gate.numasData.size();
    for (int node = 0; node < nodes; ++node)
        MultiThreadGemmOp(x.data(), gateAct, gate.numasData[node], gate.GetDataType(),
            reinterpret_cast<uint8_t *>(gu.data() + node * 2 * inter / nodes), FLOAT32,
            1, hidden, 2 * inter, 0, 2 * inter / nodes).Run();
    MultiThreadCrossSwigluOp(gu.data(), inter, inter, swiglu.data(), 1, inter * 2, inter).Run();
    ConvertFromFloat32(y.data(), downAct, swiglu.data(), 1, inter);
    for (int node = 0; node < nodes; ++node)
        MultiThreadGemmOp(y.data(), downAct, down.numasData[node], down.GetDataType(),
            reinterpret_cast<uint8_t *>(output + node * hidden / nodes), FLOAT32,
            1, inter, hidden, 0, hidden / nodes).Run();
}

static void CheckExchangeRegistrationBoundary() {
    using namespace fastllm;
    // A 66 MiB gate/up matrix necessarily crosses the old 64 MiB cut,
    // regardless of the address returned by the host allocator.
    constexpr int experts = 16, hidden = 4096, inter = 4224;
    const std::vector<int> gateDims{2 * inter, hidden}, downDims{hidden, inter};
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> table(2 * (1 + experts));
    for (int i = 2; i < int(table.size()); ++i) {
        owned.push_back(std::make_unique<Data>(FLOAT16, i % 2 ? downDims : gateDims));
        table[i] = owned.back().get();
        table[i]->Allocate(false);
        std::memset(table[i]->cpuData, i, table[i]->GetBytes());
    }
    SetMoeCudaCacheBytes(experts * (table[2]->GetBytes() + table[3]->GetBytes()));
    constexpr int coldGate = 2 * experts;
    auto *source = table[coldGate]->cpuData;
    const size_t bytes = table[coldGate]->GetBytes();
    Data target(FLOAT16, gateDims);
    Gpu(target);
    std::vector<uint8_t> result(bytes);
    Require(PrepareMoeExchange({table}, {"cpu"}, 0, 1), "large typed exchange not mounted");
    // An unregistered source would bypass the boundary check entirely.
    void *alias = nullptr;
    const bool mapped = cudaHostGetDevicePointer(&alias, source, 0) == cudaSuccess && alias;
    const bool copied = mapped &&
        cudaMemcpy(target.cudaData, source, bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpyAsync(target.cudaData, source, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread) == cudaSuccess &&
        cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess &&
        cudaMemcpy(result.data(), target.cudaData, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    FastllmCudaReleaseMoeCache(table.data(), int(table.size()));
    Require(mapped, "cold expert matrix was not mapped");
    Require(copied, "whole expert upload crossed a CUDA host registration");
    Require(std::all_of(result.begin(), result.end(), [](uint8_t v) { return v == coldGate; }),
            "whole expert upload changed payload bytes");
}

template<int dim = 256, int topk = 4>
static void CheckTypedExchange(fastllm::DataType dtype, ggml_type gateType = GGML_TYPE_Q4_K) {
    using namespace fastllm;
    constexpr int experts = 24;
    // IQ gates use Q8_1 activations on the GPU and FP32 on the CPU. Make the
    // input exactly representable by both so a route can change device freely.
    const bool iqGate = dtype == DATA_GGUF_FORMAT && ExpectedStages(gateType, GGML_TYPE_Q6_K, 1).gate;
    auto graphInput = [iqGate](int i) {
        if (!iqGate) return std::cos(i * .09f);
        return (i % 32 ? (i * 59) % 255 - 127 : 127) / 128.f;
    };
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> table(2 * (experts + 1));
    std::vector<std::vector<uint8_t>> original;
    std::vector<std::vector<float>> decoded;
    for (int expert = 0; expert < experts; ++expert) for (int part = 0; part < 2; ++part) {
        const int rows = part ? dim : 2 * dim;
        const int seed = expert * 2 + part + 1;
        std::unique_ptr<Data> w;
        if (dtype == DATA_GGUF_FORMAT) {
            const auto type = part && gateType != GGML_TYPE_Q8_0 ? GGML_TYPE_Q6_K : gateType;
            const float scale = type == GGML_TYPE_IQ4_XS ? .00001f : .0001f * (1 + seed % 3);
            w = Weight(type, rows, dim, seed, false, scale);
        } else {
            w = std::make_unique<Data>(dtype, std::vector<int>{rows, dim});
            w->Allocate(false);
            if (dtype == FLOAT16) {
                for (int i=0; i<rows*dim; ++i)
                    reinterpret_cast<half *>(w->cpuData)[i] = __float2half(.03f*std::sin(.007f*i + seed));
            } else {
                w->blockK = w->blockM = 128;
                w->scales.resize(rows/128 * (dim/128));
                for (size_t j=0; j<w->scales.size(); ++j) w->scales[j] = .0001f * (1 + (seed+j)%13);
                for (int i=0; i<rows*dim; ++i) w->cpuData[i] = (i+seed)%127 | ((i/7+seed)%2 ? 128 : 0);
            }
        }
        if (dtype == DATA_GGUF_FORMAT) decoded.push_back(Decode(*w));
        else {
            auto &values = decoded.emplace_back(rows * dim);
            for (int i = 0; i < rows * dim; ++i) {
                if (dtype == FLOAT16) values[i] = float(reinterpret_cast<half *>(w->cpuData)[i]);
                else {
                    const unsigned code = w->cpuData[i], exp = (code >> 3) & 15, frac = code & 7;
                    values[i] = (code & 128 ? -1.f : 1.f) * std::ldexp(float(exp ? 8 + frac : frac), exp ? int(exp) - 10 : -9) *
                        w->scales[(i / dim / 128) * (dim / 128) + i % dim / 128];
                }
            }
        }
        if (expert == 0 && HostNVFP4DecodeSupported(FLOAT32)) {
            float x[dim], actual[dim]{};
            for (int c = 0; c < dim; ++c) x[c] = std::cos(c*.09f);
            const int first = 17, last = dim-3;
            HostExchangeDecodeRows(*w, x, actual, first, last, part == 0, FLOAT32, w->cpuData);
            const auto &values = decoded.back();
            auto dot = [&](int row) {
                double sum = 0;
                for (int c = 0; c < dim; ++c) sum += double(values[row*dim+c])*x[c];
                return sum;
            };
            double error = 0, norm = 0;
            for (int row = first; row < last; ++row) {
                double ref = dot(row);
                if (!part) ref = (ref / (1.0 + std::exp(-ref))) * dot(row+dim);
                error += std::pow(ref-actual[row],2); norm += ref*ref;
            }
            Require(norm > 0 && error < norm*1e-8, "CPU expert projection disagrees with unpacked FP64 reference");
        }
        original.emplace_back(w->cpuData, w->cpuData + w->GetBytes());
        table[2 + expert*2 + part] = w.get(); owned.push_back(std::move(w));
    }
    const size_t record = table[2]->GetBytes() + table[3]->GetBytes() +
        sizeof(float) * (table[2]->scales.size() + table[3]->scales.size());
    SetMoeCudaCacheBytes(16 * ((record + 127)/128*128));
    // A resident layer must really be on this GPU. Reject the plan before moving any expert.
    Require(HostNVFP4Graph::PrepareExchange({table, table}, {"cpu", "cuda:0"}, 0, topk).empty(),
            "typed exchange accepted CPU weights as a resident GPU layer");
    Require(owned.front()->cpuData != nullptr, "rejected placement took ownership of a weight");
    // A mixed GGUF model starts one decode scope on the first pool. The
    // graph below must still resolve the other pool's CPU/GPU dispatcher.
    std::vector<std::unique_ptr<Data>> peerWeights;
    std::vector<Data *> peer;
    if (dtype == DATA_GGUF_FORMAT && gateType == GGML_TYPE_Q5_K) {
        peer.resize(table.size());
        for (int e = 0; e < experts; ++e) {
            peer[2 + 2*e] = peerWeights.emplace_back(Weight(GGML_TYPE_Q4_K, 2*dim, dim, e)).get();
            peer[3 + 2*e] = peerWeights.emplace_back(Weight(GGML_TYPE_Q6_K, dim, dim, e)).get();
        }
        SetMoeCudaCacheBytes(16 * (record + peer[2]->GetBytes() + peer[3]->GetBytes()));
        Require(PrepareMoeExchange({peer, table}, {"cpu", "cpu"}, 0, topk), "mixed exchange not mounted");
    } else {
        Require(PrepareMoeExchange({table}, {"cpu"}, 0, topk), "typed exchange not mounted");
    }
    for (auto &w : owned) Require(!w->cpuData && IsMoeExchangeWeight(w.get()), "host shadow survived");
    for (int rows : {1, 8, 65}) {
        Data x(FLOAT16, {rows, dim}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk}), a, b;
        Gpu(x); Gpu(ids); Gpu(scores);
        std::vector<half> input(rows*dim), got(input.size()), ref(input.size());
        std::vector<int> ix(rows*topk); std::vector<float> s(ix.size());
        for (int i=0; i<int(input.size()); ++i) input[i] = __float2half(std::cos(i*.09f));
        for (int i=0; i<int(ix.size()); ++i) { ix[i] = (11 + i*5) % experts; s[i] = .1f * (1+i%topk); }
        Cuda(cudaMemcpy(x.cudaData,input.data(),input.size()*sizeof(half),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData,ix.data(),ix.size()*sizeof(int),cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData,s.data(),s.size()*sizeof(float),cudaMemcpyHostToDevice));
        Require(RunMoeExchange(x,ids,scores,a,table.data(),int(table.size())), "exchange projection failed");
        Require(RunCachedMoeRows(x,ids,scores,b,table.data(),int(table.size())), "indexed reference failed");
        Cuda(cudaMemcpy(got.data(),a.cudaData,got.size()*sizeof(half),cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(ref.data(),b.cudaData,ref.size()*sizeof(half),cudaMemcpyDeviceToHost));
        if (rows == 1)
            CheckReference(GGML_TYPE_F16, FLOAT16, 0, rows, dim, dim, topk, decoded, input, s, ix, got, false, false);
        double diff=0, norm=0;
        for (size_t i=0;i<got.size();++i) { double x=float(ref[i]); diff+=std::pow(float(got[i])-x,2); norm+=x*x; }
        Require(norm>0 && diff<norm*(dtype == DATA_GGUF_FORMAT ? .0016 : .000025), "typed prefill disagrees with indexed reference");
    }
    {
        // The model passes a three-dimensional boundary to the captured
        // single-token operator. Change routes without changing its addresses.
        Data x(FLOAT32, {1, 1, dim}), ids(INT32, {1, topk}), scores(FLOAT32, {1, topk}), output;
        Gpu(x); Gpu(ids); Gpu(scores);
        std::vector<float> input(dim), actual(dim), s(topk);
        std::vector<int32_t> ix(topk);
        for (int i = 0; i < dim; ++i) input[i] = graphInput(i);
        for (int i = 0; i < topk; ++i) s[i] = .1f * (i + 1);
        Cuda(cudaMemcpy(x.cudaData, input.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData, s.data(), topk * sizeof(float), cudaMemcpyHostToDevice));
        HostNVFP4Graph graph;
        Require(graph.Prepare(0, table, x, ids, scores, output), "typed expert graph not captured");
        for (int step = 0; step < 12; ++step) {
            for (int k = 0; k < topk; ++k) ix[k] = (step * 3 + k * 5) % experts;
            Cuda(cudaMemcpy(ids.cudaData, ix.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice));
            Require(graph.Launch(0), "typed expert graph replay failed");
            graph.Finish();
            Cuda(cudaMemcpy(actual.data(), output.cudaData, dim * sizeof(float), cudaMemcpyDeviceToHost));
            CheckReference(GGML_TYPE_F16, FLOAT32, step, 1, dim, dim, topk, decoded, input, s, ix, actual, false, false);
        }
    }
    // One captured expert plan must handle new routes without replacing its graph
    // or reading stale temporary-slot scales. Include non-power-of-two verifier widths.
#if defined(USE_NUMAS) && !defined(USE_ROCM) && CUDART_VERSION >= 11070
    if (HostNVFP4DecodeSupported(FLOAT32)) {
        for (const int rows : {8, 16, 24, 32, 65}) {
            Data x(FLOAT32, {rows, dim}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk}), output;
            Gpu(x); Gpu(ids); Gpu(scores);
            std::vector<float> input(rows * dim), actual(input.size()), s(rows * topk);
            std::vector<int32_t> ix(s.size());
            for (size_t i = 0; i < input.size(); ++i) input[i] = graphInput(int(i));
            for (size_t i = 0; i < s.size(); ++i) s[i] = .1f * (1 + i % topk);
            Cuda(cudaMemcpy(x.cudaData, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(scores.cudaData, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
            HybridMoeDecodeGroup step;
            auto &first = peer.empty() ? table : peer;
            Require(step.Begin(0, first.data(), int(first.size()), topk), "typed exchange decode scope unavailable");
            void *child = nullptr;
            void *handle = FastllmCudaCreateNativeMoeFullGraph(x, ids, scores, output,
                table.data(), int(table.size()), 0, nullptr, &child);
            HybridMoeGraph graph;
            Require(handle && child && graph.Compose({child}, {handle}), "typed exchange batch graph unavailable");
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t i = 0; i < ix.size(); ++i) {
                    ix[i] = (5 * i + 11 * pass) % experts;
                    if (pass && (i / topk) % 5 == 0) ix[i] = -1;
                }
                Cuda(cudaMemcpy(ids.cudaData, ix.data(), ix.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                Require(graph.Launch(), "typed exchange batch graph replay failed");
                Cuda(cudaMemcpy(actual.data(), output.cudaData, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CheckReference(GGML_TYPE_F32, FLOAT32, pass, rows, dim, dim, topk,
                    decoded, input, s, ix, actual, false, false);
            }
        }
    }
#endif
    FastllmCudaReleaseMoeCache(table.data(),int(table.size()));
    if (!peer.empty()) FastllmCudaReleaseMoeCache(peer.data(), int(peer.size()));
    for (size_t i=0;i<owned.size();++i)
        Require(owned[i]->cpuData && !std::memcmp(original[i].data(),owned[i]->cpuData,original[i].size()), "restored the wrong expert bytes");
    SetMoeCudaCacheBytes(0);
}

// Native safetensors carry no GGUF metadata. Check the same NUMA bytes as
// indexed decode projections and as interleaved, directly reusable prefill rows.
template <typename T>
static void RunNativeHalfCache(fastllm::DataType dtype, ggml_type type) {
    using namespace fastllm;
    constexpr int hidden = 256, inter = 128, experts = 96, topk = 4;
    WeightMap model;
    std::vector<Data *> weights(2 * (experts + 1));
    std::vector<std::vector<float>> reference;
    for (int expert = 0; expert < experts; ++expert) for (int part = 0; part < 2; ++part) {
        const int rows = part ? hidden : 2 * inter, cols = part ? inter : hidden;
        auto &weight = model.weight[std::to_string(2 * expert + part)];
        weight.dataType = dtype;
        weight.UpdateUnitSize();
        weight.Resize({rows, cols});
        weight.Allocate(false);
        reference.emplace_back(rows * cols);
        for (int i = 0; i < rows * cols; ++i) {
            T value = Cast<T>(.04f * std::sin(float(11 * expert + i % cols + 3 * (i / cols))));
            reinterpret_cast<T *>(weight.cpuData)[i] = value;
            reference.back()[i] = float(value);
        }
        weights[(expert + 1) * 2 + part] = &weight;
    }
    SetMoeCudaCacheBytes(16 * (weights[2]->GetBytes() + weights[3]->GetBytes()));
    PagedCacheManager pool;
    AllocateExpertPages(pool, 0, 32);
    FastllmCudaMoeCacheLayer layer{weights.data(), int(weights.size())};
    Require(!FastllmCudaPrepareMoeCache(&layer, 1), "unregistered native expert accepted");
    Require(FastllmCudaPrepareMoeCache(&layer, 1, [&] {
        for (size_t i = 2; i < weights.size(); ++i)
            RegisterNumas(weights[i], i % 2 ? "linear" : "linearSwiglu");
    }), "native 16-bit cache preparation failed");
    for (int rows : {1, 8}) {
        Data input(FLOAT32, {rows, hidden}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk}), gate, output;
        Gpu(input); Gpu(ids); Gpu(scores);
        std::vector<float> x(rows * hidden), score(rows * topk), actual(x.size());
        std::vector<int32_t> route(rows * topk);
        for (int i = 0; i < int(x.size()); ++i) x[i] = std::cos(float(i) * .07f);
        for (int i = 0; i < rows * topk; ++i) { route[i] = (i + rows) % 8; score[i] = (i % topk + 1) * .1f; }
        Cuda(cudaMemcpy(input.cudaData, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData, route.data(), route.size()*sizeof(int32_t), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData, score.data(), score.size()*sizeof(float), cudaMemcpyHostToDevice));
        auto launch = [&] {
            Require(FastllmCudaMergeMOECache(input, gate, output, weights.data(), int(weights.size()),
                static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk), "native projection failed");
        };
        auto check = [&] {
            Cuda(cudaMemcpy(actual.data(), output.cudaData, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
            CheckReference(type, FLOAT32, 0, rows, hidden, inter, topk, reference, x, score, route, actual, false, false);
        };
        launch();
        check();
        if (rows > 1) {
            // Preserve CPU-owned route positions when requests share an expert.
            std::vector<int32_t> slots(route.size(), -1);
            for (size_t i = 1; i < slots.size(); i += 3) slots[i] = 0;
            std::vector<float> grouped(route.size() * hidden), serial(grouped.size());
            NumasMoeDecodeExpertsBatch(x.data(), grouped.data(), rows, weights.data(), int(weights.size()),
                route.data(), slots.data(), score.data(), topk, 0);
            for (int r = 0; r < rows; ++r)
                NumasMoeDecodeExperts(x.data() + r * hidden, serial.data() + r * topk * hidden, weights.data(),
                    route.data() + r * topk, slots.data() + r * topk, topk, 0);
            for (size_t i = 0; i < serial.size(); ++i)
                Require(std::abs(grouped[i] - serial[i]) <= 1e-3f * std::max(1.f, std::abs(serial[i])),
                        "native CPU grouped routes differ from single-row decode");
        }
        FastllmCudaMoePrefillResidents residents;
        Require(FastllmCudaGetMoePrefillResidents(weights.data(), experts, residents, false) &&
            residents.nativeWeights && residents.sharedWeights, "prefill cannot borrow native weights");
        for (int part = 0; part < 2; ++part) {
            const int idx = route[0] * 2 + part;
            auto &weight = *weights[idx + 2];
            Require(residents.weights[idx] && !weight.numasData.empty() && !weight.cpuData, "missing resident or sole NUMA owner");
            std::vector<uint8_t> bytes(weight.GetBytes());
            Cuda(cudaMemcpy(bytes.data(), residents.weights[idx], bytes.size(), cudaMemcpyDeviceToHost));
            const size_t shard = bytes.size() / weight.numasData.size();
            for (size_t n = 0; n < weight.numasData.size(); ++n)
                Require(!std::memcmp(bytes.data() + n * shard, weight.numasData[n], shard), "resident payload differs from NUMA rows");
        }
        if (rows == 1 && pool.pageLoan) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            launch();
            Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            FastllmCudaShareMoePages(model, {&pool});
            std::vector<int> pages;
            for (int phase = 0; phase < 3; ++phase) {
                if (phase == 1) {
                    pool.ExtendPageIndices(pages, pool.maxPages);
                    Cuda(cudaMemset(pool.cudaData, 0x5a, pool.GetBytes()));
                } else if (phase == 2) {
                    pool.ReleasePageIndices(pages);
                    pool.RelendFreePages();
                }
                uint64_t stats[5];
                Require(fastllm_moe_cuda_cache_stats(0, stats, false) &&
                        (phase == 1 ? stats[3] == 16 : stats[3] == experts), "native cache slot bounds");
                std::vector<std::vector<Data *>> layers{weights};
                FastllmCudaResidentExperts view;
                Require(FastllmCudaGetResidentExperts(layers, 1, topk, view) == (phase != 1),
                        "native cache dispatch did not track page loans");
                if (phase != 1) {
                    // The NUMA source interleaves gate/up rows. A resident GPU
                    // projection must see the exact original dense row order.
                    for (int expert : {0, experts - 1}) for (int part = 0; part < 2; ++part) {
                        auto *v = (*view.layers[0])[2 * (expert + 1) + part];
                        const auto &expected = reference[2 * expert + part];
                        Require(v->dataType == dtype && v->cudaDataBorrowed &&
                                v->GetBytes() == expected.size() * sizeof(T), "native view changed precision");
                        std::vector<T> actual(expected.size());
                        Cuda(cudaMemcpy(actual.data(), v->cudaData, v->GetBytes(), cudaMemcpyDeviceToHost));
                        for (size_t j = 0; j < actual.size(); ++j)
                            Require(float(actual[j]) == expected[j], "resident native expert changed row order");
                    }
                    FastllmCudaRestoreHybridExperts(layers, 1);
                }
                for (int step = 0; step < 8; ++step) {
                    for (int k = 0; k < topk; ++k) route[k] = 8 + step * topk + k;
                    Cuda(cudaMemcpy(ids.cudaData, route.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice));
                    Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                    check();
                }
                if (phase == 1) {
                    std::vector<uint8_t> kv(pool.GetBytes());
                    Cuda(cudaMemcpy(kv.data(), pool.cudaData, kv.size(), cudaMemcpyDeviceToHost));
                    Require(std::all_of(kv.begin(), kv.end(), [](uint8_t b) { return b == 0x5a; }),
                            "native experts overwrote active KV");
                }
            }
            Cuda(cudaGraphExecDestroy(exec));
            Cuda(cudaGraphDestroy(graph));
        }
    }
    FastllmCudaReleaseMoeCache(weights.data(), int(weights.size()));
    SetMoeCudaCacheBytes(0);
}

static void RunSharedGGUFRecords() {
    using namespace fastllm_gguf_restore;
    constexpr int experts = 3;
    enum class Mode { FixedExpert, Batch, Promotion, PackedPromotion, Empty, Uploaded, Background };
    for (auto type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XXS,
                     GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                     GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                     GGML_TYPE_Q2_0, GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int shards : {1, 2}) {
            Record layout;
            layout.shards = shards;
            uint8_t *host = nullptr, *mapped = nullptr, *output = nullptr, *promoted = nullptr, *uploaded = nullptr;
            std::vector<uint8_t> canonical;
            std::vector<void *> sources;
            for (int expert = 0; expert < experts; ++expert) {
                auto gate = Weight(type, 512, 512, 17 + expert * 7, true);
                auto down = Weight(type, 512, 256, 21 + expert * 11, true);
                if (expert == 0) {
                    layout.downOffset = (gate->GetBytes() + 15) & ~size_t(15);
                    layout.stride = (layout.downOffset + down->GetBytes() + 127) & ~size_t(127);
                    canonical.resize(experts * layout.stride, 0);
                    Cuda(cudaHostAlloc(&host, canonical.size(), cudaHostAllocMapped | cudaHostAllocPortable));
                    Cuda(cudaHostGetDevicePointer(&mapped, host, 0));
                }
                auto *record = canonical.data() + expert * layout.stride;
                std::memcpy(record, gate->cpuData, gate->GetBytes());
                std::memcpy(record + layout.downOffset, down->cpuData, down->GetBytes());
                const size_t rowBytes = gate->GetBytes() / 512;
                for (int row = 0; row < 512; ++row)
                    std::memcpy(gate->cpuData + row * rowBytes,
                        record + (row / 2 + (row % 2) * 256) * rowBytes, rowBytes);
                gate->Repack(); down->Repack();
                for (int part = 0; part < 2; ++part) {
                    const auto &weight = part ? *down : *gate;
                    const size_t offset = expert * layout.stride + (part ? layout.downOffset : 0);
                    layout.weights[part] = {weight.ggmlType, weight.dims[0], weight.dims[1],
                        weight.GetBytes() / weight.dims[0]};
                    Require(Ordinary(weight.ggmlType) == type, "shared GGUF test did not retain its canonical format");
                    std::memcpy(host + offset, weight.cpuData, weight.GetBytes());
                    for (int node = 0; node < shards; ++node)
                        sources.push_back(mapped + offset + node * weight.GetBytes() / shards);
                }
            }
            const size_t outputBytes = experts * (layout.stride + 128);
            std::vector<uint8_t> expected(outputBytes), actual(outputBytes);
            const uint64_t offsets[] = {0, layout.stride + 128, 2 * (layout.stride + 128)};
            int32_t metadata[] = {2, 0, 1, 1, 2, 0, experts};
            void **pointers = nullptr;
            int32_t *ids = nullptr;
            uint64_t *slotOffsets = nullptr;
            Cuda(cudaMalloc(&pointers, sources.size() * sizeof(void *)));
            Cuda(cudaMemcpy(pointers, sources.data(), sources.size() * sizeof(void *), cudaMemcpyHostToDevice));
            Cuda(cudaMalloc(&ids, sizeof(metadata))); Cuda(cudaMalloc(&slotOffsets, sizeof(offsets)));
            Cuda(cudaMemcpy(slotOffsets, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
            Cuda(cudaMalloc(&output, outputBytes)); Cuda(cudaMalloc(&promoted, layout.stride));
            Cuda(cudaMalloc(&uploaded, layout.stride));
            Cuda(cudaMemcpy(uploaded, host + 2 * layout.stride, layout.stride, cudaMemcpyHostToDevice));
            // Cover host restoration, device-selected batches, D2D promotion,
            // empty requests, and restoration after a DMA upload.
            for (int copyBlocks : {1, 24, 64}) for (auto mode : {Mode::FixedExpert, Mode::Batch, Mode::Promotion, Mode::PackedPromotion, Mode::Empty, Mode::Uploaded, Mode::Background}) {
                std::fill(expected.begin(), expected.end(), 0xa5);
                metadata[6] = mode == Mode::Empty ? 0 : experts;
                Cuda(cudaMemcpy(promoted, mode == Mode::PackedPromotion ? host : canonical.data(),
                    layout.stride, cudaMemcpyHostToDevice));
                Cuda(cudaMemcpy(ids, metadata, sizeof(metadata), cudaMemcpyHostToDevice));
                Cuda(cudaMemset(output, 0xa5, outputBytes));
                if (mode == Mode::FixedExpert || mode == Mode::Uploaded || mode == Mode::Background) {
                    std::memcpy(expected.data(), canonical.data() + 2 * layout.stride, layout.stride);
                    // Uploaded records must work without a host pointer table.
                    const bool fromUpload = mode == Mode::Uploaded;
                    Cuda(CopyRecords(layout, fromUpload ? nullptr : pointers, output, cudaStreamPerThread,
                        nullptr, nullptr, nullptr, nullptr, fromUpload ? 0 : 2,
                        nullptr, -1, fromUpload ? uploaded : nullptr, false,
                        mode == Mode::Background ? 16 : copyBlocks));
                } else {
                    for (int i = 0; i < metadata[6]; ++i)
                        std::memcpy(expected.data() + offsets[metadata[experts + i]],
                            canonical.data() + metadata[i] * layout.stride, layout.stride);
                    Cuda(CopyRecords(layout, pointers, output, cudaStreamPerThread,
                        ids, ids + experts, ids + 2 * experts, slotOffsets, 0,
                        mode == Mode::Promotion || mode == Mode::PackedPromotion ? promoted : nullptr, 0,
                        nullptr, mode == Mode::PackedPromotion, copyBlocks));
                }
                Cuda(cudaMemcpy(actual.data(), output, outputBytes, cudaMemcpyDeviceToHost));
                if (actual != expected) {
                    const auto at = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
                    std::fprintf(stderr, "GGUF restore type=%d shards=%d mode=%d byte=%zu actual=%u expected=%u\n",
                        type, shards, int(mode), size_t(at), unsigned(actual[at]), unsigned(expected[at]));
                    Require(false, "shared GGUF restoration changed packed bytes");
                }
            }
            // Native admission must preserve every packed byte independently
            // of the GEMV implementation. Exercise dynamic counts and slot
            // permutations on replay, including empty and D2D-promoted requests.
            Cuda(cudaMemcpy(promoted, host, layout.stride, cudaMemcpyHostToDevice));
            for (int copyBlocks : {1, 24, 48}) {
            cudaGraph_t nativeGraph = nullptr;
            cudaGraphExec_t nativeExec = nullptr;
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            Cuda(CopyNativeRecords(layout, pointers, output, cudaStreamPerThread,
                ids, ids+experts, ids+2*experts, slotOffsets, 0, promoted, 0, copyBlocks));
            Cuda(cudaStreamEndCapture(cudaStreamPerThread, &nativeGraph));
            Cuda(cudaGraphInstantiate(&nativeExec, nativeGraph, nullptr, nullptr, 0));
            for (int replay = 0; replay < 4; ++replay) {
                std::fill(expected.begin(), expected.end(), 0xa5);
                metadata[6] = replay;
                for (int i = 0; i < experts; ++i) metadata[i] = (i+replay)%experts;
                Cuda(cudaMemcpy(ids, metadata, sizeof(metadata), cudaMemcpyHostToDevice));
                Cuda(cudaMemset(output, 0xa5, outputBytes));
                for (int i = 0; i < metadata[6]; ++i) {
                    auto *record = expected.data()+offsets[metadata[experts+i]];
                    std::fill_n(record, layout.stride, 0);
                    for (int part = 0; part < 2; ++part) {
                        const size_t offset = part ? layout.downOffset : 0;
                        const auto &w = layout.weights[part];
                        std::memcpy(record+offset, host+metadata[i]*layout.stride+offset,
                            size_t(w.rows)*w.rowBytes);
                    }
                }
                Cuda(cudaGraphLaunch(nativeExec, cudaStreamPerThread));
                Cuda(cudaMemcpy(actual.data(), output, outputBytes, cudaMemcpyDeviceToHost));
                Require(actual == expected, "native GGUF graph transfer changed payload or padding");
            }
            Cuda(cudaGraphExecDestroy(nativeExec)); Cuda(cudaGraphDestroy(nativeGraph));
            }
            Cuda(cudaFree(pointers)); Cuda(cudaFree(ids)); Cuda(cudaFree(slotOffsets));
            Cuda(cudaFree(output)); Cuda(cudaFree(promoted)); Cuda(cudaFree(uploaded)); Cuda(cudaFreeHost(host));
        }
    }
}

static void RunHybrid(ggml_type format, int rows, bool single = false, bool frequency = false,
                      fastllm::DataType inputType = fastllm::FLOAT32, bool noCache = false,
                      bool large = false, bool verifyDynamic = false, bool stableWidth = false,
                      bool elastic = false) {
    using namespace fastllm;
    constexpr int topk = 7, steps = 18;
    const int experts = elastic ? 49 : 24;
    int hidden = 256;
    const int ranks = single ? 1 : 2;
    uint64_t frequencyHits = 0, frequencyMisses = 0;
    bool sawFrequencyAdmission = false;
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> tables[2];
    std::vector<Data *> oracleTables[2];
    FastllmCudaMoeCacheLayer layers[2];
    FastllmCudaMoeCacheLayer oracleLayers[2];
    size_t stride = 0;
    for (int layer = 0; layer < 2; ++layer) {
        const int inter = large ? 768 + layer * 256 : (layer + 1) * 256;
        const int width = stableWidth ? (large ? 2560 : 256) :
            (large ? 2560 + layer * 512 : (layer + 1) * 256);
        tables[layer].resize(2 * (experts + 1));
        if (noCache) oracleTables[layer].resize(tables[layer].size());
        for (int e = 0; e < experts; ++e) for (int part = 0; part < 2; ++part) {
            const auto type = layer == 0 ? (part == 0 ? format : GGML_TYPE_Q2_0) :
                (part == 0 ? GGML_TYPE_IQ2_XS : format);
            auto w = Weight(type, part == 0 ? inter * 2 : width,
                            part == 0 ? width : inter, 11 * e + part);
            tables[layer][2 * (e + 1) + part] = w.get(); owned.push_back(std::move(w));
            if (noCache) {
                auto oracle = Weight(type, part == 0 ? inter * 2 : width,
                                     part == 0 ? width : inter, 11 * e + part);
                oracleTables[layer][2 * (e + 1) + part] = oracle.get();
                owned.push_back(std::move(oracle));
            }
        }
        stride = std::max(stride, (tables[layer][2]->GetBytes() + 15) / 16 * 16 + tables[layer][3]->GetBytes());
        layers[layer] = {tables[layer].data(), int(tables[layer].size())};
        if (noCache) oracleLayers[layer] = {oracleTables[layer].data(), int(oracleTables[layer].size())};
    }
    SetMoeCudaCacheBytes(16 * ((stride + 127) / 128 * 128));
    WeightMap model;
    PagedCacheManager pools[2];
    std::vector<int> pages[2];
    if (elastic) {
        auto &key = model.weight["gate"];
        key.CopyFrom(*tables[0][2]);
        tables[0][2] = &key;
        for (int rank = 0; rank < ranks; ++rank) {
            Cuda(cudaSetDevice(rank));
            AllocateExpertPages(pools[rank], rank);
        }
        Cuda(cudaSetDevice(0));
    }
    uint64_t oracleStats[5]{};
    if (noCache) {
        Require(FastllmCudaPrepareMoeCache(oracleLayers, 2, {}), "zero-cache GPU reference preparation failed");
        Require(FastllmCudaCanRunMoeCache(oracleTables[0].data(), oracleTables[0].size()),
                "zero-cache GPU reference allocation failed");
        Require(fastllm_moe_cuda_cache_stats(0, oracleStats, false), "reference statistics unavailable");
        setenv("FASTLLM_MOE_CUDA_CACHE_BYTES_0", "0", 1);
        if (!single) setenv("FASTLLM_MOE_CUDA_CACHE_BYTES_1", "0", 1);
    }
    Require(FastllmCudaPrepareMoeCache(layers, 2, [&] {
        for (auto &table : tables) for (size_t i = 2; i < table.size(); ++i)
            RegisterNumas(table[i], i % 2 == 0 ? "linearSwiglu" : "linearColumn");
    }), "GGUF hybrid preparation failed");
    if (noCache) Require(!FastllmCudaCanRunMoeCache(tables[0].data(), tables[0].size()),
                         "zero-cache decode must not advertise a graph-capturable resident cache");
    for (auto &table : tables)
        Require(CanRunNumasMoeDecodeExperts(table.data(), table.size()), "GGUF CPU subset unavailable");
    std::shared_ptr<FastllmCudaMoeExpertParallel> context;
    if (!single) context = FastllmCudaCreateMoeExpertParallel(ranks);
    const bool peerAccess = !single && FastllmCudaPeerAccessInit({0, 1});
    Data input[2]{{inputType, {rows, hidden}}, {inputType, {rows, hidden}}}, output[2], referenceInput;
    for (int rank = 0; rank < ranks; ++rank) {
        Cuda(cudaSetDevice(rank)); input[rank].ToDevice(CUDA, std::vector<int>{rank}); input[rank].Allocate(false);
    }
    Cuda(cudaSetDevice(0));
    Data ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk}), gpuGate, gpuOutput;
    Gpu(ids); Gpu(scores);
    std::vector<float> x(rows * hidden), score(rows * topk), cpu(rows * topk * hidden),
        serial(cpu.size()), gpu(rows * hidden), actual[2]{std::vector<float>(rows * hidden), std::vector<float>(rows * hidden)};
    std::vector<int32_t> route(rows * topk), mask(rows * topk, -1);
    for (int step = 0; step < steps; ++step) {
        if (elastic && pools[0].pageLoan && pools[1].pageLoan && step >= 4 && step % 2 == 0) {
            // Wait until both ranks have established their ownership. Reclaim
            // and restore one side at a time between complete two-layer passes.
            if (step == 4) FastllmCudaShareMoePages(model, {&pools[1], &pools[0], &pools[1]});
            for (int rank = 0; rank < ranks; ++rank) {
                Cuda(cudaSetDevice(rank));
                auto &pool = pools[rank];
                if (step == 6 + 2 * rank) {
                    pool.ExtendPageIndices(pages[rank], pool.maxPages);
                    Cuda(cudaMemset(pool.cudaData, 0x5a + rank, pool.GetBytes()));
                } else if (step == 10 + 2 * rank) {
                    std::vector<uint8_t> kv(pool.GetBytes());
                    Cuda(cudaMemcpy(kv.data(), pool.cudaData, kv.size(), cudaMemcpyDeviceToHost));
                    Require(std::all_of(kv.begin(), kv.end(), [rank](uint8_t x) { return x == 0x5a + rank; }),
                            "rank overwrote active KV pages");
                    pool.ReleasePageIndices(pages[rank]);
                    pages[rank].clear();
                    pool.RelendFreePages();
                }
                // Two layers, 25 even and 24 odd experts. The local cache
                // must never claim payload for experts on its peer.
                uint64_t stats[5]{};
                const int expected = pages[rank].empty() ? 2 * (25 - rank) : 16;
                Require(fastllm_moe_cuda_cache_stats(rank, stats, false) && stats[3] == expected,
                        "incorrect rank-local elastic cache capacity");
            }
            std::vector<std::vector<Data *>> targets{tables[0], tables[1]};
            for (int rank = 0; rank < ranks; ++rank) {
                Cuda(cudaSetDevice(rank));
                FastllmCudaResidentExperts view;
                Require(!FastllmCudaGetResidentExperts(targets, 2, topk, view, 1-rank, ranks),
                        "borrowed a peer's expert mapping");
                Require(FastllmCudaGetResidentExperts(targets, 2, topk, view, rank, ranks) == pages[rank].empty(),
                        "rank-local resident view did not follow KV ownership");
                if (!pages[rank].empty()) continue;
                for (int t = 0; t < 2; ++t) {
                    const auto &local = *view.layers[t];
                    Require(local.size() == 2 * (1 + (experts + ranks - 1 - rank) / ranks),
                            "incorrect number of resident expert pairs");
                    for (int e = rank; e < experts; e += ranks) {
                        const auto *v = local[2 * (1 + e/ranks)];
                        Require(v && v->cudaDataBorrowed && v->cudaData && v->dataDeviceIds == std::vector<int>{rank} &&
                                v->dims == targets[t][2*(e+1)]->dims, "invalid rank-local expert");
                    }
                }
            }
            Cuda(cudaSetDevice(0));
            FastllmCudaRestoreHybridExperts(targets, 2);
        }
        const int layer = step % 2;
        auto &table = tables[layer];
        hidden = table[2]->dims[1];
        x.resize(rows * hidden); cpu.resize(rows * topk * hidden); serial.resize(cpu.size());
        gpu.resize(x.size()); actual[0].resize(x.size()); actual[1].resize(x.size());
        for (int i = 0; i < int(x.size()); ++i) x[i] = float((i * 13) % 31 - 15) / 64;
        std::vector<uint16_t> packed;
        if (inputType != FLOAT32) {
            packed.resize(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                // Include values requiring rounding; CPU and GPU references
                // must use the value represented by the actual input dtype.
                const float value = x[i] + .000123f;
                if (inputType == FLOAT16) {
                    const half v = __float2half_rn(value);
                    packed[i] = __half_as_ushort(v); x[i] = __half2float(v);
                } else {
                    const __nv_bfloat16 v = __float2bfloat16_rn(value);
                    packed[i] = __bfloat16_as_ushort(v); x[i] = __bfloat162float(v);
                }
            }
        }
        for (int rank = 0; rank < ranks; ++rank) {
            Cuda(cudaSetDevice(rank)); input[rank].Resize({rows, hidden}); input[rank].Allocate(false);
            Cuda(cudaMemcpy(input[rank].cudaData, inputType == FLOAT32 ? (void *)x.data() : (void *)packed.data(),
                x.size() * (inputType == FLOAT32 ? 4 : 2), cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < rows * topk; ++r) {
            const int k = r % topk;
            route[r] = (k == 6 ? 1 : (k + (verifyDynamic ? r / topk : 0)) % 6) + (step >= 10 ? 12 : 0);
            score[r] = k == 3 ? 0 : k == 5 ? -.125f : float(k + 1) / 32;
        }
        NumasMoeDecodeExpertsBatch(x.data(), cpu.data(), rows, table.data(), table.size(),
            route.data(), mask.data(), score.data(), topk, layer);
        if (rows > 1 && verifyDynamic) {
            std::vector<float> overlapped(cpu.size(), 0);
            int submitted = 0;
            NumasMoeDecodeExpertsBatchWithOverlap(x.data(), overlapped.data(), rows,
                table.data(), table.size(), route.data(), mask.data(), score.data(),
                topk, layer, [&] { ++submitted; });
            Require(submitted == 1 && overlapped == cpu,
                    "batch overlap changed CPU arithmetic or callback count");
            if (step == 0) {
                bool caught = false;
                try {
                    NumasMoeDecodeExpertsBatchWithOverlap(x.data(), overlapped.data(), rows,
                        table.data(), table.size(), route.data(), mask.data(), score.data(),
                        topk, layer, [] { throw std::runtime_error("batch callback failure"); });
                } catch (const std::runtime_error &) { caught = true; }
                Require(caught, "batch overlap swallowed callback exception");
                std::vector<int32_t> gpuMask(rows * topk, 0);
                std::fill(overlapped.begin(), overlapped.end(), 123.f);
                submitted = 0;
                NumasMoeDecodeExpertsBatchWithOverlap(x.data(), overlapped.data(), rows,
                    table.data(), table.size(), route.data(), gpuMask.data(), score.data(),
                    topk, layer, [&] { ++submitted; });
                Require(submitted == 1 && std::all_of(overlapped.begin(), overlapped.end(),
                    [](float x) { return x == 123.f; }), "GPU-only batch touched CPU output");
                // The first row may be entirely cached; overlap a later CPU row.
                std::fill(gpuMask.begin() + topk, gpuMask.end(), -1);
                submitted = 0;
                NumasMoeDecodeExpertsBatchWithOverlap(x.data(), overlapped.data(), rows,
                    table.data(), table.size(), route.data(), gpuMask.data(), score.data(),
                    topk, layer, [&] { ++submitted; });
                Require(submitted == 1 && std::equal(overlapped.begin() + topk * hidden,
                    overlapped.end(), cpu.begin() + topk * hidden), "later CPU row overlap differs");
            }
        }
        if (rows == 1) {
            std::vector<float> overlapped(cpu.size(), 0);
            int submitted = 0;
            NumasMoeDecodeExpertsWithOverlap(x.data(), overlapped.data(), table.data(),
                route.data(), mask.data(), topk, layer, [&] { ++submitted; });
            Require(submitted == 1 && overlapped == cpu,
                    "overlap changed CPU expert arithmetic or callback count");
            if (step == 0) {
                double cpuUs = 0;
                auto begin = std::chrono::steady_clock::now();
                NumasMoeDecodeExpertsWithOverlap(x.data(), overlapped.data(), table.data(),
                    route.data(), mask.data(), topk, layer,
                    [] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); },
                    nullptr, 0.f, 32, &cpuUs);
                const double wallUs = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - begin).count();
                Require(cpuUs > 0 && cpuUs < wallUs * .5 && overlapped == cpu,
                        "unscored CPU timing included callback stall or changed arithmetic");
                bool caught = false;
                try {
                    NumasMoeDecodeExpertsWithOverlap(x.data(), overlapped.data(), table.data(),
                        route.data(), mask.data(), topk, layer,
                        [] { throw std::runtime_error("expected submit failure"); });
                } catch (const std::runtime_error &) { caught = true; }
                Require(caught, "overlap callback failure was swallowed");
                // Reuse immediately: failure must drain the borrowed jobs.
                NumasMoeDecodeExpertsWithOverlap(x.data(), overlapped.data(), table.data(),
                    route.data(), mask.data(), topk, layer, [] {});
                Require(overlapped == cpu, "overlap failure left expert workers active");
            }
        }
        for (int r = 0; r < rows * topk; ++r)
            CpuExpertReference(x.data() + (r / topk) * hidden, serial.data() + r * hidden,
                *table[2 * (route[r] + 1)], *table[2 * (route[r] + 1) + 1]);
        for (size_t i = 0; i < cpu.size(); ++i)
            Require(std::isfinite(cpu[i]) && std::abs(cpu[i] - serial[i]) < 3e-5f * (1 + std::abs(serial[i])),
                    "GGUF CPU decoder differs from serial GEMM/quantize reference");
        Cuda(cudaSetDevice(0));
        const Data *oracleInput = &input[0];
        if (inputType != FLOAT32) {
            referenceInput.dataType = FLOAT32;
            referenceInput.Resize({rows, hidden});
            referenceInput.ToDevice(CUDA, std::vector<int>{0}); referenceInput.Allocate(false);
            Cuda(cudaMemcpy(referenceInput.cudaData, x.data(), x.size()*4, cudaMemcpyHostToDevice));
            oracleInput = &referenceInput;
        }
        Cuda(cudaMemcpy(ids.cudaData, route.data(), route.size()*4, cudaMemcpyHostToDevice));
        std::vector<float> lower(rows * hidden, 0), upper(lower.size(), 0), gpuExpected(lower.size(), 0);
        // Cache GPU and CPU arithmetic may round differently: independently
        // bound each weighted route, then verify neither duplication nor loss.
        for (int k = 0; k < topk; ++k) {
            std::vector<float> one(rows * topk, 0);
            for (int row = 0; row < rows; ++row) one[row * topk + k] = 1;
            Cuda(cudaMemcpy(scores.cudaData, one.data(), one.size()*4, cudaMemcpyHostToDevice));
            auto &gpuReference = noCache ? oracleTables[layer] : table;
            Require(FastllmCudaMergeMOECache(*oracleInput, gpuGate, gpuOutput, gpuReference.data(), gpuReference.size(),
                static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk), "GPU oracle rejected");
            Cuda(cudaMemcpy(gpu.data(), gpuOutput.cudaData, gpu.size()*4, cudaMemcpyDeviceToHost));
            for (int c = 0; c < rows * hidden; ++c) {
                const int r = (c / hidden) * topk + k;
                const float a = serial[r * hidden + c % hidden] * score[r], b = gpu[c] * score[r];
                lower[c] += std::min(a,b); upper[c] += std::max(a,b);
                gpuExpected[c] += b;
            }
        }
        if ((frequency || verifyDynamic) && !noCache) {
            // Model a prefill changing the real cache between decode requests.
            // Fill with other experts, forcing the partial partition to miss.
            std::vector<int32_t> cold;
            for (int e = 0; e < experts; ++e)
                if (std::find(route.begin(), route.end(), e) == route.end()) cold.push_back(e);
            for (int start = 0; start < int(cold.size()); start += topk) {
                std::vector<int32_t> refill(topk);
                for (int k = 0; k < topk; ++k) refill[k] = cold[(start+k)%cold.size()];
                Cuda(cudaMemcpy(ids.cudaData,refill.data(),topk*4,cudaMemcpyHostToDevice));
                Data firstRow;
                firstRow.FakeFrom(input[0], 0); firstRow.Resize({1, hidden});
                firstRow.dataDeviceIds = input[0].dataDeviceIds;
                Require(FastllmCudaMergeMOECache(firstRow,gpuGate,gpuOutput,table.data(),table.size(),
                    static_cast<int32_t *>(ids.cudaData),static_cast<float *>(scores.cudaData),topk),
                    "frequency prefill refill failed");
            }
            if (verifyDynamic) {
                std::vector<int32_t> resident(topk, route[0]);
                Cuda(cudaMemcpy(ids.cudaData, resident.data(), topk * 4, cudaMemcpyHostToDevice));
                Data firstRow;
                firstRow.FakeFrom(input[0], 0); firstRow.Resize({1, hidden});
                firstRow.dataDeviceIds = input[0].dataDeviceIds;
                Require(FastllmCudaMergeMOECache(firstRow, gpuGate, gpuOutput, table.data(), table.size(),
                    static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk),
                    "verify mixed-residency setup failed");
            }
            Cuda(cudaMemcpy(ids.cudaData,route.data(),route.size()*4,cudaMemcpyHostToDevice));
        }
        Cuda(cudaMemcpy(scores.cudaData, score.data(), score.size()*4, cudaMemcpyHostToDevice));
        // PP attention ownership alternates without changing physical expert
        // ownership. Verify both routing roots against the same CPU/GPU oracle.
        const int routingRank = single ? 0 : step % ranks;
        Data movedIds, movedScores;
        if (routingRank != 0) {
            movedIds.CopyFrom(ids); movedScores.CopyFrom(scores);
            movedIds.ToDevice(CUDA, std::vector<int>{routingRank});
            movedScores.ToDevice(CUDA, std::vector<int>{routingRank});
        }
        const Data &routedIds = routingRank == 0 ? ids : movedIds;
        const Data &routedScores = routingRank == 0 ? scores : movedScores;
        std::exception_ptr errors[2]; bool accepted[2]{};
        auto run = [&](int rank) {
            try {
                Cuda(cudaSetDevice(rank)); Data empty;
                // Alternate local and peer inputs, exercising both PP routing
                // owners and FP32/FP16/BF16 conversion against the same oracle.
                const Data &rankInput = peerAccess && step % 4 >= 2 ? input[routingRank] : input[rank];
                Data sharedScratch(FLOAT32, {1, hidden}); Gpu(sharedScratch);
                int callbacks = 0;
                auto parallel = [&] {
                    ++callbacks;
                    Cuda(cudaMemsetAsync(sharedScratch.cudaData, 0, sharedScratch.GetBytes(), cudaStreamPerThread));
                };
                if (single && step == 0) {
                    Data invalidIds; invalidIds.FakeFrom(ids, 0); invalidIds.Resize({rows, 0});
                    Require(!FastllmCudaMergeMOEHybrid(input[rank], invalidIds, scores, output[rank],
                        table.data(), table.size(), layer, parallel) && callbacks == 0,
                        "rejected hybrid launched its shared branch");
                }
                if (!single && step < ranks && inputType != FLOAT32) {
                    Data invalidIds;
                    invalidIds.FakeFrom(routedIds, 0);
                    invalidIds.Resize({rows, 0});
                    Require(!FastllmCudaMergeMOEExpertParallel(*context, rank, rankInput,
                        rank == routingRank ? invalidIds : empty, rank == routingRank ? routedScores : empty,
                        output[rank], table.data(), table.size(), layer, [] {}, routingRank),
                        "EP accepted invalid routes");
                }
                cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
                if (single && verifyDynamic && !noCache && (step == 0 || step == 8)) {
                    // Capture before admission, then replay after the verifier
                    // publishes a new event. The graph must wait for that update.
                    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                    Require(FastllmCudaMergeMOECache(*oracleInput, gpuGate, gpuOutput,
                        table.data(), table.size(), static_cast<int32_t *>(ids.cudaData),
                        static_cast<float *>(scores.cudaData), topk), "post-verify graph rejected");
                    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                    Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                }
                if (frequency) {
                    uint64_t previousHits = 0;
                    for (int repeat = 0; repeat < 3; ++repeat) {
                        uint64_t before[5]{}, after[5]{};
                        Require(fastllm_moe_cuda_cache_stats(rank, before, false), "cache statistics unavailable");
                        void *state = FastllmCudaBeginMoeDecode(table.data(),table.size(),topk);
                        Require(state != nullptr, "frequency decode policy unavailable");
                        accepted[rank] = FastllmCudaMergeMOEHybrid(input[rank],ids,scores,output[rank],
                            table.data(),table.size(),layer,parallel);
                        // End must fence current cache readers itself before
                        // overwriting slots on its asynchronous admission stream.
                        FastllmCudaEndMoeDecode(state);
                        Require(accepted[rank], "frequency hybrid rejected");
                        Require(fastllm_moe_cuda_cache_stats(rank, after, false), "cache statistics unavailable");
                        const uint64_t hits = after[0] - before[0], misses = after[1] - before[1];
                        Require(hits + misses == topk, "frequency cache lost or duplicated a route");
                        frequencyHits += hits;
                        frequencyMisses += misses;
                        sawFrequencyAdmission |= repeat > 0 && hits > previousHits;
                        previousHits = hits;
                        Cuda(cudaMemcpy(actual[rank].data(), output[rank].cudaData,
                            actual[rank].size()*4, cudaMemcpyDeviceToHost));
                        for (size_t c = 0; c < lower.size(); ++c) {
                            const float tol = 3e-5f * (1 + std::max(std::abs(lower[c]), std::abs(upper[c])));
                            Require(std::isfinite(actual[rank][c]) && actual[rank][c] >= lower[c]-tol &&
                                actual[rank][c] <= upper[c]+tol, "frequency admission corrupted a route");
                        }
                    }
                } else if (single) {
                    // A zero-slot cache uses temporary GPU staging under an
                    // explicit decode scope, as the model does. Without this
                    // scope the legacy demand-fill entry point must reject it.
                    void *scope = noCache ? FastllmCudaBeginMoeDecode(table.data(), table.size(), topk) : nullptr;
                    Require(!noCache || scope, "zero-cache verifier scope unavailable");
                    accepted[rank] = FastllmCudaMergeMOEHybrid(input[rank], ids, scores, output[rank],
                        table.data(), table.size(), layer, parallel);
                    if (scope) FastllmCudaEndMoeDecode(scope);
                } else {
                    cudaGraph_t readGraph = nullptr;
                    cudaGraphExec_t readExec = nullptr;
                    bool preparedReadback = false;
                    if (!noCache && step >= ranks &&
                            rank == routingRank && GetFastllmEnv().cudaGraph) {
                        Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                        preparedReadback = FastllmCudaMoeExpertParallelReadback(*context, rank,
                            rankInput, routedIds, routedScores);
                        Cuda(cudaStreamEndCapture(cudaStreamPerThread, &readGraph));
                        // Changing hidden width needs the ordinary Prepare() path;
                        // stable widths must capture and use the mapped readback.
                        Require(preparedReadback == stableWidth, "graph readback shape guard failed");
                        if (preparedReadback) {
                            Cuda(cudaGraphInstantiate(&readExec, readGraph, nullptr, nullptr, 0));
                            Cuda(cudaGraphLaunch(readExec, cudaStreamPerThread));
                            Cuda(cudaGraphLaunch(readExec, cudaStreamPerThread));
                        } else {
                            Cuda(cudaGraphDestroy(readGraph)); readGraph = nullptr;
                        }
                    }
                    accepted[rank] = FastllmCudaMergeMOEExpertParallel(*context, rank, rankInput,
                        rank == routingRank ? routedIds : empty, rank == routingRank ? routedScores : empty,
                        output[rank], table.data(), table.size(), layer, [] {}, routingRank, preparedReadback);
                    if (readExec) {
                        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                        Cuda(cudaGraphExecDestroy(readExec)); Cuda(cudaGraphDestroy(readGraph));
                    }
                }
                if (exec) {
                    Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
                    Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                    Cuda(cudaMemcpy(gpu.data(), gpuOutput.cudaData, gpu.size()*4, cudaMemcpyDeviceToHost));
                    for (size_t c = 0; c < gpu.size(); ++c)
                        Require(std::isfinite(gpu[c]) && std::abs(gpu[c] - gpuExpected[c]) <=
                            3e-5f * (1 + std::abs(gpuExpected[c])), "post-verify graph read stale cache contents");
                    Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph));
                }
                if (accepted[rank]) Cuda(cudaMemcpy(actual[rank].data(), output[rank].cudaData,
                    actual[rank].size()*4, cudaMemcpyDeviceToHost));
                if (single) Require(callbacks == (frequency ? 3 : 1), "hybrid shared callback count changed");
            } catch (const std::exception &error) {
                std::fprintf(stderr, "EP fixture rank %d step %d: %s\n", rank, step, error.what());
                errors[rank] = std::current_exception();
            } catch (...) { errors[rank] = std::current_exception(); }
        };
        if (single) run(0);
        else { std::thread a(run,0), b(run,1); a.join(); b.join(); }
        for (int rank = 0; rank < ranks; ++rank) {
            if (errors[rank]) std::rethrow_exception(errors[rank]);
            Require(accepted[rank], "GGUF EP hybrid path rejected");
        }
        if (peerAccess) {
            Cuda(cudaSetDevice(routingRank));
            Require(FastllmCudaAddTo(output[routingRank], output[1-routingRank], 1.0f),
                    "peer result addition rejected");
            std::vector<float> sum(rows * hidden);
            Cuda(cudaMemcpy(sum.data(), output[routingRank].cudaData, sum.size()*4, cudaMemcpyDeviceToHost));
            for (size_t c = 0; c < sum.size(); ++c)
                Require(sum[c] == actual[0][c] + actual[1][c], "peer result addition changed values");
        }
        for (size_t c = 0; c < lower.size(); ++c) {
            const float v = actual[0][c] + (single ? 0 : actual[1][c]);
            const float tol = 3e-5f * (1 + std::max(std::abs(lower[c]), std::abs(upper[c])));
            Require(std::isfinite(v) && v >= lower[c]-tol && v <= upper[c]+tol, "GGUF EP lost or duplicated a route");
        }
    }
    if (frequency) {
        Require(noCache ? frequencyHits == 0 && frequencyMisses > 0 && !sawFrequencyAdmission :
                frequencyHits && frequencyMisses && sawFrequencyAdmission,
                "frequency policy did not exercise CPU, GPU and admission");
        uint64_t routes[8];
        Require(fastllm_moe_cuda_cache_route_stats(0, routes), "hybrid route counters unavailable");
        Require(routes[4] > routes[6] && routes[5] > 0,
                "frequency decode did not exercise staged GPU misses and NUMA");
        Require(routes[4] + routes[5] == routes[1] && routes[2] + routes[3] == routes[1],
                "staging lost or double-counted an expert route");
        if (noCache) {
            uint64_t after[5]{};
            Require(fastllm_moe_cuda_cache_stats(0, after, false), "zero-cache statistics unavailable");
            Require(after[2] == oracleStats[2] && after[3] == oracleStats[3] && routes[2] == 0 && routes[6] == 0,
                    "zero-cache decode allocated resident payload or admitted an expert");
        }
        std::printf("FREQUENCY gpu=%llu cpu=%llu\n",
            (unsigned long long)frequencyHits, (unsigned long long)frequencyMisses);
    }
    if (verifyDynamic && single) {
        uint64_t routes[8]{};
        Require(fastllm_moe_cuda_cache_route_stats(0, routes), "verify route counters unavailable");
        Require(routes[4] > routes[6] && routes[5] > 0 && (noCache || routes[6] > 0),
                "verify did not exercise resident GPU, staged GPU misses and NUMA");
        Require(routes[4] + routes[5] == routes[1] && routes[2] + routes[3] == routes[1],
                "verify staging lost or duplicated routes");
        if (noCache) {
            uint64_t after[5]{};
            Require(fastllm_moe_cuda_cache_stats(0, after, false) &&
                after[2] == oracleStats[2] && after[3] == oracleStats[3] && routes[6] == 0,
                "verify staging unexpectedly allocated resident cache");
        }
        std::printf("VERIFY rows=%d resident=%llu staged=%llu cpu=%llu\n", rows,
            (unsigned long long)routes[6], (unsigned long long)(routes[4] - routes[6]),
            (unsigned long long)routes[5]);
    }
    if (!single) {
        const auto stats = FastllmCudaGetMoeExpertParallelStats(*context);
        Require(stats.steps == steps &&
                stats.cpuRoutes + stats.gpuRoutes[0] + stats.gpuRoutes[1] == uint64_t(steps * rows * topk),
                "parallel staging lost or duplicated route ownership");
        if (verifyDynamic) {
            for (int rank = 0; rank < ranks; ++rank) {
                Require(stats.gpuRoutes[rank] > stats.residentRoutes[rank],
                        "parallel rank never uploaded a missed expert");
                if (noCache) Require(stats.residentRoutes[rank] == 0,
                                     "zero-cache parallel rank reported a resident expert");
            }
        }
        Cuda(cudaSetDevice(1));
        const bool peerCache = noCache || FastllmCudaCanRunMoeCache(tables[0].data(), tables[0].size());
        Require(stats.cpuRoutes && stats.gpuRoutes[0] &&
            (peerCache ? stats.gpuRoutes[1] && stats.multiGpuSteps :
                         stats.gpuRoutes[1] == 0 && stats.multiGpuSteps == 0),
            "GGUF EP used incorrect CPU/GPU ownership for available caches");
    }
    context.reset();
    FastllmCudaReleaseMoeCache(tables[0].data(), tables[0].size()); SetMoeCudaCacheBytes(0);
    if (noCache) {
        FastllmCudaReleaseMoeCache(oracleTables[0].data(), oracleTables[0].size());
        unsetenv("FASTLLM_MOE_CUDA_CACHE_BYTES_0");
        if (!single) unsetenv("FASTLLM_MOE_CUDA_CACHE_BYTES_1");
    }
    ClearNumasMoeRuntimeCache(); Cuda(cudaSetDevice(0));
    std::printf("PASS GGUF hybrid format=%d rows=%d ranks=%d input=%d: CPU serial reference, mixed layers, CPU/GPU routes, duplicate/zero/negative routes\n", format, rows, ranks, inputType);
}
#endif

// Exercise both the plain expert IDs and the compact descriptors against decoded
// GGUF weights. Sampling every seventeenth row covers both ends of skewed groups.
static void RunGroupedMMQTiles(ggml_type gateType, ggml_type downType) {
    constexpr int rows = 1089, width = 256, experts = 9, topk = 2;
    std::vector<std::unique_ptr<fastllm::Data>> weights;
    std::vector<void *> pointers;
    std::vector<std::vector<float>> decoded;
    for (int e = 0; e < experts; ++e) {
        for (int part = 0; part < 2; ++part) {
            auto w = Weight(part ? downType : gateType, part ? width : 2 * width, width, 2 * e + part);
            decoded.push_back(Decode(*w));
            w->ToDevice(fastllm::CUDA);
            pointers.push_back(w->cudaData);
            weights.push_back(std::move(w));
        }
    }
    fastllm::Data table(fastllm::INT32, {int(pointers.size() * sizeof(void *) / sizeof(int))});
    Gpu(table);
    Cuda(cudaMemcpy(table.cudaData, pointers.data(), pointers.size() * sizeof(void *), cudaMemcpyHostToDevice));
    for (int count : {65, rows}) {
        const size_t bytes = FastllmCudaMoeGGUFGroupedWorkspaceBytes(gateType, downType, count, width, width, experts, topk);
        Require(bytes > 0, "grouped MMQ was not admitted");
        fastllm::Data input(fastllm::FLOAT32, {count, width}), output(fastllm::FLOAT32, {count, width});
        fastllm::Data gate(fastllm::FLOAT32, {count * topk, width}), ids(fastllm::INT32, {count, topk});
        fastllm::Data scores(fastllm::FLOAT32, {count, topk}), workspace(fastllm::INT32, {int((bytes + 3) / 4)});
        for (auto *d : {&input, &output, &gate, &ids, &scores, &workspace}) Gpu(*d);
        std::vector<float> x(count * width), score(count * topk), actual(count * width);
        std::vector<int32_t> route(count * topk);
        for (int i = 0; i < count * width; ++i) x[i] = 0.37f * std::sin(i * 0.713f);
        for (int r = 0; r < count; ++r) {
            route[r * topk] = 0;
            const int p = r % 513;
            route[r * topk + 1] = p < 15 ? 1 : p < 47 ? 2 : p < 80 ? 3 :
                                  p < 143 ? 4 : p < 208 ? 5 : p < 335 ? 6 : 7;
            score[r * topk] = 0.375f;
            score[r * topk + 1] = 0.625f;
        }
        Cuda(cudaMemcpy(input.cudaData, x.data(), input.GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData, route.data(), ids.GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData, score.data(), scores.GetBytes(), cudaMemcpyHostToDevice));
        auto launch = [&] {
            Require(FastllmCudaMoeGGUFGrouped(input, gate, output, table.cudaData,
                static_cast<const int32_t *>(ids.cudaData), static_cast<const float *>(scores.cudaData),
                workspace.cudaData, gateType, downType, width, width, experts, topk), "grouped MMQ launch failed");
        };
        launch();
        Cuda(cudaDeviceSynchronize());
        Cuda(cudaMemcpy(actual.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        launch();
        Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        Cuda(cudaMemsetAsync(output.cudaData, 0, output.GetBytes(), cudaStreamPerThread));
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<float> replay(count * width);
        Cuda(cudaMemcpy(replay.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
        Require(actual == replay, "grouped MMQ graph and eager outputs differ");
        Cuda(cudaGraphExecDestroy(exec));
        Cuda(cudaGraphDestroy(graph));
        double err = 0, norm = 0;
        for (int r = 0; r < count; r += 17) {
            auto q = Q8Reference(x.data() + r * width, width);
            std::vector<float> expected(width);
            for (int k = 0; k < topk; ++k) {
                int e = route[r * topk + k];
                auto &gu = decoded[2 * e]; auto &down = decoded[2 * e + 1];
                std::vector<float> activation(width);
                for (int j = 0; j < width; ++j) {
                    float g = 0, u = 0;
                    for (int c = 0; c < width; ++c) {
                        g += gu[j * width + c] * q[c];
                        u += gu[(j + width) * width + c] * q[c];
                    }
                    activation[j] = g / (1.0f + std::exp(-g)) * u;
                }
                auto mid = Q8Reference(activation.data(), width);
                for (int j = 0; j < width; ++j) {
                    float v = 0;
                    for (int c = 0; c < width; ++c) v += down[j * width + c] * mid[c];
                    expected[j] += score[r * topk + k] * v;
                }
            }
            for (int j = 0; j < width; ++j) {
                const double diff = double(actual[r * width + j]) - expected[j];
                err += diff * diff;
                norm += double(expected[j]) * expected[j];
            }
        }
        double l2 = std::sqrt(err / norm);
        std::printf("gate=%d down=%d rows=%d relative L2=%.6g\n", gateType, downType, count, l2);
        Require(l2 < 0.01, "grouped MMQ disagrees with decoded weights");
    }
}

// Mixed hot/cold routing, including both sides of the 64-row split.
// Compare sampled rows with independently decoded CPU weights.
static void RunIQPrefill(ggml_type gt, ggml_type dt, bool boundary = false) {
    constexpr int hidden = 512, inter = 256;
    const int rows = boundary ? 8192 : 512, experts = boundary ? 8 : 5, topk = boundary ? 8 : 2;
    std::vector<std::unique_ptr<fastllm::Data>> weights;
    std::vector<void *> pointers;
    std::vector<std::vector<float>> decoded;
    for (int i = 0; i < 2 * experts; ++i) {
        auto w = Weight(i % 2 ? dt : gt, i % 2 ? hidden : 2 * inter, i % 2 ? inter : hidden,
                        i, true, 0.0009765625f);
        decoded.push_back(Decode(*w));
        w->ToDevice(fastllm::CUDA);
        pointers.push_back(w->cudaData);
        weights.push_back(std::move(w));
    }
    const size_t bytes = FastllmCudaMoeGGUFGroupedWorkspaceBytes(gt, dt, rows, hidden, inter, experts, topk);
    Require(bytes > 0, "IQ grouped workspace rejected");
    fastllm::Data table(fastllm::INT32, {int(pointers.size() * sizeof(void *) / sizeof(int))});
    fastllm::Data input(fastllm::FLOAT16, {rows, hidden}), output(fastllm::FLOAT16, {rows, hidden});
    fastllm::Data gate(fastllm::FLOAT16, {rows * topk, inter}), ids(fastllm::INT32, {rows, topk});
    fastllm::Data scores(fastllm::FLOAT32, {rows, topk}), workspace(fastllm::INT8, {int(bytes)});
    for (auto *d : {&input, &output, &gate, &ids, &scores, &workspace, &table}) Gpu(*d);
    std::vector<half> x(rows * hidden), actual(rows * hidden);
    std::vector<int> route(rows * topk);
    std::vector<float> score(rows * topk);
    for (int i = 0; i < rows * hidden; ++i) x[i] = half(i < hidden ? 0.f : .37f * std::sin(i * .713f));
    for (int r = 0; r < rows; ++r) {
        if (boundary) {
            // The last output depends entirely on route 65535, in a second IQ1Gate launch.
            for (int k = 0; k < topk; ++k) route[topk*r+k] = k;
            score[topk*r+topk-1] = 1.f;
        } else {
            route[topk*r] = 0;
            route[topk*r+1] = r < 31 ? 1 : r < 94 ? 2 : r < 158 ? 3 : 4;
            score[topk*r] = 0.25f;
            score[topk*r+1] = 0.75f;
        }
    }
    Cuda(cudaMemcpy(table.cudaData, pointers.data(), table.GetBytes(), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(input.cudaData, x.data(), input.GetBytes(), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(ids.cudaData, route.data(), ids.GetBytes(), cudaMemcpyHostToDevice));
    Cuda(cudaMemcpy(scores.cudaData, score.data(), scores.GetBytes(), cudaMemcpyHostToDevice));
    Require(FastllmCudaMoeGGUFGrouped(input, gate, output, table.cudaData, static_cast<int *>(ids.cudaData),
        static_cast<float *>(scores.cudaData), workspace.cudaData, gt, dt, hidden, inter, experts, topk),
        "mixed IQ prefill rejected");
    Cuda(cudaMemcpy(actual.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
    for (int r : {0, 1, 30, 31, 93, 94, 157, 158, rows - 1}) {
        std::vector<float> expected(hidden);
        for (int k = 0; k < topk; ++k) {
            const int e = route[topk*r+k];
            const auto &gu = decoded[2*e], &down = decoded[2*e+1];
            for (int i = 0; i < inter; ++i) {
                float g = 0, u = 0;
                for (int j = 0; j < hidden; ++j) {
                    g += float(x[r*hidden+j]) * gu[i*hidden+j];
                    u += float(x[r*hidden+j]) * gu[(inter+i)*hidden+j];
                }
                const float v = score[topk*r+k] * (g / (1.f + std::exp(-g))) * u;
                for (int j = 0; j < hidden; ++j) expected[j] += v * down[j*inter+i];
            }
        }
        double err = 0, norm = 0;
        for (int j = 0; j < hidden; ++j) {
            const double diff = float(actual[r*hidden+j]) - expected[j];
            err += diff * diff;
            norm += double(expected[j]) * expected[j];
        }
        Require(norm == 0 ? err == 0 : err < 0.0025 * norm, "IQ prefill relative L2 exceeds 5%");
    }
    std::printf("PASS IQ prefill %d/%d rows=%d topk=%d\n", gt, dt, rows, topk);
}

static void RunIQ4DensePrefill() {
    constexpr int rows = 512, cols = 512, width = 1024;
    auto w = Weight(GGML_TYPE_IQ4_XS, width, cols, 3);
    const auto decoded = Decode(*w);
    w->ToDevice(fastllm::CUDA);
    fastllm::Data input(fastllm::FLOAT16, {rows, cols}), output(fastllm::FLOAT16, {rows, width});
    Gpu(input);
    Gpu(output);
    std::vector<half> x(rows * cols, half(0.f)), y(rows * width);
    for (int i = cols; i < rows * cols; ++i) x[i] = half(.3f * std::cos(i * .351f));
    Cuda(cudaMemcpy(input.cudaData, x.data(), input.GetBytes(), cudaMemcpyHostToDevice));
    Require(FastllmCudaHalfMatMulGGUFMMQ(input.cudaData, w->cudaData, output.cudaData, GGML_TYPE_IQ4_XS,
                                       rows, cols, width, cudaStreamPerThread), "IQ4_XS dense projection rejected");
    Cuda(cudaMemcpy(y.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
    for (int r : {0, 1, 255, rows - 1}) {
        double err = 0, norm = 0;
        for (int j = 0; j < width; ++j) {
            float expected = 0;
            for (int c = 0; c < cols; ++c) expected += float(x[r*cols+c]) * decoded[j*cols+c];
            double diff = double(y[r*width+j]) - expected;
            err += diff * diff;
            norm += double(expected) * expected;
        }
        Require(norm == 0 ? err == 0 : err < 0.0004 * norm, "IQ4_XS dense relative L2 exceeds 2%");
    }
}

bool FastllmCudaQwen4FusedRouter256Top8(const void *, const void *, void *, void *, int, int, float);

struct IQExpertTable {
    std::vector<std::unique_ptr<fastllm::Data>> owned;
    std::vector<fastllm::Data *> weights;

    IQExpertTable(ggml_type gt, ggml_type dt, int hidden, int inter, int uniqueExperts, int experts)
        : weights(2, nullptr) {
        for (int i = 0; i < 2 * uniqueExperts; ++i) {
            auto w = Weight(i % 2 ? dt : gt, i % 2 ? hidden : 2 * inter, i % 2 ? inter : hidden,
                            i, true, .0009765625f);
            w->isModelWeight = true;
            w->ToDevice(fastllm::CUDA, {0}, true);
            owned.push_back(std::move(w));
        }
        for (int i = 0; i < 2 * experts; ++i) weights.push_back(owned[i % owned.size()].get());
    }
};

// Compare the 8-row packed route with separate router, shared and resident
// projections. Reuse a small set of weights while keeping 256 expert IDs.
static void RunIQ2Routed() {
    using namespace fastllm;
    constexpr int rows = 8, hidden = 2048, inter = 512, topk = 8, experts = 256;
    IQExpertTable table(GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, hidden, inter, topk, experts);
    auto &weights = table.weights;
    Data router(FLOAT16, {experts, hidden}), up(FLOAT16, {2 * inter, hidden});
    Data down(FLOAT16, {hidden, inter}), gate(FLOAT16, {1, hidden});
    Data input(FLOAT32, {rows, hidden}), refIds(INT32, {rows, topk}), refScores(FLOAT32, {rows, topk});
    for (auto *d : {&input, &refIds, &refScores}) Gpu(*d);
    uint32_t seed = 17;
    auto value = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 16) - 32768) / 1048576.f;
    };
    for (auto *d : {&router, &up, &down, &gate}) {
        Gpu(*d);
        std::vector<half> w(d->Count(0));
        for (auto &v : w) v = __float2half(value());
        Cuda(cudaMemcpy(d->cudaData, w.data(), d->GetBytes(), cudaMemcpyHostToDevice));
    }
    Data ids, scores, output, workspace, shared, ref, act, tmp, gateUp, mid, g, refShared;
    std::vector<float> x(rows * hidden), expected(x.size()), actual(x.size()), s(x.size());
    for (int pass = 0; pass < 4; ++pass) {
        for (auto &v : x) v = value() * 16;
        Cuda(cudaMemcpy(input.cudaData, x.data(), input.GetBytes(), cudaMemcpyHostToDevice));
        Require(FastllmCudaQwen4FusedRouter256Top8(input.cudaData, router.cudaData, refIds.cudaData,
            refScores.cudaData, rows, hidden, 1.f), "IQ2 reference router rejected");
        Require(FastllmCudaQwen4SharedExpert(input, up, down, gate, gateUp, mid, g, refShared),
            "IQ2 reference shared expert rejected");
        Require(FastllmCudaMergeMOEGGUFResidentIndexed(input, act, tmp, ref, weights.data(), int(weights.size()),
            static_cast<int *>(refIds.cudaData), static_cast<float *>(refScores.cudaData), topk),
            "IQ2 reference experts rejected");
        Require(TryGgufRoutedMoe(input, router, up, down, gate, weights.data(), int(weights.size()), 1.f,
            ids, scores, output, workspace, shared), "packed IQ2 experts rejected");
        for (auto pair : {std::make_pair(&refIds, &ids), std::make_pair(&refScores, &scores)}) {
            std::vector<uint8_t> a(pair.first->GetBytes()), b(pair.second->GetBytes());
            Cuda(cudaMemcpy(a.data(), pair.first->cudaData, a.size(), cudaMemcpyDeviceToHost));
            Cuda(cudaMemcpy(b.data(), pair.second->cudaData, b.size(), cudaMemcpyDeviceToHost));
            Require(a == b, "packed IQ2 changed IDs or scores");
        }
        Cuda(cudaMemcpy(expected.data(), ref.cudaData, ref.GetBytes(), cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(s.data(), refShared.cudaData, refShared.GetBytes(), cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(actual.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows * hidden; ++i)
            Require(actual[i] == expected[i] + s[i], "packed IQ2 changed output");
    }
    std::puts("PASS packed IQ2 router, shared expert and ordered reduction");
}


static void RunIQSharedDecode(ggml_type gt, ggml_type dt, int rows = 1) {
    constexpr int hidden = 2048, inter = 512, topk = 8;
    IQExpertTable table(gt, dt, hidden, inter, topk, topk);
    auto &weights = table.weights;
    fastllm::Data input(fastllm::FLOAT32, {rows, hidden}), shared(fastllm::FLOAT32, {rows, hidden});
    fastllm::Data ids(fastllm::INT32, {rows, topk}), scores(fastllm::FLOAT32, {rows, topk});
    fastllm::Data gate, scratch, ref, temp, output;
    for (auto *d : {&input, &shared, &ids, &scores}) Gpu(*d);
    const int elements = rows * hidden;
    std::vector<float> x(elements), s(elements), expected(elements), actual(elements);
    std::vector<int> routes(rows * topk);
    std::vector<float> score(rows * topk);
    const float initial[topk] = {.25f,.25f,.125f,.125f,.0625f,.0625f,.0625f,.0625f};
    auto fused = [&] {
        Require(fastllm::TryGgufExpertsWithShared(input, ids, scores, shared, output, temp,
            weights.data(), int(weights.size()), -1), "IQ shared decode rejected");
        Require(temp.GetBytes() < size_t(topk) * elements * sizeof(float),
                "fused down projection still reserves all route partials");
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    for (int pass = 0; pass < 32; ++pass) {
        // Vary token order, repeated experts and invalid routes on graph replay.
        const int phase = pass > 2 ? pass : 0;
        for (int i = 0; i < elements; ++i) {
            x[i] = .37f * std::sin(i * .713f + phase);
            s[i] = .02f * std::cos(i * .51f - phase);
        }
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < topk; ++k) {
                const int e = (k + t + phase) % topk;
                routes[t * topk + k] = e;
                score[t * topk + k] = phase ? (1 + e) / 36.f : initial[k];
            }
            if (pass == 3) {
                // One hot expert spans multiple tiles and leaves an odd tail.
                for (int k = 0; k < topk; ++k) routes[t * topk + k] = (t + k) % 3;
                routes[t * topk] = t == 0 ? topk - 1 : -1;
            }
            if (pass == 4) {
                for (int k = 0; k < topk; ++k) routes[t * topk + k] = -1;
            }
            if ((pass == 1 || pass == 2) && t % 2 == 0) {
                routes[t * topk] = -1;
                routes[t * topk + 1] = topk;
                routes[t * topk + 2] = 3 + pass;
            }
        }
        Cuda(cudaMemcpy(input.cudaData, x.data(), input.GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(shared.cudaData, s.data(), shared.GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(scores.cudaData, score.data(), scores.GetBytes(), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData, routes.data(), ids.GetBytes(), cudaMemcpyHostToDevice));
        Require(FastllmCudaMergeMOEGGUFResidentIndexed(input, gate, scratch, ref, weights.data(),
            int(weights.size()), static_cast<int *>(ids.cudaData), static_cast<float *>(scores.cudaData), topk),
            "IQ unfused reference rejected");
        Cuda(cudaMemcpy(expected.data(), ref.cudaData, ref.GetBytes(), cudaMemcpyDeviceToHost));
        if (!pass) {
            fused();
            Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            fused();
            Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        } else Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaMemcpy(actual.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < elements; ++i)
            Require(actual[i] == expected[i] + s[i], "IQ shared decode differs from ordered reduction");
    }
    Cuda(cudaGraphExecDestroy(exec));
    Cuda(cudaGraphDestroy(graph));
    std::printf("PASS IQ shared decode %d/%d rows=%d\n", gt, dt, rows);
}

int main(int argc, char **argv) {
    try {
        const bool iqPrefill = argc == 2 && std::strcmp(argv[1], "--iq-prefill") == 0;
        const bool iqSm120 = iqPrefill || (argc == 2 && std::strcmp(argv[1], "--iq-sm120") == 0);
        int count = 0; Cuda(cudaGetDeviceCount(&count));
        if (!count) { std::puts("SKIP: no CUDA device"); return iqSm120 ? 77 : 0; }
        Cuda(cudaSetDevice(0));
        if (iqSm120) {
            if (FastllmCudaRuntimeArch() != 120) {
                std::puts("SKIP: IQ tests require SM120");
                return 77;
            }
            const std::pair<ggml_type, ggml_type> pairs[] = {
                {GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS},
                {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}, {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S},
                {GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S}, {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}
            };
            RunIQ4DensePrefill();
            RunIQPrefill(GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, true);
            for (auto pair : pairs) RunIQPrefill(pair.first, pair.second);
            if (iqPrefill) {
                std::puts("PASS: GGUF IQ grouped prefill");
                return 0;
            }
            RunIQ2Routed();
            // Pairs already using KBatch also use the fused top-8 down projection.
            RunIQSharedDecode(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS);
            RunIQSharedDecode(GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS);
            RunIQSharedDecode(GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S);
            RunIQSharedDecode(GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS);
            for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                              GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS})
                RunIQSharedDecode(type, type, 7);
            for (int rows = 2; rows <= 8; ++rows) {
                RunIQSharedDecode(GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, rows);
                for (auto type : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS})
                    RunIQSharedDecode(type, GGML_TYPE_IQ3_S, rows);
            }
            for (auto pair : pairs) {
                RunIQSharedDecode(pair.first, pair.second);
                if (pair.second != GGML_TYPE_IQ3_S) RunIQSharedDecode(pair.first, pair.second, 8);
            }
            std::puts("PASS: GGUF IQ grouped prefill and shared decode");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--grouped-mmq-tiles") == 0) {
            cudaDeviceProp prop{};
            Cuda(cudaGetDeviceProperties(&prop, 0));
            const int sm = 10 * prop.major + prop.minor;
            if (sm < 61 || (sm < 75 && !fastllm_gguf_mmq::GgufW8A8Enabled())) {
                Require(!FastllmCudaMoeGGUFGroupedWorkspaceBytes(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
                    1089, 256, 256, 9, 2), "unexpected DP4A grouped MMQ admission");
                std::puts("PASS: grouped MMQ fallback.");
                return 0;
            }
            for (auto pair : {std::make_pair(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS),
                              std::make_pair(GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K),
                              std::make_pair(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K)})
                RunGroupedMMQTiles(pair.first, pair.second);
            return 0;
        }
        if (argc == 1 || std::strcmp(argv[1], "--clipped-k-decode") == 0) {
            for (auto gate : {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K})
                for (auto down : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K})
                    for (bool sparse : {false, true})
                        for (bool cross : {false, true}) RunClippedKDecode(gate, down, sparse, cross);
            if (argc > 1) { std::puts("PASS: clipped K decode graph replay"); return 0; }
        }
        if (argc > 1 && std::strcmp(argv[1], "--subwarp-bench") == 0) {
            for (auto pair : {std::make_pair(GGML_TYPE_IQ3_S,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ2_S,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ4_NL),
                              std::make_pair(GGML_TYPE_IQ2_XS,GGML_TYPE_IQ4_NL),
                              std::make_pair(GGML_TYPE_Q2_0,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ2_S,GGML_TYPE_IQ4_NL)})
                for (bool numa : {false,true}) for (int rows : {1,4})
                    RunSubwarp<half>(pair.first,pair.second,fastllm::FLOAT16,rows,numa,true);
            std::puts("PASS: exact subwarp microbenchmark"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--subwarp") == 0) {
            for (auto pair : {std::make_pair(GGML_TYPE_IQ3_S,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_Q2_0,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ4_NL),
                              std::make_pair(GGML_TYPE_IQ2_XS,GGML_TYPE_IQ4_NL),
                              std::make_pair(GGML_TYPE_IQ2_S,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ2_XXS,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ1_M,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ4_NL,GGML_TYPE_Q2_0),
                              std::make_pair(GGML_TYPE_IQ4_XS,GGML_TYPE_Q2_0)})
                for (bool numa : {false,true}) for (int rows : {1,4,9}) {
                    RunSubwarp<float>(pair.first,pair.second,fastllm::FLOAT32,rows,numa);
                    RunSubwarp<half>(pair.first,pair.second,fastllm::FLOAT16,rows,numa);
                    RunSubwarp<__nv_bfloat16>(pair.first,pair.second,fastllm::BFLOAT16,rows,numa);
                }
            std::puts("PASS: exact subwarp, old-kernel oracle and changing graph inputs"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--tune-split-upload") == 0) {
            for (bool numa : {false,true}) {
                RunSplitUpload<float>(GGML_TYPE_IQ3_S,fastllm::FLOAT32,numa,true);
                RunSplitUpload<half>(GGML_TYPE_IQ3_S,fastllm::FLOAT16,numa,true);
                RunSplitUpload<__nv_bfloat16>(GGML_TYPE_IQ3_S,fastllm::BFLOAT16,numa,true);
            }
            std::puts("PASS: cold staged GGUF tuning and retained upload overlap"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--split-upload") == 0) {
            for (auto type : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_F16})
                for (bool numa : {false,true}) {
                    RunSplitUpload<float>(type,fastllm::FLOAT32,numa);
                    RunSplitUpload<half>(type,fastllm::FLOAT16,numa);
                    RunSplitUpload<__nv_bfloat16>(type,fastllm::BFLOAT16,numa);
                }
            std::puts("PASS: GGUF split upload dependencies"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--numa-layout") == 0) {
            const std::pair<ggml_type, ggml_type> cases[] = {
                {GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0},
                {GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL},
                {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS},
                {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S},
                {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS},
                {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL},
                {GGML_TYPE_F16, GGML_TYPE_F32},
            };
            for (int rows : {1, 2, 3, 4, 5, 8, 17, 32, 64}) {
                for (const auto &[gate, down] : cases) {
                    RunRoutedBatch<float>(gate, down, fastllm::FLOAT32, rows, true);
                    RunRoutedBatch<half>(gate, down, fastllm::FLOAT16, rows, true);
                    RunRoutedBatch<__nv_bfloat16>(gate, down, fastllm::BFLOAT16, rows, true);
                }
            }
            Require(!FastllmCudaMoeGGUFCacheNumaSupported(GGML_TYPE_Q4_K_R4,
                GGML_TYPE_IQ4_NL, 256, 256, 1), "unsupported R4 should retain restore fallback");
            std::puts("PASS: direct NUMA GGUF layout"); return 0;
        }
        const int tileLanes = argc > 1 && std::strcmp(argv[1], "--q8-tiles-8") == 0 ? 8 :
            argc > 1 && std::strcmp(argv[1], "--q8-tiles-16") == 0 ? 16 : 0;
        if (tileLanes) {
            std::string error;
            const std::string config = "{\"mode\":\"quick\",\"budget_ms\":60000,\"repeats\":4,\"force\":{"
                "\"moe.gguf.gate_swiglu_down\":\"cuda.moe.gguf.q8_tiles_" + std::to_string(tileLanes) + "\"}}";
            Require(fastllm::kernels::Configure(config,error), "configure forced Q8 tile validation");
            for (int rows : {1, 2, 4, 17, 65})
                for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K}) {
                    RunRoutedBatch<float>(type, GGML_TYPE_Q2_0, fastllm::FLOAT32, rows);
                    RunRoutedBatch<half>(type, GGML_TYPE_IQ4_NL, fastllm::FLOAT16, rows);
                    RunRoutedBatch<__nv_bfloat16>(type, type, fastllm::BFLOAT16, rows);
                }
            for (int rows : {1, 2, 4, 17}) {
                RunResident<half>(GGML_TYPE_Q2_0, fastllm::FLOAT16, 0, 2560, 640, rows, GGML_TYPE_Q2_0);
                RunResident<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 0, 256, 256, rows, GGML_TYPE_IQ4_NL);
                RunResident<__nv_bfloat16>(GGML_TYPE_IQ2_S, fastllm::BFLOAT16, 0, 256, 256, rows, GGML_TYPE_IQ2_S);
            }
            std::printf("KERNEL_POLICY %s\n",fastllm::kernels::Report().c_str());
            std::puts("PASS: forced Q8 output tiles, compact routes and dynamic graph replay"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--routed-batch") == 0) {
            for (int rows : {1, 2, 3, 4, 5, 8, 17, 32}) {
                for (auto pair : {std::make_pair(GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0),
                                  std::make_pair(GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL),
                                  std::make_pair(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q5_K),
                                  std::make_pair(GGML_TYPE_F16, GGML_TYPE_F32)}) {
                    RunRoutedBatch<float>(pair.first, pair.second, fastllm::FLOAT32, rows);
                    RunRoutedBatch<half>(pair.first, pair.second, fastllm::FLOAT16, rows);
                    RunRoutedBatch<__nv_bfloat16>(pair.first, pair.second, fastllm::BFLOAT16, rows);
                }
            }
            std::puts("PASS: routed GGUF batch"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--reuse-input") == 0) {
            for (auto type : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                              GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K}) {
                RunReusedInput<float>(type, fastllm::FLOAT32);
                RunReusedInput<half>(type, fastllm::FLOAT16);
                RunReusedInput<__nv_bfloat16>(type, fastllm::BFLOAT16);
            }
            std::puts("PASS: GGUF input quantization reuse"); return 0;
        }
#ifdef USE_NUMAS
        if (argc > 1 && std::strcmp(argv[1], "--host-native-cache") == 0) {
            fastllm::SetThreads(4);
            RunPrefillCached(0, true);
            std::puts("PASS: native cached GGUF prefill, independent CPU oracle and cache reuse"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--exchange-registration") == 0) {
            CheckExchangeRegistrationBoundary();
            std::puts("PASS: whole expert uploads fit their host registration"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--typed-exchange") == 0) {
            CheckTypedExchange<512, 8>(fastllm::DATA_GGUF_FORMAT, GGML_TYPE_Q8_0);
            for (auto type : {fastllm::FLOAT16, fastllm::FP8_E4M3, fastllm::DATA_GGUF_FORMAT}) CheckTypedExchange(type);
            for (auto type : {GGML_TYPE_Q5_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS})
                CheckTypedExchange(fastllm::DATA_GGUF_FORMAT, type);
            std::puts("PASS: typed exchange swaps, grouped projections and exact restoration"); return 0;
        }
        if (argc > 1 && (std::strcmp(argv[1], "--native-fp16-cache") == 0 ||
                         std::strcmp(argv[1], "--native-bf16-cache") == 0)) {
            fastllm::SetThreads(4);
            if (std::strcmp(argv[1], "--native-fp16-cache") == 0) {
                RunNativeHalfCache<half>(fastllm::FLOAT16, GGML_TYPE_F16);
                std::puts("PASS: native FP16 cache projections and prefill aliases");
            } else {
                RunNativeHalfCache<__nv_bfloat16>(fastllm::BFLOAT16, GGML_TYPE_BF16);
                std::puts("PASS: native BF16 cache projections and prefill aliases");
            }
            return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--shared-weights") == 0) {
            RunSharedGGUFRecords();
            std::puts("PASS: shared GGUF weights preserve canonical bytes"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--no-cache") == 0) {
            fastllm::SetThreads(4);
            RunHybrid(GGML_TYPE_IQ3_S, 1, true, true, fastllm::FLOAT32, true);
            std::puts("PASS: zero resident slots/bytes, dynamic GPU/NUMA split and numerical references"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--verify-dynamic") == 0) {
            fastllm::SetThreads(4);
            for (int rows : {2, 3, 4, 5, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH}) {
                RunHybrid(GGML_TYPE_IQ3_S, rows, true, false, fastllm::FLOAT32, false, false, true);
                RunHybrid(GGML_TYPE_IQ3_S, rows, true, false, fastllm::FLOAT32, true, true, true);
            }
            std::puts("PASS: dynamic verify cached/staged/NUMA experts and numerical references"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--parallel-dynamic") == 0) {
            if (count < 2) { std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: requires two GPUs"); return 0; }
            fastllm::SetThreads(4);
            RunHybrid(GGML_TYPE_IQ3_S, 3, false, false, fastllm::FLOAT16, false, false, true, true, true);
            for (int rows : {1, 2, 3, 4, 5, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH}) {
                RunHybrid(GGML_TYPE_IQ3_S, rows, false, false, fastllm::FLOAT32, false, false, true);
                RunHybrid(GGML_TYPE_IQ3_S, rows, false, false, fastllm::FLOAT16, true, true, true);
            }
            if (fastllm::GetFastllmEnv().cudaGraph) {
                for (int rows : {1, 3, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH})
                    for (auto type : {fastllm::FLOAT32, fastllm::FLOAT16, fastllm::BFLOAT16})
                        RunHybrid(GGML_TYPE_IQ3_S, rows, false, false, type, false, false, true, true);
                std::puts("PASS: captured EP readback both routing roots and FP32/FP16/BF16");
            }
            std::puts("PASS: parallel dynamic resident/staged/NUMA experts and numerical references"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--pipeline") == 0) {
            fastllm::SetThreads(4);
            RunHybrid(GGML_TYPE_IQ3_S, 1, true, true, fastllm::FLOAT32, true, true);
            std::puts("PASS: pipelined expert DMA/compute, mixed dimensions and numerical references"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--frequency") == 0) {
            fastllm::SetThreads(4);
            RunHybrid(GGML_TYPE_IQ3_XXS,1,true,true);
            RunHybrid(GGML_TYPE_IQ3_S,1,true,true);
            RunHybrid(GGML_TYPE_IQ4_XS,1,true,true);
            std::puts("PASS: frequency admission, CPU misses, mixed partitions, prefill reconciliation"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--hybrid-single") == 0) {
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K,
                              GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                              GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
                RunHybrid(type, 1, true); RunHybrid(type, 4, true);
            }
            std::puts("PASS: single-GPU GGUF CPU/GPU hybrid expert decode"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--hybrid") == 0) {
            if (count < 2) { std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: requires two GPUs"); return 0; }
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL,
                              GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
                RunHybrid(type, 1); RunHybrid(type, 4);
            }
            RunHybrid(GGML_TYPE_IQ2_S, 1, true);
            RunHybrid(GGML_TYPE_Q4_K, 4, true);
            for (auto inputType : {fastllm::FLOAT16, fastllm::BFLOAT16}) {
                for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
                    for (int rows : {1, 4, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH})
                        RunHybrid(type, rows, false, false, inputType);
                }
            }
            // A nonzero budget smaller than one cache slot rejects this
            // rank's cache entirely, unlike the supported zero-cache mode.
            setenv("FASTLLM_MOE_CUDA_CACHE_BYTES_1", "1", 1);
            RunHybrid(GGML_TYPE_IQ3_S, 3);
            RunHybrid(GGML_TYPE_IQ3_S, FASTLLM_CUDA_MOE_CACHE_MAX_BATCH,
                      false, false, fastllm::FLOAT16);
            unsetenv("FASTLLM_MOE_CUDA_CACHE_BYTES_1");
            std::puts("PASS: GGUF CPU/GPU hybrid expert decode"); return 0;
        }
#endif
        if (argc > 1 && std::strcmp(argv[1], "--host") == 0) {
            cudaDeviceProp properties{}; Cuda(cudaGetDeviceProperties(&properties, 0));
            if (properties.major*10+properties.minor < 75) {
                std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: host MMQ requires SM75+"); return 0;
            }
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                              GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                              GGML_TYPE_Q8_0}) {
                RunHost<float>(type, fastllm::FLOAT32, 0);
                RunHost<half>(type, fastllm::FLOAT16, 0, 33, 320);
            }
            RunHost<__nv_bfloat16>(GGML_TYPE_IQ2_S, fastllm::BFLOAT16, 0);
            // Real mixed-format combinations, K tails and wide prefill tiles.
            RunHost<float>(GGML_TYPE_IQ3_XXS, fastllm::FLOAT32, 0, 65, 640, true, GGML_TYPE_IQ4_NL);
            RunHost<float>(GGML_TYPE_IQ2_S, fastllm::FLOAT32, 0, 1024, 640, true, GGML_TYPE_IQ4_NL);
            RunHost<half>(GGML_TYPE_Q8_0, fastllm::FLOAT16, 0, 65, 320, true, GGML_TYPE_Q8_0);
            RunHost<float>(GGML_TYPE_IQ2_XS, fastllm::FLOAT32, 0, 33, 256, false);
            RunHost<float>(GGML_TYPE_IQ2_S, fastllm::FLOAT32, 0, 33, 256, true, GGML_TYPE_IQ2_XS);
            // Exercise direct uploads with no restore, and a weight-heavy
            // batch whose upload scratch is larger than the MMQ workspace.
            RunHost<half>(GGML_TYPE_Q2_0, fastllm::FLOAT16, 0, 33, 256, false, GGML_TYPE_Q2_0, 32);
            RunHost<half>(GGML_TYPE_IQ2_S, fastllm::FLOAT16, 0, 33, 256, true, GGML_TYPE_IQ2_XS, 32);
            if (count >= 2) RunHost<float>(GGML_TYPE_IQ2_XXS, fastllm::FLOAT32, 1);
            // More than three 16-expert groups exercises transfer-ring reuse
            // and a partial final group, including negative/duplicate routes.
            RunHost<float>(GGML_TYPE_IQ3_XXS, fastllm::FLOAT32, 0, 65, 320, true, GGML_TYPE_IQ4_NL, 67);
            RunHost<half>(GGML_TYPE_IQ2_S, fastllm::FLOAT16, 0, 1024, 320, true, GGML_TYPE_IQ4_NL, 67);
            // Many experts with few routed tokens selects 32-row prefill
            // tiles. Check both FP32 and BF16 activation rounding and K tails.
            RunHost<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 0, 1024, 320, true, GGML_TYPE_IQ4_NL, 127);
            RunHost<__nv_bfloat16>(GGML_TYPE_IQ2_S, fastllm::BFLOAT16, 0, 1024, 320, true, GGML_TYPE_Q2_0, 127);
            RunPrefillCached(0);
            if (count >= 2) RunPrefillCached(1);
            std::puts("PASS: streamed GGUF prefill, NUMA shards, selected subsets, immutable weights");
            return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--compact") == 0) {
            Run<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 1, true);
            Run<half>(GGML_TYPE_IQ4_XS, fastllm::FLOAT16, 4, true);
            Run<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 1, true, true);
            std::puts("PASS: compact heterogeneous GGUF cache and graph replay"); return 0;
        }
        bool tpOnly = argc > 1 && std::strcmp(argv[1], "--tp-shards") == 0;
        if (argc > 1 && std::strcmp(argv[1], "--mmq") == 0) {
            cudaDeviceProp properties{}; Cuda(cudaGetDeviceProperties(&properties, 0));
            if (properties.major*10+properties.minor < 75) {
                std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: MMQ requires SM75+"); return 0;
            }
            RunLegacyMmvqDispatch();
            // Exercise the separately compiled MMVQ kernels, especially the
            // IQ1 table initialization, against the CPU oracle on first use.
            for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M})
                for (int batch = 1; batch <= 8; ++batch)
                    RunFloatGgufMatmul(type, batch, 256, 47, true);
            // Cover every separately compiled MMQ family, including the IQ1
            // device table that must be initialized beside its consuming kernels.
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
                              GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
                              GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                              GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S,
                              GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                              GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                              GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
                RunFloatGgufMatmul(type, 9, 256, 47, true);
                RunFloatGgufMatmul(type, 33, 256, 129, true);
            }
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                              GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
                RunFloatGgufMatmul(type, 9, 256, 47);
                RunFloatGgufMatmul(type, 33, 256, 129);
            }
            RunFloatGgufMatmul(GGML_TYPE_IQ3_XXS, 65, 2560, 65);
            RunFloatGgufMatmul(GGML_TYPE_IQ4_NL, 129, 320, 47);
            RunFloatGgufMatmul(GGML_TYPE_Q2_0, 129, 320, 47);
            std::puts("PASS: FP32 GGUF MMQ and Linear dispatch"); return 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--grouped") == 0) {
            cudaDeviceProp properties{}; Cuda(cudaGetDeviceProperties(&properties, 0));
            if (properties.major*10+properties.minor < 75) {
                std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: grouped MMQ requires SM75+"); return 0;
            }
            fastllm::SetMoeCudaCacheBytes(0);
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                              GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) {
                RunResident<float>(type, fastllm::FLOAT32, 0, 256, 256, 33);
                RunResident<half>(type, fastllm::FLOAT16, 0, 256, 256, 65);
            }
            RunResident<__nv_bfloat16>(GGML_TYPE_IQ2_S, fastllm::BFLOAT16, 0, 256, 320, 129);
            // Q2 supports non-256-aligned gate input as well as down input.
            // Exercise both tails in the quantize-once/gather path.
            RunResident<__nv_bfloat16>(GGML_TYPE_Q2_0, fastllm::BFLOAT16, 0, 320, 192, 65);
            RunResident<float>(GGML_TYPE_Q2_0, fastllm::FLOAT32, 0, 64, 64, 33);
            for (auto type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
                RunResident<float>(type, fastllm::FLOAT32, 0, 256, 320, 33, GGML_TYPE_IQ4_NL);
                RunResident<half>(type, fastllm::FLOAT16, 0, 256, 256, 65, type);
            }
            RunResident<__nv_bfloat16>(GGML_TYPE_IQ3_S, fastllm::BFLOAT16, 0, 256, 320, 33, GGML_TYPE_IQ4_NL);
            RunResident<float>(GGML_TYPE_IQ4_NL, fastllm::FLOAT32, 0, 96, 32, 33, GGML_TYPE_IQ4_NL);
            for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S})
                RunResident<float>(GGML_TYPE_Q2_0, fastllm::FLOAT32, 0, 256, 256, 33, type);
            if (count >= 2) {
                RunTPShards<float>(GGML_TYPE_IQ2_S, fastllm::FLOAT32, 33);
                RunTPShards<half>(GGML_TYPE_IQ2_XXS, fastllm::FLOAT16, 33);
            }
            std::puts("PASS: grouped GGUF expert prefill, Q2 K-tail and TP shards");
            return 0;
        }
#ifdef FASTLLM_GGUF_TP_SHARD_TEST
        tpOnly = true;
#endif
        if (tpOnly) {
            if (count < 2) { std::puts("FASTLLM_TEST_SKIP_NO_DEVICE: requires two GPUs"); return 0; }
            fastllm::SetMoeCudaCacheBytes(0);
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) {
                RunTPShards<half>(type, fastllm::FLOAT16, 1);
                RunTPShards<half>(type, fastllm::FLOAT16, 4);
            }
            RunTPShards<float>(GGML_TYPE_IQ2_S, fastllm::FLOAT32, 4);
            RunTPShards<__nv_bfloat16>(GGML_TYPE_IQ2_S, fastllm::BFLOAT16, 4);
            std::puts("PASS: packed GGUF TP shards and resident kernels"); return 0;
        }
        const ggml_type formats[] = {GGML_TYPE_Q2_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
        Require(!FastllmCudaMoeGGUFCacheSupported(GGML_TYPE_IQ2_S_R4, 256), "CPU repacked layout admitted");
        Require(!FastllmCudaMoeGGUFCacheSupported(GGML_TYPE_IQ2_S, 640), "partial IQ block admitted");
        Require(!FastllmCudaMoeGGUFCacheQ8Supported(GGML_TYPE_Q4_1, GGML_TYPE_Q2_0, 256, 256), "unsupported Q8 encoding admitted");
        Require(!FastllmCudaMoeGGUFCacheQ8Supported(GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0, 32768, 256), "Q8 shared memory limit not enforced");
        for (auto type : formats) { Run<float>(type, fastllm::FLOAT32); Run<half>(type, fastllm::FLOAT16); Run<__nv_bfloat16>(type, fastllm::BFLOAT16); }
        Run<half>(GGML_TYPE_IQ2_S, fastllm::FLOAT16, 3);
        Run<half>(GGML_TYPE_IQ2_XXS, fastllm::FLOAT16, 9);
        for (int batch : {8, 9}) Run<half>(GGML_TYPE_Q2_0, fastllm::FLOAT16, batch);
        fastllm::SetMoeCudaCacheBytes(0);
        for (auto type : formats) {
            RunResident<float>(type, fastllm::FLOAT32, 0);
            RunResident<half>(type, fastllm::FLOAT16, 0);
            RunResident<__nv_bfloat16>(type, fastllm::BFLOAT16, 0);
            RunResident<float>(type, fastllm::FLOAT32, 0, 256, 256, 4);
            RunResident<half>(type, fastllm::FLOAT16, 0, 256, 256, 4);
            RunResident<__nv_bfloat16>(type, fastllm::BFLOAT16, 0, 256, 256, 4);
        }
        // Exercise the actual Qwen shape, mixed gate/down formats and both GPUs.
        for (int device = 0; device < std::min(2, count); ++device) {
            for (auto type : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M})
                RunResident<float>(type, fastllm::FLOAT32, device, 2560, 640);
            for (auto type : {GGML_TYPE_Q2_0, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M}) {
                RunResident<float>(type, fastllm::FLOAT32, device, 2560, 640, 4);
                RunResident<half>(type, fastllm::FLOAT16, device, 2560, 640, 4);
            }
        }
        for (int batch : {1, 4, 32}) {
            for (auto type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XS}) {
                RunResident<float>(type, fastllm::FLOAT32, 0, 256, 256, batch, GGML_TYPE_IQ4_NL);
                RunResident<half>(type, fastllm::FLOAT16, 0, 256, 256, batch, GGML_TYPE_IQ4_NL);
            }
            RunResident<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 0, 256, 256, batch, GGML_TYPE_Q4_1);
            RunResident<float>(GGML_TYPE_Q4_1, fastllm::FLOAT32, 0, 256, 256, batch, GGML_TYPE_IQ4_NL);
        }
        RunResident<float>(GGML_TYPE_IQ3_S, fastllm::FLOAT32, 0, 2560, 512, 1, GGML_TYPE_IQ4_NL);
        RunResident<__nv_bfloat16>(GGML_TYPE_IQ3_XXS, fastllm::BFLOAT16, 0, 256, 256, 4, GGML_TYPE_IQ4_NL);
        RunResident<half>(GGML_TYPE_IQ2_S, fastllm::FLOAT16, 0, 256, 256, 3);
        RunResident<half>(GGML_TYPE_IQ2_XXS, fastllm::FLOAT16, 0, 256, 256, 9);
        RunResident<half>(GGML_TYPE_Q2_0, fastllm::FLOAT16, 0, 256, 256, 32);
        for (int batch : {8, 9}) {
            RunResident<float>(GGML_TYPE_Q2_0, fastllm::FLOAT32, 0, 256, 256, batch);
            RunResident<half>(GGML_TYPE_Q2_0, fastllm::FLOAT16, 0, 256, 256, batch);
            RunResident<__nv_bfloat16>(GGML_TYPE_Q2_0, fastllm::BFLOAT16, 0, 256, 256, batch);
        }
        std::puts("PASS: generic GGUF CUDA expert cache and resident fused kernels");
        return 0;
    } catch (const std::exception &e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
