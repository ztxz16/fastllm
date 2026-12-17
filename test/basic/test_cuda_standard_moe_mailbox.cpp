#include "utils/kernel_registry.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
#include "devices/cuda/cudaworkspace.h"
#include "utils/hybrid_moe.h"
#include "fastllm.h"
#include "models/qwen4_exp.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/numas/numasdevice.h"
#include "gguf.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace fastllm;
static void Require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static void Cuda(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static void Gpu(Data &d) { d.ToDevice(CUDA, {FastllmCudaGetDevice()}, false); d.Allocate(false); }

namespace fastllm {
struct Qwen4GGUFTestAccess {
    static void CheckResidentPrefixPolicy(const std::vector<Data *> &hostWeights, int hidden) {
        Qwen4ExpModel model;
        Data resident(FLOAT16, {2, hidden}); Gpu(resident);
        model.block_cnt = 2;
        model.weights = {{nullptr, nullptr, &resident}, hostWeights};
        model.moeDeviceMap = {{"cuda:1", 1}, {"numa", 1}};
        bool correct = true;
        for (int rows : {1, 4}) {
            Data input(FLOAT16, {1, rows, hidden});
            auto policy = model.HybridDecodeGraphPolicy(input, rows > 1);
            correct &= policy.eligible && policy.hybridDense;
        }
        // The fixture owns the cache and weights, not this model instance.
        model.weights.clear();
        Require(correct, "resident prefix hid later NUMA layers from graph policy");
    }
};
}

static std::unique_ptr<Data> Weight(int kind, int rows, int columns, int seed, bool down) {
    std::unique_ptr<Data> w;
    if (kind < 0) {
        w.reset(new Data(NVFP4_BLOCK_16_E4M3, {rows, columns}));
        w->blockK = 1; w->blockM = 16; w->Allocate();
        const size_t packed = GetNVFP4WeightBytes(rows, columns);
        std::memset(w->cpuData, 0, w->GetBytes());
        std::memset(w->cpuData + packed, 0x38, size_t(rows) * columns / 16);
        for (int row = 0; row < rows; ++row) {
            const int col = (row * 17 + seed * 7) % columns;
            w->cpuData[size_t(row) * columns / 2 + col / 2] = (row % 3 ? 2 : 10) << ((col & 1) * 4);
        }
        w->scales = down ? std::vector<float>{.125f} : std::vector<float>{.5f, .25f};
    } else {
        const auto type = static_cast<ggml_type>(kind);
        w.reset(new Data(DATA_GGUF_FORMAT, type, {rows, columns}));
        w->Allocate();
        unsigned random = seed + 937;
        for (size_t i = 0; i < w->GetBytes(); ++i) {
            random = random * 1664525u + 1013904223u;
            w->cpuData[i] = random >> 24;
        }
        // Keep both chained layers in range when exercising the real 2560 x
        // 640 geometry. Random packed IQ weights need fan-in normalization;
        // otherwise the second layer overflows the existing FP16 GEMV too.
        const float fanIn = 256.f / std::max(columns, 256);
        const uint16_t scale = __half_as_ushort(__float2half_rn(
            fanIn * (type == GGML_TYPE_IQ4_XS ? 1.f/8192 : 1.f/256)));
        for (size_t offset = 0; offset < w->GetBytes(); offset += ggml_type_size(type))
            std::memcpy(w->cpuData + offset, &scale, sizeof(scale));
    }
    return w;
}
static void CheckLargePrefill(std::vector<Data *> &weights, int hidden) {
    constexpr int rows = 8192, topk = 10;
    const int experts = weights.size() / 2 - 1;
    Data gate, scratch, output;
    for (int ownership : {0, 1, 2}) for (bool skewed : {false, true}) {
        Data input(FLOAT32, {rows, hidden}); input.Allocate(false);
        for (int i = 0; i < rows * hidden; ++i)
            reinterpret_cast<float *>(input.cpuData)[i] = (i % 29 - 14) / 32.f;
        input.ToDevice(CUDA, {0}, true);
        std::vector<int32_t> ids(rows * topk);
        std::vector<float> scores(rows * topk);
        std::unordered_set<int> selected;
        for (int row = 0; row < rows; ++row) for (int k = 0; k < topk; ++k) {
            const int e = skewed ? k % 2 : (row * 7 + k) % experts;
            ids[row * topk + k] = e;
            scores[row * topk + k] = (k + 1) / 128.f;
            if (!ownership || e % 2 == ownership - 1) selected.insert(e + 1);
        }
        std::vector<float> expected(size_t(rows) * hidden), actual(expected.size());
        auto arena = std::make_shared<CudaWorkspace>(0, size_t(512) << 20);
        for (int variant : {0, 1, 2}) {
            const int chunk = variant == 2 ? rows : 4096;
            gate.FreeSpace(); scratch.FreeSpace();
            gate.cudaWorkspace = scratch.cudaWorkspace = variant ? arena : nullptr;
            for (int start = 0; start < rows; start += chunk) {
                Data slice;
                slice.FakeFrom(input, size_t(start) * hidden * 4); slice.Resize({chunk, hidden});
                Require(FastllmCudaMergeMOEGGUFHost(slice, gate, scratch, output,
                    weights.data(), experts, ids.data() + start * topk, scores.data() + start * topk,
                    topk, selected, true, false, 0, 32), "large prefill silently fell back");
                Cuda(cudaStreamSynchronize(cudaStreamPerThread));
                Cuda(cudaMemcpy((variant == 0 ? expected : actual).data() + size_t(start) * hidden,
                    output.cudaData, size_t(chunk) * hidden * 4, cudaMemcpyDeviceToHost));
            }
            if (variant) Require(actual == expected, "compact streamed prefill differs from legacy clearing");
        }
        std::printf("LARGE_PREFILL_PASS ownership=%d skew=%d rows=%d routes=%d\n", ownership, int(skewed), rows, rows * topk);
    }
}

enum class CacheCase { Default, Full, Placement };

static void Run(int gateKind, int downKind, int hidden, int inter, int passes, CacheCase cacheCase,
                bool ownedPp = false, int device = 0, bool qwenTopk10 = false, bool overlapReplay = false,
                bool workspaceReplay = false, bool largePrefill = false, bool batchEntry = false) {
    constexpr int experts = 64, layers = 2;
    const int topk = qwenTopk10 || batchEntry ? 10 : 6;
    Cuda(cudaSetDevice(device));
    const int cacheLayers = layers + int(ownedPp);
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> weights[layers + 1];
    std::vector<std::pair<Data *, std::string>> registration;
    FastllmCudaMoeCacheLayer descriptors[layers + 1];
    size_t stride = 0;
    for (int layer = 0; layer < cacheLayers; ++layer) {
        weights[layer].resize((experts + 1) * 2, nullptr);
        for (int expert = 0; expert < experts; ++expert) for (int part = 0; part < 2; ++part) {
            auto w = Weight(part ? downKind : gateKind, part ? hidden : 2 * inter,
                            part ? inter : hidden, expert + layer * 101 + part * 19, part);
            weights[layer][(expert+1)*2+part] = w.get();
            registration.push_back({w.get(), part ? "linear" : "linearSwiglu"});
            owned.push_back(std::move(w));
        }
        stride = std::max(stride, size_t(weights[layer][2]->GetBytes() + weights[layer][3]->GetBytes() + 256));
        descriptors[layer] = {weights[layer].data(), int(weights[layer].size()), false, 0, false,
            ownedPp ? (layer < layers ? device : 1-device) : -1, true};
    }
    const int slots = cacheCase == CacheCase::Full ? layers * experts : workspaceReplay ? 64 : 32;
    SetMoeCudaCacheBytes(slots * ((stride+127)/128*128));
    Require(FastllmCudaPrepareMoeCache(descriptors, cacheLayers, [&] { RegisterNumasMoeWeightBatch(registration); }),
            "prepare Qwen shared cache");
    Require(FastllmCudaMoeCacheIsQwen38(weights[0].data(), weights[0].size()), "Qwen cache profile missing");
    // The native cache must agree with an independently prepared canonical
    // cache. Reusing the candidate's resident path as its oracle would conceal
    // a shared row-layout bug in admission and graph replay.
    const bool native = gateKind >= 0;
    std::vector<std::unique_ptr<Data>> referenceOwned;
    std::vector<Data *> referenceWeights[layers];
    if (native) {
        FastllmCudaMoePrefillResidents resident;
        Require(FastllmCudaGetMoePrefillResidents(weights[0].data(), experts, resident, true) &&
                resident.nativeGGUF, "native GGUF cache was not selected");
        std::vector<std::pair<Data *, std::string>> referenceRegistration;
        FastllmCudaMoeCacheLayer referenceDescriptors[layers];
        for (int layer = 0; layer < layers; ++layer) {
            referenceWeights[layer].resize((experts + 1) * 2, nullptr);
            for (int expert = 0; expert < experts; ++expert) for (int part = 0; part < 2; ++part) {
                auto w = Weight(part ? downKind : gateKind, part ? hidden : 2*inter,
                    part ? inter : hidden, expert + layer*101 + part*19, part);
                referenceWeights[layer][(expert+1)*2+part] = w.get();
                referenceRegistration.push_back({w.get(), part ? "linear" : "linearSwiglu"});
                referenceOwned.push_back(std::move(w));
            }
            referenceDescriptors[layer] = {referenceWeights[layer].data(), int(referenceWeights[layer].size()),
                false, 0, false, ownedPp ? device : -1};
        }
        Require(FastllmCudaPrepareMoeCache(referenceDescriptors, layers,
            [&] { RegisterNumasMoeWeightBatch(referenceRegistration); }), "prepare canonical oracle cache");
        Require(!FastllmCudaMoeCacheIsQwen38(referenceWeights[0].data(), referenceWeights[0].size()),
                "Qwen cache profile leaked into Standard oracle");
        Require(!FastllmCudaNativeMoeGraphOwner(referenceWeights[0].data(), referenceWeights[0].size(), 1),
                "Qwen graph dispatch leaked into Standard oracle");
        Require(FastllmCudaGetMoePrefillResidents(referenceWeights[0].data(), experts, resident, true) &&
                !resident.nativeGGUF, "oracle cache unexpectedly uses native GGUF");
    }
    if (ownedPp) {
        Cuda(cudaSetDevice(1-device));
        void *scope = FastllmCudaBeginMoeDecode(weights[layers].data(), weights[layers].size(), topk);
        Require(scope, "prepare peer owner policy");
        Require(FastllmCudaNativeMoeGraphOwner(weights[layers].data(), weights[layers].size(), 1),
            "peer graph rejected its own PP layer");
        Require(!FastllmCudaNativeMoeGraphOwner(weights[0].data(), weights[0].size(), 1),
            "peer graph accepted another PP owner's layer");
        FastllmCudaEndMoeDecode(scope);
        Cuda(cudaSetDevice(device));
    }
    if (cacheCase == CacheCase::Placement)
        Qwen4GGUFTestAccess::CheckResidentPrefixPolicy(weights[0], hidden);
    if (largePrefill && native) CheckLargePrefill(weights[0], hidden);
    double worstL2 = 0;
    int checks = 0;
    // The exact Qwen shape uses its FP16 activation and all verifier widths,
    // including the non-power-of-two MTP2 case. Keep the broader dtype/row
    // sweep separate so exhaustive placement enumeration remains bounded.
    const std::vector<DataType> types = qwenTopk10 ? std::vector<DataType>{FLOAT16}
                                                 : std::vector<DataType>{FLOAT32, FLOAT16, BFLOAT16};
    std::unique_ptr<HybridMoeBatch> eager[layers];
    for (auto &entry : eager) entry = std::make_unique<HybridMoeBatch>();
    const std::vector<int> rowCounts = batchEntry ? std::vector<int>{1, 3, 16, 5, 33, 1, 17} : overlapReplay ? std::vector<int>{1, 3} :
        qwenTopk10 ? std::vector<int>{1, 2, 3, 4, 9, 17} : std::vector<int>{1, 2, 4, 8, 17, 33, 65};
    for (DataType dtype : types) for (int rows : rowCounts) {
        Data input(dtype, {rows, hidden}), ids[layers], scores[layers], output[layers]; Gpu(input);
        for (int layer = 0; layer < layers; ++layer) {
            ids[layer].dataType = INT32; ids[layer].Resize({rows,topk}); Gpu(ids[layer]);
            scores[layer].dataType = FLOAT32; scores[layer].Resize({rows,topk}); Gpu(scores[layer]);
        }
        void *scope = FastllmCudaBeginMoeDecode(weights[0].data(), weights[0].size(), topk);
        Require(scope, "begin Standard cache policy");
        if (ownedPp) {
            Require(FastllmCudaNativeMoeGraphOwner(weights[0].data(), weights[0].size(), rows),
                "local graph rejected its own PP layer");
            Require(!FastllmCudaNativeMoeGraphOwner(weights[layers].data(), weights[layers].size(), rows),
                "local graph accepted another PP owner's layer");
        }
        FastllmCudaEndMoeDecode(scope);
        void *handles[layers]{}, *children[layers]{}, *graph = nullptr, *exec = nullptr, *replay = nullptr;
        for (int layer = 0; !batchEntry && layer < layers; ++layer) {
            handles[layer] = FastllmCudaCreateNativeMoeFullGraph(layer ? output[0] : input,
                ids[layer], scores[layer], output[layer], weights[layer].data(), weights[layer].size(), layer,
                nullptr, &children[layer]);
            Require(handles[layer] && children[layer], ("create Standard mailbox child dtype=" + std::to_string(dtype) + " rows=" + std::to_string(rows)).c_str());
        }
        HybridMoeGraph managed;
        if (batchEntry) {
            // The eager wrapper owns shape changes, stable inputs and handles.
        } else if (qwenTopk10) {
            Require(managed.Compose(std::vector<const void *>(children, children + layers),
                std::vector<void *>(handles, handles + layers)), "compose managed Standard mailbox");
        } else {
            Require(FastllmCudaGraphCompose(const_cast<const void *const *>(children), layers, &graph, &exec), "compose Standard mailbox");
            Require(FastllmCudaCreateNativeMoeReplayGraph(graph, handles, layers, &replay), "strip Standard timing");
        }
        for (int pass = 0; pass < passes; ++pass) {
            std::vector<float> source(rows*hidden), actual[layers];
            std::vector<int32_t> routes[layers];
            std::vector<float> scale[layers];
            std::vector<uint16_t> packed(source.size());
            for (size_t i = 0; i < source.size(); ++i) {
                source[i] = float(int((i*13+pass*7)%61)-30)/32;
                packed[i] = dtype == FLOAT16 ? __half_as_ushort(__float2half_rn(source[i])) : Float32ToBFloat16RNEBits(source[i]);
            }
            Cuda(cudaMemcpy(input.cudaData, dtype == FLOAT32 ? (void *)source.data() : (void *)packed.data(),
                            source.size() * (dtype == FLOAT32 ? 4 : 2), cudaMemcpyHostToDevice));
            for (int layer = 0; layer < layers; ++layer) {
                routes[layer].resize(rows*topk); scale[layer].resize(rows*topk);
                auto &route = routes[layer]; auto &scoresHost = scale[layer];
                for (int row = 0; row < rows; ++row) for (int k = 0; k < topk; ++k) {
                    const int r = row*topk+k;
                    // Alternate hot routes, eviction, repeated experts and zero/negative weights.
                    route[r] = (pass % 4 == 0 ? pass*7 : 0) + layer*3 + k*5 + row;
                    route[r] %= experts;
                    if (k == 1 && pass % 3 == 0) route[r] = route[row*topk];
                    scoresHost[r] = k == 0 ? 0.f : float((k+row)%5-1)/16;
                }
                Cuda(cudaMemcpy(ids[layer].cudaData, route.data(), route.size()*4, cudaMemcpyHostToDevice));
                Cuda(cudaMemcpy(scores[layer].cudaData, scoresHost.data(), scoresHost.size()*4, cudaMemcpyHostToDevice));
            }
            const int replays = overlapReplay ? 3 : 1;
            Data snapshots[layers];
            if (overlapReplay) for (auto &snapshot : snapshots) {
                snapshot.dataType = FLOAT32;
                snapshot.Resize({replays, rows, hidden}); Gpu(snapshot);
            }
            for (int replayIndex = 0; replayIndex < replays; ++replayIndex) {
                if (workspaceReplay && replayIndex == 1) {
                    auto arena = FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), stride * 8);
                    Require(bool(arena), "cache workspace lease failed");
                    Require(!FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), stride),
                        "nested workspace lease was accepted");
                    void *scratch = AllocateCudaWorkspace(arena, arena->Capacity());
                    Require(scratch, "borrowed cache payload cannot be allocated");
                    Cuda(cudaMemsetAsync(scratch, 0xff, arena->Capacity(), cudaStreamPerThread));
                    FastllmCudaFree(scratch);
                    arena.reset();
                }
                scope = FastllmCudaBeginMoeDecode(weights[0].data(),weights[0].size(),topk);
                Require(scope, "replay policy scope");
                // Match the model's owner validation with uploads outstanding.
                // No host readback or eager oracle may drain the upload stream
                // between these replays; snapshot every output on the device.
                if (overlapReplay) for (int layer = 0; layer < layers; ++layer)
                    Require(FastllmCudaNativeMoeGraphOwner(weights[layer].data(),
                        weights[layer].size(), rows) == scope, "hot replay changed cache owner");
                if (batchEntry) {
                    int branches = 0;
                    for (int layer = 0; layer < layers; ++layer)
                        Require(eager[layer]->Run(layer ? output[0] : input, ids[layer], scores[layer],
                            output[layer], weights[layer].data(), weights[layer].size(), layer,
                            [&] { ++branches; }), "shape-sized eager batch entry rejected valid rows");
                    Require(branches == layers, "eager batch repeated or lost shared branch");
                } else Require(qwenTopk10 ? managed.Launch() :
                    FastllmCudaLaunchNativeMoeFullGraph(pass%3 ? replay : exec,handles,layers,pass%3==0), "Standard full replay");
                if (overlapReplay) for (int layer = 0; layer < layers; ++layer)
                    Cuda(cudaMemcpyAsync(static_cast<float *>(snapshots[layer].cudaData) + replayIndex*rows*hidden,
                        output[layer].cudaData, size_t(rows)*hidden*4, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                FastllmCudaEndMoeDecode(scope);
            }
            std::vector<float> saved[layers];
            for (int layer = 0; layer < layers; ++layer) {
                saved[layer].resize(size_t(replays)*rows*hidden);
                Cuda(cudaMemcpy(saved[layer].data(), overlapReplay ? snapshots[layer].cudaData : output[layer].cudaData,
                    saved[layer].size()*4, cudaMemcpyDeviceToHost));
            }
            for (int replayIndex = 0; replayIndex < replays; ++replayIndex) for (int layer = 0; layer < layers; ++layer) {
                actual[layer].assign(saved[layer].begin()+replayIndex*rows*hidden,
                                     saved[layer].begin()+(replayIndex+1)*rows*hidden);
                // Standard NUMA and CUDA retain different activation rounding.
                // Build independent existing CPU/GPU expert references using
                // the actual preceding activation, then require each output row
                // to equal one valid mixture of those experts. Enumerating all
                // 2^topk placements also detects lost/duplicated contributions.
                const auto &activation = layer ? actual[0] : source;
                std::vector<int32_t> cpuRoutes(rows*topk,-1);
                std::vector<float> cpu(size_t(rows)*topk*hidden), gpu(cpu.size());
                NumasMoeDecodeExpertsBatch(activation.data(), cpu.data(), rows, weights[layer].data(),
                    weights[layer].size(), routes[layer].data(), cpuRoutes.data(), scale[layer].data(), topk, layer);
                Data referenceInput(FLOAT32, {rows,hidden}), referenceScores(FLOAT32,{rows,topk}), gate, result;
                Gpu(referenceInput); Gpu(referenceScores);
                Cuda(cudaMemcpy(referenceInput.cudaData,activation.data(),activation.size()*4,cudaMemcpyHostToDevice));
                for (int k=0;k<topk;++k) {
                    std::vector<float> one(rows*topk,0), values(rows*hidden);
                    for (int row=0;row<rows;++row) one[row*topk+k]=1;
                    Cuda(cudaMemcpy(referenceScores.cudaData,one.data(),one.size()*4,cudaMemcpyHostToDevice));
                    auto &oracle = native ? referenceWeights[layer] : weights[layer];
                    // The candidate is already captured; keep the eager GPU
                    // oracle on its original full-warp projection.
                    // The legacy eager cache entry has a bounded verifier
                    // workspace. Use independent one-row oracle calls so the
                    // graph regression can exercise arbitrary batch lengths.
                    for (int row=0;row<rows;++row) {
                        Data oneInput;
                        oneInput.FakeFrom(referenceInput,size_t(row)*hidden*sizeof(float));
                        oneInput.Resize({1,hidden});
                        Require(FastllmCudaMergeMOECache(oneInput,gate,result,oracle.data(),
                            oracle.size(),static_cast<int32_t*>(ids[layer].cudaData)+row*topk,
                            static_cast<float*>(referenceScores.cudaData)+row*topk,topk),"GPU expert oracle");
                        Cuda(cudaMemcpy(values.data()+size_t(row)*hidden,result.cudaData,
                            size_t(hidden)*sizeof(float),cudaMemcpyDeviceToHost));
                    }
                    for (int row=0;row<rows;++row)
                        std::copy_n(values.data()+row*hidden,hidden,gpu.data()+(row*topk+k)*hidden);
                }
                for (int row=0;row<rows;++row) {
                    double best=1e100;
                    for (int mask=0;mask<(1<<topk);++mask) {
                        double err=0,norm=0;
                        for (int col=0;col<hidden;++col) {
                            float expected=0;
                            for (int k=0;k<topk;++k) {
                                const float value=(mask&(1<<k)?gpu:cpu)[(row*topk+k)*hidden+col];
                                if (rows>1) expected=std::fma(value,scale[layer][row*topk+k],expected);
                                else { volatile float product=value*scale[layer][row*topk+k]; expected+=product; }
                            }
                            const float value=actual[layer][row*hidden+col];
                            if (!std::isfinite(value)) std::fprintf(stderr,
                                "nonfinite kind=%d/%d dtype=%d rows=%d pass=%d layer=%d row=%d col=%d CPU=%g GPU=%g\n",
                                gateKind,downKind,dtype,rows,pass,layer,row,col,cpu[row*topk*hidden+col],gpu[row*topk*hidden+col]);
                            Require(std::isfinite(value),"nonfinite graph output");
                            const double delta=double(value)-expected; err+=delta*delta; norm+=double(expected)*expected;
                        }
                        best=std::min(best,std::sqrt(err/std::max(norm,1e-20)));
                    }
                    worstL2=std::max(worstL2,best);
                    if (best>1e-5) std::fprintf(stderr,"kind=%d/%d dtype=%d rows=%d pass=%d layer=%d row=%d best_mixture_L2=%g\n",gateKind,downKind,dtype,rows,pass,layer,row,best);
                    Require(best<=1e-5,"graph differs from every CPU/GPU expert mixture"); ++checks;
                }
            }
        }
        if (batchEntry) {
            // Retain the same wrappers through the next shape and dtype.
        } else if (qwenTopk10) {
            managed.Reset();
            Require(!managed && !managed.Launch(), "managed graph reset");
        } else {
            FastllmCudaGraphExecDestroy(replay); FastllmCudaGraphExecDestroy(exec); FastllmCudaGraphDestroy(graph);
            for (void *handle : handles) FastllmCudaReleaseNativeMoeFullGraph(handle);
        }
    }
    for (auto &entry : eager) entry.reset();
    if (native) FastllmCudaReleaseMoeCache(referenceWeights[0].data(), referenceWeights[0].size());
    FastllmCudaReleaseMoeCache(weights[0].data(),weights[0].size()); ClearNumasMoeRuntimeCache();
    for (const auto &w : referenceOwned) ReleaseNumasMoeWeightArena(w.get());
    for (const auto &w : owned) ReleaseNumasMoeWeightArena(w.get());
    std::printf("PASS Standard mailbox gate=%d down=%d device=%d owned_pp=%d topk=%d checks=%d worst_mixture_L2=%.8g\n",
        gateKind,downKind,device,int(ownedPp),topk,checks,worstL2);
}
// NUMA registration stores packed block128 FP8. HY4 exercises 16 routed
// experts for both a single decode token and up to 16 batched verify rows.
static void CheckBlock128NumaGraph() {
    constexpr int width = 128, experts = 48, topk = 16, pitch = 132;
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> weights(2 + experts * 2, nullptr);
    std::vector<std::pair<Data *, std::string>> registration;
    for (int e = 0; e < experts; ++e)
        for (int part = 0; part < 2; ++part) {
            const int rows = part ? width : 2 * width;
            auto w = std::make_unique<Data>(FP8_E4M3_BLOCK_128, std::vector<int>{rows, width});
            w->blockK = 1;
            w->blockM = 128;
            w->Allocate();
            for (int row = 0; row < rows; ++row) {
                auto tile = w->cpuData + row * pitch;
                memset(tile, 0, width);
                tile[row % width] = 0x38;
                const float scale = part && (e & 1) ? .5f : 1.f;
                memcpy(tile + width, &scale, sizeof(scale));
            }
            weights[2 + e * 2 + part] = w.get();
            registration.emplace_back(w.get(), part ? "linear" : "linearSwiglu");
            owned.push_back(std::move(w));
        }
    SetMoeCudaCacheBytes(32ULL * width * pitch * 3);
    HybridMoeCachePlan ordinary(HybridMoeMath::Standard, 10.f);
    ordinary.Add(weights, "numa", 0);
    Require(ordinary.Prepare([&] { RegisterNumasMoeWeightBatch(registration); }, true),
            "register ordinary NUMA FP8");
    Require(!FastllmCudaNativeMoeGraphOwner(weights.data(), weights.size(), 1),
            "ordinary FP8 unexpectedly selected the HY4 graph profile");
    FastllmCudaReleaseMoeCache(weights.data(), weights.size());

    HybridMoeCachePlan plan(HybridMoeMath::Hy4Flash, 10.f);
    plan.Add(weights, "numa", 0);
    Require(plan.Prepare([&] { RegisterNumasMoeWeightBatch(registration); }, true), "register NUMA FP8");
    for (int rows : {1, 4, 16}) {
        Data x(FLOAT32, {rows, width}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk}), out;
        Gpu(x);
        Gpu(ids);
        Gpu(scores);
        HybridMoeDecodeStep step;
        step.Begin(weights.data(), weights.size(), topk);
        void *child = nullptr;
        auto handle = FastllmCudaCreateNativeMoeFullGraph(x, ids, scores, out, weights.data(), weights.size(),
                                                          1, nullptr, &child);
        Require(handle && child, "create NUMA block128 FP8 child");
        HybridMoeGraph graph;
        Require(graph.Compose({child}, {handle}), "compose NUMA block128 FP8");
        for (int pass = 0; pass < 4; ++pass) {
            std::vector<float> values(rows * width), scale(rows * topk, 1.f / topk), actual(rows * width);
            std::vector<int> routed(rows * topk);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < width; ++j)
                    values[r * width + j] = float(1 + (r + j + pass) % 6) / 8.f;
                for (int j = 0; j < topk; ++j)
                    routed[r * topk + j] = (r * 3 + j + pass) % experts;
            }
            Cuda(cudaMemcpy(x.cudaData, values.data(), values.size() * 4, cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(ids.cudaData, routed.data(), routed.size() * 4, cudaMemcpyHostToDevice));
            Cuda(cudaMemcpy(scores.cudaData, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice));
            Require(graph.Launch(), "launch NUMA block128 FP8 graph");
            Cuda(cudaMemcpy(actual.data(), out.cudaData, actual.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < actual.size(); ++i) {
                const float v = values[i];
                Require(std::abs(actual[i] - .75f * v * v / (1.f + std::exp(-v))) < .012f,
                        "NUMA block128 result mismatch");
            }
            step.Finish();
            if (pass < 3)
                step.Begin(weights.data(), weights.size(), topk);
        }
    }
    FastllmCudaReleaseMoeCache(weights.data(), weights.size());
    ClearNumasMoeRuntimeCache();
    for (auto &w : owned)
        ReleaseNumasMoeWeightArena(w.get());
}
int main(int argc, char **argv) {
    try {
        if (!FastllmCudaGetDeviceCount()) return 77;
        SetThreads(4); SetCudaGraph(true);
        if(argc>1 && std::strcmp(argv[1],"--numa-block128")==0){
            CheckBlock128NumaGraph();
            std::puts("ALL_PASS");
            return 0;
        }
        const bool batchEntry = argc > 1 && std::strcmp(argv[1], "--batch-entry") == 0;
        const bool groupedFormats = argc > 1 && std::strcmp(argv[1], "--grouped-formats") == 0;
        const bool largePrefill = argc > 1 && std::strcmp(argv[1], "--large-prefill") == 0;
        const bool workspaceReplay = argc > 1 && std::strcmp(argv[1], "--workspace-replay") == 0;
        const bool overlapReplay = workspaceReplay || (argc > 1 && std::strcmp(argv[1], "--cache-overlap") == 0);
        const bool qwenTopk10 = overlapReplay || (argc > 1 && std::strcmp(argv[1], "--qwen-topk10") == 0);
        if (groupedFormats || qwenTopk10) {
            std::string error;
            Require(kernels::Configure("{\"mode\":\"quick\",\"budget_ms\":60000,\"repeats\":4}",error),
                "configure grouped kernel validation");
        }
        const bool modelShape = qwenTopk10 || (argc > 1 && std::strcmp(argv[1], "--model-shape") == 0);
        const bool placementPolicy = argc > 1 && std::strcmp(argv[1], "--placement-policy") == 0;
        const bool ownedPp = argc > 1 && std::strcmp(argv[1], "--owned-pp") == 0;
        Require(!ownedPp || FastllmCudaGetDeviceCount() >= 2, "owned PP test requires two GPUs");
        const int hidden = modelShape ? 2560 : 256, inter = modelShape ? 640 : largePrefill || groupedFormats ? 256 : 128;
        const std::vector<std::pair<int,int>> formats = groupedFormats
            ? std::vector<std::pair<int,int>>{{16,20},{17,20},{23,23},{22,42},{21,20},{18,20}}
            : std::vector<std::pair<int,int>>{{-1,-1},{22,42},{42,42},{21,20},{18,20}};
        const int passes = batchEntry ? 2 : placementPolicy || largePrefill ? 1 :
            overlapReplay ? 12 : modelShape || ownedPp || groupedFormats ? 4 : 40;
        const auto cacheCase = placementPolicy ? CacheCase::Placement : CacheCase::Default;
        for (int device = 0; device < (ownedPp ? 2 : 1); ++device)
            for (auto pair : formats)
                Run(pair.first, pair.second, hidden, inter, passes, cacheCase, ownedPp, device,
                    qwenTopk10, overlapReplay, workspaceReplay, largePrefill, batchEntry);
        // A full cache still needs a live mailbox step on its first replay.
        if (argc == 1) Run(-1, -1, 256, 128, 2, CacheCase::Full);
        if (groupedFormats || qwenTopk10) {
            const auto report=kernels::Report();
            Require(report.find("cuda.moe.gguf.grouped")!=std::string::npos,"grouped candidates registered");
            Require(report.find("relative_l2")!=std::string::npos,"grouped candidates validated");
            std::printf("KERNEL_POLICY %s\n",report.c_str());
        }
        std::puts("ALL_PASS"); return 0;
    } catch (const std::exception &e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
