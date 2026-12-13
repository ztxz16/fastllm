#include "fastllm.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-nvfp4-prefill.h"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-awq-sm70.cuh"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <random>
#include <type_traits>
#include <set>
#include <stdexcept>
#include <vector>

static void Check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static float Fp4(int x) {
    static const float values[] = {0,.5,1,1.5,2,3,4,6};
    return (x & 8 ? -1 : 1) * values[x & 7];
}
static float Fp8(unsigned x) {
    int exponent = (x >> 3) & 15, mantissa = x & 7;
    return exponent ? std::ldexp(1.f + mantissa / 8.f, exponent - 7)
                    : std::ldexp(float(mantissa), -9);
}
static float Round(float x, fastllm::DataType type) {
    return type == fastllm::DataType::BFLOAT16 ? __bfloat162float(__float2bfloat16_rn(x))
                                             : __half2float(__float2half_rn(x));
}
struct OracleWeight {
    int rows, cols;
    std::vector<unsigned char> packed, scales;
    std::vector<float> globals;
    double Get(int row, int column) const {
        unsigned byte = packed[size_t(row) * cols / 2 + column / 2];
        return double(Fp4((byte >> (4 * (column % 2))) & 15)) *
            Fp8(scales[size_t(row) * (cols / 16) + column / 16]) *
            globals[globals.size() == 2 && row >= rows / 2 ? 1 : 0];
    }
};
static bool RunNative(const fastllm::Data &input, fastllm::Data &gate,
        fastllm::Data &part, fastllm::Data &output, std::vector<fastllm::Data*>& weights,
        const std::vector<int32_t>& indices, const std::vector<float>& scores,
        int32_t *deviceIndices, float *deviceScores, int batch, int topk, int hidden, int inter) {
    const bool bf16=input.dataType==fastllm::DataType::BFLOAT16;
    if(batch==1) return (bf16 ? FastllmCudaBFloat16MergeMOENVFP4Batch1Indexed :
        FastllmCudaHalfMergeMOENVFP4Batch1Indexed)(input,gate,output,weights.data(),weights.size(),
        deviceIndices,deviceScores,topk,hidden,inter);
    if(batch<=64) return (bf16 ? FastllmCudaBFloat16MergeMOENVFP4SmallBatchIndexed :
        FastllmCudaHalfMergeMOENVFP4SmallBatchIndexed)(input,gate,output,weights.data(),weights.size(),
        deviceIndices,deviceScores,batch,topk,hidden,inter);
    int experts=weights.size()/2-1, total=batch*topk, maximum=0;
    std::vector<int> counts(experts),starts(experts),cursor(experts),rows(total),positions(total);
    std::vector<float> routeScales(total);
    for(int e:indices)++counts[e];
    for(int e=0;e<experts;++e) {
        starts[e]=e ? starts[e-1]+counts[e-1] : 0;
        cursor[e]=starts[e];maximum=std::max(maximum,counts[e]);
    }
    for(int i=0;i<total;++i) {
        int pos=cursor[indices[i]]++;rows[pos]=i/topk;routeScales[pos]=scores[i];positions[i]=pos;
    }
    return (bf16 ? FastllmCudaBFloat16MergeMOENVFP4GroupedIndexed :
        FastllmCudaHalfMergeMOENVFP4GroupedIndexed)(input,gate,part,output,weights.data(),weights.size(),
        rows.data(),routeScales.data(),positions.data(),starts.data(),counts.data(),
        batch,topk,total,maximum,hidden,inter);
}
#ifndef USE_ROCM
static void CheckFloatDecode(std::vector<fastllm::Data *> &weights,
                             const std::vector<OracleWeight> &original, int top) {
    using namespace fastllm;
    const int hidden = original[0].cols, inter = original[1].cols;
    std::vector<float> x(hidden), scores(top), actual(hidden);
    std::vector<int> ids(top);
    for (int k = 0; k < hidden; ++k) x[k] = std::sin(float(k + 1)) * .75f;
    for (int t = 0; t < top; ++t) scores[t] = float(t + 1) / (top + 2);
    Data input(FLOAT32, {1, hidden}, x), index(INT32, {1, top}), score(FLOAT32, {1, top}, scores);
    index.Allocate(false);
    std::memset(index.cpuData, 0, index.GetBytes());
    for (auto *d : {&input, &index, &score}) d->ToDevice(CUDA, std::vector<int>{0});
    Data middle, output;
    auto run = [&] {
        Require(RunCudaPackedNvfp4Decode(input, index, score, middle, output, weights.data(), weights.size()),
                "FP32 indexed packed decode declined");
    };
    run();
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    run();
    Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int step = 0; step < 2; ++step) {
        for (int t = 0; t < top; ++t) {
            ids[t] = (1 + 3 * t + step) % (original.size() / 2);
            scores[t] *= .875f;
        }
        Check(cudaMemcpyAsync(index.cudaData, ids.data(), index.GetBytes(), cudaMemcpyHostToDevice, cudaStreamPerThread));
        Check(cudaMemcpyAsync(score.cudaData, scores.data(), score.GetBytes(), cudaMemcpyHostToDevice, cudaStreamPerThread));
        Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        Check(cudaMemcpy(actual.data(), output.cudaData, output.GetBytes(), cudaMemcpyDeviceToHost));
        std::vector<double> ref(hidden, 0.);
        for (int t = 0; t < top; ++t) {
            const auto &gu = original[2 * ids[t]], &down = original[2 * ids[t] + 1];
            for (int n = 0; n < inter; ++n) {
                double g = 0., u = 0.;
                for (int k = 0; k < hidden; ++k) {
                    g += x[k] * gu.Get(n, k);
                    u += x[k] * gu.Get(n + inter, k);
                }
                const double mid = g * u / (1. + std::exp(-g));
                for (int k = 0; k < hidden; ++k) ref[k] += mid * down.Get(k, n) * scores[t];
            }
        }
        double error = 0., norm = 0.;
        for (int k = 0; k < hidden; ++k) {
            error += (actual[k] - ref[k]) * (actual[k] - ref[k]);
            norm += ref[k] * ref[k];
        }
        const double relative = std::sqrt(error / norm);
        printf("packed FP32 replay %d, relative L2 vs FP64 %.8g\n", step, relative);
        Require(relative < 2e-5, "FP32 packed graph output differs from FP64 oracle");
    }
    Check(cudaGraphExecDestroy(exec));
    Check(cudaGraphDestroy(graph));
}
#endif

static void CheckSm70CompactLayout(const fastllm::Data &weight, const OracleWeight &reference) {
    const size_t groups = reference.cols / 16;
    const size_t payloadBytes = size_t(reference.rows) * reference.cols / 2;
    const size_t scaleBytes = size_t(reference.rows) * groups;
    Require(weight.GetBytes() == payloadBytes + scaleBytes + reference.rows / 32 * sizeof(float),
            "S884 E4M3 allocation size");
    for (int row = 0; row < reference.rows; ++row) {
        float global;
        memcpy(&global, weight.cpuData + payloadBytes + scaleBytes + row / 32 * sizeof(float), sizeof(global));
        Require(global == reference.globals[size_t(row) * reference.globals.size() / reference.rows],
                "S884 E4M3 tile global scale");
        for (size_t group = 0; group < groups; ++group) {
            const size_t pair = (row / 32 * (groups / 2) + group / 2) * 32 + row % 32;
            Require(weight.cpuData[payloadBytes + pair * 2 + group % 2] == reference.scales[row * groups + group],
                    "S884 E4M3 group scale");
            for (int byte = 0; byte < 8; ++byte) {
                uint32_t word;
                memcpy(&word, weight.cpuData + pair * 16 + group % 2 * 8 + byte / 4 * 4, sizeof(word));
                const int shift = byte % 4 * 4;
                const int original = (word >> shift & 15) | ((word >> (16 + shift) & 15) << 4);
                Require(original == reference.packed[(row * groups + group) * 8 + byte], "S884 FP4 codes");
            }
        }
    }
}

static void InitNvfp4Checkpoint(fastllm::Data &checkpoint, const OracleWeight &w) {
    using namespace fastllm;
    checkpoint.blockK = 1;
    checkpoint.blockM = 16;
    checkpoint.Resize({w.rows, w.cols});
    checkpoint.Allocate(false);
    checkpoint.scales = w.globals;
    memcpy(checkpoint.cpuData, w.packed.data(), w.packed.size());
    memcpy(GetNVFP4ScaleData(checkpoint), w.scales.data(), w.scales.size());
}

static std::vector<std::unique_ptr<fastllm::Data>> MakeExpertWeights(int hidden, int inter, std::mt19937 &rng,
        std::vector<fastllm::Data*> &canonical, std::vector<fastllm::Data*> *packed = nullptr,
        std::vector<OracleWeight> *original = nullptr, bool s884 = false) {
    using namespace fastllm;
    std::vector<std::unique_ptr<Data>> storage;
    const int experts = canonical.size() / 2 - 1;
    for (int expert = 0; expert < experts; ++expert) {
        for (int part = 0; part < 2; ++part) {
            OracleWeight w{part == 0 ? inter * 2 : hidden, part == 0 ? hidden : inter};
            w.packed.resize(size_t(w.rows) * w.cols / 2);
            w.scales.resize(size_t(w.rows) * w.cols / 16);
            for (auto& v : w.packed) v = rng() % 256;
            static const unsigned char scaleValues[] = {0,1,8,15,0x38,0x48,0x62,0x7e};
            for (auto& v : w.scales) v = expert == 0 ? 0 : scaleValues[rng() % 8];
            // Real Naive layer-1 globals: unequal gate/up and maximum E4M3.
            // Also exercise ratios substantially beyond the old FP16 limit.
            w.globals = part == 0 ? std::vector<float>{9.264264e-5f * (expert + 1), 4.196167e-5f}
                                 : std::vector<float>{1.1e-4f / (expert + 1)};
            for (bool compact : {true, false}) {
                if (compact && !packed) continue;
                auto data=std::make_unique<Data>(compact ? DataType::NVFP4_BLOCK_16_E4M3_PACKED : DataType::NVFP4_BLOCK_16);
                data->blockK=1;data->blockM=16;data->Resize({w.rows,w.cols});data->Allocate(false);
                const size_t perRow=data->GetBytes()/w.rows;
                Require(!compact || perRow==((4+size_t(w.cols/16)*9+3)&~size_t(3)),"compact row storage expanded");
                for(int row=0;row<w.rows;++row) {
                    auto* dst=data->cpuData+size_t(row)*perRow;
                    float global=w.globals[w.globals.size()==2 && row>=w.rows/2 ? 1 : 0];
                    if(compact) {memcpy(dst,&global,4);dst+=4;}
                    for(int block=0;block<w.cols/16;++block) {
                        memcpy(dst,w.packed.data()+size_t(row)*w.cols/2+block*8,8);
                        unsigned char scale=w.scales[size_t(row)*(w.cols/16)+block];
                        if(compact) dst[8]=scale;
                        else {float scaleFloat=Fp8(scale)*global;memcpy(dst+8,&scaleFloat,4);}
                        dst+=compact ? 9 : 12;
                    }
                }
                if (s884) {
                    const char *name = part ? "layers.0.mlp.experts.0.down_proj.weight" : "layers.0.mlp.experts.0.gateup_proj.weight";
                    Require(!compact && FastllmCudaPackSm70Nvfp4Expert(*data, "qwen4_exp", name, 0),
                            "S884 pack failed");
                    Data checkpoint(NVFP4_BLOCK_16_E4M3);
                    InitNvfp4Checkpoint(checkpoint, w);
                    Require(FastllmCudaPackSm70Nvfp4Expert(checkpoint, "qwen4_exp", name, 0), "checkpoint S884 pack");
                    if (checkpoint.dataType == NVFP4_BLOCK_16_S884_E4M3) {
                        CheckSm70CompactLayout(checkpoint, w);
                    } else {
                        Require(checkpoint.dataType == NVFP4_BLOCK_16_S884 && checkpoint.GetBytes() == data->GetBytes() &&
                                !memcmp(checkpoint.cpuData, data->cpuData, data->GetBytes()), "S884 FP16 fallback layout");
                    }
                    Require(data->GetBytes() == size_t(w.rows) * w.cols / 16 * 10 &&
                            data->expansionBytes == data->GetBytes(), "S884 allocation size");
                }
                data->directMemory=true;data->ToDevice(DataDevice::CUDA,std::vector<int>{0});
                (compact ? *packed : canonical)[2 + expert * 2 + part] = data.get();
                storage.push_back(std::move(data));
            }
            if (original) original->push_back(std::move(w));
        }
    }
    return storage;
}

// Change the route in place between replays. The host-index path runs the original
// expert linears and provides an independent reference for the captured result.
#ifndef USE_ROCM
static void CheckSm70TpShards() {
    using namespace fastllm;
    std::vector<int> devices{0, 1};
    // Unequal slices exercise both offsets and pitches. Gate/up owns two disjoint row ranges.
    for (int axis : {0, 1}) {
        DivisionScheme ranges = axis == 0
            ? DivisionScheme{{0, {{0, 64}, {192, 256}}}, {1, {{64, 192}, {256, 384}}}}
            : DivisionScheme{{0, {{0, 128}}}, {1, {{128, 384}}}};
        const std::string name = axis == 0 ? "model.mlp.experts.0.gateup_proj.weight"
                                           : "model.mlp.experts.0.down_proj.weight";
        auto fill = [&](Data &w, int rank) {
            std::vector<int> selected;
            if (rank >= 0)
                for (auto [begin, end] : ranges.at(rank))
                    for (int i = begin; i < end; ++i) selected.push_back(i);
            const int rows = rank >= 0 && axis == 0 ? int(selected.size()) : 384;
            const int cols = rank >= 0 && axis == 1 ? int(selected.size()) : 384;
            w.blockK = 1;
            w.blockM = 16;
            w.scales = axis == 0 ? std::vector<float>{0.5f, 2.f} : std::vector<float>{0.25f};
            w.Resize({rows, cols});
            w.Allocate(false);
            auto *scales = GetNVFP4ScaleData(w);
            for (int r = 0; r < rows; ++r) {
                const int sr = rank >= 0 && axis == 0 ? selected[r] : r;
                for (int c = 0; c < cols; c += 2) {
                    const int sc = rank >= 0 && axis == 1 ? selected[c] : c;
                    w.cpuData[size_t(r) * cols / 2 + c / 2] = uint8_t(sr * 17 + sc / 2 + sc / 16);
                    if (c % 16 == 0)
                        scales[size_t(r) * (cols / 16) + c / 16] = 32 + (sr * 7 + sc / 16) % 64;
                }
            }
        };
        Data full(NVFP4_BLOCK_16_E4M3), bias;
        fill(full, -1);
        Require(FastllmCudaPackSm70Nvfp4Expert(full, "qwen4_exp", name, devices), "TP S884 host pack");
        Require(SplitMultiCudaWeight(full, bias, devices, ranges, axis, true), "split S884");
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            Data reference(NVFP4_BLOCK_16_E4M3);
            fill(reference, device);
            Require(FastllmCudaPackSm70Nvfp4Expert(reference, "qwen4_exp", name, device), "reference S884 pack");
            const Data &shard = *full.multiDeviceDatas.at(device);
            Require(shard.dataType == reference.dataType && shard.dims == reference.dims, "S884 shard shape/type");
            std::vector<uint8_t> bytes(reference.GetBytes());
            Check(cudaMemcpy(bytes.data(), shard.cudaData, bytes.size(), cudaMemcpyDeviceToHost));
            Require(!memcmp(bytes.data(), reference.cpuData, bytes.size()), "S884 shard codes or FP16 scales");
            // Tune on both devices from the same host thread, as in layer-partitioned decode.
            Data x(FLOAT16, {1, shard.dims[1]}), y(FLOAT16, {1, shard.dims[0]});
            for (Data *d : {&x, &y}) {
                d->ToDevice(CUDA, std::vector<int>{device}, false);
                d->Allocate(false);
            }
            Check(cudaMemset(x.cudaData, 0, x.GetBytes()));
            Require(awq_sm70::GemmNvfp4(static_cast<const uint8_t *>(shard.cudaData),
                        static_cast<const half *>(x.cudaData), static_cast<half *>(y.cudaData),
                        1, shard.dims[1], shard.dims[0], cudaStreamPerThread), "S884 rank GEMM");
            Check(cudaDeviceSynchronize());
        }
    }
    FastllmCudaSetDevice(0);
}
#endif

static void CheckSm70Fp32Graph() {
    using namespace fastllm;
    constexpr int hidden = 2048, inter = 512, top = 8, experts = 11;
    std::vector<Data *> weights(2 + 2 * experts);
    std::mt19937 rng(941);
    auto storage = MakeExpertWeights(hidden, inter, rng, weights);
    Data x(FLOAT32, {1, hidden}), ids(INT32, {1, top}), scores(FLOAT32, {1, top});
    Data hostIds(INT32, {1, top}), hostScores(FLOAT32, {1, top});
    Data result(FLOAT32, {1, hidden}), expected(FLOAT32, {1, hidden});
    Data replayScratch[3], referenceScratch[3];
    for (Data *t : {&x, &ids, &scores, &hostIds, &hostScores, &result, &expected}) t->Allocate(true);
    for (int i = 0; i < hidden; ++i) reinterpret_cast<float *>(x.cpuData)[i] = (int(rng() % 1001) - 500) / 1000.f;
    for (Data *t : {&x, &ids, &scores, &result, &expected}) t->ToDevice(CUDA, std::vector<int>{0});
    auto merge = [&](Data &index, Data &mix, Data &out, Data (&scratch)[3]) {
        DoCudaMergeMOE(x, out, index, mix, scratch[0], scratch[1], scratch[2], weights.data(), nullptr,
                       0.f, MoeGateSwiglu, weights.size());
    };
    cudaGraph_t graph;
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    bool coldTable = PrepareCudaIndexedMoeWeights(weights.data(), weights.size());
    Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Check(cudaGraphDestroy(graph));
    Require(!coldTable, "cold expert pointer table was published during capture");

    merge(ids, scores, result, replayScratch);
    Check(cudaStreamSynchronize(cudaStreamPerThread));
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    merge(ids, scores, result, replayScratch);
    cudaGraphExec_t exec;
    Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    size_t nodes = 0;
    Check(cudaGraphGetNodes(graph, nullptr, &nodes));
    Require(nodes == 2, "expected fused NVFP4 gate and down graph nodes");
    Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    std::vector<float> actual(hidden), reference(hidden);
    for (int replay = 0; replay < 3; ++replay) {
        for (int i = 0; i < top; ++i) {
            reinterpret_cast<int *>(hostIds.cpuData)[i] = (3 * i + replay) % experts;
            reinterpret_cast<float *>(hostScores.cpuData)[i] = (1 + i + replay) / 8.f;
        }
        Check(cudaMemcpy(ids.cudaData, hostIds.cpuData, ids.GetBytes(), cudaMemcpyHostToDevice));
        Check(cudaMemcpy(scores.cudaData, hostScores.cpuData, scores.GetBytes(), cudaMemcpyHostToDevice));
        Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        Check(cudaStreamSynchronize(cudaStreamPerThread));
        merge(hostIds, hostScores, expected, referenceScratch);
        Check(cudaMemcpy(actual.data(), result.cudaData, result.GetBytes(), cudaMemcpyDeviceToHost));
        Check(cudaMemcpy(reference.data(), expected.cudaData, expected.GetBytes(), cudaMemcpyDeviceToHost));
        Require(actual == reference, "SM70 FP32 graph replay differs from unfused NVFP4");
    }
    Check(cudaGraphExecDestroy(exec));
    Check(cudaGraphDestroy(graph));
    // Moving an expert other than the first gate must also invalidate the table.
    weights.back()->ToDevice(CPU);
    weights.back()->ToDevice(CUDA, std::vector<int>{0});
    Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    bool staleTable = PrepareCudaIndexedMoeWeights(weights.data(), weights.size());
    Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Check(cudaGraphDestroy(graph));
    Require(!staleTable && PrepareCudaIndexedMoeWeights(weights.data(), weights.size()),
            "moving an expert must retire its pointer table");
    ReleaseCudaIndexedMoeWeights(weights.data());
}

// Prefill may give one expert only a few rows, even when the prompt is long.
// Its dense linear must leave the weights readable by an existing decode graph.
static void CheckSm70Fp16PrefillThenDecode() {
    using namespace fastllm;
    constexpr int hidden = 2048, inter = 512, experts = 16, top = 2;
    std::vector<Data *> weights(2 + 2 * experts);
    std::mt19937 rng(941);
    auto storage = MakeExpertWeights(hidden, inter, rng, weights);
    auto merge = [&](int rows) {
        Data input(FLOAT16, {rows, hidden}), ids(INT32, {rows, top}), scores(FLOAT32, {rows, top});
        Data output(FLOAT16, {rows, hidden}), scratch[3];
        for (Data *t : {&input, &ids, &scores, &output}) t->Allocate(false);
        for (int i = 0; i < rows * hidden; ++i)
            reinterpret_cast<half *>(input.cpuData)[i] = __float2half_rn((i % 47 - 23) / 64.f);
        for (int i = 0; i < rows * top; ++i) {
            reinterpret_cast<int *>(ids.cpuData)[i] = (3 + i) % experts;
            reinterpret_cast<float *>(scores.cpuData)[i] = i % top == 0 ? 0.75f : 0.25f;
        }
        for (Data *t : {&input, &ids, &scores, &output}) t->ToDevice(CUDA, std::vector<int>{0});
        DoCudaMergeMOE(input, output, ids, scores, scratch[0], scratch[1], scratch[2],
                       weights.data(), nullptr, 0.f, MoeGateSwiglu, weights.size());
        std::vector<uint16_t> values(rows * hidden);
        Check(cudaMemcpy(values.data(), output.cudaData, values.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        return values;
    };
    auto before = merge(2);
    const bool forceSync = FastllmCudaGetNcclForceSync();
    FastllmCudaSetNcclForceSync(true);
    merge(65);
    FastllmCudaSetNcclForceSync(forceSync);
    for (size_t i = 2; i < weights.size(); ++i)
        Require(!weights[i]->IsRepacked, "prefill repacked an indexed NVFP4 expert");
    Require(merge(2) == before, "FP16 indexed decode changed after prefill");
    ReleaseCudaIndexedMoeWeights(weights.data());
}

// Check the graph and grouped paths against the original E2M1/E4M3 bytes.
// Sample the beginning, middle and end of each batch, including a route update
// that leaves several experts entirely empty.
template<typename T>
static void CheckS884ResidentShape(fastllm::DataType type, int rows, std::mt19937 &rng,
                                   std::vector<fastllm::Data *> &weights,
                                   const std::vector<OracleWeight> &original, int top = 3, bool fp8 = false) {
    using namespace fastllm;
    const int hidden = weights[2]->dims[1], inter = weights[3]->dims[1], experts = weights.size() / 2 - 1;
    Data x(type, {rows, hidden}), ids(INT32, {rows, top}), scores(FLOAT32, {rows, top});
    for (Data *t : {&x, &ids, &scores}) t->Allocate(false);
    std::vector<T> inputs(rows * hidden);
    std::vector<int> routes(rows * top);
    std::vector<float> mix(rows * top);
    for (auto &value : inputs) value = T(float(int(rng() % 257) - 128) / 127.f);
    const float total = top * (top + 1) * 0.5f;
    for (int i = 0; i < rows * top; ++i) mix[i] = float(i % top + 1) / total;
    memcpy(x.cpuData, inputs.data(), x.GetBytes());
    memcpy(ids.cpuData, routes.data(), ids.GetBytes());
    memcpy(scores.cpuData, mix.data(), scores.GetBytes());
    for (Data *t : {&x, &ids, &scores}) t->ToDevice(CUDA, std::vector<int>{0});
    Data out, work[3];
    auto merge = [&] {
        DoCudaMergeMOE(x, out, ids, scores, work[0], work[1], work[2], weights.data(), nullptr,
                       0.f, MoeGateSwiglu, weights.size());
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < rows * top; ++i)
            routes[i] = pass ? (i % top + 2) : ((i / top + i % top) % experts);
        Check(cudaMemcpy(ids.cudaData, routes.data(), ids.GetBytes(), cudaMemcpyHostToDevice));
        if (exec) Check(cudaGraphLaunch(exec, cudaStreamPerThread));
        else merge();
        Require(out.dataType == type && work[0].dataType == FLOAT16 && work[1].dataType == FLOAT16,
                "S884 activation dtype mismatch");
        std::vector<T> actual(rows * hidden);
        Check(cudaMemcpy(actual.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
        if constexpr (std::is_same_v<T, half>) {
            if (pass == 0 && rows * top > 256) {
                Data shared(FLOAT32, {rows, hidden}), fused, fusedGate, fusedMiddle;
                shared.Allocate(false);
                std::vector<half> expected(rows * hidden), got(expected.size());
                auto *values = reinterpret_cast<float *>(shared.cpuData);
                for (size_t i = 0; i < expected.size(); ++i) {
                    values[i] = (int(i % 1021) - 510) * 0.001337f;
                    expected[i] = __float2half_rn(float(actual[i]) + float(__float2half_rz(values[i])));
                }
                shared.ToDevice(CUDA, std::vector<int>{0});
                qwen4::ResidentExpertPrefill prefill;
                Require(prefill.TryMerge(x, ids, scores, shared, weights, FLOAT32, fused, fusedGate, fusedMiddle),
                        "S884 native-half prefill fusion was skipped");
                Require(fused.dataType == FLOAT16, "S884 fused prefill changed the MoE output dtype");
                Check(cudaMemcpy(got.data(), fused.cudaData, fused.GetBytes(), cudaMemcpyDeviceToHost));
                Require(!memcmp(got.data(), expected.data(), fused.GetBytes()), "S884 fused FP16 shared sum changed rounding");
            }
        }
        double squared = 0., norm = 0.;
        for (int row : std::set<int>{0, rows / 2, rows - 1}) {
            std::vector<double> expected(hidden), activated(inter);
            for (int slot = 0; slot < top; ++slot) {
                const int route = row * top + slot, expert = routes[route];
                const auto &gu = original[2 * expert], &down = original[2 * expert + 1];
                for (int i = 0; i < inter; ++i) {
                    double g = 0., u = 0.;
                    for (int k = 0; k < hidden; ++k) {
                        const float value = Round(float(inputs[row * hidden + k]), FLOAT16);
                        g += value * gu.Get(i, k);
                        u += value * gu.Get(i + inter, k);
                    }
                    const float gate = Round(g, FLOAT16), up = Round(u, FLOAT16);
                    activated[i] = Round(gate / (1.f + std::exp(-gate)) * up, FLOAT16);
                }
                for (int h = 0; h < hidden; ++h) {
                    double value = 0.;
                    for (int i = 0; i < inter; ++i) value += activated[i] * down.Get(h, i);
                    expected[h] += mix[route] * Round(value, FLOAT16);
                }
            }
            for (int h = 0; h < hidden; ++h) {
                const double value = float(T(float(expected[h])));
                const double diff = float(actual[row * hidden + h]) - value;
                squared += diff * diff;
                norm += value * value;
            }
        }
        const double relative = std::sqrt(squared / std::max(norm, 1.e-20));
        printf("SM%d resident dtype=%d rows=%d pass=%d relative_l2=%.6g\n",
               FastllmCudaRuntimeArch(), int(type), rows, pass, relative);
        const double limit = fp8 ? .09 : (type == BFLOAT16 ? .01 : .004);
        Require(relative < limit, "S884 MoE differs from original FP4 weights");
        if (!pass && rows <= 8) {
            Check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            merge();
            Check(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            Check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        }
    }
    if (exec) Check(cudaGraphExecDestroy(exec));
    if (graph) Check(cudaGraphDestroy(graph));
}

#ifndef USE_ROCM
static void CheckTiledResidentPrefill(const std::vector<int> &devices, int inter, int threshold) {
    using namespace fastllm;
    constexpr int hidden = 2048, experts = 256;
    std::mt19937 rng(751);
    std::vector<Data *> weights(2 + 2 * experts);
    std::vector<std::unique_ptr<Data>> storage;
    std::vector<OracleWeight> original;
    for (int i = 0; i < 2 * experts; ++i) {
        const bool down = i % 2;
        OracleWeight w{down ? hidden : 2 * inter, down ? inter : hidden};
        w.packed.resize(size_t(w.rows) * w.cols / 2);
        w.scales.resize(size_t(w.rows) * w.cols / 16);
        for (auto &v : w.packed) v = rng() % 256;
        for (auto &v : w.scales) v = rng() % 127;
        w.globals = down ? std::vector<float>{1.1e-4f} : std::vector<float>{9.264264e-5f, 4.196167e-5f};
        auto data = std::make_unique<Data>(NVFP4_BLOCK_16_E4M3);
        InitNvfp4Checkpoint(*data, w);
        const char *name = down ? "layers.0.mlp.experts.0.down_proj.weight" : "layers.0.mlp.experts.0.gateup_proj.weight";
        Require(FastllmCudaPackSm70Nvfp4Expert(*data, "qwen4_exp", name, devices) &&
                data->dataType == NVFP4_BLOCK_16_S884_E4M3, "Tiled prefill expert packing failed");
        data->ToDevice(CUDA, std::vector<int>{0});
        weights[2 + i] = data.get();
        storage.push_back(std::move(data));
        original.push_back(std::move(w));
    }
    // Exercise the dispatch boundary and partial tiles. The second pass routes
    // every token to the same eight experts and leaves all others empty.
    for (int rows : {threshold - 1, threshold, threshold + 33})
        CheckS884ResidentShape<half>(FLOAT16, rows, rng, weights, original, 8);
#if CUDART_VERSION >= 12000 && !defined(CUDA_NO_TENSOR_CORE)
    if (inter == 512) {
        cuda::nvfp4_tma_moe::PrefillModeScope precision(Nvfp4PrefillMode::W4A8);
        Require(!cuda::nvfp4_tma_moe::IsOptInW4A4Active(), "W4A8 also enabled W4A4");
        CheckS884ResidentShape<half>(FLOAT16, 2047, rng, weights, original, 8);
        CheckS884ResidentShape<half>(FLOAT16, 2081, rng, weights, original, 8, true);
    }
#endif
    ReleaseCudaIndexedMoeWeights(weights.data());
}
#endif

static void CheckSm70ResidentExperts() {
    using namespace fastllm;
    std::mt19937 rng(241);
    std::vector<Data *> weights(2 + 2 * 8);
    std::vector<OracleWeight> original;
    auto storage = MakeExpertWeights(256, 128, rng, weights, nullptr, &original, true);
    for (int rows : {128, 1, 4, 9, 33}) {
        CheckS884ResidentShape<half>(FLOAT16, rows, rng, weights, original);
        CheckS884ResidentShape<float>(FLOAT32, rows, rng, weights, original);
    }
    for (int rows : {1, 33})
        CheckS884ResidentShape<__nv_bfloat16>(BFLOAT16, rows, rng, weights, original);
    ReleaseCudaIndexedMoeWeights(weights.data());
}

static void RunShape(int hidden, int inter, const std::vector<int>& batches, int topk = 3,
                     bool checkDirect = true, std::initializer_list<fastllm::DataType> types =
                         {fastllm::BFLOAT16, fastllm::FLOAT16}) {
    constexpr int experts = 8;
    using fastllm::Data; using fastllm::DataType; using fastllm::DataDevice;
    std::mt19937 rng(941);
    std::vector<Data*> weights(2 * (experts + 1), nullptr), referenceWeights(weights.size(),nullptr);
    std::vector<OracleWeight> original;
    auto storage = MakeExpertWeights(hidden, inter, rng, referenceWeights, &weights, &original);
#ifndef USE_ROCM
    if (hidden <= 256) CheckFloatDecode(weights, original, topk);
#endif
    for (auto type : types) {
        for (int batch : batches) {
            std::vector<float> inputValues(size_t(batch)*hidden), routeScores(size_t(batch)*topk);
            std::vector<int32_t> indices(size_t(batch)*topk);
            for (auto& v : inputValues) v = Round((int(rng()%1001)-500)/1000.f,type);
            for (int row=0;row<batch;++row) for (int slot=0;slot<topk;++slot) {
                indices[row*topk+slot]=(row+slot*3)%experts;
                routeScores[row*topk+slot]=(slot+1)/6.f;
            }
            Data input(type,{batch,hidden});input.Allocate(false);
            for (size_t i=0;i<inputValues.size();++i) {
                if (type==DataType::BFLOAT16) reinterpret_cast<__nv_bfloat16*>(input.cpuData)[i]=__float2bfloat16_rn(inputValues[i]);
                else reinterpret_cast<half*>(input.cpuData)[i]=__float2half_rn(inputValues[i]);
            }
            input.ToDevice(DataDevice::CUDA,std::vector<int>{0});
            // The native fallback uses ordinary expert linears, so
            // validate GEMV and dequantized GEMM independently of fused MoE.
            auto linear = type == DataType::BFLOAT16 ?
                FastllmCudaBFloat16MatMulNVFP4Block16 : FastllmCudaHalfMatMulFloatNVFP4Block16;
            Data linearCompact(type,{batch,inter*2}), linearExpanded(type,{batch,inter*2});
            linearCompact.Allocate(false);linearExpanded.Allocate(false);
            linearCompact.ToDevice(DataDevice::CUDA,std::vector<int>{0});
            linearExpanded.ToDevice(DataDevice::CUDA,std::vector<int>{0});
            Require(linear(input,*weights[4],*fastllm::GetEmptyData(),linearCompact,batch,hidden,inter*2),
                    "compact expert linear failed");
            Require(linear(input,*referenceWeights[4],*fastllm::GetEmptyData(),linearExpanded,batch,hidden,inter*2),
                    "expanded expert linear failed");
            Check(cudaDeviceSynchronize());
            linearCompact.ToDevice(DataDevice::CPU);linearExpanded.ToDevice(DataDevice::CPU);
            size_t mismatches=0;
            for(size_t i=0;i<linearCompact.GetBytes()/2;++i)
                mismatches += reinterpret_cast<uint16_t*>(linearCompact.cpuData)[i] !=
                              reinterpret_cast<uint16_t*>(linearExpanded.cpuData)[i];
            printf("linear dtype=%d hidden=%d inter=%d batch=%d mismatches=%zu\n",
                   int(type),hidden,inter,batch,mismatches);fflush(stdout);
            if (mismatches && type == DataType::FLOAT16 && (batch == 2 || batch == 3) &&
                FastllmCudaRuntimeArch() == 60) {
                // The compact 2/3-row kernel sums within each warp first. The
                // canonical layout folds the two warps first. Bound differing
                // roundings by the adjacent FP16 values of the FP64 dot.
                const auto &weight = original[2];
                const auto *compact = reinterpret_cast<const half *>(linearCompact.cpuData);
                const auto *expanded = reinterpret_cast<const half *>(linearExpanded.cpuData);
                for (int i = 0; i < batch * weight.rows; ++i) {
                    if (__half2float(compact[i]) == __half2float(expanded[i])) continue;
                    double sum = 0;
                    for (int col = 0; col < hidden; ++col)
                        sum += inputValues[(i / weight.rows) * hidden + col] * weight.Get(i % weight.rows, col);
                    const float low = __half2float(__float2half_rd(float(sum)));
                    const float high = __half2float(__float2half_ru(float(sum)));
                    for (half v : {compact[i], expanded[i]})
                        Require(__half2float(v) >= low && __half2float(v) <= high,
                                "Pascal small expert GEMV exceeds FP64 rounding interval");
                }
            } else {
                Require(mismatches==0,"compact expert linear differs bitwise from FP32-scale layout");
            }
            int32_t* deviceIndices=nullptr;float* deviceScores=nullptr;
            Check(cudaMalloc(&deviceIndices,indices.size()*sizeof(int32_t)));
            Check(cudaMalloc(&deviceScores,routeScores.size()*sizeof(float)));
            Check(cudaMemcpy(deviceIndices,indices.data(),indices.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
            Check(cudaMemcpy(deviceScores,routeScores.data(),routeScores.size()*sizeof(float),cudaMemcpyHostToDevice));
            Data gate,activation,output,referenceGate,referencePart,referenceOutput;
            bool ok=RunNative(input,gate,activation,output,weights,indices,routeScores,
                deviceIndices,deviceScores,batch,topk,hidden,inter);
            Require(ok,"compact native CUDA dispatch failed");Check(cudaDeviceSynchronize());
            Require(output.dataType==type,"output dtype changed");
            Require(RunNative(input,referenceGate,referencePart,referenceOutput,referenceWeights,
                indices,routeScores,deviceIndices,deviceScores,batch,topk,hidden,inter),"FP32-scale reference dispatch failed");
            Check(cudaDeviceSynchronize());output.ToDevice(DataDevice::CPU);referenceOutput.ToDevice(DataDevice::CPU);
            Require(output.GetBytes()==referenceOutput.GetBytes() &&
                memcmp(output.cpuData,referenceOutput.cpuData,output.GetBytes())==0,
                "compact output differs bitwise from native FP32-scale layout");
            if (type == DataType::FLOAT16 && FastllmCudaRuntimeArch() == 60 && batch <= 4) {
                // HC dispatches through the regular operator with FP32 tensors on both sides.
                using namespace fastllm;
                Data x(FLOAT32, {batch, hidden}, inputValues), y(FLOAT32, x.dims), scratch[3], curInput, curOutput;
                x.ToDevice(CUDA, std::vector<int>{0});
                y.ToDevice(CUDA, std::vector<int>{0}, false);
                Data ids(INT32, {batch, topk}, CUDA, deviceIndices);
                Data scores(FLOAT32, {batch, topk}, CUDA, deviceScores);
                std::vector<Data *> biases(referenceWeights.size(), nullptr);
                MergeMOE(x, ids, scores, referenceWeights, biases, scratch[0], scratch[1], scratch[2],
                         curInput, curOutput, 0.f, y, 0, MoeActivationPrecision::AllowQuantized);
                Require(y.dataDevice == CUDA, "Pascal FP32 HC fell back to the host");
                y.ToDevice(CPU);
                for (size_t i = 0; i < inputValues.size(); ++i)
                    Require(reinterpret_cast<float *>(y.cpuData)[i] == __half2float(reinterpret_cast<half *>(referenceOutput.cpuData)[i]),
                            "Pascal FP32 HC result differs from the FP16 experts");
                printf("PASS Pascal FP32 HC with FP16 experts, batch=%d\n", batch);
            }
            if (batch == 1 && checkDirect) {
                auto runDirect = type == DataType::BFLOAT16 ? FastllmCudaBFloat16MergeMOENVFP4Batch1
                                                           : FastllmCudaHalfMergeMOENVFP4Batch1;
                for (auto *table : {&weights, &referenceWeights}) {
                    std::vector<Data *> gates(topk), downs(topk);
                    for (int slot = 0; slot < topk; ++slot) {
                        gates[slot] = (*table)[2 + indices[slot] * 2];
                        downs[slot] = (*table)[3 + indices[slot] * 2];
                    }
                    Data directGate, directOutput;
                    Require(runDirect(input, directGate, directOutput, gates.data(), downs.data(),
                                      routeScores.data(), false, topk, hidden, inter),
                            "direct native CUDA dispatch failed");
                    directOutput.ToDevice(DataDevice::CPU);
                    Require(directOutput.GetBytes() == output.GetBytes() &&
                            std::memcmp(directOutput.cpuData, output.cpuData, output.GetBytes()) == 0,
                            "direct and indexed NVFP4 dispatch differ");
                }
            }
            std::vector<double> expected(size_t(batch)*hidden), acts(inter);
            for (int row=0;row<batch;++row) for(int slot=0;slot<topk;++slot) {
                int expert=indices[row*topk+slot];const auto& g=original[expert*2];const auto& d=original[expert*2+1];
                for(int col=0;col<inter;++col) {
                    double gv=0,uv=0;
                    for(int k=0;k<hidden;++k) {
                        double x=Round(inputValues[size_t(row)*hidden+k],type);
                        gv+=x*g.Get(col,k);uv+=x*g.Get(col+inter,k);
                    }
                    float gr=Round(float(gv),type),ur=Round(float(uv),type);
                    acts[col]=Round(gr/(1.f+std::exp(-gr))*ur,type);
                }
                for(int col=0;col<hidden;++col) {
                    double sum=0;
                    for(int k=0;k<inter;++k)sum+=acts[k]*d.Get(col,k);
                    float value=Round(float(sum),type)*routeScores[row*topk+slot];
                    if(batch>64)value=Round(value,type);
                    auto& total=expected[size_t(row)*hidden+col];
                    total=float(total)+value;
                }
            }
            double error=0,energy=0,maxError=0,peak=0;
            for(size_t i=0;i<expected.size();++i) {
                double actual=type==DataType::BFLOAT16 ? __bfloat162float(reinterpret_cast<__nv_bfloat16*>(output.cpuData)[i])
                    : __half2float(reinterpret_cast<half*>(output.cpuData)[i]);
                Require(std::isfinite(actual),"nonfinite compact output");
                expected[i]=Round(float(expected[i]),type);
                double diff=actual-expected[i];error+=diff*diff;energy+=expected[i]*expected[i];
                maxError=std::max(maxError,std::abs(diff));peak=std::max(peak,std::abs(expected[i]));
            }
            double relative=std::sqrt(error/std::max(energy,1e-30));
            printf("{\"dtype\":%d,\"hidden\":%d,\"inter\":%d,\"batch\":%d,\"relative_rmse\":%.9g,\"max_abs\":%.9g,\"reference_peak\":%.9g,\"native_bitwise_equal\":true}\n",int(type),hidden,inter,batch,relative,maxError,peak);fflush(stdout);
            Require(relative<(type==DataType::BFLOAT16 ? .02 : .004),"compact result differs from independent FP64 oracle");
            Require(maxError<(type==DataType::BFLOAT16 ? .03 : .006)*peak+1e-6,"compact maximum error exceeds dtype tolerance");
            Check(cudaFree(deviceIndices));Check(cudaFree(deviceScores));
        }
    }
}
// Dot products which cancel exactly before the tensor-scale multiply can acquire
// a residual if each scaled weight is first rounded to BF16.
static void CheckLateScalePrefill(int columns, bool fragmented) {
    using namespace fastllm;
    constexpr int tokens = 33, outputs = 17;
    Data weight(NVFP4_BLOCK_16_E4M3_PACKED, {outputs, columns});
    Data input(BFLOAT16, {tokens, columns}), output(BFLOAT16, {tokens, outputs});
    weight.Allocate(true);
    input.Allocate(true);
    output.Allocate(false);
    const size_t pitch = weight.GetBytes() / outputs;
    const auto scaleForRow = [fragmented](int row) {
        return (fragmented ? row % 2 == 0 : row < 7) ? .037f : .071f;
    };
    for (int row = 0; row < outputs; ++row) {
        auto *packed = weight.cpuData + size_t(row) * pitch;
        const float global = scaleForRow(row);
        std::memcpy(packed, &global, sizeof(global));
        packed[4] = 0x32;    // First pair of weights: 1 and 1.5.
        packed[4 + 8] = 0x38; // First block scale: 1 in E4M3.
    }
    auto *x = reinterpret_cast<__nv_bfloat16 *>(input.cpuData);
    for (int t = 0; t < tokens; ++t) {
        x[t * columns] = __float2bfloat16_rn(t % 2 ? .5f : 1.5f);
        x[t * columns + 1] = __float2bfloat16_rn(-1.f);
    }
    FastllmNvfp4PrefillPlan plan;
    FastllmCudaPlanNvfp4Prefill(plan, weight);
    Require(fragmented ? plan.empty() : plan.at(&weight).size() == 2, "incorrect NVFP4 scale runs");
    weight.ToDevice(CUDA, std::vector<int>{0});
    input.ToDevice(CUDA, std::vector<int>{0});
    output.ToDevice(CUDA, std::vector<int>{0});
    FastllmCudaNvfp4Scope scope(plan);
    Require(FastllmCudaBFloat16MatMulNVFP4Block16(input, weight, *GetEmptyData(),
            output, tokens, columns, outputs), "late-scale compact GEMM failed");
    Check(cudaDeviceSynchronize());
    output.ToDevice(CPU);
    const auto *y = reinterpret_cast<const __nv_bfloat16 *>(output.cpuData);
    for (int t = 0; t < tokens; ++t) {
        for (int row = 0; row < outputs; ++row) {
            const float global = scaleForRow(row);
            const float expected = Round(t % 2 ? -global : 0.f, BFLOAT16);
            Require(__bfloat162float(y[t * outputs + row]) == expected,
                    "compact GEMM rounded the tensor scale before the dot product");
        }
    }
}

// Exercise the 8-, 4-, 2- and 1-row tiles in one decode call. Nonuniform
// scales and bias expose incorrect addressing on either output axis.
static void CheckCompactDecodeTiles(int columns) {
    using namespace fastllm;
    constexpr int rows = 15, channels = 4096;
    Data weight(NVFP4_BLOCK_16_E4M3_PACKED, {channels, columns});
    Data input(BFLOAT16, {rows, columns}), bias(FLOAT32, {channels});
    Data output(BFLOAT16, {rows, channels}), reference(BFLOAT16, {rows, channels});
    weight.Allocate(false);
    input.Allocate(false);
    bias.Allocate(false);
    std::mt19937 random(57);
    const size_t pitch = weight.GetBytes() / channels;
    for (int c = 0; c < channels; ++c) {
        auto *packed = weight.cpuData + size_t(c) * pitch;
        float global = (1 + c % 3) / 4096.f;
        std::memcpy(packed, &global, sizeof(global));
        for (size_t j = sizeof(global); j < pitch; ++j) packed[j] = uint8_t(random());
        reinterpret_cast<float*>(bias.cpuData)[c] = (c % 51 - 25) / 128.f;
    }
    for (int i = 0; i < rows * columns; ++i)
        reinterpret_cast<__nv_bfloat16*>(input.cpuData)[i] = __float2bfloat16_rn((int(random() % 16384) - 8192) / 4096.f);
    for (Data *data : {&weight, &input, &bias}) data->ToDevice(CUDA, std::vector<int>{0});
    for (Data *data : {&output, &reference}) {
        data->ToDevice(CUDA, {0}, false);
        data->Allocate(false);
    }
    FastllmNvfp4PrefillPlan plan;
    FastllmCudaNvfp4Scope decode(plan, true);
    Require(FastllmCudaBFloat16MatMulNVFP4Block16(input, weight, bias, output, rows, columns, channels),
            "compact batch projection failed");
    for (int r = 0; r < rows; ++r) {
        Data x, y;
        x.FakeFrom(input, size_t(r) * columns * input.unitSize);
        x.Resize({1, columns});
        y.FakeFrom(reference, size_t(r) * channels * reference.unitSize);
        y.Resize({1, channels});
        Require(FastllmCudaBFloat16MatMulNVFP4Block16(x, weight, bias, y, 1, columns, channels),
                "compact single-row projection failed");
    }
    Check(cudaDeviceSynchronize());
    output.ToDevice(CPU);
    reference.ToDevice(CPU);
    Require(std::memcmp(output.cpuData, reference.cpuData, output.GetBytes()) == 0,
            "compact decode tiles differ from single rows");
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// A one-hot input selects an exact signed FP4 weight. Check real Marlin
// launches against that independent oracle on both sides of a fused scale
// boundary, the full group permutation and a short final M tile.
static void CheckCompactMarlin(int inner) {
    using namespace fastllm;
    constexpr int rows = 11, columns = 4096;
    Data weight(NVFP4_BLOCK_16_E4M3_PACKED, {columns, inner});
    Data input(BFLOAT16, {rows, inner}), output(BFLOAT16, {rows, columns});
    weight.Allocate(false);
    input.Allocate(false);
    std::memset(input.cpuData, 0, input.GetBytes());
    std::vector<float> expected(rows * columns);
    std::mt19937 rng(120);
    auto *x = reinterpret_cast<__nv_bfloat16 *>(input.cpuData);
    for (int r = 0; r < rows; ++r) x[r * inner + (r * 1319 % inner)] = __float2bfloat16_rn(1);
    for (int c = 0; c < columns; ++c) {
        const float global = c < columns / 2 ? 0.0031f : 0.0073f;
        auto *p = weight.cpuData + size_t(c) * (4 + inner / 16 * 9);
        std::memcpy(p, &global, sizeof(global));
        for (int g = 0; g < inner / 16; ++g) {
            for (int i = 0; i < 8; ++i) p[4 + 9*g + i] = uint8_t(rng());
            p[4 + 9*g + 8] = (c + g) % 17 ? 8 + rng() % 119 : 0;
        }
        for (int r = 0; r < rows; ++r) {
            int i = r * 1319 % inner;
            const auto *group = p + 4 + (i / 16) * 9;
            int nibble = group[i % 16 / 2] >> (4 * (i % 2)) & 15;
            expected[r * columns + c] = Round(Fp4(nibble) * Fp8(group[8]) * global, BFLOAT16);
        }
    }
    FastllmNvfp4PrefillPlan plan;
    FastllmCudaPlanNvfp4Prefill(plan, weight);
    for (Data *t : {&weight, &input}) t->ToDevice(CUDA, std::vector<int>{0});
    output.ToDevice(CUDA, {0}, false);
    output.Allocate(false);
    auto cache = FastllmCreateCompactMarlinCache();
    for (int m : {1, rows}) {
        Require(FastllmCudaCompactMarlinLinear(*cache, plan, weight, input.cudaData, output.cudaData,
                m, columns, inner), "eligible compact Marlin weights rejected");
        std::vector<__nv_bfloat16> values(m * columns);
        Check(cudaMemcpy(values.data(), output.cudaData, values.size() * sizeof(values[0]), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < values.size(); ++i)
            Require(__bfloat162float(values[i]) == expected[i], "Marlin differs from compact FP4 oracle");
    }
}
#endif

int main(int argc,char**argv) {
    try {
        Require(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--quick") == 0),
                "usage: cuda_nvfp4_compact_moe_test [--quick]");
        int devices=0;auto status=cudaGetDeviceCount(&devices);
        if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || !devices)return 77;
        Check(status);cudaDeviceProp properties;Check(cudaGetDeviceProperties(&properties,0));
        if (properties.major == 6 && properties.minor == 0) {
            FastllmCudaSetDevice(0);
            RunShape(2048, 512, argc > 1 ? std::vector<int>{1, 3} : std::vector<int>{1, 2, 3, 4, 17, 32},
                     8, false, {fastllm::FLOAT16});
            return 0;
        }
        if (properties.major == 7 && properties.minor == 0) {
            FastllmCudaSetDevice(0);
#ifndef USE_ROCM
            if (devices >= 2) {
                cudaDeviceProp peer;
                Check(cudaGetDeviceProperties(&peer, 1));
                if (peer.major == 7 && peer.minor == 0) CheckSm70TpShards();
            }
#endif
            CheckSm70Fp32Graph();
            CheckSm70Fp16PrefillThenDecode();
            CheckSm70ResidentExperts();
            puts("SM70 NVFP4 FP32 graph replay and FP16 prefill/decode passed");
            return 0;
        }
#ifndef USE_ROCM
        if (properties.major == 7 && properties.minor == 5 && devices >= 2) {
            for (int device : {0, 1}) {
                FastllmCudaSetDevice(device);
                if (FastllmCudaRuntimeArch() != 75 || !fastllm::qwen4::DecodeFusion::Current().hasLocalKernels()) return 77;
            }
            FastllmCudaSetDevice(0);
            CheckTiledResidentPrefill({0, 1}, 256, 256);
            return 0;
        }
        if (properties.major == 8 && properties.minor == 9 && argc == 1) {
            FastllmCudaSetDevice(0);
            if (fastllm::qwen4::DecodeFusion::Current().hasLocalKernels())
                CheckTiledResidentPrefill({0}, 512, 1024);
        }
#endif
        if(properties.major<8)return 77; // BF16 support is required.
        FastllmCudaSetDevice(0);
        if (properties.major == 12 && properties.minor == 0) {
            for (int columns : {4096, 12288}) {
                CheckCompactDecodeTiles(columns);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                CheckCompactMarlin(columns);
#endif
            }
        }
        for (int columns : {64, 80}) {
            CheckLateScalePrefill(columns, false);
            CheckLateScalePrefill(columns, true);
        }
        RunShape(128,128,argc>1 ? std::vector<int>{1,65} : std::vector<int>{1,9,32,65,200});
        if(argc==1) {
            RunShape(256,256,{1,17,96});
            RunShape(4096,2048,{1});
            // The direct kernel can fuse score multiplication with accumulation;
            // indexed kernels round the product first. Keep the existing direct
            // checks and verify top-8 against indexed FP32 scales and FP64 instead.
            RunShape(4096,2048,{1},8,false);
        }
        puts("compact NVFP4 native bitwise and FP64-oracle regression passed");return 0;
    } catch(const std::exception& e) {fprintf(stderr,"FAILED: %s\n",e.what());return 1;}
}
