// Standalone regression for BF16 row-packed NVFP4 grouped Marlin.
// Exercises independent gate/up globals, sparse routing, all three tile sizes,
// CUDA Graph replay, rejected layouts and cache retirement/address reuse.
#include "fastllm.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "utils/kernel_registry.h"
#include <algorithm>
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace fastllm;
static void Check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
static void Cuda(cudaError_t error) { Check(error == cudaSuccess, cudaGetErrorString(error)); }
static float Round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static float Code(int c) { static const float v[] = {0,.5,1,1.5,2,3,4,6}; return v[c & 7] * (c & 8 ? -1 : 1); }
static unsigned Mix(unsigned x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16); }
static void Move(Data &d) { d.ToDevice(DataDevice::CUDA, std::vector<int>{0}); }
struct Fixture {
    int hidden, intermediate, experts;
    std::vector<std::unique_ptr<Data>> owned;
    std::vector<Data *> weights;
    std::vector<std::vector<float>> decoded;
    Fixture(int seed, bool invalid = false, bool planar = false,
            int hidden = 256, int intermediate = 128, int experts = 16,
            bool directMemory = true, bool variedScales = false, bool slab = false)
        : hidden(hidden), intermediate(intermediate), experts(experts), weights(2 + experts * 2, nullptr) {
        const int H=hidden,I=intermediate,E=experts;
        for (int e = 0; e < E; ++e) for (int matrix = 0; matrix < 2; ++matrix) {
            int n = matrix ? H : 2 * I, k = matrix ? I : H, stride = 4 + k / 16 * 9;
            auto d = std::make_unique<Data>(planar ? DataType::NVFP4_BLOCK_16_E4M3 : DataType::NVFP4_BLOCK_16_E4M3_PACKED);
            d->blockK = 1; d->blockM = 16; d->directMemory = directMemory;
            if (slab) {
                d->isModelWeight = true;
                d->tpLinearType = matrix ? TP_LINEAR_COLUMN : TP_LINEAR_ROW;
                d->name = "test.mlp.experts." + std::to_string(e);
            }
            d->Resize({n, k}); d->Allocate(false);
            auto *bytes = reinterpret_cast<unsigned char *>(d->cpuData);
            std::vector<float> full(n * k);
            for (int r = 0; r < n; ++r) {
                float global = matrix ? .015625f : (r < I ? .03125f : .046875f);
                global *= 1.f + float(e % 3) * .25f;
                if (planar) {
                    if (r == 0 || (!matrix && r == I)) d->scales.push_back(global);
                } else std::memcpy(bytes + r * stride, &global, 4);
                for (int g = 0; g < k / 16; ++g) {
                    // Exercise unequal group scales as well as the uniform-scale fixtures.
                    int exponent = variedScales
                        ? int(Mix(r * (k / 16) + g + e * 719) % 7) - 3 : 0;
                    float groupScale = std::ldexp(1.0f, exponent);
                    // E4M3: biased exponent 7 and zero mantissa encode 1.0.
                    bytes[planar ? n * k / 2 + r * (k / 16) + g : r * stride + 12 + g * 9] =
                        (invalid && r == 0 && g == 0) ? 1 : 56 + exponent * 8;
                    for (int j = 0; j < 8; ++j) {
                        int c0 = Mix(r * k + g * 16 + j * 2 + e * n * k + seed * 719) % 16;
                        int c1 = Mix(r * k + g * 16 + j * 2 + 1 + e * n * k + seed * 719) % 16;
                        bytes[planar ? r * (k / 2) + g * 8 + j : r * stride + 4 + g * 9 + j] = c0 | (c1 << 4);
                        full[r * k + g * 16 + j * 2] = global * groupScale * Code(c0);
                        full[r * k + g * 16 + j * 2 + 1] = global * groupScale * Code(c1);
                    }
                }
            }
            Move(*d); weights[2 + e * 2 + matrix] = d.get(); owned.push_back(std::move(d)); decoded.push_back(std::move(full));
        }
    }
};
static void Run(Fixture &f, int m, int topk, float limit = 0.0f,
                float amplitude = .15f, bool expectMarlin = true, bool spreadRoutes = false, bool w4a8 = false,
                std::vector<uint16_t> *firstRow = nullptr, int referenceStride = 1) {
    const int H=f.hidden,I=f.intermediate,E=f.experts;
    bool bf16 = f.weights[2]->dataType == DataType::NVFP4_BLOCK_16_E4M3_PACKED;
    DataType dtype = bf16 ? DataType::BFLOAT16 : DataType::FLOAT16;
    Data x(dtype, {m,H}), y(dtype, {m,H}), a(dtype), b(dtype), c(dtype);
    Data ids(DataType::INT32, {m,topk}), scores(DataType::FLOAT32, {m,topk});
    x.Allocate(false); ids.Allocate(false); scores.Allocate(false);
    std::vector<float> xf(m * H), sf(m * topk); std::vector<int> ix(m * topk);
    for (int i = 0; i < m * H; ++i) {
        float value = amplitude * std::sin(i * .137f);
        xf[i] = bf16 ? Round(value) : __half2float(__float2half_rn(value));
        if (bf16) ((__nv_bfloat16 *)x.cpuData)[i] = __float2bfloat16_rn(xf[i]);
        else ((half *)x.cpuData)[i] = __float2half_rn(xf[i]);
    }
    for (int i = 0; i < m * topk; ++i) {
        ix[i] = spreadRoutes
            ? (Mix(i / topk + 319) % E + (i % topk) * 31) % E
            : (i / topk % 5 + (i % topk) * 3) % E; // include unused experts
        sf[i] = 1.f / topk + (i % topk) * .013f;
        ((int *)ids.cpuData)[i] = ix[i]; ((float *)scores.cpuData)[i] = sf[i];
    }
    Move(x); Move(ids); Move(scores);
    for (Data *d : {&y,&a,&b,&c}) {
        d->dataDevice = DataDevice::CUDA; d->dataDeviceIds = {0};
    }
    auto call = [&]() {
        if (limit > 0.0f || w4a8) {
            // Exercise the model-facing operator, including limit forwarding
            // and bypass of fast paths that implement only ordinary SwiGLU.
            Move(ids); Move(scores);
            CudaMergeMOE op;
            ((BaseOperator*)&op)->Run("MergeMOE", {{"input",&x},{"output",&y},{"index",&ids},{"score",&scores},
                {"w1",&a},{"w2",&b},{"w3",&c},{"weights",(Data*)f.weights.data()},{"biass",nullptr}},
                {{"sharedScale",0.0f},{"swigluLimit",limit}},
                {{"weights___batch",(int)f.weights.size()},{"gateType",(int)MoeGateSwiglu},
                 {"allowQuantizedExpertActivations", w4a8}});
        } else {
            Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x,a,b,y,f.weights.data(),f.weights.size(),
                (int32_t *)ids.cudaData,(float *)scores.cudaData,m,topk), "Marlin rejected supported input");
        }
    };
    call(); Cuda(cudaDeviceSynchronize());
    for (auto &w : f.owned) Check(expectMarlin ? w->cudaData == nullptr : w->cudaData != nullptr, "unexpected source weight residency");
    std::vector<uint16_t> actual(m * H), replay(m * H);
    auto asFloat = [bf16](uint16_t bits) {
        if (bf16) { __nv_bfloat16 v; std::memcpy(&v,&bits,2); return __bfloat162float(v); }
        half v; std::memcpy(&v,&bits,2); return __half2float(v);
    };
    Cuda(cudaMemcpy(actual.data(),y.cudaData,actual.size()*2,cudaMemcpyDeviceToHost));
    if (firstRow) {
        if (firstRow->empty()) {
            firstRow->assign(actual.begin(), actual.begin() + H);
        } else {
            Check(std::equal(firstRow->begin(), firstRow->end(), actual.begin()),
                  "other routed rows changed the first MoE result");
        }
    }
    if (w4a8) {
        // The same planar weights must retain Marlin arithmetic for ordinary callers.
        Data reference(dtype, {m,H});
        reference.dataDevice = CUDA;
        reference.dataDeviceIds = {0};
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x, a, b, reference, f.weights.data(),
            f.weights.size(), static_cast<int32_t *>(ids.cudaData), static_cast<float *>(scores.cudaData),
            m, topk), "default NVFP4 dispatch declined");
        Cuda(cudaMemcpy(replay.data(), reference.cudaData, reference.GetBytes(), cudaMemcpyDeviceToHost));
        Check(actual != replay, "explicit W4A8 did not select a distinct activation path");
    }
    double err = 0, norm = 0;
    size_t gateClipped=0, upHighClipped=0, upLowClipped=0;
    for (int r = 0; r < m; r += referenceStride) {
        std::vector<double> ref(H,0);
        for (int t = 0; t < topk; ++t) {
            int e = ix[r * topk + t]; auto &g = f.decoded[e * 2]; auto &d = f.decoded[e * 2 + 1];
            std::vector<double> act(I);
            for (int n = 0; n < I; ++n) {
                double gate = 0, up = 0;
                for (int k = 0; k < H; ++k) { gate += double(xf[r * H + k]) * g[n * H + k]; up += double(xf[r * H + k]) * g[(I + n) * H + k]; }
                if (limit > 0.0f) {
                    gateClipped += gate > limit; upHighClipped += up > limit; upLowClipped += up < -limit;
                    gate = std::min(gate, double(limit));
                    up = std::max(-double(limit), std::min(up, double(limit)));
                }
                act[n] = gate / (1 + std::exp(-gate)) * up;
            }
            for (int n = 0; n < H; ++n) { double sum = 0; for (int k = 0; k < I; ++k) sum += act[k] * d[n * I + k]; ref[n] += sum * sf[r * topk + t]; }
        }
        for (int n = 0; n < H; ++n) { double v = asFloat(actual[r * H + n]); Check(std::isfinite(v), "nonfinite output"); err += (v-ref[n])*(v-ref[n]); norm += ref[n]*ref[n]; }
    }
    double nrmse = std::sqrt(err/norm);
    Check(nrmse < (w4a8 ? .05 : .01), w4a8 ? "W4A8 exceeds 5% vs unquantized FP64"
                                          : "FP64 reference NRMSE exceeds 1 percent");
    if (limit > 0.0f) Check(gateClipped && upHighClipped && upLowClipped, "fixture did not exercise all clamp branches");
    const char *mode = w4a8 ? "w4a8" : (!expectMarlin ? "native" :
        (cuda::nvfp4_tma_moe::IsOptInW4A4Active() ? "tma-w4a16" : "marlin"));
    std::printf("mode=%s dtype=%s m=%d topk=%d limit=%g FP64_nrmse=%.8g clipped=%zu/%zu/%zu\n",
        mode,bf16 ? "bf16" : "fp16",m,topk,limit,nrmse,gateClipped,upHighClipped,upLowClipped);
    std::fflush(stdout);
    if (!expectMarlin) return; // Native fallback synchronizes routing on CPU.
    cudaGraph_t graph; cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal)); call();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph)); Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    std::vector<uint16_t> changedInput(spreadRoutes ? m * H : 0);
    for (int i = 0; i < 3; ++i) {
        if (spreadRoutes) {
            // Replay captured metadata/GEMMs with new routes, scores and input.
            for (auto &expert : ix) expert = (expert + 3) % E;
            for (auto &score : sf) score *= .875f;
            for (int j = 0; j < m * H; ++j) {
                const float value = -xf[j] * .9375f;
                if (bf16) {
                    const auto bits = __float2bfloat16_rn(value);
                    std::memcpy(&changedInput[j], &bits, sizeof(bits));
                } else {
                    changedInput[j] = __half_as_ushort(__float2half_rn(value));
                }
                xf[j] = asFloat(changedInput[j]);
            }
            Cuda(cudaMemcpyAsync(x.cudaData,changedInput.data(),m*H*2,cudaMemcpyHostToDevice,cudaStreamPerThread));
            Cuda(cudaMemcpyAsync(ids.cudaData,ix.data(),ix.size()*4,cudaMemcpyHostToDevice,cudaStreamPerThread));
            Cuda(cudaMemcpyAsync(scores.cudaData,sf.data(),sf.size()*4,cudaMemcpyHostToDevice,cudaStreamPerThread));
            call(); Cuda(cudaStreamSynchronize(cudaStreamPerThread));
            Cuda(cudaMemcpy(actual.data(),y.cudaData,actual.size()*2,cudaMemcpyDeviceToHost));
        }
        Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Cuda(cudaMemcpy(replay.data(),y.cudaData,replay.size()*2,cudaMemcpyDeviceToHost));
        Check(std::memcmp(actual.data(),replay.data(),actual.size()*2)==0,"graph result changed");
    }
    Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph));
    std::printf("dtype=%s m=%d topk=%d FP64_nrmse=%.8g graph=bitwise_equal\n",bf16 ? "bf16" : "fp16",m,topk,nrmse);
}

static void CheckActivation() {
    const float gates[] = {20,10,9,-20,-10,0,1,1};
    const float ups[] = {20,-20,9,20,-20,10,10,-10};
    for (auto dtype : {DataType::BFLOAT16,DataType::FLOAT16,DataType::FLOAT32}) {
        Data x(dtype,{1,16}), y;
        x.Allocate(false);
        for (int i=0;i<16;++i) {
            float value = i<8 ? gates[i] : ups[i-8];
            if (dtype==DataType::BFLOAT16) ((__nv_bfloat16*)x.cpuData)[i]=__float2bfloat16_rn(value);
            else if(dtype==DataType::FLOAT16) ((half*)x.cpuData)[i]=__float2half_rn(value);
            else ((float*)x.cpuData)[i]=value;
        }
        Move(x);
        for (float limit : {0.0f,10.0f}) {
            Check(FastllmCudaSwigluClamped(x,limit,y),"clamped activation rejected");
            Cuda(cudaDeviceSynchronize());
            Check(y.dataType==dtype,"activation changed dtype");
            std::vector<unsigned char> raw(y.GetBytes());
            Cuda(cudaMemcpy(raw.data(),y.cudaData,raw.size(),cudaMemcpyDeviceToHost));
            for (int i=0;i<8;++i) {
                double g=gates[i],u=ups[i];
                if(limit>0) {g=std::min(g,double(limit));u=std::max(-double(limit),std::min(u,double(limit)));}
                double ref=(g/(1+std::exp(-g)))*u;
                if(dtype==DataType::BFLOAT16) ref=Round(ref);
                else if(dtype==DataType::FLOAT16) ref=__half2float(__float2half_rn(ref));
                float actual=dtype==DataType::FLOAT32 ? ((float*)raw.data())[i] :
                    dtype==DataType::BFLOAT16 ? __bfloat162float(((__nv_bfloat16*)raw.data())[i]) :
                    __half2float(((half*)raw.data())[i]);
                Check(std::abs(actual-ref)<=std::max(1e-8,std::abs(ref)*2e-6),"activation clamp boundary mismatch");
            }
        }
    }
    std::puts("Activation boundary/dtype PASS");
}

static void CheckGroupedRows(Fixture &f, int rows, int topk, bool foreignScratch = false, bool duplicateRoutes = false) {
    const int H = f.hidden;
    Data x(BFLOAT16, {rows, H}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk});
    x.Allocate();
    ids.Allocate();
    scores.Allocate();
    for (int i = 0; i < rows * H; ++i)
        ((__nv_bfloat16 *)x.cpuData)[i] = __float2bfloat16_rn(.3f * std::sin(i * .031f));
    for (int i = 0; i < rows * topk; ++i) {
        ((int *)ids.cpuData)[i] = duplicateRoutes ? 0 : (i / topk * 3 + i % topk * 7) % f.experts;
        ((float *)scores.cpuData)[i] = (1.f + i % topk * .07f) / topk;
    }
    Move(x);
    Move(ids);
    Move(scores);
    Data gate(BFLOAT16), act(BFLOAT16), actual(BFLOAT16), reference(BFLOAT16, {rows, H});
    reference.dataDevice = DataDevice::CUDA;
    reference.dataDeviceIds = {0};
    reference.Allocate(false);
    auto single = [&]() {
        for (int r = 0; r < rows; ++r) {
            Data in(BFLOAT16, {1, H}), out(BFLOAT16, {1, H});
            in.FakeFrom(x, (size_t)r * H * 2);
            out.FakeFrom(reference, (size_t)r * H * 2);
            Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(
                      in, gate, act, out, f.weights.data(), f.weights.size(),
                      (int32_t *)ids.cudaData + r * topk, (float *)scores.cudaData + r * topk, 1,
                      topk),
                  "single-row path rejected");
        }
    };
    auto multi = [&]() {
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinRows(x, gate, act, actual, f.weights.data(),
                                                     f.weights.size(), (int32_t *)ids.cudaData,
                                                     (float *)scores.cudaData, rows, topk),
              "grouped rows rejected");
    };
    single();
    Cuda(cudaDeviceSynchronize());
    if (foreignScratch) {
        // Reproduce serial layer placement: workspace storage belongs to the
        // previous GPU, while the next invocation's input and weights are on 0.
        actual.Resize({rows, H});
        for (Data *d : {&gate, &act, &actual}) {
            d->ToDevice(DataDevice::CUDA, std::vector<int>{1}, false);
            d->Allocate(false);
        }
        FastllmCudaSetDevice(0);
    }
    multi();
    Cuda(cudaDeviceSynchronize());
    for (Data *d : {&gate, &act, &actual}) {
        cudaPointerAttributes attributes{};
        Cuda(cudaPointerGetAttributes(&attributes, d->cudaData));
        Check(attributes.device == 0, "grouped-row workspace stayed on another GPU");
    }
    std::vector<uint16_t> a(rows * H), b(rows * H);
    double largestRelative = 0;
    auto compare = [&]() {
        Cuda(cudaMemcpy(a.data(), reference.cudaData, a.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(b.data(), actual.cudaData, b.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        // Grouping changes the reduction layout versus single-token GEMM.
        // Keep the existing MoE FP64 reference's 1% relative error bound and
        // additionally reject nonfinite values and large isolated errors.
        double error = 0, norm = 0, maximum = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            double expected = __bfloat162float(
                *reinterpret_cast<const __nv_bfloat16 *>(&a[i]));
            double value = __bfloat162float(
                *reinterpret_cast<const __nv_bfloat16 *>(&b[i]));
            Check(std::isfinite(expected) && std::isfinite(value), "nonfinite grouped output");
            error += (expected - value) * (expected - value);
            norm += expected * expected;
            maximum = std::max(maximum, std::abs(expected - value));
            scale = std::max(scale, std::abs(expected));
        }
        double relative = std::sqrt(error / std::max(norm, 1e-30));
        largestRelative = std::max(largestRelative, relative);
        Check(relative <= .01 && maximum <= 1e-6 + .02 * scale,
              "grouped rows numerical error");
    };
    compare();
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    multi();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Cuda(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<int> changedIds(rows * topk);
    std::vector<__nv_bfloat16> changedInput(rows * H);
    for (int iteration = 0; iteration < 4; ++iteration) {
        // New routing and activations must be consumed by the same graph.
        for (int i = 0; i < rows * topk; ++i)
            changedIds[i] = duplicateRoutes ? iteration : (iteration * 5 + i / topk * 3 + i % topk * 7) % f.experts;
        for (int i = 0; i < rows * H; ++i)
            changedInput[i] = __float2bfloat16_rn(.3f * std::sin(i * .031f + iteration));
        Cuda(cudaMemcpyAsync(ids.cudaData, changedIds.data(), ids.GetBytes(),
                             cudaMemcpyHostToDevice, cudaStreamPerThread));
        Cuda(cudaMemcpyAsync(x.cudaData, changedInput.data(), x.GetBytes(), cudaMemcpyHostToDevice,
                             cudaStreamPerThread));
        single();
        multi();
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<uint16_t> eager(rows * H);
        Cuda(cudaMemcpy(eager.data(), actual.cudaData, eager.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        compare();
        Check(eager == b, "grouped eager and graph differ");
    }
    // Later routes cannot affect any retained prefix. Check all prefix
    // lengths, including routes that merge with earlier experts' tiles.
    const auto prior = b;
    const auto originalIds = changedIds;
    for (int keep = 1; keep < rows; ++keep) {
        changedIds = originalIds;
        for (int i = keep * topk; i < rows * topk; ++i)
            changedIds[i] = (changedIds[i] + 3) % f.experts;
        Cuda(cudaMemcpyAsync(ids.cudaData, changedIds.data(), ids.GetBytes(),
                             cudaMemcpyHostToDevice, cudaStreamPerThread));
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Cuda(cudaMemcpy(b.data(), actual.cudaData, b.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        Check(std::equal(prior.begin(), prior.begin() + keep * H, b.begin()),
              "suffix routes changed prefix");
        auto replay = b;
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Cuda(cudaMemcpy(b.data(), actual.cudaData, b.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        Check(replay == b, "grouped graph replay differs");
    }
    Cuda(cudaGraphExecDestroy(exec));
    Cuda(cudaGraphDestroy(graph));
    std::printf("grouped_rows H=%d I=%d rows=%d topk=%d relative_max=%g eager/graph/prefix/replay=bitwise_equal\n", H,
                f.intermediate, rows, topk, largestRelative);
}

__global__ void WeightGateRows(const half *pair, const float *scores, half *mid, int elements, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) {
        const int row = i / width;
        mid[i] = __float2half_rn(__half2float(pair[2 * width * row + i % width]) * scores[row]);
    }
}

static void CheckLocalPrefill(Fixture &fixture, int rows) {
    struct Activation : CudaMoeActivation {
        void Run(const Data &g, const Data &scores, Data &mid, int rows, int width) const override {
            Check(g.dims == std::vector<int>({rows, 2 * width}), "incorrect gate/up view for custom activation");
            const int elements = rows * width;
            WeightGateRows<<<(elements + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                (const half *)g.cudaData, (const float *)scores.cudaData, (half *)mid.cudaData, elements, width);
        }
    } activation;
    const int top = 4, hidden = fixture.hidden;
    Data x(FLOAT16, {rows, hidden}), ids(INT32, {rows, top}), scores(FLOAT32, {rows, top});
    x.Allocate(false);
    for (int i = 0; i < rows * hidden; ++i)
        ((half *)x.cpuData)[i] = __float2half_rn(.1f * std::sin(i * .07f));
    Move(x);
    ids.Allocate(false);
    scores.Allocate(false);
    Move(ids);
    Move(scores);
    Data pair(FLOAT16), mid(FLOAT16), out(FLOAT32);
    for (auto *d : {&pair, &mid, &out}) {
        d->dataDevice = CUDA;
        d->dataDeviceIds = {0};
    }
    std::vector<int> routes(rows * top), dense(rows * top);
    std::vector<float> factors(rows * top), expected(rows * hidden), actual(rows * hidden);
    for (bool empty : {false, true}) {
        for (int i = 0; i < rows * top; ++i) {
            const bool owned = !empty && i % 3 != 0 && (i / top) % 5 != 0;
            routes[i] = owned ? i % fixture.experts : -1;
            dense[i] = owned ? routes[i] : 0;
            factors[i] = owned ? .25f : 0.f;
        }
        Cuda(cudaMemcpy(scores.cudaData, factors.data(), factors.size() * sizeof(float), cudaMemcpyHostToDevice));
        Cuda(cudaMemcpy(ids.cudaData, dense.data(), dense.size() * sizeof(int), cudaMemcpyHostToDevice));
        Check(RunCudaMarlinMoeWithActivation(x, out, ids, scores, pair, mid, fixture.weights.data(),
                                             fixture.weights.size(), activation), "dense Marlin reference");
        Cuda(cudaMemcpy(expected.data(), out.cudaData, expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(ids.cudaData, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
        Check(RunCudaMarlinMoeWithActivation(x, out, ids, scores, pair, mid, fixture.weights.data(),
                                             fixture.weights.size(), activation, true), "local Marlin prefill");
        Cuda(cudaMemcpy(actual.data(), out.cudaData, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i)
            Check(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) <= .001f * (1.f + std::abs(expected[i])),
                  "local expert reduction mismatch");
    }
}

static void CheckRouteGraphStabilityCase(int seed, int experts, int captureRows, int growRows, int topk,
                                         const char *label) {
    constexpr int H = 256, I = 128;
    Fixture f(seed, false, true, H, I, experts, true, false);
    auto makeInputs = [&](int rows, Data &x, Data &ids, Data &scores, Data &y, Data &a, Data &b,
                          std::vector<int> *replayIds = nullptr) {
        x = Data(DataType::FLOAT16, {rows, H});
        ids = Data(DataType::INT32, {rows, topk});
        scores = Data(DataType::FLOAT32, {rows, topk});
        x.Allocate(false); ids.Allocate(false); scores.Allocate(false);
        auto *indices = (int *)ids.cpuData;
        for (int i = 0; i < rows * H; ++i)
            ((half *)x.cpuData)[i] = __float2half_rn(.15f * std::sin(i * .137f));
        for (int i = 0; i < rows * topk; ++i) {
            indices[i] = (Mix(i / topk + 319 + seed) % experts + (i % topk) * 31) % experts;
            ((float *)scores.cpuData)[i] = 1.f / topk + (i % topk) * .013f;
        }
        if (replayIds) replayIds->assign(indices, indices + rows * topk);
        Move(x); Move(ids); Move(scores);
        y = Data(DataType::FLOAT16, {rows, H});
        a = Data(DataType::FLOAT16); b = Data(DataType::FLOAT16);
        for (Data *d : {&y, &a, &b}) {
            d->dataDevice = DataDevice::CUDA;
            d->dataDeviceIds = {0};
        }
    };

    Data xCap, idsCap, scoresCap, yCap, aCap, bCap;
    std::vector<int> ixCap;
    makeInputs(captureRows, xCap, idsCap, scoresCap, yCap, aCap, bCap, &ixCap);
    auto runCap = [&]() {
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(xCap, aCap, bCap, yCap, f.weights.data(),
                  f.weights.size(), (int32_t *)idsCap.cudaData, (float *)scoresCap.cudaData,
                  captureRows, topk), "Marlin capture call failed");
    };
    runCap(); Cuda(cudaStreamSynchronize(cudaStreamPerThread));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    runCap();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Trigger a larger batch in the same route-storage bucket after graph capture.
    Data xGrow, idsGrow, scoresGrow, yGrow, aGrow, bGrow;
    makeInputs(growRows, xGrow, idsGrow, scoresGrow, yGrow, aGrow, bGrow);
    Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(xGrow, aGrow, bGrow, yGrow, f.weights.data(),
              f.weights.size(), (int32_t *)idsGrow.cudaData, (float *)scoresGrow.cudaData,
              growRows, topk), "Marlin growth call failed");
    Cuda(cudaStreamSynchronize(cudaStreamPerThread));

    // Allocate small device canaries (matching VerifierState descriptor/partial sizes)
    // to catch any use-after-free write if route buffers were freed out from under exec.
    struct Canary { void *ptr; size_t bytes; std::vector<uint64_t> expected; };
    std::vector<Canary> canaries;
    auto addCanary = [&](size_t bytes, uint64_t tag) {
        void *ptr = nullptr;
        Cuda(cudaMalloc(&ptr, bytes));
        std::vector<uint64_t> pattern(bytes / sizeof(uint64_t));
        for (size_t k = 0; k < pattern.size(); ++k)
            pattern[k] = 0x7feea5a500000000ULL ^ (tag << 16) ^ uint64_t(k * 0x9e37ULL);
        Cuda(cudaMemcpy(ptr, pattern.data(), bytes, cudaMemcpyHostToDevice));
        canaries.push_back({ptr, bytes, std::move(pattern)});
    };
    for (int k = 0; k < 64; ++k) addCanary(48, uint64_t(k + 1));
    for (int k = 0; k < 8; ++k) addCanary(8192, uint64_t(k + 100));

    std::vector<uint16_t> expected(captureRows * H), replay(captureRows * H);
    for (int iter = 0; iter < 3; ++iter) {
        for (auto &e : ixCap) e = (e + 7) % experts;
        Cuda(cudaMemcpyAsync(idsCap.cudaData, ixCap.data(), ixCap.size() * sizeof(int),
                             cudaMemcpyHostToDevice, cudaStreamPerThread));
        runCap();
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Cuda(cudaMemcpy(expected.data(), yCap.cudaData, expected.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));

        Cuda(cudaMemsetAsync(yCap.cudaData, 0, expected.size() * sizeof(uint16_t), cudaStreamPerThread));
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Cuda(cudaMemcpy(replay.data(), yCap.cudaData, replay.size() * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost));
        Check(replay == expected, "captured graph output diverged after larger batch");

        for (const auto &c : canaries) {
            std::vector<uint64_t> actual(c.expected.size());
            Cuda(cudaMemcpy(actual.data(), c.ptr, c.bytes, cudaMemcpyDeviceToHost));
            Check(actual == c.expected, "captured graph clobbered unrelated device allocation");
        }
    }

    for (auto &c : canaries) Cuda(cudaFree(c.ptr));
    Cuda(cudaGraphExecDestroy(exec));
    Cuda(cudaGraphDestroy(graph));
    ReleaseCudaMergeMOE(f.weights.data(), f.weights.size());
    std::printf("route_graph_stability=%s experts=%d capture=%d grow=%d topk=%d PASS\n",
                label, experts, captureRows, growRows, topk);
}

static void CheckRouteGraphStability() {
    // Small-batch route storage (routes <= experts * 16): capture 16x8=128 routes,
    // then run 512x8=4096 routes (exceeding the legacy 64*16=1024 floor).
    CheckRouteGraphStabilityCase(71, 256, 16, 512, 8, "small_routes");
    // Large-batch route storage (routes > experts * 16): capture 40x8=320 routes,
    // then grow to 80x8=640 routes; retired graph-captured buffers must stay alive.
    CheckRouteGraphStabilityCase(73, 16, 40, 80, 8, "large_routes_retire");
}

static void CheckDecodeSharedOutputWidth() {
    constexpr int hidden = 256, experts = 8, topK = 4;
    Fixture f(17, false, true, hidden, 256, experts, true, true);
    for (int rows : {1, 2, 3, 16}) {
        Data x(FLOAT32, {rows, hidden}), shared(FLOAT32, x.dims);
        Data ids(INT32, {rows, topK}), scores(FLOAT32, ids.dims);
        for (Data *d : {&x, &shared, &ids, &scores}) d->Allocate(false);
        for (int i = 0; i < rows * hidden; ++i) {
            reinterpret_cast<float *>(x.cpuData)[i] = .1f * std::sin(.07f * i);
            reinterpret_cast<float *>(shared.cpuData)[i] = .5f + .001f * i;
        }
        for (int i = 0; i < rows * topK; ++i) {
            reinterpret_cast<int *>(ids.cpuData)[i] = i % experts;
            reinterpret_cast<float *>(scores.cpuData)[i] = 1.f / topK;
        }
        for (Data *d : {&x, &shared, &ids, &scores}) Move(*d);
        Data reference, out(FLOAT16, {2 * rows, hidden}), gate, mid;
        for (Data *d : {&reference, &out, &gate, &mid}) d->ToDevice(CUDA, {0}, false);
        out.Allocate(false);
        Cuda(cudaMemset(out.cudaData, 0xa5, out.GetBytes()));
        out.Resize(x.dims);
        auto run = [&](Data &dst, bool fp16) {
            return FastllmCudaTryNvfp4MarlinAddShared(x, ids, scores, shared, dst, gate, mid,
                f.weights.data(), f.weights.size(), -1, fp16);
        };
        {
            kernels::Bypass marlinReference;
            Check(run(reference, false), "Marlin FP32 reference failed");
        }
        Check(run(out, true), "shared FP16 decode dispatch failed");
        Check(out.dataType == FLOAT16, "shared decode returned the wrong type");
        const int elements = rows * hidden;
        std::vector<float> expected(elements);
        std::vector<uint16_t> packed(elements * 2);
        Cuda(cudaMemcpy(expected.data(), reference.cudaData, expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Cuda(cudaMemcpy(packed.data(), out.cudaData, packed.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < elements; ++i) {
            Check(packed[elements + i] == 0xa5a5, "FP16 decode sum overwrote the guard");
            Check(packed[i] == __half_as_ushort(__float2half_rn(expected[i])), "wrong FP16 decode sum");
        }
    }
    ReleaseCudaMergeMOE(f.weights.data(), f.weights.size());
}

static void CheckSharedPrefillSum() {
    constexpr int rows = 129, hidden = 256, topk = 3, experts = 8;
    Fixture f(17, false, true, hidden, 128, experts, true, true);
    Data x(FLOAT32, {rows, hidden}), shared(FLOAT32, x.dims), ids(INT32, {rows, topk}),
        score(FLOAT32, ids.dims), ref, out, gate, middle;
    for (Data *d : {&x, &shared, &ids, &score}) d->Allocate(false);
    for (int i = 0; i < rows * hidden; ++i) {
        ((float *)x.cpuData)[i] = std::sin(i * .021f);
        ((float *)shared.cpuData)[i] = std::cos(i * .17f);
    }
    for (int i = 0; i < rows * topk; ++i) {
        ((int *)ids.cpuData)[i] = (i / topk + i % topk) % experts;
        ((float *)score.cpuData)[i] = .2f + .07f * (i % topk);
    }
    for (Data *d : {&x, &shared, &ids, &score}) Move(*d);
    for (Data *d : {&ref, &out, &gate, &middle}) d->ToDevice(CUDA, {0}, false);
    Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x, gate, middle, ref, f.weights.data(), f.weights.size(),
            (int32_t *)ids.cudaData, (float *)score.cudaData, rows, topk), "routed sum failed");
    Check(FastllmCudaAddTo(ref, shared, 1.f), "shared add failed");
    std::vector<float> expected(rows * hidden), actual(rows * hidden);
    Cuda(cudaMemcpy(expected.data(), ref.cudaData, ref.GetBytes(), cudaMemcpyDeviceToHost));
    Data halfInput;
    ToDataType(x, halfInput, FLOAT16);
    for (Data *activation : {&x, &halfInput}) {
        Check(FastllmCudaTryMarlinPrefillAddShared(*activation, ids, score, shared, out, gate, middle,
            f.weights.data(), f.weights.size()), "fused prefill add failed");
        Check(out.dataType == FLOAT32 && out.GetBytes() == expected.size() * sizeof(float), "incorrect FP32 sum");
        Cuda(cudaMemcpy(actual.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
        Check(expected == actual, "fused prefill sum differs");
        Check(FastllmCudaTryMarlinPrefillAddShared(*activation, ids, score, shared, out, gate, middle,
            f.weights.data(), f.weights.size(), true), "BF16 prefill sum failed");
        Check(out.dataType == BFLOAT16 && out.GetBytes() == expected.size() * sizeof(__nv_bfloat16),
              "incorrect BF16 reduction payload");
        std::vector<__nv_bfloat16> packed(expected.size());
        Cuda(cudaMemcpy(packed.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < packed.size(); ++i)
            Check(__bfloat162float(packed[i]) == Round(expected[i]), "BF16 prefill sum rounded early");
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    qwen4::SharedExpertTerms terms;
    ToDataType(shared, terms.down, FLOAT16);
    terms.gate.dataType = FLOAT16;
    terms.gate.UpdateUnitSize();
    terms.gate.Resize({rows, 1});
    terms.gate.Allocate(false);
    for (int i = 0; i < rows; ++i)
        reinterpret_cast<half *>(terms.gate.cpuData)[i] = __float2half(float(i % 33 - 16) * .35f);
    Move(terms.gate);
    Data materialized;
    terms.Materialize(materialized);
    for (bool reduced : {false, true}) {
        auto run = [&](const Data &branch, const Data *scalar) {
            Check(FastllmCudaTryMarlinPrefillAddShared(halfInput, ids, score, branch, out, gate, middle,
                f.weights.data(), f.weights.size(), reduced, scalar), "gated shared prefill rejected");
            std::vector<uint8_t> bytes(out.GetBytes());
            Cuda(cudaMemcpy(bytes.data(), out.cudaData, bytes.size(), cudaMemcpyDeviceToHost));
            return bytes;
        };
        const auto eager = run(materialized, nullptr);
        Check(run(terms.down, &terms.gate) == eager, "shared gate fusion changed reduction");
    }
#endif
}

static void CheckPlanarSubnormalScales() {
    constexpr int width = 256;
    Data gu(NVFP4_BLOCK_16_E4M3), down(NVFP4_BLOCK_16_E4M3);
    Data *weights[] = {nullptr, nullptr, &gu, &down};
    for (Data *w : {&gu, &down}) {
        int rows = w == &gu ? 2 * width : width;
        w->blockK = 1;
        w->blockM = 16;
        w->directMemory = true;
        w->scales.assign(w == &gu ? 2 : 1, 1.f);
        w->Resize({rows, width});
        w->Allocate(false);
        std::memset(w->cpuData, 0x22, GetNVFP4WeightBytes(rows, width)); // Two E2M1 ones.
        auto *scales = GetNVFP4ScaleData(*w);
        for (int r = 0; r < rows; ++r)
            std::memset(scales + r * (width / 16), w == &gu ? 1 : r % 8, width / 16);
        Move(*w);
    }
    for (int rows : {1, 64}) {
        Data x(FLOAT32, {rows, width}), ids(INT32, {rows, 1}), scores(FLOAT32, {rows, 1});
        x.Allocate(1.f);
        scores.Allocate(1.f);
        ids.Allocate(false);
        std::memset(ids.cpuData, 0, ids.GetBytes());
        for (Data *d : {&x, &ids, &scores}) Move(*d);
        Data gate, middle, out;
        for (Data *d : {&gate, &middle, &out}) d->ToDevice(CUDA, {0}, false);
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x, gate, middle, out, weights, 4,
            (int32_t *)ids.cudaData, (float *)scores.cudaData, rows, 1), "planar subnormal MoE dispatch");
        std::vector<float> actual(rows * width);
        Cuda(cudaMemcpy(actual.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
        // E4M3 subnormal code c has value c/512. Both input projections sum to 1/2.
        const float activation = .25f / (1.f + std::exp(-.5f));
        for (size_t i = 0; i < actual.size(); ++i) {
            const float expected = activation * (width / 512.f) * (i % 8);
            Check(std::abs(actual[i] - expected) < .001f, "planar E4M3 subnormal lost in Marlin");
        }
    }
    ReleaseCudaMergeMOE(weights, 4);
}

// Compare the packed-route FP32 conversion with the standalone FP16 rounding
// on values between representable halves, including both sides of zero.
static void CheckDecodeInputConversion(Fixture &f) {
    constexpr int rows = 4, top = 8;
    const int width = f.hidden;
    std::vector<float> raw(rows * width), rounded(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = .13f * std::sin(float(i) * .217f);
        rounded[i] = __half2float(__float2half_rz(raw[i]));
    }
    Data ids(INT32, {rows, top}), scores(FLOAT32, {rows, top});
    ids.Allocate(); scores.Allocate();
    for (int i = 0; i < rows * top; ++i) {
        reinterpret_cast<int *>(ids.cpuData)[i] = (i / top + i % top) % f.experts;
        reinterpret_cast<float *>(scores.cpuData)[i] = .1f + .005f * (i % top);
    }
    Move(ids); Move(scores);
    auto project = [&](const std::vector<float> &values) {
        Data x(FLOAT32, {rows, width}, values), gate, middle, output;
        Move(x);
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x, gate, middle, output,
            f.weights.data(), f.weights.size(), static_cast<int *>(ids.cudaData),
            static_cast<float *>(scores.cudaData), rows, top), "FP32 decode conversion rejected");
        output.ToDevice(CPU);
        const auto *valuesOut = reinterpret_cast<const float *>(output.cpuData);
        return std::vector<float>(valuesOut, valuesOut + output.Count(0));
    };
    Check(project(raw) == project(rounded), "packed route conversion changed FP16 rounding");
    std::puts("FP32 decode input conversion PASS");
}

static void CheckW4A4GraphReplay(Fixture &f, int rows) {
    constexpr int topk = 8;
    cuda::nvfp4_tma_moe::PrefillModeScope ordered(Nvfp4PrefillMode::Ordered);
    Data x(FLOAT32, {rows, f.hidden}), ids(INT32, {rows, topk}), scores(FLOAT32, {rows, topk});
    for (auto *d : {&x, &ids, &scores}) d->Allocate(false);
    auto *indices = reinterpret_cast<int *>(ids.cpuData);
    for (int i = 0; i < rows * topk; ++i) {
        indices[i] = i % f.experts;
        reinterpret_cast<float *>(scores.cpuData)[i] = float(1 + i % topk) / 36;
    }
    for (int i = 0; i < rows * f.hidden; ++i)
        reinterpret_cast<float *>(x.cpuData)[i] = .15f * std::sin(i * .137f);
    for (auto *d : {&x, &ids, &scores}) Move(*d);
    Data gate, activation, out;
    auto run = [&] {
        Check(FastllmCudaMergeMOENVFP4E4M3MarlinIndexed(x, gate, activation, out,
            f.weights.data(), f.weights.size(), static_cast<int *>(ids.cudaData),
            static_cast<float *>(scores.cudaData), rows, topk), "W4A4 verify dispatch failed");
    };
    std::vector<float> reference(rows * f.hidden), actual(reference.size());
    auto readOutput = [&](std::vector<float> &values) {
        Cuda(cudaMemcpy(values.data(), out.cudaData, out.GetBytes(), cudaMemcpyDeviceToHost));
    };
    {
        cuda::nvfp4_tma_moe::PrefillModeScope w4a16(Nvfp4PrefillMode::Disabled);
        run();
        readOutput(reference);
    }
    std::vector<size_t> allocations;
    {
        FastllmCudaAllocationRecorder record(&allocations);
        FastllmCudaGraphPreparation preparation;
        run();
    }
    readOutput(actual);
    Check((actual == reference) == (rows < cuda::nvfp4_tma_moe::MinW4A4Rows),
          "unexpected W4A4 dispatch at the row threshold");
    Check(FastllmCudaReserveGraphWorkspace(allocations) && FastllmCudaGraphPrepareCaptureDevice() &&
          FastllmCudaGraphMemoryPoolBegin() && FastllmCudaGraphBeginCapture(), "W4A4 capture setup failed");
    run();
    void *graph = nullptr, *exec = nullptr;
    std::vector<void *> pins;
    Check(FastllmCudaGraphEndCapture(&graph) && FastllmCudaGraphMemoryPoolEnd(pins) &&
          FastllmCudaGraphInstantiate(graph, &exec), "W4A4 capture failed");
    std::vector<int> routes(rows * topk);
    for (int i = 0; i < rows * topk; ++i) routes[i] = (i + 3) % f.experts;
    Cuda(cudaMemcpy(ids.cudaData, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
    run();
    readOutput(reference);
    Check(reference != actual, "changed expert routes should change the output");
    Cuda(cudaMemset(out.cudaData, 0, out.GetBytes()));
    Check(FastllmCudaGraphLaunch(exec), "W4A4 replay failed");
    readOutput(actual);
    Check(actual == reference, "W4A4 replay disagrees with eager routing");
    FastllmCudaGraphExecDestroy(exec);
    FastllmCudaGraphDestroy(graph);
    FastllmCudaGraphMemoryPoolRelease(pins);
}

// Measure after the compact source is released and before any token workspace
// is allocated. A second pack of these eight experts would occupy 13.5 MiB.
static void CheckSingleExpertLayout() {
    auto buildCost = [](Nvfp4PrefillMode mode) {
        Fixture f(42, false, true, 2048, 512, 8, true, true);
        // With one common Marlin global, this adjustment would be rounded
        // away in the block scales. The TMA pack stores both globals exactly.
        for (int e = 0; e < f.experts; ++e) {
            f.weights[2 + e * 2]->scales[1] *= 1.03125f;
            auto &gate = f.decoded[2 * e];
            for (size_t i = gate.size() / 2; i < gate.size(); ++i) gate[i] *= 1.03125f;
        }
        Cuda(cudaDeviceSynchronize());
        size_t before, after, total;
        Cuda(cudaMemGetInfo(&before, &total));
        cuda::nvfp4_tma_moe::PrefillModeScope precision(mode);
        Check(FastllmCudaPrepareNVFP4E4M3Moe(f.weights.data(), f.weights.size()), "expert pack failed");
        Cuda(cudaDeviceSynchronize());
        Cuda(cudaMemGetInfo(&after, &total));
        if (mode == Nvfp4PrefillMode::Fast) {
            // Different gate/up globals and block scales must survive source release.
            Run(f, 1, 2);
            Run(f, 8, 2, 0.f, .15f, true, true, false, nullptr, 7);
            Run(f, 33, 8, 0.f, .15f, true, true, false, nullptr, 32);
            for (int rows : {cuda::nvfp4_tma_moe::MinW4A4Rows - 1, cuda::nvfp4_tma_moe::MinW4A4Rows, 4096})
                CheckW4A4GraphReplay(f, rows);
            CheckLocalPrefill(f, 8);
        }
        FastllmCudaReleaseMergeMOEVllmMarlinCache(f.weights[2]);
        return int64_t(before) - int64_t(after);
    };
    const auto marlin = buildCost(Nvfp4PrefillMode::Disabled);
    const auto w4a4 = buildCost(Nvfp4PrefillMode::Fast);
    Check(w4a4 <= marlin + (2 << 20), "W4A4 retained another expert weight layout");
}

int main(int argc, char **argv) { try {
    int devices = 0; cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaGetDeviceProperties(&prop,0) != cudaSuccess) return 77;
    if (argc == 2 && std::strcmp(argv[1], "--single-expert-layout") == 0) {
        size_t freeBytes, total;
        Cuda(cudaMemGetInfo(&freeBytes, &total));
        if (prop.major != 12 || freeBytes < (size_t(5) << 30)) return 77;
        FastllmCudaSetDevice(0);
        CheckSingleExpertLayout();
        std::puts("Single expert layout PASS");
        return 0;
    }
    if (prop.major == 7 && prop.minor == 5 && argc == 1) {
        FastllmCudaSetDevice(0); SetThreads(4);
        Fixture f(43, false, true, 2048, 512, 16, true, true);
        std::vector<uint16_t> firstRow;
        for (int rows : {1, 2, 3, 4, 5, 8, 16})
            Run(f, rows, 8, 0.f, .15f, true, true, false, &firstRow);
        // Full-width prefill: sample four rows against FP64 and replay every row.
        Run(f, 4096, 8, 0.f, .15f, true, true, false, nullptr, 1365);
        Fixture shard(43, false, true, 2048, 256, 16, true, true);
        firstRow.clear();
        for (int rows : {1, 4, 8, 16})
            Run(shard, rows, 8, 0.f, .15f, true, true, false, &firstRow);
        CheckDecodeInputConversion(f);
        return 0;
    }
    if (prop.major < 8 || prop.sharedMemPerBlockOptin < 71680) return 77;
    FastllmCudaSetDevice(0); SetThreads(4);
    if (argc == 2 && std::strcmp(argv[1], "--sm89-qwen4") == 0) {
        if (prop.major != 8 || prop.minor != 9 || prop.multiProcessorCount != 128) return 77;
        Fixture f(43, false, true, 2048, 512, 16, true, true);
        // Direct and grouped decode, fallback, then the four-stage prefill.
        // Run checks sampled rows against FP64 and replays the full CUDA graph.
        for (int rows : {8, 32, 777, 8192})
            Run(f, rows, 8, 0.f, .15f, true, true, false, nullptr, rows - 1);
        FastllmCudaReleaseMergeMOEVllmMarlinCache(f.weights[2]);
        std::puts("SM89 Qwen4 NVFP4 Marlin PASS");
        return 0;
    }
    if (argc == 1) {
        CheckPlanarSubnormalScales();
        CheckDecodeSharedOutputWidth();
        CheckRouteGraphStability();
    }
    CheckSharedPrefillSum();
    if (argc == 2 && std::strcmp(argv[1], "--block16-shard") == 0) {
        std::string error;
        Check(kernels::Configure(R"({"mode":"off"})", error), "cannot disable kernel tuning");
        if (FastllmCudaNvfp4ExpertShardAlignment({0}) != 64) return 77;
        Fixture narrow(61, false, true, 256, 320, 8, true, true);
        Run(narrow, 17, 3, 0.f, .15f, true, true, true);
        kernels::Bypass reference;
        for (int rows : {1, 17, 80}) Run(narrow, rows, 3, 0.f, .15f, true, true);
        return 0;
    }
    // These cases exercise the original Marlin kernels directly.
    kernels::Bypass reference;
    CheckActivation();
    if (argc == 1 || (argc == 2 && std::strcmp(argv[1], "--local-prefill") == 0)) {
        Fixture local(43, false, true);
        for (int rows : {CudaMarlinDirectMaxRows + 1, 256}) CheckLocalPrefill(local, rows);
        ReleaseCudaMergeMOE(local.weights.data(), local.weights.size());
        if (argc == 2) { std::puts("Local prefill PASS"); return 0; }
    }
    if (argc == 2 && std::strcmp(argv[1], "--grouped-decode") == 0) {
        Fixture f(17);
        // CPU FP64 reference, clipping and graph replay with changing routes
        // cover grouped batches, shrinking batches and exact verification.
        for (int threshold : {0, 10}) {
            FastllmCudaSetLinearExactBatchThreshold(threshold);
            for (int m : {8, 7, 6, 5, 4, 3, 2, 1, 9, 8}) {
                Run(f, m, 8, 10.0f, 15.0f, true, true);
            }
        }
        FastllmCudaSetLinearExactBatchThreshold(0);
        std::puts("Grouped decode PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--cross-device-rows") == 0) {
            if (devices < 2)
                return 77;
            Fixture f(59, false, false, 4096, 2048, 16, true, true);
            for (int rows : {2, 8})
                for (int topk : {1, 8})
                    CheckGroupedRows(f, rows, topk, true);
            std::puts("Cross-device grouped rows PASS");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--grouped-rows") == 0) {
            for (auto shape :
                 std::vector<std::pair<int, int>>{{256, 128}, {4096, 256}, {4096, 2048}}) {
                Fixture f(53, false, false, shape.first, shape.second, 16, true, true);
                for (int rows : {2, 3, 4, 5, 6, 7, 8})
                    for (int topk : {1, 8, 16})
                        CheckGroupedRows(f, rows, topk);
            }
            {
                Fixture f(61, false, false, 4096, 256, 16, true, true);
                CheckGroupedRows(f, 8, 16, false, true);
            }
            std::puts("Grouped rows PASS");
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--tp-slab") == 0) {
        FastllmCudaSetWeightSlabBytes(16ULL << 20);
        Fixture f(47, false, false, 4096, 256, 8, false, true, true);
        for (auto &w : f.owned) Check(FastllmCudaIsWeightSlabPointer(w->cudaData), "expected slab source");
        for (int m : {1, 9, 512}) Run(f, m, 8, 0.0f, .15f, true, true);
        for (auto &w : f.owned) Check(w->cudaData == nullptr, "slab source was not released");
        std::puts("TP slab source PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--decode-tiles") == 0) {
        // Keep the single-token reduction checks small enough for Sanitizer.
        Fixture f(43, false, false, 1536, 768, 16, true, true);
        Run(f, 1, 1, 0.0f, .15f, true, true);
        Run(f, 1, 16, 0.0f, .15f, true, true);
        Run(f, 1, 16, 10.0f, 15.0f, true, true);
        std::puts("Decode tile scheduling PASS");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--narrow-prefill") == 0) {
        Fixture narrow(19,false,false,256,256,16,true);
        for (int m : {9,32,33,32}) Run(narrow,m,8,0.0f,.15f,true,true);
        std::puts("Narrow prefill boundary PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--clamped-small") == 0) {
        Fixture f(17); Run(f,33,8,10.0f,15.0f);
        std::puts("Clamped small PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--clamped-native") == 0) {
        // Pool-backed weights cannot be retired by Marlin and must use the
        // native fallback, even when their matrix dimensions are supported.
        Fixture f(17,false,false,256,128,16,false);
        for (int m : {1,8,33,129}) Run(f,m,8,10.0f,15.0f,false);
        std::puts("Clamped native PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--route-capacity") == 0) {
        Fixture legacy(9,false,true); Run(legacy,9,16);
        CheckRouteGraphStability();
        std::puts("Route capacity boundary PASS"); return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--route-graph-stability") == 0) {
        CheckRouteGraphStability();
        std::puts("Route graph stability PASS"); return 0;
    }
    { Fixture invalid(0,true); Check(!FastllmCudaPrepareNVFP4E4M3Moe(invalid.weights.data(),invalid.weights.size()),"unrepresentable scales accepted");
      for(auto &w:invalid.owned) Check(w->cudaData!=nullptr,"failed preparation retired source"); }
    for(int pass=0;pass<2;++pass) { Fixture f(3+pass); for(int m:{1,8,9,10,32,33,129}) Run(f,m,2); Run(f,1,8); }
    { Fixture legacy(9,false,true); Run(legacy,1,2); Run(legacy,129,2); Run(legacy,9,16); }
    { Fixture alternate(11,false,false,512,256,7); Run(alternate,1,1); Run(alternate,9,7); Run(alternate,65,3); }
    { Fixture clamped(17); for (int m : {1,8,9,10,32,33,129,1024}) Run(clamped,m,8,10.0f,15.0f); }
    { Fixture clampedHalf(17,false,true); Run(clampedHalf,33,8,10.0f,15.0f); }
    { Fixture glm(19,false,false,4096,2048,8); Run(glm,1,8,10.0f,15.0f); }
    // Single-token tile scheduling: both projections, asymmetric widths,
    // routing changes under Graph replay, and ordinary/clamped SwiGLU.
    {
        Fixture decode(37, false, false, 4096, 2048, 8, true, true);
        for (int topk : {1, 5, 6, 8})
            Run(decode, 1, topk, 0.0f, .15f, true, true);
        Run(decode, 1, 8, 10.0f, 15.0f, true, true);
    }
    {
        Fixture asymmetric(41, false, false, 4096, 1024, 8, true, true);
        Run(asymmetric, 1, 8, 0.0f, .15f, true, true);
    }

    { Fixture fallback(23,false,false,128,64,8); Run(fallback,33,8,10.0f,30.0f,false); }
    { Fixture narrow(19,false,false,256,256,256,true);
      for (int m : {128,129,255,256,511,512,513,1024}) Run(narrow,m,8,0.0f,.15f,true,true); }
    // Gate/up halves of 128 columns must retain the old 128-column tile.
    { Fixture unaligned(29,false,false,256,128,16,true); Run(unaligned,32,8,0.0f,.15f,true,true); }
    { Fixture uneven(23,false,false,512,256,7,true);
      for (int m : {9,10,37,38,10}) Run(uneven,m,3,0.0f,.15f,true,true); }
    // Cover the merge boundary: narrow-prefill routing with upstream clipping.
    { Fixture narrowClamped(31,false,false,256,256,16,true);
      Run(narrowClamped,32,8,10.0f,15.0f,true,true); }
    Cuda(cudaDeviceSynchronize()); std::puts("PASS"); return 0;
} catch(const std::exception &e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; } }
