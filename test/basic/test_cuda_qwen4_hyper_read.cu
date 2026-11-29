#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm.h"
#include "utils.h"
#include "utils/kernel_registry.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_bf16.h>
using namespace fastllm;
static void Check(bool ok, const char *what) { if (!ok) throw std::runtime_error(what); }
static void Cuda(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static void Allocate(Data &d) { d.ToDevice(CUDA, {0}, false); d.Allocate(false); }
static void Fill(Data &d, int seed, float scale=1.f) {
    std::mt19937 rng(seed); std::uniform_real_distribution<float> dist(-1.f,1.f); std::vector<float> x(d.Count(0)); for(auto &v:x)v=scale*dist(rng);
    if(d.dataType==FLOAT32) Cuda(cudaMemcpy(d.cudaData,x.data(),d.GetBytes(),cudaMemcpyHostToDevice));
    else if(d.dataType==BFLOAT16) {std::vector<__nv_bfloat16> h(x.size());for(size_t i=0;i<x.size();++i)h[i]=__float2bfloat16(x[i]);Cuda(cudaMemcpy(d.cudaData,h.data(),d.GetBytes(),cudaMemcpyHostToDevice));}
    else {std::vector<half> h(x.size());for(size_t i=0;i<x.size();++i)h[i]=__float2half(x[i]);Cuda(cudaMemcpy(d.cudaData,h.data(),d.GetBytes(),cudaMemcpyHostToDevice));}
}
static double L2(Data &a,Data &b) {
    std::vector<float>x(a.Count(0)),y(x.size());
    auto read=[](Data &d,std::vector<float>&v) {
        if(d.dataType==FLOAT32)Cuda(cudaMemcpy(v.data(),d.cudaData,d.GetBytes(),cudaMemcpyDeviceToHost));
        else {std::vector<uint16_t> h(v.size());Cuda(cudaMemcpy(h.data(),d.cudaData,d.GetBytes(),cudaMemcpyDeviceToHost));
            for(size_t i=0;i<v.size();++i) {
                if(d.dataType==FLOAT16){half z;std::memcpy(&z,&h[i],2);v[i]=__half2float(z);}
                else {__nv_bfloat16 z;std::memcpy(&z,&h[i],2);v[i]=__bfloat162float(z);}
            }
        }
    };read(a,x);read(b,y);
    double e=0,s=0; for(size_t i=0;i<x.size();++i){Check(std::isfinite(x[i])&&std::isfinite(y[i]),"nonfinite");e+=double(x[i]-y[i])*(x[i]-y[i]);s+=double(y[i])*y[i];}return sqrt(e/std::max(s,1e-20));
}
static void Case(int rows,int groups,int width,int rank,bool combine,int tile,bool timing,int columns=8,DataType type=FLOAT16,bool injectGate=true,bool planar=false,DataType mixedType=FLOAT32,bool selected=false) {
    if(selected) {
        std::string error;
        Check(kernels::Configure(R"({"mode":"quick","families":["qwen4.hyper_read"],"force":{"qwen4.hyper_read":"cuda.hc.planar.cols8"},"budget_ms":30000})",error),error.c_str());
    }
    const int channels=groups*width;
    Data input(FLOAT32,{1,rows,channels}),block(type,{1,rows,width}),old(type,{1,rows,groups}),norm(FLOAT32,{channels}),down(FLOAT16,{rank,channels}),inject(FLOAT16,{groups,channels});
    Data up(FLOAT16,{channels,rank}),mixed(mixedType,{1,rows,width}),refMixed(FLOAT32,{1,rows,width});
    Data residual(FLOAT32,input.dims),normalized(FLOAT32,input.dims),low(FLOAT32,{1,rows,rank}),gate(FLOAT32,{1,rows,groups});
    Data refResidual(FLOAT32,input.dims),refNorm(FLOAT32,input.dims),refLow(FLOAT32,low.dims),refGate(FLOAT32,gate.dims);
    for(Data *d:{&input,&block,&old,&norm,&down,&inject,&residual,&normalized,&low,&gate,&refResidual,&refNorm,&refLow,&refGate,&up,&mixed,&refMixed})Allocate(*d);
    Fill(up,23,.02f);Fill(norm,5);Fill(down,7,.02f);Fill(inject,9,.02f);
    std::function<void()> selectedReference;
    auto run=[&] {
        if(selected)Check(FastllmCudaQwen4SelectHyperRead(input,combine?&block:nullptr,
            combine?&old:nullptr,norm,down,up,injectGate?&inject:nullptr,
            combine?&residual:nullptr,mixed,injectGate?&gate:nullptr,groups,1e-6f,false,
            selectedReference),"selector rejected");
        else Check(FastllmCudaQwen4HyperRead(input,combine?&block:nullptr,combine?&old:nullptr,
            norm,down,up,injectGate?&inject:nullptr,combine?&residual:nullptr,mixed,
            injectGate?&gate:nullptr,groups,1e-6f,tile,columns,planar),"fused rejected");
    };
    auto reference=[&]{
        if(combine)Check(FastllmCudaQwen4HyperCombineRMSNorm(input,block,old,norm,refResidual,refNorm,1e-6f,groups,nullptr),"ref norm");
        else Check(FastllmCudaQwen4GroupedRMSNorm(input,norm,refNorm,1e-6f,groups),"ref norm");
        if(injectGate)Check(FastllmCudaQwen4HyperProject(refNorm,down,inject,refLow,refGate,groups),"ref project");
        else {Linear(refNorm,down,Data(),refLow);Mul(refLow,1.f/groups,refLow);Silu(refLow,refLow);}
        if(!FastllmCudaQwen4HyperMixProjected(refNorm,refLow,up,refMixed,groups)){Data logits;Linear(refLow,up,Data(),logits);Qwen4HyperMix(refNorm,logits,groups,refMixed);}
    };
    selectedReference=[&] {
        reference();ToDataType(refMixed,mixed,mixedType);
        if(combine)Cuda(cudaMemcpyAsync(residual.cudaData,refResidual.cudaData,residual.GetBytes(),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        if(injectGate)Cuda(cudaMemcpyAsync(gate.cudaData,refGate.cudaData,gate.GetBytes(),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    };
    Fill(input,0);Fill(block,1);Fill(old,2);reference();
    std::vector<size_t> requests;{FastllmCudaAllocationRecorder recorder(&requests);reference();run();}Cuda(cudaDeviceSynchronize());
    Check(FastllmCudaGraphPrepareCaptureDevice(),"prepare");Check(FastllmCudaReserveGraphWorkspace(requests),"reserve");
    Check(FastllmCudaGraphMemoryPoolBegin(),"pool");
    cudaGraph_t graph;cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));run();Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    std::vector<void*> owned;Check(FastllmCudaGraphMemoryPoolEnd(owned),"pool end");
    double maxL2=0;
    for(int seed=1;seed<=3;++seed){Fill(input,seed*11);Fill(block,seed*13);Fill(old,seed*17);reference();Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));Cuda(cudaDeviceSynchronize());
        maxL2=std::max(maxL2,L2(mixed,refMixed));if(injectGate)maxL2=std::max(maxL2,L2(gate,refGate));
        if(combine)Check(L2(residual,refResidual)==0,"residual changed");
    }
    printf("check rows=%d tile=%d output_type=%d l2=%.9g\n",rows,tile,int(mixedType),maxL2); Check(maxL2<.0032,"l2");
    Check(!FastllmCudaQwen4HyperRead(input,nullptr,nullptr,norm,down,up,&inject,nullptr,input,&gate,groups,1e-6f,tile,columns,planar),"alias accepted");
    float fused=0,ref=0;
    if(timing){cudaEvent_t a,b;Cuda(cudaEventCreate(&a));Cuda(cudaEventCreate(&b));
        Cuda(cudaEventRecord(a,cudaStreamPerThread));for(int i=0;i<300;++i)Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));Cuda(cudaEventRecord(b,cudaStreamPerThread));Cuda(cudaEventSynchronize(b));Cuda(cudaEventElapsedTime(&fused,a,b));
        Cuda(cudaGraphExecDestroy(exec));Cuda(cudaGraphDestroy(graph));FastllmCudaGraphMemoryPoolRelease(owned);owned.clear();Check(FastllmCudaGraphMemoryPoolBegin(),"ref pool");
        Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));reference();Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));Check(FastllmCudaGraphMemoryPoolEnd(owned),"ref pool end");
        Cuda(cudaEventRecord(a,cudaStreamPerThread));for(int i=0;i<300;++i)Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));Cuda(cudaEventRecord(b,cudaStreamPerThread));Cuda(cudaEventSynchronize(b));Cuda(cudaEventElapsedTime(&ref,a,b));Cuda(cudaEventDestroy(a));Cuda(cudaEventDestroy(b));}
    printf("columns=%d ",columns); printf("HC rows=%d groups=%d width=%d rank=%d combine=%d tile=%d l2=%.7g fused_us=%.4f ref_us=%.4f\n",rows,groups,width,rank,combine,tile,maxL2,fused*1000/300,ref*1000/300);fflush(stdout);
    Cuda(cudaGraphExecDestroy(exec));Cuda(cudaGraphDestroy(graph));FastllmCudaGraphMemoryPoolRelease(owned);
}
static void CheckPrefillGateMix(DataType type) {
    constexpr int rows = 65, groups = 4, channels = 1040;
    Data inputs(FLOAT32, {rows, groups * channels}), logits(FLOAT16, inputs.dims);
    Data output(type, {rows, channels}), inputRow(FLOAT32, {1, groups * channels});
    Data logitsRow(FLOAT16, inputRow.dims), outputRow(type, {1, channels});
    for (Data *d : {&inputs, &logits, &output, &inputRow, &logitsRow, &outputRow}) Allocate(*d);
    Fill(inputs, 127);
    Fill(logits, 251, 12.f);
    Check(FastllmCudaQwen4HyperMixPromotedFloatLogits(inputs, logits, output, groups), "prefill gate mix");
    auto fetchRow = [](Data &src, Data &dst, int row) {
        auto *p = static_cast<const char *>(src.cudaData) + row * dst.GetBytes();
        Cuda(cudaMemcpy(dst.cudaData, p, dst.GetBytes(), cudaMemcpyDeviceToDevice));
    };
    std::vector<char> expected(outputRow.GetBytes()), actual(expected.size());
    for (int row : {0, 1, rows - 1}) {
        fetchRow(inputs, inputRow, row);
        fetchRow(logits, logitsRow, row);
        Check(FastllmCudaQwen4HyperMixPromotedFloatLogits(inputRow, logitsRow, outputRow, groups), "row gate mix");
        Cuda(cudaMemcpy(expected.data(), outputRow.cudaData, expected.size(), cudaMemcpyDeviceToHost));
        const char *p = static_cast<const char *>(output.cudaData) + row * actual.size();
        Cuda(cudaMemcpy(actual.data(), p, actual.size(), cudaMemcpyDeviceToHost));
        Check(actual == expected, "batched gate mix differs from a single row");
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
static void CheckPrefillL2Scope() {
    if (FastllmCudaRuntimeArch() != 120) return;
    auto limit = []() {
        size_t n; Cuda(cudaDeviceGetLimit(&n, cudaLimitPersistingL2CacheSize)); return n;
    };
    int maximum; Cuda(cudaDeviceGetAttribute(&maximum, cudaDevAttrMaxPersistingL2CacheSize, 0));
    if (!maximum) return;
    const size_t original = limit();
    if (original >= size_t(maximum)) return;
    constexpr int rowBytes = 4 * 2560 * sizeof(float);
    const int rows = (maximum + rowBytes - 1) / rowBytes;
    auto trial = [&] { return limit() == original ? 2.0 : 1.0; };
    auto policy = qwen4::TunePrefillL2({0}, rows, 4, 2560, trial);
    Check(policy && limit() == original, "prefill L2 calibration leaked its candidate");
    {
        qwen4::PrefillL2Scope lease;
        lease.Enter(*policy);
        Check(limit() > original, "measured prefill L2 was not applied");
        { qwen4::PrefillL2Scope overlap; overlap.Enter(*policy); }
        Check(limit() == policy->ranks.front().candidate, "overlapping scope restored the active limit");
    }
    Check(limit() == original, "prefill L2 was not restored");
    auto slower = qwen4::TunePrefillL2({0}, rows, 4, 2560, [&] { return limit() == original ? 1.0 : 2.0; });
    Check(!slower && limit() == original, "slower L2 candidate selected");
    struct Failure {};
    try {
        qwen4::TunePrefillL2({0}, rows, 4, 2560, [&] {
            if (limit() != original) throw Failure{};
            return 1.;
        });
        Check(false, "trial did not propagate forward failure");
    } catch (Failure &) {}
    Check(limit() == original, "failed warmup leaked the candidate limit");
    int devices; Cuda(cudaGetDeviceCount(&devices));
    if (devices > 1) {
        int capacity;
        Cuda(cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxPersistingL2CacheSize, 1));
        if (capacity > 0) {
            Cuda(cudaSetDevice(1));
            const size_t other = limit();
            auto stale = *policy;
            stale.ranks.push_back({1, other + 1, size_t(capacity)});
            qwen4::PrefillL2Scope partial;
            partial.Enter(stale);
            int active; Cuda(cudaGetDevice(&active));
            Check(active == 1 && limit() == other, "changed caller's device or second rank limit");
            Cuda(cudaSetDevice(0));
            Check(limit() == original, "failed TP admission left the first rank tuned");
        }
    }
}

static void CheckFirstGateDuringCapture() {
    constexpr int rows = 33, groups = 4, width = 128;
    Data residual(FLOAT32, {rows, width * groups}), scales(FLOAT32, {rows, groups});
    Data affine(FLOAT32, {width * groups}), logits(FLOAT16, residual.dims);
    Data captured(FLOAT32, {rows, width}), reference(FLOAT32, captured.dims);
    for (Data *v : {&residual, &scales, &affine, &logits, &captured, &reference}) Allocate(*v);
    Fill(residual, 11); Fill(scales, 12); Fill(affine, 13);

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    const bool previous = FastllmCudaGraphSetManagedCaptureOnly(true);
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    Check(qwen4::FinishFactoredMix(residual, scales, affine, logits, groups, captured), "cold gate capture");
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    FastllmCudaGraphSetManagedCaptureOnly(previous);
    size_t nodes = 0;
    Cuda(cudaGraphGetNodes(graph, nullptr, &nodes));
    Check(nodes == 1, "first gate capture included setup work");
    Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int seed : {14, 15}) {
        Fill(logits, seed, 32.f);
        Check(qwen4::FinishFactoredMix(residual, scales, affine, logits, groups, reference), "warm gate");
        Cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        Cuda(cudaStreamSynchronize(cudaStreamPerThread));
        Check(L2(captured, reference) == 0, "cold graph and warm gate disagree");
    }
    Cuda(cudaGraphExecDestroy(exec));
    Cuda(cudaGraphDestroy(graph));
}

static void CheckFactoredPrefill(DataType blockType, int rows) {
    constexpr int groups = 4, width = 2560, rank = 320;
    Data input(FLOAT32, {1, rows, groups * width}), block(blockType, {1, rows, width});
    Data injection(FLOAT32, {1, rows, groups}), affine(FLOAT32, {groups * width});
    Data low(FLOAT32, {1, rows, rank}), up(FLOAT16, {groups * width, rank});
    Data residual(FLOAT32, input.dims), norm(FLOAT32, input.dims), proj(FLOAT16, input.dims);
    Data mix(FLOAT32, {1, rows, width}), actualResidual, scales, actualProjection, actualMix;
    for (Data *tensor : {&input, &block, &injection, &affine, &low, &up, &residual, &norm, &proj, &mix})
        Allocate(*tensor);
    Fill(input, 1); Fill(block, 2); Fill(injection, 3); Fill(affine, 4); Fill(low, 5); Fill(up, 6, .02f);
    Check(FastllmCudaQwen4HyperCombineRMSNorm(input, block, injection, affine, residual, norm, 1e-6f,
                                               groups, &proj), "reference HC prefill normalization");
    Check(qwen4::TryFactoredNorm(input, block, injection, affine, groups, 1e-6f, actualResidual, scales,
                                 actualProjection), "factored HC prefill normalization");
    Check(scales.Count(0) == size_t(rows) * groups && L2(proj, actualProjection) == 0 &&
          L2(residual, actualResidual) == 0, "factored HC residual or projection changed");
    Check(FastllmCudaQwen4HyperMixProjected(norm, low, up, mix, groups), "reference HC prefill gate");
    Check(qwen4::TryFactoredMix(actualResidual, scales, affine, low, up, groups, actualMix) &&
          L2(mix, actualMix) == 0, "factored HC gate changed");

    Data down(FLOAT16, {rank, groups * width}), inject(FLOAT16, {groups, groups * width});
    Data refInjection(FLOAT32, {1, rows, groups}), actualInjection;
    for (Data *tensor : {&down, &inject, &refInjection}) Allocate(*tensor);
    Fill(down, 11, .02f); Fill(inject, 13, .02f);
    Check(FastllmCudaQwen4HyperProject(proj, down, inject, low, refInjection, groups) &&
          FastllmCudaQwen4HyperMixProjected(norm, low, up, mix, groups), "reference HC projections");
    Check(qwen4::TryFactoredHyperMix(actualResidual, actualProjection, scales, affine, down, inject, up,
                                     groups, actualMix, actualInjection), "factored HC projections");
    Check(L2(mix, actualMix) == 0 && L2(refInjection, actualInjection) == 0, "HC projection rounding changed");
    Data expectedHalf, directHalf;
    ToDataType(mix, expectedHalf, FLOAT16);
    Check(qwen4::TryFactoredHyperMix(actualResidual, actualProjection, scales, affine, down, inject, up,
                                     groups, directHalf, actualInjection, FLOAT16) && directHalf.dataType == FLOAT16 &&
          L2(expectedHalf, directHalf) == 0 && L2(refInjection, actualInjection) == 0,
          "direct FP16 HC gate differs from a separate conversion");

    Data aliasScales, aliasProjection;
    Check(qwen4::TryFactoredNorm(input, block, injection, affine, groups, 1e-6f, input,
                                 aliasScales, aliasProjection) && L2(residual, input) == 0 &&
          L2(scales, aliasScales) == 0 && L2(proj, aliasProjection) == 0,
          "in-place HC residual differs from separate storage");
}
#endif

int main(int,char**){try {FastllmCudaSetDevice(0);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (FastllmCudaRuntimeArch() >= 70) {
        CheckPrefillL2Scope();
        CheckFirstGateDuringCapture();
        for (auto type : {FLOAT32, FLOAT16, BFLOAT16}) CheckFactoredPrefill(type, 129);
    }
#endif
    for (DataType type : {FLOAT32, FLOAT16}) CheckPrefillGateMix(type);
    for(bool planar:{false,true}) {
    for(int rows:{1,2,3,4,7,8,9,17,33,65})for(int cols:{4,8})
        Case(rows,4,2560,320,true,4,false,cols,FLOAT16,true,planar);
    for(DataType type:{FLOAT32,FLOAT16,BFLOAT16})for(bool apply:{false,true})for(bool gate:{false,true})
        Case(5,4,2560,320,apply,4,false,8,type,gate,planar);
    }
    for(DataType out:{FLOAT16,BFLOAT16})for(int rows:{1,2,4,17})for(bool apply:{false,true})
        Case(rows,4,2560,320,apply,4,false,8,FLOAT16,true,true,out);
    for(DataType out:{FLOAT32,FLOAT16,BFLOAT16})for(int rows:{1,4,17})
        Case(rows,4,2560,320,true,4,false,8,FLOAT16,true,true,out,true);
    puts("PASS HC random inputs, types, arbitrary rows, tails, final read, changed-input graphs and exact residual");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
