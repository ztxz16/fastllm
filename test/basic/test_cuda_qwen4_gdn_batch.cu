#include "fastllm.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace fastllm;
static void Check(bool ok,const char*s){if(!ok)throw std::runtime_error(s);}
static void Cuda(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void Allocate(Data &d){d.ToDevice(CUDA,{0},false);d.Allocate(false);}
static void Fill(Data &d,int seed){std::mt19937 rng(seed);std::uniform_real_distribution<float> f(-.2f,.2f);
    if(d.dataType==FLOAT32){std::vector<float>x(d.Count(0));for(auto &v:x)v=f(rng);Cuda(cudaMemcpy(d.cudaData,x.data(),d.GetBytes(),cudaMemcpyHostToDevice));}
    else {std::vector<half>x(d.Count(0));for(auto &v:x)v=__float2half(f(rng));Cuda(cudaMemcpy(d.cudaData,x.data(),d.GetBytes(),cudaMemcpyHostToDevice));}}
static std::vector<char> Bytes(Data &d){std::vector<char>x(d.GetBytes());Cuda(cudaMemcpy(x.data(),d.cudaData,x.size(),cudaMemcpyDeviceToHost));return x;}
static void Case(int count,int heads){
    int keys=heads/3,channels=(2*keys+heads)*128;
    Data log(FLOAT32,{heads}),bias(FLOAT32,{heads}),norm(FLOAT32,{128});
    for(Data*d:{&log,&bias,&norm}){Allocate(*d);Fill(*d,7);}
    struct Request{
        Data q,a,b,g,state,out,referenceState,referenceOut;
        Request(int heads,int channels):q(FLOAT32,{1,1,channels}),a(FLOAT16,{1,1,heads}),b(FLOAT16,a.dims),g(FLOAT16,{1,1,heads*128}),state(FLOAT32,{1,heads,128,128}),out(FLOAT16,g.dims),referenceState(FLOAT32,state.dims),referenceOut(FLOAT16,g.dims){for(Data*d:{&q,&a,&b,&g,&state,&out,&referenceState,&referenceOut})Allocate(*d);}
    };
    std::vector<std::unique_ptr<Request>> owned;std::vector<FastllmCudaQwen4GdnDecodeRequest> requests;
    for(int i=0;i<count;++i){owned.emplace_back(new Request(heads,channels));auto&r=*owned.back();Fill(r.state,100+i);Cuda(cudaMemcpy(r.referenceState.cudaData,r.state.cudaData,r.state.GetBytes(),cudaMemcpyDeviceToDevice));requests.push_back({&r.q,&r.a,&r.b,&r.g,&r.state,&r.out});}
    auto batch=[&]{Check(FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(requests,log,bias,norm,keys,heads,1e-6f,1e-6f),"batch rejected");};
    // A bad final request must reject before updating any earlier state.
    auto snapshot=Bytes(owned[0]->state);auto invalid=requests;invalid.back().output=invalid.back().state;
    Check(!FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(invalid,log,bias,norm,keys,heads,1e-6f,1e-6f),"bad output accepted");
    Check(snapshot==Bytes(owned[0]->state),"partial update on rejection");
    if(count>1){invalid=requests;invalid.back().state=invalid.front().state;Check(!FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(invalid,log,bias,norm,keys,heads,1e-6f,1e-6f),"shared state accepted");}
    cudaGraph_t graph;cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));batch();Cuda(cudaStreamEndCapture(cudaStreamPerThread,&graph));
    size_t nodes=0;Cuda(cudaGraphGetNodes(graph,nullptr,&nodes));Check((count <= 64 ? nodes == 1 : nodes < size_t(count)),"unexpected launch count");Cuda(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for(int step=0;step<3;++step){
        for(int i=0;i<count;++i){auto&r=*owned[i];Fill(r.q,step*73+i);Fill(r.a,step*79+i);Fill(r.b,step*83+i);Fill(r.g,step*89+i);
            Check(FastllmCudaQwen4GatedDeltaRuleDecodeOutput(r.q,r.a,r.b,log,bias,norm,r.g,r.referenceState,r.referenceOut,keys,heads,1e-6f,1e-6f,false),"reference rejected");}
        Cuda(cudaGraphLaunch(exec,cudaStreamPerThread));Cuda(cudaDeviceSynchronize());
        for(auto &p:owned){Check(Bytes(p->state)==Bytes(p->referenceState),"state not bitwise");Check(Bytes(p->out)==Bytes(p->referenceOut),"output not bitwise");}
    }
    Cuda(cudaGraphExecDestroy(exec));Cuda(cudaGraphDestroy(graph));
    printf("PASS requests=%d value_heads=%d nodes=%zu state/output bitwise after three changed-input replays\n",count,heads,nodes);fflush(stdout);
}
// A verification graph outlives the request whose recurrent state it first sees.
static void CheckIndirectVerifyReplay() {
    const qwen4::GdnHeads heads{1, 2, 128, 128};
    constexpr int tokens = 2;
    Data qkv(FLOAT32, {1, tokens, 512}), alpha(FLOAT16, {1, tokens, 2}), beta(FLOAT16, alpha.dims);
    Data log(FLOAT32, {2}), bias(FLOAT32, {2}), core;
    Data states[2], checkpoints[2], updates[2];
    for (Data *d : {&qkv, &alpha, &beta, &log, &bias}) { Allocate(*d); Fill(*d, 5); }
    for (int i = 0; i < 2; ++i) {
        for (Data *d : {&states[i], &checkpoints[i], &updates[i]}) {
            d->dataType = FLOAT32;
            d->Resize(d == &updates[i] ? std::vector<int>{1, tokens, 2, 257} : std::vector<int>{1, 2, 128, 128});
            Allocate(*d);
        }
        Fill(states[i], 11 + i);
    }
    const size_t bytes = qwen4::BatchGdnSeqSpecBytes(1);
    std::vector<uint64_t> host((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    void *device = nullptr;
    Cuda(cudaMalloc(&device, bytes));
    std::vector<qwen4::GdnSeqCaptureRow> rows(1);
    auto bind = [&](int i) {
        rows[0] = {&states[i], &checkpoints[i], &updates[i], nullptr, nullptr, 0, tokens};
        if (!qwen4::FillBatchGdnSeqSpec(host.data(), rows, tokens, heads, FLOAT16, 0)) return false;
        Cuda(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
        return true;
    };
    auto run = [&] {
        Check(qwen4::TryBatchGdnSequenceCapture(qkv, alpha, beta, log, bias, rows, heads, core, device),
              "indirect GDN verification rejected");
    };
    if (FastllmCudaRuntimeArch() < 70) {
        Check(!bind(0), "unsupported request-independent GDN graph accepted");
        Cuda(cudaFree(device));
        puts("PASS unsupported indirect GDN verification rejected before capture");
        return;
    }
    Check(bind(1), "invalid second verification table");
    run(); Cuda(cudaDeviceSynchronize());
    const auto expected = Bytes(checkpoints[1]), expectedUpdates = Bytes(updates[1]), expectedCore = Bytes(core);
    Check(bind(0), "invalid first verification table");
    run(); Cuda(cudaDeviceSynchronize());
    const auto initial = Bytes(checkpoints[0]);
    Check(initial != expected, "reference requests indistinguishable");
    cudaGraph_t graph; cudaGraphExec_t exec;
    Cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    run();
    Cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    Cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    Check(bind(1), "invalid replacement verification table");
    for (Data *d : {&checkpoints[1], &updates[1], &core})
        Cuda(cudaMemsetAsync(d->cudaData, 0, d->GetBytes(), cudaStreamPerThread));
    Cuda(cudaGraphLaunch(exec, cudaStreamPerThread)); Cuda(cudaStreamSynchronize(cudaStreamPerThread));
    Check(Bytes(checkpoints[1]) == expected && Bytes(updates[1]) == expectedUpdates && Bytes(core) == expectedCore,
          "verification graph lost the replacement request");
    Check(Bytes(checkpoints[0]) == initial, "verification graph overwrote the previous checkpoint");
    Cuda(cudaGraphExecDestroy(exec)); Cuda(cudaGraphDestroy(graph)); Cuda(cudaFree(device));
    puts("PASS indirect GDN verification replay with replaced request buffers");
}

int main() {
    try {
        FastllmCudaSetDevice(0);
        CheckIndirectVerifyReplay();
        for (int count : {1, 2, 3, 4, 7, 33, 64, 97})
            Case(count, count <= 4 ? 48 : 6);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
