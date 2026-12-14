#define CUDA_API_PER_THREAD_DEFAULT_STREAM 1
#include "fastllm.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace fastllm;
extern "C" bool FastllmCudaMatMulFloat32(const Data &,Data &,const Data &,Data &,int,int,int);
extern "C" bool FastllmCudaMatMulFloat16(const Data &,Data &,const Data &,Data &,int,int,int);
static void Require(bool ok){if(!ok)throw std::runtime_error("FP32 auxiliary bias cache regression");}

// A fresh view has no warmed bias slots. Capturing its first FP32 x FP16
// projection must not allocate a zero bias or copy an existing device bias.
static void CheckFp16WeightCapture() {
    constexpr int m = 256, k = 128;
    Data input(FLOAT32, {1, m}, std::vector<float>(m, .5f));
    Data weight(FLOAT16, {k, m}, std::vector<float>(k * m, .25f));
    Data bias(FLOAT32, {k}, std::vector<float>(k, 2.f)), empty, output(FLOAT32, {1, k});
    for (Data *d : {&input, &weight, &bias, &output}) d->ToDevice(CUDA, std::vector<int>{0});
    output.Allocate(false);
    for (bool withBias : {false, true}) {
        Data view;
        view.FakeFrom(weight, 0);
        view.Resize(weight.dims);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        Require(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        Require(FastllmCudaMatMulFloat16(input, view, withBias ? bias : empty, output, 1, m, k));
        Require(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess);
        Require(view.extraCudaData.empty() && view.extraCudaHalfData.empty());
        Require(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
        Require(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess);
        Require(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
        float values[k];
        Require(cudaMemcpy(values, output.cudaData, sizeof(values), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (float value : values) Require(value == (withBias ? 34.f : 32.f));
        Require(cudaGraphExecDestroy(exec) == cudaSuccess);
        Require(cudaGraphDestroy(graph) == cudaSuccess);
    }
}

int main(){
    int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    CheckFp16WeightCapture();
    for(int rows:{1,5,17})for(bool withBias:{false,true}){
        const int cols=128,outputs=128;
        Data input(FLOAT32,{rows,cols},std::vector<float>(rows*cols,.5f));
        Data weight(FLOAT32,{outputs,cols},std::vector<float>(outputs*cols,.25f));
        Data bias(FLOAT32),result(FLOAT32,{rows,outputs});
        if(withBias){bias.Resize({outputs});bias.Allocate(2.0f);}
        for(Data *d:{&input,&weight,&bias,&result})d->ToDevice(DataDevice::CUDA,std::vector<int>{0});
        result.Allocate(false);
        // The compact router can reserve these slots before declining.
        // FP32 Linear reads the bias directly and leaves the slots untouched.
        weight.extraCudaData.resize(7,nullptr);
        Require(FastllmCudaMatMulFloat32(input,weight,bias,result,rows,cols,outputs));
        Require(cudaDeviceSynchronize()==cudaSuccess);
        Require(weight.extraCudaData == std::vector<void *>(7, nullptr));
        result.ToDevice(DataDevice::CPU);
        for(int i=0;i<rows*outputs;++i)Require(std::fabs(reinterpret_cast<float*>(result.cpuData)[i]-(16.f+(withBias?2.f:0.f)))<1e-5f);
    }
    std::cout<<"FP32 BIAS CACHE PASS: reserved auxiliary slots, zero and explicit bias"<<std::endl;
}
