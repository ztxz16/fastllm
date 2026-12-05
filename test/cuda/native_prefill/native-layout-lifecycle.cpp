#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cuda/fastllm-cuda-nvfp4-fused.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <cstdio>
using namespace fastllm;
void require(bool v,const char*s){if(!v)throw std::runtime_error(s);}
void checkGateDestination(Data &weight) {
    const int k = weight.dims[1], width = weight.dims[0] / 2;
    Data gate, middle, bias;
    gate.dataType = FLOAT16;
    gate.dataDevice = DataDevice::CUDA;
    gate.dataDeviceIds = {0};
    for (int rows : {1, 3, 8, 9, 16, 17, 33, 64, 65}) {
        std::vector<float> inputs(rows * k);
        for (int i = 0; i < rows * k; ++i) inputs[i] = (1 + (i / k) % 2) * .125f;
        Data input(FLOAT16, {rows, k}, inputs);
        input.ToDevice(DataDevice::CUDA, {0}, true);
        gate.Resize({rows, width});
        require(CudaNvfp4LinearSwigluBlock(input, weight, bias, middle, gate), "first-use or resized gate fell back");
        require(gate.expansionBytes >= size_t(rows) * width * sizeof(half), "undersized gate destination");
        std::vector<half> values(rows * width);
        FastllmCudaCopyFromDeviceToHost(values.data(), gate.cudaData, values.size() * sizeof(half));
        for (int i = 0; i < rows * width; ++i) {
            float expected = (i / width) % 2 ? 2304.f : 576.f;
            require(__half2float(values[i]) == expected, "native gate value");
        }
    }
}
int main(){
 FastllmCudaSetDevice(0);SetDeviceMap({{"cuda",1}});
 int N=256,K=256,M=3;size_t bytes=size_t(N)*K*12/16,codes=size_t(N)*K/2,scales=size_t(N)*K/16;
 Data w(DataType::NVFP4_BLOCK_16,{N,K});w.blockM=16;w.blockK=1;w.scales={1.f};w.isModelWeight=true;w.Allocate(false);
 memset(w.cpuData,0,bytes);memset(w.cpuData,0x21,codes);memset(w.cpuData+codes,0x38,scales);float global=128;memcpy(w.cpuData+codes+scales,&global,4);
 w.ToDevice(DataDevice::CUDA,{0},true);w.cudaNativeNvfp4Layout=true;w.IsRepacked=true;
 Data copy(w);require(copy.cudaNativeNvfp4Layout && copy.IsRepacked,"copy marker");require(copy.blockM==16 && copy.blockK==1,"copy metadata");
 Data input(DataType::FLOAT16,{M,K},std::vector<float>(M*K,.125f));input.ToDevice(DataDevice::CUDA,{0},true);
 Data output(DataType::FLOAT16,{M,N});output.dataDevice=DataDevice::CUDA;output.dataDeviceIds={0};output.Allocate(false);Data bias;
 require(FastllmCudaTryNativeNvfp4Linear(input,copy,bias,output,M,K,N),"native copy linear");
 std::vector<half>got(M*N);FastllmCudaCopyFromDeviceToHost(got.data(),output.cudaData,got.size()*2);for(half x:got)require(__half2float(x)==24.f,"native copy value");
 require(!FastllmCudaNativeNvfp4LayoutFusedCanRun(input,copy,bias,input,false),"alias CanRun");
 checkGateDestination(copy);
 copy.ToDevice(DataDevice::CPU,{0},true);require(!copy.cudaNativeNvfp4Layout && !copy.IsRepacked,"CPU restore marker");
 std::vector<uint8_t>raw(bytes);for(size_t i=0;i<size_t(N)*K/16;i++){memset(raw.data()+i*12,0x21,8);float one=1;memcpy(raw.data()+i*12+8,&one,4);}
 require(!memcmp(copy.cpuData,raw.data(),bytes),"CPU restore bytes");require(w.cudaNativeNvfp4Layout,"copy changed source");
 w.Reshape({128,512});require(!w.cudaNativeNvfp4Layout && !w.IsRepacked,"reshape marker");w.ToDevice(DataDevice::CPU,{0},true);require(!memcmp(w.cpuData,raw.data(),bytes),"reshape raw bytes");
 copy.FreeSpace();require(!copy.cudaNativeNvfp4Layout,"free marker");puts("copy, native dispatch, alias rejection, CPU restore, reshape and free passed");
}
