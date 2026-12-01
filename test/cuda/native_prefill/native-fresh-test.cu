#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include "native-test-runtime.cuh"
#include "fastllm-native-lowbit-prefill.cuh"
#include "fastllm-native-nvfp4-tma.cuh"
#define CK(call) do {auto e=(call);if(e){printf("CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 2;}}while(0)
int main(){
 using namespace fastllm_native_prefill;
 setenv("FASTLLM_CUDA_NATIVE_NVFP4_PREFILL","1",1);
 int badTotal=0;
 for(int mode:{1,2,0}){
  int M=1024,N=mode==1?34816:5120,K=mode==1?5120:17408,width=mode==1?N/2:N;
  half *x,*reference,*out;uint32_t *w;uint8_t *sf;float *global;
  CK(cudaMalloc(&x,size_t(M)*K*2));CK(cudaMalloc(&w,size_t(N)*K/2));CK(cudaMalloc(&sf,size_t(N)*K/16));CK(cudaMalloc(&global,4));CK(cudaMalloc(&reference,size_t(M)*width*2));CK(cudaMalloc(&out,size_t(M)*width*2));
  std::mt19937 rng(42);std::vector<uint32_t>hw(size_t(N)*K/8);for(auto &v:hw)v=rng();CK(cudaMemcpy(w,hw.data(),hw.size()*4,cudaMemcpyHostToDevice));std::vector<half>hx(size_t(M)*K);for(auto &v:hx)v=__float2half(float(int(rng()%2000)-1000)/1000);CK(cudaMemcpy(x,hx.data(),hx.size()*2,cudaMemcpyHostToDevice));std::vector<uint8_t>hs(size_t(N)*K/16);for(auto &v:hs)v=128+rng()%20;CK(cudaMemcpy(sf,hs.data(),hs.size(),cudaMemcpyHostToDevice));float alpha=32;CK(cudaMemcpy(global,&alpha,4,cudaMemcpyHostToDevice));
  std::vector<half>residual(size_t(M)*width);for(auto &v:residual)v=__float2half(float(int(rng()%2000)-1000)/1000);CK(cudaMemcpy(reference,residual.data(),residual.size()*2,cudaMemcpyHostToDevice));CK(cudaMemcpy(out,residual.data(),residual.size()*2,cudaMemcpyHostToDevice));
  setenv("FASTLLM_CUDA_NATIVE_NVFP4_TMA","1",1);
  setenv("FASTLLM_CUDA_NATIVE_NVFP4_FRESH","0",1);
  if(!Fp4(x,w,sf,global,nullptr,reference,M,N,N,K,mode))return 3;
  setenv("FASTLLM_CUDA_NATIVE_NVFP4_TMA","1",1);
  setenv("FASTLLM_CUDA_NATIVE_NVFP4_FRESH","1",1);
  if(mode != 0 && !Nvfp4TmaCanRun(M,N,K,mode)){puts("TMA image unavailable");return 4;}
  std::vector<uint8_t> nativeCodes(size_t(N)*K/2),nativeScales(size_t(N)*K/16);
  for(int row=0;row<N;row++)for(int group=0;group<K/16;group++){
   int r=row%64;
   for(int pair=0;pair<8;pair++){
    int word=(r%8)*16+(pair%4)*4+r/16,shift=(r%16>=8?8:0)+(pair>=4?4:0);
    uint32_t q=hw[(size_t(group)*(N/64)+row/64)*128+word];
    nativeCodes[size_t(row)*K/2+group*8+pair]=((q>>shift)&15)|(((q>>(shift+16))&15)<<4);
   }
   int t=((row&7)<<3)|((row&63)>>3),l=t&3,si=(row&~63)+(t&~3)+((l&1)<<1)+(l>>1);
   uint8_t raw=hs[size_t(group)*N+si];float value=__half2float(__ushort_as_half(uint16_t(raw)<<7))/128.f;
   size_t index=(size_t(row/128)*(K/64)+group/4)*512+(row%32)*16+((row%128)/32)*4+group%4;
   nativeScales[index]=__nv_fp8_e4m3(value).__x;
  }
  CK(cudaMemcpy(w,nativeCodes.data(),nativeCodes.size(),cudaMemcpyHostToDevice));CK(cudaMemcpy(sf,nativeScales.data(),nativeScales.size(),cudaMemcpyHostToDevice));
  setenv("FASTLLM_CUDA_NATIVE_NVFP4_FRESH","1",1);
  if(!Fp4(x,w,sf,global,nullptr,out,M,N,N,K,mode,true))return 5;
  CK(cudaDeviceSynchronize());
  std::vector<half>a(residual.size()),b(a.size());CK(cudaMemcpy(a.data(),reference,a.size()*2,cudaMemcpyDeviceToHost));CK(cudaMemcpy(b.data(),out,b.size()*2,cudaMemcpyDeviceToHost));int exact=0;int bad=0;float maxe=0;double se=0,sr=0;for(size_t i=0;i<a.size();i++){float v=__half2float(a[i]),u=__half2float(b[i]),e=fabs(v-u);exact+=memcmp(&a[i],&b[i],2)!=0;bad+=!std::isfinite(u)||e>.001f+.002f*fabs(v);maxe=fmax(maxe,e);se+=e*e;sr+=v*v;}printf("mode=%d bad=%d exact_mismatch=%d max_abs=%g rel_rms=%g\n",mode,bad,exact,maxe,sqrt(se/sr));badTotal+=bad;
  for(int small:{9,17,63,127,129,255,256,257,379,383,487,511,512,513,775,777,1023}) {
   CK(cudaMemcpy(out,residual.data(),residual.size()*2,cudaMemcpyHostToDevice));
   if(!Fp4(x,w,sf,global,nullptr,out,small,N,N,K,mode,true))return 9;
   CK(cudaDeviceSynchronize());CK(cudaMemcpy(b.data(),out,b.size()*2,cudaMemcpyDeviceToHost));
   int wrong=0,exactSmall=0;float maxSmall=0;
   for(size_t i=0;i<b.size();i++){
    float expected=__half2float(i<size_t(small)*width?a[i]:residual[i]);
    float actual=__half2float(b[i]),error=fabs(expected-actual);
    exactSmall+=expected!=actual;wrong+=!std::isfinite(actual)||(i<size_t(small)*width?error>.001f+.002f*fabs(expected):error!=0);
    maxSmall=fmax(maxSmall,error);
   }
   printf("padded mode=%d M=%d bad=%d exact_mismatch=%d max_abs=%g\n",mode,small,wrong,exactSmall,maxSmall);badTotal+=wrong;
  }
  if(Nvfp4TmaCanRun(128,N,K,mode) || Nvfp4TmaCanRun(M,N+128,K,mode))return 6;
  if(Fp4(x,w,sf,global,nullptr,out,127,N,N,K,mode))return 7;
  CK(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));bool captured=Fp4(x,w,sf,global,nullptr,out,M,N,N,K,mode);cudaGraph_t graph;CK(cudaStreamEndCapture(cudaStreamPerThread,&graph));CK(cudaGraphDestroy(graph));if(captured)return 8;
  if (mode == 1 || mode == 2) {
   // A zero bias selects the compensated cuBLASLt path with the same arithmetic.
   // Compare the entire output and preserve the untouched row after each tail.
   half *zeroBias;
   CK(cudaMalloc(&zeroBias, N * sizeof(half)));
   CK(cudaMemset(zeroBias, 0, N * sizeof(half)));
   for (int rows : {17, 24, 32, 33, 64, 65, 96, 127}) {
    const size_t count = size_t(rows) * width, bytes = (count + width) * sizeof(half);
    std::vector<half> expected(count + width), actual(count + width);
    CK(cudaMemcpy(reference, residual.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(out, residual.data(), bytes, cudaMemcpyHostToDevice));
    // Build the reference out of calls that fit both components in a single tile.
    int first = rows > 64 ? rows / 2 : rows;
    if (!Fp4(x,w,sf,global,zeroBias,reference,first,N,N,K,mode,true,true)) return 10;
    if (first < rows && !Fp4(x + size_t(first) * K,w,sf,global,zeroBias,
                             reference + size_t(first) * width,rows-first,N,N,K,mode,true,true)) return 10;
    if (!Fp4(x,w,sf,global,nullptr,out,rows,N,N,K,mode,true,true)) return 10;
    CK(cudaMemcpy(expected.data(), reference, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
    double error = 0, norm = 0;
    for (size_t i = 0; i < count; ++i) {
     const double ref = float(expected[i]), diff = float(actual[i]) - ref;
     error += diff * diff;
     norm += ref * ref;
    }
    if (!(error <= 1.e-8 * norm) ||
        memcmp(actual.data() + count, residual.data() + count, width * sizeof(half))) return 11;
   }
   CK(cudaFree(zeroBias));
  }
  for(void *p:{(void*)x,(void*)reference,(void*)out,(void*)w,(void*)sf,(void*)global})CK(cudaFree(p));
 }
 return badTotal?1:0;
}
