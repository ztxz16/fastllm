#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "devices/cuda/fastllm-dflash-graph.h"
#define FASTLLM_CUDA_NO_MALLOC_CHECK_MACRO
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "utils/utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace fastllm;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
#define CUDA(x) CHECK((x) == cudaSuccess)

static float roundHalf(float x) { return half_to_float(float_to_half(x)); }
static float qvalue(int h, int t, int d) {
    return roundHalf(float((h*37+t*19+d*11)%127-63)/80.f);
}
static float kvalue(int h, int t, int d) {
    return roundHalf(float((h*17+t*23+d*7)%109-54)/80.f);
}
static float vvalue(int h, int t, int d) {
    return roundHalf(float((h*13+t*31+d*17)%113-56)/96.f);
}

template<class F> static void init(Data &x, int heads, int rows, int capacity, int device, F value) {
    x.Expansion({heads,capacity,128});
    x.Resize({heads,rows,128});
    auto *host=(uint16_t*)x.cpuData;
    std::fill_n(host,x.expansionBytes/2,float_to_half(NAN));
    for(int h=0;h<heads;h++) for(int t=0;t<rows;t++) for(int d=0;d<128;d++)
        host[h*x.strides[0]+t*128+d]=float_to_half(value(h,t,d));
    x.ToDevice(DataDevice::CUDA,{device},true);
}

static std::vector<float> read(Data &x) {
    std::vector<uint16_t> raw(x.Count(0));
    FastllmCudaCopyFromDeviceToHost(raw.data(),x.cudaData,raw.size()*2);
    std::vector<float> result(raw.size());
    for(size_t i=0;i<raw.size();i++) result[i]=half_to_float(raw[i]);
    return result;
}

static void runCase(int queries,int cached,int runtime,int window,int group,int kvHeads,int device) {
    const int heads=group*kvHeads,keys=cached+queries;
    Data q(FLOAT16),k(FLOAT16),v(FLOAT16),o(FLOAT16);
    init(q,heads,queries,queries,device,qvalue);
    init(k,kvHeads,keys,keys+17,device,kvalue);
    init(v,kvHeads,keys,keys+37,device,vvalue);
    o.Resize({heads,queries,128});o.dataDevice=CUDA;o.dataDeviceIds={device};o.Allocate();
    const float scale=1.f/std::sqrt(128.f);
    auto launch=[&] { CHECK(FastllmCudaDFlashAttention(q,k,v,o,group,scale,runtime,window)); };
    setenv("FASTLLM_DFLASH_ATTENTION","0",1);launch(); auto baseline=read(o);
    setenv("FASTLLM_DFLASH_ATTENTION","1",1);launch(); auto actual=read(o);
    // The default must select the same implementation as explicit opt-in,
    // including unsupported shapes that fall back to cuBLAS.
    unsetenv("FASTLLM_DFLASH_ATTENTION");launch(); auto automatic=read(o);
    CHECK(automatic == actual);
    // Capture fixed pointers, then poison the output before each replay.
    setenv("FASTLLM_DFLASH_ATTENTION","1",1);
    CUDA(cudaDeviceSynchronize());
    cudaGraph_t graph; cudaGraphExec_t executable;
    CUDA(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA(cudaStreamEndCapture(cudaStreamPerThread,&graph));
    CUDA(cudaGraphInstantiateWithFlags(&executable,graph,0));
    for(int repeat=0;repeat<3;repeat++) {
        CUDA(cudaMemsetAsync(o.cudaData,255,o.GetBytes(),cudaStreamPerThread));
        CUDA(cudaGraphLaunch(executable,cudaStreamPerThread));
        CHECK(read(o)==actual);
    }
    CUDA(cudaGraphExecDestroy(executable));CUDA(cudaGraphDestroy(graph));
    double sqError=0,baseSqError=0,sqRef=0,maxError=0,baseMax=0;
    for(int h=0;h<heads;h++) for(int t=0;t<queries;t++) {
        int lo=std::max(0,cached+t-window+1),hi=std::min(cached+runtime,cached+t+window);
        std::vector<double> scores(hi-lo);double maxScore=-INFINITY,sum=0;
        for(int j=lo;j<hi;j++) {
            double dot=0;for(int d=0;d<128;d++) dot+=double(qvalue(h,t,d))*kvalue(h/group,j,d);
            scores[j-lo]=dot*scale;maxScore=std::max(maxScore,scores[j-lo]);
        }
        for(double &s:scores){s=std::exp(s-maxScore);sum+=s;}
        for(int d=0;d<128;d++) {
            double ref=0;for(int j=lo;j<hi;j++) ref+=scores[j-lo]*vvalue(h/group,j,d);ref/=sum;
            size_t i=((size_t)h*queries+t)*128+d;
            CHECK(std::isfinite(actual[i]) && std::isfinite(baseline[i]));
            double e=actual[i]-ref,b=baseline[i]-ref;
            sqError+=e*e;baseSqError+=b*b;sqRef+=ref*ref;
            maxError=std::max(maxError,std::abs(e));baseMax=std::max(baseMax,std::abs(b));
        }
    }
    double rrms=std::sqrt(sqError/std::max(sqRef,1.e-20));
    printf("CASE q=%d cached=%d runtime=%d window=%d group=%d kvh=%d rrms=%.8g max=%.8g base_rrms=%.8g base_max=%.8g\n",
        queries,cached,runtime,window,group,kvHeads,rrms,maxError,std::sqrt(baseSqError/std::max(sqRef,1.e-20)),baseMax);
    // Periodic, signed V can make the reference almost zero after a long
    // window. Use an absolute + relative RMS bound rather than dividing
    // FP16 rounding noise by an arbitrarily small reference norm.
    const double elements=actual.size();
    CHECK(std::sqrt(sqError/elements)<1.e-5+0.003*std::sqrt(sqRef/elements));
    CHECK(maxError<0.001);
}

// One executable must follow both a resized request and a different request.
static void testDynamicGraph(int device, bool cpuReference) {
    constexpr int heads=8, kvHeads=2, rows=8, window=2048, active=6;
    if (!FastllmCudaDFlashGraphAttentionSupported(heads,kvHeads,rows,window)) return;
    const float scale=1.f/std::sqrt(128.f);
    Data q(FLOAT16), pk(FLOAT16), pv(FLOAT16), output(BFLOAT16), scratch(INT8), view(INT8);
    init(q,heads,rows,rows,device,qvalue);
    init(pk,kvHeads,rows,rows,device,kvalue);
    init(pv,kvHeads,rows,rows,device,vvalue);
    for (auto *d : {&view,&scratch,&output}) {d->dataDevice=CUDA;d->dataDeviceIds={device};}
    view.Resize({(int)sizeof(FastllmDFlashKvView)});view.Allocate(false);
    auto launch=[&] { FastllmCudaDFlashGraphAttention(q,pk,pv,
        static_cast<const FastllmDFlashKvView*>(view.cudaData),scratch,output,active,window,scale); };
    cudaGraph_t graph; cudaGraphExec_t exec;
    std::vector<std::unique_ptr<Data>> live;
    for (int cached : {1,127,128,519,520,888,889,2047,2600,35}) {
        const int keys=cached+rows;
        auto &k=*live.emplace_back(new Data(FLOAT16));
        auto &v=*live.emplace_back(new Data(FLOAT16));
        init(k,kvHeads,keys,keys+17,device,[&](int h,int t,int d){return kvalue(h,t<cached?t:t-cached,d);});
        init(v,kvHeads,keys,keys+33,device,[&](int h,int t,int d){return vvalue(h,t<cached?t:t-cached,d);});
        FastllmDFlashKvView meta{k.cudaData,v.cudaData,(int)k.strides[0],(int)v.strides[0],cached};
        CUDA(cudaMemcpy(view.cudaData,&meta,sizeof(meta),cudaMemcpyHostToDevice));
        std::vector<float> expected(heads * rows * 128);
        if (cpuReference) {
            // Volta's eager cuBLAS path accumulates in FP16. Compare the graph's
            // FP32 reductions against the masked attention definition directly.
            for (int h = 0; h < heads; ++h) for (int t = 0; t < rows; ++t) {
                const int begin = std::max(0, cached + t - window + 1), end = cached + active;
                std::vector<double> scores(end - begin);
                for (int j = begin; j < end; ++j) {
                    int pos = j < cached ? j : j - cached;
                    for (int d = 0; d < 128; ++d)
                        scores[j-begin] += qvalue(h,t,d) * kvalue(h/(heads/kvHeads),pos,d) * scale;
                }
                const double hi = *std::max_element(scores.begin(), scores.end());
                double den = 0;
                for (double &s : scores) { s = std::exp(s-hi); den += s; }
                for (int d = 0; d < 128; ++d) {
                    double acc = 0;
                    for (int j = begin; j < end; ++j)
                        acc += scores[j-begin] * vvalue(h/(heads/kvHeads),j < cached ? j : j-cached,d);
                    expected[(h*rows+t)*128+d] = roundHalf(acc/den);
                }
            }
        } else {
            Data ref(FLOAT16);ref.dataDevice=CUDA;ref.dataDeviceIds={device};ref.Resize({heads,rows,128});ref.Allocate();
            CHECK(FastllmCudaDFlashAttention(q,k,v,ref,heads/kvHeads,scale,active,window));
            expected=read(ref);
        }
        // Poison the proposal slots: replay must append K and V to the current address.
        for (Data *d : {&k,&v}) for(int h=0;h<kvHeads;++h)
            CUDA(cudaMemsetAsync(static_cast<uint16_t*>(d->cudaData)+h*d->strides[0]+cached*128,0xff,
                                 rows*128*2,cudaStreamPerThread));
        if (cached==1) {
            launch();CUDA(cudaDeviceSynchronize());
            CUDA(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
            launch();CUDA(cudaStreamEndCapture(cudaStreamPerThread,&graph));
            CUDA(cudaGraphInstantiateWithFlags(&exec,graph,0));
        }
        CUDA(cudaGraphLaunch(exec,cudaStreamPerThread));
        std::vector<__nv_bfloat16> got(heads*rows*128);
        FastllmCudaCopyFromDeviceToHost(got.data(),output.cudaData,got.size()*2);
        for(int t=0;t<rows;++t) for(int h=0;h<heads;++h) for(int d=0;d<128;++d) {
            float a=float(got[(t*heads+h)*128+d]),b=float(__float2bfloat16(expected[(h*rows+t)*128+d]));
            if (cpuReference) {
                CHECK(std::abs(a-b)<=1.e-4f+std::abs(b)*0.008f);
            } else {
                CHECK(a == b);
            }
        }
    }
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));
    puts("PASS single DFlash attention graph across growth, trim, address and request changes");
}

// Use independent single-request attention as the reference. Change all three
// cache addresses and lengths between replays, including different split counts.
static void testBatchedProposalGraph(int device, int heads) {
    constexpr int batch = 3, rows = 8, kvHeads = 2, window = 2048;
    if (!FastllmCudaDFlashGraphAttentionSupported(heads, kvHeads, rows, window)) return;
    const float scale = 1.f / std::sqrt(128.f);
    Data q(FLOAT16), k(FLOAT16), v(FLOAT16), meta(INT8), scratch(INT8), out(BFLOAT16);
    init(q, heads, batch * rows, batch * rows, device, qvalue);
    init(k, kvHeads, batch * rows, batch * rows, device, kvalue);
    init(v, kvHeads, batch * rows, batch * rows, device, vvalue);
    for (Data *d : {&meta, &scratch, &out}) { d->dataDevice = CUDA; d->dataDeviceIds = {device}; }
    meta.Resize({batch * int(sizeof(FastllmDFlashKvView))});
    meta.Allocate(false);
    auto run = [&] {
        FastllmCudaDFlashGraphAttention(q, k, v, (const FastllmDFlashKvView *)meta.cudaData,
                                        scratch, out, rows, window, scale, batch);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    for (int pass = 0; pass < 2; ++pass) {
        const int lengths[] = {127, 520, 2090};
        std::vector<std::unique_ptr<Data>> caches;
        std::vector<FastllmDFlashKvView> views;
        std::vector<std::vector<float>> expected;
        for (int b = 0; b < batch; ++b) {
            int n = lengths[(b + pass) % batch];
            Data query(FLOAT16), reference(FLOAT16);
            init(query, heads, rows, rows, device, [&](int h,int t,int d){return qvalue(h,b*rows+t,d);});
            auto &key = *caches.emplace_back(new Data(FLOAT16));
            auto &value = *caches.emplace_back(new Data(FLOAT16));
            auto position = [&](int t){return t < n ? t + 13*b : b*rows + t-n;};
            init(key, kvHeads, n+rows, n+rows+5, device, [&](int h,int t,int d){return kvalue(h,position(t),d);});
            init(value, kvHeads, n+rows, n+rows+11, device, [&](int h,int t,int d){return vvalue(h,position(t),d);});
            reference.dataDevice=CUDA; reference.dataDeviceIds={device};
            reference.Resize({heads,rows,128}); reference.Allocate(false);
            CHECK(FastllmCudaDFlashAttention(query,key,value,reference,heads/kvHeads,scale,rows,window));
            expected.push_back(read(reference));
            views.push_back({key.cudaData,value.cudaData,int(key.strides[0]),int(value.strides[0]),n});
            for (Data *cache : {&key,&value}) for (int h=0; h<kvHeads; ++h)
                CUDA(cudaMemsetAsync((half*)cache->cudaData + h*cache->strides[0]+n*128,
                                     0xff,rows*128*sizeof(half),cudaStreamPerThread));
        }
        CUDA(cudaMemcpy(meta.cudaData,views.data(),views.size()*sizeof(views[0]),cudaMemcpyHostToDevice));
        if (pass == 0) {
            run(); CUDA(cudaDeviceSynchronize());
            CUDA(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
            run(); CUDA(cudaStreamEndCapture(cudaStreamPerThread,&graph));
            CUDA(cudaGraphInstantiateWithFlags(&exec,graph,0));
        }
        CUDA(cudaGraphLaunch(exec,cudaStreamPerThread));
        std::vector<__nv_bfloat16> got(batch*rows*heads*128);
        FastllmCudaCopyFromDeviceToHost(got.data(),out.cudaData,got.size()*sizeof(got[0]));
        for (int b=0;b<batch;++b) for (int t=0;t<rows;++t) for (int h=0;h<heads;++h) for (int d=0;d<128;++d) {
            float actual=float(got[((b*rows+t)*heads+h)*128+d]);
            float ref=float(__float2bfloat16(expected[b][(h*rows+t)*128+d]));
            CHECK(std::abs(actual-ref) <= 1.e-4f + std::abs(ref)*0.008f);
        }
    }
    CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(graph));
    puts("PASS batched DFlash proposal graph with changing request caches");
}

int main(int argc,char **argv) {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
        int device=argc>1?std::atoi(argv[1]):0;CUDA(cudaSetDevice(device));
        cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,device));
        const bool volta = prop.major == 7 && prop.minor == 0;
        if (!(volta || (prop.major == 7 && prop.minor == 5) || prop.major >= 8)) return 77;
        if (volta) CHECK(FastllmCudaDFlashGraphAttentionSupported(8, 2, 8, 2048));
        testBatchedProposalGraph(device, 8);
        testBatchedProposalGraph(device, 16); // Two Q32 tiles per request on SM75.
        testDynamicGraph(device, volta);
        if (volta) {
            puts("PASS DFlash attention SM70 graph");
            return 0; // The eager SM70 path remains cuBLAS.
        }
        // Capacity padding poisons all unused slots. These cases cover growing
        // caches, window crossing, and rollback represented by partial blocks.
        for(int q:{1,2,3,4,5,6,7,8,16}) for(int cached:{0,1,127,128,129,2047,2048,2177})
            runCase(q,cached,std::max(1,q-2),2048,4,2,device);
        for(int runtime:{1,3,8}) for(int window:{8,128,2048,4096})
            runCase(8,window+129,runtime,window,4,2,device);
        for(int group:{1,2,8})runCase(8,257,8,128,group,2,device);
        runCase(8, 65537, 8, 65600, 1, 1, device);
        // Unsupported query count goes through the complete baseline fallback.
        runCase(17,257,15,128,4,2,device);
        for(int q=1;q<=8;q++) for(int cached:{128,512,1024,2048,2559})
            runCase(q,cached,q,2048,4,8,device);
        CUDA(cudaDeviceSynchronize());printf("PASS DFlash attention SM75/SM80+ device=%d\n",device);
    } catch(const std::exception &e) {fprintf(stderr,"FAIL %s\n",e.what());return 1;}
    return 0; // Also valid when the sanitizer loader renames main for dlopen.
}
