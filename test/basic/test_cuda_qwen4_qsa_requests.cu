#include "fastllm.h"
#include "models/qwen4_kvmem.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "utils/kernel_registry.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
using namespace fastllm;
static void Check(bool x,const char *s){if(!x)throw std::runtime_error(s);}
static void Cuda(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static float Half(float x){return __half2float(__float2half_rn(x));}
static std::vector<float> Random(size_t n,int seed,bool half=false){std::mt19937 r(seed);std::normal_distribution<float>d(0,.4);std::vector<float>x(n);for(auto &v:x){v=d(r);if(half)v=Half(v);}return x;}
// Independent E2M1 oracle: nearest magnitude with ties to an even code.
static constexpr float magnitudes[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static void PackBlock(const float *input, uint8_t *codes, uint8_t &scaleByte, float *decoded) {
    float amax = 0;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::abs(input[i]));
    const __nv_fp8_e4m3 scale(amax / 6);
    scaleByte = scale.__x;
    const float invScale = float(scale) ? 1.0f / float(scale) : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float v = std::abs(input[i]) * invScale;
        int best = 0;
        for (int j = 1; j < 8; ++j) {
            const float d = std::abs(v - magnitudes[j]), old = std::abs(v - magnitudes[best]);
            if (d < old || (d == old && !(j & 1))) best = j;
        }
        const unsigned code = best | (std::signbit(input[i]) ? 8 : 0);
        if (i % 2) codes[i / 2] |= code << 4;
        else codes[i / 2] = code;
        if (decoded) decoded[i] = std::copysign(magnitudes[best] * float(scale), input[i]);
    }
}
static size_t Fp4PageElements(const Data &d) {
    return d.dims.size() == 4 ? size_t(d.dims[1]) * d.dims[2] * d.dims[3] : d.dims.back();
}
static void RoundFp4(float *data, size_t count) {
    uint8_t codes[8], scale;
    for (size_t i = 0; i < count; i += 16) PackBlock(data + i, codes, scale, data + i);
}
// KVMem's device allocation only contains the current resident slots.
static void *CacheBacking(const Data &d) {
    auto *tier = Qwen4GetKvMem(d);
    if (!tier) return d.cudaData;
    return d.cudaData == tier->deviceKey ? tier->hostKey : tier->hostValue;
}
static void Upload(Data &d,const std::vector<float>&x){
    void *dst = CacheBacking(d);
    if (d.dataType == FLOAT16) {
        std::vector<half> values(x.size());
        std::transform(x.begin(), x.end(), values.begin(), [](float f) { return __float2half_rn(f); });
        Cuda(cudaMemcpy(dst, values.data(), values.size() * sizeof(half), cudaMemcpyDefault));
    }
    else if (d.dataType == FP4_E2M1) {
        const size_t page = Fp4PageElements(d);
        std::vector<uint8_t> bytes(x.size() / 16 * 9);
        for (size_t i = 0; i < x.size(); i += 16) {
            auto *p = bytes.data() + i / page * (page / 16 * 9);
            PackBlock(x.data() + i, p + i % page / 2, p[page / 2 + i % page / 16], nullptr);
        }
        Cuda(cudaMemcpy(dst, bytes.data(), bytes.size(), cudaMemcpyDefault));
    }
    else if (d.dataType == FP8_E4M3) {
        std::vector<__nv_fp8_e4m3> values(x.size());
        std::transform(x.begin(), x.end(), values.begin(), [](float f) { return __nv_fp8_e4m3(f); });
        Cuda(cudaMemcpy(dst, values.data(), values.size(), cudaMemcpyDefault));
    }
    else Cuda(cudaMemcpy(dst, x.data(), x.size() * sizeof(float), cudaMemcpyDefault));
}
static void Allocate(Data &d){d.ToDevice(CUDA,{0},false);d.Allocate(false);}
static double Compare(Data &d,const std::vector<float>&ref,double tolerance,const char *name){
    std::vector<float>x(ref.size());
    const Data &storage = d.isPagedKVCache ? *d.pagedKVCacheData : d;
    std::vector<float> physical(d.isPagedKVCache ? storage.Count(0) : ref.size());
    const void *src = CacheBacking(storage);
    if (src != storage.cudaData) Cuda(cudaDeviceSynchronize());
    auto read = [&](auto scalar) {
        using T = decltype(scalar);
        std::vector<T> values(physical.size());
        Cuda(cudaMemcpy(values.data(), src, values.size() * sizeof(T), cudaMemcpyDefault));
        std::transform(values.begin(), values.end(), physical.begin(), [](T f) { return float(f); });
    };
    if (storage.dataType == FP4_E2M1) {
        const size_t page = Fp4PageElements(storage);
        std::vector<uint8_t> bytes(physical.size() / 16 * 9);
        Cuda(cudaMemcpy(bytes.data(), src, bytes.size(), cudaMemcpyDefault));
        for (size_t i = 0; i < physical.size(); ++i) {
            const auto *p = bytes.data() + i / page * (page / 16 * 9);
            const unsigned code = p[i % page / 2] >> (4 * (i % 2));
            __nv_fp8_e4m3 scale;
            scale.__x = p[page / 2 + i % page / 16];
            physical[i] = (code & 8 ? -1 : 1) * magnitudes[code & 7] * float(scale);
        }
    } else if (storage.dataType == FP8_E4M3) read(__nv_fp8_e4m3{});
    else if (storage.dataType == FLOAT16) read(half{});
    else read(float{});
    if (d.isPagedKVCache) {
        const int dim = d.dims[2], heads = d.dims[0], capacity = ref.size()/heads/dim;
        for (int h = 0; h < heads; ++h) for (int t = 0; t < capacity; ++t) {
            const size_t row = size_t(d.pageIndex[t / d.pageLen]) * d.pageLen + t % d.pageLen;
            std::copy_n(physical.data() + (row * heads + h) * dim, dim, x.data() + (size_t(h) * capacity + t) * dim);
        }
    } else x.swap(physical);
    double err=0,energy=0,maximum=0;
    for(size_t i=0;i<x.size();++i){Check(std::isfinite(x[i]),"nonfinite output");double e=x[i]-ref[i];err+=e*e;energy+=double(ref[i])*ref[i];maximum=std::max(maximum,std::abs(e));}
    double l2=std::sqrt(err/std::max(1e-20,energy));
    if(l2>tolerance&&maximum>2e-6){fprintf(stderr,"%s L2=%g max=%g\n",name,l2,maximum);throw std::runtime_error(name);}return l2;
}
static std::vector<float> NormRope(const float *src,int dim,const std::vector<float>&weight,
        int position,int rotary,bool half){
    float sum=0;for(int d=0;d<dim;++d)sum+=src[d]*src[d];
    float scale=1/std::sqrt(sum/dim+1e-6f);std::vector<float>x(dim),out(dim);
    for(int d=0;d<dim;++d){x[d]=src[d]*scale*weight[d];if(half)x[d]=Half(x[d]);}
    out=x;
    for(int d=0;d<rotary/2;++d){float angle=position/std::pow(1000000.f,float(2*d)/rotary);float sn=std::sin(angle),cs=std::cos(angle);out[d]=x[d]*cs-x[d+rotary/2]*sn;out[d+rotary/2]=x[d]*sn+x[d+rotary/2]*cs;}
    if(half)for(auto &v:out)v=Half(v);return out;
}
struct Request {
    PagedCacheManager keyPool,valuePool;
    Data key{FLOAT16},value{FLOAT16},tail{FLOAT32},tailPos{FLOAT32},blocks{FLOAT32},pos{FLOAT32},meta{INT32},scores{FLOAT32},selected{INT32},capture{FLOAT32};
    std::vector<float> k,v,t,p,b;
    int rows,valid,previous,kcap,vcap,bcap,start;
};
enum class GraphMode { Direct, Indirect, Indexed };

static void Case(int count, int sequence, int heads, int kh, int dim, int ih, int id, int ratio, int budget,
                 bool paged = false, int initialLength = -1, bool pagedDecode = false,
                 DataType cacheType = FLOAT16, int resident = 0, GraphMode mode = GraphMode::Direct,
                 bool receive = false) {
    const bool indirect = mode != GraphMode::Direct;
    const bool forceIndexed = mode == GraphMode::Indexed;
    PagedCacheManager sharedKeys, sharedValues;
    const int rotary=std::min(64,id);std::vector<std::unique_ptr<Request>> owned;
    std::vector<FastllmCudaQwen4QSARequest> requests;int total=0;
    auto cache=[&](Data &d,int heads,int capacity,int previous,int width){d.Expansion({heads,capacity,width});d.Resize({heads,previous,width});d.ToDevice(CUDA,{0},false);d.Allocate(false);};
    for(int i=0;i<count;++i){owned.emplace_back(new Request);auto &r=*owned.back();r.rows=pagedDecode?1:sequence+(i%3);r.valid=pagedDecode?1:r.rows-(i%2);r.previous=(initialLength<0?budget+17:initialLength)+i*3;r.kcap=r.previous+3*r.rows+17;r.vcap=r.kcap+11;r.bcap=(r.kcap+ratio-1)/ratio;r.start=total;total+=r.rows;
        for (auto *d : {&r.key, &r.value}) { d->dataType = cacheType; d->UpdateUnitSize(); }
        if (resident) {
            Check(!paged && kh == 1, "tiered test geometry");
            KvMemConfig cfg;
            cfg.enabled = true;
            cfg.maxTokens = r.kcap;
            cfg.residentTokens = resident;
            cfg.hostBytes = 1ULL << 30;
            auto tier = std::make_shared<Qwen4KvMem>(cfg, cacheType, kh, dim, 0);
            tier->Attach(r.key, r.value, tier);
            r.key.Resize({kh, r.previous, dim});
            r.value.Resize(r.key.dims);
            r.kcap = r.vcap = tier->capacity;
            r.bcap = (r.kcap + ratio - 1) / ratio;
        } else {
            cache(r.key,kh,r.kcap,r.previous,dim);cache(r.value,kh,r.vcap,r.previous,dim);
        }
        r.tail.Resize({ratio,id});r.tailPos.Resize({ratio});r.blocks.Expansion({r.bcap,id});r.blocks.Resize({r.previous/ratio,id});r.pos.Resize({1,r.rows});r.meta.Resize({pagedDecode ? FastllmQwen4PagedDecodeMeta::words : 2});r.scores.Resize({r.rows,r.bcap});r.selected.Resize({r.rows,budget/ratio});r.capture.Resize({r.rows,id});
        for(Data*d:{&r.tail,&r.tailPos,&r.blocks,&r.pos,&r.meta,&r.scores,&r.selected,&r.capture})Allocate(*d);
        r.k=Random(size_t(kh)*r.kcap*dim,11+i,true);r.v=Random(size_t(kh)*r.vcap*dim,29+i,true);r.t=Random(ratio*id,47+i);r.p.resize(ratio);for(int j=0;j<ratio;++j)r.p[j]=r.previous-r.previous%ratio+j;r.b=Random(r.bcap*id,67+i);
        if (cacheType == FP8_E4M3) for (auto *v : {&r.k, &r.v})
            for (float &f : *v) f = float(__nv_fp8_e4m3(f));
        if (cacheType == FP4_E2M1) for (auto *v : {&r.k, &r.v}) RoundFp4(v->data(), v->size());
        Upload(r.key,r.k);Upload(r.value,r.v);
        if (auto *tier = Qwen4GetKvMem(r.key)) {
            Check(tier->StagePrefix(tier->deviceKey, tier->deviceValue, tier->resident), "seed hot slots");
        }
        Upload(r.tail,r.t);Upload(r.tailPos,r.p);Upload(r.blocks,r.b);
        if(paged){auto convert=[&](Data &d,PagedCacheManager &pool,const std::vector<float>&x,int capacity){const int pageLen=pagedDecode?16:13,pages=((pagedDecode?r.vcap:capacity)+pageLen-1)/pageLen;
            pool.dataType=cacheType;pool.UpdateUnitSize();pool.pageLen=pageLen;pool.Resize({pages+3,pageLen,kh,dim});Allocate(pool);pool.SetMaxPages(pages+3);
            d.FreeSpace();d.isPagedKVCache=true;d.pagedKVCacheData=&pool;d.pageLen=pageLen;d.pageIndex.resize(pages);for(int j=0;j<pages;++j)d.pageIndex[j]=pages+1-j;pool.Pick(d.pageIndex);
            std::vector<float>physical(pool.Count(0),.125f);for(int h=0;h<kh;++h)for(int t=0;t<capacity;++t)for(int k=0;k<dim;++k)physical[((size_t(d.pageIndex[t/pageLen])*pageLen+t%pageLen)*kh+h)*dim+k]=x[(size_t(h)*capacity+t)*dim+k];Upload(pool,physical);
            // FreeSpace preserves the old expanded cache's direct allocation
            // policy. The replacement page table belongs to the CUDA pool.
            d.directMemory=false;
            d.cudaData=FastllmCudaMalloc(pages*4);Cuda(cudaMemcpy(d.cudaData,d.pageIndex.data(),pages*4,cudaMemcpyHostToDevice));};
            convert(r.key,r.keyPool,r.k,r.kcap);convert(r.value,r.valuePool,r.v,r.vcap);}
        requests.push_back({&r.key,&r.value,&r.tail,&r.tailPos,&r.blocks,&r.pos,&r.meta,&r.scores,&r.selected,&r.capture,r.rows});
    }
#ifndef USE_ROCM
    if (!paged && !resident && count == 1) {
        std::vector<uint8_t> pack(qwen4::BatchQsaPackBytes(count));
        auto layoutFor = [&](Data &capture) {
            auto replacement = requests;
            replacement.front().rawKeyCapture = &capture;
            int cap, layout, pageLength;
            bool allowTC;
            Check(qwen4::FillBatchQsaPack(pack.data(), replacement, kh, dim, id, ratio, budget,
                                          0, cap, layout, pageLength, allowTC), "replacement QSA pack");
            return layout;
        };
        Data storage(FLOAT32, {total * id + 1}), unaligned(FLOAT32, {total, id});
        Allocate(storage);
        unaligned.FakeFrom(storage, sizeof(float));
        const bool changesKernel = cacheType == FLOAT16 && total == 1 && FastllmCudaRuntimeArch() == 75;
        Check((layoutFor(owned.front()->capture) != layoutFor(unaligned)) == changesKernel,
              "QSA graph signature after capture buffer replacement");
    }
#endif
    Data pagedMeta(INT32);
    if (pagedDecode && count > 1) {
        // Give every request distinct, noncontiguous pages in the same pool,
        // as production serving does. Keep their page tables independent.
        int pages = 0;
        for (auto &p : owned) pages += p->keyPool.maxPages;
        for (auto *pool : {&sharedKeys,&sharedValues}) {
            pool->dataType=cacheType; pool->UpdateUnitSize(); pool->pageLen=owned[0]->key.pageLen;
            pool->Resize({pages,pool->pageLen,kh,dim}); Allocate(*pool); pool->SetMaxPages(pages);
        }
        int base = 0;
        for (auto &p : owned) {
            for (auto *d : {&p->key,&p->value}) {
                auto &src=*d->pagedKVCacheData;
                auto &dst=d==&p->key ? sharedKeys : sharedValues;
                Cuda(cudaMemcpy((uint8_t*)dst.cudaData+size_t(base) * (dst.GetBytes() / dst.dims[0]),
                    src.cudaData,src.GetBytes(),cudaMemcpyDeviceToDevice));
                src.ReleasePageIndices(d->pageIndex);
                for (int &id : d->pageIndex) id += base;
                dst.Pick(d->pageIndex); d->pagedKVCacheData=&dst;
                Cuda(cudaMemcpy(d->cudaData,d->pageIndex.data(),d->pageIndex.size()*sizeof(int),cudaMemcpyHostToDevice));
            }
            base+=p->keyPool.maxPages;
        }
        pagedMeta.Resize({count,FastllmQwen4PagedDecodeMeta::batchStride}); Allocate(pagedMeta);
    }
    Data qg(FLOAT16,{1,total,2*heads*dim}),key(FLOAT16,{1,total,kh*dim}),value(FLOAT16,key.dims),index(FLOAT16,{1,total,(ih+1)*id}),qn(FLOAT32,{dim}),kn(FLOAT32,{dim}),iqn(FLOAT32,{id}),ikn(FLOAT32,{id}),output(FLOAT16);
    auto qw=Random(dim,101),kw=Random(dim,107),iqw=Random(id,109),ikw=Random(id,113);
    for(auto*v:{&qw,&kw,&iqw,&ikw})for(auto &x:*v)x+=1;
    for(Data*d:{&qg,&key,&value,&index,&qn,&kn,&iqn,&ikn})Allocate(*d);
    Upload(qn,qw);Upload(kn,kw);Upload(iqn,iqw);Upload(ikn,ikw);
    std::vector<float> qv,kv,vv,iv;
    // Emulate a peer selecting the first complete blocks plus the causal
    // tail. Deliberately disagree with the local scores on every replay.
    Data peer(INT32);
    FastllmQwen4QsaExchange exchange;
    if (receive) {
        Check(!indirect && resident && initialLength > budget, "peer QSA geometry");
        peer.Resize({total, budget + ratio - 1});
        Allocate(peer);
        exchange.receive = true;
        exchange.broadcast = [&](Data &ids) {
            Check(ids.GetBytes() == peer.GetBytes(), "peer QSA payload size");
            Cuda(cudaMemcpyAsync(ids.cudaData, peer.cudaData, ids.GetBytes(), cudaMemcpyDeviceToDevice,
                                 cudaStreamPerThread));
        };
    }
    auto inputs=[&](int seed){qv=Random(qg.Count(0),seed,true);kv=Random(key.Count(0),seed+2,true);vv=Random(value.Count(0),seed+4,true);iv=Random(index.Count(0),seed+6,true);Upload(qg,qv);Upload(key,kv);Upload(value,vv);Upload(index,iv);
        for(auto &p:owned){auto&r=*p;std::vector<float>positions(r.rows);for(int j=0;j<r.rows;++j)positions[j]=r.previous+j;Upload(r.pos,positions);
            if (receive) {
                const int width = budget + ratio - 1;
                std::vector<int> ids(r.rows * width, -1);
                for (int row = 0; row < r.rows; ++row) {
                    const int end = r.previous + row + 1;
                    auto dst = ids.begin() + row * width;
                    std::iota(dst, dst + budget, 0);
                    std::iota(dst + budget, dst + budget + end % ratio, end - end % ratio);
                }
                Cuda(cudaMemcpy(static_cast<int *>(peer.cudaData) + r.start * width, ids.data(),
                                ids.size() * sizeof(int), cudaMemcpyHostToDevice));
            }
            if (pagedDecode) {
                const auto meta = FastllmQwen4PagedDecodeMeta::ForToken(r.previous,budget,ratio);
                Cuda(cudaMemcpy(r.meta.cudaData,&meta,sizeof(meta),cudaMemcpyHostToDevice));
            } else {
                int32_t meta[]={r.previous,r.valid};
                Cuda(cudaMemcpy(r.meta.cudaData,meta,sizeof(meta),cudaMemcpyHostToDevice));
            }
        }
    };
    Data pack(INT8);
    int capacity = 0;
    bool dense = false;
    if (indirect) {
        std::vector<uint8_t> host(qwen4::BatchQsaPackBytes(count));
        int layout, pageLength;
        bool allowTC;
        Check(qwen4::FillBatchQsaPack(host.data(), requests, kh, dim, id, ratio, budget,
                                      0, capacity, layout, pageLength, allowTC, forceIndexed), "indirect QSA pack");
        dense = (layout & (1 << 6)) != 0;
        const bool fits = std::all_of(requests.begin(), requests.end(), [=](const auto &r) {
            return r.key->dims[1] + r.rows <= budget;
        });
        Check(dense == (!forceIndexed && FastllmCudaRuntimeArch() >= 70 && fits), "short QSA layout");
        pack.Resize({int(host.size())});
        Allocate(pack);
        Cuda(cudaMemcpy(pack.cudaData,host.data(),host.size(),cudaMemcpyHostToDevice));
    }
    auto run=[&]{
        if (indirect) {
            // Model unfused projection backends with the same precomputed input tensors.
            const bool deferred = count > 1 || !paged;
            int indexCalls = 0, qkvCalls = 0;
            std::function<void()> projectIndex, projectQkv;
            if (deferred) {
                projectIndex = [&]{ ++indexCalls; };
                projectQkv = [&]{ ++qkvCalls; };
            }
            bool ok = qwen4::RunQsaBatchGraphIndirect(requests,qg,key,value,index,qn,kn,iqn,ikn,output,
                heads,kh,dim,ih,id,ratio,budget,rotary,1000000.f,1e-6f,nullptr,pack.cudaData,capacity,
                projectIndex,projectQkv,forceIndexed);
            Check(indexCalls == int(deferred) && qkvCalls == int(deferred), "QSA projection count");
            return ok;
        }
        return FastllmCudaQwen4QSABatchGraph(requests,qg,key,value,index,qn,kn,iqn,ikn,output,heads,kh,dim,ih,id,ratio,budget,rotary,1000000.f,1e-6f,pagedMeta.cudaData ? &pagedMeta : nullptr,exchange);
    };
    auto oracle=[&]{std::vector<float> result(size_t(total)*heads*dim),query(size_t(total)*heads*dim),iq(size_t(total)*ih*id);
        for(auto &ptr:owned){auto &r=*ptr;std::vector<float>raw(size_t(r.rows)*id);
            for(int t=0;t<r.rows;++t){int row=r.start+t,pos=r.previous+t;const float *x=iv.data()+size_t(row)*(ih+1)*id+ih*id;std::copy(x,x+id,raw.begin()+size_t(t)*id);if(t>=r.valid)continue;
                for(int h=0;h<heads;++h){auto q=NormRope(qv.data()+(size_t(row)*heads+h)*2*dim,dim,qw,pos,rotary,true);std::copy(q.begin(),q.end(),query.begin()+(size_t(row)*heads+h)*dim);}
                for(int h=0;h<kh;++h){auto k=NormRope(kv.data()+(size_t(row)*kh+h)*dim,dim,kw,pos,rotary,true);std::copy(k.begin(),k.end(),r.k.begin()+(size_t(h)*r.kcap+pos)*dim);std::copy(vv.begin()+(size_t(row)*kh+h)*dim,vv.begin()+(size_t(row)*kh+h+1)*dim,r.v.begin()+(size_t(h)*r.vcap+pos)*dim);}
                for(int h=0;h<ih;++h){auto q=NormRope(iv.data()+size_t(row)*(ih+1)*id+h*id,id,iqw,pos,rotary,true);std::copy(q.begin(),q.end(),iq.begin()+(size_t(row)*ih+h)*id);}
                std::copy(x,x+id,r.t.begin()+size_t(pos%ratio)*id);r.p[pos%ratio]=pos;
                if((pos+1)%ratio==0){std::vector<float>a(id);for(int d=0;d<id;++d){a[d]=r.t[d];for(int j=1;j<ratio;++j)a[d]+=r.t[size_t(j)*id+d];a[d]/=ratio;}auto pooled=NormRope(a.data(),id,ikw,int(r.p[0]),rotary,false);std::copy(pooled.begin(),pooled.end(),r.b.begin()+size_t((pos+1)/ratio-1)*id);}
            }
            if (cacheType == FP8_E4M3) {
                for (int h = 0; h < kh; ++h) for (int t = r.previous; t < r.previous + r.valid; ++t) {
                    for (int d = 0; d < dim; ++d) {
                        auto &k = r.k[(size_t(h) * r.kcap + t) * dim + d];
                        auto &v = r.v[(size_t(h) * r.vcap + t) * dim + d];
                        k = float(__nv_fp8_e4m3(k));
                        v = float(__nv_fp8_e4m3(v));
                    }
                }
            }
            if (cacheType == FP4_E2M1) for (int h = 0; h < kh; ++h) {
                RoundFp4(r.k.data() + (size_t(h)*r.kcap+r.previous)*dim, size_t(r.valid)*dim);
                RoundFp4(r.v.data() + (size_t(h)*r.vcap+r.previous)*dim, size_t(r.valid)*dim);
            }
            Compare(r.capture,raw,0,"raw verifier capture");Compare(r.key,r.k,.001,"key cache and untouched regions");Compare(r.value,r.v,0,"value cache and untouched regions");Compare(r.tail,r.t,0,"tail state");Compare(r.tailPos,r.p,0,"tail positions");Compare(r.blocks,r.b,2e-5,"compressed blocks and untouched regions");
            for(int t=0;t<r.valid;++t){int row=r.start+t,length=r.previous+t+1,blocks=length/ratio,choose=std::min(blocks,budget/ratio);std::vector<float>scores(blocks);std::vector<int>order(blocks);std::iota(order.begin(),order.end(),0);
                for(int b=0;b<blocks;++b){float s=0;for(int h=0;h<ih;++h){float dot=0;for(int d=0;d<id;++d)dot+=iq[(size_t(row)*ih+h)*id+d]*r.b[size_t(b)*id+d];s+=std::max(dot,0.f);}scores[b]=s/std::sqrt(float(id));}
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[a]>scores[b];});order.resize(choose);std::sort(order.begin(),order.end());
                if (receive) {
                    std::iota(order.begin(), order.end(), 0);
                } else if (!dense) {
                    std::vector<int>chosen(choose);Cuda(cudaMemcpy(chosen.data(),(int32_t*)r.selected.cudaData+size_t(t)*(budget/ratio),choose*4,cudaMemcpyDeviceToHost));Check(chosen==order,"top-k set or tie order mismatch");
                } else Check(choose == blocks, "dense QSA exceeded its budget");
                std::vector<int>ids;for(int b:order)for(int j=0;j<ratio;++j)ids.push_back(b*ratio+j);for(int j=blocks*ratio;j<length;++j)ids.push_back(j);
                for(int h=0;h<heads;++h){const int khead=h/(heads/kh);std::vector<float>logits(ids.size());float maximum=-INFINITY;for(size_t j=0;j<ids.size();++j){float dot=0;for(int d=0;d<dim;++d)dot+=query[(size_t(row)*heads+h)*dim+d]*r.k[(size_t(khead)*r.kcap+ids[j])*dim+d];logits[j]=dot/std::sqrt(float(dim));maximum=std::max(maximum,logits[j]);}float sum=0;for(auto &x:logits){x=std::exp(x-maximum);sum+=x;}
                    for(int d=0;d<dim;++d){float a=0;for(size_t j=0;j<ids.size();++j)a+=logits[j]*r.v[(size_t(khead)*r.vcap+ids[j])*dim+d];float gate=qv[(size_t(row)*heads+h)*2*dim+dim+d];float p=Half(1.f/Half(1.f+Half(std::exp(-gate))));result[(size_t(row)*heads+h)*dim+d]=Half(Half(a/sum)*p);}
                }
            }
        }return Compare(output,result,.003,"attention output CPU oracle");};
    inputs(127);
    // Warm allocation discovery, then restore mutable state before capture.
    std::vector<size_t> allocations;
    {FastllmCudaAllocationRecorder recorder(&allocations);Check(run(),"batch rejected");}
    double maximum=oracle();
    // A malformed last request must not update any earlier request.
    if (!indirect) {
        auto saved=requests.back().value;requests.back().value=requests.back().key;
        Check(!run(),"aliased KV accepted");requests.back().value=saved;
        if (resident) {
            std::swap(requests.front().key, requests.front().value);
            Check(!run(), "swapped KVMem planes accepted");
            std::swap(requests.front().key, requests.front().value);
        }
        if (resident && requests.size() > 1) {
            std::swap(requests.front().value, requests.back().value);
            Check(!run(), "mismatched KVMem owners accepted");
            std::swap(requests.front().value, requests.back().value);
        }
    }
    for(auto &p:owned){Compare(p->key,p->k,.001,"rejection changed state");p->previous+=p->valid;}
    Check(FastllmCudaReserveGraphWorkspace(allocations),"reserve graph scratch");
    Check(FastllmCudaGraphPrepareCaptureDevice(),"prepare graph");
    Check(FastllmCudaGraphMemoryPoolBegin()&&FastllmCudaGraphBeginCapture(),"capture begin");Check(run(),"captured batch rejected");
    void *graph=nullptr,*exec=nullptr;std::vector<void*>pins;
    Check(FastllmCudaGraphEndCapture(&graph)&&FastllmCudaGraphMemoryPoolEnd(pins),"capture end");Check(FastllmCudaGraphInstantiate(graph,&exec),"graph instantiate");
    for(int step=0;step<2;++step){inputs(151+step*23);Check(FastllmCudaGraphLaunch(exec),"graph replay");Cuda(cudaDeviceSynchronize());maximum=std::max(maximum,oracle());for(auto&p:owned)p->previous+=p->valid;}
    FastllmCudaGraphExecDestroy(exec);FastllmCudaGraphDestroy(graph);FastllmCudaGraphMemoryPoolRelease(pins);
    printf("PASS paged=%d requests=%d sequence=%d rows=%d heads=%d/%d dim=%d index=%d/%d ratio=%d budget=%d L2=%g eager+2 changed-input graph replays\n",paged,count,sequence,total,heads,kh,dim,ih,id,ratio,budget,maximum);fflush(stdout);
}
static void CheckFp4SnapshotCopy() {
    constexpr int heads = 3, tokens = 4, dim = 128;
    const size_t rowBytes = GetDataBytes(FP4_E2M1, 1, dim);
    Data cache(FP4_E2M1, {heads, tokens, dim});
    Allocate(cache);
    std::vector<uint8_t> original(heads * tokens * rowBytes);
    std::mt19937 rng(132);
    for (auto &byte : original) byte = static_cast<uint8_t>(rng());
    Cuda(cudaMemcpy(cache.cudaData, original.data(), original.size(), cudaMemcpyHostToDevice));

    // Give each head spare rows, then take a snapshot that starts inside the original prompt.
    cache.Expansion({heads, tokens + 5, dim});
    Data snapshot(FP4_E2M1, {heads, 2, dim});
    Allocate(snapshot);
    Split(cache, 1, 1, 3, snapshot);
    Check(snapshot.dataDevice == CUDA, "FP4 snapshot did not use CUDA");
    std::vector<uint8_t> actual(heads * 2 * rowBytes);
    Cuda(cudaMemcpy(actual.data(), snapshot.cudaData, actual.size(), cudaMemcpyDeviceToHost));
    for (int head = 0; head < heads; ++head) {
        const auto first = original.begin() + (head * tokens + 1) * rowBytes;
        Check(std::equal(first, first + 2 * rowBytes, actual.begin() + head * 2 * rowBytes),
              "FP4 snapshot changed packed values or scales");
    }
}

template<bool UnionPages = false>
static void CheckPackedPrefill(DataType packed, bool gated) {
    constexpr int rows = UnionPages ? 137 : 1024, heads = 8, dim = 256, width = 513;
    constexpr int pageLen = UnionPages ? 16 : 17, pages = 63;
    Data query(FLOAT16, {heads, rows, dim}), indices(INT32, {rows, width});
    Allocate(query);
    Upload(query, Random(query.Count(0), 194, true));
    Allocate(indices);
    std::vector<int> ids(rows * width);
    // Mix union and repeated-index groups in a single dispatch. The last
    // partial group has one query and K/V use different physical pages.
    for (int row = 0; row < rows; ++row) {
        const int step = gated || (UnionPages && (row / 8) % 2 == 0) ? 1 : pageLen;
        for (int col = 0; col < width; ++col)
            ids[row * width + col] = (step * col + row) % (pages * pageLen);
    }
    if constexpr (UnionPages) {
        std::fill_n(ids.data() + width, width, -1);
        ids.back() = pages * pageLen - 1;
    }
    Cuda(cudaMemcpy(indices.cudaData, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));

    Data expected(FLOAT16, query.dims), actual(FLOAT16, query.dims);
    Allocate(expected);
    Allocate(actual);
    Data gate(FLOAT16, {1, rows, heads * dim}), gatedRef(FLOAT16);
    if (gated) {
        Allocate(gate);
        Upload(gate, Random(gate.Count(0), 211, true));
    }
    // Use independently rounded FP16 values as the oracle for the packed prefill path.
    for (auto type : {FLOAT16, packed}) {
        PagedCacheManager keys, values;
        Data k(type, {1, pages * pageLen, dim}), v(type, k.dims);
        for (auto *view : {&k, &v}) {
            const bool isKey = view == &k;
            auto &pool = isKey ? keys : values;
            pool.dataType = type;
            pool.UpdateUnitSize();
            pool.Resize({pages, pageLen, 1, dim});
            Allocate(pool);
            auto input = Random(pool.Count(0), isKey ? 171 : 189, true);
            if (type == FLOAT16) {
                if (packed == FP4_E2M1) RoundFp4(input.data(), input.size());
                else for (float &v : input) v = float(__nv_fp8_e4m3(v));
            }
            Upload(pool, input);
            std::vector<int> table(pages);
            for (int i = 0; i < pages; ++i) table[i] = isKey ? pages - 1 - i : (i + 1) % pages;
            view->dataDevice = CUDA;
            view->dataDeviceIds = {0};
            view->cudaData = FastllmCudaMalloc(pages * sizeof(int));
            Cuda(cudaMemcpy(view->cudaData, table.data(), pages * sizeof(int), cudaMemcpyHostToDevice));
            view->isPagedKVCache = true;
            view->pagedKVCacheData = &pool;
            view->pageLen = pageLen;
        }
        const float scale = 1.f / std::sqrt(float(dim));
        if (gated && type == packed) {
            Check(FastllmCudaQwen4GatedSparsePrefill(query, k, v, indices, gate, actual, scale), "gated packed prefill");
        } else {
            Check(FastllmCudaQwen4SparsePrefill(query, k, v, indices, type == FLOAT16 ? expected : actual,
                                                heads, scale), "packed prefill dispatch");
        }
    }
    if (gated) Check(FastllmCudaQwen4AttentionOutput(expected, gate, gatedRef), "reference output gate");
    const auto &ref = gated ? gatedRef : expected;
    Check(actual.dims == ref.dims, "packed prefill shape");
    std::vector<half> result(ref.Count(0));
    Cuda(cudaMemcpy(result.data(), ref.cudaData, result.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> reference(result.begin(), result.end());
    const double error = Compare(actual, reference, 0.003, "packed prefill attention");
    if (gated) Check(error == 0, "gated prefill differs from dequantized FP16");
    printf("PASS paged FP%d prefill gated=%d versus dequantized FP16 L2=%g\n",
           packed == FP4_E2M1 ? 4 : 8, gated, error);
}

int main(int argc,char**argv){try{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        puts("FASTLLM_TEST_SKIP_NO_DEVICE: QSA graph tests require a CUDA device");
        return 0;
    }
    FastllmCudaSetDevice(0);
    const int arch = FastllmCudaRuntimeArch();
    if (arch == 70 || arch >= 75) {
        CheckFp4SnapshotCopy();
        CheckPackedPrefill(FP4_E2M1, false);
    }
    if (argc > 1 && std::string(argv[1]) == "--fp4-prefill") return 0;
    if (arch == 75) CheckPackedPrefill<true>(FP8_E4M3, false);
    const bool reference = argc > 1 && std::string(argv[1]) == "--reference";
    const char *policy = argc == 1 ? R"({"mode":"off"})" : reference
        ? R"({"mode":"quick","families":["attention.qsa.requests.fp16"],"force":{"attention.qsa.requests.fp16":"cuda.qsa.requests.reference64"}})"
        : R"({"mode":"quick","families":["attention.qsa.requests.fp16"],"force":{"attention.qsa.requests.fp16":"cuda.qsa.requests.chunk128"}})";
    Check(fastllm_kernel_configure(policy) == 1, "policy");
    const bool tieredMma = qwen4::PreferIndexedQsaDecode(1, 256, 2048 + 4 - 1);
    if (arch == 75 || tieredMma) {
        // Replays append across the resident boundary, with both refills
        // and an oversubscribed selection that reads mapped rows directly.
        Case(1,8,8,1,256,4,128,4,2048,false,597,false,FLOAT16,1024);
        Case(1,8,8,1,256,4,128,4,2048,false,2045,false,FLOAT16,2048);
        Case(2,7,8,1,256,4,128,4,128,false,161,false,FLOAT16,64);
        Case(1,1,8,1,256,4,128,4,128,false,161,false,FLOAT16,128);
        // Exercise the long-context selector with non-aligned lengths, independent
        // histories, graph replay, and a working set much larger than hot KV.
        if (arch == 75) {
            Case(1,3,8,1,256,4,128,4,2048,false,4093,false,FP8_E4M3,2048,GraphMode::Indexed);
            Case(2,1,8,1,256,4,128,4,2048,false,21819,false,FLOAT16,4096);
            Case(1,4,8,1,256,4,128,4,2048,false,32769,false,FP8_E4M3,4096,GraphMode::Indexed);
            Case(1,3,8,1,256,4,128,4,2048,false,98531,false,FP8_E4M3,8192);
            Case(2,1,8,1,256,4,128,4,2048,false,98311,false,FLOAT16,4096);
            Case(1,3,8,1,256,4,128,4,2048,false,98531,false,FP8_E4M3,8192,GraphMode::Indexed);
            Case(1,1,8,1,256,4,128,4,128,false,161,false,FLOAT16,128,GraphMode::Indexed);
        }
        for (auto type : {FLOAT16, FP8_E4M3}) {
            // Independent refill tables, ragged positions and a mix of hot and cold rows.
            Case(4,6,8,1,256,4,128,4,128,false,123,false,type,128);
            for (int rows : {1, 3, 8}) {
                Case(1,rows,8,1,256,4,128,4,128,false,161,false,type,128,GraphMode::Direct,true);
                Case(3,rows,8,1,256,4,128,4,128,false,161,false,type,128,GraphMode::Direct,true);
            }
        }
    }
    if (tieredMma) {
        for (auto type : {FP8_E4M3, FP4_E2M1}) {
            Case(1,1,4,1,128,2,128,4,128,false,127,false,type,128);
            Case(1,8,8,1,256,4,128,4,128,false,117,false,type,128);
            Case(2,7,8,1,256,4,128,4,128,false,161,false,type,64);
        }
    }
    // Eight FP16 query heads per KV head. Exercise the verification tile
    // with both contiguous and paged storage as replay crosses the budget.
    for (bool paged : {false, true}) Case(1,8,8,1,256,4,128,4,2048,paged,2032);
    Case(1,1,24,2,256,4,128,4,2048);Case(4,1,24,2,256,4,128,4,2048);
    for(int count:{1,2,3,4,8,17})Case(count,count%2?7:2,6,2,128,2,128,4,128);
    Case(2,17,2,1,128,1,64,3,96);Case(3,4,40,2,256,4,256,8,128);
    Case(4,1,24,2,256,4,128,4,2048,true);Case(3,4,6,2,128,2,128,4,128,true);Case(17,2,2,1,128,1,64,3,96,true);
    // A short cache can hold fewer than budget/ratio blocks. Replay across
    // the selection boundary with the same captured graph and new metadata.
    Case(1,1,4,1,128,2,128,4,128,true,17);
    Case(2,3,4,1,128,2,128,4,128,true,126);
    Case(2,7,8,1,256,2,128,4,128,true,126,false,FP4_E2M1);
    Case(1,1,4,1,128,2,128,4,128,false,17,false,FP4_E2M1);
    // Single-row FP8 cache writes must bypass the aligned FP16 prepare kernel.
    Case(1,1,4,1,128,2,128,4,128,false,17,false,FP8_E4M3);
    Case(2,7,12,1,256,2,128,4,128,true,126,false,FP8_E4M3);
    // SM75 FP8 attention: cross a 64-token chunk with a ragged verify batch,
    // then exercise top-k selection on a contiguous cache longer than its budget.
    Case(2,8,8,1,256,4,128,4,2048,true,56,false,FP8_E4M3);
    Case(1,1,8,1,256,4,128,4,128,false,132,false,FP8_E4M3);
    if (arch == 75) {
        // Replay an eight-row FP8 verification across the 2048-key selection boundary.
        Case(1,8,16,2,256,4,128,4,2048,true,2045,false,FP8_E4M3,0,GraphMode::Indexed);
    }
    if (arch == 120) {
        CheckPackedPrefill(FP8_E4M3, true);
        CheckPackedPrefill(FP4_E2M1, true);
        for (bool paged : {false, true}) {
            // Five splits of 8 warps consume 1280 rows per 32-lane offset batch.
            // Replay across the refill boundary with unequal strides and remapped pages.
            Case(1,1,16,2,256,4,128,4,2048,paged,1279,false,FLOAT16,0,GraphMode::Indirect);
            // Indexed 128-token tiles with a partial tail and a batch crossing the index budget.
            Case(1,2,16,2,256,4,128,4,2048,paged,8191,false,FLOAT16,0,GraphMode::Indexed);
            Case(1,8,16,2,256,4,128,4,2048,paged,2045,false,FLOAT16,0,GraphMode::Indexed);
        }
    }
    // Indirect verification: fused attention, ragged MMA and one over-budget request.
    for (auto type : {FLOAT16, FP8_E4M3, FP4_E2M1}) {
        // Capture the indexed variant on short KV, then replay across the
        // budget with the same graph. Compare both outputs and cache writes.
        Case(1,8,8,1,256,4,128,4,128,true,112,false,type,0,GraphMode::Indexed);
        Case(1,8,16,2,256,4,128,4,128,true,112,false,type,0,GraphMode::Indexed);
        Case(1,8,8,1,256,4,128,4,128,true,49,false,type,0,GraphMode::Indirect);
        Case(1,8,16,2,256,4,128,4,128,true,49,false,type,0,GraphMode::Indirect);
        Case(2,3,8,1,256,4,128,4,128,true,51,false,type,0,GraphMode::Indirect);
        Case(3,6,16,2,256,4,128,4,128,true,57,false,type,0,GraphMode::Indirect);
        Case(2,7,16,2,256,4,128,4,128,true,118,false,type,0,GraphMode::Indirect);
    }
    // A contiguous FP4 cache stores scales per head row instead of per page.
    Case(1,8,4,1,256,4,128,4,128,false,31,false,FP4_E2M1,0,GraphMode::Indirect);
    if (FastllmCudaFlashInferSupported()) {
        Case(1,1,4,1,128,2,128,4,128,true,17,true);
        Case(1,1,4,1,128,2,128,4,128,true,130,true);
        Case(19,1,4,1,128,2,128,4,128,true,126,true);
        Case(64,1,4,1,128,2,128,4,128,true,126,true);
    }
    puts("PASS Qwen4 QSA graph requests");
    return 0;}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
