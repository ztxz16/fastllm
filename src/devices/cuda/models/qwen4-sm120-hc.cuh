#pragma once
// SM120: 64 resident blocks own 32 hidden columns each. All row fragments
// in a cohort share one fetch of the projection and hyper-connection weights.
struct alignas(128) HcBatch {
    unsigned admission;
    int generation, rmsReady[2], downReady[2], projected[2];
    float squares[2][32][4], injection[2][32][4], down[2][32][264];
    alignas(16) half activated[2][32][256];
};

__device__ __forceinline__ void TileMma(float *d, uint4 x, uint4 y, uint4 w) {
    q4sm120::mma(d, x.x, y.x, x.y, y.y, w.x, w.y);
    q4sm120::mma(d, x.z, y.z, x.w, y.w, w.z, w.w);
}

__device__ __forceinline__ void HcSignal(int *arrived) {
    __syncthreads();
    if (!threadIdx.x) {
        FenceGpuSm70();
        atomicAdd(arrived, 1);
    }
}
__device__ __forceinline__ void HcAwait(const int *arrived, int count) {
    if (!threadIdx.x) while (LoadAcquireGpuS32(arrived) < count) {}
    __syncthreads();
}

template<int Rows, bool RowMajor>
__global__ __launch_bounds__(512, 1)
void Qwen4Sm120HyperMix(const float *__restrict__ hyper, const half *__restrict__ block,
        const uint4 *__restrict__ op, const float *__restrict__ inject, const float *__restrict__ norm,
        const uint4 *__restrict__ wd, const uint4 *__restrict__ wu, const half *__restrict__ wi,
        float *__restrict__ residual, void *__restrict__ out, float *__restrict__ gates,
        HcBatch *pool, int count, int k, float eps, bool fp16, bool floatBlock, const float *__restrict__ sharedBlock) {
#if __CUDA_ARCH__ == 1200
    const unsigned ticket = VerifyCohort(&pool->admission);
    const int bid = ticket & 63, group = ticket >> 6;
    HcBatch &ws = pool[group];
    const int first = group * Rows;
    const int rows = min(Rows, count - first);
    const int seq = LoadGlobalCgS32(&ws.generation) + 1;
    const int cur = seq & 1, next = cur ^ 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, j = lane & 3, c = bid * 32;
    __shared__ __align__(16) float part[4][Rows][40];
    __shared__ __align__(16) float hv[Rows][4][32];
    __shared__ __align__(16) half xn[Rows][136];
    __shared__ __align__(16) float nw[4][32];
    __shared__ float factor[Rows][4];
    __shared__ float inv[Rows][4];
    if (tid < 128) nw[tid >> 5][lane] = norm[(tid >> 5) * 2048 + c + lane];
    // The same double buffer can see 16- and 32-row tiles in alternating replays.
    // Reset the entire next page so tail rows never pick up an earlier batch.
    if (tid < 128) {
        const int i = bid * 128 + tid;
        ws.down[next][i / 256][i % 256] = 0.f;
    }
    if (tid < 128 && bid == 0) {
        ws.squares[next][tid >> 2][tid & 3] = 0.f;
        ws.injection[next][tid >> 2][tid & 3] = 0.f;
    }
    if (tid == 0 && bid == 0) {
        ws.rmsReady[next] = ws.downReady[next] = ws.projected[next] = 0;
    }
    if (op) {
        float d[Rows/16][4] = {};
        const int tile = warp & 3, split = warp >> 2;
        const uint4 *w = RowMajor ? op + size_t(c + tile * 8 + r) * (k/8) + j
                                   : op + size_t(bid) * k * 4 + tile * 32 + lane;
        const uint4 *x = reinterpret_cast<const uint4 *>(block) + size_t(first + r) * (k/8) + j;
#pragma unroll 4
        for (int i = split; i < k/32; i += 4) {
            const uint4 ww = __ldg(w + i * (RowMajor ? 4 : 128));
#pragma unroll
            for (int a=0; a<Rows/16; ++a) {
                const int row = a * 16 + r;
                const uint4 xx = row < rows ? __ldg(x + 2*a*k + i*4) : make_uint4(0,0,0,0);
                const uint4 yy = row+8 < rows ? __ldg(x + (2*a+1)*k + i*4) : make_uint4(0,0,0,0);
                TileMma(d[a], xx, yy, ww);
            }
        }
#pragma unroll
        for (int a=0; a<Rows/8; ++a) {
            const auto v = d[a/2] + (a&1)*2;
            *reinterpret_cast<float2 *>(&part[split][r+8*a][tile*8+2*j]) = make_float2(v[0],v[1]);
        }
        __syncthreads();
        for (int t=tid; t<rows*32; t+=512) {
            const int row=t>>5;
            float z=(part[0][row][lane]+part[1][row][lane])+(part[2][row][lane]+part[3][row][lane]);
            part[0][row][lane]=__half2float(__float2half_rn(z));
        }
    }
    __syncthreads();
    for (int row=warp; row<Rows; row+=16) {
        if (row >= rows) {
            *reinterpret_cast<uint2 *>(&xn[row][lane*4]) = make_uint2(0,0);
            continue;
        }
        const int g=lane>>3, x=(lane&7)*4;
        const int off=((first+row)*4+g)*2048+c+x;
        float4 v = *reinterpret_cast<const float4 *>(hyper + off);
        if (block) {
            float a=inject[(first+row)*4+g];
            const int offset=(first+row)*2048+c+x;
            float4 b;
            if (op) b=*reinterpret_cast<const float4 *>(&part[0][row][x]);
            else if (floatBlock) {
                b=*reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(block)+offset);
                if (sharedBlock) {
                    const float4 s=*reinterpret_cast<const float4 *>(sharedBlock+offset);
                    b.x+=s.x; b.y+=s.y; b.z+=s.z; b.w+=s.w;
                }
            } else {
                const half *p=block+offset;
                b=make_float4(__half2float(p[0]),__half2float(p[1]),__half2float(p[2]),__half2float(p[3]));
            }
            v.x=fmaf(b.x,a,v.x);
            v.y=fmaf(b.y,a,v.y);
            v.z=fmaf(b.z,a,v.z);
            v.w=fmaf(b.w,a,v.w);
            *reinterpret_cast<float4 *>(residual+off)=v;
        }
        *reinterpret_cast<float4 *>(&hv[row][g][x])=v;
        float sq=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
#pragma unroll
        for (int delta=4;delta;delta>>=1) sq+=__shfl_xor_sync(0xffffffff,sq,delta);
        const float a=sq/32+eps, s=rsqrtf(a);
        if (!x) {
            factor[row][g]=a*s;
            atomicAdd(&ws.squares[cur][row][g],sq);
        }
        float4 n=*reinterpret_cast<const float4 *>(&nw[g][x]);
        *reinterpret_cast<half2 *>(&xn[row][g*32+x])=__floats2half2_rn(v.x*s*n.x,v.y*s*n.y);
        *reinterpret_cast<half2 *>(&xn[row][g*32+x+2])=__floats2half2_rn(v.z*s*n.z,v.w*s*n.w);
    }
    HcSignal(&ws.rmsReady[cur]);
    // Each warp projects all four streams into sixteen adjacent low-rank channels.
    uint4 weights[4][2];
#pragma unroll
    for(int g=0;g<4;++g) {
        const uint4 *base=RowMajor ? wd+(warp*16+r)*1024+g*256+bid*4+j
                                   : wd+bid*4096+((warp>>1)*4+g)*128+(warp&1)*64+lane;
        weights[g][0]=__ldg(base);
        weights[g][1]=__ldg(base+(RowMajor ? 8192 : 32));
    }
    HcAwait(&ws.rmsReady[cur],64);
    if (tid<Rows*4) {
        const int row=tid>>2, g=tid&3;
        const float m=rsqrtf(LoadGlobalCgF32Early(&ws.squares[cur][row][g])*(1.f/2048)+eps);
        inv[row][g]=m;
        factor[row][g] = row < rows ? factor[row][g] * m : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int a=0;a<Rows/16;++a) {
        float sum[2][4]={};
#pragma unroll
        for (int g=0;g<4;++g) {
            const int row=16*a+r;
            const uint4 x=*reinterpret_cast<const uint4 *>(&xn[row][g*32+j*8]);
            const uint4 y=*reinterpret_cast<const uint4 *>(&xn[row+8][g*32+j*8]);
#pragma unroll
            for(int h=0;h<2;++h) {
                float dot[4]={};
                TileMma(dot,x,y,weights[g][h]);
#pragma unroll
                for(int t=0;t<4;++t) sum[h][t]=fmaf(dot[t],factor[row+(t/2)*8][g],sum[h][t]);
            }
        }
#pragma unroll
        for(int h=0;h<2;++h) {
#pragma unroll
            for(int t=0;t<4;t+=2) {
                const int row=16*a+r+(t/2)*8, col=warp*16+h*8+j*2;
                if (row<rows) atomicAdd(reinterpret_cast<float2 *>(&ws.down[cur][row][col]),
                                        make_float2(sum[h][t],sum[h][t+1]));
            }
        }
    }
    if (wi) {
        for(int i=warp;i<rows*4;i+=16) {
            const int row=i>>2, h=i&3;
            float dot=0.f;
#pragma unroll
            for (int g=0;g<4;++g)
                dot+=__half2float(xn[row][g*32+lane])*__half2float(wi[RowMajor ? h*8192+g*2048+c+lane : bid*512+h*128+g*32+lane])*factor[row][g];
#pragma unroll
            for(int t=16;t;t>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,t);
            if (!lane) atomicAdd(&ws.injection[cur][row][h],dot);
        }
    }
    HcSignal(&ws.downReady[cur]);
    if (bid<rows) {
        HcAwait(&ws.downReady[cur],64);
        if (tid<256) {
            const float v=LoadGlobalCgF32Early(&ws.down[cur][bid][tid]);
            const float x=(wi ? __half2float(__float2half_rn(v)) : v)*0.25f;
            const float z=x/(1.f+__expf(-x));
            ws.activated[cur][bid][tid]=wi ? __float2half_rz(z) : __float2half_rn(z);
        } else if (wi && tid<260) {
            const float v=LoadGlobalCgF32Early(&ws.injection[cur][bid][tid-256]);
            gates[(first+bid)*4+tid-256]=2.f/(1.f+__expf(-0.25f*__half2float(__float2half_rn(v))));
        }
        HcSignal(&ws.projected[cur]);
    }

    const int g=warp&3, tile=warp>>2;
    const uint4 *up=RowMajor ? wu+(g*2048+c+tile*8+r)*32+j : wu+bid*4096+tile*1024+g*32+lane;
    uint4 packed[8];
#pragma unroll
    for (int h=0;h<8;++h) packed[h]=__ldg(up+h*(RowMajor ? 4 : 128));
    HcAwait(&ws.projected[cur],rows);
    // Reuse the projection reduction tile for a bank-striped copy of the
    // activation, shared by all four streams and all output tiles.
    auto *low = reinterpret_cast<uint4 *>(part);
#pragma unroll
    for (int i = tid; i < Rows * 32; i += 512) {
        const int row = i / 32, chunk = i & 31;
        const uint4 v = row < rows ? LoadGlobalCgU4(reinterpret_cast<const uint4 *>(
            &ws.activated[cur][row][chunk*8])) : make_uint4(0,0,0,0);
        low[(chunk/4 * Rows + row)*4 + chunk%4] = v;
    }
    __syncthreads();
    if(!bid && !tid) StoreGlobalCgS32(&ws.generation,seq);
    float d[Rows/16][4]={};
#pragma unroll
    for (int h=0;h<8;++h) {
#pragma unroll
        for (int a=0;a<Rows/16;++a) {
            const uint4 x=low[(h*Rows+a*16+r)*4+j];
            const uint4 y=low[(h*Rows+a*16+r+8)*4+j];
            TileMma(d[a],x,y,packed[h]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int a=0;a<Rows/8;++a) {
        const auto v=d[a/2]+(a&1)*2;
        *reinterpret_cast<float2 *>(&part[g][r+8*a][tile*8+2*j])=make_float2(v[0],v[1]);
    }
    __syncthreads();
    for (int row=warp;row<rows;row+=16) {
        float v[4];
#pragma unroll
        for(int h=0;h<4;++h) {
            float z=__half2float(__float2half_rn(part[h][row][lane]));
            v[h]=__fmul_rn(hv[row][h][lane]*inv[row][h]*nw[h][lane],1.f/(1.f+__expf(-z)));
        }
        float result=((v[0]+v[1])+(v[2]+v[3]))*0.25f;
        const size_t idx=(first+row)*2048+c+lane;
        if(fp16) static_cast<half *>(out)[idx]=__float2half_rz(result);
        else static_cast<float *>(out)[idx]=result;
    }
#endif
}
