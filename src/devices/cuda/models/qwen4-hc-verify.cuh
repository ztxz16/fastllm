#pragma once
// SM89 and SM120: 64 resident blocks own 32 hidden columns each. All row fragments
// in a cohort share one fetch of the projection and hyper-connection weights.
template<class Acc>
struct alignas(128) HcBatch {
    unsigned admission;
    int generation, rmsReady[2], downReady[2], projected[2];
    Acc squares[2][32][4], injection[2][32][4], down[2][32][264];
    alignas(16) half activated[2][32][256];
};

__device__ __forceinline__ void TileMma(float *d, uint4 x, uint4 y, uint4 w) {
    mma16816::mma(d, x.x, y.x, x.y, y.y, w.x, w.y);
    mma16816::mma(d, x.z, y.z, x.w, y.w, w.z, w.w);
}

__device__ __forceinline__ void HcSignal(int *arrived) {
    __syncthreads();
    if (!threadIdx.x) {
#if __CUDA_ARCH__ >= 700
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(arrived) : "memory");
#else
        FenceGpuSm70();
        atomicAdd(arrived, 1);
#endif
    }
}
__device__ __forceinline__ void HcAwait(const int *arrived, int count) {
    if (!threadIdx.x) while (LoadAcquireGpuS32(arrived) < count) {}
    __syncthreads();
}

struct HcVerifyScales {
    float down[128], up[128], inject[64], outProj[512];
};

#if QWEN4_VERIFY_MMA
__device__ __forceinline__ void HcAtomicAddPair(float *dst, float x, float y) {
#if __CUDA_ARCH__ >= 900
    atomicAdd(reinterpret_cast<float2 *>(dst), make_float2(x, y));
#else
    atomicAdd(dst, x);
    atomicAdd(dst + 1, y);
#endif
}

// SM120 uses wider accumulators for the 64 CTA contributions. Keep
// FP32 operands and round only when the completed tile is consumed.
__device__ __forceinline__ void HcAtomicAddPair(double *dst, float x, float y) {
    atomicAdd(dst, double(x));
    atomicAdd(dst + 1, double(y));
}
__device__ __forceinline__ float HcLoad(const float *p) { return LoadGlobalCgF32Early(p); }
__device__ __forceinline__ float HcLoad(const double *p) { return float(__ldcg(p)); }
__device__ __forceinline__ float4 HcLoad4(const float *p) {
    return __ldcg(reinterpret_cast<const float4 *>(p));
}
__device__ __forceinline__ float4 HcLoad4(const double *p) {
    return make_float4(HcLoad(p), HcLoad(p+1), HcLoad(p+2), HcLoad(p+3));
}

__device__ __forceinline__ uint4 LoadFp8Fragment(const void *base, int offset) {
    using fp8_fused::DecodeE4m3LowPairU32;
    using fp8_fused::DecodeE4m3HighPairU32;
    const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(base) + offset));
    return make_uint4(DecodeE4m3LowPairU32(raw.x), DecodeE4m3HighPairU32(raw.x),
                      DecodeE4m3LowPairU32(raw.y), DecodeE4m3HighPairU32(raw.y));
}
#endif

template<int Rows, bool RowMajor, class Scales, bool AdaEight, class Acc>
__global__ __launch_bounds__(512, 1)
void Qwen4VerifyHyperMix(const float *__restrict__ hyper, const half *__restrict__ block,
        const uint4 *__restrict__ op, const float *__restrict__ inject, const float *__restrict__ norm,
        const uint4 *__restrict__ wd, const uint4 *__restrict__ wu, const half *__restrict__ wi,
        float *__restrict__ residual, void *__restrict__ out, float *__restrict__ gates,
        HcBatch<Acc> *pool, int count, int k, float eps, bool fp16, bool floatBlock, const float *__restrict__ sharedBlock,
        const Q4_GRID_CONSTANT Scales scales) {
#if QWEN4_VERIFY_MMA
    constexpr bool Fp8 = std::is_same_v<Scales, HcVerifyScales>;
    if constexpr (Fp8) {
        // GDN or the expert down projection may still be writing block.
        // Only checkpoint weights are independent of that producer.
        const auto *base = op ? op + blockIdx.x*8192 : wd + blockIdx.x*2;
        const auto *ptr = op ? base + threadIdx.x*8 : base + (threadIdx.x%256)*512 + (threadIdx.x/256)*128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#if __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
    }
    const unsigned ticket = VerifyCohort(&pool->admission);
    const int bid = ticket & 63, group = ticket >> 6;
    auto &ws = pool[group];
    const int first = group * Rows;
    static_assert(!AdaEight || (Rows == 16 && RowMajor && !Fp8));
    const int rows = AdaEight ? 8 : min(Rows, count - first);
    const int seq = LoadGlobalCgS32(&ws.generation) + 1;
    const int cur = seq & 1, next = cur ^ 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, j = lane & 3, c = bid * 32;
    __shared__ __align__(16) float part[4][Rows][40];
    __shared__ __align__(16) float hv[Rows][4][32];
    // Shift consecutive 64-byte reads onto opposite halves of the 32 shared banks.
    __shared__ __align__(16) half xn[Rows][Fp8 ? 160 : 136];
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
        if constexpr (Fp8) {
            // Each warp owns a 16 x 16 tile. Assign a second warp pair to
            // the upper 16 rows before splitting K, so a wider batch never
            // doubles the live FP32 accumulators in a single thread.
            constexpr int rowTiles = Rows / 16;
            constexpr int splits = 8 / rowTiles;
            const int tile = warp & 1, rowBase = ((warp >> 1) % rowTiles) * 16;
            const int split = warp / (2 * rowTiles);
            float d[2][4] = {};
            const int row = rowBase + r;
            const auto *x = reinterpret_cast<const uint4 *>(block) + (first + row) * 512 + j * 2;
            const int w0 = (c + tile * 16 + r) * 256 + j;
#pragma unroll 1
            for (int s = split; s < 32; s += splits) {
                float dot[2][4] = {};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k0 = w0 + s * 8 + h * 4;
                    const uint4 w[2] = {__ldg(op + k0), __ldg(op + k0 + 8 * 256)};
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const auto *p = x + s * 16 + h * 8 + f;
                        const uint4 xx = row < rows ? __ldg(p) : make_uint4(0, 0, 0, 0);
                        const uint4 yy = row + 8 < rows ? __ldg(p + 4096) : make_uint4(0, 0, 0, 0);
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            using namespace fp8_fused;
                            const uint2 v = f ? make_uint2(w[u].z, w[u].w) : make_uint2(w[u].x, w[u].y);
                            const uint4 pair = make_uint4(DecodeE4m3LowPairU32(v.x), DecodeE4m3HighPairU32(v.x),
                                                          DecodeE4m3LowPairU32(v.y), DecodeE4m3HighPairU32(v.y));
                            TileMma(dot[u], xx, yy, pair);
                        }
                    }
                }
                const float scale = scales.outProj[(bid / 4) * 32 + s];
#pragma unroll
                for (int u = 0; u < 2; ++u)
#pragma unroll
                    for (int t = 0; t < 4; ++t) d[u][t] = fmaf(dot[u][t], scale, d[u][t]);
            }
            // Only the short tile needs more than four splits. Its extra
            // partial sums can borrow the as-yet unused residual buffer.
            auto *tmp = reinterpret_cast<float *>(hv);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const int m = row + a * 8;
                    auto *dest = split < 4 ? &part[split][m][0] : tmp + ((split - 4) * Rows + m) * 32;
                    *reinterpret_cast<float2 *>(dest + tile * 16 + u * 8 + 2 * j) =
                        make_float2(d[u][2 * a], d[u][2 * a + 1]);
                }
            }
        } else {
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
        }
        __syncthreads();
        for (int t = tid; t < rows * 32; t += 512) {
            const int m = t >> 5;
            float z = (part[0][m][lane] + part[1][m][lane]) + (part[2][m][lane] + part[3][m][lane]);
            if constexpr (Fp8 && Rows == 16) {
                const auto *tmp = reinterpret_cast<const float *>(hv);
                z += (tmp[t] + tmp[t + Rows * 32]) + (tmp[t + 2 * Rows * 32] + tmp[t + 3 * Rows * 32]);
            }
            part[0][m][lane] = __half2float(__float2half_rn(z));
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
    float partial[4][Rows / 16][2][4] = {};
#pragma unroll
    for(int g=0;g<4;++g) {
        if constexpr (Fp8) {
            const int idx = (warp*16+r)*8192 + g*2048 + c + j*8;
            // The four streams have independent RMS factors. Accumulate
            // their local products while the other CTAs publish squares.
            const uint4 w[2] = {LoadFp8Fragment(wd, idx), LoadFp8Fragment(wd, idx + 8 * 8192)};
#pragma unroll
            for (int a = 0; a < Rows / 16; ++a) {
                const auto x = *reinterpret_cast<const uint4 *>(&xn[r + 16 * a][g * 32 + j * 8]);
                const auto y = *reinterpret_cast<const uint4 *>(&xn[r + 16 * a + 8][g * 32 + j * 8]);
#pragma unroll
                for (int h = 0; h < 2; ++h) TileMma(partial[g][a][h], x, y, w[h]);
            }
        } else {
            const uint4 *base=RowMajor ? wd+(warp*16+r)*1024+g*256+bid*4+j
                                       : wd+bid*4096+((warp>>1)*4+g)*128+(warp&1)*64+lane;
            const auto *high = base + (RowMajor ? 8192 : 32);
            weights[g][0] = AdaEight ? LoadGlobalCsU4(base) : __ldg(base);
            weights[g][1] = AdaEight ? LoadGlobalCsU4(high) : __ldg(high);
        }
    }
    // Overlap the up weights with the grid reduction on Ada. Larger tiles
    // keep the shorter register lifetime of the ordinary schedule.
    const int g = warp & 3, tile = warp >> 2;
    uint4 packed[8];
    auto loadUp = [&]() {
        if constexpr (Fp8) {
#pragma unroll
            for (int h = 0; h < 8; ++h)
                packed[h] = LoadFp8Fragment(wu, (g*2048+c+tile*8+r)*256 + h*32 + j*8);
        } else {
            const uint4 *up = RowMajor ? wu+(g*2048+c+tile*8+r)*32+j : wu+bid*4096+tile*1024+g*32+lane;
#pragma unroll
            for (int h = 0; h < 8; ++h) packed[h] = __ldg(up+h*(RowMajor ? 4 : 128));
        }
    };
    if constexpr (AdaEight) loadUp();
    HcAwait(&ws.rmsReady[cur],64);
    if (tid<Rows*4) {
        const int row=tid>>2, g=tid&3;
        const float m=rsqrtf(HcLoad(&ws.squares[cur][row][g])*(1.f/2048)+eps);
        inv[row][g]=m;
        factor[row][g] = row < rows ? factor[row][g] * m : 0.f;
    }
    __syncthreads();
    // One warp covers all four injection columns for 16 tokens. Only
    // the first two lanes in each quad own distinct pairs of columns.
    if constexpr (Fp8) {
        if (wi && warp < Rows / 16) {
            float dots[4] = {};
            const int m = warp * 16 + r;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const auto x = *reinterpret_cast<const uint4 *>(&xn[m][g * 32 + j * 8]);
                const auto y = *reinterpret_cast<const uint4 *>(&xn[m + 8][g * 32 + j * 8]);
                const uint4 w = LoadFp8Fragment(wi, (r % 4) * 8192 + g * 2048 + c + j * 8);
                float v[4] = {};
                TileMma(v, x, y, w);
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    dots[h] = fmaf(v[h], scales.inject[g * 16 + bid / 4] * factor[m + (h / 2) * 8][g], dots[h]);
            }
            if (j < 2) {
                if (m < rows)
                    HcAtomicAddPair(&ws.injection[cur][m][j * 2], dots[0], dots[1]);
                if (m + 8 < rows)
                    HcAtomicAddPair(&ws.injection[cur][m + 8][j * 2], dots[2], dots[3]);
            }
        }
    }
#pragma unroll
    for (int a=0;a<Rows/16;++a) {
        float sum[2][4]={};
#pragma unroll
        for (int g=0;g<4;++g) {
            const int row=16*a+r;
#pragma unroll
            for(int h=0;h<2;++h) {
                float *dot = partial[g][a][h];
                if constexpr (!Fp8) {
                    const auto x = *reinterpret_cast<const uint4 *>(&xn[row][g * 32 + j * 8]);
                    const auto y = *reinterpret_cast<const uint4 *>(&xn[row + 8][g * 32 + j * 8]);
                    TileMma(dot, x, y, weights[g][h]);
                }
#pragma unroll
                for(int t=0;t<4;++t) {
                    float s = factor[row+(t/2)*8][g];
                    if constexpr (Fp8) s *= scales.down[(warp/8)*64 + g*16 + bid/4];
                    sum[h][t]=fmaf(dot[t],s,sum[h][t]);
                }
            }
        }
#pragma unroll
        for(int h=0;h<2;++h) {
#pragma unroll
            for(int t=0;t<4;t+=2) {
                const int row=16*a+r+(t/2)*8, col=warp*16+h*8+j*2;
                if (row < rows) HcAtomicAddPair(&ws.down[cur][row][col], sum[h][t], sum[h][t + 1]);
            }
        }
    }
    if constexpr (!Fp8) {
        if (wi) {
            for(int i=warp;i<rows*4;i+=16) {
                const int row=i>>2, h=i&3;
                float dot=0.f;
#pragma unroll
                for (int g=0;g<4;++g) {
                    const float w = __half2float(wi[RowMajor ? h*8192+g*2048+c+lane : bid*512+h*128+g*32+lane]);
                    dot+=__half2float(xn[row][g*32+lane])*w*factor[row][g];
                }
#pragma unroll
                for(int t=16;t;t>>=1) dot+=__shfl_xor_sync(0xffffffff,dot,t);
                if (!lane) atomicAdd(&ws.injection[cur][row][h],dot);
            }
        }
    }
    HcSignal(&ws.downReady[cur]);
    if constexpr (!Fp8 && !AdaEight) {
        if (bid<rows) {
            HcAwait(&ws.downReady[cur],64);
            if (tid<256) {
                const float v=HcLoad(&ws.down[cur][bid][tid]);
                const float x=(wi ? __half2float(__float2half_rn(v)) : v)*0.25f;
                const float z=x/(1.f+__expf(-x));
                ws.activated[cur][bid][tid]=wi ? __float2half_rz(z) : __float2half_rn(z);
            } else if (wi && tid<260) {
                const float v=HcLoad(&ws.injection[cur][bid][tid-256]);
                gates[(first+bid)*4+tid-256]=2.f/(1.f+__expf(-0.25f*__half2float(__float2half_rn(v))));
            }
            HcSignal(&ws.projected[cur]);
        }
    }
    if constexpr (!AdaEight) loadUp();
    auto *low = reinterpret_cast<uint4 *>(part);
    // Reconstruct eight rows locally, avoiding the projected grid barrier.
    if constexpr (Fp8 || AdaEight) {
        HcAwait(&ws.downReady[cur],64);
#if __CUDA_ARCH__ >= 900
        // The next projection can prefetch weights while each CTA builds
        // its own activation tile, avoiding another grid-wide rendezvous.
        if constexpr (Fp8) cudaTriggerProgrammaticLaunchCompletion();
#endif
        if (wi && bid<rows && tid<4) {
            const float v=HcLoad(&ws.injection[cur][bid][tid]);
            gates[(first+bid)*4+tid]=2.f/(1.f+__expf(-0.25f*__half2float(__float2half_rn(v))));
        }
#pragma unroll
        for (int i=tid;i<Rows*64;i+=512) {
            const int row=i/64, col=(i%64)*4;
            float4 v = row<rows ? HcLoad4(&ws.down[cur][row][col]) : make_float4(0,0,0,0);
            auto calc = [=](float d) {
                float x = (wi ? __half2float(__float2half_rn(d)) : d)*0.25f;
                float z=x/(1.f+__expf(-x));
                return wi ? __float2half_rz(z) : __float2half_rn(z);
            };
            const int index=(col/32*Rows+row)*32+(col%32);
            half2 *dst=reinterpret_cast<half2 *>(reinterpret_cast<half *>(low)+index);
            dst[0]=__halves2half2(calc(v.x),calc(v.y));dst[1]=__halves2half2(calc(v.z),calc(v.w));
        }
    } else {
        HcAwait(&ws.projected[cur],rows);
        // Reuse the projection reduction tile for a bank-striped copy of the
        // activation, shared by all four streams and all output tiles.
#pragma unroll
        for (int i = tid; i < Rows * 32; i += 512) {
            const int row = i / 32, chunk = i & 31;
            const uint4 v = row < rows ? LoadGlobalCgU4(reinterpret_cast<const uint4 *>(
                &ws.activated[cur][row][chunk*8])) : make_uint4(0,0,0,0);
            low[(chunk/4 * Rows + row)*4 + chunk%4] = v;
        }
    }
    __syncthreads();
    if(!bid && !tid) StoreGlobalCgS32(&ws.generation,seq);
    float d[Rows/16][4]={};
    float firstHalf[Rows/16][4];
#pragma unroll
    for (int h=0;h<8;++h) {
#pragma unroll
        for (int a=0;a<Rows/16;++a) {
            const uint4 x=low[(h*Rows+a*16+r)*4+j];
            const uint4 y=low[(h*Rows+a*16+r+8)*4+j];
            TileMma(d[a],x,y,packed[h]);
            if constexpr (Fp8) {
                // Each half of the 256-channel low rank has a separate scale.
                const int off = (g*16 + bid/4)*2;
#pragma unroll
                for (int t=0;t<4;++t) {
                    if (h==3) {
                        firstHalf[a][t]=d[a][t]*scales.up[off];
                        d[a][t]=0.f;
                    }
                    if (h==7) d[a][t]=fmaf(d[a][t],scales.up[off+1],firstHalf[a][t]);
                }
            }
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
