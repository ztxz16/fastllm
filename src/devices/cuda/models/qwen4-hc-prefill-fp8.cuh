__global__ void HcPackNormalized(const float4 *input, uint2 *packed, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float4 v = input[i];
    packed[i] = {HcHalf2Bits(__floats2half2_rn(v.x, v.y)), HcHalf2Bits(__floats2half2_rn(v.z, v.w))};
}

// Tensor maps stream a row-major FP16 activation tile and a compact E4M3
// weight tile. A block scale is applied to a complete 128-term dot product.
template<int BM, int BN, int BK, int WM, int WN, int Splits, int Stages>
__global__ __launch_bounds__(WM * WN * 32)
void HcFp8DownPartial(const __grid_constant__ CUtensorMap aMap, const __grid_constant__ CUtensorMap bMap,
        const __grid_constant__ HcBlockScales scales, float *partial, int rows) {
    constexpr int AM = BM / WM / 16, AN = BN / WN / 8, steps = D / Splits / BK;
    struct Storage {
        alignas(128) half a[Stages][BM][BK];
        alignas(128) uint8_t b[Stages][BN][BK];
        alignas(8) uint64_t full[Stages];
    };
    extern __shared__ __align__(1024) char storage[];
    auto &sm = *reinterpret_cast<Storage *>(storage);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, k0 = blockIdx.z * (D / Splits);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            mbar_init(&sm.full[s], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
    auto issue = [&](int step) {
        if (threadIdx.x == 0) {
            const int st = step % Stages, k = k0 + step * BK;
            mbar_expect(&sm.full[st], BK * (BM * 2 + BN));
            tma_2d(sm.a[st], &aMap, k, m0, &sm.full[st]);
            tma_2d(sm.b[st], &bMap, k, n0, &sm.full[st]);
        }
    };
    static_assert(Stages == 2);
    issue(0);
    const int wm = warp/WN, wn = warp%WN;
    float acc[AM][AN][4]{}, block[AM][AN][4]{};
    for (int step = 0; step < steps; ++step) {
        const int st = step%Stages;
        mbar_wait(&sm.full[st], (step / Stages) & 1);
        // All warps retire the previous read before the producer reuses its tile.
        __syncthreads();
        if (step + 1 < steps) issue(step + 1);
        #pragma unroll
        for (int kk = 0; kk < BK; kk+=16) {
            uint32_t af[AM][4];
            #pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = (wm*AM+m)*16+(lane&15);
                const int ch = (kk/8+(lane>>4)) ^ ((row/(64/BK)) & (BK/8-1));
                ldsm4(af[m], sm.a[st][row]+ch*8);
            }
            #pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = (wn*AN+n)*8+(lane>>2);
                const int chunk = (kk/16) ^ ((col/(128/BK)) & (BK/16-1));
                const uint8_t *w = sm.b[st][col]+chunk*16+(lane&3)*2;
                const uint32_t b0 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w)));
                const uint32_t b1 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w+8)));
                #pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(block[m][n], af[m], b0, b1);
            }
        }
        // Each K scale covers two MMA tiles. Accumulate them before applying it.
        if ((step+1)%(128/BK)==0) {
            const float scale = scales.v[(n0/128)*(D/128)+(k0+step*BK)/128];
            #pragma unroll
            for (int m = 0; m < AM; ++m)
                #pragma unroll
                for (int n = 0; n < AN; ++n)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[m][n][e] = fmaf(block[m][n][e], scale, acc[m][n][e]);
                        block[m][n][e] = 0.f;
                    }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    #pragma unroll
    for (int m = 0; m < AM; ++m)
        #pragma unroll
        for (int n = 0; n < AN; ++n) {
            const int col = n0+(wn*AN+n)*8+(lane&3)*2;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0+(wm*AM+m)*16+(lane>>2)+h*8;
                if (row < rows) *reinterpret_cast<float2 *>(partial+(size_t(blockIdx.z)*rows+row)*LR+col) = {acc[m][n][2*h], acc[m][n][2*h+1]};
            }
        }
}

template<int Splits>
__device__ __forceinline__ void FinishHcDown(const float2 *partial, half2 *out, int pairs, int i) {
    float2 sum = {};
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        const auto v = partial[size_t(s) * pairs + i];
        sum.x += v.x;
        sum.y += v.y;
    }
    const auto rounded = __half22float2(__floats2half2_rn(sum.x, sum.y));
    const float x = rounded.x * 0.25f, y = rounded.y * 0.25f;
    out[i] = __floats2half2_rn(x * sigmoid_tanh(x), y * sigmoid_tanh(y));
}

__device__ __forceinline__ void FinishHcInjection(const float *partials, float *next, int i) {
    const float4 p = reinterpret_cast<const float4 *>(partials)[i];
    const float d = (p.x + p.y) + (p.z + p.w);
    next[i] = 2.0f / (1.0f + expf(-d * 0.25f));
}

template<int Splits>
__global__ void HcFp8DownSilu(const float2 *partial, half2 *out, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (i < pairs) {
        FinishHcDown<Splits>(partial, out, pairs, i);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("fence.proxy.async.global;" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
struct HcW128 {
    uint4 a0, b0, a1, b1;
};

__device__ __forceinline__ HcW128 HcLoadW128(const uint8_t *w0, const uint8_t *w1) {
    const int offset = (threadIdx.x & 3) * 16;
    return {
        __ldg(reinterpret_cast<const uint4 *>(w0 + offset)),
        __ldg(reinterpret_cast<const uint4 *>(w1 + offset)),
        __ldg(reinterpret_cast<const uint4 *>(w0 + 64 + offset)),
        __ldg(reinterpret_cast<const uint4 *>(w1 + 64 + offset))
    };
}
__device__ __forceinline__ void HcPrefetchW128(const uint8_t *w0, const uint8_t *w1) {
    const int offset = (threadIdx.x & 3) * 16;
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w0 + 64 + offset));
    asm volatile("prefetch.global.L1 [%0];" :: "l"(w1 + 64 + offset));
}

// One warp computes 16 outputs for MTiles * 8 tokens, reusing both the loaded
// FP8 weight bytes and their FP16 conversions across all token tiles.
template<int MTiles>
__device__ __forceinline__ void HcDot128FromRegs(const HcW128 &w, const half *xBase,
                                                 const int (&tok)[MTiles], int xStride, int kOff,
                                                 float (&acc)[MTiles][4]) {
    const int offset = (threadIdx.x & 3) * 16;
    const uint4 aw[2] = {w.a0, w.a1};
    const uint4 bw[2] = {w.b0, w.b1};
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int k = kOff + ki * 64 + offset;
        const uint32_t wr0[4] = {aw[ki].x, aw[ki].y, aw[ki].z, aw[ki].w};
        const uint32_t wr1[4] = {bw[ki].x, bw[ki].y, bw[ki].z, bw[ki].w};
        #pragma unroll
        for (int halfK = 0; halfK < 2; ++halfK) {
            uint4 xv[MTiles];
            #pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                xv[mt] = reinterpret_cast<const uint4 *>(xBase + size_t(tok[mt]) * xStride + k)[halfK];
            }
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int p = halfK * 2 + q;
                const uint32_t wf[4] = {
                    HcHalf2Bits(E4m3Pair(wr0[p])),
                    HcHalf2Bits(E4m3Pair(wr1[p])),
                    HcHalf2Bits(E4m3Pair(wr0[p] >> 16)),
                    HcHalf2Bits(E4m3Pair(wr1[p] >> 16))
                };
                #pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    const uint32_t a0 = q == 0 ? xv[mt].x : xv[mt].z;
                    const uint32_t a1 = q == 0 ? xv[mt].y : xv[mt].w;
                    mma_f32(acc[mt], wf, a0, a1);
                }
            }
        }
    }
}

template<int Splits>
__global__ __launch_bounds__(256)
void HcFp8DownSiluThin(const float2 *partial, half2 *out, int pairs,
                       const float *injPart, float *nextInj, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    // Release dependent up-projection early so it can stream read-only up
    // weights while down-projection MMA and this reduction complete.
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
#endif
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) {
        FinishHcDown<Splits>(partial, out, pairs, i);
    }
    if (nextInj && i < rows * HC) FinishHcInjection(injPart, nextInj, i);
}

template<int Splits, int MTiles>
__global__ __launch_bounds__(128, 2)
void HcFp8DownThin(const half *x, const uint8_t *weight, const __grid_constant__ HcBlockScales scales,
                   float *partials, int rows, int *counters, half *low, const float *injPart, float *nextInj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    // Let the up-projection prefetch its weights while the split-K tiles run.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    constexpr int Warps = 4;
    constexpr int BSteps = D / (128 * Splits * Warps);
    static_assert(BSteps >= 1 && (D % (128 * Splits * Warps)) == 0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int feature = blockIdx.x * 16 + lane / 4;
    const int rowBase = blockIdx.y * (MTiles * 8);

    // Prefetch read-only down weights and scales into registers before waiting
    // on Stage A (HcCombineNormInjectSmallKernel / HcPackNormalized).
    const int group0 = blockIdx.z * (D / (128 * Splits)) + warp;
    const uint8_t *w0 = weight + size_t(feature) * D + group0 * 128;
    #pragma unroll
    for (int bi = 0; bi < BSteps; ++bi) {
        const int group = group0 + bi * Warps;
        const uint8_t *wb = weight + size_t(feature) * D + group * 128;
        HcPrefetchW128(wb, wb + 8 * D);
    }
    const float sc0 = scales.v[(feature / 128) * (D / 128) + group0];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif

    int tok[MTiles];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + lane / 4, rows - 1);
    }

    float sum[MTiles][4]{};
    const HcW128 wReg0 = HcLoadW128(w0, w0 + 8 * D);
    HcDot128FromRegs<MTiles>(wReg0, x, tok, D, group0 * 128, sum);
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum[mt][i] *= sc0;
    }
    #pragma unroll
    for (int bi = 1; bi < BSteps; ++bi) {
        const int group = group0 + bi * Warps;
        const uint8_t *wb = weight + size_t(feature) * D + group * 128;
        const HcW128 wRegB = HcLoadW128(wb, wb + 8 * D);
        const float sc = scales.v[(feature / 128) * (D / 128) + group];
        float acc[MTiles][4]{};
        HcDot128FromRegs<MTiles>(wRegB, x, tok, D, group * 128, acc);
        #pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc, sum[mt][i]);
        }
    }

    __shared__ float4 scratch[MTiles][Warps][32];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[mt][0], sum[mt][1], sum[mt][2], sum[mt][3]};
    }
    __syncthreads();
    if (warp < MTiles) {
        float4 v = scratch[warp][0][lane];
        #pragma unroll
        for (int w = 1; w < Warps; ++w) {
            const float4 t = scratch[warp][w][lane];
            v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
        }
        const int token0 = rowBase + warp * 8 + (lane % 4) * 2;
        const size_t dst = (size_t(blockIdx.z) * rows + token0) * LR + feature;
        if (token0 < rows) { partials[dst] = v.x; partials[dst + 8] = v.z; }
        if (token0 + 1 < rows) { partials[dst + LR] = v.y; partials[dst + LR + 8] = v.w; }
    }
    // Each group of splits owns one 16-column tile. Reuse the graph's
    // zeroed counters, and let its last CTA publish SiLU in split order.
    if (!counters) return;
    __shared__ int last;
    __syncthreads();
    if (!threadIdx.x) {
        auto *counter = counters + blockIdx.y * (LR / 16) + blockIdx.x;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        last = atomicInc(reinterpret_cast<unsigned *>(counter), Splits - 1) == Splits - 1;
        if (last) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads();
    if (!last) return;
    const int valid = min(MTiles * 8, rows - rowBase);
    for (int i = threadIdx.x; i < valid * 8; i += blockDim.x) {
        const int j = (rowBase + i / 8) * (LR / 2) + blockIdx.x * 8 + (i & 7);
        FinishHcDown<Splits>(reinterpret_cast<const float2 *>(partials),
                             reinterpret_cast<half2 *>(low), rows * (LR / 2), j);
    }
    if (!blockIdx.x && nextInj && threadIdx.x < valid * HC)
        FinishHcInjection(injPart, nextInj, rowBase * HC + threadIdx.x);
}

template<class Out, int MTiles>
__global__ __launch_bounds__(128, 2)
void HcFp8UpMixThin(const half *low, const uint8_t *weight, const half *input, Out *output,
                    const __grid_constant__ HcBlockScales scales, int rows, half *halfOutput) {
    const int stream = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int feature = blockIdx.x * 16 + lane / 4, col = stream * N + feature;
    const int rowBase = blockIdx.y * (MTiles * 8);

    // Prefetch read-only weights and scales while the down projection finishes.
    constexpr int KB = LR / 128;
    static_assert(KB == 2);
    const uint8_t *w0 = weight + size_t(col) * LR;
    HcPrefetchW128(w0, w0 + 8 * LR);
    HcPrefetchW128(w0 + 128, w0 + 8 * LR + 128);
    const float sc0 = scales.v[(col / 128) * KB + 0];
    const float sc1 = scales.v[(col / 128) * KB + 1];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif

    int tok[MTiles];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + lane / 4, rows - 1);
    }

    float sum[MTiles][4]{};
    const HcW128 wReg0 = HcLoadW128(w0, w0 + 8 * LR);
    HcDot128FromRegs<MTiles>(wReg0, low, tok, LR, 0, sum);
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum[mt][i] *= sc0;
    }
    const HcW128 wReg1 = HcLoadW128(w0 + 128, w0 + 8 * LR + 128);
    float acc[MTiles][4]{};
    HcDot128FromRegs<MTiles>(wReg1, low, tok, LR, 128, acc);
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum[mt][i] = fmaf(acc[mt][i], sc1, sum[mt][i]);
    }

    __shared__ float result[HC][MTiles * 8][16];
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const int rBase = mt * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rBase + (lane % 4) * 2 + (i % 2);
            const int c = (lane / 4) + (i / 2) * 8;
            const int gRow = rowBase + r;
            if (gRow < rows) {
                const float x = __half2float(input[size_t(gRow) * D + stream * N + blockIdx.x * 16 + c]);
                result[stream][r][c] = x * sigmoid_tanh(sum[mt][i]);
            }
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    #pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const int idx = mt * 128 + threadIdx.x;
        const int r = idx / 16, c = idx % 16;
        const int gRow = rowBase + r;
        if (gRow < rows) {
            const float v = (result[0][r][c] + result[1][r][c]) + (result[2][r][c] + result[3][r][c]);
            const size_t out = size_t(gRow) * N + blockIdx.x * 16 + c;
            output[out] = static_cast<Out>(v * 0.25f);
            if (halfOutput) halfOutput[out] = __float2half_rn(v * 0.25f);
        }
    }
}

// Split the long K dimension more aggressively when there are few M tiles.
// The register kernel uses eight partials for its four-warp reduction.
constexpr int HcFp8DownSplits(int rows) {
    if (rows <= 64) return 8;
    if (rows <= 256) return 16;
    return rows <= 1024 ? 8 : 4;
}

template<int splits>
static void LaunchHcFp8Down(const CUtensorMap &aMap, const CUtensorMap &bMap, const HcBlockScales &scales, float *partial,
                            half *out, int rows, cudaStream_t stream) {
    constexpr int BM = 64, BN = 64, BK = 64, WM = 2, WN = 2, st = 2;
    constexpr int bytes = (st * BK * (BM * 2 + BN) + 8 * st + 127) / 128 * 128;
    auto fn = HcFp8DownPartial<BM, BN, BK, WM, WN, splits, st>;
    static_assert(bytes <= 48 * 1024);
    LaunchHcPdl(fn, dim3(LR / BN, (rows + BM - 1) / BM, splits), dim3(WM * WN * 32), bytes, stream, true,
                aMap, bMap, scales, partial, rows);
    const int pairs = rows * LR / 2;
    LaunchHcPdl(HcFp8DownSilu<splits>, dim3((pairs + 255) / 256), dim3(256), 0, stream, true,
                reinterpret_cast<const float2 *>(partial), reinterpret_cast<half2 *>(out), pairs);
}


template<int BM, int BN, int BK, int WM, int WN, int Splits, int Stages, int MinBlocks>
__global__ __launch_bounds__((WM * WN + 1) * 32, MinBlocks)
void HcFp8DownPartialWs(const __grid_constant__ CUtensorMap aMap, const __grid_constant__ CUtensorMap bMap,
                        const __grid_constant__ HcBlockScales scales, float *partial, int rows) {
    constexpr int AM = BM / WM / 16, AN = BN / WN / 8;
    constexpr int totalKB = D / 128, stepsPerKB = 128 / BK;
    const int sp = blockIdx.z;
    const int kb0 = (sp * totalKB) / Splits;
    const int kb1 = ((sp + 1) * totalKB) / Splits;
    const int steps = (kb1 - kb0) * stepsPerKB;
    const int k0 = kb0 * 128;
    struct Storage {
        alignas(128) half a[Stages][BM][BK];
        alignas(128) uint8_t b[Stages][BN][BK];
        alignas(8) uint64_t full[Stages], empty[Stages];
    };
    extern __shared__ __align__(1024) char storage[];
    auto &sm = *reinterpret_cast<Storage *>(storage);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) {
            mbar_init(&sm.full[s], 1);
            mbar_init(&sm.empty[s], WM * WN);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == WM * WN) {
        if (lane != 0) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaGridDependencySynchronize();
        asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
        for (int step = 0; step < steps; ++step) {
            const int st = step % Stages, k = k0 + step * BK;
            if (step >= Stages) mbar_wait(&sm.empty[st], ((step / Stages) - 1) & 1);
            mbar_expect(&sm.full[st], BK * (BM * 2 + BN));
            tma_2d(sm.a[st], &aMap, k, m0, &sm.full[st]);
            tma_2d(sm.b[st], &bMap, k, n0, &sm.full[st]);
        }
        return;
    }
    const int wm = warp / WN, wn = warp % WN;
    float acc[AM][AN][4]{}, block[AM][AN][4]{};
    const int nScaleRow = ((n0 + wn * AN * 8) / 128) * totalKB;
    for (int step = 0; step < steps; ++step) {
        const int st = step % Stages;
        mbar_wait(&sm.full[st], (step / Stages) & 1);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[AM][4];
            #pragma unroll
            for (int m = 0; m < AM; ++m) {
                const int row = (wm * AM + m) * 16 + (lane & 15);
                const int ch = (kk / 8 + (lane >> 4)) ^ ((row / (64 / BK)) & (BK / 8 - 1));
                ldsm4(af[m], sm.a[st][row] + ch * 8);
            }
            #pragma unroll
            for (int n = 0; n < AN; ++n) {
                const int col = (wn * AN + n) * 8 + (lane >> 2);
                const int chunk = (kk / 16) ^ ((col / (128 / BK)) & (BK / 16 - 1));
                const uint8_t *w = sm.b[st][col] + chunk * 16 + (lane & 3) * 2;
                const uint32_t b0 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w)));
                const uint32_t b1 = HcHalf2Bits(E4m3Pair(*reinterpret_cast<const uint16_t *>(w + 8)));
                #pragma unroll
                for (int m = 0; m < AM; ++m) mma_f32(block[m][n], af[m], b0, b1);
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
        if ((step + 1) % stepsPerKB == 0) {
            const float scale = scales.v[nScaleRow + kb0 + step / stepsPerKB];
            #pragma unroll
            for (int m = 0; m < AM; ++m)
                #pragma unroll
                for (int n = 0; n < AN; ++n)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[m][n][e] = fmaf(block[m][n][e], scale, acc[m][n][e]);
                        block[m][n][e] = 0.f;
                    }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    #pragma unroll
    for (int m = 0; m < AM; ++m)
        #pragma unroll
        for (int n = 0; n < AN; ++n) {
            const int col = n0 + (wn * AN + n) * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + (wm * AM + m) * 16 + (lane >> 2) + h * 8;
                if (row < rows) *reinterpret_cast<float2 *>(partial + (size_t(sp) * rows + row) * LR + col) = {acc[m][n][2 * h], acc[m][n][2 * h + 1]};
            }
        }
}

constexpr int kHcDownWsSmemBytes = (3 * 64 * (64 * 2 + 128) + 16 * 3 + 127) / 128 * 128;
constexpr int kHcDownWsSplits = 8;

static void LaunchHcFp8DownWs(const CUtensorMap &aMap, const CUtensorMap &bMap, const HcBlockScales &scales,
                               float *partial, half *out, int rows, cudaStream_t stream) {
    auto fn = HcFp8DownPartialWs<64, 128, 64, 1, 8, kHcDownWsSplits, 3, 2>;
    // Start the producer after the preceding wave retires.
    LaunchHcPdl(fn, dim3(LR / 128, (rows + 63) / 64, kHcDownWsSplits), dim3(288), kHcDownWsSmemBytes, stream, false,
                aMap, bMap, scales, partial, rows);
    const int pairs = rows * LR / 2;
    LaunchHcPdl(HcFp8DownSilu<kHcDownWsSplits>, dim3((pairs + 255) / 256), dim3(256), 0, stream, true,
                reinterpret_cast<const float2 *>(partial), reinterpret_cast<half2 *>(out), pairs);
}
