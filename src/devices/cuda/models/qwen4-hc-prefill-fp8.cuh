__global__ void HcPackNormalized(const float4 *input, uint2 *packed, int count) {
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
__global__ void HcFp8DownSilu(const float2 *partial, half2 *out, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (i < pairs) {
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("fence.proxy.async.global;" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
static void LaunchHcFp8Down(const CUtensorMap &aMap, const CUtensorMap &bMap, const HcBlockScales &scales, float *partial,
                            half *out, int rows, cudaStream_t stream) {
    constexpr int BM = 64, BN = 64, BK = 64, WM = 2, WN = 2, splits = 8, st = 2;
    constexpr int bytes = (st * BK * (BM * 2 + BN) + 8 * st + 127) / 128 * 128;
    auto fn = HcFp8DownPartial<BM, BN, BK, WM, WN, splits, st>;
    static_assert(bytes <= 48 * 1024);
    LaunchHcPdl(fn, dim3(LR / BN, (rows + BM - 1) / BM, splits), dim3(WM * WN * 32), bytes, stream, true,
                aMap, bMap, scales, partial, rows);
    const int pairs = rows * LR / 2;
    LaunchHcPdl(HcFp8DownSilu<splits>, dim3((pairs + 255) / 256), dim3(256), 0, stream, true,
                reinterpret_cast<const float2 *>(partial), reinterpret_cast<half2 *>(out), pairs);
}
