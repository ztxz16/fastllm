#pragma once

// Qwen4 shared expert, row-major E4M3 with 128x128 scales. The router
// itself stays FP16 x FP32, with FP32 partials and the common top-8 policy.
struct SharedUpScales {
    float gateUp[128], gate[16];
    bool halfGate;
};
struct SharedDownScales { float down[64]; };

__global__ __launch_bounds__(256, 2)
void Qwen4Fp8RouteShared(const float *__restrict__ input, const half *__restrict__ router,
                         const void *__restrict__ gate, const uint8_t *__restrict__ up,
                         const Q4_GRID_CONSTANT SharedUpScales scales,
                         int *__restrict__ ids, float *__restrict__ scores, half *__restrict__ hidden,
                         Sm70MoeRouteMeta *__restrict__ meta, int *arrived, int rows, float routeScale) {
#if __CUDA_ARCH__ == 1200
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Schedule the route reductions before the independent shared projections.
    const int stripe = 2 * blockIdx.y + blockIdx.x / 64;
    const bool project = stripe >= int(gridDim.y);
    const int group = project ? stripe - gridDim.y : stripe;
    const int bid = (blockIdx.x & 63) + (project ? 64 : 0);
    rows = min(8, rows - group * 8);
    input += group * 8 * 2048;
    hidden += group * 8 * 512;
    meta += group;
    // While HC finishes, warm only the weight lines. Inputs and scratch
    // are not safe to access until the dependency is satisfied.
    const auto *src = project ? up + ((bid - 64) * 8 + (tid >> 7) * 512) * 2048
                              : reinterpret_cast<const uint8_t *>(router) + (bid % 32) * 8 * 4096;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(src + (project ? tid % 128 : tid) * 128));
    cudaGridDependencySynchronize();
    if (!tid && !bid) meta->downCount = 0;
    __shared__ RouterScratch smem;
    if (bid >= 64) {
        // Eight channels per CTA, four K slices per branch. The FP32 scale
        // multiplies each complete 128-element dot before reduction.
        const int side = warp >> 2, split = warp & 3, row = lane >> 2;
        const int col = side * 512 + (bid - 64) * 8 + row;
        float sum[2] = {};
#pragma unroll
        for (int b = split; b < 16; b += 4) {
            float acc[4] = {};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int k = b * 128 + t * 32 + (lane & 3) * 8;
                const uint2 w = __ldg(reinterpret_cast<const uint2 *>(up + col * 2048 + k));
                const uint4 x = row < rows ? fp16_mma884::LoadInput8Half<float>(input + row * 2048 + k)
                                           : make_uint4(0,0,0,0);
                mma16816::fp8Mma(acc, w.x, 0, x.x, x.y);
                mma16816::fp8Mma(acc, w.y, 0, x.z, x.w);
            }
            const float scale = scales.gateUp[(col / 128) * 16 + b];
            sum[0] = fmaf(acc[0], scale, sum[0]);
            sum[1] = fmaf(acc[1], scale, sum[1]);
        }
        const int idx = (lane & 3) * 16 + row;
        smem.sShared[side][split][idx] = sum[0];
        smem.sShared[side][split][idx + 8] = sum[1];
        __syncthreads();
        if (tid < rows * 8) {
            float v[2];
#pragma unroll
            for (int s=0; s<2; ++s) {
                const auto &p = smem.sShared[s];
                v[s] = (p[0][tid] + p[1][tid]) + (p[2][tid] + p[3][tid]);
            }
            hidden[(tid/8)*512 + (bid-64)*8 + (tid&7)] = __float2half_rn(v[0] / (1.f + __expf(-v[0])) * v[1]);
        }
        return;
    }

    // Preserve the FP32 router input. Cache its half conversion only for
    // the routed W4A16 projection, using the space in the route metadata.
    if (tid < rows * 4) {
        const int k = bid * 32 + (tid & 3) * 8;
        *reinterpret_cast<uint4 *>(meta->inputHalf[tid/4] + k) =
            fp16_mma884::LoadInput8Half<float>(input + (tid/4)*2048 + k);
    }
    const int expert = (bid & 31) * 8 + warp, split = bid >> 5;
    float dot[8] = {};
#pragma unroll 2
    for (int i=0; i<8; ++i) {
        const int k = split*1024 + i*128 + lane*4;
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(router + expert*2048 + k));
        const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
#pragma unroll
        for (int r=0; r<8; ++r) {
            const float4 x = __ldg(reinterpret_cast<const float4 *>(input + (r<rows ? r : 0)*2048 + k));
            dot[r] = fmaf(x.w, b.y, fmaf(x.z, b.x, fmaf(x.y, a.y, fmaf(x.x, a.x, dot[r]))));
        }
    }
#pragma unroll
    for (int r=0; r<8; ++r) {
#pragma unroll
        for (int d=16; d; d>>=1) dot[r] += __shfl_down_sync(0xffffffffu, dot[r], d);
        if (lane == 0) meta->routerPartials[split][r*256 + expert] = dot[r];
    }
    auto computeGate = [&]() {
        if (warp >= rows) return;
        float s = 0;
#pragma unroll 4
        for (int i=0; i<16; ++i) {
            const int k = i * 128 + lane * 4;
            uint2 w;
            if (scales.halfGate) {
                w = __ldg(reinterpret_cast<const uint2 *>(static_cast<const half *>(gate)+k));
            } else {
                const unsigned q = __ldg(static_cast<const unsigned *>(gate)+k/4);
                w = make_uint2(fp8_fused::DecodeE4m3LowPairU32(q), fp8_fused::DecodeE4m3HighPairU32(q));
            }
            const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&w.x));
            const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&w.y));
            const float4 x = __ldg(reinterpret_cast<const float4 *>(input + warp*2048 + k));
            s += (x.x*a.x + x.y*a.y + x.z*b.x + x.w*b.y) * (scales.halfGate ? 1.f : scales.gate[i]);
        }
#pragma unroll
        for (int d=16; d; d>>=1) s += __shfl_down_sync(0xffffffffu, s, d);
        if (!lane) meta->sharedGateProb[warp] = 1.f / (1.f + __expf(-s));
    };
    FinalizeRouterTile(smem, meta, arrived + group, ids + group*64, scores + group*64,
                       rows, routeScale, computeGate);
#endif
}

// One item describes the eight-or-fewer routes that already shared a W13
// load. Preserve the original token and score for every route, including
// partial tiles. The producer and consumer run on the same CUDA stream.
struct Fp8DownJob {
    int expert, count;
    int slots[8];
};

__device__ __forceinline__ Fp8DownJob *DownJobs(Sm70MoeRouteMeta *head) {
    // Router partials have been consumed before the gate/up launch.
    static_assert(sizeof(Fp8DownJob) * 64 * 8 <= sizeof(head->routerPartials));
    return reinterpret_cast<Fp8DownJob *>(head->routerPartials);
}

// Reuse the FP4 down matrix across the same eight routes as gate/up.
// Accumulate the shared and routed expert products before rounding to the output type.
struct alignas(128) Sm120SharedReduction {
    double accum[8][2048];
    int tileDone[32];
};

// Each CTA reduces two K splits for two neighboring output tiles and
// publishes both together. No activation reshuffle or extra scratch.
template<class Out>
__global__ __launch_bounds__(128, 6)
void Qwen4GroupedDownSharedFp8(
        const half *__restrict__ routed, const half *__restrict__ shared,
        uint8_t *const *__restrict__ table, const uint8_t *__restrict__ weight,
        const Q4_GRID_CONSTANT SharedDownScales scales, Sm70MoeRouteMeta *meta,
        Sm120SharedReduction *scratch, Out *output, int rows) {
#if __CUDA_ARCH__ == 1200
    const int tid = threadIdx.x, lane = tid & 31, split = tid >> 6;
    const int sub = (tid >> 5) & 1;
    const int col = lane >> 2, token = 2 * (lane & 3);
    const int tile = 2*blockIdx.x + sub, task = blockIdx.z;
    const int ntiles = (rows + 7) / 8;
    const int splits = meta->downCount + ntiles;
    cudaTriggerProgrammaticLaunchCompletion();
    if (task >= splits) return;
    __shared__ float partial[2][2][8][36];
    float frag[8] = {};
    const bool dense = task < ntiles;
    const auto *job = DownJobs(meta) + (dense ? 0 : task-ntiles);
    int valid;
    if (dense) {
        valid = min(8, rows - 8 * task);
#pragma unroll
        for (int chunk = split; chunk < 4; chunk += 2) {
            float d[8]={};
#pragma unroll
            for (int step=0; step<4; ++step) {
                const int k = chunk*128 + step*32 + (lane&3)*8;
                const auto *xptr = shared + (task*8+col)*512+k;
                const uint4 x = col<valid ? __ldg(reinterpret_cast<const uint4 *>(xptr)) : make_uint4(0,0,0,0);
#pragma unroll
                for(int j=0;j<2;j++) {
                    const auto *w=weight + (tile*32+col+16*j)*512+k;
                    const uint2 a=__ldg(reinterpret_cast<const uint2 *>(w));
                    const uint2 b=__ldg(reinterpret_cast<const uint2 *>(w+8*512));
                    mma16816::fp8Mma(d+4*j,a.x,b.x,x.x,x.y);
                    mma16816::fp8Mma(d+4*j,a.y,b.y,x.z,x.w);
                }
            }
#pragma unroll
            for (int j=0; j<8; ++j) frag[j] = fmaf(d[j], scales.down[(tile/4)*4+chunk], frag[j]);
        }
    } else {
        valid = job->count;
        const half *x = col < valid ? routed + job->slots[col]*512 : nullptr;
        mma16816::expert<512, 2048, 2>(frag, table[job->expert], tile, x, split);
    }
#pragma unroll
    for (int i=0; i<8; ++i) partial[split][sub][token+(i&1)][col+(i/2)*8]=frag[i];
    __syncthreads();
#pragma unroll
    for (int i=split; i<8; i+=2) {
        if (i<valid) {
            const int off = dense ? task : (job->slots[i]>>6);
            const int pos = dense ? i : job->slots[i]&63;
            const int r = dense ? i : meta[off].routeTokens[pos];
            const float s = dense ? meta[off].sharedGateProb[i] : meta[off].routeScores[pos];
            const float value = partial[0][sub][i][lane]+partial[1][sub][i][lane];
            atomicAdd(&scratch[off].accum[r][tile*32+lane],double(value*s));
        }
    }
    __syncthreads();
    int last = 0;
    if (!tid) {
        int old;
        int *counter = scratch->tileDone + blockIdx.x;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0,[%1],1;" : "=r"(old) : "l"(counter) : "memory");
        last = old == splits-1;
        if (last) *counter = 0;
    }
    if (__syncthreads_or(last)) {
        for (int r=split; r<rows; r+=2) {
            const int c=tile*32+lane;
            double &dst=scratch[r/8].accum[r%8][c];
            output[r*2048+c]=static_cast<Out>(float(dst));
            dst=0.f;
        }
    }
#endif
}
