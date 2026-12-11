// Derived from Strata src/kernels/cuda/fused_gdn.cu at
// 9f7d977d220e9fdf2ec53cf2620cdadac1cfb24e. See third_party/strata.
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once
namespace fastllm_strata_gdn {
constexpr int S = 128;
__device__ __forceinline__ float GdnToFloat(half x) { return __half2float(x); }
__device__ __forceinline__ float GdnToFloat(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T = half>
struct RequestT {
    using Scalar = T;
    const float *qkv;
    const T *alpha, *beta, *gate;
    const float *state;
    float *nextState;
    T *output;
};
template <typename T = half>
struct RequestsT {
    using Scalar = T;
    // Reserve the trailing kernel parameters within the portable 4 KiB argument limit.
    static constexpr int CAPACITY = (4096 - 256) / sizeof(RequestT<T>);
    RequestT<T> items[CAPACITY];
    __device__ __forceinline__ const RequestT<T> &Get(int b) const { return items[b]; }
};
template <typename T = half>
struct IndirectRequestsT {
    using Scalar = T;
    const float *qkvBase;
    const T *alphaBase, *betaBase, *gateBase;
    float *const *states;
    T *outputBase;
    size_t qkvStride, gateStride, outputStride;
    int valueHeads;
    __device__ __forceinline__ RequestT<T> Get(int b) const {
        float *st = states[b];
        return RequestT<T>{
            qkvBase + size_t(b) * qkvStride,
            alphaBase + size_t(b) * valueHeads,
            betaBase + size_t(b) * valueHeads,
            gateBase + size_t(b) * gateStride,
            st, st,
            outputBase + size_t(b) * outputStride
        };
    }
};
using Request = RequestT<half>;
using Requests = RequestsT<half>;
using IndirectRequests = IndirectRequestsT<half>;
// FastLLM adapter: [head,K,V] state and grouped value heads, explicit
// state input/output for safe tuning, original Q/K normalization and FP16
// output boundaries. Independent requests occupy grid.y; no logical row cap.
template<int RG, bool PDL = false, class Batch = Requests>
__global__ __launch_bounds__(S * RG) void step_norm_kernel(Batch requests,
        const float *aLog, const float *dtBias, const float *gamma,
        int keyHeads, int valueHeads, float recurrentEps, float normEps,
        float inverseHead, bool tiledOutput) {
    constexpr int RPG = S / RG;
    static_assert(RG == 1 || RG == 2 || RG == 4);
    const auto a = requests.Get(blockIdx.y);
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col, repeat = valueHeads / keyHeads;
    const int qh = head / repeat;
    const float *q = a.qkv + qh * S;
    const float *k = a.qkv + (keyHeads + qh) * S;
    const float *v = a.qkv + (2 * keyHeads + head) * S;
    __shared__ float sk[S], sq[S], scales[2], gates[2];
    __shared__ float red_kv[RG][S], red_o[RG][S];
    __shared__ __align__(8) float core[S];
    float s[RPG];
    const size_t offset = (size_t)head * S * S + rg * RPG * S + col;
    const float *base = a.state + offset;
    float *next = a.nextState + offset;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * S];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    if (tid < 32) {
        const float4 qv = reinterpret_cast<const float4 *>(q)[tid];
        const float4 kv = reinterpret_cast<const float4 *>(k)[tid];
        float qs = qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w;
        float ks = kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            qs += __shfl_down_sync(0xffffffffu, qs, o);
            ks += __shfl_down_sync(0xffffffffu, ks, o);
        }
        if (tid == 0) {
            scales[0] = rsqrtf(qs / S + recurrentEps);
            scales[1] = rsqrtf(ks / S + recurrentEps);
        }
    }
    if (tid == 0) {
        const float alpha = GdnToFloat(a.alpha[head]) + dtBias[head];
        const float beta = GdnToFloat(a.beta[head]);
        const float softplus = alpha > 20.f ? alpha : log1p(expf(alpha));
        gates[0] = 1.0 / (1.0 + expf(-beta));
        gates[1] = expf(-expf(aLog[head]) * softplus);
    }
    __syncthreads();
    if (rg == 0) {
        sq[col] = q[col] * scales[0] * inverseHead;
        sk[col] = k[col] * scales[1] * inverseHead;
    }
    __syncthreads();
    if (rg == 0) sq[col] *= inverseHead;
    __syncthreads();
    const float g = gates[1];
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        // Match the reference recurrence: decay each state element before the key reduction.
        s[r] *= g;
        kv += s[r] * sk[rg * RPG + r];
    }
    red_kv[rg][col] = kv;
    __syncthreads();
    float kv_col = red_kv[0][col];
#pragma unroll
    for (int group = 1; group < RG; ++group) kv_col += red_kv[group][col];
    const float delta = (v[col] - kv_col) * gates[0];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] += sk[rg * RPG + r] * delta;
        o += s[r] * sq[rg * RPG + r];
        next[r * S] = s[r];
    }
    red_o[rg][col] = o;
    __syncthreads();
    if (rg == 0) {
        float oc = red_o[0][col];
#pragma unroll
        for (int group = 1; group < RG; ++group) oc += red_o[group][col];
        core[col] = oc;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (tid < 32) {
        const int outputHead = tiledOutput ? (head % repeat) * keyHeads + qh : head;
        Qwen4GdnOutputGateExactDevice(core, gamma, a.gate + head * S,
            a.output + outputHead * S, normEps);
    }
}

// High-occupancy 1-row tiled GDN step_norm kernel (grid = valueHeads * (128 / VTILE) = 256 CTAs).
// Saturates all 110 SMs for the 2.1 MB recurrent state read/write (~1154 GB/s vs 731 GB/s for 32 CTAs),
// pre-loads recurrent state BEFORE cudaGridDependencySynchronize() to hide Conv1D, and runs
// exact Qwen4GdnOutputGateExactDevice deterministically on the last-arriving tile per head.
template<int VTILE = 16, int KGROUPS = 8, bool PDL = false, class Batch = Requests>
__global__ __launch_bounds__(VTILE * KGROUPS)
void step_norm_tiled_kernel(
        Batch requests,
        const float * __restrict__ aLog, const float * __restrict__ dtBias,
        const float * __restrict__ gamma,
        float * __restrict__ coreScratch, int * __restrict__ arriveCount,
        int keyHeads, int valueHeads, float recurrentEps, float normEps,
        float inverseHead, bool tiledOutput) {
    constexpr int TILES = S / VTILE;
    constexpr int KPER = S / KGROUPS;
    static_assert(VTILE * KGROUPS == 128, "step_norm_tiled_kernel requires 128 threads");

    const int head = blockIdx.x / TILES;
    const int tile = blockIdx.x - head * TILES;
    const int b = blockIdx.y;
    const auto a = requests.Get(b);
    const int tid = threadIdx.x;
    const int tx = tid & (VTILE - 1);
    const int ty = tid / VTILE;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vcol = tile * VTILE + tx;
    const int kBase = ty * KPER;
    const int repeat = valueHeads / keyHeads;
    const int qh = head / repeat;

    const size_t headBase = (size_t)head * S * S;
    const float *stateIn = a.state + headBase;
    float *stateOut = a.nextState + headBase;

    float s[KPER];
#pragma unroll
    for (int r = 0; r < KPER; ++r) {
        s[r] = stateIn[(kBase + r) * S + vcol];
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    const float *q = a.qkv + qh * S;
    const float *k = a.qkv + (keyHeads + qh) * S;
    const float *v = a.qkv + (2 * keyHeads + head) * S;

    constexpr int reductionRows = VTILE < 32 ? (VTILE * KGROUPS) / 32 : KGROUPS;
    __shared__ float sq[S], sk[S], warpQ[4], warpK[4], gates[2];
    __shared__ float redKv[reductionRows][VTILE + 1], redO[reductionRows][VTILE + 1];
    __shared__ __align__(8) float sCore[S];
    __shared__ int sIsLast;

    const float qr = q[tid];
    const float kr = k[tid];
    float qs = qr * qr;
    float ks = kr * kr;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qs += __shfl_down_sync(0xffffffffu, qs, o);
        ks += __shfl_down_sync(0xffffffffu, ks, o);
    }
    if (lane == 0) {
        warpQ[warp] = qs;
        warpK[warp] = ks;
    }
    if (tid == 0) {
        const float alpha = GdnToFloat(a.alpha[head]) + dtBias[head];
        const float beta = GdnToFloat(a.beta[head]);
        const float softplus = alpha > 20.f ? alpha : log1p(expf(alpha));
        gates[0] = 1.0 / (1.0 + expf(-beta));
        gates[1] = expf(-expf(aLog[head]) * softplus);
    }
    __syncthreads();

    const float qScale = rsqrtf((warpQ[0] + warpQ[1] + warpQ[2] + warpQ[3]) / S + recurrentEps);
    const float kScale = rsqrtf((warpK[0] + warpK[1] + warpK[2] + warpK[3]) / S + recurrentEps);
    sq[tid] = (qr * qScale * inverseHead) * inverseHead;
    sk[tid] = kr * kScale * inverseHead;
    __syncthreads();

    const float g = gates[1];
    const float vVal = __ldg(v + vcol);
    float kvPart = 0.f;
#pragma unroll
    for (int r = 0; r < KPER; ++r) {
        s[r] *= g;
        kvPart = fmaf(s[r], sk[kBase + r], kvPart);
    }
    if constexpr (VTILE < 32) {
#pragma unroll
        for (int offset = 16; offset >= VTILE; offset >>= 1)
            kvPart += __shfl_xor_sync(0xffffffffu, kvPart, offset);
        if (lane < VTILE) redKv[warp][tx] = kvPart;
    } else {
        redKv[ty][tx] = kvPart;
    }
    __syncthreads();

    float kvCol = redKv[0][tx];
#pragma unroll
    for (int w = 1; w < reductionRows; ++w) kvCol += redKv[w][tx];
    const float delta = (vVal - kvCol) * gates[0];

    float oPart = 0.f;
#pragma unroll
    for (int r = 0; r < KPER; ++r) {
        s[r] = fmaf(sk[kBase + r], delta, s[r]);
        oPart = fmaf(s[r], sq[kBase + r], oPart);
        stateOut[(kBase + r) * S + vcol] = s[r];
    }
    if constexpr (VTILE < 32) {
#pragma unroll
        for (int offset = 16; offset >= VTILE; offset >>= 1)
            oPart += __shfl_xor_sync(0xffffffffu, oPart, offset);
        if (lane < VTILE) redO[warp][tx] = oPart;
    } else {
        redO[ty][tx] = oPart;
    }
    __syncthreads();

    const int headSlot = b * valueHeads + head;
    float *headCore = coreScratch + (size_t)headSlot * S;
    if (ty == 0) {
        float oc = redO[0][tx];
#pragma unroll
        for (int w = 1; w < reductionRows; ++w) oc += redO[w][tx];
        __stcg(headCore + vcol, oc);
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(arriveCount + headSlot, 1) + 1;
        sIsLast = (arr == TILES) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCount + headSlot, 0);
    }
    __syncthreads();
    if (sIsLast) {
        __threadfence();
        sCore[tid] = __ldcg(headCore + tid);
        __syncthreads();
        if (tid < 32) {
            const int outputHead = tiledOutput ? (head % repeat) * keyHeads + qh : head;
            Qwen4GdnOutputGateExactDevice(sCore, gamma, a.gate + head * S,
                a.output + outputHead * S, normEps);
        }
        __syncthreads();
        __threadfence();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}
} // namespace fastllm_strata_gdn
