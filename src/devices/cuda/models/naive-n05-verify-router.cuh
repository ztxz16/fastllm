#pragma once
#include <cfloat>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "devices/cuda/fastllm-cuda-ordered-reduce.cuh"

namespace naive_verify_router {
constexpr int Hidden = 4096, Experts = 256, Top = 8;

// Match RouterTile4096's per-lane FMAs and its two ascending reduction trees.
// Four warps per expert, two independent experts per block.
__device__ __forceinline__ float ExactProbability(const __nv_bfloat16 *input, const float *weight,
                                                  float *warpSums) {
    const int t = threadIdx.x % 128;
    float2 acc{};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int col = 2 * t + 256 * k;
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(input + col));
        const float2 b = *reinterpret_cast<const float2 *>(weight + col);
        acc.x = fmaf(a.x, b.x, acc.x);
        acc.y = fmaf(a.y, b.y, acc.y);
    }
    float sum = acc.x + acc.y;
    #pragma unroll
    for (int d = 1; d < 16; d *= 2) sum += __shfl_down_sync(~0u, sum, d);
    if (t % 16 == 0) warpSums[t / 16] = sum;
    __syncthreads();
    sum = warpSums[t % 8];
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) sum += __shfl_down_sync(~0u, sum, d, 8);
    return 1.0 / (1.0 + expf(-sum));
}

__device__ __forceinline__ float RankKey(float probability, float bias) {
    const float key = probability + bias;
    return isfinite(key) ? key : -FLT_MAX;
}

// One warp selects all eight experts. Identical keys prefer the smaller ID.
// Leave the unselected keys in registers for the eighth/ninth margin test.
__device__ __forceinline__ void Select(const float *keys, float (&remaining)[8], int (&ids)[Top],
                                       float (&best)[Top]) {
    const int first = (threadIdx.x % 32) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) remaining[i] = keys[first + i];
    #pragma unroll
    for (int k = 0; k < Top; ++k) {
        auto winner = fastllm::cuda::WarpArgMax(remaining, first, Experts);
        ids[k] = winner.index;
        best[k] = winner.value;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (first + i == winner.index) remaining[i] = -CUDART_INF_F;
    }
}

__global__ void Finish(const float *products, const __nv_bfloat16 *input, const float *weight,
                       const float *bias, int *indices, float *scores, int rows, bool normalize, float scale) {
    const int row = blockIdx.x, expert = threadIdx.x, group = expert / 128;
    const int plane = rows * Experts;
    __shared__ float probabilities[Experts], keys[Experts], selectedKeys[Top], warpSums[2][8];
    __shared__ int selected[Top], candidates[Experts], numCandidates;
    __shared__ unsigned closeRanks;
    const float *p = products + row * Experts + expert;
    float probability = 1.f / (1.f + expf(-((p[0] + p[plane]) + p[2 * plane])));
    probabilities[expert] = isfinite(probability) ? probability : 0.f;
    keys[expert] = RankKey(probability, bias[expert]);
    __syncthreads();

    // Twice the observed maximum absolute key error on the C512 calibration round.
    // This guard also covers near ties within the returned order.
    constexpr float margin = 1.2e-5f;
    if (expert < 32) {
        float remaining[8], best[Top];
        int ids[Top];
        Select(keys, remaining, ids, best);
        unsigned mask = 0;
        #pragma unroll
        for (int k = 0; k < Top - 1; ++k)
            if (best[k + 1] > -FLT_MAX && best[k] - best[k + 1] <= margin) mask |= 3u << k;
        float runnerUp = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < 8; ++i) runnerUp = fmaxf(runnerUp, remaining[i]);
        if (__any_sync(~0u, best[Top - 1] > -FLT_MAX && runnerUp >= best[Top - 1] - margin))
            mask |= 1u << (Top - 1);
        #pragma unroll
        for (int k = 0; k < Top; ++k)
            if (expert == k) { selected[k] = ids[k]; selectedKeys[k] = best[k]; }
        if (expert == 0) { closeRanks = mask; numCandidates = 0; }
    }
    __syncthreads();
    if (closeRanks) {
        bool close = false;
        #pragma unroll
        for (int k = 0; k < Top; ++k)
            close |= (closeRanks & (1u << k)) && fabsf(keys[expert] - selectedKeys[k]) <= margin;
        if (close) candidates[atomicAdd(&numCandidates, 1)] = expert;
        __syncthreads();
        for (int start = 0; start < numCandidates; start += 2) {
            const int i = start + group, e = candidates[min(i, numCandidates - 1)];
            const float value = ExactProbability(input + size_t(row) * Hidden,
                                                  weight + size_t(e) * Hidden, warpSums[group]);
            if (expert % 128 == 0 && i < numCandidates) {
                probabilities[e] = isfinite(value) ? value : 0.f;
                keys[e] = RankKey(value, bias[e]);
            }
            __syncthreads();
        }
        if (expert < 32) {
            float remaining[8], best[Top];
            int ids[Top];
            Select(keys, remaining, ids, best);
            #pragma unroll
            for (int k = 0; k < Top; ++k) if (expert == k) selected[k] = ids[k];
        }
        __syncthreads();
    }
    if (expert < Top) {
        float sum = 0.f;
        if (normalize) {
            #pragma unroll
            for (int k = 0; k < Top; ++k) sum += probabilities[selected[k]];
        }
        const int e = selected[expert];
        indices[row * Top + expert] = e;
        scores[row * Top + expert] = probabilities[e] / (sum > 1.e-20f ? sum : 1.f) * scale;
    }
}

// Bit-exact match to fastllm_blackwell_mega::math::get_ue8m0_sf_exp<float_e4m3_t, float>.
__device__ __forceinline__ uint32_t Ue8m0ExpFp8(float amax) {
    const uint32_t amaxBits = __float_as_uint(amax);
    const uint32_t roundedExp = (amaxBits + 0x7fffffu - 0x600000u) >> 23;
    return max(roundedExp, 113u) - 8u;
}
__device__ __forceinline__ float Ue8m0Inv(uint32_t exp) {
    return __uint_as_float((254u - exp) << 23);
}
struct alignas(16) RouterPackValues { __nv_bfloat162 pairs[4]; };

__device__ __forceinline__ void PackActivationGroup(const __nv_bfloat16 *input, int offset,
        uint2 *qx, uint8_t *sf) {
    const RouterPackValues values = reinterpret_cast<const RouterPackValues *>(input)[offset];
    float2 pairs[4];
    float amax = fabsf(__low2float(values.pairs[0]));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __bfloat1622float2(values.pairs[i]);
        amax = fmaxf(amax, fmaxf(fabsf(pairs[i].x), fabsf(pairs[i].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t exp = Ue8m0ExpFp8(amax);
    const float inverse = Ue8m0Inv(exp);
    uint32_t packed[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 a = pairs[2 * i], b = pairs[2 * i + 1];
        const uint32_t lo = __nv_fp8x2_e4m3(make_float2(a.x * inverse, a.y * inverse)).__x;
        const uint32_t hi = __nv_fp8x2_e4m3(make_float2(b.x * inverse, b.y * inverse)).__x;
        packed[i] = lo | (hi << 16);
    }
    qx[offset] = make_uint2(packed[0], packed[1]);
    if ((offset & 3) == 0) sf[offset / 4] = static_cast<uint8_t>(exp);
}

// Dual-role fused router finish + MegaMoE FP8/UE8M0 row packing:
// Warp 0 selects top-8 experts while Warps 1..7 quantize input[row] -> qx/sf in parallel.
template <bool Contiguous = false>
__global__ void FinishAndPrepare(const float *products, const __nv_bfloat16 *input, const float *weight,
        const float *bias, int rows, bool normalize, float scale,
        uint2 *qx, uint8_t *sf, int64_t *qi, float *qs, const int *live, uint64_t *combineReady, int ranks) {
    const int row = blockIdx.x, expert = threadIdx.x, group = expert / 128;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (expert == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (row == 0 && expert < ranks) combineReady[expert] = 0;
    const bool valid = !live || live[row] > 0;
    if (!valid) {
        if (expert < Top) {
            const int slot = row * Top + expert;
            qi[slot] = -1;
            qs[slot] = 0.f;
        }
        for (int col = expert; col < Hidden / 8; col += Experts) {
            const int offset = row * (Hidden / 8) + col;
            qx[offset] = make_uint2(0u, 0u);
            if ((col & 3) == 0) sf[offset / 4] = 0;
        }
        return;
    }
    const int plane = rows * Experts;
    __shared__ float probabilities[Experts], keys[Experts], selectedKeys[Top], warpSums[2][8];
    __shared__ int selected[Top], candidates[Experts], numCandidates;
    __shared__ unsigned closeRanks;
    const float *p = Contiguous ? (products + size_t(row) * (3 * Experts) + expert) : (products + row * Experts + expert);
    const int stride = Contiguous ? Experts : plane;
    float probability = 1.f / (1.f + expf(-((p[0] + p[stride]) + p[2 * stride])));
    probabilities[expert] = isfinite(probability) ? probability : 0.f;
    keys[expert] = RankKey(probability, bias[expert]);
    __syncthreads();

    constexpr float margin = 1.2e-5f;
    if (expert < 32) {
        float remaining[8], best[Top];
        int ids[Top];
        Select(keys, remaining, ids, best);
        unsigned mask = 0;
        #pragma unroll
        for (int k = 0; k < Top - 1; ++k)
            if (best[k + 1] > -FLT_MAX && best[k] - best[k + 1] <= margin) mask |= 3u << k;
        float runnerUp = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < 8; ++i) runnerUp = fmaxf(runnerUp, remaining[i]);
        if (__any_sync(~0u, best[Top - 1] > -FLT_MAX && runnerUp >= best[Top - 1] - margin))
            mask |= 1u << (Top - 1);
        #pragma unroll
        for (int k = 0; k < Top; ++k)
            if (expert == k) { selected[k] = ids[k]; selectedKeys[k] = best[k]; }
        if (expert == 0) { closeRanks = mask; numCandidates = 0; }
    } else {
        // 224 threads = 7 warps; 512 = 16 warps, so every iteration has full active warps.
        for (int col = expert - 32; col < Hidden / 8; col += 224) {
            PackActivationGroup(input, row * (Hidden / 8) + col, qx, sf);
        }
    }
    __syncthreads();
    if (closeRanks) {
        bool close = false;
        #pragma unroll
        for (int k = 0; k < Top; ++k)
            close |= (closeRanks & (1u << k)) && fabsf(keys[expert] - selectedKeys[k]) <= margin;
        if (close) candidates[atomicAdd(&numCandidates, 1)] = expert;
        __syncthreads();
        for (int start = 0; start < numCandidates; start += 2) {
            const int i = start + group, e = candidates[min(i, numCandidates - 1)];
            const float value = ExactProbability(input + size_t(row) * Hidden,
                                                  weight + size_t(e) * Hidden, warpSums[group]);
            if (expert % 128 == 0 && i < numCandidates) {
                probabilities[e] = isfinite(value) ? value : 0.f;
                keys[e] = RankKey(value, bias[e]);
            }
            __syncthreads();
        }
        if (expert < 32) {
            float remaining[8], best[Top];
            int ids[Top];
            Select(keys, remaining, ids, best);
            #pragma unroll
            for (int k = 0; k < Top; ++k) if (expert == k) selected[k] = ids[k];
        }
        __syncthreads();
    }
    if (expert < Top) {
        float sum = 0.f;
        if (normalize) {
            #pragma unroll
            for (int k = 0; k < Top; ++k) sum += probabilities[selected[k]];
        }
        const int e = selected[expert];
        const int slot = row * Top + expert;
        qi[slot] = e;
        qs[slot] = probabilities[e] / (sum > 1.e-20f ? sum : 1.f) * scale;
    }
}

// PDL-overlapped exact top-8 selection + MegaMoE FP8/UE8M0 prepack.
// Before cudaGridDependencySynchronize(), quantizes input -> (qx, sf), clears combineReady,
// and preloads bias in parallel with RouterPairs4096. After sync, reads 256 L2 floats + 1-warp Top-8.
template <bool WaitPdl = false>
__global__ void SelectAndPrepack(const float *probs, const __nv_bfloat16 *input, const float *bias,
        int32_t *indices, float *scores, int rows, bool normalize, float scale,
        uint2 *qx, uint8_t *sf, int64_t *qi, float *qs,
        const int *live, uint64_t *combineReady, int ranks) {
    const int row = blockIdx.x, expert = threadIdx.x;
    if (row == 0 && expert < ranks) combineReady[expert] = 0;
    const float bVal = bias[expert];
    const bool valid = !live || live[row] > 0;
    if (!valid) {
        for (int col = expert; col < Hidden / 8; col += Experts) {
            const int offset = row * (Hidden / 8) + col;
            qx[offset] = make_uint2(0u, 0u);
            if ((col & 3) == 0) sf[offset / 4] = 0;
        }
    } else {
        for (int col = expert; col < Hidden / 8; col += Experts) {
            PackActivationGroup(input, row * (Hidden / 8) + col, qx, sf);
        }
    }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WaitPdl) {
        cudaGridDependencySynchronize();
        if (expert == 0) cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    if (!valid) {
        if (expert < Top) {
            const int slot = row * Top + expert;
            qi[slot] = -1;
            qs[slot] = 0.f;
            indices[slot] = 0;
            scores[slot] = 0.f;
        }
        return;
    }
    __shared__ float probabilities[Experts], keys[Experts];
    __shared__ int selected[Top];
    const float prob = probs[size_t(row) * Experts + expert];
    probabilities[expert] = isfinite(prob) ? prob : 0.f;
    keys[expert] = RankKey(prob, bVal);
    __syncthreads();
    if (expert < 32) {
        float remaining[8], best[Top];
        int ids[Top];
        Select(keys, remaining, ids, best);
        #pragma unroll
        for (int k = 0; k < Top; ++k)
            if (expert == k) selected[k] = ids[k];
    }
    __syncthreads();
    if (expert < Top) {
        float sum = 0.f;
        if (normalize) {
            #pragma unroll
            for (int k = 0; k < Top; ++k) sum += probabilities[selected[k]];
        }
        const int chosen = selected[expert];
        const int slot = row * Top + expert;
        const float w = probabilities[chosen] / (sum > 1.e-20f ? sum : 1.f) * scale;
        qi[slot] = chosen;
        qs[slot] = w;
        indices[slot] = chosen;
        scores[slot] = w;
    }
}
} // namespace naive_verify_router
