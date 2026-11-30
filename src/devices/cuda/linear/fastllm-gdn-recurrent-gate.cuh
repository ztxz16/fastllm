#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fastllm::gdn {
template <int Width>
__device__ __forceinline__ float BroadcastSum(float value) {
#pragma unroll
    for (int offset = Width / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset, Width);
    return __shfl_sync(0xffffffffu, value, 0, Width);
}

__device__ __forceinline__ float HeadInvRms(const half *row, int lane, float eps) {
    const half2 *pairs = reinterpret_cast<const half2 *>(row);
    float2 a = __half22float2(pairs[lane]), b = __half22float2(pairs[lane + 32]);
    float left = BroadcastSum<32>(a.x*a.x + a.y*a.y);
    float right = BroadcastSum<32>(b.x*b.x + b.y*b.y);
    return rsqrtf((left + right) / 128.f + eps);
}

// One CTA owns a value head. Each eight-lane group updates one [V,K] state
// row. Its rounded output stays in shared memory until the whole head is normalized.
static __global__ __launch_bounds__(1024) void RecurrentGate128(
        const half *conv, const half *ba, const float *norm, const float *aLog,
        const float *dt, const half *z, const float *weight, half *state,
        const int *slot, half *out, int keyHeads, int valueHeads, float eps, float qScale) {
    const int tid = threadIdx.x, head = blockIdx.x, lane = tid % 32;
    const half *q = conv + (head / (valueHeads / keyHeads)) * 128;
    const half *k = q + keyHeads * 128;
    const half *v = conv + (2 * keyHeads + head) * 128;
    __shared__ float nq[128], nk[128], decay, beta, outputInvRms;
    __shared__ __align__(4) half raw[128];
    if (tid < 32) {
        float qs = HeadInvRms(q, lane, eps), ks = HeadInvRms(k, lane, eps);
#pragma unroll
        for (int j = lane; j < 128; j += 32) {
            nq[j] = float(q[j]) * qs * norm[j] * qScale;
            nk[j] = float(k[j]) * ks * norm[j];
        }
    }
    if (tid == 32) {
        float a = float(ba[valueHeads + head]) + dt[head];
        float sp = a > 20.f ? a : (a < -20.f ? __expf(a) : __logf(1.f + __expf(a)));
        decay = __expf(-__expf(aLog[head]) * sp);
        beta = 1.f / (1.f + __expf(-float(ba[head])));
    }
    const int row = tid / 8, col = (tid % 8) * 8;
    half *stateRow = state + ((size_t(*slot) * valueHeads + head) * 128 + row) * 128;
    uint4 packs[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) packs[i] = *reinterpret_cast<const uint4 *>(stateRow + col + i*64);
    __syncthreads();
    float history[16], keys[16], dot = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int channel = col + (j / 8) * 64 + j % 8;
        history[j] = float(reinterpret_cast<const half *>(&packs[j/8])[j%8]) * decay;
        keys[j] = nk[channel];
        dot += history[j] * keys[j];
    }
    float delta = (float(v[row]) - BroadcastSum<8>(dot)) * beta;
    dot = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float updated = history[j] + keys[j] * delta;
        reinterpret_cast<half *>(&packs[j/8])[j%8] = __float2half_rn(updated);
        dot += updated * nq[col + (j / 8) * 64 + j % 8];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4 *>(stateRow + col + i*64) = packs[i];
    dot = BroadcastSum<8>(dot);
    if (tid % 8 == 0) raw[row] = __float2half_rn(dot);
    __syncthreads();
    if (tid < 32) {
        float scale = HeadInvRms(raw, lane, eps);
        if (tid == 0) outputInvRms = scale;
    }
    __syncthreads();
    if (tid < 128) {
        int i = head * 128 + tid;
        half g = z[i];
        half y = __float2half_rn(float(raw[tid]) * outputInvRms * weight[tid]);
        out[i] = __hmul(y, __hdiv(g, __hadd(__float2half(1.f), hexp(-g))));
    }
}
} // namespace fastllm::gdn
