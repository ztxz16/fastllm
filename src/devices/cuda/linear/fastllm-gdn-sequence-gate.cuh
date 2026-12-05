#pragma once
#include "fastllm-gdn-head-norm.cuh"
#include <cooperative_groups.h>

namespace fastllm::gdn {
struct alignas(16) StatePack { half values[8]; };

// Four adjacent lanes own the 32 virtual lanes of the original warp.
// Retain its reduction order while moving 16 bytes per state load/store.
__device__ __forceinline__ float ReduceStateDot(float (&sum)[8]) {
    #pragma unroll
    for (int offset = 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (float &v : sum) v += __shfl_down_sync(0xffffffff, v, offset, 4);
    }
    #pragma unroll
    for (int offset = 4; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0; i < offset; ++i) sum[i] += sum[i + offset];
    }
    return __shfl_sync(0xffffffff, sum[0], 0, 4);
}

template<int MaxSteps> struct SequenceSnapshots { half *state[MaxSteps - 1]; };
struct SequenceStateTable { half *const *inputs, *const *outputs; };

struct PrefixLayer {
    static constexpr int maxUpdates = 6, updateWidth = 2 * 128 + 1;
    const half *first;
    half *dst;
    const float *updates[maxUpdates];
    int heads;
};

// A pair of CTAs owns one 128-channel head. Each updates 64 independent
// state rows and sends their rounded outputs to the CTA that gates the token.
template<int MaxSteps, bool RecordUpdates = false, class State = half *>
static __global__ void SequenceGate128(const half *conv, const half *ba, const float *norm,
        const float *aLog, const float *dt, const half *z, const float *gateWeight,
        State states, SequenceSnapshots<MaxSteps> snapshots, half *out, int steps,
        int keyHeads, int valueHeads, int gateStride, int baStride, float eps, float qScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int rank = blockIdx.x % 2, head = blockIdx.x / 2;
    const int row = rank * 64 + tid / 4, col = (tid % 4) * 8;
    const int stride = (2 * keyHeads + valueHeads) * 128;
    half *state, *destination;
    if constexpr (__is_same(State, SequenceStateTable)) {
        const int b = blockIdx.y;
        const size_t token = size_t(b) * steps;
        conv += token * stride;
        ba += token * baStride;
        z += token * gateStride;
        out += token * valueHeads * 128;
        state = states.inputs[b];
        destination = states.outputs ? states.outputs[b] : nullptr;
        if (!destination) destination = state;
    } else {
        state = destination = states;
    }
    __shared__ float qs[MaxSteps][128], ks[MaxSteps][128], beta[MaxSteps], decay[MaxSteps];
    __shared__ __align__(4) half raw[(MaxSteps + 1) / 2][128];
    for (int t = warp; t < steps; t += blockDim.x / 32) {
        const half *q = conv + t * stride + head / (valueHeads / keyHeads) * 128;
        const half *k = q + keyHeads * 128;
        const float qr = HeadInvRms(q, lane, eps), kr = HeadInvRms(k, lane, eps);
        for (int j = lane; j < 128; j += 32) {
            qs[t][j] = float(q[j]) * qr * norm[j] * qScale;
            ks[t][j] = float(k[j]) * kr * norm[j];
        }
        if (!lane) {
            const half *baRow = ba + size_t(t) * baStride;
            beta[t] = 1.f / (1.f + __expf(-float(baRow[head])));
            decay[t] = __expf(-__expf(aLog[head]) * softplus_fast(float(baRow[valueHeads + head]) + dt[head]));
        }
    }
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    const size_t start = (size_t(head) * 128 + row) * 128 + col;
    StatePack values[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        values[j] = *reinterpret_cast<const StatePack *>(state + start + 32 * j);
    for (int t = 0; t < steps; ++t) {
        float sumK[8] = {}, sumQ[8] = {}, keys[4][8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                keys[j][i] = ks[t][col + 32 * j + i];
                sumK[i] += (float(values[j].values[i]) * decay[t]) * keys[j][i];
            }
        }
        float value = float(conv[t * stride + 2 * keyHeads * 128 + head * 128 + row]);
        float delta = (value - ReduceStateDot(sumK)) * beta[t];
        // The committed checkpoint already includes token zero. Later prefixes
        // need only k, delta and decay to reproduce each rounded FP16 update.
        if constexpr (RecordUpdates) {
            if (t > 0 && t < MaxSteps - 1 && snapshots.state[t]) {
                float *update = reinterpret_cast<float*>(snapshots.state[t]) + size_t(head) * PrefixLayer::updateWidth;
                if (rank == 0 && tid < 128) update[tid] = ks[t][tid];
                if (tid % 4 == 0) update[128 + row] = delta;
                if (rank == 0 && tid == 0) update[256] = decay[t];
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float updated = __fmaf_rn(float(values[j].values[i]), decay[t], __fmul_rn(keys[j][i], delta));
                values[j].values[i] = __float2half_rn(updated);
                sumQ[i] += updated * qs[t][col + 32 * j + i];
            }
            if constexpr (!__is_same(State, SequenceStateTable)) {
                if ((!RecordUpdates || t == 0) && t < MaxSteps - 1 && snapshots.state[t])
                    *reinterpret_cast<StatePack *>(snapshots.state[t] + start + 32 * j) = values[j];
            }
        }
        float result = ReduceStateDot(sumQ);
        if (tid % 4 == 0)
            *cluster.map_shared_rank(&raw[t / 2][row], t % 2) = __float2half_rn(result);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        *reinterpret_cast<StatePack *>(destination + start + 32 * j) = values[j];
    cluster.sync();
    for (int t = rank + 2 * warp; t < steps; t += 2 * (blockDim.x / 32)) {
        const float invRms = HeadInvRms(raw[t / 2], lane, eps);
        for (int j = lane; j < 128; j += 32) {
            const half gate = z[size_t(t) * gateStride + head * 128 + j];
            const half y = __float2half_rn(float(raw[t / 2][j]) * invRms * gateWeight[j]);
            out[(t * valueHeads + head) * 128 + j] = __hmul(y, __hdiv(gate, __hadd(__float2half(1.f), hexp(-gate))));
        }
    }
#endif
}

// Stay within the 4 KiB launch-parameter limit, independent of layer count.
struct PrefixBatch {
    static constexpr int capacity = 4000 / sizeof(PrefixLayer);
    PrefixLayer layers[capacity];
};

static __global__ void CommitPrefixes(PrefixBatch batch, int steps) {
    const auto &layer = batch.layers[blockIdx.y];
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i >= size_t(layer.heads) * 128 * 128) return;
    const int head = i / (128 * 128), row = i / 128 % 128, col = i % 128;
    StatePack state = *reinterpret_cast<const StatePack*>(layer.first + i);
    for (int t = 0; t < steps; ++t) {
        const float *update = layer.updates[t] + size_t(head) * PrefixLayer::updateWidth;
        const float delta = update[128 + row], decay = update[256];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            state.values[j] = __float2half_rn(__fmaf_rn(float(state.values[j]), decay,
                                                        __fmul_rn(update[col + j], delta)));
        }
    }
    *reinterpret_cast<StatePack*>(layer.dst + i) = state;
}
} // namespace fastllm::gdn
