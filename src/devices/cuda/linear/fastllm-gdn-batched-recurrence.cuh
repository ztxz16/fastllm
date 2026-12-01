#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace fastllm::cuda_gdn {

constexpr int VerifyKeyWidth = 128, VerifyLanes = 8, VerifyRowsPerGroup = 4;
constexpr int VerifyThreads = 32, VerifyGroups = VerifyThreads / VerifyLanes;
constexpr int VerifyTileRows = VerifyGroups * VerifyRowsPerGroup;
constexpr int VerifyParts = 32 / VerifyLanes;

// Give one physical lane the original warp lanes l, l+8, l+16, l+24.
// Only the ephemeral normalized Q/K change layout. The state stays [V, K].
static __device__ __forceinline__ int VerifyQkIndex(int k) {
    return (k % VerifyLanes) * (VerifyKeyWidth / VerifyLanes) + k / VerifyLanes;
}

static __device__ __forceinline__ void LoadVerifyVector(const float *src, float (&v)[4]) {
    const float4 packed = *reinterpret_cast<const float4 *>(src);
    v[0] = packed.x;
    v[1] = packed.y;
    v[2] = packed.z;
    v[3] = packed.w;
}

template<bool Broadcast, int LaneStride = 1>
static __device__ __forceinline__ float ReduceVerifyDot(float (&sum)[VerifyParts]) {
    // The first two levels of Step128's warp tree now live in registers.
    #pragma unroll
    for (int d = VerifyParts / 2; d; d /= 2) {
        #pragma unroll
        for (int p = 0; p < d; ++p) sum[p] += sum[p + d];
    }
    float result = sum[0];
    #pragma unroll
    for (int d = VerifyLanes / 2; d; d /= 2) {
        if constexpr (Broadcast)
            result += __shfl_xor_sync(0xffffffff, result, d * LaneStride, VerifyLanes * LaneStride);
        else
            result += __shfl_down_sync(0xffffffff, result, d * LaneStride, VerifyLanes * LaneStride);
    }
    return result;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
static __device__ __forceinline__ half2 TransposeStatePair(half2 pair) {
    unsigned bits;
    memcpy(&bits, &pair, sizeof(bits));
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;" : "+r"(bits));
    __half2_raw raw;
    memcpy(&raw, &bits, sizeof(raw));
    return half2(raw);
}

// In memory, lane 4*k+v reads two adjacent columns of row k. Transposing
// an 8x8 tile in registers gives that lane two adjacent V rows for key k.
// They share Q, K and both gates. Transposing again restores the cache layout.
template<bool Restore>
static __device__ __forceinline__ void VerifyStatePairs(const half *conv, const float *preparedQk,
        const float2 *gates, const half *src, half *dst, half *out, int batch, int head,
        int firstRow, int count, int steps, int keyHeads, int valueHeads, float qScale) {
    constexpr int width = VerifyKeyWidth, tiles = VerifyTileRows / 8;
    const int keyLane = threadIdx.x / 4, rowPair = (threadIdx.x % 4) * 2;
    half2 state[tiles][4][VerifyParts];
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const half *row = src + (firstRow + tile * 8 + keyLane) * width + rowPair;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int p = 0; p < VerifyParts; ++p)
                state[tile][j][p] = TransposeStatePair(
                    *reinterpret_cast<const half2 *>(row + j * 32 + p * VerifyLanes));
    }
    const int keyHead = head / (valueHeads / keyHeads);
    for (int t = 0; t < count; ++t) {
        const int token = batch * steps + t;
        const float *qk = preparedQk + (size_t(token) * keyHeads + keyHead) * 2 * width + keyLane * 4 * VerifyParts;
        const float2 gate = gates[size_t(token) * valueHeads + head];
        const half *values = conv + (size_t(token) * (2 * keyHeads + valueHeads) + 2 * keyHeads + head) * width;
        float keys[4][VerifyParts], queries[4][VerifyParts];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            LoadVerifyVector(qk + width + j * VerifyParts, keys[j]);
            if constexpr (!Restore) LoadVerifyVector(qk + j * VerifyParts, queries[j]);
        }
        #pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            const int row = firstRow + tile * 8 + rowPair;
            float2 live[4][VerifyParts];
            float pred0[VerifyParts] = {}, pred1[VerifyParts] = {}, y0[VerifyParts] = {}, y1[VerifyParts] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int p = 0; p < VerifyParts; ++p) {
                    float2 h = live[j][p] = __half22float2(state[tile][j][p]);
                    pred0[p] = fmaf(h.x * gate.y, keys[j][p], pred0[p]);
                    pred1[p] = fmaf(h.y * gate.y, keys[j][p], pred1[p]);
                }
            const float2 v = __half22float2(*reinterpret_cast<const half2 *>(values + row));
            const float d0 = (v.x - ReduceVerifyDot<true, 4>(pred0)) * gate.x;
            const float d1 = (v.y - ReduceVerifyDot<true, 4>(pred1)) * gate.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int p = 0; p < VerifyParts; ++p) {
                    const float a = __fmaf_rn(live[j][p].x, gate.y, __fmul_rn(keys[j][p], d0));
                    const float b = __fmaf_rn(live[j][p].y, gate.y, __fmul_rn(keys[j][p], d1));
                    state[tile][j][p] = __floats2half2_rn(a, b);
                    if constexpr (!Restore) {
                        const float q = queries[j][p] * qScale;
                        y0[p] = fmaf(a, q, y0[p]);
                        y1[p] = fmaf(b, q, y1[p]);
                    }
                }
            if constexpr (!Restore) {
                const float a = ReduceVerifyDot<false, 4>(y0), b = ReduceVerifyDot<false, 4>(y1);
                if (keyLane == 0)
                    *reinterpret_cast<half2 *>(out + (size_t(token) * valueHeads + head) * width + row) =
                        __floats2half2_rn(a, b);
            }
        }
    }
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        half *row = dst + (firstRow + tile * 8 + keyLane) * width + rowPair;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int p = 0; p < VerifyParts; ++p)
                *reinterpret_cast<half2 *>(row + j * 32 + p * VerifyLanes) = TransposeStatePair(state[tile][j][p]);
    }
}
#endif

// A warp advances 16 independent V rows. Each group reuses one normalized
// Q/K vector and gate for four rows, keeping the short sequence in registers.
template<bool Restore>
static __device__ __forceinline__ void VerifyRecurrentTile128(const half *conv, const float *preparedQk,
        const float2 *gates, const half *source, half *target, half *out, int batch, int count,
        int steps, int keyHeads, int valueHeads, float qScale) {
    constexpr int width = VerifyKeyWidth, parts = VerifyParts;
    const int head = blockIdx.y, lane = threadIdx.x % VerifyLanes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300
    if (((reinterpret_cast<std::uintptr_t>(source) | reinterpret_cast<std::uintptr_t>(target) |
          reinterpret_cast<std::uintptr_t>(conv) | reinterpret_cast<std::uintptr_t>(out)) & 3u) == 0) {
        const size_t headOffset = size_t(head) * width * width;
        VerifyStatePairs<Restore>(conv, preparedQk, gates, source + headOffset, target + headOffset,
            out, batch, head, blockIdx.x * VerifyTileRows, count, steps, keyHeads, valueHeads, qScale);
        return;
    }
#endif
    const int firstRow = blockIdx.x * VerifyTileRows + threadIdx.x / VerifyLanes;
    const size_t offset = (size_t(head) * width + firstRow) * width + lane;
    const half *src = source + offset;
    half state[VerifyRowsPerGroup][4][parts];
    #pragma unroll
    for (int r = 0; r < VerifyRowsPerGroup; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int p = 0; p < parts; ++p)
                state[r][j][p] = src[r * VerifyGroups * width + j * 32 + p * VerifyLanes];

    const int keyHead = head / (valueHeads / keyHeads);
    for (int t = 0; t < count; ++t) {
        const int token = batch * steps + t;
        const float *qk = preparedQk + (size_t(token) * keyHeads + keyHead) * 2 * width + lane * 4 * parts;
        const float2 gate = gates[size_t(token) * valueHeads + head];
        const half *values = conv + (size_t(token) * (2 * keyHeads + valueHeads) + 2 * keyHeads + head) * width;
        float keys[4][parts], queries[4][parts];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            LoadVerifyVector(qk + width + j * parts, keys[j]);
            if constexpr (!Restore) LoadVerifyVector(qk + j * parts, queries[j]);
        }
        #pragma unroll
        for (int r = 0; r < VerifyRowsPerGroup; ++r) {
            const int row = firstRow + r * VerifyGroups;
            float h[4][parts], prediction[parts] = {}, y[parts] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int p = 0; p < parts; ++p) {
                    h[j][p] = float(state[r][j][p]);
                    prediction[p] = fmaf(h[j][p] * gate.y, keys[j][p], prediction[p]);
                }
            const float delta = (float(values[row]) - ReduceVerifyDot<true>(prediction)) * gate.x;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int p = 0; p < parts; ++p) {
                    const float update = __fmaf_rn(h[j][p], gate.y, __fmul_rn(keys[j][p], delta));
                    // The output uses the FP32 update. The next token consumes
                    // the rounded FP16 state, including after a rejection.
                    state[r][j][p] = __float2half_rn(update);
                    if constexpr (!Restore) y[p] = fmaf(update, queries[j][p] * qScale, y[p]);
                }
            if constexpr (!Restore) {
                const float result = ReduceVerifyDot<false>(y);
                if (lane == 0) out[(size_t(token) * valueHeads + head) * width + row] = __float2half_rn(result);
            }
        }
    }
    half *dst = target + offset;
    #pragma unroll
    for (int r = 0; r < VerifyRowsPerGroup; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int p = 0; p < parts; ++p)
                dst[r * VerifyGroups * width + j * 32 + p * VerifyLanes] = state[r][j][p];
}

template<bool Restore = false>
static __global__ void BatchedVerifyRecurrent128(const half *conv, const float *preparedQk,
        const float2 *gates, half *const *inputs, half *const *outputs, half *out,
        int steps, int keyHeads, int valueHeads, float qScale, void *const *accepted = nullptr) {
    const int b = blockIdx.z;
    const int count = Restore ? static_cast<int>(reinterpret_cast<std::uintptr_t>(accepted[b])) : steps;
    // Verification already installed the final state for fully accepted rows.
    if constexpr (Restore) if (count == steps) return;
    VerifyRecurrentTile128<Restore>(conv, preparedQk, gates, inputs[b], outputs ? outputs[b] : inputs[b],
                                   out, b, count, steps, keyHeads, valueHeads, qScale);
}
} // namespace fastllm::cuda_gdn
