#pragma once
#include "deepseekv41-prefill-fp4.cuh"

// Two or four 16-head groups share each gathered KV tile. Query slices are cached in
// registers, then staged through the same shared memory as the score tile.
// Keep the existing two QK accumulators, 64-slot softmax (including holes),
// BF16 probabilities, PV accumulation order and final attention sink.
template<int Heads>
struct V41PrefillSharedKV {
    static constexpr int Chunk = 256;
    __nv_bfloat16 kv[64][520];
    union {
        __nv_bfloat16 q[Heads][Chunk + 8];
        // Q is consumed before the scores and probabilities are
        // staged. Aliasing both lets four groups use two K slices.
        struct {
            // Shift adjacent rows by one float4 to reduce shared-bank
            // conflicts when two half warps read different heads.
            float scores[Heads][68];
            __nv_bfloat16 p[Heads][72];
        } sm;
    } stage;
    float maximum[Heads], sum[Heads], alpha[Heads];
    int valid[64];
};

template<int Heads, bool InitialFp4 = false>
__global__ void __launch_bounds__(512)
V41SparseAttentionPrefillSharedKVKernel(
        const __nv_bfloat16 *q, const __nv_bfloat16 *chunk,
        const __nv_bfloat16 *ring, const __nv_bfloat16 *compressed,
        const uint8_t *ring8, const uint8_t *compressed8,
        const int32_t *indices, const float *sink, int rows, int heads,
        int window, int capacity, int top, int start, float scale,
        __nv_bfloat16 *output, int ringMode, int ringBytes,
        int cmpMode, int cmpBytes, int vecUnpack) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ char v41PrefillSharedKVRaw[];
    auto &sh = *reinterpret_cast<V41PrefillSharedKV<Heads> *>(v41PrefillSharedKVRaw);
    const int token = blockIdx.x, batch = token / rows, pos = start + token % rows;
    const int h0 = blockIdx.y * Heads, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    constexpr int Warps = 16, Threads = 512, QueryItems = Heads / 16;
    constexpr int Chunk = V41PrefillSharedKV<Heads>::Chunk, Vectors = Chunk / 8;
    constexpr int Width = Warps / (Heads / 16);
    constexpr int Dots = 8 / Width, Values = 64 / Width, Slice = 512 / Width;
    const int group = warp / Width, nw = warp % Width;
    const int slots = InitialFp4 ? window : start == 0 ? min(rows, window) : window;
    const int first = InitialFp4 ? max(0, pos - window + 1) : start == 0 ? max(0, pos - window + 1) : pos - window + 1;
    const int count = slots + (InitialFp4 || indices ? top : 0);
    const int32_t *selected = InitialFp4 || indices ? indices + size_t(token) * top : nullptr;

    float4 query[512 / Chunk][QueryItems];
    #pragma unroll
    for (int half = 0; half < 512 / Chunk; ++half) {
        #pragma unroll
        for (int j = 0; j < QueryItems; ++j) {
            const int v = tid + j * Threads, h = v / Vectors, d = (v % Vectors) * 8;
            query[half][j] = Heads == 64 || h0 + h < heads
                ? *reinterpret_cast<const float4 *>(q + (size_t(token) * heads + h0 + h) * 512 + half * Chunk + d)
                : make_float4(0, 0, 0, 0);
        }
    }
    if (tid < Heads) { sh.maximum[tid] = -1e30f; sh.sum[tid] = 0; }
    float acc[Values][4] = {};
    const int ar = group * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ac = (lane >> 4) * 8;

    const bool fp4Tiles = InitialFp4 || (__CUDA_ARCH__ == 1200 && compressed8 && selected && vecUnpack &&
                          cmpMode == 3 && cmpBytes == 288);
    int nextIndex = fp4Tiles ? V41PrefetchFp4Index<4>(selected, top, -int64_t(slots)) : -1;
    for (int tile = 0; tile < (count + 63) / 64; ++tile) {
        __syncthreads();
        if (fp4Tiles && tile * 64 >= slots) {
            V41GatherFp4Tile<4>(compressed8, batch, capacity, nextIndex, sh.kv, sh.valid);
        } else if constexpr (InitialFp4) {
            // The full window belongs to this chunk. The dispatch requires
            // complete 64-slot tiles, so no ring/cache boundary can split one.
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int slot = warp * 4 + s, id = first + tile * 64 + slot;
                if (!lane) sh.valid[slot] = id <= pos;
                for (int d = lane; d < 64; d += 32)
                    *reinterpret_cast<uint4 *>(&sh.kv[slot][d * 8]) = id <= pos ?
                        reinterpret_cast<const uint4 *>(chunk)[(size_t(batch)*rows+id)*64+d] : uint4{};
            }
        } else {
            for (int slot = warp; slot < 64; slot += Warps) {
                const int c = tile * 64 + slot;
                const __nv_bfloat16 *src = nullptr;
                const uint8_t *packed = nullptr;
                int mode = 1;
                bool valid = c < count;
                if (valid) {
                    if (c < slots) {
                        const int p = first + c;
                        if (p < 0 || p > pos) valid = false;
                        else if (p >= start) src = chunk + (size_t(batch) * rows + p - start) * 512;
                        else if (ring8) { packed = ring8 + (size_t(batch) * window + p % window) * ringBytes; mode = ringMode; }
                        else src = ring + (size_t(batch) * window + p % window) * 512;
                    } else {
                        const int id = selected[c - slots];
                        if (id < 0 || id >= capacity) valid = false;
                        else if (compressed8) { packed = compressed8 + (size_t(batch) * capacity + id) * cmpBytes; mode = cmpMode; }
                        else src = compressed + (size_t(batch) * capacity + id) * 512;
                    }
                }
                if (!valid) {
                    for (int v = lane; v < 64; v += 32)
                        *reinterpret_cast<float4 *>(&sh.kv[slot][v * 8]) = make_float4(0, 0, 0, 0);
                } else if (packed) {
                    if (vecUnpack) V41LoadKvRow16Bf16(packed, 512, lane * 16, mode, &sh.kv[slot][lane * 16]);
                    else for (int d = lane; d < 512; d += 32)
                        sh.kv[slot][d] = __float2bfloat16_rn(V41LoadKvRow(packed, 512, d, mode));
                } else {
                    for (int v = lane; v < 64; v += 32)
                        *reinterpret_cast<float4 *>(&sh.kv[slot][v * 8]) = reinterpret_cast<const float4 *>(src)[v];
                }
                if (lane == 0) sh.valid[slot] = valid;
            }
        }
        if (fp4Tiles) nextIndex = V41PrefetchFp4Index<4>(selected, top, int64_t(tile + 1) * 64 - slots);
        float dot[Dots][2][4] = {};
        #pragma unroll
        for (int half = 0; half < 512 / Chunk; ++half) {
            #pragma unroll
            for (int j = 0; j < QueryItems; ++j) {
                const int v = tid + j * Threads;
                *reinterpret_cast<float4 *>(&sh.stage.q[v / Vectors][(v % Vectors) * 8]) = query[half][j];
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < Chunk; k += 32) {
                uint32_t a[4], b[2];
                V41LdmX4(a, &sh.stage.q[ar][k + ac]);
                #pragma unroll
                for (int n = 0; n < Dots; ++n) {
                    V41LdmX2(b, &sh.kv[nw * (64 / Width) + n * 8 + (lane & 7)][half * Chunk + k + ((lane >> 3) & 1) * 8]);
                    V41MmaBf16(dot[n][0], a, b);
                }
                V41LdmX4(a, &sh.stage.q[ar][k + 16 + ac]);
                #pragma unroll
                for (int n = 0; n < Dots; ++n) {
                    V41LdmX2(b, &sh.kv[nw * (64 / Width) + n * 8 + (lane & 7)][half * Chunk + k + 16 + ((lane >> 3) & 1) * 8]);
                    V41MmaBf16(dot[n][1], a, b);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int n = 0; n < Dots; ++n) {
            const int r = group * 16 + lane / 4, c = nw * (64 / Width) + n * 8 + (lane % 4) * 2;
            *reinterpret_cast<float2 *>(&sh.stage.sm.scores[r][c]) =
                make_float2(dot[n][0][0] + dot[n][1][0], dot[n][0][1] + dot[n][1][1]);
            *reinterpret_cast<float2 *>(&sh.stage.sm.scores[r+8][c]) =
                make_float2(dot[n][0][2] + dot[n][1][2], dot[n][0][3] + dot[n][1][3]);
        }
        __syncthreads();
        #pragma unroll
        for (int hg = 0; hg < Heads * 16 / Threads; ++hg) {
            const int r = tid / 16 + hg * (Threads / 16), sub = tid % 16;
            float values[4], maximum = -FLT_MAX;
            bool valid[4];
            const float4 val = *reinterpret_cast<const float4 *>(&sh.stage.sm.scores[r][sub * 4]);
            const int4 mask = *reinterpret_cast<const int4 *>(&sh.valid[sub * 4]);
            alignas(8) __nv_bfloat16 prob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                valid[j] = reinterpret_cast<const int *>(&mask)[j];
                values[j] = valid[j] ? reinterpret_cast<const float *>(&val)[j] * scale : -FLT_MAX;
                maximum = fmaxf(maximum, values[j]);
            }
            #pragma unroll
            for (int offset = 1; offset < 16; offset *= 2)
                maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
            const float old = sh.maximum[r], next = fmaxf(old, maximum);
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = valid[j] ? __expf(values[j] - next) : 0.f;
                sum += p;
                prob[j] = __float2bfloat16_rn(p);
            }
            #pragma unroll
            for (int offset = 1; offset < 16; offset *= 2)
                sum += __shfl_xor_sync(0xffffffff, sum, offset);
            *reinterpret_cast<uint2 *>(&sh.stage.sm.p[r][sub * 4]) = *reinterpret_cast<const uint2 *>(prob);
            // All lanes must finish reading the previous shared maximum
            // before its owner overwrites it. Shuffles are not memory fences.
            __syncwarp();
            if (sub == 0) {
                const float alpha = __expf(old - next);
                sh.alpha[r] = alpha; sh.maximum[r] = next;
                sh.sum[r] = sh.sum[r] * alpha + sum;
            }
        }
        __syncthreads();
        // For PV, let adjacent warps read the same K/V columns.
        const int valueGroup = warp % (Heads / 16), slice = warp / (Heads / 16);
        const int pr = valueGroup * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        const float a0 = sh.alpha[valueGroup * 16 + lane / 4], a1 = sh.alpha[valueGroup * 16 + lane / 4 + 8];
        #pragma unroll
        for (int n = 0; n < Values; ++n) {
            acc[n][0] *= a0; acc[n][1] *= a0;
            acc[n][2] *= a1; acc[n][3] *= a1;
        }
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t a[4]; V41LdmX4(a, &sh.stage.sm.p[pr][k + ac]);
            #pragma unroll
            for (int n = 0; n < Values / 2; ++n) {
                uint32_t b[2][2];
                auto *src = &sh.kv[k + (lane & 15)][slice * Slice + (2 * n + lane / 16) * 8];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1])
                             : "r"((uint32_t)__cvta_generic_to_shared(src)));
                V41MmaBf16(acc[n * 2], a, b[0]);
                V41MmaBf16(acc[n * 2 + 1], a, b[1]);
            }
        }
    }
    __syncthreads();
    const int r = (warp % (Heads / 16)) * 16 + lane / 4;
    const int col = (warp / (Heads / 16)) * Slice + (lane % 4) * 2;
    const bool lo = Heads == 64 || h0+r < heads, hi = Heads == 64 || h0+r+8 < heads;
    const float inv0 = lo ? 1.f / (sh.sum[r] + expf(sink[h0+r] - sh.maximum[r])) : 0.f;
    const float inv1 = hi ? 1.f / (sh.sum[r+8] + expf(sink[h0+r+8] - sh.maximum[r+8])) : 0.f;
    #pragma unroll
    for (int n = 0; n < Values; ++n) {
        if (lo) {
            auto *out = output + (size_t(token)*heads+h0+r)*512 + col+n*8;
            *reinterpret_cast<__nv_bfloat162 *>(out) = __floats2bfloat162_rn(acc[n][0]*inv0, acc[n][1]*inv0);
        }
        if (hi) {
            auto *out = output + (size_t(token)*heads+h0+r+8)*512 + col+n*8;
            *reinterpret_cast<__nv_bfloat162 *>(out) = __floats2bfloat162_rn(acc[n][2]*inv1, acc[n][3]*inv1);
        }
    }
#endif
}
