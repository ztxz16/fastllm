#pragma once
#include "deepseekv41-prefill-fp4.cuh"

struct V41PrefillQ8Shared {
    __nv_bfloat16 kv[64][520], probabilities[8][72];
    // Offset adjacent heads in shared memory for the transposed QK stores.
    float scores[2][8][68], maxScore[8], sum[8], alpha[8];
    int valid[64];
};

// The column operand of m16n8k16 is exactly eight heads. Transpose both
// products so every output lane is live; preserve the two alternating QK
// accumulators, the 64-candidate softmax tiles and BF16 probability rounding.
template<bool Packed>
__global__ void __launch_bounds__(256)
    V41PrefillQ8TransposedKernel(const __nv_bfloat16 *q, const __nv_bfloat16 *chunk, const __nv_bfloat16 *ring,
                                 const __nv_bfloat16 *compressed, const int *indices, const float *sink, int rows,
                                 int window, int capacity, int width, int start, float scale, __nv_bfloat16 *out, bool ringFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ char v41Q8PrefillStorage[];
    auto &s = *reinterpret_cast<V41PrefillQ8Shared *>(v41Q8PrefillStorage);
    const int token = blockIdx.x, batch = token / rows, pos = start + token % rows;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int slots = start == 0 ? min(rows, window) : window;
    const int first = start == 0 ? max(0, pos - window + 1) : pos - window + 1;
    const int head = lane / 4, h = (lane % 4) * 2, half = warp / 4;
    const auto *query = q + (size_t(token) * 8 + head) * 512 + half * 16 + h;
    uint32_t queryFrag[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        queryFrag[k][0] = *reinterpret_cast<const uint32_t *>(query + k * 32);
        queryFrag[k][1] = *reinterpret_cast<const uint32_t *>(query + k * 32 + 8);
    }
    if (threadIdx.x < 8) {
        s.maxScore[threadIdx.x] = -1e30f;
        s.sum[threadIdx.x] = 0;
    }
    float acc[4][4] = {};
    const int count = slots + width;
    const int *selected = indices + size_t(token) * width;
    int nextIndex = Packed ? V41PrefetchFp4Index<8>(selected, width, -int64_t(slots)) : -1;
    for (int base = 0; base < count; base += 64) {
        __syncthreads();
        if (Packed && base >= slots) {
            V41GatherFp4Tile<8>(reinterpret_cast<const uint8_t *>(compressed), batch, capacity, nextIndex,
                                s.kv, s.valid);
        } else {
            for (int slot = warp; slot < 64; slot += 8) {
                int c = base + slot;
                bool valid = c < count;
                const auto *src = chunk;
                if (c < slots) {
                    int p = first + c;
                    valid = p >= 0 && p <= pos;
                    if (valid && p >= start) {
                        src = chunk + (size_t(batch) * rows + p - start) * 512;
                    } else if (valid) {
                        const size_t row = size_t(batch) * window + p % window;
                        if (Packed && ringFp8) {
                            V41LoadKvRow16Bf16(reinterpret_cast<const uint8_t *>(ring) + row * 528,
                                               512, lane * 16, 1, &s.kv[slot][lane * 16]);
                            src = nullptr;
                        } else {
                            src = ring + row * 512;
                        }
                    }
                } else if (valid) {
                    int id = indices[size_t(token) * width + c - slots];
                    valid = id >= 0 && id < capacity;
                    if (valid) {
                        const size_t row = size_t(batch) * capacity + id;
                        if constexpr (Packed) {
                            V41LoadKvRow16Bf16(reinterpret_cast<const uint8_t *>(compressed) + row * 288,
                                               512, lane * 16, 3, &s.kv[slot][lane * 16]);
                            src = nullptr;
                        } else {
                            src = compressed + row * 512;
                        }
                    }
                }
                if (src) {
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        V41CopyAsync16(&s.kv[slot][(lane + 32 * j) * 8], valid ? src + (lane + 32 * j) * 8 : chunk, valid);
                }
                if (lane == 0)
                    s.valid[slot] = valid;
            }
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (Packed) nextIndex = V41PrefetchFp4Index<8>(selected, width, int64_t(base) + 64 - slots);
        const int row = (warp % 4) * 16;
        float scores[4] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t key[4];
            V41LdmX4(key, &s.kv[row + (lane & 7) + ((lane >> 3) & 1) * 8][k * 32 + half * 16 + (lane >> 4) * 8]);
            V41MmaBf16(scores, key, queryFrag[k]);
        }
        s.scores[half][h][row + head] = scores[0];
        s.scores[half][h + 1][row + head] = scores[1];
        s.scores[half][h][row + head + 8] = scores[2];
        s.scores[half][h + 1][row + head + 8] = scores[3];
        __syncthreads();
        if (threadIdx.x < 128) {
            const int r = threadIdx.x / 16, col = (threadIdx.x % 16) * 4;
            float m = -FLT_MAX, values[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                values[j] =
                    s.valid[col + j] ? (s.scores[0][r][col + j] + s.scores[1][r][col + j]) * scale : -FLT_MAX;
                m = fmaxf(m, values[j]);
            }
#pragma unroll
            for (int mask = 1; mask < 16; mask *= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, mask));
            const float old = s.maxScore[r], mx = fmaxf(old, m);
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = s.valid[col + j] ? __expf(values[j] - mx) : 0;
                sum += p;
                s.probabilities[r][col + j] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int mask = 1; mask < 16; mask *= 2)
                sum += __shfl_xor_sync(0xffffffff, sum, mask);
            __syncwarp();
            if (col == 0) {
                const float a = __expf(old - mx);
                s.alpha[r] = a;
                s.sum[r] = s.sum[r] * a + sum;
                s.maxScore[r] = mx;
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[n][0] *= s.alpha[h];
            acc[n][1] *= s.alpha[h + 1];
            acc[n][2] *= s.alpha[h];
            acc[n][3] *= s.alpha[h + 1];
        }
#pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t p[2];
            V41LdmX2(p, &s.probabilities[lane & 7][k + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t v[4];
                auto *src = &s.kv[k + (lane & 7) + (lane >> 4) * 8][warp * 64 + n * 16 + ((lane >> 3) & 1) * 8];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                             : "r"((uint32_t)__cvta_generic_to_shared(src)));
                V41MmaBf16(acc[n], v, p);
            }
        }
    }
    __syncthreads();
    const float inv0 = 1.f / (s.sum[h] + expf(sink[h] - s.maxScore[h]));
    const float inv1 = 1.f / (s.sum[h + 1] + expf(sink[h + 1] - s.maxScore[h + 1]));
    auto *dst = out + (size_t(token) * 8 + h) * 512 + warp * 64 + head;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        dst[n * 16] = __float2bfloat16_rn(acc[n][0] * inv0);
        dst[n * 16 + 512] = __float2bfloat16_rn(acc[n][1] * inv1);
        dst[n * 16 + 8] = __float2bfloat16_rn(acc[n][2] * inv0);
        dst[n * 16 + 520] = __float2bfloat16_rn(acc[n][3] * inv1);
    }
#endif
}
