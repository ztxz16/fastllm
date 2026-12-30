// SM120 indexer scoring on the model's group-32 E2M1 grid. Prefill reads packed
// keys. Verification can recover the same grid from an already-rounded BF16 cache.
// This unit is isolated from generic CUDA targets: no external kernel runtime.
#include "deepseekv41-indexer.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cooperative_groups.h>
#include "deepseekv41-index-descriptor.cuh"

namespace fastllm_v41_indexer {
namespace {

// Re-encode already quantized Q. No further quantization is allowed at the
// call site: scaling an E2M1 value by a power of two preserves its value.
__global__ void PackQuery(const __nv_bfloat16 *q, uint8_t *packed, int groups) {
    const int lane = threadIdx.x & 31;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= groups) return;
    const float value = __bfloat162float(q[size_t(group) * 32 + lane]);
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    const float lower = fmaxf(maximum, ldexpf(6.f, -126)) / 6.f;
    const unsigned bits = __float_as_uint(lower);
    const unsigned scaleBits = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    const float scaled = fabsf(value / __uint_as_float(scaleBits));
    unsigned code = scaled >= .5f;
    code += scaled >= 1.f; code += scaled >= 1.5f; code += scaled >= 2.f;
    code += scaled >= 3.f; code += scaled >= 4.f; code += scaled >= 6.f;
    code |= signbit(value) ? 8 : 0;
    const unsigned next = __shfl_down_sync(0xffffffffu, code, 1);
    uint8_t *row = packed + size_t(group / 4) * 68;
    if (!(lane & 1)) row[(group % 4) * 16 + lane / 2] = code | (next << 4);
    if (!lane) row[64 + group % 4] = scaleBits >> 23;
}

__device__ __forceinline__ void Matrix4(unsigned *r, const void *ptr) {
    const unsigned address = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void Matrix2(unsigned *r, const void *ptr) {
    const unsigned address = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(address));
}
__device__ __forceinline__ void Dot64(float *d, const unsigned *a, const unsigned *b,
                                      unsigned sa, unsigned sb) {
    const unsigned short zero = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(zero), "h"(zero), "r"(sb), "h"(zero), "h"(zero));
}

constexpr int kQueriesPerBlock = 4;
__global__ __launch_bounds__(256) void ScoreFp4(const uint8_t *q, const float *weight,
        const uint8_t *keys, float *output, int tokens, int count, int ratio, int position) {
    // Padding gives each 16-byte matrix load aligned, independent shared rows.
    __shared__ __align__(16) uint8_t keyTile[128][80];
    __shared__ __align__(16) uint8_t queryTile[kQueriesPerBlock * 32][80];
    __shared__ float headWeight[kQueriesPerBlock * 32];
    const int firstKey = blockIdx.x * 128, firstQuery = blockIdx.y * kQueriesPerBlock;
    const int batch = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int lastQuery = min(tokens, firstQuery + kQueriesPerBlock) - 1;
    const int maxVisible = min(count, (position + lastQuery + 1) / ratio);
    if (firstKey >= maxVisible) {
        for (int i = tid; i < kQueriesPerBlock * 128; i += 256) {
            const int qr = firstQuery + i / 128, kr = firstKey + i % 128;
            if (qr < tokens && kr < count) output[(size_t(batch) * tokens + qr) * count + kr] = -INFINITY;
        }
        return;
    }
    for (int i = tid; i < 128 * 17; i += 256) {
        const int row = i / 17, word = i % 17;
        reinterpret_cast<unsigned *>(keyTile[row])[word] = firstKey + row < count
            ? reinterpret_cast<const unsigned *>(keys + (size_t(batch) * count + firstKey + row) * 68)[word] : 0;
    }
    for (int i = tid; i < kQueriesPerBlock * 32 * 17; i += 256) {
        const int row = i / 17, word = i % 17;
        reinterpret_cast<unsigned *>(queryTile[row])[word] = firstQuery + row / 32 < tokens
            ? reinterpret_cast<const unsigned *>(q + ((size_t(batch) * tokens + firstQuery) * 32 + row) * 68)[word] : 0;
    }
    for (int i = tid; i < kQueriesPerBlock * 32; i += 256)
        headWeight[i] = firstQuery + i / 32 < tokens ? weight[(size_t(batch) * tokens + firstQuery) * 32 + i] : 0;
    __syncthreads();
    const int keyRow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    unsigned a[2][4];
#pragma unroll
    for (int k = 0; k < 2; ++k) Matrix4(a[k], keyTile[keyRow] + k * 32 + (lane >> 4) * 16);
    const unsigned scalesA = *reinterpret_cast<unsigned *>(keyTile[warp * 16 + lane / 4 + (lane & 1) * 8] + 64);
#pragma unroll
    for (int qi = 0; qi < kQueriesPerBlock; ++qi) {
        float sum0 = 0, sum1 = 0;
#pragma unroll
        for (int heads = 0; heads < 4; ++heads) {
            float dot[4] = {};
            const int row = qi * 32 + heads * 8;
            const unsigned scalesB = *reinterpret_cast<unsigned *>(queryTile[row + lane / 4] + 64);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                unsigned b[2];
                Matrix2(b, queryTile[row + (lane & 7)] + k * 32 + ((lane >> 3) & 1) * 16);
                Dot64(dot, a[k], b, (scalesA >> (16 * k)) & 65535, (scalesB >> (16 * k)) & 65535);
            }
            const float w0 = headWeight[row + (lane & 3) * 2];
            const float w1 = headWeight[row + (lane & 3) * 2 + 1];
            sum0 += fmaxf(dot[0], 0.f) * w0 + fmaxf(dot[1], 0.f) * w1;
            sum1 += fmaxf(dot[2], 0.f) * w0 + fmaxf(dot[3], 0.f) * w1;
        }
        for (int offset = 1; offset <= 2; offset *= 2) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, offset);
        }
        if (!(lane & 3) && firstQuery + qi < tokens) {
            const int kr = firstKey + warp * 16 + lane / 4;
            const int visible = min(count, (position + firstQuery + qi + 1) / ratio);
            float *dst = output + (size_t(batch) * tokens + firstQuery + qi) * count;
            if (kr < count) dst[kr] = kr < visible ? sum0 : -INFINITY;
            if (kr + 8 < count) dst[kr + 8] = kr + 8 < visible ? sum1 : -INFINITY;
        }
    }
}

// Four lanes recover the shared UE8M0 exponent of 32 already-rounded BF16 values.
// Half-exponent steps in the BF16 magnitude encode the ordered E2M1 grid.
__device__ __forceinline__ void PackRoundedGroupSlice(const __nv_bfloat16 *src, unsigned &codes,
                                                      unsigned &exponent) {
    const auto words = *reinterpret_cast<const uint4 *>(src);
    const auto *bits = reinterpret_cast<const uint16_t *>(&words);
    unsigned maxBits = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        maxBits = max(maxBits, unsigned(bits[j] & 32767));
    maxBits = max(maxBits, __shfl_xor_sync(0xffffffff, maxBits, 1));
    maxBits = max(maxBits, __shfl_xor_sync(0xffffffff, maxBits, 2));
    exponent = max(1, int(maxBits >> 7) - 2 + int((maxBits & 127) > 64));
    codes = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int magnitude = bits[j] & 32767;
        unsigned code = magnitude ? max(1, int(magnitude >> 6) + 2 - 2 * int(exponent)) : 0;
        codes |= (code | ((bits[j] >> 12) & 8)) << (4 * j);
    }
}
template <int Rows, bool WriteBlockMax>
__global__ void V41VerifyFp4Score(const V41DecodeIndexDescriptor *rows, const uint8_t *packedQueries, int batch,
                                  int ratio) {
    __shared__ __align__(16) uint8_t keyTile[128][80], queryTile[Rows][32][80];
    __shared__ float weights[Rows][32], headScores[32][136];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, first = blockIdx.x * 128,
        firstQuery = blockIdx.y * Rows, queryCount = min(Rows, batch - firstQuery);
    for (int i = tid; i < queryCount * 32 * 17; i += 256) {
        const int head = i / 17, word = i % 17;
        reinterpret_cast<unsigned *>(queryTile[head / 32][head % 32])[word] =
            reinterpret_cast<const unsigned *>(packedQueries)[(firstQuery * 32 + head) * 20 + word];
    }
    for (int i = tid; i < queryCount * 32; i += 256)
        weights[i / 32][i % 32] = rows[firstQuery + i / 32].weights[i % 32];
    const __nv_bfloat16 *cachedHistory = nullptr;
    int cachedKeys = 0;
    unsigned keyFragment[2][4], keyScales = 0;
    for (int querySlot = 0; querySlot < queryCount; querySlot++) {
        const auto &row = rows[firstQuery + querySlot];
        int visible = min(row.count, (row.position + 1) / ratio);
        if constexpr (WriteBlockMax) {
            int block = first / row.candidateBlockSize + tid;
            if (tid < 128 / row.candidateBlockSize && block < row.blocks &&
                block * row.candidateBlockSize >= visible)
                row.blockScores[block] = -INFINITY;
        }
        if (first >= visible)
            continue;
        // Adjacent verification rows may belong to different requests or see a longer history.
        if (cachedHistory != row.keys || cachedKeys < min(128, row.count - first)) {
            for (int i = tid; i < 128 * 16; i += 256) {
                int keyOffset = i / 16, slice = i % 16;
                unsigned codes, exponent;
                PackRoundedGroupSlice(
                    row.keys + size_t(first + keyOffset < row.count ? first + keyOffset : 0) * 128 + slice * 8,
                    codes, exponent);
                reinterpret_cast<unsigned *>(keyTile[keyOffset])[slice] = codes;
                if (slice % 4 == 0)
                    keyTile[keyOffset][64 + slice / 4] = exponent;
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 2; k++)
                Matrix4(keyFragment[k], keyTile[warp * 16 + (lane & 15)] + k * 32 + (lane >> 4) * 16);
            keyScales = *reinterpret_cast<unsigned *>(keyTile[warp * 16 + lane / 4 + (lane & 1) * 8] + 64);
            cachedHistory = row.keys;
            cachedKeys = min(128, row.count - first);
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 32; h += 8) {
            unsigned queryScales = *reinterpret_cast<unsigned *>(queryTile[querySlot][h + lane / 4] + 64);
            float acc[4]{};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                unsigned queryFragment[2];
                Matrix2(queryFragment, queryTile[querySlot][h + (lane & 7)] + k * 32 + ((lane >> 3) & 1) * 16);
                Dot64(acc, keyFragment[k], queryFragment, (keyScales >> (16 * k)) & 65535,
                      (queryScales >> (16 * k)) & 65535);
            }
            int head = h + (lane % 4) * 2, key = warp * 16 + lane / 4;
            headScores[head][key] = acc[0];
            headScores[head + 1][key] = acc[1];
            headScores[head][key + 8] = acc[2];
            headScores[head + 1][key + 8] = acc[3];
        }
        __syncthreads();
        if (tid < 128) {
            // Match the original head order for weighted ReLU accumulation and Top-K ties.
            float score = 0;
#pragma unroll
            for (int h = 0; h < 32; h++)
                score += fmaxf(headScores[h][tid], 0.f) * weights[querySlot][h];
            if (first + tid < visible)
                row.scores[first + tid] = score;
            if constexpr (WriteBlockMax) {
                int blockSize = row.candidateBlockSize;
                float maximum = first + tid < visible ? score : -INFINITY;
                for (int off = blockSize / 2; off; off /= 2)
                    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, off, blockSize));
                if (tid % blockSize == 0 && first + tid < visible)
                    row.blockScores[(first + tid) / blockSize] =
                        (first + tid) / blockSize == (visible - 1) / blockSize ? INFINITY : maximum;
            }
        }
        __syncthreads();
    }
}

// A warp evaluates 16 consecutive history keys. Load the native MXFP4 MMA
// operands directly from the 68-byte key rows and the padded query heads.
template<bool BlockMax>
__global__ void V41PackedIndexScore(const V41DecodeIndexDescriptor *rows, const uint8_t *queries, int ratio) {
    const auto &row = rows[blockIdx.y];
    const int lane = threadIdx.x % 32, group = lane / 4, member = lane % 4;
    const int visible = min(row.count, (row.position + 1) / ratio);
    auto tile = [&](int first) {
        if constexpr (BlockMax) {
            const int size = row.candidateBlockSize, block = first / size + lane;
            if (lane < 16 / size && block < row.blocks && block * size >= visible)
                row.blockScores[block] = -INFINITY;
        }
        if (first >= visible) return;
        if constexpr (!BlockMax) {
            if (row.useCandidates) {
                // A whole warp owns one aligned tile. Masked keys are ignored by
                // TopK, so avoid unpacking a tile with no selected block.
                const int key = first + (lane & 15);
                const bool selected = key < visible && row.candidates[key / row.candidateBlockSize];
                if (!__any_sync(~0u, selected)) return;
            }
        }
        const int last = min(15, row.count - first - 1);
        const auto *keys = reinterpret_cast<const unsigned *>(row.packedKeys) + size_t(first) * 17;
        const auto *lower = keys + min(group, last) * 17;
        const auto *upper = keys + min(group + 8, last) * 17;
        unsigned keyFragment[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int word = k * 8 + member;
            keyFragment[k][0] = lower[word]; keyFragment[k][1] = upper[word];
            keyFragment[k][2] = lower[word + 4]; keyFragment[k][3] = upper[word + 4];
        }
        const unsigned keyScales = (lane & 1) ? upper[16] : lower[16];
        const auto *query = reinterpret_cast<const unsigned *>(queries) + size_t(blockIdx.y) * 32 * 20;
        float lo = 0.f, hi = 0.f;
#pragma unroll
        for (int head = 0; head < 32; head += 8) {
            const auto *q = query + (head + group) * 20;
            const unsigned queryScales = q[16];
            float dots[4]{};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const unsigned b[2] = {q[k * 8 + member], q[k * 8 + member + 4]};
                Dot64(dots, keyFragment[k], b, (keyScales >> (k * 16)) & 65535,
                      (queryScales >> (k * 16)) & 65535);
            }
            const float w0 = row.weights[head + member * 2], w1 = row.weights[head + member * 2 + 1];
            // Relay the two running sums through the four lanes in ascending head
            // order, preserving the original FP32 FMA sequence through near ties.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo = __shfl_sync(0xffffffff, fmaf(fmaxf(dots[1], 0.f), w1, fmaf(fmaxf(dots[0], 0.f), w0, lo)), j, 4);
                hi = __shfl_sync(0xffffffff, fmaf(fmaxf(dots[3], 0.f), w1, fmaf(fmaxf(dots[2], 0.f), w0, hi)), j, 4);
            }
        }
        const float lowerSum = __shfl_sync(0xffffffff, lo, (lane % 8) * 4);
        const float upperSum = __shfl_sync(0xffffffff, hi, (lane % 8) * 4);
        if (lane >= 16) return;
        const int key = first + lane;
        const float score = lane < 8 ? lowerSum : upperSum;
        if (key < visible) row.scores[key] = score;
        if constexpr (BlockMax) {
            const int size = row.candidateBlockSize;
            float maximum = key < visible ? score : -INFINITY;
            for (int offset = size / 2; offset; offset /= 2)
                maximum = fmaxf(maximum, __shfl_down_sync(0xffff, maximum, offset, size));
            if (lane % size == 0 && key < visible)
                row.blockScores[key / size] = key / size == (visible - 1) / size ? INFINITY : maximum;
        }
    };
    // Replay uses a fixed capacity. Avoid dispatching thousands of empty
    // CTAs when only the beginning of a large context is live.
    const int stride = gridDim.x * (blockDim.x / 32) * 16;
    for (int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16;
         first < row.count; first += stride)
        tile(first);
}

#include "deepseekv41-indexer-cluster.cuh"
} // namespace

bool CanClusterTopK(int rows) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows * 4);
    cfg.blockDim = dim3(512);
    int active = 0;
    auto rc = cudaOccupancyMaxActiveClusters(&active, V41ClusterTopK<4, 512, 12>, &cfg);
    if (rc != cudaSuccess)
        cudaGetLastError();
    return rc == cudaSuccess && active > 0;
}
void ClusterTopK(const V41DecodeIndexDescriptor *rows, int batch, int ratio, int blockSize) {
    V41ClusterTopK<4, 512, 12><<<batch * 4, 512, 0, cudaStreamPerThread>>>(rows, ratio, blockSize);
}

void Fp4Verify(const V41DecodeIndexDescriptor *rows, const uint8_t *query, int batch, int capacity, int ratio,
               bool blockMax, bool packedKeys) {
    if (packedKeys) {
        dim3 grid(min(256, (capacity + 63) / 64), batch);
        if (blockMax)
            V41PackedIndexScore<true><<<grid, 128, 0, cudaStreamPerThread>>>(rows, query, ratio);
        else
            V41PackedIndexScore<false><<<grid, 128, 0, cudaStreamPerThread>>>(rows, query, ratio);
        return;
    }
    constexpr int perTile = 2;
    dim3 grid((capacity + 127) / 128, (batch + perTile - 1) / perTile);
    if (blockMax)
        V41VerifyFp4Score<perTile, true><<<grid, 256, 0, cudaStreamPerThread>>>(rows, query, batch, ratio);
    else
        V41VerifyFp4Score<perTile, false><<<grid, 256, 0, cudaStreamPerThread>>>(rows, query, batch, ratio);
}

// scratch is caller-owned and remains live until its CUDA stream completes.
bool Fp4Prefill(const void *q, const float *weights, const uint8_t *keys,
        float *output, void *scratch, int batch, int tokens, int count, int ratio, int position) {
    const int groups = batch * tokens * 32 * 4;
    PackQuery<<<(groups + 7) / 8, 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(q), static_cast<uint8_t *>(scratch), groups);
    ScoreFp4<<<dim3((count - 1) / 128 + 1, (tokens - 1) / kQueriesPerBlock + 1, batch), 256, 0, cudaStreamPerThread>>>(
        static_cast<const uint8_t *>(scratch), weights, keys, output, tokens, count, ratio, position);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace fastllm_v41_indexer
