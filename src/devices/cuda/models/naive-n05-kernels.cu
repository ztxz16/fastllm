#include <numeric>
#include "devices/cuda/naive-n05-draft-backend.h"
#include "../ernie55/kernels.h"
#include "devices/cuda/fastllm-cuda-graph-api.cuh"
#include "devices/cuda/naive-n05-swa-settings.h"
#include "devices/cuda/naive-n05-verify-groups.cuh"
#include "devices/cuda/naive-n05-swa-verify.cuh"
#include "devices/cuda/naive-n05-dp-dsa-verify.cuh"
#include "devices/multicuda/fastllm-naive-verify.h"
#include "devices/cuda/low_latency/router.cuh"
#include "devices/cuda/fastllm-cuda-pdl.cuh"
#include "devices/cuda/low_latency/execution.h"
#include "devices/cuda/fastllm-cuda-norm.cuh"
#include "devices/cuda/fastllm-cuda-launch.cuh"
#include "devices/cuda/fastllm-mxfp8-activation.cuh"
#include "devices/cuda/naive-n05-indexer-attention.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
#include "utils.h"
#include "naive-n05-topk.cuh"
#include "naive-n05-topk-compact-sort.cuh"
#include "naive-n05-topk-prefill.cuh"
#include "naive-n05-topk-compact-select.cuh"
#include "../linear/fastllm-native-lowbit-prefill.cuh"
#include "../linear/fastllm-bf16-lt.cuh"
#include "devices/cuda/naive-n05-kv.cuh"
#include "naive-n05-dsa-decode.cuh"
#include "naive-n05-attention-small.cuh"
#include "naive-n05-verify-dense.cuh"
#include "naive-n05-attention-prefetch.cuh"
#include "naive-n05-attention-hopper.cuh"
#include "naive-n05-decode-blackwell.cuh"
#include "naive-n05-prefill.cuh"
#include "naive-n05-prefill-hopper.cuh"
#include "naive-n05-prefill-split.cuh"
#include "naive-n05-swa-query.cuh"
#include "naive-n05-swa-mma.cuh"
#include "naive-n05-swa-ready.cuh"
#ifdef FASTLLM_ENABLE_NAIVE_QKV_SM90
#include "naive-n05-qkv.cuh"
#endif
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
#include "naive-n05-indexer.cuh"
#endif
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <nccl.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <climits>
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
#include "naive-n05-verify-router.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <type_traits>
#include "fastllm-bf16-ordered-dot.cuh"
#include <cstdlib>
#include <cstring>
#include <vector>

// FlashInfer synchronization headers require SM70+. Keep the host pass
// and SM70+ launch stubs; runtime dispatch excludes BF16 attention below SM80.
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTLLM_NAIVE_SWA_FLASHINFER
#include "naive-n05-swa-flashinfer.cuh"
#endif

// Scalar batching and TopK do not require Tensor Cores. Keep them in legacy
// builds as well; the descriptor kernels use the portable SM70 argument ABI.
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTLLM_NAIVE_BATCH_INDEXER
#include "naive-n05-indexer-batch.cuh"
#endif

#if !defined(FASTLLM_CUDA_LEGACY_ONLY)
// Keep host launch stubs and device definitions in every architecture pass.
// MMA bodies and runtime dispatch already guard the SM80-only instructions.
#define FASTLLM_NAIVE_DSA_MMA
#include "naive-n05-dsa-mma.cuh"
#ifndef USE_ROCM
#include "naive-n05-dsa-split.cuh"
#endif
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM100
#include "naive-n05-indexer-sm100.cuh"
#endif
#ifdef FASTLLM_NAIVE_BATCH_INDEXER
#include "naive-n05-indexer-staged.cuh"
#if CUDART_VERSION >= 12040
#include "naive-n05-indexer-compact.cuh"
#endif
#include "naive-n05-indexer-sortpack.cuh"
#include "naive-n05-indexer-wide-select.cuh"
#if (defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)) && CUDART_VERSION >= 12040
#include "naive-n05-indexer-ordered-topk.cuh"
#endif
#include "naive-n05-context-merge.cuh"
#include "naive-n05-context-merge-chunk.cuh"
#endif
#endif

namespace {
using BF16 = __nv_bfloat16;
template <class Kernel> bool BulkKernelSupported(Kernel kernel, size_t shared, int minArch);
constexpr int kSwaWindow = 128;
// Decode graphs keep launch geometry fixed while the live KV length changes.
// Ordinary launches retain the int specialization, with no device-side branch.
struct DecodeKeys {
    const int *length;
    int window;
    __device__ operator int() const { return window ? min(*length, window) : *length; }
};
__device__ int ShortCount(int, int count) { return count; }
__device__ int ShortCount(DecodeKeys keys, int count) { return min((int)keys, count); }
__device__ int VerifyCount(int first, int row) { return first + row; }
__device__ int VerifyCount(DecodeKeys keys, int row) {
    keys.length += row;
    return keys;
}

// Draft graphs append a noncausal block to a bounded sliding prefix.
struct DraftLength {
    const int *length;
    int window, extra;
    __device__ operator int() const { return min(*length - 1, window - 1) + extra; }
};
__device__ int ShortCount(DraftLength keys, int count) { return min((int)keys, count); }

__device__ float RoundBF16(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ float WarpSum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}

// Vector loads pair adjacent lanes of the original 256-thread GEMV. Retain
// each lane's 16-term accumulation, then combine the first shuffle stage
// locally. Four rows share each weight; the remaining tree and sigmoid are exact.
__global__ void BatchRouterSigmoid4096Vector(const BF16 *input, const float *weight,
        float *output, int rows, int experts) {
    const int t = threadIdx.x, first = blockIdx.y * 4, expert = blockIdx.x;
    __shared__ float sums[4][8];
    float2 weights[16];
    float values[4][16][2], partial[4][2]{};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int column = t * 2 + i * 256;
        weights[i] = *(const float2 *)(weight + (size_t)expert * 4096 + column);
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            __align__(4) BF16 fragment[2];
            *(unsigned *)fragment = first + row < rows
                ? *(const unsigned *)(input + (size_t)(first + row) * 4096 + column) : 0;
            values[row][i][0] = (float)fragment[0];
            values[row][i][1] = (float)fragment[1];
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            partial[row][0] += values[row][i][0] * weights[i].x;
            partial[row][1] += values[row][i][1] * weights[i].y;
        }
    }
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        float total = partial[row][0] + partial[row][1];
        #pragma unroll
        for (int stride = 1; stride < 16; stride *= 2)
            total += __shfl_down_sync(0xffffffffu, total, stride);
        if (t % 16 == 0) sums[row][t / 16] = total;
    }
    __syncthreads();
    const int row = t / 32, lane = t % 32;
    float total = lane < 8 ? sums[row][lane] : 0;
    #pragma unroll
    for (int stride = 1; stride < 8; stride *= 2)
        total += __shfl_down_sync(0xffffffffu, total, stride);
    if (lane == 0 && first + row < rows)
        output[(size_t)(first + row) * experts + expert] =
            1.0 / (1.0 + expf(-(total + 0.0f)));
}

// Each lane owns two adjacent partials of the reference GEMV. Combining the
// pair before the warp reduction preserves every FP32 accumulation and tie.
template<int Rows, bool WaitPdl = false>
__global__ void RouterPairs4096(const BF16 *input, const float *weight,
                                float *output, int rows, int experts) {
    const int t = threadIdx.x, first = blockIdx.y * Rows, expert = blockIdx.x;
    __shared__ float sums[Rows][8];
    float partial[Rows][2]{};
    const float *wRow = weight + size_t(expert) * 4096;
    float2 preW[WaitPdl ? 4 : 1];
    if constexpr (WaitPdl) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            preW[i] = *reinterpret_cast<const float2 *>(wRow + t * 2 + i * 256);
        }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
        if (t == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int col = t * 2 + i * 256;
        const float2 w = WaitPdl && i < 4 ? preW[i] : *reinterpret_cast<const float2 *>(wRow + col);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto *x = reinterpret_cast<const __nv_bfloat162 *>(
                input + size_t(min(first + r, rows - 1)) * 4096 + col);
            const float2 v = __bfloat1622float2(*x);
            partial[r][0] = fmaf(v.x, w.x, partial[r][0]);
            partial[r][1] = fmaf(v.y, w.y, partial[r][1]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float value = partial[r][0] + partial[r][1];
#pragma unroll
        for (int d = 1; d < 16; d *= 2) value += __shfl_down_sync(~0u, value, d);
        if (t % 16 == 0) sums[r][t / 16] = value;
    }
    __syncthreads();
    const int lane = t % 32;
#pragma unroll
    for (int r = t / 32; r < Rows; r += 4) {
        float value = lane < 8 ? sums[r][lane] : 0.f;
#pragma unroll
        for (int d = 1; d < 8; d *= 2) value += __shfl_down_sync(~0u, value, d);
        if (lane == 0 && first + r < rows)
            output[size_t(first + r) * experts + expert] = 1.0 / (1.0 + expf(-(value + 0.0f)));
    }
}

// 128-thread vectorized single-row router matching RouterSigmoidSingle bit-for-bit.
// Load each expert's weights before waiting for the input activation.
template<bool WaitPdl = false>
__global__ void RouterSingle128Vec2(const BF16 *__restrict__ input, const float *__restrict__ weight,
                                    float *__restrict__ output, int experts) {
    const int t = threadIdx.x, expert = blockIdx.x, row = blockIdx.y;
    const float *__restrict__ wRow = weight + size_t(expert) * 4096 + t * 2;
    float2 weights[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        weights[i] = *reinterpret_cast<const float2 *>(wRow + i * 256);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WaitPdl) {
        cudaGridDependencySynchronize();
        if (t == 0) cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    float2 p = {0.f, 0.f};
    const BF16 *__restrict__ xRow = input + size_t(row) * 4096 + t * 2;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(xRow + i * 256));
        p.x = fmaf(x.x, weights[i].x, p.x);
        p.y = fmaf(x.y, weights[i].y, p.y);
    }
    __shared__ float sums[8];
    float v = p.x + p.y;
#pragma unroll
    for (int d = 1; d < 16; d *= 2) v += __shfl_down_sync(~0u, v, d);
    if ((t & 15) == 0) sums[t >> 4] = v;
    __syncthreads();
    if (t < 32) {
        v = t < 8 ? sums[t] : 0.f;
#pragma unroll
        for (int d = 1; d < 8; d *= 2) v += __shfl_down_sync(~0u, v, d);
        if (t == 0) output[size_t(row) * experts + expert] = 1.0 / (1.0 + expf(-(v + 0.0f)));
    }
}

constexpr int kRouterTileRows = 8, kRouterTileExperts = 4;
// Four adjacent columns per lane preserve the original 256 partial sums.
__global__ void RouterTile(const BF16 *input, const float *weight, float *output,
                           int rows, int experts) {
    constexpr int ExpertThreads = 256 / kRouterTileExperts;
    const int lane = threadIdx.x % ExpertThreads, group = threadIdx.x / ExpertThreads;
    const int expert = blockIdx.x * kRouterTileExperts + group, first = blockIdx.y * kRouterTileRows;
    float partial[kRouterTileRows][4]{};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int col = i * 256 + lane * 4;
        const float4 w = *reinterpret_cast<const float4 *>(weight + size_t(expert) * 4096 + col);
        #pragma unroll
        for (int r = 0; r < kRouterTileRows; ++r) {
            const auto pack = *reinterpret_cast<const uint2 *>(input + size_t(min(first + r, rows - 1)) * 4096 + col);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pack.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pack.y));
            partial[r][0] = fmaf(a.x, w.x, partial[r][0]);
            partial[r][1] = fmaf(a.y, w.y, partial[r][1]);
            partial[r][2] = fmaf(b.x, w.z, partial[r][2]);
            partial[r][3] = fmaf(b.y, w.w, partial[r][3]);
        }
    }
    __shared__ float sums[kRouterTileExperts][kRouterTileRows][8];
    #pragma unroll
    for (int r = 0; r < kRouterTileRows; ++r) {
        float v = (partial[r][0] + partial[r][1]) + (partial[r][2] + partial[r][3]);
        #pragma unroll
        for (int d = 1; d < 8; d *= 2) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane % 8 == 0) sums[group][r][lane / 8] = v;
    }
    __syncthreads();
    const int r = lane / 8;
    float v = sums[group][r][lane % 8];
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) v += __shfl_down_sync(0xffffffffu, v, d, 8);
    if (lane % 8 == 0 && first + r < rows)
        output[size_t(first + r) * experts + expert] = 1.0 / (1.0 + expf(-(v + 0.0f)));
}

// Reuse activations across experts and weights across rows. Keep the same
// per-lane FMAs and reduction order as the single-row router.
template <int Rows, int Experts>
__global__ void RouterTile4096(const BF16 *__restrict__ input, const float *__restrict__ weight,
                                float *__restrict__ output, int rows, int experts) {
    const int t = threadIdx.x, firstExpert = blockIdx.x * Experts;
    const int ownedRow = blockIdx.y * Rows;
    // Shift the final partial tile inside the input. Only its trailing rows are written.
    const int firstRow = min(ownedRow, rows - Rows);
    __shared__ float sums[Rows * Experts][8];
    float2 partial[Rows][Experts]{};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int col = t * 2 + i * 256;
        float2 w[Experts];
        #pragma unroll
        for (int e = 0; e < Experts; ++e)
            w[e] = *reinterpret_cast<const float2 *>(weight + size_t(firstExpert + e) * 4096 + col);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(
                input + size_t(firstRow + r) * 4096 + col));
            #pragma unroll
            for (int e = 0; e < Experts; ++e) {
                partial[r][e].x = fmaf(x.x, w[e].x, partial[r][e].x);
                partial[r][e].y = fmaf(x.y, w[e].y, partial[r][e].y);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int e = 0; e < Experts; ++e) {
            float value = partial[r][e].x + partial[r][e].y;
            #pragma unroll
            for (int d = 1; d < 16; d *= 2) value += __shfl_down_sync(~0u, value, d);
            if (t % 16 == 0) sums[r * Experts + e][t / 16] = value;
        }
    }
    __syncthreads();
    for (int group = t / 8; group < Rows * Experts; group += 16) {
        float value = sums[group][t % 8];
        const unsigned mask = 0xffu << (t & 24);
        #pragma unroll
        for (int d = 1; d < 8; d *= 2) value += __shfl_down_sync(mask, value, d, 8);
        const int row = firstRow + group / Experts;
        if (t % 8 == 0 && row >= ownedRow)
            output[size_t(row) * experts + firstExpert + group % Experts] =
                1.0 / (1.0 + expf(-(value + 0.f)));
    }
}

// Keep the full argument block below the legacy 4 KiB CUDA limit.
constexpr int kDraftKVLayersPerLaunch = 80;
struct DraftKVWeights { const void *data[kDraftKVLayersPerLaunch]; };
__global__ void DraftKVPointerTable(DraftKVWeights weights, const void *input,
        BF16 *output, void **pointers, int first, int count, int layers, size_t stride) {
    int i = threadIdx.x;
    if (i < count) {
        const int layer = first + i;
        pointers[layer] = const_cast<void *>(weights.data[i]);
        pointers[layers + layer] = const_cast<void *>(input);
        pointers[2 * layers + layer] = output + (size_t)layer * stride;
    }
}
struct DraftKVDestinations {
    const BF16 *raw[kDraftKVLayersPerLaunch];
    const float *norm[kDraftKVLayersPerLaunch];
    BF16 *key[kDraftKVLayersPerLaunch], *value[kDraftKVLayersPerLaunch];
    int length[kDraftKVLayersPerLaunch], rows[kDraftKVLayersPerLaunch], start[kDraftKVLayersPerLaunch];
};
static_assert(sizeof(DraftKVDestinations) + 64 <= 4096, "Draft KV argument limit");
__device__ void DraftWriteHead(const BF16 *key, const float *norm, BF16 *outK, BF16 *outV,
        int position, int width, int dim, float eps, float theta) {
    const int t = threadIdx.x;
    __shared__ float sums[8];
    __shared__ BF16 normalized[256];
    float value = t < dim ? (float)key[t] : 0;
    float partial = WarpSum(value * value);
    if ((t & 31) == 0) sums[t / 32] = partial;
    __syncthreads();
    if (t < 32) {
        float total = WarpSum(t < 8 ? sums[t] : 0);
        if (t == 0) sums[0] = total;
    }
    __syncthreads();
    // Match KimiK3RMSNorm: BF16 normalization, FP32 weight, then BF16.
    if (t < dim)
        normalized[t] = __float2bfloat16(RoundBF16(value * rsqrtf(sums[0] / dim + eps)) * norm[t]);
    __syncthreads();
    if (t < dim / 2) {
        float angle = (float)(position) * powf(theta, -2.0f * t / dim);
        float c = RoundBF16(cosf(angle)), s = RoundBF16(sinf(angle));
        float a = (float)normalized[t], b = (float)normalized[t + dim / 2];
        outK[t] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
        outK[t + dim / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
    }
    if (t < dim) outV[t] = key[width + t];
}
__global__ void DraftNormRopeWrite(DraftKVDestinations dst, int rows,
        int heads, int dim, float eps, float theta) {
    int head = blockIdx.x % heads, row = (blockIdx.x / heads) % rows;
    int slot = blockIdx.x / (heads * rows);
    if (row >= dst.rows[slot]) return;
    int width = heads * dim;
    auto key = dst.raw[slot] + (size_t)row * 2 * width + head * dim;
    size_t out = (size_t)(dst.length[slot] + row) * width + head * dim;
    DraftWriteHead(key, dst.norm[slot], dst.key[slot] + out, dst.value[slot] + out,
                   dst.start[slot] + row, width, dim, eps, theta);
}
__global__ void DraftNormRopeWriteAccepted(const BF16 *raw, const FastllmNaiveDraftKVSlot *slots,
        const int *emitted, int batch, int rows, int heads, int dim, float eps, float theta) {
    int head = blockIdx.x % heads, token = blockIdx.x / heads;
    int request = token / rows, row = token % rows, layer = blockIdx.y;
    // The anchor is committed even when every draft token was rejected.
    if (row > emitted[request]) return;
    const auto slot = slots[(size_t)layer * batch + request];
    if (slot.targetPair && !layer && !row && !head) {
        if (!threadIdx.x) {
            slot.targetPair[0] = slot.position;
            slot.targetPair[1] = emitted[request] + 1;
        }
        // Only the last live row clears the captured graph's inactive slots.
        for (int i = threadIdx.x; i < slot.paddingAfter; i += blockDim.x)
            reinterpret_cast<int2 *>(slot.targetPair)[1 + i] = make_int2(0, 0);
    }
    const int width = heads * dim;
    const auto key = raw + ((size_t)layer * batch * rows + token) * 2 * width + head * dim;
    size_t out = (size_t)row * width + head * dim;
    DraftWriteHead(key, slot.norm, (BF16 *)slot.key + out, (BF16 *)slot.value + out,
                   slot.position + row, width, dim, eps, theta);
}
void Output(fastllm::Data &out, fastllm::DataType type, const std::vector<int> &dims) {
    const int device = FastllmCudaGetDevice();
    if (out.cudaData != nullptr && out.dataType == type &&
        out.dataDevice == fastllm::DataDevice::CUDA &&
        out.dataDeviceIds.size() == 1 && out.dataDeviceIds[0] == device) {
        if (out.dims == dims && (out.isFake || out.Count(0) <= out.expansionSize)) {
            return;
        }
        if (!out.isFake && out.expansionDims.empty()) {
            uint64_t need = 1;
            for (int d : dims) need *= (uint64_t)d;
            if (need <= out.expansionSize) {
                out.Resize(dims);
                return;
            }
        }
    }
    out.dataType = type;
    out.Resize(dims);
    out.ToDevice(fastllm::DataDevice::CUDA, {device}, false);
    out.Allocate(false);
}
// Return zero without touching output when the router fast path is unsupported.
int RouterRows(const fastllm::Data &input, const fastllm::Data &weight,
               const fastllm::Data &output, fastllm::DataType type = fastllm::BFLOAT16) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    auto onDevice = [&](const Data &x) {
        return x.dataDevice == DataDevice::CUDA && x.dataDeviceIds.size() == 1 &&
            x.dataDeviceIds[0] == device && x.cudaData;
    };
    if (&input == &output || &weight == &output ||
        (output.cudaData && (output.cudaData == input.cudaData || output.cudaData == weight.cudaData)) ||
        !onDevice(input) || !onDevice(weight) || input.dataType != type ||
        weight.dataType != FLOAT32 || input.dims.empty() || input.dims.back() != 4096 ||
        weight.dims.size() != 2 || weight.dims[1] != 4096 || weight.dims[0] <= 0 ||
        weight.strides.size() != 2 || weight.strides[0] != 4096 || weight.strides[1] != 1 ||
        input.strides.size() != input.dims.size()) return 0;
    int64_t count = 1;
    for (int axis = (int)input.dims.size() - 1; axis >= 0; --axis) {
        if (input.strides[axis] != count || input.dims[axis] <= 0) return 0;
        count *= input.dims[axis];
        // Larger batches use four rows per CTA. Bound by grid.y,
        // not a particular speculative block size or request concurrency.
        if (count > (int64_t)4 * 65535 * 4096) return 0;
    }
    return count / 4096;
}

void CheckLaunch() {
    auto status = cudaGetLastError();
    if (status != cudaSuccess && FastllmCudaGraphIsCapturingFast()) {
        FastllmCudaSetThreadError();
        return;
    }
    fastllm::AssertInFastLLM(status == cudaSuccess,
        std::string("Naive-N0.5 CUDA: ") + cudaGetErrorString(status));
}

// Each thread owns a disjoint vector/scalar column. Moving rows in increasing order
// is overlap-safe even when dropping just one row; no other thread touches
// that column. K and V share a launch and retain their reserved capacity.
template <typename T>
__global__ void TrimCachePair(T *key, T *value, int keyColumns,
                              int valueColumns, int drop, int keep) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    T *data = column < keyColumns ? key : value;
    int columns = column < keyColumns ? keyColumns : valueColumns;
    if (column >= keyColumns) column -= keyColumns;
    if (column >= columns) return;
    for (int row = 0; row < keep; ++row)
        data[(size_t)row * columns + column] = data[(size_t)(row + drop) * columns + column];
}

constexpr int kTrimTileBytes = 64;
constexpr int kTrimMaxRows = 128;

// A CTA owns a disjoint 64-byte column tile and stages all retained rows
// before writing. The barrier makes overlapping suffix moves safe while rows
// are copied in parallel; other CTAs never read or write these columns.
template <bool ToRing, typename T>
__global__ void SwaCacheLayout(T *key, T *value, int kc, int vc, int count, int first) {
    constexpr int columns = kTrimTileBytes / sizeof(T);
    __shared__ T rows[kSwaWindow * columns];
    int keyBlocks = (kc + columns - 1) / columns;
    bool isKey = blockIdx.x < keyBlocks;
    T *data = isKey ? key : value;
    int stride = isKey ? kc : vc;
    int column = (isKey ? blockIdx.x : blockIdx.x - keyBlocks) * columns;
    for (int i = threadIdx.x; i < count * columns; i += blockDim.x) {
        int row = i / columns, col = column + i % columns;
        int source = ToRing ? row : ((first + row) & (kSwaWindow - 1));
        if (col < stride) rows[i] = data[(size_t)source * stride + col];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count * columns; i += blockDim.x) {
        int row = i / columns, col = column + i % columns;
        int dest = ToRing ? ((first + row) & (kSwaWindow - 1)) : row;
        if (col < stride) data[(size_t)dest * stride + col] = rows[i];
    }
}

template <typename T>
__global__ void CommitSwaVerify(T *key, T *value, int kc, int vc, int past) {
    int column = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    const int slot = (past + row) & (kSwaWindow - 1);
    if (column < kc) key[(size_t)slot * kc + column] = key[(size_t)(kSwaWindow + row) * kc + column];
    else if ((column -= kc) < vc)
        value[(size_t)slot * vc + column] = value[(size_t)(kSwaWindow + row) * vc + column];
}

template <typename T, bool Dynamic = false, int MaxRows = kTrimMaxRows, int TileBytes = kTrimTileBytes,
          bool DynamicShared = false>
__device__ void TrimCachePairTiledBody(T *key, T *value, int keyColumns,
                                 int valueColumns, int drop, int keep, const int *decodeKeys = nullptr) {
    if constexpr (Dynamic) { if (*decodeKeys <= keep) return; }
    constexpr int columns = TileBytes / sizeof(T);
    __shared__ T localRows[DynamicShared ? 1 : MaxRows * columns];
    extern __shared__ __align__(16) unsigned char sharedRows[];
    T *rows = DynamicShared ? reinterpret_cast<T *>(sharedRows) : localRows;
    int keyBlocks = (keyColumns + columns - 1) / columns;
    bool isKey = blockIdx.x < keyBlocks;
    T *data = isKey ? key : value;
    int stride = isKey ? keyColumns : valueColumns;
    int firstColumn = (isKey ? blockIdx.x : blockIdx.x - keyBlocks) * columns;
    for (int i = threadIdx.x; i < keep * columns; i += blockDim.x) {
        int row = i / columns, col = firstColumn + i % columns;
        if (col < stride) rows[i] = data[(size_t)(row + drop) * stride + col];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < keep * columns; i += blockDim.x) {
        int row = i / columns, col = firstColumn + i % columns;
        if (col < stride) data[(size_t)row * stride + col] = rows[i];
    }
}

template <typename T, bool Dynamic = false, int MaxRows = kTrimMaxRows, int TileBytes = kTrimTileBytes>
__global__ void TrimCachePairTiled(T *key, T *value, int kc, int vc, int drop, int keep, const int *live = nullptr) {
    TrimCachePairTiledBody<T, Dynamic, MaxRows, TileBytes>(key, value, kc, vc, drop, keep, live);
}
struct DraftTrimBatch {
    BF16 *key[kDraftKVLayersPerLaunch], *value[kDraftKVLayersPerLaunch];
    int width[kDraftKVLayersPerLaunch], drop[kDraftKVLayersPerLaunch], keep[kDraftKVLayersPerLaunch];
};
template<int MaxRows, int TileBytes>
__global__ void BatchDraftTrim(DraftTrimBatch batch) {
    const int i = blockIdx.y;
    if (!batch.drop[i]) return;
    TrimCachePairTiledBody<BF16, false, MaxRows, TileBytes>(batch.key[i], batch.value[i],
        batch.width[i], batch.width[i], batch.drop[i], batch.keep[i]);
}
// Wide vector transactions amortize the long-window suffix move. Each CTA
// still owns complete columns, so even a one-row overlapping move is safe.
template<int TileBytes>
__global__ void BatchDraftTrimVector(DraftTrimBatch batch) {
    const int i = blockIdx.y;
    if (!batch.drop[i]) return;
    TrimCachePairTiledBody<uint4, false, 1024, TileBytes, true>(
        (uint4 *)batch.key[i], (uint4 *)batch.value[i], batch.width[i] / 8,
        batch.width[i] / 8, batch.drop[i], batch.keep[i]);
}
__global__ void BatchDraftTrimColumns(DraftTrimBatch batch) {
    const int i = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (!batch.drop[i] || col >= 2 * batch.width[i]) return;
    BF16 *data = col < batch.width[i] ? batch.key[i] : batch.value[i];
    const int column = col % batch.width[i];
    for (int row = 0; row < batch.keep[i]; ++row)
        data[(size_t)row * batch.width[i] + column] = data[(size_t)(row + batch.drop[i]) * batch.width[i] + column];
}
// One CTA commits the accepted rows of one request/layer. The verifier
// already installed the stable table on this stream. Unused rows have count 0.
__global__ void CommitBoundSwa(const void *const *bindings, const int2 *accepted,
        uint64_t slidingMask, int tableStride, int kc, int vc) {
    const int request = blockIdx.y, layer = blockIdx.z;
    const int2 item = accepted[request];
    if (!item.y || !(slidingMask & (uint64_t(1) << layer))) return;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= kc + vc) return;
    const auto *entry = bindings + size_t(layer) * tableStride + request * 4;
    auto *ptr = (uint4 *)entry[column >= kc];
    const int width = column < kc ? kc : vc, local = column < kc ? column : column - kc;
    for (int row = 0; row < item.y; ++row)
        ptr[size_t((item.x + row) & (kSwaWindow - 1)) * width + local] =
            ptr[size_t(kSwaWindow + row) * width + local];
}

constexpr int kSwaCommitsPerLaunch = 112;
struct SwaCommitBatch {
    void *key[kSwaCommitsPerLaunch], *value[kSwaCommitsPerLaunch];
    int kc[kSwaCommitsPerLaunch], vc[kSwaCommitsPerLaunch], past[kSwaCommitsPerLaunch],
        count[kSwaCommitsPerLaunch], fp8[kSwaCommitsPerLaunch];
};
static_assert(sizeof(SwaCommitBatch) <= 4096, "SWA commit argument limit");
template<typename T>
__device__ void CommitSwaElement(SwaCommitBatch batch, int i, int row, int col) {
    T *key = (T *)batch.key[i], *value = (T *)batch.value[i];
    const int slot = (batch.past[i] + row) & (kSwaWindow - 1);
    if (col < batch.kc[i]) key[(size_t)slot * batch.kc[i] + col] = key[(size_t)(kSwaWindow + row) * batch.kc[i] + col];
    else if ((col -= batch.kc[i]) < batch.vc[i])
        value[(size_t)slot * batch.vc[i] + col] = value[(size_t)(kSwaWindow + row) * batch.vc[i] + col];
}
__global__ void BatchCommitSwaVerify(SwaCommitBatch batch) {
    int i = blockIdx.z, row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch.count[i]) return;
    if (batch.fp8[i]) CommitSwaElement<uint8_t>(batch, i, row, col);
    else CommitSwaElement<BF16>(batch, i, row, col);
}

__global__ void BatchCommitSwaVerifyVec(SwaCommitBatch batch) {
    const int i = blockIdx.y;
    const int elements = batch.fp8[i] ? 16 : 8;
    const int kc = batch.kc[i] / elements, vc = batch.vc[i] / elements;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= kc + vc) return;
    auto *data = static_cast<uint4 *>(col < kc ? batch.key[i] : batch.value[i]);
    const int width = col < kc ? kc : vc, local = col < kc ? col : col - kc;
    for (int row = 0; row < batch.count[i]; ++row) {
        const int slot = (batch.past[i] + row) & (kSwaWindow - 1);
        data[size_t(slot) * width + local] = data[size_t(kSwaWindow + row) * width + local];
    }
}

template <typename T>
void LaunchTrimCachePair(T *key, T *value, int keyColumns,
                        int valueColumns, int drop, int keep) {
    if (keep <= kTrimMaxRows) {
        constexpr int columns = kTrimTileBytes / sizeof(T);
        int blocks = (keyColumns + columns - 1) / columns +
                     (valueColumns + columns - 1) / columns;
        TrimCachePairTiled<<<blocks, 256>>>(key, value, keyColumns, valueColumns, drop, keep);
    } else if (keep <= 1024) {
        // Stage each disjoint column tile before overwriting its overlapping
        // source. A 32-byte tile keeps the draft window within 32 KiB of shared
        // memory and exposes parallelism across columns on every architecture.
        constexpr int columns = 32 / sizeof(T);
        int blocks = (keyColumns + columns - 1) / columns +
                     (valueColumns + columns - 1) / columns;
        TrimCachePairTiled<T, false, 1024, 32><<<blocks, 256>>>(
            key, value, keyColumns, valueColumns, drop, keep);
    } else {
        TrimCachePair<<<(keyColumns + valueColumns + 255) / 256, 256>>>(
            key, value, keyColumns, valueColumns, drop, keep);
    }
}

using naive_topk::OrderedScoreBits;

// Emit ordered scores during decode scoring. Only the CUB fallback needs
// an explicit position array; cooperative selection derives positions itself.
struct IndexerTopKOutput {
    unsigned *scoreBits;
    int *positions;
    __device__ void Store(int index, float score) const {
        scoreBits[index] = OrderedScoreBits(score);
        if (positions) positions[index] = index;
    }
};

using naive_topk::TopKOrder;

// Sorting the original score bits plus the inverse position preserves the CPU
// comparator, including +/-0 ties. Separate causal segment ends exclude future
// keys even when a valid score is -infinity; no score matrix leaves the GPU.
__global__ void EncodeTopK(const float *scores, unsigned long long *order,
                           int *offsets, int queries, int keys, int queryStart) {
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    int count = queryStart + row + 1;
    if (offsets && col == 0) {
        offsets[row] = row * keys;
        offsets[queries + row] = row * keys + count;
    }
    if (col >= count) return;
    order[(size_t)row * keys + col] =
        TopKOrder(OrderedScoreBits(scores[(size_t)row * keys + col]), col);
}
__global__ void DecodeTopK(const unsigned long long *order, int *indices,
                           int keys, int queryStart, int topK) {
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= topK) return;
    indices[(size_t)row * topK + col] = col <= queryStart + row
        ? (int)(0xffffffffu - (unsigned)order[(size_t)row * keys + col]) : -1;
}

// CUB radix sort is stable: ascending input positions resolve equal score
// bits without sorting an additional 32-bit position suffix.
__global__ void EncodeTopKPairs(const float *scores, unsigned *bits, int *positions, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        bits[i] = OrderedScoreBits(scores[i]);
        positions[i] = i;
    }
}

__global__ void DecodeTopKPairs(const int *positions, int *indices, int count, int topK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < topK) indices[i] = i < count ? positions[i] : -1;
}

// Cache device capability once per worker/device, before repeated Graph captures.
// The selector specializes K=2048; other shapes retain the CUB fallback.
int CooperativeTopKBlocks(int count, int topK) {
    using namespace naive_topk;
    if (topK != kTopK || count < kMinKeys || count > kMaxKeys) return 0;
    int device = FastllmCudaGetDevice();
    static thread_local std::vector<int> blockCounts;
    if (device >= (int)blockCounts.size()) blockCounts.resize(device + 1, -1);
    if (blockCounts[device] < 0) {
        cudaDeviceProp prop;
        auto status = cudaGetDeviceProperties(&prop, device);
        fastllm::AssertInFastLLM(status == cudaSuccess, "Naive TopK device query failed.");
        blockCounts[device] = 0;
        if (prop.cooperativeLaunch) {
            int floatBlocks, bitBlocks;
            status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&floatBlocks,
                Select<float>, kThreads, 0);
            fastllm::AssertInFastLLM(status == cudaSuccess, "Naive TopK occupancy query failed.");
            status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bitBlocks,
                Select<unsigned>, kThreads, 0);
            fastllm::AssertInFastLLM(status == cudaSuccess, "Naive TopK occupancy query failed.");
            blockCounts[device] = std::min(kMaxBlocks,
                std::min(floatBlocks, bitBlocks) * prop.multiProcessorCount);
        }
    }
    return blockCounts[device];
}

template <typename Score>
void CooperativeTopK(const Score *scores, int count, int blocks, fastllm::Data &indices) {
    using namespace fastllm;
    using namespace naive_topk;
    // Each invocation owns its scratch through the existing graph-aware allocator.
    Data workspace;
    Output(workspace, INT32, {(int)(sizeof(Workspace) / sizeof(int))});
    Output(indices, INT32, {1, kTopK});
    auto *scratch = (Workspace *)workspace.cudaData;
    auto *candidates = &scratch->candidates;
    auto *histograms = scratch->partials;
    auto *ties = scratch->ties;
    auto *state = &scratch->state;
    void *args[] = {&scores, &count, &histograms, &ties, &state, &candidates};
    auto status = cudaLaunchCooperativeKernel((void *)naive_topk::Select<Score>,
        blocks, kThreads, args, 0, cudaStreamPerThread);
    AssertInFastLLM(status == cudaSuccess, "Naive cooperative TopK selection failed.");
    naive_topk::Sort<<<1, kThreads, 0, cudaStreamPerThread>>>(candidates, state, (int *)indices.cudaData);
    CheckLaunch();
}

// Owning outputs hold all sorted positions and expose only the first topK.
// A borrowed row can hold only topK indices: sort into separate storage when
// count exceeds that view, then copy its selected prefix without overrunning it.
void SortTopKPairs(const unsigned *input, const int *positions, int count,
                   int topK, fastllm::Data &indices) {
    using namespace fastllm;
    Data sorted, workspace, sortedPositions;
    const bool copyPrefix = indices.isFake && count > topK;
    Data &positionsOutput = copyPrefix ? sortedPositions : indices;
    Output(sorted, INT32, {count});
    Output(positionsOutput, INT32, {1, std::max(count, topK)});
    auto *output = (unsigned *)sorted.cudaData;
    auto *outputPositions = (int *)positionsOutput.cudaData;
    size_t bytes = 0;
    // Stable sorting resolves equal score bits by ascending input position.
    auto status = cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes,
        input, output, positions, outputPositions, count, 0, 32, cudaStreamPerThread);
    AssertInFastLLM(status == cudaSuccess && (bytes + 3) / 4 <= INT_MAX,
        "Naive-N0.5 TopK workspace query failed.");
    Output(workspace, INT32, {(int)((bytes + 3) / 4)});
    status = cub::DeviceRadixSort::SortPairsDescending(workspace.cudaData, bytes,
        input, output, positions, outputPositions, count, 0, 32, cudaStreamPerThread);
    AssertInFastLLM(status == cudaSuccess, "Naive-N0.5 GPU TopK failed.");
    if (copyPrefix || count < topK)
        DecodeTopKPairs<<<(topK + 255) / 256, 256>>>(
            outputPositions, (int *)indices.cudaData, count, topK);
    indices.Resize({1, topK});
}

using naive_topk::SelectTopKCompact;
using naive_topk::SelectTopKCompactRow;

// One CTA selects and sorts one causal row in shared memory. Both helpers
// see storage row zero. The physical row and its causal count come from the caller.
__device__ void SelectSortTop2048Row(const float *scores, int keys, int count, int *indices) {
    constexpr int topK = 2048, threads = 256, items = topK / threads;
    __shared__ unsigned long long candidates[topK];
    __shared__ int offsets[2];
    __shared__ typename naive_topk::CompactTopKSort<items, threads, 4>::TempStorage sortStorage;
    SelectTopKCompactRow<false>(scores, candidates, offsets, 1, count, topK, topK, 0);
    __syncthreads();
    naive_topk::SortTopKCompactRow<items, false, threads, 4>(candidates, offsets,
        indices, 1, topK, topK, keys, sortStorage, 0, 0);
}

__global__ void SelectSortTop2048(const float *scores, int keys, int queryStart, int *indices,
                                  int partRows = 0, int gap = 0) {
    const int row = blockIdx.x;
    const int count = queryStart + row + 1 + (partRows && row >= partRows ? gap : 0);
    SelectSortTop2048Row(scores + size_t(row) * keys, keys, count, indices + size_t(row) * 2048);
}

void LaunchSelectSortTop2048(const float *scores, int rows, int keys, int past, int *indices,
                             int partRows = 0, int gap = 0) {
    if (keys > 8192 && keys <= 16384 && past >= 2048 && rows >= 32) {
        const int arch = FastllmCudaRuntimeArch();
        if (arch == 100 || arch == 103) {
            naive_topk::SelectSortPrefill16K<<<rows, 512>>>(scores, keys, past, indices, partRows, gap);
            return;
        }
    }
    SelectSortTop2048<<<rows, 256>>>(scores, keys, past, indices, partRows, gap);
}

// The wide Blackwell scan also handles long histories. A sampled cutoff is
// used only when the full scan proves its candidates contain the exact TopK.
void LaunchSelectTopKCompact(const float *scores, unsigned long long *selected, int *offsets,
                            int queries, int keys, int queryStart, int topK, int capacity,
                            int partRows = 0, int gap = 0) {
    if ((int64_t)keys >= 4LL * capacity && topK >= 256) {
        // A wider vectorized scan amortizes its histogram over a long live
        // prefix. The sample only proposes a cutoff; all candidates are checked.
        const int arch = FastllmCudaRuntimeArch();
        const bool wideBlackwell = (arch == 100 || arch == 103) && queries >= 128 &&
            topK == 2048 && capacity == 4096 && queryStart >= 32768;
        const bool wideHopper = arch == 90 && queries >= 128 && ((topK > capacity / 2 && keys >= 32768) ||
            (topK == 2048 && capacity == 4096 && queryStart >= 32768));
        if (wideBlackwell)
            SelectTopKCompact<true, 4, 1024><<<queries, 1024>>>(scores, selected, offsets, queries,
                keys, queryStart, topK, capacity, partRows, gap);
        else if (int64_t(keys) > 32LL * capacity && !wideHopper)
            SelectTopKCompact<false><<<queries, 256>>>(scores, selected, offsets, queries,
                keys, queryStart, topK, capacity, partRows, gap);
        else if (wideHopper)
            SelectTopKCompact<true, 2, 1024><<<queries, 1024>>>(scores, selected, offsets, queries,
                keys, queryStart, topK, capacity, partRows, gap);
        else if (topK > capacity / 2)
            SelectTopKCompact<true, 4, 512><<<queries, 512>>>(scores, selected, offsets, queries,
                keys, queryStart, topK, capacity, partRows, gap);
        else
            SelectTopKCompact<true><<<queries, 256>>>(scores, selected, offsets, queries,
                keys, queryStart, topK, capacity, partRows, gap);
    } else {
        SelectTopKCompact<false><<<queries, 256>>>(scores, selected, offsets, queries,
            keys, queryStart, topK, capacity, partRows, gap);
    }
}
#ifdef FASTLLM_NAIVE_DSA_MMA
__global__ void SelectSortBatchTop2048(naive_dsa_mma::PrefillIndexerBatch batch, const float *scores) {
    const auto &entry = batch.Find(blockIdx.x);
    const int local = blockIdx.x - entry.rowOffset;
    const int position = !entry.part || local < entry.part ? entry.first + local : entry.second + local - entry.part;
    SelectSortTop2048Row(scores + entry.scoreOffset + size_t(local) * entry.keys,
                         entry.keys, entry.past + position + 1, entry.output + size_t(local) * 2048);
}
#endif
// AllGather writes [front_0, back_0, front_1, back_1, ...]. Each
// thread owns one column across all tiles, so the permutation is in-place.
template<int Ranks>
__global__ void RestoreBalancedRows(int *indices, int tileElements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tileElements) return;
    int values[2 * Ranks];
    #pragma unroll
    for (int tile = 0; tile < 2 * Ranks; ++tile)
        values[tile] = indices[(size_t)tile * tileElements + i];
    #pragma unroll
    for (int rank = 0; rank < Ranks; ++rank) {
        indices[(size_t)rank * tileElements + i] = values[2 * rank];
        indices[(size_t)(2 * Ranks - 1 - rank) * tileElements + i] = values[2 * rank + 1];
    }
}

using naive_topk::SortTopKCompact;

template <typename Output>
__device__ void RopeHeadTo(const BF16 *x, Output out, float position,
                           int rotaryDim, float theta, int first = threadIdx.x) {
    for (int d = first; d < rotaryDim / 2; d += blockDim.x) {
        float angle = position * powf(theta, -2.0f * d / rotaryDim);
        float c = RoundBF16(cosf(angle)), s = RoundBF16(sinf(angle));
        float a = (float)x[d], b = (float)x[d + rotaryDim / 2];
        // Match eager GPT-NeoX RoPE, including each BF16 multiplication.
        out[d] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
        out[d + rotaryDim / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
    }
}

#include "naive-n05-swa-qkv.cuh"

__device__ void RopeHead(BF16 *x, float position, int rotaryDim, float theta) {
    RopeHeadTo(x, x, position, rotaryDim, theta);
}

__global__ void Rope(BF16 *data, const float *positions, int heads, int dim,
                     int rotaryDim, float theta) {
    int row = blockIdx.x;
    RopeHead(data + (size_t)row * dim, positions[row / heads], rotaryDim, theta);
}

// Share RoPE frequencies across heads when prefill has enough independent tokens.
__global__ void RopeToken(BF16 *data, const float *positions, int heads, int dim,
                          int rotaryDim, float theta) {
    __shared__ float cosine[128], sine[128];
    const int token = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    if (t < rotaryDim / 2) {
        float angle = positions[token] * powf(theta, -2.0f * t / rotaryDim);
        cosine[t] = RoundBF16(cosf(angle));
        sine[t] = RoundBF16(sinf(angle));
    }
    __syncthreads();
    for (int head = warp; head < heads; head += 8) {
        BF16 *x = data + ((size_t)token * heads + head) * dim;
        for (int d = lane; d < rotaryDim / 2; d += 32) {
            float a = (float)x[d], b = (float)x[d + rotaryDim / 2];
            float c = cosine[d], s = sine[d];
            x[d] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
            x[d + rotaryDim / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
        }
    }
}

// Each CTA owns one head. Packed projection input is unpacked while rotating
// Q/K and scaling V, without intermediate Split kernels.
template <bool Packed>
__global__ void RopeQKScaleV(BF16 *q, BF16 *k, BF16 *v, const float *positions,
                            int heads, int kvHeads, int dim, int valueDim,
                            int rotaryDim, float theta, BF16 valueScale, const BF16 *qkv) {
    int totalHeads = heads + 2 * kvHeads;
    int token = blockIdx.x / totalHeads, head = blockIdx.x % totalHeads;
    const size_t base = (size_t)token * ((heads + kvHeads) * dim + kvHeads * valueDim);
    if (head < heads + kvHeads) {
        BF16 *x = head < heads ? q + ((size_t)token * heads + head) * dim
            : k + ((size_t)token * kvHeads + head - heads) * dim;
        const BF16 *src = Packed ? qkv + base + head * dim : x;
        RopeHeadTo(src, x, positions[token], rotaryDim, theta);
        if constexpr (Packed)
            for (int d = rotaryDim + threadIdx.x; d < dim; d += blockDim.x) x[d] = src[d];
    } else {
        BF16 *x = v + ((size_t)token * kvHeads + head - heads - kvHeads) * valueDim;
        const BF16 *src = Packed ? qkv + base + (heads + kvHeads) * dim
            + (head - heads - kvHeads) * valueDim : x;
        for (int d = threadIdx.x; d < valueDim; d += blockDim.x)
            x[d] = __float2bfloat16_rn((float)src[d] * (float)valueScale);
    }
}

// Share the position-dependent rotation across Q/K heads of a token.
// Each warp owns whole pairs, including for in-place non-packed input.
template <bool Packed>
__global__ void RopeQKScaleVToken(BF16 *q, BF16 *k, BF16 *v, const float *positions,
        int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, BF16 valueScale, const BF16 *qkv) {
    __shared__ float cosine[128], sine[128];
    int token = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    if (t < rotaryDim / 2) {
        float angle = positions[token] * powf(theta, -2.0f * t / rotaryDim);
        cosine[t] = RoundBF16(cosf(angle));
        sine[t] = RoundBF16(sinf(angle));
    }
    __syncthreads();
    const size_t base = (size_t)token * ((heads + kvHeads) * dim + kvHeads * valueDim);
    for (int head = warp; head < heads + 2 * kvHeads; head += 8) {
        if (head < heads + kvHeads) {
            BF16 *x = head < heads ? q + ((size_t)token * heads + head) * dim
                : k + ((size_t)token * kvHeads + head - heads) * dim;
            const BF16 *src = Packed ? qkv + base + head * dim : x;
            for (int d = lane; d < rotaryDim / 2; d += 32) {
                float a = (float)src[d], b = (float)src[d + rotaryDim / 2];
                float c = cosine[d], s = sine[d];
                x[d] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
                x[d + rotaryDim / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
            }
            if constexpr (Packed)
                for (int d = rotaryDim / 2 + lane; d < dim / 2; d += 32)
                    ((__nv_bfloat162 *)x)[d] = ((const __nv_bfloat162 *)src)[d];
        } else {
            BF16 *x = v + ((size_t)token * kvHeads + head - heads - kvHeads) * valueDim;
            const BF16 *src = Packed ? qkv + base + (heads + kvHeads) * dim
                + (head - heads - kvHeads) * valueDim : x;
            for (int d = lane; d < valueDim / 2; d += 32)
                ((__nv_bfloat162 *)x)[d] = __hmul2(((const __nv_bfloat162 *)src)[d],
                    __halves2bfloat162(valueScale, valueScale));
        }
    }
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
// Packed 192/128 projection with a 64-column split-half RoPE. Eight
// consecutive vector lanes cover both rotary halves of each Q/K head.
__device__ __forceinline__ void LoadPackedRopeAngles(const float *positions, float theta, BF16 *cosine, BF16 *sine) {
    const int t = threadIdx.x;
    if (t < 32) {
        float angle = positions[blockIdx.x] * powf(theta, -2.f * t / 64);
        cosine[t] = __float2bfloat16_rn(cosf(angle));
        sine[t] = __float2bfloat16_rn(sinf(angle));
    }
    __syncthreads();
}

__device__ __forceinline__ void RotatePackedQK(uint4 &data, int col, const BF16 *cosine, const BF16 *sine) {
    auto *a = reinterpret_cast<__nv_bfloat162 *>(&data);
    int inHead = col % 24;
    if (inHead < 8) {
        // A 24-vector head starts on an eight-lane boundary.
        unsigned active = 0xffu << (threadIdx.x % 32 / 8 * 8);
        uint4 other = make_uint4(__shfl_xor_sync(active, data.x, 4, 8), __shfl_xor_sync(active, data.y, 4, 8),
                                  __shfl_xor_sync(active, data.z, 4, 8), __shfl_xor_sync(active, data.w, 4, 8));
        const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&other);
        uint4 cv = ((const uint4 *)cosine)[inHead % 4], sv = ((const uint4 *)sine)[inHead % 4];
        const auto *c = reinterpret_cast<const __nv_bfloat162 *>(&cv);
        const auto *s = reinterpret_cast<const __nv_bfloat162 *>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto x = __hmul2_rn(a[j], c[j]), y = __hmul2_rn(b[j], s[j]);
            a[j] = inHead < 4 ? __hsub2_rn(x, y) : __hadd2_rn(x, y);
        }
    }
}

__device__ __forceinline__ void ScalePackedV(uint4 &data, BF16 scale) {
    auto *a = reinterpret_cast<__nv_bfloat162 *>(&data);
    #pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = __hmul2_rn(a[j], __halves2bfloat162(scale, scale));
}

__global__ void RopePackedPrefillTiled(BF16 *q, BF16 *k, BF16 *v, const float *positions,
        int heads, int kvHeads, float theta, BF16 scale, const BF16 *packed) {
    __shared__ __align__(16) BF16 cosine[32], sine[32];
    int token = blockIdx.x, t = threadIdx.x;
    LoadPackedRopeAngles(positions, theta, cosine, sine);
    const int qWidth = heads * 24, kWidth = kvHeads * 24, vWidth = kvHeads * 16;
    const int width = qWidth + kWidth + vWidth;
    int col = blockIdx.y * blockDim.x + t;
    if (col >= width) return;
    uint4 data = ((const uint4 *)packed)[size_t(token) * width + col];
    uint4 *dst;
    if (col < qWidth + kWidth) {
        RotatePackedQK(data, col, cosine, sine);
        dst = col < qWidth ? (uint4 *)q + size_t(token) * qWidth + col
                           : (uint4 *)k + size_t(token) * kWidth + col - qWidth;
    } else {
        ScalePackedV(data, scale);
        dst = (uint4 *)v + size_t(token) * vWidth + col - qWidth - kWidth;
    }
    *dst = data;
}

struct RopeInvFreq32 { float v[32]; };

// One 192-thread (8-head) CTA per token: computes sin/cos once with precomputed invFreq,
// keeps rotary angles in registers, and streams coalesced 128-bit Q/K/V vectors.
__global__ void __launch_bounds__(192, 8) RopePackedPrefill(
        BF16 *__restrict__ q, BF16 *__restrict__ k, BF16 *__restrict__ v,
        const float *__restrict__ positions, int heads, int kvHeads,
        RopeInvFreq32 invFreq, BF16 scale, const BF16 *__restrict__ packed) {
    __shared__ __align__(16) BF16 cosine[32], sine[32];
    const int token = blockIdx.x, t = threadIdx.x;
    if (t < 32) {
        float s, c;
        sincosf(positions[token] * invFreq.v[t], &s, &c);
        cosine[t] = __float2bfloat16_rn(c);
        sine[t] = __float2bfloat16_rn(s);
    }
    __syncthreads();

    const int inHead = t % 24;
    const bool rotary = inHead < 8;
    uint4 cv{}, sv{};
    unsigned active = 0;
    if (rotary) {
        cv = ((const uint4 *)cosine)[inHead & 3];
        sv = ((const uint4 *)sine)[inHead & 3];
        active = 0xffu << ((t & 31) / 8 * 8);
    }
    auto rotate = [&](uint4 &data) {
        if (rotary) {
            uint4 other = make_uint4(
                __shfl_xor_sync(active, data.x, 4, 8),
                __shfl_xor_sync(active, data.y, 4, 8),
                __shfl_xor_sync(active, data.z, 4, 8),
                __shfl_xor_sync(active, data.w, 4, 8));
            auto *a = reinterpret_cast<__nv_bfloat162 *>(&data);
            const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&other);
            const auto *c = reinterpret_cast<const __nv_bfloat162 *>(&cv);
            const auto *s = reinterpret_cast<const __nv_bfloat162 *>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto x = __hmul2_rn(a[j], c[j]), y = __hmul2_rn(b[j], s[j]);
                a[j] = inHead < 4 ? __hsub2_rn(x, y) : __hadd2_rn(x, y);
            }
        }
    };

    const int qWidth = heads * 24, kWidth = kvHeads * 24, vWidth = kvHeads * 16;
    const int width = qWidth + kWidth + vWidth;
    const uint4 *src = (const uint4 *)packed + size_t(token) * width;
    uint4 *dstQ = (uint4 *)q + size_t(token) * qWidth;
    uint4 *dstK = (uint4 *)k + size_t(token) * kWidth;
    uint4 *dstV = (uint4 *)v + size_t(token) * vWidth;

    if (qWidth == 1536) {
        #pragma unroll
        for (int g = 0; g < 8; g += 4) {
            uint4 d0 = __ldcs(src + g * 192 + t);
            uint4 d1 = __ldcs(src + (g + 1) * 192 + t);
            uint4 d2 = __ldcs(src + (g + 2) * 192 + t);
            uint4 d3 = __ldcs(src + (g + 3) * 192 + t);
            rotate(d0); __stcs(dstQ + g * 192 + t, d0);
            rotate(d1); __stcs(dstQ + (g + 1) * 192 + t, d1);
            rotate(d2); __stcs(dstQ + (g + 2) * 192 + t, d2);
            rotate(d3); __stcs(dstQ + (g + 3) * 192 + t, d3);
        }
    } else {
        for (int base = 0; base < qWidth; base += 192) {
            const int col = base + t;
            if (col < qWidth) {
                uint4 data = __ldcs(src + col);
                rotate(data);
                __stcs(dstQ + col, data);
            }
        }
    }
    if (kWidth + vWidth <= 192) {
        if (t < kWidth) {
            uint4 data = __ldcs(src + qWidth + t);
            rotate(data);
            __stcs(dstK + t, data);
        } else if (t < kWidth + vWidth) {
            uint4 data = __ldcs(src + qWidth + t);
            ScalePackedV(data, scale);
            __stcs(dstV + t - kWidth, data);
        }
    } else {
        for (int base = 0; base < kWidth; base += 192) {
            const int col = base + t;
            if (col < kWidth) {
                uint4 data = src[qWidth + col];
                rotate(data);
                dstK[col] = data;
            }
        }
        for (int col = t; col < vWidth; col += 192) {
            uint4 data = src[qWidth + kWidth + col];
            ScalePackedV(data, scale);
            dstV[col] = data;
        }
    }
}

struct SwaBatchDesc {
    int batchSize, window, ringCache;
    int qOffsets[33];
    int kvOffsets[33];
    int localPast[32];
    int globalPast[32];
    uint8_t *cacheKey[32];
    uint8_t *cacheValue[32];
};

// Stage up to (window - 1) retained FP8 KV rows per request straight into the
// rank-wide BF16 attention staging buffer without bouncing through workspace.
__global__ void __launch_bounds__(192, 4) LoadSwaPrefixBatch(
        SwaBatchDesc desc, BF16 *__restrict__ stagedKey, BF16 *__restrict__ stagedValue) {
    const int b = blockIdx.y, r = blockIdx.x, t = threadIdx.x;
    const int past = desc.localPast[b];
    if (r >= past) return;
    const int srcRow = desc.ringCache ? ((desc.globalPast[b] - past + r) & (desc.window - 1)) : r;
    const int dstRow = desc.kvOffsets[b] + r;
    {
        uint2 packed = ((const uint2 *)desc.cacheKey[b])[size_t(srcRow) * 192 + t];
        ((uint4 *)stagedKey)[size_t(dstRow) * 192 + t] = make_uint4(
            FastllmNaiveKVRow::ConvertPair(packed.x), FastllmNaiveKVRow::ConvertPair(packed.x >> 16),
            FastllmNaiveKVRow::ConvertPair(packed.y), FastllmNaiveKVRow::ConvertPair(packed.y >> 16));
    }
    if (t < 128) {
        uint2 packed = ((const uint2 *)desc.cacheValue[b])[size_t(srcRow) * 128 + t];
        ((uint4 *)stagedValue)[size_t(dstRow) * 128 + t] = make_uint4(
            FastllmNaiveKVRow::ConvertPair(packed.x), FastllmNaiveKVRow::ConvertPair(packed.x >> 16),
            FastllmNaiveKVRow::ConvertPair(packed.y), FastllmNaiveKVRow::ConvertPair(packed.y >> 16));
    }
}

// Single-CTA-per-token fused SWA prefill prepare (heads=64, kvHeads=8, headDim=192, valueDim=128):
// streams packed QKV once, writes rotated Q, writes FP8-rounded BF16 K/V directly into
// stagedKey/stagedValue, and persists only the final <= (window - 1) FP8 rows to each request cache.
__global__ void __launch_bounds__(192, 8) RopePackedSwaBatch(
        BF16 *__restrict__ q, BF16 *__restrict__ stagedKey, BF16 *__restrict__ stagedValue,
        const float *__restrict__ positions, RopeInvFreq32 invFreq, BF16 scale,
        const BF16 *__restrict__ packed, SwaBatchDesc desc) {
    __shared__ __align__(16) BF16 cosine[32], sine[32];
    const int token = blockIdx.x, t = threadIdx.x;
    if (t < 32) {
        float s, c;
        sincosf(positions[token] * invFreq.v[t], &s, &c);
        cosine[t] = __float2bfloat16_rn(c);
        sine[t] = __float2bfloat16_rn(s);
    }
    __syncthreads();

    const int inHead = t % 24;
    const bool rotary = inHead < 8;
    uint4 cv{}, sv{};
    unsigned active = 0;
    if (rotary) {
        cv = ((const uint4 *)cosine)[inHead & 3];
        sv = ((const uint4 *)sine)[inHead & 3];
        active = 0xffu << ((t & 31) / 8 * 8);
    }
    auto rotate = [&](uint4 &data) {
        if (rotary) {
            uint4 other = make_uint4(
                __shfl_xor_sync(active, data.x, 4, 8),
                __shfl_xor_sync(active, data.y, 4, 8),
                __shfl_xor_sync(active, data.z, 4, 8),
                __shfl_xor_sync(active, data.w, 4, 8));
            auto *a = reinterpret_cast<__nv_bfloat162 *>(&data);
            const auto *b = reinterpret_cast<const __nv_bfloat162 *>(&other);
            const auto *c = reinterpret_cast<const __nv_bfloat162 *>(&cv);
            const auto *s = reinterpret_cast<const __nv_bfloat162 *>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto x = __hmul2_rn(a[j], c[j]), y = __hmul2_rn(b[j], s[j]);
                a[j] = inHead < 4 ? __hsub2_rn(x, y) : __hadd2_rn(x, y);
            }
        }
    };

    constexpr int qWidth = 64 * 24, kWidth = 8 * 24, vWidth = 8 * 16;
    constexpr int width = qWidth + kWidth + vWidth;
    const uint4 *src = (const uint4 *)packed + size_t(token) * width;
    uint4 *dstQ = (uint4 *)q + size_t(token) * qWidth;

    #pragma unroll
    for (int g = 0; g < 8; g += 4) {
        uint4 d0 = __ldcs(src + g * 192 + t);
        uint4 d1 = __ldcs(src + (g + 1) * 192 + t);
        uint4 d2 = __ldcs(src + (g + 2) * 192 + t);
        uint4 d3 = __ldcs(src + (g + 3) * 192 + t);
        rotate(d0); __stcs(dstQ + g * 192 + t, d0);
        rotate(d1); __stcs(dstQ + (g + 1) * 192 + t, d1);
        rotate(d2); __stcs(dstQ + (g + 2) * 192 + t, d2);
        rotate(d3); __stcs(dstQ + (g + 3) * 192 + t, d3);
    }

    int b = 0;
    while (b + 1 < desc.batchSize && desc.qOffsets[b + 1] <= token) ++b;
    const int localTok = token - desc.qOffsets[b];
    const int seqLen = desc.qOffsets[b + 1] - desc.qOffsets[b];
    const int past = desc.localPast[b];
    const int dstKvRow = desc.kvOffsets[b] + past + localTok;
    const int saveCount = min(seqLen, desc.window - 1);
    const int saveStart = seqLen - saveCount;
    const bool saveToCache = localTok >= saveStart;
    int cacheRow = 0;
    if (saveToCache) {
        cacheRow = desc.ringCache
            ? ((desc.globalPast[b] + localTok) & (desc.window - 1))
            : ((seqLen >= desc.window - 1) ? (localTok - saveStart) : (past + localTok));
    }

    {
        uint4 data = __ldcs(src + qWidth + t);
        rotate(data);
        unsigned short pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __nv_cvt_bfloat16raw2_to_fp8x2(reinterpret_cast<__nv_bfloat162 *>(&data)[j],
                __NV_SATFINITE, __NV_E4M3);
        uint4 rounded = make_uint4(
            FastllmNaiveKVRow::ConvertPair(pairs[0]), FastllmNaiveKVRow::ConvertPair(pairs[1]),
            FastllmNaiveKVRow::ConvertPair(pairs[2]), FastllmNaiveKVRow::ConvertPair(pairs[3]));
        __stcs((uint4 *)stagedKey + size_t(dstKvRow) * kWidth + t, rounded);
        if (saveToCache) {
            ((uint2 *)desc.cacheKey[b])[size_t(cacheRow) * kWidth + t] = make_uint2(
                unsigned(pairs[0]) | (unsigned(pairs[1]) << 16),
                unsigned(pairs[2]) | (unsigned(pairs[3]) << 16));
        }
    }
    if (t < vWidth) {
        uint4 data = __ldcs(src + qWidth + kWidth + t);
        ScalePackedV(data, scale);
        unsigned short pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __nv_cvt_bfloat16raw2_to_fp8x2(reinterpret_cast<__nv_bfloat162 *>(&data)[j],
                __NV_SATFINITE, __NV_E4M3);
        uint4 rounded = make_uint4(
            FastllmNaiveKVRow::ConvertPair(pairs[0]), FastllmNaiveKVRow::ConvertPair(pairs[1]),
            FastllmNaiveKVRow::ConvertPair(pairs[2]), FastllmNaiveKVRow::ConvertPair(pairs[3]));
        __stcs((uint4 *)stagedValue + size_t(dstKvRow) * vWidth + t, rounded);
        if (saveToCache) {
            ((uint2 *)desc.cacheValue[b])[size_t(cacheRow) * vWidth + t] = make_uint2(
                unsigned(pairs[0]) | (unsigned(pairs[1]) << 16),
                unsigned(pairs[2]) | (unsigned(pairs[3]) << 16));
        }
    }
}

struct SwaPrefixSaveBatch {
    FastllmNaiveSwaPrefixSave items[32];
};

__global__ void __launch_bounds__(192, 4) SaveSwaPrefixSnapshots(
        SwaPrefixSaveBatch batch, const BF16 *__restrict__ stagedKey, const BF16 *__restrict__ stagedValue) {
    const auto &s = batch.items[blockIdx.y];
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= s.rows) return;
    const int srcRow = s.srcRow + r;
    {
        uint4 data = ((const uint4 *)stagedKey)[size_t(srcRow) * 192 + t];
        unsigned short pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __nv_cvt_bfloat16raw2_to_fp8x2(reinterpret_cast<__nv_bfloat162 *>(&data)[j],
                __NV_SATFINITE, __NV_E4M3);
        ((uint2 *)s.dstKey)[size_t(r) * 192 + t] = make_uint2(
            unsigned(pairs[0]) | (unsigned(pairs[1]) << 16),
            unsigned(pairs[2]) | (unsigned(pairs[3]) << 16));
    }
    if (t < 128) {
        uint4 data = ((const uint4 *)stagedValue)[size_t(srcRow) * 128 + t];
        unsigned short pairs[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pairs[j] = __nv_cvt_bfloat16raw2_to_fp8x2(reinterpret_cast<__nv_bfloat162 *>(&data)[j],
                __NV_SATFINITE, __NV_E4M3);
        ((uint2 *)s.dstValue)[size_t(r) * 128 + t] = make_uint2(
            unsigned(pairs[0]) | (unsigned(pairs[1]) << 16),
            unsigned(pairs[2]) | (unsigned(pairs[3]) << 16));
    }
}
#endif

struct RopeCacheRow {
    BF16 *q, *key, *value;
    const BF16 *k, *v, *indexKey, *qkv;
    const float *positions;
    const int *length;
    int keyRows, valueRows, cachePast;
    const void *const *cache = nullptr;
    const int *keyPages = nullptr, *valuePages = nullptr;
    int pageLen = 0;
    bool fp8 = false, scaledIndexer = false;
    void *indexCache = nullptr;
    bool separateIndex = false;
    int indexPageLen = 0, indexContextRank = 0;
    bool fp4 = false, indexFp8 = false;
    bool ringVerify = false;
    int verifyOffset = 0;
};
constexpr int kRopeArgumentBytes = CUDART_VERSION >= 12010 ? 32764 : 4096;
constexpr int kRopeCacheBatch = std::min(192, (kRopeArgumentBytes - 128) / int(sizeof(RopeCacheRow)));
struct RopeCacheBatch { RopeCacheRow rows[kRopeCacheBatch]; };
#if CUDART_VERSION >= 12010
constexpr int kPackedPagedRopeLimit = 1024;
struct PackedPagedRopeBatch {
    BF16 *q;
    const BF16 *qkv, *indexKey;
    const float *positions;
    const int *length;
    int qStride, qkvStride, indexStride;
    int keyRows, valueRows, pageLen, indexPageLen, indexContextRank;
    bool fp8, scaledIndexer, separateIndex, fp4, indexFp8;
    const void *const *caches[kPackedPagedRopeLimit];
};
__device__ __forceinline__ RopeCacheRow RopeRequestRow(const PackedPagedRopeBatch &batch, int i) {
    RopeCacheRow r{};
    r.q = batch.q + size_t(i) * batch.qStride;
    r.qkv = batch.qkv + size_t(i) * batch.qkvStride;
    r.indexKey = batch.indexKey ? batch.indexKey + size_t(i) * batch.indexStride : nullptr;
    r.positions = batch.positions + i;
    r.length = batch.length + i;
    r.keyRows = batch.keyRows;
    r.valueRows = batch.valueRows;
    r.cache = batch.caches[i];
    r.pageLen = batch.pageLen;
    r.fp8 = batch.fp8;
    r.scaledIndexer = batch.scaledIndexer;
    r.separateIndex = batch.separateIndex;
    r.indexPageLen = batch.indexPageLen;
    r.indexContextRank = batch.indexContextRank;
    r.fp4 = batch.fp4;
    r.indexFp8 = batch.indexFp8;
    return r;
}
#endif
#include "naive-n05-rope-compact.cuh"
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#include "naive-n05-rope-request.cuh"
#endif

template <bool Packed>
__device__ void AppendRopeCacheRow(RopeCacheRow r, int token, int head,
        int heads, int kvHeads, int dim, int valueDim, int indexDim, int rotaryDim,
        float theta, BF16 valueScale, int window, bool ring) {
    BF16 *q = r.q;
    FastllmNaiveKVWriteRow key{r.cache ? (void *)r.cache[0] : r.key, r.fp8},
        value{r.cache ? (void *)r.cache[1] : r.value, r.fp8};
    const BF16 *k = r.k, *v = r.v, *indexKey = r.indexKey, *qkv = r.qkv;
    const float *positions = r.positions;
    const int *length = r.length;
    const int keyRows = r.keyRows, valueRows = r.valueRows, cachePast = r.cachePast;
    const int past = length ? (window ? min(*length - 1, window - 1) : *length - 1) : cachePast;
    const int row = r.ringVerify ? kSwaWindow + r.verifyOffset + token :
        ring ? ((*length - 1) & (kSwaWindow - 1)) : past + token;
    if (past < 0) {
        if (head < heads)
            for (int d = threadIdx.x; d < dim; d += blockDim.x)
                q[((size_t)token * heads + head) * dim + d] = __float2bfloat16(0.f);
        return;
    }
    if (row >= keyRows || row >= valueRows) return;
    const size_t base = (size_t)token * ((heads + kvHeads) * dim + kvHeads * valueDim);
    if (head < heads) {
        BF16 *dst = q + ((size_t)token * heads + head) * dim;
        const BF16 *src = Packed ? qkv + base + head * dim : dst;
        RopeHeadTo(src, dst, positions[token], rotaryDim, theta);
        if constexpr (Packed)
            for (int d = rotaryDim + threadIdx.x; d < dim; d += blockDim.x) dst[d] = src[d];
    } else if (head < heads + kvHeads || head == heads + 2 * kvHeads) {
        const bool index = head == heads + 2 * kvHeads;
        const int width = index ? indexDim : dim;
        const BF16 *src = index ? indexKey + (size_t)token * indexDim
            : (Packed ? qkv + base + head * dim
                      : k + ((size_t)token * kvHeads + head - heads) * dim);
        const int *pages = r.pageLen && r.cache ? (const int *)r.cache[2] : r.keyPages;
        int physical = pages ? pages[row / r.pageLen] * r.pageLen + row % r.pageLen : row;
        const int tail = r.scaledIndexer ? FastllmNaiveIndexerBytes / (r.indexFp8 ? 1 : 2) : indexDim;
        if (r.fp4 && !index) {
            __shared__ BF16 rotatedFP4[256];
            RopeHeadTo(src, rotatedFP4, positions[token], rotaryDim, theta);
            for (int d = rotaryDim + threadIdx.x; d < width; d += blockDim.x) rotatedFP4[d] = src[d];
            __syncthreads();
            const int columns = kvHeads * dim;
            auto *packedRow = (uint8_t *)key.data + (size_t)physical * (columns / 16 * 9);
            for (int block = threadIdx.x; block < dim / 16; block += blockDim.x)
                FastllmWriteFP4KVBlock(packedRow, rotatedFP4 + block * 16,
                    (head - heads) * dim + block * 16, columns);
            return;
        }
        auto dst = key + (size_t)physical * (kvHeads * dim + (r.separateIndex ? 0 : tail))
            + (index ? kvHeads * dim : (head - heads) * dim);
        if (index && r.separateIndex) {
            if (r.indexPageLen && r.indexPageLen != r.pageLen) {
                if (row % r.pageLen / r.indexPageLen != r.indexContextRank) return;
                physical = (physical / r.pageLen) * r.indexPageLen + row % r.indexPageLen;
            }
            dst = FastllmNaiveKVWriteRow{r.cache ? (void *)r.cache[r.pageLen ? 4 : 2] : r.indexCache, r.indexFp8} + (size_t)physical * tail;
        }
        if (index && r.scaledIndexer) {
            __shared__ BF16 rotated[128];
            RopeHeadTo(src, rotated, positions[token], rotaryDim, theta);
            for (int d = rotaryDim + threadIdx.x; d < width; d += blockDim.x) rotated[d] = src[d];
            __syncthreads();
            FastllmNaiveStoreIndexer(threadIdx.x < 128 ? (float)rotated[threadIdx.x] : 0.f, dst.data);
        } else {
            RopeHeadTo(src, dst, positions[token], rotaryDim, theta);
            for (int d = rotaryDim + threadIdx.x; d < width; d += blockDim.x) dst[d] = src[d];
        }
    } else {
        const int h = head - heads - kvHeads;
        const BF16 *src = Packed ? qkv + base + (heads + kvHeads) * dim + h * valueDim
                                : v + ((size_t)token * kvHeads + h) * valueDim;
        const int *pages = r.pageLen && r.cache ? (const int *)r.cache[3] : r.valuePages;
        int physical = pages ? pages[row / r.pageLen] * r.pageLen + row % r.pageLen : row;
        if (r.fp4) {
            __shared__ BF16 scaledFP4[256];
            for (int d = threadIdx.x; d < valueDim; d += blockDim.x)
                scaledFP4[d] = __float2bfloat16_rn((float)src[d] * (float)valueScale);
            __syncthreads();
            const int columns = kvHeads * valueDim;
            auto *packedRow = (uint8_t *)value.data + (size_t)physical * (columns / 16 * 9);
            for (int block = threadIdx.x; block < valueDim / 16; block += blockDim.x)
                FastllmWriteFP4KVBlock(packedRow, scaledFP4 + block * 16,
                    h * valueDim + block * 16, columns);
            return;
        }
        auto dst = value + ((size_t)physical * kvHeads + h) * valueDim;
        for (int d = threadIdx.x; d < valueDim; d += blockDim.x)
            dst[d] = __float2bfloat16_rn((float)src[d] * (float)valueScale);
    }
}

template <bool Packed>
__global__ void RopeAppendCache(RopeCacheRow row, int heads, int kvHeads, int dim,
        int valueDim, int indexDim, int rotaryDim, float theta, BF16 valueScale,
        int window, bool ring) {
    const int totalHeads = heads + 2 * kvHeads + (indexDim != 0);
    AppendRopeCacheRow<Packed>(row, blockIdx.x / totalHeads, blockIdx.x % totalHeads,
        heads, kvHeads, dim, valueDim, indexDim, rotaryDim, theta, valueScale, window, ring);
}

#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
template <bool Packed>
__global__ void BatchRopeAppendCache(RopeCacheBatch batch, int heads, int kvHeads, int dim,
        int valueDim, int indexDim, int rotaryDim, float theta, BF16 valueScale,
        int window, bool ring) {
    AppendRopeCacheRow<Packed>(batch.rows[blockIdx.y], 0, blockIdx.x, heads, kvHeads,
        dim, valueDim, indexDim, rotaryDim, theta, valueScale, window, ring);
}

#if CUDART_VERSION >= 12010
template <bool Packed>
__global__ void VerifyRopeAppendCache(const __grid_constant__ VerifyRopeBatch batch,
        int heads, int kvHeads, int dim, int valueDim, int rotaryDim, float theta,
        BF16 valueScale) {
    AppendRopeCacheRow<Packed>(VerifyRopeRow(batch, blockIdx.y, heads, kvHeads, dim, valueDim),
        0, blockIdx.x, heads, kvHeads, dim, valueDim, 0, rotaryDim, theta,
        valueScale, kSwaWindow, false);
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
__device__ __forceinline__ uint2 PackCache8(uint4 value) {
    auto *pairs = reinterpret_cast<const __nv_bfloat162 *>(&value);
    uint2 bytes;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        reinterpret_cast<unsigned short *>(&bytes)[i] =
            __nv_cvt_float2_to_fp8x2(__bfloat1622float2(pairs[i]), __NV_SATFINITE, __NV_E4M3);
    return bytes;
}
// Graph bindings and live lengths may change at replay. Inactive rows clear
// only Q. Candidate cache slots are separate from the committed sliding ring.
__global__ void VerifyPackedSwaRope(const __grid_constant__ VerifyRopeBatch batch,
        int heads, int kvHeads, float theta, BF16 scale) {
    const int token = blockIdx.x;
    const int qWidth = heads * 24, kWidth = kvHeads * 24, vWidth = kvHeads * 16;
    const int width = qWidth + kWidth + vWidth, col = blockIdx.y * blockDim.x + threadIdx.x;
    const auto &geometry = batch.geometry;
    auto *q = (uint4 *)geometry.q + size_t(token) * qWidth;
    if (geometry.length[token] <= 0) {
        if (col < qWidth) q[col] = make_uint4(0, 0, 0, 0);
        return;
    }
    __shared__ __align__(16) BF16 cosine[32], sine[32];
    LoadPackedRopeAngles(geometry.positions, theta, cosine, sine);
    if (col >= width) return;
    uint4 data = ((const uint4 *)geometry.qkv)[size_t(token) * width + col];
    if (col < qWidth + kWidth) {
        RotatePackedQK(data, col, cosine, sine);
        if (col < qWidth) {
            q[col] = data;
            return;
        }
    } else {
        ScalePackedV(data, scale);
    }
    const auto binding = batch.rows[token];
    const bool value = col >= qWidth + kWidth;
    const size_t dst = size_t(kSwaWindow + binding.offset) * (value ? vWidth : kWidth)
        + col - qWidth - (value ? kWidth : 0);
    void *dstBase = binding.cache ? (void *)binding.cache[value ? 1 : 0] : (value ? binding.value : binding.key);
    if (geometry.fp8 && (reinterpret_cast<uintptr_t>(dstBase) & 7) == 0) {
        reinterpret_cast<uint2 *>(dstBase)[dst] = PackCache8(data);
    } else if (!geometry.fp8 && (reinterpret_cast<uintptr_t>(dstBase) & 15) == 0) {
        reinterpret_cast<uint4 *>(dstBase)[dst] = data;
    } else {
        FastllmNaiveKVWriteRow cache{dstBase, geometry.fp8};
        const auto *elements = reinterpret_cast<const BF16 *>(&data);
        #pragma unroll
        for (int i = 0; i < 8; ++i) cache[dst * 8 + i] = elements[i];
    }
}
template<int Owners> struct SwaVerifyBindings {
    const void *const *owner[Owners];
    uint8_t offsets[Owners + 1];
};
struct SwaVerifyGroups {
    struct { const void *const *cache; uint8_t firstRow, firstQuery, count, ownerRows; } tiles[128];
};
__device__ __forceinline__ uint4 ExpandCache8(uint2 b) {
    return make_uint4(FastllmNaiveKVRow::ConvertPair(b.x), FastllmNaiveKVRow::ConvertPair(b.x >> 16),
                      FastllmNaiveKVRow::ConvertPair(b.y), FastllmNaiveKVRow::ConvertPair(b.y >> 16));
}
template<bool Fp8KV, bool Expand16 = false, class Element, class Cache>
__device__ __forceinline__ void StageSwaHistory(Element *dst, const Cache *src, bool valid) {
    if constexpr (Expand16) {
        const uint4 bytes = valid ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4 *>(dst) = ExpandCache8(make_uint2(bytes.x, bytes.y));
        *reinterpret_cast<uint4 *>(dst + 8) = ExpandCache8(make_uint2(bytes.z, bytes.w));
    } else if constexpr (Fp8KV && sizeof(Element) != 1)
        *reinterpret_cast<uint4 *>(dst) = valid ? FastllmNaiveKVRow(src, true).Load8() : make_uint4(0, 0, 0, 0);
    else naive_dsa_decode::Copy<true>(dst, src, valid);
}

// Masked candidates keep their reserved cache slot. Only its owner may
// publish a live candidate, while all overlapping windows need its value.
template<bool Fp8KV, class Element, class Cache>
__device__ __forceinline__ void StageSwaCandidate(Element *tile, Cache *cache, uint4 value, bool live, bool publish) {
    if constexpr (Fp8KV) {
        const uint2 bytes = live ? PackCache8(value) : *reinterpret_cast<const uint2 *>(cache);
        if (publish && live) *reinterpret_cast<uint2 *>(cache) = bytes;
        if constexpr (sizeof(Element) == 1) *reinterpret_cast<uint2 *>(tile) = bytes;
        else *reinterpret_cast<uint4 *>(tile) = ExpandCache8(bytes);
    } else {
        if (!live) value = *reinterpret_cast<const uint4 *>(cache);
        else if (publish) *reinterpret_cast<uint4 *>(cache) = value;
        *reinterpret_cast<uint4 *>(tile) = value;
    }
}

// A CTA owns eight query heads of one candidate. Read earlier candidates
// directly from QKV so KV publication never requires an inter-CTA barrier.
template <bool Fp8KV, int Teams = 1, bool Block32 = false>
__device__ __forceinline__ void PackedSwaVerifyRow(const BF16 *qkv, const float *positions,
        const int *live, const void *const *binding, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out, int row, int firstRow) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_prefill_mma;
    constexpr int heads = 64, kvHeads = 8, width = (heads + kvHeads) * 192 + kvHeads * 128;
    const int kh = blockIdx.y, head = kh * 8;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int col = head * 128 + t * 8;
    qkv += size_t(firstRow) * width;
    positions += firstRow;
    live += firstRow;
    BF16 *result = out + size_t(firstRow + row) * heads * 128;
    constexpr bool compact = Fp8KV && __CUDA_ARCH__ == 900;
    constexpr bool compactWindow = compact && !Block32;
    // Live lengths, positions and committed KV precede the QKV projection.
    // O can initialize its TMA descriptors while this CTA stages history.
#if __CUDA_ARCH__ >= 900
    // Let QKV finish before admitting O on the single-row-per-block FP8 path.
    if constexpr (!compactWindow) cudaTriggerProgrammaticLaunchCompletion();
#endif
    const int length = live[row];
    if (length <= 0) {
#if __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
        if constexpr (compactWindow) cudaTriggerProgrammaticLaunchCompletion();
#endif
        if (t < 128) {
            *reinterpret_cast<uint4 *>(result + col) = make_uint4(0, 0, 0, 0);
            if constexpr (Block32) StoreSwaBlock32<Fp8KV>(packed, firstRow + row, col, make_uint4(0, 0, 0, 0));
            else fastllm_mxfp8::StoreZero8(packed, firstRow + row, col);
        }
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    using Storage = SwaQueryStorage<1, compact>;
    auto &s = *reinterpret_cast<Storage *>(memory);
    auto *valueTile = s.Values();
    constexpr int elements = 16 / sizeof(typename Storage::Element);
    constexpr int keyVectors = 192 / elements, valueVectors = 128 / elements;
    __shared__ __align__(16) BF16 cosine[8][32], sine[8][32];
    if (warp <= row) {
        const float angle = positions[warp] * powf(theta, -2.f * lane / 64.f);
        cosine[warp][lane] = __float2bfloat16_rn(cosf(angle));
        sine[warp][lane] = __float2bfloat16_rn(sinf(angle));
    }
    const int keys = min(128, length), first = length - keys;
    const int firstCandidate = max(0, row + 1 - keys), history = max(0, keys - row - 1);
    using Cache = std::conditional_t<Fp8KV, __nv_fp8_e4m3, BF16>;
    auto *key = (Cache *)binding[0];
    auto *value = (Cache *)binding[1];
    for (int i = t; i < 128 * keyVectors; i += 256 * Teams) {
        const int slot = i / keyVectors, d = i % keyVectors * elements;
        const Cache *src = key + (((first + slot) & 127) * kvHeads + kh) * 192 + d;
        StageSwaHistory<Fp8KV>(&s.tile.k[slot][d], src, slot < history);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    // K and V have independent shared tiles. Start both copies before scoring;
    // only K must be resident for the QK MMA.
    for (int i = t; i < 128 * valueVectors; i += 256 * Teams) {
        const int slot = i / valueVectors, d = i % valueVectors * elements;
        const Cache *src = value + (((first + slot) & 127) * kvHeads + kh) * 128 + d;
        StageSwaHistory<Fp8KV>(&valueTile[slot][d], src, slot < history);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
    if constexpr (!compactWindow) {
        if (t < 128) s.selected[t] = t < keys ? t : -1;
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    // The candidate vectors, and the borrowed QKV/O activation arena, are shared
    // with the preceding projection. History loads above are independent.
    cudaGridDependencySynchronize();
    if constexpr (compactWindow) cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (warp < 8 && lane < 24) {
        uint4 q = reinterpret_cast<const uint4 *>(qkv + size_t(row) * width + (head + warp) * 192)[lane];
        RotatePackedQK(q, lane, cosine[row], sine[row]);
        *reinterpret_cast<uint4 *>(&s.q[0][warp][lane * 8]) = q;
        if (warp >= firstCandidate && warp <= row) {
            uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
            RotatePackedQK(k, lane, cosine[warp], sine[warp]);
            StageSwaCandidate<Fp8KV>(&s.tile.k[history + warp - firstCandidate][lane * 8],
                key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, k,
                __CUDA_ARCH__ != 900 || warp == row || live[warp] > 0, warp == row);
        }
    }
    __syncthreads();
#if __CUDA_ARCH__ == 1200
    naive_attention_small::SwaScores(s.q[0], s.tile.k, s.prob[0], sink, head, keys, warp, lane);
#else
    const int offsets[] = {0}, lengths[] = {keys};
    SwaQueryScores<Teams, compactWindow>(s, offsets, lengths, 1, sink, head, warp % 8, lane);
#endif
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (warp >= firstCandidate && warp <= row && lane < 16) {
        uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width +
            (heads + kvHeads) * 192 + kh * 128)[lane];
        ScalePackedV(v, scale);
        StageSwaCandidate<Fp8KV>(&valueTile[history + warp - firstCandidate][lane * 8],
            value + ((128 + warp) * kvHeads + kh) * 128 + lane * 8, v,
            __CUDA_ARCH__ != 900 || warp == row || live[warp] > 0, warp == row);
    }
    __syncthreads();
    // Q is dead after the score MMA. Reuse its shared tile to emit BF16 and E4M3 together.
    auto *tile = reinterpret_cast<BF16 *>(&s.q);
#if __CUDA_ARCH__ == 1200
    naive_attention_small::SwaValues(valueTile, s.prob[0], tile, keys, warp, lane);
#else
    SwaQueryValues<false, Teams>(s, offsets, tile, 0, 1, 8, 0, warp % 8, lane, nullptr, {}, valueTile);
#endif
    __syncthreads();
    if (t < 128) {
        const auto v = reinterpret_cast<const uint4 *>(tile)[t];
        *reinterpret_cast<uint4 *>(result + col) = v;
        if constexpr (Block32) StoreSwaBlock32<Fp8KV>(packed, firstRow + row, col, v);
        else fastllm_mxfp8::Store8(packed, firstRow + row, col, v);
    }
#endif
}
template <bool Fp8KV, class Bindings>
__global__ __launch_bounds__(256) void PackedSwaVerify(const BF16 *qkv, const float *positions,
        const int *live, Bindings bindings, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out) {
    const int first = bindings.offsets[blockIdx.z];
    if (first + blockIdx.x < bindings.offsets[blockIdx.z + 1])
        PackedSwaVerifyRow<Fp8KV>(qkv, positions, live, bindings.owner[blockIdx.z], sink, theta, scale, packed, out, blockIdx.x, first);
}

// Four adjacent verification windows share their committed KV. Compute each
// candidate directly from its packed QKV until all CTAs have published the new slots.
template<int Group, int Teams, class Bindings, bool Fp8KV = false>
__global__ __launch_bounds__(256 * Teams) void PackedSwaVerifyFour(const BF16 *qkv, const float *positions,
        const int *live, Bindings bindings, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    using namespace naive_prefill_mma;
    constexpr int group = Group, span = 128 + group - 1, heads = 64, kvHeads = 8, width = 14848;
    const auto tile = bindings.tiles[blockIdx.x];
    const int firstRow = tile.firstRow, firstQuery = tile.firstQuery, count = tile.count, ownerRows = tile.ownerRows;
    const int t = threadIdx.x, w = (t / 32) % 8, l = t % 32, kh = blockIdx.y, head = kh * 8;
    const int *length = live + firstRow;
    int prefix = -1, end = 0, lengths[group], offsets[group];
    bool common = true;
#pragma unroll
    for (int r = 0; r < count; ++r) {
        const int n = length[firstQuery + r];
        lengths[r] = min(128, max(0, n));
        if (n <= 0) continue;
        const int past = n - firstQuery - r - 1;
        common &= past >= 0 && (prefix < 0 || past == prefix);
        prefix = past;
        end = max(end, n);
    }
    if (!common) {
        for (int r = 0; r < count; ++r) {
            PackedSwaVerifyRow<Fp8KV, Teams, true>(qkv, positions, live, tile.cache, sink, theta, scale, packed, out,
                                      firstQuery + r, firstRow);
            __syncthreads();
        }
        return;
    }
    cudaTriggerProgrammaticLaunchCompletion();
    if (!end) {
        cudaGridDependencySynchronize();
        for (int i = t; i < count * 128; i += 256 * Teams) {
            const int row = firstRow + firstQuery + i / 128, col = head * 128 + i % 128 * 8;
            *reinterpret_cast<uint4 *>(out + size_t(row) * 8192 + col) = make_uint4(0, 0, 0, 0);
            StoreSwaBlock32<Fp8KV>(packed, row, col, make_uint4(0, 0, 0, 0));
        }
        return;
    }
    const int first = max(0, prefix + firstQuery + 1 - 128);
#pragma unroll
    for (int r = 0; r < count; ++r)
        offsets[r] = max(0, prefix + firstQuery + r + 1 - 128) - first;
    extern __shared__ __align__(16) unsigned char memory[];
    // Full-window blocks reuse each K/V tile across eight queries. Convert a
    // 16-byte cache vector once and share its BF16 values among the queries.
    constexpr bool expand = Fp8KV && group == 8;
    using Storage = SwaQueryStorage<group, Fp8KV && !expand>;
    auto &s = *reinterpret_cast<Storage *>(memory);
    auto *values = s.Values();
    constexpr int elements = Fp8KV ? 16 : 8;
    constexpr int keyVectors = 192 / elements, valueVectors = 128 / elements;
    using Cache = std::conditional_t<Fp8KV, __nv_fp8_e4m3, BF16>;
    auto *key = (Cache *)tile.cache[0];
    auto *value = (Cache *)tile.cache[1];
    const BF16 *raw = qkv + size_t(firstRow) * width;
    __shared__ BF16 cosine[8][32], sine[8][32];
    if (t < 256 && w < ownerRows) {
        const float angle = positions[firstRow + w] * powf(theta, -2.f * l / 64.f);
        cosine[w][l] = __float2bfloat16_rn(cosf(angle));
        sine[w][l] = __float2bfloat16_rn(sinf(angle));
    }
    if (t < span) s.selected[t] = first + t < end ? t : -1;
    for (int i = t; i < span * keyVectors; i += 256 * Teams) {
        const int pos = first + i / keyVectors, d = i % keyVectors * elements;
        if (Teams != 1 || pos < prefix || pos >= end)
            StageSwaHistory<Fp8KV, expand>(&s.tile.k[i / keyVectors][d], key + (((pos & 127) * kvHeads + kh) * 192 + d), pos < prefix);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = t; i < span * valueVectors; i += 256 * Teams) {
        const int pos = first + i / valueVectors, d = i % valueVectors * elements;
        if (Teams != 1 || pos < prefix || pos >= end)
            StageSwaHistory<Fp8KV, expand>(&values[i / valueVectors][d], value + (((pos & 127) * kvHeads + kh) * 128 + d), pos < prefix);
    }
    if constexpr (Teams == 1) asm volatile("cp.async.commit_group;" ::: "memory");
    else asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    cudaGridDependencySynchronize();
    if (l < 24) {
        for (int r = t / 256; r < count; r += Teams) {
            const int row = firstQuery + r;
            auto q = reinterpret_cast<const uint4 *>(raw + size_t(row) * width + (head + w) * 192)[l];
            RotatePackedQK(q, l, cosine[row], sine[row]);
            *reinterpret_cast<uint4 *>(&s.q[r][w][l * 8]) = q;
        }
    }
    const int pos = prefix + w, at = pos - first;
    if (t < 256 && w < ownerRows && at >= 0 && pos < end) {
        const int slot = (128 + w) * kvHeads + kh;
        if (l < 24) {
            auto *dst = key + slot * 192 + l * 8;
            uint4 k{};
            if (length[w] > 0) {
                k = reinterpret_cast<const uint4 *>(raw + size_t(w) * width + (heads + kh) * 192)[l];
                RotatePackedQK(k, l, cosine[w], sine[w]);
            }
            StageSwaCandidate<Fp8KV>(&s.tile.k[at][l * 8], dst, k, length[w] > 0,
                                     w >= firstQuery && w < firstQuery + group);
        }
        if (l < 16) {
            auto *dst = value + slot * 128 + l * 8;
            uint4 v{};
            if (length[w] > 0) {
                v = reinterpret_cast<const uint4 *>(raw + size_t(w) * width + (heads + kvHeads) * 192 + kh * 128)[l];
                ScalePackedV(v, scale);
            }
            StageSwaCandidate<Fp8KV>(&values[at][l * 8], dst, v, length[w] > 0,
                                     w >= firstQuery && w < firstQuery + group);
        }
    }
    // The single-team grid decodes candidate slots directly from QKV while the
    // disjoint committed KV slots are still being copied into shared memory.
    if constexpr (Teams == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    SwaQueryScores<Teams>(s, offsets, lengths, count, sink, head, w, l);
    SwaQueryValues<true, Teams, true, Fp8KV>(s, offsets, out, firstRow + firstQuery, count, heads, head, w, l, lengths, packed, values);
#endif
}


// Candidate rows are consumed directly from QKV before other CTAs publish their KV.
// Round them through the cache format exactly as an ordinary store followed by a load.
template<bool FP8, class Storage>
__device__ __forceinline__ uint4 PublishSwaCandidate(uint4 elements, Storage *dst, bool publish) {
    if constexpr (FP8) {
        uint2 bytes;
        auto *pairs = reinterpret_cast<__nv_bfloat162_raw *>(&elements);
        auto *encoded = reinterpret_cast<unsigned short *>(&bytes);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            encoded[i] = __nv_cvt_bfloat16raw2_to_fp8x2(pairs[i], __NV_SATFINITE, __NV_E4M3);
        if (publish) *reinterpret_cast<uint2 *>(dst) = bytes;
        return make_uint4(FastllmNaiveKVRow::ConvertPair(bytes.x), FastllmNaiveKVRow::ConvertPair(bytes.x >> 16),
                          FastllmNaiveKVRow::ConvertPair(bytes.y), FastllmNaiveKVRow::ConvertPair(bytes.y >> 16));
    } else {
        if (publish) *reinterpret_cast<uint4 *>(dst) = elements;
        return elements;
    }
}
// Each vector is expanded by the same thread that issued its asynchronous load.
// The unused half of each 32-byte shared vector is its own conversion destination.
template<int Width, int Workers = 256, int Slots = 128, size_t Stride>
__device__ __forceinline__ void ExpandSwaHistory(BF16 (*tile)[Stride]) {
    for (int i = threadIdx.x; i < Slots * (Width / 16); i += Workers) {
        auto *v = reinterpret_cast<uint4 *>(&tile[i / (Width / 16)][i % (Width / 16) * 16]);
        const uint4 raw = v[0];
        v[0] = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                          FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
        v[1] = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.z), FastllmNaiveKVRow::ConvertPair(raw.z >> 16),
                          FastllmNaiveKVRow::ConvertPair(raw.w), FastllmNaiveKVRow::ConvertPair(raw.w >> 16));
    }
}
template<int Queries> constexpr size_t SwaValueOffset =
    (sizeof(naive_prefill_mma::SwaQueryStorage<Queries>) + 15) & ~size_t(15);
constexpr size_t SwaCompactBytes = SwaValueOffset<1> + 128 * 128;
constexpr size_t SwaPairBytes = SwaValueOffset<2> + 129 * 136 * sizeof(BF16);
constexpr size_t SwaWide8Bytes = sizeof(naive_prefill_mma::SwaFP8VerifyStorage<8>);
constexpr size_t SwaWide8CompactBytes = sizeof(naive_prefill_mma::SwaFP8VerifyCompactStorage);
enum class PackedSwaVariant { Regular, Compact, Paired, Wide8, Wide8Compact };
inline PackedSwaVariant PackedSwaPlan(bool fp8, int width, int kvHeads, int requests) {
    if (fp8 && width >= 5 && width <= 8 && kvHeads == 8 && requests * kvHeads > 296) return PackedSwaVariant::Wide8Compact;
    if (fp8 && width >= 5 && width <= 8 && kvHeads == 8 && requests * kvHeads >= 96) return PackedSwaVariant::Wide8;
    if (fp8 && width >= 2 && requests * kvHeads >= 64) return PackedSwaVariant::Paired;
    if (fp8 && width >= 6 && (kvHeads == 1 || requests == 1)) return PackedSwaVariant::Compact;
    return PackedSwaVariant::Regular;
}
// A CTA owns eight query heads of one candidate. Read earlier candidates
// directly from QKV so KV publication never requires an inter-CTA barrier.
template<bool FP8, bool Split = false, int KvHeads = 8> __global__ __launch_bounds__(Split ? 512 : 256) void BlackwellPackedSwaVerify(const BF16 *qkv, const float *positions,
        const int *live, const void *const *binding, int bindingStride, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out, const __grid_constant__ FastllmNaiveVerifyGroups groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_prefill_mma;
    constexpr int kvHeads = KvHeads, heads = 8 * KvHeads, width = (heads + kvHeads) * 192 + kvHeads * 128;
    const int row = blockIdx.x, kh = blockIdx.y, head = kh * 8;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    if (row >= groups.Size(blockIdx.z)) return;
    const int firstRow = groups.First(blockIdx.z);
    qkv += size_t(firstRow) * width;
    positions += firstRow;
    live += firstRow;
    binding += size_t(blockIdx.z) * bindingStride;
    const int col = head * 128 + t * 8;
    BF16 *result = out + size_t(firstRow + row) * heads * 128;
    // Live lengths, positions and committed KV precede the QKV projection.
    // O can initialize its TMA descriptors while this CTA stages history.
#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    const int length = live[row];
    if (length <= 0) {
#if __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
        if (t < 128) {
            *reinterpret_cast<uint4 *>(result + col) = make_uint4(0, 0, 0, 0);
            if (KvHeads != 1 || packed.values) fastllm_mxfp8::StoreZero8(packed, firstRow + row, col);
        }
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    auto &s = *reinterpret_cast<SwaQueryStorage<1> *>(memory);
    __shared__ __align__(16) BF16 cosine[8][32], sine[8][32];
    const auto prepareAngles = [&] {
        if (warp <= row) {
            const float angle = positions[warp] * powf(theta, -2.f * lane / 64.f);
            cosine[warp][lane] = __float2bfloat16_rn(cosf(angle));
            sine[warp][lane] = __float2bfloat16_rn(sinf(angle));
        }
    };
    if constexpr (!FP8) prepareAngles();
    const int keys = min(128, length), first = length - keys;
    const int firstCandidate = max(0, row + 1 - keys), history = max(0, keys - row - 1);
    using Storage = std::conditional_t<FP8, uint8_t, BF16>;
    auto *key = (Storage *)binding[0];
    auto *value = (Storage *)binding[1];
    constexpr int vector = FP8 ? 16 : 8;
    for (int i = t; i < 128 * (192 / vector); i += Split ? 512 : 256) {
        const int slot = i / (192 / vector), d = i % (192 / vector) * vector;
        const Storage *src = key + (((first + slot) & 127) * kvHeads + kh) * 192 + d;
        naive_dsa_decode::Copy<true>(&s.tile.k[slot][d], src, slot < history);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    auto *rawValue = memory + sizeof(s);
    auto *valueTile = Split ? s.tile.v : reinterpret_cast<BF16 (*)[136]>(rawValue);
    for (int i = Split ? t - 256 : t; i >= 0 && i < 128 * (128 / vector); i += 256) {
        const int slot = i / (128 / vector), d = i % (128 / vector) * vector;
        const Storage *src = value + (((first + slot) & 127) * kvHeads + kh) * 128 + d;
        naive_dsa_decode::Copy<true>(Split ? (void *)(rawValue + slot * 128 + d) : (void *)&valueTile[slot][d], src, slot < history);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr (FP8) prepareAngles();
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    if constexpr (FP8) ExpandSwaHistory<192, Split ? 512 : 256>(s.tile.k);
#if __CUDA_ARCH__ >= 900
    if constexpr (!FP8)
#endif
        if (t < 128) s.selected[t] = t < keys ? t : -1;
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    // The candidate vectors, and the borrowed QKV/O activation arena, are shared
    // with the preceding projection. History loads above are independent.
    cudaGridDependencySynchronize();
#endif
    if (warp < 8 && lane < 24) {
        uint4 q = reinterpret_cast<const uint4 *>(qkv + size_t(row) * width + (head + warp) * 192)[lane];
        RotatePackedQK(q, lane, cosine[row], sine[row]);
        *reinterpret_cast<uint4 *>(&s.q[0][warp][lane * 8]) = q;
        if (warp >= firstCandidate && warp <= row) {
            uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
            RotatePackedQK(k, lane, cosine[warp], sine[warp]);
            k = PublishSwaCandidate<FP8>(k, key + ((128 + row) * kvHeads + kh) * 192 + lane * 8, warp == row);
            *reinterpret_cast<uint4 *>(&s.tile.k[history + warp - firstCandidate][lane * 8]) = k;
        }
    }
    __syncthreads();
    const int offsets[] = {0}, lengths[] = {keys};
    if (!Split || t < 256)
        SwaWindowScores<FP8,Split>(s, offsets, lengths, 1, sink, head, warp, lane);
    if (!Split || t >= 256) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr (Split) {
            // All scores are in shared memory. The producer warps can recycle K
            // for V while the consumer warps normalize their respective heads.
            asm volatile("bar.sync 2, 512;" ::: "memory");
            for (int i = t - 256; i < 128 * 16; i += 256) {
                const int slot = i / 16;
                if (slot >= history && slot < keys) continue;
                const uint2 raw = reinterpret_cast<const uint2 *>(rawValue)[i];
                *reinterpret_cast<uint4 *>(&valueTile[slot][i % 16 * 8]) =
                    make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
            }
        } else {
            if constexpr (FP8) ExpandSwaHistory<128>(valueTile);
            __syncthreads();
        }
        const int r = Split ? warp - 8 : warp;
        if (r >= firstCandidate && r <= row && lane < 16) {
            uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(r) * width +
                (heads + kvHeads) * 192 + kh * 128)[lane];
            ScalePackedV(v, scale);
            v = PublishSwaCandidate<FP8>(v, value + ((128 + row) * kvHeads + kh) * 128 + lane * 8, r == row);
            *reinterpret_cast<uint4 *>(&valueTile[history + r - firstCandidate][lane * 8]) = v;
        }
    }
    __syncthreads();
    // Q is dead after the score MMA. Reuse its shared tile to emit BF16 and E4M3 together.
    auto *tile = reinterpret_cast<BF16 *>(&s.q);
    if (!Split || t < 256) SwaWindowValues<false,FP8>(s, offsets, tile, 0, 1, 8, 0, warp, lane, nullptr, {}, valueTile);
    __syncthreads();
    if (t < 128) {
        const auto v = reinterpret_cast<const uint4 *>(tile)[t];
        *reinterpret_cast<uint4 *>(result + col) = v;
        if (KvHeads != 1 || packed.values) fastllm_mxfp8::Store8(packed, firstRow + row, col, v);
    }
#endif
}
// Adjacent verification queries share committed ring slots. Unrelated or
// inactive replay lengths execute independently using the same shared tile.
template<int KvHeads> __global__ __launch_bounds__(256) void PackedSwaVerifyPairs(const BF16 *qkv, const float *positions,
        const int *live, const void *const *binding, int bindingStride, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out, const __grid_constant__ FastllmNaiveVerifyGroups groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace naive_prefill_mma;
    constexpr int kvHeads = KvHeads, heads = 8 * KvHeads, width = (heads + kvHeads) * 192 + kvHeads * 128;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int kh = blockIdx.y, head = kh * 8, pair = blockIdx.x * 2;
    const int widthRows = groups.Size(blockIdx.z);
    if (pair >= widthRows) return;
    const int end = min(pair + 2, widthRows), firstRow = groups.First(blockIdx.z);
    qkv += size_t(firstRow) * width;
    live += firstRow; positions += firstRow; binding += size_t(blockIdx.z) * bindingStride;
    cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ __align__(16) unsigned char memory[];
    auto &s = *reinterpret_cast<SwaQueryStorage<2> *>(memory);
    auto *valueTile = reinterpret_cast<BF16 (*)[136]>(memory + SwaValueOffset<2>);
    __shared__ __align__(16) BF16 cosine[8][32], sine[8][32];
    if (warp < end) {
        const float angle = positions[warp] * powf(theta, -2.f * lane / 64.f);
        cosine[warp][lane] = __float2bfloat16_rn(cosf(angle));
        sine[warp][lane] = __float2bfloat16_rn(sinf(angle));
    }
    const int step = pair + 1 < end && live[pair] > 0 && live[pair + 1] == live[pair] + 1 ? 2 : 1;
    for (int start = pair; start < end; start += step) {
        const int length = live[start];
        if (length <= 0) {
            cudaGridDependencySynchronize();
            if (t < 128) {
                const int col = head * 128 + t * 8;
                *reinterpret_cast<uint4 *>(out + size_t(firstRow + start) * heads * 128 + col) = make_uint4(0, 0, 0, 0);
                if (KvHeads != 1 || packed.values) fastllm_mxfp8::StoreZero8(packed, firstRow + start, col);
            }
            continue;
        }
        const int last = start + step - 1, first = max(0, length - 128), prefix = length - start - 1;
        const int extent = length + step - 1 - first, history = max(0, prefix - first);
        const int offsets[] = {0, max(0, length + 1 - 128) - first};
        const int lengths[] = {min(128, length), min(128, length + 1)};
        auto *key = (uint8_t *)binding[0], *value = (uint8_t *)binding[1];
        for (int i = t; i < 129 * 12; i += 256) {
            const int slot = i / 12, d = i % 12 * 16;
            naive_dsa_decode::Copy<true>(&s.tile.k[slot][d], key + (((first + slot) & 127) * kvHeads + kh) * 192 + d, slot < history);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int i = t; i < 129 * 8; i += 256) {
            const int slot = i / 8, d = i % 8 * 16;
            naive_dsa_decode::Copy<true>(&valueTile[slot][d], value + (((first + slot) & 127) * kvHeads + kh) * 128 + d, slot < history);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        ExpandSwaHistory<192,256,129>(s.tile.k);
        if (t < 129) s.selected[t] = t < extent ? t : -1;
        __syncthreads();
        cudaGridDependencySynchronize();
        if (lane < 24) {
            for (int r = 0; r < step; ++r) {
                uint4 q = reinterpret_cast<const uint4 *>(qkv + size_t(start + r) * width + (head + warp) * 192)[lane];
                RotatePackedQK(q, lane, cosine[start + r], sine[start + r]);
                *reinterpret_cast<uint4 *>(&s.q[r][warp][lane * 8]) = q;
            }
            const int slot = prefix + warp - first;
            if (slot >= 0 && warp <= last) {
                uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
                RotatePackedQK(k, lane, cosine[warp], sine[warp]);
                k = PublishSwaCandidate<true>(k, key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, warp >= start);
                *reinterpret_cast<uint4 *>(&s.tile.k[slot][lane * 8]) = k;
            }
        }
        __syncthreads();
        SwaWindowScores<true>(s, offsets, lengths, step, sink, head, warp, lane);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        ExpandSwaHistory<128,256,129>(valueTile);
        __syncthreads();
        const int slot = prefix + warp - first;
        if (slot >= 0 && warp <= last && lane < 16) {
            uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kvHeads) * 192 + kh * 128)[lane];
            ScalePackedV(v, scale);
            v = PublishSwaCandidate<true>(v, value + ((128 + warp) * kvHeads + kh)*128 + lane * 8, warp >= start);
            *reinterpret_cast<uint4 *>(&valueTile[slot][lane * 8]) = v;
        }
        __syncthreads();
        if (KvHeads != 1 || packed.values)
            SwaWindowValues<true>(s, offsets, out, firstRow + start, step, heads, head, warp, lane, nullptr, packed, valueTile);
        else
            SwaWindowValues<false>(s, offsets, out, firstRow + start, step, heads, head, warp, lane, nullptr, {}, valueTile);
        __syncthreads();
    }
#endif
}

// Eight verification queries of one request share a single CTA (512 threads, 2 CTAs/SM),
// overlapping history KV staging with the preceding QKV GEMM via PDL and rotating Q/K in-place.
template<int KvHeads>
__global__ __launch_bounds__(512, 2) void PackedSwaVerify8(const BF16 *qkv, const float *positions,
        const int *live, const void *const *binding, int bindingStride, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out, const __grid_constant__ FastllmNaiveVerifyGroups groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    using namespace naive_prefill_mma;
    using namespace naive_attention_bulk;
    constexpr int kvHeads = KvHeads, heads = 8 * KvHeads, width = (heads + kvHeads) * 192 + kvHeads * 128;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int query = warp / 2, half = warp % 2;
    const int req = blockIdx.x, kh = blockIdx.y, head = kh * 8;
    const int widthRows = groups.Size(req), firstRow = groups.First(req);
    qkv += size_t(firstRow) * width;
    live += firstRow; positions += firstRow; binding += size_t(req) * bindingStride;
    cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ __align__(16) unsigned char memory[];
    auto &s = *reinterpret_cast<SwaFP8VerifyStorage<8> *>(memory);
    __shared__ __align__(16) BF16 cosine[8][32], sine[8][32];
    if (warp < widthRows) {
        const float angle = positions[warp] * powf(theta, -2.f * lane / 64.f);
        cosine[warp][lane] = __float2bfloat16_rn(cosf(angle));
        sine[warp][lane] = __float2bfloat16_rn(sinf(angle));
    }
    int prefix = -1, end = 0, lengths[8]{};
    bool compatible = widthRows > 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) if (r < widthRows) {
        const int len = live[r];
        lengths[r] = min(max(len, 0), 128);
        if (len > 0) {
            end = max(end, len);
            const int past = len - r - 1;
            compatible = compatible && past >= 0 && (prefix < 0 || past == prefix);
            prefix = past;
        }
    }
    if (end == 0) {
        cudaGridDependencySynchronize();
        for (int i = t; i < widthRows * 128; i += 512) {
            const int qr = i / 128, col = (i % 128) * 8;
            BF16 *dst = out + (size_t(firstRow + qr) * heads + head) * 128 + col;
            const auto zero = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(dst) = zero;
            if (KvHeads != 1 || packed.values)
                fastllm_mxfp8::StoreZero8(packed, firstRow + qr, head * 128 + col);
        }
        return;
    }
    auto *key = (uint8_t *)binding[0], *value = (uint8_t *)binding[1];
    const bool fast = compatible && prefix >= 0;
    const int passes = fast ? 1 : widthRows;
    if (!fast) {
        // Ragged/single-row replay: wait for QKV once and publish all active candidate KV slots first.
        __syncthreads();
        cudaGridDependencySynchronize();
        if (warp < widthRows && live[warp] > 0) {
            if (lane < 24) {
                uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
                RotatePackedQK(k, lane, cosine[warp], sine[warp]);
                PublishSwaCandidate<true>(k, key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, true);
            }
            if (lane < 16) {
                uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kvHeads) * 192 + kh * 128)[lane];
                ScalePackedV(v, scale);
                PublishSwaCandidate<true>(v, value + ((128 + warp) * kvHeads + kh) * 128 + lane * 8, true);
            }
        }
        __syncthreads();
    }
    for (int pass = 0; pass < passes; ++pass) {
        int activeFirstRow = firstRow, activeCount = widthRows;
        int activePrefix = prefix, activeEnd = end, activeFirst = 0;
        int activeLengths[8]{}, activeOffsets[8]{};
        if (fast) {
            activeFirst = max(0, prefix + 1 - 128);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                activeLengths[r] = lengths[r];
                activeOffsets[r] = max(0, prefix + r + 1 - 128) - activeFirst;
            }
        } else {
            const int len = max(0, live[pass]);
            const int keys = min(len, 128);
            activeFirstRow = firstRow + pass;
            activeCount = 1;
            activeLengths[0] = keys;
            activeOffsets[0] = 0;
            activeFirst = len - keys;
            activeEnd = len;
            activePrefix = len - pass - 1;
        }
        const int used = activeEnd - activeFirst;
        const int loadRows = used > 112 ? (128 + 8 - 1) : ((used + 15) & ~15);
        const int history = fast ? max(0, activePrefix - activeFirst) : used;
        // Stage K first, V second so history K unpacks while V is still arriving via cp.async.
        for (int i = t; i < loadRows * 12; i += 512) {
            const int slot = i / 12, pos = activeFirst + slot, col = (i % 12) * 16;
            const int phys = fast ? ((pos) & 127) : SwaVerifyPhysicalRow(pos, activePrefix);
            naive_dsa_decode::Copy<true>(&s.key[slot][SwaKeySwizzle(slot, col)],
                key + (size_t(slot < history ? phys : 0) * kvHeads + kh) * 192 + col, slot < history);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int i = t; i < loadRows * 8; i += 512) {
            const int slot = i / 8, pos = activeFirst + slot, col = (i % 8) * 16;
            const int phys = fast ? ((pos) & 127) : SwaVerifyPhysicalRow(pos, activePrefix);
            naive_dsa_decode::Copy<true>(&s.packedValue[slot][col],
                value + (size_t(slot < history ? phys : 0) * kvHeads + kh) * 128 + col, slot < history);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        for (int i = t; i < loadRows * 12; i += 512) {
            const int slot = i / 12, col = (i % 12) * 16;
            auto *dst0 = reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, col)]);
            auto *dst1 = reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, col + 8)]);
            const uint4 raw = *dst0;
            *dst0 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
            *dst1 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.z), FastllmNaiveKVRow::ConvertPair(raw.z >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.w), FastllmNaiveKVRow::ConvertPair(raw.w >> 16));
        }
        if (fast) {
            __syncthreads();
            cudaGridDependencySynchronize();
            if (warp < widthRows && live[warp] > 0 && lane < 24) {
                uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
                RotatePackedQK(k, lane, cosine[warp], sine[warp]);
                k = PublishSwaCandidate<true>(k, key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, true);
                const int slot = activePrefix + warp - activeFirst;
                if (slot >= 0 && slot < loadRows)
                    *reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, lane * 8)]) = k;
            }
        }
        // Load & rotate Q directly from QKV in registers (zero SMEM, zero shuffles).
        const int qLocalRow = fast ? min(query, widthRows - 1) : pass;
        const int laneOff = 2 * (lane % 4);
        const BF16 *srcQ = qkv + size_t(qLocalRow) * width + (head + lane / 4) * 192 + laneOff;
        uint32_t queryFragment[12][2];
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            queryFragment[k][0] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16);
            queryFragment[k][1] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16 + 8);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = k * 16 + j * 8 + laneOff;
                const __nv_bfloat162 c = *reinterpret_cast<const __nv_bfloat162 *>(&cosine[qLocalRow][d]);
                const __nv_bfloat162 sAng = *reinterpret_cast<const __nv_bfloat162 *>(&sine[qLocalRow][d]);
                const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162 *>(&queryFragment[k][j]);
                const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(&queryFragment[k + 2][j]);
                const __nv_bfloat162 lo = __hsub2_rn(__hmul2_rn(a, c), __hmul2_rn(b, sAng));
                const __nv_bfloat162 hi = __hadd2_rn(__hmul2_rn(b, c), __hmul2_rn(a, sAng));
                *reinterpret_cast<__nv_bfloat162 *>(&queryFragment[k][j])     = lo;
                *reinterpret_cast<__nv_bfloat162 *>(&queryFragment[k + 2][j]) = hi;
            }
        }
        __syncthreads();
        int myLen = 0, myOff = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r == query) { myLen = activeLengths[r]; myOff = activeOffsets[r]; }
        }
        const int mmaRow = (lane & 7) + ((lane >> 3) & 1) * 8, mmaCol = (lane >> 4) * 8;
        if (query < activeCount) {
#pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                const int keyPos = (half * 4 + tile) * 16;
                if (keyPos >= myLen) break;
                float dot[4]{};
#pragma unroll
                for (int k = 0; k < 12; ++k) {
                    uint32_t a[4];
                    const int kr = myOff + keyPos + mmaRow;
                    ld4(a, &s.key[kr][SwaKeySwizzle(kr, k * 16 + mmaCol)]);
                    mma(dot, a, queryFragment[k]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = keyPos + lane / 4 + (i / 2) * 8;
                    dot[i] = slot < myLen ? naive_dsa_decode::Round(dot[i]) * rsqrtf(192.f) : -INFINITY;
                }
                SwaStoreFragment(&s.prob[query][0][0], 136, keyPos / 16, lane, dot);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int candStart = activePrefix - activeFirst;
        for (int i = t; i < loadRows * 16; i += 512) {
            const int slot = i / 16, col = (i % 16) * 8;
            if (slot < history) {
                *reinterpret_cast<uint4 *>(&s.value[slot][col]) =
                    FastllmNaiveKVRow(&s.packedValue[slot][col], true).Load8();
            } else if (!fast || slot < candStart || slot >= candStart + widthRows || live[slot - candStart] <= 0) {
                *reinterpret_cast<uint4 *>(&s.value[slot][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (fast && warp < widthRows && live[warp] > 0 && lane < 16) {
            uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kvHeads) * 192 + kh * 128)[lane];
            ScalePackedV(v, scale);
            v = PublishSwaCandidate<true>(v, value + ((128 + warp) * kvHeads + kh) * 128 + lane * 8, true);
            const int slot = candStart + warp;
            if (slot >= 0 && slot < loadRows)
                *reinterpret_cast<uint4 *>(&s.value[slot][lane * 8]) = v;
        }
        const int halfGroup = warp / 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = k * 2 + halfGroup;
            const int rLen = halfGroup == 0 ? activeLengths[k * 2] : activeLengths[k * 2 + 1];
            if (r < activeCount) NormalizeSwaWindow(&s.prob[r][warp % 8][0], sink, head + warp % 8, rLen, lane);
        }
        __syncthreads();
        if (query < activeCount) {
            float acc[4][4]{};
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                if (k >= myLen) break;
                uint32_t b[2];
                ld2(b, &s.prob[query][lane & 7][k + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t a[4];
                    ldt4(a, &s.value[myOff + k + (lane & 7) + (lane >> 4) * 8]
                                     [(half * 4 + j) * 16 + ((lane >> 3) & 1) * 8]);
                    mma(acc[j], a, b);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t pairs[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const auto pair = __floats2bfloat162_rn(acc[j][2 * i], acc[j][2 * i + 1]);
                    memcpy(&pairs[i], &pair, sizeof(pair));
                }
                const unsigned addr = __cvta_generic_to_shared(
                    &s.output[query][lane & 7][(half * 4 + j) * 16 + ((lane >> 3) & 1) * 8]);
                asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                             :: "r"(addr), "r"(pairs[0]), "r"(pairs[1]) : "memory");
            }
            __syncwarp();
            for (int i = lane; i < 64; i += 32) {
                const int col = half * 64 + (i % 8) * 8;
                BF16 *dst = out + (size_t(activeFirstRow + query) * heads + head + i / 8) * 128 + col;
                const uint4 values = *reinterpret_cast<const uint4 *>(&s.output[query][i / 8][col]);
                *reinterpret_cast<uint4 *>(dst) = values;
                if (KvHeads != 1 || packed.values)
                    fastllm_mxfp8::Store8(packed, activeFirstRow + query, (head + i / 8) * 128 + col, values);
            }
        }
        if (passes > 1) __syncthreads();
    }
#endif
}

// Compact 3-CTA/SM variant (256 threads, 1 warp/query, ~71 KiB SMEM -> 444 CTAs/wave on 148 SMs).
// Used when requests * kvHeads > 296 to eliminate the 2-wave spill at B >= 304.
template<int KvHeads>
__global__ __launch_bounds__(256, 3) void PackedSwaVerify8Compact(const BF16 *qkv, const float *positions,
        const int *live, const void *const *binding, int bindingStride, const float *sink, float theta, BF16 scale,
        FastllmMxfp8Activation packed, BF16 *out, const __grid_constant__ FastllmNaiveVerifyGroups groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12080
    using namespace naive_prefill_mma;
    using namespace naive_attention_bulk;
    constexpr int kvHeads = KvHeads, heads = 8 * KvHeads, width = (heads + kvHeads) * 192 + kvHeads * 128;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int query = warp;
    const int req = blockIdx.x, kh = blockIdx.y, head = kh * 8;
    const int widthRows = groups.Size(req), firstRow = groups.First(req);
    qkv += size_t(firstRow) * width;
    live += firstRow; positions += firstRow; binding += size_t(req) * bindingStride;
    cudaTriggerProgrammaticLaunchCompletion();
    extern __shared__ __align__(16) unsigned char memory[];
    auto &s = *reinterpret_cast<SwaFP8VerifyCompactStorage *>(memory);
    __shared__ __align__(16) BF16 cosine[8][32], sine[8][32];
    if (warp < widthRows) {
        const float angle = positions[warp] * powf(theta, -2.f * lane / 64.f);
        cosine[warp][lane] = __float2bfloat16_rn(cosf(angle));
        sine[warp][lane] = __float2bfloat16_rn(sinf(angle));
    }
    int prefix = -1, end = 0, lengths[8]{};
    bool compatible = widthRows > 1;
#pragma unroll
    for (int r = 0; r < 8; ++r) if (r < widthRows) {
        const int len = live[r];
        lengths[r] = min(max(len, 0), 128);
        if (len > 0) {
            end = max(end, len);
            const int past = len - r - 1;
            compatible = compatible && past >= 0 && (prefix < 0 || past == prefix);
            prefix = past;
        }
    }
    if (end == 0) {
        cudaGridDependencySynchronize();
        for (int i = t; i < widthRows * 128; i += 256) {
            const int qr = i / 128, col = (i % 128) * 8;
            BF16 *dst = out + (size_t(firstRow + qr) * heads + head) * 128 + col;
            const auto zero = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(dst) = zero;
            if (KvHeads != 1 || packed.values)
                fastllm_mxfp8::StoreZero8(packed, firstRow + qr, head * 128 + col);
        }
        return;
    }
    auto *key = (uint8_t *)binding[0], *value = (uint8_t *)binding[1];
    const bool fast = compatible && prefix >= 0;
    const int passes = fast ? 1 : widthRows;
    if (!fast) {
        __syncthreads();
        cudaGridDependencySynchronize();
        if (warp < widthRows && live[warp] > 0) {
            if (lane < 24) {
                uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
                RotatePackedQK(k, lane, cosine[warp], sine[warp]);
                PublishSwaCandidate<true>(k, key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, true);
            }
            if (lane < 16) {
                uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kvHeads) * 192 + kh * 128)[lane];
                ScalePackedV(v, scale);
                PublishSwaCandidate<true>(v, value + ((128 + warp) * kvHeads + kh) * 128 + lane * 8, true);
            }
        }
        __syncthreads();
    }
    for (int pass = 0; pass < passes; ++pass) {
        int activeFirstRow = firstRow, activeCount = widthRows;
        int activePrefix = prefix, activeEnd = end, activeFirst = 0;
        int activeLengths[8]{}, activeOffsets[8]{};
        if (fast) {
            activeFirst = max(0, prefix + 1 - 128);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                activeLengths[r] = lengths[r];
                activeOffsets[r] = max(0, prefix + r + 1 - 128) - activeFirst;
            }
        } else {
            const int len = max(0, live[pass]);
            const int keys = min(len, 128);
            activeFirstRow = firstRow + pass;
            activeCount = 1;
            activeLengths[0] = keys;
            activeOffsets[0] = 0;
            activeFirst = len - keys;
            activeEnd = len;
            activePrefix = len - pass - 1;
        }
        const int used = activeEnd - activeFirst;
        const int loadRows = used > 112 ? (128 + 8 - 1) : ((used + 15) & ~15);
        const int history = fast ? max(0, activePrefix - activeFirst) : used;
        // Phase 1: stage and unpack history K while preceding QKV GEMM completes (PDL).
        for (int i = t; i < loadRows * 12; i += 256) {
            const int slot = i / 12, pos = activeFirst + slot, col = (i % 12) * 16;
            const int phys = fast ? ((pos) & 127) : SwaVerifyPhysicalRow(pos, activePrefix);
            naive_dsa_decode::Copy<true>(&s.key[slot][SwaKeySwizzle(slot, col)],
                key + (size_t(slot < history ? phys : 0) * kvHeads + kh) * 192 + col, slot < history);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        for (int i = t; i < loadRows * 12; i += 256) {
            const int slot = i / 12, col = (i % 12) * 16;
            auto *dst0 = reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, col)]);
            auto *dst1 = reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, col + 8)]);
            const uint4 raw = *dst0;
            *dst0 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
            *dst1 = make_uint4(FastllmNaiveKVRow::ConvertPair(raw.z), FastllmNaiveKVRow::ConvertPair(raw.z >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.w), FastllmNaiveKVRow::ConvertPair(raw.w >> 16));
        }
        if (fast) {
            __syncthreads();
            cudaGridDependencySynchronize();
            if (warp < widthRows && live[warp] > 0 && lane < 24) {
                uint4 k = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kh) * 192)[lane];
                RotatePackedQK(k, lane, cosine[warp], sine[warp]);
                k = PublishSwaCandidate<true>(k, key + ((128 + warp) * kvHeads + kh) * 192 + lane * 8, true);
                const int slot = activePrefix + warp - activeFirst;
                if (slot >= 0 && slot < loadRows)
                    *reinterpret_cast<uint4 *>(&s.key[slot][SwaKeySwizzle(slot, lane * 8)]) = k;
            }
        }
        // Load & rotate Q directly from QKV in registers (1 warp per query).
        const int qLocalRow = fast ? min(query, widthRows - 1) : pass;
        const int laneOff = 2 * (lane % 4);
        const BF16 *srcQ = qkv + size_t(qLocalRow) * width + (head + lane / 4) * 192 + laneOff;
        uint32_t queryFragment[12][2];
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            queryFragment[k][0] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16);
            queryFragment[k][1] = *reinterpret_cast<const uint32_t *>(srcQ + k * 16 + 8);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d = k * 16 + j * 8 + laneOff;
                const __nv_bfloat162 c = *reinterpret_cast<const __nv_bfloat162 *>(&cosine[qLocalRow][d]);
                const __nv_bfloat162 sAng = *reinterpret_cast<const __nv_bfloat162 *>(&sine[qLocalRow][d]);
                const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162 *>(&queryFragment[k][j]);
                const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(&queryFragment[k + 2][j]);
                const __nv_bfloat162 lo = __hsub2_rn(__hmul2_rn(a, c), __hmul2_rn(b, sAng));
                const __nv_bfloat162 hi = __hadd2_rn(__hmul2_rn(b, c), __hmul2_rn(a, sAng));
                *reinterpret_cast<__nv_bfloat162 *>(&queryFragment[k][j])     = lo;
                *reinterpret_cast<__nv_bfloat162 *>(&queryFragment[k + 2][j]) = hi;
            }
        }
        __syncthreads();
        int myLen = 0, myOff = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r == query) { myLen = activeLengths[r]; myOff = activeOffsets[r]; }
        }
        const int mmaRow = (lane & 7) + ((lane >> 3) & 1) * 8, mmaCol = (lane >> 4) * 8;
        if (query < activeCount) {
#pragma unroll
            for (int tile = 0; tile < 8; ++tile) {
                const int keyPos = tile * 16;
                if (keyPos >= myLen) break;
                float dot[4]{};
#pragma unroll
                for (int k = 0; k < 12; ++k) {
                    uint32_t a[4];
                    const int kr = myOff + keyPos + mmaRow;
                    ld4(a, &s.key[kr][SwaKeySwizzle(kr, k * 16 + mmaCol)]);
                    mma(dot, a, queryFragment[k]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int slot = keyPos + lane / 4 + (i / 2) * 8;
                    dot[i] = slot < myLen ? naive_dsa_decode::Round(dot[i]) * rsqrtf(192.f) : -INFINITY;
                }
                SwaStoreFragment(&s.prob[query][0][0], 136, keyPos / 16, lane, dot);
            }
        }
        // Phase 2: s.key is now dead; stage FP8 history V into union while normalizing softmax.
        __syncthreads();
        for (int i = t; i < loadRows * 8; i += 256) {
            const int slot = i / 8, pos = activeFirst + slot, col = (i % 8) * 16;
            const int phys = fast ? ((pos) & 127) : SwaVerifyPhysicalRow(pos, activePrefix);
            naive_dsa_decode::Copy<true>(&s.v.packedValue[slot][col],
                value + (size_t(slot < history ? phys : 0) * kvHeads + kh) * 128 + col, slot < history);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < activeCount) NormalizeSwaWindow(&s.prob[r][warp][0], sink, head + warp, activeLengths[r], lane);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        const int candStart = activePrefix - activeFirst;
        for (int i = t; i < loadRows * 8; i += 256) {
            const int slot = i / 8, col = (i % 8) * 16;
            if (slot < history) {
                const uint4 raw = *reinterpret_cast<const uint4 *>(&s.v.packedValue[slot][col]);
                *reinterpret_cast<uint4 *>(&s.v.value[slot][col]) =
                    make_uint4(FastllmNaiveKVRow::ConvertPair(raw.x), FastllmNaiveKVRow::ConvertPair(raw.x >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.y), FastllmNaiveKVRow::ConvertPair(raw.y >> 16));
                *reinterpret_cast<uint4 *>(&s.v.value[slot][col + 8]) =
                    make_uint4(FastllmNaiveKVRow::ConvertPair(raw.z), FastllmNaiveKVRow::ConvertPair(raw.z >> 16),
                               FastllmNaiveKVRow::ConvertPair(raw.w), FastllmNaiveKVRow::ConvertPair(raw.w >> 16));
            } else if (!fast || slot < candStart || slot >= candStart + widthRows || live[slot - candStart] <= 0) {
                const auto zero = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&s.v.value[slot][col]) = zero;
                *reinterpret_cast<uint4 *>(&s.v.value[slot][col + 8]) = zero;
            }
        }
        if (fast && warp < widthRows && live[warp] > 0 && lane < 16) {
            uint4 v = reinterpret_cast<const uint4 *>(qkv + size_t(warp) * width + (heads + kvHeads) * 192 + kh * 128)[lane];
            ScalePackedV(v, scale);
            v = PublishSwaCandidate<true>(v, value + ((128 + warp) * kvHeads + kh) * 128 + lane * 8, true);
            const int slot = candStart + warp;
            if (slot >= 0 && slot < loadRows)
                *reinterpret_cast<uint4 *>(&s.v.value[slot][lane * 8]) = v;
        }
        __syncthreads();
        // Phase 3: P*V MMA and in-place transpose through per-warp s.prob[query].
        if (query < activeCount) {
            float acc[8][4]{};
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                if (k >= myLen) break;
                uint32_t b[2];
                ld2(b, &s.prob[query][lane & 7][k + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t a[4];
                    ldt4(a, &s.v.value[myOff + k + (lane & 7) + (lane >> 4) * 8]
                                      [j * 16 + ((lane >> 3) & 1) * 8]);
                    mma(acc[j], a, b);
                }
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t pairs[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const auto pair = __floats2bfloat162_rn(acc[j][2 * i], acc[j][2 * i + 1]);
                    memcpy(&pairs[i], &pair, sizeof(pair));
                }
                const unsigned addr = __cvta_generic_to_shared(
                    &s.prob[query][lane & 7][j * 16 + ((lane >> 3) & 1) * 8]);
                asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                             :: "r"(addr), "r"(pairs[0]), "r"(pairs[1]) : "memory");
            }
            __syncwarp();
            for (int i = lane; i < 128; i += 32) {
                const int h = i / 16, col = (i % 16) * 8;
                BF16 *dst = out + (size_t(activeFirstRow + query) * heads + head + h) * 128 + col;
                const uint4 values = *reinterpret_cast<const uint4 *>(&s.prob[query][h][col]);
                *reinterpret_cast<uint4 *>(dst) = values;
                if (KvHeads != 1 || packed.values)
                    fastllm_mxfp8::Store8(packed, activeFirstRow + query, (head + h) * 128 + col, values);
            }
        }
        if (passes > 1) __syncthreads();
    }
#endif
}



#endif
#endif

#endif

// Same 64-lane FP32 tree and epsilon as LayerNorm(FP32), with BF16 I/O.
__device__ void NormalizeIndexerKey(const BF16 *input, BF16 *output, const float *weight, const float *bias) {
    const int t = threadIdx.x;
    __shared__ float sum[64], square[64], mean, deviation;
    float total = 0, totalSquare = 0;
    for (int i = t; i < 128; i += 64) {
        float x = (float)input[i];
        total += x;
        totalSquare += x * x;
    }
    sum[t] = total; square[t] = totalSquare;
    __syncthreads();
    for (int stride = 32; stride; stride >>= 1) {
        if (t < stride) {
            sum[t] += sum[t + stride];
            square[t] += square[t + stride];
        }
        __syncthreads();
    }
    if (!t) {
        mean = sum[0] / 128;
        deviation = square[0] + mean * mean * 128 - 2 * mean * 128 * mean;
        deviation = sqrt(deviation / 128 + 1e-10);
    }
    __syncthreads();
    for (int i = t; i < 128; i += 64)
        output[i] = __float2bfloat16_rn(((float)input[i] - mean) / deviation * weight[i] + bias[i]);
}

__global__ void IndexerKeyNorm(BF16 *input, const float *weight, const float *bias) {
    input += blockIdx.x * 128;
    NormalizeIndexerKey(input, input, weight, bias);
}

// The fused descriptor uses grid-constant parameters, which require SM70+.
#if defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM) && CUDART_VERSION >= 12010 && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTLLM_NAIVE_DSA_FRONT
#include "naive-n05-dsa-front.cuh"
#endif

__device__ void RoundIndexerRow(FastllmNaiveKV input, float *output, int stride,
                                int offset, bool fp8, int row) {
    __shared__ float maximum[128];
    int d = threadIdx.x;
    float x = input.scaledIndexer
        ? input.IndexRow(row, stride).LoadFloat(d) * input.IndexScale(row, stride)
        : (float)input.Row(row, stride)[offset + d];
    if (!fp8) {
        output[(size_t)row * 128 + d] = x;
        return;
    }
    maximum[d] = fabsf(x);
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (d < step) maximum[d] = fmaxf(maximum[d], maximum[d + step]);
        __syncthreads();
    }
    float scale = fmaxf(maximum[0], 1e-4f) / 448.0f;
    x = (float)__nv_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, x / scale))) * scale;
    output[(size_t)row * 128 + d] = x;
}

__global__ void RoundIndexer(FastllmNaiveKV input, float *output, int stride,
                             int offset, bool fp8) {
    RoundIndexerRow(input, output, stride, offset, fp8, blockIdx.x);
}

__global__ void VerifyPositionLengths(const float *positions, int *lengths, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) lengths[row] = (int)positions[row] + 1;
}
struct VerifyLengthBatch { int offset[32], rows[32], past[32]; };
__global__ void VerifyIndexerLengths(VerifyLengthBatch batch, int *lengths) {
    const int item = blockIdx.x;
    for (int row = threadIdx.x; row < batch.rows[item]; row += blockDim.x)
        lengths[batch.offset[item] + row] = batch.past[item] + row + 1;
}

__global__ void IndexScores(const float *q, const float *k, const BF16 *weights,
                            float *scores, int heads, int keys, int queryStart) {
    int query = blockIdx.y;
    int key = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (key >= keys) return;
    float score = 0;
    for (int h = 0; h < heads; h++) {
        float dot = 0;
        for (int d = lane; d < 128; d += 32)
            dot += q[((size_t)query * heads + h) * 128 + d] * k[(size_t)key * 128 + d];
        dot = WarpSum(dot);
        score += fmaxf(dot, 0.0f) * (float)weights[query * heads + h];
    }
    if (lane == 0)
        scores[(size_t)query * keys + key] = key <= queryStart + query ? score : -INFINITY;
}

// Decode consumes each packed BF16 K row once. Keep its FP32 values in
// registers across the 16 heads, avoiding a full temporary K.
template <typename ScoreOutput>
__device__ void IndexScoresDecodeRow(const float *q, FastllmNaiveKV packedKeys,
        const BF16 *weights, ScoreOutput scores, int stride, int keys, int queryStart) {
    int key = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (key >= keys) return;
    float k[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        k[i] = packedKeys.IndexRow(key, stride).LoadFloat(lane + i * 32) * packedKeys.IndexScale(key, stride);
    float score = 0;
    for (int h = 0; h < 16; ++h) {
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            dot += q[h * 128 + lane + i * 32] * k[i];
        dot = WarpSum(dot);
        score += fmaxf(dot, 0.0f) * (float)weights[h];
    }
    if (lane == 0) scores.Store(key, key <= queryStart ? score : -INFINITY);
}

template <typename ScoreOutput, typename Length = int, bool Verify = false>
__global__ void IndexScoresDecode(const float *q, FastllmNaiveKV packedKeys,
        const BF16 *weights, ScoreOutput scores, int stride, Length liveKeys, int queryStart,
        const void *const *cache = nullptr) {
    packedKeys.Bind(cache);
    if constexpr (Verify) {
        const int row = blockIdx.y;
        q += (size_t)row * 16 * 128;
        weights += row * 16;
        liveKeys.length += row;
        scores.scoreBits += (size_t)row * (queryStart + 1);
    }
    IndexScoresDecodeRow(q, packedKeys, weights, scores, stride, (int)liveKeys, queryStart);
}

#ifdef FASTLLM_NAIVE_BATCH_INDEXER
// Scalar batched fallback shares exactly the single-query rounding and score
// reduction. Only the request/query descriptor changes with grid.y.
__global__ void RoundBatchIndexer(const BF16 *query, naive_indexer_batch::Batch batch, bool fp8) {
    const auto &r = batch.rows[blockIdx.y];
    RoundIndexerRow(FastllmNaiveKV(query + (size_t)r.sequence * 16 * 128),
        (float *)r.query, 128, 0, fp8, blockIdx.x);
}
__global__ void BatchIndexScoresScalar(const BF16 *weights, naive_indexer_batch::Batch batch) {
    const auto &r = batch.rows[blockIdx.y];
    auto key = r.key;
    key.Bind(r.cache);
    naive_indexer_batch::ScoreOutput output{r.scores};
    IndexScoresDecodeRow((const float *)r.query, key, weights + (size_t)r.sequence * 16,
        output, r.stride, *r.live, *r.live - 1);
}
#endif

// Two 16-lane subgroups evaluate adjacent heads in parallel. Each lane owns
// the original lane and lane+16 partial sums, so the first add reproduces the
// old shuffle-by-16 stage. The remaining shuffle tree and head accumulation
// order are unchanged. Key fragments stay in registers across all 16 heads.
__global__ void IndexScoresPrefill(const float *__restrict__ q, const float *__restrict__ k,
                                   const BF16 *__restrict__ weights, float *__restrict__ scores,
                                   int keys, int queryStart) {
    int query = blockIdx.y, key = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, column = lane % 16, headOffset = lane / 16;
    if (key >= keys) return;
    if (key > queryStart + query) {
        if (lane == 0) scores[(size_t)query * keys + key] = -INFINITY;
        return;
    }
    float keyLow[4], keyHigh[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        keyLow[d] = k[(size_t)key * 128 + column + d * 32];
        keyHigh[d] = k[(size_t)key * 128 + column + 16 + d * 32];
    }
    float score = 0;
    #pragma unroll
    for (int head = 0; head < 16; head += 2) {
        const float *row = q + ((size_t)query * 16 + head + headOffset) * 128;
        float low = 0, high = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            low += row[column + d * 32] * keyLow[d];
            high += row[column + 16 + d * 32] * keyHigh[d];
        }
        float dot = low + high;
        #pragma unroll
        for (int offset = 8; offset; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset, 16);
        float first = __shfl_sync(0xffffffff, dot, 0);
        float second = __shfl_sync(0xffffffff, dot, 16);
        score += fmaxf(first, 0.0f) * (float)weights[query * 16 + head];
        score += fmaxf(second, 0.0f) * (float)weights[query * 16 + head + 1];
    }
    if (lane == 0) scores[(size_t)query * keys + key] = score;
}

constexpr int kIndexerKeysPerWarp = 16;
constexpr int kIndexerQueryTile = 2;
constexpr int kIndexerWarps = 4;

// Reuse each key fragment across two query rows, and each query-head fragment
// across 16 keys. Keep the original per-lane sums, shuffle tree and head order.
__global__ void IndexScoresPrefillTiled(const float *__restrict__ q, const float *__restrict__ k,
                                        const BF16 *__restrict__ weights, float *__restrict__ scores,
                                        int queries, int keys, int queryStart) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int column = lane % 16, headOffset = lane / 16;
    int firstKey = (blockIdx.x * kIndexerWarps + warp) * kIndexerKeysPerWarp;
    if (firstKey >= keys) return;
    float keyLow[kIndexerKeysPerWarp][4], keyHigh[kIndexerKeysPerWarp][4];
    #pragma unroll
    for (int j = 0; j < kIndexerKeysPerWarp; ++j) {
        int key = firstKey + j;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            keyLow[j][d] = key < keys ? k[(size_t)key * 128 + column + d * 32] : 0;
            keyHigh[j][d] = key < keys ? k[(size_t)key * 128 + column + 16 + d * 32] : 0;
        }
    }
    #pragma unroll
    for (int qi = 0; qi < kIndexerQueryTile; ++qi) {
        int query = blockIdx.y * kIndexerQueryTile + qi;
        if (query >= queries) break;
        if (firstKey > queryStart + query) {
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < kIndexerKeysPerWarp; ++j)
                    if (firstKey + j < keys) scores[(size_t)query * keys + firstKey + j] = -INFINITY;
            }
            continue;
        }
        float sums[kIndexerKeysPerWarp] = {};
        #pragma unroll
        for (int head = 0; head < 16; head += 2) {
            const float *row = q + ((size_t)query * 16 + head + headOffset) * 128;
            float queryLow[4], queryHigh[4];
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                queryLow[d] = row[column + d * 32];
                queryHigh[d] = row[column + 16 + d * 32];
            }
            float firstWeight = (float)weights[query * 16 + head];
            float secondWeight = (float)weights[query * 16 + head + 1];
            #pragma unroll
            for (int j = 0; j < kIndexerKeysPerWarp; ++j) {
                float low = 0, high = 0;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    low += queryLow[d] * keyLow[j][d];
                    high += queryHigh[d] * keyHigh[j][d];
                }
                float dot = low + high;
                #pragma unroll
                for (int offset = 8; offset; offset >>= 1)
                    dot += __shfl_down_sync(0xffffffff, dot, offset, 16);
                float first = __shfl_sync(0xffffffff, dot, 0);
                float second = __shfl_sync(0xffffffff, dot, 16);
                sums[j] += fmaxf(first, 0.0f) * firstWeight;
                sums[j] += fmaxf(second, 0.0f) * secondWeight;
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < kIndexerKeysPerWarp; ++j)
                if (firstKey + j < keys)
                    scores[(size_t)query * keys + firstKey + j] =
                        firstKey + j <= queryStart + query ? sums[j] : -INFINITY;
        }
    }
}

__device__ int KeyIndex(const int *indices, int query, int slot, int count,
                        int past, int window) {
    if (indices) return indices[(size_t)query * count + slot];
    return window ? max(0, past + query - window + 1) + slot : slot;
}

template <typename Length = int, typename Count = int, typename KV = FastllmNaiveKV>
__global__ void AttentionScores(const BF16 *q, KV k, const int *indices,
                                float *scores, int heads, int kvHeads, int dim,
                                int keyStride, Length liveKeys, Count liveCount, int past, int window, bool causal) {
    int count = liveCount;
    int keys = liveKeys;
    int query = blockIdx.y, h = blockIdx.x;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int kvHead = h / (heads / kvHeads);
    // Decode spreads key tiles over SMs while preserving each dot's reduction.
    int first = gridDim.z > 1 ? blockIdx.z * 64 : 0;
    int end = gridDim.z > 1 ? min(count, first + 64) : count;
    for (int slot = first + warp; slot < end; slot += 8) {
        int key = KeyIndex(indices, query, slot, count, past, window);
        float dot = 0;
        bool valid = key >= 0 && key < keys && (!causal || key <= past + query);
        if (valid) {
            for (int d = lane; d < dim; d += 32)
                dot += (float)q[((size_t)query * heads + h) * dim + d] *
                       (float)k.Row(key, keyStride)[kvHead * dim + d];
        }
        dot = WarpSum(dot);
        if (lane == 0)
            scores[((size_t)query * heads + h) * count + slot] =
                valid ? RoundBF16(RoundBF16(dot) * rsqrtf((float)dim)) : -INFINITY;
    }
}

// Shared by the single-query score, softmax and split-PV paths.
constexpr int kDecodePVKeys = 2048;
constexpr int kDecodePVValueDim = 128;
constexpr int kDecodePVParts = 32;
constexpr int kDecodeQkDim = 192;
constexpr int kDecodeSharedHeads = 16;
constexpr int kDecodeSharedThreads = 256;
constexpr int kDecodeQkKeyTile = 8;
constexpr int kDecodeValueTile = 64;

// Preserve each head's arithmetic order while sharing gathered K loads.
template<int HeadTile, int MaxDim, int KeyTile = 32, typename Length = int, bool Verify = false>
__global__ void AttentionScoresDecodeGrouped(const BF16 *q, FastllmNaiveKV k,
        const int *indices, float *scores, int heads, int kvHeads, int dim,
        int keyStride, Length liveKeys, int count, int past, bool causal) {
    if constexpr (Verify) {
        const int row = blockIdx.z;
        liveKeys.length += row;
        q += (size_t)row * heads * dim;
        indices += (size_t)row * count;
        scores += (size_t)row * heads * count;
        past = (int)liveKeys - 1;
    }
    int keys = liveKeys;
    constexpr int warps = 4;
    int firstHead = blockIdx.x * HeadTile;
    int kvHead = firstHead / (heads / kvHeads);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float query[HeadTile][MaxDim / 32];
    #pragma unroll
    for (int h = 0; h < HeadTile; ++h) {
        #pragma unroll
        for (int j = 0; j < MaxDim / 32; ++j)
            query[h][j] = lane + j * 32 < dim
                ? (float)q[(size_t)(firstHead + h) * dim + lane + j * 32] : 0;
    }
    int first = blockIdx.y * KeyTile, end = min(count, first + KeyTile);
    for (int slot = first + warp; slot < end; slot += warps) {
        int key = indices ? indices[slot] : slot;
        bool valid = key >= 0 && key < keys && (!causal || key <= past);
        float dot[HeadTile] = {};
        #pragma unroll
        for (int j = 0; j < MaxDim / 32; ++j) {
            if (valid && lane + j * 32 < dim) {
                float value = (float)k.Row(key, keyStride)[kvHead * dim + lane + j * 32];
                #pragma unroll
                for (int h = 0; h < HeadTile; ++h)
                    dot[h] += query[h][j] * value;
            }
        }
        #pragma unroll
        for (int h = 0; h < HeadTile; ++h) {
            dot[h] = WarpSum(dot[h]);
            if (lane == 0)
                scores[(size_t)(firstHead + h) * count + slot] = valid
                    ? RoundBF16(RoundBF16(dot[h]) * rsqrtf((float)dim)) : -INFINITY;
        }
    }
}

// Stage eight selected K rows once for sixteen Q heads. The aligned load
// path keeps each head's original lane sum, warp tree and BF16 rounding.
template <typename Length = int>
__global__ void AttentionScoresDecodeShared(const BF16 *q, FastllmNaiveKV k,
        const int *indices, float *scores, int heads, int kvHeads, int dim,
        int keyStride, Length liveKeys, int count, int past, bool causal) {
    int keys = liveKeys;
    constexpr int HeadTile = kDecodeSharedHeads, KeyTile = kDecodeQkKeyTile, HeadsPerWarp = 2;
    constexpr int MaxDim = kDecodeQkDim, threads = kDecodeSharedThreads;
    __shared__ __align__(16) BF16 values[KeyTile][MaxDim];
    __shared__ int selected[KeyTile];
    int t = threadIdx.x, lane = t % 32, warp = t / 32, firstHead = blockIdx.x * HeadTile;
    int kvHead = firstHead / (heads / kvHeads), first = blockIdx.y * KeyTile;
    if (t < KeyTile) {
        int slot = first + t, key = slot < count ? (indices ? indices[slot] : slot) : -1;
        selected[t] = key >= 0 && key < keys && (!causal || key <= past) ? key : -1;
    }
    __syncthreads();
    // Dispatch guarantees 16-byte alignment for every selected K row.
    #pragma unroll
    for (int i = t; i < KeyTile * (MaxDim / 8); i += threads) {
        int row = i / (MaxDim / 8), d = i % (MaxDim / 8) * 8, key = selected[row];
        *reinterpret_cast<uint4 *>(&values[row][d]) = key >= 0
            ? (k.Row(key, keyStride) + kvHead * dim + d).Load8()
            : make_uint4(0, 0, 0, 0);
    }
    int head = firstHead + warp * HeadsPerWarp;
    float query[HeadsPerWarp][MaxDim / 32];
    #pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        #pragma unroll
        for (int j = 0; j < MaxDim / 32; ++j)
            query[h][j] = lane + j * 32 < dim ? (float)q[(head + h) * dim + lane + j * 32] : 0;
    }
    __syncthreads();
    for (int slot = 0; slot < KeyTile && first + slot < count; ++slot) {
        float dot[HeadsPerWarp] = {};
        bool valid = selected[slot] >= 0;
        #pragma unroll
        for (int j = 0; j < MaxDim / 32; ++j) {
            if (lane + j * 32 < dim && valid) {
                float value = (float)values[slot][lane + j * 32];
                #pragma unroll
                for (int h = 0; h < HeadsPerWarp; ++h)
                    dot[h] += query[h][j] * value;
            }
        }
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            #pragma unroll
            for (int h = 0; h < HeadsPerWarp; ++h)
                dot[h] += __shfl_down_sync(0xffffffff, dot[h], offset);
        }
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < HeadsPerWarp; ++h)
                scores[(head + h) * count + first + slot] = valid
                    ? RoundBF16(RoundBF16(dot[h]) * rsqrtf((float)dim)) : -INFINITY;
        }
    }
}

// Keep each warp's original lane-strided dot product and reduction order,
// but retain Q in registers and interleave four independent selected keys.
// The bounded query register tile leaves larger head dimensions on the
// general kernel; this path is only used for multiple-query prefill.
template <int MaxDim, typename Length = int, typename Past = int, int KeyTile = 0>
__device__ void AttentionScoresPrefillBody(const BF16 *q, FastllmNaiveKV k, const int *indices,
                                      float *scores, int heads, int kvHeads, int dim,
                                      int keyStride, Length liveKeys, Length liveCount, Past livePast,
                                      int window, bool causal, int bx, int by, int bz, int gz) {
    int keys = liveKeys, count = liveCount, past = livePast;
    constexpr int keysPerWarp = 4, warps = 4;
    int query = by, h = bx;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int kvHead = h / (heads / kvHeads);
    float queryValues[MaxDim / 32];
    #pragma unroll
    for (int j = 0; j < MaxDim / 32; ++j)
        if (lane + j * 32 < dim)
            queryValues[j] = (float)q[((size_t)query * heads + h) * dim + lane + j * 32];
    const int begin = KeyTile ? bz * KeyTile : 0;
    const int end = KeyTile ? min(count, begin + KeyTile) : count;
    for (int first = begin + warp * keysPerWarp; first < end; first += warps * keysPerWarp) {
        int key[keysPerWarp];
        bool valid[keysPerWarp];
        float dot[keysPerWarp];
        #pragma unroll
        for (int i = 0; i < keysPerWarp; ++i) {
            key[i] = first + i < count ? KeyIndex(indices, query, first + i, count, past, window) : -1;
            valid[i] = key[i] >= 0 && key[i] < keys && (!causal || key[i] <= past + query);
            dot[i] = 0;
        }
        #pragma unroll
        for (int j = 0; j < MaxDim / 32; ++j) if (lane + j * 32 < dim) {
            #pragma unroll
            for (int i = 0; i < keysPerWarp; ++i) if (valid[i])
                dot[i] += queryValues[j] * (float)k.Row(key[i], keyStride)[kvHead * dim + lane + j * 32];
        }
        #pragma unroll
        for (int i = 0; i < keysPerWarp; ++i) {
            dot[i] = WarpSum(dot[i]);
            if (lane == 0 && first + i < count)
                scores[((size_t)query * heads + h) * count + first + i] =
                    valid[i] ? RoundBF16(RoundBF16(dot[i]) * rsqrtf((float)dim)) : -INFINITY;
        }
    }
}
template <int MaxDim, typename Length = int, typename Past = int, int KeyTile = 0>
__global__ void AttentionScoresPrefill(const BF16 *q, FastllmNaiveKV k, const int *indices,
                                      float *scores, int heads, int kvHeads, int dim,
                                      int keyStride, Length liveKeys, Length liveCount, Past livePast,
                                      int window, bool causal) {
    AttentionScoresPrefillBody<MaxDim, Length, Past, KeyTile>(q, k, indices, scores, heads, kvHeads, dim, keyStride, liveKeys, liveCount, livePast, window, causal, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

// Reuse K across neighboring Q heads with the original dot-product order.
// A bounded grid strides over live keys, including during graph replay.
__device__ void DraftAttentionScoresBody(const BF16 *q, FastllmNaiveKV k, float *scores,
        int heads, int kvHeads, DraftLength liveKeys, DraftLength livePast, int window, int bx, int by, int bz, int gz) {
    constexpr int Dim = 128, KeysPerWarp = 4, HeadTile = 4;
    const int keys = liveKeys, past = livePast, query = by;
    const int firstHead = bx * HeadTile, kh = firstHead / (heads / kvHeads);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float queries[HeadTile][4];
    #pragma unroll
    for (int h = 0; h < HeadTile; ++h)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            queries[h][j] = (float)q[((size_t)query * heads + firstHead + h) * Dim + lane + j * 32];
    for (int first = bz * 16 + warp * KeysPerWarp; first < keys; first += gz * 16) {
        int key[KeysPerWarp];
        bool valid[KeysPerWarp];
        float dot[HeadTile][KeysPerWarp] = {};
        #pragma unroll
        for (int i = 0; i < KeysPerWarp; ++i) {
            key[i] = KeyIndex(nullptr, query, first + i, keys, past, window);
            valid[i] = first + i < keys && key[i] < keys;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < KeysPerWarp; ++i) if (valid[i]) {
                float value = (float)k.Row(key[i], kvHeads * Dim)[kh * Dim + lane + j * 32];
                #pragma unroll
                for (int h = 0; h < HeadTile; ++h) dot[h][i] += queries[h][j] * value;
            }
        }
        #pragma unroll
        for (int h = 0; h < HeadTile; ++h)
            #pragma unroll
            for (int i = 0; i < KeysPerWarp; ++i) {
                float sum = WarpSum(dot[h][i]);
                if (lane == 0 && first + i < keys)
                    scores[((size_t)query * heads + firstHead + h) * keys + first + i] =
                        valid[i] ? RoundBF16(RoundBF16(sum) * rsqrtf((float)Dim)) : -INFINITY;
            }
    }
}
__global__ void DraftAttentionScores(const BF16 *q, FastllmNaiveKV k, float *scores,
        int heads, int kvHeads, DraftLength liveKeys, DraftLength livePast, int window) {
    DraftAttentionScoresBody(q, k, scores, heads, kvHeads, liveKeys, livePast, window, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

// Reuse each K load across two Q heads in the same KV group. One key per
// warp keeps the register tile small; each dot retains the original lane
// accumulation, warp reduction and BF16 rounding order.
__global__ void AttentionScoresPrefillGrouped(const BF16 *q, FastllmNaiveKV k, const int *indices,
                                             float *scores, int heads, int kvHeads, int dim,
                                             int keyStride, int keys, int count, int past,
                                             int window, bool causal) {
    constexpr int headTile = 2, warps = 4, maxDim = 192;
    int query = blockIdx.y, kvHead = blockIdx.x, headsPerKv = heads / kvHeads;
    int firstHead = kvHead * headsPerKv + blockIdx.z * headTile;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float queryValues[headTile][maxDim / 32];
    #pragma unroll
    for (int h = 0; h < headTile; ++h) {
        #pragma unroll
        for (int j = 0; j < maxDim / 32; ++j)
            queryValues[h][j] = firstHead + h < (kvHead + 1) * headsPerKv && lane + j * 32 < dim
                ? (float)q[((size_t)query * heads + firstHead + h) * dim + lane + j * 32] : 0;
    }
    for (int slot = warp; slot < count; slot += warps) {
        int key = KeyIndex(indices, query, slot, count, past, window);
        bool valid = key >= 0 && key < keys && (!causal || key <= past + query);
        float dot[headTile] = {};
        #pragma unroll
        for (int j = 0; j < maxDim / 32; ++j) if (lane + j * 32 < dim && valid) {
            float keyValue = (float)k.Row(key, keyStride)[kvHead * dim + lane + j * 32];
            #pragma unroll
            for (int h = 0; h < headTile; ++h)
                dot[h] += queryValues[h][j] * keyValue;
        }
        #pragma unroll
        for (int h = 0; h < headTile; ++h) {
            dot[h] = WarpSum(dot[h]);
            if (lane == 0 && firstHead + h < (kvHead + 1) * headsPerKv)
                scores[((size_t)query * heads + firstHead + h) * count + slot] =
                    valid ? RoundBF16(RoundBF16(dot[h]) * rsqrtf((float)dim)) : -INFINITY;
        }
    }
}

// Four output columns per lane amortize index/probability reads and permit
// aligned 64-bit V loads. Each column keeps its original slot-ordered FP32
// accumulation. Four independent heads per CTA avoid one-warp block limits.
template <typename Length = int, typename Past = int, bool Paged = false>
__device__ void AttentionValuesPrefillBody(const float *prob, FastllmNaiveKV v, const int *indices,
                                      BF16 *out, int heads, int kvHeads, int dim,
                                      Length liveKeys, Length liveCount, Past livePast, int window, bool causal, int bx, int by, int bz, int gz) {
    int keys = liveKeys, count = liveCount, past = livePast;
    constexpr int columns = 4, headGroup = 4;
    int query = by, lane = threadIdx.x % 32;
    int h = bx * headGroup + threadIdx.x / 32;
    if (h >= heads) return;
    int kvHead = h / (heads / kvHeads);
    const float *p = prob + ((size_t)query * heads + h) * count;
    for (int d = lane * columns; d < dim; d += 32 * columns) {
        float sum[columns] = {};
        int mappedKey = -1;
        for (int slot = 0; slot < count; ++slot) {
            int key;
            bool valid;
            if constexpr (Paged) {
                // Resolve 32 page lookups together, then broadcast them in
                // original slot order. Avoid a dependent page-table load
                // before each serial V load without adding global scratch.
                if ((slot & 31) == 0) {
                    int logical = slot + lane < count
                        ? KeyIndex(indices, query, slot + lane, count, past, window) : -1;
                    mappedKey = logical >= 0 && logical < keys && (!causal || logical <= past + query)
                        ? v.PhysicalRow(logical) : -1;
                }
                key = __shfl_sync(0xffffffff, mappedKey, slot & 31);
                valid = key >= 0;
            } else {
                key = KeyIndex(indices, query, slot, count, past, window);
                valid = key >= 0 && key < keys && (!causal || key <= past + query);
            }
            if (valid) {
                FastllmNaiveKVRow row;
                if constexpr (Paged) row = v.RowAtPhysicalIndex(key, kvHeads * dim);
                else row = v.Row(key, kvHeads * dim);
                uint2 bits = (row + kvHead * dim + d).Load4();
                unsigned words[2] = {bits.x, bits.y};
                float weight = p[slot];
                #pragma unroll
                for (int j = 0; j < columns; ++j)
                    sum[j] += weight * __bfloat162float(__ushort_as_bfloat16(
                        (unsigned short)(words[j / 2] >> (16 * (j % 2)))));
            }
        }
        #pragma unroll
        for (int j = 0; j < columns; ++j)
            out[((size_t)query * heads + h) * dim + d + j] = __float2bfloat16(sum[j]);
    }
}
template <typename Length = int, typename Past = int, bool Paged = false>
__global__ void AttentionValuesPrefill(const float *prob, FastllmNaiveKV v, const int *indices,
                                      BF16 *out, int heads, int kvHeads, int dim,
                                      Length liveKeys, Length liveCount, Past livePast, int window, bool causal) {
    AttentionValuesPrefillBody<Length, Past, Paged>(prob, v, indices, out, heads, kvHeads, dim, liveKeys, liveCount, livePast, window, causal, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

// Stage a small V column tile cooperatively, then accumulate each output in
// the original key order. Small draft blocks need more CTAs than prefill's
// four-head kernel; splitting output columns does not change the reduction.
// Larger batches share each V tile across a GQA head group; each output still
// accumulates keys in the original order. Small batches keep more independent CTAs.
template <int Columns = 16, int Padding = 8, int HeadTile = 1>
__device__ void DraftAttentionValuesBody(const float *prob, FastllmNaiveKV v, BF16 *out,
        int heads, int kvHeads, int dim, DraftLength liveKeys, DraftLength livePast, int window, int bx, int by, int bz, int gz, const float *rowProb = nullptr) {
    constexpr int Tile = 128;
    const int query = by, h = bx * HeadTile, column = bz * Columns;
    const int t = threadIdx.x, keys = liveKeys, past = livePast, kh = h / (heads / kvHeads);
    const float *p = rowProb ? rowProb : prob + ((size_t)query * heads + h) * keys;
    __shared__ __align__(16) BF16 values[Columns][Tile + Padding];
    __shared__ float weights[HeadTile][Tile];
    float sum = 0;
    for (int first = 0; first < keys; first += Tile) {
        const int count = min(Tile, keys - first);
        if (!rowProb) {
            for (int i = t; i < HeadTile * count; i += blockDim.x)
                weights[i / count][i % count] = p[(size_t)(i / count) * keys + first + i % count];
        }
        for (int i = t; i < count * (Columns / 8); i += blockDim.x) {
            int slot = i / (Columns / 8), d = i % (Columns / 8) * 8;
            int key = KeyIndex(nullptr, query, first + slot, keys, past, window);
            uint4 packed = key < keys
                ? (v.Row(key, kvHeads * dim) + kh * dim + column + d).Load8()
                : make_uint4(0, 0, 0, 0);
            const BF16 *bf = (const BF16 *)&packed;
            #pragma unroll
            for (int j = 0; j < 8; ++j) values[d + j][slot] = bf[j];
        }
        __syncthreads();
        if (t < Columns * HeadTile) {
            for (int slot = 0; slot < count; ++slot)
                sum = fmaf(rowProb ? rowProb[first + slot] : weights[t / Columns][slot], (float)values[t % Columns][slot], sum);
        }
        __syncthreads();
    }
    if (t < Columns * HeadTile)
        out[((size_t)query * heads + h + t / Columns) * dim + column + t % Columns] = __float2bfloat16(sum);
}
template <int Columns = 16, int Padding = 8, int HeadTile = 1>
__global__ void DraftAttentionValues(const float *prob, FastllmNaiveKV v, BF16 *out,
        int heads, int kvHeads, int dim, DraftLength liveKeys, DraftLength livePast, int window) {
    DraftAttentionValuesBody<Columns, Padding, HeadTile>(prob, v, out, heads, kvHeads, dim, liveKeys, livePast, window, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

template <typename Length = int>
__device__ void AttentionSoftmaxBody(float *scores, const float *sink, int heads, Length liveCount, int bx, int by, int bz, int gz) {
    int count = liveCount;
    __shared__ float scratch[256];
    int row = bx, t = threadIdx.x;
    float *values = scores + (size_t)row * count;
    float maximum = sink ? sink[row % heads] : -INFINITY;
    for (int i = t; i < count; i += 256) maximum = fmaxf(maximum, values[i]);
    scratch[t] = maximum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (t < step) scratch[t] = fmaxf(scratch[t], scratch[t + step]);
        __syncthreads();
    }
    maximum = scratch[0];
    float sum = 0;
    for (int i = t; i < count; i += 256) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    if (t == 0 && sink) sum += expf(sink[row % heads] - maximum);
    // All warps must consume scratch[0] (the maximum) before warp zero
    // overwrites it with the denominator. Racecheck catches this on the
    // unfused long/sparse path even when ordinary runs happen to agree.
    __syncthreads();
    scratch[t] = sum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (t < step) scratch[t] += scratch[t + step];
        __syncthreads();
    }
    sum = scratch[0];
    for (int i = t; i < count; i += 256)
        values[i] = sum > 0 ? RoundBF16(values[i] / sum) : 0;
}
template <typename Length = int>
__global__ void AttentionSoftmax(float *scores, const float *sink, int heads, Length liveCount) {
    AttentionSoftmaxBody<Length>(scores, sink, heads, liveCount, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

// Preserve the 256-lane softmax tree and sequential per-thread sum, while
// retaining eight exponentials in registers and folding the tree within a warp.
__global__ void AttentionSoftmaxDecode(float *scores, const float *sink) {
    constexpr int threads = kDecodeSharedThreads, count = kDecodePVKeys;
    constexpr int items = count / threads;
    __shared__ float scratch[threads], maximum, denominator;
    int h = blockIdx.x, t = threadIdx.x;
    float logits[items], bias = sink ? sink[h] : -INFINITY;
    float top = bias;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        logits[i] = scores[h * count + t + i * threads];
        top = fmaxf(top, logits[i]);
    }
    scratch[t] = top;
    __syncthreads();
    if (t < 32) {
        float a = fmaxf(scratch[t], scratch[t + 128]), b = fmaxf(scratch[t + 64], scratch[t + 192]);
        float c = fmaxf(scratch[t + 32], scratch[t + 160]), d = fmaxf(scratch[t + 96], scratch[t + 224]);
        float mx = fmaxf(fmaxf(a, b), fmaxf(c, d));
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, offset));
        if (t == 0) maximum = mx;
    }
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        logits[i] = expf(logits[i] - maximum);
        sum += logits[i];
    }
    if (t == 0 && sink) sum += expf(bias - maximum);
    scratch[t] = sum;
    __syncthreads();
    if (t < 32) {
        // Fold strides 128, 64 and 32 in the original block-reduction order.
        float a = scratch[t] + scratch[t + 128], b = scratch[t + 64] + scratch[t + 192];
        float c = scratch[t + 32] + scratch[t + 160], d = scratch[t + 96] + scratch[t + 224];
        float total = WarpSum((a + b) + (c + d));
        if (t == 0) denominator = total;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < items; ++i)
        scores[h * count + t + i * threads] = denominator > 0 ? RoundBF16(logits[i] / denominator) : 0;
}

// Short full attention and the 128-token sliding window fit in shared memory.
// Keep eager's BF16 score/probability rounding, sink and reduction order while
// removing the score tensor round-trip and two launches per layer.
template <typename Length = int, typename Past = int>
__device__ void AttentionShortBody(const BF16 *q, FastllmNaiveKV k, FastllmNaiveKV v,
                               const int *indices, const float *sink, BF16 *out,
                               int heads, int kvHeads, int dim, int valueDim,
                               int keyStride, Length liveKeys, int count, Past livePast, int window, bool causal, int bx, int by, int bz, int gz) {
    int keys = liveKeys, past = livePast;
    count = ShortCount(liveKeys, count);
    __shared__ float scores[256], scratch[256];
    int query = by, h = bx, t = threadIdx.x;
    int lane = t % 32, warp = t / 32, kvHead = h / (heads / kvHeads);
    for (int slot = warp; slot < count; slot += 8) {
        int key = KeyIndex(indices, query, slot, count, past, window);
        float dot = 0;
        bool valid = key >= 0 && key < keys && (!causal || key <= past + query);
        if (valid) for (int d = lane; d < dim; d += 32)
            dot += (float)q[((size_t)query * heads + h) * dim + d] *
                   (float)k.Row(key, keyStride)[kvHead * dim + d];
        dot = WarpSum(dot);
        if (lane == 0) scores[slot] = valid ? RoundBF16(RoundBF16(dot) * rsqrtf((float)dim)) : -INFINITY;
    }
    __syncthreads();
    float maximum = sink ? sink[h] : -INFINITY;
    if (t < count) maximum = fmaxf(maximum, scores[t]);
    scratch[t] = maximum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (t < step) scratch[t] = fmaxf(scratch[t], scratch[t + step]);
        __syncthreads();
    }
    maximum = scratch[0];
    float probability = t < count ? expf(scores[t] - maximum) : 0;
    float sum = probability;
    if (t == 0 && sink) sum += expf(sink[h] - maximum);
    __syncthreads();
    scratch[t] = sum;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (t < step) scratch[t] += scratch[t + step];
        __syncthreads();
    }
    if (t < count) scores[t] = scratch[0] > 0 ? RoundBF16(probability / scratch[0]) : 0;
    __syncthreads();
    for (int d = t; d < valueDim; d += 256) {
        float value = 0;
        for (int slot = 0; slot < count; ++slot) {
            int key = KeyIndex(indices, query, slot, count, past, window);
            if (key >= 0 && key < keys && (!causal || key <= past + query))
                value += scores[slot] * (float)v.Row(key, kvHeads * valueDim)[kvHead * valueDim + d];
        }
        out[((size_t)query * heads + h) * valueDim + d] = __float2bfloat16(value);
    }
}
template <typename Length = int, typename Past = int>
__global__ void AttentionShort(const BF16 *q, FastllmNaiveKV k, FastllmNaiveKV v,
                               const int *indices, const float *sink, BF16 *out,
                               int heads, int kvHeads, int dim, int valueDim,
                               int keyStride, Length liveKeys, int count, Past livePast, int window, bool causal) {
    AttentionShortBody<Length, Past>(q, k, v, indices, sink, out, heads, kvHeads, dim, valueDim, keyStride, liveKeys, count, livePast, window, causal, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

constexpr int kSwaQkDim = 192;
constexpr int kSwaValueDim = 128;
constexpr int kSwaOutputTile = 32;
constexpr int kSwaThreads = 256;
constexpr int kSwaBatchLimit = 64;
struct BatchSwaKeys {
    FastllmNaiveSWARow rows[kSwaBatchLimit];
    const int *length;
    __device__ int Live(int row) const { return length ? length[row] : rows[row].length; }
    __device__ operator int() const { return min(Live(blockIdx.y), kSwaWindow); }
};

// Ordinary decode has no staged verification slots. Keep the descriptor short
// and use the live length on device so a replay can switch requests.
struct PackedSwaKeys {
    FastllmNaiveSWARow row;
    const int *length;
    FastllmMxfp8Activation output;
    __device__ int Live(int) const { return length ? *length : row.length; }
    __device__ operator int() const { return min(Live(0), kSwaWindow); }
};
// Single-query attention with head dimensions 192/128 and up to 256 keys. Four
// output slices spread the work across SMs; cooperative V loads avoid the
// reference kernel's dependent global load for every output/slot pair.
// The softmax tree, BF16 rounding and slot-ordered FP32 FMAs are unchanged.
// One CTA owns a query head and row. Recompute at most eight candidate
// keys locally so queries never wait for another CTA to populate the ring.
template <bool FP8>
struct VerifySwaRing8Keys : DecodeKeys {
    static constexpr bool fp8 = FP8;
    const BF16 *packed;
    BF16 *query;
    const float *positions;
    const void *const *cache;
    float theta;
    BF16 scale;
    FastllmMxfp8Activation output;

    __device__ void Stage(BF16 *keys, BF16 *values) const {
        const int candidate = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int row = blockIdx.y, head = blockIdx.x;
        if (candidate > row || length[candidate] <= 0) return;
        const BF16 *src = packed + candidate * (9 * 192 + 128);
        BF16 *key = keys + candidate * 192;
        BF16 *value = values + candidate * 128;
        const BF16 *rawKey = src + 8 * 192;
        RopeHeadTo(rawKey, key, positions[candidate], 64, theta, lane);
        for (int d = lane; d < 128; d += 32) {
            key[64 + d] = rawKey[64 + d];
            value[d] = __float2bfloat16_rn(float(rawKey[192 + d]) * float(scale));
        }
        if constexpr (FP8) {
            // Candidate attention must see the same E4M3 values as committed history.
            for (int d = lane; d < 192; d += 32)
                key[d] = __float2bfloat16_rn(float(__nv_fp8_e4m3(float(key[d]))));
            for (int d = lane; d < 128; d += 32)
                value[d] = __float2bfloat16_rn(float(__nv_fp8_e4m3(float(value[d]))));
        }
        if (candidate != row) return;
        BF16 *q = query + (row * 8 + head) * 192;
        const BF16 *rawQ = src + head * 192;
        RopeHeadTo(rawQ, q, positions[row], 64, theta, lane);
        for (int d = 64 + lane; d < 192; d += 32) q[d] = rawQ[d];
        if (head == 0) {
            auto destK = FastllmNaiveKVWriteRow{const_cast<void *>(cache[0]), FP8} + (128 + row) * 192;
            auto destV = FastllmNaiveKVWriteRow{const_cast<void *>(cache[1]), FP8} + (128 + row) * 128;
            for (int d = lane; d < 192; d += 32) destK[d] = key[d];
            for (int d = lane; d < 128; d += 32) destV[d] = value[d];
        }
    }
};

template <int MaxKeys, typename Length = int, bool Verify = false, int Threads = kSwaThreads, int OutputTile = kSwaOutputTile, bool Ring = false>
__global__ void AttentionShortDecode(const BF16 *q, FastllmNaiveKV k, FastllmNaiveKV v,
        const float *sink, BF16 *out, int heads, int kvHeads, int keyStride, const Length liveKeys) {
    constexpr bool localCandidates = std::is_same_v<Length, VerifySwaRing8Keys<false>> ||
                                     std::is_same_v<Length, VerifySwaRing8Keys<true>>;
    const BF16 *candidateKeys = nullptr, *candidateValues = nullptr;
    if constexpr (localCandidates) {
        __shared__ __align__(16) BF16 localKeys[8 * 192], localValues[8 * 128];
        liveKeys.Stage(localKeys, localValues);
        __syncthreads();
        candidateKeys = localKeys;
        candidateValues = localValues;
    }
    int keys = liveKeys;
    if constexpr (Verify) keys = min(VerifyCount(liveKeys, blockIdx.y), MaxKeys);
    // Handle inactive rows before binding KV or calculating the active-row
    // offsets, so padding does not extend their register lifetimes.
    if (keys <= 0) {
        const int row = (Verify || std::is_same_v<Length, BatchSwaKeys>) ? blockIdx.y : 0;
        if constexpr (localCandidates || std::is_same_v<Length, PackedSwaKeys>) {
            if (liveKeys.output.values && threadIdx.x < OutputTile) {
                const BF16 v[] = {__float2bfloat16(0.f)};
                fastllm_mxfp8::StoreGroup(liveKeys.output, row,
                    blockIdx.x * kSwaValueDim + blockIdx.z * OutputTile + threadIdx.x, v);
            }
        }
        if (threadIdx.x < OutputTile)
            out[((size_t)row * heads + blockIdx.x) * kSwaValueDim +
                blockIdx.z * OutputTile + threadIdx.x] = __float2bfloat16(0.f);
        return;
    }
    if constexpr (std::is_same_v<Length, PackedSwaKeys>) {
        const auto &cache = liveKeys.row;
        k = FastllmNaiveKV(cache.cache ? cache.cache[0] : cache.key, nullptr, 0, cache.fp8);
        v = FastllmNaiveKV(cache.cache ? cache.cache[1] : cache.value, nullptr, 0, cache.fp8);
    } else if constexpr (std::is_same_v<Length, BatchSwaKeys>) {
        const int row = blockIdx.y;
        q += (size_t)row * heads * kSwaQkDim;
        out += (size_t)row * heads * kSwaValueDim;
        const auto &cache = liveKeys.rows[row];
        k = FastllmNaiveKV(cache.cache ? cache.cache[0] : cache.key, nullptr, 0, cache.fp8);
        v = FastllmNaiveKV(cache.cache ? cache.cache[1] : cache.value, nullptr, 0, cache.fp8);
    }
    if constexpr (Verify) {
        const int row = blockIdx.y;
        q += (size_t)row * heads * kSwaQkDim;
        out += (size_t)row * heads * kSwaValueDim;
        if constexpr (MaxKeys == kSwaWindow && !Ring) {
            // Verification appends all rows before attention. Read each
            // causal window directly instead of copying it into scratch.
            const int end = (int)liveKeys + row;
            const int begin = max(0, end - kSwaWindow);
            k += (size_t)begin * keyStride;
            v += (size_t)begin * kvHeads * kSwaValueDim;
        }
    }
    int firstKey = 0, prefixEnd = 0;
    if constexpr (Ring) {
        if constexpr (Verify) {
            prefixEnd = *liveKeys.length - 1;
            firstKey = max(0, prefixEnd + (int)blockIdx.y + 1 - kSwaWindow);
        } else if constexpr (std::is_same_v<Length, BatchSwaKeys> || std::is_same_v<Length, PackedSwaKeys>)
            firstKey = max(0, liveKeys.Live(blockIdx.y) - kSwaWindow);
        else firstKey = max(0, *liveKeys.length - kSwaWindow);
    }
    __shared__ float scores[MaxKeys], scratch[kSwaThreads], maximum, denominator;
    __shared__ __align__(16) BF16 values[MaxKeys][OutputTile];
    int h = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    int kvHead = h / (heads / kvHeads), firstDim = blockIdx.z * OutputTile;
    auto cacheRow = [&](int slot) {
        const int row = firstKey + slot;
        if constexpr (std::is_same_v<Length, BatchSwaKeys>) {
            const auto &cache = liveKeys.rows[blockIdx.y];
            if (!cache.ring) return row;
            const int prefix = liveKeys.Live(blockIdx.y) - cache.verifyOffset - 1;
            return cache.verifyOffset >= 0 && row >= prefix
                ? kSwaWindow + row - prefix : row & (kSwaWindow - 1);
        }
        return Ring ? (Verify && row >= prefixEnd ? kSwaWindow + row - prefixEnd
                                                  : row & (kSwaWindow - 1)) : slot;
    };
    bool useAsyncV = false;
    if constexpr (localCandidates) {
        const FastllmNaiveKVRow history{liveKeys.cache[1], Length::fp8};
        for (int i = t; i < keys * (128 / 8); i += Threads) {
            const int slot = i / 16, col = (i % 16) * 8, physical = cacheRow(slot);
            *reinterpret_cast<uint4 *>(&values[slot][col]) = physical < 128
                ? (history + physical * 128 + col).Load8()
                : *reinterpret_cast<const uint4 *>(candidateValues + (physical - 128) * 128 + col);
        }
    } else if (v.fp8) {
        for (int i = t; i < keys * (OutputTile / 8); i += Threads) {
            int row = i / (OutputTile / 8), col = i % (OutputTile / 8) * 8;
            const int physical = cacheRow(row);
            *(uint4 *)&values[row][col] = (v.Row(physical, kvHeads * kSwaValueDim) +
                kvHead * kSwaValueDim + firstDim + col).Load8();
        }
    } else if (OutputTile % 8 == 0 && !v.pages && !v.fp4 &&
               ((uintptr_t)(v.base + v.offset) & 15) == 0) {
        const BF16 *vBase = v.base + v.offset + kvHead * kSwaValueDim + firstDim;
        const int vStride = kvHeads * kSwaValueDim;
        constexpr int tileVecs = OutputTile / 8;
        for (int i = t; i < keys * tileVecs; i += Threads) {
            const int row = i / tileVecs, col = (i % tileVecs) * 8;
            const BF16 *src = vBase + size_t(cacheRow(row)) * vStride + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&values[row][col]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
            *reinterpret_cast<uint4 *>(&values[row][col]) = *reinterpret_cast<const uint4 *>(src);
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        useAsyncV = true;
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    } else {
        for (int i = t; i < keys * OutputTile; i += Threads) {
            int row = i / OutputTile, col = i % OutputTile;
            const int physical = cacheRow(row);
            values[row][col] = v.Row(physical, kvHeads * kSwaValueDim)[kvHead * kSwaValueDim + firstDim + col];
        }
    }
    float query[kSwaQkDim / 32];
    #pragma unroll
    for (int i = 0; i < kSwaQkDim / 32; ++i) query[i] = (float)q[(size_t)h * kSwaQkDim + lane + i * 32];
    const bool directBf16K = !localCandidates && !k.fp8 && !k.fp4 && !k.pages;
    const BF16 *kBase = directBf16K ? reinterpret_cast<const BF16 *>(k.base) + k.offset : nullptr;
    for (int slot = warp; slot < keys; slot += Threads / 32) {
        const int physical = cacheRow(slot);
        float dot = 0;
        if constexpr (localCandidates) {
            const auto src = physical < 128 ? FastllmNaiveKVRow{liveKeys.cache[0], Length::fp8} + physical * 192
                : FastllmNaiveKVRow{candidateKeys + (physical - 128) * 192, false};
            #pragma unroll
            for (int i = 0; i < kSwaQkDim / 32; ++i) dot += query[i] * float(src[lane + i * 32]);
        } else if (directBf16K) {
            const BF16 *kRow = kBase + (size_t)physical * keyStride + kvHead * kSwaQkDim + lane;
            #pragma unroll
            for (int i = 0; i < kSwaQkDim / 32; ++i) dot += query[i] * float(__ldg(kRow + i * 32));
        } else {
            #pragma unroll
            for (int i = 0; i < kSwaQkDim / 32; ++i)
                dot += query[i] * k.Row(physical, keyStride).LoadFloat(kvHead * kSwaQkDim + lane + i * 32);
        }
        dot = WarpSum(dot);
        if (lane == 0) scores[slot] = RoundBF16(RoundBF16(dot) * rsqrtf((float)kSwaQkDim));
    }
    __syncthreads();
    float bias = sink ? sink[h] : -INFINITY;
    if constexpr (MaxKeys == 128) {
        // One warp reproduces the exact 256-lane softmax tree in registers,
        // eliminating 4 full-block barriers while V cp.async finishes in parallel.
        if (t < 32) {
            float vals[4];
            float m = bias;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = t + i * 32;
                vals[i] = slot < keys ? scores[slot] : -INFINITY;
                m = fmaxf(m, vals[i]);
            }
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            m = __shfl_sync(0xffffffffu, m, 0);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                vals[i] = t + i * 32 < keys ? expf(vals[i] - m) : 0.f;
            float firstVal = vals[0];
            if (t == 0 && sink) firstVal += expf(bias - m);
            float total = WarpSum((firstVal + vals[2]) + (vals[1] + vals[3]));
            total = __shfl_sync(0xffffffffu, total, 0);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (t + i * 32 < keys)
                    scores[t + i * 32] = total > 0 ? RoundBF16(vals[i] / total) : 0.f;
        }
    } else {
        if (t < kSwaThreads) scratch[t] = t < keys ? fmaxf(bias, scores[t]) : bias;
        __syncthreads();
        // Fold the first three stages of the original 256-lane tree into
        // warp-local work; separate scalars keep scratch reuse race-free.
        if (t < 32) {
            float a = fmaxf(scratch[t], scratch[t + 128]);
            float b = fmaxf(scratch[t + 64], scratch[t + 192]);
            float c = fmaxf(scratch[t + 32], scratch[t + 160]);
            float d = fmaxf(scratch[t + 96], scratch[t + 224]);
            float m = fmaxf(fmaxf(a, b), fmaxf(c, d));
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            if (t == 0) maximum = m;
        }
        __syncthreads();
        float probability = t < keys ? expf(scores[t] - maximum) : 0;
        float sum = probability;
        if (t == 0 && sink) sum += expf(bias - maximum);
        if (t < kSwaThreads) scratch[t] = sum;
        __syncthreads();
        if (t < 32) {
            float a = scratch[t] + scratch[t + 128];
            float b = scratch[t + 64] + scratch[t + 192];
            float c = scratch[t + 32] + scratch[t + 160];
            float d = scratch[t + 96] + scratch[t + 224];
            float total = WarpSum((a + b) + (c + d));
            if (t == 0) denominator = total;
        }
        __syncthreads();
        if (t < keys) scores[t] = denominator > 0 ? RoundBF16(probability / denominator) : 0;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (useAsyncV) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
    if (t < OutputTile) {
        float result = 0;
        if ((localCandidates || std::is_same_v<Length, PackedSwaKeys>) && keys == MaxKeys) {
            // Once the ring is full every slot is valid. Keep the original FMA order.
#pragma unroll 8
            for (int slot = 0; slot < MaxKeys; ++slot)
                result = fmaf(scores[slot], float(values[slot][t]), result);
        } else {
            const int full = keys & ~7;
            for (int first = 0; first < full; first += 8) {
                float p[8], value[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p[i] = scores[first + i];
                    value[i] = (float)values[first + i][t];
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) result += p[i] * value[i];
            }
            for (int slot = full; slot < keys; ++slot)
                result += scores[slot] * (float)values[slot][t];
        }
        const BF16 v[] = {__float2bfloat16(result)};
        out[(size_t)h * kSwaValueDim + firstDim + t] = v[0];
        if constexpr (localCandidates || std::is_same_v<Length, PackedSwaKeys>)
            if (liveKeys.output.values) fastllm_mxfp8::StoreGroup(liveKeys.output, blockIdx.y, h * kSwaValueDim + firstDim + t, v);
    }
}

#include "naive-n05-swa-core.cuh"
#include "naive-n05-swa-qkv-core.cuh"

bool NaiveSwaCoreEnabled() {
    static const bool enabled = fastllm_swa_settings::CoreEnabled();
    return enabled;
}

// Reuse a KV tile across four complete GQA heads without changing the
// scalar QK reduction, softmax tree or ordered PV accumulation. Small batches
// and devices without enough shared memory retain AttentionShortDecode.
template<int Groups> struct GroupedSwaStorage {
    __align__(16) BF16 key[128][200], value[128][128];
    float scores[Groups][128], scratch[Groups / 2][256];
    float maximum[Groups / 2], denominator[Groups / 2];
    int physical[128];
};
template<int Groups>
__global__ void GroupedSwaDecode(const BF16 *q, const float *sink, BF16 *out,
        int heads, int kvHeads, const BatchSwaKeys batch) {
    constexpr int Threads=Groups*128;
    const int t=threadIdx.x, row=blockIdx.y, firstHead=blockIdx.x*Groups;
    const auto &cache=batch.rows[row];
    const int length=batch.length?batch.length[row]:cache.length, count=min(length,128);
    if(count<=0) {
        for(int i=t;i<Groups*128;i+=Threads)out[((size_t)row*heads+firstHead)*128+i]=__float2bfloat16(0.f);
        return;
    }
    extern __shared__ __align__(16) unsigned char memory[];
    auto &s=*(GroupedSwaStorage<Groups>*)memory;
    const int kh=firstHead/(heads/kvHeads), first=max(0,length-128), prefix=length-cache.verifyOffset-1;
    if(t<128) {
        int logical=first+t;
        s.physical[t]=t<count?(cache.verifyOffset>=0&&logical>=prefix?128+logical-prefix:logical&127):-1;
    }
    __syncthreads();
    FastllmNaiveKV key(cache.cache?cache.cache[0]:cache.key,nullptr,0,cache.fp8);
    FastllmNaiveKV value(cache.cache?cache.cache[1]:cache.value,nullptr,0,cache.fp8);
    for(int i=t;i<128*24;i+=Threads) {
        int r=s.physical[i/24],d=i%24*8;
        naive_dsa_decode::Copy<false>(&s.key[i/24][d],key.Row(max(0,r),kvHeads*192)+kh*192+d,r>=0);
    }
    for(int i=t;i<128*16;i+=Threads) {
        int r=s.physical[i/16],d=i%16*8;
        naive_dsa_decode::Copy<false>(&s.value[i/16][d],value.Row(max(0,r),kvHeads*128)+kh*128+d,r>=0);
    }
    const int h=t/128,lane=t%32,warp=(t%128)/32;
    float qr[6];
    #pragma unroll
    for(int d=0;d<6;++d)qr[d]=float(q[((size_t)row*heads+firstHead+h)*192+lane+d*32]);
    __syncthreads();
    for(int i=warp;i<count;i+=4) {
        float dot=0;
        #pragma unroll
        for(int d=0;d<6;++d)dot=fmaf(qr[d],float(s.key[i][lane+d*32]),dot);
        dot=naive_dsa_decode::WarpSum(dot);
        if(!lane)s.scores[h][i]=RoundBF16(RoundBF16(dot)*rsqrtf(192.f));
    }
    __syncthreads();
    for(int wave=0;wave<2;++wave) {
        const int group=t/256,head=group+wave*(Groups/2);
        naive_dsa_decode::Normalize(s.scores[head],s.scores[head],sink,firstHead+head,count,
            s.scratch[group],s.maximum[group],s.denominator[group],t%256);
        __syncthreads();
    }
    float sum=0;
    for(int first=0;first<count;first+=8) {
        float p[8],v[8];
        #pragma unroll
        for(int i=0;i<8;++i)if(first+i<count) {
            p[i]=s.scores[h][first+i];v[i]=float(s.value[first+i][t%128]);
        }
        #pragma unroll
        for(int i=0;i<8;++i)if(first+i<count)sum=fmaf(p[i],v[i],sum);
    }
    out[((size_t)row*heads+firstHead+h)*128+t%128]=__float2bfloat16(sum);
}

// Dispatch by workload shape, independent of TP rank count. All variants retain
// the same QK/softmax/PV arithmetic; only the work assigned to each CTA changes.
static bool WideSwaOutputTile(int64_t work) {
    const int arch = FastllmCudaRuntimeArch();
    return (arch == 90 || arch == 120) && work >= 48;
}

template <bool Verify>
void LaunchShortAttention(const BF16 *q, FastllmNaiveKV k, FastllmNaiveKV v,
        const float *bias, BF16 *out, int rows, int heads, int kvHeads,
        int keyStride, DecodeKeys keys, bool sliding, bool ring = false) {
    if constexpr (!Verify) {
        if (NaiveSwaCoreEnabled() && FastllmCudaRuntimeArch() == 103 &&
            rows == 1 && sliding && ring && keys.window == 128 && keys.length &&
            ((heads == 8 && kvHeads == 1) || (heads == 16 && kvHeads == 2) ||
             (heads == 32 && kvHeads == 4)) &&
            keyStride == kvHeads * 192 && !k.pages && !v.pages &&
            !k.fp8 && !v.fp8 && !k.fp4 && !v.fp4 && k.base && v.base &&
            (reinterpret_cast<uintptr_t>(v.base + v.offset) & 15) == 0) {
            NaiveSwaAttentionBf16<><<<dim3(heads, 1, 4), 1024>>>(
                q, k.base + k.offset, v.base + v.offset, bias, out, keys.length, heads, kvHeads);
            return;
        }
    }
    int threads = kSwaThreads, tile = kSwaOutputTile;
    auto kernel = sliding ? AttentionShortDecode<kSwaWindow, DecodeKeys, Verify>
                          : AttentionShortDecode<256, DecodeKeys, Verify>;
    if (heads == 8 || heads == 16) {
        if constexpr (Verify) {
            if (rows == 8) {
                tile = 64;
                if (heads == 8) {
                    threads = 1024;
                    kernel = sliding ? AttentionShortDecode<kSwaWindow, DecodeKeys, true, 1024, 64>
                                     : AttentionShortDecode<256, DecodeKeys, true, 1024, 64>;
                } else {
                    threads = 512;
                    kernel = sliding ? AttentionShortDecode<kSwaWindow, DecodeKeys, true, 512, 64>
                                     : AttentionShortDecode<256, DecodeKeys, true, 512, 64>;
                }
            }
        } else {
            threads = 1024;
            kernel = sliding ? AttentionShortDecode<kSwaWindow, DecodeKeys, false, 1024>
                             : AttentionShortDecode<256, DecodeKeys, false, 1024>;
        }
    }
    if constexpr (Verify) {
        if (ring) {
            if (threads == 1024)
                kernel = AttentionShortDecode<kSwaWindow, DecodeKeys, true, 1024, 64, true>;
            else if (threads == 512)
                kernel = AttentionShortDecode<kSwaWindow, DecodeKeys, true, 512, 64, true>;
            else kernel = AttentionShortDecode<kSwaWindow, DecodeKeys, true, kSwaThreads, kSwaOutputTile, true>;
        }
    } else {
        if (ring) kernel = threads == 1024
            ? AttentionShortDecode<kSwaWindow, DecodeKeys, false, 1024, kSwaOutputTile, true>
            : AttentionShortDecode<kSwaWindow, DecodeKeys, false, kSwaThreads, kSwaOutputTile, true>;
    }
    if (sliding && WideSwaOutputTile((int64_t)rows * heads)) {
        // One CTA computes all V columns, avoiding four copies of QK and
        // softmax. Keep the same live-length and staged verification mapping.
        tile = kSwaValueDim;
        threads = (int64_t)rows * heads > 128 ? 512 : 1024;
        if (threads == 512)
            kernel = ring ? AttentionShortDecode<kSwaWindow, DecodeKeys, Verify, 512, 128, true>
                          : AttentionShortDecode<kSwaWindow, DecodeKeys, Verify, 512, 128>;
        else
            kernel = ring ? AttentionShortDecode<kSwaWindow, DecodeKeys, Verify, 1024, 128, true>
                          : AttentionShortDecode<kSwaWindow, DecodeKeys, Verify, 1024, 128>;
    }
    kernel<<<dim3(heads, rows, kSwaValueDim / tile), threads>>>(
        q, k, v, bias, out, heads, kvHeads, keyStride, keys);
}

__global__ void AttentionValues(const float *prob, FastllmNaiveKV v, const int *indices,
                                BF16 *out, int heads, int kvHeads, int dim,
                                int keys, int count, int past, int window, bool causal) {
    int query = blockIdx.y, h = blockIdx.x;
    int kvHead = h / (heads / kvHeads);
    const float *p = prob + ((size_t)query * heads + h) * count;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0;
        for (int slot = 0; slot < count; slot++) {
            int key = KeyIndex(indices, query, slot, count, past, window);
            if (key >= 0 && key < keys && (!causal || key <= past + query))
                sum += p[slot] * (float)v.Row(key, kvHeads * dim)[kvHead * dim + d];
        }
        out[((size_t)query * heads + h) * dim + d] = __float2bfloat16(sum);
    }
}

// Decode has just one query. Split its 2048 selected keys across CTAs so
// every thread accumulates one value column, then combine FP32 partial sums.
// Inputs/probability rounding and BF16 output are unchanged; the FP32 sum order
// differs from the serial fallback. Prefill and other shapes keep their paths.
template <typename Length = int>
__global__ void AttentionValuesDecodePartial(const float *prob, FastllmNaiveKV v,
        const int *indices, float *partial, int heads, int kvHeads,
        Length liveKeys, int past, bool causal) {
    int keys = liveKeys;
    constexpr int count = kDecodePVKeys, dim = kDecodePVValueDim;
    constexpr int parts = kDecodePVParts, slots = count / parts;
    int h = blockIdx.x, part = blockIdx.y, d = threadIdx.x;
    int kvHead = h / (heads / kvHeads);
    float sum = 0;
    for (int base = part * slots; base < (part + 1) * slots; base += 8) {
        float probabilities[8], values[8];
        bool valid[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int slot = base + i, key = indices ? indices[slot] : slot;
            valid[i] = key >= 0 && key < keys && (!causal || key <= past);
            probabilities[i] = prob[h * count + slot];
            values[i] = valid[i] ? (float)v.Row(key, kvHeads * dim)[kvHead * dim + d] : 0;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (valid[i]) sum = fmaf(probabilities[i], values[i], sum);
    }
    partial[(h * parts + part) * dim + d] = sum;
}

template<int HeadTile, typename Length = int, bool Verify = false>
__global__ void AttentionValuesDecodeGrouped(const float *prob, FastllmNaiveKV v,
        const int *indices, float *partial, int heads, int kvHeads,
        Length liveKeys, int past, bool causal) {
    constexpr int count = kDecodePVKeys, dim = kDecodePVValueDim;
    constexpr int parts = kDecodePVParts, slots = count / parts;
    if constexpr (Verify) {
        const int row = blockIdx.z;
        liveKeys.length += row;
        prob += (size_t)row * heads * count;
        indices += (size_t)row * count;
        partial += (size_t)row * heads * parts * dim;
        past = (int)liveKeys - 1;
    }
    int keys = liveKeys;
    int firstHead = blockIdx.x * HeadTile, part = blockIdx.y, d = threadIdx.x;
    int kvHead = firstHead / (heads / kvHeads);
    float sum[HeadTile] = {};
    for (int base = part * slots; base < (part + 1) * slots; base += 8) {
        float values[8];
        bool valid[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int key = indices ? indices[base + i] : base + i;
            valid[i] = key >= 0 && key < keys && (!causal || key <= past);
            values[i] = valid[i] ? (float)v.Row(key, kvHeads * dim)[kvHead * dim + d] : 0;
        }
        #pragma unroll
        for (int h = 0; h < HeadTile; ++h) {
            float probabilities[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                probabilities[i] = prob[(firstHead + h) * count + base + i];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                if (valid[i]) sum[h] = fmaf(probabilities[i], values[i], sum[h]);
        }
    }
    #pragma unroll
    for (int h = 0; h < HeadTile; ++h)
        partial[((firstHead + h) * parts + part) * dim + d] = sum[h];
}

// Sixteen Q heads share a 64-key by 64-column V tile. Each warp computes
// two heads; the existing 64-key partial sums and final reduction stay ordered.
template <typename Length = int>
__global__ void AttentionValuesDecodeShared(const float *prob, FastllmNaiveKV v,
        const int *indices, float *partial, int heads, int kvHeads,
        Length liveKeys, int past, bool causal) {
    int keys = liveKeys;
    constexpr int HeadTile = kDecodeSharedHeads, ValueTile = kDecodeValueTile, HeadsPerWarp = 2;
    constexpr int count = kDecodePVKeys, parts = kDecodePVParts, slots = count / parts;
    constexpr int dim = kDecodePVValueDim, columns = ValueTile / 32, threads = kDecodeSharedThreads;
    __shared__ __align__(16) BF16 values[slots][ValueTile];
    __shared__ int selected[slots];
    __shared__ float probabilities[HeadTile][slots];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int firstHead = blockIdx.x * HeadTile, part = blockIdx.y;
    int kvHead = firstHead / (heads / kvHeads), firstColumn = blockIdx.z * ValueTile;
    if (t < slots) {
        int key = indices ? indices[part * slots + t] : part * slots + t;
        selected[t] = key >= 0 && key < keys && (!causal || key <= past) ? key : -1;
    }
    for (int i = t; i < HeadTile * slots; i += threads)
        probabilities[i / slots][i % slots] = prob[(firstHead + i / slots) * count + part * slots + i % slots];
    __syncthreads();
    #pragma unroll
    for (int i = t; i < slots * (ValueTile / 8); i += threads) {
        int row = i / (ValueTile / 8), d = i % (ValueTile / 8) * 8, key = selected[row];
        *reinterpret_cast<uint4 *>(&values[row][d]) = key >= 0
            ? (v.Row(key, kvHeads * dim) + kvHead * dim + firstColumn + d).Load8()
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    float sums[HeadsPerWarp][columns] = {};
    for (int base = 0; base < slots; base += 8) {
        float valueTile[8][columns], probTile[HeadsPerWarp][8];
        bool valid[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            valid[i] = selected[base + i] >= 0;
            #pragma unroll
            for (int d = 0; d < columns; ++d)
                valueTile[i][d] = (float)values[base + i][lane * columns + d];
            #pragma unroll
            for (int h = 0; h < HeadsPerWarp; ++h) {
                int head = warp * HeadsPerWarp + h;
                probTile[h][i] = probabilities[head][base + i];
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (valid[i]) {
                #pragma unroll
                for (int h = 0; h < HeadsPerWarp; ++h) {
                    #pragma unroll
                    for (int d = 0; d < columns; ++d)
                        sums[h][d] = fmaf(probTile[h][i], valueTile[i][d], sums[h][d]);
                }
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        #pragma unroll
        for (int d = 0; d < columns; ++d)
            partial[((firstHead + warp * HeadsPerWarp + h) * parts + part) * dim + firstColumn + lane * columns + d] = sums[h][d];
    }
}

__global__ void AttentionValuesDecodeReduce(const float *partial, BF16 *out, int heads) {
    constexpr int dim = kDecodePVValueDim, parts = kDecodePVParts;
    partial += (size_t)blockIdx.y * heads * parts * dim;
    out += (size_t)blockIdx.y * heads * dim;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * dim) return;
    int h = i / dim, d = i % dim;
    float sum = 0;
    #pragma unroll
    for (int part = 0; part < parts; ++part)
        sum += partial[(h * parts + part) * dim + d];
    out[i] = __float2bfloat16(sum);
}

// Cooperatively stage a tile of V instead of issuing one dependent global
// load for each of 2048 slots. Output dimensions form separate CTAs; each
// output keeps exactly the original slot order and FP32 FMA accumulation.
template <typename Length = int, typename Count = int>
__global__ void AttentionValuesTiled(const float *prob, FastllmNaiveKV v,
        const int *indices, BF16 *out, int heads, int kvHeads, int dim,
        Length liveKeys, Count liveCount, int past, int window, bool causal) {
    int count = liveCount;
    int keys = liveKeys;
    __shared__ BF16 values[64][32];
    __shared__ float probabilities[64];
    __shared__ int selected[64];
    int h = blockIdx.x, query = blockIdx.y, t = threadIdx.x;
    int d = blockIdx.z * 32 + t, kvHead = h / (heads / kvHeads);
    float sum = 0;
    const float *p = prob + ((size_t)query * heads + h) * count;
    for (int first = 0; first < count; first += 64) {
        if (t < 64) {
            int slot = first + t;
            int key = slot < count ? KeyIndex(indices, query, slot, count, past, window) : -1;
            bool valid = key >= 0 && key < keys && (!causal || key <= past + query);
            selected[t] = valid ? key : -1;
            probabilities[t] = slot < count ? p[slot] : 0;
        }
        __syncthreads();
        for (int i = t; i < 64 * 32; i += 256) {
            int row = i / 32, col = blockIdx.z * 32 + i % 32;
            int key = selected[row];
            values[row][i % 32] = key >= 0 && col < dim
                ? v.Row(key, kvHeads * dim)[kvHead * dim + col] : __float2bfloat16(0);
        }
        __syncthreads();
        if (t < 32 && d < dim) {
            for (int row = 0; row < min(64, count - first); ++row)
                if (selected[row] >= 0) sum += probabilities[row] * (float)values[row][t];
        }
        __syncthreads();
    }
    if (t < 32 && d < dim) out[((size_t)query * heads + h) * dim + d] = __float2bfloat16(sum);
}

// Contiguous single-query KV needs neither an index tile nor a causal test
// per FMA. Narrow output tiles give small TP head counts more independent
// CTAs. Keep the original ascending-key FP32 accumulation and final BF16
// rounding; all staging is shared memory, with no global partial buffer.
template <int Columns>
__global__ void AttentionValuesDecodeDense(const float *prob, FastllmNaiveKV value,
        BF16 *output, const int *liveKeys, int capacity, int heads, int kvHeads) {
    constexpr int Dim = 128, Keys = 64;
    const int head = blockIdx.x, firstColumn = blockIdx.y * Columns;
    const int t = threadIdx.x, count = *liveKeys;
    const int validCount = min(count, capacity), kvHead = head / (heads / kvHeads);
    const float *p = prob + (size_t)head * count;
    __shared__ float probabilities[Keys];
    __shared__ BF16 values[Keys][Columns];
    float sum = 0.0f;
    for (int first = 0; first < validCount; first += Keys) {
        const int rows = min(Keys, validCount - first);
        if (t < rows) probabilities[t] = p[first + t];
        for (int i = t; i < rows * Columns; i += blockDim.x) {
            const int row = i / Columns, column = i % Columns;
            values[row][column] = value.Row(first + row, kvHeads * Dim)[kvHead * Dim + firstColumn + column];
        }
        __syncthreads();
        if (t < Columns) {
            for (int row = 0; row < rows; ++row)
                sum += probabilities[row] * (float)values[row][t];
        }
        __syncthreads();
    }
    if (t < Columns) output[(size_t)head * Dim + firstColumn + t] = __float2bfloat16(sum);
}
}

namespace {
// Q and K share the original 256-lane RMSNorm reduction and BF16 rounding.
// Each K CTA also writes its V head; separate CTAs own disjoint cache columns.
__device__ void DraftQKVNormRopeBody(const BF16 *raw, const float *qNorm,
        const float *kNorm, const float *positions, const int *live,
        BF16 *key, BF16 *value, BF16 *query, int heads, int kvHeads,
        int dim, int window, int past, float eps, float theta, int bx, int by, int bz, int gz) {
    const int head = bx, row = by, t = threadIdx.x;
    const bool isKey = head >= heads;
    const int h = isKey ? head - heads : head;
    const int qw = heads * dim, kw = kvHeads * dim, width = qw + 2 * kw;
    const BF16 *src = raw + (size_t)row * width + (isKey ? qw : 0) + h * dim;
    const float *norm = isKey ? kNorm : qNorm;
    __shared__ float sums[8];
    __shared__ BF16 normalized[256];
    float v = t < dim ? (float)src[t] : 0;
    float partial = WarpSum(v * v);
    if ((t & 31) == 0) sums[t / 32] = partial;
    __syncthreads();
    if (t < 32) {
        float total = WarpSum(t < 8 ? sums[t] : 0);
        if (t == 0) sums[0] = total;
    }
    __syncthreads();
    if (t < dim) normalized[t] = __float2bfloat16(RoundBF16(v * rsqrtf(sums[0] / dim + eps)) * norm[t]);
    __syncthreads();
    int base = live ? min(*live - 1, window - 1) : past;
    BF16 *dst = isKey ? key + (size_t)(base + row) * kw + h * dim
                     : query + (size_t)row * qw + h * dim;
    if (t < dim / 2) {
        float angle = positions[row] * powf(theta, -2.0f * t / dim);
        float c = RoundBF16(cosf(angle)), s = RoundBF16(sinf(angle));
        float a = (float)normalized[t], b = (float)normalized[t + dim / 2];
        dst[t] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
        dst[t + dim / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
    }
    if (isKey && t < dim)
        value[(size_t)(base + row) * kw + h * dim + t] = src[kw + t];
}
__global__ void DraftQKVNormRope(const BF16 *raw, const float *qNorm,
        const float *kNorm, const float *positions, const int *live,
        BF16 *key, BF16 *value, BF16 *query, int heads, int kvHeads,
        int dim, int window, int past, float eps, float theta) {
    DraftQKVNormRopeBody(raw, qNorm, kNorm, positions, live, key, value, query, heads, kvHeads, dim, window, past, eps, theta, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}

struct DraftBatchRow {
    const BF16 *input;
    BF16 *key, *value, *query;
    const float *positions;
    const int *live;
    float *scores;
    BF16 *output;
    bool shortAttention;
    const void *const *cacheTable;
};
__device__ DraftBatchRow ResolveDraftRow(DraftBatchRow r) {
    if (r.cacheTable) {
        r.key = (BF16 *)r.cacheTable[0];
        r.value = (BF16 *)r.cacheTable[1];
    }
    return r;
}
constexpr int kDraftBatchLimit = 32;
struct DraftBatch { DraftBatchRow rows[kDraftBatchLimit]; bool liveLengths = false; };
__device__ __forceinline__ DraftBatchRow DraftAttentionRow(const DraftBatch &batch, int index, int rows, int window) {
    auto row = ResolveDraftRow(batch.rows[index]);
    if (batch.liveLengths && row.cacheTable)
        row.shortAttention = DraftLength{row.live, window, rows} <= 256;
    return row;
}
static_assert(sizeof(DraftBatch) < 3900, "Draft descriptors exceed generic CUDA argument limit");
// Capture descriptors by value in a small upload node. Unlike a captured H2D
// copy this never retains a pointer to a temporary host vector. The consuming
// kernel sees one device array, independent of the kernel argument limit.
template<class Row, int Bytes> struct DescriptorChunk {
    static constexpr int count = std::min(256, Bytes / int(sizeof(Row)));
    Row rows[count];
};
template<class Row, int Bytes>
__global__ void UploadDescriptors(DescriptorChunk<Row, Bytes> chunk, Row *out, int count) {
    if (threadIdx.x < count) out[threadIdx.x] = chunk.rows[threadIdx.x];
}
template<class Row, int Bytes>
void UploadDescriptorChunks(const std::vector<Row> &rows, Row *out) {
    using Chunk = DescriptorChunk<Row, Bytes>;
    for (size_t first = 0; first < rows.size(); first += Chunk::count) {
        const int count = std::min<size_t>(Chunk::count, rows.size() - first);
        Chunk chunk{};
        std::copy_n(rows.begin() + first, count, chunk.rows);
        UploadDescriptors<<<1, 256, 0, cudaStreamPerThread>>>(chunk, out + first, count);
    }
}
template<class Row>
const Row *DeviceDescriptors(const std::vector<Row> &rows, fastllm::Data &storage) {
    Output(storage, fastllm::INT32, {int((rows.size() * sizeof(Row) + 3) / 4)});
    auto *out = (Row *)storage.cudaData;
#if CUDART_VERSION >= 12010 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    if (FastllmCudaRuntimeArch() >= 70) {
        UploadDescriptorChunks<Row, 32000>(rows, out);
        return out;
    }
#endif
    UploadDescriptorChunks<Row, 3900>(rows, out);
    return out;
}

bool DescriptorWorkspaceAliases(const fastllm::Data *workspace, const fastllm::Data &data) {
    return workspace && (workspace->isFake || workspace->multiDeviceData ||
        workspace == &data || (workspace->cudaData && workspace->cudaData == data.cudaData));
}
struct DeviceDraftBatch {
    const DraftBatchRow *rows;
    const uint64_t *cacheBindings = nullptr;
};
template<int N> struct BoundDraftBatch { DraftBatchRow rows[N]; };
template<int N>
BoundDraftBatch<N> BindDraftRows(const std::vector<DraftBatchRow> &rows, const fastllm::Data *bindings) {
    BoundDraftBatch<N> batch{};
    const auto *table = bindings ? static_cast<const void *const *>(bindings->cudaData) : nullptr;
    for (size_t i = 0; i < rows.size(); ++i) {
        batch.rows[i] = rows[i];
        if (table) batch.rows[i].cacheTable = table + 2 * i;
    }
    return batch;
}
// By-value kernel arguments must fit every target included in the fat binary.
constexpr bool kWideDraftKernelParams = [] {
#if CUDART_VERSION >= 12010 && defined(__CUDA_ARCH_LIST__)
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    for (int arch : targets) if (arch < 700) return false;
    return true;
#else
    return false;
#endif
}();

template<class Launch>
bool TryLaunchBoundDraftRows(int arch, const std::vector<DraftBatchRow> &rows,
                             const fastllm::Data *bindings, Launch launch) {
    if (arch < 90) return false;
    const size_t n = rows.size();
    if (n <= 2) launch(BindDraftRows<2>(rows, bindings));
    else if (n <= 4) launch(BindDraftRows<4>(rows, bindings));
    else if (n <= 8) launch(BindDraftRows<8>(rows, bindings));
    else if (n <= 16) launch(BindDraftRows<16>(rows, bindings));
    else if (n <= 32) launch(BindDraftRows<32>(rows, bindings));
    else if constexpr (kWideDraftKernelParams) {
        if (n <= 64) launch(BindDraftRows<64>(rows, bindings));
        else if (n <= 128) launch(BindDraftRows<128>(rows, bindings));
        else return false;
    } else return false;
    return true;
}
template<int N>
__device__ __forceinline__ DraftBatchRow DraftRow(const BoundDraftBatch<N> &batch, int index) {
    return ResolveDraftRow(batch.rows[index]);
}
// In a singleton graph the descriptor fits in the kernel arguments. Only
// the KV addresses change at replay and are read from the owner binding table.
__device__ __forceinline__ DraftBatchRow DraftRow(const DraftBatchRow &row, int) {
    return ResolveDraftRow(row);
}
__device__ __forceinline__ DraftBatchRow DraftRow(const DraftBatch &batch, int index) {
    return ResolveDraftRow(batch.rows[index]);
}
__device__ __forceinline__ DraftBatchRow DraftRow(const DeviceDraftBatch &batch, int index) {
    auto row = ResolveDraftRow(batch.rows[index]);
    if (batch.cacheBindings) {
        row.key = (BF16 *)batch.cacheBindings[index * 2];
        row.value = (BF16 *)batch.cacheBindings[index * 2 + 1];
    }
    return row;
}
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(USE_ROCM) && CUDART_VERSION >= 12010 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FASTLLM_DRAFT_GRID_CONST const __grid_constant__
#else
#define FASTLLM_DRAFT_GRID_CONST const
#endif
#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
// Reuse the existing FlashInfer device primitive with independent KV pointers.
// Request lengths are read on device so a captured graph remains reusable.
struct DraftFlashAttention : flashinfer::DefaultAttention<false, true, false, false> {
    template<class Params>
    __host__ __device__ DraftFlashAttention(const Params &p, unsigned batch, uint8_t *smem)
        : flashinfer::DefaultAttention<false, true, false, false>(p, batch, smem) {
        sm_scale_log2 = flashinfer::math::log2e;
    }
    REGISTER_LOGITS_TRANSFORM(p, logits, batch, qi, ki, qh, kh, {
        // Match the model's BF16 QK and scaling boundaries before softmax.
        return float(__float2bfloat16(float(__float2bfloat16(logits)) * p.sm_scale));
    })
};
using DraftFlashParams = flashinfer::SinglePrefillParams<BF16, BF16, BF16>;
using DraftFlashTraits = flashinfer::KernelTraits<flashinfer::MaskMode::kNone,
    64, 1, 2, 8, 8, 4, 1, flashinfer::PosEncodingMode::kNone,
    BF16, BF16, BF16, float, int, DraftFlashAttention, false>;
using DraftFlashWideKvTraits = flashinfer::KernelTraits<flashinfer::MaskMode::kNone,
    64, 1, 4, 8, 8, 4, 1, flashinfer::PosEncodingMode::kNone,
    BF16, BF16, BF16, float, int, DraftFlashAttention, false>;
using DraftFlashSmallTraits = flashinfer::KernelTraits<flashinfer::MaskMode::kNone,
    16, 1, 1, 8, 8, 1, 4, flashinfer::PosEncodingMode::kNone,
    BF16, BF16, BF16, float, int, DraftFlashAttention, false>;
using DraftFlashTinyTraits = flashinfer::KernelTraits<flashinfer::MaskMode::kNone,
    16, 1, 1, 8, 8, 1, 2, flashinfer::PosEncodingMode::kNone,
    BF16, BF16, BF16, float, int, DraftFlashAttention, false>;
template<class Batch, class Traits = DraftFlashTraits>
__global__ __launch_bounds__(128) void BatchDraftFlash(FASTLLM_DRAFT_GRID_CONST Batch batch, DraftFlashParams p) {
    const auto r = DraftRow(batch, blockIdx.y);
    if (!r.key || !r.value) return; // Padding has no KV and no published output.
    p.q = const_cast<BF16 *>(r.input); p.k = r.key; p.v = r.value; p.o = r.output;
    p.kv_len = min(*r.live - 1, p.window_left) + p.qo_len;
    extern __shared__ uint8_t smem[];
    auto &storage = *reinterpret_cast<typename Traits::SharedStorageSingle *>(smem);
    flashinfer::SinglePrefillWithKVCacheDevice<Traits>(p, storage,
        threadIdx, blockIdx.x, 0, blockIdx.z, 1, p.num_kv_heads);
}
template<class Batch, class Traits = DraftFlashTinyTraits>
__global__ __launch_bounds__(Traits::NUM_THREADS) void BatchDraftFlashSplitK(
        Batch batch, DraftFlashParams p, BF16 *tmpO, float *tmpLse, int numChunks) {
    const int req = blockIdx.y;
    const auto r = DraftRow(batch, req);
    if (!r.key || !r.value) return;
    const int qTile = blockIdx.x / numChunks;
    const int chunk = blockIdx.x % numChunks;
    p.kv_len = min(*r.live - 1, p.window_left) + p.qo_len;
    extern __shared__ uint8_t smem[];
    auto &storage = *reinterpret_cast<typename Traits::SharedStorageSingle *>(smem);
    // Short KV (< 128) runs unpartitioned directly into r.output on chunk 0,
    // preventing empty/underflow partitions and keeping zero-ULP parity on short prompts.
    if (p.kv_len < 128) {
        if (chunk != 0) return;
        p.q = const_cast<BF16 *>(r.input); p.k = r.key; p.v = r.value; p.o = r.output;
        p.lse = nullptr;
        p.partition_kv = false;
        flashinfer::SinglePrefillWithKVCacheDevice<Traits>(p, storage,
            threadIdx, qTile, 0, blockIdx.z, 1, p.num_kv_heads);
        return;
    }
    const size_t reqLseStride = size_t(p.qo_len) * numChunks * p.num_qo_heads;
    const size_t reqOStride = reqLseStride * 128;
    p.q = const_cast<BF16 *>(r.input); p.k = r.key; p.v = r.value;
    p.o = tmpO + req * reqOStride;
    p.lse = tmpLse + req * reqLseStride;
    p.partition_kv = true;
    flashinfer::SinglePrefillWithKVCacheDevice<Traits>(p, storage,
        threadIdx, qTile, chunk, blockIdx.z, numChunks, p.num_kv_heads);
}
template<class Batch, int Chunks>
__global__ __launch_bounds__(128) void MergeDraftFlash(
        Batch batch, const BF16 *tmpO, const float *tmpLse, int rows, int heads, int window) {
    const int req = blockIdx.y;
    const auto r = DraftRow(batch, req);
    if (!r.key || !r.value) return;
    if (min(*r.live - 1, window - 1) + rows < 128) return;
    const int warpGlobal = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warpGlobal >= rows * heads) return;
    const int qoIdx = warpGlobal / heads;
    const int head = warpGlobal % heads;
    const size_t reqLseStride = size_t(rows) * Chunks * heads;
    const size_t reqOStride = reqLseStride * 128;
    const float *lseBase = tmpLse + req * reqLseStride + size_t(qoIdx) * Chunks * heads + head;
    const BF16 *oBase = tmpO + req * reqOStride + (size_t(qoIdx) * Chunks * heads + head) * 128;

    float lses[Chunks];
    float maxLse = -1e30f;
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const float v = __ldg(lseBase + c * heads);
        lses[c] = v;
        maxLse = fmaxf(maxLse, v);
    }
    float sum = 0.0f;
    float w[Chunks];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const float wc = lses[c] > -1e30f ? exp2f(lses[c] - maxLse) : 0.0f;
        w[c] = wc;
        sum += wc;
    }
    const float invSum = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        if (w[c] > 0.0f) {
            const float wc = w[c] * invSum;
            const uint2 raw = *reinterpret_cast<const uint2 *>(oBase + size_t(c) * heads * 128 + lane * 4);
            const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.x);
            const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.y);
            const float2 f0 = __bfloat1622float2(p0);
            const float2 f1 = __bfloat1622float2(p1);
            acc0 += wc * f0.x; acc1 += wc * f0.y;
            acc2 += wc * f1.x; acc3 += wc * f1.y;
        }
    }
    const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(acc0, acc1));
    const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(acc2, acc3));
    uint2 outPacked;
    memcpy(&outPacked.x, &o0, 4);
    memcpy(&outPacked.y, &o1, 4);
    *reinterpret_cast<uint2 *>(r.output + size_t(warpGlobal) * 128 + lane * 4) = outPacked;
}
#endif

template<class Batch>
__global__ void BatchDraftQKV(FASTLLM_DRAFT_GRID_CONST Batch batch, const float *qNorm, const float *kNorm,
        int rows, int heads, int kvHeads, int dim, int window, float eps, float theta) {
    const auto r = DraftRow(batch, blockIdx.y / rows);
    if (!r.key || !r.value) return;
    DraftQKVNormRopeBody(r.input, qNorm, kNorm, r.positions, r.live,
        r.key, r.value, r.query, heads, kvHeads, dim, window, 0, eps, theta,
        blockIdx.x, blockIdx.y % rows, 0, 1);
}
// Token-per-CTA vectorized Draft QKV RMSNorm + RoPE for head_dim == 128.
// Computes RoPE cos/sin once per token (36x less trig) and runs warp-level
// RMSNorm + RoPE + coalesced bf16x2 I/O with zero intra-head barriers.
template<class Batch>
__global__ void BatchDraftQKV128(FASTLLM_DRAFT_GRID_CONST Batch batch, const float *__restrict__ qNorm,
        const float *__restrict__ kNorm, int rows, int heads, int kvHeads, int window, float eps, float theta) {
    const int tokenIdx = blockIdx.x;
    const auto r = DraftRow(batch, tokenIdx / rows);
    if (!r.key || !r.value) return;
    const int row = tokenIdx % rows;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float cosine[64], sine[64], sQNorm[128], sKNorm[128];
    if (t < 64) {
        const float angle = r.positions[row] * powf(theta, -2.0f * t / 128.0f);
        cosine[t] = RoundBF16(cosf(angle));
        sine[t] = RoundBF16(sinf(angle));
    }
    if (t < 128) {
        sQNorm[t] = qNorm[t];
        sKNorm[t] = kNorm[t];
    }
    __syncthreads();
    const int totalHeads = heads + kvHeads;
    const int numWarps = blockDim.x >> 5;
    const int qw = heads * 128, kw = kvHeads * 128, width = qw + 2 * kw;
    const int base = r.live ? min(*r.live - 1, window - 1) : 0;
    const BF16 *rowRaw = r.input + (size_t)row * width;
    const int d0 = lane * 2, d1 = lane * 2 + 64;
    const float c0 = cosine[d0], s0 = sine[d0];
    const float c1 = cosine[d0 + 1], s1 = sine[d0 + 1];
    for (int head = blockIdx.y * numWarps + warp; head < totalHeads; head += gridDim.y * numWarps) {
        const bool isKey = head >= heads;
        const int h = isKey ? head - heads : head;
        const BF16 *src = rowRaw + (isKey ? qw : 0) + h * 128;
        const float *norm = isKey ? sKNorm : sQNorm;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + d0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + d1));
        // A half warp holds 32 adjacent values. Reduce even and odd lanes
        // separately to reproduce DraftQKVNormRopeBody's four warp sums.
        float x0 = f0.x * f0.x, y0 = f0.y * f0.y;
        float x1 = f1.x * f1.x, y1 = f1.y * f1.y;
        #pragma unroll
        for (int delta = 8; delta; delta >>= 1) {
            x0 += __shfl_down_sync(0xffffffffu, x0, delta, 16);
            y0 += __shfl_down_sync(0xffffffffu, y0, delta, 16);
            x1 += __shfl_down_sync(0xffffffffu, x1, delta, 16);
            y1 += __shfl_down_sync(0xffffffffu, y1, delta, 16);
        }
        float ss = (x0 + y0) + (x1 + y1);
        ss += __shfl_down_sync(0xffffffffu, ss, 16);
        const float inv = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / 128.0f + eps);
        const float a0 = (float)__float2bfloat16(RoundBF16(f0.x * inv) * norm[d0]);
        const float a1 = (float)__float2bfloat16(RoundBF16(f0.y * inv) * norm[d0 + 1]);
        const float b0 = (float)__float2bfloat16(RoundBF16(f1.x * inv) * norm[d1]);
        const float b1 = (float)__float2bfloat16(RoundBF16(f1.y * inv) * norm[d1 + 1]);
        const __nv_bfloat162 loOut = __halves2bfloat162(
            __float2bfloat16(RoundBF16(a0 * c0) - RoundBF16(b0 * s0)),
            __float2bfloat16(RoundBF16(a1 * c1) - RoundBF16(b1 * s1)));
        const __nv_bfloat162 hiOut = __halves2bfloat162(
            __float2bfloat16(RoundBF16(b0 * c0) + RoundBF16(a0 * s0)),
            __float2bfloat16(RoundBF16(b1 * c1) + RoundBF16(a1 * s1)));
        BF16 *dst = isKey ? r.key + (size_t)(base + row) * kw + h * 128
                          : r.query + (size_t)row * qw + h * 128;
        *reinterpret_cast<__nv_bfloat162 *>(dst + d0) = loOut;
        *reinterpret_cast<__nv_bfloat162 *>(dst + d1) = hiOut;
        if (isKey) {
            BF16 *vdst = r.value + (size_t)(base + row) * kw + h * 128;
            *reinterpret_cast<__nv_bfloat162 *>(vdst + d0) = *reinterpret_cast<const __nv_bfloat162 *>(src + kw + d0);
            *reinterpret_cast<__nv_bfloat162 *>(vdst + d1) = *reinterpret_cast<const __nv_bfloat162 *>(src + kw + d1);
        }
    }
}
__global__ void BatchDraftShort(DraftBatch batch, int rows, int heads, int kvHeads, int dim, int window) {
    const auto r = DraftAttentionRow(batch, blockIdx.y / rows, rows, window);
    if (!r.shortAttention) return;
    DraftLength keys{r.live, window, rows}, past{r.live, window, 0};
    AttentionShortBody(r.input, FastllmNaiveKV(r.key), FastllmNaiveKV(r.value), nullptr, nullptr,
        r.output, heads, kvHeads, dim, dim, kvHeads * dim, keys, 256, past, window, false,
        blockIdx.x, blockIdx.y % rows, 0, 1);
}
template <int MaxDim, int KeyTile = 0, bool Hopper = false>
__global__ void BatchDraftScores(DraftBatch batch, int rows, int heads, int kvHeads, int dim, int window) {
    const auto r = DraftAttentionRow(batch, blockIdx.y / rows, rows, window);
    if (r.shortAttention) return;
    DraftLength keys{r.live, window, rows}, past{r.live, window, 0};
    if constexpr (Hopper)
        DraftAttentionScoresBody(r.input, FastllmNaiveKV(r.key), r.scores, heads, kvHeads,
            keys, past, window, blockIdx.x, blockIdx.y % rows, blockIdx.z, gridDim.z);
    else
        AttentionScoresPrefillBody<MaxDim, DraftLength, DraftLength, KeyTile>(r.input,
            FastllmNaiveKV(r.key), nullptr, r.scores, heads, kvHeads, dim, kvHeads * dim,
            keys, keys, past, window, false, blockIdx.x, blockIdx.y % rows, blockIdx.z, gridDim.z);
}
// One query/head per Y/X coordinate. The same captured grid handles both
// sides of the short-KV threshold without launching an inactive short pass.
__global__ void DraftScoresOrShort7(DraftBatch batch) {
    constexpr int rows = 7, heads = 4, dim = 128, window = 1024;
    const auto r = DraftAttentionRow(batch, 0, rows, window);
    DraftLength keys{r.live, window, rows}, past{r.live, window, 0};
    if (r.shortAttention) {
        if (blockIdx.z == 0)
            AttentionShortBody(r.input, FastllmNaiveKV(r.key), FastllmNaiveKV(r.value), nullptr, nullptr,
                r.output, heads, 1, dim, dim, dim, keys, 256, past, window, false,
                blockIdx.x, blockIdx.y, 0, 1);
    } else if (threadIdx.x < 128) {
        AttentionScoresPrefillBody<dim, DraftLength, DraftLength, 64>(r.input, FastllmNaiveKV(r.key),
            nullptr, r.scores, heads, 1, dim, dim, keys, keys, past, window, false,
            blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
    }
}

__global__ void DraftSoftmaxValues7(DraftBatch batch) {
    constexpr int rows = 7, heads = 4, dim = 128, window = 1024;
    const auto r = DraftAttentionRow(batch, 0, rows, window);
    if (r.shortAttention) return;
    DraftLength keys{r.live, window, rows}, past{r.live, window, 0};
    const int count = keys;
    const int row = blockIdx.y * heads + blockIdx.x;
    __shared__ float prob[window + rows - 1];
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        prob[i] = r.scores[row * count + i];
    __syncthreads();
    AttentionSoftmaxBody(prob, nullptr, 1, count, 0, 0, 0, 1);
    __syncthreads();
    DraftAttentionValuesBody<16>(nullptr, FastllmNaiveKV(r.value), r.output, heads, 1, dim,
        keys, past, window, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, prob);
}

__global__ void BatchDraftSoftmax(DraftBatch batch, int rows, int heads, int window) {
    const auto r = DraftAttentionRow(batch, blockIdx.y, rows, window);
    if (r.shortAttention) return;
    AttentionSoftmaxBody(r.scores, nullptr, heads, DraftLength{r.live, window, rows}, blockIdx.x, 0, 0, 1);
}
template <int Columns = 16, int Padding = 8, bool Generic = false, int HeadTile = 1>
__global__ void BatchDraftValues(DraftBatch batch, int rows, int heads, int kvHeads, int dim, int window) {
    const auto r = DraftAttentionRow(batch, blockIdx.y / rows, rows, window);
    if (r.shortAttention) return;
    DraftLength keys{r.live, window, rows}, past{r.live, window, 0};
    if constexpr (Generic)
        AttentionValuesPrefillBody(r.scores, FastllmNaiveKV(r.value), nullptr, r.output,
            heads, kvHeads, dim, keys, keys, past, window, false,
            blockIdx.x, blockIdx.y % rows, blockIdx.z, gridDim.z);
    else
        DraftAttentionValuesBody<Columns, Padding, HeadTile>(r.scores, FastllmNaiveKV(r.value), r.output,
            heads, kvHeads, dim, keys, past, window, blockIdx.x, blockIdx.y % rows, blockIdx.z, gridDim.z);
}
__global__ void DraftRoundedSwiGLU(const BF16 *input, BF16 *output, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int at = (i / width) * 2 * width + i % width;
    float gate = (float)input[at], up = (float)input[at + width];
    output[i] = __float2bfloat16(RoundBF16(gate / (1.0f + expf(-gate))) * up);
}
bool DraftDense(const fastllm::Data &x, fastllm::DataType type, int device = -1) {
    if (x.dataType != type || x.dataDevice != fastllm::DataDevice::CUDA ||
        x.multiDeviceData || x.dataDeviceIds.size() != 1 ||
        x.dataDeviceIds[0] != (device < 0 ? FastllmCudaGetDevice() : device) ||
        !x.cudaData || x.dims.empty() || x.strides.size() != x.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = (int)x.dims.size() - 1; i >= 0; --i) {
        if (x.dims[i] <= 0 || x.strides[i] != stride) return false;
        stride *= x.dims[i];
    }
    return true;
}
}

bool FastllmCudaNaiveDraftKVProject(const fastllm::Data &input,
        const std::vector<const fastllm::Data *> &weights,
        fastllm::Data &output, fastllm::Data &pointers) {
    using namespace fastllm;
    if (!DraftDense(input, BFLOAT16) || input.dims.size() != 3 || input.dims[0] != 1 ||
        weights.empty() || weights.size() > INT_MAX / (3 * sizeof(void *) / sizeof(int)) ||
        &output == &pointers || output.isFake || pointers.isFake ||
        output.multiDeviceData || pointers.multiDeviceData ||
        (output.cudaData && output.cudaData == pointers.cudaData)) return false;
    auto aliases = [&](const Data &x) {
        return &x == &output || &x == &pointers || (x.cudaData &&
            (x.cudaData == output.cudaData || x.cudaData == pointers.cudaData));
    };
    if (aliases(input)) return false;
    const int rows = input.dims[1], inner = input.dims[2], layers = weights.size();
    int columns = 0;
    for (const Data *weight : weights) {
        if (!weight || !DraftDense(*weight, BFLOAT16) || aliases(*weight) ||
            weight->dims.size() != 2 || weight->dims[1] != inner ||
            (columns && weight->dims[0] != columns)) return false;
        columns = weight->dims[0];
    }
    Output(output, BFLOAT16, {layers, rows, columns});
    Output(pointers, INT32, {layers * 3 * (int)(sizeof(void *) / sizeof(int))});
    auto table = (void **)pointers.cudaData;
    // Tiny pointer tables are constructed on the current stream. No pageable
    // H2D copy, global pointer cache, or weight-lifetime assumption is needed.
    for (int first = 0; first < layers; first += kDraftKVLayersPerLaunch) {
        DraftKVWeights addresses{};
        int count = std::min(kDraftKVLayersPerLaunch, layers - first);
        for (int i = 0; i < count; ++i) addresses.data[i] = weights[first + i]->cudaData;
        DraftKVPointerTable<<<1, 128, 0, cudaStreamPerThread>>>(addresses, input.cudaData,
            (BF16 *)output.cudaData, table, first, count, layers, (size_t)rows * columns);
    }
    CheckLaunch();
    const float alpha = 1, beta = 0;
    return cublasGemmBatchedEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        columns, rows, inner, &alpha, (const void *const *)table, CUDA_R_16BF, inner,
        (const void *const *)(table + layers), CUDA_R_16BF, inner, &beta,
        (void *const *)(table + 2 * layers), CUDA_R_16BF, columns, layers,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

static bool PrepareDraftQKV(const fastllm::Data &raw,
        const fastllm::Data &qNorm, const fastllm::Data &kNorm,
        const fastllm::Data &positions, const fastllm::Data &liveKeys,
        fastllm::Data &key, fastllm::Data &value, fastllm::Data &query,
        int heads, int kvHeads, int dim, int window, float eps, float theta) {
    using namespace fastllm;
    if (heads <= 0 || kvHeads <= 0 || heads % kvHeads || dim <= 0 || dim > 256 || dim % 2 ||
        window <= 1 || !std::isfinite(eps) || eps < 0 || !std::isfinite(theta) || theta <= 0 ||
        (int64_t)(heads + 2LL * kvHeads) * dim > INT_MAX ||
        !DraftDense(raw, BFLOAT16) || raw.dims.size() != 3 || raw.dims[0] != 1 ||
        raw.dims[2] != (heads + 2 * kvHeads) * dim ||
        !DraftDense(qNorm, FLOAT32) || qNorm.dims != std::vector<int>{dim} ||
        !DraftDense(kNorm, FLOAT32) || kNorm.dims != std::vector<int>{dim} ||
        !DraftDense(positions, FLOAT32) || positions.Count(0) != raw.dims[1]) return false;
    const int rows = raw.dims[1], width = kvHeads * dim;
    const bool dynamic = !liveKeys.dims.empty();
    if (dynamic && (!DraftDense(liveKeys, INT32) || liveKeys.Count(0) != 1)) return false;
    if (key.dims != value.dims || key.dims.size() != 3 || key.dims[0] != 1 ||
        key.dims[1] < 0 || key.dims[2] != width) return false;
    int64_t needed = (dynamic ? window - 1 : key.dims[1]) + (int64_t)rows;
    for (const Data *cache : {&key, &value}) {
        if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
            cache->multiDeviceData || cache->dataDeviceIds != raw.dataDeviceIds || !cache->cudaData ||
            cache->expansionDims.size() != 3 || cache->expansionDims[0] != 1 ||
            cache->expansionDims[1] < needed || cache->expansionDims[2] != width ||
            cache->strides.size() != 3 || cache->strides[1] != width || cache->strides[2] != 1) return false;
    }
    for (const Data *src : {&raw, &qNorm, &kNorm, &positions, &liveKeys, (const Data *)&key, (const Data *)&value})
        if (&query == src || (query.cudaData && query.cudaData == src->cudaData)) return false;
    if (raw.cudaData == key.cudaData || raw.cudaData == value.cudaData || key.cudaData == value.cudaData) return false;
    return true;
}

bool FastllmCudaNaiveDraftQKV(const fastllm::Data &raw,
        const fastllm::Data &qNorm, const fastllm::Data &kNorm,
        const fastllm::Data &positions, const fastllm::Data &liveKeys,
        fastllm::Data &key, fastllm::Data &value, fastllm::Data &query,
        int heads, int kvHeads, int dim, int window, float eps, float theta) {
    if (!PrepareDraftQKV(raw, qNorm, kNorm, positions, liveKeys, key, value, query,
            heads, kvHeads, dim, window, eps, theta)) return false;
    using namespace fastllm;
    const int rows = raw.dims[1];
    const bool dynamic = !liveKeys.dims.empty();
    Output(query, BFLOAT16, {1, rows, heads * dim});
    DraftQKVNormRope<<<dim3(heads + kvHeads, rows), 256, 0, cudaStreamPerThread>>>(
        (const BF16 *)raw.cudaData, (const float *)qNorm.cudaData, (const float *)kNorm.cudaData,
        (const float *)positions.cudaData, dynamic ? (const int *)liveKeys.cudaData : nullptr,
        (BF16 *)key.cudaData, (BF16 *)value.cudaData, (BF16 *)query.cudaData,
        heads, kvHeads, dim, window, key.dims[1], eps, theta);
    CheckLaunch();
    return true;
}

bool FastllmCudaNaiveDraftCacheBindingsSupported(int count, int rows,
        int heads, int kvHeads, int dim, int window) {
#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
    return count > 0 && rows > 1 && rows < 32 && heads > 0 && kvHeads > 0 &&
        heads % kvHeads == 0 && heads / kvHeads <= 32 && dim == 128 && window >= rows &&
        (count == 1 ? BulkKernelSupported(BatchDraftFlash<DraftBatchRow>, sizeof(DraftFlashTraits::SharedStorageSingle), 80) :
                      BulkKernelSupported(BatchDraftFlash<DeviceDraftBatch>, sizeof(DraftFlashTraits::SharedStorageSingle), 80));
#else
    return false;
#endif
}

bool FastllmCudaNaiveBatchDraftQKV(const fastllm::Data &raw,
        const fastllm::Data &qNorm, const fastllm::Data &kNorm,
        const std::vector<FastllmNaiveDraftRow> &requests, fastllm::Data &query,
        int heads, int kvHeads, int dim, int window, float eps, float theta,
        fastllm::Data *descriptorsWorkspace, const fastllm::Data *cacheBindings) {
    using namespace fastllm;
    const int count = requests.size();
    if (!count || !DraftDense(raw, BFLOAT16) || raw.dims.size() != 3 ||
        raw.dims[0] != 1 || raw.dims[1] % count) return false;
    const int rows = raw.dims[1] / count;
    if (cacheBindings && (!descriptorsWorkspace || !DraftDense(*cacheBindings, INT32) ||
        cacheBindings->dataDeviceIds != raw.dataDeviceIds ||
        cacheBindings->dims != std::vector<int>({count, 4}) ||
        DescriptorWorkspaceAliases(descriptorsWorkspace, *cacheBindings))) return false;
    for (const auto *data : {&raw, &qNorm, &kNorm, (const Data *)&query})
        if (DescriptorWorkspaceAliases(descriptorsWorkspace, *data)) return false;
    std::vector<DraftBatchRow> descriptors;
    for (int i = 0; i < count; ++i) {
        const auto &r = requests[i];
        if (!r.key || !r.value || !r.positions || !r.liveKeys || !DraftDense(*r.liveKeys, INT32)) return false;
        for (const auto *data : {(const Data *)r.key, (const Data *)r.value, r.positions, r.liveKeys})
            if (DescriptorWorkspaceAliases(descriptorsWorkspace, *data)) return false;
        Data part; part.Resize({1, rows, raw.dims[2]});
        part.FakeFrom(raw, (size_t)i * rows * raw.dims[2] * raw.unitSize);
        if (!PrepareDraftQKV(part, qNorm, kNorm, *r.positions, *r.liveKeys, *r.key, *r.value,
                query, heads, kvHeads, dim, window, eps, theta)) return false;
        descriptors.push_back({(const BF16 *)part.cudaData, (BF16 *)r.key->cudaData,
            (BF16 *)r.value->cudaData, nullptr, (const float *)r.positions->cudaData,
            (const int *)r.liveKeys->cudaData, nullptr, nullptr, r.shortAttention, r.cacheTable});
    }
    Output(query, BFLOAT16, {1, raw.dims[1], heads * dim});
    for (int i = 0; i < count; ++i) descriptors[i].query = (BF16 *)query.cudaData + (size_t)i * rows * heads * dim;
    const bool fastQkv128 = dim == 128 && (((uintptr_t)raw.cudaData | (uintptr_t)query.cudaData) & 3) == 0;
    auto launchQkv = [&](auto batch, int nReq) {
        if (fastQkv128) {
            const int totalTokens = rows * nReq;
            const int splitY = (totalTokens < 96 && heads + kvHeads >= 16) ? 2 : 1;
            const int threads = splitY == 2 ? 128 : 256;
            BatchDraftQKV128<<<dim3(totalTokens, splitY), threads, 0, cudaStreamPerThread>>>(batch,
                (const float *)qNorm.cudaData, (const float *)kNorm.cudaData,
                rows, heads, kvHeads, window, eps, theta);
        } else {
            BatchDraftQKV<<<dim3(heads + kvHeads, rows * nReq), 256, 0, cudaStreamPerThread>>>(batch,
                (const float *)qNorm.cudaData, (const float *)kNorm.cudaData,
                rows, heads, kvHeads, dim, window, eps, theta);
        }
    };
    if (descriptorsWorkspace && (count > kDraftBatchLimit || cacheBindings)) {
        const int arch = FastllmCudaRuntimeArch();
        if (count == 1 && cacheBindings) {
            auto row = descriptors.front();
            row.cacheTable = static_cast<const void *const *>(cacheBindings->cudaData);
            launchQkv(row, 1);
        } else if (!TryLaunchBoundDraftRows(arch, descriptors, cacheBindings, [&](auto batch) { launchQkv(batch, count); })) {
            DeviceDraftBatch batch{DeviceDescriptors(descriptors, *descriptorsWorkspace),
                cacheBindings ? (const uint64_t *)cacheBindings->cudaData : nullptr};
            launchQkv(batch, count);
        }
        CheckLaunch();
        return true;
    }
    for (int first = 0; first < count; first += kDraftBatchLimit) {
        const int n = std::min(kDraftBatchLimit, count - first);
        DraftBatch batch{}; std::copy_n(descriptors.begin() + first, n, batch.rows);
        launchQkv(batch, n);
    }
    CheckLaunch();
    return true;
}

bool FastllmCudaNaiveBatchDraftAttention(const fastllm::Data &query,
        const std::vector<FastllmNaiveDraftRow> &requests,
        int heads, int kvHeads, int dim, int window, fastllm::Data &scores, fastllm::Data &output,
        const fastllm::Data *cacheBindings) {
    using namespace fastllm;
    const int count = requests.size();
    if (!count || heads <= 0 || kvHeads <= 0 || heads % kvHeads || dim <= 0 || dim > 256 || dim % 4 || window < 2 ||
        !DraftDense(query, BFLOAT16) || query.dims.size() != 3 || query.dims[0] != 1 ||
        query.dims[1] % count || query.dims[2] != heads * dim) return false;
    const int rows = query.dims[1] / count, capacity = window + rows - 1;
    if (rows <= 1 || rows >= 32) return false;
    const bool fused = (cacheBindings || count >= 8) && FastllmCudaNaiveDraftCacheBindingsSupported(count, rows, heads, kvHeads, dim, window);
    if (cacheBindings && (!fused || !DraftDense(*cacheBindings, INT32) ||
        cacheBindings->dataDeviceIds != query.dataDeviceIds ||
        cacheBindings->dims != std::vector<int>({count, 4}) ||
        DescriptorWorkspaceAliases(&scores, *cacheBindings) ||
        DescriptorWorkspaceAliases(&output, *cacheBindings))) return false;
    std::vector<DraftBatchRow> descriptors;
    for (int i = 0; i < count; ++i) {
        const auto &r = requests[i];
        if (!r.key || !r.value || !r.liveKeys || !DraftDense(*r.liveKeys, INT32) || r.liveKeys->Count(0) != 1) return false;
        for (const Data *cache : {r.key, r.value}) {
            if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
                cache->dataDeviceIds != query.dataDeviceIds || !cache->cudaData || cache->isPagedKVCache ||
                cache->multiDeviceData || cache->dims.size() != 3 || cache->dims[0] != 1 ||
                cache->dims[2] != kvHeads * dim || cache->expansionDims.size() != 3 ||
                cache->expansionDims[1] < capacity || cache->strides[1] != kvHeads * dim || cache->strides[2] != 1)
                return false;
        }
        descriptors.push_back({(const BF16 *)query.cudaData + (size_t)i * rows * heads * dim,
            (BF16 *)r.key->cudaData, (BF16 *)r.value->cudaData, nullptr, nullptr,
            (const int *)r.liveKeys->cudaData, nullptr, nullptr, r.shortAttention, r.cacheTable});
    }
    Output(output, BFLOAT16, query.dims);

#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
    if (fused) {
        constexpr size_t shared = sizeof(DraftFlashTraits::SharedStorageSingle);
        static_assert(shared <= 49152 && !DraftFlashTraits::IsInvalid());
        DraftFlashParams params(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            heads, kvHeads, rows, capacity, heads * dim, dim, kvHeads * dim, dim,
            dim, window - 1, 0.f, 1.f / sqrtf(float(dim)), 1.f, 10000.f);
        for (int i = 0; i < count; ++i)
            descriptors[i].output = (BF16 *)output.cudaData + (size_t)i * rows * heads * dim;
        const dim3 grid((rows * (heads / kvHeads) + 63) / 64, count, kvHeads), block(32, 4, 1);
        auto launchBound = [&](auto batch) {
            // Tile the packed query rows across CTAs for low-parallelism owner graphs.
            constexpr size_t smallShared = sizeof(DraftFlashSmallTraits::SharedStorageSingle);
            constexpr size_t tinyShared = sizeof(DraftFlashTinyTraits::SharedStorageSingle);
            static_assert(!DraftFlashSmallTraits::IsInvalid() && !DraftFlashTinyTraits::IsInvalid());
            const int packedRows = rows * (heads / kvHeads);
            const bool canSplitK = cacheBindings && count <= 2 && rows <= 16 && dim == 128 &&
                kvHeads <= 8 && packedRows > 16 && packedRows <= 64 && window >= 256 &&
                !DescriptorWorkspaceAliases(&scores, query) && !DescriptorWorkspaceAliases(&scores, output) &&
                BulkKernelSupported(BatchDraftFlashSplitK<decltype(batch), DraftFlashTinyTraits>, tinyShared, 80);
            if (canSplitK) {
                const int numChunks = count == 1 ? 8 : 4;
                const size_t lseElems = size_t(count) * rows * numChunks * heads;
                const size_t oInts = ((lseElems * 128 * sizeof(BF16) + 15) / 16) * 4;
                Output(scores, INT32, {int(oInts + lseElems)});
                auto *tmpO = reinterpret_cast<BF16 *>(scores.cudaData);
                auto *tmpLse = reinterpret_cast<float *>(reinterpret_cast<int *>(scores.cudaData) + oInts);
                const int qTiles = (packedRows + 15) / 16;
                BatchDraftFlashSplitK<decltype(batch), DraftFlashTinyTraits><<<dim3(qTiles * numChunks, count, kvHeads),
                    dim3(32, 1, 2), tinyShared, cudaStreamPerThread>>>(batch, params, tmpO, tmpLse, numChunks);
                if (numChunks == 8) {
                    MergeDraftFlash<decltype(batch), 8><<<dim3((rows * heads + 3) / 4, count), 128, 0, cudaStreamPerThread>>>(
                        batch, tmpO, tmpLse, rows, heads, window);
                } else {
                    MergeDraftFlash<decltype(batch), 4><<<dim3((rows * heads + 3) / 4, count), 128, 0, cudaStreamPerThread>>>(
                        batch, tmpO, tmpLse, rows, heads, window);
                }
            } else if (kvHeads <= 8 && count * kvHeads < 56 && packedRows > 16 && packedRows <= 64 && window >= 256 &&
                BulkKernelSupported(BatchDraftFlash<decltype(batch), DraftFlashSmallTraits>, smallShared, 80)) {
                BatchDraftFlash<decltype(batch), DraftFlashSmallTraits><<<dim3((packedRows + 15) / 16, count, kvHeads),
                    dim3(32, 1, 4), smallShared, cudaStreamPerThread>>>(batch, params);
            } else {
                BatchDraftFlash<<<grid, block, shared, cudaStreamPerThread>>>(batch, params);
            }
        };
        const int arch = FastllmCudaRuntimeArch();
        static thread_local int cachedSmsDevice = -1, cachedSmsCount = 132;
        const int curDevice = FastllmCudaGetDevice();
        if (cachedSmsDevice != curDevice) {
            int smAttr = 0;
            if (cudaDeviceGetAttribute(&smAttr, cudaDevAttrMultiProcessorCount, curDevice) == cudaSuccess && smAttr > 0)
                cachedSmsCount = smAttr;
            cachedSmsDevice = curDevice;
        }
        const int totalCtas = int(grid.x) * int(grid.y) * int(grid.z);
        const int wWide = (totalCtas + 2 * cachedSmsCount - 1) / (2 * cachedSmsCount);
        const int wCur  = (totalCtas + 3 * cachedSmsCount - 1) / (3 * cachedSmsCount);
        const bool preferWideKv = arch >= 90 && window >= 256 && wWide <= wCur;
        auto launchFlash = [&](auto batch) {
            if (count <= 24) {
                launchBound(batch);
            } else {
                constexpr size_t wideShared = sizeof(DraftFlashWideKvTraits::SharedStorageSingle);
                static_assert(!DraftFlashWideKvTraits::IsInvalid());
                if (preferWideKv &&
                    BulkKernelSupported(BatchDraftFlash<decltype(batch), DraftFlashWideKvTraits>, wideShared, 90)) {
                    BatchDraftFlash<decltype(batch), DraftFlashWideKvTraits><<<grid, block, wideShared, cudaStreamPerThread>>>(batch, params);
                } else {
                    BatchDraftFlash<<<grid, block, shared, cudaStreamPerThread>>>(batch, params);
                }
            }
        };
        if (count == 1 && cacheBindings) {
            auto row = descriptors.front();
            row.cacheTable = static_cast<const void *const *>(cacheBindings->cudaData);
            launchFlash(row);
        } else if (!TryLaunchBoundDraftRows(arch, descriptors, cacheBindings, launchFlash)) {
            DeviceDraftBatch batch{DeviceDescriptors(descriptors, scores),
                cacheBindings ? (const uint64_t *)cacheBindings->cudaData : nullptr};
            launchFlash(batch);
        }
        CheckLaunch(); return true;
    }
#endif
    Output(scores, FLOAT32, {query.dims[1], heads, capacity});
    for (int i = 0; i < count; ++i) {
        descriptors[i].output = (BF16 *)output.cudaData + (size_t)i * rows * heads * dim;
        descriptors[i].scores = (float *)scores.cudaData + (size_t)i * rows * heads * capacity;
    }
    const bool capturing = FastllmCudaGraphIsCapturingFast();
    const bool hopper = FastllmCudaRuntimeArch() == 90;
    for (int first = 0; first < count; first += kDraftBatchLimit) {
        const int n = std::min(kDraftBatchLimit, count - first);
        DraftBatch batch{}; std::copy_n(descriptors.begin() + first, n, batch.rows);
        bool shortRows = false, longRows = false;
        for (int i = 0; i < n; ++i) {
            if (capturing && batch.rows[i].cacheTable) {
                // Replays can cross the 256-key boundary with the same geometry.
                batch.liveLengths = true;
                shortRows = true;
                longRows |= capacity > 256;
            } else (batch.rows[i].shortAttention ? shortRows : longRows) = true;
        }
        if (longRows && count == 1 && rows == 7 && heads == 4 && kvHeads == 1 && dim == 128 &&
            window == 1024 && FastllmCudaRuntimeArch() == 120) {
            DraftScoresOrShort7<<<dim3(heads, rows, (capacity + 63) / 64), 256, 0, cudaStreamPerThread>>>(batch);
            DraftSoftmaxValues7<<<dim3(heads, rows, dim / 16), 256, 0, cudaStreamPerThread>>>(batch);
            continue;
        }
        if (shortRows) BatchDraftShort<<<dim3(heads, rows * n), 256>>>(batch, rows, heads, kvHeads, dim, window);
        if (!longRows) continue;
        if (hopper && dim == 128 && window <= 1024 && (heads / kvHeads) % 4 == 0)
            BatchDraftScores<128, 0, true><<<dim3(heads / 4, rows * n, 16), 128>>>(batch, rows, heads, kvHeads, dim, window);
        else {
            auto kernel = dim == 128 ? BatchDraftScores<128, 64>
                : dim <= 192 ? BatchDraftScores<192> : BatchDraftScores<256>;
            kernel<<<dim3(heads, rows * n, dim == 128 ? (capacity + 63) / 64 : 1), 128>>>(batch, rows, heads, kvHeads, dim, window);
        }
        BatchDraftSoftmax<<<dim3(rows * heads, n), 256>>>(batch, rows, heads, window);
        const int headTile = dim == 128 && hopper && (int64_t)heads * rows * n >= 256
            ? ((heads / kvHeads) % 8 == 0 ? 8 : (heads / kvHeads) % 4 == 0 ? 4 : 1) : 1;
        if (headTile == 8)
            BatchDraftValues<32, 2, false, 8><<<dim3(heads / 8, rows * n, dim / 32), 256>>>(batch, rows, heads, kvHeads, dim, window);
        else if (headTile == 4)
            BatchDraftValues<32, 2, false, 4><<<dim3(heads / 4, rows * n, dim / 32), 128>>>(batch, rows, heads, kvHeads, dim, window);
        else if (dim == 128 && hopper)
            BatchDraftValues<32, 2><<<dim3(heads, rows * n, dim / 32), 128>>>(batch, rows, heads, kvHeads, dim, window);
        else if (dim == 128)
            BatchDraftValues<><<<dim3(heads, rows * n, dim / 16), 256>>>(batch, rows, heads, kvHeads, dim, window);
        else
            BatchDraftValues<16, 8, true><<<dim3((heads + 3) / 4, rows * n), 128>>>(batch, rows, heads, kvHeads, dim, window);
    }
    CheckLaunch();
    return true;
}

void FastllmCudaNaiveDraftSwiGLU(const fastllm::Data &gateUp, fastllm::Data &output) {
    using namespace fastllm;
    AssertInFastLLM(DraftDense(gateUp, BFLOAT16) && gateUp.dims.back() % 2 == 0 &&
        gateUp.Count(0) <= INT_MAX && &gateUp != &output &&
        (!output.cudaData || output.cudaData != gateUp.cudaData), "Invalid draft GateUp layout.");
    auto dims = gateUp.dims;
    dims.back() /= 2;
    Output(output, BFLOAT16, dims);
    const int count = gateUp.Count(0) / 2;
    DraftRoundedSwiGLU<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (const BF16 *)gateUp.cudaData, (BF16 *)output.cudaData, dims.back(), count);
    CheckLaunch();
}

bool FastllmCudaNaivePrepareDraftKVSlots(const std::vector<FastllmNaiveDraftKVSlot> &slots,
        fastllm::Data &scratch) {
    const size_t bytes = slots.size() * sizeof(FastllmNaiveDraftKVSlot);
    if (!bytes || !scratch.cudaData || scratch.GetBytes() < bytes) return false;
    return cudaMemcpyAsync(scratch.cudaData, slots.data(), bytes, cudaMemcpyHostToDevice, cudaStreamPerThread) == cudaSuccess;
}

namespace {
__global__ void PublishDraftContinuation(const FastllmNaiveDraftKVSlot *slots, const int *emitted,
        const int *output, int2 *state, int batch, int rows, int vocab) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch) return;
    const auto &slot = slots[row];
    const int prefix = emitted[row];
    const int token = prefix >= 0 && prefix < rows ? output[row * rows + prefix] : -1;
    // A rounded residual may need host repair. Its preview is discarded on collection.
    state[slot.ownerSlot] = make_int2(token >= 0 && token < vocab ? token : 0,
                                     slot.position + max(0, min(prefix, rows - 1)) + 1);
}
struct KVSlotPatchesWide {
    static constexpr int kCapacity = kWideDraftKernelParams ? 384 : (4096 - 16) / sizeof(FastllmNaiveBindingPatch);
    FastllmNaiveBindingPatch entries[kCapacity];
};
__global__ void PatchKVSlotsWide(void **table, FASTLLM_DRAFT_GRID_CONST KVSlotPatchesWide patches, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid / 8, column = tid % 8;
    if (row < count && column < patches.entries[row].columns)
        table[patches.entries[row].offset + column] = patches.entries[row].pointers[column];
}
__global__ void PatchKVSlotsBulk(void **table, const FastllmNaiveBindingPatch *patches, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = tid / 8, column = tid % 8;
    if (row < count && column < patches[row].columns)
        table[patches[row].offset + column] = patches[row].pointers[column];
}
__global__ void BindDraftContinuation(const FastllmNaiveDraftKVSlot *slots, const int2 *state,
        uint64_t *packet, int batch, int layers, int width, int window, int nextBatch) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * layers) return;
    const auto &slot = slots[index];
    const int2 next = state[slot.ownerSlot];
    const int added = next.y - slot.position;
    const int keep = min(slot.retained, window - 1 - added);
    const int dst = nextBatch == batch ? index : index + (index / batch) * (nextBatch - batch);
    packet[2 * dst] = reinterpret_cast<uintptr_t>(static_cast<const BF16 *>(slot.key) - ptrdiff_t(keep) * width);
    packet[2 * dst + 1] = reinterpret_cast<uintptr_t>(static_cast<const BF16 *>(slot.value) - ptrdiff_t(keep) * width);
    if (index < batch) {
        auto *anchor = reinterpret_cast<float *>(packet + 2 * layers * nextBatch);
        anchor[index] = next.x;
        reinterpret_cast<int *>(anchor + nextBatch)[index] = next.y + 1;
    }
}
}
void FastllmCudaNaivePatchKVSlots(void *table, const std::vector<FastllmNaiveBindingPatch> &patches) {
    if (patches.empty()) return;
    if (patches.size() <= KVSlotPatchesWide::kCapacity) {
        KVSlotPatchesWide chunk{};
        const int count = static_cast<int>(patches.size());
        std::copy_n(patches.begin(), count, chunk.entries);
        PatchKVSlotsWide<<<(count + 31) / 32, 256, 0, cudaStreamPerThread>>>(
            static_cast<void **>(table), chunk, count);
        CheckLaunch();
        return;
    }
    // One stream-private staging buffer per worker thread/device avoids cross-stream
    // aliasing while collapsing arbitrarily many KV table patches into one launch.
    thread_local std::map<int, std::pair<void *, size_t>> staging;
    int device = 0;
    const size_t bytes = patches.size() * sizeof(FastllmNaiveBindingPatch);
    if (cudaGetDevice(&device) == cudaSuccess) {
        auto &slot = staging[device];
        if (slot.second < bytes) {
            void *next = nullptr;
            const size_t allocBytes = std::max<size_t>(bytes, 4096 * sizeof(FastllmNaiveBindingPatch));
            if (cudaMalloc(&next, allocBytes) == cudaSuccess) {
                if (slot.first) cudaFree(slot.first);
                slot = {next, allocBytes};
            }
        }
        if (slot.first && slot.second >= bytes &&
            FastllmCudaUploadHostSnapshot(slot.first, patches.data(), bytes)) {
            const int count = static_cast<int>(patches.size());
            PatchKVSlotsBulk<<<(count + 31) / 32, 256, 0, cudaStreamPerThread>>>(
                static_cast<void **>(table), static_cast<const FastllmNaiveBindingPatch *>(slot.first), count);
            CheckLaunch();
            return;
        }
    }
    for (size_t first = 0; first < patches.size();) {
        KVSlotPatchesWide chunk{};
        const int count = static_cast<int>(std::min<size_t>(KVSlotPatchesWide::kCapacity, patches.size() - first));
        std::copy_n(patches.begin() + first, count, chunk.entries);
        PatchKVSlotsWide<<<(count + 31) / 32, 256, 0, cudaStreamPerThread>>>(
            static_cast<void **>(table), chunk, count);
        CheckLaunch();
        first += count;
    }
}
void FastllmCudaNaiveBindAcceptedBody(const void *slots, const int *emitted, const int *output,
        int *state, void *packet, int batch, int rows, int layers, int width, int window, int vocab, int nextBatch) {
    auto descriptors = static_cast<const FastllmNaiveDraftKVSlot *>(slots);
    auto continuation = reinterpret_cast<int2 *>(state);
    PublishDraftContinuation<<<(batch + 127) / 128, 128, 0, cudaStreamPerThread>>>(
        descriptors, emitted, output, continuation, batch, rows, vocab);
    BindDraftContinuation<<<(batch * layers + 127) / 128, 128, 0, cudaStreamPerThread>>>(
        descriptors, continuation, static_cast<uint64_t *>(packet), batch, layers, width, window, nextBatch ? nextBatch : batch);
    CheckLaunch();
}

void FastllmCudaNaiveWriteAcceptedDraftKV(const fastllm::Data &raw, const void *slots, const int *emitted,
        int batch, int rows, int layers, int heads, int dim, float eps, float theta) {
    DraftNormRopeWriteAccepted<<<dim3(batch * rows * heads, layers), 256, 0, cudaStreamPerThread>>>(
        (const BF16 *)raw.cudaData, (const FastllmNaiveDraftKVSlot *)slots, emitted,
        batch, rows, heads, dim, eps, theta);
    CheckLaunch();
}

bool FastllmCudaNaivePrepareKVBody(void *child, int layers, FastllmNaiveKVBodyGraph &plan) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11010
    if (!child || layers <= 0 || layers > kDraftKVLayersPerLaunch) return false;
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t write = nullptr, record = nullptr;
    cudaEvent_t kvReady = nullptr;
    cudaGraphExec_t exec = nullptr;
    DraftKVDestinations dst{};
    int rows = 1, heads = 1, dim = 128;
    float eps = 1e-5f, theta = 10000.f;
    void *args[]{&dst, &rows, &heads, &dim, &eps, &theta};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void *>(DraftNormRopeWrite);
    params.gridDim = dim3(layers); params.blockDim = dim3(256); params.kernelParams = args;
    size_t count = 0;
    if (cudaGraphGetRootNodes(static_cast<cudaGraph_t>(child), nullptr, &count) != cudaSuccess || !count) {
        cudaGetLastError(); return false;
    }
    // Both the body and the publication event depend on the completed KV write.
    // The host can release the inputs independently of the body launch.
    std::vector<cudaGraphNode_t> roots(count), dependencies(count);
    if (cudaEventCreateWithFlags(&kvReady, cudaEventDisableTiming) == cudaSuccess &&
        cudaGraphClone(&graph, static_cast<cudaGraph_t>(child)) == cudaSuccess &&
        cudaGraphGetRootNodes(graph, roots.data(), &count) == cudaSuccess &&
        cudaGraphAddKernelNode(&write, graph, nullptr, 0, &params) == cudaSuccess) {
        std::fill(dependencies.begin(), dependencies.end(), write);
        if (FastllmCudaGraphAddDependencies(graph, dependencies.data(), roots.data(), count) == cudaSuccess &&
            cudaGraphAddEventRecordNode(&record, graph, &write, 1, kvReady) == cudaSuccess &&
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
            plan = {graph, write, exec, kvReady};
            return true;
        }
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (kvReady) cudaEventDestroy(kvReady);
    cudaGetLastError();
#endif
    return false;
}

static bool DraftKVImpl(const std::vector<FastllmNaiveDraftKVUpdate> &updates,
        int heads, int dim, int window, int reserve, float eps, float theta, const FastllmNaiveKVBodyGraph *plan, bool &submitted) {
    using namespace fastllm;
    if (updates.empty() || updates.size() > INT_MAX || heads <= 0 || dim <= 0 || dim > 256 || dim % 2 ||
        window <= 1 || reserve < 0 || (int64_t)heads * dim > INT_MAX / 2 ||
        !std::isfinite(eps) || eps < 0 || !std::isfinite(theta) || theta <= 0) return false;
    const int width = heads * dim;
    const int device = FastllmCudaGetDevice();
    const std::vector<int> devices{device};
    for (const auto &u : updates) {
        if (!u.raw || !u.norm || !u.key || !u.value || u.start < 0 ||
            !DraftDense(*u.raw, BFLOAT16, device) || !DraftDense(*u.norm, FLOAT32, device) ||
            u.norm->dims.size() != 1 || u.norm->dims[0] != dim || u.raw->dims.size() != 3 ||
            u.raw->dims[0] != 1 || u.raw->dims[2] != 2 * width ||
            u.firstRow < 0 || u.firstRow >= u.raw->dims[1] || u.rowCount < -1) return false;
        const int available = u.raw->dims[1] - u.firstRow;
        const int rows = u.rowCount == -1 ? available : u.rowCount;
        if (rows <= 0 || rows > available || (int64_t)u.start + rows > INT_MAX ||
            (int64_t)16 * rows * heads > INT_MAX || u.key->dims != u.value->dims) return false;
        for (const Data *cache : {u.key, u.value}) {
            if (cache->dims.empty()) { if (!cache->expansionDims.empty()) return false; continue; }
            if (cache->dataType != BFLOAT16 || cache->dataDevice != DataDevice::CUDA ||
                cache->dataDeviceIds != devices || !cache->cudaData || cache->multiDeviceData ||
                cache->dims.size() != 3 || cache->dims[0] != 1 || cache->dims[2] != width || cache->dims[1] < 0 ||
                (int64_t)cache->dims[1] + rows > INT_MAX || cache->strides.size() != 3 ||
                cache->strides[2] != 1 || cache->strides[1] != width ||
                (!cache->expansionDims.empty() && (cache->expansionDims.size() != 3 ||
                    cache->expansionDims[0] != 1 || cache->expansionDims[2] != width))) return false;
        }
    }
    const bool vectorTrim = updates.size() >= 1 && window > kTrimMaxRows &&
        window - 1 <= 1024 && width % 8 == 0 &&
        BulkKernelSupported(BatchDraftTrimVector<64>, 1024 * 64, 80);
    // A descriptor can be a layer of any request. Chunking bounds the kernel
    // parameter area, without imposing a request/layer limit or sharing KV state.
    for (size_t first = 0; first < updates.size(); first += kDraftKVLayersPerLaunch) {
        DraftKVDestinations dst{}; DraftTrimBatch trim{};
        int count = std::min<size_t>(kDraftKVLayersPerLaunch, updates.size() - first), rows = 0;
        bool needsTrim = false;
        for (int i = 0; i < count; ++i) {
            const auto &u = updates[first + i];
            const int old = u.key->dims.empty() ? 0 : u.key->dims[1];
            const int sourceRows = u.rowCount == -1 ? u.raw->dims[1] - u.firstRow : u.rowCount;
            const int n = std::min(sourceRows, window - 1);
            const int skip = sourceRows - n;
            const int keep = std::min(old, window - 1 - n);
            rows = std::max(rows, n);
            dst.raw[i] = (const BF16 *)u.raw->cudaData + size_t(u.firstRow + skip) * 2 * width;
            dst.norm[i] = (const float *)u.norm->cudaData;
            dst.length[i] = keep; dst.rows[i] = n; dst.start[i] = u.start + skip;
            for (Data *cache : {u.key, u.value}) {
                int64_t wanted = std::max(keep + n, reserve);
                // Owned, initialized caches were preflighted above. Their
                // placement and capacity stay fixed through warm decode;
                // views, initialization and growth retain ToDevice's checks.
                if (!cache->isKVCache || cache->isFake ||
                    !FastllmNaiveCanResizeKVLength(*cache, (int)wanted, width)) {
                    cache->dataType = BFLOAT16; cache->UpdateUnitSize();
                    cache->ToDevice(DataDevice::CUDA, devices);
                    if (cache->expansionDims.empty() || cache->expansionDims[1] < wanted)
                        cache->Expansion({1, (int)std::min<int64_t>(INT_MAX, (wanted + 127) / 128 * 128), width});
                }
                FastllmNaiveResizeKVLength(*cache, keep + n, width); cache->isKVCache = true;
            }
            dst.key[i] = trim.key[i] = (BF16 *)u.key->cudaData;
            dst.value[i] = trim.value[i] = (BF16 *)u.value->cudaData;
            trim.width[i] = width; trim.keep[i] = keep;
            trim.drop[i] = old - keep; needsTrim |= keep > 0 && trim.drop[i] > 0;
        }
        // Evict before appending: old+new can approach two windows during
        // prefix restore/chunked prefill, but only the retained suffix is live.
        // Skipped raw rows keep their absolute RoPE positions via dst.start.
        if (needsTrim) {
            if (vectorTrim) {
                BatchDraftTrimVector<64><<<dim3(2 * ((width + 31) / 32), count), 256, 1024 * 64>>>(trim);
            } else if (window - 1 <= kTrimMaxRows) {
                constexpr int columns = kTrimTileBytes / sizeof(BF16);
                BatchDraftTrim<kTrimMaxRows, kTrimTileBytes><<<dim3(2 * ((width + columns - 1) / columns), count), 256>>>(trim);
            } else if (window - 1 <= 1024) {
                BatchDraftTrim<1024, 32><<<dim3(2 * ((width + 15) / 16), count), 256>>>(trim);
            } else BatchDraftTrimColumns<<<dim3((2 * width + 255) / 256, count), 256>>>(trim);
            CheckLaunch();
        }
#if !defined(USE_ROCM) && CUDART_VERSION >= 11000
        if (plan && plan->exec && count == updates.size()) {
            void *args[]{&dst, &rows, &heads, &dim, &eps, &theta};
            cudaKernelNodeParams params{};
            params.func = reinterpret_cast<void *>(DraftNormRopeWrite);
            params.gridDim = dim3(count * rows * heads); params.blockDim = dim3(256); params.kernelParams = args;
            if (cudaGraphExecKernelNodeSetParams(static_cast<cudaGraphExec_t>(plan->exec),
                    static_cast<cudaGraphNode_t>(plan->write), &params) == cudaSuccess) {
                submitted = cudaGraphLaunch(static_cast<cudaGraphExec_t>(plan->exec), cudaStreamPerThread) == cudaSuccess;
                return submitted;
            }
            cudaGetLastError();
        }
#endif
        DraftNormRopeWrite<<<count * rows * heads, 256, 0, cudaStreamPerThread>>>(dst, rows, heads, dim, eps, theta);
        CheckLaunch();
    }
    return true;
}

bool FastllmCudaNaiveBatchDraftKV(const std::vector<FastllmNaiveDraftKVUpdate> &updates,
        int heads, int dim, int window, int reserve, float eps, float theta) {
    bool submitted = false;
    return DraftKVImpl(updates, heads, dim, window, reserve, eps, theta, nullptr, submitted);
}

bool FastllmCudaNaiveDraftKV(const std::vector<const fastllm::Data *> &raw,
        const std::vector<const fastllm::Data *> &norm, int start,
        std::vector<std::pair<fastllm::Data, fastllm::Data>> &kv,
        int heads, int dim, int window, int reserve, float eps, float theta) {
    bool submitted = false;
    return FastllmCudaNaiveDraftKVWithBody(raw, norm, start, kv, heads, dim, window, reserve, eps, theta, nullptr, submitted);
}

bool FastllmCudaNaiveDraftKVWithBody(const std::vector<const fastllm::Data *> &raw,
        const std::vector<const fastllm::Data *> &norm, int start,
        std::vector<std::pair<fastllm::Data, fastllm::Data>> &kv,
        int heads, int dim, int window, int reserve, float eps, float theta, const FastllmNaiveKVBodyGraph *plan, bool &submitted) {
    submitted = false;
    if (raw.empty() || raw.size() != norm.size() || (!kv.empty() && kv.size() != raw.size())) return false;
    std::vector<std::pair<fastllm::Data, fastllm::Data>> empty;
    if (kv.empty()) empty.resize(raw.size());
    auto &target = kv.empty() ? empty : kv;
    std::vector<FastllmNaiveDraftKVUpdate> updates;
    for (size_t i = 0; i < raw.size(); ++i) updates.push_back({raw[i], norm[i], &target[i].first, &target[i].second, start});
    if (!DraftKVImpl(updates, heads, dim, window, reserve, eps, theta, plan, submitted)) return false;
    if (!empty.empty()) kv.swap(empty);
    return true;
}

void FastllmCudaNaiveTrimCache(fastllm::Data &key, fastllm::Data &value, int keep) {
    using namespace fastllm;
    AssertInFastLLM(keep >= 0 && key.dims.size() == 3 && value.dims.size() == 3 &&
        key.dims[0] == 1 && value.dims[0] == 1 && key.dims[1] == value.dims[1] &&
        FastllmNaiveKVType(key.dataType) && value.dataType == key.dataType &&
        key.dataDevice == DataDevice::CUDA && value.dataDevice == DataDevice::CUDA &&
        key.dataDeviceIds == value.dataDeviceIds && key.dims[2] > 0 && value.dims[2] > 0,
        "Invalid Naive-N0.5 sliding cache layout.");
    if (key.dims[1] <= keep) return;
    int drop = key.dims[1] - keep;
    const int kb = key.dims[2] * key.unitSize, vb = value.dims[2] * value.unitSize;
    if (kb % 16 == 0 && vb % 16 == 0) {
        LaunchTrimCachePair((uint4 *)key.cudaData, (uint4 *)value.cudaData,
            kb / 16, vb / 16, drop, keep);
    } else {
        LaunchTrimCachePair((uint8_t *)key.cudaData, (uint8_t *)value.cudaData,
            kb, vb, drop, keep);
    }
    CheckLaunch();
    key.Resize({1, keep, key.dims[2]});
    value.Resize({1, keep, value.dims[2]});
}

void FastllmCudaNaiveTrimCacheBatch(const std::vector<FastllmNaiveTrimItem> &items) {
    using namespace fastllm;
    if (items.empty()) return;
    if (items.size() == 1) {
        FastllmCudaNaiveTrimCache(*items[0].key, *items[0].value, items[0].keep);
        return;
    }
    std::vector<FastllmNaiveTrimItem> eligible;
    eligible.reserve(items.size());
    int uniformWidth = -1, maxKeep = 0;
    bool uniformBF16 = true;
    for (const auto &it : items) {
        auto &k = *it.key, &v = *it.value;
        if (k.dims.size() != 3 || v.dims.size() != 3 || k.dims[0] != 1 || v.dims[0] != 1 ||
            k.dims[1] != v.dims[1] || k.dims[1] <= it.keep) continue;
        eligible.push_back(it);
        if (k.dataType != BFLOAT16 || v.dataType != BFLOAT16 || k.dims[2] != v.dims[2] ||
            k.dataDevice != DataDevice::CUDA || v.dataDevice != DataDevice::CUDA ||
            k.dataDeviceIds != v.dataDeviceIds || k.dims[2] <= 0) {
            uniformBF16 = false;
        } else {
            if (uniformWidth < 0) uniformWidth = k.dims[2];
            else if (uniformWidth != k.dims[2]) uniformBF16 = false;
            maxKeep = std::max(maxKeep, it.keep);
        }
    }
    if (eligible.empty()) return;
    if (!uniformBF16 || uniformWidth <= 0 || eligible.size() < 2) {
        for (const auto &it : eligible) FastllmCudaNaiveTrimCache(*it.key, *it.value, it.keep);
        return;
    }
    const int width = uniformWidth;
    const bool vectorTrim = maxKeep > kTrimMaxRows && maxKeep <= 1024 && (width % 8 == 0) &&
        BulkKernelSupported(BatchDraftTrimVector<64>, 1024 * 64, 80);
    for (size_t first = 0; first < eligible.size(); first += kDraftKVLayersPerLaunch) {
        const int count = (int)std::min<size_t>(kDraftKVLayersPerLaunch, eligible.size() - first);
        DraftTrimBatch trim{};
        int chunkMaxKeep = 0;
        for (int i = 0; i < count; ++i) {
            auto &k = *eligible[first + i].key, &v = *eligible[first + i].value;
            const int keep = eligible[first + i].keep;
            trim.key[i] = (BF16 *)k.cudaData;
            trim.value[i] = (BF16 *)v.cudaData;
            trim.width[i] = width;
            trim.keep[i] = keep;
            trim.drop[i] = k.dims[1] - keep;
            chunkMaxKeep = std::max(chunkMaxKeep, keep);
        }
        if (vectorTrim && chunkMaxKeep > kTrimMaxRows) {
            BatchDraftTrimVector<64><<<dim3(2 * ((width + 31) / 32), count), 256, 1024 * 64>>>(trim);
        } else if (chunkMaxKeep <= kTrimMaxRows) {
            constexpr int columns = kTrimTileBytes / sizeof(BF16);
            BatchDraftTrim<kTrimMaxRows, kTrimTileBytes><<<dim3(2 * ((width + columns - 1) / columns), count), 256>>>(trim);
        } else if (chunkMaxKeep <= 1024) {
            BatchDraftTrim<1024, 32><<<dim3(2 * ((width + 15) / 16), count), 256>>>(trim);
        } else {
            BatchDraftTrimColumns<<<dim3((2 * width + 255) / 256, count), 256>>>(trim);
        }
        CheckLaunch();
        for (int i = 0; i < count; ++i) {
            eligible[first + i].key->Resize({1, eligible[first + i].keep, width});
            eligible[first + i].value->Resize({1, eligible[first + i].keep, width});
        }
    }
}

void FastllmCudaNaiveTopK(const fastllm::Data &scores, int queryStart, int topK,
                         fastllm::Data &indices) {
    FastllmCudaNaiveTopK(scores, queryStart, topK, indices, nullptr, 0);
}

void FastllmCudaNaiveTopK(const fastllm::Data &scores, int queryStart, int topK,
                         fastllm::Data &indices, void *scratch, size_t scratchBytes) {
    using namespace fastllm;
    AssertInFastLLM(scores.dataDevice == DataDevice::CUDA && scores.dataType == FLOAT32 &&
        scores.dims.size() == 2 && scores.dims[0] > 0 && queryStart >= 0 &&
        (int64_t)queryStart + scores.dims[0] <= scores.dims[1] && topK > 0,
        "Invalid Naive-N0.5 TopK.");
    int queries = scores.dims[0], keys = scores.dims[1];
    if (queries > 1) {
        int64_t total = (int64_t)queries * keys;
        AssertInFastLLM(total <= INT_MAX && (int64_t)queries * topK <= INT_MAX,
            "Naive-N0.5 batched TopK is too large.");
        Output(indices, INT32, {queries, topK});
        const auto *values = (const float *)scores.cudaData;
        auto *result = (int *)indices.cudaData;
        if (topK == 2048) {
            // Long rows benefit from the sampled selector. Use only storage
            // already supplied by the caller; the shared-only kernel also
            // handles a workspace with no usable tail.
            constexpr int stride = 4096;
            constexpr size_t rowBytes = stride * sizeof(unsigned long long) + 2 * sizeof(int);
            const int tileRows = scratch && !(reinterpret_cast<uintptr_t>(scratch) & 7)
                ? std::min<size_t>(queries, scratchBytes / rowBytes) : 0;
            if (keys >= 16384 && tileRows >= std::min(queries, 128)) {
                auto *selected = static_cast<unsigned long long *>(scratch);
                auto *offsets = reinterpret_cast<int *>(selected + size_t(tileRows) * stride);
                auto sort = SortTopKCompact<>;
                const int arch = FastllmCudaRuntimeArch();
                if (queries >= 128 && (arch == 100 || arch == 103)) sort = SortTopKCompact<false, 256, true>;
                for (int first = 0; first < queries; first += tileRows) {
                    const int rows = std::min(tileRows, queries - first);
                    LaunchSelectTopKCompact(values + size_t(first) * keys, selected, offsets,
                                            rows, keys, queryStart + first, topK, stride);
                    sort<<<rows, 256>>>(selected, offsets, result + size_t(first) * topK, rows, stride, topK, keys);
                }
            } else {
                LaunchSelectSortTop2048(values, queries, keys, queryStart, result);
            }
            CheckLaunch();
            return;
        }
        // Bound the two sort buffers and CUB's temporary storage by tile size.
        // A single segment must fit whole, even for an unusually large K.
        const bool compact = int64_t(keys) >= int64_t(topK) * 4;
        const int stride = compact ? topK * 2 : keys;
        constexpr int maxSortItems = 1 << 20;
        const int tileRows = std::min({queries, 65535, std::max(1, maxSortItems / stride)});
        Data encoded, sorted, offsets, workspace;
        Output(encoded, INT32, {tileRows, stride, 2});
        Output(sorted, INT32, {tileRows, stride, 2});
        Output(offsets, INT32, {2, tileRows});
        auto *input = (unsigned long long *)encoded.cudaData;
        auto *output = (unsigned long long *)sorted.cudaData;
        auto *begin = (int *)offsets.cudaData;
        for (int first = 0; first < queries; first += tileRows) {
            const int rows = std::min(tileRows, queries - first);
            const int past = queryStart + first;
            const float *tile = values + size_t(first) * keys;
            if (compact) {
                LaunchSelectTopKCompact(tile, input, begin, rows, keys, past, topK, stride);
            } else {
                EncodeTopK<<<dim3((keys + 255) / 256, rows), 256>>>(tile, input, begin, rows, keys, past);
            }
            const int items = compact ? rows * stride : (rows - 1) * keys + past + rows;
            size_t bytes = 0;
            auto status = cub::DeviceSegmentedRadixSort::SortKeysDescending(
                nullptr, bytes, input, output, items, rows, begin, begin + rows, 0, 64, cudaStreamPerThread);
            AssertInFastLLM(status == cudaSuccess && (bytes + 3) / 4 <= INT_MAX,
                "Naive-N0.5 batched TopK workspace query failed.");
            Output(workspace, INT32, {(int)((bytes + 3) / 4)});
            status = cub::DeviceSegmentedRadixSort::SortKeysDescending(
                workspace.cudaData, bytes, input, output, items, rows, begin, begin + rows, 0, 64, cudaStreamPerThread);
            AssertInFastLLM(status == cudaSuccess, "Naive-N0.5 batched GPU TopK failed.");
            DecodeTopK<<<dim3((topK + 255) / 256, rows), 256>>>(
                output, result + size_t(first) * topK, stride, past, topK);
        }
        CheckLaunch();
        return;
    }
    int count = queryStart + 1;
    int blocks = CooperativeTopKBlocks(count, topK);
    if (blocks) {
        CooperativeTopK((const float *)scores.cudaData, count, blocks, indices);
        return;
    }
    Data encoded;
    Output(encoded, INT32, {count, 2});
    auto *input = (unsigned *)encoded.cudaData;
    auto *inputPositions = (int *)encoded.cudaData + count;
    EncodeTopKPairs<<<(count + 255) / 256, 256>>>(
        (const float *)scores.cudaData, input, inputPositions, count);
    SortTopKPairs(input, inputPositions, count, topK, indices);
    CheckLaunch();
}

void FastllmCudaNaiveRope(fastllm::Data &input, const fastllm::Data &positions,
                         int heads, int dim, int rotaryDim, float theta) {
    fastllm::AssertInFastLLM(input.dataType == fastllm::DataType::BFLOAT16 &&
                            heads > 0 && rotaryDim > 0 && rotaryDim % 2 == 0 && rotaryDim <= dim,
                            "Invalid Naive-N0.5 RoPE input.");
    const uint64_t rows = input.Count(0) / dim / heads;
    const bool tokenRope = heads >= 8 && rotaryDim <= 256 &&
        (rows >= 512 || (rows >= 64 && FastllmCudaRuntimeArch() >= 90));
    auto kernel = tokenRope ? RopeToken : Rope;
    kernel<<<tokenRope ? rows : rows * heads, tokenRope ? 256 : 128>>>((BF16 *)input.cudaData,
        (const float *)positions.cudaData, heads, dim, rotaryDim, theta);
    CheckLaunch();
}

void FastllmCudaNaiveRopeQKScaleV(fastllm::Data &q, fastllm::Data &k,
        fastllm::Data &v, const fastllm::Data &positions,
        int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, const fastllm::Data *packedQkv) {
    using namespace fastllm;
    AssertInFastLLM(heads > 0 && kvHeads > 0 && dim > 0 && valueDim > 0 &&
        rotaryDim > 0 && rotaryDim % 2 == 0 && rotaryDim <= dim &&
        q.dims.size() == 3 && q.dims[0] == 1 && q.dims[1] > 0 &&
        q.dims[2] == (int64_t)heads * dim &&
        k.dims.size() == 3 && k.dims[0] == 1 && k.dims[1] == q.dims[1] &&
        k.dims[2] == (int64_t)kvHeads * dim &&
        v.dims.size() == 3 && v.dims[0] == 1 && v.dims[1] == q.dims[1] &&
        v.dims[2] == (int64_t)kvHeads * valueDim &&
        q.dataType == BFLOAT16 && k.dataType == BFLOAT16 && v.dataType == BFLOAT16 &&
        positions.dataType == FLOAT32 && positions.Count(0) >= (uint64_t)q.dims[1] &&
        q.dataDevice == DataDevice::CUDA && k.dataDevice == DataDevice::CUDA &&
        v.dataDevice == DataDevice::CUDA && positions.dataDevice == DataDevice::CUDA &&
        q.dataDeviceIds == k.dataDeviceIds && q.dataDeviceIds == v.dataDeviceIds &&
        q.dataDeviceIds == positions.dataDeviceIds &&
        q.cudaData && k.cudaData && v.cudaData && positions.cudaData,
        "Invalid Naive-N0.5 fused Q/K RoPE and V scale input.");
    if (packedQkv) {
        const auto &x = *packedQkv;
        AssertInFastLLM(x.dims == std::vector<int>({1, q.dims[1], (heads + kvHeads) * dim + kvHeads * valueDim}) &&
            x.dataType == BFLOAT16 && x.dataDevice == DataDevice::CUDA && x.dataDeviceIds == q.dataDeviceIds &&
            x.cudaData && x.strides.size() == 3 && x.strides[2] == 1 && x.strides[1] == x.dims[2],
            "Invalid Naive-N0.5 packed QKV input.");
    }
    const uintptr_t addresses = (uintptr_t)q.cudaData | (uintptr_t)k.cudaData |
        (uintptr_t)v.cudaData | (packedQkv ? (uintptr_t)packedQkv->cudaData : 0);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    const int ropeArch = FastllmCudaRuntimeArch();
    if (packedQkv && dim == 192 && valueDim == 128 && rotaryDim == 64 && q.dims[1] >= 1 &&
        addresses % 16 == 0 && (ropeArch == 100 || ropeArch == 103)) {
        RopeInvFreq32 invFreq;
        for (int i = 0; i < 32; ++i) invFreq.v[i] = powf(theta, -2.f * i / 64.f);
        RopePackedPrefill<<<q.dims[1], 192>>>(
            (BF16 *)q.cudaData, (BF16 *)k.cudaData, (BF16 *)v.cudaData, (const float *)positions.cudaData,
            heads, kvHeads, invFreq, __float2bfloat16_rn(valueScale), (const BF16 *)packedQkv->cudaData);
        CheckLaunch();
        return;
    }
    if (packedQkv && dim == 192 && valueDim == 128 && rotaryDim == 64 &&
        ropeArch == 90 && q.dims[1] >= 64 && addresses % 16 == 0) {
        const int vectors = (heads + kvHeads) * 24 + kvHeads * 16;
        RopePackedPrefillTiled<<<dim3(q.dims[1], (vectors + 127) / 128), 128>>>(
            (BF16 *)q.cudaData, (BF16 *)k.cudaData, (BF16 *)v.cudaData, (const float *)positions.cudaData,
            heads, kvHeads, theta, __float2bfloat16_rn(valueScale), (const BF16 *)packedQkv->cudaData);
        CheckLaunch();
        return;
    }
#endif
    const bool tokenRope = (q.dims[1] >= 1024 || (q.dims[1] >= 64 && FastllmCudaRuntimeArch() == 90)) && rotaryDim <= 256 &&
        dim % 2 == 0 && valueDim % 2 == 0 && addresses % alignof(__nv_bfloat162) == 0;
    auto kernel = tokenRope ? (packedQkv ? RopeQKScaleVToken<true> : RopeQKScaleVToken<false>)
        : (packedQkv ? RopeQKScaleV<true> : RopeQKScaleV<false>);
    kernel<<<tokenRope ? (uint64_t)q.dims[1] : (uint64_t)q.dims[1] * (heads + 2 * kvHeads),
        tokenRope ? 256 : 128>>>(
        (BF16 *)q.cudaData, (BF16 *)k.cudaData, (BF16 *)v.cudaData,
        (const float *)positions.cudaData, heads, kvHeads, dim, valueDim,
        rotaryDim, theta, __float2bfloat16_rn(valueScale), packedQkv ? (const BF16 *)packedQkv->cudaData : nullptr);
    CheckLaunch();
}

bool FastllmCudaNaiveSwaBatchPrepare(fastllm::Data &q, const fastllm::Data &packedQkv,
        const fastllm::Data &positions, void *stagedKey, void *stagedValue,
        const FastllmNaiveSwaBatchItem *items, int batchSize,
        int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window, bool ringCache) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    if (heads != 64 || kvHeads != 8 || dim != 192 || valueDim != 128 || rotaryDim != 64 ||
        window != 128 || batchSize <= 0 || batchSize > 32 || !items ||
        !q.cudaData || !packedQkv.cudaData || !positions.cudaData || !stagedKey || !stagedValue ||
        (FastllmCudaRuntimeArch() != 100 && FastllmCudaRuntimeArch() != 103))
        return false;
    const uintptr_t aligned16 = (uintptr_t)q.cudaData | (uintptr_t)packedQkv.cudaData |
        (uintptr_t)stagedKey | (uintptr_t)stagedValue;
    if (aligned16 % 16 != 0) return false;
    SwaBatchDesc desc{};
    desc.batchSize = batchSize;
    desc.window = window;
    desc.ringCache = ringCache ? 1 : 0;
    desc.qOffsets[0] = 0;
    desc.kvOffsets[0] = 0;
    int maxPast = 0;
    for (int i = 0; i < batchSize; ++i) {
        const auto &it = items[i];
        if (it.length <= 0 || it.localPast < 0 || it.localPast >= window ||
            !it.cacheKey || !it.cacheValue ||
            ((uintptr_t)it.cacheKey | (uintptr_t)it.cacheValue) % 8 != 0)
            return false;
        desc.qOffsets[i + 1] = desc.qOffsets[i] + it.length;
        desc.kvOffsets[i + 1] = desc.kvOffsets[i] + it.localPast + it.length;
        desc.localPast[i] = it.localPast;
        desc.globalPast[i] = it.globalPast;
        desc.cacheKey[i] = (uint8_t *)it.cacheKey;
        desc.cacheValue[i] = (uint8_t *)it.cacheValue;
        maxPast = std::max(maxPast, it.localPast);
    }
    const int totalTokens = desc.qOffsets[batchSize];
    if (q.dims != std::vector<int>({1, totalTokens, heads * dim}) ||
        packedQkv.dims != std::vector<int>({1, totalTokens, (heads + kvHeads) * dim + kvHeads * valueDim}))
        return false;
    if (maxPast > 0) {
        LoadSwaPrefixBatch<<<dim3(maxPast, batchSize), 192>>>(desc, (BF16 *)stagedKey, (BF16 *)stagedValue);
        CheckLaunch();
    }
    RopeInvFreq32 invFreq;
    for (int i = 0; i < 32; ++i) invFreq.v[i] = powf(theta, -2.f * i / 64.f);
    RopePackedSwaBatch<<<totalTokens, 192>>>(
        (BF16 *)q.cudaData, (BF16 *)stagedKey, (BF16 *)stagedValue,
        (const float *)positions.cudaData, invFreq, __float2bfloat16_rn(valueScale),
        (const BF16 *)packedQkv.cudaData, desc);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveSwaSavePrefixes(const void *stagedKey, const void *stagedValue,
        const FastllmNaiveSwaPrefixSave *saves, int count) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    if (count <= 0) return true;
    if (!stagedKey || !stagedValue || !saves ||
        ((uintptr_t)stagedKey | (uintptr_t)stagedValue) % 16 != 0)
        return false;
    for (int base = 0; base < count; base += 32) {
        const int n = std::min(32, count - base);
        SwaPrefixSaveBatch batch{};
        int maxRows = 0;
        for (int i = 0; i < n; ++i) {
            const auto &s = saves[base + i];
            if (s.rows <= 0 || s.srcRow < 0 || !s.dstKey || !s.dstValue ||
                ((uintptr_t)s.dstKey | (uintptr_t)s.dstValue) % 8 != 0)
                return false;
            batch.items[i] = s;
            maxRows = std::max(maxRows, s.rows);
        }
        SaveSwaPrefixSnapshots<<<dim3(maxRows, n), 192>>>(batch, (const BF16 *)stagedKey, (const BF16 *)stagedValue);
        CheckLaunch();
    }
    return true;
#else
    return false;
#endif
}

static bool RopeResident(const fastllm::Data &x, int device, fastllm::DataType type) {
    return x.dataType == type && x.dataDevice == fastllm::DataDevice::CUDA && x.cudaData &&
        x.dataDeviceIds.size() == 1 && x.dataDeviceIds.front() == device;
}

static bool RopeMatrix(const fastllm::Data &x, int device, int64_t columns, fastllm::DataType type) {
    return RopeResident(x, device, type) && x.dims.size() == 3 && x.dims[0] == 1 &&
        x.dims[1] >= 0 && x.dims[2] == columns && x.strides.size() == 3 &&
        x.strides[2] == 1 && x.strides[1] == columns;
}

static bool PrepareRopeInputs(const fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const fastllm::Data &liveKeys, const fastllm::Data *packedQkv,
        int device, int heads, int kvHeads, int dim, int valueDim, int rotaryDim, float theta,
        float valueScale, int window, bool ring, int tokens, int cacheRows, RopeCacheRow &input) {
    using namespace fastllm;
    const int64_t qc = int64_t(heads) * dim, kc = int64_t(kvHeads) * dim, vc = int64_t(kvHeads) * valueDim;
    if (heads <= 0 || kvHeads <= 0 || dim <= 0 || valueDim <= 0 || tokens < 1 || window < 0 ||
        rotaryDim <= 0 || rotaryDim % 2 || rotaryDim > dim ||
        !std::isfinite(theta) || theta <= 0 || !std::isfinite(valueScale) ||
        !RopeMatrix(q, device, qc, BFLOAT16) || q.dims[1] != tokens ||
        !RopeMatrix(k, device, kc, BFLOAT16) || k.dims[1] != tokens ||
        !RopeMatrix(v, device, vc, BFLOAT16) || v.dims[1] != tokens ||
        !RopeResident(positions, device, FLOAT32) || positions.Count(0) < uint64_t(tokens) ||
        (packedQkv && (!RopeMatrix(*packedQkv, device, qc + kc + vc, BFLOAT16) || packedQkv->dims[1] != tokens)))
        return false;
    if (!liveKeys.dims.empty()) {
        if (!RopeResident(liveKeys, device, INT32) || liveKeys.Count(0) < uint64_t(cacheRows)) return false;
        input.length = (const int *)liveKeys.cudaData;
    }
    if (ring && (!input.length || tokens != cacheRows || window != kSwaWindow)) return false;
    input.q = (BF16 *)q.cudaData;
    input.k = (const BF16 *)k.cudaData;
    input.v = (const BF16 *)v.cudaData;
    input.qkv = packedQkv ? (const BF16 *)packedQkv->cudaData : nullptr;
    input.positions = (const float *)positions.cudaData;
    return true;
}

static bool PrepareRopeRow(const RopeCacheRow &input, int device, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data *indexKey, const fastllm::Data *indexCache,
        int indexContextRank, int rows, int heads, int kvHeads, int dim, int valueDim, int rotaryDim,
        int window, bool ring, RopeCacheRow &row, int &indexDim) {
    using namespace fastllm;
    indexDim = 0;
    if (indexKey && !indexKey->dims.empty()) {
        if (indexKey->dims.size() != 3 || indexKey->dims[2] < rotaryDim ||
            !RopeMatrix(*indexKey, device, indexKey->dims[2], BFLOAT16) || indexKey->dims[1] != rows) return false;
        indexDim = indexKey->dims[2];
    }
    if (!FastllmNaiveAttentionKVType(key.dataType) || value.dataType != key.dataType ||
        (indexCache && !FastllmNaiveAttentionKVType(indexCache->dataType))) return false;
    if (key.kvCacheFp8Indexer && indexDim != 128) return false;
    const int64_t kc = (int64_t)kvHeads * dim + (indexCache ? 0 : (key.kvCacheFp8Indexer
        ? FastllmNaiveIndexerBytes / key.unitSize : indexDim)), vc = (int64_t)kvHeads * valueDim;
    if (kc > INT_MAX || vc > INT_MAX ||
        (int64_t)rows * ((int64_t)heads + 2LL * kvHeads + (indexDim != 0)) > INT_MAX ||
        !RopeMatrix(key, device, kc, key.dataType) || !RopeMatrix(value, device, vc, value.dataType)) return false;
    auto reservedRows = [](const Data &x) {
        if (x.expansionDims.empty()) return x.dims[1];
        return x.expansionDims.size() == 3 && x.expansionDims[0] == 1 &&
            x.expansionDims[2] == x.dims[2] ? x.expansionDims[1] : 0;
    };
    int keyRows = reservedRows(key), valueRows = reservedRows(value);
    if (keyRows < rows || valueRows < rows ||
        (window && (int64_t)window - 1 + rows > std::min(keyRows, valueRows))) return false;
    const int cachePast = key.dims[1];
    if (!input.length && (cachePast != value.dims[1] ||
        (int64_t)cachePast + rows > std::min(keyRows, valueRows))) return false;
    row = input;
    row.key = (BF16 *)key.cudaData;
    row.value = (BF16 *)value.cudaData;
    row.indexKey = indexDim ? (const BF16 *)indexKey->cudaData : nullptr;
    row.keyRows = keyRows;
    row.valueRows = valueRows;
    row.cachePast = cachePast;
    if (key.isPagedKVCache != value.isPagedKVCache ||
        (key.isPagedKVCache && (!key.pagedKVCacheData || !value.pagedKVCacheData ||
            !key.pagedKVCacheData->cudaData || !value.pagedKVCacheData->cudaData ||
            key.pageLen <= 0 || key.pageLen != value.pageLen || window))) return false;
    row.fp8 = key.dataType == FP8_E4M3;
    row.fp4 = key.dataType == FP4_E2M1;
    row.indexFp8 = indexCache ? indexCache->dataType == FP8_E4M3 : row.fp8;
    if (row.fp4 && (window || ring || dim % 16 || valueDim % 16 || dim > 256 || valueDim > 256 ||
                    key.kvCacheFp8Indexer || (indexDim && !indexCache))) return false;
    row.scaledIndexer = indexCache ? indexCache->kvCacheFp8Indexer : key.kvCacheFp8Indexer;
    if (indexCache) {
        const int width = row.scaledIndexer ? FastllmNaiveIndexerBytes / indexCache->unitSize : indexDim;
        if (indexDim != 128 || !RopeMatrix(*indexCache, device, width, indexCache->dataType) ||
            indexCache->dataType != (row.fp4 ? FP8_E4M3 : key.dataType) ||
            indexCache->expansionDims.size() != 3 || indexCache->isPagedKVCache != key.isPagedKVCache) return false;
        if (key.isPagedKVCache) {
            // The Indexer borrows exactly K's page IDs. Serving can extend the
            // table without changing this graph's address or physical pool.
            if (!indexCache->pagedKVCacheData || !indexCache->pagedKVCacheData->cudaData ||
                indexCache->cudaData != key.cudaData || indexCache->pageLen <= 0 ||
                key.pageLen % indexCache->pageLen || indexContextRank < 0 ||
                indexContextRank >= key.pageLen / indexCache->pageLen ||
                indexCache->pagedKVCacheData->maxPages < key.pagedKVCacheData->maxPages) return false;
        } else if (indexCache->expansionDims[1] < keyRows) return false;
        row.indexCache = indexCache->isPagedKVCache ? indexCache->pagedKVCacheData->cudaData : indexCache->cudaData;
        row.separateIndex = true;
        row.indexPageLen = indexCache->pageLen;
        row.indexContextRank = indexContextRank;
    }
    if (key.isPagedKVCache) {
        row.key = (BF16 *)key.pagedKVCacheData->cudaData;
        row.value = (BF16 *)value.pagedKVCacheData->cudaData;
        row.keyPages = (const int *)key.cudaData;
        row.valuePages = (const int *)value.cudaData;
        row.pageLen = key.pageLen;
    }
    return true;
}

static bool PrepareRopeCache(fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &indexKey,
        const fastllm::Data &positions, fastllm::Data &key, fastllm::Data &value,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window, const fastllm::Data *packedQkv, bool ring, RopeCacheRow &row, int &indexDim) {
    const int device = FastllmCudaGetDevice();
    const int tokens = q.dims.size() == 3 ? q.dims[1] : 0;
    RopeCacheRow input{};
    return PrepareRopeInputs(q, k, v, positions, liveKeys, packedQkv, device, heads, kvHeads,
               dim, valueDim, rotaryDim, theta, valueScale, window, ring, tokens, 1, input) &&
        PrepareRopeRow(input, device, key, value, &indexKey, nullptr, 0, tokens, heads, kvHeads,
               dim, valueDim, rotaryDim, window, ring, row, indexDim);
}

bool FastllmCudaNaiveRopeAppendCache(fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &indexKey,
        const fastllm::Data &positions, fastllm::Data &key, fastllm::Data &value,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window, const fastllm::Data *packedQkv, bool ring, bool ringVerify) {
    RopeCacheRow row{};
    int indexDim = 0;
    if (!PrepareRopeCache(q, k, v, indexKey, positions, key, value, liveKeys,
            heads, kvHeads, dim, valueDim, rotaryDim, theta, valueScale, window,
            packedQkv, ring, row, indexDim)) return false;
    if (ringVerify && (ring || window != kSwaWindow || !row.length || q.dims[1] > 8 ||
        std::min(row.keyRows, row.valueRows) < kSwaWindow + q.dims[1])) return false;
    row.ringVerify = ringVerify;
    auto kernel = packedQkv ? RopeAppendCache<true> : RopeAppendCache<false>;
    kernel<<<q.dims[1] * (heads + 2 * kvHeads + (indexDim != 0)), 128>>>(row,
        heads, kvHeads, dim, valueDim, indexDim, rotaryDim, theta,
        __float2bfloat16_rn(valueScale), window, ring);
    CheckLaunch();
    return true;
}

static bool PrepareBatchRopeCache(fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &positions,
        const std::vector<FastllmNaiveRopeCacheRow> &rows, const fastllm::Data &liveKeys,
        int heads, int kvHeads, int dim, int valueDim, int rotaryDim, float theta,
        float valueScale, int window, const fastllm::Data *packedQkv, bool ring,
        std::vector<RopeCacheRow> &descriptors, int &indexDim) {
    using namespace fastllm;
    const int count = rows.size();
    const int device = FastllmCudaGetDevice();
    RopeCacheRow input{};
    if (liveKeys.Count(0) < uint64_t(count) || !PrepareRopeInputs(q, k, v, positions, liveKeys, packedQkv, device,
            heads, kvHeads, dim, valueDim, rotaryDim, theta, valueScale, window, ring, count, count, input)) return false;
    descriptors.resize(count);
    for (int b = 0; b < count; ++b) {
        const auto &srcRow = rows[b];
        int width = 0;
        auto &descriptor = descriptors[b];
        if (!srcRow.key || !srcRow.value || !PrepareRopeRow(input, device, *srcRow.key, *srcRow.value,
                srcRow.indexKey, srcRow.indexCache, srcRow.indexerContextRank, 1, heads, kvHeads, dim,
                valueDim, rotaryDim, window, ring, descriptor, width) || (b && width != indexDim)) return false;
        indexDim = width;
        descriptor.q += size_t(b) * q.dims.back();
        descriptor.k += size_t(b) * k.dims.back();
        descriptor.v += size_t(b) * v.dims.back();
        if (packedQkv) descriptor.qkv += size_t(b) * packedQkv->dims.back();
        descriptor.positions += b;
        if (descriptor.length) descriptor.length += b;
        descriptor.cache = srcRow.cache;
        if (srcRow.verifyOffset >= 0) {
            if (ring || window != kSwaWindow || srcRow.verifyOffset >= 8 ||
                std::min(descriptor.keyRows, descriptor.valueRows) <= kSwaWindow + srcRow.verifyOffset)
                return false;
            descriptor.ringVerify = true;
            descriptor.verifyOffset = srcRow.verifyOffset;
        } else if (srcRow.cacheOffset >= 0) {
            if (ring || srcRow.cacheOffset >= std::min(descriptor.keyRows, descriptor.valueRows)) return false;
            descriptor.length = nullptr;
            descriptor.cachePast = srcRow.cacheOffset;
        }
    }
    return true;
}

#ifndef USE_ROCM
bool FastllmCudaNaiveVerifySwaRing8(const fastllm::Data &packed, fastllm::Data &q,
        const fastllm::Data &k, const fastllm::Data &v, const fastllm::Data &positions,
        const std::vector<FastllmNaiveRopeCacheRow> &rows, const fastllm::Data &liveKeys,
        float theta, float valueScale, const fastllm::Data &sink, fastllm::Data &attention, FastllmMxfp8Activation output) {
    using namespace fastllm;
    if (FastllmCudaRuntimeArch() != 120 || rows.size() != 8 || q.dims != std::vector<int>({1, 8, 1536}) ||
        liveKeys.Count(0) != 8 || !rows[0].key || !rows[0].value || !rows[0].cache ||
        (rows[0].key->dataType != BFLOAT16 && rows[0].key->dataType != FP8_E4M3) ||
        rows[0].value->dataType != rows[0].key->dataType ||
        rows[0].key->isPagedKVCache || rows[0].value->isPagedKVCache ||
        (!sink.dims.empty() && (sink.dataType != FLOAT32 || sink.Count(0) != 8 || !sink.cudaData ||
            sink.dataDeviceIds != q.dataDeviceIds))) return false;
    for (int i = 0; i < 8; ++i)
        if (rows[i].verifyOffset != i || rows[i].cache != rows[0].cache || rows[i].key != rows[0].key ||
            rows[i].value != rows[0].value || rows[i].indexKey || rows[i].indexCache) return false;
    RopeCacheRow row{};
    Data empty;
    int indexDim = 0;
    if (!PrepareRopeCache(q, k, v, empty, positions, *rows[0].key, *rows[0].value, liveKeys,
            8, 1, 192, 128, 64, theta, valueScale, 128, &packed, false, row, indexDim) ||
        std::min(row.keyRows, row.valueRows) < 136) return false;
    Output(attention, BFLOAT16, {1, 8, 1024});
    auto launch = [&](auto fp8) {
        using Keys = VerifySwaRing8Keys<decltype(fp8)::value>;
        const Keys input{{row.length, 128}, row.qkv, row.q, row.positions,
            rows[0].cache, theta, __float2bfloat16(valueScale), output};
        AttentionShortDecode<128, Keys, true, 512, 128, true><<<dim3(8, 8), 512>>>(
            row.q, {}, {}, static_cast<const float *>(sink.cudaData), static_cast<BF16 *>(attention.cudaData),
            8, 1, 192, input);
    };
    if (row.fp8) launch(std::true_type{});
    else launch(std::false_type{});
    CheckLaunch();
    return true;
}
#endif

bool FastllmCudaNaiveBatchRopeAppendCache(fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, const fastllm::Data &positions,
        const std::vector<FastllmNaiveRopeCacheRow> &rows, const fastllm::Data &liveKeys,
        int heads, int kvHeads, int dim, int valueDim, int rotaryDim, float theta,
        float valueScale, int window, const fastllm::Data *packedQkv, bool ring) {
    const int count = rows.size();
    std::vector<RopeCacheRow> descriptors;
    int indexDim = 0;
    if (!PrepareBatchRopeCache(q, k, v, positions, rows, liveKeys, heads, kvHeads,
            dim, valueDim, rotaryDim, theta, valueScale, window, packedQkv, ring,
            descriptors, indexDim)) return false;
    // SM60 retains the same per-row math without the SM70 large-argument ABI.
    const int arch = FastllmCudaRuntimeArch();
    if (arch < 70) {
        auto kernel = packedQkv ? RopeAppendCache<true> : RopeAppendCache<false>;
        for (const auto &descriptor : descriptors)
            kernel<<<heads + 2 * kvHeads + (indexDim != 0), 128>>>(descriptor,
                heads, kvHeads, dim, valueDim, indexDim, rotaryDim, theta,
                __float2bfloat16_rn(valueScale), window, ring);
        CheckLaunch();
        return true;
    }
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    constexpr int queryHeadsPerTile = 8;
    auto canTileQueryHeads = [&](const RopeCacheRow *first, int size) {
        return heads >= 32 && dim == 192 && valueDim == 128 && rotaryDim == 64 &&
            std::all_of(first, first + size, [](const RopeCacheRow &row) {
                return !row.fp4 && (!row.qkv || ((uintptr_t(row.qkv) | uintptr_t(row.q)) & 15) == 0);
            });
    };
    const bool staged = std::any_of(rows.begin(), rows.end(),
        [](const FastllmNaiveRopeCacheRow &r) { return r.verifyOffset >= 0 || r.cacheOffset >= 0; });
#if CUDART_VERSION >= 12010
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    const bool vectorVerify = arch >= 90 && packedQkv && (arch == 90 || count >= 8) && dim == 192 && valueDim == 128 &&
        rotaryDim == 64 && !descriptors.front().fp4 &&
        !(reinterpret_cast<uintptr_t>(q.cudaData) % alignof(uint4)) &&
        !(reinterpret_cast<uintptr_t>(packedQkv->cudaData) % alignof(uint4));
#else
    constexpr bool vectorVerify = false;
#endif
    if (staged && !ring && window == kSwaWindow && indexDim == 0 && (vectorVerify || count > kRopeCacheBatch) &&
        CanPackVerifyRope(descriptors, heads, kvHeads, dim, valueDim)) {
        for (int first = 0; first < count; first += kVerifyRopeRows) {
            const int n = std::min(kVerifyRopeRows, count - first);
            VerifyRopeBatch batch{};
            batch.geometry = descriptors[first];
            for (int i = 0; i < n; ++i)
                batch.rows[i] = {descriptors[first + i].cache, descriptors[first + i].key,
                    descriptors[first + i].value, descriptors[first + i].verifyOffset};
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
            if (vectorVerify) {
                const int vectors = (heads + kvHeads) * 24 + kvHeads * 16;
                VerifyPackedSwaRope<<<dim3(n, (vectors + 255) / 256), 256>>>(
                    batch, heads, kvHeads, theta, __float2bfloat16_rn(valueScale));
                continue;
            }
#endif
            if (canTileQueryHeads(descriptors.data() + first, n)) {
                auto tiled = packedQkv ? RequestRope<true, VerifyRopeBatch, 0, false, queryHeadsPerTile>
                                       : RequestRope<false, VerifyRopeBatch, 0, false, queryHeadsPerTile>;
                tiled<<<dim3(n, (heads + queryHeadsPerTile - 1) / queryHeadsPerTile), 128>>>(batch, heads, kvHeads, dim, valueDim,
                    0, rotaryDim, theta, __float2bfloat16_rn(valueScale), window, false);
                continue;
            }
            auto kernel = packedQkv ? VerifyRopeAppendCache<true> : VerifyRopeAppendCache<false>;
            kernel<<<dim3(heads + 2 * kvHeads, n), 128>>>(batch, heads, kvHeads, dim,
                valueDim, rotaryDim, theta, __float2bfloat16_rn(valueScale));
        }
        CheckLaunch();
        return true;
    }
    // Compact only graph-bound decode requests with the screened geometry.
    // Validate the complete batch before any kernel can modify Q or KV.
    const bool compactGeometry = !staged && count >= 80 && count <= kCompactRopeRequests &&
        heads == 16 && kvHeads == (ring ? 2 : 1) && dim == 192 && valueDim == 128 &&
        rotaryDim == 64 && indexDim == (ring ? 0 : 128) && window == (ring ? 128 : 0);
    if (compactGeometry && arch == 90) {
        CompactRopeRequests packed{};
        if (PackRope(descriptors.data(), count, packed)) {
            auto kernel = packedQkv ? RequestRope<true, CompactRopeRequests, 1>
                                    : RequestRope<false, CompactRopeRequests, 1>;
            if (ring)
                kernel = packedQkv ? RequestRope<true, CompactRopeRequests, 2>
                                   : RequestRope<false, CompactRopeRequests, 2>;
            else if (packed.fp4)
                kernel = packedQkv ? RequestRope<true, CompactRopeRequests, 1, true>
                                   : RequestRope<false, CompactRopeRequests, 1, true>;
            kernel<<<count, 128>>>(packed, heads, kvHeads, dim, valueDim, indexDim,
                rotaryDim, theta, __float2bfloat16_rn(valueScale), window, ring);
            CheckLaunch();
            return true;
        }
    }
#endif
    // Single-launch compact path for uniform-stride paged caches (e.g. Full/DSA verify
    // with 256..1024 rows) so large batches avoid splitting across 192-row chunks.
#if CUDART_VERSION >= 12010
    if (!staged && packedQkv && count > kRopeCacheBatch && count <= kPackedPagedRopeLimit &&
        rotaryDim > 0 && rotaryDim <= 192 && rotaryDim % 2 == 0 && rotaryDim <= dim &&
        (!indexDim || (indexDim == 128 && rotaryDim <= indexDim)) &&
        canTileQueryHeads(descriptors.data(), count)) {
        const auto &d0 = descriptors[0];
        const int qStride = heads * dim;
        const int qkvStride = (heads + kvHeads) * dim + kvHeads * valueDim;
        bool uniform = d0.cache != nullptr && d0.q != nullptr && d0.qkv != nullptr &&
            d0.positions != nullptr && d0.length != nullptr && !d0.fp4 && !d0.ringVerify;
        for (int i = 0; uniform && i < count; ++i) {
            const auto &r = descriptors[i];
            uniform = r.cache != nullptr &&
                r.q == d0.q + size_t(i) * qStride &&
                r.qkv == d0.qkv + size_t(i) * qkvStride &&
                r.indexKey == (d0.indexKey ? d0.indexKey + size_t(i) * indexDim : nullptr) &&
                r.positions == d0.positions + i &&
                r.length == d0.length + i &&
                r.keyRows == d0.keyRows && r.valueRows == d0.valueRows &&
                r.pageLen == d0.pageLen && r.fp8 == d0.fp8 &&
                r.scaledIndexer == d0.scaledIndexer && r.separateIndex == d0.separateIndex &&
                r.indexPageLen == d0.indexPageLen && r.indexContextRank == d0.indexContextRank &&
                !r.fp4 && r.indexFp8 == d0.indexFp8 && !r.ringVerify;
        }
        if (uniform) {
            PackedPagedRopeBatch packed{};
            packed.q = d0.q; packed.qkv = d0.qkv; packed.indexKey = d0.indexKey;
            packed.positions = d0.positions; packed.length = d0.length;
            packed.qStride = qStride; packed.qkvStride = qkvStride; packed.indexStride = indexDim;
            packed.keyRows = d0.keyRows; packed.valueRows = d0.valueRows;
            packed.pageLen = d0.pageLen; packed.indexPageLen = d0.indexPageLen;
            packed.indexContextRank = d0.indexContextRank;
            packed.fp8 = d0.fp8; packed.scaledIndexer = d0.scaledIndexer;
            packed.separateIndex = d0.separateIndex; packed.fp4 = false; packed.indexFp8 = d0.indexFp8;
            for (int i = 0; i < count; ++i) packed.caches[i] = descriptors[i].cache;
            RequestRope<true, PackedPagedRopeBatch, 0, false, queryHeadsPerTile><<<
                dim3(count, (heads + queryHeadsPerTile - 1) / queryHeadsPerTile), 128>>>(
                packed, heads, kvHeads, dim, valueDim, indexDim, rotaryDim, theta,
                __float2bfloat16_rn(valueScale), window, ring);
            CheckLaunch();
            return true;
        }
    }
#endif
    // Validate every cache before launching, so a fallback cannot double-rotate Q.
    for (int first = 0; first < count; first += kRopeCacheBatch) {
        const int batchSize = std::min(kRopeCacheBatch, count - first);
        RopeCacheBatch batch{};
        std::copy_n(descriptors.begin() + first, batchSize, batch.rows);
        // Tiled RequestRope launches batchSize * (heads/8) CTAs, saturating SM90
        // from batchSize >= 8 while amortizing RoPE angles and vectorizing KV writes.
        const bool ropeEligible = !staged && rotaryDim > 0 &&
            std::none_of(batch.rows, batch.rows + batchSize, [](const auto &r) { return r.fp4; }) &&
            rotaryDim <= 192 && rotaryDim % 2 == 0 && rotaryDim <= dim &&
            (!indexDim || (indexDim == 128 && rotaryDim <= indexDim));
        if (ropeEligible && batchSize >= 8 && canTileQueryHeads(batch.rows, batchSize)) {
            auto tiled = packedQkv ? RequestRope<true, RopeCacheBatch, 0, false, queryHeadsPerTile>
                                   : RequestRope<false, RopeCacheBatch, 0, false, queryHeadsPerTile>;
            tiled<<<dim3(batchSize, (heads + queryHeadsPerTile - 1) / queryHeadsPerTile), 128>>>(batch, heads, kvHeads, dim, valueDim,
                indexDim, rotaryDim, theta, __float2bfloat16_rn(valueScale), window, ring);
            continue;
        }
        const bool requestFusion = ropeEligible && batchSize >= 80;
        auto kernel = requestFusion ? (packedQkv ? RequestRope<true> : RequestRope<false>)
                                    : (packedQkv ? BatchRopeAppendCache<true> : BatchRopeAppendCache<false>);
        const dim3 grid = requestFusion ? dim3(batchSize)
            : dim3(heads + 2 * kvHeads + (indexDim != 0), batchSize);
        kernel<<<grid, 128>>>(batch,
            heads, kvHeads, dim, valueDim, indexDim, rotaryDim, theta,
            __float2bfloat16_rn(valueScale), window, ring);
    }
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveDSAFront(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        const fastllm::Data &indexWeight, const fastllm::Data &indexNorm,
        const fastllm::Data &indexBias, fastllm::Data &raw, fastllm::Data &index,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const std::vector<int> &capacities, const fastllm::Data &liveKeys,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool orderedProjection) {
#ifdef FASTLLM_NAIVE_DSA_FRONT
    using namespace fastllm;
    namespace front = naive_dsa_front;
    // This resource configuration has been measured on SM103. Other images,
    // larger batches and alternate geometry keep the existing operators.
    const int count = rows.size(), device = FastllmCudaGetDevice();
    if (FastllmCudaRuntimeArch() != 103 || count < 1 || count > 8 || (orderedProjection && count > 7) ||
        capacities.size() != rows.size() || heads != 8 || kvHeads != 1 ||
        dim != 192 || valueDim != 128 || rotaryDim <= 0 || rotaryDim > 128 ||
        rotaryDim % 2 || !bias.dims.empty()) return false;
    auto tensor = [&](const Data &x, DataType type, const std::vector<int> &shape) {
        if (x.dataType != type || x.dataDevice != DataDevice::CUDA ||
            x.dataDeviceIds != std::vector<int>{device} || !x.cudaData ||
            uintptr_t(x.cudaData) % 16 || x.dims != shape || x.strides.size() != shape.size()) return false;
        size_t stride = 1;
        for (int i = int(shape.size()) - 1; i >= 0; --i) {
            if (x.strides[i] != stride) return false;
            stride *= shape[i];
        }
        return true;
    };
    for (const Data *x : {&input, &weight, &bias, &indexWeight, &indexNorm, &indexBias,
            (const Data *)&raw, (const Data *)&index, (const Data *)&q, &k, &v, &positions, &liveKeys, &sink})
        if (&output == x) return false;
    if ((output.isFake || output.cudaDataBorrowed) && !tensor(output, BFLOAT16, {1, count, 1024})) return false;
    if (!tensor(input, BFLOAT16, {1, count, 4096}) ||
        !tensor(weight, BFLOAT16, {1856, 4096}) ||
        !tensor(indexWeight, BFLOAT16, {128, 4096}) ||
        !tensor(indexNorm, FLOAT32, {128}) || !tensor(indexBias, FLOAT32, {128}) ||
        !tensor(raw, BFLOAT16, {1, count, 1856}) ||
        !tensor(index, BFLOAT16, {1, count, 128}) ||
        (!sink.dims.empty() && !tensor(sink, FLOAT32, {8}))) return false;
    for (const auto &row : rows) {
        for (const Data *cache : {(const Data *)row.key, (const Data *)row.value, row.indexCache}) {
            if (!cache) continue;
            if (cache->isPagedKVCache && (!cache->pagedKVCacheData || cache->pageLen <= 0 ||
                !cache->pagedKVCacheData->cudaData ||
                cache->pagedKVCacheData->dataDevice != DataDevice::CUDA ||
                cache->pagedKVCacheData->dataDeviceIds != std::vector<int>{device})) return false;
        }
    }
    std::vector<RopeCacheRow> descriptors;
    int indexDim = 0;
    if (!PrepareBatchRopeCache(q, k, v, positions, rows, liveKeys, heads, kvHeads,
            dim, valueDim, rotaryDim, theta, valueScale, 0, &raw, false,
            descriptors, indexDim) || indexDim != 128) return false;
    front::Args a{};
    for (int b = 0; b < count; ++b) {
        const auto &r = descriptors[b];
        if (r.fp8 || r.fp4 || r.ringVerify || rows[b].cacheOffset >= 0 ||
            rows[b].verifyOffset >= 0 || capacities[b] < 1 || capacities[b] > 2048 ||
            capacities[b] > std::min(r.keyRows, r.valueRows) ||
            r.indexKey != (const BF16 *)index.cudaData + b * 128 ||
            uintptr_t(r.q) % 16 || uintptr_t(r.key) % 16 || uintptr_t(r.value) % 16 ||
            (r.cache && uintptr_t(r.cache) % alignof(void *))) return false;
        a.cache[b] = r;
        for (int previous = 0; previous < b; ++previous) {
            const auto &other = descriptors[previous];
            a.sharedRows = a.sharedRows || (r.cache && r.cache == other.cache) ||
                r.key == other.key || r.value == other.value;
        }
        auto &d = a.attention.rows[b];
        d.key = r.key; d.value = r.value; d.liveKeys = r.length;
        d.capacity = capacities[b]; d.length = capacities[b];
        d.keyStride = 192 + (r.separateIndex ? 0 : r.scaledIndexer ? FastllmNaiveIndexerBytes / 2 : 128);
        d.cache = r.cache; d.keyPages = r.keyPages; d.valuePages = r.valuePages;
        d.pageLen = r.pageLen; d.poolTokens = std::min(r.keyRows, r.valueRows);
    }
    // Reject overlapping public views before allocating scratch or issuing any
    // writes. Dynamic tables retain the caller's same disjoint binding contract.
    struct Range { const void *p; size_t n; };
    std::vector<Range> writes{{raw.cudaData, raw.GetBytes()}, {index.cudaData, index.GetBytes()},
        {q.cudaData, q.GetBytes()}, {output.cudaData, output.cudaData ? size_t(count) * 1024 * 2 : 0}};
    std::vector<Range> reads{{input.cudaData, input.GetBytes()}, {weight.cudaData, weight.GetBytes()},
        {indexWeight.cudaData, indexWeight.GetBytes()}, {indexNorm.cudaData, indexNorm.GetBytes()},
        {indexBias.cudaData, indexBias.GetBytes()}, {positions.cudaData, positions.GetBytes()},
        {liveKeys.cudaData, liveKeys.GetBytes()}, {sink.cudaData, sink.GetBytes()}};
    auto disjoint = [](Range x, Range y) {
        if (!x.p || !y.p || !x.n || !y.n) return true;
        uintptr_t a = uintptr_t(x.p), b = uintptr_t(y.p);
        return a <= b ? b - a >= x.n : a - b >= y.n;
    };
    std::vector<Range> cacheWrites;
    for (int row = 0; row < count; ++row) {
        const auto &r = descriptors[row];
        // Requests may share a physical pool. The cache allocator owns page
        // exclusivity, including inactive padded rows and later table rebinding.
        reads.push_back({r.cache, r.cache ? size_t(r.pageLen ? (r.separateIndex ? 5 : 4) : (r.separateIndex ? 3 : 2)) * sizeof(void *) : 0});
        if (r.pageLen) {
            size_t bytes = size_t((capacities[row] + r.pageLen - 1) / r.pageLen) * sizeof(int);
            reads.push_back({r.keyPages, bytes}); reads.push_back({r.valuePages, bytes});
        }
        cacheWrites.push_back({r.key, r.pageLen ? rows[row].key->pagedKVCacheData->GetBytes() :
            size_t(r.keyRows) * a.attention.rows[row].keyStride * 2});
        cacheWrites.push_back({r.value, r.pageLen ? rows[row].value->pagedKVCacheData->GetBytes() :
            size_t(r.valueRows) * 128 * 2});
        if (r.separateIndex) cacheWrites.push_back({r.indexCache, r.pageLen ?
            rows[row].indexCache->pagedKVCacheData->GetBytes() :
            size_t(r.keyRows) * (r.scaledIndexer ? FastllmNaiveIndexerBytes : 256)});
    }
    for (size_t i = 0; i < writes.size(); ++i) {
        for (const auto &r : reads) if (!disjoint(writes[i], r)) return false;
        for (const auto &r : cacheWrites) if (!disjoint(writes[i], r)) return false;
        for (size_t j = 0; j < i; ++j) if (!disjoint(writes[i], writes[j])) return false;
    }
    for (const auto &w : cacheWrites)
        for (const auto &r : reads) if (!disjoint(w, r)) return false;
    const int bucket = count <= 1 ? 1 : count <= 2 ? 2 : count <= 4 ? 4 : 8;
    auto kernel = bucket == 1 ? front::Front<1> : bucket == 2 ? front::Front<2> :
        bucket == 4 ? front::Front<4> : front::Front<8>;
    if (orderedProjection) kernel = bucket == 1 ? front::Front<1, true> : bucket == 2 ? front::Front<2, true> :
        bucket == 4 ? front::Front<4, true> : front::Front<8, true>;
    const size_t shared = orderedProjection ? sizeof(naive_dsa_split::Storage) : bucket == 1 ? front::SharedBytes<1>() : bucket == 2 ? front::SharedBytes<2>() :
        bucket == 4 ? front::SharedBytes<4>() : front::SharedBytes<8>();
    static thread_local std::map<std::pair<int, int>, bool> support;
    auto found = support.find({device, orderedProjection ? -bucket : bucket});
    if (found == support.end()) {
        cudaDeviceProp properties{};
        int resident = 0;
        cudaFuncAttributes attributes{};
        bool ok = cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 80 && cudaGetDeviceProperties(&properties, device) == cudaSuccess && properties.cooperativeLaunch &&
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, front::Threads, shared) == cudaSuccess &&
            resident * properties.multiProcessorCount >= front::Blocks;
        if (!ok) cudaGetLastError();
        found = support.emplace(std::make_pair(device, orderedProjection ? -bucket : bucket), ok).first;
    }
    if (!found->second) return false;
    Output(output, BFLOAT16, {1, count, 1024});
    Output(scratch.attentionPartial, FLOAT32, {FastllmNaiveDSABatchLimit, 1, naive_dsa_split::Scratch});
    bool initialize = !scratch.attentionCompletion.cudaData ||
        scratch.attentionCompletion.Count(0) < FastllmNaiveDSABatchLimit;
    Output(scratch.attentionCompletion, INT32, {FastllmNaiveDSABatchLimit, 1});
    if (initialize) AssertInFastLLM(cudaMemsetAsync(scratch.attentionCompletion.cudaData, 0,
        FastllmNaiveDSABatchLimit * sizeof(unsigned), cudaStreamPerThread) == cudaSuccess,
        "Cannot initialize fused DSA completion counters.");
    const bool initReady = !scratch.dsaFrontReady.cudaData;
    Output(scratch.dsaFrontReady, INT32, {front::Blocks + 8 * 10});
    if (initReady) AssertInFastLLM(cudaMemsetAsync(scratch.dsaFrontReady.cudaData, 0,
        scratch.dsaFrontReady.GetBytes(), cudaStreamPerThread) == cudaSuccess,
        "Cannot initialize fused DSA readiness tags.");
    a.ready = (unsigned *)scratch.dsaFrontReady.cudaData;
    a.input = (const BF16 *)input.cudaData; a.weight = (const BF16 *)weight.cudaData;
    a.indexWeight = (const BF16 *)indexWeight.cudaData;
    a.normWeight = (const float *)indexNorm.cudaData; a.normBias = (const float *)indexBias.cudaData;
    a.raw = (BF16 *)raw.cudaData; a.index = (BF16 *)index.cudaData; a.query = (BF16 *)q.cudaData;
    a.sink = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    a.output = (BF16 *)output.cudaData; a.partial = (float *)scratch.attentionPartial.cudaData;
    a.completion = (unsigned *)scratch.attentionCompletion.cudaData;
    a.rows = count; a.rotary = rotaryDim; a.theta = theta; a.valueScale = valueScale;
    void *args[] = {&a};
    AssertInFastLLM(cudaLaunchCooperativeKernel((const void *)kernel, front::Blocks, front::Threads,
        args, shared, cudaStreamPerThread) == cudaSuccess, "Fused DSA cooperative launch failed.");
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

namespace {
bool SwaQkvAttentionSupported() {
    static thread_local std::map<int, bool> supported;
    const int device = FastllmCudaGetDevice();
    auto found = supported.find(device);
    if (found != supported.end()) return found->second;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return false;
    auto kernel = swa_qkv_core::QkvAttention;
    cudaDeviceProp prop{}; int resident = 0;
    const bool ok = BulkKernelSupported(kernel, swa_qkv_rows::InputBytes, 80) &&
        cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.cooperativeLaunch &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, swa_qkv_core::Threads,
            swa_qkv_rows::InputBytes) == cudaSuccess && resident * prop.multiProcessorCount >= swa_qkv_core::Blocks;
    if (!ok) cudaGetLastError();
    return supported.emplace(device, ok).first->second;
}
}

static bool BatchQkvRopeAppendCache(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window, bool ring,
        fastllm::Data &scratch, const fastllm::Data *sink, fastllm::Data *attention) {
    // SWA verification writes private candidate slots; no candidate overwrites
    // the ring prefix. MMA shares weights across rows, with ordered GEMV fallback.
    static const bool swaQkvEnabled = fastllm_swa_settings::QkvEnabled();
    const int smallCount = rows.size();
    // Reuse BF16 weights across candidate rows; larger batches retain GEMM.
    const bool verify = !ring && smallCount >= 1 && smallCount <= 16 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &r) { return r.verifyOffset >= 0; });
    // Eight rows retain the faster staged QKV and separate attention kernels.
    if (attention && (!verify || smallCount < 2 || smallCount > 7 || !sink ||
        !NaiveSwaCoreEnabled() || liveKeys.dataType != fastllm::INT32 || !liveKeys.cudaData ||
        liveKeys.dataDevice != input.dataDevice || liveKeys.dataDeviceIds != input.dataDeviceIds ||
        liveKeys.Count(0) != smallCount)) return false;
    if (swaQkvEnabled && FastllmCudaRuntimeArch() == 103 &&
        ((smallCount == 1 && ring) || verify) && heads == 8 && kvHeads == 1 &&
        dim == 192 && valueDim == 128 && rotaryDim == 64 && window == 128 && bias.dims.empty()) {
        auto matrix = [&](const fastllm::Data &x, const std::vector<int> &shape) {
            if (x.dataType != fastllm::BFLOAT16 || x.dataDevice != fastllm::DataDevice::CUDA ||
                x.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
                !x.cudaData || (reinterpret_cast<uintptr_t>(x.cudaData) & 15) ||
                x.dims != shape || x.strides.size() != shape.size()) return false;
            size_t stride = 1;
            for (int i = int(shape.size()) - 1; i >= 0; --i) {
                if (x.strides[i] != stride) return false;
                stride *= shape[i];
            }
            return true;
        };
        std::vector<RopeCacheRow> descriptors;
        int indexDim = 0;
        if (matrix(input, {1, smallCount, 4096}) && matrix(weight, {1856, 4096}) &&
            PrepareBatchRopeCache(q, k, v, positions, rows, liveKeys, heads, kvHeads,
                dim, valueDim, rotaryDim, theta, valueScale, window, nullptr, ring,
                descriptors, indexDim) && indexDim == 0 && std::isfinite(theta) &&
            theta > 0 && std::isfinite(valueScale)) {
            if (attention && (!matrix(*attention, {1, smallCount, 1024}) ||
                (!sink->dims.empty() && (sink->dataType != fastllm::FLOAT32 ||
                 sink->dims != std::vector<int>{8} || sink->strides != std::vector<uint64_t>{1} ||
                 sink->dataDevice != input.dataDevice || sink->dataDeviceIds != input.dataDeviceIds ||
                 !sink->cudaData || uintptr_t(sink->cudaData) % 4)))) return false;
            struct Range { const void *p; size_t n; };
            auto disjoint = [](Range a, Range b) {
                if (!a.p || !b.p || !a.n || !b.n) return true;
                uintptr_t x = uintptr_t(a.p), y = uintptr_t(b.p);
                return x <= y ? y - x >= a.n : x - y >= b.n;
            };
            std::vector<Range> reads{{input.cudaData, input.GetBytes()}, {weight.cudaData, weight.GetBytes()},
                {positions.cudaData, positions.GetBytes()}, {liveKeys.cudaData, liveKeys.GetBytes()}};
            if (attention && !sink->dims.empty()) reads.push_back({sink->cudaData, sink->GetBytes()});
            std::vector<Range> keys, values;
            SwaQkvBatch batch{};
            for (int i = 0; i < smallCount; ++i) {
                const auto &r = descriptors[i];
                if (r.fp8 || r.fp4 || r.pageLen || r.separateIndex || rows[i].cacheOffset >= 0 ||
                    (!verify && rows[i].verifyOffset >= 0) || r.keyRows < 128 || r.valueRows < 128 ||
                    uintptr_t(r.key) % 16 || uintptr_t(r.value) % 16 ||
                    (r.cache && uintptr_t(r.cache) % alignof(void *))) return false;
                keys.push_back({r.key, size_t(r.keyRows) * 192 * 2});
                values.push_back({r.value, size_t(r.valueRows) * 128 * 2});
                reads.push_back({r.cache, r.cache ? 2 * sizeof(void *) : 0});
                batch.rows[i] = {r.key, r.value, r.cache, verify ? r.verifyOffset : -1};
                // Shared candidates may alias only the identical cache view and
                // must own distinct write slots. Dynamic rebinding obeys this contract.
                for (int j = 0; j < i; ++j) {
                    const bool sharedKey = r.key == descriptors[j].key;
                    const bool sharedValue = r.value == descriptors[j].value;
                    if ((!disjoint(keys[i], keys[j]) && !sharedKey) ||
                        (!disjoint(values[i], values[j]) && !sharedValue) ||
                        ((sharedKey || sharedValue || (r.cache && r.cache == descriptors[j].cache)) &&
                         (!verify || r.verifyOffset == descriptors[j].verifyOffset))) return false;
                }
            }
            const Range query{q.cudaData, q.GetBytes()};
            if (uintptr_t(query.p) % 16) return false;
            for (auto r : reads) {
                if (!disjoint(query, r)) return false;
                for (int i = 0; i < smallCount; ++i)
                    if (!disjoint(keys[i], r) || !disjoint(values[i], r)) return false;
            }
            for (int i = 0; i < smallCount; ++i) {
                if (!disjoint(query, keys[i]) || !disjoint(query, values[i])) return false;
                for (int j = 0; j < smallCount; ++j) if (!disjoint(keys[i], values[j])) return false;
            }
            if (attention) {
                const Range target{attention->cudaData, attention->GetBytes()};
                if (!disjoint(target, query)) return false;
                for (auto r : reads) if (!disjoint(target, r)) return false;
                for (int i = 0; i < smallCount; ++i)
                    if (!disjoint(target, keys[i]) || !disjoint(target, values[i])) return false;
                if (!SwaQkvAttentionSupported()) return false;
                BatchSwaKeys bindings{};
                bindings.length = (const int *)liveKeys.cudaData;
                for (int i = 0; i < smallCount; ++i) {
                    const auto &r = descriptors[i];
                    bindings.rows[i] = {r.key, r.value, r.cache, false, true, 0, r.verifyOffset};
                }
                auto *x = (const BF16 *)input.cudaData, *w = (const BF16 *)weight.cudaData;
                auto *query = (BF16 *)q.cudaData, *out = (BF16 *)attention->cudaData;
                auto *pos = (const float *)positions.cudaData;
                auto *live = (const int *)liveKeys.cudaData;
                const float *bias = sink->dims.empty() ? nullptr : (const float *)sink->cudaData;
                int count = smallCount;
                void *args[] = {&x, &w, &query, &out, &batch, &bindings, &pos, &live,
                                &count, &theta, &valueScale, &bias};
                fastllm::AssertInFastLLM(cudaLaunchCooperativeKernel((const void *)swa_qkv_core::QkvAttention,
                    swa_qkv_core::Blocks, swa_qkv_core::Threads, args, swa_qkv_rows::InputBytes,
                    cudaStreamPerThread) == cudaSuccess, "SWA QKV/attention cooperative launch failed.");
                CheckLaunch();
                return true;
            }
            const bool staged = verify && smallCount == 8 && BulkKernelSupported(
                swa_qkv_rows::QkvRope<true>, swa_qkv_rows::StagingBytes, 80);
            const bool mma = staged || (verify && smallCount >= 2 && BulkKernelSupported(
                swa_qkv_rows::QkvRope<false>, swa_qkv_rows::InputBytes, 80));
            // A lower-architecture image or insufficient shared memory must not
            // silently execute the guarded MMA body. Keep ordered GEMV/GEMM.
            if (verify && smallCount >= 8 && !mma) return false;
            if (mma) {
                auto kernel = staged ? swa_qkv_rows::QkvRope<true> : swa_qkv_rows::QkvRope<false>;
                const int shared = staged ? swa_qkv_rows::StagingBytes : swa_qkv_rows::InputBytes;
                kernel<<<dim3(116, (smallCount + 7) / 8), swa_qkv_rows::Threads,
                    shared, cudaStreamPerThread>>>(
                    (const BF16 *)input.cudaData, (const BF16 *)weight.cudaData, (BF16 *)q.cudaData,
                    batch, (const float *)positions.cudaData, (const int *)liveKeys.cudaData,
                    smallCount, theta, valueScale);
            } else if (verify)
                NaiveSwaQkvVerify<<<dim3(1568, smallCount), 32, 0, cudaStreamPerThread>>>(
                    (const BF16 *)input.cudaData, (const BF16 *)weight.cudaData, (BF16 *)q.cudaData,
                    batch, (const float *)positions.cudaData, (const int *)liveKeys.cudaData, theta, valueScale);
            else {
                const auto &r = descriptors.front();
                NaiveSwaQkvRope<<<1568, 32, 0, cudaStreamPerThread>>>(
                    (const BF16 *)input.cudaData, (const BF16 *)weight.cudaData, (BF16 *)q.cudaData,
                    r.key, r.value, r.cache, (const float *)positions.cudaData,
                    (const int *)liveKeys.cudaData, theta, valueScale);
            }
            CheckLaunch();
            return true;
        }
    }
    if (attention) return false;
#ifdef FASTLLM_ENABLE_NAIVE_QKV_SM90
    using namespace fastllm;
    const int count = rows.size();
    if (std::any_of(rows.begin(), rows.end(), [](const FastllmNaiveRopeCacheRow &r) {
            return r.verifyOffset >= 0 || r.cacheOffset >= 0; })) return false;
    if (count < 1 || count > 256 || heads != 8 || kvHeads != 1 || dim != 192 ||
        valueDim != 128 || rotaryDim != 64 || !bias.dims.empty() ||
        (window && (!ring || window != 128)) || FastllmCudaRuntimeArch() != 90) return false;
    auto matrix = [&](const Data &x, const std::vector<int> &shape) {
        if (x.dataType != BFLOAT16 || x.dataDevice != DataDevice::CUDA ||
            x.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
            !x.cudaData || (reinterpret_cast<uintptr_t>(x.cudaData) & 15) ||
            x.dims != shape || x.strides.size() != shape.size()) return false;
        size_t stride = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) {
            if (x.strides[i] != stride) return false;
            stride *= shape[i];
        }
        return true;
    };
    if (!matrix(input, {1, count, 4096}) || !matrix(weight, {1856, 4096})) return false;
    std::vector<RopeCacheRow> descriptors;
    int indexDim = 0;
    if (!PrepareBatchRopeCache(q, k, v, positions, rows, liveKeys, heads, kvHeads,
            dim, valueDim, rotaryDim, theta, valueScale, window, nullptr, ring,
            descriptors, indexDim) || (indexDim && indexDim != 128)) return false;
    const auto &first = descriptors.front();
    if (!first.cache || first.separateIndex || first.fp4) return false;
    for (int b = 0; b < count; ++b) {
        const auto &r = descriptors[b];
        if (r.cache != first.cache + b * 4 || r.keyRows != first.keyRows ||
            r.valueRows != first.valueRows || r.pageLen != first.pageLen || r.fp8 != first.fp8 || r.scaledIndexer != first.scaledIndexer ||
            (indexDim && r.indexKey != first.indexKey + b * 128)) return false;
    }
    if (!naive_qkv::Prepare()) return false;
    if (count > 1) {
        // Reuse the O-projection buffer after Indexer consumes its temporary.
        // Reserve the monotonic envelope: capturing a smaller batch later must
        // never relocate a shared graph allocation at split-K boundaries.
        int units = count <= 16 ? count * 8 : std::max(256, count * 2);
        scratch.dataType = BFLOAT16;
        scratch.Resize({1, units, 1856 * 2}); // FP32 partials in BF16-sized storage.
        scratch.ToDevice(input.dataDevice, input.dataDeviceIds, false);
        scratch.Allocate(false);
    }
    naive_qkv::Params params{(BF16 *)q.cudaData, first.indexKey,
        (const float *)positions.cudaData, (const int *)liveKeys.cudaData, first.cache,
        theta, __float2bfloat16_rn(valueScale), first.pageLen, first.keyRows, first.valueRows, ring, first.fp8, first.scaledIndexer};
    naive_qkv::Launch((const BF16 *)input.cudaData, (const BF16 *)weight.cudaData,
        params, count, count > 1 ? (float *)scratch.cudaData : nullptr);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveBatchQkvRopeAppendCache(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window, bool ring,
        fastllm::Data &scratch) {
    return BatchQkvRopeAppendCache(input, weight, bias, q, k, v, positions, rows,
        liveKeys, heads, kvHeads, dim, valueDim, rotaryDim, theta, valueScale, window, ring, scratch, nullptr, nullptr);
}

bool FastllmCudaNaiveSwaQkvAttention(const fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias,
        fastllm::Data &q, const fastllm::Data &k, const fastllm::Data &v,
        const fastllm::Data &positions, const std::vector<FastllmNaiveRopeCacheRow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int valueDim,
        int rotaryDim, float theta, float valueScale, int window,
        const fastllm::Data &sink, fastllm::Data &attention) {
    fastllm::Data unused;
    return BatchQkvRopeAppendCache(input, weight, bias, q, k, v, positions, rows,
        liveKeys, heads, kvHeads, dim, valueDim, rotaryDim, theta, valueScale, window, false, unused, &sink, &attention);
}

bool FastllmCudaNaiveIndexerKeyNorm(fastllm::Data &input,
        const fastllm::Data &weight, const fastllm::Data &bias) {
    using namespace fastllm;
    const std::vector<int> device{FastllmCudaGetDevice()};
    auto resident = [&](const Data &x, DataType type) {
        return x.dataType == type && x.dataDevice == DataDevice::CUDA &&
            x.dataDeviceIds == device && x.cudaData;
    };
    if (!resident(input, BFLOAT16) || !resident(weight, FLOAT32) || !resident(bias, FLOAT32) ||
        input.dims.size() != 3 || input.dims[0] != 1 || input.dims[1] <= 0 ||
        input.dims[2] != 128 || input.strides.size() != 3 || input.strides[1] != 128 ||
        input.strides[2] != 1 || weight.Count(0) != 128 || bias.Count(0) != 128) return false;
    IndexerKeyNorm<<<input.dims[1], 64>>>((BF16 *)input.cudaData,
        (const float *)weight.cudaData, (const float *)bias.cudaData);
    CheckLaunch();
    return true;
}

bool FastllmCudaNaiveQuantizeIndexer(const fastllm::Data &input,
        fastllm::Data &values, fastllm::Data &scales, bool roundScale) {
#ifdef FASTLLM_NAIVE_DSA_MMA
    using namespace fastllm;
    if (input.dataDevice != DataDevice::CUDA || input.dataType != BFLOAT16 ||
        input.cudaData == nullptr || input.dims.empty() || input.dims.back() != 128 ||
        input.Count(0) == 0 || input.Count(0) / 128 > INT_MAX ||
        input.strides.back() != 1) return false;
    const int rows = input.Count(0) / 128;
    Output(values, BFLOAT16, input.dims);
    auto dims = input.dims; dims.pop_back();
    if (dims.empty()) dims.push_back(1);
    Output(scales, FLOAT32, dims);
    naive_dsa_mma::QuantizeIndexer<<<rows, 128>>>(
        (const BF16 *)input.cudaData, (BF16 *)values.cudaData,
        (float *)scales.cudaData, 128, 0, roundScale);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}

void FastllmCudaNaiveRestoreIndexerRows(fastllm::Data &indices, int ranks) {
    using namespace fastllm;
    AssertInFastLLM(indices.dataType == INT32 && indices.dataDevice == DataDevice::CUDA &&
        indices.cudaData && indices.dataDeviceIds.size() == 1 &&
        indices.dims.size() == 2 && indices.dims[0] > 0 &&
        indices.dims[1] > 0 && (ranks == 2 || ranks == 4 || ranks == 8) &&
        indices.dims[0] % (2 * ranks) == 0 && indices.Count(0) / (2 * ranks) <= INT_MAX,
        "Invalid balanced Indexer row layout.");
    const int count = indices.Count(0) / (2 * ranks);
    const int blocks = (count - 1) / 256 + 1;
    FastllmCudaSetDevice(indices.dataDeviceIds[0]);
    if (ranks == 2) RestoreBalancedRows<2><<<blocks, 256>>>((int *)indices.cudaData, count);
    else if (ranks == 4) RestoreBalancedRows<4><<<blocks, 256>>>((int *)indices.cudaData, count);
    else RestoreBalancedRows<8><<<blocks, 256>>>((int *)indices.cudaData, count);
    CheckLaunch();
}

#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
static unsigned LaunchFP8ShortlistIndexer(const naive_indexer::FP8Entry *entries, int count,
                                          int *const *outputs, fastllm::NaiveIndexerCompute compute) {
    using namespace fastllm;
    const bool direct = compute == NaiveIndexerCompute::FP8Direct;
    naive_indexer::FP8Entry eligible[8];
    if (count < 1 || count > 8) return 0;
    for (int i = 0; i < count; ++i) {
        eligible[i] = entries[i];
        if (entries[i].keys <= 4096) eligible[i].rows = 0;
    }
    Data stagedStorage(FP8_E4M3);
    naive_indexer::FP8Entry staged[8];
    unsigned mask = naive_indexer::LaunchFP8(eligible, count, stagedStorage, staged);
    for (int i = 0; i < count; ++i) if (mask & (1u << i)) {
        const auto &e = staged[i];
        const BF16 *expanded = nullptr;
        Data candidates, offsets;
        const int parts = e.part ? 2 : 1;
        for (int part = 0; part < parts; ++part) {
            const int partRows = e.part ? e.part : e.rows;
            for (int offset = 0; offset < partRows; offset += 512) {
                const int rows = std::min(512, partRows - offset), first = part * partRows + offset;
                Output(candidates, INT32, {rows, 4096, 2});
                Output(offsets, INT32, {2, rows});
                auto *selected = (unsigned long long *)candidates.cudaData;
                auto *ends = (int *)offsets.cudaData;
                const int past = e.past + first + (part ? e.gap : 0);
                int *indices = outputs[i] + (size_t)first * 2048;
                LaunchSelectTopKCompact(e.scores + (size_t)first * e.keys, selected, ends,
                    rows, e.keys, past, direct ? 2048 : 3072, 4096);
                if (direct) {
                    // Selection already packs ordered FP8 scores and the lower-index tie breaker.
                    SortTopKCompact<false, 128><<<rows, 128>>>(selected, ends, indices, rows, 4096, 2048, e.keys);
                    continue;
                }
                if (!first && naive_indexer::StageRefinementKeys(e, rows))
                    expanded = (const BF16 *)e.scores;
                naive_indexer::FP8Entry tile = e;
                tile.q += (size_t)first * 2048; tile.scales += first * 16; tile.weights += first * 16;
                tile.rows = rows; tile.past = past; tile.part = tile.gap = 0;
                naive_indexer::RefineFP8(tile, selected, ends, 4096, expanded);
                SortTopKCompact<true, 128><<<rows, 128>>>(selected, ends, indices, rows, 4096, 2048, e.keys);
            }
        }
    }
    return mask;
}
#endif

#ifdef FASTLLM_ENABLE_BLACKWELL_DSA
bool FastllmCudaTryBlackwellScoreAttention(const FastllmNaivePrefillAttentionItem &, const fastllm::Data &,
    int, int, int, int, const fastllm::Data &, const fastllm::Data &);
#endif
namespace {
struct PairedIndexerAttention {
    const FastllmNaivePrefillAttentionItem &item;
    const fastllm::Data &sink, &scratch;
    int heads, kvHeads, dim, valueDim;
};
}

static bool NaiveIndexer(const fastllm::Data &query, const fastllm::Data &weights,
                            const fastllm::Data &packedKeys, int heads, int dim,
                            int queryStart, int topK, bool fp8Query, fastllm::Data &indices, bool peerKeys, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute,
        const PairedIndexerAttention *paired, bool longPrefill = false, bool sortOutput = true) {
    using namespace fastllm;
    // Indexer quantization is defined on 128-element blocks. The score kernel
    // has a general head-count path, but a different block width is unsupported.
    AssertInFastLLM(dim == 128 && heads > 0 && query.dims.size() == 3 &&
        query.dims[0] == 1 && query.dims[1] > 0 && query.dims[2] == (int64_t)heads * dim &&
        packedKeys.dims.size() == 3 && packedKeys.dims[0] == 1 &&
        packedKeys.dims[2] >= (packedKeys.kvCacheFp8Indexer ? FastllmNaiveIndexerBytes / packedKeys.unitSize : dim) &&
        queryStart >= 0 && (int64_t)queryStart + query.dims[1] <= packedKeys.dims[1] && topK > 0 &&
        query.dataType == BFLOAT16 && FastllmNaiveKVType(packedKeys.dataType) && weights.dataType == BFLOAT16 &&
        query.dataDevice == DataDevice::CUDA && packedKeys.dataDevice == DataDevice::CUDA &&
        weights.dataDevice == DataDevice::CUDA && (peerKeys || query.dataDeviceIds == packedKeys.dataDeviceIds) &&
        query.dataDeviceIds == weights.dataDeviceIds && query.cudaData && packedKeys.cudaData &&
        weights.cudaData && weights.Count(0) == (uint64_t)query.dims[1] * heads,
        "Invalid Naive-N0.5 Indexer layout (requires 128-element BF16 blocks).");
    int queries = query.dims[1], keys = packedKeys.dims[1];
#if defined(FASTLLM_NAIVE_DSA_MMA) && defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)
    const bool usePrefillSet = longPrefill && topK == 2048 && queryStart >= 16384;
    if (usePrefillSet && !peerKeys && fp8Query && heads == 16 && queries >= 16 &&
            FastllmCudaFlashInferDataTypeSupported(DataType::BFLOAT16)) {
        const int arch = FastllmCudaRuntimeArch();
        if (arch == 100 || arch == 103) {
            constexpr int maxSetChunk = 4736; // 2 full waves (296 CTAs x 16 queries), ~233 MB workspace
            const int numChunks = (queries + maxSetChunk - 1) / maxSetChunk;
            const int eqChunk = std::min(maxSetChunk, ((queries + numChunks - 1) / numChunks + 15) / 16 * 16);
            const int eqGroups = (eqChunk + 15) / 16;
            const int eqRem = eqGroups % 148;
            const int chunkRows = (eqGroups >= 148 && (eqRem == 0 || eqRem >= 132)) ? eqChunk : maxSetChunk;
            const int maxChunk = std::min(queries, chunkRows);
            const int stride = packedKeys.dims[2];
            const size_t pairsBytes = size_t(maxChunk) * 6144 * sizeof(unsigned long long);
            const size_t sampleBytes = size_t(2048) * (128 + sizeof(float) + size_t(maxChunk) * sizeof(float));
            const size_t wsBytes = std::max(pairsBytes, sampleBytes);
            Data q, qScale, localScores;
            Data &scores = scoreScratch ? *scoreScratch : localScores;
            Output(indices, INT32, {queries, topK});
            Output(q, DataType::BFLOAT16, {maxChunk, heads, dim});
            Output(qScale, DataType::FLOAT32, {maxChunk, heads});
            Output(scores, DataType::FLOAT32, {1, (int)((wsBytes + sizeof(float) - 1) / sizeof(float))});
            bool allOk = true;
            for (int first = 0; first < queries; first += chunkRows) {
                const int count = std::min(chunkRows, queries - first);
                if (!FastllmCudaNaivePrefillSetSm100(
                        static_cast<const BF16 *>(query.cudaData) + size_t(first) * heads * dim,
                        static_cast<const BF16 *>(weights.cudaData) + size_t(first) * heads,
                        FastllmNaiveKV(packedKeys), stride, count, keys, queryStart + first,
                        q.cudaData, q.GetBytes(),
                        static_cast<float *>(qScale.cudaData),
                        static_cast<float *>(scores.cudaData),
                        scores.isFake || scores.cudaDataBorrowed ? scores.GetBytes() : scores.expansionBytes,
                        static_cast<int *>(indices.cudaData) + size_t(first) * topK,
                        cudaStreamPerThread, sortOutput)) {
                    allOk = false;
                    break;
                }
            }
            if (allOk) {
                CheckLaunch();
                return false;
            }
        }
    }
#endif
    // Bound prefill score storage even when a ragged tail cannot use TP
    // query sharding. Keep 64-row boundaries and merge a short final tile
    // so splitting does not switch its score arithmetic to the decode or
    // small-query fallback. The final tile adds at most 63 score rows.
    constexpr size_t scoreBudget = size_t(256) << 20;
    const int scoreRows = std::max<size_t>(64, scoreBudget / (size_t(keys) * sizeof(float)) / 64 * 64);
    if (queries > scoreRows + 63) {
        Output(indices, INT32, {queries, topK});
        for (int first = 0; first < queries;) {
            int count = std::min(scoreRows, queries - first);
            if (queries - first - count < 64) count = queries - first;
            Data tileQuery(BFLOAT16, {1, count, heads * dim});
            Data tileWeights(BFLOAT16, {1, count, heads});
            Data tileIndices(INT32, {count, topK});
            tileQuery.FakeFrom(query, size_t(first) * heads * dim * query.unitSize);
            tileWeights.FakeFrom(weights, size_t(first) * heads * weights.unitSize);
            tileIndices.FakeFrom(indices, size_t(first) * topK * sizeof(int));
            NaiveIndexer(tileQuery, tileWeights, packedKeys, heads, dim,
                queryStart + first, topK, fp8Query, tileIndices, peerKeys, scoreScratch, compute,
                nullptr, longPrefill, sortOutput);
            first += count;
        }
        return false;
    }
    int stride = packedKeys.dims[2];
    bool fp8IndicesReady = false;
    bool decodeTopK = queries == 1 && heads == 16;
    int selectBlocks = decodeTopK ? CooperativeTopKBlocks(queryStart + 1, topK) : 0;
    Data q, k, localScores, positions;
    Data &scores = scoreScratch ? *scoreScratch : localScores;
    Output(scores, decodeTopK ? INT32 : FLOAT32, {queries, keys});
    if (decodeTopK && !selectBlocks) Output(positions, INT32, {keys});
    IndexerTopKOutput topKOutput{(unsigned *)scores.cudaData, (int *)positions.cudaData};
#ifdef FASTLLM_NAIVE_DSA_MMA
    using naive_dsa_mma::kKeys;
    using naive_dsa_mma::kThreads;
    // Q retains E4M3 values and FP32 scales; the cache descriptor selects K storage.
    // Decode tiles over keys; larger prefill chunks also share K across queries.
    if (fp8Query && heads == 16 && (queries == 1 ||
        (queries >= 32 && (int64_t)queries * keys >= 1024 * 1024)) &&
        FastllmCudaFlashInferDataTypeSupported(DataType::BFLOAT16)) {
        Data qScale;
        Output(q, DataType::BFLOAT16, {queries, heads, dim});
        Output(qScale, DataType::FLOAT32, {queries, heads});
        const int arch = queries > 1 ? FastllmCudaRuntimeArch() : 0;
        bool scored = false;
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM100
        if (!peerKeys && (arch == 100 || arch == 103)) {
            void *packed = q.cudaData;
            size_t packedBytes = q.GetBytes();
            // Layouts that need packed K can borrow the dead score tail for a larger tile.
            // TopK can reuse it as soon as scoring finishes on this stream.
            const size_t used = (scores.GetBytes() + 127) & ~size_t(127);
            if (longPrefill && scoreScratch && !scores.isFake && !scores.cudaDataBorrowed &&
                    scores.expansionBytes > used) {
                const size_t available = std::min<size_t>(scores.expansionBytes - used, size_t(32) << 20);
                if (available > packedBytes) {
                    packed = static_cast<char *>(scores.cudaData) + used;
                    packedBytes = available;
                }
            }
            if (usePrefillSet && queries >= 128) {
                Output(indices, INT32, {queries, topK});
                if (FastllmCudaNaivePrefillSetSm100(static_cast<const BF16 *>(query.cudaData),
                        static_cast<const BF16 *>(weights.cudaData), FastllmNaiveKV(packedKeys),
                        stride, queries, keys, queryStart, q.cudaData, q.GetBytes(),
                        static_cast<float *>(qScale.cudaData), static_cast<float *>(scores.cudaData),
                        scores.isFake || scores.cudaDataBorrowed ? scores.GetBytes() : scores.expansionBytes,
                        static_cast<int *>(indices.cudaData), cudaStreamPerThread, sortOutput)) {
                    CheckLaunch();
                    return false; // Indices are ready; the caller still runs attention.
                }
            }
            scored = FastllmCudaNaivePrefillIndexerSm100(static_cast<const BF16 *>(query.cudaData),
                static_cast<const BF16 *>(weights.cudaData), FastllmNaiveKV(packedKeys), stride, queries, keys,
                queryStart, packed, packedBytes, static_cast<float *>(qScale.cudaData),
                static_cast<float *>(scores.cudaData), cudaStreamPerThread);
        }
#endif
        if (!scored) {
            naive_dsa_mma::QuantizeIndexer<<<queries * heads, 128>>>(
                (const BF16 *)query.cudaData, (BF16 *)q.cudaData,
                (float *)qScale.cudaData, dim, 0);
            if (queries == 1) {
                naive_dsa_mma::IndexerDecodeScores<<<(keys + kKeys - 1) / kKeys, kThreads>>>(
                    (const BF16 *)q.cudaData, FastllmNaiveKV(packedKeys),
                    (const float *)qScale.cudaData, (const BF16 *)weights.cudaData,
                    topKOutput, stride, keys, queryStart);
            }
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
            // WGMMA's smaller query tile repeats more K reads. For shared peer KV,
            // use the larger MMA tile below to reduce traffic to the owning GPU.
            else if ([&]() {
                naive_indexer::FP8Entry entry{FastllmNaiveKV(packedKeys),
                    (const BF16 *)q.cudaData, (const BF16 *)weights.cudaData, (const float *)qScale.cudaData,
                    (float *)scores.cudaData, queries, keys, queryStart, stride};
                if (compute == fastllm::NaiveIndexerCompute::Auto || topK != 2048) return false;
                Output(indices, INT32, {queries, topK});
                int *output = (int *)indices.cudaData;
                return fp8IndicesReady = LaunchFP8ShortlistIndexer(&entry, 1, &output, compute) != 0;
            }()) {}
            else if (!peerKeys && naive_indexer::Prepare()) {
                naive_indexer::Launch((const BF16 *)q.cudaData, FastllmNaiveKV(packedKeys),
                    (const float *)qScale.cudaData, (const BF16 *)weights.cudaData,
                    (float *)scores.cudaData, queries, keys, queryStart, stride);
            }
#endif
            else {
                // TopK consumes only each row's causal prefix. Blocks beyond
                // the final query's prefix cannot contribute any selected key.
                const bool pipeline = arch == 90 || (!peerKeys && (arch == 100 || arch == 103) &&
                    queries >= 4096 && keys >= 4096 && packedKeys.dataType == FP8_E4M3);
                const int rows = pipeline ? 32 : 64;
                auto kernel = pipeline ? naive_dsa_mma::IndexerScores<true> : naive_dsa_mma::IndexerScores<false>;
                kernel<<<dim3((queryStart + queries + kKeys - 1) / kKeys,
                    (queries + rows - 1) / rows), rows * 4>>>(
                    (const BF16 *)q.cudaData, FastllmNaiveKV(packedKeys),
                    (const float *)qScale.cudaData, (const BF16 *)weights.cudaData,
                    (float *)scores.cudaData, queries, keys, queryStart, stride, 0, 0);
            }
        }
    } else
#endif
    {
        Output(q, DataType::FLOAT32, {queries, heads, dim});
        RoundIndexer<<<queries * heads, 128>>>((const BF16 *)query.cudaData,
            (float *)q.cudaData, dim, 0, fp8Query);
        if (decodeTopK) {
            IndexScoresDecode<<<(keys + 7) / 8, 256>>>((const float *)q.cudaData,
                FastllmNaiveKV(packedKeys), (const BF16 *)weights.cudaData,
                topKOutput, stride, keys, queryStart);
        } else {
            Output(k, DataType::FLOAT32, {keys, dim});
            RoundIndexer<<<keys, 128>>>(FastllmNaiveKV(packedKeys),
                (float *)k.cudaData, stride, stride - dim, false);
            if (queries > 1 && heads == 16) {
                // A larger tile amortizes operand loads once there are enough tiles
                // to fill the GPU. Keep the smaller tile for short/underfilled work.
                if ((int64_t)queries * keys >= 128 * 1024) {
                    constexpr int keysPerBlock = kIndexerKeysPerWarp * kIndexerWarps;
                    IndexScoresPrefillTiled<<<dim3((keys + keysPerBlock - 1) / keysPerBlock,
                        (queries + kIndexerQueryTile - 1) / kIndexerQueryTile), kIndexerWarps * 32>>>(
                        (const float *)q.cudaData, (const float *)k.cudaData,
                        (const BF16 *)weights.cudaData, (float *)scores.cudaData, queries, keys, queryStart);
                } else {
                    IndexScoresPrefill<<<dim3((keys + 7) / 8, queries), 256>>>((const float *)q.cudaData,
                        (const float *)k.cudaData, (const BF16 *)weights.cudaData,
                        (float *)scores.cudaData, keys, queryStart);
                }
            } else {
                IndexScores<<<dim3((keys + 7) / 8, queries), 256>>>((const float *)q.cudaData,
                    (const float *)k.cudaData, (const BF16 *)weights.cudaData,
                    (float *)scores.cudaData, heads, keys, queryStart);
            }
        }
    }
    CheckLaunch();
    if (fp8IndicesReady) return false;
#ifdef FASTLLM_ENABLE_BLACKWELL_DSA
    if (paired && FastllmCudaTryBlackwellScoreAttention(paired->item, paired->sink, paired->heads,
            paired->kvHeads, paired->dim, paired->valueDim, paired->scratch, scores)) return true;
#endif
    // The selector derives positions directly; CUB's fallback uses emitted positions.
    if (selectBlocks) {
        CooperativeTopK((const unsigned *)scores.cudaData, queryStart + 1, selectBlocks, indices);
        return false;
    }
    if (decodeTopK) {
        SortTopKPairs((const unsigned *)scores.cudaData, (const int *)positions.cudaData,
            queryStart + 1, topK, indices);
        CheckLaunch();
    } else {
        // The per-rank prefill score buffer is exclusively owned by this
        // forward. Its unused tail is safe until the next operator on this stream.
        const size_t used = (scores.GetBytes() + 7) & ~size_t(7);
        const size_t spare = scoreScratch && !scores.isFake && !scores.cudaDataBorrowed && scores.expansionBytes > used
            ? scores.expansionBytes - used : 0;
        FastllmCudaNaiveTopK(scores, queryStart, topK, indices,
                            spare ? static_cast<char *>(scores.cudaData) + used : nullptr, spare);
    }
    return false;
}

void FastllmCudaNaiveIndexer(const fastllm::Data &query, const fastllm::Data &weights,
        const fastllm::Data &keys, int heads, int dim, int past, int topK, bool fp8Query,
        fastllm::Data &indices, bool peer, fastllm::Data *scratch, bool fp8Compute) {
    FastllmCudaNaiveIndexer(
        query, weights, keys, heads, dim, past, topK, fp8Query, indices, peer, scratch,
        fastllm::NaiveIndexerComputeFromFP8(fp8Compute));
}

void FastllmCudaNaiveIndexer(const fastllm::Data &query, const fastllm::Data &weights,
        const fastllm::Data &keys, int heads, int dim, int past, int topK, bool fp8Query,
        fastllm::Data &indices, bool peer, fastllm::Data *scratch, fastllm::NaiveIndexerCompute compute) {
    NaiveIndexer(query, weights, keys, heads, dim, past, topK, fp8Query, indices, peer, scratch, compute, nullptr);
}

void FastllmCudaNaivePrefillIndexedAttention(const FastllmNaivePrefillIndexerItem &index,
        const FastllmNaivePrefillAttentionItem &attention, const fastllm::Data &sink,
        int indexHeads, int indexDim, int topK, bool fp8Query, bool fp8Compute,
        int heads, int kvHeads, int dim, int valueDim, fastllm::Data *scoreScratch,
        const fastllm::Data &attentionScratch) {
    FastllmCudaNaivePrefillIndexedAttention(
        index, attention, sink, indexHeads, indexDim, topK, fp8Query,
        fastllm::NaiveIndexerComputeFromFP8(fp8Compute), heads, kvHeads, dim, valueDim,
        scoreScratch, attentionScratch);
}

void FastllmCudaNaivePrefillIndexedAttention(const FastllmNaivePrefillIndexerItem &index,
        const FastllmNaivePrefillAttentionItem &attention, const fastllm::Data &sink,
        int indexHeads, int indexDim, int topK, bool fp8Query, fastllm::NaiveIndexerCompute compute,
        int heads, int kvHeads, int dim, int valueDim, fastllm::Data *scoreScratch,
        const fastllm::Data &attentionScratch) {
    const PairedIndexerAttention paired{attention, sink, attentionScratch, heads, kvHeads, dim, valueDim};
    // The scheduler retains a second Data view for deferred attention. Its
    // indices have the same allocation, offset, device and logical shape.
    const bool sharedIndices = index.indices == attention.indices ||
        (attention.indices && index.indices->cudaData && index.indices->cudaData == attention.indices->cudaData &&
         index.indices->dataType == fastllm::INT32 && attention.indices->dataType == fastllm::INT32 &&
         index.indices->dataDeviceIds == attention.indices->dataDeviceIds &&
         index.indices->dims == attention.indices->dims && index.indices->dims.size() == 2 &&
         index.indices->dims[0] == index.query->dims[1] && index.indices->dims[1] == topK);
    const bool longPrefill = topK == 2048 && index.keys->dims[1] > 16384 &&
        sharedIndices && FastllmCudaHasBlackwellIndexerAttention();
    const bool consumed = NaiveIndexer(*index.query, *index.weights, *index.keys, indexHeads, indexDim,
        index.past, topK, fp8Query, *index.indices, false, scoreScratch, compute,
        longPrefill ? nullptr : &paired, longPrefill, !longPrefill);
    if (!consumed) FastllmCudaNaiveBatchIndexerAttention({attention}, sink, heads, kvHeads, dim, valueDim, attentionScratch);
}


#ifdef FASTLLM_NAIVE_DSA_MMA
static bool BalancedIndexerSupported(const fastllm::Data &query, const fastllm::Data &weights,
                                     const fastllm::Data &keys, int past, int rank, int ranks, bool fp8Query,
                                     bool peerKeys) {
    using namespace fastllm;
    if (!peerKeys || !fp8Query || FastllmCudaRuntimeArch() != 90 || (ranks != 2 && ranks != 4 && ranks != 8) ||
        rank < 0 || rank >= ranks || query.dataType != BFLOAT16 || weights.dataType != BFLOAT16 ||
        !FastllmNaiveKVType(keys.dataType) || query.dataDevice != DataDevice::CUDA ||
        weights.dataDevice != DataDevice::CUDA || keys.dataDevice != DataDevice::CUDA ||
        query.dataDeviceIds != weights.dataDeviceIds || !query.cudaData || !weights.cudaData || !keys.cudaData ||
        query.dims.size() != 3 || query.dims[0] != 1 || query.dims[2] != 2048 || query.dims[1] <= 0 ||
        query.dims[1] % (ranks * 128) || weights.Count(0) != (size_t)query.dims[1] * 16 || keys.dims.size() != 3 ||
        keys.dims[0] != 1 || keys.dims[2] < (keys.kvCacheFp8Indexer ? FastllmNaiveIndexerBytes / keys.unitSize : 128) ||
        past < 0 || (int64_t)past + query.dims[1] > keys.dims[1] || keys.dims[1] < 8192)
        return false;
    const int part = query.dims[1] / (2 * ranks), rows = part * 2, count = keys.dims[1];
    if ((int64_t)part * count < 1024 * 1024 || (uint64_t)rows * count * sizeof(float) > (size_t(512) << 20))
        return false;
    return true;
}
#endif
// Combine only layouts that previously selected the same peer-KV MMA path.
// Return false before allocating/writing output for all other shapes.
bool FastllmCudaNaiveBalancedIndexer(const fastllm::Data &query, const fastllm::Data &weights,
                                     const fastllm::Data &keys, int past, int rank, int ranks, bool fp8Query,
                                     bool peerKeys, fastllm::Data &indices, fastllm::Data *scoreScratch, bool fp8Compute) {
    return FastllmCudaNaiveBalancedIndexer(
        query, weights, keys, past, rank, ranks, fp8Query, peerKeys, indices, scoreScratch,
        fastllm::NaiveIndexerComputeFromFP8(fp8Compute));
}

bool FastllmCudaNaiveBalancedIndexer(const fastllm::Data &query, const fastllm::Data &weights,
                                     const fastllm::Data &keys, int past, int rank, int ranks, bool fp8Query,
                                     bool peerKeys, fastllm::Data &indices, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute) {
#ifdef FASTLLM_NAIVE_DSA_MMA
    using namespace fastllm;
    if (!BalancedIndexerSupported(query, weights, keys, past, rank, ranks, fp8Query, peerKeys) ||
        !FastllmCudaFlashInferDataTypeSupported(BFLOAT16)) return false;
    const int part = query.dims[1] / (2 * ranks), rows = part * 2, count = keys.dims[1];
    const int first = rank * part, second = query.dims[1] - (rank + 1) * part;
    const int start = past + first, gap = second - first - part;
    Data q, scale, w, localScores;
    Data &scores = scoreScratch ? *scoreScratch : localScores;
    Output(q, BFLOAT16, {rows, 16, 128});
    Output(scale, FLOAT32, {rows, 16});
    Output(w, BFLOAT16, {rows, 16});
    Output(scores, FLOAT32, {rows, count});
    Output(indices, INT32, {rows, 2048});
    naive_dsa_mma::QuantizeBalancedIndexer<<<rows * 16, 128>>>(
        (const BF16 *)query.cudaData, (const BF16 *)weights.cudaData, (BF16 *)q.cudaData, (float *)scale.cudaData,
        (BF16 *)w.cudaData, part, first, second);
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
    naive_indexer::FP8Entry entry{FastllmNaiveKV(keys), (const BF16 *)q.cudaData,
        (const BF16 *)w.cudaData, (const float *)scale.cudaData, (float *)scores.cudaData,
        rows, count, start, keys.dims[2], part, gap};
    int *output = (int *)indices.cudaData;
    if (compute != fastllm::NaiveIndexerCompute::Auto && LaunchFP8ShortlistIndexer(&entry, 1, &output, compute)) {
        CheckLaunch();
        return true;
    }
#endif
    naive_dsa_mma::IndexerScores<true><<<dim3((past + second + part + 63) / 64, (rows + 31) / 32), 128>>>(
        (const BF16 *)q.cudaData, FastllmNaiveKV(keys), (const float *)scale.cudaData, (const BF16 *)w.cudaData,
        (float *)scores.cudaData, rows, count, start, keys.dims[2], part, gap);
    LaunchSelectSortTop2048((const float *)scores.cudaData, rows, count, start,
                                     (int *)indices.cudaData, part, gap);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

#ifdef FASTLLM_NAIVE_DSA_MMA
static bool LocalPrefillIndexerSupported(const fastllm::Data &q, const fastllm::Data &w,
                                         const fastllm::Data &k, int past, bool fp8Query) {
    using namespace fastllm;
    return fp8Query && FastllmCudaRuntimeArch() == 90 && q.dataType == BFLOAT16 && w.dataType == BFLOAT16 &&
        FastllmNaiveKVType(k.dataType) && q.dataDevice == DataDevice::CUDA &&
        k.dataDevice == DataDevice::CUDA && w.dataDevice == DataDevice::CUDA &&
        q.dataDeviceIds == k.dataDeviceIds && q.dataDeviceIds == w.dataDeviceIds &&
        q.cudaData && w.cudaData && k.cudaData && q.dims.size() == 3 && q.dims[0] == 1 &&
        q.dims[1] >= 32 && q.dims[2] == 2048 && w.Count(0) == (size_t)q.dims[1] * 16 &&
        k.dims.size() == 3 && k.dims[0] == 1 &&
        k.dims[2] >= (k.kvCacheFp8Indexer ? FastllmNaiveIndexerBytes / k.unitSize : 128) &&
        past >= 0 && (int64_t)past + q.dims[1] <= k.dims[1] &&
        (int64_t)q.dims[1] * k.dims[1] >= 1024 * 1024;
}
#endif

static bool BatchPrefillIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items, int rank, int ranks,
                                          bool fp8Query, bool peerKeys, fastllm::Data *scoreScratch, fastllm::NaiveIndexerCompute compute) {
#ifdef FASTLLM_NAIVE_DSA_MMA
    using namespace fastllm;
    if (items.empty() || items.size() > 8 ||
        !FastllmCudaFlashInferDataTypeSupported(BFLOAT16))
        return false;
    naive_dsa_mma::PrefillIndexerBatch batch{};
    size_t scoreCount = 0;
    int maxRows = 0, maxKeys = 0;
    // Validate the entire batch before allocating or writing any output.
    for (const auto &item : items) {
        if (!item.query || !item.weights || !item.keys || !item.indices ||
            !(ranks == 1
                ? LocalPrefillIndexerSupported(*item.query, *item.weights, *item.keys, item.past, fp8Query)
                : BalancedIndexerSupported(*item.query, *item.weights, *item.keys, item.past, rank, ranks, fp8Query, peerKeys)) ||
            item.query->dataDeviceIds != items[0].query->dataDeviceIds)
            return false;
        const auto &q = *item.query, &key = *item.keys;
        int rows = q.dims[1] / ranks, part = ranks == 1 ? 0 : rows / 2;
        auto &e = batch.entries[batch.count++];
        e.query = (const BF16 *)q.cudaData;
        e.weights = (const BF16 *)item.weights->cudaData;
        e.key = FastllmNaiveKV(key);
        // FP8 refinement reuses consumed scores for 16-byte BF16 vector loads/stores.
        // Ragged request lengths must preserve that alignment between entries.
        scoreCount = (scoreCount + 3) & ~size_t(3);
        e.scoreOffset = scoreCount;
        e.rowOffset = batch.rows;
        e.rows = rows;
        e.part = part;
        e.first = rank * part;
        e.second = ranks == 1 ? 0 : q.dims[1] - (rank + 1) * part;
        e.past = item.past;
        e.keys = key.dims[1];
        e.stride = key.dims[2];
        scoreCount += (size_t)rows * e.keys;
        if (scoreCount * sizeof(float) > (size_t(512) << 20))
            return false;
        batch.rows += rows;
        maxRows = std::max(maxRows, rows);
        maxKeys = std::max(maxKeys, e.past + (part ? e.second + part : rows));
    }
    for (int i = 0; i < batch.count; ++i) {
        Output(*items[i].indices, INT32, {batch.entries[i].rows, 2048});
        batch.entries[i].output = (int *)items[i].indices->cudaData;
    }
    Data q, scale, w, localScores;
    Data &scores = scoreScratch ? *scoreScratch : localScores;
    Output(q, BFLOAT16, {batch.rows, 16, 128});
    Output(scale, FLOAT32, {batch.rows, 16});
    Output(w, BFLOAT16, {batch.rows, 16});
    Output(scores, FLOAT32, {(int)scoreCount});
    naive_dsa_mma::QuantizeBatchIndexer<<<batch.rows * 16, 128>>>(batch, (BF16 *)q.cudaData, (float *)scale.cudaData,
                                                                  (BF16 *)w.cudaData);
    unsigned fp8Mask = 0;
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
    if (compute != fastllm::NaiveIndexerCompute::Auto) {
        naive_indexer::FP8Entry fp8Entries[8];
        int *outputs[8];
        for (int i = 0; i < batch.count; ++i) {
            const auto &e = batch.entries[i];
            outputs[i] = e.output;
            fp8Entries[i] = {e.key, (const BF16 *)q.cudaData + (size_t)e.rowOffset * 2048,
                (const BF16 *)w.cudaData + e.rowOffset * 16, (const float *)scale.cudaData + e.rowOffset * 16,
                (float *)scores.cudaData + e.scoreOffset, e.rows, e.keys, e.past + e.first, e.stride,
                e.part, e.second - e.first - e.part};
        }
        fp8Mask = LaunchFP8ShortlistIndexer(fp8Entries, batch.count, outputs, compute);
    }
#endif
    if (fp8Mask || ranks == 1) {
        for (int i = 0; i < batch.count; ++i) if (!(fp8Mask & (1u << i))) {
            const auto &item = items[i];
            if (ranks == 1) {
                FastllmCudaNaiveIndexer(*item.query, *item.weights, *item.keys, 16, 128,
                    item.past, 2048, fp8Query, *item.indices, false, scoreScratch, compute);
                continue;
            }
            AssertInFastLLM(FastllmCudaNaiveBalancedIndexer(*item.query, *item.weights, *item.keys,
                item.past, rank, ranks, fp8Query, peerKeys, *item.indices, scoreScratch, false),
                "Validated Indexer batch fallback failed.");
        }
        CheckLaunch();
        return true;
    }
    naive_dsa_mma::BatchIndexerScores<<<dim3((maxKeys + 63) / 64, (maxRows + 31) / 32, batch.count), 128>>>(
        batch, (const BF16 *)q.cudaData, (const float *)scale.cudaData, (const BF16 *)w.cudaData,
        (float *)scores.cudaData);
    SelectSortBatchTop2048<<<batch.rows, 256>>>(batch, (const float *)scores.cudaData);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}
bool FastllmCudaNaiveBatchBalancedIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
        int rank, int ranks, bool fp8Query, bool peerKeys, fastllm::Data *scratch, bool fp8Compute) {
    return FastllmCudaNaiveBatchBalancedIndexer(
        items, rank, ranks, fp8Query, peerKeys, scratch,
        fastllm::NaiveIndexerComputeFromFP8(fp8Compute));
}

bool FastllmCudaNaiveBatchBalancedIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
        int rank, int ranks, bool fp8Query, bool peerKeys, fastllm::Data *scratch, fastllm::NaiveIndexerCompute compute) {
    if (ranks != 2 && ranks != 4 && ranks != 8) return false;
    return BatchPrefillIndexer(items, rank, ranks, fp8Query, peerKeys, scratch, compute);
}

void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
        int heads, int dim, int topK, bool fp8Query, fastllm::Data *scratch, bool fp8Compute) {
    FastllmCudaNaiveBatchIndexer(
        items, heads, dim, topK, fp8Query, scratch,
        fastllm::NaiveIndexerComputeFromFP8(fp8Compute));
}

void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
        int heads, int dim, int topK, bool fp8Query, fastllm::Data *scratch, fastllm::NaiveIndexerCompute compute) {
    FastllmCudaNaiveBatchIndexer(items, heads, dim, topK, fp8Query, scratch, compute, true);
}

void FastllmCudaNaiveBatchIndexer(const std::vector<FastllmNaivePrefillIndexerItem> &items,
        int heads, int dim, int topK, bool fp8Query, fastllm::Data *scratch, fastllm::NaiveIndexerCompute compute,
        bool sortOutput) {
    using namespace fastllm;
    std::vector<FastllmNaivePrefillIndexerItem> tiles;
    std::vector<std::unique_ptr<Data>> views;
    size_t bytes = 0;
    auto flush = [&] {
        if (tiles.empty()) return;
        if (tiles.size() == 1 || !BatchPrefillIndexer(tiles, 0, 1, fp8Query, false, scratch, compute))
            for (const auto &item : tiles)
                NaiveIndexer(*item.query, *item.weights, *item.keys, heads, dim,
                    item.past, topK, fp8Query, *item.indices, false, scratch, compute, nullptr, true, sortOutput);
        tiles.clear(); views.clear(); bytes = 0;
    };
    for (const auto &item : items) {
        bool supported = false;
#ifdef FASTLLM_NAIVE_DSA_MMA
        supported = heads == 16 && dim == 128 && topK == 2048 && compute != fastllm::NaiveIndexerCompute::Auto &&
            (item.keys->dataType == FP8_E4M3 || item.keys->kvCacheFp8Indexer) &&
            LocalPrefillIndexerSupported(*item.query, *item.weights, *item.keys, item.past, fp8Query);
#endif
        if (!supported) {
            flush();
            NaiveIndexer(*item.query, *item.weights, *item.keys, heads, dim,
                item.past, topK, fp8Query, *item.indices, false, scratch, compute, nullptr, true, sortOutput);
            continue;
        }
        const int rows = item.query->dims[1], keys = item.keys->dims[1];
        // Match the ordinary Indexer's tile boundaries and its merged short tail.
        const int step = std::max<size_t>(64, (size_t(256) << 20) / (size_t(keys) * 4) / 64 * 64);
        Output(*item.indices, INT32, {rows, topK});
        for (int first = 0; first < rows;) {
            int count = std::min(step, rows - first);
            if (rows - first - count < 64) count = rows - first;
            const size_t tileBytes = size_t(count) * keys * 4;
            if (tiles.size() == 8 || bytes + tileBytes > (size_t(512) << 20)) flush();
            auto q = std::make_unique<Data>(BFLOAT16, std::vector<int>{1, count, heads * dim});
            auto w = std::make_unique<Data>(BFLOAT16, std::vector<int>{1, count, heads});
            auto out = std::make_unique<Data>(INT32, std::vector<int>{count, topK});
            q->FakeFrom(*item.query, size_t(first) * heads * dim * item.query->unitSize);
            w->FakeFrom(*item.weights, size_t(first) * heads * item.weights->unitSize);
            out->FakeFrom(*item.indices, size_t(first) * topK * sizeof(int));
            tiles.push_back({q.get(), w.get(), item.keys, out.get(), item.past + first});
            views.push_back(std::move(q)); views.push_back(std::move(w)); views.push_back(std::move(out));
            bytes += tileBytes; first += count;
        }
    }
    flush();
}

void FastllmCudaNaiveVerifyIndexer(const fastllm::Data &query,
        const fastllm::Data &weights, const fastllm::Data &packedKeys,
        int heads, int dim, int queryStart, int topK, bool fp8Query,
        fastllm::Data &indices) {
    using namespace fastllm;
    const int rows = query.dims[1];
    AssertInFastLLM(rows > 0 && rows <= 8 && queryStart >= 0 &&
        queryStart + rows <= packedKeys.dims[1], "Invalid Naive verification block.");
    if (heads == 16 && dim == 128 && topK == 2048) {
        FastllmNaiveDecodeScratch scratch;
        Data live;
        if (FastllmCudaNaiveBatchVerifyIndexer(query, weights,
                {{&packedKeys, &indices, 0, rows, queryStart}}, fp8Query, scratch, live)) return;
    }
    Output(indices, INT32, {rows, topK});
    for (int row = 0; row < rows; ++row) {
        Data q(BFLOAT16, {1, 1, heads * dim}), w(BFLOAT16, {1, 1, heads});
        Data keys(BFLOAT16, {1, queryStart + row + 1, packedKeys.dims[2]});
        Data out(INT32, {1, topK});
        q.FakeFrom(query, (size_t)row * heads * dim * sizeof(BF16));
        w.FakeFrom(weights, (size_t)row * heads * sizeof(BF16));
        keys.FakeFrom(packedKeys, 0);
        out.FakeFrom(indices, (size_t)row * topK * sizeof(int));
        FastllmCudaNaiveIndexer(q, w, keys, heads, dim, queryStart + row, topK, fp8Query, out);
    }
}

void FastllmCudaNaiveVerifyAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const fastllm::Data &sink,
        int heads, int kvHeads, int dim, int valueDim, int pastLength,
        int window, fastllm::Data &output) {
    using namespace fastllm;
    const int rows = query.dims[1];
    AssertInFastLLM(rows > 0 && rows <= 8 && pastLength >= 0 &&
        pastLength + rows <= key.dims[1], "Invalid Naive verification attention block.");
    Output(output, BFLOAT16, {1, rows, heads * valueDim});
    // Full-window, large-head eager attention may use FlashInfer. Preserve
    // that arithmetic; the compact decode kernel is exact for its own path.
    const bool compactWindow = window == kSwaWindow &&
        (heads < 64 || heads / kvHeads != 8 || pastLength + rows < kSwaWindow);
    if (dim == kSwaQkDim && valueDim == kSwaValueDim && indices.dims.empty() &&
        (compactWindow || (!window && pastLength + rows <= 256))) {
        const int first = window ? std::min(pastLength + 1, window) : pastLength + 1;
        auto *q = (const BF16 *)query.cudaData;
        FastllmNaiveKV k(key), v(value);
        auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        auto *out = (BF16 *)output.cudaData;
        // An eager caller can retain more than window-1 old rows.
        const int begin = window ? std::max(0, pastLength + 1 - window) : 0;
        k += (size_t)begin * key.dims[2];
        v += (size_t)begin * kvHeads * valueDim;
        dim3 grid(heads, rows, kSwaValueDim / kSwaOutputTile);
        if (window)
            AttentionShortDecode<kSwaWindow, int, true><<<grid, kSwaThreads>>>(
                q, k, v, bias, out, heads, kvHeads, key.dims[2], first);
        else
            AttentionShortDecode<256, int, true><<<grid, kSwaThreads>>>(
                q, k, v, bias, out, heads, kvHeads, key.dims[2], first);
        CheckLaunch();
        return;
    }
    for (int row = 0; row < rows; ++row) {
        const int end = pastLength + row + 1;
        const int begin = window ? std::max(0, end - window) : 0;
        const int length = end - begin;
        Data q(BFLOAT16, {1, 1, heads * dim});
        Data k(key.dataType, {1, length, key.dims[2]});
        Data v(value.dataType, {1, length, value.dims[2]});
        Data out(BFLOAT16, {1, 1, heads * valueDim}), selected;
        q.FakeFrom(query, (size_t)row * heads * dim * sizeof(BF16));
        k.FakeFrom(key, (size_t)begin * key.dims[2] * key.unitSize);
        v.FakeFrom(value, (size_t)begin * value.dims[2] * value.unitSize);
        out.FakeFrom(output, (size_t)row * heads * valueDim * sizeof(BF16));
        // Crossing the dense/sparse boundary inside a block must not change
        // the PV reduction tree of the earlier, still-dense positions.
        if (!indices.dims.empty() && end > indices.dims[1]) {
            selected.Resize({1, indices.dims[1]});
            selected.FakeFrom(indices, (size_t)row * indices.dims[1] * sizeof(int));
        }
        FastllmCudaNaiveAttention(q, k, v, selected, sink, heads, kvHeads, dim,
                                 valueDim, length - 1, window, out);
    }
}

// Attention consumes this loan on the calling stream after the Indexer has finished.
static size_t NaivePrefillScratchBytes(const fastllm::Data *scratch, const fastllm::Data &query) {
    if (!scratch || !scratch->cudaData || scratch->cudaDataBorrowed || scratch->dataDevice != fastllm::CUDA ||
        scratch->dataDeviceIds != query.dataDeviceIds || (uintptr_t(scratch->cudaData) & 255)) return 0;
    return scratch->isFake ? scratch->GetBytes() : scratch->expansionBytes;
}

static size_t NaiveStagedKVBytes(const fastllm::Data &cache) {
    const size_t bytes = size_t(cache.dims[1]) * cache.dims[2] * sizeof(BF16);
    return (bytes + 255) / 256 * 256;
}

static void NaivePrefillBuffer(fastllm::Data &data, fastllm::DataType type, const std::vector<int> &shape,
                               const fastllm::Data *scratch, size_t offset = 0) {
    if (scratch) {
        data.FakeFrom(*scratch, offset);
        data.dataType = type;
        data.Resize(shape);
    } else {
        Output(data, type, shape);
    }
}

static bool NaivePrefillStageFits(const fastllm::Data &key, const fastllm::Data &value,
                                  size_t scratchBytes, size_t probabilityRowBytes) {
    if (scratchBytes)
        return NaiveStagedKVBytes(key) + NaiveStagedKVBytes(value) + probabilityRowBytes <= scratchBytes;
    return uint64_t(key.dims[1]) * (key.dims[2] + value.dims[2]) * sizeof(BF16) <= (size_t(256) << 20);
}

// Expand the cache once when multiple gathers amortize reading it. Keep the
// original SIMT arithmetic for small 16:1 shards that do not use MMA.
static bool StageHopperSparseFP8(const fastllm::Data &key, const fastllm::Data &value,
        int queries, int count, int heads, int kvHeads, int arch, bool canStage) {
    return canStage && arch == 90 && count == 2048 && queries >= 64 &&
        (heads != kvHeads * 16 || (uint64_t)queries * heads >= 2048) &&
        key.dataType == fastllm::FP8_E4M3 && value.dataType == key.dataType &&
        !key.kvCacheFp8Indexer && !value.kvCacheFp8Indexer &&
        (uint64_t)key.dims[1] * 2 <= (uint64_t)queries * count;
}

static bool LaunchNaivePrefillAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const fastllm::Data &sink,
        int heads, int kvHeads, int pastLength, bool causal, int indexTile,
        fastllm::Data &output, const fastllm::Data *scratch = nullptr) {
    using namespace fastllm;
    namespace mma = naive_prefill_mma;
    const int queries = query.dims[1], keys = key.dims[1];
    const int count = indices.dims.empty() ? keys : indices.dims[1];
    if (count <= 0 || count > 2048 || (size_t)query.cudaData % 16 != 0) return false;
    const int arch = FastllmCudaRuntimeArch();
    const bool blackwellBF16 = arch == 120 && key.dataType == BFLOAT16;
    const size_t scratchBytes = NaivePrefillScratchBytes(scratch, query);
    const size_t probabilityRowBytes = size_t(heads) * 2056 * sizeof(BF16);
    const bool canStage = key.dataType == BFLOAT16 || NaivePrefillStageFits(key, value, scratchBytes,
        heads == kvHeads * 16 ? probabilityRowBytes : 0);
    const bool stageFP8 = StageHopperSparseFP8(key, value, queries, count, heads, kvHeads, arch, canStage);
    const int minRows = blackwellBF16 ? 32 : (key.dataType == FP8_E4M3 ? 2048 : 1024);
    if (heads == kvHeads * 16 && ((!stageFP8 && queries < minRows) ||
        count != 2048 || (arch != 90 && !blackwellBF16) ||
        key.dataType != value.dataType || !FastllmNaiveAttentionKVType(key.dataType) ||
        key.kvCacheFp8Indexer || value.kvCacheFp8Indexer)) return false;
    auto kernel = mma::Generic<2048>;
    size_t shared = sizeof(mma::Storage<2048>);
    int groupedHeads = 8;
    if (heads == kvHeads * 16) {
        // Keep the original normalized BF16 probabilities and 256-lane
        // softmax reduction. Online probability rounding changes model logits.
        kernel = mma::Generic<2048, 0, 2>;
        shared = sizeof(mma::Storage<2048, 2>);
        groupedHeads = 16;
    } else if (FastllmCudaRuntimeArch() == 90 &&
               BulkKernelSupported(mma::Hopper<FastllmNaiveKV>, sizeof(mma::HopperStorage), 90)) {
        kernel = mma::Hopper<FastllmNaiveKV>;
        shared = sizeof(mma::HopperStorage);
    }
    const bool stagedHopper = groupedHeads == 8 && stageFP8 &&
        BulkKernelSupported(mma::Hopper<mma::SplitBF16KV>, sizeof(mma::HopperStorage), 90);
    const bool stageKV = key.dataType != BFLOAT16 && (groupedHeads == 16 || stagedHopper);
    if (stageKV && !canStage) return false;
    const size_t keyBytes = stageKV ? NaiveStagedKVBytes(key) : 0;
    const size_t stageBytes = stageKV ? keyBytes + NaiveStagedKVBytes(value) : 0;
    const size_t legacyTileBudget = size_t(512) << 20;
    const bool borrow = scratchBytes && (groupedHeads == 16 || stagedHopper);
    if (borrow && groupedHeads == 16 && scratchBytes - stageBytes < probabilityRowBytes) return false;
    const size_t probabilityBytes = borrow ? std::min(legacyTileBudget, scratchBytes - stageBytes) : legacyTileBudget;
    const int tileRows = std::min<size_t>(queries, probabilityBytes / probabilityRowBytes);
    const bool split = groupedHeads == 16 && count == 2048 && tileRows > 0;
    // Check each split kernel against its own shared-memory requirement.
    if (split) {
        if (!BulkKernelSupported(mma::SplitQK<2048,0,2,mma::SplitBF16KV>, sizeof(mma::QKStorage<2>), 80) ||
            !BulkKernelSupported(mma::SplitNormalize<2048>, 0, 80) ||
            !BulkKernelSupported(mma::SplitPV<2048,0,2,mma::SplitBF16KV>, sizeof(mma::PVStorage<2>), 80)) return false;
    } else if (!BulkKernelSupported(kernel, shared, 80)) return false;
    Data stagedKey, stagedValue;
    const Data *readKey = &key, *readValue = &value;
    if (stagedHopper) shared = sizeof(mma::HopperStorage);
    if (stageKV) {
        // Expand each cached value once for all query tiles.
        NaivePrefillBuffer(stagedKey, BFLOAT16, key.dims, borrow ? scratch : nullptr);
        NaivePrefillBuffer(stagedValue, BFLOAT16, value.dims, borrow ? scratch : nullptr, keyBytes);
        FastllmCudaNaiveReadCache({{&key, stagedKey.cudaData, 0, keys}, {&value, stagedValue.cudaData, 0, keys}});
        readKey = &stagedKey; readValue = &stagedValue;
    }
    Output(output, BFLOAT16, {1, queries, heads * 128});
    // Split the long sparse case to keep full probabilities out of CTA
    // shared memory. Preserve the exact normalized BF16 values and PV order.
    if (split) {
        Data probabilities;
        NaivePrefillBuffer(probabilities, BFLOAT16, {tileRows, heads, 2056}, borrow ? scratch : nullptr, stageBytes);
        auto *p = (BF16 *)probabilities.cudaData;
        const auto *ids = indices.dims.empty() ? nullptr : (const int *)indices.cudaData;
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        const mma::SplitBF16KV splitKey(*readKey), splitValue(*readValue);
        // KV is staged once above. Keep absolute query/index positions while
        // reusing a bounded probability tile on the same CUDA stream.
        for (int first = 0; first < queries; first += tileRows) {
            const int rows = std::min(tileRows, queries - first);
            mma::SplitQK<2048,0,2><<<dim3(rows,heads/16),mma::QKStorage<2>::Threads,sizeof(mma::QKStorage<2>)>>>(
                (const BF16 *)query.cudaData, splitKey,
                ids, p, heads, kvHeads, key.dims[2], keys, count, pastLength, causal, indexTile, first, queries);
            mma::SplitNormalize<2048><<<dim3(heads / 4, rows),256>>>(p,bias,heads);
            mma::SplitPV<2048,0,2><<<dim3(rows,heads/16),mma::PVStorage<2>::Threads,sizeof(mma::PVStorage<2>)>>>(
                p, splitValue, ids,
                (BF16 *)output.cudaData, heads, kvHeads, keys, count,
                pastLength, causal, indexTile, first, queries);
        }
        CheckLaunch();
        return true;
    }
    auto launchFused = [&](auto fused, auto k, auto v) {
        fused<<<dim3(queries, heads / groupedHeads), 256, shared>>>(
            (const BF16 *)query.cudaData, k, v, indices.dims.empty() ? nullptr : (const int *)indices.cudaData,
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData, (BF16 *)output.cudaData,
            heads, kvHeads, key.dims[2], keys, count, pastLength, causal, indexTile);
    };
    if (stagedHopper) {
        launchFused(mma::Hopper<mma::SplitBF16KV>, mma::SplitBF16KV(*readKey), mma::SplitBF16KV(*readValue));
    } else {
        launchFused(kernel, FastllmNaiveKV(*readKey), FastllmNaiveKV(*readValue));
    }
    CheckLaunch();
    return true;
}

bool FastllmCudaNaiveBalancedAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const fastllm::Data &sink,
        int heads, int kvHeads, int pastLength, int ranks, fastllm::Data &output) {
    using namespace fastllm;
    if ((ranks != 2 && ranks != 4 && ranks != 8) || heads <= 0 || kvHeads <= 0 ||
        (heads != kvHeads * 8 && heads != kvHeads * 16) || query.dims.size() != 3 || query.dims[0] != 1 ||
        query.dims[1] < 32 || query.dims[1] % (2 * ranks) != 0 || query.dims[2] != heads * 192 ||
        key.dims.size() != 3 || value.dims.size() != 3 || key.dims[0] != 1 || value.dims[0] != 1 ||
        key.dims[1] <= 0 || value.dims[1] != key.dims[1] || key.dims[2] < kvHeads * 192 ||
        key.dims[2] % 8 != 0 || value.dims[2] != kvHeads * 128 ||
        indices.dims.size() != 2 || indices.dims[0] != query.dims[1] ||
        indices.dataType != INT32 || query.dataType != BFLOAT16 ||
        !FastllmNaiveKVType(key.dataType) || !FastllmNaiveKVType(value.dataType) ||
        (size_t)key.cudaData % 16 != 0 || (size_t)value.cudaData % 16 != 0) return false;
    return LaunchNaivePrefillAttention(query, key, value, indices, sink,
        heads, kvHeads, pastLength, true, query.dims[1] / (2 * ranks), output);
}

#ifndef FASTLLM_ENABLE_BLACKWELL_DSA
bool FastllmCudaHasBlackwellIndexerAttention() { return false; }
bool FastllmCudaTryBlackwellSwa(const FastllmNaiveStagedSwa &, const float *, int, int) { return false; }
bool FastllmCudaCanBlackwellSwaBatchMxfp8(int, int, int, int, int, FastllmMxfp8Activation) {
    return false;
}
bool FastllmCudaTryBlackwellSwaBatchMxfp8(const void *, const void *, const void *, const float *,
        const int *, const int *, int, int, int, FastllmMxfp8Activation) {
    return false;
}
bool FastllmCudaTryNaiveIndexerAttention(const FastllmNaivePrefillAttentionItem &,
        const fastllm::Data &, int, int, int, int, const fastllm::Data &) {
    return false;
}
#endif

static void NaiveBatchAttention(const std::vector<FastllmNaivePrefillAttentionItem> &items,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim, const fastllm::Data *indexerScratch) {
    using namespace fastllm;
    if (items.empty()) return;
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM90
    if (indexerScratch && FastllmCudaTrySm90FlashDsaPrefill(items, sink, heads, kvHeads, dim, valueDim)) {
        CheckLaunch();
        return;
    }
#endif
#ifdef FASTLLM_NAIVE_DSA_MMA
    naive_dsa_mma::PrefillAttentionBatch batch{};
    Data scores;
    const size_t scratchBytes = NaivePrefillScratchBytes(indexerScratch, *items.front().query);
    const size_t scoreRowBytes = size_t(std::max(heads, 1)) * 2048 * sizeof(BF16);
    const bool borrowScores = scratchBytes >= scoreRowBytes;
    const size_t budget = scratchBytes ? std::min(scratchBytes, size_t(1) << 30) : size_t(128) << 20;
    const int tileRows = std::max<size_t>(1, budget / scoreRowBytes);
    auto flush = [&] {
        if (!batch.count) return;
        NaivePrefillBuffer(scores, BFLOAT16, {batch.rows, heads, 2048}, borrowScores ? indexerScratch : nullptr);
        if (batch.count == 1) {
            const auto &e = batch.entries[0];
            naive_dsa_mma::ScoresBF16<<<dim3(batch.rows, heads / 16, 32), 256>>>(e.query, e.key, e.indices,
                (BF16 *)scores.cudaData, heads, kvHeads, e.stride, e.keys, e.past);
        } else naive_dsa_mma::BatchScores<<<dim3(batch.rows, heads / 16, 32), 256>>>(
            batch, (BF16 *)scores.cudaData, heads, kvHeads);
        naive_dsa_mma::BatchSoftmax<<<batch.rows * heads, 256>>>((BF16 *)scores.cudaData,
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData, heads);
        if (batch.count == 1) {
            const auto &e = batch.entries[0];
            naive_dsa_mma::ValuesBF16<<<dim3(batch.rows, heads / 16), 256>>>((const BF16 *)scores.cudaData,
                e.value, e.indices, e.output, heads, kvHeads, e.keys, e.past);
        } else naive_dsa_mma::BatchValues<<<dim3(batch.rows, heads / 16), 256>>>(
            batch, (const BF16 *)scores.cudaData, heads, kvHeads);
        CheckLaunch();
        batch.count = batch.rows = 0;
    };
#endif
    for (const auto &item : items) {
        if (indexerScratch && FastllmCudaTryNaiveIndexerAttention(item, sink, heads,
                kvHeads, dim, valueDim, *indexerScratch)) continue;
#ifdef FASTLLM_NAIVE_DSA_MMA
        const auto &q = *item.query, &k = *item.key, &v = *item.value, &ids = *item.indices;
        const int rows = q.dims[1], keys = k.dims[1];
        bool supported = ((rows >= 32 && (size_t)rows * heads >= 2048) ||
                (indexerScratch && rows > 0 && FastllmCudaRuntimeArch() == 90)) &&
            heads > 0 && kvHeads > 0 &&
            heads % kvHeads == 0 && (heads / kvHeads) % 16 == 0 && dim == 192 && valueDim == 128 &&
            q.dataType == BFLOAT16 && FastllmNaiveKVType(k.dataType) && FastllmNaiveKVType(v.dataType) &&
            q.dataDevice == DataDevice::CUDA && k.dataDevice == DataDevice::CUDA && v.dataDevice == DataDevice::CUDA &&
            q.dataDeviceIds == k.dataDeviceIds && q.dataDeviceIds == v.dataDeviceIds &&
            q.cudaData && k.cudaData && v.cudaData && (size_t)q.cudaData % 16 == 0 &&
            (size_t)k.cudaData % 16 == 0 && (size_t)v.cudaData % 16 == 0 && k.dims[2] % 8 == 0 &&
            ids.dataType == INT32 && ids.dims == std::vector<int>({rows, 2048}) &&
            ids.dataDevice == DataDevice::CUDA && ids.dataDeviceIds == q.dataDeviceIds && ids.cudaData &&
            FastllmCudaFlashInferDataTypeSupported(BFLOAT16);
        // Do not replace the faster fused/split dispatch or change its arithmetic.
        const bool canStage = k.dataType == BFLOAT16 || NaivePrefillStageFits(k, v, scratchBytes,
            size_t(heads) * 2056 * sizeof(BF16));
        const int arch = FastllmCudaRuntimeArch();
        if (heads == kvHeads * 16 && (rows >= (k.dataType == FP8_E4M3 ? 2048 : 1024) ||
            StageHopperSparseFP8(k, v, rows, 2048, heads, kvHeads, arch, canStage)) &&
            arch == 90 && k.dataType == v.dataType &&
            FastllmNaiveAttentionKVType(k.dataType) && !k.kvCacheFp8Indexer && !v.kvCacheFp8Indexer && canStage)
            supported = false;
        if (supported) {
            Output(*item.output, BFLOAT16, {1, rows, heads * valueDim});
            for (int first = 0; first < rows;) {
                if (batch.count == 8 || batch.rows == tileRows) flush();
                const int count = std::min(rows - first, tileRows - batch.rows);
                auto &e = batch.entries[batch.count++];
                e.query = (const BF16 *)q.cudaData + size_t(first) * heads * dim;
                e.key = FastllmNaiveKV(k); e.value = FastllmNaiveKV(v);
                e.indices = (const int *)ids.cudaData + size_t(first) * 2048;
                e.output = (BF16 *)item.output->cudaData + size_t(first) * heads * valueDim;
                e.rowOffset = batch.rows; e.keys = keys;
                e.past = item.past + first; e.stride = k.dims[2];
                batch.rows += count; first += count;
            }
            continue;
        }
        flush();
#endif
        FastllmCudaNaiveAttention(*item.query, *item.key, *item.value, *item.indices, sink,
            heads, kvHeads, dim, valueDim, item.past, 0, *item.output, true, indexerScratch);
    }
#ifdef FASTLLM_NAIVE_DSA_MMA
    flush();
#endif
}

void FastllmCudaNaiveBatchAttention(const std::vector<FastllmNaivePrefillAttentionItem> &items,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim) {
    NaiveBatchAttention(items, sink, heads, kvHeads, dim, valueDim, nullptr);
}

void FastllmCudaNaiveBatchIndexerAttention(const std::vector<FastllmNaivePrefillAttentionItem> &items,
        const fastllm::Data &sink, int heads, int kvHeads, int dim, int valueDim, const fastllm::Data &scratch) {
    NaiveBatchAttention(items, sink, heads, kvHeads, dim, valueDim, &scratch);
}

namespace fastllm::ernie55 {
namespace {
struct BoundKV {
    void *const *address;
    __device__ const BF16 *Row(int token, int stride) const {
        return static_cast<const BF16 *>(*address) + size_t(token) * stride;
    }
};
// A CTA reads 64 selected V rows with a coalesced load across channels.
constexpr int ErnieValueTile = 64;
__global__ void SelectedValues(BoundKV values, const int *ids, const float *weights, float *partials, int heads) {
    constexpr int count = 2176, dim = 256;
    const int h = blockIdx.x, part = blockIdx.y, d = threadIdx.x;
    __shared__ int rows[ErnieValueTile];
    __shared__ float prob[ErnieValueTile];
    if (d < ErnieValueTile) {
        int slot = part * ErnieValueTile + d;
        rows[d] = ids[slot];
        prob[d] = weights[h * count + slot];
    }
    __syncthreads();
    float sum = 0;
    for (int i = 0; i < ErnieValueTile; ++i)
        if (rows[i] >= 0)
            sum = fmaf(prob[i], float(values.Row(rows[i], heads * dim)[h * dim + d]), sum);
    partials[(part * heads + h) * dim + d] = sum;
}
__global__ void MergeSelectedValues(const float *partials, BF16 *out, int heads) {
    int column = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int i = 0; i < 2176 / ErnieValueTile; ++i)
        sum += partials[i * heads * 256 + column];
    out[column] = __float2bfloat16_rn(sum);
}
} // namespace
void GraphSelectedAttention(const GraphStep *step, int layer, const Data &q, const Data &sink,
                            const Data &selected, Data &scores, Data &output) {
    constexpr int count = 2176, dim = 256;
    int heads = q.dims[1];
    auto *indices = static_cast<const int *>(selected.cudaData);
    auto *prob = static_cast<float *>(scores.cudaData);
    auto *ptr = step->layers[layer].ptr;
    AttentionScores<<<dim3(heads, 1, count / 64), 256>>>(
        (const BF16 *)q.cudaData, BoundKV{ptr}, indices, prob, heads, heads, dim,
        heads * dim, DecodeKeys{&step->length, 0}, count, 0, 0, false);
    AttentionSoftmax<<<heads, 256>>>(prob, (const float *)sink.cudaData, heads, count);
    auto *partials = prob + heads * count;
    SelectedValues<<<dim3(heads, count / ErnieValueTile), dim>>>(BoundKV{ptr + 1}, indices, prob, partials, heads);
    MergeSelectedValues<<<heads, dim>>>(partials, (BF16 *)output.cudaData, heads);
}
} // namespace fastllm::ernie55

void FastllmCudaNaiveAttention(const fastllm::Data &query, const fastllm::Data &key,
                              const fastllm::Data &value, const fastllm::Data &indices,
                              const fastllm::Data &sink, int heads, int kvHeads,
                              int dim, int valueDim, int pastLength, int window,
                              fastllm::Data &output, bool causal) {
    FastllmCudaNaiveAttention(query, key, value, indices, sink, heads, kvHeads,
        dim, valueDim, pastLength, window, output, causal, nullptr);
}

void FastllmCudaNaiveAttention(const fastllm::Data &query, const fastllm::Data &key,
                              const fastllm::Data &value, const fastllm::Data &indices,
                              const fastllm::Data &sink, int heads, int kvHeads,
                              int dim, int valueDim, int pastLength, int window,
                              fastllm::Data &output, bool causal, const fastllm::Data *prefillScratch) {
    FastllmCudaNaivePrefillAttention(query, key, value, indices, sink, heads, kvHeads, dim, valueDim,
        pastLength, window, output, causal, prefillScratch, nullptr);
}

void FastllmCudaNaiveFlushSwa(const std::vector<FastllmNaiveStagedSwa> &pending,
        const fastllm::Data &sink, int heads, int kvHeads) {
    constexpr int tile = 8, limit = 32;
    for (size_t first = 0; first < pending.size(); first += limit) {
        naive_prefill_mma::StagedSwaBatch<limit> batch{};
        const int n = std::min<size_t>(limit, pending.size() - first);
        int tiles = 0;
        for (int i = 0; i < n; ++i) {
            batch.entries[i] = pending[first + i];
            tiles += (batch.entries[i].rows + tile - 1) / tile;
            batch.entries[i].endTile = tiles;
        }
#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
        const int arch = FastllmCudaRuntimeArch();
        if (arch == 100 || arch == 103) {
            auto status = naive_swa_flashinfer::RunBatch<128>(batch, n,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData, heads, kvHeads);
            fastllm::AssertInFastLLM(status == cudaSuccess, std::string("Naive batched SWA prefill: ") + cudaGetErrorString(status));
            continue;
        }
#endif
        naive_prefill_mma::SwaContiguous<tile, limit><<<dim3(tiles, heads / 8), tile * 32,
            sizeof(naive_prefill_mma::ContigWindow<tile>)>>>(batch,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData, heads, kvHeads);
    }
    if (!pending.empty()) CheckLaunch();
}

void FastllmCudaNaivePrefillAttention(const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices, const fastllm::Data &sink,
        int heads, int kvHeads, int dim, int valueDim, int pastLength, int window,
        fastllm::Data &output, bool causal, const fastllm::Data *prefillScratch,
        std::vector<FastllmNaiveStagedSwa> *pending, FastllmMxfp8PrefillOutput packed) {
    using namespace fastllm;
    int queries = query.dims[1], keys = key.dims[1];
    int count = indices.dims.empty() ? (window ? std::min(window + (causal ? 0 : queries - 1), keys) : keys) : indices.dims[1];
    const int *selected = indices.dims.empty() ? nullptr : (const int *)indices.cudaData;
    Output(output, DataType::BFLOAT16, {1, queries, heads * valueDim});
#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
    // Match FlashInfer's bottom-right causal alignment. Full-window decode
    // benefits with at least 64 Q heads and GQA 8; shorter windows stay on
    // the dedicated decode kernel. BF16 MMA requires aligned input rows.
    if (((queries >= 32 && (size_t)queries * heads >= 2048) ||
         (queries == 1 && keys == kSwaWindow && heads >= 64 && heads / kvHeads == 8)) &&
        window == kSwaWindow && causal && !selected && pastLength == keys - queries &&
        key.dataType == BFLOAT16 && value.dataType == BFLOAT16 &&
        dim == kSwaQkDim && valueDim == kSwaValueDim && key.dims[2] % 8 == 0 &&
        (size_t)query.cudaData % 16 == 0 && (size_t)key.cudaData % 16 == 0 &&
        (size_t)value.cudaData % 16 == 0 && FastllmCudaFlashInferDataTypeSupported(DataType::BFLOAT16)) {
        if (queries >= 1024 && !key.isPagedKVCache && !value.isPagedKVCache && key.dims[2] == kvHeads * dim &&
            value.dims[2] == kvHeads * valueDim && query.dataType == BFLOAT16 &&
            FastllmCudaTryBlackwellSwa({query.cudaData, key.cudaData, value.cudaData, output.cudaData,
                queries, key.dims[2], keys, pastLength, 0}, sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
                heads, kvHeads)) return;
        auto status = naive_swa_flashinfer::Run((const BF16 *)query.cudaData,
            (const BF16 *)key.cudaData, (const BF16 *)value.cudaData,
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
            (BF16 *)output.cudaData, queries, keys, heads, kvHeads, key.dims[2],
            cudaStreamPerThread, FastllmCudaRuntimeArch(), packed);
        AssertInFastLLM(status == cudaSuccess,
            std::string("Naive SWA FlashInfer: ") + cudaGetErrorString(status));
        CheckLaunch();
        return;
    }
#endif
    // Share each FP8 window across eight GQA heads. Keep the native BF16
    // score/probability rounding instead of changing the softmax algorithm.
    if (queries >= 32 && window == kSwaWindow && causal && !selected &&
        heads > 0 && kvHeads > 0 && heads == kvHeads * 8 &&
        dim == kSwaQkDim && valueDim == kSwaValueDim &&
        query.dataType == BFLOAT16 && key.dataType == FP8_E4M3 && value.dataType == FP8_E4M3 &&
        key.dims[2] % 8 == 0 && (size_t)query.cudaData % 16 == 0 &&
        (size_t)key.cudaData % 16 == 0 && (size_t)value.cudaData % 16 == 0) {
        // Neighboring causal windows overlap. Share their cache reads while
        // retaining each query's original MMA order and BF16 rounding.
        const int arch = FastllmCudaRuntimeArch();
        const bool hopperStaging = arch == 90 && (queries >= 256 || pending) && prefillScratch;
        const bool blackwellStaging = (arch == 100 || arch == 103) && queries >= 128 && prefillScratch &&
            (key.dims[2] == kvHeads * dim || queries >= 8192);
        if ((queries >= 1024 || hopperStaging || blackwellStaging) && pastLength >= 0 && count == 128 &&
            (int64_t)pastLength + queries <= keys) {
            auto grouped = naive_prefill_mma::SwaQueryTile<4>;
            size_t bytes = sizeof(naive_prefill_mma::SwaQueryStorage<4>);
            int queryTile = 4;
            if (FastllmCudaRuntimeArch() == 90 && (int64_t)queries * heads >= 65536) {
                auto registers = naive_prefill_mma::SwaRegisterTile<8>;
                const size_t registerBytes = sizeof(naive_prefill_mma::SwaRegisterStorage<8>);
                if (BulkKernelSupported(registers, registerBytes, 90)) {
                    grouped = registers; bytes = registerBytes; queryTile = 8;
                }
            }
            // Keep incomplete initial windows on the original kernel so the
            // softmax tree and BF16 rounding do not shift with left padding.
            const int initialQueries = std::min(queries, std::max(0, kSwaWindow - 1 - pastLength));
            auto initial = naive_prefill_mma::Generic<128, 128>;
            const size_t initialBytes = sizeof(naive_prefill_mma::Storage<128>);
            if (BulkKernelSupported(grouped, bytes, 80) &&
                (!initialQueries || BulkKernelSupported(initial, initialBytes, 80))) {
                FastllmNaiveKV readKey(key), readValue(value);
                int readKeys = keys, readPast = pastLength;
                const int first = std::max(0, pastLength - (kSwaWindow - 1));
                const int rows = pastLength + queries - first;
                const uint64_t stagingBytes = (uint64_t)rows * (key.dims[2] + value.dims[2]) * sizeof(BF16);
                // The caller can lend a dead activation or reserved scratch.
                // Its logical size bounds the write; no allocation or resize.
                if (prefillScratch && !FastllmCudaGraphIsCapturingFast() &&
                    prefillScratch->dataDevice == DataDevice::CUDA &&
                    prefillScratch->dataDeviceIds == query.dataDeviceIds &&
                    (prefillScratch->dataType == FLOAT32 || prefillScratch->dataType == BFLOAT16) &&
                    prefillScratch->cudaData &&
                    (uintptr_t)prefillScratch->cudaData % 16 == 0 &&
                    prefillScratch->cudaData != query.cudaData && prefillScratch->cudaData != key.cudaData &&
                    prefillScratch->cudaData != value.cudaData && prefillScratch->cudaData != output.cudaData &&
                    stagingBytes <= (size_t(256) << 20) && stagingBytes <= prefillScratch->GetBytes() &&
                    !key.kvCacheFp8Indexer && !value.kvCacheFp8Indexer) {
                    auto *stagedKey = (BF16 *)prefillScratch->cudaData;
                    auto *stagedValue = stagedKey + (size_t)rows * key.dims[2];
                    FastllmCudaNaiveReadCache({{&key, stagedKey, first, rows},
                                             {&value, stagedValue, first, rows}});
#ifdef FASTLLM_NAIVE_SWA_FLASHINFER
                    if (blackwellStaging && value.dims[2] == kvHeads * valueDim &&
                        FastllmCudaFlashInferDataTypeSupported(BFLOAT16)) {
                        // The staged view starts at the oldest visible key. Its
                        // right-aligned causal window is identical to the cache's.
                        FastllmNaiveStagedSwa item{query.cudaData, stagedKey, stagedValue, output.cudaData,
                            queries, key.dims[2], rows, rows - queries, 0};
                        const float *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
                        if (FastllmCudaTryBlackwellSwa(item, bias, heads, kvHeads)) return;
                        if (pending) {
                            pending->push_back(item);
                            return;
                        }
                        auto status = naive_swa_flashinfer::Run((const BF16 *)query.cudaData,
                            stagedKey, stagedValue, sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
                            (BF16 *)output.cudaData, queries, rows, heads, kvHeads, key.dims[2],
                            cudaStreamPerThread, arch, packed);
                        AssertInFastLLM(status == cudaSuccess,
                            std::string("Naive staged SWA prefill: ") + cudaGetErrorString(status));
                        CheckLaunch();
                        return;
                    }
#endif
                    readKey = FastllmNaiveKV(stagedKey);
                    readValue = FastllmNaiveKV(stagedValue);
                    readKeys = rows; readPast = pastLength - first;
                }
                const auto *q = (const BF16 *)query.cudaData;
                auto *out = (BF16 *)output.cudaData;
                const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
                if (initialQueries)
                    initial<<<dim3(initialQueries, heads / 8), 256, initialBytes>>>(
                        q, readKey, readValue, nullptr, bias, out, heads, kvHeads,
                        key.dims[2], readKeys, count, readPast, true, 0);
                const int fullQueries = queries - initialQueries;
                if (fullQueries <= 0) {
                    CheckLaunch();
                    return;
                }
                // Only the staged FP8 cache has contiguous BF16 rows here.
                if (hopperStaging && !readKey.fp8 && value.dims[2] == kvHeads * valueDim) {
                    const int tile = (int64_t)fullQueries * heads < 8192 ? 4 : 8;
                    auto kernel = tile == 4 ? naive_prefill_mma::SwaContiguous<4, 1>
                                            : naive_prefill_mma::SwaContiguous<8, 1>;
                    const size_t shared = tile == 4 ? sizeof(naive_prefill_mma::ContigWindow<4>)
                                                    : sizeof(naive_prefill_mma::ContigWindow<8>);
                    if (BulkKernelSupported(kernel, shared, 90)) {
                        FastllmNaiveStagedSwa item{q + (size_t)initialQueries * heads * dim,
                            readKey.base, readValue.base, out + (size_t)initialQueries * heads * valueDim,
                            fullQueries, key.dims[2], readKeys, readPast + initialQueries, 0};
                        if (pending && BulkKernelSupported(naive_prefill_mma::SwaContiguous<8, 32>,
                                sizeof(naive_prefill_mma::ContigWindow<8>), 90)) {
                            pending->push_back(item);
                        } else {
                            naive_prefill_mma::StagedSwaBatch<1> batch{{item}};
                            kernel<<<dim3((fullQueries + tile - 1) / tile, heads / 8), tile * 32, shared>>>(
                                batch, bias, heads, kvHeads);
                        }
                        CheckLaunch();
                        return;
                    }
                }
                grouped<<<dim3((fullQueries + queryTile - 1) / queryTile, heads / 8), 256, bytes>>>(
                    q + (size_t)initialQueries * heads * kSwaQkDim, readKey, readValue, bias,
                    out + (size_t)initialQueries * heads * kSwaValueDim,
                    fullQueries, heads, kvHeads, key.dims[2], readKeys, readPast + initialQueries);
                CheckLaunch();
                return;
            }
        }
        auto kernel = naive_prefill_mma::Generic<128, 128>;
        const size_t shared = sizeof(naive_prefill_mma::Storage<128>);
        if (BulkKernelSupported(kernel, shared, 80)) {
            Data stagedKey, stagedValue;
            const Data *readKey = &key, *readValue = &value;
            int readKeys = keys, readPast = pastLength;
            if (queries >= 256 &&
                !key.kvCacheFp8Indexer && !value.kvCacheFp8Indexer && pastLength >= 0 &&
                (int64_t)pastLength + queries <= keys) {
                // Only the trailing window and new rows can be attended to.
                // Expand FP8 once, preserving exact values and the existing
                // normalized BF16 probability/PV arithmetic in this kernel.
                const int first = std::max(0, pastLength - (kSwaWindow - 1));
                const int rows = pastLength + queries - first;
                if ((uint64_t)rows * (key.dims[2] + value.dims[2]) * sizeof(BF16) <= (size_t(256) << 20)) {
                    Output(stagedKey, BFLOAT16, {1, rows, key.dims[2]});
                    Output(stagedValue, BFLOAT16, {1, rows, value.dims[2]});
                    FastllmCudaNaiveReadCache({{&key, stagedKey.cudaData, first, rows},
                                             {&value, stagedValue.cudaData, first, rows}});
                    readKey = &stagedKey; readValue = &stagedValue;
                    readKeys = rows; readPast = pastLength - first;
                }
            }
            kernel<<<dim3(queries, heads / 8), 256, shared>>>(
                (const BF16 *)query.cudaData, FastllmNaiveKV(*readKey), FastllmNaiveKV(*readValue), nullptr,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
                (BF16 *)output.cudaData, heads, kvHeads, key.dims[2], readKeys, count, readPast, true, 0);
            CheckLaunch();
            return;
        }
    }
    if (queries == 1 && window == kSwaWindow && causal && !selected &&
        keys > 0 && keys <= kSwaWindow && pastLength == keys - 1 &&
        dim == kSwaQkDim && valueDim == kSwaValueDim && key.dims[2] == kvHeads * dim) {
        AttentionShortDecode<kSwaWindow><<<dim3(heads, 1, kSwaValueDim / kSwaOutputTile), kSwaThreads>>>(
            (const BF16 *)query.cudaData,
            FastllmNaiveKV(key), FastllmNaiveKV(value),
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
            (BF16 *)output.cudaData, heads, kvHeads, key.dims[2], keys);
        CheckLaunch();
        return;
    }
    if (queries == 1 && window == 0 && causal && !selected &&
        keys > 0 && keys <= 256 && pastLength == keys - 1 &&
        dim == kSwaQkDim && valueDim == kSwaValueDim) {
        AttentionShortDecode<256><<<dim3(heads, 1, kSwaValueDim / kSwaOutputTile), kSwaThreads>>>(
            (const BF16 *)query.cudaData,
            FastllmNaiveKV(key), FastllmNaiveKV(value),
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
            (BF16 *)output.cudaData, heads, kvHeads, key.dims[2], keys);
        CheckLaunch();
        return;
    }
    if (count <= 256) {
        AttentionShort<<<dim3(heads, queries), 256>>>((const BF16 *)query.cudaData,
            FastllmNaiveKV(key), FastllmNaiveKV(value), selected,
            sink.dims.empty() ? nullptr : (const float *)sink.cudaData, (BF16 *)output.cudaData,
            heads, kvHeads, dim, valueDim, key.dims[2], keys, count, pastLength, window, causal);
        CheckLaunch();
        return;
    }
    // Sequence-split PV also matters for TP shards: a handful of local
    // heads otherwise leaves the long serial PV loop almost un-parallelized.
    const bool splitDecode = queries == 1 && window == 0 && count == kDecodePVKeys && heads >= 4;
    const bool groupedDecode = splitDecode && heads % kvHeads == 0 && (heads / kvHeads) % 4 == 0;
    const bool sharedDecode = groupedDecode && (heads / kvHeads) % kDecodeSharedHeads == 0;
    const bool prefillShape = queries >= 32 && window == 0 && heads % kvHeads == 0 &&
        dim == naive_prefill::QkDim &&
        valueDim == naive_prefill::ValueDim && key.dims[2] % 8 == 0 &&
        (size_t)key.cudaData % 16 == 0 && (size_t)value.cudaData % 16 == 0;
    // Sixteen Q heads share the gathered KV tile. Retain the existing
    // fallback and all normalized BF16 score/probability rounding points.
    const bool tiledPrefill = prefillShape && heads / kvHeads == naive_prefill::Heads;
    if (prefillShape && (tiledPrefill || heads == kvHeads * 16) &&
        LaunchNaivePrefillAttention(query, key, value, indices, sink,
            heads, kvHeads, pastLength, causal, 0, output, prefillScratch)) return;
    // Tile query rows only. Kernel selection uses the original shape so a short
    // final tile retains the same score, softmax and PV reduction order.
    const Data *loan = window == 0 ? prefillScratch : nullptr;
    const size_t scratchBytes = NaivePrefillScratchBytes(loan, query);
    const size_t scoreRowBytes = size_t(heads) * count * sizeof(float);
    const bool borrowScores = scratchBytes >= scoreRowBytes;
    const size_t budget = scratchBytes ? scratchBytes : size_t(128) << 20;
    const int tileRows = std::min<size_t>(queries, std::max<size_t>(1, budget / scoreRowBytes));
    Data scores;
    NaivePrefillBuffer(scores, FLOAT32, {tileRows, heads, count}, borrowScores ? loan : nullptr);
    for (int first = 0; first < queries; first += tileRows) {
        const int rows = std::min(queries - first, tileRows), tilePast = pastLength + first;
        const int *tileIndices = selected ? selected + size_t(first) * count : nullptr;
        const BF16 *qTile = (const BF16 *)query.cudaData + size_t(first) * heads * dim;
        BF16 *outTile = (BF16 *)output.cudaData + size_t(first) * heads * valueDim;
        if (tiledPrefill) {
            naive_prefill::Scores<<<dim3(rows, heads / naive_prefill::ScoreHeads, (count + 63) / 64), 128>>>(
                qTile, FastllmNaiveKV(key), tileIndices, (float *)scores.cudaData,
                heads, kvHeads, key.dims[2], keys, count, tilePast, causal);
            AttentionSoftmax<<<rows * heads, 256>>>((float *)scores.cudaData,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData, heads, count);
            naive_prefill::Values<<<dim3(rows, heads / naive_prefill::Heads), 256>>>(
                (const float *)scores.cudaData, FastllmNaiveKV(value), tileIndices, outTile,
                heads, kvHeads, keys, count, tilePast, causal);
            continue;
        }
#ifdef FASTLLM_NAIVE_DSA_MMA
        // Sixteen Q heads share each gathered K/V tile. Preserve materialized
        // BF16-rounded logits/probabilities; MMA changes FP32 reduction order.
        const bool useMma = queries >= 32 && (size_t)queries * heads >= 2048 && window == 0 &&
            heads % kvHeads == 0 && (heads / kvHeads) % naive_dsa_mma::kHeads == 0 &&
            dim == naive_dsa_mma::kQkDim && valueDim == naive_dsa_mma::kValueDim &&
            key.dims[2] % 8 == 0 && (size_t)query.cudaData % 16 == 0 &&
            (size_t)key.cudaData % 16 == 0 && (size_t)value.cudaData % 16 == 0 &&
            FastllmCudaFlashInferDataTypeSupported(DataType::BFLOAT16);
        if (useMma) {
            naive_dsa_mma::Scores<<<dim3(rows, heads / naive_dsa_mma::kHeads,
                (count + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys), naive_dsa_mma::kThreads>>>(
                qTile, FastllmNaiveKV(key), tileIndices, (float *)scores.cudaData,
                heads, kvHeads, key.dims[2], keys, count, tilePast, causal);
        } else
#endif
        // Each shared tile must stay within one KV head and have aligned vector loads.
        if (sharedDecode && dim == kDecodeQkDim && key.dims[2] % 8 == 0 &&
            (size_t)key.cudaData % 16 == 0) {
            AttentionScoresDecodeShared<<<dim3(heads / kDecodeSharedHeads, count / kDecodeQkKeyTile), kDecodeSharedThreads>>>(
                qTile, FastllmNaiveKV(key), tileIndices,
                (float *)scores.cudaData, heads, kvHeads, dim, key.dims[2],
                keys, count, tilePast, causal);
        } else if (groupedDecode && dim <= kDecodeQkDim) {
            AttentionScoresDecodeGrouped<4, kDecodeQkDim><<<dim3(heads / 4, count / 32), 128>>>(
                qTile, FastllmNaiveKV(key), tileIndices,
                (float *)scores.cudaData, heads, kvHeads, dim, key.dims[2],
                keys, count, tilePast, causal);
        } else
        // Small query blocks need the original per-head CTA count for occupancy.
        if (queries >= 32 && dim <= 192 && heads / kvHeads >= 2) {
            AttentionScoresPrefillGrouped<<<dim3(kvHeads, rows, (heads / kvHeads + 1) / 2), 128>>>(
                qTile, FastllmNaiveKV(key), tileIndices, (float *)scores.cudaData,
                heads, kvHeads, dim, key.dims[2], keys, count, tilePast, window, causal);
        } else if (queries > 1 && dim <= 256) {
            auto kernel = dim <= 192 ? AttentionScoresPrefill<192> : AttentionScoresPrefill<256>;
            kernel<<<dim3(heads, rows), 128>>>(qTile,
                FastllmNaiveKV(key), tileIndices, (float *)scores.cudaData,
                heads, kvHeads, dim, key.dims[2], keys, count, tilePast, window, causal);
        } else {
            AttentionScores<<<dim3(heads, rows, queries == 1 ? (count + 63) / 64 : 1), 256>>>(qTile,
                FastllmNaiveKV(key), tileIndices, (float *)scores.cudaData,
                heads, kvHeads, dim, key.dims[2], keys, count, tilePast, window, causal);
        }
        if (sharedDecode) {
            AttentionSoftmaxDecode<<<heads, kDecodeSharedThreads>>>((float *)scores.cudaData,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData);
        } else {
            AttentionSoftmax<<<rows * heads, 256>>>((float *)scores.cudaData,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData, heads, count);
        }
#ifdef FASTLLM_NAIVE_DSA_MMA
        if (useMma) {
            naive_dsa_mma::Values<<<dim3(rows, heads / naive_dsa_mma::kHeads), naive_dsa_mma::kThreads>>>(
                (const float *)scores.cudaData, FastllmNaiveKV(value), tileIndices, outTile,
                heads, kvHeads, keys, count, tilePast, causal);
        } else
#endif
        if (splitDecode && valueDim == kDecodePVValueDim) {
            Data partial;
            const size_t partialBytes = size_t(heads) * kDecodePVParts * kDecodePVValueDim * sizeof(float);
            const size_t offset = (scoreRowBytes + 255) / 256 * 256;
            NaivePrefillBuffer(partial, FLOAT32, {heads, kDecodePVParts, kDecodePVValueDim},
                               scratchBytes >= offset + partialBytes ? loan : nullptr, offset);
            if (sharedDecode && (size_t)value.cudaData % 16 == 0) {
                AttentionValuesDecodeShared<<<dim3(heads / kDecodeSharedHeads, kDecodePVParts,
                    kDecodePVValueDim / kDecodeValueTile), kDecodeSharedThreads>>>(
                    (const float *)scores.cudaData, FastllmNaiveKV(value),
                    tileIndices, (float *)partial.cudaData, heads, kvHeads, keys, tilePast, causal);
            } else if (groupedDecode) {
                AttentionValuesDecodeGrouped<4><<<dim3(heads / 4, kDecodePVParts), kDecodePVValueDim>>>(
                    (const float *)scores.cudaData, FastllmNaiveKV(value),
                    tileIndices, (float *)partial.cudaData, heads, kvHeads, keys, tilePast, causal);
            } else {
                AttentionValuesDecodePartial<<<dim3(heads, kDecodePVParts), kDecodePVValueDim>>>(
                    (const float *)scores.cudaData, FastllmNaiveKV(value),
                    tileIndices, (float *)partial.cudaData, heads, kvHeads, keys, tilePast, causal);
            }
            AttentionValuesDecodeReduce<<<(heads * kDecodePVValueDim + 255) / 256, 256>>>(
                (const float *)partial.cudaData, outTile, heads);
        } else if (queries == 1) {
            AttentionValuesTiled<<<dim3(heads, rows, (valueDim + 31) / 32), 256>>>((const float *)scores.cudaData,
                FastllmNaiveKV(value), tileIndices, outTile,
                heads, kvHeads, valueDim, keys, count, tilePast, window, causal);
        } else if (valueDim % 4 == 0 && (size_t)value.cudaData % alignof(uint2) == 0) {
            // The cooperative page lookup requires all 32 lanes to own columns.
            if (value.isPagedKVCache && valueDim % 128 == 0)
                AttentionValuesPrefill<int, int, true><<<dim3((heads + 3) / 4, rows), 128>>>((const float *)scores.cudaData,
                    FastllmNaiveKV(value), tileIndices, outTile,
                    heads, kvHeads, valueDim, keys, count, tilePast, window, causal);
            else AttentionValuesPrefill<<<dim3((heads + 3) / 4, rows), 128>>>((const float *)scores.cudaData,
                FastllmNaiveKV(value), tileIndices, outTile,
                heads, kvHeads, valueDim, keys, count, tilePast, window, causal);
        } else {
            AttentionValues<<<dim3(heads, rows), 256>>>((const float *)scores.cudaData,
                FastllmNaiveKV(value), tileIndices, outTile,
                heads, kvHeads, valueDim, keys, count, tilePast, window, causal);
        }
    }
    CheckLaunch();
}

namespace {
__global__ void DraftInput(const float *id, const BF16 *embedding, const BF16 *mask,
        const int *length, BF16 *hidden, float *positions, int channels, int rows) {
    id += blockIdx.z;
    length += blockIdx.z;
    hidden += (size_t)blockIdx.z * rows * channels;
    positions += blockIdx.z * rows;

    int row = blockIdx.y, column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < channels)
        hidden[(size_t)row * channels + column] = row ? mask[column]
            : embedding[(size_t)(int)*id * channels + column];
    if (column == 0) positions[row] = *length - 1 + row;
}

__global__ void AppendDecodeKV(FastllmNaiveKVWriteRow key, FastllmNaiveKVWriteRow value, const BF16 *newKey,
        const BF16 *newValue, const int *length, int keyColumns, int valueColumns,
        int window, bool ring, const int *keyPages, const int *valuePages, int pageLen) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = *length - 1;
    if (window) row = ring ? (row & (kSwaWindow - 1)) : min(row, window - 1);
    int kr = keyPages ? keyPages[row / pageLen] * pageLen + row % pageLen : row;
    int vr = valuePages ? valuePages[row / pageLen] * pageLen + row % pageLen : row;
    if (column < keyColumns) key[(size_t)kr * keyColumns + column] = newKey[column];
    else if ((column -= keyColumns) < valueColumns)
        value[(size_t)vr * valueColumns + column] = newValue[column];
}

__global__ void AppendVerifyKV(FastllmNaiveKVWriteRow key, FastllmNaiveKVWriteRow value, const BF16 *newKey,
        const BF16 *newValue, const int *length, int kc, int vc, int window, bool ringVerify) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int query = blockIdx.y;
    const int past = window ? min(*length - 1, window - 1) : *length - 1;
    const int row = (ringVerify ? kSwaWindow : past) + query;
    if (column < kc) key[(size_t)row * kc + column] = newKey[(size_t)query * kc + column];
    else if ((column -= kc) < vc)
        value[(size_t)row * vc + column] = newValue[(size_t)query * vc + column];
}

__global__ void CopyVerifyWindow(FastllmNaiveKV key, FastllmNaiveKV value,
        BF16 *outKey, BF16 *outValue, const int *length, int query,
        int kc, int vc, int window) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int end = min(*length - 1, window - 1) + query + 1;
    const int begin = max(0, end - window), rows = min(end, window);
    if (index < rows * kc) outKey[index] = key.Row(begin + index / kc, kc)[index % kc];
    else if ((index -= rows * kc) < rows * vc)
        outValue[index] = value.Row(begin + index / vc, vc)[index % vc];
}

int DeviceSMCount() {
    static thread_local std::map<int, int> smCounts;
    const int device = FastllmCudaGetDevice();
    auto it = smCounts.find(device);
    if (it == smCounts.end()) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            cudaGetLastError();
            sms = 1;
        }
        it = smCounts.emplace(device, std::max(1, sms)).first;
    }
    return it->second;
}

int DecodeIndexerScoreBlocks(int rows, int tiles, int blocksPerSM) {
    // Spread work over several resident waves without launching the padded
    // history grid for every request. Small batches retain per-row parallelism.
    return std::min(tiles, std::min(256, std::max(1, DeviceSMCount() * blocksPerSM / rows)));
}

int DecodeTopKBlocks() {
    static thread_local std::map<int, int> cache;
    int device = FastllmCudaGetDevice();
    auto it = cache.find(device);
    if (it != cache.end()) return it->second;
    cudaDeviceProp prop;
    int resident = 0;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || !prop.cooperativeLaunch ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,
            naive_topk::Select<unsigned, DecodeKeys>, naive_topk::kThreads, 0) != cudaSuccess) {
        cudaGetLastError();
        return cache[device] = 0;
    }
    return cache[device] = std::min(naive_topk::kMaxBlocks, resident * prop.multiProcessorCount);
}
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
namespace {
__global__ void SplitRouterWeight(const float *weight, BF16 *terms, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float remaining = weight[i];
    for (int term = 0; term < 3; ++term) {
        const BF16 value = __float2bfloat16_rn(remaining);
        terms[term * count + i] = value;
        remaining -= __bfloat162float(value);
    }
}
__global__ void SumRouterTerms(const float *products, float *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = (products[i] + products[count + i]) + products[2 * count + i];
}

struct alignas(16) RouterWeightPack { __nv_bfloat162 pairs[4]; };

// Each thread converts eight adjacent weights; no converted copy survives the layer.
__global__ void SplitRouterWeightVector(const float *__restrict__ weight, BF16 *__restrict__ terms, int count) {
    const int start = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
    float4 a = *reinterpret_cast<const float4 *>(weight + start);
    float4 b = *reinterpret_cast<const float4 *>(weight + start + 4);
    #pragma unroll
    for (int term = 0; term < 3; ++term) {
        const RouterWeightPack packed{{__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                                       __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)}};
        *reinterpret_cast<RouterWeightPack *>(terms + term * count + start) = packed;
        const float2 aa = __bfloat1622float2(packed.pairs[0]), ab = __bfloat1622float2(packed.pairs[1]);
        const float2 ba = __bfloat1622float2(packed.pairs[2]), bb = __bfloat1622float2(packed.pairs[3]);
        a.x -= aa.x; a.y -= aa.y; a.z -= ab.x; a.w -= ab.y;
        b.x -= ba.x; b.y -= ba.y; b.z -= bb.x; b.w -= bb.y;
    }
}

bool InRouterScratch(const fastllm::Data &scratch, const fastllm::Data &tensor) {
    const auto base = uintptr_t(scratch.cudaData), ptr = uintptr_t(tensor.cudaData);
    return base && ptr >= base && ptr - base < scratch.expansionBytes;
}

struct CachedRouterTerms {
    int device = -1;
    int k = 0, n = 0;
    BF16 *terms = nullptr;
};
std::mutex gRouterTermsMutex;
std::map<std::pair<int, const void *>, CachedRouterTerms> gRouterTermsCache;

BF16 *LookupCachedRouterTerms(int device, const void *weightPtr, int k, int n) {
    std::lock_guard<std::mutex> guard(gRouterTermsMutex);
    auto it = gRouterTermsCache.find({device, weightPtr});
    if (it != gRouterTermsCache.end() && it->second.k == k && it->second.n == n)
        return it->second.terms;
    return nullptr;
}

float *RouterProducts(const fastllm::Data &input, const fastllm::Data &weight,
                      const fastllm::Data &scratch, int rows, bool *contiguousOut = nullptr) {
    using namespace fastllm;
    if (scratch.isFake || scratch.cudaDataBorrowed || !scratch.cudaData ||
        scratch.dataDevice != CUDA || scratch.dataDeviceIds != input.dataDeviceIds) return nullptr;
    const int k = weight.dims[1], n = weight.dims[0];
    if (int64_t(k) * n > INT_MAX / 3 || int64_t(rows) * n > INT_MAX / 3) return nullptr;
    if (InRouterScratch(scratch, input) || InRouterScratch(scratch, weight)) return nullptr;
    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    BF16 *cachedTerms = LookupCachedRouterTerms(device, weight.cudaData, k, n);
    const size_t termsBytes = cachedTerms ? 0 : size_t(3) * k * n * sizeof(BF16);
    if (termsBytes + size_t(3) * rows * n * sizeof(float) > scratch.expansionBytes) return nullptr;
    // FP32 products and FP32 accumulation can use the existing device handle.
    auto handle = getFastllmCublasHandle();
    if (!handle) return nullptr;
    auto *terms = cachedTerms ? cachedTerms : (BF16 *)scratch.cudaData;
    auto *products = (float *)((char *)scratch.cudaData + termsBytes);
    if (!cachedTerms) {
        if ((uintptr_t(weight.cudaData) | uintptr_t(terms)) % 16 == 0)
            SplitRouterWeightVector<<<k * n / (8 * 256), 256>>>((const float *)weight.cudaData, terms, k * n);
        else
            SplitRouterWeight<<<(k * n + 255) / 256, 256>>>((const float *)weight.cudaData, terms, k * n);
    }
    if (contiguousOut) {
        *contiguousOut = false;
        if (rows >= 128 && rows <= 512 && k == 4096 && n == 256 &&
            fastllm_bf16_lt::Matmul(input.cudaData, terms, products, rows, k, 3 * n, CUDA_R_32F)) {
            *contiguousOut = true;
            return products;
        }
    }
    const float alpha = 1.f, beta = 0.f;
    auto status = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
        &alpha, terms, CUDA_R_16BF, k, int64_t(n) * k, input.cudaData, CUDA_R_16BF, k, 0,
        &beta, products, CUDA_R_32F, n, int64_t(rows) * n, 3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) return nullptr;
    AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "Blackwell router GEMM failed.");
    return products;
}
}
#endif

void FastllmCudaNaivePrepareRouterWeights(const fastllm::Data &weight) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 100 && arch != 103) || FastllmCudaGraphIsCapturingFast()) return;
    if (weight.dataDevice != CUDA || weight.dataType != FLOAT32 || !weight.cudaData ||
        weight.dims.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0) return;
    const int n = weight.dims[0], k = weight.dims[1];
    if (int64_t(k) * n > INT_MAX / 3) return;
    const int device = weight.dataDeviceIds.empty() ? FastllmCudaGetDevice() : weight.dataDeviceIds[0];
    if (LookupCachedRouterTerms(device, weight.cudaData, k, n)) return;
    int prevDevice = -1;
    cudaGetDevice(&prevDevice);
    cudaSetDevice(device);
    BF16 *terms = nullptr;
    const size_t bytes = size_t(3) * k * n * sizeof(BF16);
    if (cudaMalloc(&terms, bytes) == cudaSuccess && terms != nullptr) {
        if ((uintptr_t(weight.cudaData) | uintptr_t(terms)) % 16 == 0 && (k * n) % (8 * 256) == 0)
            SplitRouterWeightVector<<<k * n / (8 * 256), 256>>>((const float *)weight.cudaData, terms, k * n);
        else
            SplitRouterWeight<<<(k * n + 255) / 256, 256>>>((const float *)weight.cudaData, terms, k * n);
        CheckLaunch();
        cudaStreamSynchronize(cudaStreamPerThread);
        std::lock_guard<std::mutex> guard(gRouterTermsMutex);
        auto &slot = gRouterTermsCache[{device, weight.cudaData}];
        if (slot.terms) {
            cudaFree(terms);
        } else {
            slot = {device, k, n, terms};
        }
    } else {
        cudaGetLastError();
    }
    if (prevDevice >= 0) cudaSetDevice(prevDevice);
#else
    (void)weight;
#endif
}

void FastllmCudaNaiveReleaseRouterWeights(const fastllm::Data &weight) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    if (!weight.cudaData) return;
    const int device = weight.dataDeviceIds.empty() ? -1 : weight.dataDeviceIds[0];
    CachedRouterTerms entry{};
    {
        std::lock_guard<std::mutex> guard(gRouterTermsMutex);
        auto it = gRouterTermsCache.find({device, weight.cudaData});
        if (it == gRouterTermsCache.end()) return;
        entry = it->second;
        gRouterTermsCache.erase(it);
    }
    if (entry.terms) {
        int prevDevice = -1;
        cudaGetDevice(&prevDevice);
        if (entry.device >= 0) cudaSetDevice(entry.device);
        cudaFree(entry.terms);
        if (prevDevice >= 0) cudaSetDevice(prevDevice);
    }
#else
    (void)weight;
#endif
}

bool FastllmCudaNaivePrefillRouter(const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &scratch, fastllm::Data &output) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 100 && arch != 103) || FastllmCudaGraphIsCapturingFast()) return false;
    const int rows = RouterRows(input, weight, output);
    if (rows < 128 || &scratch == &output || InRouterScratch(scratch, output)) return false;
    const int n = weight.dims[0];
    float *products = RouterProducts(input, weight, scratch, rows);
    if (!products) return false;
    auto dims = input.dims; dims.back() = n;
    Output(output, FLOAT32, dims);
    SumRouterTerms<<<(rows * n + 255) / 256, 256>>>(products, (float *)output.cudaData, rows * n);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
namespace {
// Fuses SumRouterTerms + FP32 Sigmoid + bias + Top-8 selection for 256 experts.
// 8 warps = 8 rows per CTA, zero shared memory, coalesced float4 loads.
__global__ void __launch_bounds__(256, 6) PrefillRouterSelect256Top8(
        const float *__restrict__ products, const float *__restrict__ bias,
        int32_t *__restrict__ indices, float *__restrict__ scores,
        int rows, bool normalize, float scale) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const size_t plane = size_t(rows) * 256;
    const size_t rowBase = size_t(row) * 256;

    const int c0 = lane * 4;
    const int c1 = 128 + lane * 4;
    const float4 p0a = *reinterpret_cast<const float4 *>(products + rowBase + c0);
    const float4 p1a = *reinterpret_cast<const float4 *>(products + plane + rowBase + c0);
    const float4 p2a = *reinterpret_cast<const float4 *>(products + 2 * plane + rowBase + c0);
    const float4 ba  = *reinterpret_cast<const float4 *>(bias + c0);

    const float4 p0b = *reinterpret_cast<const float4 *>(products + rowBase + c1);
    const float4 p1b = *reinterpret_cast<const float4 *>(products + plane + rowBase + c1);
    const float4 p2b = *reinterpret_cast<const float4 *>(products + 2 * plane + rowBase + c1);
    const float4 bb  = *reinterpret_cast<const float4 *>(bias + c1);

    float probs[8], keys[8];
    auto init4 = [&](float4 a, float4 b, float4 c, float4 bi, int base) {
        const float pa[4] = {a.x, a.y, a.z, a.w};
        const float pb[4] = {b.x, b.y, b.z, b.w};
        const float pc[4] = {c.x, c.y, c.z, c.w};
        const float bv[4] = {bi.x, bi.y, bi.z, bi.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float logit = (pa[i] + pb[i]) + pc[i];
            const float prob = 1.0f / (1.0f + expf(-logit));
            probs[base + i] = isfinite(prob) ? prob : 0.0f;
            const float key = prob + bv[i];
            keys[base + i] = isfinite(key) ? key : -FLT_MAX;
        }
    };
    init4(p0a, p1a, p2a, ba, 0);
    init4(p0b, p1b, p2b, bb, 4);

    int outId = 0;
    float outProb = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bestKey = keys[0];
        float bestProb = probs[0];
        int bestId = c0;
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            const int eid = (i < 4 ? c0 : c1 - 4) + i;
            if (keys[i] > bestKey || (keys[i] == bestKey && eid < bestId)) {
                bestKey = keys[i];
                bestProb = probs[i];
                bestId = eid;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float oKey = __shfl_xor_sync(0xffffffffu, bestKey, offset);
            const float oProb = __shfl_xor_sync(0xffffffffu, bestProb, offset);
            const int oId = __shfl_xor_sync(0xffffffffu, bestId, offset);
            if (oKey > bestKey || (oKey == bestKey && oId < bestId)) {
                bestKey = oKey;
                bestProb = oProb;
                bestId = oId;
            }
        }
        if (lane == k) {
            outId = bestId;
            outProb = bestProb;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int eid = (i < 4 ? c0 : c1 - 4) + i;
            if (eid == bestId) keys[i] = -CUDART_INF_F;
        }
    }

    float sum = 1.0f;
    if (normalize) {
        sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            sum += __shfl_sync(0xffffffffu, outProb, k);
        if (!isfinite(sum) || fabsf(sum) < 1.0e-20f) sum = 1.0f;
    }
    if (lane < 8) {
        indices[size_t(row) * 8 + lane] = outId;
        scores[size_t(row) * 8 + lane] = outProb / sum * scale;
    }
}
}
#endif

bool FastllmCudaNaivePrefillRouterSelect(const fastllm::Data &input, const fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &scratch, fastllm::Data &indices,
        fastllm::Data &scores, int topk, bool normalize, float scale) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 100 && arch != 103) || FastllmCudaGraphIsCapturingFast()) return false;
    const int rows = RouterRows(input, weight, indices);
    if (rows < 128 || topk != 8 || weight.dims[0] != 256 ||
        bias.dims.size() != 1 || bias.dims[0] != 256 || bias.dataType != FLOAT32 ||
        bias.dataDevice != CUDA || bias.dataDeviceIds != input.dataDeviceIds ||
        !bias.cudaData || bias.strides.size() != 1 || bias.strides[0] != 1 ||
        (uintptr_t(bias.cudaData) & 15) != 0) return false;
    if (&indices == &scores || (indices.cudaData && indices.cudaData == scores.cudaData)) return false;
    for (const Data *source : {&input, &weight, &bias, static_cast<const Data *>(&scratch)}) {
        for (const Data *output : {&indices, &scores})
            if (source == output || (source->cudaData && source->cudaData == output->cudaData)) return false;
    }
    if (indices.isFake || scores.isFake || InRouterScratch(scratch, bias)) return false;
    float *products = RouterProducts(input, weight, scratch, rows);
    if (!products || (uintptr_t(products) & 15) != 0) return false;
    Output(indices, INT32, {rows, 8});
    Output(scores, FLOAT32, {rows, 8});
    PrefillRouterSelect256Top8<<<(rows + 7) / 8, 256>>>(
        products, (const float *)bias.cudaData, (int32_t *)indices.cudaData,
        (float *)scores.cudaData, rows, normalize, scale);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveVerifyRouter(const fastllm::Data &input, const fastllm::Data &weight,
        const fastllm::Data &bias, const fastllm::Data &scratch, fastllm::Data &indices,
        fastllm::Data &scores, int topk, bool normalize, float scale) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    using namespace naive_verify_router;
    const int rows = RouterRows(input, weight, indices);
    const int arch = FastllmCudaRuntimeArch();
    if (rows <= 0 || topk != Top || weight.dims[0] != Experts ||
        bias.dims.size() != 1 || bias.dims[0] != Experts || bias.dataType != FLOAT32 ||
        bias.dataDevice != CUDA || bias.dataDeviceIds != input.dataDeviceIds ||
        !bias.cudaData || bias.strides.size() != 1 || bias.strides[0] != 1 ||
        (uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) % 8 != 0) return false;
    if (&indices == &scores || (indices.cudaData && indices.cudaData == scores.cudaData)) return false;
    for (const Data *source : {&input, &weight, &bias, &scratch}) {
        for (const Data *output : {&indices, &scores})
            if (source == output || (source->cudaData && source->cudaData == output->cudaData)) return false;
    }
    if (indices.isFake || scores.isFake || InRouterScratch(scratch, bias)) return false;
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && CUDART_VERSION >= 12040
    if (arch == 90 && rows >= 1 && ((uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) & 15) == 0) {
        const size_t needBytes = FastllmCudaSm90VerifyRouterPartialBytes(rows);
        float *partialPtr = nullptr;
        if (!scratch.isFake && !scratch.cudaDataBorrowed && scratch.cudaData &&
            scratch.dataDevice == CUDA && scratch.dataDeviceIds == input.dataDeviceIds &&
            scratch.expansionBytes >= needBytes && !InRouterScratch(scratch, input) &&
            !InRouterScratch(scratch, weight) && (uintptr_t(scratch.cudaData) & 15) == 0) {
            partialPtr = static_cast<float *>(scratch.cudaData);
        }
        Output(indices, INT32, {rows, Top});
        Output(scores, FLOAT32, {rows, Top});
        if (FastllmCudaTrySm90VerifyRouter((const BF16 *)input.cudaData, (const float *)weight.cudaData,
                (const float *)bias.cudaData, partialPtr, (int *)indices.cudaData,
                (float *)scores.cudaData, rows, normalize, scale)) {
            CheckLaunch();
            return true;
        }
    }
#endif
    if (rows < 128 || (arch != 100 && arch != 103)) return false;
    float *products = RouterProducts(input, weight, scratch, rows);
    if (!products) return false;
    Output(indices, INT32, {rows, Top});
    Output(scores, FLOAT32, {rows, Top});
    naive_verify_router::Finish<<<rows, Experts>>>(products, (const BF16 *)input.cudaData,
        (const float *)weight.cudaData, (const float *)bias.cudaData, (int *)indices.cudaData,
        (float *)scores.cudaData, rows, normalize, scale);
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveVerifyRouterPrepack(const fastllm::Data &input, const fastllm::Data &weight,
        const fastllm::Data &bias, const fastllm::Data &scratch, fastllm::Data &indices,
        fastllm::Data &scores, int topk, bool normalize, float scale, void *qx, void *sf,
        void *qi, void *qs, const int *live, void *combineReady, int ranks) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    using namespace fastllm;
    using namespace naive_verify_router;
    if (!qx || !sf || !qi || !qs || !combineReady || ranks <= 0) return false;
    const int rows = RouterRows(input, weight, indices);
    if (rows < 1 || topk != Top || weight.dims[0] != Experts ||
        bias.dims.size() != 1 || bias.dims[0] != Experts || bias.dataType != FLOAT32 ||
        bias.dataDevice != CUDA || bias.dataDeviceIds != input.dataDeviceIds ||
        !bias.cudaData || bias.strides.size() != 1 || bias.strides[0] != 1 ||
        (uintptr_t(input.cudaData) % 16) != 0 || (uintptr_t(weight.cudaData) % 8) != 0) return false;
    const int arch = FastllmCudaRuntimeArch();
    if (arch != 100 && arch != 103) return false;
    if (&indices == &scores || (indices.cudaData && indices.cudaData == scores.cudaData)) return false;
    for (const Data *source : {&input, &weight, &bias, &scratch}) {
        for (const Data *output : {&indices, &scores})
            if (source == output || (source->cudaData && source->cudaData == output->cudaData)) return false;
    }
    if (indices.isFake || scores.isFake || InRouterScratch(scratch, bias)) return false;
    if (rows <= 16 && !scratch.isFake && !scratch.cudaDataBorrowed && scratch.cudaData &&
        scratch.dataDevice == CUDA && scratch.dataDeviceIds == input.dataDeviceIds &&
        !InRouterScratch(scratch, input) && !InRouterScratch(scratch, weight) &&
        scratch.expansionBytes >= size_t(rows) * Experts * sizeof(float)) {
        Output(indices, INT32, {rows, Top});
        Output(scores, FLOAT32, {rows, Top});
        const auto *inPtr = static_cast<const BF16 *>(input.cudaData);
        const auto *wPtr = static_cast<const float *>(weight.cudaData);
        const auto *bPtr = static_cast<const float *>(bias.cudaData);
        auto *probPtr = static_cast<float *>(scratch.cudaData);
        bool routerOk = false;
        if (rows <= 8) {
            const dim3 rGrid(Experts, (rows + 1) / 2);
            routerOk = cuda_launch::Launch<RouterPairs4096<2, true>>(
                rGrid, 128, 0, cudaStreamPerThread, inPtr, wPtr, probPtr, rows, Experts);
            if (!routerOk) {
                cudaGetLastError();
                RouterPairs4096<2, false><<<rGrid, 128, 0, cudaStreamPerThread>>>(
                    inPtr, wPtr, probPtr, rows, Experts);
                CheckLaunch();
            }
        } else {
            const dim3 rGrid(Experts, (rows + 3) / 4);
            routerOk = cuda_launch::Launch<RouterPairs4096<4, true>>(
                rGrid, 128, 0, cudaStreamPerThread, inPtr, wPtr, probPtr, rows, Experts);
            if (!routerOk) {
                cudaGetLastError();
                RouterPairs4096<4, false><<<rGrid, 128, 0, cudaStreamPerThread>>>(
                    inPtr, wPtr, probPtr, rows, Experts);
                CheckLaunch();
            }
        }
        const bool selOk = routerOk && cuda_launch::Launch<naive_verify_router::SelectAndPrepack<true>>(
            rows, Experts, 0, cudaStreamPerThread, probPtr, inPtr, bPtr,
            (int32_t *)indices.cudaData, (float *)scores.cudaData, rows, normalize, scale,
            (uint2 *)qx, (uint8_t *)sf, (int64_t *)qi, (float *)qs, live, (uint64_t *)combineReady, ranks);
        if (!selOk) {
            if (routerOk) cudaGetLastError();
            naive_verify_router::SelectAndPrepack<false><<<rows, Experts, 0, cudaStreamPerThread>>>(
                probPtr, inPtr, bPtr, (int32_t *)indices.cudaData, (float *)scores.cudaData,
                rows, normalize, scale, (uint2 *)qx, (uint8_t *)sf, (int64_t *)qi, (float *)qs,
                live, (uint64_t *)combineReady, ranks);
            CheckLaunch();
        }
        return true;
    }
    if (rows < 16) return false;
    bool contiguous = false;
    float *products = RouterProducts(input, weight, scratch, rows, &contiguous);
    if (!products) return false;
    Output(indices, INT32, {rows, Top});
    Output(scores, FLOAT32, {rows, Top});
    if (contiguous) {
        naive_verify_router::FinishAndPrepare<true><<<rows, Experts>>>(products, (const BF16 *)input.cudaData,
            (const float *)weight.cudaData, (const float *)bias.cudaData, rows, normalize, scale,
            static_cast<uint2 *>(qx), static_cast<uint8_t *>(sf), static_cast<int64_t *>(qi),
            static_cast<float *>(qs), live, static_cast<uint64_t *>(combineReady), ranks);
    } else {
        naive_verify_router::FinishAndPrepare<false><<<rows, Experts>>>(products, (const BF16 *)input.cudaData,
            (const float *)weight.cudaData, (const float *)bias.cudaData, rows, normalize, scale,
            static_cast<uint2 *>(qx), static_cast<uint8_t *>(sf), static_cast<int64_t *>(qi),
            static_cast<float *>(qs), live, static_cast<uint64_t *>(combineReady), ranks);
    }
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

bool FastllmCudaNaiveRouterFP32(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output) {
    return FastllmCudaNaiveRouterFP32(input, weight, output, input);
}

bool FastllmCudaNaiveRouterFP32(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output, const fastllm::Data &arena) {
    const int rows = RouterRows(input, weight, output, fastllm::FLOAT32);
    if (rows < 128 || FastllmCudaGraphIsCapturingFast()) return false;
    auto dims = input.dims; dims.back() = weight.dims[0];
    Output(output, fastllm::FLOAT32, dims);
    // A row shard aliases the beginning of the arena. The unused tail is
    // disjoint from its input and is dead until this stream dispatches MoE.
    const size_t used = (input.GetBytes() + 255) & ~size_t(255);
    const bool canBorrow = &arena != &input && !arena.isFake && !arena.cudaDataBorrowed &&
        arena.cudaData == input.cudaData && arena.expansionBytes > used;
    return fastllm_native_prefill::Fp32((const float *)input.cudaData,
        (const float *)weight.cudaData, (float *)output.cudaData, rows, weight.dims[0], 4096,
        canBorrow ? (char *)arena.cudaData + used : nullptr, canBorrow ? arena.expansionBytes - used : 0);
}

namespace {
template<auto PdlKernel, decltype(PdlKernel) Kernel, int Threads, typename... Extra>
bool LaunchHopperRouter(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output,
                        dim3 grid, Extra... extra) {
    using namespace fastllm;
    auto dims = input.dims;
    dims.back() = weight.dims[0];
    Output(output, FLOAT32, dims);
    const auto *x = static_cast<const BF16 *>(input.cudaData);
    const auto *w = static_cast<const float *>(weight.cudaData);
    auto *y = static_cast<float *>(output.cudaData);
    if (!cuda_launch::Launch<PdlKernel>(grid, Threads, 0, cudaStreamPerThread, x, w, y, extra...)) {
        cudaGetLastError();
        Kernel<<<grid, Threads, 0, cudaStreamPerThread>>>(x, w, y, extra...);
        CheckLaunch();
    }
    cuda_pdl::Mark(cuda_pdl::Producer::VerifyRouter);
    return true;
}

template<auto Kernel, int Threads, decltype(Kernel) SwaConsumer = nullptr, typename... Extra>
bool TryRouterKernel(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output,
                     dim3 grid, Extra... extra) {
    using namespace fastllm;
    static thread_local int cachedDevice = -1;
    static thread_local bool available = false;
    const int device = input.dataDeviceIds[0];
    if (cachedDevice != device) {
        // This read-only image query also works on the first call inside capture.
        cudaFuncAttributes attributes{};
        const auto error = cudaFuncGetAttributes(&attributes, Kernel);
        if (fastllm::cuda::low_latency::BackendUnavailable(error)) {
            const auto pending = cudaGetLastError();
            AssertInFastLLM(pending == cudaSuccess || pending == error, "Pending CUDA error during Router admission.");
            available = false;
        } else {
            AssertInFastLLM(error == cudaSuccess, cudaGetErrorString(error));
            available = attributes.maxThreadsPerBlock >= Threads;
        }
        cachedDevice = device;
    }
    if (!available) return false;
    auto dims = input.dims;
    dims.back() = weight.dims[0];
    Output(output, FLOAT32, dims);
    auto kernel = Kernel;
    if constexpr (SwaConsumer != nullptr) {
        const int arch = FastllmCudaRuntimeArch();
        if (arch == 90 && cuda_pdl::Follows(cuda_pdl::Producer::SwaOutput)) {
            const bool launched = cuda_launch::Launch<SwaConsumer>(
                grid, Threads, 0, cudaStreamPerThread,
                (const BF16 *)input.cudaData, (const float *)weight.cudaData,
                (float *)output.cudaData, extra...);
            AssertInFastLLM(launched, "Failed to launch the Hopper router after SWA output.");
            cuda_pdl::Mark(cuda_pdl::Producer::VerifyRouter);
            return true;
        }
        if (arch == 120 && cuda_pdl::Prepare(cuda_pdl::Producer::SwaOutput))
            kernel = SwaConsumer;
    }
    kernel<<<grid, Threads>>>((const BF16 *)input.cudaData, (const float *)weight.cudaData,
                              (float *)output.cudaData, extra...);
    CheckLaunch();
    return true;
}
} // namespace

void FastllmCudaNaiveHopperRouterAfterNorm(const void *input, const float *weight, float *output, int rows) {
    // The TP kernel prefetches this expert matrix. Keep the narrow dot product
    // at eight rows, and share each input group across two experts above eight.
    if (rows <= 8) {
        BatchRouterSigmoid4096Vector<<<dim3(256, (rows + 3) / 4), 128, 0, cudaStreamPerThread>>>(
            static_cast<const BF16 *>(input), weight, output, rows, 256);
    } else {
        RouterTile4096<4, 2><<<dim3(128, (rows + 3) / 4), 128, 0, cudaStreamPerThread>>>(
            static_cast<const BF16 *>(input), weight, output, rows, 256);
    }
    CheckLaunch();
}


bool FastllmCudaNaiveRouterSigmoid(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output) {
    using namespace fastllm;
    const int rows = RouterRows(input, weight, output);
    if (!rows || (rows > 1 && rows >= FastllmCudaGetLinearExactBatchThreshold())) return false;
    using namespace fastllm::cuda::low_latency;
    const int experts = weight.dims[0];
    const int arch = FastllmCudaRuntimeArch();
    const int rowTiles = 1 + (rows - 1) / kRouterTileRows;
    const bool blackwell = arch == 100 || arch == 103;
    const bool hopperVerify = arch == 90 && rows <= 8 && experts == 256;
    if (hopperVerify) {
        if (rows == 1)
            return LaunchHopperRouter<RouterSigmoidSingle<4096, true>, RouterSigmoidSingle<4096>, 256>(
                input, weight, output, dim3(experts));
        if (rows < 8 && ((uintptr_t)input.cudaData & 3) == 0 && ((uintptr_t)weight.cudaData & 7) == 0)
            return LaunchHopperRouter<RouterSingle128Vec2<true>, RouterSingle128Vec2<false>, 128>(
                input, weight, output, dim3(experts, rows), experts);
        if (rows == 8 && ((uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) & 7) == 0)
            return LaunchHopperRouter<RouterPairs4096<8, true>, RouterPairs4096<8>, 128>(
                input, weight, output, dim3(experts), rows, experts);
    }
    if (blackwell && rows >= 2 && ((uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) & 7) == 0) {
        constexpr int wideRows = 8, wideExperts = 4;
        const int rowTiles = (rows + wideRows - 1) / wideRows;
        // Keep the narrow launch when a wider tile would leave too few blocks.
        const bool tiled = rows >= 32 && experts % wideExperts == 0 &&
            int64_t(rowTiles) * (experts / wideExperts) >= 256;
        const int rowTile = tiled ? wideRows : (rows <= 4 ? 1 : 2);
        const int expertTile = tiled ? wideExperts : 1;
        const dim3 grid(experts / expertTile, (rows + rowTile - 1) / rowTile);
        if (tiled) {
            if (TryRouterKernel<RouterTile4096<wideRows, wideExperts>, 128>(input, weight, output, grid, rows, experts)) return true;
        } else if (rows <= 4) {
            if (TryRouterKernel<RouterPairs4096<1>, 128>(input, weight, output, grid, rows, experts)) return true;
        } else if (rows == 8 && experts == 256) {
            return LaunchHopperRouter<RouterPairs4096<2, true>, RouterPairs4096<2>, 128>(
                input, weight, output, grid, rows, experts);
        } else if (TryRouterKernel<RouterPairs4096<2>, 128>(input, weight, output, grid, rows, experts)) return true;
    }
    if (rows > 1 && arch == 120 && experts % kRouterTileExperts == 0 &&
        int64_t(experts / kRouterTileExperts) * rowTiles >= DeviceSMCount() &&
        ((uintptr_t)input.cudaData & 7) == 0 && ((uintptr_t)weight.cudaData & 15) == 0 &&
        TryRouterKernel<RouterTile, 256>(input, weight, output,
            dim3(experts / kRouterTileExperts, rowTiles), rows, experts)) return true;
    if (rows == 1)
        return TryRouterKernel<RouterSigmoidSingle<4096>, 256, RouterSigmoidSingle<4096, true>>(input, weight, output, dim3(experts));
    if (rows >= 48 && arch == 90 && experts % 4 == 0 &&
        ((uintptr_t)input.cudaData & 7) == 0 && ((uintptr_t)weight.cudaData & 7) == 0 &&
        TryRouterKernel<RouterTile4096<8, 4>, 128>(input, weight, output,
            dim3(experts / 4, (rows + 7) / 8), rows, experts)) return true;
    if (rows >= 3 && arch == 90 &&
        (uintptr_t)input.cudaData % 4 == 0 && (uintptr_t)weight.cudaData % 8 == 0 &&
        TryRouterKernel<BatchRouterSigmoid4096Vector, 128>(input, weight, output,
            dim3(experts, (rows + 3) / 4), rows, experts)) return true;
    if (rows > 16 && experts == 256 && FastllmCudaRuntimeArch() == 103 &&
        (uintptr_t)input.cudaData % 16 == 0 && (uintptr_t)weight.cudaData % 16 == 0 &&
        TryRouterKernel<RouterSigmoidTiled<4, 8, 4096>, 256>(input, weight, output,
            dim3(64, (rows + 7) / 8), rows, experts)) return true;
    if (rows >= 4)
        return TryRouterKernel<RouterSigmoidRows<4,4096>, 256>(input, weight, output,
            dim3(experts, (rows + 3) / 4), rows, experts);
    return TryRouterKernel<RouterSigmoidRows<2,4096>, 256>(input, weight, output,
        dim3(experts, (rows + 1) / 2), rows, experts);
}

bool FastllmCudaNaiveDecodeGraphSupported() { return DecodeTopKBlocks() > 0; }

namespace {
struct SaveNormalized {
    BF16 *values;
    __device__ void operator()(int, int col, BF16 value) const { values[col] = value; }
};
// Vectorize global transfers, then read the rounded residual from shared
// memory in the original 256-lane order for an identical FP32 reduction.
template <bool HasPacked, bool ExportFeature = false, bool WaitPdl = false>
__global__ void AddRMSNorm4096Fast(BF16 *hidden, const BF16 *branch, const float *gamma, BF16 *output,
                                   float eps, FastllmMxfp8Activation packed, BF16 *feature, size_t featureStride) {
    constexpr int width = 4096, threads = 256, parts = width / (threads * 8);
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(row) * width;
    __shared__ __align__(16) BF16 residual[width];
    __shared__ float partial[8];
    float4 affine[parts][2];
    uint4 values[parts];
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        affine[j][0] = *reinterpret_cast<const float4 *>(gamma + col);
        affine[j][1] = *reinterpret_cast<const float4 *>(gamma + col + 4);
    }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WaitPdl) cudaGridDependencySynchronize();
    if constexpr (WaitPdl || HasPacked) {
        if (tid == 0 && (!HasPacked || packed.rows <= 16)) cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        uint4 a = *reinterpret_cast<const uint4 *>(hidden + base + col);
        uint4 b = *reinterpret_cast<const uint4 *>(branch + base + col);
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&a);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            pairs[i] = __hadd2(pairs[i], reinterpret_cast<const __nv_bfloat162 *>(&b)[i]);
        values[j] = a;
        *reinterpret_cast<uint4 *>(residual + col) = a;
        *reinterpret_cast<uint4 *>(hidden + base + col) = a;
        if constexpr (ExportFeature) {
            *reinterpret_cast<uint4 *>(feature + size_t(row) * featureStride + col) = a;
        }
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int col = tid; col < width; col += threads) {
        float x = __bfloat162float(residual[col]);
        sum += x * x;
    }
    sum = fastllm::cuda::WarpSum(sum);
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    sum = fastllm::cuda::WarpSum(tid % 32 < 8 ? partial[tid % 32] : 0.f);
    const float inv = rsqrtf(sum / width + eps);
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        uint4 value = values[j];
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&value);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x = __bfloat1622float2(pairs[i]);
            x = __bfloat1622float2(__floats2bfloat162_rn(x.x * inv, x.y * inv));
            const float2 w = reinterpret_cast<const float2 *>(affine[j])[i];
            pairs[i] = __floats2bfloat162_rn(x.x * w.x, x.y * w.y);
        }
        *reinterpret_cast<uint4 *>(output + base + col) = value;
        if constexpr (HasPacked) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            if (packed.swizzledRowOffset < 0 &&
                ((packed.rows > 16 && packed.rows <= 32) || (packed.rows > 64 && packed.rows <= 128))) {
                naive_prefill_mma::StoreSwaBlock32(packed, row, col, value);
                continue;
            }
#endif
            fastllm_mxfp8::Store8(packed, row, col, value);
        }
    }
}

// 1 row per 256-thread CTA: only 8 vector regs (100% occupancy), zero 8KB residual SMEM,
// packed uint32_t scale writes, and optional BF16 output elision for SWA consumers.
template <bool WriteOutput>
__global__ void __launch_bounds__(256, 6) AddRMSNormPackedRowsFast(
        BF16 *__restrict__ hidden, const BF16 *__restrict__ branch,
        const float *__restrict__ gamma, BF16 *__restrict__ output,
        float eps, FastllmMxfp8Activation packed) {
    constexpr int width = 4096, threads = 256, parts = width / (threads * 8);
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(row) * width;
    __shared__ float partial[8];
    uint4 values[parts];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        uint4 a = *reinterpret_cast<const uint4 *>(hidden + base + col);
        uint4 b = *reinterpret_cast<const uint4 *>(branch + base + col);
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&a);
        const auto *bp = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pairs[i] = __hadd2(pairs[i], bp[i]);
            float2 f = __bfloat1622float2(pairs[i]);
            sum += f.x * f.x + f.y * f.y;
        }
        values[j] = a;
        *reinterpret_cast<uint4 *>(hidden + base + col) = a;
    }
    sum = fastllm::cuda::WarpSum(sum);
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    __syncthreads();
    sum = fastllm::cuda::WarpSum((tid & 31) < 8 ? partial[tid & 31] : 0.f);
    const float inv = rsqrtf(sum / width + eps);
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        float4 g0 = *reinterpret_cast<const float4 *>(gamma + col);
        float4 g1 = *reinterpret_cast<const float4 *>(gamma + col + 4);
        uint4 value = values[j];
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&value);
        const float2 w[4] = {{g0.x, g0.y}, {g0.z, g0.w}, {g1.x, g1.y}, {g1.z, g1.w}};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x = __bfloat1622float2(pairs[i]);
            x = __bfloat1622float2(__floats2bfloat162_rn(x.x * inv, x.y * inv));
            pairs[i] = __floats2bfloat162_rn(x.x * w[i].x, x.y * w[i].y);
        }
        if constexpr (WriteOutput)
            __stcs(reinterpret_cast<uint4 *>(output + base + col), value);
        uint32_t exp;
        const uint2 encoded = fastllm_mxfp8::PackActivation(pairs, exp, 0xffffffffu, false);
        __stcs(reinterpret_cast<uint2 *>(packed.values + base + col), encoded);
        const uint32_t e1 = __shfl_down_sync(0xffffffffu, exp, 4, 16);
        const uint32_t e2 = __shfl_down_sync(0xffffffffu, exp, 8, 16);
        const uint32_t e3 = __shfl_down_sync(0xffffffffu, exp, 12, 16);
        if ((tid & 15) == 0) {
            const uint32_t packedScale = (exp & 0xffu) | ((e1 & 0xffu) << 8) |
                                         ((e2 & 0xffu) << 16) | ((e3 & 0xffu) << 24);
            reinterpret_cast<uint32_t *>(packed.scales)[size_t(col >> 7) * packed.pitch + row] = packedScale;
        }
    }
}
template<bool ExportFeature>
__device__ __forceinline__ void AddRMSNormMxfp8Body(BF16 *hidden, const BF16 *branch, const float *gamma, BF16 *output,
                                float eps, FastllmMxfp8Activation packed, BF16 *feature, size_t featureStride) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // A short-row QKV GEMM can initialize before the packed activations are ready.
    if (packed.rows <= 8 && threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
    __shared__ __align__(16) BF16 normalized[4096];
    fastllm::cuda_norm::AddRMSNormBody<BF16, 4096, true, false>(
        hidden, branch, gamma, output, 4096, eps, false, SaveNormalized{normalized});
    __syncthreads();
    // Four lanes share a K32 reduction. Two vector passes cover one whole row.
#pragma unroll
    for (int col = threadIdx.x * 8; col < 4096; col += 256 * 8) {
        const uint4 value = *reinterpret_cast<const uint4 *>(normalized + col);
        if constexpr (ExportFeature) {
            *reinterpret_cast<uint4 *>(feature + blockIdx.x * featureStride + col) =
                *reinterpret_cast<const uint4 *>(hidden + size_t(blockIdx.x) * 4096 + col);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        // These packed verification projections replace Hopper Block32 quantization.
        if ((packed.rows > 16 && packed.rows <= 32) || (packed.rows > 64 && packed.rows <= 128)) {
            naive_prefill_mma::StoreSwaBlock32(packed, blockIdx.x, col, value);
            continue;
        }
#endif
        fastllm_mxfp8::Store8(packed, blockIdx.x, col, value);
    }
}
__global__ void AddRMSNormMxfp8(BF16 *hidden, const BF16 *branch, const float *gamma, BF16 *output,
                                float eps, FastllmMxfp8Activation packed) {
    AddRMSNormMxfp8Body<false>(hidden, branch, gamma, output, eps, packed, nullptr, 0);
}
__global__ void AddRMSNormMxfp8Feature(BF16 *hidden, const BF16 *branch, const float *gamma, BF16 *output,
                                float eps, FastllmMxfp8Activation packed, BF16 *feature, size_t featureStride) {
    AddRMSNormMxfp8Body<true>(hidden, branch, gamma, output, eps, packed, feature, featureStride);
}
}
bool FastllmCudaNaiveTryAddRMSNormFeature(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output, FastllmMxfp8Activation packed,
        fastllm::Data &features, int column, int columns) {
    using namespace fastllm;
    constexpr int width = 4096;
    const int device = FastllmCudaGetDevice();
    const int featArch = FastllmCudaRuntimeArch();
    if ((featArch != 90 && featArch != 100 && featArch != 103) || !DraftDense(hidden, BFLOAT16, device) ||
        hidden.dims.back() != width || branch.dims != hidden.dims || !DraftDense(branch, BFLOAT16, device) ||
        !DraftDense(weight, FLOAT32, device) || weight.Count(0) != width ||
        !DraftDense(features, BFLOAT16, device) || column < 0 || column >= columns ||
        (uintptr_t(hidden.cudaData) | uintptr_t(features.cudaData)) % 16) return false;
    const int rows = hidden.Count(0) / width;
    const size_t stride = size_t(columns) * width;
    if (rows > 512 || !packed.Matches(rows, width) || packed.swizzledRowOffset >= 0 ||
        size_t(rows) > features.Count(0) / stride) return false;
    Output(output, BFLOAT16, hidden.dims);
    const auto addresses = uintptr_t(hidden.cudaData) | uintptr_t(branch.cudaData) |
                           uintptr_t(output.cudaData) | uintptr_t(weight.cudaData) |
                           uintptr_t(features.cudaData);
    if ((addresses & 15) == 0 && (stride & 7) == 0) {
        if (rows <= 32 && fastllm::cuda_pdl::Follows(fastllm::cuda_pdl::Producer::VerifyExperts)) {
            const bool launched = cuda_launch::Launch<AddRMSNorm4096Fast<true, true, true>>(
                rows, 256, 0, cudaStreamPerThread, (BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
                (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, packed,
                (BF16 *)features.cudaData + size_t(column) * width, stride);
            if (launched) return true;
            cudaGetLastError();
        }
        AddRMSNorm4096Fast<true, true, false><<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, packed,
            (BF16 *)features.cudaData + size_t(column) * width, stride);
    } else {
        AddRMSNormMxfp8Feature<<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, packed,
            (BF16 *)features.cudaData + size_t(column) * width, stride);
    }
    CheckLaunch();
    return true;
}
// Long prefill rows can write the packed activation without materializing a second BF16 copy.
static bool TryAddRMSNormPackedPrefill(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output, FastllmMxfp8Activation &packed,
        bool skipOutput) {
    if (hidden.dims.back() != 4096 || packed.swizzledRowOffset >= 0) return false;
    const int rows = hidden.Count(0) / 4096;
    const auto addresses = uintptr_t(hidden.cudaData) | uintptr_t(branch.cudaData) |
                           uintptr_t(output.cudaData) | uintptr_t(weight.cudaData);
    if (rows < FastllmNaivePackedNormMinPrefillRows || !packed.Matches(rows, 4096) ||
        (addresses & 15) || (uintptr_t(packed.values) & 7) || (uintptr_t(packed.scales) & 3)) return false;
    auto kernel = skipOutput ? AddRMSNormPackedRowsFast<false> : AddRMSNormPackedRowsFast<true>;
    kernel<<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
        (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, packed);
    CheckLaunch();
    return true;
}

template <int SplitK, bool WaitPdl = false>
__global__ void ReduceSplitKAddRMSNorm4096(BF16 *hidden, const float *partials, const float *gamma,
                                           BF16 *output, float eps, int rows) {
    constexpr int width = 4096, threads = 256, parts = width / (threads * 8);
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(row) * width;
    const size_t splitStride = size_t(rows) * width;
    __shared__ __align__(16) BF16 residual[width];
    __shared__ float partial[8];
    float4 affine[parts][2];
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        affine[j][0] = *reinterpret_cast<const float4 *>(gamma + col);
        affine[j][1] = *reinterpret_cast<const float4 *>(gamma + col + 4);
    }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WaitPdl) {
        cudaGridDependencySynchronize();
    }
#endif
    uint4 values[parts];
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        float4 s0 = *reinterpret_cast<const float4 *>(partials + base + col);
        float4 s1 = *reinterpret_cast<const float4 *>(partials + base + col + 4);
#pragma unroll
        for (int sp = 1; sp < SplitK; ++sp) {
            const float4 p0 = *reinterpret_cast<const float4 *>(partials + size_t(sp) * splitStride + base + col);
            const float4 p1 = *reinterpret_cast<const float4 *>(partials + size_t(sp) * splitStride + base + col + 4);
            s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
            s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
        }
        uint4 b;
        auto *bp = reinterpret_cast<__nv_bfloat162 *>(&b);
        bp[0] = __floats2bfloat162_rn(s0.x, s0.y);
        bp[1] = __floats2bfloat162_rn(s0.z, s0.w);
        bp[2] = __floats2bfloat162_rn(s1.x, s1.y);
        bp[3] = __floats2bfloat162_rn(s1.z, s1.w);
        uint4 a = *reinterpret_cast<const uint4 *>(hidden + base + col);
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&a);
#pragma unroll
        for (int i = 0; i < 4; ++i) pairs[i] = __hadd2(pairs[i], bp[i]);
        values[j] = a;
        *reinterpret_cast<uint4 *>(residual + col) = a;
        *reinterpret_cast<uint4 *>(hidden + base + col) = a;
    }
    __syncthreads();
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (WaitPdl) {
        if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    float sum = 0.f;
#pragma unroll
    for (int col = tid; col < width; col += threads) {
        const float x = __bfloat162float(residual[col]);
        sum += x * x;
    }
    sum = fastllm::cuda::WarpSum(sum);
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    sum = fastllm::cuda::WarpSum(tid % 32 < 8 ? partial[tid % 32] : 0.f);
    const float inv = rsqrtf(sum / width + eps);
#pragma unroll
    for (int j = 0; j < parts; ++j) {
        const int col = (tid + j * threads) * 8;
        uint4 value = values[j];
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&value);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 x = __bfloat1622float2(pairs[i]);
            x = __bfloat1622float2(__floats2bfloat162_rn(x.x * inv, x.y * inv));
            const float2 w = reinterpret_cast<const float2 *>(affine[j])[i];
            pairs[i] = __floats2bfloat162_rn(x.x * w.x, x.y * w.y);
        }
        *reinterpret_cast<uint4 *>(output + base + col) = value;
    }
}

void FastllmCudaNaiveReduceSplitKAddDecodeRMSNorm(fastllm::Data &hidden,
        const float *partials, int splitK, const fastllm::Data &weight,
        float eps, fastllm::Data &output) {
    Output(output, fastllm::BFLOAT16, hidden.dims);
    const int channels = hidden.dims.back();
    const int rows = hidden.Count(0) / channels;
    fastllm::AssertInFastLLM(splitK == 4 && channels == 4096 && rows > 0 && partials &&
        ((uintptr_t(hidden.cudaData) | uintptr_t(output.cudaData) | uintptr_t(weight.cudaData) | uintptr_t(partials)) & 15) == 0,
        "Invalid Split-K AddDecodeRMSNorm shape or alignment.");
    if (FastllmCudaRuntimeArch() == 90 || FastllmCudaRuntimeArch() == 100 || FastllmCudaRuntimeArch() == 103) {
        const bool launched = fastllm::cuda_launch::Launch<ReduceSplitKAddRMSNorm4096<4, true>>(
            rows, 256, 0, cudaStreamPerThread, (BF16 *)hidden.cudaData, partials,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, rows);
        if (launched) return;
        cudaGetLastError();
    }
    ReduceSplitKAddRMSNorm4096<4, false><<<rows, 256>>>((BF16 *)hidden.cudaData, partials,
        (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, rows);
    CheckLaunch();
}

void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output) {
    FastllmCudaNaiveAddDecodeRMSNorm(hidden, branch, weight, eps, output, nullptr);
}

void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output, FastllmMxfp8Activation *packed) {
    FastllmCudaNaiveAddDecodeRMSNorm(hidden, branch, weight, eps, output, packed, false);
}

void FastllmCudaNaiveAddDecodeRMSNorm(fastllm::Data &hidden, const fastllm::Data &branch,
        const fastllm::Data &weight, float eps, fastllm::Data &output, FastllmMxfp8Activation *packed, bool skipOutput) {
    Output(output, fastllm::BFLOAT16, hidden.dims);
    if (packed && TryAddRMSNormPackedPrefill(hidden, branch, weight, eps, output, *packed, skipOutput)) return;
    const int channels = hidden.dims.back();
    const int rows = hidden.Count(0) / channels;
    const auto addresses = uintptr_t(hidden.cudaData) | uintptr_t(branch.cudaData) |
                           uintptr_t(output.cudaData) | uintptr_t(weight.cudaData);
    if (packed) {
        if (channels == 4096 && packed->Matches(rows, channels)) {
            if ((addresses & 15) == 0) {
                if (rows <= 32 && (FastllmCudaRuntimeArch() == 90 || FastllmCudaRuntimeArch() == 100 || FastllmCudaRuntimeArch() == 103) &&
                    fastllm::cuda_pdl::Follows(fastllm::cuda_pdl::Producer::VerifyExperts)) {
                    const bool launched = fastllm::cuda_launch::Launch<AddRMSNorm4096Fast<true, false, true>>(
                        rows, 256, 0, cudaStreamPerThread, (BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
                        (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, *packed,
                        static_cast<BF16 *>(nullptr), size_t(0));
                    if (launched) return;
                    cudaGetLastError();
                }
                AddRMSNorm4096Fast<true, false, false><<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
                    (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, *packed, nullptr, 0);
            } else {
                AddRMSNormMxfp8<<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
                    (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, *packed);
            }
            CheckLaunch();
            return;
        }
        *packed = {};
    }
    if (channels == 4096 && rows < 128 && (addresses & 15) == 0) {
        if (FastllmCudaRuntimeArch() == 90 || FastllmCudaRuntimeArch() == 100 || FastllmCudaRuntimeArch() == 103) {
            const bool launched = fastllm::cuda_launch::Launch<AddRMSNorm4096Fast<false, false, true>>(
                rows, 256, 0, cudaStreamPerThread, (BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
                (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, FastllmMxfp8Activation{},
                static_cast<BF16 *>(nullptr), size_t(0));
            if (launched) return;
            cudaGetLastError();
        }
        AddRMSNorm4096Fast<false, false, false><<<rows, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps, FastllmMxfp8Activation{}, nullptr, 0);
        CheckLaunch();
        return;
    }
    if (channels == 4096 && rows >= 128 &&
        ((uintptr_t)hidden.cudaData | (uintptr_t)branch.cudaData |
         (uintptr_t)output.cudaData | (uintptr_t)weight.cudaData) % 16 == 0) {
        fastllm::cuda_norm::AddRMSNormVec8BF16<4096><<<rows, 256>>>(
            (BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps);
        CheckLaunch();
        return;
    }
    if (channels == 4096 && rows >= 128 &&
        ((uintptr_t)hidden.cudaData | (uintptr_t)branch.cudaData | (uintptr_t)output.cudaData) % 4 == 0 &&
        (uintptr_t)weight.cudaData % 8 == 0) {
        fastllm::cuda_norm::AddRMSNormPairs<BF16, 4096><<<rows, 128>>>(
            (BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
            (const float *)weight.cudaData, (BF16 *)output.cudaData, eps);
        CheckLaunch();
        return;
    }
    auto kernel = channels == 4096
        ? fastllm::cuda_norm::AddRMSNorm<BF16, 4096, true, false>
        : fastllm::cuda_norm::AddRMSNorm<BF16, 0, true, false>;
    kernel<<<hidden.Count(0) / channels, 256>>>((BF16 *)hidden.cudaData, (const BF16 *)branch.cudaData,
        (const float *)weight.cudaData, (BF16 *)output.cudaData, channels, eps, false);
    CheckLaunch();
}

namespace {
struct KVReadBatch {
    struct Row { FastllmNaiveKV source; BF16 *target; int first, count, width, outWidth; } rows[32];
};
template<bool Vectorized = false>
__global__ void ReadCache(KVReadBatch batch) {
    const auto &r = batch.rows[blockIdx.y];
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * (Vectorized ? 8 : 1);
    if (i >= r.count) return;
    const int row = r.first + i / r.outWidth, col = i % r.outWidth;
    const int main = r.outWidth - (r.source.scaledIndexer ? FastllmNaiveIndexerBytes / 2 : 0);
    if constexpr (Vectorized) {
        *(uint4 *)(r.target + i) = (r.source.Row(row, r.width) + col).Load8();
    } else if (col < main) r.target[i] = r.source.Row(row, r.width)[col];
    else ((unsigned short *)r.target)[i] =
        ((const unsigned short *)r.source.IndexRow(row, r.width).data)[col - main];
}
__global__ void PackIndexer(const BF16 *input, BF16 *output, int width) {
    const int row = blockIdx.x, main = width - 128, outWidth = main + FastllmNaiveIndexerBytes / 2;
    for (int d = threadIdx.x; d < main; d += blockDim.x) output[(size_t)row * outWidth + d] = input[(size_t)row * width + d];
    FastllmNaiveStoreIndexer((float)input[(size_t)row * width + main + threadIdx.x], output + (size_t)row * outWidth + main);
}
__global__ void WriteIndexerCache(FastllmNaiveKV key, const BF16 *input, int width,
        int start, const int *live = nullptr, FastllmNaiveKV value = {},
        const BF16 *newValue = nullptr, int valueWidth = 0) {
    const int token = blockIdx.x;
    const int row = (live ? *live - 1 : start) + token;
    const int main = width - FastllmNaiveIndexerBytes / (key.fp8 ? 1 : 2);
    const int inputWidth = main + FastllmNaiveIndexerBytes / 2;
    auto destination = key.Row(row, width);
    FastllmNaiveKVWriteRow dst{(void *)destination.data, key.fp8};
    for (int d = threadIdx.x; d < main; d += blockDim.x) dst[d] = input[(size_t)token * inputWidth + d];
    for (int d = threadIdx.x; d < FastllmNaiveIndexerBytes / 4; d += blockDim.x)
        ((unsigned *)((char *)destination.data + main * (key.fp8 ? 1 : 2)))[d] =
            ((const unsigned *)(input + (size_t)token * inputWidth + main))[d];
    if (newValue) {
        FastllmNaiveKVWriteRow v{(void *)value.Row(row, valueWidth).data, value.fp8};
        for (int d = threadIdx.x; d < valueWidth; d += blockDim.x) v[d] = newValue[(size_t)token * valueWidth + d];
    }
}
__global__ void PagedWrite(FastllmNaiveKVWriteRow pool, const int *pages, const BF16 *input, int start, int count, int width, int pageLen, const int *liveKeys, int capacity) {
    if (liveKeys) { start = *liveKeys - count; if (start < 0 || *liveKeys > capacity) return; }
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)count * width) return;
    int row = start + i / width;
    size_t physical = pages ? (size_t)pages[row / pageLen] * pageLen + row % pageLen : row;
    pool[physical * width + i % width] = input[i];
}
}
void FastllmCudaNaiveReadCache(const std::vector<FastllmNaiveKVRead> &slices) {
    for (size_t first = 0; first < slices.size(); first += 32) {
        KVReadBatch batch{};
        int count = std::min<size_t>(32, slices.size() - first), maximum = 0;
        bool vectorized = true;
        for (int i = 0; i < count; ++i) {
            const auto &s = slices[first + i];
            const auto &data = *s.source;
            fastllm::AssertInFastLLM(FastllmNaiveAttentionKVType(data.dataType) &&
                data.dataDevice == fastllm::DataDevice::CUDA && data.dims.size() == 3 &&
                s.target && s.first >= 0 && s.rows > 0, "Invalid Naive KV read.");
            int outWidth = data.dims[2];
            if (data.kvCacheFp8Indexer) outWidth += FastllmNaiveIndexerBytes / 2 - FastllmNaiveIndexerBytes / data.unitSize;
            int elements = s.rows * outWidth;
            vectorized = vectorized && (data.dataType == fastllm::FP4_E2M1 ||
                (data.dataType == fastllm::FP8_E4M3 && (uintptr_t)data.cudaData % 8 == 0 &&
                 FastllmNaiveKV(data).offset % 8 == 0)) &&
                !data.kvCacheFp8Indexer && outWidth % 8 == 0 && (uintptr_t)s.target % 16 == 0;
            batch.rows[i] = {FastllmNaiveKV(data), (BF16 *)s.target, s.first, elements, data.dims[2], outWidth};
            maximum = std::max(maximum, elements);
        }
        if (vectorized)
            ReadCache<true><<<dim3((maximum / 8 + 255) / 256, count), 256>>>(batch);
        else
            ReadCache<false><<<dim3((maximum + 255) / 256, count), 256>>>(batch);
    }
    CheckLaunch();
}
void FastllmCudaNaivePackIndexer(const fastllm::Data &input, fastllm::Data &output) {
    fastllm::AssertInFastLLM(input.dataType == fastllm::BFLOAT16 && input.dims.size() == 3 &&
        input.dims[0] == 1 && input.dims[1] > 0 && input.dims[2] >= 128 &&
        input.dataDevice == fastllm::DataDevice::CUDA && input.cudaData &&
        !input.kvCacheFp8Indexer, "Invalid Indexer packing input.");
    Output(output, fastllm::BFLOAT16, {1, input.dims[1], input.dims[2] - 128 + FastllmNaiveIndexerBytes / 2});
    output.kvCacheFp8Indexer = true;
    PackIndexer<<<input.dims[1], 128>>>((const BF16 *)input.cudaData, (BF16 *)output.cudaData, input.dims[2]);
    CheckLaunch();
}
namespace {
__global__ void PagedWriteFP4(uint8_t *pool, const int *pages, const BF16 *input,
        int start, int count, int width, int pageLen, const int *liveKeys, int capacity, bool verify) {
    if (liveKeys && !verify) {
        const int end = *liveKeys;
        if (end < count || end > capacity) return;
        start = end - count;
    }
    const size_t block = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int blocksPerRow = width / 16;
    if (block >= (size_t)count * blocksPerRow) return;
    const int token = block / blocksPerRow, column = (block % blocksPerRow) * 16;
    int row = start + token;
    if (verify) {
        const int end = liveKeys[token];
        if (end <= 0 || end > capacity) return;
        row = end - 1;
    }
    const size_t physical = pages ? (size_t)pages[row / pageLen] * pageLen + row % pageLen : row;
    FastllmWriteFP4KVBlock(pool + physical * (blocksPerRow * 9),
        input + (size_t)token * width + column, column, width);
}
}
// Write eight contiguous FP8 values per lane and reuse the converted bytes
// when cold-window attention needs BF16 K/V in the original activation.
template<bool Expand>
__global__ void WriteFP8Rows(uint2 *cache, const int *pages, const uint4 *input,
        uint4 *expanded, int first, int rows, int width, int pageLen) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    int row = first + i / width;
    size_t physical = pages ? size_t(pages[row / pageLen]) * pageLen + row % pageLen : row;
    uint4 values = input[i];
    unsigned short pairs[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        pairs[j] = __nv_cvt_bfloat16raw2_to_fp8x2(reinterpret_cast<__nv_bfloat162 *>(&values)[j],
            __NV_SATFINITE, __NV_E4M3);
    cache[physical * width + i % width] = make_uint2(
        unsigned(pairs[0]) | (unsigned(pairs[1]) << 16),
        unsigned(pairs[2]) | (unsigned(pairs[3]) << 16));
    if constexpr (Expand)
        expanded[i] = make_uint4(FastllmNaiveKVRow::ConvertPair(pairs[0]), FastllmNaiveKVRow::ConvertPair(pairs[1]),
                                 FastllmNaiveKVRow::ConvertPair(pairs[2]), FastllmNaiveKVRow::ConvertPair(pairs[3]));
}
static void NaivePagedWrite(fastllm::Data &cache, const fastllm::Data &input, int start,
        const fastllm::Data *liveKeys, void *expanded, bool verify = false) {
    using namespace fastllm;
    AssertInFastLLM(FastllmNaiveAttentionKVType(cache.dataType) && input.dataType == BFLOAT16 &&
        cache.dataDevice == DataDevice::CUDA && input.dataDevice == DataDevice::CUDA &&
        cache.dims.size() == 3 && input.dims.size() == 3 &&
        cache.kvCacheFp8Indexer == input.kvCacheFp8Indexer &&
        cache.dims[2] == input.dims[2] + (cache.kvCacheFp8Indexer
            ? FastllmNaiveIndexerBytes / cache.unitSize - FastllmNaiveIndexerBytes / 2 : 0) && start >= 0,
        "Invalid Naive KV append.");
    const int capacity = cache.isPagedKVCache && !cache.isFake ? (int)cache.pageIndex.size() * cache.pageLen
        : (cache.expansionDims.empty() ? cache.dims[1] : cache.expansionDims[1]);
    AssertInFastLLM(start <= capacity && input.dims[1] <= capacity - start, "Naive KV append exceeds capacity.");
    if (cache.dataType == FP4_E2M1) {
        AssertInFastLLM(!cache.kvCacheFp8Indexer && !input.kvCacheFp8Indexer && cache.dims[2] % 16 == 0,
                        "FP4 DSA KV stores block16-aligned K/V with a separate Indexer cache.");
        // Serving graphs bind new pages on replay within the reserved capacity.
        const int liveCapacity = cache.expansionDims.empty() ? capacity : cache.expansionDims[1];
        const size_t blocks = (size_t)input.dims[1] * (input.dims[2] / 16);
        if (blocks) PagedWriteFP4<<<(blocks + 127) / 128, 128>>>(
            (uint8_t *)(cache.isPagedKVCache ? cache.pagedKVCacheData->cudaData : cache.cudaData),
            cache.isPagedKVCache ? (const int *)cache.cudaData : nullptr,
            (const BF16 *)input.cudaData, start, input.dims[1], input.dims[2], cache.pageLen,
            liveKeys ? (const int *)liveKeys->cudaData : nullptr,
            liveCapacity, verify);
        CheckLaunch();
        return;
    }
    if (cache.kvCacheFp8Indexer) {
        WriteIndexerCache<<<input.dims[1], 128>>>(FastllmNaiveKV(cache), (const BF16 *)input.cudaData,
            cache.dims[2], start, liveKeys ? (const int *)liveKeys->cudaData : nullptr);
        CheckLaunch();
        return;
    }
    FastllmNaiveKVWriteRow destination{cache.isPagedKVCache ? cache.pagedKVCacheData->cudaData : cache.cudaData,
                                     cache.dataType == FP8_E4M3};
    if (destination.fp8 && !liveKeys && input.dims[1] >= 128 && input.dims[2] % 8 == 0 &&
        (uintptr_t(destination.data) % 8) == 0 && (uintptr_t(input.cudaData) % 16) == 0) {
        auto kernel = expanded ? WriteFP8Rows<true> : WriteFP8Rows<false>;
        kernel<<<(input.Count(0) / 8 + 255) / 256, 256>>>((uint2 *)destination.data,
            cache.isPagedKVCache ? (const int *)cache.cudaData : nullptr, (const uint4 *)input.cudaData,
            (uint4 *)expanded, start, input.dims[1], input.dims[2] / 8, cache.pageLen);
        CheckLaunch();
        return;
    }
    PagedWrite<<<(input.Count(0) + 255) / 256, 256>>>(destination,
        cache.isPagedKVCache ? (const int *)cache.cudaData : nullptr, (const BF16 *)input.cudaData,
        start, input.dims[1], input.dims[2], cache.pageLen,
        liveKeys ? (const int *)liveKeys->cudaData : nullptr,
        cache.expansionDims.empty() ? cache.dims[1] : cache.expansionDims[1]);
    CheckLaunch();
    if (expanded) FastllmCudaNaiveReadCache({{&cache, expanded, start, input.dims[1]}});
}

void FastllmCudaNaivePagedWrite(fastllm::Data &cache, const fastllm::Data &input, int start,
        const fastllm::Data *liveKeys) {
    NaivePagedWrite(cache, input, start, liveKeys, nullptr);
}

void FastllmCudaNaiveWriteAndExpandFP8(fastllm::Data &cache, fastllm::Data &input, int start) {
    fastllm::AssertInFastLLM(cache.dataType == fastllm::FP8_E4M3 && !cache.kvCacheFp8Indexer,
                            "Expected an unscaled FP8 attention cache.");
    NaivePagedWrite(cache, input, start, nullptr, input.cudaData);

}

void FastllmCudaNaiveAppendDecodeCache(fastllm::Data &key, fastllm::Data &value,
        const fastllm::Data &newKey, const fastllm::Data &newValue,
        const fastllm::Data &liveKeys, int window, bool ring) {
    fastllm::AssertInFastLLM(!ring || window == kSwaWindow, "Invalid SWA ring window.");
    if (key.dataType == fastllm::FP4_E2M1) {
        fastllm::AssertInFastLLM(value.dataType == key.dataType && !window && !ring,
                               "FP4 KV is only supported for DSA, not SWA.");
        FastllmCudaNaivePagedWrite(key, newKey, 0, &liveKeys);
        FastllmCudaNaivePagedWrite(value, newValue, 0, &liveKeys);
        return;
    }
    if (key.kvCacheFp8Indexer) {
        WriteIndexerCache<<<1, 128>>>(FastllmNaiveKV(key), (const BF16 *)newKey.cudaData,
            key.dims[2], 0, (const int *)liveKeys.cudaData, FastllmNaiveKV(value),
            (const BF16 *)newValue.cudaData, value.dims[2]);
        CheckLaunch();
        return;
    }
    int kc = key.dims[2], vc = value.dims[2];
    AppendDecodeKV<<<(kc + vc + 255) / 256, 256>>>({key.isPagedKVCache ? key.pagedKVCacheData->cudaData : key.cudaData, key.dataType == fastllm::FP8_E4M3},
        {value.isPagedKVCache ? value.pagedKVCacheData->cudaData : value.cudaData, value.dataType == fastllm::FP8_E4M3}, (const BF16 *)newKey.cudaData,
        (const BF16 *)newValue.cudaData, (const int *)liveKeys.cudaData, kc, vc, window, ring,
        key.isPagedKVCache ? (const int *)key.cudaData : nullptr,
        value.isPagedKVCache ? (const int *)value.cudaData : nullptr, key.pageLen);
    CheckLaunch();
}

void FastllmCudaNaiveSwaCacheLayout(fastllm::Data &key, fastllm::Data &value,
        int past, bool toRing) {
    using namespace fastllm;
    const int count = std::min(past, kSwaWindow - 1);
    const int first = (past - count) & (kSwaWindow - 1);
    if (!count || !first) return;
    AssertInFastLLM(FastllmNaiveKVType(key.dataType) && value.dataType == key.dataType &&
        key.dataDevice == DataDevice::CUDA && value.dataDevice == DataDevice::CUDA &&
        key.dims.size() == 3 && value.dims.size() == 3 && key.dims[0] == 1 && value.dims[0] == 1 &&
        key.dims[1] == count && value.dims[1] == count &&
        key.expansionDims.size() == 3 && value.expansionDims.size() == 3 &&
        key.expansionDims[1] >= kSwaWindow && value.expansionDims[1] >= kSwaWindow,
        "Invalid SWA ring cache layout.");
    auto launch = [&](auto *storage) {
        using T = std::remove_pointer_t<decltype(storage)>;
        constexpr int columns = kTrimTileBytes / sizeof(T);
        int kc = key.dims[2], vc = value.dims[2];
        int blocks = (kc + columns - 1) / columns + (vc + columns - 1) / columns;
        auto kernel = toRing ? SwaCacheLayout<true, T> : SwaCacheLayout<false, T>;
        kernel<<<blocks, 256>>>((T *)key.cudaData, (T *)value.cudaData, kc, vc, count, first);
    };
    if (key.dataType == FP8_E4M3) launch((uint8_t *)nullptr);
    else launch((BF16 *)nullptr);
    CheckLaunch();
}

void FastllmCudaNaiveCommitSwaVerify(fastllm::Data &key, fastllm::Data &value,
        int past, int count) {
    using namespace fastllm;
    AssertInFastLLM(past >= 0 && count >= 0 && count <= 8 &&
        FastllmNaiveKVType(key.dataType) && key.dataType == value.dataType &&
        key.expansionDims.size() == 3 && value.expansionDims.size() == 3 &&
        std::min(key.expansionDims[1], value.expansionDims[1]) >= kSwaWindow + count,
        "Invalid staged SWA verification commit.");
    if (count) {
        const int kc = key.dims[2], vc = value.dims[2];
        const dim3 grid((kc + vc + 255) / 256, count);
        if (key.dataType == FP8_E4M3)
            CommitSwaVerify<<<grid, 256>>>((uint8_t *)key.cudaData, (uint8_t *)value.cudaData, kc, vc, past);
        else CommitSwaVerify<<<grid, 256>>>((BF16 *)key.cudaData, (BF16 *)value.cudaData, kc, vc, past);
        CheckLaunch();
    }
    const int kept = std::min(past + count, kSwaWindow - 1);
    key.Resize({1, kept, key.dims[2]});
    value.Resize({1, kept, value.dims[2]});
}

void FastllmCudaNaiveCommitBoundSwa(const void *const *bindings, const int *accepted,
        int rows, int layers, uint64_t slidingMask, int tableStride, int keyBytes, int valueBytes) {
    const int kc = keyBytes / sizeof(uint4), vc = valueBytes / sizeof(uint4);
    CommitBoundSwa<<<dim3((kc + vc + 63) / 64, rows, layers), 64, 0, cudaStreamPerThread>>>(
        bindings, (const int2 *)accepted, slidingMask, tableStride, kc, vc);
    CheckLaunch();
}

void FastllmCudaNaiveBatchCommitSwaVerify(const std::vector<FastllmNaiveCacheCommit> &caches) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    for (const auto &c : caches) {
        const bool valid = c.key && c.value && c.past >= 0 && c.count >= 0 && c.count <= 8 &&
            c.past <= INT_MAX - c.count && FastllmNaiveKVType(c.key->dataType) && c.key->dataType == c.value->dataType &&
            c.key->dims.size() == 3 && c.value->dims.size() == 3 && c.key->dims[0] == 1 && c.value->dims[0] == 1 &&
            c.key->dataDevice == DataDevice::CUDA && c.value->dataDevice == DataDevice::CUDA &&
            c.key->dataDeviceIds.size() == 1 && c.key->dataDeviceIds[0] == device &&
            c.value->dataDeviceIds.size() == 1 && c.value->dataDeviceIds[0] == device &&
            c.key->expansionDims.size() == 3 && c.value->expansionDims.size() == 3 &&
            std::min(c.key->expansionDims[1], c.value->expansionDims[1]) >= kSwaWindow + c.count;
        if (!valid) AssertInFastLLM(false, "Invalid batched SWA commit.");
    }
    for (size_t first = 0; first < caches.size(); first += kSwaCommitsPerLaunch) {
        SwaCommitBatch batch{};
        const int count = std::min<size_t>(kSwaCommitsPerLaunch, caches.size() - first);
        int rows = 0, columns = 0, vectorColumns = 0;
        bool aligned = true;
        for (int i = 0; i < count; ++i) {
            const auto &c = caches[first + i];
            batch.key[i] = c.key->cudaData; batch.value[i] = c.value->cudaData;
            batch.kc[i] = c.key->dims[2]; batch.vc[i] = c.value->dims[2];
            batch.past[i] = c.past; batch.count[i] = c.count; batch.fp8[i] = c.key->dataType == FP8_E4M3;
            rows = std::max(rows, c.count);
            columns = std::max(columns, batch.kc[i] + batch.vc[i]);
            const int elements = batch.fp8[i] ? 16 : 8;
            aligned &= (batch.kc[i] % elements == 0 && batch.vc[i] % elements == 0 &&
                ((uintptr_t(batch.key[i]) | uintptr_t(batch.value[i])) & 15) == 0);
            vectorColumns = std::max(vectorColumns, batch.kc[i] / elements + batch.vc[i] / elements);
        }
        if (rows && columns) {
            if (aligned) {
                const int threads = vectorColumns <= 128 ? 128 : 256;
                BatchCommitSwaVerifyVec<<<dim3((vectorColumns + threads - 1) / threads, count), threads>>>(batch);
            } else {
                BatchCommitSwaVerify<<<dim3((columns + 255) / 256, rows, count), 256>>>(batch);
            }
            CheckLaunch();
        }
        for (int i = 0; i < count; ++i) {
            const auto &c = caches[first + i]; const int kept = std::min(c.past + c.count, kSwaWindow - 1);
            FastllmNaiveResizeKVLength(*c.key, kept, c.key->dims[2]);
            FastllmNaiveResizeKVLength(*c.value, kept, c.value->dims[2]);
        }
    }
}

void FastllmCudaNaiveTrimDecodeCache(fastllm::Data &key, fastllm::Data &value,
        const fastllm::Data &liveKeys, int window) {
    auto launch = [&](auto *storage) {
        using T = std::remove_pointer_t<decltype(storage)>;
        constexpr int columns = kTrimTileBytes / sizeof(T);
        int kc = key.dims[2], vc = value.dims[2];
        int blocks = (kc + columns - 1) / columns + (vc + columns - 1) / columns;
        TrimCachePairTiled<T, true><<<blocks, 256>>>((T *)key.cudaData,
            (T *)value.cudaData, kc, vc, 1, window - 1, (const int *)liveKeys.cudaData);
    };
    if (key.dataType == fastllm::FP8_E4M3) launch((uint8_t *)nullptr);
    else launch((BF16 *)nullptr);
    CheckLaunch();
}

namespace {
void LaunchDecodeIndexerTopK(const unsigned *scores, DecodeKeys keys, naive_topk::Workspace *workspace) {
    using namespace fastllm;
    auto *histograms = workspace->partials;
    auto *ties = workspace->ties;
    auto *state = &workspace->state;
    auto *candidates = &workspace->candidates;
    void *args[] = {&scores, &keys, &histograms, &ties, &state, &candidates};
    auto status = cudaLaunchCooperativeKernel((void *)naive_topk::Select<unsigned, DecodeKeys>,
        DecodeTopKBlocks(), naive_topk::kThreads, args, 0, cudaStreamPerThread);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        if (!FastllmCudaGraphIsCapturingFast())
            AssertInFastLLM(false, "Naive decode graph TopK launch failed.");
    }
}
}

namespace fastllm::ernie55 {
size_t HistoryTopKWorkspaceBytes() {
    return DecodeTopKBlocks() > 0 ? sizeof(naive_topk::Workspace) : 0;
}
HistoryCandidates CompactHistoryTopK(const unsigned *scores, const int *parallelCount, void *workspace) {
    auto *w = static_cast<naive_topk::Workspace *>(workspace);
    LaunchDecodeIndexerTopK(scores, {parallelCount, 0}, w);
    return {w->candidates.keys, &w->state.prefix, w->candidates.positions, &w->state.selected, &w->state.uniform};
}
} // namespace fastllm::ernie55

void FastllmCudaNaiveDecodeIndexer(const fastllm::Data &query,
        const fastllm::Data &weights, const fastllm::Data &packedKeys,
        const fastllm::Data &liveKeys, int capacity, bool fp8Query,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &indices, const void *const *cache) {
    using namespace fastllm;
    DecodeKeys keys{(const int *)liveKeys.cudaData, 0};
    const int stride = packedKeys.dims[2];
    Output(scratch.indexScores, INT32, {capacity});
    IndexerTopKOutput scoreOutput{(unsigned *)scratch.indexScores.cudaData, nullptr};
#ifdef FASTLLM_NAIVE_DSA_MMA
    if (fp8Query && FastllmCudaFlashInferDataTypeSupported(BFLOAT16)) {
        Output(scratch.indexQuery, BFLOAT16, {16, 128});
        Output(scratch.indexScale, FLOAT32, {16});
        naive_dsa_mma::QuantizeIndexer<<<16, 128>>>((const BF16 *)query.cudaData,
            (BF16 *)scratch.indexQuery.cudaData, (float *)scratch.indexScale.cudaData, 128, 0);
        naive_dsa_mma::IndexerDecodeScores<<<(capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys,
            naive_dsa_mma::kThreads>>>((const BF16 *)scratch.indexQuery.cudaData,
            FastllmNaiveKV(packedKeys), (const float *)scratch.indexScale.cudaData,
            (const BF16 *)weights.cudaData, scoreOutput, stride, keys, capacity - 1, cache);
    } else
#endif
    {
        Output(scratch.indexQuery, FLOAT32, {16, 128});
        RoundIndexer<<<16, 128>>>((const BF16 *)query.cudaData,
            (float *)scratch.indexQuery.cudaData, 128, 0, fp8Query);
        IndexScoresDecode<<<(capacity + 7) / 8, 256>>>((const float *)scratch.indexQuery.cudaData,
            FastllmNaiveKV(packedKeys), (const BF16 *)weights.cudaData,
            scoreOutput, stride, keys, capacity - 1, cache);
    }
    Output(scratch.topk, INT32, {(int)(sizeof(naive_topk::Workspace) / sizeof(int))});
    Output(indices, INT32, {1, naive_topk::kTopK});
    auto *workspace = (naive_topk::Workspace *)scratch.topk.cudaData;
    auto *scores = (const unsigned *)scratch.indexScores.cudaData;
    LaunchDecodeIndexerTopK(scores, keys, workspace);
    naive_topk::Sort<<<1, naive_topk::kThreads>>>(&workspace->candidates, &workspace->state,
        (int *)indices.cudaData);
    CheckLaunch();
}

#ifdef FASTLLM_NAIVE_BATCH_INDEXER
static void SelectBatchDecodeIndexerTopK(const naive_indexer_batch::Batch &descriptors,
                                         int count, int capacity) {
    namespace batch = naive_indexer_batch;
    if (capacity > 16384) {
        const int blocks = std::min(naive_topk::kMaxBlocks, (capacity + 4095) / 4096);
        for (int shift = 24; shift >= 0; shift -= 8) {
            batch::SplitHistogram<><<<dim3(blocks, count), naive_topk::kThreads>>>(descriptors, shift);
            batch::SplitThreshold<><<<count, naive_topk::kThreads>>>(descriptors, blocks, shift);
        }
        batch::SplitCompact<><<<dim3(blocks, count), naive_topk::kThreads>>>(descriptors);
    } else batch::Select<><<<count, naive_topk::kThreads>>>(descriptors);
}
static void LaunchBatchDecodeIndexerTopK(const naive_indexer_batch::Batch &descriptors,
                                         int count, int capacity) {
    SelectBatchDecodeIndexerTopK(descriptors, count, capacity);
    naive_indexer_batch::Sort<><<<count, naive_topk::kThreads>>>(descriptors);
}
static bool ScalarBatchDecodeIndexer(const fastllm::Data &query, const fastllm::Data &weights,
        const fastllm::Data &liveKeys, const std::vector<FastllmNaiveIndexerRow> &rows, bool fp8Query) {
    using namespace fastllm;
    namespace batch = naive_indexer_batch;
    if (rows.empty() || query.dataType != BFLOAT16 || weights.dataType != BFLOAT16 ||
        liveKeys.dataType != INT32 || query.dims.empty() || query.dims.back() != 2048 ||
        weights.dims.empty() || weights.dims.back() != 16) return false;
    for (const auto &r : rows)
        if (!r.key || !r.scratch || !r.indices || !FastllmNaiveKVType(r.key->dataType) ||
            r.key->dims.size() != 3 || r.key->dims[2] < 128 || r.capacity <= 0 ||
            r.capacity > naive_topk::kMaxKeys || r.sequence < 0 || r.sequence >= liveKeys.Count(0) ||
            (size_t)(r.sequence + 1) * 2048 > query.Count(0) ||
            (size_t)(r.sequence + 1) * 16 > weights.Count(0)) return false;
    for (int first = 0; first < (int)rows.size(); first += batch::BatchLimit) {
        const int count = std::min(batch::BatchLimit, (int)rows.size() - first);
        batch::Batch descriptors{}; int capacity = 0;
        for (int i = 0; i < count; ++i) {
            const auto &r = rows[first + i]; auto &scratch = *r.scratch;
            Output(scratch.indexQuery, FLOAT32, {16, 128});
            Output(scratch.indexScores, INT32, {r.capacity});
            Output(scratch.topk, INT32, {(int)(sizeof(naive_topk::Workspace) / sizeof(int))});
            Output(*r.indices, INT32, {1, naive_topk::kTopK});
            descriptors.rows[i] = {FastllmNaiveKV(*r.key), (const int *)liveKeys.cudaData + r.sequence,
                (BF16 *)scratch.indexQuery.cudaData, nullptr, (unsigned *)scratch.indexScores.cudaData,
                (naive_topk::Workspace *)scratch.topk.cudaData, (int *)r.indices->cudaData,
                r.sequence, r.key->dims[2], r.cache};
            capacity = std::max(capacity, r.capacity);
        }
        RoundBatchIndexer<<<dim3(16, count), 128>>>((const BF16 *)query.cudaData, descriptors, fp8Query);
        BatchIndexScoresScalar<<<dim3((capacity + 7) / 8, count), 256>>>((const BF16 *)weights.cudaData, descriptors);
        LaunchBatchDecodeIndexerTopK(descriptors, count, capacity);
    }
    CheckLaunch();
    return true;
}

#endif

#if defined(FASTLLM_NAIVE_BATCH_INDEXER) && (defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)) && CUDART_VERSION >= 12040
// Covers 1M+ model contexts (with verifyWidth headroom) without changing
// cooperative-launch kMaxKeys (256K) or captured CUDA Graph shapes.
constexpr int kMaxLongKeys = 1 << 21;
template <bool SortHigher = true, class Batch>
static bool LaunchOrderedTopKSplits(const Batch &sel, int count, int splits, cudaStream_t stream = nullptr) {
    namespace ordered = naive_indexer_ordered_topk;
    if (!BulkKernelSupported(ordered::OrderedTopKMultiHist<Batch>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiCutoff<Batch, SortHigher>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiCompact<Batch, SortHigher>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiSort<Batch, SortHigher>, ordered::SharedBytes, 90)) return false;
    const dim3 grid(splits, count);
    ordered::OrderedTopKMultiHist<Batch><<<grid, ordered::Threads, 0, stream>>>(sel, splits);
    ordered::OrderedTopKMultiCutoff<Batch, SortHigher><<<count, ordered::Threads, 0, stream>>>(sel, splits);
    ordered::OrderedTopKMultiCompact<Batch, SortHigher><<<grid, ordered::Threads, 0, stream>>>(sel, splits);
    ordered::OrderedTopKMultiSort<Batch, SortHigher><<<count, ordered::Threads, ordered::SharedBytes, stream>>>(sel);
    return true;
}

template <class Batch>
static bool LaunchSm90TopKSplits16(const Batch &sel, int count, int splits) {
    namespace ordered = naive_indexer_ordered_topk;
    if (!BulkKernelSupported(ordered::OrderedTopKMultiHist16<Batch>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiCutoff16<Batch>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiCompact16<Batch>, 0, 90) ||
        !BulkKernelSupported(ordered::OrderedTopKMultiSortParallel<Batch>, ordered::SharedBytes, 90)) return false;
    const dim3 grid(splits, count);
    ordered::OrderedTopKMultiHist16<Batch><<<grid, ordered::Threads>>>(sel, splits);
    ordered::OrderedTopKMultiCutoff16<Batch><<<count, 512>>>(sel, splits);
    ordered::OrderedTopKMultiCompact16<Batch><<<grid, ordered::Threads>>>(sel, splits);
    ordered::OrderedTopKMultiSortParallel<Batch><<<dim3(2, count), ordered::Threads, ordered::SharedBytes>>>(sel);
    return true;
}

static void LaunchSm90OrderedTopK(const naive_indexer_batch::LocalTopKRow *rows, int totalRows, int capacity) {
    namespace batch = naive_indexer_batch;
    namespace ordered = naive_indexer_ordered_topk;
    const bool multi = capacity > ordered::kSingleCtaMax && (totalRows < DeviceSMCount() * 2 || capacity >= 65536);
    const bool use16 = multi;
    const int splits16 = std::min(ordered::kMaxSplits16, std::max(2, (capacity + 4095) / 4096));
    const int splits = std::min(ordered::kMaxSplits, std::max(2, (capacity + 8191) / 8192));
    for (int first = 0; first < totalRows; first += batch::kLocalTopKLimit) {
        const int n = std::min(batch::kLocalTopKLimit, totalRows - first);
        if (n <= ordered::kCompactTopKLimit) {
            ordered::CompactTopKBatch<ordered::kCompactTopKLimit> sel{};
            sel.ranks = 1;
            std::copy_n(rows + first, n, sel.rows);
            if (use16 && LaunchSm90TopKSplits16(sel, n, splits16)) continue;
            if (multi && LaunchOrderedTopKSplits(sel, n, splits)) continue;
            if (BulkKernelSupported(ordered::OrderedTopKCompact, ordered::SharedBytes, 90)) {
                ordered::OrderedTopKCompact<<<n, ordered::Threads, ordered::SharedBytes>>>(sel);
                continue;
            }
        }
        batch::LocalTopKBatch sel{};
        sel.ranks = 1;
        std::copy_n(rows + first, n, sel.rows);
        if (use16 && LaunchSm90TopKSplits16(sel, n, splits16)) continue;
        if (n > ordered::kCompactTopKLimit && multi && LaunchOrderedTopKSplits(sel, n, splits)) continue;
        ordered::OrderedTopK<true><<<n, ordered::Threads, ordered::SharedBytes>>>(sel);
    }
}
#endif

bool FastllmCudaNaiveBatchDecodeIndexer(const fastllm::Data &query,
        const fastllm::Data &weights, const fastllm::Data &liveKeys,
        const std::vector<FastllmNaiveIndexerRow> &rows, bool fp8Query,
        int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen) {
    return FastllmCudaNaiveBatchDecodeIndexer(query, weights, liveKeys, rows, fp8Query,
        contextRank, contextRanks, exchange, contextPageLen, 0);
}

bool FastllmCudaNaiveBatchDecodeIndexer(const fastllm::Data &query,
        const fastllm::Data &weights, const fastllm::Data &liveKeys,
        const std::vector<FastllmNaiveIndexerRow> &rows, bool fp8Query,
        int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen, int directWidth) {
#ifdef FASTLLM_NAIVE_BATCH_INDEXER
#ifdef FASTLLM_NAIVE_DSA_MMA
    if (!fp8Query || !FastllmCudaFlashInferDataTypeSupported(fastllm::BFLOAT16))
#endif
    {
        if (contextRanks != 1 || contextRank != 0 || contextPageLen) return false;
        return ScalarBatchDecodeIndexer(query, weights, liveKeys, rows, fp8Query);
    }
#endif
#if defined(FASTLLM_NAIVE_DSA_MMA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    using namespace fastllm;
    namespace batch = naive_indexer_batch;
    constexpr int heads = naive_dsa_mma::kHeads, dim = naive_dsa_mma::kIndexerDim;
    if (rows.empty() || query.dataType != BFLOAT16 ||
        weights.dataType != BFLOAT16 || liveKeys.dataType != INT32 ||
        query.dims.empty() || query.dims.back() != heads * dim ||
        weights.dims.empty() || weights.dims.back() != heads) return false;
    const bool cp = contextRanks > 1;
    if (contextPageLen && (!cp || contextPageLen < contextRanks || contextPageLen % contextRanks)) return false;
    const bool direct = directWidth != 0;
    const int width = direct ? directWidth : naive_topk::kTopK;
    if (direct && (!contextPageLen || width < 1 || width > naive_topk::kTopK)) return false;
    if (contextRanks < 1 || contextRank < 0 || contextRank >= contextRanks ||
        (cp && (!exchange || exchange->dataType != INT32 ||
         exchange->Count(0) < (size_t)contextRanks * rows.size() * width * 2))) return false;
    std::vector<batch::Batch> packedBatches;
    std::vector<int> packedStarts;
    if (cp && !direct) packedBatches.reserve((rows.size() + batch::BatchLimit - 1) / batch::BatchLimit);
    auto pagedShardCapacity = [&](int capacity) {
        return (1 + (capacity - 1) / contextPageLen) * (contextPageLen / contextRanks);
    };
    const int arch = FastllmCudaRuntimeArch();
    const bool blackwell = !cp && (arch == 100 || arch == 103);
    const auto cacheType = rows.front().key ? rows.front().key->dataType : BFLOAT16;
    // Paged shards scan local keys and exchange at most kTopK pairs per rank.
    // Only contiguous CP retains the old capacity limit.
    const int maxCapacity = cp && !contextPageLen ? naive_topk::kMaxKeys : INT_MAX / 2;
#if (defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)) && CUDART_VERSION >= 12040
    const int nativeMaxKeys = (!cp && (arch == 90 || blackwell)) ? kMaxLongKeys : naive_topk::kMaxKeys;
#else
    const int nativeMaxKeys = naive_topk::kMaxKeys;
#endif
    bool nativeScores = arch == 90 || (blackwell && rows.size() >= 4 &&
        (cacheType == BFLOAT16 || cacheType == FP8_E4M3) &&
        BulkKernelSupported(batch::HopperScores<false>, 0, 80));
    bool wideLayoutOk = blackwell && rows.size() >= 4 &&
        (cacheType == BFLOAT16 || cacheType == FP8_E4M3);
    for (const auto &row : rows) {
        if (!row.key || !row.scratch || !row.indices || !FastllmNaiveKVType(row.key->dataType) ||
            row.key->dims.size() != 3 || row.key->dims[2] <
                (contextPageLen && row.key->kvCacheFp8Indexer ? FastllmNaiveIndexerBytes / row.key->unitSize : dim) ||
            (contextPageLen && row.key->pageLen != contextPageLen / contextRanks) ||
            row.capacity <= 0 || row.capacity > maxCapacity ||
            row.sequence < 0 || row.sequence >= liveKeys.Count(0) ||
            (size_t)(row.sequence + 1) * heads * dim > query.Count(0) ||
            (size_t)(row.sequence + 1) * heads > weights.Count(0)) return false;
        if (direct && width < std::min(naive_topk::kTopK, pagedShardCapacity(row.capacity))) return false;
        // cp.async copies 16 bytes; FP8 therefore needs twice as many elements.
        // Above the former batch limit the single-row path used BF16 MMA on
        // quantized keys. Keep its accumulation order, including TopK ties.
        const bool rowOk = row.key->dataType == cacheType &&
            row.key->kvCacheFp8Indexer == rows.front().key->kvCacheFp8Indexer &&
            row.key->dims[2] % (cacheType == FP8_E4M3 ? 16 : 8) == 0 &&
            (uintptr_t)FastllmNaiveKV(*row.key).base % 16 == 0 &&
            (!blackwell || !row.key->kvCacheFp8Indexer || row.key->isPagedKVCache);
        nativeScores = nativeScores && row.capacity <= nativeMaxKeys && rowOk;
        wideLayoutOk = wideLayoutOk && rowOk;
    }

    auto prepareRow = [&](int index) {
        const auto &row = rows[index];
        auto &scratch = *row.scratch;
        Output(scratch.indexQuery, BFLOAT16, {heads, dim});
        Output(scratch.indexScale, FLOAT32, {heads});
        Output(scratch.indexScores, INT32, {row.capacity});
        Output(scratch.topk, INT32, {(int)(sizeof(naive_topk::Workspace) / sizeof(int))});
        Output(*row.indices, INT32, {1, naive_topk::kTopK});
        batch::Row descriptor = {FastllmNaiveKV(*row.key),
            (const int *)liveKeys.cudaData + row.sequence, (BF16 *)scratch.indexQuery.cudaData,
            (float *)scratch.indexScale.cudaData, (unsigned *)scratch.indexScores.cudaData,
            (naive_topk::Workspace *)scratch.topk.cudaData, (int *)row.indices->cudaData,
            row.sequence, row.key->dims[2], row.cache};
        descriptor.cpRank = contextRank;
        descriptor.cpRanks = contextRanks;
        descriptor.contextPageLen = contextPageLen;
        return descriptor;
    };
    bool compactScores = false;
    std::vector<batch::Row> compactRows;
#if CUDART_VERSION >= 12040
    // Only combine descriptor chunks for the validated large Hopper CP4
    // paged-FP8 layout. Small batches and other layouts keep their old path.
    compactScores = nativeScores && cacheType == FP8_E4M3 && cp && contextRanks == 4 &&
        contextPageLen == 128 && rows.size() > batch::BatchLimit &&
        rows.size() <= naive_indexer_compact::CompactLimit;
    for (const auto &row : rows)
        compactScores = compactScores && row.key->dims[2] == rows.front().key->dims[2];
    compactScores = compactScores &&
        BulkKernelSupported(naive_indexer_compact::Scores<true>, 0, 90);
    if (compactScores) {
        namespace compact = naive_indexer_compact;
        compact::CompactBatch descriptors{};
        compactRows.reserve(rows.size());
        int capacity = 0;
        for (int i = 0; i < (int)rows.size(); ++i) {
            compactRows.push_back(prepareRow(i));
            const auto &r = compactRows.back();
            descriptors.rows[i] = {r.key.base, r.key.pages, r.cache, r.key.offset,
                r.live, r.query, r.scale, r.scores, r.sequence};
            if (!i) {
                descriptors.stride = r.stride;
                descriptors.pageLen = r.key.pageLen;
                descriptors.pageShift = r.key.pageShift;
                descriptors.cpRank = contextRank;
                descriptors.cpRanks = contextRanks;
                descriptors.contextPageLen = contextPageLen;
                descriptors.scaledIndexer = r.key.scaledIndexer;
            }
            capacity = std::max(capacity, rows[i].capacity);
        }
        capacity = pagedShardCapacity(capacity);
        compact::QuantizeCompact<<<dim3(heads, rows.size()), dim>>>(
            (const BF16 *)query.cudaData, descriptors);
        const int blocks = DecodeIndexerScoreBlocks(rows.size(),
            (capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys, 128);
        // Flat caches retain the original score kernel; only native32-key
        // pages reuse an address across the two16-key halves.
        if (descriptors.pageLen == 32 &&
            BulkKernelSupported(compact::Scores<true, true>, 0, 90)) {
            compact::Scores<true, true><<<dim3(blocks, rows.size()), 128>>>(
                (const BF16 *)weights.cudaData, descriptors);
        } else {
            compact::Scores<true><<<dim3(blocks, rows.size()), 128>>>(
                (const BF16 *)weights.cudaData, descriptors);
        }
    }

    // Score descriptors contain KV geometry; selection needs only four
    // pointers per row. Keep its batch size independent of score chunking.
    int localCapacity = 0;
    for (const auto &row : rows) localCapacity = std::max(localCapacity, row.capacity);
    if (contextPageLen) localCapacity = pagedShardCapacity(localCapacity);
    constexpr size_t localSortBytes = naive_indexer_sortpack::SortBytes<256, 5, true>();
    const bool compactTopK = !direct && nativeScores && contextRanks == 4 && contextPageLen && rows.size() >= 128 &&
        localCapacity > 16384 && localCapacity <= 65536 &&
        BulkKernelSupported(naive_indexer_wide_select::SelectWide<batch::LocalTopKBatch>, 0, 90) &&
        BulkKernelSupported(naive_indexer_sortpack::SortPack<256, 5, true, true, batch::LocalTopKBatch>,
                            localSortBytes, 90) &&
        BulkKernelSupported(batch::CopyPacked<batch::LocalTopKBatch>, 0, 90);
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)
    const bool sm90OrderedTopK = arch == 90 && !cp && !direct && nativeScores &&
        (rows.size() >= 48 || localCapacity > naive_indexer_ordered_topk::kSingleCtaMax) &&
        localCapacity > naive_topk::kTopK && localCapacity <= kMaxLongKeys &&
        BulkKernelSupported(naive_indexer_ordered_topk::OrderedTopK<true>, naive_indexer_ordered_topk::SharedBytes, 90);
#else
    constexpr bool sm90OrderedTopK = false;
#endif
    if ((compactTopK || sm90OrderedTopK) && !compactScores) compactRows.reserve(rows.size());
#endif

#if CUDART_VERSION >= 12040
    // The page table and its graph-rebound binding must match within each query group.
    auto sharesGroupKV = [&](int first, int count, int queries) {
        for (int i = 0; i < count; i += queries) {
            const auto &owner = rows[first + i];
            for (int j = 1; j < queries; ++j) {
                const auto &row = rows[first + i + j];
                if (row.key != owner.key || row.cache != owner.cache || row.capacity != owner.capacity) return false;
            }
        }
        return true;
    };
#endif
    std::vector<int> rowOrder;
    int pairedRows = 0;
    if (!cp && arch == 90 && nativeScores && cacheType == BFLOAT16 &&
            !rows.front().key->kvCacheFp8Indexer && rows.size() >= 16) {
        std::vector<int> singles;
        rowOrder.reserve(rows.size());
        for (int first = 0; first < (int)rows.size();) {
            int end = first + 1;
            while (end < (int)rows.size() && rows[end].key == rows[first].key &&
                    rows[end].cache == rows[first].cache && rows[end].capacity == rows[first].capacity) ++end;
            int next = first;
            for (; next + 1 < end; next += 2) {
                rowOrder.push_back(next); rowOrder.push_back(next + 1);
            }
            if (next < end) singles.push_back(next);
            first = end;
        }
        pairedRows = rowOrder.size();
        rowOrder.insert(rowOrder.end(), singles.begin(), singles.end());
    }
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100) && CUDART_VERSION >= 12040
    namespace sm = naive_indexer_sm100;
    using VerifyTopK = batch::LocalTopKBatch;
    static_assert(sm::VerifyLimit <= batch::kLocalTopKLimit);
    namespace ordered = naive_indexer_ordered_topk;
    const bool wideShape = wideLayoutOk && rows.size() >= sm::VerifyQueries &&
        (cacheType == FP8_E4M3 || rows.front().key->kvCacheFp8Indexer) &&
        localCapacity > naive_topk::kTopK;
    constexpr size_t sortBytes = naive_indexer_sortpack::SortBytes<256, 5, true, false>();
    auto sort = naive_indexer_sortpack::SortPack<256, 5, true, false, VerifyTopK>;
    auto orderedTopKKernel = ordered::OrderedTopK<false>;
    auto balancedTopKKernel = ordered::BalancedOrderedTopK<false>;
    auto balancedTopKBlocks = [&]() -> int {
        static std::mutex mutex;
        static std::map<std::pair<int, const void *>, int> cache;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return 0;
        const void *fn = reinterpret_cast<const void *>(balancedTopKKernel);
        std::lock_guard<std::mutex> lock(mutex);
        auto it = cache.find({device, fn});
        if (it != cache.end()) return it->second;
        int coop = 0, sms = 0, maxBlocks = 0;
        int blocks = 0;
        if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device) == cudaSuccess && coop &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms > 0 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocks, fn, ordered::Threads, 0) == cudaSuccess &&
            maxBlocks > 0) {
            blocks = std::min(sms * std::min(maxBlocks, 3), ordered::kMaxBalancedBlocks);
        }
        cache.emplace(std::make_pair(device, fn), blocks);
        return blocks;
    };
    const int balancedBlocks = blackwell ? balancedTopKBlocks() : 0;
    // Always configure max dynamic shared memory on OrderedTopK without short-circuiting.
    const bool singleOrderedOk = blackwell && BulkKernelSupported(orderedTopKKernel, ordered::SharedBytes, 90);
    // The cooperative launch may decline a batch. Its single-CTA fallback must be available.
    const bool orderedTopK = wideShape && singleOrderedOk;
    const bool wideVerify = wideShape && (orderedTopK ||
        (localCapacity <= 65536 &&
         BulkKernelSupported(naive_indexer_wide_select::SelectWide<VerifyTopK>, 0, 90) &&
         BulkKernelSupported(sort, sortBytes, 90)));
    auto launchBalancedOrOrdered = [&](VerifyTopK &selection, int count, int cap) {
        // Smaller verification batches stripe long rows across the available cooperative blocks.
        if (balancedBlocks > 0 && count <= balancedBlocks && count < 64 && cap > 32768) {
            void *args[] = {&selection, &count};
            if (cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(balancedTopKKernel),
                    dim3(balancedBlocks), dim3(ordered::Threads), args, 0, cudaStreamPerThread) == cudaSuccess) {
                return;
            }
        }
        orderedTopKKernel<<<count, ordered::Threads, ordered::SharedBytes, cudaStreamPerThread>>>(selection);
    };
    auto tryWideVerify = [&](int first, int count) {
        // Capture uses KV capacity. Each replay splits only rows whose live length needs it.
        const bool splitLongRows = arch == 103 && count >= 64 && localCapacity >= 32768;
        const bool groupEight = blackwell && count % sm::WideVerifyQueries == 0 &&
                                sharesGroupKV(first, count, sm::WideVerifyQueries);
        // A shared eight-query binding also satisfies both four-query groups.
        if (!groupEight && !sharesGroupKV(first, count, sm::VerifyQueries)) return false;
        sm::VerifyBatch scores{};
        VerifyTopK selection{};
        selection.ranks = 1;
        for (int i = 0; i < count; ++i) {
            const auto r = prepareRow(first + i);
            scores.rows[i] = {r.key, r.live, r.query, r.scale, r.scores, r.sequence, r.stride, r.cache};
            selection.rows[i] = {r.live, r.scores, r.workspace, r.indices};
        }
        const bool useWideHier = count <= 148 && localCapacity > 262144;
        constexpr size_t hierSmem256 = ordered::HierBlockSmemBytes<8, 256, 3072>();
        constexpr size_t hierSmem512 = ordered::HierBlockSmemBytes<8, 512, 3072>();
        auto hierKernel256 = ordered::HierBlockTopK<8, 256, 3072, VerifyTopK>;
        auto hierKernel512 = ordered::HierBlockTopK<8, 512, 3072, VerifyTopK>;
        const bool hierSupported = orderedTopK && !rows[first].key->kvCacheFp8Indexer && (useWideHier
            ? BulkKernelSupported(hierKernel512, hierSmem512, 90)
            : BulkKernelSupported(hierKernel256, hierSmem256, 90));
        unsigned *tmBase = nullptr;
        int tmStride = 0;
        if (hierSupported) {
            const auto &tm0 = rows[first].scratch->indexTileMax;
            const int needStride = FastllmNaiveIndexTileMaxStride(localCapacity);
            if (tm0.cudaData && tm0.dataType == INT32 && needStride > 0 && (int)tm0.Count(0) >= needStride &&
                (reinterpret_cast<uintptr_t>(tm0.cudaData) & 15) == 0) {
                auto *base0 = reinterpret_cast<unsigned *>(tm0.cudaData);
                const int s0 = (int)tm0.Count(0);
                bool contig = (s0 % 4 == 0);
                for (int i = 1; contig && i < count; ++i) {
                    const auto &tmi = rows[first + i].scratch->indexTileMax;
                    contig = (tmi.cudaData == base0 + size_t(i) * s0 && (int)tmi.Count(0) >= needStride);
                }
                if (contig) { tmBase = base0; tmStride = s0; }
            }
        }
        // This row's selection scratch is idle until the scoring kernel retires.
        auto *workspace = selection.rows[0].workspace;
        bool wroteTileMax = false;
        if (!FastllmCudaNaiveVerifyIndexerSm100(scores, count, localCapacity, (const BF16 *)query.cudaData,
                (const BF16 *)weights.cudaData, workspace->partials, sizeof(workspace->partials), cudaStreamPerThread,
                groupEight ? sm::WideVerifyQueries : sm::VerifyQueries, tmBase, tmStride, &wroteTileMax))
            return false;
        if (orderedTopK) {
            if (wroteTileMax) {
                if (useWideHier)
                    hierKernel512<<<count, 512, hierSmem512, cudaStreamPerThread>>>(selection, tmBase, tmStride);
                else
                    hierKernel256<<<count, 256, hierSmem256, cudaStreamPerThread>>>(selection, tmBase, tmStride);
                return true;
            }
            if (splitLongRows && LaunchOrderedTopKSplits<false>(selection, count, ordered::kMaxSplits, cudaStreamPerThread))
                return true;
            launchBalancedOrOrdered(selection, count, localCapacity);
        } else {
            naive_indexer_wide_select::SelectWide<<<count, 1024>>>(selection);
            sort<<<count, 256, sortBytes>>>(selection);
        }
        return true;
    };
#endif
    bool wgmmaAllDone = false;
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && CUDART_VERSION >= 12040
    // For large eager verification batches (>128 rows, beyond the fused DP DSA
    // graph's 128-row exact path), score all sequence groups in one SM90a
    // FP8 WGMMA launch instead of splitting across BatchLimit chunks.
    if (sm90OrderedTopK && cacheType == FP8_E4M3 && rows.size() > 128 && rowOrder.empty()) {
        int wgmmaQueries = 0;
        for (int q : {8, 6, 4}) {
            if ((int)rows.size() % q == 0 && sharesGroupKV(0, (int)rows.size(), q)) {
                wgmmaQueries = q;
                break;
            }
        }
        if (wgmmaQueries) {
            const int totalRows = (int)rows.size();
            const int groupCount = totalRows / wgmmaQueries;
            int maxCapacity = 0;
            for (int f = 0; f < totalRows; f += batch::BatchLimit) {
                const int cnt = std::min(batch::BatchLimit, totalRows - f);
                batch::Batch desc{};
                for (int i = 0; i < cnt; ++i) {
                    desc.rows[i] = prepareRow(f + i);
                    compactRows.push_back(desc.rows[i]);
                    maxCapacity = std::max(maxCapacity, rows[f + i].capacity);
                }
                batch::Quantize<<<dim3(heads, cnt), dim>>>((const BF16 *)query.cudaData, desc);
            }
            std::vector<naive_indexer::WgmmaGroup> wgmmaGroups(groupCount);
            for (int g = 0; g < groupCount; ++g) {
                const auto &r0 = compactRows[g * wgmmaQueries];
                auto &wg = wgmmaGroups[g];
                wg.key = r0.key;
                wg.cache = r0.cache;
                wg.stride = r0.stride;



                for (int q = 0; q < wgmmaQueries; ++q) {
                    const auto &rq = compactRows[g * wgmmaQueries + q];
                    wg.query[q] = rq.query;
                    wg.scale[q] = rq.scale;
                    wg.scores[q] = rq.scores;
                    wg.live[q] = rq.live;
                    wg.sequence[q] = rq.sequence;
                }
            }
            const int tiles = (maxCapacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys;
            wgmmaAllDone = naive_indexer::LaunchWgmmaScores(
                wgmmaGroups.data(), groupCount, wgmmaQueries, tiles, (const BF16 *)weights.cudaData);
            if (!wgmmaAllDone) compactRows.clear();
        }
    }
#endif
    for (int first = wgmmaAllDone ? (int)rows.size() : 0; first < (int)rows.size();) {
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100) && CUDART_VERSION >= 12040
        int wideCount = std::min(sm::VerifyLimit, (int)rows.size() - first) / sm::VerifyQueries * sm::VerifyQueries;
        // A ragged tail or a smaller resident grid can still use the original
        // verification tiles when the full group cannot share a launch.
        while (wideVerify && wideCount >= sm::VerifyQueries && !tryWideVerify(first, wideCount)) {
            wideCount = wideCount > 2 * sm::BatchLimit ? 2 * sm::BatchLimit :
                        wideCount > sm::BatchLimit ? sm::BatchLimit : 0;
        }
        if (wideVerify && wideCount >= sm::VerifyQueries) {
            first += wideCount;
            continue;
        }
#endif
        const bool pairChunk = first < pairedRows;
        int count = std::min(pairChunk ? (batch::BatchLimit / 2) * 2 : batch::BatchLimit,
            (pairChunk ? pairedRows : (int)rows.size()) - first);
        if (blackwell) count = std::min(count, 128);
        int sharedQueries = 1;
#if CUDART_VERSION >= 12040
        // Reuse one K tile across adjacent verification queries. Keep row
        // order intact for CP exchange; ragged groups and other layouts fall
        // back to the single-query kernel. Paged CP has a common local origin;
        // contiguous CP can change Begin() with each device length.
        if (!compactScores && nativeScores && (cacheType == FP8_E4M3 || (blackwell && rows.front().key->kvCacheFp8Indexer)) && rows.size() >= 16 &&
                (!cp || contextPageLen) && rowOrder.empty()) {
            for (int queries : {8, 4, 2}) {
                const int aligned = count / queries * queries;
                auto kernel = queries == 8 ? batch::HopperScoresSharedHead<8> :
                    queries == 4 ? batch::HopperScoresSharedHead<4> : batch::HopperScoresSharedHead<2>;
                if (aligned && sharesGroupKV(first, aligned, queries) && BulkKernelSupported(kernel, 0, 90)) {
                    sharedQueries = queries;
                    count = aligned;
                    break;
                }
            }
        }
#endif
        batch::Batch descriptors{};
        int capacity = 0;
        for (int i = 0; i < count; ++i) {
            const int index = rowOrder.empty() ? first + i : rowOrder[first + i];
            const auto &row = rows[index];
            descriptors.rows[i] = compactScores ? compactRows[first + i] : prepareRow(index);
#if CUDART_VERSION >= 12040
            if ((compactTopK || sm90OrderedTopK) && !compactScores) compactRows.push_back(descriptors.rows[i]);
#endif
            capacity = std::max(capacity, row.capacity);
        }
        if (contextPageLen) capacity = pagedShardCapacity(capacity);
        else if (cp) capacity = ((capacity + contextRanks * 64 - 1) / (contextRanks * 64)) * 64;
        if (!compactScores) {
            batch::Quantize<<<dim3(heads, count), dim>>>((const BF16 *)query.cudaData, descriptors);
            const bool fp8Keys = cacheType == FP8_E4M3 || rows.front().key->kvCacheFp8Indexer;
            // Native FP8 tiles use less shared memory and admit more resident CTAs.
            auto pairedKernel = batch::HopperScores<false, false, 2>;
            bool paired = pairChunk && count >= 16;
            paired = paired && BulkKernelSupported(pairedKernel, 0, 90);
            // A long graph can have just one long live row. Give that row a
            // full grid budget; short rows retire their unused tiles.
            const int scoreRows = capacity > naive_topk::kMaxKeys ? 1 :
                (paired ? count / 2 : count / sharedQueries);
            const int scoreBlocks = DecodeIndexerScoreBlocks(scoreRows,
                (capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys, blackwell && nativeScores ? 7 :
                    nativeScores && fp8Keys && CUDART_VERSION >= 12040 ? (sharedQueries == 8 ? 32 : 64) : 32);
            const dim3 grid(scoreBlocks, paired ? count / 2 : count / sharedQueries);
            bool blackwellScores = false;
#ifdef FASTLLM_ENABLE_NAIVE_INDEXER_SM100
            if (blackwell && nativeScores && (sharedQueries == 1 || count >= 32)) {
                naive_indexer_sm100::Row entries[naive_indexer_sm100::BatchLimit];
                for (int i = 0; i < count; ++i) {
                    const auto &r = descriptors.rows[i];
                    entries[i] = {r.key, r.live, r.query, r.scale, r.scores, r.sequence, r.stride, r.cache};
                }
                blackwellScores = FastllmCudaNaiveIndexerSm100(entries, count, capacity,
                    (const BF16 *)weights.cudaData, cudaStreamPerThread);
            }
#endif
            if (!blackwellScores) {
                if (paired) {
                    pairedKernel<<<grid, 128>>>((const BF16 *)weights.cudaData, descriptors);
                } else
#if CUDART_VERSION >= 12040
                // Check the compiled PTX image as well as the runtime GPU: an SM80
                // image JITed on Hopper must retain the original compatible path.
                if (nativeScores && (cacheType == FP8_E4M3 || (blackwell && fp8Keys)) && (rows.size() >= 16 || blackwell) &&
                    BulkKernelSupported(batch::HopperScoresSharedHead<>, 0, 90)) {
                    auto kernel = sharedQueries == 8 ? batch::HopperScoresSharedHead<8> :
                        sharedQueries == 4 ? batch::HopperScoresSharedHead<4> :
                        sharedQueries == 2 ? batch::HopperScoresSharedHead<2> : batch::HopperScoresSharedHead<>;
                    kernel<<<grid, sharedQueries == 8 ? 256 : 128>>>((const BF16 *)weights.cudaData, descriptors);
                } else
#endif
                if (nativeScores) {
                    auto kernel = fp8Keys ? batch::HopperScores<true, (CUDART_VERSION >= 12040)> : batch::HopperScores<false>;
                    kernel<<<grid, 128>>>((const BF16 *)weights.cudaData, descriptors);
                } else {
                    batch::Scores<<<grid, naive_dsa_mma::kThreads>>>((const BF16 *)weights.cudaData, descriptors);
                }
            }
        }
#if CUDART_VERSION >= 12040
        if (compactTopK || sm90OrderedTopK) {
            first += count;
            continue;
        }
#endif
        uint2 *pairs = direct ? (uint2 *)exchange->cudaData + ((size_t)contextRank * rows.size() + first) * width : nullptr;
        if (direct && capacity <= naive_topk::kTopK) {
            auto kernel = capacity <= 512 ? batch::SortContextPairs<4> :
                          capacity <= 1024 ? batch::SortContextPairs<8> : batch::SortContextPairs<16>;
            kernel<<<count, 128>>>(descriptors, pairs, width);
            first += count;
            continue;
        }
        // Sort independent 1K tiles in parallel, then keep the first K across
        // the tiles. The idle histogram storage holds all intermediate pairs.
        constexpr int tile = 1024, maxTiles = 8;
        static_assert(sizeof(naive_topk::Workspace::partials) >= tile * maxTiles * sizeof(uint2));
        if (direct && capacity <= tile * maxTiles) {
            const int tiles = (capacity + tile - 1) / tile;
            batch::SortContextPairs<8, true><<<dim3(tiles, count), 128>>>(descriptors, nullptr, tile);
            const int lanes = tiles <= 4 ? 4 : 8;
            auto kernel = tiles <= 4 ? batch::MergeContextPairs<4, true> : batch::MergeContextPairs<8, true>;
            kernel<<<dim3((tiles * tile * lanes + 255) / 256, count), 256>>>(descriptors, tile, pairs);
            first += count;
            continue;
        }
        // Fuse exact threshold selection and stable sorting. Refining to 2048
        // candidates pays off for short contexts; longer rows keep 4096 slots.
        // CP layouts, long contexts and unsupported images retain their paths.
        if (!cp && (blackwell || (nativeScores && rows.size() >= 16)) && capacity <= 16384) {
            namespace sortpack = naive_indexer_sortpack;
            auto kernel = capacity <= 4096 ? sortpack::SelectSort<2048> :
                blackwell ? sortpack::SelectSort<4096, true> : sortpack::SelectSort<4096>;
            const size_t bytes = capacity <= 4096 ? sortpack::SortBytes<256, 5, true, false, 2048>()
                                                  : sortpack::SortBytes<256, 5, true, false, 4096>();
            if (BulkKernelSupported(kernel, bytes, 90)) {
                kernel<<<count, 256, bytes>>>(descriptors);
                first += count;
                continue;
            }
        }
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100) && CUDART_VERSION >= 12040
        if (!cp && !direct && blackwell && nativeScores && capacity > 16384 &&
            singleOrderedOk) {
            VerifyTopK selection{};
            selection.ranks = 1;
            for (int i = 0; i < count; ++i) {
                const auto &r = descriptors.rows[i];
                selection.rows[i] = {r.live, r.scores, r.workspace, r.indices};
            }
            launchBalancedOrOrdered(selection, count, capacity);
            first += count;
            continue;
        }
#endif
        // Bound the single-CTA row work; retain the existing paths for
        // short rows, small batches, other CP layouts and architectures.
        const bool wideSelect = ((cp && contextRanks == 4 && contextPageLen && arch == 90) ||
            (blackwell && nativeScores && sharedQueries > 1 && count >= 32)) &&
            rows.size() >= 16 && capacity > 16384 && capacity <= 65536 &&
            BulkKernelSupported(naive_indexer_wide_select::SelectWide<>, 0, 90);
        if (wideSelect) {
            naive_indexer_wide_select::SelectWide<<<count, 1024>>>(descriptors);
        } else {
            SelectBatchDecodeIndexerTopK(descriptors, count, capacity);
        }
        if (direct) {
            batch::SortContextPairs<0><<<count, naive_topk::kThreads>>>(descriptors, pairs, width);
            first += count;
            continue;
        }
        bool packed = false;
        if (cp && contextRanks == 4 && contextPageLen && nativeScores && rows.size() >= 16) {
            namespace sortpack = naive_indexer_sortpack;
            if (rows.size() >= 128) {
                constexpr size_t bytes = sortpack::SortBytes<256, 5, true>();
                if (BulkKernelSupported(sortpack::SortPack<256, 5, true>, bytes, 90)) {
                    sortpack::SortPack<256, 5, true><<<count, 256, bytes>>>(descriptors);
                    packed = true;
                }
            } else {
                constexpr size_t bytes = sortpack::SortBytes<512, 6, true>();
                if (BulkKernelSupported(sortpack::SortPack<512, 6, true>, bytes, 90)) {
                    sortpack::SortPack<512, 6, true><<<count, 512, bytes>>>(descriptors);
                    packed = true;
                }
            }
        }
        // Independent verification rows need only the sorted indices. Reuse
        // the stable cooperative sort without CP packing; unsupported images
        // and small batches keep the existing generic implementation.
        if (!cp && nativeScores && rows.size() >= 16) {
            namespace sortpack = naive_indexer_sortpack;
            constexpr size_t bytes = sortpack::SortBytes<256, 5, true, false>();
            if (BulkKernelSupported(sortpack::SortPack<256, 5, true, false>, bytes, 90)) {
                sortpack::SortPack<256, 5, true, false><<<count, 256, bytes>>>(descriptors);
                packed = true;
            }
        }
        if (!packed) {
            batch::Sort<><<<count, naive_topk::kThreads>>>(descriptors);
            if (cp) batch::PackLocal<<<count, naive_topk::kThreads>>>(descriptors);
        }
        if (cp) {
            packedBatches.push_back(descriptors);
            packedStarts.push_back(first);
        }
        first += count;
    }
#if CUDART_VERSION >= 12040
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)
    if (sm90OrderedTopK) {
        std::vector<batch::LocalTopKRow> topkRows(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto &r = compactRows[i];
            topkRows[i] = {r.live, r.scores, r.workspace, r.indices};
        }
        LaunchSm90OrderedTopK(topkRows.data(), (int)topkRows.size(), localCapacity);
        CheckLaunch();
        return true;
    }
#endif
    if (compactTopK) {
        std::vector<batch::LocalTopKBatch> batches((rows.size() + batch::kLocalTopKLimit - 1) /
                                                  batch::kLocalTopKLimit);
        for (int first = 0; first < (int)rows.size(); first += batch::kLocalTopKLimit) {
            const int count = std::min(batch::kLocalTopKLimit, (int)rows.size() - first);
            auto &descriptors = batches[first / batch::kLocalTopKLimit];
            descriptors.rank = contextRank; descriptors.ranks = contextRanks; descriptors.page = contextPageLen;
            for (int i = 0; i < count; ++i) {
                const auto &r = compactRows[first + i];
                descriptors.rows[i] = {r.live, r.scores, r.workspace, r.indices};
            }
            naive_indexer_wide_select::SelectWide<<<count, 1024>>>(descriptors);
            naive_indexer_sortpack::SortPack<256, 5, true, true><<<count, 256, localSortBytes>>>(descriptors);
        }
        // Exchange can alias any row's scores. Complete every selection/sort
        // before copying even the first chunk, including ragged final chunks.
        for (int first = 0; first < (int)rows.size(); first += batch::kLocalTopKLimit) {
            const int count = std::min(batch::kLocalTopKLimit, (int)rows.size() - first);
            batch::CopyPacked<<<count, naive_topk::kThreads>>>(batches[first / batch::kLocalTopKLimit],
                (unsigned *)exchange->cudaData, rows.size(), first);
        }
        CheckLaunch();
        return true;
    }
#endif
    // Scores may alias the exchange arena. Finish packing every row before
    // any copy can overwrite another row's score slice (CUDA 12.0 batches).
    if (cp) for (int b = 0; b < (int)packedBatches.size(); ++b) {
        const int first = packedStarts[b];
        const int count = (b + 1 < (int)packedStarts.size() ? packedStarts[b + 1] : (int)rows.size()) - first;
        batch::CopyPacked<<<count, naive_topk::kThreads>>>(packedBatches[b],
            (unsigned *)exchange->cudaData, rows.size(), first);
    }
    CheckLaunch();
    return true;
#else
    return false;
#endif
}

void FastllmCudaNaivePrepareVerifyIndexerScratch(int count, int capacity, bool fp8Query,
        FastllmNaiveDecodeScratch &scratch) {
#ifdef FASTLLM_NAIVE_BATCH_INDEXER
    using namespace fastllm;
#ifdef FASTLLM_NAIVE_DSA_MMA
    const bool mma = fp8Query && FastllmCudaFlashInferDataTypeSupported(BFLOAT16);
#else
    const bool mma = false;
#endif
    Output(scratch.indexQuery, mma ? BFLOAT16 : FLOAT32, {count, 16, 128});
    Output(scratch.indexScale, FLOAT32, {count, 16});
    Output(scratch.indexScores, INT32, {count, capacity});
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100) && CUDART_VERSION >= 12040
    const int arch = FastllmCudaRuntimeArch();
    if (fp8Query && capacity > naive_topk::kTopK && (arch == 100 || arch == 103))
        Output(scratch.indexTileMax, INT32, {count, FastllmNaiveIndexTileMaxStride(capacity)});
#endif
    Output(scratch.topk, INT32, {count, (int)(sizeof(naive_topk::Workspace) / sizeof(int))});
#endif
}

bool FastllmCudaNaiveBatchVerifyIndexer(const fastllm::Data &query,
        const fastllm::Data &weights,
        const std::vector<FastllmNaiveVerifyIndexerItem> &items, bool fp8Query,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &liveKeys,
        int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen) {
    return FastllmCudaNaiveBatchVerifyIndexer(query, weights, items, fp8Query, scratch, liveKeys,
        contextRank, contextRanks, exchange, contextPageLen, 0);
}

bool FastllmCudaNaiveBatchVerifyIndexer(const fastllm::Data &query,
        const fastllm::Data &weights,
        const std::vector<FastllmNaiveVerifyIndexerItem> &items, bool fp8Query,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &liveKeys,
        int contextRank, int contextRanks, fastllm::Data *exchange, int contextPageLen, int directWidth) {
#ifdef FASTLLM_NAIVE_BATCH_INDEXER
    using namespace fastllm;
    const int count = query.Count(0) / (16 * 128);
    if (items.empty() || query.dataType != BFLOAT16 || weights.dataType != BFLOAT16 ||
        query.dims.size() != 3 || query.dims.back() != 16 * 128 ||
        weights.Count(0) != (size_t)count * 16) return false;
    const bool sharded = contextPageLen > 0;
    if (sharded && (contextRanks <= 1 || contextRank < 0 || contextRank >= contextRanks ||
        contextPageLen % contextRanks || !exchange || !fp8Query)) return false;
    auto localLength = [&](int length) {
        if (!sharded) return length;
        const int page = contextPageLen / contextRanks;
        return length / contextPageLen * page +
            std::clamp(length % contextPageLen - contextRank * page, 0, page);
    };
    auto limit = [&](const FastllmNaiveVerifyIndexerItem &item) {
        return item.capacity > 0 ? item.capacity : sharded ? item.past + item.rows : item.key->dims[1];
    };
    int capacity = 0;
    const bool dynamic = items.front().capacity > 0;
#if (defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) || defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM100)) && CUDART_VERSION >= 12040
    const int verifyArch = FastllmCudaRuntimeArch();
    // Only owning Hopper eager buffers can be resized to the active row lengths.
    // Captured graphs and caller-provided scratch retain their fixed row stride,
    // while still supporting SM90 long-context scoring/TopK up to kMaxLongKeys.
    const bool sm90Local = !sharded && contextRanks == 1 && verifyArch == 90;
    const bool packedScores = !dynamic && sm90Local && !scratch.indexScores.isFake;
    const bool blackwellLong = !sharded && contextRanks == 1 && (verifyArch == 100 || verifyArch == 103);
    const int verifyMaxKeys = (sm90Local || blackwellLong) ? kMaxLongKeys : naive_topk::kMaxKeys;
#else
    constexpr bool packedScores = false;
    const int verifyMaxKeys = naive_topk::kMaxKeys;
#endif
    std::vector<int> itemCap(items.size());
    std::vector<int> itemScoreStride(packedScores ? items.size() : 0);
    std::vector<size_t> itemScoreBase(packedScores ? items.size() : 0);
    int64_t totalScoreElems = 0;
    for (size_t g = 0; g < items.size(); ++g) {
        const auto &item = items[g];
        if (!item.key || !item.indices || item.offset < 0 || item.rows < 1 ||
            item.offset + item.rows > count || item.past < 0 || item.key->dims.size() != 3 ||
            (dynamic != (item.capacity > 0)) ||
            (!dynamic && localLength(item.past + item.rows) > item.key->dims[1]) ||
            (dynamic && (item.key->expansionDims.size() != 3 ||
                localLength(item.capacity) > item.key->expansionDims[1])) ||
            !FastllmNaiveKVType(item.key->dataType) || item.key->dims[2] <
                (sharded && item.key->kvCacheFp8Indexer ? FastllmNaiveIndexerBytes / item.key->unitSize : 128) ||
            (!sharded && item.key->dims[1] <= 0)) return false;
        const int cap = packedScores ? std::max(1, item.past + item.rows) : limit(item);
        if (cap > verifyMaxKeys) return false;
        itemCap[g] = cap;
        if (packedScores) {
            const int alignedStride = (cap + 15) & ~15;
            itemScoreStride[g] = alignedStride;
            itemScoreBase[g] = (size_t)totalScoreElems;
            totalScoreElems += (int64_t)item.rows * alignedStride;
            if (totalScoreElems > INT_MAX) return false;
        }
        capacity = std::max(capacity, cap);
    }
    if (dynamic && (liveKeys.dataType != INT32 || liveKeys.Count(0) != count || !liveKeys.cudaData)) return false;
    if (!dynamic) Output(liveKeys, INT32, {count});
    for (size_t first = 0; !dynamic && first < items.size(); first += 32) {
        const int size = std::min<size_t>(32, items.size() - first);
        VerifyLengthBatch lengths{};
        for (int i = 0; i < size; ++i) {
            lengths.offset[i] = items[first + i].offset;
            lengths.rows[i] = items[first + i].rows;
            lengths.past[i] = items[first + i].past;
        }
        VerifyIndexerLengths<<<size, 32>>>(lengths, (int *)liveKeys.cudaData);
    }
    const int scoreStride = !dynamic ? std::min(verifyMaxKeys, (capacity + 15) & ~15) : capacity;
    if (packedScores) {
#ifdef FASTLLM_NAIVE_DSA_MMA
        const bool mma = fp8Query && FastllmCudaFlashInferDataTypeSupported(BFLOAT16);
#else
        const bool mma = false;
#endif
        Output(scratch.indexQuery, mma ? BFLOAT16 : FLOAT32, {count, 16, 128});
        Output(scratch.indexScale, FLOAT32, {count, 16});
        const int allocScoreElems = (int)std::min<int64_t>(INT_MAX, (totalScoreElems + 65535) & ~65535LL);
        Output(scratch.indexScores, INT32, {allocScoreElems});
        Output(scratch.topk, INT32, {count, (int)(sizeof(naive_topk::Workspace) / sizeof(int))});
    } else {
        FastllmCudaNaivePrepareVerifyIndexerScratch(count, scoreStride, fp8Query, scratch);
    }
#if defined(FASTLLM_NAIVE_DSA_MMA) && defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && CUDART_VERSION >= 12040
    // Build scoring and selection descriptors directly in uniform verification batches,
    // including mixed short+long batches where short requests (<= kTopK) are omitted from items,
    // and ultra-long eager contexts up to verifyMaxKeys (1M+ tokens).
    if (contextRanks == 1 && contextRank == 0 && !sharded && !directWidth && fp8Query &&
        capacity > naive_topk::kTopK && capacity <= verifyMaxKeys &&
        FastllmCudaRuntimeArch() == 90 && FastllmCudaFlashInferDataTypeSupported(BFLOAT16) &&
        liveKeys.dataType == INT32 && liveKeys.cudaData &&
        BulkKernelSupported(naive_indexer_ordered_topk::OrderedTopK<true>, naive_indexer_ordered_topk::SharedBytes, 90)) {
        const int qPerGroup = items.front().rows;
        bool directWgmma = (qPerGroup == 8 || qPerGroup == 6 || qPerGroup == 4) &&
            items.front().key->dataType == FP8_E4M3 &&
            (int)items.size() * qPerGroup <= count;
        const bool firstScaled = items.front().key->kvCacheFp8Indexer;
        if (directWgmma) {
            int prevEnd = 0;
            for (const auto &item : items) {
                if (item.offset < prevEnd || item.rows != qPerGroup || item.key->dataType != FP8_E4M3 ||
                    item.key->kvCacheFp8Indexer != firstScaled ||
                    item.key->dims[2] % 16 != 0 ||
                    (uintptr_t)FastllmNaiveKV(*item.key).base % 16 != 0) {
                    directWgmma = false;
                    break;
                }
                prevEnd = item.offset + item.rows;
            }
        }
        if (directWgmma) {
            namespace batch = naive_indexer_batch;
            const int groupCount = (int)items.size();
            const int activeRows = groupCount * qPerGroup;
            auto *const qScratch = (BF16 *)scratch.indexQuery.cudaData;
            auto *const sScratch = (float *)scratch.indexScale.cudaData;
            auto *const scScratch = (unsigned *)scratch.indexScores.cudaData;
            auto *const wsScratch = (naive_topk::Workspace *)scratch.topk.cudaData;
            const auto *const livePtr = (const int *)liveKeys.cudaData;
            std::vector<naive_indexer::WgmmaGroup> wgmmaGroups(groupCount);
            std::vector<batch::LocalTopKRow> topkRows;
            topkRows.reserve(activeRows);
            batch::Batch qDesc{};
            int qCnt = 0;
            for (int g = 0; g < groupCount; ++g) {
                const auto &item = items[g];
                const FastllmNaiveKV kv(*item.key);
                const int stride = item.key->dims[2];
                auto &wg = wgmmaGroups[g];
                wg.key = kv;
                wg.cache = item.cache;
                wg.stride = stride;
                Output(*item.indices, INT32, {item.rows, naive_topk::kTopK});
                int *const idxBase = (int *)item.indices->cudaData;
                for (int r = 0; r < qPerGroup; ++r) {
                    const int off = item.offset + r;
                    BF16 *const qPtr = qScratch + (size_t)off * 2048;
                    float *const scPtr = sScratch + (size_t)off * 16;
                    unsigned *const scoresPtr = packedScores
                        ? (scScratch + itemScoreBase[g] + (size_t)r * itemScoreStride[g])
                        : (scScratch + (size_t)off * scoreStride);
                    naive_topk::Workspace *const wsPtr = wsScratch + off;
                    int *const idxPtr = idxBase + (size_t)r * naive_topk::kTopK;
                    wg.query[r] = qPtr;
                    wg.scale[r] = scPtr;
                    wg.scores[r] = scoresPtr;
                    wg.live[r] = livePtr + off;
                    wg.sequence[r] = off;
                    topkRows.push_back({livePtr + off, scoresPtr, wsPtr, idxPtr});
                    qDesc.rows[qCnt++] = {kv, livePtr + off, qPtr, scPtr, scoresPtr, wsPtr, idxPtr, off, stride, item.cache};
                    if (qCnt == batch::BatchLimit) {
                        batch::Quantize<<<dim3(16, qCnt), 128>>>((const BF16 *)query.cudaData, qDesc);
                        qCnt = 0;
                    }
                }
            }
            if (qCnt > 0) batch::Quantize<<<dim3(16, qCnt), 128>>>((const BF16 *)query.cudaData, qDesc);
            const int tiles = (capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys;
            if (naive_indexer::LaunchWgmmaScores(
                    wgmmaGroups.data(), groupCount, qPerGroup, tiles, (const BF16 *)weights.cudaData)) {
                LaunchSm90OrderedTopK(topkRows.data(), activeRows, capacity);
                CheckLaunch();
                return true;
            }
        }
    }
#endif
    const int words = sizeof(naive_topk::Workspace) / sizeof(int);
    const int tmStride = FastllmNaiveIndexTileMaxStride(scoreStride);
    const bool hasTileMax = !packedScores && tmStride > 0 && scratch.indexTileMax.cudaData &&
        scratch.indexTileMax.dataType == INT32 &&
        scratch.indexTileMax.Count(0) >= (size_t)count * tmStride;
    std::vector<FastllmNaiveDecodeScratch> views(count);
    std::vector<Data> indices(count);
    std::vector<FastllmNaiveIndexerRow> rows;
    rows.reserve(count);
    for (size_t g = 0; g < items.size(); ++g) {
        const auto &item = items[g];
        Output(*item.indices, INT32, {item.rows, naive_topk::kTopK});
        for (int row = 0; row < item.rows; ++row) {
            const int offset = item.offset + row;
            auto &v = views[offset];
            auto view = [](Data &dst, Data &src, size_t offset, std::vector<int> shape) {
                dst.Resize(shape); dst.FakeFrom(src, offset * src.unitSize);
            };
            view(v.indexQuery, scratch.indexQuery, (size_t)offset * 2048, {16, 128});
            view(v.indexScale, scratch.indexScale, (size_t)offset * 16, {16});
            const size_t scoreOff = packedScores
                ? (itemScoreBase[g] + (size_t)row * itemScoreStride[g])
                : ((size_t)offset * scoreStride);
            view(v.indexScores, scratch.indexScores, scoreOff, {itemCap[g]});
            if (hasTileMax) view(v.indexTileMax, scratch.indexTileMax, (size_t)offset * tmStride, {tmStride});
            view(v.topk, scratch.topk, (size_t)offset * words, {words});
            view(indices[offset], *item.indices, (size_t)row * naive_topk::kTopK, {1, naive_topk::kTopK});
            rows.push_back({item.key, &v, &indices[offset], offset, itemCap[g], item.cache});
        }
    }
    return FastllmCudaNaiveBatchDecodeIndexer(query, weights, liveKeys, rows, fp8Query,
        contextRank, contextRanks, exchange, contextPageLen, directWidth);
#else
    return false;
#endif
}

void FastllmCudaNaiveMergeVerifyIndexer(
        const std::vector<FastllmNaiveVerifyIndexerItem> &items,
        FastllmNaiveDecodeScratch &scratch, const fastllm::Data &liveKeys,
        const fastllm::Data &exchange, int contextRanks, int contextPageLen) {
    FastllmCudaNaiveMergeVerifyIndexer(items, scratch, liveKeys, exchange, contextRanks, contextPageLen, 0);
}

void FastllmCudaNaiveMergeVerifyIndexer(
        const std::vector<FastllmNaiveVerifyIndexerItem> &items,
        FastllmNaiveDecodeScratch &scratch, const fastllm::Data &liveKeys,
        const fastllm::Data &exchange, int contextRanks, int contextPageLen, int directWidth) {
#ifdef FASTLLM_NAIVE_BATCH_INDEXER
    using namespace fastllm;
    const int count = liveKeys.Count(0), words = sizeof(naive_topk::Workspace) / sizeof(int);
    std::vector<FastllmNaiveDecodeScratch> views(count);
    std::vector<Data> indices(count);
    std::vector<FastllmNaiveIndexerRow> rows;
    for (const auto &item : items) for (int row = 0; row < item.rows; ++row) {
        const int offset = item.offset + row;
        auto &workspace = views[offset].topk;
        workspace.Resize({words}); workspace.FakeFrom(scratch.topk, size_t(offset) * words * sizeof(int));
        indices[offset].Resize({1, naive_topk::kTopK});
        indices[offset].FakeFrom(*item.indices, size_t(row) * naive_topk::kTopK * sizeof(int));
        rows.push_back({item.key, &views[offset], &indices[offset], offset, item.capacity, item.cache});
    }
    FastllmCudaNaiveMergeDecodeIndexer(liveKeys, rows, exchange, contextRanks, contextPageLen, directWidth);
#endif
}

static bool NaiveIndexerContextSupported(const std::vector<int> &devices, int arch) {
#ifdef FASTLLM_NAIVE_DSA_MMA
    struct Capabilities { bool supported, sm120, sm90, sm103; };
    static thread_local std::map<std::vector<int>, Capabilities> groups;
    auto it = groups.find(devices);
    if (it == groups.end()) {
        Capabilities caps{devices.size() > 1, devices.size() == 8, devices.size() > 1, devices.size() > 1};
        for (int device : devices) {
            int major = 0, minor = 0;
            caps.supported = caps.supported && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                device) == cudaSuccess && major >= 8;
            caps.sm90 = caps.sm90 && major == 9 && cudaDeviceGetAttribute(&minor,
                cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 0;
            caps.sm103 = caps.sm103 && major == 10 && cudaDeviceGetAttribute(&minor,
                cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 3;
            caps.sm120 = caps.sm120 && major == 12 && cudaDeviceGetAttribute(&minor,
                cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 0;
        }
        it = groups.emplace(devices, caps).first;
    }
    if (arch == 90) return it->second.sm90;
    if (arch == 103) return it->second.sm103;
    return arch == 120 ? it->second.sm120 : it->second.supported;
#else
    return false;
#endif
}

bool FastllmCudaNaiveIndexerContextSupported(const std::vector<int> &devices, bool requireSm120) {
    return NaiveIndexerContextSupported(devices, requireSm120 ? 120 : 0);
}

bool FastllmCudaNaiveHopperGroup(const std::vector<int> &devices) {
    return NaiveIndexerContextSupported(devices, 90);
}

bool FastllmCudaNaiveBatchedDraftHeadGroup(const std::vector<int> &devices) {
    return NaiveIndexerContextSupported(devices, 90) || NaiveIndexerContextSupported(devices, 103);
}

void FastllmCudaNaiveMergeDecodeIndexer(const fastllm::Data &liveKeys,
        const std::vector<FastllmNaiveIndexerRow> &rows,
        const fastllm::Data &exchange, int contextRanks, int contextPageLen) {
    FastllmCudaNaiveMergeDecodeIndexer(liveKeys, rows, exchange, contextRanks, contextPageLen, 0);
}

void FastllmCudaNaiveMergeDecodeIndexer(const fastllm::Data &liveKeys,
        const std::vector<FastllmNaiveIndexerRow> &rows,
        const fastllm::Data &exchange, int contextRanks, int contextPageLen, int directWidth) {
#if defined(FASTLLM_NAIVE_DSA_MMA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    namespace batch = naive_indexer_batch;
    // Merge uses only live lengths and output pointers. Compact those fields
    // so arbitrary verification widths do not strand a small generic tail.
    if (contextPageLen && (contextRanks == 4 || contextRanks == 8) &&
        (rows.size() >= 64 || (directWidth && rows.size() >= 16))) {
        namespace merge = merge_chunk_screen;
        const size_t bytes = (contextRanks + contextRanks / 2) * naive_topk::kTopK * sizeof(unsigned long long);
        auto kernel = contextRanks == 8 ? merge::MergeChunked<1024, 4, merge::CompactBatch, 8>
                                        : merge::MergeChunked<1024, 4, merge::CompactBatch>;
        if (BulkKernelSupported(kernel, bytes, 90)) {
            for (int first = 0; first < (int)rows.size(); first += merge::CompactLimit) {
                const int count = std::min(merge::CompactLimit, (int)rows.size() - first);
                merge::CompactBatch descriptors{};
                descriptors.merged = (const unsigned *)exchange.cudaData;
                descriptors.total = rows.size(); descriptors.first = first; descriptors.page = contextPageLen;
                descriptors.ranks = contextRanks;
                for (int i = 0; i < count; ++i) {
                    const auto &source = rows[first + i];
                    descriptors.rows[i] = {(const int *)liveKeys.cudaData + source.sequence,
                                           (int *)source.indices->cudaData};
                }
                kernel<<<count, 1024, bytes>>>(descriptors, directWidth ? directWidth : naive_topk::kTopK);
            }
            CheckLaunch();
            return;
        }
    }
    for (int first = 0; first < (int)rows.size(); first += batch::BatchLimit) {
        int count = std::min(batch::BatchLimit, (int)rows.size() - first);
        batch::Batch descriptors{};
        for (int i = 0; i < count; ++i) {
            const auto &source = rows[first + i];
            auto &r = descriptors.rows[i];
            r.live = (const int *)liveKeys.cudaData + source.sequence;
            r.workspace = (naive_topk::Workspace *)source.scratch->topk.cudaData;
            r.indices = (int *)source.indices->cudaData;
            r.cpRanks = contextRanks;
            r.contextPageLen = contextPageLen;
            r.merged = (const unsigned *)exchange.cudaData;
            r.mergedRows = rows.size(); r.mergedRow = first + i;
        }
        if (contextPageLen) {
            const int width = directWidth ? directWidth : naive_topk::kTopK;
            constexpr size_t mergeSharedBytes = 6 * naive_topk::kTopK * sizeof(unsigned long long);
            bool merged = false;
            if (directWidth && (contextRanks == 2 || contextRanks == 4 || contextRanks == 8)) {
                auto kernel = contextRanks == 2 ? batch::MergeContextPairs<2> :
                              contextRanks == 4 ? batch::MergeContextPairs<4> : batch::MergeContextPairs<8>;
                const int blocks = (contextRanks * width * contextRanks + 255) / 256;
                kernel<<<dim3(blocks, count), 256>>>(descriptors, width, nullptr);
                merged = true;
            } else if (contextRanks == 4 && count >= 64) {
                // Locate one interval per thread, then merge four adjacent
                // keys in the same score/position order. Larger descriptor
                // batches benefit from more independently active warps.
                auto kernel = count >= 128
                    ? merge_chunk_screen::MergeChunked<1024, 4>
                    : merge_chunk_screen::MergeChunked<512, 4>;
                if (BulkKernelSupported(kernel, mergeSharedBytes, 90)) {
                    kernel<<<count, count >= 128 ? 1024 : 512, mergeSharedBytes>>>(descriptors, naive_topk::kTopK);
                    merged = true;
                } else if (BulkKernelSupported(merge_screen::MergeFour<512, true>, mergeSharedBytes, 90)) {
                    merge_screen::MergeFour<512, true><<<count, 512, mergeSharedBytes>>>(descriptors);
                    merged = true;
                }
            }
            if (!merged) {
                batch::ClearContextIndices<<<count, 256>>>(descriptors);
                batch::MergeContextCandidates<<<dim3((contextRanks * width + 255) / 256, count), 256>>>(descriptors, width);
            }
        } else {
            batch::Select<true><<<count, naive_topk::kThreads>>>(descriptors);
            batch::Sort<true><<<count, naive_topk::kThreads>>>(descriptors);
        }
    }
    CheckLaunch();
#endif
}

namespace {
template <class Kernel> bool BulkKernelSupported(Kernel kernel, size_t shared, int minArch) {
    // Set attributes before capture and cache both success and unsupported images.
    static thread_local std::map<std::pair<int, const void *>, bool> cache;
    auto key = std::make_pair(FastllmCudaGetDevice(), (const void *)kernel);
    auto found = cache.find(key);
    if (found == cache.end()) {
        cudaFuncAttributes attr{};
        bool ok = FastllmCudaRuntimeArch() >= minArch &&
            cudaFuncGetAttributes(&attr, kernel) == cudaSuccess && attr.ptxVersion >= minArch &&
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) == cudaSuccess;
        if (!ok) cudaGetLastError();
        found = cache.emplace(key, ok).first;
    }
    return found->second;
}

// Overlap the next packed FP8 tile load with current BF16 MMA. The kernel
// retains the original QK/PV reduction order and global softmax tree.
bool PrefetchDSAAttention(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads,
        fastllm::Data &output, bool allowOnlineFlash = false) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace bulk = pipeline_bulk;
    // Each 16-head CTA stays inside one KV group. Count independent groups
    // across rows and KV heads to decide when sharing their loads pays off.
    if ((heads / kvHeads) % 16 == 0 && rows.size() * kvHeads >= 64) {
        auto launch = [&](auto kernel, int threads, size_t shared) {
            if (!BulkKernelSupported(kernel, shared, 90)) return false;
            // End full descriptor batches on a resident-wave boundary. A
            // parameter-sized tail in every launch wastes SMs even when the
            // complete query batch has enough independent work to fill them.
            int batchLimit = bulk::MaxBatchLimit;
            if (rows.size() > bulk::MaxBatchLimit) {
                static thread_local std::map<std::pair<int, const void *>, int> batchLimits;
                const int device = FastllmCudaGetDevice();
                const auto key = std::make_pair(device, (const void *)kernel);
                auto it = batchLimits.find(key);
                if (it == batchLimits.end()) {
                    int sms = 0, resident = 0;
                    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,
                            kernel, threads, shared) == cudaSuccess && sms > 0 && resident > 0) {
                        const int wave = sms * resident;
                        if (wave <= batchLimit) batchLimit = batchLimit / wave * wave;
                    } else {
                        cudaGetLastError(); // Retain the descriptor-sized fallback.
                    }
                    it = batchLimits.emplace(key, batchLimit).first;
                }
                batchLimit = it->second;
            }
            for (int first = 0; first < (int)rows.size();) {
                const int remaining = rows.size() - first;
                // Keep a fitting final batch intact, including a partial wave.
                const int count = remaining <= bulk::MaxBatchLimit ? remaining : batchLimit;
                bulk::BatchT<bulk::MaxBatchLimit> descriptors{};
                std::copy_n(rows.begin() + first, count, descriptors.rows);
                kernel<<<dim3(heads / 16, count), threads, shared>>>(
                    (const BF16 *)query.cudaData + (size_t)first * heads * 192, descriptors, bias,
                    (BF16 *)output.cudaData + (size_t)first * heads * 128, heads, kvHeads);
                first += count;
            }
            return true;
        };
        if ((allowOnlineFlash || rows.size() > 128) && launch(bulk::DecodeFlashFP8<bulk::MaxBatchLimit>, 128,
                                        sizeof(bulk::FlashFP8Storage))) return true;
        if (launch(bulk::DecodeCompactFP8<2048, bulk::MaxBatchLimit>, 256,
                   sizeof(bulk::CompactFP8Storage<2048>))) return true;
        if (launch(bulk::Decode<2048, false, true, true, true, true, true, bulk::MaxBatchLimit, true>,
                   512, sizeof(bulk::Storage<2048, true, 16>))) return true;
    }
    // A larger descriptor only helps here when it removes the second
    // launch. Keep the original specialization for small and larger batches.
    if (rows.size() > bulk::BatchLimit && rows.size() <= bulk::MaxBatchLimit) {
        auto expanded = bulk::Decode<2048, false, true, true, true, true, true,
            bulk::MaxBatchLimit>;
        constexpr size_t shared = sizeof(bulk::Storage<2048, true>);
        if (BulkKernelSupported(expanded, shared, 90)) {
            bulk::BatchT<bulk::MaxBatchLimit> descriptors{};
            std::copy(rows.begin(), rows.end(), descriptors.rows);
            expanded<<<dim3(heads / 8, rows.size()), 256, shared>>>(
                (const BF16 *)query.cudaData, descriptors, bias,
                (BF16 *)output.cudaData, heads, kvHeads);
            return true;
        }
    }
    const bool adjacentHeads = rows.size() >= 128;
    auto kernel = adjacentHeads
        ? bulk::Decode<2048, false, true, true, true, true, true>
        : bulk::Decode<2048, false, true, true, true, true, false>;
    constexpr size_t shared = sizeof(bulk::Storage<2048, true>);
    if (!BulkKernelSupported(kernel, shared, 90)) return false;
    for (int first = 0; first < (int)rows.size(); first += bulk::BatchLimit) {
        const int count = std::min(bulk::BatchLimit, (int)rows.size() - first);
        bulk::Batch batch{};
        std::copy_n(rows.begin() + first, count, batch.rows);
        const dim3 grid = adjacentHeads ? dim3(heads / 8, count) : dim3(count, heads / 8);
        kernel<<<grid, 256, shared>>>(
            (const BF16 *)query.cudaData + (size_t)first * heads * 192, batch, bias,
            (BF16 *)output.cudaData + (size_t)first * heads * 128, heads, kvHeads);
    }
    return true;
#else
    return false;
#endif
}

#if CUDART_VERSION >= 12010
bool CompactAttentionSupported(const std::vector<FastllmNaiveDSARow> &rows) {
    const auto &first = rows.front();
    for (const auto &row : rows) {
        if (!row.cache || !row.liveKeys || bool(row.indices) != bool(first.indices) ||
            row.capacity != first.capacity || row.keyStride != first.keyStride ||
            row.selectedCount != first.selectedCount || row.pageLen != first.pageLen ||
            row.poolTokens != first.poolTokens || row.fp8 != first.fp8 || row.verifyOffset != first.verifyOffset ||
            (!row.pageLen && (row.keyPages || row.valuePages))) return false;
    }
    return true;
}
#endif

bool VerifySwaQueryReuse(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, fastllm::Data &output,
        FastllmMxfp8Activation target, FastllmMxfp8Activation *produced) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace swa = naive_prefill_mma;
    if (rows.empty() || rows.front().verifyOffset < 0) return false;
    const bool fp8 = rows.front().fp8;
    auto kernel = fp8 ? swa::SwaVerifyQueries<4, true> : swa::SwaVerifyQueries<4, false>;
    size_t shared = std::max(sizeof(swa::SwaQueryStorage<4>),
        fp8 ? sizeof(naive_attention_bulk::Storage<128, true>) : sizeof(naive_attention_bulk::Storage<128>));
    bool supported = false, pack = false;
    int maxQueries = 4;
#if CUDART_VERSION >= 12080
    if (fp8) {
        const int arch = FastllmCudaRuntimeArch();
        if (arch == 90 || arch == 100 || arch == 103) {
            pack = target.Matches(rows.size(), heads * 128);
            auto specialized = pack ? swa::SwaVerifyQueries<4, true, true, true> : swa::SwaVerifyQueries<4, true, true>;
            const size_t bytes = sizeof(swa::SwaFP8VerifyStorage<4>);
            if (BulkKernelSupported(specialized, bytes, 90)) {
                kernel = specialized;
                shared = bytes;
                supported = true;
            }
            // Wide (5..8) queries reuse the ring reads and halve the number of thread
            // blocks vs splitting into 4+k. Keep four-query tiles when the wider grid lacks parallelism.
            int reqWidth = 0;
            if (!rows.empty() && rows[0].fp8 && rows[0].verifyOffset == 0) {
                reqWidth = 1;
                while (reqWidth < 8 && size_t(reqWidth) < rows.size() &&
                       rows[reqWidth].fp8 && rows[reqWidth].verifyOffset == reqWidth) ++reqWidth;
            }
            const bool wideEligible = reqWidth >= 5 && reqWidth <= 8 && rows.size() % size_t(reqWidth) == 0;
            const size_t wideBlocks = wideEligible
                ? std::min(rows.size() / size_t(reqWidth), size_t(swa::SwaVerifyLimit)) * (heads / 8)
                : 0;
            bool wideRows = wideEligible && wideBlocks >= size_t(arch == 90 ? 64 : 128);
            for (size_t i = 0; wideRows && i < rows.size(); ++i)
                wideRows = rows[i].fp8 && rows[i].verifyOffset == int(i % size_t(reqWidth));
            if (wideRows) {
                auto wide = pack ? swa::SwaVerifyQueries<8, true, true, true> : swa::SwaVerifyQueries<8, true, true>;
                constexpr auto wideBytes = sizeof(swa::SwaFP8VerifyStorage<8>);
                if (BulkKernelSupported(wide, wideBytes, 90)) {
                    kernel = wide;
                    shared = wideBytes;
                    maxQueries = 8;
                    supported = true;
                }
            }
        }
    }
#endif
    if (!fp8 && target.swizzledRowOffset >= 0 && target.Matches(rows.size(), heads * 128)) {
        auto specialized = swa::SwaVerifyQueries<4, false, false, true>;
        if (BulkKernelSupported(specialized, shared, 120)) {
            kernel = specialized;
            pack = supported = true;
        }
    }
    if (!supported && !BulkKernelSupported(kernel, shared, 80)) return false;
    std::vector<swa::SwaVerifyGroup> groups;
    groups.reserve(rows.size());
    bool reused = false;
    for (int first = 0; first < (int)rows.size();) {
        const auto &base = rows[first];
        if (base.fp8 != fp8 || base.verifyOffset < 0) return false;
        int count = 1;
        while (count < maxQueries && first + count < (int)rows.size()) {
            const auto &next = rows[first + count];
            if (next.key != base.key || next.value != base.value || next.cache != base.cache ||
                next.fp8 != base.fp8 || next.verifyOffset != base.verifyOffset + count ||
                next.keyStride != base.keyStride ||
                (base.liveKeys ? next.liveKeys != base.liveKeys + count :
                                next.liveKeys || next.length != base.length + count)) break;
            ++count;
        }
        groups.push_back({base, first, count});
        reused = reused || count > 1;
        first += count;
    }
    if (!reused) return false;
    for (int first = 0; first < (int)groups.size(); first += swa::SwaVerifyLimit) {
        const int count = std::min(swa::SwaVerifyLimit, (int)groups.size() - first);
        swa::SwaVerifyBatch descriptors{};
        std::copy_n(groups.begin() + first, count, descriptors.groups);
        kernel<<<dim3(count, heads / 8), maxQueries * 64, shared>>>(
            (const BF16 *)query.cudaData, descriptors, bias, (BF16 *)output.cudaData, heads, kvHeads, target);
    }
    if (pack && supported) *produced = target;
    return true;
#else
    return false;
#endif
}

bool CompactFp8SwaSmall(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, fastllm::Data &output,
        FastllmMxfp8Activation target) {
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace swa = naive_prefill_mma;
    if (rows.empty() || rows.size() > 32 || target.values || FastllmCudaRuntimeArch() != 90 ||
        (heads / kvHeads) % 8 != 0) return false;
    for (const auto &r : rows) {
        if (!r.fp8 || !r.key || !r.value || ((uintptr_t(r.key) | uintptr_t(r.value)) & 15) != 0)
            return false;
    }
    if (rows.size() > 10 && rows.front().verifyOffset >= 0) {
        constexpr size_t shared2 = sizeof(swa::SwaCompactFP8Storage<2>);
        if (BulkKernelSupported(swa::SwaCompactFP8Pair, shared2, 90)) {
            std::vector<swa::SwaVerifyGroup> groups;
            groups.reserve((rows.size() + 1) / 2);
            bool hasPair = false;
            for (int first = 0; first < (int)rows.size();) {
                const auto &base = rows[first];
                int count = 1;
                if (first + 1 < (int)rows.size() && base.verifyOffset >= 0) {
                    const auto &next = rows[first + 1];
                    if (next.key == base.key && next.value == base.value && next.cache == base.cache &&
                        next.fp8 == base.fp8 && next.verifyOffset == base.verifyOffset + 1 &&
                        next.keyStride == base.keyStride &&
                        (base.liveKeys ? next.liveKeys == base.liveKeys + 1 :
                                         !next.liveKeys && next.length == base.length + 1)) {
                        count = 2;
                        hasPair = true;
                    }
                }
                groups.push_back({base, first, count});
                first += count;
            }
            if (hasPair) {
                swa::SwaVerifyBatch descriptors{};
                std::copy(groups.begin(), groups.end(), descriptors.groups);
                swa::SwaCompactFP8Pair<<<dim3(groups.size(), heads / 8), 256, shared2>>>(
                    (const BF16 *)query.cudaData, descriptors, bias, (BF16 *)output.cudaData, heads, kvHeads);
                return true;
            }
        }
    }
    constexpr size_t shared1 = sizeof(swa::SwaCompactFP8Storage<1>);
    if (rows.size() > FastllmNaiveDSABatchLimit || !BulkKernelSupported(swa::SwaCompactFP8Single, shared1, 90))
        return false;
    FastllmNaiveDSABatch descriptors{};
    std::copy(rows.begin(), rows.end(), descriptors.rows);
    swa::SwaCompactFP8Single<<<dim3(rows.size(), heads / 8), 256, shared1>>>(
        (const BF16 *)query.cudaData, descriptors, bias, (BF16 *)output.cudaData, heads, kvHeads);
    return true;
#else
    return false;
#endif
}

// FP4 uses the same BF16 MMA and global softmax as the FP8 fused path.
// Dequantize only the current shared-memory tile; retain FP4 in the KV pool.
template<int KVHeads>
bool PrefetchFP4DSAAttention(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, fastllm::Data &output) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace bulk = pipeline_bulk;
    constexpr int Limit = bulk::FP4BatchLimit;
    constexpr size_t shared16 = sizeof(bulk::Storage<2048, true, 16, true>);
    constexpr size_t shared8 = sizeof(bulk::Storage<2048, true, 8, true>);
    auto kernel16 = bulk::Decode<2048, false, false, true, true, true, true, Limit, true, KVHeads>;
    auto kernel8 = bulk::Decode<2048, false, false, true, true, true, true, Limit, false, KVHeads>;
    const bool share16 = heads / KVHeads == 16 && BulkKernelSupported(kernel16, shared16, 90);
    if (!share16 && !BulkKernelSupported(kernel8, shared8, 90)) return false;
    auto kernel = share16 ? kernel16 : kernel8;
    const int blockHeads = share16 ? 16 : 8;
    for (int first = 0; first < (int)rows.size(); first += Limit) {
        const int count = std::min(Limit, (int)rows.size() - first);
        bulk::BatchT<Limit, bulk::FP4Row> descriptors{};
        std::copy_n(rows.begin() + first, count, descriptors.rows);
        kernel<<<dim3(heads / blockHeads, count), blockHeads * 32, share16 ? shared16 : shared8>>>(
            (const BF16 *)query.cudaData + (size_t)first * heads * 192, descriptors, bias,
            (BF16 *)output.cudaData + (size_t)first * heads * 128, heads, KVHeads);
    }
    return true;
#else
    return false;
#endif
}

// Small batches keep the scalar reference's rounding while sharing KV across
// complete GQA groups. Other layouts retain the existing attention paths.
bool SmallDSAAttention(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output) {
    namespace small = naive_attention_small;
    using namespace fastllm;
    if (!BulkKernelSupported(small::Scores<16>, sizeof(small::SparseScoreStorage<16>), 90) ||
        !BulkKernelSupported(small::Values, sizeof(small::ValueStorage), 90)) return false;
    const int count = rows.size();
    FastllmNaiveDSABatch batch{};
    std::copy(rows.begin(), rows.end(), batch.rows);
    Output(output, BFLOAT16, {1, count, heads * 128});
    Output(scratch.attentionScores, FLOAT32, {count, heads, 2048});
    Output(scratch.attentionPartial, FLOAT32, {count, heads, 32, 128});
    auto *scores = (float *)scratch.attentionScores.cudaData;
    auto *parts = (float *)scratch.attentionPartial.cudaData;
    const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    small::Scores<16><<<dim3(heads / 16, 16, count), 512, sizeof(small::SparseScoreStorage<16>)>>>(
        (const BF16 *)query.cudaData, batch, scores, heads, kvHeads, 2048);
    naive_dsa_decode::Softmax<<<count * heads, 256>>>(scores, bias, batch, heads, 2048);
    small::Values<<<dim3(heads / 16, 32, count), 256, sizeof(small::ValueStorage)>>>(
        scores, batch, parts, heads, kvHeads);
    small::MergeValues<<<dim3(heads, count), 128>>>(parts, batch, (BF16 *)output.cudaData, heads);
    return true;
}

// Only pair queries whose KV bindings stay shared on every graph replay.
template<int Max>
bool DensePairAttention(const fastllm::Data &query, const float *sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, fastllm::Data &output) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace bulk = naive_attention_bulk;
    if (rows.size() % 2 || FastllmCudaRuntimeArch() != 120) return false;
    // Leave small grids to the per-row kernel so they can fill the device.
    if (rows.size() / 2 * (heads / 8) < size_t(2 * DeviceSMCount())) return false;
    for (size_t i = 0; i < rows.size(); i += 2) {
        const auto &a = rows[i], &b = rows[i + 1];
        if (!a.fp8 || !b.fp8 || a.keyStride != b.keyStride || a.pageLen != b.pageLen ||
            a.cache != b.cache || a.keyPages != b.keyPages || a.valuePages != b.valuePages ||
            (!a.cache && (a.key != b.key || a.value != b.value))) return false;
    }
    constexpr size_t shared = sizeof(bulk::DensePairStorage<Max>);
    auto kernel = bulk::DensePair<Max>;
    if (!BulkKernelSupported(kernel, shared, 80)) return false;
    constexpr int limit = bulk::BatchLimit / 2 * 2;
    for (int first = 0; first < int(rows.size()); first += limit) {
        int n = std::min(limit, int(rows.size()) - first);
        bulk::Batch batch{};
        std::copy_n(rows.begin() + first, n, batch.rows);
        kernel<<<dim3(n / 2, heads / 8), 256, shared>>>(
            static_cast<const BF16 *>(query.cudaData) + size_t(first) * heads * 192, batch, sink,
            static_cast<BF16 *>(output.cudaData) + size_t(first) * heads * 128, heads, kvHeads);
    }
    return true;
#else
    return false;
#endif
}

template <int Max, bool Ring>
bool BulkAttention(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, fastllm::Data &output) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace bulk = naive_attention_bulk;
    const bool fp8 = rows.front().fp8;
    bool asyncFP8 = fp8;
    for (const auto &row : rows) {
        if (row.fp8 != fp8 || row.fp4) return false;
        asyncFP8 = asyncFP8 && row.keyStride % 16 == 0;
    }
    auto kernel = fp8 ? (asyncFP8 ? bulk::Decode<Max, Ring, true> : bulk::Decode<Max, Ring, true, false>)
                      : bulk::Decode<Max, Ring, false>;
    size_t shared = asyncFP8 ? sizeof(bulk::Storage<Max, true>) : sizeof(bulk::Storage<Max, false>);
    if (!BulkKernelSupported(kernel, shared, 80)) {
        // GPUs with a smaller shared-memory limit retain the vector-load path.
        if (!asyncFP8) return false;
        asyncFP8 = false;
        kernel = bulk::Decode<Max, Ring, true, false>;
        shared = sizeof(bulk::Storage<Max, false>);
        if (!BulkKernelSupported(kernel, shared, 80)) return false;
    }
#if CUDART_VERSION >= 12010
    if (rows.size() > bulk::BatchLimit && CompactAttentionSupported(rows)) {
        auto compact = fp8 ? (asyncFP8 ? bulk::Decode<Max, Ring, true, true, bulk::CompactBatch>
                                       : bulk::Decode<Max, Ring, true, false, bulk::CompactBatch>)
                            : bulk::Decode<Max, Ring, false, true, bulk::CompactBatch>;
        if (BulkKernelSupported(compact, shared, 80)) {
            for (int first = 0; first < (int)rows.size(); first += bulk::CompactLimit) {
                const int n = std::min(bulk::CompactLimit, int(rows.size()) - first);
                bulk::CompactBatch batch{};
                bulk::FillCompactBatch(batch, rows.data() + first, n);
                compact<<<dim3(n, heads / 8), 256, shared>>>(
                    (const BF16 *)query.cudaData + (size_t)first * heads * 192, batch, bias,
                    (BF16 *)output.cudaData + (size_t)first * heads * 128, heads, kvHeads);
            }
            return true;
        }
    }
#endif
    for (int first = 0; first < (int)rows.size(); first += bulk::BatchLimit) {
        int n = std::min(bulk::BatchLimit, (int)rows.size() - first);
        bulk::Batch batch{};
        std::copy_n(rows.begin() + first, n, batch.rows);
        kernel<<<dim3(n, heads / 8), 256, shared>>>(
            (const BF16 *)query.cudaData + (size_t)first * heads * 192, batch, bias,
            (BF16 *)output.cudaData + (size_t)first * heads * 128, heads, kvHeads);
    }
    return true;
#else
    return false;
#endif
}

#if CUDART_VERSION >= 12010
template <int Max>
bool HopperBulkAttention(const fastllm::Data &query, const float *bias,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, fastllm::Data &output) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    namespace bulk = naive_attention_bulk;
    if (std::any_of(rows.begin(), rows.end(), [](const auto &r) { return r.fp4; }) ||
        FastllmCudaRuntimeArch() != 90 ||
        !BulkKernelSupported(bulk::HopperDecode<Max>, sizeof(bulk::TmaStorage<Max>), 90)) return false;
    // Encode every row before launching anything: unsupported TMA layouts can
    // fall back without partially writing output. No H2D copy or global buffer.
    std::vector<bulk::TmaBatch> batches((rows.size() + bulk::TmaBatchLimit - 1) / bulk::TmaBatchLimit);
    for (int first = 0; first < (int)rows.size(); first += bulk::TmaBatchLimit) {
        int n = std::min(bulk::TmaBatchLimit, (int)rows.size() - first);
        if (!bulk::PrepareTmaBatch(batches[first / bulk::TmaBatchLimit], rows.data() + first, n))
            return false;
    }
    for (int first = 0; first < (int)rows.size(); first += bulk::TmaBatchLimit) {
        int n = std::min(bulk::TmaBatchLimit, (int)rows.size() - first);
        bulk::HopperDecode<Max><<<dim3(n, heads / 8), 256, sizeof(bulk::TmaStorage<Max>)>>>(
            (const BF16 *)query.cudaData + (size_t)first * heads * 192,
            batches[first / bulk::TmaBatchLimit], bias,
            (BF16 *)output.cudaData + (size_t)first * heads * 128, heads);
    }
    return true;
#else
    return false;
#endif
}
#endif
#if defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM)
bool SplitDSAAttention(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads,
        int dim, int valueDim, FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, FastllmMxfp8Activation packed = {}) {
    using namespace fastllm;
    // Keep established large-batch and quantized-KV paths above/below. The
    // split kernel uses the same native descriptors, including device-side
    // request rebinding, and admits every row before writing any output.
    bool split = dim == naive_dsa_split::Dim && valueDim == naive_dsa_split::Values &&
        (heads / kvHeads) % naive_dsa_split::Heads == 0 &&
        heads / naive_dsa_split::Heads <= 65535 && (uintptr_t)query.cudaData % 16 == 0;
    for (const auto &row : rows)
        split = split && !row.fp8 && !row.fp4 && row.keyStride % 8 == 0 &&
            (uintptr_t)row.key % 16 == 0 && (uintptr_t)row.value % 16 == 0 &&
            (!(row.keyPages || row.valuePages) || row.pageLen > 0);
    auto kernel = packed.values ? naive_dsa_split::Attention<true> : naive_dsa_split::Attention<false>;
    if (packed.values && rows.size() > FastllmNaiveDSABatchLimit) return false;
    if (split && BulkKernelSupported(kernel, sizeof(naive_dsa_split::Storage), 80)) {
        constexpr int limit = FastllmNaiveDSABatchLimit;
        const int groups = heads / naive_dsa_split::Heads;
        Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        Output(scratch.attentionPartial, FLOAT32, {limit, groups, naive_dsa_split::Scratch});
        const bool initialize = !scratch.attentionCompletion.cudaData ||
            scratch.attentionCompletion.Count(0) < limit * groups;
        Output(scratch.attentionCompletion, INT32, {limit, groups});
        if (initialize)
            AssertInFastLLM(cudaMemsetAsync(scratch.attentionCompletion.cudaData, 0,
                (size_t)limit * groups * sizeof(unsigned), cudaStreamPerThread) == cudaSuccess,
                "Cannot initialize split attention completion counters.");
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        for (int first = 0; first < (int)rows.size(); first += limit) {
            const int n = std::min(limit, (int)rows.size() - first);
            FastllmNaiveDSABatch descriptors{};
            std::copy_n(rows.begin() + first, n, descriptors.rows);
            kernel<<<dim3(naive_dsa_split::Splits, n, groups), naive_dsa_split::Threads,
                sizeof(naive_dsa_split::Storage)>>>(
                (const BF16 *)query.cudaData + (size_t)first * heads * dim, descriptors, bias,
                (BF16 *)output.cudaData + (size_t)first * heads * valueDim,
                (float *)scratch.attentionPartial.cudaData,
                (unsigned *)scratch.attentionCompletion.cudaData, heads, kvHeads, packed);
        }
        return true;
    }
    return false;
}
#endif

} // namespace

bool FastllmCudaNaiveDSAMapsSupported() {
#if CUDART_VERSION >= 12010
    return FastllmCudaRuntimeArch() == 90;
#else
    return false;
#endif
}
bool FastllmCudaNaiveEncodeDSAMaps(void *host, const void *key, const void *value,
                                 int capacity, int keyStride) {
#if CUDART_VERSION >= 12010
    CUtensorMap maps[2];
    if (!naive_attention_bulk::EncodeMaps(maps, key, value, capacity, keyStride)) return false;
    std::memcpy(host, maps, sizeof(maps));
    return true;
#else
    return false;
#endif
}

#ifndef USE_ROCM
// One warp handles 32 output channels of a 64-key partial. Combining those
// partials in order preserves the reference sparse PV accumulation exactly.
struct SparseVerifyPVStorage {
    float probs[2048], temp[256], maximum, denominator;
    __align__(16) BF16 values[512][32];
    int physical[512];
    float partials[32][32];
};
struct SparseVerifyQKStorage {
    __align__(16) BF16 keys[64][200];
    int indices[64];
};
union SparseVerifyStorage {
    SparseVerifyPVStorage pv;
    SparseVerifyQKStorage qk;
};

__device__ __forceinline__ void SparseVerifyPV(const float *scores, const float *sink,
        FastllmNaiveDSABatch rows, BF16 *output, FastllmMxfp8Activation packed, SparseVerifyPVStorage &storage, int tile) {
    constexpr int width = 32, span = 64, warps = 8;
    const int head = tile % 8, col = (tile / 8 % 4) * width, row = tile / 32;
    const int t = threadIdx.x, lane = t % width, warp = t / width;
    const auto r = FastllmNaiveResolveDSARow(rows.rows[row]);
    auto *dst = output + (row * 8 + head) * 128 + col;
    if (naive_dsa_decode::ZeroInactive(r, dst, width)) {
        if (t < width) {
            const BF16 v[] = {__float2bfloat16(0.f)};
            fastllm_mxfp8::StoreGroup(packed, row, head * 128 + col + t, v);
        }
        return;
    }
    auto &probs = storage.probs;
    auto &physical = storage.physical;
    auto &values = storage.values;
    auto &partials = storage.partials;
    naive_dsa_decode::Normalize(scores + (row * 8 + head) * 2048, probs, sink, head, 2048,
                                  storage.temp, storage.maximum, storage.denominator, t);
    const int live = naive_dsa_decode::Length(r);
    FastllmNaiveKV v(r.value, nullptr, 0, true);
    for (int base = 0; base < 2048; base += warps * span) {
        for (int i = t; i < warps * span; i += 256) {
            const int k = r.indices[base + i];
            physical[i] = k >= 0 && k < live ? FastllmNaivePhysicalRow(r, k, true) : -1;
        }
        __syncthreads();
        for (int i = t; i < warps * span * (width / 8); i += 256) {
            const int slot = i / (width / 8), d = (i % (width / 8)) * 8, k = physical[slot];
            *reinterpret_cast<uint4 *>(&values[slot][d]) = k < 0 ? make_uint4(0, 0, 0, 0) :
                (v.Row(k, 128) + col + d).Load8();
        }
        __syncthreads();
        float part = 0;
        #pragma unroll
        for (int i = 0; i < span; ++i)
            part = fmaf(probs[base + warp * span + i], float(values[warp * span + i][lane]), part);
        partials[base / span + warp][lane] = part;
        __syncthreads();
    }
    if (warp == 0) {
        float sum = 0;
        #pragma unroll
        for (int part = 0; part < 32; ++part) sum += partials[part][lane];
        const BF16 v[] = {__float2bfloat16(sum)};
        dst[lane] = v[0];
        fastllm_mxfp8::StoreGroup(packed, row, head * 128 + col + lane, v);
    }
}

__global__ void SparseVerifyValues8(const float *scores, const float *sink, FastllmNaiveDSABatch rows,
        BF16 *output, FastllmMxfp8Activation packed) {
    __shared__ SparseVerifyPVStorage storage;
    SparseVerifyPV(scores, sink, rows, output, packed, storage, blockIdx.x + 8 * blockIdx.y + 32 * blockIdx.z);
}

// Reuse each 64-key tile across all eight query heads. A warp computes each
// dot using the scalar reference's lane order and both BF16 rounding points.
__device__ __forceinline__ void SparseVerifyQK(const BF16 *queries, const FastllmNaiveDSABatch &batch,
        float *scores, SparseVerifyQKStorage &s, int tile) {
    const int t = threadIdx.x, head = t / 32, lane = t % 32;
    const int row = tile / 32, first = tile % 32 * 64;
    const auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    const int live = naive_dsa_decode::Length(r);
    if (!live) return;
    FastllmNaiveKV key(r.key, r.keyPages, r.pageLen, true);
    if (t < 64) {
        const int k = r.indices[first + t];
        s.indices[t] = k >= 0 && k < live ? k : -1;
    }
    __syncthreads();
    for (int i = t; i < 64 * 24; i += 256) {
        const int slot = i / 24, d = i % 24 * 8, k = s.indices[slot];
        *reinterpret_cast<uint4 *>(&s.keys[slot][d]) = k < 0 ? make_uint4(0, 0, 0, 0) :
            (key.Row(k, r.keyStride) + d).Load8();
    }
    float q[6];
    #pragma unroll
    for (int d = 0; d < 6; ++d) q[d] = float(queries[(row * 8 + head) * 192 + lane + d * 32]);
    __syncthreads();
    #pragma unroll 4
    for (int slot = 0; slot < 64; ++slot) {
        float dot = 0;
        #pragma unroll
        for (int d = 0; d < 6; ++d) dot += q[d] * float(s.keys[slot][lane + d * 32]);
        dot = naive_dsa_decode::WarpSum(dot);
        if (!lane) scores[(row * 8 + head) * 2048 + first + slot] = s.indices[slot] < 0 ? -INFINITY :
            naive_dsa_decode::Round(naive_dsa_decode::Round(dot) * rsqrtf(192.f));
    }
}
__global__ __launch_bounds__(256) void SparseVerifyAttention8(const BF16 *query, FastllmNaiveDSABatch rows,
        float *scores, const float *sink, BF16 *out, FastllmMxfp8Activation packed) {
    __shared__ SparseVerifyStorage storage;
    for (int tile = blockIdx.x; tile < 256; tile += gridDim.x) {
        SparseVerifyQK(query, rows, scores, storage.qk, tile);
        __syncthreads();
    }
    cooperative_groups::this_grid().sync();
    for (int tile = blockIdx.x; tile < 256; tile += gridDim.x) {
        SparseVerifyPV(scores, sink, rows, out, packed, storage.pv, tile);
        __syncthreads();
    }
}
static int SparseVerifyResidentBlocks() {
    static thread_local std::map<int, int> cached;
    const int device = FastllmCudaGetDevice();
    const auto found = cached.find(device);
    if (found != cached.end()) return found->second;
    if (FastllmCudaGraphIsCapturingFast()) return 0;
    cudaDeviceProp props{};
    int resident = 0;
    if (cudaGetDeviceProperties(&props, device) == cudaSuccess && props.cooperativeLaunch &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, SparseVerifyAttention8, 256, 0) == cudaSuccess)
        return cached[device] = std::min(256, resident * props.multiProcessorCount);
    cudaGetLastError();
    return cached[device] = 0;
}
#endif

bool FastllmCudaHasGroupedFP4DSADecode() {
#if defined(FASTLLM_ENABLE_BLACKWELL_DSA) && defined(FASTLLM_NAIVE_BLACKWELL_DECODE)
    using namespace blackwell_decode;
    const int arch = FastllmCudaRuntimeArch();
    return (arch == 100 || arch == 103) &&
        BulkKernelSupported(GroupedDecodeKernel(false, true), Layout<4>::Bytes, 100) &&
        BulkKernelSupported(GroupedDecodeKernel(true, true), Layout<4>::Bytes, 100);
#else
    return false;
#endif
}

bool FastllmCudaNaiveOnlineDSADecode(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output) {
    return FastllmCudaNaiveOnlineDSADecode(query, sink, rows, heads, kvHeads, dim, valueDim, scratch, output, nullptr);
}
bool FastllmCudaNaiveOnlineDSADecode(const fastllm::Data &query, const fastllm::Data &sink,
        const std::vector<FastllmNaiveDSARow> &rows, int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, FastllmMxfp8Activation *packed) {
    const auto target = packed ? *packed : FastllmMxfp8Activation{};
    if (packed) *packed = {};
#if defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM)
    if (FastllmCudaRuntimeArch() == 120 && rows.size() == 8 && heads == 8 && kvHeads == 1 &&
        target.Matches(8, 1024) && SplitDSAAttention(query, sink, rows, heads, kvHeads, dim, valueDim,
                                                    scratch, output, target)) {
        CheckLaunch();
        *packed = target;
        return true;
    }
#endif
#ifndef USE_ROCM
    if (target.Matches(8, 1024) && FastllmCudaRuntimeArch() == 120 && rows.size() == 8 &&
        heads == 8 && kvHeads == 1 && dim == 192 && valueDim == 128 && query.dataType == fastllm::BFLOAT16 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &r) {
            return r.fp8 && !r.fp4 && r.indices && r.selectedCount == 2048 && r.key && r.value &&
                r.keyStride >= 192 && r.keyStride % 8 == 0 &&
                !((uintptr_t(r.key) | uintptr_t(r.value)) & 15) && (!(r.valuePages || r.keyPages) || r.pageLen > 0);
        })) {
        FastllmNaiveDSABatch batch{};
        std::copy(rows.begin(), rows.end(), batch.rows);
        Output(output, fastllm::BFLOAT16, {1, 8, 1024});
        Output(scratch.attentionScores, fastllm::FLOAT32, {8, 8, 2048});
        auto *scores = static_cast<float *>(scratch.attentionScores.cudaData);
        const auto *q = static_cast<const BF16 *>(query.cudaData);
        const auto *bias = static_cast<const float *>(sink.cudaData);
        auto *out = static_cast<BF16 *>(output.cudaData);
        auto destination = target;
        const int blocks = SparseVerifyResidentBlocks();
        void *args[] = {&q, &batch, &scores, &bias, &out, &destination};
        if (!blocks || cudaLaunchCooperativeKernel((void *)SparseVerifyAttention8, blocks, 256,
                  args, 0, cudaStreamPerThread) != cudaSuccess) {
            cudaGetLastError();
            naive_dsa_decode::Scores<192><<<dim3(8, 32, 8), 256>>>(q, batch, scores, 8, 1, 192, 2048);
            SparseVerifyValues8<<<dim3(8, 4, 8), 256>>>(scores, bias, batch, out, target);
        }
        CheckLaunch();
        *packed = target;
        return true;
    }
#endif
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && CUDART_VERSION >= 12040
    if (!target.values && FastllmCudaRuntimeArch() == 90 &&
        !rows.empty() && kvHeads > 0 && heads > 0 && heads % kvHeads == 0 && (heads / kvHeads) % 16 == 0 &&
        dim == 192 && valueDim == 128 &&
        query.dataType == fastllm::BFLOAT16 && query.cudaData &&
        query.Count(0) == rows.size() * heads * dim &&
        (sink.dims.empty() || (sink.dataType == fastllm::FLOAT32 && sink.cudaData && sink.Count(0) == size_t(heads))) &&
        std::all_of(rows.begin(), rows.end(), [&](const auto &r) {
            return r.fp8 && !r.fp4 && r.key && r.value && r.capacity >= 0 &&
                (r.indices ? r.selectedCount > 0 && r.selectedCount <= 2048 : r.capacity <= 2048) &&
                r.keyStride >= kvHeads * dim && r.keyStride % 16 == 0 &&
                !((uintptr_t(r.key) | uintptr_t(r.value)) & 15) &&
                (!(r.keyPages || r.valuePages) || r.pageLen > 0);
        })) {
        const int totalRows = static_cast<int>(rows.size());
        const int batchRows = std::min(totalRows, FastllmCudaSm90FlashDsaDecodeBatchLimit());
        const int splits = FastllmCudaSm90FlashDsaDecodeSplits(totalRows, heads);
        float *splitPtr = nullptr;
        bool scratchOk = true;
        if (splits > 1) {
            const size_t needBytes = size_t(batchRows) * heads * splits * 130 * sizeof(float);
            if (FastllmCudaGraphIsCapturingFast() &&
                (!scratch.attentionPartial.cudaData || scratch.attentionPartial.expansionBytes < needBytes)) {
                scratchOk = false;
            } else {
                Output(scratch.attentionPartial, fastllm::FLOAT32, {batchRows, heads, splits, 130});
                splitPtr = static_cast<float *>(scratch.attentionPartial.cudaData);
            }
        }
        if (scratchOk) {
            Output(output, fastllm::BFLOAT16, {1, totalRows, heads * valueDim});
            const auto *bias = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
            if (FastllmCudaTrySm90FlashDsaDecodeFp8(static_cast<const BF16 *>(query.cudaData), bias,
                    rows.data(), totalRows, heads, kvHeads, static_cast<BF16 *>(output.cudaData),
                    splitPtr, splits)) {
                CheckLaunch();
                return true;
            }
        }
    }
#endif
#if defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM)
    if (!target.values && FastllmCudaRuntimeArch() == 90 &&
        rows.size() >= 32 && kvHeads > 0 && heads > 0 && heads % kvHeads == 0 && (heads / kvHeads) % 16 == 0 &&
        rows.size() * kvHeads >= 64 && dim == 192 && valueDim == 128 &&
        query.dataType == fastllm::BFLOAT16 && query.cudaData &&
        query.Count(0) == rows.size() * heads * dim &&
        (sink.dims.empty() || (sink.dataType == fastllm::FLOAT32 && sink.cudaData && sink.Count(0) == size_t(heads))) &&
        std::all_of(rows.begin(), rows.end(), [&](const auto &r) {
            return r.fp8 && !r.fp4 && r.key && r.value && r.capacity >= 0 &&
                (r.indices ? r.selectedCount > 0 && r.selectedCount <= 2048 : r.capacity <= 2048) &&
                r.keyStride >= kvHeads * dim && r.keyStride % 16 == 0 &&
                !((uintptr_t(r.key) | uintptr_t(r.value)) & 15) &&
                (!(r.keyPages || r.valuePages) || r.pageLen > 0);
        })) {
        Output(output, fastllm::BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        const auto *bias = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
        if (PrefetchDSAAttention(query, bias, rows, heads, kvHeads, output, true)) {
            CheckLaunch();
            return true;
        }
    }
#endif
#ifdef FASTLLM_NAIVE_BLACKWELL_DECODE
    using namespace fastllm;
    namespace bw = blackwell_decode;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 100 && arch != 103) || rows.empty() || kvHeads <= 0 ||
        (heads != kvHeads * 16 && heads != kvHeads * 8) || dim != 192 || valueDim != 128 || query.dataType != BFLOAT16)
        return false;
    const bool fp4 = rows.front().fp4;
    const bool eightHeads = heads == kvHeads * 8;
    if (fp4 && (eightHeads || rows.size() < 64 || kvHeads != 4)) return false;
    for (const auto &row : rows) {
        if (row.fp4 != fp4 || row.fp8 == fp4 || (fp4 && row.keyStride != kvHeads * dim) || !row.indices || row.selectedCount != 2048 ||
            !row.key || !row.value || row.capacity < 0 || row.keyStride < kvHeads * dim ||
            row.keyStride % 16 || ((uintptr_t(row.key) | uintptr_t(row.value)) & 15))
            return false;
    }
    const auto *bias = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
    const int total = static_cast<int>(rows.size());
    // Select parallelism from the rows in one launch. A large TP batch can
    // end in just a few rows after the last full descriptor.
    constexpr int limit = naive_attention_bulk::BatchLimit;
    const auto splitCount = [&](int count) {
        if (eightHeads ? count >= 192 : total >= 32) return 1;
        const int groups = count * kvHeads;
        return groups <= 16 ? 16 : groups <= 32 ? 8 : 4;
    };
    const int firstCount = std::min(total, limit);
    int splits = splitCount(firstCount);
    bool split = splits > 1;
    const bool pack = target.Matches(total, heads * valueDim);
    auto kernel = split ? bw::Decode<true> : pack ? bw::Decode<false, 1, true> : bw::Decode<false>;
    if (eightHeads) {
        using Batch = naive_attention_bulk::Batch;
        kernel = split ? bw::Decode<true, 1, false, Batch, 8> :
                 pack ? bw::Decode<false, 1, true, Batch, 8> : bw::Decode<false, 1, false, Batch, 8>;
    }
    int groupsPerBlock = 1, sharedBytes = bw::Layout<1>::Bytes;
    bool useCompact = false;
#ifdef FASTLLM_ENABLE_BLACKWELL_DSA
    bw::DecodeKernel<naive_attention_bulk::CompactBatch> compactKernel = nullptr;
    if (!eightHeads && total >= 16 && kvHeads % 2 == 0) {
        auto paired = bw::GroupedDecodeKernel(pack, fp4);
        const int pairedBytes = fp4 ? bw::Layout<4>::Bytes : bw::Layout<2>::Bytes;
        if (BulkKernelSupported(paired, pairedBytes, 100)) {
            kernel = paired;
            groupsPerBlock = fp4 ? 4 : 2;
            sharedBytes = pairedBytes;
            useCompact = total > naive_attention_bulk::BatchLimit && CompactAttentionSupported(rows);
            // Wave-quantization dynamic Split-KV for Groups=2 (2 CTAs/SM).
            if (groupsPerBlock == 2) {
                const int launchRows = std::min(total, useCompact ? naive_attention_bulk::CompactLimit : limit);
                int bestS = 1;
                int sms = 148;
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess)
                    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
                const int wave = std::max(1, sms * 2);
                const int baseBlocks = launchRows * (kvHeads / 2);
                if (baseBlocks < 3 * wave) {
                    double bestCost = double((baseBlocks + wave - 1) / wave);
                    const int maxS = baseBlocks * 8 <= wave ? 8 : 4;
                    for (int s = 2; s <= maxS; ++s) {
                        const int waves = (baseBlocks * s + wave - 1) / wave;
                        const double cost = double(waves) / double(s) + 0.065;
                        if (cost + 1e-6 < bestCost) {
                            bestCost = cost;
                            bestS = s;
                        }
                    }
                }
                if (bestS > 1) {
                    auto splitPaired = bw::GroupedSplitDecodeKernel<naive_attention_bulk::Batch>();
                    if (BulkKernelSupported(splitPaired, sharedBytes, 100)) {
                        splits = bestS;
                        split = true;
                        kernel = splitPaired;
                    }
                }
            }
            if (useCompact) {
                auto candidate = (groupsPerBlock == 2 && split)
                    ? bw::GroupedSplitDecodeKernel<naive_attention_bulk::CompactBatch>()
                    : bw::GroupedDecodeKernel<naive_attention_bulk::CompactBatch>(pack, fp4);
                if (BulkKernelSupported(candidate, sharedBytes, 100)) {
                    compactKernel = candidate;
                } else {
                    useCompact = false;
                }
            }
        }
    }
#endif
    if (groupsPerBlock == 1 && (fp4 || !BulkKernelSupported(kernel, sharedBytes, 100))) return false;
    const int tailRows = eightHeads && total > limit ? total % limit : 0;
    const int tailSplits = tailRows ? splitCount(tailRows) : 1;
    using Batch = naive_attention_bulk::Batch;
    auto tailKernel = bw::Decode<true, 1, false, Batch, 8>;
    if (tailSplits > 1 && !BulkKernelSupported(tailKernel, sharedBytes, 100)) return false;
    Output(output, BFLOAT16, {1, total, heads * 128});
    float *parts = nullptr;
    float2 *stats = nullptr;
    if (split || tailSplits > 1) {
        const int partRows = split ? std::min(total, useCompact ? naive_attention_bulk::CompactLimit : limit) : tailRows;
        const int partSplits = split ? splits : tailSplits;
        Output(scratch.attentionPartial, FLOAT32, {partRows, heads, partSplits, 128});
        Output(scratch.attentionScores, FLOAT32, {partRows, heads, partSplits, 2});
        parts = static_cast<float *>(scratch.attentionPartial.cudaData);
        stats = static_cast<float2 *>(scratch.attentionScores.cudaData);
    }
    auto launch = [&](auto decode, auto &batch, int begin, int end, int partitions) {
        const int capacity = std::size(batch.rows);
        for (int first = begin; first < end; first += capacity) {
            const int count = std::min(end - first, capacity);
            if constexpr (std::is_same_v<std::decay_t<decltype(batch)>, naive_attention_bulk::CompactBatch>)
                naive_attention_bulk::FillCompactBatch(batch, rows.data() + first, count);
            else
                std::copy_n(rows.data() + first, count, batch.rows);
            auto *out = static_cast<BF16 *>(output.cudaData) + size_t(first) * heads * 128;
            decode<<<dim3(count, kvHeads / groupsPerBlock, partitions), (bw::NCW * groupsPerBlock + bw::NP) * 32, sharedBytes>>>(
                static_cast<const BF16 *>(query.cudaData) + size_t(first) * heads * 192, batch, bias,
                out, heads, parts, stats, target, first);
            // Consume this descriptor batch before reusing its split workspace.
            if (partitions > 1) {
                const dim3 mergeGrid((heads + 3) / 4, count);
                if (pack)
                    bw::Merge<true><<<mergeGrid, 128>>>(parts, stats, bias, out, heads, partitions, target, first);
                else
                    bw::Merge<false><<<mergeGrid, 128>>>(parts, stats, bias, out, heads, partitions, {});
            }
        }
    };
#ifdef FASTLLM_ENABLE_BLACKWELL_DSA
    if (useCompact && compactKernel) {
        naive_attention_bulk::CompactBatch batch{};
        launch(compactKernel, batch, 0, total, splits);
    } else
#endif
    {
        naive_attention_bulk::Batch batch{};
        const int mainEnd = tailSplits > 1 ? total - tailRows : total;
        launch(kernel, batch, 0, mainEnd, splits);
        if (tailSplits > 1) launch(tailKernel, batch, mainEnd, total, tailSplits);
    }
    CheckLaunch();
    if (pack) *packed = target;
    return true;
#else
    return false;
#endif
}

static void RunBatchDSADecode(const fastllm::Data &query,
        const fastllm::Data &sink, const std::vector<FastllmNaiveDSARow> &rows,
        int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool allowSplitReduction) {
    using namespace fastllm;
    namespace dsa = naive_dsa_decode;
    AssertInFastLLM(!rows.empty() && heads > 0 && kvHeads > 0 && heads % kvHeads == 0 &&
        dim > 0 && dim <= 256 && (valueDim == 128 || valueDim == 256) &&
        query.dataType == BFLOAT16, "Unsupported batched DSA decode shape.");
    int count = 0;
    bool sparse = heads >= 4, dense = true;
    const int groupHeads = heads / kvHeads;
    const bool fusedShape = dim == 192 && valueDim == 128;
    bool hopper = fusedShape && FastllmCudaRuntimeArch() == 90;
    bool bulkLayout = fusedShape && groupHeads % 8 == 0;
    bool hopperFP8 = hopper && (groupHeads == 8 || groupHeads % 16 == 0);
    bool groupedFP4 = hopper && rows.size() >= 32 && heads == 16 && kvHeads == 1;
    bool fusedFP4 = hopper && rows.size() >= 32 &&
        ((kvHeads == 1 && (heads == 8 || heads == 16)) ||
         (kvHeads == 2 && heads == 32) || (kvHeads == 4 && heads == 64));
    for (const auto &row : rows) {
        AssertInFastLLM(row.key && row.value && row.capacity >= 0 &&
            row.keyStride >= kvHeads * dim && row.selectedCount >= 0,
            "Invalid batched DSA cache.");
        count = std::max(count, row.indices ? row.selectedCount : row.capacity);
        const bool topK = row.indices && row.selectedCount == 2048;
        const bool valueAligned = uintptr_t(row.value) % 16 == 0;
        const bool aligned = valueAligned && uintptr_t(row.key) % 16 == 0;
        sparse = sparse && topK;
        dense = dense && !row.indices;
        hopper = hopper && valueAligned;
        bulkLayout = bulkLayout && aligned && !row.fp4 && row.keyStride % 8 == 0;
        hopperFP8 = hopperFP8 && row.fp8 && row.keyStride % 16 == 0 && (!row.indices || topK);
        groupedFP4 = groupedFP4 && valueAligned && topK && row.fp4 && row.keyStride % 16 == 0;
        fusedFP4 = fusedFP4 && aligned && row.fp4 && !row.fp8 && row.keyStride == kvHeads * dim &&
            (!row.indices || topK);
    }
    // ERNIE includes its 128-token causal window alongside 2048 selected keys.
    // The 256-wide generic score and value kernels tile the full list.
    AssertInFastLLM(count <= 2048 || (dim == 256 && valueDim == 256 && count <= 2176),
                    "Unsupported batched DSA selection size.");
    // A narrow batch can fill the fused kernel across query heads. Below
    // this crossover the split kernels have more parallelism over keys.
    const bool smallFP8 = hopperFP8 && groupHeads <= 16 && rows.size() * heads >= 128;
#if defined(FASTLLM_ENABLE_NAIVE_INDEXER_SM90) && CUDART_VERSION >= 12040
    if (hopperFP8 && groupHeads % 16 == 0 && count > 0 &&
        query.Count(0) == rows.size() * heads * dim &&
        (sink.dims.empty() || (sink.dataType == fastllm::FLOAT32 && sink.cudaData && sink.Count(0) == size_t(heads))) &&
        std::all_of(rows.begin(), rows.end(), [&](const auto &r) {
            return r.fp8 && !r.fp4 && r.key && r.value && r.capacity >= 0 &&
                (r.indices ? r.selectedCount > 0 && r.selectedCount <= 2048 : r.capacity <= 2048) &&
                r.keyStride >= kvHeads * dim && r.keyStride % 16 == 0 &&
                !((uintptr_t(r.key) | uintptr_t(r.value)) & 15) &&
                (!(r.keyPages || r.valuePages) || r.pageLen > 0);
        })) {
        const int totalRows = static_cast<int>(rows.size());
        const int batchRows = std::min(totalRows, FastllmCudaSm90FlashDsaDecodeBatchLimit());
        const int splits = FastllmCudaSm90FlashDsaDecodeSplits(totalRows, heads);
        float *splitPtr = nullptr;
        bool scratchOk = true;
        if (splits > 1) {
            const size_t needBytes = size_t(batchRows) * heads * splits * 130 * sizeof(float);
            if (FastllmCudaGraphIsCapturingFast() &&
                (!scratch.attentionPartial.cudaData || scratch.attentionPartial.expansionBytes < needBytes)) {
                scratchOk = false;
            } else {
                Output(scratch.attentionPartial, fastllm::FLOAT32, {batchRows, heads, splits, 130});
                splitPtr = static_cast<float *>(scratch.attentionPartial.cudaData);
            }
        }
        if (scratchOk) {
            Output(output, BFLOAT16, {1, totalRows, heads * valueDim});
            const auto *bias = sink.dims.empty() ? nullptr : static_cast<const float *>(sink.cudaData);
            if (FastllmCudaTrySm90FlashDsaDecodeFp8(static_cast<const BF16 *>(query.cudaData), bias,
                    rows.data(), totalRows, heads, kvHeads, static_cast<BF16 *>(output.cudaData),
                    splitPtr, splits)) {
                CheckLaunch();
                return;
            }
        }
    }
#endif
    if (bulkLayout && count > 0 && (rows.size() >= 32 || smallFP8)) {
        Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        // Mixed batches gather each row's own dense range or TopK list. For
        // large all-sparse groups of eight, the compact bulk kernel wins.
        const bool prefetch = hopperFP8 && !dense && !(sparse && groupHeads == 8 && rows.size() > 128);
        bool launched = prefetch &&
            PrefetchDSAAttention(query, bias, rows, heads, kvHeads, output);
#if CUDART_VERSION >= 12010
        if (!launched && dense && kvHeads == 1)
            launched = count <= 1024 ? HopperBulkAttention<1024>(query, bias, rows, heads, output)
                                     : HopperBulkAttention<2048>(query, bias, rows, heads, output);
#endif
        if (!launched && dense)
            launched = count <= 1024 ? DensePairAttention<1024>(query, bias, rows, heads, kvHeads, output)
                                     : DensePairAttention<2048>(query, bias, rows, heads, kvHeads, output);
        if (!launched)
            launched = count <= 1024 ? BulkAttention<1024, false>(query, bias, rows, heads, kvHeads, output)
                                     : BulkAttention<2048, false>(query, bias, rows, heads, kvHeads, output);
        if (launched) { CheckLaunch(); return; }
    }
#if defined(FASTLLM_NAIVE_DSA_MMA) && !defined(USE_ROCM)
    if (allowSplitReduction && SplitDSAAttention(query, sink, rows, heads, kvHeads, dim, valueDim, scratch, output)) {
        CheckLaunch(); return;
    }
#endif
    if (bulkLayout && sparse && rows.size() < 32 && groupHeads % 16 == 0 &&
        SmallDSAAttention(query, sink, rows, heads, kvHeads, scratch, output)) {
        CheckLaunch(); return;
    }
    if (fusedFP4) {
        Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        bool launched;
        switch (kvHeads) {
            case 1: launched = PrefetchFP4DSAAttention<1>(query, bias, rows, heads, output); break;
            case 2: launched = PrefetchFP4DSAAttention<2>(query, bias, rows, heads, output); break;
            default: launched = PrefetchFP4DSAAttention<4>(query, bias, rows, heads, output); break;
        }
        if (launched) {
            CheckLaunch();
            return;
        }
    }
    // Decode a sparse FP4 KV tile once for all 16 GQA heads. Keep the
    // original scalar QK reduction, BF16 rounding, softmax and ordered PV.
    // Larger descriptors reduce launches without introducing device-side
    // descriptor storage. Lower-shared-memory kernels remain as fallbacks.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    constexpr int fp4BatchLimit = pipeline_bulk::BatchLimit;
    using FP4Batch = pipeline_bulk::BatchT<fp4BatchLimit>;
    constexpr size_t fp4ValueShared = sizeof(dsa::TiledValueStorage<8>);
    if (groupedFP4 && BulkKernelSupported(dsa::TiledSparseValues<8, FP4Batch>, fp4ValueShared, 90)) {
        Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        Output(scratch.attentionScores, FLOAT32, {fp4BatchLimit, heads, 2048});
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        for (int first = 0; first < (int)rows.size(); first += fp4BatchLimit) {
            const int count = std::min(fp4BatchLimit, (int)rows.size() - first);
            FP4Batch descriptors{};
            std::copy_n(rows.begin() + first, count, descriptors.rows);
            const auto *q = (const BF16 *)query.cudaData + (size_t)first * heads * dim;
            auto *out = (BF16 *)output.cudaData + (size_t)first * heads * valueDim;
            auto *scores = (float *)scratch.attentionScores.cudaData;
            dsa::GroupedScores<16, 64><<<dim3(1, 32, count), 512>>>(
                q, descriptors, scores, heads, kvHeads, 2048);
            dsa::TiledSparseValues<8, FP4Batch><<<dim3(count, 2), 512, fp4ValueShared>>>(
                scores, descriptors, bias, out, heads);
        }
        CheckLaunch();
        return;
    }
#endif
    if (groupedFP4 && BulkKernelSupported(dsa::GroupedValues<2048, 4, 8, true>,
            sizeof(dsa::GroupStorage<2048, 4, 8>), 90)) {
        Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
        Output(scratch.attentionScores, FLOAT32, {FastllmNaiveDSABatchLimit, heads, 2048});
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        for (int first = 0; first < (int)rows.size(); first += FastllmNaiveDSABatchLimit) {
            int batch = std::min(FastllmNaiveDSABatchLimit, (int)rows.size() - first);
            FastllmNaiveDSABatch descriptors{};
            std::copy_n(rows.begin() + first, batch, descriptors.rows);
            auto *q = (const BF16 *)query.cudaData + (size_t)first * heads * dim;
            auto *out = (BF16 *)output.cudaData + (size_t)first * heads * valueDim;
            auto *scores = (float *)scratch.attentionScores.cudaData;
            dsa::GroupedScores<16, 16><<<dim3(1, 128, batch), 512>>>(
                q, descriptors, scores, heads, kvHeads, 2048);
            dsa::GroupedValues<2048, 4, 8, true><<<dim3(4, 16, batch), 1024,
                sizeof(dsa::GroupStorage<2048, 4, 8>)>>>(scores, bias, descriptors, out,
                heads, kvHeads, 2048);
        }
        CheckLaunch();
        return;
    }
    hopper = hopper && count >= 512;
    if (hopper) {
        // Configure opt-in shared memory once per device, before graph capture.
        static thread_local std::map<int, bool> supported;
        const int device = FastllmCudaGetDevice();
        auto found = supported.find(device);
        if (found == supported.end()) {
            auto small = cudaFuncSetAttribute(dsa::SoftmaxSparseValues<2048, 16>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(dsa::SparseStorage<2048, 16>));
            auto large = cudaFuncSetAttribute(dsa::SoftmaxSparseValues<2048, 32>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(dsa::SparseStorage<2048, 32>));
            auto grouped = cudaFuncSetAttribute(dsa::GroupedValues<2048, 2, 8, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(dsa::GroupStorage<2048, 2, 8>));
            auto denseSmall = cudaFuncSetAttribute(dsa::GroupedValues<1024, 4, 16, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(dsa::GroupStorage<1024, 4, 16>));
            auto denseLarge = cudaFuncSetAttribute(dsa::GroupedValues<2048, 4, 16, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(dsa::GroupStorage<2048, 4, 16>));
            bool available = small == cudaSuccess && large == cudaSuccess && grouped == cudaSuccess &&
                denseSmall == cudaSuccess && denseLarge == cudaSuccess;
            if (!available) cudaGetLastError();
            found = supported.emplace(device, available).first;
        }
        hopper = found->second;
    }
    Output(output, BFLOAT16, {1, (int)rows.size(), heads * valueDim});
    // Share the sparse V tile across complete groups of four query heads.
    // Each head keeps the existing softmax tree and ordered PV accumulation.
    // Other shapes and unsupported compiled images retain their original path.
    const bool groupedSparse = hopper && sparse && heads >= 16 && (heads / kvHeads) % 4 == 0 &&
        rows.size() >= 2 && rows.size() < 32 &&
        BulkKernelSupported(dsa::GroupedValues<2048, 4, 8, true>,
            sizeof(dsa::GroupStorage<2048, 4, 8>), 90);
    const bool groupedScores = groupedSparse && (heads / kvHeads) % 16 == 0 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &r) {
            return r.keyStride % 8 == 0 && (uintptr_t)r.key % 16 == 0;
        });
    const int chunkSize = std::min((int)rows.size(), FastllmNaiveDSABatchLimit);
    // Reuse the score workspace. Fusion and sparse partials only use shared memory.
    Output(scratch.attentionScores, FLOAT32, {chunkSize, heads, std::max(1, count)});
    const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    for (int first = 0; first < (int)rows.size(); first += FastllmNaiveDSABatchLimit) {
        int batch = std::min(FastllmNaiveDSABatchLimit, (int)rows.size() - first);
        FastllmNaiveDSABatch descriptors{};
        std::copy_n(rows.begin() + first, batch, descriptors.rows);
        auto *q = (const BF16 *)query.cudaData + (size_t)first * heads * dim;
        auto *out = (BF16 *)output.cudaData + (size_t)first * heads * valueDim;
        auto *scores = (float *)scratch.attentionScores.cudaData;
        if (hopper) {
            const bool sharedHeads = heads == 8 && kvHeads == 1;
            // Larger sparse batches have enough CTAs to amortize a descriptor
            // and page lookup over more keys without changing each dot product.
            if (groupedScores)
                dsa::GroupedScores<16, 64><<<dim3(heads / 16, (count + 63) / 64, batch), 512>>>(
                    q, descriptors, scores, heads, kvHeads, count);
            else if (groupedSparse || (sharedHeads && sparse && batch >= 8))
                dsa::DirectScores<16, 4><<<dim3(heads, (count + 63) / 64, batch), 128>>>(
                    q, descriptors, scores, heads, kvHeads, count);
            else if (sharedHeads && sparse && batch >= 2)
                dsa::DirectScores<8, 4><<<dim3(heads, (count + 31) / 32, batch), 128>>>(
                    q, descriptors, scores, heads, kvHeads, count);
            else
                dsa::DirectScores<4, 4><<<dim3(heads, (count + 15) / 16, batch), 128>>>(
                    q, descriptors, scores, heads, kvHeads, count);
            // Share V across heads, with wider output tiles for larger dense
            // batches. Each head retains the original softmax/PV arithmetic.
            if (groupedSparse)
                dsa::GroupedValues<2048, 4, 8, true><<<dim3(heads / 4, 16, batch), 1024,
                    sizeof(dsa::GroupStorage<2048, 4, 8>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sharedHeads && dense && batch >= 3 && count <= 1024)
                dsa::GroupedValues<1024, 4, 16, false><<<dim3(heads / 4, 8, batch), 1024,
                    sizeof(dsa::GroupStorage<1024, 4, 16>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sharedHeads && dense && batch >= 3)
                dsa::GroupedValues<2048, 4, 16, false><<<dim3(heads / 4, 8, batch), 1024,
                    sizeof(dsa::GroupStorage<2048, 4, 16>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sharedHeads && sparse && (batch == 1 || batch >= 8))
                dsa::GroupedValues<2048, 2, 8, true><<<dim3(heads / 2, 16, batch), 512,
                    sizeof(dsa::GroupStorage<2048, 2, 8>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sharedHeads && dense && count <= 1024 && batch == 1)
                dsa::GroupedValues<1024, 2, 8, false><<<dim3(heads / 2, 16, batch), 512,
                    sizeof(dsa::GroupStorage<1024, 2, 8>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sharedHeads && dense && count <= 1024 && batch == 2)
                dsa::GroupedValues<1024, 4, 8, false><<<dim3(heads / 4, 16, batch), 1024,
                    sizeof(dsa::GroupStorage<1024, 4, 8>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sparse && batch == 1)
                dsa::SoftmaxSparseValues<2048, 16><<<dim3(heads, 8, batch), 512,
                    sizeof(dsa::SparseStorage<2048, 16>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (sparse)
                dsa::SoftmaxSparseValues<2048, 32><<<dim3(heads, 4, batch), 1024,
                    sizeof(dsa::SparseStorage<2048, 32>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else if (count <= 1024)
                dsa::SoftmaxTransposedValues<1024, 16><<<dim3(heads, 8, batch), 256,
                    sizeof(dsa::TransposedStorage<1024, 16>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
            else
                dsa::SoftmaxTransposedValues<2048, 8><<<dim3(heads, 16, batch), 256,
                    sizeof(dsa::TransposedStorage<2048, 8>)>>>(scores, bias, descriptors, out,
                    heads, kvHeads, count);
        } else {
            dim3 grid(heads, (std::max(1, count) + 63) / 64, batch);
            if (dim == 192)
                dsa::Scores<192><<<grid, 256>>>(q, descriptors, scores, heads, kvHeads, dim, count);
            else
                dsa::Scores<><<<grid, 256>>>(q, descriptors, scores, heads, kvHeads, dim, count);
            if (count > 2048)
                dsa::Softmax<9><<<batch * heads, 256>>>(scores, bias, descriptors, heads, count);
            else
                dsa::Softmax<8><<<batch * heads, 256>>>(scores, bias, descriptors, heads, count);
            if (valueDim == 128)
                dsa::Values<128><<<dim3(heads, 16, batch), 128>>>(scores, descriptors, out,
                    heads, kvHeads, count);
            else
                dsa::Values<256><<<dim3(heads, 32, batch), 128>>>(scores, descriptors, out,
                    heads, kvHeads, count);
        }
    }
    CheckLaunch();
}

void FastllmCudaNaiveBatchDSADecode(const fastllm::Data &query,
        const fastllm::Data &sink, const std::vector<FastllmNaiveDSARow> &rows,
        int heads, int kvHeads, int dim, int valueDim,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output) {
    RunBatchDSADecode(query, sink, rows, heads, kvHeads, dim, valueDim, scratch, output, true);
}

void FastllmCudaNaiveVerifyLengths(const fastllm::Data &positions, fastllm::Data &lengths) {
    fastllm::AssertInFastLLM(positions.dataType == fastllm::FLOAT32 &&
        positions.dataDevice == fastllm::DataDevice::CUDA, "Invalid verification positions.");
    const int count = positions.Count(0);
    Output(lengths, fastllm::INT32, {count});
    VerifyPositionLengths<<<(count + 255) / 256, 256>>>(
        (const float *)positions.cudaData, (int *)lengths.cudaData, count);
    CheckLaunch();
}

bool FastllmCudaCanPackedSwaVerify(const FastllmNaiveRopeCacheRow &binding, int rows, int heads, int kvHeads, int requests, int maxWidth) {
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(USE_ROCM) && CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 100 && arch != 103) || (kvHeads != 8 && kvHeads != 1) || heads != kvHeads * 8 || rows < 1 || rows > 8 ||
        !binding.cache || binding.verifyOffset != 0 ||
        binding.indexKey || !binding.key || !binding.value) return false;
    const int device = FastllmCudaGetDevice();
    auto resident = [&](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.dataDeviceIds == std::vector<int>{device} && d.dataType == type &&
               d.cudaData && (reinterpret_cast<uintptr_t>(d.cudaData) & 15) == 0;
    };
    auto ring = [&](const Data &d, int width) {
        const auto &capacity = d.expansionDims.empty() ? d.dims : d.expansionDims;
        return resident(d, binding.key->dataType) && !d.isPagedKVCache && capacity.size() == 3 && capacity[0] == 1 &&
            capacity[1] >= 128 + rows && capacity[2] == width && d.strides.size() == 3 &&
            d.strides[1] == width && d.strides[2] == 1;
    };
    const bool fp8 = binding.key->dataType == FP8_E4M3;
    if ((!fp8 && binding.key->dataType != BFLOAT16) || !ring(*binding.key, kvHeads * 192) ||
        !ring(*binding.value, kvHeads * 128)) return false;
    constexpr size_t shared = sizeof(naive_prefill_mma::SwaQueryStorage<1>) + 128 * 136 * sizeof(BF16);
    auto supported = [&](auto kv) {
        constexpr int K = decltype(kv)::value;
        const int width = maxWidth ? maxWidth : rows;
        const auto plan = PackedSwaPlan(fp8, width, K, requests);
        if (plan == PackedSwaVariant::Wide8Compact)
            return BulkKernelSupported(PackedSwaVerify8Compact<K>, SwaWide8CompactBytes, 90);
        if (plan == PackedSwaVariant::Wide8)
            return BulkKernelSupported(PackedSwaVerify8<K>, SwaWide8Bytes, 90);
        if (plan == PackedSwaVariant::Paired)
            return BulkKernelSupported(PackedSwaVerifyPairs<K>, SwaPairBytes, 90);
        if (plan == PackedSwaVariant::Compact)
            return BulkKernelSupported(BlackwellPackedSwaVerify<true, true, K>, SwaCompactBytes, 90);
        return BulkKernelSupported(fp8 ? BlackwellPackedSwaVerify<true, false, K> : BlackwellPackedSwaVerify<false, false, K>, shared, 80);
    };
    return kvHeads == 1 ? supported(std::integral_constant<int, 1>{}) : supported(std::integral_constant<int, 8>{});
#else
    return false;
#endif
}

bool FastllmCudaTryPackedSwaVerify(const fastllm::Data &qkv, const fastllm::Data &positions,
        const fastllm::Data &live, const FastllmNaiveRopeCacheRow &binding, const fastllm::Data &sink,
        int heads, int kvHeads, float theta, float valueScale, FastllmMxfp8Activation packed,
        fastllm::Data &attention, bool overlapQkv, int requestRows, int bindingStride, const std::vector<int> *requestLengths) {
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(USE_ROCM) && CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    using namespace fastllm;
    const int rows = kvHeads == 1 && !packed.values ? positions.Count(0) : packed.rows;
    if (!requestRows) requestRows = rows;
    const auto groups = FastllmNaiveVerifyGroups::Plan(rows, requestRows, requestLengths);
    if (!groups.count || (groups.count > 1 && bindingStride != 4 && bindingStride != 8) ||
        !FastllmCudaCanPackedSwaVerify(binding, requestRows, heads, kvHeads, groups.count, groups.maxWidth) ||
        ((kvHeads != 1 || packed.values) && !packed.Matches(rows, heads * 128)) ||
        !std::isfinite(theta) || theta <= 0 || !std::isfinite(valueScale)) return false;
    const int device = FastllmCudaGetDevice();
    auto resident = [&](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.dataDeviceIds == std::vector<int>{device} && d.dataType == type &&
               d.cudaData && (reinterpret_cast<uintptr_t>(d.cudaData) & 15) == 0;
    };
    const int width = (heads + kvHeads) * 192 + kvHeads * 128;
    if (!resident(qkv, BFLOAT16) || qkv.dims != std::vector<int>({1, rows, width}) ||
        qkv.strides[1] != width || qkv.strides[2] != 1 ||
        !resident(positions, FLOAT32) || positions.Count(0) != rows ||
        !resident(live, INT32) || live.Count(0) != rows ||
        (!sink.dims.empty() && (!resident(sink, FLOAT32) || sink.Count(0) != heads))) return false;
    constexpr size_t shared = sizeof(naive_prefill_mma::SwaQueryStorage<1>) + 128 * 136 * sizeof(BF16);
    Output(attention, BFLOAT16, {1, rows, heads * 128});
    auto launch = [&](auto fp8, auto kv, auto... args) {
        constexpr int K = decltype(kv)::value;
        constexpr bool FP8 = decltype(fp8)::value;
        const auto plan = PackedSwaPlan(FP8, groups.maxWidth, K, groups.count);
        if constexpr (FP8) {
            if (plan == PackedSwaVariant::Wide8Compact) {
                const dim3 grid(groups.count, kvHeads);
                if (overlapQkv) return fastllm::cuda_launch::Launch<PackedSwaVerify8Compact<K>>(
                    grid, dim3(256), SwaWide8CompactBytes, cudaStreamPerThread, args...);
                PackedSwaVerify8Compact<K><<<grid, 256, SwaWide8CompactBytes, cudaStreamPerThread>>>(args...);
                CheckLaunch();
                return true;
            }
            if (plan == PackedSwaVariant::Wide8) {
                const dim3 grid(groups.count, kvHeads);
                if (overlapQkv) return fastllm::cuda_launch::Launch<PackedSwaVerify8<K>>(
                    grid, dim3(512), SwaWide8Bytes, cudaStreamPerThread, args...);
                PackedSwaVerify8<K><<<grid, 512, SwaWide8Bytes, cudaStreamPerThread>>>(args...);
                CheckLaunch();
                return true;
            }
            if (plan == PackedSwaVariant::Paired) {
                const dim3 grid((groups.maxWidth + 1) / 2, kvHeads, groups.count);
                if (overlapQkv) return fastllm::cuda_launch::Launch<PackedSwaVerifyPairs<K>>(
                    grid, dim3(256), SwaPairBytes, cudaStreamPerThread, args...);
                PackedSwaVerifyPairs<K><<<grid, 256, SwaPairBytes, cudaStreamPerThread>>>(args...);
                CheckLaunch();
                return true;
            }
        }
        if (FP8 && plan == PackedSwaVariant::Compact) {
            const dim3 grid(groups.maxWidth, kvHeads, groups.count);
            if (overlapQkv) return fastllm::cuda_launch::Launch<BlackwellPackedSwaVerify<true,true,K>>(
                grid, dim3(512), SwaCompactBytes, cudaStreamPerThread, args...);
            BlackwellPackedSwaVerify<true,true,K><<<grid, 512, SwaCompactBytes, cudaStreamPerThread>>>(args...);
            CheckLaunch();
            return true;
        }
        if (overlapQkv) {
            // The helper also checks the compiled PTX when a newer GPU uses a compatibility cubin.
            return fastllm::cuda_launch::Launch<BlackwellPackedSwaVerify<FP8,false,K>>(
                dim3(groups.maxWidth, kvHeads, groups.count), dim3(256), shared, cudaStreamPerThread, args...);
        }
        BlackwellPackedSwaVerify<FP8,false,K><<<dim3(groups.maxWidth, kvHeads, groups.count), 256, shared, cudaStreamPerThread>>>(args...);
        CheckLaunch();
        return true;
    };
    auto run = [&](auto fp8, auto kv) { return launch(fp8, kv, (const BF16 *)qkv.cudaData,
        (const float *)positions.cudaData, (const int *)live.cudaData, binding.cache, bindingStride,
        sink.dims.empty() ? nullptr : (const float *)sink.cudaData, theta, __float2bfloat16_rn(valueScale),
        packed, (BF16 *)attention.cudaData, groups); };
    if (kvHeads == 1) return binding.key->dataType == FP8_E4M3 ? run(std::true_type{}, std::integral_constant<int, 1>{})
                                                              : run(std::false_type{}, std::integral_constant<int, 1>{});
    return binding.key->dataType == FP8_E4M3 ? run(std::true_type{}, std::integral_constant<int, 8>{})
                                             : run(std::false_type{}, std::integral_constant<int, 8>{});
#else
    return false;
#endif
}


bool FastllmCudaTryPackedSwaVerify(const fastllm::Data &qkv, const fastllm::Data &positions,
        const fastllm::Data &live, const FastllmNaiveRopeCacheRow &binding, const fastllm::Data &sink,
        int heads, int kvHeads, float theta, float valueScale, FastllmMxfp8Activation packed,
        fastllm::Data &attention, bool overlapQkv) {
    if (FastllmCudaRuntimeArch() == 100 || FastllmCudaRuntimeArch() == 103)
        return FastllmCudaTryPackedSwaVerify(qkv, positions, live, binding, sink, heads, kvHeads, theta,
            valueScale, packed, attention, overlapQkv, packed.rows);
    return FastllmCudaTryPackedSwaVerify(qkv, positions, live, &binding, sink, heads, kvHeads, theta,
        valueScale, packed, attention, overlapQkv, nullptr, 1);
}

bool FastllmCudaTryPackedSwaVerify(const fastllm::Data &qkv, const fastllm::Data &positions,
        const fastllm::Data &live, const FastllmNaiveRopeCacheRow *bindings, const fastllm::Data &sink,
        int heads, int kvHeads, float theta, float valueScale, FastllmMxfp8Activation packed,
        fastllm::Data &attention, bool overlapQkv, const int *requestLengths, int owners) {
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && !defined(USE_ROCM) && CUDART_VERSION >= 12080 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    const int rows = packed.rows;
    if (!bindings || rows < 1 || rows > 128 || owners < 1 || owners > rows || (owners > 1 && (!requestLengths || arch != 90)))
        return false;
    const auto &binding = bindings[0];
    if ((arch != 90 && arch != 100 && arch != 103 && arch != 120) || heads != 64 || kvHeads != 8 ||
        (arch != 90 && rows < 2) ||
        !packed.Matches(rows, heads * 128) || !binding.cache || binding.verifyOffset != 0 ||
        binding.indexKey || !binding.key || !binding.value || !std::isfinite(theta) || theta <= 0 ||
        !std::isfinite(valueScale)) return false;
    const int device = FastllmCudaGetDevice();
    auto resident = [&](const Data &d, DataType type) {
        return d.dataDevice == CUDA && d.dataDeviceIds == std::vector<int>{device} && d.dataType == type &&
               d.cudaData && (reinterpret_cast<uintptr_t>(d.cudaData) & 15) == 0;
    };
    const auto kvType = binding.key->dataType;
    if (kvType != BFLOAT16 && !((arch == 90 || arch == 120) && kvType == FP8_E4M3)) return false;
    auto ring = [&](const Data &d, int width, int requestRows) {
        const auto &capacity = d.expansionDims.empty() ? d.dims : d.expansionDims;
        return resident(d, kvType) && !d.isPagedKVCache && capacity.size() == 3 && capacity[0] == 1 &&
            capacity[1] >= 128 + requestRows && capacity[2] == width && d.strides.size() == 3 &&
            d.strides[1] == width && d.strides[2] == 1;
    };
    int maxRequestRows = 0, offset = 0;
    SwaVerifyBindings<128> tables{};
    for (int i = 0; i < owners; ++i) {
        const int n = requestLengths ? requestLengths[i] : rows;
        if (n < 1 || n > 8 || n > rows - offset) return false;
        const auto &b = bindings[offset];
        if (!b.cache || b.verifyOffset || b.indexKey || !b.key || !b.value ||
            !ring(*b.key, kvHeads * 192, n) || !ring(*b.value, kvHeads * 128, n)) return false;
        tables.owner[i] = b.cache;
        if (requestLengths) {
            for (int j = 1; j < n; ++j) {
                const auto &other = bindings[offset + j];
                if (other.cache != b.cache || other.verifyOffset != j || other.key != b.key || other.value != b.value) return false;
            }
        }
        offset += n;
        tables.offsets[i + 1] = offset;
        maxRequestRows = std::max(maxRequestRows, n);
    }
    if (offset != rows) return false;
    const int width = (heads + kvHeads) * 192 + kvHeads * 128;
    if (!resident(qkv, BFLOAT16) || qkv.dims != std::vector<int>({1, rows, width}) ||
        qkv.strides[1] != width || qkv.strides[2] != 1 ||
        !resident(positions, FLOAT32) || positions.Count(0) != rows ||
        !resident(live, INT32) || live.Count(0) != rows ||
        (!sink.dims.empty() && (!resident(sink, FLOAT32) || sink.Count(0) != heads))) return false;
    auto launchGroup = [&](auto teamCount, auto bindings, int tileCount, auto format, auto groupSize) {
        constexpr int group = decltype(groupSize)::value, teams = decltype(teamCount)::value;
        constexpr auto kernel = PackedSwaVerifyFour<group, teams, decltype(bindings), decltype(format)::value>;
        constexpr size_t bytes = naive_prefill_mma::SwaQueryStorage<group, decltype(format)::value && group != 8>::VerifyBytes();
        if (!BulkKernelSupported(kernel, bytes, 90)) return false;
        Output(attention, BFLOAT16, {1, rows, heads * 128});
        auto run = [&](auto... args) {
            const dim3 grid(tileCount, kvHeads);
            if (overlapQkv)
                return fastllm::cuda_launch::Launch<kernel>(grid, dim3(256 * teams), bytes, cudaStreamPerThread, args...);
            kernel<<<grid, 256 * teams, bytes, cudaStreamPerThread>>>(args...);
            CheckLaunch();
            return true;
        };
        return run((const BF16 *)qkv.cudaData, (const float *)positions.cudaData, (const int *)live.cudaData,
                   bindings, sink.dims.empty() ? nullptr : (const float *)sink.cudaData, theta,
                   __float2bfloat16_rn(valueScale), packed, (BF16 *)attention.cudaData);
    };
    if (rows > 16) {
        using Four = std::integral_constant<int, 4>;
        using Eight = std::integral_constant<int, 8>;
        // Eight queries per block reuse more history but lengthen each wave.
        // Use them when two waves of four-query blocks collapse into one.
        bool wideFp8 = false, singleTeam = false;
        if (kvType == FP8_E4M3) {
            int fourQueryTiles = 0;
            for (int i = 0; i < owners; ++i)
                fourQueryTiles += (tables.offsets[i + 1] - tables.offsets[i] + 3) / 4;
            const int sms = std::max(1, DeviceSMCount());
            auto waves = [&](int tiles) { return (tiles * kvHeads + sms - 1) / sms; };
            const int fourWaves = waves(fourQueryTiles), eightWaves = waves(owners);
            wideFp8 = fourWaves >= 2 * eightWaves;
            // Equal multi-wave grids cannot save a launch wave by grouping
            // eight rows. A smaller block frees resources for the tail CTAs.
            singleTeam = fourWaves > 1 && fourWaves == eightWaves;
        }
        const int queriesPerTile = wideFp8 ? 8 : 4;
        SwaVerifyGroups groups{};
        int tileCount = 0;
        for (int i = 0; i < owners; ++i) {
            const int first = tables.offsets[i], length = tables.offsets[i + 1] - first;
            for (int q = 0; q < length; q += queriesPerTile)
                groups.tiles[tileCount++] = {tables.owner[i], uint8_t(first), uint8_t(q),
                                             uint8_t(std::min(queriesPerTile, length - q)), uint8_t(length)};
        }
        if (kvType == FP8_E4M3) {
            if (wideFp8) return launchGroup(Four{}, groups, tileCount, std::true_type{}, Eight{});
            if (singleTeam) return launchGroup(std::integral_constant<int, 1>{}, groups, tileCount, std::true_type{}, Four{});
            return launchGroup(Four{}, groups, tileCount, std::true_type{}, Four{});
        }
        if (rows > 32)
            return launchGroup(std::integral_constant<int, 1>{}, groups, tileCount, std::false_type{}, Four{});
        return launchGroup(std::integral_constant<int, 2>{}, groups, tileCount, std::false_type{}, Four{});
    }
    // With PDL, the projections and verifier share SMs. Reserve the original
    // block footprint so waiting verifier blocks do not crowd out the GEMMs.
    const size_t shared = arch == 90 && kvType == FP8_E4M3 && !overlapQkv
        ? naive_prefill_mma::SwaQueryStorage<1, true>::VerifyBytes()
        : naive_prefill_mma::SwaQueryStorage<1>::VerifyBytes();
    SwaVerifyBindings<16> rowBindings{};
    std::copy_n(tables.owner, owners, rowBindings.owner);
    std::copy_n(tables.offsets, owners + 1, rowBindings.offsets);
    auto launch = [&](auto format) {
        constexpr auto kernel = PackedSwaVerify<decltype(format)::value, decltype(rowBindings)>;
        if (!BulkKernelSupported(kernel, shared, 80)) return false;
        Output(attention, BFLOAT16, {1, rows, heads * 128});
        auto run = [&](auto... args) {
            if (overlapQkv)
                return fastllm::cuda_launch::Launch<kernel>(dim3(maxRequestRows, kvHeads, owners), dim3(256), shared, cudaStreamPerThread, args...);
            kernel<<<dim3(maxRequestRows, kvHeads, owners), 256, shared, cudaStreamPerThread>>>(args...);
            CheckLaunch();
            return true;
        };
        return run((const BF16 *)qkv.cudaData, (const float *)positions.cudaData, (const int *)live.cudaData,
            rowBindings, sink.dims.empty() ? nullptr : (const float *)sink.cudaData, theta,
            __float2bfloat16_rn(valueScale), packed, (BF16 *)attention.cudaData);
    };
    return kvType == FP8_E4M3 ? launch(std::true_type{}) : launch(std::false_type{});
#else
    return false;
#endif
}

#include "naive-n05-dp-dsa32.cuh"

void FastllmCudaNaiveBatchSWADecode(const fastllm::Data &query,
        const fastllm::Data &sink, const std::vector<FastllmNaiveSWARow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads,
        fastllm::Data &output) {
    FastllmCudaNaiveBatchSWADecode(query, sink, rows, liveKeys, heads, kvHeads, output, nullptr);
}
void FastllmCudaNaiveBatchSWADecode(const fastllm::Data &query,
        const fastllm::Data &sink, const std::vector<FastllmNaiveSWARow> &rows,
        const fastllm::Data &liveKeys, int heads, int kvHeads,
        fastllm::Data &output, FastllmMxfp8Activation *packed) {
    const FastllmMxfp8Activation target = packed ? *packed : FastllmMxfp8Activation{};
    if (packed) *packed = {};
    using namespace fastllm;
    AssertInFastLLM(!rows.empty() && heads > 0 && kvHeads > 0 && heads % kvHeads == 0 &&
        query.dataType == BFLOAT16 && query.dims == std::vector<int>({1, (int)rows.size(), heads * kSwaQkDim}) &&
        (liveKeys.dims.empty() || (liveKeys.dataType == INT32 && liveKeys.Count(0) == rows.size())),
        "Invalid batched SWA decode shape.");
    Output(output, BFLOAT16, {1, (int)rows.size(), heads * kSwaValueDim});
    const bool ringRows = std::all_of(rows.begin(), rows.end(),
        [](const FastllmNaiveSWARow &r) { return r.ring; });
    // Reuse the BF16 ring core for causal candidate rows. Descriptor
    // chunks carry per-row request bindings instead of assuming adjacent
    // request tables; inactive padded rows return before touching KV.
    // Small verification workloads avoid the larger query-reuse pipeline.
    // Keep that pipeline for wider heads/batches, where its parallelism wins.
    if (NaiveSwaCoreEnabled() && FastllmCudaRuntimeArch() == 103 && ringRows &&
        rows.size() < 32 &&
        ((heads == 8 && kvHeads == 1) || (heads == 16 && kvHeads == 2) ||
         (heads == 32 && kvHeads == 4)) &&
        std::any_of(rows.begin(), rows.end(), [](const auto &r) { return r.verifyOffset >= 0; })) {
        bool supported = true;
        for (const auto &r : rows)
            supported = supported && !r.fp8 && r.verifyOffset < 8 && r.key && r.value &&
                ((reinterpret_cast<uintptr_t>(r.key) | reinterpret_cast<uintptr_t>(r.value)) & 15) == 0;
        if (supported) {
            for (int first = 0; first < (int)rows.size(); first += kSwaBatchLimit) {
                const int count = std::min(kSwaBatchLimit, (int)rows.size() - first);
                BatchSwaKeys bindings{};
                std::copy_n(rows.begin() + first, count, bindings.rows);
                bindings.length = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + first;
                // Select by query/head work, independent of request or draft
                // count. Wider tiles reuse QK/softmax; Tensor Core PV uses the
                // same BF16 inputs with a different FP32 accumulation order.
                const int work = heads * count;
                const int tile = work <= 72 ? 64 : 128;
                const int threads = work <= 288 ? 1024 : 512;
                auto kernel = tile == 64 ? NaiveSwaAttentionBf16<1024, 64, true, BatchSwaKeys, true>
                    : threads == 1024 ? NaiveSwaAttentionBf16<1024, 128, true, BatchSwaKeys, true>
                    : NaiveSwaAttentionBf16<512, 128, true, BatchSwaKeys, true>;
                kernel<<<dim3(heads, count, 128 / tile), threads>>>(
                    (const BF16 *)query.cudaData + (size_t)first * heads * kSwaQkDim, nullptr, nullptr,
                    sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
                    (BF16 *)output.cudaData + (size_t)first * heads * kSwaValueDim,
                    nullptr, heads, kvHeads, bindings);
            }
            CheckLaunch(); return;
        }
    }
    if (ringRows && rows.size() <= 32 && FastllmCudaRuntimeArch() == 90 && (heads / kvHeads) % 8 == 0 &&
        !rows.empty() && rows.front().fp8 && !target.values) {
        std::vector<FastllmNaiveDSARow> descriptors(rows.size());
        bool aligned = true;
        for (int i = 0; i < (int)rows.size(); ++i) {
            auto &r = descriptors[i];
            r.key = rows[i].key; r.value = rows[i].value; r.cache = rows[i].cache; r.fp8 = rows[i].fp8;
            r.liveKeys = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + i;
            r.length = rows[i].length; r.verifyOffset = rows[i].verifyOffset;
            r.capacity = kSwaWindow; r.keyStride = kvHeads * kSwaQkDim;
            aligned = aligned && r.fp8 && r.key && r.value && (uintptr_t)r.key % 16 == 0 && (uintptr_t)r.value % 16 == 0;
        }
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        if (aligned && CompactFp8SwaSmall(query, bias, descriptors, heads, kvHeads, output, target)) {
            CheckLaunch(); return;
        }
    }
    if (ringRows && rows.size() >= 32 && (heads / kvHeads) % 8 == 0) {
        std::vector<FastllmNaiveDSARow> descriptors(rows.size());
        bool aligned = true;
        for (int i = 0; i < (int)rows.size(); ++i) {
            auto &r = descriptors[i];
            r.key = rows[i].key; r.value = rows[i].value; r.cache = rows[i].cache; r.fp8 = rows[i].fp8;
            r.liveKeys = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + i;
            r.length = rows[i].length; r.verifyOffset = rows[i].verifyOffset;
            r.capacity = kSwaWindow; r.keyStride = kvHeads * kSwaQkDim;
            aligned = aligned && r.key && r.value && (uintptr_t)r.key % 16 == 0 && (uintptr_t)r.value % 16 == 0;
        }
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        // Small BF16 query grids are latency limited: grouping four rows
        // strands most SMs. Independent query CTAs retain the same BF16 MMA
        // boundaries and allow more requests/heads to execute concurrently.
        const bool independent = FastllmCudaRuntimeArch() == 103 && !rows.front().fp8 &&
            rows.size() * size_t(heads / 8) <= 256;
        if (aligned && ((independent && BulkAttention<128, true>(query, bias, descriptors, heads, kvHeads, output)) ||
                        VerifySwaQueryReuse(query, bias, descriptors, heads, kvHeads, output, target, packed) ||
                        (!independent && BulkAttention<128, true>(query, bias, descriptors, heads, kvHeads, output)))) {
            CheckLaunch(); return;
        }
    }
    // Preserve the tuned ring kernel when startup serving uses a batch binding
    // table, including batch one. Cache pointers are read by the GPU, so request
    // replacement/compaction does not require recapturing this graph.
    const int ringArch = FastllmCudaRuntimeArch();
    const bool sm120Wide = ringArch == 120 && rows.size() == 1 && heads == 64 && kvHeads == 8;
    const bool sm103Ring = ringArch == 103 && ((heads == 8 && kvHeads == 1) ||
        (heads == 16 && kvHeads == 2) || (heads == 32 && kvHeads == 4));
    if (NaiveSwaCoreEnabled() && (sm120Wide || sm103Ring) && ringRows &&
        !liveKeys.dims.empty() && rows.front().cache) {
        bool supported = true;
        const auto *table = rows.front().cache;
        for (size_t row = 0; row < rows.size(); ++row) {
            const auto &r = rows[row];
            supported = supported && !r.fp8 && r.verifyOffset < 0 &&
                r.cache == table + row * 4 && r.key && r.value &&
                ((reinterpret_cast<uintptr_t>(r.key) | reinterpret_cast<uintptr_t>(r.value)) & 15) == 0;
        }
        if (supported) {
            // At 64 heads the full V tile avoids repeating QK and softmax. Both
            // variants keep the slot-ordered FP32 accumulation before BF16 output.
            auto kernel = sm120Wide ? NaiveSwaAttentionBf16<1024, 128, true>
                                    : NaiveSwaAttentionBf16<1024, 32, true>;
            kernel<<<dim3(heads, rows.size(), sm120Wide ? 1 : 4), 1024>>>(
                (const BF16 *)query.cudaData, nullptr, nullptr,
                sink.dims.empty() ? nullptr : (const float *)sink.cudaData,
                (BF16 *)output.cudaData, (const int *)liveKeys.cudaData, heads, kvHeads, table);
            CheckLaunch(); return;
        }
    }
    if (ringRows && rows.size() < 32 && rows.size() * heads >= (ringArch == 90 ? 256 : 512) && (heads / kvHeads) % 8 == 0 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &r) {
            return r.key && r.value && (uintptr_t)r.key % 16 == 0 && (uintptr_t)r.value % 16 == 0;
        }) && BulkKernelSupported(naive_attention_small::Swa, sizeof(naive_attention_small::SwaStorage), 90)) {
        FastllmNaiveDSABatch descriptors{};
        for (int i = 0; i < (int)rows.size(); ++i) {
            auto &r = descriptors.rows[i];
            r.key = rows[i].key; r.value = rows[i].value; r.cache = rows[i].cache; r.fp8 = rows[i].fp8;
            r.liveKeys = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + i;
            r.length = rows[i].length; r.verifyOffset = rows[i].verifyOffset;
            r.capacity = kSwaWindow; r.keyStride = kvHeads * kSwaQkDim;
        }
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        naive_attention_small::Swa<<<dim3(rows.size(), heads / 8), 256,
                                    sizeof(naive_attention_small::SwaStorage)>>>(
            (const BF16 *)query.cudaData, descriptors, bias, (BF16 *)output.cudaData, heads, kvHeads);
        CheckLaunch(); return;
    }
    if (ringRows && rows.size() * heads >= 256 && (heads / kvHeads) % 4 == 0 &&
        std::all_of(rows.begin(), rows.end(), [](const auto &r) {
            return r.key && r.value && (uintptr_t)r.key % 16 == 0 && (uintptr_t)r.value % 16 == 0;
        }) && BulkKernelSupported(GroupedSwaDecode<4>, sizeof(GroupedSwaStorage<4>), 70)) {
        const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        for (int first = 0; first < (int)rows.size(); first += kSwaBatchLimit) {
            const int count = std::min(kSwaBatchLimit, (int)rows.size() - first);
            BatchSwaKeys descriptors{};
            std::copy_n(rows.begin() + first, count, descriptors.rows);
            descriptors.length = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + first;
            GroupedSwaDecode<4><<<dim3(heads / 4, count), 512, sizeof(GroupedSwaStorage<4>)>>>(
                (const BF16 *)query.cudaData + (size_t)first * heads * kSwaQkDim, bias,
                (BF16 *)output.cudaData + (size_t)first * heads * kSwaValueDim,
                heads, kvHeads, descriptors);
        }
        CheckLaunch(); return;
    }
    // Compute all output columns in one CTA instead of repeating QK and
    // softmax for four column tiles. Arithmetic within each output is unchanged.
    // Select by the work in one descriptor chunk, not request count or draft
    // length. Keep narrow tiles when too few query/head pairs can fill the GPU.
    const auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    for (int first = 0; first < (int)rows.size(); first += kSwaBatchLimit) {
        const int count = std::min(kSwaBatchLimit, (int)rows.size() - first);
        const int64_t work = (int64_t)heads * count;
        const bool wideTile = WideSwaOutputTile(work);
        const int outputTile = wideTile ? 128 : kSwaOutputTile;
        const int threads = wideTile ? ((work > 128 || ringArch == 90) ? 512 : 1024)
            : (heads == 8 || heads == 16 ? 1024 : kSwaThreads);
        auto kernel = wideTile
            ? (threads == 512
                ? AttentionShortDecode<kSwaWindow, BatchSwaKeys, false, 512, 128, true>
                : AttentionShortDecode<kSwaWindow, BatchSwaKeys, false, 1024, 128, true>)
            : (threads == 1024
                ? AttentionShortDecode<kSwaWindow, BatchSwaKeys, false, 1024, kSwaOutputTile, true>
                : AttentionShortDecode<kSwaWindow, BatchSwaKeys, false, kSwaThreads, kSwaOutputTile, true>);
        BatchSwaKeys keys{};
        std::copy_n(rows.begin() + first, count, keys.rows);
        keys.length = liveKeys.dims.empty() ? nullptr : (const int *)liveKeys.cudaData + first;
        if (target.Matches(1, heads * kSwaValueDim) && rows.size() == 1 &&
            rows.front().ring && rows.front().verifyOffset < 0 && threads == kSwaThreads && !wideTile) {
            PackedSwaKeys bound{rows.front(), keys.length, target};
            AttentionShortDecode<kSwaWindow, PackedSwaKeys, false, kSwaThreads, kSwaOutputTile, true>
                <<<dim3(heads, count, kSwaValueDim / kSwaOutputTile), kSwaThreads>>>(
                (const BF16 *)query.cudaData, nullptr, nullptr, bias, (BF16 *)output.cudaData,
                heads, kvHeads, kvHeads * kSwaQkDim, bound);
            *packed = target;
            CheckLaunch(); return;
        }
        kernel<<<dim3(heads, count, kSwaValueDim / outputTile), threads>>>(
            (const BF16 *)query.cudaData + (size_t)first * heads * kSwaQkDim,
            nullptr, nullptr, bias, (BF16 *)output.cudaData + (size_t)first * heads * kSwaValueDim,
            heads, kvHeads, kvHeads * kSwaQkDim, keys);
    }
    CheckLaunch();
}

void FastllmCudaNaiveDecodeAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const fastllm::Data &sink,
        const fastllm::Data &liveKeys, int capacity, int heads, int kvHeads,
        int dim, int valueDim, int window,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool ring) {
    using namespace fastllm;
    AssertInFastLLM(!ring || (window == kSwaWindow && dim == kSwaQkDim && valueDim == kSwaValueDim),
                   "Unsupported SWA ring attention shape.");
    DecodeKeys keys{(const int *)liveKeys.cudaData, window};
    auto *q = (const BF16 *)query.cudaData;
    FastllmNaiveKV k(key);
    FastllmNaiveKV v(value);
    auto *selected = indices.dims.empty() ? nullptr : (const int *)indices.cudaData;
    auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
    Output(output, BFLOAT16, {1, 1, heads * valueDim});
    auto *out = (BF16 *)output.cudaData;
    if (dim == kSwaQkDim && valueDim == kSwaValueDim &&
        (window == kSwaWindow || (!window && !selected && capacity > 0 && capacity <= 256))) {
        // Bound the live length to the capacity captured for this graph.
        DecodeKeys shortKeys{(const int *)liveKeys.cudaData, window ? window : capacity};
        LaunchShortAttention<false>(q, k, v, bias, out, 1, heads, kvHeads,
            key.dims[2], shortKeys, window != 0, ring);
    } else if (window || capacity <= 256) {
        int count = window ? window : capacity;
        AttentionShort<<<heads, 256>>>(q, k, v, selected, bias, out, heads, kvHeads,
            dim, valueDim, key.dims[2], keys, count, count - 1, window, true);
    } else {
        int count = selected ? kDecodePVKeys : capacity;
        Output(scratch.attentionScores, FLOAT32, {heads, count});
        auto *scores = (float *)scratch.attentionScores.cudaData;
        if (!selected) {
            // Keep the live row stride and exact eager softmax reduction tree.
            AttentionScores<<<dim3(heads, 1, (capacity + 63) / 64), 256>>>(
                q, k, selected, scores, heads, kvHeads, dim, key.dims[2],
                keys, keys, capacity - 1, 0, true);
            AttentionSoftmax<<<heads, 256>>>(scores, bias, heads, keys);
            if (valueDim == 128 && heads <= 16 && capacity <= 2048 &&
                FastllmCudaRuntimeArch() == 90) {
                AttentionValuesDecodeDense<8><<<dim3(heads, 16), 128>>>(
                    scores, v, out, (const int *)liveKeys.cudaData, capacity, heads, kvHeads);
            } else {
                AttentionValuesTiled<<<dim3(heads, 1, (valueDim + 31) / 32), 256>>>(
                    scores, v, selected, out, heads, kvHeads, valueDim,
                    keys, keys, capacity - 1, 0, true);
            }
        } else {
            bool split = heads >= 4 && valueDim == kDecodePVValueDim;
            bool grouped = heads % kvHeads == 0 && (heads / kvHeads) % 4 == 0;
            bool shared = grouped && (heads / kvHeads) % kDecodeSharedHeads == 0;
            if (shared && dim == kDecodeQkDim && key.dims[2] % 8 == 0 && (size_t)k.base % 16 == 0) {
                AttentionScoresDecodeShared<<<dim3(heads / kDecodeSharedHeads, count / kDecodeQkKeyTile), kDecodeSharedThreads>>>(
                    q, k, selected, scores, heads, kvHeads, dim, key.dims[2], keys, count, capacity - 1, true);
            } else if (grouped && dim <= kDecodeQkDim) {
                AttentionScoresDecodeGrouped<4, kDecodeQkDim><<<dim3(heads / 4, count / 32), 128>>>(
                    q, k, selected, scores, heads, kvHeads, dim, key.dims[2], keys, count, capacity - 1, true);
            } else {
                AttentionScores<<<dim3(heads, 1, count / 64), 256>>>(q, k, selected, scores,
                    heads, kvHeads, dim, key.dims[2], keys, count, capacity - 1, 0, true);
            }
            if (shared) AttentionSoftmaxDecode<<<heads, kDecodeSharedThreads>>>(scores, bias);
            else AttentionSoftmax<<<heads, 256>>>(scores, bias, heads, count);
            if (split) {
                Output(scratch.attentionPartial, FLOAT32, {heads, kDecodePVParts, valueDim});
                auto *partial = (float *)scratch.attentionPartial.cudaData;
                if (shared && (size_t)v.base % 16 == 0) {
                    AttentionValuesDecodeShared<<<dim3(heads / kDecodeSharedHeads, kDecodePVParts, 2), kDecodeSharedThreads>>>(
                        scores, v, selected, partial, heads, kvHeads, keys, capacity - 1, true);
                } else if (grouped) {
                    AttentionValuesDecodeGrouped<4><<<dim3(heads / 4, kDecodePVParts), kDecodePVValueDim>>>(
                        scores, v, selected, partial, heads, kvHeads, keys, capacity - 1, true);
                } else {
                    AttentionValuesDecodePartial<<<dim3(heads, kDecodePVParts), kDecodePVValueDim>>>(
                        scores, v, selected, partial, heads, kvHeads, keys, capacity - 1, true);
                }
                AttentionValuesDecodeReduce<<<(heads * valueDim + 255) / 256, 256>>>(partial, out, heads);
            } else {
                AttentionValuesTiled<<<dim3(heads, 1, (valueDim + 31) / 32), 256>>>(scores, v,
                    selected, out, heads, kvHeads, valueDim, keys, count, capacity - 1, 0, true);
            }
        }
    }
    CheckLaunch();
}

void FastllmCudaNaiveAppendVerifyCache(fastllm::Data &key, fastllm::Data &value,
        const fastllm::Data &newKey, const fastllm::Data &newValue,
        const fastllm::Data &liveKeys, int window, bool ringVerify) {
    const int kc = key.dims[2], vc = value.dims[2], rows = newKey.dims[1];
    if (key.dataType == fastllm::FP4_E2M1) {
        fastllm::AssertInFastLLM(value.dataType == key.dataType && !window && !ringVerify &&
            liveKeys.dataType == fastllm::INT32 && liveKeys.cudaData && liveKeys.Count(0) == rows,
            "FP4 target verification requires one device length per DSA query.");
        NaivePagedWrite(key, newKey, 0, &liveKeys, nullptr, true);
        NaivePagedWrite(value, newValue, 0, &liveKeys, nullptr, true);
        return;
    }
    if (key.kvCacheFp8Indexer) {
        WriteIndexerCache<<<rows, 128>>>(FastllmNaiveKV(key), (const BF16 *)newKey.cudaData,
            kc, 0, (const int *)liveKeys.cudaData, FastllmNaiveKV(value), (const BF16 *)newValue.cudaData, vc);
        CheckLaunch();
        return;
    }
    AppendVerifyKV<<<dim3((kc + vc + 255) / 256, rows), 256>>>({key.cudaData, key.dataType == fastllm::FP8_E4M3},
        {value.cudaData, value.dataType == fastllm::FP8_E4M3}, (const BF16 *)newKey.cudaData,
        (const BF16 *)newValue.cudaData, (const int *)liveKeys.cudaData, kc, vc, window, ringVerify);
    CheckLaunch();
}

namespace {
__global__ void DraftEmbedding(const float *ids, int step, const BF16 *weight,
                               BF16 *latent, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) latent[col] = weight[(size_t)(int)ids[step] * width + col];
}

__device__ void Top1WarpMax(float &score, int &id) {
    for (int offset = 16; offset; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, score, offset);
        int otherId = __shfl_down_sync(0xffffffffu, id, offset);
        if ((threadIdx.x & 31) + offset < 32 && FastllmNaiveTop1Better(other, otherId, score, id)) {
            score = other; id = otherId;
        }
    }
}
__device__ void Top1BlockMax(float &score, int &id) {
    __shared__ float scores[8];
    __shared__ int ids[8];
    Top1WarpMax(score, id);
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (!lane) { scores[warp] = score; ids[warp] = id; }
    __syncthreads();
    if (!warp) {
        score = lane < 8 ? scores[lane] : -INFINITY;
        id = lane < 8 ? ids[lane] : INT_MAX;
        Top1WarpMax(score, id);
    }
}
__global__ void DraftSamplingLogits(const BF16 *base, const BF16 *bias,
        const uint32_t *mask, float *output, int vocab, int step = 0, int steps = 1) {
    base += ((size_t)blockIdx.y * steps + step) * vocab;
    bias += (size_t)blockIdx.y * vocab;
    mask += (size_t)blockIdx.y * ((vocab + 31) / 32);
    output += (size_t)blockIdx.y * vocab;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab)
        output[i] = (mask[i / 32] & (uint32_t(1) << (i % 32)))
            ? RoundBF16((float)base[i] + (float)bias[i]) : -INFINITY;
}

__global__ void DraftArgmaxPartial(const BF16 *base, const BF16 *bias,
                                  float2 *partial, int vocab) {
    float best = -INFINITY;
    int bestId = INT_MAX;
    for (int i = blockIdx.x * 1024 + threadIdx.x;
         i < min((int)(blockIdx.x + 1) * 1024, vocab); i += 256) {
        float score = RoundBF16(__bfloat162float(base[i]) + __bfloat162float(bias[i]));
        // Like the original per-lane scan, ignore NaN and -infinity.
        if (score > -INFINITY && FastllmNaiveTop1Better(score, i, best, bestId)) {
            best = score; bestId = i;
        }
    }
    Top1BlockMax(best, bestId);
    if (!threadIdx.x) partial[blockIdx.x] = make_float2((float)bestId, best);
}
__global__ void DraftArgmaxFinish(const float2 *partial, int count,
                                 float *ids, int step) {
    float best = -INFINITY;
    int bestId = INT_MAX;
    for (int i = threadIdx.x; i < count; i += 256) {
        float2 item = partial[i];
        // INT_MAX is not exactly representable as float; empty tiles use
        // their score to avoid converting that sentinel back to int.
        if (item.y > -INFINITY && FastllmNaiveTop1Better(item.y, (int)item.x, best, bestId)) {
            best = item.y; bestId = (int)item.x;
        }
    }
    Top1BlockMax(best, bestId);
    if (!threadIdx.x) ids[step + 1] = bestId == INT_MAX ? 0.0f : (float)bestId;
}

__global__ void LogitsTop1Partial(const float *logits, float2 *partial, int vocab, int offset) {
    float best = -INFINITY;
    int bestId = INT_MAX;
    for (int i = blockIdx.x * 1024 + threadIdx.x;
         i < min((int)(blockIdx.x + 1) * 1024, vocab); i += 256) {
        float score = logits[(size_t)blockIdx.y * vocab + i];
        int id = offset + i;
        if (score > -INFINITY && FastllmNaiveTop1Better(score, id, best, bestId)) {
            best = score; bestId = id;
        }
    }
    Top1BlockMax(best, bestId);
    if (!threadIdx.x)
        partial[(size_t)blockIdx.y * gridDim.x + blockIdx.x] =
            make_float2(bestId == INT_MAX ? -1.0f : (float)bestId, best);
}
__global__ void LogitsTop1Finish(const float2 *partial, float2 *output, int count, float emptyId) {
    float best = -INFINITY;
    int bestId = INT_MAX;
    for (int i = threadIdx.x; i < count; i += 256) {
        float2 item = partial[(size_t)blockIdx.x * count + i];
        if (item.y > -INFINITY && FastllmNaiveTop1Better(item.y, (int)item.x, best, bestId)) {
            best = item.y; bestId = (int)item.x;
        }
    }
    Top1BlockMax(best, bestId);
    if (!threadIdx.x)
        output[blockIdx.x] = make_float2(bestId == INT_MAX ? emptyId : (float)bestId, best);
}
// A tile sorts 1024 scores, retaining only its first K. The second stage
// merges sorted tile heads; no vocabulary-sized host transfer or allocation.
__global__ void LogitsTopKPartial(const float *logits, float2 *partial,
                                  int vocab, int offset, int count, float scale) {
    using Sort = cub::BlockRadixSort<unsigned long long, 256, 4>;
    __shared__ typename Sort::TempStorage storage;
    unsigned long long keys[4];
    for (int j = 0; j < 4; ++j) {
        int column = blockIdx.x * 1024 + threadIdx.x * 4 + j;
        keys[j] = 0;
        if (column < vocab) {
            float value = logits[(size_t)blockIdx.y * vocab + column] * scale;
            // Canonicalize signed zero for the CPU sampler's equality rule.
            unsigned bits = __float_as_uint(value == 0 ? 0.0f : value);
            unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (!isnan(value))
                keys[j] = ((unsigned long long)ordered << 32) | (0xffffffffu - (offset + column));
        }
    }
    Sort(storage).SortDescending(keys);
    for (int j = 0; j < 4; ++j) {
        int index = threadIdx.x * 4 + j;
        if (index < count) {
            auto key = keys[j];
            unsigned ordered = key >> 32;
            unsigned bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
            partial[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * count + index] =
                key ? make_float2((float)(0xffffffffu - (unsigned)key), __uint_as_float(bits)) :
                      make_float2(-1.0f, -INFINITY);
        }
    }
}
__device__ bool SamplingBetter(float score, int id, float best, int bestId) {
    return score > best || (score == best && id < bestId);
}
__global__ void LogitsTopKFinish(const float2 *partial, float2 *output, int blocks, int count) {
    // Each lane owns one sorted tile. 256 tiles cover vocabularies up to 262144.
    __shared__ float scores[8];
    __shared__ int ids[8];
    __shared__ int winner;
    int head = 0, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float2 *tile = partial + ((size_t)blockIdx.x * blocks + threadIdx.x) * count;
    for (int k = 0; k < count; ++k) {
        float2 value = threadIdx.x < blocks && head < count ? tile[head] : make_float2(-1, -INFINITY);
        float score = value.y;
        int id = value.x >= 0 ? (int)value.x : INT_MAX;
        for (int delta = 16; delta; delta >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, score, delta);
            int otherId = __shfl_down_sync(0xffffffffu, id, delta);
            if (lane + delta < 32 && SamplingBetter(other, otherId, score, id)) { score = other; id = otherId; }
        }
        if (!lane) { scores[warp] = score; ids[warp] = id; }
        __syncthreads();
        if (!warp) {
            score = lane < 8 ? scores[lane] : -INFINITY;
            id = lane < 8 ? ids[lane] : INT_MAX;
            for (int delta = 16; delta; delta >>= 1) {
                float other = __shfl_down_sync(0xffffffffu, score, delta);
                int otherId = __shfl_down_sync(0xffffffffu, id, delta);
                if (lane + delta < 32 && SamplingBetter(other, otherId, score, id)) { score = other; id = otherId; }
            }
            if (!lane) {
                winner = id;
                output[(size_t)blockIdx.x * count + k] = make_float2(id == INT_MAX ? -1.0f : (float)id, score);
            }
        }
        __syncthreads();
        if (value.x >= 0 && (int)value.x == winner) ++head;
        // No lane may overwrite winner before every lane consumes it.
        __syncthreads();
    }
}
struct DraftHiddenInputs { const BF16 *ptr[32]; };
struct DraftRowIndices {
    int row[256];
    __device__ int operator()(int i) const { return row[i]; }
};
struct DraftRowSpan {
    int first, group, stride, offset;
    __device__ int operator()(int i) const {
        i += offset;
        return first + (i / group) * stride + i % group;
    }
};
__global__ void GatherDraftHiddenRuns(fastllm::DraftHiddenRuns runs, uint4 *destination, int block, int width) {
    const auto &run = runs.runs[blockIdx.z];
    if (blockIdx.y >= run.count) return;
    const size_t words = size_t(run.rows) * width;
    const auto *source = static_cast<const uint4 *>(run.source) + size_t(blockIdx.y) * block * width;
    auto *out = destination + (size_t(run.first) + size_t(blockIdx.y) * run.stride) * width;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        out[i] = source[i];
}
template <typename Unit, typename Rows>
__global__ void DraftConcatRows(DraftHiddenInputs inputs, Rows indices,
        Unit *output, int width, int layers, int startLayer) {
    const int row = blockIdx.z;
    const int layer = (int(blockIdx.y) + startLayer) % layers;
    const auto *source = reinterpret_cast<const Unit *>(inputs.ptr[layer]);
    const size_t srcBase = size_t(indices(row)) * width;
    const size_t dstBase = (size_t(row) * layers + layer) * width;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         column < size_t(width); column += step) {
        output[dstBase + column] = source[srcBase + column];
    }
}
}

bool fastllm::TryCudaGatherDraftHidden(const DraftHiddenRuns &runs, int block, int hidden, void *destination) {
    if (!runs.count || runs.longest > 65535 || hidden % 8 || reinterpret_cast<uintptr_t>(destination) % 16)
        return false;
    for (int i = 0; i < runs.count; ++i)
        if (reinterpret_cast<uintptr_t>(runs.runs[i].source) % 16) return false;
    GatherDraftHiddenRuns<<<dim3(4, runs.longest, runs.count), 256, 0, cudaStreamPerThread>>>(
        runs, static_cast<uint4 *>(destination), block, hidden / 8);
    CheckLaunch();
    return true;
}

// Shared by sharded selection and the verifier's full-vocabulary Top-1.
static void LaunchLogitsTop1(const fastllm::Data &logits, int vocabOffset, int rows, int blocks,
                             fastllm::Data &partial, fastllm::Data &output, float emptyId) {
    LogitsTop1Partial<<<dim3(blocks, rows), 256>>>((const float *)logits.cudaData,
        (float2 *)partial.cudaData, logits.dims.back(), vocabOffset);
    LogitsTop1Finish<<<rows, 256>>>((const float2 *)partial.cudaData,
        (float2 *)output.cudaData, blocks, emptyId);
}

bool FastllmCudaFullLogitsTop1(const fastllm::Data &logits, fastllm::Data &output) {
    using namespace fastllm;
    if (logits.dataDevice != CUDA || logits.dataType != FLOAT32 || logits.multiDeviceData ||
        !logits.cudaData || logits.dims.empty() || logits.dims.back() < 16384 ||
        !FastllmNaiveCanSelectLogits(logits.dims.back(), 0, 1, true)) return false;
    if (logits.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
        logits.strides.size() != logits.dims.size()) return false;
    uint64_t stride = 1;
    for (int axis = int(logits.dims.size()) - 1; axis >= 0; --axis) {
        if (logits.dims[axis] <= 0 || (logits.dims[axis] > 1 && logits.strides[axis] != stride)) return false;
        stride *= logits.dims[axis];
    }
    const int vocab = logits.dims.back();
    const auto rows = logits.Count(0) / vocab;
    if (!rows || rows > 65535) return false;
    const int blocks = (vocab + 1023) / 1024;
    Data partial;
    auto dims = logits.dims;
    dims.back() = 2;
    Output(partial, FLOAT32, {int(rows), blocks, 2});
    Output(output, FLOAT32, dims);
    // Full Top-1 returns index zero when every value is NaN or -infinity.
    LaunchLogitsTop1(logits, 0, rows, blocks, partial, output, 0.f);
    CheckLaunch();
    return true;
}

void FastllmCudaNaiveLogitsSelect(const fastllm::Data &logits, int vocabOffset,
    int count, bool greedy, float invTemperature,
    fastllm::Data &partial, fastllm::Data &output) {
    using namespace fastllm;
    AssertInFastLLM(logits.dataDevice == DataDevice::CUDA && logits.dataType == FLOAT32 &&
        !logits.dims.empty() && logits.cudaData &&
        FastllmNaiveCanSelectLogits(logits.dims.back(), vocabOffset, count, greedy) &&
        (greedy || (std::isfinite(invTemperature) && invTemperature > 0)),
        "Invalid Naive vocabulary shard for logits selection.");
    const int vocab = logits.dims.back(), rows = logits.Count(0) / vocab;
    const int blocks = (vocab + 1023) / 1024;
    Output(partial, FLOAT32, {rows, blocks, count, 2});
    Output(output, FLOAT32, {rows, count * 2});
    if (greedy) {
        LaunchLogitsTop1(logits, vocabOffset, rows, blocks, partial, output, -1.f);
    } else {
        LogitsTopKPartial<<<dim3(blocks, rows), 256>>>((const float *)logits.cudaData,
            (float2 *)partial.cudaData, vocab, vocabOffset, count, invTemperature);
        LogitsTopKFinish<<<rows, 256>>>((const float2 *)partial.cudaData,
            (float2 *)output.cudaData, blocks, count);
    }
    CheckLaunch();
}

void FastllmCudaNaiveDraftEmbedding(const fastllm::Data &ids, int step,
    const fastllm::Data &weight, fastllm::Data &latent) {
    const int width = weight.dims[1];
    Output(latent, fastllm::BFLOAT16, {1, 1, width});
    DraftEmbedding<<<(width + 255) / 256, 256>>>((const float *)ids.cudaData,
        step, (const BF16 *)weight.cudaData, (BF16 *)latent.cudaData, width);
    CheckLaunch();
}
void FastllmCudaNaiveDraftArgmax(const fastllm::Data &base,
    const fastllm::Data &bias, int step, fastllm::Data &partial, fastllm::Data &ids) {
    const int vocab = base.dims.back(), blocks = (vocab + 1023) / 1024;
    Output(partial, fastllm::FLOAT32, {blocks, 2});
    DraftArgmaxPartial<<<blocks, 256>>>((const BF16 *)base.cudaData + (size_t)step * vocab,
        (const BF16 *)bias.cudaData, (float2 *)partial.cudaData, vocab);
    DraftArgmaxFinish<<<1, 256>>>((const float2 *)partial.cudaData, blocks,
        (float *)ids.cudaData, step);
    CheckLaunch();
}
void FastllmCudaNaiveBatchDraftSamplingLogits(const fastllm::Data &base,
        const fastllm::Data &bias, const fastllm::Data &mask, fastllm::Data &output,
        int step, int steps) {
    using namespace fastllm;
    AssertInFastLLM(DraftDense(base, BFLOAT16) && DraftDense(bias, BFLOAT16) &&
        base.dims.size() == 3 && base.dims[0] == 1 && steps > 0 && step >= 0 && step < steps &&
        base.dims[1] % steps == 0 && bias.dims == std::vector<int>({1, base.dims[1] / steps, base.dims[2]}) &&
        DraftDense(mask, INT32) && mask.Count(0) == (size_t)(base.dims[1] / steps) * ((base.dims[2] + 31) / 32),
        "Invalid batched draft sampling logits.");
    const int rows = base.dims[1] / steps, vocab = base.dims[2];
    Output(output, FLOAT32, bias.dims);
    DraftSamplingLogits<<<dim3((vocab + 255) / 256, rows), 256>>>(
        (const BF16 *)base.cudaData, (const BF16 *)bias.cudaData,
        (const uint32_t *)mask.cudaData, (float *)output.cudaData, vocab, step, steps);
    CheckLaunch();
}

void FastllmCudaNaiveDraftSamplingLogits(const fastllm::Data &base,
        const fastllm::Data &bias, const fastllm::Data &mask, int step, fastllm::Data &output) {
    int vocab = base.dims.back();
    Output(output, fastllm::FLOAT32, {1, 1, vocab});
    DraftSamplingLogits<<<(vocab + 255) / 256, 256>>>(
        (const BF16 *)base.cudaData + (size_t)step * vocab, (const BF16 *)bias.cudaData,
        (const uint32_t *)mask.cudaData, (float *)output.cudaData, vocab);
    CheckLaunch();
}
static bool ConcatDraftRows(const std::vector<const fastllm::Data *> &inputs,
    int rows, const std::vector<int> &selected, fastllm::Data &output, const std::vector<int> *peerDevices) {
    if (inputs.empty() || inputs.size() > 32 || !inputs.front() || rows <= 0 || selected.size() > INT_MAX) return false;
    int width = inputs[0]->dims.empty() ? 0 : inputs[0]->dims.back();
    if (width <= 0 || width > INT_MAX / int(inputs.size())) return false;
    const int device = FastllmCudaGetDevice();
    if (peerDevices && peerDevices->size() != inputs.size()) return false;
    DraftHiddenInputs pointers{};
    bool vectorized = width % 8 == 0;
    for (int row : selected) if (row < 0 || row >= rows) return false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i]) return false;
        const auto &x = *inputs[i];
        if (x.dataType != fastllm::BFLOAT16 || x.dims.size() != 3 || x.dims[0] != 1 ||
            x.dims[1] < rows || x.dims[2] != width || x.dataDevice != fastllm::DataDevice::CUDA ||
            x.dataDeviceIds.size() != 1 || x.dataDeviceIds.front() != (peerDevices ? (*peerDevices)[i] : device) ||
            !x.cudaData || x.strides.size() != 3 ||
            x.strides[1] != width || x.strides[2] != 1) return false;
        vectorized &= reinterpret_cast<uintptr_t>(x.cudaData) % 16 == 0;
        pointers.ptr[i] = (const BF16 *)x.cudaData;
    }
    const int count = selected.empty() ? rows : static_cast<int>(selected.size());
    const int columnsOut = width * int(inputs.size());
    if (peerDevices) {
        if (!DraftDense(output, fastllm::BFLOAT16, device) || output.dims.size() != 3 ||
            output.dims[0] != 1 || output.dims[1] != count || output.dims[2] != columnsOut) return false;
    } else Output(output, fastllm::BFLOAT16, {1, count, columnsOut});
    vectorized &= reinterpret_cast<uintptr_t>(output.cudaData) % 16 == 0;
    const int columns = vectorized ? width / 8 : width;
    // Stable owner layouts are contiguous groups of steps at a fixed stride.
    // Verify the complete selection before replacing its explicit row indices.
    DraftRowSpan span{0, 1, 1, 0};
    bool regular = selected.empty();
    if (!regular && count > 256) {
        span.first = selected.front();
        while (span.group < count && selected[span.group] - span.first == span.group) ++span.group;
        span.stride = span.group == count ? span.group : selected[span.group] - span.first;
        regular = span.stride >= span.group;
        for (int row = span.group; regular && row < count; ++row)
            regular = selected[row] == int64_t(span.first) + int64_t(row / span.group) * span.stride + row % span.group;
    }
    int startLayer = 0;
    if (peerDevices) {
        for (size_t i = 0; i < peerDevices->size(); ++i)
            if ((*peerDevices)[i] == device) { startLayer = int(i); break; }
    }
    auto launch = [&](auto indices, int first, int n) {
        auto *dst = static_cast<BF16 *>(output.cudaData) + size_t(first) * columnsOut;
        const unsigned colBlocks = (unsigned(columns) + 255) / 256;
        dim3 grid(colBlocks, inputs.size(), n);
        if (vectorized)
            DraftConcatRows<<<grid, 256, 0, cudaStreamPerThread>>>(pointers, indices,
                reinterpret_cast<uint4 *>(dst), columns, int(inputs.size()), startLayer);
        else
            DraftConcatRows<<<grid, 256, 0, cudaStreamPerThread>>>(pointers, indices, dst, columns,
                int(inputs.size()), startLayer);
        CheckLaunch();
    };
    for (int first = 0; first < count;) {
        if (regular) {
            const int n = std::min(count - first, 65535);
            span.offset = first;
            launch(span, first, n);
            first += n;
        } else {
            DraftRowIndices indices{};
            const int n = std::min(count - first, int(sizeof(indices.row) / sizeof(int)));
            std::copy_n(selected.data() + first, n, indices.row);
            launch(indices, first, n);
            first += n;
        }
    }
    return true;
}

bool FastllmCudaNaiveDraftConcatRows(const std::vector<const fastllm::Data *> &inputs,
        int rows, const std::vector<int> &selected, fastllm::Data &output) {
    return ConcatDraftRows(inputs, rows, selected, output, nullptr);
}

bool FastllmCudaNaiveGatherDraftLogits(const std::vector<const fastllm::Data *> &shards,
        const std::vector<int> &devices, int rows, const std::vector<int> &selected, fastllm::Data &output) {
    return ConcatDraftRows(shards, rows, selected, output, &devices);
}

bool FastllmCudaNaiveDraftConcat(const std::vector<const fastllm::Data *> &inputs,
        int rows, fastllm::Data &output) {
    return FastllmCudaNaiveDraftConcatRows(inputs, rows, {}, output);
}

void FastllmCudaNaiveDraftInput(const fastllm::Data &id, const fastllm::Data &embedding,
        const fastllm::Data &mask, const fastllm::Data &liveKeys, int rows,
        fastllm::Data &hidden, fastllm::Data &positions) {
    using namespace fastllm;
    int channels = embedding.dims.back(), batch = id.Count(0);
    AssertInFastLLM(batch > 0 && liveKeys.Count(0) == batch, "Draft input length count mismatch.");
    Output(hidden, BFLOAT16, {1, rows * batch, channels});
    Output(positions, FLOAT32, {1, rows * batch});
    DraftInput<<<dim3((channels + 255) / 256, rows, batch), 256>>>((const float *)id.cudaData,
        (const BF16 *)embedding.cudaData, (const BF16 *)mask.cudaData,
        (const int *)liveKeys.cudaData, (BF16 *)hidden.cudaData,
        (float *)positions.cudaData, channels, rows);
    CheckLaunch();
}

void FastllmCudaNaiveDraftAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &liveKeys, int heads, int kvHeads, int dim, int window,
        bool shortAttention, fastllm::Data &scores, fastllm::Data &output) {
    using namespace fastllm;
    int rows = query.dims[1];
    AssertInFastLLM(rows > 1 && rows < 32 && dim > 0 && dim <= 256 && dim % 4 == 0,
                    "Unsupported Naive draft graph attention shape.");
    Output(output, BFLOAT16, {1, rows, heads * dim});
    DraftLength keys{(const int *)liveKeys.cudaData, window, rows};
    DraftLength past{(const int *)liveKeys.cudaData, window, 0};
    auto *q = (const BF16 *)query.cudaData;
    FastllmNaiveKV k(key), v(value);
    auto *out = (BF16 *)output.cudaData;
    if (shortAttention) {
        AttentionShort<<<dim3(heads, rows), 256>>>(q, k, v, nullptr, nullptr, out,
            heads, kvHeads, dim, dim, key.dims[2], keys, 256, past, window, false);
    } else {
        Output(scores, FLOAT32, {rows, heads, window + rows - 1});
        if (dim == 128 && window <= 1024 && (heads / kvHeads) % 4 == 0 &&
            FastllmCudaRuntimeArch() == 90) {
            DraftAttentionScores<<<dim3(heads / 4, rows, 16), 128>>>(q, k,
                (float *)scores.cudaData, heads, kvHeads, keys, past, window);
        } else {
            auto kernel = dim == 128 ? AttentionScoresPrefill<128, DraftLength, DraftLength, 64>
                        : dim <= 192 ? AttentionScoresPrefill<192, DraftLength, DraftLength>
                                     : AttentionScoresPrefill<256, DraftLength, DraftLength>;
            const int tiles = dim == 128 ? (scores.dims.back() + 63) / 64 : 1;
            kernel<<<dim3(heads, rows, tiles), 128>>>(q, k, nullptr, (float *)scores.cudaData,
                heads, kvHeads, dim, key.dims[2], keys, keys, past, window, false);
        }
        AttentionSoftmax<<<rows * heads, 256>>>((float *)scores.cudaData, nullptr, heads, keys);
        const int headTile = dim == 128 && FastllmCudaRuntimeArch() == 90 && (int64_t)heads * rows >= 256
            ? ((heads / kvHeads) % 8 == 0 ? 8 : (heads / kvHeads) % 4 == 0 ? 4 : 1) : 1;
        if (headTile == 8)
            DraftAttentionValues<32, 2, 8><<<dim3(heads / 8, rows, dim / 32), 256>>>(
                (float *)scores.cudaData, v, out, heads, kvHeads, dim, keys, past, window);
        else if (headTile == 4)
            DraftAttentionValues<32, 2, 4><<<dim3(heads / 4, rows, dim / 32), 128>>>(
                (float *)scores.cudaData, v, out, heads, kvHeads, dim, keys, past, window);
        else if (dim == 128 && FastllmCudaRuntimeArch() == 90)
            // Two BF16 padding elements spread column reads over all banks.
            // A full warp computes outputs; the remaining warps stage V.
            DraftAttentionValues<32, 2><<<dim3(heads, rows, dim / 32), 128>>>(
                (float *)scores.cudaData, v, out, heads, kvHeads, dim, keys, past, window);
        else if (dim == 128)
            DraftAttentionValues<><<<dim3(heads, rows, dim / 16), 256>>>(
                (float *)scores.cudaData, v, out, heads, kvHeads, dim, keys, past, window);
        else
            AttentionValuesPrefill<<<dim3((heads + 3) / 4, rows), 128>>>((float *)scores.cudaData,
                v, nullptr, out, heads, kvHeads, dim, keys, keys, past, window, false);
    }
    CheckLaunch();
}

void FastllmCudaNaiveGraphVerifyIndexer(const fastllm::Data &query,
        const fastllm::Data &weights, const fastllm::Data &packedKeys,
        const fastllm::Data &liveKeys, int capacity, bool fp8Query,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &indices) {
    using namespace fastllm;
    const int rows = query.dims[1];
    if (rows == 1) {
        FastllmCudaNaiveDecodeIndexer(query, weights, packedKeys, liveKeys,
            capacity, fp8Query, scratch, indices);
        return;
    }
    // Score every causal row together, retaining each row's exact decode MMA
    // and head accumulation. Cooperative selection stays within its original
    // resident grid; independent workspaces let the final sorts run together.
    Output(indices, INT32, {rows, naive_topk::kTopK});
    Output(scratch.indexScores, INT32, {rows, capacity});
    Output(scratch.topk, INT32, {rows, (int)(sizeof(naive_topk::Workspace) / sizeof(int))});
    DecodeKeys keys{(const int *)liveKeys.cudaData, 0};
    const int stride = packedKeys.dims[2];
    IndexerTopKOutput scoreOutput{(unsigned *)scratch.indexScores.cudaData, nullptr};
#ifdef FASTLLM_NAIVE_DSA_MMA
    if (fp8Query && FastllmCudaFlashInferDataTypeSupported(BFLOAT16)) {
        Output(scratch.indexQuery, BFLOAT16, {rows * 16, 128});
        Output(scratch.indexScale, FLOAT32, {rows * 16});
        naive_dsa_mma::QuantizeIndexer<<<rows * 16, 128>>>((const BF16 *)query.cudaData,
            (BF16 *)scratch.indexQuery.cudaData, (float *)scratch.indexScale.cudaData, 128, 0);
        naive_dsa_mma::IndexerDecodeScores<IndexerTopKOutput, DecodeKeys, true>
            <<<dim3((capacity + naive_dsa_mma::kKeys - 1) / naive_dsa_mma::kKeys, rows), naive_dsa_mma::kThreads>>>(
                (const BF16 *)scratch.indexQuery.cudaData, FastllmNaiveKV(packedKeys),
                (const float *)scratch.indexScale.cudaData, (const BF16 *)weights.cudaData,
                scoreOutput, stride, keys, capacity - 1);
    } else
#endif
    {
        Output(scratch.indexQuery, FLOAT32, {rows * 16, 128});
        RoundIndexer<<<rows * 16, 128>>>((const BF16 *)query.cudaData,
            (float *)scratch.indexQuery.cudaData, 128, 0, fp8Query);
        IndexScoresDecode<IndexerTopKOutput, DecodeKeys, true><<<dim3((capacity + 7) / 8, rows), 256>>>(
            (const float *)scratch.indexQuery.cudaData, FastllmNaiveKV(packedKeys),
            (const BF16 *)weights.cudaData, scoreOutput, stride, keys, capacity - 1);
    }
    auto *workspaces = (naive_topk::Workspace *)scratch.topk.cudaData;
#if defined(FASTLLM_NAIVE_DSA_MMA) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    namespace batch = naive_indexer_batch;
    if (FastllmCudaRuntimeArch() == 90 && rows >= 4 && rows <= batch::BatchLimit &&
        capacity <= naive_topk::kMaxKeys) {
        // Reuse the batched decode selector on independent causal rows. The
        // score arithmetic and stable tie order stay unchanged; other devices
        // and shapes retain the cooperative per-row implementation below.
        batch::Batch descriptors{};
        for (int row = 0; row < rows; ++row) {
            auto &r = descriptors.rows[row];
            r.live = (const int *)liveKeys.cudaData + row;
            r.scores = (unsigned *)scratch.indexScores.cudaData + (size_t)row * capacity;
            r.workspace = workspaces + row;
            r.indices = (int *)indices.cudaData + row * naive_topk::kTopK;
        }
        LaunchBatchDecodeIndexerTopK(descriptors, rows, capacity);
        CheckLaunch();
        return;
    }
#endif
    for (int row = 0; row < rows; ++row) {
        auto *workspace = workspaces + row;
        auto *scores = (const unsigned *)scratch.indexScores.cudaData + (size_t)row * capacity;
        DecodeKeys count{(const int *)liveKeys.cudaData + row, 0};
        auto *histograms = workspace->partials;
        auto *ties = workspace->ties;
        auto *state = &workspace->state;
        auto *candidates = &workspace->candidates;
        void *args[] = {&scores, &count, &histograms, &ties, &state, &candidates};
        auto status = cudaLaunchCooperativeKernel((void *)naive_topk::Select<unsigned, DecodeKeys>,
            DecodeTopKBlocks(), naive_topk::kThreads, args, 0, cudaStreamPerThread);
        if (status != cudaSuccess) {
            FastllmCudaSetThreadError();
            if (!FastllmCudaGraphIsCapturingFast())
                AssertInFastLLM(false, "Naive verify TopK launch failed.");
        }
    }
    naive_topk::Sort<<<rows, naive_topk::kThreads>>>(&workspaces->candidates, &workspaces->state,
        (int *)indices.cudaData, sizeof(naive_topk::Workspace));
    CheckLaunch();
}

void FastllmCudaNaiveGraphVerifyAttention(const fastllm::Data &query,
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const fastllm::Data &sink,
        const fastllm::Data &liveKeys, int capacity, int heads, int kvHeads,
        int dim, int valueDim, int window,
        FastllmNaiveDecodeScratch &scratch, fastllm::Data &output, bool ringVerify) {
    using namespace fastllm;
    const int rows = query.dims[1];
    Output(output, BFLOAT16, {1, rows, heads * valueDim});
    if (dim == kSwaQkDim && valueDim == kSwaValueDim &&
        (window == kSwaWindow || (!window && indices.dims.empty() && capacity > 0 && capacity <= 256))) {
        DecodeKeys keys{(const int *)liveKeys.cudaData, window ? window : capacity};
        auto *q = (const BF16 *)query.cudaData;
        FastllmNaiveKV k(key), v(value);
        auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        auto *out = (BF16 *)output.cudaData;
        LaunchShortAttention<true>(q, k, v, bias, out, rows, heads, kvHeads,
            key.dims[2], keys, window != 0, ringVerify);
        CheckLaunch();
        return;
    }
    if (rows > 1 && !window && dim == 192 && valueDim == 128 &&
        heads % kvHeads == 0 && (capacity <= 2048 || !indices.dims.empty())) {
        // Each verification row shares the cache but has its own causal length
        // and sparse selection. Device length pointers also stay valid on replay.
        FastllmNaiveKV k(key), v(value);
        std::vector<FastllmNaiveDSARow> batch(rows);
        for (int row = 0; row < rows; ++row) {
            auto &r = batch[row];
            r.key = k.base;
            r.value = v.base;
            r.keyPages = k.pages;
            r.valuePages = v.pages;
            r.pageLen = k.pageLen;
            // TMA descriptors cover physical pool addresses, not the logical
            // request length: a restored prefix can reference any pool page.
            r.poolTokens = key.isPagedKVCache ? key.pagedKVCacheData->maxPages * key.pageLen : 0;
            r.fp8 = k.fp8;
            r.fp4 = k.fp4;
            r.capacity = capacity;
            r.keyStride = key.dims[2];
            r.liveKeys = (const int *)liveKeys.cudaData + row;
            if (!indices.dims.empty()) {
                r.indices = (const int *)indices.cudaData + (size_t)row * 2048;
                r.selectedCount = 2048;
            }
        }
        // Graph verification preserves the BF16 rounding of per-row eager attention.
        RunBatchDSADecode(query, sink, batch, heads, kvHeads, dim, valueDim, scratch, output, false);
        return;
    }
    const bool grouped = heads % kvHeads == 0 && (heads / kvHeads) % 4 == 0;
    const bool shared = grouped && (heads / kvHeads) % kDecodeSharedHeads == 0;
    if (rows > 1 && !window && !indices.dims.empty() && grouped && !shared &&
        dim <= kDecodeQkDim && valueDim == kDecodePVValueDim) {
        // The grouped decode kernels keep their per-row arithmetic and causal
        // lengths, with independent score/partial slices indexed by grid.z.
        constexpr int count = kDecodePVKeys;
        Output(scratch.attentionScores, FLOAT32, {rows, heads, count});
        Output(scratch.attentionPartial, FLOAT32, {rows, heads, kDecodePVParts, valueDim});
        auto *scores = (float *)scratch.attentionScores.cudaData;
        auto *partial = (float *)scratch.attentionPartial.cudaData;
        auto *selected = (const int *)indices.cudaData;
        auto *bias = sink.dims.empty() ? nullptr : (const float *)sink.cudaData;
        DecodeKeys keys{(const int *)liveKeys.cudaData, 0};
        AttentionScoresDecodeGrouped<4, kDecodeQkDim, 32, DecodeKeys, true>
            <<<dim3(heads / 4, count / 32, rows), 128>>>((const BF16 *)query.cudaData,
                FastllmNaiveKV(key), selected, scores, heads, kvHeads, dim,
                key.dims[2], keys, count, capacity - 1, true);
        AttentionSoftmax<<<rows * heads, 256>>>(scores, bias, heads, count);
        AttentionValuesDecodeGrouped<4, DecodeKeys, true>
            <<<dim3(heads / 4, kDecodePVParts, rows), kDecodePVValueDim>>>(scores,
                FastllmNaiveKV(value), selected, partial, heads, kvHeads, keys, capacity - 1, true);
        AttentionValuesDecodeReduce<<<dim3((heads * valueDim + 255) / 256, rows), 256>>>(
            partial, (BF16 *)output.cudaData, heads);
        CheckLaunch();
        return;
    }
    if (window) {
        Output(scratch.windowKey, BFLOAT16, {1, window, key.dims[2]});
        Output(scratch.windowValue, BFLOAT16, {1, window, value.dims[2]});
    }
    for (int row = 0; row < rows; ++row) {
        Data q(BFLOAT16, {1, 1, heads * dim}), live(INT32, {1});
        Data out(BFLOAT16, {1, 1, heads * valueDim}), selected;
        q.FakeFrom(query, (size_t)row * heads * dim * sizeof(BF16));
        live.FakeFrom(liveKeys, row * sizeof(int));
        out.FakeFrom(output, (size_t)row * heads * valueDim * sizeof(BF16));
        if (!indices.dims.empty()) {
            selected.Resize({1, 2048});
            selected.FakeFrom(indices, (size_t)row * 2048 * sizeof(int));
        }
        if (window) {
            int kc = key.dims[2], vc = value.dims[2];
            CopyVerifyWindow<<<(window * (kc + vc) + 255) / 256, 256>>>(
                FastllmNaiveKV(key), FastllmNaiveKV(value),
                (BF16 *)scratch.windowKey.cudaData, (BF16 *)scratch.windowValue.cudaData,
                (const int *)liveKeys.cudaData, row, kc, vc, window);
        }
        FastllmCudaNaiveDecodeAttention(q, window ? scratch.windowKey : key,
            window ? scratch.windowValue : value, selected, sink, live, capacity,
            heads, kvHeads, dim, valueDim, window, scratch, out);
    }
}

namespace {
struct DraftTPGroup { std::vector<int> devices; std::vector<ncclComm_t> comms; };
}
void *FastllmCudaNaiveDraftTPCreate(const std::vector<int> &devices) {
    if (devices.size() < 2 || devices.size() > (size_t)FastllmCudaGetDeviceCount()) return nullptr;
    for (size_t i = 0; i < devices.size(); ++i)
        if (devices[i] < 0 || std::find(devices.begin(), devices.begin() + i, devices[i]) != devices.begin() + i)
            return nullptr;
    auto *group = new DraftTPGroup{devices, std::vector<ncclComm_t>(devices.size())};
    int previous = FastllmCudaGetDevice();
    if (ncclCommInitAll(group->comms.data(), devices.size(), devices.data()) != ncclSuccess) {
        for (auto comm : group->comms) if (comm) ncclCommAbort(comm);
        delete group; group = nullptr;
    }
    FastllmCudaSetDevice(previous);
    return group;
}
void FastllmCudaNaiveDraftTPDestroy(void *opaque) {
    if (!opaque) return;
    auto *group = (DraftTPGroup *)opaque;
    int previous = FastllmCudaGetDevice();
    for (size_t i = 0; i < group->comms.size(); ++i) {
        FastllmCudaSetDevice(group->devices[i]);
        cudaDeviceSynchronize();
        ncclCommDestroy(group->comms[i]);
    }
    FastllmCudaSetDevice(previous);
    delete group;
}
void FastllmCudaNaiveDraftTPReduce(void *opaque, int rank, fastllm::Data &data) {
    auto *group = (DraftTPGroup *)opaque;
    fastllm::AssertInFastLLM(group && rank >= 0 && rank < (int)group->devices.size() &&
        (data.dataType == fastllm::BFLOAT16 || data.dataType == fastllm::FLOAT32) &&
        data.dataDeviceIds == std::vector<int>{group->devices[rank]},
        "Invalid draft TP reduction.");
    const auto status = ncclAllReduce(data.cudaData, data.cudaData, data.Count(0),
        data.dataType == fastllm::FLOAT32 ? ncclFloat : ncclBfloat16,
        ncclSum, group->comms[rank], cudaStreamPerThread);
    if (status != ncclSuccess)
        fastllm::ErrorInFastLLM("Draft TP reduction failed on rank " + std::to_string(rank) +
            ": " + ncclGetErrorString(status));
}

#include "naive-n05-indexer-context.cuh"
