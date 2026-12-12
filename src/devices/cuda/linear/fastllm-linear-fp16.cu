//
// Created by huangyuyang on 2/6/26.
//

#include "fastllm-cuda.cuh"
#include "../models/qwen4-kernel-image.cuh"
#include "packed-half-weights.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "fastllm.h"
#include "utils.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-sm70-fusion.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/fastllm-fp8-fused.h"
#ifdef FASTLLM_ENABLE_QWEN4_W8A16_SM120
#include "devices/cuda/qwen4-w8a16-prefill-sm120.h"
#endif
#include "../fastllm-gguf-dequant.cuh"
#include "fastllm-kernel-benchmark.cuh"
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include "fastllm-bf16-lt.cuh"
#include "sm75-linear.cuh"
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

#if !defined(USE_ROCM)
extern bool FastllmCudaHasDualFp16Cache(int dev);
extern void *FastllmCudaGetDualFp16DecodeScratch(int dev, size_t needBytes);
extern const void *FastllmCudaLookupDualFp16Weight(int dev, const void *fp8Src, int k, int m);
extern const void *FastllmCudaLookupDualFp16Packed(
    int dev, const void *s0, const void *s1, const void *s2, const void *s3, int totalK, int m);
extern bool FastllmCudaCustomPushRoute0to4(const void *idxSrc, const void *scoreSrc,
    void *idxDstRank4, void *scoreDstRank4, int rows, int deviceId);
#endif

thread_local FastllmCudaSplitKGraphCounters::Scope *FastllmCudaSplitKGraphCounters::Scope::current = nullptr;

FastllmCudaSplitKGraphCounters::Scope::Scope(FastllmCudaSplitKGraphCounters &bank, Mode mode)
    : previous(current), bank(bank), mode(mode) {
    current = this;
}

FastllmCudaSplitKGraphCounters::Scope::~Scope() {
    if (mode == Measure) bank.required = used;
    current = previous;
}

int *FastllmCudaSplitKGraphCounters::Scope::Take(size_t words) {
    if (!current) return nullptr;
    auto &scope = *current;
    const size_t offset = scope.used;
    scope.used += words;
    if (scope.mode == Measure || scope.used > scope.bank.capacity) return nullptr;
    return scope.bank.data + offset;
}

void FastllmCudaSplitKGraphCounters::Release() {
    if (data) FastllmCudaDirectFree(data);
    data = nullptr;
    // A serial recapture can reuse the previous warmup measurement.
    capacity = 0;
}

FastllmCudaSplitKGraphCounters::~FastllmCudaSplitKGraphCounters() { Release(); }

void FastllmCudaSplitKGraphCounters::Reserve() {
    if (required <= capacity) return;
    void *ptr = nullptr;
    const size_t bytes = required * sizeof(int);
    if (FastllmCudaTryDirectMalloc(&ptr, bytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return;
    // Finish initialization before publishing the bank to a graph that might
    // first replay on another stream. The last CTA resets its tile on every use.
    if (cudaMemsetAsync(ptr, 0, bytes, cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        FastllmCudaDirectFree(ptr);
        FastllmCudaSetThreadError();
        return;
    }
    if (data) FastllmCudaDirectFree(data);
    data = static_cast<int *>(ptr);
    capacity = required;
}

namespace {
// The allocator gives captured nodes a stable range and keeps independent graph
// branches isolated. The arrival counters belong to this one split-K launch.
struct SplitKWorkspace {
    float *partials = nullptr;
    int *counters = nullptr;
    ~SplitKWorkspace() { FastllmCudaFree(partials); }
    SplitKWorkspace() = default;
    SplitKWorkspace(const SplitKWorkspace &) = delete;
    SplitKWorkspace &operator=(const SplitKWorkspace &) = delete;
    bool Prepare(int tiles, int splits, int tileSize) {
        const size_t values = size_t(tiles) * splits * tileSize;
        int *reserved = FastllmCudaSplitKGraphCounters::Scope::Take(tiles);
        void *buffer = nullptr;
        const size_t bytes = values * sizeof(float) + (reserved ? 0 : size_t(tiles) * sizeof(int));
        if (FastllmCudaTryMalloc(&buffer, bytes) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        partials = static_cast<float *>(buffer);
        if (reserved) {
            counters = reserved;
            return true;
        }
        counters = reinterpret_cast<int *>(partials + values);
        return cudaMemsetAsync(counters, 0, size_t(tiles) * sizeof(int), cudaStreamPerThread) == cudaSuccess;
    }
    bool PrepareRaw(size_t floatValues, int counterCount) {
        int *reserved = FastllmCudaSplitKGraphCounters::Scope::Take(counterCount);
        void *buffer = nullptr;
        const size_t bytes = floatValues * sizeof(float) + (reserved ? 0 : size_t(counterCount) * sizeof(int));
        if (FastllmCudaTryMalloc(&buffer, bytes) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        partials = static_cast<float *>(buffer);
        if (reserved) {
            counters = reserved;
            return true;
        }
        counters = reinterpret_cast<int *>(partials + floatValues);
        return cudaMemsetAsync(counters, 0, size_t(counterCount) * sizeof(int), cudaStreamPerThread) == cudaSuccess;
    }
};
} // namespace

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include "devices/cuda/fastllm-fp16-sm70.cuh"
namespace {
template <typename InT, typename OutT, bool AddTo>
static bool TryLaunchFp16Sm70(const InT *X, const half *W, OutT *Y, const OutT *bias,
                              int M, int K, int N) {
    if (FastllmCudaRuntimeArch() != 70) return false;
    SplitKWorkspace scratch;
    return fastllm::fp16sm70::TryLaunchWithWorkspace<InT, OutT, AddTo>(
        X, W, Y, bias, M, K, N, FastllmCudaGetDevice(), cudaStreamPerThread,
        [&](int tiles, int splits, int tileFloats, float *&partials, int *&counters) -> bool {
            if (!scratch.Prepare(tiles, splits, tileFloats)) return false;
            partials = scratch.partials;
            counters = scratch.counters;
            return true;
        });
}
} // namespace
#endif

typedef union __align__(16) _union_bf16_4_fp16 {
    uint2 in;
    __nv_bfloat16 out[4];
    __nv_bfloat162 out2[2];
} union_bf16_4_fp16;

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvBf16Fp16Kernel2MultiRow(__nv_bfloat16 *A, half *B, __nv_bfloat16 *C, __nv_bfloat16 *bias, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    union_bf16_4_fp16 regA;
    union_half4 regB;

    int st = blockIdx.x;
    int p = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    const half *baseB = B + p * m;
    if (m % 4 == 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint2 *>(A + i + x * m);
                regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __bfloat162float(regA.out2[0].x) * __low2float(regB.out2[0]);
                if (i + 1 < m)
                    sum += __bfloat162float(regA.out2[0].y) * __high2float(regB.out2[0]);
                if (i + 2 < m)
                    sum += __bfloat162float(regA.out2[1].x) * __low2float(regB.out2[1]);
                if (i + 3 < m)
                    sum += __bfloat162float(regA.out2[1].y) * __high2float(regB.out2[1]);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += __bfloat162float(A[i + x * m]) * __half2float(baseB[i]);
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        diff[x] = 0.0f;
    }
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = __float2bfloat16_rn(sdata[x][0] + __bfloat162float(bias[p]));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = __float2bfloat16_rn(sdata[x][0]);
        }
    }
}

template <int THREAD_PER_BLOCK, int PART, bool WITH_SHARED_GATE,
          bool INDEPENDENT_ROW_REDUCTION = false>
__global__ void FastllmGemvFp16Fp16Kernel2MultiRow(
        half *A, half *B, half *C, half *bias, int m, int k, bool addTo,
        half *sharedGateB, half *sharedGateC, bool sigmoidSharedGate) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    const half zero = __float2half_rn(0.0);
    union_half8 regA;
    union_half8 regB;

    // 1. 计算
    int st = blockIdx.x;
    const bool isSharedGate = WITH_SHARED_GATE && st == k;
    int p = isSharedGate ? 0 : st;
    float accumulators[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) accumulators[x] = 0.0f;
        
    const half *baseB = isSharedGate ? sharedGateB : B + p * m;

    if (m % 8 == 0) {
#pragma unroll
        for (int i = tid * 8; i < m; i += THREAD_PER_BLOCK * 8) {
            regB.in = *reinterpret_cast<const uint4 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint4 *>(A + x * m + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __low2float(regA.out2[0]) * __low2float(regB.out2[0]);
                if (i + 1 < m)
                    sum += __high2float(regA.out2[0]) * __high2float(regB.out2[0]);
                if (i + 2 < m)
                    sum += __low2float(regA.out2[1]) * __low2float(regB.out2[1]);
                if (i + 3 < m)
                    sum += __high2float(regA.out2[1]) * __high2float(regB.out2[1]);
                if (i + 4 < m)
                    sum += __low2float(regA.out2[2]) * __low2float(regB.out2[2]);
                if (i + 5 < m)
                    sum += __high2float(regA.out2[2]) * __high2float(regB.out2[2]);
                if (i + 6 < m)
                    sum += __low2float(regA.out2[3]) * __low2float(regB.out2[3]);
                if (i + 7 < m)
                    sum += __high2float(regA.out2[3]) * __high2float(regB.out2[3]);
                accumulators[x] = __fadd_rn(accumulators[x], sum);
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
            const float weightValue = (float)baseB[i];
#pragma unroll
            for (int x = 0; x < PART; x++) {
                accumulators[x] = __fadd_rn(
                    accumulators[x],
                    (float)A[i + x * m] * weightValue);
            }
        }
    }
#pragma unroll
    for (int x = 0; x < PART; x++) {
        sdata[x][tid] = accumulators[x];
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        diff[x] = 0.0f;
    }
    if constexpr (INDEPENDENT_ROW_REDUCTION) {
        // Preserve the legacy 256-thread compensated tree through stride 32,
        // then execute the identical final five stages with warp shuffles.
        // This removes five CTA barriers from every exact verifier GEMV
        // without changing the operation order of any output row.
        for (unsigned int s = THREAD_PER_BLOCK / 2; s >= 32; s >>= 1) {
            if (tid < s) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    float other = sdata[x][tid + s] - diff[x];
                    float sumTmp = sdata[x][tid] + other;
                    diff[x] = (sumTmp - sdata[x][tid]) - other;
                    sdata[x][tid] = sumTmp;
                }
            }
            __syncthreads();
        }
        if (tid < 32) {
            float values[PART];
#pragma unroll
            for (int x = 0; x < PART; x++) {
                values[x] = sdata[x][tid];
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    float rhs = __shfl_down_sync(
                        0xffffffffu, values[x], s);
                    if (tid < (unsigned int)s) {
                        float other = rhs - diff[x];
                        float sumTmp = values[x] + other;
                        diff[x] = (sumTmp - values[x]) - other;
                        values[x] = sumTmp;
                    }
                }
            }
            if (tid == 0) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    sdata[x][0] = values[x];
                }
            }
        }
    } else {
        for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
#pragma unroll
                for (int x = 0; x < PART; x++) {
                    float other = sdata[x][tid + s] - diff[x];
                    float sumTmp = sdata[x][tid] + other;
                    diff[x] = (sumTmp - sdata[x][tid]) - other;
                    sdata[x][tid] = sumTmp;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if (isSharedGate) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                half outputValue = (half)sdata[x][0];
                if (sigmoidSharedGate) {
#ifdef CUDA_NO_TENSOR_CORE
                    outputValue = __float2half(
                        1.0f / (1.0f + expf(-__half2float(outputValue))));
#else
                    outputValue = __hdiv(
                        1.0, __hadd(__float2half(1.0), hexp(-outputValue)));
#endif
                }
                sharedGateC[x] = outputValue;
            }
        } else if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float val = sdata[x][0] + (float)(__ldg(bias + p));
                C[p + k * x] = addTo ?
                    (half)(val + (float)C[p + k * x]) : (half)val;
            }
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float val = sdata[x][0];
                C[p + k * x] = addTo ?
                    (half)(val + (float)C[p + k * x]) : (half)val;
            }
        }
    }
    if constexpr (!INDEPENDENT_ROW_REDUCTION) {
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PART == 1) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

namespace {
    constexpr int FASTLLM_HALF_MULTI_LINEAR_MAX = 4;

    // SM75 4-warp/CTA (1 warp per output row, 0 SMEM, 0 __syncthreads) single-row MultiLinear GEMV.
    __global__ void FastllmHalfMultiLinearSm75Warp1RowKernel(
            const half * __restrict__ input,
            const half * __restrict__ weight0, const half * __restrict__ weight1,
            const half * __restrict__ weight2, const half * __restrict__ weight3,
            half * __restrict__ output0, half * __restrict__ output1,
            half * __restrict__ output2, half * __restrict__ output3,
            int outputRows0, int outputRows1,
            int outputRows2, int outputRows3,
            int totalRows, int columns) {
        const int globalRow = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (globalRow >= totalRows) return;
        const int lane = threadIdx.x & 31;
        const int end0 = outputRows0;
        const int end1 = end0 + outputRows1;
        const int end2 = end1 + outputRows2;
        int row;
        const half *weightBase;
        half *output;
        if (globalRow < end0) {
            row = globalRow; weightBase = weight0; output = output0;
        } else if (globalRow < end1) {
            row = globalRow - end0; weightBase = weight1; output = output1;
        } else if (globalRow < end2) {
            row = globalRow - end1; weightBase = weight2; output = output2;
        } else {
            row = globalRow - end2; weightBase = weight3; output = output3;
        }
        const half *wPtr = weightBase + size_t(row) * columns;
        float acc = 0.0f;
        for (int col = lane * 8; col < columns; col += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
            const uint4 iv = __ldg(reinterpret_cast<const uint4 *>(input + col));
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const half2 *ih = reinterpret_cast<const half2 *>(&iv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 a = __half22float2(ih[k]);
                const float2 b = __half22float2(wh[k]);
                acc = fmaf(a.x, b.x, fmaf(a.y, b.y, acc));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            output[row] = __float2half_rn(acc);
        }
    }

    // M11C-1: SM75 8-half-warps/CTA (16 lanes x 8B = 128B/block) mixed FP16 / FP8_E4M3_BLOCK_128 MultiLinear GEMV (0 SMEM, STACK:0).
    template <int ROWS>
    __global__ __launch_bounds__(128, 8)
    void FastllmHalfMultiLinearSm75MixedFp8Kernel(
            const half * __restrict__ input,
            const void * __restrict__ weight0, const void * __restrict__ weight1,
            const void * __restrict__ weight2, const void * __restrict__ weight3,
            half * __restrict__ output0, half * __restrict__ output1,
            half * __restrict__ output2, half * __restrict__ output3,
            int outputRows0, int outputRows1,
            int outputRows2, int outputRows3,
            int totalRows, int columns, uint32_t fp8Mask) {
        const int globalRow = (blockIdx.x << 3) + (threadIdx.x >> 4);
        if (globalRow >= totalRows) return;
        const int hl = threadIdx.x & 15;
        const int end0 = outputRows0;
        const int end1 = end0 + outputRows1;
        const int end2 = end1 + outputRows2;
        int row, idx;
        const void *weightBase;
        half *output;
        if (globalRow < end0) {
            row = globalRow; idx = 0; weightBase = weight0; output = output0;
        } else if (globalRow < end1) {
            row = globalRow - end0; idx = 1; weightBase = weight1; output = output1;
        } else if (globalRow < end2) {
            row = globalRow - end1; idx = 2; weightBase = weight2; output = output2;
        } else {
            row = globalRow - end2; idx = 3; weightBase = weight3; output = output3;
        }
        const int outWidth = (idx == 0) ? outputRows0 : (idx == 1) ? outputRows1 : (idx == 2) ? outputRows2 : outputRows3;
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        const bool isFp8 = ((fp8Mask >> idx) & 1u) != 0u;
        if (isFp8) {
            const int numBlocks = columns >> 7;
            const int perRow = columns + numBlocks * (int)sizeof(float);
            const uint8_t *baseB = static_cast<const uint8_t *>(weightBase) + size_t(row) * perRow;
            auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
                const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
                const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
                return *reinterpret_cast<const half2 *>(&h);
            };
#pragma unroll 2
            for (int blk = 0; blk < numBlocks; ++blk) {
                const uint8_t *blkData = baseB + size_t(blk) * (128 + sizeof(float));
                const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128));
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(blkData + (hl << 3));
                uint32_t bb0, bb1;
                asm volatile("ld.global.cs.u32 %0, [%2];\nld.global.cs.u32 %1, [%3];\n"
                             : "=r"(bb0), "=r"(bb1) : "l"(wp), "l"(wp + 1));
                const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
                const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
                const int col = (blk << 7) + (hl << 3);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * columns + col));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    half2 s = __hmul2(w0, ah[0]);
                    s = __hfma2(w1, ah[1], s);
                    s = __hfma2(w2, ah[2], s);
                    s = __hfma2(w3, ah[3], s);
                    const float2 sf = __half22float2(s);
                    acc[r] = fmaf(sf.x + sf.y, blkScale, acc[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float v = acc[r];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (hl == 0) output[size_t(r) * outWidth + row] = __float2half_rn(v * 256.0f);
            }
        } else {
            const half *wPtr = static_cast<const half *>(weightBase) + size_t(row) * columns;
            for (int col = hl * 8; col < columns; col += 128) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
                const half2 *wh = reinterpret_cast<const half2 *>(&wv);
                const float2 b0 = __half22float2(wh[0]), b1 = __half22float2(wh[1]),
                             b2 = __half22float2(wh[2]), b3 = __half22float2(wh[3]);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint4 iv = __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * columns + col));
                    const half2 *ih = reinterpret_cast<const half2 *>(&iv);
                    const float2 a0 = __half22float2(ih[0]), a1 = __half22float2(ih[1]),
                                 a2 = __half22float2(ih[2]), a3 = __half22float2(ih[3]);
                    acc[r] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc[r]))));
                    acc[r] = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc[r]))));
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float v = acc[r];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (hl == 0) output[size_t(r) * outWidth + row] = __float2half_rn(v);
            }
        }
    }

    // This is the exact small-batch native GEMV above with blockIdx.x spread
    // across several independent weights. A CTA still owns one output row,
    // so its products, compensated tree and final FP16 rounding are unchanged.
    template <int PART, bool PDL = false>
    __global__ void FastllmHalfMultiLinearExactKernel(
            const half *input,
            const half *weight0, const half *weight1,
            const half *weight2, const half *weight3,
            half *output0, half *output1,
            half *output2, half *output3,
            int outputRows0, int outputRows1,
            int outputRows2, int outputRows3,
            int columns, int rows) {
        const int first = blockIdx.y * PART;
        input += (size_t)first * columns;
        __shared__ float partial[PART][256];
        const int tid = threadIdx.x;
        const int globalRow = blockIdx.x;
        const int end0 = outputRows0;
        const int end1 = end0 + outputRows1;
        const int end2 = end1 + outputRows2;
        int row;
        int outputRows;
        const half *weightBase;
        half *output;
        if (globalRow < end0) {
            row = globalRow;
            outputRows = outputRows0;
            weightBase = weight0;
            output = output0;
        } else if (globalRow < end1) {
            row = globalRow - end0;
            outputRows = outputRows1;
            weightBase = weight1;
            output = output1;
        } else if (globalRow < end2) {
            row = globalRow - end1;
            outputRows = outputRows2;
            weightBase = weight2;
            output = output2;
        } else {
            row = globalRow - end2;
            outputRows = outputRows3;
            weightBase = weight3;
            output = output3;
        }
        output += (size_t)first * outputRows;
        const half *weight = weightBase + (size_t)row * columns;

        float accumulators[PART];
#pragma unroll
        for (int item = 0; item < PART; item++) {
            accumulators[item] = 0.0f;
        }

        union_half8 packedInput;
        union_half8 packedWeight;
        if ((columns & 7) == 0) {
            for (int column = tid * 8; column < columns;
                 column += blockDim.x * 8) {
                packedWeight.in = *reinterpret_cast<const uint4 *>(
                    weight + column);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
                if constexpr (PDL) {
                    if (column == tid * 8) cudaGridDependencySynchronize();
                }
#endif
#pragma unroll
                for (int item = 0; item < PART; item++) {
                    packedInput.in = first + item < rows ? *reinterpret_cast<const uint4 *>(
                        input + (size_t)item * columns + column) : make_uint4(0,0,0,0);
                    float sum = 0.0f;
                    sum += __low2float(packedInput.out2[0]) *
                           __low2float(packedWeight.out2[0]);
                    sum += __high2float(packedInput.out2[0]) *
                           __high2float(packedWeight.out2[0]);
                    sum += __low2float(packedInput.out2[1]) *
                           __low2float(packedWeight.out2[1]);
                    sum += __high2float(packedInput.out2[1]) *
                           __high2float(packedWeight.out2[1]);
                    sum += __low2float(packedInput.out2[2]) *
                           __low2float(packedWeight.out2[2]);
                    sum += __high2float(packedInput.out2[2]) *
                           __high2float(packedWeight.out2[2]);
                    sum += __low2float(packedInput.out2[3]) *
                           __low2float(packedWeight.out2[3]);
                    sum += __high2float(packedInput.out2[3]) *
                           __high2float(packedWeight.out2[3]);
                    accumulators[item] =
                        __fadd_rn(accumulators[item], sum);
                }
            }
        } else {
            for (int column = tid; column < columns;
                 column += blockDim.x) {
                const float weightValue = (float)weight[column];
#pragma unroll
                for (int item = 0; item < PART; item++) {
                    accumulators[item] = __fadd_rn(
                        accumulators[item],
                        (first + item < rows ? (float)input[(size_t)item * columns + column] : 0.0f) *
                            weightValue);
                }
            }
        }

#pragma unroll
        for (int item = 0; item < PART; item++) {
            partial[item][tid] = accumulators[item];
        }
        __syncthreads();

        float corrections[PART];
#pragma unroll
        for (int item = 0; item < PART; item++) {
            corrections[item] = 0.0f;
        }
        for (int stride = 128; stride >= 32; stride >>= 1) {
            if (tid < stride) {
#pragma unroll
                for (int item = 0; item < PART; item++) {
                    float other =
                        partial[item][tid + stride] - corrections[item];
                    float sum = partial[item][tid] + other;
                    corrections[item] =
                        (sum - partial[item][tid]) - other;
                    partial[item][tid] = sum;
                }
            }
            __syncthreads();
        }

        if (tid < 32) {
            float values[PART];
#pragma unroll
            for (int item = 0; item < PART; item++) {
                values[item] = partial[item][tid];
            }
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
#pragma unroll
                for (int item = 0; item < PART; item++) {
                    const float rhs = __shfl_down_sync(
                        0xffffffffu, values[item], stride);
                    if (tid < stride) {
                        const float other = rhs - corrections[item];
                        const float sum = values[item] + other;
                        corrections[item] =
                            (sum - values[item]) - other;
                        values[item] = sum;
                    }
                }
            }
            if (tid == 0) {
#pragma unroll
                for (int item = 0; item < PART; item++) {
                    if (first + item < rows) output[row + (size_t)outputRows * item] =
                        (half)values[item];
                }
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}

namespace {
using KernelJson = json11::Json;
const fastllm::kernels::Family halfMultiLinearFamily{6,"linear.multi.fp16",__DATE__ " " __TIME__,{
    {"cuda.linear.multi.fp16.reference",KernelJson::object{{"backend","cuda"},{"operation","independent FP16 projections"},{"rows","arbitrary; legacy GEMV/GEMM reference"}}},
    {"cuda.linear.multi.fp16.cublas",KernelJson::object{{"backend","cuda"},{"operation","independent cuBLAS projections"},{"rows","arbitrary"}}},
    {"cuda.linear.multi.fp16.tile4",KernelJson::object{{"backend","cuda"},{"operation","merged projection grid; 4-row register tile"},{"rows","arbitrary, masked tail"}}},
    {"cuda.linear.multi.fp16.tile8",KernelJson::object{{"backend","cuda"},{"operation","merged projection grid; 8-row register tile"},{"rows","arbitrary, masked tail"}}}
}};
const bool halfMultiLinearRegistered=[] {fastllm::kernels::Register(&halfMultiLinearFamily);return true;}();
struct HalfMultiLinearCase {
    const half *input;
    const half *weights[FASTLLM_HALF_MULTI_LINEAR_MAX];
    half *outputs[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int widths[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int rows,columns,count,total;
};
std::string HalfMultiLinearUnsupported(void *,int) {return "";}
template<int TILE> void LaunchHalfMultiLinear(const HalfMultiLinearCase &c) {
    // Only physical grid.y is bounded. Large logical batches use more tiles.
    for(int first=0;first<c.rows;) {
        const int rows=std::min(c.rows-first,65535*TILE);
        bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if constexpr (TILE == 1) {
            if (rows == 1 && (c.columns & 7) == 0 && FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(c.total, 1); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                launchedPdl = (cudaLaunchKernelEx(&cfg, FastllmHalfMultiLinearExactKernel<1, true>,
                    c.input+size_t(first)*c.columns,c.weights[0],c.weights[1],c.weights[2],c.weights[3],
                    c.outputs[0]+size_t(first)*c.widths[0],c.outputs[1]?c.outputs[1]+size_t(first)*c.widths[1]:nullptr,
                    c.outputs[2]?c.outputs[2]+size_t(first)*c.widths[2]:nullptr,c.outputs[3]?c.outputs[3]+size_t(first)*c.widths[3]:nullptr,
                    c.widths[0],c.widths[1],c.widths[2],c.widths[3],c.columns,rows) == cudaSuccess);
            }
        }
#endif
        if (!launchedPdl) {
            if constexpr (TILE == 1) {
                if (rows == 1 && (c.columns & 7) == 0 && FastllmCudaRuntimeArch() == 75) {
                    FastllmHalfMultiLinearSm75Warp1RowKernel<<<(c.total + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                        c.input + size_t(first) * c.columns, c.weights[0], c.weights[1], c.weights[2], c.weights[3],
                        c.outputs[0] + size_t(first) * c.widths[0],
                        c.outputs[1] ? c.outputs[1] + size_t(first) * c.widths[1] : nullptr,
                        c.outputs[2] ? c.outputs[2] + size_t(first) * c.widths[2] : nullptr,
                        c.outputs[3] ? c.outputs[3] + size_t(first) * c.widths[3] : nullptr,
                        c.widths[0], c.widths[1], c.widths[2], c.widths[3], c.total, c.columns);
                    first += rows;
                    continue;
                }
            }
            FastllmHalfMultiLinearExactKernel<TILE, false><<<dim3(c.total,(rows+TILE-1)/TILE),256,0,cudaStreamPerThread>>>(
                c.input+size_t(first)*c.columns,c.weights[0],c.weights[1],c.weights[2],c.weights[3],
                c.outputs[0]+size_t(first)*c.widths[0],c.outputs[1]?c.outputs[1]+size_t(first)*c.widths[1]:nullptr,
                c.outputs[2]?c.outputs[2]+size_t(first)*c.widths[2]:nullptr,c.outputs[3]?c.outputs[3]+size_t(first)*c.widths[3]:nullptr,
                c.widths[0],c.widths[1],c.widths[2],c.widths[3],c.columns,rows);
        }
        first+=rows;
    }
}


static bool TrySm70HalfPrefill(const void *input, const void *weight, void *output,
                              int rows, int columns, int width) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    return rows >= 1024 && width >= 2048 && (columns % 8) == 0 && (width % 8) == 0 &&
           input != output && FastllmCudaRuntimeArch() == 70 &&
           fastllm_bf16_lt::Matmul(input, weight, output, rows, columns, width,
                                   CUDA_R_16F, 0, false, CUBLAS_COMPUTE_16F);
#else
    return false;
#endif
}

bool RunHalfMultiLinear(void *opaque,int impl) {
    const auto &c=*static_cast<HalfMultiLinearCase *>(opaque);
    if (impl == 0 && c.rows > 8 && c.rows <= 64 && c.total <= 256) {
        LaunchHalfMultiLinear<8>(c);
    } else if(impl==1 || (impl==0 && c.rows>8)) {
        const half alpha=__float2half_rn(1),beta=__float2half_rn(0);
        for(int i=0;i<c.count;++i) {
            if (TrySm70HalfPrefill(c.input, c.weights[i], c.outputs[i], c.rows, c.columns, c.widths[i]))
                continue;
            auto status=cublasGemmEx(getFastllmCublasHandle(),CUBLAS_OP_T,CUBLAS_OP_N,
                c.widths[i],c.rows,c.columns,&alpha,c.weights[i],CUDA_R_16F,c.columns,
                c.input,CUDA_R_16F,c.columns,&beta,c.outputs[i],CUDA_R_16F,c.widths[i],
                CUDA_R_16F,static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
            if(status!=CUBLAS_STATUS_SUCCESS)return false;
        }
    } else if(impl==2) LaunchHalfMultiLinear<4>(c);
    else if(impl==3) LaunchHalfMultiLinear<8>(c);
    else {
        switch(c.rows) {
#define FASTLLM_MULTI_CASE(N) case N: LaunchHalfMultiLinear<N>(c);break
            FASTLLM_MULTI_CASE(1);FASTLLM_MULTI_CASE(2);FASTLLM_MULTI_CASE(3);FASTLLM_MULTI_CASE(4);
            FASTLLM_MULTI_CASE(5);FASTLLM_MULTI_CASE(6);FASTLLM_MULTI_CASE(7);FASTLLM_MULTI_CASE(8);
#undef FASTLLM_MULTI_CASE
            default:return false;
        }
    }
    return cudaPeekAtLastError()==cudaSuccess;
}
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {
struct FastllmHalfMultiLinearTCSpec {
    const half *w[4];
    half *out[4];
    int k[4];
    int tileOff[5];
    int count;
};

__device__ __forceinline__ void FastllmFp16MmaM16N8K16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void FastllmStage16Cg(void *sdst, const void *gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gsrc));
#else
    *reinterpret_cast<int4 *>(sdst) = *reinterpret_cast<const int4 *>(gsrc);
#endif
}

__device__ __forceinline__ void FastllmStage16Ca(void *sdst, const void *gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gsrc));
#else
    *reinterpret_cast<int4 *>(sdst) = *reinterpret_cast<const int4 *>(gsrc);
#endif
}

// General SM75+ Coalesced Tensor Core Multi-Linear FP16 GEMM (1..8 rows, up to 4 matrices).
// Eliminates separate kernel launches and redundant A reads across GDN (qkv+z+beta+alpha) and QSA (q+k+v)
// without repacking weights.
template <int WARPS, int STAGES, int K_SUB, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16MultiLinearTCKernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearTCSpec spec,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3, "1-sync ring buffer requires STAGES >= 3");
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
#else
    constexpr int EFF_STAGES = 1;
#endif
    constexpr int K_STEP = WARPS * 16 * K_SUB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    if (tileId >= spec.tileOff[spec.count]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    int mIdx = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < spec.count && tileId >= spec.tileOff[i]) mIdx = i;
    }
    const half * __restrict__ W = spec.w[mIdx];
    half * __restrict__ C = spec.out[mIdx];
    const int K = spec.k[mIdx];
    const int ctaOut = (tileId - spec.tileOff[mIdx]) * 16;

    union SharedBuf {
        struct {
            __align__(16) half sW[EFF_STAGES][16][K_STEP];
            __align__(16) half sA[EFF_STAGES][8][K_STEP];
        } stage;
        float sRed[WARPS][16][8];
    };
    __shared__ SharedBuf smem;

    const int nSteps = M / K_STEP;
    constexpr int W_VECS = (16 * K_STEP) / 8;
    constexpr int A_VECS = (8 * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;
    constexpr int INFLIGHT = STAGES - 2;
    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (ctaOut + r < K) {
                FastllmStage16Cg(&smem.stage.sW[stg][r][cs], W + size_t(ctaOut + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };
    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (r < N) {
                FastllmStage16Ca(&smem.stage.sA[stg][r][cs], A + size_t(r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

#if __CUDA_ARCH__ >= 800
    const int preload = min(INFLIGHT, nSteps);
    if (preload > 0) {
        issueW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, 0);
        asm volatile("cp.async.commit_group;\n");
        for (int s = 1; s < preload; ++s) {
            issueW(s, s);
            issueA(s, s);
            asm volatile("cp.async.commit_group;\n");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }
#endif

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int step = 0; step < nSteps; ++step) {
#if __CUDA_ARCH__ >= 800
        const int cur = step % STAGES;
        if (step + preload < nSteps) {
            const int nxt = (step + preload) % STAGES;
            issueW(nxt, step + preload);
            issueA(nxt, step + preload);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#else
        const int cur = 0;
        issueW(0, step);
        issueA(0, step);
#endif
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUB; ++sub) {
            const int kOff = (warp * K_SUB + sub) * 16;
            const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[cur][aRow][swz(aRow, kOff + aCol)]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmFp16MmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#if __CUDA_ARCH__ < 800
        if (step + 1 < nSteps) __syncthreads();
#endif
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
    smem.sRed[warp][g][t * 2] = d0;
    smem.sRed[warp][g][t * 2 + 1] = d1;
    smem.sRed[warp][g + 8][t * 2] = d2;
    smem.sRed[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

    if (tid < 128) {
        const int oc = tid >> 3, r = tid & 7;
        if (r < N && ctaOut + oc < K) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smem.sRed[w][oc][r];
            C[size_t(r) * K + ctaOut + oc] = __float2half_rn(sum);
        }
    }
#endif
}

template <int WARPS, int STAGES, int K_SUB, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16MultiLinearTC16Kernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearTCSpec spec,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3, "1-sync ring buffer requires STAGES >= 3");
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
#else
    constexpr int EFF_STAGES = 1;
#endif
    constexpr int K_STEP = WARPS * 16 * K_SUB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int rowBaseN = blockIdx.y * 16;
    if (tileId >= spec.tileOff[spec.count] || rowBaseN >= N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(16, N - rowBaseN);

    int mIdx = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < spec.count && tileId >= spec.tileOff[i]) mIdx = i;
    }
    const half * __restrict__ W = spec.w[mIdx];
    half * __restrict__ C = spec.out[mIdx];
    const int K = spec.k[mIdx];
    const int ctaOut = (tileId - spec.tileOff[mIdx]) * 16;

    union SharedBuf {
        struct {
            __align__(16) half sW[EFF_STAGES][16][K_STEP];
            __align__(16) half sA[EFF_STAGES][16][K_STEP];
        } stage;
        float sRed[WARPS][16][16];
    };
    __shared__ SharedBuf smem;

    const int nSteps = M / K_STEP;
    constexpr int W_VECS = (16 * K_STEP) / 8;
    constexpr int A_VECS = (16 * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;
    constexpr int INFLIGHT = STAGES - 2;
    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (ctaOut + r < K) {
                FastllmStage16Cg(&smem.stage.sW[stg][r][cs], W + size_t(ctaOut + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };
    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (r < rowN) {
                FastllmStage16Ca(&smem.stage.sA[stg][r][cs], A + size_t(rowBaseN + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

#if __CUDA_ARCH__ >= 800
    const int preload = min(INFLIGHT, nSteps);
    if (preload > 0) {
        issueW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, 0);
        asm volatile("cp.async.commit_group;\n");
        for (int s = 1; s < preload; ++s) {
            issueW(s, s);
            issueA(s, s);
            asm volatile("cp.async.commit_group;\n");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }
#endif

    float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int step = 0; step < nSteps; ++step) {
#if __CUDA_ARCH__ >= 800
        const int cur = step % STAGES;
        if (step + preload < nSteps) {
            const int nxt = (step + preload) % STAGES;
            issueW(nxt, step + preload);
            issueA(nxt, step + preload);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#else
        const int cur = 0;
        issueW(0, step);
        issueA(0, step);
#endif
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUB; ++sub) {
            const int kOff = (warp * K_SUB + sub) * 16;
            const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int ar = nt * 8 + aRow;
                const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[cur][ar][swz(ar, kOff + aCol)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(aAddr));
                FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#if __CUDA_ARCH__ < 800
        if (step + 1 < nSteps) __syncthreads();
#endif
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        smem.sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        smem.sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
    for (int idx = tid; idx < 256; idx += WARPS * 32) {
        const int oc = idx >> 4, r = idx & 15;
        if (r < rowN && ctaOut + oc < K) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smem.sRed[w][oc][r];
            C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(sum);
        }
    }
#endif
}

// General SM80+ 1-Sync 4-Stage Split-K Coalesced Tensor Core FP16 GEMM for small-K / large-M (e.g. o_proj 2048x4096).



template <int WARPS, int STAGES, int K_SUB, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16MultiLinearTC32Kernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearTCSpec spec,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3, "1-sync ring buffer requires STAGES >= 3");
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
#else
    constexpr int EFF_STAGES = 1;
#endif
    constexpr int K_STEP = WARPS * 16 * K_SUB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int rowBaseN = blockIdx.y * 32;
    if (tileId >= spec.tileOff[spec.count] || rowBaseN >= N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(32, N - rowBaseN);

    int mIdx = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < spec.count && tileId >= spec.tileOff[i]) mIdx = i;
    }
    const half * __restrict__ W = spec.w[mIdx];
    half * __restrict__ C = spec.out[mIdx];
    const int K = spec.k[mIdx];
    const int ctaOut = (tileId - spec.tileOff[mIdx]) * 16;

    union SharedBuf {
        struct {
            __align__(16) half sW[EFF_STAGES][16][K_STEP];
            __align__(16) half sA[EFF_STAGES][32][K_STEP];
        } stage;
        float sRed[WARPS][16][32];
    };
    __shared__ SharedBuf smem;

    const int nSteps = M / K_STEP;
    constexpr int W_VECS = (16 * K_STEP) / 8;
    constexpr int A_VECS = (32 * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;
    constexpr int INFLIGHT = STAGES - 2;
    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (ctaOut + r < K) {
                FastllmStage16Cg(&smem.stage.sW[stg][r][cs], W + size_t(ctaOut + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };
    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (r < rowN) {
                FastllmStage16Ca(&smem.stage.sA[stg][r][cs], A + size_t(rowBaseN + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

#if __CUDA_ARCH__ >= 800
    const int preload = min(INFLIGHT, nSteps);
    if (preload > 0) {
        issueW(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, 0);
        asm volatile("cp.async.commit_group;\n");
        for (int s = 1; s < preload; ++s) {
            issueW(s, s);
            issueA(s, s);
            asm volatile("cp.async.commit_group;\n");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }
#endif

    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
    float d2[4] = {0.f, 0.f, 0.f, 0.f}, d3[4] = {0.f, 0.f, 0.f, 0.f};
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int step = 0; step < nSteps; ++step) {
#if __CUDA_ARCH__ >= 800
        const int cur = step % STAGES;
        if (step + preload < nSteps) {
            const int nxt = (step + preload) % STAGES;
            issueW(nxt, step + preload);
            issueA(nxt, step + preload);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#else
        const int cur = 0;
        issueW(0, step);
        issueA(0, step);
#endif
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUB; ++sub) {
            const int kOff = (warp * K_SUB + sub) * 16;
            const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int ar = nt * 8 + aRow;
                const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[cur][ar][swz(ar, kOff + aCol)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(aAddr));
                FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#if __CUDA_ARCH__ < 800
        if (step + 1 < nSteps) __syncthreads();
#endif
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        smem.sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        smem.sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
    for (int idx = tid; idx < 512; idx += WARPS * 32) {
        const int oc = idx >> 5, r = idx & 31;
        if (r < rowN && ctaOut + oc < K) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smem.sRed[w][oc][r];
            C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(sum);
        }
    }
#endif
}

template <int RT, int WARPS, int STAGES, int K_SUB, int SPLIT_K, bool PDL = false>

__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16SplitKTCKernel(
        const half * __restrict__ A,
        const half * __restrict__ W,
        half * __restrict__ C,
        float * __restrict__ partials,
        int * __restrict__ arriveCount,
        int N, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert((RT == 1 || RT == 2 || RT == 4) && STAGES >= 3 && SPLIT_K >= 1);
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
#else
    constexpr int EFF_STAGES = 1;
#endif
    constexpr int RN = RT * 8;
    constexpr int RN_SHIFT = (RT == 4) ? 5 : ((RT == 2) ? 4 : 3);
    constexpr int TILE_ELEMS = 16 * RN;
    constexpr int K_STEP = WARPS * 16 * K_SUB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int nTile = blockIdx.z;
    const int ctaOut = tileId * 16;
    const int rowBaseN = nTile * RN;
    if (ctaOut >= K || rowBaseN >= N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(RN, N - rowBaseN);
    const int tileSlot = tileId * gridDim.z + nTile;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    union SharedBuf {
        struct {
            __align__(16) half sW[EFF_STAGES][16][K_STEP];
            __align__(16) half sA[EFF_STAGES][RN][K_STEP];
        } stage;
        float sRed[WARPS][16][RN];
    };
    __shared__ SharedBuf smem;
    __shared__ int sIsLast;

    constexpr int W_VECS = (16 * K_STEP) / 8;
    constexpr int A_VECS = (RN * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;
    constexpr int INFLIGHT = STAGES - 2;
    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            FastllmStage16Cg(&smem.stage.sW[stg][r][cs], W + size_t(ctaOut + r) * M + kBase + c);
        }
    };
    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (r < rowN) {
                FastllmStage16Ca(&smem.stage.sA[stg][r][cs], A + size_t(rowBaseN + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
    };

#if __CUDA_ARCH__ >= 800
    const int preload = min(INFLIGHT, mySteps);
    if (preload > 0) {
        issueW(0, stepStart);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, stepStart);
        asm volatile("cp.async.commit_group;\n");
        for (int s = 1; s < preload; ++s) {
            issueW(s, stepStart + s);
            issueA(s, stepStart + s);
            asm volatile("cp.async.commit_group;\n");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }
#endif

    float d0[RT], d1[RT], d2[RT], d3[RT];
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) {
        d0[nt] = 0.f; d1[nt] = 0.f; d2[nt] = 0.f; d3[nt] = 0.f;
    }
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int i = 0; i < mySteps; ++i) {
#if __CUDA_ARCH__ >= 800
        const int cur = i % STAGES;
        if (i + preload < mySteps) {
            const int nxt = (i + preload) % STAGES;
            issueW(nxt, stepStart + i + preload);
            issueA(nxt, stepStart + i + preload);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#else
        const int cur = 0;
        issueW(0, stepStart + i);
        issueA(0, stepStart + i);
#endif
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUB; ++sub) {
            const int kOff = (warp * K_SUB + sub) * 16;
            const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[cur][wRow][swz(wRow, kOff + wCol)]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
            for (int nt = 0; nt < RT; ++nt) {
                const int ar = nt * 8 + aRow;
                const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[cur][ar][swz(ar, kOff + aCol)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(aAddr));
                FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#if __CUDA_ARCH__ < 800
        if (i + 1 < mySteps) __syncthreads();
#endif
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) {
        smem.sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        smem.sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        smem.sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < TILE_ELEMS; idx += WARPS * 32) {
        const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += smem.sRed[w][oc][r];
        if constexpr (SPLIT_K == 1) {
            if (r < rowN) C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(sum);
        } else {
            partials[(size_t(tileSlot) * SPLIT_K + splitId) * TILE_ELEMS + idx] = sum;
        }
    }
    if constexpr (SPLIT_K == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    if constexpr (SPLIT_K > 1) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int arr = atomicAdd(arriveCount + tileSlot, 1) + 1;
            sIsLast = (arr == SPLIT_K) ? 1 : 0;
            if (sIsLast) arriveCount[tileSlot] = 0;
        }
        __syncthreads();
        if (sIsLast) {
#pragma unroll
            for (int idx = tid; idx < TILE_ELEMS; idx += WARPS * 32) {
                const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
                if (r < rowN) {
                    float total = 0.f;
#pragma unroll
                    for (int sp = 0; sp < SPLIT_K; ++sp) {
                        float pv;
                        asm volatile("ld.global.cg.f32 %0, [%1];\n"
                                     : "=f"(pv)
                                     : "l"(partials + (size_t(tileSlot) * SPLIT_K + sp) * TILE_ELEMS + idx));
                        total += pv;
                    }
                    C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(total);
                }
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
#endif
}

template <int WARPS, int STAGES, int K_SUB, int SPLIT_K>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16SplitKTC16Kernel(
        const half * __restrict__ A,
        const half * __restrict__ W,
        half * __restrict__ C,
        float * __restrict__ partials16,
        int * __restrict__ arriveCount16,
        int N, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3 && SPLIT_K >= 1);
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
#else
    constexpr int EFF_STAGES = 1;
#endif
    constexpr int K_STEP = WARPS * 16 * K_SUB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int nTile = blockIdx.z;
    const int ctaOut = tileId * 16;
    const int rowBaseN = nTile * 16;
    if (ctaOut >= K || rowBaseN >= N) return;
    const int rowN = min(16, N - rowBaseN);
    const int tileSlot = tileId * gridDim.z + nTile;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    __shared__ __align__(16) half sW[EFF_STAGES][16][K_STEP];
    __shared__ __align__(16) half sA[EFF_STAGES][16][K_STEP];
    __shared__ float sRed[WARPS][16][16];
    __shared__ int sIsLast;

    constexpr int W_VECS = (16 * K_STEP) / 8;
    constexpr int A_VECS = (16 * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;
    constexpr int INFLIGHT = STAGES - 2;

    auto issue = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            FastllmStage16Cg(&sW[stg][r][c], W + size_t(ctaOut + r) * M + kBase + c);
        }
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            if (r < rowN) {
                FastllmStage16Ca(&sA[stg][r][c], A + size_t(rowBaseN + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&sA[stg][r][c]) = {0, 0, 0, 0};
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

#if __CUDA_ARCH__ >= 800
    const int preload = min(INFLIGHT, mySteps);
    for (int s = 0; s < preload; ++s) issue(s, stepStart + s);
#endif

    float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int i = 0; i < mySteps; ++i) {
#if __CUDA_ARCH__ >= 800
        const int cur = i % STAGES;
        if (i + preload < mySteps) {
            issue((i + preload) % STAGES, stepStart + i + preload);
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#else
        const int cur = 0;
        issue(0, stepStart + i);
#endif
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUB; ++sub) {
            const int kOff = (warp * K_SUB + sub) * 16;
            const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[cur][nt * 8 + aRow][kOff + aCol]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(aAddr));
                FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#if __CUDA_ARCH__ < 800
        if (i + 1 < mySteps) __syncthreads();
#endif
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 256; idx += WARPS * 32) {
        const int oc = idx >> 4, r = idx & 15;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += sRed[w][oc][r];
        if constexpr (SPLIT_K == 1) {
            if (r < rowN) C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(sum);
        } else {
            partials16[(size_t(tileSlot) * SPLIT_K + splitId) * 256 + idx] = sum;
        }
    }
    if constexpr (SPLIT_K > 1) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int arr = atomicAdd(arriveCount16 + tileSlot, 1) + 1;
            sIsLast = (arr == SPLIT_K) ? 1 : 0;
            if (sIsLast) arriveCount16[tileSlot] = 0;
        }
        __syncthreads();
        if (sIsLast) {
#pragma unroll
            for (int idx = tid; idx < 256; idx += WARPS * 32) {
                const int oc = idx >> 4, r = idx & 15;
                if (r < rowN) {
                    float total = 0.f;
#pragma unroll
                    for (int sp = 0; sp < SPLIT_K; ++sp) {
                        total += partials16[(size_t(tileSlot) * SPLIT_K + sp) * 256 + idx];
                    }
                    C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(total);
                }
            }
        }
    }
#endif
}

// General SM75+ Split-K=8 Tensor Core FP32-input x FP16-weight -> FP32-output (FP16-rounded) GEMM.
// Fuses Float2Half + cuBLAS Kernel2 + splitKreduce + Half2Float for MoE router gate projections (e.g. 256x2048).
template <int WARPS, int STAGES, int K_SUB, int SPLIT_K, bool PDL>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp32Fp16RouterTCKernel(
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ C,
        float * __restrict__ partials,
        int * __restrict__ arriveCount,
        int N, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3 && SPLIT_K >= 1 && WARPS == 4 && K_SUB == 1);
    constexpr int K_STEP = WARPS * 16 * K_SUB; // 64
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
    constexpr int SMEM_STRIDE = K_STEP;
    constexpr int A_BUFS = 1;
#else
    constexpr int EFF_STAGES = 2;
    constexpr int SMEM_STRIDE = K_STEP + 8;
    constexpr int A_BUFS = 2;
#endif
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int ctaOut = tileId * 16;
    if (ctaOut >= K) return;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    __shared__ __align__(16) half sW[EFF_STAGES][16][SMEM_STRIDE];
    __shared__ __align__(16) half sA[A_BUFS][8][SMEM_STRIDE];
    __shared__ float sRed[WARPS][16][8];
    __shared__ int sIsLast;

    constexpr int VECS_PER_ROW = K_STEP / 8;  // 8

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        const int r = tid / VECS_PER_ROW;
        const int c = (tid - r * VECS_PER_ROW) * 8;
        FastllmStage16Cg(&sW[stg][r][c], W + size_t(ctaOut + r) * M + kBase + c);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

#if __CUDA_ARCH__ >= 800
    constexpr int INFLIGHT = STAGES - 2;      // 2
    const int preload = min(INFLIGHT, mySteps);
    for (int s = 0; s < preload; ++s) issueW(s, stepStart + s);
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;
    const int loadRow = tid >> 4;        // 0..7
    const int loadCol = (tid & 15) * 4;  // 0..60 (1 float4 per thread = 8*64 floats!)

#if __CUDA_ARCH__ >= 800
    for (int i = 0; i < mySteps; ++i) {
        const int cur = i % STAGES;
        if (i + preload < mySteps) {
            issueW((i + preload) % STAGES, stepStart + i + preload);
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        // Convert A[loadRow, kBase + loadCol .. +3] FP32 -> FP16 into sA
        const int kBase = (stepStart + i) * K_STEP;
        half2 h0 = __float22half2_rn(make_float2(0.f, 0.f)), h1 = h0;
        if (loadRow < N) {
            const float4 v = *reinterpret_cast<const float4 *>(A + size_t(loadRow) * M + kBase + loadCol);
            h0 = __float22half2_rn(make_float2(v.x, v.y));
            h1 = __float22half2_rn(make_float2(v.z, v.w));
        }
        *reinterpret_cast<half2 *>(&sA[0][loadRow][loadCol + 0]) = h0;
        *reinterpret_cast<half2 *>(&sA[0][loadRow][loadCol + 2]) = h1;
        __syncthreads();

        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
        const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[0][aRow][kOff + aCol]));
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
            : "=r"(b0), "=r"(b1) : "r"(aAddr));
        FastllmFp16MmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        if (i + 1 < mySteps) __syncthreads();
    }
#else
    const int wr = tid / VECS_PER_ROW;
    const int wc = (tid - wr * VECS_PER_ROW) * 8;
    if (mySteps > 0) {
        issueW(0, stepStart);
        const int kBase = stepStart * K_STEP;
        half2 h0 = __float22half2_rn(make_float2(0.f, 0.f)), h1 = h0;
        if (loadRow < N) {
            const float4 v = *reinterpret_cast<const float4 *>(A + size_t(loadRow) * M + kBase + loadCol);
            h0 = __float22half2_rn(make_float2(v.x, v.y));
            h1 = __float22half2_rn(make_float2(v.z, v.w));
        }
        *reinterpret_cast<half2 *>(&sA[0][loadRow][loadCol + 0]) = h0;
        *reinterpret_cast<half2 *>(&sA[0][loadRow][loadCol + 2]) = h1;
        __syncthreads();
    }
    for (int i = 0; i < mySteps; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        int4 wPref;
        half2 hPref0 = __float22half2_rn(make_float2(0.f, 0.f)), hPref1 = hPref0;
        if (i + 1 < mySteps) {
            const int nkBase = (stepStart + i + 1) * K_STEP;
            wPref = *reinterpret_cast<const int4 *>(W + size_t(ctaOut + wr) * M + nkBase + wc);
            if (loadRow < N) {
                const float4 v = *reinterpret_cast<const float4 *>(A + size_t(loadRow) * M + nkBase + loadCol);
                hPref0 = __float22half2_rn(make_float2(v.x, v.y));
                hPref1 = __float22half2_rn(make_float2(v.z, v.w));
            }
        }
        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
        const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[cur][aRow][kOff + aCol]));
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
            : "=r"(b0), "=r"(b1) : "r"(aAddr));
        FastllmFp16MmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        if (i + 1 < mySteps) {
            *reinterpret_cast<int4 *>(&sW[nxt][wr][wc]) = wPref;
            *reinterpret_cast<half2 *>(&sA[nxt][loadRow][loadCol + 0]) = hPref0;
            *reinterpret_cast<half2 *>(&sA[nxt][loadRow][loadCol + 2]) = hPref1;
            __syncthreads();
        }
    }
#endif
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
    sRed[warp][g][t * 2] = d0;
    sRed[warp][g][t * 2 + 1] = d1;
    sRed[warp][g + 8][t * 2] = d2;
    sRed[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    if (tid < 128) {
        const int oc = tid >> 3, r = tid & 7;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += sRed[w][oc][r];
        partials[(size_t(tileId) * SPLIT_K + splitId) * 128 + tid] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(arriveCount + tileId, 1) + 1;
        sIsLast = (arr == SPLIT_K) ? 1 : 0;
        if (sIsLast) arriveCount[tileId] = 0;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (sIsLast && tid < 128) {
        const int oc = tid >> 3, r = tid & 7;
        if (r < N) {
            float total = 0.f;
#pragma unroll
            for (int sp = 0; sp < SPLIT_K; ++sp) {
                total += partials[(size_t(tileId) * SPLIT_K + sp) * 128 + tid];
            }
            C[size_t(r) * K + ctaOut + oc] = __half2float(__float2half_rn(total));
        }
    }
#endif
}

template <int WARPS, int STAGES, int K_SUB, int SPLIT_K, bool PDL = false>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp32Fp16RouterTC16Kernel(
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ C,
        float * __restrict__ partials16,
        int * __restrict__ arriveCount16,
        int N, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(STAGES >= 3 && SPLIT_K >= 1 && WARPS == 4 && K_SUB == 1);
    constexpr int K_STEP = WARPS * 16 * K_SUB; // 64
#if __CUDA_ARCH__ >= 800
    constexpr int EFF_STAGES = STAGES;
    constexpr int SMEM_STRIDE = K_STEP;
    constexpr int A_BUFS = 1;
#else
    constexpr int EFF_STAGES = 2;
    constexpr int SMEM_STRIDE = K_STEP + 8;
    constexpr int A_BUFS = 2;
#endif
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int nTile = blockIdx.z;
    const int ctaOut = tileId * 16;
    const int rowBaseN = nTile * 16;
    if (ctaOut >= K || rowBaseN >= N) return;
    const int rowN = min(16, N - rowBaseN);
    const int tileSlot = tileId * gridDim.z + nTile;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    __shared__ __align__(16) half sW[EFF_STAGES][16][SMEM_STRIDE];
    __shared__ __align__(16) half sA[A_BUFS][16][SMEM_STRIDE];
    __shared__ float sRed[WARPS][16][16];
    __shared__ int sIsLast;

    constexpr int VECS_PER_ROW = K_STEP / 8;  // 8

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        const int r = tid / VECS_PER_ROW;
        const int c = (tid - r * VECS_PER_ROW) * 8;
        FastllmStage16Cg(&sW[stg][r][c], W + size_t(ctaOut + r) * M + kBase + c);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

#if __CUDA_ARCH__ >= 800
    constexpr int INFLIGHT = STAGES - 2;
    const int preload = min(INFLIGHT, mySteps);
    for (int s = 0; s < preload; ++s) issueW(s, stepStart + s);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

#if __CUDA_ARCH__ >= 800
    for (int i = 0; i < mySteps; ++i) {
        const int cur = i % STAGES;
        if (i + preload < mySteps) {
            issueW((i + preload) % STAGES, stepStart + i + preload);
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        const int kBase = (stepStart + i) * K_STEP;
#pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int lr = idx >> 4;
            const int lc = (idx & 15) * 4;
            half2 h0 = __float22half2_rn(make_float2(0.f, 0.f)), h1 = h0;
            if (lr < rowN) {
                const float4 v = *reinterpret_cast<const float4 *>(A + size_t(rowBaseN + lr) * M + kBase + lc);
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
            *reinterpret_cast<half2 *>(&sA[0][lr][lc + 0]) = h0;
            *reinterpret_cast<half2 *>(&sA[0][lr][lc + 2]) = h1;
        }
        __syncthreads();

        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[0][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
        if (i + 1 < mySteps) __syncthreads();
    }
#else
    const int wr = tid / VECS_PER_ROW;
    const int wc = (tid - wr * VECS_PER_ROW) * 8;
    if (mySteps > 0) {
        issueW(0, stepStart);
        const int kBase = stepStart * K_STEP;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int lr = idx >> 4, lc = (idx & 15) * 4;
            half2 h0 = __float22half2_rn(make_float2(0.f, 0.f)), h1 = h0;
            if (lr < rowN) {
                const float4 v = *reinterpret_cast<const float4 *>(A + size_t(rowBaseN + lr) * M + kBase + lc);
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
            *reinterpret_cast<half2 *>(&sA[0][lr][lc + 0]) = h0;
            *reinterpret_cast<half2 *>(&sA[0][lr][lc + 2]) = h1;
        }
        __syncthreads();
    }
    for (int i = 0; i < mySteps; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        int4 wPref;
        half2 hPref0[2], hPref1[2];
        if (i + 1 < mySteps) {
            const int nkBase = (stepStart + i + 1) * K_STEP;
            wPref = *reinterpret_cast<const int4 *>(W + size_t(ctaOut + wr) * M + nkBase + wc);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int lr = idx >> 4, lc = (idx & 15) * 4;
                if (lr < rowN) {
                    const float4 v = *reinterpret_cast<const float4 *>(A + size_t(rowBaseN + lr) * M + nkBase + lc);
                    hPref0[it] = __float22half2_rn(make_float2(v.x, v.y));
                    hPref1[it] = __float22half2_rn(make_float2(v.z, v.w));
                } else {
                    hPref0[it] = __float22half2_rn(make_float2(0.f, 0.f));
                    hPref1[it] = hPref0[it];
                }
            }
        }
        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[cur][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
        if (i + 1 < mySteps) {
            *reinterpret_cast<int4 *>(&sW[nxt][wr][wc]) = wPref;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int lr = idx >> 4, lc = (idx & 15) * 4;
                *reinterpret_cast<half2 *>(&sA[nxt][lr][lc + 0]) = hPref0[it];
                *reinterpret_cast<half2 *>(&sA[nxt][lr][lc + 2]) = hPref1[it];
            }
            __syncthreads();
        }
    }
#endif
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 256; idx += 128) {
        const int oc = idx >> 4, r = idx & 15;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += sRed[w][oc][r];
        partials16[(size_t(tileSlot) * SPLIT_K + splitId) * 256 + idx] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(arriveCount16 + tileSlot, 1) + 1;
        sIsLast = (arr == SPLIT_K) ? 1 : 0;
        if (sIsLast) arriveCount16[tileSlot] = 0;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (sIsLast) {
#pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int oc = idx >> 4, r = idx & 15;
            if (r < rowN) {
                float total = 0.f;
#pragma unroll
                for (int sp = 0; sp < SPLIT_K; ++sp) {
                    total += partials16[(size_t(tileSlot) * SPLIT_K + sp) * 256 + idx];
                }
                C[size_t(rowBaseN + r) * K + ctaOut + oc] = __half2float(__float2half_rn(total));
            }
        }
    }
#endif
}

} // namespace

static __device__ __forceinline__ float FastllmAccumulateFp32Half8(
        float sum, float4 a, float4 b, uint4 weights) {
    union_half8 w;
    w.in = weights;
    const float2 w0 = __half22float2(w.out2[0]);
    const float2 w1 = __half22float2(w.out2[1]);
    const float2 w2 = __half22float2(w.out2[2]);
    const float2 w3 = __half22float2(w.out2[3]);
    sum = fmaf(a.x, w0.x, sum);
    sum = fmaf(a.y, w0.y, sum);
    sum = fmaf(a.z, w1.x, sum);
    sum = fmaf(a.w, w1.y, sum);
    sum = fmaf(b.x, w2.x, sum);
    sum = fmaf(b.y, w2.y, sum);
    sum = fmaf(b.z, w3.x, sum);
    return fmaf(b.w, w3.y, sum);
}

// Fast 1-row FP32-in x FP16-wt -> FP32-out warp-per-row GEMV (zero smem, zero __syncthreads(), SM90+ PDL).
// 4 warps/CTA = 4 output rows/CTA, matching FP16-rounded router logits cleanly.
template <bool PDL = false>
__global__ __launch_bounds__(128)
void FastllmGemvFp32Fp16WarpToFp32Kernel(
        const float * __restrict__ A, const half * __restrict__ B,
        float * __restrict__ C, int m, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= k) return;
    const half *wRow = B + (size_t)row * m;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        for (int col = lane * 8; col < m; col += 256) {
            if ((lane & 7) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wRow + col));
            }
        }
        cudaGridDependencySynchronize();
    }
#endif

    float acc = 0.0f;
    for (int col = lane * 8; col < m; col += 256) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(wRow + col);
        const float4 a0 = *reinterpret_cast<const float4 *>(A + col);
        const float4 a1 = *reinterpret_cast<const float4 *>(A + col + 4);
        acc = FastllmAccumulateFp32Half8(acc, a0, a1, wv);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, d);
    }
    if (lane == 0) {
        C[row] = __half2float(__float2half_rn(acc));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}



__global__ __launch_bounds__(128)
void FastllmGemvFp32Fp16K1Kernel(
        const float * __restrict__ A, const half * __restrict__ W,
        float * __restrict__ C, int n, int m) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * __restrict__ aRow = A + size_t(row) * m;
    float acc = 0.0f;
    for (int col = tid * 8; col < m; col += 128 * 8) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(W + col);
        const float4 a0 = *reinterpret_cast<const float4 *>(aRow + col);
        const float4 a1 = *reinterpret_cast<const float4 *>(aRow + col + 4);
        const half2 *wh = reinterpret_cast<const half2 *>(&wv);
        const float2 w0 = __half22float2(wh[0]);
        const float2 w1 = __half22float2(wh[1]);
        const float2 w2 = __half22float2(wh[2]);
        const float2 w3 = __half22float2(wh[3]);
        acc = fmaf(a0.x, w0.x, acc);
        acc = fmaf(a0.y, w0.y, acc);
        acc = fmaf(a0.z, w1.x, acc);
        acc = fmaf(a0.w, w1.y, acc);
        acc = fmaf(a1.x, w2.x, acc);
        acc = fmaf(a1.y, w2.y, acc);
        acc = fmaf(a1.z, w3.x, acc);
        acc = fmaf(a1.w, w3.y, acc);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, d);
    }
    __shared__ float sWarp[4];
    if (lane == 0) sWarp[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        C[row] = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    }
}


namespace {

template <int MAX_B, int SK, bool PDL>
__global__ __launch_bounds__(128)
void Qwen4FusedRouter256Top8Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ partials,
        int * __restrict__ arriveCounter,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int n, int m, float routeScale) {
    extern __shared__ float sx[];
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = blockIdx.x;   // 0..31 (8 experts/CTA -> 256 experts)
    const int sp = blockIdx.y;     // 0..SK-1
    const int kPerSplit = m / SK;
    const int kStart = sp * kPerSplit;
    const int e0 = tile * 8 + warp * 2;
    const int e1 = e0 + 1;
    const half *wPtr0 = weight + size_t(e0) * m + kStart;
    const half *wPtr1 = weight + size_t(e1) * m + kStart;

    // Preload constant router weights before PDL wait so weight DRAM latency
    // overlaps with the tail of the preceding kernel (e.g., HcTcUp256Kernel).
    uint4 w0a{}, w1a{}, w0b{}, w1b{};
    if (kPerSplit == 512) {
        const int c0 = lane * 8;
        w0a = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + c0));
        w1a = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + c0));
        w0b = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + c0 + 256));
        w1b = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + c0 + 256));
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
    }
#endif

    for (int b = 0; b < n; ++b) {
        const float *src = input + size_t(b) * m + kStart;
        float *dst = sx + size_t(b) * kPerSplit;
        for (int c = tid * 4; c < kPerSplit; c += 128 * 4) {
            *reinterpret_cast<float4 *>(dst + c) = *reinterpret_cast<const float4 *>(src + c);
        }
    }
    __syncthreads();

    float acc0[MAX_B];
    float acc1[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    auto accumChunk = [&](int col, const uint4 &wv0, const uint4 &wv1) {
        const half2 *h0 = reinterpret_cast<const half2 *>(&wv0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&wv1);
        const float2 f00 = __half22float2(h0[0]);
        const float2 f01 = __half22float2(h0[1]);
        const float2 f02 = __half22float2(h0[2]);
        const float2 f03 = __half22float2(h0[3]);
        const float2 f10 = __half22float2(h1[0]);
        const float2 f11 = __half22float2(h1[1]);
        const float2 f12 = __half22float2(h1[2]);
        const float2 f13 = __half22float2(h1[3]);
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n) {
                const float *xb = sx + size_t(b) * kPerSplit + col;
                const float4 a0 = *reinterpret_cast<const float4 *>(xb);
                const float4 a1 = *reinterpret_cast<const float4 *>(xb + 4);
                acc0[b] = fmaf(a0.x, f00.x, acc0[b]);
                acc0[b] = fmaf(a0.y, f00.y, acc0[b]);
                acc0[b] = fmaf(a0.z, f01.x, acc0[b]);
                acc0[b] = fmaf(a0.w, f01.y, acc0[b]);
                acc0[b] = fmaf(a1.x, f02.x, acc0[b]);
                acc0[b] = fmaf(a1.y, f02.y, acc0[b]);
                acc0[b] = fmaf(a1.z, f03.x, acc0[b]);
                acc0[b] = fmaf(a1.w, f03.y, acc0[b]);

                acc1[b] = fmaf(a0.x, f10.x, acc1[b]);
                acc1[b] = fmaf(a0.y, f10.y, acc1[b]);
                acc1[b] = fmaf(a0.z, f11.x, acc1[b]);
                acc1[b] = fmaf(a0.w, f11.y, acc1[b]);
                acc1[b] = fmaf(a1.x, f12.x, acc1[b]);
                acc1[b] = fmaf(a1.y, f12.y, acc1[b]);
                acc1[b] = fmaf(a1.z, f13.x, acc1[b]);
                acc1[b] = fmaf(a1.w, f13.y, acc1[b]);
            }
        }
    };
    if (kPerSplit == 512) {
        const int c0 = lane * 8;
        accumChunk(c0, w0a, w1a);
        accumChunk(c0 + 256, w0b, w1b);
    } else {
        for (int col = lane * 8; col < kPerSplit; col += 256) {
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + col));
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + col));
            accumChunk(col, wv0, wv1);
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < n) {
            float v0 = acc0[b], v1 = acc1[b];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, d);
                v1 += __shfl_xor_sync(0xffffffffu, v1, d);
            }
            if (lane == 0) {
                float *dst = partials + (size_t(b) * SK + sp) * EXPERTS;
                __stcg(dst + e0, v0);
                __stcg(dst + e1, v1);
            }
        }
    }
    __syncthreads();
    __threadfence();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sIsLast = (arr == 32 * SK) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (!sIsLast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    __threadfence();
    for (int b = warp; b < n; b += 4) {
        const float *rowPartials = partials + size_t(b) * SK * EXPERTS;
        float vals[8];
        int eids[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            eids[i] = lane * 4 + i;
            eids[4 + i] = 128 + lane * 4 + i;
            vals[i] = 0.0f;
            vals[4 + i] = 0.0f;
        }
#pragma unroll
        for (int sIdx = 0; sIdx < SK; ++sIdx) {
            const float *p = rowPartials + size_t(sIdx) * EXPERTS;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vals[i] += __ldcg(p + lane * 4 + i);
                vals[4 + i] += __ldcg(p + 128 + lane * 4 + i);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!isfinite(vals[j])) vals[j] = -1.0e38f;
        }

        float myTopVal = -1.0e38f;
        int myTopId = 256;
        float prevVal = -1.0e38f;
        bool hasTie = false;

#pragma unroll
        for (int step = 0; step <= TOPK; ++step) {
            float bestV = vals[0];
            int bestI = eids[0];
            int bestSlot = 0;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (vals[j] > bestV || (vals[j] == bestV && eids[j] < bestI)) {
                    bestV = vals[j];
                    bestI = eids[j];
                    bestSlot = j;
                }
            }
            float wV = bestV;
            int wI = bestI;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
                const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
                if (oV > wV || (oV == wV && oI < wI)) {
                    wV = oV;
                    wI = oI;
                }
            }
            if (step < TOPK) {
                if (bestI == wI) {
                    vals[bestSlot] = -1.0e38f;
                    eids[bestSlot] = 1024;
                }
                if (lane == step) {
                    myTopVal = wV;
                    myTopId = wI;
                }
                if (step == TOPK - 1) prevVal = wV;
            } else {
                hasTie = (wV == prevVal);
            }
        }
        (void)hasTie;

        const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
        const float value = (lane < TOPK && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
        float sum = value;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < TOPK) {
            const int safeId = (myTopId >= 0 && myTopId < EXPERTS) ? myTopId : lane;
            __stcg(outIndex + size_t(b) * TOPK + lane, safeId);
            __stcg(outScore + size_t(b) * TOPK + lane, value / sum * routeScale);
        }
    }
    __syncthreads();
    __threadfence();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// SM75 1-wave 32-CTA FP32xFP16 Router GEMV + L2-cached 1-warp/row Top-8 Select.
// Eliminates 128-CTA 3-wave atomicAdd(arriveCounter) + __stcg/__ldcg + double __threadfence.
template <int MAX_B>
__global__ __launch_bounds__(128, 2)
void FastllmSm75Router256GemvKernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ logits,
        int n, int m) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int e = (blockIdx.x << 2) + warp; // 0..255 (64 CTAs x 4 warps = all 56 SMs saturated!)
    for (int b = 0; b < n; ++b) {
        const float *src = input + size_t(b) * m;
        float *dst = sx + size_t(b) * m;
        for (int c = tid * 4; c < m; c += 128 * 4) {
            *reinterpret_cast<float4 *>(dst + c) = __ldg(reinterpret_cast<const float4 *>(src + c));
        }
    }
    __syncthreads();
    const half *wPtr = weight + size_t(e) * m;
    float acc[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;
    for (int col = lane * 8; col < m; col += 256) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
        const half2 *h = reinterpret_cast<const half2 *>(&wv);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n) {
                const float *xb = sx + size_t(b) * m + col;
                const float4 a0 = *reinterpret_cast<const float4 *>(xb);
                const float4 a1 = *reinterpret_cast<const float4 *>(xb + 4);
                acc[b] = fmaf(a0.x, f0.x, acc[b]);
                acc[b] = fmaf(a0.y, f0.y, acc[b]);
                acc[b] = fmaf(a0.z, f1.x, acc[b]);
                acc[b] = fmaf(a0.w, f1.y, acc[b]);
                acc[b] = fmaf(a1.x, f2.x, acc[b]);
                acc[b] = fmaf(a1.y, f2.y, acc[b]);
                acc[b] = fmaf(a1.z, f3.x, acc[b]);
                acc[b] = fmaf(a1.w, f3.y, acc[b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < n) {
            float v = acc[b];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) logits[size_t(b) * 256 + e] = v;
        }
    }
}

// M11C-1b: Zero-atomic n=1 SM75 Router256 GEMV (256 CTAs x 64T = 2 warps/expert, 9.1 warps/SM, 1 wave, 0 atomics, 0 threadfence!)
__global__ __launch_bounds__(64, 16)
void FastllmSm75Router256GemvNoAtomic1Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ logits,
        int m) {
    __shared__ float sW0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.x;
    const half *wPtr = weight + size_t(e) * m;
    float acc = 0.0f;
#pragma unroll 2
    for (int col = tid * 8; col < m; col += 64 * 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
        const half2 *h = reinterpret_cast<const half2 *>(&wv);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(input + col));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(input + col + 4));
        acc = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, fmaf(a0.w, f1.y, acc))));
        acc = fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, fmaf(a1.w, f3.y, acc))));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (tid == 32) sW0 = acc;
    __syncthreads();
    if (tid == 0) logits[e] = acc + sW0;
}

// M12A-v2: Zero-atomic 256-CTA x 32T Router256 GEMV (4.78 us on T10, zero __threadfence/atomicAdd L2 stall!).
__global__ __launch_bounds__(32, 16)
void FastllmSm75Router256GemvNoAtomic32Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ logits,
        int m) {
    const int lane = threadIdx.x;
    const int e = blockIdx.x;
    const half *wPtr = weight + size_t(e) * m;
    float acc = 0.0f;
#pragma unroll 2
    for (int col = lane * 8; col < m; col += 32 * 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
        const half2 *h = reinterpret_cast<const half2 *>(&wv);
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(input + col));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(input + col + 4));
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        acc = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, fmaf(a0.w, f1.y, acc))));
        acc = fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, fmaf(a1.w, f3.y, acc))));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0) logits[e] = acc;
}

__global__ __launch_bounds__(32)
void FastllmSm75Router256Top8ReduceKernel(
        const float * __restrict__ logits,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        float routeScale) {
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 8;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const float *row = logits + size_t(b) * EXPERTS;
    float vals[8];
    int eids[8];
    const float4 v0 = __ldg(reinterpret_cast<const float4 *>(row + lane * 4));
    const float4 v1 = __ldg(reinterpret_cast<const float4 *>(row + 128 + lane * 4));
    vals[0] = v0.x; vals[1] = v0.y; vals[2] = v0.z; vals[3] = v0.w;
    vals[4] = v1.x; vals[5] = v1.y; vals[6] = v1.z; vals[7] = v1.w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        eids[i] = lane * 4 + i;
        eids[4 + i] = 128 + lane * 4 + i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (!isfinite(vals[j])) vals[j] = -1.0e38f;
    }
    float myTopVal = -1.0e38f;
    int myTopId = 256;
#pragma unroll
    for (int step = 0; step < TOPK; ++step) {
        float bestV = vals[0];
        int bestI = eids[0];
        int bestSlot = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (vals[j] > bestV || (vals[j] == bestV && eids[j] < bestI)) {
                bestV = vals[j]; bestI = eids[j]; bestSlot = j;
            }
        }
        float wV = bestV;
        int wI = bestI;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
            const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
            if (oV > wV || (oV == wV && oI < wI)) { wV = oV; wI = oI; }
        }
        if (bestI == wI) { vals[bestSlot] = -1.0e38f; eids[bestSlot] = 1024; }
        if (lane == step) { myTopVal = wV; myTopId = wI; }
    }
    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < TOPK && isfinite(myTopVal)) ? __expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < TOPK) {
        const int safeId = (myTopId >= 0 && myTopId < EXPERTS) ? myTopId : lane;
        outIndex[size_t(b) * TOPK + lane] = safeId;
        outScore[size_t(b) * TOPK + lane] = value / sum * routeScale;
    }
}

template <int SPLIT_K>
__global__ __launch_bounds__(128, 4)
void FastllmSm75Router256TCFusedKernel(
        const float * __restrict__ X, const half * __restrict__ W,
        float * __restrict__ partials, float * __restrict__ logits,
        int * __restrict__ tileArrive, int * __restrict__ globalArrive,
        int32_t * __restrict__ outIndex, float * __restrict__ outScore,
        int n, int m, float routeScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int K_STEP = 128;
    constexpr int W_STRIDE = 128 + 8;
    union Shared {
        struct {
            half w[2][16][W_STRIDE];
            half a[2][8][W_STRIDE];
        } tile;
        float warpSum[4][16][8];
    };
    __shared__ Shared smem;
    __shared__ int sIsTileLast;
    __shared__ int sIsGlobalLast;

    const int mTile = blockIdx.x, sk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int groupID = lane >> 2, tidInGroup = lane & 3;
    const int rowBase = mTile * 16;
    const int totalSteps = m / K_STEP;
    const int stepStart = (totalSteps * sk) / SPLIT_K;
    const int stepEnd = (totalSteps * (sk + 1)) / SPLIT_K;
    const int numSteps = stepEnd - stepStart;

    auto mma16x8x16 = [](float &d0, float &d1, float &d2, float &d3,
                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                         uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a2), "r"(a3), "r"(b1));
    };

    auto loadStep = [&](int buf, int kBase) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 4, c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4 *>(&smem.tile.w[buf][r][c8]) =
                __ldg(reinterpret_cast<const uint4 *>(W + (size_t)(rowBase + r) * m + kBase + c8));
        }
        const int ar = tid >> 5, ac4 = (tid & 31) * 4;
        half2 h0 = __float22half2_rn(make_float2(0.0f, 0.0f)), h1 = h0;
        if (ar < n) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)ar * m + kBase + ac4));
            h0 = __float22half2_rn(make_float2(v.x, v.y));
            h1 = __float22half2_rn(make_float2(v.z, v.w));
        }
        *reinterpret_cast<half2 *>(&smem.tile.a[buf][ar][ac4 + 0]) = h0;
        *reinterpret_cast<half2 *>(&smem.tile.a[buf][ar][ac4 + 2]) = h1;
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int koBase = warp * 32;
    const int ldRow = lane & 15, ldCol = (lane >> 4) * 8;

    if (numSteps > 0) {
        loadStep(0, stepStart * K_STEP);
        __syncthreads();
    }
    for (int t = 0; t < numSteps; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        uint4 wPref[2];
        half2 aPref0 = __float22half2_rn(make_float2(0.0f, 0.0f)), aPref1 = aPref0;
        if (t + 1 < numSteps) {
            const int nk = (stepStart + t + 1) * K_STEP;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                wPref[it] = __ldg(reinterpret_cast<const uint4 *>(W + (size_t)(rowBase + r) * m + nk + c8));
            }
            const int ar = tid >> 5, ac4 = (tid & 31) * 4;
            if (ar < n) {
                const float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)ar * m + nk + ac4));
                aPref0 = __float22half2_rn(make_float2(v.x, v.y));
                aPref1 = __float22half2_rn(make_float2(v.z, v.w));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int ko = koBase + ks;
            uint32_t saddrA = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.tile.w[cur][ldRow][ko + ldCol]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(saddrA));
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[cur][groupID][ko + tidInGroup * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&smem.tile.a[cur][groupID][ko + tidInGroup * 2 + 8]);
            mma16x8x16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (t + 1 < numSteps) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 128;
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                *reinterpret_cast<uint4 *>(&smem.tile.w[nxt][r][c8]) = wPref[it];
            }
            const int ar = tid >> 5, ac4 = (tid & 31) * 4;
            *reinterpret_cast<half2 *>(&smem.tile.a[nxt][ar][ac4 + 0]) = aPref0;
            *reinterpret_cast<half2 *>(&smem.tile.a[nxt][ar][ac4 + 2]) = aPref1;
            __syncthreads();
        }
    }

    __syncthreads();
    smem.warpSum[warp][groupID    ][tidInGroup * 2 + 0] = d0;
    smem.warpSum[warp][groupID    ][tidInGroup * 2 + 1] = d1;
    smem.warpSum[warp][groupID + 8][tidInGroup * 2 + 0] = d2;
    smem.warpSum[warp][groupID + 8][tidInGroup * 2 + 1] = d3;
    __syncthreads();

    if (tid < 64) {
        const int rLocal = tid >> 2, tok = tid & 3;
        const float bv = smem.warpSum[0][rLocal][tok] + smem.warpSum[1][rLocal][tok] +
                         smem.warpSum[2][rLocal][tok] + smem.warpSum[3][rLocal][tok];
        partials[((size_t)mTile * SPLIT_K + sk) * 64 + tid] = bv;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sIsTileLast = (atomicAdd(&tileArrive[mTile], 1) == SPLIT_K - 1) ? 1 : 0;
    __syncthreads();
    if (!sIsTileLast) return;

    if (tid == 0) atomicExch(&tileArrive[mTile], 0);
    if (tid < 64) {
        const int rLocal = tid >> 2, tok = tid & 3;
        float tot = 0.0f;
        const float *tb = partials + (size_t)mTile * SPLIT_K * 64 + tid;
#pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            float pv;
            asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(pv) : "l"(tb + s * 64));
            tot += pv;
        }
        logits[tok * 256 + rowBase + rLocal] = tot;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sIsGlobalLast = (atomicAdd(globalArrive, 1) == 15) ? 1 : 0;
    __syncthreads();
    if (!sIsGlobalLast) return;
    if (tid == 0) atomicExch(globalArrive, 0);

    const int tok = warp;
    if (tok >= n) return;
    const float *row = logits + tok * 256;
    float vals[8];
    int eids[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv;
        asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(lv) : "l"(row + i * 32 + lane));
        vals[i] = lv;
        eids[i] = i * 32 + lane;
    }
    float myTopVal = -1.0e38f;
    int myTopId = 0;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        float bestV = vals[0];
        int bestI = eids[0];
        int bestSlot = 0;
#pragma unroll
        for (int s = 1; s < 8; ++s) {
            if (vals[s] > bestV || (vals[s] == bestV && eids[s] < bestI)) {
                bestV = vals[s]; bestI = eids[s]; bestSlot = s;
            }
        }
        float wV = bestV;
        int wI = bestI;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
            const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
            if (oV > wV || (oV == wV && oI < wI)) { wV = oV; wI = oI; }
        }
        if (bestI == wI) { vals[bestSlot] = -1.0e38f; eids[bestSlot] = 1024; }
        if (lane == step) { myTopVal = wV; myTopId = wI; }
    }
    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < 8 && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < 8) {
        const int safeId = (myTopId >= 0 && myTopId < 256) ? myTopId : lane;
        outIndex[size_t(tok) * 8 + lane] = safeId;
        outScore[size_t(tok) * 8 + lane] = value / sum * routeScale;
    }
#endif
}

// Wave 10C D2: Zero-fence SM75 half2 Router256 GEMV (64 CTAs x 128T = 4 warps/CTA = 1 warp/expert,
// 512-col half2 SMEM staging <= 8 KiB -> 8 CTAs/SM, 0 __threadfence, 0 atomics, supports n=2..8!).
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75Router256GemvHalf2Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ logits,
        int m) {
    __shared__ __align__(16) half2 sX[ROWS][256]; // 512 cols = 256 half2/row (4 KiB @ R=4, 8 KiB @ R=8)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = (blockIdx.x << 2) + warp;
    const half *wPtr = weight + size_t(e) * m;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int kBase = 0; kBase < m; kBase += 512) {
        const int colRem = min(512, m - kBase);
        const int half2Cnt = colRem >> 1;
        for (int idx = tid; idx < ROWS * half2Cnt; idx += 128) {
            const int r = idx / half2Cnt;
            const int c2 = idx - r * half2Cnt;
            const float2 fv = __ldg(reinterpret_cast<const float2 *>(input + size_t(r) * m + kBase + (c2 << 1)));
            sX[r][c2] = __floats2half2_rn(
                fmaxf(-65504.0f, fminf(65504.0f, fv.x)),
                fmaxf(-65504.0f, fminf(65504.0f, fv.y)));
        }
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int cOff = sub * 256 + (lane << 3);
            if (cOff < colRem) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + kBase + cOff));
                const half2 *wh = reinterpret_cast<const half2 *>(&wv);
                const int sOff = sub * 128 + (lane << 2);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint4 xv = *reinterpret_cast<const uint4 *>(&sX[r][sOff]);
                    const half2 *xh = reinterpret_cast<const half2 *>(&xv);
                    half2 s = __hmul2(wh[0], xh[0]);
                    s = __hfma2(wh[1], xh[1], s);
                    s = __hfma2(wh[2], xh[2], s);
                    s = __hfma2(wh[3], xh[3], s);
                    const float2 sf = __half22float2(s);
                    acc[r] += sf.x + sf.y;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) logits[size_t(r) * 256 + e] = v;
    }
}

} // namespace


namespace {
__device__ __forceinline__ uint64_t FastllmPackRouterTCKey(float v, int eid) {
    if (!isfinite(v)) v = -1.0e38f;
    v = v + 0.0f;
    uint32_t u = __float_as_uint(v);
    u ^= (u >> 31) ? 0xffffffffu : 0x80000000u;
    return (uint64_t(u) << 9) | uint64_t(255 - eid);
}

__device__ __forceinline__ float FastllmUnpackRouterTCVal(uint64_t key) {
    uint32_t u = uint32_t(key >> 9);
    u ^= (u & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(u);
}

__device__ __forceinline__ void FastllmRouterTC256Top8WarpSelect(
        const float * __restrict__ rowLogits, int32_t * __restrict__ ids,
        float * __restrict__ outScores, float routeScale, int lane) {
    constexpr int TOPK = 8;
    float4 v0, v1;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v0.x), "=f"(v0.y), "=f"(v0.z), "=f"(v0.w)
                 : "l"(rowLogits + lane * 4));
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v1.x), "=f"(v1.y), "=f"(v1.z), "=f"(v1.w)
                 : "l"(rowLogits + 128 + lane * 4));
    uint64_t k0 = FastllmPackRouterTCKey(v0.x, lane * 4 + 0);
    uint64_t k1 = FastllmPackRouterTCKey(v0.y, lane * 4 + 1);
    uint64_t k2 = FastllmPackRouterTCKey(v0.z, lane * 4 + 2);
    uint64_t k3 = FastllmPackRouterTCKey(v0.w, lane * 4 + 3);
    uint64_t k4 = FastllmPackRouterTCKey(v1.x, 128 + lane * 4 + 0);
    uint64_t k5 = FastllmPackRouterTCKey(v1.y, 128 + lane * 4 + 1);
    uint64_t k6 = FastllmPackRouterTCKey(v1.z, 128 + lane * 4 + 2);
    uint64_t k7 = FastllmPackRouterTCKey(v1.w, 128 + lane * 4 + 3);

    auto cswap = [](uint64_t &a, uint64_t &b) {
        const uint64_t hi = a > b ? a : b;
        const uint64_t lo = a > b ? b : a;
        a = hi; b = lo;
    };
    cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
    cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
    cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
    cswap(k1, k5); cswap(k2, k6);
    cswap(k1, k4); cswap(k3, k6);
    cswap(k2, k4); cswap(k3, k5);
    cswap(k3, k4);

    float myTopVal = -1.0e38f;
    int myTopId = 256;
#pragma unroll
    for (int step = 0; step < TOPK; ++step) {
        uint64_t wK = k0;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const uint64_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
            if (oK > wK) wK = oK;
        }
        if (k0 == wK) {
            k0 = k1; k1 = k2; k2 = k3; k3 = k4;
            k4 = k5; k5 = k6; k6 = k7; k7 = 0ull;
        }
        if (lane == step) {
            myTopVal = FastllmUnpackRouterTCVal(wK);
            myTopId = 255 - int(wK & 511ull);
        }
    }

    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < TOPK && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < TOPK) {
        ids[lane] = myTopId;
        outScores[lane] = value / sum * routeScale;
    }
}

template <int RT, int STAGES, int SPLIT_K, bool PDL = false>
__global__ __launch_bounds__(128)
void Qwen4FusedRouterTC256Top8Kernel(
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ partials,
        float * __restrict__ logitsBuf,
        int * __restrict__ tileCounters,
        int * __restrict__ rowTileCounters,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int N, int M, float routeScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    constexpr int RN = RT * 8;
    constexpr int RN_SHIFT = (RT == 2) ? 4 : 3;
    constexpr int TILE_ELEMS = 16 * RN;
    constexpr int K_STEP = 64;
    constexpr int VECS_PER_ROW = K_STEP / 8;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int nTile = blockIdx.z;
    const int ctaOut = tileId * 16;
    const int rowBaseN = nTile * RN;
    if (rowBaseN >= N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int rowN = min(RN, N - rowBaseN);
    const int tileSlot = tileId * gridDim.z + nTile;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    __shared__ __align__(16) half sW[STAGES][16][K_STEP];
    __shared__ __align__(16) half sA[2][RN][K_STEP];
    __shared__ float sRed[WARPS][16][RN];
    __shared__ int sIsLast;
    __shared__ int sDoTopK;

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        const int r = tid / VECS_PER_ROW;
        const int c = (tid - r * VECS_PER_ROW) * 8;
        FastllmStage16Cg(&sW[stg][r][c], W + size_t(ctaOut + r) * M + kBase + c);
        asm volatile("cp.async.commit_group;\n");
    };

    constexpr int INFLIGHT = STAGES - 2;
    const int preload = min(INFLIGHT, mySteps);
    for (int s = 0; s < preload; ++s) issueW(s, stepStart + s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    float d0[RT], d1[RT], d2[RT], d3[RT];
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) { d0[nt] = 0.f; d1[nt] = 0.f; d2[nt] = 0.f; d3[nt] = 0.f; }
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int i = 0; i < mySteps; ++i) {
        const int cur = i % STAGES;
        const int curA = i & 1;
        if (i + preload < mySteps) {
            issueW((i + preload) % STAGES, stepStart + i + preload);
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        const int kBase = (stepStart + i) * K_STEP;
        constexpr int A_ITERS = RN * 16;
#pragma unroll
        for (int idx = tid; idx < A_ITERS; idx += 128) {
            const int lr = idx >> 4;
            const int lc = (idx & 15) * 4;
            half2 h0 = __float22half2_rn(make_float2(0.f, 0.f)), h1 = h0;
            if (lr < rowN) {
                const float4 v = *reinterpret_cast<const float4 *>(A + size_t(rowBaseN + lr) * M + kBase + lc);
                h0 = __float22half2_rn(make_float2(v.x, v.y));
                h1 = __float22half2_rn(make_float2(v.z, v.w));
            }
            *reinterpret_cast<half2 *>(&sA[curA][lr][lc + 0]) = h0;
            *reinterpret_cast<half2 *>(&sA[curA][lr][lc + 2]) = h1;
        }
        __syncthreads();

        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < RT; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[curA][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) {
        sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
        const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
        float sum = sRed[0][oc][r] + sRed[1][oc][r] + sRed[2][oc][r] + sRed[3][oc][r];
        partials[(size_t(tileSlot) * SPLIT_K + splitId) * TILE_ELEMS + idx] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(tileCounters + tileSlot, 1) + 1;
        sIsLast = (arr == SPLIT_K) ? 1 : 0;
        if (sIsLast) tileCounters[tileSlot] = 0;
        sDoTopK = 0;
    }
    __syncthreads();

    if (sIsLast) {
#pragma unroll
        for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
            const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
            if (r < rowN) {
                float total = 0.f;
#pragma unroll
                for (int sp = 0; sp < SPLIT_K; ++sp) {
                    float pv;
                    asm volatile("ld.global.cg.f32 %0, [%1];\n"
                                 : "=f"(pv)
                                 : "l"(partials + (size_t(tileSlot) * SPLIT_K + sp) * TILE_ELEMS + idx));
                    total += pv;
                }
                logitsBuf[size_t(rowBaseN + r) * 256 + ctaOut + oc] = total;
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int doneTiles = atomicAdd(rowTileCounters + nTile, 1) + 1;
            if (doneTiles == 16) {
                rowTileCounters[nTile] = 0;
                sDoTopK = 1;
            }
        }
        __syncthreads();
        if (sDoTopK) {
            for (int lr = warp; lr < rowN; lr += WARPS) {
                const int gr = rowBaseN + lr;
                FastllmRouterTC256Top8WarpSelect(
                    logitsBuf + size_t(gr) * 256,
                    outIndex + size_t(gr) * 8,
                    outScore + size_t(gr) * 8,
                    routeScale, lane);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
#endif
}

template <int RT, int STAGES, int SPLIT_K, bool PDL = false>
__global__ __launch_bounds__(128)
void FastllmGemmFp16MultiLinearSmallSplitKTCKernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearTCSpec spec,
        float * __restrict__ partials,
        int * __restrict__ arriveCount,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    constexpr int RN = RT * 8;
    constexpr int RN_SHIFT = (RT == 2) ? 4 : 3;
    constexpr int TILE_ELEMS = 16 * RN;
    constexpr int K_STEP = 64;
    constexpr int VECS_PER_ROW = K_STEP / 8;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;
    const int splitId = blockIdx.y;
    const int nTile = blockIdx.z;
    const int rowBaseN = nTile * RN;
    if (rowBaseN >= N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    int job = 0;
    while (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    const int localTile = tileId - spec.tileOff[job];
    const int ctaOut = localTile * 16;
    const int K = spec.k[job];
    const half *W = spec.w[job];
    half *C = spec.out[job];
    const int rowN = min(RN, N - rowBaseN);
    const int tileSlot = tileId * gridDim.z + nTile;

    const int totalSteps = M / K_STEP;
    const int stepStart = (totalSteps * splitId) / SPLIT_K;
    const int stepEnd = (totalSteps * (splitId + 1)) / SPLIT_K;
    const int mySteps = stepEnd - stepStart;

    __shared__ __align__(16) half sW[STAGES][16][K_STEP];
    __shared__ __align__(16) half sA[STAGES][RN][K_STEP];
    __shared__ float sRed[WARPS][16][RN];
    __shared__ int sIsLast;

    auto issueW = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        const int r = tid / VECS_PER_ROW;
        const int c = (tid - r * VECS_PER_ROW) * 8;
        if (ctaOut + r < K) {
            FastllmStage16Cg(&sW[stg][r][c], W + size_t(ctaOut + r) * M + kBase + c);
        } else {
            *reinterpret_cast<int4 *>(&sW[stg][r][c]) = {0, 0, 0, 0};
        }
    };
    auto issueA = [&](int stg, int step) {
        const int kBase = step * K_STEP;
        constexpr int A_VECS = RN * VECS_PER_ROW;
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 128) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            if (r < rowN) {
                FastllmStage16Ca(&sA[stg][r][c], A + size_t(rowBaseN + r) * M + kBase + c);
            } else {
                *reinterpret_cast<int4 *>(&sA[stg][r][c]) = {0, 0, 0, 0};
            }
        }
    };

    constexpr int INFLIGHT = STAGES - 2;
    const int preload = min(INFLIGHT, mySteps);
    if (preload > 0) {
        issueW(0, stepStart);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            asm volatile("" ::: "memory");
        }
#endif
        issueA(0, stepStart);
        asm volatile("cp.async.commit_group;\n");
        for (int s = 1; s < preload; ++s) {
            issueW(s, stepStart + s);
            issueA(s, stepStart + s);
            asm volatile("cp.async.commit_group;\n");
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    }

    float d0[RT], d1[RT], d2[RT], d3[RT];
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) { d0[nt] = 0.f; d1[nt] = 0.f; d2[nt] = 0.f; d3[nt] = 0.f; }
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int i = 0; i < mySteps; ++i) {
        const int cur = i % STAGES;
        if (i + preload < mySteps) {
            const int nxt = (i + preload) % STAGES;
            issueW(nxt, stepStart + i + preload);
            issueA(nxt, stepStart + i + preload);
            asm volatile("cp.async.commit_group;\n");
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else if constexpr (INFLIGHT == 2) asm volatile("cp.async.wait_group 2;\n");
            else asm volatile("cp.async.wait_group 3;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        const int kOff = warp * 16;
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < RT; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[cur][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmFp16MmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) {
        sRed[warp][g][nt * 8 + t * 2] = d0[nt];
        sRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        sRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        sRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
        const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
        float sum = sRed[0][oc][r] + sRed[1][oc][r] + sRed[2][oc][r] + sRed[3][oc][r];
        partials[(size_t(tileSlot) * SPLIT_K + splitId) * TILE_ELEMS + idx] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int arr = atomicAdd(arriveCount + tileSlot, 1) + 1;
        sIsLast = (arr == SPLIT_K) ? 1 : 0;
        if (sIsLast) arriveCount[tileSlot] = 0;
    }
    __syncthreads();
    if (sIsLast) {
#pragma unroll
        for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
            const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
            if (r < rowN && ctaOut + oc < K) {
                float total = 0.f;
#pragma unroll
                for (int sp = 0; sp < SPLIT_K; ++sp) {
                    float pv;
                    asm volatile("ld.global.cg.f32 %0, [%1];\n"
                                 : "=f"(pv)
                                 : "l"(partials + (size_t(tileSlot) * SPLIT_K + sp) * TILE_ELEMS + idx));
                    total += pv;
                }
                C[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(total);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
#endif
}
} // namespace


namespace {

__device__ __forceinline__ uint4 FastllmFp16LdNcNoAllocU4(const void *ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    v = *reinterpret_cast<const uint4 *>(ptr);
#endif
    return v;
}

__device__ __forceinline__ float FastllmDotHalf8F2(
        uint4 w, float2 a0, float2 a1, float2 a2, float2 a3, float acc) {
    const half2 *wh = reinterpret_cast<const half2 *>(&w);
    const float2 w0 = __half22float2(wh[0]);
    const float2 w1 = __half22float2(wh[1]);
    const float2 w2 = __half22float2(wh[2]);
    const float2 w3 = __half22float2(wh[3]);
    acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
    acc = fmaf(w1.x, a1.x, acc); acc = fmaf(w1.y, a1.y, acc);
    acc = fmaf(w2.x, a2.x, acc); acc = fmaf(w2.y, a2.y, acc);
    acc = fmaf(w3.x, a3.x, acc); acc = fmaf(w3.y, a3.y, acc);
    return acc;
}

__device__ __forceinline__ float FastllmDotHalf8F4(
        uint4 w, float4 a0, float4 a1, float acc) {
    const half2 *wh = reinterpret_cast<const half2 *>(&w);
    const float2 w0 = __half22float2(wh[0]);
    const float2 w1 = __half22float2(wh[1]);
    const float2 w2 = __half22float2(wh[2]);
    const float2 w3 = __half22float2(wh[3]);
    acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
    acc = fmaf(w1.x, a0.z, acc); acc = fmaf(w1.y, a0.w, acc);
    acc = fmaf(w2.x, a1.x, acc); acc = fmaf(w2.y, a1.y, acc);
    acc = fmaf(w3.x, a1.z, acc); acc = fmaf(w3.y, a1.w, acc);
    return acc;
}

__device__ __forceinline__ float FastllmWarpSum(float s) {
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

struct FastllmHalfMultiLinearStreamSpec {
    const half *w[4];
    half *out[4];
    int k[4];
    int tileOff[5];
    int count;
};

// SM120 B1/small-batch (rows <= 8) multi-row-per-warp L1-bypass FP16 MultiLinear.
// ROWS_PER_WARP=4 for N<=4 (cuts A loads & conversions 4x!), ROWS_PER_WARP=2 for N<=8.
template <int R_MAX, int ROWS_PER_WARP, int WARPS, bool PDL>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16MultiLinearStreamSm120Kernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearStreamSpec spec,
        int N, int M) {
    constexpr int ROWS_PER_CTA = WARPS * ROWS_PER_WARP;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tileId = blockIdx.x;

    int job = 0;
    while (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    const int localTile = tileId - spec.tileOff[job];
    const int baseRow = localTile * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    const half * __restrict__ W = spec.w[job];
    half * __restrict__ C = spec.out[job];
    const int K = spec.k[job];

    const half *wPtr[ROWS_PER_WARP];
    uint4 wCur[ROWS_PER_WARP];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        wPtr[rw] = W + (size_t)(baseRow + rw) * M;
        wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + lane * 8);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif

    const half *aPtr[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        aPtr[r] = A + (size_t)(r < N ? r : 0) * M;
    }
    float acc[ROWS_PER_WARP][R_MAX];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw)
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[rw][r] = 0.0f;

    const int nSteps = M >> 8;
    for (int step = 0; step < nSteps; ++step) {
        const int kOff = (step << 8) + lane * 8;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const uint4 av = __ldg(reinterpret_cast<const uint4 *>(aPtr[r] + kOff));
            const half2 *ah = reinterpret_cast<const half2 *>(&av);
            const float2 a0 = __half22float2(ah[0]), a1 = __half22float2(ah[1]);
            const float2 a2 = __half22float2(ah[2]), a3 = __half22float2(ah[3]);
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                acc[rw][r] = FastllmDotHalf8F2(wCur[rw], a0, a1, a2, a3, acc[rw][r]);
            }
        }
        if (step + 1 < nSteps) {
            const int nk = ((step + 1) << 8) + lane * 8;
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + nk);
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const float s = FastllmWarpSum(acc[rw][r]);
            if (lane == 0 && r < N) {
                C[(size_t)r * K + baseRow + rw] = __float2half_rn(s);
            }
        }
    }
}

struct alignas(32) FastllmU32x8 { uint32_t v[8]; };

__device__ __forceinline__ FastllmU32x8 FastllmFp16LdV8EvictBoth(const void *ptr) {
    FastllmU32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
#else
    const uint4 *p = reinterpret_cast<const uint4 *>(ptr);
    uint4 a = p[0], b = p[1];
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
    return r;
}

__device__ __forceinline__ FastllmU32x8 FastllmFp16LdV8CacheA(const void *ptr) {
    FastllmU32x8 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.L1::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr) : "memory");
#else
    const uint4 *p = reinterpret_cast<const uint4 *>(ptr);
    uint4 a = __ldg(p), b = __ldg(p + 1);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
#endif
    return r;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
struct FastllmGdnSeqConvSpecVal {
    static constexpr int MAX_REQS = 8;
    FastllmCudaGdnSeqConvItem items[MAX_REQS];
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ const FastllmCudaGdnSeqConvItem &Item(int i) const { return items[i]; }
};
struct FastllmGdnSeqConvSpecPtr {
    const FastllmCudaGdnSeqConvItem *items;
    int count;
    __device__ __forceinline__ int Count() const { return count; }
    __device__ __forceinline__ const FastllmCudaGdnSeqConvItem &Item(int i) const { return items[i]; }
};

template <int K_UNROLL, bool PDL>
__device__ __forceinline__ float4 FastllmDirectTcProjectionTile(
        const half *A, const half *W, int N, int M, int baseRow, int g, int t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const half *wPtr0 = W + (size_t)(baseRow + g) * M;
    const half *wPtr1 = W + (size_t)(baseRow + g + 8) * M;
    const half *aPtr = A + (size_t)(g < N ? g : 0) * M;

    FastllmU32x8 w0[K_UNROLL], w1[K_UNROLL];
#pragma unroll
    for (int u = 0; u < K_UNROLL; ++u) {
        const int kOff = (u << 6) + t * 16;
        w0[u] = FastllmFp16LdV8EvictBoth(wPtr0 + kOff);
        w1[u] = FastllmFp16LdV8EvictBoth(wPtr1 + kOff);
    }
#if CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int nSteps = M >> 6;
    for (int step = 0; step < nSteps; step += K_UNROLL) {
        FastllmU32x8 x0[K_UNROLL];
#pragma unroll
        for (int u = 0; u < K_UNROLL; ++u) {
            const int kOff = ((step + u) << 6) + t * 16;
            x0[u] = FastllmFp16LdV8CacheA(aPtr + kOff);
        }
        if (step > 0) {
#pragma unroll
            for (int u = 0; u < K_UNROLL; ++u) {
                const int kOff = ((step + u) << 6) + t * 16;
                w0[u] = FastllmFp16LdV8EvictBoth(wPtr0 + kOff);
                w1[u] = FastllmFp16LdV8EvictBoth(wPtr1 + kOff);
            }
        }
#pragma unroll
        for (int u = 0; u < K_UNROLL; ++u) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(w0[u].v[p * 2]), "r"(w1[u].v[p * 2]),
                      "r"(w0[u].v[p * 2 + 1]), "r"(w1[u].v[p * 2 + 1]),
                      "r"(x0[u].v[p * 2]), "r"(x0[u].v[p * 2 + 1]));
            }
        }
    }

#if CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

    return make_float4(d0, d1, d2, d3);
#else
    return {};
#endif
}

template <int K_UNROLL, bool PDL, class ConvSpecArg>
__global__ __launch_bounds__(32)
void FastllmGemmFp16MultiLinearDirectTcV8FusedConvSm120Kernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearStreamSpec spec,
        const float * __restrict__ convWeight,
        ConvSpecArg convSpec,
        float * __restrict__ convOut,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int lane = threadIdx.x;
    const int tileId = blockIdx.x;
    int job = 0;
    while (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const half * __restrict__ W = spec.w[job];
    half * __restrict__ C = spec.out[job];
    const int K = spec.k[job];
    const int g = lane >> 2;
    const int t = lane & 3;
    const float4 acc = FastllmDirectTcProjectionTile<K_UNROLL, PDL>(A, W, N, M, baseRow, g, t);
    const int n0 = t * 2, n1 = t * 2 + 1;
    if (job == 0) {
        const half h0 = __float2half_rn(acc.x);
        const half h1 = __float2half_rn(acc.y);
        const half h2 = __float2half_rn(acc.z);
        const half h3 = __float2half_rn(acc.w);
        const int r0 = baseRow + g;
        const int r1 = r0 + 8;

        const unsigned short b0 = __half_as_ushort(h0);
        const unsigned short b1 = __half_as_ushort(h1);
        const unsigned short b2 = __half_as_ushort(h2);
        const unsigned short b3 = __half_as_ushort(h3);
        const int quadBase = g * 4;
        unsigned short rawH[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned short a0s = __shfl_sync(0xffffffffu, b0, quadBase + q);
            const unsigned short a1s = __shfl_sync(0xffffffffu, b1, quadBase + q);
            const unsigned short c0s = __shfl_sync(0xffffffffu, b2, quadBase + q);
            const unsigned short c1s = __shfl_sync(0xffffffffu, b3, quadBase + q);
            rawH[q * 2 + 0] = (t == 0) ? a0s : c0s;
            rawH[q * 2 + 1] = (t == 0) ? a1s : c1s;
        }
        if (t < 2) {
            const int ch = (t == 0) ? r0 : r1;
            const float4 wv = reinterpret_cast<const float4 *>(convWeight)[ch];
            const int reqCount = convSpec.Count();
            for (int req = 0; req < reqCount; ++req) {
                const FastllmCudaGdnSeqConvItem it = convSpec.Item(req);
                const int seqLen = it.seqLen;
                if (seqLen <= 0) continue;
                const int rowBase = it.startRow;
                float4 *hPtr = reinterpret_cast<float4 *>(it.state) + ch;
                const float4 hv = *hPtr;
                float s0 = hv.x, s1 = hv.y, s2 = hv.z, s3 = hv.w;
                half *capBase = static_cast<half *>(it.captureOut);
                half *cap = capBase ? (capBase + ch) : nullptr;
                float *outBase = convOut + (size_t)rowBase * K + ch;
                for (int tok = 0; tok < seqLen; ++tok) {
                    const half raw = __ushort_as_half(rawH[rowBase + tok]);
                    if (cap) cap[(size_t)tok * K] = raw;
                    const float d = __half2float(raw);
                    float value = fastllm::cuda_conv::Accumulate<half, false>(0.f, s1, wv.x);
                    value = fastllm::cuda_conv::Accumulate<half, false>(value, s2, wv.y);
                    value = fastllm::cuda_conv::Accumulate<half, false>(value, s3, wv.z);
                    value = fastllm::cuda_conv::Accumulate<half, false>(value, d, wv.w);
                    outBase[(size_t)tok * K] = fastllm::cuda_conv::SiluPromoted(value);
                    s0 = s1; s1 = s2; s2 = s3; s3 = d;
                }
                *hPtr = make_float4(s0, s1, s2, s3);
            }
        }
    } else {
        if (n0 < N) {
            C[(size_t)n0 * K + baseRow + g] = __float2half_rn(acc.x);
            C[(size_t)n0 * K + baseRow + g + 8] = __float2half_rn(acc.z);
        }
        if (n1 < N) {
            C[(size_t)n1 * K + baseRow + g] = __float2half_rn(acc.y);
            C[(size_t)n1 * K + baseRow + g + 8] = __float2half_rn(acc.w);
        }
    }
#endif
}
#endif

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
template <int K_UNROLL, bool PDL>
__global__ __launch_bounds__(32)
void FastllmGemmFp16MultiLinearDirectTcV8Sm120Kernel(
        const half * __restrict__ A,
        FastllmHalfMultiLinearStreamSpec spec,
        int N, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int lane = threadIdx.x;
    const int tileId = blockIdx.x;
    int job = 0;
    while (job + 1 < spec.count && tileId >= spec.tileOff[job + 1]) ++job;
    const int baseRow = (tileId - spec.tileOff[job]) * 16;
    const half * __restrict__ W = spec.w[job];
    half * __restrict__ C = spec.out[job];
    const int K = spec.k[job];
    const int g = lane >> 2;
    const int t = lane & 3;
    const float4 acc = FastllmDirectTcProjectionTile<K_UNROLL, PDL>(A, W, N, M, baseRow, g, t);
    const int n0 = t * 2, n1 = t * 2 + 1;
    if (n0 < N) {
        C[(size_t)n0 * K + baseRow + g] = __float2half_rn(acc.x);
        C[(size_t)n0 * K + baseRow + g + 8] = __float2half_rn(acc.z);
    }
    if (n1 < N) {
        C[(size_t)n1 * K + baseRow + g] = __float2half_rn(acc.y);
        C[(size_t)n1 * K + baseRow + g + 8] = __float2half_rn(acc.w);
    }
#endif
}
#endif

// SM120 B1/small-batch (rows <= 8) multi-row-per-warp L1-bypass FP16 out_proj / o_proj.
// WARPS=1, ROWS_PER_WARP=4 (grid=K/4=512 = 3.01 waves, 4x less A traffic!) for N<=4;
// WARPS=2, ROWS_PER_WARP=2 (grid=K/4=512 = 3.01 waves) for N<=8.
template <int R_MAX, int ROWS_PER_WARP, int WARPS, bool PDL>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemmFp16OutProjStreamSm120Kernel(
        const half * __restrict__ A,
        const half * __restrict__ W,
        half * __restrict__ C,
        int N, int M, int K) {
    constexpr int ROWS_PER_CTA = WARPS * ROWS_PER_WARP;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int baseRow = blockIdx.x * ROWS_PER_CTA + warp * ROWS_PER_WARP;

    const half *wPtr[ROWS_PER_WARP];
    uint4 wCur[ROWS_PER_WARP];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        wPtr[rw] = W + (size_t)(baseRow + rw) * M;
        wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + lane * 8);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif

    const half *aPtr[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        aPtr[r] = A + (size_t)(r < N ? r : 0) * M;
    }
    float acc[ROWS_PER_WARP][R_MAX];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw)
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[rw][r] = 0.0f;

    const int nSteps = M >> 8;
    for (int step = 0; step < nSteps; ++step) {
        const int kOff = (step << 8) + lane * 8;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const uint4 av = __ldg(reinterpret_cast<const uint4 *>(aPtr[r] + kOff));
            const half2 *ah = reinterpret_cast<const half2 *>(&av);
            const float2 a0 = __half22float2(ah[0]), a1 = __half22float2(ah[1]);
            const float2 a2 = __half22float2(ah[2]), a3 = __half22float2(ah[3]);
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                acc[rw][r] = FastllmDotHalf8F2(wCur[rw], a0, a1, a2, a3, acc[rw][r]);
            }
        }
        if (step + 1 < nSteps) {
            const int nk = ((step + 1) << 8) + lane * 8;
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + nk);
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const float s = FastllmWarpSum(acc[rw][r]);
            if (lane == 0 && r < N) {
                C[(size_t)r * K + baseRow + rw] = __float2half_rn(s);
            }
        }
    }
}

// SM120 B1/small-batch (n <= 8) exact FP32xFP16 fused 256-expert top-8 router.
// grid = 128 CTAs (< 170 SMs = 1 SINGLE WAVE!), 2 experts/CTA, 128 threads/CTA
// (each thread processes both experts reusing A once -> 2x less A traffic + half atomics!).
template <int R_MAX, bool PDL>
__global__ __launch_bounds__(128)
void Qwen4FusedRouter256Top8StreamSm120Kernel(
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ logitsBuf,
        int * __restrict__ arriveCounter,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int N, int M, float routeScale) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid0 = blockIdx.x * 2;
    const int eid1 = eid0 + 1;

    const half * __restrict__ wRow0 = W + (size_t)eid0 * M;
    const half * __restrict__ wRow1 = W + (size_t)eid1 * M;
    uint4 w0Cur = FastllmFp16LdNcNoAllocU4(wRow0 + tid * 8);
    uint4 w1Cur = FastllmFp16LdNcNoAllocU4(wRow1 + tid * 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif

    const float *aPtr[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        aPtr[r] = A + (size_t)(r < N ? r : 0) * M;
    }
    float acc0[R_MAX], acc1[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    const int nSteps = M >> 10;
    for (int step = 0; step < nSteps; ++step) {
        const int kOff = (step << 10) + tid * 8;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const float4 a0 = __ldg(reinterpret_cast<const float4 *>(aPtr[r] + kOff));
            const float4 a1 = __ldg(reinterpret_cast<const float4 *>(aPtr[r] + kOff + 4));
            acc0[r] = FastllmDotHalf8F4(w0Cur, a0, a1, acc0[r]);
            acc1[r] = FastllmDotHalf8F4(w1Cur, a0, a1, acc1[r]);
        }
        if (step + 1 < nSteps) {
            const int nk = ((step + 1) << 10) + tid * 8;
            w0Cur = FastllmFp16LdNcNoAllocU4(wRow0 + nk);
            w1Cur = FastllmFp16LdNcNoAllocU4(wRow1 + nk);
        }
    }

    __shared__ float sWarp0[4][R_MAX];
    __shared__ float sWarp1[4][R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        const float s0 = FastllmWarpSum(acc0[r]);
        const float s1 = FastllmWarpSum(acc1[r]);
        if (lane == 0) {
            sWarp0[warp][r] = s0;
            sWarp1[warp][r] = s1;
        }
    }
    __syncthreads();
    if (tid < N) {
        __stcg(logitsBuf + (size_t)tid * 256 + eid0,
               sWarp0[0][tid] + sWarp0[1][tid] + sWarp0[2][tid] + sWarp0[3][tid]);
        __stcg(logitsBuf + (size_t)tid * 256 + eid1,
               sWarp1[0][tid] + sWarp1[1][tid] + sWarp1[2][tid] + sWarp1[3][tid]);
    }
    __syncthreads();
    __threadfence();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sIsLast = (arr == 128) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (sIsLast) {
        for (int r = warp; r < N; r += 4) {
            FastllmRouterTC256Top8WarpSelect(
                logitsBuf + (size_t)r * 256,
                outIndex + (size_t)r * 8,
                outScore + (size_t)r * 8,
                routeScale, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}


// SM120 single-row (n == 1, m == 2048) exact FP32xFP16 fused 256-expert top-8 router.
// 128 CTAs x 128 threads (2 experts/CTA), 1 single 256-bit v8.b32 weight load per expert
// prefetched before PDL sync (zero loop), coherent ld.global.ca for A.
template <bool PDL>
__global__ __launch_bounds__(128)
void Qwen4FusedRouter256Top8V8Row1Sm120Kernel(
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ logitsBuf,
        int * __restrict__ arriveCounter,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        float routeScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid0 = blockIdx.x * 2;
    const int eid1 = eid0 + 1;
    const int k = tid * 16;

    const FastllmU32x8 w0 = FastllmFp16LdV8EvictBoth(W + (size_t)eid0 * 2048 + k);
    const FastllmU32x8 w1 = FastllmFp16LdV8EvictBoth(W + (size_t)eid1 * 2048 + k);
#if CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }
#endif
    float4 a0, a1, a2, a3;
    if constexpr (PDL) {
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a0.x),"=f"(a0.y),"=f"(a0.z),"=f"(a0.w) : "l"(A + k) : "memory");
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a1.x),"=f"(a1.y),"=f"(a1.z),"=f"(a1.w) : "l"(A + k + 4) : "memory");
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a2.x),"=f"(a2.y),"=f"(a2.z),"=f"(a2.w) : "l"(A + k + 8) : "memory");
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a3.x),"=f"(a3.y),"=f"(a3.z),"=f"(a3.w) : "l"(A + k + 12) : "memory");
    } else {
        a0 = *reinterpret_cast<const float4 *>(A + k);
        a1 = *reinterpret_cast<const float4 *>(A + k + 4);
        a2 = *reinterpret_cast<const float4 *>(A + k + 8);
        a3 = *reinterpret_cast<const float4 *>(A + k + 12);
    }
    auto dot16 = [&](const FastllmU32x8 &w) {
        const half2 *h = reinterpret_cast<const half2 *>(w.v);
        float acc = 0.f;
        float2 b;
        b = __half22float2(h[0]); acc = fmaf(a0.x, b.x, acc); acc = fmaf(a0.y, b.y, acc);
        b = __half22float2(h[1]); acc = fmaf(a0.z, b.x, acc); acc = fmaf(a0.w, b.y, acc);
        b = __half22float2(h[2]); acc = fmaf(a1.x, b.x, acc); acc = fmaf(a1.y, b.y, acc);
        b = __half22float2(h[3]); acc = fmaf(a1.z, b.x, acc); acc = fmaf(a1.w, b.y, acc);
        b = __half22float2(h[4]); acc = fmaf(a2.x, b.x, acc); acc = fmaf(a2.y, b.y, acc);
        b = __half22float2(h[5]); acc = fmaf(a2.z, b.x, acc); acc = fmaf(a2.w, b.y, acc);
        b = __half22float2(h[6]); acc = fmaf(a3.x, b.x, acc); acc = fmaf(a3.y, b.y, acc);
        b = __half22float2(h[7]); acc = fmaf(a3.z, b.x, acc); acc = fmaf(a3.w, b.y, acc);
        return acc;
    };
    const float s0 = FastllmWarpSum(dot16(w0));
    const float s1 = FastllmWarpSum(dot16(w1));
    __shared__ float sw0[4], sw1[4];
    if (lane == 0) { sw0[warp] = s0; sw1[warp] = s1; }
    __syncthreads();
    if (tid == 0) {
        __stcg(logitsBuf + eid0, (sw0[0] + sw0[1]) + (sw0[2] + sw0[3]));
        __stcg(logitsBuf + eid1, (sw1[0] + sw1[1]) + (sw1[2] + sw1[3]));
    }
    __syncthreads();
    __threadfence();
    __shared__ int sIsLast;
    if (tid == 0) {
        sIsLast = (atomicAdd(arriveCounter, 1) + 1 == 128) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (sIsLast && warp == 0) {
        FastllmRouterTC256Top8WarpSelect(logitsBuf, outIndex, outScore, routeScale, lane);
    }
#if CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
#endif
}

// SM120 B1/small-batch (rows <= 8) multi-row-per-warp L1-bypass FP32xFP16 GEMV/GEMM.
// Reuses FP32 input A across ROWS_PER_WARP output rows (2x or 4x less A L1/L2 traffic!).
template <int PART, int ROWS_PER_WARP, int WARPS, bool EXTRA_GATE, bool GATED>
__global__ __launch_bounds__(WARPS * 32)
void FastllmGemvFp32Fp16WarpStreamSm120Kernel(
        const float * __restrict__ A,
        const half * __restrict__ B,
        float * __restrict__ C,
        const float * __restrict__ bias,
        int m, int k,
        const half * __restrict__ gateWeight = nullptr,
        float * __restrict__ gateOutput = nullptr,
        const float * __restrict__ outputGate = nullptr) {
    constexpr int ROWS_PER_CTA = WARPS * ROWS_PER_WARP;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int baseP = blockIdx.x * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    const int maxP = EXTRA_GATE ? (k + 1) : k;
    if (baseP >= maxP) return;

    const half *wPtr[ROWS_PER_WARP];
    uint4 wCur[ROWS_PER_WARP];
    bool valid[ROWS_PER_WARP];
    bool isExtra[ROWS_PER_WARP];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        const int p = baseP + rw;
        valid[rw] = (p < maxP);
        isExtra[rw] = EXTRA_GATE && (p == k);
        wPtr[rw] = !valid[rw] ? B : (isExtra[rw] ? gateWeight : (B + (size_t)p * m));
        wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + lane * 8);
    }

    float acc[ROWS_PER_WARP][PART];
#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw)
#pragma unroll
        for (int x = 0; x < PART; ++x) acc[rw][x] = 0.0f;

    const int nSteps = m >> 8;
    for (int step = 0; step < nSteps; ++step) {
        const int kOff = (step << 8) + lane * 8;
        uint4 wNext;
        if constexpr (ROWS_PER_WARP == 1) {
            if (step + 1 < nSteps) {
                wNext = FastllmFp16LdNcNoAllocU4(wPtr[0] + ((step + 1) << 8) + lane * 8);
            }
        }
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            const float4 a0 = __ldg(reinterpret_cast<const float4 *>(A + (size_t)x * m + kOff));
            const float4 a1 = __ldg(reinterpret_cast<const float4 *>(A + (size_t)x * m + kOff + 4));
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                acc[rw][x] = FastllmDotHalf8F4(wCur[rw], a0, a1, acc[rw][x]);
            }
        }
        if constexpr (ROWS_PER_WARP == 1) {
            wCur[0] = wNext;
        } else if (step + 1 < nSteps) {
            const int nk = ((step + 1) << 8) + lane * 8;
#pragma unroll
            for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
                wCur[rw] = FastllmFp16LdNcNoAllocU4(wPtr[rw] + nk);
            }
        }
    }

#pragma unroll
    for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
        if (!valid[rw]) continue;
        const int p = baseP + rw;
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            const float s = FastllmWarpSum(acc[rw][x]);
            if (lane == 0) {
                if constexpr (EXTRA_GATE) {
                    if (isExtra[rw]) {
                        gateOutput[x] = 1.0f / (1.0f + expf(-s));
                    } else {
                        C[p + (size_t)k * x] = s;
                    }
                } else if constexpr (GATED) {
                    const float projected = s + (bias ? __ldg(bias + p) : 0.0f);
                    C[p + (size_t)k * x] = projected * outputGate[x];
                } else {
                    C[p + (size_t)k * x] = s + (bias ? __ldg(bias + p) : 0.0f);
                }
            }
        }
    }
}

} // namespace

bool FastllmCudaQwen4FusedRouter256Top8(
        const void *input, const void *weight,
        void *outIndex, void *outScore,
        int n, int m, float routeScale) {
    if ( !input || !weight || !outIndex || !outScore ||
        n < 1 || m < 256 || (m % 32) != 0 || m > 4096 ||
        FastllmCudaRuntimeArch() < 70 ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) != 0) {
        return false;
    }
#if !defined(USE_ROCM)
    if (n == 1 && m == 2048 && FastllmCudaRuntimeArch() >= 120 &&
        Qwen4HasKernelImage<Qwen4FusedRouter256Top8V8Row1Sm120Kernel<false>, 120>() &&
        (reinterpret_cast<uintptr_t>(weight) & 31) == 0) {
        SplitKWorkspace sc;
        if (sc.PrepareRaw(256, 1)) {
#if CUDART_VERSION >= 12000
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(128);
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, Qwen4FusedRouter256Top8V8Row1Sm120Kernel<true>,
                    static_cast<const float *>(input), static_cast<const half *>(weight),
                    sc.partials, sc.counters,
                    static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                    routeScale) == cudaSuccess) {
                return true;
            }
#endif
            Qwen4FusedRouter256Top8V8Row1Sm120Kernel<false><<<128, 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input), static_cast<const half *>(weight),
                sc.partials, sc.counters,
                static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                routeScale);
            if (cudaGetLastError() == cudaSuccess) return true;
        }
    }
    if (n >= 2 && n <= 8 && (FastllmCudaRuntimeArch() == 120 || FastllmCudaRuntimeArch() == 70) &&
        m >= 1024 && (m % 1024) == 0) {
        SplitKWorkspace sc;
        if (sc.PrepareRaw(size_t(n) * 256, 1)) {
            auto launchStream = [&](auto rMaxTag) -> bool {
                constexpr int R_MAX = decltype(rMaxTag)::value;
#if CUDART_VERSION >= 12000
                if (FastllmCudaRuntimeArch() >= 90) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(128);
                    cfg.blockDim = dim3(128);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, Qwen4FusedRouter256Top8StreamSm120Kernel<R_MAX, true>,
                            static_cast<const float *>(input), static_cast<const half *>(weight),
                            sc.partials, sc.counters,
                            static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                            n, m, routeScale) == cudaSuccess) {
                        return true;
                    }
                }
#endif
                Qwen4FusedRouter256Top8StreamSm120Kernel<R_MAX, false><<<128, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input), static_cast<const half *>(weight),
                    sc.partials, sc.counters,
                    static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                    n, m, routeScale);
                return cudaGetLastError() == cudaSuccess;
            };
            if (n <= 4) { if (launchStream(std::integral_constant<int, 4>{})) return true; }
            else { if (launchStream(std::integral_constant<int, 8>{})) return true; }
        }
    }
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (n > 8 && FastllmCudaRuntimeArch() >= 120 && m >= 512 && (m % 512) == 0) {
        auto launchTC = [&](auto rtTag) -> bool {
            constexpr int RT = decltype(rtTag)::value;
            constexpr int RN = RT * 8;
            constexpr int SK = 8;
            const int nTiles = (n + RN - 1) / RN;
            const size_t partFloats = size_t(16) * nTiles * SK * (16 * RN);
            const size_t logitFloats = size_t(nTiles) * RN * 256;
            const int counterCount = 16 * nTiles + nTiles;
            SplitKWorkspace sc;
            if (!sc.PrepareRaw(partFloats + logitFloats, counterCount)) return false;
            float *logitsBuf = sc.partials + partFloats;
            int *tileCounters = sc.counters;
            int *rowTileCounters = sc.counters + 16 * nTiles;
            const dim3 grid(16, SK, nTiles);
#if CUDART_VERSION >= 12000
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, Qwen4FusedRouterTC256Top8Kernel<RT, 4, SK, true>,
                    static_cast<const float *>(input), static_cast<const half *>(weight),
                    sc.partials, logitsBuf, tileCounters, rowTileCounters,
                    static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                    n, m, routeScale) == cudaSuccess) {
                return true;
            }
#endif
            Qwen4FusedRouterTC256Top8Kernel<RT, 4, SK, false><<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input), static_cast<const half *>(weight),
                sc.partials, logitsBuf, tileCounters, rowTileCounters,
                static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                n, m, routeScale);
            return cudaGetLastError() == cudaSuccess;
        };
        if (n <= 16) return launchTC(std::integral_constant<int, 1>{});
        return launchTC(std::integral_constant<int, 2>{});
    }
#endif
    if (n > 8) return false;
    static const bool useLegacyRouterTc = []() {
        const char *e = std::getenv("FASTLLM_SM75_ROUTER_TC");
        return (e && e[0] == '1');
    }();
    if (FastllmCudaRuntimeArch() == 75 && !useLegacyRouterTc && (m % 256) == 0 && n >= 1 && n <= 8) {
        SplitKWorkspace sc0;
        if (sc0.Prepare(1, 1, n * 256)) {
            if (n == 1) {
                FastllmSm75Router256GemvNoAtomic32Kernel<<<256, 32, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m);
            } else {
                switch (n) {
                    case 2: FastllmSm75Router256GemvHalf2Kernel<2><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 3: FastllmSm75Router256GemvHalf2Kernel<3><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 4: FastllmSm75Router256GemvHalf2Kernel<4><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 5: FastllmSm75Router256GemvHalf2Kernel<5><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 6: FastllmSm75Router256GemvHalf2Kernel<6><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 7: FastllmSm75Router256GemvHalf2Kernel<7><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                    case 8: FastllmSm75Router256GemvHalf2Kernel<8><<<64, 128, 0, cudaStreamPerThread>>>(static_cast<const float *>(input), static_cast<const half *>(weight), sc0.partials, m); break;
                }
            }
            FastllmSm75Router256Top8ReduceKernel<<<n, 32, 0, cudaStreamPerThread>>>(
                sc0.partials, static_cast<int32_t *>(outIndex), static_cast<float *>(outScore), routeScale);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (FastllmCudaRuntimeArch() == 75 && n >= 2 && n <= 4 && (m % 1024) == 0) {
        constexpr int TC_SK = 8;
        SplitKWorkspace tcSc;
        // 16 M-tiles * 8 splits * 64 = 8192 floats partials + 4*256 = 1024 floats logits = 9216 = 18 * 8 * 64!
        if (tcSc.Prepare(18, TC_SK, 64)) {
            float *logitsBuf = tcSc.partials + 16 * TC_SK * 64;
            FastllmSm75Router256TCFusedKernel<TC_SK><<<dim3(16, TC_SK), 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input), static_cast<const half *>(weight),
                tcSc.partials, logitsBuf, tcSc.counters, tcSc.counters + 16,
                static_cast<int32_t *>(outIndex), static_cast<float *>(outScore),
                n, m, routeScale);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    constexpr int SK = 4;
    if ((m % (SK * 16)) != 0) return false;
    const int kPerSplit = m / SK;
    const size_t smemBytes = size_t(n) * kPerSplit * sizeof(float);
    if (smemBytes > 32768) return false;

    SplitKWorkspace sc;
    if (!sc.Prepare(1, SK, n * 256)) return false;

    if (FastllmCudaRuntimeArch() == 75 && n <= 4 && (m % 256) == 0 && size_t(n) * m * sizeof(float) <= 32768) {
        static std::atomic<uint64_t> sm75RouterCarveout{0};
        const int dev = FastllmCudaGetDevice();
        if (dev >= 0 && dev < 64 && !(sm75RouterCarveout.load(std::memory_order_relaxed) & (1ULL << dev))) {
            cudaFuncSetAttribute(FastllmSm75Router256GemvNoAtomic32Kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
            cudaFuncSetAttribute(FastllmSm75Router256GemvKernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(FastllmSm75Router256GemvKernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            sm75RouterCarveout.fetch_or(1ULL << dev, std::memory_order_relaxed);
        }
        const size_t sm75Smem = size_t(n) * m * sizeof(float);
        if (n == 1) {
            FastllmSm75Router256GemvNoAtomic32Kernel<<<256, 32, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input), static_cast<const half *>(weight),
                sc.partials, m);
            FastllmSm75Router256Top8ReduceKernel<<<1, 32, 0, cudaStreamPerThread>>>(
                sc.partials, static_cast<int32_t *>(outIndex), static_cast<float *>(outScore), routeScale);
            return cudaGetLastError() == cudaSuccess;
        }
        FastllmSm75Router256GemvKernel<4><<<64, 128, sm75Smem, cudaStreamPerThread>>>(
            static_cast<const float *>(input), static_cast<const half *>(weight), sc.partials, n, m);
        FastllmSm75Router256Top8ReduceKernel<<<n, 32, 0, cudaStreamPerThread>>>(
            sc.partials, static_cast<int32_t *>(outIndex), static_cast<float *>(outScore), routeScale);
        return cudaGetLastError() == cudaSuccess;
    }

    auto launch = [&](auto maxBTag) -> bool {
        constexpr int MAX_B = decltype(maxBTag)::value;
        const dim3 grid(32, SK);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if (FastllmCudaRuntimeArch() >= 90) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = smemBytes;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, Qwen4FusedRouter256Top8Kernel<MAX_B, SK, true>,
                    static_cast<const float *>(input), static_cast<const half *>(weight),
                    sc.partials, sc.counters, static_cast<int32_t *>(outIndex),
                    static_cast<float *>(outScore), n, m, routeScale) == cudaSuccess) {
                return true;
            }
        }
#endif
        Qwen4FusedRouter256Top8Kernel<MAX_B, SK, false><<<grid, 128, smemBytes, cudaStreamPerThread>>>(
            static_cast<const float *>(input), static_cast<const half *>(weight),
            sc.partials, sc.counters, static_cast<int32_t *>(outIndex),
            static_cast<float *>(outScore), n, m, routeScale);
        return cudaGetLastError() == cudaSuccess;
    };
    if (n == 1) return launch(std::integral_constant<int, 1>{});
    if (n <= 2) return launch(std::integral_constant<int, 2>{});
    if (n <= 4) return launch(std::integral_constant<int, 4>{});
    return launch(std::integral_constant<int, 8>{});
}

bool FastllmCudaFp32HalfMatMulFloat32(const void *input, const void *weight, void *output, int n, int m, int k) {
    if (k == 1 && input && weight && output &&
        n >= 1 && n <= 256 && m >= 128 && (m % 8) == 0 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0) {
        FastllmGemvFp32Fp16K1Kernel<<<n, 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(input), static_cast<const half *>(weight),
            static_cast<float *>(output), n, m);
        return cudaGetLastError() == cudaSuccess;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (n >= 8 && n <= 32 && n >= fastllm::FastllmCudaGetLinearExactBatchThreshold() &&
        TryLaunchFp16Sm70<float, float, false>(
            static_cast<const float *>(input), static_cast<const half *>(weight),
            static_cast<float *>(output), nullptr, n, m, k)) {
        return true;
    }
#endif
    const int maxN = 64;
    if (!input || !weight || !output || n <= 0 || n > maxN || k < 16 || k > 512 || (k % 16) != 0 ||
        m < 512 || (m % 512) != 0 || FastllmCudaRuntimeArch() < 75 ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) != 0) {
        return false;
    }
    if (n == 1 && (k % 4) == 0 && (m % 256) == 0) {
        const int blocks = k / 4;
#if CUDART_VERSION >= 12000
        if (FastllmCudaRuntimeArch() >= 90) {
            static thread_local int prevDev = -1;
            static thread_local bool pdlOk = false;
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess) {
                if (dev != prevDev) {
                    cudaFuncAttributes attr{};
                    auto rc = cudaFuncGetAttributes(&attr, FastllmGemvFp32Fp16WarpToFp32Kernel<true>);
                    pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                    if (rc != cudaSuccess) cudaGetLastError();
                    prevDev = dev;
                }
                if (pdlOk) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(blocks);
                    cfg.blockDim = dim3(128);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, FastllmGemvFp32Fp16WarpToFp32Kernel<true>,
                            static_cast<const float *>(input), static_cast<const half *>(weight),
                            static_cast<float *>(output), m, k) == cudaSuccess) {
                        return true;
                    }
                }
            }
        }
#endif
        FastllmGemvFp32Fp16WarpToFp32Kernel<false><<<blocks, 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(input), static_cast<const half *>(weight),
            static_cast<float *>(output), m, k);
        return cudaGetLastError() == cudaSuccess;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    SplitKWorkspace scratch;
    const int tiles = (k / 16) * ((n + 15) / 16);
    if (!scratch.Prepare(tiles, 8, n > 8 ? 256 : 128)) return false;
    if (n > 8) {
        const dim3 grid(k / 16, 8, (n + 15) / 16);
#if CUDART_VERSION >= 12000
        if (FastllmCudaRuntimeArch() >= 90) {
            static thread_local int prevDev16 = -1;
            static thread_local bool pdlOk16 = false;
            if (device != prevDev16) {
                cudaFuncAttributes attr{};
                auto rc = cudaFuncGetAttributes(&attr, FastllmGemmFp32Fp16RouterTC16Kernel<4, 4, 1, 8, true>);
                pdlOk16 = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                if (rc != cudaSuccess) cudaGetLastError();
                prevDev16 = device;
            }
            if (pdlOk16) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (cudaLaunchKernelEx(&cfg, FastllmGemmFp32Fp16RouterTC16Kernel<4, 4, 1, 8, true>,
                        static_cast<const float *>(input), static_cast<const half *>(weight),
                        static_cast<float *>(output), scratch.partials, scratch.counters, n, m, k) == cudaSuccess) {
                    return true;
                }
            }
        }
#endif
        FastllmGemmFp32Fp16RouterTC16Kernel<4, 4, 1, 8, false>
            <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input), static_cast<const half *>(weight),
                static_cast<float *>(output), scratch.partials, scratch.counters, n, m, k);
        return cudaGetLastError() == cudaSuccess;
    }
#if CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        static thread_local int prevDev = -1;
        static thread_local bool pdlOk = false;
        if (device != prevDev) {
            cudaFuncAttributes attr{};
            auto rc = cudaFuncGetAttributes(&attr, FastllmGemmFp32Fp16RouterTCKernel<4, 4, 1, 8, true>);
            pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
            if (rc != cudaSuccess) cudaGetLastError();
            prevDev = device;
        }
        if (pdlOk) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(k / 16, 8);
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, FastllmGemmFp32Fp16RouterTCKernel<4, 4, 1, 8, true>,
                    static_cast<const float *>(input), static_cast<const half *>(weight),
                    static_cast<float *>(output), scratch.partials, scratch.counters, n, m, k) == cudaSuccess) {
                return true;
            }
        }
    }
#endif
    FastllmGemmFp32Fp16RouterTCKernel<4, 4, 1, 8, false>
        <<<dim3(k / 16, 8), 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(input), static_cast<const half *>(weight),
            static_cast<float *>(output), scratch.partials, scratch.counters, n, m, k);
    return cudaGetLastError() == cudaSuccess;
}
#else
bool FastllmCudaFp32HalfMatMulFloat32(const void *, const void *, void *, int, int, int) {
    return false;
}
#endif

struct FastllmSplitPackedSpec {
    half *outputs[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int offsets[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int widths[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int count;
    int total;
};

__global__ void FastllmSplitPackedRowsHalfVec8Kernel(
        const half * __restrict__ src, FastllmSplitPackedSpec spec, int rows) {
    const int row = blockIdx.y;
    const int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = vecIdx * 8;
    if (row >= rows || col >= spec.total) return;
    const uint4 v = *reinterpret_cast<const uint4 *>(src + size_t(row) * spec.total + col);
    int k = 0;
    while (k + 1 < spec.count && col >= spec.offsets[k + 1]) ++k;
    const int localCol = col - spec.offsets[k];
    *reinterpret_cast<uint4 *>(spec.outputs[k] + size_t(row) * spec.widths[k] + localCol) = v;
}

namespace {
struct PackedHalfKey {
    int device, columns, paddedRows;
    std::vector<std::pair<const fastllm::Data *, int>> parts;
    bool operator<(const PackedHalfKey &other) const {
        return std::tie(device, columns, paddedRows, parts) <
               std::tie(other.device, other.columns, other.paddedRows, other.parts);
    }
};
std::mutex packedHalfMutex;
struct PackedHalfWeight {
    half *data;
    bool ownsCopy;
};
std::map<PackedHalfKey, PackedHalfWeight> packedHalfWeights;

bool CopyPackedHalfWeights(const PackedHalfKey &key, half *packed) {
    size_t rows = 0;
    cudaError_t status = cudaSuccess;
    for (const auto &part : key.parts) {
        status = cudaMemcpyAsync(packed + rows * key.columns, part.first->cudaData,
                                 size_t(part.second) * key.columns * sizeof(half),
                                 cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        if (status != cudaSuccess) break;
        rows += part.second;
    }
    if (status == cudaSuccess && rows < size_t(key.paddedRows))
        status = cudaMemsetAsync(packed + rows * key.columns, 0,
                                 (key.paddedRows - rows) * key.columns * sizeof(half), cudaStreamPerThread);
    // Also drain earlier copies when submitting a later part failed.
    return cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && status == cudaSuccess;
}

half *GetPackedHalfWeights(int device, int columns, int paddedRows,
                           const fastllm::Data *const *weights, int count) {
    PackedHalfKey key{device, columns, paddedRows, {}};
    for (int i = 0; i < count; ++i) {
        const auto &weight = *weights[i];
        if (!weight.isModelWeight || weight.isFake || weight.cudaDataBorrowed) return nullptr;
        key.parts.emplace_back(&weight, weight.dims[0]);
    }
    std::lock_guard<std::mutex> lock(packedHalfMutex);
    auto existing = packedHalfWeights.find(key);
    if (existing != packedHalfWeights.end()) return existing->second.data;
    if (FastllmCudaGraphIsCapturingFast()) return nullptr;

    half *packed = nullptr;
    if (cudaMalloc(&packed, size_t(paddedRows) * columns * sizeof(half)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (!CopyPackedHalfWeights(key, packed)) {
        cudaFree(packed);
        cudaGetLastError();
        return nullptr;
    }
    packedHalfWeights.emplace(std::move(key), PackedHalfWeight{packed, true});
    return packed;
}
} // namespace

bool FastllmCudaCoalesceHalfWeights(fastllm::Data *const *weights, int count) {
    using namespace fastllm;
    if (!weights || count < 2 || count > 4 || FastllmCudaGraphIsCapturingFast()) return false;
    const int device = FastllmCudaGetDevice();
    PackedHalfKey key{device, 0, 0, {}};
    size_t bytes = 0;
    for (int i = 0; i < count; ++i) {
        if (!weights[i]) return false;
        const Data &w = *weights[i];
        if (w.dataType != FLOAT16 || !w.isModelWeight || w.isFake || w.cudaDataBorrowed ||
            w.multiDeviceData || !w.cudaData || !w.extraCudaData.empty() || w.dataDevice != CUDA ||
            w.dataDeviceIds.size() != 1 || w.dataDeviceIds.front() != device || w.dims.size() != 2 ||
            w.dims[0] <= 0 || w.dims[1] <= 0 || (i && key.columns != w.dims[1]) ||
            w.dims[0] > INT_MAX - key.paddedRows || w.strides.size() != 2 ||
            w.strides[0] != uint64_t(w.dims[1]) || w.strides[1] != 1 ||
            IsCudaWorkspacePointer(w.cudaData)) return false;
        for (const auto &part : key.parts)
            if (part.first->cudaData == w.cudaData) return false;
        const uint64_t size = w.GetBytes();
        if (size % 256 || size != uint64_t(w.dims[0]) * w.dims[1] * sizeof(half) ||
            w.expansionBytes > size || size > SIZE_MAX - bytes) return false;
        key.columns = w.dims[1];
        key.paddedRows += w.dims[0];
        key.parts.emplace_back(&w, w.dims[0]);
        bytes += size;
    }
    // These immutable shards are installed before warmup and before any graph
    // can capture their addresses. Each tensor owns its slice independently.
    std::shared_ptr<CudaWorkspace> arena;
    try {
        arena = std::make_shared<CudaWorkspace>(device, bytes, bytes);
    } catch (const CudaWorkspaceExhausted &) {
        return false;
    }
    Data slices[4];
    for (int i = 0; i < count; ++i) {
        slices[i].cudaData = AllocateCudaWorkspace(arena, weights[i]->GetBytes());
        if (!slices[i].cudaData) return false;
    }
    auto *packed = static_cast<half *>(slices[0].cudaData);
    if (!CopyPackedHalfWeights(key, packed)) return false;
    std::lock_guard<std::mutex> lock(packedHalfMutex);
    if (!packedHalfWeights.emplace(std::move(key), PackedHalfWeight{packed, false}).second) return false;
    for (int i = 0; i < count; ++i) {
        FastllmCudaForceFree(weights[i]->cudaData);
        weights[i]->cudaData = slices[i].cudaData;
        slices[i].cudaData = nullptr;
    }
    return true;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
static void ReleaseSharedWeightFp16(const fastllm::Data *weight);
void FastllmCudaReleasePackedHcQ8(const fastllm::Data *weight);
void FastllmCudaReleasePackedQ6KWeight(const void *source);
#endif
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
#include "basalt-i8.h"
#endif
void FastllmCudaReleasePackedHalfWeights(const fastllm::Data *weight) {
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    if (weight->isBasaltWeight) fastllm::ReleaseBasaltI8DeviceCopies(*weight);
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (weight->dataType == fastllm::DATA_GGUF_FORMAT) {
        ReleaseSharedWeightFp16(weight);
        FastllmCudaReleasePackedHcQ8(weight);
        if (weight->ggmlType == GGML_TYPE_Q6_K) FastllmCudaReleasePackedQ6KWeight(weight->cudaData);
        return;
    }
#endif
    std::lock_guard<std::mutex> lock(packedHalfMutex);
    for (auto it = packedHalfWeights.begin(); it != packedHalfWeights.end();) {
        const auto &parts = it->first.parts;
        if (std::none_of(parts.begin(), parts.end(), [weight](const auto &part) { return part.first == weight; })) {
            ++it;
            continue;
        }
        if (it->second.ownsCopy) cudaFree(it->second.data);
        it = packedHalfWeights.erase(it);
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
struct Sm75MultiLinearScatterSpec {
    half *outputs[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int offsets[FASTLLM_HALF_MULTI_LINEAR_MAX + 1];
    int widths[FASTLLM_HALF_MULTI_LINEAR_MAX];
    int count;
};

__device__ __forceinline__ void Sm75ScatterHalf(
        const Sm75MultiLinearScatterSpec &spec, int tok, int col, half val) {
#pragma unroll
    for (int i = 0; i < FASTLLM_HALF_MULTI_LINEAR_MAX; ++i) {
        if (i < spec.count && col >= spec.offsets[i] && col < spec.offsets[i + 1]) {
            spec.outputs[i][(size_t)tok * spec.widths[i] + (col - spec.offsets[i])] = val;
            return;
        }
    }
}

// SM75 zero-SMEM register-direct 128-bit FP16xFP16 -> FP32 acc -> FP16 kernel.
// Supports both MultiLinear direct scatter (SCATTER=true, eliminating packedOut
// and FastllmSplitPackedRowsHalfVec8Kernel) and single contiguous Linear
// (SCATTER=false, e.g. out_proj 2048x2048).
template <int NT, int N_WARPS, int SUBS_W, int K_WARPS, bool SCATTER>
__global__ __launch_bounds__(N_WARPS * K_WARPS * 32)
void Sm75Fp16NoSmemKernel(
        const half * __restrict__ X,
        const half * __restrict__ W,
        half * __restrict__ outContig,
        Sm75MultiLinearScatterSpec spec,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int BN = N_WARPS * SUBS_W * 16;
    constexpr int BM = NT * 8;
    constexpr int THREADS = N_WARPS * K_WARPS * 32;
    const int nBase = blockIdx.x * BN;
    if (nBase >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wn = warp % N_WARPS;
    const int wk = warp / N_WARPS;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tidInGroup = lane & 3;

    float d0[SUBS_W][NT], d1[SUBS_W][NT], d2[SUBS_W][NT], d3[SUBS_W][NT];
#pragma unroll
    for (int s = 0; s < SUBS_W; ++s)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            d0[s][nt] = d1[s][nt] = d2[s][nt] = d3[s][nt] = 0.0f;

    const half *xRow[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int r = nt * 8 + groupID;
        xRow[nt] = X + (size_t)(r < M ? r : 0) * K;
    }
    const half *w0[SUBS_W], *w1[SUBS_W];
#pragma unroll
    for (int s = 0; s < SUBS_W; ++s) {
        int r0 = nBase + (wn * SUBS_W + s) * 16 + groupID;
        w0[s] = W + (size_t)(r0 < N ? r0 : 0) * K;
        w1[s] = W + (size_t)(r0 + 8 < N ? r0 + 8 : 0) * K;
    }

    const int numSteps = K >> 5;
    int st = wk;
    if (st < numSteps) {
        uint4 a0[SUBS_W], a1[SUBS_W], xv[NT];
        int kOff = st * 32 + tidInGroup * 8;
#pragma unroll
        for (int s = 0; s < SUBS_W; ++s) {
            a0[s] = __ldg(reinterpret_cast<const uint4 *>(w0[s] + kOff));
            a1[s] = __ldg(reinterpret_cast<const uint4 *>(w1[s] + kOff));
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) xv[nt] = __ldg(reinterpret_cast<const uint4 *>(xRow[nt] + kOff));

        for (;;) {
            int stN = st + K_WARPS;
            uint4 a0N[SUBS_W], a1N[SUBS_W], xvN[NT];
            if (stN < numSteps) {
                int kN = stN * 32 + tidInGroup * 8;
#pragma unroll
                for (int s = 0; s < SUBS_W; ++s) {
                    a0N[s] = __ldg(reinterpret_cast<const uint4 *>(w0[s] + kN));
                    a1N[s] = __ldg(reinterpret_cast<const uint4 *>(w1[s] + kN));
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) xvN[nt] = __ldg(reinterpret_cast<const uint4 *>(xRow[nt] + kN));
            }
#pragma unroll
            for (int s = 0; s < SUBS_W; ++s) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt], a0[s].x, a1[s].x, xv[nt].x);
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt], a0[s].y, a1[s].y, xv[nt].y);
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt], a0[s].z, a1[s].z, xv[nt].z);
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt], a0[s].w, a1[s].w, xv[nt].w);
                }
            }
            if (stN >= numSteps) break;
            st = stN;
#pragma unroll
            for (int s = 0; s < SUBS_W; ++s) { a0[s] = a0N[s]; a1[s] = a1N[s]; }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) xv[nt] = xvN[nt];
        }
    }

    __shared__ float red[K_WARPS][N_WARPS * 16][BM + 1];
#pragma unroll
    for (int s = 0; s < SUBS_W; ++s) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = nt * 8 + tidInGroup * 2;
            red[wk][wn * 16 + groupID    ][c0 + 0] = d0[s][nt];
            red[wk][wn * 16 + groupID    ][c0 + 1] = d1[s][nt];
            red[wk][wn * 16 + groupID + 8][c0 + 0] = d2[s][nt];
            red[wk][wn * 16 + groupID + 8][c0 + 1] = d3[s][nt];
        }
        __syncthreads();
        constexpr int ELEMS = N_WARPS * 16 * BM;
        for (int idx = tid; idx < ELEMS; idx += THREADS) {
            int tok = idx / (N_WARPS * 16), loc = idx % (N_WARPS * 16);
            int wni = loc >> 4, nInSub = loc & 15;
            int col = nBase + (wni * SUBS_W + s) * 16 + nInSub;
            if (tok < M && col < N) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < K_WARPS; ++k) sum += red[k][loc][tok];
                half hv = __float2half_rn(sum);
                if constexpr (SCATTER) {
                    Sm75ScatterHalf(spec, tok, col, hv);
                } else {
                    outContig[(size_t)tok * N + col] = hv;
                }
            }
        }
        if (s + 1 < SUBS_W) __syncthreads();
    }
#endif
}

template <int Rows, int NW, int Subtiles, int KW, bool Scatter>
static bool LaunchSm75HalfLinear(const half *input, const half *weight,
        half *output, Sm75MultiLinearScatterSpec spec, int rows, int columns, int inner) {
    constexpr int tile = NW * Subtiles * 16;
    constexpr auto kernel = Sm75Fp16NoSmemKernel<Rows, NW, Subtiles, KW, Scatter>;
    if (!Qwen4HasKernelImage<kernel, 75>()) return false;
    kernel<<<(columns + tile - 1) / tile, NW * KW * 32, 0, cudaStreamPerThread>>>(
        input, weight, output, spec, rows, columns, inner);
    return cudaGetLastError() == cudaSuccess;
}

static bool TrySm75MultiLinear(const HalfMultiLinearCase &op, const half *weight) {
    if (op.columns != 2048 || op.rows < 8 || op.rows > 32 ||
        (op.total != 6176 && !(op.total == 4608 && op.rows <= 24))) return false;
    Sm75MultiLinearScatterSpec spec{};
    spec.count = op.count;
    for (int i = 0; i < op.count; ++i) {
        spec.outputs[i] = op.outputs[i];
        spec.widths[i] = op.widths[i];
        spec.offsets[i + 1] = spec.offsets[i] + op.widths[i];
    }
    const auto launch = [&](auto kernel) {
        return kernel(op.input, weight, nullptr, spec, op.rows, op.total, op.columns);
    };
    if (op.rows == 8 && op.total == 4608) return launch(LaunchSm75HalfLinear<1, 1, 1, 4, true>);
    if (op.rows == 8) return launch(LaunchSm75HalfLinear<1, 1, 2, 4, true>);
    if (op.rows <= 16) return launch(LaunchSm75HalfLinear<2, 1, 2, 4, true>);
    if (op.total == 4608) return launch(LaunchSm75HalfLinear<3, 1, 2, 4, true>);
    if (op.rows <= 24) return launch(LaunchSm75HalfLinear<3, 2, 2, 2, true>);
    return launch(LaunchSm75HalfLinear<4, 2, 2, 2, true>);
}

namespace {
__device__ __forceinline__ uint32_t Sm75Fp16FileFp8PairToH2(uint32_t bb, int hi) {
    const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
    return (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
}
__device__ __forceinline__ uint32_t Sm75Fp16FileLdCsU32(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// SM75 W8A16 mma.m16n8k8.f32 Mixed FP8_E4M3_BLOCK_128 / FP16 MultiLinear (rows=2..16, STACK:0, SHARED:0!).
// Eliminates Dual-FP16 2x weight reads & SplitPacked launch for GDN (qkv+z+b+a) and QSA (q+k+v+iqk) at C1/C2/C4!
template <int MAX_M>
__global__ __launch_bounds__(128, 4)
void Sm75W8A16TcMultiLinearMixedFp8Kernel(
        const half * __restrict__ A,
        const void * __restrict__ w0, const void * __restrict__ w1,
        const void * __restrict__ w2, const void * __restrict__ w3,
        half * __restrict__ o0, half * __restrict__ o1,
        half * __restrict__ o2, half * __restrict__ o3,
        int width0, int width1, int width2, int width3,
        int totalOut, int M, int K, uint32_t fp8Mask) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int gBase = (blockIdx.x * 4 + warp) * 8;
    if (gBase >= totalOut) return;

    int tIdx = 0;
    int localBase = gBase;
    int curW = width0;
    const void *wPtr = w0;
    half *outPtr = o0;
    if (localBase >= width0) {
        localBase -= width0;
        if (localBase < width1) {
            tIdx = 1; curW = width1; wPtr = w1; outPtr = o1;
        } else {
            localBase -= width1;
            if (localBase < width2) {
                tIdx = 2; curW = width2; wPtr = w2; outPtr = o2;
            } else {
                localBase -= width2;
                tIdx = 3; curW = width3; wPtr = w3; outPtr = o3;
            }
        }
    }
    const int numBlocks = K >> 7;
    const half *aRow0 = (gid < M) ? (A + size_t(gid) * K) : A;
    const half *aRow1 = (MAX_M > 8 && (gid + 8) < M) ? (A + size_t(gid + 8) * K) : A;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    const int myN = localBase + gid;
    if (fp8Mask & (1u << tIdx)) {
        const int perRow = numBlocks * 132;
        const uint8_t *wRow = (myN < curW) ? (static_cast<const uint8_t *>(wPtr) + size_t(myN) * perRow) : nullptr;
        for (int blk = 0; blk < numBlocks; ++blk) {
            const uint8_t *bPtr = wRow + size_t(blk) * 132;
            const float myScale = wRow ? (__ldg(reinterpret_cast<const float *>(bPtr + 128)) * 256.0f) : 0.0f;
            const float sC0 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3));
            const float sC1 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3) + 4);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int baseOff = (q << 5) + (tid4 << 3);
                const uint32_t ww0 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff) : 0u;
                const uint32_t ww1 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff + 4) : 0u;
                const int colOff = (blk << 7) + baseOff;
                const uint4 a0q = __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff));
                uint4 a1q = make_uint4(0, 0, 0, 0);
                if constexpr (MAX_M > 8) a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
                const uint32_t b0 = Sm75Fp16FileFp8PairToH2(ww0, 0), b1 = Sm75Fp16FileFp8PairToH2(ww0, 1);
                const uint32_t b2 = Sm75Fp16FileFp8PairToH2(ww1, 0), b3 = Sm75Fp16FileFp8PairToH2(ww1, 1);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                      "r"(a0q.y), "r"(a1q.y), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                      "r"(a0q.w), "r"(a1q.w), "r"(b3));
            }
            tot0 = fmaf(d0, sC0, tot0);
            tot1 = fmaf(d1, sC1, tot1);
            if constexpr (MAX_M > 8) {
                tot2 = fmaf(d2, sC0, tot2);
                tot3 = fmaf(d3, sC1, tot3);
            }
        }
    } else {
        const half *wRow = (myN < curW) ? (static_cast<const half *>(wPtr) + size_t(myN) * K) : nullptr;
        for (int blk = 0; blk < numBlocks; ++blk) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
                const uint4 wq = wRow ? __ldg(reinterpret_cast<const uint4 *>(wRow + colOff)) : make_uint4(0, 0, 0, 0);
                const uint4 a0q = __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff));
                uint4 a1q = make_uint4(0, 0, 0, 0);
                if constexpr (MAX_M > 8) a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(tot0), "+f"(tot1), "+f"(tot2), "+f"(tot3)
                    : "r"(a0q.x), "r"(a1q.x), "r"(wq.x),
                      "r"(a0q.y), "r"(a1q.y), "r"(wq.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(tot0), "+f"(tot1), "+f"(tot2), "+f"(tot3)
                    : "r"(a0q.z), "r"(a1q.z), "r"(wq.z),
                      "r"(a0q.w), "r"(a1q.w), "r"(wq.w));
            }
        }
    }

    const int c0 = localBase + tid4 * 2;
    const int c1 = c0 + 1;
    if (gid < M) {
        if (c0 < curW) outPtr[size_t(gid) * curW + c0] = __float2half_rn(tot0);
        if (c1 < curW) outPtr[size_t(gid) * curW + c1] = __float2half_rn(tot1);
    }
    if constexpr (MAX_M > 8) {
        if ((gid + 8) < M) {
            if (c0 < curW) outPtr[size_t(gid + 8) * curW + c0] = __float2half_rn(tot2);
            if (c1 < curW) outPtr[size_t(gid + 8) * curW + c1] = __float2half_rn(tot3);
        }
    }
}

// Phase 4B: SM75 W8A16 mma.m16n8k8.f32 128B-coalesced SMEM-B + Split-K=2 Mixed FP8/FP16 MultiLinear (<=64 reg, STACK:0!).
// 16 rows/CTA (193 GDN / 200 QSA CTAs vs 97/100), union 4,352 B SMEM (7 CTAs/SM at 32 KiB SMEM + 32 KiB L1).
template <int MAX_M>
__global__ __launch_bounds__(128, MAX_M <= 8 ? 8 : 6)
void Sm75W8A16TcMultiLinearSmemBSplit2Kernel(
        const half * __restrict__ A,
        const void * __restrict__ w0, const void * __restrict__ w1,
        const void * __restrict__ w2, const void * __restrict__ w3,
        half * __restrict__ o0, half * __restrict__ o1,
        half * __restrict__ o2, half * __restrict__ o3,
        int width0, int width1, int width2, int width3,
        int totalOut, int M, int K, uint32_t fp8Mask) {
    constexpr int WARPS_N = 2;
    constexpr int WARPS_K = 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int gBase = (blockIdx.x * WARPS_N + wn) * 8;
    const bool activeWarp = (gBase < totalOut);
    const bool valid0 = (gid < M);
    const bool valid1 = (MAX_M > 8) && ((gid + 8) < M);

    union SharedBuf {
        struct {
            uint32_t w[4][8][33];
            float s[4][8];
        } st;
        float red[WARPS_K][WARPS_N][MAX_M][8];
    };
    __shared__ SharedBuf smem;

    int tIdx = 0;
    int localBase = gBase;
    int curW = width0;
    const void *wPtr = w0;
    half *outPtr = o0;
    if (activeWarp && localBase >= width0) {
        localBase -= width0;
        if (localBase < width1) {
            tIdx = 1; curW = width1; wPtr = w1; outPtr = o1;
        } else {
            localBase -= width1;
            if (localBase < width2) {
                tIdx = 2; curW = width2; wPtr = w2; outPtr = o2;
            } else {
                localBase -= width2;
                tIdx = 3; curW = width3; wPtr = w3; outPtr = o3;
            }
        }
    }

    const int numBlocks = K >> 7;
    const half *aRow0 = valid0 ? (A + size_t(gid) * K) : A;
    const half *aRow1 = valid1 ? (A + size_t(gid + 8) * K) : A;
    const uint32_t zeroReg = 0u;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    if (activeWarp) {
        const bool isFp8 = ((fp8Mask & (1u << tIdx)) != 0u);
        const bool fullN = (localBase + 8 <= curW);
        if (isFp8) {
            const size_t perRow = size_t(numBlocks) * 132;
            const uint8_t *bp0 = static_cast<const uint8_t *>(wPtr) + size_t(localBase) * perRow + size_t(wk) * 132;
            for (int blk = wk; blk < numBlocks; blk += WARPS_K, bp0 += size_t(WARPS_K) * 132) {
                const uint8_t *rp = bp0;
#pragma unroll 2
                for (int r = 0; r < 8; ++r, rp += perRow) {
                    if (fullN || (localBase + r) < curW) {
                        smem.st.w[warp][r][lane] = Sm75Fp16FileLdCsU32(rp + lane * 4);
                    } else {
                        smem.st.w[warp][r][lane] = 0u;
                    }
                }
                if (lane < 8) {
                    smem.st.s[warp][lane] = (fullN || (localBase + lane) < curW)
                        ? (__ldg(reinterpret_cast<const float *>(bp0 + size_t(lane) * perRow + 128)) * 256.0f)
                        : 0.0f;
                }
                __syncwarp();
                const float sC0 = smem.st.s[warp][tid4 * 2];
                const float sC1 = smem.st.s[warp][tid4 * 2 + 1];
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 2
                for (int q = 0; q < 4; ++q) {
                    const int wIdx = q * 8 + tid4 * 2;
                    const uint32_t ww0 = smem.st.w[warp][gid][wIdx];
                    const uint32_t ww1 = smem.st.w[warp][gid][wIdx + 1];
                    const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
                    const uint4 a0q = valid0 ? __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff)) : make_uint4(0, 0, 0, 0);
                    uint4 a1q = make_uint4(zeroReg, zeroReg, zeroReg, zeroReg);
                    if constexpr (MAX_M > 8) {
                        if (valid1) a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
                    }
                    const uint32_t b0 = Sm75Fp16FileFp8PairToH2(ww0, 0), b1 = Sm75Fp16FileFp8PairToH2(ww0, 1);
                    const uint32_t b2 = Sm75Fp16FileFp8PairToH2(ww1, 0), b3 = Sm75Fp16FileFp8PairToH2(ww1, 1);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                          "r"(a0q.y), "r"(a1q.y), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                          "r"(a0q.w), "r"(a1q.w), "r"(b3));
                }
                tot0 = fmaf(d0, sC0, tot0);
                tot1 = fmaf(d1, sC1, tot1);
                if constexpr (MAX_M > 8) {
                    tot2 = fmaf(d2, sC0, tot2);
                    tot3 = fmaf(d3, sC1, tot3);
                }
                __syncwarp();
            }
        } else {
            const half *wBase = static_cast<const half *>(wPtr) + size_t(localBase) * K;
            for (int blk = wk; blk < numBlocks; blk += WARPS_K) {
#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    const int colBase = (blk << 7) + (h << 6);
                    const half *rp = wBase + colBase;
#pragma unroll 2
                    for (int r = 0; r < 8; ++r, rp += K) {
                        if (fullN || (localBase + r) < curW) {
                            smem.st.w[warp][r][lane] = __ldg(reinterpret_cast<const uint32_t *>(rp) + lane);
                        } else {
                            smem.st.w[warp][r][lane] = 0u;
                        }
                    }
                    __syncwarp();
#pragma unroll 2
                    for (int q = 0; q < 2; ++q) {
                        const int wIdx = q * 16 + tid4 * 4;
                        const uint32_t b0 = smem.st.w[warp][gid][wIdx];
                        const uint32_t b1 = smem.st.w[warp][gid][wIdx + 1];
                        const uint32_t b2 = smem.st.w[warp][gid][wIdx + 2];
                        const uint32_t b3 = smem.st.w[warp][gid][wIdx + 3];
                        const int colOff = colBase + (q << 5) + (tid4 << 3);
                        const uint4 a0q = valid0 ? __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff)) : make_uint4(0, 0, 0, 0);
                        uint4 a1q = make_uint4(zeroReg, zeroReg, zeroReg, zeroReg);
                        if constexpr (MAX_M > 8) {
                            if (valid1) a1q = __ldg(reinterpret_cast<const uint4 *>(aRow1 + colOff));
                        }
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(tot0), "+f"(tot1), "+f"(tot2), "+f"(tot3)
                            : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                              "r"(a0q.y), "r"(a1q.y), "r"(b1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(tot0), "+f"(tot1), "+f"(tot2), "+f"(tot3)
                            : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                              "r"(a0q.w), "r"(a1q.w), "r"(b3));
                    }
                    __syncwarp();
                }
            }
        }
    }

    __syncthreads();
    if (valid0) {
        smem.red[wk][wn][gid][tid4 * 2] = tot0;
        smem.red[wk][wn][gid][tid4 * 2 + 1] = tot1;
    }
    if constexpr (MAX_M > 8) {
        if (valid1) {
            smem.red[wk][wn][gid + 8][tid4 * 2] = tot2;
            smem.red[wk][wn][gid + 8][tid4 * 2 + 1] = tot3;
        }
    }
    __syncthreads();

    if (wk == 0 && activeWarp) {
        const int c0 = localBase + tid4 * 2;
        const int c1 = c0 + 1;
        if (valid0) {
            if (c0 < curW) outPtr[size_t(gid) * curW + c0] = __float2half_rn(smem.red[0][wn][gid][tid4 * 2] + smem.red[1][wn][gid][tid4 * 2]);
            if (c1 < curW) outPtr[size_t(gid) * curW + c1] = __float2half_rn(smem.red[0][wn][gid][tid4 * 2 + 1] + smem.red[1][wn][gid][tid4 * 2 + 1]);
        }
        if constexpr (MAX_M > 8) {
            if (valid1) {
                if (c0 < curW) outPtr[size_t(gid + 8) * curW + c0] = __float2half_rn(smem.red[0][wn][gid + 8][tid4 * 2] + smem.red[1][wn][gid + 8][tid4 * 2]);
                if (c1 < curW) outPtr[size_t(gid + 8) * curW + c1] = __float2half_rn(smem.red[0][wn][gid + 8][tid4 * 2 + 1] + smem.red[1][wn][gid + 8][tid4 * 2 + 1]);
            }
        }
    }
}

static uint32_t Sm75Fp16FileW8A16TcMask() {
    static const uint32_t mask = []() -> uint32_t {
        if (const char *m = std::getenv("FASTLLM_SM75_W8A16_TC_MASK")) {
            if (m[0]) return static_cast<uint32_t>(std::strtoul(m, nullptr, 0));
        }
        const char *e = std::getenv("FASTLLM_SM75_W8A16_TC");
        return (e && e[0] == '0') ? 0u : 0xBBu;
    }();
    return mask;
}
static bool Sm75Fp16FileW8A16TcEnabledBit(int rows, uint32_t bitLe8, uint32_t bitGt8) {
    const uint32_t mask = Sm75Fp16FileW8A16TcMask();
    return (rows <= 8) ? ((mask & bitLe8) != 0u) : ((mask & bitGt8) != 0u);
}
} // namespace
#endif
bool FastllmCudaHalfMultiLinear(
        const fastllm::Data &input,
        const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count) {
    if (count <= 0 || count > FASTLLM_HALF_MULTI_LINEAR_MAX ||
        weights == nullptr || outputs == nullptr ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.cudaData == nullptr || input.dims.empty() ||
        input.multiDeviceData) {
        return false;
    }
    const int columns = input.dims.back();
    const uint64_t inputCount = input.Count(0);
    if (columns <= 0 || inputCount / columns > INT_MAX) return false;
    const int rows = (int)(inputCount / columns);
    const int inputDevice = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    if (inputCount != (uint64_t)rows * columns ||
        rows < 1) {
        return false;
    }

    HalfMultiLinearCase operation{reinterpret_cast<const half *>(input.cudaData),
        {}, {}, {}, rows, columns, count, 0};
    uint32_t fp8Mask = 0;
    const void *rawWeights[FASTLLM_HALF_MULTI_LINEAR_MAX] = {};
    for (int i = 0; i < count; i++) {
        const fastllm::Data *weight = weights[i];
        fastllm::Data *output = outputs[i];
        const int weightDevice = weight != nullptr &&
                !weight->dataDeviceIds.empty()
            ? weight->dataDeviceIds[0] : inputDevice;
        const int outputDevice = output != nullptr &&
                !output->dataDeviceIds.empty()
            ? output->dataDeviceIds[0] : inputDevice;
        const bool isFp8 = (weight != nullptr && weight->dataType == fastllm::DataType::FP8_E4M3_BLOCK_128);
        if (weight == nullptr || output == nullptr ||
            weight->dataDevice != fastllm::DataDevice::CUDA ||
            (!isFp8 && weight->dataType != fastllm::DataType::FLOAT16) ||
            weight->cudaData == nullptr || weight->dims.size() != 2 ||
            weight->dims[1] != columns || weight->dims[0] <= 0 ||
            weight->multiDeviceData ||
            output->dataDevice != fastllm::DataDevice::CUDA ||
            output->dataType != fastllm::DataType::FLOAT16 ||
            output->cudaData == nullptr || output->multiDeviceData ||
            weightDevice != inputDevice || outputDevice != inputDevice) {
            return false;
        }
        std::vector<int> expectedDims = input.dims;
        expectedDims.back() = weight->dims[0];
        if (output->dims != expectedDims) {
            return false;
        }
        if (isFp8) fp8Mask |= (1u << i);
        rawWeights[i] = weight->cudaData;
        operation.weights[i] = reinterpret_cast<const half *>(weight->cudaData);
        operation.outputs[i] = reinterpret_cast<half *>(output->cudaData);
        operation.widths[i] = weight->dims[0];
        if (operation.total > INT_MAX - weight->dims[0]) return false;
        operation.total += weight->dims[0];
    }
    if (fp8Mask != 0u) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (Sm75Fp16FileW8A16TcEnabledBit(rows, 0x04u, 0x08u) && FastllmCudaRuntimeArch() == 75 &&
            rows >= 2 && rows <= 16 && (columns & 127) == 0 &&
            (reinterpret_cast<uintptr_t>(operation.input) & 15u) == 0u) {
            bool mult8 = true;
            for (int i = 0; i < count; ++i) {
                if ((operation.widths[i] & 7) != 0) { mult8 = false; break; }
            }
            if (mult8) {
                const int grid = (operation.total + 15) >> 4;
                if (rows <= 8) {
                    Sm75W8A16TcMultiLinearSmemBSplit2Kernel<8><<<grid, 128, 0, cudaStreamPerThread>>>(
                        operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                        operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                        operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                        operation.total, rows, columns, fp8Mask);
                } else {
                    Sm75W8A16TcMultiLinearSmemBSplit2Kernel<16><<<grid, 128, 0, cudaStreamPerThread>>>(
                        operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                        operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                        operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                        operation.total, rows, columns, fp8Mask);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
#endif
#if !defined(USE_ROCM)
        if (FastllmCudaRuntimeArch() == 75 && rows >= 1 && rows <= 8 && (columns & 127) == 0 &&
            (reinterpret_cast<uintptr_t>(operation.input) & 15u) == 0u) {
            const int grid8 = (operation.total + 7) >> 3;
            switch (rows) {
                case 1: FastllmHalfMultiLinearSm75MixedFp8Kernel<1><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 2: FastllmHalfMultiLinearSm75MixedFp8Kernel<2><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 3: FastllmHalfMultiLinearSm75MixedFp8Kernel<3><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 4: FastllmHalfMultiLinearSm75MixedFp8Kernel<4><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 5: FastllmHalfMultiLinearSm75MixedFp8Kernel<5><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 6: FastllmHalfMultiLinearSm75MixedFp8Kernel<6><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 7: FastllmHalfMultiLinearSm75MixedFp8Kernel<7><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
                case 8: FastllmHalfMultiLinearSm75MixedFp8Kernel<8><<<grid8, 128, 0, cudaStreamPerThread>>>(
                    operation.input, rawWeights[0], rawWeights[1], rawWeights[2], rawWeights[3],
                    operation.outputs[0], operation.outputs[1], operation.outputs[2], operation.outputs[3],
                    operation.widths[0], operation.widths[1], operation.widths[2], operation.widths[3],
                    operation.total, columns, fp8Mask); return cudaGetLastError() == cudaSuccess;
            }
        }
#if !defined(CUDA_NO_TENSOR_CORE)
        // Dual-Format Persistent FP16 packed TC path for rows>=9 (C3/C4 decode/verify inside CUDA Graph AND QSA prefill!)
        if (FastllmCudaRuntimeArch() == 75 && rows >= 9 && count >= 2 && count <= 4 &&
            columns >= 512 && (columns % 8) == 0 && (operation.total % 8) == 0) {
            bool aligned = ((uintptr_t(operation.input) & 15u) == 0u);
            for (int i = 0; i < count && aligned; ++i) {
                if ((operation.widths[i] % 8) != 0 || ((uintptr_t(operation.outputs[i]) & 15u) != 0u)) aligned = false;
            }
            if (aligned) {
                const half *packedW = reinterpret_cast<const half *>(FastllmCudaLookupDualFp16Packed(
                    inputDevice, rawWeights[0], rawWeights[1],
                    count > 2 ? rawWeights[2] : nullptr,
                    count > 3 ? rawWeights[3] : nullptr,
                    operation.total, columns));
                if (packedW) {
                    const size_t outBytes = size_t(rows) * size_t(operation.total) * sizeof(half);
                    half *packedOut = reinterpret_cast<half *>(FastllmCudaGetDualFp16DecodeScratch(inputDevice, outBytes));
                    bool ownOut = false;
                    if (!packedOut && !FastllmCudaGraphIsCapturingFast()) {
                        packedOut = static_cast<half *>(FastllmCudaMalloc(outBytes));
                        ownOut = (packedOut != nullptr);
                    }
                    if (packedOut) {
                        cublasStatus_t st = CUBLAS_STATUS_INTERNAL_ERROR;
                        if (rows >= 32) {
                            const half alphaH = __float2half_rn(1.0f), betaH = __float2half_rn(0.0f);
                            st = cublasGemmEx(
                                getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                operation.total, rows, columns,
                                &alphaH, packedW, CUDA_R_16F, columns,
                                operation.input, CUDA_R_16F, columns,
                                &betaH, packedOut, CUDA_R_16F, operation.total,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        } else {
                            const float alphaF = 1.0f, betaF = 0.0f;
                            st = cublasGemmEx(
                                getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                operation.total, rows, columns,
                                &alphaF, packedW, CUDA_R_16F, columns,
                                operation.input, CUDA_R_16F, columns,
                                &betaF, packedOut, CUDA_R_16F, operation.total,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        }
                        if (st == CUBLAS_STATUS_SUCCESS) {
                            FastllmSplitPackedSpec spec{};
                            spec.count = count;
                            spec.total = operation.total;
                            int off = 0;
                            for (int i = 0; i < count; ++i) {
                                spec.outputs[i] = operation.outputs[i];
                                spec.offsets[i] = off;
                                spec.widths[i] = operation.widths[i];
                                off += operation.widths[i];
                            }
                            const int vecs = operation.total / 8;
                            const dim3 splitGrid((vecs + 255) / 256, rows);
                            FastllmSplitPackedRowsHalfVec8Kernel<<<splitGrid, 256, 0, cudaStreamPerThread>>>(
                                packedOut, spec, rows);
                            if (ownOut) FastllmCudaFree(packedOut);
                            return cudaGetLastError() == cudaSuccess;
                        }
                        if (ownOut) FastllmCudaFree(packedOut);
                    }
                }
            }
        }
#endif
#endif
        return false;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    const int arch = FastllmCudaRuntimeArch();
    const int multiTcMaxRows = (arch >= 120) ? 32 : 16;
    constexpr int packedMultiLinearMaxRows = 256;
    const int packedMultiLinearMinRows = (arch == 70 || arch == 75) ? 8 : ((arch >= 120) ? 33 : 24);
    if (!fastllm::kernels::Enabled() && rows >= packedMultiLinearMinRows &&
        (arch < 80 || rows > multiTcMaxRows) && rows <= packedMultiLinearMaxRows && count >= 2 && count <= 4 &&
        columns >= 512 && (columns % 8) == 0 && (operation.total % 8) == 0) {
        bool aligned = ((uintptr_t(operation.input) & 15) == 0);
        for (int i = 0; i < count && aligned; ++i) {
            if ((operation.widths[i] % 8) != 0 || ((uintptr_t(operation.outputs[i]) & 15) != 0)) aligned = false;
        }
        if (aligned) {
            half *packedW = GetPackedHalfWeights(inputDevice, columns, operation.total, weights, count);
            if (packedW) {
                if (arch == 75 && !(uintptr_t(packedW) & 15) &&
                    TrySm75MultiLinear(operation, packedW)) return true;
                half *packedOut = static_cast<half *>(FastllmCudaMalloc(size_t(rows) * operation.total * sizeof(half)));
                if (packedOut) {
                    bool sm70MultiDone = false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                    if (rows >= 8 && rows <= 16 && rows >= fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
                        sm70MultiDone = TryLaunchFp16Sm70<half, half, false>(
                            operation.input, packedW, packedOut, nullptr,
                            rows, columns, operation.total);
                    }
#endif
                    const float alphaF = 1.0f, betaF = 0.0f;
                    const cublasStatus_t st = sm70MultiDone ? CUBLAS_STATUS_SUCCESS : cublasGemmEx(
                        getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        operation.total, rows, columns,
                        &alphaF, packedW, CUDA_R_16F, columns,
                        operation.input, CUDA_R_16F, columns,
                        &betaF, packedOut, CUDA_R_16F, operation.total,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        FastllmSplitPackedSpec spec{};
                        spec.count = count;
                        spec.total = operation.total;
                        int off = 0;
                        for (int i = 0; i < count; ++i) {
                            spec.outputs[i] = operation.outputs[i];
                            spec.offsets[i] = off;
                            spec.widths[i] = operation.widths[i];
                            off += operation.widths[i];
                        }
                        const int vecs = operation.total / 8;
                        const dim3 splitGrid((vecs + 255) / 256, rows);
                        FastllmSplitPackedRowsHalfVec8Kernel<<<splitGrid, 256, 0, cudaStreamPerThread>>>(
                            packedOut, spec, rows);
                        FastllmCudaFree(packedOut);
                        return cudaGetLastError() == cudaSuccess;
                    }
                    FastllmCudaFree(packedOut);
                }
            }
        }
    }
    if (!fastllm::kernels::Enabled() && rows > 8 && rows <= 64 && count >= 2 && count <= 4 &&
        columns >= 512 && (columns % 512) == 0 && operation.total >= 16 && operation.total <= 512 &&
        FastllmCudaRuntimeArch() == 120 && (reinterpret_cast<uintptr_t>(operation.input) & 15) == 0) {
        FastllmHalfMultiLinearTCSpec spec{};
        spec.count = count;
        spec.tileOff[0] = 0;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (operation.widths[i] <= 0 || (operation.widths[i] % 16) != 0 ||
                (reinterpret_cast<uintptr_t>(operation.weights[i]) & 15) != 0) {
                ok = false;
                break;
            }
            spec.w[i] = operation.weights[i];
            spec.out[i] = operation.outputs[i];
            spec.k[i] = operation.widths[i];
            spec.tileOff[i + 1] = spec.tileOff[i] + (operation.widths[i] + 15) / 16;
        }
        if (ok) {
            auto launchSmall = [&](auto rtTag, auto skTag) -> bool {
                constexpr int RT = decltype(rtTag)::value;
                constexpr int SK = decltype(skTag)::value;
                const int nTiles = (rows + RT * 8 - 1) / (RT * 8);
                SplitKWorkspace scratch;
                if (!scratch.Prepare(spec.tileOff[count] * nTiles, SK, 16 * RT * 8)) return false;
                const dim3 grid(spec.tileOff[count], SK, nTiles);
#if CUDART_VERSION >= 12000
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearSmallSplitKTCKernel<RT, 4, SK, true>,
                        operation.input, spec, scratch.partials, scratch.counters, rows, columns) == cudaSuccess) {
                    return true;
                }
#endif
                FastllmGemmFp16MultiLinearSmallSplitKTCKernel<RT, 4, SK, false>
                    <<<grid, 128, 0, cudaStreamPerThread>>>(
                        operation.input, spec, scratch.partials, scratch.counters, rows, columns);
                return cudaGetLastError() == cudaSuccess;
            };
            const bool useSk16 = (columns >= 1024 && (columns % 1024) == 0 && spec.tileOff[count] <= 8);
            bool done = false;
            if (rows <= 8) {
                done = useSk16 ? launchSmall(std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{})
                               : launchSmall(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
            } else {
                done = useSk16 ? launchSmall(std::integral_constant<int, 2>{}, std::integral_constant<int, 16>{})
                               : launchSmall(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
            }
            if (done) return true;
        }
    }
    if (!fastllm::kernels::Enabled() && rows >= 5 && rows <= 8 && count <= 4 &&
        columns >= 1024 && (columns % 256) == 0 && operation.total >= 2048 &&
        FastllmCudaRuntimeArch() >= 120 &&
        Qwen4HasKernelImage<FastllmGemmFp16MultiLinearDirectTcV8Sm120Kernel<4, false>, 120>() &&
        (reinterpret_cast<uintptr_t>(operation.input) & 31) == 0) {
        FastllmHalfMultiLinearStreamSpec spec{};
        spec.count = count;
        spec.tileOff[0] = 0;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (operation.widths[i] <= 0 || (operation.widths[i] % 16) != 0 ||
                (reinterpret_cast<uintptr_t>(operation.weights[i]) & 31) != 0) {
                ok = false;
                break;
            }
            spec.w[i] = operation.weights[i];
            spec.out[i] = operation.outputs[i];
            spec.k[i] = operation.widths[i];
            spec.tileOff[i + 1] = spec.tileOff[i] + operation.widths[i] / 16;
        }
        if (ok) {
#if CUDART_VERSION >= 12000
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(spec.tileOff[count]);
            cfg.blockDim = dim3(32);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearDirectTcV8Sm120Kernel<4, true>,
                    operation.input, spec, rows, columns) == cudaSuccess) {
                return true;
            }
#endif
            FastllmGemmFp16MultiLinearDirectTcV8Sm120Kernel<4, false>
                <<<spec.tileOff[count], 32, 0, cudaStreamPerThread>>>(operation.input, spec, rows, columns);
            if (cudaGetLastError() == cudaSuccess) return true;
        }
    }
    if (!fastllm::kernels::Enabled() && rows >= 2 && rows <= 8 && count <= 4 && columns >= 1024 && (columns % 256) == 0 &&
        operation.total >= 2048 && FastllmCudaRuntimeArch() == 120 &&
        (reinterpret_cast<uintptr_t>(operation.input) & 15) == 0) {
        FastllmHalfMultiLinearStreamSpec spec{};
        spec.count = count;
        spec.tileOff[0] = 0;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (operation.widths[i] <= 0 || (operation.widths[i] % 8) != 0 ||
                (reinterpret_cast<uintptr_t>(operation.weights[i]) & 15) != 0) {
                ok = false;
                break;
            }
            spec.w[i] = operation.weights[i];
            spec.out[i] = operation.outputs[i];
            spec.k[i] = operation.widths[i];
            spec.tileOff[i + 1] = spec.tileOff[i] + operation.widths[i] / 8;
        }
        if (ok) {
            auto launchStream = [&](auto rMaxTag, auto rpwTag, auto warpsTag) -> bool {
                constexpr int R_MAX = decltype(rMaxTag)::value;
                constexpr int RPW = decltype(rpwTag)::value;
                constexpr int WARPS = decltype(warpsTag)::value;
#if CUDART_VERSION >= 12000
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(spec.tileOff[count]);
                cfg.blockDim = dim3(WARPS * 32);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearStreamSm120Kernel<R_MAX, RPW, WARPS, true>,
                        operation.input, spec, rows, columns) == cudaSuccess) {
                    return true;
                }
#endif
                FastllmGemmFp16MultiLinearStreamSm120Kernel<R_MAX, RPW, WARPS, false>
                    <<<spec.tileOff[count], WARPS * 32, 0, cudaStreamPerThread>>>(operation.input, spec, rows, columns);
                return cudaGetLastError() == cudaSuccess;
            };
            if (rows <= 4) {
                if (launchStream(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{})) return true;
            } else {
                if (launchStream(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{})) return true;
            }
        }
    }
    if (!fastllm::kernels::Enabled() && rows >= 4 && rows <= multiTcMaxRows && count <= 4 && columns >= 1024 && (columns % 128) == 0 &&
        operation.total >= 2048 && FastllmCudaRuntimeArch() == 120 &&
        (reinterpret_cast<uintptr_t>(operation.input) & 15) == 0) {
        FastllmHalfMultiLinearTCSpec spec{};
        spec.count = count;
        spec.tileOff[0] = 0;
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (operation.widths[i] <= 0 || (operation.widths[i] % 8) != 0 ||
                (reinterpret_cast<uintptr_t>(operation.weights[i]) & 15) != 0) {
                ok = false;
                break;
            }
            spec.w[i] = operation.weights[i];
            spec.out[i] = operation.outputs[i];
            spec.k[i] = operation.widths[i];
            spec.tileOff[i + 1] = spec.tileOff[i] + (operation.widths[i] + 15) / 16;
        }
        if (ok) {
            bool launchedPdl = false;
#if CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = (rows <= 8) ? dim3(spec.tileOff[count])
                            : (rows <= 16) ? dim3(spec.tileOff[count], (rows + 15) / 16)
                                           : dim3(spec.tileOff[count], (rows + 31) / 32);
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (rows <= 8) {
                    launchedPdl = (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearTCKernel<4, 4, 2, true>, operation.input, spec, rows, columns) == cudaSuccess);
                } else if (rows <= 16) {
                    launchedPdl = (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearTC16Kernel<4, 4, 2, true>, operation.input, spec, rows, columns) == cudaSuccess);
                } else {
                    launchedPdl = (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearTC32Kernel<4, 3, 2, true>, operation.input, spec, rows, columns) == cudaSuccess);
                }
            }
#endif
            if (!launchedPdl) {
                if (rows <= 8) {
                    FastllmGemmFp16MultiLinearTCKernel<4, 4, 2, false><<<spec.tileOff[count], 128, 0, cudaStreamPerThread>>>(operation.input, spec, rows, columns);
                } else if (rows <= 16) {
                    FastllmGemmFp16MultiLinearTC16Kernel<4, 4, 2, false><<<dim3(spec.tileOff[count], (rows + 15) / 16), 128, 0, cudaStreamPerThread>>>(operation.input, spec, rows, columns);
                } else {
                    FastllmGemmFp16MultiLinearTC32Kernel<4, 3, 2, false><<<dim3(spec.tileOff[count], (rows + 31) / 32), 128, 0, cudaStreamPerThread>>>(operation.input, spec, rows, columns);
                }
            }
            if (cudaGetLastError() == cudaSuccess) return true;
        }
    }
#endif
    int selected=0;
    if (fastllm::kernels::Enabled()) {
        using namespace fastllm::kernels;
        Signature sig{{6,FastllmCudaRuntimeArch(),inputDevice,rows,columns,count,
            operation.widths[0],operation.widths[1],operation.widths[2],operation.widths[3]}};
        CudaOutputsCase c{{&operation,RunHalfMultiLinear,HalfMultiLinearUnsupported,nullptr,0,false},{}};
        for(int i=0;i<count;++i)c.outputs.push_back({operation.outputs[i],size_t(rows)*operation.widths[i],fastllm::FLOAT16});
        selected=SelectCudaOutputs(halfMultiLinearFamily,sig,c);
        if(selected<0)selected=0;
    }
    return RunHalfMultiLinear(&operation,selected);
}

static bool HalfGemmFp32Accum(const void *input, const void *weight, void *output, int n, int m, int k) {
    const float alpha = 1.f, beta = 0.f;
    return cublasGemmEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        k, n, m, &alpha, weight, CUDA_R_16F, m, input, CUDA_R_16F, m,
        &beta, output, CUDA_R_16F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

bool fastllm::qwen4::TryGdnVerifyLinear(const Data &input, const Data &weight, Data &output) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    const auto &devices = input.dataDeviceIds;
    if (devices.size() != 1 || input.dataType != FLOAT16 ||
        (weight.dataType != FLOAT16 && weight.dataType != FP8_E4M3_BLOCK_128) ||
        weight.dims.size() != 2 || !DenseOn(input, devices) || !DenseOn(weight, devices) ||
        input.dims.back() != weight.dims[1]) return false;
    const int width = weight.dims[1], channels = weight.dims[0];
    const auto rows = input.Count(0) / width;
    // The narrow gate pair benefits from one shared reduction. Use GEMM for the
    // bandwidth-heavy projections, without packing an extra copy of their weights.
    if (rows < 4 || rows > 64 || width < 1024 || channels < 1024) return false;
    const void *weightPtr = weight.cudaData;
    if (weight.dataType == FP8_E4M3_BLOCK_128) {
        if (rows < 9 || rows > 16) return false;
        weightPtr = FastllmCudaLookupDualFp16Weight(devices[0], weight.cudaData, channels, width);
        if (!weightPtr) return false;
    }
    CudaDeviceScope guard(devices);
    if (FastllmCudaRuntimeArch() < 75) return false;
    auto dims = input.dims;
    dims.back() = channels;
    if (!PrepareOutput(output, FLOAT16, dims, devices[0])) return false;
    if (PreferWideVerifyGemm(rows) &&
        HalfGemmFp32Accum(input.cudaData, weightPtr, output.cudaData, int(rows), width, channels))
        return true;
    return FastllmCudaHalfMatMulFloat16Fp32(input.cudaData, weightPtr, output.cudaData,
                                           int(rows), width, channels);
#endif
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// Keep the packed FP32-accumulating GEMM. Read its QKV submatrix at
// the packed stride so it never has to be copied to a second scratch buffer.
__global__ void GdnSplitConvKernel(const half *packed, FastllmHalfMultiLinearStreamSpec spec,
        const float4 *filter, const FastllmCudaGdnSeqConvItem *items, float *out, int stride) {
    const auto req = items[blockIdx.y];
    const int channels = spec.k[0];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= channels) {
        // Copy Z, beta and alpha as eight-half vectors alongside the convolution.
        const int vectors = (stride - channels) / 8;
        const int step = gridDim.x * blockDim.x - channels;
        for (int i = col - channels; i < req.seqLen * vectors; i += step) {
            const int row = req.startRow + i / vectors;
            int offset = (i % vectors) * 8;
            const uint4 v = *reinterpret_cast<const uint4 *>(packed + size_t(row) * stride + channels + offset);
            int j = 1;
            while (j < 3 && offset >= spec.k[j]) offset -= spec.k[j++];
            *reinterpret_cast<uint4 *>(spec.out[j] + size_t(row) * spec.k[j] + offset) = v;
        }
        return;
    }
    auto *history = reinterpret_cast<float4 *>(req.state) + col;
    const float4 w = filter[col], h = *history;
    float a = h.x, b = h.y, c = h.z, d = h.w;
    auto *capture = static_cast<half *>(req.captureOut);
#pragma unroll 4
    for (int t = 0; t < req.seqLen; ++t) {
        const int row = req.startRow + t;
        const half raw = packed[size_t(row) * stride + col];
        if (capture) capture[size_t(t) * channels + col] = raw;
        a = b; b = c; c = d; d = __half2float(raw);
        float v = fastllm::cuda_conv::Accumulate<half, false>(0.f, a, w.x);
        v = fastllm::cuda_conv::Accumulate<half, false>(v, b, w.y);
        v = fastllm::cuda_conv::Accumulate<half, false>(v, c, w.z);
        v = fastllm::cuda_conv::Accumulate<half, false>(v, d, w.w);
        // Use the same FP32 SiLU as the short SM120 verification kernel.
        out[size_t(row) * channels + col] = v / (1.f + expf(-v));
    }
    *history = make_float4(a, b, c, d);
}
#endif

bool FastllmCudaHalfMultiLinearFusedConv1DSeq(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count,
        const fastllm::Data &convWeight, const std::vector<FastllmCudaGdnSeqConvItem> &items,
        fastllm::Data &convOutput, const void *indirectSpec, int indirectCount) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if (fastllm::kernels::Enabled() ||
        FastllmCudaRuntimeArch() < 120 ||
        count != 4 || weights == nullptr || outputs == nullptr ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.cudaData == nullptr || input.dims.size() != 3 || input.dims[0] != 1 ||
        input.multiDeviceData) {
        return false;
    }
    const int rows = input.dims[1];
    const int columns = input.dims[2];
    const bool wide = indirectSpec && rows <= 256 && fastllm::qwen4::PreferWideVerifyGemm(rows);
    if (rows < 2 || (!wide && rows > 8) || columns < 1024 || (columns % 256) != 0 ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 31u) != 0u) {
        return false;
    }
    const int reqCount = indirectSpec ? indirectCount : int(items.size());
    if (reqCount < 1 || reqCount > (wide ? rows : FastllmGdnSeqConvSpecVal::MAX_REQS)) return false;
    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    auto checkDev = [&](const fastllm::Data *d) {
        if (!d || d->dataDevice != fastllm::DataDevice::CUDA || !d->cudaData || d->multiDeviceData) return false;
        const int dd = d->dataDeviceIds.empty() ? device : d->dataDeviceIds[0];
        return dd == device;
    };
    FastllmHalfMultiLinearStreamSpec spec{};
    spec.count = 4;
    spec.tileOff[0] = 0;
    for (int i = 0; i < 4; ++i) {
        const fastllm::Data *w = weights[i];
        if (!checkDev(w) || w->dataType != fastllm::DataType::FLOAT16 ||
            w->dims.size() != 2 || w->dims[1] != columns || w->dims[0] <= 0 ||
            (w->dims[0] % 16) != 0 ||
            (reinterpret_cast<uintptr_t>(w->cudaData) & 31u) != 0u) {
            return false;
        }
        spec.w[i] = reinterpret_cast<const half *>(w->cudaData);
        spec.k[i] = w->dims[0];
        spec.tileOff[i + 1] = spec.tileOff[i] + w->dims[0] / 16;
        if (i > 0) {
            fastllm::Data *o = outputs[i];
            std::vector<int> expDims = input.dims;
            expDims.back() = w->dims[0];
            if (!checkDev(o) || o->dataType != fastllm::DataType::FLOAT16 || o->dims != expDims) return false;
            spec.out[i] = reinterpret_cast<half *>(o->cudaData);
        } else {
            spec.out[0] = nullptr;
        }
    }
    const int channels = spec.k[0];
    std::vector<int> expConvDims = input.dims;
    expConvDims.back() = channels;
    if (!checkDev(&convWeight) || convWeight.dataType != fastllm::DataType::FLOAT32 ||
        convWeight.Count(0) != uint64_t(channels) * 4 ||
        (reinterpret_cast<uintptr_t>(convWeight.cudaData) & 15u) != 0u ||
        !checkDev(&convOutput) || convOutput.dataType != fastllm::DataType::FLOAT32 ||
        convOutput.dims != expConvDims) {
        return false;
    }
    if (wide) {
        constexpr int threads = 128;
        if (channels % threads != 0) return false;
        for (int j = 1; j < 4; ++j) {
            if (reinterpret_cast<uintptr_t>(spec.out[j]) & 15u) return false;
        }
        const int stride = spec.tileOff[4] * 16;
        half *w = GetPackedHalfWeights(device, columns, stride, weights, count);
        if (!w) return false;
        void *buffer = nullptr;
        if (FastllmCudaTryMalloc(&buffer, size_t(rows) * stride * sizeof(half)) !=
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        auto *packed = static_cast<half *>(buffer);
        const bool projected = HalfGemmFp32Accum(input.cudaData, w, packed, rows, columns, stride);
        if (projected) {
            const int auxBlocks = (stride - channels + threads - 1) / threads;
            const dim3 grid(channels / threads + auxBlocks, reqCount);
            GdnSplitConvKernel<<<grid, threads, 0, cudaStreamPerThread>>>(packed, spec,
                static_cast<const float4 *>(convWeight.cudaData),
                static_cast<const FastllmCudaGdnSeqConvItem *>(indirectSpec),
                static_cast<float *>(convOutput.cudaData), stride);
        }
        FastllmCudaFree(packed);
        return projected && cudaPeekAtLastError() == cudaSuccess;
    }
    FastllmGdnSeqConvSpecVal directSpec{};
    if (!indirectSpec) {
        directSpec.count = reqCount;
        for (int i = 0; i < reqCount; ++i) {
            const auto &it = items[i];
            if (!it.state || (reinterpret_cast<uintptr_t>(it.state) & 15u) != 0u ||
                it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > rows) {
                return false;
            }
            for (int j = 0; j < i; ++j) if (it.state == items[j].state) return false;
            directSpec.items[i] = it;
        }
    }
    auto launch = [&](auto convSpecArg) -> bool {
        using CArg = decltype(convSpecArg);
        if (!Qwen4HasKernelImage<FastllmGemmFp16MultiLinearDirectTcV8FusedConvSm120Kernel<4, false, CArg>, 120>()) return false;
#if CUDART_VERSION >= 12000
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(spec.tileOff[4]);
        cfg.blockDim = dim3(32);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16MultiLinearDirectTcV8FusedConvSm120Kernel<4, true, CArg>,
                reinterpret_cast<const half *>(input.cudaData), spec,
                static_cast<const float *>(convWeight.cudaData), convSpecArg,
                static_cast<float *>(convOutput.cudaData), rows, columns) == cudaSuccess) {
            return true;
        }
#endif
        FastllmGemmFp16MultiLinearDirectTcV8FusedConvSm120Kernel<4, false, CArg>
            <<<spec.tileOff[4], 32, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const half *>(input.cudaData), spec,
                static_cast<const float *>(convWeight.cudaData), convSpecArg,
                static_cast<float *>(convOutput.cudaData), rows, columns);
        return cudaGetLastError() == cudaSuccess;
    };
    if (indirectSpec) {
        return launch(FastllmGdnSeqConvSpecPtr{static_cast<const FastllmCudaGdnSeqConvItem *>(indirectSpec), reqCount});
    }
    return launch(directSpec);
#endif
}

// Batch-1 projection specialization for the two input widths used by Qwen3.5
// decode.  The legacy GEMV assigns one 256-thread CTA to every output row even
// though a 2048-wide row gives each thread only eight values (and a 256-wide
// row leaves seven warps idle).  Here one warp owns a row and a CTA computes
// eight adjacent rows.  For INPUT_SIZE=2048 every lane explicitly reproduces
// eight legacy lanes before continuing the same binary reduction tree with
// warp shuffles, so the final FP16 result keeps the legacy accumulation order.
template <int INPUT_SIZE, int WARPS_PER_BLOCK = 8>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmGemvFp16Fp16WarpRowsKernel(
        const half *A, const half *B, half *C, const half *bias,
        int k, bool addTo) {
    static_assert(INPUT_SIZE == 256 || INPUT_SIZE == 2048,
                  "warp-row GEMV only supports tuned decode input widths");
    constexpr int WARP_SIZE = 32;
    constexpr int VALUES_PER_LOAD = 8;
    constexpr int LEGACY_LANES_PER_WARP =
        INPUT_SIZE / (WARP_SIZE * VALUES_PER_LOAD);

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= k) {
        return;
    }

    const half *baseB = B + (size_t)row * INPUT_SIZE;
    float values[LEGACY_LANES_PER_WARP];
    float diffs[LEGACY_LANES_PER_WARP];

#pragma unroll
    for (int virtualLane = 0; virtualLane < LEGACY_LANES_PER_WARP;
         virtualLane++) {
        int i = (lane + virtualLane * WARP_SIZE) * VALUES_PER_LOAD;
        union_half8 regA;
        union_half8 regB;
        regA.in = *reinterpret_cast<const uint4 *>(A + i);
        regB.in = *reinterpret_cast<const uint4 *>(baseB + i);
        float sum = 0.0f;
        sum += __low2float(regA.out2[0]) * __low2float(regB.out2[0]);
        sum += __high2float(regA.out2[0]) * __high2float(regB.out2[0]);
        sum += __low2float(regA.out2[1]) * __low2float(regB.out2[1]);
        sum += __high2float(regA.out2[1]) * __high2float(regB.out2[1]);
        sum += __low2float(regA.out2[2]) * __low2float(regB.out2[2]);
        sum += __high2float(regA.out2[2]) * __high2float(regB.out2[2]);
        sum += __low2float(regA.out2[3]) * __low2float(regB.out2[3]);
        sum += __high2float(regA.out2[3]) * __high2float(regB.out2[3]);
        values[virtualLane] = sum;
        diffs[virtualLane] = 0.0f;
    }

    // Reproduce the legacy 256 -> 128 -> 64 -> 32 lane stages locally.
#pragma unroll
    for (int stride = LEGACY_LANES_PER_WARP / 2; stride > 0; stride >>= 1) {
#pragma unroll
        for (int virtualLane = 0; virtualLane < stride; virtualLane++) {
            float other =
                values[virtualLane + stride] - diffs[virtualLane];
            float sum = values[virtualLane] + other;
            diffs[virtualLane] =
                (sum - values[virtualLane]) - other;
            values[virtualLane] = sum;
        }
    }

    float value = values[0];
    float diff = diffs[0];
    unsigned int mask = __activemask();
#pragma unroll
    for (int stride = WARP_SIZE / 2; stride > 0; stride >>= 1) {
        float rhs = __shfl_down_sync(mask, value, stride);
        if (lane < stride) {
            float other = rhs - diff;
            float sum = value + other;
            diff = (sum - value) - other;
            value = sum;
        }
    }

    if (lane == 0) {
        if (bias != nullptr) {
            value += (float)__ldg(bias + row);
        }
        C[row] = addTo ? (half)(value + (float)C[row]) : (half)value;
    }
}

// Qwen3.5 single-row router specialization (1x2048 @ 256x2048). One 64-thread
// CTA computes one expert logit. Each thread reproduces four lanes of the
// legacy 256-thread kernel, including its compensated reduction order, then
// replaces only the final five block barriers with the equivalent warp tree.
// Small batched decode uses FastllmGemvFp16Fp16Kernel2MultiRow above so it can
// preserve the legacy multi-row accumulation order.
template <bool WITH_SHARED_GATE>
__global__ __launch_bounds__(64) void FastllmGemvFp16Fp16Router2048x256Kernel(
        const half *A, const half *B, half *C, const half *bias, bool addTo,
        const half *sharedGateB = nullptr, half *sharedGateC = nullptr,
        bool sigmoidSharedGate = false) {
    constexpr int THREADS = 64;
    constexpr int HIDDEN = 2048;
    int tid = threadIdx.x;
    const bool isSharedGate = WITH_SHARED_GATE && blockIdx.x == 256;
    int row = isSharedGate ? 0 : blockIdx.x;
    const half *baseB = isSharedGate
        ? sharedGateB
        : B + (size_t)row * HIDDEN;

    int offset0 = tid * 8;
    int offset1 = (tid + THREADS) * 8;
    int offset2 = (tid + THREADS * 2) * 8;
    int offset3 = (tid + THREADS * 3) * 8;
    union_half8 a0, a1, a2, a3, b0, b1, b2, b3;
    a0.in = *reinterpret_cast<const uint4 *>(A + offset0);
    b0.in = *reinterpret_cast<const uint4 *>(baseB + offset0);
    a1.in = *reinterpret_cast<const uint4 *>(A + offset1);
    b1.in = *reinterpret_cast<const uint4 *>(baseB + offset1);
    a2.in = *reinterpret_cast<const uint4 *>(A + offset2);
    b2.in = *reinterpret_cast<const uint4 *>(baseB + offset2);
    a3.in = *reinterpret_cast<const uint4 *>(A + offset3);
    b3.in = *reinterpret_cast<const uint4 *>(baseB + offset3);

    float part0 = 0.0f;
    float part1 = 0.0f;
    float part2 = 0.0f;
    float part3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        part0 += (float)a0.out[i] * (float)b0.out[i];
        part1 += (float)a1.out[i] * (float)b1.out[i];
        part2 += (float)a2.out[i] * (float)b2.out[i];
        part3 += (float)a3.out[i] * (float)b3.out[i];
    }

    // Emulate legacy strides 128 and 64 before reducing the 64 live values.
    float diff = 0.0f;
    float other = part2 - diff;
    float value0 = part0 + other;
    diff = (value0 - part0) - other;
    float diff1 = 0.0f;
    other = part3 - diff1;
    float value1 = part1 + other;
    other = value1 - diff;
    float value = value0 + other;
    diff = (value - value0) - other;

    __shared__ float sdata[THREADS];
    sdata[tid] = value;
    __syncthreads();

    if (tid < 32) {
        other = sdata[tid + 32] - diff;
        float sumTmp = value + other;
        diff = (sumTmp - value) - other;
        value = sumTmp;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float laneOther = __shfl_down_sync(0xffffffffu, value, offset);
            if (tid < offset) {
                other = laneOther - diff;
                sumTmp = value + other;
                diff = (sumTmp - value) - other;
                value = sumTmp;
            }
        }
        if (tid == 0) {
            if (!isSharedGate && bias != nullptr) {
                value += (float)__ldg(bias + row);
            }
            half *output = isSharedGate ? sharedGateC : C + row;
            half outputValue = (!isSharedGate && addTo)
                ? (half)(value + (float)*output)
                : (half)value;
            if (isSharedGate && sigmoidSharedGate) {
#ifdef CUDA_NO_TENSOR_CORE
                outputValue = __float2half(
                    1.0f / (1.0f + expf(-__half2float(outputValue))));
#else
                outputValue = __hdiv(
                    1.0, __hadd(__float2half(1.0), hexp(-outputValue)));
#endif
            }
            *output = outputValue;
        }
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow(half *A, half *B, half *C, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    union_half8 regA;
    union_half8 regB;

    int p = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) {
        sdata[x][tid] = 0;
    }

    const half *baseB = B + p * m;
    if (m % 8 == 0) {
#pragma unroll
        for (int i = tid * 8; i < m; i += THREAD_PER_BLOCK * 8) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint4 *>(A + x * m + i);
                regB.in = *reinterpret_cast<const uint4 *>(baseB + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __low2float(regA.out2[0]) * __low2float(regB.out2[0]);
                if (i + 1 < m)
                    sum += __high2float(regA.out2[0]) * __high2float(regB.out2[0]);
                if (i + 2 < m)
                    sum += __low2float(regA.out2[1]) * __low2float(regB.out2[1]);
                if (i + 3 < m)
                    sum += __high2float(regA.out2[1]) * __high2float(regB.out2[1]);
                if (i + 4 < m)
                    sum += __low2float(regA.out2[2]) * __low2float(regB.out2[2]);
                if (i + 5 < m)
                    sum += __high2float(regA.out2[2]) * __high2float(regB.out2[2]);
                if (i + 6 < m)
                    sum += __low2float(regA.out2[3]) * __low2float(regB.out2[3]);
                if (i + 7 < m)
                    sum += __high2float(regA.out2[3]) * __high2float(regB.out2[3]);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += (float)A[i + x * m] * (float)baseB[i];
            }
        }
    }
    __syncthreads();

    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        diff[x] = 0.0f;
    }
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
#ifdef CUDA_NO_TENSOR_CORE
            C[p + k * x] = __float2half(__half2float(C[p + k * x]) + __half2float(__float2half_rn(sdata[x][0])));
#else
            C[p + k * x] = __hadd(C[p + k * x], __float2half_rn(sdata[x][0]));
#endif
        }
    }
    __syncthreads();
}

template <int THREAD_PER_BLOCK, int PART, int FIXED_INPUT_SIZE = 0,
          bool EXTRA_GATE = false, bool GATED = false, bool ROW_TILES = false>
__global__ void FastllmGemvFp32Fp16Kernel2MultiRow(
        float *A, half *B, float *C, float *bias, int m, int k,
        const half *gateWeight = nullptr, float *gateOutput = nullptr,
        const float *outputGate = nullptr) {
    if constexpr (ROW_TILES) {
        A += size_t(blockIdx.y) * PART * m;
        C += size_t(blockIdx.y) * PART * k;
    }
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    const half zero = __float2half_rn(0.0);
    float4 regA;
    union_half4 regB;

    // 1. 计算
    int st = blockIdx.x;
    int p = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;
        
    const int inputSize = FIXED_INPUT_SIZE > 0 ? FIXED_INPUT_SIZE : m;
    const half *baseB = EXTRA_GATE && p == k
        ? gateWeight : B + (size_t)p * inputSize;
    if (FIXED_INPUT_SIZE > 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < FIXED_INPUT_SIZE;
             i += THREAD_PER_BLOCK * 4) {
            regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA = FETCH_FLOAT4(A[i + x * FIXED_INPUT_SIZE]);
                float sum = 0.0f;
                sum += regA.x * __low2float(regB.out2[0]);
                sum += regA.y * __high2float(regB.out2[0]);
                sum += regA.z * __low2float(regB.out2[1]);
                sum += regA.w * __high2float(regB.out2[1]);
                sdata[x][tid] += sum;
            }
        }
    } else if (m % 4 == 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA = FETCH_FLOAT4(A[i + x * m]);
                regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
                float sum = 0.0f;
                if (i < m)
                    sum += regA.x * __low2float(regB.out2[0]);
                if (i + 1 < m)
                    sum += regA.y * __high2float(regB.out2[0]);
                if (i + 2 < m)
                    sum += regA.z * __low2float(regB.out2[1]);
                if (i + 3 < m)
                    sum += regA.w * __high2float(regB.out2[1]);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += A[i + x * m] * (float)baseB[i];
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        diff[x] = 0.0f;
    }
    // Keep the legacy compensated tree through stride 32. The remaining
    // five stages involve only the first warp, so shuffles reproduce the
    // same pairwise additions without paying for five block-wide barriers.
    for (unsigned int s = THREAD_PER_BLOCK / 2; s >= 32; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        float values[PART];
#pragma unroll
        for (int x = 0; x < PART; x++) {
            values[x] = sdata[x][tid];
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float rhs = __shfl_down_sync(
                    0xffffffffu, values[x], s);
                if (tid < (unsigned int)s) {
                    float other = rhs - diff[x];
                    float sumTmp = values[x] + other;
                    diff[x] = (sumTmp - values[x]) - other;
                    values[x] = sumTmp;
                }
            }
        }
        if (tid == 0) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][0] = values[x];
            }
        }
    }

    if (tid == 0) {
        if (EXTRA_GATE && p == k) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                const float projected = __fadd_rn(sdata[x][0], 0.0f);
                gateOutput[x] = 1.0 / (1.0 + expf(-projected));
            }
        } else if (GATED) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                const float projected = __fadd_rn(sdata[x][0],
                    bias == nullptr ? 0.0f : __ldg(bias + p));
                C[p + (size_t)k * x] = projected * outputGate[x];
            }
        } else if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[p + k * x] = sdata[x][0];
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[p + k * x] = sdata[x][0] + __ldg(bias + p);
        }
    }
}

// Preserve the compensated 256-thread reduction in eight virtual groups per warp.
// Four independent output rows share each CTA.
template<bool EXTRA_GATE = false, bool GATED = false>
__global__ __launch_bounds__(128)
void FastllmGemvFp32Fp16M2560WarpRowsKernel(const float *A, const half *B, float *C, const float *bias,
              int k, const half *gateWeight = nullptr,
              float *gateOutput = nullptr, const float *outputGate = nullptr) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= k + (EXTRA_GATE ? 1 : 0)) return;
    const half *weight = EXTRA_GATE && row == k ? gateWeight : B + size_t(row) * 2560;
    float values[8] = {}, difference[8] = {};
#pragma unroll
    for (int v = 0; v < 8; ++v) {
#pragma unroll
        for (int base = 0; base < 2560; base += 1024) {
            const int i = base + (lane + 32 * v) * 4;
            if (i < 2560) {
                union_half4 w;
                w.in = *reinterpret_cast<const uint2 *>(weight + i);
                const float4 a = *reinterpret_cast<const float4 *>(A + i);
                float sum = 0.0f;
                sum += a.x * __low2float(w.out2[0]);
                sum += a.y * __high2float(w.out2[0]);
                sum += a.z * __low2float(w.out2[1]);
                sum += a.w * __high2float(w.out2[1]);
                values[v] += sum;
            }
        }
    }
#pragma unroll
    for (int stride = 4; stride > 0; stride >>= 1) {
#pragma unroll
        for (int v = 0; v < stride; ++v) {
            const float other = values[v + stride] - difference[v];
            const float sum = values[v] + other;
            difference[v] = (sum - values[v]) - other;
            values[v] = sum;
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float rhs = __shfl_down_sync(0xffffffffu, values[0], stride);
        if (lane < stride) {
            const float other = rhs - difference[0];
            const float sum = values[0] + other;
            difference[0] = (sum - values[0]) - other;
            values[0] = sum;
        }
    }
    if (lane == 0) {
        if (EXTRA_GATE && row == k) {
            const float projected = __fadd_rn(values[0], 0.0f);
            gateOutput[0] = 1.0 / (1.0 + expf(-projected));
        } else if (GATED) {
            const float projected = __fadd_rn(values[0], bias ? __ldg(bias + row) : 0.0f);
            C[row] = projected * outputGate[0];
        } else {
            C[row] = bias ? values[0] + __ldg(bias + row) : values[0];
        }
    }
}

// The two Qwen4 hyper-connection projections consume the same activation and
// are immediately followed by independent elementwise transforms.  Combining
// their output-row grids removes three launches without changing the GEMV
// lane mapping or compensated reduction tree used by the regular FP32xFP16
// path.  This kernel uses only portable CUDA primitives; unsupported batch
// sizes retain the regular two-Linear executor path below.
template <int THREAD_PER_BLOCK, int PART, int FIXED_INPUT_SIZE = 0, bool TILED = false>
__global__ void FastllmGemvFp32Fp16HyperProjectKernel(
        const float *A, const half *downWeight, const half *injectionWeight,
        float *activated, float *injection,
        const float *downBias, const float *injectionBias,
        int m, int downRows, int injectionRows, int groups, int rows = PART) {
    const int first = TILED ? blockIdx.y * PART : 0;
    A += (size_t)first*m;
    activated += (size_t)first*downRows;
    injection += (size_t)first*injectionRows;
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    const unsigned int tid = threadIdx.x;
    const int combinedRow = blockIdx.x;
    const bool isInjection = combinedRow >= downRows;
    const int row = isInjection ? combinedRow - downRows : combinedRow;
    if (row >= (isInjection ? injectionRows : downRows)) {
        return;
    }

#pragma unroll
    for (int x = 0; x < PART; ++x) {
        sdata[x][tid] = 0.0f;
    }
    const int inputSize = FIXED_INPUT_SIZE > 0 ? FIXED_INPUT_SIZE : m;
    const half *baseWeight = isInjection
        ? injectionWeight + (size_t)row * inputSize
        : downWeight + (size_t)row * inputSize;
    if (FIXED_INPUT_SIZE > 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < FIXED_INPUT_SIZE;
             i += THREAD_PER_BLOCK * 4) {
            union_half4 packedWeight;
            packedWeight.in =
                *reinterpret_cast<const uint2 *>(baseWeight + i);
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                const float4 packedInput = first+x<rows ?
                    *reinterpret_cast<const float4 *>(A+x*FIXED_INPUT_SIZE+i) : make_float4(0,0,0,0);
                float sum = 0.0f;
                sum += packedInput.x * __low2float(packedWeight.out2[0]);
                sum += packedInput.y * __high2float(packedWeight.out2[0]);
                sum += packedInput.z * __low2float(packedWeight.out2[1]);
                sum += packedInput.w * __high2float(packedWeight.out2[1]);
                sdata[x][tid] += sum;
            }
        }
    } else if ((m & 3) == 0) {
        for (int i = tid * 4; i + 3 < m;
             i += THREAD_PER_BLOCK * 4) {
            union_half4 packedWeight;
            packedWeight.in =
                *reinterpret_cast<const uint2 *>(baseWeight + i);
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                const float4 packedInput = first+x<rows ?
                    *reinterpret_cast<const float4 *>(A+x*m+i) : make_float4(0,0,0,0);
                float sum = 0.0f;
                sum += packedInput.x * __low2float(packedWeight.out2[0]);
                sum += packedInput.y * __high2float(packedWeight.out2[0]);
                sum += packedInput.z * __low2float(packedWeight.out2[1]);
                sum += packedInput.w * __high2float(packedWeight.out2[1]);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                sdata[x][tid] += (first+x<rows ? A[i+x*m] : 0.0f) * (float)baseWeight[i];
            }
        }
    }
    __syncthreads();

    float difference[PART];
#pragma unroll
    for (int x = 0; x < PART; ++x) {
        difference[x] = 0.0f;
    }
    for (unsigned int stride = THREAD_PER_BLOCK / 2;
         stride >= 32; stride >>= 1) {
        if (tid < stride) {
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                const float other =
                    sdata[x][tid + stride] - difference[x];
                const float sum = sdata[x][tid] + other;
                difference[x] = (sum - sdata[x][tid]) - other;
                sdata[x][tid] = sum;
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        float values[PART];
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            values[x] = sdata[x][tid];
        }
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                const float rhs = __shfl_down_sync(
                    0xffffffffu, values[x], stride);
                if (tid < (unsigned int)stride) {
                    const float other = rhs - difference[x];
                    const float sum = values[x] + other;
                    difference[x] = (sum - values[x]) - other;
                    values[x] = sum;
                }
            }
        }
        if (tid == 0) {
            const float bias = isInjection
                ? (injectionBias ? __ldg(injectionBias + row) : 0.0f)
                : (downBias ? __ldg(downBias + row) : 0.0f);
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                if (first+x>=rows) continue;
                // __fadd_rn retains the materialized Linear output's rounding
                // boundary before applying either activation.
                const float projected = __fadd_rn(values[x], bias);
                if (isInjection) {
                    const float scaled = projected / groups;
                    const float gate = 1.0 / (1.0 + expf(-scaled));
                    injection[row + (size_t)injectionRows * x] =
                        gate * 2.0f;
                } else {
                    const float scale = 1.0f / groups;
                    const float scaled = __fmul_rn(projected, scale);
                    activated[row + (size_t)downRows * x] =
                        scaled / (1.0 + expf(-scaled));
                }
            }
        }
    }
}

// The Qwen hyper-connection up projection is a particularly skinny
// FP32xFP16 GEMV (M=320) for one to seven input rows. The generic kernel
// assigns one 256-thread CTA to every output even though only 80 legacy lanes
// load data. One warp below reproduces those 80 lanes locally, including the
// compensated 64->32 and final warp reduction order, and a CTA handles eight
// adjacent outputs. This is a shape specialization only; all other devices
// and shapes retain the generic path.
template <int PART, int WARPS_PER_BLOCK = 8, bool GATED = false>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmGemvFp32Fp16M320MultiRowWarpRowsKernel(
        const float *A, const half *B, float *C, const float *bias, int k,
        const float *gate = nullptr) {
    constexpr int INPUT_SIZE = 320;
    constexpr int VALUES_PER_LOAD = 4;
    constexpr int VIRTUAL_LANES = 3;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= k) {
        return;
    }

    const half *baseB = B + (size_t)row * INPUT_SIZE;
    float values[PART][VIRTUAL_LANES];
#pragma unroll
    for (int virtualLane = 0; virtualLane < VIRTUAL_LANES;
         ++virtualLane) {
        const int i =
            (lane + virtualLane * 32) * VALUES_PER_LOAD;
        if (i + VALUES_PER_LOAD <= INPUT_SIZE) {
            union_half4 regB;
            regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                float4 regA = *reinterpret_cast<const float4 *>(
                    A + x * INPUT_SIZE + i);
                float sum = 0.0f;
                sum += regA.x * __low2float(regB.out2[0]);
                sum += regA.y * __high2float(regB.out2[0]);
                sum += regA.z * __low2float(regB.out2[1]);
                sum += regA.w * __high2float(regB.out2[1]);
                values[x][virtualLane] = sum;
            }
        } else {
#pragma unroll
            for (int x = 0; x < PART; ++x) {
                values[x][virtualLane] = 0.0f;
            }
        }
    }

    float reduced[PART];
    float differences[PART];
#pragma unroll
    for (int x = 0; x < PART; ++x) {
        reduced[x] = values[x][0];
        differences[x] = 0.0f;
        // Legacy stride 128 is an all-zero addition for M=320. These are
        // exactly its stride-64 and stride-32 pairs for lanes 0..31.
        float other = values[x][2] - differences[x];
        float sum = reduced[x] + other;
        differences[x] = (sum - reduced[x]) - other;
        reduced[x] = sum;
        other = values[x][1] - differences[x];
        sum = reduced[x] + other;
        differences[x] = (sum - reduced[x]) - other;
        reduced[x] = sum;
    }

    const unsigned int mask = __activemask();
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            float rhs = __shfl_down_sync(mask, reduced[x], stride);
            if (lane < stride) {
                float other = rhs - differences[x];
                float sum = reduced[x] + other;
                differences[x] = (sum - reduced[x]) - other;
                reduced[x] = sum;
            }
        }
    }

    if (lane == 0) {
        const float biasValue =
            bias == nullptr ? 0.0f : __ldg(bias + row);
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            const float projected = __fadd_rn(reduced[x], biasValue);
            C[row + (size_t)k * x] = GATED ? projected * gate[x] : projected;
        }
    }
}

// The 512- and 640-wide projections have four or five active warp-sized
// groups in the reference GEMV. Each warp below handles one output.
template <int INPUT_SIZE, int PART, int WARPS_PER_BLOCK = 8, bool GATED = false>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void FastllmGemvFp32Fp16WarpRowsKernel(
        const float *A, const half *B, float *C, const float *bias, int k,
        const float *gate = nullptr) {
    static_assert(INPUT_SIZE == 512 || INPUT_SIZE == 640);
    constexpr int VALUES_PER_LOAD = 4;
    constexpr int VIRTUAL_LANES = INPUT_SIZE / (32 * VALUES_PER_LOAD);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= k) {
        return;
    }

    const half *baseB = B + (size_t)row * INPUT_SIZE;
    float values[PART][VIRTUAL_LANES];
#pragma unroll
    for (int virtualLane = 0; virtualLane < VIRTUAL_LANES;
         ++virtualLane) {
        const int i =
            (lane + virtualLane * 32) * VALUES_PER_LOAD;
        union_half4 regB;
        regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            float4 regA = *reinterpret_cast<const float4 *>(
                A + x * INPUT_SIZE + i);
            float sum = 0.0f;
            sum += regA.x * __low2float(regB.out2[0]);
            sum += regA.y * __high2float(regB.out2[0]);
            sum += regA.z * __low2float(regB.out2[1]);
            sum += regA.w * __high2float(regB.out2[1]);
            values[x][virtualLane] = sum;
        }
    }

    float reduced[PART];
    float differences[PART];
#pragma unroll
    for (int x = 0; x < PART; ++x) {
        // Stride 128: legacy lane 0 adds lane 128. Lanes 32..127
        // add zeros, so their values remain v1/v2/v3.
        reduced[x] = values[x][0];
        differences[x] = 0.0f;
        if constexpr (VIRTUAL_LANES == 5) {
            const float other = values[x][4] - differences[x];
            const float sum = reduced[x] + other;
            differences[x] = (sum - reduced[x]) - other;
            reduced[x] = sum;
        }

        // Stride 64 updates both halves that will meet at stride 32.
        float other = values[x][2] - differences[x];
        float sum = reduced[x] + other;
        differences[x] = (sum - reduced[x]) - other;
        reduced[x] = sum;

        float upperDifference = 0.0f;
        other = values[x][3] - upperDifference;
        float upper = values[x][1] + other;
        upperDifference = (upper - values[x][1]) - other;

        // Stride 32 consumes the upper value, not its compensation state.
        other = upper - differences[x];
        sum = reduced[x] + other;
        differences[x] = (sum - reduced[x]) - other;
        reduced[x] = sum;
    }

    const unsigned int mask = __activemask();
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            float rhs = __shfl_down_sync(mask, reduced[x], stride);
            if (lane < stride) {
                float other = rhs - differences[x];
                float sum = reduced[x] + other;
                differences[x] = (sum - reduced[x]) - other;
                reduced[x] = sum;
            }
        }
    }

    if (lane == 0) {
        const float biasValue =
            bias == nullptr ? 0.0f : __ldg(bias + row);
#pragma unroll
        for (int x = 0; x < PART; ++x) {
            const float projected = __fadd_rn(reduced[x], biasValue);
            if (GATED) {
                // Preserve the separate FP32 Linear and SigmoidMulTo rounding.
                C[row + (size_t)k * x] = projected * gate[x];
            } else {
                C[row + (size_t)k * x] = projected;
            }
        }
    }
}

static void FastllmCudaFP16EnsureBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr || weight.extraCudaData.size() == 0) {
        if (bias.dims.size() == 0 && FastllmCudaGraphIsCapturingFast()) {
            return;
        }
        cudaError_t state = cudaSuccess;
        float *cudaBiasData;
        state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData.push_back((void*)cudaBiasData);
    }
}

static void FastllmCudaFP16EnsureBiasHalfOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr ||
        (weight.extraCudaHalfData.size() == 0 && bias.dims.size() > 0)) {
        half *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *) bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData.push_back((void *) cudaBiasData);
    }
}

// General single-row vectorized FP32xFP16 GEMV using 128-bit weight loads and
// sub-warp shuffle reduction (no shared memory or block barriers). Supports any
// m % 8 == 0 and arbitrary k with optional bias and scalar output gate.
template <int BLOCK_THREADS, int SUBWARP, bool GATED = false>
__global__ __launch_bounds__(BLOCK_THREADS)
void FastllmGemvFp32Fp16SubwarpKernel(
        const float * __restrict__ A, const half * __restrict__ B,
        float * __restrict__ C, const float * __restrict__ bias,
        int m, int k, const float * __restrict__ outputGate = nullptr) {
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUBWARP;
    const int lane = threadIdx.x & (SUBWARP - 1);
    const int rowInBlock = threadIdx.x / SUBWARP;
    const int row = blockIdx.x * ROWS_PER_BLOCK + rowInBlock;
    const unsigned mask = __ballot_sync(0xffffffffu, row < k);
    if (row >= k) return;

    const half * __restrict__ w = B + (size_t)row * m;
    float sum = 0.0f;
    for (int i = lane * 8; i < m; i += SUBWARP * 8) {
        const float4 a0 = *reinterpret_cast<const float4 *>(A + i);
        const float4 a1 = *reinterpret_cast<const float4 *>(A + i + 4);
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w + i));
        sum = FastllmAccumulateFp32Half8(sum, a0, a1, raw);
    }
#pragma unroll
    for (int s = SUBWARP / 2; s > 0; s >>= 1) {
        sum += __shfl_down_sync(mask, sum, s, SUBWARP);
    }
    if (lane == 0) {
        const float biasValue = bias == nullptr ? 0.0f : __ldg(bias + row);
        const float projected = sum + biasValue;
        C[row] = GATED ? projected * outputGate[0] : projected;
    }
}

// Share skinny/fixed-width projections across all small GEMV batches.
template <int PART, bool GATED = false>
static void LaunchFastllmGemmFp32Fp16SmallRows(
        float *input, half *weight, float *output, float *bias, int m, int k, const float *gate = nullptr) {
#if !defined(USE_ROCM)
    if (PART >= 2 && PART <= 8 && FastllmCudaRuntimeArch() == 120 &&
        m >= 256 && (m % 256) == 0 && k >= 128 &&
        ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0) {
        if constexpr (PART <= 4) {
            if (k >= 1536) {
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<PART, 1, 4, false, GATED>
                    <<<(k + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                        input, weight, output, bias, m, k, nullptr, nullptr, gate);
            } else {
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<PART, 2, 1, false, GATED>
                    <<<(k + 1) / 2, 32, 0, cudaStreamPerThread>>>(
                        input, weight, output, bias, m, k, nullptr, nullptr, gate);
            }
        } else {
            FastllmGemvFp32Fp16WarpStreamSm120Kernel<PART, 2, 2, false, GATED>
                <<<(k + 3) / 4, 64, 0, cudaStreamPerThread>>>(
                    input, weight, output, bias, m, k, nullptr, nullptr, gate);
        }
        return;
    }
#endif
    if (m == 320) {
        FastllmGemvFp32Fp16M320MultiRowWarpRowsKernel<PART, 8, GATED>
            <<<(k + 7) / 8, 256>>>(input, weight, output, bias, k, gate);
    } else if (m == 640) {
        FastllmGemvFp32Fp16WarpRowsKernel<640, PART, 8, GATED>
            <<<(k + 7) / 8, 256>>>(input, weight, output, bias, k, gate);
#ifndef USE_ROCM
    } else if (GATED && PART > 1 && PART <= 4 && m == 512 && FastllmCudaRuntimeArch() == 75) {
        FastllmGemvFp32Fp16WarpRowsKernel<512, PART, 8, GATED>
            <<<(k + 7) / 8, 256>>>(input, weight, output, bias, k, gate);
#endif
    } else if (PART == 1 && m == 2560 && k >= 1024 && k <= 2560) {
        FastllmGemvFp32Fp16M2560WarpRowsKernel<false, GATED>
            <<<(k + 3) / 4, 128>>>(input, weight, output, bias, k, nullptr, nullptr, gate);
    } else if (m == 2560 && k <= 2560) {
        FastllmGemvFp32Fp16Kernel2MultiRow<256, PART, 2560, false, GATED>
            <<<k, 256>>>(input, weight, output, bias, m, k, nullptr, nullptr, gate);
    } else if (PART == 1 && m <= 512 && (m & 7) == 0 && k >= 128 &&
               ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0) {
        constexpr int BLOCK_T = 128;
        constexpr int SUBWARP = 8;
        constexpr int RPB = BLOCK_T / SUBWARP;
        FastllmGemvFp32Fp16SubwarpKernel<BLOCK_T, SUBWARP, GATED>
            <<<(k + RPB - 1) / RPB, BLOCK_T>>>(input, weight, output, bias, m, k, gate);
    } else if (PART == 1 && m == 2048 && k >= 128 && k <= 4096 &&
               ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0) {
        constexpr int BLOCK_T = 128;
        constexpr int SUBWARP = 32;
        constexpr int RPB = BLOCK_T / SUBWARP;
        FastllmGemvFp32Fp16SubwarpKernel<BLOCK_T, SUBWARP, GATED>
            <<<(k + RPB - 1) / RPB, BLOCK_T>>>(input, weight, output, bias, m, k, gate);
    } else if (PART == 1 && m <= 512 && m % 4 == 0) {
        FastllmGemvFp32Fp16Kernel2MultiRow<128, 1, 0, false, GATED>
            <<<k, 128>>>(input, weight, output, bias, m, k, nullptr, nullptr, gate);
    } else {
        FastllmGemvFp32Fp16Kernel2MultiRow<256, PART, 0, false, GATED>
            <<<k, 256>>>(input, weight, output, bias, m, k, nullptr, nullptr, gate);
    }
}

// A tile reuses each FP16 weight across independent FP32 rows. Keep the
// single-row FP32 reduction tree (including its compensation) for each dot.
bool FastllmCudaFp32Fp16IndependentRows(const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &output) {
    using namespace fastllm;
    if (input.dims.empty() || weight.dims.size() != 2 || input.dims.back() != weight.dims[1] ||
        input.dataType != FLOAT32 || weight.dataType != FLOAT16 || output.dataType != FLOAT32 ||
        input.dataDevice != CUDA || weight.dataDevice != CUDA || output.dataDevice != CUDA ||
        !input.cudaData || !weight.cudaData || !output.cudaData) return false;
    const int m = weight.dims[1], k = weight.dims[0];
    if (m <= 512 || m == 640 || k <= 0 || input.Count(0)/m > INT_MAX) return false;
    const int rows = input.Count(0) / m;
    if (rows < 1 || output.Count(0) != size_t(rows)*k) return false;
#if !defined(USE_ROCM)
    if (rows >= 2 && rows <= 8 && FastllmCudaRuntimeArch() == 120 && (m % 256) == 0 &&
        ((uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) & 15) == 0) {
        auto launchLm = [&](auto pTag) -> bool {
            constexpr int P = decltype(pTag)::value;
            FastllmGemvFp32Fp16WarpStreamSm120Kernel<P, 1, 4, false, false>
                <<<(k + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const half *>(weight.cudaData),
                    static_cast<float *>(output.cudaData), nullptr, m, k);
            return cudaGetLastError() == cudaSuccess;
        };
        switch (rows) {
            case 1: return launchLm(std::integral_constant<int, 1>{});
            case 2: return launchLm(std::integral_constant<int, 2>{});
            case 3: return launchLm(std::integral_constant<int, 3>{});
            case 4: return launchLm(std::integral_constant<int, 4>{});
            case 5: return launchLm(std::integral_constant<int, 5>{});
            case 6: return launchLm(std::integral_constant<int, 6>{});
            case 7: return launchLm(std::integral_constant<int, 7>{});
            case 8: return launchLm(std::integral_constant<int, 8>{});
        }
    }
#endif
    for (int first = 0; first < rows;) {
        const int tileRows = rows-first >= 4 ? 4 : 1;
        const int blocks = std::min((rows-first) / tileRows, 65535);
        auto launch = [&](auto tile) {
            constexpr int part = decltype(tile)::value;
            FastllmGemvFp32Fp16Kernel2MultiRow<256,part,0,false,false,true>
                <<<dim3(k,blocks),256,0,cudaStreamPerThread>>>(
                    static_cast<float*>(input.cudaData)+size_t(first)*m, static_cast<half*>(weight.cudaData),
                    static_cast<float*>(output.cudaData)+size_t(first)*k,nullptr,m,k);
        };
        if (tileRows == 4) launch(std::integral_constant<int,4>{});
        else launch(std::integral_constant<int,1>{});
        if (cudaGetLastError() != cudaSuccess) return false;
        first += blocks*tileRows;
    }
    return true;
}

#ifndef USE_ROCM
namespace {
template <int ROWS>
__global__ void FastllmSm75GemvFp32Fp16WarpWideKernel(
        const float * __restrict__ A, const half * __restrict__ B,
        float * __restrict__ C, const float * __restrict__ bias,
        int m, int k) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= k) return;
    const int lane = threadIdx.x & 31;
    const half *wRow = B + size_t(row) * m;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (int c = lane * 8; c < m; c += 256) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(wRow + c);
        const half2 *wh = reinterpret_cast<const half2 *>(&wv);
        const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                     w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a0 = *reinterpret_cast<const float4 *>(A + size_t(r) * m + c);
            const float4 a1 = *reinterpret_cast<const float4 *>(A + size_t(r) * m + c + 4);
            acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
            acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
        }
    }
    const float bVal = bias ? bias[row] : 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
        if (lane == 0) C[size_t(r) * k + row] = acc[r] + bVal;
    }
}
} // namespace
#endif

void LaunchFastllmGemmFp32Fp16(float *input, half *weight, float *output, float *bias, int n, int m, int k) {
#ifndef USE_ROCM
    if (n >= 1 && n <= 4 && k >= 8192 && (m % 256) == 0 && FastllmCudaRuntimeArch() == 75 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0) {
        const int blocks = (k + 3) / 4;
        switch (n) {
            case 1: FastllmSm75GemvFp32Fp16WarpWideKernel<1><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k); return;
            case 2: FastllmSm75GemvFp32Fp16WarpWideKernel<2><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k); return;
            case 3: FastllmSm75GemvFp32Fp16WarpWideKernel<3><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k); return;
            case 4: FastllmSm75GemvFp32Fp16WarpWideKernel<4><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, bias, m, k); return;
        }
    }
#endif
    switch (n) {
        case 1: LaunchFastllmGemmFp32Fp16SmallRows<1>(input, weight, output, bias, m, k); break;
        case 2: LaunchFastllmGemmFp32Fp16SmallRows<2>(input, weight, output, bias, m, k); break;
        case 3: LaunchFastllmGemmFp32Fp16SmallRows<3>(input, weight, output, bias, m, k); break;
        case 4: LaunchFastllmGemmFp32Fp16SmallRows<4>(input, weight, output, bias, m, k); break;
        case 5: LaunchFastllmGemmFp32Fp16SmallRows<5>(input, weight, output, bias, m, k); break;
        case 6: LaunchFastllmGemmFp32Fp16SmallRows<6>(input, weight, output, bias, m, k); break;
        case 7: LaunchFastllmGemmFp32Fp16SmallRows<7>(input, weight, output, bias, m, k); break;
        default:
            for (int i = 0; i < n; i++) {
                FastllmGemvFp32Fp16Kernel2MultiRow<256, 1>
                    <<<k, 256>>>(input + i * m, weight, output + i * k, bias, m, k);
            }
            break;
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {
__device__ __forceinline__ void FastllmSharedMmaM16N8K16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// General SM75+ Tensor Core small-row (1..8) GEMM:
//   output[rows, K] = input[rows, M] @ weight[K, M]^T
// Optional HAS_GATE extra CTA computes gateOut[rows] = input[rows, M] @ gateW[1, M]^T in parallel.
// Optional APPLY_SIGMOID scales output[r, :] by sigmoid(gateBuf[r]) before storing.
template <typename InT, typename OutT, int WARPS, bool HAS_GATE, bool APPLY_SIGMOID>
__global__ __launch_bounds__(WARPS * 32)
void FastllmQwen4SharedTCKernel(
        const InT * __restrict__ input,
        const half * __restrict__ weight,
        OutT * __restrict__ output,
        const half * __restrict__ gateW,
        float * __restrict__ gateBuf,
        int rows, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ctaOut = blockIdx.x * 16;
    const int rowBase = blockIdx.y * 8;
    if (rowBase >= rows) return;
    const int rowN = (rows - rowBase < 8) ? (rows - rowBase) : 8;

    if constexpr (HAS_GATE) {
        if (ctaOut >= K) {
            __shared__ float sGate[WARPS][8];
            float acc[8] = {0.f};
            for (int k = tid * 4; k < M; k += WARPS * 32 * 4) {
                const half2 w0 = *reinterpret_cast<const half2 *>(gateW + k);
                const half2 w1 = *reinterpret_cast<const half2 *>(gateW + k + 2);
                const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                for (int r = 0; r < rowN; ++r) {
                    if constexpr (sizeof(InT) == 4) {
                        const float4 a = *reinterpret_cast<const float4 *>(input + size_t(rowBase + r) * M + k);
                        const float2 a0 = __half22float2(__halves2half2(__float2half_rn(a.x), __float2half_rn(a.y)));
                        const float2 a1 = __half22float2(__halves2half2(__float2half_rn(a.z), __float2half_rn(a.w)));
                        acc[r] += a0.x * wf0.x + a0.y * wf0.y + a1.x * wf1.x + a1.y * wf1.y;
                    } else {
                        const half2 a0 = *reinterpret_cast<const half2 *>(input + size_t(rowBase + r) * M + k);
                        const half2 a1 = *reinterpret_cast<const half2 *>(input + size_t(rowBase + r) * M + k + 2);
                        const float2 af0 = __half22float2(a0), af1 = __half22float2(a1);
                        acc[r] += af0.x * wf0.x + af0.y * wf0.y + af1.x * wf1.x + af1.y * wf1.y;
                    }
                }
            }
            for (int r = 0; r < rowN; ++r) {
                float v = acc[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) sGate[warp][r] = v;
            }
            __syncthreads();
            if (tid < rowN) {
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += sGate[w][tid];
                gateBuf[rowBase + tid] = sum;
            }
            return;
        }
    }

    constexpr int K_STEP = WARPS * 16;
    constexpr int W_BUFS = 2;
#if __CUDA_ARCH__ >= 800
    constexpr int SMEM_STRIDE = K_STEP;
#else
    constexpr int SMEM_STRIDE = K_STEP + 8;
#endif
    __shared__ __align__(16) half smemW[W_BUFS][16][SMEM_STRIDE];
    __shared__ __align__(16) half smemA[W_BUFS][8][SMEM_STRIDE];
    __shared__ float smemRed[WARPS][16][8];

    const int nSteps = M / K_STEP;
    auto loadStage = [&](int stage, int step) {
        const int kBase = step * K_STEP;
        constexpr int W_VECS = (16 * K_STEP) / 8;
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / (K_STEP / 8);
            const int c = (idx % (K_STEP / 8)) * 8;
            FastllmStage16Cg(&smemW[stage][r][c], weight + size_t(ctaOut + r) * M + kBase + c);
        }
        if constexpr (sizeof(InT) == 2) {
            constexpr int A_VECS = (8 * K_STEP) / 8;
            for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
                const int r = idx / (K_STEP / 8);
                const int c = (idx % (K_STEP / 8)) * 8;
                if (r < rowN) {
                    FastllmStage16Ca(&smemA[stage][r][c], input + size_t(rowBase + r) * M + kBase + c);
                } else {
                    *reinterpret_cast<int4 *>(&smemA[stage][r][c]) = {0, 0, 0, 0};
                }
            }
        } else {
            constexpr int A_VECS = (8 * K_STEP) / 4;
            for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
                const int r = idx / (K_STEP / 4);
                const int c = (idx % (K_STEP / 4)) * 4;
                if (r < rowN) {
                    const float4 v = *reinterpret_cast<const float4 *>(input + size_t(rowBase + r) * M + kBase + c);
                    *reinterpret_cast<half2 *>(&smemA[stage][r][c]) =
                        __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                    *reinterpret_cast<half2 *>(&smemA[stage][r][c + 2]) =
                        __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
                } else {
                    *reinterpret_cast<uint2 *>(&smemA[stage][r][c]) = {0u, 0u};
                }
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    const int kOff = warp * 16;
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

#if __CUDA_ARCH__ >= 800
    loadStage(0, 0);
    for (int step = 0; step < nSteps; ++step) {
        const int cur = step & 1;
        if (step + 1 < nSteps) {
            loadStage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
        const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemA[cur][aRow][kOff + aCol]));
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
            : "=r"(b0), "=r"(b1) : "r"(aAddr));
        FastllmSharedMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        __syncthreads();
    }
#else
    if (nSteps > 0) {
        loadStage(0, 0);
        __syncthreads();
    }
    constexpr int W_ITERS = (16 * K_STEP) / (8 * WARPS * 32); // always 1
    for (int step = 0; step < nSteps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        int4 wPref[W_ITERS];
        int4 aPrefH = {0, 0, 0, 0};
        half2 aPrefF0 = __float22half2_rn(make_float2(0.f, 0.f)), aPrefF1 = aPrefF0;
        if (step + 1 < nSteps) {
            const int nkBase = (step + 1) * K_STEP;
#pragma unroll
            for (int it = 0; it < W_ITERS; ++it) {
                const int idx = tid + it * WARPS * 32;
                const int r = idx / (K_STEP / 8);
                const int c = (idx % (K_STEP / 8)) * 8;
                wPref[it] = *reinterpret_cast<const int4 *>(weight + size_t(ctaOut + r) * M + nkBase + c);
            }
            if constexpr (sizeof(InT) == 2) {
                constexpr int A_VECS = (8 * K_STEP) / 8;
                if (tid < A_VECS) {
                    const int r = tid / (K_STEP / 8);
                    const int c = (tid % (K_STEP / 8)) * 8;
                    if (r < rowN) aPrefH = *reinterpret_cast<const int4 *>(input + size_t(rowBase + r) * M + nkBase + c);
                }
            } else {
                const int r = tid / (K_STEP / 4);
                const int c = (tid % (K_STEP / 4)) * 4;
                if (r < rowN) {
                    const float4 v = *reinterpret_cast<const float4 *>(input + size_t(rowBase + r) * M + nkBase + c);
                    aPrefF0 = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                    aPrefF1 = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
                }
            }
        }
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
        const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemA[cur][aRow][kOff + aCol]));
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
            : "=r"(b0), "=r"(b1) : "r"(aAddr));
        FastllmSharedMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        if (step + 1 < nSteps) {
#pragma unroll
            for (int it = 0; it < W_ITERS; ++it) {
                const int idx = tid + it * WARPS * 32;
                const int r = idx / (K_STEP / 8);
                const int c = (idx % (K_STEP / 8)) * 8;
                *reinterpret_cast<int4 *>(&smemW[nxt][r][c]) = wPref[it];
            }
            if constexpr (sizeof(InT) == 2) {
                constexpr int A_VECS = (8 * K_STEP) / 8;
                if (tid < A_VECS) {
                    const int r = tid / (K_STEP / 8);
                    const int c = (tid % (K_STEP / 8)) * 8;
                    *reinterpret_cast<int4 *>(&smemA[nxt][r][c]) = aPrefH;
                }
            } else {
                const int r = tid / (K_STEP / 4);
                const int c = (tid % (K_STEP / 4)) * 4;
                *reinterpret_cast<half2 *>(&smemA[nxt][r][c]) = aPrefF0;
                *reinterpret_cast<half2 *>(&smemA[nxt][r][c + 2]) = aPrefF1;
            }
            __syncthreads();
        }
    }
#endif

    const int g = lane >> 2, t = lane & 3;
    smemRed[warp][g][t * 2] = d0;
    smemRed[warp][g][t * 2 + 1] = d1;
    smemRed[warp][g + 8][t * 2] = d2;
    smemRed[warp][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    if (tid < 128) {
        const int oc = tid >> 3, r = tid & 7;
        if (r < rowN) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smemRed[w][oc][r];
            if constexpr (APPLY_SIGMOID) {
                sum *= (1.0f / (1.0f + expf(-gateBuf[rowBase + r])));
            }
            if constexpr (sizeof(OutT) == 4) {
                output[size_t(rowBase + r) * K + ctaOut + oc] = sum;
            } else {
                output[size_t(rowBase + r) * K + ctaOut + oc] = __float2half_rn(sum);
            }
        }
    }
#endif
}

template <typename InT, typename OutT, int WARPS, bool HAS_GATE, bool APPLY_SIGMOID>
__global__ __launch_bounds__(WARPS * 32)
void FastllmQwen4SharedTC16Kernel(
        const InT * __restrict__ input,
        const half * __restrict__ weight,
        OutT * __restrict__ output,
        const half * __restrict__ gateW,
        float * __restrict__ gateBuf,
        int rows, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ctaOut = blockIdx.x * 16;
    const int rowBaseN = blockIdx.y * 16;
    if (rowBaseN >= rows) return;
    const int rowN = min(16, rows - rowBaseN);

    if constexpr (HAS_GATE) {
        if (ctaOut >= K) {
            __shared__ float sGate[WARPS][16];
            float acc[16] = {0.f};
            for (int k = tid * 4; k < M; k += WARPS * 32 * 4) {
                const half2 w0 = *reinterpret_cast<const half2 *>(gateW + k);
                const half2 w1 = *reinterpret_cast<const half2 *>(gateW + k + 2);
                const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
                for (int r = 0; r < rowN; ++r) {
                    if constexpr (sizeof(InT) == 4) {
                        const float4 a = *reinterpret_cast<const float4 *>(input + size_t(rowBaseN + r) * M + k);
                        const float2 a0 = __half22float2(__halves2half2(__float2half_rn(a.x), __float2half_rn(a.y)));
                        const float2 a1 = __half22float2(__halves2half2(__float2half_rn(a.z), __float2half_rn(a.w)));
                        acc[r] += a0.x * wf0.x + a0.y * wf0.y + a1.x * wf1.x + a1.y * wf1.y;
                    } else {
                        const half2 a0 = *reinterpret_cast<const half2 *>(input + size_t(rowBaseN + r) * M + k);
                        const half2 a1 = *reinterpret_cast<const half2 *>(input + size_t(rowBaseN + r) * M + k + 2);
                        const float2 af0 = __half22float2(a0), af1 = __half22float2(a1);
                        acc[r] += af0.x * wf0.x + af0.y * wf0.y + af1.x * wf1.x + af1.y * wf1.y;
                    }
                }
            }
            for (int r = 0; r < rowN; ++r) {
                float v = acc[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) sGate[warp][r] = v;
            }
            __syncthreads();
            if (tid < rowN) {
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += sGate[w][tid];
                gateBuf[rowBaseN + tid] = sum;
            }
            return;
        }
    }

    constexpr int K_STEP = WARPS * 16;
    constexpr int W_BUFS = 2;
#if __CUDA_ARCH__ >= 800
    constexpr int SMEM_STRIDE = K_STEP;
#else
    constexpr int SMEM_STRIDE = K_STEP + 8;
#endif
    __shared__ __align__(16) half smemW[W_BUFS][16][SMEM_STRIDE];
    __shared__ __align__(16) half smemA[W_BUFS][16][SMEM_STRIDE];
    __shared__ float smemRed[WARPS][16][16];

    const int nSteps = M / K_STEP;
    auto loadStage = [&](int stage, int step) {
        const int kBase = step * K_STEP;
        constexpr int W_VECS = (16 * K_STEP) / 8;
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / (K_STEP / 8);
            const int c = (idx % (K_STEP / 8)) * 8;
            FastllmStage16Cg(&smemW[stage][r][c], weight + size_t(ctaOut + r) * M + kBase + c);
        }
        if constexpr (sizeof(InT) == 2) {
            constexpr int A_VECS = (16 * K_STEP) / 8;
            for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
                const int r = idx / (K_STEP / 8);
                const int c = (idx % (K_STEP / 8)) * 8;
                if (r < rowN) {
                    FastllmStage16Ca(&smemA[stage][r][c], input + size_t(rowBaseN + r) * M + kBase + c);
                } else {
                    *reinterpret_cast<int4 *>(&smemA[stage][r][c]) = {0, 0, 0, 0};
                }
            }
        } else {
            constexpr int A_VECS = (16 * K_STEP) / 4;
            for (int idx = tid; idx < A_VECS; idx += WARPS * 32) {
                const int r = idx / (K_STEP / 4);
                const int c = (idx % (K_STEP / 4)) * 4;
                if (r < rowN) {
                    const float4 v = *reinterpret_cast<const float4 *>(input + size_t(rowBaseN + r) * M + kBase + c);
                    *reinterpret_cast<half2 *>(&smemA[stage][r][c]) =
                        __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                    *reinterpret_cast<half2 *>(&smemA[stage][r][c + 2]) =
                        __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
                } else {
                    *reinterpret_cast<uint2 *>(&smemA[stage][r][c]) = {0u, 0u};
                }
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    float d0[2] = {0.f, 0.f}, d1[2] = {0.f, 0.f}, d2[2] = {0.f, 0.f}, d3[2] = {0.f, 0.f};
    const int kOff = warp * 16;
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

#if __CUDA_ARCH__ >= 800
    loadStage(0, 0);
    for (int step = 0; step < nSteps; ++step) {
        const int cur = step & 1;
        if (step + 1 < nSteps) {
            loadStage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemA[cur][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmSharedMmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }
#else
    if (nSteps > 0) {
        loadStage(0, 0);
        __syncthreads();
    }
    for (int step = 0; step < nSteps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        int4 wPref;
        int4 aPrefH = {0, 0, 0, 0};
        half2 aPrefF0[2], aPrefF1[2];
        if (step + 1 < nSteps) {
            const int nkBase = (step + 1) * K_STEP;
            {
                const int r = tid / (K_STEP / 8);
                const int c = (tid % (K_STEP / 8)) * 8;
                wPref = *reinterpret_cast<const int4 *>(weight + size_t(ctaOut + r) * M + nkBase + c);
            }
            if constexpr (sizeof(InT) == 2) {
                const int r = tid / (K_STEP / 8);
                const int c = (tid % (K_STEP / 8)) * 8;
                if (r < rowN) aPrefH = *reinterpret_cast<const int4 *>(input + size_t(rowBaseN + r) * M + nkBase + c);
            } else {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = tid + it * WARPS * 32;
                    const int r = idx / (K_STEP / 4);
                    const int c = (idx % (K_STEP / 4)) * 4;
                    if (r < rowN) {
                        const float4 v = *reinterpret_cast<const float4 *>(input + size_t(rowBaseN + r) * M + nkBase + c);
                        aPrefF0[it] = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                        aPrefF1[it] = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
                    } else {
                        aPrefF0[it] = __float22half2_rn(make_float2(0.f, 0.f));
                        aPrefF1[it] = aPrefF0[it];
                    }
                }
            }
        }
        const uint32_t wAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemW[cur][wRow][kOff + wCol]));
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wAddr));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&smemA[cur][nt * 8 + aRow][kOff + aCol]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(aAddr));
            FastllmSharedMmaM16N8K16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
        }
        if (step + 1 < nSteps) {
            {
                const int r = tid / (K_STEP / 8);
                const int c = (tid % (K_STEP / 8)) * 8;
                *reinterpret_cast<int4 *>(&smemW[nxt][r][c]) = wPref;
            }
            if constexpr (sizeof(InT) == 2) {
                const int r = tid / (K_STEP / 8);
                const int c = (tid % (K_STEP / 8)) * 8;
                *reinterpret_cast<int4 *>(&smemA[nxt][r][c]) = aPrefH;
            } else {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = tid + it * WARPS * 32;
                    const int r = idx / (K_STEP / 4);
                    const int c = (idx % (K_STEP / 4)) * 4;
                    *reinterpret_cast<half2 *>(&smemA[nxt][r][c]) = aPrefF0[it];
                    *reinterpret_cast<half2 *>(&smemA[nxt][r][c + 2]) = aPrefF1[it];
                }
            }
            __syncthreads();
        }
    }
#endif

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        smemRed[warp][g][nt * 8 + t * 2] = d0[nt];
        smemRed[warp][g][nt * 8 + t * 2 + 1] = d1[nt];
        smemRed[warp][g + 8][nt * 8 + t * 2] = d2[nt];
        smemRed[warp][g + 8][nt * 8 + t * 2 + 1] = d3[nt];
    }
    __syncthreads();

    for (int idx = tid; idx < 256; idx += WARPS * 32) {
        const int oc = idx >> 4, r = idx & 15;
        if (r < rowN) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smemRed[w][oc][r];
            if constexpr (APPLY_SIGMOID) {
                sum *= (1.0f / (1.0f + expf(-gateBuf[rowBaseN + r])));
            }
            if constexpr (sizeof(OutT) == 4) {
                output[size_t(rowBaseN + r) * K + ctaOut + oc] = sum;
            } else {
                output[size_t(rowBaseN + r) * K + ctaOut + oc] = __float2half_rn(sum);
            }
        }
    }
#endif
}

} // namespace
#endif

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {
__global__ void SharedSwigluToHalf(const half *gateUp, half *hidden, int width);

__global__ void SharedSigmoidHalf2ToFloat2Kernel(
        const half2 * __restrict__ src, const float * __restrict__ gate,
        float2 * __restrict__ dst, int width2) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width2) return;
    const int row = blockIdx.y;
    const float s = 1.0f / (1.0f + expf(-gate[row]));
    const float2 v = __half22float2(src[size_t(row) * width2 + col]);
    dst[size_t(row) * width2 + col] = make_float2(v.x * s, v.y * s);
}

template <int Warps, int RowTiles>
__global__ void __launch_bounds__(Warps * 32, 2)
FastllmQwen4SharedDownDirectKernel(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ gateBuf,
        int rows, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float red[Warps][RowTiles][4][32];
    const int ctaOut = blockIdx.x * 16;
    const int lane = threadIdx.x;
    const int warp = threadIdx.z;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const uint32_t *w0Base = reinterpret_cast<const uint32_t *>(weight + size_t(ctaOut + row0) * M);
    const uint32_t *w1Base = reinterpret_cast<const uint32_t *>(weight + size_t(ctaOut + row1) * M);

    float d0[RowTiles], d1[RowTiles], d2[RowTiles], d3[RowTiles];
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) d0[rt] = d1[rt] = d2[rt] = d3[rt] = 0.f;

    for (int k = warp * 16; k < M; k += Warps * 16) {
        const int kw = k >> 1;
        const uint32_t a0 = __ldg(w0Base + kw + kWord);
        const uint32_t a2 = __ldg(w0Base + kw + 4 + kWord);
        const uint32_t a1 = __ldg(w1Base + kw + kWord);
        const uint32_t a3 = __ldg(w1Base + kw + 4 + kWord);
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int rIn = rt * 8 + row0;
            uint32_t b0 = 0u, b1 = 0u;
            if (rIn < rows) {
                const uint32_t *inP = reinterpret_cast<const uint32_t *>(input + size_t(rIn) * M + k);
                b0 = __ldg(inP + kWord);
                b1 = __ldg(inP + 4 + kWord);
            }
            FastllmSharedMmaM16N8K16(d0[rt], d1[rt], d2[rt], d3[rt], a0, a1, a2, a3, b0, b1);
        }
    }

#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
        red[warp][rt][0][lane] = d0[rt];
        red[warp][rt][1][lane] = d1[rt];
        red[warp][rt][2][lane] = d2[rt];
        red[warp][rt][3][lane] = d3[rt];
    }
    __syncthreads();

    if (warp < 4) {
        const int el = warp;
        const int outCol = ctaOut + (lane >> 2) + (el >= 2 ? 8 : 0);
        const int jOff = (lane & 3) * 2 + (el & 1);
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int r = rt * 8 + jOff;
            if (r < rows) {
                float tot = red[0][rt][el][lane];
#pragma unroll
                for (int w = 1; w < Warps; ++w) tot += red[w][rt][el][lane];
                const float g = gateBuf[r];
                output[size_t(r) * K + outCol] = tot * (1.f / (1.f + __expf(-g)));
            }
        }
    }
#endif
}

// Preserve the conversion used by the corresponding unfused GEMM.
template<bool Truncate = false>
__global__ void FastllmQwen4SharedF32ToF16GateKernel(
        const float * __restrict__ input,
        half * __restrict__ outHalf,
        const half * __restrict__ gateW,
        float * __restrict__ gateBuf,
        int M) {
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    auto convert = [](float x) { return Truncate ? __float2half_rz(x) : __float2half_rn(x); };
    float acc = 0.f;
    for (int k = tid * 4; k < M; k += blockDim.x * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(input + size_t(r) * M + k));
        const half2 h0 = __halves2half2(convert(v.x), convert(v.y));
        const half2 h1 = __halves2half2(convert(v.z), convert(v.w));
        *reinterpret_cast<uint2 *>(outHalf + size_t(r) * M + k) =
            make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                       *reinterpret_cast<const uint32_t *>(&h1));
        const uint2 wv = __ldg(reinterpret_cast<const uint2 *>(gateW + k));
        const float2 wf0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 wf1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        acc += v.x * wf0.x + v.y * wf0.y + v.z * wf1.x + v.w * wf1.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) sum += sm[w];
        gateBuf[r] = sum;
    }
}

__global__ void SharedSigmoidMulFloat2Kernel(
        float2 * __restrict__ dst, const float * __restrict__ gate, int width2) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width2) return;
    const int row = blockIdx.y;
    const float s = 1.0f / (1.0f + expf(-gate[row]));
    float2 v = dst[size_t(row) * width2 + col];
    dst[size_t(row) * width2 + col] = make_float2(v.x * s, v.y * s);
}

struct SharedDequantFp16Key {
    const fastllm::Data *owner;
    int device;
    const void *src;
    int ggmlType;
    int rows;
    int cols;
    bool operator==(const SharedDequantFp16Key &o) const {
        return owner == o.owner && device == o.device && src == o.src && ggmlType == o.ggmlType &&
               rows == o.rows && cols == o.cols;
    }
};
struct SharedDequantFp16Hash {
    size_t operator()(const SharedDequantFp16Key &k) const {
        size_t h = std::hash<const void *>{}(k.src);
        h ^= size_t(k.device) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= size_t(k.ggmlType) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t(k.rows) << 16) ^ size_t(k.cols);
        return h;
    }
};

std::mutex gSharedDequantFp16Mu;
std::unordered_map<SharedDequantFp16Key, half *, SharedDequantFp16Hash> gSharedDequantFp16Cache;


static uint64_t SharedCublasMaxRows() {
    constexpr uint64_t maxRows = 256;
    return maxRows;
}

static bool GetOrDequantSharedWeightFp16(int device, const fastllm::Data &w, const half *&out) {
    if (w.dataType == fastllm::DataType::FLOAT16) {
        out = static_cast<const half *>(w.cudaData);
        return out != nullptr;
    }
    if (!w.isModelWeight || w.isFake || w.cudaDataBorrowed ||
        w.dataType != fastllm::DataType::DATA_GGUF_FORMAT || w.forceGGUFFp32Dequant ||
        w.dims.size() != 2 || w.dims[0] <= 0 || w.dims[1] <= 0) {
        return false;
    }
    const ggml_type gtype = static_cast<ggml_type>(w.ggmlType);
    auto toFp16 = ggml_get_to_fp16_cuda(gtype);
    if (!toFp16) return false;

    const SharedDequantFp16Key key{&w, device, w.cudaData, w.ggmlType, w.dims[0], w.dims[1]};
    {
        std::lock_guard<std::mutex> lock(gSharedDequantFp16Mu);
        auto it = gSharedDequantFp16Cache.find(key);
        if (it != gSharedDequantFp16Cache.end()) {
            out = it->second;
            return true;
        }
    }

    if (FastllmCudaGraphIsCapturingFast()) return false;
    half *buf = nullptr;
    const size_t bytes = size_t(w.dims[0]) * size_t(w.dims[1]) * sizeof(half);
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    toFp16(w.cudaData, buf, w.dims[0], w.dims[1], cudaStreamPerThread);
    const bool ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    if (!ok) cudaFree(buf);
    if (!ok) return false;

    std::lock_guard<std::mutex> lock(gSharedDequantFp16Mu);
    auto [it, inserted] = gSharedDequantFp16Cache.emplace(key, buf);
    if (!inserted) {
        cudaFree(buf);
    }
    out = it->second;
    return true;
}
}

static void ReleaseSharedWeightFp16(const fastllm::Data *weight) {
    std::lock_guard<std::mutex> lock(gSharedDequantFp16Mu);
    for (auto it = gSharedDequantFp16Cache.begin(); it != gSharedDequantFp16Cache.end();) {
        if (it->first.owner == weight) {
            cudaFree(it->second);
            it = gSharedDequantFp16Cache.erase(it);
        } else {
            ++it;
        }
    }
}
#endif
#ifndef USE_ROCM
namespace {
template <int ROWS>
__global__ void FastllmSm75SharedGateUpSwigluKernel(
        const float * __restrict__ x, const half * __restrict__ gateUpW,
        const half * __restrict__ gateW, float * __restrict__ hiddenOut,
        float * __restrict__ gateOut, int hidden, int inter) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp == inter) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        for (int c = lane * 8; c < hidden; c += 256) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(gateW + c);
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                         w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 a0 = *reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c);
                const float4 a1 = *reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4);
                acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
                acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            if (lane == 0) gateOut[r] = 1.0f / (1.0f + expf(-acc[r]));
        }
        return;
    }
    if (warp > inter) return;
    const half *wG = gateUpW + size_t(warp) * hidden;
    const half *wU = gateUpW + size_t(warp + inter) * hidden;
    float gAcc[ROWS], uAcc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { gAcc[r] = 0.0f; uAcc[r] = 0.0f; }
    for (int c = lane * 8; c < hidden; c += 256) {
        const uint4 wg = *reinterpret_cast<const uint4 *>(wG + c);
        const uint4 wu = *reinterpret_cast<const uint4 *>(wU + c);
        const half2 *hg = reinterpret_cast<const half2 *>(&wg);
        const half2 *hu = reinterpret_cast<const half2 *>(&wu);
        const float2 g0 = __half22float2(hg[0]), g1 = __half22float2(hg[1]),
                     g2 = __half22float2(hg[2]), g3 = __half22float2(hg[3]);
        const float2 u0 = __half22float2(hu[0]), u1 = __half22float2(hu[1]),
                     u2 = __half22float2(hu[2]), u3 = __half22float2(hu[3]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a0 = *reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c);
            const float4 a1 = *reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4);
            gAcc[r] = fmaf(a0.x, g0.x, fmaf(a0.y, g0.y, fmaf(a0.z, g1.x, fmaf(a0.w, g1.y, gAcc[r]))));
            gAcc[r] = fmaf(a1.x, g2.x, fmaf(a1.y, g2.y, fmaf(a1.z, g3.x, fmaf(a1.w, g3.y, gAcc[r]))));
            uAcc[r] = fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u1.x, fmaf(a0.w, u1.y, uAcc[r]))));
            uAcc[r] = fmaf(a1.x, u2.x, fmaf(a1.y, u2.y, fmaf(a1.z, u3.x, fmaf(a1.w, u3.y, uAcc[r]))));
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gAcc[r] += __shfl_down_sync(0xffffffffu, gAcc[r], off);
            uAcc[r] += __shfl_down_sync(0xffffffffu, uAcc[r], off);
        }
        if (lane == 0) {
            const float g = gAcc[r];
            hiddenOut[size_t(r) * inter + warp] = (g / (1.0f + expf(-g))) * uAcc[r];
        }
    }
}

template <int ROWS>
__global__ void FastllmSm75SharedDownSigmoidKernel(
        const float * __restrict__ hIn, const half * __restrict__ downW,
        const float * __restrict__ gateSig, float * __restrict__ out,
        int inter, int hidden) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (col >= hidden) return;
    const int lane = threadIdx.x & 31;
    const half *wRow = downW + size_t(col) * inter;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (int c = lane * 4; c < inter; c += 128) {
        const uint2 wv = *reinterpret_cast<const uint2 *>(wRow + c);
        const half2 *wh = reinterpret_cast<const half2 *>(&wv);
        const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a = *reinterpret_cast<const float4 *>(hIn + size_t(r) * inter + c);
            acc[r] = fmaf(a.x, w0.x, fmaf(a.y, w0.y, fmaf(a.z, w1.x, fmaf(a.w, w1.y, acc[r]))));
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
        if (lane == 0) out[size_t(r) * hidden + col] = acc[r] * gateSig[r];
    }
}

// M10C: 129-CTA x 64-thread split-K=2 in-CTA Shared GateUp+SwiGLU (all 56 SMs active, 100% __ldg).
template <int ROWS>
__global__ __launch_bounds__(64, 16)
void FastllmSm75SharedGateUpSwigluSplitK2Kernel(
        const float * __restrict__ x, const half * __restrict__ gateUpW,
        const half * __restrict__ gateW, float * __restrict__ hiddenOut,
        float * __restrict__ gateOut, int hidden, int inter) {
    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sG[2][ROWS], sU[2][ROWS];
    if (ch == inter) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        for (int c = tid * 8; c < hidden; c += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(gateW + c));
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                         w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4));
                acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
                acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            if (lane == 0) sG[warp][r] = acc[r];
        }
        __syncthreads();
        if (tid < ROWS) gateOut[tid] = 1.0f / (1.0f + expf(-(sG[0][tid] + sG[1][tid])));
        return;
    }
    const half *wG = gateUpW + size_t(ch) * hidden;
    const half *wU = gateUpW + size_t(ch + inter) * hidden;
    float gAcc[ROWS], uAcc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { gAcc[r] = 0.0f; uAcc[r] = 0.0f; }
    for (int c = tid * 8; c < hidden; c += 512) {
        const uint4 wg = __ldg(reinterpret_cast<const uint4 *>(wG + c));
        const uint4 wu = __ldg(reinterpret_cast<const uint4 *>(wU + c));
        const half2 *hg = reinterpret_cast<const half2 *>(&wg);
        const half2 *hu = reinterpret_cast<const half2 *>(&wu);
        const float2 g0 = __half22float2(hg[0]), g1 = __half22float2(hg[1]),
                     g2 = __half22float2(hg[2]), g3 = __half22float2(hg[3]);
        const float2 u0 = __half22float2(hu[0]), u1 = __half22float2(hu[1]),
                     u2 = __half22float2(hu[2]), u3 = __half22float2(hu[3]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a0 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c));
            const float4 a1 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4));
            gAcc[r] = fmaf(a0.x, g0.x, fmaf(a0.y, g0.y, fmaf(a0.z, g1.x, fmaf(a0.w, g1.y, gAcc[r]))));
            gAcc[r] = fmaf(a1.x, g2.x, fmaf(a1.y, g2.y, fmaf(a1.z, g3.x, fmaf(a1.w, g3.y, gAcc[r]))));
            uAcc[r] = fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u1.x, fmaf(a0.w, u1.y, uAcc[r]))));
            uAcc[r] = fmaf(a1.x, u2.x, fmaf(a1.y, u2.y, fmaf(a1.z, u3.x, fmaf(a1.w, u3.y, uAcc[r]))));
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gAcc[r] += __shfl_down_sync(0xffffffffu, gAcc[r], off);
            uAcc[r] += __shfl_down_sync(0xffffffffu, uAcc[r], off);
        }
        if (lane == 0) { sG[warp][r] = gAcc[r]; sU[warp][r] = uAcc[r]; }
    }
    __syncthreads();
    if (tid < ROWS) {
        const float g = sG[0][tid] + sG[1][tid];
        const float u = sU[0][tid] + sU[1][tid];
        hiddenOut[size_t(tid) * inter + ch] = (g / (1.0f + expf(-g))) * u;
    }
}

// M10C: Half-warp uint4 Shared Down+Sigmoid for inter=128 (256 CTAs x 128T, 1 load/elem).
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75SharedDownSigmoidHalfWarp128Kernel(
        const float * __restrict__ hIn, const half * __restrict__ downW,
        const float * __restrict__ gateSig, float * __restrict__ out, int hidden) {
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col = blockIdx.x * 8 + hw;
    if (col >= hidden) return;
    const int c = hl * 8;
    const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(downW + size_t(col) * 128 + c));
    const half2 *wh = reinterpret_cast<const half2 *>(&wv);
    const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c + 4));
        float acc = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, 0.0f))));
        acc = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (hl == 0) out[size_t(r) * hidden + col] = acc * __ldg(gateSig + r);
    }
}

// M11B: FP8_E4M3_BLOCK_128 Shared Expert Split-K=2 GateUp+SwiGLU + Gate Sigmoid (100% FP32 accum, STACK:0).
template <int ROWS>
__global__ __launch_bounds__(64, 8)
void FastllmSm75SharedGateUpSwigluSplitK2Fp8Kernel(
        const float * __restrict__ x, const uint8_t * __restrict__ gateUpW,
        const half * __restrict__ gateW, float * __restrict__ hiddenOut,
        float * __restrict__ gateOut, int hidden, int inter) {
    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sG[2][ROWS], sU[2][ROWS];
    if (ch == inter) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        for (int c = tid * 8; c < hidden; c += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(gateW + c));
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                         w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4));
                acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
                acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            if (lane == 0) sG[warp][r] = acc[r];
        }
        __syncthreads();
        if (tid < ROWS) gateOut[tid] = 1.0f / (1.0f + expf(-(sG[0][tid] + sG[1][tid])));
        return;
    }
    const int numBlocks = hidden >> 7;
    const int perRow = hidden + numBlocks * (int)sizeof(float);
    const uint8_t *wG = gateUpW + size_t(ch) * perRow;
    const uint8_t *wU = gateUpW + size_t(ch + inter) * perRow;
    float gAcc[ROWS], uAcc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { gAcc[r] = 0.0f; uAcc[r] = 0.0f; }
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
#pragma unroll 2
    for (int blk = warp; blk < numBlocks; blk += 2) {
        const uint8_t *gBlk = wG + size_t(blk) * (128 + sizeof(float));
        const uint8_t *uBlk = wU + size_t(blk) * (128 + sizeof(float));
        const float gScale = __ldg(reinterpret_cast<const float *>(gBlk + 128));
        const float uScale = __ldg(reinterpret_cast<const float *>(uBlk + 128));
        const uint32_t bg = __ldg(reinterpret_cast<const uint32_t *>(gBlk + (lane << 2)));
        const uint32_t bu = __ldg(reinterpret_cast<const uint32_t *>(uBlk + (lane << 2)));
        const half2 g01 = fp8H2(bg, 0), g23 = fp8H2(bg, 1);
        const half2 u01 = fp8H2(bu, 0), u23 = fp8H2(bu, 1);
        const int col = (blk << 7) + (lane << 2);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + col));
            const half2 a0 = __floats2half2_rn(a.x, a.y), a1 = __floats2half2_rn(a.z, a.w);
            const half2 gs = __hfma2(g23, a1, __hmul2(g01, a0));
            const half2 us = __hfma2(u23, a1, __hmul2(u01, a0));
            const float2 gf = __half22float2(gs), uf = __half22float2(us);
            gAcc[r] = fmaf(gf.x + gf.y, gScale, gAcc[r]);
            uAcc[r] = fmaf(uf.x + uf.y, uScale, uAcc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gAcc[r] += __shfl_down_sync(0xffffffffu, gAcc[r], off);
            uAcc[r] += __shfl_down_sync(0xffffffffu, uAcc[r], off);
        }
        if (lane == 0) { sG[warp][r] = gAcc[r]; sU[warp][r] = uAcc[r]; }
    }
    __syncthreads();
    if (tid < ROWS) {
        const float g = (sG[0][tid] + sG[1][tid]) * 256.0f;
        const float u = (sU[0][tid] + sU[1][tid]) * 256.0f;
        hiddenOut[size_t(tid) * inter + ch] = (g / (1.0f + __expf(-g))) * u;
    }
}

// M12A: FP8_E4M3_BLOCK_128 Shared Down+Sigmoid with PRMT + half2 __hfma2 (inter=128, 8 half-warps/CTA, STACK:0).
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75SharedDownSigmoidHalfWarp128Fp8Kernel(
        const float * __restrict__ hIn, const uint8_t * __restrict__ downW,
        const float * __restrict__ gateSig, float * __restrict__ out, int hidden) {
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col = (blockIdx.x << 3) + hw;
    if (col >= hidden) return;
    const uint8_t *blkData = downW + size_t(col) * (128 + sizeof(float));
    const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128)) * 256.0f;
    const uint32_t bb0 = __ldg(reinterpret_cast<const uint32_t *>(blkData + hl * 8));
    const uint32_t bb1 = __ldg(reinterpret_cast<const uint32_t *>(blkData + hl * 8 + 4));
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
    const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
    const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
    const int c = hl * 8;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float4 a0 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c));
        const float4 a1 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c + 4));
        half2 s = __hmul2(w0, __floats2half2_rn(a0.x, a0.y));
        s = __hfma2(w1, __floats2half2_rn(a0.z, a0.w), s);
        s = __hfma2(w2, __floats2half2_rn(a1.x, a1.y), s);
        s = __hfma2(w3, __floats2half2_rn(a1.z, a1.w), s);
        const float2 sf = __half22float2(s);
        float acc = sf.x + sf.y;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (hl == 0) out[size_t(r) * hidden + col] = (acc * blkScale) * __ldg(gateSig + r);
    }
}

// Stage 2 W2-1 K1: Fused Router256 (pure FP32 fmaf, 128 CTAs x 2 warps = 256 experts) +
// SharedGateUpSwigluSplitK2Fp8 + SharedGateSigmoid (129 CTAs x 64T) in ONE single grid (257 CTAs, STACK:0).
// Eliminates CUDA graph stream fork and matches rows=1 FP32 router precision for rows=1..8!
template <int ROWS>
__global__ __launch_bounds__(64, 8)
void FastllmSm75FusedRouterSharedGateUpFp8Kernel(
        const float * __restrict__ x,
        const half * __restrict__ routerW,
        const uint8_t * __restrict__ gateUpW,
        const half * __restrict__ gateW,
        float * __restrict__ routerLogits,
        float * __restrict__ sharedHidden,
        float * __restrict__ sharedGate,
        int hidden, int inter) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x < 128) {
        const int e = (blockIdx.x << 1) + warp;
        const half *wPtr = routerW + size_t(e) * hidden;
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
#pragma unroll 2
        for (int col = lane * 8; col < hidden; col += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
            const half2 *h = reinterpret_cast<const half2 *>(&wv);
            const float2 f0 = __half22float2(h[0]);
            const float2 f1 = __half22float2(h[1]);
            const float2 f2 = __half22float2(h[2]);
            const float2 f3 = __half22float2(h[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float *xr = x + size_t(r) * hidden + col;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(xr));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(xr + 4));
                acc[r] = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, fmaf(a0.w, f1.y, acc[r]))));
                acc[r] = fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, fmaf(a1.w, f3.y, acc[r]))));
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[r];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) routerLogits[size_t(r) * 256 + e] = v;
        }
        return;
    }
    const int ch = blockIdx.x - 128;
    __shared__ float sG[2][ROWS], sU[2][ROWS];
    if (ch == inter) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        for (int c = tid * 8; c < hidden; c += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(gateW + c));
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                         w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + c + 4));
                acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
                acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            if (lane == 0) sG[warp][r] = acc[r];
        }
        __syncthreads();
        if (tid < ROWS) sharedGate[tid] = 1.0f / (1.0f + expf(-(sG[0][tid] + sG[1][tid])));
        return;
    }
    const int numBlocks = hidden >> 7;
    const int perRow = hidden + numBlocks * (int)sizeof(float);
    const uint8_t *wG = gateUpW + size_t(ch) * perRow;
    const uint8_t *wU = gateUpW + size_t(ch + inter) * perRow;
    float gAcc[ROWS], uAcc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { gAcc[r] = 0.0f; uAcc[r] = 0.0f; }
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
#pragma unroll 2
    for (int blk = warp; blk < numBlocks; blk += 2) {
        const uint8_t *gBlk = wG + size_t(blk) * (128 + sizeof(float));
        const uint8_t *uBlk = wU + size_t(blk) * (128 + sizeof(float));
        const float gScale = __ldg(reinterpret_cast<const float *>(gBlk + 128));
        const float uScale = __ldg(reinterpret_cast<const float *>(uBlk + 128));
        const uint32_t bg = __ldg(reinterpret_cast<const uint32_t *>(gBlk + (lane << 2)));
        const uint32_t bu = __ldg(reinterpret_cast<const uint32_t *>(uBlk + (lane << 2)));
        const half2 g01 = fp8H2(bg, 0), g23 = fp8H2(bg, 1);
        const half2 u01 = fp8H2(bu, 0), u23 = fp8H2(bu, 1);
        const int col = (blk << 7) + (lane << 2);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a = __ldg(reinterpret_cast<const float4 *>(x + size_t(r) * hidden + col));
            const half2 a0 = __floats2half2_rn(a.x, a.y), a1 = __floats2half2_rn(a.z, a.w);
            const half2 gs = __hfma2(g23, a1, __hmul2(g01, a0));
            const half2 us = __hfma2(u23, a1, __hmul2(u01, a0));
            const float2 gf = __half22float2(gs), uf = __half22float2(us);
            gAcc[r] = fmaf(gf.x + gf.y, gScale, gAcc[r]);
            uAcc[r] = fmaf(uf.x + uf.y, uScale, uAcc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gAcc[r] += __shfl_down_sync(0xffffffffu, gAcc[r], off);
            uAcc[r] += __shfl_down_sync(0xffffffffu, uAcc[r], off);
        }
        if (lane == 0) { sG[warp][r] = gAcc[r]; sU[warp][r] = uAcc[r]; }
    }
    __syncthreads();
    if (tid < ROWS) {
        const float g = (sG[0][tid] + sG[1][tid]) * 256.0f;
        const float u = (sU[0][tid] + sU[1][tid]) * 256.0f;
        sharedHidden[size_t(tid) * inter + ch] = (g / (1.0f + __expf(-g))) * u;
    }
}

// Stage 2 W2-1 K2: Fused SharedDownSigmoidFp8 (256 CTAs x 128T) +
// 128-thread parallel Router256 Top-8 Reduce (ROWS CTAs x 128T, 2 experts/thread!) in ONE grid (STACK:0).
// Eliminates standalone Top8Reduce launch + CUDA graph stream join!
template <int ROWS>
__global__ __launch_bounds__(128, 8)
void FastllmSm75FusedSharedDownRouterTop8Fp8Kernel(
        const float * __restrict__ hIn,
        const uint8_t * __restrict__ downW,
        const float * __restrict__ gateSig,
        float * __restrict__ sharedOut,
        const float * __restrict__ routerLogits,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int hidden, float routeScale, int dynRows = ROWS) {
    const int numRows = (ROWS > 0) ? ROWS : dynRows;
    const int tid = threadIdx.x;
    const int downBlocks = hidden >> 3;
    if (blockIdx.x < downBlocks) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int col = (blockIdx.x << 3) + hw;
        if (col >= hidden) return;
        const uint8_t *blkData = downW + size_t(col) * (128 + sizeof(float));
        const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128)) * 256.0f;
        const uint32_t bb0 = __ldg(reinterpret_cast<const uint32_t *>(blkData + hl * 8));
        const uint32_t bb1 = __ldg(reinterpret_cast<const uint32_t *>(blkData + hl * 8 + 4));
        auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
            const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
            const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
            return *reinterpret_cast<const half2 *>(&h);
        };
        const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
        const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
        const int c = hl * 8;
        if constexpr (ROWS > 0) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c + 4));
                half2 s = __hmul2(w0, __floats2half2_rn(a0.x, a0.y));
                s = __hfma2(w1, __floats2half2_rn(a0.z, a0.w), s);
                s = __hfma2(w2, __floats2half2_rn(a1.x, a1.y), s);
                s = __hfma2(w3, __floats2half2_rn(a1.z, a1.w), s);
                const float2 sf = __half22float2(s);
                float acc = sf.x + sf.y;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (hl == 0) sharedOut[size_t(r) * hidden + col] = (acc * blkScale) * __ldg(gateSig + r);
            }
        } else {
            for (int r = 0; r < numRows; ++r) {
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(hIn + size_t(r) * 128 + c + 4));
                half2 s = __hmul2(w0, __floats2half2_rn(a0.x, a0.y));
                s = __hfma2(w1, __floats2half2_rn(a0.z, a0.w), s);
                s = __hfma2(w2, __floats2half2_rn(a1.x, a1.y), s);
                s = __hfma2(w3, __floats2half2_rn(a1.z, a1.w), s);
                const float2 sf = __half22float2(s);
                float acc = sf.x + sf.y;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (hl == 0) sharedOut[size_t(r) * hidden + col] = (acc * blkScale) * __ldg(gateSig + r);
            }
        }
        return;
    }
    const int tok = blockIdx.x - downBlocks;
    if (tok >= numRows) return;
    const float *row = routerLogits + size_t(tok) * 256;
    float v0 = __ldg(row + tid);
    float v1 = __ldg(row + tid + 128);
    if (!isfinite(v0)) v0 = -1.0e38f;
    if (!isfinite(v1)) v1 = -1.0e38f;
    int i0 = tid;
    int i1 = tid + 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sWarpV[4];
    __shared__ int sWarpI[4];
    float myTopVal = -1.0e38f;
    int myTopId = 256;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        float wV = (v1 > v0 || (v1 == v0 && i1 < i0)) ? v1 : v0;
        int wI = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
            const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
            if (oV > wV || (oV == wV && oI < wI)) { wV = oV; wI = oI; }
        }
        if (lane == 0) { sWarpV[warp] = wV; sWarpI[warp] = wI; }
        __syncthreads();
        float winV = sWarpV[0];
        int winI = sWarpI[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float cv = sWarpV[w];
            const int ci = sWarpI[w];
            if (cv > winV || (cv == winV && ci < winI)) { winV = cv; winI = ci; }
        }
        if (i0 == winI) { v0 = -1.0e38f; i0 = 1024; }
        else if (i1 == winI) { v1 = -1.0e38f; i1 = 1024; }
        if (tid == step) { myTopVal = winV; myTopId = winI; }
        __syncthreads();
    }
    if (warp == 0) {
        const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
        const float value = (lane < 8 && isfinite(myTopVal)) ? __expf(myTopVal - maxKey) : 0.0f;
        float sum = value;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < 8) {
            const int safeId = (myTopId >= 0 && myTopId < 256) ? myTopId : lane;
            outIndex[size_t(tok) * 8 + lane] = safeId;
            outScore[size_t(tok) * 8 + lane] = value / sum * routeScale;
        }
    }
}
// Zero-spill tiled variant for rows=8..16 (blockIdx.y handles 4-row tiles: STACK:0, 100% L2 weight reuse!)
__global__ __launch_bounds__(64, 8)
void FastllmSm75FusedRouterSharedGateUpFp8Tile4Kernel(
        const float * __restrict__ x,
        const half * __restrict__ routerW,
        const uint8_t * __restrict__ gateUpW,
        const half * __restrict__ gateW,
        float * __restrict__ routerLogits,
        float * __restrict__ sharedHidden,
        float * __restrict__ sharedGate,
        int hidden, int inter, int totalRows) {
    const int rowBase = blockIdx.y * 4;
    if (rowBase >= totalRows) return;
    const int rem = min(4, totalRows - rowBase);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x < 128) {
        const int e = (blockIdx.x << 1) + warp;
        const half *wPtr = routerW + size_t(e) * hidden;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
        for (int col = lane * 8; col < hidden; col += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wPtr + col));
            const half2 *h = reinterpret_cast<const half2 *>(&wv);
            const float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]),
                         f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rem) {
                    const float *xr = x + size_t(rowBase + r) * hidden + col;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(xr));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(xr + 4));
                    acc[r] = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, fmaf(a0.w, f1.y, acc[r]))));
                    acc[r] = fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, fmaf(a1.w, f3.y, acc[r]))));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rem) {
                float v = acc[r];
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
                if (lane == 0) routerLogits[size_t(rowBase + r) * 256 + e] = v;
            }
        }
        return;
    }
    const int ch = blockIdx.x - 128;
    __shared__ float sG[2][4], sU[2][4];
    if (ch == inter) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = tid * 8; c < hidden; c += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(gateW + c));
            const half2 *wh = reinterpret_cast<const half2 *>(&wv);
            const float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]),
                         w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rem) {
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(x + size_t(rowBase + r) * hidden + c));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(x + size_t(rowBase + r) * hidden + c + 4));
                    acc[r] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a0.z, w1.x, fmaf(a0.w, w1.y, acc[r]))));
                    acc[r] = fmaf(a1.x, w2.x, fmaf(a1.y, w2.y, fmaf(a1.z, w3.x, fmaf(a1.w, w3.y, acc[r]))));
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            if (lane == 0) sG[warp][r] = acc[r];
        }
        __syncthreads();
        if (tid < rem) sharedGate[rowBase + tid] = 1.0f / (1.0f + expf(-(sG[0][tid] + sG[1][tid])));
        return;
    }
    const int numBlocks = hidden >> 7;
    const int perRow = hidden + numBlocks * (int)sizeof(float);
    const uint8_t *wG = gateUpW + size_t(ch) * perRow;
    const uint8_t *wU = gateUpW + size_t(ch + inter) * perRow;
    float gAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
#pragma unroll 2
    for (int blk = warp; blk < numBlocks; blk += 2) {
        const uint8_t *gBlk = wG + size_t(blk) * (128 + sizeof(float));
        const uint8_t *uBlk = wU + size_t(blk) * (128 + sizeof(float));
        const float gScale = __ldg(reinterpret_cast<const float *>(gBlk + 128));
        const float uScale = __ldg(reinterpret_cast<const float *>(uBlk + 128));
        const uint32_t bg = __ldg(reinterpret_cast<const uint32_t *>(gBlk + (lane << 2)));
        const uint32_t bu = __ldg(reinterpret_cast<const uint32_t *>(uBlk + (lane << 2)));
        const half2 g01 = fp8H2(bg, 0), g23 = fp8H2(bg, 1);
        const half2 u01 = fp8H2(bu, 0), u23 = fp8H2(bu, 1);
        const int col = (blk << 7) + (lane << 2);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rem) {
                const float4 a = __ldg(reinterpret_cast<const float4 *>(x + size_t(rowBase + r) * hidden + col));
                const half2 a0 = __floats2half2_rn(a.x, a.y), a1 = __floats2half2_rn(a.z, a.w);
                const half2 gs = __hfma2(g23, a1, __hmul2(g01, a0));
                const half2 us = __hfma2(u23, a1, __hmul2(u01, a0));
                const float2 gf = __half22float2(gs), uf = __half22float2(us);
                gAcc[r] = fmaf(gf.x + gf.y, gScale, gAcc[r]);
                uAcc[r] = fmaf(uf.x + uf.y, uScale, uAcc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gAcc[r] += __shfl_down_sync(0xffffffffu, gAcc[r], off);
            uAcc[r] += __shfl_down_sync(0xffffffffu, uAcc[r], off);
        }
        if (lane == 0) { sG[warp][r] = gAcc[r]; sU[warp][r] = uAcc[r]; }
    }
    __syncthreads();
    if (tid < rem) {
        const float g = (sG[0][tid] + sG[1][tid]) * 256.0f;
        const float u = (sU[0][tid] + sU[1][tid]) * 256.0f;
        sharedHidden[size_t(rowBase + tid) * inter + ch] = (g / (1.0f + __expf(-g))) * u;
    }
}

// Wave 4C-1a: Vectorized FP32 -> FP16 conversion (4 floats -> 4 halfs per thread) for Dual-FP16 TC path.
__global__ __launch_bounds__(256) void SharedPackedFloat2HalfVec4Kernel(
        const float4 * __restrict__ src, uint2 * __restrict__ dst, int n4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = __ldg(src + idx);
    const half2 h0 = __floats2half2_rn(v.x, v.y);
    const half2 h1 = __floats2half2_rn(v.z, v.w);
    dst[idx] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1));
}

// Wave 4C-1a: Exact FP32 Top-8 Router + Shared Expert SwiGLU * sigmoid(gate) epilogue
// consuming CUBLAS_COMPUTE_32F FP32 packedOut [rows, packedStride] (router[0..255], gate[256..383], up[384..511], shared_gate[512]).
__global__ __launch_bounds__(128) void SharedPackedTop8SwigluWarp4Fp32Kernel(
        const float * __restrict__ packedOut, int packedStride,
        int32_t * __restrict__ outIndex, float * __restrict__ outScore,
        half * __restrict__ hidden, int rows, float routeScale) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const float *rowSrc = packedOut + size_t(row) * packedStride;

    const int base = lane * 8;
    const float4 r0 = __ldg(reinterpret_cast<const float4 *>(rowSrc + base));
    const float4 r1 = __ldg(reinterpret_cast<const float4 *>(rowSrc + base + 4));
    float vals[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    int ids[8] = {base + 0, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(vals[i])) vals[i] = -1.0e38f;
    }

    float myTopVal = -1.0e38f;
    int myTopId = 256;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        float bestV = vals[0];
        int bestI = ids[0];
        int bestPos = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (vals[i] > bestV || (vals[i] == bestV && ids[i] < bestI)) {
                bestV = vals[i]; bestI = ids[i]; bestPos = i;
            }
        }
        float wV = bestV;
        int wI = bestI;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
            const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
            if (oV > wV || (oV == wV && oI < wI)) { wV = oV; wI = oI; }
        }
        if (bestI == wI && bestV == wV) {
            vals[bestPos] = -1.0e38f;
            ids[bestPos] = 256;
        }
        if (lane == step) {
            myTopVal = wV;
            myTopId = wI;
        }
    }

    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < 8 && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < 8) {
        const int safeId = (myTopId >= 0 && myTopId < 256) ? myTopId : lane;
        outIndex[size_t(row) * 8 + lane] = safeId;
        outScore[size_t(row) * 8 + lane] = (value / sum) * routeScale;
    }

    float gateScale = 1.0f;
    if (lane == 0) {
        const float rg = __ldg(&rowSrc[512]);
        gateScale = __frcp_rn(1.0f + __expf(-rg));
    }
    gateScale = __shfl_sync(0xffffffffu, gateScale, 0);

    const float4 g4 = __ldg(reinterpret_cast<const float4 *>(rowSrc + 256) + lane);
    const float4 u4 = __ldg(reinterpret_cast<const float4 *>(rowSrc + 384) + lane);
    auto swi = [gateScale](float x, float u) -> half {
        return __float2half_rn((x * __frcp_rn(1.0f + __expf(-x))) * u * gateScale);
    };
    const half2 h0 = make_half2(swi(g4.x, u4.x), swi(g4.y, u4.y));
    const half2 h1 = make_half2(swi(g4.z, u4.z), swi(g4.w, u4.w));
    *reinterpret_cast<uint2 *>(hidden + size_t(row) * 128 + lane * 4) =
        make_uint2(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
}
} // namespace
#endif

bool FastllmCudaQwen4FusedRouterSharedFp8(
        const fastllm::Data &input,
        fastllm::Data &routerWeight,
        fastllm::Data &gateUpWeight,
        fastllm::Data &downWeight,
        fastllm::Data &gateWeight,
        int topk, bool normTopk, float routeScale,
        fastllm::Data &outIndex, fastllm::Data &outScore,
        fastllm::Data &sharedOut,
        int sp5PushRouteDevice,
        bool *sp5RoutePushedOut) {
#if defined(USE_ROCM)
    return false;
#else
    using namespace fastllm;
    static const bool enabled = []() {
        const char *e = std::getenv("FASTLLM_SM75_FUSED_ROUTER_SHARED");
        return !(e && e[0] == '0');
    }();
    static const int tcMinRows = []() {
        const char *e = std::getenv("FASTLLM_SM75_FUSED_RS_TC_MIN_ROWS");
        if (e && e[0] != '\0') return std::atoi(e);
        return 16;
    }();
    if (!enabled || FastllmCudaRuntimeArch() != 75 || topk != 8 || !normTopk) return false;
    if (input.dataDevice != DataDevice::CUDA || input.dataType != DataType::FLOAT32 ||
        input.multiDeviceData || input.dims.size() != 2 || !input.cudaData) return false;
    const int rows = input.dims[0], hidden = input.dims[1];
    if (rows < 1 || rows > 64 || hidden != 2048) return false;
    if (routerWeight.dataDevice != DataDevice::CUDA || routerWeight.dataType != DataType::FLOAT16 ||
        routerWeight.multiDeviceData || !routerWeight.cudaData ||
        routerWeight.dims.size() != 2 || routerWeight.dims[0] != 256 || routerWeight.dims[1] != hidden) return false;
    if (gateUpWeight.dataDevice != DataDevice::CUDA || gateUpWeight.dataType != DataType::FP8_E4M3_BLOCK_128 ||
        gateUpWeight.multiDeviceData || !gateUpWeight.cudaData ||
        gateUpWeight.dims.size() != 2 || gateUpWeight.dims[0] != 256 || gateUpWeight.dims[1] != hidden) return false;
    if (downWeight.dataDevice != DataDevice::CUDA || downWeight.dataType != DataType::FP8_E4M3_BLOCK_128 ||
        downWeight.multiDeviceData || !downWeight.cudaData ||
        downWeight.dims.size() != 2 || downWeight.dims[0] != hidden || downWeight.dims[1] != 128) return false;
    if (gateWeight.dataDevice != DataDevice::CUDA || gateWeight.dataType != DataType::FLOAT16 ||
        gateWeight.multiDeviceData || !gateWeight.cudaData ||
        gateWeight.dims.size() != 2 || gateWeight.dims[0] != 1 || gateWeight.dims[1] != hidden) return false;
    if (((reinterpret_cast<uintptr_t>(input.cudaData) |
          reinterpret_cast<uintptr_t>(routerWeight.cudaData) |
          reinterpret_cast<uintptr_t>(gateWeight.cudaData)) & 15u) != 0u) return false;
    const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    for (const Data *d : {&routerWeight, &gateUpWeight, &downWeight, &gateWeight}) {
        const int dd = d->dataDeviceIds.empty() ? dev : d->dataDeviceIds[0];
        if (dd != dev) return false;
    }

    // Wave 4C-1a: Dual-FP16 Tensor Core (CUBLAS_COMPUTE_32F) path for rows >= 16 (C4/C8),
    // eliminating 3,084-CTA SIMT Tile4 weight re-reads and serial 48-row SharedDown loop.
#if !defined(CUDA_NO_TENSOR_CORE)
    if (tcMinRows > 0 && rows >= tcMinRows) {
        constexpr int kPackedRows = 520; // (256 + 256 + 1 + 7) & ~7
        const void *packedW = FastllmCudaLookupDualFp16Packed(
            dev, routerWeight.cudaData, gateUpWeight.cudaData, gateWeight.cudaData, nullptr, kPackedRows, hidden);
        const void *downDualW = FastllmCudaLookupDualFp16Weight(dev, downWeight.cudaData, hidden, 128);
        if (packedW && downDualW) {
            SplitKWorkspace scTc;
            const int inHalfFloats = (rows * hidden + 1) / 2;
            const int packedOutFloats = rows * kPackedRows;
            const int hidHalfFloats = (rows * 128 + 1) / 2;
            if (scTc.Prepare(1, 1, inHalfFloats + packedOutFloats + hidHalfFloats + 32)) {
                outIndex.dataType = DataType::INT32; outIndex.UpdateUnitSize();
                outIndex.dataDevice = DataDevice::CUDA; outIndex.dataDeviceIds = input.dataDeviceIds;
                outIndex.Resize({rows, 8}); outIndex.Allocate(false);
                outScore.dataType = DataType::FLOAT32; outScore.UpdateUnitSize();
                outScore.dataDevice = DataDevice::CUDA; outScore.dataDeviceIds = input.dataDeviceIds;
                outScore.Resize({rows, 8}); outScore.Allocate(false);
                sharedOut.dataType = DataType::FLOAT32; sharedOut.UpdateUnitSize();
                sharedOut.dataDevice = DataDevice::CUDA; sharedOut.dataDeviceIds = input.dataDeviceIds;
                sharedOut.Resize({rows, hidden}); sharedOut.Allocate(false);

                half *inHalfBuf = reinterpret_cast<half *>(scTc.partials);
                float *packedOutBuf = scTc.partials + ((inHalfFloats + 3) & ~3);
                half *hidHalfBuf = reinterpret_cast<half *>(packedOutBuf + ((packedOutFloats + 3) & ~3));
                cudaStream_t st = cudaStreamPerThread;
                const int n4 = (rows * hidden) >> 2;
                SharedPackedFloat2HalfVec4Kernel<<<(n4 + 255) / 256, 256, 0, st>>>(
                    static_cast<const float4 *>(input.cudaData),
                    reinterpret_cast<uint2 *>(inHalfBuf), n4);
                auto handle = getFastllmCublasHandle();
                const float alphaF = 1.0f, betaF = 0.0f;
                const cublasStatus_t st1 = cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    kPackedRows, rows, hidden, &alphaF,
                    packedW, CUDA_R_16F, hidden,
                    inHalfBuf, CUDA_R_16F, hidden,
                    &betaF, packedOutBuf, CUDA_R_32F, kPackedRows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st1 == CUBLAS_STATUS_SUCCESS) {
                    SharedPackedTop8SwigluWarp4Fp32Kernel<<<(rows + 3) / 4, 128, 0, st>>>(
                        packedOutBuf, kPackedRows,
                        static_cast<int32_t *>(outIndex.cudaData),
                        static_cast<float *>(outScore.cudaData),
                        hidHalfBuf, rows, routeScale);
                    if (sp5PushRouteDevice >= 0) {
                        if (FastllmCudaCustomPushRoute0to4(
                                outIndex.cudaData, outScore.cudaData, nullptr, nullptr, rows, sp5PushRouteDevice) &&
                            sp5RoutePushedOut) {
                            *sp5RoutePushedOut = true;
                        }
                    }
                    const cublasStatus_t st2 = cublasGemmEx(
                        handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        hidden, rows, 128, &alphaF,
                        downDualW, CUDA_R_16F, 128,
                        hidHalfBuf, CUDA_R_16F, 128,
                        &betaF, sharedOut.cudaData, CUDA_R_32F, hidden,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st2 == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess) {
                        return true;
                    }
                }
            }
        }
    }
#endif

    SplitKWorkspace sc;
    const int logitsCount = rows * 256;
    const int hiddenCount = rows * 128;
    const int gateCount = rows;
    if (!sc.Prepare(1, 1, logitsCount + hiddenCount + gateCount)) return false;
    float *logitsBuf = sc.partials;
    float *sharedHiddenBuf = logitsBuf + logitsCount;
    float *sharedGateBuf = sharedHiddenBuf + hiddenCount;

    outIndex.dataType = DataType::INT32; outIndex.UpdateUnitSize();
    outIndex.dataDevice = DataDevice::CUDA; outIndex.dataDeviceIds = input.dataDeviceIds;
    outIndex.Resize({rows, 8}); outIndex.Allocate(false);
    outScore.dataType = DataType::FLOAT32; outScore.UpdateUnitSize();
    outScore.dataDevice = DataDevice::CUDA; outScore.dataDeviceIds = input.dataDeviceIds;
    outScore.Resize({rows, 8}); outScore.Allocate(false);
    sharedOut.dataType = DataType::FLOAT32; sharedOut.UpdateUnitSize();
    sharedOut.dataDevice = DataDevice::CUDA; sharedOut.dataDeviceIds = input.dataDeviceIds;
    sharedOut.Resize({rows, hidden}); sharedOut.Allocate(false);

#define LAUNCH_FUSED_RS_SMALL(N) case N: \
    FastllmSm75FusedRouterSharedGateUpFp8Kernel<N><<<257, 64, 0, cudaStreamPerThread>>>( \
        static_cast<const float *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData), \
        static_cast<const uint8_t *>(gateUpWeight.cudaData), static_cast<const half *>(gateWeight.cudaData), \
        logitsBuf, sharedHiddenBuf, sharedGateBuf, hidden, 128); \
    FastllmSm75FusedSharedDownRouterTop8Fp8Kernel<N><<<(hidden >> 3) + N, 128, 0, cudaStreamPerThread>>>( \
        sharedHiddenBuf, static_cast<const uint8_t *>(downWeight.cudaData), sharedGateBuf, \
        static_cast<float *>(sharedOut.cudaData), logitsBuf, \
        static_cast<int32_t *>(outIndex.cudaData), static_cast<float *>(outScore.cudaData), \
        hidden, routeScale); \
    return cudaGetLastError() == cudaSuccess
#define LAUNCH_FUSED_RS_TILED(N) case N: \
    FastllmSm75FusedRouterSharedGateUpFp8Tile4Kernel<<<dim3(257, (N + 3) >> 2), 64, 0, cudaStreamPerThread>>>( \
        static_cast<const float *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData), \
        static_cast<const uint8_t *>(gateUpWeight.cudaData), static_cast<const half *>(gateWeight.cudaData), \
        logitsBuf, sharedHiddenBuf, sharedGateBuf, hidden, 128, N); \
    FastllmSm75FusedSharedDownRouterTop8Fp8Kernel<N><<<(hidden >> 3) + N, 128, 0, cudaStreamPerThread>>>( \
        sharedHiddenBuf, static_cast<const uint8_t *>(downWeight.cudaData), sharedGateBuf, \
        static_cast<float *>(sharedOut.cudaData), logitsBuf, \
        static_cast<int32_t *>(outIndex.cudaData), static_cast<float *>(outScore.cudaData), \
        hidden, routeScale); \
    return cudaGetLastError() == cudaSuccess
    switch (rows) {
        LAUNCH_FUSED_RS_SMALL(1); LAUNCH_FUSED_RS_SMALL(2); LAUNCH_FUSED_RS_SMALL(3); LAUNCH_FUSED_RS_SMALL(4);
        LAUNCH_FUSED_RS_SMALL(5); LAUNCH_FUSED_RS_SMALL(6); LAUNCH_FUSED_RS_SMALL(7);
        LAUNCH_FUSED_RS_TILED(8); LAUNCH_FUSED_RS_TILED(9); LAUNCH_FUSED_RS_TILED(10); LAUNCH_FUSED_RS_TILED(11);
        LAUNCH_FUSED_RS_TILED(12); LAUNCH_FUSED_RS_TILED(13); LAUNCH_FUSED_RS_TILED(14); LAUNCH_FUSED_RS_TILED(15);
        LAUNCH_FUSED_RS_TILED(16);
        default:
            FastllmSm75FusedRouterSharedGateUpFp8Tile4Kernel<<<dim3(257, (rows + 3) >> 2), 64, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input.cudaData), static_cast<const half *>(routerWeight.cudaData),
                static_cast<const uint8_t *>(gateUpWeight.cudaData), static_cast<const half *>(gateWeight.cudaData),
                logitsBuf, sharedHiddenBuf, sharedGateBuf, hidden, 128, rows);
            FastllmSm75FusedSharedDownRouterTop8Fp8Kernel<0><<<(hidden >> 3) + rows, 128, 0, cudaStreamPerThread>>>(
                sharedHiddenBuf, static_cast<const uint8_t *>(downWeight.cudaData), sharedGateBuf,
                static_cast<float *>(sharedOut.cudaData), logitsBuf,
                static_cast<int32_t *>(outIndex.cudaData), static_cast<float *>(outScore.cudaData),
                hidden, routeScale, rows);
            return cudaGetLastError() == cudaSuccess;
    }
#undef LAUNCH_FUSED_RS_SMALL
#undef LAUNCH_FUSED_RS_TILED
    return false;
#endif
}

bool FastllmCudaQwen4SharedExpert(
        const fastllm::Data &input, fastllm::Data &gateUpWeight,
        fastllm::Data &downWeight, fastllm::Data &gateWeight,
        fastllm::Data &gateUp, fastllm::Data &hidden,
        fastllm::Data &gate, fastllm::Data &output) {
    using namespace fastllm;
    if (input.dataDevice != DataDevice::CUDA ||
        input.dataType != DataType::FLOAT32 || input.multiDeviceData ||
        input.dims.empty() || input.dims.back() <= 0 ||
        downWeight.dims.size() != 2 || downWeight.dims[1] <= 0) {
        return false;
    }
    auto isContiguous = [](const Data &data) {
        if (data.dataType == DataType::DATA_GGUF_FORMAT) {
            return data.dims.size() == 2 && data.dims[0] > 0 && data.dims[1] > 0;
        }
        if (data.strides.size() != data.dims.size()) return false;
        uint64_t stride = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
            if (data.dims[i] <= 0 || data.strides[i] != stride) return false;
            stride *= data.dims[i];
        }
        return true;
    };
    const Data *operands[] = {&input, &gateUpWeight, &downWeight, &gateWeight};
    for (const Data *data : operands) {
        if (!isContiguous(*data)) return false;
    }
    const int inputWidth = input.dims.back();
    const int intermediate = downWeight.dims[1];
    // Vectorized loads require aligned row strides. Other layouts retain the
    // ordinary operators; no model-specific hidden or TP shard width is needed.
    if (inputWidth % 4 != 0 || intermediate % 4 != 0 ||
        downWeight.dims[0] != inputWidth ||
        gateUpWeight.dims != std::vector<int>({2 * intermediate, inputWidth}) ||
        gateWeight.dims != std::vector<int>({1, inputWidth})) return false;
    // These workspaces hold FP32 projections and probabilities. Leave other
    // output dtypes to the regular path rather than reuse a smaller allocation.
    for (const Data *workspace : {&gateUp, &hidden, &gate, &output}) {
        if (workspace->dataType != DataType::FLOAT32 || workspace->isFake ||
            workspace->multiDeviceData) {
            return false;
        }
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (gateUpWeight.dataType == DataType::FP8_E4M3 && downWeight.dataType == DataType::FP8_E4M3 &&
        (gateWeight.dataType == DataType::FP8_E4M3 || gateWeight.dataType == DataType::FLOAT16)) {
        if (TryFastllmCudaFp8SharedExpert(
                input, gateUpWeight, downWeight, gateWeight, gateUp, hidden, gate, output)) {
            return true;
        }
    }
#endif
    const uint64_t rows = input.Count(0) / inputWidth;
    const bool isGgufShared = (gateUpWeight.dataType == DataType::DATA_GGUF_FORMAT ||
                               downWeight.dataType == DataType::DATA_GGUF_FORMAT);
    const bool isFp8Shared = (gateUpWeight.dataType == DataType::FP8_E4M3_BLOCK_128 &&
                              downWeight.dataType == DataType::FP8_E4M3_BLOCK_128);
    // Keep rows<=7 on native GGUF MMVQ (saves bandwidth in small-batch decode);
    // at rows>=8 use TC (rows=8) or cuBLAS FP16 (rows 9..256) with lossless cached FP16 weights.
    const uint64_t sharedMinRows = 8;
    if (isGgufShared && rows < sharedMinRows) {
        return false;
    }
    if (isFp8Shared && (rows < 1 || rows > 8 || FastllmCudaRuntimeArch() != 75 ||
                        (inputWidth % 128) != 0 || intermediate != 128)) {
        return false;
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    const int sharedArch = FastllmCudaRuntimeArch();
    const bool sm75Shared = sharedArch == 75 && inputWidth == 2048 && intermediate == 256;
    const uint64_t sharedMaxRows = sharedArch >= 120 ? 64 : (sm75Shared ? 32 : 16);
    const uint64_t cublasCap = (FastllmCudaRuntimeArch() >= 80)
        ? std::max<uint64_t>(sharedMaxRows, SharedCublasMaxRows())
        : sharedMaxRows;
#else
    const uint64_t cublasCap = FastllmCudaRuntimeArch() >= 120 ? 64 : 16;
#endif
    if (rows < 1 || rows > cublasCap || input.cudaData == nullptr ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) != 0) {
        return false;
    }
    if (gateWeight.dataDevice != DataDevice::CUDA ||
        gateWeight.dataType != DataType::FLOAT16 || gateWeight.multiDeviceData ||
        gateWeight.cudaData == nullptr ||
        (reinterpret_cast<uintptr_t>(gateWeight.cudaData) & 7) != 0 ||
        gateWeight.dataDeviceIds != input.dataDeviceIds) {
        return false;
    }
    const int inputDev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    for (const Data *weight : {&gateUpWeight, &downWeight}) {
        const bool okType = (weight->dataType == DataType::FLOAT16) ||
                            (weight->dataType == DataType::FP8_E4M3_BLOCK_128 && isFp8Shared) ||
                            (weight->dataType == DataType::DATA_GGUF_FORMAT && rows >= sharedMinRows);
        const int wDev = weight->dataDeviceIds.empty() ? inputDev : weight->dataDeviceIds[0];
        if (weight->dataDevice != DataDevice::CUDA || !okType || weight->multiDeviceData ||
            weight->cudaData == nullptr || wDev != inputDev ||
            (weight->dataType == DataType::FLOAT16 &&
             (reinterpret_cast<uintptr_t>(weight->cudaData) & 7) != 0)) {
            return false;
        }
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    const half *gateUpFp16 = nullptr;
    const half *downFp16 = nullptr;
    if (isGgufShared) {
        if (FastllmCudaRuntimeArch() < 80) return false;
        const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
        if (!GetOrDequantSharedWeightFp16(dev, gateUpWeight, gateUpFp16) ||
            !GetOrDequantSharedWeightFp16(dev, downWeight, downFp16)) {
            return false;
        }
    } else if (!isFp8Shared) {
        gateUpFp16 = static_cast<const half *>(gateUpWeight.cudaData);
        downFp16 = static_cast<const half *>(downWeight.cudaData);
    }
#else
    if (isGgufShared || isFp8Shared) return false;
#endif
    Data *outputs[] = {&gateUp, &hidden, &gate, &output};
    const int widths[] = {2 * intermediate, intermediate, 1, inputWidth};
    for (int i = 0; i < 4; ++i) {
        outputs[i]->ToDevice(DataDevice::CUDA, input.dataDeviceIds, false);
        auto dims = input.dims;
        dims.back() = widths[i];
        outputs[i]->Resize(dims);
        outputs[i]->Allocate(false);
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (isFp8Shared && rows >= 1 && rows <= 8 && FastllmCudaRuntimeArch() == 75 &&
        (inputWidth % 128) == 0 && intermediate == 128 &&
        ((reinterpret_cast<uintptr_t>(input.cudaData) |
          reinterpret_cast<uintptr_t>(gateWeight.cudaData)) & 15) == 0) {
#define LAUNCH_SM75_SHARED_FP8(N) case N: \
        FastllmSm75SharedGateUpSwigluSplitK2Fp8Kernel<N><<<intermediate + 1, 64, 0, cudaStreamPerThread>>>( \
            (const float *)input.cudaData, (const uint8_t *)gateUpWeight.cudaData, \
            (const half *)gateWeight.cudaData, (float *)hidden.cudaData, (float *)gate.cudaData, \
            inputWidth, intermediate); \
        FastllmSm75SharedDownSigmoidHalfWarp128Fp8Kernel<N><<<inputWidth / 8, 128, 0, cudaStreamPerThread>>>( \
            (const float *)hidden.cudaData, (const uint8_t *)downWeight.cudaData, \
            (const float *)gate.cudaData, (float *)output.cudaData, inputWidth); \
        return cudaGetLastError() == cudaSuccess
        switch (rows) {
            LAUNCH_SM75_SHARED_FP8(1); LAUNCH_SM75_SHARED_FP8(2); LAUNCH_SM75_SHARED_FP8(3);
            LAUNCH_SM75_SHARED_FP8(4); LAUNCH_SM75_SHARED_FP8(5); LAUNCH_SM75_SHARED_FP8(6);
            LAUNCH_SM75_SHARED_FP8(7); LAUNCH_SM75_SHARED_FP8(8);
        }
#undef LAUNCH_SM75_SHARED_FP8
    }
    if (isFp8Shared) return false;
    if (rows >= sharedMinRows && rows <= sharedMaxRows && FastllmCudaRuntimeArch() >= 75 &&
        inputWidth >= 1024 && (inputWidth % 128) == 0 && (intermediate % 64) == 0 &&
        ((reinterpret_cast<uintptr_t>(gateUpFp16) |
          reinterpret_cast<uintptr_t>(downFp16) |
          reinterpret_cast<uintptr_t>(gateWeight.cudaData)) & 15) == 0) {
        if (FastllmCudaRuntimeArch() == 75) {
            static std::atomic<uint64_t> sharedCarveoutMask{0};
            const int dev = FastllmCudaGetDevice();
            if (dev >= 0 && dev < 64 && !(sharedCarveoutMask.load(std::memory_order_relaxed) & (1ULL << dev))) {
                auto setMax = [](const void *fn) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        cudaGetLastError();
                    }
                };
                setMax((const void*)FastllmQwen4SharedTCKernel<float, half, 8, true, false>);
                setMax((const void*)FastllmQwen4SharedTCKernel<half, float, 4, false, true>);
                setMax((const void*)FastllmQwen4SharedTC16Kernel<float, half, 8, true, false>);
                setMax((const void*)FastllmQwen4SharedTC16Kernel<half, float, 4, false, true>);
                setMax((const void*)FastllmGemmFp32Fp16RouterTCKernel<4, 4, 1, 8, false>);
                setMax((const void*)FastllmGemmFp32Fp16RouterTC16Kernel<4, 4, 1, 8, false>);
                sharedCarveoutMask.fetch_or(1ULL << dev, std::memory_order_relaxed);
            }
        }
        if (rows <= 16 && FastllmCudaRuntimeArch() >= 120) {
            const unsigned nTiles8 = (unsigned)((rows + 7) / 8);
            FastllmQwen4SharedTCKernel<float, half, 8, true, false>
                <<<dim3((2 * intermediate) / 16 + 1, nTiles8), 256, 0, cudaStreamPerThread>>>(
                    (const float *)input.cudaData, gateUpFp16,
                    (half *)gateUp.cudaData, (const half *)gateWeight.cudaData,
                    (float *)gate.cudaData, (int)rows, inputWidth, 2 * intermediate);
            SharedSwigluToHalf<<<dim3((intermediate + 255) / 256, (unsigned)rows), 256, 0, cudaStreamPerThread>>>(
                (const half *)gateUp.cudaData, (half *)hidden.cudaData, intermediate);
            if (rows <= 8) {
                FastllmQwen4SharedDownDirectKernel<8, 1>
                    <<<dim3(inputWidth / 16, 1), dim3(32, 1, 8), 0, cudaStreamPerThread>>>(
                        (const half *)hidden.cudaData, downFp16,
                        (float *)output.cudaData, (const float *)gate.cudaData,
                        (int)rows, intermediate, inputWidth);
            } else {
                FastllmQwen4SharedDownDirectKernel<8, 2>
                    <<<dim3(inputWidth / 16, 1), dim3(32, 1, 8), 0, cudaStreamPerThread>>>(
                        (const half *)hidden.cudaData, downFp16,
                        (float *)output.cudaData, (const float *)gate.cudaData,
                        (int)rows, intermediate, inputWidth);
            }
            return true;
        } else if (rows > 16 && rows <= 64 && FastllmCudaRuntimeArch() >= 120 &&
                   input.cudaData != output.cudaData && (inputWidth % 4) == 0) {
            // On SM120, rows=17..64 avoids the 2-wave grid.y=2 weight reload in SharedTC16Kernel
            // via fused FP32->FP16+gate and FP32-accumulate cuBLAS Tensor Core GEMMs.
            const int nRows = static_cast<int>(rows);
            FastllmQwen4SharedF32ToF16GateKernel<<<dim3(1, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
                (const float *)input.cudaData, (half *)output.cudaData,
                (const half *)gateWeight.cudaData, (float *)gate.cudaData, inputWidth);
            auto handle = getFastllmCublasHandle();
            const float alphaF = 1.0f, betaF = 0.0f;
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             2 * intermediate, nRows, inputWidth, &alphaF,
                             gateUpFp16, CUDA_R_16F, inputWidth,
                             output.cudaData, CUDA_R_16F, inputWidth,
                             &betaF, gateUp.cudaData, CUDA_R_16F, 2 * intermediate,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
                SharedSwigluToHalf<<<dim3((intermediate + 255) / 256, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
                    (const half *)gateUp.cudaData, (half *)hidden.cudaData, intermediate);
                if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 inputWidth, nRows, intermediate, &alphaF,
                                 downFp16, CUDA_R_16F, intermediate,
                                 hidden.cudaData, CUDA_R_16F, intermediate,
                                 &betaF, output.cudaData, CUDA_R_32F, inputWidth,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
                    const int width2 = inputWidth / 2;
                    SharedSigmoidMulFloat2Kernel<<<dim3((width2 + 255) / 256, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
                        (float2 *)output.cudaData, (const float *)gate.cudaData, width2);
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            const unsigned nTiles = (unsigned)((rows + 15) / 16);
            FastllmQwen4SharedTC16Kernel<float, half, 8, true, false>
                <<<dim3((2 * intermediate) / 16 + 1, nTiles), 256, 0, cudaStreamPerThread>>>(
                    (const float *)input.cudaData, gateUpFp16,
                    (half *)gateUp.cudaData, (const half *)gateWeight.cudaData,
                    (float *)gate.cudaData, (int)rows, inputWidth, 2 * intermediate);
            SharedSwigluToHalf<<<dim3((intermediate + 255) / 256, (unsigned)rows), 256, 0, cudaStreamPerThread>>>(
                (const half *)gateUp.cudaData, (half *)hidden.cudaData, intermediate);
            FastllmQwen4SharedTC16Kernel<half, float, 4, false, true>
                <<<dim3(inputWidth / 16, nTiles), 128, 0, cudaStreamPerThread>>>(
                    (const half *)hidden.cudaData, downFp16,
                    (float *)output.cudaData, nullptr, (float *)gate.cudaData,
                    (int)rows, intermediate, inputWidth);
            return true;
        } else {
            const unsigned nTiles = (unsigned)((rows + 15) / 16);
            FastllmQwen4SharedTC16Kernel<float, half, 8, true, false>
                <<<dim3((2 * intermediate) / 16 + 1, nTiles), 256, 0, cudaStreamPerThread>>>(
                    (const float *)input.cudaData, gateUpFp16,
                    (half *)gateUp.cudaData, (const half *)gateWeight.cudaData,
                    (float *)gate.cudaData, (int)rows, inputWidth, 2 * intermediate);
            SharedSwigluToHalf<<<dim3((intermediate + 255) / 256, (unsigned)rows), 256, 0, cudaStreamPerThread>>>(
                (const half *)gateUp.cudaData, (half *)hidden.cudaData, intermediate);
            FastllmQwen4SharedTC16Kernel<half, float, 4, false, true>
                <<<dim3(inputWidth / 16, nTiles), 128, 0, cudaStreamPerThread>>>(
                    (const half *)hidden.cudaData, downFp16,
                    (float *)output.cudaData, nullptr, (float *)gate.cudaData,
                    (int)rows, intermediate, inputWidth);
            return true;
        }
    }
    if (rows > sharedMaxRows && rows <= cublasCap && FastllmCudaRuntimeArch() >= 80 &&
        input.cudaData != output.cudaData && (inputWidth % 2) == 0) {
        const int nRows = static_cast<int>(rows);
        const int totalIn = nRows * inputWidth;
        // output is [rows, inputWidth] FP32 (4B/elem); use it temporarily for FP16 input (2B/elem) before down GEMM.
        if (sharedArch == 120 && inputWidth == 2048 && intermediate == 512 && rows <= 256) {
            FastllmQwen4SharedF32ToF16GateKernel<true><<<dim3(1, nRows), 256, 0, cudaStreamPerThread>>>(
                (const float *)input.cudaData, (half *)output.cudaData,
                (const half *)gateWeight.cudaData, (float *)gate.cudaData, inputWidth);
        } else {
            FastllmCudaFloat2HalfKernel<<<(totalIn + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                (float *)input.cudaData, (half *)output.cudaData, totalIn);
            if (!FastllmCudaFp32HalfMatMulFloat32(
                    input.cudaData, gateWeight.cudaData, gate.cudaData, nRows, inputWidth, 1)) {
                return false;
            }
        }
        auto handle = getFastllmCublasHandle();
        const half alphaH = __float2half_rn(1.0f), betaH = __float2half_rn(0.0f);
        const float alphaF = 1.0f, betaF = 0.0f;
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         2 * intermediate, nRows, inputWidth, &alphaH,
                         gateUpFp16, CUDA_R_16F, inputWidth,
                         output.cudaData, CUDA_R_16F, inputWidth,
                         &betaH, gateUp.cudaData, CUDA_R_16F, 2 * intermediate,
                         CUDA_R_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        SharedSwigluToHalf<<<dim3((intermediate + 255) / 256, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
            (const half *)gateUp.cudaData, (half *)hidden.cudaData, intermediate);
        if (size_t(2 * intermediate) * sizeof(float) >= size_t(inputWidth) * sizeof(half)) {
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             inputWidth, nRows, intermediate, &alphaH,
                             downFp16, CUDA_R_16F, intermediate,
                             hidden.cudaData, CUDA_R_16F, intermediate,
                             &betaH, gateUp.cudaData, CUDA_R_16F, inputWidth,
                             CUDA_R_16F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            const int width2 = inputWidth / 2;
            SharedSigmoidHalf2ToFloat2Kernel<<<dim3((width2 + 255) / 256, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
                (const half2 *)gateUp.cudaData, (const float *)gate.cudaData,
                (float2 *)output.cudaData, width2);
        } else {
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             inputWidth, nRows, intermediate, &alphaF,
                             downFp16, CUDA_R_16F, intermediate,
                             hidden.cudaData, CUDA_R_16F, intermediate,
                             &betaF, output.cudaData, CUDA_R_32F, inputWidth,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            const int width2 = inputWidth / 2;
            SharedSigmoidMulFloat2Kernel<<<dim3((width2 + 255) / 256, (unsigned)nRows), 256, 0, cudaStreamPerThread>>>(
                (float2 *)output.cudaData, (const float *)gate.cudaData, width2);
        }
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (rows > 8) return false;
#if !defined(USE_ROCM)
    if (rows >= 2 && FastllmCudaRuntimeArch() == 120 && (inputWidth % 256) == 0 && (intermediate % 256) == 0 &&
        ((uintptr_t(input.cudaData) | uintptr_t(gateUpWeight.cudaData) | uintptr_t(gateWeight.cudaData) |
          uintptr_t(downWeight.cudaData)) & 15) == 0) {
        auto launchSe = [&](auto nTag) -> bool {
            constexpr int N = decltype(nTag)::value;
            const int guK = 2 * intermediate;
            if constexpr (N <= 4) {
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 2, 1, true, false>
                    <<<(guK + 1 + 1) / 2, 32, 0, cudaStreamPerThread>>>(
                        (const float *)input.cudaData, (const half *)gateUpWeight.cudaData,
                        (float *)gateUp.cudaData, nullptr, inputWidth, guK,
                        (const half *)gateWeight.cudaData, (float *)gate.cudaData);
                FastllmCudaSwiglu(gateUp, hidden);
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 1, 4, false, true>
                    <<<(inputWidth + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                        (const float *)hidden.cudaData, (const half *)downWeight.cudaData,
                        (float *)output.cudaData, nullptr, intermediate, inputWidth,
                        nullptr, nullptr, (const float *)gate.cudaData);
            } else {
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 2, 1, true, false>
                    <<<(guK + 1 + 1) / 2, 32, 0, cudaStreamPerThread>>>(
                        (const float *)input.cudaData, (const half *)gateUpWeight.cudaData,
                        (float *)gateUp.cudaData, nullptr, inputWidth, guK,
                        (const half *)gateWeight.cudaData, (float *)gate.cudaData);
                FastllmCudaSwiglu(gateUp, hidden);
                FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 2, 2, false, true>
                    <<<(inputWidth + 3) / 4, 64, 0, cudaStreamPerThread>>>(
                        (const float *)hidden.cudaData, (const half *)downWeight.cudaData,
                        (float *)output.cudaData, nullptr, intermediate, inputWidth,
                        nullptr, nullptr, (const float *)gate.cudaData);
            }
            return cudaGetLastError() == cudaSuccess;
        };
        switch (rows) {
            case 1: return launchSe(std::integral_constant<int, 1>{});
            case 2: return launchSe(std::integral_constant<int, 2>{});
            case 3: return launchSe(std::integral_constant<int, 3>{});
            case 4: return launchSe(std::integral_constant<int, 4>{});
            case 5: return launchSe(std::integral_constant<int, 5>{});
            case 6: return launchSe(std::integral_constant<int, 6>{});
            case 7: return launchSe(std::integral_constant<int, 7>{});
            case 8: return launchSe(std::integral_constant<int, 8>{});
        }
    }
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (rows >= 1 && rows <= 7 && FastllmCudaRuntimeArch() == 75 &&
        !isGgufShared && (inputWidth % 256) == 0 && (intermediate % 128) == 0 &&
        ((reinterpret_cast<uintptr_t>(input.cudaData) |
          reinterpret_cast<uintptr_t>(gateUpFp16) |
          reinterpret_cast<uintptr_t>(downFp16) |
          reinterpret_cast<uintptr_t>(gateWeight.cudaData)) & 15) == 0) {
        const int guGrid = (intermediate + 1 + 3) / 4;
        const int dnGrid = (inputWidth + 3) / 4;
        const bool useFastShared = (rows >= 1 && (inputWidth % 512) == 0 && intermediate == 128);
#define LAUNCH_SM75_SHARED(N) case N: \
        if (useFastShared) { \
            FastllmSm75SharedGateUpSwigluSplitK2Kernel<N><<<intermediate + 1, 64, 0, cudaStreamPerThread>>>( \
                (const float *)input.cudaData, gateUpFp16, (const half *)gateWeight.cudaData, \
                (float *)hidden.cudaData, (float *)gate.cudaData, inputWidth, intermediate); \
            FastllmSm75SharedDownSigmoidHalfWarp128Kernel<N><<<inputWidth / 8, 128, 0, cudaStreamPerThread>>>( \
                (const float *)hidden.cudaData, downFp16, (const float *)gate.cudaData, \
                (float *)output.cudaData, inputWidth); \
        } else { \
            FastllmSm75SharedGateUpSwigluKernel<N><<<guGrid, 128, 0, cudaStreamPerThread>>>( \
                (const float *)input.cudaData, gateUpFp16, (const half *)gateWeight.cudaData, \
                (float *)hidden.cudaData, (float *)gate.cudaData, inputWidth, intermediate); \
            FastllmSm75SharedDownSigmoidKernel<N><<<dnGrid, 128, 0, cudaStreamPerThread>>>( \
                (const float *)hidden.cudaData, downFp16, (const float *)gate.cudaData, \
                (float *)output.cudaData, intermediate, inputWidth); \
        } \
        return cudaGetLastError() == cudaSuccess
        switch (rows) {
            LAUNCH_SM75_SHARED(1); LAUNCH_SM75_SHARED(2); LAUNCH_SM75_SHARED(3);
            LAUNCH_SM75_SHARED(4); LAUNCH_SM75_SHARED(5); LAUNCH_SM75_SHARED(6);
            LAUNCH_SM75_SHARED(7);
        }
#undef LAUNCH_SM75_SHARED
    }
#endif
    if (rows > 7) return false;
#define LAUNCH_PROJECT(N) case N: \
        if (N == 1 && inputWidth == 2560 && 2 * intermediate >= 1024) { \
            FastllmGemvFp32Fp16M2560WarpRowsKernel<true> \
                <<<(2 * intermediate + 4) / 4, 128>>>((float *)input.cudaData, \
                    (half *)gateUpWeight.cudaData, (float *)gateUp.cudaData, \
                    nullptr, 2 * intermediate, \
                    (half *)gateWeight.cudaData, (float *)gate.cudaData); \
        } else if (inputWidth == 2560) { \
            FastllmGemvFp32Fp16Kernel2MultiRow<256, N, 2560, true> \
                <<<2 * intermediate + 1, 256>>>((float *)input.cudaData, \
                    (half *)gateUpWeight.cudaData, (float *)gateUp.cudaData, \
                    nullptr, inputWidth, 2 * intermediate, \
                    (half *)gateWeight.cudaData, (float *)gate.cudaData); \
        } else if (N == 1 && inputWidth <= 512 && inputWidth != 320) { \
            FastllmGemvFp32Fp16Kernel2MultiRow<128, N, 0, true> \
                <<<2 * intermediate + 1, 128>>>((float *)input.cudaData, \
                    (half *)gateUpWeight.cudaData, (float *)gateUp.cudaData, \
                    nullptr, inputWidth, 2 * intermediate, \
                    (half *)gateWeight.cudaData, (float *)gate.cudaData); \
        } else { \
            FastllmGemvFp32Fp16Kernel2MultiRow<256, N, 0, true> \
                <<<2 * intermediate + 1, 256>>>((float *)input.cudaData, \
                    (half *)gateUpWeight.cudaData, (float *)gateUp.cudaData, \
                    nullptr, inputWidth, 2 * intermediate, \
                    (half *)gateWeight.cudaData, (float *)gate.cudaData); \
        } break
    switch (rows) {
        LAUNCH_PROJECT(1); LAUNCH_PROJECT(2); LAUNCH_PROJECT(3);
        LAUNCH_PROJECT(4); LAUNCH_PROJECT(5); LAUNCH_PROJECT(6);
        LAUNCH_PROJECT(7);
    }
#undef LAUNCH_PROJECT
    FastllmCudaSwiglu(gateUp, hidden);
#define LAUNCH_DOWN(N) case N: \
        LaunchFastllmGemmFp32Fp16SmallRows<N, true>( \
            (float *)hidden.cudaData, (half *)downWeight.cudaData, \
            (float *)output.cudaData, nullptr, intermediate, inputWidth, \
            (float *)gate.cudaData); break
    switch (rows) {
        LAUNCH_DOWN(1); LAUNCH_DOWN(2); LAUNCH_DOWN(3);
        LAUNCH_DOWN(4); LAUNCH_DOWN(5); LAUNCH_DOWN(6);
        LAUNCH_DOWN(7);
    }
#undef LAUNCH_DOWN
    return true;
}

#ifndef USE_ROCM
#ifndef CUDA_NO_TENSOR_CORE
namespace {
__global__ __launch_bounds__(128)
void FastllmGemvFp16N1Kernel(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        half * __restrict__ output,
        int n, int m) {
    const int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(input + size_t(row) * m);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);
    const int m8 = m >> 3;
    float acc = 0.0f;
    for (int i = lane; i < m8; i += 32) {
        const uint4 xv = x4[i];
        const uint4 wv = __ldg(w4 + i);
        const half2 *xh = reinterpret_cast<const half2 *>(&xv);
        const half2 *wh = reinterpret_cast<const half2 *>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __half22float2(xh[j]);
            const float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) output[row] = __float2half_rn(acc);
}

__global__ void SharedSwigluToHalf(const half *gateUp, half *hidden, int width) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) {
        const half *gate = gateUp + size_t(row) * 2 * width;
        const float x = __half2float(gate[col]);
        hidden[size_t(row) * width + col] =
            __float2half_rz((x / (1.0f + expf(-x))) * __half2float(gate[width + col]));
    }
}

__global__ __launch_bounds__(256)
void SharedSwigluToHalfVec8Kernel(const half * __restrict__ gateUp, half * __restrict__ hidden,
                                  int rows, int width) {
    const int w8 = width >> 3;
    const size_t total = size_t(rows) * w8;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t row = idx / w8;
    const int c8 = static_cast<int>(idx - row * w8);
    const uint4 *g4 = reinterpret_cast<const uint4 *>(gateUp + row * size_t(2 * width));
    const uint4 gv = g4[c8];
    const uint4 uv = g4[w8 + c8];
    const half2 *gh = reinterpret_cast<const half2 *>(&gv);
    const half2 *uh = reinterpret_cast<const half2 *>(&uv);
    uint4 outv;
    half2 *oh = reinterpret_cast<half2 *>(&outv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 g = __half22float2(gh[j]);
        const float2 u = __half22float2(uh[j]);
        const float y0 = (g.x / (1.0f + expf(-g.x))) * u.x;
        const float y1 = (g.y / (1.0f + expf(-g.y))) * u.y;
        oh[j] = __halves2half2(__float2half_rz(y0), __float2half_rz(y1));
    }
    reinterpret_cast<uint4 *>(hidden)[idx] = outv;
}

__global__ void SharedGateToFloat(const half2 *down, const half *gate, float2 *out, int pairs) {
    const int row = blockIdx.y;
    __shared__ float probability;
    if (threadIdx.x == 0) probability = 1.0 / (1.0 + expf(-__half2float(gate[row])));
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < pairs) {
        const int i = row * pairs + col;
        const float2 value = __half22float2(down[i]);
        out[i] = {value.x * probability, value.y * probability};
    }
}

__global__ void SharedGateToHalf(const half2 *down, const half *gate, half2 *out, int pairs) {
    const int row = blockIdx.y;
    __shared__ float probability;
    if (threadIdx.x == 0) probability = 1.0f / (1.0f + expf(-__half2float(gate[row])));
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < pairs) {
        const int i = row * pairs + col;
        const float2 value = __half22float2(down[i]);
        out[i] = __floats2half2_rn(value.x * probability, value.y * probability);
    }
}

// M12C-2: 16-byte vectorized SharedGateToHalf (1 CTA/row, 256 threads, uint4 loads/stores).
__global__ void SharedGateToHalfVec8(const uint4 * __restrict__ down, const half * __restrict__ gate,
                                     uint4 * __restrict__ out, int vec8PerRow) {
    const int row = blockIdx.x;
    const float p = 1.0f / (1.0f + __expf(-__half2float(__ldg(&gate[row]))));
    const half2 hp = __float2half2_rn(p);
    const size_t base = size_t(row) * vec8PerRow;
    for (int c = threadIdx.x; c < vec8PerRow; c += blockDim.x) {
        union { uint4 u4; half2 h2[4]; } v;
        v.u4 = __ldg(&down[base + c]);
#pragma unroll
        for (int k = 0; k < 4; ++k) v.h2[k] = __hmul2(v.h2[k], hp);
        out[base + c] = v.u4;
    }
}

// M12C-2: High-occupancy 4-row/CTA HyperInject4 kernel replacing 16-CTA cutlass::Kernel2 ([rows, inner] x [4, inner]^T).
__global__ void FastllmSm75HyperInject4Kernel(
        const half * __restrict__ act, const half * __restrict__ injectW,
        half * __restrict__ gateOut, int rows, int inner) {
    const int rBase = blockIdx.x * 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec8 = inner >> 3;
    const uint4 *w0 = reinterpret_cast<const uint4 *>(injectW);
    const uint4 *w1 = reinterpret_cast<const uint4 *>(injectW + size_t(inner));
    const uint4 *w2 = reinterpret_cast<const uint4 *>(injectW + size_t(inner) * 2);
    const uint4 *w3 = reinterpret_cast<const uint4 *>(injectW + size_t(inner) * 3);
    const uint4 *a0 = (rBase + 0 < rows) ? reinterpret_cast<const uint4 *>(act + size_t(rBase + 0) * inner) : nullptr;
    const uint4 *a1 = (rBase + 1 < rows) ? reinterpret_cast<const uint4 *>(act + size_t(rBase + 1) * inner) : nullptr;
    const uint4 *a2 = (rBase + 2 < rows) ? reinterpret_cast<const uint4 *>(act + size_t(rBase + 2) * inner) : nullptr;
    const uint4 *a3 = (rBase + 3 < rows) ? reinterpret_cast<const uint4 *>(act + size_t(rBase + 3) * inner) : nullptr;

    float acc[4][4] = {};
    auto dot8 = [](uint4 av, uint4 wv) -> float {
        const half2 *ah = reinterpret_cast<const half2 *>(&av);
        const half2 *wh = reinterpret_cast<const half2 *>(&wv);
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 af = __half22float2(ah[k]);
            const float2 wf = __half22float2(wh[k]);
            s = fmaf(af.x, wf.x, fmaf(af.y, wf.y, s));
        }
        return s;
    };
    for (int c = tid; c < vec8; c += 256) {
        const uint4 wv0 = __ldg(&w0[c]);
        const uint4 wv1 = __ldg(&w1[c]);
        const uint4 wv2 = __ldg(&w2[c]);
        const uint4 wv3 = __ldg(&w3[c]);
        if (a0) {
            const uint4 av = __ldg(&a0[c]);
            acc[0][0] += dot8(av, wv0); acc[0][1] += dot8(av, wv1);
            acc[0][2] += dot8(av, wv2); acc[0][3] += dot8(av, wv3);
        }
        if (a1) {
            const uint4 av = __ldg(&a1[c]);
            acc[1][0] += dot8(av, wv0); acc[1][1] += dot8(av, wv1);
            acc[1][2] += dot8(av, wv2); acc[1][3] += dot8(av, wv3);
        }
        if (a2) {
            const uint4 av = __ldg(&a2[c]);
            acc[2][0] += dot8(av, wv0); acc[2][1] += dot8(av, wv1);
            acc[2][2] += dot8(av, wv2); acc[2][3] += dot8(av, wv3);
        }
        if (a3) {
            const uint4 av = __ldg(&a3[c]);
            acc[3][0] += dot8(av, wv0); acc[3][1] += dot8(av, wv1);
            acc[3][2] += dot8(av, wv2); acc[3][3] += dot8(av, wv3);
        }
    }
    __shared__ float sWarp[8][16];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float v = acc[r][g];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) sWarp[warp][r * 4 + g] = v;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int r = tid >> 2;
        const int g = tid & 3;
        if (rBase + r < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sWarp[w][tid];
            gateOut[size_t(rBase + r) * 4 + g] = __float2half_rn(sum);
        }
    }
}

__global__ void FastllmFloat2HalfVec4Kernel(const float4 * __restrict__ src, uint2 * __restrict__ dst, int nVec4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nVec4) {
        float4 v = __ldg(&src[i]);
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        dst[i] = make_uint2(*reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
    }
}

__global__ void FastllmHalf2FloatVec4Kernel(const uint2 * __restrict__ src, float4 * __restrict__ dst, int nVec4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nVec4) {
        uint2 raw = __ldg(&src[i]);
        float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
        dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

template <bool FuseGateScale = false>
__global__ void SharedPackedUnpackSwigluKernel(
        const half * __restrict__ packedOut, int packedStride,
        float * __restrict__ routerLogits, int experts,
        half * __restrict__ hidden, int inner,
        half * __restrict__ scalarOut, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const half *rowSrc = packedOut + size_t(row) * packedStride;
    for (int col = tid; col < experts; col += blockDim.x) {
        routerLogits[size_t(row) * experts + col] = __half2float(rowSrc[col]);
    }
    const half rawGate = rowSrc[experts + 2 * inner];
    const float gateScale = FuseGateScale ? (1.0f / (1.0f + __expf(-__half2float(rawGate)))) : 1.0f;
    const half *gatePtr = rowSrc + experts;
    const half *upPtr = gatePtr + inner;
    for (int col = tid; col < inner; col += blockDim.x) {
        const float x = __half2float(gatePtr[col]);
        const float val = (x / (1.0f + __expf(-x))) * __half2float(upPtr[col]);
        hidden[size_t(row) * inner + col] = __float2half_rz(FuseGateScale ? (val * gateScale) : val);
    }
    if (!FuseGateScale && tid == 0) {
        scalarOut[row] = rawGate;
    }
}

// Wave 2a-clean: 4-warp/CTA vectorized SharedPacked Top-8 Router + SwiGLU kernel (experts==256, inner==128, topk==8).
// Eliminates 671 MB/chunk FP32 routerLogits HBM write+read, 80 SelectMoEExperts launches, 256x redundant gate expf, and scalar 2B IO!
__global__ __launch_bounds__(128) void SharedPackedTop8SwigluWarp4Kernel(
        const half * __restrict__ packedOut, int packedStride,
        int32_t * __restrict__ outIndex, float * __restrict__ outScore,
        half * __restrict__ hidden, int rows, float routeScale) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const half *rowSrc = packedOut + size_t(row) * packedStride;

    // Wave 3B: Bit-exact order-preserving uint32_t FP16 Top-8 sort (halves regs 16->8, shfls 80->40, avoids 256 FP16->FP32 casts!).
    auto packKey16 = [](uint16_t h, int eid) -> uint32_t {
        if ((h & 0x7FFFu) >= 0x7C00u) return (1u << 8) | uint32_t(255 - eid); // NaN/Inf -> sentinel < any finite half
        if (h == 0x8000u) h = 0u; // normalize -0.0 to +0.0
        const uint32_t ord = uint32_t(h) ^ ((h & 0x8000u) ? 0xFFFFu : 0x8000u);
        return (ord << 8) | uint32_t(255 - eid);
    };
    auto unpackVal16 = [](uint32_t key) -> float {
        const uint32_t ord = key >> 8;
        if (ord <= 1u) return -1.0e38f;
        const uint16_t h = static_cast<uint16_t>(ord ^ ((ord & 0x8000u) ? 0x8000u : 0xFFFFu));
        return __half2float(__ushort_as_half(h));
    };

    const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(rowSrc) + lane);
    const int base = lane * 8;
    uint32_t k0 = packKey16(uint16_t(raw.x & 0xFFFFu), base + 0);
    uint32_t k1 = packKey16(uint16_t(raw.x >> 16),     base + 1);
    uint32_t k2 = packKey16(uint16_t(raw.y & 0xFFFFu), base + 2);
    uint32_t k3 = packKey16(uint16_t(raw.y >> 16),     base + 3);
    uint32_t k4 = packKey16(uint16_t(raw.z & 0xFFFFu), base + 4);
    uint32_t k5 = packKey16(uint16_t(raw.z >> 16),     base + 5);
    uint32_t k6 = packKey16(uint16_t(raw.w & 0xFFFFu), base + 6);
    uint32_t k7 = packKey16(uint16_t(raw.w >> 16),     base + 7);

    auto cswap = [](uint32_t &a, uint32_t &b) {
        const uint32_t hi = a > b ? a : b;
        const uint32_t lo = a > b ? b : a;
        a = hi; b = lo;
    };
    cswap(k0, k1); cswap(k2, k3); cswap(k4, k5); cswap(k6, k7);
    cswap(k0, k2); cswap(k1, k3); cswap(k4, k6); cswap(k5, k7);
    cswap(k1, k2); cswap(k5, k6); cswap(k0, k4); cswap(k3, k7);
    cswap(k1, k5); cswap(k2, k6);
    cswap(k1, k4); cswap(k3, k6);
    cswap(k2, k4); cswap(k3, k5);
    cswap(k3, k4);

    float myTopVal = -1.0e38f;
    int myTopId = 256;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint32_t wK = k0;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const uint32_t oK = __shfl_xor_sync(0xffffffffu, wK, d);
            if (oK > wK) wK = oK;
        }
        if (k0 == wK) {
            k0 = k1; k1 = k2; k2 = k3; k3 = k4;
            k4 = k5; k5 = k6; k6 = k7; k7 = 0u;
        }
        if (lane == step) {
            myTopVal = unpackVal16(wK);
            myTopId = 255 - int(wK & 0xFFu);
        }
    }

    const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
    const float value = (lane < 8 && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
    float sum = value;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
    if (lane < 8) {
        const int safeId = (myTopId >= 0 && myTopId < 256) ? myTopId : lane;
        outIndex[size_t(row) * 8 + lane] = safeId;
        outScore[size_t(row) * 8 + lane] = (value / sum) * routeScale;
    }

    // Shared Expert SwiGLU * sigmoid(rawGate): 1 expf per warp + vectorized uint2 (4 halves/lane = 128 cols)!
    float gateScale = 1.0f;
    if (lane == 0) {
        const float rg = __half2float(__ldg(&rowSrc[512]));
        gateScale = __frcp_rn(1.0f + __expf(-rg));
    }
    gateScale = __shfl_sync(0xffffffffu, gateScale, 0);

    const uint2 gRaw = __ldg(reinterpret_cast<const uint2 *>(rowSrc + 256) + lane);
    const uint2 uRaw = __ldg(reinterpret_cast<const uint2 *>(rowSrc + 384) + lane);
    const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&gRaw.x));
    const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&gRaw.y));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2 *>(&uRaw.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2 *>(&uRaw.y));
    auto swi = [gateScale](float x, float u) -> half {
        return __float2half_rz((x * __frcp_rn(1.0f + __expf(-x))) * u * gateScale);
    };
    union { half2 h2[2]; uint2 u2; } outP;
    outP.h2[0] = __halves2half2(swi(g0.x, u0.x), swi(g0.y, u0.y));
    outP.h2[1] = __halves2half2(swi(g1.x, u1.x), swi(g1.y, u1.y));
    reinterpret_cast<uint2 *>(hidden + size_t(row) * 128)[lane] = outP.u2;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// M12C-7 Knife N4: Fused SM75 Tensor Core GDN in_proj_b (8 cols) + in_proj_a (8 cols) kernel.
// Replaces 2x 1-warp cutlass::Kernel2 calls (reading [rows, K] twice!) with 1 high-occupancy pass.
__global__ __launch_bounds__(128, 4) void FastllmSm75GdnProjBA8Kernel(
        const half * __restrict__ A,
        const half * __restrict__ Wb,
        const half * __restrict__ Wa,
        half * __restrict__ outB,
        half * __restrict__ outA,
        int rows, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int mBase = blockIdx.x * 32;
    if (mBase >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int warpM = warp >> 1; // 0..1 (16 rows each)
    const int warpN = warp & 1;  // 0..1 (0=beta, 1=alpha)

    __shared__ __align__(16) half sA[2][32][32];
    __shared__ __align__(16) half sB[2][16][32];

    const int ldRowA = tid >> 2; // 0..31
    const int ldColA = tid & 3;  // 0..3 (8 halfs = 16B)
    const int ldSwizA = ldColA ^ (ldRowA & 3);
    const int globalRowA = mBase + ldRowA;
    const bool validRowA = (globalRowA < rows);
    const half *aRowPtr = validRowA ? (A + size_t(globalRowA) * K) : nullptr;

    const bool loadB = (tid < 64);
    const int ldRowB = tid >> 2; // 0..15
    const int ldColB = tid & 3;
    const int ldSwizB = ldColB ^ (ldRowB & 3);
    const half *bRowPtr = loadB
        ? ((ldRowB < 8) ? (Wb + size_t(ldRowB) * K) : (Wa + size_t(ldRowB - 8) * K))
        : nullptr;

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int rB = lane & 7;
    const int cBBit = (lane >> 3) & 1;

    *reinterpret_cast<uint4 *>(&sA[0][ldRowA][ldSwizA * 8]) =
        validRowA ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + ldColA * 8)) : make_uint4(0, 0, 0, 0);
    if (loadB) {
        *reinterpret_cast<uint4 *>(&sB[0][ldRowB][ldSwizB * 8]) =
            __ldg(reinterpret_cast<const uint4 *>(bRowPtr + ldColB * 8));
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int stage = 0;
    const int kSteps = K >> 5;
    for (int ks = 0; ks < kSteps; ++ks) {
        const bool hasNext = (ks + 1 < kSteps);
        const int kNext = (ks + 1) << 5;
        uint4 aP, bP;
        if (hasNext) {
            aP = validRowA ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + kNext + ldColA * 8))
                           : make_uint4(0, 0, 0, 0);
            if (loadB) {
                bP = __ldg(reinterpret_cast<const uint4 *>(bRowPtr + kNext + ldColB * 8));
            }
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a0, a1, a2, a3, b0, b1;
            const int rowA = warpM * 16 + rA;
            const int chunkA = (kh * 2 + cABit) ^ (rowA & 3);
            const uint32_t addrA = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][rowA][chunkA * 8]));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addrA));

            const int rowB = warpN * 8 + rB;
            const int chunkB = (kh * 2 + cBBit) ^ (rowB & 3);
            const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][rowB][chunkB * 8]));
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addrB));

            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                : "r"(a0), "r"(a1), "r"(b0),
                  "r"(a2), "r"(a3), "r"(b1));
        }
        if (hasNext) {
            const int nxt = stage ^ 1;
            *reinterpret_cast<uint4 *>(&sA[nxt][ldRowA][ldSwizA * 8]) = aP;
            if (loadB) {
                *reinterpret_cast<uint4 *>(&sB[nxt][ldRowB][ldSwizB * 8]) = bP;
            }
            __syncthreads();
            stage = nxt;
        }
    }

    const int r0 = mBase + warpM * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int col = 2 * (lane & 3);
    half *dst = (warpN == 0) ? outB : outA;
    if (r0 < rows) {
        *reinterpret_cast<half2 *>(dst + size_t(r0) * 8 + col) = __floats2half2_rn(acc0, acc1);
    }
    if (r1 < rows) {
        *reinterpret_cast<half2 *>(dst + size_t(r1) * 8 + col) = __floats2half2_rn(acc2, acc3);
    }
#endif
}
#endif
} // namespace
#endif

namespace fastllm::qwen4 {
namespace {
bool SharesStorage(const Data &a, const Data &b) {
    if (&a == &b) return true;
    if (!a.cudaData || !b.cudaData || a.dims.empty() || b.dims.empty() ||
        a.dataDeviceIds != b.dataDeviceIds) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.cudaData), y = reinterpret_cast<uintptr_t>(b.cudaData);
    return x <= y ? y - x < a.GetBytes() : x - y < b.GetBytes();
}
} // namespace
} // namespace fastllm::qwen4

void fastllm::qwen4::SharedExpertTerms::Materialize(Data &output) const {
#ifndef CUDA_NO_TENSOR_CORE
    if (!gate.cudaData) return;
    const int rows = down.dims[0], pairs = down.dims[1] / 2;
    if (output.dataType == FLOAT16) {
        AssertInFastLLM(PrepareOutput(output, FLOAT16, down.dims, down.dataDeviceIds.front()),
                        "Qwen shared expert gate half output allocation failed.");
        if ((pairs & 3) == 0 && (uintptr_t(down.cudaData) & 15u) == 0u && (uintptr_t(output.cudaData) & 15u) == 0u) {
            SharedGateToHalfVec8<<<rows, 256, 0, cudaStreamPerThread>>>(
                (const uint4 *)down.cudaData, (const half *)gate.cudaData, (uint4 *)output.cudaData, pairs >> 2);
        } else {
            SharedGateToHalf<<<dim3((pairs - 1) / 256 + 1, rows), 256>>>(
                (const half2 *)down.cudaData, (const half *)gate.cudaData, (half2 *)output.cudaData, pairs);
        }
        return;
    }
    AssertInFastLLM(PrepareOutput(output, FLOAT32, down.dims, down.dataDeviceIds.front()),
                    "Qwen shared expert gate output allocation failed.");
    SharedGateToFloat<<<dim3((pairs - 1) / 256 + 1, rows), 256>>>(
        (const half2 *)down.cudaData, (const half *)gate.cudaData, (float2 *)output.cudaData, pairs);
#endif
}

bool fastllm::qwen4::TryRouterSharedPrefill(const Data &input, Data &router, Data &gateUp,
        Data &down, Data &gate, Data &routerLogits, Data &sharedOutput, Data *halfInput, SharedExpertTerms *terms,
        const Data *precomputedHalf, Data *preinitOutput,
        Data *fusedIndex, Data *fusedScore, int fusedTopK, bool normTopkProb, float routeScale, bool *fusedRoutedOut) {
    if (fusedRoutedOut) *fusedRoutedOut = false;
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    const auto &devices = input.dataDeviceIds;
    if (input.dims.size() != 2 || input.dims[0] < 32 || input.dims[0] > 65535 ||
        devices.size() != 1 || devices.front() != FastllmCudaGetDevice() ||
        (input.dataType != FLOAT32 && input.dataType != FLOAT16) || !DenseOn(input, devices) || FastllmCudaGraphIsCapturing()) return false;
    const int rows = input.dims[0], width = input.dims[1];
    const bool fp8Shared = gateUp.dataType == FP8_E4M3;
    if (fp8Shared && (input.dataType != FLOAT32 || !FastllmCudaCanUnpackBlockFp8LinearWeight(gateUp) ||
        !FastllmCudaCanUnpackBlockFp8LinearWeight(down) || !FastllmCudaCanUnpackBlockFp8LinearWeight(gate))) return false;
    if (router.dataType != FLOAT16) return false;
    const bool canDirectFp8GateUp = (gateUp.dataType == FP8_E4M3_BLOCK_128 &&
        FastllmCudaRuntimeArch() == 75 && rows >= 64 && (width % 128) == 0 &&
        router.dataType == FLOAT16 && gate.dataType == FLOAT16 &&
        router.dims.size() == 2 && gateUp.dims.size() == 2 && DenseOn(gateUp, devices) &&
        (((router.dims[0] + gateUp.dims[0] + 1 + 7) & ~7) <= 1024));
    if ((gateUp.dataType == FP8_E4M3_BLOCK_128 && !canDirectFp8GateUp) || down.dataType == FP8_E4M3_BLOCK_128) {
        struct SeDeqEntry {
            const void *src = nullptr;
            int rows = 0, cols = 0;
            void *buf = nullptr;
            size_t bytes = 0;
        };
        thread_local std::map<int, std::pair<SeDeqEntry, SeDeqEntry>> s_seDeqMap;
        const int dev = devices.front();
        Data gateUpScr, downScr;
        Data *guPtr = &gateUp;
        Data *dnPtr = &down;
        auto borrowOrDeq = [&](const Data &w, bool isDown, Data &view) -> bool {
            if (w.dims.size() != 2 || (w.dims[1] % 128) != 0 || !DenseOn(w, devices)) return false;
            const size_t needBytes = size_t(w.dims[0]) * size_t(w.dims[1]) * sizeof(half);
            void *cachedPtr = nullptr;
            bool hit = false;
#if !defined(USE_ROCM)
            if (const void *persistPtr = FastllmCudaLookupDualFp16Weight(dev, w.cudaData, w.dims[0], w.dims[1])) {
                cachedPtr = const_cast<void *>(persistPtr);
                hit = true;
            }
#endif
            if (!hit) {
                auto &pairEntry = s_seDeqMap[dev];
                SeDeqEntry &e = isDown ? pairEntry.second : pairEntry.first;
                if (e.buf != nullptr && e.bytes >= needBytes &&
                    e.src == w.cudaData && e.rows == w.dims[0] && e.cols == w.dims[1]) {
                    cachedPtr = e.buf;
                    hit = true;
                } else {
                    if (e.bytes < needBytes || e.buf == nullptr) {
                        if (e.buf) cudaFree(e.buf);
                        e.buf = nullptr;
                        e.bytes = 0;
                        e.src = nullptr;
                        if (cudaMalloc(&e.buf, needBytes) == cudaSuccess) {
                            e.bytes = needBytes;
                        } else {
                            cudaGetLastError();
                            e.buf = nullptr;
                        }
                    }
                    if (e.buf != nullptr) {
                        e.src = w.cudaData;
                        e.rows = w.dims[0];
                        e.cols = w.dims[1];
                        cachedPtr = e.buf;
                    }
                }
            }
            if (cachedPtr != nullptr) {
                if (!hit) {
                    FastllmCudaFP8E4M3Block128ToHalfScaled(
                        static_cast<const uint8_t *>(w.cudaData), cachedPtr, w.dims[0], w.dims[1]);
                }
                view.isFake = false;
                view.cudaDataBorrowed = true;
                view.multiDeviceData = false;
                view.dataDevice = DataDevice::CUDA;
                view.dataDeviceIds = {dev};
                view.dataType = DataType::FLOAT16;
                view.UpdateUnitSize();
                view.dims = w.dims;
                view.strides = {size_t(w.dims[1]), 1};
                view.expansionDims.clear();
                view.expansionSize = size_t(w.dims[0]) * size_t(w.dims[1]);
                view.expansionBytes = needBytes;
                view.cudaData = cachedPtr;
                return true;
            }
            if (!PrepareOutput(view, FLOAT16, w.dims, dev)) return false;
            FastllmCudaFP8E4M3Block128ToHalfScaled(
                static_cast<const uint8_t *>(w.cudaData), view.cudaData, w.dims[0], w.dims[1]);
            return true;
        };
        if (gateUp.dataType == FP8_E4M3_BLOCK_128 && !canDirectFp8GateUp) {
            if (!borrowOrDeq(gateUp, false, gateUpScr)) return false;
            guPtr = &gateUpScr;
        }
        if (down.dataType == FP8_E4M3_BLOCK_128) {
            if (!borrowOrDeq(down, true, downScr)) return false;
            dnPtr = &downScr;
        }
        return TryRouterSharedPrefill(input, router, *guPtr, *dnPtr, gate, routerLogits, sharedOutput, halfInput, terms,
                                      precomputedHalf, preinitOutput,
                                      fusedIndex, fusedScore, fusedTopK, normTopkProb, routeScale, fusedRoutedOut);
    }
    for (const Data *w : {&router, &gateUp, &down, &gate}) {
        const bool okType = (w->dataType == FLOAT16) ||
                            (fp8Shared && w != &router) ||
                            (w == &gateUp && canDirectFp8GateUp);
        if (!okType || w->dims.size() != 2 || !DenseOn(*w, devices)) return false;
    }
    const int inner = down.dims[1], experts = router.dims[0];
    if (width % 2 || inner > INT_MAX/2 || down.dims[0] != width ||
        router.dims[1] != width || gate.dims != std::vector<int>{1, width} ||
        gateUp.dims != std::vector<int>{2 * inner, width} ||
        rows > INT_MAX / std::max({width, experts, 2 * inner})) return false;

    if (terms && (terms->down.cudaData || terms->gate.cudaData || terms->preinitialized)) return false;
    if (SharesStorage(routerLogits, sharedOutput) || (halfInput &&
        (SharesStorage(*halfInput, routerLogits) || SharesStorage(*halfInput, sharedOutput)))) return false;
    for (const Data *out : {&routerLogits, &sharedOutput, halfInput}) {
        if (!out) continue;
        if (out->isFake || out->multiDeviceData) return false;
        for (const Data *read : std::initializer_list<const Data *>{&input, &router, &gateUp, &down, &gate})
            if (SharesStorage(*out, *read)) return false;
    }
    auto allocate = [&](Data &dst, DataType type, int columns) {
        AssertInFastLLM(PrepareOutput(dst, type, {rows, columns}, devices.front()),
                        "Qwen shared expert prefill allocation failed.");
    };
    static const bool enableFusedSharedTop8 = []() {
        const char *e = std::getenv("FASTLLM_SM75_FUSED_SHARED_TOP8");
        return !(e && e[0] == '0');
    }();
    const bool sharedWantHalf = (!fp8Shared && !terms && sharedOutput.dataType == FLOAT16 &&
        (sharedOutput.dims.empty() ||
         (sharedOutput.cudaDataBorrowed && sharedOutput.cudaData &&
          sharedOutput.dims == std::vector<int>{rows, width})));
    const bool canFuseSharedGate = (!terms && sharedWantHalf);
    const bool canFuseTop8 = enableFusedSharedTop8 && canFuseSharedGate &&
        FastllmCudaRuntimeArch() == 75 && rows >= 64 && (width % 8) == 0 &&
        experts == 256 && inner == 128 && fusedTopK == 8 && normTopkProb &&
        fusedIndex != nullptr && fusedScore != nullptr && fusedRoutedOut != nullptr;
    const int packedRowsRaw = experts + 2 * inner + 1;
    const int packedRows = (packedRowsRaw + 7) & ~7;
    const bool tryPackedM1 = (!fp8Shared && FastllmCudaRuntimeArch() == 75 &&
        rows >= 64 && packedRows <= 1024 && (width % 8) == 0);

    Data localActivation, projected, hidden, localScalar;
    Data &scalar = terms ? terms->gate : localScalar;
    const bool inputIsHalf = (input.dataType == FLOAT16);
    const bool usePrecomputedHalf = !inputIsHalf && !halfInput && precomputedHalf &&
        precomputedHalf->dataType == FLOAT16 && precomputedHalf->dims == input.dims &&
        DenseOn(*precomputedHalf, devices);
    Data &activationBuf = halfInput ? *halfInput : localActivation;
    if (!inputIsHalf && !usePrecomputedHalf) allocate(activationBuf, FLOAT16, width);
    const Data &activation = inputIsHalf ? input : (usePrecomputedHalf ? *precomputedHalf : activationBuf);
    const bool needProjectedForDown = (halfInput || inputIsHalf || usePrecomputedHalf);

    auto handle = getFastllmCublasHandle();
    const half alpha = __float2half_rn(1.f), beta = __float2half_rn(0.f);
    const int n = rows * width, r = rows * experts;
    if (!inputIsHalf && !usePrecomputedHalf) {
        if (fp8Shared) {
            FastllmFloatToHalf(input.cudaData, activationBuf.cudaData, n);
        } else if ((n & 3) == 0 && (uintptr_t(input.cudaData) & 15u) == 0u &&
                   (uintptr_t(activationBuf.cudaData) & 7u) == 0u) {
            const int n4 = n >> 2;
            FastllmFloat2HalfVec4Kernel<<<(n4 + 255) / 256, 256>>>(
                (const float4 *)input.cudaData, (uint2 *)activationBuf.cudaData, n4);
        } else {
            FastllmCudaFloat2HalfKernel<<<(n-1)/256+1, 256>>>(
                (float *)input.cudaData, (half *)activationBuf.cudaData, n);
        }
    }

    // M10B-2 M1: Pack {router, gateUp, gate} into a reusable per-device scratch weight buffer (0 permanent KV cost)
    // and execute 1 FP16-acc cublasGemmEx instead of 3 separate GEMMs (killing 2x 16MiB input reads + N=1 GEMM).
    // M12C-7 N5: When !terms && sharedWantHalf, fold sigmoid(gate) into hidden BEFORE W_down and write
    // W_down directly into sharedOutput, eliminating SharedGateToHalfVec8 (-8.02 ms/ch) and 16 MiB projected!
    bool ranPackedM1 = false;
    if (tryPackedM1) {
        struct M1PackCache {
            half *buf = nullptr;
            size_t bytes = 0;
            const void *kRouter = nullptr, *kGateUp = nullptr, *kGate = nullptr;
            int kExperts = 0, kInner = 0, kWidth = 0;
        };
        thread_local std::map<int, M1PackCache> s_m1PackW;
        const int dev = devices.front();
        const size_t needWBytes = size_t(packedRows) * width * sizeof(half);
        half *packedW = nullptr;
        bool packHit = false;
#if !defined(USE_ROCM)
        if (const void *persistPack = FastllmCudaLookupDualFp16Packed(
                dev, router.cudaData, gateUp.cudaData, gate.cudaData, nullptr, packedRows, width)) {
            packedW = const_cast<half *>(reinterpret_cast<const half *>(persistPack));
            packHit = true;
        }
#endif
        M1PackCache *entryPtr = nullptr;
        if (!packHit) {
            M1PackCache &entry = s_m1PackW[dev];
            entryPtr = &entry;
            if (entry.bytes < needWBytes || entry.buf == nullptr) {
                if (entry.buf) cudaFree(entry.buf);
                entry.buf = nullptr;
                entry.bytes = 0;
                entry.kRouter = nullptr;
                if (cudaMalloc(&entry.buf, needWBytes) == cudaSuccess) {
                    entry.bytes = needWBytes;
                } else {
                    cudaGetLastError();
                    entry.buf = nullptr;
                }
            }
            packedW = entry.buf;
            packHit = packedW != nullptr &&
                entry.kRouter == router.cudaData && entry.kGateUp == gateUp.cudaData && entry.kGate == gate.cudaData &&
                entry.kExperts == experts && entry.kInner == inner && entry.kWidth == width;
        }
        if (packedW != nullptr) {
            Data packedOut;
            if (PrepareOutput(packedOut, FLOAT16, {rows, packedRows}, dev)) {
                cudaStream_t st = cudaStreamPerThread;
                if (!packHit) {
                    const size_t routerBytes = size_t(experts) * width * sizeof(half);
                    const size_t gateUpBytes = size_t(2 * inner) * width * sizeof(half);
                    const size_t gateBytes = size_t(width) * sizeof(half);
                    cudaMemcpyAsync(packedW, router.cudaData, routerBytes, cudaMemcpyDeviceToDevice, st);
                    if (gateUp.dataType == FP8_E4M3_BLOCK_128) {
                        FastllmCudaFP8E4M3Block128ToHalfScaled(
                            static_cast<const uint8_t *>(gateUp.cudaData),
                            packedW + size_t(experts) * width, 2 * inner, width);
                    } else {
                        cudaMemcpyAsync(packedW + size_t(experts) * width, gateUp.cudaData, gateUpBytes, cudaMemcpyDeviceToDevice, st);
                    }
                    cudaMemcpyAsync(packedW + size_t(experts + 2 * inner) * width, gate.cudaData, gateBytes, cudaMemcpyDeviceToDevice, st);
                    entryPtr->kRouter = router.cudaData;
                    entryPtr->kGateUp = gateUp.cudaData;
                    entryPtr->kGate = gate.cudaData;
                    entryPtr->kExperts = experts;
                    entryPtr->kInner = inner;
                    entryPtr->kWidth = width;
                }
                const half alphaH = __float2half_rn(1.0f), betaH = __float2half_rn(0.0f);
                const auto gemmStatus = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    packedRows, rows, width, &alphaH,
                    packedW, CUDA_R_16F, width,
                    activation.cudaData, CUDA_R_16F, width,
                    &betaH, packedOut.cudaData, CUDA_R_16F, packedRows,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (gemmStatus == CUBLAS_STATUS_SUCCESS) {
                    allocate(hidden, FLOAT16, inner);
                    if (canFuseSharedGate) {
                        allocate(sharedOutput, FLOAT16, width);
                        if (canFuseTop8 && (packedRows & 7) == 0) {
                            allocate(*fusedIndex, INT32, 8);
                            allocate(*fusedScore, FLOAT32, 8);
                            SharedPackedTop8SwigluWarp4Kernel<<<(rows + 3) / 4, 128, 0, st>>>(
                                (const half *)packedOut.cudaData, packedRows,
                                (int32_t *)fusedIndex->cudaData, (float *)fusedScore->cudaData,
                                (half *)hidden.cudaData, rows, routeScale);
                            *fusedRoutedOut = true;
                        } else {
                            allocate(routerLogits, FLOAT32, experts);
                            SharedPackedUnpackSwigluKernel<true><<<rows, 256, 0, st>>>(
                                (const half *)packedOut.cudaData, packedRows,
                                (float *)routerLogits.cudaData, experts,
                                (half *)hidden.cudaData, inner,
                                nullptr, rows);
                        }
                        const auto downSt = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            width, rows, inner, &alphaH,
                            down.cudaData, CUDA_R_16F, inner,
                            hidden.cudaData, CUDA_R_16F, inner,
                            &betaH, sharedOutput.cudaData, CUDA_R_16F, width,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        AssertInFastLLM(downSt == CUBLAS_STATUS_SUCCESS, "Qwen M1 shared expert down GEMM failed.");
                        return true;
                    } else {
                        allocate(routerLogits, FLOAT32, experts);
                        allocate(scalar, FLOAT16, 1);
                        if (terms) {
                            allocate(terms->down, FLOAT16, width);
                        } else {
                            allocate(sharedOutput, sharedWantHalf ? FLOAT16 : FLOAT32, width);
                            if (needProjectedForDown) allocate(projected, FLOAT16, width);
                        }
                        SharedPackedUnpackSwigluKernel<false><<<rows, 256, 0, st>>>(
                            (const half *)packedOut.cudaData, packedRows,
                            (float *)routerLogits.cudaData, experts,
                            (half *)hidden.cudaData, inner,
                            (half *)scalar.cudaData, rows);
                        Data &downOutput = terms ? terms->down : (needProjectedForDown ? projected : activationBuf);
                        const auto downSt = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                            width, rows, inner, &alphaH,
                            down.cudaData, CUDA_R_16F, inner,
                            hidden.cudaData, CUDA_R_16F, inner,
                            &betaH, downOutput.cudaData, CUDA_R_16F, width,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        AssertInFastLLM(downSt == CUBLAS_STATUS_SUCCESS, "Qwen M1 shared expert down GEMM failed.");
                    }
                    ranPackedM1 = true;
                }
            }
        }
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (!ranPackedM1 && fp8Shared) {
        bool canPreinit = (terms != nullptr && preinitOutput != nullptr &&
                           !preinitOutput->isFake && !preinitOutput->multiDeviceData);
        if (canPreinit) {
            for (const Data *other : std::initializer_list<const Data *>{
                     &input, &router, &gateUp, &down, &gate, &routerLogits, &sharedOutput,
                     halfInput, precomputedHalf, &activation}) {
                if (other && SharesStorage(*preinitOutput, *other)) {
                    canPreinit = false;
                    break;
                }
            }
        }
        const bool fuseGateToF32 = (!terms || canPreinit);
        Data &nativeOut = canPreinit ? *preinitOutput : (terms ? terms->down : sharedOutput);
        allocate(nativeOut, fuseGateToF32 ? FLOAT32 : FLOAT16, width);
#ifdef FASTLLM_ENABLE_QWEN4_W8A16_SM120
        if (TrySm120Fp8SharedExpert(activation, gateUp, down, gate, scalar, nativeOut, fuseGateToF32)) {
            if (canPreinit) terms->preinitialized = true;
            return true;
        }
#endif
        if (TryFastllmCudaFp8SharedExpertPrefill(activation, gateUp, down, gate, scalar, nativeOut, fuseGateToF32)) {
            if (canPreinit) terms->preinitialized = true;
            return true;
        }
    }
#endif
    if (!ranPackedM1) {
        const bool directFp16Router = (experts == 256);
        allocate(routerLogits, directFp16Router ? FLOAT16 : FLOAT32, experts);
        allocate(scalar, FLOAT16, 1);
        auto projectFp16 = [&](const Data &w, const Data &from, Data &to) {
            const int k = w.dims[0], m = w.dims[1];
            const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, rows, m, &alpha,
                w.cudaData, CUDA_R_16F, m, from.cudaData, CUDA_R_16F, m, &beta, to.cudaData,
                CUDA_R_16F, k, CUDA_R_16F, CUBLAS_GEMM_DEFAULT);
            AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "Qwen shared expert prefill GEMM failed.");
        };
        if (directFp16Router) {
            projectFp16(router, activation, routerLogits);
        } else {
            allocate(projected, FLOAT16, experts);
            projectFp16(router, activation, projected);
            if ((r & 3) == 0 && (uintptr_t(projected.cudaData) & 7u) == 0u && (uintptr_t(routerLogits.cudaData) & 15u) == 0u) {
                const int r4 = r >> 2;
                FastllmHalf2FloatVec4Kernel<<<(r4 + 255) / 256, 256>>>((const uint2 *)projected.cudaData, (float4 *)routerLogits.cudaData, r4);
            } else {
                FastllmCudaHalf2FloatKernel<<<(r-1)/256+1, 256>>>((half *)projected.cudaData, (float *)routerLogits.cudaData, r);
            }
        }

#ifdef FASTLLM_ENABLE_QWEN4_W8A16_SM120
        if (fp8Shared) {
            bool canPreinit = (terms != nullptr && preinitOutput != nullptr &&
                               !preinitOutput->isFake && !preinitOutput->multiDeviceData);
            if (canPreinit) {
                for (const Data *other : std::initializer_list<const Data *>{
                         &input, &router, &gateUp, &down, &gate, &routerLogits, &sharedOutput,
                         halfInput, precomputedHalf, &activation}) {
                    if (other && SharesStorage(*preinitOutput, *other)) {
                        canPreinit = false;
                        break;
                    }
                }
            }
            const bool fuseGateToF32 = (!terms || canPreinit);
            Data &nativeOut = canPreinit ? *preinitOutput : (terms ? terms->down : sharedOutput);
            allocate(nativeOut, fuseGateToF32 ? FLOAT32 : FLOAT16, width);
            if (TrySm120Fp8SharedExpert(activation, gateUp, down, gate, scalar, nativeOut, fuseGateToF32)) {
                if (canPreinit) terms->preinitialized = true;
                return true;
            }
        }
#endif

        if (terms) allocate(terms->down, FLOAT16, width);
        else allocate(sharedOutput, sharedWantHalf ? FLOAT16 : FLOAT32, width);
        allocate(projected, FLOAT16, std::max({2 * inner, directFp16Router ? 0 : experts, needProjectedForDown && !terms ? width : 0}));
        allocate(hidden, FLOAT16, inner);
        // Use the same contraction and rounding points as the independent FP32 Linear calls.
        Data weightScratch;
        if (fp8Shared) {
            const int capacity = int(std::max(gateUp.Count(0), down.Count(0)));
            AssertInFastLLM(PrepareOutput(weightScratch, FLOAT16, {capacity}, devices.front()),
                            "Qwen shared expert weight scratch allocation failed.");
        }
        auto project = [&](Data &w, const Data &from, Data &to) {
            const int k = w.dims[0], m = w.dims[1];
            const bool fp8 = w.dataType == FP8_E4M3;
            const void *matrix = w.cudaData;
            if (fp8) {
                FastllmCudaUnpackBlockFp8LinearWeight(w, 0, k, weightScratch.cudaData);
                matrix = weightScratch.cudaData;
            }
            const half scale = fp8 ? __float2half_rn(256.f) : alpha;
            const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, rows, m, &scale,
                matrix, CUDA_R_16F, m, from.cudaData, CUDA_R_16F, m, &beta, to.cudaData,
                CUDA_R_16F, k, CUDA_R_16F, CUBLAS_GEMM_DEFAULT);
            AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "Qwen shared expert prefill GEMM failed.");
        };

        if (gate.dataType == FLOAT16 && (width & 7) == 0 && rows >= 32 &&
            (reinterpret_cast<uintptr_t>(activation.cudaData) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(gate.cudaData) & 15u) == 0u) {
            FastllmGemvFp16N1Kernel<<<(rows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(activation.cudaData),
                static_cast<const half *>(gate.cudaData),
                static_cast<half *>(scalar.cudaData), rows, width);
        } else {
            project(gate, activation, scalar);
        }
        if (gateUp.dataType == FP8_E4M3_BLOCK_128) {
            Data gateUpFallback;
            AssertInFastLLM(PrepareOutput(gateUpFallback, FLOAT16, gateUp.dims, devices.front()),
                            "Qwen shared expert fallback gateUp allocation failed.");
            FastllmCudaFP8E4M3Block128ToHalfScaled(
                static_cast<const uint8_t *>(gateUp.cudaData), gateUpFallback.cudaData, gateUp.dims[0], gateUp.dims[1]);
            project(gateUpFallback, activation, projected);
        } else {
            project(gateUp, activation, projected);
        }
        if ((inner & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(projected.cudaData) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(hidden.cudaData) & 15u) == 0u) {
            const size_t totalVec8 = size_t(rows) * (inner >> 3);
            SharedSwigluToHalfVec8Kernel<<<(totalVec8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(projected.cudaData),
                static_cast<half *>(hidden.cudaData), rows, inner);
        } else {
            SharedSwigluToHalf<<<dim3((inner-1)/256+1, rows), 256>>>(
                (half *)projected.cudaData, (half *)hidden.cudaData, inner);
        }
        // The up projection has been consumed. Reuse its storage when routed
        // experts will read the converted input after the shared expert.
        Data &downOutput = terms ? terms->down : (needProjectedForDown ? projected : activationBuf);
        project(down, hidden, downOutput);
    }
    Data &downOutput = terms ? terms->down : (needProjectedForDown ? projected : activationBuf);
    if (terms) return true;
    if (sharedWantHalf) {
        if ((width & 7) == 0 && (uintptr_t(downOutput.cudaData) & 15u) == 0u && (uintptr_t(sharedOutput.cudaData) & 15u) == 0u) {
            SharedGateToHalfVec8<<<rows, 256, 0, cudaStreamPerThread>>>(
                (const uint4 *)downOutput.cudaData, (const half *)scalar.cudaData, (uint4 *)sharedOutput.cudaData, width >> 3);
        } else {
            SharedGateToHalf<<<dim3((width/2-1)/256+1, rows), 256>>>(
                (half2 *)downOutput.cudaData, (half *)scalar.cudaData, (half2 *)sharedOutput.cudaData, width/2);
        }
    } else {
        SharedGateToFloat<<<dim3((width/2-1)/256+1, rows), 256>>>(
            (half2 *)downOutput.cudaData, (half *)scalar.cudaData, (float2 *)sharedOutput.cudaData, width/2);
    }
    return true;
#endif
}
#endif

#ifndef USE_ROCM
template <bool FullTile2048>
__global__ __launch_bounds__(128)
static void FastllmGemvFp32Fp16Row8VocabKernel(
        const float *__restrict__ input, const half *__restrict__ weight,
        float *__restrict__ output, const float *__restrict__ bias,
        int inputWidth, int vocab) {
    constexpr int kTokens = 8, kRowsPerWarp = 4, kTileWidth = 256;
    const int width = FullTile2048 ? 2048 : inputWidth;
    const int tid = threadIdx.x, lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + (tid >> 5)) * kRowsPerWarp;
    float sums[kRowsPerWarp][kTokens] = {};
    alignas(16) __shared__ float tile[FullTile2048 ? 1 : kTokens][FullTile2048 ? 1 : kTileWidth];
    for (int base = 0; base < width; base += kTileWidth) {
        const int col = base + lane * 8;
        if constexpr (FullTile2048) {
            // The eight input rows fit in cache. Stream each weight fragment
            // once and reuse it across tokens without block synchronization.
            uint4 packed[kRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                packed[r] = *reinterpret_cast<const uint4 *>(weight + size_t(row0 + r) * 2048 + col);
            }
#pragma unroll
            for (int token = 0; token < kTokens; ++token) {
                const float4 *values = reinterpret_cast<const float4 *>(input + token * 2048 + col);
                const float4 a = values[0], b = values[1];
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    sums[r][token] = FastllmAccumulateFp32Half8(sums[r][token], a, b, packed[r]);
                }
            }
        } else {
            for (int idx = tid; idx < kTokens * (kTileWidth / 4); idx += 128) {
                const int token = idx / (kTileWidth / 4);
                const int c = (idx % (kTileWidth / 4)) * 4;
                *reinterpret_cast<float4 *>(&tile[token][c]) =
                    *reinterpret_cast<const float4 *>(input + size_t(token) * width + base + c);
            }
            __syncthreads();
            float4 a[kTokens], b[kTokens];
#pragma unroll
            for (int token = 0; token < kTokens; ++token) {
                a[token] = *reinterpret_cast<const float4 *>(&tile[token][lane * 8]);
                b[token] = *reinterpret_cast<const float4 *>(&tile[token][lane * 8 + 4]);
            }
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (row0 + r >= vocab) continue;
                const uint4 packed = *reinterpret_cast<const uint4 *>(weight + size_t(row0 + r) * width + col);
#pragma unroll
                for (int token = 0; token < kTokens; ++token) {
                    sums[r][token] = FastllmAccumulateFp32Half8(sums[r][token], a[token], b[token], packed);
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row0 + r;
        if (!FullTile2048 && row >= vocab) continue;
        const float offset = lane == 0 && bias ? bias[row] : 0.0f;
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            float sum = sums[r][token];
#pragma unroll
            for (int step = 16; step; step >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, step);
            }
            if (lane == 0) output[size_t(token) * vocab + row] = sum + offset;
        }
    }
}

static bool CanUseVocabGemv8(const float *input, const half *weight, int width, int vocab) {
    return vocab >= 32768 && width % 256 == 0 && ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0;
}

static void LaunchVocabGemv8(const float *input, const half *weight, float *output, const float *bias,
                             int width, int vocab) {
    const int blocks = (vocab - 1) / 16 + 1;
    if (width == 2048 && vocab % 16 == 0) {
        FastllmGemvFp32Fp16Row8VocabKernel<true><<<blocks, 128>>>(input, weight, output, bias, width, vocab);
    } else {
        FastllmGemvFp32Fp16Row8VocabKernel<false><<<blocks, 128>>>(input, weight, output, bias, width, vocab);
    }
}

bool fastllm::qwen4::TryVerifyHead(const Data &input, Data &weight, Data &output) {
    if (weight.dataType == FP8_E4M3) return TryBlockFp8Projection(input, weight, output);
    const auto &devices = input.dataDeviceIds;
    if (input.dataType != FLOAT32 || weight.dataType != FLOAT16 || devices.size() != 1 ||
        weight.dims.size() != 2 || !DenseOn(input, devices) || !DenseOn(weight, devices) ||
        input.dims.back() != weight.dims[1] || devices.front() != FastllmCudaGetDevice()) return false;
    const int width = weight.dims[1], vocab = weight.dims[0];
    if (width <= 0 || vocab <= 0) return false;
    const auto elements = input.Count(0), rows = elements / width;
    // A wider verifier can have cuBLAS write the FP32 logits directly.
    if (rows < 8 || rows > 256 || (rows > 32 && FastllmCudaRuntimeArch() != 120) || elements > INT_MAX)
        return false;
    auto *x = static_cast<float *>(input.cudaData);
    auto *w = static_cast<half *>(weight.cudaData);
    if (width % 4 == 0 && ((uintptr_t(x) & 15) || (uintptr_t(w) & 7))) return false;
    auto shape = input.dims;
    shape.back() = vocab;
    if (!PrepareOutput(output, FLOAT32, shape, devices.front())) return false;
    auto *y = static_cast<float *>(output.cudaData);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (rows <= 32 && TryLaunchFp16Sm70<float, float, false>(x, w, y, nullptr, int(rows), width, vocab)) {
        return true;
    }
#endif
    void *workspace = nullptr;
    if (FastllmCudaTryMalloc(&workspace, elements * sizeof(half)) == FASTLLM_CUDA_TRY_MALLOC_ERROR) {
        ErrorInFastLLM("Qwen4 verifier could not prepare its projection workspace.");
    }
    if (!workspace) {
        if (rows > 32) return false;
        // Keep FP32 inputs and results when the pool cannot fit the conversion.
        if (rows == 8 && CanUseVocabGemv8(x, w, width, vocab)) {
            LaunchVocabGemv8(x, w, y, nullptr, width, vocab);
            return true;
        }
        FastllmGemvFp32Fp16Kernel2MultiRow<256, 1, 0, false, false, true>
            <<<dim3(vocab, unsigned(rows)), 256>>>(x, w, y, nullptr, width, vocab);
        return true;
    }
    auto *packed = static_cast<half *>(workspace);
    FastllmCudaFloat2HalfKernel<<<(elements + 255) / 256, 256>>>(x, packed, int(elements));
    auto handle = getFastllmCublasHandle();
    const float alpha = 1.0f, beta = 0.0f;
    auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, vocab, int(rows), width,
                               &alpha, w, CUDA_R_16F, width, packed, CUDA_R_16F, width,
                               &beta, y, CUDA_R_32F, vocab, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    FastllmCudaFree(packed);
    AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "Qwen4 verifier output projection failed.");
    return true;
}
#endif

bool FastllmCudaSm75GdnProjBA8(const void *A, const void *Wb, const void *Wa,
                               void *outB, void *outA, int rows, int K) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (rows < 32 || K <= 0 || (K & 31) != 0 || FastllmCudaRuntimeArch() != 75) return false;
    if (((uintptr_t(A) | uintptr_t(Wb) | uintptr_t(Wa) | uintptr_t(outB) | uintptr_t(outA)) & 15u) != 0u) {
        return false;
    }
    const dim3 grid((rows + 31) / 32);
    FastllmSm75GdnProjBA8Kernel<<<grid, 128, 0, cudaStreamPerThread>>>(
        static_cast<const half *>(A), static_cast<const half *>(Wb), static_cast<const half *>(Wa),
        static_cast<half *>(outB), static_cast<half *>(outA), rows, K);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}
bool FastllmCudaMatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaFP16EnsureBiasOnDevice(weight, bias, k);
    float *cudaBiasData = weight.extraCudaData.empty() ? nullptr : (float*)weight.extraCudaData[0];
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    if (n < 8 || (FastllmCudaGraphIsCapturingFast() && n <= 32)) {
        LaunchFastllmGemmFp32Fp16(cudaInput, (half*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k);
#ifndef USE_ROCM
    } else if (n == 8 && CanUseVocabGemv8(cudaInput, static_cast<const half *>(weight.cudaData), m, k)) {
        LaunchVocabGemv8(cudaInput, static_cast<const half *>(weight.cudaData), cudaOutput,
                         bias.dims.empty() ? nullptr : cudaBiasData, m, k);
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    } else if (n <= 32 &&
               n >= fastllm::FastllmCudaGetLinearExactBatchThreshold() &&
               TryLaunchFp16Sm70<float, float, false>(
                   cudaInput, (half*)weight.cudaData, cudaOutput,
                   bias.dims.size() > 0 ? cudaBiasData : nullptr,
                   n, m, k)) {
#endif
    } else {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        //cudaDeviceSynchronize();
        half *cudaFp16Input, *cudaFp16Output;
#ifdef CUDA_NO_TENSOR_CORE
        cudaFp16Input = (half *) FastllmCudaMalloc(n * m * sizeof(half));

        float h_alpha = 1.0, h_beta = 0.0;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
#else
        cudaFp16Input = (half *) FastllmCudaMalloc(n * m * sizeof(half));
        cudaFp16Output = (half *) FastllmCudaMalloc(n * k * sizeof(half));

        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
#endif
        cublasStatus_t status;

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaFp16Input,
                                                                                          len);

#ifdef CUDA_NO_TENSOR_CORE
        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, (half *) weight.cudaData, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaOutput, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, (half *) weight.cudaData, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp16Output, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error.\n");
            throw("cublas error");
            exit(0);
        }

        len = n * k;
#ifdef CUDA_NO_TENSOR_CORE
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, (float*)weight.extraCudaData[0], k);
        }
        FastllmCudaFree(cudaFp16Input);
#else
        FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput,
                                                                                           len);

        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, (float*)weight.extraCudaData[0], k);
        }
        //cudaDeviceSynchronize();

        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
#endif
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// Run two FP16 projections of the same activation after materializing a shared
// FP16 input when needed. This follows FastllmCudaMatMulFloat16's prefill
// arithmetic exactly; only the duplicate input conversion is removed.
static bool FastllmCudaMatMulFloat16PairSharedInput(
        const fastllm::Data &input,
        fastllm::Data &firstWeight, fastllm::Data &firstOutput,
        fastllm::Data &secondWeight, fastllm::Data &secondOutput,
        int n, int m, int firstK, int secondK) {
    void *cudaInput = FastllmCudaPrepareInput(input);
    void *cudaFirstOutput = FastllmCudaPrepareOutput(firstOutput);
    void *cudaSecondOutput = FastllmCudaPrepareOutput(secondOutput);
    if (cudaInput == nullptr || cudaFirstOutput == nullptr ||
        cudaSecondOutput == nullptr) {
        if (cudaInput != nullptr) {
            FastllmCudaFinishInput(input, cudaInput);
        }
        if (cudaFirstOutput != nullptr) {
            FastllmCudaFinishOutput(firstOutput, cudaFirstOutput);
        }
        if (cudaSecondOutput != nullptr) {
            FastllmCudaFinishOutput(secondOutput, cudaSecondOutput);
        }
        return false;
    }

    const bool convertInput = input.dataType == fastllm::DataType::FLOAT32;
    half *cudaFp16Input = convertInput
        ? (half*)FastllmCudaMalloc((size_t)n * m * sizeof(half))
        : (half*)cudaInput;
    if (cudaFp16Input == nullptr) {
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(firstOutput, cudaFirstOutput);
        FastllmCudaFinishOutput(secondOutput, cudaSecondOutput);
        return false;
    }
    if (convertInput) {
        const int inputLength = n * m;
        const int threads = std::min(256, inputLength);
        FastllmCudaFloat2HalfKernel<<<
            (inputLength - 1) / threads + 1, threads>>>(
            (float*)cudaInput, cudaFp16Input, inputLength);
    }

    auto handle = getFastllmCublasHandle();
    auto project = [&](fastllm::Data &weight, void *output, fastllm::DataType outputType, int k) {
        const bool halfOutput = outputType == fastllm::FLOAT16;
#ifdef CUDA_NO_TENSOR_CORE
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t status = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, k, n, m,
            &alpha, (half*)weight.cudaData, CUDA_R_16F, m,
            cudaFp16Input, CUDA_R_16F, m, &beta,
            output, halfOutput ? CUDA_R_16F : CUDA_R_32F, k, CUDA_R_32F,
            static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        return status == CUBLAS_STATUS_SUCCESS;
#else
        half *cudaFp16Output =
            halfOutput ? static_cast<half*>(output) : (half*)FastllmCudaMalloc((size_t)n * k * sizeof(half));
        if (cudaFp16Output == nullptr) {
            return false;
        }
        const half alpha = __float2half_rn(1.0f);
        const half beta = __float2half_rn(0.0f);
        const cublasStatus_t status = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, k, n, m,
            &alpha, (half*)weight.cudaData, CUDA_R_16F, m,
            cudaFp16Input, CUDA_R_16F, m, &beta,
            cudaFp16Output, CUDA_R_16F, k, CUDA_R_16F,
            static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (!halfOutput && status == CUBLAS_STATUS_SUCCESS) {
            const int outputLength = n * k;
            const int outputThreads = std::min(256, outputLength);
            FastllmCudaHalf2FloatKernel<<<
                (outputLength - 1) / outputThreads + 1, outputThreads>>>(
                cudaFp16Output, static_cast<float*>(output), outputLength);
        }
        if (!halfOutput) FastllmCudaFree(cudaFp16Output);
        return status == CUBLAS_STATUS_SUCCESS;
#endif
    };

    const bool success =
        project(firstWeight, cudaFirstOutput, firstOutput.dataType, firstK) &&
        project(secondWeight, cudaSecondOutput, secondOutput.dataType, secondK);
    if (convertInput) {
        FastllmCudaFree(cudaFp16Input);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(firstOutput, cudaFirstOutput);
    FastllmCudaFinishOutput(secondOutput, cudaSecondOutput);
    return success && cudaGetLastError() == cudaSuccess;
}

// Single-token HC up + HyperMix. Each warp reproduces the 80 active lanes
// of the 128-thread GEMV for one projection row. Eight warps produce four
// groups for two channels; the first warp then mixes those groups in the
// original order without materializing the 10240-element logits tensor.
__global__ void FastllmQwen4HyperMixDecodeKernel(
        const float *normalized, const float *lowRank,
        const half *weight, float *output) {
    constexpr int channels = 2560, rank = 320, groups = 4;
    __shared__ float projected[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int channel = blockIdx.x * 2 + warp / groups;
    const int row = (warp % groups) * channels + channel;
    float values[3];
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        const int i = (lane + part * 32) * 4;
        float sum = 0.0f;
        if (i < rank) {
            const float4 a = *reinterpret_cast<const float4 *>(lowRank + i);
            union_half4 b;
            b.in = *reinterpret_cast<const uint2 *>(weight + row * rank + i);
            sum += a.x * __low2float(b.out2[0]);
            sum += a.y * __high2float(b.out2[0]);
            sum += a.z * __low2float(b.out2[1]);
            sum += a.w * __high2float(b.out2[1]);
        }
        values[part] = __fadd_rn(0.0f, sum);
    }

    // Legacy stride 64 pairs virtual lanes 0..31 with 64..95 and
    // 32..63 with the zero-filled 96..127. Stride 32 consumes the upper
    // value, not its compensation. Keep the subsequent compensated tree.
    float reduced = values[0], difference = 0.0f;
    float other = values[2] - difference;
    float sum = reduced + other;
    difference = (sum - reduced) - other;
    reduced = sum;
    other = __fadd_rn(values[1], 0.0f) - difference;
    sum = reduced + other;
    difference = (sum - reduced) - other;
    reduced = sum;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float rhs = __shfl_down_sync(0xffffffffu, reduced, stride);
        if (lane < stride) {
            other = rhs - difference;
            sum = reduced + other;
            difference = (sum - reduced) - other;
            reduced = sum;
        }
    }
    if (lane == 0) {
        // Linear adds a zero bias before storing its float32 result.
        projected[warp] = __fadd_rn(reduced, 0.0f);
    }
    __syncthreads();

    if (warp == 0) {
        const int item = lane / groups;
        const int group = lane % groups;
        float input = 0.0f, gate = 0.0f;
        if (lane < 8) {
            input = normalized[group * channels + blockIdx.x * 2 + item];
            // Match Qwen4CudaSigmoidRounded<float>, including double
            // addition/division and the float32 rounding before mixing.
            gate = 1.0 / (1.0 + expf(-projected[lane]));
        }
        float mixed = 0.0f;
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            const float x = __shfl_sync(0xffffffffu, input, g, groups);
            const float w = __shfl_sync(0xffffffffu, gate, g, groups);
            mixed = g == 0 ? __fmul_rn(x, w) : __fmaf_rn(x, w, mixed);
        }
        if (lane < 8 && group == 0) {
            output[blockIdx.x * 2 + item] = mixed / groups;
        }
    }
}

#include "qwen4-hyper-decode.cuh"
#if !defined(USE_ROCM)
// A warp owns eight adjacent channels across all four HC groups. Keep
// the logits in registers through the sigmoid and residual reduction.
template<class OutT, bool Factored = false>
__global__ __launch_bounds__(128) void Qwen4MixWarpKernel(
        const float * __restrict__ norm, const half * __restrict__ x,
        const half * __restrict__ w, OutT * __restrict__ out, int rows,
        const float * __restrict__ scales, const float * __restrict__ weight) {
#if __CUDA_ARCH__ >= 800
    constexpr int width = 2048, rank = 256;
    const int lane = threadIdx.x & 31;
    const int ch = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 8;
    const int row = blockIdx.y * 32 + (lane >> 2);
    const int seg = lane & 3;
    float acc[4][2][4] = {};
#pragma unroll 2
    for (int step = 0; step < rank; step += 32) {
        const int k = step + seg * 8;
        uint4 a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = row + 8 * i;
            a[i] = t < rows ? __ldg(reinterpret_cast<const uint4 *>(x + t * rank + k)) : make_uint4(0,0,0,0);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 b = __ldg(reinterpret_cast<const uint4 *>(w + (g * width + ch + (lane >> 2)) * rank + k));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float *d = acc[g][i];
                const uint4 u = a[2*i], v = a[2*i + 1];
                fastllm_hc_tc::mma_m16n8k16(d[0], d[1], d[2], d[3], u.x, v.x, u.y, v.y, b.x, b.y);
                fastllm_hc_tc::mma_m16n8k16(d[0], d[1], d[2], d[3], u.z, v.z, u.w, v.w, b.z, b.w);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = row + 8 * i;
        if (t >= rows) break;
        const int p = ch + 2 * seg;
        float2 val = make_float2(0.f,0.f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float *d = &acc[g][i / 2][(i % 2) * 2];
            float2 u = __ldg(reinterpret_cast<const float2 *>(norm + (t * 4 + g) * width + p));
            if constexpr (Factored) {
                const float s = __ldg(scales + t * 4 + g);
                const float2 a = __ldg(reinterpret_cast<const float2 *>(weight + g * width + p));
                u.x = u.x * s * a.x;
                u.y = u.y * s * a.y;
            }
            val.x = fmaf(u.x, 1.f/(1.f+expf(-d[0])), val.x);
            val.y = fmaf(u.y, 1.f/(1.f+expf(-d[1])), val.y);
        }
        if constexpr (std::is_same_v<OutT, half>)
            *reinterpret_cast<half2 *>(out + t * width + p) = __halves2half2(
                __float2half_rz(val.x * .25f), __float2half_rz(val.y * .25f));
        else *reinterpret_cast<float2 *>(out + t * width + p) = make_float2(val.x*.25f, val.y*.25f);
    }
#endif
}
#endif

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// M13-D: SM75 Fused HC Up-GEMM + Sigmoid + 4-Group Weighted Mix (v2).
// Key upgrades over M10B-1:
// 1. Swapped grid (mTile=blockIdx.x, nTile=blockIdx.y) -> all mTiles share the same 128 KiB upWeight slice in 4 MiB L2 (32x less upWeight HBM traffic!).
// 2. K-outer loop over all 4 groups -> loads lowRank ONCE instead of 4x (4x less lowRank traffic!).
// 3. Aliased SMEM epilogue -> 100% coalesced 16-byte uint4 loads of halfNorm & uint4 stores of output (4x better bus efficiency!).
template <typename OutT>
__global__ __launch_bounds__(256, 2) void FastllmQwen4FusedHyperUpMixSm75Kernel(
        const half * __restrict__ lowRank,    // [N, 256] FP16
        const half * __restrict__ upWeight,   // [4, channels, 256] FP16 (row-major [4*channels, 256])
        const half * __restrict__ halfNorm,   // [N, 4, channels] FP16
        OutT * __restrict__ output,           // [N, channels] OutT (half or float)
        int N, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int mBase = blockIdx.x * 64;
    const int nBase = blockIdx.y * 64;
    if (mBase >= N || nBase >= channels) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2; // 0..1 (32 rows each)
    const int warpN = warp & 3;  // 0..3 (16 cols each)

    __shared__ __align__(16) union {
        struct {
            half sA[2][64][32]; // 8,192 B
            half sB[2][64][32]; // 8,192 B
        } mma;
        half sOut[64][72];      // 9,216 B (padded +8 halfs -> 0 SMEM bank conflicts!)
    } smem;

    const int ldRow = tid >> 2; // 0..63
    const int ldColC = tid & 3; // 0..3 (8 halfs = 16B)
    const int ldSwiz = ldColC ^ ((ldRow >> 1) & 3);
    const int globalRowA = mBase + ldRow;
    const bool validRowA = (globalRowA < N);
    const half *aRowPtr = validRowA ? (lowRank + size_t(globalRowA) * 256) : nullptr;
    const size_t grpWeightStride = size_t(channels) * 256;
    const half *bBasePtr = upWeight + size_t(nBase + ldRow) * 256;

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int rB = (lane & 7) + ((lane >> 4) * 8);
    const int cBBit = (lane >> 3) & 1;

    // Preload ks=0 of A and (ks=0, grp=0) of B
    *reinterpret_cast<uint4 *>(&smem.mma.sA[0][ldRow][ldSwiz * 8]) =
        validRowA ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + ldColC * 8)) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4 *>(&smem.mma.sB[0][ldRow][ldSwiz * 8]) =
        __ldg(reinterpret_cast<const uint4 *>(bBasePtr + ldColC * 8));
    __syncthreads();

    uint32_t acc[4][2][2][2] = {};
    int stageA = 0;
    int stageB = 0;

    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const bool lastStep = (ks == 7 && grp == 3);
            const int nextGrp = (grp == 3) ? 0 : (grp + 1);
            const int nextKs = (grp == 3) ? (ks + 1) : ks;
            uint4 aP, bP;
            if (!lastStep) {
                bP = __ldg(reinterpret_cast<const uint4 *>(
                    bBasePtr + size_t(nextGrp) * grpWeightStride + nextKs * 32 + ldColC * 8));
                if (grp == 3) {
                    aP = validRowA ? __ldg(reinterpret_cast<const uint4 *>(aRowPtr + nextKs * 32 + ldColC * 8))
                                   : make_uint4(0, 0, 0, 0);
                }
            }
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned aF[2][4];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int row = warpM * 32 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mma.sA[stageA][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aF[wm][0]), "=r"(aF[wm][1]), "=r"(aF[wm][2]), "=r"(aF[wm][3])
                                 : "r"(addr));
                }
                unsigned bF[4];
                {
                    const int row = warpN * 16 + rB;
                    const int chunk = (kh * 2 + cBBit) ^ ((row >> 1) & 3);
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.mma.sB[stageB][row][chunk * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bF[0]), "=r"(bF[1]), "=r"(bF[2]), "=r"(bF[3])
                                 : "r"(addr));
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                        : "+r"(acc[grp][wm][0][0]), "+r"(acc[grp][wm][0][1])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bF[0]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bF[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%5,%6}, {%7}, {%0,%1};\n"
                        : "+r"(acc[grp][wm][1][0]), "+r"(acc[grp][wm][1][1])
                        : "r"(aF[wm][0]), "r"(aF[wm][1]), "r"(bF[2]),
                          "r"(aF[wm][2]), "r"(aF[wm][3]), "r"(bF[3]));
                }
            }
            if (!lastStep) {
                const int nxtB = stageB ^ 1;
                *reinterpret_cast<uint4 *>(&smem.mma.sB[nxtB][ldRow][ldSwiz * 8]) = bP;
                if (grp == 3) {
                    const int nxtA = stageA ^ 1;
                    *reinterpret_cast<uint4 *>(&smem.mma.sA[nxtA][ldRow][ldSwiz * 8]) = aP;
                    stageA = nxtA;
                }
                __syncthreads();
                stageB = nxtB;
            }
        }
    }
    __syncthreads();

    const int gRow = lane >> 2;
    const int gPair = 2 * (lane & 3);
    const int eRow0 = tid >> 3;        // 0..31
    const int eCol = (tid & 7) << 3;   // 0, 8, ..., 56
    float mixOut[2][8] = {};

    // Issue all 8 halfNorm HBM loads ahead of the 4-group epilogue to hide memory latency completely!
    union { uint4 u4; half2 h2[4]; } hPref[4][2];
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int gr = mBase + eRow0 + s * 32;
            hPref[grp][s].u4 = (gr < N)
                ? __ldg(reinterpret_cast<const uint4 *>(halfNorm + (size_t(gr) * 4 + grp) * channels + nBase + eCol))
                : make_uint4(0, 0, 0, 0);
        }
    }

#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warpM * 32 + wm * 16 + gRow;
            const int r1 = r0 + 8;
#pragma unroll
            for (int wc = 0; wc < 2; ++wc) {
                const int col = warpN * 16 + wc * 8 + gPair;
                *reinterpret_cast<uint32_t *>(&smem.sOut[r0][col]) = acc[grp][wm][wc][0];
                *reinterpret_cast<uint32_t *>(&smem.sOut[r1][col]) = acc[grp][wm][wc][1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int er = eRow0 + s * 32;
            const int gr = mBase + er;
            if (gr < N) {
                union { uint4 u4; half2 h2[4]; } pPack;
                pPack.u4 = *reinterpret_cast<const uint4 *>(&smem.sOut[er][eCol]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 pv = __half22float2(pPack.h2[k]);
                    const float2 hv = __half22float2(hPref[grp][s].h2[k]);
                    mixOut[s][k * 2 + 0] = __fmaf_rn(hv.x, __frcp_rn(1.0f + __expf(-pv.x)), mixOut[s][k * 2 + 0]);
                    mixOut[s][k * 2 + 1] = __fmaf_rn(hv.y, __frcp_rn(1.0f + __expf(-pv.y)), mixOut[s][k * 2 + 1]);
                }
            }
        }
        if (grp < 3) __syncthreads();
    }

#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int gr = mBase + eRow0 + s * 32;
        if (gr < N) {
            if constexpr (std::is_same_v<OutT, half>) {
                union { uint4 u4; half2 h2[4]; } outPack;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    outPack.h2[k] = __floats2half2_rn(mixOut[s][k * 2 + 0] * 0.25f, mixOut[s][k * 2 + 1] * 0.25f);
                }
                *reinterpret_cast<uint4 *>(output + size_t(gr) * channels + nBase + eCol) = outPack.u4;
            } else {
                float4 f0 = make_float4(mixOut[s][0] * 0.25f, mixOut[s][1] * 0.25f, mixOut[s][2] * 0.25f, mixOut[s][3] * 0.25f);
                float4 f1 = make_float4(mixOut[s][4] * 0.25f, mixOut[s][5] * 0.25f, mixOut[s][6] * 0.25f, mixOut[s][7] * 0.25f);
                float *dst = output + size_t(gr) * channels + nBase + eCol;
                *reinterpret_cast<float4 *>(dst) = f0;
                *reinterpret_cast<float4 *>(dst + 4) = f1;
            }
        }
    }
#endif
}
#endif

// M11C-1: SM75 8-half-warps/CTA (16 lanes x 8B = 128B/block) FP8_E4M3_BLOCK_128 HC Up + 4-Group Mix (1 wave on 56 SMs, 0 SMEM, STACK:0).
template <int ROWS, typename OutT>
__global__ __launch_bounds__(128, ROWS == 1 ? 8 : 4)
void FastllmSm75HyperMixFp8Block128Kernel(
        const float * __restrict__ normalized, const float * __restrict__ lowRank,
        const uint8_t * __restrict__ weight, OutT * __restrict__ output,
        int rank, int channels) {
    const int ch = (blockIdx.x << 3) + (threadIdx.x >> 4);
    const int hl = threadIdx.x & 15;
    const int rowBase = blockIdx.y * ROWS;
    const int numBlocks = rank >> 7;
    const int perRow = rank + numBlocks * (int)sizeof(float);
    const int tid = threadIdx.x;

    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };

    const int laneByteOff = hl << 3;
    float s0[ROWS], s1[ROWS], s2[ROWS], s3[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; s3[r] = 0.0f; }

    if (numBlocks == 2) {
        // M13-I: Zero-SMEM, zero-barrier direct register half2 lowRank + 1x FP8 unpack across ROWS!
        if (ch >= channels) return;
        const uint8_t *w0 = weight + size_t(ch) * perRow;
        const uint8_t *w1 = weight + size_t(channels + ch) * perRow;
        const uint8_t *w2 = weight + size_t(2 * channels + ch) * perRow;
        const uint8_t *w3 = weight + size_t(3 * channels + ch) * perRow;
        constexpr size_t BSTRIDE = 128 + sizeof(float);
        half2 hA0[ROWS][4], hA1[ROWS][4];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float *lrRow = lowRank + size_t(rowBase + r) * 256;
            const float4 a0a = __ldg(reinterpret_cast<const float4 *>(lrRow + laneByteOff));
            const float4 a0b = __ldg(reinterpret_cast<const float4 *>(lrRow + laneByteOff + 4));
            const float4 a1a = __ldg(reinterpret_cast<const float4 *>(lrRow + 128 + laneByteOff));
            const float4 a1b = __ldg(reinterpret_cast<const float4 *>(lrRow + 128 + laneByteOff + 4));
            hA0[r][0] = __floats2half2_rn(a0a.x, a0a.y); hA0[r][1] = __floats2half2_rn(a0a.z, a0a.w);
            hA0[r][2] = __floats2half2_rn(a0b.x, a0b.y); hA0[r][3] = __floats2half2_rn(a0b.z, a0b.w);
            hA1[r][0] = __floats2half2_rn(a1a.x, a1a.y); hA1[r][1] = __floats2half2_rn(a1a.z, a1a.w);
            hA1[r][2] = __floats2half2_rn(a1b.x, a1b.y); hA1[r][3] = __floats2half2_rn(a1b.z, a1b.w);
        }
        auto evalGroup = [&](const uint8_t *w, float outAcc[ROWS]) {
            const float sc0 = __ldg(reinterpret_cast<const float *>(w + 128));
            const float sc1 = __ldg(reinterpret_cast<const float *>(w + BSTRIDE + 128));
            const uint32_t *p0 = reinterpret_cast<const uint32_t *>(w + laneByteOff);
            const uint32_t *p1 = reinterpret_cast<const uint32_t *>(w + BSTRIDE + laneByteOff);
            const uint32_t b0a = __ldg(p0), b0b = __ldg(p0 + 1);
            const uint32_t b1a = __ldg(p1), b1b = __ldg(p1 + 1);
            const half2 w00 = fp8H2(b0a, 0), w01 = fp8H2(b0a, 1), w02 = fp8H2(b0b, 0), w03 = fp8H2(b0b, 1);
            const half2 w10 = fp8H2(b1a, 0), w11 = fp8H2(b1a, 1), w12 = fp8H2(b1b, 0), w13 = fp8H2(b1b, 1);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                half2 d0 = __hmul2(w00, hA0[r][0]);
                d0 = __hfma2(w01, hA0[r][1], d0);
                d0 = __hfma2(w02, hA0[r][2], d0);
                d0 = __hfma2(w03, hA0[r][3], d0);
                half2 d1 = __hmul2(w10, hA1[r][0]);
                d1 = __hfma2(w11, hA1[r][1], d1);
                d1 = __hfma2(w12, hA1[r][2], d1);
                d1 = __hfma2(w13, hA1[r][3], d1);
                const float2 f0 = __half22float2(d0);
                const float2 f1 = __half22float2(d1);
                outAcc[r] = fmaf(f1.x + f1.y, sc1, (f0.x + f0.y) * sc0);
            }
        };
        evalGroup(w0, s0);
        evalGroup(w1, s1);
        evalGroup(w2, s2);
        evalGroup(w3, s3);
    } else {
        if (ch >= channels) return;
        const uint8_t *w0 = weight + size_t(ch) * perRow;
        const uint8_t *w1 = weight + size_t(channels + ch) * perRow;
        const uint8_t *w2 = weight + size_t(2 * channels + ch) * perRow;
        const uint8_t *w3 = weight + size_t(3 * channels + ch) * perRow;
        auto dot8H2 = [&](uint32_t bLo, uint32_t bHi, const half2 a[4]) -> float {
            half2 s = __hmul2(fp8H2(bLo, 0), a[0]);
            s = __hfma2(fp8H2(bLo, 1), a[1], s);
            s = __hfma2(fp8H2(bHi, 0), a[2], s);
            s = __hfma2(fp8H2(bHi, 1), a[3], s);
            const float2 sf = __half22float2(s);
            return sf.x + sf.y;
        };
        for (int blk = 0; blk < numBlocks; ++blk) {
            const size_t blkOff = size_t(blk) * (128 + sizeof(float));
            const int col = (blk << 7) + laneByteOff;
            const float sc0 = __ldg(reinterpret_cast<const float *>(w0 + blkOff + 128));
            const float sc1 = __ldg(reinterpret_cast<const float *>(w1 + blkOff + 128));
            const float sc2 = __ldg(reinterpret_cast<const float *>(w2 + blkOff + 128));
            const float sc3 = __ldg(reinterpret_cast<const float *>(w3 + blkOff + 128));
            const uint32_t b0a = __ldg(reinterpret_cast<const uint32_t *>(w0 + blkOff + laneByteOff));
            const uint32_t b0b = __ldg(reinterpret_cast<const uint32_t *>(w0 + blkOff + laneByteOff + 4));
            const uint32_t b1a = __ldg(reinterpret_cast<const uint32_t *>(w1 + blkOff + laneByteOff));
            const uint32_t b1b = __ldg(reinterpret_cast<const uint32_t *>(w1 + blkOff + laneByteOff + 4));
            const uint32_t b2a = __ldg(reinterpret_cast<const uint32_t *>(w2 + blkOff + laneByteOff));
            const uint32_t b2b = __ldg(reinterpret_cast<const uint32_t *>(w2 + blkOff + laneByteOff + 4));
            const uint32_t b3a = __ldg(reinterpret_cast<const uint32_t *>(w3 + blkOff + laneByteOff));
            const uint32_t b3b = __ldg(reinterpret_cast<const uint32_t *>(w3 + blkOff + laneByteOff + 4));
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float *ap = lowRank + size_t(rowBase + r) * rank + col;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                const half2 hA[4] = { __floats2half2_rn(a0.x, a0.y), __floats2half2_rn(a0.z, a0.w),
                                      __floats2half2_rn(a1.x, a1.y), __floats2half2_rn(a1.z, a1.w) };
                s0[r] = fmaf(dot8H2(b0a, b0b, hA), sc0, s0[r]);
                s1[r] = fmaf(dot8H2(b1a, b1b, hA), sc1, s1[r]);
                s2[r] = fmaf(dot8H2(b2a, b2b, hA), sc2, s2[r]);
                s3[r] = fmaf(dot8H2(b3a, b3b, hA), sc3, s3[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v0 = s0[r], v1 = s1[r], v2 = s2[r], v3 = s3[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            v2 += __shfl_xor_sync(0xffffffffu, v2, off);
            v3 += __shfl_xor_sync(0xffffffffu, v3, off);
        }
        if (hl == 0) {
            const float g0 = 1.0f / (1.0f + __expf(-(v0 * 256.0f)));
            const float g1 = 1.0f / (1.0f + __expf(-(v1 * 256.0f)));
            const float g2 = 1.0f / (1.0f + __expf(-(v2 * 256.0f)));
            const float g3 = 1.0f / (1.0f + __expf(-(v3 * 256.0f)));
            const float *nRow = normalized + size_t(rowBase + r) * (4 * channels);
            float mixed = __ldg(nRow + ch) * g0;
            mixed = fmaf(__ldg(nRow + channels + ch), g1, mixed);
            mixed = fmaf(__ldg(nRow + 2 * channels + ch), g2, mixed);
            mixed = fmaf(__ldg(nRow + 3 * channels + ch), g3, mixed);
            const float outVal = mixed * 0.25f;
            OutT *oRow = output + size_t(rowBase + r) * channels;
            if constexpr (std::is_same_v<OutT, half>) oRow[ch] = __float2half_rn(outVal);
            else oRow[ch] = outVal;
        }
    }
}

// Phase 4B: SM75 Zero-Atomic, Zero-Split-K, 2xSM Wave-Balanced (112-CTA on T10) HC Down + FP16 Inject TC kernel.
// Eliminates global partials/atomicAdd/threadfence (n=2..8) and cuts max/avg SM imbalance from 1.699x -> 1.062x!
// Union 4,352 B SMEM (fits 4 CTAs/SM at 32 KiB SMEM + 32 KiB L1), REG <= 48, STACK: 0!
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
template <int MAX_M, typename InT>
__global__ __launch_bounds__(256, 4)
void Sm75W8A16TcHyperProjectSmemBKernel(
        const InT * __restrict__ A,
        const uint8_t * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated,
        float * __restrict__ injection,
        int M, int K, int downRows, int injectionRows, int groups, int downCtas) {
    const int bIdx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    union SharedBuf {
        struct {
            uint32_t w[8][4][33];
            float s[8][4];
        } st;
        float red[8][MAX_M][4];
    };
    __shared__ SharedBuf smem;

    if (bIdx < downCtas) {
        const int baseR = downRows / downCtas;
        const int rem = downRows % downCtas;
        const int rCnt = (bIdx < rem) ? (baseR + 1) : baseR;
        const int rowBase = (bIdx < rem) ? (bIdx * (baseR + 1)) : (rem * (baseR + 1) + (bIdx - rem) * baseR);
        const int numBlocks = K >> 7;
        const size_t perRow = size_t(numBlocks) * 132;
        const bool valid0 = (gid < M);
        const InT *aRow0 = valid0 ? (A + size_t(gid) * K) : A;
        const uint32_t zeroReg = 0u;

        auto loadA4Fp32 = [](const float *p) -> uint2 {
            const float4 f = __ldg(reinterpret_cast<const float4 *>(p));
            const half2 h0 = __floats2half2_rn(
                fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            const half2 h1 = __floats2half2_rn(
                fminf(fmaxf(f.z, -65504.0f), 65504.0f),
                fminf(fmaxf(f.w, -65504.0f), 65504.0f));
            return make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                              *reinterpret_cast<const uint32_t *>(&h1));
        };

        float tot0 = 0.0f, tot1 = 0.0f;
        const uint8_t *bp0 = downWeight + size_t(rowBase) * perRow + size_t(warp) * 132;
        for (int blk = warp; blk < numBlocks; blk += 8, bp0 += size_t(8) * 132) {
            const uint8_t *rp = bp0;
            for (int r = 0; r < rCnt; ++r, rp += perRow) {
                smem.st.w[warp][r][lane] = Sm75Fp16FileLdCsU32(rp + lane * 4);
            }
            if (lane < rCnt) {
                smem.st.s[warp][lane] = __ldg(reinterpret_cast<const float *>(bp0 + size_t(lane) * perRow + 128));
            }
            __syncwarp();
            const float sC0 = (tid4 < 2 && (tid4 * 2) < rCnt) ? smem.st.s[warp][tid4 * 2] : 0.0f;
            const float sC1 = (tid4 < 2 && (tid4 * 2 + 1) < rCnt) ? smem.st.s[warp][tid4 * 2 + 1] : 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 2
            for (int q = 0; q < 4; ++q) {
                const int wIdx = q * 8 + tid4 * 2;
                const uint32_t w0 = (gid < rCnt) ? smem.st.w[warp][gid][wIdx] : 0u;
                const uint32_t w1 = (gid < rCnt) ? smem.st.w[warp][gid][wIdx + 1] : 0u;
                const int colOff = (blk << 7) + (q << 5) + (tid4 << 3);
                uint32_t ax = zeroReg, ay = zeroReg, az = zeroReg, aw = zeroReg;
                if (valid0) {
                    if constexpr (std::is_same_v<InT, half>) {
                        const uint4 aq = __ldg(reinterpret_cast<const uint4 *>(aRow0 + colOff));
                        ax = aq.x; ay = aq.y; az = aq.z; aw = aq.w;
                    } else {
                        const uint2 a0 = loadA4Fp32(aRow0 + colOff);
                        const uint2 a1 = loadA4Fp32(aRow0 + colOff + 4);
                        ax = a0.x; ay = a0.y; az = a1.x; aw = a1.y;
                    }
                }
                const uint32_t b0 = Sm75Fp16FileFp8PairToH2(w0, 0), b1 = Sm75Fp16FileFp8PairToH2(w0, 1);
                const uint32_t b2 = Sm75Fp16FileFp8PairToH2(w1, 0), b3 = Sm75Fp16FileFp8PairToH2(w1, 1);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(ax), "r"(zeroReg), "r"(b0),
                      "r"(ay), "r"(zeroReg), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(az), "r"(zeroReg), "r"(b2),
                      "r"(aw), "r"(zeroReg), "r"(b3));
            }
            tot0 = fmaf(d0, sC0, tot0);
            tot1 = fmaf(d1, sC1, tot1);
            __syncwarp();
        }
        __syncthreads();
        if (valid0 && tid4 < 2) {
            smem.red[warp][gid][tid4 * 2] = tot0;
            smem.red[warp][gid][tid4 * 2 + 1] = tot1;
        }
        __syncthreads();
        const int outCount = M * rCnt;
        if (tid < outCount) {
            const int tok = tid / rCnt;
            const int r = tid % rCnt;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem.red[w][tok][r];
            const float scaled = sum * (256.0f / (float)groups);
            const float gate = 1.0f / (1.0f + __expf(-scaled));
            activated[size_t(tok) * downRows + (rowBase + r)] = scaled * gate;
        }
    } else {
        const int injRow = bIdx - downCtas;
        if (injRow >= injectionRows) return;
        float acc[MAX_M];
#pragma unroll
        for (int tok = 0; tok < MAX_M; ++tok) acc[tok] = 0.0f;
        const half *baseW = injectionWeight + size_t(injRow) * K;
        for (int i = tid * 8; i < K; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseW + i));
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
            for (int tok = 0; tok < M; ++tok) {
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(tok) * K + i));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    half2 s = __hmul2(h2[0], ah[0]);
                    s = __hfma2(h2[1], ah[1], s);
                    s = __hfma2(h2[2], ah[2], s);
                    s = __hfma2(h2[3], ah[3], s);
                    const float2 sf = __half22float2(s);
                    acc[tok] += sf.x + sf.y;
                } else {
                    const float2 b0 = __half22float2(h2[0]), b1 = __half22float2(h2[1]),
                                 b2 = __half22float2(h2[2]), b3 = __half22float2(h2[3]);
                    const float *ap = A + size_t(tok) * K + i;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    acc[tok] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b1.x, fmaf(a0.w, b1.y, acc[tok]))));
                    acc[tok] = fmaf(a1.x, b2.x, fmaf(a1.y, b2.y, fmaf(a1.z, b3.x, fmaf(a1.w, b3.y, acc[tok]))));
                }
            }
        }
        for (int tok = 0; tok < M; ++tok) {
            float v = acc[tok];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) smem.red[warp][tok][0] = v;
        }
        __syncthreads();
        if (tid < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem.red[w][tid][0];
            const float scaled = sum / (float)groups;
            const float gate = 1.0f / (1.0f + __expf(-scaled));
            injection[size_t(tid) * injectionRows + injRow] = gate * 2.0f;
        }
    }
}
#endif

// Phase 4B-SIMT: 112-CTA (2x56 SM, 1.062x vs 1.699x tail balance) ZERO-SMEM-W SIMT __hfma2 HC Down + FP16 Inject.
// 100% bit-exact vs Out4Kernel, streaming ld.global.cs.u32 weights, compile-time RCNT=2/3 -> STACK:0!
template <int RCNT, int ROWS, typename InT>
__device__ __forceinline__ void FastllmSm75HpWave2DownBody(
        const InT * __restrict__ A, const uint8_t * __restrict__ baseB0,
        float * __restrict__ activated, float hwSums[3][ROWS][16],
        int m, int downRows, int groups, int baseOut, int rowBase, int perRow,
        int numBlocks, int tid, int hw, int hl) {
    float acc[RCNT][ROWS];
#pragma unroll
    for (int o = 0; o < RCNT; ++o) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[o][r] = 0.0f;
    }
    auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
        const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
        const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
        return *reinterpret_cast<const half2 *>(&h);
    };
#pragma unroll 1
    for (int blk = hw; blk < numBlocks; blk += 16) {
        const int col = (blk << 7) + (hl << 3);
        half2 ah[ROWS][4];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if constexpr (std::is_same_v<InT, half>) {
                const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + col));
                const half2 *hp = reinterpret_cast<const half2 *>(&av);
                ah[r][0] = hp[0]; ah[r][1] = hp[1]; ah[r][2] = hp[2]; ah[r][3] = hp[3];
            } else {
                const float *ap = A + size_t(rowBase + r) * m + col;
                const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                ah[r][0] = __floats2half2_rn(a0.x, a0.y);
                ah[r][1] = __floats2half2_rn(a0.z, a0.w);
                ah[r][2] = __floats2half2_rn(a1.x, a1.y);
                ah[r][3] = __floats2half2_rn(a1.z, a1.w);
            }
        }
        const size_t blkOff = size_t(blk) * (128 + sizeof(float));
#pragma unroll
        for (int o = 0; o < RCNT; ++o) {
            const uint8_t *bp = baseB0 + size_t(o) * perRow + blkOff;
            const float blkScale = __ldg(reinterpret_cast<const float *>(bp + 128));
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(bp + (hl << 3));
            uint32_t bb0, bb1;
            asm volatile("ld.global.cs.u32 %0, [%2];\nld.global.cs.u32 %1, [%3];\n"
                         : "=r"(bb0), "=r"(bb1) : "l"(wp), "l"(wp + 1));
            const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
            const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                half2 s = __hmul2(w0, ah[r][0]);
                s = __hfma2(w1, ah[r][1], s);
                s = __hfma2(w2, ah[r][2], s);
                s = __hfma2(w3, ah[r][3], s);
                const float2 sf = __half22float2(s);
                acc[o][r] = fmaf(sf.x + sf.y, blkScale, acc[o][r]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < RCNT; ++o) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[o][r];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (hl == 0) hwSums[o][r][hw] = v;
        }
    }
    __syncthreads();
    if (tid < RCNT * 16) {
        const int o = tid >> 4;
        const int lane16 = tid & 15;
        const float scaleMul = 256.0f / (float)groups;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float total = hwSums[o][r][lane16];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off, 16);
            if (lane16 == 0) {
                const float scaled = total * scaleMul;
                const float gate = 1.0f / (1.0f + __expf(-scaled));
                activated[size_t(rowBase + r) * downRows + (baseOut + o)] = scaled * gate;
            }
        }
    }
}

template <int ROWS, typename InT>
__global__ __launch_bounds__(256, ROWS <= 4 ? 3 : 2)
void FastllmSm75HyperProjectFp8Block128Wave2Kernel(
        const InT * __restrict__ A,
        const uint8_t * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated,
        float * __restrict__ injection,
        int m, int downRows, int injectionRows, int groups, int downCtas) {
    const int bIdx = blockIdx.x;
    const int rowBase = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;  // 0..15
    const int hl = tid & 15;  // 0..15
    if (bIdx < downCtas) {
        const int baseR = downRows / downCtas;
        const int rem = downRows % downCtas;
        const int rCnt = (bIdx < rem) ? (baseR + 1) : baseR;
        const int baseOut = (bIdx < rem) ? (bIdx * (baseR + 1)) : (rem * (baseR + 1) + (bIdx - rem) * baseR);
        const int numBlocks = m >> 7;
        const int perRow = m + numBlocks * (int)sizeof(float);
        const uint8_t *baseB0 = downWeight + size_t(baseOut) * perRow;
        __shared__ float hwSums[3][ROWS][16];
        if (rCnt == 3) {
            FastllmSm75HpWave2DownBody<3, ROWS, InT>(
                A, baseB0, activated, hwSums, m, downRows, groups, baseOut, rowBase, perRow, numBlocks, tid, hw, hl);
        } else if (rCnt == 2) {
            FastllmSm75HpWave2DownBody<2, ROWS, InT>(
                A, baseB0, activated, hwSums, m, downRows, groups, baseOut, rowBase, perRow, numBlocks, tid, hw, hl);
        } else {
            FastllmSm75HpWave2DownBody<1, ROWS, InT>(
                A, baseB0, activated, hwSums, m, downRows, groups, baseOut, rowBase, perRow, numBlocks, tid, hw, hl);
        }
    } else {
        const int row = bIdx - downCtas;
        if (row >= injectionRows) return;
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        const half *baseW = injectionWeight + size_t(row) * m;
        for (int i = tid * 8; i < m; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseW + i));
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + i));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    half2 s = __hmul2(h2[0], ah[0]);
                    s = __hfma2(h2[1], ah[1], s);
                    s = __hfma2(h2[2], ah[2], s);
                    s = __hfma2(h2[3], ah[3], s);
                    const float2 sf = __half22float2(s);
                    acc[r] += sf.x + sf.y;
                } else {
                    const float2 b0 = __half22float2(h2[0]), b1 = __half22float2(h2[1]),
                                 b2 = __half22float2(h2[2]), b3 = __half22float2(h2[3]);
                    const float *ap = A + size_t(rowBase + r) * m + i;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    acc[r] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b1.x, fmaf(a0.w, b1.y, acc[r]))));
                    acc[r] = fmaf(a1.x, b2.x, fmaf(a1.y, b2.y, fmaf(a1.z, b3.x, fmaf(a1.w, b3.y, acc[r]))));
                }
            }
        }
        __shared__ float hwSumsInj[ROWS][16];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[r];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (hl == 0) hwSumsInj[r][hw] = v;
        }
        __syncthreads();
        if (tid < 16) {
            const float invGroups = 1.0f / (float)groups;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float total = hwSumsInj[r][tid];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) total += __shfl_down_sync(0x0000ffffu, total, off, 16);
                if (tid == 0) {
                    const float scaled = total * invGroups;
                    const float gate = 1.0f / (1.0f + __expf(-scaled));
                    injection[size_t(rowBase + r) * injectionRows + row] = gate * 2.0f;
                }
            }
        }
    }
}

// M13-I: SM75 256T/CTA (16 half-warps = 8 warps/CTA -> 2x SM occupancy on 40 SMs!) 4-out-rows/CTA FP8_E4M3_BLOCK_128 HC Down + FP16 Inject.
template <int ROWS, typename InT>
__global__ __launch_bounds__(256, 3)
void FastllmSm75HyperProjectFp8Block128Out4Kernel(
        const InT * __restrict__ A,
        const uint8_t * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated,
        float * __restrict__ injection,
        int m, int downRows, int injectionRows, int groups) {
    const int downGroups = downRows >> 2;
    const int bIdx = blockIdx.x;
    const bool isInjection = (bIdx >= downGroups);
    const int rowBase = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;  // 0..15
    const int hl = tid & 15;  // 0..15
    if (!isInjection) {
        const int baseOut = bIdx << 2;
        const int numBlocks = m >> 7;
        const int perRow = m + numBlocks * (int)sizeof(float);
        const uint8_t *baseB0 = downWeight + size_t(baseOut + 0) * perRow;
        const uint8_t *baseB1 = baseB0 + perRow;
        const uint8_t *baseB2 = baseB1 + perRow;
        const uint8_t *baseB3 = baseB2 + perRow;
        float acc[4][ROWS];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[o][r] = 0.0f;
        }
        auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
            const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
            const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
            return *reinterpret_cast<const half2 *>(&h);
        };
#pragma unroll 1
        for (int blk = hw; blk < numBlocks; blk += 16) {
            const int col = (blk << 7) + (hl << 3);
            half2 ah[ROWS][4];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + col));
                    const half2 *hp = reinterpret_cast<const half2 *>(&av);
                    ah[r][0] = hp[0]; ah[r][1] = hp[1]; ah[r][2] = hp[2]; ah[r][3] = hp[3];
                } else {
                    const float *ap = A + size_t(rowBase + r) * m + col;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    ah[r][0] = __floats2half2_rn(a0.x, a0.y);
                    ah[r][1] = __floats2half2_rn(a0.z, a0.w);
                    ah[r][2] = __floats2half2_rn(a1.x, a1.y);
                    ah[r][3] = __floats2half2_rn(a1.z, a1.w);
                }
            }
            const size_t blkOff = size_t(blk) * (128 + sizeof(float));
            const uint8_t *ptrs[4] = { baseB0 + blkOff, baseB1 + blkOff, baseB2 + blkOff, baseB3 + blkOff };
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const float blkScale = __ldg(reinterpret_cast<const float *>(ptrs[o] + 128));
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(ptrs[o] + (hl << 3));
                const uint32_t bb0 = __ldg(wp);
                const uint32_t bb1 = __ldg(wp + 1);
                const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
                const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    half2 s = __hmul2(w0, ah[r][0]);
                    s = __hfma2(w1, ah[r][1], s);
                    s = __hfma2(w2, ah[r][2], s);
                    s = __hfma2(w3, ah[r][3], s);
                    const float2 sf = __half22float2(s);
                    acc[o][r] = fmaf(sf.x + sf.y, blkScale, acc[o][r]);
                }
            }
        }
        __shared__ float hwSums[4][ROWS][16];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float v = acc[o][r];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (hl == 0) hwSums[o][r][hw] = v;
            }
        }
        __syncthreads();
        if (tid < 64) {
            const int o = tid >> 4;
            const int lane16 = tid & 15;
            const float scaleMul = 256.0f / (float)groups;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float total = hwSums[o][r][lane16];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) total += __shfl_down_sync(0xffffffffu, total, off, 16);
                if (lane16 == 0) {
                    const float scaled = total * scaleMul;
                    const float gate = 1.0f / (1.0f + __expf(-scaled));
                    activated[size_t(rowBase + r) * downRows + (baseOut + o)] = scaled * gate;
                }
            }
        }
    } else {
        const int row = bIdx - downGroups;
        if (row >= injectionRows) return;
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
        const half *baseW = injectionWeight + size_t(row) * m;
        for (int i = tid * 8; i < m; i += 256 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseW + i));
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + i));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    half2 s = __hmul2(h2[0], ah[0]);
                    s = __hfma2(h2[1], ah[1], s);
                    s = __hfma2(h2[2], ah[2], s);
                    s = __hfma2(h2[3], ah[3], s);
                    const float2 sf = __half22float2(s);
                    acc[r] += sf.x + sf.y;
                } else {
                    const float2 b0 = __half22float2(h2[0]), b1 = __half22float2(h2[1]),
                                 b2 = __half22float2(h2[2]), b3 = __half22float2(h2[3]);
                    const float *ap = A + size_t(rowBase + r) * m + i;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    acc[r] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b1.x, fmaf(a0.w, b1.y, acc[r]))));
                    acc[r] = fmaf(a1.x, b2.x, fmaf(a1.y, b2.y, fmaf(a1.z, b3.x, fmaf(a1.w, b3.y, acc[r]))));
                }
            }
        }
        __shared__ float hwSumsInj[ROWS][16];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[r];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (hl == 0) hwSumsInj[r][hw] = v;
        }
        __syncthreads();
        if (tid < 16) {
            const float invGroups = 1.0f / (float)groups;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float total = hwSumsInj[r][tid];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) total += __shfl_down_sync(0x0000ffffu, total, off, 16);
                if (tid == 0) {
                    const float scaled = total * invGroups;
                    const float gate = 1.0f / (1.0f + __expf(-scaled));
                    injection[size_t(rowBase + r) * injectionRows + row] = gate * 2.0f;
                }
            }
        }
    }
}

// M12A: SM75 128T/CTA native half2 __hfma2 FP8_E4M3_BLOCK_128 HC Down + FP16 Inject fused projection (supports half & float A, STACK:0).
template <int ROWS, typename InT>
__global__ __launch_bounds__(128, ROWS <= 2 ? 8 : 4)
void FastllmSm75HyperProjectFp8Block128Kernel(
        const InT * __restrict__ A,
        const uint8_t * __restrict__ downWeight,
        const half * __restrict__ injectionWeight,
        float * __restrict__ activated,
        float * __restrict__ injection,
        int m, int downRows, int injectionRows, int groups) {
    const int combinedRow = blockIdx.x;
    const bool isInjection = combinedRow < injectionRows;
    const int row = isInjection ? combinedRow : (combinedRow - injectionRows);
    if (row >= (isInjection ? injectionRows : downRows)) return;
    const int rowBase = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    if (!isInjection) {
        const int numBlocks = m >> 7;
        const int perRow = m + numBlocks * (int)sizeof(float);
        const uint8_t *baseB = downWeight + size_t(row) * perRow;
        auto fp8H2 = [](uint32_t bb, int hi) -> half2 {
            const uint32_t p = __byte_perm(bb, 0u, hi ? 0x3424u : 0x1404u);
            const uint32_t h = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
            return *reinterpret_cast<const half2 *>(&h);
        };
#pragma unroll 2
        for (int blk = hw; blk < numBlocks; blk += 8) {
            const uint8_t *blkData = baseB + size_t(blk) * (128 + sizeof(float));
            const float blkScale = __ldg(reinterpret_cast<const float *>(blkData + 128));
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(blkData + (hl << 3));
            const uint32_t bb0 = __ldg(wp);
            const uint32_t bb1 = __ldg(wp + 1);
            const half2 w0 = fp8H2(bb0, 0), w1 = fp8H2(bb0, 1);
            const half2 w2 = fp8H2(bb1, 0), w3 = fp8H2(bb1, 1);
            const int col = (blk << 7) + (hl << 3);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                half2 s;
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + col));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    s = __hmul2(w0, ah[0]);
                    s = __hfma2(w1, ah[1], s);
                    s = __hfma2(w2, ah[2], s);
                    s = __hfma2(w3, ah[3], s);
                } else {
                    const float *ap = A + size_t(rowBase + r) * m + col;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    s = __hmul2(w0, __floats2half2_rn(a0.x, a0.y));
                    s = __hfma2(w1, __floats2half2_rn(a0.z, a0.w), s);
                    s = __hfma2(w2, __floats2half2_rn(a1.x, a1.y), s);
                    s = __hfma2(w3, __floats2half2_rn(a1.z, a1.w), s);
                }
                const float2 sf = __half22float2(s);
                acc[r] = fmaf(sf.x + sf.y, blkScale, acc[r]);
            }
        }
    } else {
        const half *baseW = injectionWeight + size_t(row) * m;
#pragma unroll 2
        for (int i = tid * 8; i < m; i += 128 * 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(baseW + i));
            const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if constexpr (std::is_same_v<InT, half>) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(A + size_t(rowBase + r) * m + i));
                    const half2 *ah = reinterpret_cast<const half2 *>(&av);
                    half2 s = __hmul2(h2[0], ah[0]);
                    s = __hfma2(h2[1], ah[1], s);
                    s = __hfma2(h2[2], ah[2], s);
                    s = __hfma2(h2[3], ah[3], s);
                    const float2 sf = __half22float2(s);
                    acc[r] += sf.x + sf.y;
                } else {
                    const float2 b0 = __half22float2(h2[0]), b1 = __half22float2(h2[1]),
                                 b2 = __half22float2(h2[2]), b3 = __half22float2(h2[3]);
                    const float *ap = A + size_t(rowBase + r) * m + i;
                    const float4 a0 = __ldg(reinterpret_cast<const float4 *>(ap));
                    const float4 a1 = __ldg(reinterpret_cast<const float4 *>(ap + 4));
                    acc[r] = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b1.x, fmaf(a0.w, b1.y, acc[r]))));
                    acc[r] = fmaf(a1.x, b2.x, fmaf(a1.y, b2.y, fmaf(a1.z, b3.x, fmaf(a1.w, b3.y, acc[r]))));
                }
            }
        }
    }
    __shared__ float hwSums[ROWS][8];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (hl == 0) hwSums[r][hw] = v;
    }
    __syncthreads();
    if (tid < 8) {
        const float invGroups = 1.0f / (float)groups;
        const float scaleMul = isInjection ? invGroups : (256.0f * invGroups);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float total = hwSums[r][tid];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) total += __shfl_down_sync(0x000000ffu, total, off);
            if (tid == 0) {
                const float scaled = total * scaleMul;
                const float gate = 1.0f / (1.0f + __expf(-scaled));
                if (isInjection) {
                    injection[size_t(rowBase + r) * injectionRows + row] = gate * 2.0f;
                } else {
                    activated[size_t(rowBase + r) * downRows + row] = scaled * gate;
                }
            }
        }
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// SM75 W8A16 mma.m16n8k8.f32 Fused HC Up (rank=256 FP8) + 4-Group Sigmoid Mix (rows=2..16, STACK:0!).
// Proven 6.3us (M=4) & 9.8us (M=16) on HC_Up vs 13.9us (C1) & 19.5us (C4 FP16 TC)!
template <int MAX_M, typename OutT>
__global__ __launch_bounds__(128, 4)
void Sm75W8A16TcHyperMixFp8Kernel(
        const float * __restrict__ normalized,
        const float * __restrict__ lowRank,
        const uint8_t * __restrict__ weight,
        OutT * __restrict__ output,
        int M, int channels) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int chBase = (blockIdx.x * 4 + warp) * 8;
    const int rowBase = blockIdx.y * MAX_M;
    const int localM = (M - rowBase < MAX_M) ? (M - rowBase) : MAX_M;
    if (localM <= 0) return;

    // Pad stride by +8 halves (16 B = 4 banks) to eliminate 8-way SMEM bank conflicts across gid=0..7!
    __shared__ __align__(16) half sLR[MAX_M][256 + 8];
    const float *lowRankBase = lowRank + size_t(rowBase) * 256;
    const int totalLR = localM * 256;
    for (int idx = tid * 2; idx < totalLR; idx += 256) {
        const int r = idx >> 8;
        const int c = idx & 255;
        const float2 v = __ldg(reinterpret_cast<const float2 *>(lowRankBase + idx));
        *reinterpret_cast<half2 *>(&sLR[r][c]) = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();
    if (chBase >= channels) return;

    const half *aRow0 = (gid < localM) ? sLR[gid] : sLR[0];
    const half *aRow1 = (MAX_M > 8 && (gid + 8) < localM) ? sLR[gid + 8] : sLR[0];
    const int c0 = chBase + tid4 * 2;
    const int c1 = c0 + 1;
    const int myCh = chBase + gid;
    constexpr int perRow = 2 * 132; // rank == 256 -> 2 FP8 blocks

    float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint8_t *wRow = (myCh < channels) ? (weight + size_t(g * channels + myCh) * perRow) : nullptr;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint8_t *bPtr = wRow + size_t(blk) * 132;
            const float myScale = wRow ? (__ldg(reinterpret_cast<const float *>(bPtr + 128)) * 256.0f) : 0.0f;
            const float sC0 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3));
            const float sC1 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3) + 4);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int baseOff = (q << 5) + (tid4 << 3);
                const uint32_t ww0 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff) : 0u;
                const uint32_t ww1 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff + 4) : 0u;
                const int colOff = (blk << 7) + baseOff;
                const uint4 a0q = *reinterpret_cast<const uint4 *>(aRow0 + colOff);
                uint4 a1q = make_uint4(0, 0, 0, 0);
                if constexpr (MAX_M > 8) a1q = *reinterpret_cast<const uint4 *>(aRow1 + colOff);
                const uint32_t b0 = Sm75Fp16FileFp8PairToH2(ww0, 0), b1 = Sm75Fp16FileFp8PairToH2(ww0, 1);
                const uint32_t b2 = Sm75Fp16FileFp8PairToH2(ww1, 0), b3 = Sm75Fp16FileFp8PairToH2(ww1, 1);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                      "r"(a0q.y), "r"(a1q.y), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                      "r"(a0q.w), "r"(a1q.w), "r"(b3));
            }
            v0 = fmaf(d0, sC0, v0);
            v1 = fmaf(d1, sC1, v1);
            if constexpr (MAX_M > 8) {
                v2 = fmaf(d2, sC0, v2);
                v3 = fmaf(d3, sC1, v3);
            }
        }
        if (gid < localM) {
            const float *nRow = normalized + size_t(rowBase + gid) * (4 * channels) + size_t(g) * channels;
            if (c0 < channels) mix0 = fmaf(__ldg(nRow + c0), 1.0f / (1.0f + __expf(-v0)), mix0);
            if (c1 < channels) mix1 = fmaf(__ldg(nRow + c1), 1.0f / (1.0f + __expf(-v1)), mix1);
        }
        if constexpr (MAX_M > 8) {
            if (gid + 8 < localM) {
                const float *nRow = normalized + size_t(rowBase + gid + 8) * (4 * channels) + size_t(g) * channels;
                if (c0 < channels) mix2 = fmaf(__ldg(nRow + c0), 1.0f / (1.0f + __expf(-v2)), mix2);
                if (c1 < channels) mix3 = fmaf(__ldg(nRow + c1), 1.0f / (1.0f + __expf(-v3)), mix3);
            }
        }
    }

    auto toOut = [](float v) -> OutT {
        if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(v);
        else return v;
    };
    if (gid < localM) {
        OutT *oRow = output + size_t(rowBase + gid) * channels;
        if (c0 < channels) oRow[c0] = toOut(mix0 * 0.25f);
        if (c1 < channels) oRow[c1] = toOut(mix1 * 0.25f);
    }
    if constexpr (MAX_M > 8) {
        if (gid + 8 < localM) {
            OutT *oRow = output + size_t(rowBase + gid + 8) * channels;
            if (c0 < channels) oRow[c0] = toOut(mix2 * 0.25f);
            if (c1 < channels) oRow[c1] = toOut(mix3 * 0.25f);
        }
    }
}

// Wave 4D-2 Opt C1: Multi-Row (M=9..64) SM75 W8A16 TC Fused HC Up (rank=256 FP8) + 4-Group Sigmoid Mix!
// 256 CTAs x 64T (2 warps/CTA split g=0,1 vs g=2,3): reads FP8 upWeight ONCE across all TILES_16*16 rows
// (167 MB vs 324 MB Dual-FP16!), reads L1-resident FP16 lowRank (24 KiB in 32 KiB L1!), reads FP16
// halfNormalized (60.8 MB vs 121.5 MB FP32!), and accumulates mix in sMix[2][MAX_M][9] (3.4 KiB SMEM)
// to save 12-16 regs/thread and achieve 8 CTAs/SM occupancy with STACK:0 across all TILES_16=1..4!
template <int TILES_16, typename NormT, typename OutT>
__global__ __launch_bounds__(64, (TILES_16 <= 3) ? 8 : 6)
void Sm75W8A16TcHyperMixMultiRowFp8Kernel(
        const NormT * __restrict__ normalized,
        const half * __restrict__ lowRank,
        const uint8_t * __restrict__ weight,
        OutT * __restrict__ output,
        int M, int channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(TILES_16 >= 1 && TILES_16 <= 4);
    constexpr int MAX_M = TILES_16 * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int chBase = blockIdx.x * 8;
    if (chBase >= channels) return;

    const int c0 = chBase + tid4 * 2;
    const int c1 = c0 + 1;
    const int lc0 = tid4 * 2;
    const int lc1 = lc0 + 1;
    const int myCh = chBase + gid;
    constexpr int perRow = 2 * 132; // rank == 256 -> 2 FP8 blocks

    auto toF32 = [](NormT v) -> float {
        if constexpr (std::is_same_v<NormT, half>) return __half2float(v);
        else return v;
    };

    __shared__ float sMix[2][MAX_M][9];

#pragma unroll 1
    for (int lg = 0; lg < 2; ++lg) {
        const int g = warp * 2 + lg;
        const uint8_t *wRow = (myCh < channels) ? (weight + size_t(g * channels + myCh) * perRow) : nullptr;
        float v[TILES_16][4];
#pragma unroll
        for (int t = 0; t < TILES_16; ++t) {
            v[t][0] = 0.0f; v[t][1] = 0.0f; v[t][2] = 0.0f; v[t][3] = 0.0f;
        }
#pragma unroll 1
        for (int blk = 0; blk < 2; ++blk) {
            const uint8_t *bPtr = wRow + size_t(blk) * 132;
            const float myScale = wRow ? (__ldg(reinterpret_cast<const float *>(bPtr + 128)) * 256.0f) : 0.0f;
            const float sC0 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3));
            const float sC1 = __shfl_sync(0xffffffffu, myScale, (tid4 << 3) + 4);
            float d[TILES_16][4];
#pragma unroll
            for (int t = 0; t < TILES_16; ++t) {
                d[t][0] = 0.0f; d[t][1] = 0.0f; d[t][2] = 0.0f; d[t][3] = 0.0f;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int baseOff = (q << 5) + (tid4 << 3);
                const uint32_t ww0 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff) : 0u;
                const uint32_t ww1 = wRow ? Sm75Fp16FileLdCsU32(bPtr + baseOff + 4) : 0u;
                const uint32_t b0 = Sm75Fp16FileFp8PairToH2(ww0, 0), b1 = Sm75Fp16FileFp8PairToH2(ww0, 1);
                const uint32_t b2 = Sm75Fp16FileFp8PairToH2(ww1, 0), b3 = Sm75Fp16FileFp8PairToH2(ww1, 1);
                const int colOff = (blk << 7) + baseOff;
#pragma unroll
                for (int t = 0; t < TILES_16; ++t) {
                    const int r0 = t * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint4 a0q = (r0 < M)
                        ? __ldg(reinterpret_cast<const uint4 *>(lowRank + size_t(r0) * 256 + colOff))
                        : make_uint4(0, 0, 0, 0);
                    const uint4 a1q = (r1 < M)
                        ? __ldg(reinterpret_cast<const uint4 *>(lowRank + size_t(r1) * 256 + colOff))
                        : make_uint4(0, 0, 0, 0);
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                        : "r"(a0q.x), "r"(a1q.x), "r"(b0),
                          "r"(a0q.y), "r"(a1q.y), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                        : "r"(a0q.z), "r"(a1q.z), "r"(b2),
                          "r"(a0q.w), "r"(a1q.w), "r"(b3));
                }
            }
#pragma unroll
            for (int t = 0; t < TILES_16; ++t) {
                v[t][0] = fmaf(d[t][0], sC0, v[t][0]);
                v[t][1] = fmaf(d[t][1], sC1, v[t][1]);
                v[t][2] = fmaf(d[t][2], sC0, v[t][2]);
                v[t][3] = fmaf(d[t][3], sC1, v[t][3]);
            }
        }
#pragma unroll
        for (int t = 0; t < TILES_16; ++t) {
            const int r0 = t * 16 + gid;
            if (r0 < M) {
                const NormT *nRow = normalized + size_t(r0) * (4 * channels) + size_t(g) * channels;
                const float m0 = (c0 < channels) ? (toF32(__ldg(nRow + c0)) / (1.0f + __expf(-v[t][0]))) : 0.0f;
                const float m1 = (c1 < channels) ? (toF32(__ldg(nRow + c1)) / (1.0f + __expf(-v[t][1]))) : 0.0f;
                if (lg == 0) { sMix[warp][r0][lc0] = m0; sMix[warp][r0][lc1] = m1; }
                else { sMix[warp][r0][lc0] += m0; sMix[warp][r0][lc1] += m1; }
            }
            const int r1 = r0 + 8;
            if (r1 < M) {
                const NormT *nRow = normalized + size_t(r1) * (4 * channels) + size_t(g) * channels;
                const float m2 = (c0 < channels) ? (toF32(__ldg(nRow + c0)) / (1.0f + __expf(-v[t][2]))) : 0.0f;
                const float m3 = (c1 < channels) ? (toF32(__ldg(nRow + c1)) / (1.0f + __expf(-v[t][3]))) : 0.0f;
                if (lg == 0) { sMix[warp][r1][lc0] = m2; sMix[warp][r1][lc1] = m3; }
                else { sMix[warp][r1][lc0] += m2; sMix[warp][r1][lc1] += m3; }
            }
        }
    }

    __syncthreads();
    if (warp == 1) {
        auto toOut = [](float val) -> OutT {
            if constexpr (std::is_same_v<OutT, half>) return __float2half_rn(val);
            else return val;
        };
#pragma unroll
        for (int t = 0; t < TILES_16; ++t) {
            const int r0 = t * 16 + gid;
            if (r0 < M) {
                OutT *oRow = output + size_t(r0) * channels;
                if (c0 < channels) oRow[c0] = toOut((sMix[0][r0][lc0] + sMix[1][r0][lc0]) * 0.25f);
                if (c1 < channels) oRow[c1] = toOut((sMix[0][r0][lc1] + sMix[1][r0][lc1]) * 0.25f);
            }
            const int r1 = r0 + 8;
            if (r1 < M) {
                OutT *oRow = output + size_t(r1) * channels;
                if (c0 < channels) oRow[c0] = toOut((sMix[0][r1][lc0] + sMix[1][r1][lc0]) * 0.25f);
                if (c1 < channels) oRow[c1] = toOut((sMix[0][r1][lc1] + sMix[1][r1][lc1]) * 0.25f);
            }
        }
    }
#endif
}
#endif

static bool Qwen4RunProjectedMix(const fastllm::Data *scales, const fastllm::Data *weight,
        const fastllm::Data &normalized,
        const fastllm::Data &lowRank,
        fastllm::Data &upWeight,
        fastllm::Data &output, int groups,
        const fastllm::Data *halfNormalized = nullptr) {
    const bool factoredBf16 = (halfNormalized != nullptr && normalized.dataType == fastllm::DataType::BFLOAT16);
    const bool isFp8Up = (upWeight.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128);
    if (normalized.dataDevice != fastllm::DataDevice::CUDA ||
        lowRank.dataDevice != fastllm::DataDevice::CUDA ||
        upWeight.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        (normalized.dataType != fastllm::DataType::FLOAT32 && !factoredBf16) ||
        (lowRank.dataType != fastllm::FLOAT32 && lowRank.dataType != fastllm::FLOAT16) ||
        (!isFp8Up && upWeight.dataType != fastllm::DataType::FLOAT16) ||
        normalized.dims.empty() || lowRank.dims.empty() ||
        upWeight.dims.size() != 2 || groups <= 0 ||
        normalized.dims.back() % groups != 0 ||
        lowRank.dims.back() != upWeight.dims[1] ||
        normalized.dims.back() != upWeight.dims[0]) {
        return false;
    }
    const int m = lowRank.dims.back();
    const int n = (int)(lowRank.Count(0) / m);
    const int k = upWeight.dims[0];
    if (isFp8Up) {
        const bool isFp16LowRank = (lowRank.dataType == fastllm::FLOAT16);
        if (FastllmCudaRuntimeArch() != 75 || scales != nullptr || groups != 4 ||
            n < 1 || n > 64 || (m & 127) != 0 ||
            (!isFp16LowRank && lowRank.dataType != fastllm::FLOAT32) ||
            normalized.dataType != fastllm::FLOAT32 ||
            (output.dataType != fastllm::FLOAT32 && output.dataType != fastllm::FLOAT16) ||
            normalized.Count(0) != (uint64_t)n * k) {
            return false;
        }
        const int channels = k / 4;
        if (output.Count(0) != (uint64_t)n * channels || !normalized.cudaData || !lowRank.cudaData || !upWeight.cudaData) {
            return false;
        }
        output.Allocate(false);
        if (!output.cudaData) return false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (isFp16LowRank && n >= 9 && n <= 64 && m == 256 && (channels & 7) == 0 &&
            (uintptr_t(lowRank.cudaData) & 15u) == 0u) {
            const bool useHalfNorm = (halfNormalized != nullptr && halfNormalized->dataType == fastllm::FLOAT16 &&
                                      halfNormalized->cudaData != nullptr && halfNormalized->Count(0) == (uint64_t)n * k);
            const int gxMr = (channels + 7) >> 3;
            auto launchMr = [&](auto tilesTag) {
                constexpr int T16 = decltype(tilesTag)::value;
                if (useHalfNorm) {
                    if (output.dataType == fastllm::FLOAT16) {
                        Sm75W8A16TcHyperMixMultiRowFp8Kernel<T16, half, half><<<gxMr, 64, 0, cudaStreamPerThread>>>(
                            (const half *)halfNormalized->cudaData, (const half *)lowRank.cudaData,
                            (const uint8_t *)upWeight.cudaData, (half *)output.cudaData, n, channels);
                    } else {
                        Sm75W8A16TcHyperMixMultiRowFp8Kernel<T16, half, float><<<gxMr, 64, 0, cudaStreamPerThread>>>(
                            (const half *)halfNormalized->cudaData, (const half *)lowRank.cudaData,
                            (const uint8_t *)upWeight.cudaData, (float *)output.cudaData, n, channels);
                    }
                } else {
                    if (output.dataType == fastllm::FLOAT16) {
                        Sm75W8A16TcHyperMixMultiRowFp8Kernel<T16, float, half><<<gxMr, 64, 0, cudaStreamPerThread>>>(
                            (const float *)normalized.cudaData, (const half *)lowRank.cudaData,
                            (const uint8_t *)upWeight.cudaData, (half *)output.cudaData, n, channels);
                    } else {
                        Sm75W8A16TcHyperMixMultiRowFp8Kernel<T16, float, float><<<gxMr, 64, 0, cudaStreamPerThread>>>(
                            (const float *)normalized.cudaData, (const half *)lowRank.cudaData,
                            (const uint8_t *)upWeight.cudaData, (float *)output.cudaData, n, channels);
                    }
                }
                return cudaGetLastError() == cudaSuccess;
            };
            if (n <= 16) return launchMr(std::integral_constant<int, 1>{});
            if (n <= 32) return launchMr(std::integral_constant<int, 2>{});
            if (n <= 48) return launchMr(std::integral_constant<int, 3>{});
            return launchMr(std::integral_constant<int, 4>{});
        }
        if (isFp16LowRank) return false;
        if (Sm75Fp16FileW8A16TcEnabledBit(n, 0x10u, 0x20u) && n >= 2 && n <= 64 && m == 256 && (channels & 7) == 0) {
            const int gxTc = (channels + 31) >> 5;
            if (n <= 8) {
                if (output.dataType == fastllm::FLOAT16) {
                    Sm75W8A16TcHyperMixFp8Kernel<8, half><<<dim3(gxTc, 1), 128, 0, cudaStreamPerThread>>>(
                        (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                        (const uint8_t *)upWeight.cudaData, (half *)output.cudaData, n, channels);
                } else {
                    Sm75W8A16TcHyperMixFp8Kernel<8, float><<<dim3(gxTc, 1), 128, 0, cudaStreamPerThread>>>(
                        (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                        (const uint8_t *)upWeight.cudaData, (float *)output.cudaData, n, channels);
                }
            } else {
                const int gyTc = (n + 15) >> 4;
                if (output.dataType == fastllm::FLOAT16) {
                    Sm75W8A16TcHyperMixFp8Kernel<16, half><<<dim3(gxTc, gyTc), 128, 0, cudaStreamPerThread>>>(
                        (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                        (const uint8_t *)upWeight.cudaData, (half *)output.cudaData, n, channels);
                } else {
                    Sm75W8A16TcHyperMixFp8Kernel<16, float><<<dim3(gxTc, gyTc), 128, 0, cudaStreamPerThread>>>(
                        (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                        (const uint8_t *)upWeight.cudaData, (float *)output.cudaData, n, channels);
                }
            }
            return cudaGetLastError() == cudaSuccess;
        }
#endif
        const int gx = (channels + 7) >> 3;
        auto launchFp8Mix = [&](auto rowsTag, int gy) {
            constexpr int R = decltype(rowsTag)::value;
            if (output.dataType == fastllm::FLOAT16) {
                FastllmSm75HyperMixFp8Block128Kernel<R, half><<<dim3(gx, gy), 128, 0, cudaStreamPerThread>>>(
                    (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                    (const uint8_t *)upWeight.cudaData, (half *)output.cudaData, m, channels);
            } else {
                FastllmSm75HyperMixFp8Block128Kernel<R, float><<<dim3(gx, gy), 128, 0, cudaStreamPerThread>>>(
                    (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                    (const uint8_t *)upWeight.cudaData, (float *)output.cudaData, m, channels);
            }
            return cudaGetLastError() == cudaSuccess;
        };
        if (n == 1) return launchFp8Mix(std::integral_constant<int, 1>{}, 1);
        if (n == 2) return launchFp8Mix(std::integral_constant<int, 2>{}, 1);
        if (n == 3) return launchFp8Mix(std::integral_constant<int, 3>{}, 1);
        if (n == 4) return launchFp8Mix(std::integral_constant<int, 4>{}, 1);
        if (n == 5) return launchFp8Mix(std::integral_constant<int, 5>{}, 1);
        if (n == 6) return launchFp8Mix(std::integral_constant<int, 6>{}, 1);
        if (n == 7) return launchFp8Mix(std::integral_constant<int, 7>{}, 1);
        if (n == 8) return launchFp8Mix(std::integral_constant<int, 8>{}, 1);
        return launchFp8Mix(std::integral_constant<int, 1>{}, n);
    }
#ifdef CUDA_NO_TENSOR_CORE
    if (FastllmCudaRuntimeArch() != 60 || n < 2 || n >= 8) return false;
#endif
    if (normalized.Count(0) != (uint64_t)n * k) {
        return false;
    }
    if (n == 1 && lowRank.dataType == fastllm::FLOAT32 && m == 320 && k == 10240 && groups == 4 &&
        output.dataType == fastllm::FLOAT32 && !scales) {
        if (output.dataType != fastllm::DataType::FLOAT32 ||
            output.Count(0) != 2560 || normalized.cudaData == nullptr ||
            lowRank.cudaData == nullptr || upWeight.cudaData == nullptr) {
            return false;
        }
        output.Allocate(false);
        if (output.cudaData == nullptr) {
            return false;
        }
        FastllmQwen4HyperMixDecodeKernel<<<1280, 256>>>(
            (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
            (const half*)upWeight.cudaData, (float*)output.cudaData);
        return cudaGetLastError() == cudaSuccess;
    }
    if (n == 1 && lowRank.dataType == fastllm::FLOAT32 && !scales &&
        fastllm::qwen4::SupportsSingleProjectedMix(upWeight, groups)) {
        const int channels = k / groups;
        if ((output.dataType != fastllm::DataType::FLOAT32 &&
             output.dataType != fastllm::DataType::FLOAT16) ||
            output.Count(0) != (uint64_t)channels || normalized.cudaData == nullptr ||
            lowRank.cudaData == nullptr || upWeight.cudaData == nullptr) {
            return false;
        }
        output.Allocate(false);
        if (output.cudaData == nullptr) {
            return false;
        }
#if !defined(USE_ROCM)
        if (FastllmCudaRuntimeArch() >= 120 &&
            Qwen4HasKernelImage<FastllmQwen4HyperMixV8DecodeSm120Kernel<half, false>, 120>() &&
            m == 256 && groups == 4 && (channels % 4) == 0 &&
            ((uintptr_t(lowRank.cudaData) & 15) == 0) &&
            ((uintptr_t(upWeight.cudaData) & 31) == 0)) {
            const int v8Blocks = channels / 4;
#if CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(v8Blocks); cfg.blockDim = dim3(64); cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                    ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixV8DecodeSm120Kernel<half, true>,
                        (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (half*)output.cudaData, channels)
                    : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixV8DecodeSm120Kernel<float, true>,
                        (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (float*)output.cudaData, channels);
                if (rc == cudaSuccess) return true;
            }
#endif
            if (output.dataType == fastllm::DataType::FLOAT16) {
                FastllmQwen4HyperMixV8DecodeSm120Kernel<half, false><<<v8Blocks, 64, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (half*)output.cudaData, channels);
            } else {
                FastllmQwen4HyperMixV8DecodeSm120Kernel<float, false><<<v8Blocks, 64, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (float*)output.cudaData, channels);
            }
            if (cudaGetLastError() == cudaSuccess) return true;
        }
#endif
        constexpr int WARPS = 8;
        const int blocks = (channels + WARPS - 1) / WARPS;
        bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if (Qwen4HyperProjectSupportsPdl()) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(WARPS * 32); cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
            cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixGeneralDecodeKernel<WARPS, half, true>,
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (half*)output.cudaData, m, channels)
                : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixGeneralDecodeKernel<WARPS, float, true>,
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (float*)output.cudaData, m, channels);
            launchedPdl = (rc == cudaSuccess);
        }
#endif
        if (!launchedPdl) {
            if (output.dataType == fastllm::DataType::FLOAT16) {
                FastllmQwen4HyperMixGeneralDecodeKernel<WARPS, half, false><<<blocks, WARPS * 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (half*)output.cudaData, m, channels);
            } else {
                FastllmQwen4HyperMixGeneralDecodeKernel<WARPS, float, false><<<blocks, WARPS * 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (float*)output.cudaData, m, channels);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    // The SIMT small-row kernel handles up to eight rows. Larger tiles
    // require the SM80 tensor-core kernel; otherwise use the GEMM below.
#if !defined(USE_ROCM)
    const int arch = FastllmCudaRuntimeArch();
    const bool mixTc = (m & 7) == 0 && arch >= 75;
    const bool wideMix = arch == 120 && n > 32 && n <= 256 && m == 256 && k == 8192 && groups == 4 &&
        lowRank.dataType == fastllm::FLOAT16 && (!scales || (n > 64 && weight)) &&
        ((uintptr_t(normalized.cudaData) | uintptr_t(output.cudaData) |
          uintptr_t(scales ? weight->cudaData : nullptr)) & 7) == 0 &&
        Qwen4HasKernelImage<Qwen4MixWarpKernel<float>, 80>();
    const int mixTcMaxN = mixTc ? (wideMix ? 256 : 64) : (arch == 70 ? 7 : 8);
#else
    constexpr bool mixTc = false, wideMix = false;
    constexpr int mixTcMaxN = 8;
#endif
    const bool lrIsHalf = (lowRank.dataType == fastllm::FLOAT16);
    if (n >= 2 && n <= mixTcMaxN &&
        (!lrIsHalf || mixTc) && (!scales || wideMix) &&
        fastllm::qwen4::SupportsSingleProjectedMix(upWeight, groups) &&
        ((uintptr_t(lowRank.cudaData) | uintptr_t(upWeight.cudaData)) & 15) == 0) {
        const int channels = k / groups;
        if ((output.dataType != fastllm::DataType::FLOAT32 &&
             output.dataType != fastllm::DataType::FLOAT16) ||
            output.Count(0) != (uint64_t)n * channels || normalized.cudaData == nullptr ||
            lowRank.cudaData == nullptr || upWeight.cudaData == nullptr) {
            return false;
        }
        output.Allocate(false);
        if (output.cudaData == nullptr) {
            return false;
        }
#if !defined(USE_ROCM)
        if (arch >= 120 && lrIsHalf && n >= 2 && n <= 8 &&
            Qwen4HasKernelImage<FastllmQwen4HyperMixDirectTcV8Sm120Kernel<half, false>, 120>() &&
            m == 256 && groups == 4 && (channels % 4) == 0 &&
            ((uintptr_t(lowRank.cudaData) | uintptr_t(upWeight.cudaData)) & 31) == 0) {
            const int v8Grid = channels / 4;
#if CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(v8Grid); cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                    ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixDirectTcV8Sm120Kernel<half, true>,
                        (const float*)normalized.cudaData, (const half*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (half*)output.cudaData, n, channels)
                    : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixDirectTcV8Sm120Kernel<float, true>,
                        (const float*)normalized.cudaData, (const half*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (float*)output.cudaData, n, channels);
                if (rc == cudaSuccess) return true;
            }
#endif
            if (output.dataType == fastllm::DataType::FLOAT16) {
                FastllmQwen4HyperMixDirectTcV8Sm120Kernel<half, false><<<v8Grid, 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const half*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (half*)output.cudaData, n, channels);
            } else {
                FastllmQwen4HyperMixDirectTcV8Sm120Kernel<float, false><<<v8Grid, 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const half*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (float*)output.cudaData, n, channels);
            }
            if (cudaGetLastError() == cudaSuccess) return true;
        }
        if (mixTc) {
            const int gridX = (channels + 15) / 16;
            if (wideMix && n > 64) {
                const auto run = [&](auto *dst) {
                    using T = std::remove_pointer_t<decltype(dst)>;
                    const dim3 grid(channels / 32, (n + 31) / 32);
                    const auto *a = static_cast<const float *>(normalized.cudaData);
                    const auto *x = static_cast<const half *>(lowRank.cudaData);
                    const auto *w = static_cast<const half *>(upWeight.cudaData);
                    if (scales) Qwen4MixWarpKernel<T, true><<<grid, 128, 0, cudaStreamPerThread>>>(
                        a, x, w, dst, n, static_cast<const float *>(scales->cudaData),
                        static_cast<const float *>(weight->cudaData));
                    else Qwen4MixWarpKernel<T><<<grid, 128, 0, cudaStreamPerThread>>>(a, x, w, dst, n, nullptr, nullptr);
                };
                if (output.dataType == fastllm::FLOAT16) run(static_cast<half *>(output.cudaData));
                else run(static_cast<float *>(output.cudaData));
                return cudaGetLastError() == cudaSuccess;
            }
            if (arch >= 80 && (n <= 8 || (arch >= 120 && n <= 32) || wideMix)) {
                auto launchV2Typed = [&](auto rtTag, auto stgTag, auto *inPtrTag) {
                    constexpr int RT = decltype(rtTag)::value;
                    constexpr int STG = decltype(stgTag)::value;
                    using InT = std::remove_cv_t<std::remove_pointer_t<decltype(inPtrTag)>>;
                    const dim3 grid(gridX, (n + RT - 1) / RT);
#if CUDART_VERSION >= 12000
                    if (Qwen4HyperProjectSupportsPdl()) {
                        cudaLaunchAttribute attr{};
                        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                        attr.val.programmaticStreamSerializationAllowed = 1;
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim = grid;
                        cfg.blockDim = dim3(128);
                        cfg.dynamicSmemBytes = 0;
                        cfg.stream = cudaStreamPerThread;
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                        cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                            ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCV2Kernel<RT, InT, half, STG, true>,
                                (const float*)normalized.cudaData, inPtrTag,
                                (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels)
                            : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCV2Kernel<RT, InT, float, STG, true>,
                                (const float*)normalized.cudaData, inPtrTag,
                                (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                        if (rc == cudaSuccess) return true;
                    }
#endif
                    if (output.dataType == fastllm::DataType::FLOAT16) {
                        FastllmQwen4HyperMixTCV2Kernel<RT, InT, half, STG, false><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, inPtrTag,
                            (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels);
                    } else {
                        FastllmQwen4HyperMixTCV2Kernel<RT, InT, float, STG, false><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, inPtrTag,
                            (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                    }
                    return cudaGetLastError() == cudaSuccess;
                };
                auto dispatchV2 = [&](auto rtTag, auto stgTag) {
                    if (lrIsHalf) return launchV2Typed(rtTag, stgTag, (const half*)lowRank.cudaData);
                    return launchV2Typed(rtTag, stgTag, (const float*)lowRank.cudaData);
                };
                if (n <= 8) return dispatchV2(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
                if (n <= 32) return dispatchV2(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
                return dispatchV2(std::integral_constant<int, 32>{}, std::integral_constant<int, 3>{});
            }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
            if (arch == 75 && !scales && !lrIsHalf &&
                n >= 17 && n <= 32 && m == 256 && channels == 2048 && groups == 4 &&
                ((uintptr_t(normalized.cudaData) & 15) == 0) &&
                ((uintptr_t(lowRank.cudaData) & 15) == 0) &&
                ((uintptr_t(upWeight.cudaData) & 15) == 0)) {
                const auto launch = [&](auto ntTag, auto kwTag, auto *out) {
                    using Out = std::remove_pointer_t<decltype(out)>;
                    constexpr auto kernel = FastllmQwen4HyperMixSm75NoSmemKernel<
                        decltype(ntTag)::value, decltype(kwTag)::value, Out>;
                    if (!Qwen4HasKernelImage<kernel, 75>()) return false;
                    kernel<<<gridX, 4 * decltype(kwTag)::value * 32, 0, cudaStreamPerThread>>>(
                        (const float *)normalized.cudaData, (const float *)lowRank.cudaData,
                        (const half *)upWeight.cudaData, out, n, m, channels);
                    return cudaGetLastError() == cudaSuccess;
                };
                const auto mix = [&](auto *out) {
                    if (n <= 24) return launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, out);
                    return launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, out);
                };
                if (output.dataType == fastllm::DataType::FLOAT16
                    ? mix(static_cast<half *>(output.cudaData))
                    : mix(static_cast<float *>(output.cudaData))) return true;
            }
#endif
            if (n <= 8 && !lrIsHalf) {
#if CUDART_VERSION >= 12000
                if (Qwen4HyperProjectSupportsPdl()) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(gridX);
                    cfg.blockDim = dim3(256);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                        ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCKernel<half, true>,
                            (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                            (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels)
                        : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCKernel<float, true>,
                            (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                            (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                    if (rc == cudaSuccess) return true;
                }
#endif
                if (arch == 75 && (m & 63) == 0 && m >= 64) {
                    if (output.dataType == fastllm::DataType::FLOAT16) {
                        FastllmQwen4HyperMixSm75TC4WKernel<half><<<gridX, 128, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                            (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels);
                    } else {
                        FastllmQwen4HyperMixSm75TC4WKernel<float><<<gridX, 128, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                            (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
                if (output.dataType == fastllm::DataType::FLOAT16) {
                    FastllmQwen4HyperMixTCKernel<half, false><<<gridX, 256, 0, cudaStreamPerThread>>>(
                        (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels);
                } else {
                    FastllmQwen4HyperMixTCKernel<float, false><<<gridX, 256, 0, cudaStreamPerThread>>>(
                        (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                        (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                }
                return cudaGetLastError() == cudaSuccess;
            } else {
                auto launchMultiTyped = [&](auto rowTileTag, auto *inPtrTag) {
                    constexpr int RT = decltype(rowTileTag)::value;
                    using InT = std::remove_cv_t<std::remove_pointer_t<decltype(inPtrTag)>>;
                    const dim3 grid(gridX, (n + RT - 1) / RT);
#if CUDART_VERSION >= 12000
                    if (Qwen4HyperProjectSupportsPdl()) {
                        cudaLaunchAttribute attr{};
                        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                        attr.val.programmaticStreamSerializationAllowed = 1;
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim = grid;
                        cfg.blockDim = dim3(256);
                        cfg.dynamicSmemBytes = 0;
                        cfg.stream = cudaStreamPerThread;
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                        cudaError_t rc = (output.dataType == fastllm::DataType::FLOAT16)
                            ? cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCMultiKernel<RT, InT, half, true>,
                                (const float*)normalized.cudaData, inPtrTag,
                                (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels)
                            : cudaLaunchKernelEx(&cfg, FastllmQwen4HyperMixTCMultiKernel<RT, InT, float, true>,
                                (const float*)normalized.cudaData, inPtrTag,
                                (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                        if (rc == cudaSuccess) return true;
                    }
#endif
                    if (output.dataType == fastllm::DataType::FLOAT16) {
                        FastllmQwen4HyperMixTCMultiKernel<RT, InT, half, false><<<grid, 256, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, inPtrTag,
                            (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels);
                    } else {
                        FastllmQwen4HyperMixTCMultiKernel<RT, InT, float, false><<<grid, 256, 0, cudaStreamPerThread>>>(
                            (const float*)normalized.cudaData, inPtrTag,
                            (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
                    }
                    return cudaGetLastError() == cudaSuccess;
                };
                auto launchMulti = [&](auto rowTileTag) {
                    if (lrIsHalf) return launchMultiTyped(rowTileTag, (const half*)lowRank.cudaData);
                    return launchMultiTyped(rowTileTag, (const float*)lowRank.cudaData);
                };
                if (n <= 16) return launchMulti(std::integral_constant<int, 16>{});
                if (n <= 32) return launchMulti(std::integral_constant<int, 32>{});
                return launchMulti(std::integral_constant<int, 64>{});
            }
        }
#endif
        if (n > 8) return false;
        constexpr int WARPS = 8;
        const int grid = (channels + WARPS - 1) / WARPS;
        auto launchMix = [&](auto staticRows) {
            constexpr int SR = decltype(staticRows)::value;
            if (output.dataType == fastllm::DataType::FLOAT16) {
                FastllmQwen4HyperMixMultiRowKernel<WARPS, SR, half><<<grid, WARPS * 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (half*)output.cudaData, n, m, channels);
            } else {
                FastllmQwen4HyperMixMultiRowKernel<WARPS, SR, float><<<grid, WARPS * 32, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const float*)lowRank.cudaData,
                    (const half*)upWeight.cudaData, (float*)output.cudaData, n, m, channels);
            }
        };
        if (n == 2) launchMix(std::integral_constant<int, 2>{});
        else if (n == 3) launchMix(std::integral_constant<int, 3>{});
        else if (n == 4) launchMix(std::integral_constant<int, 4>{});
        else if (n == 8) launchMix(std::integral_constant<int, 8>{});
        else launchMix(std::integral_constant<int, 0>{});
        return cudaGetLastError() == cudaSuccess;
    }
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (n < 8) {
        return false;
    }

    void *cudaInput = FastllmCudaPrepareInput(lowRank);
    const bool convert = lowRank.dataType == fastllm::FLOAT32;
    half *cudaFp16Input =
        convert ? (half*)FastllmCudaMalloc((size_t)n * m * sizeof(half)) : (half*)cudaInput;
    if (cudaInput == nullptr || cudaFp16Input == nullptr) {
        if (cudaInput != nullptr) FastllmCudaFinishInput(lowRank, cudaInput);
        if (convert && cudaFp16Input != nullptr) FastllmCudaFree(cudaFp16Input);
        return false;
    }
    if (convert) {
        const int inputLength = n * m;
        const int threads = std::min(256, inputLength);
        FastllmCudaFloat2HalfKernel<<<(inputLength-1)/threads+1, threads>>>(
            static_cast<float *>(cudaInput), cudaFp16Input, inputLength);
    }
#ifndef USE_ROCM
    static const bool enableFusedHcUp = []() {
        const char *e = std::getenv("FASTLLM_QWEN4_FUSED_HC_UP");
        return !(e && e[0] == '0');
    }();
    if (enableFusedHcUp && scales && halfNormalized && FastllmCudaRuntimeArch() == 75 &&
        groups == 4 && m == 256 && (k % 512) == 0 && n >= 32 &&
        halfNormalized->dataDevice == fastllm::DataDevice::CUDA &&
        halfNormalized->dataType == fastllm::DataType::FLOAT16 &&
        halfNormalized->cudaData != nullptr &&
        (output.dataType == fastllm::DataType::FLOAT16 || output.dataType == fastllm::DataType::FLOAT32) &&
        ((uintptr_t(cudaFp16Input) | uintptr_t(upWeight.cudaData) | uintptr_t(halfNormalized->cudaData)) & 15u) == 0u) {
        output.Allocate(false);
        if (output.cudaData != nullptr) {
            const int channels = k / 4;
            const dim3 grid((n + 63) / 64, channels / 64);
            if (output.dataType == fastllm::DataType::FLOAT16) {
                FastllmQwen4FusedHyperUpMixSm75Kernel<half><<<grid, 256, 0, cudaStreamPerThread>>>(
                    cudaFp16Input, (const half *)upWeight.cudaData,
                    (const half *)halfNormalized->cudaData, (half *)output.cudaData, n, channels);
            } else {
                FastllmQwen4FusedHyperUpMixSm75Kernel<float><<<grid, 256, 0, cudaStreamPerThread>>>(
                    cudaFp16Input, (const half *)upWeight.cudaData,
                    (const half *)halfNormalized->cudaData, (float *)output.cudaData, n, channels);
            }
            const bool ok = (cudaGetLastError() == cudaSuccess);
            if (convert) FastllmCudaFree(cudaFp16Input);
            FastllmCudaFinishInput(lowRank, cudaInput);
            if (ok) return true;
        }
        if (convert) FastllmCudaFree(cudaFp16Input);
        FastllmCudaFinishInput(lowRank, cudaInput);
        return false;
    }
#endif
    fastllm::Data projected(fastllm::DataType::FLOAT16);
    projected.Resize(normalized.dims);
    projected.ToDevice(fastllm::DataDevice::CUDA,
                       normalized.dataDeviceIds);
    projected.Allocate(false);
    half *cudaProjected =
        (half*)FastllmCudaPrepareOutput(projected);
    if (cudaProjected == nullptr) {
        FastllmCudaFinishInput(lowRank, cudaInput);
        if (convert) FastllmCudaFree(cudaFp16Input);
        return false;
    }
    const half alpha = __float2half_rn(1.0f);
    const half beta = __float2half_rn(0.0f);
    bool projectionDone = false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (scales) {
        projectionDone = fastllm_bf16_lt::Matmul(cudaFp16Input, upWeight.cudaData, cudaProjected,
                        n, m, k, CUDA_R_16F, 0, true, CUBLAS_COMPUTE_16F) ||
                    TrySm70HalfPrefill(cudaFp16Input, upWeight.cudaData, cudaProjected, n, m, k);
    } else if (n >= 1 && n <= 32 && n >= fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        projectionDone = TryLaunchFp16Sm70<half, half, false>(
            cudaFp16Input, static_cast<const half *>(upWeight.cudaData), cudaProjected, nullptr, n, m, k);
    }
#endif
    const float alphaF = 1.0f, betaF = 0.0f;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (!projectionDone) {
        if (!scales) {
            status = cublasGemmEx(
                getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                k, n, m, &alphaF,
                (half*)upWeight.cudaData, CUDA_R_16F, m,
                cudaFp16Input, CUDA_R_16F, m, &betaF,
                cudaProjected, CUDA_R_16F, k, CUBLAS_COMPUTE_32F,
                static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        } else {
            status = cublasGemmEx(
                getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                k, n, m, &alpha,
                (half*)upWeight.cudaData, CUDA_R_16F, m,
                cudaFp16Input, CUDA_R_16F, m, &beta,
                cudaProjected, CUDA_R_16F, k, CUDA_R_16F,
                static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        }
    }
    if (convert) FastllmCudaFree(cudaFp16Input);
    FastllmCudaFinishInput(lowRank, cudaInput);
    FastllmCudaFinishOutput(projected, cudaProjected);
    if (status != CUBLAS_STATUS_SUCCESS ||
        cudaGetLastError() != cudaSuccess) {
        return false;
    }
    output.Allocate(false);
#ifndef USE_ROCM
    if (scales) {
        if (halfNormalized && FastllmCudaRuntimeArch() == 75 &&
            fastllm::qwen4::FinishHalfMix(*halfNormalized, projected, groups, output)) {
            return true;
        }
        return fastllm::qwen4::FinishFactoredMix(normalized, *scales, *weight, projected, groups, output);
    }
#endif
    return FastllmCudaQwen4HyperMixPromotedFloatLogits(normalized, projected, output, groups);
#endif
}

bool FastllmCudaQwen4HyperMixProjected(const fastllm::Data &normalized, const fastllm::Data &lowRank,
                                      fastllm::Data &upWeight, fastllm::Data &output, int groups) {
    return Qwen4RunProjectedMix(nullptr, nullptr, normalized, lowRank, upWeight, output, groups);
}

#ifndef USE_ROCM
bool fastllm::qwen4::TryFactoredMix(const Data &residual, const Data &scales, const Data &weight,
                                   const Data &lowRank, Data &up, int groups, Data &mixed) {
    if (groups != 4 || !residual.cudaData || residual.dims.empty() || residual.dims.back() % 16 ||
        residual.dataType != FLOAT32 || !scales.cudaData || !weight.cudaData || !up.cudaData ||
        lowRank.dataType != FLOAT32 || up.dataType != FLOAT16 || weight.dataType != FLOAT32 ||
        up.dataDeviceIds != residual.dataDeviceIds || weight.dataDeviceIds != residual.dataDeviceIds ||
        scales.dataDeviceIds != residual.dataDeviceIds || lowRank.dataDeviceIds != residual.dataDeviceIds ||
        scales.dims != std::vector<int>{int(residual.Count(0) / residual.dims.back()), groups} ||
        scales.dims.front() < 32 || !DenseOn(residual, residual.dataDeviceIds) ||
        !DenseOn(scales, residual.dataDeviceIds) || !DenseOn(weight, residual.dataDeviceIds) ||
        !DenseOn(lowRank, residual.dataDeviceIds) || !DenseOn(up, residual.dataDeviceIds)) return false;
    auto dims = residual.dims;
    dims.back() /= groups;
    return PrepareOutput(mixed, FLOAT32, dims, FastllmCudaGetDevice()) &&
           Qwen4RunProjectedMix(&scales, &weight, residual, lowRank, up, mixed, groups);
}
#endif

static bool Qwen4HyperProjectReference(
        const fastllm::Data &input, fastllm::Data &downWeight,
        fastllm::Data &injectionWeight, fastllm::Data &activated,
        fastllm::Data &injection, int groups) {
    const bool isFp8Down = (downWeight.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128);
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        downWeight.dataDevice != fastllm::DataDevice::CUDA ||
        injectionWeight.dataDevice != fastllm::DataDevice::CUDA ||
        activated.dataDevice != fastllm::DataDevice::CUDA ||
        injection.dataDevice != fastllm::DataDevice::CUDA ||
        (input.dataType != fastllm::DataType::FLOAT32 &&
         input.dataType != fastllm::DataType::FLOAT16) ||
        (!isFp8Down && downWeight.dataType != fastllm::DataType::FLOAT16) ||
        injectionWeight.dataType != fastllm::DataType::FLOAT16 ||
        (activated.dataType != fastllm::DataType::FLOAT32 &&
         activated.dataType != fastllm::DataType::FLOAT16) ||
        injection.dataType != fastllm::DataType::FLOAT32 ||
        input.dims.empty() || downWeight.dims.size() != 2 ||
        injectionWeight.dims.size() != 2 || groups <= 0 ||
        input.dims.back() != downWeight.dims[1] ||
        input.dims.back() != injectionWeight.dims[1] ||
        injectionWeight.dims[0] != groups || input.cudaData == nullptr ||
        downWeight.cudaData == nullptr || injectionWeight.cudaData == nullptr ||
        activated.cudaData == nullptr || injection.cudaData == nullptr) {
        return false;
    }

    const int m = input.dims.back();
    const int n = (int)(input.Count(0) / m);
    const int downRows = downWeight.dims[0];
    const int injectionRows = injectionWeight.dims[0];
    if (activated.Count(0) != (uint64_t)n * downRows ||
        injection.Count(0) != (uint64_t)n * injectionRows) {
        return false;
    }
    if (isFp8Down) {
        const bool isFp16Out = (activated.dataType == fastllm::DataType::FLOAT16);
        if (FastllmCudaRuntimeArch() != 75 ||
            (input.dataType != fastllm::DataType::FLOAT32 && input.dataType != fastllm::DataType::FLOAT16) ||
            (!isFp16Out && activated.dataType != fastllm::DataType::FLOAT32) ||
            n < 1 || n > 64 || (m & 127) != 0 ||
            ((uintptr_t(input.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15u) != 0u) {
            return false;
        }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (isFp16Out) {
            if (input.dataType != fastllm::DataType::FLOAT16 || n < 9 || n > 64 || m < 2048 ||
                (uintptr_t(downWeight.cudaData) & 3u) != 0u) {
                return false;
            }
            static std::atomic<uint64_t> fp8HpMrCarveMask{0};
            const int dev = FastllmCudaGetDevice();
            if (dev >= 0 && dev < 64 && !FastllmCudaGraphIsCapturingFast() &&
                !(fp8HpMrCarveMask.load(std::memory_order_relaxed) & (1ULL << dev))) {
                auto setMax = [](const void *fn) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        cudaGetLastError();
                    }
                };
                setMax((const void *)Sm75W8A16TcHyperProjectMultiRowFp8Kernel<16, half, 8>);
                setMax((const void *)Sm75W8A16TcHyperProjectMultiRowFp8Kernel<32, half, 8>);
                setMax((const void *)Sm75W8A16TcHyperProjectMultiRowFp8Kernel<48, half, 8>);
                setMax((const void *)Sm75W8A16TcHyperProjectMultiRowFp8Kernel<64, half, 8>);
                fp8HpMrCarveMask.fetch_or(1ULL << dev, std::memory_order_relaxed);
            }
            const int tcMTiles = (downRows + 15) / 16 + (injectionRows > 0 ? (injectionRows + 15) / 16 : 0);
            constexpr int splitK = 8;
            const int rowTile = (n <= 16) ? 16 : ((n <= 32) ? 32 : ((n <= 48) ? 48 : 64));
            SplitKWorkspace fp8MrScratch;
            if (tcMTiles > 64 || !fp8MrScratch.Prepare(tcMTiles, splitK, 16 * rowTile)) return false;
            const dim3 grid(tcMTiles, splitK);
            if (rowTile == 16) {
                Sm75W8A16TcHyperProjectMultiRowFp8Kernel<16, half, splitK><<<grid, 128, 0, cudaStreamPerThread>>>(
                    (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                    (const half *)injectionWeight.cudaData, (half *)activated.cudaData,
                    (float *)injection.cudaData, fp8MrScratch.partials, fp8MrScratch.counters,
                    n, m, downRows, injectionRows, groups);
            } else if (rowTile == 32) {
                Sm75W8A16TcHyperProjectMultiRowFp8Kernel<32, half, splitK><<<grid, 128, 0, cudaStreamPerThread>>>(
                    (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                    (const half *)injectionWeight.cudaData, (half *)activated.cudaData,
                    (float *)injection.cudaData, fp8MrScratch.partials, fp8MrScratch.counters,
                    n, m, downRows, injectionRows, groups);
            } else if (rowTile == 48) {
                Sm75W8A16TcHyperProjectMultiRowFp8Kernel<48, half, splitK><<<grid, 128, 0, cudaStreamPerThread>>>(
                    (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                    (const half *)injectionWeight.cudaData, (half *)activated.cudaData,
                    (float *)injection.cudaData, fp8MrScratch.partials, fp8MrScratch.counters,
                    n, m, downRows, injectionRows, groups);
            } else {
                Sm75W8A16TcHyperProjectMultiRowFp8Kernel<64, half, splitK><<<grid, 128, 0, cudaStreamPerThread>>>(
                    (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                    (const half *)injectionWeight.cudaData, (half *)activated.cudaData,
                    (float *)injection.cudaData, fp8MrScratch.partials, fp8MrScratch.counters,
                    n, m, downRows, injectionRows, groups);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (Sm75Fp16FileW8A16TcEnabledBit(n, 0x40u, 0x80u) && n >= 2 && n <= 16 && m >= 2048 &&
            (uintptr_t(downWeight.cudaData) & 3u) == 0u) {
            const int dev = FastllmCudaGetDevice();
            if (n <= 8 && (m & 127) == 0 && (uintptr_t(input.cudaData) & 15u) == 0u &&
                (injectionRows == 0 || (uintptr_t(injectionWeight.cudaData) & 15u) == 0u)) {
                static int s_hpSmCount[64] = {};
                int smCount = (dev >= 0 && dev < 64) ? s_hpSmCount[dev] : 0;
                if (smCount <= 0) {
                    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
                    if (smCount <= 0) smCount = 56;
                    if (dev >= 0 && dev < 64) s_hpSmCount[dev] = smCount;
                }
                const int totalCtas = 2 * smCount;
                const int injCtas = injectionRows;
                const int downCtas = totalCtas - injCtas;
                if (downCtas > 0 && downRows >= downCtas && (downRows + downCtas - 1) / downCtas <= 4) {
                    if (input.dataType == fastllm::DataType::FLOAT16) {
                        Sm75W8A16TcHyperProjectSmemBKernel<8, half><<<totalCtas, 256, 0, cudaStreamPerThread>>>(
                            (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, n, m, downRows, injectionRows, groups, downCtas);
                    } else {
                        Sm75W8A16TcHyperProjectSmemBKernel<8, float><<<totalCtas, 256, 0, cudaStreamPerThread>>>(
                            (const float *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, n, m, downRows, injectionRows, groups, downCtas);
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            static std::atomic<uint64_t> fp8HpCarveoutMask{0};
            if (dev >= 0 && dev < 64 && !(fp8HpCarveoutMask.load(std::memory_order_relaxed) & (1ULL << dev))) {
                auto setMax = [](const void *fn) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        cudaGetLastError();
                    }
                };
                setMax((const void *)Sm75W8A16TcHyperProjectFp8Kernel<8, float, 8>);
                setMax((const void *)Sm75W8A16TcHyperProjectFp8Kernel<8, half, 8>);
                setMax((const void *)Sm75W8A16TcHyperProjectFp8Kernel<16, float, 16>);
                setMax((const void *)Sm75W8A16TcHyperProjectFp8Kernel<16, half, 16>);
                fp8HpCarveoutMask.fetch_or(1ULL << dev, std::memory_order_relaxed);
            }
            const int tcMTiles = (downRows + 15) / 16 + (injectionRows > 0 ? (injectionRows + 15) / 16 : 0);
            const int rowTile = (n <= 8) ? 8 : 16;
            const int splitK = (n <= 8) ? 8 : 16;
            SplitKWorkspace fp8Scratch;
            if (tcMTiles <= 64 && fp8Scratch.Prepare(tcMTiles, splitK, 16 * rowTile)) {
                const dim3 grid(tcMTiles, splitK);
                if (n <= 8) {
                    if (input.dataType == fastllm::DataType::FLOAT16) {
                        Sm75W8A16TcHyperProjectFp8Kernel<8, half, 8><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, fp8Scratch.partials, fp8Scratch.counters,
                            n, m, downRows, injectionRows, groups);
                    } else {
                        Sm75W8A16TcHyperProjectFp8Kernel<8, float, 8><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const float *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, fp8Scratch.partials, fp8Scratch.counters,
                            n, m, downRows, injectionRows, groups);
                    }
                } else {
                    if (input.dataType == fastllm::DataType::FLOAT16) {
                        Sm75W8A16TcHyperProjectFp8Kernel<16, half, 16><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const half *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, fp8Scratch.partials, fp8Scratch.counters,
                            n, m, downRows, injectionRows, groups);
                    } else {
                        Sm75W8A16TcHyperProjectFp8Kernel<16, float, 16><<<grid, 128, 0, cudaStreamPerThread>>>(
                            (const float *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                            (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                            (float *)injection.cudaData, fp8Scratch.partials, fp8Scratch.counters,
                            n, m, downRows, injectionRows, groups);
                    }
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
#endif
        static const bool enableHpWave2 = []() {
            const char *e = std::getenv("FASTLLM_SM75_HP_WAVE2");
            return !(e && e[0] == '0');
        }();
        int wave2TotalCtas = 0;
        int wave2DownCtas = 0;
        if (enableHpWave2 && n >= 1 && n <= 8 && (m & 127) == 0 && downRows >= 64) {
            static int s_hpW2SmCount[64] = {};
            const int dev = FastllmCudaGetDevice();
            int smCount = (dev >= 0 && dev < 64) ? s_hpW2SmCount[dev] : 0;
            if (smCount <= 0) {
                cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
                if (smCount <= 0) smCount = 56;
                if (dev >= 0 && dev < 64) s_hpW2SmCount[dev] = smCount;
            }
            const int totCtas = 2 * smCount;
            const int dCtas = totCtas - injectionRows;
            if (dCtas > 0 && downRows >= dCtas && (downRows + dCtas - 1) / dCtas <= 3) {
                wave2TotalCtas = totCtas;
                wave2DownCtas = dCtas;
            }
        }
        const bool useOut4 = ((downRows & 3) == 0 && downRows >= 64);
        const int gx = useOut4 ? ((downRows >> 2) + injectionRows) : (downRows + injectionRows);
        auto launchHp = [&](auto inTag) {
            using InT = decltype(inTag);
            if (wave2DownCtas > 0) {
                switch (n) {
                    case 1: FastllmSm75HyperProjectFp8Block128Wave2Kernel<1, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 2: FastllmSm75HyperProjectFp8Block128Wave2Kernel<2, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 3: FastllmSm75HyperProjectFp8Block128Wave2Kernel<3, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 4: FastllmSm75HyperProjectFp8Block128Wave2Kernel<4, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 5: FastllmSm75HyperProjectFp8Block128Wave2Kernel<5, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 6: FastllmSm75HyperProjectFp8Block128Wave2Kernel<6, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 7: FastllmSm75HyperProjectFp8Block128Wave2Kernel<7, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                    case 8: FastllmSm75HyperProjectFp8Block128Wave2Kernel<8, InT><<<dim3(wave2TotalCtas, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups, wave2DownCtas); break;
                }
            } else if (useOut4) {
                switch (n) {
                    case 1: FastllmSm75HyperProjectFp8Block128Out4Kernel<1, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 2: FastllmSm75HyperProjectFp8Block128Out4Kernel<2, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 3: FastllmSm75HyperProjectFp8Block128Out4Kernel<3, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 4: FastllmSm75HyperProjectFp8Block128Out4Kernel<4, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 5: FastllmSm75HyperProjectFp8Block128Out4Kernel<5, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 6: FastllmSm75HyperProjectFp8Block128Out4Kernel<6, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 7: FastllmSm75HyperProjectFp8Block128Out4Kernel<7, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 8: FastllmSm75HyperProjectFp8Block128Out4Kernel<8, InT><<<dim3(gx, 1), 256, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    default:
                        if ((n % 5) == 0) {
                            FastllmSm75HyperProjectFp8Block128Out4Kernel<5, InT><<<dim3(gx, n / 5), 256, 0, cudaStreamPerThread>>>(
                                (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                                (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                                (float *)injection.cudaData, m, downRows, injectionRows, groups);
                        } else if ((n & 3) == 0) {
                            FastllmSm75HyperProjectFp8Block128Out4Kernel<4, InT><<<dim3(gx, n >> 2), 256, 0, cudaStreamPerThread>>>(
                                (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                                (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                                (float *)injection.cudaData, m, downRows, injectionRows, groups);
                        } else {
                            FastllmSm75HyperProjectFp8Block128Out4Kernel<1, InT><<<dim3(gx, n), 256, 0, cudaStreamPerThread>>>(
                                (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                                (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                                (float *)injection.cudaData, m, downRows, injectionRows, groups);
                        }
                        break;
                }
            } else {
                switch (n) {
                    case 1: FastllmSm75HyperProjectFp8Block128Kernel<1, InT><<<dim3(gx, 1), 128, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 2: FastllmSm75HyperProjectFp8Block128Kernel<2, InT><<<dim3(gx, 1), 128, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 3: FastllmSm75HyperProjectFp8Block128Kernel<3, InT><<<dim3(gx, 1), 128, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    case 4: FastllmSm75HyperProjectFp8Block128Kernel<4, InT><<<dim3(gx, 1), 128, 0, cudaStreamPerThread>>>(
                        (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                        (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                        (float *)injection.cudaData, m, downRows, injectionRows, groups); break;
                    default:
                        if ((n & 3) == 0) {
                            FastllmSm75HyperProjectFp8Block128Kernel<4, InT><<<dim3(gx, n >> 2), 128, 0, cudaStreamPerThread>>>(
                                (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                                (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                                (float *)injection.cudaData, m, downRows, injectionRows, groups);
                        } else {
                            FastllmSm75HyperProjectFp8Block128Kernel<1, InT><<<dim3(gx, n), 128, 0, cudaStreamPerThread>>>(
                                (const InT *)input.cudaData, (const uint8_t *)downWeight.cudaData,
                                (const half *)injectionWeight.cudaData, (float *)activated.cudaData,
                                (float *)injection.cudaData, m, downRows, injectionRows, groups);
                        }
                        break;
                }
            }
        };
        if (input.dataType == fastllm::DataType::FLOAT16) launchHp(half{});
        else launchHp(float{});
        return cudaGetLastError() == cudaSuccess;
    }

    // Prefill keeps the tuned GEMM implementations. Small float32
    // decode/verifier batches use the fused row grid, which exactly mirrors
    // the native GEMV; prepared float16 storage is a prefill-only input.
    constexpr int projEarlyMaxN = 64;
    const bool inputIsHalf = (input.dataType == fastllm::DataType::FLOAT16);
    const bool actIsHalf = (activated.dataType == fastllm::DataType::FLOAT16);
    const int projArch = FastllmCudaRuntimeArch();
    const bool tcAligned = ((m & 7) == 0 && projArch >= 75 &&
        ((uintptr_t(input.cudaData) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15) == 0);
    const bool tcHalfReady = tcAligned && projArch >= 80;
    if (n > projEarlyMaxN || (!inputIsHalf && input.dataType != fastllm::DataType::FLOAT32) ||
        ((inputIsHalf || actIsHalf) && (n < 2 || !tcHalfReady)) ||
        (n > 8 && !tcAligned)) {
        if (!FastllmCudaMatMulFloat16PairSharedInput(
                input, downWeight, activated,
                injectionWeight, injection,
                n, m, downRows, injectionRows) ||
            !FastllmCudaQwen4HyperPrepare(
                activated, activated, groups) ||
            !FastllmCudaQwen4HyperInject(
                injection, injection, groups)) {
            return false;
        }
        return true;
    }
    if (n <= 0 || (!inputIsHalf && input.dataType != fastllm::DataType::FLOAT32)) {
        return false;
    }

    fastllm::Data emptyBias;
    FastllmCudaFP16EnsureBiasOnDevice(downWeight, emptyBias, downRows);
    FastllmCudaFP16EnsureBiasOnDevice(
        injectionWeight, emptyBias, injectionRows);
    void *cudaInputRaw = FastllmCudaPrepareInput(input);
    float *cudaInput = (float*)cudaInputRaw;
    float *cudaActivated = (float*)FastllmCudaPrepareOutput(activated);
    float *cudaInjection = (float*)FastllmCudaPrepareOutput(injection);
    float *downBias = downWeight.extraCudaData.empty() ? nullptr : (float*)downWeight.extraCudaData[0];
    float *injectionBias = injectionWeight.extraCudaData.empty() ? nullptr : (float*)injectionWeight.extraCudaData[0];

#define FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(PART_VALUE) \
    FastllmGemvFp32Fp16HyperProjectKernel<256, PART_VALUE> \
        <<<(downRows + injectionRows), 256>>>( \
            cudaInput, (const half*)downWeight.cudaData, \
            (const half*)injectionWeight.cudaData, \
            cudaActivated, cudaInjection, downBias, injectionBias, \
            m, downRows, injectionRows, groups)
#define FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(PART_VALUE) \
    FastllmGemvFp32Fp16HyperProjectKernel<256, PART_VALUE, 10240> \
        <<<(downRows + injectionRows), 256>>>( \
            cudaInput, (const half*)downWeight.cudaData, \
            (const half*)injectionWeight.cudaData, \
            cudaActivated, cudaInjection, downBias, injectionBias, \
            m, downRows, injectionRows, groups)
    cudaError_t launchStatus = cudaSuccess;
    const int tcMTiles = (downRows + 15) / 16 + (injectionRows > 0 ? (injectionRows + 15) / 16 : 0);
#if !defined(USE_ROCM)
    {
        if (projArch == 75) {
            static std::atomic<uint64_t> hcCarveoutMask{0};
            const int dev = FastllmCudaGetDevice();
            if (dev >= 0 && dev < 64 && !(hcCarveoutMask.load(std::memory_order_relaxed) & (1ULL << dev))) {
                auto setMax = [](const void *fn) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        cudaGetLastError();
                    }
                };
                setMax((const void*)FastllmGemvFp32Fp16HyperProjectTCKernel<false>);
                setMax((const void*)FastllmGemvFp32Fp16HyperProjectTCMultiKernel<16, false>);
                setMax((const void*)FastllmGemvFp32Fp16HyperProjectTCMultiKernel<32, false>);
                setMax((const void*)FastllmQwen4HyperMixTCKernel<half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCKernel<float, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<16, float, half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<16, float, float, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<32, float, half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<32, float, float, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<32, half, half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<32, half, float, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<64, half, half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<64, half, float, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<64, float, half, false>);
                setMax((const void*)FastllmQwen4HyperMixTCMultiKernel<64, float, float, false>);
                hcCarveoutMask.fetch_or(1ULL << dev, std::memory_order_relaxed);
            }
        }
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (projArch == 75 && !inputIsHalf && !actIsHalf &&
        n >= 9 && n <= 32 && m == 8192 && downRows == 256 && injectionRows == 4 && groups == 4 &&
        ((uintptr_t(cudaInputRaw) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15) == 0) {
        constexpr int splits = 15;
        const int total = downRows + injectionRows;
        fastllm_sm75::SplitPartials partials;
        const auto project = [&](auto ntTag, auto nwTag, auto subTag) {
            constexpr int nt = decltype(ntTag)::value, nw = decltype(nwTag)::value, sub = decltype(subTag)::value;
            constexpr auto kernel = FastllmGemvFp32Fp16HyperProjectSm75NoSmemKernel<nt, nw, sub, 4, splits>;
            if (!Qwen4HasKernelImage<kernel, 75>() ||
                !partials.Allocate(size_t(splits) * n * total)) return false;
            const int tile = nw * sub * 16;
            kernel<<<dim3((total + tile - 1) / tile, splits), nw * 4 * 32, 0, cudaStreamPerThread>>>(
                cudaInput, (const half *)downWeight.cudaData, (const half *)injectionWeight.cudaData,
                partials.Get(), n, m, downRows, injectionRows);
            if (cudaGetLastError() != cudaSuccess) return false;
            Sm75HyperProjectFinish<splits><<<(n * total + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                partials.Get(), cudaActivated, cudaInjection, downBias, injectionBias, n, downRows, injectionRows, groups);
            return cudaGetLastError() == cudaSuccess;
        };
        using One = std::integral_constant<int, 1>;
        using Two = std::integral_constant<int, 2>;
        const bool ok = n <= 16 ? project(Two{}, Two{}, One{}) :
                        n <= 24 ? project(std::integral_constant<int, 3>{}, Two{}, One{}) :
                                  project(std::integral_constant<int, 4>{}, One{}, Two{});
        if (ok) {
            FastllmCudaFinishInput(input, cudaInputRaw);
            FastllmCudaFinishOutput(activated, cudaActivated);
            FastllmCudaFinishOutput(injection, cudaInjection);
            return true;
        }
    }
#endif
    SplitKWorkspace scratch;
    const int projRowTile = (n <= 8) ? 8 : ((n <= 16) ? 16 : 32);
    const int projNTiles = (n <= 8) ? 1 : ((n + projRowTile - 1) / projRowTile);
    const bool useV2 = projArch >= 80;
    const int projSplits = useV2 ? ((projArch >= 120 ? (n > 8 && n <= 32) : n <= 8) ? 16 : 8) : fastllm_hc_tc::ProjectionSplits;
    const bool directTcV8Hp = (projArch >= 120 && inputIsHalf &&
        Qwen4HasKernelImage<FastllmGemvHyperProjectDirectTcV8Sm120Kernel<half, 8, 6, false>, 120>() &&
        n >= 2 && n <= 8 && m >= 512 && (m % 64) == 0 && (m / 64) >= 6 && tcMTiles <= 64 &&
        ((uintptr_t(cudaInputRaw) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 31) == 0 &&
        scratch.Prepare(tcMTiles, 6, 128));
    const bool tcScratch = !directTcV8Hp && (n >= 2 && n <= projEarlyMaxN && (m & 7) == 0 && projArch >= 75 &&
        tcMTiles <= 64 &&
        ((uintptr_t(cudaInputRaw) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15) == 0)
        && scratch.Prepare(tcMTiles * projNTiles, projSplits, 16 * projRowTile);
    if (directTcV8Hp) {
        const dim3 grid(tcMTiles, 6);
        auto launchDirectHp = [&](auto *outTag) {
            using OutActT = std::remove_cv_t<std::remove_pointer_t<decltype(outTag)>>;
#if CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid; cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                launchStatus = cudaLaunchKernelEx(&cfg,
                    FastllmGemvHyperProjectDirectTcV8Sm120Kernel<OutActT, 8, 6, true>,
                    static_cast<const half *>(cudaInputRaw), (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    static_cast<OutActT *>((void *)cudaActivated), cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
                return;
            }
#endif
            FastllmGemvHyperProjectDirectTcV8Sm120Kernel<OutActT, 8, 6, false>
                <<<grid, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(cudaInputRaw), (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    static_cast<OutActT *>((void *)cudaActivated), cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
        };
        if (actIsHalf) launchDirectHp((half *)nullptr);
        else launchDirectHp((float *)nullptr);
    } else if (tcScratch && useV2) {
        auto launchV2 = [&](auto rtTag, auto inTag, auto outTag, auto skTag, auto stgTag) {
            constexpr int RT = decltype(rtTag)::value;
            using InT = std::remove_cv_t<std::remove_pointer_t<decltype(inTag)>>;
            using OutActT = std::remove_cv_t<std::remove_pointer_t<decltype(outTag)>>;
            constexpr int SK = decltype(skTag)::value;
            constexpr int STG = decltype(stgTag)::value;
            const dim3 grid(tcMTiles, SK, (n + RT - 1) / RT);
#if CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                launchStatus = cudaLaunchKernelEx(&cfg,
                    FastllmGemvHyperProjectTCV2Kernel<RT, InT, OutActT, SK, STG, true>,
                    static_cast<const InT *>(cudaInputRaw), (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    static_cast<OutActT *>((void *)cudaActivated), cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
                return;
            }
#endif
            FastllmGemvHyperProjectTCV2Kernel<RT, InT, OutActT, SK, STG, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const InT *>(cudaInputRaw), (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    static_cast<OutActT *>((void *)cudaActivated), cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
        };
        auto dispatchSk = [&](auto rtTag, auto inTag, auto outTag, auto stgTag) {
            if (projSplits == 16) launchV2(rtTag, inTag, outTag, std::integral_constant<int, 16>{}, stgTag);
            else launchV2(rtTag, inTag, outTag, std::integral_constant<int, 8>{}, stgTag);
        };
        auto dispatchOut = [&](auto rtTag, auto inTag, auto stgTag) {
            if (actIsHalf) dispatchSk(rtTag, inTag, (half *)nullptr, stgTag);
            else dispatchSk(rtTag, inTag, (float *)nullptr, stgTag);
        };
        auto dispatchIn = [&](auto rtTag, auto stgTag) {
            if (inputIsHalf) dispatchOut(rtTag, (const half *)nullptr, stgTag);
            else dispatchOut(rtTag, (const float *)nullptr, stgTag);
        };
        if (n <= 8) dispatchIn(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
        else if (n <= 16) {
            dispatchIn(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
        } else dispatchIn(std::integral_constant<int, 32>{}, std::integral_constant<int, 3>{});
    } else if (tcScratch && n <= 8) {

        const dim3 grid(tcMTiles, fastllm_hc_tc::ProjectionSplits);
#if CUDART_VERSION >= 12000
        if (Qwen4HyperProjectSupportsPdl()) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            launchStatus = cudaLaunchKernelEx(&cfg,
                FastllmGemvFp32Fp16HyperProjectTCKernel<true>,
                cudaInput, (const half*)downWeight.cudaData,
                (const half*)injectionWeight.cudaData,
                cudaActivated, cudaInjection, downBias, injectionBias,
                scratch.partials, scratch.counters,
                n, m, downRows, injectionRows, groups);
        } else
#endif
        if (FastllmCudaRuntimeArch() == 75) {
            const dim3 gridSk8(tcMTiles, 8);
            FastllmGemvFp32Fp16HyperProjectTCKernel<false, 8>
                <<<gridSk8, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    cudaActivated, cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
        } else {
            FastllmGemvFp32Fp16HyperProjectTCKernel<false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    cudaActivated, cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
        }
    } else if (tcScratch && n > 8) {
        auto launchProjMulti = [&](auto rowTileTag) {
            constexpr int RT = decltype(rowTileTag)::value;
            const dim3 grid(tcMTiles, fastllm_hc_tc::ProjectionSplits, (n + RT - 1) / RT);
#if CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                launchStatus = cudaLaunchKernelEx(&cfg,
                    FastllmGemvFp32Fp16HyperProjectTCMultiKernel<RT, true>,
                    cudaInput, (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    cudaActivated, cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
                return;
            }
#endif
            FastllmGemvFp32Fp16HyperProjectTCMultiKernel<RT, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                    cudaInput, (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    cudaActivated, cudaInjection, downBias, injectionBias,
                    scratch.partials, scratch.counters,
                    n, m, downRows, injectionRows, groups);
        };
        if (n <= 16) launchProjMulti(std::integral_constant<int, 16>{});
        else launchProjMulti(std::integral_constant<int, 32>{});
    } else
#endif
    if (!inputIsHalf && !actIsHalf && n >= 2 && n <= 8 && (m & 7) == 0 && m <= 8192 &&
        ((uintptr_t(cudaInput) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15) == 0) {
        auto launchMulti = [&](auto staticRows) {
            constexpr int SR = decltype(staticRows)::value;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (Qwen4HyperProjectSupportsPdl()) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(downRows + injectionRows);
                cfg.blockDim = dim3(256);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                launchStatus = cudaLaunchKernelEx(&cfg,
                    FastllmGemvFp32Fp16HyperProjectMultiRowCpAsyncKernel<true, SR>,
                    cudaInput, (const half*)downWeight.cudaData,
                    (const half*)injectionWeight.cudaData,
                    cudaActivated, cudaInjection, downBias, injectionBias,
                    n, m, downRows, injectionRows, groups);
            } else
#endif
            {
                FastllmGemvFp32Fp16HyperProjectMultiRowCpAsyncKernel<false, SR>
                    <<<downRows + injectionRows, 256, 0, cudaStreamPerThread>>>(
                        cudaInput, (const half*)downWeight.cudaData,
                        (const half*)injectionWeight.cudaData,
                        cudaActivated, cudaInjection, downBias, injectionBias,
                        n, m, downRows, injectionRows, groups);
            }
        };
        if (n >= 2 && n <= 4 && FastllmCudaRuntimeArch() == 75) {
            if (n == 2) launchMulti(std::integral_constant<int, 2>{});
            else if (n == 3) launchMulti(std::integral_constant<int, 3>{});
            else launchMulti(std::integral_constant<int, 4>{});
        } else if (n == 8) launchMulti(std::integral_constant<int, 8>{});
        else launchMulti(std::integral_constant<int, 0>{});
    } else if (inputIsHalf || actIsHalf || n == 8) {
        // The remaining row kernels require FP32 input and output.
        FastllmCudaFinishInput(input, cudaInput);
        FastllmCudaFinishOutput(activated, cudaActivated);
        FastllmCudaFinishOutput(injection, cudaInjection);
        if (!FastllmCudaMatMulFloat16PairSharedInput(
                input, downWeight, activated,
                injectionWeight, injection,
                n, m, downRows, injectionRows) ||
            !FastllmCudaQwen4HyperPrepare(activated, activated, groups) ||
            !FastllmCudaQwen4HyperInject(injection, injection, groups)) {
            return false;
        }
        return true;
    } else
    switch (n) {
        case 1:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(1);
#if !defined(USE_ROCM)
            } else if (FastllmCudaRuntimeArch() >= 120 && m == 8192 &&
                       Qwen4HasKernelImage<FastllmGemvFp32Fp16HyperProjectV8Sm120Kernel<false>, 120>() &&
                       ((uintptr_t(cudaInput) & 15) == 0) &&
                       (((uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 31) == 0)) {
#if CUDART_VERSION >= 12000
                if (Qwen4HyperProjectSupportsPdl()) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(downRows + injectionRows);
                    cfg.blockDim = dim3(256);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    launchStatus = cudaLaunchKernelEx(&cfg, FastllmGemvFp32Fp16HyperProjectV8Sm120Kernel<true>,
                        cudaInput, (const half*)downWeight.cudaData, (const half*)injectionWeight.cudaData,
                        cudaActivated, cudaInjection, downBias, injectionBias, downRows, injectionRows, groups);
                } else
#endif
                {
                    FastllmGemvFp32Fp16HyperProjectV8Sm120Kernel<false><<<downRows + injectionRows, 256, 0, cudaStreamPerThread>>>(
                        cudaInput, (const half*)downWeight.cudaData, (const half*)injectionWeight.cudaData,
                        cudaActivated, cudaInjection, downBias, injectionBias, downRows, injectionRows, groups);
                }
#endif
            } else if ((m & 7) == 0 && m <= 8192 &&
                       ((uintptr_t(cudaInput) | uintptr_t(downWeight.cudaData) | uintptr_t(injectionWeight.cudaData)) & 15) == 0) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                if (Qwen4HyperProjectSupportsPdl()) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(downRows + injectionRows);
                    cfg.blockDim = dim3(256);
                    cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread;
                    cfg.attrs = &attr;
                    cfg.numAttrs = 1;
                    launchStatus = cudaLaunchKernelEx(&cfg, FastllmGemvFp32Fp16HyperProjectCpAsyncKernel<true>,
                        cudaInput, (const half*)downWeight.cudaData, (const half*)injectionWeight.cudaData,
                        cudaActivated, cudaInjection, downBias, injectionBias, m, downRows, injectionRows, groups);
                } else
#endif
                {
                    FastllmGemvFp32Fp16HyperProjectCpAsyncKernel<false><<<downRows + injectionRows, 256, 0, cudaStreamPerThread>>>(
                        cudaInput, (const half*)downWeight.cudaData, (const half*)injectionWeight.cudaData,
                        cudaActivated, cudaInjection, downBias, injectionBias, m, downRows, injectionRows, groups);
                }
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(1);
            }
            break;
        case 2:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(2);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(2);
            }
            break;
        case 3:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(3);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(3);
            }
            break;
        case 4:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(4);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(4);
            }
            break;
        case 5:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(5);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(5);
            }
            break;
        case 6:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(6);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(6);
            }
            break;
        case 7:
            if (m == 10240) {
                FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH(7);
            } else {
                FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH(7);
            }
            break;
        default: break;
    }
#undef FASTLLM_QWEN4_HYPER_PROJECT_FIXED_LAUNCH
#undef FASTLLM_QWEN4_HYPER_PROJECT_LAUNCH

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(activated, cudaActivated);
    FastllmCudaFinishOutput(injection, cudaInjection);
    return launchStatus == cudaSuccess && cudaGetLastError() == cudaSuccess;
}
namespace {
// Keep the vendor GEMM's FP16 output boundary, then promote and apply both
// nonlinear epilogues in one launch without FP32 projection temporaries.
template<typename Activation, bool PDL = false, int Splits = 1>
__global__ void FastllmHyperProjectPackedActivate2DKernel(
        const std::conditional_t<Splits == 1, half, float> * __restrict__ packed,
        Activation * __restrict__ activated, float * __restrict__ injection,
        int rows, int downRows, int groups, int packedStride) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= downRows + groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    const size_t index = size_t(row) * packedStride + col;
    half raw;
    if constexpr (Splits == 1) {
        raw = packed[index];
    } else {
        // Fold the FP32 split-K sum into the nonlinear epilogue. Round only
        // the completed dot, exactly where the non-batched GEMM stores half.
        float sum = packed[index];
#pragma unroll
        for (int s = 1; s < Splits; ++s)
            sum += packed[index + size_t(s) * rows * packedStride];
        raw = __float2half_rn(sum);
    }
    if (col < downRows) {
        const float scaled = __fmul_rn(__half2float(raw), 1.0f / groups);
        if constexpr (std::is_same_v<Activation, half>)
            activated[size_t(row) * downRows + col] = fastllm::cuda_conv::SiluHalfRZ(scaled);
        else
            activated[size_t(row) * downRows + col] = scaled / (1.0f + expf(-scaled));
    } else {
        const float scaled = __half2float(raw) / groups;
        injection[size_t(row) * groups + (col - downRows)] = (1.0f / (1.0f + expf(-scaled))) * 2.0f;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// The last split-K block can write the two HC outputs directly. Round the
// projection to FP16 at exactly the same boundary as the packed GEMM.
template<int MWarps>
__global__ __launch_bounds__(MWarps * (MWarps <= 2 ? 2 : 1) * 32)
void Sm70HyperProject(const half *input, const half *packedWeight, half *activated,
                      float *injection, float *partials, int *counters, int rows, int inner) {
    constexpr int down = 256, groups = 4, stride = 264;
    fastllm::fp16sm70::MWarpFp16Project<MWarps, MWarps <= 2 ? 2 : 1, 8>(
        input, packedWeight, partials, counters, rows, inner, stride,
        [=](int row, int col, float value) {
            const float scaled = __half2float(__float2half_rn(value)) * 0.25f;
            if (col < down) {
                activated[row * down + col] = fastllm::cuda_conv::SiluHalfRZ(scaled);
            } else if (col < down + groups) {
                injection[row * groups + col - down] = (1.0f / (1.0f + expf(-scaled))) * 2.0f;
            }
        });
}
#endif

template<typename Activation>
__global__ void FastllmHyperProjectHalfActivate(const half *down,const half *inject,
        Activation *activated,float *injection,int rows,int downRows,int groups) {
    const int total = inject ? (downRows + groups) : downRows;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(rows)*total;i+=size_t(gridDim.x)*blockDim.x) {
        const int row=i/total,col=i%total;
        if(col<downRows) {
            const float scaled=__fmul_rn(__half2float(down[size_t(row)*downRows+col]),1.0f/groups);
            // Preserve the up projection's existing round-toward-zero conversion.
            if constexpr (std::is_same_v<Activation, half>)
                activated[size_t(row)*downRows+col] = fastllm::cuda_conv::SiluHalfRZ(scaled);
            else
                activated[size_t(row)*downRows+col] = scaled / (1.0 + expf(-scaled));
        } else {
            const float scaled=__half2float(inject[size_t(row)*groups+col-downRows])/groups;
            injection[size_t(row)*groups+col-downRows]=(1.0/(1.0+expf(-scaled)))*2.0f;
        }
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
struct HyperProjectionStream {
    int device;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, finished = nullptr;
    cublasHandle_t handle = nullptr;

    explicit HyperProjectionStream(int device) : device(device) {}
    ~HyperProjectionStream() {
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (handle) cublasDestroy(handle);
        if (finished) cudaEventDestroy(finished);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
        if (previous != device) cudaSetDevice(previous);
    }
};

HyperProjectionStream *GetHyperProjectionStream() {
    if (FastllmCudaGraphIsCapturing()) return nullptr;
    const int device = FastllmCudaGetDevice();
    static thread_local std::map<int, std::unique_ptr<HyperProjectionStream>> streams;
    auto [it, inserted] = streams.try_emplace(device);
    if (inserted) {
        auto side = std::make_unique<HyperProjectionStream>(device);
        auto available = [](cudaError_t status) {
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                return false;
            }
            fastllm_bf16_lt::CheckCuda(status);
            return true;
        };
        if (available(cudaStreamCreateWithFlags(&side->stream, cudaStreamNonBlocking)) &&
            available(cudaEventCreateWithFlags(&side->ready, cudaEventDisableTiming)) &&
            available(cudaEventCreateWithFlags(&side->finished, cudaEventDisableTiming)) &&
            fastllm_bf16_lt::CheckBlas(cublasCreate(&side->handle)) &&
            fastllm_bf16_lt::CheckBlas(cublasSetStream(side->handle, side->stream)))
            it->second = std::move(side);
    }
    return it->second.get();
}
#endif

struct HyperProjectCase {const fastllm::Data *input;fastllm::Data *down,*inject,*activated,*injection;int groups;bool parallel = false;bool skipInject = false;const void *origDownFp8 = nullptr;};
const fastllm::kernels::Family hyperProjectFamily{7,"linear.hyper_project.fp16",__DATE__ " " __TIME__,{
    {"cuda.hyper_project.reference",KernelJson::object{{"backend","cuda"},{"operation","down/injection + activations reference"},{"rows","arbitrary"}}},
    {"cuda.hyper_project.tile4",KernelJson::object{{"backend","cuda"},{"operation","fused down/injection/Silu/Sigmoid; 4-row tile"},{"rows","arbitrary, masked tail"}}},
    {"cuda.hyper_project.tile8",KernelJson::object{{"backend","cuda"},{"operation","fused down/injection/Silu/Sigmoid; 8-row tile"},{"rows","arbitrary, masked tail"}}},
    {"cuda.hyper_project.gemm_epilogue",KernelJson::object{{"backend","cuda"},{"operation","shared FP16 input + cuBLAS projections + fused promotion/activation"},{"rows","arbitrary"}}}
}};
const bool hyperProjectRegistered=[] {fastllm::kernels::Register(&hyperProjectFamily);return true;}();
std::string HyperProjectUnsupported(void *opaque,int impl) {
    auto &c=*static_cast<HyperProjectCase *>(opaque);
    if(impl && c.input->dataType!=fastllm::FLOAT32)return "candidate needs FP32 input";
#if defined(CUDA_NO_TENSOR_CORE)
    if(impl==3)return "reference uses FP32 GEMM output without tensor cores";
#endif
    return "";
}
template<int TILE> void LaunchHyperProjectRows(HyperProjectCase &c) {
    int m=c.input->dims.back(),rows=c.input->Count(0)/m,down=c.down->dims[0],inject=c.inject->dims[0];
    for(int first=0;first<rows;) {
        int count=std::min(rows-first,65535*TILE);
        FastllmGemvFp32Fp16HyperProjectKernel<256,TILE,0,true><<<dim3(down+inject,(count+TILE-1)/TILE),256,0,cudaStreamPerThread>>>(
            (const float*)c.input->cudaData+size_t(first)*m,(const half*)c.down->cudaData,(const half*)c.inject->cudaData,
            (float*)c.activated->cudaData+size_t(first)*down,(float*)c.injection->cudaData+size_t(first)*inject,
            c.down->extraCudaData.empty() ? nullptr : (const float*)c.down->extraCudaData[0],
            c.inject->extraCudaData.empty() ? nullptr : (const float*)c.inject->extraCudaData[0],
            m,down,inject,c.groups,count);
        first+=count;
    }
}
bool RunHyperProject(void *opaque,int impl) {
    auto &c=*static_cast<HyperProjectCase *>(opaque);
    if(!impl)return Qwen4HyperProjectReference(*c.input,*c.down,*c.inject,*c.activated,*c.injection,c.groups);
    if(impl==1)LaunchHyperProjectRows<4>(c);
    else if(impl==2)LaunchHyperProjectRows<8>(c);
    else {
        using namespace fastllm;
        const int rows=c.input->Count(0)/c.input->dims.back(),inner=c.input->dims.back(),down=c.down->dims[0];
        // Bound only the launch/API integer products; no logical batch cap.
        const int chunk=std::min(rows,INT_MAX/std::max(inner,down+c.groups));
        int paddedRows = 0;
        half *packedWeight = nullptr;
        if (!c.parallel && !c.skipInject && c.down->dataType == FLOAT16 && c.inject->dataType == FLOAT16 &&
            c.down->dims.size() == 2 && c.inject->dims.size() == 2 &&
            c.down->dims[1] == inner && c.inject->dims[1] == inner &&
            c.inject->dims[0] == c.groups) {
            const int dev = c.input->dataDeviceIds.empty() ? FastllmCudaGetDevice() : c.input->dataDeviceIds[0];
            const Data *weights[] = {c.down, c.inject};
            paddedRows = (down + c.groups + 7) / 8 * 8;
            packedWeight = GetPackedHalfWeights(dev, inner, paddedRows, weights, 2);
#if !defined(USE_ROCM)
            static const bool enablePackedDownInj = []() {
                const char *e = std::getenv("FASTLLM_SM75_HC_PACKED_DOWN_INJ");
                return !(e && e[0] == '0');
            }();
            if (!packedWeight && enablePackedDownInj && c.origDownFp8) {
                packedWeight = const_cast<half *>(reinterpret_cast<const half *>(
                    FastllmCudaLookupDualFp16Packed(
                        dev, c.origDownFp8, c.inject->cudaData, nullptr, nullptr, paddedRows, inner)));
            }
#endif
        }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        const bool packedHalfHc = packedWeight && c.input->dataType == FLOAT16 &&
            c.activated->dataType == FLOAT16 && inner == 8192 && down == 256 && c.groups == 4;
        if (packedHalfHc && rows >= 8 && rows <= 32 &&
            rows >= FastllmCudaGetLinearExactBatchThreshold() &&
            (reinterpret_cast<uintptr_t>(c.input->cudaData) & 15) == 0 &&
            (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) && fp16sm70::IsSm70BinaryReady(FastllmCudaGetDevice()) &&
            !qwen4::SharesStorage(*c.input, *c.activated) && !qwen4::SharesStorage(*c.input, *c.injection)) {
            const int mWarps = (rows + 7) / 8;
            SplitKWorkspace scratch;
            if (scratch.Prepare(paddedRows / 8, 8, mWarps * 64)) {
                auto launch = [&](auto tile) {
                    constexpr int mw = decltype(tile)::value;
                    constexpr int threads = mw * (mw <= 2 ? 2 : 1) * 32;
                    Sm70HyperProject<mw><<<dim3(paddedRows / 8, 8), threads, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(c.input->cudaData), packedWeight,
                        static_cast<half *>(c.activated->cudaData), static_cast<float *>(c.injection->cudaData),
                        scratch.partials, scratch.counters, rows, inner);
                };
                switch (mWarps) {
                    case 1: launch(fp16sm70::TileDim<1>); break;
                    case 2: launch(fp16sm70::TileDim<2>); break;
                    case 3: launch(fp16sm70::TileDim<3>); break;
                    case 4: launch(fp16sm70::TileDim<4>); break;
                }
                return cudaPeekAtLastError() == cudaSuccess;
            }
        }
        // Fold split-K reduction into the activation for the wider SM120 tiles.
        if (packedHalfHc && rows > 32 && rows <= 256 && FastllmCudaRuntimeArch() == 120) {
            auto project = [&](auto split) {
                constexpr int slices = decltype(split)::value;
                const int k = inner / slices, plane = paddedRows * rows;
                void *ptr = nullptr;
                if (FastllmCudaTryMalloc(&ptr, size_t(slices) * plane * sizeof(float)) !=
                    FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
                float *partials = static_cast<float *>(ptr);
                const float one = 1.0f, zero = 0.0f;
                const auto st = cublasGemmStridedBatchedEx(getFastllmCublasHandle(),
                        CUBLAS_OP_T, CUBLAS_OP_N, paddedRows, rows, k,
                        &one, packedWeight, CUDA_R_16F, inner, k, c.input->cudaData, CUDA_R_16F, inner, k,
                        &zero, partials, CUDA_R_32F, paddedRows, plane, slices, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    FastllmHyperProjectPackedActivate2DKernel<half, false, slices>
                        <<<dim3(1, rows), 288, 0, cudaStreamPerThread>>>(partials,
                            static_cast<half *>(c.activated->cudaData), static_cast<float *>(c.injection->cudaData),
                            rows, down, c.groups, paddedRows);
                }
                FastllmCudaFree(partials);
                return st == CUBLAS_STATUS_SUCCESS;
            };
            // Select the split count by the cuBLAS row tile, including
            // the 48-to-64 row transition in the verification graph.
            const bool fine = (rows > 48 && rows <= 80) || rows > 192;
            if (fine ? project(std::integral_constant<int, 16>{})
                     : project(std::integral_constant<int, 8>{}))
                return cudaPeekAtLastError() == cudaSuccess;
        }
#endif
        Data input(FLOAT16,{chunk,inner}),projected(FLOAT16,{chunk,down}),gate(FLOAT16,{chunk,c.groups});
        Data packedOut(FLOAT16, {chunk, std::max(1, paddedRows)});
        if (c.input->dataType != FLOAT16) {
            input.dataDevice = CUDA;
            input.dataDeviceIds = c.input->dataDeviceIds;
            input.Allocate(false);
        }
        if (packedWeight) {
            packedOut.dataDevice = CUDA;
            packedOut.dataDeviceIds = c.input->dataDeviceIds;
            packedOut.Allocate(false);
        } else {
            projected.dataDevice = CUDA;
            projected.dataDeviceIds = c.input->dataDeviceIds;
            projected.Allocate(false);
            if (!c.skipInject) {
                gate.dataDevice = CUDA;
                gate.dataDeviceIds = c.input->dataDeviceIds;
                gate.Allocate(false);
            }
        }
        const half alpha=__float2half_rn(1),beta=__float2half_rn(0);
        const float alphaF=1.0f, betaF=0.0f;
        for(int first=0;first<rows;) {
            const int count=std::min(rows-first,chunk),elements=count*inner;
            const half *activation;
            if (c.input->dataType == FLOAT16) {
                activation = static_cast<const half*>(c.input->cudaData) + size_t(first) * inner;
            } else {
                FastllmCudaFloat2HalfKernel<<<(elements+255)/256,256,0,cudaStreamPerThread>>>(
                    static_cast<float*>(c.input->cudaData)+size_t(first)*inner,
                    static_cast<half*>(input.cudaData), elements);
                activation = static_cast<const half*>(input.cudaData);
            }
            const auto main = getFastllmCublasHandle();
            if (packedWeight) {
                bool sm70Done = false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                if (count >= 1 && count <= 32 && count >= fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
                    sm70Done = TryLaunchFp16Sm70<half, half, false>(
                        activation, static_cast<const half *>(packedWeight),
                        static_cast<half *>(packedOut.cudaData), nullptr,
                        count, inner, paddedRows);
                }
#endif
                if (!sm70Done) {
                    static const bool useFp16AccPacked = []() {
                        const char *e = std::getenv("FASTLLM_SM75_HC_DOWN_FP16_ACC");
                        return (e && e[0] == '1');
                    }();
                    cublasStatus_t st;
                    if (useFp16AccPacked || count > 64) {
                        st = cublasGemmEx(main, CUBLAS_OP_T, CUBLAS_OP_N, paddedRows, count, inner,
                                &alpha, packedWeight, CUDA_R_16F, inner, activation, CUDA_R_16F, inner,
                                &beta, packedOut.cudaData, CUDA_R_16F, paddedRows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    } else {
                        st = cublasGemmEx(main, CUBLAS_OP_T, CUBLAS_OP_N, paddedRows, count, inner,
                                &alphaF, packedWeight, CUDA_R_16F, inner, activation, CUDA_R_16F, inner,
                                &betaF, packedOut.cudaData, CUDA_R_16F, paddedRows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }
                    if (st != CUBLAS_STATUS_SUCCESS) return false;
                }
                const int totalCols = down + c.groups;
                const int threads = totalCols <= 288 ? 288 : 256;
                const dim3 grid2d((totalCols + threads - 1) / threads, count);
                auto activatePacked = [&](auto *out) {
                    using ActT = std::remove_pointer_t<decltype(out)>;
                    FastllmHyperProjectPackedActivate2DKernel<ActT, false><<<grid2d, threads, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(packedOut.cudaData),
                        out + size_t(first) * down,
                        static_cast<float *>(c.injection->cudaData) + size_t(first) * c.groups,
                        count, down, c.groups, paddedRows);
                };
                if (c.activated->dataType == FLOAT16) activatePacked(static_cast<half *>(c.activated->cudaData));
                else activatePacked(static_cast<float *>(c.activated->cudaData));
                first += count;
                continue;
            }
            const half alphaH = __float2half_rn(1.0f), betaH = __float2half_rn(0.0f);
            auto project=[&](cublasHandle_t handle,Data *weight,Data &out,int width) {
                if (count <= 64) {
                    return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,count,inner,
                        &alphaF,weight->cudaData,CUDA_R_16F,inner,activation,CUDA_R_16F,inner,
                        &betaF,out.cudaData,CUDA_R_16F,width,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)==CUBLAS_STATUS_SUCCESS;
                }
                return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,count,inner,
                    &alphaH,weight->cudaData,CUDA_R_16F,inner,activation,CUDA_R_16F,inner,
                    &betaH,out.cudaData,CUDA_R_16F,width,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)==CUBLAS_STATUS_SUCCESS;
            };
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
            auto *side = c.parallel ? GetHyperProjectionStream() : nullptr;
            if (side) {
                // Preserve each original GEMM shape and accumulation order.
                auto check = fastllm_bf16_lt::CheckCuda;
                check(cudaEventRecord(side->ready, cudaStreamPerThread));
                check(cudaStreamWaitEvent(side->stream, side->ready));
                const bool injected = project(side->handle, c.inject, gate, c.groups);
                check(cudaEventRecord(side->finished, side->stream));
                const bool projectedDown = project(main, c.down, projected, down);
                check(cudaStreamWaitEvent(cudaStreamPerThread, side->finished));
                if (!injected || !projectedDown) return false;
            } else
#endif
            if (!project(main, c.down, projected, down)) return false;
            if (!c.skipInject) {
                if (c.groups == 4 && (inner & 7) == 0 &&
                    (uintptr_t(activation) & 15u) == 0u && (uintptr_t(c.inject->cudaData) & 15u) == 0u) {
                    FastllmSm75HyperInject4Kernel<<<(count + 3) / 4, 256, 0, cudaStreamPerThread>>>(
                        activation, static_cast<const half *>(c.inject->cudaData),
                        static_cast<half *>(gate.cudaData), count, inner);
                } else if (!project(main, c.inject, gate, c.groups)) {
                    return false;
                }
            }
            const int actTotal = c.skipInject ? down : (down + c.groups);
            const int blocks = std::min<uint64_t>(65535, (uint64_t(count) * actTotal + 255) / 256);
            auto activate = [&](auto *out) {
                FastllmHyperProjectHalfActivate<<<blocks,256,0,cudaStreamPerThread>>>(
                    static_cast<half *>(projected.cudaData),
                    c.skipInject ? nullptr : static_cast<half *>(gate.cudaData),
                    out + size_t(first)*down, static_cast<float *>(c.injection->cudaData) + size_t(first)*c.groups,
                    count, down, c.groups);
            };
            if (c.activated->dataType == FLOAT16) activate(static_cast<half *>(c.activated->cudaData));
            else activate(static_cast<float *>(c.activated->cudaData));
            first+=count;
        }
    }
    return cudaPeekAtLastError()==cudaSuccess;
}
}
bool FastllmCudaQwen4HyperProject(const fastllm::Data &input,fastllm::Data &downWeight,
        fastllm::Data &injectionWeight,fastllm::Data &activated,fastllm::Data &injection,int groups) {
    using namespace fastllm;
    if((input.dataType!=FLOAT32 && input.dataType!=FLOAT16) || input.dataDevice!=CUDA ||
       input.dims.empty() || input.dims.back()<=0 || downWeight.dataDevice!=CUDA ||
       injectionWeight.dataDevice!=CUDA || downWeight.dataType!=FLOAT16 || injectionWeight.dataType!=FLOAT16 ||
       downWeight.dims.size()!=2 || injectionWeight.dims.size()!=2 || groups<=0 ||
       downWeight.dims[1]!=input.dims.back() || injectionWeight.dims[1]!=input.dims.back() ||
       injectionWeight.dims[0]!=groups || activated.dataType!=FLOAT32 || injection.dataType!=FLOAT32 ||
       activated.dataDevice!=CUDA || injection.dataDevice!=CUDA || !input.cudaData ||
       !downWeight.cudaData || !injectionWeight.cudaData || !activated.cudaData || !injection.cudaData)
        return Qwen4HyperProjectReference(input,downWeight,injectionWeight,activated,injection,groups);
    const uint64_t rows=input.Count(0)/input.dims.back();
    if(!rows || rows>INT_MAX || activated.Count(0)!=rows*downWeight.dims[0] || injection.Count(0)!=rows*groups)return false;
    HyperProjectCase operation{&input,&downWeight,&injectionWeight,&activated,&injection,groups};
#ifndef CUDA_NO_TENSOR_CORE
    // The normalization producer already rounded this activation to FP16.
    // Keep both GEMM outputs in FP16 until the combined SiLU/sigmoid epilogue.
    if (input.dataType == FLOAT16 && rows >= 8) return RunHyperProject(&operation, 3);
#endif
    if (input.dataType != FLOAT32 || !kernels::Enabled())
        return Qwen4HyperProjectReference(input,downWeight,injectionWeight,activated,injection,groups);
    Data emptyBias;
    FastllmCudaFP16EnsureBiasOnDevice(downWeight,emptyBias,downWeight.dims[0]);
    FastllmCudaFP16EnsureBiasOnDevice(injectionWeight,emptyBias,groups);
    kernels::Signature sig{{7,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),(int64_t)rows,
        input.dims.back(),downWeight.dims[0],groups}};
    kernels::CudaOutputsCase c{{&operation,RunHyperProject,HyperProjectUnsupported,nullptr,0,false},
        {{activated.cudaData,activated.Count(0),FLOAT32},{injection.cudaData,injection.Count(0),FLOAT32}}};
    const int selected=kernels::SelectCudaOutputs(hyperProjectFamily,sig,c);
    return RunHyperProject(&operation,selected<0?0:selected);
}


static bool TryFastllmCudaHopperFp16Head(half *input, half *weight, half *output,
                                        half *bias, int n, int m, int k, bool addTo) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    // Keep this specialization on the validated Hopper vocabulary projection.
    // Bias/accumulation, exact verification and unwarmed graph capture retain
    // the existing fallback. Both native and cuBLAS entry points reach here.
    if (n > 0 && n < 32 && m == 5120 && k == 248320 && bias == nullptr && !addTo &&
        fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
        FastllmCudaRuntimeArch() == 90) {
        return fastllm_bf16_lt::Matmul(input, weight, output, n, m, k, CUDA_R_16F);
    }
#endif
    return false;
}

namespace {
template <int ROWS>
__global__ __launch_bounds__(128)
void FastllmSm75GemvFp16Fp16WarpKernel(
        const half * __restrict__ A, const half * __restrict__ B,
        half * __restrict__ C, int m, int k) {
    const int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (row >= k) return;
    const int lane = threadIdx.x & 31;
    const half *bRow = B + size_t(row) * m;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (int i = lane * 8; i < m; i += 256) {
        const uint4 wb = __ldg(reinterpret_cast<const uint4 *>(bRow + i));
        const half2 *hb = reinterpret_cast<const half2 *>(&wb);
        const float2 b0 = __half22float2(hb[0]);
        const float2 b1 = __half22float2(hb[1]);
        const float2 b2 = __half22float2(hb[2]);
        const float2 b3 = __half22float2(hb[3]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 wa = __ldg(reinterpret_cast<const uint4 *>(A + size_t(r) * m + i));
            const half2 *ha = reinterpret_cast<const half2 *>(&wa);
            const float2 a0 = __half22float2(ha[0]);
            const float2 a1 = __half22float2(ha[1]);
            const float2 a2 = __half22float2(ha[2]);
            const float2 a3 = __half22float2(ha[3]);
            acc[r] = fmaf(a0.x, b0.x, acc[r]);
            acc[r] = fmaf(a0.y, b0.y, acc[r]);
            acc[r] = fmaf(a1.x, b1.x, acc[r]);
            acc[r] = fmaf(a1.y, b1.y, acc[r]);
            acc[r] = fmaf(a2.x, b2.x, acc[r]);
            acc[r] = fmaf(a2.y, b2.y, acc[r]);
            acc[r] = fmaf(a3.x, b3.x, acc[r]);
            acc[r] = fmaf(a3.y, b3.y, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) C[size_t(r) * k + row] = __float2half_rn(v);
    }
}
} // namespace

void LaunchFastllmGemmFp16Fp16(half *input, half *weight, half *output, half *bias,
                               int n, int m, int k, bool addTo,
                               bool allowRouterSpecialization) {
    if (TryFastllmCudaHopperFp16Head(input, weight, output, bias, n, m, k, addTo)) return;
#if !defined(USE_ROCM)
    if (FastllmCudaRuntimeArch() == 75 && n >= 1 && n <= 4 &&
        bias == nullptr && !addTo && m >= 256 && (m & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15u) == 0u) {
        const int blocks = (k + 3) >> 2;
        switch (n) {
            case 1: FastllmSm75GemvFp16Fp16WarpKernel<1><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, m, k); return;
            case 2: FastllmSm75GemvFp16Fp16WarpKernel<2><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, m, k); return;
            case 3: FastllmSm75GemvFp16Fp16WarpKernel<3><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, m, k); return;
            case 4: FastllmSm75GemvFp16Fp16WarpKernel<4><<<blocks, 128, 0, cudaStreamPerThread>>>(input, weight, output, m, k); return;
        }
    }
#endif

    // DFlash verification must retain the compensated reduction state of each
    // q1 row independently.  A PART=n launch still lets those rows share each
    // weight read without changing their per-row accumulation order.
    const bool exactRows = n > 1 && n <= 8 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold();
#define FASTLLM_FP16_EXACT_LAUNCH(PARTVAL) \
    FastllmGemvFp16Fp16Kernel2MultiRow<256, PARTVAL, false, true> \
        <<<k, 256>>>(input, weight, output, bias, m, k, addTo, \
                     nullptr, nullptr, false)
    if (exactRows) {
        switch (n) {
            case 2: FASTLLM_FP16_EXACT_LAUNCH(2); return;
            case 3: FASTLLM_FP16_EXACT_LAUNCH(3); return;
            case 4: FASTLLM_FP16_EXACT_LAUNCH(4); return;
            case 5: FASTLLM_FP16_EXACT_LAUNCH(5); return;
            case 6: FASTLLM_FP16_EXACT_LAUNCH(6); return;
            case 7: FASTLLM_FP16_EXACT_LAUNCH(7); return;
            case 8: FASTLLM_FP16_EXACT_LAUNCH(8); return;
            default: break;
        }
    }
#undef FASTLLM_FP16_EXACT_LAUNCH
    if (allowRouterSpecialization && n == 1 && m == 2048 && k == 256 &&
        bias == nullptr && !addTo) {
        FastllmGemvFp16Fp16Router2048x256Kernel<false><<<k, 64>>>(
            input, weight, output, bias, addTo);
    } else if (allowRouterSpecialization && n == 1 &&
               m == 2048 && k == 2048) {
        FastllmGemvFp16Fp16WarpRowsKernel<2048, 4>
            <<< (k + 3) / 4, 128 >>>(
                input, weight, output, bias, k, addTo);
    } else if (allowRouterSpecialization && n == 1 &&
               m == 256 && k == 2048) {
        FastllmGemvFp16Fp16WarpRowsKernel<256, 4>
            <<< (k + 3) / 4, 128 >>>(
                input, weight, output, bias, k, addTo);
    } else if (n == 1) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 1, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 2) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 2, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 3) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 3, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 4) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 4, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 5) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 5, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 6) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 6, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 7) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 7, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else if (n == 8) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 8, false>
            <<<k, 256>>>(input, weight, output, bias, m, k, addTo,
                         nullptr, nullptr, false);
    } else {
        printf("Error: LaunchFastllmGemmFp16Fp16: n > 8.\n");
        exit(0);
    }
}

void LaunchFastllmGemmFp16Fp16AddToNoBias(half *input, half *weight, half *output, int n, int m, int k) {
    if (n == 1) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 1> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 2) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 2> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 3) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 3> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 4) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 4> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 5) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 5> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 6) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 6> <<< k, 256 >>>(input, weight, output, m, k);
    } else if (n == 7) {
        FastllmGemvFp16Fp16AddToNoBiasKernel2MultiRow<256, 7> <<< k, 256 >>>(input, weight, output, m, k);
    } else {
        printf("Error: LaunchFastllmGemmFp16Fp16AddToNoBias: n > 7.\n");
        exit(0);
    }
}

FastllmCudaLinearFp16Path FastllmCudaResolveLinearFp16AutoPath(
        int n, int m, int k, bool addTo, bool hasBias) {
    if (n >= 2 && n <= 8 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        return FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE;
    }
    if (n >= 1 && n < 8) {
        return FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE;
    }
    if (FastllmCudaGraphIsCapturingFast() && n >= 1 && n <= 8) {
        return FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE;
    }
    // Qwen3.6's B8 GDN projection is the only N=8 shape where the native
    // multi-row kernel has been verified to beat cuBLAS in both eager and
    // CUDA Graph execution. Keep every other N=8 shape on the established
    // cuBLAS path instead of extrapolating from eager launch overhead.
    if (n == 8 && m == 5120 && k == 48 && !addTo && !hasBias) {
        return FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE;
    }
    return FASTLLM_CUDA_LINEAR_FP16_PATH_CUBLAS;
}

namespace {

    static bool FastllmCudaTryHalfMatMulSplitKTC(
            const void *input, const void *weight, void *output, int n, int m, int k) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        constexpr int maxSplitKN = 64;
        if (n >= 1 && n <= 8 &&
            k >= 1024 && k <= 2048 && (k % 4) == 0 &&
            m >= 1024 && (m % 256) == 0 && FastllmCudaRuntimeArch() == 120 &&
            ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0) {
            auto launchStream = [&](auto rMaxTag, auto rpwTag, auto warpsTag) -> bool {
                constexpr int R_MAX = decltype(rMaxTag)::value;
                constexpr int RPW = decltype(rpwTag)::value;
                constexpr int WARPS = decltype(warpsTag)::value;
                const dim3 grid(k / (RPW * WARPS));
#if CUDART_VERSION >= 12000
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(WARPS * 32);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16OutProjStreamSm120Kernel<R_MAX, RPW, WARPS, true>,
                        static_cast<const half *>(input), static_cast<const half *>(weight),
                        static_cast<half *>(output), n, m, k) == cudaSuccess) {
                    return true;
                }
#endif
                FastllmGemmFp16OutProjStreamSm120Kernel<R_MAX, RPW, WARPS, false>
                    <<<grid, WARPS * 32, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(input), static_cast<const half *>(weight),
                        static_cast<half *>(output), n, m, k);
                return cudaGetLastError() == cudaSuccess;
            };
            if (n <= 4) {
                if (launchStream(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{})) return true;
            } else {
                if (launchStream(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{})) return true;
            }
        }
        if (n < 4 || n > maxSplitKN ||
            k < 1024 || k > 2048 || (k % 16) != 0 ||
            m < 1024 || (m % 256) != 0 || FastllmCudaRuntimeArch() != 120 ||
            ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) != 0) {
            return false;
        }
        auto launch = [&](auto rtTag, auto skTag, auto stgTag, auto ksubTag) -> bool {
            constexpr int RT = decltype(rtTag)::value;
            constexpr int SK = decltype(skTag)::value;
            constexpr int STAGES = decltype(stgTag)::value;
            constexpr int K_SUB = decltype(ksubTag)::value;
            const int nTiles = (n + RT * 8 - 1) / (RT * 8);
            SplitKWorkspace scratch;
            if (!scratch.Prepare((k / 16) * nTiles, SK, 16 * RT * 8)) return false;
            const dim3 grid(k / 16, SK, nTiles);
#if CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(128);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                if (cudaLaunchKernelEx(&cfg, FastllmGemmFp16SplitKTCKernel<RT, 4, STAGES, K_SUB, SK, true>,
                        static_cast<const half *>(input), static_cast<const half *>(weight),
                        static_cast<half *>(output), scratch.partials, scratch.counters, n, m, k) == cudaSuccess) {
                    return true;
                }
            }
#endif
            FastllmGemmFp16SplitKTCKernel<RT, 4, STAGES, K_SUB, SK, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(input), static_cast<const half *>(weight),
                    static_cast<half *>(output), scratch.partials, scratch.counters, n, m, k);
            return cudaGetLastError() == cudaSuccess;
        };
        auto dispatchCfg = [&](auto rtTag, auto skTag) -> bool {
            return launch(rtTag, skTag, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
        };
        if (n <= 8) {
            if ((m % 512) == 0) return dispatchCfg(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
            return dispatchCfg(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        } else if (n <= 16) {
            if ((m % 512) == 0) return dispatchCfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
            return dispatchCfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        } else {
            return dispatchCfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        }
#else
        return false;
#endif
    }

    static bool RunFastllmCudaLinearFp16Cublas(
            half *input, half *weight, half *output, half *bias,
            int n, int m, int k, bool addTo) {
        if (TryFastllmCudaHopperFp16Head(input, weight, output, bias, n, m, k, addTo)) return true;
        if (!addTo && !bias && k == 1 && n >= 64 && (m & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(input) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) {
            FastllmGemvFp16N1Kernel<<<(n + 3) / 4, 128, 0, cudaStreamPerThread>>>(input, weight, output, n, m);
            if (cudaPeekAtLastError() == cudaSuccess) return true;
            cudaGetLastError();
        }
        if (!addTo && !bias && FastllmCudaTryHalfMatMulSplitKTC(input, weight, output, n, m, k)) return true;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (n >= 1 && n <= 32 &&
            n >= fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
            const bool launched = addTo
                ? TryLaunchFp16Sm70<half, half, true>(input, weight, output, bias, n, m, k)
                : TryLaunchFp16Sm70<half, half, false>(input, weight, output, bias, n, m, k);
            if (launched) return true;
        }
        if (!addTo && !bias && TrySm70HalfPrefill(input, weight, output, n, m, k)) {
            return true;
        }
#endif
        auto fastllmCublasHandle = getFastllmCublasHandle();
        cublasStatus_t status;
#ifdef CUDA_NO_TENSOR_CORE
        float *cudaFp32Output =
            (float *)FastllmCudaMalloc((size_t)n * k * sizeof(float));
        if (cudaFp32Output == nullptr) {
            return false;
        }
        float h_alpha = 1.0f, h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F;
        cudaDataType_t CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
        status = cublasGemmEx(
            fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
            k, n, m, &h_alpha, weight, AType, m, input, BType, m,
            &h_beta, cudaFp32Output, CType, k, ComputeType,
            static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
        const cublasGemmAlgo_t algo = (FastllmCudaRuntimeArch() == 75)
            ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        if (FastllmCudaRuntimeArch() == 75 && n <= 64) {
            // Wave 4D-1: SM75 small-M (DFlash/decode) FP16 GEMM is HBM-bound; use FP32 TC accumulation
            // to prevent FP16 accumulation overflow (e.g. dflash.fc K=10240 / down_proj K=6144) at 0 ms cost!
            const float f_alpha = 1.0f;
            const float f_beta = addTo ? 1.0f : 0.0f;
            status = cublasGemmEx(
                fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                k, n, m, &f_alpha, weight, CUDA_R_16F, m, input, CUDA_R_16F, m,
                &f_beta, output, CUDA_R_16F, k, CUBLAS_COMPUTE_32F, algo);
        } else {
            __half h_alpha = __float2half_rn(1.0f);
            __half h_beta = addTo ? __float2half_rn(1.0f)
                                  : __float2half_rn(0.0f);
            cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F;
            cudaDataType_t CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
            status = cublasGemmEx(
                fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
                k, n, m, &h_alpha, weight, AType, m, input, BType, m,
                &h_beta, output, CType, k, ComputeType, algo);
        }
#endif
        if (status != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,
                    "FastLLM FP16 cuBLAS GEMM failed: status=%d, "
                    "shape=(n=%d,m=%d,k=%d), addTo=%d, graphCapture=%d.\n",
                    (int)status, n, m, k, addTo ? 1 : 0,
                    FastllmCudaGraphIsCapturingFast() ? 1 : 0);
            fflush(stderr);
#ifdef CUDA_NO_TENSOR_CORE
            FastllmCudaFree(cudaFp32Output);
#endif
            return false;
        }

#ifdef CUDA_NO_TENSOR_CORE
        int len = n * k;
        int threadPerBlock = std::min(256, len);
        if (addTo) {
            half *cudaTempOutput =
                (half *)FastllmCudaMalloc((size_t)len * sizeof(half));
            if (cudaTempOutput == nullptr) {
                FastllmCudaFree(cudaFp32Output);
                return false;
            }
            FastllmCudaFloat2HalfKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(
                    cudaFp32Output, cudaTempOutput, len);
            FastllmAddToKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(
                    output, cudaTempOutput, __float2half_rn(1.0f), len);
            FastllmCudaFree(cudaTempOutput);
        } else {
            FastllmCudaFloat2HalfKernel
                <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(
                    cudaFp32Output, output, len);
        }
        FastllmCudaFree(cudaFp32Output);
#endif
        if (bias != nullptr) {
            FastllmCudaBiasKernel<<<n, 256>>>(output, bias, k);
        }
        return true;
    }

    static bool RunFastllmCudaLinearFp16Native(
            half *input, half *weight, half *output, half *bias,
            int n, int m, int k, bool addTo,
            bool allowRouterSpecialization) {
        LaunchFastllmGemmFp16Fp16(
            input, weight, output, bias, n, m, k, addTo,
            allowRouterSpecialization);
        cudaError_t state = cudaPeekAtLastError();
        if (state != cudaSuccess) {
            fprintf(stderr,
                    "FastLLM native FP16 GEMM launch failed: cuda=%d (%s), "
                    "shape=(n=%d,m=%d,k=%d), addTo=%d, graphCapture=%d.\n",
                    (int)state, cudaGetErrorString(state), n, m, k,
                    addTo ? 1 : 0,
                    FastllmCudaGraphIsCapturingFast() ? 1 : 0);
            fflush(stderr);
            cudaGetLastError();
            return false;
        }
        return true;
    }

    static void ThrowFastllmCudaLinearFp16CublasError() {
        printf("Error: cublas error.\n");
        throw("cublas error");
    }
}

bool FastllmCudaHalfMatMulFloat16WithPath(
                                 const fastllm::Data &input, fastllm::Data &weight,
                                 const fastllm::Data &bias, fastllm::Data &output,
                                 int n, int m, int k, bool addTo,
                                 bool allowRouterSpecialization,
                                 FastllmCudaLinearFp16Path path) {
    // Bias-free Linear also accepts temporary views into merged weights.
    // Creating a zero bias here would allocate during CUDA graph capture.
    if (!bias.dims.empty()) {
        FastllmCudaFP16EnsureBiasOnDevice(weight, bias, k);
        FastllmCudaFP16EnsureBiasHalfOnDevice(weight, bias, k);
    }

    half *cudaInput = (half *) FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *) FastllmCudaPrepareOutput(output);
    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];

    bool ok = true;
    if (path == FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE) {
        ok = n >= 1 && n <= 8 && RunFastllmCudaLinearFp16Native(
            cudaInput, (half *)weight.cudaData, cudaOutput, cudaBiasData,
            n, m, k, addTo, allowRouterSpecialization);
    } else if (path == FASTLLM_CUDA_LINEAR_FP16_PATH_CUBLAS) {
        ok = RunFastllmCudaLinearFp16Cublas(
            cudaInput, (half *)weight.cudaData, cudaOutput, cudaBiasData,
            n, m, k, addTo);
    } else if (path == FASTLLM_CUDA_LINEAR_FP16_PATH_AUTO) {
        FastllmCudaLinearFp16Path autoPath =
            FastllmCudaResolveLinearFp16AutoPath(
                n, m, k, addTo, cudaBiasData != nullptr);
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (autoPath == FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE &&
            !FastllmCudaGraphIsCapturingFast() &&
            FastllmCudaRuntimeArch() == 75 && !addTo && cudaBiasData == nullptr &&
            n >= 8 && m >= 1024 && k >= 512 && (m % 8) == 0 && (k % 8) == 0) {
            autoPath = FASTLLM_CUDA_LINEAR_FP16_PATH_CUBLAS;
        }
#endif
        if (autoPath == FASTLLM_CUDA_LINEAR_FP16_PATH_NATIVE) {
            ok = RunFastllmCudaLinearFp16Native(
                cudaInput, (half *)weight.cudaData, cudaOutput, cudaBiasData,
                n, m, k, addTo, allowRouterSpecialization);
        }
        if (autoPath == FASTLLM_CUDA_LINEAR_FP16_PATH_CUBLAS || !ok) {
            ok = RunFastllmCudaLinearFp16Cublas(
                cudaInput, (half *)weight.cudaData, cudaOutput, cudaBiasData,
                n, m, k, addTo);
        }
    } else {
        ok = false;
    }
    if (!ok && path == FASTLLM_CUDA_LINEAR_FP16_PATH_AUTO) {
        ThrowFastllmCudaLinearFp16CublasError();
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return ok;
}

bool FastllmCudaHalfMatMulFloat16WithRouterSpecialization(
                                 const fastllm::Data &input, fastllm::Data &weight,
                                 const fastllm::Data &bias, fastllm::Data &output,
                                 int n, int m, int k, bool addTo,
                                 bool allowRouterSpecialization) {
    return FastllmCudaHalfMatMulFloat16WithPath(
        input, weight, bias, output, n, m, k, addTo,
        allowRouterSpecialization, FASTLLM_CUDA_LINEAR_FP16_PATH_AUTO);
}

bool FastllmCudaHalfMatMulFloat16Fp32(const void *input, const void *weight, void *output, int n, int m, int k) {
    if (!input || !weight || !output || n <= 0 || m <= 0 || k <= 0) return false;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (FastllmCudaRuntimeArch() == 75 && n == 8 && m == 2048 && k == 2048 &&
        ((uintptr_t(input) & 15) == 0) && ((uintptr_t(weight) & 15) == 0)) {
        if (LaunchSm75HalfLinear<1, 1, 1, 4, false>(
                static_cast<const half *>(input), static_cast<const half *>(weight),
                static_cast<half *>(output), {}, n, k, m)) return true;
    }
#endif
    if (FastllmCudaTryHalfMatMulSplitKTC(input, weight, output, n, m, k)) return true;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (n >= 1 && n <= 32 &&
        n >= fastllm::FastllmCudaGetLinearExactBatchThreshold() &&
        TryLaunchFp16Sm70<half, half, false>(
            static_cast<const half *>(input), static_cast<const half *>(weight),
            static_cast<half *>(output), nullptr, n, m, k)) {
        return true;
    }
#endif
    return HalfGemmFp32Accum(input, weight, output, n, m, k);
}

bool FastllmCudaHalfMatMulFloat16(const fastllm::Data &input, fastllm::Data &weight,
                                 const fastllm::Data &bias, fastllm::Data &output,
                                 int n, int m, int k, bool addTo) {
    return FastllmCudaHalfMatMulFloat16WithRouterSpecialization(
        input, weight, bias, output, n, m, k, addTo, true);
}

bool FastllmCudaQwen35RouterSharedGateFloat16(
        const fastllm::Data &input,
        fastllm::Data &routerWeight,
        fastllm::Data &sharedGateWeight,
        fastllm::Data &routerOutput,
        fastllm::Data &sharedGateOutput,
        bool sigmoidSharedGate) {
    constexpr int HIDDEN = 2048;
    constexpr int EXPERTS = 256;
    constexpr int MAX_GEMV_ROWS = 7;
    const int inputCount = input.Count(0);
    const int rows = inputCount > 0 ? inputCount / HIDDEN : 0;
    if (input.dataType != fastllm::DataType::FLOAT16 ||
        routerWeight.dataType != fastllm::DataType::FLOAT16 ||
        sharedGateWeight.dataType != fastllm::DataType::FLOAT16 ||
        routerOutput.dataType != fastllm::DataType::FLOAT16 ||
        sharedGateOutput.dataType != fastllm::DataType::FLOAT16 ||
        input.dims.empty() ||
        inputCount <= 0 ||
        inputCount % HIDDEN != 0 ||
        rows > MAX_GEMV_ROWS ||
        input.dims.back() != HIDDEN ||
        routerWeight.dims.size() != 2 ||
        routerWeight.dims[0] != EXPERTS ||
        routerWeight.dims[1] != HIDDEN ||
        sharedGateWeight.dims.size() != 2 ||
        sharedGateWeight.dims[0] != 1 ||
        sharedGateWeight.dims[1] != HIDDEN ||
        routerOutput.Count(0) != rows * EXPERTS ||
        sharedGateOutput.Count(0) != rows ||
        routerWeight.cudaData == nullptr ||
        sharedGateWeight.cudaData == nullptr) {
        return false;
    }

    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaRouterOutput = (half*)FastllmCudaPrepareOutput(routerOutput);
    half *cudaSharedGateOutput =
        (half*)FastllmCudaPrepareOutput(sharedGateOutput);
    if (rows == 1) {
        FastllmGemvFp16Fp16Router2048x256Kernel<true>
            <<<EXPERTS + 1, 64>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, false, (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else if (rows == 2) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 2, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else if (rows == 3) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 3, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else if (rows == 4) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 4, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else if (rows == 5) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 5, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else if (rows == 6) {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 6, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    } else {
        FastllmGemvFp16Fp16Kernel2MultiRow<256, 7, true>
            <<<EXPERTS + 1, 256>>>(
                cudaInput, (half*)routerWeight.cudaData, cudaRouterOutput,
                nullptr, HIDDEN, EXPERTS, false,
                (half*)sharedGateWeight.cudaData,
                cudaSharedGateOutput, sigmoidSharedGate);
    }
    checkCudaErrors(
        "Error: CUDA error in FastllmCudaQwen35RouterSharedGateFloat16.",
        cudaGetLastError());
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(routerOutput, cudaRouterOutput);
    FastllmCudaFinishOutput(sharedGateOutput, cudaSharedGateOutput);
    return true;
}

bool FastllmCudaHalfMatMulFloat16AddToNoBias(const fastllm::Data &input, fastllm::Data &weight, fastllm::Data &output, int n, int m, int k) {
    if (n >= 8 || input.dataType != fastllm::DataType::FLOAT16 ||
        weight.dataType != fastllm::DataType::FLOAT16 || output.dataType != fastllm::DataType::FLOAT16) {
        return false;
    }

    half *cudaInput = (half *) FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *) FastllmCudaPrepareOutput(output);
    LaunchFastllmGemmFp16Fp16AddToNoBias(cudaInput, (half*)weight.cudaData, cudaOutput, n, m, k);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// Fused Linear + Swiglu kernel for FP16
// Each block computes one output element p (0 <= p < k).
// It reads two rows of the weight matrix: row p (gate) and row p+k (up),
// computes dot(input[x], weight_gate[p]) and dot(input[x], weight_up[p+k]),
// adds bias, then applies swiglu: output = silu(gate) * up = gate / (1 + exp(-gate)) * up
template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFp16Fp16SwigluKernel(half *A, half *B, half *C, half *bias, int m, int k) {
    // A: input,  shape [PART, m]
    // B: weight, shape [2*k, m], row-major. Row p is the gate row, row p+k is the up row.
    // C: output, shape [PART, k]
    // bias: [2*k] or nullptr
    // m: input dim,  k: output dim (after swiglu)
    __shared__ float sdata_gate[PART][THREAD_PER_BLOCK];
    __shared__ float sdata_up[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    union_half8 regA;
    union_half8 regB_gate;
    union_half8 regB_up;

    int p = blockIdx.x; // output index, 0 <= p < k

#pragma unroll
    for (int x = 0; x < PART; x++) {
        sdata_gate[x][tid] = 0;
        sdata_up[x][tid] = 0;
    }

    const half *baseB_gate = B + p * m;        // gate row
    const half *baseB_up   = B + (p + k) * m;  // up row

    if (m % 8 == 0) {
#pragma unroll
        for (int i = tid * 8; i < m; i += THREAD_PER_BLOCK * 8) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint4 *>(A + x * m + i);
                regB_gate.in = *reinterpret_cast<const uint4 *>(baseB_gate + i);
                regB_up.in = *reinterpret_cast<const uint4 *>(baseB_up + i);
                float sum_gate = 0.0f;
                float sum_up = 0.0f;
                sum_gate += __low2float(regA.out2[0]) * __low2float(regB_gate.out2[0]);
                sum_up   += __low2float(regA.out2[0]) * __low2float(regB_up.out2[0]);
                sum_gate += __high2float(regA.out2[0]) * __high2float(regB_gate.out2[0]);
                sum_up   += __high2float(regA.out2[0]) * __high2float(regB_up.out2[0]);
                sum_gate += __low2float(regA.out2[1]) * __low2float(regB_gate.out2[1]);
                sum_up   += __low2float(regA.out2[1]) * __low2float(regB_up.out2[1]);
                sum_gate += __high2float(regA.out2[1]) * __high2float(regB_gate.out2[1]);
                sum_up   += __high2float(regA.out2[1]) * __high2float(regB_up.out2[1]);
                sum_gate += __low2float(regA.out2[2]) * __low2float(regB_gate.out2[2]);
                sum_up   += __low2float(regA.out2[2]) * __low2float(regB_up.out2[2]);
                sum_gate += __high2float(regA.out2[2]) * __high2float(regB_gate.out2[2]);
                sum_up   += __high2float(regA.out2[2]) * __high2float(regB_up.out2[2]);
                sum_gate += __low2float(regA.out2[3]) * __low2float(regB_gate.out2[3]);
                sum_up   += __low2float(regA.out2[3]) * __low2float(regB_up.out2[3]);
                sum_gate += __high2float(regA.out2[3]) * __high2float(regB_gate.out2[3]);
                sum_up   += __high2float(regA.out2[3]) * __high2float(regB_up.out2[3]);
                sdata_gate[x][tid] += sum_gate;
                sdata_up[x][tid] += sum_up;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float a_val = (float)A[i + x * m];
                sdata_gate[x][tid] += a_val * (float)baseB_gate[i];
                sdata_up[x][tid] += a_val * (float)baseB_up[i];
            }
        }
    }
    __syncthreads();

    // Reduction
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata_gate[x][tid] += sdata_gate[x][tid + s];
                sdata_up[x][tid] += sdata_up[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float gate_val = sdata_gate[x][0];
            float up_val = sdata_up[x][0];
            if (bias != nullptr) {
                gate_val += (float)(__ldg(bias + p));
                up_val += (float)(__ldg(bias + p + k));
            }
            // swiglu: silu(gate) * up = gate / (1 + exp(-gate)) * up
            float silu_gate = gate_val / (1.0f + expf(-gate_val));
            C[p + k * x] = (half)(silu_gate * up_val);
        }
    }
    __syncthreads();
}

void LaunchFastllmGemmFp16Fp16Swiglu(half *input, half *weight, half *output, half *bias, int n, int m, int k) {
    // k is the output dim (after swiglu), weight has 2*k rows
    if (n == 1) {
        FastllmGemvFp16Fp16SwigluKernel<256, 1> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 2) {
        FastllmGemvFp16Fp16SwigluKernel<256, 2> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 3) {
        FastllmGemvFp16Fp16SwigluKernel<256, 3> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 4) {
        FastllmGemvFp16Fp16SwigluKernel<256, 4> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 5) {
        FastllmGemvFp16Fp16SwigluKernel<256, 5> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 6) {
        FastllmGemvFp16Fp16SwigluKernel<256, 6> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 7) {
        FastllmGemvFp16Fp16SwigluKernel<256, 7> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else {
        printf("Error: LaunchFastllmGemmFp16Fp16Swiglu: n > 7.\n");
        exit(0);
    }
}

bool FastllmCudaHalfMatMulFloat16Swiglu(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (n >= 8) {
        return false;
    }

    output.Allocate(false);

    int biasK = k * 2;
    FastllmCudaFP16EnsureBiasOnDevice(weight, bias, biasK);
    FastllmCudaFP16EnsureBiasHalfOnDevice(weight, bias, biasK);

    half *cudaInput = (half *) FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *) FastllmCudaPrepareOutput(output);
    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *) weight.extraCudaHalfData[0];
    LaunchFastllmGemmFp16Fp16Swiglu(cudaInput, (half*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ============ BF16 input × FP16 weight -> BF16 output ============

static void FastllmCudaFP16EnsureBiasBf16OnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    // Store BF16 bias in extraCudaData[1] (extraCudaData[0] is float bias)
    if (bias.dims.empty() || FastllmCudaGraphIsCapturingFast()) return;
    if (weight.cudaData == nullptr || weight.extraCudaData.size() < 2) {
        __nv_bfloat16 *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(__nv_bfloat16));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2Bf16Kernel <<<(k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(__nv_bfloat16));
        }
        checkCudaErrors("Error: CUDA error when moving bias (bf16 for BF16×FP16) to device!", state);
        if (weight.extraCudaData.size() < 2)
            weight.extraCudaData.push_back((void *)cudaBiasData);
        else
            weight.extraCudaData[1] = (void *)cudaBiasData;
    }
}

// BF16 -> FP16 逐元素转换 (clamped to finite FP16 range to prevent +/-Inf * 0 = NaN!)
__global__ void FastllmCudaBf16ToHalfKernelFP16(const __nv_bfloat16 *src, half *dst, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        float v = __bfloat162float(src[idx]);
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        dst[idx] = __float2half_rn(v);
    }
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
// Hopper batch-1 lm_head: four independent output rows per CTA, one warp
// per row. Keep BF16 activations and FP16 weights in their original formats;
// vector loads and FP32 FMA avoid the generic GEMV's shared-memory reduction.
static __global__ void FastllmGemvBf16Fp16HopperHead(
        const __nv_bfloat16 *input, const half *weight, __nv_bfloat16 *output) {
    constexpr int K = 5120;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    float acc[4] = {};
    for (int column = lane * 8; column < K; column += 32 * 8) {
        union __align__(16) {
            uint4 in;
            __nv_bfloat16 values[8];
        } a;
        union_half8 b;
        a.in = *reinterpret_cast<const uint4 *>(input + column);
        b.in = *reinterpret_cast<const uint4 *>(weight + (size_t)row * K + column);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i % 4] = fmaf(__bfloat162float(a.values[i]),
                              __half2float(b.out[i]), acc[i % 4]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) output[row] = __float2bfloat16_rn(sum);
}
#endif

void LaunchFastllmGemmBf16Fp16(__nv_bfloat16 *input, half *weight, __nv_bfloat16 *output, __nv_bfloat16 *bias, int n, int m, int k) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (n == 1 && m == 5120 && k == 248320 && bias == nullptr &&
        fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
        FastllmCudaRuntimeArch() == 90 &&
        (reinterpret_cast<uintptr_t>(input) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(weight) & 15) == 0) {
        FastllmGemvBf16Fp16HopperHead<<<k / 4, 128, 0, cudaStreamPerThread>>>(
            input, weight, output);
        return;
    }
#endif
    if (n == 1) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 1> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 2) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 2> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 3) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 3> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 4) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 4> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 5) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 5> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 6) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 6> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else if (n == 7) {
        FastllmGemvBf16Fp16Kernel2MultiRow<256, 7> <<< k, 256 >>>(input, weight, output, bias, m, k);
    } else {
        for (int i = 0; i < n; i++) {
            FastllmGemvBf16Fp16Kernel2MultiRow<256, 1> <<< k, 256 >>>(input + i * m, weight, output + i * k, bias, m, k);
        }
    }
}

// BF16 input × FP16 weight -> BF16 output
bool FastllmCudaBFloat16MatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    if (!bias.dims.empty()) {
        FastllmCudaFP16EnsureBiasOnDevice(weight, bias, k);
        FastllmCudaFP16EnsureBiasBf16OnDevice(weight, bias, k);
    }

    __nv_bfloat16 *cudaInput = (__nv_bfloat16 *)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16 *)FastllmCudaPrepareOutput(output);
    __nv_bfloat16 *cudaBiasData = (bias.dims.size() == 0 || weight.extraCudaData.size() < 2) ? nullptr : (__nv_bfloat16 *)weight.extraCudaData[1];
    half *weightPtr = (half *)weight.cudaData;

    if (n < 8) {
        LaunchFastllmGemmBf16Fp16(cudaInput, weightPtr, cudaOutput, cudaBiasData, n, m, k);
    } else {
        // 大 batch：将 BF16 input clamp 转 FP16，使用 cublas FP32 累加 + FP32 输出 (防 K=6144/10240 FP16 溢出成 NaN！)，再转 BF16
        auto fastllmCublasHandle = getFastllmCublasHandle();
        half *cudaFp16Input = (half *)FastllmCudaMalloc(n * m * sizeof(half));
        if (cudaFp16Input == nullptr) {
            FastllmCudaSetThreadError();
            return false;
        }

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaBf16ToHalfKernelFP16 <<<(len - 1) / threadPerBlock + 1, threadPerBlock, 0, cudaStreamPerThread>>>(cudaInput, cudaFp16Input, len);

        float *cudaFp32Output = (float *)FastllmCudaMalloc(n * k * sizeof(float));
        if (cudaFp32Output == nullptr) {
            FastllmCudaFree(cudaFp16Input);
            FastllmCudaSetThreadError();
            return false;
        }
        float h_alpha = 1.0f, h_beta = 0.0f;
        const cublasGemmAlgo_t algo = (FastllmCudaRuntimeArch() == 75)
            ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        cublasStatus_t status = cublasGemmEx(fastllmCublasHandle,
                                             CUBLAS_OP_T, CUBLAS_OP_N,
                                             k, n, m,
                                             &h_alpha, weightPtr, CUDA_R_16F,
                                             m, cudaFp16Input, CUDA_R_16F,
                                             m, &h_beta,
                                             cudaFp32Output, CUDA_R_32F,
                                             k, CUBLAS_COMPUTE_32F, algo);
        if (status != CUBLAS_STATUS_SUCCESS) {
            FastllmCudaFree(cudaFp32Output);
            FastllmCudaFree(cudaFp16Input);
            printf("Error: cublas error (BFloat16MatMulFloat16).\n");
            throw("cublas error");
            exit(0);
        }

        len = n * k;
        threadPerBlock = std::min(256, len);
        FastllmCudaFloat2Bf16Kernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock, 0, cudaStreamPerThread>>>(cudaFp32Output, cudaOutput, len);
        if (cudaBiasData != nullptr) {
            FastllmCudaBiasKernel <<<n, 256, 0, cudaStreamPerThread>>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp32Output);
        FastllmCudaFree(cudaFp16Input);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

#include "qwen4-hyper-mix.cuh"
