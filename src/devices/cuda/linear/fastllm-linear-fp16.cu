#include "../moe/fastllm-moe-gguf-resident.h"
//
// Created by huangyuyang on 2/6/26.
//

#include "fastllm-cuda.cuh"
#include "fastllm-linear-bias.cuh"
#ifndef USE_ROCM
#include "../sm75-weight-layout.cuh"
#endif
#include "../models/qwen4-kernel-image.cuh"
#include "packed-half-weights.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "fastllm.h"
#include "utils.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/qwen4-compact-head.h"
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
#include "devices/cuda/fastllm-fp16-mma884.cuh"
namespace {
template <typename InT, typename OutT, bool AddTo>
static bool TryLaunchFp16Sm70(const InT *X, const half *W, OutT *Y, const OutT *bias,
                              int M, int K, int N) {
    if (FastllmCudaRuntimeArch() != 70) return false;
    SplitKWorkspace scratch;
    return fastllm::fp16_mma884::TryLaunchWithWorkspace<InT, OutT, AddTo>(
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

    // This is the exact small-batch native GEMV above with blockIdx.x spread
    // across several independent weights. A CTA still owns one output row,
    // so its products, compensated tree and final FP16 rounding are unchanged.
    template <int PART, bool PDL = false, bool WARP_REDUCE = false>
    __global__ void FastllmHalfMultiLinearExactKernel(
            const half *input,
            const half *weight0, const half *weight1,
            const half *weight2, const half *weight3,
            half *output0, half *output1,
            half *output2, half *output3,
            int outputRows0, int outputRows1,
            int outputRows2, int outputRows3,
            int columns, int rows) {
        if constexpr (WARP_REDUCE) {
            static_assert(PART == 8 && !PDL);
            columns = 2048;
            rows = PART;
        }
        const int first = WARP_REDUCE ? 0 : blockIdx.y * PART;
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
                 column += WARP_REDUCE ? 2048 : blockDim.x * 8) {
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

        if constexpr (WARP_REDUCE) {
            // One warp per token. Each lane takes over eight leaves of the
            // same tree, including the correction on each left operand.
            const int item = tid >> 5, lane = tid & 31;
            float values[8], corrections[4] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) values[j] = partial[item][lane + 32 * j];
#pragma unroll
            for (int step = 4; step > 0; step >>= 1) {
#pragma unroll
                for (int j = 0; j < step; ++j) {
                    const float other = values[j + step] - corrections[j];
                    const float sum = values[j] + other;
                    corrections[j] = (sum - values[j]) - other;
                    values[j] = sum;
                }
            }
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const float rhs = __shfl_down_sync(0xffffffffu, values[0], stride);
                if (lane < stride) {
                    const float other = rhs - corrections[0];
                    const float sum = values[0] + other;
                    corrections[0] = (sum - values[0]) - other;
                    values[0] = sum;
                }
            }
            if (lane == 0) output[row + (size_t)outputRows * item] = (half)values[0];
        } else {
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
template<int TILE, bool WARP_REDUCE = false> void LaunchHalfMultiLinear(const HalfMultiLinearCase &c) {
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
            FastllmHalfMultiLinearExactKernel<TILE, false, WARP_REDUCE><<<dim3(c.total,(rows+TILE-1)/TILE),256,0,cudaStreamPerThread>>>(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDART_VERSION >= 12090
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && CUDART_VERSION >= 12090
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
template <int R_MAX, bool PDL, int Pairs>
__device__ __forceinline__ void Qwen4RouterPairs(int tile,
        const float * __restrict__ A,
        const half * __restrict__ W,
        float * __restrict__ logitsBuf,
        int * __restrict__ arriveCounter,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int N, int M, float routeScale) {
    const int tid = threadIdx.x % 128;
    const int pair = threadIdx.x / 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid0 = (tile * Pairs + pair) * 2;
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

    __shared__ float warp0[Pairs][4][R_MAX];
    __shared__ float warp1[Pairs][4][R_MAX];
    auto *sWarp0 = warp0[pair];
    auto *sWarp1 = warp1[pair];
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
    if (threadIdx.x == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sIsLast = (arr == 128 / Pairs) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (sIsLast) {
        for (int r = threadIdx.x >> 5; r < N; r += 4 * Pairs) {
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
    Qwen4RouterPairs<R_MAX, PDL, 1>(blockIdx.x, A, W, logitsBuf, arriveCounter, outIndex, outScore, N, M, routeScale);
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
    constexpr int SK = 4;
    if ((m % (SK * 16)) != 0) return false;
    const int kPerSplit = m / SK;
    const size_t smemBytes = size_t(n) * kPerSplit * sizeof(float);
    if (smemBytes > 32768) return false;

    SplitKWorkspace sc;
    if (!sc.Prepare(1, SK, n * 256)) return false;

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

template<bool STATIC_PARTS = false>
__global__ void FastllmSplitPackedRowsHalfVec8Kernel(
        const half * __restrict__ src, FastllmSplitPackedSpec spec, int rows) {
    const int row = blockIdx.y;
    const int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = vecIdx * 8;
    if (row >= rows || col >= spec.total) return;
    const uint4 v = *reinterpret_cast<const uint4 *>(src + size_t(row) * spec.total + col);
    if constexpr (STATIC_PARTS) {
        // Constant indices keep all four descriptors in parameter space.
#pragma unroll
        for (int i = 0; i < FASTLLM_HALF_MULTI_LINEAR_MAX; ++i) {
            const int localCol = col - spec.offsets[i];
            if (i < spec.count && unsigned(localCol) < unsigned(spec.widths[i])) {
                *reinterpret_cast<uint4 *>(spec.outputs[i] + size_t(row) * spec.widths[i] + localCol) = v;
                return;
            }
        }
        return;
    }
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
// Only views installed by FastllmCudaCoalesceHalfWeights may be reused here.
// A lookup during prefill or graph capture must never duplicate model weights.
std::map<PackedHalfKey, half *> packedHalfWeights;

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

half *FindCoalescedHalfWeights(int device, int columns, int paddedRows,
                           const fastllm::Data *const *weights, int count) {
    PackedHalfKey key{device, columns, paddedRows, {}};
    for (int i = 0; i < count; ++i) {
        const auto &weight = *weights[i];
        if (!weight.isModelWeight || weight.isFake || weight.cudaDataBorrowed) return nullptr;
        key.parts.emplace_back(&weight, weight.dims[0]);
    }
    std::lock_guard<std::mutex> lock(packedHalfMutex);
    auto existing = packedHalfWeights.find(key);
    return existing == packedHalfWeights.end() ? nullptr : existing->second;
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
    if (!packedHalfWeights.emplace(std::move(key), packed).second) return false;
    for (int i = 0; i < count; ++i) {
        FastllmCudaForceFree(weights[i]->cudaData);
        weights[i]->cudaData = slices[i].cudaData;
        slices[i].cudaData = nullptr;
    }
    return true;
}

#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
#include "basalt-i8.h"
#endif
void FastllmCudaReleasePackedHalfWeights(const fastllm::Data *weight) {
#ifndef USE_ROCM
    fastllm::qwen4::ReleaseSm70DecodeTiles(weight);
    fastllm::sm75::ReleaseWeight(weight->cudaData);
#endif
#ifdef FASTLLM_ENABLE_BASALT_I8_SM120
    if (weight->isBasaltWeight) fastllm::ReleaseBasaltI8DeviceCopies(*weight);
#endif
    std::lock_guard<std::mutex> lock(packedHalfMutex);
    for (auto it = packedHalfWeights.begin(); it != packedHalfWeights.end();) {
        const auto &parts = it->first.parts;
        if (std::none_of(parts.begin(), parts.end(), [weight](const auto &part) { return part.first == weight; })) {
            ++it;
            continue;
        }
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
    for (int i = 0; i < count; i++) {
        const fastllm::Data *weight = weights[i];
        fastllm::Data *output = outputs[i];
        const int weightDevice = weight != nullptr &&
                !weight->dataDeviceIds.empty()
            ? weight->dataDeviceIds[0] : inputDevice;
        const int outputDevice = output != nullptr &&
                !output->dataDeviceIds.empty()
            ? output->dataDeviceIds[0] : inputDevice;
        if (weight == nullptr || output == nullptr ||
            weight->dataDevice != fastllm::DataDevice::CUDA ||
            weight->dataType != fastllm::DataType::FLOAT16 ||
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
        operation.weights[i] = reinterpret_cast<const half *>(weight->cudaData);
        operation.outputs[i] = reinterpret_cast<half *>(output->cudaData);
        operation.widths[i] = weight->dims[0];
        if (operation.total > INT_MAX - weight->dims[0]) return false;
        operation.total += weight->dims[0];
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    const int arch = FastllmCudaRuntimeArch();
    // Eight warps reduce eight independent rows. Only the input stride
    // is fixed. Output widths are read from the projection descriptors.
    if (arch == 89 && rows == 8 && columns == 2048 && count >= 3 && !fastllm::kernels::Enabled()) {
        LaunchHalfMultiLinear<8, true>(operation);
        return cudaGetLastError() == cudaSuccess;
    }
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
            half *packedW = FindCoalescedHalfWeights(inputDevice, columns, operation.total, weights, count);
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
                        if (arch == 89 && rows == 32) {
                            FastllmSplitPackedRowsHalfVec8Kernel<true><<<splitGrid, 256, 0, cudaStreamPerThread>>>(
                                packedOut, spec, rows);
                        } else {
                            FastllmSplitPackedRowsHalfVec8Kernel<false><<<splitGrid, 256, 0, cudaStreamPerThread>>>(
                                packedOut, spec, rows);
                        }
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
    if (devices.size() != 1 || input.dataType != FLOAT16 || weight.dataType != FLOAT16 ||
        weight.dims.size() != 2 || !DenseOn(input, devices) || !DenseOn(weight, devices) ||
        input.dims.back() != weight.dims[1]) return false;
    const int width = weight.dims[1], channels = weight.dims[0];
    const auto rows = input.Count(0) / width;
    // The narrow gate pair benefits from one shared reduction. Use GEMM for the
    // bandwidth-heavy projections, without packing an extra copy of their weights.
    if (rows < 4 || rows > 64 || width < 1024 || channels < 1024) return false;
    CudaDeviceScope guard(devices);
    if (FastllmCudaRuntimeArch() < 75) return false;
    auto dims = input.dims;
    dims.back() = channels;
    if (!PrepareOutput(output, FLOAT16, dims, devices[0])) return false;
    if (PreferWideVerifyGemm(rows) &&
        HalfGemmFp32Accum(input.cudaData, weight.cudaData, output.cudaData, int(rows), width, channels))
        return true;
    return FastllmCudaHalfMatMulFloat16Fp32(input.cudaData, weight.cudaData, output.cudaData,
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
        half *w = FindCoalescedHalfWeights(device, columns, stride, weights, count);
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
          bool EXTRA_GATE = false, bool GATED = false, bool ROW_TILES = false, bool SWIGLU = false>
__global__ void FastllmGemvFp32Fp16Kernel2MultiRow(
        float *A, half *B, float *C, float *bias, int m, int k,
        const half *gateWeight = nullptr, float *gateOutput = nullptr,
        const float *outputGate = nullptr) {
    static_assert(!SWIGLU || (PART == 2 && FIXED_INPUT_SIZE > 0 && EXTRA_GATE && !GATED && !ROW_TILES));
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
            if constexpr (!SWIGLU) regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                // For one token the two accumulators share A and project the
                // matching gate/up rows. Keep the original compensated tree.
                if constexpr (SWIGLU) {
                    const int offset = p == k ? 0 : x * k * FIXED_INPUT_SIZE;
                    regB.in = *reinterpret_cast<const uint2 *>(baseB + offset + i);
                }
                regA = FETCH_FLOAT4(A[i + (SWIGLU ? 0 : x * FIXED_INPUT_SIZE)]);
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
            for (int x = 0; x < (SWIGLU ? 1 : PART); x++) {
                const float projected = __fadd_rn(sdata[x][0], 0.0f);
                gateOutput[x] = 1.0 / (1.0 + expf(-projected));
            }
        } else if constexpr (SWIGLU) {
            const float g = sdata[0][0];
            C[p] = (g / (1.0f + expf(-g))) * sdata[1][0];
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
            const float *biasData = isInjection ? injectionBias : downBias;
            const float bias = biasData ? __ldg(biasData + row) : 0.0f;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        const uint4 raw = __ldcs(reinterpret_cast<const uint4 *>(w + i));
#else
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w + i));
#endif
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

#ifndef USE_ROCM
// SM75 exact FP32xFP16->FP32 kernel for m == 256, k % 32 == 0, rows = 1..8 (e.g. HC mixer 8192x256).
// 32 subwarps of 8 threads per CTA (32 output rows/CTA), 128B-coalesced __ldcs weight reads.
template <int PART>
__global__ __launch_bounds__(256)
void FastllmSm75F32F16K256Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ bias,
        int k) {
    const int tid = int(threadIdx.x);
    __shared__ float sX[PART][256];
#pragma unroll
    for (int p = 0; p < PART; ++p) {
        sX[p][tid] = __ldg(input + size_t(p) * 256u + tid);
    }
    __syncthreads();
    const int subwarp = tid >> 3;
    const int slane = tid & 7;
    const int outRow = int(blockIdx.x) * 32 + subwarp;
    if (outRow >= k) return;
    const uint4 *wRow = reinterpret_cast<const uint4 *>(weight + size_t(outRow) * 256u);
    float acc[PART];
#pragma unroll
    for (int p = 0; p < PART; ++p) acc[p] = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 8 + slane;
        const uint4 wv = __ldcs(wRow + idx);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&wv.w));
        const int col = idx * 8;
#pragma unroll
        for (int p = 0; p < PART; ++p) {
            const float4 x0 = *reinterpret_cast<const float4 *>(&sX[p][col]);
            const float4 x1 = *reinterpret_cast<const float4 *>(&sX[p][col + 4]);
            acc[p] = fmaf(x0.x, w0.x, acc[p]);
            acc[p] = fmaf(x0.y, w0.y, acc[p]);
            acc[p] = fmaf(x0.z, w1.x, acc[p]);
            acc[p] = fmaf(x0.w, w1.y, acc[p]);
            acc[p] = fmaf(x1.x, w2.x, acc[p]);
            acc[p] = fmaf(x1.y, w2.y, acc[p]);
            acc[p] = fmaf(x1.z, w3.x, acc[p]);
            acc[p] = fmaf(x1.w, w3.y, acc[p]);
        }
    }
    const float bv = (bias != nullptr && slane == 0) ? __ldg(bias + outRow) : 0.0f;
#pragma unroll
    for (int p = 0; p < PART; ++p) {
        float v = acc[p];
        v += __shfl_down_sync(0xffffffffu, v, 4, 8);
        v += __shfl_down_sync(0xffffffffu, v, 2, 8);
        v += __shfl_down_sync(0xffffffffu, v, 1, 8);
        if (slane == 0) output[size_t(p) * size_t(k) + outRow] = v + bv;
    }
}

// SM75 exact FP32xFP16->FP32 warp-per-row kernel for m >= 1024, m % 128 == 0, k % 8 == 0, rows = 1..8.
// Catches 8192x2048, 2048x2048 (target & draft), and 2048x4096 without precision downgrade.
template <int ROWS>
__global__ __launch_bounds__(256)
void FastllmSm75F32F16WarpM128Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ bias,
        int m, int k) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int outRow = int(blockIdx.x) * 8 + warp;
    if (outRow >= k) return;
    const int vec4Cols = m >> 2;
    const uint2 *wRow = reinterpret_cast<const uint2 *>(weight + size_t(outRow) * size_t(m));
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
#pragma unroll 4
    for (int c = 0; c < vec4Cols; c += 32) {
        const uint2 wv = __ldcs(wRow + c + lane);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 xv = __ldg(reinterpret_cast<const float4 *>(input + size_t(r) * size_t(m)) + c + lane);
            acc[r] = fmaf(xv.x, w0.x, acc[r]);
            acc[r] = fmaf(xv.y, w0.y, acc[r]);
            acc[r] = fmaf(xv.z, w1.x, acc[r]);
            acc[r] = fmaf(xv.w, w1.y, acc[r]);
        }
    }
    const float bv = (bias != nullptr && lane == 0) ? __ldg(bias + outRow) : 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) output[size_t(r) * size_t(k) + outRow] = v + bv;
    }
}

// SM75 exact single-row fused Shared Gate+Up+SwiGLU + scalar sigmoid gate (M=2048, inter=512).
// Replaces 1025-CTA GEMV + separate SwiGLU kernel with 129 CTAs x 4 warps reading input once per warp.
__global__ __launch_bounds__(128)
void FastllmSm75SharedGateUpSwiglu1Kernel(
        const float * __restrict__ input,
        const half * __restrict__ gateUpWeight,
        const half * __restrict__ gateWeight,
        float * __restrict__ hidden,
        float * __restrict__ gateOut) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (blockIdx.x == 128) {
        if (warp != 0) return;
        const uint4 *wRow = reinterpret_cast<const uint4 *>(gateWeight);
        float acc = 0.0f;
#pragma unroll 4
        for (int c = 0; c < 256; c += 32) {
            const uint4 wv = __ldcs(wRow + c + lane);
            const float4 *xp = reinterpret_cast<const float4 *>(input) + ((c + lane) << 1);
            const float4 x0 = __ldg(xp);
            const float4 x1 = __ldg(xp + 1);
            acc = FastllmAccumulateFp32Half8(acc, x0, x1, wv);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) gateOut[0] = 1.0f / (1.0f + expf(-acc));
        return;
    }
    const int ch = int(blockIdx.x) * 4 + warp;
    const uint4 *wG = reinterpret_cast<const uint4 *>(gateUpWeight + size_t(ch) * 2048u);
    const uint4 *wU = reinterpret_cast<const uint4 *>(gateUpWeight + size_t(ch + 512) * 2048u);
    float accG = 0.0f, accU = 0.0f;
#pragma unroll 4
    for (int c = 0; c < 256; c += 32) {
        const uint4 wg = __ldcs(wG + c + lane);
        const uint4 wu = __ldcs(wU + c + lane);
        const float4 *xp = reinterpret_cast<const float4 *>(input) + ((c + lane) << 1);
        const float4 x0 = __ldg(xp);
        const float4 x1 = __ldg(xp + 1);
        accG = FastllmAccumulateFp32Half8(accG, x0, x1, wg);
        accU = FastllmAccumulateFp32Half8(accU, x0, x1, wu);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        accG += __shfl_down_sync(0xffffffffu, accG, off);
        accU += __shfl_down_sync(0xffffffffu, accU, off);
    }
    if (lane == 0) {
        hidden[ch] = (accG / (1.0f + expf(-accG))) * accU;
    }
}
#endif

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
    } else if (!GATED && m == 256 && k >= 1024 && (k % 32) == 0 &&
               ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0 &&
               fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
               FastllmCudaRuntimeArch() == 75) {
        if (fastllm::sm75::LinearReady<FastllmSm75F32F16K256Kernel<PART>>()) {
            FastllmSm75F32F16K256Kernel<PART><<<k / 32, 256>>>(input, weight, output, bias, k);
            return;
        }
        FastllmGemvFp32Fp16Kernel2MultiRow<256, PART, 0, false, GATED>
            <<<k, 256>>>(input, weight, output, bias, m, k, nullptr, nullptr, gate);
    } else if (!GATED && m >= 1024 && (m % 128) == 0 &&
               k >= 256 && (k % 8) == 0 &&
               ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0 &&
               fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
               FastllmCudaRuntimeArch() == 75) {
        if (fastllm::sm75::LinearReady<FastllmSm75F32F16WarpM128Kernel<PART>>()) {
            FastllmSm75F32F16WarpM128Kernel<PART><<<k / 8, 256>>>(input, weight, output, bias, m, k);
            return;
        }
        FastllmGemvFp32Fp16Kernel2MultiRow<256, PART, 0, false, GATED>
            <<<k, 256>>>(input, weight, output, bias, m, k, nullptr, nullptr, gate);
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
    if (rows >= 2 && rows <= 8 && FastllmCudaRuntimeArch() == 75 && m >= 1024 && (m % 128) == 0 &&
        k >= 256 && (k % 8) == 0 &&
        FastllmCudaGetLinearExactBatchThreshold() == 0 &&
        ((uintptr_t(input.cudaData) | uintptr_t(weight.cudaData)) & 15) == 0) {
        if (fastllm::sm75::LinearReady<FastllmSm75F32F16WarpM128Kernel<4>>()) {
            auto launchSm75 = [&](auto rTag) -> bool {
                constexpr int R = decltype(rTag)::value;
                FastllmSm75F32F16WarpM128Kernel<R><<<k / 8, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(input.cudaData),
                    static_cast<const half *>(weight.cudaData),
                    static_cast<float *>(output.cudaData), nullptr, m, k);
                return cudaGetLastError() == cudaSuccess;
            };
            switch (rows) {
                case 2: return launchSm75(std::integral_constant<int, 2>{});
                case 3: return launchSm75(std::integral_constant<int, 3>{});
                case 4: return launchSm75(std::integral_constant<int, 4>{});
                case 5: return launchSm75(std::integral_constant<int, 5>{});
                case 6: return launchSm75(std::integral_constant<int, 6>{});
                case 7: return launchSm75(std::integral_constant<int, 7>{});
                case 8: return launchSm75(std::integral_constant<int, 8>{});
            }
        }
    }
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

void LaunchFastllmGemmFp32Fp16(float *input, half *weight, float *output, float *bias, int n, int m, int k) {
    switch (n) {
        case 1: LaunchFastllmGemmFp32Fp16SmallRows<1>(input, weight, output, bias, m, k); break;
        case 2: LaunchFastllmGemmFp32Fp16SmallRows<2>(input, weight, output, bias, m, k); break;
        case 3: LaunchFastllmGemmFp32Fp16SmallRows<3>(input, weight, output, bias, m, k); break;
        case 4: LaunchFastllmGemmFp32Fp16SmallRows<4>(input, weight, output, bias, m, k); break;
        case 5: LaunchFastllmGemmFp32Fp16SmallRows<5>(input, weight, output, bias, m, k); break;
        case 6: LaunchFastllmGemmFp32Fp16SmallRows<6>(input, weight, output, bias, m, k); break;
        case 7: LaunchFastllmGemmFp32Fp16SmallRows<7>(input, weight, output, bias, m, k); break;
        case 8: LaunchFastllmGemmFp32Fp16SmallRows<8>(input, weight, output, bias, m, k); break;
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
#include "fastllm-qwen4-shared-down.cuh"

// Eight-row shared expert. Each MMA computes matched gate/up channels.
// Both the standalone and router-fused launches use the same rounding.
__device__ __forceinline__ void Qwen4SharedTile(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        half * __restrict__ output,
        const half * __restrict__ gateW,
        float * __restrict__ gateBuf,
        int rows, int M, int K, int tile) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int WARPS = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ctaOut = tile * 16;
    const int rowBase = blockIdx.y * 8;
    if (rowBase >= rows) return;
    const int rowN = (rows - rowBase < 8) ? (rows - rowBase) : 8;

    if (ctaOut >= K) {
        __shared__ float sGate[WARPS][8];
        float acc[8] = {0.f};
        for (int k = tid * 4; k < M; k += WARPS * 32 * 4) {
            const half2 w0 = *reinterpret_cast<const half2 *>(gateW + k);
            const half2 w1 = *reinterpret_cast<const half2 *>(gateW + k + 2);
            const float2 wf0 = __half22float2(w0), wf1 = __half22float2(w1);
            for (int r = 0; r < rowN; ++r) {
                const float4 a = *reinterpret_cast<const float4 *>(input + size_t(rowBase + r) * M + k);
                const float2 a0 = __half22float2(__halves2half2(__float2half_rn(a.x), __float2half_rn(a.y)));
                const float2 a1 = __half22float2(__halves2half2(__float2half_rn(a.z), __float2half_rn(a.w)));
                acc[r] += a0.x * wf0.x + a0.y * wf0.y + a1.x * wf1.x + a1.y * wf1.y;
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

    // Pair eight gate rows with their matching up rows in the same MMA.
    // Both sums retain the original half rounding before the SwiGLU epilogue.
    auto weightRow = [&](int r) {
        return ctaOut / 2 + (r & 7) + (r >= 8 ? K / 2 : 0);
    };
    const int nSteps = M / K_STEP;
    auto loadStage = [&](int stage, int step) {
        const int kBase = step * K_STEP;
        constexpr int W_VECS = (16 * K_STEP) / 8;
        for (int idx = tid; idx < W_VECS; idx += WARPS * 32) {
            const int r = idx / (K_STEP / 8);
            const int c = (idx % (K_STEP / 8)) * 8;
#if __CUDA_ARCH__ >= 800
            FastllmStage16Cg(&smemW[stage][r][c], weight + size_t(weightRow(r)) * M + kBase + c);
#else
            *reinterpret_cast<int4 *>(&smemW[stage][r][c]) =
                __ldcs(reinterpret_cast<const int4 *>(weight + size_t(weightRow(r)) * M + kBase + c));
#endif
        }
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
        half2 aPrefF0 = __float22half2_rn(make_float2(0.f, 0.f)), aPrefF1 = aPrefF0;
        if (step + 1 < nSteps) {
            const int nkBase = (step + 1) * K_STEP;
#pragma unroll
            for (int it = 0; it < W_ITERS; ++it) {
                const int idx = tid + it * WARPS * 32;
                const int r = idx / (K_STEP / 8);
                const int c = (idx % (K_STEP / 8)) * 8;
                wPref[it] = __ldcs(reinterpret_cast<const int4 *>(weight + size_t(weightRow(r)) * M + nkBase + c));
            }
            const int r = tid / (K_STEP / 4);
            const int c = (tid % (K_STEP / 4)) * 4;
            if (r < rowN) {
                const float4 v = *reinterpret_cast<const float4 *>(input + size_t(rowBase + r) * M + nkBase + c);
                aPrefF0 = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                aPrefF1 = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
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
            const int r = tid / (K_STEP / 4);
            const int c = (tid % (K_STEP / 4)) * 4;
            *reinterpret_cast<half2 *>(&smemA[nxt][r][c]) = aPrefF0;
            *reinterpret_cast<half2 *>(&smemA[nxt][r][c + 2]) = aPrefF1;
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

    if (tid < 64) {
        const int oc = tid >> 3, r = tid & 7;
        if (r < rowN) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += smemRed[w][oc][r];
            float up = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) up += smemRed[w][oc + 8][r];
            const float x = __half2float(__float2half_rn(sum));
            const float y = __half2float(__float2half_rn(up));
            output[size_t(rowBase + r) * (K / 2) + ctaOut / 2 + oc] =
                __float2half_rz((x / (1.0f + expf(-x))) * y);
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void FastllmQwen4SharedTCKernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        half * __restrict__ output,
        const half * __restrict__ gateW,
        float * __restrict__ gateBuf,
        int rows, int M, int K) {
    Qwen4SharedTile(
        input, weight, output, gateW, gateBuf, rows, M, K, blockIdx.x);
}

// Independent work from the same FP32 input. The router uses four warps per
// pair of experts, unchanged from the standalone FP32 top-8 projection.
__global__ __launch_bounds__(256) void Qwen4RouteSharedUp(
        const float *input, const half *router, const half *up, const half *gate,
        half *hidden, float *gates, float *logits, int *counter, int *ids, float *scores,
        int inter, int rows, float scale) {
    const int sharedTiles = inter / 8 + 1;
    int tile = blockIdx.x;
    bool isRouter = tile >= sharedTiles;
    if (isRouter) tile -= sharedTiles;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    // Interleave the two independent projections. Starting the router in
    // the first wave hides its last-CTA top-8 reduction behind shared work.
    if (inter == 512 && rows > 3) {
        tile = blockIdx.x / 2;
        isRouter = blockIdx.x & 1;
    }
#endif
    if (isRouter)
        Qwen4RouterPairs<8, false, 2>(tile, input, router, logits, counter, ids, scores, rows, 2048, scale);
    else
        Qwen4SharedTile(input, up, hidden, gate, gates, rows, 2048, 2 * inter, tile);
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
    Qwen4SharedDownTile<Warps, RowTiles>(input, weight, output, gateBuf, rows, M, K,
                                         blockIdx.x, threadIdx.x, threadIdx.z);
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

static uint64_t SharedCublasMaxRows() {
    constexpr uint64_t maxRows = 256;
    return maxRows;
}

}
#endif
namespace fastllm {
bool LaunchGgufRouterShared(const Data &input, const Data &router, const Data &up, const Data &down,
                             const Data &gate, float scale, Data &ids, Data &scores, Data &hidden,
                             Data &gates, const void *&downPtr) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    // Quantized shared experts use their native GGUF projection instead.
    if (up.dataType != FLOAT16 || down.dataType != FLOAT16 || !up.cudaData || !down.cudaData) return false;
    const half *w13 = static_cast<const half *>(up.cudaData);
    const half *w2 = static_cast<const half *>(down.cudaData);
    SplitKWorkspace sc;
    if (!sc.PrepareRaw(8 * 256, 1)) return false;
    downPtr = w2;
    const int inter = down.dims[1];
    if (FastllmCudaRuntimeArch() == 75) {
        (void)fastllm::sm75::LinearReady<Qwen4RouteSharedUp, true>();
    }
    Qwen4RouteSharedUp<<<64 + inter / 8 + 1, 256, 0, cudaStreamPerThread>>>(
        static_cast<const float *>(input.cudaData), static_cast<const half *>(router.cudaData),
        w13, static_cast<const half *>(gate.cudaData), static_cast<half *>(hidden.cudaData),
        static_cast<float *>(gates.cudaData), sc.partials, sc.counters, static_cast<int *>(ids.cudaData),
        static_cast<float *>(scores.cudaData), inter, input.dims[0], scale);
    return cudaGetLastError() == cudaSuccess;
#else
    return false;
#endif
}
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
    const uint64_t rows = input.Count(0) / inputWidth;
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (gateUpWeight.dataType == DataType::FP8_E4M3 && downWeight.dataType == DataType::FP8_E4M3 &&
        (gateWeight.dataType == DataType::FP8_E4M3 || gateWeight.dataType == DataType::FLOAT16)) {
        // Wide verification uses the grouped routed GEMMs. Keep its shared
        // branch in E4M3 too, without expanding the two projections per layer.
        if (rows > 64 && rows <= 256 && input.dims.size() == 2 &&
            inputWidth == 2048 && intermediate == 512 && gateWeight.dataType == DataType::FP8_E4M3 &&
            input.dataDeviceIds.size() == 1 && input.cudaData && FastllmCudaRuntimeArch() == 120 &&
            input.dataDeviceIds.front() == FastllmCudaGetDevice()) {
            Data activation, scalar;
            const int device = input.dataDeviceIds.front();
            if (qwen4::PrepareOutput(activation, FLOAT16, input.dims, device) &&
                qwen4::PrepareOutput(scalar, FLOAT16, {int(rows), 1}, device) &&
                qwen4::PrepareOutput(output, FLOAT32, input.dims, device)) {
                const int n = int(rows) * inputWidth;
                FastllmCudaFloat2HalfKernel<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    static_cast<float *>(input.cudaData), static_cast<half *>(activation.cudaData), n);
                if (TryFastllmCudaFp8SharedExpertPrefill(activation, gateUpWeight, downWeight,
                                                         gateWeight, scalar, output, true)) return true;
            }
        }
        if (TryFastllmCudaFp8SharedExpert(
                input, gateUpWeight, downWeight, gateWeight, gateUp, hidden, gate, output)) {
            return true;
        }
    }
#endif
    const uint64_t sharedMinRows = 8;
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
        const int wDev = weight->dataDeviceIds.empty() ? inputDev : weight->dataDeviceIds[0];
        if (weight->dataDevice != DataDevice::CUDA || weight->dataType != DataType::FLOAT16 || weight->multiDeviceData ||
            weight->cudaData == nullptr || wDev != inputDev ||
            (reinterpret_cast<uintptr_t>(weight->cudaData) & 7) != 0) {
            return false;
        }
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    const auto *gateUpFp16 = static_cast<const half *>(gateUpWeight.cudaData);
    const auto *downFp16 = static_cast<const half *>(downWeight.cudaData);
    const bool useSharedTc = rows >= sharedMinRows && rows <= sharedMaxRows && FastllmCudaRuntimeArch() >= 75 &&
        inputWidth >= 1024 && (inputWidth % 128) == 0 && (intermediate % 64) == 0 &&
        ((reinterpret_cast<uintptr_t>(gateUpFp16) |
          reinterpret_cast<uintptr_t>(downFp16) |
          reinterpret_cast<uintptr_t>(gateWeight.cudaData)) & 15) == 0;
    const bool fusedSwiGlu = useSharedTc && rows <= 16 && FastllmCudaRuntimeArch() >= 120;
#else
    constexpr bool fusedSwiGlu = false;
#endif
    Data *outputs[] = {&gateUp, &hidden, &gate, &output};
    const int widths[] = {2 * intermediate, intermediate, 1, inputWidth};
    const bool singleSwiGlu = rows == 1 && inputWidth == 2048 && intermediate == 512 &&
                               FastllmCudaRuntimeArch() == 120;
    // The fused projection writes hidden directly, without a gate/up tensor.
    for (int i = (fusedSwiGlu || singleSwiGlu) ? 1 : 0; i < 4; ++i) {
        outputs[i]->ToDevice(DataDevice::CUDA, input.dataDeviceIds, false);
        auto dims = input.dims;
        dims.back() = widths[i];
        outputs[i]->Resize(dims);
        outputs[i]->Allocate(false);
    }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    if (useSharedTc) {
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
                setMax((const void*)FastllmQwen4SharedTC16Kernel<float, half, 8, true, false>);
                setMax((const void*)FastllmQwen4SharedTC16Kernel<half, float, 4, false, true>);
                setMax((const void*)FastllmGemmFp32Fp16RouterTCKernel<4, 4, 1, 8, false>);
                setMax((const void*)FastllmGemmFp32Fp16RouterTC16Kernel<4, 4, 1, 8, false>);
                sharedCarveoutMask.fetch_or(1ULL << dev, std::memory_order_relaxed);
            }
        }
        if (fusedSwiGlu) {
            const unsigned nTiles8 = (unsigned)((rows + 7) / 8);
            FastllmQwen4SharedTCKernel
                <<<dim3((2 * intermediate) / 16 + 1, nTiles8), 256, 0, cudaStreamPerThread>>>(
                    (const float *)input.cudaData, gateUpFp16,
                    (half *)hidden.cudaData, (const half *)gateWeight.cudaData,
                    (float *)gate.cudaData, (int)rows, inputWidth, 2 * intermediate);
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
    if (rows == 1 && FastllmCudaRuntimeArch() == 75 && inputWidth == 2048 && intermediate == 512 &&
        fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
        ((uintptr_t(input.cudaData) | uintptr_t(gateUpWeight.cudaData) | uintptr_t(gateWeight.cudaData) |
          uintptr_t(downWeight.cudaData)) & 15) == 0) {
        if (fastllm::sm75::LinearReady<FastllmSm75SharedGateUpSwiglu1Kernel>()) {
            FastllmSm75SharedGateUpSwiglu1Kernel<<<129, 128, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(input.cudaData),
                static_cast<const half *>(gateUpWeight.cudaData),
                static_cast<const half *>(gateWeight.cudaData),
                static_cast<float *>(hidden.cudaData),
                static_cast<float *>(gate.cudaData));
            LaunchFastllmGemmFp32Fp16SmallRows<1, true>(
                static_cast<float *>(hidden.cudaData), static_cast<half *>(downWeight.cudaData),
                static_cast<float *>(output.cudaData), nullptr, intermediate, inputWidth,
                static_cast<float *>(gate.cudaData));
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (rows >= 2 && FastllmCudaRuntimeArch() == 120 && (inputWidth % 256) == 0 && (intermediate % 256) == 0 &&
        ((uintptr_t(input.cudaData) | uintptr_t(gateUpWeight.cudaData) | uintptr_t(gateWeight.cudaData) |
          uintptr_t(downWeight.cudaData)) & 15) == 0) {
        auto launchSe = [&](auto nTag) -> bool {
            constexpr int N = decltype(nTag)::value;
            const int guK = 2 * intermediate;
            FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 2, 1, true, false>
                <<<guK / 2 + 1, 32, 0, cudaStreamPerThread>>>(
                    (const float *)input.cudaData, (const half *)gateUpWeight.cudaData,
                    (float *)gateUp.cudaData, nullptr, inputWidth, guK,
                    (const half *)gateWeight.cudaData, (float *)gate.cudaData);
            FastllmCudaSwiglu(gateUp, hidden);
            constexpr int warps = N <= 4 ? 4 : 2;
            FastllmGemvFp32Fp16WarpStreamSm120Kernel<N, 4 / warps, warps, false, true>
                <<<inputWidth / 4, warps * 32, 0, cudaStreamPerThread>>>(
                    (const float *)hidden.cudaData, (const half *)downWeight.cudaData,
                    (float *)output.cudaData, nullptr, intermediate, inputWidth,
                    nullptr, nullptr, (const float *)gate.cudaData);
            return cudaGetLastError() == cudaSuccess;
        };
        switch (rows) {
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
    if (rows > 7) return false;
    if (singleSwiGlu) {
        FastllmGemvFp32Fp16Kernel2MultiRow<256, 2, 2048, true, false, false, true>
            <<<intermediate + 1, 256, 0, cudaStreamPerThread>>>(
                (float *)input.cudaData, (half *)gateUpWeight.cudaData, (float *)hidden.cudaData,
                nullptr, inputWidth, intermediate, (half *)gateWeight.cudaData, (float *)gate.cudaData);
        LaunchFastllmGemmFp32Fp16SmallRows<1, true>(
            (float *)hidden.cudaData, (half *)downWeight.cudaData, (float *)output.cudaData,
            nullptr, intermediate, inputWidth, (float *)gate.cudaData);
        return true;
    }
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
    AssertInFastLLM(PrepareOutput(output, FLOAT32, down.dims, down.dataDeviceIds.front()),
                    "Qwen shared expert gate output allocation failed.");
    SharedGateToFloat<<<dim3((pairs - 1) / 256 + 1, rows), 256>>>(
        (const half2 *)down.cudaData, (const half *)gate.cudaData, (float2 *)output.cudaData, pairs);
#endif
}

bool fastllm::qwen4::TryRouterSharedPrefill(const Data &input, Data &router, Data &gateUp,
        Data &down, Data &gate, Data &routerLogits, Data &sharedOutput, Data *halfInput, SharedExpertTerms *terms,
        const Data *precomputedHalf, Data *preinitOutput) {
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
    for (const Data *w : {&router, &gateUp, &down, &gate}) {
        if ((!fp8Shared && w->dataType != FLOAT16) || w->dims.size() != 2 || !DenseOn(*w, devices)) return false;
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
    const bool directFp16Router = (experts == 256);
    allocate(routerLogits, directFp16Router ? FLOAT16 : FLOAT32, experts);
    Data localActivation, projected, hidden, localScalar;
    Data &scalar = terms ? terms->gate : localScalar;
    const bool inputIsHalf = (input.dataType == FLOAT16);
    const bool usePrecomputedHalf = !inputIsHalf && !halfInput && precomputedHalf &&
        precomputedHalf->dataType == FLOAT16 && precomputedHalf->dims == input.dims &&
        DenseOn(*precomputedHalf, devices);
    Data &activationBuf = halfInput ? *halfInput : localActivation;
    if (!inputIsHalf && !usePrecomputedHalf) allocate(activationBuf, FLOAT16, width);
    const Data &activation = inputIsHalf ? input : (usePrecomputedHalf ? *precomputedHalf : activationBuf);
    allocate(scalar, FLOAT16, 1);

    auto handle = getFastllmCublasHandle();
    const half alpha = __float2half_rn(1.f), beta = __float2half_rn(0.f);
    const int n = rows * width, r = rows * experts;
    if (!inputIsHalf && !usePrecomputedHalf) {
        if (fp8Shared) FastllmFloatToHalf(input.cudaData, activationBuf.cudaData, n);
        else FastllmCudaFloat2HalfKernel<<<(n-1)/256+1, 256>>>((float *)input.cudaData, (half *)activationBuf.cudaData, n);
    }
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
        FastllmCudaHalf2FloatKernel<<<(r-1)/256+1, 256>>>((half *)projected.cudaData, (float *)routerLogits.cudaData, r);
    }

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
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

    if (terms) allocate(terms->down, FLOAT16, width);
    else allocate(sharedOutput, FLOAT32, width);
    allocate(projected, FLOAT16, std::max({2 * inner, directFp16Router ? 0 : experts, (halfInput || inputIsHalf) && !terms ? width : 0}));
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
    project(gateUp, activation, projected);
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
    Data &downOutput = terms ? terms->down : ((halfInput || inputIsHalf) ? projected : activationBuf);
    project(down, hidden, downOutput);
    if (terms) return true;
    SharedGateToFloat<<<dim3((width/2-1)/256+1, rows), 256>>>(
        (half2 *)downOutput.cudaData, (half *)scalar.cudaData, (float2 *)sharedOutput.cudaData, width/2);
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

bool fastllm::qwen4::TryVerifyHead(const Data &input, Data &weight, Data &output, bool adaptiveWidth) {
    if (weight.dataType == FP8_E4M3) {
        // A large vocabulary provides enough tiles even when the adaptive
        // verifier shrinks to just one proposal and the bonus row.
        const bool wideHead = adaptiveWidth && weight.dims.size() == 2 && weight.dims[0] >= 32768;
        return TryBlockFp8Projection(input, weight, output, wideHead);
    }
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
    if ((weight.cudaHeadStorage || FastllmCudaGraphIsCapturingFast()) && UseCompactHeadForProjection(weight))
        return TryCompactVerifyHead(input, weight, output, adaptiveWidth);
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

bool FastllmCudaMatMulFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    fastllm::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<float>(weight, bias, k);
    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);

    if (n < 8) {
        LaunchFastllmGemmFp32Fp16(cudaInput, (half*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k);
#ifndef USE_ROCM
    } else if (n == 8 && CanUseVocabGemv8(cudaInput, static_cast<const half *>(weight.cudaData), m, k)) {
        LaunchVocabGemv8(cudaInput, static_cast<const half *>(weight.cudaData), cudaOutput,
                         cudaBiasData, m, k);
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
    } else if (n <= 32 &&
               n >= fastllm::FastllmCudaGetLinearExactBatchThreshold() &&
               TryLaunchFp16Sm70<float, float, false>(
                   cudaInput, (half*)weight.cudaData, cudaOutput,
                   cudaBiasData,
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
        if (cudaBiasData) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp16Input);
#else
        FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput,
                                                                                           len);

        if (cudaBiasData) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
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

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace {
// Ask Lt for the algorithm of the original projection, then validate it on
// the local rows. Never run or allocate the full-size GEMM. Split-K changes
// at shard boundaries can otherwise flip expert selection in later layers.
using HyperScratch = std::unique_ptr<void, decltype(&FastllmCudaFree)>;
bool TryShardedHyperProjection(const void *x, const void *weight, void *out, int rows, int columns,
                               bool halfCompute, cudaStream_t stream, HyperScratch &scratch) {
    using namespace fastllm_bf16_lt;
    const int full = fastllm::qwen4::HyperShardScope::Rows();
    if (!full || (rows != full / 2 && rows != (full + 1) / 2) || FastllmCudaGraphIsCapturingFast() ||
        (columns != 256 && columns != 4) ||
        ((uintptr_t(x) | uintptr_t(weight) | uintptr_t(out)) & 15u)) return false;
    const int device = FastllmCudaGetDevice();
    State *state = GetState(device, false, false);
    if (!state) return false;
    // The algorithm depends on the library and device. Cache only the most
    // recent shard shape per projection, so ragged prompts cannot grow it.
    struct Entry {
        int full = 0, rows = 0;
        std::unique_ptr<Plan> plan;
    };
    static thread_local std::map<int, std::array<Entry, 4>> cache;
    auto &entry = cache[device][int(halfCompute) * 2 + (columns == 4)];
    if (entry.full != full || entry.rows != rows) {
        auto plan = std::make_unique<Plan>();
        const auto select = [&]() {
            Key key{full, columns, 8192, 16, 16, 16, int(CUDA_R_16F), halfCompute ? halfPrefillPlan : 0};
            Plan reference;
            SearchResources search;
            if (!MakeLayouts(reference, key) ||
                !CheckBlas(cublasLtMatmulPreferenceCreate(&search.preference)) ||
                !CheckBlas(cublasLtMatmulPreferenceSetAttribute(search.preference,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceBytes, sizeof(workspaceBytes)))) return false;
            cublasLtMatmulHeuristicResult_t algo{}, checked{};
            int count = 0;
            if (!CheckBlas(cublasLtMatmulAlgoGetHeuristic(state->handle, reference.op, reference.a, reference.b,
                    reference.c, reference.c, search.preference, 1, &algo, &count)) ||
                !count || algo.state != CUBLAS_STATUS_SUCCESS) return false;
            key[0] = rows;
            if (!MakeLayouts(*plan, key) ||
                !CheckBlas(cublasLtMatmulAlgoCheck(state->handle, plan->op, plan->a, plan->b, plan->c, plan->c,
                                                  &algo.algo, &checked)) ||
                checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize > workspaceBytes) return false;
            plan->algo = algo.algo;
            plan->workspaceSize = checked.workspaceSize;
            return true;
        };
        plan->valid = select();
        entry = {full, rows, std::move(plan)};
    }
    auto &p = *entry.plan;
    if (!p.valid) return false;
    void *buffer = nullptr;
    if (p.workspaceSize && FastllmCudaTryMalloc(&buffer, p.workspaceSize) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    scratch.reset(buffer);
    const float one = 1.f, zero = 0.f;
    const half h1 = __float2half(1.f), h0 = __float2half(0.f);
    return CheckBlas(cublasLtMatmul(state->handle, p.op, halfCompute ? static_cast<const void *>(&h1) : &one,
        weight, p.a, x, p.b, halfCompute ? static_cast<const void *>(&h0) : &zero,
        out, p.c, out, p.c, &p.algo, buffer, p.workspaceSize, stream));
}
} // namespace
#endif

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
        bool sharded = false;
#ifndef USE_ROCM
        HyperScratch scratch(nullptr, FastllmCudaFree);
        if (m == 8192) sharded = TryShardedHyperProjection(cudaFp16Input, weight.cudaData, cudaFp16Output,
            n, k, true, cudaStreamPerThread, scratch);
#endif
        const cublasStatus_t status = sharded ? CUBLAS_STATUS_SUCCESS : cublasGemmEx(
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

#include "../models/qwen4-hc-repack-sm75.cuh"
static bool Qwen4RunProjectedMix(const fastllm::Data *scales, const fastllm::Data *weight,
        const fastllm::Data &normalized,
        const fastllm::Data &lowRank,
        fastllm::Data &upWeight,
        fastllm::Data &output, int groups) {
    if (upWeight.dataDevice == fastllm::DataDevice::CUDA && upWeight.dataType == fastllm::DataType::FLOAT16 &&
        upWeight.cudaData && upWeight.dataDeviceIds.size() == 1 &&
        fastllm::qwen4::GetSm75HcKind(upWeight.cudaData, upWeight.dataDeviceIds[0]) != fastllm::qwen4::Sm75HcKind::None) {
        fastllm::Data unpackedUp;
        if (!fastllm::qwen4::UnpackSm75HcFp16Weight(upWeight, unpackedUp, upWeight.dataDeviceIds[0], cudaStreamPerThread)) {
            return false;
        }
        return Qwen4RunProjectedMix(scales, weight, normalized, lowRank, unpackedUp, output, groups);
    }
    if (normalized.dataDevice != fastllm::DataDevice::CUDA ||
        lowRank.dataDevice != fastllm::DataDevice::CUDA ||
        upWeight.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        normalized.dataType != fastllm::DataType::FLOAT32 ||
        (lowRank.dataType != fastllm::FLOAT32 && lowRank.dataType != fastllm::FLOAT16) ||
        upWeight.dataType != fastllm::DataType::FLOAT16 ||
        normalized.dims.empty() || lowRank.dims.empty() ||
        upWeight.dims.size() != 2 || groups <= 0 ||
        normalized.dims.back() % groups != 0 ||
        lowRank.dims.back() != upWeight.dims[1] ||
        normalized.dims.back() != upWeight.dims[0]) {
        return false;
    }
    const int m = lowRank.dims.back();
    const int n = (int)(lowRank.Count(0) / m);
#ifdef CUDA_NO_TENSOR_CORE
    if (FastllmCudaRuntimeArch() != 60 || n < 2 || n >= 8) return false;
#endif
    const int k = upWeight.dims[0];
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
    fastllm::Data projected(fastllm::DataType::FLOAT16);
    projected.Resize(normalized.dims);
    projected.ToDevice(fastllm::DataDevice::CUDA,
                       normalized.dataDeviceIds);
    projected.Allocate(false);
    half *cudaProjected =
        (half*)FastllmCudaPrepareOutput(projected);
    if (cudaInput == nullptr || cudaProjected == nullptr ||
        cudaFp16Input == nullptr) {
        if (cudaInput != nullptr) {
            FastllmCudaFinishInput(lowRank, cudaInput);
        }
        if (cudaProjected != nullptr) {
            FastllmCudaFinishOutput(projected, cudaProjected);
        }
        if (convert && cudaFp16Input != nullptr) {
            FastllmCudaFree(cudaFp16Input);
        }
        return false;
    }

    if (convert) {
        const int inputLength = n * m;
        const int threads = std::min(256, inputLength);
        FastllmCudaFloat2HalfKernel<<<(inputLength-1)/threads+1, threads>>>(
            static_cast<float *>(cudaInput), cudaFp16Input, inputLength);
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
    if (scales) return fastllm::qwen4::FinishFactoredMix(normalized, *scales, *weight, projected, groups, output);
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
    if (downWeight.dataDevice == fastllm::DataDevice::CUDA && downWeight.dataType == fastllm::DataType::FLOAT16 &&
        downWeight.cudaData && downWeight.dataDeviceIds.size() == 1 &&
        fastllm::qwen4::GetSm75HcKind(downWeight.cudaData, downWeight.dataDeviceIds[0]) != fastllm::qwen4::Sm75HcKind::None) {
        fastllm::Data unpackedDown;
        if (!fastllm::qwen4::UnpackSm75HcFp16Weight(downWeight, unpackedDown, downWeight.dataDeviceIds[0], cudaStreamPerThread)) {
            return false;
        }
        return Qwen4HyperProjectReference(input, unpackedDown, injectionWeight, activated, injection, groups);
    }
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        downWeight.dataDevice != fastllm::DataDevice::CUDA ||
        injectionWeight.dataDevice != fastllm::DataDevice::CUDA ||
        activated.dataDevice != fastllm::DataDevice::CUDA ||
        injection.dataDevice != fastllm::DataDevice::CUDA ||
        (input.dataType != fastllm::DataType::FLOAT32 &&
         input.dataType != fastllm::DataType::FLOAT16) ||
        downWeight.dataType != fastllm::DataType::FLOAT16 ||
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

    // Both HC projections are bias-free. An unpacked weight can be a
    // short-lived graph tensor, so never allocate a zero bias on it.
    void *cudaInputRaw = FastllmCudaPrepareInput(input);
    float *cudaInput = (float*)cudaInputRaw;
    float *cudaActivated = (float*)FastllmCudaPrepareOutput(activated);
    float *cudaInjection = (float*)FastllmCudaPrepareOutput(injection);
    const float *downBias = nullptr;
    const float *injectionBias = nullptr;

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
        {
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
    fastllm::fp16_mma884::MWarpFp16Project<MWarps, MWarps <= 2 ? 2 : 1, 8>(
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
    const int total=downRows+groups;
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

struct HyperProjectCase {const fastllm::Data *input;fastllm::Data *down,*inject,*activated,*injection;int groups;bool parallel = false;};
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
            nullptr, nullptr, m,down,inject,c.groups,count);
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
        if (!c.parallel && c.down->dataType == FLOAT16 && c.inject->dataType == FLOAT16 &&
            c.down->dims.size() == 2 && c.inject->dims.size() == 2 &&
            c.down->dims[1] == inner && c.inject->dims[1] == inner &&
            c.inject->dims[0] == c.groups) {
            const int dev = c.input->dataDeviceIds.empty() ? FastllmCudaGetDevice() : c.input->dataDeviceIds[0];
            const Data *weights[] = {c.down, c.inject};
            paddedRows = (down + c.groups + 7) / 8 * 8;
            packedWeight = FindCoalescedHalfWeights(dev, inner, paddedRows, weights, 2);
        }
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        const bool packedHalfHc = packedWeight && c.input->dataType == FLOAT16 &&
            c.activated->dataType == FLOAT16 && inner == 8192 && down == 256 && c.groups == 4;
        if (packedHalfHc && rows >= 8 && rows <= 32 &&
            rows >= FastllmCudaGetLinearExactBatchThreshold() &&
            (reinterpret_cast<uintptr_t>(c.input->cudaData) & 15) == 0 &&
            (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) && fp16_mma884::IsBinaryReady(FastllmCudaGetDevice()) &&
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
                    case 1: launch(fp16_mma884::TileDim<1>); break;
                    case 2: launch(fp16_mma884::TileDim<2>); break;
                    case 3: launch(fp16_mma884::TileDim<3>); break;
                    case 4: launch(fp16_mma884::TileDim<4>); break;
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
            for (Data *v : {&projected, &gate}) {
                v->dataDevice = CUDA;
                v->dataDeviceIds = c.input->dataDeviceIds;
                v->Allocate(false);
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
                    cublasStatus_t st = cublasGemmEx(main, CUBLAS_OP_T, CUBLAS_OP_N, paddedRows, count, inner,
                            &alphaF, packedWeight, CUDA_R_16F, inner, activation, CUDA_R_16F, inner,
                            &betaF, packedOut.cudaData, CUDA_R_16F, paddedRows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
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
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
            auto *side = c.parallel ? GetHyperProjectionStream() : nullptr;
            HyperScratch downScratch(nullptr, FastllmCudaFree), gateScratch(nullptr, FastllmCudaFree);
#endif
            auto project=[&](cublasHandle_t handle,Data *weight,Data &out,int width) {
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
                if (inner == 8192 && TryShardedHyperProjection(activation, weight->cudaData, out.cudaData,
                    count, width, false, side && handle == side->handle ? side->stream : cudaStreamPerThread,
                    weight == c.inject ? gateScratch : downScratch)) return true;
#endif
                return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,count,inner,
                    &alphaF,weight->cudaData,CUDA_R_16F,inner,activation,CUDA_R_16F,inner,
                    &betaF,out.cudaData,CUDA_R_16F,width,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS;
            };
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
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
            if (!project(main, c.down, projected, down) || !project(main, c.inject, gate, c.groups)) return false;
            const int blocks = std::min<uint64_t>(65535, (uint64_t(count)*(down+c.groups)+255)/256);
            auto activate = [&](auto *out) {
                FastllmHyperProjectHalfActivate<<<blocks,256,0,cudaStreamPerThread>>>(
                    static_cast<half *>(projected.cudaData), static_cast<half *>(gate.cudaData),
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
    if (downWeight.dataDevice == CUDA && downWeight.dataType == FLOAT16 &&
        downWeight.cudaData && downWeight.dataDeviceIds.size() == 1 &&
        qwen4::GetSm75HcKind(downWeight.cudaData, downWeight.dataDeviceIds[0]) != qwen4::Sm75HcKind::None) {
        Data unpackedDown;
        if (!qwen4::UnpackSm75HcFp16Weight(downWeight, unpackedDown, downWeight.dataDeviceIds[0], cudaStreamPerThread)) {
            return false;
        }
        return FastllmCudaQwen4HyperProject(input, unpackedDown, injectionWeight, activated, injection, groups);
    }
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

#ifndef USE_ROCM
// SM75 zero-SMEM 4-warp/CTA FP16xFP16->FP32->FP16 kernel for m == 2048, k % 4 == 0, n = 1..8.
// Uses 160 CTAs for k=640 (vs 40 CTAs in TC), 128B-coalesced __ldcs weight reads, exact FP32 accumulation.
template <int ROWS>
__global__ __launch_bounds__(128)
void FastllmSm75F16F16M2048WarpKernel(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        half * __restrict__ output,
        int k) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int outRow = int(blockIdx.x) * 4 + warp;
    if (outRow >= k) return;
    const uint4 *wRow = reinterpret_cast<const uint4 *>(weight + size_t(outRow) * 2048u);
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 256; c += 32) {
        const uint4 wv = __ldcs(wRow + c + lane);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&wv.w));
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * 2048u) + c + lane);
            const float2 x0 = __half22float2(*reinterpret_cast<const half2 *>(&xv.x));
            const float2 x1 = __half22float2(*reinterpret_cast<const half2 *>(&xv.y));
            const float2 x2 = __half22float2(*reinterpret_cast<const half2 *>(&xv.z));
            const float2 x3 = __half22float2(*reinterpret_cast<const half2 *>(&xv.w));
            acc[r] = fmaf(x0.x, w0.x, acc[r]);
            acc[r] = fmaf(x0.y, w0.y, acc[r]);
            acc[r] = fmaf(x1.x, w1.x, acc[r]);
            acc[r] = fmaf(x1.y, w1.y, acc[r]);
            acc[r] = fmaf(x2.x, w2.x, acc[r]);
            acc[r] = fmaf(x2.y, w2.y, acc[r]);
            acc[r] = fmaf(x3.x, w3.x, acc[r]);
            acc[r] = fmaf(x3.y, w3.y, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) output[size_t(r) * size_t(k) + outRow] = __float2half_rn(v);
    }
}
#endif

void LaunchFastllmGemmFp16Fp16(half *input, half *weight, half *output, half *bias,
                               int n, int m, int k, bool addTo,
                               bool allowRouterSpecialization) {
    if (TryFastllmCudaHopperFp16Head(input, weight, output, bias, n, m, k, addTo)) return;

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
#ifndef USE_ROCM
    } else if (!addTo && bias == nullptr && n >= 1 && n <= 8 &&
               m == 2048 && k >= 128 && (k % 4) == 0 &&
               ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0 &&
               fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
               FastllmCudaRuntimeArch() == 75) {
        if (fastllm::sm75::LinearReady<FastllmSm75F16F16M2048WarpKernel<4>>()) {
            switch (n) {
                case 1: FastllmSm75F16F16M2048WarpKernel<1><<<k / 4, 128>>>(input, weight, output, k); return;
                case 2: FastllmSm75F16F16M2048WarpKernel<2><<<k / 4, 128>>>(input, weight, output, k); return;
                case 3: FastllmSm75F16F16M2048WarpKernel<3><<<k / 4, 128>>>(input, weight, output, k); return;
                case 4: FastllmSm75F16F16M2048WarpKernel<4><<<k / 4, 128>>>(input, weight, output, k); return;
                case 5: FastllmSm75F16F16M2048WarpKernel<5><<<k / 4, 128>>>(input, weight, output, k); return;
                case 6: FastllmSm75F16F16M2048WarpKernel<6><<<k / 4, 128>>>(input, weight, output, k); return;
                case 7: FastllmSm75F16F16M2048WarpKernel<7><<<k / 4, 128>>>(input, weight, output, k); return;
                case 8: FastllmSm75F16F16M2048WarpKernel<8><<<k / 4, 128>>>(input, weight, output, k); return;
            }
        }
        switch (n) {
            case 1: FastllmGemvFp16Fp16Kernel2MultiRow<256, 1, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 2: FastllmGemvFp16Fp16Kernel2MultiRow<256, 2, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 3: FastllmGemvFp16Fp16Kernel2MultiRow<256, 3, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 4: FastllmGemvFp16Fp16Kernel2MultiRow<256, 4, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 5: FastllmGemvFp16Fp16Kernel2MultiRow<256, 5, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 6: FastllmGemvFp16Fp16Kernel2MultiRow<256, 6, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 7: FastllmGemvFp16Fp16Kernel2MultiRow<256, 7, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
            case 8: FastllmGemvFp16Fp16Kernel2MultiRow<256, 8, false><<<k, 256>>>(input, weight, output, bias, m, k, addTo, nullptr, nullptr, false); break;
        }
#endif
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
        __half h_alpha = __float2half_rn(1.0f);
        __half h_beta = addTo ? __float2half_rn(1.0f)
                              : __float2half_rn(0.0f);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F;
        cudaDataType_t CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
        const cublasGemmAlgo_t algo = (FastllmCudaRuntimeArch() == 75)
            ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        status = cublasGemmEx(
            fastllmCublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
            k, n, m, &h_alpha, weight, AType, m, input, BType, m,
            &h_beta, output, CType, k, ComputeType, algo);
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
    fastllm::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<half>(weight, bias, k);

    half *cudaInput = (half *) FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *) FastllmCudaPrepareOutput(output);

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

    fastllm::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<half>(weight, bias, k * 2);

    half *cudaInput = (half *) FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *) FastllmCudaPrepareOutput(output);
    LaunchFastllmGemmFp16Fp16Swiglu(cudaInput, (half*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ============ BF16 input × FP16 weight -> BF16 output ============

// BF16 -> FP16 逐元素转换
__global__ void FastllmCudaBf16ToHalfKernelFP16(const __nv_bfloat16 *src, half *dst, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len)
        dst[idx] = __float2half_rn(__bfloat162float(src[idx]));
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
    fastllm::CudaLinearBias linearBias;
    auto *cudaBiasData = linearBias.Get<__nv_bfloat16>(weight, bias, k);

    __nv_bfloat16 *cudaInput = (__nv_bfloat16 *)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16 *)FastllmCudaPrepareOutput(output);
    half *weightPtr = (half *)weight.cudaData;

    if (n < 8) {
        LaunchFastllmGemmBf16Fp16(cudaInput, weightPtr, cudaOutput, cudaBiasData, n, m, k);
    } else {
        // 大 batch：将 BF16 input 转为 FP16，使用 cublas FP16 gemm，再将输出转为 BF16
        auto fastllmCublasHandle = getFastllmCublasHandle();
        half *cudaFp16Input = (half *)FastllmCudaMalloc(n * m * sizeof(half));
        if (cudaFp16Input == nullptr) {
            FastllmCudaSetThreadError();
            return false;
        }

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaBf16ToHalfKernelFP16 <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaFp16Input, len);

        cublasStatus_t status;
#ifdef CUDA_NO_TENSOR_CORE
        float *cudaFp32Output = (float *)FastllmCudaMalloc(n * k * sizeof(float));
        if (cudaFp32Output == nullptr) {
            FastllmCudaFree(cudaFp16Input);
            FastllmCudaSetThreadError();
            return false;
        }
        float h_alpha = 1.0f, h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, weightPtr, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp32Output, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
        half *cudaFp16Output = (half *)FastllmCudaMalloc(n * k * sizeof(half));
        if (cudaFp16Output == nullptr) {
            FastllmCudaFree(cudaFp16Input);
            FastllmCudaSetThreadError();
            return false;
        }
        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, weightPtr, AType,
                              m, cudaFp16Input, BType,
                              m, &h_beta,
                              cudaFp16Output, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (BFloat16MatMulFloat16).\n");
            throw("cublas error");
            exit(0);
        }

#ifdef CUDA_NO_TENSOR_CORE
        // FP32 output -> BF16 output
        len = n * k;
        threadPerBlock = std::min(256, len);
        FastllmCudaFloat2Bf16Kernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaFp32Output, cudaOutput, len);
        if (cudaBiasData) {
            FastllmCudaBiasKernel <<<n, 256>>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp32Output);
#else
        // FP16 output -> BF16 output
        len = n * k;
        threadPerBlock = std::min(256, len);
        FastllmCudaHalf2BF16Kernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaFp16Output, cudaOutput, len);
        if (cudaBiasData) {
            FastllmCudaBiasKernel <<<n, 256>>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp16Output);
#endif
        FastllmCudaFree(cudaFp16Input);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

#include "qwen4-hyper-mix.cuh"
