#include "devices/cuda/fastllm-nvfp4-prefill.h"
//
// BFloat16 Linear: 小规模时使用自定义 GEMV kernel，大规模时使用 cublas (仿照 fastllm-linear-fp16.cu)
//

#include "devices/cuda/fastllm-cuda-pdl.cuh"
#include "fastllm-cuda.cuh"
#ifndef USE_ROCM
#include "../sm75-weight-layout.cuh"
#endif
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/cuda/fastllm-cuda-decode-dense.h"
#include "fastllm-bf16-lt.cuh"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-cuda-launch.cuh"
#endif
#include <stdexcept>
#include "../fastllm-hybrid-prefill.cuh"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

#ifndef FASTLLM_HAS_BF16_MMA_SM120
const FastllmBf16MmaProjections *FastllmCudaGetBf16MmaProjections() { return nullptr; }
#endif

bool FastllmCudaBf16ProjectionGemm(const void *input, const void *weight, void *output,
                                   int rows, int width, int columns, int groups) {
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
    if (!input || !weight || !output || rows <= 0 || width <= 0 || columns <= 0 || groups <= 0) return false;
    auto handle = getFastllmCublasFp32ReductionHandle();
    if (!handle) return false;
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t status;
    if (groups == 1) {
        status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, rows, width,
            &alpha, weight, CUDA_R_16BF, width, input, CUDA_R_16BF, width, &beta,
            output, CUDA_R_16BF, columns, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        status = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, columns, rows, width,
            &alpha, weight, CUDA_R_16BF, width, int64_t(columns) * width,
            input, CUDA_R_16BF, width, int64_t(rows) * width, &beta,
            output, CUDA_R_16BF, columns, int64_t(rows) * columns, groups,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) return false;
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("BF16 projection GEMM failed (cuBLAS status " + std::to_string(status) + ")");
    return true;
#else
    return false;
#endif
}

bool FastllmCudaBf16HeuristicGemm(const void *input, const void *weight, void *output,
                                   int rows, int width, int columns) {
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
    if (fastllm_bf16_lt::Matmul(input, weight, output, rows, width, columns, CUDA_R_16BF, 0, true)) return true;
#endif
    return FastllmCudaBf16ProjectionGemm(input, weight, output, rows, width, columns, 1);
}

FastllmCudaLinearGraphScope::FastllmCudaLinearGraphScope(std::shared_ptr<void> &workspace) {
    if (!workspace) workspace = fastllm_bf16_lt::CreateSerialGraphWorkspace();
    auto &current = fastllm_bf16_lt::SerialGraphWorkspace();
    previous = std::move(current);
    current = std::static_pointer_cast<fastllm_bf16_lt::Workspace>(workspace);
    // Warmup can use eager Lt even if the graph lease pool is full. Capturing
    // a different GEMV/GEMM fallback would then change its reduction order.
    if (!current && FastllmCudaGraphIsCapturingFast()) FastllmCudaSetThreadError();
}

FastllmCudaLinearGraphScope::~FastllmCudaLinearGraphScope() {
    fastllm_bf16_lt::SerialGraphWorkspace() =
        std::static_pointer_cast<fastllm_bf16_lt::Workspace>(std::move(previous));
}

typedef union __align__(16) _union_bf16_4 {
    uint2 in;
    __nv_bfloat16 out[4];
    __nv_bfloat162 out2[2];
} union_bf16_4;

typedef union __align__(16) _union_bf16_8 {
    uint4 in;
    __nv_bfloat16 out[8];
    __nv_bfloat162 out2[4];
} union_bf16_8;

template <int THREAD_PER_BLOCK, int PART, bool GRID_BATCH = false, bool Pdl = false, class Output = __nv_bfloat16>
__global__ void FastllmGemvBf16Bf16Kernel2MultiRow(__nv_bfloat16 *A, __nv_bfloat16 *B, Output *C, __nv_bfloat16 *bias, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    // Large exact batches use grid.y for independent rows. Small batches
    // share each weight load across PART rows with the same per-row sums
    // and reduction tree as one-row decode.
    if constexpr (PART == 1 || GRID_BATCH) {
        const size_t gridRow = (size_t)blockIdx.y * PART;
        A += gridRow * m;
        C += gridRow * k;
    }
    union_bf16_8 regA;
    union_bf16_8 regB;

    int st = blockIdx.x;
    int p = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    const __nv_bfloat16 *baseB = B + p * m;
    uint4 weights[2];
    if constexpr (Pdl && PART == 7) {
        static_assert(!GRID_BATCH);
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int col = (tile * THREAD_PER_BLOCK + tid) * 8;
            if (m % 8 == 0 && col < m) weights[tile] = fastllm::cuda_pdl::ReadWeight(baseB + col);
        }
        fastllm::cuda_pdl::Wait();
    }
#ifndef USE_ROCM
    if constexpr (Pdl && PART == 1) fastllm::cuda_launch::DependencyStart();
#endif
    if (m % 8 == 0) {
#pragma unroll
        for (int i = tid * 8; i < m; i += THREAD_PER_BLOCK * 8) {
            if constexpr (Pdl && PART == 7) {
                const int tile = i / (THREAD_PER_BLOCK * 8);
                regB.in = tile < 2 ? weights[tile] : *reinterpret_cast<const uint4 *>(baseB + i);
            } else regB.in = *reinterpret_cast<const uint4 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint4 *>(A + x * m + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __bfloat162float(regA.out2[0].x) * __bfloat162float(regB.out2[0].x);
                if (i + 1 < m)
                    sum += __bfloat162float(regA.out2[0].y) * __bfloat162float(regB.out2[0].y);
                if (i + 2 < m)
                    sum += __bfloat162float(regA.out2[1].x) * __bfloat162float(regB.out2[1].x);
                if (i + 3 < m)
                    sum += __bfloat162float(regA.out2[1].y) * __bfloat162float(regB.out2[1].y);
                if (i + 4 < m)
                    sum += __bfloat162float(regA.out2[2].x) * __bfloat162float(regB.out2[2].x);
                if (i + 5 < m)
                    sum += __bfloat162float(regA.out2[2].y) * __bfloat162float(regB.out2[2].y);
                if (i + 6 < m)
                    sum += __bfloat162float(regA.out2[3].x) * __bfloat162float(regB.out2[3].x);
                if (i + 7 < m)
                    sum += __bfloat162float(regA.out2[3].y) * __bfloat162float(regB.out2[3].y);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += __bfloat162float(A[i + x * m]) * __bfloat162float(baseB[i]);
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Hopper/Blackwell single-row decode uses the warp tree reduction.
    constexpr bool warpReduce = true;
#else
    constexpr bool warpReduce = PART > 1;
#endif
    for (unsigned int s = THREAD_PER_BLOCK / 2; s >= (warpReduce ? 32 : 1); s >>= 1) {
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

    if constexpr (warpReduce) {
        // Complete the same compensated binary tree within warp zero. The
        // 128/64/32 stages above preserve both each lane's sum and correction;
        // shuffles replace only the remaining shared-memory exchanges.
        if (tid < 32) {
            #pragma unroll
            for (int x = 0; x < PART; ++x) {
                float value = sdata[x][tid], correction = diff[x];
                #pragma unroll
                for (int step = 16; step; step >>= 1) {
                    float peer = __shfl_down_sync(0xffffffffu, value, step);
                    if (tid < step) {
                        float other = peer - correction;
                        float sum = value + other;
                        correction = (sum - value) - other;
                        value = sum;
                    }
                }
                if (tid == 0) sdata[x][0] = value;
            }
        }
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = Output(sdata[x][0] + __bfloat162float(bias[p]));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = Output(sdata[x][0]);
        }
    }
    __syncthreads();
}

#ifndef USE_ROCM
void *FastllmCudaV41IndexHeadGemvKernel() {
    return (void *)FastllmGemvBf16Bf16Kernel2MultiRow<256, 6>;
}
#endif

// Selected during model initialization, outside CUDA graph capture.
template<class Output>
static FastllmBf16MmaProjections::Project GetPdlBf16Gemv() {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, FastllmGemvBf16Bf16Kernel2MultiRow<256, 1, false, true, Output>) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (attributes.ptxVersion >= 90 && attributes.binaryVersion >= 90)
        return [](const void *input, const void *weight, void *output, int rows, int width, int columns) {
            if (rows != 1 || width <= 256 || width > 4096 || width % 8 || columns < 1 ||
                ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(input)) & 15)) return false;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = columns;
            config.blockDim = 256;
            config.stream = cudaStreamPerThread;
            config.attrs = &attr;
            config.numAttrs = 1;
            auto status = cudaLaunchKernelEx(&config, FastllmGemvBf16Bf16Kernel2MultiRow<256, 1, false, true, Output>,
                (__nv_bfloat16 *)input, (__nv_bfloat16 *)weight, (Output *)output, (__nv_bfloat16 *)nullptr, width, columns);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            return true;
        };
#endif
    return nullptr;
}

FastllmBf16MmaProjections::Project FastllmCudaGetPdlBf16Gemv() {
    return GetPdlBf16Gemv<__nv_bfloat16>();
}

FastllmBf16MmaProjections::Project FastllmCudaGetPdlBf16FloatGemv() {
    return GetPdlBf16Gemv<float>();
}

// The scalar reference has 256 leaves. Each leaf sums two eight-product
// groups, then a compensated binary tree reduces the 256 partials to BF16.
__device__ __forceinline__ void FastllmBf16HeadAdd(float &value, float &correction, float peer) {
    const float add = peer - correction;
    const float next = value + add;
    correction = (next - value) - add;
    value = next;
}

// One 64-thread group per vocabulary row. A lane owns four reference leaves
// spaced 64 apart. Keep their partials in registers and share every weight
// load across the input rows. Only the 64-to-32 stage needs shared memory.
template <int FixedWidth, int batch, bool Tail = false, bool Pdl = false, bool Capped = false>
__device__ __forceinline__ void FastllmBf16ExactTile(const __nv_bfloat16 *__restrict__ input,
        const __nv_bfloat16 *__restrict__ weight, std::conditional_t<Capped, float, __nv_bfloat16> *__restrict__ output, int vocab,
        int runtimeWidth, int firstColumn, int live = batch, float cap = 0.f) {
    const int width = FixedWidth ? FixedWidth : runtimeWidth;
    const int lane = threadIdx.x % 64, group = threadIdx.x / 64;
    const int column = firstColumn + group;
    const __nv_bfloat16 *row = weight + size_t(column) * width;
#ifndef USE_ROCM
    if constexpr (Pdl && batch == 1) fastllm::cuda_launch::DependencyStart();
#endif
    uint4 firstWeight;
    if constexpr (Pdl && batch != 1) {
        if (lane * 8 < width) firstWeight = fastllm::cuda_pdl::ReadWeight(row + lane * 8);
        fastllm::cuda_pdl::Wait();
    }
    float sums[4][batch], corrections[4][batch] = {};
    #pragma unroll
    for (int leaf = 0; leaf < 4; ++leaf) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int offset = half * 2048 + (lane + 64 * leaf) * 8;
            if constexpr (FixedWidth != 4096)
                if (offset >= width) continue;
            union_bf16_8 w;
            if constexpr (Pdl && batch != 1) {
                w.in = (leaf == 0 && half == 0) ? firstWeight : *reinterpret_cast<const uint4 *>(row + offset);
            } else w.in = *reinterpret_cast<const uint4 *>(row + offset);
            float wfp32[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) wfp32[i] = __bfloat162float(w.out[i]);
            #pragma unroll
            for (int b = 0; b < batch; ++b) {
                union_bf16_8 x;
                x.in = *reinterpret_cast<const uint4 *>(input + (Tail ? min(b, live - 1) : b) * width + offset);
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial = fmaf(__bfloat162float(x.out[i]), wfp32[i], partial);
                if (half == 0) sums[leaf][b] = partial;
                else sums[leaf][b] += partial;
            }
        }
    }
    __shared__ float upper[2][batch][32];
    #pragma unroll
    for (int b = 0; b < batch; ++b) {
        FastllmBf16HeadAdd(sums[0][b], corrections[0][b], sums[2][b]);
        FastllmBf16HeadAdd(sums[1][b], corrections[1][b], sums[3][b]);
        FastllmBf16HeadAdd(sums[0][b], corrections[0][b], sums[1][b]);
        if (lane >= 32) upper[group][b][lane - 32] = sums[0][b];
    }
    __syncthreads();
    if (lane < 32) {
        #pragma unroll
        for (int b = 0; b < batch; ++b) {
            float value = sums[0][b], correction = corrections[0][b];
            FastllmBf16HeadAdd(value, correction, upper[group][b][lane]);
            #pragma unroll
            for (int step = 16; step; step >>= 1)
                FastllmBf16HeadAdd(value, correction, __shfl_down_sync(0xffffffffu, value, step));
            if (lane == 0 && (!Tail || b < live)) {
                const auto rounded = __float2bfloat16_rn(value);
                if constexpr (Capped) output[column] = cap * tanhf(__bfloat162float(rounded) / cap);
                else output[size_t(b) * vocab + column] = rounded;
            }
        }
    }
}

template <int FixedWidth, int batch, bool Tail = false, bool Early = false>
__global__ void FastllmBf16ExactProjection(const __nv_bfloat16 *input, const __nv_bfloat16 *weight,
        __nv_bfloat16 *output, int vocab, int width = FixedWidth, int live = batch) {
    FastllmBf16ExactTile<FixedWidth, batch, Tail, Early>(input + size_t(blockIdx.y) * batch * width, weight,
        output + size_t(blockIdx.y) * batch * vocab, vocab, width, blockIdx.x * 2, live);
}

// Packed weights can project separate Q, K and V activations in one grid.
// Each group retains its own row pitch, including when Q is wider than K/V.
struct FastllmBf16ProjectionInputs {
    const __nv_bfloat16 *x[3];
    int ends[3];
};

template <int Batch, int FixedWidth = 0>
__global__ void FastllmBf16GroupedProjection(FastllmBf16ProjectionInputs inputs,
        const __nv_bfloat16 *weight, __nv_bfloat16 *output, int rows, int width, int firstRow) {
    const int column = blockIdx.x * 2;
    const int group = (column >= inputs.ends[0]) + (column >= inputs.ends[1]);
    const int begin = group ? inputs.ends[group - 1] : 0;
    const int columns = inputs.ends[group] - begin;
    const int row = firstRow + blockIdx.y * Batch;
    FastllmBf16ExactTile<FixedWidth, Batch>(inputs.x[group] + size_t(row) * width, weight + size_t(begin) * width,
        output + size_t(begin) * rows + size_t(row) * columns, columns, width, column - begin);
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
// One-row QKV segments and the vocabulary head retain the BF16 GEMV reduction
// and its final BF16 rounding. Adjacent columns share one CTA.
template<bool Capped>
__global__ void FastllmBf16PdlProjection(FastllmBf16ProjectionInputs in, const __nv_bfloat16 *weight,
        std::conditional_t<Capped, float, __nv_bfloat16> *out, float cap) {
    const int column = blockIdx.x * 2;
    const int group = Capped ? 0 : (column >= in.ends[0]) + (column >= in.ends[1]);
    FastllmBf16ExactTile<2304, 1, false, true, Capped>(in.x[group], weight, out,
        in.ends[2], 2304, column, 1, cap);
}
#endif

bool FastllmCudaBf16PdlProjection(const void *q, const void *k, const void *v, const void *weights,
        void *out, int width, int qEnd, int kEnd, int columns, float cap) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
    if (width != 2304 || qEnd <= 0 || kEnd < qEnd || columns < kEnd ||
        ((qEnd | kEnd | columns) & 1) ||
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(weights)) & 15)) return false;
    const FastllmBf16ProjectionInputs in{{static_cast<const __nv_bfloat16 *>(q),
        static_cast<const __nv_bfloat16 *>(k), static_cast<const __nv_bfloat16 *>(v)}, {qEnd, kEnd, columns}};
    const auto *w = static_cast<const __nv_bfloat16 *>(weights);
    if (cap > 0.f)
        return fastllm::cuda_launch::Launch<FastllmBf16PdlProjection<true>>(
            columns / 2, 128, 0, cudaStreamPerThread, in, w, static_cast<float *>(out), cap);
    return fastllm::cuda_launch::Launch<FastllmBf16PdlProjection<false>>(
        columns / 2, 128, 0, cudaStreamPerThread, in, w, static_cast<__nv_bfloat16 *>(out), 0.f);
#else
    return false;
#endif
}

#include "devices/cuda/fastllm-bf16-warp-dot.cuh"

struct FastllmBf16ProjectionFork {
    cudaStream_t stream = nullptr;
    cudaEvent_t inputReady = nullptr, outputReady = nullptr;
    ~FastllmBf16ProjectionFork() {
        if (inputReady) cudaEventDestroy(inputReady);
        if (outputReady) cudaEventDestroy(outputReady);
        if (stream) cudaStreamDestroy(stream);
    }
};

bool FastllmCudaBf16ParallelProjection(const void *input, const void *weight, void *output,
        int rows, int width, int columns, std::shared_ptr<FastllmBf16ProjectionFork> &storage, const std::function<void()> &siblings) {
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
    using namespace fastllm_bf16_lt;
    int device;
    cudaStreamCaptureStatus capture;
    CheckCuda(cudaGetDevice(&device));
    CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    auto *state = GetState(device, capture != cudaStreamCaptureStatusNone, false);
    if (!state) return false;
    const Key key{rows, columns, width, Alignment(weight), Alignment(input), Alignment(output), CUDA_R_16BF, 0};
    auto it = state->plans.find(key);
    if (it == state->plans.end() || !it->second->valid) return false;
    auto &p = *it->second;
    cublasLtMatmulHeuristicResult_t checked{};
    if (!CheckBlas(cublasLtMatmulAlgoCheck(state->handle, p.op, p.a, p.b, p.c, p.c, &p.algo, &checked)) ||
        checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize != 0) return false;
    if (!storage) {
        if (capture != cudaStreamCaptureStatusNone) return false;
        auto fork = std::make_shared<FastllmBf16ProjectionFork>();
        CheckCuda(cudaStreamCreateWithFlags(&fork->stream, cudaStreamNonBlocking));
        CheckCuda(cudaEventCreateWithFlags(&fork->inputReady, cudaEventDisableTiming));
        CheckCuda(cudaEventCreateWithFlags(&fork->outputReady, cudaEventDisableTiming));
        storage = fork;
    }
    auto &fork = *storage;
    CheckCuda(cudaEventRecord(fork.inputReady, cudaStreamPerThread));
    CheckCuda(cudaStreamWaitEvent(fork.stream, fork.inputReady));
    bool ok = false;
    try {
        ok = Run(*state, p, p.algo, weight, input, output, nullptr, fork.stream);
        if (ok) siblings();
    } catch (...) {
        cudaEventRecord(fork.outputReady, fork.stream);
        cudaStreamWaitEvent(cudaStreamPerThread, fork.outputReady);
        throw;
    }
    CheckCuda(cudaEventRecord(fork.outputReady, fork.stream));
    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, fork.outputReady));
    return ok;
#else
    return false;
#endif
}

__device__ __forceinline__ float SmallKDot(const union_bf16_8 &a, const union_bf16_8 &b, int lane) {
    float value = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        value += __bfloat162float(a.out[i]) * __bfloat162float(b.out[i]);
    float correction = 0.0f;
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        float peer = __shfl_down_sync(0xffffffffu, value, step);
        if (lane < step) {
            float other = peer - correction;
            float sum = value + other;
            correction = (sum - value) - other;
            value = sum;
        }
    }
    return value;
}

// At K=256, one warp computes each dot with the original compensated
// reduction. Tiling output rows reuses its input vector without changing
// the per-lane products or BF16 rounding.
template <int RowsPerWarp = 1, bool Indexed = false>
__global__ void FastllmGemvBf16SmallK(const __nv_bfloat16 *input,
        const __nv_bfloat16 *weight, __nv_bfloat16 *output,
        const __nv_bfloat16 *bias, int outputs, const float *ids = nullptr) {
    if constexpr (Indexed) {
        const int row = __float2int_rz(*ids);
        input += (size_t)(row >= 0 && row < outputs ? row : 0) * 256;
    }
    FastllmBf16WarpDot256<RowsPerWarp>(input, weight, outputs, []{}, [&](int id, float value) {
        if (bias) value += __bfloat162float(bias[id]);
        output[id] = __float2bfloat16_rn(value);
    });
}

namespace {
constexpr int MarkovSlotBits = 8;
constexpr int MarkovSlots = 1 << MarkovSlotBits;
constexpr int MarkovTile = 256;

// One block owns each tile's tag and data. Launches use the same stream
// and lifetime as the proposal graph's IDs and BF16 output workspace.
struct MarkovCache {
    int device, vocab, tiles;
    const void *embedding, *projection;
    int *tags = nullptr;
    __nv_bfloat16 *values = nullptr;
    ~MarkovCache() {
        if (!tags) return;
        int previous;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        cudaFree(tags);
        cudaSetDevice(previous);
    }
};

__global__ void DraftMarkovCached(const __nv_bfloat16 *table, const __nv_bfloat16 *weight,
        const float *ids, __nv_bfloat16 *out, int vocab, int tiles,
        int *tags, __nv_bfloat16 *cached) {
    int token = __float2int_rz(*ids);
    if (token < 0 || token >= vocab) token = 0;
    const unsigned slot = (unsigned(token) * 2654435761u) >> (32 - MarkovSlotBits);
    const int tile = blockIdx.x, first = tile * MarkovTile;
    auto *entry = cached + size_t(slot) * vocab;
    __shared__ int hit;
    __shared__ __align__(16) __nv_bfloat16 sOut[MarkovTile];
    if (threadIdx.x == 0) {
        int &tag = tags[slot * tiles + tile];
        hit = tag == token + 1;
        tag = token + 1;
    }
    __syncthreads();
    const bool vecOut = first + MarkovTile <= vocab && !((uintptr_t(out + first) | uintptr_t(entry + first)) & 15);
    if (hit) {
        if (vecOut) {
            if (threadIdx.x < 32) {
                reinterpret_cast<uint4 *>(out + first)[threadIdx.x] =
                    reinterpret_cast<const uint4 *>(entry + first)[threadIdx.x];
            }
        } else {
            const int i = first + threadIdx.x;
            if (i < vocab) out[i] = entry[i];
        }
        return;
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    union_bf16_8 a;
    a.in = *reinterpret_cast<const uint4 *>(table + size_t(token) * 256 + lane * 8);
    // L2-cached weight loads (reused across sequential Markov draft steps) + coalesced SMEM->global uint4 stores.
    #pragma unroll
    for (int j = 0; j < MarkovTile; j += 32) {
        union_bf16_8 b[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = first + j + r * 8 + warp;
            if (i < vocab) {
                b[r].in = *reinterpret_cast<const uint4 *>(weight + size_t(i) * 256 + lane * 8);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int localIdx = j + r * 8 + warp;
            const int i = first + localIdx;
            if (i < vocab) {
                const float v = SmallKDot(a, b[r], lane);
                if (lane == 0) sOut[localIdx] = __float2bfloat16_rn(v);
            }
        }
    }
    __syncthreads();
    if (vecOut) {
        if (threadIdx.x < 32) {
            const uint4 v = reinterpret_cast<const uint4 *>(sOut)[threadIdx.x];
            reinterpret_cast<uint4 *>(out + first)[threadIdx.x] = v;
            reinterpret_cast<uint4 *>(entry + first)[threadIdx.x] = v;
        }
    } else {
        const int i = first + threadIdx.x;
        if (i < vocab) out[i] = entry[i] = sOut[threadIdx.x];
    }
}
} // namespace


extern "C" bool FastllmCudaTryBf16ColumnProjection(const fastllm::Data &input, const fastllm::Data &weight,
        uint16_t *firstColumn, int rowPitch) {
    using namespace fastllm;
    if (!firstColumn || !input.cudaData || !weight.cudaData || input.dataType != BFLOAT16 ||
        weight.dataType != BFLOAT16 || input.dataDevice != CUDA || weight.dataDevice != CUDA ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dims.size() != 3 || input.dims[0] != 1 ||
        weight.dims.size() != 2 || input.strides.size() != 3 || weight.strides.size() != 2 || input.dims[2] != weight.dims[1]) return false;
    const int rows = input.dims[1], width = input.dims[2], columns = weight.dims[0];
    if (rows <= 1 || width <= 0 || columns <= 0 || rowPitch < columns ||
        input.strides[1] != width || input.strides[2] != 1 ||
        weight.strides[0] != width || weight.strides[1] != 1) return false;
    const float alpha = 1.f, beta = 0.f;
    return cublasGemmStridedBatchedEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        columns, rows, width, &alpha, weight.cudaData, CUDA_R_16BF, width, int64_t(columns) * width,
        input.cudaData, CUDA_R_16BF, width, int64_t(rows) * width, &beta,
        firstColumn, CUDA_R_16BF, rowPitch, int64_t(rows) * rowPitch, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

std::shared_ptr<void> FastllmCudaCreateDraftMarkovCache(const fastllm::Data &table, const fastllm::Data &w) {
    int device;
    if (table.dataType != fastllm::BFLOAT16 || w.dataType != fastllm::BFLOAT16 ||
        !table.cudaData || !w.cudaData || table.dims != w.dims || w.dims.size() != 2 || w.dims[1] != 256 ||
        w.dims[0] <= 0 || w.dims[0] > 262144 ||
        (FastllmCudaRuntimeArch() != 120 && FastllmCudaRuntimeArch() != 90) ||
        cudaGetDevice(&device) != cudaSuccess || FastllmCudaGraphIsCapturingFast()) return {};
    auto c = std::make_shared<MarkovCache>();
    c->device = device;
    c->embedding = table.cudaData;
    c->projection = w.cudaData;
    c->vocab = w.dims[0];
    c->tiles = (c->vocab + MarkovTile - 1) / MarkovTile;
    size_t tagBytes = size_t(MarkovSlots) * c->tiles * sizeof(int);
    size_t bytes = tagBytes + size_t(MarkovSlots) * c->vocab * sizeof(__nv_bfloat16);
    if (cudaMalloc(&c->tags, bytes) != cudaSuccess ||
        cudaMemsetAsync(c->tags, 0, tagBytes, cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    c->values = reinterpret_cast<__nv_bfloat16 *>(reinterpret_cast<char *>(c->tags) + tagBytes);
    return c;
}
bool FastllmCudaDraftIndexedBf16Gemv(const fastllm::Data &ids, const fastllm::Data &table,
        const fastllm::Data &weight, fastllm::Data &output, void *cache) {
    using namespace fastllm;
    if (ids.dataType != FLOAT32 || ids.dims != std::vector<int>{1, 1} ||
        table.dataType != BFLOAT16 || weight.dataType != BFLOAT16 || output.dataType != BFLOAT16 ||
        table.dims.size() != 2 || table.dims[1] != 256 || table.dims != weight.dims ||
        table.strides != std::vector<uint64_t>{256, 1} || weight.strides != table.strides ||
        table.dims[0] < 1 || output.dims != std::vector<int>{1, 1, table.dims[0]} ||
        output.strides.size() != 3 || output.strides.back() != 1 ||
        ids.dataDevice != CUDA || table.dataDevice != CUDA || weight.dataDevice != CUDA || output.dataDevice != CUDA ||
        ids.dataDeviceIds.size() != 1 || ids.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        ids.dataDeviceIds != table.dataDeviceIds || ids.dataDeviceIds != weight.dataDeviceIds ||
        ids.dataDeviceIds != output.dataDeviceIds || !ids.cudaData || !table.cudaData || !weight.cudaData ||
        !output.cudaData || ((uintptr_t(table.cudaData) | uintptr_t(weight.cudaData)) & 15)) return false;

    const int rows = table.dims[0];
    auto *c = static_cast<MarkovCache *>(cache);
    if (c && c->vocab == rows && c->embedding == table.cudaData && c->projection == weight.cudaData &&
        c->device == table.dataDeviceIds.front()) {
        DraftMarkovCached<<<c->tiles, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(table.cudaData), static_cast<const __nv_bfloat16 *>(weight.cudaData),
            static_cast<const float *>(ids.cudaData), static_cast<__nv_bfloat16 *>(output.cudaData),
            rows, c->tiles, c->tags, c->values);
        return true;
    }
    const auto *embedding = static_cast<const __nv_bfloat16 *>(table.cudaData);
    const auto *weights = static_cast<const __nv_bfloat16 *>(weight.cudaData);
    auto *result = static_cast<__nv_bfloat16 *>(output.cudaData);
    const auto *tokens = static_cast<const float *>(ids.cudaData);
    const int arch = FastllmCudaRuntimeArch();
    if (rows >= 65536 && arch == 90) {
        FastllmGemvBf16SmallK<8, true><<<(rows - 1) / 32 + 1, 128>>>(embedding, weights, result, nullptr, rows, tokens);
    } else if (rows >= 65536 && arch / 10 == 10) {
        FastllmGemvBf16SmallK<4, true><<<(rows - 1) / 16 + 1, 128>>>(embedding, weights, result, nullptr, rows, tokens);
    } else {
        FastllmGemvBf16SmallK<1, true><<<(rows - 1) / 8 + 1, 256>>>(embedding, weights, result, nullptr, rows, tokens);
    }
    return true;
}

bool FastllmCudaIndexedBf16Gemv(const fastllm::Data &ids, const fastllm::Data &table,
        const fastllm::Data &weight, fastllm::Data &output) {
    return FastllmCudaDraftIndexedBf16Gemv(ids, table, weight, output, nullptr);
}

// FP16 input × BF16 weight -> FP16 output (用于 FastllmCudaHalfMatMulBFloat16)
template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFp16Bf16Kernel2MultiRow(half *A, __nv_bfloat16 *B, half *C, half *bias, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    union_half4 regA;
    union_bf16_4 regB;

    int st = blockIdx.x;
    int p = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    const __nv_bfloat16 *baseB = B + p * m;
    if (m % 4 == 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint2 *>(A + i + x * m);
                regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __low2float(regA.out2[0]) * __bfloat162float(regB.out2[0].x);
                if (i + 1 < m)
                    sum += __high2float(regA.out2[0]) * __bfloat162float(regB.out2[0].y);
                if (i + 2 < m)
                    sum += __low2float(regA.out2[1]) * __bfloat162float(regB.out2[1].x);
                if (i + 3 < m)
                    sum += __high2float(regA.out2[1]) * __bfloat162float(regB.out2[1].y);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += __half2float(A[i + x * m]) * __bfloat162float(baseB[i]);
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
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
                C[p + k * x] = __float2half_rn(sdata[x][0] + __half2float(__ldg(bias + p)));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = __float2half_rn(sdata[x][0]);
        }
    }
    __syncthreads();
}

template <int THREAD_PER_BLOCK, int PART>
__device__ __forceinline__ void FastllmGemvFp32Bf16Rows(float *A, const __nv_bfloat16 *B, float *C, float *bias, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    float4 regA;
    union_bf16_4 regB;

    int st = blockIdx.x;
    int p = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    const __nv_bfloat16 *baseB = B + p * m;
    if (m % 4 == 0) {
#pragma unroll
        for (int i = tid * 4; i + 3 < m; i += THREAD_PER_BLOCK * 4) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA = *reinterpret_cast<const float4 *>(A + i + x * m);
                regB.in = *reinterpret_cast<const uint2 *>(baseB + i);
                float sum = 0.0f;
                if (i < m)
                    sum += regA.x * __bfloat162float(regB.out2[0].x);
                if (i + 1 < m)
                    sum += regA.y * __bfloat162float(regB.out2[0].y);
                if (i + 2 < m)
                    sum += regA.z * __bfloat162float(regB.out2[1].x);
                if (i + 3 < m)
                    sum += regA.w * __bfloat162float(regB.out2[1].y);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += A[i + x * m] * __bfloat162float(baseB[i]);
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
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
        if (bias == nullptr) {
            for (int x = 0; x < PART; x++) C[p + k * x] = sdata[x][0];
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[p + k * x] = sdata[x][0] + __ldg(bias + p);
        }
    }
    __syncthreads();
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFp32Bf16Kernel2MultiRow(float *A, __nv_bfloat16 *B, float *C, float *bias, int m, int k) {
    // Exact speculative batches retain the ordinary one-row reduction tree.
    if constexpr (PART == 1) {
        A += (size_t)blockIdx.y * m;
        C += (size_t)blockIdx.y * k;
    }
    FastllmGemvFp32Bf16Rows<THREAD_PER_BLOCK, PART>(A, B, C, bias, m, k);
}

// By-value pointer chunks need no device registry or host route readback.
// They fit the 4 KiB kernel argument limit on older CUDA architectures and
// are owned by the graph node when captured. Only resident weights qualify.
struct FastllmBf16ExpertPointers {
    const __nv_bfloat16 *weights[256];
};

template <bool DOWN>
__global__ void FastllmMoeFp32Bf16IndexedKernel(
        float *input, float *output, const int32_t *indices,
        FastllmBf16ExpertPointers table, int first, int count,
        int topk, int m, int k) {
    const int task = blockIdx.y;
    const int expert = indices[task] - first;
    if (expert < 0 || expert >= count) return;
    const int row = DOWN ? task : task / topk;
    FastllmGemvFp32Bf16Rows<256, 1>(input + (size_t)row * m,
        table.weights[expert], output + (size_t)task * k, nullptr, m, k);
}

__device__ __forceinline__ float FastllmMoeFp32Bf16Dot4(
        const float *input, const __nv_bfloat16 *weight) {
    const float4 a = *reinterpret_cast<const float4 *>(input);
    union_bf16_4 b;
    b.in = *reinterpret_cast<const uint2 *>(weight);
    float sum = 0.0f;
    sum += a.x * __bfloat162float(b.out2[0].x);
    sum += a.y * __bfloat162float(b.out2[0].y);
    sum += a.z * __bfloat162float(b.out2[1].x);
    sum += a.w * __bfloat162float(b.out2[1].y);
    return sum;
}

template <int INTER>
__global__ void FastllmMoeFp32Bf16DownWarpKernel(
        const float *input, float *output, const int32_t *indices,
        FastllmBf16ExpertPointers table, int first, int count, int hidden) {
    const int task = blockIdx.y, expert = indices[task] - first;
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    if (expert < 0 || expert >= count || col >= hidden) return;
    const int lane = threadIdx.x % 32;
    input += (size_t)task * INTER;
    const __nv_bfloat16 *weight = table.weights[expert] + (size_t)col * INTER;
    float sum = FastllmMoeFp32Bf16Dot4(input + lane * 4, weight + lane * 4);
    float diff = 0.0f;
    // Only 32/64 lanes of the generic 256-thread reduction contain data.
    // Retain its compensated tree, including the upper 32 partial sums for
    // INTER=256, while assigning eight independent output columns per CTA.
    if constexpr (INTER == 256) {
        const float other = FastllmMoeFp32Bf16Dot4(
            input + (lane + 32) * 4, weight + (lane + 32) * 4);
        const float next = sum + other;
        diff = (next - sum) - other;
        sum = next;
    }
    for (int step = 16; step > 0; step >>= 1) {
        const float peer = __shfl_down_sync(0xffffffffu, sum, step);
        if (lane < step) {
            const float other = peer - diff;
            const float next = sum + other;
            diff = (next - sum) - other;
            sum = next;
        }
    }
    if (lane == 0) output[(size_t)task * hidden + col] = sum;
}

__global__ void FastllmMoeFp32Bf16ReduceKernel(
        const float *parts, const int32_t *indices, const float *scores,
        float *output, int hidden, int topk, int experts, bool singleRow) {
    __shared__ int order[16];
    const int row = blockIdx.y;
    indices += row * topk;
    scores += row * topk;
    if (threadIdx.x == 0) {
        for (int i = 0; i < topk; ++i) {
            int j = i;
            // The multi-row fallback visits experts in ascending id order;
            // single-row decode instead follows the router's top-k order.
            while (!singleRow && j > 0 && indices[order[j - 1]] > indices[i]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = i;
        }
    }
    __syncthreads();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0.0f;
    bool first = true;
    for (int j = 0; j < topk; ++j) {
        const int route = order[j];
        if (indices[route] < 0 || indices[route] >= experts) continue;
        const float value = parts[((size_t)row * topk + route) * hidden + col];
        sum = singleRow && first ? value * scores[route]
            : fmaf(value, scores[route], sum);
        first = false;
    }
    output[(size_t)row * hidden + col] = sum;
}

bool FastllmCudaFloat32MergeMOEBFloat16Indexed(
        const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, fastllm::Data &gate,
        fastllm::Data &middle, fastllm::Data &parts, fastllm::Data &output,
        fastllm::Data **weights, int weightsBatch) {
    using namespace fastllm;
    if (input.dataType != FLOAT32 || input.dims.size() != 2 ||
        input.dims[0] < 1 || input.dims[1] <= 0 ||
        index.dataType != INT32 || score.dataType != FLOAT32 ||
        index.dims.size() != 2 || index.dims[0] != input.dims[0] ||
        index.dims[1] < 1 || index.dims[1] > 16 || score.dims != index.dims ||
        weights == nullptr || weightsBatch < 4 || (weightsBatch & 1) ||
        weights[0] != nullptr || weights[1] != nullptr || weights[2] == nullptr ||
        weights[2]->dims.size() != 2 || weights[2]->dims[0] <= 0 ||
        (weights[2]->dims[0] & 1)) return false;
    const int device = FastllmCudaGetDevice();
    auto resident = [device](const Data &data) {
        return data.dataDevice == DataDevice::CUDA && data.cudaData != nullptr &&
            !data.multiDeviceData && !data.lockInCPU && !data.isDiskWeight &&
            (data.dataDeviceIds.empty() ||
             (data.dataDeviceIds.size() == 1 && data.dataDeviceIds[0] == device));
    };
    if (!resident(input) || !resident(index) || !resident(score)) return false;
    const int batch = input.dims[0], hidden = input.dims[1];
    const int topk = index.dims[1], inter = weights[2]->dims[0] / 2;
    // Each route occupies one grid.y entry. SwiGLU indexes its input with ints.
    if (batch > 65535 / topk || int64_t(batch) * topk * (2 * inter) > INT_MAX) return false;
    const int experts = weightsBatch / 2 - 1;
    std::vector<FastllmBf16ExpertPointers> gateTables((experts + 255) / 256);
    std::vector<FastllmBf16ExpertPointers> downTables(gateTables.size());
    for (int e = 0; e < experts; ++e) {
        const Data *g = weights[2 * (e + 1)], *d = weights[2 * (e + 1) + 1];
        if (g == nullptr || d == nullptr || g->dataType != BFLOAT16 ||
            d->dataType != BFLOAT16 || g->dims.size() != 2 || d->dims.size() != 2 ||
            g->dims[0] != 2 * inter || g->dims[1] != hidden ||
            d->dims[0] != hidden || d->dims[1] != inter || !resident(*g) || !resident(*d)) return false;
        gateTables[e / 256].weights[e % 256] = (const __nv_bfloat16 *)g->cudaData;
        downTables[e / 256].weights[e % 256] = (const __nv_bfloat16 *)d->cudaData;
    }
    auto prepare = [&](Data &data, int rows, int cols) {
        data.dataType = FLOAT32;
        data.UpdateUnitSize();
        data.Resize({rows, cols});
        data.ToDevice(DataDevice::CUDA, std::vector<int>{device}, false);
        data.Allocate(false);
    };
    prepare(gate, batch * topk, 2 * inter);
    prepare(middle, batch * topk, inter);
    prepare(parts, batch * topk, hidden);
    prepare(output, batch, hidden);
    for (int first = 0; first < experts; first += 256) {
        FastllmMoeFp32Bf16IndexedKernel<false><<<dim3(2 * inter, batch * topk), 256>>>(
            (float *)input.cudaData, (float *)gate.cudaData, (const int32_t *)index.cudaData,
            gateTables[first / 256], first, std::min(256, experts - first), topk, hidden, 2 * inter);
    }
    FastllmCudaSwiglu(gate, middle);
    for (int first = 0; first < experts; first += 256) {
        if (inter == 128) {
            FastllmMoeFp32Bf16DownWarpKernel<128><<<dim3((hidden + 7) / 8, batch * topk), 256>>>(
                (const float *)middle.cudaData, (float *)parts.cudaData, (const int32_t *)index.cudaData,
                downTables[first / 256], first, std::min(256, experts - first), hidden);
        } else if (inter == 256) {
            FastllmMoeFp32Bf16DownWarpKernel<256><<<dim3((hidden + 7) / 8, batch * topk), 256>>>(
                (const float *)middle.cudaData, (float *)parts.cudaData, (const int32_t *)index.cudaData,
                downTables[first / 256], first, std::min(256, experts - first), hidden);
        } else {
            FastllmMoeFp32Bf16IndexedKernel<true><<<dim3(hidden, batch * topk), 256>>>(
                (float *)middle.cudaData, (float *)parts.cudaData, (const int32_t *)index.cudaData,
                downTables[first / 256], first, std::min(256, experts - first), topk, inter, hidden);
        }
    }
    FastllmMoeFp32Bf16ReduceKernel<<<dim3((hidden + 255) / 256, batch), 256>>>(
        (const float *)parts.cudaData, (const int32_t *)index.cudaData,
        (const float *)score.cudaData, (float *)output.cudaData,
        hidden, topk, experts, batch == 1);
    return true;
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvFp32Fp32KernelForBf16(float *A, float *B, float *C, float *bias, int m, int k) {
    __shared__ float sdata[THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    int st = blockIdx.x * PART;
    int end = st + PART;
    for (int p = st; p < end; p++) {
        sdata[tid] = 0;
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
            sdata[tid] += A[i] * B[p * m + i];
        }
        __syncthreads();
        for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            C[p] = sdata[0] + bias[p];
        }
        __syncthreads();
    }
}

static void FastllmCudaBF16EnsureBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr || weight.extraCudaData.size() == 0) {
        cudaError_t state = cudaSuccess;
        float *cudaBiasData;
        state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t *)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData.push_back((void *)cudaBiasData);
    }
}

static void FastllmCudaBF16EnsureBiasBf16OnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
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
        checkCudaErrors("Error: CUDA error when moving bias (bf16) to device!", state);
        if (weight.extraCudaData.size() < 2)
            weight.extraCudaData.push_back((void *)cudaBiasData);
        else
            weight.extraCudaData[1] = (void *)cudaBiasData;
    }
}

// Half (FP16) bias for FP16×BF16 matmul output
static void FastllmCudaBF16EnsureBiasHalfOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr || (bias.dims.size() > 0 && weight.extraCudaHalfData.size() == 0)) {
        half *cudaBiasData;
        cudaError_t state = cudaSuccess;
        state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t *)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<<(k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias (half for FP16×BF16) to device!", state);
        weight.extraCudaHalfData.push_back((void *)cudaBiasData);
    }
}


// BF16 warp-row GEMV, multi-projection and fused HyperRead.

template <int ROWS>
__global__ __launch_bounds__(128)
void FastllmGemvFp32Bf16WarpRows(
        const float * __restrict__ input,
        const __nv_bfloat16 * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ bias,
        int m, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= k) return;
    const __nv_bfloat16 *wRow = weight + (size_t)row * m;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int col = lane * 8; col < m; col += 256) {
        const uint4 wRaw = *reinterpret_cast<const uint4 *>(wRow + col);
        const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw);
        const float2 wb0 = __bfloat1622float2(w2[0]);
        const float2 wb1 = __bfloat1622float2(w2[1]);
        const float2 wb2 = __bfloat1622float2(w2[2]);
        const float2 wb3 = __bfloat1622float2(w2[3]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float *xPtr = input + (size_t)r * m + col;
            const float4 x0 = *reinterpret_cast<const float4 *>(xPtr);
            const float4 x1 = *reinterpret_cast<const float4 *>(xPtr + 4);
            float s = acc[r];
            s = fmaf(x0.x, wb0.x, s); s = fmaf(x0.y, wb0.y, s);
            s = fmaf(x0.z, wb1.x, s); s = fmaf(x0.w, wb1.y, s);
            s = fmaf(x1.x, wb2.x, s); s = fmaf(x1.y, wb2.y, s);
            s = fmaf(x1.z, wb3.x, s); s = fmaf(x1.w, wb3.y, s);
            acc[r] = s;
        }
    }
    const float bVal = bias ? bias[row] : 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
        if (lane == 0) output[(size_t)r * k + row] = v + bVal;
    }
}

template <int ROWS, int FIXED_M = 0>
__global__ __launch_bounds__(128)
void FastllmGemvBf16Bf16WarpRowsGen(
        const __nv_bfloat16 * __restrict__ input,
        const __nv_bfloat16 * __restrict__ weight,
        __nv_bfloat16 * __restrict__ output,
        const __nv_bfloat16 * __restrict__ bias,
        int mArg, int k) {
    const int m = (FIXED_M > 0) ? FIXED_M : mArg;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (row0 >= k) return;
    const bool has1 = (row0 + 1 < k);
    const __nv_bfloat16 *wRow0 = weight + (size_t)row0 * m;
    const __nv_bfloat16 *wRow1 = has1 ? (wRow0 + m) : wRow0;

    float acc0[ROWS], acc1[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    if (has1) {
#pragma unroll 4
        for (int col = lane * 8; col < m; col += 256) {
            const uint4 wRaw0 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + col));
            const uint4 wRaw1 = __ldg(reinterpret_cast<const uint4 *>(wRow1 + col));
            const __nv_bfloat162 *w0_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw0);
            const __nv_bfloat162 *w1_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw1);
            const float2 a0 = __bfloat1622float2(w0_2[0]), a1 = __bfloat1622float2(w0_2[1]);
            const float2 a2 = __bfloat1622float2(w0_2[2]), a3 = __bfloat1622float2(w0_2[3]);
            const float2 b0 = __bfloat1622float2(w1_2[0]), b1 = __bfloat1622float2(w1_2[1]);
            const float2 b2 = __bfloat1622float2(w1_2[2]), b3 = __bfloat1622float2(w1_2[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(input + (size_t)r * m + col));
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xRaw);
                const float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                const float2 x2f = __bfloat1622float2(x2[2]), x3 = __bfloat1622float2(x2[3]);
                float s0 = acc0[r], s1 = acc1[r];
                s0 = fmaf(x0.x, a0.x, s0); s0 = fmaf(x0.y, a0.y, s0);
                s0 = fmaf(x1.x, a1.x, s0); s0 = fmaf(x1.y, a1.y, s0);
                s0 = fmaf(x2f.x, a2.x, s0); s0 = fmaf(x2f.y, a2.y, s0);
                s0 = fmaf(x3.x, a3.x, s0); s0 = fmaf(x3.y, a3.y, s0);
                s1 = fmaf(x0.x, b0.x, s1); s1 = fmaf(x0.y, b0.y, s1);
                s1 = fmaf(x1.x, b1.x, s1); s1 = fmaf(x1.y, b1.y, s1);
                s1 = fmaf(x2f.x, b2.x, s1); s1 = fmaf(x2f.y, b2.y, s1);
                s1 = fmaf(x3.x, b3.x, s1); s1 = fmaf(x3.y, b3.y, s1);
                acc0[r] = s0; acc1[r] = s1;
            }
        }
        const float bVal0 = bias ? __bfloat162float(bias[row0]) : 0.0f;
        const float bVal1 = bias ? __bfloat162float(bias[row0 + 1]) : 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, s);
                v1 += __shfl_xor_sync(0xffffffffu, v1, s);
            }
            if (lane == 0) {
                output[(size_t)r * k + row0] = __float2bfloat16_rn(v0 + bVal0);
                output[(size_t)r * k + row0 + 1] = __float2bfloat16_rn(v1 + bVal1);
            }
        }
    } else {
        for (int col = lane * 8; col < m; col += 256) {
            const uint4 wRaw0 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + col));
            const __nv_bfloat162 *w0_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw0);
            const float2 a0 = __bfloat1622float2(w0_2[0]), a1 = __bfloat1622float2(w0_2[1]);
            const float2 a2 = __bfloat1622float2(w0_2[2]), a3 = __bfloat1622float2(w0_2[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(input + (size_t)r * m + col));
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xRaw);
                const float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                const float2 x2f = __bfloat1622float2(x2[2]), x3 = __bfloat1622float2(x2[3]);
                float s0 = acc0[r];
                s0 = fmaf(x0.x, a0.x, s0); s0 = fmaf(x0.y, a0.y, s0);
                s0 = fmaf(x1.x, a1.x, s0); s0 = fmaf(x1.y, a1.y, s0);
                s0 = fmaf(x2f.x, a2.x, s0); s0 = fmaf(x2f.y, a2.y, s0);
                s0 = fmaf(x3.x, a3.x, s0); s0 = fmaf(x3.y, a3.y, s0);
                acc0[r] = s0;
            }
        }
        const float bVal0 = bias ? __bfloat162float(bias[row0]) : 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v0 = acc0[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, s);
            if (lane == 0) output[(size_t)r * k + row0] = __float2bfloat16_rn(v0 + bVal0);
        }
    }
}

struct FastllmBf16MultiLinearSpec {
    const __nv_bfloat16 *weights[4];
    __nv_bfloat16 *outputs[4];
    int offsets[4];
    int widths[4];
    int count;
    int total;
};

template <int ROWS, int FIXED_M = 0>
__global__ __launch_bounds__(128)
void FastllmBf16MultiLinearWarpKernel(
        const __nv_bfloat16 * __restrict__ input,
        FastllmBf16MultiLinearSpec spec,
        int mArg) {
    const int m = (FIXED_M > 0) ? FIXED_M : mArg;
    const int lane = threadIdx.x & 31;
    const int gRow0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (gRow0 >= spec.total) return;

    int slot0 = 0;
    while (slot0 + 1 < spec.count && gRow0 >= spec.offsets[slot0 + 1]) ++slot0;
    const int localRow0 = gRow0 - spec.offsets[slot0];
    const int width0 = spec.widths[slot0];
    const __nv_bfloat16 *wRow0 = spec.weights[slot0] + (size_t)localRow0 * m;
    __nv_bfloat16 *outBase0 = spec.outputs[slot0];

    const bool has1 = (gRow0 + 1 < spec.total);
    int slot1 = slot0;
    if (has1 && slot1 + 1 < spec.count && (gRow0 + 1) >= spec.offsets[slot1 + 1]) ++slot1;
    const int localRow1 = has1 ? ((gRow0 + 1) - spec.offsets[slot1]) : 0;
    const int width1 = has1 ? spec.widths[slot1] : width0;
    const __nv_bfloat16 *wRow1 = has1 ? (spec.weights[slot1] + (size_t)localRow1 * m) : wRow0;
    __nv_bfloat16 *outBase1 = has1 ? spec.outputs[slot1] : outBase0;

    float acc0[ROWS], acc1[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    if (has1) {
#pragma unroll 4
        for (int col = lane * 8; col < m; col += 256) {
            const uint4 wRaw0 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + col));
            const uint4 wRaw1 = __ldg(reinterpret_cast<const uint4 *>(wRow1 + col));
            const __nv_bfloat162 *w0_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw0);
            const __nv_bfloat162 *w1_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw1);
            const float2 a0 = __bfloat1622float2(w0_2[0]), a1 = __bfloat1622float2(w0_2[1]);
            const float2 a2 = __bfloat1622float2(w0_2[2]), a3 = __bfloat1622float2(w0_2[3]);
            const float2 b0 = __bfloat1622float2(w1_2[0]), b1 = __bfloat1622float2(w1_2[1]);
            const float2 b2 = __bfloat1622float2(w1_2[2]), b3 = __bfloat1622float2(w1_2[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(input + (size_t)r * m + col));
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xRaw);
                const float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                const float2 x2f = __bfloat1622float2(x2[2]), x3 = __bfloat1622float2(x2[3]);
                float s0 = acc0[r], s1 = acc1[r];
                s0 = fmaf(x0.x, a0.x, s0); s0 = fmaf(x0.y, a0.y, s0);
                s0 = fmaf(x1.x, a1.x, s0); s0 = fmaf(x1.y, a1.y, s0);
                s0 = fmaf(x2f.x, a2.x, s0); s0 = fmaf(x2f.y, a2.y, s0);
                s0 = fmaf(x3.x, a3.x, s0); s0 = fmaf(x3.y, a3.y, s0);
                s1 = fmaf(x0.x, b0.x, s1); s1 = fmaf(x0.y, b0.y, s1);
                s1 = fmaf(x1.x, b1.x, s1); s1 = fmaf(x1.y, b1.y, s1);
                s1 = fmaf(x2f.x, b2.x, s1); s1 = fmaf(x2f.y, b2.y, s1);
                s1 = fmaf(x3.x, b3.x, s1); s1 = fmaf(x3.y, b3.y, s1);
                acc0[r] = s0; acc1[r] = s1;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, s);
                v1 += __shfl_xor_sync(0xffffffffu, v1, s);
            }
            if (lane == 0) {
                outBase0[(size_t)r * width0 + localRow0] = __float2bfloat16_rn(v0);
                outBase1[(size_t)r * width1 + localRow1] = __float2bfloat16_rn(v1);
            }
        }
    } else {
        for (int col = lane * 8; col < m; col += 256) {
            const uint4 wRaw0 = __ldg(reinterpret_cast<const uint4 *>(wRow0 + col));
            const __nv_bfloat162 *w0_2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw0);
            const float2 a0 = __bfloat1622float2(w0_2[0]), a1 = __bfloat1622float2(w0_2[1]);
            const float2 a2 = __bfloat1622float2(w0_2[2]), a3 = __bfloat1622float2(w0_2[3]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xRaw = __ldg(reinterpret_cast<const uint4 *>(input + (size_t)r * m + col));
                const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&xRaw);
                const float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                const float2 x2f = __bfloat1622float2(x2[2]), x3 = __bfloat1622float2(x2[3]);
                float s0 = acc0[r];
                s0 = fmaf(x0.x, a0.x, s0); s0 = fmaf(x0.y, a0.y, s0);
                s0 = fmaf(x1.x, a1.x, s0); s0 = fmaf(x1.y, a1.y, s0);
                s0 = fmaf(x2f.x, a2.x, s0); s0 = fmaf(x2f.y, a2.y, s0);
                s0 = fmaf(x3.x, a3.x, s0); s0 = fmaf(x3.y, a3.y, s0);
                acc0[r] = s0;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v0 = acc0[r];
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, s);
            if (lane == 0) outBase0[(size_t)r * width0 + localRow0] = __float2bfloat16_rn(v0);
        }
    }
}

bool FastllmCudaBf16MultiLinear(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count) {
    if (!weights || !outputs || count < 2 || count > 4 ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::BFLOAT16 ||
        !input.cudaData || input.multiDeviceData || input.dims.empty()) {
        return false;
    }
    const int m = input.dims.back();
    if (m <= 0 || (m & 7) != 0) return false;
    const uint64_t totalElems = input.Count(0);
    const uint64_t rows64 = totalElems / m;
    if (rows64 < 1 || rows64 > 8 || rows64 * m != totalElems) return false;
    const int rows = (int)rows64;
    if ((reinterpret_cast<uintptr_t>(input.cudaData) & 15) != 0) return false;

    const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    FastllmBf16MultiLinearSpec spec{};
    spec.count = count;
    spec.total = 0;
    for (int i = 0; i < count; ++i) {
        const fastllm::Data *w = weights[i];
        fastllm::Data *o = outputs[i];
        if (!w || !o ||
            w->dataDevice != fastllm::DataDevice::CUDA || w->dataType != fastllm::DataType::BFLOAT16 ||
            !w->cudaData || w->multiDeviceData || w->dims.size() != 2 ||
            w->dims[0] <= 0 || w->dims[1] != m ||
            (reinterpret_cast<uintptr_t>(w->cudaData) & 15) != 0 ||
            o->dataDevice != fastllm::DataDevice::CUDA || o->dataType != fastllm::DataType::BFLOAT16 ||
            !o->cudaData || o->multiDeviceData) {
            return false;
        }
        if ((!w->dataDeviceIds.empty() && w->dataDeviceIds[0] != dev) ||
            (!o->dataDeviceIds.empty() && o->dataDeviceIds[0] != dev)) {
            return false;
        }
        spec.weights[i] = static_cast<const __nv_bfloat16 *>(w->cudaData);
        spec.outputs[i] = static_cast<__nv_bfloat16 *>(o->cudaData);
        spec.offsets[i] = spec.total;
        spec.widths[i] = w->dims[0];
        spec.total += w->dims[0];
    }
    const int grid = (spec.total + 7) / 8;
    const auto *xPtr = static_cast<const __nv_bfloat16 *>(input.cudaData);
    auto launchMl = [&](auto rTag) {
        constexpr int R = decltype(rTag)::value;
        if (m == 2048) {
            FastllmBf16MultiLinearWarpKernel<R, 2048><<<grid, 128, 0, cudaStreamPerThread>>>(xPtr, spec, 2048);
        } else {
            FastllmBf16MultiLinearWarpKernel<R, 0><<<grid, 128, 0, cudaStreamPerThread>>>(xPtr, spec, m);
        }
    };
    switch (rows) {
        case 1: launchMl(std::integral_constant<int, 1>{}); break;
        case 2: launchMl(std::integral_constant<int, 2>{}); break;
        case 3: launchMl(std::integral_constant<int, 3>{}); break;
        case 4: launchMl(std::integral_constant<int, 4>{}); break;
        case 5: launchMl(std::integral_constant<int, 5>{}); break;
        case 6: launchMl(std::integral_constant<int, 6>{}); break;
        case 7: launchMl(std::integral_constant<int, 7>{}); break;
        case 8: launchMl(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <bool HasBlock, bool WriteBf16>
__global__ __launch_bounds__(512)
void FastllmQwen4HcNormBf16Kernel(
        const float * __restrict__ input,
        const void * __restrict__ block, int blockType,
        const float * __restrict__ prevInj,
        const float * __restrict__ normWeight,
        float * __restrict__ residual,
        float * __restrict__ normalized,
        __nv_bfloat16 * __restrict__ normalizedBf16,
        int rows, float eps) {
    // groups == 4, groupWidth == 2048, 512 threads => 1 float4 (4 channels) per thread!
    const int item = blockIdx.x;
    if (item >= rows * 4) return;
    const int row = item >> 2;
    const int group = item & 3;
    const int tid = threadIdx.x; // 0..511 -> channels [tid*4 .. tid*4+3]
    const size_t groupOff = ((size_t)row * 4 + group) * 2048 + tid * 4;
    float4 val = *reinterpret_cast<const float4 *>(input + groupOff);
    if constexpr (HasBlock) {
        const float scale = prevInj[(size_t)row * 4 + group];
        const size_t blkOff = (size_t)row * 2048 + tid * 4;
        float4 bv;
        if (blockType == (int)fastllm::DataType::BFLOAT16) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const __nv_bfloat16 *>(block) + blkOff);
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
            bv = make_float4(b0.x, b0.y, b1.x, b1.y);
        } else if (blockType == (int)fastllm::DataType::FLOAT32) {
            bv = *reinterpret_cast<const float4 *>(static_cast<const float *>(block) + blkOff);
        } else {
            const uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const half *>(block) + blkOff);
            const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            bv = make_float4(b0.x, b0.y, b1.x, b1.y);
        }
        val.x = fmaf(bv.x, scale, val.x);
        val.y = fmaf(bv.y, scale, val.y);
        val.z = fmaf(bv.z, scale, val.z);
        val.w = fmaf(bv.w, scale, val.w);
        *reinterpret_cast<float4 *>(residual + groupOff) = val;
    }
    float sq = val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    __shared__ float warpSums[16];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) warpSums[warp] = sq;
    __syncthreads();
    __shared__ float sInvRms;
    if (warp == 0) {
        float t = (lane < 16) ? warpSums[lane] : 0.0f;
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) t += __shfl_xor_sync(0xffffffffu, t, s);
        if (lane == 0) sInvRms = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sInvRms;
    const float4 nw = *reinterpret_cast<const float4 *>(normWeight + (size_t)group * 2048 + tid * 4);
    const float4 out = make_float4(val.x * inv * nw.x, val.y * inv * nw.y, val.z * inv * nw.z, val.w * inv * nw.w);
    *reinterpret_cast<float4 *>(normalized + groupOff) = out;
    if constexpr (WriteBf16) {
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(out.x, out.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(out.z, out.w);
        *reinterpret_cast<uint2 *>(normalizedBf16 + groupOff) = make_uint2(
            *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
    }
}

// Split-K=8 x 4-row-per-CTA HC Project (520 CTAs on 110 SMs, 4x less normalized L2 traffic,
// 4 independent uint4 weight loads in flight per thread, deterministic K-chunk finalize).
template <int ROWS>
__global__ __launch_bounds__(128)
void FastllmQwen4HcProjectSplitK8Kernel(
        const float * __restrict__ normalized,
        const __nv_bfloat16 * __restrict__ downWeight,
        const __nv_bfloat16 * __restrict__ injectWeight,
        float * __restrict__ partial,
        int totalRows) {
    // grid = (totalRows / 4, 8), block = 128 threads (4 warps).
    // Each CTA handles 4 contiguous weight rows over 1024 contiguous K columns (128 * 8 = 1024).
    const int rowBase = blockIdx.x * 4;
    const int kChunk = blockIdx.y; // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int col = kChunk * 1024 + tid * 8;
    const bool isInject = (rowBase >= 256);
    const __nv_bfloat16 *wBase = isInject
        ? (injectWeight + (size_t)(rowBase - 256) * 8192 + col)
        : (downWeight + (size_t)rowBase * 8192 + col);

    const uint4 wr0 = __ldg(reinterpret_cast<const uint4 *>(wBase));
    const uint4 wr1 = __ldg(reinterpret_cast<const uint4 *>(wBase + 8192));
    const uint4 wr2 = __ldg(reinterpret_cast<const uint4 *>(wBase + 16384));
    const uint4 wr3 = __ldg(reinterpret_cast<const uint4 *>(wBase + 24576));

    const __nv_bfloat162 *w0_2 = reinterpret_cast<const __nv_bfloat162 *>(&wr0);
    const __nv_bfloat162 *w1_2 = reinterpret_cast<const __nv_bfloat162 *>(&wr1);
    const __nv_bfloat162 *w2_2 = reinterpret_cast<const __nv_bfloat162 *>(&wr2);
    const __nv_bfloat162 *w3_2 = reinterpret_cast<const __nv_bfloat162 *>(&wr3);

    const float2 a0 = __bfloat1622float2(w0_2[0]), a1 = __bfloat1622float2(w0_2[1]);
    const float2 a2 = __bfloat1622float2(w0_2[2]), a3 = __bfloat1622float2(w0_2[3]);
    const float2 b0 = __bfloat1622float2(w1_2[0]), b1 = __bfloat1622float2(w1_2[1]);
    const float2 b2 = __bfloat1622float2(w1_2[2]), b3 = __bfloat1622float2(w1_2[3]);
    const float2 c0 = __bfloat1622float2(w2_2[0]), c1 = __bfloat1622float2(w2_2[1]);
    const float2 c2 = __bfloat1622float2(w2_2[2]), c3 = __bfloat1622float2(w2_2[3]);
    const float2 d0 = __bfloat1622float2(w3_2[0]), d1 = __bfloat1622float2(w3_2[1]);
    const float2 d2 = __bfloat1622float2(w3_2[2]), d3 = __bfloat1622float2(w3_2[3]);

    __shared__ float sWarp[4][ROWS][4]; // [subRow 0..3][r][warp 0..3]
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float *xPtr = normalized + (size_t)r * 8192 + col;
        const float4 x0 = __ldg(reinterpret_cast<const float4 *>(xPtr));
        const float4 x1 = __ldg(reinterpret_cast<const float4 *>(xPtr + 4));
        float v0 = x0.x * a0.x + x0.y * a0.y + x0.z * a1.x + x0.w * a1.y
                 + x1.x * a2.x + x1.y * a2.y + x1.z * a3.x + x1.w * a3.y;
        float v1 = x0.x * b0.x + x0.y * b0.y + x0.z * b1.x + x0.w * b1.y
                 + x1.x * b2.x + x1.y * b2.y + x1.z * b3.x + x1.w * b3.y;
        float v2 = x0.x * c0.x + x0.y * c0.y + x0.z * c1.x + x0.w * c1.y
                 + x1.x * c2.x + x1.y * c2.y + x1.z * c3.x + x1.w * c3.y;
        float v3 = x0.x * d0.x + x0.y * d0.y + x0.z * d1.x + x0.w * d1.y
                 + x1.x * d2.x + x1.y * d2.y + x1.z * d3.x + x1.w * d3.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, s);
            v1 += __shfl_xor_sync(0xffffffffu, v1, s);
            v2 += __shfl_xor_sync(0xffffffffu, v2, s);
            v3 += __shfl_xor_sync(0xffffffffu, v3, s);
        }
        if (lane == 0) {
            sWarp[0][r][warp] = v0;
            sWarp[1][r][warp] = v1;
            sWarp[2][r][warp] = v2;
            sWarp[3][r][warp] = v3;
        }
    }
    __syncthreads();
    if (tid < 4 * ROWS) {
        const int sr = tid / ROWS;
        const int r = tid % ROWS;
        const float sum = sWarp[sr][r][0] + sWarp[sr][r][1] + sWarp[sr][r][2] + sWarp[sr][r][3];
        partial[((size_t)(rowBase + sr) * ROWS + r) * 8 + kChunk] = sum;
    }
}

template <int ROWS>
__global__ __launch_bounds__(256)
void FastllmQwen4HcProjectFinalizeKernel(
        const float * __restrict__ partial,
        float * __restrict__ lowRank,
        float * __restrict__ injection,
        int totalRows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalRows * ROWS) return;
    const int rowIdx = idx / ROWS;
    const int r = idx % ROWS;
    const float *p = partial + (size_t)idx * 8;
    const float4 p0 = *reinterpret_cast<const float4 *>(p);
    const float4 p1 = *reinterpret_cast<const float4 *>(p + 4);
    const float sum = (p0.x + p0.y) + (p0.z + p0.w) + (p1.x + p1.y) + (p1.z + p1.w);
    const float scaled = sum * 0.25f;
    const float sig = 1.0f / (1.0f + expf(-scaled));
    if (rowIdx >= 256) {
        injection[(size_t)r * 4 + (rowIdx - 256)] = sig * 2.0f;
    } else {
        lowRank[(size_t)r * 256 + rowIdx] = scaled * sig;
    }
}

// Parallel-lane, zero-smem HC UpMix (512 CTAs x 128 threads, lanes 0..ROWS-1
// run expf + normalized load + accumulation in parallel with ~32 registers).
template <int ROWS, typename OutT>
__global__ __launch_bounds__(128)
void FastllmQwen4HcUpMixBf16DecodeKernel(
        const float * __restrict__ normalized,
        const float * __restrict__ lowRank,
        const __nv_bfloat16 * __restrict__ upWeight,
        OutT * __restrict__ mixed) {
    // 4 warps = 4 channels per block -> grid = 2048 / 4 = 512 blocks.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + warp;
    if (d >= 2048) return;

    float myMixAcc = 0.0f;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const size_t wOff = ((size_t)(g * 2048 + d) * 256) + lane * 8;
        const uint4 wRaw = __ldg(reinterpret_cast<const uint4 *>(upWeight + wOff));
        const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&wRaw);
        const float2 wb0 = __bfloat1622float2(w2[0]);
        const float2 wb1 = __bfloat1622float2(w2[1]);
        const float2 wb2 = __bfloat1622float2(w2[2]);
        const float2 wb3 = __bfloat1622float2(w2[3]);

        float myDot = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float *lrPtr = lowRank + (size_t)r * 256 + lane * 8;
            const float4 l0 = __ldg(reinterpret_cast<const float4 *>(lrPtr));
            const float4 l1 = __ldg(reinterpret_cast<const float4 *>(lrPtr + 4));
            float dot = l0.x * wb0.x + l0.y * wb0.y + l0.z * wb1.x + l0.w * wb1.y
                      + l1.x * wb2.x + l1.y * wb2.y + l1.z * wb3.x + l1.w * wb3.y;
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
            if (lane == r) myDot = dot;
        }
        if (lane < ROWS) {
            const float gate = 1.0f / (1.0f + expf(-myDot));
            const float nv = __ldg(normalized + (size_t)lane * 8192 + (size_t)g * 2048 + d);
            myMixAcc = (g == 0) ? __fmul_rn(nv, gate) : __fmaf_rn(nv, gate, myMixAcc);
        }
    }
    if (lane < ROWS) {
        const float val = myMixAcc * 0.25f;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            mixed[(size_t)lane * 2048 + d] = __float2bfloat16_rn(val);
        } else {
            mixed[(size_t)lane * 2048 + d] = val;
        }
    }
}

__global__ __launch_bounds__(256)
void FastllmQwen4HcPreparePrefillBf16Kernel(
        const float * __restrict__ lowRankFp32,
        __nv_bfloat16 * __restrict__ lowRankBf16,
        float * __restrict__ injection,
        int rows) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t lrTotal = (size_t)rows * 256;
    if (idx < lrTotal) {
        const float s = lowRankFp32[idx] * 0.25f;
        lowRankBf16[idx] = __float2bfloat16_rn(s / (1.0f + expf(-s)));
    }
    if (injection && idx < (size_t)rows * 4) {
        const float s = injection[idx] * 0.25f;
        injection[idx] = 2.0f / (1.0f + expf(-s));
    }
}

template <typename OutT>
__global__ __launch_bounds__(256)
void FastllmQwen4HcMix4PrefillBf16Kernel(
        const float * __restrict__ normalized,
        const __nv_bfloat16 * __restrict__ mixLogitsBf16,
        OutT * __restrict__ output,
        int rows) {
    // 1 thread = 4 contiguous output channels (512 vec4s per row).
    const size_t vecIdx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t totalVecs = (size_t)rows * 512;
    if (vecIdx >= totalVecs) return;
    const size_t row = vecIdx >> 9;
    const size_t d4 = vecIdx & 511;
    const size_t d = d4 << 2;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const size_t off = (row * 4 + g) * 2048 + d;
        const float4 nv = *reinterpret_cast<const float4 *>(normalized + off);
        const uint2 mRaw = *reinterpret_cast<const uint2 *>(mixLogitsBf16 + off);
        const float2 m0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&mRaw.x));
        const float2 m1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&mRaw.y));
        const float g0 = 1.0f / (1.0f + expf(-m0.x));
        const float g1 = 1.0f / (1.0f + expf(-m0.y));
        const float g2 = 1.0f / (1.0f + expf(-m1.x));
        const float g3 = 1.0f / (1.0f + expf(-m1.y));
        if (g == 0) {
            acc.x = __fmul_rn(nv.x, g0); acc.y = __fmul_rn(nv.y, g1);
            acc.z = __fmul_rn(nv.z, g2); acc.w = __fmul_rn(nv.w, g3);
        } else {
            acc.x = __fmaf_rn(nv.x, g0, acc.x); acc.y = __fmaf_rn(nv.y, g1, acc.y);
            acc.z = __fmaf_rn(nv.z, g2, acc.z); acc.w = __fmaf_rn(nv.w, g3, acc.w);
        }
    }
    acc.x *= 0.25f; acc.y *= 0.25f; acc.z *= 0.25f; acc.w *= 0.25f;
    const size_t outOff = row * 2048 + d;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
        *reinterpret_cast<uint2 *>(output + outOff) = make_uint2(
            *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
    } else {
        *reinterpret_cast<float4 *>(output + outOff) = acc;
    }
}

bool FastllmCudaQwen4HyperReadBf16(
        const fastllm::Data &input, const fastllm::Data *block,
        const fastllm::Data *previousInjection, const fastllm::Data &norm,
        const fastllm::Data &down, const fastllm::Data &up,
        const fastllm::Data *inject, fastllm::Data *residual,
        fastllm::Data &mixed, fastllm::Data *injection, int groups, float eps) {
    using namespace fastllm;
    if (groups != 4 || input.dataDevice != CUDA || input.dataType != FLOAT32 ||
        !input.cudaData || input.multiDeviceData || input.dims.empty() ||
        input.dims.back() != 8192 ||
        norm.dataDevice != CUDA || norm.dataType != FLOAT32 || !norm.cudaData || norm.Count(0) != 8192 ||
        down.dataDevice != CUDA || down.dataType != BFLOAT16 || !down.cudaData ||
        down.dims != std::vector<int>({256, 8192}) ||
        up.dataDevice != CUDA || up.dataType != BFLOAT16 || !up.cudaData ||
        up.dims != std::vector<int>({8192, 256}) ||
        bool(inject) != bool(injection) ||
        bool(block) != bool(previousInjection) || bool(block) != bool(residual) ||
        (mixed.dataType != BFLOAT16 && mixed.dataType != FLOAT32) || !mixed.cudaData) {
        return false;
    }
    if (inject && (inject->dataDevice != CUDA || inject->dataType != BFLOAT16 ||
                   !inject->cudaData || inject->dims != std::vector<int>({4, 8192}) ||
                   !injection->cudaData || injection->dataType != FLOAT32)) {
        return false;
    }
    const uint64_t rows64 = input.Count(0) / 8192;
    if (rows64 == 0 || rows64 > INT_MAX || rows64 * 8192 != input.Count(0)) return false;
    const int rows = (int)rows64;
    if (block) {
        if (block->dataDevice != CUDA || !block->cudaData || block->Count(0) != rows64 * 2048 ||
            (block->dataType != BFLOAT16 && block->dataType != FLOAT32 && block->dataType != FLOAT16) ||
            previousInjection->dataDevice != CUDA || previousInjection->dataType != FLOAT32 ||
            !previousInjection->cudaData || previousInjection->Count(0) != rows64 * 4 ||
            !residual->cudaData || residual->dataType != FLOAT32) {
            return false;
        }
    }
    if (((uintptr_t(input.cudaData) | uintptr_t(norm.cudaData) |
          uintptr_t(down.cudaData) | uintptr_t(up.cudaData) |
          (inject ? uintptr_t(inject->cudaData) : 0u) |
          (residual ? uintptr_t(residual->cudaData) : 0u)) & 15u) != 0u) {
        return false;
    }
    if (block && ((uintptr_t(block->cudaData) & (block->dataType == FLOAT32 ? 15u : 7u)) != 0u)) {
        return false;
    }

    const int dev = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    const auto *inPtr = static_cast<const float *>(input.cudaData);
    const void *blkPtr = block ? block->cudaData : nullptr;
    const int blkType = block ? (int)block->dataType : (int)BFLOAT16;
    const auto *prevInjPtr = previousInjection ? static_cast<const float *>(previousInjection->cudaData) : nullptr;
    const auto *normW = static_cast<const float *>(norm.cudaData);
    auto *resPtr = residual ? static_cast<float *>(residual->cudaData) : nullptr;
    const auto *downPtr = static_cast<const __nv_bfloat16 *>(down.cudaData);
    const auto *upPtr = static_cast<const __nv_bfloat16 *>(up.cudaData);
    const auto *injWPtr = inject ? static_cast<const __nv_bfloat16 *>(inject->cudaData) : nullptr;
    auto *injOutPtr = injection ? static_cast<float *>(injection->cudaData) : nullptr;

    auto allocTmp = [dev](Data &d, DataType dt, const std::vector<int> &dims) {
        d.dataType = dt; d.UpdateUnitSize(); d.Resize(dims);
        d.ToDevice(CUDA, std::vector<int>{dev}, false);
        d.Allocate(false);
    };

    if (rows <= 8) {
        const int projRows = 256 + (inject ? 4 : 0);
        Data normalized, lowRank, projPartial;
        allocTmp(normalized, FLOAT32, {rows, 8192});
        allocTmp(lowRank, FLOAT32, {rows, 256});
        allocTmp(projPartial, FLOAT32, {projRows, rows, 8});
        auto *normPtr = static_cast<float *>(normalized.cudaData);
        auto *lrPtr = static_cast<float *>(lowRank.cudaData);
        auto *partPtr = static_cast<float *>(projPartial.cudaData);
        if (block) {
            FastllmQwen4HcNormBf16Kernel<true, false><<<rows * 4, 512, 0, cudaStreamPerThread>>>(
                inPtr, blkPtr, blkType, prevInjPtr, normW, resPtr, normPtr, nullptr, rows, eps);
        } else {
            FastllmQwen4HcNormBf16Kernel<false, false><<<rows * 4, 512, 0, cudaStreamPerThread>>>(
                inPtr, nullptr, blkType, nullptr, normW, nullptr, normPtr, nullptr, rows, eps);
        }
        auto runDecode = [&](auto rTag) {
            constexpr int R = decltype(rTag)::value;
            FastllmQwen4HcProjectSplitK8Kernel<R><<<dim3(projRows / 4, 8), 128, 0, cudaStreamPerThread>>>(
                normPtr, downPtr, injWPtr, partPtr, projRows);
            FastllmQwen4HcProjectFinalizeKernel<R><<<(projRows * R + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                partPtr, lrPtr, injOutPtr, projRows);
            if (mixed.dataType == BFLOAT16) {
                FastllmQwen4HcUpMixBf16DecodeKernel<R, __nv_bfloat16><<<512, 128, 0, cudaStreamPerThread>>>(
                    normPtr, lrPtr, upPtr, static_cast<__nv_bfloat16 *>(mixed.cudaData));
            } else {
                FastllmQwen4HcUpMixBf16DecodeKernel<R, float><<<512, 128, 0, cudaStreamPerThread>>>(
                    normPtr, lrPtr, upPtr, static_cast<float *>(mixed.cudaData));
            }
        };
        switch (rows) {
            case 1: runDecode(std::integral_constant<int, 1>{}); break;
            case 2: runDecode(std::integral_constant<int, 2>{}); break;
            case 3: runDecode(std::integral_constant<int, 3>{}); break;
            case 4: runDecode(std::integral_constant<int, 4>{}); break;
            case 5: runDecode(std::integral_constant<int, 5>{}); break;
            case 6: runDecode(std::integral_constant<int, 6>{}); break;
            case 7: runDecode(std::integral_constant<int, 7>{}); break;
            case 8: runDecode(std::integral_constant<int, 8>{}); break;
            default: return false;
        }
        if (cudaGetLastError() != cudaSuccess)
            throw std::runtime_error("Qwen4 BF16 HyperRead kernel launch failed.");
        return true;
    }

    // The tiled prefill uses native BF16 cuBLAS GEMMs.
    if (FastllmCudaRuntimeArch() < 80) return false;
    if ((uintptr_t(mixed.cudaData) & (mixed.dataType == FLOAT32 ? 15u : 7u)) != 0u) return false;
    constexpr int TILE = 512;
    const int tMax = std::min(rows, TILE);
    Data tileNorm, tileNormBf16, tileLrFp32, tileLrBf16, tileMixBf16;
    allocTmp(tileNorm, FLOAT32, {tMax, 8192});
    allocTmp(tileNormBf16, BFLOAT16, {tMax, 8192});
    allocTmp(tileLrFp32, FLOAT32, {tMax, 256});
    allocTmp(tileLrBf16, BFLOAT16, {tMax, 256});
    allocTmp(tileMixBf16, BFLOAT16, {tMax, 8192});

    auto *normPtr = static_cast<float *>(tileNorm.cudaData);
    auto *normBf16Ptr = static_cast<__nv_bfloat16 *>(tileNormBf16.cudaData);
    auto *lrFp32Ptr = static_cast<float *>(tileLrFp32.cudaData);
    auto *lrBf16Ptr = static_cast<__nv_bfloat16 *>(tileLrBf16.cudaData);
    auto *mixBf16Ptr = static_cast<__nv_bfloat16 *>(tileMixBf16.cudaData);

    auto handle = getFastllmCublasHandle();
    if (!handle) return false;
    const float one = 1.0f, zero = 0.0f;
    const size_t blkElemBytes = block ? (block->dataType == FLOAT32 ? 4u : 2u) : 0u;
    for (int first = 0; first < rows; first += TILE) {
        const int cnt = std::min(TILE, rows - first);
        const float *tIn = inPtr + (size_t)first * 8192;
        const void *tBlk = blkPtr ? (static_cast<const uint8_t *>(blkPtr) + (size_t)first * 2048 * blkElemBytes) : nullptr;
        const float *tPrevInj = prevInjPtr ? (prevInjPtr + (size_t)first * 4) : nullptr;
        float *tRes = resPtr ? (resPtr + (size_t)first * 8192) : nullptr;
        float *tInjOut = injOutPtr ? (injOutPtr + (size_t)first * 4) : nullptr;

        if (block) {
            FastllmQwen4HcNormBf16Kernel<true, true><<<cnt * 4, 512, 0, cudaStreamPerThread>>>(
                tIn, tBlk, blkType, tPrevInj, normW, tRes, normPtr, normBf16Ptr, cnt, eps);
        } else {
            FastllmQwen4HcNormBf16Kernel<false, true><<<cnt * 4, 512, 0, cudaStreamPerThread>>>(
                tIn, nullptr, blkType, nullptr, normW, nullptr, normPtr, normBf16Ptr, cnt, eps);
        }
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 256, cnt, 8192,
                         &one, downPtr, CUDA_R_16BF, 8192,
                         normBf16Ptr, CUDA_R_16BF, 8192,
                         &zero, lrFp32Ptr, CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("Qwen4 BF16 HyperRead cuBLAS projection failed.");
        }
        if (inject) {
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 4, cnt, 8192,
                             &one, injWPtr, CUDA_R_16BF, 8192,
                             normBf16Ptr, CUDA_R_16BF, 8192,
                             &zero, tInjOut, CUDA_R_32F, 4,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("Qwen4 BF16 HyperRead cuBLAS projection failed.");
            }
        }
        FastllmQwen4HcPreparePrefillBf16Kernel<<<((size_t)cnt * 256 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            lrFp32Ptr, lrBf16Ptr, tInjOut, cnt);
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 8192, cnt, 256,
                         &one, upPtr, CUDA_R_16BF, 256,
                         lrBf16Ptr, CUDA_R_16BF, 256,
                         &zero, mixBf16Ptr, CUDA_R_16BF, 8192,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("Qwen4 BF16 HyperRead cuBLAS projection failed.");
        }
        const int mixGrid = (int)(((size_t)cnt * 512 + 255) / 256);
        if (mixed.dataType == BFLOAT16) {
            FastllmQwen4HcMix4PrefillBf16Kernel<__nv_bfloat16><<<mixGrid, 256, 0, cudaStreamPerThread>>>(
                normPtr, mixBf16Ptr, static_cast<__nv_bfloat16 *>(mixed.cudaData) + (size_t)first * 2048, cnt);
        } else {
            FastllmQwen4HcMix4PrefillBf16Kernel<float><<<mixGrid, 256, 0, cudaStreamPerThread>>>(
                normPtr, mixBf16Ptr, static_cast<float *>(mixed.cudaData) + (size_t)first * 2048, cnt);
        }
    }
    if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("Qwen4 BF16 HyperRead kernel launch failed.");
    return true;
}

void LaunchFastllmGemmFp32Bf16(float *input, __nv_bfloat16 *weight, float *output, float *bias, int n, int m, int k) {
    if (n >= 1 && n <= 8 && (m & 7) == 0 && m > 0 && k >= 256 &&
        !(n > 1 && n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0 &&
        FastllmCudaRuntimeArch() >= 80) {
        const int grid = (k + 3) / 4;
        switch (n) {
            case 1: FastllmGemvFp32Bf16WarpRows<1><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 2: FastllmGemvFp32Bf16WarpRows<2><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 3: FastllmGemvFp32Bf16WarpRows<3><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 4: FastllmGemvFp32Bf16WarpRows<4><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 5: FastllmGemvFp32Bf16WarpRows<5><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 6: FastllmGemvFp32Bf16WarpRows<6><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 7: FastllmGemvFp32Bf16WarpRows<7><<<grid, 128>>>(input, weight, output, bias, m, k); return;
            case 8: FastllmGemvFp32Bf16WarpRows<8><<<grid, 128>>>(input, weight, output, bias, m, k); return;
        }
    }
    if (n > 1 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        if (n <= 65535) {
            FastllmGemvFp32Bf16Kernel2MultiRow<256, 1>
                <<<dim3(k, n), 256>>>(
                    input, weight, output, bias, m, k);
        } else {
            for (int i = 0; i < n; ++i) {
                FastllmGemvFp32Bf16Kernel2MultiRow<256, 1>
                    <<<k, 256>>>(input + (size_t)i * m, weight,
                                 output + (size_t)i * k, bias, m, k);
            }
        }
    } else if (n == 1) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 1> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 2) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 2> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 3) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 3> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 4) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 4> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 5) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 5> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 6) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 6> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 7) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 7> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 8) {
        FastllmGemvFp32Bf16Kernel2MultiRow<256, 8> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else {
        for (int i = 0; i < n; i++) {
            FastllmGemvFp32Bf16Kernel2MultiRow<256, 1> <<<k, 256>>>(input + i * m, weight, output + i * k, bias, m, k);
        }
    }
}

// BF16 -> FP16 逐元素转换，供 cublas FP16 gemm 使用
__global__ void FastllmCudaBF162HalfKernel(const __nv_bfloat16 *src, half *dst, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len)
        dst[idx] = __float2half_rn(__bfloat162float(src[idx]));
}

// FP16 -> BF16 逐元素转换，供 FP16 input 转 BF16 后走 cublas BF16 gemm
__global__ void FastllmCudaHalf2Bf16Kernel(const half *src, __nv_bfloat16 *dst, int len) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len)
        dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

// cublas 输出 C 为列主序 (k×n)：C[i,j] 在 src[i+j*k]，且 C[i,j]=output[j,i]；写入行主序 dst：dst[row*k+col]=output[row,col]=src[col+row*k]
__global__ void Bf16ToHalfTransposeKernel(const __nv_bfloat16 *src, half *dst, int n, int k) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n * k) return;
    int row = idx / k;
    int col = idx % k;
    dst[idx] = __float2half_rn(__bfloat162float(src[col + row * k]));
}

#ifndef USE_ROCM
// SM75 exact FP16 input x BF16 weight -> FP32 accumulate -> FP16 output (no BF16->FP16 truncation).
// 4 warps/CTA = 4 output rows/CTA, 128B-coalesced __ldcs weight reads, exact BF16->FP32 bit unpack.
template <int ROWS>
__global__ __launch_bounds__(128)
void FastllmSm75F16Bf16M2048Kernel(
        const half * __restrict__ input,
        const __nv_bfloat16 * __restrict__ weight,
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
        const float w0 = __uint_as_float(wv.x << 16);
        const float w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16);
        const float w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4 = __uint_as_float(wv.z << 16);
        const float w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16);
        const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * 2048u) + c + lane);
            const float2 x0 = __half22float2(*reinterpret_cast<const half2 *>(&xv.x));
            const float2 x1 = __half22float2(*reinterpret_cast<const half2 *>(&xv.y));
            const float2 x2 = __half22float2(*reinterpret_cast<const half2 *>(&xv.z));
            const float2 x3 = __half22float2(*reinterpret_cast<const half2 *>(&xv.w));
            acc[r] = fmaf(x0.x, w0, acc[r]);
            acc[r] = fmaf(x0.y, w1, acc[r]);
            acc[r] = fmaf(x1.x, w2, acc[r]);
            acc[r] = fmaf(x1.y, w3, acc[r]);
            acc[r] = fmaf(x2.x, w4, acc[r]);
            acc[r] = fmaf(x2.y, w5, acc[r]);
            acc[r] = fmaf(x3.x, w6, acc[r]);
            acc[r] = fmaf(x3.y, w7, acc[r]);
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

void LaunchFastllmGemmFp16Bf16(half *input, __nv_bfloat16 *weight, half *output, half *bias, int n, int m, int k) {
    if (n > 1 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        for (int i = 0; i < n; ++i) {
            FastllmGemvFp16Bf16Kernel2MultiRow<256, 1>
                <<<k, 256>>>(input + (size_t)i * m, weight,
                             output + (size_t)i * k, bias, m, k);
        }
        return;
    }
#ifndef USE_ROCM
    if (bias == nullptr && n >= 1 && n <= 8 && m == 2048 && k >= 128 && (k % 4) == 0 &&
        ((uintptr_t(input) | uintptr_t(weight)) & 15) == 0 &&
        fastllm::FastllmCudaGetLinearExactBatchThreshold() == 0 &&
        FastllmCudaRuntimeArch() == 75) {
        if (fastllm::sm75::LinearReady<FastllmSm75F16Bf16M2048Kernel<4>>()) {
            switch (n) {
                case 1: FastllmSm75F16Bf16M2048Kernel<1><<<k / 4, 128>>>(input, weight, output, k); return;
                case 2: FastllmSm75F16Bf16M2048Kernel<2><<<k / 4, 128>>>(input, weight, output, k); return;
                case 3: FastllmSm75F16Bf16M2048Kernel<3><<<k / 4, 128>>>(input, weight, output, k); return;
                case 4: FastllmSm75F16Bf16M2048Kernel<4><<<k / 4, 128>>>(input, weight, output, k); return;
                case 5: FastllmSm75F16Bf16M2048Kernel<5><<<k / 4, 128>>>(input, weight, output, k); return;
                case 6: FastllmSm75F16Bf16M2048Kernel<6><<<k / 4, 128>>>(input, weight, output, k); return;
                case 7: FastllmSm75F16Bf16M2048Kernel<7><<<k / 4, 128>>>(input, weight, output, k); return;
                case 8: FastllmSm75F16Bf16M2048Kernel<8><<<k / 4, 128>>>(input, weight, output, k); return;
            }
        }
    }
#endif
    if (n == 1) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 1> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 2) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 2> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 3) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 3> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 4) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 4> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 5) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 5> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 6) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 6> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 7) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 7> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else if (n == 8) {
        FastllmGemvFp16Bf16Kernel2MultiRow<256, 8> <<<k, 256>>>(input, weight, output, bias, m, k);
    } else {
        for (int i = 0; i < n; i++) {
            FastllmGemvFp16Bf16Kernel2MultiRow<256, 1> <<<k, 256>>>(input + i * m, weight, output + i * k, bias, m, k);
        }
    }
}

template <int THREADS>
static void LaunchFastllmGemmBf16Bf16SmallBatch(__nv_bfloat16 *input, __nv_bfloat16 *weight, __nv_bfloat16 *output, __nv_bfloat16 *bias, int n, int m, int k) {
    // PART=2..8 reuses the weights without changing the per-row reduction.
    if (n == 1 && m == 256) {
        if (k >= 16384 && FastllmCudaRuntimeArch() >= 90)
            FastllmGemvBf16SmallK<4><<<(k + 15) / 16, 128>>>(input, weight, output, bias, k);
        else
            FastllmGemvBf16SmallK<><<<(k + 7) / 8, 256>>>(input, weight, output, bias, k);
    } else if (n == 1) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 1> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 2) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 2> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 3) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 3> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 4) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 4> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 5) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 5> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 6) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 6> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 7) {
        if (THREADS == 256 && fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::DraftNorm))
            FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 7, false, true><<<k, THREADS>>>(input, weight, output, bias, m, k);
        else
            FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 7><<<k, THREADS>>>(input, weight, output, bias, m, k);
    } else if (n == 8) {
        FastllmGemvBf16Bf16Kernel2MultiRow<THREADS, 8> <<<k, THREADS>>>(input, weight, output, bias, m, k);
    }
}

namespace {
// Naive Indexer layout: 16 query heads, one key head, and one score per head.
constexpr int kIndexerInput = 4096, kIndexerHeads = 16, kIndexerDim = 128;
constexpr int kIndexerQ = kIndexerHeads * kIndexerDim;
constexpr int kIndexerQK = kIndexerQ + kIndexerDim;
constexpr int kIndexerQKW = kIndexerQK + kIndexerHeads;

__device__ __forceinline__ void StoreIndexerProjection(__nv_bfloat16 *query,
        __nv_bfloat16 *key, __nv_bfloat16 *scores, int row, int column, __nv_bfloat16 value) {
    if (column < kIndexerQ) query[row * kIndexerQ + column] = value;
    else if (column < kIndexerQK) key[row * kIndexerDim + column - kIndexerQ] = value;
    // Preserve the BF16 projection round before multiplying by 1/sqrt(16).
    else scores[row * kIndexerHeads + column - kIndexerQK] =
        __float2bfloat16_rn(__bfloat162float(value) * 0.25f);
}
}

// Map the original 256 logical lanes onto one warp per output. Each lane
// keeps eight independent partials and reproduces the original 128/64/32
// compensated tree in registers before the warp tree. This packs four
// outputs per CTA without changing products, sum order or weight storage.
// Two input rows share weight loads and keep independent reduction state.
template <int K, int ROWS = 1, bool INDEXER = false>
__global__ void FastllmGemvBf16Bf16WarpRows(const __nv_bfloat16 *input,
        const __nv_bfloat16 *weight, __nv_bfloat16 *output,
        const __nv_bfloat16 *bias, int outputs,
        __nv_bfloat16 *indexKey = nullptr, __nv_bfloat16 *indexScores = nullptr) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= outputs) return;
    float values[ROWS][8] = {}, correction[ROWS][8] = {};
    #pragma unroll
    for (int part = 0; part < 8; ++part) {
        #pragma unroll
        for (int column = (lane + part * 32) * 8; column < K; column += 256 * 8) {
            union_bf16_8 b;
            b.in = *reinterpret_cast<const uint4 *>(weight + (size_t)row * K + column);
            #pragma unroll
            for (int batch = 0; batch < ROWS; ++batch) {
                union_bf16_8 a;
                a.in = *reinterpret_cast<const uint4 *>(input + batch * K + column);
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sum += __bfloat162float(a.out[i]) * __bfloat162float(b.out[i]);
                values[batch][part] += sum;
            }
        }
    }
    #pragma unroll
    for (int batch = 0; batch < ROWS; ++batch) {
        #pragma unroll
        for (int stride = 4; stride > 0; stride >>= 1) {
            #pragma unroll
            for (int part = 0; part < stride; ++part) {
                float other = values[batch][part + stride] - correction[batch][part];
                float sum = values[batch][part] + other;
                correction[batch][part] = (sum - values[batch][part]) - other;
                values[batch][part] = sum;
            }
        }
        float value = values[batch][0], diff = correction[batch][0];
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            float peer = __shfl_down_sync(0xffffffffu, value, stride);
            if (lane < stride) {
                float other = peer - diff;
                float sum = value + other;
                diff = (sum - value) - other;
                value = sum;
            }
        }
        if (lane == 0) {
            const auto rounded = __float2bfloat16_rn(bias ? value + __bfloat162float(bias[row]) : value);
            if constexpr (INDEXER)
                StoreIndexerProjection(output, indexKey, indexScores, batch, row, rounded);
            else output[batch * outputs + row] = rounded;
        }
    }
}

namespace {
bool IndexerWeightLayout(const fastllm::Data &wq, const fastllm::Data &wk,
        const fastllm::Data &weights) {
    const fastllm::Data *parts[] = {&wq, &wk, &weights};
    const int widths[] = {kIndexerQ, kIndexerDim, kIndexerHeads};
    for (int i = 0; i < 3; ++i) {
        const auto &part = *parts[i];
        if (part.dataType != fastllm::BFLOAT16 || part.dataDevice != fastllm::DataDevice::CUDA ||
            !part.cudaData || part.dims.size() != 2 || part.dims[0] != widths[i] || part.dims[1] != kIndexerInput ||
            part.strides.size() != 2 || part.strides[0] != kIndexerInput || part.strides[1] != 1 ||
            part.dataDeviceIds != wq.dataDeviceIds) return false;
    }
    const int arch = FastllmCudaRuntimeArch();
    return arch == 90 || arch == 103;
}

bool IndexerWeightsPacked(const fastllm::Data &wq, const fastllm::Data &wk,
        const fastllm::Data &weights) {
    const auto *base = (const uint8_t *)wq.cudaData;
    return wq.expansionBytes >= (size_t)kIndexerQKW * kIndexerInput * 2 &&
        wk.cudaData == base + (size_t)kIndexerQ * kIndexerInput * 2 &&
        weights.cudaData == base + (size_t)kIndexerQK * kIndexerInput * 2;
}

__global__ void IndexerProjectionUnpack(const __nv_bfloat16 *__restrict__ packed,
        __nv_bfloat16 *__restrict__ query, __nv_bfloat16 *__restrict__ key,
        __nv_bfloat16 *__restrict__ scores, int rows) {
    // 1 CTA (256 threads) per row; all three segments are 16-byte aligned (2048, 128, 16 BF16s).
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int t = threadIdx.x;
    const uint4 *src = reinterpret_cast<const uint4 *>(packed + size_t(row) * kIndexerQKW);
    reinterpret_cast<uint4 *>(query + size_t(row) * kIndexerQ)[t] = src[t];
    if (t < kIndexerDim / 8) {
        reinterpret_cast<uint4 *>(key + size_t(row) * kIndexerDim)[t] = src[kIndexerQ / 8 + t];
    } else if (t < kIndexerDim / 8 + kIndexerHeads / 8) {
        const int sIdx = t - kIndexerDim / 8;
        uint4 v = src[kIndexerQK / 8 + sIdx];
        __nv_bfloat16 *elems = reinterpret_cast<__nv_bfloat16 *>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            elems[j] = __float2bfloat16_rn(__bfloat162float(elems[j]) * 0.25f);
        reinterpret_cast<uint4 *>(scores + size_t(row) * kIndexerHeads)[sIdx] = v;
    }
}

__device__ __forceinline__ float IndexerRoundBF16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// 3-in-1 fused DSA Indexer post-projection: Unpack Q/K/W + bit-exact LayerNorm(K) + bit-exact RoPE(Q).
// 1 CTA (256 threads = 8 warps) per row. Eliminates 2 extra kernels and 2 global round-trips per DSA layer.
__global__ void IndexerUnpackKeyNormRopeQ(const __nv_bfloat16 *__restrict__ packed,
        __nv_bfloat16 *__restrict__ query, __nv_bfloat16 *__restrict__ key,
        __nv_bfloat16 *__restrict__ scores,
        const float *__restrict__ kNormWeight, const float *__restrict__ kNormBias,
        const float *__restrict__ positions, float theta, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const __nv_bfloat16 *rowPacked = packed + size_t(row) * kIndexerQKW;

    __shared__ float cosine[32], sine[32];
    __shared__ float kSum[64], kSq[64];
    __shared__ float kMean, kDev;

    // Warp 0: RoPE cos/sin (rotaryDim = 64 -> 32 pairs), exact match to RopeToken.
    if (t < 32) {
        const float angle = positions[row] * powf(theta, -2.0f * t / 64.0f);
        cosine[t] = IndexerRoundBF16(cosf(angle));
        sine[t] = IndexerRoundBF16(sinf(angle));
    }

    // Threads 0..63: 64-lane LayerNorm(K) reduction, exact match to NormalizeIndexerKey.
    float kx0 = 0.0f, kx1 = 0.0f;
    if (t < 64) {
        const __nv_bfloat16 *kSrc = rowPacked + kIndexerQ;
        kx0 = __bfloat162float(kSrc[t]);
        kx1 = __bfloat162float(kSrc[t + 64]);
        kSum[t] = kx0 + kx1;
        kSq[t] = kx0 * kx0 + kx1 * kx1;
    }

    // Threads 128..129: unpack & scale 16 head weights (2 x uint4 = 16 BF16s).
    if (t == 128 || t == 129) {
        const int sIdx = t - 128;
        uint4 v = reinterpret_cast<const uint4 *>(rowPacked + kIndexerQK)[sIdx];
        __nv_bfloat16 *elems = reinterpret_cast<__nv_bfloat16 *>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            elems[j] = __float2bfloat16_rn(__bfloat162float(elems[j]) * 0.25f);
        reinterpret_cast<uint4 *>(scores + size_t(row) * kIndexerHeads)[sIdx] = v;
    }

    __syncthreads();

    // Exact 64->32->16->8->4->2->1 tree reduction on warp 0.
    if (t < 32) {
        float s = kSum[t] + kSum[t + 32];
        float q = kSq[t] + kSq[t + 32];
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, stride);
            q += __shfl_down_sync(0xffffffffu, q, stride);
        }
        if (t == 0) {
            const float m = s / 128.0f;
            float dev = q + m * m * 128.0f - 2.0f * m * 128.0f * m;
            kMean = m;
            kDev = static_cast<float>(sqrt(dev / 128.0 + 1e-10));
        }
    }

    // All 8 warps unpack + RoPE all 16 query heads (2 heads/warp, 128 dims/head) while kMean/kDev broadcast.
    const float c = cosine[lane], sn = sine[lane];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = warp + h * 8;
        const __nv_bfloat16 *qSrc = rowPacked + head * 128;
        __nv_bfloat16 *qDst = query + (size_t(row) * kIndexerHeads + head) * 128;
        const float a = __bfloat162float(qSrc[lane]);
        const float b = __bfloat162float(qSrc[lane + 32]);
        qDst[lane] = __float2bfloat16(IndexerRoundBF16(a * c) - IndexerRoundBF16(b * sn));
        qDst[lane + 32] = __float2bfloat16(IndexerRoundBF16(b * c) + IndexerRoundBF16(a * sn));
        // Non-rotary tail: 64 BF16s (cols 64..127) = 32 x uint32 (2 BF16s per lane).
        reinterpret_cast<uint32_t *>(qDst + 64)[lane] = reinterpret_cast<const uint32_t *>(qSrc + 64)[lane];
    }

    __syncthreads();

    if (t < 64) {
        __nv_bfloat16 *kDst = key + size_t(row) * kIndexerDim;
        const float m = kMean, d = kDev;
        kDst[t] = __float2bfloat16_rn((kx0 - m) / d * kNormWeight[t] + kNormBias[t]);
        kDst[t + 64] = __float2bfloat16_rn((kx1 - m) / d * kNormWeight[t + 64] + kNormBias[t + 64]);
    }
}
}

bool FastllmCudaPackIndexerWeights(fastllm::Data &wq, fastllm::Data &wk, fastllm::Data &weights) {
    if (!IndexerWeightLayout(wq, wk, weights)) return false;
    if (IndexerWeightsPacked(wq, wk, weights)) return true;
    if (FastllmCudaGraphIsCapturingFast()) return false;
    for (auto *part : {&wq, &wk, &weights})
        if (part->isFake || part->cudaDataBorrowed) return false;
    fastllm::Data packed(fastllm::BFLOAT16, {kIndexerQKW, kIndexerInput});
    packed.ToDevice(fastllm::DataDevice::CUDA, wq.dataDeviceIds, false);
    packed.Allocate();
    size_t offset = 0;
    for (auto *part : {&wq, &wk, &weights}) {
        FastllmCudaCopyFromDeviceToDevice((uint8_t *)packed.cudaData + offset, part->cudaData, part->GetBytes());
        offset += part->GetBytes();
    }
    // Replace the three allocations, retaining original shapes for K-only
    // short contexts and large-batch/unsupported projection fallbacks.
    offset = 0;
    for (auto *part : {&wq, &wk, &weights}) {
        part->FreeSpace();
        part->cudaData = (uint8_t *)packed.cudaData + offset;
        part->cudaDataBorrowed = part != &wq;
        part->directMemory = false;
        part->expansionSize = part == &wq ? packed.expansionSize : part->Count(0);
        part->expansionBytes = part == &wq ? packed.expansionBytes : part->GetBytes();
        offset += part->GetBytes();
    }
    packed.cudaData = nullptr;
    return true;
}

static bool IndexerProjectionLayout(const fastllm::Data &input, const fastllm::Data &wq,
        const fastllm::Data &wk, const fastllm::Data &weights) {
    if (input.dataType != fastllm::BFLOAT16 || input.dataDevice != fastllm::DataDevice::CUDA ||
        !input.cudaData || input.dims.empty() || input.dims.back() != kIndexerInput ||
        input.strides.size() != input.dims.size() ||
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) ||
        (reinterpret_cast<uintptr_t>(wq.cudaData) & 15) ||
        input.dataDeviceIds != wq.dataDeviceIds ||
        !IndexerWeightLayout(wq, wk, weights) || !IndexerWeightsPacked(wq, wk, weights)) return false;
    size_t elements = 1;
    for (int i = (int)input.dims.size() - 1; i >= 0; --i) {
        if (input.strides[i] != elements || input.dims[i] <= 0) return false;
        elements *= input.dims[i];
    }
    return true;
}

static void ProjectIndexerRows(const fastllm::Data &input, const fastllm::Data &wq, size_t rows, void *out,
                               int width = kIndexerQKW) {
    const auto *x = (const __nv_bfloat16 *)input.cudaData;
    const auto *w = (const __nv_bfloat16 *)wq.cudaData;
    auto handle = getFastllmCublasHandle();
    if (!fastllm_bf16_lt::Matmul(input.cudaData, wq.cudaData, out, rows, kIndexerInput, width)) {
        const float alpha = 1.0f, beta = 0.0f;
        const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, width, rows, kIndexerInput,
            &alpha, w, CUDA_R_16BF, kIndexerInput, x, CUDA_R_16BF, kIndexerInput, &beta,
            out, CUDA_R_16BF, width, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("Indexer BF16 projection failed.");
    }
}

// Match the split-K reduction of the separate Q, K and score projections.
// The library chooses their algorithms per device. Decline the packed path if
// they use different partitions, or if that partition does not fit the packed GEMM.
static bool PlanVerifyIndexer(int rows, fastllm_bf16_lt::State &state, fastllm_bf16_lt::Plan &packed) {
    namespace lt = fastllm_bf16_lt;
    lt::SearchResources search;
    if (!lt::CheckBlas(cublasLtMatmulPreferenceCreate(&search.preference)) ||
        !lt::CheckBlas(cublasLtMatmulPreferenceSetAttribute(search.preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt::workspaceBytes, sizeof(lt::workspaceBytes))))
        return false;
    auto recommend = [&](lt::Plan &plan, int width, cublasLtMatmulHeuristicResult_t &candidate) {
        const lt::Key key{rows, width, kIndexerInput, 256, 256, 256, CUDA_R_16BF, 0};
        int count = 0;
        return lt::MakeLayouts(plan, key) && lt::CheckBlas(cublasLtMatmulAlgoGetHeuristic(state.handle,
            plan.op, plan.a, plan.b, plan.c, plan.c, search.preference, 1, &candidate, &count)) &&
            count == 1 && candidate.state == CUBLAS_STATUS_SUCCESS;
    };
    uint32_t split = 0, reduction = 0;
    for (int width : {kIndexerQ, kIndexerDim, kIndexerHeads}) {
        lt::Plan reference;
        cublasLtMatmulHeuristicResult_t candidate{};
        uint32_t parts = 0, scheme = 0;
        size_t written = 0;
        if (!recommend(reference, width, candidate) ||
            !lt::CheckBlas(cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                &parts, sizeof(parts), &written)) ||
            !lt::CheckBlas(cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                &scheme, sizeof(scheme), &written))) return false;
        if (width != kIndexerQ && (parts != split || scheme != reduction)) return false;
        split = parts;
        reduction = scheme;
    }
    cublasLtMatmulHeuristicResult_t candidate{}, checked{};
    if (!recommend(packed, kIndexerQKW, candidate)) return false;
    packed.algo = candidate.algo;
    return lt::CheckBlas(cublasLtMatmulAlgoConfigSetAttribute(&packed.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
               &split, sizeof(split))) &&
           lt::CheckBlas(cublasLtMatmulAlgoConfigSetAttribute(&packed.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
               &reduction, sizeof(reduction))) &&
           lt::CheckBlas(cublasLtMatmulAlgoCheck(state.handle, packed.op, packed.a, packed.b,
               packed.c, packed.c, &packed.algo, &checked)) &&
           checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize <= lt::workspaceBytes;
}

static bool ProjectWideVerifyIndexer(int rows, const fastllm::Data &input, const fastllm::Data &wq, void *out) {
    namespace lt = fastllm_bf16_lt;
    if ((reinterpret_cast<uintptr_t>(input.cudaData) | reinterpret_cast<uintptr_t>(wq.cudaData) |
         reinterpret_cast<uintptr_t>(out)) & 255) return false;
    const int device = FastllmCudaGetDevice();
    cudaStreamCaptureStatus capture;
    lt::CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    auto *state = lt::GetState(device, capturing);
    if (!state) return false;
    static thread_local std::map<std::pair<int,int>, std::unique_ptr<lt::Plan>> plans;
    const auto key = std::make_pair(device, rows);
    auto it = plans.find(key);
    if (it == plans.end()) {
        if (capturing) return false;
        auto plan = std::make_unique<lt::Plan>();
        plan->valid = PlanVerifyIndexer(rows, *state, *plan);
        it = plans.emplace(key, std::move(plan)).first;
    }
    const auto &plan = it->second;
    if (!plan->valid) return false;
    void *workspace = capturing ? lt::CaptureWorkspace(*state) : state->eager->data;
    return workspace && lt::Run(*state, *plan, plan->algo, wq.cudaData, input.cudaData, out, workspace);
}

bool FastllmCudaSm90ProjectVerifyIndexer(const fastllm::Data &input, const fastllm::Data &wq,
        const fastllm::Data &wk, const fastllm::Data &weights, fastllm::Data &out, bool &planar) {
    if (!IndexerProjectionLayout(input, wq, wk, weights)) return false;
    const auto rows = input.Count(0) / kIndexerInput;
    if (rows < 1 || rows > 128) return false;
    out.dataType = fastllm::BFLOAT16;
    out.UpdateUnitSize();
    out.Resize({static_cast<int>(rows), kIndexerQKW});
    out.ToDevice(input.dataDevice, input.dataDeviceIds, false);
    out.Allocate(false);
    planar = false;
    if (rows <= 2) {
        // Keep the scalar/two-row reduction used by the unfused indexer.
        auto kernel = rows == 1 ? FastllmGemvBf16Bf16WarpRows<kIndexerInput, 1>
                                : FastllmGemvBf16Bf16WarpRows<kIndexerInput, 2>;
        kernel<<<(kIndexerQKW + 3) / 4, 128>>>(static_cast<const __nv_bfloat16 *>(input.cudaData),
            static_cast<const __nv_bfloat16 *>(wq.cudaData), static_cast<__nv_bfloat16 *>(out.cudaData),
            nullptr, kIndexerQKW, nullptr, nullptr);
    } else if (rows <= 64) {
        ProjectIndexerRows(input, wq, rows, out.cudaData);
    } else if (!ProjectWideVerifyIndexer(rows, input, wq, out.cudaData)) {
        // Incompatible reference split-K plans retain the three GEMMs. The consumer
        // reads their contiguous planes from the same allocation without a repack.
        planar = true;
        auto *dst = static_cast<__nv_bfloat16 *>(out.cudaData);
        for (const auto *weight : {&wq, &wk, &weights}) {
            const int width = weight->dims[0];
            ProjectIndexerRows(input, *weight, rows, dst, width);
            dst += rows * width;
        }
    }
    return true;
}

bool FastllmCudaIndexerProjection(const fastllm::Data &input,
        const fastllm::Data &wq, const fastllm::Data &wk, const fastllm::Data &weights,
        fastllm::Data &query, fastllm::Data &key, fastllm::Data &scores, fastllm::Data &scratch,
        const fastllm::Data *kNormWeight, const fastllm::Data *kNormBias,
        const fastllm::Data *positions, int rotaryDim, float theta, bool *fusedNormRope) {
    if (fusedNormRope) *fusedNormRope = false;
    if (!IndexerProjectionLayout(input, wq, wk, weights)) return false;
    const size_t rows = input.Count(0) / kIndexerInput;
    // Limit fusion to measured decode/verify batches; larger GEMMs keep the fallback.
    if (rows == 0 || rows > 1024) return false;
    auto prepare = [&](fastllm::Data &output, int width) {
        auto dims = input.dims;
        dims.back() = width;
        output.dataType = fastllm::BFLOAT16;
        output.Resize(dims);
        output.ToDevice(input.dataDevice, input.dataDeviceIds, false);
        output.Allocate(false);
    };
    prepare(query, kIndexerQ); prepare(key, kIndexerDim); prepare(scores, kIndexerHeads);
    const auto *x = (const __nv_bfloat16 *)input.cudaData;
    const auto *w = (const __nv_bfloat16 *)wq.cudaData;
    auto *q = (__nv_bfloat16 *)query.cudaData;
    auto *k = (__nv_bfloat16 *)key.cudaData;
    auto *s = (__nv_bfloat16 *)scores.cudaData;
    if (rows == 1) {
        FastllmGemvBf16Bf16WarpRows<kIndexerInput, 1, true><<<(kIndexerQKW + 3) / 4, 128>>>(x, w, q, nullptr, kIndexerQKW, k, s);
    } else if (rows == 2) {
        FastllmGemvBf16Bf16WarpRows<kIndexerInput, 2, true><<<(kIndexerQKW + 3) / 4, 128>>>(x, w, q, nullptr, kIndexerQKW, k, s);
    } else {
        prepare(scratch, kIndexerQKW);
        if (rows <= 64 || rows > 128 || FastllmCudaRuntimeArch() != 103 ||
            !ProjectWideVerifyIndexer(rows, input, wq, scratch.cudaData))
            ProjectIndexerRows(input, wq, rows, scratch.cudaData);
        const bool canFuse = fusedNormRope && kNormWeight && kNormBias && positions &&
            rotaryDim == 64 && theta > 0.0f &&
            kNormWeight->dataType == fastllm::FLOAT32 && kNormBias->dataType == fastllm::FLOAT32 &&
            positions->dataType == fastllm::FLOAT32 &&
            kNormWeight->dataDevice == fastllm::DataDevice::CUDA && kNormBias->dataDevice == fastllm::DataDevice::CUDA &&
            positions->dataDevice == fastllm::DataDevice::CUDA &&
            kNormWeight->cudaData && kNormBias->cudaData && positions->cudaData &&
            kNormWeight->Count(0) == kIndexerDim && kNormBias->Count(0) == kIndexerDim &&
            positions->Count(0) >= rows;
        if (canFuse) {
            IndexerUnpackKeyNormRopeQ<<<static_cast<unsigned>(rows), 256>>>(
                (const __nv_bfloat16 *)scratch.cudaData, q, k, s,
                (const float *)kNormWeight->cudaData, (const float *)kNormBias->cudaData,
                (const float *)positions->cudaData, theta, static_cast<int>(rows));
            *fusedNormRope = true;
        } else {
            IndexerProjectionUnpack<<<static_cast<unsigned>(rows), 256>>>(
                (const __nv_bfloat16 *)scratch.cudaData, q, k, s, static_cast<int>(rows));
        }
    }
    return true;
}

#include "fastllm-bf16-narrow.cuh"

// The narrow GDN gates are sensitive to a single BF16 rounding boundary.
// Use the single-row decode reduction for every prompt row in one launch.
void FastllmCudaBf16ExactRows(const void *input, const void *weight, void *output,
                              int rows, int columns, int outputs) {
    // In the narrow GDN prefill projection one CTA can share each weight
    // vector across four token rows with the same compensated reduction.
    auto *a = (__nv_bfloat16 *)input;
    auto *b = (__nv_bfloat16 *)weight;
    auto *c = (__nv_bfloat16 *)output;
    if (columns == 4608 && outputs % 8 == 0 && rows <= 4 * 65535 &&
        size_t(rows / 4) * (outputs / 8) >= 256 && FastllmCudaRuntimeArch() == 120) {
        FastllmBf16Narrow<4, 8, 4608><<<dim3(outputs / 8, (rows + 3) / 4), 256>>>(a, b, c, rows, outputs);
        return;
    }
    int begin = 0;
    if (columns == 4096 && outputs == 64) {
        while (rows - begin >= 4) {
            const int groups = std::min(65535, (rows - begin) / 4);
            FastllmGemvBf16Bf16Kernel2MultiRow<256, 4, true><<<dim3(outputs, groups), 256>>>(
                a + size_t(begin) * columns, b, c + size_t(begin) * outputs, nullptr, columns, outputs);
            begin += 4 * groups;
        }
    }
    if (columns == 4608 && outputs == 64 && FastllmCudaRuntimeArch() == 120) {
        // With only 64 output channels, pairs of queries share weights while
        // leaving enough independent blocks to fill the device.
        while (rows - begin >= 2) {
            const int groups = std::min(65535, (rows - begin) / 2);
            FastllmGemvBf16Bf16Kernel2MultiRow<256, 2, true><<<dim3(outputs, groups), 256>>>(
                a + size_t(begin) * columns, b, c + size_t(begin) * outputs, nullptr, columns, outputs);
            begin += 2 * groups;
        }
    }
    while (begin < rows) {
        const int count = std::min(65535, rows - begin);
        FastllmGemvBf16Bf16Kernel2MultiRow<256, 1><<<dim3(outputs, count), 256>>>(
            a + size_t(begin) * columns, b, c + size_t(begin) * outputs, nullptr, columns, outputs);
        begin += count;
    }
}

// Each warp owns four tokens and four output channels. Neighboring dots share
// both operand loads. A lane holds the eight leaves spaced 32 apart in the
// original 256-leaf GEMV tree, so its BF16 result is independent of the batch.
struct FastllmBf16WarpDots {
    float values[4][4];

    __device__ __forceinline__ void merge(FastllmBf16WarpDots &error, const FastllmBf16WarpDots &peer) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                FastllmBf16HeadAdd(values[r][c], error.values[r][c], peer.values[r][c]);
        }
    }
};

template <int FixedWidth>
__device__ __forceinline__ FastllmBf16WarpDots FastllmBf16WarpLeaf(
        const __nv_bfloat16 *input, const __nv_bfloat16 *weight, int width, int offset, int live) {
    if constexpr (FixedWidth) width = FixedWidth;
    FastllmBf16WarpDots dots{};
    #pragma unroll 2
    for (int half = 0; half < width; half += 2048) {
        if (half + offset >= width) break;
        union_bf16_8 x[4], w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j].in = *reinterpret_cast<const uint4 *>(input + min(j, live - 1) * width + half + offset);
            w[j].in = *reinterpret_cast<const uint4 *>(weight + j * width + half + offset);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sum = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sum = fmaf(__bfloat162float(x[r].out[i]), __bfloat162float(w[c].out[i]), sum);
                dots.values[r][c] += sum;
            }
        }
    }
    return dots;
}

template <int FixedWidth, bool Grouped>
__global__ void FastllmBf16WarpProjection(FastllmBf16ProjectionInputs inputs, const __nv_bfloat16 *weight,
        __nv_bfloat16 *output, int rows, int width) {
    if constexpr (FixedWidth) width = FixedWidth;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.y * 8 + (warp / 4) * 4;
    const int column = blockIdx.x * 16 + (warp % 4) * 4;
    if (row >= rows || column >= inputs.ends[2]) return;
    const int group = Grouped ? (column >= inputs.ends[0]) + (column >= inputs.ends[1]) : 0;
    const int begin = group ? inputs.ends[group - 1] : 0;
    const int pitch = inputs.ends[group] - begin;
    const auto *x = inputs.x[group] + size_t(row) * width;
    const auto *w = weight + size_t(column) * width;
    const int live = rows - row;

    FastllmBf16WarpDots result{}, correction{};
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        FastllmBf16WarpDots subtree{}, carry{};
        #pragma unroll
        for (int child = 0; child < 2; ++child) {
            const int offset = (lane + 32 * (side + 2 * child)) * 8;
            auto left = FastllmBf16WarpLeaf<FixedWidth>(x, w, width, offset, live);
            auto right = FastllmBf16WarpLeaf<FixedWidth>(x, w, width, offset + 1024, live);
            FastllmBf16WarpDots error{};
            left.merge(error, right);
            if (child == 0) { subtree = left; carry = error; }
            else subtree.merge(carry, left);
        }
        if (side == 0) { result = subtree; correction = carry; }
        else result.merge(correction, subtree);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        FastllmBf16WarpDots peer;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                peer.values[r][c] = __shfl_down_sync(0xffffffff, result.values[r][c], step);
        }
        result.merge(correction, peer);
    }
    if (lane == 0) {
        auto *out = output + size_t(begin) * rows + size_t(row) * pitch + column - begin;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= live) break;
            #pragma unroll
            for (int c = 0; c < 4; ++c) out[r * pitch + c] = __float2bfloat16_rn(result.values[r][c]);
        }
    }
}

template <bool Grouped>
static bool LaunchBf16WarpProjection(const FastllmBf16ProjectionInputs &inputs, const __nv_bfloat16 *weight,
                                     __nv_bfloat16 *out, int rows, int width) {
    if (rows < 8 || rows > 8 * 65535 || width < 2048 || width > 4096 || width % 8 ||
        (reinterpret_cast<uintptr_t>(weight) & 15)) return false;
    for (int g = 0; g < (Grouped ? 3 : 1); ++g)
        if (inputs.ends[g] % 4 || (reinterpret_cast<uintptr_t>(inputs.x[g]) & 15)) return false;
    dim3 grid((inputs.ends[2] + 15) / 16, (rows + 7) / 8);
    if (width == 2304)
        FastllmBf16WarpProjection<2304, Grouped><<<grid, 256>>>(inputs, weight, out, rows, width);
    else if (width == 3072)
        FastllmBf16WarpProjection<3072, Grouped><<<grid, 256>>>(inputs, weight, out, rows, width);
    else
        FastllmBf16WarpProjection<0, Grouped><<<grid, 256>>>(inputs, weight, out, rows, width);
    return true;
}

bool FastllmCudaBf16ExactBatchProjection(const void *input, const void *weight, void *output,
                                        int rows, int width, int columns) {
    FastllmBf16ProjectionInputs inputs{{static_cast<const __nv_bfloat16 *>(input)}, {columns, columns, columns}};
    return LaunchBf16WarpProjection<false>(inputs, static_cast<const __nv_bfloat16 *>(weight),
                                           static_cast<__nv_bfloat16 *>(output), rows, width);
}

bool FastllmCudaBf16DecodeProjection(const void *input, const void *weight, void *output,
                                    int rows, int width, int columns) {
    return fastllm_bf16_lt::Matmul(input, weight, output, rows, width, columns,
                                   CUDA_R_16BF, fastllm_bf16_lt::prefillReferenceRows);
}

bool LaunchFastllmGroupedBf16Projection(const __nv_bfloat16 *const *x, const __nv_bfloat16 *weight,
        __nv_bfloat16 *out, int rows, int width, const int *columns) {
    if (width < 2048 || width > 4096 || width % 8 || (reinterpret_cast<uintptr_t>(weight) & 15)) return false;
    if (rows != 1 && (rows < 4 || rows % 4 || FastllmCudaRuntimeArch() != 120)) return false;
    FastllmBf16ProjectionInputs inputs{};
    int total = 0;
    for (int g = 0; g < 3; ++g) {
        if (columns[g] < 1024 || columns[g] % 2 || (reinterpret_cast<uintptr_t>(x[g]) & 15)) return false;
        inputs.x[g] = x[g];
        inputs.ends[g] = total += columns[g];
    }
    if (rows == 1) {
        // The same compensated dot product as three separate GEMVs. Each CTA
        // selects its input from its output channels, with no activation copy.
        if (width == 2304)
            FastllmBf16GroupedProjection<1, 2304><<<total / 2, 128>>>(inputs, weight, out, rows, width, 0);
        else
            FastllmBf16GroupedProjection<1><<<total / 2, 128>>>(inputs, weight, out, rows, width, 0);
        return true;
    }
    if (LaunchBf16WarpProjection<true>(inputs, weight, out, rows, width)) return true;
    int first = 0;
    while (rows - first >= 8) {
        const int tiles = std::min((rows - first) / 8, 65535);
        if (width == 2304)
            FastllmBf16GroupedProjection<8, 2304><<<dim3(total / 2, tiles), 128>>>(inputs, weight, out, rows, width, first);
        else
            FastllmBf16GroupedProjection<8><<<dim3(total / 2, tiles), 128>>>(inputs, weight, out, rows, width, first);
        first += tiles * 8;
    }
    if (first < rows)
        FastllmBf16GroupedProjection<4><<<total / 2, 128>>>(inputs, weight, out, rows, width, first);
    return true;
}

void LaunchFastllmGemmBf16Bf16(__nv_bfloat16 *input, __nv_bfloat16 *weight, __nv_bfloat16 *output, __nv_bfloat16 *bias, int n, int m, int k) {
    // Two banks cover 256 eight-value leaves. Keep the singleton FMA and compensated
    // reduction order while reusing each weight across a tile of independent rows.
    if (!bias && n >= 4 && m >= 2048 && m <= 4096 && m % 8 == 0 && k >= 1024 && k % 2 == 0 &&
        !(reinterpret_cast<uintptr_t>(input) & 15) && !(reinterpret_cast<uintptr_t>(weight) & 15) &&
        FastllmCudaRuntimeArch() == 120) {
        while (n >= 8) {
            int tiles = std::min(n / 8, 65535);
            if (m == 2304)
                FastllmBf16ExactProjection<2304, 8><<<dim3(k / 2, tiles), 128>>>(input, weight, output, k);
            else if (m == 3072)
                FastllmBf16ExactProjection<3072, 8><<<dim3(k / 2, tiles), 128>>>(input, weight, output, k);
            else
                FastllmBf16ExactProjection<0, 8><<<dim3(k / 2, tiles), 128>>>(input, weight, output, k, m);
            n -= tiles * 8;
            input += size_t(tiles) * 8 * m;
            output += size_t(tiles) * 8 * k;
        }
        if (n > 4) {
            // A partial tile shares each vocabulary weight across the live rows.
            if (n == 7 && fastllm::cuda_pdl::Prepare(fastllm::cuda_pdl::Producer::DraftNorm))
                FastllmBf16ExactProjection<0, 8, true, true><<<k / 2, 128>>>(input, weight, output, k, m, n);
            else
                FastllmBf16ExactProjection<0, 8, true><<<k / 2, 128>>>(input, weight, output, k, m, n);
            return;
        }
        if (n >= 4) {
            FastllmBf16ExactProjection<0, 4><<<k / 2, 128>>>(input, weight, output, k, m);
            n -= 4;
            input += size_t(4) * m;
            output += size_t(4) * k;
        }
        if (!n) return;
    }
    if (n >= 1 && n <= 8 && k >= 256 && m > 0 && (m & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0 &&
        FastllmCudaRuntimeArch() >= 80) {
        const int grid = (k + 7) / 8;
        auto launchGen = [&](auto rTag) {
            constexpr int R = decltype(rTag)::value;
            if (m == 2048) FastllmGemvBf16Bf16WarpRowsGen<R, 2048><<<grid, 128>>>(input, weight, output, bias, 2048, k);
            else FastllmGemvBf16Bf16WarpRowsGen<R, 0><<<grid, 128>>>(input, weight, output, bias, m, k);
        };
        switch (n) {
            case 1: launchGen(std::integral_constant<int, 1>{}); return;
            case 2: launchGen(std::integral_constant<int, 2>{}); return;
            case 3: launchGen(std::integral_constant<int, 3>{}); return;
            case 4: launchGen(std::integral_constant<int, 4>{}); return;
            case 5: launchGen(std::integral_constant<int, 5>{}); return;
            case 6: launchGen(std::integral_constant<int, 6>{}); return;
            case 7: launchGen(std::integral_constant<int, 7>{}); return;
            case 8: launchGen(std::integral_constant<int, 8>{}); return;
        }
    }
    if (n >= 1 && n <= 8) {
        if (m > 0 && m <= 256 && m % 8 == 0) {
            // Only one warp loads data in these short, aligned projections.
            LaunchFastllmGemmBf16Bf16SmallBatch<32>(input, weight, output, bias, n, m, k);
        } else {
            LaunchFastllmGemmBf16Bf16SmallBatch<256>(input, weight, output, bias, n, m, k);
        }
    } else if (n > 8 && n <= 65535 &&
               n < fastllm::FastllmCudaGetLinearExactBatchThreshold()) {
        // Larger exact batches use independent rows, within grid.y's limit.
        FastllmGemvBf16Bf16Kernel2MultiRow<256, 1>
            <<<dim3(k, n), 256>>>(input, weight, output, bias, m, k);
    } else {
        for (int i = 0; i < n; i++) {
            FastllmGemvBf16Bf16Kernel2MultiRow<256, 1>
                <<<k, 256>>>(input + (size_t)i * m, weight,
                             output + (size_t)i * k, bias, m, k);
        }
    }
}

bool FastllmCudaMatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    // CPU MoE experts can be uploaded to a different GPU on the next request.
    // A cached zero bias belongs to the previous GPU; the bias-free kernel
    // needs no allocation and must not dereference that device's pointer.
    float *cudaBiasData = nullptr;
    if (!bias.dims.empty()) {
        FastllmCudaBF16EnsureBiasOnDevice(weight, bias, k);
        cudaBiasData = (float *)weight.extraCudaData[0];
    }
    float *cudaInput = (float *)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float *)FastllmCudaPrepareOutput(output);

    __nv_bfloat16 *weightPtr = (__nv_bfloat16 *)weight.cudaData;

    if (n < 8) {
        LaunchFastllmGemmFp32Bf16(cudaInput, weightPtr, cudaOutput, cudaBiasData, n, m, k);
    } else {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        __nv_bfloat16 *cudaBf16Input = (__nv_bfloat16 *)FastllmCudaMalloc(n * m * sizeof(__nv_bfloat16));

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2Bf16Kernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaBf16Input, len);

        cublasStatus_t status;
        float h_alpha = 1.0f, h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, weightPtr, AType,
                              m, cudaBf16Input, BType,
                              m, &h_beta,
                              cudaOutput, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));

        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error (MatMulBFloat16).\n");
            throw("cublas error");
            exit(0);
        }

        FastllmCudaFree(cudaBf16Input);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<<n, 256>>>(cudaOutput, (float *)weight.extraCudaData[0], k);
        }
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// FP16 input × BF16 weight -> FP16 output
bool FastllmCudaHalfMatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    // Temporary weight views have no persistent bias cache. Bias-free
    // projections must not allocate zero buffers, especially during capture.
    if (!bias.dims.empty()) {
        FastllmCudaBF16EnsureBiasOnDevice(weight, bias, k);
        FastllmCudaBF16EnsureBiasHalfOnDevice(weight, bias, k);
    }

    half *cudaInput = (half *)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half *)FastllmCudaPrepareOutput(output);
    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half *)weight.extraCudaHalfData[0];
    __nv_bfloat16 *weightPtr = (__nv_bfloat16 *)weight.cudaData;

    bool exactRows = n > 1 &&
        n < fastllm::FastllmCudaGetLinearExactBatchThreshold();
    if (n < 8 || exactRows) {
        LaunchFastllmGemmFp16Bf16(cudaInput, weightPtr, cudaOutput, cudaBiasData, n, m, k);
    } else if (false) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

#ifdef CUDA_NO_TENSOR_CORE
        float *cudaFp32Output = (float *) FastllmCudaMalloc((size_t)n * k * sizeof(float));
        float h_alpha = 1.0, h_beta = 0.0;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
#else
        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
#endif
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        int threadPerBlock = std::min(256, m);

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);
            int chunkLen = kc * m;
            FastllmCudaBF162HalfKernel <<<(chunkLen - 1) / threadPerBlock + 1, threadPerBlock>>>(
                (__nv_bfloat16 *)weight.cudaData + (size_t)kOff * m,
                cudaFp16Weight, chunkLen);
#ifdef CUDA_NO_TENSOR_CORE
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaFp32Output + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaOutput + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif

            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error.\n");
                throw("cublas error");
                exit(0);
            }
        }

#ifdef CUDA_NO_TENSOR_CORE
        int len = n * k;
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp32Output, cudaOutput, len);
        FastllmCudaFree(cudaFp32Output);
#endif
        if (bias.dims.size() > 0) {
            half *cudaBiasData = (half*)weight.extraCudaHalfData[0];
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }

        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        __nv_bfloat16 *cudaBF16Input;
        __nv_bfloat16 *cudaBF16Output;
        cudaBF16Input = (__nv_bfloat16 *) FastllmCudaMalloc(n * m * sizeof(__nv_bfloat16));
        cudaBF16Output = (__nv_bfloat16 *) FastllmCudaMalloc(n * k * sizeof(__nv_bfloat16));
        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaHalf2Bf16Kernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaBF16Input, len);

        float h_alpha = 1.0f, h_beta = 0.0f;
        cudaDataType_t AType = CUDA_R_16BF, BType = CUDA_R_16BF, CType = CUDA_R_16BF, ComputeType = CUDA_R_32F;
        cublasStatus_t status;

        // Tiny output projections otherwise select a severely underfilled
        // BF16 GEMM at eight verification rows. Retain the GEMM path's BF16
        // input/output rounding and post-conversion bias semantics.
        if (n == 8 && k <= 1024) {
            LaunchFastllmGemmBf16Bf16(cudaBF16Input, weightPtr, cudaBF16Output,
                                     nullptr, n, m, k);
            status = CUBLAS_STATUS_SUCCESS;
        } else {
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    k, n, m,
                                    &h_alpha, weightPtr, AType,
                                    m, cudaBF16Input, BType,
                                    m, &h_beta,
                                    cudaBF16Output, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        }
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error.\n");
            throw("cublas error");
            exit(0);
        }

        len = n * k;
        threadPerBlock = std::min(256, len);
        FastllmCudaBF162HalfKernel <<<(len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaBF16Output, cudaOutput, len);

        if (bias.dims.size() > 0) {
            half *cudaBiasData = (half*)weight.extraCudaHalfData[0];
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }

        FastllmCudaFree(cudaBF16Input);
        FastllmCudaFree(cudaBF16Output);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// BF16 input × BF16 weight -> BF16 output
bool FastllmCudaBFloat16PrefillLinear(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output) {
    using namespace fastllm;
    if (input.dataType != BFLOAT16 || weight.dataType != BFLOAT16 ||
        input.dataDevice != CUDA || weight.dataDevice != CUDA || !input.cudaData || !weight.cudaData ||
        input.dataDeviceIds != weight.dataDeviceIds || input.multiDeviceData || weight.multiDeviceData ||
        input.dims.size() != 3 || input.dims[0] != 1 || input.dims[1] <= 0 || weight.dims.size() != 2 ||
        input.strides.size() != 3 || weight.strides.size() != 2 || weight.dims[0] <= 0 || weight.dims[1] <= 0 ||
        input.dims.back() != weight.dims[1] || input.strides[1] != (uint64_t)weight.dims[1] ||
        input.strides[2] != 1 || weight.strides[0] != (uint64_t)weight.dims[1] || weight.strides[1] != 1 ||
        FastllmCudaRuntimeArch() != 120) return false;
    output.dataType = BFLOAT16;
    output.UpdateUnitSize();
    output.Resize({1, input.dims[1], weight.dims[0]});
    output.ToDevice(CUDA, input.dataDeviceIds, false);
    output.Allocate(false);
    return fastllm_bf16_lt::Matmul(input.cudaData, weight.cudaData, output.cudaData,
        input.dims[1], weight.dims[1], weight.dims[0], CUDA_R_16BF, fastllm_bf16_lt::prefillReferenceRows);
}

bool FastllmCudaBFloat16LinearFixedRows(const fastllm::Data &input,
        const fastllm::Data &weight, fastllm::Data &output) {
    auto dense = [](const fastllm::Data &x) {
        return x.dataType == fastllm::BFLOAT16 && x.dataDevice == fastllm::CUDA &&
            x.cudaData && x.dims.size() == 2 && x.strides.size() == 2 &&
            x.dims[0] > 0 && x.dims[1] > 0 && x.strides[1] == 1 &&
            x.strides[0] == (uint64_t)x.dims[1] && !x.multiDeviceData;
    };
    if (!dense(input) || !dense(weight) || !dense(output) ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dataDeviceIds != output.dataDeviceIds ||
        input.dims[1] != weight.dims[1] || output.dims[0] != input.dims[0] ||
        output.dims[1] != weight.dims[0] || input.dims[0] <= 32 || input.dims[0] % 32 ||
        input.dims[1] < 1024 || weight.dims[0] < 1024 || input.dims[1] % 4 || weight.dims[0] % 4 ||
        output.cudaData == input.cudaData || output.cudaData == weight.cudaData ||
        FastllmCudaRuntimeArch() != 90) return false;
    const int rows = input.dims[0], in = input.dims[1], out = weight.dims[0];
    // The shared Lt workspace is bounded at 8 MiB. Larger inputs are covered
    // in 256-row groups, without retaining another per-layer allocation.
    for (int row = 0; row < rows; row += 256)
        if (!fastllm_bf16_lt::Matmul((const uint16_t *)input.cudaData + size_t(row) * in,
                weight.cudaData, (uint16_t *)output.cudaData + size_t(row) * out,
                std::min(256, rows - row), in, out, CUDA_R_16BF, 32)) return false;
    return true;
}

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
template <int RT, int STAGES>
__global__ __launch_bounds__(128)
void FastllmGemmBf16SmallTCKernel(
        const __nv_bfloat16 * __restrict__ A,
        const __nv_bfloat16 * __restrict__ W,
        __nv_bfloat16 * __restrict__ C,
        int N, int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert((RT == 1 || RT == 2 || RT == 4) && STAGES >= 3);
    constexpr int WARPS = 4;
    constexpr int K_SUB = 2;
    constexpr int K_STEP = WARPS * 16 * K_SUB; // 128
    constexpr int RN = RT * 8;
    constexpr int RN_SHIFT = (RT == 4) ? 5 : ((RT == 2) ? 4 : 3);
    constexpr int TILE_ELEMS = 16 * RN;
    constexpr int INFLIGHT = STAGES - 2;
    const int tileId = blockIdx.x;
    const int ctaOut = tileId * 16;
    if (ctaOut >= K) return;

    union SharedBuf {
        struct {
            __align__(16) __nv_bfloat16 sW[STAGES][16][K_STEP];
            __align__(16) __nv_bfloat16 sA[STAGES][RN][K_STEP];
        } stage;
        float sRed[WARPS][16][RN];
    };
    __shared__ SharedBuf smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nSteps = M / K_STEP;
    constexpr int W_VECS = (16 * K_STEP) / 8; // 256
    constexpr int A_VECS = (RN * K_STEP) / 8;
    constexpr int VECS_PER_ROW = K_STEP / 8;  // 16
    auto swz = [](int r, int c) { return c ^ ((r & 7) << 3); };

    auto issue = [&](int stg, int step) {
        const int kBase = step * K_STEP;
#pragma unroll
        for (int idx = tid; idx < W_VECS; idx += 128) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (ctaOut + r < K) {
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sW[stg][r][cs]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(W + size_t(ctaOut + r) * M + kBase + c));
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sW[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int idx = tid; idx < A_VECS; idx += 128) {
            const int r = idx / VECS_PER_ROW;
            const int c = (idx - r * VECS_PER_ROW) * 8;
            const int cs = swz(r, c);
            if (r < N) {
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stage.sA[stg][r][cs]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(A + size_t(r) * M + kBase + c));
            } else {
                *reinterpret_cast<int4 *>(&smem.stage.sA[stg][r][cs]) = {0, 0, 0, 0};
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int preload = min(INFLIGHT, nSteps);
    for (int s = 0; s < preload; ++s) issue(s, s);

    float d0[RT], d1[RT], d2[RT], d3[RT];
#pragma unroll
    for (int nt = 0; nt < RT; ++nt) d0[nt] = d1[nt] = d2[nt] = d3[nt] = 0.f;
    const int wRow = lane & 15, wCol = ((lane >> 4) & 1) * 8;
    const int aRow = lane & 7, aCol = ((lane >> 3) & 1) * 8;

    for (int step = 0; step < nSteps; ++step) {
        const int cur = step % STAGES;
        if (step + preload < nSteps) {
            issue((step + preload) % STAGES, step + preload);
            if constexpr (INFLIGHT == 1) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 2;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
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
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0[nt]), "+f"(d1[nt]), "+f"(d2[nt]), "+f"(d3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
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
    for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
        const int oc = idx >> RN_SHIFT, r = idx & (RN - 1);
        if (r < N && ctaOut + oc < K) {
            float sum = smem.sRed[0][oc][r] + smem.sRed[1][oc][r] +
                        smem.sRed[2][oc][r] + smem.sRed[3][oc][r];
            C[size_t(r) * K + ctaOut + oc] = __float2bfloat16_rn(sum);
        }
    }
#endif
}

static bool TryFastllmCudaBf16SmallTC(
        const __nv_bfloat16 *A, const __nv_bfloat16 *W, __nv_bfloat16 *C,
        int n, int m, int k) {
    if (n < 2 || n > 32 || k < 128 || k > 1024 || (k & 15) != 0 ||
        m < 512 || (m & 127) != 0 || FastllmCudaRuntimeArch() != 120 ||
        ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(W)) & 15) != 0) {
        return false;
    }
    const dim3 grid(k / 16);
    if (n <= 8) {
        FastllmGemmBf16SmallTCKernel<1, 4><<<grid, 128, 0, cudaStreamPerThread>>>(A, W, C, n, m, k);
    } else if (n <= 16) {
        FastllmGemmBf16SmallTCKernel<2, 4><<<grid, 128, 0, cudaStreamPerThread>>>(A, W, C, n, m, k);
    } else {
        FastllmGemmBf16SmallTCKernel<4, 3><<<grid, 128, 0, cudaStreamPerThread>>>(A, W, C, n, m, k);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

bool FastllmCudaBFloat16MatMulBFloat16(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    // Temporary weight views have no persistent bias cache. Bias-free
    // projections must not allocate zero buffers, especially during capture.
    if (!bias.dims.empty()) {
        FastllmCudaBF16EnsureBiasOnDevice(weight, bias, k);
        FastllmCudaBF16EnsureBiasBf16OnDevice(weight, bias, k);
    }

    __nv_bfloat16 *cudaInput = (__nv_bfloat16 *)FastllmCudaPrepareInput(input);
    __nv_bfloat16 *cudaOutput = (__nv_bfloat16 *)FastllmCudaPrepareOutput(output);
    __nv_bfloat16 *cudaBiasData = bias.dims.size() == 0 ? nullptr : (__nv_bfloat16 *)weight.extraCudaData[1];
    __nv_bfloat16 *weightPtr = (__nv_bfloat16 *)weight.cudaData;

    if (n >= 8 && m >= 1024 && FastllmCudaNvfp4Scope::IsBatched() &&
        FastllmCudaRuntimeArch() == 120) {
        for (int row = 0; row < n; row += 8) {
            const int rows = std::min(8, n - row);
            auto *x = cudaInput + size_t(row) * m;
            auto *y = cudaOutput + size_t(row) * k;
            if (rows == 8 && m == 4096 && k >= 65536 && k % 2 == 0 && !cudaBiasData) {
                FastllmBf16ExactProjection<4096, 8><<<k / 2, 128>>>(x, weightPtr, y, k);
            } else {
                LaunchFastllmGemmBf16Bf16SmallBatch<256>(x, weightPtr, y, cudaBiasData, rows, m, k);
            }
        }
    } else if (n < 8) {
        // Wide Hopper BF16 projections use FP32-accumulating Lt, including batched
        // decode/verify. The exact-row policy still applies to FP32 routers;
        // BF16 results may differ in rounding from the GEMV reduction tree.
        // Narrow projections are faster with GEMV. Preserve its fused bias
        // rounding and the unwarmed/unsupported fallbacks as well.
        // A single 4096-wide row with at most 2048 outputs is faster with the
        // native GEMV; Lt's split-K launch/reduction overhead dominates here.
        // Wide SM103 heads also benefit from Lt at three through seven rows.
        const int arch = FastllmCudaRuntimeArch();
        bool handled = false;
#ifdef FASTLLM_ENABLE_NAIVE_DENSE_SM90
        if (arch == 90 && bias.dims.empty()) {
            handled = fastllm::FastllmCudaSm90StreamKBf16Gemm(
                cudaInput, weightPtr, cudaOutput, n, m, k, cudaStreamPerThread);
        }
#endif
        const bool useLt = n > 0 && m >= 1024 && k >= 1024 &&
            !(n == 1 && m == 4096 && k <= 2048) && bias.dims.empty() &&
            (arch == 90 || (arch == 103 && n >= 3 && m >= 4096 && k >= 16384));
        if (!handled && (!useLt || !fastllm_bf16_lt::Matmul(cudaInput, weightPtr, cudaOutput, n, m, k))) {
            LaunchFastllmGemmBf16Bf16(cudaInput, weightPtr, cudaOutput, cudaBiasData, n, m, k);
        }
    } else if (n == 8 && m > 0 && (m & 7) == 0 &&
               (m <= 256 || (FastllmCudaRuntimeArch() >= 90 && k >= 256 && k <= 8192 &&
                             ((reinterpret_cast<uintptr_t>(cudaInput) | reinterpret_cast<uintptr_t>(weightPtr)) & 15) == 0))) {
        LaunchFastllmGemmBf16Bf16(cudaInput, weightPtr, cudaOutput, nullptr, n, m, k);
        // Match the GEMM branch: round the dot product before adding bias.
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<<n, 256>>>(cudaOutput, cudaBiasData, k);
        }
    } else {
        // Warm the fallback handle before a later graph capture can miss the
        // Lt cache. Handle/workspace creation during capture is not safe.
        auto fastllmCublasHandle = getFastllmCublasHandle();
        // Small batches use a cached Lt algorithm; unsupported shapes retain
        // GemmEx. Both paths accumulate in FP32 and round to BF16 before bias.
        bool handled = FastllmCudaHybridBf16Gemm(cudaInput, weightPtr, cudaOutput,
                n, m, k, k, fastllmCublasHandle);
#ifdef FASTLLM_ENABLE_NAIVE_DENSE_SM90
        if (!handled) {
            cudaStream_t stream = cudaStreamPerThread;
            cublasGetStream(fastllmCublasHandle, &stream);
            handled = fastllm::FastllmCudaSm90StreamKBf16Gemm(
                cudaInput, weightPtr, cudaOutput, n, m, k, stream);
        }
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
        if (!handled && bias.dims.empty()) {
            handled = TryFastllmCudaBf16SmallTC(cudaInput, weightPtr, cudaOutput, n, m, k);
        }
#endif
        if (!handled &&
            !fastllm_bf16_lt::Matmul(cudaInput, weightPtr, cudaOutput, n, m, k)) {
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t status = cublasGemmEx(fastllmCublasHandle,
                CUBLAS_OP_T, CUBLAS_OP_N, k, n, m,
                &alpha, weightPtr, CUDA_R_16BF, m,
                cudaInput, CUDA_R_16BF, m, &beta,
                cudaOutput, CUDA_R_16BF, k, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error (BFloat16MatMulBFloat16).\n");
                throw("cublas error");
            }
        }

        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<<n, 256>>>(cudaOutput, cudaBiasData, k);
        }
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// BF16 input × FP32 weight -> BF16 output
bool FastllmCudaBFloat16MatMulFloat32(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaBF16EnsureBiasOnDevice(weight, bias, k);

    float *cudaBiasData = (float *)weight.extraCudaData[0];
    float *cudaInput = (float *)FastllmCudaMalloc(input.Count(0) * sizeof(float));
    float *cudaOutput = (float *)FastllmCudaMalloc(output.Count(0) * sizeof(float));
    int inputLen = input.Count(0);
    FastllmCudaBF162FloatKernel <<< (inputLen - 1) / 256 + 1, 256 >>>((uint16_t *)input.cudaData, cudaInput, inputLen);

    if (n > 1) {
        float h_alpha = 1.0f, h_beta = 0.0f;
        auto fastllmCublasHandle = getFastllmCublasHandle();
        cudaDataType_t AType = CUDA_R_32F, BType = CUDA_R_32F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
        cublasStatus_t status;

        status = cublasGemmEx(fastllmCublasHandle,
                              CUBLAS_OP_T, CUBLAS_OP_N,
                              k, n, m,
                              &h_alpha, weight.cudaData, AType,
                              m, cudaInput, BType,
                              m, &h_beta,
                              cudaOutput, CType,
                              k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas error.\n");
            throw("cublas error");
            FastllmCudaFree(cudaInput);
            FastllmCudaFree(cudaOutput);
            exit(0);
        }

        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, (float *)weight.extraCudaData[0], k);
        }
    } else {
        FastllmGemvFp32Fp32KernelForBf16<256, 1> <<< k, 256 >>>(cudaInput, (float *)weight.cudaData, cudaOutput, cudaBiasData, m, k);
    }

    int outputLen = output.Count(0);
    FastllmCudaFloat2Bf16Kernel <<< (outputLen - 1) / 256 + 1, 256 >>>(cudaOutput, (__nv_bfloat16 *)output.cudaData, outputLen);
    FastllmCudaFree(cudaInput);
    FastllmCudaFree(cudaOutput);
    DeviceSync();
    return true;
}

namespace {
__global__ void FastllmCompactBFloat16ExactKernel(const float *input, uint16_t *output,
                                                uint64_t count, int *inexact) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t bits = __float_as_uint(input[i]);
    output[i] = bits >> 16;
    if ((bits & 0xffffu) || !isfinite(input[i])) atomicExch(inexact, 1);
}
}

bool FastllmCudaTryCompactBFloat16Weight(const fastllm::Data &source, fastllm::Data &compact) {
    if (source.dataDevice != fastllm::DataDevice::CUDA || !source.cudaData || source.dims.size() != 2 ||
        source.dataType != fastllm::DataType::FLOAT32 || source.dims[0] <= 0 || source.dims[1] <= 0 || source.multiDeviceData ||
        FastllmCudaGraphIsCapturingFast() || FastllmCudaRuntimeArch() < 80) return false;
    compact.dataType = fastllm::DataType::BFLOAT16; compact.UpdateUnitSize(); compact.Resize(source.dims);
    compact.ToDevice(fastllm::DataDevice::CUDA, source.dataDeviceIds, false); compact.Allocate(false);
    int *flag = (int*)FastllmCudaMalloc(sizeof(int));
    FastllmCudaMemset0(flag, sizeof(int));
    FastllmCompactBFloat16ExactKernel<<<(source.Count(0) + 255) / 256, 256>>>(
        (const float*)source.cudaData, (uint16_t*)compact.cudaData, source.Count(0), flag);
    int inexact = 1;
    FastllmCudaCopyFromDeviceToHost(&inexact, flag, sizeof(int)); FastllmCudaFree(flag);
    return inexact == 0;
}

bool FastllmCudaBFloat16LinearFloat32(const fastllm::Data &input, const fastllm::Data &weight,
                                     fastllm::Data &output) {
    if (input.dataType != fastllm::DataType::BFLOAT16 || weight.dataType != fastllm::DataType::BFLOAT16 ||
        input.dataDevice != fastllm::DataDevice::CUDA || weight.dataDevice != fastllm::DataDevice::CUDA ||
        !input.cudaData || !weight.cudaData || input.multiDeviceData || weight.multiDeviceData ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dims.empty() || weight.dims.size() != 2 ||
        input.dims.back() <= 0 ||
        input.dims.back() != weight.dims[1] || FastllmCudaRuntimeArch() < 80) return false;
    const int m = input.dims.back(), n = input.Count(0) / m, k = weight.dims[0];
    if (m <= 0 || n <= 0 || k <= 0) return false;
    auto dims = input.dims; dims.back() = k;
    output.dataType = fastllm::DataType::FLOAT32; output.UpdateUnitSize(); output.Resize(dims);
    output.ToDevice(fastllm::DataDevice::CUDA, input.dataDeviceIds, false); output.Allocate(false);
    float alpha = 1.f, beta = 0.f;
    const auto status = cublasGemmEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N, k, n, m,
        &alpha, weight.cudaData, CUDA_R_16BF, m, input.cudaData, CUDA_R_16BF, m,
        &beta, output.cudaData, CUDA_R_32F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("BF16 linear with FP32 output failed");
    return true;
}

bool FastllmCudaTryPackBFloat16Weights(const fastllm::Data &first,
        const fastllm::Data *second, fastllm::Data &packed) {
    using namespace fastllm;
    if (FastllmCudaGraphIsCapturing() || FastllmCudaRuntimeArch() < 80 ||
        &packed == &first || &packed == second || packed.isFake || packed.multiDeviceData)
        return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *w : {&first, second}) {
        if (!w) continue;
        if (w->dataType != FLOAT32 || w->dataDevice != CUDA || !w->cudaData ||
            w->multiDeviceData || w->dims.size() != 2 || w->dims[0] <= 0 || w->dims[1] <= 0 ||
            w->dataDeviceIds != std::vector<int>{device} || w->IsRepacked ||
            (packed.cudaData && packed.cudaData == w->cudaData) ||
            (second && w->dims[1] != first.dims[1])) return false;
    }
    const int64_t rows = (int64_t)first.dims[0] + (second ? second->dims[0] : 0);
    if (rows > std::numeric_limits<int>::max()) return false;
    packed.dataType = BFLOAT16; packed.UpdateUnitSize();
    packed.Resize({(int)rows, first.dims[1]});
    packed.ToDevice(CUDA, std::vector<int>{device}, false); packed.Allocate(false);
    int *flag = (int*)FastllmCudaMalloc(sizeof(int));
    FastllmCudaMemset0(flag, sizeof(int));
    uint64_t offset = 0;
    for (const Data *w : {&first, second}) {
        if (!w) continue;
        FastllmCompactBFloat16ExactKernel<<<(w->Count(0) + 255) / 256, 256>>>(
            (const float*)w->cudaData, (uint16_t*)packed.cudaData + offset, w->Count(0), flag);
        offset += w->Count(0);
    }
    int inexact = 1;
    FastllmCudaCopyFromDeviceToHost(&inexact, flag, sizeof(int));
    FastllmCudaFree(flag);
    return inexact == 0;
}

namespace {
__global__ void FastllmSplitLinearFloat32Kernel(const float *input, float *first,
        float *second, uint64_t count, int firstWidth, int width) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int col = i % width;
    const uint64_t row = i / width;
    if (col < firstWidth) first[row * firstWidth + col] = input[i];
    else second[row * (width - firstWidth) + col - firstWidth] = input[i];
}
}

bool FastllmCudaBFloat16LinearPairFloat32(const fastllm::Data &input,
        const fastllm::Data &packed, int firstWidth, fastllm::Data &first,
        fastllm::Data &second, fastllm::Data &scratch) {
    using namespace fastllm;
    if (packed.dims.size() != 2 || firstWidth <= 0 || firstWidth >= packed.dims[0] ||
        input.dims.empty() || input.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} ||
        &first == &second || &first == &scratch || &second == &scratch)
        return false;
    for (const Data *out : {&first, &second, &scratch})
        if (out == &input || out == &packed || out->multiDeviceData || out->isFake ||
            (out->cudaData && (out->cudaData == input.cudaData || out->cudaData == packed.cudaData)))
            return false;
    if ((first.cudaData && (first.cudaData == second.cudaData || first.cudaData == scratch.cudaData)) ||
        (second.cudaData && second.cudaData == scratch.cudaData)) return false;
    // Validate and submit the GEMM before the split. No intermediate BF16 rounding.
    if (!FastllmCudaBFloat16LinearFloat32(input, packed, scratch)) return false;
    const int width = packed.dims[0];
    for (Data *out : {&first, &second}) {
        auto dims = input.dims; dims.back() = out == &first ? firstWidth : width - firstWidth;
        out->dataType = FLOAT32; out->UpdateUnitSize(); out->Resize(dims);
        out->ToDevice(CUDA, input.dataDeviceIds, false); out->Allocate(false);
    }
    FastllmSplitLinearFloat32Kernel<<<(scratch.Count(0) + 255) / 256, 256>>>(
        (const float*)scratch.cudaData, (float*)first.cudaData, (float*)second.cudaData,
        scratch.Count(0), firstWidth, width);
    return true;
}
