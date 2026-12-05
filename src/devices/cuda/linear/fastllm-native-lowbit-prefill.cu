#include <optional>
#include <type_traits>
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "fastllm-native-lowbit-prefill.cuh"
#include "fastllm-nvfp4-scale-layout.cuh"
#ifdef FASTLLM_NATIVE_PREFILL_SM120
#include "fastllm-native-nvfp4-tma.cuh"
#endif
#include <limits>
#include <climits>
#if CUDART_VERSION >= 12080
#ifndef CUDA_NO_TENSOR_CORE
#include "fastllm-compact-nvfp4-gemv.cuh"
#endif
#include <cstdio>
#include <cstdlib>
#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

// Optional activation quantization. Decode retains its existing weight-only path.
namespace fastllm_native_prefill {
void CheckCuda(cudaError_t error, const char *operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool hasRouterTile = false;
    bool valid = false, tuned = false;
    std::vector<cublasLtMatmulAlgo_t> candidates;
    ~Plan() {
        if (op)
            cublasLtMatmulDescDestroy(op);
        if (a)
            cublasLtMatrixLayoutDestroy(a);
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
    }
};
struct State {
    std::mutex mutex;
#ifdef FASTLLM_NATIVE_PREFILL_SM120
    int narrowProjectionSms = -1;
#endif
    cublasLtHandle_t handle = nullptr;
    void *workspace = nullptr;
    uint8_t *scratch = nullptr;
    cudaEvent_t ready = nullptr;
    static constexpr size_t workspaceBytes = 32ull << 20, capacity = 384ull << 20;
    std::map<std::tuple<int, int, int, int, cudaDataType_t>, std::unique_ptr<Plan>> plans;
};
inline State *GetState(bool initialize = true, bool borrowed = false) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return nullptr;
    static std::mutex mutex;
    static std::map<int, std::unique_ptr<State>> states;
    State *s;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialize && !borrowed && states.find(dev) == states.end()) return nullptr;
        auto &v = states[dev];
        if (!v)
            v = std::make_unique<State>();
        s = v.get();
    }
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->workspace || (borrowed && s->handle))
        return s;
    if (!borrowed && (!initialize || !FastllmCudaGetNcclForceSync()))
        return nullptr;
    if (!s->handle) {
        if (FastllmCudaGraphIsCapturingFast()) return nullptr;
        if (cublasLtCreate(&s->handle) != CUBLAS_STATUS_SUCCESS) return nullptr;
        if (cudaEventCreateWithFlags(&s->ready, cudaEventDisableTiming) != cudaSuccess) {
            cublasLtDestroy(s->handle);
            s->handle = nullptr;
            return nullptr;
        }
        CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native prefill init event");
    }
    // The router can lend its existing MoE arena. Only the quantized projection
    // warmup may reserve a persistent device allocation before KV sizing.
    if (borrowed) return s;
    if (cudaMalloc(&s->workspace, State::workspaceBytes + State::capacity) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    s->scratch = static_cast<uint8_t *>(s->workspace) + State::workspaceBytes;
    return s;
}
// A different output tile may improve FP32 throughput without changing its
// K partition or reduction order. Keep all other algorithm settings fixed.
inline bool SameReduction(const cublasLtMatmulAlgo_t &a, const cublasLtMatmulAlgo_t &b) {
    for (auto attribute : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_STAGES_ID,
            CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION}) {
        int x = -1, y = -2; size_t written = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&a, attribute, &x, sizeof(x), &written) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigGetAttribute(&b, attribute, &y, sizeof(y), &written) != CUBLAS_STATUS_SUCCESS ||
            x != y) return false;
    }
    return true;
}
inline Plan *GetPlan(State &s, int bits, int M, int N, int K, cudaDataType_t outputType = CUDA_R_32F,
                     const uint8_t *weightScales = nullptr, const uint8_t *inputScales = nullptr) {
    auto key = std::make_tuple(bits, M, N, K, outputType);
    auto found = s.plans.find(key);
    if (found != s.plans.end())
        return found->second->valid ? found->second.get() : nullptr;
    auto ptr = std::make_unique<Plan>();
    Plan *p = ptr.get();
    s.plans.emplace(key, std::move(ptr));
    if (cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    cublasOperation_t trans = CUBLAS_OP_T;
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) !=
        CUBLAS_STATUS_SUCCESS)
        return nullptr;
    if (bits == 4) {
        auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) !=
                CUBLAS_STATUS_SUCCESS)
            return nullptr;
    }
    if (bits == 4) {
        if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &weightScales, sizeof(weightScales)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &inputScales, sizeof(inputScales)) !=
                CUBLAS_STATUS_SUCCESS)
            return nullptr;
    }
    auto type = bits == 32 ? CUDA_R_32F : bits == 8 ? CUDA_R_8F_E4M3 : CUDA_R_4F_E2M1;
    if (cublasLtMatrixLayoutCreate(&p->a, type, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p->b, type, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p->c, outputType, N, M, N) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    size_t bytes = State::workspaceBytes;
    auto status = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
                                                       sizeof(bytes));
    cublasLtMatmulHeuristicResult_t h[8];
    int count = 0;
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatmulAlgoGetHeuristic(s.handle, p->op, p->a, p->b, p->c, p->c, pref, 8, h, &count);
    cublasLtMatmulPreferenceDestroy(pref);
    if (status != CUBLAS_STATUS_SUCCESS || count == 0)
        return nullptr;
    for (int i = 0; i < count; i++)
        if (h[i].state == CUBLAS_STATUS_SUCCESS &&
            (bits != 32 || p->candidates.empty() || SameReduction(p->candidates.front(), h[i].algo)))
            p->candidates.push_back(h[i].algo);
    if (p->candidates.empty())
        return nullptr;
    p->algo = p->candidates.front();
    if (bits == 32 && N == 256 && K == 4096) {
        // The default 128x128 tile can leave a partial wave on Hopper for
        // narrow gates. Only change the output tile; preserve the FP32 kernel,
        // split-K count, reduction scheme and every other algorithm setting.
        int device = 0, sms = 0, tile = 0;
        size_t written = 0;
        const int64_t blocks = (int64_t)((N + 127) / 128) * ((M + 127) / 128);
        auto candidate = p->algo;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            blocks * 3 >= sms && blocks <= sms &&
            cublasLtMatmulAlgoConfigGetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_TILE_ID,
                &tile, sizeof(tile), &written) == CUBLAS_STATUS_SUCCESS && tile == CUBLASLT_MATMUL_TILE_128x128) {
            tile = CUBLASLT_MATMUL_TILE_128x64;
            cublasLtMatmulHeuristicResult_t check{};
            if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoCheck(s.handle, p->op, p->a, p->b, p->c, p->c, &candidate, &check) ==
                    CUBLAS_STATUS_SUCCESS && check.state == CUBLAS_STATUS_SUCCESS &&
                check.workspaceSize <= State::workspaceBytes) {
                p->algo = candidate;
                p->hasRouterTile = true;
            }
        }
    }
    p->valid = true;
    return p;
}
inline void Tune(State &s, Plan &p, const void *a, const void *b, void *c, void *workspace = nullptr) {
    if (p.tuned)
        return;
    p.tuned = true;
    cudaEvent_t begin = nullptr, end = nullptr;
    if (cudaEventCreate(&begin) != cudaSuccess)
        return;
    if (cudaEventCreate(&end) != cudaSuccess) {
        cudaEventDestroy(begin);
        return;
    }
    float best = 1.e30f, alpha = 1, beta = 0;
    for (auto &candidate : p.candidates) {
        auto run = [&]() {
            return cublasLtMatmul(s.handle, p.op, &alpha, a, p.a, b, p.b, &beta, c, p.c, c, p.c, &candidate,
                                  workspace ? workspace : s.workspace, State::workspaceBytes, cudaStreamPerThread);
        };
        if (run() != CUBLAS_STATUS_SUCCESS)
            continue;
        CheckCuda(cudaEventRecord(begin, cudaStreamPerThread), "native prefill benchmark start");
        bool ok = true;
        for (int i = 0; i < 3; i++)
            if (run() != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
        CheckCuda(cudaEventRecord(end, cudaStreamPerThread), "native prefill benchmark end");
        CheckCuda(cudaEventSynchronize(end), "native prefill algorithm benchmark");
        float ms = 0;
        cudaEventElapsedTime(&ms, begin, end);
        if (ok && ms < best) {
            best = ms;
            p.algo = candidate;
        }
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    if (best == 1.e30f)
        p.valid = false;
}
bool Fp32(const float *input, const float *weight, float *output, int M, int N, int K,
          void *arena, size_t arenaBytes) {
    if (FastllmCudaRuntimeArch() != 90 || M < 128 || N <= 0 || K <= 0 || N % 16 || K % 16 ||
        !input || !weight || !output || uintptr_t(input) % 16 || uintptr_t(weight) % 16 ||
        uintptr_t(output) % 16 || FastllmCudaGraphIsCapturingFast()) return false;
    // Either workspace already exists; never reserve GPU memory here.
    const bool borrowed = arena && uintptr_t(arena) % 256 == 0 && arenaBytes >= State::workspaceBytes;
    State *s = GetState(false, borrowed);
    if (!s) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    // In a serving workload each ragged prefill can have a new M. A model
    // lending its MoE arena only needs plans for the current/recent forwards.
    if (!s->workspace && s->plans.size() >= 64 && !s->plans.count(std::make_tuple(32, M, N, K, CUDA_R_32F)))
        s->plans.clear();
    Plan *p = GetPlan(*s, 32, M, N, K);
    if (!p) return false;
    // An unsupported tile on a model without a native arena retains its
    // original cuBLAS dispatch. No autotuning on the borrowed path.
    if (!s->workspace && !p->hasRouterTile) return false;
    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, s->ready, 0), "FP32 prefill scratch dependency");
    if (!p->hasRouterTile) Tune(*s, *p, weight, input, output);
    const float alpha = 1, beta = 0;
    bool ok = p->valid && cublasLtMatmul(s->handle, p->op, &alpha, weight, p->a, input, p->b,
        &beta, output, p->c, output, p->c, &p->algo, borrowed ? arena : s->workspace, State::workspaceBytes,
        cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
    CheckCuda(cudaGetLastError(), "FP32 prefill output");
    CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "FP32 prefill completion");
    return ok;
}
__device__ inline float RowMax(float value) {
    for (int d = 16; d; d >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, d));
    __shared__ float warp[8];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (!lane)
        warp[w] = value;
    __syncthreads();
    value = threadIdx.x < 8 ? warp[lane] : 0;
    for (int d = 16; d; d >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, d));
    if (!threadIdx.x)
        warp[0] = value;
    __syncthreads();
    return warp[0];
}
template <bool Compensate>
__device__ __forceinline__ void QuantizeFp8Row(const half *input, uint8_t *output, float *scales, int K, uint8_t *residual) {
    int row = blockIdx.x, t = threadIdx.x;
    float maxv = 0;
    const half2 *source = reinterpret_cast<const half2 *>(input + size_t(row) * K);
    for (int k = t; k < K / 2; k += 256) {
        float2 v = __half22float2(source[k]);
        maxv = fmaxf(maxv, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    float scale = fmaxf(RowMax(maxv) / 448.f, 1.e-12f);
    if (!t)
        scales[row] = scale;
    for (int k = t; k < K / 2; k += 256) {
        float2 v = __half22float2(source[k]);
        const float2 normalized = make_float2(v.x / scale, v.y / scale);
        const auto packed = __nv_cvt_float2_to_fp8x2(normalized, __NV_SATFINITE, __NV_E4M3);
        const size_t index = size_t(row) * (K / 2) + k;
        reinterpret_cast<uint16_t *>(output)[index] = packed;
        if constexpr (Compensate) {
            const half2 rounded = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
            const float2 high = __half22float2(rounded);
            reinterpret_cast<uint16_t *>(residual)[index] = __nv_cvt_float2_to_fp8x2(
                make_float2((normalized.x - high.x) * 16, (normalized.y - high.y) * 16),
                __NV_SATFINITE, __NV_E4M3);
        }
    }
}
static __global__ void QuantFp8(const half *input, uint8_t *output, float *scales, int k) {
    QuantizeFp8Row<false>(input, output, scales, k, nullptr);
}
static __global__ void SplitFp8(const half *input, uint8_t *output, float *scales, int k, uint8_t *residual) {
    QuantizeFp8Row<true>(input, output, scales, k, residual);
}
// The two products share the final logits buffer. The low component was
// multiplied by 16 before quantization so that it retains its mantissa bits.
__global__ void ScaleRoundedLogits(float *output, const float *xs, const float *ws, int channels) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (col >= channels) return;
    auto row = reinterpret_cast<float4 *>(output + size_t(blockIdx.y) * channels);
    float4 v = row[col / 4];
    const float4 w = reinterpret_cast<const float4 *>(ws)[col / 4];
    const float scale = xs[blockIdx.y];
    const float2 lo = __half22float2(__floats2half2_rn(v.x * scale * w.x, v.y * scale * w.y));
    const float2 hi = __half22float2(__floats2half2_rn(v.z * scale * w.z, v.w * scale * w.w));
    row[col / 4] = make_float4(lo.x, lo.y, hi.x, hi.y);
}
static __device__ __forceinline__ half2 GateTimesUp(half2 gate, half2 up) {
    const half2 one = __float2half2_rn(1.f);
    return __hmul2(__h2div(gate, __hadd2(one, h2exp(__hneg2(gate)))), up);
}
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
struct alignas(16) GatePack { half2 pairs[4]; };

static __global__ void SwiGLUFromScaledHalf(const GatePack *gateUp, GatePack *output, int packsPerHalf) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= packsPerHalf) return;
    const size_t base = size_t(blockIdx.y) * 2 * packsPerHalf + col;
    const GatePack gate = gateUp[base], up = gateUp[base + packsPerHalf];
    GatePack result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) result.pairs[i] = GateTimesUp(gate.pairs[i], up.pairs[i]);
    output[size_t(blockIdx.y) * packsPerHalf + col] = result;
}
#endif
template <int Mode>
static __global__ void ScaleOutput(const float *input, half *output, const float *xs, const float *ws,
                                   const half *bias, int M, int N) {
    int width = Mode == 1 ? N / 2 : N, row = blockIdx.y, n = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (n >= width)
        return;
    size_t i = size_t(row) * width + n;
    float4 v = *reinterpret_cast<const float4 *>(input + size_t(row) * N + n);
    float4 w = *reinterpret_cast<const float4 *>(ws + n);
    float x = xs[row];
    half2 lo = __floats2half2_rn(v.x * x * w.x, v.y * x * w.y),
          hi = __floats2half2_rn(v.z * x * w.z, v.w * x * w.w);
    if (bias) {
        lo = __hadd2(lo, *reinterpret_cast<const half2 *>(bias + n));
        hi = __hadd2(hi, *reinterpret_cast<const half2 *>(bias + n + 2));
    }
    if constexpr (Mode == 1) {
        float4 u = *reinterpret_cast<const float4 *>(input + size_t(row) * N + n + width);
        float4 uw = *reinterpret_cast<const float4 *>(ws + n + width);
        half2 ul = __floats2half2_rn(u.x * x * uw.x, u.y * x * uw.y),
              uh = __floats2half2_rn(u.z * x * uw.z, u.w * x * uw.w);
        if (bias) {
            ul = __hadd2(ul, *reinterpret_cast<const half2 *>(bias + n + width));
            uh = __hadd2(uh, *reinterpret_cast<const half2 *>(bias + n + width + 2));
        }
        lo = GateTimesUp(lo, ul);
        hi = GateTimesUp(hi, uh);
    } else if constexpr (Mode == 2) {
        lo = __hadd2(*reinterpret_cast<const half2 *>(output + i), lo);
        hi = __hadd2(*reinterpret_cast<const half2 *>(output + i + 2), hi);
    }
    *reinterpret_cast<half2 *>(output + i) = lo;
    *reinterpret_cast<half2 *>(output + i + 2) = hi;
}
// Captures cannot share the eager arena: the host mutex is not held at replay.
struct ProjectionArena {
    uint8_t *scratch;
    void *workspace;
    void *allocation = nullptr;
    ProjectionArena(State &state, size_t bytes, bool captured, size_t workBytes = State::workspaceBytes) :
        scratch(state.scratch), workspace(state.workspace) {
        if (captured || FastllmCudaGraphPreparationActive()) {
            allocation = FastllmCudaMalloc(workBytes + bytes);
            if (!allocation) throw std::bad_alloc();
            workspace = allocation;
            scratch = static_cast<uint8_t *>(allocation) + workBytes;
        } else {
            CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, state.ready, 0), "projection scratch dependency");
        }
    }
    ~ProjectionArena() { if (allocation) FastllmCudaFree(allocation); }
};
bool Fp8(const half *input, const uint8_t *weight, const float *scales, const half *bias, half *output, int M,
         int N, int K, int mode) {
    if (!LinearPrefillEnabled(8, M, N, K) || !Supported(8) || !input || !weight || !scales ||
        !output || N <= 0 || K <= 0 || mode < 0 || mode > 2 || uintptr_t(weight) % 16 || uintptr_t(input) % 4)
        return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess) return false;
    const bool captured = capture != cudaStreamCaptureStatusNone;
    if (captured && !FastllmCudaGraphMemoryPoolActive()) return false;
    State *s = GetState(!captured, captured || FastllmCudaGraphPreparationActive());
    if (!s || M < 16 || M > 4096 || N % 16 || K % 16 || uintptr_t(output) % 4 || uintptr_t(scales) % 16 ||
        (bias && uintptr_t(bias) % 4))
        return false;
    const size_t qbytes = (size_t(M) * K + 255) & ~size_t(255), sbytes = (size_t(M) * 4 + 255) & ~size_t(255),
                 outbytes = size_t(M) * N * 4;
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
    const size_t scaledBytes = qbytes + sbytes + (mode == 1 ? size_t(M) * N * sizeof(half) : 0);
    if ((mode == 0 || mode == 1) && !bias && M >= 128 && N >= K && M % 4 == 0 && K % 128 == 0 &&
        N % 128 == 0 && uintptr_t(output) % 16 == 0 && scaledBytes <= State::capacity &&
        FastllmCudaRuntimeArch() == 120) {
        const int device = FastllmCudaGetDevice();
        int sms;
        CheckCuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "FP8 scaled GEMM SM count");
        std::lock_guard<std::mutex> lock(s->mutex);
        ProjectionArena arena(*s, scaledBytes, captured, 0);
        float *xs = reinterpret_cast<float *>(arena.scratch + qbytes);
        half *scaled = mode == 1 ? reinterpret_cast<half *>(arena.scratch + qbytes + sbytes) : output;
        QuantFp8<<<M, 256, 0, cudaStreamPerThread>>>(input, arena.scratch, xs, K);
        CheckCuda(cudaGetLastError(), "FP8 scaled GEMM quantize");
        const bool projected = Fp8ScaledHalfSm120(arena.scratch, weight, xs, scales, scaled, M, N, K,
                                                  device, sms, cudaStreamPerThread);
        if (projected && mode == 1) {
            const int packs = N / 16;  // 8 FP16 values per pack in each half
            SwiGLUFromScaledHalf<<<dim3((packs + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const GatePack *>(scaled), reinterpret_cast<GatePack *>(output), packs);
            CheckCuda(cudaGetLastError(), "FP8 scaled GEMM SwiGLU");
        }
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "FP8 scaled GEMM completion");
        if (projected) return true;
    }
#endif
    if (qbytes + sbytes + outbytes > State::capacity) {
        // Row scales are independent. Split a wide, opt-in W8A8 projection
        // along the activation rows, leaving the FP8 matrix untouched.
        const size_t bytesPerRow = size_t(K) + sizeof(float) + size_t(N) * sizeof(float);
        int tile = int((State::capacity - 512) / bytesPerRow / 32) * 32;
        if (mode != 0 || tile < 32 || M < 64) return false;
        for (int row = 0; row < M;) {
            int count = std::min(tile, M - row);
            if (M - row > count && M - row - count < 32) count = M - row - 32;
            if (!Fp8(input + size_t(row) * K, weight, scales, bias,
                     output + size_t(row) * N, count, N, K, mode)) return false;
            row += count;
        }
        return true;
    }
    std::lock_guard<std::mutex> lock(s->mutex);
    if (captured && !s->plans.count({8, M, N, K, CUDA_R_32F})) return false;
    Plan *p = GetPlan(*s, 8, M, N, K);
    if (!p)
        return false;
    ProjectionArena arena(*s, qbytes + sbytes + outbytes, captured);
    uint8_t *q = arena.scratch;
    float *xs = reinterpret_cast<float *>(q + qbytes), *tmp = reinterpret_cast<float *>(q + qbytes + sbytes);
    QuantFp8<<<M, 256, 0, cudaStreamPerThread>>>(input, q, xs, K);
    CheckCuda(cudaGetLastError(), "native FP8 quantize");
    if (!captured) Tune(*s, *p, weight, q, tmp, arena.workspace);
    if (!p->valid) {
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP8 fallback event");
        return false;
    }
    const float alpha = 1, beta = 0;
    auto status = cublasLtMatmul(s->handle, p->op, &alpha, weight, p->a, q, p->b, &beta, tmp, p->c, tmp, p->c,
                                 &p->algo, arena.workspace, State::workspaceBytes, cudaStreamPerThread);
    if (status == CUBLAS_STATUS_SUCCESS) {
        if (mode == 1)
            ScaleOutput<1><<<dim3((N / 2 + 1023) / 1024, M), 256, 0, cudaStreamPerThread>>>(
                tmp, output, xs, scales, bias, M, N);
        else if (mode == 2)
            ScaleOutput<2><<<dim3((N + 1023) / 1024, M), 256, 0, cudaStreamPerThread>>>(tmp, output, xs,
                                                                                        scales, bias, M, N);
        else
            ScaleOutput<0><<<dim3((N + 1023) / 1024, M), 256, 0, cudaStreamPerThread>>>(tmp, output, xs,
                                                                                        scales, bias, M, N);
    }
    CheckCuda(cudaGetLastError(), "native prefill output");
    if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native prefill completion event");
    return status == CUBLAS_STATUS_SUCCESS;
}
// Repack existing per-channel weights without changing their values/scales.
// This bounded scratch shares the existing prefill arena; no weight cache or
// allocations are added after serving warmup.
__global__ void UnpackFp8Channels(const uint8_t *source, uint8_t *weight,
                                 float *scales, int N, int K) {
    const int row = blockIdx.x;
    const auto *input = reinterpret_cast<const unsigned *>(source + size_t(row) * (K + 4));
    auto *output = reinterpret_cast<uint4 *>(weight + size_t(row) * K);
    // Packed rows are only four-byte aligned. Keep scalar source loads, but
    // write four words together into the aligned GEMM buffer.
    for (int i = threadIdx.x; i < K / 16; i += blockDim.x)
        output[i] = make_uint4(input[i * 4], input[i * 4 + 1], input[i * 4 + 2], input[i * 4 + 3]);
    if (!threadIdx.x) scales[row] = *(const float *)(source + size_t(row) * (K + 4) + K);
}
__global__ void QuantFp8BFloat16(const __nv_bfloat16 *input, uint8_t *output, float *scales, int K) {
    const int row = blockIdx.x, t = threadIdx.x;
    const auto *source = reinterpret_cast<const __nv_bfloat162 *>(input + size_t(row) * K);
    auto *target = reinterpret_cast<uint16_t *>(output + size_t(row) * K);
    float maxv = 0;
    for (int col = t; col < K / 2; col += 256) {
        const float2 v = __bfloat1622float2(source[col]);
        maxv = fmaxf(maxv, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    float scale = fmaxf(RowMax(maxv) / 448.f, 1.e-12f);
    if (!t) scales[row] = scale;
    for (int col = t; col < K / 2; col += 256) {
        const float2 v = __bfloat1622float2(source[col]);
        target[col] = __nv_cvt_float2_to_fp8x2(make_float2(v.x / scale, v.y / scale), __NV_SATFINITE, __NV_E4M3);
    }
}
template<int Vectors>
__global__ void ScaleFp8BFloat16(const float *input, __nv_bfloat16 *output,
                                const float *xs, const float *ws, const float *bias, int N) {
    const int row = blockIdx.y;
    const float x = xs[row];
#pragma unroll
    for (int i = 0; i < Vectors; ++i) {
        const int col = (blockIdx.x * blockDim.x * Vectors + threadIdx.x + i * blockDim.x) * 4;
        if (col >= N) continue;
        const float4 v = *reinterpret_cast<const float4 *>(input + size_t(row) * N + col);
        const float4 w = *reinterpret_cast<const float4 *>(ws + col);
        const float4 b = bias ? make_float4(bias[col], bias[col + 1], bias[col + 2], bias[col + 3])
                              : make_float4(0, 0, 0, 0);
        // Preserve the original multiplication and BF16 rounding order.
        const __nv_bfloat162 lo = __floats2bfloat162_rn((v.x * x) * w.x + b.x, (v.y * x) * w.y + b.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn((v.z * x) * w.z + b.z, (v.w * x) * w.w + b.w);
        *reinterpret_cast<uint2 *>(output + size_t(row) * N + col) =
            make_uint2(*reinterpret_cast<const unsigned *>(&lo), *reinterpret_cast<const unsigned *>(&hi));
    }
}
bool Fp8BFloat16(const __nv_bfloat16 *input, const uint8_t *weight, const float *bias,
                __nv_bfloat16 *output, int M, int N, int K, const float *rowScales) {
    // Reuse the existing opt-in for activation quantization. Weight-only FP8
    // and all existing BF16 defaults retain their original arithmetic.
    if (!ResolvePrefillSwitch(LinearPrefillOverride(8), false)) return false;
    // One-token warmup must reserve the arena before KV sizing, even though
    // decode itself retains its weight-only kernel.
    if (FastllmCudaGetNcclForceSync() && !FastllmCudaGraphIsCapturingFast() && Supported(8)) GetState();
    if (M < std::max(128, fastllm::FastllmCudaGetLinearExactBatchThreshold()) || M > 4096 ||
        N <= 0 || K <= 0 || N % 16 || K % 16 || !input || !weight || !output ||
        uintptr_t(weight) % (rowScales ? 16 : 4) || (rowScales && uintptr_t(rowScales) % 16) || uintptr_t(input) % 16 || uintptr_t(output) % 16 || !Supported(8)) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t wb = rowScales ? 0 : align(size_t(N) * K), xb = align(size_t(M) * K),
        swb = rowScales ? 0 : align(size_t(N) * 4), sxb = align(size_t(M) * 4), ob = size_t(M) * N * 4;
    if (wb + xb + swb + sxb + ob > State::capacity) return false;
    State *s = GetState();
    if (!s) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    Plan *p = GetPlan(*s, 8, M, N, K);
    if (!p) return false;
    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, s->ready, 0), "FP8 BF16 scratch dependency");
    const uint8_t *w = rowScales ? weight : s->scratch;
    uint8_t *x = s->scratch + wb;
    float *sw = (float *)(x + xb), *sx = (float *)((uint8_t *)sw + swb),
          *tmp = (float *)((uint8_t *)sx + sxb);
    if (!rowScales) {
        UnpackFp8Channels<<<N,256,0,cudaStreamPerThread>>>(weight,s->scratch,sw,N,K);
        rowScales = sw;
    }
    QuantFp8BFloat16<<<M,256,0,cudaStreamPerThread>>>(input,x,sx,K);
    CheckCuda(cudaGetLastError(), "FP8 BF16 preparation");
    Tune(*s,*p,w,x,tmp);
    const float alpha = 1, beta = 0;
    bool ok = p->valid && cublasLtMatmul(s->handle,p->op,&alpha,w,p->a,x,p->b,&beta,tmp,p->c,tmp,p->c,
        &p->algo,s->workspace,State::workspaceBytes,cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
    if (ok) {
        // Keep coalesced float4 access while amortizing scheduling for wide rows.
        // Small shapes and unmeasured architectures retain the original launch.
        if (FastllmCudaRuntimeArch() == 90 && M >= 1024 && N >= 4096)
            ScaleFp8BFloat16<4><<<dim3((N+4095)/4096,M),256,0,cudaStreamPerThread>>>(tmp,output,sx,rowScales,bias,N);
        else
            ScaleFp8BFloat16<1><<<dim3((N+1023)/1024,M),256,0,cudaStreamPerThread>>>(tmp,output,sx,rowScales,bias,N);
    }
    CheckCuda(cudaGetLastError(), "FP8 BF16 output");
    CheckCuda(cudaEventRecord(s->ready,cudaStreamPerThread), "FP8 BF16 completion");
    return ok;
}
using fastllm_native_layout::ScaleIndex;
__device__ inline int MarlinScaleIndex(int n) {
    int t = ((n & 7) << 3) | ((n & 63) >> 3), lo = t & 3;
    return (n & ~63) + (t & ~3) + ((lo & 1) << 1) + (lo >> 1);
}
static __global__ void RepackFp4(const uint32_t *weight, const uint8_t *scales, uint8_t *out, uint8_t *sout,
                                 int N, int packedN, int K) {
    // Pad shared rows to reduce bank conflicts while keeping every row
    // 16-byte aligned. The global weight and scale layouts stay unchanged.
    constexpr int sharedPitch = 144;
    __shared__ __align__(16) uint8_t tile[64 * sharedPitch];
    int word = threadIdx.x & 127;
    int localN = (word & 3) * 16 + (word >> 4), row = blockIdx.x * 64 + localN;
    int startK = blockIdx.y * 256;
    for (int t = 0; t < 8; t++) {
        int localGroup = t * 2 + (threadIdx.x >> 7), group = startK / 16 + localGroup;
        uint32_t q = group < K / 16 ? weight[(size_t(group) * (packedN / 64) + row / 64) * 128 + word] : 0;
        int pair = localGroup * 8 + ((word >> 2) & 3);
        tile[localN * sharedPitch + pair] = (q & 15) | (((q >> 16) & 15) << 4);
        tile[localN * sharedPitch + pair + 4] = ((q >> 4) & 15) | (((q >> 20) & 15) << 4);
        tile[(localN + 8) * sharedPitch + pair] = ((q >> 8) & 15) | (((q >> 24) & 15) << 4);
        tile[(localN + 8) * sharedPitch + pair + 4] = ((q >> 12) & 15) | (((q >> 28) & 15) << 4);
        if (((word >> 2) & 3) == 0 && group < K / 16) {
            if (row < N) {
                float f = __half2float(__ushort_as_half(
                              uint16_t(scales[size_t(group) * packedN + MarlinScaleIndex(row)]) << 7)) /
                          128;
                sout[ScaleIndex(row, group, K / 16)] = __nv_fp8_e4m3(f).__x;
            }
            if (row + 8 < N) {
                float f = __half2float(__ushort_as_half(
                              uint16_t(scales[size_t(group) * packedN + MarlinScaleIndex(row + 8)]) << 7)) /
                          128;
                sout[ScaleIndex(row + 8, group, K / 16)] = __nv_fp8_e4m3(f).__x;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 512; i += 256) {
        int row = blockIdx.x * 64 + i / 8, k = startK / 2 + (i % 8) * 16;
        if (row < N && k < K / 2)
            reinterpret_cast<uint4 *>(out)[size_t(row) * (K / 32) + k / 16] =
                reinterpret_cast<const uint4 *>(tile)[(i / 8) * (sharedPitch / 16) + i % 8];
    }
}
template <bool TmaScale = false, bool Residual = false, bool ParallelGroups = false>
static __global__ void QuantFp4(const half *input, uint8_t *output, uint8_t *scales, float *global,
                                int K, int inputRows, uint8_t *correction = nullptr,
                                uint8_t *correctionScales = nullptr, int correctionRowOffset = 0) {
    const int row = ParallelGroups ? blockIdx.y : blockIdx.x;
    const int first = (ParallelGroups ? blockIdx.x * 256 : 0) + threadIdx.x;
    const int stride = ParallelGroups ? gridDim.x * 256 : 256;
    if (row >= inputRows) {
        for (int i = first; i < K / 2; i += stride) {
            output[size_t(row) * K / 2 + i] = 0;
            if constexpr (Residual) correction[size_t(row) * K / 2 + i] = 0;
        }
        for (int g = first; g < K / 16; g += stride) {
            scales[ScaleIndex(row, g, K / 16)] = 0;
            if constexpr (Residual) correctionScales[ScaleIndex(row + correctionRowOffset, g, K / 16)] = 0;
        }
        if (!first) global[row] = 1.f;
        return;
    }
    float maxv = 0;
    const half *src = input + size_t(row) * K;
    if constexpr (ParallelGroups) {
        // Each CTA derives the same row scale, then encodes disjoint groups.
        // This avoids a second launch or a cross-CTA reduction for short batches.
        half2 mx = __float2half2_rn(0.f);
        for (int i = threadIdx.x; i < K / 8; i += 256) {
            uint4 values = reinterpret_cast<const uint4 *>(src)[i];
            const half2 *pairs = reinterpret_cast<const half2 *>(&values);
#pragma unroll
            for (int j = 0; j < 4; ++j) mx = __hmax2(mx, __habs2(pairs[j]));
        }
        float2 v = __half22float2(mx);
        maxv = fmaxf(v.x, v.y);
    } else {
        for (int k = threadIdx.x; k < K; k += 256) maxv = fmaxf(maxv, fabsf(__half2float(src[k])));
    }
    float scale = fmaxf(RowMax(maxv) / (448.f * 6), 1.e-12f);
    if (!first)
        global[row] = scale;
    for (int g = first; g < K / 16; g += stride) {
        const half *group = src + g * 16;
        uint4 packed[2];
        if constexpr (ParallelGroups) {
            packed[0] = reinterpret_cast<const uint4 *>(group)[0];
            packed[1] = reinterpret_cast<const uint4 *>(group)[1];
            group = reinterpret_cast<const half *>(packed);
        }
        float v[16], mx = 0;
        for (int j = 0; j < 16; j++) {
            v[j] = __half2float(group[j]);
            mx = fmaxf(mx, fabsf(v[j]));
        }
        __nv_fp8_e4m3 sf(mx / (6 * scale));
        float denom = float(sf) * scale;
        float inv = denom > 0 ? 1.f / denom : 0;
        uint64_t q = 0;
        for (int j = 0; j < 8; j++)
            q |= uint64_t(__nv_cvt_float2_to_fp4x2(make_float2(v[j * 2] * inv, v[j * 2 + 1] * inv), __NV_E2M1,
                                                   cudaRoundNearest))
                 << (8 * j);
        reinterpret_cast<uint64_t *>(output)[size_t(row) * (K / 16) + g] = q;
        size_t scaleOffset;
        if constexpr (TmaScale)
            scaleOffset = (size_t(row / 256) * ((K / 16) / 16) + g / 16) * 4096 + (row % 256) * 16 + g % 16;
        else
            scaleOffset = ScaleIndex(row, g, K / 16);
        scales[scaleOffset] = sf.__x;
        if constexpr (Residual) {
            float residualMax = 0;
            for (int j = 0; j < 8; ++j) {
                __nv_fp4x2_e2m1 pair;
                pair.__x = uint8_t(q >> (8 * j));
                float2 approx = static_cast<float2>(pair);
                v[j * 2] -= approx.x * denom;
                v[j * 2 + 1] -= approx.y * denom;
                residualMax = fmaxf(residualMax, fmaxf(fabsf(v[j * 2]), fabsf(v[j * 2 + 1])));
            }
            __nv_fp8_e4m3 rs(residualMax / (6 * scale));
            const float rdenom = float(rs) * scale, rinv = rdenom > 0 ? 1.f / rdenom : 0.f;
            uint64_t rq = 0;
            for (int j = 0; j < 8; ++j)
                rq |= uint64_t(__nv_cvt_float2_to_fp4x2(make_float2(v[j * 2] * rinv, v[j * 2 + 1] * rinv),
                                                       __NV_E2M1, cudaRoundNearest)) << (8 * j);
            reinterpret_cast<uint64_t *>(correction)[size_t(row) * (K / 16) + g] = rq;
            correctionScales[ScaleIndex(row + correctionRowOffset, g, K / 16)] = rs.__x;
        }
    }
}
// Each lane owns one 16-value scale group. Retain both 128-bit loads across
// the row reduction so quantization reads the activation row only once.
static __global__ void QuantFp4TmaRows(const half *input, uint8_t *output, uint8_t *scales,
                                      float *global, int k) {
    constexpr int groupsPerThread = 2;
    const int row = blockIdx.x, groups = k / 16;
    uint4 values[groupsPerThread][2];
    float maxima[groupsPerThread], rowMax = 0;
    const uint4 *src = reinterpret_cast<const uint4 *>(input + size_t(row) * k);
#pragma unroll
    for (int i = 0; i < groupsPerThread; ++i) {
        const int g = threadIdx.x + i * blockDim.x;
        if (g >= groups) continue;
        values[i][0] = src[g * 2];
        values[i][1] = src[g * 2 + 1];
        const half2 *pair = reinterpret_cast<const half2 *>(values[i]);
        float mx = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 v = __half22float2(pair[j]);
            mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        maxima[i] = mx;
        rowMax = fmaxf(rowMax, mx);
    }
    const float scale = fmaxf(RowMax(rowMax) / (448.f * 6), 1.e-12f);
    if (!threadIdx.x) global[row] = scale;
#pragma unroll
    for (int i = 0; i < groupsPerThread; ++i) {
        const int g = threadIdx.x + i * blockDim.x;
        if (g >= groups) continue;
        const __nv_fp8_e4m3 sf(maxima[i] / (6 * scale));
        const float denom = float(sf) * scale;
        const float inv = denom > 0 ? 1.f / denom : 0;
        const half2 *pair = reinterpret_cast<const half2 *>(values[i]);
        uint64_t q = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 v = __half22float2(pair[j]);
            q |= uint64_t(__nv_cvt_float2_to_fp4x2(make_float2(v.x * inv, v.y * inv),
                          __NV_E2M1, cudaRoundNearest)) << (8 * j);
        }
        reinterpret_cast<uint64_t *>(output)[size_t(row) * groups + g] = q;
        scales[(size_t(row / 256) * (groups / 16) + g / 16) * 4096 + (row % 256) * 16 + g % 16] = sf.__x;
    }
}

// Preserve the E2M1 codes and E4M3 block scales. Merged projections can
// have different outer scales, so the epilogue applies one per output column.
static __global__ void UnpackCompactFp4(const uint8_t *weight, uint64_t *codes, uint8_t *scales,
                                        float *outer, int groups, int rows) {
    int row = blockIdx.x, group = blockIdx.y * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    if (row >= rows) {
        codes[size_t(row) * groups + group] = 0;
        scales[ScaleIndex(row, group, groups)] = 0;
        return;
    }
    const uint8_t *header = weight + size_t(row) * (sizeof(float) + 9 * groups);
    const uint8_t *src = header + sizeof(float) + 9 * group;
    uint64_t code;
    memcpy(&code, src, sizeof(code));
    codes[size_t(row) * groups + group] = code;
    scales[ScaleIndex(row, group, groups)] = src[8];
    if (group == 0) outer[row] = *reinterpret_cast<const float *>(header);
}

// The two FP4 components form adjacent row tiles of one GEMM. Combine them
// before rounding to FP16, skipping any padded output columns or input rows.
__device__ __forceinline__ void CompactFp4Values(const float *p, size_t offset, const float *outer,
                                                const half *bias, float scale, half2 &lo, half2 &hi) {
    const float4 a = *reinterpret_cast<const float4 *>(p);
    const float4 b = *reinterpret_cast<const float4 *>(p + offset);
    const float4 w = *reinterpret_cast<const float4 *>(outer);
    lo = __floats2half2_rn((a.x + b.x) * scale * w.x, (a.y + b.y) * scale * w.y);
    hi = __floats2half2_rn((a.z + b.z) * scale * w.z, (a.w + b.w) * scale * w.w);
    if (bias) {
        lo = __hadd2(lo, *reinterpret_cast<const half2 *>(bias));
        hi = __hadd2(hi, *reinterpret_cast<const half2 *>(bias + 2));
    }
}

static __global__ void FinishCompactFp4(const float *products, half *output, const float *rowScales,
                                       const float *outer, const half *bias, int tile, int paddedN, int N, int mode) {
    const int row = blockIdx.y, n = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int width = mode == 1 ? N / 2 : N;
    if (n >= width) return;
    const float *p = products + size_t(row) * paddedN + n;
    const size_t offset = size_t(tile) * paddedN;
    half *dest = output + size_t(row) * width + n;
    half2 lo, hi;
    CompactFp4Values(p, offset, outer + n, bias ? bias + n : nullptr, rowScales[row], lo, hi);
    if (mode == 1) {
        half2 upLo, upHi, one = __float2half2_rn(1.f);
        CompactFp4Values(p + width, offset, outer + n + width, bias ? bias + n + width : nullptr,
                         rowScales[row], upLo, upHi);
        lo = __hmul2(__h2div(lo, __hadd2(one, h2exp(__hneg2(lo)))), upLo);
        hi = __hmul2(__h2div(hi, __hadd2(one, h2exp(__hneg2(hi)))), upHi);
    } else if (mode == 2) {
        lo = __hadd2(*reinterpret_cast<const half2 *>(dest), lo);
        hi = __hadd2(*reinterpret_cast<const half2 *>(dest + 2), hi);
    }
    *reinterpret_cast<half2 *>(dest) = lo;
    *reinterpret_cast<half2 *>(dest + 2) = hi;
}

#ifndef CUDA_NO_TENSOR_CORE
static int CompactGemvArch(const half *input, const uint8_t *weight, const half *output) {
    if (!input || !weight || !output || uintptr_t(input) % 16 || uintptr_t(weight) % 4) return 0;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    static thread_local std::map<int, int> images;
    auto it = images.find(device);
    if (it == images.end()) {
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr, fastllm_compact_gemv::CompactNvfp4Gemv<>);
        if (status != cudaSuccess) cudaGetLastError();
        // A lower virtual-architecture PTX image can also JIT on a newer card.
        // Its Dot16 only contains MMA if it was compiled for compute_75 or up.
        int arch = status == cudaSuccess ?
            std::min(FastllmCudaRuntimeArch(), std::min(attr.binaryVersion, attr.ptxVersion)) : 0;
        it = images.emplace(device, arch >= 75 ? arch : 0).first;
    }
    return it->second;
}
#endif
bool Fp4CompactSwiGLU(const half *input, const uint8_t *weight, half *output, int n, int k) {
#ifndef CUDA_NO_TENSOR_CORE
    if (!CompactDecodeShape(n, k) || n % 8 || !CompactGemvArch(input, weight, output)) return false;
    using namespace fastllm_compact_gemv;
    CompactNvfp4Gemv<false, false, 1, true><<<n / Channels, Warps * 32, 0, cudaStreamPerThread>>>(
        input, weight, nullptr, output, k, 0, 0, 1, n / 2);
    CheckCuda(cudaGetLastError(), "compact NVFP4 SwiGLU");
    return true;
#else
    return false;
#endif
}

bool Fp4CompactAdd(const half *input, const uint8_t *weight, half *output, int n, int k,
                   int keyHeads, int valueHeads, int headDim, int rows) {
#ifndef CUDA_NO_TENSOR_CORE
    if (rows < 1 || (rows > 1 && (!keyHeads || !CompactSmallBatchShape(rows, n, k)))) return false;
    if (n < 2048 || k < 2048 || n % 8 || k % 64) return false;
    const int arch = CompactGemvArch(input, weight, output);
    if (!arch) return false;
    using namespace fastllm_compact_gemv;
    if (keyHeads) {
        const int headTiles = headDim / 64;
        if (keyHeads < 1 || (keyHeads & (keyHeads - 1)) || valueHeads < keyHeads || valueHeads % keyHeads ||
            headDim < 64 || headDim % 64 || (headTiles & (headTiles - 1)) || int64_t(valueHeads) * headDim != k)
            return false;
        auto shift = [](int powerOfTwo) {
            int bits = 0;
            while (powerOfTwo > 1) { powerOfTwo >>= 1; ++bits; }
            return bits;
        };
        if (rows > 1) {
            const int hShift = shift(headTiles), kShift = shift(keyHeads), groups = valueHeads / keyHeads;
            auto launch = [&](auto rowTiles) {
                constexpr int tiles = decltype(rowTiles)::value;
                const dim3 grid(n / (2 * Channels), (rows + 8 * tiles - 1) / (8 * tiles));
                CompactNvfp4Gemm<2, Warps, false, 2, tiles, true><<<grid, Warps * 32, 0, cudaStreamPerThread>>>(
                    input, weight, nullptr, output, rows, n, k, hShift, kShift, groups);
            };
            if (arch == 120 && rows >= 16) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 1>{});
        } else {
            CompactNvfp4Gemv<true, true><<<n / Channels, Warps * 32, 0, cudaStreamPerThread>>>(
                input, weight, nullptr, output, k, shift(headTiles), shift(keyHeads), valueHeads / keyHeads);
        }
    } else if (k / 2 >= n && k % 128 == 0) {
        CompactNvfp4Gemv<true, false, 2><<<n / (Channels / 2), Warps * 32, 0, cudaStreamPerThread>>>(
            input, weight, nullptr, output, k);
    } else {
        CompactNvfp4Gemv<true><<<n / Channels, Warps * 32, 0, cudaStreamPerThread>>>(input, weight, nullptr, output, k);
    }
    CheckCuda(cudaGetLastError(), "compact NVFP4 residual projection");
    return true;
#else
    return false;
#endif
}

#ifndef CUDA_NO_TENSOR_CORE
static bool UseWeightMajorGemm(int mode, int rows, int columns, int width, int arch) {
    const bool widePlain = mode == 0 && rows < 16 && columns >= width && int64_t(columns) * width >= (64LL << 20);
    return arch == 120 && width >= 4096 && (columns / 4 >= width || widePlain);
}

template<int Mode>
static void LaunchCompactGemm(const half *input, const uint8_t *weight, const half *bias, half *output,
                              int M, int N, int K, int arch) {
    using namespace fastllm_compact_gemv;
    const dim3 grid(N / (2 * Channels), (M + 7) / 8);
    if (UseWeightMajorGemm(Mode, M, N, K, arch)) {
        if (Mode == 1 && M >= 16) {
            // Share unpacked gate/up weights across four eight-row MMA fragments.
            CompactNvfp4Gemm<2, 16, true, Mode, 4><<<dim3(grid.x, (M + 31) / 32), 16 * 32, 0, cudaStreamPerThread>>>(
                input, weight, bias, output, M, N, K);
        } else {
            CompactNvfp4Gemm<2, 16, true, Mode><<<grid, 16 * 32, 0, cudaStreamPerThread>>>(
                input, weight, bias, output, M, N, K);
        }
    } else if (Mode != 1 && arch == 120 && M >= 16) {
        CompactNvfp4Gemm<2, Warps, false, Mode, 2><<<dim3(grid.x, (M + 15) / 16), Warps * 32, 0, cudaStreamPerThread>>>(
            input, weight, bias, output, M, N, K);
    } else {
        CompactNvfp4Gemm<2, Warps, false, Mode><<<grid, Warps * 32, 0, cudaStreamPerThread>>>(
            input, weight, bias, output, M, N, K);
    }
}
#endif

bool CanProjectAfterNorm(const half *normalized, const uint8_t *weight, const half *output,
                         int rows, int columns, int width) {
#ifndef CUDA_NO_TENSOR_CORE
    return CompactSmallBatchShape(rows, columns, width) && rows < 16 &&
           UseWeightMajorGemm(0, rows, columns, width, CompactGemvArch(normalized, weight, output));
#else
    return false;
#endif
}

void ProjectAfterNorm(const half *normalized, const uint8_t *weight, half *output,
                      int rows, int columns, int width) {
#ifndef CUDA_NO_TENSOR_CORE
    using namespace fastllm_compact_gemv;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(columns / (2 * Channels), (rows + 7) / 8);
    config.blockDim = dim3(16 * 32);
    config.stream = cudaStreamPerThread;
    config.attrs = &attribute;
    config.numAttrs = 1;
    CheckCuda(cudaLaunchKernelEx(&config, CompactNvfp4Gemm<2, 16, true, 0, 1, false, true>,
                                 normalized, weight, static_cast<const half *>(nullptr), output,
                                 rows, columns, width, 0, 0, 1), "compact NVFP4 projection after RMSNorm");
#endif
}

bool Fp4Compact(const half *input, const uint8_t *weight, const half *bias, half *output,
                int M, int N, int K, int mode) {
    if (mode < 0 || mode > 2 || (mode && M <= 1)) return false;
#ifndef CUDA_NO_TENSOR_CORE
    if (CompactSmallBatchShape(M, N, K)) {
        const int arch = CompactGemvArch(input, weight, output);
        if (!arch || (mode == 0 && M >= 32 && arch != 120)) return false;
        if (mode == 1) LaunchCompactGemm<1>(input, weight, bias, output, M, N, K, arch);
        else if (mode == 2) LaunchCompactGemm<2>(input, weight, bias, output, M, N, K, arch);
        else LaunchCompactGemm<0>(input, weight, bias, output, M, N, K, arch);
        CheckCuda(cudaGetLastError(), "compact NVFP4 batched projection");
        return true;
    }
    if (M == 1 && CompactDecodeShape(N, K)) {
        const int arch = CompactGemvArch(input, weight, output);
        // Software FP4 unpacking needs a wider projection to beat the
        // existing one-channel GEMV when there is no epilogue to fuse.
        if (!arch || (arch < 120 && N / 2 < K)) return false;
        using namespace fastllm_compact_gemv;
        if (N % Channels == 0)
            CompactNvfp4Gemv<><<<N / Channels, Warps * 32, 0, cudaStreamPerThread>>>(input, weight, bias, output, K);
        else
            CompactNvfp4Gemv<false, false, 1, false, true>
                <<<(N - 1) / Channels + 1, Warps * 32, 0, cudaStreamPerThread>>>(
                    input, weight, bias, output, K, 0, 0, 1, 0, N);
        CheckCuda(cudaGetLastError(), "compact NVFP4 decode projection");
        return true;
    }
#endif
    if (M < 128 || N <= 0 || N % (mode == 1 ? 8 : 4) || N > INT_MAX - 127 || K <= 0 || K % 64 ||
        !input || !weight || !output || uintptr_t(weight) % 4 || uintptr_t(output) % 4 ||
        (bias && uintptr_t(bias) % 4) ||
        !ResolvePrefillSwitch(LinearPrefillOverride(4), FastllmCudaRuntimeArch() == 120) ||
        !Supported(4)) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;

    // Reuse the device arena. Pick one tile size for every part of this
    // projection, including the padded tail, so a single Lt plan suffices.
    const int paddedN = (N + 127) / 128 * 128;
    const size_t codesBytes = size_t(paddedN) * K / 2, scaleBytes = codesBytes / 8;
    const size_t fixedBytes = codesBytes + scaleBytes + size_t(paddedN) * sizeof(float);
    const size_t perRow = 2 * (size_t(K) / 2 + K / 16 + size_t(paddedN) * sizeof(float)) + sizeof(float);
    if (fixedBytes >= State::capacity) return false;
    const int maxRows = int(std::min<size_t>(65535, (State::capacity - fixedBytes) / perRow) / 128) * 128;
    if (maxRows < 128) return false;
    const int tiles = 1 + (M - 1) / maxRows;
    const int tile = ((M - 1) / tiles / 128 + 1) * 128;
    State *s = GetState();
    if (!s) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    uint8_t *qw = s->scratch, *sw = qw + codesBytes, *qx = sw + scaleBytes;
    uint8_t *rx = qx + size_t(tile) * K / 2, *sx = rx + size_t(tile) * K / 2;
    Plan *p = GetPlan(*s, 4, 2 * tile, paddedN, K, CUDA_R_32F, sw, sx);
    if (!p) return false;
    uint8_t *rs = sx + size_t(tile) * K / 16;
    float *gx = reinterpret_cast<float *>(rs + size_t(tile) * K / 16);
    float *outer = gx + tile, *tmp = outer + paddedN;
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)) != CUBLAS_STATUS_SUCCESS) return false;

    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, s->ready, 0), "compact FP4 scratch dependency");
    const int groups = K / 16;
    UnpackCompactFp4<<<dim3(paddedN, (groups + 127) / 128), 128, 0, cudaStreamPerThread>>>(
        weight, reinterpret_cast<uint64_t *>(qw), sw, outer, groups, N);
    CheckCuda(cudaGetLastError(), "compact FP4 repack");
    const float one = 1, zero = 0;
    int first = 0;
    for (; first < M; ) {
        const int rows = std::min(tile, M - first);
        QuantFp4<false, true><<<tile, 256, 0, cudaStreamPerThread>>>(
            input + size_t(first) * K, qx, sx, gx, K, rows, rx, rs);
        CheckCuda(cudaGetLastError(), "compact FP4 activation quantization");
        if (cublasLtMatmul(s->handle, p->op, &one, qw, p->a, qx, p->b, &zero, tmp, p->c, tmp, p->c,
                           &p->algo, s->workspace, State::workspaceBytes, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) {
            break;
        }
        const int width = mode == 1 ? N / 2 : N;
        FinishCompactFp4<<<dim3((width + 1023) / 1024, rows), 256, 0, cudaStreamPerThread>>>(
            tmp, output + size_t(first) * width, gx, outer, bias, tile, paddedN, N, mode);
        CheckCuda(cudaGetLastError(), "compact FP4 output");
        first += rows;
    }
    CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "compact FP4 completion");
    if (mode == 2 && first > 0 && first < M)
        throw std::runtime_error("compact NVFP4 residual matmul failed after a partial write");
    return first == M;
}
template <bool Correct>
static __device__ __forceinline__ float4 LoadFp4Product(const float *p, size_t offset) {
    float4 v = *reinterpret_cast<const float4 *>(p);
    if constexpr (Correct) {
        const float4 r = *reinterpret_cast<const float4 *>(p + offset);
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
    }
    return v;
}
template <int Mode, bool Correct = false>
static __global__ void ScaleFp4Output(const float *input, half *output, const float *xs, const float *global,
                                      const half *bias, int M, int N, int correctionRows = 0) {
    int width = Mode == 1 ? N / 2 : N, row = blockIdx.y, n = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (n >= width)
        return;
    size_t i = size_t(row) * width + n;
    float factor = xs[row] * (*global / 128);
    const size_t offset = size_t(correctionRows) * N;
    const float *product = input + size_t(row) * N + n;
    float4 v = LoadFp4Product<Correct>(product, offset);
    half2 lo = __floats2half2_rn(v.x * factor, v.y * factor),
          hi = __floats2half2_rn(v.z * factor, v.w * factor);
    if (bias) {
        lo = __hadd2(lo, *reinterpret_cast<const half2 *>(bias + n));
        hi = __hadd2(hi, *reinterpret_cast<const half2 *>(bias + n + 2));
    }
    if constexpr (Mode == 1) {
        float4 u = LoadFp4Product<Correct>(product + width, offset);
        half2 ul = __floats2half2_rn(u.x * factor, u.y * factor),
              uh = __floats2half2_rn(u.z * factor, u.w * factor);
        if (bias) {
            ul = __hadd2(ul, *reinterpret_cast<const half2 *>(bias + n + width));
            uh = __hadd2(uh, *reinterpret_cast<const half2 *>(bias + n + width + 2));
        }
        half2 one = __float2half2_rn(1.f);
        lo = __hmul2(__h2div(lo, __hadd2(one, h2exp(__hneg2(lo)))), ul);
        hi = __hmul2(__h2div(hi, __hadd2(one, h2exp(__hneg2(hi)))), uh);
    } else if constexpr (Mode == 2) {
        lo = __hadd2(*reinterpret_cast<const half2 *>(output + i), lo);
        hi = __hadd2(*reinterpret_cast<const half2 *>(output + i + 2), hi);
    }
    *reinterpret_cast<half2 *>(output + i) = lo;
    *reinterpret_cast<half2 *>(output + i + 2) = hi;
}
bool Fp4(const half *input, const uint32_t *weight, const uint8_t *scales, const float *global,
         const half *bias, half *output, int M, int N, int packedN, int K, int mode, bool nativeLayout,
         bool correctActivation) {
    if (!LinearPrefillEnabled(4, M, N, K, !nativeLayout) || !Supported(4) || !input || !weight || !scales ||
        !global || !output || N <= 0 || K <= 0 || packedN < N || packedN % 64 || mode < 0 || mode > 2 ||
        uintptr_t(weight) % 16 || uintptr_t(input) % 4)
        return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess) return false;
    const bool captured = capture != cudaStreamCaptureStatusNone;
    if (captured && !FastllmCudaGraphMemoryPoolActive()) return false;
    State *s = GetState(!captured, captured || FastllmCudaGraphPreparationActive());
    if (!s || N % 128 || K % 64 || uintptr_t(output) % 4 || (bias && uintptr_t(bias) % 4))
        return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    const int outputRows = M;
    if (correctActivation && (!nativeLayout || M <= 8 || M >= 128))
        return false;
#ifdef FASTLLM_NATIVE_PREFILL_SM120
    // Down tiles occupy most of one SM. Gate tiles pair columns of gate and up
    // in each CTA and amortize launch overhead on wide expansion projections.
    const bool narrowGate = mode == 1 && K >= 4096 && K % 256 == 0 && N / 2 >= K;
    const bool narrowDown = mode != 1 && N >= 4096 && K % 512 == 0 && K > N;
    if (correctActivation && (narrowGate || narrowDown) && !bias && M <= 32 &&
        uintptr_t(input) % 16 == 0 && uintptr_t(scales) % 4 == 0 && FastllmCudaRuntimeArch() == 120) {
        if (s->narrowProjectionSms < 0 && !captured) s->narrowProjectionSms = PrepareNvfp4NarrowProjection();
        const int blocks = N / 64, sms = s->narrowProjectionSms;
        if (sms > 0 && (narrowGate ? blocks >= 2 * sms : blocks <= sms && 2 * blocks >= sms)) {
            constexpr int componentRows = 32;
            const size_t codesBytes = size_t(2 * componentRows) * K / 2;
            // Block scales are interleaved in groups of 128 rows.
            const size_t scalesBytes = size_t(128) * K / 16;
            const size_t bytes = codesBytes + scalesBytes + componentRows * sizeof(float);
            if (bytes <= State::capacity) {
                ProjectionArena arena(*s, bytes, captured, 0);
                auto *q = arena.scratch, *sf = q + codesBytes;
                auto *gx = reinterpret_cast<float *>(sf + scalesBytes);
                int shards = std::min(4, (K / 16 + 255) / 256);
                QuantFp4<false, true, true><<<dim3(shards, componentRows), 256, 0, cudaStreamPerThread>>>(
                    input, q, sf, gx, K, M, q + codesBytes / 2, sf, componentRows);
                CheckCuda(cudaGetLastError(), "narrow NVFP4 quantization");
                Nvfp4NarrowProjection(q, sf, reinterpret_cast<const uint8_t *>(weight), scales, gx,
                                     global, output, M, N, K, mode);
                CheckCuda(cudaGetLastError(), "narrow NVFP4 projection");
                if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "narrow NVFP4 completion");
                return true;
            }
        }
    }
#endif
    // Native-layout small/unaligned prefills can pad the quantized activations,
    // without materializing a second FP16 weight matrix. Decode stays W4A16.
    if (nativeLayout && M > 8 && M <= 4096) {
        const int productRows = correctActivation ? 2 * M : M;
        M = (productRows + 127) / 128 * 128;
    }
    if (M < 128 || M > 4096 || M % 128)
        return false;
    bool useTma = false;
#ifdef FASTLLM_NATIVE_PREFILL_SM120
    // Graph preparation must choose the same workspace and scale layout as
    // capture. The fused gate epilogue pays off for well-filled 256-row tiles.
    const bool graphPath = captured || FastllmCudaGraphPreparationActive();
    const int tiledRows = (outputRows + 255) / 256 * 256;
    useTma = !correctActivation && !bias && (!graphPath || (nativeLayout && mode == 1 && tiledRows > 256 &&
                                      outputRows * 8 >= tiledRows * 7)) &&
             Nvfp4TmaCanRun(outputRows, N, K, mode);
#endif
    auto aligned = [](size_t n) { return (n + 255) & ~size_t(255); };
    size_t wb = aligned(size_t(N) * K / 2), wsb = aligned(size_t(N) * K / 16),
           xb = aligned(size_t(M) * K / 2), xsb = aligned(size_t(useTma ? (M + 255) / 256 * 256 : M) * K / 16), xgb = aligned(size_t(M) * 4),
           ob = size_t(M) * N * 4;
    if (nativeLayout) wb = wsb = 0;
    size_t inputBytes = wb + wsb + xb + xsb + xgb;
    if (inputBytes > State::capacity || (!useTma && inputBytes + ob > State::capacity))
        return false;
    if (captured && !useTma && !s->plans.count({4, M, N, K, CUDA_R_32F})) return false;
    ProjectionArena arena(*s, inputBytes + (useTma ? 0 : ob), captured, useTma ? 0 : State::workspaceBytes);
    uint8_t *qw = arena.scratch, *sw = qw + wb, *qx = sw + wsb, *sx = qx + xb;
    float *gx = reinterpret_cast<float *>(sx + xsb), *tmp = reinterpret_cast<float *>(sx + xsb + xgb);
    void *gemmWorkspace = arena.workspace;
    std::optional<ProjectionArena> fallbackArena;
    if (nativeLayout) {
        qw = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(weight));
        sw = const_cast<uint8_t *>(scales);
    } else {
    RepackFp4<<<dim3((N + 63) / 64, (K + 255) / 256), 256, 0, cudaStreamPerThread>>>(weight, scales, qw,
                                                                                         sw, N, packedN, K);
    CheckCuda(cudaGetLastError(), "native FP4 weight repack");
    }
#ifdef FASTLLM_NATIVE_PREFILL_SM120
    if (useTma) {
        // Two 16-value groups per lane fit in registers across the row reduction.
        if (K <= 256 * 2 * 16 && uintptr_t(input) % 16 == 0)
            QuantFp4TmaRows<<<outputRows, 256, 0, cudaStreamPerThread>>>(input, qx, sx, gx, K);
        else
            QuantFp4<true><<<outputRows, 256, 0, cudaStreamPerThread>>>(input, qx, sx, gx, K, outputRows);
        CheckCuda(cudaGetLastError(), "native FP4 TMA quantization");
        if (TryNvfp4Tma(qx, sx, qw, sw, gx, global, output, outputRows, N, K, mode)) {
            if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 TMA completion");
            return true;
        }
        if (captured && !s->plans.count({4, M, N, K, CUDA_R_32F})) return false;
        if (arena.allocation && inputBytes + ob <= State::capacity) {
            // TMA reserved only its packed inputs. The fallback also needs a
            // product buffer and cuBLAS workspace for this invocation.
            fallbackArena.emplace(*s, ob, captured);
            tmp = reinterpret_cast<float *>(fallbackArena->scratch);
            gemmWorkspace = fallbackArena->workspace;
        }
        // A descriptor/layout miss must regenerate the cuBLAS scale layout;
        // the packed activation values and model weights are unchanged.
    }
#endif
    if (inputBytes + ob > State::capacity) {
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 capacity fallback");
        return false;
    }
    Plan *p = GetPlan(*s, 4, M, N, K, CUDA_R_32F, sw, sx);
    if (!p) {
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 plan fallback");
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)) !=
            CUBLAS_STATUS_SUCCESS) {
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 descriptor fallback");
        return false;
    }
    // The first half of the product holds the main component, the second its
    // quantized residual. Both use the same weights and cuBLASLt invocation.
    if (correctActivation) {
        const int halfTile = M / 2;
        QuantFp4<false, true><<<halfTile, 256, 0, cudaStreamPerThread>>>(
            input, qx, sx, gx, K, outputRows, qx + size_t(halfTile) * K / 2, sx, halfTile);
    } else {
        QuantFp4<false><<<M, 256, 0, cudaStreamPerThread>>>(input, qx, sx, gx, K, outputRows);
    }
    CheckCuda(cudaGetLastError(), "native FP4 quantization");
    if (!captured) Tune(*s, *p, qw, qx, tmp, gemmWorkspace);
    if (!p->valid) {
        if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 fallback event");
        return false;
    }
    const float alpha = 1, beta = 0;
    auto status = cublasLtMatmul(s->handle, p->op, &alpha, qw, p->a, qx, p->b, &beta, tmp, p->c, tmp, p->c,
                                 &p->algo, gemmWorkspace, State::workspaceBytes, cudaStreamPerThread);
    if (status == CUBLAS_STATUS_SUCCESS) {
        if (correctActivation && mode == 1)
            ScaleFp4Output<1, true><<<dim3((N / 2 + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N, M / 2);
        else if (correctActivation && mode == 2)
            ScaleFp4Output<2, true><<<dim3((N + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N, M / 2);
        else if (correctActivation)
            ScaleFp4Output<0, true><<<dim3((N + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N, M / 2);
        else if (mode == 1)
            ScaleFp4Output<1><<<dim3((N / 2 + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N);
        else if (mode == 2)
            ScaleFp4Output<2><<<dim3((N + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N);
        else
            ScaleFp4Output<0><<<dim3((N + 1023) / 1024, outputRows), 256, 0, cudaStreamPerThread>>>(
                tmp, output, gx, global, bias, outputRows, N);
    }
    CheckCuda(cudaGetLastError(), "native prefill output");
    if (!captured) CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native prefill completion event");
    return status == CUBLAS_STATUS_SUCCESS;
}
static size_t Fp8HeadQuantizedBytes(int m, int k) {
    return (size_t(m) * k + 255) & ~size_t(255);
}

static bool ScaledHeadShape(int m, int n, int k, bool draft) {
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
    return (draft ? m >= 64 : m > 16) && m % 4 == 0 && k % 128 == 0 && n % 128 == 0;
#else
    return false;
#endif
}
static size_t Fp8HeadScratchBytes(int m, int n, int k, bool draft, const char *setting) {
#ifdef CUDA_NO_TENSOR_CORE
    return 0;
#endif
    // The weight-only row kernel wins at up to 16 rows. Above that, a
    // scaled GEMM can read the wide FP8 vocabulary without unpacking it.
    const bool useScaledHead = ScaledHeadShape(m, n, k, draft);
    if ((!useScaledHead && m < 256) || m > 65535 || k <= 0 || k % 16 || n < 32768 || n % 16 ||
        !ResolvePrefillSwitch(setting, true) ||
        FastllmCudaRuntimeArch() != 120 || !Supported(8)) return 0;
    const size_t qbytes = Fp8HeadQuantizedBytes(m, k);
    if (draft && useScaledHead) return qbytes + size_t(m) * sizeof(float);
    const bool single = draft || ResolvePrefillSwitch(setting, false);
    return State::workspaceBytes + (single ? 1 : 2) * qbytes + size_t(m) * sizeof(float);
}

size_t Fp8VerifyScratchBytes(int m, int n, int k, bool draft) {
    return Fp8HeadScratchBytes(m, n, k, draft, LinearPrefillOverride(8));
}

// The draft owns only FP16 scores. Scale the raw FP32 accumulator by a
// power of two before its first FP16 write, then restore the exponent in place.
static __global__ void ScaleDraftScores(half *out, const float *xs, const float *ws, int n, float undo) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (col >= n) return;
    half2 *row = reinterpret_cast<half2 *>(out + size_t(blockIdx.y) * n);
    const float2 v = __half22float2(row[col / 2]);
    const float2 scales = reinterpret_cast<const float2 *>(ws)[col / 2];
    const float x = xs[blockIdx.y] * undo;
    row[col / 2] = __floats2half2_rn(v.x * x * scales.x, v.y * x * scales.y);
}

size_t Fp8DraftPacketBytes(int m, int n, int k) {
    return ScaledHeadShape(m, n, k, true) ? Fp8VerifyScratchBytes(m, n, k, true) : 0;
}
void PackFp8DraftInput(const __nv_bfloat16 *input, void *packet, int m, int k) {
    auto *q = static_cast<uint8_t *>(packet);
    auto *xs = reinterpret_cast<float *>(q + Fp8HeadQuantizedBytes(m, k));
    QuantFp8BFloat16<<<m, 256, 0, cudaStreamPerThread>>>(input, q, xs, k);
    CheckCuda(cudaGetLastError(), "FP8 draft GEMM quantize");
}
bool Fp8DraftScoresFromPacket(const void *packet, const uint8_t *weight, const float *scales, half *out,
                              int m, int n, int k) {
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
    const auto *q = static_cast<const uint8_t *>(packet);
    const auto *xs = reinterpret_cast<const float *>(q + Fp8HeadQuantizedBytes(m, k));
    const int device = FastllmCudaGetDevice();
    int sms = 0;
    CheckCuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "FP8 draft GEMM SM count");
    return Fp8ScaledHalfSm120(q, weight, xs, scales, out, m, n, k, device, sms, cudaStreamPerThread);
#else
    return false;
#endif
}
bool Fp8DraftScores(const __nv_bfloat16 *input, const uint8_t *weight, const float *scales, half *out,
                    int m, int n, int k, void *scratch, size_t bytes) {
    const size_t qbytes = Fp8HeadQuantizedBytes(m, k);
    if (ScaledHeadShape(m, n, k, true)) {
        if (bytes < qbytes + size_t(m) * sizeof(float)) return false;
        PackFp8DraftInput(input, scratch, m, k);
        return Fp8DraftScoresFromPacket(scratch, weight, scales, out, m, n, k);
    }
    if (bytes < State::workspaceBytes + qbytes + size_t(m) * sizeof(float)) return false;
    const bool captured = FastllmCudaGraphIsCapturingFast();
    State *s = GetState(!captured, true);
    if (!s) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (captured && !s->plans.count({8, m, n, k, CUDA_R_16F})) return false;
    Plan *p = GetPlan(*s, 8, m, n, k, CUDA_R_16F);
    if (!p) return false;
    auto q = static_cast<uint8_t *>(scratch) + State::workspaceBytes;
    auto xs = reinterpret_cast<float *>(q + qbytes);
    QuantFp8BFloat16<<<m, 256, 0, cudaStreamPerThread>>>(input, q, xs, k);
    if (!captured) Tune(*s, *p, weight, q, out, scratch);
    if (!p->valid) return false;
    // Each product is at most 448^2. Dividing by >=4*K bounds FP16 below 50176.
    const float undo = std::exp2(std::ceil(std::log2(4.0 * k)));
    const float alpha = 1.f / undo, zero = 0;
    if (cublasLtMatmul(s->handle, p->op, &alpha, weight, p->a, q, p->b, &zero, out, p->c,
                       out, p->c, &p->algo, scratch, State::workspaceBytes, cudaStreamPerThread) !=
        CUBLAS_STATUS_SUCCESS) return false;
    ScaleDraftScores<<<dim3((n + 511) / 512, m), 256, 0, cudaStreamPerThread>>>(out, xs, scales, n, undo);
    CheckCuda(cudaGetLastError(), "FP8 draft scores");
    return true;
}

bool Fp8VerifyLogits(const half *input, const uint8_t *weight, const float *scales, float *out,
                     int m, int n, int k, void *scratch, size_t bytes) {
    const char *setting = LinearPrefillOverride(8);
    const size_t required = Fp8HeadScratchBytes(m, n, k, false, setting);
    if (!required || bytes < required || !input || !weight || !scales || !out || !scratch ||
        uintptr_t(scales) % 16 || uintptr_t(scratch) % 256 || uintptr_t(out) % 16) return false;
    const size_t qbytes = Fp8HeadQuantizedBytes(m, k);
    auto q = static_cast<uint8_t *>(scratch) + State::workspaceBytes;
    auto low = q + qbytes;
    const bool single = ResolvePrefillSwitch(setting, false);
    auto xs = reinterpret_cast<float *>(single ? low : low + qbytes);
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
    // One W8A8 projection for a wide batched verification head. Its epilogue
    // applies both scales and writes directly into the sampler's FP32 buffer.
    if (m % 4 == 0 && k % 128 == 0 && n % 128 == 0 && uintptr_t(weight) % 16 == 0) {
        const int device = FastllmCudaGetDevice();
        int sms;
        CheckCuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "FP8 verify GEMM SM count");
        QuantFp8<<<m, 256, 0, cudaStreamPerThread>>>(input, q, xs, k);
        CheckCuda(cudaGetLastError(), "FP8 verify GEMM quantize");
        if (Fp8ScaledLogitsSm120(q, weight, xs, scales, out, m, n, k, device, sms, cudaStreamPerThread))
            return true;
    }
#endif
    const bool captured = FastllmCudaGraphIsCapturingFast();
    State *s = GetState(!captured, true);
    if (!s) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (captured && !s->plans.count({8, m, n, k, CUDA_R_32F})) return false;
    Plan *p = GetPlan(*s, 8, m, n, k);
    if (!p) return false;
    if (single) QuantFp8<<<m, 256, 0, cudaStreamPerThread>>>(input, q, xs, k);
    else SplitFp8<<<m, 256, 0, cudaStreamPerThread>>>(input, q, xs, k, low);
    if (!captured) Tune(*s, *p, weight, q, out, scratch);
    if (!p->valid) return false;
    const float inv = 1.f / 16, zero = 0, one = 1;
    auto project = [&](const uint8_t *act, const float &alpha, const float &beta) {
        return cublasLtMatmul(s->handle, p->op, &alpha, weight, p->a, act, p->b, &beta,
            out, p->c, out, p->c, &p->algo, scratch, State::workspaceBytes, cudaStreamPerThread);
    };
    if ((!single && project(low, inv, zero) != CUBLAS_STATUS_SUCCESS) ||
        project(q, one, single ? zero : one) != CUBLAS_STATUS_SUCCESS)
        return false;
    ScaleRoundedLogits<<<dim3((n + 1023) / 1024, m), 256, 0, cudaStreamPerThread>>>(
        out, xs, scales, n);
    CheckCuda(cudaGetLastError(), "FP8 verification logits");
    return true;
}

bool Supported(int bits) {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    if (bits == 8 ? !(major >= 9 || (major == 8 && minor >= 9))
                  : !(bits == 4 && (major == 10 || major == 12)))
        return false;
    static thread_local std::map<std::pair<int, int>, bool> images;
    auto key = std::make_pair(dev, bits);
    auto found = images.find(key);
    if (found != images.end())
        return found->second;
    cudaFuncAttributes attr{};
    auto error =
        bits == 8 ? cudaFuncGetAttributes(&attr, QuantFp8) : cudaFuncGetAttributes(&attr, QuantFp4<false>);
    if (error != cudaSuccess)
        cudaGetLastError();
    return images.emplace(key, error == cudaSuccess && attr.maxThreadsPerBlock >= 256).first->second;
}

} // namespace fastllm_native_prefill

#else
namespace fastllm_native_prefill {
size_t Fp8VerifyScratchBytes(int, int, int, bool) { return 0; }
size_t Fp8DraftPacketBytes(int, int, int) { return 0; }
void PackFp8DraftInput(const __nv_bfloat16 *, void *, int, int) {}
bool Fp8DraftScoresFromPacket(const void *, const uint8_t *, const float *, half *, int, int, int) { return false; }
bool Fp8DraftScores(const __nv_bfloat16 *, const uint8_t *, const float *, half *,
                    int, int, int, void *, size_t) { return false; }
bool Fp8VerifyLogits(const half *, const uint8_t *, const float *, float *, int, int, int, void *, size_t) {
    return false;
}
bool Supported(int) { return false; }
bool Fp32(const float *, const float *, float *, int, int, int, void *, size_t) { return false; }
bool Fp8BFloat16(const __nv_bfloat16 *, const uint8_t *, const float *, __nv_bfloat16 *, int, int, int, const float *) {
    return false;
}
bool Fp8(const half *, const uint8_t *, const float *, const half *, half *, int, int, int, int) {
    return false;
}
bool Fp4CompactSwiGLU(const half *, const uint8_t *, half *, int, int) { return false; }
bool Fp4CompactAdd(const half *, const uint8_t *, half *, int, int, int, int, int, int) { return false; }
bool CanProjectAfterNorm(const half *, const uint8_t *, const half *, int, int, int) { return false; }
void ProjectAfterNorm(const half *, const uint8_t *, half *, int, int, int) {}
bool Fp4Compact(const half *, const uint8_t *, const half *, half *, int, int, int, int) { return false; }
bool Fp4(const half *, const uint32_t *, const uint8_t *, const float *, const half *, half *, int, int, int,
         int, int, bool, bool) {
    return false;
}
} // namespace fastllm_native_prefill
#endif

bool fastllm_native_prefill::Fp4(const half *input, const uint32_t *weight, const uint8_t *scales,
        const float *global, const half *bias, half *output, int m, int n, int packedN, int k,
        int mode, bool nativeLayout) {
    return Fp4(input, weight, scales, global, bias, output, m, n, packedN, k, mode, nativeLayout, false);
}

bool fastllm_native_prefill::Fp8BFloat16(const __nv_bfloat16 *input, const uint8_t *weight, const float *bias,
                __nv_bfloat16 *output, int m, int n, int k) {
    return Fp8BFloat16(input, weight, bias, output, m, n, k, nullptr);
}

size_t fastllm::FastllmCudaNativeFp8GraphScratchBytes(const Data &weight, int rows) {
#if CUDART_VERSION >= 12080
    using namespace fastllm_native_prefill;
    if (rows < 16 || weight.dataType != DataType::FP8_E4M3 ||
        weight.dims.size() != 2 || weight.IsRepacked || weight.blockK != 1) return 0;
    const int n = weight.dims[0], k = weight.dims[1];
    if (n < 16 || k < 16 || n % 16 || k % 16 || weight.blockM < k) return 0;
    const size_t headBytes = Fp8VerifyScratchBytes(rows, n, k);
    // A head with an unsupported bias or view can still select the generic
    // projection. Reserve the larger scratch request for either dispatch.
    if (rows > 4096 || !LinearPrefillEnabled(8, rows, n, k) || !Supported(8)) return headBytes;
    const size_t bytesPerRow = size_t(k) + sizeof(float) + size_t(n) * sizeof(float);
    const size_t tile = (State::capacity - 512) / bytesPerRow / 32 * 32;
    if (!tile) return headBytes;
    const size_t tiles = (rows + tile - 1) / tile;
    return std::max(headBytes, rows * bytesPerRow + tiles * (State::workspaceBytes + 512));
#else
    return 0;
#endif
}
