#include <optional>
#include <type_traits>
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "fastllm-native-lowbit-prefill.cuh"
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
inline Plan *GetPlan(State &s, int bits, int M, int N, int K, cudaDataType_t outputType = CUDA_R_32F) {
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
        auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
        uint8_t *sw = s.scratch + align(size_t(N) * K / 2);
        uint8_t *sx = sw + align(size_t(N) * K / 16) + align(size_t(M) * K / 2);
        if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)) !=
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
    State *s = GetState(!captured);
    if (!s || M < 32 || M > 4096 || N % 16 || K % 16 || uintptr_t(output) % 4 || uintptr_t(scales) % 16 ||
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
    if (!captured) Tune(*s, *p, weight, q, tmp);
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
__device__ inline size_t ScaleIndex(int row, int group, int groups) {
    return (size_t(row / 128) * (groups / 4) + group / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 +
           group % 4;
}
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
template <bool TmaScale = false, bool Residual = false>
static __global__ void QuantFp4(const half *input, uint8_t *output, uint8_t *scales, float *global,
                                int K, int inputRows, uint8_t *correction = nullptr, uint8_t *correctionScales = nullptr) {
    int row = blockIdx.x;
    if (row >= inputRows) {
        for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
            output[size_t(row) * K / 2 + i] = 0;
            if constexpr (Residual) correction[size_t(row) * K / 2 + i] = 0;
        }
        for (int g = threadIdx.x; g < K / 16; g += blockDim.x) {
            scales[ScaleIndex(row, g, K / 16)] = 0;
            if constexpr (Residual) correctionScales[ScaleIndex(row, g, K / 16)] = 0;
        }
        if (!threadIdx.x) global[row] = 1.f;
        return;
    }
    float maxv = 0;
    for (int k = threadIdx.x; k < K; k += 256)
        maxv = fmaxf(maxv, fabsf(__half2float(input[size_t(row) * K + k])));
    float scale = fmaxf(RowMax(maxv) / (448.f * 6), 1.e-12f);
    if (!threadIdx.x)
        global[row] = scale;
    for (int g = threadIdx.x; g < K / 16; g += 256) {
        float v[16], mx = 0;
        for (int j = 0; j < 16; j++) {
            v[j] = __half2float(input[size_t(row) * K + g * 16 + j]);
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
            correctionScales[scaleOffset] = rs.__x;
        }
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
static __global__ void FinishCompactFp4(const float *products, half *output, const float *rowScales,
                                       const float *outer, const half *bias, int tile, int paddedN, int N) {
    int row = blockIdx.y, n = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (n >= N) return;
    const float *p = products + size_t(row) * paddedN + n;
    float4 a = *reinterpret_cast<const float4 *>(p);
    float4 b = *reinterpret_cast<const float4 *>(p + size_t(tile) * paddedN);
    float4 w = *reinterpret_cast<const float4 *>(outer + n);
    float scale = rowScales[row];
    half2 lo = __floats2half2_rn((a.x + b.x) * scale * w.x, (a.y + b.y) * scale * w.y);
    half2 hi = __floats2half2_rn((a.z + b.z) * scale * w.z, (a.w + b.w) * scale * w.w);
    if (bias) {
        lo = __hadd2(lo, *reinterpret_cast<const half2 *>(bias + n));
        hi = __hadd2(hi, *reinterpret_cast<const half2 *>(bias + n + 2));
    }
    half *dest = output + size_t(row) * N + n;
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
                   int keyHeads, int valueHeads, int headDim) {
#ifndef CUDA_NO_TENSOR_CORE
    if (n < 2048 || k < 2048 || n % 8 || k % 64 || !CompactGemvArch(input, weight, output)) return false;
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
        CompactNvfp4Gemv<true, true><<<n / Channels, Warps * 32, 0, cudaStreamPerThread>>>(
            input, weight, nullptr, output, k, shift(headTiles), shift(keyHeads), valueHeads / keyHeads);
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

bool Fp4Compact(const half *input, const uint8_t *weight, const half *bias, half *output,
                int M, int N, int K) {
#ifndef CUDA_NO_TENSOR_CORE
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
    if (M < 128 || N <= 0 || N % 4 || N > INT_MAX - 127 || K <= 0 || K % 64 ||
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
    Plan *p = GetPlan(*s, 4, 2 * tile, paddedN, K);
    if (!p) return false;
    uint8_t *qw = s->scratch, *sw = qw + codesBytes, *qx = sw + scaleBytes;
    uint8_t *rx = qx + size_t(tile) * K / 2, *sx = rx + size_t(tile) * K / 2;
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
    bool ok = true;
    for (int first = 0; first < M; ) {
        const int rows = std::min(tile, M - first);
        QuantFp4<false, true><<<tile, 256, 0, cudaStreamPerThread>>>(
            input + size_t(first) * K, qx, sx, gx, K, rows, rx, rs);
        CheckCuda(cudaGetLastError(), "compact FP4 activation quantization");
        if (cublasLtMatmul(s->handle, p->op, &one, qw, p->a, qx, p->b, &zero, tmp, p->c, tmp, p->c,
                           &p->algo, s->workspace, State::workspaceBytes, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        FinishCompactFp4<<<dim3((N + 1023) / 1024, rows), 256, 0, cudaStreamPerThread>>>(
            tmp, output + size_t(first) * N, gx, outer, bias, tile, paddedN, N);
        CheckCuda(cudaGetLastError(), "compact FP4 output");
        first += rows;
    }
    CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "compact FP4 completion");
    return ok;  // Plain Linear fallback overwrites all output rows.
}
template <int Mode>
static __global__ void ScaleFp4Output(const float *input, half *output, const float *xs, const float *global,
                                      const half *bias, int M, int N) {
    int width = Mode == 1 ? N / 2 : N, row = blockIdx.y, n = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (n >= width)
        return;
    size_t i = size_t(row) * width + n;
    float factor = xs[row] * (*global / 128);
    float4 v = *reinterpret_cast<const float4 *>(input + size_t(row) * N + n);
    half2 lo = __floats2half2_rn(v.x * factor, v.y * factor),
          hi = __floats2half2_rn(v.z * factor, v.w * factor);
    if (bias) {
        lo = __hadd2(lo, *reinterpret_cast<const half2 *>(bias + n));
        hi = __hadd2(hi, *reinterpret_cast<const half2 *>(bias + n + 2));
    }
    if constexpr (Mode == 1) {
        float4 u = *reinterpret_cast<const float4 *>(input + size_t(row) * N + n + width);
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
         const half *bias, half *output, int M, int N, int packedN, int K, int mode, bool nativeLayout) {
    if (!LinearPrefillEnabled(4, M, N, K) || !Supported(4) || !input || !weight || !scales ||
        !global || !output || N <= 0 || K <= 0 || packedN < N || packedN % 64 || mode < 0 || mode > 2 ||
        uintptr_t(weight) % 16 || uintptr_t(input) % 4)
        return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone)
        return false;
    State *s = GetState();
    if (!s || N % 128 || K % 64 || uintptr_t(output) % 4 || (bias && uintptr_t(bias) % 4))
        return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    CheckCuda(cudaStreamWaitEvent(cudaStreamPerThread, s->ready, 0), "native FP4 scratch dependency");
    const int outputRows = M;
    // Native-layout small/unaligned prefills can pad the quantized activations,
    // without materializing a second FP16 weight matrix. Decode stays W4A16.
    if (nativeLayout && M > 8 && M <= 4096) M = (M + 127) / 128 * 128;
    if (M < 128 || M > 4096 || M % 128)
        return false;
    bool useTma = false;
#ifdef FASTLLM_NATIVE_PREFILL_SM120
    useTma = !bias && Nvfp4TmaCanRun(outputRows, N, K, mode);
#endif
    auto aligned = [](size_t n) { return (n + 255) & ~size_t(255); };
    size_t wb = aligned(size_t(N) * K / 2), wsb = aligned(size_t(N) * K / 16),
           xb = aligned(size_t(M) * K / 2), xsb = aligned(size_t(useTma ? (M + 255) / 256 * 256 : M) * K / 16), xgb = aligned(size_t(M) * 4),
           ob = size_t(M) * N * 4;
    size_t inputBytes = wb + wsb + xb + xsb + xgb;
    if (inputBytes > State::capacity || (!useTma && inputBytes + ob > State::capacity))
        return false;
    uint8_t *qw = s->scratch, *sw = qw + wb, *qx = sw + wsb, *sx = qx + xb;
    float *gx = reinterpret_cast<float *>(sx + xsb), *tmp = reinterpret_cast<float *>(sx + xsb + xgb);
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
        QuantFp4<true><<<outputRows, 256, 0, cudaStreamPerThread>>>(input, qx, sx, gx, K, outputRows);
        CheckCuda(cudaGetLastError(), "native FP4 TMA quantization");
        if (TryNvfp4Tma(qx, sx, qw, sw, gx, global, output, outputRows, N, K, mode)) {
            CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 TMA completion");
            return true;
        }
        // A descriptor/layout miss must regenerate the cuBLAS scale layout;
        // the packed activation values and model weights are unchanged.
    }
#endif
    if (inputBytes + ob > State::capacity) {
        CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 capacity fallback");
        return false;
    }
    Plan *p = GetPlan(*s, 4, M, N, K);
    if (!p) {
        CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 plan fallback");
        return false;
    }
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx, sizeof(sx)) !=
            CUBLAS_STATUS_SUCCESS) {
        CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 descriptor fallback");
        return false;
    }
    QuantFp4<false><<<M, 256, 0, cudaStreamPerThread>>>(input, qx, sx, gx, K, outputRows);
    CheckCuda(cudaGetLastError(), "native FP4 quantization");
    Tune(*s, *p, qw, qx, tmp);
    if (!p->valid) {
        CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native FP4 fallback event");
        return false;
    }
    const float alpha = 1, beta = 0;
    auto status = cublasLtMatmul(s->handle, p->op, &alpha, qw, p->a, qx, p->b, &beta, tmp, p->c, tmp, p->c,
                                 &p->algo, s->workspace, State::workspaceBytes, cudaStreamPerThread);
    if (status == CUBLAS_STATUS_SUCCESS) {
        if (mode == 1)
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
    CheckCuda(cudaEventRecord(s->ready, cudaStreamPerThread), "native prefill completion event");
    return status == CUBLAS_STATUS_SUCCESS;
}
static size_t Fp8HeadScratchBytes(int m, int n, int k, bool draft, const char *setting) {
#ifdef CUDA_NO_TENSOR_CORE
    return 0;
#endif
    // The weight-only row kernel wins at up to 16 rows. Above that, a
    // scaled GEMM can read the wide FP8 vocabulary without unpacking it.
    bool useScaledHead = false;
#ifdef FASTLLM_HAS_FP8_SCALED_HALF_SM120
    useScaledHead = !draft && m > 16 && m % 4 == 0 && k % 128 == 0 && n % 128 == 0;
#endif
    if ((!useScaledHead && m < 256) || m > 65535 || k <= 0 || k % 16 || n < 32768 || n % 16 ||
        !ResolvePrefillSwitch(setting, true) ||
        FastllmCudaRuntimeArch() != 120 || !Supported(8)) return 0;
    const size_t qbytes = (size_t(m) * k + 255) & ~size_t(255);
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

bool Fp8DraftScores(const __nv_bfloat16 *input, const uint8_t *weight, const float *scales, half *out,
                    int m, int n, int k, void *scratch, size_t bytes) {
    const size_t qbytes = (size_t(m) * k + 255) & ~size_t(255);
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
    const size_t qbytes = (size_t(m) * k + 255) & ~size_t(255);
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
bool Fp4CompactAdd(const half *, const uint8_t *, half *, int, int, int, int, int) { return false; }
bool Fp4Compact(const half *, const uint8_t *, const half *, half *, int, int, int) { return false; }
bool Fp4(const half *, const uint32_t *, const uint8_t *, const float *, const half *, half *, int, int, int,
         int, int, bool) {
    return false;
}
} // namespace fastllm_native_prefill
#endif

bool fastllm_native_prefill::Fp8BFloat16(const __nv_bfloat16 *input, const uint8_t *weight, const float *bias,
                __nv_bfloat16 *output, int m, int n, int k) {
    return Fp8BFloat16(input, weight, bias, output, m, n, k, nullptr);
}

size_t fastllm::FastllmCudaNativeFp8GraphScratchBytes(const Data &weight, int rows) {
#if CUDART_VERSION >= 12080
    using namespace fastllm_native_prefill;
    if (rows <= 16 || weight.dataType != DataType::FP8_E4M3 ||
        weight.dims.size() != 2 || weight.IsRepacked || weight.blockK != 1) return 0;
    const int n = weight.dims[0], k = weight.dims[1];
    if (n < 16 || k < 16 || n % 16 || k % 16 || weight.blockM < k) return 0;
    const size_t headBytes = Fp8VerifyScratchBytes(rows, n, k);
    // A head with an unsupported bias or view can still select the generic
    // projection. Reserve the larger scratch request for either dispatch.
    if (rows < 32 || rows > 4096 || !LinearPrefillEnabled(8, rows, n, k) || !Supported(8)) return headBytes;
    const size_t bytesPerRow = size_t(k) + sizeof(float) + size_t(n) * sizeof(float);
    const size_t tile = (State::capacity - 512) / bytesPerRow / 32 * 32;
    if (!tile) return headBytes;
    const size_t tiles = (rows + tile - 1) / tile;
    return std::max(headBytes, rows * bytesPerRow + tiles * (State::workspaceBytes + 512));
#else
    return 0;
#endif
}
