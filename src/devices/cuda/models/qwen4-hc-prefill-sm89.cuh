// Included from qwen4-kernels.cu to share the validated sigmoid table and gate.
// Keep FP16 normalized tiles in L2, accumulate the down projection in FP32,
// then consume the up projection directly in the residual mix.
#pragma once

#include "devices/cuda/qwen4-hc-prefill-sm89.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "utils.h"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

namespace fastllm::qwen4 {
namespace sm89_hc {

constexpr int kHc = 4;
constexpr int kWidth = 2048;
constexpr int kFullWidth = kHc * kWidth; // 8192
constexpr int kRank = 256;
constexpr int kTileRows = 1024;
constexpr int kDownSplits = 4;
constexpr int kDownSplitK = kFullWidth / kDownSplits; // 2048
constexpr size_t kDownPartialsBytes = size_t(kDownSplits) * kTileRows * kRank * sizeof(float); // 4 MiB
constexpr size_t kLtWorkspaceBytes = 16ULL << 20;

__device__ __forceinline__ void StEvictLastU4(uint4 *dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ float2 LdCsF2(const float2 *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(src));
    return v;
#else
    return *src;
#endif
}

__device__ __forceinline__ float4 LdCsF4(const float4 *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src));
    return v;
#else
    return *src;
#endif
}

__device__ __forceinline__ void StCsH2(half2 *dst, half2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned u = *reinterpret_cast<const unsigned *>(&v);
    asm volatile("st.global.cs.b32 [%0], %1;" :: "l"(dst), "r"(u) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ float LoadActivationScalar(const void *ptr, int dtype, size_t idx) {
    if (dtype == int(DataType::FLOAT32)) return static_cast<const float *>(ptr)[idx];
    if (dtype == int(DataType::FLOAT16)) return __half2float(static_cast<const half *>(ptr)[idx]);
    return __bfloat162float(static_cast<const __nv_bfloat16 *>(ptr)[idx]);
}

template <bool HasBlock, int BlockKind, bool ComputeInject>
__global__ __launch_bounds__(512, 2)
void CombineNormInjectKernel(
    const float4 *rIn,
    const void *__restrict__ block,
    const void *__restrict__ prevInj,
    int prevInjType,
    const float4 *__restrict__ normW,
    const uint4 *__restrict__ injectW,
    float4 *rOut,
    float *__restrict__ scalesOut,
    uint4 *__restrict__ normH,
    float *__restrict__ nextInj,
    int rows, float eps)
{
    constexpr int F4_PER_STREAM = kWidth / 4; // 512
    constexpr int U4_PER_STREAM = kWidth / 8; // 256
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int stream = tid >> 7;  // 0..3
    const int stid = tid & 127;   // 0..127
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;

    const float gate = HasBlock ? LoadActivationScalar(prevInj, prevInjType, size_t(row) * kHc + stream) : 0.0f;
    const size_t rBase = (size_t(row) * kHc + stream) * F4_PER_STREAM;
    const size_t bBaseU4 = size_t(row) * U4_PER_STREAM;
    const size_t bBaseF4 = size_t(row) * F4_PER_STREAM;

    float4 y[4];
    float sum = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int uIdx = stid + t * 128;
        const int fIdx0 = uIdx * 2;
        const int fIdx1 = fIdx0 + 1;
        float4 v0 = rIn[rBase + fIdx0];
        float4 v1 = rIn[rBase + fIdx1];
        if constexpr (HasBlock) {
            if constexpr (BlockKind == 0) { // FLOAT16
                const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBaseU4 + uIdx);
                const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
                const float2 b3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
                v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
                v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
                v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
                v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
            } else if constexpr (BlockKind == 1) { // FLOAT32
                const float4 b0 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx0);
                const float4 b1 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx1);
                v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
                v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
                v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
                v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
            } else { // BFLOAT16
                const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBaseU4 + uIdx);
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
                const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
                const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
                v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
                v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
                v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
                v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
            }
            rOut[rBase + fIdx0] = v0;
            rOut[rBase + fIdx1] = v1;
        }
        y[t * 2 + 0] = v0;
        y[t * 2 + 1] = v1;
        sum = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sum))));
        sum = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum))));
    }

    __shared__ float sWarp[16], sScale[4], sDot[4][16];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (stid == 0) {
        const int w0 = stream * 4;
        const float tot = (sWarp[w0] + sWarp[w0 + 1]) + (sWarp[w0 + 2] + sWarp[w0 + 3]);
        const float sc = rsqrtf(tot * (1.0f / float(kWidth)) + eps);
        sScale[stream] = sc;
        scalesOut[size_t(row) * kHc + stream] = sc;
    }
    __syncthreads();

    const float sc = sScale[stream];
    float dot[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t nhBase = (size_t(row) * kHc + stream) * U4_PER_STREAM;
    const int wBaseF4 = stream * F4_PER_STREAM;
    const int wBaseU4 = stream * U4_PER_STREAM;

#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int uIdx = stid + t * 128;
        const int fIdx0 = uIdx * 2;
        const int fIdx1 = fIdx0 + 1;
        const float4 nw0 = __ldg(normW + wBaseF4 + fIdx0);
        const float4 nw1 = __ldg(normW + wBaseF4 + fIdx1);
        const float4 y0 = y[t * 2 + 0];
        const float4 y1 = y[t * 2 + 1];
        const half2 h0 = __halves2half2(__float2half_rz(y0.x * sc * nw0.x), __float2half_rz(y0.y * sc * nw0.y));
        const half2 h1 = __halves2half2(__float2half_rz(y0.z * sc * nw0.z), __float2half_rz(y0.w * sc * nw0.w));
        const half2 h2 = __halves2half2(__float2half_rz(y1.x * sc * nw1.x), __float2half_rz(y1.y * sc * nw1.y));
        const half2 h3 = __halves2half2(__float2half_rz(y1.z * sc * nw1.z), __float2half_rz(y1.w * sc * nw1.w));
        uint4 packed{
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1),
            *reinterpret_cast<const uint32_t *>(&h2),
            *reinterpret_cast<const uint32_t *>(&h3)
        };
        StEvictLastU4(normH + nhBase + uIdx, packed);
        if constexpr (ComputeInject) {
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 iw = __ldg(injectW + size_t(g) * (kFullWidth / 8) + wBaseU4 + uIdx);
                const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&iw.x));
                const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&iw.y));
                const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&iw.z));
                const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&iw.w));
                float d = dot[g];
                d = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w1.x, fmaf(f1.y, w1.y, d))));
                d = fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, d))));
                dot[g] = d;
            }
        }
    }
    if constexpr (ComputeInject) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float d = dot[g];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) sDot[g][warp] = d;
        }
        __syncthreads();
        if (tid < 4) {
            float d = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) d += sDot[tid][w];
            const float scaled = __half2float(__float2half_rn(d)) * 0.25f;
            nextInj[size_t(row) * kHc + tid] = (1.0f / (1.0f + expf(-scaled))) * 2.0f;
        }
    }
}

__global__ void SplitK4ReduceSiluVec4Kernel(
    const float4 *__restrict__ partials, uint2 *__restrict__ out, int vec4Count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vec4Count) return;
    const float4 p0 = LdCsF4(partials + i);
    const float4 p1 = LdCsF4(partials + size_t(vec4Count) + i);
    const float4 p2 = LdCsF4(partials + size_t(vec4Count) * 2 + i);
    const float4 p3 = LdCsF4(partials + size_t(vec4Count) * 3 + i);
    auto act = [](float v) -> half {
        const float h = __half2float(__float2half_rn(v));
        return fastllm::cuda_conv::SiluHalfRZ(__fmul_rn(h, 0.25f));
    };
    const half2 h0 = __halves2half2(act((p0.x + p1.x) + (p2.x + p3.x)),
                                    act((p0.y + p1.y) + (p2.y + p3.y)));
    const half2 h1 = __halves2half2(act((p0.z + p1.z) + (p2.z + p3.z)),
                                    act((p0.w + p1.w) + (p2.w + p3.w)));
    out[i] = make_uint2(*reinterpret_cast<const unsigned *>(&h0),
                        *reinterpret_cast<const unsigned *>(&h1));
}

template <bool ArithmeticGate>
__global__ __launch_bounds__(512, 2)
void UpMixKernel(const half *__restrict__ low, const half *__restrict__ up,
                 const float2 *__restrict__ residual, const float *__restrict__ scales,
                 const float2 *__restrict__ affine, const float *__restrict__ table,
                 half2 *__restrict__ output, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    constexpr int M = 128, N = 128, Threads = 512;
    constexpr int WM = 32, WN = 32, NW = 4;
    constexpr int Vectors = (M + N) * 4, Cols = WN / 4;
    __shared__ uint4 buf[2][Vectors];
    const int tid = threadIdx.x, lane = tid & 31;
    const int rowBase = (gridDim.y - 1 - blockIdx.y) * M;
    const int colBase = blockIdx.x * (N / 4);
    const int wm = tid / (32 * NW), wn = (tid / 32) % NW;
    auto offset = [](int r, int c) { return r * 4 + (c ^ ((r >> 1) & 3)); };
    auto copy = [&](int k) {
#pragma unroll
        for (int i = tid; i < Vectors; i += Threads) {
            const int r = i >> 2, c = i & 3;
            const int n = r - M;
            const int channel = colBase + (n / WN) * Cols + ((n / Cols) & 3) * kWidth + n % Cols;
            const int rowIdx = min(rowBase + r, rows - 1);
            const half *src = r < M ? low + size_t(rowIdx) * kRank : up + size_t(channel) * kRank;
            const unsigned p = __cvta_generic_to_shared(&buf[k & 1][offset(r, c)]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(p), "l"(src + k * 32 + c * 8));
        }
        asm volatile("cp.async.commit_group;");
    };
    unsigned acc[WM / 8][WN / 8] = {};
    copy(0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k < 7) copy(k + 1);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            unsigned a[WM / 16][4], b[WN / 16][4];
            auto read = [&](unsigned *v, int r) {
                const unsigned addr = __cvta_generic_to_shared(&buf[k & 1][offset(r + (lane & 15), 2 * t + (lane >> 4))]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
            };
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) read(a[i], wm * WM + i * 16);
#pragma unroll
            for (int j = 0; j < WN / 16; ++j) read(b[j], M + wn * WN + j * 16);
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
                for (int j = 0; j < WN / 8; ++j) {
                    auto *x = a[i], *w = b[j / 2] + (j & 1);
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                        : "+r"(acc[2 * i][j]), "+r"(acc[2 * i + 1][j])
                        : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(w[0]), "r"(w[2]));
                }
            }
        }
    }
    const float4 *scales4 = reinterpret_cast<const float4 *>(scales);
    const int col = (colBase + wn * Cols) / 2 + (lane & 3);
    float2 aff[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) aff[g] = __ldg(affine + g * (kWidth / 2) + col);
#pragma unroll
    for (int i = 0; i < WM / 8; ++i) {
        const int row = rowBase + wm * WM + i * 8 + (lane >> 2);
        if (row >= rows) continue;
        const float4 s4 = __ldg(scales4 + row);
        const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
        float2 xs[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            xs[g] = LdCsF2(residual + size_t(row) * (kFullWidth / 2) + g * (kWidth / 2) + col);
        }
        float2 sum = {};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned h = acc[i][g];
            constexpr auto gate = ArithmeticGate ? Qwen4Gate::Arithmetic : Qwen4Gate::Table;
            const float gx = Qwen4GateValue<gate>(table, h & 65535);
            const float gy = Qwen4GateValue<gate>(table, h >> 16);
            const float a = xs[g].x * sv[g] * aff[g].x;
            const float b = xs[g].y * sv[g] * aff[g].y;
            sum.x = g ? __fmaf_rn(a, gx, sum.x) : __fmul_rn(a, gx);
            sum.y = g ? __fmaf_rn(b, gy, sum.y) : __fmul_rn(b, gy);
        }
        StCsH2(output + size_t(row) * (kWidth / 2) + col,
               __halves2half2(__float2half_rz(sum.x * 0.25f), __float2half_rz(sum.y * 0.25f)));
    }
#endif
}

struct DownPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t wsSize = 0;

    ~DownPlan() {
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lC) cublasLtMatrixLayoutDestroy(lC);
    }
};

// Only immutable descriptors and algorithms are shared between calls.
// Allocate the split-K partials and cuBLASLt workspace with the caller's scratch.
struct DeviceState {
    std::mutex mu;
    cublasLtHandle_t lt = nullptr;
    std::map<int, std::unique_ptr<DownPlan>> plans;
};

static bool InitDownPlan(DownPlan &p, cublasLtHandle_t handle, int rows) {
    cublasOperation_t transpose = CUBLAS_OP_T;
    if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                        sizeof(transpose)) != CUBLAS_STATUS_SUCCESS) return false;
    auto layout = [](cublasLtMatrixLayout_t &out, cudaDataType_t dtype, int rows, int cols,
                     int ld, int64_t stride) {
        const int count = kDownSplits;
        return cublasLtMatrixLayoutCreate(&out, dtype, rows, cols, ld) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(out, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                             &count, sizeof(count)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutSetAttribute(out, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                             &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
    };
    if (!layout(p.lA, CUDA_R_16F, kDownSplitK, kRank, kFullWidth, kDownSplitK) ||
        !layout(p.lB, CUDA_R_16F, kDownSplitK, rows, kFullWidth, kDownSplitK) ||
        !layout(p.lC, CUDA_R_32F, kRank, rows, kRank, int64_t(rows) * kRank)) return false;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    constexpr uint64_t capacity = kLtWorkspaceBytes - kDownPartialsBytes;
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const bool ok = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &capacity, sizeof(capacity)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                            &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoGetHeuristic(handle, p.desc, p.lA, p.lB, p.lC, p.lC,
                                       pref, 1, &result, &returned) == CUBLAS_STATUS_SUCCESS &&
        returned == 1 && result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize <= capacity;
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) return false;
    p.algo = result.algo;
    p.wsSize = result.workspaceSize;
    return true;
}

static const DownPlan *GetDownPlan(DeviceState &st, int rows, std::unique_ptr<DownPlan> &temporary) {
    std::lock_guard<std::mutex> lock(st.mu);
    const auto it = st.plans.find(rows);
    if (it != st.plans.end()) return it->second.get();
    if (!st.lt && cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) return nullptr;
    auto plan = std::make_unique<DownPlan>();
    if (!InitDownPlan(*plan, st.lt, rows)) return nullptr;
    // Always retain the full tile. Bound the number of cached tail shapes.
    auto &slot = rows == kTileRows || st.plans.size() < 16 ? st.plans[rows] : temporary;
    slot = std::move(plan);
    return slot.get();
}

static bool RunDownBatchedSplitK4Silu(cublasLtHandle_t handle, const DownPlan &plan,
                                     int rows, const half *downW, const half *normH,
                                     half *lowRank, void *workspace, cudaStream_t stream) {
    const float one = 1.f, zero = 0.f;
    auto *partials = static_cast<float *>(workspace);
    auto *algoWs = static_cast<uint8_t *>(workspace) + kDownPartialsBytes;
    if (cublasLtMatmul(handle, plan.desc, &one, downW, plan.lA, normH, plan.lB,
                       &zero, partials, plan.lC, partials, plan.lC,
                       &plan.algo, algoWs, plan.wsSize, stream) != CUBLAS_STATUS_SUCCESS) return false;
    const int vec4Count = rows * (kRank / 4);
    SplitK4ReduceSiluVec4Kernel<<<(vec4Count + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4 *>(partials), reinterpret_cast<uint2 *>(lowRank), vec4Count);
    return cudaGetLastError() == cudaSuccess;
}

static bool RangesOverlap(const Data &a, const Data &b) {
    if (!a.cudaData || !b.cudaData) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.cudaData);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.cudaData);
    const uintptr_t a1 = a0 + a.GetBytes();
    const uintptr_t b1 = b0 + b.GetBytes();
    return a0 < b1 && b0 < a1;
}

static bool SupportedActivationType(DataType dt) {
    return dt == FLOAT16 || dt == FLOAT32 || dt == BFLOAT16;
}

} // namespace sm89_hc

bool CanUseSm89HcPrefill(int rows, int fullWidth, int groups, int device) {
    if (rows < 128 || fullWidth != sm89_hc::kFullWidth || groups != sm89_hc::kHc || device < 0 || device >= 64)
        return false;
    std::vector<int> devs{device};
    CudaDeviceScope guard(devs);
    return FastllmCudaRuntimeArch() == 89 &&
           DecodeFusion::Current().hasLocalKernels() &&
           !FastllmCudaGraphIsCapturingFast() &&
           Qwen4HasKernelImage<sm89_hc::UpMixKernel<true>, 89>();
}

bool TrySm89HcPrefill(const Data &input, const Data *block, const Data *previous,
                      const Data &norm, const Data &down, const Data &up, const Data *inject,
                      int groups, float eps, Data &residual, Data &mixed, Data *injection,
                      Data *mixedHalf) {
    using namespace sm89_hc;
    if (mixedHalf != nullptr) return false;
    if (groups != kHc || !std::isfinite(eps) || eps < 0.0f) return false;
    if (input.dataDevice != CUDA || input.dataDeviceIds.size() != 1 ||
        input.dataType != FLOAT32 || input.dims.size() != 3 || input.dims[0] != 1 ||
        input.dims[2] != kFullWidth) return false;
    const int rows = input.dims[1];
    const int device = input.dataDeviceIds.front();
    if (!CanUseSm89HcPrefill(rows, kFullWidth, groups, device)) return false;

    const bool hasBlock = (block != nullptr && previous != nullptr);
    if (bool(block) != bool(previous)) return false;
    const bool computeInject = (inject != nullptr && injection != nullptr);
    if (bool(inject) != bool(injection)) return false;

    const auto &devs = input.dataDeviceIds;
    if (!DenseOn(input, devs) || !DenseOn(norm, devs) || !DenseOn(down, devs) || !DenseOn(up, devs))
        return false;
    if (norm.dataType != FLOAT32 || norm.Count(0) != size_t(kFullWidth)) return false;
    if (down.dataType != FLOAT16 || down.dims != std::vector<int>{kRank, kFullWidth}) return false;
    if (up.dataType != FLOAT16 || up.dims != std::vector<int>{kFullWidth, kRank}) return false;
    if (mixed.dataType != FLOAT16 || !DenseOn(mixed, devs) || mixed.Count(0) != size_t(rows) * kWidth)
        return false;

    if (hasBlock) {
        if (!DenseOn(*block, devs) || !DenseOn(*previous, devs) ||
            !SupportedActivationType(block->dataType) || !SupportedActivationType(previous->dataType) ||
            block->Count(0) != size_t(rows) * kWidth || previous->Count(0) != size_t(rows) * kHc)
            return false;
        if (!DenseOn(residual, devs) || residual.dataType != FLOAT32 ||
            residual.Count(0) != size_t(rows) * kFullWidth) return false;
        if (&input == &residual && (input.isFake || input.cudaDataBorrowed)) return false;
        if (input.cudaData != residual.cudaData && RangesOverlap(input, residual)) return false;
        if (RangesOverlap(residual, *block) || RangesOverlap(residual, *previous) ||
            RangesOverlap(residual, norm) || RangesOverlap(residual, down) || RangesOverlap(residual, up))
            return false;
    }
    if (computeInject) {
        if (!DenseOn(*inject, devs) || inject->dataType != FLOAT16 ||
            inject->dims != std::vector<int>{kHc, kFullWidth} ||
            !DenseOn(*injection, devs) || injection->dataType != FLOAT32 ||
            injection->Count(0) != size_t(rows) * kHc)
            return false;
        if (RangesOverlap(*injection, mixed) || RangesOverlap(*injection, input) ||
            (hasBlock && (RangesOverlap(*injection, residual) || RangesOverlap(*injection, *block) ||
                          RangesOverlap(*injection, *previous))))
            return false;
    }
    if (RangesOverlap(mixed, input) || RangesOverlap(mixed, norm) || RangesOverlap(mixed, down) ||
        RangesOverlap(mixed, up) || (hasBlock && (RangesOverlap(mixed, residual) || RangesOverlap(mixed, *block))))
        return false;

    // 16-byte alignment check for all vectorized loads/stores and cp.async
    auto aligned16 = [](const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    if (!aligned16(input.cudaData) || !aligned16(norm.cudaData) || !aligned16(down.cudaData) ||
        !aligned16(up.cudaData) || !aligned16(mixed.cudaData)) return false;
    if (hasBlock && (!aligned16(block->cudaData) || !aligned16(residual.cudaData))) return false;
    if (computeInject && !aligned16(inject->cudaData)) return false;

    CudaDeviceScope guard(devs);
    const cudaStream_t stream = cudaStreamPerThread;
    // Resolve both plans before the first in-place residual update.
    static DeviceState states[64];
    DeviceState &st = states[device];
    bool arithmetic = false;
    const float *sigmoidTable = Qwen4PromotedSigmoidTable(&arithmetic);
    if (!sigmoidTable) return false;
    const int maxTile = std::min(rows, kTileRows);
    const int tail = rows % kTileRows;
    std::unique_ptr<DownPlan> temporary;
    const auto *fullPlan = GetDownPlan(st, maxTile, temporary);
    const auto *tailPlan = tail && rows > kTileRows ? GetDownPlan(st, tail, temporary) : fullPlan;
    if (!fullPlan || !tailPlan) return false;
    const size_t normHBytes = size_t(maxTile) * kFullWidth * sizeof(half);
    const size_t lowRankBytes = size_t(maxTile) * kRank * sizeof(half);
    const size_t scalesBytes = size_t(maxTile) * kHc * sizeof(float);
    const size_t offLow = (normHBytes + 255u) & ~size_t(255u);
    const size_t offScales = (offLow + lowRankBytes + 255u) & ~size_t(255u);
    const size_t offWorkspace = (offScales + scalesBytes + 255u) & ~size_t(255u);
    const size_t totalScratch = offWorkspace + kLtWorkspaceBytes;

    void *scratchRaw = nullptr;
    if (FastllmCudaTryMalloc(&scratchRaw, totalScratch) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS || !scratchRaw)
        return false;
    std::unique_ptr<void, decltype(&FastllmCudaFree)> scratchGuard(scratchRaw, FastllmCudaFree);

    half *normH = static_cast<half *>(scratchRaw);
    half *lowRank = reinterpret_cast<half *>(static_cast<uint8_t *>(scratchRaw) + offLow);
    float *scales = reinterpret_cast<float *>(static_cast<uint8_t *>(scratchRaw) + offScales);

    const float4 *rInBase = static_cast<const float4 *>(input.cudaData);
    float4 *rOutBase = hasBlock ? static_cast<float4 *>(residual.cudaData) : nullptr;
    const float4 *normWPtr = static_cast<const float4 *>(norm.cudaData);
    const uint4 *injectWPtr = computeInject ? static_cast<const uint4 *>(inject->cudaData) : nullptr;
    const half *downWPtr = static_cast<const half *>(down.cudaData);
    const half *upWPtr = static_cast<const half *>(up.cudaData);
    half2 *mixedBase = static_cast<half2 *>(mixed.cudaData);
    float *nextInjBase = computeInject ? static_cast<float *>(injection->cudaData) : nullptr;

    const int blockKind = !hasBlock ? 0
        : (block->dataType == FLOAT16 ? 0 : (block->dataType == FLOAT32 ? 1 : 2));
    const int prevInjType = hasBlock ? int(previous->dataType) : int(FLOAT32);
    const size_t blockElemBytes = hasBlock ? (block->dataType == FLOAT32 ? 4u : 2u) : 0u;
    const size_t prevInjElemBytes = hasBlock ? (previous->dataType == FLOAT32 ? 4u : 2u) : 0u;

    for (int first = 0; first < rows; first += kTileRows) {
        const int cnt = std::min(kTileRows, rows - first);
        const float4 *rInTile = rInBase + size_t(first) * (kFullWidth / 4);
        float4 *rOutTile = hasBlock ? (rOutBase + size_t(first) * (kFullWidth / 4)) : nullptr;
        const void *blkTile = hasBlock
            ? static_cast<const uint8_t *>(block->cudaData) + size_t(first) * kWidth * blockElemBytes
            : nullptr;
        const void *prevTile = hasBlock
            ? static_cast<const uint8_t *>(previous->cudaData) + size_t(first) * kHc * prevInjElemBytes
            : nullptr;
        float *nextInjTile = computeInject ? (nextInjBase + size_t(first) * kHc) : nullptr;

        auto launchA = [&](auto hasB, auto bKind, auto doInj) {
            CombineNormInjectKernel<decltype(hasB)::value, decltype(bKind)::value, decltype(doInj)::value>
                <<<cnt, 512, 0, stream>>>(
                    rInTile, blkTile, prevTile, prevInjType,
                    normWPtr, injectWPtr, rOutTile, scales,
                    reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
        };
        if (!hasBlock) {
            if (computeInject) launchA(std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
            else launchA(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
        } else if (blockKind == 0) {
            if (computeInject) launchA(std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{});
            else launchA(std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{});
        } else if (blockKind == 1) {
            if (computeInject) launchA(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
            else launchA(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
        } else {
            if (computeInject) launchA(std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
            else launchA(std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
        }

        const DownPlan &plan = *(cnt == kTileRows ? fullPlan : tailPlan);
        if (!RunDownBatchedSplitK4Silu(st.lt, plan, cnt, downWPtr, normH, lowRank,
                                      static_cast<uint8_t *>(scratchRaw) + offWorkspace, stream)) {
            AssertInFastLLM(first == 0 && !hasBlock, "SM89 HC down cuBLASLt failed after residual update.");
            return false;
        }

        const float2 *resForUp = reinterpret_cast<const float2 *>(hasBlock ? rOutTile : rInTile);
        const dim3 upGrid(kWidth / 32, (cnt + 127) / 128);
        if (arithmetic) {
            UpMixKernel<true><<<upGrid, 512, 0, stream>>>(
                lowRank, upWPtr, resForUp, scales,
                reinterpret_cast<const float2 *>(normWPtr), sigmoidTable,
                mixedBase + size_t(first) * (kWidth / 2), cnt);
        } else {
            UpMixKernel<false><<<upGrid, 512, 0, stream>>>(
                lowRank, upWPtr, resForUp, scales,
                reinterpret_cast<const float2 *>(normWPtr), sigmoidTable,
                mixedBase + size_t(first) * (kWidth / 2), cnt);
        }
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "SM89 fused HC prefill kernel launch failed.");
    return true;
}

} // namespace fastllm::qwen4
