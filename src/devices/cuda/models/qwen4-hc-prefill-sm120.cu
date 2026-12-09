// Native SM120 fused Hyper-Connections prefill (FP32 residual, FP16 weights/activations, FP32 MMA acc).
// Stage A: streaming FP32 combine + grouped RMSNorm -> L2-resident FP16 norm + fused 4-stream inject dot.
// Stage B: cuBLASLt FP16xFP16->FP16 (FP32 acc) low-rank down projection (N=256) + vectorized SiLU(x/4).
// Stage C: warp-specialized SM120 TMA fused up projection + sigmoid + 4-stream mix (zero [T, 8192] materialization).
#include "devices/cuda/qwen4-hc-prefill-sm120.h"
#include "utils.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace fastllm {
namespace {

constexpr int HC = 4;
constexpr int N = 2048;
constexpr int D = HC * N; // 8192
constexpr int LR = 256;

__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float4 ld_cs_f4(const float4 *p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_f4(float4 *p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void st_wb_u4(uint4 *p, uint4 v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t *b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, int parity) {
    asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_2d(void *dst, const CUtensorMap *map, int x, int y, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(smem)));
}
__device__ __forceinline__ float sigmoid_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(t, 0.5f, 0.5f);
}
__device__ __forceinline__ void mma_f32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz64B(int row, int ch8) {
    return row * 32 + ((ch8 ^ ((row >> 1) & 3)) << 3);
}

// Stage A: 1 CTA = 1 token, 4 streams x 128 threads = 512 threads.
// Each thread processes 2 x 8 = 16 elements (4 float4 of R = 2 uint4 of half).
template <bool HasBlock, bool BlockIsFp32, bool ComputeInject>
__global__ __launch_bounds__(512, 2)
void HcCombineNormInjectKernel(
    const float4 *__restrict__ rIn,
    const void *__restrict__ block,
    const float *__restrict__ prevInj,
    const float4 *__restrict__ normW,
    const uint4 *__restrict__ injectW, // [4, D/8]
    float4 *__restrict__ rOut,
    uint4 *__restrict__ normH,         // [rows, D/8]
    float *__restrict__ nextInj,       // [rows, 4]
    int rows, float eps)
{
    constexpr int F4_PER_STREAM = N / 4; // 512
    constexpr int U4_PER_STREAM = N / 8; // 256
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int stream = tid >> 7;   // 0..3
    const int stid = tid & 127;    // 0..127
    const int warp = tid >> 5;     // 0..15
    const int lane = tid & 31;

    const float gate = HasBlock ? prevInj[size_t(row) * HC + stream] : 0.0f;
    const size_t rBase = (size_t(row) * HC + stream) * F4_PER_STREAM;
    const size_t bBaseU4 = size_t(row) * U4_PER_STREAM;
    const size_t bBaseF4 = size_t(row) * F4_PER_STREAM;

    float4 y[4]; // 2 iterations of 8 elements = 4 float4
    float sum = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int uIdx = stid + t * 128; // 0..255 (index in uint4 of 8 elems)
        const int fIdx0 = uIdx * 2;
        const int fIdx1 = fIdx0 + 1;
        float4 v0 = ld_cs_f4(rIn + rBase + fIdx0);
        float4 v1 = ld_cs_f4(rIn + rBase + fIdx1);
        if constexpr (HasBlock) {
            if constexpr (BlockIsFp32) {
                const float4 b0 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx0);
                const float4 b1 = __ldg(static_cast<const float4 *>(block) + bBaseF4 + fIdx1);
                v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
                v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
                v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
                v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
            } else {
                const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBaseU4 + uIdx);
                const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
                const float2 b3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
                v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
                v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
                v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
                v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
            }
            st_cs_f4(rOut + rBase + fIdx0, v0);
            st_cs_f4(rOut + rBase + fIdx1, v1);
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
        const float tot = sWarp[w0] + sWarp[w0 + 1] + sWarp[w0 + 2] + sWarp[w0 + 3];
        sScale[stream] = rsqrtf(tot * (1.0f / float(N)) + eps);
    }
    __syncthreads();

    const float sc = sScale[stream];
    float dot[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t nhBase = (size_t(row) * HC + stream) * U4_PER_STREAM;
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
        const half2 h0 = __floats2half2_rn(y0.x * sc * nw0.x, y0.y * sc * nw0.y);
        const half2 h1 = __floats2half2_rn(y0.z * sc * nw0.z, y0.w * sc * nw0.w);
        const half2 h2 = __floats2half2_rn(y1.x * sc * nw1.x, y1.y * sc * nw1.y);
        const half2 h3 = __floats2half2_rn(y1.z * sc * nw1.z, y1.w * sc * nw1.w);
        uint4 packed{
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1),
            *reinterpret_cast<const uint32_t *>(&h2),
            *reinterpret_cast<const uint32_t *>(&h3)
        };
        st_wb_u4(normH + nhBase + uIdx, packed);
        if constexpr (ComputeInject) {
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 iw = __ldg(injectW + size_t(g) * (D / 8) + wBaseU4 + uIdx);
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
            nextInj[size_t(row) * HC + tid] = (1.0f / (1.0f + expf(-d * 0.25f))) * 2.0f;
        }
    }
}

__global__ void SiluDiv4HalfInplaceKernel(half2 *__restrict__ x, int count2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count2) return;
    const float2 v = __half22float2(x[idx]);
    const float a = v.x * 0.25f, b = v.y * 0.25f;
    x[idx] = __floats2half2_rn(a * sigmoid_tanh(a), b * sigmoid_tanh(b));
}

struct TmaUpSmem {
    alignas(128) half A[3][128 * 32];
    alignas(128) half B[3][128 * 32];
    alignas(8) uint64_t full[3], empty[3], epiBar;
};

__global__ __launch_bounds__(288, 2)
void HcUpMixTmaFp32AccKernel(
    const __grid_constant__ CUtensorMap mapL,
    const __grid_constant__ CUtensorMap mapW,
    const __grid_constant__ CUtensorMap mapN,
    half *__restrict__ mixedOut, int T)
{
    constexpr int BM = 128, BD = 32, BN = HC * BD, BK = 32, ST = 3, KT = LR / BK;
    extern __shared__ __align__(128) unsigned char rawSmem[];
    auto &sm = *reinterpret_cast<TmaUpSmem *>(rawSmem);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) { mbar_init(&sm.full[s], 1); mbar_init(&sm.empty[s], 8); }
        mbar_init(&sm.epiBar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (warp == 8) {
        if (lane == 0) {
            constexpr int txBytes = (BM + BN) * BK * 2;
            for (int kt = 0; kt < KT; ++kt) {
                const int st = kt % ST;
                if (kt >= ST) mbar_wait(&sm.empty[st], ((kt / ST) - 1) & 1);
                mbar_expect(&sm.full[st], txBytes);
                tma_2d(sm.A[st], &mapL, kt * BK, t0, &sm.full[st]);
#pragma unroll
                for (int s = 0; s < HC; ++s)
                    tma_2d(sm.B[st] + s * BD * BK, &mapW, kt * BK, s * N + d0, &sm.full[st]);
            }
            // Overlap 4-stream normH TMA into freed stages 0 and 2 while consumers execute kt=7 (stage 1).
            static_assert(KT == 8 && ST == 3, "Overlapped normH TMA assumes KT=8, ST=3");
            mbar_wait(&sm.empty[2], 1); // kt=5 finished using stage 2
            mbar_wait(&sm.empty[0], 0); // kt=6 finished using stage 0
            mbar_expect(&sm.epiBar, HC * BM * BD * 2);
            tma_2d(sm.A[0], &mapN, 0 * N + d0, t0, &sm.epiBar);
            tma_2d(sm.A[2], &mapN, 1 * N + d0, t0, &sm.epiBar);
            tma_2d(sm.B[0], &mapN, 2 * N + d0, t0, &sm.epiBar);
            tma_2d(sm.B[2], &mapN, 3 * N + d0, t0, &sm.epiBar);
        }
        return;
    }

    const int wm = warp & 3, wd = warp >> 2;
    float acc[2][HC][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int dt = 0; dt < 2; ++dt)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[m][s][dt][e] = 0.0f;

    const int aRowLane = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int aChBase = (lane >> 4) & 1;
    const int bRowLane = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int bChBase = (lane >> 3) & 1;

#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int st = kt % ST;
        mbar_wait(&sm.full[st], (kt / ST) & 1);
        const half *aTile = sm.A[st];
        const half *bTile = sm.B[st];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t aF[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m)
                ldsm4(aF[m], aTile + swz64B(wm * 32 + m * 16 + aRowLane, kk * 2 + aChBase));
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                uint32_t bF[4];
                ldsm4(bF, bTile + swz64B(s * BD + wd * 16 + bRowLane, kk * 2 + bChBase));
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_f32(acc[m][s][0], aF[m], bF[0], bF[1]);
                    mma_f32(acc[m][s][1], aF[m], bF[2], bF[3]);
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[st]);
    }

    mbar_wait(&sm.epiBar, 0);
    // Ensure all 8 consumer warps finished reading sm.A[1] (kt=7) before reusing it as outSmem.
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const half *nPtr[HC] = {sm.A[0], sm.A[2], sm.B[0], sm.B[2]};
    half *outSmem = sm.A[1];

    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int lr0 = wm * 32 + m * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int ld = wd * 16 + dt * 8 + t * 2;
            const int ch8 = ld >> 3, off8 = ld & 7;
            const int idx0 = swz64B(lr0, ch8) + off8;
            const int idx1 = swz64B(lr1, ch8) + off8;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float2 xf0 = __half22float2(*reinterpret_cast<const half2 *>(nPtr[s] + idx0));
                const float2 xf1 = __half22float2(*reinterpret_cast<const half2 *>(nPtr[s] + idx1));
                s0 = fmaf(xf0.x, sigmoid_tanh(acc[m][s][dt][0]), s0);
                s1 = fmaf(xf0.y, sigmoid_tanh(acc[m][s][dt][1]), s1);
                s2 = fmaf(xf1.x, sigmoid_tanh(acc[m][s][dt][2]), s2);
                s3 = fmaf(xf1.y, sigmoid_tanh(acc[m][s][dt][3]), s3);
            }
            *reinterpret_cast<half2 *>(outSmem + lr0 * 32 + ld) = __floats2half2_rn(s0 * 0.25f, s1 * 0.25f);
            *reinterpret_cast<half2 *>(outSmem + lr1 * 32 + ld) = __floats2half2_rn(s2 * 0.25f, s3 * 0.25f);
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    for (int id = tid; id < BM * 4; id += 256) {
        const int row = id >> 2, ch = id & 3;
        if (t0 + row < T) {
            reinterpret_cast<uint4 *>(mixedOut + size_t(t0 + row) * N + d0)[ch] =
                reinterpret_cast<const uint4 *>(outSmem + row * 32)[ch];
        }
    }
}

struct DownLtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct DeviceHcState {
    cublasLtHandle_t lt = nullptr;
    bool smemConfigured = false;
    std::map<int, DownLtPlan> plans;
    std::map<const void *, CUtensorMap> mapWCache;
};

std::mutex gHcStateMutex;
DeviceHcState gHcStates[64];

bool RunDownLt(int device, int rows, const half *downW, const half *normH,
               half *lowRank, void *ws, size_t wsBytes, cudaStream_t stream) {
    if (device < 0 || device >= 64) return false;
    cublasLtHandle_t lt = nullptr;
    DownLtPlan plan{};
    {
        std::lock_guard<std::mutex> lock(gHcStateMutex);
        auto &st = gHcStates[device];
        if (!st.lt) {
            if (cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) return false;
        }
        lt = st.lt;
        auto it = st.plans.find(rows);
        if (it == st.plans.end()) {
            DownLtPlan p{};
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16F, D, LR, D) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16F, D, rows, D) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16F, LR, rows, LR) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));
                    cublasLtMatmulHeuristicResult_t res[12]{};
                    int found = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(lt, p.desc, p.lA, p.lB, p.lC, p.lC, pref, 12, res, &found) == CUBLAS_STATUS_SUCCESS &&
                        found > 0) {
                        const float a1 = 1.0f, b0 = 0.0f;
                        float bestMs = 1e30f;
                        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                        const bool canTime = (found > 1) && (rows >= 1024) &&
                                             !FastllmCudaGraphIsCapturingFast() &&
                                             cudaEventCreate(&ev0) == cudaSuccess &&
                                             cudaEventCreate(&ev1) == cudaSuccess;
                        for (int i = 0; i < found; ++i) {
                            if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsBytes) continue;
                            if (!p.valid) { p.algo = res[i].algo; p.valid = true; }
                            if (!canTime) break;
                            if (cublasLtMatmul(lt, p.desc, &a1, downW, p.lA, normH, p.lB, &b0,
                                               lowRank, p.lC, lowRank, p.lC, &res[i].algo, ws, wsBytes, stream) != CUBLAS_STATUS_SUCCESS)
                                continue;
                            cudaEventRecord(ev0, stream);
                            for (int r = 0; r < 3; ++r) {
                                cublasLtMatmul(lt, p.desc, &a1, downW, p.lA, normH, p.lB, &b0,
                                               lowRank, p.lC, lowRank, p.lC, &res[i].algo, ws, wsBytes, stream);
                            }
                            cudaEventRecord(ev1, stream);
                            if (cudaEventSynchronize(ev1) == cudaSuccess) {
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < bestMs) {
                                    bestMs = ms;
                                    p.algo = res[i].algo;
                                    p.valid = true;
                                }
                            }
                        }
                        if (ev0) cudaEventDestroy(ev0);
                        if (ev1) cudaEventDestroy(ev1);
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
            if (!p.valid) {
                if (p.desc) cublasLtMatmulDescDestroy(p.desc);
                if (p.lA) cublasLtMatrixLayoutDestroy(p.lA);
                if (p.lB) cublasLtMatrixLayoutDestroy(p.lB);
                if (p.lC) cublasLtMatrixLayoutDestroy(p.lC);
                return false;
            }
            it = st.plans.emplace(rows, p).first;
        }
        plan = it->second;
    }
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(lt, plan.desc, &alpha, downW, plan.lA, normH, plan.lB, &beta,
                          lowRank, plan.lC, lowRank, plan.lC, &plan.algo, ws, wsBytes, stream) == CUBLAS_STATUS_SUCCESS;
}

bool EncodeFp16Tma(CUtensorMap &map, const void *ptr, uint64_t cols, uint64_t rows,
                   uint32_t boxCols, uint32_t boxRows) {
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols * 2};
    uint32_t box[2] = {boxCols, boxRows};
    uint32_t elemStride[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                  const_cast<void *>(ptr), dims, strides, box, elemStride,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool IsDenseCuda(const Data &t, DataType dt, const std::vector<int> &devices, size_t expectedCount) {
    if (t.dataType != dt || t.dataDevice != CUDA || t.dataDeviceIds != devices || !t.cudaData ||
        t.dims.empty() || t.strides.size() != t.dims.size()) return false;
    size_t stride = 1;
    for (size_t i = t.dims.size(); i-- > 0;) {
        if (t.dims[i] <= 0 || (t.dims[i] > 1 && t.strides[i] != stride)) return false;
        stride *= size_t(t.dims[i]);
    }
    return stride == expectedCount;
}

} // namespace

bool CanUseSm120HcPrefill(int rows, int fullWidth, int hcCount, int device) {
    const char *env = std::getenv("FASTLLM_QWEN4_SM120_HC_PREFILL");
    if (env && *env && std::string(env) == "0") return false;
    if (rows < 128 || fullWidth != D || hcCount != HC || device < 0 || device >= 64) return false;
    std::vector<int> devs{device};
    CudaDeviceScope scope(devs);
    return FastllmCudaRuntimeArch() == 120 && !FastllmCudaGraphIsCapturingFast();
}

bool TrySm120HcPrefill(const Data &residualIn, const Data *block, const Data *prevInjection,
                       const Data &normWeight, const Data &downWeight,
                       const Data &upWeight, const Data *injectWeight,
                       int hcCount, float eps, Data &residualOut,
                       Data &mixedOut, Data *injectionOut) {
    if (residualIn.dataDevice != CUDA || residualIn.dataDeviceIds.size() != 1 ||
        residualIn.dataType != FLOAT32 || residualIn.dims.size() != 3 ||
        residualIn.dims[0] != 1 || residualIn.dims[2] != D || hcCount != HC ||
        !std::isfinite(eps) || eps < 0.0f) return false;
    const int rows = residualIn.dims[1];
    const int device = residualIn.dataDeviceIds[0];
    if (!CanUseSm120HcPrefill(rows, D, hcCount, device)) return false;

    const bool hasBlock = (block != nullptr && prevInjection != nullptr);
    if (bool(block) != bool(prevInjection)) return false;
    const bool computeInject = (injectWeight != nullptr && injectionOut != nullptr);
    if (bool(injectWeight) != bool(injectionOut)) return false;

    const auto &devs = residualIn.dataDeviceIds;
    if (!IsDenseCuda(residualIn, FLOAT32, devs, size_t(rows) * D) ||
        !IsDenseCuda(normWeight, FLOAT32, devs, D) ||
        !IsDenseCuda(downWeight, FLOAT16, devs, size_t(LR) * D) ||
        !IsDenseCuda(upWeight, FLOAT16, devs, size_t(D) * LR) ||
        downWeight.dims != std::vector<int>({LR, D}) ||
        upWeight.dims != std::vector<int>({D, LR})) return false;
    if (computeInject && (!IsDenseCuda(*injectWeight, FLOAT16, devs, size_t(HC) * D) ||
                          injectWeight->dims != std::vector<int>({HC, D}))) return false;
    if (hasBlock) {
        if ((block->dataType != FLOAT16 && block->dataType != FLOAT32) ||
            !IsDenseCuda(*block, block->dataType, devs, size_t(rows) * N) ||
            !IsDenseCuda(*prevInjection, FLOAT32, devs, size_t(rows) * HC)) return false;
    }
    if (mixedOut.dataType != FLOAT16 || !IsDenseCuda(mixedOut, FLOAT16, devs, size_t(rows) * N)) return false;
    if (hasBlock && !IsDenseCuda(residualOut, FLOAT32, devs, size_t(rows) * D)) return false;
    if (computeInject && !IsDenseCuda(*injectionOut, FLOAT32, devs, size_t(rows) * HC)) return false;

    // Alignment checks (16-byte aligned for float4/uint4/TMA)
    auto aligned16 = [](const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!aligned16(residualIn.cudaData) || !aligned16(normWeight.cudaData) ||
        !aligned16(downWeight.cudaData) || !aligned16(upWeight.cudaData) ||
        !aligned16(mixedOut.cudaData)) return false;
    if (hasBlock && (!aligned16(block->cudaData) || !aligned16(residualOut.cudaData))) return false;
    if (computeInject && !aligned16(injectWeight->cudaData)) return false;

    CudaDeviceScope scope(devs);
    {
        std::lock_guard<std::mutex> lock(gHcStateMutex);
        auto &st = gHcStates[device];
        if (!st.smemConfigured) {
            if (cudaFuncSetAttribute(HcUpMixTmaFp32AccKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(TmaUpSmem))) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            st.smemConfigured = true;
        }
    }

    int tileRowsCfg = 1280;
    if (const char *tEnv = std::getenv("FASTLLM_QWEN4_SM120_HC_TILE")) {
        int v = std::atoi(tEnv);
        if (v >= 128 && v <= 4096 && (v % 128) == 0) tileRowsCfg = v;
    }
    const int maxTile = std::min(rows, tileRowsCfg);
    const size_t normBytes = ((size_t(maxTile) * D * sizeof(half) + 255) & ~size_t(255));
    const size_t lrBytes = ((size_t(maxTile) * LR * sizeof(half) + 255) & ~size_t(255));
    constexpr size_t ltWsBytes = 8 * 1024 * 1024;

    struct Scratch {
        void *ptr = nullptr;
        ~Scratch() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.ptr, normBytes + lrBytes + ltWsBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;

    half *normH = static_cast<half *>(scratch.ptr);
    half *lowRank = reinterpret_cast<half *>(static_cast<uint8_t *>(scratch.ptr) + normBytes);
    void *ltWs = static_cast<uint8_t *>(scratch.ptr) + normBytes + lrBytes;

    CUtensorMap mapW{};
    {
        std::lock_guard<std::mutex> lock(gHcStateMutex);
        auto &cache = gHcStates[device].mapWCache;
        auto it = cache.find(upWeight.cudaData);
        if (it != cache.end()) {
            mapW = it->second;
        } else {
            if (!EncodeFp16Tma(mapW, upWeight.cudaData, LR, D, 32, 32)) return false;
            cache.emplace(upWeight.cudaData, mapW);
        }
    }

    cudaStream_t stream = cudaStreamPerThread;
    const float4 *rInPtr = static_cast<const float4 *>(residualIn.cudaData);
    float4 *rOutPtr = hasBlock ? static_cast<float4 *>(residualOut.cudaData) : nullptr;
    const float4 *normWPtr = static_cast<const float4 *>(normWeight.cudaData);
    const uint4 *injWPtr = computeInject ? static_cast<const uint4 *>(injectWeight->cudaData) : nullptr;
    const half *downWPtr = static_cast<const half *>(downWeight.cudaData);
    half *mixedPtr = static_cast<half *>(mixedOut.cudaData);
    float *nextInjPtr = computeInject ? static_cast<float *>(injectionOut->cudaData) : nullptr;
    const float *prevInjPtr = hasBlock ? static_cast<const float *>(prevInjection->cudaData) : nullptr;
    const bool blockFp32 = hasBlock && (block->dataType == FLOAT32);

    CUtensorMap mapL{}, mapN{};
    int encodedCnt = -1;
    for (int first = 0; first < rows; ) {
        const int rem = rows - first;
        const int cnt = (rem <= tileRowsCfg + 128 && rem <= maxTile) ? rem : std::min(rem, maxTile);

        const float4 *rInTile = rInPtr + size_t(first) * (D / 4);
        float4 *rOutTile = hasBlock ? (rOutPtr + size_t(first) * (D / 4)) : nullptr;
        const void *blkTile = hasBlock
            ? (blockFp32
                ? static_cast<const void *>(static_cast<const float *>(block->cudaData) + size_t(first) * N)
                : static_cast<const void *>(static_cast<const half *>(block->cudaData) + size_t(first) * N))
            : nullptr;
        const float *prevInjTile = hasBlock ? (prevInjPtr + size_t(first) * HC) : nullptr;
        float *nextInjTile = computeInject ? (nextInjPtr + size_t(first) * HC) : nullptr;

        if (hasBlock) {
            if (blockFp32) {
                if (computeInject)
                    HcCombineNormInjectKernel<true, true, true><<<cnt, 512, 0, stream>>>(
                        rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                        reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
                else
                    HcCombineNormInjectKernel<true, true, false><<<cnt, 512, 0, stream>>>(
                        rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                        reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
            } else {
                if (computeInject)
                    HcCombineNormInjectKernel<true, false, true><<<cnt, 512, 0, stream>>>(
                        rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                        reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
                else
                    HcCombineNormInjectKernel<true, false, false><<<cnt, 512, 0, stream>>>(
                        rInTile, blkTile, prevInjTile, normWPtr, injWPtr, rOutTile,
                        reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
            }
        } else {
            if (computeInject)
                HcCombineNormInjectKernel<false, false, true><<<cnt, 512, 0, stream>>>(
                    rInTile, nullptr, nullptr, normWPtr, injWPtr, nullptr,
                    reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
            else
                HcCombineNormInjectKernel<false, false, false><<<cnt, 512, 0, stream>>>(
                    rInTile, nullptr, nullptr, normWPtr, injWPtr, nullptr,
                    reinterpret_cast<uint4 *>(normH), nextInjTile, cnt, eps);
        }

        if (!RunDownLt(device, cnt, downWPtr, normH, lowRank, ltWs, ltWsBytes, stream)) {
            AssertInFastLLM(first == 0, "SM120 HC down cuBLASLt failed mid-sequence.");
            return false;
        }
        const int count2 = cnt * (LR / 2);
        SiluDiv4HalfInplaceKernel<<<(count2 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<half2 *>(lowRank), count2);

        if (cnt != encodedCnt) {
            if (!EncodeFp16Tma(mapL, lowRank, LR, cnt, 32, 128) ||
                !EncodeFp16Tma(mapN, normH, D, cnt, 32, 128)) {
                AssertInFastLLM(first == 0, "SM120 HC TMA encode failed mid-sequence.");
                return false;
            }
            encodedCnt = cnt;
        }
        dim3 grid(N / 32, (cnt + 127) / 128);
        HcUpMixTmaFp32AccKernel<<<grid, 288, sizeof(TmaUpSmem), stream>>>(
            mapL, mapW, mapN, mixedPtr + size_t(first) * N, cnt);

        first += cnt;
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace fastllm
